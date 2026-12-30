#pragma once

// CPU-only group-of-64 quantizer. The AVX2 experiment preserves the old
// clamped half-away rounding and the order of every FP64 MSE addition.
// In particular, do not implement rounding as trunc(abs(x) + 0.5f): the
// next representable FP32 value below 0.5 can round to 1 in that addition.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace nano::q8_detail {

inline void quantize_scalar(const float* values, int count, float inverse, int8_t* codes) {
    for (int i = 0; i < count; ++i)
        codes[i] = static_cast<int8_t>(std::clamp(std::lround(values[i] * inverse), -127L, 127L));
}

inline float pack_weight_group_scalar(const float* row, int count, int8_t* codes) {
    float maxabs = 0.f;
    for (int i = 0; i < count; ++i) maxabs = std::max(maxabs, std::fabs(row[i]));
    float scale = maxabs > 0.f ? maxabs / 127.f : 1.f;
    if (maxabs > 0.f) {
        double best_mse = -1.;
        for (const float factor : {1.f, .9f, .8f, .7f, .6f}) {
            const float trial_scale = scale * factor;
            const float inverse = 1.f / trial_scale;
            double mse = 0.;
            for (int i = 0; i < count; ++i) {
                const long v = std::clamp(std::lround(row[i] * inverse), -127L, 127L);
                const double err = double(row[i]) - double(v) * trial_scale;
                mse += err * err;
            }
            if (best_mse < 0. || mse < best_mse) {
                best_mse = mse;
                scale = trial_scale;
            }
        }
    }
    quantize_scalar(row, count, 1.f / scale, codes);
    return scale;
}

__attribute__((target("avx2,no-fma"))) inline void
quantize_avx2(const float* values, int count, float inverse, int8_t* codes) {
    const __m256 inv = _mm256_set1_ps(inverse);
    const __m256 sign = _mm256_set1_ps(-0.f);
    const __m256 cap = _mm256_set1_ps(127.f);
    const __m256 half = _mm256_set1_ps(.5f);
    const __m256 range = _mm256_set1_ps(512.f);
    const __m256i one = _mm256_set1_epi32(1);
    int i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m256 scaled = _mm256_mul_ps(_mm256_loadu_ps(values + i), inv);
        const __m256 mag = _mm256_andnot_ps(sign, scaled);
        // Normal activation/weight groups are bounded by 127/0.6. Let the
        // original path handle unusual nonfinite/out-of-domain inputs.
        if (_mm256_movemask_ps(_mm256_cmp_ps(mag, range, _CMP_LE_OQ)) != 255) {
            quantize_scalar(values + i, 8, inverse, codes + i);
            continue;
        }
        const __m256 clipped = _mm256_min_ps(mag, cap);
        const __m256i whole = _mm256_cvttps_epi32(clipped);
        const __m256 fraction = _mm256_sub_ps(clipped, _mm256_cvtepi32_ps(whole));
        const __m256i ceil_half = _mm256_and_si256(one, _mm256_castps_si256(
                    _mm256_cmp_ps(fraction, half, _CMP_GE_OQ)));
        const __m256i signed_codes = _mm256_sign_epi32(_mm256_add_epi32(whole, ceil_half),
                                                       _mm256_castps_si256(scaled));
        const __m128i i16 = _mm_packs_epi32(_mm256_castsi256_si128(signed_codes),
                                            _mm256_extracti128_si256(signed_codes, 1));
        const __m128i i8 = _mm_packs_epi16(i16, _mm_setzero_si128());
        _mm_storel_epi64(reinterpret_cast<__m128i*>(codes + i), i8);
    }
    if (i < count) quantize_scalar(values + i, count - i, inverse, codes + i);
}

__attribute__((target("avx2,no-fma"))) inline void
mse_add4(const float* values, __m128i q, __m256d scale, double& mse) {
    const __m256d orig = _mm256_cvtps_pd(_mm_loadu_ps(values));
    const __m256d err = _mm256_sub_pd(orig, _mm256_mul_pd(_mm256_cvtepi32_pd(q), scale));
    alignas(32) double errors[4];
    _mm256_store_pd(errors, _mm256_mul_pd(err, err));
    // Must match the old left-to-right accumulation. A vector reduction
    // or FMA could pick a different scale near a tie.
    for (double e : errors) mse += e;
}

__attribute__((target("avx2,no-fma"))) inline double
mse_ordered(const float* row, const int8_t* q, int count, float scale) {
    const __m256d dscale = _mm256_set1_pd(scale);
    double mse = 0.;
    int i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + i));
        mse_add4(row + i, _mm_cvtepi8_epi32(bytes), dscale, mse);
        mse_add4(row + i + 4, _mm_cvtepi8_epi32(_mm_srli_si128(bytes, 4)), dscale, mse);
    }
    for (; i < count; ++i) {
        const double err = double(row[i]) - double(q[i]) * scale;
        mse += err * err;
    }
    return mse;
}

__attribute__((target("avx2,no-fma"))) inline float
pack_weight_group_avx2(const float* row, int count, int8_t* codes) {
    // Contract: one group or tail, 1..64 values.
    float maxabs = 0.f;
    for (int i = 0; i < count; ++i) maxabs = std::max(maxabs, std::fabs(row[i]));
    if (maxabs == 0.f || !std::isfinite(maxabs) || count > 64)
        return pack_weight_group_scalar(row, count, codes);
    float scale = maxabs / 127.f;
    if (!(scale > 0.f) || !std::isfinite(1.f / scale))
        return pack_weight_group_scalar(row, count, codes);
    alignas(32) int8_t trial[64];
    double best_mse = -1.;
    for (const float factor : {1.f, .9f, .8f, .7f, .6f}) {
        // This is intentionally the CURRENT winning scale, not the initial
        // maxabs scale. That detail is part of the legacy model's numbers.
        const float trial_scale = scale * factor;
        const float inverse = 1.f / trial_scale;
        if (!std::isfinite(inverse)) return pack_weight_group_scalar(row, count, codes);
        quantize_avx2(row, count, inverse, trial);
        const double mse = mse_ordered(row, trial, count, trial_scale);
        if (best_mse < 0. || mse < best_mse) {
            best_mse = mse;
            scale = trial_scale;
            // The legacy code repacks at the winning scale. Its bytes are
            // already available here, so retain them instead.
            std::memcpy(codes, trial, static_cast<std::size_t>(count));
        }
    }
    return scale;
}

} // namespace nano::q8_detail
