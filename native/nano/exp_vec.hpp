#pragma once
#include <immintrin.h>
#include <algorithm>
#include <cmath>

// Accurate vectorized expf for the encoder softmax / SiLU loops.
// Range reduction by log2 with a degree-5 polynomial in the reduced
// argument (Cephes-style coefficients); validated against std::exp by
// external tests before use in the runtime.

__attribute__((target("avx2,fma"))) inline __m256 nano_exp256_ps(__m256 x) {
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 c1 = _mm256_set1_ps(0.693359375f);
    const __m256 c2 = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 hi = _mm256_set1_ps(87.0f);
    const __m256 lo = _mm256_set1_ps(-87.0f);
    x = _mm256_min_ps(hi, _mm256_max_ps(lo, x));

    __m256 fx = _mm256_fmadd_ps(x, log2e, _mm256_set1_ps(0.5f));
    fx = _mm256_floor_ps(fx);
    __m256 r = _mm256_fnmadd_ps(fx, c1, x);
    r = _mm256_fnmadd_ps(fx, c2, r);

    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(5.0000001201e-1f));
    const __m256 z = _mm256_mul_ps(r, r);
    y = _mm256_add_ps(_mm256_fmadd_ps(y, z, r), _mm256_set1_ps(1.0f));

    const __m256i k = _mm256_cvtps_epi32(fx);
    const __m256 pow2n = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_add_epi32(k, _mm256_set1_epi32(127)), 23));
    return _mm256_mul_ps(y, pow2n);
}

inline bool nano_avx2_fma_supported() {
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
}

// exp(x) in place over n elements; scalar tail uses std::exp.
__attribute__((target("avx2,fma"))) inline void nano_exp_inplace(float* data, int n) {
    if (!nano_avx2_fma_supported()) {
        for (int i = 0; i < n; ++i) data[i] = std::exp(data[i]);
        return;
    }
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = nano_exp256_ps(_mm256_loadu_ps(data + i));
        _mm256_storeu_ps(data + i, v);
    }
    for (; i < n; ++i) data[i] = std::exp(data[i]);
}

// out[i] = gate[i] * sigmoid(gate[i]) * up[i], chunked so the gate
// values survive in registers; scalar tail uses std::exp.
__attribute__((target("avx2,fma"))) inline void nano_silu_mul(float* gate, const float* up, int n) {
    if (!nano_avx2_fma_supported()) {
        for (int i = 0; i < n; ++i) {
            const float g = gate[i];
            gate[i] = g / (1.0f + std::exp(-g)) * up[i];
        }
        return;
    }
    const __m256 one = _mm256_set1_ps(1.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 g = _mm256_loadu_ps(gate + i);
        const __m256 e = nano_exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), g));
        const __m256 s = _mm256_div_ps(one, _mm256_add_ps(one, e));
        const __m256 out = _mm256_mul_ps(g, _mm256_mul_ps(s, _mm256_loadu_ps(up + i)));
        _mm256_storeu_ps(gate + i, out);
    }
    for (; i < n; ++i) {
        const float g = gate[i];
        gate[i] = g / (1.0f + std::exp(-g)) * up[i];
    }
}

// out[i] = gate[i] * sigmoid(gate[i]) in place
__attribute__((target("avx2,fma"))) inline void nano_silu_inplace(float* gate, int n) {
    if (!nano_avx2_fma_supported()) {
        for (int i = 0; i < n; ++i) {
            const float g = gate[i];
            gate[i] = g / (1.0f + std::exp(-g));
        }
        return;
    }
    const __m256 one = _mm256_set1_ps(1.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 g = _mm256_loadu_ps(gate + i);
        const __m256 e = nano_exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), g));
        const __m256 s = _mm256_div_ps(one, _mm256_add_ps(one, e));
        _mm256_storeu_ps(gate + i, _mm256_mul_ps(g, s));
    }
    for (; i < n; ++i) {
        const float g = gate[i];
        gate[i] = g / (1.0f + std::exp(-g));
    }
}

// dst[i] *= sigmoid(src[i])
__attribute__((target("avx2,fma"))) inline void nano_sigmoid_mul(float* dst, const float* src, int n) {
    if (!nano_avx2_fma_supported()) {
        for (int i = 0; i < n; ++i) dst[i] *= 1.0f / (1.0f + std::exp(-src[i]));
        return;
    }
    const __m256 one = _mm256_set1_ps(1.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 e = nano_exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), _mm256_loadu_ps(src + i)));
        const __m256 s = _mm256_div_ps(one, _mm256_add_ps(one, e));
        const __m256 d = _mm256_mul_ps(_mm256_loadu_ps(dst + i), s);
        _mm256_storeu_ps(dst + i, d);
    }
    for (; i < n; ++i) dst[i] *= 1.0f / (1.0f + std::exp(-src[i]));
}
