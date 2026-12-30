// Taylor coefficients at j/32 for j=0..128, packed as four double2 per row.
// The recurrence follows erf''(x) = -2x erf'(x).
// Only the original float-rounded value and midpoint test escape this
// kernel. For |a| <= 4 the distance to the nearest center is <= 1/64.
// Recheck the exhaustive sweep in the standalone benchmark on toolchain
// or libm changes. This fast path is exclusive to the packed boundary head.
struct alignas(16) Sm75ErfRow {
    double c[8];
};
inline void sm75_make_erf_table(Sm75ErfRow* rows) {
    for (int i = 0; i <= 128; ++i) {
        const double t = i * (1. / 32.);
        double* c = rows[i].c;
        c[0] = std::erf(t);
        c[1] = 1.1283791670955125739 * std::exp(-t * t);
        for (int j = 1; j < 7; ++j)
            c[j + 1] = -2. * (j * t * c[j] + (j - 1) * c[j - 1]) / (j * (j + 1));
    }
}
__device__ __forceinline__ double sm75_erf_for_rounding(float a, const Sm75ErfRow* rows) {
    const float m = fabsf(a);
    // erf(4) rounds to +1 in binary32. Keep exceptions on the libdevice path.
    if (!isfinite(m)) return ::erf(static_cast<double>(a));
    if (m >= 4.f) return copysign(1., static_cast<double>(a));
    const int i = __float2int_rn(m * 32.f);
    const double d = double(m) - i * (1. / 32.);
    const Sm75ErfRow t = rows[i];
    double y = t.c[7];
#pragma unroll
    for (int j = 6; j >= 0; --j)
        y = __fma_rn(y, d, t.c[j]);
    const unsigned tail = static_cast<unsigned>(__double_as_longlong(y)) & 0x1fffffffU;
    // A conservative band on both sides of every binary32 midpoint.
    if (tail >= 0x10000000U - 16384 && tail <= 0x10000000U + 16384) return ::erf(static_cast<double>(a));
    return copysign(y, static_cast<double>(a));
}
__global__ void sm75_boundary_gelu(float* values, const float* bias, int* fallback, const Sm75ErfRow* rows) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const float x = __fadd_rn(values[idx], bias[threadIdx.x]);
    const float a = __fmul_rn(x, 0.7071067811865475f);
    const double e = sm75_erf_for_rounding(a, rows);
    const unsigned tail = static_cast<unsigned>(__double_as_longlong(e)) & 0x1fffffffU;
    if (!isfinite(x) || !isfinite(e) || (x != 0 && (fabsf(a) < 0x1p-126f || fabs(e) < 0x1p-126)) ||
        (tail >= 0x10000000U - 8 && tail <= 0x10000000U + 8))
        atomicExch(fallback, 1);
    values[idx] = __fmul_rn(__fmul_rn(0.5f, x), __fadd_rn(1.0f, __double2float_rn(e)));
}
