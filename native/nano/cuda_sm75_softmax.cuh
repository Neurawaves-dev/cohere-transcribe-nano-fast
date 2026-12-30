// Keep the 128-thread stock softmax reduction tree. Each lane owns the
// four leaves lane+{0,32,64,96}, with a 128-key stride within each leaf.
// The larger maximum always has factor one. Compute only the other expf.
// SM75 stock contracts the left product with the rounded right product.
__device__ __forceinline__ void sm75_merge(float& m, float& s, float mb, float sb) {
    const float nm = fmaxf(m, mb);
    const float decay = expf(-fabsf(m - mb));
    s = __fmaf_rn(s, m == nm ? 1.f : decay, __fmul_rn(sb, mb == nm ? 1.f : decay));
    m = nm;
}
template <int Groups> __global__ void sm75_softmax(float* x, int rows) {
    const int r = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    float* row = x + r * rows;
    float v[4][Groups], m[4], s[4];
#pragma unroll
    for (int a = 0; a < 4; a++) {
        m[a] = -1e30f;
        s[a] = 0.f;
#pragma unroll
        for (int j = 0; j < Groups; j++) {
            const int i = lane + a * 32 + j * 128;
            v[a][j] = i < rows ? row[i] : -1e30f;
            m[a] = fmaxf(m[a], v[a][j]);
        }
        if constexpr (Groups == 1)
            s[a] = lane + a * 32 < rows && v[a][0] >= -1.e30f ? 1.f : 0.f;
        else {
#pragma unroll
            for (int j = 0; j < Groups; j++)
                if (lane + a * 32 + j * 128 < rows) s[a] += expf(v[a][j] - m[a]);
        }
    }
    sm75_merge(m[0], s[0], m[2], s[2]);
    sm75_merge(m[1], s[1], m[3], s[3]);
    sm75_merge(m[0], s[0], m[1], s[1]);
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
        const float mb = __shfl_down_sync(0xffffffffu, m[0], delta);
        const float sb = __shfl_down_sync(0xffffffffu, s[0], delta);
        sm75_merge(m[0], s[0], mb, sb);
    }
    float gm = __shfl_sync(0xffffffffu, m[0], 0), inv = 1.f / __shfl_sync(0xffffffffu, s[0], 0);
#pragma unroll
    for (int a = 0; a < 4; a++) {
#pragma unroll
        for (int j = 0; j < Groups; j++) {
            const int i = lane + a * 32 + j * 128;
            if (i < rows) row[i] = expf(v[a][j] - gm) * inv;
        }
    }
}

// Eight heads, four independent rows per CTA. No partial warp or
// per-row branch. Long rows stay on the existing library/CTA path.
inline bool sm75_warp_softmax(float* data, int rows) {
    if (rows < 1 || rows > 384) return false;
    if (rows <= 128)
        sm75_softmax<1><<<2 * rows, 128>>>(data, rows);
    else if (rows <= 256)
        sm75_softmax<2><<<2 * rows, 128>>>(data, rows);
    else
        sm75_softmax<3><<<2 * rows, 128>>>(data, rows);
    return true;
}
