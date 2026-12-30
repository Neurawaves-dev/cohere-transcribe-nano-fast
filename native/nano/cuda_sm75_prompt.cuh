// The first five prompt positions are all known. A warp streams one
// decoder weight row once and carries five independent FP32 dot products.
// Arithmetic and the reduction for each position match q8_matvec.
template <Q8MV Op, int K, bool Swizzled, int M>
__global__ void q8_sm75_proj(Q8View a, Q8View b, Q8View c, const float* x, float* y) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int idx = blockIdx.x * 4 + warp;
    int r = idx;
    Q8View w = a;
    if constexpr (Op == Q8MV::QKV) {
        if (r >= a.n) {
            r -= a.n;
            w = b;
            if (r >= b.n) {
                r -= b.n;
                w = c;
            }
        }
    }
    if constexpr (Op == Q8MV::SwiGLU) {
        r /= 2;
        if (warp & 1) w = b;
    }
    const uint2* codes = reinterpret_cast<const uint2*>(w.q) + r * (K / 8);
    const __half* scale = w.d + r * (K / 32);
    float sum[M] = {};
#pragma unroll 2
    for (int g = 0; g < K / 256; g++) {
        const int v = g * 32 + lane;
        const uint2 p = __ldcs(codes + v);
        const float d = __half2float(scale[v / 4]);
        float a0[4], a1[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            a0[i] = float(int(p.x << (24 - 8 * i)) >> 24);
            a1[i] = float(int(p.y << (24 - 8 * i)) >> 24);
        }
#pragma unroll
        for (int m = 0; m < M; m++) {
            const auto in = reinterpret_cast<const float4*>(x + m * K);
            const int i = Swizzled ? 64 * g + lane : 2 * v;
            const float4 lo = in[i], hi = in[i + (Swizzled ? 32 : 1)];
            const float z0 = fmaf(hi.x, a1[0], lo.x * a0[0]), z1 = fmaf(hi.y, a1[1], lo.y * a0[1]);
            const float z2 = fmaf(hi.z, a1[2], lo.z * a0[2]), z3 = fmaf(hi.w, a1[3], lo.w * a0[3]);
            sum[m] = fmaf((z0 + z1) + (z2 + z3), d, sum[m]);
        }
    }
#pragma unroll
    for (int m = 0; m < M; m++) {
#pragma unroll
        for (int j = 16; j; j /= 2)
            sum[m] += __shfl_down_sync(0xffffffffu, sum[m], j);
    }
    if constexpr (Op == Q8MV::SwiGLU) {
        __shared__ float up[2][M];
        if (!lane && (warp & 1)) {
#pragma unroll
            for (int m = 0; m < M; m++)
                up[warp / 2][m] = sum[m];
        }
        __syncthreads();
        if (!lane && !(warp & 1)) {
#pragma unroll
            for (int m = 0; m < M; m++)
                y[m * a.n + r] = (sum[m] / (1.f + expf(-sum[m]))) * up[warp / 2][m];
        }
    } else if (!lane) {
        const int stride = Op == Q8MV::QKV ? a.n + b.n + c.n : a.n;
#pragma unroll
        for (int m = 0; m < M; m++) {
            if constexpr (Op == Q8MV::Residual)
                y[m * stride + idx] += sum[m];
            else
                y[m * stride + idx] = sum[m];
        }
    }
}

// Five independent forced inputs. The final template token remains the
// first ordinary decode step. Positions are disjoint from the live IDs.
__global__ void q8_sm75_prompt_input(Q8View emb, int* cursor, int* positions, float* x) {
    const int m = blockIdx.x, t = threadIdx.x;
    const int offset = cursor[1 + m] * 1024 + 4 * t;
    const char4 v = *reinterpret_cast<const char4*>(emb.q + offset);
    const float d = __half2float(emb.d[offset / 32]);
    reinterpret_cast<float4*>(x + m * 1024)[t] = make_float4(d * v.x, d * v.y, d * v.z, d * v.w);
    if (!t) {
        positions[m] = m;
        if (!m) *cursor = 5;
    }
}
