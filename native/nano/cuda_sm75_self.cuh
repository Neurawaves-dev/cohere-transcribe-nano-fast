// 16 warps consume alternate K rows. Two warps handle each of the eight
// original value stripes, issuing the V reads while scores are in flight.
template <int Chunks, bool Fuse>
__device__ __forceinline__ void sm75_self_impl(const float* query, float* k, float* v, const float* gain,
                                               const int* position, float* out, float* maxima, float* totals,
                                               const float* co, const float* sn, const float* kgain) {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int start = (blockIdx.x % Chunks) * 128, head = blockIdx.x / Chunks;
    const int pos = *position;
    const int n = min(128, pos + 1 - start);
    const int stride = 512;
    const int base = start * stride + (head / 2) * 128;
    __shared__ float prob[128], peak[4], denom[4], partial[8][128];
    float q[4], ss = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        q[j] = query[head * 128 + lane + 32 * j];
        ss = __fadd_rn(ss, __fmul_rn(q[j], q[j]));
    }
    // Two query heads share a KV head. Both take the current row from
    // the projection. Only the even head in the final chunk writes it.
    // No block reads another block's writes during this launch.
    const float* new_k = query + 1024 + (head / 2) * 128;
    const float* new_v = new_k + 512;
    __shared__ float latest[128], ksum[4];
    const bool last = (blockIdx.x % Chunks) == Chunks - 1;
    float raw_k = 0.f;
    if constexpr (Fuse) {
        if (last && tid < 128) {
            raw_k = new_k[tid];
            float sq = __fmul_rn(raw_k, raw_k);
#pragma unroll
            for (int d = 16; d; d /= 2)
                sq += __shfl_down_sync(0xffffffffu, sq, d);
            if (!lane) ksum[warp] = sq;
        }
    }
    const int stripe = warp % 8, col = (warp / 8) * 64 + lane;
    float2 val[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int t = stripe + i * 8;
        if (t < n) {
            const float* r = Fuse && start + t == pos ? new_v + col : v + base + t * 512 + col;
            val[i] = make_float2(r[0], r[32]);
        }
    }
#pragma unroll
    for (int d = 16; d; d /= 2)
        ss += __shfl_down_sync(0xffffffffu, ss, d);
    ss = __shfl_sync(0xffffffffu, ss, 0);
    const float norm = __fdiv_rn(1.f, sqrtf(__fadd_rn(ss / 128.f, 2.44140625e-10f)));
#pragma unroll
    for (int j = 0; j < 4; ++j)
        q[j] = __fmul_rn(__fmul_rn(q[j], norm), gain[lane + 32 * j]);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = pos * 64 + lane + j * 32;
        const float a = q[j], b = q[j + 2];
        q[j] = __fsub_rn(__fmul_rn(a, co[i]), __fmul_rn(b, sn[i]));
        q[j + 2] = __fadd_rn(__fmul_rn(b, co[i]), __fmul_rn(a, sn[i]));
    }
    if constexpr (Fuse) {
        if (last) {
            __syncthreads();
            if (tid < 128 && !(head & 1)) v[base + (pos - start) * 512 + tid] = new_v[tid];
            if (tid < 64) {
                const float total = ((ksum[0] + ksum[1]) + ksum[2]) + ksum[3];
                const float is = __fdiv_rn(1.f, sqrtf(__fadd_rn(total / 128.f, 2.44140625e-10f)));
                const float a = __fmul_rn(__fmul_rn(raw_k, is), kgain[tid]);
                const float b = __fmul_rn(__fmul_rn(new_k[tid + 64], is), kgain[tid + 64]);
                const float c = co[pos * 64 + tid], s = sn[pos * 64 + tid];
                const float left = __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s));
                const float right = __fadd_rn(__fmul_rn(b, c), __fmul_rn(a, s));
                latest[tid] = left;
                latest[tid + 64] = right;
                if (!(head & 1)) {
                    k[base + (pos - start) * 512 + tid] = left;
                    k[base + (pos - start) * 512 + tid + 64] = right;
                }
            }
            __syncthreads();
        }
    }
#pragma unroll 4
    for (int i = 0; i < 8; ++i) {
        const int t = warp + 16 * i;
        if (t < n) {
            float z = 0.f;
            const float* key = Fuse && start + t == pos ? latest : k + base + t * stride;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                z = fmaf(q[j], key[lane + 32 * j], z);
#pragma unroll
            for (int d = 16; d; d /= 2)
                z += __shfl_down_sync(0xffffffffu, z, d);
            if (!lane) prob[t] = z * 0.08838834764831844f;
        }
    }
    __syncthreads();
    float mx = tid < n ? prob[tid] : -1.e30f;
    if (tid < 128) {
#pragma unroll
        for (int d = 16; d; d /= 2)
            mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, d));
        if (!lane) peak[warp] = mx;
    }
    __syncthreads();
    if (tid < 128) {
        mx = fmaxf(fmaxf(peak[0], peak[1]), fmaxf(peak[2], peak[3]));
        float e = 0.f;
        if (tid < n) {
            e = nano_exp_scalar(prob[tid] - mx);
            prob[tid] = e;
        }
#pragma unroll
        for (int d = 16; d; d /= 2)
            e += __shfl_down_sync(0xffffffffu, e, d);
        if (!lane) denom[warp] = e;
    }
    __syncthreads();
    float x = 0.f, y = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int t = stripe + 8 * i;
        if (t < n) {
            const float2 p = val[i];
            x = fmaf(prob[t], p.x, x);
            y = fmaf(prob[t], p.y, y);
        }
    }
    partial[stripe][col] = x;
    partial[stripe][col + 32] = y;
    __syncthreads();
    if (tid < 128) {
        float acc = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w)
            acc += partial[w][tid];
        const float sum = ((denom[0] + denom[1]) + denom[2]) + denom[3];
        out[blockIdx.x * 128 + tid] = Chunks == 1 ? acc / sum : acc;
        if (!tid && Chunks > 1) {
            maxima[blockIdx.x] = mx;
            totals[blockIdx.x] = sum;
        }
    }
}

// A second resident CTA matters above 16 blocks. For one chunk that
// register constraint causes spills. Leave its compiler budget alone.
template <int Chunks, bool Fuse>
__global__ __launch_bounds__(512, 2) void q8_sm75_self(const float* query, float* k, float* v,
                                                       const float* gain, const int* position, float* out,
                                                       float* maxima, float* totals, const float* co,
                                                       const float* sn, const float* kgain) {
    static_assert(Chunks >= 2 && Chunks <= 4);
    sm75_self_impl<Chunks, Fuse>(query, k, v, gain, position, out, maxima, totals, co, sn, kgain);
}

template <bool Fuse>
__global__ void q8_sm75_self_one(const float* query, float* k, float* v, const float* gain,
                                 const int* position, float* out, float* maxima, float* totals,
                                 const float* co, const float* sn, const float* kgain) {
    sm75_self_impl<1, Fuse>(query, k, v, gain, position, out, maxima, totals, co, sn, kgain);
}
