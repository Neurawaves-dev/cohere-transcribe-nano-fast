// Read each gain alongside its input, before the reduction. All four warps
// finish the same ordered sum instead of waiting on a second CTA barrier.
__global__ void q8_sm75_norm(const float* __restrict__ x, float* __restrict__ y,
                             const float* __restrict__ gain) {
    __shared__ float sums[4];
    const int t = threadIdx.x;
    float ss = 0.f, v[8], w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = x[t + j * 128];
        w[j] = gain[t + j * 128];
        ss = __fadd_rn(ss, __fmul_rn(v[j], v[j]));
    }
#pragma unroll
    for (int delta = 16; delta; delta >>= 1)
        ss += __shfl_down_sync(0xffffffffu, ss, delta);
    if (!(t & 31)) sums[t / 32] = ss;
    __syncthreads();
    const float sum = ((sums[0] + sums[1]) + sums[2]) + sums[3];
    const float scale = __fdiv_rn(1.f, sqrtf(__fadd_rn(sum / 1024.f, 2.44140625e-10f)));
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = t + j * 128;
        const int dst = (i & ~255) + (i & 4) * 32 + ((i & 248) >> 1) + (i & 3);
        y[dst] = __fmul_rn(__fmul_rn(v[j], scale), w[j]);
    }
}
