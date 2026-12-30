// Nano's alignment head runs between encoder layers 18 and 19. The 10 ms
// mel features and the 80 ms encoder state are both still resident here.
__global__ void boundary_merge(float* x, const float* enc, const float* mel_bias,
                               const float* enc_bias, const float* sub) {
    const int t = blockIdx.x, i = threadIdx.x;
    const float e = __fadd_rn(enc[(t/8)*256+i],enc_bias[i]);
    const float m = __fadd_rn(x[t*256+i],mel_bias[i]);
    x[t*256+i] = __fadd_rn(m, __fadd_rn(e,sub[(t%8)*256+i]));
}

__device__ __forceinline__ double boundary_sum(double x) {
    __shared__ double partials[8];
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int j = 16; j; j /= 2) x += __shfl_down_sync(0xffffffffu,x,j);
    if (!lane) partials[threadIdx.x/32] = x;
    __syncthreads();
    if (threadIdx.x < 32) {
        x = lane < 8 ? partials[lane] : 0.;
        #pragma unroll
        for (int j = 4; j; j /= 2) x += __shfl_down_sync(0xffffffffu,x,j);
    }
    return x;
}

// Two FP64 passes avoid subtracting nearly equal moments. The reduction
// tree differs from the host's serial loop. Retain the host path on a miss.
template<bool Variance>
__global__ void boundary_partial(const float* x, double* stats) {
    double value = x[blockIdx.x * 256 + threadIdx.x];
    if constexpr (Variance) {
        value -= stats[0];
        value *= value;
    }
    const double total = boundary_sum(value);
    if (!threadIdx.x) stats[2+blockIdx.x] = total;
}

template<bool Variance>
__global__ void boundary_finish(double* stats, int frames) {
    double total = 0.;
    for (int i = threadIdx.x; i < frames; i += 256) total += stats[2+i];
    total = boundary_sum(total);
    if (!threadIdx.x) {
        const double mean = total / (frames*256);
        if constexpr (Variance) stats[1] = 1. / sqrt(mean + 1.e-5);
        else stats[0] = mean;
    }
}

__global__ void boundary_affine(const float* x, float* out, const double* stats,
                                const float* gain, const float* bias) {
    const int i = blockIdx.x*256 + threadIdx.x;
    const float v = __double2float_rn((double(x[i])-stats[0])*stats[1]);
    out[i] = __fadd_rn(__fmul_rn(v,gain[threadIdx.x]),bias[threadIdx.x]);
}

__global__ void boundary_residual(float* x, const float* update, const float* bias) {
    const int i = blockIdx.x*256 + threadIdx.x;
    x[i] = __fadd_rn(x[i],__fadd_rn(update[i],bias[threadIdx.x]));
}

// A warp computes both scores for a single frame, sharing the feature load.
__global__ void boundary_scores(const float* x, float* y, const float* weight,
                                const float* bias, int frames, int* invalid) {
    const int t = blockIdx.x*4 + threadIdx.x/32, lane = threadIdx.x & 31;
    if (t >= frames) return;
    float a = 0.f, b = 0.f;
    #pragma unroll
    for (int c = lane; c < 256; c += 32) {
        const float v = x[t*256+c];
        a = fmaf(v,weight[c],a);
        b = fmaf(v,weight[256+c],b);
    }
    #pragma unroll
    for (int j = 16; j; j /= 2) {
        a += __shfl_down_sync(0xffffffffu,a,j);
        b += __shfl_down_sync(0xffffffffu,b,j);
    }
    if (!lane) {
        a += bias[0]; b += bias[1];
        if (!isfinite(a) || !isfinite(b)) atomicExch(invalid,1);
        y[t*2] = a; y[t*2+1] = b;
    }
}
