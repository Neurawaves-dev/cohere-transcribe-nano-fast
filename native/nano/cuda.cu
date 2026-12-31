#include "nano.hpp"
#include "cuda_policy.hpp"

#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cufft.h>
#include <cuda_runtime.h>
#ifdef NANO_CUDA_Q8_TENSOR_EXPERIMENT
#include <mma.h>
#endif
#include <math_constants.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <memory>
#include <map>
#include <deque>
#include <mutex>
#include <thread>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

namespace nano {
namespace {

constexpr int warp_size = 32;
constexpr int warps_per_block = 4;
constexpr int conversion_threads = 256;
constexpr std::size_t minimum_weight_elements = 256 * 256;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void check(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) + ": " + cublasGetStatusString(status));
    }
}

class DeviceBuffer {
public:
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept
        : pointer(std::exchange(other.pointer, nullptr)), bytes(std::exchange(other.bytes, 0)) {}

    ~DeviceBuffer() {
        if (pointer) {
            cudaFree(pointer);
        }
    }

    void reserve(std::size_t required) {
        if (required <= bytes) {
            return;
        }
        if (pointer) {
            check(cudaFree(pointer), "free CUDA workspace");
            pointer = nullptr;
            bytes = 0;
        }
        check(cudaMalloc(&pointer, required), "allocate CUDA workspace");
        bytes = required;
    }

    template<class T>
    T* data() const {
        return static_cast<T*>(pointer);
    }

    std::size_t size() const { return bytes; }

    void release() {
        if (pointer) {
            cudaFree(pointer);
            pointer = nullptr;
            bytes = 0;
        }
    }

private:
    void* pointer = nullptr;
    std::size_t bytes = 0;
};

#include "cuda_q8.cuh"

__global__ void convert_to_half(const float* input, __half* output, std::size_t size) {
    const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < size) {
        output[index] = __float2half_rn(input[index]);
    }
}


#ifdef NANO_CUDA_FP32GEMM
#include "cuda_boundary.cuh"
// CUDA erff itself can differ from the host in the final bits. Keep the
// original FP32 argument, evaluate erf in double, then round once to FP32.
// Reject a whole block near a binary32 rounding midpoint, on subnormals
// or on non-finite input. This screen is not a proof for every libm/device.
__global__ void boundary_gelu_checked(float* values, const float* bias, int* fallback) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const float x = __fadd_rn(values[idx], bias[threadIdx.x]);
    const float a = __fmul_rn(x, 0.7071067811865475f);
    const double e = ::erf(static_cast<double>(a));
    // A normal binary32 significand drops 52 - 23 = 29 binary64 bits.
    const unsigned tail = static_cast<unsigned>(__double_as_longlong(e)) & 0x1fffffffU;
    if (!isfinite(x) || !isfinite(e) || (x != 0 && (fabsf(a) < 0x1p-126f || fabs(e) < 0x1p-126)) ||
        (tail >= 0x10000000U - 8 && tail <= 0x10000000U + 8))
        atomicExch(fallback, 1);
    values[idx] = __fmul_rn(__fmul_rn(0.5f, x), __fadd_rn(1.0f, __double2float_rn(e)));
}

// Same interleaved (channel, tap) rows as conv1d in alignment.cpp. The
// positive zero at the edges reproduces a value-initialized host Matrix.
__global__ void boundary_patches5(const float* input, float* patches,
                                  int frames, int channels, int dilation) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int frame = blockIdx.y;
    if (col >= channels * 5) return;
    const int source = frame + dilation * (col % 5 - 2);
    patches[frame * channels * 5 + col] =
        source >= 0 && source < frames ? input[source * channels + col / 5] : 0.0f;
}
#endif

// Split-K GEMV: one 128-thread block per output row, block reduction.
__global__ void matrix_vector_splitk(const __half2* weights, const float2* input, float* output,
                                     int pairs, int outputs) {
    __shared__ float warp_sums[4];
    const int row = blockIdx.x;
    if (row >= outputs) return;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const __half2* row_weights = weights + std::size_t(row) * pairs;
    float even = 0.0f, odd = 0.0f;
    for (int column = tid; column < pairs; column += 128) {
        const float2 w = __half22float2(__ldcs(row_weights + column));
        const float2 x = input[column];
        even = fmaf(w.x, x.x, even);
        odd = fmaf(w.y, x.y, odd);
    }
    float sum = even + odd;
    for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (tid == 0) output[row] = (warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3]);
}

// Int8 weight-only GEMV: per-group(64) scales, uint2 loads, 128 threads/row.
__global__ void matrix_vector_i8g64(const int8_t* W, const float* scales, const float* x, float* y,
                                    int K, int rows) {
    const int row = (blockIdx.x * (blockDim.x / 32)) + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const uint2* wrow = reinterpret_cast<const uint2*>(W + std::size_t(row) * K);
    const float* srow = scales + std::size_t(row) * (K / 64);
    const int vecs = K / 8;
    float acc = 0.f;
    for (int v = lane; v < vecs; v += 32) {
        uint2 raw = __ldcs(wrow + v);
        const uint32_t words[2] = {raw.x, raw.y};
        const float4* x4 = reinterpret_cast<const float4*>(x + v * 8);
        float4 xa = x4[0], xb = x4[1];
        const float xs[8] = {xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w};
        float p[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float w = (float)(((int32_t)(words[i >> 2] << (24 - ((i & 3) * 8)))) >> 24);
            p[i & 3] = fmaf(w, xs[i], p[i & 3]);
        }
        float part = (p[0] + p[1]) + (p[2] + p[3]);
        acc = fmaf(part, srow[v >> 3], acc);
    }
    float sum = acc;
    for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) y[row] = sum;
}


// Int8 GEMV with fused RMSNorm scale: weights are pre-folded with the norm
// weights (W' = W * diag(norm_w)); the kernel additionally accumulates
// sum(x^2) over the same elements it loads and applies rsqrt(ssq/K+eps)
// at the end, replacing a separate RMSNorm kernel + activation pass.
__global__ void matrix_vector_i8g64norm(const int8_t* W, const float* scales, const float* x, float* y,
                                        int K, int rows, float eps) {
    const int row = (blockIdx.x * (blockDim.x / 32)) + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const uint2* wrow = reinterpret_cast<const uint2*>(W + std::size_t(row) * K);
    const float* srow = scales + std::size_t(row) * (K / 64);
    const int vecs = K / 8;
    float acc = 0.f;
    float ssq = 0.f;
    for (int v = lane; v < vecs; v += 32) {
        uint2 raw = __ldcs(wrow + v);
        const uint32_t words[2] = {raw.x, raw.y};
        const float4* x4 = reinterpret_cast<const float4*>(x + v * 8);
        float4 xa = x4[0], xb = x4[1];
        const float xs[8] = {xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w};
        float p[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float w = (float)(((int32_t)(words[i >> 2] << (24 - ((i & 3) * 8)))) >> 24);
            p[i & 3] = fmaf(w, xs[i], p[i & 3]);
            ssq = fmaf(xs[i], xs[i], ssq);
        }
        float part = (p[0] + p[1]) + (p[2] + p[3]);
        acc = fmaf(part, srow[v >> 3], acc);
    }
    float sum = acc;
    float ssum = ssq;
    for (int delta = 16; delta > 0; delta /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, delta);
        ssum += __shfl_down_sync(0xffffffffu, ssum, delta);
    }
    if (lane == 0) {
        const float scale = rsqrtf(ssum / static_cast<float>(K) + eps);
        y[row] = sum * scale;
    }
}

// Merged norm-folded i8 GEMV over concatenated weight segments sharing one
// input: warp per output row across [A|B|C] row ranges (C optional, rC=0).
__global__ void matrix_vector_i8g64norm_merged(const int8_t* WA, const float* sA,
                                               const int8_t* WB, const float* sB,
                                               const int8_t* WC, const float* sC,
                                               const float* x, float* y,
                                               int K, int rA, int rB, int rC, float eps) {
    const int row = (blockIdx.x * (blockDim.x / 32)) + threadIdx.x / 32;
    const int rows = rA + rB + rC;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const int8_t* W;
    const float* srow;
    int lrow;
    if (row < rA) { W = WA; srow = sA; lrow = row; }
    else if (row < rA + rB) { W = WB; srow = sB; lrow = row - rA; }
    else { W = WC; srow = sC; lrow = row - rA - rB; }
    const uint2* wrow = reinterpret_cast<const uint2*>(W + std::size_t(lrow) * K);
    const float* srowp = srow + std::size_t(lrow) * (K / 64);
    const int vecs = K / 8;
    float acc = 0.f;
    float ssq = 0.f;
    for (int v = lane; v < vecs; v += 32) {
        uint2 raw = __ldcs(wrow + v);
        const uint32_t words[2] = {raw.x, raw.y};
        const float4* x4 = reinterpret_cast<const float4*>(x + v * 8);
        float4 xa = x4[0], xb = x4[1];
        const float xs[8] = {xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w};
        float pp[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float w = (float)(((int32_t)(words[i >> 2] << (24 - ((i & 3) * 8)))) >> 24);
            pp[i & 3] = fmaf(w, xs[i], pp[i & 3]);
            ssq = fmaf(xs[i], xs[i], ssq);
        }
        acc = fmaf((pp[0] + pp[1]) + (pp[2] + pp[3]), srowp[v >> 3], acc);
    }
    float sum = acc;
    float ssum = ssq;
    for (int delta = 16; delta > 0; delta /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, delta);
        ssum += __shfl_down_sync(0xffffffffu, ssum, delta);
    }
    if (lane == 0) {
        const float scale = rsqrtf(ssum / static_cast<float>(K) + eps);
        y[row] = sum * scale;
    }
}

// A warp owns one output row and reads each pair of FP16 weights coalesced.
// The autoregressive activation stays in FP32 throughout the dot product.
__global__ void transpose_kernel(const float* in, float* out, int rows, int cols) {
    // out [cols][rows] from in [rows][cols], grid-stride over elements
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
    const std::size_t total = static_cast<std::size_t>(rows) * cols;
    for (std::size_t i = idx; i < total; i += stride) {
        const int r = static_cast<int>(i / cols);
        const int c = static_cast<int>(i % cols);
        out[static_cast<std::size_t>(c) * rows + r] = in[i];
    }
}

__global__ void matrix_vector(const __half2* weights, const float2* input, float* output,
                              int pairs, int outputs) {
    const int row = blockIdx.x * warps_per_block + threadIdx.x / warp_size;
    if (row >= outputs) {
        return;
    }
    const int lane = threadIdx.x % warp_size;
    const __half2* row_weights = weights + std::size_t(row) * pairs;
    float even = 0.0f;
    float odd = 0.0f;
    for (int column = lane; column < pairs; column += warp_size) {
        const float2 w = __half22float2(row_weights[column]);
        const float2 x = input[column];
        even = fmaf(w.x, x.x, even);
        odd = fmaf(w.y, x.y, odd);
    }
    float sum = even + odd;
    for (int delta = warp_size / 2; delta > 0; delta /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, delta);
    }
    if (lane == 0) {
        output[row] = sum;
    }
}


__global__ void rms_norm_rows(const float* x, float* y, const float* w, int width, float eps) {
    __shared__ float red[128];
    const float* row = x + std::size_t(blockIdx.x) * width;
    float* out = y + std::size_t(blockIdx.x) * width;
    float s = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) s += row[i] * row[i];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    const float scale = rsqrtf(red[0] / width + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x) out[i] = row[i] * scale * w[i];
}

__global__ void bias_add_rows(float* x, const float* b, std::size_t n, int cols) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] += b[i % cols];
}

__global__ void silu_gateup(float* gu, std::size_t total, int gate_cols) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % gate_cols);
    const std::size_t base = (idx / gate_cols) * (2 * gate_cols);
    const float g = gu[base + c];
    gu[base + c] = g / (1.0f + expf(-g)) * gu[base + gate_cols + c];
}


__global__ void qknorm_rope_rows(float* x, const float* w, const float* cosines,
                                 const float* sines, int heads, int head_dim,
                                 int stride_cols, float eps) {
    __shared__ float red[128];
    const int head = blockIdx.x % heads;
    const int row = blockIdx.x / heads;
    float* seg = x + std::size_t(row) * stride_cols + head * head_dim;
    float s = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) s += seg[i] * seg[i];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    const float scale = rsqrtf(red[0] / head_dim + eps);
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) seg[i] *= scale * w[i];
    __syncthreads();
    const float* crow = cosines + std::size_t(row) * (head_dim / 2);
    const float* srow = sines + std::size_t(row) * (head_dim / 2);
    for (int j = threadIdx.x; j < head_dim / 2; j += blockDim.x) {
        const float a = seg[j];
        const float b = seg[j + head_dim / 2];
        const float c = crow[j];
        const float sn = srow[j];
        seg[j] = a * c - b * sn;
        seg[j + head_dim / 2] = b * c + a * sn;
    }
}

__global__ void softmax_rows_inplace(float* x, int cols) {
    __shared__ float red[128];
    float* row = x + std::size_t(blockIdx.x) * cols;
    float m = -1e30f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) m = fmaxf(m, row[i]);
    red[threadIdx.x] = m;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + stride]);
        __syncthreads();
    }
    m = red[0];
    float s = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float e = expf(row[i] - m);
        row[i] = e;
        s += e;
    }
    red[threadIdx.x] = s;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv = 1.0f / red[0];
    for (int i = threadIdx.x; i < cols; i += blockDim.x) row[i] *= inv;
}

// Single-pass online softmax: elements held in registers, (max,sum) merged
// across threads in shared memory, one read + one write pass over the row.
__global__ void softmax_rows_batched_online(float* x, int rows) {
    __shared__ float sm[128];
    __shared__ float ss[128];
    const int head = blockIdx.x / rows;
    const int q = blockIdx.x % rows;
    float* row = x + std::size_t(head) * rows * rows + std::size_t(q) * rows;
    float v[8];
    float m = -1e30f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = threadIdx.x + 128 * k;
        v[k] = (i < rows) ? row[i] : -1e30f;
        m = fmaxf(m, v[k]);
    }
    float s = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = threadIdx.x + 128 * k;
        if (i < rows) s += expf(v[k] - m);
    }
    sm[threadIdx.x] = m;
    ss[threadIdx.x] = s;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float nm = fmaxf(sm[threadIdx.x], sm[threadIdx.x + stride]);
            ss[threadIdx.x] = ss[threadIdx.x] * expf(sm[threadIdx.x] - nm) +
                              ss[threadIdx.x + stride] * expf(sm[threadIdx.x + stride] - nm);
            sm[threadIdx.x] = nm;
        }
        __syncthreads();
    }
    const float inv = 1.0f / ss[0];
    const float gm = sm[0];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = threadIdx.x + 128 * k;
        if (i < rows) row[i] = expf(v[k] - gm) * inv;
    }
}

__global__ void softmax_rows_batched_passes(float* x, int rows) {
    __shared__ float red[128];
    const int head = blockIdx.x / rows;
    const int q = blockIdx.x % rows;
    float* row = x + std::size_t(head) * rows * rows + std::size_t(q) * rows;
    float m = -1e30f;
    for (int i = threadIdx.x; i < rows; i += blockDim.x) m = fmaxf(m, row[i]);
    red[threadIdx.x] = m;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + stride]);
        __syncthreads();
    }
    m = red[0];
    float s = 0.0f;
    for (int i = threadIdx.x; i < rows; i += blockDim.x) {
        const float e = expf(row[i] - m);
        row[i] = e;
        s += e;
    }
    red[threadIdx.x] = s;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv = 1.0f / red[0];
    for (int i = threadIdx.x; i < rows; i += blockDim.x) row[i] *= inv;
}

__global__ void sigmoid_glu(float* gates, std::size_t total, int cols) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const std::size_t row = idx / cols;
    const int c = static_cast<int>(idx % cols);
    const float s = gates[row * 2 * cols + cols + c];
    gates[row * 2 * cols + c] *= 1.0f / (1.0f + expf(-s));
}

__global__ void depthwise_bn_silu(const float* gates, float* out, const float* w,
                                  const float* bias, const float* mean, const float* var,
                                  const float* gain, const float* shift, int rows, int cols,
                                  int kernel, int pad, int gate_stride) {
    const int row = blockIdx.x;
    float* values = out + std::size_t(row) * cols;
    for (int ch = threadIdx.x; ch < cols; ch += blockDim.x) {
        const float* filter = w + std::size_t(ch) * kernel;
        float sum = 0.0f;
        for (int tap = 0; tap < kernel; ++tap) {
            const int t = row + tap - pad;
            if (t >= 0 && t < rows) sum += gates[std::size_t(t) * gate_stride + ch] * filter[tap];
        }
        const float centered = sum + bias[ch] - mean[ch];
        const float v = centered * (gain[ch] * rsqrtf(var[ch] + 1e-5f)) + shift[ch];
        values[ch] = v / (1.0f + expf(-v));
    }
}


__global__ void logmel_frame_kernel(const float* pcm, const float* window, float* fft_in, int n, int frames){
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = frames * 512;
    if (idx >= total) return;
    const int t = idx / 512;
    const int k = idx % 512;
    float v = 0.f;
    if (k >= 56 && k < 456) {
        const int i = t * 160 - 200 + (k - 56);
        if (i >= 0 && i < n) {
            const float e = (i == 0) ? pcm[0] : pcm[i] - 0.97f * pcm[i - 1];
            v = e * window[k - 56];
        }
    }
    fft_in[idx] = v;
}

__global__ void logmel_powers_kernel(const float2* spec, float* powers, int total){
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float2 c = spec[idx];
    powers[idx] = c.x * c.x + c.y * c.y;
}

__global__ void logmel_log_kernel(float* mel, int total){
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    mel[idx] = logf(mel[idx] + 0x1p-24f);
}

__global__ void logmel_norm_kernel(float* mel, int frames){
    __shared__ double red[256];
    __shared__ double sh_mean, sh_inv;
    const int j = blockIdx.x;
    double s = 0.0;
    for (int t = threadIdx.x; t < frames; t += 256) s += (double)mel[t * 128 + j];
    red[threadIdx.x] = s; __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) sh_mean = red[0] / frames;
    __syncthreads();
    double ss = 0.0;
    for (int t = threadIdx.x; t < frames; t += 256) {
        const double d = (double)mel[t * 128 + j] - sh_mean;
        ss += d * d;
    }
    red[threadIdx.x] = ss; __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) sh_inv = 1.0 / (sqrt(red[0] / (frames - 1)) + 1e-5);
    __syncthreads();
    for (int t = threadIdx.x; t < frames; t += 256) {
        float& v = mel[t * 128 + j];
        v = (float)(((double)v - sh_mean) * sh_inv);
    }
}

__global__ void im2col_kernel(const float* mel, float* patches, int rows, int cols,
                              int out_time, int out_freq) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int total = out_time * out_freq;
    if (idx >= static_cast<std::size_t>(total)) return;
    const int t = static_cast<int>(idx) / out_freq;
    const int f = static_cast<int>(idx) % out_freq;
    float* patch = patches + std::size_t(idx) * 9;
    for (int kt = 0; kt < 3; ++kt) {
        const int it = t * 2 + kt - 1;
        for (int kf = 0; kf < 3; ++kf) {
            const int in_f = f * 2 + kf - 1;
            patch[kt * 3 + kf] = (it >= 0 && it < rows && in_f >= 0 && in_f < cols)
                                     ? mel[std::size_t(it) * cols + in_f]
                                     : 0.0f;
        }
    }
}

__global__ void bias_silu_gateup(float* gu, const float* bias, std::size_t total, int gate_cols) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % gate_cols);
    const std::size_t base = (idx / gate_cols) * (2 * gate_cols);
    const float g = gu[base + c] + bias[c];
    const float u = gu[base + gate_cols + c] + bias[gate_cols + c];
    gu[base + c] = g / (1.0f + expf(-g)) * u;
}

__global__ void bias_sigmoid_glu(float* gates, const float* bias, std::size_t total, int cols) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const std::size_t row = idx / cols;
    const int c = static_cast<int>(idx % cols);
    const std::size_t base = row * 2 * cols;
    const float g = gates[base + c] + bias[c];
    const float s = gates[base + cols + c] + bias[cols + c];
    gates[base + c] = g * (1.0f / (1.0f + expf(-s)));
}

__global__ void silu_elements(float* x, std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = x[i];
        x[i] = g / (1.0f + expf(-g));
    }
}

__global__ void spatial_depthwise_kernel(const float* input, float* output, const float* w,
                                         const float* bias, int time, int freq, int cols,
                                         int out_time, int out_freq) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(out_time) * out_freq * cols;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % cols);
    const int f = static_cast<int>((idx / cols) % out_freq);
    const int t = static_cast<int>(idx / (static_cast<std::size_t>(out_freq) * cols));
    const float* filter = w + std::size_t(c) * 9;
    float sum = 0.0f;
    for (int kt = 0; kt < 3; ++kt) {
        const int it = t * 2 + kt - 1;
        if (it < 0 || it >= time) continue;
        for (int kf = 0; kf < 3; ++kf) {
            const int in_f = f * 2 + kf - 1;
            if (in_f < 0 || in_f >= freq) continue;
            sum += input[(std::size_t(it) * freq + in_f) * cols + c] * filter[kt * 3 + kf];
        }
    }
    output[idx] = sum + bias[c];
}

__global__ void transpose_channels(const float* input, float* output, int time, int freq, int cols) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(time) * freq * cols;
    if (idx >= total) return;
    const int f = static_cast<int>(idx % freq);
    const int c = static_cast<int>((idx / freq) % cols);
    const int t = static_cast<int>(idx / (static_cast<std::size_t>(freq) * cols));
    output[(std::size_t(t) * cols + c) * freq + f] = input[(std::size_t(t) * freq + f) * cols + c];
}


__device__ __forceinline__ float nano_exp_scalar(float x) {
    x = fminf(87.0f, fmaxf(-87.0f, x));
    float fx = floorf(__fma_rn(x, 1.44269504088896341f, 0.5f));
    float r = __fma_rn(-fx, 0.693359375f, x);
    r = __fma_rn(-fx, -2.12194440e-4f, r);
    float y = 1.9875691500e-4f;
    y = __fma_rn(y, r, 1.3981999507e-3f);
    y = __fma_rn(y, r, 8.3334519073e-3f);
    y = __fma_rn(y, r, 4.1665795894e-2f);
    y = __fma_rn(y, r, 1.6666665459e-1f);
    y = __fma_rn(y, r, 5.0000001201e-1f);
    const float z = __fmul_rn(r, r);
    y = __fadd_rn(__fma_rn(y, z, r), 1.0f);
    return __fmul_rn(y, ldexpf(1.0f, static_cast<int>(fx)));
}

__global__ void attn_scores_seq_kernel(const float* q, const float* K, float* scores,
                                       int rows, int heads, int kv_heads, int dim, int past,
                                       int key_width, int lmax) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(rows) * heads * lmax;
    if (idx >= total) return;
    const int tt = static_cast<int>(idx % lmax);
    const int tmp = static_cast<int>(idx / lmax);
    const int head = tmp % heads;
    const int row = tmp / heads;
    const int length = past < 0 ? lmax : past + row + 1;
    float* score = scores + (std::size_t(row) * heads + head) * lmax + tt;
    if (tt >= length) { *score = 0.0f; return; }
    const int group = heads / kv_heads;
    const int koff = (head / group) * dim;
    const float* qq = q + (std::size_t(row) * heads + head) * dim;
    const float* kk = K + std::size_t(tt) * key_width + koff;
    float dot = 0.0f;
    for (int i = 0; i < dim; ++i) dot = __fadd_rn(dot, __fmul_rn(qq[i], kk[i]));
    *score = __fmul_rn(dot, 1.0f / sqrtf(static_cast<float>(dim)));
}

__global__ void attn_softmax_seq_kernel(float* scores, int rows_heads, int length, int lmax) {
    if (threadIdx.x != 0) return;
    float* row = scores + std::size_t(blockIdx.x) * lmax;
    float largest = row[0];
    for (int t = 1; t < length; ++t) largest = fmaxf(largest, row[t]);
    float sum = 0.0f;
    for (int t = 0; t < length; ++t) {
        const float e = nano_exp_scalar(__fsub_rn(row[t], largest));
        row[t] = e;
        sum = __fadd_rn(sum, e);
    }
    for (int t = 0; t < length; ++t) row[t] = __fdiv_rn(row[t], sum);
}

__global__ void attn_output_seq_kernel(const float* scores, const float* V, float* out,
                                       int rows, int heads, int kv_heads, int dim, int past,
                                       int key_width, int lmax) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(rows) * heads * dim;
    if (idx >= total) return;
    const int i = static_cast<int>(idx % dim);
    const int tmp = static_cast<int>(idx / dim);
    const int head = tmp % heads;
    const int row = tmp / heads;
    const int group = heads / kv_heads;
    const int koff = (head / group) * dim;
    const int length = past < 0 ? lmax : past + row + 1;
    const float* sc = scores + (std::size_t(row) * heads + head) * lmax;
    float acc = 0.0f;
    for (int t = 0; t < length; ++t) {
        acc = __fadd_rn(acc, __fmul_rn(sc[t], V[std::size_t(t) * key_width + koff + i]));
    }
    out[std::size_t(row) * heads * dim + head * dim + i] = acc;
}


__device__ __forceinline__ float block_reduce_sum_par(float v, float* smem) {
    for (int delta = 16; delta > 0; delta /= 2) v += __shfl_down_sync(0xffffffffu, v, delta);
    if ((threadIdx.x % 32) == 0) smem[threadIdx.x / 32] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = smem[0];
        for (int i = 1; i < 4; ++i) s += smem[i];
        smem[0] = s;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max_par(float v, float* smem) {
    for (int delta = 16; delta > 0; delta /= 2) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, delta));
    if ((threadIdx.x % 32) == 0) smem[threadIdx.x / 32] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = smem[0];
        for (int i = 1; i < 4; ++i) s = fmaxf(s, smem[i]);
        smem[0] = s;
    }
    __syncthreads();
    return smem[0];
}

// Parallel session attention (single query row): block per (head,key),
// block per head for softmax, block per (head,dim) for output.
__global__ void attn_scores_par_kernel(const float* q, const float* K, float* scores,
                                       int heads, int kv_heads, int dim, int key_width,
                                       int lmax, int length, float scale) {
    __shared__ float red[4];
    const int head = blockIdx.x / length;
    const int tt = blockIdx.x % length;
    const int group = heads / kv_heads;
    const int koff = (head / group) * dim;
    const float* qq = q + head * dim;
    const float* kk = K + std::size_t(tt) * key_width + koff;
    float sum = 0.0f;
    for (int d = threadIdx.x; d < dim; d += 128) sum = fmaf(qq[d], kk[d], sum);
    sum = block_reduce_sum_par(sum, red);
    if (threadIdx.x == 0) scores[head * lmax + tt] = sum * scale;
}

__global__ void attn_softmax_par_kernel(float* scores, int heads, int length, int lmax) {
    __shared__ float red[4];
    const int head = blockIdx.x;
    float* row = scores + head * lmax;
    float mx = -1e30f;
    for (int i = threadIdx.x; i < length; i += 128) mx = fmaxf(mx, row[i]);
    mx = block_reduce_max_par(mx, red);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < length; i += 128) {
        const float e = nano_exp_scalar(row[i] - mx);
        row[i] = e;
        sum += e;
    }
    sum = block_reduce_sum_par(sum, red);
    const float inv = 1.0f / sum;
    for (int i = threadIdx.x; i < length; i += 128) row[i] *= inv;
}

__global__ void attn_output_par_kernel(const float* scores, const float* V, float* out,
                                       int heads, int kv_heads, int dim, int key_width,
                                       int lmax, int length) {
    __shared__ float red[4];
    const int head = blockIdx.x / dim;
    const int i = blockIdx.x % dim;
    const int group = heads / kv_heads;
    const int koff = (head / group) * dim;
    const float* sc = scores + head * lmax;
    float acc = 0.0f;
    for (int t = threadIdx.x; t < length; t += 128) {
        acc = fmaf(sc[t], V[std::size_t(t) * key_width + koff + i], acc);
    }
    acc = block_reduce_sum_par(acc, red);
    if (threadIdx.x == 0) out[head * dim + i] = acc;
}

__global__ void silu_mul_kernel(float* gate, const float* up, std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        const float s = __fdiv_rn(1.0f, __fadd_rn(1.0f, nano_exp_scalar(-g)));
        gate[i] = __fmul_rn(g, __fmul_rn(s, up[i]));
    }
}

__global__ void axpy_kernel(float* x, const float* y, std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __fadd_rn(x[i], y[i]);
}

__global__ void axpy_scaled_kernel(float* x, const float* y, float scale, std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __fadd_rn(x[i], __fmul_rn(scale, y[i]));
}

__global__ void argmax_kernel(const float* x, int* token, int n, int* cursor = nullptr) {
    __shared__ float best_val[256];
    __shared__ int best_idx[256];
    float local_best = -1e30f;
    int local_idx = -1;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (x[i] > local_best) { local_best = x[i]; local_idx = i; }
    }
    best_val[threadIdx.x] = local_best;
    best_idx[threadIdx.x] = local_idx;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float other_val = best_val[threadIdx.x + stride];
            const int other_idx = best_idx[threadIdx.x + stride];
            if (other_val > best_val[threadIdx.x] ||
                (other_val == best_val[threadIdx.x] && other_idx >= 0 &&
                 (best_idx[threadIdx.x] < 0 || other_idx < best_idx[threadIdx.x]))) {
                best_val[threadIdx.x] = other_val;
                best_idx[threadIdx.x] = other_idx;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (cursor) token[++*cursor] = best_idx[0];
        else *token = best_idx[0];
    }
}

__global__ void rms_norm_seq_kernel(const float* x, float* y, const float* w, int width, float eps) {
    __shared__ float red[4];
    float s = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) s = __fadd_rn(s, __fmul_rn(x[i], x[i]));
    s = block_reduce_sum_par(s, red);
    const float scale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(s, static_cast<float>(width)), eps)));
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        y[i] = __fmul_rn(__fmul_rn(x[i], scale), w[i]);
    }
}

__device__ __forceinline__ float block_reduce_sum_8(float v, float* smem) {
    for (int delta = 16; delta > 0; delta /= 2) v += __shfl_down_sync(0xffffffffu, v, delta);
    if ((threadIdx.x % 32) == 0) smem[threadIdx.x / 32] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = smem[0];
        for (int i = 1; i < 8; ++i) s += smem[i];
        smem[0] = s;
    }
    __syncthreads();
    return smem[0];
}
__device__ __forceinline__ float block_reduce_max_8(float v, float* smem) {
    for (int delta = 16; delta > 0; delta /= 2) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, delta));
    if ((threadIdx.x % 32) == 0) smem[threadIdx.x / 32] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = smem[0];
        for (int i = 1; i < 8; ++i) s = fmaxf(s, smem[i]);
        smem[0] = s;
    }
    __syncthreads();
    return smem[0];
}

// Fused split-key single-query attention (dim==64): block per (head, key-chunk)
// computes local softmax stats and unnormalized AV partials; a tiny reduce
// kernel combines chunks. Replaces the 3-kernel parallel attention sequence.
template<int QMODE, bool Dynamic = false>
__global__ void attn_fused2_kernel(const float* q, const float* K, const float* V,
                                   float* out_partial, float* chunk_max, float* chunk_sum,
                                   int heads, int kv_heads, int dim, int key_width,
                                   int length, float scale, int nchunks,
                                   const float* qn_w, const float* cos_row, const float* sin_row, float eps,
                                   const int* cursor = nullptr) {
    if constexpr (Dynamic) {
        const int pos = *cursor;
        length = pos + 1;
        cos_row += pos * 64;
        sin_row += pos * 64;
    }
    __shared__ float scores[128];
    __shared__ float partials[8][128];
    __shared__ float red[8];
    const int chunk = blockIdx.x % nchunks;
    const int head = blockIdx.x / nchunks;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int group = heads / kv_heads;
    const int koff = (head / group) * dim;
    const float* qq = q + head * dim;
    const int k0 = chunk * 128;
    const int k1 = min(k0 + 128, length);
    const int nloc = k1 - k0;

    float qv[4] = {0.f, 0.f, 0.f, 0.f};
    if constexpr (QMODE > 0) {
        float ssq = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane + 32 * j;
            if (d < dim) {
                qv[j] = qq[d];
                ssq = __fadd_rn(ssq, __fmul_rn(qv[j], qv[j]));
            }
        }
        for (int delta = 16; delta > 0; delta /= 2) ssq += __shfl_down_sync(0xffffffffu, ssq, delta);
        ssq = __shfl_sync(0xffffffffu, ssq, 0);
        const float nscale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ssq, static_cast<float>(dim)), eps)));
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane + 32 * j;
            if (d < dim) qv[j] = __fmul_rn(__fmul_rn(qv[j], nscale), qn_w[d]);
        }
        if constexpr (QMODE == 2) {
            #pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int d0 = lane + 32 * jj;
                if (d0 < dim / 2) {
                    const float a = qv[jj];
                    const float b = qv[jj + 2];
                    const float c = cos_row[d0];
                    const float s = sin_row[d0];
                    qv[jj] = __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s));
                    qv[jj + 2] = __fadd_rn(__fmul_rn(b, c), __fmul_rn(a, s));
                }
            }
        }
    }
    for (int t = warp; t < nloc; t += 8) {
        const float* kk = K + std::size_t(k0 + t) * key_width + koff;
        float s = 0.f;
        if constexpr (QMODE > 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = lane + 32 * j;
                if (d < dim) s = fmaf(qv[j], kk[d], s);
            }
        } else {
            for (int d = lane; d < dim; d += 32) s = fmaf(qq[d], kk[d], s);
        }
        for (int delta = 16; delta > 0; delta /= 2) s += __shfl_down_sync(0xffffffffu, s, delta);
        if (lane == 0) scores[t] = s * scale;
    }
    __syncthreads();
    float mx = -1e30f;
    for (int i = tid; i < nloc; i += 256) mx = fmaxf(mx, scores[i]);
    mx = block_reduce_max_8(mx, red);
    float sum = 0.f;
    for (int i = tid; i < nloc; i += 256) {
        const float e = nano_exp_scalar(scores[i] - mx);
        scores[i] = e;
        sum += e;
    }
    sum = block_reduce_sum_8(sum, red);
    __syncthreads();
    float acc4[4] = {0.f, 0.f, 0.f, 0.f};
    const float* vbase = V + koff;
    for (int t = warp; t < nloc; t += 8) {
        const float pp = scores[t];
        const float* vv = vbase + std::size_t(k0 + t) * key_width;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane + 32 * j;
            if (d < dim) acc4[j] = fmaf(pp, vv[d], acc4[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane + 32 * j;
        if (d < dim) partials[warp][d] = acc4[j];
    }
    __syncthreads();
    if (tid < dim) {
        float acc = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += partials[w][tid];
        out_partial[(std::size_t(blockIdx.x) * 128) + tid] = Dynamic && nchunks == 1 ? acc/sum : acc;
    }
    if (tid == 0 && (!Dynamic || nchunks != 1)) {
        chunk_max[blockIdx.x] = mx;
        chunk_sum[blockIdx.x] = sum;
    }
}

__global__ void convert_f32_f16_kernel(const float* in, __half* out, std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}

// Fused split-key attention with FP16 cross KV (chunk=128): same structure as
// attn_fused2_kernel but K/V loads are FP16 (halved KV traffic from DRAM).
template<int QMODE, bool Dynamic = false>
__global__ void attn_fused2_fp16_kernel(const float* q, const __half* K, const __half* V,
                                   float* out_partial, float* chunk_max, float* chunk_sum,
                                   int heads, int kv_heads, int dim, int key_width,
                                   int length, float scale, int nchunks,
                                   const float* qn_w, const float* cos_row, const float* sin_row, float eps,
                                   const int* frames = nullptr) {
    if constexpr (Dynamic) length = *frames;

    __shared__ float scores[128];
    __shared__ float partials[8][128];
    __shared__ float red[8];
    const int chunk = blockIdx.x % nchunks;
    const int head = blockIdx.x / nchunks;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int group = heads / kv_heads;
    const int koff = (head / group) * dim;
    const float* qq = q + head * dim;
    const int k0 = chunk * 128;
    const int k1 = min(k0 + 128, length);
    const int nloc = k1 - k0;

    float qv[4] = {0.f, 0.f, 0.f, 0.f};
    if constexpr (QMODE > 0) {
        float ssq = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane + 32 * j;
            if (d < dim) {
                qv[j] = qq[d];
                ssq = __fadd_rn(ssq, __fmul_rn(qv[j], qv[j]));
            }
        }
        for (int delta = 16; delta > 0; delta /= 2) ssq += __shfl_down_sync(0xffffffffu, ssq, delta);
        ssq = __shfl_sync(0xffffffffu, ssq, 0);
        const float nscale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ssq, static_cast<float>(dim)), eps)));
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane + 32 * j;
            if (d < dim) qv[j] = __fmul_rn(__fmul_rn(qv[j], nscale), qn_w[d]);
        }
        if constexpr (QMODE == 2) {
            #pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int d0 = lane + 32 * jj;
                if (d0 < dim / 2) {
                    const float a = qv[jj];
                    const float b = qv[jj + 2];
                    const float c = cos_row[d0];
                    const float s = sin_row[d0];
                    qv[jj] = __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s));
                    qv[jj + 2] = __fadd_rn(__fmul_rn(b, c), __fmul_rn(a, s));
                }
            }
        }
    }
    for (int t = warp; t < nloc; t += 8) {
        const __half* kk = K + std::size_t(k0 + t) * key_width + koff;
        float s = 0.f;
        if constexpr (QMODE > 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = lane + 32 * j;
                if (d < dim) s = fmaf(qv[j], __half2float(kk[d]), s);
            }
        } else {
            for (int d = lane; d < dim; d += 32) s = fmaf(qq[d], __half2float(kk[d]), s);
        }
        for (int delta = 16; delta > 0; delta /= 2) s += __shfl_down_sync(0xffffffffu, s, delta);
        if (lane == 0) scores[t] = s * scale;
    }
    __syncthreads();
    float mx = -1e30f;
    for (int i = tid; i < nloc; i += 256) mx = fmaxf(mx, scores[i]);
    mx = block_reduce_max_8(mx, red);
    float sum = 0.f;
    for (int i = tid; i < nloc; i += 256) {
        const float e = nano_exp_scalar(scores[i] - mx);
        scores[i] = e;
        sum += e;
    }
    sum = block_reduce_sum_8(sum, red);
    __syncthreads();
    float acc4[4] = {0.f, 0.f, 0.f, 0.f};
    const __half* vbase = V + koff;
    for (int t = warp; t < nloc; t += 8) {
        const float pp = scores[t];
        const __half* vv = vbase + std::size_t(k0 + t) * key_width;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane + 32 * j;
            if (d < dim) acc4[j] = fmaf(pp, __half2float(vv[d]), acc4[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane + 32 * j;
        if (d < dim) partials[warp][d] = acc4[j];
    }
    __syncthreads();
    if (tid < dim) {
        float acc = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += partials[w][tid];
        out_partial[(std::size_t(blockIdx.x) * 128) + tid] = acc;
    }
    if (tid == 0) {
        chunk_max[blockIdx.x] = mx;
        chunk_sum[blockIdx.x] = sum;
    }
}

__global__ void attn_fused2_reduce(const float* out_partial, const float* chunk_max,
                                   const float* chunk_sum, float* out,
                                   int heads, int dim, int nchunks) {
    const int head = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= dim) return;
    float gmax = -1e30f;
    for (int c = 0; c < nchunks; ++c) gmax = fmaxf(gmax, chunk_max[head * nchunks + c]);
    float total = 0.f, acc = 0.f;
    for (int c = 0; c < nchunks; ++c) {
        const float w = expf(chunk_max[head * nchunks + c] - gmax);
        total += chunk_sum[head * nchunks + c] * w;
        acc += out_partial[(std::size_t(head * nchunks + c) * 128) + d] * w;
    }
    out[head * dim + d] = acc / total;
}

__global__ void qknorm_rope_seq_kernel(float* x, const float* w, const float* cosines,
                                       const float* sines, int heads, int head_dim,
                                       int stride_cols, float eps, int pos_offset) {
    __shared__ float red[4];
    const int head = blockIdx.x % heads;
    const int row = blockIdx.x / heads;
    float* seg = x + std::size_t(row) * stride_cols + head * head_dim;
    float s = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) s = __fadd_rn(s, __fmul_rn(seg[i], seg[i]));
    s = block_reduce_sum_par(s, red);
    const float scale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(s, static_cast<float>(head_dim)), eps)));
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) seg[i] = __fmul_rn(__fmul_rn(seg[i], scale), w[i]);
    __syncthreads();
    const float* crow = cosines + std::size_t(row + pos_offset) * (head_dim / 2);
    const float* srow = sines + std::size_t(row + pos_offset) * (head_dim / 2);
    for (int j = threadIdx.x; j < head_dim / 2; j += blockDim.x) {
        const float a = seg[j];
        const float b = seg[j + head_dim / 2];
        seg[j] = __fsub_rn(__fmul_rn(a, crow[j]), __fmul_rn(b, srow[j]));
        seg[j + head_dim / 2] = __fadd_rn(__fmul_rn(b, crow[j]), __fmul_rn(a, srow[j]));
    }
}


// Model-specialized cache writer: one CTA per K/V head, exact K arithmetic,
// direct stores to the final cache row. V is copied unchanged in parallel.
__global__ void decoder_cache_write(const float* raw_k, const float* raw_v,
                                    float* cache_k, float* cache_v,
                                    const float* weight, const float* cos_row,
                                    const float* sin_row, int dim, float eps, const int* cursor = nullptr) {
    if (cursor) {
        const int pos = *cursor;
        cache_k += pos * 512;
        cache_v += pos * 512;
        cos_row += pos * 64;
        sin_row += pos * 64;
    }
    __shared__ float sums[4];
    const int i = threadIdx.x;
    const int base = blockIdx.x * dim;
    const float k = i < dim ? raw_k[base + i] : 0.f;
    const float sum = block_reduce_sum_par(__fmul_rn(k, k), sums);
    if (i < dim) cache_v[base + i] = raw_v[base + i];
    if (i >= dim / 2) return;
    const float scale = __fdiv_rn(1.f, sqrtf(__fadd_rn(__fdiv_rn(sum, float(dim)), eps)));
    const float a = __fmul_rn(__fmul_rn(k, scale), weight[i]);
    const int j = i + dim / 2;
    const float b = __fmul_rn(__fmul_rn(raw_k[base + j], scale), weight[j]);
    const float c = cos_row[i], s = sin_row[i];
    cache_k[base + i] = __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s));
    cache_k[base + j] = __fadd_rn(__fmul_rn(b, c), __fmul_rn(a, s));
}

__global__ void qknorm_seq_kernel(float* x, const float* w, int heads, int head_dim,
                                  int stride_cols, float eps) {
    __shared__ float red[4];
    const int head = blockIdx.x % heads;
    const int row = blockIdx.x / heads;
    float* seg = x + std::size_t(row) * stride_cols + head * head_dim;
    float s = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) s = __fadd_rn(s, __fmul_rn(seg[i], seg[i]));
    s = block_reduce_sum_par(s, red);
    const float scale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(s, static_cast<float>(head_dim)), eps)));
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) seg[i] = __fmul_rn(__fmul_rn(seg[i], scale), w[i]);
}

void launch_conversion(const float* input, __half* output, std::size_t size) {
    const unsigned int blocks = (size + conversion_threads - 1) / conversion_threads;
    convert_to_half<<<blocks, conversion_threads>>>(input, output, size);
    check(cudaGetLastError(), "launch CUDA FP32 to FP16 conversion");
}

#include "cuda_q8_decoder.cuh"

struct FusedFF {
    DeviceBuffer w;
    DeviceBuffer b;
    DeviceBuffer wt;
};

class Backend {
public:
    struct LtAttnArm {
        cublasLtMatmulDesc_t op = nullptr;
        cublasLtMatrixLayout_t Ad = nullptr, Bd = nullptr, Cd = nullptr;
        cublasLtMatmulAlgo_t algo{};
        bool ok = false;
    };
    struct I8Weight {
        DeviceBuffer w;
        DeviceBuffer scales;
        bool ok = false;
    };
    Backend() {
        int count = 0;
        check(cudaGetDeviceCount(&count), "enumerate CUDA devices");
        std::vector<cuda_policy::Device> visible;
        visible.reserve(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            cudaDeviceProp properties{};
            check(cudaGetDeviceProperties(&properties, i), "read CUDA device properties");
            int compute_mode = 0;
            check(cudaDeviceGetAttribute(&compute_mode, cudaDevAttrComputeMode, i),
                  "read CUDA device compute mode");
            visible.push_back({i, properties.name, properties.major, properties.minor,
                properties.warpSize, properties.maxThreadsPerBlock,
                properties.sharedMemPerBlock, compute_mode == cudaComputeModeProhibited});
        }
        // CUDA enumerates only process-visible ordinals (including CUDA_VISIBLE_DEVICES).
        // Never accidentally choose a different compatible GPU on a multi-GPU host.
        device = cuda_policy::select_device(visible, std::getenv("NANO_CUDA_DEVICE"));
        const auto& selected = visible.at(static_cast<std::size_t>(device));
        device_name = selected.name;
        device_major = selected.major;
        device_minor = selected.minor;
#ifdef NANO_CUDA_SM75_EXPERIMENT
        constexpr bool built_optimized = true;
#else
        constexpr bool built_optimized = false;
#endif
        const auto decision = cuda_policy::decide_mode(selected, built_optimized,
                                                       std::getenv("NANO_CUDA_SM75"));
        const char* tensor_env = std::getenv("NANO_CUDA_Q8_TENSOR");
        const bool tensor_requested = tensor_env && std::strcmp(tensor_env, "1") == 0;
        if (tensor_env && !tensor_requested && std::strcmp(tensor_env, "0") != 0)
            throw std::invalid_argument("NANO_CUDA_Q8_TENSOR must be 0 or 1");
        if (tensor_requested) {
#ifndef NANO_CUDA_Q8_TENSOR_EXPERIMENT
            throw std::runtime_error("T4 Tensor Core experiment not built; set NANO_CUDA_Q8_TENSOR_EXPERIMENT=ON");
#else
            // Require an explicitly selected stock CUDA-core policy so the
            // paired experiment changes only the material projection path.
            const char* sm75_env = std::getenv("NANO_CUDA_SM75");
            if (!sm75_env || std::strcmp(sm75_env, "0") || decision.mode != cuda_policy::Mode::Stock)
                throw std::invalid_argument("T4 Tensor Core experiment requires NANO_CUDA_SM75=0");
            if (selected.major != 7 || selected.minor != 5 ||
                (selected.name != "Tesla T4" && selected.name != "NVIDIA Tesla T4" && selected.name != "NVIDIA T4"))
                throw std::runtime_error("INT8 Tensor Core experiment is unqualified outside NVIDIA T4 (SM75)");
#endif
        }
        check(cudaSetDevice(device), "select Nano CUDA device");
        // Probe an actual device kernel image before loading a model. In particular,
        // a user-selected real-only build may not contain code for this device.
        cudaFuncAttributes attributes{};
        check(cudaFuncGetAttributes(&attributes, convert_to_half),
              "load Nano CUDA kernel (check CMAKE_CUDA_ARCHITECTURES and driver/PTX support)");
        std::size_t free_memory = 0, total_memory = 0;
        check(cudaMemGetInfo(&free_memory, &total_memory), "read selected CUDA device memory");
#ifdef NANO_CUDA_SM75_EXPERIMENT
        q8.configure_mode(decision.mode);
#endif
        std::fprintf(stderr,
            "CUDA selected device=\"%s\" visible_ordinal=%d sm=%d%d free_mib=%zu total_mib=%zu "
            "optimized_built=%d requested=%s mode=%s reason=\"%s\"\n",
            device_name.c_str(), device, device_major, device_minor,
            free_memory >> 20, total_memory >> 20, int(built_optimized), decision.request,
            cuda_policy::mode_name(decision.mode), decision.reason);
#ifdef NANO_CUDA_Q8_TENSOR_EXPERIMENT
        if (tensor_requested) {
            // Also validate the experimental kernel image before loading weights.
            check(cudaFuncGetAttributes(&attributes, q8_tensor_tile<Q8Op::Linear>),
                  "load T4 INT8 Tensor Core experimental kernel");
            q8.configure_tensor(true);
        }
#endif
        if (tensor_requested)
            std::fprintf(stderr, "CUDA Q8 tensor requested=1 mode=experimental-t4-int8-wmma (unqualified; stock pair and decoder paths)\n");
        check(cublasCreate(&blas), "create CUDA cuBLAS handle");
        const char* lt_env = std::getenv("NANO_CUDA_LT");
        use_lt = !(lt_env && lt_env[0] == '0' && lt_env[1] == '\0');
        if (use_lt) {
            if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) { lt = nullptr; use_lt = false; }
            else {
                lt_ws_size = 8u << 20;
                lt_ws.reserve(lt_ws_size);
            }
        }
        const char* attn_env = std::getenv("NANO_CUDA_ATTN_LT");
        attn_lt_mode = (attn_env && attn_env[0] == '0' && attn_env[1] == '\0') ? 0
                       : (attn_env && attn_env[0] == '1' && attn_env[1] == '\0') ? 1 : 2;
        const char* pin_env = std::getenv("NANO_PINNED_COPY");
        use_pinned_copy = !(pin_env && pin_env[0] == '0' && pin_env[1] == '\0');
        const char* i8_env = std::getenv("NANO_CUDA_I8GEMV");
        use_i8gemv = !(i8_env && i8_env[0] == '0' && i8_env[1] == '\0');
        const char* nf_env = std::getenv("NANO_DECODER_NORMFOLD");
        use_normfold = !(nf_env && nf_env[0] == '0' && nf_env[1] == '\0');
        const char* af_env = std::getenv("NANO_DECODER_ATTN_FUSED");
        use_attn_fused = !(af_env && af_env[0] == '0' && af_env[1] == '\0');
        {
            const char* sel_env = std::getenv("NANO_LT_SELECT");
            lt_select_mode = (sel_env && sel_env[0] == '0' && sel_env[1] == '\0') ? 0
                             : (sel_env && sel_env[0] == '1' && sel_env[1] == '\0') ? 1 : 2;
        }
        const char* ak_env = std::getenv("NANO_DECODER_ATTN_FP16KV");
        use_attn_fp16kv = !(ak_env && ak_env[0] == '0' && ak_env[1] == '\0');
        const char* qf_env = std::getenv("NANO_DECODER_QFUSE");
        use_qfuse = !(qf_env && qf_env[0] == '0' && qf_env[1] == '\0');
        const char* so_env = std::getenv("NANO_ENCODER_SOFTMAX_ONLINE");
        use_softmax_online = !(so_env && so_env[0] == '0' && so_env[1] == '\0');
        const char* mg_env = std::getenv("NANO_DECODER_MERGED_GEMV");
        use_merged_gemv = !(mg_env && mg_env[0] == '0' && mg_env[1] == '\0');
        const char* fe_env = std::getenv("NANO_ENCODER_FUSED_ELEM");
        use_fused_elem = !(fe_env && fe_env[0] == '0' && fe_env[1] == '\0');
    }

    ~Backend() {
        if (resident_heads || resident_misses)
            std::fprintf(stderr,"CUDA resident boundary calls=%zu fallbacks=%zu\n",resident_heads,resident_misses);
        if (boundary_chains || boundary_fallbacks) {
            std::fprintf(stderr, "CUDA boundary chain calls=%zu fallbacks=%zu hidden_roundtrip=%zu\n",
                         boundary_chains, boundary_fallbacks, boundary_chain_bytes);
        }
        if (boundary_patch_calls) {
            std::fprintf(stderr, "CUDA boundary patches calls=%zu raw_h2d=%zu avoided_h2d=%zu\n",
                         boundary_patch_calls, boundary_input_bytes, 4 * boundary_input_bytes);
        }
        std::fprintf(stderr,
                     "CUDA linear device=\"%s\" sm=%d%d gemm=%zu matvec=%zu cpu_fallback=%zu tensors=%zu fp16_weight_bytes=%zu\n",
                     device_name.c_str(), device_major, device_minor,
                     gemm_calls, matvec_calls, fallback_calls, weights.size(), weight_bytes);
        cudaSetDevice(device);
        for (auto& kv : lt_attn_arms) {
            LtAttnArm& arm = kv.second;
            if (arm.op) {
                cublasLtMatrixLayoutDestroy(arm.Ad);
                cublasLtMatrixLayoutDestroy(arm.Bd);
                cublasLtMatrixLayoutDestroy(arm.Cd);
                cublasLtMatmulDescDestroy(arm.op);
            }
        }
        if (pinned_buf) cudaFreeHost(pinned_buf);
        if (fft_plan) cufftDestroy(fft_plan);
        cublasDestroy(blas);
        if (lt) cublasLtDestroy(lt);
    }


    void warm_lt_clocks() {
        if (lt_warmed || !lt || !lt_ws.data<void>()) return;
        lt_warmed = true;
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 0.08) {
            for (int i = 0; i < 16; ++i) cudaMemsetAsync(lt_ws.data<void>(), 0x3f, lt_ws_size, 0);
            cudaDeviceSynchronize();
        }
    }

    // cuBLASLt path (env NANO_CUDA_LT=1): heuristic algo cached per shape.
    bool lt_gemm(int N, int M, int K, const float* W, int ldW,
                 const float* X, int ldX, float* Y, int ldY, bool transA = true, bool timed_search = true) {
        if (!use_lt || !lt) return false;
        const auto key = std::make_tuple(N, M, K, ldW, ldX, ldY, transA ? 1 : 0);
        cublasLtMatmulAlgo_t algo;
        auto it = lt_algos.find(key);
        if (it == lt_algos.end()) {
            cublasLtMatmulDesc_t op;
            if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
            cublasOperation_t ta = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
            if (cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) != CUBLAS_STATUS_SUCCESS) { cublasLtMatmulDescDestroy(op); return false; }
            cublasLtMatrixLayout_t Ad, Bd, Cd;
            if (transA) cublasLtMatrixLayoutCreate(&Ad, CUDA_R_32F, K, N, ldW);
            else cublasLtMatrixLayoutCreate(&Ad, CUDA_R_32F, N, K, ldW);
            cublasLtMatrixLayoutCreate(&Bd, CUDA_R_32F, K, M, ldX);
            cublasLtMatrixLayoutCreate(&Cd, CUDA_R_32F, N, M, ldY);
            cublasLtMatmulPreference_t pref;
            cublasLtMatmulPreferenceCreate(&pref);
            cublasLtMatmulHeuristicResult_t results[16];
            int returned = 0;
            auto hs = cublasLtMatmulAlgoGetHeuristic(lt, op, Ad, Bd, Cd, Cd, pref, 16, results, &returned);
            cublasLtMatmulPreferenceDestroy(pref);
            if (hs != CUBLAS_STATUS_SUCCESS || returned == 0) {
                cublasLtMatrixLayoutDestroy(Ad);
                cublasLtMatrixLayoutDestroy(Bd);
                cublasLtMatrixLayoutDestroy(Cd);
                cublasLtMatmulDescDestroy(op);
                return false;
            }
            // Algo selection per shape (warmup absorbs the cost). Mode 0:
            // heuristic[0] deterministic. Mode 1: legacy sequential timed.
            // Mode 2: warm clocks, then round-robin timed reps (median) —
            // removes cold-clock ordering bias in sequential selection.
            {
                const float alpha0 = 1.0f, beta0 = 0.0f;
                algo = results[0].algo;
                if (lt_select_mode == 2 && timed_search) {
                    warm_lt_clocks();
                    std::vector<std::vector<double>> tms(returned);
                    for (int rep = 0; rep < 7; ++rep) {
                        for (int i = 0; i < returned; ++i) {
                            auto runlt = [&]() {
                                return cublasLtMatmul(lt, op, &alpha0, W, Ad, X, Bd, &beta0, Y, Cd, Y, Cd,
                                                      &results[i].algo, lt_ws.data<void>(), lt_ws_size, nullptr);
                            };
                            if (runlt() != CUBLAS_STATUS_SUCCESS) { cudaGetLastError(); continue; }
                            if (cudaDeviceSynchronize() != cudaSuccess) continue;
                            const auto t0 = std::chrono::steady_clock::now();
                            const bool ok = (runlt() == CUBLAS_STATUS_SUCCESS);
                            cudaDeviceSynchronize();
                            if (!ok) continue;
                            tms[i].push_back(std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0).count());
                        }
                    }
                    double best_ms = 1e30;
                    for (int i = 0; i < returned; ++i) {
                        if (tms[i].empty()) continue;
                        std::vector<double> v = tms[i];
                        std::sort(v.begin(), v.end());
                        const double ms = v[v.size() / 2];
                        if (ms < best_ms) { best_ms = ms; algo = results[i].algo; }
                    }
                } else if (lt_select_mode == 1 && timed_search) {
                    double best_ms = 1e30;
                    for (int i = 0; i < returned; ++i) {
                        auto runlt = [&]() {
                            return cublasLtMatmul(lt, op, &alpha0, W, Ad, X, Bd, &beta0, Y, Cd, Y, Cd,
                                                  &results[i].algo, lt_ws.data<void>(), lt_ws_size, nullptr);
                        };
                        if (runlt() != CUBLAS_STATUS_SUCCESS) { cudaGetLastError(); continue; }
                        if (cudaDeviceSynchronize() != cudaSuccess) continue;
                        const auto t0 = std::chrono::steady_clock::now();
                        bool ok = true;
                        for (int rep = 0; rep < 3; ++rep) ok = ok && (runlt() == CUBLAS_STATUS_SUCCESS);
                        if (!ok || cudaDeviceSynchronize() != cudaSuccess) continue;
                        const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count() / 3.0;
                        if (ms < best_ms) { best_ms = ms; algo = results[i].algo; }
                    }
                }
            }
            cublasLtMatrixLayoutDestroy(Ad);
            cublasLtMatrixLayoutDestroy(Bd);
            cublasLtMatrixLayoutDestroy(Cd);
            cublasLtMatmulDescDestroy(op);
            lt_algos.emplace(key, algo);
        } else {
            algo = it->second;
        }
        cublasLtMatmulDesc_t op;
        if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
        cublasOperation_t ta = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
        cublasLtMatrixLayout_t Ad, Bd, Cd;
        if (transA) cublasLtMatrixLayoutCreate(&Ad, CUDA_R_32F, K, N, ldW);
        else cublasLtMatrixLayoutCreate(&Ad, CUDA_R_32F, N, K, ldW);
        cublasLtMatrixLayoutCreate(&Bd, CUDA_R_32F, K, M, ldX);
        cublasLtMatrixLayoutCreate(&Cd, CUDA_R_32F, N, M, ldY);
        const float alpha = 1.0f, beta = 0.0f;
        auto st = cublasLtMatmul(lt, op, &alpha, W, Ad, X, Bd, &beta, Y, Cd, Y, Cd, &algo,
                                 lt_ws.data<void>(), lt_ws_size, nullptr);
        cublasLtMatrixLayoutDestroy(Ad);
        cublasLtMatrixLayoutDestroy(Bd);
        cublasLtMatrixLayoutDestroy(Cd);
        cublasLtMatmulDescDestroy(op);
        return st == CUBLAS_STATUS_SUCCESS;
    }


    void ensure_pinned(std::size_t bytes) {
        if (bytes <= pinned_cap) return;
        if (pinned_buf) cudaFreeHost(pinned_buf);
        pinned_buf = nullptr;
        pinned_cap = 0;
        check(cudaHostAlloc(&pinned_buf, bytes, cudaHostAllocDefault), "allocate pinned staging buffer");
        pinned_cap = bytes;
    }

    void copy_h2d(void* dev, const void* host, std::size_t bytes) {
        if (!use_pinned_copy || bytes == 0) {
            check(cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice), "copy host to device");
            return;
        }
        ensure_pinned(bytes);
        std::memcpy(pinned_buf, host, bytes);
        check(cudaMemcpyAsync(dev, pinned_buf, bytes, cudaMemcpyHostToDevice, 0), "async copy host to device");
    }

    void copy_d2h(void* host, const void* dev, std::size_t bytes) {
        if (!use_pinned_copy || bytes == 0) {
            check(cudaMemcpy(host, dev, bytes, cudaMemcpyDeviceToHost), "copy device to host");
            return;
        }
        ensure_pinned(bytes);
        check(cudaMemcpyAsync(pinned_buf, dev, bytes, cudaMemcpyDeviceToHost, 0), "async copy device to host");
        check(cudaStreamSynchronize(0), "synchronize pinned copy-out");
        std::memcpy(host, pinned_buf, bytes);
    }

    // Persistent-descriptor cuBLASLt arms for encoder attention scores/AV.
    // kind: 0=scores TN per-head, 1=AV NN per-head, 2=scores TN batched, 3=AV batched.
    LtAttnArm* lt_attn_arm(int kind, int rows, int head_dim, int width,
                           const float* A, const float* B, float* C) {
        const auto key = std::make_tuple(kind, rows, head_dim, width);
        auto it = lt_attn_arms.find(key);
        if (it != lt_attn_arms.end()) return it->second.ok ? &it->second : nullptr;
        if (!use_lt || !lt) return nullptr;
        LtAttnArm arm;
        auto cleanup = [&]() {
            if (arm.op) {
                cublasLtMatrixLayoutDestroy(arm.Ad);
                cublasLtMatrixLayoutDestroy(arm.Bd);
                cublasLtMatrixLayoutDestroy(arm.Cd);
                cublasLtMatmulDescDestroy(arm.op);
                arm.op = nullptr;
            }
            lt_attn_arms.emplace(key, arm);
            return static_cast<LtAttnArm*>(nullptr);
        };
        if (cublasLtMatmulDescCreate(&arm.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return cleanup();
        cublasOperation_t ta = (kind == 0 || kind == 2) ? CUBLAS_OP_T : CUBLAS_OP_N;
        if (cublasLtMatmulDescSetAttribute(arm.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) != CUBLAS_STATUS_SUCCESS) return cleanup();
        const bool batched = kind >= 2;
        const bool scores = kind == 0 || kind == 2;
        if (scores) {
            cublasLtMatrixLayoutCreate(&arm.Ad, CUDA_R_32F, head_dim, rows, width);
            cublasLtMatrixLayoutCreate(&arm.Bd, CUDA_R_32F, head_dim, rows, width);
            cublasLtMatrixLayoutCreate(&arm.Cd, CUDA_R_32F, rows, rows, rows);
        } else {
            cublasLtMatrixLayoutCreate(&arm.Ad, CUDA_R_32F, head_dim, rows, width);
            cublasLtMatrixLayoutCreate(&arm.Bd, CUDA_R_32F, rows, rows, rows);
            cublasLtMatrixLayoutCreate(&arm.Cd, CUDA_R_32F, head_dim, rows, width);
        }
        if (batched) {
            const int32_t bc = width / head_dim;
            const int64_t s_slice = head_dim;
            const int64_t s_scores = static_cast<int64_t>(rows) * rows;
            const int64_t strides[3] = {scores ? s_slice : s_slice,
                                        scores ? s_slice : s_scores,
                                        scores ? s_scores : s_slice};
            cublasLtMatrixLayout_t lays[3] = {arm.Ad, arm.Bd, arm.Cd};
            for (int i = 0; i < 3; ++i) {
                cublasLtMatrixLayoutSetAttribute(lays[i], CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
                cublasLtMatrixLayoutSetAttribute(lays[i], CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strides[i], sizeof(strides[i]));
            }
        }
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        std::size_t wb = lt_ws_size;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wb, sizeof(wb));
        cublasLtMatmulHeuristicResult_t results[16];
        int returned = 0;
        auto hs = cublasLtMatmulAlgoGetHeuristic(lt, arm.op, arm.Ad, arm.Bd, arm.Cd, arm.Cd, pref, 16, results, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        if (hs != CUBLAS_STATUS_SUCCESS || returned == 0) return cleanup();
        const float alpha0 = 1.0f, beta0 = 0.0f;
        bool found = false;
        arm.algo = results[0].algo;
        if (lt_select_mode == 2) {
            warm_lt_clocks();
            std::vector<std::vector<double>> tms(returned);
            for (int rep = 0; rep < 7; ++rep) {
                for (int i = 0; i < returned; ++i) {
                    auto runlt = [&]() {
                        return cublasLtMatmul(lt, arm.op, &alpha0, A, arm.Ad, B, arm.Bd, &beta0, C, arm.Cd, C, arm.Cd,
                                              &results[i].algo, lt_ws.data<void>(), lt_ws_size, nullptr);
                    };
                    if (runlt() != CUBLAS_STATUS_SUCCESS) { cudaGetLastError(); continue; }
                    if (cudaDeviceSynchronize() != cudaSuccess) continue;
                    const auto t0 = std::chrono::steady_clock::now();
                    const bool ok = (runlt() == CUBLAS_STATUS_SUCCESS);
                    cudaDeviceSynchronize();
                    if (!ok) continue;
                    tms[i].push_back(std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count());
                }
            }
            double best_ms = 1e30;
            for (int i = 0; i < returned; ++i) {
                if (tms[i].empty()) continue;
                std::vector<double> v = tms[i];
                std::sort(v.begin(), v.end());
                const double ms = v[v.size() / 2];
                if (ms < best_ms) { best_ms = ms; arm.algo = results[i].algo; found = true; }
            }
        } else if (lt_select_mode == 1) {
            double best_ms = 1e30;
            for (int i = 0; i < returned; ++i) {
                auto runlt = [&]() {
                    return cublasLtMatmul(lt, arm.op, &alpha0, A, arm.Ad, B, arm.Bd, &beta0, C, arm.Cd, C, arm.Cd,
                                          &results[i].algo, lt_ws.data<void>(), lt_ws_size, nullptr);
                };
                if (runlt() != CUBLAS_STATUS_SUCCESS) { cudaGetLastError(); continue; }
                if (cudaDeviceSynchronize() != cudaSuccess) continue;
                const auto t0 = std::chrono::steady_clock::now();
                bool ok = true;
                for (int r = 0; r < 3; ++r) ok = ok && (runlt() == CUBLAS_STATUS_SUCCESS);
                if (!ok || cudaDeviceSynchronize() != cudaSuccess) continue;
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count() / 3.0;
                if (ms < best_ms) { best_ms = ms; arm.algo = results[i].algo; found = true; }
            }
        } else {
            found = true;
        }
        if (!found) return cleanup();
        arm.ok = true;
        auto [iter, inserted] = lt_attn_arms.emplace(key, arm);
        return &iter->second;
    }

    bool lt_attn_call(LtAttnArm* arm, const float* alpha, const float* A, const float* B, float* C) {
        if (!arm || !arm->ok) return false;
        const float beta0 = 0.0f;
        auto st = cublasLtMatmul(lt, arm->op, alpha, A, arm->Ad, B, arm->Bd, &beta0, C, arm->Cd, C, arm->Cd,
                                 &arm->algo, lt_ws.data<void>(), lt_ws_size, nullptr);
        if (st != CUBLAS_STATUS_SUCCESS) { cudaGetLastError(); return false; }
        return true;
    }

    const float* transposed_for(const Tensor& w) {
        auto it = weights_t2.find(&w);
        if (it != weights_t2.end()) return it->second.data<float>();
        if (w.shape.size() < 2) return nullptr;
        const int N = w.shape[0];
        if (N <= 0 || w.data.size() % static_cast<std::size_t>(N) != 0) return nullptr;
        const int K = static_cast<int>(w.data.size() / static_cast<std::size_t>(N));
        std::vector<float> wt(static_cast<std::size_t>(N) * K);
        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k)
                wt[static_cast<std::size_t>(k) * N + n] = w.data[static_cast<std::size_t>(n) * K + k];
        DeviceBuffer buf;
        try {
            buf.reserve(wt.size() * sizeof(float));
            check(cudaMemcpy(buf.data<float>(), wt.data(), wt.size() * sizeof(float), cudaMemcpyHostToDevice),
                  "upload transposed weight");
        } catch (const std::exception&) {
            cudaGetLastError();
            return nullptr;
        }
        const float* ptr = buf.data<float>();
        weights_t2.emplace(&w, std::move(buf));
        weights_f32.erase(&w);
        return ptr;
    }

    void gemm_tn_tensor(int N, int M, int K, const Tensor& w, const float* X, int ldX,
                        float* Y, int ldY, const char* what) {
        if (w.packed()) {
            if (N != w.shape[0] || K != w.shape[1] || ldY != N)
                throw std::runtime_error("Invalid CUDA Q8 matrix stride");
            q8.linear(w, X, M, ldX, Y);
            return;
        }
        if (use_lt && M >= 64 && w.shape.size() >= 2 &&
            static_cast<std::size_t>(N) * static_cast<std::size_t>(K) >= (1u << 19) &&
            w.data.size() == static_cast<std::size_t>(N) * K) {
            if (const float* Wt = transposed_for(w)) {
                if (lt_gemm(N, M, K, Wt, N, X, ldX, Y, ldY, false)) return;
                const float alpha = 1.0f, beta = 0.0f;
                check(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, Wt, N, X, ldX,
                                  &beta, Y, ldY), what);
                return;
            }
        }
        const float* W = cached_weights_f32(w);
        sgemm_tn(N, M, K, W, K, X, ldX, Y, ldY, what, nullptr);
    }

    void sgemm_tn(int N, int M, int K, const float* W, int ldW,
                  const float* X, int ldX, float* Y, int ldY, const char* what,
                  const float* Wt = nullptr) {
        if (use_lt && Wt && ldW == K) {
            if (lt_gemm(N, M, K, Wt, N, X, ldX, Y, ldY, false)) return;
            const float alpha = 1.0f, beta = 0.0f;
            check(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, Wt, N, X, ldX,
                              &beta, Y, ldY), what);
            return;
        }
        if (lt_gemm(N, M, K, W, ldW, X, ldX, Y, ldY)) return;
        const float alpha = 1.0f, beta = 0.0f;
        check(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, W, ldW, X, ldX,
                          &beta, Y, ldY), what);
    }

    bool linear(const Matrix& input, const Tensor& weight, const Tensor* bias, Matrix& output,
                int patch_dilation = 0, const Tensor* pw = nullptr, const Tensor* pw_bias = nullptr,
                Matrix* verify_hidden = nullptr) {
        const std::lock_guard<std::mutex> lock(mutex);
        // Small projections stay on the CPU to avoid PCIe copies and GPU launch latency.
        const bool matvec = input.rows == 1;
        if (input.rows <= 0 || (!weight.packed() && weight.data.size() < minimum_weight_elements) || (matvec && input.cols % 2)) {
            ++fallback_calls;
            return false;
        }
        int current_device = -1;
        check(cudaGetDevice(&current_device), "read current CUDA device");
        if (current_device != device) {
            check(cudaSetDevice(device), "select CUDA device for linear");
        }

#ifdef NANO_CUDA_FP32GEMM
        const __half* device_weights = matvec && !weight.packed() ? cached_weights(weight) : nullptr;
#else
        const __half* device_weights = weight.packed() ? nullptr : cached_weights(weight);
#endif
        const std::size_t input_bytes = input.data.size() * sizeof(float);
        const std::size_t output_bytes = output.data.size() * sizeof(float);
        const int taps = patch_dilation ? 5 : 1;
        float_workspace.reserve(input_bytes * taps);
        device_output.reserve(output_bytes);
        const float* device_input = float_workspace.data<float>();
#ifdef NANO_CUDA_FP32GEMM
        if (patch_dilation) {
            // Only cuda_boundary_conv5 supplies this path. The 256-wide
            // destination fits the 128/256-wide source; stream 0 orders the
            // expansion before cuBLAS overwrites it. No new device buffer.
            check(cudaMemcpy(device_output.data<float>(), input.data.data(), input_bytes, cudaMemcpyHostToDevice),
                  "copy CUDA raw boundary activation");
            const dim3 grid((input.cols * taps + 255) / 256, input.rows);
            boundary_patches5<<<grid, 256>>>(device_output.data<float>(), float_workspace.data<float>(),
                                             input.rows, input.cols, patch_dilation);
            check(cudaGetLastError(), "expand CUDA boundary patches");
            ++boundary_patch_calls;
            boundary_input_bytes += input_bytes;
        } else
#endif
        {
            check(cudaMemcpy(float_workspace.data<float>(), input.data.data(), input_bytes, cudaMemcpyHostToDevice),
                  "copy CUDA linear activation to device");
        }
        if (weight.packed()) {
            q8.linear(weight, device_input, input.rows, input.cols, device_output.data<float>());
        } else if (matvec) {
            const int blocks = (output.cols + warps_per_block - 1) / warps_per_block;
            matrix_vector<<<blocks, warp_size * warps_per_block>>>(
                reinterpret_cast<const __half2*>(device_weights), reinterpret_cast<const float2*>(device_input),
                device_output.data<float>(), input.cols / 2, output.cols);
            check(cudaGetLastError(), "launch CUDA FP16 weight matrix-vector product");
        } else {
#ifdef NANO_CUDA_FP32GEMM
            gemm_tn_tensor(output.cols, input.rows, input.cols * taps, weight, device_input, input.cols * taps,
                           device_output.data<float>(), output.cols, "cuBLAS FP32 matrix product");
#else
            half_workspace.reserve(input.data.size() * sizeof(__half));
            auto* half_input = half_workspace.data<__half>();
            launch_conversion(device_input, half_input, input.data.size());
            // Y = X W^T in row-major memory is Y^T = W X^T in cuBLAS column-major order.
            const float alpha = 1.0f;
            const float beta = 0.0f;
            check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, output.cols, input.rows, input.cols,
                               &alpha, device_weights, CUDA_R_16F, input.cols, half_input, CUDA_R_16F,
                               input.cols, &beta, device_output.data<float>(), CUDA_R_32F, output.cols,
                               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                  "cuBLAS FP16 matrix product with FP32 accumulation");
#endif
        }

        const float* source = device_output.data<float>();
#ifdef NANO_CUDA_FP32GEMM
        if (pw) {
            // Only 256-wide checkpoint blocks with five taps are eligible.
            // Their patches are dead after GEMM; reuse these bytes first for
            // the fallback flag and then for the pointwise projection.
            int* flag = float_workspace.data<int>();
            check(cudaMemsetAsync(flag, 0, sizeof(int), 0), "reset boundary rounding flag");
            const float* bias_d = cached_weights_f32(*bias);
            boundary_gelu_checked<<<input.rows, 256>>>(device_output.data<float>(), bias_d, flag);
            check(cudaGetLastError(), "launch checked CUDA boundary GELU");
            int uncertain = 0;
            check(cudaMemcpy(&uncertain, flag, sizeof(int), cudaMemcpyDeviceToHost),
                  "read boundary rounding flag");
            if (uncertain) {
                ++boundary_fallbacks;
                return false; // caller still owns the pristine normalized input
            }
            if (verify_hidden) {
                *verify_hidden = Matrix(input.rows, 256);
                check(cudaMemcpy(verify_hidden->data.data(), source, output_bytes, cudaMemcpyDeviceToHost),
                      "copy boundary GELU for diagnostic comparison");
            }
            gemm_tn_tensor(256, input.rows, 256, *pw, source, 256, float_workspace.data<float>(), 256,
                           "CUDA boundary pointwise product");
            source = float_workspace.data<float>();
            bias = pw_bias;
            ++boundary_chains;
            boundary_chain_bytes += 2 * output_bytes;
            ++gemm_calls;
        }
#endif
        check(cudaMemcpy(output.data.data(), source, output_bytes, cudaMemcpyDeviceToHost),
              "copy CUDA linear output to host");
        if (bias) {
            for (int t = 0; t < output.rows; ++t) {
                float* values = output.row(t);
                for (int col = 0; col < output.cols; ++col) {
                    values[col] += bias->data[col];
                }
            }
        }
        if (matvec) {
            ++matvec_calls;
        } else {
            ++gemm_calls;
        }
        return true;
    }


    bool pre_encode_impl(const Matrix* mel, const float* mel_dev_in, int mel_frames,
                    const Tensor& conv0_w, const Tensor& conv0_b,
                    const Tensor& sd1_w, const Tensor& sd1_b, const Tensor& proj3_w,
                    const Tensor& proj3_b, const Tensor& sd2_w, const Tensor& sd2_b,
                    const Tensor& proj6_w, const Tensor& proj6_b, const Tensor& out_w,
                    const Tensor& out_b, Matrix* output) {
        const int mel_rows = mel ? mel->rows : mel_frames;
        const int mel_cols = mel ? mel->cols : 128;
        const auto pointwise_ok = [](const Tensor& w) {
            return w.shape.size() == 2 ||
                   (w.shape.size() == 4 && w.shape[2] == 1 && w.shape[3] == 1);
        };
        if (device < 0 || (!mel && !mel_dev_in) || mel_rows <= 0 || mel_cols <= 0 || conv0_w.shape.size() != 4 ||
            sd1_w.shape.size() != 4 || sd2_w.shape.size() != 4 ||
            !pointwise_ok(proj3_w) || !pointwise_ok(proj6_w) || out_w.shape.size() != 2) {
            return false;
        }
        const int c0 = conv0_w.shape[0];
        const int out3 = proj3_w.shape[0];
        const int out6 = proj6_w.shape[0];
        const int width_out = out_w.shape[0];
        const int t0 = (mel_rows + 1) / 2;
        const int f0 = (mel_cols + 1) / 2;
        const int t1 = (t0 + 1) / 2;
        const int f1 = (f0 + 1) / 2;
        const int t2 = (t1 + 1) / 2;
        const int f2 = (f1 + 1) / 2;
        if (conv0_w.shape[2] != 3 || conv0_w.shape[3] != 3 ||
            conv0_w.data.size() != static_cast<std::size_t>(c0) * 9 ||
            sd1_w.data.size() != static_cast<std::size_t>(c0) * 9 ||
            conv0_b.data.size() != static_cast<std::size_t>(c0) ||
            sd1_b.data.size() != static_cast<std::size_t>(c0) ||
            proj3_w.shape[1] != c0 || proj3_b.data.size() != static_cast<std::size_t>(out3) ||
            sd2_w.data.size() != static_cast<std::size_t>(out3) * 9 ||
            sd2_b.data.size() != static_cast<std::size_t>(out3) ||
            proj6_w.shape[1] != out3 || proj6_b.data.size() != static_cast<std::size_t>(out6) ||
            out_w.shape[1] != out6 * f2 || out_b.data.size() != static_cast<std::size_t>(width_out)) {
            return false;
        }
        int current_device = -1;
        check(cudaGetDevice(&current_device), "read current CUDA device");
        if (current_device != device) {
            check(cudaSetDevice(device), "select CUDA device for pre-encode");
        }
        const float* b_conv0 = cached_weights_f32(conv0_b);
        const float* w_sd1 = cached_weights_f32(sd1_w);
        const float* b_sd1 = cached_weights_f32(sd1_b);
        const float* b_proj3 = cached_weights_f32(proj3_b);
        const float* w_sd2 = cached_weights_f32(sd2_w);
        const float* b_sd2 = cached_weights_f32(sd2_b);
        const float* b_proj6 = cached_weights_f32(proj6_b);
        const float* b_out = cached_weights_f32(out_b);
        const int rows0 = t0 * f0;
        const int rows1 = t1 * f1;
        const int rows2 = t2 * f2;
        if (!mel_dev_in) ff_input.reserve(mel->data.size() * sizeof(float));
        const bool paired = out_w.packed() && mel_cols == 128 && c0 == 256 && out3 == 256 && out6 == 256;
        if (!paired) pf_patches.reserve(static_cast<std::size_t>(rows0) * 9 * sizeof(float));
        // Reuse pf_a for the alignment workspace after the frontend.
        const size_t boundary_bytes = size_t(mel_rows)*2048*sizeof(float) +
                                      (mel_rows+2)*sizeof(double)+sizeof(int);
        const size_t feature_bytes = size_t(std::max({paired ? 0 : rows0*c0,rows1*out3,rows2*out6}))*sizeof(float);
        pf_a.reserve(paired ? std::max(feature_bytes,boundary_bytes) : feature_bytes);
        pf_b.reserve(static_cast<std::size_t>(std::max(rows1 * c0, rows2 * out3)) * sizeof(float));
        if (!paired) pf_flat.reserve(static_cast<std::size_t>(t2) * out6 * f2 * sizeof(float));
        const std::size_t state_bytes = static_cast<std::size_t>(t2) * width_out * sizeof(float);
        if (output) ff_output.reserve(state_bytes);
        else enc_x.reserve(state_bytes);
        float* device_mel = mel_dev_in ? const_cast<float*>(mel_dev_in) : ff_input.data<float>();
        float* device_patches = pf_patches.data<float>();
        float* fa = pf_a.data<float>();
        float* fb = pf_b.data<float>();
        float* device_flat = pf_flat.data<float>();
        float* device_state = output ? ff_output.data<float>() : enc_x.data<float>();
        if (!mel_dev_in) {
            check(cudaMemcpy(device_mel, mel->data.data(), mel->data.size() * sizeof(float),
                             cudaMemcpyHostToDevice),
                  "copy mel input to device");
        }
        auto launch_bias_silu = [&](float* x, std::size_t total, const float* bias, int cols) {
            if (paired && cols == 256) {
                q8_bias_silu256<<<total/256,256>>>(x,bias);
                return;
            }
            const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
            bias_add_rows<<<blocks, 256>>>(x, bias, total, cols);
            silu_elements<<<blocks, 256>>>(x, total);
        };
        if (paired) {
            q8_frontend_pair<<<dim3(8,(t1+3)/4,8),256>>>(device_mel,cached_weights_f32(conv0_w),
                                                        b_conv0,w_sd1,b_sd1,fb,mel_rows);
            check(cudaGetLastError(),"launch paired Q8 frontend");
        } else {
            im2col_kernel<<<(rows0 + 255) / 256, 256>>>(device_mel, device_patches, mel_rows,
                                                        mel_cols, t0, f0);
            check(cudaGetLastError(), "launch im2col");
            gemm_tn_tensor(c0, rows0, 9, conv0_w, device_patches, 9, fa, c0, "cuBLAS mel convolution");
            launch_bias_silu(fa, static_cast<std::size_t>(rows0) * c0, b_conv0, c0);
            check(cudaGetLastError(), "launch mel bias/SiLU");
            spatial_depthwise_kernel<<<(rows1 * c0 + 255) / 256, 256>>>(
                fa, fb, w_sd1, b_sd1, t0, f0, c0, t1, f1);
            check(cudaGetLastError(), "launch spatial depthwise 1");
        }
        gemm_tn_tensor(out3, rows1, c0, proj3_w, fb, c0, fa, out3, "cuBLAS projection 3");
        launch_bias_silu(fa, static_cast<std::size_t>(rows1) * out3, b_proj3, out3);
        check(cudaGetLastError(), "launch projection3 bias/SiLU");
        spatial_depthwise_kernel<<<(rows2 * out3 + 255) / 256, 256>>>(
            fa, fb, w_sd2, b_sd2, t1, f1, out3, t2, f2);
        check(cudaGetLastError(), "launch spatial depthwise 2");
        gemm_tn_tensor(out6, rows2, out3, proj6_w, fb, out3, fa, out6, "cuBLAS projection 6");
        if (paired) {
            q8.frontend(fa,b_proj6,t2,out_w,b_out,device_state);
        } else {
            launch_bias_silu(fa, static_cast<std::size_t>(rows2) * out6, b_proj6, out6);
            check(cudaGetLastError(), "launch projection6 bias/SiLU");
            transpose_channels<<<(rows2 * out6 + 255) / 256, 256>>>(fa, device_flat, t2, f2, out6);
            check(cudaGetLastError(), "launch channel transpose");
            const int flat_cols = out6 * f2;
            gemm_tn_tensor(width_out, t2, flat_cols, out_w, device_flat, flat_cols, device_state, width_out, "cuBLAS frontend output projection");
            {
                const std::size_t total = static_cast<std::size_t>(t2) * width_out;
                const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
                bias_add_rows<<<blocks, 256>>>(device_state, b_out, total, width_out);
                check(cudaGetLastError(), "launch frontend output bias");
            }
        }
        if (output) {
            *output = Matrix(t2, width_out);
            check(cudaMemcpy(output->data.data(), device_state,
                             state_bytes,
                             cudaMemcpyDeviceToHost),
                  "copy encoder state to host");
        } else {
            enc_rows = t2;
            enc_cols = width_out;
            enc_valid = true;
        }
        return true;
    }

    bool pre_encode(const Matrix& mel, const Tensor& conv0_w, const Tensor& conv0_b,
                    const Tensor& sd1_w, const Tensor& sd1_b, const Tensor& proj3_w,
                    const Tensor& proj3_b, const Tensor& sd2_w, const Tensor& sd2_b,
                    const Tensor& proj6_w, const Tensor& proj6_b, const Tensor& out_w,
                    const Tensor& out_b, Matrix& output) {
        const std::lock_guard<std::mutex> lock(mutex);
        return pre_encode_impl(&mel, nullptr, 0, conv0_w, conv0_b, sd1_w, sd1_b, proj3_w,
                               proj3_b, sd2_w, sd2_b, proj6_w, proj6_b, out_w, out_b, &output);
    }

    bool logmel_frontend_resident(const float* pcm, std::size_t pcm_n,
                                  const Tensor& window, const Tensor& filter,
                                  const Tensor& conv0_w, const Tensor& conv0_b,
                                  const Tensor& sd1_w, const Tensor& sd1_b,
                                  const Tensor& proj3_w, const Tensor& proj3_b,
                                  const Tensor& sd2_w, const Tensor& sd2_b,
                                  const Tensor& proj6_w, const Tensor& proj6_b,
                                  const Tensor& out_w, const Tensor& out_b,
                                  Matrix* mel_out, double* feature_s) {
        const std::lock_guard<std::mutex> lock(mutex);
        if (device < 0 || !pcm || pcm_n < 320 || window.data.size() != 400 ||
            filter.data.size() != static_cast<std::size_t>(128) * 257) {
            return false;
        }
        const int frames = static_cast<int>(pcm_n / 160);
        int current_device = -1;
        check(cudaGetDevice(&current_device), "read current CUDA device");
        if (current_device != device) {
            check(cudaSetDevice(device), "select CUDA device for device log-mel");
        }
        const auto t_start = std::chrono::steady_clock::now();
        enc_valid = false;
        ff_input.reserve(pcm_n * sizeof(float));
        copy_h2d(ff_input.data<float>(), pcm, pcm_n * sizeof(float));
        const float* pcm_dev = ff_input.data<float>();
        logmel_fft.reserve(static_cast<std::size_t>(frames) * 512 * sizeof(float));
        logmel_spec.reserve(static_cast<std::size_t>(frames) * 257 * sizeof(cufftComplex));
        logmel_pw.reserve(static_cast<std::size_t>(frames) * 257 * sizeof(float));
        logmel_mel.reserve(static_cast<std::size_t>(frames) * 128 * sizeof(float));
        logmel_frame_kernel<<<(frames * 512 + 255) / 256, 256>>>(
            pcm_dev, cached_weights_f32(window), logmel_fft.data<float>(),
            static_cast<int>(pcm_n), frames);
        check(cudaGetLastError(), "launch log-mel framing");
        if (fft_plan_frames != frames) {
            if (fft_plan) cufftDestroy(fft_plan);
            fft_plan = 0;
            if (cufftPlan1d(&fft_plan, 512, CUFFT_R2C, frames) != CUFFT_SUCCESS) return false;
            fft_plan_frames = frames;
        }
        if (cufftExecR2C(fft_plan, logmel_fft.data<float>(), logmel_spec.data<cufftComplex>()) != CUFFT_SUCCESS) {
            return false;
        }
        logmel_powers_kernel<<<(frames * 257 + 255) / 256, 256>>>(
            reinterpret_cast<const float2*>(logmel_spec.data<cufftComplex>()),
            logmel_pw.data<float>(), frames * 257);
        check(cudaGetLastError(), "launch log-mel powers");
        if (fb_src != &filter) {
            fb_dev.reserve(static_cast<std::size_t>(128) * 257 * sizeof(float));
            check(cudaMemcpy(fb_dev.data<float>(), filter.data.data(),
                             static_cast<std::size_t>(128) * 257 * sizeof(float), cudaMemcpyHostToDevice),
                  "upload log-mel filterbank");
            std::vector<float> fb_t(static_cast<std::size_t>(128) * 257);
            for (int n = 0; n < 128; ++n)
                for (int k = 0; k < 257; ++k) fb_t[k * 128 + n] = filter.data[n * 257 + k];
            fb_t_dev.reserve(static_cast<std::size_t>(128) * 257 * sizeof(float));
            check(cudaMemcpy(fb_t_dev.data<float>(), fb_t.data(),
                             static_cast<std::size_t>(128) * 257 * sizeof(float), cudaMemcpyHostToDevice),
                  "upload transposed log-mel filterbank");
            fb_src = &filter;
        }
        sgemm_tn(128, frames, 257, fb_dev.data<float>(), 257, logmel_pw.data<float>(), 257,
                 logmel_mel.data<float>(), 128, "log-mel filterbank product", fb_t_dev.data<float>());
        logmel_log_kernel<<<(frames * 128 + 255) / 256, 256>>>(logmel_mel.data<float>(), frames * 128);
        check(cudaGetLastError(), "launch log-mel log");
        logmel_norm_kernel<<<128, 256>>>(logmel_mel.data<float>(), frames);
        check(cudaGetLastError(), "launch log-mel normalize");
        if (feature_s || mel_out) {
            check(cudaDeviceSynchronize(), "synchronize log-mel");
            if (feature_s) {
                *feature_s = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_start).count();
            }
        }
        if (mel_out) {
            *mel_out = Matrix(frames, 128);
            copy_d2h(mel_out->data.data(), logmel_mel.data<float>(),
                     static_cast<std::size_t>(frames) * 128 * sizeof(float));
        }
        return pre_encode_impl(nullptr, logmel_mel.data<float>(), frames, conv0_w, conv0_b,
                               sd1_w, sd1_b, proj3_w, proj3_b, sd2_w, sd2_b, proj6_w, proj6_b,
                               out_w, out_b, nullptr);
    }


    void upload_q8(const int8_t* bytes, size_t size, size_t offset, size_t total, size_t matrices) {
        const std::lock_guard<std::mutex> lock(mutex);
        check(cudaSetDevice(device), "select device for CUDA Q8 upload");
        q8.upload(bytes, size, offset, total, matrices);
    }

    void decode_q8(const Model& model, const Matrix& encoder, const std::vector<int>& prompt,
                   int limit, int eos, std::vector<int>& generated, uint64_t ticket) {
        const std::lock_guard<std::mutex> lock(mutex);
        check(cudaSetDevice(device), "select device for CUDA Q8 decoder");
        if (ticket && ticket != pending_ticket) throw std::runtime_error("Expired CUDA encoder handoff");
        pending_ticket = 0;
        q8_decoder.run(q8, model, encoder, ticket ? final_rows : Q8Rows{},
                       ticket ? final_frames : encoder.rows, prompt, limit, eos, generated,
                       [this](const Tensor& w) { return cached_weights_f32(w); });
    }

    bool decode_continue(const Model& model, const std::vector<DevKvRef>& self_kv,
                         const std::vector<DevKvRef>& cross_kv, const Matrix& cos_all,
                         const Matrix& sin_all, int heads, int kv_heads, int dim, float eps,
                         int initial_pos, int first_token, int max_steps, int eos_id,
                         std::vector<int>& generated_out) {
        const std::lock_guard<std::mutex> lock(mutex);
        const int layers = static_cast<int>(self_kv.size());
        if (device < 0 || layers <= 0 || static_cast<int>(cross_kv.size()) != layers ||
            cos_all.rows != sin_all.rows || cos_all.cols != dim / 2 ||
            initial_pos < 0 || initial_pos + max_steps > 1024 || max_steps < 0) {
            return false;
        }
        const std::string prefix = "transf_decoder._decoder";
        const Tensor& embedding = model.get(prefix + ".embedding.token_embedding.weight");
        if (embedding.shape.size() != 2) return false;
        const int width = embedding.shape[1];
        const int vocab = embedding.shape[0];
        const int kv_width = kv_heads * dim;
        const int cross_width = heads * dim;
        struct LayerW {
            const Tensor *sn, *q, *k, *v, *qn, *kn, *o;
            const Tensor *cn, *cq, *cqn, *co;
            const Tensor *fn, *gate, *up, *down;
        };
        std::vector<LayerW> LW;
        LW.reserve(layers);
        int gate_cols = 0;
        for (int layer = 0; layer < layers; ++layer) {
            const std::string path = prefix + ".layers." + std::to_string(layer);
            const std::string self = path + ".self_attention";
            const std::string cross = path + ".cross_attention";
            LayerW w{&model.get(path + ".self_norm.weight"),
                     &model.get(self + ".q_proj.weight"),
                     &model.get(self + ".k_proj.weight"),
                     &model.get(self + ".v_proj.weight"),
                     &model.get(self + ".q_norm.weight"),
                     &model.get(self + ".k_norm.weight"),
                     &model.get(self + ".o_proj.weight"),
                     &model.get(path + ".cross_norm.weight"),
                     &model.get(cross + ".q_proj.weight"),
                     &model.get(cross + ".q_norm.weight"),
                     &model.get(cross + ".o_proj.weight"),
                     &model.get(path + ".ffn_norm.weight"),
                     &model.get(path + ".ffn.gate_proj.weight"),
                     &model.get(path + ".ffn.up_proj.weight"),
                     &model.get(path + ".ffn.down_proj.weight")};
            if (w.gate->shape.size() != 2 || w.gate->shape[1] != width) return false;
            if (layer == 0) gate_cols = w.gate->shape[0];
            if (w.gate->shape[0] != gate_cols || w.up->shape[0] != gate_cols ||
                w.down->shape[0] != width || w.down->shape[1] != gate_cols ||
                self_kv[layer].k->cols != kv_width || cross_kv[layer].k->cols != cross_width ||
                cross_kv[layer].k->rows > 1024 || self_kv[layer].k->rows < initial_pos) {
                return false;
            }
            LW.push_back(w);
        }
        const Tensor& final_norm = model.get(prefix + ".final_norm.weight");
        int current_device = -1;
        check(cudaGetDevice(&current_device), "read current CUDA device");
        if (current_device != device) {
            check(cudaSetDevice(device), "select CUDA device for decoder session");
        }
        DeviceBuffer dx, dh, dq, dkt, dvt, dattn, dgate, dup, dlogits, dtoken, dcos, dsin, dscores;
        DeviceBuffer dpart, dcmx, dcsum;
        dx.reserve(static_cast<std::size_t>(width) * sizeof(float));
        dh.reserve(static_cast<std::size_t>(width) * sizeof(float));
        dq.reserve(static_cast<std::size_t>(width + 2 * kv_width) * sizeof(float));
        dattn.reserve(static_cast<std::size_t>(width) * sizeof(float));
        dgate.reserve(static_cast<std::size_t>(2 * gate_cols) * sizeof(float));
        dup.reserve(static_cast<std::size_t>(gate_cols) * sizeof(float));
        dlogits.reserve(static_cast<std::size_t>(vocab) * sizeof(float));
        dtoken.reserve(sizeof(int));
        dcos.reserve(cos_all.data.size() * sizeof(float));
        dsin.reserve(sin_all.data.size() * sizeof(float));
        dscores.reserve(static_cast<std::size_t>(heads) * 1024 * sizeof(float));
        dpart.reserve(static_cast<std::size_t>(heads) * 16 * 128 * sizeof(float));
        dcmx.reserve(static_cast<std::size_t>(heads) * 16 * sizeof(float));
        dcsum.reserve(static_cast<std::size_t>(heads) * 16 * sizeof(float));
        float* x = dx.data<float>();
        float* h = dh.data<float>();
        float* q = dq.data<float>();
        float* ktmp = q + width;
        float* vtmp = ktmp + kv_width;
        float* attn_out = dattn.data<float>();
        float* gate = dgate.data<float>();
        float* up = gate + gate_cols;
        float* logits = dlogits.data<float>();
        int* token_ptr = dtoken.data<int>();
        float* scores = dscores.data<float>();
        check(cudaMemcpy(dcos.data<float>(), cos_all.data.data(),
                         cos_all.data.size() * sizeof(float), cudaMemcpyHostToDevice),
              "upload rotary cosines");
        check(cudaMemcpy(dsin.data<float>(), sin_all.data.data(),
                         sin_all.data.size() * sizeof(float), cudaMemcpyHostToDevice),
              "upload rotary sines");
        const bool packed = embedding.packed();
        const auto emb_q8 = packed ? q8.view(embedding,false) : Q8View{};
        const float* emb_f32 = packed ? nullptr : cached_weights_f32(embedding);
        std::vector<DeviceBuffer> selfK(layers), selfV(layers), crossK(layers), crossV(layers);
        std::vector<DeviceBuffer> crossK16(layers), crossV16(layers);
        for (int layer = 0; layer < layers; ++layer) {
            const int cap = self_kv[layer].k->rows;
            selfK[layer].reserve(static_cast<std::size_t>(cap) * kv_width * sizeof(float));
            selfV[layer].reserve(static_cast<std::size_t>(cap) * kv_width * sizeof(float));
            if (initial_pos > 0) {
                const std::size_t bytes = static_cast<std::size_t>(initial_pos) * kv_width * sizeof(float);
                check(cudaMemcpy(selfK[layer].data<float>(), self_kv[layer].k->data.data(), bytes,
                                 cudaMemcpyHostToDevice),
                      "upload self K prefix");
                check(cudaMemcpy(selfV[layer].data<float>(), self_kv[layer].v->data.data(), bytes,
                                 cudaMemcpyHostToDevice),
                      "upload self V prefix");
            }
            const int te = cross_kv[layer].k->rows;
            crossK[layer].reserve(static_cast<std::size_t>(te) * cross_width * sizeof(float));
            crossV[layer].reserve(static_cast<std::size_t>(te) * cross_width * sizeof(float));
            check(cudaMemcpy(crossK[layer].data<float>(), cross_kv[layer].k->data.data(),
                             static_cast<std::size_t>(te) * cross_width * sizeof(float),
                             cudaMemcpyHostToDevice),
                  "upload cross K");
            check(cudaMemcpy(crossV[layer].data<float>(), cross_kv[layer].v->data.data(),
                             static_cast<std::size_t>(te) * cross_width * sizeof(float),
                             cudaMemcpyHostToDevice),
                  "upload cross V");
            if (use_attn_fp16kv) {
                crossK16[layer].reserve(static_cast<std::size_t>(te) * cross_width * sizeof(__half));
                crossV16[layer].reserve(static_cast<std::size_t>(te) * cross_width * sizeof(__half));
                const std::size_t total_cv = static_cast<std::size_t>(te) * cross_width;
                const unsigned int cv_blocks = static_cast<unsigned int>((total_cv + 255) / 256);
                convert_f32_f16_kernel<<<cv_blocks, 256>>>(crossK[layer].data<float>(),
                                                           crossK16[layer].data<__half>(), total_cv);
                convert_f32_f16_kernel<<<cv_blocks, 256>>>(crossV[layer].data<float>(),
                                                           crossV16[layer].data<__half>(), total_cv);
                check(cudaGetLastError(), "convert cross KV to FP16");
            }
        }
        const float* cos_dev = dcos.data<float>();
        const float* sin_dev = dsin.data<float>();

    // Optional per-category CUDA-event profiling of the session loop.
    struct SessProf {
        enum { CAT = 5, RING = 4096 };
        cudaEvent_t starts[CAT][RING];
        cudaEvent_t ends[CAT][RING];
        int idx[CAT] = {};
        double total[CAT] = {};
        long cnt[CAT] = {};
        bool on = false;
        void init() {
            on = std::getenv("NANO_PROFILE_CUDA") != nullptr;
            if (!on) return;
            for (int c = 0; c < CAT; ++c)
                for (int i = 0; i < RING; ++i) {
                    cudaEventCreate(&starts[c][i]);
                    cudaEventCreate(&ends[c][i]);
                }
        }
        void flush(int c) {
            if (!idx[c]) return;
            cudaDeviceSynchronize();
            for (int i = 0; i < idx[c]; ++i) {
                float ms = 0.f;
                cudaEventElapsedTime(&ms, starts[c][i], ends[c][i]);
                total[c] += ms;
            }
            cnt[c] += idx[c];
            idx[c] = 0;
        }
        void begin(int c) {
            if (!on) return;
            if (idx[c] >= RING) flush(c);
            cudaEventRecord(starts[c][idx[c]]);
        }
        void end(int c) {
            if (!on) return;
            cudaEventRecord(ends[c][idx[c]]);
            ++idx[c];
            if (idx[c] >= RING) flush(c);
        }
        struct Scope {
            SessProf* p; int c;
            Scope(SessProf* p_, int c_) : p(p_), c(c_) { p->begin(c); }
            ~Scope() { p->end(c); }
        };
        void print(int tokens) {
            if (!on) return;
            double sum = 0;
            for (int c = 0; c < CAT; ++c) { flush(c); sum += total[c]; }
            static const char* names[CAT] = {"gemv", "norm", "attn", "elem", "copy"};
            std::fprintf(stderr, "SESSPROF tokens=%d total=%.2f ms\n", tokens, sum);
            for (int c = 0; c < CAT; ++c)
                std::fprintf(stderr, "SESSPROF %-6s %8.2f ms %5.1f%% per-token=%.3f ms n=%ld\n",
                             names[c], total[c], sum ? 100.0 * total[c] / sum : 0.0,
                             tokens ? total[c] / tokens : 0.0, cnt[c]);
        }
    };
    auto sess_prof = std::make_unique<SessProf>();
    sess_prof->init();
    enum { SP_GEMV = 0, SP_NORM = 1, SP_ATTN = 2, SP_ELEM = 3, SP_COPY = 4 };
    using SessScope = SessProf::Scope;
        auto gemv = [&](const Tensor& w, const float* in, float* out) {
            SessScope _sp(sess_prof.get(), SP_GEMV);
            if (packed) {
                q8.mv<Q8MV::Linear>(q8.view(w,false), in, out);
                return;
            }
            if (use_i8gemv && w.shape.size() == 2 && w.shape[1] >= 1024 && w.shape[1] % 64 == 0) {
                if (const I8Weight* iw = cached_i8_weights(w)) {
                    matrix_vector_i8g64<<<(w.shape[0] + 3) / 4, 128>>>(iw->w.data<int8_t>(), iw->scales.data<float>(), in, out,
                                                             w.shape[1], w.shape[0]);
                    check(cudaGetLastError(), "launch decoder session i8 GEMV");
                    return;
                }
            }
            const __half* dw = cached_weights(w);
            const int out_cols = w.shape[0];
            const int in_cols = w.shape[1];
            if (in_cols >= 1024) {
                matrix_vector_splitk<<<out_cols, 128>>>(
                    reinterpret_cast<const __half2*>(dw), reinterpret_cast<const float2*>(in), out,
                    in_cols / 2, out_cols);
            } else {
                const int blocks = (out_cols + warps_per_block - 1) / warps_per_block;
                matrix_vector<<<blocks, warp_size * warps_per_block>>>(
                    reinterpret_cast<const __half2*>(dw), reinterpret_cast<const float2*>(in), out,
                    in_cols / 2, out_cols);
            }
            check(cudaGetLastError(), "launch decoder session GEMV");
        };
        auto rms = [&](const float* in, float* out, const Tensor& w) {
            SessScope _sp(sess_prof.get(), SP_NORM);
            rms_norm_seq_kernel<<<1, 128>>>(in, out, cached_weights_f32(w), width, eps);
            check(cudaGetLastError(), "launch decoder session RMSNorm");
        };
        auto gemv_norm = [&](const Tensor& w, const Tensor& norm_w, const float* in, float* out) {
            if (packed) {
                rms(in, h, norm_w);
                gemv(w, h, out);
                return;
            }
            if (use_normfold && use_i8gemv && w.shape.size() == 2 && w.shape[1] >= 1024 &&
                w.shape[1] % 64 == 0 && norm_w.data.size() == static_cast<std::size_t>(w.shape[1])) {
                if (const I8Weight* iw = cached_i8_weights(w, &norm_w)) {
                    SessScope _sp(sess_prof.get(), SP_GEMV);
                    matrix_vector_i8g64norm<<<(w.shape[0] + 3) / 4, 128>>>(
                        iw->w.data<int8_t>(), iw->scales.data<float>(), in, out,
                        w.shape[1], w.shape[0], eps);
                    check(cudaGetLastError(), "launch decoder session norm-folded i8 GEMV");
                    return;
                }
            }
            rms(in, h, norm_w);
            gemv(w, h, out);
        };
        auto gemv_norm_qkv = [&](const Tensor& wq, const Tensor& wk, const Tensor& wv,
                                 const Tensor& norm_w, const float* in, float* out) -> bool {
            if (packed) {
                rms(in, h, norm_w);
                SessScope _sp(sess_prof.get(), SP_GEMV);
                q8.mv<Q8MV::QKV>(q8.view(wq,false), h, out, q8.view(wk,false), q8.view(wv,false));
                return true;
            }
            if (!use_merged_gemv || !use_normfold || !use_i8gemv) return false;
            if (wq.shape.size() != 2 || wk.shape.size() != 2 || wv.shape.size() != 2) return false;
            const int K = wq.shape[1];
            if (K < 1024 || K % 64 != 0 || wk.shape[1] != K || wv.shape[1] != K ||
                norm_w.data.size() != static_cast<std::size_t>(K)) return false;
            const I8Weight* iq = cached_i8_weights(wq, &norm_w);
            const I8Weight* ik = cached_i8_weights(wk, &norm_w);
            const I8Weight* iv = cached_i8_weights(wv, &norm_w);
            if (!iq || !ik || !iv) return false;
            SessScope _sp(sess_prof.get(), SP_GEMV);
            const int rA = wq.shape[0], rB = wk.shape[0], rC = wv.shape[0];
            matrix_vector_i8g64norm_merged<<<(rA + rB + rC + 3) / 4, 128>>>(
                iq->w.data<int8_t>(), iq->scales.data<float>(), ik->w.data<int8_t>(), ik->scales.data<float>(),
                iv->w.data<int8_t>(), iv->scales.data<float>(), in, out, K, rA, rB, rC, eps);
            check(cudaGetLastError(), "launch decoder merged QKV GEMV");
            return true;
        };
        auto gemv_norm_pair = [&](const Tensor& wa, const Tensor& wb,
                                  const Tensor& norm_w, const float* in, float* out) -> bool {
            if (!use_merged_gemv || !use_normfold || !use_i8gemv) return false;
            if (wa.shape.size() != 2 || wb.shape.size() != 2) return false;
            const int K = wa.shape[1];
            if (K < 1024 || K % 64 != 0 || wb.shape[1] != K ||
                norm_w.data.size() != static_cast<std::size_t>(K)) return false;
            const I8Weight* ia = cached_i8_weights(wa, &norm_w);
            const I8Weight* ib = cached_i8_weights(wb, &norm_w);
            if (!ia || !ib) return false;
            SessScope _sp(sess_prof.get(), SP_GEMV);
            const int rA = wa.shape[0], rB = wb.shape[0];
            matrix_vector_i8g64norm_merged<<<(rA + rB + 3) / 4, 128>>>(
                ia->w.data<int8_t>(), ia->scales.data<float>(), ib->w.data<int8_t>(), ib->scales.data<float>(),
                nullptr, nullptr, in, out, K, rA, rB, 0, eps);
            check(cudaGetLastError(), "launch decoder merged gate/up GEMV");
            return true;
        };
        auto axpy = [&](float* target, const float* upd, int n) {
            SessScope _sp(sess_prof.get(), SP_ELEM);
            const unsigned int blocks = static_cast<unsigned int>((n + 255) / 256);
            axpy_kernel<<<blocks, 256>>>(target, upd, static_cast<std::size_t>(n));
            check(cudaGetLastError(), "launch decoder session residual");
        };
        auto attention = [&](const float* qq, const float* K, const float* V, float* out,
                             int kvh, int kw, int past, int lmax) {
            SessScope _sp(sess_prof.get(), SP_ATTN);
            const int length = past < 0 ? lmax : past + 1;
            const float scale = 1.0f / sqrtf(static_cast<float>(dim));
            if (use_attn_fused && dim <= 128) {
                const int nchunks = (length + 127) / 128;
                if (nchunks <= 16) {
                    attn_fused2_kernel<0><<<heads * nchunks, 256>>>(qq, K, V, dpart.data<float>(),
                        dcmx.data<float>(), dcsum.data<float>(), heads, kvh, dim, kw, length, scale, nchunks,
                        nullptr, nullptr, nullptr, eps);
                    check(cudaGetLastError(), "launch decoder fused attention chunks");
                    attn_fused2_reduce<<<heads, 128>>>(dpart.data<float>(), dcmx.data<float>(),
                        dcsum.data<float>(), out, heads, dim, nchunks);
                    check(cudaGetLastError(), "launch decoder fused attention reduce");
                    return;
                }
            }
            attn_scores_par_kernel<<<heads * length, 128>>>(qq, K, scores, heads, kvh, dim, kw,
                                                            lmax, length, scale);
            check(cudaGetLastError(), "launch decoder attention scores");
            attn_softmax_par_kernel<<<heads, 128>>>(scores, heads, length, lmax);
            check(cudaGetLastError(), "launch decoder attention softmax");
            attn_output_par_kernel<<<heads * dim, 128>>>(scores, V, out, heads, kvh, dim, kw,
                                                         lmax, length);
            check(cudaGetLastError(), "launch decoder attention output");
        };
        auto attention16 = [&](const float* qq, const __half* K16, const __half* V16, float* out,
                             int kvh, int kw, int length, const float* qn_w) {
            SessScope _sp(sess_prof.get(), SP_ATTN);
            const float scale = 1.0f / sqrtf(static_cast<float>(dim));
            const int nchunks = (length + 127) / 128;
            if (qn_w) {
                attn_fused2_fp16_kernel<1><<<heads * nchunks, 256>>>(qq, K16, V16, dpart.data<float>(),
                    dcmx.data<float>(), dcsum.data<float>(), heads, kvh, dim, kw, length, scale, nchunks,
                    qn_w, nullptr, nullptr, eps);
            } else {
                attn_fused2_fp16_kernel<0><<<heads * nchunks, 256>>>(qq, K16, V16, dpart.data<float>(),
                    dcmx.data<float>(), dcsum.data<float>(), heads, kvh, dim, kw, length, scale, nchunks,
                    nullptr, nullptr, nullptr, eps);
            }
            check(cudaGetLastError(), "launch decoder fused FP16 attention chunks");
            attn_fused2_reduce<<<heads, 128>>>(dpart.data<float>(), dcmx.data<float>(),
                dcsum.data<float>(), out, heads, dim, nchunks);
            check(cudaGetLastError(), "launch decoder fused FP16 attention reduce");
        };
        auto attention_q = [&](const float* qq, const float* K, const float* V, float* out,
                             int kvh, int kw, int past, int lmax,
                             const float* qn_w, const float* cos_row, const float* sin_row) {
            SessScope _sp(sess_prof.get(), SP_ATTN);
            const int length = past < 0 ? lmax : past + 1;
            const float scale = 1.0f / sqrtf(static_cast<float>(dim));
            const int nchunks = (length + 127) / 128;
            attn_fused2_kernel<2><<<heads * nchunks, 256>>>(qq, K, V, dpart.data<float>(),
                dcmx.data<float>(), dcsum.data<float>(), heads, kvh, dim, kw, length, scale, nchunks,
                qn_w, cos_row, sin_row, eps);
            check(cudaGetLastError(), "launch decoder fused Q attention chunks");
            attn_fused2_reduce<<<heads, 128>>>(dpart.data<float>(), dcmx.data<float>(),
                dcsum.data<float>(), out, heads, dim, nchunks);
            check(cudaGetLastError(), "launch decoder fused Q attention reduce");
        };
        auto residual = [&](const Tensor& w, const float* in) {
            if (packed) {
                SessScope _sp(sess_prof.get(), SP_GEMV);
                q8.mv<Q8MV::Residual>(q8.view(w,false), in, x);
            } else {
                gemv(w, in, h);
                axpy(x, h, width);
            }
        };
        const char* cache_mode = std::getenv("NANO_DECODER_CACHE_WRITE");
        const bool verify_cache = cache_mode && std::strcmp(cache_mode, "verify") == 0;
        const bool use_cache_writer = ((packed && !cache_mode) || verify_cache || (cache_mode && std::strcmp(cache_mode, "1") == 0)) &&
            dim > 0 && dim <= 128 && dim % 2 == 0;
        if (verify_cache && !use_cache_writer) throw std::runtime_error("unsupported cache writer verification shape");
        std::size_t cache_writes = 0, cache_verified_values = 0;
        generated_out.clear();
        int token = first_token;
        int pos = initial_pos;
        for (int step = 0; step < max_steps; ++step) {
            { SessScope _sp(sess_prof.get(), SP_COPY);
            if (packed) {
                q8_embedding_row<<<1,256>>>(emb_q8, token, x);
                check(cudaGetLastError(), "gather CUDA Q8 token embedding");
            } else {
                check(cudaMemcpy(x, emb_f32 + static_cast<std::size_t>(token) * width,
                                 static_cast<std::size_t>(width) * sizeof(float),
                                 cudaMemcpyDeviceToDevice), "gather token embedding");
            } }
            for (int layer = 0; layer < layers; ++layer) {
                const LayerW& w = LW[layer];
                if (!gemv_norm_qkv(*w.q, *w.k, *w.v, *w.sn, x, q)) {
                    gemv_norm(*w.q, *w.sn, x, q);
                    gemv_norm(*w.k, *w.sn, x, ktmp);
                    gemv_norm(*w.v, *w.sn, x, vtmp);
                }
                const bool qfuse_self = use_qfuse && use_attn_fused && dim <= 128;
                if (!qfuse_self) {
                    { SessScope _sp(sess_prof.get(), SP_NORM);
                    qknorm_rope_seq_kernel<<<heads, 128>>>(q, cached_weights_f32(*w.qn), cos_dev, sin_dev,
                                                           heads, dim, width, eps, pos); }
                    check(cudaGetLastError(), "launch decoder Q norm/RoPE");
                }
                if (use_cache_writer) {
                    SessScope _sp(sess_prof.get(), SP_COPY);
                    const auto offset = static_cast<std::size_t>(pos) * kv_width;
                    float* kd = selfK[layer].data<float>() + offset;
                    float* vd = selfV[layer].data<float>() + offset;
                    const float* kn = cached_weights_f32(*w.kn);
                    decoder_cache_write<<<kv_heads, 128>>>(ktmp, vtmp, kd, vd, kn,
                        cos_dev + static_cast<std::size_t>(pos) * (dim / 2),
                        sin_dev + static_cast<std::size_t>(pos) * (dim / 2), dim, eps);
                    check(cudaGetLastError(), "launch direct decoder K/V cache writer");
                    ++cache_writes;
                    if (verify_cache && step == 0) {
                        qknorm_rope_seq_kernel<<<kv_heads, 128>>>(ktmp, kn, cos_dev, sin_dev,
                                                              kv_heads, dim, kv_width, eps, pos);
                        check(cudaGetLastError(), "launch reference decoder key normalization");
                        std::vector<float> actual(kv_width), expected(kv_width);
                        const auto bytes = actual.size() * sizeof(float);
                        auto compare = [&](const float* got, const float* ref) {
                            check(cudaMemcpy(actual.data(), got, bytes, cudaMemcpyDeviceToHost), "read fused cache row");
                            check(cudaMemcpy(expected.data(), ref, bytes, cudaMemcpyDeviceToHost), "read reference cache row");
                            if (std::memcmp(actual.data(), expected.data(), bytes) != 0)
                                throw std::runtime_error("direct decoder cache write differs from reference");
                            cache_verified_values += actual.size();
                        };
                        compare(kd, ktmp);
                        compare(vd, vtmp);
                    }
                } else {
                    { SessScope _sp(sess_prof.get(), SP_NORM);
                    qknorm_rope_seq_kernel<<<kv_heads, 128>>>(ktmp, cached_weights_f32(*w.kn), cos_dev,
                                                              sin_dev, kv_heads, dim, kv_width, eps, pos); }
                    check(cudaGetLastError(), "launch decoder K norm/RoPE");
                    { SessScope _sp(sess_prof.get(), SP_COPY);
                    check(cudaMemcpy(selfK[layer].data<float>() + static_cast<std::size_t>(pos) * kv_width,
                                     ktmp, static_cast<std::size_t>(kv_width) * sizeof(float),
                                     cudaMemcpyDeviceToDevice),
                          "append self K row"); }
                    { SessScope _sp(sess_prof.get(), SP_COPY);
                    check(cudaMemcpy(selfV[layer].data<float>() + static_cast<std::size_t>(pos) * kv_width,
                                     vtmp, static_cast<std::size_t>(kv_width) * sizeof(float),
                                     cudaMemcpyDeviceToDevice),
                          "append self V row"); }
                }
                if (qfuse_self) {
                    attention_q(q, selfK[layer].data<float>(), selfV[layer].data<float>(), attn_out,
                                kv_heads, kv_width, pos, self_kv[layer].k->rows,
                                cached_weights_f32(*w.qn), cos_dev + static_cast<std::size_t>(pos) * (dim / 2),
                                sin_dev + static_cast<std::size_t>(pos) * (dim / 2));
                } else {
                    attention(q, selfK[layer].data<float>(), selfV[layer].data<float>(), attn_out,
                              kv_heads, kv_width, pos, self_kv[layer].k->rows);
                }
                residual(*w.o, attn_out);
                gemv_norm(*w.cq, *w.cn, x, q);
                const bool qfuse_cross = use_qfuse && use_attn_fp16kv && dim <= 128 &&
                    (cross_kv[layer].k->rows + 127) / 128 <= 16;
                if (!qfuse_cross) {
                    { SessScope _sp(sess_prof.get(), SP_NORM);
                    qknorm_seq_kernel<<<heads, 128>>>(q, cached_weights_f32(*w.cqn),
                                                      heads, dim, width, eps); }
                    check(cudaGetLastError(), "launch decoder cross Q norm");
                }
                if (use_attn_fp16kv && dim <= 128 &&
                    (cross_kv[layer].k->rows + 127) / 128 <= 16) {
                    attention16(q, crossK16[layer].data<__half>(), crossV16[layer].data<__half>(), attn_out,
                                heads, cross_width, cross_kv[layer].k->rows,
                                qfuse_cross ? cached_weights_f32(*w.cqn) : nullptr);
                } else {
                    attention(q, crossK[layer].data<float>(), crossV[layer].data<float>(), attn_out,
                              heads, cross_width, -1, cross_kv[layer].k->rows);
                }
                residual(*w.co, attn_out);
                if (packed) {
                    rms(x, h, *w.fn);
                    SessScope _sp(sess_prof.get(), SP_GEMV);
                    q8.mv<Q8MV::SwiGLU>(q8.view(*w.gate,false), h, gate, q8.view(*w.up,false));
                } else {
                    if (!gemv_norm_pair(*w.gate, *w.up, *w.fn, x, gate)) {
                        gemv_norm(*w.gate, *w.fn, x, gate);
                        gemv_norm(*w.up, *w.fn, x, up);
                    }
                    SessScope _sp(sess_prof.get(), SP_ELEM);
                    silu_mul_kernel<<<(gate_cols + 255) / 256, 256>>>(gate, up, gate_cols);
                    check(cudaGetLastError(), "launch decoder SiLU");
                }
                residual(*w.down, gate);
            }
            rms(x, h, final_norm);
            gemv(embedding, h, logits);
            { SessScope _sp(sess_prof.get(), SP_COPY);
            argmax_kernel<<<1, 256>>>(logits, token_ptr, vocab); }
            check(cudaGetLastError(), "launch decoder argmax");
            int next_token = -1;
            check(cudaMemcpy(&next_token, token_ptr, sizeof(int), cudaMemcpyDeviceToHost),
                  "read decoder token");
            if (next_token == eos_id) break;
            generated_out.push_back(next_token);
            token = next_token;
            ++pos;
        }
        if (use_cache_writer) {
            std::fprintf(stderr, "CUDA decoder cache writes=%zu verified_fp32=%zu\n",
                         cache_writes, cache_verified_values);
        }
        sess_prof->print(static_cast<int>(generated_out.size()) + 1);
        check(cudaDeviceSynchronize(), "synchronize decoder session");
        return true;
    }

    // Device-resident feed-forward: one host round-trip per module instead
    // of one per linear. Returns false to fall back to host linears.
    bool feed_forward(const Matrix& input, const Tensor& norm_w, const Tensor& gate_w,
                      const Tensor& up_w, const Tensor& gate_bias, const Tensor& up_bias,
                      const Tensor& down_w, const Tensor& down_b, Matrix& output) {
        const std::lock_guard<std::mutex> lock(mutex);
        if (gate_w.packed() || device < 0 || input.rows <= 0 || gate_w.shape.size() != 2 || up_w.shape.size() != 2 ||
            down_w.shape.size() != 2) {
            return false;
        }
        const int width = input.cols;
        const int gate_cols = gate_w.shape[0];
        if (gate_w.shape[1] != width || up_w.shape[0] != gate_cols || up_w.shape[1] != width ||
            down_w.shape[0] != width || down_w.shape[1] != gate_cols ||
            gate_bias.data.size() != static_cast<std::size_t>(gate_cols) ||
            up_bias.data.size() != static_cast<std::size_t>(gate_cols) ||
            down_b.data.size() != static_cast<std::size_t>(width) ||
            norm_w.data.size() != static_cast<std::size_t>(width)) {
            return false;
        }
        int current_device = -1;
        check(cudaGetDevice(&current_device), "read current CUDA device");
        if (current_device != device) {
            check(cudaSetDevice(device), "select CUDA device for feed-forward");
        }
        const int rows = input.rows;
        const int fused_cols = 2 * gate_cols;
        FusedFF& fused = fused_gate_up(gate_w, up_w, gate_bias, up_bias);
        const float* norm_weights = cached_weights_f32(norm_w);
        ff_input.reserve(input.data.size() * sizeof(float));
        ff_normed.reserve(input.data.size() * sizeof(float));
        ff_gateup.reserve(static_cast<std::size_t>(rows) * fused_cols * sizeof(float));
        ff_output.reserve(static_cast<std::size_t>(rows) * width * sizeof(float));
        float* device_input = ff_input.data<float>();
        float* device_normed = ff_normed.data<float>();
        float* device_gateup = ff_gateup.data<float>();
        float* device_output = ff_output.data<float>();
        copy_h2d(device_input, input.data.data(), input.data.size() * sizeof(float));
        rms_norm_rows<<<rows, 128>>>(device_input, device_normed, norm_weights, width,
                                     2.44140625e-10f);
        check(cudaGetLastError(), "launch CUDA RMSNorm");
        sgemm_tn(fused_cols, rows, width, fused.w.data<float>(), width, device_normed, width, device_gateup, fused_cols, "cuBLAS fused gate/up product", fused.wt.size() ? fused.wt.data<float>() : nullptr);
        {
            const std::size_t total = static_cast<std::size_t>(rows) * fused_cols;
            const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
            bias_add_rows<<<blocks, 256>>>(device_gateup, fused.b.data<float>(), total, fused_cols);
            check(cudaGetLastError(), "launch CUDA gate/up bias");
        }
        {
            const std::size_t total = static_cast<std::size_t>(rows) * gate_cols;
            const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
            silu_gateup<<<blocks, 256>>>(device_gateup, total, gate_cols);
            check(cudaGetLastError(), "launch CUDA SiLU");
        }
        gemm_tn_tensor(width, rows, gate_cols, down_w, device_gateup, fused_cols, device_output, width, "cuBLAS down product");
        output = Matrix(rows, width);
        copy_d2h(output.data.data(), device_output,
                 static_cast<std::size_t>(rows) * width * sizeof(float));
        for (int t = 0; t < output.rows; ++t) {
            float* values = output.row(t);
            for (int col = 0; col < width; ++col) values[col] += down_b.data[col];
        }
        return true;
    }

private:

public:
    bool attention(const Matrix& input, const Tensor& norm_w, const Tensor& qw,
                   const Tensor& kw, const Tensor& vw, const Tensor& qn_w, const Tensor& kn_w,
                   const Tensor& out_w, const Tensor& out_b, const Matrix& cos_m,
                   const Matrix& sin_m, Matrix& output) {
        const std::lock_guard<std::mutex> lock(mutex);
        const int width = input.cols;
        const int heads = 8;
        if (device < 0 || input.rows <= 0 || width <= 0 || width % heads != 0 ||
            qw.shape.size() != 2 || kw.shape.size() != 2 || vw.shape.size() != 2 ||
            out_w.shape.size() != 2 || cos_m.rows != input.rows || sin_m.rows != input.rows ||
            cos_m.cols != width / heads / 2 || sin_m.cols != cos_m.cols) {
            return false;
        }
        const int head_dim = width / heads;
        const int rows = input.rows;
        if (qw.shape[0] != width || qw.shape[1] != width || kw.shape[0] != width ||
            kw.shape[1] != width || vw.shape[0] != width || vw.shape[1] != width ||
            out_w.shape[0] != width || out_w.shape[1] != width ||
            qn_w.data.size() != static_cast<std::size_t>(head_dim) ||
            kn_w.data.size() != static_cast<std::size_t>(head_dim) ||
            out_b.data.size() != static_cast<std::size_t>(width)) {
            return false;
        }
        int current_device = -1;
        check(cudaGetDevice(&current_device), "read current CUDA device");
        if (current_device != device) {
            check(cudaSetDevice(device), "select CUDA device for attention");
        }
        const float* norm_weights = cached_weights_f32(norm_w);
        const float* qn_weights = cached_weights_f32(qn_w);
        const float* kn_weights = cached_weights_f32(kn_w);
        const std::size_t act_bytes = static_cast<std::size_t>(rows) * width * sizeof(float);
        ff_input.reserve(act_bytes);
        ff_normed.reserve(act_bytes);
        att_q.reserve(act_bytes);
        att_k.reserve(act_bytes);
        att_v.reserve(act_bytes);
        att_scores.reserve(static_cast<std::size_t>(rows) * rows * sizeof(float));
        if (attn_lt_mode == 2 && rows <= 1536) {
            att_scores_b.reserve(static_cast<std::size_t>(heads) * rows * rows * sizeof(float));
        }
        ff_output.reserve(act_bytes);
        float* device_input = ff_input.data<float>();
        float* device_normed = ff_normed.data<float>();
        float* device_q = att_q.data<float>();
        float* device_k = att_k.data<float>();
        float* device_v = att_v.data<float>();
        float* device_scores = att_scores.data<float>();
        float* device_output = ff_output.data<float>();
        copy_h2d(device_input, input.data.data(), act_bytes);
        rms_norm_rows<<<rows, 128>>>(device_input, device_normed, norm_weights, width,
                                     2.44140625e-10f);
        check(cudaGetLastError(), "launch CUDA attention RMSNorm");
        const float alpha = 1.0f;
        const float beta = 0.0f;
        float* qkv_out[3] = {device_q, device_k, device_v};
        for (int i = 0; i < 3; ++i) {
            gemm_tn_tensor(width, rows, width, i == 0 ? qw : (i == 1 ? kw : vw), device_normed, width, qkv_out[i], width, "cuBLAS QKV product");
        }
        upload_rotary(cos_m, true);
        upload_rotary(sin_m, false);
        qknorm_rope_rows<<<rows * heads, 128>>>(device_q, qn_weights, att_cos.data<float>(),
                                                att_sin.data<float>(), heads, head_dim, width,
                                                2.44140625e-10f);
        check(cudaGetLastError(), "launch CUDA Q norm and RoPE");
        qknorm_rope_rows<<<rows * heads, 128>>>(device_k, kn_weights, att_cos.data<float>(),
                                                att_sin.data<float>(), heads, head_dim, width,
                                                2.44140625e-10f);
        check(cudaGetLastError(), "launch CUDA K norm and RoPE");
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        bool attn_done = false;
        if (use_lt && attn_lt_mode == 2 && rows <= 1536) {
            float* sb = att_scores_b.data<float>();
            LtAttnArm* sa = lt_attn_arm(2, rows, head_dim, width, device_k, device_q, sb);
            LtAttnArm* aa = lt_attn_arm(3, rows, head_dim, width, device_v, sb, device_output);
            if (sa && aa && lt_attn_call(sa, &scale, device_k, device_q, sb)) {
                if (use_softmax_online && rows <= 1024) {
                    softmax_rows_batched_online<<<heads * rows, 128>>>(sb, rows);
                } else {
                    softmax_rows_batched_passes<<<heads * rows, 128>>>(sb, rows);
                }
                check(cudaGetLastError(), "launch CUDA batched softmax");
                attn_done = lt_attn_call(aa, &alpha, device_v, sb, device_output);
            }
        }
        if (!attn_done && use_lt && attn_lt_mode == 1) {
            LtAttnArm* sa = lt_attn_arm(0, rows, head_dim, width, device_k, device_q, device_scores);
            LtAttnArm* aa = lt_attn_arm(1, rows, head_dim, width, device_v, device_scores, device_output);
            for (int h = 0; h < heads; ++h) {
                if (!lt_attn_call(sa, &scale, device_k + h * head_dim, device_q + h * head_dim, device_scores)) {
                    check(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, rows, head_dim, &scale,
                                      device_k + h * head_dim, width, device_q + h * head_dim, width,
                                      &beta, device_scores, rows),
                          "cuBLAS attention scores");
                }
                softmax_rows_inplace<<<rows, 128>>>(device_scores, rows);
                check(cudaGetLastError(), "launch CUDA softmax");
                if (!lt_attn_call(aa, &alpha, device_v + h * head_dim, device_scores, device_output + h * head_dim)) {
                    check(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, head_dim, rows, rows, &alpha,
                                      device_v + h * head_dim, width, device_scores, rows, &beta,
                                      device_output + h * head_dim, width),
                          "cuBLAS attention output");
                }
            }
            attn_done = true;
        }
        if (!attn_done) {
            for (int h = 0; h < heads; ++h) {
                check(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, rows, head_dim, &scale,
                                  device_k + h * head_dim, width, device_q + h * head_dim, width,
                                  &beta, device_scores, rows),
                      "cuBLAS attention scores");
                softmax_rows_inplace<<<rows, 128>>>(device_scores, rows);
                check(cudaGetLastError(), "launch CUDA softmax");
                check(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, head_dim, rows, rows, &alpha,
                                  device_v + h * head_dim, width, device_scores, rows, &beta,
                                  device_output + h * head_dim, width),
                      "cuBLAS attention output");
            }
        }
        float* final_out = att_q.data<float>();
        gemm_tn_tensor(width, rows, width, out_w, device_output, width, final_out, width, "cuBLAS attention out product");
        output = Matrix(rows, width);
        copy_d2h(output.data.data(), final_out, act_bytes);
        for (int t = 0; t < output.rows; ++t) {
            float* values = output.row(t);
            for (int col = 0; col < width; ++col) values[col] += out_b.data[col];
        }
        return true;
    }

    bool convolution(const Matrix& input, const Tensor& norm_w, const Tensor& pw1_w,
                     const Tensor& pw1_b, const Tensor& dw_w, const Tensor& dw_b,
                     const Tensor& bn_mean, const Tensor& bn_var, const Tensor& bn_gain,
                     const Tensor& bn_shift, const Tensor& pw2_w, const Tensor& pw2_b,
                     Matrix& output) {
        const std::lock_guard<std::mutex> lock(mutex);
        const int width = input.cols;
        const auto pointwise_ok2 = [](const Tensor& w) {
            return w.shape.size() == 2 ||
                   (w.shape.size() == 3 && w.shape[2] == 1) ||
                   (w.shape.size() == 4 && w.shape[2] == 1 && w.shape[3] == 1);
        };
        if (device < 0 || input.rows <= 0 || !pointwise_ok2(pw1_w) || dw_w.shape.size() != 3 ||
            !pointwise_ok2(pw2_w) || dw_w.shape[0] != width) {
            return false;
        }
        const int kernel = dw_w.shape[2];
        const int rows = input.rows;
        if (pw1_w.shape[0] != 2 * width || pw1_w.shape[1] != width ||
            pw2_w.shape[0] != width || pw2_w.shape[1] != width ||
            pw1_b.data.size() != static_cast<std::size_t>(2 * width) ||
            dw_b.data.size() != static_cast<std::size_t>(width) ||
            bn_mean.data.size() != static_cast<std::size_t>(width) ||
            bn_var.data.size() != static_cast<std::size_t>(width) ||
            bn_gain.data.size() != static_cast<std::size_t>(width) ||
            bn_shift.data.size() != static_cast<std::size_t>(width) ||
            norm_w.data.size() != static_cast<std::size_t>(width) ||
            pw2_b.data.size() != static_cast<std::size_t>(width)) {
            return false;
        }
        int current_device = -1;
        check(cudaGetDevice(&current_device), "read current CUDA device");
        if (current_device != device) {
            check(cudaSetDevice(device), "select CUDA device for convolution");
        }
        const float* norm_weights = cached_weights_f32(norm_w);
        const float* pw1_bias = cached_weights_f32(pw1_b);
        const float* dw_weights = cached_weights_f32(dw_w);
        const float* dw_bias = cached_weights_f32(dw_b);
        const float* mean_weights = cached_weights_f32(bn_mean);
        const float* var_weights = cached_weights_f32(bn_var);
        const float* gain_weights = cached_weights_f32(bn_gain);
        const float* shift_weights = cached_weights_f32(bn_shift);
        const std::size_t act_bytes = static_cast<std::size_t>(rows) * width * sizeof(float);
        ff_input.reserve(act_bytes);
        ff_normed.reserve(act_bytes);
        conv_gates.reserve(act_bytes * 2);
        ff_output.reserve(act_bytes);
        att_q.reserve(act_bytes);
        float* device_input = ff_input.data<float>();
        float* device_normed = ff_normed.data<float>();
        float* device_gates = conv_gates.data<float>();
        float* device_dw = ff_output.data<float>();
        float* device_final = att_q.data<float>();
        copy_h2d(device_input, input.data.data(), act_bytes);
        rms_norm_rows<<<rows, 128>>>(device_input, device_normed, norm_weights, width,
                                     2.44140625e-10f);
        check(cudaGetLastError(), "launch CUDA convolution RMSNorm");
        gemm_tn_tensor(2 * width, rows, width, pw1_w, device_normed, width, device_gates, 2 * width, "cuBLAS pointwise1 product");
        {
            const std::size_t total = static_cast<std::size_t>(rows) * 2 * width;
            const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
            bias_add_rows<<<blocks, 256>>>(device_gates, pw1_bias, total, 2 * width);
            check(cudaGetLastError(), "launch CUDA pointwise1 bias");
            const std::size_t glu_total = static_cast<std::size_t>(rows) * width;
            const unsigned int glu_blocks =
                static_cast<unsigned int>((glu_total + 255) / 256);
            sigmoid_glu<<<glu_blocks, 256>>>(device_gates, glu_total, width);
            check(cudaGetLastError(), "launch CUDA sigmoid GLU");
        }
        depthwise_bn_silu<<<rows, 256>>>(device_gates, device_dw, dw_weights, dw_bias,
                                         mean_weights, var_weights, gain_weights, shift_weights,
                                         rows, width, kernel, (kernel - 1) / 2, 2 * width);
        check(cudaGetLastError(), "launch CUDA depthwise convolution");
        gemm_tn_tensor(width, rows, width, pw2_w, device_dw, width, device_final, width, "cuBLAS pointwise2 product");
        output = Matrix(rows, width);
        copy_d2h(output.data.data(), device_final, act_bytes);
        for (int t = 0; t < output.rows; ++t) {
            float* values = output.row(t);
            for (int col = 0; col < width; ++col) values[col] += pw2_b.data[col];
        }
        return true;
    }



    bool enc_load(const Matrix& input) {
        const std::lock_guard<std::mutex> lock(mutex);
        if (device < 0 || input.rows <= 0 || input.cols <= 0) return false;
        int current_device = -1;
        check(cudaGetDevice(&current_device), "read current CUDA device");
        if (current_device != device) {
            check(cudaSetDevice(device), "select CUDA device for resident encoder load");
        }
        enc_x.reserve(input.data.size() * sizeof(float));
        copy_h2d(enc_x.data<float>(), input.data.data(), input.data.size() * sizeof(float));
        enc_rows = input.rows;
        enc_cols = input.cols;
        enc_valid = true;
        return true;
    }

    bool enc_store(Matrix& output) {
        const std::lock_guard<std::mutex> lock(mutex);
        if (device < 0 || !enc_valid) return false;
        output = Matrix(enc_rows, enc_cols);
        copy_d2h(output.data.data(), enc_x.data<float>(),
                 static_cast<std::size_t>(enc_rows) * enc_cols * sizeof(float));
        return true;
    }

#ifdef NANO_CUDA_FP32GEMM
    bool q8_boundary(const Model& model, int frames, Matrix& logits, Matrix& mel_on_miss) {
        const std::lock_guard<std::mutex> lock(mutex);
        if (!enc_valid || frames < 2 || frames > 3500 || enc_cols != 768 ||
            enc_rows != (frames+7)/8 || !model.get("encoder.pre_encode.out.weight").packed() ||
            logmel_mel.size() < size_t(frames)*128*sizeof(float)) return false;
        check(cudaSetDevice(device),"select CUDA device for boundary head");
        // The frontend's largest buffer is idle throughout the encoder.
        // Reserve disjoint spans for the skip state, normalized rows, GEMM
        // output, five-tap patches, and reduction state. No new allocations.
        const size_t count = size_t(frames)*256;
        if (pf_a.size() < 8*count*sizeof(float)+(frames+2)*sizeof(double)+sizeof(int)) return false;
        auto* state = pf_a.data<float>();
        auto* norm = state+count;
        auto* hidden = norm+count;
        auto* patches = hidden+count;
        auto* stats = reinterpret_cast<double*>(patches+5*count);
        auto* invalid = reinterpret_cast<int*>(stats+frames+2);
        check(cudaMemsetAsync(invalid,0,sizeof(int)), "clear boundary guard");
        auto tensor = [&](const std::string& name) -> const Tensor& {
            return model.get("aux_ctc.boundary_head."+name);
        };
        auto w = [&](const std::string& name) { return cached_weights_f32(tensor(name)); };
        gemm_tn_tensor(256,enc_rows,768,tensor("enc_proj.weight"),enc_x.data<float>(),768,norm,256,
                       "boundary encoder projection");
        boundary_patches5<<<dim3(3,frames),256>>>(logmel_mel.data<float>(),patches,frames,128,1);
        gemm_tn_tensor(256,frames,640,tensor("mel_proj.weight"),patches,640,state,256,"boundary mel projection");
        boundary_merge<<<frames,256>>>(state,norm,w("mel_proj.bias"),w("enc_proj.bias"),w("sub"));
        for (int i = 0; i < 4; ++i) {
            const std::string prefix = "blocks."+std::to_string(i)+".";
            boundary_partial<false><<<frames,256>>>(state,stats);
            boundary_finish<false><<<1,256>>>(stats,frames);
            boundary_partial<true><<<frames,256>>>(state,stats);
            boundary_finish<true><<<1,256>>>(stats,frames);
            boundary_affine<<<frames,256>>>(state,norm,stats,w(prefix+"norm.weight"),w(prefix+"norm.bias"));
            boundary_patches5<<<dim3(5,frames),256>>>(norm,patches,frames,256,1<<i);
            gemm_tn_tensor(256,frames,1280,tensor(prefix+"conv.weight"),patches,1280,hidden,256,
                           "boundary dilated convolution");
            const float* conv_bias = w(prefix+"conv.bias");
#ifdef NANO_CUDA_SM75_EXPERIMENT
            if (!q8.fast_gelu(hidden,conv_bias,invalid,frames))
#endif
                boundary_gelu_checked<<<frames,256>>>(hidden,conv_bias,invalid);
            gemm_tn_tensor(256,frames,256,tensor(prefix+"pw.weight"),hidden,256,norm,256,
                           "boundary pointwise convolution");
            boundary_residual<<<frames,256>>>(state,norm,w(prefix+"pw.bias"));
        }
        boundary_scores<<<(frames+3)/4,128>>>(state,norm,w("out.weight"),w("out.bias"),frames,invalid);
        check(cudaGetLastError(),"launch CUDA boundary head");
        int fallback = 0;
        check(cudaMemcpy(&fallback,invalid,sizeof(int),cudaMemcpyDeviceToHost),"read boundary guard");
        if (fallback) {
            // The guarded host head needs the original mel features only
            // when the checked GELU or the final score rejects a value.
            ++resident_misses;
            mel_on_miss = Matrix(frames,128);
            copy_d2h(mel_on_miss.data.data(),logmel_mel.data<float>(),size_t(frames)*128*sizeof(float));
            return true;
        }
        logits = Matrix(frames,2);
        copy_d2h(logits.data.data(),norm,size_t(frames)*2*sizeof(float));
        ++resident_heads;
        return true;
    }
#endif

    bool enc_snapshot(Matrix& output) { return enc_store(output); }

    bool enc_final_norm(Matrix& output, const Tensor& norm_w, uint64_t* ticket) {
        const std::lock_guard<std::mutex> lock(mutex);
        if (device < 0 || !enc_valid || norm_w.data.size() != static_cast<std::size_t>(enc_cols)) return false;
        int current_device = -1;
        check(cudaGetDevice(&current_device), "read current CUDA device");
        if (current_device != device) {
            check(cudaSetDevice(device), "select CUDA device for resident final norm");
        }
        pending_ticket = 0;
        if (ticket) {
            if (enc_cols != 768) throw std::runtime_error("Invalid CUDA Q8 encoder handoff");
            final_rows = q8.normalized(enc_x.data<float>(), cached_weights_f32(norm_w), enc_rows, 2);
            final_frames = enc_rows;
            *ticket = pending_ticket = ++ticket_counter;
            output = Matrix();
            return true;
        }
        const std::size_t bytes = static_cast<std::size_t>(enc_rows) * enc_cols * sizeof(float);
        ff_normed.reserve(bytes);
        rms_norm_rows<<<enc_rows, 128>>>(enc_x.data<float>(), ff_normed.data<float>(),
                                         cached_weights_f32(norm_w), enc_cols, 2.44140625e-10f);
        check(cudaGetLastError(), "launch CUDA final RMSNorm");
        output = Matrix(enc_rows, enc_cols);
        copy_d2h(output.data.data(), ff_normed.data<float>(), bytes);
        return true;
    }

    bool enc_feed_forward(const Tensor& norm_w, const Tensor& gate_w,
                          const Tensor& up_w, const Tensor& gate_bias, const Tensor& up_bias,
                          const Tensor& down_w, const Tensor& down_b, float residual_scale) {
        const std::lock_guard<std::mutex> lock(mutex);
        if (device < 0 || !enc_valid || gate_w.shape.size() != 2 || up_w.shape.size() != 2 ||
            down_w.shape.size() != 2) {
            return false;
        }
        const int width = enc_cols;
        const int rows = enc_rows;
        const int gate_cols = gate_w.shape[0];
        if (gate_w.shape[1] != width || up_w.shape[0] != gate_cols || up_w.shape[1] != width ||
            down_w.shape[0] != width || down_w.shape[1] != gate_cols ||
            gate_bias.data.size() != static_cast<std::size_t>(gate_cols) ||
            up_bias.data.size() != static_cast<std::size_t>(gate_cols) ||
            down_b.data.size() != static_cast<std::size_t>(width) ||
            norm_w.data.size() != static_cast<std::size_t>(width)) {
            return false;
        }
        int current_device = -1;
        check(cudaGetDevice(&current_device), "read current CUDA device");
        if (current_device != device) {
            check(cudaSetDevice(device), "select CUDA device for resident feed-forward");
        }
        if (gate_w.packed()) {
            q8.ffn(enc_x.data<float>(), rows, cached_weights_f32(norm_w), gate_w, up_w,
                   cached_weights_f32(gate_bias), cached_weights_f32(up_bias), down_w,
                   cached_weights_f32(down_b), residual_scale);
            return true;
        }
        const int fused_cols = 2 * gate_cols;
        FusedFF& fused = fused_gate_up(gate_w, up_w, gate_bias, up_bias);
        const float* norm_weights = cached_weights_f32(norm_w);
        const float* down_b_dev = cached_weights_f32(down_b);
        const std::size_t act_bytes = static_cast<std::size_t>(rows) * width * sizeof(float);
        ff_normed.reserve(act_bytes);
        ff_gateup.reserve(static_cast<std::size_t>(rows) * fused_cols * sizeof(float));
        ff_output.reserve(act_bytes);
        float* device_normed = ff_normed.data<float>();
        float* device_gateup = ff_gateup.data<float>();
        float* device_output = ff_output.data<float>();
        rms_norm_rows<<<rows, 128>>>(enc_x.data<float>(), device_normed, norm_weights, width,
                                     2.44140625e-10f);
        check(cudaGetLastError(), "launch CUDA resident RMSNorm");
        const float alpha = 1.0f;
        const float beta = 0.0f;
        (void)alpha; (void)beta;
        sgemm_tn(fused_cols, rows, width, fused.w.data<float>(), width, device_normed, width, device_gateup, fused_cols, "cuBLAS fused gate/up product", fused.wt.size() ? fused.wt.data<float>() : nullptr);
        if (use_fused_elem) {
            const std::size_t total = static_cast<std::size_t>(rows) * gate_cols;
            const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
            bias_silu_gateup<<<blocks, 256>>>(device_gateup, fused.b.data<float>(), total, gate_cols);
            check(cudaGetLastError(), "launch CUDA fused bias/SiLU");
        } else {
            {
                const std::size_t total = static_cast<std::size_t>(rows) * fused_cols;
                const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
                bias_add_rows<<<blocks, 256>>>(device_gateup, fused.b.data<float>(), total, fused_cols);
                check(cudaGetLastError(), "launch CUDA gate/up bias");
            }
            {
                const std::size_t total = static_cast<std::size_t>(rows) * gate_cols;
                const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
                silu_gateup<<<blocks, 256>>>(device_gateup, total, gate_cols);
                check(cudaGetLastError(), "launch CUDA SiLU");
            }
        }
        gemm_tn_tensor(width, rows, gate_cols, down_w, device_gateup, fused_cols, device_output, width, "cuBLAS down product");
        {
            const std::size_t total = static_cast<std::size_t>(rows) * width;
            const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
            bias_add_rows<<<blocks, 256>>>(device_output, down_b_dev, total, width);
            check(cudaGetLastError(), "launch CUDA down bias");
            if (residual_scale == 1.0f) {
                axpy_kernel<<<blocks, 256>>>(enc_x.data<float>(), device_output, total);
            } else {
                axpy_scaled_kernel<<<blocks, 256>>>(enc_x.data<float>(), device_output, residual_scale, total);
            }
            check(cudaGetLastError(), "launch CUDA resident residual");
        }
        return true;
    }

    bool enc_attention(const Tensor& norm_w, const Tensor& qw,
                       const Tensor& kw, const Tensor& vw, const Tensor& qn_w, const Tensor& kn_w,
                       const Tensor& out_w, const Tensor& out_b, const Matrix& cos_m,
                       const Matrix& sin_m) {
        const std::lock_guard<std::mutex> lock(mutex);
        const int width = enc_cols;
        const int heads = 8;
        if (device < 0 || !enc_valid || width <= 0 || width % heads != 0 ||
            qw.shape.size() != 2 || kw.shape.size() != 2 || vw.shape.size() != 2 ||
            out_w.shape.size() != 2 || cos_m.rows != enc_rows || sin_m.rows != enc_rows ||
            cos_m.cols != width / heads / 2 || sin_m.cols != cos_m.cols) {
            return false;
        }
        const int head_dim = width / heads;
        const int rows = enc_rows;
        if (qw.shape[0] != width || qw.shape[1] != width || kw.shape[0] != width ||
            kw.shape[1] != width || vw.shape[0] != width || vw.shape[1] != width ||
            out_w.shape[0] != width || out_w.shape[1] != width ||
            qn_w.data.size() != static_cast<std::size_t>(head_dim) ||
            kn_w.data.size() != static_cast<std::size_t>(head_dim) ||
            out_b.data.size() != static_cast<std::size_t>(width)) {
            return false;
        }
        int current_device = -1;
        check(cudaGetDevice(&current_device), "read current CUDA device");
        if (current_device != device) {
            check(cudaSetDevice(device), "select CUDA device for resident attention");
        }
        const float* norm_weights = cached_weights_f32(norm_w);
        const float* qn_weights = cached_weights_f32(qn_w);
        const float* kn_weights = cached_weights_f32(kn_w);
        const float* out_b_dev = cached_weights_f32(out_b);
        const std::size_t act_bytes = static_cast<std::size_t>(rows) * width * sizeof(float);
        ff_normed.reserve(act_bytes);
        att_q.reserve(act_bytes);
        att_k.reserve(act_bytes);
        att_v.reserve(act_bytes);
        att_scores.reserve(static_cast<std::size_t>(rows) * rows * sizeof(float));
        if (attn_lt_mode == 2 && rows <= 1536) {
            att_scores_b.reserve(static_cast<std::size_t>(heads) * rows * rows * sizeof(float));
        }
        ff_output.reserve(act_bytes);
        float* device_normed = ff_normed.data<float>();
        float* device_q = att_q.data<float>();
        float* device_k = att_k.data<float>();
        float* device_v = att_v.data<float>();
        float* device_scores = att_scores.data<float>();
        float* device_output = ff_output.data<float>();
        const float alpha = 1.0f, beta = 0.0f;
        if (qw.packed()) {
            q8.encoder_projection<Q8Op::QKV>(enc_x.data<float>(), norm_weights, rows,
                {q8.view(qw,true),nullptr,device_q}, {q8.view(kw,true),nullptr,device_k},
                {q8.view(vw,true),nullptr,device_v});
        } else {
            rms_norm_rows<<<rows, 128>>>(enc_x.data<float>(), device_normed, norm_weights, width,
                                         2.44140625e-10f);
            check(cudaGetLastError(), "launch CUDA resident attention RMSNorm");
            float* qkv_out[3] = {device_q, device_k, device_v};
            for (int i = 0; i < 3; ++i)
                gemm_tn_tensor(width, rows, width, i == 0 ? qw : (i == 1 ? kw : vw), device_normed,
                               width, qkv_out[i], width, "cuBLAS QKV product");
        }
        upload_rotary(cos_m, true);
        upload_rotary(sin_m, false);
        if (qw.packed()) {
            q8_qk96<<<dim3(rows*2,2),128>>>(device_q,device_k,qn_weights,kn_weights,
                                            att_cos.data<float>(),att_sin.data<float>());
            check(cudaGetLastError(), "launch CUDA Q8 fused Q/K normalization and RoPE");
        } else {
            qknorm_rope_rows<<<rows * heads, 128>>>(device_q, qn_weights, att_cos.data<float>(),
                                                    att_sin.data<float>(), heads, head_dim, width,
                                                    2.44140625e-10f);
            check(cudaGetLastError(), "launch CUDA Q norm and RoPE");
            qknorm_rope_rows<<<rows * heads, 128>>>(device_k, kn_weights, att_cos.data<float>(),
                                                    att_sin.data<float>(), heads, head_dim, width,
                                                    2.44140625e-10f);
            check(cudaGetLastError(), "launch CUDA K norm and RoPE");
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        bool attn_done = false;
#ifdef NANO_CUDA_SM75_EXPERIMENT
        const bool request_warp = qw.packed() && q8.warp_requested();
        bool used_warp = false;
#endif
        if (use_lt && attn_lt_mode == 2 && rows <= 1536) {
            float* sb = att_scores_b.data<float>();
            LtAttnArm* sa = lt_attn_arm(2, rows, head_dim, width, device_k, device_q, sb);
            LtAttnArm* aa = lt_attn_arm(3, rows, head_dim, width, device_v, sb, device_output);
            if (sa && aa && lt_attn_call(sa, &scale, device_k, device_q, sb)) {
                if (use_softmax_online && rows <= 1024) {
#ifdef NANO_CUDA_SM75_EXPERIMENT
                    used_warp = request_warp && width == 768 && sm75_warp_softmax(sb, rows);
                    if (!used_warp)
#endif
                        softmax_rows_batched_online<<<heads * rows, 128>>>(sb, rows);
                } else {
                    softmax_rows_batched_passes<<<heads * rows, 128>>>(sb, rows);
                }
                check(cudaGetLastError(), "launch CUDA batched softmax");
                attn_done = lt_attn_call(aa, &alpha, device_v, sb, device_output);
            }
        }
#ifdef NANO_CUDA_SM75_EXPERIMENT
        if (request_warp) q8.record_softmax(used_warp && attn_done, rows, use_softmax_online);
#endif
        if (!attn_done && use_lt && attn_lt_mode == 1) {
            LtAttnArm* sa = lt_attn_arm(0, rows, head_dim, width, device_k, device_q, device_scores);
            LtAttnArm* aa = lt_attn_arm(1, rows, head_dim, width, device_v, device_scores, device_output);
            for (int h = 0; h < heads; ++h) {
                if (!lt_attn_call(sa, &scale, device_k + h * head_dim, device_q + h * head_dim, device_scores)) {
                    check(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, rows, head_dim, &scale,
                                      device_k + h * head_dim, width, device_q + h * head_dim, width,
                                      &beta, device_scores, rows),
                          "cuBLAS attention scores");
                }
                softmax_rows_inplace<<<rows, 128>>>(device_scores, rows);
                check(cudaGetLastError(), "launch CUDA softmax");
                if (!lt_attn_call(aa, &alpha, device_v + h * head_dim, device_scores, device_output + h * head_dim)) {
                    check(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, head_dim, rows, rows, &alpha,
                                      device_v + h * head_dim, width, device_scores, rows, &beta,
                                      device_output + h * head_dim, width),
                          "cuBLAS attention output");
                }
            }
            attn_done = true;
        }
        if (!attn_done) {
            for (int h = 0; h < heads; ++h) {
                check(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, rows, head_dim, &scale,
                                  device_k + h * head_dim, width, device_q + h * head_dim, width,
                                  &beta, device_scores, rows),
                      "cuBLAS attention scores");
                softmax_rows_inplace<<<rows, 128>>>(device_scores, rows);
                check(cudaGetLastError(), "launch CUDA softmax");
                check(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, head_dim, rows, rows, &alpha,
                                  device_v + h * head_dim, width, device_scores, rows, &beta,
                                  device_output + h * head_dim, width),
                      "cuBLAS attention output");
            }
        }
        if (out_w.packed()) {
            q8.encoder_projection<Q8Op::Residual>(device_output, nullptr, rows,
                {q8.view(out_w,true),out_b_dev,enc_x.data<float>()});
            return true;
        }
        float* final_out = att_q.data<float>();
        gemm_tn_tensor(width, rows, width, out_w, device_output, width, final_out, width, "cuBLAS attention out product");
        {
            const std::size_t total = static_cast<std::size_t>(rows) * width;
            const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
            bias_add_rows<<<blocks, 256>>>(final_out, out_b_dev, total, width);
            check(cudaGetLastError(), "launch CUDA attention out bias");
            axpy_kernel<<<blocks, 256>>>(enc_x.data<float>(), final_out, total);
            check(cudaGetLastError(), "launch CUDA resident attention residual");
        }
        return true;
    }

    bool enc_convolution(const Tensor& norm_w, const Tensor& pw1_w,
                         const Tensor& pw1_b, const Tensor& dw_w, const Tensor& dw_b,
                         const Tensor& bn_mean, const Tensor& bn_var, const Tensor& bn_gain,
                         const Tensor& bn_shift, const Tensor& pw2_w, const Tensor& pw2_b) {
        const std::lock_guard<std::mutex> lock(mutex);
        const int width = enc_cols;
        const auto pointwise_ok2 = [](const Tensor& w) {
            return w.shape.size() == 2 ||
                   (w.shape.size() == 3 && w.shape[2] == 1) ||
                   (w.shape.size() == 4 && w.shape[2] == 1 && w.shape[3] == 1);
        };
        if (device < 0 || !enc_valid || !pointwise_ok2(pw1_w) || dw_w.shape.size() != 3 ||
            !pointwise_ok2(pw2_w) || dw_w.shape[0] != width) {
            return false;
        }
        const int kernel = dw_w.shape[2];
        const int rows = enc_rows;
        if (pw1_w.shape[0] != 2 * width || pw1_w.shape[1] != width ||
            pw2_w.shape[0] != width || pw2_w.shape[1] != width ||
            pw1_b.data.size() != static_cast<std::size_t>(2 * width) ||
            dw_b.data.size() != static_cast<std::size_t>(width) ||
            bn_mean.data.size() != static_cast<std::size_t>(width) ||
            bn_var.data.size() != static_cast<std::size_t>(width) ||
            bn_gain.data.size() != static_cast<std::size_t>(width) ||
            bn_shift.data.size() != static_cast<std::size_t>(width) ||
            norm_w.data.size() != static_cast<std::size_t>(width) ||
            pw2_b.data.size() != static_cast<std::size_t>(width)) {
            return false;
        }
        int current_device = -1;
        check(cudaGetDevice(&current_device), "read current CUDA device");
        if (current_device != device) {
            check(cudaSetDevice(device), "select CUDA device for resident convolution");
        }
        const float* norm_weights = cached_weights_f32(norm_w);
        const float* pw1_bias = cached_weights_f32(pw1_b);
        const float* dw_weights = cached_weights_f32(dw_w);
        const float* dw_bias = cached_weights_f32(dw_b);
        const float* mean_weights = cached_weights_f32(bn_mean);
        const float* var_weights = cached_weights_f32(bn_var);
        const float* gain_weights = cached_weights_f32(bn_gain);
        const float* shift_weights = cached_weights_f32(bn_shift);
        const float* pw2_bias = cached_weights_f32(pw2_b);
        const std::size_t act_bytes = static_cast<std::size_t>(rows) * width * sizeof(float);
        if (pw1_w.packed()) {
            conv_gates.reserve(act_bytes);
            q8.encoder_projection<Q8Op::GLU>(enc_x.data<float>(), norm_weights, rows,
                {q8.view(pw1_w,true),pw1_bias,conv_gates.data<float>()});
            const auto dw = q8.depthwise(conv_gates.data<float>(), rows, dw_weights, dw_bias,
                                         mean_weights, var_weights, gain_weights, shift_weights);
            q8.project<Q8Op::Residual>(dw, rows, {q8.view(pw2_w,true),pw2_bias,enc_x.data<float>()});
            return true;
        }
        ff_normed.reserve(act_bytes);
        conv_gates.reserve(act_bytes * 2);
        ff_output.reserve(act_bytes);
        att_q.reserve(act_bytes);
        float* device_normed = ff_normed.data<float>();
        float* device_gates = conv_gates.data<float>();
        float* device_dw = ff_output.data<float>();
        float* device_final = att_q.data<float>();
        rms_norm_rows<<<rows, 128>>>(enc_x.data<float>(), device_normed, norm_weights, width,
                                     2.44140625e-10f);
        check(cudaGetLastError(), "launch CUDA resident convolution RMSNorm");
        const float alpha = 1.0f;
        const float beta = 0.0f;
        (void)alpha; (void)beta;
        gemm_tn_tensor(2 * width, rows, width, pw1_w, device_normed, width, device_gates, 2 * width, "cuBLAS pointwise1 product");
        if (use_fused_elem) {
            const std::size_t glu_total = static_cast<std::size_t>(rows) * width;
            const unsigned int glu_blocks =
                static_cast<unsigned int>((glu_total + 255) / 256);
            bias_sigmoid_glu<<<glu_blocks, 256>>>(device_gates, pw1_bias, glu_total, width);
            check(cudaGetLastError(), "launch CUDA fused bias/GLU");
        } else {
            const std::size_t total = static_cast<std::size_t>(rows) * 2 * width;
            const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
            bias_add_rows<<<blocks, 256>>>(device_gates, pw1_bias, total, 2 * width);
            check(cudaGetLastError(), "launch CUDA pointwise1 bias");
            const std::size_t glu_total = static_cast<std::size_t>(rows) * width;
            const unsigned int glu_blocks =
                static_cast<unsigned int>((glu_total + 255) / 256);
            sigmoid_glu<<<glu_blocks, 256>>>(device_gates, glu_total, width);
            check(cudaGetLastError(), "launch CUDA sigmoid GLU");
        }
        depthwise_bn_silu<<<rows, 256>>>(device_gates, device_dw, dw_weights, dw_bias,
                                         mean_weights, var_weights, gain_weights, shift_weights,
                                         rows, width, kernel, (kernel - 1) / 2, 2 * width);
        check(cudaGetLastError(), "launch CUDA depthwise convolution");
        gemm_tn_tensor(width, rows, width, pw2_w, device_dw, width, device_final, width, "cuBLAS pointwise2 product");
        {
            const std::size_t total = static_cast<std::size_t>(rows) * width;
            const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
            bias_add_rows<<<blocks, 256>>>(device_final, pw2_bias, total, width);
            check(cudaGetLastError(), "launch CUDA pointwise2 bias");
            axpy_kernel<<<blocks, 256>>>(enc_x.data<float>(), device_final, total);
            check(cudaGetLastError(), "launch CUDA resident convolution residual");
        }
        return true;
    }

    void upload_rotary(const Matrix& m, bool cosine) {
        DeviceBuffer& buffer = cosine ? att_cos : att_sin;
        const float*& cached_src = cosine ? last_cos_src : last_sin_src;
        int& cached_rows = cosine ? last_cos_rows : last_sin_rows;
        int& cached_cols = cosine ? last_cos_cols : last_sin_cols;
        if (cached_src == m.data.data() && cached_rows == m.rows && cached_cols == m.cols) return;
        buffer.reserve(m.data.size() * sizeof(float));
        check(cudaMemcpy(buffer.data<float>(), m.data.data(), m.data.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              "upload rotary table");
        cached_src = m.data.data();
        cached_rows = m.rows;
        cached_cols = m.cols;
    }

    FusedFF& fused_gate_up(const Tensor& gate_w, const Tensor& up_w,
                           const Tensor& gate_bias, const Tensor& up_bias) {
        if (const auto it = fused_ff.find(&gate_w); it != fused_ff.end()) return it->second;
        FusedFF fused;
        fused.w.reserve((gate_w.data.size() + up_w.data.size()) * sizeof(float));
        check(cudaMemcpy(fused.w.data<float>(), gate_w.data.data(),
                         gate_w.data.size() * sizeof(float), cudaMemcpyHostToDevice),
              "upload fused gate weight");
        check(cudaMemcpy(fused.w.data<float>() + gate_w.data.size(), up_w.data.data(),
                         up_w.data.size() * sizeof(float), cudaMemcpyHostToDevice),
              "upload fused up weight");
        fused.b.reserve((gate_bias.data.size() + up_bias.data.size()) * sizeof(float));
        check(cudaMemcpy(fused.b.data<float>(), gate_bias.data.data(),
                         gate_bias.data.size() * sizeof(float), cudaMemcpyHostToDevice),
              "upload fused gate bias");
        check(cudaMemcpy(fused.b.data<float>() + gate_bias.data.size(), up_bias.data.data(),
                         up_bias.data.size() * sizeof(float), cudaMemcpyHostToDevice),
              "upload fused up bias");
        if (use_lt) {
            fused.wt.reserve(fused.w.size());
            const std::size_t total = gate_w.data.size() + up_w.data.size();
            const unsigned int blocks = static_cast<unsigned int>(
                std::min<std::size_t>((total + 255) / 256, 65535));
            transpose_kernel<<<blocks, 256>>>(fused.w.data<float>(), fused.wt.data<float>(),
                                              static_cast<int>(gate_w.shape[0] + up_w.shape[0]),
                                              static_cast<int>(gate_w.shape[1]));
            check(cudaGetLastError(), "launch fused weight transpose");
            check(cudaDeviceSynchronize(), "synchronize fused weight transpose");
            fused.w.release();
        }
        const auto [it, inserted] = fused_ff.emplace(&gate_w, std::move(fused));
        (void)inserted;
        return it->second;
    }

    const I8Weight* cached_i8_weights(const Tensor& w, const Tensor* fold = nullptr) {
        auto& cache = fold ? weights_i8f : weights_i8;
        const auto found = cache.find(&w);
        if (found != cache.end()) return found->second.ok ? &found->second : nullptr;
        I8Weight iw;
        const bool shape_ok = w.shape.size() == 2 && w.shape[1] >= 64 && w.shape[1] % 64 == 0 &&
                              w.data.size() == static_cast<std::size_t>(w.shape[0]) * w.shape[1] &&
                              (!fold || fold->data.size() == static_cast<std::size_t>(w.shape[1]));
        if (shape_ok) {
            const int rows = w.shape[0], cols = w.shape[1], groups = cols / 64;
            std::vector<int8_t> q(w.data.size());
            std::vector<float> sc(static_cast<std::size_t>(rows) * groups);
            const float* foldp = fold ? fold->data.data() : nullptr;
            auto quantize_rows = [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    for (int g = 0; g < groups; ++g) {
                        const float* seg = w.data.data() + std::size_t(r) * cols + g * 64;
                        float mx = 0.f;
                        for (int k = 0; k < 64; ++k) {
                            const float fv = foldp ? seg[k] * foldp[g * 64 + k] : seg[k];
                            mx = std::max(mx, std::fabs(fv));
                        }
                        const float s = mx > 0.f ? mx / 127.0f : 1.0f;
                        sc[std::size_t(r) * groups + g] = s;
                        int8_t* dst = q.data() + std::size_t(r) * cols + g * 64;
                        for (int k = 0; k < 64; ++k) {
                            const float fv = foldp ? seg[k] * foldp[g * 64 + k] : seg[k];
                            float v = std::round(fv / s);
                            dst[k] = static_cast<int8_t>(std::max(-127.f, std::min(127.f, v)));
                        }
                    }
                }
            };
            const unsigned hw = std::thread::hardware_concurrency();
            const int nthreads = rows >= 64 ? static_cast<int>(std::min(8u, hw == 0 ? 1u : hw)) : 1;
            if (nthreads <= 1) {
                quantize_rows(0, rows);
            } else {
                std::vector<std::thread> pool;
                pool.reserve(nthreads);
                for (int t = 0; t < nthreads; ++t) {
                    const int r0 = rows * t / nthreads;
                    const int r1 = rows * (t + 1) / nthreads;
                    pool.emplace_back(quantize_rows, r0, r1);
                }
                for (auto& th : pool) th.join();
            }
            try {
                iw.w.reserve(q.size() * sizeof(int8_t));
                check(cudaMemcpy(iw.w.data<int8_t>(), q.data(), q.size() * sizeof(int8_t), cudaMemcpyHostToDevice),
                      "upload i8 decoder weight");
                iw.scales.reserve(sc.size() * sizeof(float));
                check(cudaMemcpy(iw.scales.data<float>(), sc.data(), sc.size() * sizeof(float), cudaMemcpyHostToDevice),
                      "upload i8 decoder scales");
                iw.ok = true;
            } catch (const std::exception&) {
                cudaGetLastError();
                iw.ok = false;
            }
        }
        const auto [iter, inserted] = cache.emplace(&w, std::move(iw));
        return iter->second.ok ? &iter->second : nullptr;
    }

    const __half* cached_weights(const Tensor& weight) {
        const auto found = weights.find(&weight);
        if (found != weights.end()) {
            return found->second.data<__half>();
        }

        const std::size_t count = weight.data.size();
        DeviceBuffer device_weights;
        device_weights.reserve(count * sizeof(__half));
        float_workspace.reserve(count * sizeof(float));
        check(cudaMemcpy(float_workspace.data<float>(), weight.data.data(), count * sizeof(float), cudaMemcpyHostToDevice),
              "upload CUDA linear weight");
        __half* data = device_weights.data<__half>();
        launch_conversion(float_workspace.data<float>(), data, count);
        weights.emplace(&weight, std::move(device_weights));
        weight_bytes += count * sizeof(__half);
        return data;
    }

    const float* cached_weights_f32(const Tensor& weight) {
        const auto found = weights_f32.find(&weight);
        if (found != weights_f32.end()) {
            return found->second.data<float>();
        }
        DeviceBuffer device_weights;
        device_weights.reserve(weight.data.size() * sizeof(float));
        check(cudaMemcpy(device_weights.data<float>(), weight.data.data(),
                         weight.data.size() * sizeof(float), cudaMemcpyHostToDevice),
              "upload CUDA FP32 weight");
        const float* data = device_weights.data<float>();
        weights_f32.emplace(&weight, std::move(device_weights));
        return data;
    }

    int device = -1;
    int device_major = 0, device_minor = 0;
    std::string device_name;
    cublasHandle_t blas = nullptr;
    cublasLtHandle_t lt = nullptr;
    bool use_lt = false;
    DeviceBuffer lt_ws;
    std::size_t lt_ws_size = 0;
    std::map<std::tuple<int, int, int, int, int, int, int>, cublasLtMatmulAlgo_t> lt_algos;
    std::map<std::tuple<int, int, int, int>, LtAttnArm> lt_attn_arms;
    char* pinned_buf = nullptr;
    std::size_t pinned_cap = 0;
    bool use_pinned_copy = true;
    int attn_lt_mode = 1;
    Q8Engine q8;
    Q8Decoder q8_decoder;
    Q8Rows final_rows{};
    int final_frames = 0;
    uint64_t ticket_counter = 0, pending_ticket = 0;
    std::unordered_map<const Tensor*, I8Weight> weights_i8;
    std::unordered_map<const Tensor*, I8Weight> weights_i8f;
    bool use_i8gemv = false;
    bool use_normfold = true;
    bool use_attn_fused = true;
    int lt_select_mode = 2;
    bool lt_warmed = false;
    bool use_attn_fp16kv = true;
    bool use_qfuse = true;
    bool use_softmax_online = true;
    bool use_merged_gemv = true;
    bool use_fused_elem = true;
    std::mutex mutex;
    std::unordered_map<const Tensor*, DeviceBuffer> weights;
    std::unordered_map<const Tensor*, DeviceBuffer> weights_f32;

    std::unordered_map<const Tensor*, FusedFF> fused_ff;
    std::unordered_map<const Tensor*, DeviceBuffer> weights_t2;
    DeviceBuffer ff_input;
    DeviceBuffer ff_normed;
    DeviceBuffer ff_gateup;
    DeviceBuffer ff_output;
    DeviceBuffer pf_patches;
    DeviceBuffer pf_a;
    DeviceBuffer pf_b;
    DeviceBuffer pf_flat;
    DeviceBuffer att_q;
    DeviceBuffer att_k;
    DeviceBuffer att_v;
    DeviceBuffer att_scores;
    DeviceBuffer att_scores_b;
    DeviceBuffer enc_x;
    int enc_rows = 0, enc_cols = 0;
    bool enc_valid = false;
    DeviceBuffer logmel_fft, logmel_spec, logmel_pw, logmel_mel, fb_dev, fb_t_dev;
    cufftHandle fft_plan = 0;
    int fft_plan_frames = 0;
    const Tensor* fb_src = nullptr;
    DeviceBuffer att_cos;
    DeviceBuffer att_sin;
    DeviceBuffer conv_gates;
    const float* last_cos_src = nullptr;
    const float* last_sin_src = nullptr;
    int last_cos_rows = 0, last_cos_cols = 0;
    int last_sin_rows = 0, last_sin_cols = 0;
    DeviceBuffer float_workspace;
    DeviceBuffer half_workspace;
    DeviceBuffer device_output;
    std::size_t weight_bytes = 0;
    std::size_t gemm_calls = 0;
    std::size_t matvec_calls = 0;
    std::size_t fallback_calls = 0;
    std::size_t resident_heads = 0, resident_misses = 0;
    std::size_t boundary_patch_calls = 0, boundary_input_bytes = 0;
    std::size_t boundary_chains = 0, boundary_fallbacks = 0, boundary_chain_bytes = 0;
};

std::unique_ptr<Backend> backend;

} // namespace

void configure_cuda() {
    if (backend) {
        throw std::runtime_error("CUDA backend is already initialized for this model process");
    }
    backend = std::make_unique<Backend>();
}

#ifdef NANO_CUDA_FP32GEMM
bool cuda_q8_boundary(const Model& model, int frames, Matrix& logits, Matrix& mel_on_miss) {
    return backend && backend->q8_boundary(model, frames, logits, mel_on_miss);
}

bool cuda_boundary_conv5(const Matrix& input, const Tensor& weight, const Tensor& bias,
                         int dilation, Matrix& output, const Tensor* pw, const Tensor* pw_bias,
                         Matrix* verify_hidden) {
    // Match Nano mel_proj and blocks.{0,1,2,3}.conv only. One-row requests
    // must remain GEMV; CPU, non-resident weights and unknown shapes fall back.
    if (!backend || !weight.resident || !bias.resident || &input == &output ||
        input.rows < 2 || input.rows > 3500 || (input.cols != 128 && input.cols != 256) ||
        input.data.size() != std::size_t(input.rows) * input.cols ||
        (input.cols == 128 && dilation != 1) ||
        (dilation != 1 && dilation != 2 && dilation != 4 && dilation != 8) ||
        weight.shape.size() != 3 || weight.shape[0] != 256 || weight.shape[1] != input.cols ||
        weight.shape[2] != 5 || weight.data.size() != 256u * input.cols * 5 ||
        bias.shape.size() != 1 || bias.shape[0] != 256 || bias.data.size() != 256)
        return false;
    if (pw || pw_bias || verify_hidden) {
        if (!pw || !pw_bias || input.cols != 256 || !pw->resident || !pw_bias->resident ||
            verify_hidden == &input || verify_hidden == &output || pw->shape.size() != 3 ||
            pw->shape[0] != 256 || pw->shape[1] != 256 || pw->shape[2] != 1 ||
            pw->data.size() != 256u * 256 || pw_bias->shape.size() != 1 ||
            pw_bias->shape[0] != 256 || pw_bias->data.size() != 256)
            return false;
    }
    Matrix result(input.rows, 256);
    if (!backend->linear(input, weight, &bias, result, dilation, pw, pw_bias, verify_hidden))
        return false;
    output = std::move(result);
    return true;
}
#endif

bool cuda_linear(const Matrix& input, const Tensor& weight, const Tensor* bias, Matrix& output) {
    // The caller only dispatches process-lifetime checkpoint weights into this cache.
    return backend && backend->linear(input, weight, bias, output);
}

bool cuda_feed_forward(const Matrix& input, const Tensor& norm_w, const Tensor& gate_w,
                       const Tensor& up_w, const Tensor& gate_bias, const Tensor& up_bias,
                       const Tensor& down_w, const Tensor& down_b, Matrix& output) {
    return backend && backend->feed_forward(input, norm_w, gate_w, up_w, gate_bias, up_bias,
                                            down_w, down_b, output);
}

bool cuda_attention(const Matrix& input, const Tensor& norm_w, const Tensor& qw,
                    const Tensor& kw, const Tensor& vw, const Tensor& qn_w, const Tensor& kn_w,
                    const Tensor& out_w, const Tensor& out_b, const Matrix& cos, const Matrix& sin,
                    Matrix& output) {
    return backend && backend->attention(input, norm_w, qw, kw, vw, qn_w, kn_w, out_w, out_b,
                                         cos, sin, output);
}


bool cuda_pre_encode(const Matrix& mel, const Tensor& conv0_w, const Tensor& conv0_b,
                     const Tensor& sd1_w, const Tensor& sd1_b, const Tensor& proj3_w,
                     const Tensor& proj3_b, const Tensor& sd2_w, const Tensor& sd2_b,
                     const Tensor& proj6_w, const Tensor& proj6_b, const Tensor& out_w,
                     const Tensor& out_b, Matrix& output) {
    return backend && backend->pre_encode(mel, conv0_w, conv0_b, sd1_w, sd1_b, proj3_w,
                                          proj3_b, sd2_w, sd2_b, proj6_w, proj6_b, out_w,
                                          out_b, output);
}


bool cuda_logmel_frontend_resident(const float* pcm, std::size_t pcm_n,
                      const Tensor& window, const Tensor& filter,
                      const Tensor& conv0_w, const Tensor& conv0_b,
                      const Tensor& sd1_w, const Tensor& sd1_b,
                      const Tensor& proj3_w, const Tensor& proj3_b,
                      const Tensor& sd2_w, const Tensor& sd2_b,
                      const Tensor& proj6_w, const Tensor& proj6_b,
                      const Tensor& out_w, const Tensor& out_b,
                      Matrix* mel_out, double* feature_s) {
    return backend && backend->logmel_frontend_resident(
        pcm, pcm_n, window, filter, conv0_w, conv0_b, sd1_w, sd1_b, proj3_w, proj3_b,
        sd2_w, sd2_b, proj6_w, proj6_b, out_w, out_b, mel_out, feature_s);
}

void cuda_upload_q8(const int8_t* bytes, size_t size, size_t offset, size_t total, size_t matrices) {
    if (!backend) throw std::runtime_error("CUDA Q8 upload requires a CUDA backend");
    backend->upload_q8(bytes, size, offset, total, matrices);
}

void cuda_decode_q8(const Model& model, const Matrix& encoder, const std::vector<int>& prompt,
                    int limit, int eos, std::vector<int>& generated, uint64_t ticket) {
    if (!backend) throw std::runtime_error("CUDA Q8 model requires a CUDA backend");
    backend->decode_q8(model, encoder, prompt, limit, eos, generated, ticket);
}

bool cuda_decode_continue(const Model& model, const std::vector<DevKvRef>& self_kv,
                          const std::vector<DevKvRef>& cross_kv, const Matrix& cos_all,
                          const Matrix& sin_all, int heads, int kv_heads, int dim, float eps,
                          int initial_pos, int first_token, int max_steps, int eos_id,
                          std::vector<int>& generated_out) {
    return backend && backend->decode_continue(model, self_kv, cross_kv, cos_all, sin_all, heads,
                                               kv_heads, dim, eps, initial_pos, first_token,
                                               max_steps, eos_id, generated_out);
}

bool cuda_convolution(const Matrix& input, const Tensor& norm_w, const Tensor& pw1_w,
                      const Tensor& pw1_b, const Tensor& dw_w, const Tensor& dw_b,
                      const Tensor& bn_mean, const Tensor& bn_var, const Tensor& bn_gain,
                      const Tensor& bn_shift, const Tensor& pw2_w, const Tensor& pw2_b,
                      Matrix& output) {
    return backend && backend->convolution(input, norm_w, pw1_w, pw1_b, dw_w, dw_b, bn_mean,
                                           bn_var, bn_gain, bn_shift, pw2_w, pw2_b, output);
}

bool cuda_enc_load(const Matrix& input) {
    return backend && backend->enc_load(input);
}

bool cuda_enc_feed_forward(const Tensor& norm_w, const Tensor& gate_w,
                           const Tensor& up_w, const Tensor& gate_bias, const Tensor& up_bias,
                           const Tensor& down_w, const Tensor& down_b, float residual_scale) {
    return backend && backend->enc_feed_forward(norm_w, gate_w, up_w, gate_bias, up_bias,
                                                down_w, down_b, residual_scale);
}

bool cuda_enc_attention(const Tensor& norm_w, const Tensor& qw,
                        const Tensor& kw, const Tensor& vw, const Tensor& qn_w, const Tensor& kn_w,
                        const Tensor& out_w, const Tensor& out_b, const Matrix& cos, const Matrix& sin) {
    return backend && backend->enc_attention(norm_w, qw, kw, vw, qn_w, kn_w, out_w, out_b, cos, sin);
}

bool cuda_enc_convolution(const Tensor& norm_w, const Tensor& pw1_w,
                          const Tensor& pw1_b, const Tensor& dw_w, const Tensor& dw_b,
                          const Tensor& bn_mean, const Tensor& bn_var, const Tensor& bn_gain,
                          const Tensor& bn_shift, const Tensor& pw2_w, const Tensor& pw2_b) {
    return backend && backend->enc_convolution(norm_w, pw1_w, pw1_b, dw_w, dw_b, bn_mean,
                                               bn_var, bn_gain, bn_shift, pw2_w, pw2_b);
}

bool cuda_enc_snapshot(Matrix& output) {
    return backend && backend->enc_snapshot(output);
}

bool cuda_enc_final_norm(Matrix& output, const Tensor& norm_w, uint64_t* ticket) {
    return backend && backend->enc_final_norm(output, norm_w, ticket);
}

} // namespace nano
