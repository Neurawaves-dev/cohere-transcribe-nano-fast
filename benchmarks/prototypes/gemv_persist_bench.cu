#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cuda_runtime.h>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){printf("cuda err line %d: %s\n",__LINE__,cudaGetErrorString(e));exit(1);}}while(0)

// warp-per-row plain (no norm scale): timing bound for ssq cost
__global__ void gemv_warp_plain(const int8_t* W, const float* scales, const float* x, float* y,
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

// current integrated norm-folded kernel (single ssq accumulator)
__global__ void gemv_warp_norm1(const int8_t* W, const float* scales, const float* x, float* y,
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

// 4-accumulator ssq variant
__global__ void gemv_warp_norm4(const int8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows, float eps) {
    const int row = (blockIdx.x * (blockDim.x / 32)) + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const uint2* wrow = reinterpret_cast<const uint2*>(W + std::size_t(row) * K);
    const float* srow = scales + std::size_t(row) * (K / 64);
    const int vecs = K / 8;
    float acc = 0.f;
    float ss[4] = {0.f, 0.f, 0.f, 0.f};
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
            ss[i & 3] = fmaf(xs[i], xs[i], ss[i & 3]);
        }
        float part = (p[0] + p[1]) + (p[2] + p[3]);
        acc = fmaf(part, srow[v >> 3], acc);
    }
    float sum = acc;
    float ssum = (ss[0] + ss[1]) + (ss[2] + ss[3]);
    for (int delta = 16; delta > 0; delta /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, delta);
        ssum += __shfl_down_sync(0xffffffffu, ssum, delta);
    }
    if (lane == 0) {
        const float scale = rsqrtf(ssum / static_cast<float>(K) + eps);
        y[row] = sum * scale;
    }
}


// two rows per warp, plain (activation loads shared across the two rows)
__global__ void gemv_warp2rows(const int8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows) {
    const int warp_id = (blockIdx.x * (blockDim.x / 32)) + threadIdx.x / 32;
    const int r0 = warp_id * 2;
    if (r0 >= rows) return;
    const int r1 = min(r0 + 1, rows - 1);
    const int lane = threadIdx.x % 32;
    const uint2* wrow0 = reinterpret_cast<const uint2*>(W + std::size_t(r0) * K);
    const uint2* wrow1 = reinterpret_cast<const uint2*>(W + std::size_t(r1) * K);
    const float* srow0 = scales + std::size_t(r0) * (K / 64);
    const float* srow1 = scales + std::size_t(r1) * (K / 64);
    const int vecs = K / 8;
    float acc0 = 0.f, acc1 = 0.f;
    for (int v = lane; v < vecs; v += 32) {
        const float4* x4 = reinterpret_cast<const float4*>(x + v * 8);
        float4 xa = x4[0], xb = x4[1];
        const float xs[8] = {xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w};
        uint2 raw0 = __ldcs(wrow0 + v);
        uint2 raw1 = __ldcs(wrow1 + v);
        const uint32_t words0[2] = {raw0.x, raw0.y};
        const uint32_t words1[2] = {raw1.x, raw1.y};
        float p0[4] = {0.f, 0.f, 0.f, 0.f};
        float p1[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float w0 = (float)(((int32_t)(words0[i >> 2] << (24 - ((i & 3) * 8)))) >> 24);
            const float w1 = (float)(((int32_t)(words1[i >> 2] << (24 - ((i & 3) * 8)))) >> 24);
            p0[i & 3] = fmaf(w0, xs[i], p0[i & 3]);
            p1[i & 3] = fmaf(w1, xs[i], p1[i & 3]);
        }
        acc0 = fmaf((p0[0] + p0[1]) + (p0[2] + p0[3]), srow0[v >> 3], acc0);
        acc1 = fmaf((p1[0] + p1[1]) + (p1[2] + p1[3]), srow1[v >> 3], acc1);
    }
    float sum0 = acc0, sum1 = acc1;
    for (int delta = 16; delta > 0; delta /= 2) {
        sum0 += __shfl_down_sync(0xffffffffu, sum0, delta);
        sum1 += __shfl_down_sync(0xffffffffu, sum1, delta);
    }
    if (lane == 0) {
        y[r0] = sum0;
        if (r1 > r0) y[r1] = sum1;
    }
}

// two rows per warp, norm-folded (ssq computed once and shared)
__global__ void gemv_warp2rows_norm(const int8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows, float eps) {
    const int warp_id = (blockIdx.x * (blockDim.x / 32)) + threadIdx.x / 32;
    const int r0 = warp_id * 2;
    if (r0 >= rows) return;
    const int r1 = min(r0 + 1, rows - 1);
    const int lane = threadIdx.x % 32;
    const uint2* wrow0 = reinterpret_cast<const uint2*>(W + std::size_t(r0) * K);
    const uint2* wrow1 = reinterpret_cast<const uint2*>(W + std::size_t(r1) * K);
    const float* srow0 = scales + std::size_t(r0) * (K / 64);
    const float* srow1 = scales + std::size_t(r1) * (K / 64);
    const int vecs = K / 8;
    float acc0 = 0.f, acc1 = 0.f;
    float ssq = 0.f;
    for (int v = lane; v < vecs; v += 32) {
        const float4* x4 = reinterpret_cast<const float4*>(x + v * 8);
        float4 xa = x4[0], xb = x4[1];
        const float xs[8] = {xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w};
        uint2 raw0 = __ldcs(wrow0 + v);
        uint2 raw1 = __ldcs(wrow1 + v);
        const uint32_t words0[2] = {raw0.x, raw0.y};
        const uint32_t words1[2] = {raw1.x, raw1.y};
        float p0[4] = {0.f, 0.f, 0.f, 0.f};
        float p1[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float w0 = (float)(((int32_t)(words0[i >> 2] << (24 - ((i & 3) * 8)))) >> 24);
            const float w1 = (float)(((int32_t)(words1[i >> 2] << (24 - ((i & 3) * 8)))) >> 24);
            p0[i & 3] = fmaf(w0, xs[i], p0[i & 3]);
            p1[i & 3] = fmaf(w1, xs[i], p1[i & 3]);
            ssq = fmaf(xs[i], xs[i], ssq);
        }
        acc0 = fmaf((p0[0] + p0[1]) + (p0[2] + p0[3]), srow0[v >> 3], acc0);
        acc1 = fmaf((p1[0] + p1[1]) + (p1[2] + p1[3]), srow1[v >> 3], acc1);
    }
    float sum0 = acc0, sum1 = acc1, ssum = ssq;
    for (int delta = 16; delta > 0; delta /= 2) {
        sum0 += __shfl_down_sync(0xffffffffu, sum0, delta);
        sum1 += __shfl_down_sync(0xffffffffu, sum1, delta);
        ssum += __shfl_down_sync(0xffffffffu, ssum, delta);
    }
    if (lane == 0) {
        const float scale = rsqrtf(ssum / static_cast<float>(K) + eps);
        y[r0] = sum0 * scale;
        if (r1 > r0) y[r1] = sum1 * scale;
    }
}

__global__ void gemv_warp_plain_ldg(const int8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows) {
    const int row = (blockIdx.x * (blockDim.x / 32)) + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const uint2* wrow = reinterpret_cast<const uint2*>(W + std::size_t(row) * K);
    const float* srow = scales + std::size_t(row) * (K / 64);
    const int vecs = K / 8;
    float acc = 0.f;
    for (int v = lane; v < vecs; v += 32) {
        uint2 raw = __ldg(wrow + v);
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


__global__ void gemv_warp_norm1_ldg(const int8_t* W, const float* scales, const float* x, float* y,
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
        uint2 raw = __ldg(wrow + v);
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

__global__ void gemv_warp_plain_pl(const int8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows) {
    const int row = (blockIdx.x * (blockDim.x / 32)) + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const uint2* wrow = reinterpret_cast<const uint2*>(W + std::size_t(row) * K);
    const float* srow = scales + std::size_t(row) * (K / 64);
    const int vecs = K / 8;
    float acc = 0.f;
    for (int v = lane; v < vecs; v += 32) {
        uint2 raw = wrow[v];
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

// current integrated norm-folded kernel (single ssq accumulator)

__global__ void gemv_warp_norm1_pl(const int8_t* W, const float* scales, const float* x, float* y,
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
        uint2 raw = wrow[v];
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

// 4-accumulator ssq variant

// plain warp kernel with explicit 4-chunk software-pipelined weight loads
__global__ void gemv_warp_preload4(const int8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows) {
    const int row = (blockIdx.x * (blockDim.x / 32)) + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const uint2* wrow = reinterpret_cast<const uint2*>(W + std::size_t(row) * K);
    const float* srow = scales + std::size_t(row) * (K / 64);
    const int vecs = K / 8;
    float acc = 0.f;
    int v = lane;
    for (; v + 96 < vecs; v += 128) {
        uint2 raws[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) raws[u] = __ldcs(wrow + v + u * 32);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int vv = v + u * 32;
            const uint32_t words[2] = {raws[u].x, raws[u].y};
            const float4* x4 = reinterpret_cast<const float4*>(x + vv * 8);
            float4 xa = x4[0], xb = x4[1];
            const float xs[8] = {xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w};
            float pp[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float w = (float)(((int32_t)(words[i >> 2] << (24 - ((i & 3) * 8)))) >> 24);
                pp[i & 3] = fmaf(w, xs[i], pp[i & 3]);
            }
            acc = fmaf((pp[0] + pp[1]) + (pp[2] + pp[3]), srow[vv >> 3], acc);
        }
    }
    for (; v < vecs; v += 32) {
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
        }
        acc = fmaf((pp[0] + pp[1]) + (pp[2] + pp[3]), srow[v >> 3], acc);
    }
    float sum = acc;
    for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) y[row] = sum;
}


// persistent warp-per-row: fixed grid, warps stride over rows
__global__ void gemv_warp_persist_plain(const int8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows) {
    const int warp_id = (blockIdx.x * (blockDim.x / 32)) + threadIdx.x / 32;
    const int total_warps = gridDim.x * (blockDim.x / 32);
    const int lane = threadIdx.x % 32;
    const int vecs = K / 8;
    for (int row = warp_id; row < rows; row += total_warps) {
        const uint2* wrow = reinterpret_cast<const uint2*>(W + std::size_t(row) * K);
        const float* srow = scales + std::size_t(row) * (K / 64);
        float acc = 0.f;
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
            }
            acc = fmaf((pp[0] + pp[1]) + (pp[2] + pp[3]), srow[v >> 3], acc);
        }
        float sum = acc;
        for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
        if (lane == 0) y[row] = sum;
    }
}

__global__ void gemv_warp_persist_norm1(const int8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows, float eps) {
    const int warp_id = (blockIdx.x * (blockDim.x / 32)) + threadIdx.x / 32;
    const int total_warps = gridDim.x * (blockDim.x / 32);
    const int lane = threadIdx.x % 32;
    const int vecs = K / 8;
    for (int row = warp_id; row < rows; row += total_warps) {
        const uint2* wrow = reinterpret_cast<const uint2*>(W + std::size_t(row) * K);
        const float* srow = scales + std::size_t(row) * (K / 64);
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
            acc = fmaf((pp[0] + pp[1]) + (pp[2] + pp[3]), srow[v >> 3], acc);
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
}

__global__ void copy_kernel(const float4* in, float4* out, std::size_t n){
    std::size_t i = blockIdx.x*(std::size_t)blockDim.x+threadIdx.x;
    std::size_t stride = (std::size_t)gridDim.x*blockDim.x;
    for(; i<n; i+=stride) out[i]=in[i];
}

static uint64_t rng_state=0x123456789abcdefull;
static float frandn(){
    float s=0;
    for(int i=0;i<4;i++){ rng_state^=rng_state>>12; rng_state^=rng_state<<25; rng_state^=rng_state>>27; uint32_t v=(uint32_t)(rng_state*0x2545F4914F6CDD1Dull>>32); s += (v/4294967295.0f-0.5f); }
    return 2.0f*s;
}

int main(){
    setvbuf(stdout,nullptr,_IOLBF,0);
    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    {
        float *wa,*wb; const std::size_t bytes=256ull<<20;
        CK(cudaMalloc(&wa,bytes)); CK(cudaMalloc(&wb,bytes));
        CK(cudaMemset(wa,3,bytes));
        double t0=now();
        while(now()-t0<10.0){ copy_kernel<<<4096,256>>>((const float4*)wa,(float4*)wb,bytes/16); }
        CK(cudaDeviceSynchronize());
        CK(cudaFree(wa)); CK(cudaFree(wb));
    }
    const float EPS = 1e-5f;
    struct Shape{int rows,K;};
    const int BUFS=8;
    const char* names[13]={"plain","norm1","norm4","warp2rows","warp2rowsNorm","plain_ldg","norm1_ldg","plain256","plain_pl","norm1_pl","preload4","persist","persistNorm"};
    for(auto s : {Shape{3072,1024}, Shape{1024,1024}, Shape{16384,1024}, Shape{1024,3072}}){
        int R=s.rows,K=s.K;
        std::vector<float> Wh((size_t)R*K), Xh(K), NW(K);
        for(size_t i=0;i<Wh.size();i++) Wh[i]=frandn()*0.03f;
        for(int i=0;i<K;i++){ Xh[i]=frandn(); NW[i]=std::max(0.1f, 1.0f+0.3f*frandn()); }
        // folded weights Wf = W * NW per column, quantized per-group64
        std::vector<int8_t> Wq((size_t)R*K);
        std::vector<float> scg((size_t)R*(K/64));
        for(int r=0;r<R;r++){
            for(int g=0;g<K/64;g++){
                float mg=0;
                for(int k=g*64;k<g*64+64;k++) mg=std::max(mg,std::fabs(Wh[(size_t)r*K+k]*NW[k]));
                float sg=mg/127.0f; scg[(size_t)r*(K/64)+g]=sg;
                for(int k=g*64;k<g*64+64;k++){
                    float q=std::round(Wh[(size_t)r*K+k]*NW[k]/sg);
                    Wq[(size_t)r*K+k]=(int8_t)std::max(-127.f,std::min(127.f,q));
                }
            }
        }
        float *dX,*dY,*dSc;
        CK(cudaMalloc(&dX,(size_t)K*4)); CK(cudaMalloc(&dY,(size_t)R*4)); CK(cudaMalloc(&dSc,(size_t)R*(K/64)*4));
        CK(cudaMemcpy(dX,Xh.data(),(size_t)K*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dSc,scg.data(),(size_t)R*(K/64)*4,cudaMemcpyHostToDevice));
        std::vector<int8_t*> bufs(BUFS);
        for(int b=0;b<BUFS;b++){
            CK(cudaMalloc(&bufs[b],(size_t)R*K));
            CK(cudaMemcpy(bufs[b],Wq.data(),(size_t)R*K,cudaMemcpyHostToDevice));
        }
        auto launch=[&](int which, const int8_t* W){
            if(which==0) gemv_warp_plain<<<(R+3)/4,128>>>(W,dSc,dX,dY,K,R);
            else if(which==1) gemv_warp_norm1<<<(R+3)/4,128>>>(W,dSc,dX,dY,K,R,EPS);
            else if(which==2) gemv_warp_norm4<<<(R+3)/4,128>>>(W,dSc,dX,dY,K,R,EPS);
            else if(which==3) gemv_warp2rows<<<(R+7)/8,128>>>(W,dSc,dX,dY,K,R);
            else if(which==4) gemv_warp2rows_norm<<<(R+7)/8,128>>>(W,dSc,dX,dY,K,R,EPS);
            else if(which==5) gemv_warp_plain_ldg<<<(R+3)/4,128>>>(W,dSc,dX,dY,K,R);
            else if(which==6) gemv_warp_norm1_ldg<<<(R+3)/4,128>>>(W,dSc,dX,dY,K,R,EPS);
            else if(which==7) gemv_warp_plain<<<(R+7)/8,256>>>(W,dSc,dX,dY,K,R);
            else if(which==8) gemv_warp_plain_pl<<<(R+3)/4,128>>>(W,dSc,dX,dY,K,R);
            else if(which==9) gemv_warp_norm1_pl<<<(R+3)/4,128>>>(W,dSc,dX,dY,K,R,EPS);
            else if(which==10) gemv_warp_preload4<<<(R+3)/4,128>>>(W,dSc,dX,dY,K,R);
            else if(which==11) gemv_warp_persist_plain<<<128,128>>>(W,dSc,dX,dY,K,R);
            else gemv_warp_persist_norm1<<<128,128>>>(W,dSc,dX,dY,K,R,EPS);
        };
        // accuracy vs folded FP32 reference (norm variants only)
        {
            double ssq=0; for(int i=0;i<K;i++) ssq+=(double)Xh[i]*Xh[i];
            const double scale=1.0/std::sqrt(ssq/K+EPS);
            for(int w=1;w<13;w++){
                launch(w,bufs[0]); CK(cudaDeviceSynchronize());
                std::vector<float> out(R); CK(cudaMemcpy(out.data(),dY,(size_t)R*4,cudaMemcpyDeviceToHost));
                double mx=0,sse=0,sref=0;
                for(int r=0;r<R;r++){
                    double a=0; for(int k=0;k<K;k++) a+=(double)Wh[(size_t)r*K+k]*NW[k]*Xh[k];
                    const double ref=(w==3||w==5||w==7||w==8||w==10||w==11)? a : a*scale;
                    double d=out[r]-ref; mx=std::max(mx,std::abs(d)); sse+=d*d; sref+=ref*ref;
                }
                printf("  acc rows=%d K=%d %-6s maxdiff %.4g relRMS %.3g\n", R,K,names[w],mx,std::sqrt(sse/sref));
            }
        }
        std::vector<double> tv[13];
        const int REPS=27;
        for(int r=0;r<REPS;r++){
            int b=r%BUFS;
            int ord=r%13;
            for(int step=0;step<13;step++){
                int which=(ord+step)%13;
                double t=now();
                launch(which,bufs[b]);
                CK(cudaDeviceSynchronize());
                tv[which].push_back(now()-t);
            }
        }
        double b8=(double)R*K;
        printf("rows=%d K=%d: plain %.3f ms (%.0f GB/s) | norm1 %.3f (x%.3f vs plain) | persist %.3f (x%.3f vs plain) | persistNorm %.3f (x%.3f vs norm1)\n",
               R,K, med(tv[0])*1e3, b8/med(tv[0])/1e9, med(tv[1])*1e3, med(tv[1])/med(tv[0]), med(tv[11])*1e3, med(tv[11])/med(tv[0]), med(tv[12])*1e3, med(tv[12])/med(tv[1]));
        for(auto p:bufs) CK(cudaFree(p));
        CK(cudaFree(dX)); CK(cudaFree(dY)); CK(cudaFree(dSc));
    }
    return 0;
}
