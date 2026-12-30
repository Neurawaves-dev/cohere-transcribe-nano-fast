#pragma once

// Experimental fixed-head-96 AV/online-attention kernel, SM75 CUDA cores.
// Every score/key is included, FP32 arithmetic. Matrices retain the native
// interleaved-head [T,768] layout and score [8,T,T] layout.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#include <cstddef>

namespace nano_attn96 {
constexpr int Heads = 8, Dim = 96, Width = Heads * Dim, QueryRows = 32, KeyRows = 32, Threads = 192;

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int delta = 16; delta; delta >>= 1)
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, delta));
    return x;
}
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int delta = 16; delta; delta >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, delta);
    return x;
}

// Keep groups of four columns aligned for LDS.128; per-key XOR maps
// simultaneous stores of the 32 keys of one probability row onto distinct
// banks. Load four contiguous physical values then undo the low-bit xor.
__device__ __forceinline__ float4 unxor4(float4 a, int lo) {
    if (lo == 1) return make_float4(a.y, a.x, a.w, a.z);
    if (lo == 2) return make_float4(a.z, a.w, a.x, a.y);
    if (lo == 3) return make_float4(a.w, a.z, a.y, a.x);
    return a;
}
__device__ __forceinline__ void outer4(float (&c)[4][4], float4 a, float4 b) {
    const float a0[4] = {a.x, a.y, a.z, a.w}, b0[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            c[i][j] = fmaf(a0[i], b0[j], c[i][j]);
    }
}

// Six warps cover two 16-row query bands x three 32-channel bands.
// Each lane owns four query rows x four output channels. Online mode
// transforms raw scores tile by tile; plain mode consumes probabilities
// from the production softmax, isolating the exact-width AV microtile.
template <bool Online>
__global__ __launch_bounds__(Threads, 3) void av96(const float* __restrict__ scores,
                                                   const float* __restrict__ values, float* __restrict__ out,
                                                   int T) {
    __shared__ __align__(16) float p[KeyRows][QueryRows];
    __shared__ __align__(16) float v[KeyRows][Dim];
    __shared__ float row_m[QueryRows], row_l[QueryRows], row_alpha[QueryRows];

    const int tid = threadIdx.x, warp = tid / 32, lane = tid & 31;
    const int tiles = (T + QueryRows - 1) / QueryRows;
    const int h = blockIdx.x / tiles, q0 = (blockIdx.x % tiles) * QueryRows;
    // Exit whole upper-half warps before any barrier on a <=16-query tail.
    // All surviving warps still load every operand cooperatively.
    const bool half = (T - q0) <= 16;
    if (half && warp >= 3) return;
    const int active_threads = half ? 96 : Threads, active_warps = active_threads / 32;
    const int qr = half ? 16 : QueryRows;
    const int rb = (warp / 3) * 16 + (lane >> 3) * 4;
    const int cb = (warp % 3) * 32 + (lane & 7) * 4;

    if constexpr (Online) {
        if (tid < qr) {
            row_m[tid] = -CUDART_INF_F;
            row_l[tid] = 0.f;
        }
        __syncthreads();
    }
    float acc[4][4] = {};
    const float* sh = scores + std::size_t(h) * T * T;
    for (int kb = 0; kb < T; kb += KeyRows) {
        // Coalesced aligned vector reads of V, exact 96-wide head tile.
        for (int x = tid; x < KeyRows * (Dim / 4); x += active_threads) {
            const int k = x / (Dim / 4), d4 = x % (Dim / 4);
            float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
            if (kb + k < T)
                z = *reinterpret_cast<const float4*>(values + std::size_t(kb + k) * Width + h * Dim + d4 * 4);
            *reinterpret_cast<float4*>(&v[k][d4 * 4]) = z;
        }
        // One warp per query row, not one warp per value dot. Exactly one
        // exp per score, one alpha exp/query/tile, independent row sums.
        for (int r = warp; r < qr; r += active_warps) {
            const bool qvalid = q0 + r < T, kvalid = kb + lane < T;
            float e = 0.f;
            if constexpr (Online) {
                if (qvalid) {
                    const float s = kvalid ? sh[std::size_t(q0 + r) * T + kb + lane] : -CUDART_INF_F;
                    const float tm = warp_max(s), old = row_m[r], prev = row_l[r];
                    const float nm = fmaxf(old, tm);
                    float alpha = 0.f;
                    if (!lane && prev > 0.f) alpha = expf(old - nm);
                    alpha = __shfl_sync(0xffffffffu, alpha, 0);
                    e = kvalid ? expf(s - nm) : 0.f;
                    const float total = warp_sum(e);
                    if (!lane) {
                        row_m[r] = nm;
                        row_l[r] = fmaf(prev, alpha, total);
                        row_alpha[r] = alpha;
                    }
                } else if (!lane) {
                    row_alpha[r] = 0.f;
                }
            } else {
                if (qvalid && kvalid) e = sh[std::size_t(q0 + r) * T + kb + lane];
            }
            p[lane][r ^ lane] = e;
        }
        __syncthreads();
        if constexpr (Online) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float a = row_alpha[rb + r];
#pragma unroll
                for (int d = 0; d < 4; ++d)
                    acc[r][d] *= a;
            }
        }
// Sixteen FMAs from two vector fragments. P is laid out by
// reduction key, not repeatedly gathered from strided rows.
#pragma unroll
        for (int k = 0; k < KeyRows; ++k) {
            const float4 ar = unxor4(*reinterpret_cast<const float4*>(&p[k][rb ^ (k & ~3)]), k & 3);
            const float4 br = *reinterpret_cast<const float4*>(&v[k][cb]);
            outer4(acc, ar, br);
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (q0 + rb + r < T) {
            const float scale = Online ? 1.f / row_l[rb + r] : 1.f;
            const float4 z =
                make_float4(acc[r][0] * scale, acc[r][1] * scale, acc[r][2] * scale, acc[r][3] * scale);
            *reinterpret_cast<float4*>(out + std::size_t(q0 + rb + r) * Width + h * Dim + cb) = z;
        }
    }
}

inline void launch_av96(const float* s, const float* v, float* o, int T, bool online,
                        cudaStream_t stream = nullptr) {
    const int blocks = Heads * ((T + QueryRows - 1) / QueryRows);
    if (online)
        av96<true><<<blocks, Threads, 0, stream>>>(s, v, o, T);
    else
        av96<false><<<blocks, Threads, 0, stream>>>(s, v, o, T);
}
} // namespace nano_attn96
