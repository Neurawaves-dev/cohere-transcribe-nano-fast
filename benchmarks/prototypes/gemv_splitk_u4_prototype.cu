#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){printf("cuda err line %d: %s\n",__LINE__,cudaGetErrorString(e));exit(1);}}while(0)

// current runtime kernel (verbatim structure)
__global__ void matrix_vector_cur(const __half2* weights, const float2* input, float* output,
                              int pairs, int outputs) {
    const int warp_size = 32, warps_per_block = 4;
    const int row = blockIdx.x * warps_per_block + threadIdx.x / warp_size;
    if (row >= outputs) return;
    const int lane = threadIdx.x % warp_size;
    const __half2* row_weights = weights + std::size_t(row) * pairs;
    float even = 0.0f; float odd = 0.0f;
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
    if (lane == 0) output[row] = sum;
}

// split-K: one 128-thread block per output row, block reduction via smem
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

// split-K with 256 threads/block
__global__ void matrix_vector_splitk256(const __half2* weights, const float2* input, float* output,
                                        int pairs, int outputs) {
    __shared__ float warp_sums[8];
    const int row = blockIdx.x;
    if (row >= outputs) return;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const __half2* row_weights = weights + std::size_t(row) * pairs;
    float even = 0.0f, odd = 0.0f;
    for (int column = tid; column < pairs; column += 256) {
        const float2 w = __half22float2(__ldcs(row_weights + column));
        const float2 x = input[column];
        even = fmaf(w.x, x.x, even);
        odd = fmaf(w.y, x.y, odd);
    }
    float sum = even + odd;
    for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float t = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) t += warp_sums[i];
        output[row] = t;
    }
}


// split-K with uint4 (8xFP16) loads per thread iteration
__global__ void matrix_vector_splitk_u4(const __half* weights, const float* input, float* output,
                                        int K, int outputs) {
    __shared__ float warp_sums[4];
    const int row = blockIdx.x;
    if (row >= outputs) return;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const uint4* wrow = reinterpret_cast<const uint4*>(weights + std::size_t(row) * K);
    const int vecs = K / 8;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int v = tid; v < vecs; v += 128) {
        uint4 raw = __ldcs(wrow + v);
        const __half* h = reinterpret_cast<const __half*>(&raw);
        const float* x = input + v * 8;
        acc0 = fmaf(__half2float(h[0]), x[0], fmaf(__half2float(h[1]), x[1], acc0));
        acc1 = fmaf(__half2float(h[2]), x[2], fmaf(__half2float(h[3]), x[3], acc1));
        acc2 = fmaf(__half2float(h[4]), x[4], fmaf(__half2float(h[5]), x[5], acc2));
        acc3 = fmaf(__half2float(h[6]), x[6], fmaf(__half2float(h[7]), x[7], acc3));
    }
    float sum = (acc0 + acc1) + (acc2 + acc3);
    for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (tid == 0) output[row] = (warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3]);
}

int main(){
    struct Shape{int rows,K;};
    const int BUFS=16;
    float *dX,*dY;
    for(auto s : {Shape{1024,1024}, Shape{3072,1024}, Shape{1024,3072}, Shape{16384,1024}, Shape{768,768}}){
        int R=s.rows,K=s.K;
        CK(cudaMalloc(&dX,(size_t)K*4)); CK(cudaMalloc(&dY,(size_t)R*4));
        CK(cudaMemset(dX,2,(size_t)K*4));
        std::vector<__half*> bufs(BUFS);
        for(int b=0;b<BUFS;b++){
            CK(cudaMalloc(&bufs[b],(size_t)R*K*2));
            CK(cudaMemset(bufs[b],1,(size_t)R*K*2));
        }
        auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
        std::vector<double> tc,tk,tk2,tu;
        const int REPS=27;
        for(int r=0;r<REPS;r++){
            int b=r%BUFS;
            __half* W=bufs[b];
            int ord=r%4;
            for(int step=0;step<4;step++){
                int which=(ord+step)%4;
                double t=now();
                if(which==0){
                    matrix_vector_cur<<<(R+3)/4,128>>>((const __half2*)W,(const float2*)dX,dY,K/2,R);
                    CK(cudaDeviceSynchronize()); tc.push_back(now()-t);
                } else if(which==1){
                    matrix_vector_splitk<<<R,128>>>((const __half2*)W,(const float2*)dX,dY,K/2,R);
                    CK(cudaDeviceSynchronize()); tk.push_back(now()-t);
                } else if(which==2){
                    matrix_vector_splitk256<<<R,256>>>((const __half2*)W,(const float2*)dX,dY,K/2,R);
                    CK(cudaDeviceSynchronize()); tk2.push_back(now()-t);
                } else {
                    matrix_vector_splitk_u4<<<R,128>>>(W,dX,dY,K,R);
                    CK(cudaDeviceSynchronize()); tu.push_back(now()-t);
                }
            }
        }
        size_t bytes=(size_t)R*K*2;
        printf("rows=%d K=%d (%.2f MB): cur %.3f ms (%.0f GB/s) | splitK128 %.3f (x%.3f) | splitK256 %.3f (x%.3f) | splitK-U4 %.3f (x%.3f)\n",
               R,K, bytes/1e6, med(tc)*1e3, bytes/med(tc)/1e9, med(tk)*1e3, med(tk)/med(tc), med(tk2)*1e3, med(tk2)/med(tc), med(tu)*1e3, med(tu)/med(tc));
        for(auto p:bufs) CK(cudaFree(p));
        CK(cudaFree(dX)); CK(cudaFree(dY));
    }
    return 0;
}
