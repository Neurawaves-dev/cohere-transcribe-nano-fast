#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){printf("cuda err line %d: %s\n",__LINE__,cudaGetErrorString(e));exit(1);}}while(0)

// kept FP16 split-K128 (verbatim from runtime)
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

// int8 weights, per-row scale, uint4 loads, 128 threads/row
__global__ void gemv_i8_row(const int8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows) {
    __shared__ float warp_sums[4];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const uint4* wrow = reinterpret_cast<const uint4*>(W + std::size_t(row) * K);
    const int vecs = K / 16;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int v = tid; v < vecs; v += 128) {
        uint4 raw = __ldcs(wrow + v);
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        const float4* x4 = reinterpret_cast<const float4*>(x + v * 16);
        float4 xa = x4[0], xb = x4[1], xc = x4[2], xd = x4[3];
        const float xs[16] = {xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w,xc.x,xc.y,xc.z,xc.w,xd.x,xd.y,xd.z,xd.w};
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float w = (float)(((int32_t)(words[i >> 2] << ((i & 3) * 8))) >> 24);
            acc[i & 3] = fmaf(w, xs[i], acc[i & 3]);
        }
    }
    float sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (tid == 0) y[row] = ((warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3])) * scales[row];
}

// int8 weights, per-group (64) scales
__global__ void gemv_i8_g64(const int8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows) {
    __shared__ float warp_sums[4];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const uint4* wrow = reinterpret_cast<const uint4*>(W + std::size_t(row) * K);
    const float* srow = scales + std::size_t(row) * (K / 64);
    const int vecs = K / 16;
    float acc = 0.f;
    for (int v = tid; v < vecs; v += 128) {
        uint4 raw = __ldcs(wrow + v);
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        const float4* x4 = reinterpret_cast<const float4*>(x + v * 16);
        float4 xa = x4[0], xb = x4[1], xc = x4[2], xd = x4[3];
        const float xs[16] = {xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w,xc.x,xc.y,xc.z,xc.w,xd.x,xd.y,xd.z,xd.w};
        float p[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float w = (float)(((int32_t)(words[i >> 2] << ((i & 3) * 8))) >> 24);
            p[i & 3] = fmaf(w, xs[i], p[i & 3]);
        }
        float part = (p[0] + p[1]) + (p[2] + p[3]);
        acc = fmaf(part, srow[v >> 2], acc);
    }
    float sum = acc;
    for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (tid == 0) y[row] = (warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3]);
}

// int8 uint2 (8 elems/thread-load), per-row scale
__global__ void gemv_i8_row2(const int8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows) {
    __shared__ float warp_sums[4];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const uint2* wrow = reinterpret_cast<const uint2*>(W + std::size_t(row) * K);
    const int vecs = K / 8;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int v = tid; v < vecs; v += 128) {
        uint2 raw = __ldcs(wrow + v);
        const uint32_t words[2] = {raw.x, raw.y};
        const float4* x4 = reinterpret_cast<const float4*>(x + v * 8);
        float4 xa = x4[0], xb = x4[1];
        const float xs[8] = {xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float w = (float)(((int32_t)(words[i >> 2] << (24 - ((i & 3) * 8)))) >> 24);
            acc[i & 3] = fmaf(w, xs[i], acc[i & 3]);
        }
    }
    float sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (tid == 0) y[row] = ((warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3])) * scales[row];
}

// int8 uint2, per-group (64) scales
__global__ void gemv_i8_g64_2(const int8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows) {
    __shared__ float warp_sums[4];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const uint2* wrow = reinterpret_cast<const uint2*>(W + std::size_t(row) * K);
    const float* srow = scales + std::size_t(row) * (K / 64);
    const int vecs = K / 8;
    float acc = 0.f;
    for (int v = tid; v < vecs; v += 128) {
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
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (tid == 0) y[row] = (warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3]);
}

// DRAM ceiling: copy + read-only sum over large buffers
__global__ void copy_kernel(const float4* in, float4* out, std::size_t n){
    std::size_t i = blockIdx.x*(std::size_t)blockDim.x+threadIdx.x;
    std::size_t stride = (std::size_t)gridDim.x*blockDim.x;
    for(; i<n; i+=stride) out[i]=in[i];
}
__global__ void sum_kernel(const float4* in, float* out, std::size_t n){
    std::size_t i = blockIdx.x*(std::size_t)blockDim.x+threadIdx.x;
    std::size_t stride = (std::size_t)gridDim.x*blockDim.x;
    float a[4]={0,0,0,0};
    for(; i<n; i+=stride){ float4 v=in[i]; a[0]+=v.x; a[1]+=v.y; a[2]+=v.z; a[3]+=v.w; }
    if(threadIdx.x==0) out[blockIdx.x]=a[0]+a[1]+a[2]+a[3];
}

static uint64_t rng_state=0x123456789abcdefull;
static float frandn(){
    // sum of 4 uniforms -> approx normal, std 1 scaled
    float s=0;
    for(int i=0;i<4;i++){ rng_state^=rng_state>>12; rng_state^=rng_state<<25; rng_state^=rng_state>>27; uint32_t v=(uint32_t)(rng_state*0x2545F4914F6CDD1Dull>>32); s += (v/4294967295.0f-0.5f); }
    return 2.0f*s; // var: each uniform var 1/12, sum var 1/3, *4 => std ~1.15
}

int main(){
    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    // ceilings
    {
        std::size_t bytes = 256ull<<20;
        float *a,*b,*o;
        CK(cudaMalloc(&a,bytes)); CK(cudaMalloc(&b,bytes)); CK(cudaMalloc(&o,4096));
        CK(cudaMemset(a,1,bytes));
        std::size_t n4 = bytes/16;
        std::vector<double> tc,ts;
        for(int r=0;r<11;r++){
            double t=now(); copy_kernel<<<4096,256>>>((const float4*)a,(float4*)b,n4); CK(cudaDeviceSynchronize()); tc.push_back(now()-t);
            t=now(); sum_kernel<<<4096,256>>>((const float4*)a,o,n4); CK(cudaDeviceSynchronize()); ts.push_back(now()-t);
        }
        printf("DRAM copy ceiling: %.1f GB/s traffic | read-only sum: %.1f GB/s\n",
               2.0*bytes/med(tc)/1e9, (double)bytes/med(ts)/1e9);
        CK(cudaFree(a)); CK(cudaFree(b)); CK(cudaFree(o));
    }
    struct Shape{int rows,K;};
    const int BUFS=8;
    for(auto s : {Shape{1024,1024}, Shape{3072,1024}, Shape{1024,3072}, Shape{16384,1024}}){
        int R=s.rows,K=s.K;
        std::vector<float> Wh((size_t)R*K), Xh(K);
        for(size_t i=0;i<Wh.size();i++) Wh[i]=frandn()*0.03f;
        for(int i=0;i<K;i++) Xh[i]=frandn();
        // host quantize
        std::vector<int8_t> W8r((size_t)R*K), W8g((size_t)R*K);
        std::vector<float> scr(R), scg((size_t)R*(K/64));
        for(int r=0;r<R;r++){
            float mx=0; for(int k=0;k<K;k++) mx=std::max(mx,std::fabs(Wh[(size_t)r*K+k]));
            float sc=mx/127.0f; scr[r]=sc;
            for(int k=0;k<K;k++){ float q=std::round(Wh[(size_t)r*K+k]/sc); W8r[(size_t)r*K+k]=(int8_t)std::max(-127.f,std::min(127.f,q)); }
            for(int g=0;g<K/64;g++){
                float mg=0; for(int k=g*64;k<g*64+64;k++) mg=std::max(mg,std::fabs(Wh[(size_t)r*K+k]));
                float sg=mg/127.0f; scg[(size_t)r*(K/64)+g]=sg;
                for(int k=g*64;k<g*64+64;k++){ float q=std::round(Wh[(size_t)r*K+k]/sg); W8g[(size_t)r*K+k]=(int8_t)std::max(-127.f,std::min(127.f,q)); }
            }
        }
        std::vector<__half*> bufs16(BUFS);
        std::vector<int8_t*> bufs8r(BUFS), bufs8g(BUFS);
        float *dX,*dY,*dScr,*dScg;
        CK(cudaMalloc(&dX,(size_t)K*4)); CK(cudaMalloc(&dY,(size_t)R*4));
        CK(cudaMalloc(&dScr,(size_t)R*4)); CK(cudaMalloc(&dScg,(size_t)R*(K/64)*4));
        CK(cudaMemcpy(dX,Xh.data(),(size_t)K*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dScr,scr.data(),(size_t)R*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dScg,scg.data(),(size_t)R*(K/64)*4,cudaMemcpyHostToDevice));
        std::vector<__half> Wh16((size_t)R*K);
        for(size_t i=0;i<Wh.size();i++) Wh16[i]=__float2half(Wh[i]);
        for(int b=0;b<BUFS;b++){
            CK(cudaMalloc(&bufs16[b],(size_t)R*K*2));
            CK(cudaMemcpy(bufs16[b],Wh16.data(),(size_t)R*K*2,cudaMemcpyHostToDevice));
            CK(cudaMalloc(&bufs8r[b],(size_t)R*K));
            CK(cudaMemcpy(bufs8r[b],W8r.data(),(size_t)R*K,cudaMemcpyHostToDevice));
            CK(cudaMalloc(&bufs8g[b],(size_t)R*K));
            CK(cudaMemcpy(bufs8g[b],W8g.data(),(size_t)R*K,cudaMemcpyHostToDevice));
        }
        // accuracy vs FP32 CPU reference
        {
            std::vector<float> ref(R);
            for(int r=0;r<R;r++){ double a=0; for(int k=0;k<K;k++) a+=(double)Wh[(size_t)r*K+k]*Xh[k]; ref[r]=(float)a; }
            auto run_out=[&](int which, std::vector<float>& out){
                if(which==0) matrix_vector_splitk<<<R,128>>>((const __half2*)bufs16[0],(const float2*)dX,dY,K/2,R);
                else if(which==1) gemv_i8_row2<<<R,128>>>(bufs8r[0],dScr,dX,dY,K,R);
                else gemv_i8_g64_2<<<R,128>>>(bufs8g[0],dScg,dX,dY,K,R);
                CK(cudaDeviceSynchronize());
                out.assign(R,0); CK(cudaMemcpy(out.data(),dY,(size_t)R*4,cudaMemcpyDeviceToHost));
            };
            const char* names[3]={"fp16","i8row","i8g64"};
            int ref_argmax=0; float best=-1e30f, second=-1e30f;
            for(int r=0;r<R;r++){ if(ref[r]>best){second=best;best=ref[r];ref_argmax=r;} else if(ref[r]>second) second=ref[r]; }
            for(int w=0;w<3;w++){
                std::vector<float> out; run_out(w,out);
                double mx=0,sse=0,sref=0; int am=0; float ab=-1e30f;
                for(int r=0;r<R;r++){ double d=out[r]-ref[r]; mx=std::max(mx,std::abs(d)); sse+=d*d; sref+=(double)ref[r]*ref[r]; if(out[r]>ab){ab=out[r];am=r;} }
                printf("  acc rows=%d K=%d %-6s maxdiff %.4g relRMS %.3g argmax %s (ref margin %.3g)\n",
                       R,K,names[w],mx,std::sqrt(sse/sref), am==ref_argmax?"same":"DIFF", best-second);
            }
        }
        std::vector<double> t16,t8r,t8g;
        const int REPS=27;
        for(int r=0;r<REPS;r++){
            int b=r%BUFS;
            int ord=r%3;
            for(int step=0;step<3;step++){
                int which=(ord+step)%3;
                double t=now();
                if(which==0){ matrix_vector_splitk<<<R,128>>>((const __half2*)bufs16[b],(const float2*)dX,dY,K/2,R); CK(cudaDeviceSynchronize()); t16.push_back(now()-t); }
                else if(which==1){ gemv_i8_row2<<<R,128>>>(bufs8r[b],dScr,dX,dY,K,R); CK(cudaDeviceSynchronize()); t8r.push_back(now()-t); }
                else { gemv_i8_g64_2<<<R,128>>>(bufs8g[b],dScg,dX,dY,K,R); CK(cudaDeviceSynchronize()); t8g.push_back(now()-t); }
            }
        }
        double b16=(double)R*K*2, b8=(double)R*K;
        printf("rows=%d K=%d: fp16 %.3f ms (%.0f GB/s) | i8row %.3f (%.0f GB/s eff, x%.3f) | i8g64 %.3f (%.0f eff, x%.3f)\n",
               R,K, med(t16)*1e3, b16/med(t16)/1e9,
               med(t8r)*1e3, b8/med(t8r)/1e9, med(t8r)/med(t16),
               med(t8g)*1e3, b8/med(t8g)/1e9, med(t8g)/med(t16));
        for(auto p:bufs16) CK(cudaFree(p));
        for(auto p:bufs8r) CK(cudaFree(p));
        for(auto p:bufs8g) CK(cudaFree(p));
        CK(cudaFree(dX)); CK(cudaFree(dY)); CK(cudaFree(dScr)); CK(cudaFree(dScg));
    }
    return 0;
}
