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

// V1: kept i8g64 (uint2, 128 threads/row, shift unpack) verbatim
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

// V2: PRMT byte extract (uint2, 128 threads/row)
__global__ void gemv_i8_prmt(const int8_t* W, const float* scales, const float* x, float* y,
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
            uint32_t ext = __byte_perm(words[i >> 2], 0u, (i & 3) | 0x444u);
            float w = (float)(((int32_t)(ext << 24)) >> 24);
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

// V3: uint4 loads, 64 threads/row
__global__ void gemv_i8_u4(const int8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows) {
    __shared__ float warp_sums[2];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const uint4* wrow = reinterpret_cast<const uint4*>(W + std::size_t(row) * K);
    const float* srow = scales + std::size_t(row) * (K / 64);
    const int vecs = K / 16;
    float acc = 0.f;
    for (int v = tid; v < vecs; v += 64) {
        uint4 raw = __ldcs(wrow + v);
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        const float4* x4 = reinterpret_cast<const float4*>(x + v * 16);
        float4 xa = x4[0], xb = x4[1], xc = x4[2], xd = x4[3];
        const float xs[16] = {xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w,xc.x,xc.y,xc.z,xc.w,xd.x,xd.y,xd.z,xd.w};
        float p[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float w = (float)(((int32_t)(words[i >> 2] << (24 - ((i & 3) * 8)))) >> 24);
            p[i & 3] = fmaf(w, xs[i], p[i & 3]);
        }
        float part = (p[0] + p[1]) + (p[2] + p[3]);
        acc = fmaf(part, srow[v >> 2], acc);
    }
    float sum = acc;
    for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (tid == 0) y[row] = warp_sums[0] + warp_sums[1];
}

// V4: warp per row, uint2 loads, multiple iterations per lane
__global__ void gemv_i8_warp(const int8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows) {
    const int warp_id = (blockIdx.x * (blockDim.x / 32)) + threadIdx.x / 32;
    const int row = warp_id;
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

// V5: uint32 loads, 256 threads/row
__global__ void gemv_i8_u32(const int8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows) {
    __shared__ float warp_sums[8];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const uint32_t* wrow = reinterpret_cast<const uint32_t*>(W + std::size_t(row) * K);
    const float* srow = scales + std::size_t(row) * (K / 64);
    const int vecs = K / 4;
    float acc = 0.f;
    for (int v = tid; v < vecs; v += 256) {
        uint32_t wq = __ldcs(wrow + v);
        float4 xa = reinterpret_cast<const float4*>(x + v * 4)[0];
        const float xs[4] = {xa.x, xa.y, xa.z, xa.w};
        float p[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float w = (float)(((int32_t)(wq << (24 - ((i & 3) * 8)))) >> 24);
            p[i] = fmaf(w, xs[i], p[i]);
        }
        float part = (p[0] + p[1]) + (p[2] + p[3]);
        acc = fmaf(part, srow[v >> 4], acc);
    }
    float sum = acc;
    for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float t = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) t += warp_sums[i];
        y[row] = t;
    }
}


// V6: warp per row, uint4 loads
__global__ void gemv_i8_warp_u4(const int8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows) {
    const int row = (blockIdx.x * (blockDim.x / 32)) + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const uint4* wrow = reinterpret_cast<const uint4*>(W + std::size_t(row) * K);
    const float* srow = scales + std::size_t(row) * (K / 64);
    const int vecs = K / 16;
    float acc = 0.f;
    for (int v = lane; v < vecs; v += 32) {
        uint4 raw = __ldcs(wrow + v);
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        const float4* x4 = reinterpret_cast<const float4*>(x + v * 16);
        float4 xa = x4[0], xb = x4[1], xc = x4[2], xd = x4[3];
        const float xs[16] = {xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w,xc.x,xc.y,xc.z,xc.w,xd.x,xd.y,xd.z,xd.w};
        float p[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float w = (float)(((int32_t)(words[i >> 2] << (24 - ((i & 3) * 8)))) >> 24);
            p[i & 3] = fmaf(w, xs[i], p[i & 3]);
        }
        float part = (p[0] + p[1]) + (p[2] + p[3]);
        acc = fmaf(part, srow[v >> 2], acc);
    }
    float sum = acc;
    for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) y[row] = sum;
}

// V7: warp per row, uint2 loads, 2-chunk unroll per iteration
__global__ void gemv_i8_warp_x2(const int8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows) {
    const int row = (blockIdx.x * (blockDim.x / 32)) + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const uint2* wrow = reinterpret_cast<const uint2*>(W + std::size_t(row) * K);
    const float* srow = scales + std::size_t(row) * (K / 64);
    const int vecs = K / 8;
    float acc = 0.f;
    for (int v = lane; v < vecs; v += 64) {
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int vv = v + u * 32;
            if (vv >= vecs) break;
            uint2 raw = __ldcs(wrow + vv);
            const uint32_t words[2] = {raw.x, raw.y};
            const float4* x4 = reinterpret_cast<const float4*>(x + vv * 8);
            float4 xa = x4[0], xb = x4[1];
            const float xs[8] = {xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w};
            float p[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float w = (float)(((int32_t)(words[i >> 2] << (24 - ((i & 3) * 8)))) >> 24);
                p[i & 3] = fmaf(w, xs[i], p[i & 3]);
            }
            float part = (p[0] + p[1]) + (p[2] + p[3]);
            acc = fmaf(part, srow[vv >> 3], acc);
        }
    }
    float sum = acc;
    for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) y[row] = sum;
}


// V8: 2 warps per row, block64 per row, uint2 loads, smem combine of 2 warps
__global__ void gemv_i8_2warp(const int8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows) {
    __shared__ float warp_sums[2];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const uint2* wrow = reinterpret_cast<const uint2*>(W + std::size_t(row) * K);
    const float* srow = scales + std::size_t(row) * (K / 64);
    const int vecs = K / 8;
    float acc = 0.f;
    for (int v = tid; v < vecs; v += 64) {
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
    if (tid == 0) y[row] = warp_sums[0] + warp_sums[1];
}

// V9: block128 handles 2 rows (64 threads/row), uint2 loads
__global__ void gemv_i8_2warp2r(const int8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows) {
    __shared__ float warp_sums[2][2];
    const int sub = threadIdx.x / 64;
    const int row = blockIdx.x * 2 + sub;
    const int tid = threadIdx.x % 64;
    const int lane = tid % 32;
    const int warp = tid / 32;
    if (row < rows) {
        const uint2* wrow = reinterpret_cast<const uint2*>(W + std::size_t(row) * K);
        const float* srow = scales + std::size_t(row) * (K / 64);
        const int vecs = K / 8;
        float acc = 0.f;
        for (int v = tid; v < vecs; v += 64) {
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
        if (lane == 0) warp_sums[sub][warp] = sum;
    }
    __syncthreads();
    if (threadIdx.x == 0) y[row - sub] = warp_sums[0][0] + warp_sums[0][1];
    if (threadIdx.x == 64 && row >= rows) return;
    if (threadIdx.x == 64) y[row] = warp_sums[1][0] + warp_sums[1][1];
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
    struct Shape{int rows,K;};
    const int BUFS=8;
    const char* names[9]={"kept_u2","prmt","u4_64","warp","u32_256","warp_u4","warp_x2","warp2","warp2r2"};
    for(auto s : {Shape{16384,1024}, Shape{1024,3072}, Shape{3072,1024}}){
        int R=s.rows,K=s.K;
        std::vector<float> Wh((size_t)R*K), Xh(K);
        for(size_t i=0;i<Wh.size();i++) Wh[i]=frandn()*0.03f;
        for(int i=0;i<K;i++) Xh[i]=frandn();
        std::vector<int8_t> W8g((size_t)R*K);
        std::vector<float> scg((size_t)R*(K/64));
        for(int r=0;r<R;r++){
            for(int g=0;g<K/64;g++){
                float mg=0; for(int k=g*64;k<g*64+64;k++) mg=std::max(mg,std::fabs(Wh[(size_t)r*K+k]));
                float sg=mg/127.0f; scg[(size_t)r*(K/64)+g]=sg;
                for(int k=g*64;k<g*64+64;k++){ float q=std::round(Wh[(size_t)r*K+k]/sg); W8g[(size_t)r*K+k]=(int8_t)std::max(-127.f,std::min(127.f,q)); }
            }
        }
        float *dX,*dY,*dScg;
        CK(cudaMalloc(&dX,(size_t)K*4)); CK(cudaMalloc(&dY,(size_t)R*4));
        CK(cudaMalloc(&dScg,(size_t)R*(K/64)*4));
        CK(cudaMemcpy(dX,Xh.data(),(size_t)K*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dScg,scg.data(),(size_t)R*(K/64)*4,cudaMemcpyHostToDevice));
        std::vector<int8_t*> bufs(BUFS);
        for(int b=0;b<BUFS;b++){
            CK(cudaMalloc(&bufs[b],(size_t)R*K));
            CK(cudaMemcpy(bufs[b],W8g.data(),(size_t)R*K,cudaMemcpyHostToDevice));
        }
        auto launch=[&](int which, const int8_t* W){
            if(which==0) gemv_i8_g64_2<<<R,128>>>(W,dScg,dX,dY,K,R);
            else if(which==1) gemv_i8_prmt<<<R,128>>>(W,dScg,dX,dY,K,R);
            else if(which==2) gemv_i8_u4<<<R,64>>>(W,dScg,dX,dY,K,R);
            else if(which==3) gemv_i8_warp<<<(R+3)/4,128>>>(W,dScg,dX,dY,K,R);
            else if(which==4) gemv_i8_u32<<<R,256>>>(W,dScg,dX,dY,K,R);
            else if(which==5) gemv_i8_warp_u4<<<(R+3)/4,128>>>(W,dScg,dX,dY,K,R);
            else if(which==6) gemv_i8_warp_x2<<<(R+3)/4,128>>>(W,dScg,dX,dY,K,R);
            else if(which==7) gemv_i8_2warp<<<R,64>>>(W,dScg,dX,dY,K,R);
            else gemv_i8_2warp2r<<<(R+1)/2,128>>>(W,dScg,dX,dY,K,R);
        };
        // accuracy vs FP32 reference
        {
            std::vector<float> ref(R);
            for(int r=0;r<R;r++){ double a=0; for(int k=0;k<K;k++) a+=(double)Wh[(size_t)r*K+k]*Xh[k]; ref[r]=(float)a; }
            for(int w=0;w<9;w++){
                launch(w,bufs[0]); CK(cudaDeviceSynchronize());
                std::vector<float> out(R); CK(cudaMemcpy(out.data(),dY,(size_t)R*4,cudaMemcpyDeviceToHost));
                double mx=0,sse=0,sref=0;
                for(int r=0;r<R;r++){ double d=out[r]-ref[r]; mx=std::max(mx,std::abs(d)); sse+=d*d; sref+=(double)ref[r]*ref[r]; }
                printf("  acc rows=%d K=%d %-8s maxdiff %.4g relRMS %.3g\n", R,K,names[w],mx,std::sqrt(sse/sref));
            }
        }
        std::vector<double> tv[9];
        const int REPS=21;
        for(int r=0;r<REPS;r++){
            int b=r%BUFS;
            int ord=r%9;
            for(int step=0;step<9;step++){
                int which=(ord+step)%9;
                double t=now();
                launch(which,bufs[b]);
                CK(cudaDeviceSynchronize());
                tv[which].push_back(now()-t);
            }
        }
        double b8=(double)R*K;
        printf("rows=%d K=%d:", R,K);
        for(int w=0;w<9;w++){
            printf(" %s %.3f ms (%.0f GB/s, x%.3f)", names[w], med(tv[w])*1e3, b8/med(tv[w])/1e9, med(tv[w])/med(tv[0]));
            if(w<6) printf(" |");
        }
        printf("\n");
        for(auto p:bufs) CK(cudaFree(p));
        CK(cudaFree(dX)); CK(cudaFree(dY)); CK(cudaFree(dScg));
    }
    return 0;
}
