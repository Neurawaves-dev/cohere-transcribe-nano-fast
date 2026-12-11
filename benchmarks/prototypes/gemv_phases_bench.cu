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

// kept plain warp kernel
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
        acc = fmaf((p[0] + p[1]) + (p[2] + p[3]), srow[v >> 3], acc);
    }
    float sum = acc;
    for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) y[row] = sum;
}

// ablation: weight loads only (cheap consume)
__global__ void gemv_wload(const int8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows) {
    const int row = (blockIdx.x * (blockDim.x / 32)) + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const uint2* wrow = reinterpret_cast<const uint2*>(W + std::size_t(row) * K);
    const int vecs = K / 8;
    float acc = 0.f;
    for (int v = lane; v < vecs; v += 32) {
        uint2 raw = __ldcs(wrow + v);
        acc += (float)(raw.x >> 24) + (float)(raw.y & 0xFF);
    }
    float sum = acc;
    for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) y[row] = sum;
    (void)scales; (void)x;
}

// ablation: weight loads + unpack (no activation loads)
__global__ void gemv_wunpack(const int8_t* W, const float* scales, const float* x, float* y,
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
        float p[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float w = (float)(((int32_t)(words[i >> 2] << (24 - ((i & 3) * 8)))) >> 24);
            p[i & 3] += w;
        }
        acc = fmaf((p[0] + p[1]) + (p[2] + p[3]), srow[v >> 3], acc);
    }
    float sum = acc;
    for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) y[row] = sum;
    (void)x;
}

// ablation: activation loads only (accumulate xs[0] per chunk)
__global__ void gemv_xload(const int8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows) {
    const int row = (blockIdx.x * (blockDim.x / 32)) + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const int vecs = K / 8;
    float acc = 0.f;
    for (int v = lane; v < vecs; v += 32) {
        const float4* x4 = reinterpret_cast<const float4*>(x + v * 8);
        float4 xa = x4[0], xb = x4[1];
        acc += xa.x + xa.y + xa.z + xa.w + xb.x + xb.y + xb.z + xb.w;
    }
    float sum = acc;
    for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) y[row] = sum;
    (void)W; (void)scales;
}

// full kernel with activations staged in shared memory per block (K<=3072 here)
__global__ void gemv_warp_sharedx(const int8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows) {
    extern __shared__ float xs_sh[];
    for (int i = threadIdx.x; i < K / 4; i += blockDim.x)
        reinterpret_cast<float4*>(xs_sh)[i] = reinterpret_cast<const float4*>(x)[i];
    __syncthreads();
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
        const float4* x4 = reinterpret_cast<const float4*>(xs_sh + v * 8);
        float4 xa = x4[0], xb = x4[1];
        const float xs[8] = {xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w};
        float p[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float w = (float)(((int32_t)(words[i >> 2] << (24 - ((i & 3) * 8)))) >> 24);
            p[i & 3] = fmaf(w, xs[i], p[i & 3]);
        }
        acc = fmaf((p[0] + p[1]) + (p[2] + p[3]), srow[v >> 3], acc);
    }
    float sum = acc;
    for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) y[row] = sum;
}

// norm-folded warp kernel (current integrated)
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
        acc = fmaf((p[0] + p[1]) + (p[2] + p[3]), srow[v >> 3], acc);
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

// norm-folded with shared-staged activations
__global__ void gemv_warp_norm1_sharedx(const int8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows, float eps) {
    extern __shared__ float xs_sh[];
    for (int i = threadIdx.x; i < K / 4; i += blockDim.x)
        reinterpret_cast<float4*>(xs_sh)[i] = reinterpret_cast<const float4*>(x)[i];
    __syncthreads();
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
        const float4* x4 = reinterpret_cast<const float4*>(xs_sh + v * 8);
        float4 xa = x4[0], xb = x4[1];
        const float xs[8] = {xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w};
        float p[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float w = (float)(((int32_t)(words[i >> 2] << (24 - ((i & 3) * 8)))) >> 24);
            p[i & 3] = fmaf(w, xs[i], p[i & 3]);
            ssq = fmaf(xs[i], xs[i], ssq);
        }
        acc = fmaf((p[0] + p[1]) + (p[2] + p[3]), srow[v >> 3], acc);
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
        float* wa=nullptr; CK(cudaMalloc(&wa,256ull<<20)); CK(cudaMemset(wa,3,256ull<<20));
        double t0=now();
        while(now()-t0<10.0){ CK(cudaMemsetAsync(wa,3,256ull<<20,nullptr)); CK(cudaDeviceSynchronize()); }
        CK(cudaFree(wa));
    }
    const float EPS=1e-5f;
    struct Shape{const char* name; int rows,K; bool norm;};
    const int BUFS=8;
    for(auto s : {Shape{"down",1024,3072,false}, Shape{"lm_head",16384,1024,false}, Shape{"qkv",3072,1024,true}}){
        const int R=s.rows, K=s.K;
        std::vector<float> Wh((size_t)R*K), Xh(K), NW(K);
        for(auto& v:Wh) v=frandn()*0.03f;
        for(int i=0;i<K;i++){ Xh[i]=frandn(); NW[i]=std::max(0.1f,1.0f+0.3f*frandn()); }
        // plain quantize for plain shapes; folded quantize for norm shape (bench norm1 uses folded weights)
        std::vector<int8_t> Wq((size_t)R*K);
        std::vector<float> scg((size_t)R*(K/64));
        for(int r=0;r<R;r++){
            for(int g=0;g<K/64;g++){
                float mg=0;
                for(int k=g*64;k<g*64+64;k++){
                    float fv = s.norm ? Wh[(size_t)r*K+k]*NW[k] : Wh[(size_t)r*K+k];
                    mg=std::max(mg,std::fabs(fv));
                }
                float sg=mg/127.0f; scg[(size_t)r*(K/64)+g]=sg;
                for(int k=g*64;k<g*64+64;k++){
                    float fv = s.norm ? Wh[(size_t)r*K+k]*NW[k] : Wh[(size_t)r*K+k];
                    float q=std::round(fv/sg);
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
        const std::size_t smem = (std::size_t)K * sizeof(float);
        auto launch=[&](int which, const int8_t* W){
            if(!s.norm){
                if(which==0) gemv_warp_plain<<<(R+3)/4,128>>>(W,dSc,dX,dY,K,R);
                else if(which==1) gemv_wload<<<(R+3)/4,128>>>(W,dSc,dX,dY,K,R);
                else if(which==2) gemv_wunpack<<<(R+3)/4,128>>>(W,dSc,dX,dY,K,R);
                else if(which==3) gemv_xload<<<(R+3)/4,128>>>(W,dSc,dX,dY,K,R);
                else gemv_warp_sharedx<<<(R+3)/4,128,smem>>>(W,dSc,dX,dY,K,R);
            } else {
                if(which==0) gemv_warp_norm1<<<(R+3)/4,128>>>(W,dSc,dX,dY,K,R,EPS);
                else gemv_warp_norm1_sharedx<<<(R+3)/4,128,smem>>>(W,dSc,dX,dY,K,R,EPS);
            }
        };
        const int NARM = s.norm ? 2 : 5;
        std::vector<double> tv[5];
        const int REPS=27;
        for(int r=0;r<REPS;r++){
            int b=r%BUFS;
            int ord=r%NARM;
            for(int step=0;step<NARM;step++){
                int which=(ord+step)%NARM;
                double t=now();
                launch(which,bufs[b]);
                CK(cudaDeviceSynchronize());
                tv[which].push_back(now()-t);
            }
        }
        const double b8=(double)R*K;
        if(!s.norm){
            printf("%s rows=%d K=%d: full %.3f ms (%.0f GB/s) | wload %.3f | wunpack %.3f | xload %.3f | sharedx %.3f (x%.3f vs full)\n",
                   s.name, R,K, med(tv[0])*1e3, b8/med(tv[0])/1e9, med(tv[1])*1e3, med(tv[2])*1e3, med(tv[3])*1e3, med(tv[4])*1e3, med(tv[4])/med(tv[0]));
        } else {
            printf("%s rows=%d K=%d (norm): norm1 %.3f ms | norm1_sharedx %.3f (x%.3f)\n",
                   s.name, R,K, med(tv[0])*1e3, med(tv[1])*1e3, med(tv[1])/med(tv[0]));
        }
        for(auto p:bufs) CK(cudaFree(p));
        CK(cudaFree(dX)); CK(cudaFree(dY)); CK(cudaFree(dSc));
    }
    return 0;
}
