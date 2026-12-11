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

// current integrated norm-folded warp kernel (copy)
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

// merged: warp per row over concatenated segments [0,rA)=A, [rA,rA+rB)=B, rest=C (C optional if rC==0)
__global__ void gemv_merged_norm(const int8_t* WA, const float* sA,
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
        float p[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float w = (float)(((int32_t)(words[i >> 2] << (24 - ((i & 3) * 8)))) >> 24);
            p[i & 3] = fmaf(w, xs[i], p[i & 3]);
            ssq = fmaf(xs[i], xs[i], ssq);
        }
        float part = (p[0] + p[1]) + (p[2] + p[3]);
        acc = fmaf(part, srowp[v >> 3], acc);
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

struct Mat {
    int8_t* w=nullptr;
    float* sc=nullptr;
    int rows=0;
    void alloc(int R, int K, const std::vector<float>& Wh, const std::vector<float>& NW){
        rows=R;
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
        CK(cudaMalloc(&w,(size_t)R*K)); CK(cudaMalloc(&sc,(size_t)R*(K/64)*4));
        CK(cudaMemcpy(w,Wq.data(),(size_t)R*K,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(sc,scg.data(),(size_t)R*(K/64)*4,cudaMemcpyHostToDevice));
    }
    void free(){ CK(cudaFree(w)); CK(cudaFree(sc)); }
};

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
    const int K=1024;
    std::vector<float> NW(K), Xh(K);
    for(int i=0;i<K;i++){ Xh[i]=frandn(); NW[i]=std::max(0.1f,1.0f+0.3f*frandn()); }
    float* dX;
    CK(cudaMalloc(&dX,(size_t)K*4));
    CK(cudaMemcpy(dX,Xh.data(),(size_t)K*4,cudaMemcpyHostToDevice));

    auto genW=[&](int R){
        std::vector<float> Wh((size_t)R*K);
        for(auto& v:Wh) v=frandn()*0.03f;
        return Wh;
    };

    // Scenario A: QKV merged (1024 + 512 + 512 rows)
    {
        Mat Q,Km,V;
        Q.alloc(1024,K,genW(1024),NW);
        Km.alloc(512,K,genW(512),NW);
        V.alloc(512,K,genW(512),NW);
        float *dY1,*dY2;
        CK(cudaMalloc(&dY1,(size_t)2048*4)); CK(cudaMalloc(&dY2,(size_t)2048*4));
        auto run_sep=[&](float* y){
            gemv_warp_norm1<<<(1024+3)/4,128>>>(Q.w,Q.sc,dX,y,K,1024,EPS);
            gemv_warp_norm1<<<(512+3)/4,128>>>(Km.w,Km.sc,dX,y+1024,K,512,EPS);
            gemv_warp_norm1<<<(512+3)/4,128>>>(V.w,V.sc,dX,y+1536,K,512,EPS);
        };
        auto run_merged=[&](float* y){
            gemv_merged_norm<<<(2048+3)/4,128>>>(Q.w,Q.sc,Km.w,Km.sc,V.w,V.sc,dX,y,K,1024,512,512,EPS);
        };
        run_sep(dY1); CK(cudaDeviceSynchronize());
        run_merged(dY2); CK(cudaDeviceSynchronize());
        {
            std::vector<float> a(2048),b(2048);
            CK(cudaMemcpy(a.data(),dY1,2048*4,cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(),dY2,2048*4,cudaMemcpyDeviceToHost));
            double mx=0; for(int i=0;i<2048;i++) mx=std::max(mx,(double)fabsf(a[i]-b[i]));
            printf("  acc QKV merged vs sep: maxdiff %.3g\n", mx);
        }
        std::vector<double> ts,tm;
        for(int r=0;r<41;r++){
            int ord=r%2;
            for(int step=0;step<2;step++){
                int which=(ord+step)%2;
                double t=now();
                if(which==0){ run_sep(dY1); CK(cudaDeviceSynchronize()); ts.push_back(now()-t); }
                else { run_merged(dY2); CK(cudaDeviceSynchronize()); tm.push_back(now()-t); }
            }
        }
        printf("QKV: sep3 %.1f us | merged %.1f us (x%.3f)\n", med(ts)*1e6, med(tm)*1e6, med(tm)/med(ts));
        CK(cudaFree(dY1)); CK(cudaFree(dY2));
        Q.free(); Km.free(); V.free();
    }
    // Scenario B: gate+up merged (3072 + 3072 rows)
    {
        Mat G,U;
        G.alloc(3072,K,genW(3072),NW);
        U.alloc(3072,K,genW(3072),NW);
        float *dY1,*dY2;
        CK(cudaMalloc(&dY1,(size_t)6144*4)); CK(cudaMalloc(&dY2,(size_t)6144*4));
        auto run_sep=[&](float* y){
            gemv_warp_norm1<<<(3072+3)/4,128>>>(G.w,G.sc,dX,y,K,3072,EPS);
            gemv_warp_norm1<<<(3072+3)/4,128>>>(U.w,U.sc,dX,y+3072,K,3072,EPS);
        };
        auto run_merged=[&](float* y){
            gemv_merged_norm<<<(6144+3)/4,128>>>(G.w,G.sc,U.w,U.sc,nullptr,nullptr,dX,y,K,3072,3072,0,EPS);
        };
        run_sep(dY1); CK(cudaDeviceSynchronize());
        run_merged(dY2); CK(cudaDeviceSynchronize());
        {
            std::vector<float> a(6144),b(6144);
            CK(cudaMemcpy(a.data(),dY1,6144*4,cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(),dY2,6144*4,cudaMemcpyDeviceToHost));
            double mx=0; for(int i=0;i<6144;i++) mx=std::max(mx,(double)fabsf(a[i]-b[i]));
            printf("  acc gateup merged vs sep: maxdiff %.3g\n", mx);
        }
        std::vector<double> ts,tm;
        for(int r=0;r<41;r++){
            int ord=r%2;
            for(int step=0;step<2;step++){
                int which=(ord+step)%2;
                double t=now();
                if(which==0){ run_sep(dY1); CK(cudaDeviceSynchronize()); ts.push_back(now()-t); }
                else { run_merged(dY2); CK(cudaDeviceSynchronize()); tm.push_back(now()-t); }
            }
        }
        printf("gate+up: sep2 %.1f us | merged %.1f us (x%.3f)\n", med(ts)*1e6, med(tm)*1e6, med(tm)/med(ts));
        CK(cudaFree(dY1)); CK(cudaFree(dY2));
        G.free(); U.free();
    }
    CK(cudaFree(dX));
    return 0;
}
