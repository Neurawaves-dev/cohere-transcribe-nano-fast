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

// kept i8 warp kernel (plain, from gemv_norm bench)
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

// int4 group-64 warp kernel: packed 2 int4/byte, uint4 loads (32 elems/lane-chunk)
__global__ void gemv_warp_int4(const uint8_t* W, const float* scales, const float* x, float* y,
                            int K, int rows) {
    const int row = (blockIdx.x * (blockDim.x / 32)) + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const uint4* wrow = reinterpret_cast<const uint4*>(W + std::size_t(row) * (K / 2));
    const float* srow = scales + std::size_t(row) * (K / 64);
    const int vecs = K / 32;
    float acc = 0.f;
    for (int v = lane; v < vecs; v += 32) {
        uint4 raw = __ldcs(wrow + v);
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        const float4* x4 = reinterpret_cast<const float4*>(x + v * 32);
        float4 xa[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) xa[u] = x4[u];
        float p[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float w = (float)(((int32_t)(words[i >> 3] << (28 - ((i & 7) * 4)))) >> 28);
            const float xv = reinterpret_cast<const float*>(xa)[i];
            p[i & 3] = fmaf(w, xv, p[i & 3]);
        }
        acc = fmaf((p[0] + p[1]) + (p[2] + p[3]), srow[v >> 1], acc);
    }
    float sum = acc;
    for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) y[row] = sum;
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
    const int R=16384, K=1024, TOK=64;
    std::vector<float> Wh((size_t)R*K), Xh((size_t)TOK*K);
    for(auto& v:Wh) v=frandn()*0.03f;
    for(auto& v:Xh) v=frandn();
    // quantize i8 and i4 per-group64
    std::vector<int8_t> W8((size_t)R*K);
    std::vector<uint8_t> W4((size_t)R*K/2);
    std::vector<float> sc8((size_t)R*(K/64)), sc4((size_t)R*(K/64));
    for(int r=0;r<R;r++){
        for(int g=0;g<K/64;g++){
            float mg=0;
            for(int k=g*64;k<g*64+64;k++) mg=std::max(mg,std::fabs(Wh[(size_t)r*K+k]));
            float s8=mg/127.0f, s4=mg/7.0f;
            sc8[(size_t)r*(K/64)+g]=s8; sc4[(size_t)r*(K/64)+g]=s4;
            for(int k=g*64;k<g*64+64;k++){
                float q8=std::round(Wh[(size_t)r*K+k]/s8);
                W8[(size_t)r*K+k]=(int8_t)std::max(-127.f,std::min(127.f,q8));
                float q4=std::round(Wh[(size_t)r*K+k]/s4);
                q4=std::max(-7.f,std::min(7.f,q4));
            }
            for(int k=g*64;k<g*64+64;k+=2){
                float q0=std::round(Wh[(size_t)r*K+k]/s4); q0=std::max(-7.f,std::min(7.f,q0));
                float q1=std::round(Wh[(size_t)r*K+k+1]/s4); q1=std::max(-7.f,std::min(7.f,q1));
                W4[((size_t)r*K+k)/2] = (uint8_t)(((int)(q0)&0xF) | (((int)(q1)&0xF)<<4));
            }
        }
    }
    float *dX,*dY,*dS8,*dS4;
    int8_t* dW8; uint8_t* dW4;
    CK(cudaMalloc(&dW8,(size_t)R*K)); CK(cudaMalloc(&dW4,(size_t)R*K/2));
    CK(cudaMalloc(&dX,(size_t)TOK*K*4)); CK(cudaMalloc(&dY,(size_t)R*4));
    CK(cudaMalloc(&dS8,(size_t)R*(K/64)*4)); CK(cudaMalloc(&dS4,(size_t)R*(K/64)*4));
    CK(cudaMemcpy(dW8,W8.data(),(size_t)R*K,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dW4,W4.data(),(size_t)R*K/2,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dX,Xh.data(),(size_t)TOK*K*4,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dS8,sc8.data(),(size_t)R*(K/64)*4,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dS4,sc4.data(),(size_t)R*(K/64)*4,cudaMemcpyHostToDevice));

    // accuracy + argmax flips over TOK tokens vs FP32 CPU reference
    {
        auto run_batch=[&](int which, std::vector<float>& out){
            out.assign((size_t)TOK*R,0);
            for(int t=0;t<TOK;t++){
                const float* xp = dX + (size_t)t*K;
                if(which==0) gemv_warp_plain<<<(R+3)/4,128>>>(dW8,dS8,xp,dY,K,R);
                else gemv_warp_int4<<<(R+3)/4,128>>>(dW4,dS4,xp,dY,K,R);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(out.data()+(size_t)t*R, dY, (size_t)R*4, cudaMemcpyDeviceToHost));
            }
        };
        std::vector<float> ref((size_t)TOK*R);
        for(int t=0;t<TOK;t++){
            for(int r=0;r<R;r++){
                double a=0; const float* wrow=&Wh[(size_t)r*K]; const float* xr=&Xh[(size_t)t*K];
                for(int k=0;k<K;k++) a+=(double)wrow[k]*xr[k];
                ref[(size_t)t*R+r]=(float)a;
            }
        }
        for(int which=0;which<2;which++){
            std::vector<float> got; run_batch(which,got);
            double sse=0,sref=0; int flips=0; double minmargin=1e30;
            for(int t=0;t<TOK;t++){
                int amr=0, amg=0;
                for(int r=1;r<R;r++){
                    if(ref[(size_t)t*R+r]>ref[(size_t)t*R+amr]) amr=r;
                    if(got[(size_t)t*R+r]>got[(size_t)t*R+amg]) amg=r;
                }
                if(amr!=amg) flips++;
                // margin of ref top1-top2
                float b1=-1e30f,b2=-1e30f;
                for(int r=0;r<R;r++){ float v=ref[(size_t)t*R+r]; if(v>b1){b2=b1;b1=v;} else if(v>b2) b2=v; }
                minmargin=std::min(minmargin,(double)(b1-b2));
                for(int r=0;r<R;r++){ double d=got[(size_t)t*R+r]-ref[(size_t)t*R+r]; sse+=d*d; sref+=(double)ref[(size_t)t*R+r]*ref[(size_t)t*R+r]; }
            }
            printf("  acc %s: relRMS %.4g argmax flips %d/%d min-ref-margin %.3g\n",
                   which==0?"i8":"i4", std::sqrt(sse/sref), flips, TOK, minmargin);
        }
    }
    // timing single-token rotations
    std::vector<double> ti8,ti4;
    const int REPS=41;
    for(int r=0;r<REPS;r++){
        int ord=r%2;
        for(int step=0;step<2;step++){
            int which=(ord+step)%2;
            double t=now();
            if(which==0){ gemv_warp_plain<<<(R+3)/4,128>>>(dW8,dS8,dX,dY,K,R); CK(cudaDeviceSynchronize()); ti8.push_back(now()-t); }
            else { gemv_warp_int4<<<(R+3)/4,128>>>(dW4,dS4,dX,dY,K,R); CK(cudaDeviceSynchronize()); ti4.push_back(now()-t); }
        }
    }
    printf("lm_head (16384x1024): i8warp %.3f ms (%.0f GB/s) | i4warp %.3f ms (x%.3f, %.0f GB/s eff)\n",
           med(ti8)*1e3, (double)R*K/med(ti8)/1e9, med(ti4)*1e3, med(ti4)/med(ti8), (double)R*K/2/med(ti4)/1e9);
    return 0;
}
