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

// kept i8g64 kernel (from gemv_i8.cu, verbatim)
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

// DP4A int8xint8, per-group(64) weight scales x per-group activation scales
__global__ void gemv_dp4a_g64(const int8_t* W, const float* wsc, const uint32_t* act8,
                              const float* asc, float* y, int K, int rows) {
    __shared__ float warp_sums[4];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const uint32_t* wrow = reinterpret_cast<const uint32_t*>(W + std::size_t(row) * K);
    const float* wsrow = wsc + std::size_t(row) * (K / 64);
    const int vecs = K / 4;
    float acc = 0.f;
    for (int v = tid; v < vecs; v += 128) {
        uint32_t wq = __ldcs(wrow + v);
        uint32_t aq = __ldcs(act8 + v);
        int32_t part = __dp4a((int)wq, (int)aq, 0);
        const int g = v >> 4;
        acc = fmaf((float)part, wsrow[g] * asc[g], acc);
    }
    float sum = acc;
    for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (tid == 0) y[row] = (warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3]);
}

// DP4A int8xint8, per-row weight scale x per-vector activation scale (fastest variant)
__global__ void gemv_dp4a_row(const int8_t* W, const float* wsc, const uint32_t* act8,
                              float asc, float* y, int K, int rows) {
    __shared__ int warp_sums[4];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const uint32_t* wrow = reinterpret_cast<const uint32_t*>(W + std::size_t(row) * K);
    const int vecs = K / 4;
    int acc = 0;
    for (int v = tid; v < vecs; v += 128) {
        uint32_t wq = __ldcs(wrow + v);
        uint32_t aq = __ldcs(act8 + v);
        acc = __dp4a((int)wq, (int)aq, acc);
    }
    int sum = acc;
    for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (tid == 0) y[row] = (float)((warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3]) * 1) * (wsc[row] * asc);
}

// activation quantize: per-group(64) scales, one block, warp per group
__global__ void quant_act_g64(const float* x, uint32_t* out8, float* scales, int K){
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int nwarps = blockDim.x / 32;
    const int groups = K / 64;
    for(int g=warp; g<groups; g+=nwarps){
        float mx = fmaxf(fabsf(x[g*64+lane]), fabsf(x[g*64+32+lane]));
        for(int d=16;d>0;d/=2) mx=fmaxf(mx, __shfl_down_sync(0xffffffffu,mx,d));
        mx = __shfl_sync(0xffffffffu, mx, 0);
        float s = mx>0.f? mx/127.0f : 1.0f;
        if(lane==0) scales[g]=s;
        auto quant=[&](float f){ float q=roundf(f/s); q=fmaxf(-127.f,fminf(127.f,q)); return (int32_t)q; };
        int32_t qi0 = quant(x[g*64+lane]);
        int32_t qi1 = quant(x[g*64+32+lane]);
        // pack: all lanes shuffle unconditionally (full-mask contract),
        // lanes 0,4,8.. gather from +1,+2,+3 and store one uint32 each half.
        int32_t a1 = __shfl_sync(0xffffffffu, qi0, min(lane+1,31));
        int32_t a2 = __shfl_sync(0xffffffffu, qi0, min(lane+2,31));
        int32_t a3 = __shfl_sync(0xffffffffu, qi0, min(lane+3,31));
        int32_t b1 = __shfl_sync(0xffffffffu, qi1, min(lane+1,31));
        int32_t b2 = __shfl_sync(0xffffffffu, qi1, min(lane+2,31));
        int32_t b3 = __shfl_sync(0xffffffffu, qi1, min(lane+3,31));
        if((lane&3)==0){
            uint32_t p0 = (uint32_t)(uint8_t)(int8_t)qi0;
            p0 |= (uint32_t)(uint8_t)(int8_t)a1 << 8;
            p0 |= (uint32_t)(uint8_t)(int8_t)a2 << 16;
            p0 |= (uint32_t)(uint8_t)(int8_t)a3 << 24;
            out8[g*16 + (lane>>2)] = p0;
            uint32_t p1 = (uint32_t)(uint8_t)(int8_t)qi1;
            p1 |= (uint32_t)(uint8_t)(int8_t)b1 << 8;
            p1 |= (uint32_t)(uint8_t)(int8_t)b2 << 16;
            p1 |= (uint32_t)(uint8_t)(int8_t)b3 << 24;
            out8[g*16 + 8 + (lane>>2)] = p1;
        }
    }
}

// activation quantize: per-vector scale, one block
__global__ void quant_act_vec(const float* x, uint32_t* out8, float* scale_out, int K){
    __shared__ float red[256];
    float mx=0.f;
    for(int i=threadIdx.x;i<K;i+=blockDim.x) mx=fmaxf(mx,fabsf(x[i]));
    red[threadIdx.x]=mx; __syncthreads();
    for(int s=128;s>0;s>>=1){ if(threadIdx.x<s) red[threadIdx.x]=fmaxf(red[threadIdx.x],red[threadIdx.x+s]); __syncthreads(); }
    float s = red[0]>0.f? red[0]/127.0f : 1.0f;
    if(threadIdx.x==0) *scale_out=s;
    for(int v=threadIdx.x; v<K/4; v+=blockDim.x){
        float4 a = reinterpret_cast<const float4*>(x)[v];
        auto q8=[&](float f){ float q=roundf(f/s); q=fmaxf(-127.f,fminf(127.f,q)); return (uint32_t)(uint8_t)(int8_t)(int32_t)q; };
        out8[v] = q8(a.x) | (q8(a.y)<<8) | (q8(a.z)<<16) | (q8(a.w)<<24);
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
    setvbuf(stdout, nullptr, _IOLBF, 0);
    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    // sustained warmup to raise SM clocks before timing (short sync-bursts
    // alone leave the GPU at idle clocks and distort compute/memory ratios)
    {
        float *wa,*wb; const std::size_t bytes=256ull<<20;
        CK(cudaMalloc(&wa,bytes)); CK(cudaMalloc(&wb,bytes));
        CK(cudaMemset(wa,3,bytes));
        double t0=now();
        while(now()-t0<12.0){ copy_kernel<<<4096,256>>>((const float4*)wa,(float4*)wb,bytes/16); }
        CK(cudaDeviceSynchronize());
        CK(cudaFree(wa)); CK(cudaFree(wb));
    }
    struct Shape{int rows,K;};
    const int BUFS=8;
    for(auto s : {Shape{1024,1024}, Shape{3072,1024}, Shape{1024,3072}, Shape{16384,1024}}){
        int R=s.rows,K=s.K;
        std::vector<float> Wh((size_t)R*K), Xh(K);
        for(size_t i=0;i<Wh.size();i++) Wh[i]=frandn()*0.03f;
        for(int i=0;i<K;i++) Xh[i]=frandn();
        // host quantize weights: per-row and per-group64 (same as gemv_i8.cu)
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
        // host quantize activations: per-vector and per-group64
        std::vector<uint32_t> act8v(K/4), act8g(K/4);
        std::vector<float> ascg(K/64);
        float ascale_v;
        {
            float mx=0; for(int i=0;i<K;i++) mx=std::max(mx,std::fabs(Xh[i]));
            ascale_v=mx/127.0f;
            for(int v=0;v<K/4;v++){
                uint32_t p=0;
                for(int i=0;i<4;i++){ float q=std::round(Xh[v*4+i]/ascale_v); q=std::max(-127.f,std::min(127.f,q)); p |= (uint32_t)(uint8_t)(int8_t)(int)q << (8*i); }
                act8v[v]=p;
            }
            for(int g=0;g<K/64;g++){
                float mg=0; for(int k=g*64;k<g*64+64;k++) mg=std::max(mg,std::fabs(Xh[k]));
                float sg=mg/127.0f; ascg[g]=sg;
                for(int v=0;v<16;v++){
                    uint32_t p=0;
                    for(int i=0;i<4;i++){ float q=std::round(Xh[g*64+v*4+i]/sg); q=std::max(-127.f,std::min(127.f,q)); p |= (uint32_t)(uint8_t)(int8_t)(int)q << (8*i); }
                    act8g[g*16+v]=p;
                }
            }
        }
        float *dX,*dY,*dScr,*dScg,*dAscg,*dAscv;
        uint32_t *dAct8v,*dAct8g;
        CK(cudaMalloc(&dX,(size_t)K*4)); CK(cudaMalloc(&dY,(size_t)R*4));
        CK(cudaMalloc(&dScr,(size_t)R*4)); CK(cudaMalloc(&dScg,(size_t)R*(K/64)*4));
        CK(cudaMalloc(&dAscg,(size_t)(K/64)*4)); CK(cudaMalloc(&dAscv,4));
        CK(cudaMalloc(&dAct8v,(size_t)(K/4)*4)); CK(cudaMalloc(&dAct8g,(size_t)(K/4)*4));
        CK(cudaMemcpy(dX,Xh.data(),(size_t)K*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dScr,scr.data(),(size_t)R*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dScg,scg.data(),(size_t)R*(K/64)*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dAscg,ascg.data(),(size_t)(K/64)*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dAscv,&ascale_v,4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dAct8v,act8v.data(),(size_t)(K/4)*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dAct8g,act8g.data(),(size_t)(K/4)*4,cudaMemcpyHostToDevice));
        std::vector<int8_t*> bufs8r(BUFS), bufs8g(BUFS);
        for(int b=0;b<BUFS;b++){
            CK(cudaMalloc(&bufs8r[b],(size_t)R*K));
            CK(cudaMemcpy(bufs8r[b],W8r.data(),(size_t)R*K,cudaMemcpyHostToDevice));
            CK(cudaMalloc(&bufs8g[b],(size_t)R*K));
            CK(cudaMemcpy(bufs8g[b],W8g.data(),(size_t)R*K,cudaMemcpyHostToDevice));
        }
        // verify quantize kernels reproduce host quantization
        {
            uint32_t *dTmp8; float *dTmpS;
            CK(cudaMalloc(&dTmp8,(size_t)(K/4)*4)); CK(cudaMalloc(&dTmpS,(size_t)(K/64)*4));
            quant_act_g64<<<1,256>>>(dX,dTmp8,dTmpS,K); CK(cudaDeviceSynchronize());
            std::vector<uint32_t> hg(K/4); CK(cudaMemcpy(hg.data(),dTmp8,(size_t)(K/4)*4,cudaMemcpyDeviceToHost));
            int bad=0; for(int i=0;i<K/4;i++) if(hg[i]!=act8g[i]) bad++;
            float hs[64]; CK(cudaMemcpy(hs,dTmpS,(size_t)(K/64)*4,cudaMemcpyDeviceToHost));
            float mxd=0; for(int i=0;i<K/64;i++) mxd=std::max(mxd,std::fabs(hs[i]-ascg[i]));
            for(int i=0;i<K/64;i++) if(std::fabs(hs[i]-ascg[i])>1e-6){ printf("    scale[%d] host %.6g kernel %.6g\n", i, ascg[i], hs[i]); break; }
            for(int i=0;i<K/4;i++) if(hg[i]!=act8g[i]){ printf("    pack[%d] host %08x kernel %08x\n", i, act8g[i], hg[i]); break; }
            printf("  quant_g64 kernel check: mismatched packs %d/%d scale maxdiff %.3g\n", bad, K/4, mxd);
            CK(cudaFree(dTmp8)); CK(cudaFree(dTmpS));
        }
        // accuracy vs FP32 CPU reference
        {
            std::vector<float> ref(R);
            for(int r=0;r<R;r++){ double a=0; for(int k=0;k<K;k++) a+=(double)Wh[(size_t)r*K+k]*Xh[k]; ref[r]=(float)a; }
            auto run_out=[&](int which, std::vector<float>& out){
                if(which==0) gemv_i8_g64_2<<<R,128>>>(bufs8g[0],dScg,dX,dY,K,R);
                else if(which==1) gemv_dp4a_g64<<<R,128>>>(bufs8g[0],dScg,dAct8g,dAscg,dY,K,R);
                else gemv_dp4a_row<<<R,128>>>(bufs8r[0],dScr,dAct8v,ascale_v,dY,K,R);
                CK(cudaDeviceSynchronize());
                out.assign(R,0); CK(cudaMemcpy(out.data(),dY,(size_t)R*4,cudaMemcpyDeviceToHost));
            };
            const char* names[3]={"i8g64","dp4a_g64","dp4a_row"};
            int ref_argmax=0; float best=-1e30f, second=-1e30f;
            for(int r=0;r<R;r++){ if(ref[r]>best){second=best;best=ref[r];ref_argmax=r;} else if(ref[r]>second) second=ref[r]; }
            for(int w=0;w<3;w++){
                std::vector<float> out; run_out(w,out);
                double mx=0,sse=0,sref=0; int am=0; float ab=-1e30f;
                for(int r=0;r<R;r++){ double d=out[r]-ref[r]; mx=std::max(mx,std::abs(d)); sse+=d*d; sref+=(double)ref[r]*ref[r]; if(out[r]>ab){ab=out[r];am=r;} }
                printf("  acc rows=%d K=%d %-8s maxdiff %.4g relRMS %.3g argmax %s (ref margin %.3g)\n",
                       R,K,names[w],mx,std::sqrt(sse/sref), am==ref_argmax?"same":"DIFF", best-second);
            }
        }
        // quantize kernel timings
        double tq_g=0,tq_v=0;
        {
            uint32_t *dTmp8; float *dTmpS;
            CK(cudaMalloc(&dTmp8,(size_t)(K/4)*4)); CK(cudaMalloc(&dTmpS,(size_t)(K/64)*4));
            std::vector<double> tg,tv;
            for(int r=0;r<31;r++){
                double t=now(); quant_act_g64<<<1,256>>>(dX,dTmp8,dTmpS,K); CK(cudaDeviceSynchronize()); tg.push_back(now()-t);
                t=now(); quant_act_vec<<<1,256>>>(dX,dTmp8,dTmpS,K); CK(cudaDeviceSynchronize()); tv.push_back(now()-t);
            }
            tq_g=med(tg); tq_v=med(tv);
            CK(cudaFree(dTmp8)); CK(cudaFree(dTmpS));
        }
        std::vector<double> t16,t8g,tdg,tdr;
        const int REPS=27;
        for(int r=0;r<REPS;r++){
            int b=r%BUFS;
            int ord=r%3;
            for(int step=0;step<3;step++){
                int which=(ord+step)%3;
                double t=now();
                if(which==0){ gemv_i8_g64_2<<<R,128>>>(bufs8g[b],dScg,dX,dY,K,R); CK(cudaDeviceSynchronize()); t8g.push_back(now()-t); }
                else if(which==1){ gemv_dp4a_g64<<<R,128>>>(bufs8g[b],dScg,dAct8g,dAscg,dY,K,R); CK(cudaDeviceSynchronize()); tdg.push_back(now()-t); }
                else { gemv_dp4a_row<<<R,128>>>(bufs8r[b],dScr,dAct8v,ascale_v,dY,K,R); CK(cudaDeviceSynchronize()); tdr.push_back(now()-t); }
            }
        }
        double b8=(double)R*K;
        printf("rows=%d K=%d: i8g64 %.3f ms (%.0f GB/s eff) | dp4a_g64 %.3f (%.0f eff, x%.3f) +quant %.3f us = %.3f (x%.3f) | dp4a_row %.3f (%.0f eff, x%.3f) +quant %.3f us = %.3f (x%.3f)\n",
               R,K, med(t8g)*1e3, b8/med(t8g)/1e9,
               med(tdg)*1e3, b8/med(tdg)/1e9, med(tdg)/med(t8g), tq_g*1e6, (med(tdg)+tq_g)*1e3, (med(tdg)+tq_g)/med(t8g),
               med(tdr)*1e3, b8/med(tdr)/1e9, med(tdr)/med(t8g), tq_v*1e6, (med(tdr)+tq_v)*1e3, (med(tdr)+tq_v)/med(t8g));
        for(auto p:bufs8r) CK(cudaFree(p));
        for(auto p:bufs8g) CK(cudaFree(p));
        CK(cudaFree(dX)); CK(cudaFree(dY)); CK(cudaFree(dScr)); CK(cudaFree(dScg));
        CK(cudaFree(dAscg)); CK(cudaFree(dAscv)); CK(cudaFree(dAct8v)); CK(cudaFree(dAct8g));
    }
    return 0;
}
