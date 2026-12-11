#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cublas_v2.h>
#include <cuda_runtime.h>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){printf("cuda err line %d: %s\n",__LINE__,cudaGetErrorString(e));exit(1);}}while(0)
#define CKC(x) do{auto e=(x);if(e!=CUBLAS_STATUS_SUCCESS){printf("cublas err line %d: %d\n",__LINE__,(int)e);exit(1);}}while(0)

// Warp-per-row AV: O[h][i][0..95] = sum_j S[h][i][j] * V[h][j][0..95]
// lane l owns cols {l, l+32, l+64}; S broadcast via shfl from lane 0.
__global__ void av_warp1(const float* __restrict__ S, const float* __restrict__ V,
                         float* __restrict__ O, int T, int heads) {
    const int warp = (blockIdx.x * (blockDim.x / 32)) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int total = heads * T;
    if (warp >= total) return;
    const int h = warp / T, i = warp % T;
    const float* srow = S + std::size_t(h) * T * T + std::size_t(i) * T;
    const float* vmat = V + std::size_t(h) * T * 96;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f;
    for (int j = 0; j < T; ++j) {
        float s = __shfl_sync(0xffffffffu, (lane == 0 ? srow[j] : 0.f), 0);
        const float* vr = vmat + std::size_t(j) * 96;
        a0 = fmaf(s, vr[lane], a0);
        a1 = fmaf(s, vr[lane + 32], a1);
        a2 = fmaf(s, vr[lane + 64], a2);
    }
    float* orow = O + std::size_t(h) * T * 96 + std::size_t(i) * 96;
    orow[lane] = a0; orow[lane + 32] = a1; orow[lane + 64] = a2;
}
// Two rows per warp: V row loaded once per j, used for both rows.
__global__ void av_warp2(const float* __restrict__ S, const float* __restrict__ V,
                         float* __restrict__ O, int T, int heads) {
    const int warp = (blockIdx.x * (blockDim.x / 32)) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int rp = (T + 1) / 2;
    const int total = heads * rp;
    if (warp >= total) return;
    const int h = warp / rp, i = (warp % rp) * 2;
    const float* srow0 = S + std::size_t(h) * T * T + std::size_t(i) * T;
    const float* srow1 = (i + 1 < T) ? srow0 + T : srow0;
    const float* vmat = V + std::size_t(h) * T * 96;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, b0 = 0.f, b1 = 0.f, b2 = 0.f;
    for (int j = 0; j < T; ++j) {
        float s0 = __shfl_sync(0xffffffffu, (lane == 0 ? srow0[j] : 0.f), 0);
        float s1 = __shfl_sync(0xffffffffu, (lane == 0 ? srow1[j] : 0.f), 0);
        const float* vr = vmat + std::size_t(j) * 96;
        float v0 = vr[lane], v1 = vr[lane + 32], v2 = vr[lane + 64];
        a0 = fmaf(s0, v0, a0); a1 = fmaf(s0, v1, a1); a2 = fmaf(s0, v2, a2);
        b0 = fmaf(s1, v0, b0); b1 = fmaf(s1, v1, b1); b2 = fmaf(s1, v2, b2);
    }
    float* orow = O + std::size_t(h) * T * 96 + std::size_t(i) * 96;
    orow[lane] = a0; orow[lane + 32] = a1; orow[lane + 64] = a2;
    if (i + 1 < T) {
        float* orow1 = orow + 96;
        orow1[lane] = b0; orow1[lane + 32] = b1; orow1[lane + 64] = b2;
    }
}
// Warp-per-row with float4 V chunks: 24 float4 per row; lanes 0..23 active for FMA, lanes 24..31 idle-ish (still broadcast loop)
__global__ void av_warp4(const float* __restrict__ S, const float* __restrict__ V,
                         float* __restrict__ O, int T, int heads) {
    const int warp = (blockIdx.x * (blockDim.x / 32)) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int total = heads * T;
    if (warp >= total) return;
    const int h = warp / T, i = warp % T;
    const float* srow = S + std::size_t(h) * T * T + std::size_t(i) * T;
    const float* vmat = V + std::size_t(h) * T * 96;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    const bool act = lane < 24;
    for (int j = 0; j < T; ++j) {
        float s = __shfl_sync(0xffffffffu, (lane == 0 ? srow[j] : 0.f), 0);
        float4 v = make_float4(0.f,0.f,0.f,0.f);
        if (act) v = reinterpret_cast<const float4*>(vmat + std::size_t(j) * 96)[lane];
        a0 = fmaf(s, v.x, a0); a1 = fmaf(s, v.y, a1); a2 = fmaf(s, v.z, a2); a3 = fmaf(s, v.w, a3);
    }
    if (act) {
        float* orow = O + std::size_t(h) * T * 96 + std::size_t(i) * 96;
        reinterpret_cast<float4*>(orow)[lane] = make_float4(a0, a1, a2, a3);
    }
}

static uint64_t rng_state=0x2545F4914F6CDD1Dull;
static float frandn(){ float s=0; for(int i=0;i<4;i++){ rng_state^=rng_state>>12; rng_state^=rng_state<<25; rng_state^=rng_state>>27; uint32_t v=(uint32_t)(rng_state*0x2545F4914F6CDD1Dull>>32); s+=(v/4294967295.0f-0.5f);} return s; }

int main(){
    setvbuf(stdout,nullptr,_IOLBF,0);
    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    { float* wa=nullptr; CK(cudaMalloc(&wa,256ull<<20)); CK(cudaMemset(wa,3,256ull<<20));
      double t0=now(); while(now()-t0<10.0){ CK(cudaMemsetAsync(wa,3,256ull<<20,nullptr)); CK(cudaDeviceSynchronize()); } CK(cudaFree(wa)); }
    cublasHandle_t cb; CKC(cublasCreate(&cb)); CKC(cublasSetMathMode(cb, CUBLAS_DEFAULT_MATH));
    cudaEvent_t e0,e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    const int HEADS = 8, HD = 96;
    for (auto Tper : {std::pair<int,int>{650,1000}, {315,4000}}) {
        const int T = Tper.first, PER = Tper.second;
        std::vector<float> hS((size_t)HEADS*T*T), hV((size_t)HEADS*T*HD);
        for (auto& v : hS) v = std::exp(frandn()*2.f);
        for (int h=0; h<HEADS; h++) for (int i=0;i<T;i++){ double ssum=0; for(int j=0;j<T;j++) ssum+=hS[((size_t)h*T+i)*T+j]; for(int j=0;j<T;j++) hS[((size_t)h*T+i)*T+j]/=(float)ssum; }
        for (auto& v : hV) v = frandn();
        float *dS,*dV,*dO,*dO2;
        CK(cudaMalloc(&dS,hS.size()*4)); CK(cudaMalloc(&dV,hV.size()*4));
        CK(cudaMalloc(&dO,(size_t)HEADS*T*HD*4)); CK(cudaMalloc(&dO2,(size_t)HEADS*T*HD*4));
        CK(cudaMemcpy(dS,hS.data(),hS.size()*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dV,hV.data(),hV.size()*4,cudaMemcpyHostToDevice));
        const float alpha=1.f, beta=0.f;
        // classic strided batched: col-major C^T: O^T[96,T] = V^T[96,T] * S^T[T,T]; row-major buffers reinterpreted col-major = transposes work out: compute per batched with OP_T tricks:
        // Row-major O = S * V  <=>  O^T (col-major [96,T]) = V^T_cm * S^T_cm where V_cm buffer=row-major V read col-major is V^T... use cublas with m=HD,n=T,k=T, A=V (col-major MxK = [96,T] storage = row-major V^T?? buffer dV row-major [T,96]; as col-major matrix it's [96,T] = V_rm^T. B=dS row-major [T,T] as col-major = S^T. Result col-major [96,T] buffer = O_rm^T = row-major O. Correct.
        auto launch_lib=[&](float* out){
            CKC(cublasSgemmStridedBatched(cb, CUBLAS_OP_N, CUBLAS_OP_N, HD, T, T, &alpha,
                dV, HD, (long long)T*HD, dS, T, (long long)T*T, &beta, out, HD, (long long)T*HD, HEADS));
        };
        auto launch=[&](int which, float* out){
            const int warps = HEADS*T;
            if (which==0) av_warp1<<<(warps+7)/8,256>>>(dS,dV,out,T,HEADS);
            else if (which==1) av_warp2<<<(HEADS*((T+1)/2)+7)/8,256>>>(dS,dV,out,T,HEADS);
            else if (which==2) av_warp4<<<(warps+7)/8,256>>>(dS,dV,out,T,HEADS);
            else launch_lib(out);
        };
        const char* names[4]={"warp1row","warp2row","warp4vec","lib_strided"};
        // accuracy vs CPU (sampled) and lib vs warp cross-check full
        {
            launch(3,dO2); CK(cudaDeviceSynchronize());
            std::vector<float> href((size_t)HEADS*T*HD);
            CK(cudaMemcpy(href.data(),dO2,href.size()*4,cudaMemcpyDeviceToHost));
            for (int a=0;a<3;a++){
                launch(a,dO); CK(cudaDeviceSynchronize());
                std::vector<float> hg((size_t)HEADS*T*HD);
                CK(cudaMemcpy(hg.data(),dO,hg.size()*4,cudaMemcpyDeviceToHost));
                double sse=0,sr=0,mx=0;
                for(size_t i=0;i<hg.size();i++){ double d=hg[i]-href[i]; sse+=d*d; sr+=(double)href[i]*href[i]; mx=std::max(mx,std::abs(d)); }
                printf("  acc T=%d %s vs lib: relRMS %.3g maxdiff %.3g\n",T,names[a],std::sqrt(sse/std::max(sr,1e-300)),mx);
            }
        }
        std::vector<double> tv[4];
        for(int r=0;r<5;r++){
            for(int step=0;step<4;step++){
                int a=(step+r)%4;
                for(int i=0;i<3;i++) launch(a,dO);
                CK(cudaDeviceSynchronize()); CK(cudaEventRecord(e0));
                for(int i=0;i<PER;i++) launch(a, i%2?dO:dO2);
                CK(cudaEventRecord(e1)); CK(cudaDeviceSynchronize());
                float ms; CK(cudaEventElapsedTime(&ms,e0,e1));
                tv[a].push_back(ms*1e-3/PER);
            }
        }
        double gf = 2.0*HEADS*T*T*HD;
        printf("AV T=%d heads=8 hd=96 (sustained windows PER=%d):\n",T,PER);
        for(int a=0;a<4;a++) printf("  %-12s %.4f ms %.0f GFLOPS (%.1f%% of 3318) x%.3f vs lib\n",names[a],med(tv[a])*1e3,gf/med(tv[a])/1e9,gf/med(tv[a])/1e9/3318*100,med(tv[a])/med(tv[3]));
        CK(cudaFree(dS)); CK(cudaFree(dV)); CK(cudaFree(dO)); CK(cudaFree(dO2));
    }
    return 0;
}
