#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){printf("cuda err line %d: %s\n",__LINE__,cudaGetErrorString(e));exit(1);}}while(0)
#define CKB(x) do{auto e=(x);if(e!=CUBLAS_STATUS_SUCCESS){printf("cublas err line %d: %d\n",__LINE__,(int)e);exit(1);}}while(0)

// i8 warp-batch GEMV: warp per output row, M prompt rows share weight loads.
template<int M>
__global__ void gemv_i8_batch(const int8_t* W, const float* scales, const float* x, float* y,
                              int K, int rows) {
    const int row = (blockIdx.x * (blockDim.x / 32)) + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const uint2* wrow = reinterpret_cast<const uint2*>(W + std::size_t(row) * K);
    const float* srow = scales + std::size_t(row) * (K / 64);
    const int vecs = K / 8;
    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.f;
    for (int v = lane; v < vecs; v += 32) {
        uint2 raw = __ldcs(wrow + v);
        const uint32_t words[2] = {raw.x, raw.y};
        float wv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            wv[i] = (float)(((int32_t)(words[i >> 2] << (24 - ((i & 3) * 8)))) >> 24);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4* x4 = reinterpret_cast<const float4*>(x + std::size_t(m) * K + v * 8);
            float4 xa = x4[0], xb = x4[1];
            const float xs[8] = {xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w};
            float p[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int i = 0; i < 8; ++i) p[i & 3] = fmaf(wv[i], xs[i], p[i & 3]);
            acc[m] = fmaf((p[0] + p[1]) + (p[2] + p[3]), srow[v >> 3], acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float sum = acc[m];
        for (int delta = 16; delta > 0; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
        if (lane == 0) y[m * rows + row] = sum;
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
    cublasHandle_t blas; CKB(cublasCreate(&blas));
    cublasLtHandle_t lt; if(cublasLtCreate(&lt)!=CUBLAS_STATUS_SUCCESS) return 1;
    void* ws=nullptr; const std::size_t WS=8ull<<20; CK(cudaMalloc(&ws,WS));
    {
        float* wa=nullptr; CK(cudaMalloc(&wa,256ull<<20)); CK(cudaMemset(wa,3,256ull<<20));
        double t0=now();
        while(now()-t0<10.0){ CK(cudaMemsetAsync(wa,3,256ull<<20,nullptr)); CK(cudaDeviceSynchronize()); }
        CK(cudaFree(wa));
    }
    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    const int M=6;
    struct Shape{int N,K;};
    for(auto s : {Shape{3072,1024}, Shape{1024,1024}, Shape{1024,3072}, Shape{512,1024}}){
        const int N=s.N, K=s.K;
        std::vector<float> Wh((size_t)N*K), Xh((size_t)M*K);
        for(auto& v:Wh) v=frandn()*0.03f;
        for(auto& v:Xh) v=frandn();
        // i8 per-group64 quantize (plain, prompt activations are pre-normed)
        std::vector<int8_t> Wq((size_t)N*K);
        std::vector<float> scg((size_t)N*(K/64));
        for(int r=0;r<N;r++){
            for(int g=0;g<K/64;g++){
                float mg=0;
                for(int k=g*64;k<g*64+64;k++) mg=std::max(mg,std::fabs(Wh[(size_t)r*K+k]));
                float sg=mg/127.0f; scg[(size_t)r*(K/64)+g]=sg;
                for(int k=g*64;k<g*64+64;k++){
                    float q=std::round(Wh[(size_t)r*K+k]/sg);
                    Wq[(size_t)r*K+k]=(int8_t)std::max(-127.f,std::min(127.f,q));
                }
            }
        }
        float *dW,*dX,*dY,*dSc;
        int8_t* dWq;
        CK(cudaMalloc(&dW,(size_t)N*K*4)); CK(cudaMalloc(&dWq,(size_t)N*K));
        CK(cudaMalloc(&dX,(size_t)M*K*4)); CK(cudaMalloc(&dY,(size_t)M*N*4)); CK(cudaMalloc(&dSc,(size_t)N*(K/64)*4));
        CK(cudaMemcpy(dW,Wh.data(),(size_t)N*K*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dWq,Wq.data(),(size_t)N*K,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dX,Xh.data(),(size_t)M*K*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dSc,scg.data(),(size_t)N*(K/64)*4,cudaMemcpyHostToDevice));
        // Lt TN desc: A=W col [K,N] ldK opT; B=X col [K,M] ldK; C [N,M] ldN (col-major views of row-major buffers)
        cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t Ad,Bd,Cd;
        cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F);
        cublasOperation_t ta=CUBLAS_OP_T;
        cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta));
        cublasLtMatrixLayoutCreate(&Ad,CUDA_R_32F,K,N,K);
        cublasLtMatrixLayoutCreate(&Bd,CUDA_R_32F,K,M,K);
        cublasLtMatrixLayoutCreate(&Cd,CUDA_R_32F,N,M,N);
        cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulHeuristicResult_t res[16]; int nret=0;
        cublasLtMatmulAlgoGetHeuristic(lt,op,Ad,Bd,Cd,Cd,pref,16,res,&nret);
        cublasLtMatmulPreferenceDestroy(pref);
        float alpha=1.f,beta=0.f;
        cublasLtMatmulAlgo_t best=res[0].algo; double bestms=1e30;
        for(int i=0;i<nret;i++){
            auto run=[&](){ return cublasLtMatmul(lt,op,&alpha,dW,Ad,dX,Bd,&beta,dY,Cd,dY,Cd,&res[i].algo,ws,WS,nullptr); };
            if(run()!=CUBLAS_STATUS_SUCCESS){ cudaGetLastError(); continue; }
            CK(cudaDeviceSynchronize());
            std::vector<double> tt;
            for(int r=0;r<7;r++){ double t=now(); run(); CK(cudaDeviceSynchronize()); tt.push_back(now()-t); }
            double m=med(tt);
            if(m<bestms){bestms=m;best=res[i].algo;}
        }
        res[0].algo=best;
        auto run_lt=[&](){ return cublasLtMatmul(lt,op,&alpha,dW,Ad,dX,Bd,&beta,dY,Cd,dY,Cd,&res[0].algo,ws,WS,nullptr); };
        auto run_sg=[&](){ return cublasSgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,N,M,K,&alpha,dW,K,dX,K,&beta,dY,N); };
        auto run_i8=[&](){ gemv_i8_batch<M><<<(N+3)/4,128>>>(dWq,dSc,dX,dY,K,N); };
        // correctness vs SGEMM FP32
        run_sg(); CK(cudaDeviceSynchronize());
        std::vector<float> href((size_t)M*N);
        CK(cudaMemcpy(href.data(),dY,href.size()*4,cudaMemcpyDeviceToHost));
        run_i8(); CK(cudaDeviceSynchronize());
        {
            std::vector<float> hg((size_t)M*N);
            CK(cudaMemcpy(hg.data(),dY,hg.size()*4,cudaMemcpyDeviceToHost));
            double mx=0,sse=0,sref=0;
            for(size_t i=0;i<href.size();i++){ double d=hg[i]-href[i]; mx=std::max(mx,std::abs(d)); sse+=d*d; sref+=(double)href[i]*href[i]; }
            printf("  acc N=%d K=%d i8batch vs SGEMM: maxdiff %.3g relRMS %.3g\n", N,K,mx,std::sqrt(sse/sref));
        }
        std::vector<double> tlt,tsg,ti8;
        const int REPS=41;
        for(int r=0;r<REPS;r++){
            int ord=r%3;
            for(int step=0;step<3;step++){
                int which=(ord+step)%3;
                double t=now();
                if(which==0){ if(run_lt()==CUBLAS_STATUS_SUCCESS){ CK(cudaDeviceSynchronize()); tlt.push_back(now()-t); } }
                else if(which==1){ if(run_sg()==CUBLAS_STATUS_SUCCESS){ CK(cudaDeviceSynchronize()); tsg.push_back(now()-t); } }
                else { run_i8(); CK(cudaDeviceSynchronize()); ti8.push_back(now()-t); }
            }
        }
        const double flops=2.0*M*N*K;
        printf("N=%d K=%d M=6: LtTN %.1f us (%.0f GF) | SGEMM %.1f (x%.3f) | i8batch %.1f (x%.3f vs Lt, %.0f GB/s eff)\n",
               N,K, med(tlt)*1e6, flops/med(tlt)/1e9, med(tsg)*1e6, med(tsg)/med(tlt), med(ti8)*1e6, med(ti8)/med(tlt), (double)N*K/med(ti8)/1e9);
        cublasLtMatrixLayoutDestroy(Ad); cublasLtMatrixLayoutDestroy(Bd); cublasLtMatrixLayoutDestroy(Cd); cublasLtMatmulDescDestroy(op);
        CK(cudaFree(dW)); CK(cudaFree(dWq)); CK(cudaFree(dX)); CK(cudaFree(dY)); CK(cudaFree(dSc));
    }
    CK(cudaFree(ws));
    cublasLtDestroy(lt);
    cublasDestroy(blas);
    return 0;
}
