#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){printf("cuda err line %d: %s\n",__LINE__,cudaGetErrorString(e));exit(1);}}while(0)
#define CKL(x) do{auto e=(x);if(e!=CUBLAS_STATUS_SUCCESS){printf("cublasLt err line %d: %d\n",__LINE__,(int)e);exit(1);}}while(0)
#define CKC(x) do{auto e=(x);if(e!=CUBLAS_STATUS_SUCCESS){printf("cublas err line %d: %d\n",__LINE__,(int)e);exit(1);}}while(0)
int main(){
    setvbuf(stdout,nullptr,_IOLBF,0);
    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    { float* wa=nullptr; CK(cudaMalloc(&wa,256ull<<20)); CK(cudaMemset(wa,3,256ull<<20));
      double t0=now(); while(now()-t0<10.0){ CK(cudaMemsetAsync(wa,3,256ull<<20,nullptr)); CK(cudaDeviceSynchronize()); } CK(cudaFree(wa)); }
    cublasLtHandle_t lt; CKL(cublasLtCreate(&lt));
    cublasHandle_t cb; CKC(cublasCreate(&cb)); CKC(cublasSetMathMode(cb, CUBLAS_DEFAULT_MATH));
    void* ws; CK(cudaMalloc(&ws,64ull<<20)); size_t wssz=64ull<<20;
    cudaEvent_t e0,e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    struct Shape{int M,N,K,per;};
    for(auto s:{Shape{2048,2048,2048,200},Shape{650,2304,768,2000},Shape{650,768,2304,2000},Shape{650,768,768,4000},Shape{315,2304,768,4000}}){
        const int M=s.M,N=s.N,K=s.K,PER=s.per;
        float *dA,*dB,*dC; CK(cudaMalloc(&dA,(size_t)M*K*4)); CK(cudaMalloc(&dB,(size_t)K*N*4)); CK(cudaMalloc(&dC,(size_t)M*N*4));
        CK(cudaMemset(dA,1,(size_t)M*K*4)); CK(cudaMemset(dB,1,(size_t)K*N*4)); CK(cudaMemset(dC,0,(size_t)M*N*4));
        cublasLtMatmulDesc_t desc; CKL(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t op=CUBLAS_OP_N;
        CKL(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op, sizeof(op)));
        CKL(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op, sizeof(op)));
        cublasLtMatrixLayout_t Ad,Bd,Cd;
        CKL(cublasLtMatrixLayoutCreate(&Ad, CUDA_R_32F, M, K, M));
        CKL(cublasLtMatrixLayoutCreate(&Bd, CUDA_R_32F, K, N, K));
        CKL(cublasLtMatrixLayoutCreate(&Cd, CUDA_R_32F, M, N, M));
        cublasLtMatmulPreference_t pref; CKL(cublasLtMatmulPreferenceCreate(&pref));
        CKL(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wssz, sizeof(wssz)));
        cublasLtMatmulHeuristicResult_t res[4]; int returned=0;
        CKL(cublasLtMatmulAlgoGetHeuristic(lt, desc, Ad, Bd, Cd, Cd, pref, 4, res, &returned));
        const float alpha=1.f,beta=0.f;
        auto launch=[&](int which,int ai){
            if(which==0) CKL(cublasLtMatmul(lt,desc,&alpha,dA,Ad,dB,Bd,&beta,dC,Cd,dC,Cd,&res[ai].algo,ws,wssz,nullptr));
            else CKC(cublasSgemm(cb,CUBLAS_OP_N,CUBLAS_OP_N,M,N,K,&alpha,dA,M,dB,K,&beta,dC,M));
        };
        std::vector<double> tlt[3], tcl;
        for(int r=0;r<5;r++){
            for(int step=0;step<4;step++){
                int which=(step+r)%4; // 0,1 = lt algo0/1 (if exists), 2 = classic, 3 = lt algo0 again-skip -> map: 3->classic2? keep simple below
                if(which==3) continue;
                if(which>0 && which<3 && false) {}
                for(int i=0;i<3;i++) launch(which==2?1:0, which==2?0:(which<returned?which:0));
                CK(cudaDeviceSynchronize()); CK(cudaEventRecord(e0));
                for(int i=0;i<PER;i++) launch(which==2?1:0, which==2?0:(which<returned?which:0));
                CK(cudaEventRecord(e1)); CK(cudaDeviceSynchronize());
                float ms; CK(cudaEventElapsedTime(&ms,e0,e1)); double t=ms*1e-3/PER;
                if(which==2) tcl.push_back(t); else tlt[which].push_back(t);
            }
        }
        double gf=2.0*M*N*K;
        printf("M=%d N=%d K=%d: classic %.4f ms %.0f GFLOPS", M,N,K, med(tcl)*1e3, gf/med(tcl)/1e9);
        for(int a=0;a<returned && a<3;a++) if(!tlt[a].empty()) printf(" | Lt%d %.4f ms %.0f GFLOPS", a, med(tlt[a])*1e3, gf/med(tlt[a])/1e9);
        printf("\n");
        CK(cudaFree(dA)); CK(cudaFree(dB)); CK(cudaFree(dC));
        cublasLtMatrixLayoutDestroy(Ad); cublasLtMatrixLayoutDestroy(Bd); cublasLtMatrixLayoutDestroy(Cd);
        cublasLtMatmulDescDestroy(desc); cublasLtMatmulPreferenceDestroy(pref);
    }
    return 0;
}
