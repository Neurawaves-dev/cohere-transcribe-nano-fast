#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <vector>
#include <algorithm>
#include <cublasLt.h>
#include <cuda_runtime.h>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){printf("cuda err line %d: %s\n",__LINE__,cudaGetErrorString(e));exit(1);}}while(0)
#define CKL(x) do{auto e=(x);if(e!=CUBLAS_STATUS_SUCCESS){printf("cublas err line %d: %d\n",__LINE__,(int)e);exit(1);}}while(0)

static double time_lt(cublasLtHandle_t lt, int M,int N,int K, cublasOperation_t opA, cublasOperation_t opB, void* ws, size_t wssz, int nlaunch){
    // A: MxK (opA as stored), B: KxN, C: MxN row-major via LT=cols swapped: use col-major trick:
    // Compute C[MxN] rowmajor = (B^T [NxK] * A^T [KxM])^T colmajor [NxM]... simpler: use col-major semantics:
    // We time col-major GEMM D(MxN)=op(A)(MxK)*op(B)(KxN) with dims swapped to emulate row-major shapes:
    // Caller passes M=rows,N=cols,K and op flags for row-major NN layout: A_rm(KxN stored transposed)...
    // Easiest correct emulation: col-major GEMM with m=N, n=M, k=K, opA/opB swapped roles gives same shape class.
    cublasLtMatmulDesc_t desc; CKL(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    CKL(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)));
    CKL(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)));
    // stored leading dims (col-major): A stored (k x m) if opA=T path used by caller mapping below we just allocate max
    int lda, ldb, ldc;
    // col-major: A is (m x k) storage lda x k (opA=N) or (k x m) storage lda x m (opA=T)
    lda = (opA==CUBLAS_OP_N)? M : K;
    ldb = (opB==CUBLAS_OP_N)? K : N;
    ldc = M;
    cublasLtMatrixLayout_t Ad,Bd,Cd;
    CKL(cublasLtMatrixLayoutCreate(&Ad, CUDA_R_32F, (opA==CUBLAS_OP_N)?M:K, (opA==CUBLAS_OP_N)?K:M, lda));
    CKL(cublasLtMatrixLayoutCreate(&Bd, CUDA_R_32F, (opB==CUBLAS_OP_N)?K:N, (opB==CUBLAS_OP_N)?N:K, ldb));
    CKL(cublasLtMatrixLayoutCreate(&Cd, CUDA_R_32F, M, N, ldc));
    size_t needA=(size_t)lda*((opA==CUBLAS_OP_N)?K:M)*4, needB=(size_t)ldb*((opB==CUBLAS_OP_N)?N:K)*4, needC=(size_t)ldc*N*4;
    float *dA,*dB,*dC; CK(cudaMalloc(&dA,needA)); CK(cudaMalloc(&dB,needB)); CK(cudaMalloc(&dC,needC));
    CK(cudaMemset(dA,1,needA)); CK(cudaMemset(dB,1,needB)); CK(cudaMemset(dC,0,needC));
    cublasLtMatmulHeuristicResult_t res[4]; int returned=0;
    cublasLtMatmulPreference_t pref; CKL(cublasLtMatmulPreferenceCreate(&pref));
    CKL(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wssz, sizeof(wssz)));
    CKL(cublasLtMatmulAlgoGetHeuristic(lt, desc, Ad, Bd, Cd, Cd, pref, 4, res, &returned));
    CKL(cublasLtMatmulPreferenceDestroy(pref));
    const float alpha=1.f,beta=0.f;
    // warm clocks
    { double t0=now(); while(now()-t0<8.0){ CK(cudaMemsetAsync(ws,3,wssz)); CK(cudaDeviceSynchronize()); } }
    std::vector<double> tv;
    cudaEvent_t e0,e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    printf("    algos returned=%d waves=%.2f\n", returned, returned?res[0].wavesCount:0.f);
    for(int r=0;r<7;r++){
        // warmup
        for(int i=0;i<3;i++) CKL(cublasLtMatmul(lt,desc,&alpha,dA,Ad,dB,Bd,&beta,dC,Cd,dC,Cd,&res[0].algo,ws,wssz,nullptr));
        CK(cudaDeviceSynchronize()); CK(cudaEventRecord(e0));
        for(int i=0;i<nlaunch;i++) CKL(cublasLtMatmul(lt,desc,&alpha,dA,Ad,dB,Bd,&beta,dC,Cd,dC,Cd,&res[0].algo,ws,wssz,nullptr));
        CK(cudaEventRecord(e1)); CK(cudaDeviceSynchronize());
        float ms; CK(cudaEventElapsedTime(&ms,e0,e1)); tv.push_back(ms*1e-3/nlaunch);
    }
    // timed per-algo scan (best-of)
    for(int a=0;a<returned;a++){
        for(int i=0;i<3;i++) CKL(cublasLtMatmul(lt,desc,&alpha,dA,Ad,dB,Bd,&beta,dC,Cd,dC,Cd,&res[a].algo,ws,wssz,nullptr));
        CK(cudaDeviceSynchronize()); CK(cudaEventRecord(e0));
        for(int i=0;i<nlaunch;i++) CKL(cublasLtMatmul(lt,desc,&alpha,dA,Ad,dB,Bd,&beta,dC,Cd,dC,Cd,&res[a].algo,ws,wssz,nullptr));
        CK(cudaEventRecord(e1)); CK(cudaDeviceSynchronize());
        float ms; CK(cudaEventElapsedTime(&ms,e0,e1)); double t=ms*1e-3/nlaunch;
        printf("    algo%d waves=%.2f: %.4f ms %.0f GFLOPS\n", a, res[a].wavesCount, t*1e3, 2.0*M*N*K/t/1e9);
    }
    std::sort(tv.begin(),tv.end());
    double med=tv[tv.size()/2];
    double gflops = 2.0*M*N*K/med/1e9;
    printf("  M=%d N=%d K=%d opA=%s opB=%s: %.4f ms %.0f GFLOPS (%.1f%% of 3530)\n",M,N,K,
           opA==CUBLAS_OP_N?"N":"T", opB==CUBLAS_OP_N?"N":"T", med*1e3, gflops, gflops/3530*100);
    CK(cudaFree(dA)); CK(cudaFree(dB)); CK(cudaFree(dC));
    cublasLtMatrixLayoutDestroy(Ad); cublasLtMatrixLayoutDestroy(Bd); cublasLtMatrixLayoutDestroy(Cd);
    cublasLtMatmulDescDestroy(desc);
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    return med;
}

int main(){
    setvbuf(stdout,nullptr,_IOLBF,0);
    cublasLtHandle_t lt; CKL(cublasLtCreate(&lt));
    void* ws; CK(cudaMalloc(&ws,64ull<<20));
    // reference large square col-major NN
    printf("reference:\n");
    time_lt(lt,4096,4096,4096,CUBLAS_OP_N,CUBLAS_OP_N,ws,64ull<<20,20);
    time_lt(lt,2048,2048,2048,CUBLAS_OP_N,CUBLAS_OP_N,ws,64ull<<20,50);
    // encoder-like shapes (col-major dims = transposed row-major; both NN and TN(T=opA) shown)
    printf("encoder-like (M=rows):\n");
    time_lt(lt,650,2304,768,CUBLAS_OP_N,CUBLAS_OP_N,ws,64ull<<20,100);
    time_lt(lt,650,2304,768,CUBLAS_OP_T,CUBLAS_OP_N,ws,64ull<<20,100);
    time_lt(lt,315,2304,768,CUBLAS_OP_N,CUBLAS_OP_N,ws,64ull<<20,100);
    time_lt(lt,650,768,2304,CUBLAS_OP_N,CUBLAS_OP_N,ws,64ull<<20,100);
    time_lt(lt,650,768,768,CUBLAS_OP_N,CUBLAS_OP_N,ws,64ull<<20,100);
    time_lt(lt,650,768,768,CUBLAS_OP_T,CUBLAS_OP_N,ws,64ull<<20,100);
    CK(cudaFree(ws));
    return 0;
}
