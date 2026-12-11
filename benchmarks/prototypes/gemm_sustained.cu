#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cublasLt.h>
#include <cuda_runtime.h>
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){printf("cuda err line %d: %s\n",__LINE__,cudaGetErrorString(e));exit(1);}}while(0)
#define CKL(x) do{auto e=(x);if(e!=CUBLAS_STATUS_SUCCESS){printf("cublas err line %d: %d\n",__LINE__,(int)e);exit(1);}}while(0)
int main(int argc,char**argv){
    setvbuf(stdout,nullptr,_IOLBF,0);
    const int DIM = argc>1?atoi(argv[1]):2048;
    const int ROUNDS = argc>2?atoi(argv[2]):25;
    const int PER = argc>3?atoi(argv[3]):200;
    const int M=DIM,N=DIM,K=DIM;
    cublasLtHandle_t lt; CKL(cublasLtCreate(&lt));
    cublasLtMatmulDesc_t desc; CKL(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t op=CUBLAS_OP_N;
    CKL(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op, sizeof(op)));
    CKL(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op, sizeof(op)));
    cublasLtMatrixLayout_t Ad,Bd,Cd;
    CKL(cublasLtMatrixLayoutCreate(&Ad, CUDA_R_32F, M, K, M));
    CKL(cublasLtMatrixLayoutCreate(&Bd, CUDA_R_32F, K, N, K));
    CKL(cublasLtMatrixLayoutCreate(&Cd, CUDA_R_32F, M, N, M));
    float *dA,*dB,*dC; CK(cudaMalloc(&dA,(size_t)M*K*4)); CK(cudaMalloc(&dB,(size_t)K*N*4)); CK(cudaMalloc(&dC,(size_t)M*N*4));
    CK(cudaMemset(dA,1,(size_t)M*K*4)); CK(cudaMemset(dB,1,(size_t)K*N*4)); CK(cudaMemset(dC,0,(size_t)M*N*4));
    void* ws; CK(cudaMalloc(&ws,64ull<<20));
    cublasLtMatmulPreference_t pref; CKL(cublasLtMatmulPreferenceCreate(&pref));
    size_t wssz=64ull<<20; CKL(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wssz, sizeof(wssz)));
    cublasLtMatmulHeuristicResult_t res[4]; int returned=0;
    CKL(cublasLtMatmulAlgoGetHeuristic(lt, desc, Ad, Bd, Cd, Cd, pref, 4, res, &returned));
    printf("dim=%d algos=%d\n", DIM, returned);
    const float alpha=1.f,beta=0.f;
    cudaEvent_t e0,e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for(int r=0;r<ROUNDS;r++){
        CK(cudaEventRecord(e0));
        for(int i=0;i<PER;i++) CKL(cublasLtMatmul(lt,desc,&alpha,dA,Ad,dB,Bd,&beta,dC,Cd,dC,Cd,&res[0].algo,ws,wssz,nullptr));
        CK(cudaEventRecord(e1)); CK(cudaDeviceSynchronize());
        float ms; CK(cudaEventElapsedTime(&ms,e0,e1)); double t=ms*1e-3/PER;
        printf("round %d: %.3f ms %.0f GFLOPS\n", r, t*1e3, 2.0*M*N*K/t/1e9);
    }
    return 0;
}
