#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
static void CK(cudaError_t e){ if(e){printf("cuda err: %s\n",cudaGetErrorString(e));exit(1);} }
static void CKB(cublasStatus_t e){ if(e!=CUBLAS_STATUS_SUCCESS){printf("cublas err %d\n",(int)e);exit(1);} }

int main(){
    cublasHandle_t blas; CKB(cublasCreate(&blas));
    cublasLtHandle_t lt; CKB(cublasLtCreate(&lt));
    void* ws=nullptr; const size_t WS=256ull<<20;
    CK(cudaMalloc(&ws,WS));
    struct Shape{int M,N,K;};
    for(auto s : {Shape{313,3072,768}, Shape{313,768,3072}, Shape{313,2304,768}}){
        int M=s.M,N=s.N,K=s.K;
        float *dW,*dX,*dY;
        CK(cudaMalloc(&dW,(size_t)N*K*4)); CK(cudaMalloc(&dX,(size_t)M*K*4)); CK(cudaMalloc(&dY,(size_t)M*N*4));
        CK(cudaMemset(dW,1,(size_t)N*K*4)); CK(cudaMemset(dX,2,(size_t)M*K*4));
        float alpha=1.f,beta=0.f;
        double flops=2.0*M*N*K;
        auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
        // SGEMM ref (interleaved later with best Lt for fairness in second pass)
        std::vector<double> tsg;
        for(int r=0;r<12;r++){
            double t=now();
            CKB(cublasSgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,N,M,K,&alpha,dW,K,dX,K,&beta,dY,N));
            CK(cudaDeviceSynchronize()); tsg.push_back(now()-t);
        }
        double best_sg=med(tsg);
        // Lt descriptors (bench layout)
        cublasLtMatmulDesc_t op;
        CKB(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        cublasOperation_t ta=CUBLAS_OP_T;
        CKB(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta)));
        cublasLtMatrixLayout_t Ad,Bd,Cd;
        CKB(cublasLtMatrixLayoutCreate(&Ad,CUDA_R_32F,K,N,K));
        CKB(cublasLtMatrixLayoutCreate(&Bd,CUDA_R_32F,K,M,K));
        CKB(cublasLtMatrixLayoutCreate(&Cd,CUDA_R_32F,N,M,N));
        cublasLtMatmulPreference_t pref;
        CKB(cublasLtMatmulPreferenceCreate(&pref));
        size_t wsbytes=WS;
        CKB(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wsbytes,sizeof(wsbytes)));
        const int NALGOS=64;
        std::vector<cublasLtMatmulHeuristicResult_t> results(NALGOS);
        int returned=0;
        auto hs=cublasLtMatmulAlgoGetHeuristic(lt,op,Ad,Bd,Cd,Cd,pref,NALGOS,results.data(),&returned);
        struct Scored{int idx; double ms;};
        std::vector<Scored> scored;
        if(hs==CUBLAS_STATUS_SUCCESS){
            for(int i=0;i<returned;i++){
                auto runlt=[&](){ return cublasLtMatmul(lt,op,&alpha,dW,Ad,dX,Bd,&beta,dY,Cd,dY,Cd,&results[i].algo,ws,WS,nullptr); };
                if(runlt()!=CUBLAS_STATUS_SUCCESS){ cudaGetLastError(); continue; }
                CK(cudaDeviceSynchronize());
                std::vector<double> tt;
                for(int r=0;r<10;r++){
                    double t=now(); runlt(); CK(cudaDeviceSynchronize()); tt.push_back(now()-t);
                }
                scored.push_back({i,med(tt)});
            }
        }
        std::sort(scored.begin(),scored.end(),[](const Scored& a,const Scored& b){return a.ms<b.ms;});
        printf("M=%d N=%d K=%d: SGEMM %.3f ms (%.0f GF) | Lt returned=%d\n", M,N,K, best_sg*1e3, flops/best_sg/1e9, returned);
        for(size_t i=0;i<std::min<size_t>(scored.size(),5);i++)
            printf("  Lt algo#%d %.3f ms (%.0f GF, x%.3f vs SGEMM)\n", scored[i].idx, scored[i].ms*1e3, flops/scored[i].ms/1e9, scored[i].ms/best_sg);
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(Ad); cublasLtMatrixLayoutDestroy(Bd); cublasLtMatrixLayoutDestroy(Cd);
        cublasLtMatmulDescDestroy(op);
        CK(cudaFree(dW)); CK(cudaFree(dX)); CK(cudaFree(dY));
    }
    CK(cudaFree(ws));
    cublasLtDestroy(lt);
    cublasDestroy(blas);
    return 0;
}
