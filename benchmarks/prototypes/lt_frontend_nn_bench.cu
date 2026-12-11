#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){printf("cuda err line %d: %s\n",__LINE__,cudaGetErrorString(e));exit(1);}}while(0)

struct LtArm {
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t Ad,Bd,Cd;
    cublasLtMatmulAlgo_t algo;
    void destroy(){ if(op){cublasLtMatrixLayoutDestroy(Ad); cublasLtMatrixLayoutDestroy(Bd); cublasLtMatrixLayoutDestroy(Cd); cublasLtMatmulDescDestroy(op);} }
};

static void make_desc(cublasLtMatmulDesc_t& op, int transA, int Ad0, int Ad1, int ldA, int Bd0, int Bd1, int ldB, int Cd0, int Cd1, int ldC,
                      cublasLtMatrixLayout_t& Ad, cublasLtMatrixLayout_t& Bd, cublasLtMatrixLayout_t& Cd){
    cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F);
    cublasOperation_t ta = transA?CUBLAS_OP_T:CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta));
    cublasLtMatrixLayoutCreate(&Ad,CUDA_R_32F,Ad0,Ad1,ldA);
    cublasLtMatrixLayoutCreate(&Bd,CUDA_R_32F,Bd0,Bd1,ldB);
    cublasLtMatrixLayoutCreate(&Cd,CUDA_R_32F,Cd0,Cd1,ldC);
}

static double pick_best(cublasLtHandle_t lt, LtArm& arm, const float* W, const float* X, float* Y,
                        int M,int N,int K, void* ws, size_t wssz){
    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    size_t wb=wssz;
    cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wb,sizeof(wb));
    cublasLtMatmulHeuristicResult_t results[16];
    int returned=0;
    cublasLtMatmulAlgoGetHeuristic(lt,arm.op,arm.Ad,arm.Bd,arm.Cd,arm.Cd,pref,16,results,&returned);
    cublasLtMatmulPreferenceDestroy(pref);
    float alpha=1.f,beta=0.f;
    double bestms=1e30;
    for(int i=0;i<returned;i++){
        auto run=[&](){ return cublasLtMatmul(lt,arm.op,&alpha,W,arm.Ad,X,arm.Bd,&beta,Y,arm.Cd,Y,arm.Cd,&results[i].algo,ws,wssz,nullptr); };
        if(run()!=CUBLAS_STATUS_SUCCESS){ cudaGetLastError(); continue; }
        CK(cudaDeviceSynchronize());
        std::vector<double> tt;
        for(int r=0;r<7;r++){ double t=now(); run(); CK(cudaDeviceSynchronize()); tt.push_back(now()-t); }
        std::sort(tt.begin(),tt.end());
        double med=tt[tt.size()/2];
        if(med<bestms){bestms=med;arm.algo=results[i].algo;}
    }
    return bestms;
}

int main(){
    cublasHandle_t blas; if(cublasCreate(&blas)!=CUBLAS_STATUS_SUCCESS) return 1;
    cublasLtHandle_t lt; if(cublasLtCreate(&lt)!=CUBLAS_STATUS_SUCCESS) return 1;
    void* ws=nullptr; const size_t WS=64ull<<20; CK(cudaMalloc(&ws,WS));
    {
        float* wa=nullptr; CK(cudaMalloc(&wa,256ull<<20)); CK(cudaMemset(wa,3,256ull<<20));
        double t0=now();
        while(now()-t0<10.0){ CK(cudaMemsetAsync(wa,3,256ull<<20,nullptr)); }
        CK(cudaDeviceSynchronize()); CK(cudaFree(wa));
    }
    struct Shape{int M,N,K;};
    for(auto s : {Shape{80640,256,9}, Shape{20160,256,256}, Shape{5040,512,256}, Shape{315,768,768}}){
        int M=s.M,N=s.N,K=s.K;
        float *dW,*dWt,*dX,*dY;
        CK(cudaMalloc(&dW,(size_t)N*K*4)); CK(cudaMalloc(&dWt,(size_t)N*K*4));
        CK(cudaMalloc(&dX,(size_t)M*K*4)); CK(cudaMalloc(&dY,(size_t)M*N*4));
        std::vector<float> W((size_t)N*K), Xh((size_t)M*K);
        for(size_t i=0;i<W.size();i++) W[i]=sinf(i*0.001f)*0.05f;
        for(size_t i=0;i<Xh.size();i++) Xh[i]=sinf(i*0.0013f)*2.f;
        CK(cudaMemcpy(dW,W.data(),W.size()*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dX,Xh.data(),Xh.size()*4,cudaMemcpyHostToDevice));
        std::vector<float> Wt((size_t)N*K);
        for(int n=0;n<N;n++) for(int k=0;k<K;k++) Wt[(size_t)k*N+n]=W[(size_t)n*K+k];
        CK(cudaMemcpy(dWt,Wt.data(),Wt.size()*4,cudaMemcpyHostToDevice));

        LtArm armTN, armNN;
        // TN: A=W col [K,N] opT ld=K ; B=X col [K,M] ld=K ; C [N,M] ld=N
        make_desc(armTN.op,1, K,N,K, K,M,K, N,M,N, armTN.Ad,armTN.Bd,armTN.Cd);
        // NN: A=Wt col [N,K] opN ld=N ; B=X col [K,M] ld=K ; C [N,M] ld=N
        make_desc(armNN.op,0, N,K,N, K,M,K, N,M,N, armNN.Ad,armNN.Bd,armNN.Cd);
        double pt_tn = pick_best(lt,armTN,dW,dX,dY,M,N,K,ws,WS);
        double pt_nn = pick_best(lt,armNN,dWt,dX,dY,M,N,K,ws,WS);

        float alpha=1.f,beta=0.f;
        auto run_tn=[&](){ return cublasLtMatmul(lt,armTN.op,&alpha,dW,armTN.Ad,dX,armTN.Bd,&beta,dY,armTN.Cd,dY,armTN.Cd,&armTN.algo,ws,WS,nullptr); };
        auto run_nn=[&](){ return cublasLtMatmul(lt,armNN.op,&alpha,dWt,armNN.Ad,dX,armNN.Bd,&beta,dY,armNN.Cd,dY,armNN.Cd,&armNN.algo,ws,WS,nullptr); };
        auto run_sg=[&](){ return cublasSgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,N,M,K,&alpha,dW,K,dX,K,&beta,dY,N); };
        // correctness NN vs SGEMM
        run_sg(); CK(cudaDeviceSynchronize());
        std::vector<float> href((size_t)M*N), hgot((size_t)M*N);
        CK(cudaMemcpy(href.data(),dY,href.size()*4,cudaMemcpyDeviceToHost));
        run_nn(); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(hgot.data(),dY,hgot.size()*4,cudaMemcpyDeviceToHost));
        double mx=0; for(size_t i=0;i<href.size();i++) mx=std::max(mx,(double)fabsf(hgot[i]-href[i]));
        auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
        std::vector<double> ttn,tnn,tsg;
        const int REPS=27;
        for(int r=0;r<REPS;r++){
            int ord=r%3;
            for(int step=0;step<3;step++){
                int which=(ord+step)%3;
                double t=now();
                if(which==0){ run_tn(); CK(cudaDeviceSynchronize()); ttn.push_back(now()-t); }
                else if(which==1){ run_nn(); CK(cudaDeviceSynchronize()); tnn.push_back(now()-t); }
                else { run_sg(); CK(cudaDeviceSynchronize()); tsg.push_back(now()-t); }
            }
        }
        double flops=2.0*M*N*K;
        printf("M=%d N=%d K=%d: TN %.3f ms (%.0f GF) | NN %.3f (%.0f GF, x%.3f vs TN) | SGEMM %.3f (%.0f GF) | maxdiff NN %.3g (pick TN %.0f GF NN %.0f GF)\n",
               M,N,K, med(ttn)*1e3, flops/med(ttn)/1e9, med(tnn)*1e3, flops/med(tnn)/1e9, med(tnn)/med(ttn),
               med(tsg)*1e3, flops/med(tsg)/1e9, mx, flops/pt_tn/1e9, flops/pt_nn/1e9);
        armTN.destroy(); armNN.destroy();
        CK(cudaFree(dW)); CK(cudaFree(dWt)); CK(cudaFree(dX)); CK(cudaFree(dY));
    }
    CK(cudaFree(ws));
    cublasLtDestroy(lt);
    cublasDestroy(blas);
    return 0;
}
