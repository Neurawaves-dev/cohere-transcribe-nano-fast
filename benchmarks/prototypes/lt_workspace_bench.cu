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
#define CKB(x) do{auto e=(x);if(e!=CUBLAS_STATUS_SUCCESS){printf("cublas err line %d: %d\n",__LINE__,(int)e);exit(1);}}while(0)

struct LtArm {
    cublasLtMatmulDesc_t op=nullptr;
    cublasLtMatrixLayout_t Ad=nullptr,Bd=nullptr,Cd=nullptr;
    cublasLtMatmulAlgo_t algo{};
    void destroy(){ if(op){cublasLtMatrixLayoutDestroy(Ad); cublasLtMatrixLayoutDestroy(Bd); cublasLtMatrixLayoutDestroy(Cd); cublasLtMatmulDescDestroy(op);} }
};

static void make_nn_desc(cublasLtMatmulDesc_t& op, int M,int N,int K,
                         cublasLtMatrixLayout_t& Ad, cublasLtMatrixLayout_t& Bd, cublasLtMatrixLayout_t& Cd){
    cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F);
    cublasOperation_t ta=CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta));
    cublasLtMatrixLayoutCreate(&Ad,CUDA_R_32F,N,K,N);
    cublasLtMatrixLayoutCreate(&Bd,CUDA_R_32F,K,M,K);
    cublasLtMatrixLayoutCreate(&Cd,CUDA_R_32F,N,M,N);
}

// Timed selection under a workspace preference. pref_ws==0 means no preference
// attribute (current runtime behavior); run buffer size is buf_sz.
static double pick_best_ws(cublasLtHandle_t lt, LtArm& arm, const float* W, const float* X, float* Y,
                           void* ws, std::size_t buf_sz, std::size_t pref_ws, int* nret){
    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    if (pref_ws>0) cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&pref_ws,sizeof(pref_ws));
    cublasLtMatmulHeuristicResult_t results[16];
    int returned=0;
    auto hs=cublasLtMatmulAlgoGetHeuristic(lt,arm.op,arm.Ad,arm.Bd,arm.Cd,arm.Cd,pref,16,results,&returned);
    cublasLtMatmulPreferenceDestroy(pref);
    *nret=returned;
    if(hs!=CUBLAS_STATUS_SUCCESS||returned==0) return 1e30;
    float alpha=1.f,beta=0.f;
    double bestms=1e30;
    for(int i=0;i<returned;i++){
        auto run=[&](){ return cublasLtMatmul(lt,arm.op,&alpha,W,arm.Ad,X,arm.Bd,&beta,Y,arm.Cd,Y,arm.Cd,&results[i].algo,ws,buf_sz,nullptr); };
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
    setvbuf(stdout,nullptr,_IOLBF,0);
    cublasHandle_t blas; CKB(cublasCreate(&blas));
    cublasLtHandle_t lt; if(cublasLtCreate(&lt)!=CUBLAS_STATUS_SUCCESS) return 1;
    const std::size_t WSMAX = 128ull<<20;
    void* ws=nullptr; CK(cudaMalloc(&ws,WSMAX));
    // sustained warmup
    {
        float* wa=nullptr; CK(cudaMalloc(&wa,256ull<<20)); CK(cudaMemset(wa,3,256ull<<20));
        double t0=now();
        while(now()-t0<10.0){ CK(cudaMemsetAsync(wa,3,256ull<<20,nullptr)); CK(cudaDeviceSynchronize()); }
        CK(cudaFree(wa));
    }
    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    const std::size_t pref_sizes[3] = {0, 32ull<<20, 128ull<<20};
    const std::size_t buf_sizes[3]  = {8ull<<20, 32ull<<20, 128ull<<20};
    const char* vnames[3] = {"base(pref=none,ws8M)", "pref32M", "pref128M"};
    struct Shape{int M,N,K;};
    for(auto s : {Shape{315,4608,768}, Shape{315,768,2304}, Shape{315,768,768}, Shape{313,3072,768}}){
        int M=s.M,N=s.N,K=s.K;
        float *dW,*dX,*dY;
        CK(cudaMalloc(&dW,(size_t)N*K*4)); CK(cudaMalloc(&dX,(size_t)M*K*4)); CK(cudaMalloc(&dY,(size_t)M*N*4));
        std::vector<float> Wt((size_t)N*K), Xh((size_t)M*K);
        for(size_t i=0;i<Wt.size();i++) Wt[i]=sinf(i*0.001f)*0.05f;
        for(size_t i=0;i<Xh.size();i++) Xh[i]=sinf(i*0.0013f)*2.f;
        CK(cudaMemcpy(dW,Wt.data(),Wt.size()*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dX,Xh.data(),Xh.size()*4,cudaMemcpyHostToDevice));
        LtArm arms[3];
        double pms[3]; int nret[3]={0,0,0};
        for(int v=0;v<3;v++){
            make_nn_desc(arms[v].op,M,N,K,arms[v].Ad,arms[v].Bd,arms[v].Cd);
            pms[v]=pick_best_ws(lt,arms[v],dW,dX,dY,ws,buf_sizes[v],pref_sizes[v],&nret[v]);
        }
        CK(cudaDeviceSynchronize());
        const double flops=2.0*M*N*K;
        // correctness vs SGEMM NN for each variant best algo
        float alpha=1.f,beta=0.f;
        CKB(cublasSgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,N,M,K,&alpha,dW,N,dX,K,&beta,dY,N));
        CK(cudaDeviceSynchronize());
        std::vector<float> href((size_t)M*N);
        CK(cudaMemcpy(href.data(),dY,href.size()*4,cudaMemcpyDeviceToHost));
        for(int v=0;v<3;v++){
            auto st=cublasLtMatmul(lt,arms[v].op,&alpha,dW,arms[v].Ad,dX,arms[v].Bd,&beta,dY,arms[v].Cd,dY,arms[v].Cd,&arms[v].algo,ws,buf_sizes[v],nullptr);
            if(st!=CUBLAS_STATUS_SUCCESS){ printf("  %s M=%d N=%d K=%d RUN FAIL %d\n",vnames[v],M,N,K,(int)st); continue; }
            CK(cudaDeviceSynchronize());
            std::vector<float> hg((size_t)M*N);
            CK(cudaMemcpy(hg.data(),dY,hg.size()*4,cudaMemcpyDeviceToHost));
            double mx=0; for(size_t i=0;i<href.size();i++) mx=std::max(mx,(double)fabsf(hg[i]-href[i]));
            printf("  %s M=%d N=%d K=%d pick %.3f ms (%.0f GF) returned=%d maxdiff %.3g\n",
                   vnames[v],M,N,K,pms[v]*1e3,flops/pms[v]/1e9,nret[v],mx);
        }
        // interleaved final timing of the three best algos
        std::vector<double> tv[3];
        const int REPS=27;
        for(int r=0;r<REPS;r++){
            int ord=r%3;
            for(int step=0;step<3;step++){
                int v=(ord+step)%3;
                double t=now();
                auto st=cublasLtMatmul(lt,arms[v].op,&alpha,dW,arms[v].Ad,dX,arms[v].Bd,&beta,dY,arms[v].Cd,dY,arms[v].Cd,&arms[v].algo,ws,buf_sizes[v],nullptr);
                if(st!=CUBLAS_STATUS_SUCCESS){ cudaGetLastError(); continue; }
                CK(cudaDeviceSynchronize());
                tv[v].push_back(now()-t);
            }
        }
        printf("M=%d N=%d K=%d interleaved: base %.3f ms (%.0f GF) | pref32 %.3f (x%.3f) | pref128 %.3f (x%.3f)\n",
               M,N,K, med(tv[0])*1e3, flops/med(tv[0])/1e9,
               med(tv[1])*1e3, med(tv[1])/med(tv[0]), med(tv[2])*1e3, med(tv[2])/med(tv[0]));
        for(int v=0;v<3;v++) arms[v].destroy();
        CK(cudaFree(dW)); CK(cudaFree(dX)); CK(cudaFree(dY));
    }
    CK(cudaFree(ws));
    cublasLtDestroy(lt);
    cublasDestroy(blas);
    return 0;
}
