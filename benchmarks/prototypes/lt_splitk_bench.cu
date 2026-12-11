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

// NN layout desc for a K-slice: A col [N,Ks] ld=N (pointer offset k0), B col [Ks,M] ld=Kfull (offset k0)
static void make_nn_desc_sub(cublasLtMatmulDesc_t& op, int M,int N,int Ks,int Kfull,
                             cublasLtMatrixLayout_t& Ad, cublasLtMatrixLayout_t& Bd, cublasLtMatrixLayout_t& Cd){
    cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F);
    cublasOperation_t ta=CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta));
    cublasLtMatrixLayoutCreate(&Ad,CUDA_R_32F,N,Ks,N);
    cublasLtMatrixLayoutCreate(&Bd,CUDA_R_32F,Ks,M,Kfull);
    cublasLtMatrixLayoutCreate(&Cd,CUDA_R_32F,N,M,N);
}

static double pick_best(cublasLtHandle_t lt, LtArm& arm, const float* W, const float* X, float* Y,
                        void* ws, std::size_t buf_sz, int* nret){
    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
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
    void* ws=nullptr; const std::size_t WS=8ull<<20; CK(cudaMalloc(&ws,WS));
    {
        float* wa=nullptr; CK(cudaMalloc(&wa,256ull<<20)); CK(cudaMemset(wa,3,256ull<<20));
        double t0=now();
        while(now()-t0<10.0){ CK(cudaMemsetAsync(wa,3,256ull<<20,nullptr)); CK(cudaDeviceSynchronize()); }
        CK(cudaFree(wa));
    }
    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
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
        const double flops=2.0*M*N*K;
        float alpha=1.f,beta0=0.f,beta1=1.f;
        // arms: 0=full, 1=split2, 2=split3
        LtArm arms[3];
        int splits[3]={1,2,3};
        double pms[3];
        for(int v=0;v<3;v++){
            int Ks = K / splits[v];
            make_nn_desc_sub(arms[v].op,M,N,Ks,K,arms[v].Ad,arms[v].Bd,arms[v].Cd);
            int nret=0;
            pms[v]=pick_best(lt,arms[v],dW,dX,dY,ws,WS,&nret);
            printf("  pick M=%d N=%d K=%d split%d (Ks=%d): %.3f ms/pass (%.0f GF eff) returned=%d\n",
                   M,N,K,splits[v],Ks,pms[v]*1e3, flops/(pms[v]*splits[v])/1e9, nret);
        }
        auto run_arm=[&](int v){
            int sp=splits[v]; int Ks=K/sp;
            for(int p=0;p<sp;p++){
                const float* Wp = dW + (size_t)p*Ks*N;
                const float* Xp = dX + (size_t)p*Ks;
                const float beta = (p==0)? beta0 : beta1;
                cublasLtMatmul(lt,arms[v].op,&alpha,Wp,arms[v].Ad,Xp,arms[v].Bd,&beta,dY,arms[v].Cd,dY,arms[v].Cd,&arms[v].algo,ws,WS,nullptr);
            }
        };
        // correctness vs SGEMM NN
        CKB(cublasSgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,N,M,K,&alpha,dW,N,dX,K,&beta0,dY,N));
        CK(cudaDeviceSynchronize());
        std::vector<float> href((size_t)M*N);
        CK(cudaMemcpy(href.data(),dY,href.size()*4,cudaMemcpyDeviceToHost));
        for(int v=0;v<3;v++){
            run_arm(v); CK(cudaDeviceSynchronize());
            std::vector<float> hg((size_t)M*N);
            CK(cudaMemcpy(hg.data(),dY,hg.size()*4,cudaMemcpyDeviceToHost));
            double mx=0,sref=0;
            for(size_t i=0;i<href.size();i++){ mx=std::max(mx,(double)fabsf(hg[i]-href[i])); sref+=(double)href[i]*href[i]; }
            double rel=0; for(size_t i=0;i<href.size();i++){ double d=hg[i]-href[i]; rel+=d*d; }
            printf("  acc split%d: maxdiff %.3g relRMS %.3g\n", splits[v], mx, std::sqrt(rel/std::max(sref,1e-300)));
        }
        std::vector<double> tv[3];
        const int REPS=27;
        for(int r=0;r<REPS;r++){
            int ord=r%3;
            for(int step=0;step<3;step++){
                int v=(ord+step)%3;
                double t=now();
                run_arm(v);
                CK(cudaDeviceSynchronize());
                tv[v].push_back(now()-t);
            }
        }
        printf("M=%d N=%d K=%d interleaved: full %.3f ms (%.0f GF) | split2 %.3f (x%.3f) | split3 %.3f (x%.3f)\n",
               M,N,K, med(tv[0])*1e3, flops/med(tv[0])/1e9, med(tv[1])*1e3, med(tv[1])/med(tv[0]), med(tv[2])*1e3, med(tv[2])/med(tv[0]));
        for(int v=0;v<3;v++) arms[v].destroy();
        CK(cudaFree(dW)); CK(cudaFree(dX)); CK(cudaFree(dY));
    }
    CK(cudaFree(ws));
    cublasLtDestroy(lt);
    cublasDestroy(blas);
    return 0;
}
