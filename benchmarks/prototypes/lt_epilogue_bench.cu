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

__global__ void bias_add_rows(float* x, const float* b, std::size_t n, int cols) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] += b[i % cols];
}
__global__ void silu_gateup(float* gu, std::size_t total, int gate_cols) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % gate_cols);
    const std::size_t base = (idx / gate_cols) * (2 * gate_cols);
    const float g = gu[base + c];
    gu[base + c] = g / (1.0f + expf(-g)) * gu[base + gate_cols + c];
}

struct LtCtx {
    cublasLtHandle_t lt;
    void* ws; size_t wssz;
    cublasLtMatmulAlgo_t algo;
    bool have=false;
};

static void lt_run(LtCtx& ctx, cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t Ad, cublasLtMatrixLayout_t Bd,
                   cublasLtMatrixLayout_t Cd, const float* W, const float* X, float* Y, float alpha, float beta, bool bias_epi, const float* bias){
    (void)bias_epi; (void)bias;
    auto st = cublasLtMatmul(ctx.lt,op,&alpha,W,Ad,X,Bd,&beta,Y,Cd,Y,Cd,&ctx.algo,ctx.ws,ctx.wssz,nullptr);
    if(st!=CUBLAS_STATUS_SUCCESS){ printf("ltmatmul fail %d\n",(int)st); exit(1); }
}

static void lt_pick_best(LtCtx& ctx, cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t Ad, cublasLtMatrixLayout_t Bd,
                         cublasLtMatrixLayout_t Cd, const float* W, const float* X, float* Y, int M,int N,int K, bool bias_epi, const float* bias){
    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    size_t wb=ctx.wssz;
    cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wb,sizeof(wb));
    cublasLtMatmulHeuristicResult_t results[16];
    int returned=0;
    cublasLtMatmulAlgoGetHeuristic(ctx.lt,op,Ad,Bd,Cd,Cd,pref,16,results,&returned);
    cublasLtMatmulPreferenceDestroy(pref);
    float alpha=1.f,beta=0.f;
    double bestms=1e30; int besti=0;
    for(int i=0;i<returned;i++){
        auto run=[&](){ return cublasLtMatmul(ctx.lt,op,&alpha,W,Ad,X,Bd,&beta,Y,Cd,Y,Cd,&results[i].algo,ctx.ws,ctx.wssz,nullptr); };
        if(run()!=CUBLAS_STATUS_SUCCESS){ cudaGetLastError(); continue; }
        CK(cudaDeviceSynchronize());
        double t=now(); run(); CK(cudaDeviceSynchronize());
        double d=now()-t;
        if(d<bestms){bestms=d;besti=i;}
    }
    ctx.algo=results[besti].algo; ctx.have=true;
    (void)bias_epi; (void)bias; (void)M;(void)N;(void)K;
}

int main(){
    cublasHandle_t blas; if(cublasCreate(&blas)!=CUBLAS_STATUS_SUCCESS) return 1;
    cublasLtHandle_t lt; if(cublasLtCreate(&lt)!=CUBLAS_STATUS_SUCCESS) return 1;
    void* ws=nullptr; const size_t WS=64ull<<20; CK(cudaMalloc(&ws,WS));
    const int M=313, Ng=1152, GU=2*Ng, K=768;
    float *dWf,*dX,*dGU,*dBiasF,*dBiasD,*dDownW,*dDownOut;
    CK(cudaMalloc(&dWf,(size_t)GU*K*4)); CK(cudaMalloc(&dDownW,(size_t)Ng*K*4));
    CK(cudaMalloc(&dX,(size_t)M*K*4)); CK(cudaMalloc(&dGU,(size_t)M*GU*4));
    CK(cudaMalloc(&dBiasF,(size_t)GU*4)); CK(cudaMalloc(&dBiasD,(size_t)Ng*4));
    CK(cudaMalloc(&dDownOut,(size_t)M*Ng*4));
    CK(cudaMemset(dWf,1,(size_t)GU*K*4)); CK(cudaMemset(dDownW,2,(size_t)Ng*K*4));
    CK(cudaMemset(dX,2,(size_t)M*K*4)); CK(cudaMemset(dBiasF,1,(size_t)GU*4)); CK(cudaMemset(dBiasD,1,(size_t)Ng*4));
    float* dAct = dX; // down input = gateup output gate half (stride GU) -- use separate buffer for bench simplicity
    float* dActD; CK(cudaMalloc(&dActD,(size_t)M*Ng*4)); CK(cudaMemset(dActD,3,(size_t)M*Ng*4));
    (void)dAct;

    auto make_op = [&](bool bias_epi, const float* bias, cublasLtMatmulDesc_t& op, cublasLtMatrixLayout_t& Ad, cublasLtMatrixLayout_t& Bd, cublasLtMatrixLayout_t& Cd, int NN,int KK){
        cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F);
        cublasOperation_t ta=CUBLAS_OP_T;
        cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta));
        if(bias_epi){
            uint32_t epi = CUBLASLT_EPILOGUE_BIAS;
            cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_EPILOGUE,&epi,sizeof(epi));
            cublasDataType_t bt = CUDA_R_32F;
            cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,&bt,sizeof(bt));
            cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_BIAS_POINTER,&bias,sizeof(bias));
        }
        cublasLtMatrixLayoutCreate(&Ad,CUDA_R_32F,KK,NN,KK);
        cublasLtMatrixLayoutCreate(&Bd,CUDA_R_32F,KK,M,KK);
        cublasLtMatrixLayoutCreate(&Cd,CUDA_R_32F,NN,M,NN);
    };
    auto destroy_op = [&](cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t Ad, cublasLtMatrixLayout_t Bd, cublasLtMatrixLayout_t Cd){
        cublasLtMatrixLayoutDestroy(Ad); cublasLtMatrixLayoutDestroy(Bd); cublasLtMatrixLayoutDestroy(Cd);
        cublasLtMatmulDescDestroy(op);
    };

    LtCtx ctx{lt,ws,WS,{}};
    // gateup: A=current (Lt plain + bias kernel + silu kernel), B=Lt+Bias epi + silu kernel
    cublasLtMatmulDesc_t opA,opB; cublasLtMatrixLayout_t AdA,BdA,CdA, AdB,BdB,CdB;
    make_op(false,nullptr,opA,AdA,BdA,CdA,GU,K);
    make_op(true,dBiasF,opB,AdB,BdB,CdB,GU,K);
    LtCtx ctxA=ctx, ctxB=ctx;
    lt_pick_best(ctxA,opA,AdA,BdA,CdA,dWf,dX,dGU,M,GU,K,false,nullptr);
    lt_pick_best(ctxB,opB,AdB,BdB,CdB,dWf,dX,dGU,M,GU,K,true,dBiasF);
    auto runA=[&](){
        lt_run(ctxA,opA,AdA,BdA,CdA,dWf,dX,dGU,1.f,0.f,false,nullptr);
        size_t tot=(size_t)M*GU; bias_add_rows<<<(tot+255)/256,256>>>(dGU,dBiasF,tot,GU);
        size_t tot2=(size_t)M*Ng; silu_gateup<<<(tot2+255)/256,256>>>(dGU,tot2,Ng);
    };
    auto runB=[&](){
        lt_run(ctxB,opB,AdB,BdB,CdB,dWf,dX,dGU,1.f,0.f,true,dBiasF);
        size_t tot2=(size_t)M*Ng; silu_gateup<<<(tot2+255)/256,256>>>(dGU,tot2,Ng);
    };
    // down: A=Lt plain, B=Lt+Bias epi (bias already in epilogue, no extra kernel)
    cublasLtMatmulDesc_t opDA,opDB; cublasLtMatrixLayout_t AdDA,BdDA,CdDA, AdDB,BdDB,CdDB;
    make_op(false,nullptr,opDA,AdDA,BdDA,CdDA,768,1152);
    make_op(true,dBiasD,opDB,AdDB,BdDB,CdDB,768,1152);
    LtCtx ctxDA=ctx, ctxDB=ctx;
    // down GEMM: W [Ng][K] (Ng=1152 out, K=768 in) -- make_op(NN=Ng,KK=K) layouts Ad KxNg ✓ Bd KxM ✓
    lt_pick_best(ctxDA,opDA,AdDA,BdDA,CdDA,dDownW,dActD,dDownOut,M,768,1152,false,nullptr);
    lt_pick_best(ctxDB,opDB,AdDB,BdDB,CdDB,dDownW,dActD,dDownOut,M,768,1152,true,dBiasD);
    auto runDA=[&](){ lt_run(ctxDA,opDA,AdDA,BdDA,CdDA,dDownW,dActD,dDownOut,1.f,0.f,false,nullptr); };
    auto runDB=[&](){ lt_run(ctxDB,opDB,AdDB,BdDB,CdDB,dDownW,dActD,dDownOut,1.f,0.f,true,dBiasD); };

    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    std::vector<double> tA,tB,tDA,tDB;
    const int REPS=27;
    for(int r=0;r<REPS;r++){
        int ord=r%4;
        for(int step=0;step<4;step++){
            int which=(ord+step)%4;
            double t=now();
            if(which==0){ runA(); CK(cudaDeviceSynchronize()); tA.push_back(now()-t); }
            else if(which==1){ runB(); CK(cudaDeviceSynchronize()); tB.push_back(now()-t); }
            else if(which==2){ runDA(); CK(cudaDeviceSynchronize()); tDA.push_back(now()-t); }
            else { runDB(); CK(cudaDeviceSynchronize()); tDB.push_back(now()-t); }
        }
    }
    printf("gateup segment (313x%dx%d +bias+silu): current %.3f ms | LtBiasEpi %.3f ms (x%.3f)\n",
           GU,K, med(tA)*1e3, med(tB)*1e3, med(tB)/med(tA));
    printf("down segment (313x768x1152): Lt plain %.3f ms | LtBiasEpi %.3f ms (x%.3f)\n", med(tDA)*1e3, med(tDB)*1e3, med(tDB)/med(tDA));
    return 0;
}
