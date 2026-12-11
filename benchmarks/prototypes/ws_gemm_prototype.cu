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

// Warp-specialized SGEMM for Y[M][N] = A[M][K] * W^T, W packed [nblock128][kblock8][8][128].
// CTA tile 128x128, BK=8, 3 smem stages. Warp 0 = producer, warps 1..8 = consumers (4 row-warps x 2 col-warps of 32x64).
constexpr int BM=128, BN=128, BK=8, STAGES=3;
__global__ void __launch_bounds__(288) gemm_ws(const float* __restrict__ A,
                                               const float* __restrict__ Bp,
                                               float* __restrict__ Y,
                                               int M, int N, int K){
    __shared__ float As[STAGES][BM][BK+4];
    __shared__ float Bs[STAGES][BK][BN+4];
    __shared__ volatile int full_flag[STAGES];
    __shared__ volatile int empty_cnt[STAGES];
    const int tid = threadIdx.x;
    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    const int warp = tid / 32;
    const int lane = tid % 32;
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) { full_flag[s] = 0; empty_cnt[s] = 0; }
    }
    __syncthreads();

    if (warp == 0) {
        // Producer warp: load tiles into stage ring.
        const float* srcB_base = Bp + ((size_t)(bn/BN) * (K/BK)) * (BK*BN);
        for (int kb = 0, stage = 0; kb < K; kb += BK, stage = (stage + 1) % STAGES) {
            // wait until stage empty: consumers signal via empty_cnt reaching cycle count
            const int cycle = kb / (BK * STAGES);
            if (cycle > 0 || kb >= BK*STAGES) {
                if (lane == 0) {
                    while (empty_cnt[stage] < cycle * 8) { }
                }
                __syncwarp();
            }
            // A tile 128x8: 256 float4 loads by 32 lanes = 8 iters (2D: rows 0..127, col4 0..1)
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                int idx = lane + it * 32;            // 0..255 float4 index over (BM*BK/4)=256
                int row = idx / (BK/4);
                int col4 = idx % (BK/4);
                int gm = bm + row;
                float4 v = make_float4(0.f,0.f,0.f,0.f);
                if (gm < M) v = *reinterpret_cast<const float4*>(A + (size_t)gm*K + kb + col4*4);
                *reinterpret_cast<float4*>(&As[stage][row][col4*4]) = v;
            }
            // B tile 8x128: 256 float4 loads
            const float* srcB = srcB_base + (size_t)(kb/BK) * (BK*BN);
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                int idx = lane + it * 32;            // 0..255 float4 over (BK*BN/4)=256
                int row = idx / (BN/4);
                int col4 = idx % (BN/4);
                *reinterpret_cast<float4*>(&Bs[stage][row][col4*4]) =
                    *reinterpret_cast<const float4*>(srcB + row*BN + col4*4);
            }
            __threadfence_block();
            __syncwarp();
            if (lane == 0) full_flag[stage] = cycle + 1;
        }
        return;
    }

    // Consumer warps 1..8: warpRow = (warp-1)/2 (0..3), warpCol=(warp-1)%2 (0..1); warp tile 32x64.
    const int cw = warp - 1;
    const int warpRow = cw / 2;
    const int warpCol = cw % 2;
    const int trow = warpRow * 32 + (lane / 8) * 8;
    const int tcol = warpCol * 64 + (lane % 8) * 8;
    float acc[8][8];
    #pragma unroll
    for(int i=0;i<8;i++) for(int j=0;j<8;j++) acc[i][j]=0.f;

    for (int kb = 0, stage = 0; kb < K; kb += BK, stage = (stage + 1) % STAGES) {
        const int cycle = kb / (BK * STAGES);
        if (lane == 0) {
            while (full_flag[stage] < cycle + 1) { }
        }
        __syncwarp();
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float av[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) av[i] = As[stage][trow + i][kk];
            #pragma unroll
            for (int j4 = 0; j4 < 2; ++j4) {
                float4 bv = *reinterpret_cast<const float4*>(&Bs[stage][kk][tcol + j4*4]);
                const float bvals[4] = {bv.x, bv.y, bv.z, bv.w};
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float b = bvals[u];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[i][j4*4+u] = fmaf(av[i], b, acc[i][j4*4+u]);
                }
            }
        }
        __threadfence_block();
        __syncwarp();
        if (lane == 0) atomicAdd((int*)&empty_cnt[stage], 1);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int gm = bm + trow + i;
        if (gm >= M) continue;
        float4 v0 = make_float4(acc[i][0],acc[i][1],acc[i][2],acc[i][3]);
        float4 v1 = make_float4(acc[i][4],acc[i][5],acc[i][6],acc[i][7]);
        *reinterpret_cast<float4*>(Y + (size_t)gm*N + bn + tcol) = v0;
        *reinterpret_cast<float4*>(Y + (size_t)gm*N + bn + tcol + 4) = v1;
    }
}

static void run_lt_best(cublasLtHandle_t lt, const float* dW, const float* dX, float* dY,
                        int M, int N, int K, void* ws, size_t wssz){
    cublasLtMatmulDesc_t op;
    cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F);
    cublasOperation_t ta=CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta));
    cublasLtMatrixLayout_t Ad,Bd,Cd;
    cublasLtMatrixLayoutCreate(&Ad,CUDA_R_32F,K,N,K);
    cublasLtMatrixLayoutCreate(&Bd,CUDA_R_32F,K,M,K);
    cublasLtMatrixLayoutCreate(&Cd,CUDA_R_32F,N,M,N);
    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    size_t wb=wssz;
    cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wb,sizeof(wb));
    cublasLtMatmulHeuristicResult_t results[16];
    int returned=0;
    cublasLtMatmulAlgoGetHeuristic(lt,op,Ad,Bd,Cd,Cd,pref,16,results,&returned);
    cublasLtMatmulHeuristicResult_t best=results[0];
    double bestms=1e30;
    float alpha=1.f,beta=0.f;
    for(int i=0;i<returned;i++){
        auto run=[&](){ return cublasLtMatmul(lt,op,&alpha,dW,Ad,dX,Bd,&beta,dY,Cd,dY,Cd,&results[i].algo,ws,wssz,nullptr); };
        if(run()!=CUBLAS_STATUS_SUCCESS){ cudaGetLastError(); continue; }
        cudaDeviceSynchronize();
        double t=now(); run(); cudaDeviceSynchronize();
        double d=now()-t;
        if(d<bestms){bestms=d;best=results[i];}
    }
    cublasLtMatmul(lt,op,&alpha,dW,Ad,dX,Bd,&beta,dY,Cd,dY,Cd,&best.algo,ws,wssz,nullptr);
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(Ad); cublasLtMatrixLayoutDestroy(Bd); cublasLtMatrixLayoutDestroy(Cd);
    cublasLtMatmulDescDestroy(op);
}

int main(){
    cublasHandle_t blas; if(cublasCreate(&blas)!=CUBLAS_STATUS_SUCCESS) return 1;
    cublasLtHandle_t lt; if(cublasLtCreate(&lt)!=CUBLAS_STATUS_SUCCESS) return 1;
    void* ws=nullptr; const size_t WS=64ull<<20; CK(cudaMalloc(&ws,WS));
    struct Shape{int M,N,K;};
    for(auto s : {Shape{313,3072,768}, Shape{313,768,3072}}){
        int M=s.M,N=s.N,K=s.K;
        float *dW,*dX,*dY,*dY2;
        CK(cudaMalloc(&dW,(size_t)N*K*4)); CK(cudaMalloc(&dX,(size_t)M*K*4));
        CK(cudaMalloc(&dY,(size_t)M*N*4)); CK(cudaMalloc(&dY2,(size_t)M*N*4));
        std::vector<float> W((size_t)N*K), Xh((size_t)M*K);
        for(size_t i=0;i<W.size();i++) W[i]=sinf(i*0.001f)*0.05f;
        for(size_t i=0;i<Xh.size();i++) Xh[i]=sinf(i*0.0013f)*2.f;
        CK(cudaMemcpy(dW,W.data(),W.size()*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dX,Xh.data(),Xh.size()*4,cudaMemcpyHostToDevice));
        const int NBn=(N+BN-1)/BN, NBk=(K+BK-1)/BK;
        std::vector<float> packed((size_t)NBn*NBk*BK*BN, 0.f);
        for(int nb=0;nb<NBn;nb++) for(int kb=0;kb<NBk;kb++)
            for(int kk=0;kk<BK;kk++) for(int nn=0;nn<BN;nn++){
                int gn=nb*BN+nn, gk=kb*BK+kk;
                if(gn<N && gk<K) packed[(((size_t)nb*NBk+kb)*BK+kk)*BN+nn]=W[(size_t)gn*K+gk];
            }
        float* dP; CK(cudaMalloc(&dP,packed.size()*4));
        CK(cudaMemcpy(dP,packed.data(),packed.size()*4,cudaMemcpyHostToDevice));
        dim3 grid((M+BM-1)/BM,(N+BN-1)/BN);
        auto run_ws=[&](){ gemm_ws<<<grid,288>>>(dX,dP,dY,M,N,K); };
        float alpha=1.f,beta=0.f;
        // correctness vs SGEMM
        run_ws(); CK(cudaDeviceSynchronize());
        cublasSgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,N,M,K,&alpha,dW,K,dX,K,&beta,dY2,N);
        CK(cudaDeviceSynchronize());
        std::vector<float> h1((size_t)M*N),h2((size_t)M*N);
        CK(cudaMemcpy(h1.data(),dY,h1.size()*4,cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h2.data(),dY2,h2.size()*4,cudaMemcpyDeviceToHost));
        double mx=0; for(size_t i=0;i<h1.size();i++) mx=std::max(mx,(double)fabsf(h1[i]-h2[i]));
        auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
        std::vector<double> tw,ts,tl;
        const int REPS=21;
        for(int r=0;r<REPS;r++){
            int ord=r%3;
            for(int step=0;step<3;step++){
                int which=(ord+step)%3;
                double t=now();
                if(which==0){ run_ws(); CK(cudaDeviceSynchronize()); tw.push_back(now()-t); }
                else if(which==1){ cublasSgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,N,M,K,&alpha,dW,K,dX,K,&beta,dY2,N); CK(cudaDeviceSynchronize()); ts.push_back(now()-t); }
                else { run_lt_best(lt,dW,dX,dY,M,N,K,ws,WS); CK(cudaDeviceSynchronize()); tl.push_back(now()-t); }
            }
        }
        double flops=2.0*M*N*K;
        printf("M=%d N=%d K=%d: WS %.3f ms (%.0f GF) | SGEMM %.3f ms (%.0f GF) | LtBest %.3f ms (%.0f GF) | WS/Lt %.3f | maxdiff %.3g\n",
               M,N,K, med(tw)*1e3, flops/med(tw)/1e9, med(ts)*1e3, flops/med(ts)/1e9, med(tl)*1e3, flops/med(tl)/1e9, med(tw)/med(tl), mx);
        CK(cudaFree(dW)); CK(cudaFree(dX)); CK(cudaFree(dY)); CK(cudaFree(dY2)); CK(cudaFree(dP));
    }
    CK(cudaFree(ws));
    cublasLtDestroy(lt);
    cublasDestroy(blas);
    return 0;
}
