#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <vector>
#include <algorithm>
#include <cstring>
#include <map>
#include <tuple>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){printf("cuda err line %d: %s\n",__LINE__,cudaGetErrorString(e));exit(1);}}while(0)

__device__ __forceinline__ float exp_scal(float x){
    x = fminf(87.0f, fmaxf(-87.0f, x));
    float fx = floorf(__fma_rn(x, 1.44269504088896341f, 0.5f));
    float r = __fma_rn(-fx, 0.693359375f, x);
    r = __fma_rn(-fx, -2.12194440e-4f, r);
    float y = 1.9875691500e-4f;
    y = __fma_rn(y, r, 1.3981999507e-3f);
    y = __fma_rn(y, r, 8.3334519073e-3f);
    y = __fma_rn(y, r, 4.1665795894e-2f);
    y = __fma_rn(y, r, 1.6666665459e-1f);
    y = __fma_rn(y, r, 5.0000001201e-1f);
    const float z = __fmul_rn(r, r);
    y = __fadd_rn(__fma_rn(y, z, r), 1.0f);
    return __fmul_rn(y, ldexpf(1.0f, static_cast<int>(fx)));
}
__device__ __forceinline__ float silu_scal(float x){
    return __fdiv_rn(x, __fadd_rn(1.0f, exp_scal(-x)));
}

// Fused gate+up GEMM with bias+SiLU epilogue.
// A [M][K] row-major FP32. Bg/Bu packed [nblock128][kblock8][8][128] FP32.
// Y [M][Ng] = silu(A*Bg^T + bg) * (A*Bu^T + bu). BM=64 BN=128 BK=8, 256 threads.
constexpr int BM=64, BN=128, BK=8, THREADS=256;
__global__ void __launch_bounds__(THREADS) gemm_gateup_silu(const float* __restrict__ A,
                                                            const float* __restrict__ Bg,
                                                            const float* __restrict__ Bu,
                                                            const float* __restrict__ biasg,
                                                            const float* __restrict__ biasu,
                                                            float* __restrict__ Y,
                                                            int M, int N, int K){
    __shared__ float As[2][BM][BK+4];
    __shared__ float Bgs[2][BK][BN+4];
    __shared__ float Bus[2][BK][BN+4];
    const int tid = threadIdx.x;
    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    const int ty = tid / 16;
    const int tx = tid % 16;
    const int trow = ty * 4;
    const int tcol = tx * 8;
    float accg[4][8], accu[4][8];
    #pragma unroll
    for(int i=0;i<4;i++) for(int j=0;j<8;j++){ accg[i][j]=0.f; accu[i][j]=0.f; }

    auto load_stage = [&](int stage, int kb){
        // A tile 64x8 floats = 128 float4; threads 0..127 load one each
        if (tid < 128) {
            int row = tid / (BK/4);
            int col4 = tid % (BK/4);
            int gm = bm + row;
            float4 v = make_float4(0.f,0.f,0.f,0.f);
            if (gm < M) v = *reinterpret_cast<const float4*>(A + (size_t)gm*K + kb + col4*4);
            *reinterpret_cast<float4*>(&As[stage][row][col4*4]) = v;
        }
        // B tiles 8x128 each = 256 float4; 256 threads -> 1 each per B
        {
            int idx = tid;
            int row = idx / (BN/4);
            int col4 = idx % (BN/4);
            const float* srcG = Bg + (((size_t)(bn/BN)*(K/BK) + kb/BK) * (BK*BN)) + row*BN + col4*4;
            const float* srcU = Bu + (((size_t)(bn/BN)*(K/BK) + kb/BK) * (BK*BN)) + row*BN + col4*4;
            *reinterpret_cast<float4*>(&Bgs[stage][row][col4*4]) = *reinterpret_cast<const float4*>(srcG);
            *reinterpret_cast<float4*>(&Bus[stage][row][col4*4]) = *reinterpret_cast<const float4*>(srcU);
        }
    };

    float af[2][4][4];
    float bfg[2][4][2][4];
    float bfu[2][4][2][4];
    auto load_frags = [&](int buf, int stage, int kk4){
        #pragma unroll
        for(int i=0;i<4;i++){
            float4 v = *reinterpret_cast<const float4*>(&As[stage][trow+i][kk4]);
            af[buf][i][0]=v.x; af[buf][i][1]=v.y; af[buf][i][2]=v.z; af[buf][i][3]=v.w;
        }
        #pragma unroll
        for(int kk=0;kk<4;kk++){
            #pragma unroll
            for(int j4=0;j4<2;j4++){
                float4 vg = *reinterpret_cast<const float4*>(&Bgs[stage][kk4+kk][tcol+j4*4]);
                float4 vu = *reinterpret_cast<const float4*>(&Bus[stage][kk4+kk][tcol+j4*4]);
                bfg[buf][kk][j4][0]=vg.x; bfg[buf][kk][j4][1]=vg.y; bfg[buf][kk][j4][2]=vg.z; bfg[buf][kk][j4][3]=vg.w;
                bfu[buf][kk][j4][0]=vu.x; bfu[buf][kk][j4][1]=vu.y; bfu[buf][kk][j4][2]=vu.z; bfu[buf][kk][j4][3]=vu.w;
            }
        }
    };

    load_stage(0, 0);
    __syncthreads();
    load_frags(0, 0, 0);
    for(int kb=0; kb<K; kb+=BK){
        const int stage = (kb/BK) & 1;
        if(kb + BK < K) load_stage(stage^1, kb+BK);
        #pragma unroll
        for(int kk4=0; kk4<BK; kk4+=4){
            const int cur = (kk4/4) & 1;
            if(kk4+4 < BK) load_frags(cur^1, stage, kk4+4);
            #pragma unroll
            for(int kk=0;kk<4;kk++){
                #pragma unroll
                for(int j4=0;j4<2;j4++){
                    #pragma unroll
                    for(int u=0;u<4;u++){
                        const float bgv = bfg[cur][kk][j4][u];
                        const float buv = bfu[cur][kk][j4][u];
                        #pragma unroll
                        for(int i=0;i<4;i++){
                            accg[i][j4*4+u] = fmaf(af[cur][i][kk], bgv, accg[i][j4*4+u]);
                            accu[i][j4*4+u] = fmaf(af[cur][i][kk], buv, accu[i][j4*4+u]);
                        }
                    }
                }
            }
        }
        __syncthreads();
        if(kb + BK < K) load_frags(0, stage^1, 0);
    }
    // epilogue: bias + silu(gate)*up, store [M][Ng]
    const float* bg_ptr = biasg + bn + tcol;
    const float* bu_ptr = biasu + bn + tcol;
    #pragma unroll
    for(int i=0;i<4;i++){
        int gm = bm + trow + i;
        if(gm >= M) continue;
        float outv[8];
        #pragma unroll
        for(int j=0;j<8;j++){
            const float g = accg[i][j] + bg_ptr[j];
            const float u = accu[i][j] + bu_ptr[j];
            outv[j] = silu_scal(g) * u;
        }
        float4 v0 = make_float4(outv[0],outv[1],outv[2],outv[3]);
        float4 v1 = make_float4(outv[4],outv[5],outv[6],outv[7]);
        *reinterpret_cast<float4*>(Y + (size_t)gm*N + bn + tcol) = v0;
        *reinterpret_cast<float4*>(Y + (size_t)gm*N + bn + tcol + 4) = v1;
    }
}

__global__ void bias_silu_kernel(float* gu, const float* bg, const float* bu, int rows, int ng){
    // gu layout [rows][2*ng]: gate cols 0..ng-1, up cols ng..2ng-1 (runtime FFN layout)
    size_t idx = blockIdx.x*(size_t)blockDim.x + threadIdx.x;
    size_t total = (size_t)rows*ng;
    if (idx >= total) return;
    int r = idx / ng, c = idx % ng;
    float* grow = gu + (size_t)r*2*ng;
    float g = grow[c] + bg[c];
    float u = grow[ng+c] + bu[c];
    grow[c] = silu_scal(g) * u;
}

static void run_lt_best(cublasLtHandle_t lt, const float* dW, const float* dX, float* dY,
                        int M, int N, int K, void* ws, size_t wssz){
    static std::map<std::tuple<int,int,int>, cublasLtMatmulAlgo_t> cache;
    auto ckey = std::make_tuple(M,N,K);
    auto cit = cache.find(ckey);
    cublasLtMatmulHeuristicResult_t cached_best;
    bool have_cached = cit != cache.end();
    if (have_cached) cached_best.algo = cit->second;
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
    if (have_cached) best = cached_best;
    double bestms=1e30;
    float alpha=1.f,beta=0.f;
    if (!have_cached)
    for(int i=0;i<returned;i++){
        auto run=[&](){ return cublasLtMatmul(lt,op,&alpha,dW,Ad,dX,Bd,&beta,dY,Cd,dY,Cd,&results[i].algo,ws,wssz,nullptr); };
        if(run()!=cudaSuccess && run()!=CUBLAS_STATUS_SUCCESS){ cudaGetLastError(); continue; }
        cudaDeviceSynchronize();
        double t=now(); run(); cudaDeviceSynchronize();
        double d=now()-t;
        if(d<bestms){bestms=d;best=results[i];}
    }
    if (!have_cached) cache[ckey] = best.algo;
    cublasLtMatmul(lt,op,&alpha,dW,Ad,dX,Bd,&beta,dY,Cd,dY,Cd,&best.algo,ws,wssz,nullptr);
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(Ad); cublasLtMatrixLayoutDestroy(Bd); cublasLtMatrixLayoutDestroy(Cd);
    cublasLtMatmulDescDestroy(op);
}

int main(){
    cublasHandle_t blas; if(cublasCreate(&blas)!=CUBLAS_STATUS_SUCCESS) return 1;
    cublasLtHandle_t lt; if(cublasLtCreate(&lt)!=CUBLAS_STATUS_SUCCESS) return 1;
    void* ws=nullptr; const size_t WS=64ull<<20; CK(cudaMalloc(&ws,WS));
    const int M=313, Ng=1536, K=768;
    const int BUFS=8;
    struct Set { float *dWg,*dWu,*dBg,*dBu,*dPg,*dPu; };
    std::vector<Set> sets(BUFS);
    float *dX,*dY,*dYref;
    CK(cudaMalloc(&dX,(size_t)M*K*4)); CK(cudaMalloc(&dY,(size_t)M*Ng*4)); CK(cudaMalloc(&dYref,(size_t)M*Ng*4));
    std::vector<float> Xh((size_t)M*K);
    for(size_t i=0;i<Xh.size();i++) Xh[i]=sinf(i*0.0013f)*2.f;
    CK(cudaMemcpy(dX,Xh.data(),Xh.size()*4,cudaMemcpyHostToDevice));
    const int NBn=(Ng+BN-1)/BN, NBk=(K+BK-1)/BK;
    for(int b=0;b<BUFS;b++){
        auto& st=sets[b];
        std::vector<float> Wg((size_t)Ng*K), Wu((size_t)Ng*K);
        for(size_t i=0;i<Wg.size();i++){ Wg[i]=cosf((i+b*31337)*0.0007f)*0.05f; Wu[i]=sinf((i+b*99991)*0.0009f)*0.05f; }
        CK(cudaMalloc(&st.dWg,(size_t)Ng*K*4)); CK(cudaMalloc(&st.dWu,(size_t)Ng*K*4));
        CK(cudaMalloc(&st.dBg,Ng*4)); CK(cudaMalloc(&st.dBu,Ng*4));
        std::vector<float> bias((size_t)Ng, 0.01f);
        CK(cudaMemcpy(st.dWg,Wg.data(),Wg.size()*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(st.dWu,Wu.data(),Wu.size()*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(st.dBg,bias.data(),bias.size()*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(st.dBu,bias.data(),bias.size()*4,cudaMemcpyHostToDevice));
        auto pack=[&](const std::vector<float>& W, float*& out){
            std::vector<float> pk((size_t)NBn*NBk*BK*BN, 0.f);
            for(int nb=0;nb<NBn;nb++) for(int kb=0;kb<NBk;kb++)
                for(int kk=0;kk<BK;kk++) for(int nn=0;nn<BN;nn++){
                    int gn=nb*BN+nn, gk=kb*BK+kk;
                    if(gn<Ng && gk<K) pk[(((size_t)nb*NBk+kb)*BK+kk)*BN+nn]=W[(size_t)gn*K+gk];
                }
            CK(cudaMalloc(&out,pk.size()*4));
            CK(cudaMemcpy(out,pk.data(),pk.size()*4,cudaMemcpyHostToDevice));
        };
        pack(Wg,st.dPg); pack(Wu,st.dPu);
    }
    dim3 grid((M+BM-1)/BM,(Ng+BN-1)/BN);
    auto run_custom=[&](const Set& st){ gemm_gateup_silu<<<grid,THREADS>>>(dX,st.dPg,st.dPu,st.dBg,st.dBu,dY,M,Ng,K); };
    float alpha=1.f,beta=0.f;
    // correctness vs Lt gate+up+bias/silu kernels on buf0 (Lt into fused buffer then bias_silu_kernel in place on gate half with stride 2*Ng)
    float* dFused; CK(cudaMalloc(&dFused,(size_t)M*2*Ng*4));
    {
        auto& st=sets[0];
        run_custom(st); CK(cudaDeviceSynchronize());
        // Lt fused: Wf = [Wg; Wu] concatenated on host then uploaded once would be needed; instead two Lt calls into halves of dFused with lda=2Ng
        // Simpler reference: SGEMM gate and up separately into dFused halves
        cublasSgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,Ng,M,K,&alpha,st.dWg,K,dX,K,&beta,dFused,2*Ng);
        cublasSgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,Ng,M,K,&alpha,st.dWu,K,dX,K,&beta,dFused+Ng,2*Ng);
        bias_silu_kernel<<<(M*Ng+255)/256,256>>>(dFused,st.dBg,st.dBu,M,Ng);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(dYref,dFused,(size_t)M*Ng*4,cudaMemcpyDeviceToDevice));
        // dFused gate half has stride 2Ng; reference Yref needs compacted copy: do via temp kernel-free host copy
        std::vector<float> href((size_t)M*Ng), hgot((size_t)M*Ng);
        CK(cudaMemcpy(hgot.data(),dY,hgot.size()*4,cudaMemcpyDeviceToHost));
        std::vector<float> hfused((size_t)M*2*Ng);
        CK(cudaMemcpy(hfused.data(),dFused,hfused.size()*4,cudaMemcpyDeviceToHost));
        for(int m=0;m<M;m++) for(int n=0;n<Ng;n++) href[(size_t)m*Ng+n]=hfused[(size_t)m*2*Ng+n];
        double mx=0; for(size_t i=0;i<hgot.size();i++) mx=std::max(mx,(double)fabsf(hgot[i]-href[i]));
        printf("correctness maxdiff vs SGEMM+bias/silu ref: %.3g\n", mx);
    }
    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    std::vector<double> tcu,tlt,tsg;
    const int REPS=24;
    for(int r=0;r<REPS;r++){
        int b=r%BUFS;
        auto& st=sets[b];
        int ord=r%3;
        for(int step=0;step<3;step++){
            int which=(ord+step)%3;
            double t=now();
            if(which==0){ run_custom(st); CK(cudaDeviceSynchronize()); tcu.push_back(now()-t); }
            else if(which==1){
                cublasSgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,Ng,M,K,&alpha,st.dWg,K,dX,K,&beta,dY,Ng);
                cublasSgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,Ng,M,K,&alpha,st.dWu,K,dX,K,&beta,dYref,Ng);
                CK(cudaDeviceSynchronize()); tsg.push_back(now()-t);
            } else {
                run_lt_best(lt,st.dWg,dX,dY,M,Ng,K,ws,WS);
                run_lt_best(lt,st.dWu,dX,dYref,M,Ng,K,ws,WS);
                CK(cudaDeviceSynchronize()); tlt.push_back(now()-t);
            }
        }
    }
    double flops=2.0*M*2*Ng*K;
    printf("M=%d fused gate+up (2x Ng=%d, K=%d): custom-epi %.3f ms (%.0f GF) | SGEMM x2 %.3f (%.0f GF) | Lt x2 %.3f (%.0f GF) | custom/Lt %.3f\n",
           M,Ng,K, med(tcu)*1e3, flops/med(tcu)/1e9, med(tsg)*1e3, flops/med(tsg)/1e9, med(tlt)*1e3, flops/med(tlt)/1e9, med(tcu)/med(tlt));
    return 0;
}
