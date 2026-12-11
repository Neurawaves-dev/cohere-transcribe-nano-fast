#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cublasLt.h>
#include <cuda_runtime.h>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){printf("cuda err line %d: %s\n",__LINE__,cudaGetErrorString(e));exit(1);}}while(0)
#define CKL(x) do{auto e=(x);if(e!=CUBLAS_STATUS_SUCCESS){printf("cublasLt err line %d: %d\n",__LINE__,(int)e);exit(1);}}while(0)

// Shape-specialized SGEMM: C[M,N] = A[M,K] * B[K,N], row-major.
// Block tile 128x64, BK=16, 128 threads, thread tile 8x8, double-buffered smem.
// Requires N%4==0, K%16==0 (bench shapes), SPLITK divides K/16.
template<int SPLITK>
__global__ void sgemm_spec(const float* __restrict__ A, const float* __restrict__ B,
                           float* __restrict__ dst, int M, int N, int K) {
    constexpr int BM=128, BN=64, BK=16, ASTR=BK+1;
    __shared__ float As[2][BM][ASTR];
    __shared__ float Bs[2][BK][BN];
    const int tid = threadIdx.x;
    const int tx = tid & 7;          // 0..7 column groups
    const int ty = tid >> 3;         // 0..15 row groups
    const int blockRow = blockIdx.y * BM;
    const int blockCol = blockIdx.x * BN;
    const int kSlice = K / SPLITK;
    const int kBegin = blockIdx.z * kSlice;
    const int kEnd = kBegin + kSlice;
    auto load_tile = [&](int buf, int k0) {
        // A tile: 128 rows x 4 float4 = 512 loads, 4/thread
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 2, c4 = idx & 3;
            int gr = blockRow + r;
            float4 v = make_float4(0.f,0.f,0.f,0.f);
            if (gr < M) v = reinterpret_cast<const float4*>(A + (std::size_t)gr * K + k0)[c4];
            As[buf][r][c4*4+0]=v.x; As[buf][r][c4*4+1]=v.y; As[buf][r][c4*4+2]=v.z; As[buf][r][c4*4+3]=v.w;
        }
        // B tile: 16 rows x 16 float4 = 256 loads, 2/thread
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int idx = tid + i * 128;
            int r = idx >> 4, c4 = idx & 15;
            float4 v = reinterpret_cast<const float4*>(B + (std::size_t)(k0 + r) * N + blockCol)[c4];
            reinterpret_cast<float4*>(Bs[buf][r])[c4] = v;
        }
    };
    float acc[8][8];
    #pragma unroll
    for (int i=0;i<8;i++) for(int j=0;j<8;j++) acc[i][j]=0.f;
    load_tile(0, kBegin);
    __syncthreads();
    const int row0 = ty * 8;
    const int col0 = tx * 8;
    for (int k0 = kBegin; k0 < kEnd; k0 += BK) {
        int cur = ((k0 - kBegin) / BK) & 1;
        if (k0 + BK < kEnd) load_tile(cur ^ 1, k0 + BK);
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float af[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) af[i] = As[cur][row0 + i][kk];
            float4 b0 = reinterpret_cast<const float4*>(Bs[cur][kk])[col0 >> 2];
            float4 b1 = reinterpret_cast<const float4*>(Bs[cur][kk])[(col0 >> 2) + 1];
            float bf[8] = {b0.x,b0.y,b0.z,b0.w,b1.x,b1.y,b1.z,b1.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(af[i], bf[j], acc[i][j]);
        }
        __syncthreads();
    }
    float* C = dst + (SPLITK > 1 ? std::size_t(blockIdx.z) * M * N : 0);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int gr = blockRow + row0 + i;
        if (gr < M) {
            float4 o0 = make_float4(acc[i][0],acc[i][1],acc[i][2],acc[i][3]);
            float4 o1 = make_float4(acc[i][4],acc[i][5],acc[i][6],acc[i][7]);
            reinterpret_cast<float4*>(C + (std::size_t)gr * N + blockCol + col0)[0] = o0;
            reinterpret_cast<float4*>(C + (std::size_t)gr * N + blockCol + col0)[1] = o1;
        }
    }
}
template<int SPLITK>
__global__ void sgemm_reduce(const float* __restrict__ part, float* __restrict__ C, std::size_t total4) {
    std::size_t i = blockIdx.x * (std::size_t)blockDim.x + threadIdx.x;
    std::size_t stride = (std::size_t)gridDim.x * blockDim.x;
    for (; i < total4; i += stride) {
        float4 s = reinterpret_cast<const float4*>(part)[i];
        #pragma unroll
        for (int sp = 1; sp < SPLITK; ++sp) {
            float4 v = reinterpret_cast<const float4*>(part + sp * total4 * 4)[i];
            s.x+=v.x; s.y+=v.y; s.z+=v.z; s.w+=v.w;
        }
        reinterpret_cast<float4*>(C)[i] = s;
    }
}

static uint64_t rng_state=0x9e3779b97f4a7c15ull;
static float frandn(){ float s=0; for(int i=0;i<4;i++){ rng_state^=rng_state>>12; rng_state^=rng_state<<25; rng_state^=rng_state>>27; uint32_t v=(uint32_t)(rng_state*0x2545F4914F6CDD1Dull>>32); s+=(v/4294967295.0f-0.5f);} return s; }

int main(){
    setvbuf(stdout,nullptr,_IOLBF,0);
    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    { float* wa=nullptr; CK(cudaMalloc(&wa,256ull<<20)); CK(cudaMemset(wa,3,256ull<<20));
      double t0=now(); while(now()-t0<10.0){ CK(cudaMemsetAsync(wa,3,256ull<<20,nullptr)); CK(cudaDeviceSynchronize()); } CK(cudaFree(wa)); }
    cublasLtHandle_t lt; CKL(cublasLtCreate(&lt));
    void* ws; CK(cudaMalloc(&ws,64ull<<20)); size_t wssz=64ull<<20;
    cudaEvent_t e0,e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    struct Shape{int M,N,K,per;};
    for(auto s:{Shape{650,2304,768,400},Shape{315,2304,768,800},Shape{650,768,2304,400}}){
        const int M=s.M,N=s.N,K=s.K,PER=s.per;
        std::vector<float> hA((size_t)M*K), hB((size_t)K*N);
        for(auto& v:hA) v=frandn()*0.1f;
        for(auto& v:hB) v=frandn()*0.1f;
        float *dA,*dB,*dC,*dP;
        CK(cudaMalloc(&dA,(size_t)M*K*4)); CK(cudaMalloc(&dB,(size_t)K*N*4)); CK(cudaMalloc(&dC,(size_t)M*N*4));
        CK(cudaMalloc(&dP,(size_t)M*N*4*4));
        CK(cudaMemcpy(dA,hA.data(),hA.size()*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dB,hB.data(),hB.size()*4,cudaMemcpyHostToDevice));
        auto launch_custom=[&](int split){
            dim3 grid((N+63)/64,(M+127)/128,split);
            if(split==1) sgemm_spec<1><<<grid,128>>>(dA,dB,dC,M,N,K);
            else if(split==2){ sgemm_spec<2><<<grid,128>>>(dA,dB,dP,M,N,K); sgemm_reduce<2><<<(M*N/4+255)/256,256>>>(dP,dC,(size_t)M*N/4); }
            else if(split==4){ sgemm_spec<4><<<grid,128>>>(dA,dB,dP,M,N,K); sgemm_reduce<4><<<(M*N/4+255)/256,256>>>(dP,dC,(size_t)M*N/4); }
        };
        // accuracy vs CPU reference (row-major naive)
        {
            launch_custom(1); CK(cudaDeviceSynchronize());
            std::vector<float> hC((size_t)M*N); CK(cudaMemcpy(hC.data(),dC,hC.size()*4,cudaMemcpyDeviceToHost));
            double maxrel=0;
            for(int i=0;i<M;i++) for(int j=0;j<N;j++){
                double acc=0; for(int k=0;k<K;k++) acc+=(double)hA[(size_t)i*K+k]*hB[(size_t)k*N+j];
                double ref=acc; double got=hC[(size_t)i*N+j];
                double denom=std::max(1.0,std::abs(ref));
                maxrel=std::max(maxrel,std::abs(got-ref)/denom);
            }
            printf("  acc custom-split1 shape %dx%dx%d vs CPU: maxrel %.3g\n",M,N,K,maxrel);
            launch_custom(2); CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(hC.data(),dC,hC.size()*4,cudaMemcpyDeviceToHost));
            maxrel=0;
            for(int i=0;i<M;i+=37) for(int j=0;j<N;j+=53){
                double acc=0; for(int k=0;k<K;k++) acc+=(double)hA[(size_t)i*K+k]*hB[(size_t)k*N+j];
                double denom=std::max(1.0,std::abs(acc));
                maxrel=std::max(maxrel,std::abs(hC[(size_t)i*N+j]-acc)/denom);
            }
            printf("  acc custom-split2 (sampled) vs CPU: maxrel %.3g\n",maxrel);
        }
        // Lt col-major (flop/shape-identical), both algos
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
        struct Arm{const char* name;int which;}; // 0 custom1, 1 custom2, 2 custom4, 3 lt0, 4 lt1
        std::vector<Arm> arms={{"custom_s1",0},{"custom_s2",1},{"custom_s4",2},{"Lt0",3}};
        if(returned>1) arms.push_back({"Lt1",4});
        auto launch=[&](int which){
            if(which==0) launch_custom(1);
            else if(which==1) launch_custom(2);
            else if(which==2) launch_custom(4);
            else CKL(cublasLtMatmul(lt,desc,&alpha,dA,Ad,dB,Bd,&beta,dC,Cd,dC,Cd,&res[which==3?0:1].algo,ws,wssz,nullptr));
        };
        const int NA=arms.size();
        std::vector<double> tv[6];
        for(int r=0;r<5;r++){
            for(int step=0;step<NA;step++){
                int a=(step+r)%NA;
                for(int i=0;i<3;i++) launch(arms[a].which);
                CK(cudaDeviceSynchronize()); CK(cudaEventRecord(e0));
                for(int i=0;i<PER;i++) launch(arms[a].which);
                CK(cudaEventRecord(e1)); CK(cudaDeviceSynchronize());
                float ms; CK(cudaEventElapsedTime(&ms,e0,e1));
                tv[a].push_back(ms*1e-3/PER);
            }
        }
        double gf=2.0*M*N*K;
        printf("shape M=%d N=%d K=%d (sustained windows, PER=%d):\n",M,N,K,PER);
        double bestlt=1e30;
        for(int a=0;a<NA;a++){
            double t=med(tv[a]);
            if(arms[a].which>=3) bestlt=std::min(bestlt,t);
            printf("  %-12s %.4f ms %.0f GFLOPS (%.1f%% of 3318)\n",arms[a].name,t*1e3,gf/t/1e9,gf/t/1e9/3318*100);
        }
        for(int a=0;a<3;a++) printf("  %-12s vs best Lt x%.3f\n",arms[a].name,med(tv[a])/bestlt);
        CK(cudaFree(dA)); CK(cudaFree(dB)); CK(cudaFree(dC)); CK(cudaFree(dP));
        cublasLtMatrixLayoutDestroy(Ad); cublasLtMatrixLayoutDestroy(Bd); cublasLtMatrixLayoutDestroy(Cd);
        cublasLtMatmulDescDestroy(desc); cublasLtMatmulPreferenceDestroy(pref);
    }
    return 0;
}
