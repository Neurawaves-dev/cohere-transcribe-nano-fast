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

// Packed-B layout: [nblock128][kblock16][16][128] floats.
// A: row-major [M][K]. Y: row-major [M][N] = A * W^T, W row-major [N][K].
constexpr int BM=128, BN=128, BK=16, THREADS=256;
__global__ void __launch_bounds__(THREADS) gemm_custom(const float* __restrict__ A,
                                                       const float* __restrict__ Bp,
                                                       float* __restrict__ Y,
                                                       int M, int N, int K){
    __shared__ float As[2][BM][BK+4];
    __shared__ float Bs[2][BK][BN+4];
    const int tid = threadIdx.x;
    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    // thread micro-tile: 8 rows x 8 cols; thread grid 16x16
    const int ty = tid / 16;          // 0..15 -> rows ty*8
    const int tx = tid % 16;          // 0..15 -> cols tx*8
    float acc[8][8];
    #pragma unroll
    for(int i=0;i<8;i++) for(int j=0;j<8;j++) acc[i][j]=0.f;

    auto load_stage = [&](int stage, int kb){
        // A tile [BM][BK]: 2048 floats, 256 threads -> 8 floats = 2 float4 each
        #pragma unroll
        for(int it=0; it<2; ++it){
            int idx = tid + it*THREADS;         // float4 index over BM*BK/4=512
            int row = idx / (BK/4);
            int col4 = idx % (BK/4);
            int gm = bm + row;
            float v = (gm < M) ? A[(size_t)gm*K + kb + col4*4 + 0] : 0.f;
            float v1 = (gm < M) ? A[(size_t)gm*K + kb + col4*4 + 1] : 0.f;
            float v2 = (gm < M) ? A[(size_t)gm*K + kb + col4*4 + 2] : 0.f;
            float v3 = (gm < M) ? A[(size_t)gm*K + kb + col4*4 + 3] : 0.f;
            As[stage][row][col4*4+0]=v; As[stage][row][col4*4+1]=v1; As[stage][row][col4*4+2]=v2; As[stage][row][col4*4+3]=v3;
        }
        // B tile [BK][BN]: 2048 floats packed layout offset: ((bn/BN)*(K/BK) + kb/BK)*BK*BN
        const float* srcB = Bp + ((size_t)(bn/BN)*(K/BK) + kb/BK) * (BK*BN);
        #pragma unroll
        for(int it=0; it<2; ++it){
            int idx = tid + it*THREADS;
            int row = idx / (BN/4);
            int col4 = idx % (BN/4);
            const float4 v = *reinterpret_cast<const float4*>(srcB + row*BN + col4*4);
            Bs[stage][row][col4*4+0]=v.x; Bs[stage][row][col4*4+1]=v.y; Bs[stage][row][col4*4+2]=v.z; Bs[stage][row][col4*4+3]=v.w;
        }
    };

    load_stage(0, 0);
    __syncthreads();
    for(int kb=0; kb<K; kb+=BK){
        const int stage = (kb/BK) & 1;
        if(kb + BK < K) load_stage(stage^1, kb+BK);
        // register double-buffered fragments: float4 loads, kk4 steps of 4
        float af[2][8][4];
        float bf[2][4][2][4];
        auto load_frags = [&](int buf, int kk4){
            #pragma unroll
            for(int i=0;i<8;i++){
                float4 v = *reinterpret_cast<const float4*>(&As[stage][ty*8+i][kk4]);
                af[buf][i][0]=v.x; af[buf][i][1]=v.y; af[buf][i][2]=v.z; af[buf][i][3]=v.w;
            }
            #pragma unroll
            for(int kk=0;kk<4;kk++){
                #pragma unroll
                for(int j4=0;j4<2;j4++){
                    float4 v = *reinterpret_cast<const float4*>(&Bs[stage][kk4+kk][tx*8+j4*4]);
                    bf[buf][kk][j4][0]=v.x; bf[buf][kk][j4][1]=v.y; bf[buf][kk][j4][2]=v.z; bf[buf][kk][j4][3]=v.w;
                }
            }
        };
        load_frags(0, 0);
        for(int kk4=0; kk4<BK; kk4+=4){
            const int cur = (kk4/4)&1;
            if(kk4+4 < BK) load_frags(cur^1, kk4+4);
            #pragma unroll
            for(int kk=0;kk<4;kk++){
                #pragma unroll
                for(int j4=0;j4<2;j4++){
                    #pragma unroll
                    for(int u=0;u<4;u++){
                        const float bv = bf[cur][kk][j4][u];
                        #pragma unroll
                        for(int i=0;i<8;i++) acc[i][j4*4+u] = fmaf(af[cur][i][kk], bv, acc[i][j4*4+u]);
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int i=0;i<8;i++){
        int gm = bm + ty*8 + i;
        if(gm >= M) continue;
        float* yrow = Y + (size_t)gm*N + bn + tx*8;
        #pragma unroll
        for(int j=0;j<8;j++) yrow[j]=acc[i][j];
    }
}

int main(){
    cublasHandle_t blas; if(cublasCreate(&blas)!=CUBLAS_STATUS_SUCCESS) return 1;
    struct Shape{int M,N,K;};
    for(auto s : {Shape{313,3072,768}, Shape{313,2304,768}, Shape{313,768,3072}}){
        int M=s.M,N=s.N,K=s.K;
        float *dW,*dX,*dY,*dY2;
        CK(cudaMalloc(&dW,(size_t)N*K*4)); CK(cudaMalloc(&dX,(size_t)M*K*4));
        CK(cudaMalloc(&dY,(size_t)M*N*4)); CK(cudaMalloc(&dY2,(size_t)M*N*4));
        CK(cudaMemset(dW,1,(size_t)N*K*4)); CK(cudaMemset(dX,2,(size_t)M*K*4));
        // pack B: [nblock128][kblock16][16][128]
        std::vector<float> W((size_t)N*K, 1.0f);
        // NOTE: bench uses memset=1 patterns only for timing; correctness uses small random-ish via sin on host copy below
        for(size_t i=0;i<W.size();i++) W[i]=sinf(i*0.001f)*0.05f;
        CK(cudaMemcpy(dW,W.data(),W.size()*4,cudaMemcpyHostToDevice));
        std::vector<float> Xh((size_t)M*K);
        for(size_t i=0;i<Xh.size();i++) Xh[i]=sinf(i*0.0013f)*2.f;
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
        auto run_custom=[&](){ gemm_custom<<<grid,THREADS>>>(dX,dP,dY,M,N,K); };
        float alpha=1.f,beta=0.f;
        auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
        std::vector<double> tc,ts;
        // correctness first
        run_custom(); CK(cudaDeviceSynchronize());
        cublasSgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,N,M,K,&alpha,dW,K,dX,K,&beta,dY2,N);
        CK(cudaDeviceSynchronize());
        std::vector<float> h1((size_t)M*N),h2((size_t)M*N);
        CK(cudaMemcpy(h1.data(),dY,h1.size()*4,cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h2.data(),dY2,h2.size()*4,cudaMemcpyDeviceToHost));
        double mx=0; for(size_t i=0;i<h1.size();i++) mx=std::max(mx,(double)fabsf(h1[i]-h2[i]));
        const int REPS=27;
        for(int r=0;r<REPS;r++){
            int ord=r%2;
            for(int step=0;step<2;step++){
                int which=(ord+step)%2;
                double t=now();
                if(which==0){ run_custom(); CK(cudaDeviceSynchronize()); tc.push_back(now()-t); }
                else { cublasSgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,N,M,K,&alpha,dW,K,dX,K,&beta,dY2,N); CK(cudaDeviceSynchronize()); ts.push_back(now()-t); }
            }
        }
        double flops=2.0*M*N*K;
        printf("M=%d N=%d K=%d: custom %.3f ms (%.0f GF) | SGEMM %.3f ms (%.0f GF, x%.3f) | maxdiff %.3g\n",
               M,N,K, med(tc)*1e3, flops/med(tc)/1e9, med(ts)*1e3, flops/med(ts)/1e9, med(tc)/med(ts), mx);
        CK(cudaFree(dW)); CK(cudaFree(dX)); CK(cudaFree(dY)); CK(cudaFree(dY2)); CK(cudaFree(dP));
    }
    cublasDestroy(blas);
    return 0;
}
