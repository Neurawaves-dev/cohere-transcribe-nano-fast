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

// current runtime im2col (verbatim)
__global__ void im2col_kernel(const float* mel, float* patches, int rows, int cols,
                              int out_time, int out_freq) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int total = out_time * out_freq;
    if (idx >= static_cast<std::size_t>(total)) return;
    const int t = static_cast<int>(idx) / out_freq;
    const int f = static_cast<int>(idx) % out_freq;
    float* patch = patches + std::size_t(idx) * 9;
    for (int kt = 0; kt < 3; ++kt) {
        const int it = t * 2 + kt - 1;
        for (int kf = 0; kf < 3; ++kf) {
            const int in_f = f * 2 + kf - 1;
            patch[kt * 3 + kf] = (it >= 0 && it < rows && in_f >= 0 && in_f < cols)
                                     ? mel[std::size_t(it) * cols + in_f]
                                     : 0.0f;
        }
    }
}

// direct v1: thread per output (t,f), loop all channels, mel9 in registers
__global__ void conv0_direct_v1(const float* mel, const float* W, float* out,
                                int rows, int cols, int out_time, int out_freq, int C){
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = out_time * out_freq;
    if (idx >= total) return;
    const int t = idx / out_freq;
    const int f = idx % out_freq;
    float m[9];
    #pragma unroll
    for (int kt = 0; kt < 3; ++kt) {
        const int it = t * 2 + kt - 1;
        #pragma unroll
        for (int kf = 0; kf < 3; ++kf) {
            const int in_f = f * 2 + kf - 1;
            m[kt*3+kf] = (it >= 0 && it < rows && in_f >= 0 && in_f < cols)
                             ? mel[std::size_t(it) * cols + in_f] : 0.0f;
        }
    }
    float* op = out + std::size_t(idx) * C;
    for (int c = 0; c < C; ++c) {
        const float* w = W + c * 9;
        float s = 0.f;
        #pragma unroll
        for (int k = 0; k < 9; ++k) s = fmaf(m[k], w[k], s);
        op[c] = s;
    }
}

// direct v2: thread per (t,f), channel tiles of 32 via shared weights
__global__ void conv0_direct_v2(const float* mel, const float* W, float* out,
                                int rows, int cols, int out_time, int out_freq, int C){
    __shared__ float wt[32][9];
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = out_time * out_freq;
    const int t = idx / out_freq;
    const int f = idx % out_freq;
    float m[9] = {0,0,0,0,0,0,0,0,0};
    if (idx < total) {
        #pragma unroll
        for (int kt = 0; kt < 3; ++kt) {
            const int it = t * 2 + kt - 1;
            #pragma unroll
            for (int kf = 0; kf < 3; ++kf) {
                const int in_f = f * 2 + kf - 1;
                m[kt*3+kf] = (it >= 0 && it < rows && in_f >= 0 && in_f < cols)
                                 ? mel[std::size_t(it) * cols + in_f] : 0.0f;
            }
        }
    }
    float* op = (idx < total) ? out + std::size_t(idx) * C : nullptr;
    for (int c0 = 0; c0 < C; c0 += 32) {
        for (int i = threadIdx.x; i < 288; i += 256) wt[i / 9][i % 9] = W[(c0 + i / 9) * 9 + (i % 9)];
        __syncthreads();
        if (idx < total) {
            #pragma unroll
            for (int cc = 0; cc < 32; ++cc) {
                float s = 0.f;
                #pragma unroll
                for (int k = 0; k < 9; ++k) s = fmaf(m[k], wt[cc][k], s);
                op[c0 + cc] = s;
            }
        }
        __syncthreads();
    }
}

__global__ void copy_kernel(const float4* in, float4* out, std::size_t n){
    std::size_t i = blockIdx.x*(std::size_t)blockDim.x+threadIdx.x;
    std::size_t stride = (std::size_t)gridDim.x*blockDim.x;
    for(; i<n; i+=stride) out[i]=in[i];
}

int main(){
    setvbuf(stdout,nullptr,_IOLBF,0);
    cublasLtHandle_t lt; if(cublasLtCreate(&lt)!=CUBLAS_STATUS_SUCCESS) return 1;
    void* ws=nullptr; const std::size_t WS=8ull<<20; CK(cudaMalloc(&ws,WS));
    {
        float* wa=nullptr; CK(cudaMalloc(&wa,256ull<<20)); CK(cudaMemset(wa,3,256ull<<20));
        double t0=now();
        while(now()-t0<10.0){ CK(cudaMemsetAsync(wa,3,256ull<<20,nullptr)); CK(cudaDeviceSynchronize()); }
        CK(cudaFree(wa));
    }
    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    const int T_IN=2520, F_IN=128, C=256;
    const int OT=(T_IN+1)/2, OF=(F_IN+1)/2, ROWS0=OT*OF;
    float *dmel,*dW,*dpatch,*dout,*dref;
    CK(cudaMalloc(&dmel,(size_t)T_IN*F_IN*4));
    CK(cudaMalloc(&dW,(size_t)C*9*4));
    CK(cudaMalloc(&dpatch,(size_t)ROWS0*9*4));
    CK(cudaMalloc(&dout,(size_t)ROWS0*C*4));
    CK(cudaMalloc(&dref,(size_t)ROWS0*C*4));
    {
        std::vector<float> hm((size_t)T_IN*F_IN), hw((size_t)C*9);
        for(size_t i=0;i<hm.size();i++) hm[i]=sinf(i*0.0011f)*2.f;
        for(size_t i=0;i<hw.size();i++) hw[i]=sinf(i*0.0021f)*0.2f;
        CK(cudaMemcpy(dmel,hm.data(),hm.size()*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dW,hw.data(),hw.size()*4,cudaMemcpyHostToDevice));
    }
    // Lt TN desc for conv0 GEMM: A=W col [9,256] ld9 opT; B=patches col [9,ROWS0] ld9; C col [256,ROWS0] ld256
    cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t Ad,Bd,Cd;
    cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F);
    cublasOperation_t ta=CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta));
    cublasLtMatrixLayoutCreate(&Ad,CUDA_R_32F,9,C,9);
    cublasLtMatrixLayoutCreate(&Bd,CUDA_R_32F,9,ROWS0,9);
    cublasLtMatrixLayoutCreate(&Cd,CUDA_R_32F,C,ROWS0,C);
    cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulHeuristicResult_t res[16]; int nret=0;
    cublasLtMatmulAlgoGetHeuristic(lt,op,Ad,Bd,Cd,Cd,pref,16,res,&nret);
    cublasLtMatmulPreferenceDestroy(pref);
    float alpha=1.f,beta=0.f;
    cublasLtMatmulAlgo_t best=res[0].algo; double bestms=1e30;
    for(int i=0;i<nret;i++){
        auto run=[&](){ return cublasLtMatmul(lt,op,&alpha,dW,Ad,dpatch,Bd,&beta,dout,Cd,dout,Cd,&res[i].algo,ws,WS,nullptr); };
        if(run()!=CUBLAS_STATUS_SUCCESS){ cudaGetLastError(); continue; }
        CK(cudaDeviceSynchronize());
        std::vector<double> tt;
        for(int r=0;r<7;r++){ double t=now(); run(); CK(cudaDeviceSynchronize()); tt.push_back(now()-t); }
        double m=med(tt);
        if(m<bestms){bestms=m;best=res[i].algo;}
    }
    res[0].algo=best;
    printf("conv0 TN Lt pick %.3f ms (%.0f GF, returned %d)\n", bestms*1e3, 2.0*ROWS0*C*9/bestms/1e9, nret);
    auto run_current=[&](float* out){
        im2col_kernel<<<(ROWS0+255)/256,256>>>(dmel, dpatch, T_IN, F_IN, OT, OF);
        cublasLtMatmul(lt,op,&alpha,dW,Ad,dpatch,Bd,&beta,out,Cd,out,Cd,&res[0].algo,ws,WS,nullptr);
    };
    auto run_v1=[&](float* out){
        conv0_direct_v1<<<(ROWS0+255)/256,256>>>(dmel, dW, out, T_IN, F_IN, OT, OF, C);
    };
    auto run_v2=[&](float* out){
        conv0_direct_v2<<<(ROWS0+255)/256,256>>>(dmel, dW, out, T_IN, F_IN, OT, OF, C);
    };
    // correctness vs current
    run_current(dref); CK(cudaDeviceSynchronize());
    std::vector<float> href((size_t)ROWS0*C);
    CK(cudaMemcpy(href.data(),dref,href.size()*4,cudaMemcpyDeviceToHost));
    for(int w=1;w<3;w++){
        if(w==1) run_v1(dout); else run_v2(dout);
        CK(cudaDeviceSynchronize());
        std::vector<float> hg((size_t)ROWS0*C);
        CK(cudaMemcpy(hg.data(),dout,hg.size()*4,cudaMemcpyDeviceToHost));
        double mx=0,sse=0,sref=0;
        for(size_t i=0;i<href.size();i++){ double d=hg[i]-href[i]; mx=std::max(mx,std::abs(d)); sse+=d*d; sref+=(double)href[i]*href[i]; }
        printf("  acc %s vs current: maxdiff %.3g relRMS %.3g\n", w==1?"direct_v1":"direct_v2", mx, std::sqrt(sse/sref));
    }
    std::vector<double> tc,t1,t2;
    const int REPS=27;
    for(int r=0;r<REPS;r++){
        int ord=r%3;
        for(int step=0;step<3;step++){
            int which=(ord+step)%3;
            double t=now();
            if(which==0){ run_current(dout); CK(cudaDeviceSynchronize()); tc.push_back(now()-t); }
            else if(which==1){ run_v1(dout); CK(cudaDeviceSynchronize()); t1.push_back(now()-t); }
            else { run_v2(dout); CK(cudaDeviceSynchronize()); t2.push_back(now()-t); }
        }
    }
    const double flops=2.0*ROWS0*C*9;
    printf("conv0: current(im2col+LtTN) %.3f ms (%.0f GF) | direct_v1 %.3f (x%.3f, %.0f GF) | direct_v2 %.3f (x%.3f, %.0f GF)\n",
           med(tc)*1e3, flops/med(tc)/1e9, med(t1)*1e3, med(t1)/med(tc), flops/med(t1)/1e9, med(t2)*1e3, med(t2)/med(tc), flops/med(t2)/1e9);
    return 0;
}
