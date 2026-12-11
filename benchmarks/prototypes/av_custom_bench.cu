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

// custom AV: thread per output element (t,d) within (head, t-tile8, d-tile32) blocks.
// blockIdx.x = ((head * tiles_t) + tt) * tiles_d + td ; block 256 threads = 8 rows x 32 dims.
__global__ void av_custom_kernel(const float* P, const float* V, float* O,
                                 int T, int H, int HD, int D, int tiles_t, int tiles_d){
    const int td = blockIdx.x % tiles_d;
    const int tt = (blockIdx.x / tiles_d) % tiles_t;
    const int head = blockIdx.x / (tiles_d * tiles_t);
    const int t = tt * 8 + threadIdx.x / 32;
    const int d = td * 32 + threadIdx.x % 32;
    if (t >= T) return;
    const float* prow = P + (std::size_t)head * T * T + std::size_t(t) * T;
    const float* vcol = V + head * HD + d;
    float acc = 0.f;
    for (int k = 0; k < T; ++k) acc = fmaf(prow[k], vcol[std::size_t(k) * D], acc);
    O[std::size_t(t) * D + head * HD + d] = acc;
}

__global__ void copy_kernel(const float4* in, float4* out, std::size_t n){
    std::size_t i = blockIdx.x*(std::size_t)blockDim.x+threadIdx.x;
    std::size_t stride = (std::size_t)gridDim.x*blockDim.x;
    for(; i<n; i+=stride) out[i]=in[i];
}

struct LtArm {
    cublasLtMatmulDesc_t op=nullptr;
    cublasLtMatrixLayout_t Ad=nullptr,Bd=nullptr,Cd=nullptr;
    cublasLtMatmulAlgo_t algo{};
    void destroy(){ if(op){cublasLtMatrixLayoutDestroy(Ad); cublasLtMatrixLayoutDestroy(Bd); cublasLtMatrixLayoutDestroy(Cd); cublasLtMatmulDescDestroy(op);} }
};

static void set_batch(cublasLtMatrixLayout_t lay, int64_t stride, int H){
    int32_t bc=H;
    cublasLtMatrixLayoutSetAttribute(lay,CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&bc,sizeof(bc));
    cublasLtMatrixLayoutSetAttribute(lay,CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&stride,sizeof(stride));
}

static double pick_best(cublasLtHandle_t lt, LtArm& arm, const float* A, const float* B, float* C,
                        void* ws, std::size_t buf_sz){
    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulHeuristicResult_t results[16];
    int returned=0;
    auto hs=cublasLtMatmulAlgoGetHeuristic(lt,arm.op,arm.Ad,arm.Bd,arm.Cd,arm.Cd,pref,16,results,&returned);
    cublasLtMatmulPreferenceDestroy(pref);
    if(hs!=CUBLAS_STATUS_SUCCESS||returned==0) return 1e30;
    float alpha=1.f,beta=0.f;
    double bestms=1e30;
    for(int i=0;i<returned;i++){
        auto run=[&](){ return cublasLtMatmul(lt,arm.op,&alpha,A,arm.Ad,B,arm.Bd,&beta,C,arm.Cd,C,arm.Cd,&results[i].algo,ws,buf_sz,nullptr); };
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
    const int H=8, HD=96, D=H*HD;
    for(int T : {315, 650}){
        float *dP,*dV,*dO,*dO2;
        CK(cudaMalloc(&dP,(size_t)H*T*T*4));
        CK(cudaMalloc(&dV,(size_t)T*D*4));
        CK(cudaMalloc(&dO,(size_t)T*D*4));
        CK(cudaMalloc(&dO2,(size_t)T*D*4));
        {
            std::vector<float> hP((size_t)H*T*T), hV((size_t)T*D);
            for(auto& v:hP) v=0.003f*(1.0f+sinf((float)(&v-(float*)hP.data())*0.001f));
            for(auto& v:hV) v=sinf((float)(&v-(float*)hV.data())*0.0013f)*2.f;
            CK(cudaMemcpy(dP,hP.data(),hP.size()*4,cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dV,hV.data(),hV.size()*4,cudaMemcpyHostToDevice));
        }
        // Lt batched AV desc (same as integrated armAvB): A=V slice [HD,T] ld=D stride HD; B=P [T,T] ld=T stride T*T; C=out slice [HD,T] ld=D stride HD
        LtArm arm;
        cublasLtMatmulDescCreate(&arm.op,CUBLAS_COMPUTE_32F,CUDA_R_32F);
        cublasOperation_t ta=CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(arm.op,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta));
        cublasLtMatrixLayoutCreate(&arm.Ad,CUDA_R_32F,HD,T,D); set_batch(arm.Ad,HD,H);
        cublasLtMatrixLayoutCreate(&arm.Bd,CUDA_R_32F,T,T,T); set_batch(arm.Bd,(int64_t)T*T,H);
        cublasLtMatrixLayoutCreate(&arm.Cd,CUDA_R_32F,HD,T,D); set_batch(arm.Cd,HD,H);
        float alpha=1.f,beta=0.f;
        double pms = pick_best(lt,arm,dV,dP,dO,ws,WS);
        const double flops=2.0*H*T*T*HD;
        printf("T=%d LtAV pick %.3f ms (%.0f GF)\n", T, pms*1e3, flops/pms/1e9);
        auto run_lt=[&](){ return cublasLtMatmul(lt,arm.op,&alpha,dV,arm.Ad,dP,arm.Bd,&beta,dO,arm.Cd,dO,arm.Cd,&arm.algo,ws,WS,nullptr); };
        const int tiles_t=(T+7)/8, tiles_d=(HD+31)/32;
        auto run_cust=[&](){ av_custom_kernel<<<H*tiles_t*tiles_d,256>>>(dP,dV,dO2,T,H,HD,D,tiles_t,tiles_d); };
        // correctness vs Lt
        run_lt(); CK(cudaDeviceSynchronize());
        run_cust(); CK(cudaDeviceSynchronize());
        {
            std::vector<float> a((size_t)T*D), b((size_t)T*D);
            CK(cudaMemcpy(a.data(),dO,a.size()*4,cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(),dO2,b.size()*4,cudaMemcpyDeviceToHost));
            double mx=0,sse=0,sref=0;
            for(size_t i=0;i<a.size();i++){ double d=b[i]-a[i]; mx=std::max(mx,std::abs(d)); sse+=d*d; sref+=(double)a[i]*a[i]; }
            printf("  acc T=%d custom vs LtAV: maxdiff %.3g relRMS %.3g\n", T, mx, std::sqrt(sse/std::max(sref,1e-300)));
        }
        std::vector<double> tlt,tcu;
        const int REPS=41;
        for(int r=0;r<REPS;r++){
            int ord=r%2;
            for(int step=0;step<2;step++){
                int which=(ord+step)%2;
                double t=now();
                if(which==0){ if(run_lt()==CUBLAS_STATUS_SUCCESS){ CK(cudaDeviceSynchronize()); tlt.push_back(now()-t); } }
                else { run_cust(); CK(cudaDeviceSynchronize()); tcu.push_back(now()-t); }
            }
        }
        printf("T=%d AV only: Lt %.1f us (%.0f GF) | custom %.1f us (x%.3f, %.0f GF)\n",
               T, med(tlt)*1e6, flops/med(tlt)/1e9, med(tcu)*1e6, med(tcu)/med(tlt), flops/med(tcu)/1e9);
        arm.destroy();
        CK(cudaFree(dP)); CK(cudaFree(dV)); CK(cudaFree(dO)); CK(cudaFree(dO2));
    }
    CK(cudaFree(ws));
    cublasLtDestroy(lt);
    cublasDestroy(blas);
    return 0;
}
