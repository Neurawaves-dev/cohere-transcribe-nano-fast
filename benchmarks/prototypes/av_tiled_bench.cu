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


// Register-blocked AV: block tile [64 rows x 64 dims], K-tile 32 staged in shared,
// thread microtile 4x4. Grid: heads * ceil(T/64) * 2 blocks of 256 threads.
__global__ void av_tiled_kernel(const float* P, const float* V, float* O,
                                int T, int H, int HD, int D, int tiles_t){
    __shared__ float As[64][36];
    __shared__ float Bs[32][68];
    const int head = blockIdx.x / (tiles_t * 2);
    const int rem = blockIdx.x % (tiles_t * 2);
    const int tile_t = rem / 2;
    const int tile_d = rem % 2;
    const int tid = threadIdx.x;
    const int t0 = tile_t * 64;
    const int d0 = tile_d * 64;
    const float* Phead = P + std::size_t(head) * T * T;
    const float* Vhead = V + head * HD;
    const int trow = (tid / 16) * 4;
    const int tcol = (tid % 16) * 4;
    float acc[4][4] = {};
    for (int kb = 0; kb < T; kb += 32) {
        for (int idx = tid; idx < 64 * 32; idx += 256) {
            const int r = idx / 32, k = idx % 32;
            const int gt = t0 + r, gk = kb + k;
            As[r][k] = (gt < T && gk < T) ? Phead[std::size_t(gt) * T + gk] : 0.f;
        }
        for (int idx = tid; idx < 32 * 64; idx += 256) {
            const int k = idx / 64, d = idx % 64;
            const int gk = kb + k;
            Bs[k][d] = (gk < T && d0 + d < HD) ? Vhead[std::size_t(gk) * D + d0 + d] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            float af[4], bf[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) af[i] = As[trow + i][kk];
            #pragma unroll
            for (int j = 0; j < 4; ++j) bf[j] = Bs[kk][tcol + j];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(af[i], bf[j], acc[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gt = t0 + trow + i;
        if (gt >= T) continue;
        float* op = O + std::size_t(gt) * D + head * HD + d0 + tcol;
        if (d0 + tcol + 3 < HD) {
            *reinterpret_cast<float4*>(op) = float4{acc[i][0], acc[i][1], acc[i][2], acc[i][3]};
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                if (d0 + tcol + j < HD) op[j] = acc[i][j];
        }
    }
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
        auto run_tiled=[&](){ const int tt64=(T+63)/64; av_tiled_kernel<<<H*tt64*2,256>>>(dP,dV,dO2,T,H,HD,D,tt64); };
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
        {
            run_tiled(); CK(cudaDeviceSynchronize());
            std::vector<float> a((size_t)T*D), b((size_t)T*D);
            CK(cudaMemcpy(a.data(),dO,a.size()*4,cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(),dO2,b.size()*4,cudaMemcpyDeviceToHost));
            double mx=0,sse=0,sref=0;
            for(size_t i=0;i<a.size();i++){ double d=b[i]-a[i]; mx=std::max(mx,std::abs(d)); sse+=d*d; sref+=(double)a[i]*a[i]; }
            printf("  acc T=%d tiled vs LtAV: maxdiff %.3g relRMS %.3g\n", T, mx, std::sqrt(sse/std::max(sref,1e-300)));
        }
        std::vector<double> tlt,tcu,ttd;
        const int REPS=41;
        for(int r=0;r<REPS;r++){
            int ord=r%3;
            for(int step=0;step<3;step++){
                int which=(ord+step)%3;
                double t=now();
                if(which==0){ if(run_lt()==CUBLAS_STATUS_SUCCESS){ CK(cudaDeviceSynchronize()); tlt.push_back(now()-t); } }
                else if(which==1){ run_cust(); CK(cudaDeviceSynchronize()); tcu.push_back(now()-t); }
                else { run_tiled(); CK(cudaDeviceSynchronize()); ttd.push_back(now()-t); }
            }
        }
        printf("T=%d AV only: Lt %.1f us (%.0f GF) | custom %.1f us (x%.3f, %.0f GF) | tiled %.1f us (x%.3f vs Lt, %.0f GF)\n",
               T, med(tlt)*1e6, flops/med(tlt)/1e9, med(tcu)*1e6, med(tcu)/med(tlt), flops/med(tcu)/1e9, med(ttd)*1e6, med(ttd)/med(tlt), flops/med(ttd)/1e9);
        arm.destroy();
        CK(cudaFree(dP)); CK(cudaFree(dV)); CK(cudaFree(dO)); CK(cudaFree(dO2));
    }
    CK(cudaFree(ws));
    cublasLtDestroy(lt);
    cublasDestroy(blas);
    return 0;
}
