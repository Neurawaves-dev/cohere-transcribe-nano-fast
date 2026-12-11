#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cuda_runtime.h>
#include <cufft.h>
#include <cublas_v2.h>
#include <cublasLt.h>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){printf("cuda err line %d: %s\n",__LINE__,cudaGetErrorString(e));exit(1);}}while(0)
#define CKF(x) do{auto e=(x);if(e!=CUFFT_SUCCESS){printf("cufft err line %d: %d\n",__LINE__,(int)e);exit(1);}}while(0)
#define CKB(x) do{auto e=(x);if(e!=CUBLAS_STATUS_SUCCESS){printf("cublas err line %d: %d\n",__LINE__,(int)e);exit(1);}}while(0)

__global__ void frame_kernel(const float* pcm, const float* window, float* fft_in, int n, int frames){
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = frames * 512;
    if (idx >= total) return;
    const int t = idx / 512;
    const int k = idx % 512;
    float v = 0.f;
    if (k >= 56 && k < 456) {
        const int i = t * 160 - 200 + (k - 56);
        if (i >= 0 && i < n) {
            const float e = (i == 0) ? pcm[0] : pcm[i] - 0.97f * pcm[i - 1];
            v = e * window[k - 56];
        }
    }
    fft_in[idx] = v;
}

__global__ void powers_kernel(const float2* spec, float* powers, int total){
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float2 c = spec[idx];
    powers[idx] = c.x * c.x + c.y * c.y;
}

__global__ void log_kernel(float* mel, int total){
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    mel[idx] = logf(mel[idx] + 0x1p-24f);
}

// per-bin normalization (double accumulation, block per bin)
__global__ void norm_kernel(float* mel, int frames){
    __shared__ double red[256];
    const int j = blockIdx.x;
    double s = 0.0;
    for (int t = threadIdx.x; t < frames; t += 256) s += (double)mel[t * 128 + j];
    red[threadIdx.x] = s; __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    const double mean = (threadIdx.x == 0) ? red[0] / frames : 0.0;
    __shared__ double sh_mean, sh_inv;
    if (threadIdx.x == 0) sh_mean = mean;
    __syncthreads();
    double ss = 0.0;
    for (int t = threadIdx.x; t < frames; t += 256) {
        const double d = (double)mel[t * 128 + j] - sh_mean;
        ss += d * d;
    }
    red[threadIdx.x] = ss; __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) sh_inv = 1.0 / (sqrt(red[0] / (frames - 1)) + 1e-5);
    __syncthreads();
    const float inv = (float)sh_inv;
    const float meanf = (float)sh_mean;
    for (int t = threadIdx.x; t < frames; t += 256) {
        float& v = mel[t * 128 + j];
        v = (float)(((double)v - sh_mean) * sh_inv);
        (void)inv; (void)meanf;
    }
}

static std::vector<float> read_bin(const char* path){
    FILE* f = fopen(path, "rb");
    if (!f) { printf("missing %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<float> v(sz / 4);
    if (fread(v.data(), 4, v.size(), f) != v.size()) { printf("short read %s\n", path); exit(1); }
    fclose(f);
    return v;
}

int main(){
    setvbuf(stdout,nullptr,_IOLBF,0);
    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    const int FFTN=512, BINS=257, HOP=160;
    std::vector<float> window = read_bin("/tmp/opencode/logmel/window.bin");
    std::vector<float> fb = read_bin("/tmp/opencode/logmel/fb.bin"); // [128][257]
    // transposed fb for Lt NN: Wt[k*128+n] = fb[n*257+k]
    std::vector<float> fbT(128*257);
    for (int n = 0; n < 128; ++n)
        for (int k = 0; k < 257; ++k) fbT[k*128+n] = fb[n*257+k];

    cublasLtHandle_t lt; if(cublasLtCreate(&lt)!=CUBLAS_STATUS_SUCCESS) return 1;
    void* ws=nullptr; const std::size_t WS=8ull<<20; CK(cudaMalloc(&ws,WS));
    float *dwin, *dfb;
    CK(cudaMalloc(&dwin,400*4)); CK(cudaMalloc(&dfb,(size_t)128*257*4));
    CK(cudaMemcpy(dwin,window.data(),400*4,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dfb,fbT.data(),(size_t)128*257*4,cudaMemcpyHostToDevice));

    // NN Lt desc for mel GEMM: A=fbT col [128,257] ld128 opN; B=powers col [257,frames] ld257; C=mel col [128,frames] ld128
    // (frames varies per clip: desc created per shape below)

    for (const char* tag : {"el", "ko"}) {
        char pathbuf[256];
        snprintf(pathbuf,sizeof(pathbuf),"/tmp/opencode/logmel/pcm_%s.bin",tag);
        std::vector<float> pcm = read_bin(pathbuf);
        snprintf(pathbuf,sizeof(pathbuf),"/tmp/opencode/logmel/melref_%s.bin",tag);
        std::vector<float> ref = read_bin(pathbuf);
        const int n = (int)pcm.size();
        const int frames = n / HOP;
        float *dpcm, *dfftin, *dpw, *dmel;
        cufftComplex* dspec;
        CK(cudaMalloc(&dpcm,(size_t)n*4));
        CK(cudaMalloc(&dfftin,(size_t)frames*FFTN*4));
        CK(cudaMalloc(&dspec,(size_t)frames*BINS*sizeof(cufftComplex)));
        CK(cudaMalloc(&dpw,(size_t)frames*BINS*4));
        CK(cudaMalloc(&dmel,(size_t)frames*128*4));
        cufftHandle plan;
        CKF(cufftPlan1d(&plan, FFTN, CUFFT_R2C, frames));
        // Lt NN desc for this frames value
        cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t Ad,Bd,Cd;
        cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F);
        cublasOperation_t ta=CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta));
        cublasLtMatrixLayoutCreate(&Ad,CUDA_R_32F,128,257,128);
        cublasLtMatrixLayoutCreate(&Bd,CUDA_R_32F,257,frames,257);
        cublasLtMatrixLayoutCreate(&Cd,CUDA_R_32F,128,frames,128);
        cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulHeuristicResult_t res[16]; int nret=0;
        cublasLtMatmulAlgoGetHeuristic(lt,op,Ad,Bd,Cd,Cd,pref,16,res,&nret);
        cublasLtMatmulPreferenceDestroy(pref);
        float alpha=1.f, beta=0.f;
        auto run_pipeline = [&](){
            CK(cudaMemcpy(dpcm, pcm.data(), (size_t)n*4, cudaMemcpyHostToDevice));
            const int totfft = frames*FFTN;
            frame_kernel<<<(totfft+255)/256,256>>>(dpcm, dwin, dfftin, n, frames);
            CKF(cufftExecR2C(plan, dfftin, dspec));
            powers_kernel<<<(frames*BINS+255)/256,256>>>((const float2*)dspec, dpw, frames*BINS);
            // timed algo pick is done once by heuristic[0] run correctness-checked below; use best of first few via simple timing at setup
            cublasLtMatmul(lt,op,&alpha,dfb,Ad,dpw,Bd,&beta,dmel,Cd,dmel,Cd,&res[0].algo,ws,WS,nullptr);
            log_kernel<<<(frames*128+255)/256,256>>>(dmel, frames*128);
            norm_kernel<<<128,256>>>(dmel, frames);
        };
        // algo timed pick (setup, untimed): try all returned, keep best in res[0] slot copy
        {
            cublasLtMatmulAlgo_t best=res[0].algo; double bestms=1e30;
            for(int i=0;i<nret;i++){
                auto run=[&](){ return cublasLtMatmul(lt,op,&alpha,dfb,Ad,dpw,Bd,&beta,dmel,Cd,dmel,Cd,&res[i].algo,ws,WS,nullptr); };
                if(run()!=CUBLAS_STATUS_SUCCESS){ cudaGetLastError(); continue; }
                CK(cudaDeviceSynchronize());
                std::vector<double> tt;
                for(int r=0;r<5;r++){ double t=now(); run(); CK(cudaDeviceSynchronize()); tt.push_back(now()-t); }
                double m=med(tt);
                if(m<bestms){bestms=m;best=res[i].algo;}
            }
            res[0].algo=best;
            printf("%s mel-gemm pick %.3f ms (returned %d)\n", tag, bestms*1e3, nret);
        }
        // correctness
        run_pipeline(); CK(cudaDeviceSynchronize());
        std::vector<float> got((size_t)frames*128);
        CK(cudaMemcpy(got.data(), dmel, (size_t)frames*128*4, cudaMemcpyDeviceToHost));
        {
            double mx=0,sse=0,sref=0;
            for(size_t i=0;i<ref.size();i++){ double d=got[i]-ref[i]; mx=std::max(mx,std::abs(d)); sse+=d*d; sref+=(double)ref[i]*ref[i]; }
            printf("  acc %s device-logmel vs host-ref: maxdiff %.3g relRMS %.3g\n", tag, mx, std::sqrt(sse/sref));
        }
        // timing
        for(int i=0;i<5;i++){ run_pipeline(); }
        CK(cudaDeviceSynchronize());
        std::vector<double> tt;
        for(int r=0;r<31;r++){ double t=now(); run_pipeline(); CK(cudaDeviceSynchronize()); tt.push_back(now()-t); }
        printf("%s device logmel full pipeline: median %.3f ms (host features stage measured 7-14 ms/clip in situ)\n", tag, med(tt)*1e3);
        // stage breakdown: frame+fft+powers vs rest approximate by timing sub-pipeline without H2D? skip
        CKF(cufftDestroy(plan));
        cublasLtMatrixLayoutDestroy(Ad); cublasLtMatrixLayoutDestroy(Bd); cublasLtMatrixLayoutDestroy(Cd); cublasLtMatmulDescDestroy(op);
        CK(cudaFree(dpcm)); CK(cudaFree(dfftin)); CK(cudaFree(dspec)); CK(cudaFree(dpw)); CK(cudaFree(dmel));
    }
    CK(cudaFree(dwin)); CK(cudaFree(dfb)); CK(cudaFree(ws));
    cublasLtDestroy(lt);
    return 0;
}
