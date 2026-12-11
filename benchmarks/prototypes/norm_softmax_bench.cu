#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cuda_runtime.h>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){printf("cuda err line %d: %s\n",__LINE__,cudaGetErrorString(e));exit(1);}}while(0)

// current rms_norm_rows (128 threads/row)
__global__ void rms_cur(const float* x, float* y, const float* w, int width, float eps) {
    __shared__ float red[128];
    const float* row = x + std::size_t(blockIdx.x) * width;
    float* out = y + std::size_t(blockIdx.x) * width;
    float s = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) s += row[i] * row[i];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    const float scale = rsqrtf(red[0] / width + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x) out[i] = row[i] * scale * w[i];
}

// warp per row (256-thread blocks = 8 rows)
__global__ void rms_warp(const float* x, float* y, const float* w, int width, float eps) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (row >= gridDim.x * 8) return;
    const float* rp = x + std::size_t(row) * width;
    float s = 0.0f;
    for (int i = lane; i < width; i += 32) s += rp[i] * rp[i];
    for (int d = 16; d > 0; d >>= 1) s += __shfl_down_sync(0xffffffffu, s, d);
    s = __shfl_sync(0xffffffffu, s, 0);
    const float scale = rsqrtf(s / width + eps);
    float* out = y + std::size_t(row) * width;
    for (int i = lane; i < width; i += 32) out[i] = rp[i] * scale * w[i];
}

// block 256 threads per row
__global__ void rms_b256(const float* x, float* y, const float* w, int width, float eps) {
    __shared__ float red[256];
    const float* row = x + std::size_t(blockIdx.x) * width;
    float* out = y + std::size_t(blockIdx.x) * width;
    float s = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) s += row[i] * row[i];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    const float scale = rsqrtf(red[0] / width + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x) out[i] = row[i] * scale * w[i];
}

// current batched softmax (128 threads/row, 3 passes)
__global__ void softmax_cur(float* x, int rows) {
    __shared__ float red[128];
    const int head = blockIdx.x / rows;
    const int q = blockIdx.x % rows;
    float* row = x + std::size_t(head) * rows * rows + std::size_t(q) * rows;
    float m = -1e30f;
    for (int i = threadIdx.x; i < rows; i += blockDim.x) m = fmaxf(m, row[i]);
    red[threadIdx.x] = m;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + stride]);
        __syncthreads();
    }
    m = red[0];
    float s = 0.0f;
    for (int i = threadIdx.x; i < rows; i += blockDim.x) {
        const float e = expf(row[i] - m);
        row[i] = e;
        s += e;
    }
    red[threadIdx.x] = s;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv = 1.0f / red[0];
    for (int i = threadIdx.x; i < rows; i += blockDim.x) row[i] *= inv;
}

// online single-pass softmax: registers hold elements, tree-merge (m,s) in shared
__global__ void softmax_online(float* x, int rows) {
    __shared__ float sm[128];
    __shared__ float ss[128];
    const int head = blockIdx.x / rows;
    const int q = blockIdx.x % rows;
    float* row = x + std::size_t(head) * rows * rows + std::size_t(q) * rows;
    float v[8];
    float m = -1e30f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = threadIdx.x + 128 * k;
        v[k] = (i < rows) ? row[i] : -1e30f;
        m = fmaxf(m, v[k]);
    }
    float s = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = threadIdx.x + 128 * k;
        if (i < rows) s += expf(v[k] - m);
    }
    sm[threadIdx.x] = m;
    ss[threadIdx.x] = s;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float nm = fmaxf(sm[threadIdx.x], sm[threadIdx.x + stride]);
            ss[threadIdx.x] = ss[threadIdx.x] * expf(sm[threadIdx.x] - nm) +
                              ss[threadIdx.x + stride] * expf(sm[threadIdx.x + stride] - nm);
            sm[threadIdx.x] = nm;
        }
        __syncthreads();
    }
    const float inv = 1.0f / ss[0];
    const float gm = sm[0];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = threadIdx.x + 128 * k;
        if (i < rows) row[i] = expf(v[k] - gm) * inv;
    }
}

__global__ void copy_kernel(const float4* in, float4* out, std::size_t n){
    std::size_t i = blockIdx.x*(std::size_t)blockDim.x+threadIdx.x;
    std::size_t stride = (std::size_t)gridDim.x*blockDim.x;
    for(; i<n; i+=stride) out[i]=in[i];
}

static uint64_t rng_state=0x123456789abcdefull;
static float frandn(){
    float s=0;
    for(int i=0;i<4;i++){ rng_state^=rng_state>>12; rng_state^=rng_state<<25; rng_state^=rng_state>>27; uint32_t v=(uint32_t)(rng_state*0x2545F4914F6CDD1Dull>>32); s += (v/4294967295.0f-0.5f); }
    return 2.0f*s;
}

int main(){
    setvbuf(stdout,nullptr,_IOLBF,0);
    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    {
        float* wa=nullptr; CK(cudaMalloc(&wa,256ull<<20)); CK(cudaMemset(wa,3,256ull<<20));
        double t0=now();
        while(now()-t0<10.0){ CK(cudaMemsetAsync(wa,3,256ull<<20,nullptr)); CK(cudaDeviceSynchronize()); }
        CK(cudaFree(wa));
    }
    const float EPS = 2.44140625e-10f;
    // RMSNorm shapes
    for (int ROWS : {315, 650}) {
        const int WID = 768;
        std::vector<float> hx((size_t)ROWS*WID), hw(WID);
        for(auto& v:hx) v=frandn()*2.f;
        for(auto& v:hw) v=std::max(0.1f,1.0f+0.3f*frandn());
        float *dx,*dy,*dw,*dy2,*dy3;
        CK(cudaMalloc(&dx,(size_t)ROWS*WID*4)); CK(cudaMalloc(&dy,(size_t)ROWS*WID*4));
        CK(cudaMalloc(&dy2,(size_t)ROWS*WID*4)); CK(cudaMalloc(&dy3,(size_t)ROWS*WID*4));
        CK(cudaMalloc(&dw,(size_t)WID*4));
        CK(cudaMemcpy(dx,hx.data(),hx.size()*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dw,hw.data(),hw.size()*4,cudaMemcpyHostToDevice));
        auto acc_check=[&](float* got_ptr, const char* name){
            std::vector<float> a((size_t)ROWS*WID), b((size_t)ROWS*WID);
            CK(cudaMemcpy(a.data(),dy,a.size()*4,cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(),got_ptr,b.size()*4,cudaMemcpyDeviceToHost));
            double mx=0,sse=0,sref=0;
            for(size_t i=0;i<a.size();i++){ double d=b[i]-a[i]; mx=std::max(mx,std::abs(d)); sse+=d*d; sref+=(double)a[i]*a[i]; }
            printf("  acc rms %s vs cur: maxdiff %.3g relRMS %.3g\n", name, mx, std::sqrt(sse/std::max(sref,1e-300)));
        };
        rms_cur<<<ROWS,128>>>(dx,dy,dw,WID,EPS); CK(cudaDeviceSynchronize());
        rms_warp<<<(ROWS+7)/8,256>>>(dx,dy2,dw,WID,EPS); CK(cudaDeviceSynchronize()); acc_check(dy2,"warp");
        rms_b256<<<ROWS,256>>>(dx,dy3,dw,WID,EPS); CK(cudaDeviceSynchronize()); acc_check(dy3,"b256");
        std::vector<double> t0,t1,t2;
        for(int r=0;r<41;r++){
            int ord=r%3;
            for(int step=0;step<3;step++){
                int which=(ord+step)%3;
                double t=now();
                if(which==0){ rms_cur<<<ROWS,128>>>(dx,dy,dw,WID,EPS); CK(cudaDeviceSynchronize()); t0.push_back(now()-t); }
                else if(which==1){ rms_warp<<<(ROWS+7)/8,256>>>(dx,dy2,dw,WID,EPS); CK(cudaDeviceSynchronize()); t1.push_back(now()-t); }
                else { rms_b256<<<ROWS,256>>>(dx,dy3,dw,WID,EPS); CK(cudaDeviceSynchronize()); t2.push_back(now()-t); }
            }
        }
        printf("rms rows=%d width=%d: cur128 %.1f us | warp %.1f (x%.3f) | b256 %.1f (x%.3f)\n",
               ROWS, WID, med(t0)*1e6, med(t1)*1e6, med(t1)/med(t0), med(t2)*1e6, med(t2)/med(t0));
        CK(cudaFree(dx)); CK(cudaFree(dy)); CK(cudaFree(dy2)); CK(cudaFree(dy3)); CK(cudaFree(dw));
    }
    // Softmax shapes
    for (int T : {315, 650}) {
        const int H=8;
        std::vector<float> hs((size_t)H*T*T);
        for(auto& v:hs) v=frandn()*3.f;
        float *ds,*ds2,*dsref;
        CK(cudaMalloc(&ds,(size_t)H*T*T*4)); CK(cudaMalloc(&ds2,(size_t)H*T*T*4)); CK(cudaMalloc(&dsref,(size_t)H*T*T*4));
        auto restore=[&](float* dst){ CK(cudaMemcpyAsync(dst,ds,(size_t)H*T*T*4,cudaMemcpyDeviceToDevice,0)); CK(cudaDeviceSynchronize()); };
        CK(cudaMemcpy(ds,hs.data(),hs.size()*4,cudaMemcpyHostToDevice));
        softmax_cur<<<H*T,128>>>(ds,T); CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(dsref,ds,(size_t)H*T*T*4,cudaMemcpyDeviceToDevice)); CK(cudaDeviceSynchronize());
        // online into ds2 from restored input
        CK(cudaMemcpy(ds2,hs.data(),(size_t)H*T*T*4,cudaMemcpyHostToDevice));
        softmax_online<<<H*T,128>>>(ds2,T); CK(cudaDeviceSynchronize());
        {
            std::vector<float> a((size_t)H*T*T), b((size_t)H*T*T);
            CK(cudaMemcpy(a.data(),dsref,a.size()*4,cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(),ds2,b.size()*4,cudaMemcpyDeviceToHost));
            double mx=0,sse=0,sref=0;
            for(size_t i=0;i<a.size();i++){ double d=b[i]-a[i]; mx=std::max(mx,std::abs(d)); sse+=d*d; sref+=(double)a[i]*a[i]; }
            printf("  acc softmax online vs cur T=%d: maxdiff %.3g relRMS %.3g\n", T, mx, std::sqrt(sse/std::max(sref,1e-300)));
        }
        std::vector<double> tc,to;
        for(int r=0;r<41;r++){
            int ord=r%2;
            for(int step=0;step<2;step++){
                int which=(ord+step)%2;
                double t=now();
                if(which==0){ restore(ds); t=now(); softmax_cur<<<H*T,128>>>(ds,T); CK(cudaDeviceSynchronize()); tc.push_back(now()-t); }
                else { restore(ds2); t=now(); softmax_online<<<H*T,128>>>(ds2,T); CK(cudaDeviceSynchronize()); to.push_back(now()-t); }
            }
        }
        printf("softmax T=%d: cur %.1f us | online %.1f us (x%.3f)\n", T, med(tc)*1e6, med(to)*1e6, med(to)/med(tc));
        CK(cudaFree(ds)); CK(cudaFree(ds2)); CK(cudaFree(dsref));
    }
    return 0;
}
