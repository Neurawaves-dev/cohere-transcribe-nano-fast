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

__device__ __forceinline__ float nano_exp_scalar(float x) {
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

__device__ __forceinline__ float block_reduce_sum_par(float v, float* smem) {
    for (int delta = 16; delta > 0; delta /= 2) v += __shfl_down_sync(0xffffffffu, v, delta);
    if ((threadIdx.x % 32) == 0) smem[threadIdx.x / 32] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = smem[0];
        for (int i = 1; i < 4; ++i) s += smem[i];
        smem[0] = s;
    }
    __syncthreads();
    return smem[0];
}
__device__ __forceinline__ float block_reduce_max_par(float v, float* smem) {
    for (int delta = 16; delta > 0; delta /= 2) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, delta));
    if ((threadIdx.x % 32) == 0) smem[threadIdx.x / 32] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = smem[0];
        for (int i = 1; i < 4; ++i) s = fmaxf(s, smem[i]);
        smem[0] = s;
    }
    __syncthreads();
    return smem[0];
}

// current runtime kernels (verbatim)
__global__ void attn_scores_par_kernel(const float* q, const float* K, float* scores,
                                       int heads, int kv_heads, int dim, int key_width,
                                       int lmax, int length, float scale) {
    __shared__ float red[4];
    const int head = blockIdx.x / length;
    const int tt = blockIdx.x % length;
    const int group = heads / kv_heads;
    const int koff = (head / group) * dim;
    const float* qq = q + head * dim;
    const float* kk = K + std::size_t(tt) * key_width + koff;
    float sum = 0.0f;
    for (int d = threadIdx.x; d < dim; d += 128) sum = fmaf(qq[d], kk[d], sum);
    sum = block_reduce_sum_par(sum, red);
    if (threadIdx.x == 0) scores[head * lmax + tt] = sum * scale;
}
__global__ void attn_softmax_par_kernel(float* scores, int heads, int length, int lmax) {
    __shared__ float red[4];
    const int head = blockIdx.x;
    float* row = scores + head * lmax;
    float mx = -1e30f;
    for (int i = threadIdx.x; i < length; i += 128) mx = fmaxf(mx, row[i]);
    mx = block_reduce_max_par(mx, red);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < length; i += 128) {
        const float e = nano_exp_scalar(row[i] - mx);
        row[i] = e;
        sum += e;
    }
    sum = block_reduce_sum_par(sum, red);
    const float inv = 1.0f / sum;
    for (int i = threadIdx.x; i < length; i += 128) row[i] *= inv;
}
__global__ void attn_output_par_kernel(const float* scores, const float* V, float* out,
                                       int heads, int kv_heads, int dim, int key_width,
                                       int lmax, int length) {
    __shared__ float red[4];
    const int head = blockIdx.x / dim;
    const int i = blockIdx.x % dim;
    const int group = heads / kv_heads;
    const int koff = (head / group) * dim;
    const float* sc = scores + head * lmax;
    float acc = 0.0f;
    for (int t = threadIdx.x; t < length; t += 128) {
        acc = fmaf(sc[t], V[std::size_t(t) * key_width + koff + i], acc);
    }
    acc = block_reduce_sum_par(acc, red);
    if (threadIdx.x == 0) out[head * dim + i] = acc;
}

// fused v1: one 256-thread block per head; warp-per-key scores (dim<=64 two-pass lanes),
// parallel softmax over shared scores, split-key AV with smem partials.
__device__ __forceinline__ float block_reduce_sum_8(float v, float* smem) {
    for (int delta = 16; delta > 0; delta /= 2) v += __shfl_down_sync(0xffffffffu, v, delta);
    if ((threadIdx.x % 32) == 0) smem[threadIdx.x / 32] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = smem[0];
        for (int i = 1; i < 8; ++i) s += smem[i];
        smem[0] = s;
    }
    __syncthreads();
    return smem[0];
}
__device__ __forceinline__ float block_reduce_max_8(float v, float* smem) {
    for (int delta = 16; delta > 0; delta /= 2) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, delta));
    if ((threadIdx.x % 32) == 0) smem[threadIdx.x / 32] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = smem[0];
        for (int i = 1; i < 8; ++i) s = fmaxf(s, smem[i]);
        smem[0] = s;
    }
    __syncthreads();
    return smem[0];
}

__global__ void attn_fused_kernel(const float* q, const float* K, const float* V, float* out,
                                  int heads, int kv_heads, int dim, int key_width,
                                  int length, float scale) {
    __shared__ float scores[1024];
    __shared__ float partials[8][128];
    __shared__ float red[8];
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int group = heads / kv_heads;
    const int koff = (head / group) * dim;
    const float* qq = q + head * dim;
    // phase 1: warp-per-key scores
    for (int t = warp; t < length; t += 8) {
        const float* kk = K + std::size_t(t) * key_width + koff;
        float s = 0.f;
        for (int d = lane; d < dim; d += 32) s = fmaf(qq[d], kk[d], s);
        for (int delta = 16; delta > 0; delta /= 2) s += __shfl_down_sync(0xffffffffu, s, delta);
        if (lane == 0) scores[t] = s * scale;
    }
    __syncthreads();
    // phase 2: parallel softmax (scores become exp values, inv applied at the end)
    float mx = -1e30f;
    for (int i = tid; i < length; i += 256) mx = fmaxf(mx, scores[i]);
    mx = block_reduce_max_8(mx, red);
    float sum = 0.f;
    for (int i = tid; i < length; i += 256) {
        const float e = nano_exp_scalar(scores[i] - mx);
        scores[i] = e;
        sum += e;
    }
    sum = block_reduce_sum_8(sum, red);
    __syncthreads();
    // phase 3: split-key AV, lanes cover dims lane and lane+32 (dim==64)
    float a0 = 0.f, a1 = 0.f;
    const float* vbase = V + koff;
    for (int t = warp; t < length; t += 8) {
        const float p = scores[t];
        const float* vv = vbase + std::size_t(t) * key_width;
        a0 = fmaf(p, vv[lane], a0);
        a1 = fmaf(p, vv[lane + 32], a1);
    }
    partials[warp][lane] = a0;
    partials[warp][lane + 32] = a1;
    __syncthreads();
    if (tid < 64) {
        float acc = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += partials[w][tid];
        out[head * dim + tid] = acc / sum;
    }
}


// fused v2: split keys across blocks; block computes local softmax stats +
// unnormalized AV partials; tiny reduce kernel combines chunks.
template<int CHUNK>
__global__ void attn_fused2_kernel(const float* q, const float* K, const float* V,
                                   float* out_partial, float* chunk_max, float* chunk_sum,
                                   int heads, int kv_heads, int dim, int key_width,
                                   int length, float scale, int nchunks) {
    __shared__ float scores[CHUNK];
    __shared__ float partials[8][128];
    __shared__ float red[8];
    const int chunk = blockIdx.x % nchunks;
    const int head = blockIdx.x / nchunks;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int group = heads / kv_heads;
    const int koff = (head / group) * dim;
    const float* qq = q + head * dim;
    const int k0 = chunk * CHUNK;
    const int k1 = min(k0 + CHUNK, length);
    const int nloc = k1 - k0;
    for (int t = warp; t < nloc; t += 8) {
        const float* kk = K + std::size_t(k0 + t) * key_width + koff;
        float s = 0.f;
        for (int d = lane; d < dim; d += 32) s = fmaf(qq[d], kk[d], s);
        for (int delta = 16; delta > 0; delta /= 2) s += __shfl_down_sync(0xffffffffu, s, delta);
        if (lane == 0) scores[t] = s * scale;
    }
    __syncthreads();
    float mx = -1e30f;
    for (int i = tid; i < nloc; i += 256) mx = fmaxf(mx, scores[i]);
    mx = block_reduce_max_8(mx, red);
    float sum = 0.f;
    for (int i = tid; i < nloc; i += 256) {
        const float e = nano_exp_scalar(scores[i] - mx);
        scores[i] = e;
        sum += e;
    }
    sum = block_reduce_sum_8(sum, red);
    __syncthreads();
    float acc4[4] = {0.f, 0.f, 0.f, 0.f};
    const float* vbase = V + koff;
    for (int t = warp; t < nloc; t += 8) {
        const float pp = scores[t];
        const float* vv = vbase + std::size_t(k0 + t) * key_width;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane + 32 * j;
            if (d < dim) acc4[j] = fmaf(pp, vv[d], acc4[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane + 32 * j;
        if (d < dim) partials[warp][d] = acc4[j];
    }
    __syncthreads();
    if (tid < dim) {
        float acc = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += partials[w][tid];
        out_partial[(std::size_t(blockIdx.x) * 128) + tid] = acc;
    }
    if (tid == 0) {
        chunk_max[blockIdx.x] = mx;
        chunk_sum[blockIdx.x] = sum;
    }
}

__global__ void attn_fused2_reduce(const float* out_partial, const float* chunk_max,
                                   const float* chunk_sum, float* out,
                                   int heads, int dim, int nchunks) {
    const int head = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= dim) return;
    float gmax = -1e30f;
    for (int c = 0; c < nchunks; ++c) gmax = fmaxf(gmax, chunk_max[head * nchunks + c]);
    float total = 0.f, acc = 0.f;
    for (int c = 0; c < nchunks; ++c) {
        const float w = expf(chunk_max[head * nchunks + c] - gmax);
        total += chunk_sum[head * nchunks + c] * w;
        acc += out_partial[(std::size_t(head * nchunks + c) * 128) + d] * w;
    }
    out[head * dim + d] = acc / total;
}

static uint64_t rng_state=0xabcdef123456789ull;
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
    struct Shape{const char* name; int heads,kvh,dim,kw,length;};
    for(auto s : {Shape{"cross315",8,8,128,1024,315}, Shape{"cross650",8,8,128,1024,650}, Shape{"self170",8,4,128,512,170}}){
        const int H=s.heads, KVH=s.kvh, DIM=s.dim, KW=s.kw, LEN=s.length;
        const int LMAX=1024;
        const float scale = 1.0f/std::sqrt((float)DIM);
        std::vector<float> hq((size_t)H*DIM), hK((size_t)LEN*KW), hV((size_t)LEN*KW);
        for(auto& v:hq) v=frandn();
        for(auto& v:hK) v=frandn()*0.3f;
        for(auto& v:hV) v=frandn();
        float *dq,*dK,*dV,*dsc,*dout,*dout2,*dpart,*dcmx,*dcsum;
        const int NCH = (LEN + 127) / 128;
        const int NCH64 = (LEN + 63) / 64;
        const int NCH256 = (LEN + 255) / 256;
        CK(cudaMalloc(&dq,(size_t)H*DIM*4)); CK(cudaMalloc(&dK,(size_t)LEN*KW*4));
        CK(cudaMalloc(&dV,(size_t)LEN*KW*4)); CK(cudaMalloc(&dsc,(size_t)H*LMAX*4));
        CK(cudaMalloc(&dout,(size_t)H*DIM*4)); CK(cudaMalloc(&dout2,(size_t)H*DIM*4));
        CK(cudaMalloc(&dpart,(size_t)H*NCH64*128*4)); CK(cudaMalloc(&dcmx,(size_t)H*NCH64*4)); CK(cudaMalloc(&dcsum,(size_t)H*NCH64*4));
        CK(cudaMemcpy(dq,hq.data(),(size_t)H*DIM*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dK,hK.data(),(size_t)LEN*KW*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dV,hV.data(),(size_t)LEN*KW*4,cudaMemcpyHostToDevice));
        auto run_par=[&](float* out){
            attn_scores_par_kernel<<<H*LEN,128>>>(dq,dK,dsc,H,KVH,DIM,KW,LMAX,LEN,scale);
            attn_softmax_par_kernel<<<H,128>>>(dsc,H,LEN,LMAX);
            attn_output_par_kernel<<<H*DIM,128>>>(dsc,dV,out,H,KVH,DIM,KW,LMAX,LEN);
        };
        auto run_fused=[&](float* out){
            attn_fused2_kernel<128><<<H*NCH,256>>>(dq,dK,dV,dpart,dcmx,dcsum,H,KVH,DIM,KW,LEN,scale,NCH);
            attn_fused2_reduce<<<H,128>>>(dpart,dcmx,dcsum,out,H,DIM,NCH);
        };
        auto run_f64=[&](float* out){
            attn_fused2_kernel<64><<<H*NCH64,256>>>(dq,dK,dV,dpart,dcmx,dcsum,H,KVH,DIM,KW,LEN,scale,NCH64);
            attn_fused2_reduce<<<H,128>>>(dpart,dcmx,dcsum,out,H,DIM,NCH64);
        };
        auto run_f256=[&](float* out){
            attn_fused2_kernel<256><<<H*NCH256,256>>>(dq,dK,dV,dpart,dcmx,dcsum,H,KVH,DIM,KW,LEN,scale,NCH256);
            attn_fused2_reduce<<<H,128>>>(dpart,dcmx,dcsum,out,H,DIM,NCH256);
        };
        // correctness
        run_par(dout); CK(cudaDeviceSynchronize());
        run_fused(dout2); CK(cudaDeviceSynchronize());
        {
            float* dchk; CK(cudaMalloc(&dchk,(size_t)H*DIM*4));
            run_f64(dchk); CK(cudaDeviceSynchronize());
            std::vector<float> a((size_t)H*DIM), b((size_t)H*DIM);
            CK(cudaMemcpy(a.data(),dout,(size_t)H*DIM*4,cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(),dchk,(size_t)H*DIM*4,cudaMemcpyDeviceToHost));
            double mx=0,sse=0,sref=0;
            for(size_t i=0;i<a.size();i++){ double d=b[i]-a[i]; mx=std::max(mx,std::abs(d)); sse+=d*d; sref+=(double)a[i]*a[i]; }
            printf("  acc %s fused64 vs par3: maxdiff %.3g relRMS %.3g\n", s.name, mx, std::sqrt(sse/std::max(sref,1e-300)));
            CK(cudaFree(dchk));
        }
        {
            float* dchk; CK(cudaMalloc(&dchk,(size_t)H*DIM*4));
            run_f256(dchk); CK(cudaDeviceSynchronize());
            std::vector<float> a((size_t)H*DIM), b((size_t)H*DIM);
            CK(cudaMemcpy(a.data(),dout,(size_t)H*DIM*4,cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(),dchk,(size_t)H*DIM*4,cudaMemcpyDeviceToHost));
            double mx=0,sse=0,sref=0;
            for(size_t i=0;i<a.size();i++){ double d=b[i]-a[i]; mx=std::max(mx,std::abs(d)); sse+=d*d; sref+=(double)a[i]*a[i]; }
            printf("  acc %s fused256 vs par3: maxdiff %.3g relRMS %.3g\n", s.name, mx, std::sqrt(sse/std::max(sref,1e-300)));
            CK(cudaFree(dchk));
        }
        {
            std::vector<float> a((size_t)H*DIM), b((size_t)H*DIM);
            CK(cudaMemcpy(a.data(),dout,(size_t)H*DIM*4,cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(),dout2,(size_t)H*DIM*4,cudaMemcpyDeviceToHost));
            double mx=0,sse=0,sref=0;
            for(size_t i=0;i<a.size();i++){ double d=b[i]-a[i]; mx=std::max(mx,std::abs(d)); sse+=d*d; sref+=(double)a[i]*a[i]; }
            printf("  acc %s fused vs par3: maxdiff %.3g relRMS %.3g\n", s.name, mx, std::sqrt(sse/std::max(sref,1e-300)));
        }
        std::vector<double> tp,tf,t64,t256;
        const int REPS=41;
        for(int r=0;r<REPS;r++){
            int ord=r%4;
            for(int step=0;step<4;step++){
                int which=(ord+step)%4;
                double t=now();
                if(which==0){ run_par(dout); CK(cudaDeviceSynchronize()); tp.push_back(now()-t); }
                else if(which==1){ run_fused(dout); CK(cudaDeviceSynchronize()); tf.push_back(now()-t); }
                else if(which==2){ run_f64(dout); CK(cudaDeviceSynchronize()); t64.push_back(now()-t); }
                else { run_f256(dout); CK(cudaDeviceSynchronize()); t256.push_back(now()-t); }
            }
        }
        printf("%s (len=%d kw=%d kvh=%d): par3 %.1f us | f128 %.1f us (x%.3f vs par) | f64 %.1f us (x%.3f vs f128) | f256 %.1f us (x%.3f vs f128)\n",
               s.name, LEN, KW, KVH, med(tp)*1e6, med(tf)*1e6, med(tf)/med(tp), med(t64)*1e6, med(t64)/med(tf), med(t256)*1e6, med(t256)/med(tf));
        CK(cudaFree(dq)); CK(cudaFree(dK)); CK(cudaFree(dV)); CK(cudaFree(dsc)); CK(cudaFree(dout)); CK(cudaFree(dout2));
        CK(cudaFree(dpart)); CK(cudaFree(dcmx)); CK(cudaFree(dcsum));
    }
    return 0;
}
