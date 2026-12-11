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

// current-runtime QK norm kernels (copies)
__global__ void qknorm_rope_seq_kernel(float* x, const float* w, const float* cosines,
                                       const float* sines, int heads, int head_dim,
                                       int stride_cols, float eps, int pos_offset) {
    __shared__ float red[4];
    const int head = blockIdx.x % heads;
    const int row = blockIdx.x / heads;
    float* seg = x + std::size_t(row) * stride_cols + head * head_dim;
    float s = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) s = __fadd_rn(s, __fmul_rn(seg[i], seg[i]));
    s = block_reduce_sum_par(s, red);
    const float scale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(s, static_cast<float>(head_dim)), eps)));
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) seg[i] = __fmul_rn(__fmul_rn(seg[i], scale), w[i]);
    __syncthreads();
    const float* crow = cosines + std::size_t(row + pos_offset) * (head_dim / 2);
    const float* srow = sines + std::size_t(row + pos_offset) * (head_dim / 2);
    for (int j = threadIdx.x; j < head_dim / 2; j += blockDim.x) {
        const float a = seg[j];
        const float b = seg[j + head_dim / 2];
        seg[j] = __fsub_rn(__fmul_rn(a, crow[j]), __fmul_rn(b, srow[j]));
        seg[j + head_dim / 2] = __fadd_rn(__fmul_rn(b, crow[j]), __fmul_rn(a, srow[j]));
    }
}
__global__ void qknorm_seq_kernel(float* x, const float* w, int heads, int head_dim,
                                  int stride_cols, float eps) {
    __shared__ float red[4];
    const int head = blockIdx.x % heads;
    const int row = blockIdx.x / heads;
    float* seg = x + std::size_t(row) * stride_cols + head * head_dim;
    float s = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) s = __fadd_rn(s, __fmul_rn(seg[i], seg[i]));
    s = block_reduce_sum_par(s, red);
    const float scale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(s, static_cast<float>(head_dim)), eps)));
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) seg[i] = __fmul_rn(__fmul_rn(seg[i], scale), w[i]);
}

// fused2 (chunk128) plain — current integrated kernel body
__global__ void attn_fused2_kernel(const float* q, const float* K, const float* V,
                                   float* out_partial, float* chunk_max, float* chunk_sum,
                                   int heads, int kv_heads, int dim, int key_width,
                                   int length, float scale, int nchunks) {
    __shared__ float scores[128];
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
    const int k0 = chunk * 128;
    const int k1 = min(k0 + 128, length);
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

// fused2 + Q norm(/rope) in phase0 from lane registers
template<bool ROPE>
__global__ void attn_fused2q_kernel(const float* q, const float* K, const float* V,
                                   float* out_partial, float* chunk_max, float* chunk_sum,
                                   const float* qn_w, const float* cos_row, const float* sin_row, float eps,
                                   int heads, int kv_heads, int dim, int key_width,
                                   int length, float scale, int nchunks) {
    __shared__ float scores[128];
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
    // phase0: per-lane q registers (dims lane+32j), ssq, norm, optional rope
    float qv[4];
    float ssq = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane + 32 * j;
        qv[j] = (d < dim) ? qq[d] : 0.f;
        ssq = __fadd_rn(ssq, __fmul_rn(qv[j], qv[j]));
    }
    for (int delta = 16; delta > 0; delta /= 2) ssq += __shfl_down_sync(0xffffffffu, ssq, delta);
    ssq = __shfl_sync(0xffffffffu, ssq, 0);
    const float nscale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ssq, static_cast<float>(dim)), eps)));
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane + 32 * j;
        if (d < dim) qv[j] = __fmul_rn(__fmul_rn(qv[j], nscale), qn_w[d]);
    }
    if (ROPE) {
        #pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int d0 = lane + 32 * jj;
            if (d0 < dim / 2) {
                const float a = qv[jj];
                const float b = qv[jj + 2];
                const float c = cos_row[d0];
                const float s = sin_row[d0];
                qv[jj] = __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s));
                qv[jj + 2] = __fadd_rn(__fmul_rn(b, c), __fmul_rn(a, s));
            }
        }
    }
    const int k0 = chunk * 128;
    const int k1 = min(k0 + 128, length);
    const int nloc = k1 - k0;
    for (int t = warp; t < nloc; t += 8) {
        const float* kk = K + std::size_t(k0 + t) * key_width + koff;
        float s = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane + 32 * j;
            if (d < dim) s = fmaf(qv[j], kk[d], s);
        }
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
    const float EPS = 1e-5f;
    struct Shape{const char* name; int heads,kvh,dim,kw,length; bool rope;};
    for(auto s : {Shape{"self170",8,4,128,512,170,true}, Shape{"cross315",8,8,128,1024,315,false}}){
        const int H=s.heads, KVH=s.kvh, DIM=s.dim, KW=s.kw, LEN=s.length;
        const float scale = 1.0f/std::sqrt((float)DIM);
        const int NCH = (LEN + 127) / 128;
        std::vector<float> hq((size_t)H*DIM), hK((size_t)LEN*KW), hV((size_t)LEN*KW), hqn(DIM), hcos(DIM/2), hsin(DIM/2);
        for(auto& v:hq) v=frandn();
        for(auto& v:hK) v=frandn()*0.3f;
        for(auto& v:hV) v=frandn();
        for(auto& v:hqn) v=std::max(0.1f, 1.0f+0.3f*frandn());
        for(int j=0;j<DIM/2;j++){ hcos[j]=cosf(j*0.01f); hsin[j]=sinf(j*0.01f); }
        float *dq,*dqorig,*dK,*dV,*dqnor,*dcos,*dsin,*dout,*dref,*dpart,*dcmx,*dcsum;
        CK(cudaMalloc(&dq,(size_t)H*DIM*4)); CK(cudaMalloc(&dqorig,(size_t)H*DIM*4));
        CK(cudaMalloc(&dK,(size_t)LEN*KW*4)); CK(cudaMalloc(&dV,(size_t)LEN*KW*4));
        CK(cudaMalloc(&dqnor,(size_t)DIM*4)); CK(cudaMalloc(&dcos,(size_t)(DIM/2)*4)); CK(cudaMalloc(&dsin,(size_t)(DIM/2)*4));
        CK(cudaMalloc(&dout,(size_t)H*DIM*4)); CK(cudaMalloc(&dref,(size_t)H*DIM*4));
        CK(cudaMalloc(&dpart,(size_t)H*NCH*128*4)); CK(cudaMalloc(&dcmx,(size_t)H*NCH*4)); CK(cudaMalloc(&dcsum,(size_t)H*NCH*4));
        CK(cudaMemcpy(dq,hq.data(),(size_t)H*DIM*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dqorig,hq.data(),(size_t)H*DIM*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dK,hK.data(),(size_t)LEN*KW*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dV,hV.data(),(size_t)LEN*KW*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dqnor,hqn.data(),(size_t)DIM*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dcos,hcos.data(),(size_t)(DIM/2)*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dsin,hsin.data(),(size_t)(DIM/2)*4,cudaMemcpyHostToDevice));
        auto restore_q=[&](){ CK(cudaMemcpyAsync(dq,dqorig,(size_t)H*DIM*4,cudaMemcpyDeviceToDevice,0)); CK(cudaDeviceSynchronize()); };
        auto run_sep=[&](float* out){
            if (s.rope) qknorm_rope_seq_kernel<<<H,128>>>(dq,dqnor,dcos,dsin,H,DIM,H*DIM,EPS,0);
            else qknorm_seq_kernel<<<H,128>>>(dq,dqnor,H,DIM,H*DIM,EPS);
            attn_fused2_kernel<<<H*NCH,256>>>(dq,dK,dV,dpart,dcmx,dcsum,H,KVH,DIM,KW,LEN,scale,NCH);
            attn_fused2_reduce<<<H,128>>>(dpart,dcmx,dcsum,out,H,DIM,NCH);
        };
        auto run_fusedq=[&](float* out){
            if (s.rope) attn_fused2q_kernel<true><<<H*NCH,256>>>(dq,dK,dV,dpart,dcmx,dcsum,dqnor,dcos,dsin,EPS,H,KVH,DIM,KW,LEN,scale,NCH);
            else attn_fused2q_kernel<false><<<H*NCH,256>>>(dq,dK,dV,dpart,dcmx,dcsum,dqnor,nullptr,nullptr,EPS,H,KVH,DIM,KW,LEN,scale,NCH);
            attn_fused2_reduce<<<H,128>>>(dpart,dcmx,dcsum,out,H,DIM,NCH);
        };
        // correctness: sep (reference) vs fusedq
        restore_q(); run_sep(dref); CK(cudaDeviceSynchronize());
        restore_q(); run_fusedq(dout); CK(cudaDeviceSynchronize());
        {
            std::vector<float> a((size_t)H*DIM), b((size_t)H*DIM);
            CK(cudaMemcpy(a.data(),dref,a.size()*4,cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(),dout,b.size()*4,cudaMemcpyDeviceToHost));
            double mx=0,sse=0,sref=0;
            for(size_t i=0;i<a.size();i++){ double d=b[i]-a[i]; mx=std::max(mx,std::abs(d)); sse+=d*d; sref+=(double)a[i]*a[i]; }
            printf("  acc %s fusedQ vs sep: maxdiff %.3g relRMS %.3g\n", s.name, mx, std::sqrt(sse/std::max(sref,1e-300)));
        }
        std::vector<double> tsep,tfq;
        const int REPS=41;
        for(int r=0;r<REPS;r++){
            int ord=r%2;
            for(int step=0;step<2;step++){
                int which=(ord+step)%2;
                double t=now();
                if(which==0){ restore_q(); t=now(); run_sep(dout); CK(cudaDeviceSynchronize()); tsep.push_back(now()-t); }
                else { run_fusedq(dout); CK(cudaDeviceSynchronize()); tfq.push_back(now()-t); }
            }
        }
        printf("%s (len=%d rope=%d): sep(qknorm+fused2) %.1f us | fusedQ %.1f us (x%.3f)\n",
               s.name, LEN, (int)s.rope, med(tsep)*1e6, med(tfq)*1e6, med(tfq)/med(tsep));
        CK(cudaFree(dq)); CK(cudaFree(dqorig)); CK(cudaFree(dK)); CK(cudaFree(dV)); CK(cudaFree(dqnor));
        CK(cudaFree(dcos)); CK(cudaFree(dsin)); CK(cudaFree(dout)); CK(cudaFree(dref));
        CK(cudaFree(dpart)); CK(cudaFree(dcmx)); CK(cudaFree(dcsum));
    }
    return 0;
}
