#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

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

__global__ void attn_scores_seq_kernel(const float* q, const float* K, float* scores,
                                       int rows, int heads, int kv_heads, int dim, int past,
                                       int key_width, int lmax) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(rows) * heads * lmax;
    if (idx >= total) return;
    const int tt = static_cast<int>(idx % lmax);
    const int tmp = static_cast<int>(idx / lmax);
    const int head = tmp % heads;
    const int row = tmp / heads;
    const int length = past < 0 ? lmax : past + row + 1;
    float* score = scores + (std::size_t(row) * heads + head) * lmax + tt;
    if (tt >= length) { *score = 0.0f; return; }
    const int group = heads / kv_heads;
    const int koff = (head / group) * dim;
    const float* qq = q + (std::size_t(row) * heads + head) * dim;
    const float* kk = K + std::size_t(tt) * key_width + koff;
    float dot = 0.0f;
    for (int i = 0; i < dim; ++i) dot = __fadd_rn(dot, __fmul_rn(qq[i], kk[i]));
    *score = __fmul_rn(dot, 1.0f / sqrtf(static_cast<float>(dim)));
}

__global__ void attn_softmax_seq_kernel(float* scores, int rows_heads, int length, int lmax) {
    if (threadIdx.x != 0) return;
    float* row = scores + std::size_t(blockIdx.x) * lmax;
    float largest = row[0];
    for (int t = 1; t < length; ++t) largest = fmaxf(largest, row[t]);
    float sum = 0.0f;
    for (int t = 0; t < length; ++t) {
        const float e = nano_exp_scalar(__fsub_rn(row[t], largest));
        row[t] = e;
        sum = __fadd_rn(sum, e);
    }
    for (int t = 0; t < length; ++t) row[t] = __fdiv_rn(row[t], sum);
}

__global__ void attn_output_seq_kernel(const float* scores, const float* V, float* out,
                                       int rows, int heads, int kv_heads, int dim, int past,
                                       int key_width, int lmax) {
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(rows) * heads * dim;
    if (idx >= total) return;
    const int i = static_cast<int>(idx % dim);
    const int tmp = static_cast<int>(idx / dim);
    const int head = tmp % heads;
    const int row = tmp / heads;
    const int group = heads / kv_heads;
    const int koff = (head / group) * dim;
    const int length = past < 0 ? lmax : past + row + 1;
    const float* sc = scores + (std::size_t(row) * heads + head) * lmax;
    float acc = 0.0f;
    for (int t = 0; t < length; ++t) {
        acc = __fadd_rn(acc, __fmul_rn(sc[t], V[std::size_t(t) * key_width + koff + i]));
    }
    out[std::size_t(row) * heads * dim + head * dim + i] = acc;
}

__global__ void silu_mul_kernel(float* gate, const float* up, std::size_t n) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        const float s = __fdiv_rn(1.0f, __fadd_rn(1.0f, nano_exp_scalar(-g)));
        gate[i] = __fmul_rn(g, __fmul_rn(s, up[i]));
    }
}

__global__ void rms_norm_seq_kernel(const float* x, float* y, const float* w, int width, float eps) {
    __shared__ float red[1];
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < width; ++i) s = __fadd_rn(s, __fmul_rn(x[i], x[i]));
        red[0] = s;
    }
    __syncthreads();
    const float scale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(red[0], static_cast<float>(width)), eps)));
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        y[i] = __fmul_rn(__fmul_rn(x[i], scale), w[i]);
    }
}

__global__ void qknorm_rope_seq_kernel(float* x, const float* w, const float* cosines,
                                       const float* sines, int heads, int head_dim,
                                       int stride_cols, float eps, int pos_offset) {
    __shared__ float red[1];
    const int head = blockIdx.x % heads;
    const int row = blockIdx.x / heads;
    float* seg = x + std::size_t(row) * stride_cols + head * head_dim;
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < head_dim; ++i) s = __fadd_rn(s, __fmul_rn(seg[i], seg[i]));
        red[0] = s;
    }
    __syncthreads();
    const float scale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(red[0], static_cast<float>(head_dim)), eps)));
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

// ---------------- host references ----------------
static void host_rms(const float* x, float* y, const float* w, int width, float eps){
    float s=0; for(int i=0;i<width;i++) s+=x[i]*x[i];
    float scale=1.0f/sqrtf(s/width+eps);
    for(int i=0;i<width;i++) y[i]=x[i]*scale*w[i];
}
static void host_qknorm_rope(float* x, const float* w, const float* cosines, const float* sines,
                             int heads, int head_dim, int stride_cols, float eps, int pos_offset){
    for(int head=0;head<heads;head++){
        float* seg=x+head*head_dim;
        float s=0; for(int i=0;i<head_dim;i++) s+=seg[i]*seg[i];
        float scale=1.0f/sqrtf(s/head_dim+eps);
        for(int i=0;i<head_dim;i++) seg[i]=seg[i]*scale*w[i];
        const float* crow=cosines+(size_t)pos_offset*(head_dim/2);
        const float* srow=sines+(size_t)pos_offset*(head_dim/2);
        for(int j=0;j<head_dim/2;j++){
            float a=seg[j], b=seg[j+head_dim/2];
            seg[j]=a*crow[j]-b*srow[j];
            seg[j+head_dim/2]=b*crow[j]+a*srow[j];
        }
    }
}
static void host_attn(const float* q, const float* K, const float* V, float* out,
                      int heads, int kv_heads, int dim, int past, int key_width, int length){
    const int group=heads/kv_heads;
    const float scale=1.0f/sqrtf((float)dim);
    std::vector<float> sc(length);
    for(int head=0;head<heads;head++){
        int koff=(head/group)*dim;
        float mx=-1e30f;
        for(int t=0;t<length;t++){ float d=0; for(int i=0;i<dim;i++) d+=q[head*dim+i]*K[(size_t)t*key_width+koff+i]; sc[t]=d*scale; mx=std::max(mx,sc[t]); }
        float s=0; for(int t=0;t<length;t++){ sc[t]=expf(sc[t]-mx); s+=sc[t]; }
        for(int i=0;i<dim;i++){ float a=0; for(int t=0;t<length;t++) a+=(sc[t]/s)*V[(size_t)t*key_width+koff+i]; out[head*dim+i]=a; }
    }
}

static float* dalloc(size_t n){ float* p; cudaMalloc(&p,n*4); return p; }
static void todev(float* d, const std::vector<float>& h){ cudaMemcpy(d,h.data(),h.size()*4,cudaMemcpyHostToDevice); }
static std::vector<float> tohost(float* d, size_t n){ std::vector<float> h(n); cudaMemcpy(h.data(),d,n*4,cudaMemcpyDeviceToHost); return h; }

int main(){
    // exp scalar vs expf
    {
        double mx=0; float am=0;
        for(float x=-30.f;x<=30.f;x+=0.01f){
            // compute via kernel: reuse silu test below instead; simple host loop over device via silu path not available.
            (void)x;
        }
        (void)mx;(void)am;
    }
    // rms test
    {
        const int W=1024; std::vector<float> x(W), w(W), yref(W), ygot(W);
        for(int i=0;i<W;i++){ x[i]=sinf(i*0.01f)*2.f; w[i]=cosf(i*0.003f); }
        host_rms(x.data(), yref.data(), w.data(), W, 1e-5f);
        float *dx=dalloc(W),*dy=dalloc(W),*dw=dalloc(W);
        todev(dx,x); todev(dw,w);
        rms_norm_seq_kernel<<<1,128>>>(dx,dy,dw,W,1e-5f);
        ygot=tohost(dy,W);
        double mx=0; for(int i=0;i<W;i++) mx=std::max(mx,(double)fabsf(yref[i]-ygot[i]));
        printf("rms_norm_seq maxdiff=%.3g\n", mx);
    }
    // qknorm_rope test: heads=8, dim=128, stride=1024, pos=29
    {
        const int H=8,D=128,S=1024,POS=29;
        std::vector<float> x((size_t)S), w(D), cosT(64*64), sinT(64*64), xref=x, xgot;
        for(size_t i=0;i<x.size();i++) x[i]=sinf(i*0.013f);
        for(int i=0;i<D;i++) w[i]=cosf(i*0.01f);
        for(int t=0;t<64;t++) for(int j=0;j<64;j++){ double inv=pow(10000.0,-2.0*j/D); cosT[t*64+j]=(float)cos(t*inv); sinT[t*64+j]=(float)sin(t*inv); }
        xref=x;
        host_qknorm_rope(xref.data(), w.data(), cosT.data(), sinT.data(), H, D, S, 1e-5f, POS);
        float* dx=dalloc(S); float* dw=dalloc(D); float* dc=dalloc(64*64); float* ds=dalloc(64*64);
        todev(dx,x); todev(dw,w); todev(dc,cosT); todev(ds,sinT);
        qknorm_rope_seq_kernel<<<H,128>>>(dx,dw,dc,ds,H,D,S,1e-5f,POS);
        xgot=tohost(dx,S);
        double mx=0; for(size_t i=0;i<x.size();i++) mx=std::max(mx,(double)fabsf(xref[i]-xgot[i]));
        printf("qknorm_rope_seq maxdiff=%.3g\n", mx);
    }
    // attention trio test: rows=1, heads=8, kv=4, dim=128, past=29, lmax=512(capacity stride), length=30
    {
        const int H=8,KV=4,D=128,KW=KV*D,LMAX=512,PAST=29,LEN=30;
        std::vector<float> q((size_t)H*D), K((size_t)LMAX*KW), V((size_t)LMAX*KW), oref((size_t)H*D), ogot((size_t)H*D);
        for(size_t i=0;i<q.size();i++) q[i]=sinf(i*0.01f);
        for(size_t i=0;i<K.size();i++) K[i]=cosf(i*0.007f)*0.5f;
        for(size_t i=0;i<V.size();i++) V[i]=sinf(i*0.003f);
        host_attn(q.data(),K.data(),V.data(),oref.data(),H,KV,D,PAST,KW,LEN);
        float *dq=dalloc(q.size()),*dK=dalloc(K.size()),*dV=dalloc(V.size()),*do_=dalloc(oref.size()),*dsc=dalloc((size_t)H*LMAX);
        todev(dq,q); todev(dK,K); todev(dV,V);
        attn_scores_seq_kernel<<<(H*LMAX+255)/256,256>>>(dq,dK,dsc,1,H,KV,D,PAST,KW,LMAX);
        attn_softmax_seq_kernel<<<H,32>>>(dsc,H,LEN,LMAX);
        attn_output_seq_kernel<<<(H*D+255)/256,256>>>(dsc,dV,do_,1,H,KV,D,PAST,KW,LMAX);
        ogot=tohost(do_,oref.size());
        double mx=0; for(size_t i=0;i<oref.size();i++) mx=std::max(mx,(double)fabsf(oref[i]-ogot[i]));
        printf("attn_trio_seq maxdiff=%.3g\n", mx);
    }
    // silu test
    {
        const int N=3072; std::vector<float> g(N), u(N), gref(N), ggot;
        for(int i=0;i<N;i++){ g[i]=sinf(i*0.02f)*4.f; u[i]=cosf(i*0.011f); }
        for(int i=0;i<N;i++) gref[i]=g[i]/(1.0f+expf(-g[i]))*u[i];
        ggot=g;
        float *dg=dalloc(N),*du=dalloc(N);
        todev(dg,ggot); todev(du,u);
        silu_mul_kernel<<<(N+255)/256,256>>>(dg,du,N);
        ggot=tohost(dg,N);
        double mx=0; for(int i=0;i<N;i++) mx=std::max(mx,(double)fabsf(gref[i]-ggot[i]));
        printf("silu_mul maxdiff=%.3g\n", mx);
    }
    return 0;
}
