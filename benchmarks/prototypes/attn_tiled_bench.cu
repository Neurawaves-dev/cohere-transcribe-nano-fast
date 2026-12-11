#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){printf("cuda err line %d: %s\n",__LINE__,cudaGetErrorString(e));exit(1);}}while(0)
#define CKB(x) do{auto e=(x);if(e!=CUBLAS_STATUS_SUCCESS){printf("cublas err line %d: %d\n",__LINE__,(int)e);exit(1);}}while(0)

// Tiled transpose of K [T][D] -> Kt per head [H][HD][T]
__global__ void transpose_k_all(const float* K, float* Kt, int T, int D, int H, int HD){
    __shared__ float tile[32][32];
    const int head = blockIdx.z;
    const int t0 = blockIdx.y*32;
    const int d0 = blockIdx.x*32;
    for(int idx=threadIdx.x; idx<1024; idx+=blockDim.x){
        const int tx = idx%32;
        const int ty = idx/32;
        if(t0+ty<T && d0+tx<HD) tile[ty][tx]=K[std::size_t(t0+ty)*D + head*HD + d0+tx];
    }
    __syncthreads();
    for(int idx=threadIdx.x; idx<1024; idx+=blockDim.x){
        const int t_off = idx%32;
        const int d_off = idx/32;
        if(t0+t_off<T && d0+d_off<HD) Kt[(std::size_t(head*HD + d0+d_off)*T) + t0+t_off]=tile[t_off][d_off];
    }
}

// Same algorithm as runtime softmax_rows_inplace (128-thread block reduction)
__global__ void softmax_rows_kernel(float* x, int cols) {
    __shared__ float red[128];
    float* row = x + std::size_t(blockIdx.x) * cols;
    float m = -1e30f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) m = fmaxf(m, row[i]);
    red[threadIdx.x] = m;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + stride]);
        __syncthreads();
    }
    m = red[0];
    float s = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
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
    for (int i = threadIdx.x; i < cols; i += blockDim.x) row[i] *= inv;
}

// Batched softmax: blockIdx.x in [0,heads*T); slice stride T*T
__global__ void softmax_rows_batched(float* x, int cols, int T) {
    __shared__ float red[128];
    const int head = blockIdx.x / T;
    const int q = blockIdx.x % T;
    float* row = x + std::size_t(head) * T * T + std::size_t(q) * cols;
    float m = -1e30f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) m = fmaxf(m, row[i]);
    red[threadIdx.x] = m;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + stride]);
        __syncthreads();
    }
    m = red[0];
    float s = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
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
    for (int i = threadIdx.x; i < cols; i += blockDim.x) row[i] *= inv;
}

struct LtArm {
    cublasLtMatmulDesc_t op=nullptr;
    cublasLtMatrixLayout_t Ad=nullptr,Bd=nullptr,Cd=nullptr;
    cublasLtMatmulAlgo_t algo{};
    void destroy(){ if(op){cublasLtMatrixLayoutDestroy(Ad); cublasLtMatrixLayoutDestroy(Bd); cublasLtMatrixLayoutDestroy(Cd); cublasLtMatmulDescDestroy(op);} }
};

static void make_desc(cublasLtMatmulDesc_t& op, int transA){
    cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F);
    cublasOperation_t ta = transA?CUBLAS_OP_T:CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta));
}

static double pick_best(cublasLtHandle_t lt, LtArm& arm, const float* A, const float* B, float* C,
                        void* ws, size_t wssz){
    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    size_t wb=wssz;
    cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wb,sizeof(wb));
    cublasLtMatmulHeuristicResult_t results[16];
    int returned=0;
    auto hs=cublasLtMatmulAlgoGetHeuristic(lt,arm.op,arm.Ad,arm.Bd,arm.Cd,arm.Cd,pref,16,results,&returned);
    cublasLtMatmulPreferenceDestroy(pref);
    if(hs!=CUBLAS_STATUS_SUCCESS||returned==0){printf("heuristic failed %d returned %d\n",(int)hs,returned);exit(1);}
    float alpha=1.f,beta=0.f;
    double bestms=1e30;
    for(int i=0;i<returned;i++){
        auto run=[&](){ return cublasLtMatmul(lt,arm.op,&alpha,A,arm.Ad,B,arm.Bd,&beta,C,arm.Cd,C,arm.Cd,&results[i].algo,ws,wssz,nullptr); };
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


// Fused flash-style attention: warp per query row, shared K/V tiles of 32 keys,
// online softmax. Q/K/V/O are [T][D] row-major; head slice offset h*HD.
__global__ void flash_attn_kernel(const float* Q, const float* K, const float* V, float* O,
                                  int T, int H, int HD, int D, float scale, int tiles) {
    __shared__ float Kt[32][96];
    __shared__ float Vt[32][96];
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int tid = threadIdx.x;
    const int head = blockIdx.x / tiles;
    const int tile_q = blockIdx.x % tiles;
    const int q = tile_q * 8 + warp;
    const bool active = q < T;
    float q0 = 0.f, q1 = 0.f, q2 = 0.f;
    if (active) {
        const float* qp = Q + std::size_t(q) * D + head * HD;
        q0 = qp[lane]; q1 = qp[lane + 32]; q2 = qp[lane + 64];
    }
    float m = -1e30f, l = 0.f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f;
    for (int kb = 0; kb < T; kb += 32) {
        for (int idx = tid; idx < 3072; idx += 256) {
            const int kk = kb + idx / 96;
            const int d = idx % 96;
            float kv = 0.f, vv = 0.f;
            if (kk < T) {
                kv = K[std::size_t(kk) * D + head * HD + d];
                vv = V[std::size_t(kk) * D + head * HD + d];
            }
            Kt[idx / 96][d] = kv;
            Vt[idx / 96][d] = vv;
        }
        __syncthreads();
        for (int kk = 0; kk < 32; ++kk) {
            float part = fmaf(q0, Kt[kk][lane], fmaf(q1, Kt[kk][lane + 32], q2 * Kt[kk][lane + 64]));
            for (int d = 16; d > 0; d >>= 1) part += __shfl_down_sync(0xffffffffu, part, d);
            float score = __shfl_sync(0xffffffffu, part, 0);
            score = (kb + kk < T) ? score * scale : -1e30f;
            const float m_new = fmaxf(m, score);
            const float alpha = expf(m - m_new);
            const float w = expf(score - m_new);
            l = l * alpha + w;
            a0 = a0 * alpha + w * Vt[kk][lane];
            a1 = a1 * alpha + w * Vt[kk][lane + 32];
            a2 = a2 * alpha + w * Vt[kk][lane + 64];
            m = m_new;
        }
        __syncthreads();
    }
    if (active) {
        const float inv = 1.0f / l;
        float* op = O + std::size_t(q) * D + head * HD;
        op[lane] = a0 * inv;
        op[lane + 32] = a1 * inv;
        op[lane + 64] = a2 * inv;
    }
}


// Properly tiled flash-style attention: block per (head, 16-row query tile),
// shared K/V tiles of 32 keys, lane-per-key scores (no shuffle dot),
// warp-per-row online softmax, dim-lane AV accumulation.
__global__ void attn_tiled_kernel(const float* Q, const float* K, const float* V, float* O,
                                  int T, int H, int HD, int D, float scale, int tiles_q) {
    __shared__ float Qs[16][97];
    __shared__ float Ks[32][97];
    __shared__ float Vs[32][97];
    __shared__ float Ss[16][32];
    const int head = blockIdx.x / tiles_q;
    const int tile_q = blockIdx.x % tiles_q;
    const int q0row = tile_q * 16;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    for (int idx = tid; idx < 16 * HD; idx += 256) {
        const int r = idx / HD, d = idx % HD;
        const int gr = q0row + r;
        Qs[r][d] = (gr < T) ? Q[std::size_t(gr) * D + head * HD + d] : 0.f;
    }
    const int r0 = warp * 2;
    const int r1 = r0 + 1;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
    float a0[3] = {0.f, 0.f, 0.f};
    float a1[3] = {0.f, 0.f, 0.f};
    for (int kb = 0; kb < T; kb += 32) {
        for (int idx = tid; idx < 32 * HD; idx += 256) {
            const int kk = idx / HD, d = idx % HD;
            const int gk = kb + kk;
            float kv = 0.f, vv = 0.f;
            if (gk < T) {
                kv = K[std::size_t(gk) * D + head * HD + d];
                vv = V[std::size_t(gk) * D + head * HD + d];
            }
            Ks[kk][d] = kv;
            Vs[kk][d] = vv;
        }
        __syncthreads();
        float s0 = 0.f, s1 = 0.f;
        const int gk = kb + lane;
        if (gk < T) {
            #pragma unroll
            for (int d0 = 0; d0 < HD; d0 += 8) {
                float kf[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) kf[j] = Ks[lane][d0 + j];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s0 = fmaf(Qs[r0][d0 + j], kf[j], s0);
                    s1 = fmaf(Qs[r1][d0 + j], kf[j], s1);
                }
            }
        }
        s0 *= scale; s1 *= scale;
        if (gk >= T) { s0 = -1e30f; s1 = -1e30f; }
        float tm0 = s0, tm1 = s1;
        for (int d = 16; d > 0; d >>= 1) {
            tm0 = fmaxf(tm0, __shfl_down_sync(0xffffffffu, tm0, d));
            tm1 = fmaxf(tm1, __shfl_down_sync(0xffffffffu, tm1, d));
        }
        tm0 = __shfl_sync(0xffffffffu, tm0, 0);
        tm1 = __shfl_sync(0xffffffffu, tm1, 0);
        const float nm0 = fmaxf(m0, tm0), nm1 = fmaxf(m1, tm1);
        const float al0 = expf(m0 - nm0), al1 = expf(m1 - nm1);
        const float e0 = expf(s0 - nm0), e1 = expf(s1 - nm1);
        #pragma unroll
        for (int j = 0; j < 3; ++j) { a0[j] *= al0; a1[j] *= al1; }
        Ss[r0][lane] = e0;
        Ss[r1][lane] = e1;
        float sl0 = e0, sl1 = e1;
        for (int d = 16; d > 0; d >>= 1) {
            sl0 += __shfl_down_sync(0xffffffffu, sl0, d);
            sl1 += __shfl_down_sync(0xffffffffu, sl1, d);
        }
        l0 = l0 * al0 + __shfl_sync(0xffffffffu, sl0, 0);
        l1 = l1 * al1 + __shfl_sync(0xffffffffu, sl1, 0);
        m0 = nm0; m1 = nm1;
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            const float p0 = Ss[r0][kk];
            const float p1 = Ss[r1][kk];
            a0[0] = fmaf(p0, Vs[kk][lane], a0[0]);
            a0[1] = fmaf(p0, Vs[kk][lane + 32], a0[1]);
            a0[2] = fmaf(p0, Vs[kk][lane + 64], a0[2]);
            a1[0] = fmaf(p1, Vs[kk][lane], a1[0]);
            a1[1] = fmaf(p1, Vs[kk][lane + 32], a1[1]);
            a1[2] = fmaf(p1, Vs[kk][lane + 64], a1[2]);
        }
        __syncthreads();
    }
    const float inv0 = 1.0f / l0, inv1 = 1.0f / l1;
    if (q0row + r0 < T) {
        float* op = O + std::size_t(q0row + r0) * D + head * HD;
        op[lane] = a0[0] * inv0; op[lane + 32] = a0[1] * inv0; op[lane + 64] = a0[2] * inv0;
    }
    if (q0row + r1 < T) {
        float* op = O + std::size_t(q0row + r1) * D + head * HD;
        op[lane] = a1[0] * inv1; op[lane + 32] = a1[1] * inv1; op[lane + 64] = a1[2] * inv1;
    }
}

int main(){
    setvbuf(stdout,nullptr,_IOLBF,0);
    {
        float* wa=nullptr; CK(cudaMalloc(&wa,256ull<<20)); CK(cudaMemset(wa,3,256ull<<20));
        double t0=now();
        while(now()-t0<10.0){ CK(cudaMemsetAsync(wa,3,256ull<<20,nullptr)); CK(cudaDeviceSynchronize()); }
        CK(cudaFree(wa));
    }
    cublasHandle_t blas; CKB(cublasCreate(&blas));
    cublasLtHandle_t lt; if(cublasLtCreate(&lt)!=CUBLAS_STATUS_SUCCESS) return 1;
    void* ws=nullptr; const size_t WS=8ull<<20; CK(cudaMalloc(&ws,WS));
    const int H=8, HD=96, D=H*HD;
    const int MAXT=1024;
    const int BUFS=8;
    struct Set { float *Q,*K,*V,*Kt; };
    std::vector<Set> sets(BUFS);
    float *dS,*dO,*dSb;
    CK(cudaMalloc(&dSb,(size_t)H*MAXT*MAXT*sizeof(float)));
    CK(cudaMalloc(&dS,(size_t)MAXT*MAXT*sizeof(float)));
    CK(cudaMalloc(&dO,(size_t)MAXT*D*sizeof(float)));
    uint64_t rng=0x9e3779b97f4a7c15ull;
    auto frand=[&](){ rng^=rng>>12; rng^=rng<<25; rng^=rng>>27; uint64_t v=rng*0x2545F4914F6CDD1Dull; return ((int32_t)(v>>32)%200001-100000)*1e-6f; };
    for(int b=0;b<BUFS;b++){
        auto& st=sets[b];
        CK(cudaMalloc(&st.Q,(size_t)MAXT*D*4)); CK(cudaMalloc(&st.K,(size_t)MAXT*D*4)); CK(cudaMalloc(&st.V,(size_t)MAXT*D*4));
        CK(cudaMalloc(&st.Kt,(size_t)H*HD*MAXT*4));
        std::vector<float> hq((size_t)MAXT*D), hk((size_t)MAXT*D), hv((size_t)MAXT*D);
        for(size_t i=0;i<hq.size();i++){ hq[i]=frand(); hk[i]=frand(); hv[i]=frand(); }
        CK(cudaMemcpy(st.Q,hq.data(),hq.size()*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(st.K,hk.data(),hk.size()*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(st.V,hv.data(),hv.size()*4,cudaMemcpyHostToDevice));
    }
    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    const float scale = 1.0f/std::sqrt((float)HD);
    float alpha=1.f,beta=0.f;
    auto set_batch=[&](cublasLtMatrixLayout_t lay, int64_t stride){
        int32_t bc=H;
        cublasLtMatrixLayoutSetAttribute(lay,CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&bc,sizeof(bc));
        cublasLtMatrixLayoutSetAttribute(lay,CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&stride,sizeof(stride));
    };
    for(int T : {125,313,626}){
        LtArm armScoreTN, armScoreNN, armAv, armScoreTNB, armScoreNNB, armAvB;
        // TN scores: A=Kslice col [HD,T] ld=D opT; B=Qslice [HD,T] ld=D; C [T,T] ld=T
        make_desc(armScoreTN.op,1);
        cublasLtMatrixLayoutCreate(&armScoreTN.Ad,CUDA_R_32F,HD,T,D);
        cublasLtMatrixLayoutCreate(&armScoreTN.Bd,CUDA_R_32F,HD,T,D);
        cublasLtMatrixLayoutCreate(&armScoreTN.Cd,CUDA_R_32F,T,T,T);
        // NN scores: A=Kt packed col [T,HD] ld=T opN; B=Qslice; C [T,T] (identical C layout to TN)
        make_desc(armScoreNN.op,0);
        cublasLtMatrixLayoutCreate(&armScoreNN.Ad,CUDA_R_32F,T,HD,T);
        cublasLtMatrixLayoutCreate(&armScoreNN.Bd,CUDA_R_32F,HD,T,D);
        cublasLtMatrixLayoutCreate(&armScoreNN.Cd,CUDA_R_32F,T,T,T);
        // AV (already NN logical): A=Vslice col [HD,T] ld=D; B=scores [T,T]; C=out slice [HD,T] ld=D
        make_desc(armAv.op,0);
        cublasLtMatrixLayoutCreate(&armAv.Ad,CUDA_R_32F,HD,T,D);
        cublasLtMatrixLayoutCreate(&armAv.Bd,CUDA_R_32F,T,T,T);
        cublasLtMatrixLayoutCreate(&armAv.Cd,CUDA_R_32F,HD,T,D);
        // Batched TN scores: A=K slices stride HD, B=Q slices stride HD, C stride T*T
        make_desc(armScoreTNB.op,1);
        cublasLtMatrixLayoutCreate(&armScoreTNB.Ad,CUDA_R_32F,HD,T,D); set_batch(armScoreTNB.Ad,HD);
        cublasLtMatrixLayoutCreate(&armScoreTNB.Bd,CUDA_R_32F,HD,T,D); set_batch(armScoreTNB.Bd,HD);
        cublasLtMatrixLayoutCreate(&armScoreTNB.Cd,CUDA_R_32F,T,T,T); set_batch(armScoreTNB.Cd,(int64_t)T*T);
        // Batched NN scores: A=Kt packed stride HD*T, B=Q slices, C stride T*T
        make_desc(armScoreNNB.op,0);
        cublasLtMatrixLayoutCreate(&armScoreNNB.Ad,CUDA_R_32F,T,HD,T); set_batch(armScoreNNB.Ad,(int64_t)HD*T);
        cublasLtMatrixLayoutCreate(&armScoreNNB.Bd,CUDA_R_32F,HD,T,D); set_batch(armScoreNNB.Bd,HD);
        cublasLtMatrixLayoutCreate(&armScoreNNB.Cd,CUDA_R_32F,T,T,T); set_batch(armScoreNNB.Cd,(int64_t)T*T);
        // Batched AV: A=V slices stride HD, B=scores stride T*T, C=out slices stride HD
        make_desc(armAvB.op,0);
        cublasLtMatrixLayoutCreate(&armAvB.Ad,CUDA_R_32F,HD,T,D); set_batch(armAvB.Ad,HD);
        cublasLtMatrixLayoutCreate(&armAvB.Bd,CUDA_R_32F,T,T,T); set_batch(armAvB.Bd,(int64_t)T*T);
        cublasLtMatrixLayoutCreate(&armAvB.Cd,CUDA_R_32F,HD,T,D); set_batch(armAvB.Cd,HD);

        auto run_chain = [&](const Set& st, float* O, int mode){
            if(mode==7){
                const int tiles_q=(T+15)/16;
                attn_tiled_kernel<<<H*tiles_q,256>>>(st.Q, st.K, st.V, O, T, H, HD, D, scale, tiles_q);
                return;
            }
            if(mode==6){
                const int tiles=(T+7)/8;
                flash_attn_kernel<<<H*tiles,256>>>(st.Q, st.K, st.V, O, T, H, HD, D, scale, tiles);
                return;
            }
            // mode 0: SGEMM TN scores + SGEMM AV (runtime)
            // mode 1: transpose K + Lt NN scores + SGEMM AV
            // mode 2: transpose K + Lt NN scores + Lt AV
            // mode 3: Lt TN scores + Lt AV (no transpose)
            if(mode==4||mode==5){
                // mode4: batched NN (transpose K) + batched softmax + batched Lt AV
                // mode5: batched TN + batched softmax + batched Lt AV
                if(mode==4){
                    dim3 grid((HD+31)/32,(T+31)/32,H);
                    transpose_k_all<<<grid,256>>>(st.K, st.Kt, T, D, H, HD);
                    CKB(cublasLtMatmul(lt,armScoreNNB.op,&scale,st.Kt,armScoreNNB.Ad,st.Q,armScoreNNB.Bd,&beta,dSb,armScoreNNB.Cd,dSb,armScoreNNB.Cd,&armScoreNNB.algo,ws,WS,nullptr));
                } else {
                    CKB(cublasLtMatmul(lt,armScoreTNB.op,&scale,st.K,armScoreTNB.Ad,st.Q,armScoreTNB.Bd,&beta,dSb,armScoreTNB.Cd,dSb,armScoreTNB.Cd,&armScoreTNB.algo,ws,WS,nullptr));
                }
                softmax_rows_batched<<<H*T,128>>>(dSb,T,T);
                CKB(cublasLtMatmul(lt,armAvB.op,&alpha,st.V,armAvB.Ad,dSb,armAvB.Bd,&beta,O,armAvB.Cd,O,armAvB.Cd,&armAvB.algo,ws,WS,nullptr));
                return;
            }
            if(mode==1||mode==2){
                dim3 grid((HD+31)/32,(T+31)/32,H);
                transpose_k_all<<<grid,256>>>(st.K, st.Kt, T, D, H, HD);
            }
            for(int h=0;h<H;h++){
                if(mode==0){
                    CKB(cublasSgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,T,T,HD,&scale,st.K+h*HD,D,st.Q+h*HD,D,&beta,dS,T));
                } else if(mode==3){
                    CKB(cublasLtMatmul(lt,armScoreTN.op,&scale,st.K+h*HD,armScoreTN.Ad,st.Q+h*HD,armScoreTN.Bd,&beta,dS,armScoreTN.Cd,dS,armScoreTN.Cd,&armScoreTN.algo,ws,WS,nullptr));
                } else {
                    CKB(cublasLtMatmul(lt,armScoreNN.op,&scale,st.Kt+(size_t)h*HD*T,armScoreNN.Ad,st.Q+h*HD,armScoreNN.Bd,&beta,dS,armScoreNN.Cd,dS,armScoreNN.Cd,&armScoreNN.algo,ws,WS,nullptr));
                }
                softmax_rows_kernel<<<T,128>>>(dS,T);
                if(mode==0||mode==1){
                    CKB(cublasSgemm(blas,CUBLAS_OP_N,CUBLAS_OP_N,HD,T,T,&alpha,st.V+h*HD,D,dS,T,&beta,O+h*HD,D));
                } else {
                    CKB(cublasLtMatmul(lt,armAv.op,&alpha,st.V+h*HD,armAv.Ad,dS,armAv.Bd,&beta,O+h*HD,armAv.Cd,O+h*HD,armAv.Cd,&armAv.algo,ws,WS,nullptr));
                }
            }
        };
        double pTN=pick_best(lt,armScoreTN,sets[0].K,sets[0].Q,dS,ws,WS);
        { dim3 grid((HD+31)/32,(T+31)/32,H); transpose_k_all<<<grid,256>>>(sets[0].K, sets[0].Kt, T, D, H, HD); }
        double pNN=pick_best(lt,armScoreNN,sets[0].Kt,sets[0].Q,dS,ws,WS);
        double pAV=pick_best(lt,armAv,sets[0].V,dS,dO,ws,WS);
        double pTNB=pick_best(lt,armScoreTNB,sets[0].K,sets[0].Q,dSb,ws,WS);
        double pNNB=pick_best(lt,armScoreNNB,sets[0].Kt,sets[0].Q,dSb,ws,WS);
        double pAVB=pick_best(lt,armAvB,sets[0].V,dSb,dO,ws,WS);
        CK(cudaDeviceSynchronize());
        const double flops_scores = 2.0*H*T*T*HD;
        printf("T=%d pick(per-head): TN %.0f GF NN %.0f GF AV %.0f GF | batched: TN %.0f GF NN %.0f GF AV %.0f GF\n", T,
               (flops_scores/H)/pTN/1e9, (flops_scores/H)/pNN/1e9,
               (flops_scores/H)/pAV/1e9,
               flops_scores/pTNB/1e9, flops_scores/pNNB/1e9, flops_scores/pAVB/1e9);
        // correctness vs mode0
        run_chain(sets[0],dO,0); CK(cudaDeviceSynchronize());
        std::vector<float> href((size_t)T*D); CK(cudaMemcpy(href.data(),dO,href.size()*4,cudaMemcpyDeviceToHost));
        float* dO2; CK(cudaMalloc(&dO2,(size_t)T*D*4));
        for(int mode=1;mode<=7;mode++){
            run_chain(sets[0],dO2,mode); CK(cudaDeviceSynchronize());
            std::vector<float> hgot((size_t)T*D); CK(cudaMemcpy(hgot.data(),dO2,hgot.size()*4,cudaMemcpyDeviceToHost));
            double mx=0,sse=0,sref=0;
            for(size_t i=0;i<href.size();i++){ double d=hgot[i]-href[i]; mx=std::max(mx,std::abs(d)); sse+=d*d; sref+=href[i]*href[i]; }
            printf("  mode%d maxdiff %.3g relRMS %.3g\n", mode, mx, std::sqrt(sse/std::max(sref,1e-300)));
        }
        CK(cudaFree(dO2));
        std::vector<double> tv[8];
        const int REPS=25;
        for(int r=0;r<REPS;r++){
            int b=r%BUFS;
            int ord=r%8;
            for(int step=0;step<8;step++){
                int mode=(ord+step)%8;
                double t=now();
                run_chain(sets[b],dO,mode);
                CK(cudaDeviceSynchronize());
                tv[mode].push_back(now()-t);
            }
        }
        const double total_flops=4.0*H*T*T*HD;
        printf("T=%d chain/layer: SGEMM %.3f ms | NN+SGEMM %.3f (x%.3f) | NN+LtAV %.3f (x%.3f) | LtTN+LtAV %.3f (x%.3f) | BatchNN %.3f (x%.3f) | BatchTN %.3f (x%.3f)\n",
               T, med(tv[0])*1e3, med(tv[1])*1e3, med(tv[1])/med(tv[0]), med(tv[2])*1e3, med(tv[2])/med(tv[0]), med(tv[3])*1e3, med(tv[3])/med(tv[0]), med(tv[4])*1e3, med(tv[4])/med(tv[0]), med(tv[5])*1e3, med(tv[5])/med(tv[0]));
        printf("T=%d flash %.3f ms (x%.3f vs BatchTN, %.0f GF) | BatchTN %.3f ms\n",
               T, med(tv[6])*1e3, med(tv[6])/med(tv[5]), (2.0*2*H*T*T*HD)/med(tv[6])/1e9, med(tv[5])*1e3);
        printf("T=%d tiled %.3f ms (x%.3f vs BatchTN, %.0f GF)\n",
               T, med(tv[7])*1e3, med(tv[7])/med(tv[5]), (2.0*2*H*T*T*HD)/med(tv[7])/1e9);
        armScoreTN.destroy(); armScoreNN.destroy(); armAv.destroy(); armScoreTNB.destroy(); armScoreNNB.destroy(); armAvB.destroy();
    }
    CK(cudaFree(dSb));
    for(auto& st:sets){ CK(cudaFree(st.Q)); CK(cudaFree(st.K)); CK(cudaFree(st.V)); CK(cudaFree(st.Kt)); }
    CK(cudaFree(dS)); CK(cudaFree(dO)); CK(cudaFree(ws));
    cublasLtDestroy(lt);
    cublasDestroy(blas);
    return 0;
}
