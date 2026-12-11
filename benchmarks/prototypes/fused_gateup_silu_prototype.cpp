#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <vector>
#include <algorithm>
#include <cstring>
#include <immintrin.h>
#include <cblas.h>
#include <omp.h>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}

__attribute__((target("avx2,fma"))) static inline __m256 exp256_ps(__m256 x){
    x=_mm256_max_ps(_mm256_set1_ps(-87.f),_mm256_min_ps(_mm256_set1_ps(87.f),x));
    __m256 fx=_mm256_floor_ps(_mm256_fmadd_ps(x,_mm256_set1_ps(1.44269504088896341f),_mm256_set1_ps(0.5f)));
    __m256 r=_mm256_fnmadd_ps(fx,_mm256_set1_ps(0.693359375f),x);
    r=_mm256_fnmadd_ps(fx,_mm256_set1_ps(-2.12194440e-4f),r);
    __m256 y=_mm256_set1_ps(1.9875691500e-4f);
    y=_mm256_fmadd_ps(y,r,_mm256_set1_ps(1.3981999507e-3f));
    y=_mm256_fmadd_ps(y,r,_mm256_set1_ps(8.3334519073e-3f));
    y=_mm256_fmadd_ps(y,r,_mm256_set1_ps(4.1665795894e-2f));
    y=_mm256_fmadd_ps(y,r,_mm256_set1_ps(1.6666665459e-1f));
    y=_mm256_fmadd_ps(y,r,_mm256_set1_ps(5.0000001201e-1f));
    __m256 z=_mm256_mul_ps(r,r);
    y=_mm256_fmadd_ps(y,z,r);
    y=_mm256_add_ps(y,_mm256_set1_ps(1.0f));
    __m256i ei=_mm256_cvtps_epi32(fx);
    ei=_mm256_add_epi32(ei,_mm256_set1_epi32(127));
    ei=_mm256_slli_epi32(ei,23);
    return _mm256_mul_ps(y,_mm256_castsi256_ps(ei));
}
__attribute__((target("avx2,fma"))) static inline __m256 silu256(__m256 x){
    __m256 e=exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(),x));
    __m256 d=_mm256_add_ps(_mm256_set1_ps(1.0f),e);
    return _mm256_div_ps(x,d);
}
__attribute__((target("avx2,fma"))) static void silu_mul_pass(float* gate, const float* up, size_t n){
    size_t i=0;
    for(;i+8<=n;i+=8){
        __m256 g=_mm256_loadu_ps(gate+i);
        __m256 u=_mm256_loadu_ps(up+i);
        _mm256_storeu_ps(gate+i,_mm256_mul_ps(silu256(g),u));
    }
    for(;i<n;i++) gate[i]=gate[i]/(1.0f+expf(-gate[i]))*up[i];
}

struct Pk{ std::vector<int8_t> data; std::vector<float> scales; };

template<int MR>
__attribute__((target("avx2,fma"))) static void micro8(const float* const* Arows,
                                                      const int8_t* Bpanel, const float* spanels,
                                                      float* const* outs, int K, int G){
    __m256 outf[MR];
    for(int m=0;m<MR;m++) outf[m]=_mm256_setzero_ps();
    for(int g=0;g<G;g++){
        __m256 acc[MR];
        for(int m=0;m<MR;m++) acc[m]=_mm256_setzero_ps();
        const int kb=g*64; const int ke=std::min(64,K-kb);
        for(int k=kb;k<kb+ke;k++){
            const __m256 wf=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(Bpanel+(size_t)k*8))));
            for(int m=0;m<MR;m++) acc[m]=_mm256_fmadd_ps(_mm256_set1_ps(Arows[m][k]),wf,acc[m]);
        }
        const __m256 sv=_mm256_loadu_ps(spanels+(size_t)g*8);
        for(int m=0;m<MR;m++) outf[m]=_mm256_fmadd_ps(acc[m],sv,outf[m]);
    }
    for(int m=0;m<MR;m++) _mm256_storeu_ps(outs[m],outf[m]);
}

template<int MR>
__attribute__((target("avx2,fma"))) static void micro_fused8_epi(const float* const* Arows,
                                                                const int8_t* Bg, const float* Sg,
                                                                const int8_t* Bu, const float* Su,
                                                                float* const* og,
                                                                int K, int G){
    __m256 ogf[MR], ouf[MR];
    for(int m=0;m<MR;m++){ ogf[m]=_mm256_setzero_ps(); ouf[m]=_mm256_setzero_ps(); }
    for(int g=0;g<G;g++){
        __m256 ag[MR], au[MR];
        for(int m=0;m<MR;m++){ ag[m]=_mm256_setzero_ps(); au[m]=_mm256_setzero_ps(); }
        const int kb=g*64; const int ke=std::min(64,K-kb);
        for(int k=kb;k<kb+ke;k++){
            const __m256 wg=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(Bg+(size_t)k*8))));
            const __m256 wu=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(Bu+(size_t)k*8))));
            for(int m=0;m<MR;m++){
                const __m256 a=_mm256_set1_ps(Arows[m][k]);
                ag[m]=_mm256_fmadd_ps(a,wg,ag[m]);
                au[m]=_mm256_fmadd_ps(a,wu,au[m]);
            }
        }
        const __m256 svg=_mm256_loadu_ps(Sg+(size_t)g*8);
        const __m256 svu=_mm256_loadu_ps(Su+(size_t)g*8);
        for(int m=0;m<MR;m++){
            ogf[m]=_mm256_fmadd_ps(ag[m],svg,ogf[m]);
            ouf[m]=_mm256_fmadd_ps(au[m],svu,ouf[m]);
        }
    }
    for(int m=0;m<MR;m++) _mm256_storeu_ps(og[m],_mm256_mul_ps(silu256(ogf[m]),ouf[m]));
}

static void gemm_panel8(const Pk& pk, const float* X, float* Y, int M, int N, int K, int G){
    const int NB8=(N+7)/8;
    #pragma omp parallel for schedule(static)
    for(int nb=0;nb<NB8;nb++){
        const int8_t* panel=pk.data.data()+(size_t)nb*K*8;
        const float* spanels=pk.scales.data()+(size_t)nb*G*8;
        for(int m0=0;m0<M;m0+=8){
            int mc=std::min(8,M-m0);
            float* outs[8]; const float* arows[8];
            for(int m=0;m<mc;m++){ arows[m]=X+(size_t)(m0+m)*K; outs[m]=Y+(size_t)(m0+m)*N+nb*8; }
            if(mc==8) micro8<8>(arows,panel,spanels,outs,K,G);
            else {
                int done=0;
                if(mc>=4){ micro8<4>(arows,panel,spanels,outs,K,G); done=4; }
                for(int m=done;m<mc;m++){ const float* a1[1]={arows[m]}; float* o1[1]={outs[m]}; micro8<1>(a1,panel,spanels,o1,K,G); }
            }
        }
    }
}

static void gemm_fused8_epi(const Pk& pg, const Pk& pu, const float* X, float* Yg, int M, int N, int K, int G){
    const int NB8=(N+7)/8;
    #pragma omp parallel for schedule(static)
    for(int nb=0;nb<NB8;nb++){
        const int8_t* bg=pg.data.data()+(size_t)nb*K*8;
        const float* sg=pg.scales.data()+(size_t)nb*G*8;
        const int8_t* bu=pu.data.data()+(size_t)nb*K*8;
        const float* su=pu.scales.data()+(size_t)nb*G*8;
        for(int m0=0;m0<M;m0+=8){
            int mc=std::min(8,M-m0);
            float* og[8]; const float* arows[8];
            for(int m=0;m<mc;m++){ arows[m]=X+(size_t)(m0+m)*K; og[m]=Yg+(size_t)(m0+m)*N+nb*8; }
            if(mc==8) micro_fused8_epi<8>(arows,bg,sg,bu,su,og,K,G);
            else {
                int done=0;
                if(mc>=4){ micro_fused8_epi<4>(arows,bg,sg,bu,su,og,K,G); done=4; }
                for(int m=done;m<mc;m++){
                    const float* a1[1]={arows[m]}; float* og1[1]={og[m]};
                    micro_fused8_epi<1>(a1,bg,sg,bu,su,og1,K,G);
                }
            }
        }
    }
}

static void pack_mat(const std::vector<float>& W, int N, int K, int G, Pk& pk){
    const int NB8=(N+7)/8;
    pk.data.assign((size_t)NB8*K*8,0);
    pk.scales.assign((size_t)NB8*G*8,1.f);
    std::vector<int8_t> Wq(W.size());
    for(int n=0;n<N;n++) for(int g=0;g<G;g++){
        int b=g*64,e=std::min(K,b+64); float mx=0;
        for(int k=b;k<e;k++) mx=std::max(mx,std::fabs(W[(size_t)n*K+k]));
        float sc=mx>0?mx/127.f:1.f; pk.scales[((size_t)(n/8)*G+g)*8+(n%8)]=sc;
        for(int k=b;k<e;k++){ long v=lround(W[(size_t)n*K+k]/sc); Wq[(size_t)n*K+k]=(int8_t)std::clamp(v,-127L,127L); }
    }
    for(int nb=0;nb<NB8;nb++){
        int8_t* panel=pk.data.data()+(size_t)nb*K*8;
        for(int n=0;n<8;n++){ int gn=nb*8+n; if(gn<N) for(int k=0;k<K;k++) panel[(size_t)k*8+n]=Wq[(size_t)gn*K+k]; }
    }
}

int main(){
    const int N=3072,K=768,G=(K+63)/64;
    const int BUFS=8;
    struct Set { Pk pg,pu; std::vector<float> wg,wu; };
    std::vector<Set> sets(BUFS);
    for(int b=0;b<BUFS;b++){
        auto& st=sets[b];
        st.wg.assign((size_t)N*K,0.f); st.wu.assign((size_t)N*K,0.f);
        for(size_t i=0;i<st.wg.size();i++){ st.wg[i]=cosf(i*0.0007f+b)*0.05f; st.wu[i]=sinf(i*0.0009f+b*3)*0.05f; }
        pack_mat(st.wg,N,K,G,st.pg); pack_mat(st.wu,N,K,G,st.pu);
    }
    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    for(int M : {313,125}){
        std::vector<float> X((size_t)M*K), Yg((size_t)M*N), Yu((size_t)M*N), Yf((size_t)M*N), Yref((size_t)M*N);
        for(size_t i=0;i<X.size();i++) X[i]=sinf(i*0.001f)*2.f;
        std::vector<double> tsep,tfus,tsg;
        const int REPS=24;
        for(int r=0;r<REPS;r++){
            int b=r%BUFS;
            auto& st=sets[b];
            int ord=r%3;
            for(int step=0;step<3;step++){
                int which=(ord+step)%3;
                double t=now();
                if(which==0){
                    gemm_panel8(st.pg,X.data(),Yg.data(),M,N,K,G);
                    gemm_panel8(st.pu,X.data(),Yu.data(),M,N,K,G);
                    silu_mul_pass(Yg.data(),Yu.data(),Yg.size());
                    tsep.push_back(now()-t);
                } else if(which==1){
                    gemm_fused8_epi(st.pg,st.pu,X.data(),Yf.data(),M,N,K,G);
                    tfus.push_back(now()-t);
                } else {
                    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,st.wg.data(),K,0,Yg.data(),N);
                    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,st.wu.data(),K,0,Yu.data(),N);
                    silu_mul_pass(Yg.data(),Yu.data(),Yg.size());
                    tsg.push_back(now()-t);
                }
            }
        }
        double ms=med(tsep), mf=med(tfus), mg=med(tsg);
        auto& st0=sets[0];
        gemm_panel8(st0.pg,X.data(),Yref.data(),M,N,K,G);
        gemm_panel8(st0.pu,X.data(),Yu.data(),M,N,K,G);
        std::vector<float> Ygcopy=Yref;
        silu_mul_pass(Ygcopy.data(),Yu.data(),Ygcopy.size());
        gemm_fused8_epi(st0.pg,st0.pu,X.data(),Yf.data(),M,N,K,G);
        double mx=0; for(size_t i=0;i<Yf.size();i++) mx=std::max(mx,(double)fabsf(Yf[i]-Ygcopy[i]));
        printf("M=%d gate+up+silu: sep+silu %.3f ms | fused-epi %.3f (x%.3f) | SGEMM+silu %.3f (x%.3f vs fused) | maxdiff %.3g\n",
               M, ms*1e3, mf*1e3, mf/ms, mg*1e3, mg/mf, mx);
    }
    return 0;
}
