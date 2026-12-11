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

static inline int32_t hsum256(__m256i v){
    __m128i low=_mm256_castsi256_si128(v), high=_mm256_extracti128_si256(v,1);
    __m128i sums=_mm_add_epi32(low,high);
    sums=_mm_add_epi32(sums,_mm_shuffle_epi32(sums,_MM_SHUFFLE(1,0,3,2)));
    sums=_mm_add_epi32(sums,_mm_shuffle_epi32(sums,_MM_SHUFFLE(2,3,0,1)));
    return _mm_cvtsi128_si32(sums);
}

struct Set {
    std::vector<float> W;                 // [N][K]
    // panel8 / panel16 (kept kernels, width 8/16)
    std::vector<int8_t> p8data, p16data;
    std::vector<float> p8sc, p16sc;
    // q8_0_4x8-style repack: [rowblock4][kblock32][4][32] + scales [N][K/32]
    std::vector<int8_t> rdata;
    std::vector<float> rsc;
};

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
__attribute__((target("avx2,fma"))) static void micro16(const float* const* Arows,
                                                        const int8_t* Bpanel, const float* spanels,
                                                        float* const* outs, int K, int G){
    __m256 outf[MR][2];
    for(int m=0;m<MR;m++){ outf[m][0]=_mm256_setzero_ps(); outf[m][1]=_mm256_setzero_ps(); }
    for(int g=0;g<G;g++){
        __m256 acc[MR][2];
        for(int m=0;m<MR;m++){ acc[m][0]=_mm256_setzero_ps(); acc[m][1]=_mm256_setzero_ps(); }
        const int kb=g*64; const int ke=std::min(64,K-kb);
        for(int k=kb;k<kb+ke;k++){
            const int8_t* wp=Bpanel+(size_t)k*16;
            const __m256 wf0=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)wp)));
            const __m256 wf1=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(wp+8))));
            for(int m=0;m<MR;m++){
                const __m256 a=_mm256_set1_ps(Arows[m][k]);
                acc[m][0]=_mm256_fmadd_ps(a,wf0,acc[m][0]);
                acc[m][1]=_mm256_fmadd_ps(a,wf1,acc[m][1]);
            }
        }
        const __m256 sv0=_mm256_loadu_ps(spanels+(size_t)g*16);
        const __m256 sv1=_mm256_loadu_ps(spanels+(size_t)g*16+8);
        for(int m=0;m<MR;m++){
            outf[m][0]=_mm256_fmadd_ps(acc[m][0],sv0,outf[m][0]);
            outf[m][1]=_mm256_fmadd_ps(acc[m][1],sv1,outf[m][1]);
        }
    }
    for(int m=0;m<MR;m++){ _mm256_storeu_ps(outs[m],outf[m][0]); _mm256_storeu_ps(outs[m]+8,outf[m][1]); }
}

static void gemm_panel(const int8_t* data, const float* scales, const float* X, float* Y,
                       int M, int N, int K, int G, int W){
    const int NB=(N+W-1)/W;
    #pragma omp parallel for schedule(static)
    for(int nb=0;nb<NB;nb++){
        const int8_t* panel=data+(size_t)nb*K*W;
        const float* spanels=scales+(size_t)nb*G*W;
        for(int m0=0;m0<M;m0+=8){
            int mc=std::min(8,M-m0);
            float* outs[8]; const float* arows[8];
            for(int m=0;m<mc;m++){ arows[m]=X+(size_t)(m0+m)*K; outs[m]=Y+(size_t)(m0+m)*N+nb*W; }
            auto run8 = [&](){
                if(mc==8) micro8<8>(arows,panel,spanels,outs,K,G);
                else { int done=0; if(mc>=4){ micro8<4>(arows,panel,spanels,outs,K,G); done=4; }
                       for(int m=done;m<mc;m++){ const float* a1[1]={arows[m]}; float* o1[1]={outs[m]}; micro8<1>(a1,panel,spanels,o1,K,G); } }
            };
            auto run16 = [&](){
                if(mc==8) micro16<8>(arows,panel,spanels,outs,K,G);
                else { int done=0; if(mc>=4){ micro16<4>(arows,panel,spanels,outs,K,G); done=4; }
                       for(int m=done;m<mc;m++){ const float* a1[1]={arows[m]}; float* o1[1]={outs[m]}; micro16<1>(a1,panel,spanels,o1,K,G); } }
            };
            if(W==16) run16(); else run8();
        }
    }
}

// q8_0_4x8-style GEMM: activations quantized per 32-block (inside timing),
// weights repacked [rowblock4][kblock32][4][32], per-32 weight scales.
__attribute__((target("avx2,fma"))) static void gemm_q4x8(const Set& st, const float* X, float* Y,
                                                          int M, int N, int K,
                                                          std::vector<int8_t>& Aq, std::vector<float>& Sa){
    const int KB=K/32;
    const int NB4=(N+3)/4;
    Aq.assign((size_t)M*K,0); Sa.assign((size_t)M*KB,1.f);
    for(int m=0;m<M;m++){
        const float* xrow=X+(size_t)m*K;
        int8_t* dst=Aq.data()+(size_t)m*K;
        for(int b=0;b<KB;b++){
            float mx=0; for(int k=0;k<32;k++) mx=std::max(mx,std::fabs(xrow[b*32+k]));
            float sc=mx>0?mx/127.f:1.f; Sa[(size_t)m*KB+b]=sc;
            float inv=1.f/sc;
            for(int k=0;k<32;k++){ long v=lround(xrow[b*32+k]*inv); dst[b*32+k]=(int8_t)std::clamp(v,-127L,127L); }
        }
    }
    const __m256i one=_mm256_set1_epi16(1);
    #pragma omp parallel for schedule(static)
    for(int rb=0;rb<NB4;rb++){
        const int rc=std::min(4,N-rb*4);
        const int8_t* blk=st.rdata.data()+(size_t)rb*KB*4*32;
        for(int m=0;m<M;m++){
            const int8_t* arow=Aq.data()+(size_t)m*K;
            float dot[4]={};
            for(int b=0;b<KB;b++){
                __m256i av=_mm256_loadu_si256((const __m256i*)(arow+b*32));
                __m256i aabs=_mm256_abs_epi8(av);
                const int8_t* wb=blk+(size_t)b*4*32;
                float sa=Sa[(size_t)m*KB+b];
                for(int r=0;r<rc;r++){
                    __m256i wv=_mm256_loadu_si256((const __m256i*)(wb+(size_t)r*32));
                    __m256i ws=_mm256_sign_epi8(wv,av);
                    __m256i pairs=_mm256_maddubs_epi16(aabs,ws);
                    int32_t partial=hsum256(_mm256_madd_epi16(pairs,one));
                    dot[r]+=(float)partial*sa*st.rsc[(size_t)(rb*4+r)*KB+b];
                }
            }
            for(int r=0;r<rc;r++) Y[(size_t)m*N+rb*4+r]=dot[r];
        }
    }
}

static void pack_panels(Set& st, int N, int K, int G, int Wd,
                        std::vector<int8_t>& data, std::vector<float>& scales,
                        const std::vector<int8_t>& Wq){
    const int NB=(N+Wd-1)/Wd;
    data.assign((size_t)NB*K*Wd,0); scales.assign((size_t)NB*G*Wd,1.f);
    for(int n=0;n<N;n++) for(int g=0;g<G;g++){
        int b=g*64,e=std::min(K,b+64); float mx=0;
        for(int k=b;k<e;k++) mx=std::max(mx,std::fabs(st.W[(size_t)n*K+k]));
        float sc=mx>0?mx/127.f:1.f; scales[((size_t)(n/Wd)*G+g)*Wd+(n%Wd)]=sc;
    }
    for(int nb=0;nb<NB;nb++){
        int8_t* panel=data.data()+(size_t)nb*K*Wd;
        for(int n=0;n<Wd;n++){ int gn=nb*Wd+n; if(gn<N) for(int k=0;k<K;k++) panel[(size_t)k*Wd+n]=Wq[(size_t)gn*K+k]; }
    }
}

int main(){
    const int M=313, N=768, K=3072, G=(K+63)/64, KB=K/32;
    const int BUFS=8;
    std::vector<Set> sets(BUFS);
    std::vector<float> X((size_t)M*K), Y((size_t)M*N), Yr((size_t)M*N);
    for(size_t i=0;i<X.size();i++) X[i]=sinf(i*0.001f)*2.f;
    for(int b=0;b<BUFS;b++){
        auto& st=sets[b];
        st.W.assign((size_t)N*K,0.f);
        for(size_t i=0;i<st.W.size();i++) st.W[i]=cosf((i+b*31337)*0.0007f)*0.05f;
        std::vector<int8_t> Wq((size_t)N*K);
        for(int n=0;n<N;n++) for(int g=0;g<G;g++){
            int be=g*64,e=std::min(K,be+64); float mx=0;
            for(int k=be;k<e;k++) mx=std::max(mx,std::fabs(st.W[(size_t)n*K+k]));
            float sc=mx>0?mx/127.f:1.f;
            for(int k=be;k<e;k++){ long v=lround(st.W[(size_t)n*K+k]/sc); Wq[(size_t)n*K+k]=(int8_t)std::clamp(v,-127L,127L); }
        }
        pack_panels(st,N,K,G,8,st.p8data,st.p8sc,Wq);
        pack_panels(st,N,K,G,16,st.p16data,st.p16sc,Wq);
        // q8_0_4x8 repack with per-32 scales
        const int NB4=(N+3)/4;
        st.rdata.assign((size_t)NB4*KB*4*32,0);
        st.rsc.assign((size_t)N*KB,1.f);
        std::vector<int8_t> W32((size_t)N*K);
        for(int n=0;n<N;n++) for(int b=0;b<KB;b++){
            float mx=0; for(int k=0;k<32;k++) mx=std::max(mx,std::fabs(st.W[(size_t)n*K+b*32+k]));
            float sc=mx>0?mx/127.f:1.f; st.rsc[(size_t)n*KB+b]=sc;
            for(int k=0;k<32;k++){ long v=lround(st.W[(size_t)n*K+b*32+k]/sc); W32[(size_t)n*K+b*32+k]=(int8_t)std::clamp(v,-127L,127L); }
        }
        for(int rb=0;rb<NB4;rb++) for(int b=0;b<KB;b++) for(int r=0;r<4;r++){
            int gn=rb*4+r; if(gn>=N) break;
            memcpy(st.rdata.data()+(((size_t)rb*KB+b)*4+r)*32, W32.data()+(size_t)gn*K+b*32, 32);
        }
    }
    std::vector<int8_t> Aq; std::vector<float> Sa;
    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    std::vector<double> tsg,tp8,tp16,tq4;
    const int REPS=24;
    for(int r=0;r<REPS;r++){
        int b=r%BUFS;
        auto& st=sets[b];
        int ord=r%4;
        for(int step=0;step<4;step++){
            int which=(ord+step)%4;
            double t=now();
            if(which==0){
                cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,st.W.data(),K,0,Y.data(),N);
                tsg.push_back(now()-t);
            } else if(which==1){
                gemm_panel(st.p8data.data(),st.p8sc.data(),X.data(),Y.data(),M,N,K,G,8);
                tp8.push_back(now()-t);
            } else if(which==2){
                gemm_panel(st.p16data.data(),st.p16sc.data(),X.data(),Y.data(),M,N,K,G,16);
                tp16.push_back(now()-t);
            } else {
                gemm_q4x8(st,X.data(),Y.data(),M,N,K,Aq,Sa);
                tq4.push_back(now()-t);
            }
        }
    }
    double msg=med(tsg), mp8=med(tp8), mp16=med(tp16), mq4=med(tq4);
    auto& st0=sets[0];
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,st0.W.data(),K,0,Yr.data(),N);
    gemm_q4x8(st0,X.data(),Y.data(),M,N,K,Aq,Sa);
    double mx=0; for(size_t i=0;i<Y.size();i++) mx=std::max(mx,(double)fabsf(Y[i]-Yr[i])/std::max(1.0,std::fabs((double)Yr[i])));
    double flops=2.0*M*N*K;
    printf("M=%d N=%d K=%d down-proj: SGEMM %.3f ms (%.0f GF) | panel8 %.3f (x%.3f) | panel16 %.3f (x%.3f) | q4x8style %.3f (x%.3f) | maxrel q4x8 %.4g\n",
           M,N,K, msg*1e3, flops/msg/1e9, mp8*1e3, mp8/msg, mp16*1e3, mp16/msg, mq4*1e3, mq4/msg, mx);
    return 0;
}
