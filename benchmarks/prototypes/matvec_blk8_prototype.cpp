#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <vector>
#include <algorithm>
#include <cstring>
#include <immintrin.h>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}

struct QW {
    std::vector<int8_t> data;
    std::vector<float> scales;
    int rows=0, cols=0;
};

static inline int32_t hsum256(__m256i v){
    __m128i low=_mm256_castsi256_si128(v), high=_mm256_extracti128_si256(v,1);
    __m128i sums=_mm_add_epi32(low,high);
    sums=_mm_add_epi32(sums,_mm_shuffle_epi32(sums,_MM_SHUFFLE(1,0,3,2)));
    sums=_mm_add_epi32(sums,_mm_shuffle_epi32(sums,_MM_SHUFFLE(2,3,0,1)));
    return _mm_cvtsi128_si32(sums);
}

// current runtime kernel (model.cpp q8_matvec, replicated)
__attribute__((target("avx2,fma"))) static void matvec_cur(const QW& q, const float* x, float* y,
                                                          std::vector<int8_t>& aq, std::vector<float>& sa){
    const int groups=(q.cols+63)/64;
    aq.resize(q.cols); sa.resize(groups);
    for(int g=0;g<groups;g++){
        int b=g*64,e=std::min(q.cols,b+64); float mx=0;
        for(int k=b;k<e;k++) mx=std::max(mx,std::fabs(x[k]));
        float sc=mx>0?mx/127.f:1.f; sa[g]=sc;
        float inv=1.f/sc;
        for(int k=b;k<e;k++){ long v=lround(x[k]*inv); aq[k]=(int8_t)std::clamp(v,-127L,127L); }
    }
    const __m256i one=_mm256_set1_epi16(1);
    for(int r=0;r<q.rows;r++){
        const int8_t* wrow=q.data.data()+(size_t)r*q.cols;
        float dot=0.f;
        for(int g=0;g<groups;g++){
            int b=g*64,e=std::min(q.cols,b+64);
            __m256i acc=_mm256_setzero_si256();
            int k=b;
            for(;k+32<=e;k+=32){
                __m256i av=_mm256_loadu_si256((const __m256i*)(aq.data()+k));
                __m256i wv=_mm256_loadu_si256((const __m256i*)(wrow+k));
                __m256i aabs=_mm256_abs_epi8(av);
                __m256i ws=_mm256_sign_epi8(wv,av);
                __m256i pairs=_mm256_maddubs_epi16(aabs,ws);
                acc=_mm256_add_epi32(acc,_mm256_madd_epi16(pairs,one));
            }
            int32_t partial=hsum256(acc);
            for(;k<e;k++) partial+=(int32_t)aq[k]*wrow[k];
            dot+= (float)partial*sa[g]*q.scales[(size_t)r*groups+g];
        }
        y[r]=dot;
    }
}

// row-blocked kernel: RB rows share activation loads per chunk
template<int RB>
__attribute__((target("avx2,fma"))) static void matvec_blk(const QW& q, const float* x, float* y,
                                                           std::vector<int8_t>& aq, std::vector<float>& sa){
    const int groups=(q.cols+63)/64;
    aq.resize(q.cols); sa.resize(groups);
    for(int g=0;g<groups;g++){
        int b=g*64,e=std::min(q.cols,b+64); float mx=0;
        for(int k=b;k<e;k++) mx=std::max(mx,std::fabs(x[k]));
        float sc=mx>0?mx/127.f:1.f; sa[g]=sc;
        float inv=1.f/sc;
        for(int k=b;k<e;k++){ long v=lround(x[k]*inv); aq[k]=(int8_t)std::clamp(v,-127L,127L); }
    }
    const __m256i one=_mm256_set1_epi16(1);
    for(int r0=0;r0<q.rows;r0+=RB){
        const int rc=std::min(RB,q.rows-r0);
        float dot[RB]={};
        for(int g=0;g<groups;g++){
            int b=g*64,e=std::min(q.cols,b+64);
            __m256i acc[RB];
            for(int r=0;r<RB;r++) acc[r]=_mm256_setzero_si256();
            int k=b;
            for(;k+32<=e;k+=32){
                __m256i av=_mm256_loadu_si256((const __m256i*)(aq.data()+k));
                __m256i aabs=_mm256_abs_epi8(av);
                for(int r=0;r<rc;r++){
                    __m256i wv=_mm256_loadu_si256((const __m256i*)(q.data.data()+(size_t)(r0+r)*q.cols+k));
                    __m256i ws=_mm256_sign_epi8(wv,av);
                    __m256i pairs=_mm256_maddubs_epi16(aabs,ws);
                    acc[r]=_mm256_add_epi32(acc[r],_mm256_madd_epi16(pairs,one));
                }
            }
            for(int r=0;r<rc;r++){
                int32_t partial=hsum256(acc[r]);
                const int8_t* wrow=q.data.data()+(size_t)(r0+r)*q.cols;
                for(int kk=k;kk<e;kk++) partial+=(int32_t)aq[kk]*wrow[kk];
                dot[r]+= (float)partial*sa[g]*q.scales[(size_t)(r0+r)*groups+g];
            }
        }
        for(int r=0;r<rc;r++) y[r0+r]=dot[r];
    }
}

int main(){
    struct Shape{int N,K;};
    const int BUFS=8;
    for(auto s: {Shape{3072,768}, Shape{768,3072}, Shape{16384,1024}, Shape{768,768}}){
        int N=s.N,K=s.K,G=(K+63)/64;
        std::vector<QW> bufs(BUFS);
        std::vector<float> X(K);
        for(int i=0;i<K;i++) X[i]=sinf(i*0.01f)*2.f;
        for(int b=0;b<BUFS;b++){
            auto& qw=bufs[b];
            qw.rows=N; qw.cols=K;
            qw.data.assign((size_t)N*K,0); qw.scales.assign((size_t)N*G,1.f);
            for(int n=0;n<N;n++){
                for(int g=0;g<G;g++){
                    int be=g*64,e=std::min(K,be+64); float mx=0;
                    for(int k=be;k<e;k++){ float v=cosf((n*131+k*7+b*1009)*0.001f)*0.05f; qw.data[(size_t)n*K+k]=0; (void)v; }
                    // deterministic pseudo weights via sin hash
                    for(int k=be;k<e;k++){ float v=sinf((n*977+k*31+b*31337)*0.0007f)*0.08f; mx=std::max(mx,std::fabs(v)); qw.data[(size_t)n*K+k]=(int8_t)lround(v); }
                    qw.scales[(size_t)n*G+g]=mx>0?mx/127.f:1.f;
                }
            }
        }
        std::vector<float> Y1(N),Y2(N),Y3(N),Y4(N);
        std::vector<int8_t> aq; std::vector<float> sa;
        double flops=2.0*N*K;
        double bc=1e30,b4=1e30,b8=1e30; int bb=0;
        const int REPS=30;
        for(int r=0;r<REPS;r++){
            int buf=r%BUFS;
            double t=now(); matvec_cur(bufs[buf],X.data(),Y1.data(),aq,sa); double d=now()-t; if(d<bc)bc=d;
            t=now(); matvec_blk<4>(bufs[buf],X.data(),Y2.data(),aq,sa); d=now()-t; if(d<b4){b4=d;bb=buf;}
            t=now(); matvec_blk<8>(bufs[buf],X.data(),Y3.data(),aq,sa); d=now()-t; if(d<b8)b8=d;
        }
        matvec_cur(bufs[bb],X.data(),Y1.data(),aq,sa);
        matvec_blk<4>(bufs[bb],X.data(),Y2.data(),aq,sa);
        matvec_blk<8>(bufs[bb],X.data(),Y3.data(),aq,sa);
        double md4=0,md8=0;
        for(int i=0;i<N;i++){ md4=std::max(md4,(double)fabsf(Y1[i]-Y2[i])); md8=std::max(md8,(double)fabsf(Y1[i]-Y3[i])); }
        printf("N=%d K=%d cur %.2f ms (%.1f GFLOPS) | blk4 %.2f ms (x%.3f) | blk8 %.2f ms (x%.3f) | maxdiff blk4 %.3g blk8 %.3g\n",
               N,K, bc*1e3, flops/bc/1e9, b4*1e3, b4/bc, b8*1e3, b8/bc, md4, md8);
    }
    return 0;
}
