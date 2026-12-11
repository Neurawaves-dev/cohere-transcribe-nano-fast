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

// Packed weights: panels [nb8][g][8 cols][64 k] int8; scales [N][G]
struct PackedW {
    std::vector<int8_t> data;
    std::vector<float> scales;
};

__attribute__((target("avx2,fma"))) void gemm_q8(const int8_t* Aq, const float* sA,
                                                const PackedW& pk, float* Y,
                                                int M, int N, int K, int G){
    const int NB8=(N+7)/8;
    #pragma omp parallel for schedule(static)
    for(int nb=0;nb<NB8;nb++){
        const int n0=nb*8;
        const int ncnt=std::min(8,N-n0);
        for(int m0=0;m0<M;m0+=16){
            const int mc=std::min(16,M-m0);
            // float accumulators per (m in block, col) via Y directly with group scaling
            for(int m=0;m<mc;m++){
                const int8_t* arow=Aq+(size_t)(m0+m)*K;
                float* yrow=Y+(size_t)(m0+m)*N+n0;
                for(int g=0;g<G;g++){
                    const int8_t* panel=pk.data.data()+((size_t)nb*G+g)*8*64;
                    __m256i acc[8];
                    for(int n=0;n<8;n++) acc[n]=_mm256_setzero_si256();
                    const __m256i one=_mm256_set1_epi16(1);
                    const int kb=g*64;
                    const int ke=std::min(64,K-kb);
                    for(int chunk=0;chunk<ke;chunk+=32){
                        __m256i av=_mm256_loadu_si256((const __m256i*)(arow+kb+chunk));
                        __m256i aabs=_mm256_abs_epi8(av);
                        for(int n=0;n<ncnt;n++){
                            __m256i wv=_mm256_loadu_si256((const __m256i*)(panel+(size_t)n*64+chunk));
                            __m256i ws=_mm256_sign_epi8(wv,av);
                            __m256i pairs=_mm256_maddubs_epi16(aabs,ws);
                            acc[n]=_mm256_add_epi32(acc[n],_mm256_madd_epi16(pairs,one));
                        }
                    }
                    for(int n=0;n<ncnt;n++){
                        int32_t d=hsum256(acc[n]);
                        for(int k=((ke+31)/32)*32;k<ke;k++) d+=(int32_t)arow[kb+k]*panel[(size_t)n*64+k];
                        yrow[n] += (float)d * sA[(size_t)(m0+m)*G+g] * pk.scales[(size_t)(n0+n)*G+g];
                    }
                }
            }
        }
    }
}

int main(){
    struct Shape{int M,N,K;};
    const int BUFS=8;
    for(auto s: {Shape{125,3072,768}, Shape{125,768,3072}, Shape{125,768,768}}){
        int M=s.M,N=s.N,K=s.K;
        int G=(K+63)/64;
        std::vector<float> X((size_t)M*K), Y((size_t)M*N), Yq((size_t)M*N,0.f);
        for(size_t i=0;i<X.size();i++) X[i]=sinf(i*0.001f);
        std::vector<std::vector<float>> Ws(BUFS, std::vector<float>((size_t)N*K));
        for(auto& w: Ws) for(size_t i=0;i<w.size();i++) w[i]=cosf(i*0.0007f)*0.05f;
        // quantize activations once
        std::vector<int8_t> Aq(X.size()); std::vector<float> sA((size_t)M*G);
        for(int m=0;m<M;m++) for(int g=0;g<G;g++){
            int b=g*64,e=std::min(K,b+64); float mx=0;
            for(int k=b;k<e;k++) mx=std::max(mx,std::fabs(X[(size_t)m*K+k]));
            float sc=mx>0?mx/127.f:1.f; sA[(size_t)m*G+g]=sc;
            for(int k=b;k<e;k++){ long v=lround(X[(size_t)m*K+k]/sc); Aq[(size_t)m*K+k]=(int8_t)std::clamp(v,-127L,127L); }
        }
        // pack weight sets once (outside timing)
        std::vector<PackedW> packs(BUFS);
        const int NB8=(N+7)/8;
        for(int buf=0;buf<BUFS;buf++){
            auto& pk=packs[buf]; auto& W=Ws[buf];
            pk.data.assign((size_t)NB8*G*8*64,0); pk.scales.assign((size_t)N*G,1.f);
            std::vector<int8_t> Wq(W.size());
            for(int n=0;n<N;n++) for(int g=0;g<G;g++){
                int b=g*64,e=std::min(K,b+64); float mx=0;
                for(int k=b;k<e;k++) mx=std::max(mx,std::fabs(W[(size_t)n*K+k]));
                float sc=mx>0?mx/127.f:1.f; pk.scales[(size_t)n*G+g]=sc;
                for(int k=b;k<e;k++){ long v=lround(W[(size_t)n*K+k]/sc); Wq[(size_t)n*K+k]=(int8_t)std::clamp(v,-127L,127L); }
            }
            for(int nb=0;nb<NB8;nb++) for(int g=0;g<G;g++){
                int8_t* panel=pk.data.data()+((size_t)nb*G+g)*8*64;
                for(int n=0;n<8;n++){
                    int gn=nb*8+n;
                    if(gn<N) memcpy(panel+(size_t)n*64, Wq.data()+(size_t)gn*K+g*64, std::min(64,K-g*64));
                }
            }
        }
        double flops=2.0*M*N*K;
        double best_s=1e30;
        for(int r=0;r<16;r++){ double t=now(); cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,Ws[r%BUFS].data(),K,0,Y.data(),N); double d=now()-t; if(d<best_s)best_s=d; }
        double best_q=1e30; int bestbuf=0;
        for(int r=0;r<16;r++){ std::fill(Yq.begin(),Yq.end(),0.f); double t=now(); gemm_q8(Aq.data(),sA.data(),packs[r%BUFS],Yq.data(),M,N,K,G); double d=now()-t; if(d<best_q){best_q=d;bestbuf=r%BUFS;} }
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,Ws[bestbuf].data(),K,0,Y.data(),N);
        std::fill(Yq.begin(),Yq.end(),0.f); gemm_q8(Aq.data(),sA.data(),packs[bestbuf],Yq.data(),M,N,K,G);
        double maxrel=0;
        for(size_t i=0;i<Y.size();i++){ double d=std::fabs(Y[i]-Yq[i]); double denom=std::max(1.0,std::fabs((double)Y[i])); maxrel=std::max(maxrel,d/denom); }
        printf("M=%d N=%d K=%d SGEMMcold %.1f GFLOPS | Q8panel1x8(OMP) %.1f GFLOPS | ratio %.2f | maxrel %.4g\n", M,N,K, flops/best_s/1e9, flops/best_q/1e9, best_q/best_s, maxrel);
    }
    return 0;
}
