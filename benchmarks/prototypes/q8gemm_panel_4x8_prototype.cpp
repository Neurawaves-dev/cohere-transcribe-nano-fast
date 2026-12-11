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
struct Pk{ std::vector<int8_t> data; std::vector<float> scales; };

int main(){
    struct Shape{int M,N,K;};
    const int BUFS=8;
    for(auto s: {Shape{125,3072,768}, Shape{125,768,3072}}){
        int M=s.M,N=s.N,K=s.K;
        int G=(K+63)/64;
        const int NB8=(N+7)/8;
        std::vector<float> X((size_t)M*K), Y((size_t)M*N), Yq((size_t)M*N,0.f);
        for(size_t i=0;i<X.size();i++) X[i]=sinf(i*0.001f)*2.f;
        std::vector<std::vector<float>> Ws(BUFS, std::vector<float>((size_t)N*K));
        for(auto& w: Ws) for(size_t i=0;i<w.size();i++) w[i]=cosf(i*0.0007f)*0.05f;
        // pack weight sets once: panels [nb8][g][8][64] + scales [N][G]
        std::vector<Pk> packs(BUFS);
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
        std::vector<int8_t> Aq((size_t)M*K);
        std::vector<float> sA((size_t)M*G);
        auto gemm_q8 = [&](int buf){
            const Pk& pk=packs[buf];
            // quantize activations per (m,g) + pack A panels per 4-row block
            for(int m=0;m<M;m++) for(int g=0;g<G;g++){
                int b=g*64,e=std::min(K,b+64); float mx=0;
                const float* xrow=X.data()+(size_t)m*K;
                for(int k=b;k<e;k++) mx=std::max(mx,std::fabs(xrow[k]));
                float sc=mx>0?mx/127.f:1.f; sA[(size_t)m*G+g]=sc;
                float inv=1.f/sc; int8_t* dst=Aq.data()+(size_t)m*K;
                for(int k=b;k<e;k++){ long v=lround(xrow[k]*inv); dst[k]=(int8_t)std::clamp(v,-127L,127L); }
            }
            const __m256i one=_mm256_set1_epi16(1);
            #pragma omp parallel for schedule(static)
            for(int nb=0;nb<NB8;nb++){
                for(int m0=0;m0<M;m0+=4){
                    const int mc=std::min(4,M-m0);
                    float* out_rows[4];
                    for(int m=0;m<mc;m++) out_rows[m]=Yq.data()+(size_t)(m0+m)*N+nb*8;
                    for(int g=0;g<G;g++){
                        const int8_t* panel=pk.data.data()+((size_t)nb*G+g)*8*64;
                        __m256i acc[4][8];
                        for(int m=0;m<4;m++) for(int n=0;n<8;n++) acc[m][n]=_mm256_setzero_si256();
                        const int kb=g*64;
                        const int ke=std::min(64,K-kb);
                        for(int chunk=0;chunk<ke;chunk+=32){
                            __m256i aval[4], aabs[4];
                            for(int m=0;m<mc;m++){
                                aval[m]=_mm256_loadu_si256((const __m256i*)(Aq.data()+(size_t)(m0+m)*K+kb+chunk));
                                aabs[m]=_mm256_abs_epi8(aval[m]);
                            }
                            for(int n=0;n<8;n++){
                                __m256i wv=_mm256_loadu_si256((const __m256i*)(panel+(size_t)n*64+chunk));
                                for(int m=0;m<mc;m++){
                                    __m256i ws=_mm256_sign_epi8(wv,aval[m]);
                                    __m256i pairs=_mm256_maddubs_epi16(aabs[m],ws);
                                    acc[m][n]=_mm256_add_epi32(acc[m][n],_mm256_madd_epi16(pairs,one));
                                }
                            }
                        }
                        for(int m=0;m<mc;m++) for(int n=0;n<8;n++){
                            int gn=nb*8+n;
                            if(gn>=N) continue;
                            int32_t d=hsum256(acc[m][n]);
                            for(int k=((ke+31)/32)*32;k<ke;k++) d+=(int32_t)Aq[(size_t)(m0+m)*K+kb+k]*panel[(size_t)n*64+k];
                            out_rows[m][n] += (float)d * sA[(size_t)(m0+m)*G+g] * pk.scales[(size_t)gn*G+g];
                        }
                    }
                }
            }
        };
        double flops=2.0*M*N*K;
        double best_s=1e30, best_q=1e30; int bestbuf=0;
        for(int r=0;r<16;r++){
            int buf=r%BUFS;
            double t=now(); cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,Ws[buf].data(),K,0,Y.data(),N); double ds=now()-t;
            if(ds<best_s)best_s=ds;
            std::fill(Yq.begin(),Yq.end(),0.f);
            t=now(); gemm_q8(buf); double dq=now()-t;
            if(dq<best_q){best_q=dq;bestbuf=buf;}
        }
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,Ws[bestbuf].data(),K,0,Y.data(),N);
        std::fill(Yq.begin(),Yq.end(),0.f); gemm_q8(bestbuf);
        double maxrel=0;
        for(size_t i=0;i<Y.size();i++){ double d=std::fabs(Y[i]-Yq[i]); double denom=std::max(1.0,std::fabs((double)Y[i])); maxrel=std::max(maxrel,d/denom); }
        printf("M=%d N=%d K=%d SGEMMcold %.1f GFLOPS | Q8panel4x8(OMP) %.1f GFLOPS | ratio %.2f | maxrel %.4g\n", M,N,K, flops/best_s/1e9, flops/best_q/1e9, best_q/best_s, maxrel);
    }
    return 0;
}
