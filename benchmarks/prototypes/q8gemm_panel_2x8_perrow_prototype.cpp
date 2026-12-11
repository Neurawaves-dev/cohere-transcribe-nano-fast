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

int main(){
    struct Shape{int M,N,K;};
    const int BUFS=8;
    for(auto s: {Shape{125,3072,768}, Shape{125,768,3072}, Shape{125,768,768}}){
        int M=s.M,N=s.N,K=s.K;
        std::vector<float> X((size_t)M*K), Y((size_t)M*N), Yq((size_t)M*N,0.f);
        for(size_t i=0;i<X.size();i++) X[i]=sinf(i*0.001f)*2.f;
        std::vector<std::vector<float>> Ws(BUFS, std::vector<float>((size_t)N*K));
        for(auto& w: Ws) for(size_t i=0;i<w.size();i++) w[i]=cosf(i*0.0007f)*0.05f;
        // Pack weights once per buffer: panels [nb8][8 cols][K] int8 + per-row scales
        struct Pk{ std::vector<int8_t> data; std::vector<float> scales; };
        std::vector<Pk> packs(BUFS);
        const int NB8=(N+7)/8;
        for(int buf=0;buf<BUFS;buf++){
            auto& pk=packs[buf]; auto& W=Ws[buf];
            pk.data.assign((size_t)NB8*8*K,0); pk.scales.assign(N,1.f);
            for(int n=0;n<N;n++){
                float mx=0; for(int k=0;k<K;k++) mx=std::max(mx,std::fabs(W[(size_t)n*K+k]));
                float sc=mx>0?mx/127.f:1.f; pk.scales[n]=sc;
                int8_t* dst=pk.data.data()+((size_t)(n/8)*8+(n%8))*K;
                for(int k=0;k<K;k++){ long v=lround(W[(size_t)n*K+k]/sc); dst[k]=(int8_t)std::clamp(v,-127L,127L); }
            }
        }
        // activation quantization workspace (filled inside timed region)
        std::vector<int8_t> Aq((size_t)M*K);
        std::vector<float> sA(M);
        auto gemm_q8 = [&](int buf){
            const Pk& pk=packs[buf];
            // quantize activations per row (timed)
            for(int m=0;m<M;m++){
                float mx=0; const float* xrow=X.data()+(size_t)m*K;
                for(int k=0;k<K;k++) mx=std::max(mx,std::fabs(xrow[k]));
                float sc=mx>0?mx/127.f:1.f; sA[m]=sc;
                float inv=1.f/sc; int8_t* dst=Aq.data()+(size_t)m*K;
                for(int k=0;k<K;k++){ long v=lround(xrow[k]*inv); dst[k]=(int8_t)std::clamp(v,-127L,127L); }
            }
            const __m256i one=_mm256_set1_epi16(1);
            #pragma omp parallel for schedule(static)
            for(int nb=0;nb<NB8;nb++){
                const int8_t* panelBase=pk.data.data()+(size_t)nb*8*K;
                for(int m0=0;m0<M;m0+=2){
                    __m256i acc[2][8];
                    for(int m=0;m<2;m++) for(int n=0;n<8;n++) acc[m][n]=_mm256_setzero_si256();
                    const int8_t* Arows[2]={Aq.data()+(size_t)m0*K, Aq.data()+(size_t)std::min(M-1,m0+1)*K};
                    const int mc=std::min(2,M-m0);
                    for(int k=0;k<K;k+=32){
                        __m256i aval[2], aabs[2];
                        for(int m=0;m<mc;m++){
                            aval[m]=_mm256_loadu_si256((const __m256i*)(Arows[m]+k));
                            aabs[m]=_mm256_abs_epi8(aval[m]);
                        }
                        for(int n=0;n<8 && nb*8+n<N;n++){
                            __m256i wv=_mm256_loadu_si256((const __m256i*)(panelBase+(size_t)n*K+k));
                            for(int m=0;m<mc;m++){
                                __m256i ws=_mm256_sign_epi8(wv,aval[m]);
                                __m256i pairs=_mm256_maddubs_epi16(aabs[m],ws);
                                acc[m][n]=_mm256_add_epi32(acc[m][n],_mm256_madd_epi16(pairs,one));
                            }
                        }
                    }
                    for(int m=0;m<mc;m++) for(int n=0;n<8 && nb*8+n<N;n++){
                        int32_t d=hsum256(acc[m][n]);
                        for(int k=(K/32)*32;k<K;k++) d+=(int32_t)Arows[m][k]*panelBase[(size_t)n*K+k];
                        Yq[(size_t)(m0+m)*N+nb*8+n]=(float)d*sA[m0+m]*pk.scales[nb*8+n];
                    }
                }
            }
        };
        double flops=2.0*M*N*K;
        double best_s=1e30;
        for(int r=0;r<16;r++){ double t=now(); cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,Ws[r%BUFS].data(),K,0,Y.data(),N); double d=now()-t; if(d<best_s)best_s=d; }
        double best_q=1e30; int bestbuf=0;
        for(int r=0;r<16;r++){ double t=now(); gemm_q8(r%BUFS); double d=now()-t; if(d<best_q){best_q=d;bestbuf=r%BUFS;} }
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,Ws[bestbuf].data(),K,0,Y.data(),N);
        gemm_q8(bestbuf);
        double maxrel=0;
        for(size_t i=0;i<Y.size();i++){ double d=std::fabs(Y[i]-Yq[i]); double denom=std::max(1.0,std::fabs((double)Y[i])); maxrel=std::max(maxrel,d/denom); }
        printf("M=%d N=%d K=%d SGEMMcold %.1f GFLOPS | Q8panel2x8-perrow(OMP) %.1f GFLOPS | ratio %.2f | maxrel %.4g\n", M,N,K, flops/best_s/1e9, flops/best_q/1e9, best_q/best_s, maxrel);
    }
    return 0;
}
