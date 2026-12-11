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

// Packed weight set: panels [nblock32][kgroup64][32 cols][64 k] int8 + scales [N][G]
struct PackedSet {
    std::vector<int8_t> data;
    std::vector<float> scales;
};

__attribute__((target("avx2,fma"))) static inline int32_t hsum256(__m256i v){
    __m128i low=_mm256_castsi256_si128(v), high=_mm256_extracti128_si256(v,1);
    __m128i sums=_mm_add_epi32(low,high);
    sums=_mm_add_epi32(sums,_mm_shuffle_epi32(sums,_MM_SHUFFLE(1,0,3,2)));
    sums=_mm_add_epi32(sums,_mm_shuffle_epi32(sums,_MM_SHUFFLE(2,3,0,1)));
    return _mm_cvtsi128_si32(sums);
}

// 4 rows x 4 cols tile over one 64-k group; Bpanel layout [col][64]
__attribute__((target("avx2,fma"))) static void micro_4x4_group(const int8_t* A0,const int8_t* A1,const int8_t* A2,const int8_t* A3,
                                                                const int8_t* Bpanel, int32_t* out /*4x4*/){
    __m256i acc[4][4];
    for(int m=0;m<4;m++) for(int n=0;n<4;n++) acc[m][n]=_mm256_setzero_si256();
    const __m256i one=_mm256_set1_epi16(1);
    const int8_t* Arows[4]={A0,A1,A2,A3};
    for(int chunk=0;chunk<64;chunk+=32){
        __m256i aval[4], aabs[4];
        for(int m=0;m<4;m++){
            aval[m]=_mm256_loadu_si256((const __m256i*)(Arows[m]+chunk));
            aabs[m]=_mm256_abs_epi8(aval[m]);
        }
        for(int n=0;n<4;n++){
            __m256i wv=_mm256_loadu_si256((const __m256i*)(Bpanel+(size_t)n*64+chunk));
            for(int m=0;m<4;m++){
                __m256i ws=_mm256_sign_epi8(wv,aval[m]);
                __m256i pairs=_mm256_maddubs_epi16(aabs[m],ws);
                acc[m][n]=_mm256_add_epi32(acc[m][n],_mm256_madd_epi16(pairs,one));
            }
        }
    }
    for(int m=0;m<4;m++) for(int n=0;n<4;n++) out[m*4+n]=hsum256(acc[m][n]);
}

int main(){
    struct Shape{int M,N,K;};
    for(auto s: {Shape{125,3072,768}, Shape{125,768,3072}, Shape{125,768,768}}){
        int M=s.M,N=s.N,K=s.K;
        int G=(K+63)/64;
        const int BUFS=8;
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
        // pack weight sets once (outside timing): panels [nblock32][g64][32][64]
        std::vector<PackedSet> packs(BUFS);
        const int NB = (N+31)/32;
        for(auto& pk : packs){
            pk.data.assign((size_t)NB*G*32*64, 0);
            pk.scales.assign((size_t)N*G, 1.f);
            const auto& W = Ws[&pk-&packs[0]];
            // quantize into tmp row layout first
            std::vector<int8_t> Wq(W.size());
            for(int n=0;n<N;n++) for(int g=0;g<G;g++){
                int b=g*64,e=std::min(K,b+64); float mx=0;
                for(int k=b;k<e;k++) mx=std::max(mx,std::fabs(W[(size_t)n*K+k]));
                float sc=mx>0?mx/127.f:1.f; pk.scales[(size_t)n*G+g]=sc;
                for(int k=b;k<e;k++){ long v=lround(W[(size_t)n*K+k]/sc); Wq[(size_t)n*K+k]=(int8_t)std::clamp(v,-127L,127L); }
            }
            for(int nb=0;nb<NB;nb++) for(int g=0;g<G;g++){
                int8_t* panel = pk.data.data() + ((size_t)nb*G+g)*32*64;
                for(int n=0;n<32;n++){
                    int gn=nb*32+n;
                    if(gn<N) memcpy(panel+(size_t)n*64, Wq.data()+(size_t)gn*K+g*64, std::min(64,K-g*64));
                }
            }
        }
        auto gemm_q8 = [&](int buf){
            const PackedSet& pk=packs[buf];
            #pragma omp parallel for schedule(static)
            for(int nb=0;nb<NB;nb++){
                alignas(32) int32_t dots[4][4];
                for(int g=0;g<G;g++){
                    const int8_t* panel = pk.data.data() + ((size_t)nb*G+g)*32*64;
                    for(int m0=0;m0<M;m0+=4){
                        int mc=std::min(4,M-m0);
                        for(int n0=0;n0<32;n0+=4){
                            int nc=std::min(4,N-(nb*32+n0));
                            if(mc==4 && nc==4){
                                micro_4x4_group(Aq.data()+(size_t)m0*K+g*64, Aq.data()+(size_t)(m0+1)*K+g*64,
                                                Aq.data()+(size_t)(m0+2)*K+g*64, Aq.data()+(size_t)(m0+3)*K+g*64,
                                                panel+(size_t)n0*64, &dots[0][0]);
                                for(int m=0;m<4;m++) for(int n=0;n<4;n++){
                                    int gn=nb*32+n0+n;
                                    Yq[(size_t)(m0+m)*N+gn] += (float)dots[m][n] * sA[(size_t)(m0+m)*G+g] * pk.scales[(size_t)gn*G+g];
                                }
                            } else {
                                for(int m=0;m<mc;m++) for(int n=0;n<nc;n++){
                                    int gn=nb*32+n0+n; long d=0;
                                    for(int k=0;k<std::min(64,K-g*64);k++) d+=(long)Aq[(size_t)(m0+m)*K+g*64+k]*panel[((size_t)(n0+n))*64+k];
                                    Yq[(size_t)(m0+m)*N+gn] += (float)d * sA[(size_t)(m0+m)*G+g] * pk.scales[(size_t)gn*G+g];
                                }
                            }
                        }
                    }
                }
            }
        };
        double flops=2.0*M*N*K;
        // cold SGEMM: rotating weight buffers
        double best_s=1e30;
        for(int r=0;r<16;r++){ double t=now(); cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,Ws[r%BUFS].data(),K,0,Y.data(),N); double d=now()-t; if(d<best_s)best_s=d; }
        // cold Q8: rotating packed sets (packed once, outside timing)
        double best_q=1e30; int bestbuf=0;
        for(int r=0;r<16;r++){ std::fill(Yq.begin(),Yq.end(),0.f); double t=now(); gemm_q8(r%BUFS); double d=now()-t; if(d<best_q){best_q=d;bestbuf=r%BUFS;} }
        // accuracy vs SGEMM with same buffer as best_q (recompute SGEMM for that buffer)
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,Ws[bestbuf].data(),K,0,Y.data(),N);
        std::fill(Yq.begin(),Yq.end(),0.f); gemm_q8(bestbuf);
        double maxrel=0;
        for(size_t i=0;i<Y.size();i++){ double d=std::fabs(Y[i]-Yq[i]); double denom=std::max(1.0,std::fabs((double)Y[i])); maxrel=std::max(maxrel,d/denom); }
        printf("M=%d N=%d K=%d SGEMMcold %.1f GFLOPS | Q8panel-micro(OMP) %.1f GFLOPS | ratio %.2f | maxrel %.4g\n", M,N,K, flops/best_s/1e9, flops/best_q/1e9, best_q/best_s, maxrel);
    }
    return 0;
}
