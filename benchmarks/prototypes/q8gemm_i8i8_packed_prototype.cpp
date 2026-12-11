#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <vector>
#include <algorithm>
#include <immintrin.h>
#include <cblas.h>
#include <omp.h>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}

__attribute__((target("avx2,fma"))) inline int32_t dot64_i8(const int8_t* a, const int8_t* w, __m256i& acc){
    const __m256i one=_mm256_set1_epi16(1);
    for(int chunk=0;chunk<64;chunk+=32){
        __m256i av=_mm256_loadu_si256((const __m256i*)(a+chunk));
        __m256i wv=_mm256_loadu_si256((const __m256i*)(w+chunk));
        __m256i aabs=_mm256_abs_epi8(av);
        __m256i ws=_mm256_sign_epi8(wv,av);
        __m256i pairs=_mm256_maddubs_epi16(aabs,ws);
        acc=_mm256_add_epi32(acc,_mm256_madd_epi16(pairs,one));
    }
    __m128i low=_mm256_castsi256_si128(acc), high=_mm256_extracti128_si256(acc,1);
    __m128i sums=_mm_add_epi32(low,high);
    sums=_mm_add_epi32(sums,_mm_shuffle_epi32(sums,_MM_SHUFFLE(1,0,3,2)));
    sums=_mm_add_epi32(sums,_mm_shuffle_epi32(sums,_MM_SHUFFLE(2,3,0,1)));
    return _mm_cvtsi128_si32(sums);
}

int main(){
    struct Shape{int M,N,K;};
    for(auto s: {Shape{125,3072,768}, Shape{125,768,3072}, Shape{125,768,768}}){
        int M=s.M,N=s.N,K=s.K;
        int G=(K+63)/64;
        std::vector<float> X((size_t)M*K), W((size_t)N*K), Y((size_t)M*N), Yq((size_t)M*N,0.f);
        for(size_t i=0;i<X.size();i++) X[i]=sinf(i*0.001f);
        for(size_t i=0;i<W.size();i++) W[i]=cosf(i*0.0007f)*0.05f;
        std::vector<int8_t> Wq(W.size()); std::vector<float> sW((size_t)N*G);
        for(int n=0;n<N;n++) for(int g=0;g<G;g++){
            int b=g*64,e=std::min(K,b+64); float mx=0;
            for(int k=b;k<e;k++) mx=std::max(mx,std::fabs(W[(size_t)n*K+k]));
            float sc=mx>0?mx/127.f:1.f; sW[(size_t)n*G+g]=sc;
            for(int k=b;k<e;k++){ long v=lround(W[(size_t)n*K+k]/sc); Wq[(size_t)n*K+k]=(int8_t)std::clamp(v,-127L,127L); }
        }
        std::vector<int8_t> Aq(X.size()); std::vector<float> sA((size_t)M*G);
        for(int m=0;m<M;m++) for(int g=0;g<G;g++){
            int b=g*64,e=std::min(K,b+64); float mx=0;
            for(int k=b;k<e;k++) mx=std::max(mx,std::fabs(X[(size_t)m*K+k]));
            float sc=mx>0?mx/127.f:1.f; sA[(size_t)m*G+g]=sc;
            for(int k=b;k<e;k++){ long v=lround(X[(size_t)m*K+k]/sc); Aq[(size_t)m*K+k]=(int8_t)std::clamp(v,-127L,127L); }
        }
        // MR=1 x NR=8 tile: acc[m][n] as epi32 vectors is overkill; instead:
        // for each row m, for each col n: groups of 64 via dot64_i8 with
        // running epi32 acc per (m,n) kept in vector across chunks of the
        // SAME group only (hsums per group for scaling).
        auto gemm_q8 = [&]{
            #pragma omp parallel for schedule(static)
            for(int m=0;m<M;m++){
                const int8_t* arow=Aq.data()+(size_t)m*K;
                for(int n=0;n<N;n++){
                    const int8_t* wrow=Wq.data()+(size_t)n*K;
                    float out=0.f;
                    for(int g=0;g<G;g++){
                        __m256i acc=_mm256_setzero_si256();
                        int32_t d=0;
                        {
                            const int8_t* a=arow+g*64; const int8_t* w=wrow+g*64;
                            const int remain=std::min(64,K-g*64);
                            if(remain==64){ d=dot64_i8(a,w,acc); }
                            else { for(int k=0;k<remain;k++) d+=(int32_t)a[k]*w[k]; }
                        }
                        out += (float)d * sA[(size_t)m*G+g] * sW[(size_t)n*G+g];
                    }
                    Yq[(size_t)m*N+n]=out;
                }
            }
        };
        auto best=[&](auto fn){ double b=1e30; for(int r=0;r<5;r++){double t=now();fn();double d=now()-t; if(d<b)b=d;} return b; };
        double t_sgemm=best([&]{ cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,W.data(),K,0,Y.data(),N); });
        double t_q8=best([&]{ gemm_q8(); });
        double flops=2.0*M*N*K;
        double maxrel=0;
        for(size_t i=0;i<Y.size();i++){ double d=std::fabs(Y[i]-Yq[i]); double denom=std::max(1.0,std::fabs((double)Y[i])); maxrel=std::max(maxrel,d/denom); }
        printf("M=%d N=%d K=%d SGEMM %.1f GFLOPS | Q8-i8i8(OMP) %.1f GFLOPS | ratio %.2f | maxrel %.4g\n", M,N,K, flops/t_sgemm/1e9, flops/t_q8/1e9, t_q8/t_sgemm, maxrel);
    }
    return 0;
}
