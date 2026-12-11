#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <vector>
#include <algorithm>
#include <immintrin.h>
#include <cblas.h>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}

// Packed layout: for each block of 8 output cols, packed[k][8] int8 per k.
// Scales: per (col, group64) float, stored [n][groups] row-major.
struct PackedQ8 {
    int N, K, groups;
    std::vector<int8_t> data;   // [nblock][K][8]
    std::vector<float> scales;  // [N][groups]
};

PackedQ8 pack_weights(const std::vector<float>& W, int N, int K){
    PackedQ8 q; q.N=N; q.K=K; q.groups=(K+63)/64;
    q.scales.assign((size_t)N*q.groups, 1.f);
    int nb = (N+7)/8;
    q.data.assign((size_t)nb*K*8, 0);
    std::vector<int8_t> tmp((size_t)N*K);
    for(int n=0;n<N;n++){
        for(int g=0;g<q.groups;g++){
            int b=g*64, e=std::min(K,b+64);
            float mx=0; for(int k=b;k<e;k++) mx=std::max(mx,std::fabs(W[(size_t)n*K+k]));
            float sc=mx>0?mx/127.f:1.f; q.scales[(size_t)n*q.groups+g]=sc;
            for(int k=b;k<e;k++){ long v=lround(W[(size_t)n*K+k]/sc); tmp[(size_t)n*K+k]=(int8_t)std::clamp(v,-127L,127L); }
        }
    }
    for(int nblk=0;nblk<nb;nblk++){
        for(int k=0;k<K;k++){
            for(int j=0;j<8;j++){
                int n=nblk*8+j;
                q.data[((size_t)nblk*K+k)*8+j] = n<N ? tmp[(size_t)n*K+k] : 0;
            }
        }
    }
    return q;
}

__attribute__((target("avx2,fma"))) void q8_gemm_packed(const PackedQ8& q, const float* X, float* Y, int M){
    const int N=q.N, K=q.K, G=q.groups;
    const int nb=(N+7)/8;
    for(int nblk=0;nblk<nb;nblk++){
        const int n0=nblk*8;
        const int ncnt=std::min(8,N-n0);
        const int8_t* panel=q.data.data()+(size_t)nblk*K*8;
        for(int m0=0;m0<M;m0+=4){
            const int mc=std::min(4,M-m0);
            __m256 total[4];
            for(int m=0;m<mc;m++) total[m]=_mm256_setzero_ps();
            for(int g=0;g<G;g++){
                __m256 acc[4];
                for(int m=0;m<mc;m++) acc[m]=_mm256_setzero_ps();
                const int kb=g*64, ke=std::min(K,kb+64);
                for(int k=kb;k<ke;k++){
                    const __m256i wi=_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(panel+(size_t)k*8)));
                    const __m256 wf=_mm256_cvtepi32_ps(wi);
                    for(int m=0;m<mc;m++){
                        const __m256 avec=_mm256_set1_ps(X[(size_t)(m0+m)*K+k]);
                        acc[m]=_mm256_fmadd_ps(avec,wf,acc[m]);
                    }
                }
                // scales for cols n0..n0+7 at group g
                float sc648[8];
                for(int j=0;j<8;j++) sc648[j]= j<ncnt ? q.scales[(size_t)(n0+j)*G+g] : 0.f;
                const __m256 sv=_mm256_loadu_ps(sc648);
                for(int m=0;m<mc;m++) total[m]=_mm256_fmadd_ps(acc[m],sv,total[m]);
            }
            for(int m=0;m<mc;m++){
                float buf[8];
                _mm256_storeu_ps(buf,total[m]);
                for(int j=0;j<ncnt;j++) Y[(size_t)(m0+m)*N+n0+j]=buf[j];
            }
        }
    }
}

int main(){
    struct Shape{int M,N,K;};
    for(auto s: {Shape{125,3072,768}, Shape{125,768,3072}, Shape{250,768,768}, Shape{125,768,768}}){
        int M=s.M,N=s.N,K=s.K;
        std::vector<float> X((size_t)M*K), W((size_t)N*K), Y((size_t)M*N), Yq((size_t)M*N);
        for(size_t i=0;i<X.size();i++) X[i]=sinf(i*0.001f);
        for(size_t i=0;i<W.size();i++) W[i]=cosf(i*0.0007f)*0.05f;
        PackedQ8 q=pack_weights(W,N,K);
        auto best=[&](auto fn){ double b=1e30; for(int r=0;r<5;r++){double t=now();fn();double d=now()-t; if(d<b)b=d;} return b; };
        double t_sgemm=best([&]{ cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,W.data(),K,0,Y.data(),N); });
        double t_q8=best([&]{ q8_gemm_packed(q,X.data(),Yq.data(),M); });
        double flops=2.0*M*N*K;
        double maxrel=0;
        for(size_t i=0;i<Y.size();i++){ double d=std::fabs(Y[i]-Yq[i]); double denom=std::max(1.0,std::fabs((double)Y[i])); maxrel=std::max(maxrel,d/denom); }
        printf("M=%d N=%d K=%d SGEMM %.1f GFLOPS | Q8packed(1T) %.1f GFLOPS | ratio %.2f | maxrel %.4g\n", M,N,K, flops/t_sgemm/1e9, flops/t_q8/1e9, t_q8/t_sgemm, maxrel);
    }
    return 0;
}
