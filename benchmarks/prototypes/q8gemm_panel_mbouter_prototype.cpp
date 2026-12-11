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

struct Pk{
    std::vector<int8_t> data;    // [nb8][K][8]
    std::vector<float> scales;   // [nb8][G][8]
};

template<int MR>
__attribute__((target("avx2,fma"))) static void micro_mr8(const float* const* Arows,
                                                          const int8_t* Bpanel, const float* spanels,
                                                          float* const* outs,
                                                          int K, int G){
    __m256 outf[MR];
    for(int m=0;m<MR;m++) outf[m]=_mm256_setzero_ps();
    for(int g=0;g<G;g++){
        __m256 acc[MR];
        for(int m=0;m<MR;m++) acc[m]=_mm256_setzero_ps();
        const int kb=g*64;
        const int ke=std::min(64,K-kb);
        for(int k=kb;k<kb+ke;k++){
            const __m256i wi=_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(Bpanel+(size_t)k*8)));
            const __m256 wf=_mm256_cvtepi32_ps(wi);
            for(int m=0;m<MR;m++){
                acc[m]=_mm256_fmadd_ps(_mm256_set1_ps(Arows[m][k]),wf,acc[m]);
            }
        }
        const __m256 sv=_mm256_loadu_ps(spanels+(size_t)g*8);
        for(int m=0;m<MR;m++) outf[m]=_mm256_fmadd_ps(acc[m],sv,outf[m]);
    }
    for(int m=0;m<MR;m++) _mm256_storeu_ps(outs[m],outf[m]);
}

static void run_block(const float* Arows_all, float* Yq, const Pk& pk, int M, int N, int K, int G, int NB8, int m0){
    int mc=std::min(8,M-m0);
    const float* arows[8]; float* orows[8];
    for(int m=0;m<mc;m++){ arows[m]=Arows_all+(size_t)(m0+m)*K; }
    for(int nb=0;nb<NB8;nb++){
        const int8_t* panel=pk.data.data()+(size_t)nb*K*8;
        const float* spanels=pk.scales.data()+(size_t)nb*G*8;
        for(int m=0;m<mc;m++) orows[m]=Yq+(size_t)(m0+m)*N+nb*8;
        if(mc==8) micro_mr8<8>(arows, panel, spanels, orows, K, G);
        else {
            int done=0;
            if(mc>=4){ micro_mr8<4>(arows, panel, spanels, orows, K, G); done=4; }
            for(int m=done;m<mc;m++){
                const float* ar1[1]={arows[m]}; float* or1[1]={orows[m]};
                micro_mr8<1>(ar1, panel, spanels, or1, K, G);
            }
        }
    }
}

int main(){
    struct Shape{int M,N,K;};
    const int BUFS=8;
    for(auto s: {Shape{125,3072,768}, Shape{125,768,3072}, Shape{618,3072,768}, Shape{618,768,3072}}){
        int M=s.M,N=s.N,K=s.K;
        int G=(K+63)/64;
        const int NB8=(N+7)/8;
        const int MB8=(M+7)/8;
        std::vector<float> X((size_t)M*K), Y((size_t)M*N), Yq((size_t)M*N,0.f);
        for(size_t i=0;i<X.size();i++) X[i]=sinf(i*0.001f)*2.f;
        std::vector<std::vector<float>> Ws(BUFS, std::vector<float>((size_t)N*K));
        for(auto& w: Ws) for(size_t i=0;i<w.size();i++) w[i]=cosf(i*0.0007f)*0.05f;
        std::vector<Pk> packs(BUFS);
        for(int buf=0;buf<BUFS;buf++){
            auto& pk=packs[buf]; auto& W=Ws[buf];
            pk.data.assign((size_t)NB8*K*8,0); pk.scales.assign((size_t)NB8*G*8,1.f);
            std::vector<int8_t> Wq(W.size());
            for(int n=0;n<N;n++) for(int g=0;g<G;g++){
                int b=g*64,e=std::min(K,b+64); float mx=0;
                for(int k=b;k<e;k++) mx=std::max(mx,std::fabs(W[(size_t)n*K+k]));
                float sc=mx>0?mx/127.f:1.f; pk.scales[((size_t)(n/8)*G+g)*8+(n%8)]=sc;
                for(int k=b;k<e;k++){ long v=lround(W[(size_t)n*K+k]/sc); Wq[(size_t)n*K+k]=(int8_t)std::clamp(v,-127L,127L); }
            }
            for(int nb=0;nb<NB8;nb++){
                int8_t* panel=pk.data.data()+(size_t)nb*K*8;
                for(int n=0;n<8;n++){
                    int gn=nb*8+n;
                    if(gn<N) for(int k=0;k<K;k++) panel[(size_t)k*8+n]=Wq[(size_t)gn*K+k];
                }
            }
        }
        auto gemm_nb_outer = [&](int buf){
            const Pk& pk=packs[buf];
            #pragma omp parallel for schedule(static)
            for(int nb=0;nb<NB8;nb++){
                const int8_t* panel=pk.data.data()+(size_t)nb*K*8;
                const float* spanels=pk.scales.data()+(size_t)nb*G*8;
                for(int mb=0;mb<MB8;mb++){
                    int m0=mb*8; int mc=std::min(8,M-m0);
                    float* outs[8]; const float* arows[8];
                    for(int m=0;m<mc;m++){ arows[m]=X.data()+(size_t)(m0+m)*K; outs[m]=Yq.data()+(size_t)(m0+m)*N+nb*8; }
                    if(mc==8) micro_mr8<8>(arows, panel, spanels, outs, K, G);
                    else {
                        int done=0;
                        if(mc>=4){ micro_mr8<4>(arows, panel, spanels, outs, K, G); done=4; }
                        for(int m=done;m<mc;m++){
                            const float* ar1[1]={arows[m]}; float* or1[1]={outs[m]};
                            micro_mr8<1>(ar1, panel, spanels, or1, K, G);
                        }
                    }
                }
            }
        };
        auto gemm_mb_outer = [&](int buf){
            const Pk& pk=packs[buf];
            #pragma omp parallel for schedule(static)
            for(int mb=0;mb<MB8;mb++){
                run_block(X.data(), Yq.data(), pk, M, N, K, G, NB8, mb*8);
            }
        };
        double flops=2.0*M*N*K;
        double best_s=1e30, best_nb=1e30, best_mb=1e30; int bestbuf=0;
        for(int r=0;r<12;r++){
            int buf=r%BUFS;
            double t=now(); cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,Ws[buf].data(),K,0,Y.data(),N); double ds=now()-t;
            if(ds<best_s)best_s=ds;
            t=now(); gemm_nb_outer(buf); double d1=now()-t;
            if(d1<best_nb)best_nb=d1;
            t=now(); gemm_mb_outer(buf); double d2=now()-t;
            if(d2<best_mb){best_mb=d2;bestbuf=buf;}
        }
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,Ws[bestbuf].data(),K,0,Y.data(),N);
        gemm_mb_outer(bestbuf);
        double maxrel=0;
        for(size_t i=0;i<Y.size();i++){ double d=std::fabs(Y[i]-Yq[i]); double denom=std::max(1.0,std::fabs((double)Y[i])); maxrel=std::max(maxrel,d/denom); }
        printf("M=%d N=%d K=%d SGEMMcold %.1f | NBouter %.1f (x%.2f) | MBouter %.1f (x%.2f) GFLOPS | maxrel %.4g\n",
               M,N,K, flops/best_s/1e9, flops/best_nb/1e9, best_nb/best_s, flops/best_mb/1e9, best_mb/best_s, maxrel);
    }
    return 0;
}
