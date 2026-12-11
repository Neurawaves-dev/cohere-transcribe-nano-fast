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
    std::vector<int8_t> data;
    std::vector<float> scales;
};

// ---- current kept microkernel: MR x 8 ----
template<int MR>
__attribute__((target("avx2,fma"))) static void micro8(const float* const* Arows,
                                                      const int8_t* Bpanel, const float* spanels,
                                                      float* const* outs, int K, int G){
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
            for(int m=0;m<MR;m++) acc[m]=_mm256_fmadd_ps(_mm256_set1_ps(Arows[m][k]),wf,acc[m]);
        }
        const __m256 sv=_mm256_loadu_ps(spanels+(size_t)g*8);
        for(int m=0;m<MR;m++) outf[m]=_mm256_fmadd_ps(acc[m],sv,outf[m]);
    }
    for(int m=0;m<MR;m++) _mm256_storeu_ps(outs[m],outf[m]);
}

// ---- NR=16 microkernel: MR x 16, B panel rows are 16 int8 per k ----
template<int MR>
__attribute__((target("avx2,fma"))) static void micro16(const float* const* Arows,
                                                        const int8_t* Bpanel, const float* spanels,
                                                        float* const* outs, int K, int G){
    __m256 outf[MR][2];
    for(int m=0;m<MR;m++){ outf[m][0]=_mm256_setzero_ps(); outf[m][1]=_mm256_setzero_ps(); }
    for(int g=0;g<G;g++){
        __m256 acc[MR][2];
        for(int m=0;m<MR;m++){ acc[m][0]=_mm256_setzero_ps(); acc[m][1]=_mm256_setzero_ps(); }
        const int kb=g*64;
        const int ke=std::min(64,K-kb);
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

int main(){
    struct Shape{int M,N,K;};
    const int BUFS=8;
    for(auto s: {Shape{313,768,3072}, Shape{313,3072,768}, Shape{125,768,3072}}){
        int M=s.M,N=s.N,K=s.K;
        int G=(K+63)/64;
        const int NB8=(N+7)/8;
        const int NB16=(N+15)/16;
        std::vector<float> X((size_t)M*K), Y((size_t)M*N), Yq((size_t)M*N,0.f);
        for(size_t i=0;i<X.size();i++) X[i]=sinf(i*0.001f)*2.f;
        std::vector<std::vector<float>> Ws(BUFS, std::vector<float>((size_t)N*K));
        for(auto& w: Ws) for(size_t i=0;i<w.size();i++) w[i]=cosf(i*0.0007f)*0.05f;
        std::vector<Pk> packs8(BUFS), packs16(BUFS);
        for(int buf=0;buf<BUFS;buf++){
            auto& W=Ws[buf];
            std::vector<int8_t> Wq(W.size());
            std::vector<float> sc8((size_t)NB8*G*8,1.f), sc16((size_t)NB16*G*16,1.f);
            for(int n=0;n<N;n++) for(int g=0;g<G;g++){
                int b=g*64,e=std::min(K,b+64); float mx=0;
                for(int k=b;k<e;k++) mx=std::max(mx,std::fabs(W[(size_t)n*K+k]));
                float sc=mx>0?mx/127.f:1.f;
                sc8[((size_t)(n/8)*G+g)*8+(n%8)]=sc;
                sc16[((size_t)(n/16)*G+g)*16+(n%16)]=sc;
                for(int k=b;k<e;k++){ long v=lround(W[(size_t)n*K+k]/sc); Wq[(size_t)n*K+k]=(int8_t)std::clamp(v,-127L,127L); }
            }
            auto& pk8=packs8[buf];
            pk8.data.assign((size_t)NB8*K*8,0); pk8.scales=sc8;
            for(int nb=0;nb<NB8;nb++){
                int8_t* panel=pk8.data.data()+(size_t)nb*K*8;
                for(int n=0;n<8;n++){ int gn=nb*8+n; if(gn<N) for(int k=0;k<K;k++) panel[(size_t)k*8+n]=Wq[(size_t)gn*K+k]; }
            }
            auto& pk16=packs16[buf];
            pk16.data.assign((size_t)NB16*K*16,0); pk16.scales=sc16;
            for(int nb=0;nb<NB16;nb++){
                int8_t* panel=pk16.data.data()+(size_t)nb*K*16;
                for(int n=0;n<16;n++){ int gn=nb*16+n; if(gn<N) for(int k=0;k<K;k++) panel[(size_t)k*16+n]=Wq[(size_t)gn*K+k]; }
            }
        }
        auto gemm8 = [&](int buf){
            const Pk& pk=packs8[buf];
            #pragma omp parallel for schedule(static)
            for(int nb=0;nb<NB8;nb++){
                const int8_t* panel=pk.data.data()+(size_t)nb*K*8;
                const float* spanels=pk.scales.data()+(size_t)nb*G*8;
                for(int m0=0;m0<M;m0+=8){
                    int mc=std::min(8,M-m0);
                    float* outs[8]; const float* arows[8];
                    for(int m=0;m<mc;m++){ arows[m]=X.data()+(size_t)(m0+m)*K; outs[m]=Yq.data()+(size_t)(m0+m)*N+nb*8; }
                    if(mc==8) micro8<8>(arows, panel, spanels, outs, K, G);
                    else {
                        int done=0;
                        if(mc>=4){ micro8<4>(arows, panel, spanels, outs, K, G); done=4; }
                        for(int m=done;m<mc;m++){ const float* a1[1]={arows[m]}; float* o1[1]={outs[m]}; micro8<1>(a1, panel, spanels, o1, K, G); }
                    }
                }
            }
        };
        auto gemm16_mr8 = [&](int buf){
            const Pk& pk=packs16[buf];
            #pragma omp parallel for schedule(static)
            for(int nb=0;nb<NB16;nb++){
                const int8_t* panel=pk.data.data()+(size_t)nb*K*16;
                const float* spanels=pk.scales.data()+(size_t)nb*G*16;
                for(int m0=0;m0<M;m0+=8){
                    int mc=std::min(8,M-m0);
                    float* outs[8]; const float* arows[8];
                    for(int m=0;m<mc;m++){ arows[m]=X.data()+(size_t)(m0+m)*K; outs[m]=Yq.data()+(size_t)(m0+m)*N+nb*16; }
                    if(mc==8) micro16<8>(arows, panel, spanels, outs, K, G);
                    else {
                        int done=0;
                        if(mc>=4){ micro16<4>(arows, panel, spanels, outs, K, G); done=4; }
                        for(int m=done;m<mc;m++){ const float* a1[1]={arows[m]}; float* o1[1]={outs[m]}; micro16<1>(a1, panel, spanels, o1, K, G); }
                    }
                }
            }
        };
        auto gemm16_mr4 = [&](int buf){
            const Pk& pk=packs16[buf];
            #pragma omp parallel for schedule(static)
            for(int nb=0;nb<NB16;nb++){
                const int8_t* panel=pk.data.data()+(size_t)nb*K*16;
                const float* spanels=pk.scales.data()+(size_t)nb*G*16;
                for(int m0=0;m0<M;m0+=4){
                    int mc=std::min(4,M-m0);
                    float* outs[4]; const float* arows[4];
                    for(int m=0;m<mc;m++){ arows[m]=X.data()+(size_t)(m0+m)*K; outs[m]=Yq.data()+(size_t)(m0+m)*N+nb*16; }
                    if(mc==4) micro16<4>(arows, panel, spanels, outs, K, G);
                    else for(int m=0;m<mc;m++){ const float* a1[1]={arows[m]}; float* o1[1]={outs[m]}; micro16<1>(a1, panel, spanels, o1, K, G); }
                }
            }
        };
        double flops=2.0*M*N*K;
        double bs=1e30,b8=1e30,b8r=1e30,b4=1e30; int bb=0;
        for(int r=0;r<12;r++){
            int buf=r%BUFS;
            double t=now(); cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,Ws[buf].data(),K,0,Y.data(),N); double d=now()-t; if(d<bs)bs=d;
            t=now(); gemm8(buf); d=now()-t; if(d<b8)b8=d;
            t=now(); gemm16_mr8(buf); d=now()-t; if(d<b8r){b8r=d;bb=buf;}
            t=now(); gemm16_mr4(buf); d=now()-t; if(d<b4)b4=d;
        }
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,Ws[bb].data(),K,0,Y.data(),N);
        gemm16_mr8(bb);
        double maxrel=0;
        for(size_t i=0;i<Y.size();i++){ double dd=std::fabs(Y[i]-Yq[i]); double den=std::max(1.0,std::fabs((double)Y[i])); maxrel=std::max(maxrel,dd/den); }
        printf("M=%d N=%d K=%d SGEMM %.1f | NR8 %.1f (x%.2f) | NR16xMR8 %.1f (x%.2f) | NR16xMR4 %.1f (x%.2f) GFLOPS | maxrel %.4g\n",
               M,N,K, flops/bs/1e9, flops/b8/1e9, b8/bs, flops/b8r/1e9, b8r/bs, flops/b4/1e9, b4/bs, maxrel);
    }
    return 0;
}
