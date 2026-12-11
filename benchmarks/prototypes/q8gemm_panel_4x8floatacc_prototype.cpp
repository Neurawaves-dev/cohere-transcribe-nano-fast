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
__attribute__((target("avx2,fma"))) static void micro_4x8(const float* A0,const float* A1,const float* A2,const float* A3,
                                                          const int8_t* Bpanel, const float* spanels,
                                                          float* out0,float* out1,float* out2,float* out3,
                                                          int K, int G){
    const float* Arows[4]={A0,A1,A2,A3};
    __m256 outf[MR];
    for(int m=0;m<MR;m++) outf[m]=_mm256_setzero_ps();
    const float* Sp[4]={spanels,spanels,spanels,spanels};
    (void)Sp;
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
    float* outs[4]={out0,out1,out2,out3};
    for(int m=0;m<MR;m++) _mm256_storeu_ps(outs[m],outf[m]);
}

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
        auto gemm_q8 = [&](int buf){
            const Pk& pk=packs[buf];
            #pragma omp parallel for schedule(static)
            for(int nb=0;nb<NB8;nb++){
                const int8_t* panel=pk.data.data()+(size_t)nb*K*8;
                const float* spanels=pk.scales.data()+(size_t)nb*G*8;
                for(int m0=0;m0<M;m0+=4){
                    int mc=std::min(4,M-m0);
                    float* outs[4];
                    for(int m=0;m<mc;m++) outs[m]=Yq.data()+(size_t)(m0+m)*N+nb*8;
                    if(mc==4){
                        micro_4x8<4>(X.data()+(size_t)m0*K, X.data()+(size_t)(m0+1)*K, X.data()+(size_t)(m0+2)*K, X.data()+(size_t)(m0+3)*K,
                                     panel, spanels, outs[0],outs[1],outs[2],outs[3], K, G);
                    } else {
                        micro_4x8<1>(X.data()+(size_t)m0*K, nullptr, nullptr, nullptr,
                                     panel, spanels, outs[0],nullptr,nullptr,nullptr, K, G);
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
            t=now(); gemm_q8(buf); double dq=now()-t;
            if(dq<best_q){best_q=dq;bestbuf=buf;}
        }
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,Ws[bestbuf].data(),K,0,Y.data(),N);
        gemm_q8(bestbuf);
        double maxrel=0;
        for(size_t i=0;i<Y.size();i++){ double d=std::fabs(Y[i]-Yq[i]); double denom=std::max(1.0,std::fabs((double)Y[i])); maxrel=std::max(maxrel,d/denom); }
        printf("M=%d N=%d K=%d SGEMMcold %.1f GFLOPS | Q8panel4x8floatacc(OMP) %.1f GFLOPS | ratio %.2f | maxrel %.4g\n", M,N,K, flops/best_s/1e9, flops/best_q/1e9, best_q/best_s, maxrel);
    }
    return 0;
}
