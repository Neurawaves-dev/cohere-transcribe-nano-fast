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

struct Pk{ std::vector<int8_t> data; std::vector<float> scales; std::vector<float> W; };

template<int MR>
__attribute__((target("avx2,fma"))) static void micro8(const float* const* Arows,
                                                      const int8_t* Bpanel, const float* spanels,
                                                      float* const* outs, int K, int G){
    __m256 outf[MR];
    for(int m=0;m<MR;m++) outf[m]=_mm256_setzero_ps();
    for(int g=0;g<G;g++){
        __m256 acc[MR];
        for(int m=0;m<MR;m++) acc[m]=_mm256_setzero_ps();
        const int kb=g*64; const int ke=std::min(64,K-kb);
        for(int k=kb;k<kb+ke;k++){
            const __m256 wf=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(Bpanel+(size_t)k*8))));
            for(int m=0;m<MR;m++) acc[m]=_mm256_fmadd_ps(_mm256_set1_ps(Arows[m][k]),wf,acc[m]);
        }
        const __m256 sv=_mm256_loadu_ps(spanels+(size_t)g*8);
        for(int m=0;m<MR;m++) outf[m]=_mm256_fmadd_ps(acc[m],sv,outf[m]);
    }
    for(int m=0;m<MR;m++) _mm256_storeu_ps(outs[m],outf[m]);
}

static void gemm_panel8(const Pk& pk, const float* X, float* Y, int M, int N, int K, int G){
    const int NB8=(N+7)/8;
    #pragma omp parallel for schedule(static)
    for(int nb=0;nb<NB8;nb++){
        const int8_t* panel=pk.data.data()+(size_t)nb*K*8;
        const float* spanels=pk.scales.data()+(size_t)nb*G*8;
        for(int m0=0;m0<M;m0+=8){
            int mc=std::min(8,M-m0);
            float* outs[8]; const float* arows[8];
            for(int m=0;m<mc;m++){ arows[m]=X+(size_t)(m0+m)*K; outs[m]=Y+(size_t)(m0+m)*N+nb*8; }
            if(mc==8) micro8<8>(arows,panel,spanels,outs,K,G);
            else {
                int done=0;
                if(mc>=4){ micro8<4>(arows,panel,spanels,outs,K,G); done=4; }
                for(int m=done;m<mc;m++){ const float* a1[1]={arows[m]}; float* o1[1]={outs[m]}; micro8<1>(a1,panel,spanels,o1,K,G); }
            }
        }
    }
}

// k-blocked weight-stationary: convert [64][8] block once (with scales applied),
// reuse for all row blocks; accumulator tile lives in Y (cache resident).
__attribute__((target("avx2,fma"))) static void gemm_kblock(const Pk& pk, const float* X, float* Y,
                                                            int M, int N, int K, int G){
    const int NB8=(N+7)/8;
    #pragma omp parallel
    {
        std::vector<float> wbuf(64*8);
        #pragma omp for schedule(static)
        for(int nb=0;nb<NB8;nb++){
            const int8_t* panel=pk.data.data()+(size_t)nb*K*8;
            const float* spanels=pk.scales.data()+(size_t)nb*G*8;
            // zero accumulator tile in Y
            for(int m=0;m<M;m++) _mm256_storeu_ps(Y+(size_t)m*N+nb*8,_mm256_setzero_ps());
            for(int g=0;g<G;g++){
                const int kb=g*64; const int ke=std::min(64,K-kb);
                const __m256 sv=_mm256_loadu_ps(spanels+(size_t)g*8);
                for(int kk=0;kk<ke;kk++){
                    const __m256 wf=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(panel+(size_t)(kb+kk)*8))));
                    _mm256_storeu_ps(wbuf.data()+(size_t)kk*8,_mm256_mul_ps(wf,sv));
                }
                for(int m0=0;m0<M;m0+=8){
                    const int mc=std::min(8,M-m0);
                    __m256 acc[8];
                    for(int m=0;m<mc;m++) acc[m]=_mm256_loadu_ps(Y+(size_t)(m0+m)*N+nb*8);
                    for(int kk=0;kk<ke;kk++){
                        const __m256 wv=_mm256_loadu_ps(wbuf.data()+(size_t)kk*8);
                        const int k=kb+kk;
                        for(int m=0;m<mc;m++) acc[m]=_mm256_fmadd_ps(_mm256_set1_ps(X[(size_t)(m0+m)*K+k]),wv,acc[m]);
                    }
                    for(int m=0;m<mc;m++) _mm256_storeu_ps(Y+(size_t)(m0+m)*N+nb*8,acc[m]);
                }
            }
        }
    }
}

static void pack_mat(const std::vector<float>& W, int N, int K, int G, Pk& pk){
    const int NB8=(N+7)/8;
    pk.data.assign((size_t)NB8*K*8,0);
    pk.scales.assign((size_t)NB8*G*8,1.f);
    std::vector<int8_t> Wq(W.size());
    for(int n=0;n<N;n++) for(int g=0;g<G;g++){
        int b=g*64,e=std::min(K,b+64); float mx=0;
        for(int k=b;k<e;k++) mx=std::max(mx,std::fabs(W[(size_t)n*K+k]));
        float sc=mx>0?mx/127.f:1.f; pk.scales[((size_t)(n/8)*G+g)*8+(n%8)]=sc;
        for(int k=b;k<e;k++){ long v=lround(W[(size_t)n*K+k]/sc); Wq[(size_t)n*K+k]=(int8_t)std::clamp(v,-127L,127L); }
    }
    for(int nb=0;nb<NB8;nb++){
        int8_t* panel=pk.data.data()+(size_t)nb*K*8;
        for(int n=0;n<8;n++){ int gn=nb*8+n; if(gn<N) for(int k=0;k<K;k++) panel[(size_t)k*8+n]=Wq[(size_t)gn*K+k]; }
    }
    pk.W=W;
}

int main(){
    const int BUFS=8;
    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    for(auto s : {std::pair{313,768}, std::pair{313,3072}, std::pair{125,768}}){
        int M=s.first, K=s.second==768?3072:768, N=s.second;
        if(s.second==768){ K=3072; } else { K=768; }
        const int G=(K+63)/64;
        std::vector<Pk> sets(BUFS);
        std::vector<float> X((size_t)M*K), Y1((size_t)M*N), Y2((size_t)M*N), Yr((size_t)M*N);
        for(size_t i=0;i<X.size();i++) X[i]=sinf(i*0.001f)*2.f;
        for(int b=0;b<BUFS;b++){
            std::vector<float> W((size_t)N*K);
            for(size_t i=0;i<W.size();i++) W[i]=cosf((i+b*31337)*0.0007f)*0.05f;
            pack_mat(W,N,K,G,sets[b]);
        }
        std::vector<double> tsg,tp8,tkb;
        const int REPS=24;
        for(int r=0;r<REPS;r++){
            int b=r%BUFS;
            auto& st=sets[b];
            int ord=r%3;
            for(int step=0;step<3;step++){
                int which=(ord+step)%3;
                double t=now();
                if(which==0){
                    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,st.W.data(),K,0,Yr.data(),N);
                    tsg.push_back(now()-t);
                } else if(which==1){
                    gemm_panel8(st,X.data(),Y1.data(),M,N,K,G);
                    tp8.push_back(now()-t);
                } else {
                    gemm_kblock(st,X.data(),Y2.data(),M,N,K,G);
                    tkb.push_back(now()-t);
                }
            }
        }
        double msg=med(tsg), mp8=med(tp8), mkb=med(tkb);
        auto& st0=sets[0];
        gemm_panel8(st0,X.data(),Y1.data(),M,N,K,G);
        gemm_kblock(st0,X.data(),Y2.data(),M,N,K,G);
        double mx=0; for(size_t i=0;i<Y1.size();i++) mx=std::max(mx,(double)fabsf(Y1[i]-Y2[i]));
        printf("M=%d N=%d K=%d: SGEMM %.3f ms | panel8 %.3f (x%.3f) | kblock %.3f (x%.3f vs SGEMM, x%.3f vs panel8) | maxdiff %.3g\n",
               M,N,K, msg*1e3, mp8*1e3, mp8/msg, mkb*1e3, mkb/msg, mkb/mp8, mx);
    }
    return 0;
}
