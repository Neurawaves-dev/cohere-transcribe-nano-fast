#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <vector>
#include <algorithm>
#include <cstring>
#include <immintrin.h>
#include <cblas.h>
extern "C" { void openblas_set_num_threads(int); int openblas_get_num_threads(); }
#include <omp.h>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}

struct Pk{ std::vector<int8_t> data; std::vector<float> scales; };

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

static void gemm_panel8(const Pk& pk, const float* X, float* Y, int M, int N, int K, int G, bool prefetch){
    const int NB8=(N+7)/8;
    #pragma omp parallel for schedule(static)
    for(int nb=0;nb<NB8;nb++){
        const int8_t* panel=pk.data.data()+(size_t)nb*K*8;
        const float* spanels=pk.scales.data()+(size_t)nb*G*8;
        if(prefetch && nb+1<NB8){
            const int8_t* nxt=pk.data.data()+(size_t)(nb+1)*K*8;
            for(size_t off=0;off<(size_t)K*8;off+=64) _mm_prefetch((const char*)(nxt+off),_MM_HINT_T0);
            const float* ns=pk.scales.data()+(size_t)(nb+1)*G*8;
            for(size_t off=0;off<(size_t)G*8*sizeof(float);off+=64) _mm_prefetch((const char*)((const int8_t*)ns+off),_MM_HINT_T0);
        }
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
}

int main(){
    const int BUFS=8;
    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    for(auto s : {std::pair{313,3072}, std::pair{125,3072}}){
        int M=s.first, K=s.second, N=768, G=(K+63)/64;
        struct Set { Pk pk; std::vector<float> W; };
        std::vector<Set> sets(BUFS);
        std::vector<float> X((size_t)M*K), Y((size_t)M*N);
        for(size_t i=0;i<X.size();i++) X[i]=sinf(i*0.001f)*2.f;
        for(int b=0;b<BUFS;b++){
            auto& st=sets[b];
            st.W.assign((size_t)N*K,0.f);
            for(size_t i=0;i<st.W.size();i++) st.W[i]=cosf((i+b*31337)*0.0007f)*0.05f;
            pack_mat(st.W,N,K,G,st.pk);
        }
        std::vector<double> t6,t4,tp8,tpf;
        const int REPS=24;
        for(int r=0;r<REPS;r++){
            int b=r%BUFS;
            auto& st=sets[b];
            int ord=r%4;
            for(int step=0;step<4;step++){
                int which=(ord+step)%4;
                double t=now();
                if(which==0){
                    openblas_set_num_threads(6);
                    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,st.W.data(),K,0,Y.data(),N);
                    t6.push_back(now()-t);
                } else if(which==1){
                    openblas_set_num_threads(4);
                    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,st.W.data(),K,0,Y.data(),N);
                    t4.push_back(now()-t);
                    openblas_set_num_threads(6);
                } else if(which==2){
                    gemm_panel8(st.pk,X.data(),Y.data(),M,N,K,G,false);
                    tp8.push_back(now()-t);
                } else {
                    gemm_panel8(st.pk,X.data(),Y.data(),M,N,K,G,true);
                    tpf.push_back(now()-t);
                }
            }
        }
        printf("M=%d down N=%d K=%d: SGEMM6T %.3f ms | SGEMM4T %.3f (x%.3f vs 6T) | panel8 %.3f (x%.3f) | panel8+pf %.3f (x%.3f vs panel8)\n",
               M,N,K, med(t6)*1e3, med(t4)*1e3, med(t4)/med(t6), med(tp8)*1e3, med(tp8)/med(t6), med(tpf)*1e3, med(tpf)/med(tp8));
    }
    return 0;
}
