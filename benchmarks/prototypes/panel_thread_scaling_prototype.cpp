#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <vector>
#include <algorithm>
#include <cstring>
#include <immintrin.h>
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

static void gemm_panel8_t(const Pk& pk, const float* X, float* Y, int M, int N, int K, int G, int threads){
    const int NB8=(N+7)/8;
    #pragma omp parallel for schedule(static) num_threads(threads)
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
    struct Shape{int M,N,K;};
    const int BUFS=8;
    const int thread_opts[] = {1,2,3,4,6};
    for(auto s: {Shape{125,768,768}, Shape{125,3072,768}, Shape{125,768,3072}, Shape{313,768,768}, Shape{313,3072,768}}){
        int M=s.M,N=s.N,K=s.K,G=(K+63)/64;
        std::vector<Pk> packs(BUFS);
        std::vector<float> X((size_t)M*K), Y((size_t)M*N);
        for(size_t i=0;i<X.size();i++) X[i]=sinf(i*0.001f)*2.f;
        for(int b=0;b<BUFS;b++){
            std::vector<float> W((size_t)N*K);
            for(size_t i=0;i<W.size();i++) W[i]=cosf((i+b*31337)*0.0007f)*0.05f;
            pack_mat(W,N,K,G,packs[b]);
        }
        std::vector<std::vector<double>> times(5);
        const int REPS=40;
        for(int r=0;r<REPS;r++){
            int b=r%BUFS;
            int ord=r%5;
            for(int step=0;step<5;step++){
                int which=(ord+step)%5;
                double t=now();
                gemm_panel8_t(packs[b],X.data(),Y.data(),M,N,K,G,thread_opts[which]);
                times[which].push_back(now()-t);
            }
        }
        auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
        printf("M=%d N=%d K=%d:", M,N,K);
        for(int i=0;i<5;i++) printf(" t%d=%.3fms", thread_opts[i], med(times[i])*1e3);
        printf("\n");
    }
    return 0;
}
