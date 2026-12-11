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
        for(int n=0;n<8;n++){
            int gn=nb*8+n;
            if(gn<N) for(int k=0;k<K;k++) panel[(size_t)k*8+n]=Wq[(size_t)gn*K+k];
        }
    }
}

int main(){
    const int K=768, D=768, G=(K+63)/64;
    const int BUFS=8;
    struct Set { Pk pq,pk_,pv,pf; std::vector<float> wq,wk,wv,wf; };
    std::vector<Set> sets(BUFS);
    for(int b=0;b<BUFS;b++){
        auto& st=sets[b];
        st.wq.assign((size_t)D*K,0.f); st.wk.assign((size_t)D*K,0.f); st.wv.assign((size_t)D*K,0.f);
        for(size_t i=0;i<st.wq.size();i++){
            st.wq[i]=sinf((i+b*7919)*0.0007f)*0.05f;
            st.wk[i]=cosf((i+b*104729)*0.0009f)*0.05f;
            st.wv[i]=sinf((i*3+b*1299709)*0.0011f)*0.05f;
        }
        st.wf.assign((size_t)3*D*K,0.f);
        memcpy(st.wf.data(), st.wq.data(), (size_t)D*K*4);
        memcpy(st.wf.data()+(size_t)D*K, st.wk.data(), (size_t)D*K*4);
        memcpy(st.wf.data()+(size_t)2*D*K, st.wv.data(), (size_t)D*K*4);
        pack_mat(st.wq,D,K,G,st.pq); pack_mat(st.wk,D,K,G,st.pk_); pack_mat(st.wv,D,K,G,st.pv);
        pack_mat(st.wf,3*D,K,G,st.pf);
    }
    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    for(int M : {313, 125}){
        std::vector<float> X((size_t)M*K), Yq((size_t)M*D), Yk((size_t)M*D), Yv((size_t)M*D), Yf((size_t)M*3*D), Yr((size_t)M*D);
        for(size_t i=0;i<X.size();i++) X[i]=sinf(i*0.001f)*2.f;
        std::vector<double> tsep, tfus, tsg;
        const int REPS=24;
        for(int r=0;r<REPS;r++){
            int b=r%BUFS;
            auto& st=sets[b];
            int ord=r%3;
            for(int step=0;step<3;step++){
                int which=(ord+step)%3;
                double t=now();
                if(which==0){
                    gemm_panel8(st.pq,X.data(),Yq.data(),M,D,K,G);
                    gemm_panel8(st.pk_,X.data(),Yk.data(),M,D,K,G);
                    gemm_panel8(st.pv,X.data(),Yv.data(),M,D,K,G);
                    tsep.push_back(now()-t);
                } else if(which==1){
                    gemm_panel8(st.pf,X.data(),Yf.data(),M,3*D,K,G);
                    tfus.push_back(now()-t);
                } else {
                    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,D,K,1,X.data(),K,st.wq.data(),K,0,Yq.data(),D);
                    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,D,K,1,X.data(),K,st.wk.data(),K,0,Yk.data(),D);
                    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,D,K,1,X.data(),K,st.wv.data(),K,0,Yv.data(),D);
                    tsg.push_back(now()-t);
                }
            }
        }
        double ms=med(tsep), mf=med(tfus), mg=med(tsg);
        auto& st0=sets[0];
        gemm_panel8(st0.pq,X.data(),Yr.data(),M,D,K,G);
        gemm_panel8(st0.pf,X.data(),Yf.data(),M,3*D,K,G);
        double mx=0; for(int m=0;m<M;m++) for(int j=0;j<D;j++) mx=std::max(mx,(double)fabsf(Yr[(size_t)m*D+j]-Yf[(size_t)m*3*D+j]));
        printf("M=%d QKV: sep3xpanel %.3f ms | fused %.3f ms (x%.3f vs sep) | SGEMMx3 %.3f ms (x%.3f vs fused) | maxdiff %.3g\n",
               M, ms*1e3, mf*1e3, mf/ms, mg*1e3, mg/mf, mx);
    }
    return 0;
}
