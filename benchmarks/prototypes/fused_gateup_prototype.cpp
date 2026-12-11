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
__attribute__((target("avx2,fma"))) static void micro16(const float* const* Arows,
                                                        const int8_t* Bpanel, const float* spanels,
                                                        float* const* outs, int K, int G){
    __m256 outf[MR][2];
    for(int m=0;m<MR;m++){ outf[m][0]=_mm256_setzero_ps(); outf[m][1]=_mm256_setzero_ps(); }
    for(int g=0;g<G;g++){
        __m256 acc[MR][2];
        for(int m=0;m<MR;m++){ acc[m][0]=_mm256_setzero_ps(); acc[m][1]=_mm256_setzero_ps(); }
        const int kb=g*64; const int ke=std::min(64,K-kb);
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

// fused gate+up, NR=8: shared activation broadcasts
template<int MR>
__attribute__((target("avx2,fma"))) static void micro_fused8(const float* const* Arows,
                                                            const int8_t* Bg, const float* Sg,
                                                            const int8_t* Bu, const float* Su,
                                                            float* const* og, float* const* ou,
                                                            int K, int G){
    __m256 ogf[MR], ouf[MR];
    for(int m=0;m<MR;m++){ ogf[m]=_mm256_setzero_ps(); ouf[m]=_mm256_setzero_ps(); }
    for(int g=0;g<G;g++){
        __m256 ag[MR], au[MR];
        for(int m=0;m<MR;m++){ ag[m]=_mm256_setzero_ps(); au[m]=_mm256_setzero_ps(); }
        const int kb=g*64; const int ke=std::min(64,K-kb);
        for(int k=kb;k<kb+ke;k++){
            const __m256 wg=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(Bg+(size_t)k*8))));
            const __m256 wu=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(Bu+(size_t)k*8))));
            for(int m=0;m<MR;m++){
                const __m256 a=_mm256_set1_ps(Arows[m][k]);
                ag[m]=_mm256_fmadd_ps(a,wg,ag[m]);
                au[m]=_mm256_fmadd_ps(a,wu,au[m]);
            }
        }
        const __m256 svg=_mm256_loadu_ps(Sg+(size_t)g*8);
        const __m256 svu=_mm256_loadu_ps(Su+(size_t)g*8);
        for(int m=0;m<MR;m++){
            ogf[m]=_mm256_fmadd_ps(ag[m],svg,ogf[m]);
            ouf[m]=_mm256_fmadd_ps(au[m],svu,ouf[m]);
        }
    }
    for(int m=0;m<MR;m++){ _mm256_storeu_ps(og[m],ogf[m]); _mm256_storeu_ps(ou[m],ouf[m]); }
}

// fused gate+up, NR=16
template<int MR>
__attribute__((target("avx2,fma"))) static void micro_fused16(const float* const* Arows,
                                                             const int8_t* Bg, const float* Sg,
                                                             const int8_t* Bu, const float* Su,
                                                             float* const* og, float* const* ou,
                                                             int K, int G){
    __m256 ogf[MR][2], ouf[MR][2];
    for(int m=0;m<MR;m++){ ogf[m][0]=_mm256_setzero_ps(); ogf[m][1]=_mm256_setzero_ps(); ouf[m][0]=_mm256_setzero_ps(); ouf[m][1]=_mm256_setzero_ps(); }
    for(int g=0;g<G;g++){
        __m256 ag[MR][2], au[MR][2];
        for(int m=0;m<MR;m++){ ag[m][0]=_mm256_setzero_ps(); ag[m][1]=_mm256_setzero_ps(); au[m][0]=_mm256_setzero_ps(); au[m][1]=_mm256_setzero_ps(); }
        const int kb=g*64; const int ke=std::min(64,K-kb);
        for(int k=kb;k<kb+ke;k++){
            const int8_t* pg=Bg+(size_t)k*16;
            const int8_t* pu=Bu+(size_t)k*16;
            const __m256 wg0=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)pg)));
            const __m256 wg1=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(pg+8))));
            const __m256 wu0=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)pu)));
            const __m256 wu1=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(pu+8))));
            for(int m=0;m<MR;m++){
                const __m256 a=_mm256_set1_ps(Arows[m][k]);
                ag[m][0]=_mm256_fmadd_ps(a,wg0,ag[m][0]);
                ag[m][1]=_mm256_fmadd_ps(a,wg1,ag[m][1]);
                au[m][0]=_mm256_fmadd_ps(a,wu0,au[m][0]);
                au[m][1]=_mm256_fmadd_ps(a,wu1,au[m][1]);
            }
        }
        const __m256 svg0=_mm256_loadu_ps(Sg+(size_t)g*16);
        const __m256 svg1=_mm256_loadu_ps(Sg+(size_t)g*16+8);
        const __m256 svu0=_mm256_loadu_ps(Su+(size_t)g*16);
        const __m256 svu1=_mm256_loadu_ps(Su+(size_t)g*16+8);
        for(int m=0;m<MR;m++){
            ogf[m][0]=_mm256_fmadd_ps(ag[m][0],svg0,ogf[m][0]);
            ogf[m][1]=_mm256_fmadd_ps(ag[m][1],svg1,ogf[m][1]);
            ouf[m][0]=_mm256_fmadd_ps(au[m][0],svu0,ouf[m][0]);
            ouf[m][1]=_mm256_fmadd_ps(au[m][1],svu1,ouf[m][1]);
        }
    }
    for(int m=0;m<MR;m++){ _mm256_storeu_ps(og[m],ogf[m][0]); _mm256_storeu_ps(og[m]+8,ogf[m][1]); _mm256_storeu_ps(ou[m],ouf[m][0]); _mm256_storeu_ps(ou[m]+8,ouf[m][1]); }
}

template<int W, typename Micro>
static void gemm_panel(const Pk& pk, const float* X, float* Y, int M, int N, int K, int G){
    const int NB8=(N+W-1)/W;
    #pragma omp parallel for schedule(static)
    for(int nb=0;nb<NB8;nb++){
        const int8_t* panel=pk.data.data()+(size_t)nb*K*W;
        const float* spanels=pk.scales.data()+(size_t)nb*G*W;
        for(int m0=0;m0<M;m0+=8){
            int mc=std::min(8,M-m0);
            float* outs[8]; const float* arows[8];
            for(int m=0;m<mc;m++){ arows[m]=X+(size_t)(m0+m)*K; outs[m]=Y+(size_t)(m0+m)*N+nb*W; }
            if(mc==8) Micro::template run<8>(arows,panel,spanels,outs,K,G);
            else {
                int done=0;
                if(mc>=4){ Micro::template run<4>(arows,panel,spanels,outs,K,G); done=4; }
                for(int m=done;m<mc;m++){ const float* a1[1]={arows[m]}; float* o1[1]={outs[m]}; Micro::template run<1>(a1,panel,spanels,o1,K,G); }
            }
        }
    }
}
struct M8 { template<int MR> static void run(const float* const* a,const int8_t* b,const float* s,float* const* o,int K,int G){ micro8<MR>(a,b,s,o,K,G); } };
struct M16 { template<int MR> static void run(const float* const* a,const int8_t* b,const float* s,float* const* o,int K,int G){ micro16<MR>(a,b,s,o,K,G); } };

template<int W>
static void gemm_fused(const Pk& pg, const Pk& pu, const float* X, float* Yg, float* Yu, int M, int N, int K, int G){
    const int NB=(N+W-1)/W;
    #pragma omp parallel for schedule(static)
    for(int nb=0;nb<NB;nb++){
        const int8_t* bg=pg.data.data()+(size_t)nb*K*W;
        const float* sg=pg.scales.data()+(size_t)nb*G*W;
        const int8_t* bu=pu.data.data()+(size_t)nb*K*W;
        const float* su=pu.scales.data()+(size_t)nb*G*W;
        for(int m0=0;m0<M;m0+=8){
            int mc=std::min(8,M-m0);
            float* og[8]; float* ou[8]; const float* arows[8];
            for(int m=0;m<mc;m++){ arows[m]=X+(size_t)(m0+m)*K; og[m]=Yg+(size_t)(m0+m)*N+nb*W; ou[m]=Yu+(size_t)(m0+m)*N+nb*W; }
            if(mc==8){ if constexpr(W==16) micro_fused16<8>(arows,bg,sg,bu,su,og,ou,K,G); else micro_fused8<8>(arows,bg,sg,bu,su,og,ou,K,G); }
            else {
                int done=0;
                if(mc>=4){ if constexpr(W==16) micro_fused16<4>(arows,bg,sg,bu,su,og,ou,K,G); else micro_fused8<4>(arows,bg,sg,bu,su,og,ou,K,G); done=4; }
                for(int m=done;m<mc;m++){
                    const float* a1[1]={arows[m]}; float* og1[1]={og[m]}; float* ou1[1]={ou[m]};
                    if constexpr(W==16) micro_fused16<1>(a1,bg,sg,bu,su,og1,ou1,K,G); else micro_fused8<1>(a1,bg,sg,bu,su,og1,ou1,K,G);
                }
            }
        }
    }
}

int main(){
    const int M=313,N=3072,K=768,G=(K+63)/64;
    const int BUFS=8;
    const int NB8=(N+7)/8, NB16=(N+15)/16;
    std::vector<float> X((size_t)M*K), Yg((size_t)M*N), Yu((size_t)M*N), Yg2((size_t)M*N), Yu2((size_t)M*N);
    for(size_t i=0;i<X.size();i++) X[i]=sinf(i*0.001f)*2.f;
    struct Set { Pk g8,u8,g16,u16; std::vector<float> wg,wu; };
    std::vector<Set> sets(BUFS);
    auto pack = [&](const std::vector<float>& W, int Wd, Pk& pk){
        pk.data.assign((size_t)((N+Wd-1)/Wd)*K*Wd,0);
        pk.scales.assign((size_t)((N+Wd-1)/Wd)*G*Wd,1.f);
        std::vector<int8_t> Wq(W.size());
        for(int n=0;n<N;n++) for(int g=0;g<G;g++){
            int b=g*64,e=std::min(K,b+64); float mx=0;
            for(int k=b;k<e;k++) mx=std::max(mx,std::fabs(W[(size_t)n*K+k]));
            float sc=mx>0?mx/127.f:1.f; pk.scales[((size_t)(n/Wd)*G+g)*Wd+(n%Wd)]=sc;
            for(int k=b;k<e;k++){ long v=lround(W[(size_t)n*K+k]/sc); Wq[(size_t)n*K+k]=(int8_t)std::clamp(v,-127L,127L); }
        }
        for(int nb=0;nb<(N+Wd-1)/Wd;nb++){
            int8_t* panel=pk.data.data()+(size_t)nb*K*Wd;
            for(int n=0;n<Wd;n++){ int gn=nb*Wd+n; if(gn<N) for(int k=0;k<K;k++) panel[(size_t)k*Wd+n]=Wq[(size_t)gn*K+k]; }
        }
    };
    for(int b=0;b<BUFS;b++){
        auto& st=sets[b];
        st.wg.assign((size_t)N*K,0.f); st.wu.assign((size_t)N*K,0.f);
        for(size_t i=0;i<st.wg.size();i++){ st.wg[i]=cosf(i*0.0007f+b)*0.05f; st.wu[i]=sinf(i*0.0009f+b*3)*0.05f; }
        pack(st.wg,8,st.g8); pack(st.wu,8,st.u8); pack(st.wg,16,st.g16); pack(st.wu,16,st.u16);
    }
    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    std::vector<double> ts_sgemm, ts_sep16, ts_sep8, ts_f8, ts_f16;
    const int REPS=24;
    for(int r=0;r<REPS;r++){
        int b=r%BUFS;
        auto& st=sets[b];
        int ord=r%5;
        for(int step=0;step<5;step++){
            int which=(ord+step)%5;
            double t=now();
            if(which==0){
                cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,st.wg.data(),K,0,Yg.data(),N);
                cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,st.wu.data(),K,0,Yu.data(),N);
                ts_sgemm.push_back(now()-t);
            } else if(which==1){
                gemm_panel<16,M16>(st.g16,X.data(),Yg.data(),M,N,K,G);
                gemm_panel<16,M16>(st.u16,X.data(),Yu.data(),M,N,K,G);
                ts_sep16.push_back(now()-t);
            } else if(which==2){
                gemm_panel<8,M8>(st.g8,X.data(),Yg.data(),M,N,K,G);
                gemm_panel<8,M8>(st.u8,X.data(),Yu.data(),M,N,K,G);
                ts_sep8.push_back(now()-t);
            } else if(which==3){
                gemm_fused<8>(st.g8,st.u8,X.data(),Yg.data(),Yu.data(),M,N,K,G);
                ts_f8.push_back(now()-t);
            } else {
                gemm_fused<16>(st.g16,st.u16,X.data(),Yg.data(),Yu.data(),M,N,K,G);
                ts_f16.push_back(now()-t);
            }
        }
    }
    double ms=med(ts_sgemm), m16=med(ts_sep16), m8=med(ts_sep8), mf8=med(ts_f8), mf16=med(ts_f16);
    // correctness vs sgemm (buf0)
    auto& st0=sets[0];
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,st0.wg.data(),K,0,Yg2.data(),N);
    gemm_fused<16>(st0.g16,st0.u16,X.data(),Yg.data(),Yu.data(),M,N,K,G);
    double mx=0; for(size_t i=0;i<Yg.size();i++) mx=std::max(mx,(double)fabsf(Yg[i]-Yg2[i])/std::max(1.0,std::fabs((double)Yg2[i])));
    printf("M=%d gate+up pair: SGEMM x2 %.3f ms | sepNR16 %.3f (x%.3f) | sepNR8 %.3f (x%.3f) | fusedNR8 %.3f (x%.3f) | fusedNR16 %.3f (x%.3f) | maxrel %.4g\n",
           M, ms*1e3, m16*1e3, m16/ms, m8*1e3, m8/ms, mf8*1e3, mf8/ms, mf16*1e3, mf16/ms, mx);
    printf("fused16 vs sep16 ratio %.3f ; fused8 vs sep8 ratio %.3f\n", mf16/m16, mf8/m8);
    return 0;
}
