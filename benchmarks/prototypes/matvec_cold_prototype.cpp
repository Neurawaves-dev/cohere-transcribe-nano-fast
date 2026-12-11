#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <vector>
#include <algorithm>
#include <cstring>
#include <immintrin.h>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}

struct QW {
    std::vector<int8_t> data;      // [N][K] (current layout)
    std::vector<int8_t> packed;    // [rowblock][group][RB][64]
    std::vector<float> scales;     // [N][G]
    int rows=0, cols=0, rb=4;
};

static inline int32_t hsum256(__m256i v){
    __m128i low=_mm256_castsi256_si128(v), high=_mm256_extracti128_si256(v,1);
    __m128i sums=_mm_add_epi32(low,high);
    sums=_mm_add_epi32(sums,_mm_shuffle_epi32(sums,_MM_SHUFFLE(1,0,3,2)));
    sums=_mm_add_epi32(sums,_mm_shuffle_epi32(sums,_MM_SHUFFLE(2,3,0,1)));
    return _mm_cvtsi128_si32(sums);
}

static void quant_act(const float* x, int K, int G, std::vector<int8_t>& aq, std::vector<float>& sa){
    aq.resize(K); sa.resize(G);
    for(int g=0;g<G;g++){
        int b=g*64,e=std::min(K,b+64); float mx=0;
        for(int k=b;k<e;k++) mx=std::max(mx,std::fabs(x[k]));
        float sc=mx>0?mx/127.f:1.f; sa[g]=sc;
        float inv=1.f/sc;
        for(int k=b;k<e;k++){ long v=lround(x[k]*inv); aq[k]=(int8_t)std::clamp(v,-127L,127L); }
    }
}

// current runtime kernel
__attribute__((target("avx2,fma"))) static void matvec_cur(const QW& q, const float* x, float* y,
                                                          std::vector<int8_t>& aq, std::vector<float>& sa){
    const int G=(q.cols+63)/64;
    quant_act(x,q.cols,G,aq,sa);
    const __m256i one=_mm256_set1_epi16(1);
    for(int r=0;r<q.rows;r++){
        const int8_t* wrow=q.data.data()+(size_t)r*q.cols;
        float dot=0.f;
        for(int g=0;g<G;g++){
            int b=g*64,e=std::min(q.cols,b+64);
            __m256i acc=_mm256_setzero_si256();
            int k=b;
            for(;k+32<=e;k+=32){
                __m256i av=_mm256_loadu_si256((const __m256i*)(aq.data()+k));
                __m256i wv=_mm256_loadu_si256((const __m256i*)(wrow+k));
                __m256i aabs=_mm256_abs_epi8(av);
                __m256i ws=_mm256_sign_epi8(wv,av);
                __m256i pairs=_mm256_maddubs_epi16(aabs,ws);
                acc=_mm256_add_epi32(acc,_mm256_madd_epi16(pairs,one));
            }
            int32_t partial=hsum256(acc);
            for(;k<e;k++) partial+=(int32_t)aq[k]*wrow[k];
            dot+=(float)partial*sa[g]*q.scales[(size_t)r*G+g];
        }
        y[r]=dot;
    }
}

// contiguous blocked-layout kernel: RB rows per block, [rb][g][RB][64]
template<int RB>
__attribute__((target("avx2,fma"))) static void matvec_blk(const QW& q, const float* x, float* y,
                                                           std::vector<int8_t>& aq, std::vector<float>& sa){
    const int G=(q.cols+63)/64;
    quant_act(x,q.cols,G,aq,sa);
    const __m256i one=_mm256_set1_epi16(1);
    const int NB=(q.rows+RB-1)/RB;
    for(int rb=0;rb<NB;rb++){
        const int rc=std::min(RB,q.rows-rb*RB);
        float dot[RB]={};
        const int8_t* blk=q.packed.data()+(size_t)rb*G*RB*64;
        for(int g=0;g<G;g++){
            const int b=g*64,e=std::min(q.cols,b+64);
            const int glen=e-b;
            __m256i acc[RB];
            for(int r=0;r<RB;r++) acc[r]=_mm256_setzero_si256();
            const int8_t* gblk=blk+(size_t)g*RB*64;
            int kk=0;
            for(;kk+32<=glen;kk+=32){
                __m256i av=_mm256_loadu_si256((const __m256i*)(aq.data()+b+kk));
                __m256i aabs=_mm256_abs_epi8(av);
                for(int r=0;r<rc;r++){
                    __m256i wv=_mm256_loadu_si256((const __m256i*)(gblk+(size_t)r*64+kk));
                    __m256i ws=_mm256_sign_epi8(wv,av);
                    __m256i pairs=_mm256_maddubs_epi16(aabs,ws);
                    acc[r]=_mm256_add_epi32(acc[r],_mm256_madd_epi16(pairs,one));
                }
            }
            for(int r=0;r<rc;r++){
                int32_t partial=hsum256(acc[r]);
                const int8_t* wrow=gblk+(size_t)r*64;
                for(int t=kk;t<glen;t++) partial+=(int32_t)aq[b+t]*wrow[t];
                dot[r]+=(float)partial*sa[g]*q.scales[(size_t)(rb*RB+r)*G+g];
            }
        }
        for(int r=0;r<rc;r++) y[rb*RB+r]=dot[r];
    }
}


// parallel row-split variant of current kernel (6 threads)
__attribute__((target("avx2,fma"))) static void matvec_cur_par(const QW& q, const float* x, float* y,
                                                              std::vector<int8_t>& aq, std::vector<float>& sa){
    const int G=(q.cols+63)/64;
    quant_act(x,q.cols,G,aq,sa);
    const __m256i one=_mm256_set1_epi16(1);
    #pragma omp parallel for schedule(static)
    for(int r=0;r<q.rows;r++){
        const int8_t* wrow=q.data.data()+(size_t)r*q.cols;
        float dot=0.f;
        for(int g=0;g<G;g++){
            int b=g*64,e=std::min(q.cols,b+64);
            __m256i acc=_mm256_setzero_si256();
            int k=b;
            for(;k+32<=e;k+=32){
                __m256i av=_mm256_loadu_si256((const __m256i*)(aq.data()+k));
                __m256i wv=_mm256_loadu_si256((const __m256i*)(wrow+k));
                __m256i aabs=_mm256_abs_epi8(av);
                __m256i ws=_mm256_sign_epi8(wv,av);
                __m256i pairs=_mm256_maddubs_epi16(aabs,ws);
                acc=_mm256_add_epi32(acc,_mm256_madd_epi16(pairs,one));
            }
            int32_t partial=hsum256(acc);
            for(;k<e;k++) partial+=(int32_t)aq[k]*wrow[k];
            dot+=(float)partial*sa[g]*q.scales[(size_t)r*G+g];
        }
        y[r]=dot;
    }
}


// current kernel with 2 independent accumulators per row (even/odd chunks)
__attribute__((target("avx2,fma"))) static void matvec_cur2a(const QW& q, const float* x, float* y,
                                                           std::vector<int8_t>& aq, std::vector<float>& sa){
    const int G=(q.cols+63)/64;
    quant_act(x,q.cols,G,aq,sa);
    const __m256i one=_mm256_set1_epi16(1);
    for(int r=0;r<q.rows;r++){
        const int8_t* wrow=q.data.data()+(size_t)r*q.cols;
        float dot=0.f;
        for(int g=0;g<G;g++){
            int b=g*64,e=std::min(q.cols,b+64);
            __m256i acc0=_mm256_setzero_si256(), acc1=_mm256_setzero_si256();
            int k=b;
            for(;k+32<=e;k+=32){
                __m256i av=_mm256_loadu_si256((const __m256i*)(aq.data()+k));
                __m256i wv=_mm256_loadu_si256((const __m256i*)(wrow+k));
                __m256i aabs=_mm256_abs_epi8(av);
                __m256i ws=_mm256_sign_epi8(wv,av);
                __m256i pairs=_mm256_maddubs_epi16(aabs,ws);
                if(((k-b)>>5)&1) acc1=_mm256_add_epi32(acc1,_mm256_madd_epi16(pairs,one));
                else acc0=_mm256_add_epi32(acc0,_mm256_madd_epi16(pairs,one));
                k+=32;
                if(k+32>e) break;
                av=_mm256_loadu_si256((const __m256i*)(aq.data()+k));
                wv=_mm256_loadu_si256((const __m256i*)(wrow+k));
                aabs=_mm256_abs_epi8(av);
                ws=_mm256_sign_epi8(wv,av);
                pairs=_mm256_maddubs_epi16(aabs,ws);
                acc1=_mm256_add_epi32(acc1,_mm256_madd_epi16(pairs,one));
            }
            int32_t partial=hsum256(_mm256_add_epi32(acc0,acc1));
            for(;k<e;k++) partial+=(int32_t)aq[k]*wrow[k];
            dot+=(float)partial*sa[g]*q.scales[(size_t)r*G+g];
        }
        y[r]=dot;
    }
}

static volatile float churn_sink=0.f;
static void churn(std::vector<float>& buf){
    // touch ~32MB to evict L2/L3 between timed calls (untimed)
    float s=churn_sink;
    for(size_t i=0;i<buf.size();i+=4){ buf[i]=buf[i]*1.0000001f+0.001f; s+=buf[i]; }
    churn_sink=s;
}

int main(){
    struct Shape{int N,K;};
    const int BUFS=24;
    std::vector<float> evict(8<<20, 1.0f); // 32MB
    for(auto s: {Shape{3072,768}, Shape{768,3072}, Shape{768,768}}){
        int N=s.N,K=s.K,G=(K+63)/64;
        std::vector<QW> bufs(BUFS);
        std::vector<float> X(K);
        for(int i=0;i<K;i++) X[i]=sinf(i*0.01f)*2.f;
        for(int b=0;b<BUFS;b++){
            auto& qw=bufs[b];
            qw.rows=N; qw.cols=K;
            qw.data.assign((size_t)N*K,0); qw.scales.assign((size_t)N*G,1.f);
            for(int n=0;n<N;n++) for(int g=0;g<G;g++){
                int be=g*64,e=std::min(K,be+64); float mx=0;
                for(int k=be;k<e;k++){ float v=sinf((n*977+k*31+b*31337)*0.0007f)*0.08f; mx=std::max(mx,std::fabs(v)); qw.data[(size_t)n*K+k]=(int8_t)lround(v*127.f/(mx+1e-12f)*0.5f); }
                qw.scales[(size_t)n*G+g]=mx>0?mx/127.f:1.f;
            }
            // pack RB=8 layout (superset; blk4 uses first 4 rows' segments? No: separate pack per RB needed.
            // Pack with RB=8 geometry; blk4 kernel called with rb=8 geometry would be wrong.
            // -> pack RB=4 and RB=8 separately stored flattened with stride param via two arrays:
            qw.packed.assign((size_t)((N+7)/8)*G*8*64,0);
            for(int rb=0;rb<(N+7)/8;rb++) for(int g=0;g<G;g++) for(int r=0;r<8;r++){
                int gn=rb*8+r; if(gn>=N) break;
                memcpy(qw.packed.data()+(((size_t)rb*G+g)*8+r)*64, qw.data.data()+(size_t)gn*K+g*64, std::min(64,K-g*64));
            }
        }
        std::vector<float> Y1(N),Y2(N),Y4(N),Y8(N);
        std::vector<int8_t> aq; std::vector<float> sa;
        std::vector<double> tc,t4,t8,tp,t2a;
        const int REPS=36;
        for(int r=0;r<REPS;r++){
            int buf=r%BUFS;
            // alternate kernel order by rep parity to cancel drift
            if(r%2==0){
                churn(evict); double t=now(); matvec_cur(bufs[buf],X.data(),Y1.data(),aq,sa); tc.push_back(now()-t);
                churn(evict); t=now(); matvec_blk<8>(bufs[buf],X.data(),Y8.data(),aq,sa); t8.push_back(now()-t);
                churn(evict); t=now(); matvec_cur_par(bufs[buf],X.data(),Y4.data(),aq,sa); tp.push_back(now()-t);
                churn(evict); t=now(); matvec_cur2a(bufs[buf],X.data(),Y2.data(),aq,sa); t2a.push_back(now()-t);
            } else {
                churn(evict); double t=now(); matvec_cur_par(bufs[buf],X.data(),Y4.data(),aq,sa); tp.push_back(now()-t);
                churn(evict); t=now(); matvec_blk<8>(bufs[buf],X.data(),Y8.data(),aq,sa); t8.push_back(now()-t);
                churn(evict); t=now(); matvec_cur2a(bufs[buf],X.data(),Y2.data(),aq,sa); t2a.push_back(now()-t);
                churn(evict); t=now(); matvec_cur(bufs[buf],X.data(),Y1.data(),aq,sa); tc.push_back(now()-t);
            }
        }
        auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
        double mc=med(tc), m8=med(t8), mp=med(tp), m2a=med(t2a);
        matvec_cur(bufs[0],X.data(),Y1.data(),aq,sa);
        matvec_blk<8>(bufs[0],X.data(),Y8.data(),aq,sa);
        double md=0; for(int i=0;i<N;i++) md=std::max(md,(double)fabsf(Y1[i]-Y8[i]));
        printf("N=%d K=%d COLD cur %.3f ms | blk8c %.3f (x%.3f) | par6 %.3f (x%.3f) | 2acc %.3f (x%.3f median) | maxdiff %.3g\n",
               N,K, mc*1e3, m8*1e3, m8/mc, mp*1e3, mp/mc, m2a*1e3, m2a/mc, md);
    }
    return 0;
}
