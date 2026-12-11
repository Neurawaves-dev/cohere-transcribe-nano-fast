#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <vector>
#include <algorithm>
#include <cstring>
#include <immintrin.h>
#include <cstdint>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}

static inline int32_t hsum256(__m256i v){
    __m128i low=_mm256_castsi256_si128(v), high=_mm256_extracti128_si256(v,1);
    __m128i sums=_mm_add_epi32(low,high);
    sums=_mm_add_epi32(sums,_mm_shuffle_epi32(sums,_MM_SHUFFLE(1,0,3,2)));
    sums=_mm_add_epi32(sums,_mm_shuffle_epi32(sums,_MM_SHUFFLE(2,3,0,1)));
    return _mm_cvtsi128_si32(sums);
}

struct Buf {
    std::vector<float> W;          // [N][K] fp32 source
    std::vector<int8_t> q8;        // int8 codes
    std::vector<float> s8;         // [N][G]
    std::vector<uint8_t> q4;       // packed nibbles [N][K/2]
    std::vector<float> s4;         // [N][G]
    int N=0,K=0;
};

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

__attribute__((target("avx2,fma"))) static void matvec_q8(const Buf& q, const float* x, float* y,
                                                          std::vector<int8_t>& aq, std::vector<float>& sa){
    const int G=(q.K+63)/64;
    quant_act(x,q.K,G,aq,sa);
    const __m256i one=_mm256_set1_epi16(1);
    for(int r=0;r<q.N;r++){
        const int8_t* wrow=q.q8.data()+(size_t)r*q.K;
        float dot=0.f;
        for(int g=0;g<G;g++){
            int b=g*64,e=std::min(q.K,b+64);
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
            dot+=(float)partial*sa[g]*q.s8[(size_t)r*G+g];
        }
        y[r]=dot;
    }
}

// unpack 32 nibble codes (16 bytes) to epi8 values code-8 in order
static inline __m256i unpack32(const uint8_t* ptr){
    const __m128i pv=_mm_loadu_si128((const __m128i*)ptr);
    const __m128i mask=_mm_set1_epi8(0x0F);
    __m128i lo=_mm_and_si128(pv,mask);
    __m128i hi=_mm_and_si128(_mm_srli_epi16(pv,4),mask);
    __m256i lo16=_mm256_cvtepu8_epi16(lo);
    __m256i hi16=_mm256_cvtepu8_epi16(hi);
    __m256i c0=_mm256_unpacklo_epi16(lo16,hi16);
    __m256i c1=_mm256_unpackhi_epi16(lo16,hi16);
    __m256i codes=_mm256_packs_epi16(c0,c1);
    return _mm256_sub_epi8(codes,_mm256_set1_epi8(8));
}

__attribute__((target("avx2,fma"))) static void matvec_q4(const Buf& q, const float* x, float* y,
                                                          std::vector<int8_t>& aq, std::vector<float>& sa){
    const int G=(q.K+63)/64;
    quant_act(x,q.K,G,aq,sa);
    const __m256i one=_mm256_set1_epi16(1);
    for(int r=0;r<q.N;r++){
        const uint8_t* wrow=q.q4.data()+(size_t)r*(q.K/2);
        float dot=0.f;
        for(int g=0;g<G;g++){
            int b=g*64,e=std::min(q.K,b+64);
            __m256i acc=_mm256_setzero_si256();
            int k=b;
            for(;k+32<=e;k+=32){
                __m256i av=_mm256_loadu_si256((const __m256i*)(aq.data()+k));
                __m256i wv=unpack32(wrow+(k/2));
                __m256i aabs=_mm256_abs_epi8(av);
                __m256i ws=_mm256_sign_epi8(wv,av);
                __m256i pairs=_mm256_maddubs_epi16(aabs,ws);
                acc=_mm256_add_epi32(acc,_mm256_madd_epi16(pairs,one));
            }
            int32_t partial=hsum256(acc);
            for(;k<e;k++){
                int code=(wrow[k/2]>>((k&1)*4))&0xF;
                partial+=(int32_t)aq[k]*(code-8);
            }
            dot+=(float)partial*sa[g]*q.s4[(size_t)r*G+g];
        }
        y[r]=dot;
    }
}

static volatile float churn_sink=0.f;
static void churn(std::vector<float>& buf){
    float s=churn_sink;
    for(size_t i=0;i<buf.size();i+=4){ buf[i]=buf[i]*1.0000001f+0.001f; s+=buf[i]; }
    churn_sink=s;
}

int main(){
    struct Shape{int N,K;};
    const int BUFS=24;
    std::vector<float> evict(8<<20, 1.0f);
    for(auto s: {Shape{3072,768}, Shape{768,3072}, Shape{768,768}, Shape{16384,1024}}){
        int N=s.N,K=s.K,G=(K+63)/64;
        std::vector<Buf> bufs(BUFS);
        std::vector<float> X(K);
        for(int i=0;i<K;i++) X[i]=sinf(i*0.01f)*2.f;
        for(int b=0;b<BUFS;b++){
            auto& q=bufs[b];
            q.N=N; q.K=K;
            q.W.assign((size_t)N*K,0.f);
            for(size_t i=0;i<q.W.size();i++) q.W[i]=sinf((i+b*1000003)*0.0007f)*0.08f;
            q.q8.assign((size_t)N*K,0); q.s8.assign((size_t)N*G,1.f);
            q.q4.assign((size_t)N*(K/2),0); q.s4.assign((size_t)N*G,1.f);
            for(int n=0;n<N;n++) for(int g=0;g<G;g++){
                int be=g*64,e=std::min(K,be+64); float mx=0;
                for(int k=be;k<e;k++) mx=std::max(mx,std::fabs(q.W[(size_t)n*K+k]));
                float sc8=mx>0?mx/127.f:1.f, sc4=mx>0?mx/7.f:1.f;
                q.s8[(size_t)n*G+g]=sc8; q.s4[(size_t)n*G+g]=sc4;
                for(int k=be;k<e;k++){
                    float v=q.W[(size_t)n*K+k];
                    long c8=std::clamp(lround(v/sc8),-127L,127L);
                    q.q8[(size_t)n*K+k]=(int8_t)c8;
                    long c4=std::clamp(lround(v/sc4),-7L,7L)+8;
                    uint8_t& byte=q.q4[(size_t)n*(K/2)+k/2];
                    byte |= (uint8_t)(c4<<((k&1)*4));
                }
            }
        }
        std::vector<float> Y8(N),Y4(N),Yf(N);
        std::vector<int8_t> aq; std::vector<float> sa;
        std::vector<double> t8,t4;
        const int REPS=36;
        for(int r=0;r<REPS;r++){
            int buf=r%BUFS;
            if(r%2==0){
                churn(evict); double t=now(); matvec_q8(bufs[buf],X.data(),Y8.data(),aq,sa); t8.push_back(now()-t);
                churn(evict); t=now(); matvec_q4(bufs[buf],X.data(),Y4.data(),aq,sa); t4.push_back(now()-t);
            } else {
                churn(evict); double t=now(); matvec_q4(bufs[buf],X.data(),Y4.data(),aq,sa); t4.push_back(now()-t);
                churn(evict); t=now(); matvec_q8(bufs[buf],X.data(),Y8.data(),aq,sa); t8.push_back(now()-t);
            }
        }
        auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
        double m8=med(t8), m4=med(t4);
        // error vs fp32 reference on buf0
        matvec_q8(bufs[0],X.data(),Y8.data(),aq,sa);
        matvec_q4(bufs[0],X.data(),Y4.data(),aq,sa);
        double se8=0,se4=0,sref=0,mx4=0;
        for(int n=0;n<N;n++){
            double ref=0; const float* wrow=bufs[0].W.data()+(size_t)n*K;
            for(int k=0;k<K;k++) ref+=(double)wrow[k]*X[k];
            Yf[n]=(float)ref;
            double d8=Y8[n]-ref, d4=Y4[n]-ref;
            se8+=d8*d8; se4+=d4*d4; sref+=ref*ref;
            mx4=std::max(mx4,std::fabs(d4)/std::max(1.0,std::fabs(ref)));
        }
        printf("N=%d K=%d COLD q8 %.3f ms | q4 %.3f ms (x%.3f median) | relRMS q8 %.4g q4 %.4g | maxrel q4 %.3g\n",
               N,K, m8*1e3, m4*1e3, m4/m8, sqrt(se8/sref), sqrt(se4/sref), mx4);
    }
    return 0;
}
