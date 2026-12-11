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

// vectorized exp replica (same polynomial family as exp_vec.hpp, simplified accurate expf path via _mm256_exp_ps approx poly)
__attribute__((target("avx2,fma"))) static inline __m256 exp256_ps(__m256 x){
    x=_mm256_max_ps(_mm256_set1_ps(-87.f),_mm256_min_ps(_mm256_set1_ps(87.f),x));
    __m256 fx=_mm256_floor_ps(_mm256_fmadd_ps(x,_mm256_set1_ps(1.44269504088896341f),_mm256_set1_ps(0.5f)));
    __m256 r=_mm256_fnmadd_ps(fx,_mm256_set1_ps(0.693359375f),x);
    r=_mm256_fnmadd_ps(fx,_mm256_set1_ps(-2.12194440e-4f),r);
    __m256 y=_mm256_set1_ps(1.9875691500e-4f);
    y=_mm256_fmadd_ps(y,r,_mm256_set1_ps(1.3981999507e-3f));
    y=_mm256_fmadd_ps(y,r,_mm256_set1_ps(8.3334519073e-3f));
    y=_mm256_fmadd_ps(y,r,_mm256_set1_ps(4.1665795894e-2f));
    y=_mm256_fmadd_ps(y,r,_mm256_set1_ps(1.6666665459e-1f));
    y=_mm256_fmadd_ps(y,r,_mm256_set1_ps(5.0000001201e-1f));
    __m256 z=_mm256_mul_ps(r,r);
    y=_mm256_fmadd_ps(y,z,r);
    y=_mm256_add_ps(y,_mm256_set1_ps(1.0f));
    __m256i ei=_mm256_cvtps_epi32(fx);
    ei=_mm256_add_epi32(ei,_mm256_set1_epi32(127));
    ei=_mm256_slli_epi32(ei,23);
    return _mm256_mul_ps(y,_mm256_castsi256_ps(ei));
}
__attribute__((target("avx2,fma"))) static void exp_inplace(float* d, int n){
    int i=0;
    for(;i+8<=n;i+=8) _mm256_storeu_ps(d+i,exp256_ps(_mm256_loadu_ps(d+i)));
    for(;i<n;i++) d[i]=expf(d[i]);
}
static void softmax_row(float* s, int n){
    float mx=*std::max_element(s,s+n);
    for(int i=0;i<n;i++) s[i]-=mx;
    exp_inplace(s,n);
    float sum=0.f; for(int i=0;i<n;i++) sum+=s[i];
    float inv=1.f/sum;
    for(int i=0;i<n;i++) s[i]*=inv;
}

struct Fields { std::vector<float> Q,K,V; };

static void attn_current(const Fields& f, float* out, int T, int H, int HD, int D){
    const float scale=1.0f/std::sqrt((float)HD);
    std::vector<float> scores(128*T);
    std::fill(out,out+(size_t)T*D,0.f);
    for(int h=0;h<H;h++){
        int off=h*HD;
        for(int first=0;first<T;first+=128){
            int cnt=std::min(128,T-first);
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,cnt,T,HD,scale,
                        f.Q.data()+(size_t)first*D+off,D, f.K.data()+off,D, 0.f, scores.data(), T);
            for(int r=0;r<cnt;r++) softmax_row(scores.data()+(size_t)r*T, T);
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,cnt,HD,T,1.0f,
                        scores.data(),T, f.V.data()+off,D, 0.f, out+(size_t)first*D+off, D);
        }
    }
}

// variant A: same SGEMMs, softmax restructured: all-heads scores then one parallel region.
static void attn_parsoftmax(const Fields& f, float* out, int T, int H, int HD, int D){
    const float scale=1.0f/std::sqrt((float)HD);
    std::vector<float> allscores((size_t)H*T*T);
    std::fill(out,out+(size_t)T*D,0.f);
    for(int h=0;h<H;h++){
        int off=h*HD;
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,T,T,HD,scale,
                    f.Q.data()+off,D, f.K.data()+off,D, 0.f, allscores.data()+(size_t)h*T*T, T);
    }
    #pragma omp parallel for schedule(static)
    for(int i=0;i<H*T;i++) softmax_row(allscores.data()+(size_t)i*T, T);
    for(int h=0;h<H;h++){
        int off=h*HD;
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,T,HD,T,1.0f,
                    allscores.data()+(size_t)h*T*T,T, f.V.data()+off,D, 0.f, out+off, D);
    }
}

// variant B: flash-style online softmax, QB=32/KB=32 blocks, SGEMM block scores, host rescale.
static void attn_flash(const Fields& f, float* out, int T, int H, int HD, int D){
    const float scale=1.0f/std::sqrt((float)HD);
    const int QB=32, KB=32;
    std::fill(out,out+(size_t)T*D,0.f);
    std::vector<float> scores((size_t)QB*KB), exps((size_t)QB*KB);
    std::vector<float> m(QB), l(QB);
    // parallel over (head, qblock)
    const int nqb=(T+QB-1)/QB;
    #pragma omp parallel for schedule(static)
    for(int task=0;task<H*nqb;task++){
        int h=task/nqb, qb=task%nqb;
        int off=h*HD;
        int first=qb*QB, cnt=std::min(QB,T-first);
        float* acc=out+(size_t)first*D+off;
        std::vector<float> mm(cnt,-1e30f), ll(cnt,0.f);
        std::vector<float> sc((size_t)QB*KB), ex((size_t)QB*KB);
        for(int kb0=0;kb0<T;kb0+=KB){
            int kcnt=std::min(KB,T-kb0);
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,cnt,kcnt,HD,scale,
                        f.Q.data()+(size_t)first*D+off,D, f.K.data()+(size_t)kb0*D+off,D, 0.f, sc.data(), KB);
            float newm[QB];
            for(int i=0;i<cnt;i++){
                float mx=mm[i];
                for(int j=0;j<kcnt;j++) mx=std::max(mx,sc[(size_t)i*KB+j]);
                newm[i]=mx;
                float rescale = (mm[i]==-1e30f)?0.f:expf(mm[i]-mx);
                if(rescale!=1.f){
                    float* arow=acc+(size_t)i*D;
                    for(int d=0;d<HD;d++) arow[d]*=rescale;
                    ll[i]*=rescale;
                }
                for(int j=0;j<kcnt;j++){ float e=expf(sc[(size_t)i*KB+j]-mx); ex[(size_t)i*KB+j]=e; ll[i]+=e; }
            }
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,cnt,HD,kcnt,1.0f,
                        ex.data(),KB, f.V.data()+(size_t)kb0*D+off,D, 1.f, acc, D);
            for(int i=0;i<cnt;i++) mm[i]=newm[i];
        }
        for(int i=0;i<cnt;i++){
            float inv=1.f/ll[i]; float* arow=acc+(size_t)i*D;
            for(int d=0;d<HD;d++) arow[d]*=inv;
        }
    }
    (void)scores;
}

int main(){
    const int H=8, HD=96, D=H*HD;
    const int BUFS=8;
    std::vector<Fields> bufs(BUFS);
    for(int b=0;b<BUFS;b++){
        auto& f=bufs[b];
        f.Q.assign((size_t)400*D,0.f); f.K.assign((size_t)400*D,0.f); f.V.assign((size_t)400*D,0.f);
        for(size_t i=0;i<f.Q.size();i++){ f.Q[i]=sinf((i+b*97)*0.001f); f.K[i]=cosf((i+b*131)*0.0013f)*0.5f; f.V[i]=sinf((i*7+b*17)*0.0007f); }
    }
    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    for(int T : {32,64,125,313}){
        std::vector<float> O1((size_t)T*D),O2((size_t)T*D),O3((size_t)T*D);
        std::vector<double> tc,tp,tf;
        const int REPS=21;
        for(int r=0;r<REPS;r++){
            int b=r%BUFS;
            int ord=r%3;
            for(int step=0;step<3;step++){
                int which=(ord+step)%3;
                double t=now();
                if(which==0){ attn_current(bufs[b],O1.data(),T,H,HD,D); tc.push_back(now()-t); }
                else if(which==1){ attn_parsoftmax(bufs[b],O2.data(),T,H,HD,D); tp.push_back(now()-t); }
                else { attn_flash(bufs[b],O3.data(),T,H,HD,D); tf.push_back(now()-t); }
            }
        }
        attn_current(bufs[0],O1.data(),T,H,HD,D);
        attn_parsoftmax(bufs[0],O2.data(),T,H,HD,D);
        attn_flash(bufs[0],O3.data(),T,H,HD,D);
        double d2=0,d3=0;
        for(size_t i=0;i<O1.size();i++){ d2=std::max(d2,(double)fabsf(O1[i]-O2[i])); d3=std::max(d3,(double)fabsf(O1[i]-O3[i])); }
        printf("T=%d attn: current %.3f ms | par-softmax %.3f (x%.3f) | flash %.3f (x%.3f) | maxdiff par %.3g flash %.3g\n",
               T, med(tc)*1e3, med(tp)*1e3, med(tp)/med(tc), med(tf)*1e3, med(tf)/med(tc), d2, d3);
    }
    return 0;
}
