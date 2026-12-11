#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <vector>
#include <algorithm>
#include <cblas.h>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}

extern "C" void cblas_sgemm_batch(const CBLAS_LAYOUT Layout, const CBLAS_TRANSPOSE *transa, const CBLAS_TRANSPOSE *transb,
                       const int *m, const int *n, const int *k, const float *alpha, const float *A[],
                       const int *lda, const float *B[], const int *ldb, const float *beta, float *C[],
                       const int *ldc, const int group_count, const int *group_size);

int main(){
    struct Shape{int M,N,K;};
    const int BUFS=8;
    for(auto s: {Shape{125,3072,768}, Shape{125,768,3072}, Shape{125,768,768}}){
        int M=s.M,N=s.N,K=s.K;
        std::vector<float> X((size_t)M*K), Y((size_t)M*N);
        for(size_t i=0;i<X.size();i++) X[i]=sinf(i*0.001f);
        std::vector<std::vector<float>> Ws(BUFS, std::vector<float>((size_t)N*K));
        std::vector<std::vector<float>> Wt(BUFS, std::vector<float>((size_t)K*N));
        for(int b=0;b<BUFS;b++){
            for(size_t i=0;i<Ws[b].size();i++) Ws[b][i]=cosf(i*0.0007f)*0.05f;
            for(int n=0;n<N;n++) for(int k=0;k<K;k++) Wt[b][(size_t)k*N+n]=Ws[b][(size_t)n*K+k];
        }
        double flops=2.0*M*N*K;
        double bestA=1e30, bestB=1e30, bestC=1e30;
        // interleaved reps to cancel drift; rotating cold buffers
        for(int r=0;r<24;r++){
            int buf=r%BUFS;
            double t=now(); cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,Ws[buf].data(),K,0,Y.data(),N); double dA=now()-t;
            t=now(); cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,M,N,K,1,X.data(),K,Wt[buf].data(),N,0,Y.data(),N); double dB=now()-t;
            if(dA<bestA)bestA=dA; if(dB<bestB)bestB=dB;
        }
        // batched pair (gate+up analogue): two GEMMs same shape back-to-back vs batched, hot-ish rotating pairs
        {
            std::vector<float> Y1((size_t)M*N), Y2((size_t)M*N);
            for(int r=0;r<16;r++){
                int b1=r%BUFS, b2=(r+1)%BUFS;
                double t=now();
                cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,Ws[b1].data(),K,0,Y1.data(),N);
                cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,X.data(),K,Ws[b2].data(),K,0,Y2.data(),N);
                double d=now()-t; if(d<bestC)bestC=d;
            }
            double bestBatch=1e30;
            for(int r=0;r<16;r++){
                int b1=r%BUFS, b2=(r+1)%BUFS;
                const float* A[2]={X.data(),X.data()}; const float* B[2]={Ws[b1].data(),Ws[b2].data()}; float* C[2]={Y1.data(),Y2.data()};
                CBLAS_TRANSPOSE ta[2]={CblasNoTrans,CblasNoTrans}, tb[2]={CblasTrans,CblasTrans};
                int m[2]={M,M}, n[2]={N,N}, k[2]={K,K}, lda[2]={K,K}, ldb[2]={K,K}, ldc[2]={N,N};
                float al[2]={1,1}, be[2]={0,0}; int gs=2;
                double t=now();
                cblas_sgemm_batch(CblasRowMajor,ta,tb,m,n,k,al,A,lda,B,ldb,be,C,ldc,1,&gs);
                double d=now()-t; if(d<bestBatch)bestBatch=d;
            }
            printf("M=%d N=%d K=%d TransB %.1f GFLOPS | pretransposed %.1f GFLOPS (ratio %.3f) | pair seq %.1f GFLOPS | pair batched %.1f GFLOPS (ratio %.3f)\n",
                   M,N,K, flops/bestA/1e9, flops/bestB/1e9, bestB/bestA, 2*flops/bestC/1e9, 2*flops/bestBatch/1e9, bestBatch/bestC);
            continue;
        }
    }
    return 0;
}
