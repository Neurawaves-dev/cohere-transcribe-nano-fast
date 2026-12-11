#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){printf("cuda err line %d: %s\n",__LINE__,cudaGetErrorString(e));exit(1);}}while(0)

__global__ void k_norm_cur(const int8_t* W, const float* scales, const float* x, float* y,int K,int rows,float eps){
    const int row=(blockIdx.x*(blockDim.x/32))+threadIdx.x/32; if(row>=rows)return;
    const int lane=threadIdx.x%32; const uint2* wrow=reinterpret_cast<const uint2*>(W+std::size_t(row)*K);
    const float* srow=scales+std::size_t(row)*(K/64); const int vecs=K/8; float acc=0.f,ssq=0.f;
    for(int v=lane;v<vecs;v+=32){ uint2 raw=__ldcs(wrow+v); const uint32_t words[2]={raw.x,raw.y};
        const float4* x4=reinterpret_cast<const float4*>(x+v*8); float4 xa=x4[0],xb=x4[1];
        const float xs[8]={xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w}; float p[4]={0.f,0.f,0.f,0.f};
        #pragma unroll
        for(int i=0;i<8;++i){ float w=(float)(((int32_t)(words[i>>2]<<(24-((i&3)*8))))>>24); p[i&3]=fmaf(w,xs[i],p[i&3]); ssq=fmaf(xs[i],xs[i],ssq); }
        acc=fmaf((p[0]+p[1])+(p[2]+p[3]),srow[v>>3],acc); }
    float sum=acc,ss=ssq; for(int d=16;d>0;d/=2){ sum+=__shfl_down_sync(0xffffffffu,sum,d); ss+=__shfl_down_sync(0xffffffffu,ss,d); }
    if(lane==0)y[row]=sum*rsqrtf(ss/static_cast<float>(K)+eps);
}
// plain GEMV with scalar epilogue scale (scale=1 degenerates to plain)
__global__ void k_plain_scale(const int8_t* W, const float* scales, const float* x, float* y,int K,int rows,const float* scale_ptr){
    const int row=(blockIdx.x*(blockDim.x/32))+threadIdx.x/32; if(row>=rows)return;
    const int lane=threadIdx.x%32; const uint2* wrow=reinterpret_cast<const uint2*>(W+std::size_t(row)*K);
    const float* srow=scales+std::size_t(row)*(K/64); const int vecs=K/8; float acc=0.f;
    for(int v=lane;v<vecs;v+=32){ uint2 raw=__ldcs(wrow+v); const uint32_t words[2]={raw.x,raw.y};
        const float4* x4=reinterpret_cast<const float4*>(x+v*8); float4 xa=x4[0],xb=x4[1];
        const float xs[8]={xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w}; float p[4]={0.f,0.f,0.f,0.f};
        #pragma unroll
        for(int i=0;i<8;++i){ float w=(float)(((int32_t)(words[i>>2]<<(24-((i&3)*8))))>>24); p[i&3]=fmaf(w,xs[i],p[i&3]); }
        acc=fmaf((p[0]+p[1])+(p[2]+p[3]),srow[v>>3],acc); }
    float sum=acc; for(int d=16;d>0;d/=2) sum+=__shfl_down_sync(0xffffffffu,sum,d);
    if(lane==0)y[row]=sum*(*scale_ptr);
}
// __ldg for x variant (plain, scale=1 const in epilogue via pointer still)
__global__ void k_plain_ldgx(const int8_t* W, const float* scales, const float* x, float* y,int K,int rows){
    const int row=(blockIdx.x*(blockDim.x/32))+threadIdx.x/32; if(row>=rows)return;
    const int lane=threadIdx.x%32; const uint2* wrow=reinterpret_cast<const uint2*>(W+std::size_t(row)*K);
    const float* srow=scales+std::size_t(row)*(K/64); const int vecs=K/8; float acc=0.f;
    for(int v=lane;v<vecs;v+=32){ uint2 raw=__ldcs(wrow+v); const uint32_t words[2]={raw.x,raw.y};
        const float4* x4=reinterpret_cast<const float4*>(x+v*8); float4 xa=__ldg(x4),xb=__ldg(x4+1);
        const float xs[8]={xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w}; float p[4]={0.f,0.f,0.f,0.f};
        #pragma unroll
        for(int i=0;i<8;++i){ float w=(float)(((int32_t)(words[i>>2]<<(24-((i&3)*8))))>>24); p[i&3]=fmaf(w,xs[i],p[i&3]); }
        acc=fmaf((p[0]+p[1])+(p[2]+p[3]),srow[v>>3],acc); }
    float sum=acc; for(int d=16;d>0;d/=2) sum+=__shfl_down_sync(0xffffffffu,sum,d);
    if(lane==0)y[row]=sum;
}
// separate rms scale kernel: 1 block, 128 threads
__global__ void k_scale(const float* x, float* scale_ptr,int K,float eps){
    __shared__ float red[128];
    float s=0.f;
    for(int i=threadIdx.x;i<K;i+=blockDim.x) s=fmaf(x[i],x[i],s);
    red[threadIdx.x]=s; __syncthreads();
    for(int st=64;st>0;st>>=1){ if(threadIdx.x<st) red[threadIdx.x]+=red[threadIdx.x+st]; __syncthreads(); }
    if(threadIdx.x==0) *scale_ptr=rsqrtf(red[0]/static_cast<float>(K)+eps);
}
// scale kernel + plain pair is launched back-to-back by caller

static uint64_t rng_state=0x123456789abcdefull;
static float frandn(){ float s=0; for(int i=0;i<4;i++){ rng_state^=rng_state>>12; rng_state^=rng_state<<25; rng_state^=rng_state>>27; uint32_t v=(uint32_t)(rng_state*0x2545F4914F6CDD1Dull>>32); s+=(v/4294967295.0f-0.5f);} return 2.0f*s; }

int main(){
    setvbuf(stdout,nullptr,_IOLBF,0);
    auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    { float* wa=nullptr; CK(cudaMalloc(&wa,256ull<<20)); CK(cudaMemset(wa,3,256ull<<20));
      double t0=now(); while(now()-t0<10.0){ CK(cudaMemsetAsync(wa,3,256ull<<20,nullptr)); CK(cudaDeviceSynchronize()); } CK(cudaFree(wa)); }
    const float EPS=1e-5f;
    cudaEvent_t ev0,ev1; CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
    struct Shape{const char* name;int rows,K;bool norm;int nlaunch;};
    for(auto s:{Shape{"gateup",6144,1024,true,100},Shape{"qkv",2048,1024,true,200},Shape{"lm_head",16384,1024,false,50},Shape{"down",1024,3072,false,200}}){
        const int R=s.rows,K=s.K,N=s.nlaunch;
        std::vector<float> Wh((size_t)R*K),Xh(K),NW(K);
        for(auto& v:Wh)v=frandn()*0.03f; for(int i=0;i<K;i++){Xh[i]=frandn();NW[i]=std::max(0.1f,1.0f+0.3f*frandn());}
        std::vector<int8_t> Wq((size_t)R*K); std::vector<float> scg((size_t)R*(K/64));
        for(int r=0;r<R;r++)for(int g=0;g<K/64;g++){ float mg=0;
            for(int k=g*64;k<g*64+64;k++){float fv=s.norm?Wh[(size_t)r*K+k]*NW[k]:Wh[(size_t)r*K+k];mg=std::max(mg,std::fabs(fv));}
            float sg=mg/127.0f;scg[(size_t)r*(K/64)+g]=sg;
            for(int k=g*64;k<g*64+64;k++){float fv=s.norm?Wh[(size_t)r*K+k]*NW[k]:Wh[(size_t)r*K+k];float q=std::round(fv/sg);Wq[(size_t)r*K+k]=(int8_t)std::max(-127.f,std::min(127.f,q));} }
        float *dX,*dY,*dSc,*dScale; CK(cudaMalloc(&dX,(size_t)K*4)); CK(cudaMalloc(&dY,(size_t)R*4)); CK(cudaMalloc(&dSc,(size_t)R*(K/64)*4)); CK(cudaMalloc(&dScale,4));
        CK(cudaMemcpy(dX,Xh.data(),(size_t)K*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dSc,scg.data(),(size_t)R*(K/64)*4,cudaMemcpyHostToDevice));
        float one=1.0f; CK(cudaMemcpy(dScale,&one,4,cudaMemcpyHostToDevice));
        int8_t *b0,*b1; CK(cudaMalloc(&b0,(size_t)R*K)); CK(cudaMalloc(&b1,(size_t)R*K));
        CK(cudaMemcpy(b0,Wq.data(),(size_t)R*K,cudaMemcpyHostToDevice)); CK(cudaMemcpy(b1,Wq.data(),(size_t)R*K,cudaMemcpyHostToDevice));
        auto launch=[&](int which,const int8_t* W){
            const int blocks=(R+3)/4;
            if(which==0){ if(s.norm) k_norm_cur<<<blocks,128>>>(W,dSc,dX,dY,K,R,EPS); else k_plain_ldgx<<<blocks,128>>>(W,dSc,dX,dY,K,R); }
            else if(which==1){ k_plain_scale<<<blocks,128>>>(W,dSc,dX,dY,K,R,dScale); }
            else if(which==2){ k_scale<<<1,128>>>(dX,dScale,K,EPS); k_plain_scale<<<blocks,128>>>(W,dSc,dX,dY,K,R,dScale); }
            else { k_scale<<<1,128>>>(dX,dScale,K,EPS); }
        };
        struct Arm{const char* name;int which;};
        std::vector<Arm> arms = s.norm ? std::vector<Arm>{{"norm_cur",0},{"plain+scalep",1},{"scale+plain",2},{"scale_only",3}}
                                       : std::vector<Arm>{{"plain_ldgx(cur-x)",0},{"plain+scalep",1},{"scale+plain",2},{"scale_only",3}};
        const int NA=arms.size();
        // correctness: norm_cur vs scale+plain
        if(s.norm){
            std::vector<float> ref(R),got(R);
            launch(0,b0); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(ref.data(),dY,(size_t)R*4,cudaMemcpyDeviceToHost));
            launch(2,b0); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(got.data(),dY,(size_t)R*4,cudaMemcpyDeviceToHost));
            double sse=0,sr=0,mx=0; for(int i=0;i<R;i++){double d=got[i]-ref[i];sse+=d*d;sr+=(double)ref[i]*ref[i];mx=std::max(mx,std::abs(d));}
            printf("  acc %s scale+plain vs norm_cur: relRMS %.3g maxdiff %.3g\n",s.name,std::sqrt(sse/std::max(sr,1e-300)),mx);
        }
        std::vector<double> tv[6];
        for(int r=0;r<9;r++){
            for(int step=0;step<NA;step++){
                int a=(step+r)%NA;
                int n = arms[a].which==3? N*4 : N;
                for(int i=0;i<5;i++)launch(arms[a].which,b0);
                CK(cudaDeviceSynchronize());
                CK(cudaEventRecord(ev0));
                for(int i=0;i<n;i++)launch(arms[a].which,i%2?b0:b1);
                CK(cudaEventRecord(ev1)); CK(cudaDeviceSynchronize());
                float ms=0; CK(cudaEventElapsedTime(&ms,ev0,ev1));
                tv[a].push_back(ms*1e-3/n);
            }
        }
        const double bytes=(double)R*K; double base=med(tv[0]);
        printf("%s rows=%d K=%d norm=%d:\n",s.name,R,K,(int)s.norm);
        for(int a=0;a<NA;a++) printf("  %-18s %.4f ms (%.0f GB/s) x%.3f\n",arms[a].name,med(tv[a])*1e3,bytes/med(tv[a])/1e9,med(tv[a])/base);
        CK(cudaFree(b0));CK(cudaFree(b1));CK(cudaFree(dX));CK(cudaFree(dY));CK(cudaFree(dSc));CK(cudaFree(dScale));
    }
    return 0;
}
