#include <cstdio>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <cuda_runtime.h>
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){printf("cuda err %d: %s\n",__LINE__,cudaGetErrorString(e));exit(1);}}while(0)
int main(){
    setvbuf(stdout,nullptr,_IOLBF,0);
    const std::size_t bytes = 315ull*768*4; // 0.97 MB activation
    std::vector<float> hp(bytes/4, 1.0f);
    float* dp; CK(cudaMalloc(&dp,bytes));
    float* pp; CK(cudaHostAlloc(&pp,bytes,cudaHostAllocDefault));
    CK(cudaMemcpy(dp,hp.data(),bytes,cudaMemcpyHostToDevice));
    auto med=[&](std::vector<double>& v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
    const int REPS=51;
    // warmup
    for(int i=0;i<10;i++){ CK(cudaMemcpy(dp,hp.data(),bytes,cudaMemcpyHostToDevice)); CK(cudaMemcpy(hp.data(),dp,bytes,cudaMemcpyDeviceToHost)); }
    std::vector<double> a,b,c,d;
    for(int r=0;r<REPS;r++){
        double t=now(); CK(cudaMemcpy(dp,hp.data(),bytes,cudaMemcpyHostToDevice)); a.push_back(now()-t);
        t=now(); CK(cudaMemcpy(hp.data(),dp,bytes,cudaMemcpyDeviceToHost)); b.push_back(now()-t);
        t=now(); std::memcpy(pp,hp.data(),bytes); CK(cudaMemcpyAsync(dp,pp,bytes,cudaMemcpyHostToDevice,0)); CK(cudaStreamSynchronize(0)); c.push_back(now()-t);
        t=now(); CK(cudaMemcpyAsync(pp,dp,bytes,cudaMemcpyDeviceToHost,0)); CK(cudaStreamSynchronize(0)); std::memcpy(hp.data(),pp,bytes); d.push_back(now()-t);
    }
    printf("pageable H2D %.1f us (%.2f GB/s) | D2H %.1f us (%.2f GB/s)\n", med(a)*1e6, bytes/med(a)/1e9, med(b)*1e6, bytes/med(b)/1e9);
    printf("pinned   H2D %.1f us (%.2f GB/s) | D2H %.1f us (%.2f GB/s)\n", med(c)*1e6, bytes/med(c)/1e9, med(d)*1e6, bytes/med(d)/1e9);
    return 0;
}
