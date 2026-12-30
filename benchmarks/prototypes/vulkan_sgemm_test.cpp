#include <cstdint>
#include "nano.hpp"
#include <cstdio>
#include <cmath>
#include <vector>
#include <chrono>
#include <cblas.h>
namespace nano { void configure_vulkan(); bool vulkan_linear(const Matrix&, const Tensor&, const Tensor*, Matrix&); }
static uint32_t s=12345; static float fr(){ s=s*1664525u+1013904223u; return ((s>>8)&0xffffff)/16777216.f-0.5f; }
int main(){
    nano::configure_vulkan();
    for (auto [M,N,K] : {std::tuple{37,65,129}, {650,2304,768}, {315,768,2304}, {16,16,16}, {322,322,96}, {322,96,322}, {322,1536,768}, {438,768,1536}, {650,768,768}}) {
        nano::Matrix x(M,K); static std::vector<nano::Tensor*> keep; auto* wp=new nano::Tensor(); keep.push_back(wp); nano::Tensor& w=*wp; w.shape={N,K}; w.data.resize((size_t)N*K); w.resident=true;
        for (auto& v:x.data) v=fr(); for (auto& v:w.data) v=fr()*0.1f;
        nano::Matrix y(M,N);
        bool ok = nano::vulkan_linear(x, w, nullptr, y);
        double maxerr=0, refmax=0; int bad=0, shown=0;
        for(int m=0;m<M;m++) for(int n=0;n<N;n++){ double a=0; for(int k=0;k<K;k++) a+=(double)x.data[(size_t)m*K+k]*w.data[(size_t)n*K+k]; double e=std::abs(a-y.data[(size_t)m*N+n]); maxerr=std::max(maxerr,e); refmax=std::max(refmax,std::abs(a)); if(e<=1e-3 && M<=16) printf("  GOOD m=%d n=%d got=%.4g ref=%.4g\n",m,n,(double)y.data[(size_t)m*N+n],a); if(e>1e-3){bad++; if(shown<5){printf("  bad m=%d n=%d got=%.4g ref=%.4g\n",m,n,(double)y.data[(size_t)m*N+n],a); shown++;}} }
        printf("M=%d N=%d K=%d ok=%d bad=%d/%d maxerr=%.3g refmax=%.3g\n",M,N,K,(int)ok,bad,M*N,maxerr,refmax);
        {
            const int REPS=20;
            nano::Matrix y2(M,N);
            std::vector<double> tv[7];
            const char* knames[7]={"","tiled","tiled32","rb","wtile","tiled32v2","tiled128"};
            for(int rot=0;rot<8;rot++) for(int kern=1;kern<=6;kern++){
                setenv("NANO_VULKAN_KERNEL", knames[kern], 1);
                for(int r=0;r<3;r++) nano::vulkan_linear(x,w,nullptr,y2);
                auto t0=std::chrono::steady_clock::now();
                for(int r=0;r<REPS;r++) nano::vulkan_linear(x,w,nullptr,y2);
                tv[kern].push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count()/REPS);
            }
            unsetenv("NANO_VULKAN_KERNEL");
            auto med=[&](std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; };
            std::vector<float> cy((size_t)M*N);
            auto t2=std::chrono::steady_clock::now();
            for(int r=0;r<REPS;r++) cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1.f,x.data.data(),K,w.data.data(),K,0.f,cy.data(),N);
            double cms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t2).count()/REPS;
            double gf=2.0*M*N*K;
            printf("  timing tiled %.3f ms (%.0f GF) tiled32 %.3f ms (%.0f GF) rb %.3f ms (%.0f GF) wtile %.3f ms (%.0f GF) t32v2 %.3f ms (%.0f GF) t128 %.3f ms (%.0f GF) cblas %.3f ms (%.0f GF)\n", med(tv[1]), gf/med(tv[1])/1e6, med(tv[2]), gf/med(tv[2])/1e6, med(tv[3]), gf/med(tv[3])/1e6, med(tv[4]), gf/med(tv[4])/1e6, med(tv[5]), gf/med(tv[5])/1e6, med(tv[6]), gf/med(tv[6])/1e6, cms, gf/cms/1e6);
        }
    }
    return 0;
}
