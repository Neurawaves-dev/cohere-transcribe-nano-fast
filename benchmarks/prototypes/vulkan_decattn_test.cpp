#include <cstdint>
#include "nano.hpp"
#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>
namespace nano {
void configure_vulkan();
bool vulkan_cross_upload(int layer, const Matrix& keys, const Matrix& values);
bool vulkan_kv_append(int layer, int pos, const Matrix& k, const Matrix& v);
bool vulkan_decode_attention(const Matrix& q, int layer, bool cross, int len, int heads, int kv_heads, int hd, Matrix& out);
}
static uint32_t s=777; static float fr(){ s=s*1664525u+1013904223u; return ((s>>8)&0xffffff)/16777216.f-0.5f; }
static void cpu_ref(const std::vector<float>& q, const std::vector<float>& K, const std::vector<float>& V,
                    int len, int heads, int kvh, int hd, std::vector<float>& out){
    out.assign(heads*hd,0);
    float scale=1.f/std::sqrt((float)hd);
    int group=heads/kvh;
    for(int h=0;h<heads;h++){
        int kvh_idx=h/group;
        std::vector<float> sc(len);
        float mx=-1e30f;
        for(int t=0;t<len;t++){ float d=0; for(int dd=0;dd<hd;dd++) d+=q[h*hd+dd]*K[(size_t)t*(kvh*hd)+kvh_idx*hd+dd]; sc[t]=d*scale; mx=std::max(mx,sc[t]); }
        float sum=0; for(auto& v:sc){ v=std::exp(v-mx); sum+=v; }
        for(int t=0;t<len;t++){ float p=sc[t]/sum; for(int dd=0;dd<hd;dd++) out[h*hd+dd]+=p*V[(size_t)t*(kvh*hd)+kvh_idx*hd+dd]; }
    }
}
int main(){
    nano::configure_vulkan();
    const int HD=128;
    // cross test: heads=kv=8, len=322
    {
        const int len=322, heads=8, kvh=8;
        nano::Matrix K(len,1024), V(len,1024), q(1,1024);
        for(auto& v:K.data) v=fr(); for(auto& v:V.data) v=fr(); for(auto& v:q.data) v=fr();
        bool up=nano::vulkan_cross_upload(0,K,V);
        nano::Matrix out;
        bool ok=nano::vulkan_decode_attention(q,0,true,len,heads,kvh,HD,out);
        std::vector<float> ref; cpu_ref(q.data,K.data,V.data,len,heads,kvh,HD,ref);
        double me=0; for(size_t i=0;i<ref.size();i++) me=std::max(me,(double)std::abs(ref[i]-out.data[i]));
        printf("cross upload=%d ok=%d maxerr=%.3g\n",(int)up,(int)ok,me);
        for(int i=0;i<8;i++) printf("  [%d] got=%.4g ref=%.4g\n",i,(double)out.data[i],(double)ref[i]);
    }
    // self test: kvh=4, append 40 rows
    {
        const int len=40, heads=8, kvh=4;
        nano::Matrix q(1,1024);
        for(auto& v:q.data) v=fr();
        std::vector<float> Kall, Vall;
        bool app=true;
        for(int p=0;p<len;p++){
            nano::Matrix kk(1,512), vv(1,512);
            for(auto& v:kk.data){ v=fr(); Kall.push_back(v); }
            for(auto& v:vv.data){ v=fr(); Vall.push_back(v); }
            app = nano::vulkan_kv_append(1,p,kk,vv) && app;
        }
        nano::Matrix out;
        bool ok=nano::vulkan_decode_attention(q,1,false,len,heads,kvh,HD,out);
        std::vector<float> ref; cpu_ref(q.data,Kall,Vall,len,heads,kvh,HD,ref);
        double me=0; for(size_t i=0;i<ref.size();i++) me=std::max(me,(double)std::abs(ref[i]-out.data[i]));
        printf("self append=%d ok=%d maxerr=%.3g out0=%.4g ref0=%.4g\n",(int)app,(int)ok,me,(double)out.data[0],(double)ref[0]);
    }
    return 0;
}
