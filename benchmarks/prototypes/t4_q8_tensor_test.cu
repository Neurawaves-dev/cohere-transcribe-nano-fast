// Correctness-only direct comparison of the real integrated projection kernel.
// nvcc -O3 -std=c++17 -arch=sm_75 benchmarks/prototypes/t4_q8_tensor_test.cu -o /tmp/t4-q8-test
// /tmp/t4-q8-test        # on a T4 only; requires a CUDA runtime/device
#include "sm75_test.cuh"
#include <cuda_fp16.h>
#include <mma.h>
#include <cmath>
#include <cstdint>
#include <cstring>

#define NANO_Q8_KERNELS_ONLY 1
#define NANO_CUDA_Q8_TENSOR_EXPERIMENT 1
#include "../../native/nano/cuda_q8.cuh"

namespace {
void exact(const char* stage, const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) throw std::runtime_error("size mismatch");
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || std::memcmp(&a[i], &b[i], sizeof(float)))
            throw std::runtime_error(std::string(stage) + " mismatch at " + std::to_string(i));
    }
}

struct Weight {
    int k, n;
    std::vector<int8_t> codes;
    std::vector<__half> scales;
    std::vector<float> bias;
    Buffer<int8_t> q;
    Buffer<__half> d;
    Buffer<float> b;
    Weight(int k_, int n_, int seed) : k(k_), n(n_), codes(k*n), scales(k*n/32),
        bias(n), q(codes.size()), d(scales.size()), b(bias.size()) {
        for (size_t i = 0; i < codes.size(); ++i)
            codes[i] = int((i*41 + i/7*19 + seed*13) % 256) - 128;
        for (size_t i = 0; i < scales.size(); ++i)
            scales[i] = __float2half(float(1+(i*17+seed)%251)/2048.f);
        for (int c = 0; c < n; ++c) bias[c] = float(c%19-9+seed)*0.01f;
        q.upload(codes);
        d.upload(scales);
        b.upload(bias);
    }
    Q8Projection projection(float* out, bool with_bias) {
        return {{q.p,d.p,n,k}, with_bias ? b.p : nullptr,out};
    }
};

std::vector<float> initial(int m, int n) {
    std::vector<float> v(size_t(m)*n);
    for (size_t i = 0; i < v.size(); ++i) v[i] = float(int(i%17)-8)*0.125f;
    return v;
}

std::vector<float> reference(int m, int pitch, const Weight& w,
                             const std::vector<int8_t>& a,
                             const std::vector<float>& scale,
                             bool bias, bool residual, float residual_scale) {
    auto result = initial(m,w.n);
    for (int r=0; r<m; ++r) for (int c=0; c<w.n; ++c) {
        float sum = 0.f;
        for (int g=0; g<w.k/32; ++g) {
            int dot = 0;
            for (int k=0; k<32; ++k) {
                const size_t off = ((size_t(g)*8+k/4)*w.n+c)*4+k%4;
                dot += int(a[size_t(r)*w.k+g*32+k])*int(w.codes[off]);
            }
            sum = std::fma(float(dot),scale[g*pitch+r]*__half2float(w.scales[g*w.n+c]),sum);
        }
        const float val = sum + (bias ? w.bias[c] : 0.f);
        result[r*w.n+c] = residual ? std::fma(residual_scale,val,result[r*w.n+c]) : val;
    }
    return result;
}

template<Q8Op Op>
void run(int m, int n, int k, bool bias) {
    constexpr int arms = Op == Q8Op::QKV ? 3 : 1;
    const int pitch = (m+31)&~31;
    std::vector<int8_t> a(size_t(pitch)*k,0);
    std::vector<float> scale(size_t(k/32)*pitch,0.f);
    for (int r=0; r<m; ++r) {
        for (int j=0; j<k; ++j) a[size_t(r)*k+j] = int((r*53+j*79+j/3*5)%256)-128;
        for (int g=0; g<k/32; ++g)
            scale[g*pitch+r] = float(1+(g*11+r*7)%101)/1024.f;
    }
    std::vector<int> word(a.size()/4);
    std::memcpy(word.data(),a.data(),a.size());
    Buffer<int> q(word.size()); q.upload(word);
    Buffer<float> d(scale.size()); d.upload(scale);
    Q8Rows ar{q.p,d.p,k,pitch};
    Weight w0(k,n,1), w1(k,n,2), w2(k,n,3);
    Buffer<float> stock0(size_t(m)*n), stock1(size_t(m)*n), stock2(size_t(m)*n);
    Buffer<float> tensor0(size_t(m)*n), tensor1(size_t(m)*n), tensor2(size_t(m)*n);
    for (auto* y : {&stock0,&stock1,&stock2,&tensor0,&tensor1,&tensor2}) y->upload(initial(m,n));
    constexpr float residual_scale = 0.37f;
    q8_tile<Op><<<dim3(n/64,(m+63)/64,arms),256>>>(
        ar,m,w0.projection(stock0.p,bias),w1.projection(stock1.p,bias),w2.projection(stock2.p,bias),{},residual_scale);
    CK(cudaGetLastError());
    q8_tensor_tile<Op><<<dim3((n+15)/16,(m+15)/16,arms),32>>>(
        ar,m,w0.projection(tensor0.p,bias),w1.projection(tensor1.p,bias),w2.projection(tensor2.p,bias),residual_scale);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    const Weight* weights[] = {&w0,&w1,&w2};
    Buffer<float>* stock[] = {&stock0,&stock1,&stock2};
    Buffer<float>* tensor[] = {&tensor0,&tensor1,&tensor2};
    for (int i=0; i<arms; ++i) {
        auto ref = reference(m,pitch,*weights[i],a,scale,bias,Op==Q8Op::Residual,residual_scale);
        exact("scalar oracle / WMMA",ref,tensor[i]->read());
        exact("DP4A / WMMA",stock[i]->read(),tensor[i]->read());
        stock[i]->verify();
        tensor[i]->verify();
    }
    q.verify(); d.verify();
}
}

int main() {
    try {
        cudaDeviceProp p{};
        CK(cudaGetDeviceProperties(&p,0));
        const std::string name(p.name);
        if (p.major != 7 || p.minor != 5 ||
            (name != "Tesla T4" && name != "NVIDIA Tesla T4" && name != "NVIDIA T4"))
            throw std::runtime_error("This comparator is a T4-only experiment");
        CK(cudaSetDevice(0));
        for (int m : {1,16,17,32,33,65}) {
            for (int n : {64,128}) for (bool bias : {false,true}) {
                run<Q8Op::Linear>(m,n,96,bias);
                run<Q8Op::Residual>(m,n,96,bias);
                run<Q8Op::QKV>(m,n,96,bias);
            }
        }
        std::puts("PASS: T4 WMMA / DP4A / scalar oracle exact, group scales, row tails, bias and residual, QKV");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"FAIL: %s\n",e.what()); return 1;
    }
}
