// Direct tests of the packed encoder kernels. Requires only the CUDA toolkit.
// Time the same projection mix as one encoder block with fixed synthetic
// inputs. This excludes attention, convolution, decoding, and host work.
#include "sm75_test.cuh"
#include <cuda_fp16.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>

#define NANO_Q8_KERNELS_ONLY 1
#define NANO_CUDA_SM75_EXPERIMENT 1
#include "../../native/nano/cuda_q8.cuh"

namespace {
std::mt19937 rng(0x75a413);
std::vector<float> random_values(size_t n) {
    std::vector<float> v(n);
    for (auto& a : v)
        a = (int(rng() % 65535) - 32768) / 16384.f;
    return v;
}

void exact(const char* stage, const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) ||
        !std::all_of(a.begin(), a.end(), [](float f) { return std::isfinite(f); }))
        throw std::runtime_error(std::string(stage) + " differs or contains nonfinite values");
}

struct Weight {
    int k, n;
    Buffer<int8_t> q;
    Buffer<__half> d;
    Buffer<float> bias;
    Weight(int k, int n) : k(k), n(n), q(k * n), d(k * n / 32), bias(n) {
        std::vector<int8_t> codes(q.n);
        for (auto& v : codes)
            v = int(rng() % 256) - 128;
        q.upload(codes);
        std::vector<__half> scales(d.n);
        for (auto& v : scales)
            v = __float2half((1 + int(rng() % 256)) / 65536.f);
        d.upload(scales);
        bias.upload(random_values(n));
    }
    Q8Projection view(float* y, bool with_bias = true) {
        return {{q.p, d.p, n, k}, with_bias ? bias.p : nullptr, y};
    }
};

struct Weights {
    Weight gate{768, 2304}, up{768, 2304}, down{2304, 768};
    Weight q{768, 768}, k{768, 768}, v{768, 768}, out{768, 768}, glu{768, 1536};
};

struct Activations {
    int pitch, k;
    Buffer<int> codes;
    Buffer<float> scales;
    Activations(int m, int k) : pitch((m + 31) & ~31), k(k), codes(pitch * k / 4), scales(pitch * k / 32) {
        CK(cudaMemset(codes.p, 0, codes.n * sizeof(int)));
        CK(cudaMemset(scales.p, 0, scales.n * sizeof(float)));
    }
    Q8Rows view() { return {codes.p, scales.p, k, pitch}; }
    void check_layout(Activations& four, int m) {
        const auto a = codes.read(), b = four.codes.read();
        const auto x = scales.read(), y = four.scales.read();
        for (int r = 0; r < m; r++) {
            for (int w = 0; w < k / 4; w++)
                if (a[r * (k / 4) + w] != b[(r / 4) * k + 4 * w + (r & 3)])
                    throw std::runtime_error("packed code mismatch");
            for (int g = 0; g < k / 32; g++) {
                int i = g * pitch + r;
                if (!std::isfinite(x[i]) || std::memcmp(&x[i], &y[i], sizeof(float)))
                    throw std::runtime_error("activation scale mismatch");
            }
        }
        codes.verify();
        scales.verify();
        four.codes.verify();
        four.scales.verify();
    }
};

struct Layer {
    int m;
    bool r4;
    Activations input, hidden;
    Buffer<float> q, k, v, glu, ffn, out;
    Layer(int m, bool r4)
        : m(m), r4(r4), input(m, 768), hidden(m, 2304), q(m * 768), k(m * 768), v(m * 768), glu(m * 768),
          ffn(m * 768), out(m * 768) {}
    void reset(const std::vector<float>& x) {
        out.upload(x);
        ffn.upload(x);
    }
    void pack(const float* x, const float* gain) {
        if (r4) {
            auto src = reinterpret_cast<const float4*>(x);
            if (gain)
                q8_r4_pack768<true><<<(m + 3) / 4, 192>>>(src, reinterpret_cast<const float4*>(gain),
                                                          Q8Rows4(input.view()), m);
            else
                q8_r4_pack768<false><<<(m + 3) / 4, 192>>>(src, nullptr, Q8Rows4(input.view()), m);
        } else if (gain) {
            q8_rms768<<<m, 192>>>(reinterpret_cast<const float4*>(x), reinterpret_cast<const float4*>(gain),
                                  input.view());
        } else
            q8_quantize<<<(m * 192 + 255) / 256, 256>>>(x, 768, input.view(), m);
        CK(cudaGetLastError());
    }
    template <Q8Op Op>
    void project(Activations& a, Q8Projection p, Q8Projection b = {}, Q8Projection c = {},
                 float scale = 1.f) {
        if (r4)
            launch_q8_r4<Op>(Q8Rows4(a.view()), m, p, b, c, Q8Rows4(hidden.view()), scale);
        else {
            int nx = Op == Q8Op::SwiGLU ? p.w.n / 32 : p.w.n / 64;
            q8_tile<Op><<<dim3(nx, (m + 63) / 64, Op == Q8Op::QKV ? 3 : 1), 256>>>(a.view(), m, p, b, c,
                                                                                   hidden.view(), scale);
        }
        CK(cudaGetLastError());
    }
    void run(Weights& w, const float* x, const float* gain) {
        for (int i = 0; i < 2; ++i) {
            pack(x, gain);
            project<Q8Op::SwiGLU>(input, w.gate.view(nullptr), w.up.view(nullptr));
            project<Q8Op::Residual>(hidden, w.down.view(ffn.p), {}, {}, 0.5f);
        }
        pack(x, gain);
        project<Q8Op::QKV>(input, w.q.view(q.p, false), w.k.view(k.p, false), w.v.view(v.p, false));
        pack(x, gain);
        project<Q8Op::GLU>(input, w.glu.view(glu.p));
        pack(x, nullptr);
        project<Q8Op::Residual>(input, w.out.view(out.p));
    }
    void check_outputs(Layer& b) {
        input.check_layout(b.input, m);
        hidden.check_layout(b.hidden, m);
        auto check = [](const char* tag, Buffer<float>& ref, Buffer<float>& test) {
            exact(tag, ref.read(), test.read());
            ref.verify();
            test.verify();
        };
        check("Q", q, b.q);
        check("K", k, b.k);
        check("V", v, b.v);
        check("GLU", glu, b.glu);
        check("FFN", ffn, b.ffn);
        check("attention projection", out, b.out);
    }
};

// Independent ordered FP32 reduction and decoder channel permutation.
void test_norm() {
    Buffer<float> x(1024), gain(1024), y(1024);
    for (int test = 0; test < 128; test++) {
        auto a = random_values(1024), w = random_values(1024);
        if (!test) std::fill(a.begin(), a.end(), 0.f);
        x.upload(a);
        gain.upload(w);
        y.poison();
        q8_sm75_norm<<<1, 128>>>(x.p, y.p, gain.p);
        CK(cudaGetLastError());
        float ss[128] = {};
        for (int i = 0; i < 1024; i++)
            ss[i % 128] += a[i] * a[i];
        for (int base = 0; base < 128; base += 32)
            for (int delta = 16; delta; delta /= 2)
                for (int i = 0; i < delta; i++)
                    ss[base + i] += ss[base + i + delta];
        const float sum = ((ss[0] + ss[32]) + ss[64]) + ss[96];
        float scale = 1.f / std::sqrt(sum / 1024.f + 2.44140625e-10f);
        std::vector<float> ref(1024);
        for (int i = 0; i < 1024; i++) {
            int dst = (i / 256) * 256 + (i % 8 / 4) * 128 + (i % 256 / 8) * 4 + i % 4;
            ref[dst] = (a[i] * scale) * w[i];
        }
        exact("decoder norm", ref, y.read());
        y.verify();
    }
    std::puts("decoder_norm exact=128");
}

void test(Weights& weights, int m, int blocks, int iters) {
    if (m < 1 || m > 512) throw std::invalid_argument("frames must be 1..512");
    Buffer<float> x(m * 768), gain(768);
    auto data = random_values(x.n);
    std::fill_n(data.begin(), std::min<size_t>(768, data.size()), 0.f);
    x.upload(data);
    gain.upload(random_values(768));
    Layer stock(m, false), r4(m, true);
    for (auto* a : {&stock, &r4}) {
        a->reset(data);
        a->pack(x.p, gain.p);
    }
    stock.input.check_layout(r4.input, m);
    for (auto* a : {&stock, &r4})
        a->run(weights, x.p, gain.p);
    stock.check_outputs(r4);
    std::printf("projection_mix frames=%d exact=1\n", m);
    if (!blocks) return;
    using Clock = std::chrono::steady_clock;
    static bool warm = false;
    if (!warm) {
        auto t = Clock::now();
        do {
            stock.run(weights, x.p, gain.p);
            CK(cudaDeviceSynchronize());
        } while (std::chrono::duration<double>(Clock::now() - t).count() < .55);
        warm = true;
    }
    cudaEvent_t start, end;
    CK(cudaEventCreate(&start));
    CK(cudaEventCreate(&end));
    for (int rep = 0; rep < blocks; rep++)
        for (int arm = 0; arm < 2; arm++) {
            Layer& a = (rep + arm) % 2 ? r4 : stock;
            a.reset(data);
            for (int i = 0; i < 3; i++)
                a.run(weights, x.p, gain.p);
            CK(cudaDeviceSynchronize());
            auto t = Clock::now();
            CK(cudaEventRecord(start));
            for (int i = 0; i < iters; i++)
                a.run(weights, x.p, gain.p);
            CK(cudaEventRecord(end));
            CK(cudaEventSynchronize(end));
            double host = std::chrono::duration<double, std::micro>(Clock::now() - t).count() / iters;
            float ms;
            CK(cudaEventElapsedTime(&ms, start, end));
            std::printf("time T=%d arm=%s rep=%d gpu_us=%.5f host_us=%.5f\n", m, a.r4 ? "r4" : "stock", rep,
                        ms * 1000. / iters, host);
        }
    stock.check_outputs(r4);
    CK(cudaEventDestroy(start));
    CK(cudaEventDestroy(end));
}
} // namespace

int main(int argc, char** argv) {
    try {
        const int reps = argc > 1 ? std::stoi(argv[1]) : 0, iters = argc > 2 ? std::stoi(argv[2]) : 20;
        if (reps < 0 || iters < 1) throw std::invalid_argument("invalid repetitions");
        report_kernel("R4-rms", q8_r4_pack768<true>, 192);
        report_kernel("R4-quant", q8_r4_pack768<false>, 192);
        report_kernel("R4-SwiGLU", q8_r4_tile<Q8Op::SwiGLU>, 128);
        report_kernel("R4-GLU", q8_r4_tile<Q8Op::GLU>, 128);
        report_kernel("R4-QKV", q8_r4_tile<Q8Op::QKV>, 128);
        report_kernel("R4-residual", q8_r4_tile<Q8Op::Residual>, 128);
        report_kernel("R4-32-SwiGLU", q8_r4_tile<Q8Op::SwiGLU, 32>, 128);
        report_kernel("R4-32-residual", q8_r4_tile<Q8Op::Residual, 32>, 128);
        report_kernel("norm", q8_sm75_norm, 128);
        test_norm();
        Weights w;
        if (argc > 3)
            for (int i = 3; i < argc; i++)
                test(w, std::stoi(argv[i]), reps, iters);
        else
            for (int m : {1,  2,   3,   4,   7,   15,  16,  17,  31,  32,  33,  63,  64,  65,  95, 96,
                          97, 125, 126, 129, 255, 257, 313, 315, 321, 383, 384, 385, 438, 511, 512})
                test(w, m, reps, iters);
        std::puts("PASS exact SM75 packed projections and normalization");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
