// Matched native-layout QK -> softmax -> AV comparison for Cohere Nano.
// This is a standalone operator test; no model/transcript claims.
#include "attn96_kernels.cuh"
#include "sm75_test.cuh"
#include "../../native/nano/cuda_sm75_softmax.cuh"
#include <cstring>
#include <fstream>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace nano_attn96;
#define LT(x)                                                                                                \
    do {                                                                                                     \
        auto st = (x);                                                                                       \
        if (st != CUBLAS_STATUS_SUCCESS)                                                                     \
            throw std::runtime_error(std::string(#x) + ": cublas error " + std::to_string(int(st)));         \
    } while (0)
using Clock = std::chrono::steady_clock;
static double now() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }
// Match native/nano/cuda.cu:softmax_rows_batched_online, including its
// 128-thread partial max/sum merge and FP32 expf. T<=1024 only.
__global__ void stock_softmax(float* x, int rows) {
    __shared__ float sm[128];
    __shared__ float ss[128];
    const int head = blockIdx.x / rows;
    const int q = blockIdx.x % rows;
    float* row = x + std::size_t(head) * rows * rows + std::size_t(q) * rows;
    float v[8];
    float m = -1e30f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = threadIdx.x + 128 * k;
        v[k] = (i < rows) ? row[i] : -1e30f;
        m = fmaxf(m, v[k]);
    }
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = threadIdx.x + 128 * k;
        if (i < rows) s += expf(v[k] - m);
    }
    sm[threadIdx.x] = m;
    ss[threadIdx.x] = s;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float nm = fmaxf(sm[threadIdx.x], sm[threadIdx.x + stride]);
            ss[threadIdx.x] = ss[threadIdx.x] * expf(sm[threadIdx.x] - nm) +
                              ss[threadIdx.x + stride] * expf(sm[threadIdx.x + stride] - nm);
            sm[threadIdx.x] = nm;
        }
        __syncthreads();
    }
    const float inv = 1.0f / ss[0];
    const float gm = sm[0];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = threadIdx.x + 128 * k;
        if (i < rows) row[i] = expf(v[k] - gm) * inv;
    }
}
struct Arm {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool found = false;
    Arm(cublasLtHandle_t lt, int T, bool scores, size_t ws) {
        LT(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        const cublasOperation_t ta = scores ? CUBLAS_OP_T : CUBLAS_OP_N;
        LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
        LT(cublasLtMatrixLayoutCreate(&a, CUDA_R_32F, Dim, T, Width));
        if (scores) {
            LT(cublasLtMatrixLayoutCreate(&b, CUDA_R_32F, Dim, T, Width));
            LT(cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, T, T, T));
        } else {
            LT(cublasLtMatrixLayoutCreate(&b, CUDA_R_32F, T, T, T));
            LT(cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, Dim, T, Width));
        }
        int32_t batch = Heads;
        int64_t strides[] = {Dim, scores ? Dim : int64_t(T) * T, scores ? int64_t(T) * T : Dim};
        cublasLtMatrixLayout_t layouts[] = {a, b, c};
        for (int i = 0; i < 3; ++i) {
            LT(cublasLtMatrixLayoutSetAttribute(layouts[i], CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch,
                                                sizeof(batch)));
            LT(cublasLtMatrixLayoutSetAttribute(layouts[i], CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                &strides[i], sizeof(strides[i])));
        }
        cublasLtMatmulPreference_t pref;
        LT(cublasLtMatmulPreferenceCreate(&pref));
        LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws,
                                                sizeof(ws)));
        cublasLtMatmulHeuristicResult_t res[16];
        int returned = 0;
        auto status = cublasLtMatmulAlgoGetHeuristic(lt, op, a, b, c, c, pref, 16, res, &returned);
        LT(cublasLtMatmulPreferenceDestroy(pref));
        if (status != CUBLAS_STATUS_SUCCESS && status != CUBLAS_STATUS_NOT_SUPPORTED) LT(status);
        if (status != CUBLAS_STATUS_SUCCESS || !returned) return;
        found = true;
        algo = res[0].algo; // current packed NANO_LT_SELECT=0
        int id = -1;
        size_t actual = 0;
        LT(cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id), &actual));
        std::printf("lt T=%d stage=%s algo=%d workspace=%zu\n", T, scores ? "QK" : "AV", id,
                    res[0].workspaceSize);
    }
    ~Arm() {
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (op) cublasLtMatmulDescDestroy(op);
    }
    void run(cublasLtHandle_t lt, float alpha, const float* A, const float* B, float* C, void* ws, size_t n) {
        const float beta = 0.f;
        LT(cublasLtMatmul(lt, op, &alpha, A, a, B, b, &beta, C, c, C, c, &algo, ws, n, nullptr));
    }
};
static double median(std::vector<double> a) {
    std::sort(a.begin(), a.end());
    return (a[(a.size() - 1) / 2] + a[a.size() / 2]) / 2;
}
static void compare(const char* tag, const std::vector<float>& a, const std::vector<float>& b, int T) {
    double sq = 0, ref = 0, maxerr = 0, scale = 0;
    if (a.size() != b.size()) throw std::runtime_error("output size mismatch");
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
            throw std::runtime_error("nonfinite attention result");
        double d = double(a[i]) - b[i];
        sq += d * d;
        ref += double(b[i]) * b[i];
        maxerr = std::max(maxerr, std::abs(d));
        scale = std::max(scale, std::abs(double(b[i])));
    }
    double rms = std::sqrt(sq / std::max(ref, 1e-30));
    std::printf("quality T=%d arm=%s rel_rms=%.8g max_abs=%.8g ref_max=%.8g\n", T, tag, rms, maxerr, scale);
    if (rms > 8e-6 || maxerr > 1e-4 + 1e-4 * scale)
        throw std::runtime_error(std::string("operator parity failed: ") + tag);
}
static void verify_reference(const std::vector<float>& Q, const std::vector<float>& K,
                             const std::vector<float>& V, const std::vector<float>& O, int T) {
    // Independent FP64 oracle for representative head/query pairs on every
    // shape, including tiny/tail cases. Prevent wrong Lt layout comparison.
    double maxerr = 0.;
    for (int h = 0; h < Heads; ++h)
        for (int q = 0; q < T; ++q) {
            if (T > 33 && q != 0 && q != T / 2 && q != T - 1) continue;
            std::vector<double> s(T);
            double m = -std::numeric_limits<double>::infinity();
            for (int k = 0; k < T; ++k) {
                double dot = 0;
                for (int d = 0; d < Dim; ++d)
                    dot += double(Q[size_t(q) * Width + h * Dim + d]) * K[size_t(k) * Width + h * Dim + d];
                s[k] = dot / std::sqrt(double(Dim));
                m = std::max(m, s[k]);
            }
            double z = 0;
            for (double& x : s) {
                x = std::exp(x - m);
                z += x;
            }
            for (int d = 0; d < Dim; ++d) {
                double o = 0;
                for (int k = 0; k < T; ++k)
                    o += s[k] * V[size_t(k) * Width + h * Dim + d];
                o /= z;
                maxerr = std::max(maxerr, std::abs(o - O[size_t(q) * Width + h * Dim + d]));
            }
        }
    std::printf("fp64_oracle T=%d max_abs=%.8g\n", T, maxerr);
    if (maxerr > 2e-4) throw std::runtime_error("Lt reference disagrees with FP64 oracle");
}
static void resource() {
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    std::printf("gpu=%s sm=%d regs_per_sm=%d shared_per_sm=%zu max_threads_per_sm=%d\n", p.name,
                p.multiProcessorCount, p.regsPerMultiprocessor, p.sharedMemPerMultiprocessor,
                p.maxThreadsPerMultiProcessor);
    report_kernel("plain", av96<false>, Threads);
    report_kernel("online", av96<true>, Threads);
    report_kernel("warp128", sm75_softmax<1>, 128);
    report_kernel("warp256", sm75_softmax<2>, 128);
    report_kernel("warp384", sm75_softmax<3>, 128);
}
enum class Input { Random, Uniform, Constant, Large, Last };
static void test(cublasLtHandle_t lt, cublasHandle_t blas, int T, int reps, int iterations,
                 Input input = Input::Random, const char* capture = nullptr) {
    if (T < 1 || T > 1024) throw std::invalid_argument("frames must be 1..1024");
    std::printf("case T=%d input=%s\n", T,
                capture
                    ? "fixture"
                    : std::vector<const char*>{"random", "uniform", "constant", "large", "last"}[int(input)]);
    const size_t count = size_t(T) * Width, ns = size_t(Heads) * T * T, ws = 8u << 20;
    Buffer<float> q(count), k(count), v(count), s(ns), o(count), of(count), raw(ns), prob(ns);
    Buffer<uint8_t> tmp(ws);
    std::vector<float> Q(count), K(count), V(count);
    std::mt19937 rng(0x96a87u + T);
    std::normal_distribution<float> dist(0.f, 1.f);
    for (size_t i = 0; i < count; ++i) {
        float gain = input == Input::Large ? 3.5f : 1.f;
        Q[i] = dist(rng) * gain;
        K[i] = dist(rng) * gain;
        V[i] = dist(rng);
        if (input == Input::Uniform) Q[i] = K[i] = 0;
        if (input == Input::Constant) V[i] = -0.875f;
        if (input == Input::Last) {
            Q[i] = 4.f;
            K[i] = i / Width == size_t(T - 1) ? 4.f : -4.f;
        }
    }
    if (capture) {
        std::ifstream file(capture, std::ios::binary);
        for (auto* a : {&Q, &K, &V})
            if (!file.read(reinterpret_cast<char*>(a->data()), count * sizeof(float)))
                throw std::runtime_error("short Q/K/V capture");
        if (file.peek() != EOF) throw std::runtime_error("trailing Q/K/V data");
    }
    q.upload(Q);
    k.upload(K);
    v.upload(V);
    Arm qk(lt, T, true, ws), av(lt, T, false, ws);
    const float scale = 1.f / std::sqrt(float(Dim));
    const bool batched = qk.found && av.found;
    std::printf("backend T=%d gemm=%s\n", T, batched ? "Lt" : "classic-per-head");
    const float zero = 0, one = 1;
    const auto scores = [&](float* dst) {
        if (batched)
            qk.run(lt, scale, k.p, q.p, dst, tmp.p, ws);
        else
            for (int h = 0; h < Heads; ++h)
                LT(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, T, T, Dim, &scale, k.p + h * Dim, Width,
                               q.p + h * Dim, Width, &zero, dst + h * T * T, T));
    };
    const auto soft = [&](float* data) { stock_softmax<<<Heads * T, 128>>>(data, T); };
    const auto weighted = [&](float* data, float* out) {
        if (batched)
            av.run(lt, 1.f, v.p, data, out, tmp.p, ws);
        else
            for (int h = 0; h < Heads; ++h)
                LT(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, Dim, T, T, &one, v.p + h * Dim, Width,
                               data + h * T * T, T, &zero, out + h * Dim, Width));
    };
    const auto chain = [&](int arm) {
        scores(s.p);
        if (arm == 3) {
            if (!sm75_warp_softmax(s.p, T)) throw std::runtime_error("unexpected warp fallback");
            weighted(s.p, of.p);
        } else if (arm == 2)
            launch_av96(s.p, v.p, of.p, T, true);
        else {
            soft(s.p);
            if (arm == 1)
                launch_av96(s.p, v.p, of.p, T, false);
            else
                weighted(s.p, o.p);
        }
        CK(cudaGetLastError());
    };
    chain(0);
    CK(cudaDeviceSynchronize());
    auto ref = o.read();
    verify_reference(Q, K, V, ref, T);
    o.verify();
    s.verify();
    auto probs = s.read();
    double maxsum = 0;
    for (int r = 0; r < Heads * T; ++r) {
        double sum = 0;
        for (int j = 0; j < T; ++j)
            sum += probs[r * T + j];
        if (!std::isfinite(sum) || std::abs(sum - 1.) > 3.e-6)
            throw std::runtime_error("invalid probability sum");
        maxsum = std::max(maxsum, std::abs(sum - 1.));
    }
    std::printf("probability T=%d max_sum_error=%.8g\n", T, maxsum);
    const bool warp = T <= 384;
    if (!warp && sm75_warp_softmax(s.p, T)) throw std::runtime_error("long row guard failed");
    std::printf("dispatch T=%d warp=%s\n", T, warp ? "enabled" : "stock-long-row");
    for (int arm = 1; arm <= (warp ? 3 : 2); ++arm) {
        of.poison();
        chain(arm);
        CK(cudaDeviceSynchronize());
        of.verify();
        s.verify();
        auto out = of.read();
        compare(arm == 1 ? "plain" : arm == 2 ? "online" : "warp", out, ref, T);
        if (arm == 3) {
            const auto actual = s.read();
            if (std::memcmp(probs.data(), actual.data(), ns * sizeof(float)) ||
                std::memcmp(ref.data(), out.data(), count * sizeof(float)))
                throw std::runtime_error("warp probabilities or AV not bit-identical");
        }
    }
    if (reps == 0) return;
    // For standalone stages, one immutable raw and one normalized score
    // tensor; timing full chain includes identical QK in every arm.
    scores(raw.p);
    scores(prob.p);
    soft(prob.p);
    CK(cudaDeviceSynchronize());
    if (!batched) throw std::runtime_error("classic GEMM fallback validated but not eligible for Lt timings");
    int m = (T + 15) / 16 * 16, padded = (T + 31) / 32 * 32;
    std::printf("work T=%d useful_chain_flop=%lld custom_av_issued_flop=%lld\n", T, 4LL * Heads * T * T * Dim,
                2LL * Heads * m * padded * Dim);
    cudaEvent_t start, end;
    CK(cudaEventCreate(&start));
    CK(cudaEventCreate(&end));
    const char* names[] = {"Lt-chain", "plain-chain", "online-chain", "warp-chain",
                           "QK-only",  "Lt-AV",       "plain-AV",     "online-from-scores"};
    auto invoke = [&](int arm) {
        if (arm < 4)
            chain(arm);
        else if (arm == 4)
            scores(s.p);
        else if (arm == 5)
            weighted(prob.p, o.p);
        else if (arm == 6)
            launch_av96(prob.p, v.p, of.p, T, false);
        else
            launch_av96(raw.p, v.p, of.p, T, true);
    };
    // Settle low-power clocks before the first block. Keep these calls
    // outside both the measured samples and stage input preparation.
    static bool warmed = false;
    if (!warmed) {
        const auto begin = now();
        do {
            for (int i = 0; i < 32; ++i)
                chain(0);
            CK(cudaDeviceSynchronize());
        } while (now() - begin < 0.55);
        warmed = true;
    }
    for (int group = 0; group < 2; ++group) {
        int first = group ? 4 : 0, countarm = group || warp ? 4 : 3;
        std::vector<double> measurements[8];
        for (int rep = 0; rep < reps; ++rep) {
            for (int z = 0; z < countarm; ++z) {
                int arm = first + ((rep / 2 + (rep % 2 ? countarm - 1 - z : z)) % countarm);
                for (int w = 0; w < 3; ++w)
                    invoke(arm);
                CK(cudaDeviceSynchronize());
                CK(cudaEventRecord(start));
                double wall = now();
                for (int i = 0; i < iterations; ++i)
                    invoke(arm);
                CK(cudaGetLastError());
                CK(cudaEventRecord(end));
                CK(cudaEventSynchronize(end));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, start, end));
                double host = (now() - wall) * 1000 / iterations, us = ms * 1000. / iterations;
                measurements[arm].push_back(us);
                std::printf("time T=%d arm=%s rep=%d gpu_us=%.6f host_us=%.6f\n", T, names[arm], rep, us,
                            host * 1000);
            }
        }
        for (int a = first; a < first + countarm; ++a)
            std::printf("median T=%d arm=%s gpu_us=%.6f useful_gflops=%.3f\n", T, names[a],
                        median(measurements[a]), (a < 4 ? 4. : 2.) * Heads * T * T * Dim /
                                                     (1000. * median(measurements[a])));
    }
    of.verify();
    o.verify();
    prob.verify();
    raw.verify();
    s.verify();
    CK(cudaEventDestroy(start));
    CK(cudaEventDestroy(end));
}
int main(int argc, char** argv) {
    try {
        int reps = 7, iter = 30;
        if (argc > 1) reps = std::stoi(argv[1]);
        if (argc > 2) iter = std::stoi(argv[2]);
        if (reps < 0 || iter < 1) throw std::runtime_error("invalid reps");
        resource();
        cublasLtHandle_t lt;
        LT(cublasLtCreate(&lt));
        cublasHandle_t blas;
        LT(cublasCreate(&blas));
        if (argc == 6 && std::string(argv[3]) == "--qkv")
            test(lt, blas, std::stoi(argv[4]), reps, iter, Input::Random, argv[5]);
        else if (argc > 3) {
            for (int i = 3; i < argc; ++i)
                test(lt, blas, std::stoi(argv[i]), reps, iter);
        } else {
            for (int t : {1,   31,  32,  33,  63,  64,  65,  95,  96,  97,  125, 126, 127,
                          128, 129, 255, 256, 257, 313, 321, 384, 385, 438, 512, 626})
                test(lt, blas, t, t < 100 ? 0 : reps, iter);
            for (int t : {1, 33, 97, 129, 256, 313, 384, 438})
                for (auto input : {Input::Uniform, Input::Constant, Input::Large, Input::Last})
                    test(lt, blas, t, 0, iter, input);
        }
        LT(cublasDestroy(blas));
        LT(cublasLtDestroy(lt));
        std::puts("PASS native-layout matched attention operator gates");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
