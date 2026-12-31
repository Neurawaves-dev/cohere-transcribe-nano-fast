#include "sm75_test.cuh"
#include <cuda_fp16.h>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <type_traits>
#define NANO_Q8_KERNELS_ONLY 1
#include "cuda_q8.cuh"
#include "sm75_refs.cuh"
std::mt19937 gen(75896);
template <typename T> void seed(Buffer<T>& b) {
    std::vector<T> x(b.n);
    for (auto& v : x)
        v = T(float(int(gen() % 65535) - 32768) / 16384.f);
    b.upload(x);
}
void exact(std::vector<float> a, std::vector<float> b) {
    if (a.size() != b.size()) throw std::runtime_error("bad comparison size");
    for (int i = 0; i < (int)a.size(); i++)
        if (memcmp(&a[i], &b[i], 4) || !std::isfinite(a[i])) {
            fprintf(stderr, "mismatch at %d %a %a\n", i, a[i], b[i]);
            throw std::runtime_error("output mismatch");
        }
}
template <class Op>
void measure(const std::string& label, std::vector<std::string> arms, int times, Op submit, int count = 4) {
    if (!times) return;
    const int n = arms.size();
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    std::vector<cudaGraphExec_t> exec(n);
    std::vector<std::vector<float>> samples(n);
    for (int i = 0; i < n; i++) {
        cudaGraph_t graph;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < count; l++)
            submit(i, l, stream);
        CK(cudaStreamEndCapture(stream, &graph));
        CK(cudaGraphInstantiate(&exec[i], graph, 0));
        CK(cudaGraphDestroy(graph));
        for (int j = 0; j < 8; j++)
            CK(cudaGraphLaunch(exec[i], stream));
    }
    CK(cudaStreamSynchronize(stream));
    for (int r = 0; r < 8; r++)
        for (int u = 0; u < n; u++) {
            const int i = r % 2 ? n - 1 - u : u;
            CK(cudaEventRecord(t0, stream));
            for (int j = 0; j < times; j++)
                CK(cudaGraphLaunch(exec[i], stream));
            CK(cudaEventRecord(t1, stream));
            CK(cudaEventSynchronize(t1));
            float ms;
            CK(cudaEventElapsedTime(&ms, t0, t1));
            samples[i].push_back(ms * 1000 / (times * count));
        }
    printf("%s", label.c_str());
    for (int i = 0; i < n; i++) {
        CK(cudaGraphExecDestroy(exec[i]));
        auto x = samples[i];
        std::sort(x.begin(), x.end());
        printf(" %s=%.4f", arms[i].c_str(), 0.5f * (x[3] + x[4]));
    }
    puts("");
    fflush(stdout);
    for (int i = 0; i < n; i++) {
        printf("raw %s %s", label.c_str(), arms[i].c_str());
        for (float f : samples[i])
            printf(" %.5f", f);
        puts("");
    }
    CK(cudaEventDestroy(t0));
    CK(cudaEventDestroy(t1));
    CK(cudaStreamDestroy(stream));
}
