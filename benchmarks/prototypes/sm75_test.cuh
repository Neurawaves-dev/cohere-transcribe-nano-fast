#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#define CK(x)                                                                                                \
    do {                                                                                                     \
        auto st = (x);                                                                                       \
        if (st != cudaSuccess) throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(st));    \
    } while (0)
template <class T> struct Buffer {
    static constexpr size_t guard = 256;
    T* p = nullptr;
    size_t n = 0;
    void poison() { CK(cudaMemset(p - guard, 0xff, (n + 2 * guard) * sizeof(T))); }
    void verify() {
        std::vector<unsigned char> bytes(guard * sizeof(T));
        for (auto addr : {p - guard, p + n}) {
            CK(cudaMemcpy(bytes.data(), addr, bytes.size(), cudaMemcpyDeviceToHost));
            if (!std::all_of(bytes.begin(), bytes.end(), [](unsigned char v) { return v == 0xff; }))
                throw std::runtime_error("output guard overwritten");
        }
    }
    explicit Buffer(size_t count) : n(count) {
        CK(cudaMalloc(&p, (n + 2 * guard) * sizeof(T)));
        p += guard;
        poison();
    }
    ~Buffer() {
        if (p) cudaFree(p - guard);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void upload(const std::vector<T>& x) {
        if (x.size() != n) throw std::runtime_error("size mismatch");
        CK(cudaMemcpy(p, x.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> read() const {
        std::vector<T> x(n);
        CK(cudaMemcpy(x.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return x;
    }
};

template <class Func> void report_kernel(const char* name, Func f, int threads) {
    cudaFuncAttributes a;
    int blocks = 0;
    CK(cudaFuncGetAttributes(&a, f));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, f, threads, 0));
    std::printf("resource arm=%s regs=%d shared_bytes=%zu local_bytes=%zu active_blocks=%d warps=%d\n", name,
                a.numRegs, a.sharedSizeBytes, a.localSizeBytes, blocks, blocks * threads / 32);
}
