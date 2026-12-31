// Device-local upper controls, no model. Rates count payload bytes and
// issued DP4A instructions (four signed-byte MACs per instruction).
#include "sm75_test.cuh"
#include <cstdint>
#include <numeric>
#include <chrono>

__global__ void read_only(const uint4* p, uint4* out, int n) {
    int t = threadIdx.x + blockIdx.x * blockDim.x;
    uint4 a = {};
#pragma unroll 8
    for (int i = t; i < n; i += gridDim.x * blockDim.x) {
        uint4 w = __ldcs(p + i);
        a.x ^= w.x;
        a.y += w.y;
        a.z ^= w.z;
        a.w += w.w;
    }
    out[t] = a;
}
__global__ void dots(int* o, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int a = t | 0x1030100, b = 0x2010101;
    int z[8] = {};
    for (int r = 0; r < n; r++) {
#pragma unroll
        for (int k = 0; k < 32; k++) {
#pragma unroll
            for (int j = 0; j < 8; j++)
                asm volatile("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(z[j]) : "r"(a), "r"(b));
        }
    }
    int v = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        v += z[j];
    o[t] = v;
}
int main() {
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU %s SMs=%d bus_bits=%d\n", prop.name, prop.multiProcessorCount, prop.memoryBusWidth);
    constexpr int words = 8 * 1024 * 1024, blocks = 512, nt = 256, inner = 48;
    Buffer<uint4> x(words), out(blocks * nt);
    Buffer<int> o(blocks * nt);
    CK(cudaMemset(x.p, 5, words * 16));
    auto run = [&](int arm) {
        if (!arm)
            read_only<<<blocks, nt>>>(x.p, out.p, words);
        else
            dots<<<blocks, nt>>>(o.p, inner);
        CK(cudaGetLastError());
    };
    using Clock = std::chrono::steady_clock;
    auto t = Clock::now();
    do {
        run(0);
        run(1);
        CK(cudaDeviceSynchronize());
    } while (std::chrono::duration<double>(Clock::now() - t).count() < .8);
    cudaEvent_t start, stop;
    CK(cudaEventCreate(&start));
    CK(cudaEventCreate(&stop));
    std::vector<double> a[2];
    for (int i = 0; i < 10; i++)
        for (int j = 0; j < 2; j++) {
            int arm = (i + j) % 2;
            CK(cudaEventRecord(start));
            for (int r = 0; r < 24; r++)
                run(arm);
            CK(cudaEventRecord(stop));
            CK(cudaEventSynchronize(stop));
            float ms;
            CK(cudaEventElapsedTime(&ms, start, stop));
            double units = arm ? double(blocks) * nt * inner * 256 : double(words) * 16;
            double rate = units * 24 / (ms * 1.e6);
            printf("block=%d %s=%.3f\n", i, arm ? "Gdp4a_per_s" : "read_GB_per_s", rate);
            a[arm].push_back(rate);
        }
    for (auto& v : a)
        std::sort(v.begin(), v.end());
    printf("median GB/s=%.3f Gdp4a/s=%.3f\n", (a[0][4] + a[0][5]) / 2, (a[1][4] + a[1][5]) / 2);
    CK(cudaEventDestroy(start));
    CK(cudaEventDestroy(stop));
}
