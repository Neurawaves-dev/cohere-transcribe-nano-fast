// Standalone correctness and optional bounded, single-thread kernel screen.
// No model files, GPU, OpenBLAS, or application dependencies.
#include "q8_quantize.hpp"
#include <array>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace nano::q8_detail;
using Clock = std::chrono::steady_clock;
using Group = std::array<float, 64>;
using Codes = std::array<int8_t, 64>;

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

void check_round(const float* x, int n, float inverse) {
    Codes a{}, b{};
    a.fill(-99); b.fill(-99);
    quantize_scalar(x, n, inverse, a.data());
    quantize_avx2(x, n, inverse, b.data());
    require(a == b, "quantized codes or tail overwrite");
}

void check_pack(const float* x, int n) {
    Codes a{}, b{};
    a.fill(-99); b.fill(-99);
    const float sa = pack_weight_group_scalar(x, n, a.data());
    const float sb = pack_weight_group_avx2(x, n, b.data());
    require(a == b, "winning code bytes");
    require(std::bit_cast<uint32_t>(sa) == std::bit_cast<uint32_t>(sb), "winning scale bits");
}

void correctness() {
    Group x{};
    check_pack(x.data(), 64);
    check_round(x.data(), 64, 1.f);
    // Exhaustively test all signed tie-adjacent values within the useful
    // quantizer range, including the representable predecessor of 0.5.
    for (int j = -256; j <= 255; ++j) {
        const float tie = float(j) + .5f;
        for (int k = 0; k < 64; k += 4) {
            x[k] = tie;
            x[k+1] = std::nextafter(tie, -INFINITY);
            x[k+2] = std::nextafter(tie, INFINITY);
            x[k+3] = 0.f;
        }
        for (int n : {1, 7, 8, 9, 31, 32, 33, 63, 64}) check_round(x.data(), n, 1.f);
    }
    std::mt19937 rng(0xcd65bfa1u);
    std::uniform_real_distribution<float> values(-127.f, 127.f);
    for (int g = 0; g < 4096; ++g) {
        const float magnitude = std::ldexp(1.f, (g % 75) - 40);
        for (float& v : x) v = values(rng) * magnitude;
        check_round(x.data(), 64, 1.f / magnitude);
        check_pack(x.data(), 1 + g % 64);
        check_pack(x.data(), 64);
    }
    std::cout << "PASS exact codes, scale bits, tails, signed tie predecessors\n";
}

struct Result {
    std::array<uint32_t, 2048> scales{};
    std::array<Codes, 2048> codes{};
};

void screen() {
    // Roughly 512 KiB of source weights; bounded cold-group arithmetic
    // screen, not a model benchmark or a memory-bandwidth claim.
    std::vector<Group> data(2048);
    std::mt19937 rng(0xb1a0becu);
    for (auto& x : data)
        for (float& v : x) v = std::ldexp(float(int(rng() % 511) - 255), -10);
    auto scalar = std::make_unique<Result>();
    auto simd = std::make_unique<Result>();
    // One unreported warmup per arm; balanced order over two brackets.
    int iteration = 0;
    for (int order : {0, 1, 0, 1, 1, 0, 1, 0, 0, 1}) {
        const auto start = Clock::now();
        auto& result = order ? *simd : *scalar;
        for (std::size_t i = 0; i < data.size(); ++i) {
            const float scale = order ?
                pack_weight_group_avx2(data[i].data(), 64, result.codes[i].data()) :
                pack_weight_group_scalar(data[i].data(), 64, result.codes[i].data());
            result.scales[i] = std::bit_cast<uint32_t>(scale);
        }
        const double ms = std::chrono::duration<double,std::milli>(Clock::now() - start).count();
        if (iteration++ >= 2)
            std::cout << (order ? "simd" : "scalar") << " " << ms << " ms\n";
    }
    require(scalar->scales == simd->scales && scalar->codes == simd->codes, "screen parity");
}
}

int main(int argc, char** argv) {
    try {
        if (!__builtin_cpu_supports("avx2")) {
            std::cout << "SKIP AVX2 unavailable\n";
            return 77;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--screen") screen();
        else correctness();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << '\n';
        return 1;
    }
}
