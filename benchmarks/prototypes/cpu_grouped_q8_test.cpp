// Exactness, not a benchmark. All five Nano projections use production
// dimensions and the actual model.cpp cache / activation / AVX2 code.
#include "grouped_q8.hpp"
#include <cblas.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace nano;
using Outputs = std::array<Matrix, 5>;
using Weights = std::array<Tensor, 5>;
constexpr int width = 1024;
constexpr int rows[] = {1024, 512, 512, 3072, 3072};

void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

void make_weights(Weights& w) {
    uint32_t state = 0x38641f21u;
    for (int j = 0; j < 5; ++j) {
        w[j].shape = {rows[j], width};
        w[j].resident = true;
        w[j].data.resize(std::size_t(rows[j]) * width);
        for (std::size_t k = 0; k < w[j].data.size(); ++k) {
            state = 1664525u * state + 1013904223u;
            // Exact integer values plus both extrema in each group. Maxabs
            // is 127; shrink-search trial #1 has zero MSE and must win.
            const int v = k % 64 == 0 ? 127 : (k % 64 == 1 ? -127 : int((state >> 8) % 255) - 127);
            w[j].data[k] = float(v);
        }
        // One entire output row hits the maximum pair sum in the stress case.
        std::fill_n(w[j].data.begin(), width, 127.0f);
        // The final row exercises a different non-binary weight scale in
        // every group. Compare this row to linear(), not the integer oracle.
        auto* last = w[j].data.data() + std::size_t(rows[j] - 1) * width;
        for (int k = 0; k < width; ++k) last[k] *= 0.00137f * float(1 + j + k/64);
    }
}

float scalar(const float* row, const Matrix& x) {
    // Separate integer oracle for unit-scale fixtures; the full sum fits
    // exactly in FP32 (1024 * 127^2 = 16,516,096 < 2^24).
    int sum = 0;
    for (int k = 0; k < width; ++k) {
        const int q = int(std::round(x.data[k]));
        sum += int(row[k]) * std::clamp(q, -127, 127);
    }
    return float(sum);
}

bool qkv(const Matrix& x, const Weights& w, Outputs& y) {
    return cpu_grouped_q8(x, {{w[0], y[0]}, {w[1], y[1]}, {w[2], y[2]}});
}

void check_case(const Matrix& x, const Weights& w, Outputs& got, bool unit_scale, const char* name) {
    require(qkv(x, w, got), "QKV dispatch missing");
    require(cpu_grouped_q8(x, {{w[3], got[3]}, {w[4], got[4]}}), "gate/up dispatch missing");
    for (int j = 0; j < 5; ++j) {
        const auto old = linear(x, w[j]);
        require(got[j].rows == 1 && got[j].cols == rows[j] && got[j].data.size() == old.data.size(),
                "wrong output dimensions");
        require(std::memcmp(got[j].data.data(), old.data.data(), old.data.size() * sizeof(float)) == 0,
                "legacy bit equality failed");
        if (unit_scale) {
            for (int r = 0; r < rows[j] - 1; ++r) {
                const float ref = scalar(w[j].data.data() + std::size_t(r) * width, x);
                require(std::bit_cast<uint32_t>(ref) == std::bit_cast<uint32_t>(got[j].data[r]),
                        "scalar oracle mismatch");
            }
        }
    }
    std::cout << "PASS " << name << " outputs=8192 legacy_bits=exact scalar="
              << (unit_scale ? "8187_exact" : "n/a") << '\n';
}
} // namespace

int main() {
    try {
        openblas_set_num_threads(1);
        const char* enabled = std::getenv("NANO_CPU_GROUPED_Q8");
        const bool on = enabled && std::string_view(enabled) == "1";
        Matrix x(1, width);
        Weights w;
        Outputs y;
        for (auto& a : y) { a = Matrix(1, 1); a.data[0] = 99.0f; }
        make_weights(w);
        const auto untouched = [&] {
            for (const auto& a : y) require(a.rows == 1 && a.cols == 1 && a.data[0] == 99.0f, "fallback mutated output");
        };
        if (!on || !__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {
            require(!qkv(x, w, y), "unexpected CPU dispatch");
            untouched();
            std::cout << "PASS fallback only (runtime off or ISA absent)\n";
            return on ? 77 : 0;
        }

        require(!qkv(Matrix(2,width), w, y), "multi-token prompt accepted");
        require(!qkv(Matrix(1,width-1), w, y), "wrong width accepted");
        require(!cpu_grouped_q8(x, {{w[0], y[0]}, {w[1], y[1]}}), "wrong pair rows accepted");
        require(!cpu_grouped_q8(x, {{w[3], y[3]}, {w[4], y[3]}}), "output alias accepted");
        require(!cpu_grouped_q8(x, {{w[3], x}, {w[4], y[4]}}), "input alias accepted");
        w[2].resident = false;
        require(!qkv(x, w, y), "non-resident cache key accepted");
        w[2].resident = true;
        const float saved = w[2].data.back();
        w[2].data.pop_back();
        require(!qkv(x, w, y), "short tensor accepted");
        w[2].data.push_back(saved);
        untouched();

        check_case(x,w,y,true,"zero");
        std::fill(x.data.begin(), x.data.end(), 127.0f);
        check_case(x,w,y,true,"max_pair");
        std::fill(x.data.begin(), x.data.end(), -127.0f);
        check_case(x,w,y,true,"min_pair");
        const float half_lo = std::nextafter(0.5f,0.0f);
        const float pattern[] = {127,-127,0.5f,-0.5f,half_lo,-half_lo,2.5f,-2.5f,1.5f,-1.5f,0.0f,-0.0f};
        for (int k=0;k<width;++k) x.data[k] = pattern[k%12];
        check_case(x,w,y,true,"ties");
        for (int k=0;k<width;++k) x.data[k] = std::sin(0.193f*k) * (1.0f + float(k/64));
        check_case(x,w,y,false,"nonunit_scales");
        check_case(x,w,y,false,"resident_repeat");
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<"FAIL "<<e.what()<<'\n';
        return 1;
    }
}
