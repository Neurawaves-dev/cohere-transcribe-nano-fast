// CPU correctness regression (no checkpoint, no GPU, no benchmark).
// Set NANO_PANEL=1 to exercise the optional panel-GEMM dispatch.
#include "nano.hpp"
#include <cblas.h>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using namespace nano;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

Tensor weight(std::vector<int> shape, int seed, bool resident) {
    Tensor w;
    w.shape = std::move(shape);
    w.resident = resident;
    std::size_t elements = 1;
    for (int dim : w.shape) elements *= dim;
    w.data.resize(elements);
    for (std::size_t k = 0; k < elements; ++k)
        w.data[k] = float(int((k * 29 + std::size_t(seed)) % 23) - 11);
    return w;
}

Matrix input(int rows, int cols) {
    Matrix x(rows, cols);
    for (std::size_t k = 0; k < x.data.size(); ++k)
        x.data[k] = float(int((k * 13) % 17) - 8);
    return x;
}

Matrix blas(const Matrix& x, const Tensor& w, const Tensor& b) {
    Matrix y(x.rows, w.shape[0]);
    if (x.rows == 1)
        cblas_sgemv(CblasRowMajor, CblasNoTrans, y.cols, x.cols, 1.f,
                    w.data.data(), x.cols, x.data.data(), 1, 0.f, y.data.data(), 1);
    else
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, x.rows, y.cols, x.cols, 1.f,
                    x.data.data(), x.cols, w.data.data(), x.cols, 0.f, y.data.data(), y.cols);
    for (int t = 0; t < y.rows; ++t)
        for (int j = 0; j < y.cols; ++j) y.row(t)[j] += b.data[j];
    return y;
}

void check(const Matrix& x, const Tensor& w, const Tensor& b) {
    const Matrix expected = blas(x, w, b);
    const Matrix observed = linear(x, w, &b);
    require(observed.rows == expected.rows && observed.cols == expected.cols, "linear shape");
    // Integer, small-magnitude fixtures give exact finite FP32 BLAS sums.
    require(observed.data == expected.data, "linear must agree with BLAS");
}

void temporary_ctc() {
    constexpr int k = 768;
    // Keep the same object address and change both the class set and class
    // count as repeated requests do; the nonresident tensor cannot own
    // process-lifetime Q8/panel cache entries.
    int seed = 0;
    for (int frames : {1, 32}) {
        const Matrix x = input(frames, k);
        Tensor selected;
        for (int n : {8, 8, 16, 8}) {
            selected = weight({n, k}, ++seed, false);
            Tensor b = weight({n}, seed, false);
            check(x, selected, b);
        }
    }
}

void flattened_convolution() {
    for (int channels : {128, 256}) {
        const Tensor w = weight({256, channels, 5}, channels, true);
        const Tensor b = weight({256}, 5, false);
        // Both GEMV and panel-eligible GEMM have flattened channel*tap K.
        // Neither can use a packer whose row stride is only shape[1].
        for (int frames : {1, 16}) check(input(frames, channels * 5), w, b);
    }
}

void fused_gate_rejects_temporary_weights() {
    const Matrix x = input(16, 128);
    const Tensor g = weight({8, 128}, 1, false);
    const Tensor u = weight({8, 128}, 2, false);
    const Tensor b = weight({8}, 3, false);
    Matrix y(1, 1);
    y.data[0] = 42.f;
    require(!panel_gate_up_silu(x, g, u, b, b, y), "temporary gate weights cached");
    require(y.rows == 1 && y.cols == 1 && y.data[0] == 42.f, "fallback mutated output");
}

void malformed_linear_and_empty_batch() {
    const Tensor w = weight({8, 128}, 4, true);
    const Tensor b = weight({8}, 4, false);
    for (int frames : {1, 16}) {
        auto expect_invalid = [&](const Matrix& x, const Tensor& weights, const Tensor* bias) {
            bool rejected = false;
            try { (void)linear(x, weights, bias); }
            catch (const std::exception&) { rejected = true; }
            require(rejected, "invalid linear extent accepted");
        };
        Matrix bad = input(frames, 128);
        bad.data.pop_back();
        expect_invalid(bad, w, &b);
        bad = input(frames, 128);
        bad.data.push_back(0.f);
        expect_invalid(bad, w, &b);
        bad = input(frames, 128);
        bad.rows = -1;
        expect_invalid(bad, w, &b);
        bad = input(frames, 128);
        bad.cols = 0;
        expect_invalid(bad, w, &b);
        Tensor malformed = w;
        malformed.shape = {8, 64}; // backing count alone used to pass
        expect_invalid(input(frames, 128), malformed, &b);
        malformed.shape = {8, 32, 3};
        expect_invalid(input(frames, 128), malformed, &b);
    }
    const Matrix y = linear(Matrix(0,128), w, &b);
    require(y.rows == 0 && y.cols == 8 && y.data.empty(), "empty batch must not dispatch");
    // Keep legitimate flattened convolution shape covered after the guard.
    check(input(16, 128), weight({8, 32, 4}, 7, true), b);
}

void fused_gate_rejects_malformed_and_aliased_input() {
    const Tensor g = weight({8,128}, 8, true), u = weight({8,128}, 9, true);
    const Tensor b = weight({8}, 5, false);
    Matrix short_input = input(16,128);
    short_input.data.pop_back();
    Matrix y(1,1);
    y.data[0] = 42.f;
    require(!panel_gate_up_silu(short_input,g,u,b,b,y), "invalid panel input accepted");
    require(y.rows == 1 && y.cols == 1 && y.data[0] == 42.f, "invalid panel mutated output");
    Matrix alias = input(16,128);
    const auto before = alias.data;
    require(!panel_gate_up_silu(alias,g,u,b,b,alias), "aliased panel input accepted");
    require(alias.rows == 16 && alias.cols == 128 && alias.data == before, "alias rejection mutated input");
}

} // namespace

int main() {
    try {
        openblas_set_num_threads(1);
        temporary_ctc();
        flattened_convolution();
        fused_gate_rejects_temporary_weights();
        malformed_linear_and_empty_batch();
        fused_gate_rejects_malformed_and_aliased_input();
        std::cout << "PASS native CPU linear: transient CTC, flattened convolution, fused gate fallback, shape/storage and alias guards\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << '\n';
        return 1;
    }
}
