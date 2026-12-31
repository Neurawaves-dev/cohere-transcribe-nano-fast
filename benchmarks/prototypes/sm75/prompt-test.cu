#include "common.cuh"
#include "cuda_sm75_prompt.cuh"
template <int K, int M, Q8MV Op, bool Swizzled> void check(int n, int reps) {
    int total = Op == Q8MV::SwiGLU ? 2 * n : Op == Q8MV::QKV ? 2048 : n;
    int out = Op == Q8MV::SwiGLU ? n : total;
    Buffer<float> x(K * M), y(out * M), z(out * M);
    Buffer<int8_t> q(K * total);
    Buffer<__half> d(K * total / 32);
    seed(x);
    seed(d);
    seed(z);
    std::vector<int8_t> codes(total * K);
    for (auto& c : codes)
        c = (gen() & 255) - 128;
    q.upload(codes);
    Q8View a{q.p, d.p, n, K}, b{}, c{};
    if constexpr (Op == Q8MV::SwiGLU) b = {q.p + n * K, d.p + n * K / 32, n, K};
    if constexpr (Op == Q8MV::QKV) {
        b = {q.p + 1024 * K, d.p + 1024 * K / 32, 512, K};
        c = {q.p + 1536 * K, d.p + 1536 * K / 32, 512, K};
    }
    auto submit = [&](int i, int, cudaStream_t s) {
        if (!i) {
            for (int m = 0; m < M; m++)
                q8_matvec<Op, K, Swizzled><<<total / 4, 128, 0, s>>>(a, b, c, x.p + m * K, y.p + m * out);
        } else
            q8_sm75_proj<Op, K, Swizzled, M><<<total / 4, 128, 0, s>>>(a, b, c, x.p, y.p);
        CK(cudaGetLastError());
    };
    y.upload(z.read());
    submit(0, 0, nullptr);
    auto ref = y.read();
    y.upload(z.read());
    submit(1, 0, nullptr);
    exact(ref, y.read());
    y.verify();
    measure("project op=" + std::to_string(int(Op)) + " K=" + std::to_string(K) + " N=" + std::to_string(n) +
                " M=" + std::to_string(M),
            {"serial", "reuse"}, reps, submit, 1);
}
template <int M> void test(int r) {
    check<1024, M, Q8MV::SwiGLU, true>(3072, r);
    check<1024, M, Q8MV::QKV, true>(1024, r);
    check<1024, M, Q8MV::Residual, false>(1024, r);
    check<1024, M, Q8MV::Linear, true>(1024, r);
    check<3072, M, Q8MV::Residual, false>(1024, r);
}
int main(int argc, char** argv) {
    const int r = argc > 1 ? atoi(argv[1]) : 25;
    test<1>(r);
    test<5>(r);
    puts("PASS 5-position prompt projection mix and one-token control");
}
