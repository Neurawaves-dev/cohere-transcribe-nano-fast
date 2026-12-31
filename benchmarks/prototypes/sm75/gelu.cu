#include "common.cuh"
#include "cuda_sm75_gelu.cuh"
__global__ void sweep(unsigned start, unsigned count, const Sm75ErfRow* table, unsigned* bad) {
    unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= count) return;
    float x = __uint_as_float(start + i);
    const double a = ::erf(double(x)), b = sm75_erf_for_rounding(x, table);
    const auto near = [](double v) {
        unsigned t = static_cast<unsigned>(__double_as_longlong(v)) & 0x1fffffffU;
        return t >= 0x10000000U - 8 && t <= 0x10000000U + 8;
    };
    if (__float_as_uint(__double2float_rn(a)) != __float_as_uint(__double2float_rn(b)) || near(a) != near(b))
        atomicAdd(bad, 1u);
}
int main(int argc, char** argv) {
    Buffer<Sm75ErfRow> t(129);
    std::vector<Sm75ErfRow> host(129);
    sm75_make_erf_table(host.data());
    t.upload(host);
    Buffer<unsigned> bad(1);
    bad.upload({0});
    const unsigned end = 0x40800001u;
    for (unsigned i = 0; i < end; i += 1 << 23) {
        const unsigned n = std::min(1u << 23, end - i);
        sweep<<<(n + 255) / 256, 256>>>(i, n, t.p, bad.p);
        sweep<<<(n + 255) / 256, 256>>>(i | 0x80000000u, n, t.p, bad.p);
        CK(cudaGetLastError());
    }
    const auto count = bad.read()[0];
    printf("erf-inputs=%u rounding-or-guard-mismatches=%u\n", 2 * end, count);
    if (count) return 1;
    for (int frames : {33, 1008, 2504, 2568, 3500}) {
        const int n = frames * 256;
        Buffer<float> x(n), bias(256), values(n);
        Buffer<int> err(1);
        seed(x);
        seed(bias);
        auto submit = [&](int i, int, cudaStream_t s) {
            CK(cudaMemcpyAsync(values.p, x.p, n * 4, cudaMemcpyDeviceToDevice, s));
            if (i)
                sm75_boundary_gelu<<<frames, 256, 0, s>>>(values.p, bias.p, err.p, t.p);
            else
                boundary_gelu_checked<<<frames, 256, 0, s>>>(values.p, bias.p, err.p);
            CK(cudaGetLastError());
        };
        err.upload({0});
        submit(0, 0, nullptr);
        auto a = values.read();
        int e = err.read()[0];
        err.upload({0});
        submit(1, 0, nullptr);
        exact(a, values.read());
        if (e != err.read()[0]) throw std::runtime_error("guard mismatch");
        values.verify();
        measure("GELU+restore frames=" + std::to_string(frames), {"stock", "table"},
                argc > 1 ? atoi(argv[1]) : 20, submit, 1);
    }
}
