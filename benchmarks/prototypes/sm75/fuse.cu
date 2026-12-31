#include "common.cuh"
#include "cuda_sm75_self.cuh"
template <int C> void check(int n, int reps) {
    constexpr int len = C * 128 * 512;
    Buffer<float> q(2048), gain(128), rot(512 * 64), o(8 * C * 128), mx(8 * C), den(8 * C), k(4 * len),
        v(4 * len);
    Buffer<int> pos(1);
    pos.upload({n - 1});
    seed(q);
    seed(gain);
    seed(rot);
    seed(k);
    seed(v);
    auto submit = [&](int arm, int layer, cudaStream_t s) {
        auto K = k.p + layer * len, V = v.p + layer * len;
        if (arm != 2)
            decoder_cache_write<<<4, 128, 0, s>>>(q.p + 1024, q.p + 1536, K, V, gain.p, rot.p, rot.p, 128,
                                                  2.44140625e-10f, pos.p);
        if (!arm)
            attn_fused2_kernel<2, true><<<8 * C, 256, 0, s>>>(q.p, K, V, o.p, mx.p, den.p, 8, 4, 128, 512, 0,
                                                              1.f / std::sqrt(128.f), C, gain.p, rot.p, rot.p,
                                                              2.44140625e-10f, pos.p);
        else if constexpr (C == 1) {
            if (arm == 1)
                q8_sm75_self_one<false>
                    <<<8, 512, 0, s>>>(q.p, K, V, gain.p, pos.p, o.p, mx.p, den.p, rot.p, rot.p, gain.p);
            else
                q8_sm75_self_one<true>
                    <<<8, 512, 0, s>>>(q.p, K, V, gain.p, pos.p, o.p, mx.p, den.p, rot.p, rot.p, gain.p);
        } else if (arm == 1)
            q8_sm75_self<C, false>
                <<<8 * C, 512, 0, s>>>(q.p, K, V, gain.p, pos.p, o.p, mx.p, den.p, rot.p, rot.p, gain.p);
        else
            q8_sm75_self<C, true>
                <<<8 * C, 512, 0, s>>>(q.p, K, V, gain.p, pos.p, o.p, mx.p, den.p, rot.p, rot.p, gain.p);
        CK(cudaGetLastError());
    };
    submit(0, 0, nullptr);
    auto a = o.read(), b = mx.read(), c = den.read(), refk = k.read(), refv = v.read();
    for (int arm = 1; arm < 3; arm++) {
        o.poison();
        mx.poison();
        den.poison();
        CK(cudaMemset(k.p + (n - 1) * 512, 255, 512 * 4));
        CK(cudaMemset(v.p + (n - 1) * 512, 255, 512 * 4));
        submit(arm, 0, nullptr);
        exact(a, o.read());
        if (C > 1) {
            exact(b, mx.read());
            exact(c, den.read());
        }
        exact(refk, k.read());
        exact(refv, v.read());
        o.verify();
        mx.verify();
        den.verify();
        k.verify();
        v.verify();
    }
    measure("cache+self n=" + std::to_string(n), {"stock", "prefetch", "fused"}, reps, submit);
}
int main(int argc, char** argv) {
    int it = argc > 1 ? atoi(argv[1]) : 50;
    for (int n : {1,   5,   16,  31,  33,  64,  96,  125, 126, 127, 128, 129,
                  181, 255, 256, 257, 313, 321, 384, 385, 438, 511, 512}) {
        if (n <= 128)
            check<1>(n, it);
        else if (n <= 256)
            check<2>(n, it);
        else if (n <= 384)
            check<3>(n, it);
        else
            check<4>(n, it);
    }
    puts("PASS 23 lengths, complete cache and attention outputs");
}
