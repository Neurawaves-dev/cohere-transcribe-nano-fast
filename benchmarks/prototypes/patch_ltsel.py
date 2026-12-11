p = 'native/nano/cuda.cu'
t = open(p).read()

def rep(old, new):
    global t
    assert old in t, 'missing: ' + old[:90]
    t = t.replace(old, new, 1)

# ctor env parse
rep("""        use_attn_fused = !(af_env && af_env[0] == '0' && af_env[1] == '\\0');""",
"""        use_attn_fused = !(af_env && af_env[0] == '0' && af_env[1] == '\\0');
        {
            const char* sel_env = std::getenv("NANO_LT_SELECT");
            lt_select_mode = (sel_env && sel_env[0] == '0' && sel_env[1] == '\\0') ? 0
                             : (sel_env && sel_env[0] == '1' && sel_env[1] == '\\0') ? 1 : 2;
        }""")

# members
rep("    bool use_attn_fused = true;",
"""    bool use_attn_fused = true;
    int lt_select_mode = 2;
    bool lt_warmed = false;""")

# warmup helper before lt_gemm comment
rep("""    // cuBLASLt path (env NANO_CUDA_LT=1): heuristic algo cached per shape.""",
"""    void warm_lt_clocks() {
        if (lt_warmed || !lt || !lt_ws.data<void>()) return;
        lt_warmed = true;
        const auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 0.08) {
            for (int i = 0; i < 16; ++i) cudaMemsetAsync(lt_ws.data<void>(), 0x3f, lt_ws_size, 0);
            cudaDeviceSynchronize();
        }
    }

    // cuBLASLt path (env NANO_CUDA_LT=1): heuristic algo cached per shape.""")

# lt_gemm selection block
rep("""            // One-time timed selection per shape (warmup absorbs the cost).
            {
                const float alpha0 = 1.0f, beta0 = 0.0f;
                double best_ms = 1e30;
                algo = results[0].algo;
                for (int i = 0; timed_search && i < returned; ++i) {
                    auto runlt = [&]() {
                        return cublasLtMatmul(lt, op, &alpha0, W, Ad, X, Bd, &beta0, Y, Cd, Y, Cd,
                                              &results[i].algo, lt_ws.data<void>(), lt_ws_size, nullptr);
                    };
                    if (runlt() != CUBLAS_STATUS_SUCCESS) { cudaGetLastError(); continue; }
                    if (cudaDeviceSynchronize() != cudaSuccess) continue;
                    const auto t0 = std::chrono::steady_clock::now();
                    bool ok = true;
                    for (int rep = 0; rep < 3; ++rep) ok = ok && (runlt() == CUBLAS_STATUS_SUCCESS);
                    if (!ok || cudaDeviceSynchronize() != cudaSuccess) continue;
                    const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count() / 3.0;
                    if (ms < best_ms) { best_ms = ms; algo = results[i].algo; }
                }
            }""",
"""            // Algo selection per shape (warmup absorbs the cost). Mode 0:
            // heuristic[0] deterministic. Mode 1: legacy sequential timed.
            // Mode 2: warm clocks, then round-robin timed reps (median) —
            // removes cold-clock ordering bias in sequential selection.
            {
                const float alpha0 = 1.0f, beta0 = 0.0f;
                algo = results[0].algo;
                if (lt_select_mode == 2 && timed_search) {
                    warm_lt_clocks();
                    std::vector<std::vector<double>> tms(returned);
                    for (int rep = 0; rep < 7; ++rep) {
                        for (int i = 0; i < returned; ++i) {
                            auto runlt = [&]() {
                                return cublasLtMatmul(lt, op, &alpha0, W, Ad, X, Bd, &beta0, Y, Cd, Y, Cd,
                                                      &results[i].algo, lt_ws.data<void>(), lt_ws_size, nullptr);
                            };
                            if (runlt() != CUBLAS_STATUS_SUCCESS) { cudaGetLastError(); continue; }
                            if (cudaDeviceSynchronize() != cudaSuccess) continue;
                            const auto t0 = std::chrono::steady_clock::now();
                            const bool ok = (runlt() == CUBLAS_STATUS_SUCCESS);
                            cudaDeviceSynchronize();
                            if (!ok) continue;
                            tms[i].push_back(std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0).count());
                        }
                    }
                    double best_ms = 1e30;
                    for (int i = 0; i < returned; ++i) {
                        if (tms[i].empty()) continue;
                        std::vector<double> v = tms[i];
                        std::sort(v.begin(), v.end());
                        const double ms = v[v.size() / 2];
                        if (ms < best_ms) { best_ms = ms; algo = results[i].algo; }
                    }
                } else if (lt_select_mode == 1 && timed_search) {
                    double best_ms = 1e30;
                    for (int i = 0; i < returned; ++i) {
                        auto runlt = [&]() {
                            return cublasLtMatmul(lt, op, &alpha0, W, Ad, X, Bd, &beta0, Y, Cd, Y, Cd,
                                                  &results[i].algo, lt_ws.data<void>(), lt_ws_size, nullptr);
                        };
                        if (runlt() != CUBLAS_STATUS_SUCCESS) { cudaGetLastError(); continue; }
                        if (cudaDeviceSynchronize() != cudaSuccess) continue;
                        const auto t0 = std::chrono::steady_clock::now();
                        bool ok = true;
                        for (int rep = 0; rep < 3; ++rep) ok = ok && (runlt() == CUBLAS_STATUS_SUCCESS);
                        if (!ok || cudaDeviceSynchronize() != cudaSuccess) continue;
                        const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count() / 3.0;
                        if (ms < best_ms) { best_ms = ms; algo = results[i].algo; }
                    }
                }
            }""")

# lt_attn_arm selection block
rep("""        const float alpha0 = 1.0f, beta0 = 0.0f;
        double best_ms = 1e30;
        bool found = false;
        for (int i = 0; i < returned; ++i) {
            auto runlt = [&]() {
                return cublasLtMatmul(lt, arm.op, &alpha0, A, arm.Ad, B, arm.Bd, &beta0, C, arm.Cd, C, arm.Cd,
                                      &results[i].algo, lt_ws.data<void>(), lt_ws_size, nullptr);
            };
            if (runlt() != CUBLAS_STATUS_SUCCESS) { cudaGetLastError(); continue; }
            if (cudaDeviceSynchronize() != cudaSuccess) continue;
            const auto t0 = std::chrono::steady_clock::now();
            bool ok = true;
            for (int r = 0; r < 3; ++r) ok = ok && (runlt() == CUBLAS_STATUS_SUCCESS);
            if (!ok || cudaDeviceSynchronize() != cudaSuccess) continue;
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count() / 3.0;
            if (ms < best_ms) { best_ms = ms; arm.algo = results[i].algo; found = true; }
        }""",
"""        const float alpha0 = 1.0f, beta0 = 0.0f;
        bool found = false;
        arm.algo = results[0].algo;
        if (lt_select_mode == 2) {
            warm_lt_clocks();
            std::vector<std::vector<double>> tms(returned);
            for (int rep = 0; rep < 7; ++rep) {
                for (int i = 0; i < returned; ++i) {
                    auto runlt = [&]() {
                        return cublasLtMatmul(lt, arm.op, &alpha0, A, arm.Ad, B, arm.Bd, &beta0, C, arm.Cd, C, arm.Cd,
                                              &results[i].algo, lt_ws.data<void>(), lt_ws_size, nullptr);
                    };
                    if (runlt() != CUBLAS_STATUS_SUCCESS) { cudaGetLastError(); continue; }
                    if (cudaDeviceSynchronize() != cudaSuccess) continue;
                    const auto t0 = std::chrono::steady_clock::now();
                    const bool ok = (runlt() == CUBLAS_STATUS_SUCCESS);
                    cudaDeviceSynchronize();
                    if (!ok) continue;
                    tms[i].push_back(std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count());
                }
            }
            double best_ms = 1e30;
            for (int i = 0; i < returned; ++i) {
                if (tms[i].empty()) continue;
                std::vector<double> v = tms[i];
                std::sort(v.begin(), v.end());
                const double ms = v[v.size() / 2];
                if (ms < best_ms) { best_ms = ms; arm.algo = results[i].algo; found = true; }
            }
        } else if (lt_select_mode == 1) {
            double best_ms = 1e30;
            for (int i = 0; i < returned; ++i) {
                auto runlt = [&]() {
                    return cublasLtMatmul(lt, arm.op, &alpha0, A, arm.Ad, B, arm.Bd, &beta0, C, arm.Cd, C, arm.Cd,
                                          &results[i].algo, lt_ws.data<void>(), lt_ws_size, nullptr);
                };
                if (runlt() != CUBLAS_STATUS_SUCCESS) { cudaGetLastError(); continue; }
                if (cudaDeviceSynchronize() != cudaSuccess) continue;
                const auto t0 = std::chrono::steady_clock::now();
                bool ok = true;
                for (int r = 0; r < 3; ++r) ok = ok && (runlt() == CUBLAS_STATUS_SUCCESS);
                if (!ok || cudaDeviceSynchronize() != cudaSuccess) continue;
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count() / 3.0;
                if (ms < best_ms) { best_ms = ms; arm.algo = results[i].algo; found = true; }
            }
        } else {
            found = true;
        }""")

open(p, 'w').write(t)
print('lt select stabilization integrated')
