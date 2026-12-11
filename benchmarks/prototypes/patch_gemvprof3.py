p = 'native/nano/cuda.cu'
t = open(p).read()

def rep(old, new):
    global t
    assert old in t, 'missing: ' + old[:90]
    t = t.replace(old, new, 1)

# profiler state before gemv lambda
rep("""        auto gemv = [&](const Tensor& w, const float* in, float* out) {""",
"""        const bool gemv_prof_on = std::getenv("NANO_PROFILE_GEMV") != nullptr;
        using GemvKey = std::tuple<int, int, int>;
        std::map<GemvKey, std::vector<std::pair<cudaEvent_t, cudaEvent_t>>> gemv_pending;
        std::map<GemvKey, std::vector<double>> gemv_ms;
        long gemv_pending_n = 0;
        auto gemv_flush = [&]() {
            cudaDeviceSynchronize();
            for (auto& kv : gemv_pending) {
                for (auto& pr : kv.second) {
                    float e = 0.f; cudaEventElapsedTime(&e, pr.first, pr.second);
                    gemv_ms[kv.first].push_back(e);
                    cudaEventDestroy(pr.first); cudaEventDestroy(pr.second);
                }
            }
            gemv_pending.clear();
            gemv_pending_n = 0;
        };
        auto gemv_record = [&](cudaEvent_t ea, cudaEvent_t eb, const GemvKey& key) {
            gemv_pending[key].push_back({ea, eb});
            if (++gemv_pending_n >= 512) gemv_flush();
        };
        auto gemv = [&](const Tensor& w, const float* in, float* out) {""")

# gemv lambda: begin events after SessScope
rep("""        auto gemv = [&](const Tensor& w, const float* in, float* out) {
            SessScope _sp(sess_prof.get(), SP_GEMV);""",
"""        auto gemv = [&](const Tensor& w, const float* in, float* out) {
            SessScope _sp(sess_prof.get(), SP_GEMV);
            cudaEvent_t gea{}, geb{};
            if (gemv_prof_on) { cudaEventCreate(&gea); cudaEventCreate(&geb); cudaEventRecord(gea); }
            auto prof_end = [&](int folded) {
                if (gemv_prof_on) {
                    cudaEventRecord(geb);
                    gemv_record(gea, geb, {w.shape[0], w.shape[1], folded});
                }
            };""")

# i8 branch end before return
rep("""                    check(cudaGetLastError(), "launch decoder session i8 GEMV");
                    return;""",
"""                    check(cudaGetLastError(), "launch decoder session i8 GEMV");
                    prof_end(0);
                    return;""")

# fp16 path end (after final check in gemv lambda)
rep("""            check(cudaGetLastError(), "launch decoder session GEMV");
        };""",
"""            check(cudaGetLastError(), "launch decoder session GEMV");
            prof_end(0);
        };""")

# gemv_norm folded branch events
rep("""                if (const I8Weight* iw = cached_i8_weights(w, &norm_w)) {
                    SessScope _sp(sess_prof.get(), SP_GEMV);""",
"""                if (const I8Weight* iw = cached_i8_weights(w, &norm_w)) {
                    SessScope _sp(sess_prof.get(), SP_GEMV);
                    cudaEvent_t gea{}, geb{};
                    if (gemv_prof_on) { cudaEventCreate(&gea); cudaEventCreate(&geb); cudaEventRecord(gea); }""")

rep("""                    check(cudaGetLastError(), "launch decoder session norm-folded i8 GEMV");
                    return;""",
"""                    check(cudaGetLastError(), "launch decoder session norm-folded i8 GEMV");
                    if (gemv_prof_on) {
                        cudaEventRecord(geb);
                        gemv_record(gea, geb, {w.shape[0], w.shape[1], 1});
                    }
                    return;""")

# print after sess_prof->print
rep("""        sess_prof->print(static_cast<int>(generated_out.size()) + 1);""",
"""        sess_prof->print(static_cast<int>(generated_out.size()) + 1);
        if (gemv_prof_on) {
            gemv_flush();
            struct GRow { int rows, cols, folded; std::size_t n; double med, tot; };
            std::vector<GRow> grows;
            for (auto& kv : gemv_ms) {
                std::vector<double> ms = kv.second;
                std::sort(ms.begin(), ms.end());
                double tot = 0; for (double x : ms) tot += x;
                int r, c, f; std::tie(r, c, f) = kv.first;
                grows.push_back({r, c, f, ms.size(), ms.empty() ? 0 : ms[ms.size() / 2], tot});
            }
            std::sort(grows.begin(), grows.end(), [](const GRow& a, const GRow& b) { return a.tot > b.tot; });
            for (auto& r : grows) {
                const double gbs = r.tot > 0 ? static_cast<double>(r.rows) * r.cols * r.n / (r.tot * 1e-3) / 1e9 : 0;
                std::fprintf(stderr, "GEMVPROF rows=%d cols=%d folded=%d calls=%zu med=%.3fms tot=%.2fms eff=%.0fGB/s\\n",
                             r.rows, r.cols, r.folded, r.n, r.med, r.tot, gbs);
            }
        }""")

open(p, 'w').write(t)
print('gemvprof3 patched')
