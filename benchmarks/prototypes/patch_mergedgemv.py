p = 'native/nano/cuda.cu'
t = open(p).read()

def rep(old, new):
    global t
    assert old in t, 'missing: ' + old[:90]
    t = t.replace(old, new, 1)

# ctor env + member
rep("""        use_qfuse = !(qf_env && qf_env[0] == '0' && qf_env[1] == '\\0');""",
"""        use_qfuse = !(qf_env && qf_env[0] == '0' && qf_env[1] == '\\0');
        const char* mg_env = std::getenv("NANO_DECODER_MERGED_GEMV");
        use_merged_gemv = !(mg_env && mg_env[0] == '0' && mg_env[1] == '\\0');""")
rep("    bool use_qfuse = true;",
"""    bool use_qfuse = true;
    bool use_merged_gemv = true;""")

# merged kernel before transpose_kernel comment
rep("// A warp owns one output row and reads each pair of FP16 weights coalesced.",
r"""// Merged norm-folded i8 GEMV over concatenated weight segments sharing one
// input: warp per output row across [A|B|C] row ranges (C optional, rC=0).
__global__ void matrix_vector_i8g64norm_merged(const int8_t* WA, const float* sA,
                                               const int8_t* WB, const float* sB,
                                               const int8_t* WC, const float* sC,
                                               const float* x, float* y,
                                               int K, int rA, int rB, int rC, float eps) {
    const int row = (blockIdx.x * (blockDim.x / 32)) + threadIdx.x / 32;
    const int rows = rA + rB + rC;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const int8_t* W;
    const float* srow;
    int lrow;
    if (row < rA) { W = WA; srow = sA; lrow = row; }
    else if (row < rA + rB) { W = WB; srow = sB; lrow = row - rA; }
    else { W = WC; srow = sC; lrow = row - rA - rB; }
    const uint2* wrow = reinterpret_cast<const uint2*>(W + std::size_t(lrow) * K);
    const float* srowp = srow + std::size_t(lrow) * (K / 64);
    const int vecs = K / 8;
    float acc = 0.f;
    float ssq = 0.f;
    for (int v = lane; v < vecs; v += 32) {
        uint2 raw = __ldcs(wrow + v);
        const uint32_t words[2] = {raw.x, raw.y};
        const float4* x4 = reinterpret_cast<const float4*>(x + v * 8);
        float4 xa = x4[0], xb = x4[1];
        const float xs[8] = {xa.x,xa.y,xa.z,xa.w,xb.x,xb.y,xb.z,xb.w};
        float pp[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float w = (float)(((int32_t)(words[i >> 2] << (24 - ((i & 3) * 8)))) >> 24);
            pp[i & 3] = fmaf(w, xs[i], pp[i & 3]);
            ssq = fmaf(xs[i], xs[i], ssq);
        }
        acc = fmaf((pp[0] + pp[1]) + (pp[2] + pp[3]), srowp[v >> 3], acc);
    }
    float sum = acc;
    float ssum = ssq;
    for (int delta = 16; delta > 0; delta /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, delta);
        ssum += __shfl_down_sync(0xffffffffu, ssum, delta);
    }
    if (lane == 0) {
        const float scale = rsqrtf(ssum / static_cast<float>(K) + eps);
        y[row] = sum * scale;
    }
}

// A warp owns one output row and reads each pair of FP16 weights coalesced.""")

# session buffers: contiguous qkv + gateup allocations
rep("""        dq.reserve(static_cast<std::size_t>(width) * sizeof(float));
        dkt.reserve(static_cast<std::size_t>(kv_width) * sizeof(float));
        dvt.reserve(static_cast<std::size_t>(kv_width) * sizeof(float));""",
"""        dq.reserve(static_cast<std::size_t>(width + 2 * kv_width) * sizeof(float));""")
rep("""        dgate.reserve(static_cast<std::size_t>(gate_cols) * sizeof(float));""",
"""        dgate.reserve(static_cast<std::size_t>(2 * gate_cols) * sizeof(float));""")
rep("""        float* ktmp = dkt.data<float>();
        float* vtmp = dvt.data<float>();""",
"""        float* ktmp = q + width;
        float* vtmp = ktmp + kv_width;""")
rep("""        float* up = dup.data<float>();""",
"""        float* up = gate + gate_cols;""")

# merged lambdas after gemv_norm lambda (before axpy lambda)
rep("""        auto axpy = [&](float* target, const float* upd, int n) {""",
"""        auto gemv_norm_qkv = [&](const Tensor& wq, const Tensor& wk, const Tensor& wv,
                                 const Tensor& norm_w, const float* in, float* out) -> bool {
            if (!use_merged_gemv || !use_normfold || !use_i8gemv) return false;
            if (wq.shape.size() != 2 || wk.shape.size() != 2 || wv.shape.size() != 2) return false;
            const int K = wq.shape[1];
            if (K < 1024 || K % 64 != 0 || wk.shape[1] != K || wv.shape[1] != K ||
                norm_w.data.size() != static_cast<std::size_t>(K)) return false;
            const I8Weight* iq = cached_i8_weights(wq, &norm_w);
            const I8Weight* ik = cached_i8_weights(wk, &norm_w);
            const I8Weight* iv = cached_i8_weights(wv, &norm_w);
            if (!iq || !ik || !iv) return false;
            SessScope _sp(sess_prof.get(), SP_GEMV);
            const int rA = wq.shape[0], rB = wk.shape[0], rC = wv.shape[0];
            matrix_vector_i8g64norm_merged<<<(rA + rB + rC + 3) / 4, 128>>>(
                iq->w.data<int8_t>(), iq->scales.data<float>(), ik->w.data<int8_t>(), ik->scales.data<float>(),
                iv->w.data<int8_t>(), iv->scales.data<float>(), in, out, K, rA, rB, rC, eps);
            check(cudaGetLastError(), "launch decoder merged QKV GEMV");
            return true;
        };
        auto gemv_norm_pair = [&](const Tensor& wa, const Tensor& wb,
                                  const Tensor& norm_w, const float* in, float* out) -> bool {
            if (!use_merged_gemv || !use_normfold || !use_i8gemv) return false;
            if (wa.shape.size() != 2 || wb.shape.size() != 2) return false;
            const int K = wa.shape[1];
            if (K < 1024 || K % 64 != 0 || wb.shape[1] != K ||
                norm_w.data.size() != static_cast<std::size_t>(K)) return false;
            const I8Weight* ia = cached_i8_weights(wa, &norm_w);
            const I8Weight* ib = cached_i8_weights(wb, &norm_w);
            if (!ia || !ib) return false;
            SessScope _sp(sess_prof.get(), SP_GEMV);
            const int rA = wa.shape[0], rB = wb.shape[0];
            matrix_vector_i8g64norm_merged<<<(rA + rB + 3) / 4, 128>>>(
                ia->w.data<int8_t>(), ia->scales.data<float>(), ib->w.data<int8_t>(), ib->scales.data<float>(),
                nullptr, nullptr, in, out, K, rA, rB, 0, eps);
            check(cudaGetLastError(), "launch decoder merged gate/up GEMV");
            return true;
        };
        auto axpy = [&](float* target, const float* upd, int n) {""")

# self QKV call site
rep("""                gemv_norm(*w.q, *w.sn, x, q);
                gemv_norm(*w.k, *w.sn, x, ktmp);
                gemv_norm(*w.v, *w.sn, x, vtmp);""",
"""                if (!gemv_norm_qkv(*w.q, *w.k, *w.v, *w.sn, x, q)) {
                    gemv_norm(*w.q, *w.sn, x, q);
                    gemv_norm(*w.k, *w.sn, x, ktmp);
                    gemv_norm(*w.v, *w.sn, x, vtmp);
                }""")

# gate/up call site
rep("""                gemv_norm(*w.gate, *w.fn, x, gate);
                gemv_norm(*w.up, *w.fn, x, up);""",
"""                if (!gemv_norm_pair(*w.gate, *w.up, *w.fn, x, gate)) {
                    gemv_norm(*w.gate, *w.fn, x, gate);
                    gemv_norm(*w.up, *w.fn, x, up);
                }""")

open(p, 'w').write(t)
print('merged GEMV integrated')
