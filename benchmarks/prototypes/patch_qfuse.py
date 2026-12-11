p = 'native/nano/cuda.cu'
t = open(p).read()

def rep(old, new):
    global t
    assert old in t, 'missing: ' + old[:90]
    t = t.replace(old, new, 1)

# ctor env + member
rep("""        use_attn_fp16kv = !(ak_env && ak_env[0] == '0' && ak_env[1] == '\\0');""",
"""        use_attn_fp16kv = !(ak_env && ak_env[0] == '0' && ak_env[1] == '\\0');
        const char* qf_env = std::getenv("NANO_DECODER_QFUSE");
        use_qfuse = !(qf_env && qf_env[0] == '0' && qf_env[1] == '\\0');""")
rep("    bool use_attn_fp16kv = true;",
"""    bool use_attn_fp16kv = true;
    bool use_qfuse = true;""")

PHASE0 = r"""
    float qv[4] = {0.f, 0.f, 0.f, 0.f};
    if constexpr (QMODE > 0) {
        float ssq = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane + 32 * j;
            if (d < dim) {
                qv[j] = qq[d];
                ssq = __fadd_rn(ssq, __fmul_rn(qv[j], qv[j]));
            }
        }
        for (int delta = 16; delta > 0; delta /= 2) ssq += __shfl_down_sync(0xffffffffu, ssq, delta);
        ssq = __shfl_sync(0xffffffffu, ssq, 0);
        const float nscale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(ssq, static_cast<float>(dim)), eps)));
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane + 32 * j;
            if (d < dim) qv[j] = __fmul_rn(__fmul_rn(qv[j], nscale), qn_w[d]);
        }
        if constexpr (QMODE == 2) {
            #pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int d0 = lane + 32 * jj;
                if (d0 < dim / 2) {
                    const float a = qv[jj];
                    const float b = qv[jj + 2];
                    const float c = cos_row[d0];
                    const float s = sin_row[d0];
                    qv[jj] = __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s));
                    qv[jj + 2] = __fadd_rn(__fmul_rn(b, c), __fmul_rn(a, s));
                }
            }
        }
    }
"""

def transform_kernel(start_marker, end_marker, name, dot_old=None, dot_new=None):
    global t
    s = t.index(start_marker)
    e = t.index(end_marker, s)
    span = t[s:e]
    # signature: add template + params
    sig_old = span[:span.index(") {") + 1]
    sig_new_s = sig_old.replace("__global__ void " + name + "(", "template<int QMODE>\n__global__ void " + name + "(")
    # append params before closing paren of signature
    close = sig_new_s.rindex(")")
    sig_new = sig_new_s[:close] + ",\n                                   const float* qn_w, const float* cos_row, const float* sin_row, float eps" + sig_new_s[close:]
    span = sig_new + span[len(sig_old):]
    # insert phase0 before first key loop
    anchor = "    for (int t = warp; t < nloc; t += 8) {"
    assert anchor in span, name + " loop anchor"
    span = span.replace(anchor, PHASE0 + anchor, 1)
    # replace dot loop
    if dot_old is None:
        dot_old = """        float s = 0.f;
        for (int d = lane; d < dim; d += 32) s = fmaf(qq[d], kk[d], s);"""
        dot_new = """        float s = 0.f;
        if constexpr (QMODE > 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = lane + 32 * j;
                if (d < dim) s = fmaf(qv[j], kk[d], s);
            }
        } else {
            for (int d = lane; d < dim; d += 32) s = fmaf(qq[d], kk[d], s);
        }"""
    old_dot, new_dot = dot_old, dot_new
    assert old_dot in span, name + " dot anchor"
    span = span.replace(old_dot, new_dot, 1)
    t = t[:s] + span + t[e:]

transform_kernel("__global__ void attn_fused2_kernel(", "__global__ void attn_fused2_fp16_kernel(", "attn_fused2_kernel")
transform_kernel("__global__ void attn_fused2_fp16_kernel(", "__global__ void attn_fused2_reduce(", "attn_fused2_fp16_kernel",
    dot_old="""        float s = 0.f;
        for (int d = lane; d < dim; d += 32) s = fmaf(qq[d], __half2float(kk[d]), s);""",
    dot_new="""        float s = 0.f;
        if constexpr (QMODE > 0) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = lane + 32 * j;
                if (d < dim) s = fmaf(qv[j], __half2float(kk[d]), s);
            }
        } else {
            for (int d = lane; d < dim; d += 32) s = fmaf(qq[d], __half2float(kk[d]), s);
        }""")

# existing call sites: FP32 kernel in attention() -> <0> with nullptrs
rep("""                    attn_fused2_kernel<<<heads * nchunks, 256>>>(qq, K, V, dpart.data<float>(),
                        dcmx.data<float>(), dcsum.data<float>(), heads, kvh, dim, kw, length, scale, nchunks);""",
"""                    attn_fused2_kernel<0><<<heads * nchunks, 256>>>(qq, K, V, dpart.data<float>(),
                        dcmx.data<float>(), dcsum.data<float>(), heads, kvh, dim, kw, length, scale, nchunks,
                        nullptr, nullptr, nullptr, eps);""")

# attention16: add qn_w param + template dispatch
rep("""        auto attention16 = [&](const float* qq, const __half* K16, const __half* V16, float* out,
                             int kvh, int kw, int length) {
            SessScope _sp(sess_prof.get(), SP_ATTN);
            const float scale = 1.0f / sqrtf(static_cast<float>(dim));
            const int nchunks = (length + 127) / 128;
            attn_fused2_fp16_kernel<<<heads * nchunks, 256>>>(qq, K16, V16, dpart.data<float>(),
                dcmx.data<float>(), dcsum.data<float>(), heads, kvh, dim, kw, length, scale, nchunks);""",
"""        auto attention16 = [&](const float* qq, const __half* K16, const __half* V16, float* out,
                             int kvh, int kw, int length, const float* qn_w) {
            SessScope _sp(sess_prof.get(), SP_ATTN);
            const float scale = 1.0f / sqrtf(static_cast<float>(dim));
            const int nchunks = (length + 127) / 128;
            if (qn_w) {
                attn_fused2_fp16_kernel<1><<<heads * nchunks, 256>>>(qq, K16, V16, dpart.data<float>(),
                    dcmx.data<float>(), dcsum.data<float>(), heads, kvh, dim, kw, length, scale, nchunks,
                    qn_w, nullptr, nullptr, eps);
            } else {
                attn_fused2_fp16_kernel<0><<<heads * nchunks, 256>>>(qq, K16, V16, dpart.data<float>(),
                    dcmx.data<float>(), dcsum.data<float>(), heads, kvh, dim, kw, length, scale, nchunks,
                    nullptr, nullptr, nullptr, eps);
            }""")

# attention_q lambda (self, norm+rope fused) before generated_out.clear()
rep("""        generated_out.clear();""",
"""        auto attention_q = [&](const float* qq, const float* K, const float* V, float* out,
                             int kvh, int kw, int past, int lmax,
                             const float* qn_w, const float* cos_row, const float* sin_row) {
            SessScope _sp(sess_prof.get(), SP_ATTN);
            const int length = past < 0 ? lmax : past + 1;
            const float scale = 1.0f / sqrtf(static_cast<float>(dim));
            const int nchunks = (length + 127) / 128;
            attn_fused2_kernel<2><<<heads * nchunks, 256>>>(qq, K, V, dpart.data<float>(),
                dcmx.data<float>(), dcsum.data<float>(), heads, kvh, dim, kw, length, scale, nchunks,
                qn_w, cos_row, sin_row, eps);
            check(cudaGetLastError(), "launch decoder fused Q attention chunks");
            attn_fused2_reduce<<<heads, 128>>>(dpart.data<float>(), dcmx.data<float>(),
                dcsum.data<float>(), out, heads, dim, nchunks);
            check(cudaGetLastError(), "launch decoder fused Q attention reduce");
        };
        generated_out.clear();""")

# self Q site: conditional skip of qknorm_rope_seq
rep("""                gemv_norm(*w.q, *w.sn, x, q);
                gemv_norm(*w.k, *w.sn, x, ktmp);
                gemv_norm(*w.v, *w.sn, x, vtmp);
                { SessScope _sp(sess_prof.get(), SP_NORM);
                qknorm_rope_seq_kernel<<<heads, 128>>>(q, cached_weights_f32(*w.qn), cos_dev, sin_dev,
                                                       heads, dim, width, eps, pos); }
                check(cudaGetLastError(), "launch decoder Q norm/RoPE");""",
"""                gemv_norm(*w.q, *w.sn, x, q);
                gemv_norm(*w.k, *w.sn, x, ktmp);
                gemv_norm(*w.v, *w.sn, x, vtmp);
                const bool qfuse_self = use_qfuse && use_attn_fused && dim <= 128;
                if (!qfuse_self) {
                    { SessScope _sp(sess_prof.get(), SP_NORM);
                    qknorm_rope_seq_kernel<<<heads, 128>>>(q, cached_weights_f32(*w.qn), cos_dev, sin_dev,
                                                           heads, dim, width, eps, pos); }
                    check(cudaGetLastError(), "launch decoder Q norm/RoPE");
                }""")

# self attention call site
rep("""                attention(q, selfK[layer].data<float>(), selfV[layer].data<float>(), attn_out,
                          kv_heads, kv_width, pos, self_kv[layer].k->rows);""",
"""                if (qfuse_self) {
                    attention_q(q, selfK[layer].data<float>(), selfV[layer].data<float>(), attn_out,
                                kv_heads, kv_width, pos, self_kv[layer].k->rows,
                                cached_weights_f32(*w.qn), cos_dev + static_cast<std::size_t>(pos) * (dim / 2),
                                sin_dev + static_cast<std::size_t>(pos) * (dim / 2));
                } else {
                    attention(q, selfK[layer].data<float>(), selfV[layer].data<float>(), attn_out,
                              kv_heads, kv_width, pos, self_kv[layer].k->rows);
                }""")

# cross Q site: conditional skip of qknorm_seq + pass qn into attention16
rep("""                gemv_norm(*w.cq, *w.cn, x, q);
                { SessScope _sp(sess_prof.get(), SP_NORM);
                qknorm_seq_kernel<<<heads, 128>>>(q, cached_weights_f32(*w.cqn),
                                                  heads, dim, width, eps); }
                check(cudaGetLastError(), "launch decoder cross Q norm");""",
"""                gemv_norm(*w.cq, *w.cn, x, q);
                const bool qfuse_cross = use_qfuse && use_attn_fp16kv && dim <= 128 &&
                    (cross_kv[layer].k->rows + 127) / 128 <= 16;
                if (!qfuse_cross) {
                    { SessScope _sp(sess_prof.get(), SP_NORM);
                    qknorm_seq_kernel<<<heads, 128>>>(q, cached_weights_f32(*w.cqn),
                                                      heads, dim, width, eps); }
                    check(cudaGetLastError(), "launch decoder cross Q norm");
                }""")

rep("""                    attention16(q, crossK16[layer].data<__half>(), crossV16[layer].data<__half>(), attn_out,
                                heads, cross_width, cross_kv[layer].k->rows);""",
"""                    attention16(q, crossK16[layer].data<__half>(), crossV16[layer].data<__half>(), attn_out,
                                heads, cross_width, cross_kv[layer].k->rows,
                                qfuse_cross ? cached_weights_f32(*w.cqn) : nullptr);""")

open(p, 'w').write(t)
print('qfuse integrated')
