p = 'native/nano/cuda.cu'
t = open(p).read()

def rep(old, new):
    global t
    assert old in t, 'missing: ' + old[:90]
    t = t.replace(old, new, 1)

def rep_last(old, new):
    global t
    idx = t.rfind(old)
    assert idx >= 0, 'missing(last): ' + old[:90]
    t = t[:idx] + new + t[idx+len(old):]

# ctor env
rep("""        const char* pin_env = std::getenv("NANO_PINNED_COPY");""",
"""        enc_prof_on = std::getenv("NANO_PROFILE_ENC") != nullptr;
        const char* pin_env = std::getenv("NANO_PINNED_COPY");""")

# destructor print (host data only), 10 categories
rep("""    ~Backend() {
        std::fprintf(stderr,""",
"""    ~Backend() {
        if (enc_prof_on) {
            const char* names[15] = {"copy_in","norm","gemm","elem","dwconv","rope","softmax","copy_out","attn_gemm","frontend","logmel","im2col","frontdw","transpose","frontelem"};
            for (int c = 0; c < 15; ++c) {
                auto& st = enc_prof[c];
                std::fprintf(stderr, "ENCPROF %-9s total=%.2f ms calls=%ld avg=%.1f us\\n",
                             names[c], st.total_ms, st.calls,
                             st.calls ? st.total_ms * 1000.0 / st.calls : 0.0);
            }
        }
        std::fprintf(stderr,""")

# profiler methods before lt_attn_arm
rep("    // Persistent-descriptor cuBLASLt arms for encoder attention scores/AV.",
r"""    void enc_begin(int c) {
        if (!enc_prof_on) return;
        cudaEvent_t a; cudaEventCreate(&a); cudaEventRecord(a);
        enc_open[c] = a;
    }
    void enc_end(int c) {
        if (!enc_prof_on) return;
        cudaEvent_t b; cudaEventCreate(&b); cudaEventRecord(b);
        enc_prof[c].pending.push_back({enc_open[c], b});
        if (++enc_prof_pending_total >= 256) {
            cudaDeviceSynchronize();
            for (int i = 0; i < 15; ++i) {
                for (auto& pr : enc_prof[i].pending) {
                    float e = 0.f; cudaEventElapsedTime(&e, pr.first, pr.second);
                    enc_prof[i].total_ms += e; enc_prof[i].calls++;
                    cudaEventDestroy(pr.first); cudaEventDestroy(pr.second);
                }
                enc_prof[i].pending.clear();
            }
            enc_prof_pending_total = 0;
        }
    }

    // Persistent-descriptor cuBLASLt arms for encoder attention scores/AV.""")

# members
rep("    std::map<std::tuple<int, int, int, int>, LtAttnArm> lt_attn_arms;",
"""    std::map<std::tuple<int, int, int, int>, LtAttnArm> lt_attn_arms;
    struct EncProfState {
        std::vector<std::pair<cudaEvent_t, cudaEvent_t>> pending;
        double total_ms = 0;
        long calls = 0;
    };
    EncProfState enc_prof[15];
    cudaEvent_t enc_open[15] = {};
    long enc_prof_pending_total = 0;
    bool enc_prof_on = false;""")

# ---- enc_load / enc_store / enc_final_norm ----
rep("""        copy_h2d(enc_x.data<float>(), input.data.data(), input.data.size() * sizeof(float));""",
"""        enc_begin(0);
        copy_h2d(enc_x.data<float>(), input.data.data(), input.data.size() * sizeof(float));
        enc_end(0);""")

rep("""        copy_d2h(output.data.data(), enc_x.data<float>(),
                 static_cast<std::size_t>(enc_rows) * enc_cols * sizeof(float));""",
"""        enc_begin(7);
        copy_d2h(output.data.data(), enc_x.data<float>(),
                 static_cast<std::size_t>(enc_rows) * enc_cols * sizeof(float));
        enc_end(7);""")

rep("""        rms_norm_rows<<<enc_rows, 128>>>(enc_x.data<float>(), ff_normed.data<float>(),
                                         cached_weights_f32(norm_w), enc_cols, 2.44140625e-10f);
        check(cudaGetLastError(), "launch CUDA final RMSNorm");""",
"""        enc_begin(1);
        rms_norm_rows<<<enc_rows, 128>>>(enc_x.data<float>(), ff_normed.data<float>(),
                                         cached_weights_f32(norm_w), enc_cols, 2.44140625e-10f);
        check(cudaGetLastError(), "launch CUDA final RMSNorm");
        enc_end(1);""")

rep("""        copy_d2h(output.data.data(), ff_normed.data<float>(), bytes);""",
"""        enc_begin(7);
        copy_d2h(output.data.data(), ff_normed.data<float>(), bytes);
        enc_end(7);""")

# ---- enc_ff ----
rep("""        rms_norm_rows<<<rows, 128>>>(enc_x.data<float>(), device_normed, norm_weights, width,
                                     2.44140625e-10f);
        check(cudaGetLastError(), "launch CUDA resident RMSNorm");""",
"""        enc_begin(1);
        rms_norm_rows<<<rows, 128>>>(enc_x.data<float>(), device_normed, norm_weights, width,
                                     2.44140625e-10f);
        check(cudaGetLastError(), "launch CUDA resident RMSNorm");
        enc_end(1);""")

rep_last("""        sgemm_tn(fused_cols, rows, width, fused.w.data<float>(), width, device_normed, width, device_gateup, fused_cols, "cuBLAS fused gate/up product", fused.wt.size() ? fused.wt.data<float>() : nullptr);""",
"""        enc_begin(2);
        sgemm_tn(fused_cols, rows, width, fused.w.data<float>(), width, device_normed, width, device_gateup, fused_cols, "cuBLAS fused gate/up product", fused.wt.size() ? fused.wt.data<float>() : nullptr);
        enc_end(2);""")

rep("""            bias_silu_gateup<<<blocks, 256>>>(device_gateup, fused.b.data<float>(), total, gate_cols);
            check(cudaGetLastError(), "launch CUDA fused bias/SiLU");""",
"""            enc_begin(3);
            bias_silu_gateup<<<blocks, 256>>>(device_gateup, fused.b.data<float>(), total, gate_cols);
            check(cudaGetLastError(), "launch CUDA fused bias/SiLU");
            enc_end(3);""")

# silu scope removed (fused kernel above covers it)

rep_last("""        gemm_tn_tensor(width, rows, gate_cols, down_w, device_gateup, fused_cols, device_output, width, "cuBLAS down product");""",
"""        enc_begin(2);
        gemm_tn_tensor(width, rows, gate_cols, down_w, device_gateup, fused_cols, device_output, width, "cuBLAS down product");
        enc_end(2);""")

rep("""            bias_add_rows<<<blocks, 256>>>(device_output, down_b_dev, total, width);
            check(cudaGetLastError(), "launch CUDA down bias");
            if (residual_scale == 1.0f) {
                axpy_kernel<<<blocks, 256>>>(enc_x.data<float>(), device_output, total);
            } else {
                axpy_scaled_kernel<<<blocks, 256>>>(enc_x.data<float>(), device_output, residual_scale, total);
            }
            check(cudaGetLastError(), "launch CUDA resident residual");""",
"""            enc_begin(3);
            bias_add_rows<<<blocks, 256>>>(device_output, down_b_dev, total, width);
            check(cudaGetLastError(), "launch CUDA down bias");
            if (residual_scale == 1.0f) {
                axpy_kernel<<<blocks, 256>>>(enc_x.data<float>(), device_output, total);
            } else {
                axpy_scaled_kernel<<<blocks, 256>>>(enc_x.data<float>(), device_output, residual_scale, total);
            }
            check(cudaGetLastError(), "launch CUDA resident residual");
            enc_end(3);""")

# ---- enc_attn ----
rep("""        rms_norm_rows<<<rows, 128>>>(enc_x.data<float>(), device_normed, norm_weights, width,
                                     2.44140625e-10f);
        check(cudaGetLastError(), "launch CUDA resident attention RMSNorm");""",
"""        enc_begin(1);
        rms_norm_rows<<<rows, 128>>>(enc_x.data<float>(), device_normed, norm_weights, width,
                                     2.44140625e-10f);
        check(cudaGetLastError(), "launch CUDA resident attention RMSNorm");
        enc_end(1);""")

rep_last("""        for (int i = 0; i < 3; ++i) {
            gemm_tn_tensor(width, rows, width, i == 0 ? qw : (i == 1 ? kw : vw), device_normed, width, qkv_out[i], width, "cuBLAS QKV product");
        }""",
"""        enc_begin(2);
        for (int i = 0; i < 3; ++i) {
            gemm_tn_tensor(width, rows, width, i == 0 ? qw : (i == 1 ? kw : vw), device_normed, width, qkv_out[i], width, "cuBLAS QKV product");
        }
        enc_end(2);""")

rep_last("""        upload_rotary(cos_m, true);
        upload_rotary(sin_m, false);""",
"""        enc_begin(0);
        upload_rotary(cos_m, true);
        upload_rotary(sin_m, false);
        enc_end(0);""")

rep_last("""        qknorm_rope_rows<<<rows * heads, 128>>>(device_q, qn_weights, att_cos.data<float>(),
                                                att_sin.data<float>(), heads, head_dim, width,
                                                2.44140625e-10f);
        check(cudaGetLastError(), "launch CUDA Q norm and RoPE");
        qknorm_rope_rows<<<rows * heads, 128>>>(device_k, kn_weights, att_cos.data<float>(),
                                                att_sin.data<float>(), heads, head_dim, width,
                                                2.44140625e-10f);
        check(cudaGetLastError(), "launch CUDA K norm and RoPE");""",
"""        enc_begin(5);
        qknorm_rope_rows<<<rows * heads, 128>>>(device_q, qn_weights, att_cos.data<float>(),
                                                att_sin.data<float>(), heads, head_dim, width,
                                                2.44140625e-10f);
        check(cudaGetLastError(), "launch CUDA Q norm and RoPE");
        qknorm_rope_rows<<<rows * heads, 128>>>(device_k, kn_weights, att_cos.data<float>(),
                                                att_sin.data<float>(), heads, head_dim, width,
                                                2.44140625e-10f);
        check(cudaGetLastError(), "launch CUDA K norm and RoPE");
        enc_end(5);""")

rep_last("""            if (sa && aa && lt_attn_call(sa, &scale, device_k, device_q, sb)) {
                softmax_rows_batched<<<heads * rows, 128>>>(sb, rows);
                check(cudaGetLastError(), "launch CUDA batched softmax");
                attn_done = lt_attn_call(aa, &alpha, device_v, sb, device_output);
            }""",
"""            if (sa && aa) {
                enc_begin(8);
                bool okc = lt_attn_call(sa, &scale, device_k, device_q, sb);
                enc_end(8);
                if (okc) {
                    enc_begin(6);
                    softmax_rows_batched<<<heads * rows, 128>>>(sb, rows);
                    check(cudaGetLastError(), "launch CUDA batched softmax");
                    enc_end(6);
                    enc_begin(8);
                    attn_done = lt_attn_call(aa, &alpha, device_v, sb, device_output);
                    enc_end(8);
                }
            }""")

rep_last("""        gemm_tn_tensor(width, rows, width, out_w, device_output, width, final_out, width, "cuBLAS attention out product");""",
"""        enc_begin(2);
        gemm_tn_tensor(width, rows, width, out_w, device_output, width, final_out, width, "cuBLAS attention out product");
        enc_end(2);""")

# ---- enc_conv ----
rep("""        rms_norm_rows<<<rows, 128>>>(enc_x.data<float>(), device_normed, norm_weights, width,
                                     2.44140625e-10f);
        check(cudaGetLastError(), "launch CUDA resident convolution RMSNorm");""",
"""        enc_begin(1);
        rms_norm_rows<<<rows, 128>>>(enc_x.data<float>(), device_normed, norm_weights, width,
                                     2.44140625e-10f);
        check(cudaGetLastError(), "launch CUDA resident convolution RMSNorm");
        enc_end(1);""")

rep_last("""        gemm_tn_tensor(2 * width, rows, width, pw1_w, device_normed, width, device_gates, 2 * width, "cuBLAS pointwise1 product");""",
"""        enc_begin(2);
        gemm_tn_tensor(2 * width, rows, width, pw1_w, device_normed, width, device_gates, 2 * width, "cuBLAS pointwise1 product");
        enc_end(2);""")

rep("""            bias_sigmoid_glu<<<glu_blocks, 256>>>(device_gates, pw1_bias, glu_total, width);
            check(cudaGetLastError(), "launch CUDA fused bias/GLU");""",
"""            enc_begin(3);
            bias_sigmoid_glu<<<glu_blocks, 256>>>(device_gates, pw1_bias, glu_total, width);
            check(cudaGetLastError(), "launch CUDA fused bias/GLU");
            enc_end(3);""")

# glu scope removed (fused kernel above covers it)

rep_last("""        depthwise_bn_silu<<<rows, 256>>>(device_gates, device_dw, dw_weights, dw_bias,
                                         mean_weights, var_weights, gain_weights, shift_weights,
                                         rows, width, kernel, (kernel - 1) / 2, 2 * width);
        check(cudaGetLastError(), "launch CUDA depthwise convolution");""",
"""        enc_begin(4);
        depthwise_bn_silu<<<rows, 256>>>(device_gates, device_dw, dw_weights, dw_bias,
                                         mean_weights, var_weights, gain_weights, shift_weights,
                                         rows, width, kernel, (kernel - 1) / 2, 2 * width);
        check(cudaGetLastError(), "launch CUDA depthwise convolution");
        enc_end(4);""")

rep_last("""        gemm_tn_tensor(width, rows, width, pw2_w, device_dw, width, device_final, width, "cuBLAS pointwise2 product");""",
"""        enc_begin(2);
        gemm_tn_tensor(width, rows, width, pw2_w, device_dw, width, device_final, width, "cuBLAS pointwise2 product");
        enc_end(2);""")

rep("""            bias_add_rows<<<blocks, 256>>>(device_final, pw2_bias, total, width);
            check(cudaGetLastError(), "launch CUDA pointwise2 bias");
            axpy_kernel<<<blocks, 256>>>(enc_x.data<float>(), device_final, total);
            check(cudaGetLastError(), "launch CUDA resident convolution residual");""",
"""            enc_begin(3);
            bias_add_rows<<<blocks, 256>>>(device_final, pw2_bias, total, width);
            check(cudaGetLastError(), "launch CUDA pointwise2 bias");
            axpy_kernel<<<blocks, 256>>>(enc_x.data<float>(), device_final, total);
            check(cudaGetLastError(), "launch CUDA resident convolution residual");
            enc_end(3);""")

rep("""            bias_add_rows<<<blocks, 256>>>(final_out, out_b_dev, total, width);
            check(cudaGetLastError(), "launch CUDA attention out bias");
            axpy_kernel<<<blocks, 256>>>(enc_x.data<float>(), final_out, total);
            check(cudaGetLastError(), "launch CUDA resident attention residual");""",
"""            enc_begin(3);
            bias_add_rows<<<blocks, 256>>>(final_out, out_b_dev, total, width);
            check(cudaGetLastError(), "launch CUDA attention out bias");
            axpy_kernel<<<blocks, 256>>>(enc_x.data<float>(), final_out, total);
            check(cudaGetLastError(), "launch CUDA resident attention residual");
            enc_end(3);""")

# ---- frontend whole-function scope ----
# frontend sub-segment scopes (no whole-frontend scope)


rep("""        im2col_kernel<<<(rows0 + 255) / 256, 256>>>(device_mel, device_patches, mel_rows,
                                                    mel_cols, t0, f0);
        check(cudaGetLastError(), "launch im2col");""",
"""        enc_begin(11);
        im2col_kernel<<<(rows0 + 255) / 256, 256>>>(device_mel, device_patches, mel_rows,
                                                    mel_cols, t0, f0);
        check(cudaGetLastError(), "launch im2col");
        enc_end(11);""")

rep("""        gemm_tn_tensor(c0, rows0, 9, conv0_w, device_patches, 9, fa, c0, "cuBLAS mel convolution");""",
"""        enc_begin(2);
        gemm_tn_tensor(c0, rows0, 9, conv0_w, device_patches, 9, fa, c0, "cuBLAS mel convolution");
        enc_end(2);""")

rep("""        auto launch_bias_silu = [&](float* x, std::size_t total, const float* bias, int cols) {
            const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
            bias_add_rows<<<blocks, 256>>>(x, bias, total, cols);
            silu_elements<<<blocks, 256>>>(x, total);
        };""",
"""        auto launch_bias_silu = [&](float* x, std::size_t total, const float* bias, int cols) {
            enc_begin(14);
            const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
            bias_add_rows<<<blocks, 256>>>(x, bias, total, cols);
            silu_elements<<<blocks, 256>>>(x, total);
            enc_end(14);
        };""")

rep("""        spatial_depthwise_kernel<<<(rows1 * c0 + 255) / 256, 256>>>(
            fa, fb, w_sd1, b_sd1, t0, f0, c0, t1, f1);
        check(cudaGetLastError(), "launch spatial depthwise 1");""",
"""        enc_begin(12);
        spatial_depthwise_kernel<<<(rows1 * c0 + 255) / 256, 256>>>(
            fa, fb, w_sd1, b_sd1, t0, f0, c0, t1, f1);
        check(cudaGetLastError(), "launch spatial depthwise 1");
        enc_end(12);""")

rep("""        gemm_tn_tensor(out3, rows1, c0, proj3_w, fb, c0, fa, out3, "cuBLAS projection 3");""",
"""        enc_begin(2);
        gemm_tn_tensor(out3, rows1, c0, proj3_w, fb, c0, fa, out3, "cuBLAS projection 3");
        enc_end(2);""")

rep("""        spatial_depthwise_kernel<<<(rows2 * out3 + 255) / 256, 256>>>(
            fa, fb, w_sd2, b_sd2, t1, f1, out3, t2, f2);
        check(cudaGetLastError(), "launch spatial depthwise 2");""",
"""        enc_begin(12);
        spatial_depthwise_kernel<<<(rows2 * out3 + 255) / 256, 256>>>(
            fa, fb, w_sd2, b_sd2, t1, f1, out3, t2, f2);
        check(cudaGetLastError(), "launch spatial depthwise 2");
        enc_end(12);""")

rep("""        gemm_tn_tensor(out6, rows2, out3, proj6_w, fb, out3, fa, out6, "cuBLAS projection 6");""",
"""        enc_begin(2);
        gemm_tn_tensor(out6, rows2, out3, proj6_w, fb, out3, fa, out6, "cuBLAS projection 6");
        enc_end(2);""")

rep("""        transpose_channels<<<(rows2 * out6 + 255) / 256, 256>>>(fa, device_flat, t2, f2, out6);
        check(cudaGetLastError(), "launch channel transpose");""",
"""        enc_begin(13);
        transpose_channels<<<(rows2 * out6 + 255) / 256, 256>>>(fa, device_flat, t2, f2, out6);
        check(cudaGetLastError(), "launch channel transpose");
        enc_end(13);""")

rep("""        gemm_tn_tensor(width_out, t2, flat_cols, out_w, device_flat, flat_cols, device_state, width_out, "cuBLAS frontend output projection");""",
"""        enc_begin(2);
        gemm_tn_tensor(width_out, t2, flat_cols, out_w, device_flat, flat_cols, device_state, width_out, "cuBLAS frontend output projection");
        enc_end(2);""")


rep("""        const auto t_start = std::chrono::steady_clock::now();
        enc_valid = false;""",
"""        const auto t_start = std::chrono::steady_clock::now();
        enc_begin(10);
        enc_valid = false;""")

rep("""        check(cudaGetLastError(), "launch log-mel normalize");""",
"""        check(cudaGetLastError(), "launch log-mel normalize");
        enc_end(10);""")

open(p, 'w').write(t)
print('encprof2 patched')
