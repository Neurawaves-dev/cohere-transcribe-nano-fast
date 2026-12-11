p = 'native/nano/cuda.cu'
t = open(p).read()

def rep(old, new):
    global t
    assert old in t, 'missing: ' + old[:90]
    t = t.replace(old, new, 1)

# ctor env
rep("""        use_attn_fused = !(af_env && af_env[0] == '0' && af_env[1] == '\\0');""",
"""        use_attn_fused = !(af_env && af_env[0] == '0' && af_env[1] == '\\0');
        const char* kv_env = std::getenv("NANO_DECODER_KVDIRECT");
        use_kv_direct = !(kv_env && kv_env[0] == '0' && kv_env[1] == '\\0');""")

# member
rep("    bool use_attn_fused = true;",
"""    bool use_attn_fused = true;
    bool use_kv_direct = true;""")

# K site: write directly into selfK row, rope in place there, skip append copy
rep("""                gemv_norm(*w.k, *w.sn, x, ktmp);""",
"""                float* k_row = selfK[layer].data<float>() + static_cast<std::size_t>(pos) * kv_width;
                gemv_norm(*w.k, *w.sn, x, use_kv_direct ? k_row : ktmp);""")

rep("""                qknorm_rope_seq_kernel<<<kv_heads, 128>>>(ktmp, cached_weights_f32(*w.kn), cos_dev,""",
"""                qknorm_rope_seq_kernel<<<kv_heads, 128>>>(use_kv_direct ? k_row : ktmp, cached_weights_f32(*w.kn), cos_dev,""")

rep("""                { SessScope _sp(sess_prof.get(), SP_COPY);
                check(cudaMemcpy(selfK[layer].data<float>() + static_cast<std::size_t>(pos) * kv_width,
                                 ktmp, static_cast<std::size_t>(kv_width) * sizeof(float),
                                 cudaMemcpyDeviceToDevice),
                      "append self K row"); }""",
"""                if (!use_kv_direct) { SessScope _sp(sess_prof.get(), SP_COPY);
                check(cudaMemcpy(selfK[layer].data<float>() + static_cast<std::size_t>(pos) * kv_width,
                                 ktmp, static_cast<std::size_t>(kv_width) * sizeof(float),
                                 cudaMemcpyDeviceToDevice),
                      "append self K row"); }""")

# V site
rep("""                gemv_norm(*w.v, *w.sn, x, vtmp);""",
"""                float* v_row = selfV[layer].data<float>() + static_cast<std::size_t>(pos) * kv_width;
                gemv_norm(*w.v, *w.sn, x, use_kv_direct ? v_row : vtmp);""")

rep("""                { SessScope _sp(sess_prof.get(), SP_COPY);
                check(cudaMemcpy(selfV[layer].data<float>() + static_cast<std::size_t>(pos) * kv_width,
                                 vtmp, static_cast<std::size_t>(kv_width) * sizeof(float),
                                 cudaMemcpyDeviceToDevice),
                      "append self V row"); }""",
"""                if (!use_kv_direct) { SessScope _sp(sess_prof.get(), SP_COPY);
                check(cudaMemcpy(selfV[layer].data<float>() + static_cast<std::size_t>(pos) * kv_width,
                                 vtmp, static_cast<std::size_t>(kv_width) * sizeof(float),
                                 cudaMemcpyDeviceToDevice),
                      "append self V row"); }""")

open(p, 'w').write(t)
print('kv-direct integrated')
