def load(p):
    return open(p).read()

def save(p, t):
    open(p, 'w').write(t)

def rep(t, old, new):
    assert old in t, 'missing: ' + old[:90]
    return t.replace(old, new, 1)

# ---------- cuda.cu: split pre_encode into impl with optional resident finish ----------
p = 'native/nano/cuda.cu'
t = load(p)

t = rep(t, """    bool pre_encode(const Matrix& mel, const Tensor& conv0_w, const Tensor& conv0_b,
                    const Tensor& sd1_w, const Tensor& sd1_b, const Tensor& proj3_w,
                    const Tensor& proj3_b, const Tensor& sd2_w, const Tensor& sd2_b,
                    const Tensor& proj6_w, const Tensor& proj6_b, const Tensor& out_w,
                    const Tensor& out_b, Matrix& output) {""",
"""    bool pre_encode_impl(const Matrix& mel, const Tensor& conv0_w, const Tensor& conv0_b,
                    const Tensor& sd1_w, const Tensor& sd1_b, const Tensor& proj3_w,
                    const Tensor& proj3_b, const Tensor& sd2_w, const Tensor& sd2_b,
                    const Tensor& proj6_w, const Tensor& proj6_b, const Tensor& out_w,
                    const Tensor& out_b, Matrix* output) {""")

t = rep(t, """        output = Matrix(t2, width_out);
        check(cudaMemcpy(output.data.data(), device_state,
                         static_cast<std::size_t>(t2) * width_out * sizeof(float),
                         cudaMemcpyDeviceToHost),
              "copy encoder state to host");
        return true;
    }""",
"""        const std::size_t state_bytes = static_cast<std::size_t>(t2) * width_out * sizeof(float);
        if (output) {
            *output = Matrix(t2, width_out);
            check(cudaMemcpy(output->data.data(), device_state,
                             state_bytes,
                             cudaMemcpyDeviceToHost),
                  "copy encoder state to host");
        } else {
            enc_x.reserve(state_bytes);
            check(cudaMemcpyAsync(enc_x.data<float>(), device_state, state_bytes,
                                  cudaMemcpyDeviceToDevice, 0),
                  "copy encoder state device-resident");
            enc_rows = t2;
            enc_cols = width_out;
            enc_valid = true;
        }
        return true;
    }

    bool pre_encode(const Matrix& mel, const Tensor& conv0_w, const Tensor& conv0_b,
                    const Tensor& sd1_w, const Tensor& sd1_b, const Tensor& proj3_w,
                    const Tensor& proj3_b, const Tensor& sd2_w, const Tensor& sd2_b,
                    const Tensor& proj6_w, const Tensor& proj6_b, const Tensor& out_w,
                    const Tensor& out_b, Matrix& output) {
        return pre_encode_impl(mel, conv0_w, conv0_b, sd1_w, sd1_b, proj3_w, proj3_b,
                               sd2_w, sd2_b, proj6_w, proj6_b, out_w, out_b, &output);
    }

    bool pre_encode_resident(const Matrix& mel, const Tensor& conv0_w, const Tensor& conv0_b,
                    const Tensor& sd1_w, const Tensor& sd1_b, const Tensor& proj3_w,
                    const Tensor& proj3_b, const Tensor& sd2_w, const Tensor& sd2_b,
                    const Tensor& proj6_w, const Tensor& proj6_b, const Tensor& out_w,
                    const Tensor& out_b) {
        return pre_encode_impl(mel, conv0_w, conv0_b, sd1_w, sd1_b, proj3_w, proj3_b,
                               sd2_w, sd2_b, proj6_w, proj6_b, out_w, out_b, nullptr);
    }""")

# wrapper
t = rep(t, """bool cuda_decode_continue(const Model& model, const std::vector<DevKvRef>& self_kv,""",
"""bool cuda_pre_encode_resident(const Matrix& mel, const Tensor& conv0_w, const Tensor& conv0_b,
                      const Tensor& sd1_w, const Tensor& sd1_b, const Tensor& proj3_w,
                      const Tensor& proj3_b, const Tensor& sd2_w, const Tensor& sd2_b,
                      const Tensor& proj6_w, const Tensor& proj6_b, const Tensor& out_w,
                      const Tensor& out_b) {
    return backend && backend->pre_encode_resident(mel, conv0_w, conv0_b, sd1_w, sd1_b, proj3_w,
                                           proj3_b, sd2_w, sd2_b, proj6_w, proj6_b, out_w, out_b);
}

bool cuda_decode_continue(const Model& model, const std::vector<DevKvRef>& self_kv,""")

save(p, t)

# ---------- nano.hpp ----------
p = 'native/nano/nano.hpp'
t = load(p)
t = rep(t, """                      const Tensor& proj6_w, const Tensor& proj6_b, const Tensor& out_w,
                      const Tensor& out_b, Matrix& output);""",
"""                      const Tensor& proj6_w, const Tensor& proj6_b, const Tensor& out_w,
                      const Tensor& out_b, Matrix& output);
// Frontend variant leaving the subsampled state in the resident encoder
// activation buffer (no host round-trip); see cuda_enc_load.
bool cuda_pre_encode_resident(const Matrix& mel, const Tensor& conv0_w, const Tensor& conv0_b,
                      const Tensor& sd1_w, const Tensor& sd1_b, const Tensor& proj3_w,
                      const Tensor& proj3_b, const Tensor& sd2_w, const Tensor& sd2_b,
                      const Tensor& proj6_w, const Tensor& proj6_b, const Tensor& out_w,
                      const Tensor& out_b);""")
save(p, t)

# ---------- encoder.cpp ----------
p = 'native/nano/encoder.cpp'
t = load(p)

# parse toggles + try resident frontend before host pre_encode
t = rep(t, """    SubstageProfile& profile = substage_profile();
    Matrix state;
    {
        SubstageTimer timer(profile.enabled ? &profile.pre : nullptr);
        state = pre_encode(model, mel);
    }
    const Rotary rotary(state.rows, state.cols / attention_heads);""",
"""    SubstageProfile& profile = substage_profile();
#ifdef NANO_CUDA
    static const bool device_enc = [] {
        const char* e = std::getenv("NANO_DEVICE_ENC");
        return !(e && e[0] == '0' && e[1] == '\\0');
    }();
    static const bool frontend_res = [] {
        const char* e = std::getenv("NANO_FRONTEND_RESIDENT");
        return !(e && e[0] == '0' && e[1] == '\\0');
    }();
    const bool resident_frontend = device_enc && frontend_res &&
        cuda_pre_encode_resident(mel, model.get("encoder.pre_encode.conv.0.weight"),
                                 model.get("encoder.pre_encode.conv.0.bias"),
                                 model.get("encoder.pre_encode.conv.2.weight"),
                                 model.get("encoder.pre_encode.conv.2.bias"),
                                 model.get("encoder.pre_encode.conv.3.weight"),
                                 model.get("encoder.pre_encode.conv.3.bias"),
                                 model.get("encoder.pre_encode.conv.5.weight"),
                                 model.get("encoder.pre_encode.conv.5.bias"),
                                 model.get("encoder.pre_encode.conv.6.weight"),
                                 model.get("encoder.pre_encode.conv.6.bias"),
                                 model.get("encoder.pre_encode.out.weight"),
                                 model.get("encoder.pre_encode.out.bias"));
#else
    const bool device_enc = false;
    const bool resident_frontend = false;
#endif
    Matrix state;
    if (!resident_frontend) {
        SubstageTimer timer(profile.enabled ? &profile.pre : nullptr);
        state = pre_encode(model, mel);
    }
    int state_rows = state.rows;
    int state_cols = state.cols;
    if (resident_frontend) {
        state_rows = mel.rows;
        for (int i = 0; i < 3; ++i) state_rows = (state_rows + 1) / 2;
        state_cols = model.get("encoder.pre_encode.out.weight").shape[0];
    }
    const Rotary rotary(state_rows, state_cols / attention_heads);""")

# existing resident branch: skip enc_load when frontend already resident.
# The branch currently defines its own static device_enc inside #ifdef block;
# remove that inner definition and reuse the outer one.
t = rep(t, """#ifdef NANO_CUDA
    {
        static const bool device_enc = [] {
            const char* e = std::getenv("NANO_DEVICE_ENC");
            return !(e && e[0] == '0' && e[1] == '\\0');
        }();
        if (device_enc && cuda_enc_load(state)) {""",
"""#ifdef NANO_CUDA
    {
        if (device_enc && (resident_frontend || cuda_enc_load(state))) {""")

# fallback guard: recompute host state if resident frontend was used but blocks failed
t = rep(t, """    for (int index = 0; index < encoder_layers; ++index) {
        const std::string layer = "encoder.layers." + std::to_string(index);
        {
            SubstageTimer timer(profile.enabled ? &profile.ff : nullptr);""",
"""    if (state.rows == 0) {
        state = pre_encode(model, mel);
    }
    for (int index = 0; index < encoder_layers; ++index) {
        const std::string layer = "encoder.layers." + std::to_string(index);
        {
            SubstageTimer timer(profile.enabled ? &profile.ff : nullptr);""")

save(p, t)
print('frontend-resident integrated')
