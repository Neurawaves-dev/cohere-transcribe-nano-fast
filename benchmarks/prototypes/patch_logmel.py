def load(p):
    return open(p).read()

def save(p, t):
    open(p, 'w').write(t)

def rep(t, old, new):
    assert old in t, 'missing: ' + old[:90]
    return t.replace(old, new, 1)

# ================= cuda.cu =================
p = 'native/nano/cuda.cu'
t = load(p)

t = rep(t, "#include <cuda_fp16.h>",
"""#include <cuda_fp16.h>
#include <cufft.h>""")

# kernels before im2col_kernel definition
t = rep(t, "__global__ void im2col_kernel",
r"""__global__ void logmel_frame_kernel(const float* pcm, const float* window, float* fft_in, int n, int frames){
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = frames * 512;
    if (idx >= total) return;
    const int t = idx / 512;
    const int k = idx % 512;
    float v = 0.f;
    if (k >= 56 && k < 456) {
        const int i = t * 160 - 200 + (k - 56);
        if (i >= 0 && i < n) {
            const float e = (i == 0) ? pcm[0] : pcm[i] - 0.97f * pcm[i - 1];
            v = e * window[k - 56];
        }
    }
    fft_in[idx] = v;
}

__global__ void logmel_powers_kernel(const float2* spec, float* powers, int total){
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float2 c = spec[idx];
    powers[idx] = c.x * c.x + c.y * c.y;
}

__global__ void logmel_log_kernel(float* mel, int total){
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    mel[idx] = logf(mel[idx] + 0x1p-24f);
}

__global__ void logmel_norm_kernel(float* mel, int frames){
    __shared__ double red[256];
    __shared__ double sh_mean, sh_inv;
    const int j = blockIdx.x;
    double s = 0.0;
    for (int t = threadIdx.x; t < frames; t += 256) s += (double)mel[t * 128 + j];
    red[threadIdx.x] = s; __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) sh_mean = red[0] / frames;
    __syncthreads();
    double ss = 0.0;
    for (int t = threadIdx.x; t < frames; t += 256) {
        const double d = (double)mel[t * 128 + j] - sh_mean;
        ss += d * d;
    }
    red[threadIdx.x] = ss; __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) sh_inv = 1.0 / (sqrt(red[0] / (frames - 1)) + 1e-5);
    __syncthreads();
    for (int t = threadIdx.x; t < frames; t += 256) {
        float& v = mel[t * 128 + j];
        v = (float)(((double)v - sh_mean) * sh_inv);
    }
}

__global__ void im2col_kernel""")

# destructor: destroy fft plan (ignore result; may run at shutdown)
t = rep(t, """        cublasDestroy(blas);""",
"""        if (fft_plan) cufftDestroy(fft_plan);
        cublasDestroy(blas);""")

# pre_encode -> impl signature + mel_rows/mel_cols
t = rep(t, """    bool pre_encode(const Matrix& mel, const Tensor& conv0_w, const Tensor& conv0_b,
                    const Tensor& sd1_w, const Tensor& sd1_b, const Tensor& proj3_w,
                    const Tensor& proj3_b, const Tensor& sd2_w, const Tensor& sd2_b,
                    const Tensor& proj6_w, const Tensor& proj6_b, const Tensor& out_w,
                    const Tensor& out_b, Matrix& output) {""",
"""    bool pre_encode_impl(const Matrix* mel, const float* mel_dev_in, int mel_frames,
                    const Tensor& conv0_w, const Tensor& conv0_b,
                    const Tensor& sd1_w, const Tensor& sd1_b, const Tensor& proj3_w,
                    const Tensor& proj3_b, const Tensor& sd2_w, const Tensor& sd2_b,
                    const Tensor& proj6_w, const Tensor& proj6_b, const Tensor& out_w,
                    const Tensor& out_b, Matrix* output) {
        const int mel_rows = mel ? mel->rows : mel_frames;
        const int mel_cols = mel ? mel->cols : 128;""")

t = rep(t, """        if (device < 0 || mel.rows <= 0 || mel.cols <= 0 || conv0_w.shape.size() != 4 ||""",
"""        if (device < 0 || (!mel && !mel_dev_in) || mel_rows <= 0 || mel_cols <= 0 || conv0_w.shape.size() != 4 ||""")

t = rep(t, """        const int t0 = (mel.rows + 1) / 2;
        const int f0 = (mel.cols + 1) / 2;""",
"""        const int t0 = (mel_rows + 1) / 2;
        const int f0 = (mel_cols + 1) / 2;""")

t = rep(t, """        ff_input.reserve(mel.data.size() * sizeof(float));""",
"""        if (!mel_dev_in) ff_input.reserve(mel->data.size() * sizeof(float));""")

t = rep(t, """        float* device_mel = ff_input.data<float>();""",
"""        float* device_mel = mel_dev_in ? const_cast<float*>(mel_dev_in) : ff_input.data<float>();""")

t = rep(t, """        check(cudaMemcpy(device_mel, mel.data.data(), mel.data.size() * sizeof(float),
                         cudaMemcpyHostToDevice),
              "copy mel input to device");""",
"""        if (!mel_dev_in) {
            check(cudaMemcpy(device_mel, mel->data.data(), mel->data.size() * sizeof(float),
                             cudaMemcpyHostToDevice),
                  "copy mel input to device");
        }""")

t = rep(t, """        im2col_kernel<<<(rows0 + 255) / 256, 256>>>(device_mel, device_patches, mel.rows,
                                                    mel.cols, t0, f0);""",
"""        im2col_kernel<<<(rows0 + 255) / 256, 256>>>(device_mel, device_patches, mel_rows,
                                                    mel_cols, t0, f0);""")

# finish: host or resident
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
        return pre_encode_impl(&mel, nullptr, 0, conv0_w, conv0_b, sd1_w, sd1_b, proj3_w,
                               proj3_b, sd2_w, sd2_b, proj6_w, proj6_b, out_w, out_b, &output);
    }

    bool logmel_frontend_resident(const float* pcm, std::size_t pcm_n,
                                  const Tensor& window, const Tensor& filter,
                                  const Tensor& conv0_w, const Tensor& conv0_b,
                                  const Tensor& sd1_w, const Tensor& sd1_b,
                                  const Tensor& proj3_w, const Tensor& proj3_b,
                                  const Tensor& sd2_w, const Tensor& sd2_b,
                                  const Tensor& proj6_w, const Tensor& proj6_b,
                                  const Tensor& out_w, const Tensor& out_b,
                                  Matrix* mel_out, double* feature_s) {
        const std::lock_guard<std::mutex> lock(mutex);
        if (device < 0 || !pcm || pcm_n < 320 || window.data.size() != 400 ||
            filter.data.size() != static_cast<std::size_t>(128) * 257) {
            return false;
        }
        const int frames = static_cast<int>(pcm_n / 160);
        int current_device = -1;
        check(cudaGetDevice(&current_device), "read current CUDA device");
        if (current_device != device) {
            check(cudaSetDevice(device), "select CUDA device for device log-mel");
        }
        const auto t_start = std::chrono::steady_clock::now();
        enc_valid = false;
        ff_input.reserve(pcm_n * sizeof(float));
        copy_h2d(ff_input.data<float>(), pcm, pcm_n * sizeof(float));
        const float* pcm_dev = ff_input.data<float>();
        logmel_fft.reserve(static_cast<std::size_t>(frames) * 512 * sizeof(float));
        logmel_spec.reserve(static_cast<std::size_t>(frames) * 257 * sizeof(cufftComplex));
        logmel_pw.reserve(static_cast<std::size_t>(frames) * 257 * sizeof(float));
        logmel_mel.reserve(static_cast<std::size_t>(frames) * 128 * sizeof(float));
        logmel_frame_kernel<<<(frames * 512 + 255) / 256, 256>>>(
            pcm_dev, cached_weights_f32(window), logmel_fft.data<float>(),
            static_cast<int>(pcm_n), frames);
        check(cudaGetLastError(), "launch log-mel framing");
        if (fft_plan_frames != frames) {
            if (fft_plan) cufftDestroy(fft_plan);
            fft_plan = nullptr;
            if (cufftPlan1d(&fft_plan, 512, CUFFT_R2C, frames) != CUFFT_SUCCESS) return false;
            fft_plan_frames = frames;
        }
        if (cufftExecR2C(fft_plan, logmel_fft.data<float>(), logmel_spec.data<cufftComplex>()) != CUFFT_SUCCESS) {
            return false;
        }
        logmel_powers_kernel<<<(frames * 257 + 255) / 256, 256>>>(
            reinterpret_cast<const float2*>(logmel_spec.data<cufftComplex>()),
            logmel_pw.data<float>(), frames * 257);
        check(cudaGetLastError(), "launch log-mel powers");
        if (fb_src != &filter) {
            fb_dev.reserve(static_cast<std::size_t>(128) * 257 * sizeof(float));
            check(cudaMemcpy(fb_dev.data<float>(), filter.data.data(),
                             static_cast<std::size_t>(128) * 257 * sizeof(float), cudaMemcpyHostToDevice),
                  "upload log-mel filterbank");
            std::vector<float> fb_t(static_cast<std::size_t>(128) * 257);
            for (int n = 0; n < 128; ++n)
                for (int k = 0; k < 257; ++k) fb_t[k * 128 + n] = filter.data[n * 257 + k];
            fb_t_dev.reserve(static_cast<std::size_t>(128) * 257 * sizeof(float));
            check(cudaMemcpy(fb_t_dev.data<float>(), fb_t.data(),
                             static_cast<std::size_t>(128) * 257 * sizeof(float), cudaMemcpyHostToDevice),
                  "upload transposed log-mel filterbank");
            fb_src = &filter;
        }
        sgemm_tn(128, frames, 257, fb_dev.data<float>(), 257, logmel_pw.data<float>(), 257,
                 logmel_mel.data<float>(), 128, "log-mel filterbank product", fb_t_dev.data<float>());
        logmel_log_kernel<<<(frames * 128 + 255) / 256, 256>>>(logmel_mel.data<float>(), frames * 128);
        check(cudaGetLastError(), "launch log-mel log");
        logmel_norm_kernel<<<128, 256>>>(logmel_mel.data<float>(), frames);
        check(cudaGetLastError(), "launch log-mel normalize");
        if (feature_s || mel_out) {
            check(cudaDeviceSynchronize(), "synchronize log-mel");
            if (feature_s) {
                *feature_s = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_start).count();
            }
        }
        if (mel_out) {
            *mel_out = Matrix(frames, 128);
            copy_d2h(mel_out->data.data(), logmel_mel.data<float>(),
                     static_cast<std::size_t>(frames) * 128 * sizeof(float));
        }
        return pre_encode_impl(nullptr, logmel_mel.data<float>(), frames, conv0_w, conv0_b,
                               sd1_w, sd1_b, proj3_w, proj3_b, sd2_w, sd2_b, proj6_w, proj6_b,
                               out_w, out_b, nullptr);
    }""")

# members
t = rep(t, """    bool enc_valid = false;""",
"""    bool enc_valid = false;
    DeviceBuffer logmel_fft, logmel_spec, logmel_pw, logmel_mel, fb_dev, fb_t_dev;
    cufftHandle fft_plan = nullptr;
    int fft_plan_frames = 0;
    const Tensor* fb_src = nullptr;""")

# wrapper before cuda_decode_continue wrapper
t = rep(t, """bool cuda_decode_continue(const Model& model, const std::vector<DevKvRef>& self_kv,""",
"""bool cuda_logmel_frontend_resident(const float* pcm, std::size_t pcm_n,
                      const Tensor& window, const Tensor& filter,
                      const Tensor& conv0_w, const Tensor& conv0_b,
                      const Tensor& sd1_w, const Tensor& sd1_b,
                      const Tensor& proj3_w, const Tensor& proj3_b,
                      const Tensor& sd2_w, const Tensor& sd2_b,
                      const Tensor& proj6_w, const Tensor& proj6_b,
                      const Tensor& out_w, const Tensor& out_b,
                      Matrix* mel_out, double* feature_s) {
    return backend && backend->logmel_frontend_resident(
        pcm, pcm_n, window, filter, conv0_w, conv0_b, sd1_w, sd1_b, proj3_w, proj3_b,
        sd2_w, sd2_b, proj6_w, proj6_b, out_w, out_b, mel_out, feature_s);
}

bool cuda_decode_continue(const Model& model, const std::vector<DevKvRef>& self_kv,""")

save(p, t)

# ================= nano.hpp =================
p = 'native/nano/nano.hpp'
t = load(p)
t = rep(t, """                     const Tensor& out_b, Matrix& output);
// Device-resident encoder convolution module""",
"""                     const Tensor& out_b, Matrix& output);
// Combined device log-Mel + resident frontend: PCM -> log-Mel (cuFFT) ->
// frontend stages -> resident encoder activation (no host round-trips).
bool cuda_logmel_frontend_resident(const float* pcm, std::size_t pcm_n,
                      const Tensor& window, const Tensor& filter,
                      const Tensor& conv0_w, const Tensor& conv0_b,
                      const Tensor& sd1_w, const Tensor& sd1_b,
                      const Tensor& proj3_w, const Tensor& proj3_b,
                      const Tensor& sd2_w, const Tensor& sd2_b,
                      const Tensor& proj6_w, const Tensor& proj6_b,
                      const Tensor& out_w, const Tensor& out_b,
                      Matrix* mel_out, double* feature_s);
// Device-resident encoder convolution module""")

t = rep(t, """Encoded encode(const Model&, const Matrix& mel, bool timing);""",
"""Encoded encode(const Model&, const Matrix& mel, bool timing);
// Device-resident combined log-Mel + encoder path over raw PCM; false when
// unavailable/disabled (caller falls back to features() + encode()).
bool encode_pcm_device(const Model&, const float* pcm, std::size_t pcm_n, bool timing,
                       Matrix& mel_out, Encoded& encoded, double* feature_s);""")
save(p, t)

# ================= encoder.cpp =================
p = 'native/nano/encoder.cpp'
t = load(p)

# helper before encode()
t = rep(t, """Encoded encode(const Model& model, const Matrix& mel, bool timing) {""",
"""#ifdef NANO_CUDA
bool run_resident_blocks(const Model& model, const Rotary& rotary, bool timing, Encoded& encoded) {
    auto enc_ff = [&](const std::string& layer_, const char* module) {
        const std::string prefix = layer_ + "." + module;
        return cuda_enc_feed_forward(model.get(layer_ + ".norm_" + module + ".weight"),
                                     model.get(prefix + ".gate_proj.weight"),
                                     model.get(prefix + ".up_proj.weight"),
                                     model.get(prefix + ".gate_proj.bias"),
                                     model.get(prefix + ".up_proj.bias"),
                                     model.get(prefix + ".down_proj.weight"),
                                     model.get(prefix + ".down_proj.bias"), 0.5f);
    };
    bool ok = true;
    for (int index = 0; ok && index < encoder_layers; ++index) {
        const std::string layer = "encoder.layers." + std::to_string(index);
        const std::string aprefix = layer + ".self_attn";
        const std::string cprefix = layer + ".conv";
        ok = enc_ff(layer, "feed_forward1") &&
             cuda_enc_attention(model.get(layer + ".norm_self_att.weight"),
                                model.get(aprefix + ".linear_q.weight"),
                                model.get(aprefix + ".linear_k.weight"),
                                model.get(aprefix + ".linear_v.weight"),
                                model.get(aprefix + ".q_norm.weight"),
                                model.get(aprefix + ".k_norm.weight"),
                                model.get(aprefix + ".linear_out.weight"),
                                model.get(aprefix + ".linear_out.bias"),
                                rotary.cosine, rotary.sine) &&
             cuda_enc_convolution(model.get(layer + ".norm_conv.weight"),
                                  model.get(cprefix + ".pointwise_conv1.weight"),
                                  model.get(cprefix + ".pointwise_conv1.bias"),
                                  model.get(cprefix + ".depthwise_conv.weight"),
                                  model.get(cprefix + ".depthwise_conv.bias"),
                                  model.get(cprefix + ".batch_norm.running_mean"),
                                  model.get(cprefix + ".batch_norm.running_var"),
                                  model.get(cprefix + ".batch_norm.weight"),
                                  model.get(cprefix + ".batch_norm.bias"),
                                  model.get(cprefix + ".pointwise_conv2.weight"),
                                  model.get(cprefix + ".pointwise_conv2.bias")) &&
             enc_ff(layer, "feed_forward2");
        if (ok && timing && index == ctc_layer) ok = cuda_enc_snapshot(encoded.ctc_state);
        if (ok && timing && index == boundary_layer) ok = cuda_enc_snapshot(encoded.boundary_state);
    }
    if (ok && cuda_enc_final_norm(encoded.output, model.get("encoder.final_norm.weight"))) {
        return true;
    }
    encoded.ctc_state = Matrix();
    encoded.boundary_state = Matrix();
    encoded.output = Matrix();
    return false;
}
#endif

Encoded encode(const Model& model, const Matrix& mel, bool timing) {""")

# replace inline resident branch with helper call
old_branch_start = t.index("        if (device_enc && cuda_enc_load(state)) {")
old_branch_end = t.index("#endif", old_branch_start)
old_branch = t[old_branch_start:old_branch_end]
new_branch = """        if (device_enc && cuda_enc_load(state) && run_resident_blocks(model, rotary, timing, encoded)) {
            return encoded;
        }
    }
"""
t = t[:old_branch_start] + new_branch + t[old_branch_end:]

# encode_pcm_device after encode() (before namespace close at end of file)
t = rep(t, """    encoded.output = rms_norm(state, model.get("encoder.final_norm.weight"));
    return encoded;
}

} // namespace nano""",
"""    encoded.output = rms_norm(state, model.get("encoder.final_norm.weight"));
    return encoded;
}

bool encode_pcm_device(const Model& model, const float* pcm, std::size_t pcm_n, bool timing,
                       Matrix& mel_out, Encoded& encoded, double* feature_s) {
#ifdef NANO_CUDA
    static const bool enabled = [] {
        const char* e = std::getenv("NANO_DEVICE_LOGMEL");
        const char* d = std::getenv("NANO_DEVICE_ENC");
        auto off = [](const char* v) { return v && v[0] == '0' && v[1] == '\\0'; };
        return !off(e) && !off(d);
    }();
    if (!enabled || !pcm || pcm_n < 320) return false;
    try {
        if (!cuda_logmel_frontend_resident(pcm, pcm_n,
                model.get("preprocessor.featurizer.window"),
                model.get("preprocessor.featurizer.fb"),
                model.get("encoder.pre_encode.conv.0.weight"),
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
                model.get("encoder.pre_encode.out.bias"),
                timing ? &mel_out : nullptr, feature_s)) {
            return false;
        }
        int t2 = static_cast<int>(pcm_n / 160);
        for (int i = 0; i < 3; ++i) t2 = (t2 + 1) / 2;
        const int width_out = model.get("encoder.pre_encode.out.weight").shape[0];
        const Rotary rotary(t2, width_out / attention_heads);
        return run_resident_blocks(model, rotary, timing, encoded);
    } catch (...) {
        return false;
    }
#else
    (void)model; (void)pcm; (void)pcm_n; (void)timing; (void)mel_out; (void)encoded; (void)feature_s;
    return false;
#endif
}

} // namespace nano""")

save(p, t)

# ================= main.cpp =================
p = 'native/nano/main.cpp'
t = load(p)
t = rep(t, """        auto start=Clock::now();
        auto mel=cuts.size()==2 ? features(model,pcm) :
            features(model,{pcm.begin()+cuts[i-1],pcm.begin()+cuts[i]});
        feature_s+=elapsed(start);
        start=Clock::now();
        auto states=encode(model,mel,timing || dump);
        encoder_s+=elapsed(start);""",
"""        auto start=Clock::now();
        Matrix mel;
        Encoded states;
        bool have=false;
        if (!dump) {
            double feat_s=0;
            const float* pcm_ptr = pcm.data() + (cuts.size()==2 ? 0 : cuts[i-1]);
            const std::size_t pcm_len = cuts.size()==2 ? pcm.size() : cuts[i]-cuts[i-1];
            have = encode_pcm_device(model, pcm_ptr, pcm_len, timing, mel, states, &feat_s);
            if (have) {
                feature_s+=feat_s;
                encoder_s+=elapsed(start)-feat_s;
            }
        }
        if (!have) {
            mel=cuts.size()==2 ? features(model,pcm) :
                features(model,{pcm.begin()+cuts[i-1],pcm.begin()+cuts[i]});
            feature_s+=elapsed(start);
            start=Clock::now();
            states=encode(model,mel,timing || dump);
            encoder_s+=elapsed(start);
        }""")
save(p, t)

# ================= cuda.cmake =================
p = 'native/nano/cuda.cmake'
t = load(p)
t = rep(t, """  if(TARGET CUDA::cublasLt)
    target_link_libraries(nano PRIVATE CUDA::cublasLt)
  endif()""",
"""  if(TARGET CUDA::cublasLt)
    target_link_libraries(nano PRIVATE CUDA::cublasLt)
  endif()
  if(TARGET CUDA::cufft)
    target_link_libraries(nano PRIVATE CUDA::cufft)
  endif()""")
save(p, t)
print('combined device log-mel integrated')
