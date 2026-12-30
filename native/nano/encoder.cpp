#include "nano.hpp"
#include "exp_vec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include <cblas.h>

namespace nano {
namespace {

constexpr int mel_bins = 128;
constexpr int encoder_layers = 24;
constexpr int attention_heads = 8;
constexpr int ctc_layer = 8;
constexpr int boundary_layer = 18;
constexpr float rms_epsilon = 2.44140625e-10f;
constexpr float batch_norm_epsilon = 1e-5f;
constexpr double rope_theta = 10000.0;

Matrix project(const Model& model, const Matrix& input, const std::string& name, bool bias = true) {
    return linear(input, model.get(name + ".weight"), bias ? &model.get(name + ".bias") : nullptr);
}

void activate(Matrix& values) {
    nano_silu_inplace(values.data.data(), static_cast<int>(values.data.size()));
}

// The spatial feature matrices use one row per (time, frequency) and one column per channel.
Matrix mel_convolution(const Model& model, const Matrix& mel) {
    constexpr int stride = 2;
    constexpr int kernel = 3;
    constexpr int patch_size = kernel * kernel;
    const int time = (mel.rows + 1) / stride;
    const int frequency = (mel.cols + 1) / stride;
    const Tensor& weights = model.get("encoder.pre_encode.conv.0.weight");
    const Tensor& bias = model.get("encoder.pre_encode.conv.0.bias");
    Matrix patches(time * frequency, patch_size);
    for (int t = 0; t < time; ++t) {
        for (int f = 0; f < frequency; ++f) {
            float* patch = patches.row(t * frequency + f);
            for (int kt = 0; kt < kernel; ++kt) {
                const int it = t * stride + kt - 1;
                if (it < 0 || it >= mel.rows) {
                    continue;
                }
                for (int kf = 0; kf < kernel; ++kf) {
                    const int in_f = f * stride + kf - 1;
                    if (in_f >= 0 && in_f < mel.cols) {
                        patch[kt * kernel + kf] = mel.row(it)[in_f];
                    }
                }
            }
        }
    }

    Matrix output(patches.rows, weights.shape[0]);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, output.rows, output.cols, patch_size, 1.0f,
                patches.data.data(), patch_size, weights.data.data(), patch_size, 0.0f,
                output.data.data(), output.cols);
    for (int row = 0; row < output.rows; ++row) {
        float* values = output.row(row);
        for (int channel = 0; channel < output.cols; ++channel) {
            values[channel] += bias.data[channel];
        }
    }
    nano_silu_inplace(output.data.data(), static_cast<int>(output.data.size()));
    return output;
}

Matrix spatial_depthwise(const Matrix& input, int& time, int& frequency,
                         const Tensor& weights, const Tensor& bias) {
    constexpr int stride = 2;
    constexpr int kernel = 3;
    constexpr int patch_size = kernel * kernel;
    const int out_time = (time + 1) / stride;
    const int out_frequency = (frequency + 1) / stride;
    Matrix output(out_time * out_frequency, input.cols);
    const std::vector<float> padding(input.cols);
    for (int t = 0; t < out_time; ++t) {
        for (int f = 0; f < out_frequency; ++f) {
            const float* neighborhood[patch_size];
            for (int kt = 0; kt < kernel; ++kt) {
                const int it = t * stride + kt - 1;
                for (int kf = 0; kf < kernel; ++kf) {
                    const int in_f = f * stride + kf - 1;
                    neighborhood[kt * kernel + kf] = it >= 0 && it < time && in_f >= 0 && in_f < frequency
                        ? input.row(it * frequency + in_f) : padding.data();
                }
            }

            float* values = output.row(t * out_frequency + f);
            for (int channel = 0; channel < input.cols; ++channel) {
                const float* filter = weights.data.data() + channel * patch_size;
                float sum = 0.0f;
                for (int tap = 0; tap < patch_size; ++tap) {
                    sum += neighborhood[tap][channel] * filter[tap];
                }
                values[channel] = sum + bias.data[channel];
            }
        }
    }
    time = out_time;
    frequency = out_frequency;
    return output;
}

Matrix pre_encode(const Model& model, const Matrix& mel) {
#ifdef NANO_CUDA
    {
        Matrix device_output;
        if (cuda_pre_encode(mel, model.get("encoder.pre_encode.conv.0.weight"),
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
                            model.get("encoder.pre_encode.out.bias"), device_output)) {
            return device_output;
        }
    }
#endif
    int time = (mel.rows + 1) / 2;
    int frequency = (mel.cols + 1) / 2;
    Matrix features = mel_convolution(model, mel);
    features = spatial_depthwise(features, time, frequency, model.get("encoder.pre_encode.conv.2.weight"),
                                 model.get("encoder.pre_encode.conv.2.bias"));
    features = project(model, features, "encoder.pre_encode.conv.3");
    activate(features);
    features = spatial_depthwise(features, time, frequency, model.get("encoder.pre_encode.conv.5.weight"),
                                 model.get("encoder.pre_encode.conv.5.bias"));
    features = project(model, features, "encoder.pre_encode.conv.6");
    activate(features);

    // The checkpoint's output projection uses channel-major features within each time step.
    Matrix flattened(time, features.cols * frequency);
    for (int t = 0; t < time; ++t) {
        float* values = flattened.row(t);
        for (int f = 0; f < frequency; ++f) {
            const float* spatial = features.row(t * frequency + f);
            for (int channel = 0; channel < features.cols; ++channel) {
                values[channel * frequency + f] = spatial[channel];
            }
        }
    }
    return project(model, flattened, "encoder.pre_encode.out");
}

void rms_normalize(const float* input, float* output, const Tensor& weight, int width) {
    float sum_squares = 0.0f;
    for (int i = 0; i < width; ++i) {
        sum_squares += input[i] * input[i];
    }
    const float scale = 1.0f / std::sqrt(sum_squares / width + rms_epsilon);
    for (int i = 0; i < width; ++i) {
        output[i] = input[i] * scale * weight.data[i];
    }
}

Matrix rms_norm(const Matrix& input, const Tensor& weight) {
    Matrix output(input.rows, input.cols);
    for (int row = 0; row < input.rows; ++row) {
        rms_normalize(input.row(row), output.row(row), weight, input.cols);
    }
    return output;
}

void residual_add(Matrix& state, const Matrix& update, float scale = 1.0f) {
    for (std::size_t i = 0; i < state.data.size(); ++i) {
        state.data[i] += scale * update.data[i];
    }
}

struct SubstageProfile {
    double pre = 0.0, ff = 0.0, attn = 0.0, conv = 0.0, attn_proj = 0.0, attn_core = 0.0;
    double ff_norm = 0.0, ff_gemm = 0.0, ff_silu = 0.0, conv_proj = 0.0, conv_dw = 0.0, attn_softmax = 0.0;
    bool enabled = std::getenv("NANO_PROFILE_SUBSTAGE") != nullptr;
};

SubstageProfile& substage_profile() {
    static SubstageProfile profile;
    static const bool registered = [] {
        std::atexit([] {
            SubstageProfile& p = substage_profile();
            if (p.enabled) {
                std::fprintf(stderr,
                             "SUBSTAGE pre=%.3f ff=%.3f attn=%.3f conv=%.3f attn_proj=%.3f attn_core=%.3f ff_norm=%.3f ff_gemm=%.3f ff_silu=%.3f conv_proj=%.3f conv_dw=%.3f attn_softmax=%.3f\n",
                             p.pre, p.ff, p.attn, p.conv, p.attn_proj, p.attn_core,
                             p.ff_norm, p.ff_gemm, p.ff_silu, p.conv_proj, p.conv_dw, p.attn_softmax);
            }
        });
        return true;
    }();
    (void)registered;
    return profile;
}

struct SubstageTimer {
    double* slot;
    std::chrono::steady_clock::time_point start;
    explicit SubstageTimer(double* slot_in) : slot(slot_in), start(std::chrono::steady_clock::now()) {}
    ~SubstageTimer() {
        if (slot) *slot += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
};

Matrix feed_forward(const Model& model, const Matrix& input, const std::string& layer, const char* module) {
    const std::string prefix = layer + "." + module;
#ifdef NANO_CUDA
    {
        Matrix device_output;
        if (cuda_feed_forward(input, model.get(layer + ".norm_" + module + ".weight"),
                              model.get(prefix + ".gate_proj.weight"),
                              model.get(prefix + ".up_proj.weight"),
                              model.get(prefix + ".gate_proj.bias"),
                              model.get(prefix + ".up_proj.bias"),
                              model.get(prefix + ".down_proj.weight"),
                              model.get(prefix + ".down_proj.bias"), device_output)) {
            return device_output;
        }
    }
#endif
#ifdef NANO_VULKAN
    {
        Matrix device_output;
        if (vulkan_feed_forward(input, model.get(layer + ".norm_" + module + ".weight"),
                                model.get(prefix + ".gate_proj.weight"),
                                model.get(prefix + ".up_proj.weight"),
                                model.get(prefix + ".gate_proj.bias"),
                                model.get(prefix + ".up_proj.bias"),
                                model.get(prefix + ".down_proj.weight"),
                                model.get(prefix + ".down_proj.bias"), device_output)) {
            return device_output;
        }
    }
#endif
    SubstageProfile& profile = substage_profile();
    Matrix normalized;
    {
        SubstageTimer timer(profile.enabled ? &profile.ff_norm : nullptr);
        normalized = rms_norm(input, model.get(layer + ".norm_" + module + ".weight"));
    }
    Matrix gate;
    Matrix up;
    bool fused = false;
    {
        SubstageTimer timer(profile.enabled ? &profile.ff_gemm : nullptr);
        fused = panel_gate_up_silu(normalized, model.get(prefix + ".gate_proj.weight"),
                                   model.get(prefix + ".up_proj.weight"),
                                   model.get(prefix + ".gate_proj.bias"),
                                   model.get(prefix + ".up_proj.bias"), gate);
        if (!fused) {
            gate = project(model, normalized, prefix + ".gate_proj");
            up = project(model, normalized, prefix + ".up_proj");
        }
    }
    if (!fused) {
        SubstageTimer timer(profile.enabled ? &profile.ff_silu : nullptr);
        nano_silu_mul(gate.data.data(), up.data.data(), static_cast<int>(gate.data.size()));
    }
    {
        SubstageTimer timer(profile.enabled ? &profile.ff_gemm : nullptr);
        return project(model, gate, prefix + ".down_proj");
    }
}

struct Rotary {
    Matrix cosine;
    Matrix sine;

    Rotary(int frames, int head_width) : cosine(frames, head_width / 2), sine(frames, head_width / 2) {
        for (int j = 0; j < cosine.cols; ++j) {
            const double inverse_frequency = 1.0 / std::pow(rope_theta, 2.0 * j / head_width);
            for (int t = 0; t < frames; ++t) {
                const double angle = t * inverse_frequency;
                cosine.row(t)[j] = static_cast<float>(std::cos(angle));
                sine.row(t)[j] = static_cast<float>(std::sin(angle));
            }
        }
    }

    void normalize_and_rotate(Matrix& input, const Tensor& weight) const {
        const int half = cosine.cols;
        const int width = half * 2;
        for (int t = 0; t < input.rows; ++t) {
            const float* cos_at_t = cosine.row(t);
            const float* sin_at_t = sine.row(t);
            for (int head = 0; head < attention_heads; ++head) {
                float* values = input.row(t) + head * width;
                rms_normalize(values, values, weight, width);
                // NeoX layout pairs each coordinate with the one in the other half of the head.
                for (int j = 0; j < half; ++j) {
                    const float first = values[j];
                    const float second = values[j + half];
                    values[j] = first * cos_at_t[j] - second * sin_at_t[j];
                    values[j + half] = second * cos_at_t[j] + first * sin_at_t[j];
                }
            }
        }
    }
};

void softmax(float* scores, int length) {
    const float maximum = *std::max_element(scores, scores + length);
    for (int i = 0; i < length; ++i) scores[i] -= maximum;
    nano_exp_inplace(scores, length);
    float sum = 0.0f;
    for (int i = 0; i < length; ++i) sum += scores[i];
    const float inverse_sum = 1.0f / sum;
    for (int i = 0; i < length; ++i) {
        scores[i] *= inverse_sum;
    }
}

Matrix self_attention(const Model& model, const Matrix& input, const std::string& layer, const Rotary& rotary) {
#ifdef NANO_VULKAN
    {
        const std::string prefix = layer + ".self_attn";
        Matrix device_output;
        if (vulkan_attention(input, model.get(layer + ".norm_self_att.weight"),
                             model.get(prefix + ".linear_q.weight"),
                             model.get(prefix + ".linear_k.weight"),
                             model.get(prefix + ".linear_v.weight"),
                             model.get(prefix + ".q_norm.weight"),
                             model.get(prefix + ".k_norm.weight"),
                             model.get(prefix + ".linear_out.weight"),
                             model.get(prefix + ".linear_out.bias"),
                             rotary.cosine, rotary.sine, device_output)) {
            return device_output;
        }
    }
#endif
#ifdef NANO_CUDA
    {
        const std::string prefix = layer + ".self_attn";
        Matrix device_output;
        if (cuda_attention(input, model.get(layer + ".norm_self_att.weight"),
                           model.get(prefix + ".linear_q.weight"),
                           model.get(prefix + ".linear_k.weight"),
                           model.get(prefix + ".linear_v.weight"),
                           model.get(prefix + ".q_norm.weight"),
                           model.get(prefix + ".k_norm.weight"),
                           model.get(prefix + ".linear_out.weight"),
                           model.get(prefix + ".linear_out.bias"),
                           rotary.cosine, rotary.sine, device_output)) {
            return device_output;
        }
    }
#endif
    SubstageProfile& profile = substage_profile();
    Matrix query, key, value;
    {
        SubstageTimer timer(profile.enabled ? &profile.attn_proj : nullptr);
        const Matrix normalized = rms_norm(input, model.get(layer + ".norm_self_att.weight"));
        const std::string prefix = layer + ".self_attn";
        query = project(model, normalized, prefix + ".linear_q", false);
        key = project(model, normalized, prefix + ".linear_k", false);
        value = project(model, normalized, prefix + ".linear_v", false);
        rotary.normalize_and_rotate(query, model.get(prefix + ".q_norm.weight"));
        rotary.normalize_and_rotate(key, model.get(prefix + ".k_norm.weight"));
    }
    const std::string prefix = layer + ".self_attn";

    const int head_width = input.cols / attention_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_width));
    constexpr int query_block = 128;
    Matrix scores(std::min(query_block, input.rows), input.rows);
    Matrix output(input.rows, input.cols);
    {
        SubstageTimer timer(profile.enabled ? &profile.attn_core : nullptr);
        if (input.rows >= 64) {
            // Flash-style online softmax over key blocks: no full score
            // materialization; parallel over (head, query block) tasks.
            constexpr int QB = 32;
            constexpr int KB = 32;
            const int nqb = (input.rows + QB - 1) / QB;
#pragma omp parallel for schedule(static) num_threads(openblas_get_num_threads())
            for (int task = 0; task < attention_heads * nqb; ++task) {
                const int head = task / nqb;
                const int qb = task % nqb;
                const int offset = head * head_width;
                const int first = qb * QB;
                const int cnt = std::min(QB, input.rows - first);
                float* acc = output.row(first) + offset;
                std::vector<float> mm(cnt, -1e30f), ll(cnt, 0.0f);
                std::vector<float> sc(static_cast<std::size_t>(QB) * KB);
                std::vector<float> ex(static_cast<std::size_t>(QB) * KB);
                for (int kb0 = 0; kb0 < input.rows; kb0 += KB) {
                    const int kcnt = std::min(KB, input.rows - kb0);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, cnt, kcnt, head_width, scale,
                                query.row(first) + offset, query.cols,
                                key.row(kb0) + offset, key.cols, 0.0f, sc.data(), KB);
                    float newm[QB];
                    for (int i = 0; i < cnt; ++i) {
                        float mx = mm[i];
                        for (int j = 0; j < kcnt; ++j) mx = std::max(mx, sc[static_cast<std::size_t>(i) * KB + j]);
                        newm[i] = mx;
                        const float rescale = (mm[i] == -1e30f) ? 0.0f : expf(mm[i] - mx);
                        if (rescale != 1.0f) {
                            float* arow = acc + static_cast<std::size_t>(i) * output.cols;
                            for (int d = 0; d < head_width; ++d) arow[d] *= rescale;
                            ll[i] *= rescale;
                        }
                        float* erow = ex.data() + static_cast<std::size_t>(i) * KB;
                        const float* srow = sc.data() + static_cast<std::size_t>(i) * KB;
                        for (int j = 0; j < kcnt; ++j) erow[j] = srow[j] - mx;
                        nano_exp_inplace(erow, kcnt);
                        for (int j = 0; j < kcnt; ++j) ll[i] += erow[j];
                    }
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, cnt, head_width, kcnt, 1.0f,
                                ex.data(), KB, value.row(kb0) + offset, value.cols, 1.0f, acc, output.cols);
                    for (int i = 0; i < cnt; ++i) mm[i] = newm[i];
                }
                for (int i = 0; i < cnt; ++i) {
                    const float inverse = 1.0f / ll[i];
                    float* arow = acc + static_cast<std::size_t>(i) * output.cols;
                    for (int d = 0; d < head_width; ++d) arow[d] *= inverse;
                }
            }
        } else {
        // Each query attends to every frame. Blocking queries bounds the score workspace.
        for (int head = 0; head < attention_heads; ++head) {
            const int offset = head * head_width;
            for (int first = 0; first < input.rows; first += query_block) {
                const int count = std::min(query_block, input.rows - first);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, count, input.rows, head_width, scale,
                            query.row(first) + offset, query.cols, key.row(0) + offset, key.cols, 0.0f,
                            scores.data.data(), scores.cols);
                {
                    SubstageTimer timer(profile.enabled ? &profile.attn_softmax : nullptr);
                    for (int row = 0; row < count; ++row) {
                        softmax(scores.row(row), scores.cols);
                    }
                }
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, count, head_width, input.rows, 1.0f,
                            scores.data.data(), scores.cols, value.row(0) + offset, value.cols, 0.0f,
                            output.row(first) + offset, output.cols);
            }
        }
        }
    }
    SubstageTimer timer(profile.enabled ? &profile.attn_proj : nullptr);
    return project(model, output, prefix + ".linear_out");
}

Matrix convolution(const Model& model, const Matrix& input, const std::string& layer) {
#ifdef NANO_VULKAN
    {
        const std::string prefix = layer + ".conv";
        Matrix device_output;
        if (vulkan_convolution(input, model.get(layer + ".norm_conv.weight"),
                               model.get(prefix + ".pointwise_conv1.weight"),
                               model.get(prefix + ".pointwise_conv1.bias"),
                               model.get(prefix + ".depthwise_conv.weight"),
                               model.get(prefix + ".depthwise_conv.bias"),
                               model.get(prefix + ".batch_norm.running_mean"),
                               model.get(prefix + ".batch_norm.running_var"),
                               model.get(prefix + ".batch_norm.weight"),
                               model.get(prefix + ".batch_norm.bias"),
                               model.get(prefix + ".pointwise_conv2.weight"),
                               model.get(prefix + ".pointwise_conv2.bias"), device_output)) {
            return device_output;
        }
    }
#endif
#ifdef NANO_CUDA
    {
        const std::string prefix = layer + ".conv";
        Matrix device_output;
        if (cuda_convolution(input, model.get(layer + ".norm_conv.weight"),
                             model.get(prefix + ".pointwise_conv1.weight"),
                             model.get(prefix + ".pointwise_conv1.bias"),
                             model.get(prefix + ".depthwise_conv.weight"),
                             model.get(prefix + ".depthwise_conv.bias"),
                             model.get(prefix + ".batch_norm.running_mean"),
                             model.get(prefix + ".batch_norm.running_var"),
                             model.get(prefix + ".batch_norm.weight"),
                             model.get(prefix + ".batch_norm.bias"),
                             model.get(prefix + ".pointwise_conv2.weight"),
                             model.get(prefix + ".pointwise_conv2.bias"), device_output)) {
            return device_output;
        }
    }
#endif
    SubstageProfile& profile = substage_profile();
    Matrix normalized;
    Matrix gates;
    {
        SubstageTimer timer(profile.enabled ? &profile.conv_proj : nullptr);
        normalized = rms_norm(input, model.get(layer + ".norm_conv.weight"));
        const std::string prefix = layer + ".conv";
        gates = project(model, normalized, prefix + ".pointwise_conv1");
        for (int t = 0; t < gates.rows; ++t) {
            float* values = gates.row(t);
            nano_sigmoid_mul(values, values + input.cols, input.cols);
        }
    }
    const std::string prefix = layer + ".conv";

    const Tensor& weights = model.get(prefix + ".depthwise_conv.weight");
    const Tensor& bias = model.get(prefix + ".depthwise_conv.bias");
    const Tensor& mean = model.get(prefix + ".batch_norm.running_mean");
    const Tensor& variance = model.get(prefix + ".batch_norm.running_var");
    const Tensor& gain = model.get(prefix + ".batch_norm.weight");
    const Tensor& shift = model.get(prefix + ".batch_norm.bias");
    const int kernel = weights.shape[2];
    const int pad = (kernel - 1) / 2;
    std::vector<float> bn_scale(input.cols);
    for (int channel = 0; channel < input.cols; ++channel) {
        bn_scale[channel] = gain.data[channel] / std::sqrt(variance.data[channel] + batch_norm_epsilon);
    }

    // Tap-major weight layout so each tap processes a contiguous channel row.
    std::vector<float> tap_weights(static_cast<std::size_t>(kernel) * input.cols);
    for (int channel = 0; channel < input.cols; ++channel) {
        const float* filter = weights.data.data() + channel * kernel;
        for (int tap = 0; tap < kernel; ++tap) {
            tap_weights[static_cast<std::size_t>(tap) * input.cols + channel] = filter[tap];
        }
    }

    Matrix output(input.rows, input.cols);
    for (int t = 0; t < output.rows; ++t) {
        const int start = std::max(0, pad - t);
        const int end = std::min(kernel, output.rows - t + pad);
        float* values = output.row(t);
        for (int channel = 0; channel < output.cols; ++channel) {
            values[channel] = bias.data[channel] - mean.data[channel];
        }
        for (int tap = start; tap < end; ++tap) {
            const float* tap_row = gates.row(t + tap - pad);
            const float* tap_weight = tap_weights.data() + static_cast<std::size_t>(tap) * input.cols;
            for (int channel = 0; channel < output.cols; ++channel) {
                values[channel] += tap_row[channel] * tap_weight[channel];
            }
        }
        for (int channel = 0; channel < output.cols; ++channel) {
            values[channel] = values[channel] * bn_scale[channel] + shift.data[channel];
        }
    }
    nano_silu_inplace(output.data.data(), static_cast<int>(output.data.size()));
    {
        SubstageTimer timer(profile.enabled ? &profile.conv_proj : nullptr);
        return project(model, output, prefix + ".pointwise_conv2");
    }
}

} // namespace

#ifdef NANO_CUDA
bool run_resident_blocks(const Model& model, const Rotary& rotary, bool timing, Encoded& encoded,
                         Matrix* mel = nullptr, Matrix* early_boundary = nullptr,
                         EncoderRequest request = {}) {
    struct EncLayerTensors {
        const Tensor *ff1_norm,*ff1_gate,*ff1_up,*ff1_gateb,*ff1_upb,*ff1_down,*ff1_downb;
        const Tensor *att_norm,*att_q,*att_k,*att_v,*att_qn,*att_kn,*att_out,*att_outb;
        const Tensor *conv_norm,*pw1w,*pw1b,*dww,*dwb,*bnm,*bnv,*bnw,*bnb,*pw2w,*pw2b;
        const Tensor *ff2_norm,*ff2_gate,*ff2_up,*ff2_gateb,*ff2_upb,*ff2_down,*ff2_downb;
    };
    static EncLayerTensors cache[encoder_layers];
    static const Model* cache_owner = nullptr;
    if (cache_owner != &model) {
        cache_owner = &model;
        for (int index = 0; index < encoder_layers; ++index) {
            const std::string layer = "encoder.layers." + std::to_string(index);
            EncLayerTensors& T = cache[index];
            auto ff = [&](const char* module, const Tensor** norm, const Tensor** gate, const Tensor** up,
                          const Tensor** gateb, const Tensor** upb, const Tensor** down, const Tensor** downb) {
                const std::string prefix = layer + "." + module;
                *norm = &model.get(layer + ".norm_" + module + ".weight");
                *gate = &model.get(prefix + ".gate_proj.weight");
                *up = &model.get(prefix + ".up_proj.weight");
                *gateb = &model.get(prefix + ".gate_proj.bias");
                *upb = &model.get(prefix + ".up_proj.bias");
                *down = &model.get(prefix + ".down_proj.weight");
                *downb = &model.get(prefix + ".down_proj.bias");
            };
            ff("feed_forward1", &T.ff1_norm, &T.ff1_gate, &T.ff1_up, &T.ff1_gateb, &T.ff1_upb, &T.ff1_down, &T.ff1_downb);
            ff("feed_forward2", &T.ff2_norm, &T.ff2_gate, &T.ff2_up, &T.ff2_gateb, &T.ff2_upb, &T.ff2_down, &T.ff2_downb);
            const std::string aprefix = layer + ".self_attn";
            T.att_norm = &model.get(layer + ".norm_self_att.weight");
            T.att_q = &model.get(aprefix + ".linear_q.weight");
            T.att_k = &model.get(aprefix + ".linear_k.weight");
            T.att_v = &model.get(aprefix + ".linear_v.weight");
            T.att_qn = &model.get(aprefix + ".q_norm.weight");
            T.att_kn = &model.get(aprefix + ".k_norm.weight");
            T.att_out = &model.get(aprefix + ".linear_out.weight");
            T.att_outb = &model.get(aprefix + ".linear_out.bias");
            const std::string cprefix = layer + ".conv";
            T.conv_norm = &model.get(layer + ".norm_conv.weight");
            T.pw1w = &model.get(cprefix + ".pointwise_conv1.weight");
            T.pw1b = &model.get(cprefix + ".pointwise_conv1.bias");
            T.dww = &model.get(cprefix + ".depthwise_conv.weight");
            T.dwb = &model.get(cprefix + ".depthwise_conv.bias");
            T.bnm = &model.get(cprefix + ".batch_norm.running_mean");
            T.bnv = &model.get(cprefix + ".batch_norm.running_var");
            T.bnw = &model.get(cprefix + ".batch_norm.weight");
            T.bnb = &model.get(cprefix + ".batch_norm.bias");
            T.pw2w = &model.get(cprefix + ".pointwise_conv2.weight");
            T.pw2b = &model.get(cprefix + ".pointwise_conv2.bias");
        }
    }
    auto enc_ff = [&](const Tensor* norm, const Tensor* gate, const Tensor* up,
                      const Tensor* gateb, const Tensor* upb, const Tensor* down, const Tensor* downb) {
        return cuda_enc_feed_forward(*norm, *gate, *up, *gateb, *upb, *down, *downb, 0.5f);
    };
    auto enqueue = [&](int index) {
        const EncLayerTensors& T = cache[index];
        return enc_ff(T.ff1_norm, T.ff1_gate, T.ff1_up, T.ff1_gateb, T.ff1_upb, T.ff1_down, T.ff1_downb) &&
             cuda_enc_attention(*T.att_norm, *T.att_q, *T.att_k, *T.att_v, *T.att_qn, *T.att_kn,
                                *T.att_out, *T.att_outb, rotary.cosine, rotary.sine) &&
             cuda_enc_convolution(*T.conv_norm, *T.pw1w, *T.pw1b, *T.dww, *T.dwb,
                                  *T.bnm, *T.bnv, *T.bnw, *T.bnb, *T.pw2w, *T.pw2b) &&
             enc_ff(T.ff2_norm, T.ff2_gate, T.ff2_up, T.ff2_gateb, T.ff2_upb, T.ff2_down, T.ff2_downb);
    };
    bool ok = true;
    int index = 0;
    while (ok && index < encoder_layers) {
        ok = enqueue(index);
        if (ok && timing && index == ctc_layer) ok = cuda_enc_snapshot(encoded.ctc_state);
        // Supplied transcripts only consume the timing heads. Stop once
        // the last required snapshot or boundary score is available.
        if (ok && timing && request.alignment_only && request.ctc_only && index == ctc_layer) return true;
        if (ok && timing && !request.ctc_only && index == boundary_layer) {
#ifdef NANO_CUDA_FP32GEMM
            if (request.resident_boundary && mel && !early_boundary)
                ok = cuda_q8_boundary(model, encoded.mel_frames, encoded.boundary_logits, *mel);
#endif
            if (ok && !encoded.boundary_logits.rows) ok = cuda_enc_snapshot(encoded.boundary_state);
            if (ok && request.alignment_only) return true;
            if (ok && early_boundary) {
                static_assert(boundary_layer + 5 == encoder_layers - 1);
                struct Schedule { decltype(enqueue)& push; int& index; int done = 0; };
                Schedule work{enqueue, index};
                *early_boundary = compute_boundary_logits(model, *mel, encoded,
                    +[](void* opaque, int block) {
                        auto& w = *static_cast<Schedule*>(opaque);
                        if (block != w.done || block >= 4 || !w.push(++w.index))
                            throw std::runtime_error("CUDA overlap encoder enqueue failed");
                        ++w.done;
                    }, &work);
                if (work.done != 4) throw std::runtime_error("CUDA overlap requires four normalization blocks");
            }
        }
        ++index;
    }
    if (ok && cuda_enc_final_norm(encoded.output, model.get("encoder.final_norm.weight"),
                                  request.direct_decode ? &encoded.cuda_ticket : nullptr)) {
        return true;
    }
    encoded.ctc_state = Matrix();
    encoded.boundary_state = Matrix();
    encoded.output = Matrix();
    return false;
}
#endif

Encoded encode(const Model& model, const Matrix& mel, bool timing) {
    if (mel.rows <= 0 || mel.cols != mel_bins) {
        throw std::invalid_argument("encoder expects at least one frame with 128 mel bins");
    }

    SubstageProfile& profile = substage_profile();
    Matrix state;
    {
        SubstageTimer timer(profile.enabled ? &profile.pre : nullptr);
        state = pre_encode(model, mel);
    }
    const Rotary rotary(state.rows, state.cols / attention_heads);
    Encoded encoded;
#ifdef NANO_CUDA
    {
        static const bool device_enc = [] {
            const char* e = std::getenv("NANO_DEVICE_ENC");
            return !(e && e[0] == '0' && e[1] == '\0');
        }();
        if (device_enc && cuda_enc_load(state) && run_resident_blocks(model, rotary, timing, encoded)) {
            return encoded;
        }
    }
#endif
#ifdef NANO_VULKAN
    {
        static const bool resident_ffn = [] {
            const char* e = std::getenv("NANO_VULKAN_RESIDENT");
            return !(e && e[0] == '0' && e[1] == '\0');
        }();
        if (resident_ffn && vulkan_enc_load(state)) {
            Encoded vk_encoded;
            bool ok = true;
            for (int index = 0; ok && index < encoder_layers; ++index) {
                const std::string layer = "encoder.layers." + std::to_string(index);
                auto ff = [&](const char* module) {
                    const std::string prefix = layer + "." + module;
                    return vulkan_enc_feed_forward(
                        model.get(layer + ".norm_" + module + ".weight"),
                        model.get(prefix + ".gate_proj.weight"),
                        model.get(prefix + ".up_proj.weight"),
                        model.get(prefix + ".gate_proj.bias"),
                        model.get(prefix + ".up_proj.bias"),
                        model.get(prefix + ".down_proj.weight"),
                        model.get(prefix + ".down_proj.bias"), 0.5f);
                };
                ok = ff("feed_forward1");
                if (!ok) break;
                {
                    const std::string aprefix = layer + ".self_attn";
                    ok = vulkan_enc_attention(
                        model.get(layer + ".norm_self_att.weight"),
                        model.get(aprefix + ".linear_q.weight"),
                        model.get(aprefix + ".linear_k.weight"),
                        model.get(aprefix + ".linear_v.weight"),
                        model.get(aprefix + ".q_norm.weight"),
                        model.get(aprefix + ".k_norm.weight"),
                        model.get(aprefix + ".linear_out.weight"),
                        model.get(aprefix + ".linear_out.bias"),
                        rotary.cosine, rotary.sine);
                }
                if (!ok) break;
                {
                    const std::string cprefix = layer + ".conv";
                    ok = vulkan_enc_convolution(
                        model.get(layer + ".norm_conv.weight"),
                        model.get(cprefix + ".pointwise_conv1.weight"),
                        model.get(cprefix + ".pointwise_conv1.bias"),
                        model.get(cprefix + ".depthwise_conv.weight"),
                        model.get(cprefix + ".depthwise_conv.bias"),
                        model.get(cprefix + ".batch_norm.running_mean"),
                        model.get(cprefix + ".batch_norm.running_var"),
                        model.get(cprefix + ".batch_norm.weight"),
                        model.get(cprefix + ".batch_norm.bias"),
                        model.get(cprefix + ".pointwise_conv2.weight"),
                        model.get(cprefix + ".pointwise_conv2.bias"));
                }
                if (!ok) break;
                ok = ff("feed_forward2");
                if (ok && timing && index == ctc_layer) ok = vulkan_enc_snapshot(vk_encoded.ctc_state);
                if (ok && timing && index == boundary_layer) ok = vulkan_enc_snapshot(vk_encoded.boundary_state);
            }
            if (ok) {
                Matrix final_state;
                if (vulkan_enc_snapshot(final_state)) {
                    vk_encoded.output = rms_norm(final_state, model.get("encoder.final_norm.weight"));
                    return vk_encoded;
                }
            }
        }
    }
#endif
    for (int index = 0; index < encoder_layers; ++index) {
        const std::string layer = "encoder.layers." + std::to_string(index);
        {
            SubstageTimer timer(profile.enabled ? &profile.ff : nullptr);
            residual_add(state, feed_forward(model, state, layer, "feed_forward1"), 0.5f);
        }
        {
            SubstageTimer timer(profile.enabled ? &profile.attn : nullptr);
            residual_add(state, self_attention(model, state, layer, rotary));
        }
        {
            SubstageTimer timer(profile.enabled ? &profile.conv : nullptr);
            residual_add(state, convolution(model, state, layer));
        }
        {
            SubstageTimer timer(profile.enabled ? &profile.ff : nullptr);
            residual_add(state, feed_forward(model, state, layer, "feed_forward2"), 0.5f);
        }
        if (timing && index == ctc_layer) {
            encoded.ctc_state = state;
        }
        if (timing && index == boundary_layer) {
            encoded.boundary_state = state;
        }
    }
    encoded.output = rms_norm(state, model.get("encoder.final_norm.weight"));
    return encoded;
}

bool encode_pcm_device(const Model& model, const float* pcm, std::size_t pcm_n, bool timing,
                       Matrix& mel_out, Encoded& encoded, double* feature_s, Matrix* early_boundary, EncoderRequest request) {
#ifdef NANO_CUDA
    static const bool enabled = [] {
        const char* e = std::getenv("NANO_DEVICE_LOGMEL");
        const char* d = std::getenv("NANO_DEVICE_ENC");
        auto off = [](const char* v) { return v && v[0] == '0' && v[1] == '\0'; };
        return !off(e) && !off(d);
    }();
    if (!enabled || !pcm || pcm_n < 320) return false;
    try {
        const bool need_mel = timing && !request.resident_boundary && !request.ctc_only;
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
                need_mel ? &mel_out : nullptr, feature_s)) {
            return false;
        }
        encoded.mel_frames = static_cast<int>(pcm_n / 160);
        int t2 = encoded.mel_frames;
        for (int i = 0; i < 3; ++i) t2 = (t2 + 1) / 2;
        const int width_out = model.get("encoder.pre_encode.out.weight").shape[0];
        const Rotary rotary(t2, width_out / attention_heads);
        request.direct_decode = request.direct_decode && model.get("encoder.pre_encode.out.weight").packed() &&
            model.get("transf_decoder._decoder.embedding.token_embedding.weight").data.empty();
        return run_resident_blocks(model, rotary, timing, encoded, &mel_out, early_boundary, request);
    } catch (...) {
        if (early_boundary) throw;
        return false;
    }
#else
    (void)request; (void)model; (void)pcm; (void)pcm_n; (void)timing; (void)mel_out; (void)encoded; (void)feature_s; (void)early_boundary;
    return false;
#endif
}

} // namespace nano
