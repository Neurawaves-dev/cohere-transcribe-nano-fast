#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nano {
struct Matrix {
    int rows, cols;
    std::vector<float> data;
    Matrix(int rows = 0, int cols = 0);
    float* row(int i) { return data.data() + size_t(i) * cols; }
    const float* row(int i) const { return data.data() + size_t(i) * cols; }
};
struct Tensor {
    std::vector<int> shape;
    std::vector<float> data;
    bool resident = false;
#ifdef NANO_CUDA
    // Byte offset within the process-lifetime CUDA weight allocation.
    size_t q8_offset = 0, q8_elements = 0;
    bool column_tiles = false;
    bool packed() const { return q8_elements != 0; }
#endif
};
class Model {
public:
    explicit Model(const std::string& directory, const std::string& cuda_pack = {});
    const Tensor& get(const std::string& key) const;
private:
    std::unordered_map<std::string, Tensor> weights;
};
Matrix linear(const Matrix& x, const Tensor& weight, const Tensor* bias = nullptr);
bool panel_gate_up_silu(const Matrix& x, const Tensor& wg, const Tensor& wu,
                        const Tensor& bg, const Tensor& bu, Matrix& y);
#ifdef NANO_VULKAN
// Vulkan compute lane: SGEMM over cached device weights (see vulkan_gemm.cpp).
void configure_vulkan();
bool vulkan_linear(const Matrix& x, const Tensor& w, const Tensor* bias, Matrix& y);
// Merged int8 GEMV group (single submission, shared activation upload):
// one dispatch per segment, one fence wait total.
bool vulkan_gemv_multi(const Matrix& x,
                       const std::vector<std::pair<const Tensor*, const Tensor*>>& weights_biases,
                       const std::vector<Matrix*>& outs);
// Norm-folded multi GEMV (E42 analog): norm gains folded into quantized
// weights at cache fill; in-kernel RMS scale from the raw input.
bool vulkan_gemv_multi_norm(const Matrix& x, const Tensor& norm_w, float eps,
                            const std::vector<std::pair<const Tensor*, const Tensor*>>& weights_biases,
                            const std::vector<Matrix*>& outs);
// Fused single-query decode attention with device KV residency (C-D4).
bool vulkan_cross_upload(int layer, const Matrix& keys, const Matrix& values);
bool vulkan_kv_append(int layer, int pos, const Matrix& k, const Matrix& v);
bool vulkan_decode_attention(const Matrix& q, int layer, bool cross, int len,
                             int heads, int kv_heads, int hd, Matrix& out);
// Device-resident encoder FFN: norm -> gate/up GEMM -> fused bias+SiLU*mul ->
// down GEMM in one submission (single upload/download per FFN).
bool vulkan_feed_forward(const Matrix& input, const Tensor& norm_w, const Tensor& gate_w,
                         const Tensor& up_w, const Tensor& gate_bias, const Tensor& up_bias,
                         const Tensor& down_w, const Tensor& down_b, Matrix& output);
// Device-resident encoder convolution: norm -> pointwise1 -> fused
// bias+sigmoid-GLU -> depthwise+BN+SiLU -> pointwise2, one submission.
bool vulkan_convolution(const Matrix& input, const Tensor& norm_w, const Tensor& pw1_w,
                        const Tensor& pw1_b, const Tensor& dw_w, const Tensor& dw_b,
                        const Tensor& bn_mean, const Tensor& bn_var, const Tensor& bn_gain,
                        const Tensor& bn_shift, const Tensor& pw2_w, const Tensor& pw2_b,
                        Matrix& output);
// Device-resident encoder attention: norm -> QKV -> qk-norm+RoPE (K written
// transposed, Q pre-scaled) -> per-head scores GEMM -> row softmax -> AV ->
// output projection, one submission.
bool vulkan_attention(const Matrix& input, const Tensor& norm_w, const Tensor& qw,
                      const Tensor& kw, const Tensor& vw, const Tensor& qn_w, const Tensor& kn_w,
                      const Tensor& out_w, const Tensor& out_b, const Matrix& cos, const Matrix& sin,
                      Matrix& output);
// Resident encoder state: upload once, run FFNs on-device (residual applied
// in-kernel), snapshot/download on demand.
bool vulkan_enc_load(const Matrix& state);
bool vulkan_enc_snapshot(Matrix& out);
bool vulkan_enc_feed_forward(const Tensor& norm_w, const Tensor& gate_w, const Tensor& up_w,
                             const Tensor& gate_bias, const Tensor& up_bias,
                             const Tensor& down_w, const Tensor& down_b, float residual_scale);
// Resident attention/convolution: operate on enc_state in place (residual included).
bool vulkan_enc_attention(const Tensor& norm_w, const Tensor& qw, const Tensor& kw, const Tensor& vw,
                          const Tensor& qn_w, const Tensor& kn_w, const Tensor& out_w, const Tensor& out_b,
                          const Matrix& cos, const Matrix& sin);
bool vulkan_enc_convolution(const Tensor& norm_w, const Tensor& pw1_w, const Tensor& pw1_b,
                            const Tensor& dw_w, const Tensor& dw_b, const Tensor& bn_mean,
                            const Tensor& bn_var, const Tensor& bn_gain, const Tensor& bn_shift,
                            const Tensor& pw2_w, const Tensor& pw2_b);
#endif
#ifdef NANO_CUDA
#ifdef NANO_CUDA_FP32GEMM
// Expand Nano boundary head's five taps on device. No modification on miss.
bool cuda_boundary_conv5(const Matrix& input, const Tensor& weight, const Tensor& bias,
                         int dilation, Matrix& output, const Tensor* pw = nullptr,
                         const Tensor* pw_bias = nullptr, Matrix* verify_hidden = nullptr);
#endif
// Device-resident encoder feed-forward: norm -> fused gate/up GEMM ->
// SiLU -> down GEMM with a single host round-trip per module.
// Returns false when the CUDA backend is unavailable or shapes mismatch.
bool cuda_feed_forward(const Matrix& input, const Tensor& norm_w, const Tensor& gate_w,
                       const Tensor& up_w, const Tensor& gate_bias, const Tensor& up_bias,
                       const Tensor& down_w, const Tensor& down_b, Matrix& output);
// Device-resident encoder attention: norm -> QKV -> QK norm/RoPE ->
// scores -> softmax -> output projection. One host round-trip per module.
bool cuda_attention(const Matrix& input, const Tensor& norm_w, const Tensor& qw,
                    const Tensor& kw, const Tensor& vw, const Tensor& qn_w, const Tensor& kn_w,
                    const Tensor& out_w, const Tensor& out_b, const Matrix& cos, const Matrix& sin,
                    Matrix& output);
// Device-resident decoder continuation: KV caches uploaded once,
// every token step runs on device, only token IDs cross to host.
struct DevKvRef {
    const Matrix* k;
    const Matrix* v;
};
// Transfer one contiguous slice. A nonzero matrix count publishes the
// completed allocation after the final slice and full schema validation.
void cuda_upload_q8(const int8_t* bytes, size_t size, size_t offset, size_t total, size_t matrices);
void cuda_decode_q8(const Model& model, const Matrix& encoder, const std::vector<int>& prompt,
                    int limit, int eos, std::vector<int>& generated, uint64_t ticket);
bool cuda_decode_continue(const Model& model, const std::vector<DevKvRef>& self_kv,
                          const std::vector<DevKvRef>& cross_kv, const Matrix& cos_all,
                          const Matrix& sin_all, int heads, int kv_heads, int dim, float eps,
                          int initial_pos, int first_token, int max_steps, int eos_id,
                          std::vector<int>& generated_out);
// Device-resident subsampling frontend (mel conv -> depthwise stages ->
// projections -> channel-major flatten -> output projection).
bool cuda_pre_encode(const Matrix& mel, const Tensor& conv0_w, const Tensor& conv0_b,
                     const Tensor& sd1_w, const Tensor& sd1_b, const Tensor& proj3_w,
                     const Tensor& proj3_b, const Tensor& sd2_w, const Tensor& sd2_b,
                     const Tensor& proj6_w, const Tensor& proj6_b, const Tensor& out_w,
                     const Tensor& out_b, Matrix& output);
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
// Device-resident encoder convolution module: norm -> pointwise1 ->
// sigmoid GLU -> depthwise+BN+SiLU -> pointwise2.
bool cuda_convolution(const Matrix& input, const Tensor& norm_w, const Tensor& pw1_w,
                      const Tensor& pw1_b, const Tensor& dw_w, const Tensor& dw_b,
                      const Tensor& bn_mean, const Tensor& bn_var, const Tensor& bn_gain,
                      const Tensor& bn_shift, const Tensor& pw2_w, const Tensor& pw2_b,
                      Matrix& output);
// Device-resident encoder blocks: activation stays on device across all
// subfunctions of a chunk (one H2D load, one D2H store; snapshots copy out).
bool cuda_enc_load(const Matrix& input);
bool cuda_enc_feed_forward(const Tensor& norm_w, const Tensor& gate_w,
                           const Tensor& up_w, const Tensor& gate_bias, const Tensor& up_bias,
                           const Tensor& down_w, const Tensor& down_b, float residual_scale);
bool cuda_enc_attention(const Tensor& norm_w, const Tensor& qw,
                        const Tensor& kw, const Tensor& vw, const Tensor& qn_w, const Tensor& kn_w,
                        const Tensor& out_w, const Tensor& out_b, const Matrix& cos, const Matrix& sin);
bool cuda_enc_convolution(const Tensor& norm_w, const Tensor& pw1_w,
                          const Tensor& pw1_b, const Tensor& dw_w, const Tensor& dw_b,
                          const Tensor& bn_mean, const Tensor& bn_var, const Tensor& bn_gain,
                          const Tensor& bn_shift, const Tensor& pw2_w, const Tensor& pw2_b);
bool cuda_enc_snapshot(Matrix& output);
#ifdef NANO_CUDA_FP32GEMM
bool cuda_q8_boundary_enabled();
bool cuda_q8_boundary(const Model& model, int frames, Matrix& logits, Matrix& mel_on_miss);
#endif
bool cuda_enc_final_norm(Matrix& output, const Tensor& norm_w, uint64_t* ticket = nullptr);
#endif
struct Encoded {
    Matrix output, ctc_state, boundary_state, boundary_logits;
    // Only immediate CUDA Q8 decode consumes this single-use handle instead of output.
    uint64_t cuda_ticket = 0;
    // Keep the exact 10 ms length even when no host mel matrix is needed.
    int mel_frames = 0;
};
struct AlignmentChunk { Matrix mel; Encoded encoded; };
struct Word { std::string text; double start, end; };
std::vector<Word> align_chunks(const Model&, const std::vector<AlignmentChunk>&,
                              const std::string& model_dir, const std::string& text,
                              const std::string& language, bool refine, std::string* alignment_error = nullptr);
std::vector<float> read_audio(const std::string& path);
Matrix features(const Model&, const std::vector<float>& pcm);
Encoded encode(const Model&, const Matrix& mel, bool timing);
struct EncoderRequest {
    bool direct_decode = false;
    bool alignment_only = false;
    bool ctc_only = false;
    bool resident_boundary = false;
};
// Device-resident log-mel and encoder. Return false to use features() + encode().
bool encode_pcm_device(const Model&, const float* pcm, std::size_t pcm_n, bool timing,
                       Matrix& mel_out, Encoded& encoded, double* feature_s, Matrix* early_boundary = nullptr,
                       EncoderRequest request = {});
// Hook is called immediately before each host-only normalization.
using BoundaryBeforeNorm = void (*)(void*, int);
Matrix compute_boundary_logits(const Model&, const Matrix&, const Encoded&,
                               BoundaryBeforeNorm = nullptr, void* context = nullptr);
std::string decode(const Model&, const Matrix& encoder, const std::string& model_dir,
                   const std::string& language, const std::string& mode, int max_new_tokens,
                   uint64_t cuda_ticket = 0);
std::vector<Word> align(const Model&, const Matrix& mel, const Encoded&,
                        const std::string& model_dir, const std::string& text,
                        const std::string& language, bool refine, std::string* alignment_error = nullptr,
                        const Matrix* early_boundary = nullptr);
}
