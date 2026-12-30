#ifdef NANO_CPU_GROUPED_Q8
#include "grouped_q8.hpp"
#endif
#include "nano.hpp"
#include "exp_vec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace nano {
namespace {

using Json = nlohmann::json;

const std::string decoder_prefix = "transf_decoder._decoder";
constexpr std::string_view space_marker = "\xe2\x96\x81";
constexpr std::string_view replacement_character = "\xef\xbf\xbd";

Json load_json(const std::filesystem::path& path) {
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("Cannot open " + path.string());
    }
    return Json::parse(file);
}

struct DecoderConfig {
    int width;
    int layers;
    int heads;
    int kv_heads;
    int head_dim;
    int max_positions;
    float eps;
    double rope_theta;

    explicit DecoderConfig(const Json& config)
        : width(config.at("hidden_size")), layers(config.at("num_hidden_layers")),
          heads(config.at("num_attention_heads")), kv_heads(config.at("num_key_value_heads")),
          head_dim(config.at("head_dim")), max_positions(config.at("max_position_embeddings")),
          eps(config.at("rms_norm_eps")), rope_theta(config.at("rope_parameters").at("rope_theta")) {
        if (layers <= 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0 || head_dim <= 0 ||
            head_dim % 2 != 0 || width <= 0 || width / heads != head_dim || width % heads != 0 ||
            max_positions <= 0 || eps <= 0.0f || rope_theta <= 0.0) {
            throw std::runtime_error("Invalid Nano decoder configuration");
        }
    }
};

struct Token {
    std::string text;
    bool special = false;
};

std::vector<Token> load_tokens(const Json& tokenizer, int vocab_size) {
    std::vector<Token> tokens(vocab_size);
    for (const auto& [piece, id] : tokenizer.at("model").at("vocab").items()) {
        tokens.at(id.get<int>()).text = piece;
    }
    for (const auto& entry : tokenizer.at("added_tokens")) {
        tokens.at(entry.at("id").get<int>()) = {entry.at("content"), entry.at("special")};
    }
    return tokens;
}

struct DecoderAssets {
    DecoderConfig config;
    Json generation;
    Json processor;
    std::vector<Token> vocab;

    DecoderAssets(DecoderConfig config_in, Json generation_in, Json processor_in,
                  std::vector<Token> vocab_in)
        : config(std::move(config_in)), generation(std::move(generation_in)),
          processor(std::move(processor_in)), vocab(std::move(vocab_in)) {}
};

std::shared_ptr<const DecoderAssets> load_decoder_assets(const std::string& model_dir) {
    static std::mutex lock;
    static std::string cached_dir;
    static std::shared_ptr<const DecoderAssets> cached_assets;
    const std::lock_guard guard(lock);
    if (!cached_assets || model_dir != cached_dir) {
        const std::filesystem::path directory(model_dir);
        const auto model_config = load_json(directory / "config.json");
        const auto& decoder_config = model_config.at("decoder_config");
        auto assets = std::make_shared<DecoderAssets>(
            DecoderConfig(decoder_config), load_json(directory / "generation_config.json"),
            load_json(directory / "processor_config.json"),
            load_tokens(load_json(directory / "tokenizer.json"),
                        decoder_config.at("vocab_size").get<int>()));
        cached_dir = model_dir;
        cached_assets = std::move(assets);
    }
    return cached_assets;
}

std::vector<int> make_prompt(const Json& processor, const std::vector<Token>& vocab,
                             std::string language, std::string mode) {
    const auto& language_slot = processor.at("prompt_slots").at("language");
    const auto& mode_slot = processor.at("prompt_slots").at("transcript_mode");
    if (language.empty() || language == "auto") {
        language = language_slot.at("auto");
    } else if (const auto& values = language_slot.at("values");
               std::find(values.begin(), values.end(), language) == values.end()) {
        throw std::runtime_error("Unsupported Nano transcription language: " + language);
    }
    if (mode.empty()) {
        mode = mode_slot.at("default");
    }
    const auto& modes = mode_slot.at("values");
    if (std::find(modes.begin(), modes.end(), mode) == modes.end()) {
        throw std::runtime_error("Unsupported Nano transcript mode: " + mode);
    }

    std::vector<int> prompt;
    for (const auto& item : processor.at("prompt_template")) {
        auto piece = item.get<std::string>();
        if (piece == "<|{language}|>") {
            piece = "<|" + language + "|>";
        } else if (piece == "<|{transcript_mode}|>") {
            piece = "<|" + mode + "|>";
        }
        const auto token = std::find_if(vocab.begin(), vocab.end(), [&piece](const Token& entry) {
            return entry.text == piece;
        });
        if (token == vocab.end()) {
            throw std::runtime_error("Missing Nano prompt token: " + piece);
        }
        prompt.push_back(static_cast<int>(token - vocab.begin()));
    }
    if (prompt.empty()) {
        throw std::runtime_error("Empty Nano prompt template");
    }
    return prompt;
}

bool valid_utf8(std::string_view text) {
    size_t offset = 0;
    while (offset < text.size()) {
        const unsigned char first = text[offset++];
        if (first < 0x80) {
            continue;
        }
        const int count = first < 0xe0 ? 1 : first < 0xf0 ? 2 : 3;
        if (first < 0xc2 || first > 0xf4 || text.size() - offset < static_cast<size_t>(count)) {
            return false;
        }
        // Restrict the second byte of each boundary lead to Unicode scalar values.
        const unsigned char second = text[offset];
        if ((first == 0xe0 && second < 0xa0) || (first == 0xed && second > 0x9f) ||
            (first == 0xf0 && second < 0x90) || (first == 0xf4 && second > 0x8f)) {
            return false;
        }
        for (int i = 0; i < count; ++i) {
            if ((static_cast<unsigned char>(text[offset++]) & 0xc0) != 0x80) {
                return false;
            }
        }
    }
    return true;
}

std::string strip_whitespace(const std::string& text) {
    size_t first = text.size();
    size_t last = first;
    for (size_t end = 0; end < text.size();) {
        const size_t start = end;
        const unsigned char lead = text[end++];
        unsigned int codepoint = lead;
        if (lead >= 0xc0) {
            const int tails = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
            codepoint = lead & (0x7f >> (tails + 1));
            for (int i = 0; i < tails; ++i) {
                codepoint = (codepoint << 6) | (static_cast<unsigned char>(text[end++]) & 0x3f);
            }
        }
        // Match the processor's Python str.strip() after tokenizer decoding.
        const bool space = (codepoint >= 0x09 && codepoint <= 0x0d) ||
                           (codepoint >= 0x1c && codepoint <= 0x20) || codepoint == 0x85 ||
                           codepoint == 0xa0 || codepoint == 0x1680 ||
                           (codepoint >= 0x2000 && codepoint <= 0x200a) || codepoint == 0x2028 ||
                           codepoint == 0x2029 || codepoint == 0x202f || codepoint == 0x205f ||
                           codepoint == 0x3000;
        if (!space) {
            first = std::min(first, start);
            last = end;
        }
    }
    return text.substr(first, last - first);
}

std::string detokenize(const std::vector<int>& generated, const std::vector<Token>& vocab) {
    std::string text;
    std::string bytes;
    const auto flush_bytes = [&]() {
        if (valid_utf8(bytes)) {
            text += bytes;
        } else {
            for (size_t i = 0; i < bytes.size(); ++i) {
                text += replacement_character;
            }
        }
        bytes.clear();
    };
    constexpr std::string_view hex = "0123456789ABCDEF";
    for (const int id : generated) {
        const auto& token = vocab[id];
        if (token.special) {
            continue;
        }
        const auto& piece = token.text;
        if (piece.size() == 6 && piece.compare(0, 3, "<0x") == 0 && piece.back() == '>') {
            const auto hi = hex.find(piece[3]);
            const auto lo = hex.find(piece[4]);
            if (hi != hex.npos && lo != hex.npos) {
                bytes.push_back(static_cast<char>(16 * hi + lo));
                continue;
            }
        }
        flush_bytes();
        size_t start = 0;
        for (size_t pos = piece.find(space_marker); pos != piece.npos;
             pos = piece.find(space_marker, start)) {
            text.append(piece, start, pos - start);
            text.push_back(' ');
            start = pos + space_marker.size();
        }
        text.append(piece, start, piece.npos);
    }
    flush_bytes();

    return strip_whitespace(text);
}

void rms_normalize(Matrix& x, const Tensor& weight, int dim, float eps) {
    if (dim <= 0 || x.cols % dim != 0 || weight.shape.size() != 1 || weight.shape[0] != dim) {
        throw std::runtime_error("Nano decoder normalization shape mismatch");
    }
    for (size_t offset = 0; offset < x.data.size(); offset += dim) {
        float* values = x.data.data() + offset;
        float squares = 0.0f;
#ifdef _OPENMP
#pragma omp simd reduction(+ : squares)
#endif
        for (int i = 0; i < dim; ++i) {
            squares += values[i] * values[i];
        }
        const float scale = 1.0f / std::sqrt(squares / dim + eps);
        for (int i = 0; i < dim; ++i) {
            values[i] = (values[i] * scale) * weight.data[i];
        }
    }
}

void apply_rope(Matrix& x, const Matrix& cos, const Matrix& sin) {
    const int half = cos.cols;
    for (int time = 0; time < x.rows; ++time) {
        for (int offset = 0; offset < x.cols; offset += 2 * half) {
            float* head = x.row(time) + offset;
            for (int i = 0; i < half; ++i) {
                const float left = head[i];
                const float right = head[i + half];
                head[i] = left * cos.row(time)[i] - right * sin.row(time)[i];
                head[i + half] = right * cos.row(time)[i] + left * sin.row(time)[i];
            }
        }
    }
}

Matrix attention(const Matrix& query, const Matrix& keys, const Matrix& values,
                 const DecoderConfig& config, int key_heads, int past) {
    const int dim = config.head_dim;
    const int group_size = config.heads / key_heads;
    const int key_width = key_heads * dim;
    if (query.cols != config.width || keys.cols != key_width || values.cols != key_width ||
        values.rows != keys.rows || keys.rows == 0 || (past >= 0 && past + query.rows > keys.rows)) {
        throw std::runtime_error("Nano decoder attention shape mismatch");
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    Matrix output(query.rows, query.cols);
    std::vector<float> scores(keys.rows);
    for (int time = 0; time < query.rows; ++time) {
        // A negative past selects encoder memory and has no causal mask.
        const int length = past < 0 ? keys.rows : past + time + 1;
        for (int head = 0; head < config.heads; ++head) {
            const int key_offset = (head / group_size) * dim;
            const float* q = query.row(time) + head * dim;
            float largest = -std::numeric_limits<float>::infinity();
            for (int t = 0; t < length; ++t) {
                const float* k = keys.row(t) + key_offset;
                float dot = 0.0f;
#ifdef _OPENMP
#pragma omp simd reduction(+ : dot)
#endif
                for (int i = 0; i < dim; ++i) {
                    dot += q[i] * k[i];
                }
                scores[t] = dot * scale;
                largest = std::max(largest, scores[t]);
            }
            for (int t = 0; t < length; ++t) scores[t] -= largest;
            nano_exp_inplace(scores.data(), length);
            float sum = 0.0f;
            for (int t = 0; t < length; ++t) sum += scores[t];
            float* out = output.row(time) + head * dim;
            for (int t = 0; t < length; ++t) {
                const float* v = values.row(t) + key_offset;
                const float probability = scores[t] / sum;
                for (int i = 0; i < dim; ++i) {
                    out[i] += probability * v[i];
                }
            }
        }
    }
    return output;
}

void add_residual(Matrix& x, const Matrix& update) {
    if (x.rows != update.rows || x.cols != update.cols) {
        throw std::runtime_error("Nano decoder residual shape mismatch");
    }
    for (size_t i = 0; i < x.data.size(); ++i) {
        x.data[i] += update.data[i];
    }
}

struct LayerCache {
    Matrix self_keys;
    Matrix self_values;
    Matrix cross_keys;
    Matrix cross_values;
};

class Decoder {
public:
    Decoder(const Model& model, const DecoderConfig& config, const Matrix& encoder, int capacity)
        : model_(model), config_(config),
          embedding_(model.get(decoder_prefix + ".embedding.token_embedding.weight")),
          inverse_frequencies_(config.head_dim / 2) {
        if (embedding_.shape.size() != 2 || embedding_.shape[0] <= 0 || embedding_.shape[1] != config_.width) {
            throw std::runtime_error("Nano decoder embedding shape mismatch");
        }
        for (int i = 0; i < config_.head_dim / 2; ++i) {
            inverse_frequencies_[i] = 1.0 / std::pow(config_.rope_theta, 2.0 * i / config_.head_dim);
        }

        const auto memory = linear(encoder, model_.get(decoder_prefix + ".encoder_bridge.weight"));
        const int self_width = config_.kv_heads * config_.head_dim;
        for (int layer = 0; layer < config_.layers; ++layer) {
            const auto cross = decoder_prefix + ".layers." + std::to_string(layer) + ".cross_attention";
            auto keys = linear(memory, model_.get(cross + ".k_proj.weight"));
            rms_normalize(keys, model_.get(cross + ".k_norm.weight"), config_.head_dim, config_.eps);
            caches_.push_back({Matrix(capacity, self_width), Matrix(capacity, self_width), std::move(keys),
                               linear(memory, model_.get(cross + ".v_proj.weight"))});
#ifdef NANO_VULKAN
            vulkan_cross_upload(layer, caches_.back().cross_keys, caches_.back().cross_values);
#endif
        }
    }

#ifdef NANO_CUDA
    std::vector<DevKvRef> self_kv_refs() const {
        std::vector<DevKvRef> out;
        for (const auto& cache : caches_) out.push_back({&cache.self_keys, &cache.self_values});
        return out;
    }

    std::vector<DevKvRef> cross_kv_refs() const {
        std::vector<DevKvRef> out;
        for (const auto& cache : caches_) out.push_back({&cache.cross_keys, &cache.cross_values});
        return out;
    }

    const std::vector<double>& inverse_frequencies() const { return inverse_frequencies_; }
#endif

    int step(const std::vector<int>& ids) {
        const int rows = static_cast<int>(ids.size());
        Matrix x(rows, config_.width);
        Matrix cos(rows, config_.head_dim / 2);
        Matrix sin(rows, config_.head_dim / 2);
        for (int t = 0; t < rows; ++t) {
            std::copy_n(embedding_.data.data() + static_cast<size_t>(ids[t]) * x.cols, x.cols, x.row(t));
            for (int i = 0; i < cos.cols; ++i) {
                const auto angle = (position_ + t) * inverse_frequencies_[i];
                cos.row(t)[i] = static_cast<float>(std::cos(angle));
                sin.row(t)[i] = static_cast<float>(std::sin(angle));
            }
        }
        for (int layer = 0; layer < config_.layers; ++layer) {
            auto& cache = caches_[layer];
            const auto path = decoder_prefix + ".layers." + std::to_string(layer);
            const auto self = path + ".self_attention";
            const auto cross = path + ".cross_attention";

            auto h = x;
            rms_normalize(h, model_.get(path + ".self_norm.weight"), h.cols, config_.eps);
            Matrix q, k, v;
            bool merged_qkv = false;
#ifdef NANO_CPU_GROUPED_Q8
            if (h.rows == 1 && cpu_grouped_q8_enabled()) {
                merged_qkv = cpu_grouped_q8(h, {
                    {model_.get(self + ".q_proj.weight"), q},
                    {model_.get(self + ".k_proj.weight"), k},
                    {model_.get(self + ".v_proj.weight"), v}});
            }
#endif
#ifdef NANO_VULKAN
            {
                static const bool gemv_multi_on = [] {
                    const char* e = std::getenv("NANO_VULKAN_GEMV_MULTI");
                    return !(e && e[0] == '0' && e[1] == '\0');
                }();
                static const bool fold_on = [] {
                    const char* e = std::getenv("NANO_VULKAN_GEMV_FOLD");
                    return !(e && e[0] == '0' && e[1] == '\0');
                }();
                if (fold_on && x.rows == 1) {
                    merged_qkv = vulkan_gemv_multi_norm(x, model_.get(path + ".self_norm.weight"), config_.eps,
                        {{&model_.get(self + ".q_proj.weight"), nullptr},
                         {&model_.get(self + ".k_proj.weight"), nullptr},
                         {&model_.get(self + ".v_proj.weight"), nullptr}},
                        {&q, &k, &v});
                }
                if (!merged_qkv && gemv_multi_on && h.rows == 1) {
                    merged_qkv = vulkan_gemv_multi(h,
                        {{&model_.get(self + ".q_proj.weight"), nullptr},
                         {&model_.get(self + ".k_proj.weight"), nullptr},
                         {&model_.get(self + ".v_proj.weight"), nullptr}},
                        {&q, &k, &v});
                }
            }
#endif
            if (!merged_qkv) {
                q = linear(h, model_.get(self + ".q_proj.weight"));
                k = linear(h, model_.get(self + ".k_proj.weight"));
                v = linear(h, model_.get(self + ".v_proj.weight"));
            }
            rms_normalize(q, model_.get(self + ".q_norm.weight"), config_.head_dim, config_.eps);
            rms_normalize(k, model_.get(self + ".k_norm.weight"), config_.head_dim, config_.eps);
            apply_rope(q, cos, sin);
            apply_rope(k, cos, sin);
            if (k.cols != cache.self_keys.cols || v.cols != cache.self_values.cols ||
                position_ + rows > cache.self_keys.rows) {
                throw std::runtime_error("Nano decoder KV cache shape mismatch");
            }
            std::copy(k.data.begin(), k.data.end(), cache.self_keys.row(position_));
            std::copy(v.data.begin(), v.data.end(), cache.self_values.row(position_));
#ifdef NANO_VULKAN
            vulkan_kv_append(layer, position_, k, v);
#endif
            Matrix self_output;
            bool fused_self = false;
#ifdef NANO_VULKAN
            {
                static const bool dec_attn_on = [] {
                    const char* e = std::getenv("NANO_VULKAN_DECODE_ATTN");
                    return e && e[0] == '1' && e[1] == '\0';  // opt-in: v1 measured slower (Entry 142)
                }();
                if (dec_attn_on && q.rows == 1) {
                    fused_self = vulkan_decode_attention(
                        q, layer, false, position_ + 1, config_.heads, config_.kv_heads, config_.head_dim, self_output);
                }
            }
#endif
            if (!fused_self) {
                self_output = attention(q, cache.self_keys, cache.self_values, config_,
                                        config_.kv_heads, position_);
            }
            add_residual(x, linear(self_output, model_.get(self + ".o_proj.weight")));

            bool folded_q = false;
#ifdef NANO_VULKAN
            {
                static const bool fold_on = [] {
                    const char* e = std::getenv("NANO_VULKAN_GEMV_FOLD");
                    return !(e && e[0] == '0' && e[1] == '\0');
                }();
                if (fold_on && x.rows == 1) {
                    folded_q = vulkan_gemv_multi_norm(x, model_.get(path + ".cross_norm.weight"), config_.eps,
                        {{&model_.get(cross + ".q_proj.weight"), nullptr}}, {&q});
                }
            }
#endif
            if (!folded_q) {
                h = x;
                rms_normalize(h, model_.get(path + ".cross_norm.weight"), h.cols, config_.eps);
                q = linear(h, model_.get(cross + ".q_proj.weight"));
            }
            rms_normalize(q, model_.get(cross + ".q_norm.weight"), config_.head_dim, config_.eps);
            Matrix cross_output;
            bool fused_cross = false;
#ifdef NANO_VULKAN
            {
                static const bool dec_attn_on = [] {
                    const char* e = std::getenv("NANO_VULKAN_DECODE_ATTN");
                    return e && e[0] == '1' && e[1] == '\0';  // opt-in: v1 measured slower (Entry 142)
                }();
                if (dec_attn_on && q.rows == 1) {
                    fused_cross = vulkan_decode_attention(
                        q, layer, true, cache.cross_keys.rows, config_.heads, config_.heads, config_.head_dim, cross_output);
                }
            }
#endif
            if (!fused_cross) {
                cross_output = attention(q, cache.cross_keys, cache.cross_values, config_, config_.heads, -1);
            }
            add_residual(x, linear(cross_output, model_.get(cross + ".o_proj.weight")));

            h = x;
            rms_normalize(h, model_.get(path + ".ffn_norm.weight"), h.cols, config_.eps);
            Matrix gate, up;
            bool merged_gu = false;
#ifdef NANO_CPU_GROUPED_Q8
            if (h.rows == 1 && cpu_grouped_q8_enabled()) {
                merged_gu = cpu_grouped_q8(h, {
                    {model_.get(path + ".ffn.gate_proj.weight"), gate},
                    {model_.get(path + ".ffn.up_proj.weight"), up}});
            }
#endif
#ifdef NANO_VULKAN
            {
                static const bool gemv_multi_on = [] {
                    const char* e = std::getenv("NANO_VULKAN_GEMV_MULTI");
                    return !(e && e[0] == '0' && e[1] == '\0');
                }();
                static const bool fold_on = [] {
                    const char* e = std::getenv("NANO_VULKAN_GEMV_FOLD");
                    return !(e && e[0] == '0' && e[1] == '\0');
                }();
                if (fold_on && x.rows == 1) {
                    merged_gu = vulkan_gemv_multi_norm(x, model_.get(path + ".ffn_norm.weight"), config_.eps,
                        {{&model_.get(path + ".ffn.gate_proj.weight"), nullptr},
                         {&model_.get(path + ".ffn.up_proj.weight"), nullptr}},
                        {&gate, &up});
                }
                if (!merged_gu && gemv_multi_on && h.rows == 1) {
                    merged_gu = vulkan_gemv_multi(h,
                        {{&model_.get(path + ".ffn.gate_proj.weight"), nullptr},
                         {&model_.get(path + ".ffn.up_proj.weight"), nullptr}},
                        {&gate, &up});
                }
            }
#endif
            if (!merged_gu) {
                gate = linear(h, model_.get(path + ".ffn.gate_proj.weight"));
                up = linear(h, model_.get(path + ".ffn.up_proj.weight"));
            }
            if (gate.cols != up.cols) {
                throw std::runtime_error("Nano decoder SwiGLU shape mismatch");
            }
            nano_silu_mul(gate.data.data(), up.data.data(), static_cast<int>(gate.data.size()));
            add_residual(x, linear(gate, model_.get(path + ".ffn.down_proj.weight")));
        }
        position_ += rows;
        Matrix last(1, x.cols);
        std::copy_n(x.row(rows - 1), x.cols, last.row(0));
        rms_normalize(last, model_.get(decoder_prefix + ".final_norm.weight"), last.cols, config_.eps);
        const auto logits = linear(last, embedding_);
        return static_cast<int>(std::max_element(logits.data.begin(), logits.data.end()) - logits.data.begin());
    }

private:
    const Model& model_;
    const DecoderConfig& config_;
    const Tensor& embedding_;
    std::vector<double> inverse_frequencies_;
    std::vector<LayerCache> caches_;
    int position_ = 0;
};

}  // namespace

std::string decode(const Model& model, const Matrix& encoder, const std::string& model_dir,
                   const std::string& language, const std::string& mode, int max_new_tokens, uint64_t cuda_ticket) {
#ifndef NANO_CUDA
    (void)cuda_ticket;
#endif
    const auto assets = load_decoder_assets(model_dir);
    const auto& config = assets->config;
    const auto& generation = assets->generation;
    const auto& processor = assets->processor;
    const auto& embedding = model.get(decoder_prefix + ".embedding.token_embedding.weight");
    const auto& vocab = assets->vocab;
    if (embedding.shape.empty() || static_cast<size_t>(embedding.shape[0]) != vocab.size()) {
        throw std::runtime_error("Nano decoder vocabulary and embedding size mismatch");
    }
    const auto prompt = make_prompt(processor, vocab, language, mode);
    const int prompt_length = static_cast<int>(prompt.size());
    const int eos = generation.at("eos_token_id");
    const int max_length = std::min(config.max_positions, generation.at("max_length").get<int>());
    int limit = max_length - prompt_length;
    if (max_new_tokens > 0) {
        limit = std::min(limit, max_new_tokens);
    }
    if (limit <= 0) {
        return {};
    }

#ifdef NANO_CUDA
    if (embedding.packed() && embedding.data.empty()) {
        auto generated = prompt;
        cuda_decode_q8(model, encoder, prompt, limit, eos, generated, cuda_ticket);
        return detokenize(generated, vocab);
    }
#endif
    Decoder decoder(model, config, encoder, prompt_length + limit - 1);
    auto generated = prompt;
    int next = decoder.step(prompt);
#ifdef NANO_CUDA
    if (next != eos) {
        const int total_positions = prompt_length + limit;
        Matrix cos_all(total_positions, config.head_dim / 2);
        Matrix sin_all(total_positions, config.head_dim / 2);
        for (int j = 0; j < config.head_dim / 2; ++j) {
            const double inv = decoder.inverse_frequencies()[j];
            for (int t = 0; t < total_positions; ++t) {
                const double angle = t * inv;
                cos_all.row(t)[j] = static_cast<float>(std::cos(angle));
                sin_all.row(t)[j] = static_cast<float>(std::sin(angle));
            }
        }
        std::vector<int> cont;
        if (cuda_decode_continue(model, decoder.self_kv_refs(), decoder.cross_kv_refs(), cos_all,
                                 sin_all, config.heads, config.kv_heads, config.head_dim,
                                 config.eps, prompt_length, next, limit - 1, eos, cont)) {
            generated.push_back(next);
            generated.insert(generated.end(), cont.begin(), cont.end());
            return detokenize(generated, vocab);
        }
    }
#endif
    for (int i = 0; i < limit && next != eos; ++i) {
        generated.push_back(next);
        if (i + 1 < limit) {
            next = decoder.step({next});
        }
    }
    return detokenize(generated, vocab);
}

}  // namespace nano
