#include "nano.hpp"
#include "alignment_tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#if defined(NANO_CUDA_FP32GEMM) && defined(__GLIBC__) && defined(__x86_64__) && !defined(__FAST_MATH__)
#if __GLIBC_PREREQ(2, 42)
#include <cfenv>
#include <xmmintrin.h>
#define NANO_BOUNDARY_ERF_SCREEN 1
#endif
#endif
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string_view>

namespace nano {
#if defined(NANO_CUDA) && defined(NANO_CUDA_FP32GEMM)
bool cuda_q8_boundary_enabled() {
#ifdef NANO_BOUNDARY_ERF_SCREEN
    auto on = [](const char* name) {
        const char* env = std::getenv(name);
        return env && std::strcmp(env, "1") == 0;
    };
    return on("NANO_CUDA_Q8_BOUNDARY") && on("NANO_CUDA_BOUNDARY_CHAIN") &&
           on("NANO_CUDA_BOUNDARY_PATCHES") && std::fegetround() == FE_TONEAREST &&
           (_mm_getcsr() & 0xe040u) == 0;
#else
    return false;
#endif
}
#endif
namespace {

using alignment_detail::Tokenizer;
using alignment_detail::word_marker;

constexpr int subsampling = 8;
constexpr int ctc_vocab_size = 14965;
constexpr double hop_seconds = 0.01;
constexpr double unreachable = -std::numeric_limits<double>::infinity();
constexpr std::array<int, 4> dilations{1, 2, 4, 8};
constexpr std::string_view boundary_head = "aux_ctc.boundary_head.";

struct FrameSpan { int start, end; };
struct ChunkView {
    const Matrix& mel;
    const Encoded& encoded;
    int frames() const { return mel.rows ? mel.rows : encoded.mel_frames; }
};
struct TimingOptions { int window, min_duration; double penalty; };
struct AlignmentAssets {
    Tokenizer decoder, ctc;
    TimingOptions timing;

    explicit AlignmentAssets(const std::string& model_dir)
        : decoder(model_dir + "/tokenizer.json", false), ctc(model_dir + "/alignment_tokenizer/tokenizer.json", true) {
        if (ctc.blank_id() != ctc_vocab_size - 1 || ctc.max_id() != ctc_vocab_size - 1)
            throw std::runtime_error("Nano alignment tokenizer does not match the CTC head");
        std::ifstream file(model_dir + "/processor_config.json");
        if (!file) throw std::runtime_error("cannot open Nano alignment processor configuration");
        const auto config = nlohmann::json::parse(file);
        const auto& features = config.at("feature_extractor");
        if (config.at("subsampling_factor") != subsampling || features.at("sampling_rate") != 16000 ||
            features.at("hop_length") != 160)
            throw std::runtime_error("unsupported Nano alignment frame resolution");
        timing = {config.at("word_boundary_window_frames").get<int>(),
                  config.at("word_boundary_min_duration_frames").get<int>(),
                  config.at("word_boundary_penalty").get<double>()};
        if (timing.window < 0 || timing.min_duration < 1 || !std::isfinite(timing.penalty) || timing.penalty < 0)
            throw std::runtime_error("invalid Nano word boundary configuration");
    }
};

std::shared_ptr<const AlignmentAssets> load_assets(const std::string& model_dir) {
    static std::mutex lock;
    static std::string cached_dir;
    static std::shared_ptr<const AlignmentAssets> cached_assets;
    const std::lock_guard guard(lock);
    if (!cached_assets || model_dir != cached_dir) {
        auto assets = std::make_shared<AlignmentAssets>(model_dir);
        cached_dir = model_dir;
        cached_assets = std::move(assets);
    }
    return cached_assets;
}

struct Targets {
    std::vector<std::string> words;
    std::vector<int> word_labels, labels, classes;
};

Targets alignment_targets(const AlignmentAssets& assets, const std::string& text, const std::string& language) {
    Targets targets;
    const int blank = assets.ctc.blank_id();
    targets.classes.push_back(blank);
    std::vector<int> columns(ctc_vocab_size, -1);
    columns[blank] = 0;
    auto add_word = [&](std::string word) {
        const auto labels = assets.ctc.tokenize(alignment_detail::fold_for_alignment(word));
        int count = 0;
        for (const int id : labels) {
            if (id == blank) continue;
            if (columns[id] < 0) {
                columns[id] = int(targets.classes.size());
                targets.classes.push_back(id);
            }
            targets.labels.push_back(columns[id]);
            ++count;
        }
        if (count) {
            targets.word_labels.push_back(count);
            targets.words.push_back(std::move(word));
        }
    };
    if (alignment_detail::no_space_language(language, text)) {
        for (const int id : assets.decoder.tokenize(text)) add_word(assets.decoder.word(id));
    } else {
        const auto normalized = assets.decoder.normalize(text);
        for (size_t start = 0; start < normalized.size();) {
            start += word_marker.size();
            const size_t end = normalized.find(word_marker, start);
            if (start != end) add_word(normalized.substr(start, end - start));
            start = end;
        }
    }
    return targets;
}

std::vector<Matrix> timestamp_logits(const Model& model, const std::vector<ChunkView>& chunks,
                                     const std::vector<int>& classes) {
    const auto& weight = model.get("aux_ctc.heads.8.net.1.weight");
    const auto& bias = model.get("aux_ctc.heads.8.net.1.bias");
    if (weight.shape.size() != 3 || weight.shape[0] != ctc_vocab_size || weight.shape[2] != 1 ||
        bias.shape != std::vector<int>{ctc_vocab_size})
        throw std::runtime_error("unexpected Nano CTC head shape");

    const int width = weight.shape[1];
    Tensor selected_weight{{int(classes.size()), width}, std::vector<float>(classes.size() * width)};
    Tensor selected_bias{{int(classes.size())}, std::vector<float>(classes.size())};
    for (size_t i = 0; i < classes.size(); ++i) {
        std::copy_n(weight.data.data() + size_t(classes[i]) * width, width, selected_weight.data.data() + i * width);
        selected_bias.data[i] = bias.data[classes[i]];
    }
    // The frame-wise log-softmax normalizer is the same for every candidate
    // path. Only the supplied text's classes and the blank need projection.
    std::vector<Matrix> logits;
    logits.reserve(chunks.size());
    for (const auto& chunk : chunks)
        logits.push_back(linear(chunk.encoded.ctc_state, selected_weight, &selected_bias));
    return logits;
}

int required_frames(const std::vector<int>& labels) {
    int frames = int(labels.size());
    for (size_t i = 1; i < labels.size(); ++i) frames += labels[i - 1] == labels[i];
    return frames;
}

// Viterbi over the blank-interleaved target sequence. Each backpointer is the
// number of target states advanced on that frame (0, 1 or 2).
std::vector<FrameSpan> ctc_spans(const std::vector<const float*>& scores, int offset, int num_frames,
                                 const std::vector<int>& labels, int split, int free_frames) {
    constexpr int blank = 0;
    const int frames = num_frames * split + free_frames;
    const int states = int(labels.size()) * 2 + 1;
    std::vector<int> sequence(states, blank);
    std::vector<bool> skip(states);
    for (size_t i = 0; i < labels.size(); ++i) {
        const size_t state = i * 2 + 1;
        sequence[state] = labels[i];
        skip[state] = i > 0 && labels[i] != labels[i - 1];
    }
    std::vector<double> previous(states, unreachable), current(states);
    std::vector<uint8_t> back(size_t(frames) * states);
    previous[0] = scores[offset][blank];
    previous[1] = scores[offset][sequence[1]];
    int high = 1;
    for (int frame = 1; frame < frames; ++frame) {
        const auto* logits = frame < num_frames * split ? scores[offset + frame / split] : nullptr;
        high = std::min(states - 1, high + 2);
        auto* steps = back.data() + size_t(frame) * states;
        for (int state = 0; state <= high; ++state) {
            double best = previous[state];
            if (state > 0 && previous[state - 1] > best) {
                best = previous[state - 1];
                steps[state] = 1;
            }
            if (skip[state] && previous[state - 2] > best) {
                best = previous[state - 2];
                steps[state] = 2;
            }
            current[state] = best + (logits ? logits[sequence[state]] : 0);
        }
        std::swap(previous, current);
        // current can be reused for the next row. Unwritten states in previous
        // must stay unreachable until a path can first reach them.
        std::fill(previous.begin() + high + 1, previous.end(), unreachable);
    }
    int state = previous[states - 1] > previous[states - 2] ? states - 1 : states - 2;
    if (!std::isfinite(previous[state])) throw std::runtime_error("Nano CTC alignment has no finite path");
    std::vector<FrameSpan> spans(labels.size(), {-1, -1});
    for (int frame = frames - 1; frame >= 0; --frame) {
        if (state % 2) {
            auto& span = spans[state / 2];
            if (span.end < 0) span.end = frame + 1;
            span.start = frame;
        }
        state -= back[size_t(frame) * states + state];
    }
    return spans;
}

// Follow the Cohere ASR V2 processor's multi-chunk alignment contract. Look
// ahead by two chunks and commit at a chunk edge only when it falls in a blank.
std::vector<FrameSpan> align_across_chunks(const std::vector<const float*>& scores,
                                         const std::vector<int>& chunk_ends, const std::vector<int>& labels) {
    std::vector<FrameSpan> spans;
    size_t first_chunk = 0;
    for (size_t cut = 1; cut < chunk_ends.size() && spans.size() < labels.size(); ++cut) {
        const size_t window_end = std::min(cut + 2, chunk_ends.size() - 1);
        const bool final_window = window_end == chunk_ends.size() - 1;
        const int offset = chunk_ends[first_chunk];
        const int frames = chunk_ends[window_end] - offset;
        const size_t count = final_window ? labels.size() - spans.size() : std::min(labels.size() - spans.size(), size_t(frames));
        const std::vector<int> target(labels.begin() + spans.size(), labels.begin() + spans.size() + count);
        const int needed = required_frames(target);
        const int pad = !final_window || frames < needed ? needed : 0;
        const auto candidate = ctc_spans(scores, offset, frames, target, 1, pad);
        const int edge = chunk_ends[cut] - offset;
        if (cut + 1 < chunk_ends.size() && std::any_of(candidate.begin(), candidate.end(), [&](const FrameSpan& span) {
                return span.start <= edge && span.end >= edge;
            }))
            continue;
        for (const auto& span : candidate) {
            if (span.start >= edge) break;
            spans.push_back({offset + span.start, offset + std::min(span.end, edge)});
        }
        first_chunk = cut;
    }
    return spans;
}

Matrix conv1d(const Matrix& input, const Tensor& weight, const Tensor& bias, int dilation = 1) {
    if (weight.shape.size() != 3 || weight.shape[1] != input.cols || weight.shape[2] % 2 != 1)
        throw std::runtime_error("unexpected Nano boundary convolution shape");
    const int kernel = weight.shape[2];
    if (kernel == 1) return linear(input, weight, &bias);

#if defined(NANO_CUDA) && defined(NANO_CUDA_FP32GEMM)
    // Separate correctness and timing modes. Verification also runs the old
    // host expansion and compares every post-bias FP32 value, not just words.
    Matrix candidate;
    const char* flag = std::getenv("NANO_CUDA_BOUNDARY_PATCHES");
    const bool verify = flag && std::strcmp(flag, "verify") == 0;
    const bool active = (verify || (flag && std::strcmp(flag, "1") == 0)) &&
                        cuda_boundary_conv5(input, weight, bias, dilation, candidate);
    if (active && !verify) return candidate;
#endif

    Matrix patches(input.rows, input.cols * kernel);
    for (int frame = 0; frame < input.rows; ++frame) {
        auto* patch = patches.row(frame);
        for (int tap = 0; tap < kernel; ++tap) {
            const int time = frame + dilation * (tap - kernel / 2);
            if (time < 0 || time >= input.rows) continue;
            const auto* source = input.row(time);
            for (int channel = 0; channel < input.cols; ++channel) patch[channel * kernel + tap] = source[channel];
        }
    }
    Matrix result = linear(patches, weight, &bias);
#if defined(NANO_CUDA) && defined(NANO_CUDA_FP32GEMM)
    if (active && (candidate.rows != result.rows || candidate.cols != result.cols ||
                   candidate.data.size() != result.data.size() ||
                   std::memcmp(candidate.data.data(), result.data.data(), result.data.size() * sizeof(float)) != 0))
        throw std::runtime_error("CUDA boundary convolution differs from host patch path");
#endif
    return result;
}

Matrix group_norm(const Matrix& input, const Tensor& weight, const Tensor& bias) {
    if (weight.shape != std::vector<int>{input.cols} || bias.shape != weight.shape)
        throw std::runtime_error("unexpected Nano word boundary normalization shape");
    const double mean = std::accumulate(input.data.begin(), input.data.end(), 0.0) / input.data.size();
    double sum_squares = 0;
    for (const double value : input.data) sum_squares += (value - mean) * (value - mean);
    const double scale = 1 / std::sqrt(sum_squares / input.data.size() + 1e-5);
    Matrix normalized(input.rows, input.cols);
    for (int frame = 0; frame < input.rows; ++frame) {
        const auto* source = input.row(frame);
        auto* destination = normalized.row(frame);
        for (int channel = 0; channel < input.cols; ++channel)
            destination[channel] = float((source[channel] - mean) * scale) * weight.data[channel] + bias.data[channel];
    }
    return normalized;
}

Matrix boundary_logits(const Model& model, const ChunkView& chunk,
                       BoundaryBeforeNorm before = nullptr, void* context = nullptr) {
    const auto weight = [&](const std::string& name) -> const Tensor& { return model.get(std::string(boundary_head) + name); };
    const auto convolve = [&](const Matrix& input, const std::string& name, int dilation = 1) {
        return conv1d(input, weight(name + ".weight"), weight(name + ".bias"), dilation);
    };
    const auto& state = chunk.encoded.boundary_state;
    if (state.rows != chunk.encoded.ctc_state.rows) throw std::runtime_error("missing Nano boundary encoder states");
    const Matrix projected = linear(state, weight("enc_proj.weight"), &weight("enc_proj.bias"));
    const auto& subframes = weight("sub");
    auto activations = convolve(chunk.mel, "mel_proj");
    if (projected.cols != activations.cols || subframes.shape != std::vector<int>{subsampling, projected.cols})
        throw std::runtime_error("unexpected Nano word boundary projection shape");
    for (int frame = 0; frame < std::min(activations.rows, projected.rows * subsampling); ++frame) {
        auto* destination = activations.row(frame);
        const auto* encoder = projected.row(frame / subsampling);
        const auto* subframe = subframes.data.data() + (frame % subsampling) * projected.cols;
        for (int channel = 0; channel < projected.cols; ++channel) destination[channel] += encoder[channel] + subframe[channel];
    }
    for (size_t block = 0; block < dilations.size(); ++block) {
        const auto prefix = "blocks." + std::to_string(block) + ".";
        if (before) before(context, static_cast<int>(block));
        auto normalized = group_norm(activations, weight(prefix + "norm.weight"), weight(prefix + "norm.bias"));
        const auto residual = [&]() -> Matrix {
#ifdef NANO_BOUNDARY_ERF_SCREEN
            // Explicitly separate this experiment from the layout-only change.
            // Do not assume that every host libm rounds erff identically.
            Matrix candidate, candidate_hidden;
            const char* mode = std::getenv("NANO_CUDA_BOUNDARY_CHAIN");
            const bool verify = mode && std::strcmp(mode, "verify") == 0;
            const bool enabled = verify || (mode && std::strcmp(mode, "1") == 0);
            const bool fp_ok = enabled && std::fegetround() == FE_TONEAREST &&
                               (_mm_getcsr() & 0xe040u) == 0; // RN, no FTZ or DAZ
            const bool active = fp_ok && cuda_boundary_conv5(normalized,
                weight(prefix + "conv.weight"), weight(prefix + "conv.bias"), dilations[block],
                candidate, &weight(prefix + "pw.weight"), &weight(prefix + "pw.bias"),
                verify ? &candidate_hidden : nullptr);
            if (active && !verify) return candidate;
            if (verify && !active)
                throw std::runtime_error("CUDA boundary chain verification did not dispatch");
#endif
            auto hidden = convolve(normalized, prefix + "conv", dilations[block]);
            for (auto& value : hidden.data)
                value = 0.5f * value * (1 + std::erf(value * 0.7071067811865475f));
            Matrix reference = convolve(hidden, prefix + "pw");
#ifdef NANO_BOUNDARY_ERF_SCREEN
            if (verify) {
                const auto same = [](const Matrix& a, const Matrix& b) {
                    return a.rows == b.rows && a.cols == b.cols && a.data.size() == b.data.size() &&
                           std::memcmp(a.data.data(), b.data.data(), b.data.size() * sizeof(float)) == 0;
                };
                if (!same(candidate_hidden, hidden) || !same(candidate, reference))
                    throw std::runtime_error("CUDA boundary GELU or pointwise result differs");
            }
#endif
            return reference;
        }();
        if (residual.cols != activations.cols) throw std::runtime_error("unexpected Nano word boundary block width");
        for (size_t i = 0; i < activations.data.size(); ++i) activations.data[i] += residual.data[i];
    }
    return convolve(activations, "out");
}

double log_sigmoid(double value) { return std::min(0.0, value) - std::log1p(std::exp(-std::abs(value))); }

// The Cohere ASR V2 processor's boundary objective uses a log-sigmoid score
// minus distance from each CTC anchor, with a minimum duration for every word.
// A running maximum over the previous window enforces monotonic boundaries.
bool place_boundaries(const std::vector<std::array<double, 2>>& scores, const TimingOptions& options,
                      std::vector<FrameSpan>& anchors) {
    struct Window { int start; std::vector<int> back; };
    std::vector<Window> windows;
    std::vector<double> previous;
    int previous_start = 0;
    for (size_t boundary = 0; boundary < 2 * anchors.size(); ++boundary) {
        const bool is_end = boundary % 2;
        const auto& span = anchors[boundary / 2];
        const int anchor = is_end ? span.end : span.start;
        const int start = std::max(0, anchor - options.window);
        const int end = std::min(int(scores.size()) - 1, anchor + options.window);
        if (start > end) return false;

        Window window{start, std::vector<int>(end - start + 1, -1)};
        std::vector<double> values(window.back.size(), unreachable);
        double best = boundary ? unreachable : 0;
        size_t next = 0;
        int from = -1;
        for (int position = start; position <= end; ++position) {
            const int limit = position - (is_end ? options.min_duration : 0);
            while (next < previous.size() && previous_start + int(next) <= limit) {
                if (previous[next] >= best) {
                    best = previous[next];
                    from = previous_start + int(next);
                }
                ++next;
            }
            const double score = scores[position][is_end] - options.penalty * std::abs(position - anchor);
            values[position - start] = best + score;
            window.back[position - start] = from;
        }
        if (!std::isfinite(*std::max_element(values.begin(), values.end()))) return false;
        windows.push_back(std::move(window));
        previous = std::move(values);
        previous_start = start;
    }
    int position = previous_start + int(std::max_element(previous.begin(), previous.end()) - previous.begin());
    for (size_t i = windows.size(); i-- > 0;) {
        auto& span = anchors[i / 2];
        (i % 2 ? span.end : span.start) = position;
        position = windows[i].back[position - windows[i].start];
    }
    return true;
}

void add_error(std::string* error, const std::string& message) {
    if (!error) throw std::runtime_error(message);
    if (!error->empty()) error->push_back(' ');
    *error += message;
}

std::vector<Word> align_impl(const Model& model, const std::vector<ChunkView>& chunks,
                            const std::string& model_dir, const std::string& text,
                            const std::string& language, bool refine, std::string* error,
                            const Matrix* early_boundary = nullptr) {
    if (error) error->clear();
    if (text.empty()) return {};
    if (chunks.empty()) throw std::runtime_error("Nano alignment requires audio frames");
    const auto assets = load_assets(model_dir);
    auto targets = alignment_targets(*assets, text, language);
    if (targets.labels.empty()) return {};

    std::vector<int> ctc_offsets{0}, mel_offsets{0};
    for (const auto& chunk : chunks) {
        if (chunk.frames() <= 0 || chunk.encoded.ctc_state.rows != (chunk.frames() + subsampling - 1) / subsampling)
            throw std::runtime_error("Nano CTC states do not match the audio frames");
        ctc_offsets.push_back(ctc_offsets.back() + chunk.encoded.ctc_state.rows);
        mel_offsets.push_back(mel_offsets.back() + chunk.frames());
    }
    int split = 1;
    const int needed = required_frames(targets.labels);
    if (chunks.size() == 1 && needed > ctc_offsets.back()) {
        split = 2;
        if (needed > 2 * ctc_offsets.back()) {
            add_error(error, std::to_string(ctc_offsets.back()) + " CTC frames are too few for " +
                      std::to_string(targets.labels.size()) + " transcript labels, even with each frame split in two.");
            return {};
        }
    }

    const auto logits = timestamp_logits(model, chunks, targets.classes);
    std::vector<const float*> scores;
    for (const auto& chunk : logits)
        for (int frame = 0; frame < chunk.rows; ++frame) scores.push_back(chunk.row(frame));

    std::vector<FrameSpan> spans;
    if (chunks.size() == 1) {
        spans = ctc_spans(scores, 0, int(scores.size()), targets.labels, split, 0);
        for (auto& span : spans) {
            span.start *= subsampling / split;
            span.end *= subsampling / split;
        }
    } else {
        spans = align_across_chunks(scores, ctc_offsets, targets.labels);
        auto to_spectrogram = [&](int frame, bool after) {
            const size_t chunk = std::upper_bound(ctc_offsets.begin(), ctc_offsets.end(), frame) - ctc_offsets.begin() - 1;
            return std::min(mel_offsets[chunk] + (frame - ctc_offsets[chunk] + int(after)) * subsampling,
                            mel_offsets[chunk + 1]);
        };
        for (auto& span : spans) {
            span.start = to_spectrogram(span.start, false);
            span.end = to_spectrogram(span.end - 1, true);
        }
    }

    std::vector<FrameSpan> anchors;
    size_t label = 0;
    for (const int count : targets.word_labels) {
        if (label + count > spans.size()) break;
        anchors.push_back({spans[label].start, spans[label + count - 1].end});
        label += count;
    }
    if (anchors.size() < targets.words.size()) {
        add_error(error, "The last " + std::to_string(targets.words.size() - anchors.size()) +
                  " words of the transcript could not be aligned to the audio.");
    }
    if (refine && !anchors.empty()) {
        std::vector<std::array<double, 2>> boundary_scores;
        boundary_scores.reserve(size_t(mel_offsets.back()) + 1);
        for (const auto& chunk : chunks) {
            Matrix computed;
            const Matrix* scores = early_boundary;
            if (!scores && chunk.encoded.boundary_logits.rows) scores = &chunk.encoded.boundary_logits;
            if (!scores) {
                computed = boundary_logits(model, chunk);
                scores = &computed;
            }
            const Matrix& boundary = *scores;
            if (boundary.cols != 2 || boundary.rows != chunk.frames())
                throw std::runtime_error("Invalid Nano boundary score dimensions");
            for (int frame = 0; frame < boundary.rows; ++frame)
                boundary_scores.push_back({log_sigmoid(boundary.row(frame)[0]), log_sigmoid(boundary.row(frame)[1])});
        }
        boundary_scores.push_back(boundary_scores.back());
        if (!place_boundaries(boundary_scores, assets->timing, anchors))
            add_error(error, "Infeasible Nano word boundary placement. Kept CTC timings.");
    }

    std::vector<Word> result;
    result.reserve(anchors.size());
    for (size_t i = 0; i < anchors.size(); ++i)
        result.push_back({std::move(targets.words[i]), anchors[i].start * hop_seconds,
                          std::min(anchors[i].end, mel_offsets.back()) * hop_seconds});
    return result;
}

} // namespace

Matrix compute_boundary_logits(const Model& model, const Matrix& mel, const Encoded& encoded,
                               BoundaryBeforeNorm before, void* context) {
    return boundary_logits(model, {mel, encoded}, before, context);
}

std::vector<Word> align(const Model& model, const Matrix& mel, const Encoded& encoded,
                        const std::string& model_dir, const std::string& text, const std::string& language,
                        bool refine, std::string* alignment_error, const Matrix* early_boundary) {
    return align_impl(model, {{mel, encoded}}, model_dir, text, language, refine, alignment_error, early_boundary);
}

std::vector<Word> align_chunks(const Model& model, const std::vector<AlignmentChunk>& chunks,
                               const std::string& model_dir, const std::string& text,
                               const std::string& language, bool refine, std::string* alignment_error) {
    std::vector<ChunkView> views;
    views.reserve(chunks.size());
    for (const auto& chunk : chunks) views.push_back({chunk.mel, chunk.encoded});
    return align_impl(model, views, model_dir, text, language, refine, alignment_error);
}

} // namespace nano
