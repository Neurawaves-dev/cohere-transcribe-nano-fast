#include "nano.hpp"
#ifdef NANO_CPU_GROUPED_Q8
#include "grouped_q8.hpp"
#include <cmath>
#include <cstdio>
#include <string_view>
#endif
#include "schema.hpp"
#include <nlohmann/json.hpp>
#include <cblas.h>
#include <algorithm>
#include <array>
#include <immintrin.h>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <bit>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace nano {
#ifdef NANO_CUDA
bool cuda_linear(const Matrix&, const Tensor&, const Tensor*, Matrix&);
#endif
#ifdef NANO_VULKAN
bool vulkan_linear(const Matrix&, const Tensor&, const Tensor*, Matrix&);
#endif
using json = nlohmann::json;
namespace fs = std::filesystem;
static void read_exact(std::ifstream& f, void* data, std::size_t size) {
    if (!f.read(static_cast<char*>(data), static_cast<std::streamsize>(size)))
        throw std::runtime_error("Truncated checkpoint");
}
static json read_json(const fs::path& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open " + path.string());
    return json::parse(f);
}
#ifdef NANO_CUDA
// Pack order is the expanded model schema, with each scale plane directly
// after its codes. Validate physical layout independently of the packer.
static void load_cuda_pack(std::ifstream& f, const json& header, uint64_t payload,
                           std::unordered_map<std::string, Tensor>& weights) {
    if (header.at("__metadata__").at("format") != "nano.cuda.q8_0.v1")
        throw std::runtime_error("Unsupported CUDA Q8 pack format");
    uint64_t offset = 0;
    size_t fields = 1;
    // Keep each matrix and its scales together. The tied embedding is
    // the largest matrix. A single reusable 17 MiB window fits it exactly.
    constexpr size_t pack_bytes = 441712640u / 32 * 34;
    constexpr size_t window = 16384u * 1024 / 32 * 34;
    if (payload < pack_bytes) throw std::runtime_error("Truncated CUDA Q8 pack");
    auto staging = std::make_unique_for_overwrite<int8_t[]>(window);
    size_t used = 0, sent = 0, matrices = 0;
    auto flush = [&](size_t commit) {
        cuda_upload_q8(staging.get(), used-sent, sent, pack_bytes, commit);
        sent = used;
    };
    const char* host = std::getenv("NANO_CUDA_Q8_HOST_PROMPT");
    const bool host_prompt = host && std::string_view(host) == "1";
    auto read = [&](const std::string& name, const char* dtype, const std::vector<int>& dims,
                    void* dst, size_t bytes) {
        const auto& field = header.at(name);
        if (field.at("dtype") != dtype || field.at("shape") != dims ||
            field.at("data_offsets") != json::array({offset, offset + bytes}) ||
            bytes > payload - offset)
            throw std::runtime_error("Invalid CUDA Q8 field " + name);
        read_exact(f, dst, bytes);
        offset += bytes;
        ++fields;
    };
    std::istringstream schema(tensor_contract);
    for (std::string line; std::getline(schema, line);) {
        const auto family = json::parse(line);
        if (family.at("dtype") == "I64") continue;
        auto shape = family.at("shape").get<std::vector<int>>();
        const size_t count = std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<>{});
        for (int i = 0; i < family.at("copies").get<int>(); ++i) {
            auto name = family.at("name").get<std::string>();
            if (auto pos = name.find("{i}"); pos != name.npos) name.replace(pos, 3, std::to_string(i));
            auto& w = weights[name];
            w.resident = true;
            w.shape = shape;
            const bool matrix = shape.size() >= 2 && shape[1] >= 768 &&
                (name.starts_with("encoder.layers.") || name.starts_with("transf_decoder.") ||
                 name == "encoder.pre_encode.out.weight");
            if (!matrix) {
                w.data.resize(count);
                read(name, "F32", shape, w.data.data(), count * sizeof(float));
                continue;
            }
            const int n = shape[0], k = shape[1];
            if (n % 64 || k % 32 || count != size_t(n) * k)
                throw std::runtime_error("Unsupported CUDA Q8 dimensions for " + name);
            w.column_tiles = name.starts_with("encoder.") || name.ends_with(".encoder_bridge.weight") ||
                name.ends_with(".cross_attention.k_proj.weight") || name.ends_with(".cross_attention.v_proj.weight");
            const size_t bytes = count / 32 * 34;
            if (bytes > window || bytes > pack_bytes-used)
                throw std::runtime_error("CUDA Q8 weight size mismatch");
            if (used-sent + bytes > window) flush(0);
            w.q8_offset = used;
            w.q8_elements = count;
            int8_t* dst = staging.get() + (used-sent);
            used += bytes;
            ++matrices;
            const std::vector<int> codes = w.column_tiles ? std::vector<int>{k/4, n, 4} : std::vector<int>{n, k};
            const std::vector<int> scales = w.column_tiles ? std::vector<int>{k/32, n} : std::vector<int>{n, k/32};
            read(name, "I8", codes, dst, count);
            read(name + ".scale", "F16", scales, dst + count, count / 32 * 2);
            if (host_prompt && name.ends_with(".embedding.token_embedding.weight")) {
                // Only the diagnostic host-prompt path needs this CPU view.
                w.data.resize(count);
                for (size_t j = 0; j < count; j += 32) {
                    uint16_t bits;
                    std::memcpy(&bits, dst + count + (j/32)*2, 2);
                    const float d = std::bit_cast<_Float16>(bits);
                    for (int k0 = 0; k0 < 32; ++k0) w.data[j+k0] = d * dst[j+k0];
                }
            }
        }
    }
    if (fields != header.size() || offset != payload || used != pack_bytes || matrices != 335)
        throw std::runtime_error("Unexpected CUDA Q8 fields or trailing payload");
    flush(matrices);
}
#endif

Model::Model(const std::string& directory, const std::string& cuda_pack) {
    static_assert(std::endian::native == std::endian::little, "Safetensors reader requires little endian");
    const fs::path dir(directory);
    auto cfg = read_json(dir / "config.json");
    auto expected_cfg = json::parse(model_contract);
    for (auto key : {"model_type","encoder_config","decoder_config","alignment_head_config","tie_word_embeddings"})
        if (cfg.at(key) != expected_cfg.at(key)) throw std::runtime_error(std::string("Unsupported Nano config: ") + key);
    if (read_json(dir / "processor_config.json") != json::parse(processor_contract))
        throw std::runtime_error("Unsupported Nano processor configuration");
    const auto path = cuda_pack.empty() ? dir / "model.safetensors" : fs::path(cuda_pack);
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + path.string());
    const auto size = fs::file_size(path);
    uint64_t length;
    read_exact(f, &length, sizeof length);
    if (length > size - 8 || length > (1u << 24)) throw std::runtime_error("Invalid Safetensors header length");
    std::string raw(length, ' ');
    read_exact(f, raw.data(), raw.size());
    json header = json::parse(raw);
    const uint64_t payload = size - 8 - length;
    if (!cuda_pack.empty()) {
#ifdef NANO_CUDA
        load_cuda_pack(f, header, payload, weights);
        return;
#else
        throw std::runtime_error("CUDA Q8 pack requires a CUDA build");
#endif
    }
    header.erase("__metadata__");
    struct Entry { uint64_t start, end; std::string name, type; std::vector<int> shape; };
    std::vector<Entry> entries;
    std::istringstream schema(tensor_contract);
    for (std::string line; std::getline(schema, line);) {
        const auto family = json::parse(line);
        for (int index = 0; index < family.at("copies").get<int>(); ++index) {
            auto name = family.at("name").get<std::string>();
            auto pos = name.find("{i}");
            if (pos != std::string::npos) name.replace(pos, 3, std::to_string(index));
            const auto& field = header.at(name);
            const auto type = family.at("dtype").get<std::string>();
            if (field.at("dtype") != type || field.at("shape") != family.at("shape"))
                throw std::runtime_error("Unexpected dtype or dimensions for " + name);
            auto shape = field.at("shape").get<std::vector<int>>();
            auto span = field.at("data_offsets").get<std::array<uint64_t,2>>();
            auto count = std::accumulate(shape.begin(), shape.end(), uint64_t{1}, std::multiplies<>{});
            if (span[1] > payload || span[1] < span[0] || span[1]-span[0] != count*(type=="I64" ? 8 : 2))
                throw std::runtime_error("Invalid offsets for " + name);
            entries.push_back({span[0],span[1],name,type,shape});
        }
    }
    if (entries.size() != header.size()) throw std::runtime_error("Unexpected tensors in Nano checkpoint");
    std::sort(entries.begin(),entries.end(),[](auto& a,auto& b){return a.start < b.start;});
    uint64_t previous = 0;
    std::vector<uint16_t> buffer(1<<17);
    for (const auto& e : entries) {
        if (e.start != previous) throw std::runtime_error("Non-contiguous checkpoint at " + e.name);
        previous = e.end;
        if (e.type == "I64") { // Inference does not use batch_norm.num_batches_tracked.
            f.seekg(e.end-e.start, std::ios::cur);
            continue;
        }
        auto& tensor = weights[e.name];
        tensor.resident = true;
        tensor.shape = e.shape;
        tensor.data.resize((e.end-e.start)/2);
        for (size_t i=0; i<tensor.data.size(); i+=buffer.size()) {
            auto n = std::min(buffer.size(), tensor.data.size()-i);
            read_exact(f,buffer.data(),2*n);
            for (size_t j=0; j<n; ++j)
                tensor.data[i+j] = std::bit_cast<float>(static_cast<uint32_t>(buffer[j]) << 16);
        }
    }
    if (previous != payload) throw std::runtime_error("Unexpected trailing checkpoint data");
}
const Tensor& Model::get(const std::string& key) const { return weights.at(key); }

Matrix::Matrix(int r, int c) : rows(r), cols(c) {
    if (r < 0 || c < 0 || (c && size_t(r) > data.max_size()/size_t(c)))
        throw std::runtime_error("Invalid matrix dimensions");
    data.resize(size_t(r)*c);
}
#ifdef NANO_Q8
namespace {
struct Q8Weights {
    std::vector<int8_t> data;
    std::vector<float> scales;
    int rows = 0, cols = 0;
};

// The CLI keeps one immutable model alive for the process. Request-local
// tensors (e.g. the selected CTC head) must never enter an address-keyed
// cache. The current packers also require shape[1] to be the full row width:
// a five-tap convolution is flattened for BLAS, not for these packers.
bool cacheable_cpu_q8(const Tensor& w) {
    return w.resident && w.shape.size() >= 2 && w.shape[0] > 0 && w.shape[1] > 0 &&
           w.data.size() == size_t(w.shape[0]) * w.shape[1];
}

std::shared_ptr<const Q8Weights> quantized(const Tensor& w) {
    if (!cacheable_cpu_q8(w)) throw std::runtime_error("Invalid CPU Q8 cache weight");
    static std::mutex lock;
    static std::unordered_map<const Tensor*, std::shared_ptr<const Q8Weights>> cache;
    const std::lock_guard guard(lock);
    if (const auto it = cache.find(&w); it != cache.end()) {
        if (it->second->rows != w.shape[0] || it->second->cols != w.shape[1])
            throw std::runtime_error("CPU Q8 cache shape mismatch");
        return it->second;
    }
    auto q = std::make_shared<Q8Weights>();
    q->rows = w.shape[0];
    q->cols = w.shape[1];
    const int groups = (q->cols + 63) / 64;
    q->data.resize(w.data.size());
    q->scales.assign(static_cast<std::size_t>(q->rows) * groups, 1.0f);
    // The first decoder step packs tens of millions of weights. Rows write
    // disjoint spans; keep each group's scale search and MSE order intact.
    // Publish the shared entry only after the implicit loop barrier.
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(openblas_get_num_threads()) if (w.data.size() >= 262144)
#endif
    for (int r = 0; r < q->rows; ++r) {
        const float* row = w.data.data() + static_cast<std::size_t>(r) * q->cols;
        int8_t* out = q->data.data() + static_cast<std::size_t>(r) * q->cols;
        for (int g = 0; g < groups; ++g) {
            const int begin = g * 64;
            const int finish = std::min(q->cols, begin + 64);
            float maxabs = 0.0f;
            for (int k = begin; k < finish; ++k) maxabs = std::max(maxabs, std::fabs(row[k]));
            float scale = maxabs > 0.0f ? maxabs / 127.0f : 1.0f;
            if (maxabs > 0.0f) {
                double best_mse = -1.0;
                for (const float factor : {1.0f, 0.9f, 0.8f, 0.7f, 0.6f}) {
                    const float trial_scale = scale * factor;
                    const float inverse_trial = 1.0f / trial_scale;
                    double mse = 0.0;
                    for (int k = begin; k < finish; ++k) {
                        const long v = std::clamp(std::lround(row[k] * inverse_trial), -127L, 127L);
                        const double err = static_cast<double>(row[k]) - static_cast<double>(v) * trial_scale;
                        mse += err * err;
                    }
                    if (best_mse < 0.0 || mse < best_mse) {
                        best_mse = mse;
                        scale = trial_scale;
                    }
                }
            }
            q->scales[static_cast<std::size_t>(r) * groups + g] = scale;
            const float inverse = 1.0f / scale;
            for (int k = begin; k < finish; ++k) {
                const long v = std::lround(row[k] * inverse);
                out[k] = static_cast<int8_t>(std::clamp(v, -127L, 127L));
            }
        }
    }
    cache[&w] = q;
    return q;
}

bool q8_supported() {
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
}

__attribute__((target("avx2,fma"))) void q8_matvec(const Q8Weights& q, const float* x, float* y) {
    const int groups = (q.cols + 63) / 64;
    // Per-row-group activation quantization (int8xint8 dot path).
    std::vector<int8_t> aq;
    std::vector<float> sa;
    aq.resize(static_cast<std::size_t>(q.cols));
    sa.resize(static_cast<std::size_t>(groups));
    for (int g = 0; g < groups; ++g) {
        const int begin = g * 64;
        const int finish = std::min(q.cols, begin + 64);
        float maxabs = 0.0f;
        for (int k = begin; k < finish; ++k) maxabs = std::max(maxabs, std::fabs(x[k]));
        const float scale = maxabs > 0.0f ? maxabs / 127.0f : 1.0f;
        sa[g] = scale;
        const float inverse = 1.0f / scale;
        for (int k = begin; k < finish; ++k) {
            const long v = std::lround(x[k] * inverse);
            aq[k] = static_cast<int8_t>(std::clamp(v, -127L, 127L));
        }
    }
    const __m256i one = _mm256_set1_epi16(1);
#pragma omp parallel for schedule(static) num_threads(openblas_get_num_threads()) if (q.rows * q.cols >= 262144)
    for (int r = 0; r < q.rows; ++r) {
        const int8_t* wrow = q.data.data() + static_cast<std::size_t>(r) * q.cols;
        float dot = 0.0f;
        for (int g = 0; g < groups; ++g) {
            const int begin = g * 64;
            const int finish = std::min(q.cols, begin + 64);
            __m256i acc = _mm256_setzero_si256();
            int k = begin;
            for (; k + 32 <= finish; k += 32) {
                const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aq.data() + k));
                const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wrow + k));
                const __m256i aabs = _mm256_abs_epi8(av);
                const __m256i ws = _mm256_sign_epi8(wv, av);
                const __m256i pairs = _mm256_maddubs_epi16(aabs, ws);
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, one));
            }
            const __m128i low = _mm256_castsi256_si128(acc);
            const __m128i high = _mm256_extracti128_si256(acc, 1);
            __m128i sums = _mm_add_epi32(low, high);
            sums = _mm_add_epi32(sums, _mm_shuffle_epi32(sums, _MM_SHUFFLE(1, 0, 3, 2)));
            int32_t partial = _mm_cvtsi128_si32(
                _mm_add_epi32(sums, _mm_shuffle_epi32(sums, _MM_SHUFFLE(2, 3, 0, 1))));
            for (; k < finish; ++k) partial += static_cast<int32_t>(aq[k]) * wrow[k];
            dot += static_cast<float>(partial) * sa[g] *
                   q.scales[static_cast<std::size_t>(r) * groups + g];
        }
        y[r] = dot;
    }
}

struct PanelWeights {
    // [column-block of 8][K][8] int8 panels; scales [block][group][8].
    std::vector<int8_t> data;
    std::vector<float> scales;
    int rows = 0, cols = 0;
};

std::shared_ptr<const PanelWeights> panel_quantized(const Tensor& w) {
    if (!cacheable_cpu_q8(w)) throw std::runtime_error("Invalid CPU panel cache weight");
    static std::mutex lock;
    static std::unordered_map<const Tensor*, std::shared_ptr<const PanelWeights>> cache;
    const std::lock_guard guard(lock);
    if (const auto it = cache.find(&w); it != cache.end()) {
        if (it->second->rows != w.shape[0] || it->second->cols != w.shape[1])
            throw std::runtime_error("CPU panel cache shape mismatch");
        return it->second;
    }
    const auto q = quantized(w);
    auto p = std::make_shared<PanelWeights>();
    p->rows = q->rows;
    p->cols = q->cols;
    const int groups = (q->cols + 63) / 64;
    const int blocks = (q->rows + 7) / 8;
    p->data.assign(static_cast<std::size_t>(blocks) * q->cols * 8, 0);
    p->scales.assign(static_cast<std::size_t>(blocks) * groups * 8, 1.0f);
    for (int nb = 0; nb < blocks; ++nb) {
        int8_t* panel = p->data.data() + static_cast<std::size_t>(nb) * q->cols * 8;
        float* pscales = p->scales.data() + static_cast<std::size_t>(nb) * groups * 8;
        for (int n = 0; n < 8; ++n) {
            const int gn = nb * 8 + n;
            if (gn >= q->rows) break;
            const int8_t* src = q->data.data() + static_cast<std::size_t>(gn) * q->cols;
            for (int k = 0; k < q->cols; ++k) panel[static_cast<std::size_t>(k) * 8 + n] = src[k];
            for (int g = 0; g < groups; ++g)
                pscales[static_cast<std::size_t>(g) * 8 + n] =
                    q->scales[static_cast<std::size_t>(gn) * groups + g];
        }
    }
    cache[&w] = p;
    return p;
}

template <int MR>
__attribute__((target("avx2,fma"))) void panel_micro(const float* const* arows,
                                                     const int8_t* bpanel, const float* spanels,
                                                     float* const* outs, int K, int groups) {
    __m256 outf[MR];
    for (int m = 0; m < MR; ++m) outf[m] = _mm256_setzero_ps();
    for (int g = 0; g < groups; ++g) {
        __m256 acc[MR];
        for (int m = 0; m < MR; ++m) acc[m] = _mm256_setzero_ps();
        const int begin = g * 64;
        const int finish = std::min(K, begin + 64);
        for (int k = begin; k < finish; ++k) {
            const __m256i wi = _mm256_cvtepi8_epi32(
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bpanel + static_cast<std::size_t>(k) * 8)));
            const __m256 wf = _mm256_cvtepi32_ps(wi);
            for (int m = 0; m < MR; ++m)
                acc[m] = _mm256_fmadd_ps(_mm256_set1_ps(arows[m][k]), wf, acc[m]);
        }
        const __m256 sv = _mm256_loadu_ps(spanels + static_cast<std::size_t>(g) * 8);
        for (int m = 0; m < MR; ++m) outf[m] = _mm256_fmadd_ps(acc[m], sv, outf[m]);
    }
    for (int m = 0; m < MR; ++m) _mm256_storeu_ps(outs[m], outf[m]);
}


__attribute__((target("avx2,fma"))) inline __m256 silu256_vec(__m256 x) {
    __m256 e = _mm256_max_ps(_mm256_set1_ps(-87.0f), _mm256_min_ps(_mm256_set1_ps(87.0f), x));
    // exp(-x) via the same polynomial family as exp_vec.hpp
    __m256 nx = _mm256_sub_ps(_mm256_setzero_ps(), e);
    __m256 fx = _mm256_floor_ps(_mm256_fmadd_ps(nx, _mm256_set1_ps(1.44269504088896341f), _mm256_set1_ps(0.5f)));
    __m256 r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), nx);
    r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 yv = _mm256_set1_ps(1.9875691500e-4f);
    yv = _mm256_fmadd_ps(yv, r, _mm256_set1_ps(1.3981999507e-3f));
    yv = _mm256_fmadd_ps(yv, r, _mm256_set1_ps(8.3334519073e-3f));
    yv = _mm256_fmadd_ps(yv, r, _mm256_set1_ps(4.1665795894e-2f));
    yv = _mm256_fmadd_ps(yv, r, _mm256_set1_ps(1.6666665459e-1f));
    yv = _mm256_fmadd_ps(yv, r, _mm256_set1_ps(5.0000001201e-1f));
    __m256 z = _mm256_mul_ps(r, r);
    yv = _mm256_fmadd_ps(yv, z, r);
    yv = _mm256_add_ps(yv, _mm256_set1_ps(1.0f));
    __m256i ei = _mm256_cvtps_epi32(fx);
    ei = _mm256_add_epi32(ei, _mm256_set1_epi32(127));
    ei = _mm256_slli_epi32(ei, 23);
    __m256 ev = _mm256_mul_ps(yv, _mm256_castsi256_ps(ei));
    __m256 d = _mm256_add_ps(_mm256_set1_ps(1.0f), ev);
    return _mm256_div_ps(x, d);
}


template <int MR>
__attribute__((target("avx2,fma"))) void panel_micro_fused8_epi(const float* const* arows,
                                                               const int8_t* bgpanel, const float* sgs,
                                                               const int8_t* bupanel, const float* sus,
                                                               const float* biasg, const float* biasu,
                                                               float* const* outs, int K, int groups) {
    __m256 ogf[MR], ouf[MR];
    for (int m = 0; m < MR; ++m) { ogf[m] = _mm256_setzero_ps(); ouf[m] = _mm256_setzero_ps(); }
    for (int g = 0; g < groups; ++g) {
        __m256 ag[MR], au[MR];
        for (int m = 0; m < MR; ++m) { ag[m] = _mm256_setzero_ps(); au[m] = _mm256_setzero_ps(); }
        const int begin = g * 64;
        const int finish = std::min(K, begin + 64);
        for (int k = begin; k < finish; ++k) {
            const __m256 wg = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bgpanel + static_cast<std::size_t>(k) * 8))));
            const __m256 wu = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bupanel + static_cast<std::size_t>(k) * 8))));
            for (int m = 0; m < MR; ++m) {
                const __m256 a = _mm256_set1_ps(arows[m][k]);
                ag[m] = _mm256_fmadd_ps(a, wg, ag[m]);
                au[m] = _mm256_fmadd_ps(a, wu, au[m]);
            }
        }
        const __m256 svg = _mm256_loadu_ps(sgs + static_cast<std::size_t>(g) * 8);
        const __m256 svu = _mm256_loadu_ps(sus + static_cast<std::size_t>(g) * 8);
        for (int m = 0; m < MR; ++m) {
            ogf[m] = _mm256_fmadd_ps(ag[m], svg, ogf[m]);
            ouf[m] = _mm256_fmadd_ps(au[m], svu, ouf[m]);
        }
    }
    const __m256 bgv = _mm256_loadu_ps(biasg);
    const __m256 buv = _mm256_loadu_ps(biasu);
    for (int m = 0; m < MR; ++m) {
        const __m256 gv = _mm256_add_ps(ogf[m], bgv);
        const __m256 uv = _mm256_add_ps(ouf[m], buv);
        _mm256_storeu_ps(outs[m], _mm256_mul_ps(silu256_vec(gv), uv));
    }
}

void panel_gemm(const PanelWeights& p, const float* x, float* y, int M, int N, int K, int threads) {
    if (p.rows != N || p.cols != K) throw std::runtime_error("CPU panel dispatch shape mismatch");
    const int groups = (K + 63) / 64;
    const int blocks = (N + 7) / 8;
#pragma omp parallel for schedule(static) num_threads(threads) if (blocks > 1)
    for (int nb = 0; nb < blocks; ++nb) {
        const int8_t* bpanel = p.data.data() + static_cast<std::size_t>(nb) * K * 8;
        const float* spanels = p.scales.data() + static_cast<std::size_t>(nb) * groups * 8;
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int mc = std::min(8, M - m0);
            const float* arows[8];
            float* orows[8];
            for (int m = 0; m < mc; ++m) {
                arows[m] = x + static_cast<std::size_t>(m0 + m) * K;
                orows[m] = y + static_cast<std::size_t>(m0 + m) * N + nb * 8;
            }
            if (mc == 8) {
                panel_micro<8>(arows, bpanel, spanels, orows, K, groups);
            } else {
                int done = 0;
                if (mc >= 4) { panel_micro<4>(arows, bpanel, spanels, orows, K, groups); done = 4; }
                for (int m = done; m < mc; ++m) {
                    const float* ar[1] = {arows[m]};
                    float* orr[1] = {orows[m]};
                    panel_micro<1>(ar, bpanel, spanels, orr, K, groups);
                }
            }
        }
    }
}
}  // namespace
#endif

#ifdef NANO_CPU_GROUPED_Q8
namespace {
// Transcribe 2 Nano: a decoder row is 1024 wide = 16 complete groups.
// QKV rows are [1024,512,512], gate/up are [3072,3072]. Do not repack
// weights or combine any reductions: only the launch and input are shared.
constexpr int nano_width = 1024, nano_groups = nano_width / 64;
struct PackedSegment {
    const Q8Weights* weight;
    float* output;
};

// GCC 16 contracted the fixed-size loop but not the original dynamic
// q8_matvec loop. Preserve the two rounded products and separate add;
// one ULP is enough to fail intermediate equality on nonunit scales.
__attribute__((target("avx2,no-fma")))
void grouped_nano_gemv(const float* x, const std::array<PackedSegment, 3>& segments, bool qkv) {
    alignas(32) std::array<int8_t, nano_width> aq;
    std::array<float, nano_groups> sa;
    for (int g = 0; g < nano_groups; ++g) {
        const int begin = 64 * g;
        float maxabs = 0.0f;
        for (int k = begin; k < begin + 64; ++k) maxabs = std::max(maxabs, std::fabs(x[k]));
        sa[g] = maxabs > 0.0f ? maxabs / 127.0f : 1.0f;
        const float inverse = 1.0f / sa[g];
        for (int k = begin; k < begin + 64; ++k) {
            // Ties away from zero, as in q8_matvec. AVX round-to-even differs.
            const long v = std::lround(x[k] * inverse);
            aq[k] = static_cast<int8_t>(std::clamp(v, -127L, 127L));
        }
    }

    const int rows = qkv ? 2048 : 6144;
    const __m256i one = _mm256_set1_epi16(1);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(openblas_get_num_threads())
#endif
    for (int i = 0; i < rows; ++i) {
        const int segment = qkv ? (i < 1024 ? 0 : (i < 1536 ? 1 : 2)) : int(i >= 3072);
        const int r = i - (qkv ? (segment ? 512 * (segment + 1) : 0) : 3072 * segment);
        const auto& q = *segments[segment].weight;
        const auto* row = q.data.data() + std::size_t(r) * nano_width;
        const auto* scales = q.scales.data() + std::size_t(r) * nano_groups;
        float dot = 0.0f;
        for (int g = 0; g < nano_groups; ++g) {
            __m256i acc = _mm256_setzero_si256();
            for (int part = 0; part < 2; ++part) {
                const int k = 64 * g + 32 * part;
                const auto a = _mm256_load_si256(reinterpret_cast<const __m256i*>(aq.data() + k));
                const auto w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + k));
                // Two signed products are bounded by 2 * 127^2 = 32,258.
                const auto pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(a), _mm256_sign_epi8(w, a));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, one));
            }
            __m128i sums = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
            sums = _mm_add_epi32(sums, _mm_shuffle_epi32(sums, _MM_SHUFFLE(1, 0, 3, 2)));
            const int32_t partial = _mm_cvtsi128_si32(
                _mm_add_epi32(sums, _mm_shuffle_epi32(sums, _MM_SHUFFLE(2, 3, 0, 1))));
            dot += static_cast<float>(partial) * sa[g] * scales[g];
        }
        segments[segment].output[r] = dot;
    }
}
} // namespace

bool cpu_grouped_q8_enabled() {
    static const bool enabled = [] {
        const auto* value = std::getenv("NANO_CPU_GROUPED_Q8");
        return value && std::string_view(value) == "1";
    }();
    return enabled && q8_supported();
}

bool cpu_grouped_q8(const Matrix& x, std::initializer_list<Q8Projection> outputs) {
    if (!cpu_grouped_q8_enabled() || x.rows != 1 || x.cols != nano_width || x.data.size() != nano_width ||
        (outputs.size() != 2 && outputs.size() != 3)) return false;

    const bool qkv = outputs.size() == 3;
    const auto* first = outputs.begin();
    // Validate every operand before allocating outputs or entering the cache.
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const auto& w = first[i].weight;
        const int rows = qkv ? (i ? 512 : 1024) : 3072;
        if (!w.resident || w.shape.size() != 2 || w.shape[0] != rows || w.shape[1] != nano_width ||
            w.data.size() != std::size_t(rows) * nano_width || &first[i].output == &x) return false;
        for (std::size_t j = 0; j < i; ++j) if (&first[j].output == &first[i].output) return false;
    }
    std::array<std::shared_ptr<const Q8Weights>, 3> pinned;
    std::array<PackedSegment, 3> segments{};
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        pinned[i] = quantized(first[i].weight);
        first[i].output = Matrix(1, pinned[i]->rows);
        segments[i] = {pinned[i].get(), first[i].output.data.data()};
    }
    grouped_nano_gemv(x.data.data(), segments, qkv);
    static thread_local bool reported[2]{};
    if (!reported[qkv] && std::getenv("NANO_CPU_GROUPED_Q8_TRACE")) {
        std::fprintf(stderr, "NANO_CPU_GROUPED_Q8 active %s K=1024\n", qkv ? "qkv" : "gate_up");
        reported[qkv] = true;
    }
    return true;
}
#endif

namespace {
// Matrix dimensions are public for inexpensive internal views. Reject a
// malformed extent before a pointer is passed to BLAS or a GPU dispatcher.
bool valid_linear_input(const Matrix& x) {
    return x.rows >= 0 && x.cols > 0 &&
           size_t(x.rows) <= x.data.max_size()/size_t(x.cols) &&
           x.data.size() == size_t(x.rows)*size_t(x.cols);
}

// Higher-rank convolution weights are valid only when their trailing
// dimensions really flatten to the input row width, not merely when the
// backing vector happens to have a matching element count.
bool valid_linear_weight(const Tensor& w, int input_cols, size_t elements) {
    if (w.shape.size() < 2 || w.shape[0] <= 0 || input_cols <= 0) return false;
    size_t width = 1;
    for (size_t i = 1; i < w.shape.size(); ++i) {
        if (w.shape[i] <= 0 || width > std::numeric_limits<size_t>::max()/size_t(w.shape[i]))
            return false;
        width *= size_t(w.shape[i]);
    }
    return width == size_t(input_cols) &&
           size_t(w.shape[0]) <= std::numeric_limits<size_t>::max()/width &&
           elements == size_t(w.shape[0])*width;
}
} // namespace

Matrix linear(const Matrix& x, const Tensor& w, const Tensor* bias) {
    size_t elements = w.data.size();
#ifdef NANO_CUDA
    if (w.packed()) elements = w.q8_elements;
#endif
    if (!valid_linear_input(x) || !valid_linear_weight(w, x.cols, elements) ||
        (bias && bias->data.size() != size_t(w.shape[0])))
        throw std::runtime_error("Invalid linear dimensions or backing storage");
    Matrix y(x.rows, w.shape[0]);
    if (x.rows == 0) return y; // Valid empty batch; no BLAS/GPU call.
#ifdef NANO_CUDA
    if (w.resident && cuda_linear(x,w,bias,y)) return y;
    if (w.packed()) throw std::runtime_error("CUDA Q8 linear dispatch failed");
#endif
#ifdef NANO_VULKAN
    if (w.resident && vulkan_linear(x,w,bias,y)) return y;
#endif
    if (x.rows==1) {
        // Single-token decoder steps are matrix-vector products: route them to
        // SGEMV instead of the general GEMM panel path.
#ifdef NANO_Q8
        if (cacheable_cpu_q8(w) && w.shape[1] == x.cols && q8_supported()) {
            q8_matvec(*quantized(w), x.data.data(), y.data.data());
        } else
#endif
        {
            cblas_sgemv(CblasRowMajor,CblasNoTrans,y.cols,x.cols,1.0f,
                        w.data.data(),x.cols,x.data.data(),1,0.0f,y.data.data(),1);
        }
    } else {
#ifdef NANO_PANEL
        static const bool panel_disabled = std::getenv("NANO_NO_PANEL") != nullptr || std::getenv("NANO_PANEL") == nullptr;
        const bool panel_shape = y.cols % 8 == 0 && x.cols >= 128 &&
                                 ((x.rows >= 16 && x.rows <= 256) ||
                                  (x.rows > 256 && x.rows <= 512 && x.cols <= 1024));
        if (!panel_disabled && panel_shape && cacheable_cpu_q8(w) &&
                w.shape[1] == x.cols && q8_supported()) {
            panel_gemm(*panel_quantized(w), x.data.data(), y.data.data(), x.rows, y.cols, x.cols,
                       openblas_get_num_threads());
        } else
#endif
        {
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,x.rows,y.cols,x.cols,1,
                        x.data.data(),x.cols,w.data.data(),x.cols,0,y.data.data(),y.cols);
        }
    }
    if (bias)
        for (int t=0; t<y.rows; ++t)
            for (int j=0; j<y.cols; ++j) y.row(t)[j] += bias->data[j];
    return y;
}

bool panel_gate_up_silu(const Matrix& x, const Tensor& wg, const Tensor& wu,
                        const Tensor& bg, const Tensor& bu, Matrix& y) {
    // This optional path assigns y before evaluating its inputs. An aliased
    // output or malformed Matrix must decline without mutating the caller.
    if (&x == &y || !valid_linear_input(x)) return false;
#ifdef NANO_CUDA
    if (wg.packed() || wu.packed()) return false;
#endif
#ifdef NANO_PANEL
    static const bool panel_disabled = std::getenv("NANO_NO_PANEL") != nullptr || std::getenv("NANO_PANEL") == nullptr;
    if (panel_disabled || !q8_supported()) return false;
    if (wg.shape.size() != 2 || wu.shape != wg.shape ||
        !cacheable_cpu_q8(wg) || !cacheable_cpu_q8(wu)) return false;
    if (x.cols != wg.shape[1] || wg.shape[0] % 8 != 0 || wg.shape[1] < 128) return false;
    if (x.rows < 16 || x.rows > 512) return false;
    if (bg.data.size() != static_cast<std::size_t>(wg.shape[0]) ||
        bu.data.size() != static_cast<std::size_t>(wg.shape[0])) return false;
    const auto pg = panel_quantized(wg);
    const auto pu = panel_quantized(wu);
    const int M = x.rows, N = wg.shape[0], K = x.cols;
    const int G = (K + 63) / 64;
    const int NB8 = (N + 7) / 8;
    y = Matrix(M, N);
#pragma omp parallel for schedule(static) num_threads(openblas_get_num_threads()) if (NB8 > 1)
    for (int nb = 0; nb < NB8; ++nb) {
        const int8_t* bgpanel = pg->data.data() + static_cast<std::size_t>(nb) * K * 8;
        const float* sgs = pg->scales.data() + static_cast<std::size_t>(nb) * G * 8;
        const int8_t* bupanel = pu->data.data() + static_cast<std::size_t>(nb) * K * 8;
        const float* sus = pu->scales.data() + static_cast<std::size_t>(nb) * G * 8;
        const float* biasg = bg.data.data() + nb * 8;
        const float* biasu = bu.data.data() + nb * 8;
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int mc = std::min(8, M - m0);
            const float* arows[8];
            float* orows[8];
            for (int m = 0; m < mc; ++m) {
                arows[m] = x.data.data() + static_cast<std::size_t>(m0 + m) * K;
                orows[m] = y.data.data() + static_cast<std::size_t>(m0 + m) * N + nb * 8;
            }
            if (mc == 8) {
                panel_micro_fused8_epi<8>(arows, bgpanel, sgs, bupanel, sus, biasg, biasu, orows, K, G);
            } else {
                int done = 0;
                if (mc >= 4) { panel_micro_fused8_epi<4>(arows, bgpanel, sgs, bupanel, sus, biasg, biasu, orows, K, G); done = 4; }
                for (int m = done; m < mc; ++m) {
                    const float* ar[1] = {arows[m]};
                    float* orr[1] = {orows[m]};
                    panel_micro_fused8_epi<1>(ar, bgpanel, sgs, bupanel, sus, biasg, biasu, orr, K, G);
                }
            }
        }
    }
    return true;
#else
    (void)x; (void)wg; (void)wu; (void)bg; (void)bu; (void)y;
    return false;
#endif
}

}
