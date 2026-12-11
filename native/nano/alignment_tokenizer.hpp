#pragma once

#include <nlohmann/json.hpp>
#include <unicode/ubrk.h>
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <unicode/utf8.h>
#include <unicode/utext.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nano::alignment_detail {

inline constexpr std::string_view word_marker = "\xe2\x96\x81";

inline UChar32 next_character(std::string_view text, int32_t& offset) {
    UChar32 codepoint;
    U8_NEXT(reinterpret_cast<const uint8_t*>(text.data()), offset, int32_t(text.size()), codepoint);
    if (codepoint < 0) throw std::runtime_error("invalid UTF-8 in alignment transcript");
    return codepoint;
}

// The binary character map is the SentencePiece Darts double-array trie followed
// by NUL-terminated replacement strings. Its grapheme handling follows the
// Tokenizers Precompiled normalizer (huggingface/spm_precompiled, Apache-2.0).
class CharacterMap {
public:
    explicit CharacterMap(const std::string& base64) {
        constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string bytes;
        bytes.reserve(base64.size() * 3 / 4);
        uint32_t bits = 0;
        int bit_count = 0;
        for (char ch : base64) {
            if (ch == '=') break;
            const auto value = alphabet.find(ch);
            if (value == std::string_view::npos) invalid_map();
            bits = (bits << 6) | uint32_t(value);
            bit_count += 6;
            if (bit_count >= 8) {
                bit_count -= 8;
                bytes.push_back(char((bits >> bit_count) & 0xff));
            }
        }
        if (bytes.size() < 9) invalid_map();
        const auto trie_bytes = little_endian(bytes.data());
        if (!trie_bytes || trie_bytes % 4 || trie_bytes >= bytes.size() - 4 || bytes.back() != '\0') invalid_map();
        trie.reserve(trie_bytes / 4);
        for (size_t i = 4; i < 4 + size_t(trie_bytes); i += 4)
            trie.push_back(little_endian(bytes.data() + i));
        replacements = bytes.substr(4 + size_t(trie_bytes));
    }

    std::string normalize(std::string_view text) const {
        if (text.empty()) return {};
        if (text.size() > size_t(std::numeric_limits<int32_t>::max()))
            throw std::runtime_error("alignment transcript is too large");

        UErrorCode status = U_ZERO_ERROR;
        std::unique_ptr<UBreakIterator, decltype(&ubrk_close)> breaks(
            ubrk_open(UBRK_CHARACTER, "root", nullptr, 0, &status), ubrk_close);
        std::unique_ptr<UText, decltype(&utext_close)> utf8(
            utext_openUTF8(nullptr, text.data(), int64_t(text.size()), &status), utext_close);
        ubrk_setUText(breaks.get(), utf8.get(), &status);
        if (U_FAILURE(status)) throw std::runtime_error("initialize alignment tokenizer Unicode segmentation");

        std::string output;
        output.reserve(text.size());
        int32_t begin = ubrk_first(breaks.get());
        for (int32_t end = ubrk_next(breaks.get()); end != UBRK_DONE; begin = end, end = ubrk_next(breaks.get())) {
            const auto grapheme = text.substr(begin, end - begin);
            if (grapheme.size() < 6) {
                if (const auto mapped = replacement(grapheme)) {
                    output.append(*mapped);
                    continue;
                }
            }
            for (int32_t next = 0, offset = 0; offset < int32_t(grapheme.size()); offset = next) {
                next_character(grapheme, next);
                const auto character = grapheme.substr(offset, next - offset);
                output.append(replacement(character).value_or(character));
            }
        }
        return output;
    }

private:
    std::vector<uint32_t> trie;
    std::string replacements;

    static uint32_t little_endian(const char* data) {
        const auto* bytes = reinterpret_cast<const uint8_t*>(data);
        return uint32_t(bytes[0]) | (uint32_t(bytes[1]) << 8) | (uint32_t(bytes[2]) << 16) |
               (uint32_t(bytes[3]) << 24);
    }

    [[noreturn]] static void invalid_map() { throw std::runtime_error("invalid Nano tokenizer character map"); }

    static size_t offset(uint32_t unit) { return size_t(unit >> 10) << ((unit & 0x200) ? 8 : 0); }

    std::optional<std::string_view> replacement(std::string_view text) const {
        size_t node = offset(trie.front());
        for (unsigned char byte : text) {
            if (byte == 0) break;
            node ^= byte;
            if (node >= trie.size()) invalid_map();
            const uint32_t unit = trie[node];
            if ((unit & 0x800000ff) != byte) break;
            node ^= offset(unit);
            if (unit & 0x100) {
                if (node >= trie.size()) invalid_map();
                const size_t begin = trie[node] & 0x7fffffff;
                const size_t end = replacements.find('\0', begin);
                if (end == std::string::npos) invalid_map();
                return std::string_view(replacements).substr(begin, end - begin);
            }
        }
        return std::nullopt;
    }
};

inline bool space(UChar32 cp) { return u_isUWhiteSpace(cp) || (cp >= 0x1c && cp <= 0x1f); }

inline bool numeral(UChar32 cp) { return u_charType(cp) == U_DECIMAL_DIGIT_NUMBER || u_charType(cp) == U_OTHER_NUMBER; }

inline std::string fold_for_alignment(std::string_view text) {
    UErrorCode status = U_ZERO_ERROR;
    const auto* nfkc = icu::Normalizer2::getNFKCInstance(status);
    if (U_FAILURE(status)) throw std::runtime_error("initialize alignment tokenizer NFKC normalization");
    const auto original = icu::UnicodeString::fromUTF8(icu::StringPiece(text.data(), int32_t(text.size())));
    auto normalized = nfkc->normalize(original, status);
    if (U_FAILURE(status)) throw std::runtime_error("normalize alignment transcript");
    normalized.foldCase();
    std::string result;
    normalized.toUTF8String(result);
    return result;
}

inline std::string filter_alignment_text(std::string_view text) {
    std::vector<UChar32> chars;
    for (int32_t i = 0; i < int32_t(text.size());) {
        const UChar32 cp = next_character(text, i);
        if (space(cp)) {
            if (chars.empty() || chars.back() != ' ') chars.push_back(' ');
        } else {
            chars.push_back(cp);
        }
    }
    icu::UnicodeString filtered;
    for (size_t i = 0; i < chars.size(); ++i) {
        const UChar32 cp = chars[i];
        if (cp == ' ') {
            if (!filtered.isEmpty()) filtered.append(cp);
            continue;
        }
        const bool decimal = (cp == '.' || cp == 0x66b) && i > 0 && i + 1 < chars.size() &&
                             numeral(chars[i - 1]) && numeral(chars[i + 1]);
        if (!decimal && (U_GET_GC_MASK(cp) & (U_GC_C_MASK | U_GC_P_MASK | U_GC_S_MASK))) continue;
        filtered.append(decimal ? UChar32('.') : cp);
    }
    while (!filtered.isEmpty() && filtered.charAt(filtered.length() - 1) == ' ')
        filtered.truncate(filtered.length() - 1);
    std::string result;
    filtered.toUTF8String(result);
    return result;
}

class Tokenizer {
public:
    Tokenizer(const std::string& path, bool alignment)
        : Tokenizer(read_json(path), alignment) {}

    int blank_id() const { return ids.at(std::string(word_marker)); }

    int max_id() const { return int(pieces.size()) - 1; }

    std::string normalize(std::string_view text) const {
        const auto filtered = alignment ? filter_alignment_text(text) : std::string(text);
        const auto normalized = characters.normalize(filtered);
        if (normalized.empty()) return {};
        std::string result(word_marker);
        for (char ch : normalized) {
            if (ch == ' ') result.append(word_marker);
            else result.push_back(ch);
        }
        return result;
    }

    std::vector<int> tokenize(std::string_view text) const {
        std::vector<int> tokens;
        size_t start = 0;
        for (size_t i = text.find('<'); i != std::string_view::npos; i = text.find('<', i + 1)) {
            const auto special = std::find_if(added.begin(), added.end(), [&](const std::string& token) {
                return text.substr(i, token.size()) == token;
            });
            if (special == added.end()) continue;
            encode_part(text.substr(start, i - start), tokens);
            tokens.push_back(ids.at(*special));
            start = i + special->size();
            i = start - 1;
        }
        encode_part(text.substr(start), tokens);
        return tokens;
    }

    std::string word(int id) const {
        const auto& piece = pieces.at(id);
        if (piece.size() == 6 && piece.compare(0, 3, "<0x") == 0 && piece.back() == '>') {
            const auto byte = std::stoi(piece.substr(3, 2), nullptr, 16);
            return byte < 128 ? std::string(1, char(byte)) : "\xef\xbf\xbd";
        }
        return piece.compare(0, word_marker.size(), word_marker) == 0 ? piece.substr(word_marker.size()) : piece;
    }

private:
    using Json = nlohmann::json;
    struct Merge { int rank, result; };
    CharacterMap characters;
    std::unordered_map<std::string, int> ids;
    std::unordered_map<uint64_t, Merge> merges;
    std::vector<std::string> pieces, added;
    std::array<int, 256> byte_ids{};
    bool alignment;

    static Json read_json(const std::string& path) {
        std::ifstream file(path);
        if (!file) throw std::runtime_error("cannot open Nano tokenizer " + path);
        return Json::parse(file);
    }

    static std::string character_map(const Json& tokenizer, bool alignment) {
        const auto& normalizer = tokenizer.at("normalizer");
        const auto& stages = normalizer.at("normalizers");
        const size_t offset = alignment ? 4 : 0;
        if (normalizer.at("type") != "Sequence" || stages.size() != offset + 3 ||
            stages.at(offset).at("type") != "Precompiled" || stages.at(offset + 1).at("type") != "Prepend" ||
            stages.at(offset + 1).at("prepend") != word_marker || stages.at(offset + 2).at("type") != "Replace" ||
            stages.at(offset + 2).at("pattern").at("String") != " " || stages.at(offset + 2).at("content") != word_marker)
            throw std::runtime_error("unsupported Nano tokenizer normalizer");
        if (alignment && (stages.at(0).at("pattern").at("Regex") != R"([\s\x{1C}-\x{1F}]+)" ||
                          stages.at(1).at("pattern").at("Regex") != R"((?<=[\p{Nd}\p{No}])\x{066B}(?=[\p{Nd}\p{No}]))" ||
                          stages.at(2).at("pattern").at("Regex") != R"([[\p{C}\p{P}\p{S}]&&[^.]]|\.(?![\p{Nd}\p{No}])|(?<![\p{Nd}\p{No}])\.)" ||
                          stages.at(0).at("content") != " " || stages.at(1).at("content") != "." ||
                          stages.at(2).at("content") != "" || stages.at(3).at("type") != "Strip" ||
                          stages.at(3).at("strip_left") != true || stages.at(3).at("strip_right") != true))
            throw std::runtime_error("unsupported Nano alignment tokenizer filtering");
        return stages.at(offset).at("precompiled_charsmap").get<std::string>();
    }

    static uint64_t pair_key(int left, int right) { return (uint64_t(left) << 32) | uint32_t(right); }

    explicit Tokenizer(const Json& tokenizer, bool alignment)
        : characters(character_map(tokenizer, alignment)), alignment(alignment) {
        const auto& model = tokenizer.at("model");
        if (model.at("type") != "BPE" || model.at("byte_fallback") != true || model.at("fuse_unk") != true ||
            model.at("ignore_merges") != false || !model.at("dropout").is_null() ||
            !model.at("continuing_subword_prefix").is_null() || !model.at("end_of_word_suffix").is_null() ||
            !tokenizer.at("pre_tokenizer").is_null())
            throw std::runtime_error("unsupported Nano tokenizer BPE model");
        for (const auto& entry : model.at("vocab").items()) {
            const int id = entry.value().get<int>();
            if (id < 0 || id >= 16384) throw std::runtime_error("invalid Nano tokenizer piece ID");
            if (id >= int(pieces.size())) pieces.resize(id + 1);
            if (!pieces[id].empty() || entry.key().empty()) throw std::runtime_error("invalid Nano tokenizer vocabulary");
            pieces[id] = entry.key();
            ids.emplace(entry.key(), id);
        }
        if (ids.at(model.at("unk_token").get<std::string>()) != 0)
            throw std::runtime_error("unsupported Nano unknown token");
        for (const auto& item : tokenizer.at("added_tokens")) {
            const auto token = item.at("content").get<std::string>();
            if (token.empty() || token.front() != '<' || item.at("normalized") != false || item.at("special") != true ||
                item.at("lstrip") != false || item.at("rstrip") != false || item.at("single_word") != false ||
                item.at("id") != ids.at(token))
                throw std::runtime_error("unsupported Nano added token");
            added.push_back(token);
        }
        std::sort(added.begin(), added.end(), [](const auto& a, const auto& b) { return a.size() > b.size(); });
        int rank = 0;
        for (const auto& item : model.at("merges")) {
            const auto left = item.at(0).get<std::string>();
            const auto right = item.at(1).get<std::string>();
            merges.emplace(pair_key(ids.at(left), ids.at(right)), Merge{rank++, ids.at(left + right)});
        }
        constexpr std::string_view hex = "0123456789ABCDEF";
        for (int byte = 0; byte < 256; ++byte)
            byte_ids[byte] = ids.at(std::string{'<', '0', 'x', hex[byte >> 4], hex[byte & 15], '>'});
    }

    void encode_part(std::string_view text, std::vector<int>& tokens) const {
        if (text.empty()) return;
        struct Symbol { int id, previous, next; };
        std::vector<Symbol> symbols;
        auto push = [&](int id) {
            const int index = int(symbols.size());
            symbols.push_back({id, index - 1, index + 1});
        };
        const auto normalized = normalize(text);
        for (int32_t next = 0, offset = 0; offset < int32_t(normalized.size()); offset = next) {
            next_character(normalized, next);
            const auto piece = normalized.substr(offset, next - offset);
            const auto id = ids.find(piece);
            if (id != ids.end()) push(id->second);
            else for (unsigned char byte : piece) push(byte_ids[byte]);
        }
        if (symbols.empty()) return;
        symbols.back().next = -1;

        // Merge the smallest rank, using the leftmost occurrence on ties.
        using Candidate = std::pair<int, int>;
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> pending;
        auto add_merge = [&](int left) {
            if (left < 0 || symbols[left].next < 0) return;
            const auto pair = pair_key(symbols[left].id, symbols[symbols[left].next].id);
            if (const auto match = merges.find(pair); match != merges.end()) pending.emplace(match->second.rank, left);
        };
        for (int i = 0; i + 1 < int(symbols.size()); ++i) add_merge(i);
        while (!pending.empty()) {
            const auto [rank, left] = pending.top();
            pending.pop();
            const int right = symbols[left].next;
            if (right < 0) continue;
            const auto match = merges.find(pair_key(symbols[left].id, symbols[right].id));
            if (match == merges.end() || match->second.rank != rank) continue;
            symbols[left].id = match->second.result;
            symbols[left].next = symbols[right].next;
            if (symbols[left].next >= 0) symbols[symbols[left].next].previous = left;
            symbols[right].next = -1;
            add_merge(symbols[left].previous);
            add_merge(left);
        }
        for (int i = 0; i >= 0; i = symbols[i].next) tokens.push_back(symbols[i].id);
    }
};

inline bool no_space_language(const std::string& language, std::string_view text) {
    if (language == "zh" || language == "ja") return true;
    if (!language.empty() && language != "auto") return false;
    if (text.size() > size_t(std::numeric_limits<int32_t>::max()))
        throw std::runtime_error("alignment transcript is too large");
    int letters = 0;
    int cj = 0;
    for (int32_t i = 0; i < int32_t(text.size());) {
        const UChar32 cp = next_character(text, i);
        if (!(U_GET_GC_MASK(cp) & U_GC_L_MASK)) continue;
        ++letters;
        if ((cp >= 0x4e00 && cp <= 0x9fff) || (cp >= 0x3400 && cp <= 0x4dbf) ||
            (cp >= 0x20000 && cp <= 0x2a6df) || (cp >= 0x2a700 && cp <= 0x2ceaf) ||
            (cp >= 0xf900 && cp <= 0xfaff) || (cp >= 0x2f800 && cp <= 0x2fa1f) ||
            (cp >= 0x3040 && cp <= 0x30ff) || (cp >= 0x31f0 && cp <= 0x31ff) ||
            (cp >= 0xff66 && cp <= 0xff9f)) ++cj;
    }
    return int64_t(cj) * 2 > letters;
}

} // namespace nano::alignment_detail
