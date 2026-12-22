#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include "tokenizer.hpp"
#include "gguf_loader.hpp"
#include "json.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>

namespace hf {

namespace {

// Exact Qwen4 BPE pre-tokenization regex from tokenization_qwen4.py
static constexpr const char* QWEN4_PAT_STR =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+"
    "|\\p{N}"
    "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
    "|\\s*[\\r\\n]+"
    "|\\s+(?!\\S)"
    "|\\s+";

// Exact Tekken-num3 BPE pre-tokenization regex from llama-vocab.cpp:464 (Spec §3.8)
static constexpr const char* TEKKEN_NUM3_PAT_STR =
    "[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))*((?=[\\p{L}\\p{M}])([^A-Z]))+"
    "|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))+((?=[\\p{L}\\p{M}])([^A-Z]))*"
    "|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))"
    "|\\p{N}{1,2}"
    "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*"
    "|\\s*[\\r\\n]+"
    "|\\s+(?!\\S)"
    "|\\s+";

// Legacy Tekken pre-tokenization regex (single-digit numbers)
static constexpr const char* TEKKEN_PAT_STR =
    "[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))*((?=[\\p{L}\\p{M}])([^A-Z]))+"
    "|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))+((?=[\\p{L}\\p{M}])([^A-Z]))*"
    "|\\p{N}"
    "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*"
    "|\\s*[\\r\\n]+"
    "|\\s+(?!\\S)"
    "|\\s+";

static std::string base64_decode(std::string_view in) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::string out;
    out.reserve((in.size() * 3) / 4);
    int val = 0, valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        int d = T[c];
        if (d == -1) continue;
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<char>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

} // namespace

Qwen4Tokenizer::~Qwen4Tokenizer() {
    if (regex_) {
        pcre2_code_free(regex_);
        regex_ = nullptr;
    }
}

void Qwen4Tokenizer::load(const std::string& model_dir) {
    if (regex_) {
        pcre2_code_free(regex_);
        regex_ = nullptr;
    }
    encoder_.clear();
    decoder_.clear();
    is_special_.clear();
    specials_.clear();

    // 1. Compile PCRE2 UTF-8 / UCP regex + JIT
    int errcode = 0;
    PCRE2_SIZE erroff = 0;
    regex_ = pcre2_compile(
        reinterpret_cast<PCRE2_SPTR>(QWEN4_PAT_STR),
        PCRE2_ZERO_TERMINATED,
        PCRE2_UTF | PCRE2_UCP,
        &errcode, &erroff, nullptr);
    if (!regex_) {
        throw std::runtime_error("Qwen4Tokenizer: PCRE2 compile failed at offset " + std::to_string(erroff));
    }
    regex_jit_ = (pcre2_jit_compile(regex_, PCRE2_JIT_COMPLETE) == 0);

    // 2. Load tiktoken.model (248,044 base BPE ranks)
    std::string tk_path = model_dir + "/tiktoken.model";
    std::ifstream tkf(tk_path);
    if (!tkf) {
        throw std::runtime_error("Qwen4Tokenizer: cannot open " + tk_path);
    }

    decoder_.resize(vocab_size_);
    is_special_.assign(vocab_size_, false);
    encoder_.reserve(vocab_size_ * 2);

    std::string line;
    int max_id = 0;
    int base_count = 0;
    while (std::getline(tkf, line)) {
        if (line.empty()) continue;
        size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::string raw = base64_decode(std::string_view(line.data(), sp));
        int32_t rank = std::stoi(line.substr(sp + 1));
        if (rank >= static_cast<int32_t>(decoder_.size())) {
            decoder_.resize(rank + 1);
            is_special_.resize(rank + 1, false);
        }
        encoder_[raw] = rank;
        decoder_[rank] = std::move(raw);
        if (rank > max_id) max_id = rank;
        ++base_count;
    }

    // 3. Load special tokens from tokenizer_config.json
    std::string cfg_path = model_dir + "/tokenizer_config.json";
    std::ifstream cf(cfg_path);
    if (!cf) {
        throw std::runtime_error("Qwen4Tokenizer: cannot open " + cfg_path);
    }
    auto j = nlohmann::json::parse(cf);
    if (j.contains("added_tokens_decoder")) {
        for (auto it = j["added_tokens_decoder"].begin(); it != j["added_tokens_decoder"].end(); ++it) {
            int32_t id = std::stoi(it.key());
            std::string content = it.value().at("content").get<std::string>();
            if (id >= static_cast<int32_t>(decoder_.size())) {
                decoder_.resize(id + 1);
                is_special_.resize(id + 1, false);
            }
            decoder_[id] = content;
            is_special_[id] = true;
            specials_.emplace_back(content, id);
            if (content == "<|endoftext|>") eot_id_ = id;
            else if (content == "<|im_start|>") im_start_id_ = id;
            else if (content == "<|im_end|>") { im_end_id_ = id; eos_id_ = id; }
            else if (content == "<think>") think_o_id_ = id;
            else if (content == "</think>") think_c_id_ = id;
            if (id > max_id) max_id = id;
        }
    }
    vocab_size_ = std::max(vocab_size_, max_id + 1);

    // Sort specials longest-first so greedy scan matches longest token cleanly
    std::sort(specials_.begin(), specials_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    std::fprintf(stderr, "[Tokenizer] Loaded %d base BPE tokens + %zu special tokens (pure C++20 PCRE2)\n",
                 base_count, specials_.size());
}

namespace {

// Decode GPT-2 byte-level BPE unicode string (e.g. "Ġhello" -> " hello") back to raw bytes.
static std::string decode_gpt2_byte_unicode(const std::string& s) {
    // Build inverse table once: unicode codepoint -> original byte [0..255]
    static const auto inv = []() {
        std::unordered_map<uint32_t, uint8_t> m;
        bool direct[256] = {};
        auto add_range = [&](int lo, int hi) {
            for (int b = lo; b <= hi; ++b) {
                direct[b] = true;
                m[uint32_t(b)] = uint8_t(b);
            }
        };
        add_range(33, 126);   // '!'..'~'
        add_range(161, 172);  // '¡'..'¬'
        add_range(174, 255);  // '®'..'ÿ'
        uint32_t n = 0;
        for (int b = 0; b < 256; ++b) {
            if (!direct[b]) {
                m[256u + n] = uint8_t(b);
                ++n;
            }
        }
        return m;
    }();

    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        uint8_t c0 = static_cast<uint8_t>(s[i]);
        uint32_t cp = 0;
        size_t step = 1;
        if (c0 < 0x80) {
            cp = c0;
            step = 1;
        } else if ((c0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((uint32_t(c0 & 0x1F)) << 6) | (uint32_t(uint8_t(s[i + 1]) & 0x3F));
            step = 2;
        } else if ((c0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((uint32_t(c0 & 0x0F)) << 12) |
                 ((uint32_t(uint8_t(s[i + 1]) & 0x3F)) << 6) |
                 (uint32_t(uint8_t(s[i + 2]) & 0x3F));
            step = 3;
        } else if ((c0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((uint32_t(c0 & 0x07)) << 18) |
                 ((uint32_t(uint8_t(s[i + 1]) & 0x3F)) << 12) |
                 ((uint32_t(uint8_t(s[i + 2]) & 0x3F)) << 6) |
                 (uint32_t(uint8_t(s[i + 3]) & 0x3F));
            step = 4;
        } else {
            out.push_back(static_cast<char>(c0));
            ++i;
            continue;
        }
        auto it = inv.find(cp);
        if (it != inv.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(s, i, step);
        }
        i += step;
    }
    return out;
}

} // namespace

void Qwen4Tokenizer::load_from_gguf(const GgufLoader& gguf) {
    if (regex_) {
        pcre2_code_free(regex_);
        regex_ = nullptr;
    }
    encoder_.clear();
    decoder_.clear();
    is_special_.clear();
    specials_.clear();
    pre_type_ = gguf.get_string("tokenizer.ggml.pre", "");
    bos_id_ = -1;
    eot_id_ = -1;
    im_start_id_ = -1;
    im_end_id_ = -1;
    eos_id_ = -1;
    think_o_id_ = -1;
    think_c_id_ = -1;

    const char* pat = QWEN4_PAT_STR;
    if (pre_type_ == "tekken-num3") {
        pat = TEKKEN_NUM3_PAT_STR;
    } else if (pre_type_ == "tekken" || pre_type_ == "pixtral") {
        pat = TEKKEN_PAT_STR;
    }

    int errcode = 0;
    PCRE2_SIZE erroff = 0;
    regex_ = pcre2_compile(
        reinterpret_cast<PCRE2_SPTR>(pat),
        PCRE2_ZERO_TERMINATED,
        PCRE2_UTF | PCRE2_UCP,
        &errcode, &erroff, nullptr);
    if (!regex_) {
        throw std::runtime_error("Qwen4Tokenizer: PCRE2 compile failed at offset " + std::to_string(erroff));
    }
    regex_jit_ = (pcre2_jit_compile(regex_, PCRE2_JIT_COMPLETE) == 0);

    auto tokens = gguf.read_string_array("tokenizer.ggml.tokens");
    if (tokens.empty()) {
        throw std::runtime_error("Qwen4Tokenizer: GGUF missing tokenizer.ggml.tokens");
    }
    auto ttypes = gguf.read_i32_array("tokenizer.ggml.token_type");

    const int n_vocab = static_cast<int>(tokens.size());
    vocab_size_ = n_vocab;
    decoder_.resize(static_cast<size_t>(n_vocab));
    is_special_.assign(static_cast<size_t>(n_vocab), false);
    encoder_.reserve(static_cast<size_t>(n_vocab) * 2);

    int base_count = 0;
    for (int id = 0; id < n_vocab; ++id) {
        const int tt = (id < static_cast<int>(ttypes.size())) ? ttypes[id] : 1;
        const bool special = (tt == 3 || tt == 4); // CONTROL=3, USER_DEFINED=4
        if (special) {
            decoder_[id] = tokens[id];
            is_special_[id] = true;
            specials_.emplace_back(tokens[id], id);
            if (tokens[id] == "<|endoftext|>") eot_id_ = id;
            else if (tokens[id] == "<|im_start|>") im_start_id_ = id;
            else if (tokens[id] == "<|im_end|>") { im_end_id_ = id; eos_id_ = id; }
            else if (tokens[id] == "<s>" && bos_id_ < 0) bos_id_ = id;
            else if (tokens[id] == "</s>" && eos_id_ < 0) eos_id_ = id;
            else if (tokens[id] == "<think>" || tokens[id] == "[THINK]") think_o_id_ = id;
            else if (tokens[id] == "</think>" || tokens[id] == "[/THINK]") think_c_id_ = id;
        } else {
            std::string raw = decode_gpt2_byte_unicode(tokens[id]);
            encoder_[raw] = id;
            decoder_[id] = std::move(raw);
            ++base_count;
        }
    }

    const int64_t g_bos = gguf.get_int("tokenizer.ggml.bos_token_id", -1);
    if (g_bos >= 0) bos_id_ = g_bos;
    const int64_t g_eos = gguf.get_int("tokenizer.ggml.eos_token_id", -1);
    if (g_eos >= 0) eos_id_ = g_eos;
    if (eot_id_ < 0 && eos_id_ >= 0) eot_id_ = eos_id_;

    std::sort(specials_.begin(), specials_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    std::fprintf(stderr, "[Tokenizer] Loaded %d base BPE tokens + %zu special tokens from GGUF (pre=%s, bos=%lld, eos=%lld)\n",
                 base_count, specials_.size(), pre_type_.c_str(), (long long)bos_id_, (long long)eos_id_);
}

void Qwen4Tokenizer::bpe_encode_piece(std::string_view piece, std::vector<int64_t>& out) const {
    if (piece.empty()) return;

    // Fast path: whole piece already in vocab (zero-allocation transparent lookup)!
    auto full_it = encoder_.find(piece);
    if (full_it != encoder_.end()) {
        out.push_back(full_it->second);
        return;
    }

    // Standard tiktoken byte-pair merge over boundary indices [0, 1, ..., N]
    constexpr int32_t INF_RANK = std::numeric_limits<int32_t>::max();
    const size_t n = piece.size();
    std::string key;

    // Fast O(N log N) doubly-linked list + min-heap for long unbroken pieces (base64, minified JS/URLs)
    // Produces 100% bit-exact identical merges (tie-broken by leftmost start position) to the O(N^2) loop!
    if (n > 128) {
        struct Node {
            size_t start;
            size_t end;
            int32_t prev;
            int32_t next;
            int32_t rank;
            bool alive;
        };
        std::vector<Node> nodes(n);
        for (size_t i = 0; i < n; ++i) {
            nodes[i] = {i, i + 1, static_cast<int32_t>(i) - 1,
                        (i + 1 < n) ? static_cast<int32_t>(i + 1) : -1, INF_RANK, true};
        }
        auto pair_rank_idx = [&](int32_t idx) -> int32_t {
            if (idx < 0 || !nodes[idx].alive) return INF_RANK;
            int32_t nx = nodes[idx].next;
            if (nx < 0 || !nodes[nx].alive) return INF_RANK;
            key.assign(piece.data() + nodes[idx].start, nodes[nx].end - nodes[idx].start);
            auto it = encoder_.find(key);
            return (it != encoder_.end()) ? it->second : INF_RANK;
        };
        struct HeapItem {
            int32_t rank;
            int32_t idx;
            bool operator>(const HeapItem& o) const {
                return (rank != o.rank) ? (rank > o.rank) : (idx > o.idx);
            }
        };
        std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
        for (size_t i = 0; i + 1 < n; ++i) {
            int32_t r = pair_rank_idx(static_cast<int32_t>(i));
            nodes[i].rank = r;
            if (r != INF_RANK) pq.push({r, static_cast<int32_t>(i)});
        }
        while (!pq.empty()) {
            auto [r, idx] = pq.top();
            pq.pop();
            if (!nodes[idx].alive || nodes[idx].rank != r) continue;
            int32_t nx = nodes[idx].next;
            if (nx < 0 || !nodes[nx].alive) continue;

            // Merge `idx` and `nx`
            nodes[idx].end = nodes[nx].end;
            nodes[nx].alive = false;
            int32_t nnx = nodes[nx].next;
            nodes[idx].next = nnx;
            if (nnx >= 0) nodes[nnx].prev = idx;

            // Recompute pair ranks for `prev` and `idx`
            int32_t pv = nodes[idx].prev;
            if (pv >= 0 && nodes[pv].alive) {
                int32_t pr = pair_rank_idx(pv);
                nodes[pv].rank = pr;
                if (pr != INF_RANK) pq.push({pr, pv});
            }
            int32_t nr = pair_rank_idx(idx);
            nodes[idx].rank = nr;
            if (nr != INF_RANK) pq.push({nr, idx});
        }
        for (int32_t cur = 0; cur >= 0; cur = nodes[cur].next) {
            key.assign(piece.data() + nodes[cur].start, nodes[cur].end - nodes[cur].start);
            auto it = encoder_.find(key);
            if (it != encoder_.end()) out.push_back(it->second);
        }
        return;
    }

    struct Part { size_t start; int32_t rank; };
    std::vector<Part> parts(n + 1);
    for (size_t i = 0; i <= n; ++i) parts[i] = {i, INF_RANK};

    auto pair_rank = [&](size_t idx) -> int32_t {
        if (idx + 2 >= parts.size()) return INF_RANK;
        key.assign(piece.data() + parts[idx].start, parts[idx + 2].start - parts[idx].start);
        auto it = encoder_.find(key);
        return (it != encoder_.end()) ? it->second : INF_RANK;
    };

    for (size_t i = 0; i + 2 < parts.size(); ++i) {
        parts[i].rank = pair_rank(i);
    }

    while (parts.size() > 2) {
        int32_t best_rank = INF_RANK;
        size_t best_idx = 0;
        for (size_t i = 0; i + 2 < parts.size(); ++i) {
            if (parts[i].rank < best_rank) {
                best_rank = parts[i].rank;
                best_idx = i;
            }
        }
        if (best_rank == INF_RANK) break;

        // Merge parts[best_idx] and parts[best_idx + 1] by erasing boundary best_idx + 1
        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
        if (best_idx > 0) parts[best_idx - 1].rank = pair_rank(best_idx - 1);
        parts[best_idx].rank = pair_rank(best_idx);
    }

    for (size_t i = 0; i + 1 < parts.size(); ++i) {
        key.assign(piece.data() + parts[i].start, parts[i + 1].start - parts[i].start);
        auto it = encoder_.find(key);
        if (it != encoder_.end()) {
            out.push_back(it->second);
        }
    }
}

size_t find_invalid_utf8(std::string_view s) {
    const auto* p = reinterpret_cast<const unsigned char*>(s.data());
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char b0 = p[i];
        if (b0 < 0x80) {
            ++i;
            continue;
        }
        if (b0 >= 0xC2 && b0 <= 0xDF) {
            if (i + 1 >= n || (p[i + 1] & 0xC0) != 0x80) return i;
            i += 2;
        } else if (b0 >= 0xE0 && b0 <= 0xEF) {
            if (i + 2 >= n) return i;
            const unsigned char b1 = p[i + 1], b2 = p[i + 2];
            if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) return i;
            if (b0 == 0xE0 && b1 < 0xA0) return i; // overlong
            if (b0 == 0xED && b1 >= 0xA0) return i; // UTF-16 surrogate U+D800..U+DFFF
            i += 3;
        } else if (b0 >= 0xF0 && b0 <= 0xF4) {
            if (i + 3 >= n) return i;
            const unsigned char b1 = p[i + 1], b2 = p[i + 2], b3 = p[i + 3];
            if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80) return i;
            if (b0 == 0xF0 && b1 < 0x90) return i; // overlong
            if (b0 == 0xF4 && b1 > 0x8F) return i; // > U+10FFFF
            i += 4;
        } else {
            return i;
        }
    }
    return n;
}

void Qwen4Tokenizer::encode_ordinary(std::string_view text, std::vector<int64_t>& out) const {
    if (text.empty()) return;
    out.reserve(out.size() + text.size() / 3 + 16);
    pcre2_match_data* md = pcre2_match_data_create_from_pattern(regex_, nullptr);
    size_t span_pos = 0;

    // Validate UTF-8 once per valid span in linear O(N) time and run PCRE2 with
    // PCRE2_NO_UTF_CHECK so matching a 100K-token prompt doesn't re-validate the
    // entire subject buffer on every match (which was O(N^2), ~7.8s at 111K tokens).
    while (span_pos < text.size()) {
        const std::string_view rem = text.substr(span_pos);
        const size_t valid_len = find_invalid_utf8(rem);
        if (valid_len > 0) {
            const std::string_view span = rem.substr(0, valid_len);
            const PCRE2_SPTR subj = reinterpret_cast<PCRE2_SPTR>(span.data());
            const PCRE2_SIZE len = span.size();
            PCRE2_SIZE offset = 0;
            while (offset < len) {
                int rc = regex_jit_
                    ? pcre2_jit_match(regex_, subj, len, offset, PCRE2_NO_UTF_CHECK, md, nullptr)
                    : pcre2_match(regex_, subj, len, offset, PCRE2_NO_UTF_CHECK, md, nullptr);
                if (rc < 0) {
                    bpe_encode_piece(span.substr(offset, 1), out);
                    ++offset;
                    continue;
                }
                PCRE2_SIZE* ov = pcre2_get_ovector_pointer(md);
                PCRE2_SIZE m0 = ov[0], m1 = ov[1];
                if (m0 > offset) {
                    bpe_encode_piece(span.substr(offset, m0 - offset), out);
                }
                if (m1 > m0) {
                    bpe_encode_piece(span.substr(m0, m1 - m0), out);
                    offset = m1;
                } else {
                    ++offset;
                }
            }
            span_pos += valid_len;
        }
        if (span_pos < text.size()) {
            // Single invalid UTF-8 byte fallback
            bpe_encode_piece(text.substr(span_pos, 1), out);
            ++span_pos;
        }
    }
    pcre2_match_data_free(md);
}

int64_t Qwen4Tokenizer::special_token_id(std::string_view name) const {
    for (const auto& [sp_str, sp_id] : specials_) {
        if (sp_str == name) return static_cast<int64_t>(sp_id);
    }
    return -1;
}

std::vector<int64_t> Qwen4Tokenizer::tokenize_segment(std::string_view text, bool allow_special) const {
    std::vector<int64_t> out;
    if (text.empty()) return out;

    if (!allow_special) {
        encode_ordinary(text, out);
        return out;
    }

    // Scan for earliest occurrence of any special token
    size_t pos = 0;
    while (pos < text.size()) {
        size_t best_pos = std::string::npos;
        size_t best_len = 0;
        int32_t best_id = -1;

        for (const auto& [sp_str, sp_id] : specials_) {
            size_t found = text.find(sp_str, pos);
            if (found != std::string::npos) {
                if (found < best_pos || (found == best_pos && sp_str.size() > best_len)) {
                    best_pos = found;
                    best_len = sp_str.size();
                    best_id = sp_id;
                }
            }
        }

        if (best_pos == std::string::npos) {
            encode_ordinary(text.substr(pos), out);
            break;
        }
        if (best_pos > pos) {
            encode_ordinary(text.substr(pos, best_pos - pos), out);
        }
        out.push_back(best_id);
        pos = best_pos + best_len;
    }
    return out;
}

std::string Qwen4Tokenizer::decode(const std::vector<int64_t>& ids, bool skip_special_tokens) const {
    std::string out;
    for (int64_t id : ids) {
        if (id >= 0 && id < static_cast<int64_t>(decoder_.size())) {
            if (skip_special_tokens && is_special_[static_cast<size_t>(id)]) continue;
            out += decoder_[static_cast<size_t>(id)];
        }
    }
    return out;
}

std::string Qwen4Tokenizer::decode_one(int64_t id, bool skip_special_tokens) const {
    if (id < 0 || id >= static_cast<int64_t>(decoder_.size())) return {};
    if (skip_special_tokens && is_special_[static_cast<size_t>(id)]) return {};
    return decoder_[static_cast<size_t>(id)];
}

// ============================================================================
// Streaming UTF-8 incomplete-sequence buffer
// ============================================================================
std::string Utf8StreamDecoder::push(std::string_view bytes) {
    pending_.append(bytes.data(), bytes.size());
    size_t valid_end = 0;
    size_t i = 0;
    while (i < pending_.size()) {
        const unsigned char c = static_cast<unsigned char>(pending_[i]);
        size_t need = 1;
        if ((c & 0x80) == 0x00) need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else {
            // A stray continuation byte is not the start of anything. Emitting it put
            // invalid UTF-8 into the response text, and the JSON serializer refused
            // the whole reply (HTTP 500).
            pending_.erase(i, 1);
            continue;
        }

        if (i + need > pending_.size()) break; // incomplete trailing codepoint -> hold in pending_
        i += need;
        valid_end = i;
    }
    std::string emit = pending_.substr(0, valid_end);
    pending_.erase(0, valid_end);
    return emit;
}

std::string Utf8StreamDecoder::flush() {
    // push() only ever holds back an incomplete trailing codepoint. A generation that
    // stopped in the middle of one leaves bytes that are not text: drop them.
    pending_.clear();
    return std::string();
}

} // namespace hf
