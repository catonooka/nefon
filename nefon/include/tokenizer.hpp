#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>
#include <unordered_map>

struct pcre2_real_code_8;
typedef struct pcre2_real_code_8 pcre2_code_8;

namespace hf {

// Returns the byte offset of the first invalid UTF-8 byte sequence in `s`,
// or `s.size()` if the entire string is valid RFC 3629 UTF-8.
size_t find_invalid_utf8(std::string_view s);

// Transparent string hash so unordered_map::find accepts std::string_view directly.
struct TransparentStringHash {
    using is_transparent = void;
    std::size_t operator()(std::string_view s) const noexcept {
        return std::hash<std::string_view>{}(s);
    }
};
struct TransparentStringEq {
    using is_transparent = void;
    bool operator()(std::string_view a, std::string_view b) const noexcept { return a == b; }
};

class GgufLoader;

// 100% Pure C++20 Qwen4 BPE Tokenizer (zero Python at runtime).
// Loads tiktoken.model (248,044 base BPE ranks) + tokenizer_config.json (276 special tokens),
// or directly from GGUF tokenizer.ggml.tokens / tokenizer.ggml.token_type metadata,
// and pre-tokenizes with PCRE2 UTF-8/UCP matching tokenization_qwen4.py bit-for-bit.
class Qwen4Tokenizer {
public:
    Qwen4Tokenizer() = default;
    ~Qwen4Tokenizer();

    Qwen4Tokenizer(const Qwen4Tokenizer&) = delete;
    Qwen4Tokenizer& operator=(const Qwen4Tokenizer&) = delete;

    void load(const std::string& model_dir);
    void load_from_gguf(const GgufLoader& gguf);

    // Matches Qwen4Tokenizer.tokenize_segment(text, allow_special)
    std::vector<int64_t> tokenize_segment(std::string_view text, bool allow_special = false) const;

    // Decode token IDs to UTF-8 string
    std::string decode(const std::vector<int64_t>& ids, bool skip_special_tokens = false) const;
    std::string decode_one(int64_t id, bool skip_special_tokens = false) const;

    int64_t bos_token_id() const { return bos_id_; }
    int64_t eos_token_id() const { return eos_id_; }       // <|im_end|> = 248046 (or </s> = 2)
    int64_t eot_token_id() const { return eot_id_; }       // <|endoftext|> = 248044
    int64_t im_start_id()  const { return im_start_id_; }  // 248045
    int64_t im_end_id()    const { return im_end_id_; }    // 248046
    int64_t think_open_id()  const { return think_o_id_; } // 248068 (or [THINK] = 34)
    int64_t think_close_id() const { return think_c_id_; } // 248069 (or [/THINK] = 35)
    int vocab_size() const { return vocab_size_; }
    const std::string& pre_type() const { return pre_type_; }

    // Look up a special token's ID by its literal string (e.g. "<|image_pad|>").
    // Returns -1 when the token is not present in tokenizer_config.json.
    int64_t special_token_id(std::string_view name) const;

    bool is_stop_token(int64_t id) const {
        return id == eos_id_ || id == im_end_id_ || id == eot_id_;
    }

    // BPE-encode a single pre-tokenized piece (no special-token handling).
    void bpe_encode_piece(std::string_view piece, std::vector<int64_t>& out) const;

    // Encode ordinary text (no special tokens) into token IDs.
    void encode_ordinary(std::string_view text, std::vector<int64_t>& out) const;

    std::vector<std::string> decoder_;
    std::vector<bool> is_special_;
    std::unordered_map<std::string, int64_t, TransparentStringHash, TransparentStringEq> encoder_;  // piece -> token ID

    // Special tokens sorted longest-first for greedy literal scan when allow_special == true
    std::vector<std::pair<std::string, int32_t>> specials_;
    pcre2_code_8* regex_ = nullptr;
    bool regex_jit_ = false;
    std::string pre_type_;

    int vocab_size_ = 248320;
    int64_t bos_id_ = -1;
    int64_t eot_id_ = 248044;
    int64_t im_start_id_ = 248045;
    int64_t im_end_id_ = 248046;
    int64_t eos_id_ = 248046;
    int64_t think_o_id_ = 248068;
    int64_t think_c_id_ = 248069;
};

// Streaming UTF-8 decoder: buffers incomplete trailing UTF-8 byte sequences across token boundaries.
class Utf8StreamDecoder {
public:
    std::string push(std::string_view bytes);
    std::string flush();
    void reset() { pending_.clear(); }

private:
    std::string pending_;
};

} // namespace hf
