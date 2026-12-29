#pragma once

// Deterministic, tiny NemoChonk checkpoint used only by the synthetic tests.
// The generator writes real GGUF tensor payloads (Q8_0 dense matrices and
// MXFP4 experts), and keeps their dequantized FP32 values for an independent
// FP64 oracle in the test. It deliberately does not call any production kernel.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nemochonk_synthetic {

using Bytes = std::vector<uint8_t>;

constexpr uint32_t kTypeF32 = 0;
constexpr uint32_t kTypeQ8_0 = 8;
constexpr uint32_t kTypeMXFP4 = 39;
constexpr int kLayers = 6;
constexpr int kHidden = 128;
constexpr int kVocab = 256;
constexpr int kStreams = 3;
constexpr int kGroups = 1;
constexpr int kState = 128;
constexpr int kValue = 64;
constexpr int kInner = kGroups * kValue;
constexpr int kGDPQ = kGroups * kState;
constexpr int kGDPK = kGDPQ * 3;
constexpr int kGDPV = kInner * 3;
constexpr int kGDPChannels = kGDPQ + kGDPK + kGDPV;
constexpr int kHouseholder = 3;
constexpr int kConv = 4;
constexpr int kQueryHeads = 4;
constexpr int kKeyLength = 32;
constexpr int kIndexerHeads = 4;
constexpr int kIndexerKeyLength = 32;
constexpr int kIndexerTopK = 8;
constexpr int kExperts = 8;
constexpr int kTopK = 2;
constexpr int kLatent = 64;
constexpr int kExpertFF = 128;
constexpr int kDenseFF = 192;

struct Tensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = kTypeF32;
    Bytes raw;
    std::vector<float> values;  // actual dequantized values, GGUF linear order
};

struct Model {
    std::vector<Tensor> tensors;
    std::vector<uint8_t> kv;
    uint64_t kv_count = 0;

    const Tensor& get(const std::string& name) const {
        for (const auto& t : tensors) if (t.name == name) return t;
        throw std::runtime_error("synthetic tensor missing: " + name);
    }
};

template <typename T>
void pod(Bytes& out, const T& value) {
    const auto* p = reinterpret_cast<const uint8_t*>(&value);
    out.insert(out.end(), p, p + sizeof(T));
}

void string_bytes(Bytes& out, const std::string& value) {
    pod<uint64_t>(out, value.size());
    out.insert(out.end(), value.begin(), value.end());
}

void put_string(Model& m, const std::string& key, const std::string& value) {
    string_bytes(m.kv, key);
    pod<uint32_t>(m.kv, 8);
    string_bytes(m.kv, value);
    ++m.kv_count;
}

void put_u32(Model& m, const std::string& key, uint32_t value) {
    string_bytes(m.kv, key);
    pod<uint32_t>(m.kv, 4);
    pod<uint32_t>(m.kv, value);
    ++m.kv_count;
}

void put_float(Model& m, const std::string& key, float value) {
    string_bytes(m.kv, key);
    pod<uint32_t>(m.kv, 6);
    pod<float>(m.kv, value);
    ++m.kv_count;
}

void put_bool(Model& m, const std::string& key, bool value) {
    string_bytes(m.kv, key);
    pod<uint32_t>(m.kv, 7);
    pod<uint8_t>(m.kv, value ? 1 : 0);
    ++m.kv_count;
}

void put_i32_array(Model& m, const std::string& key,
                   const std::vector<int32_t>& values) {
    string_bytes(m.kv, key);
    pod<uint32_t>(m.kv, 9);
    pod<uint32_t>(m.kv, 5);  // GGUF int32
    pod<uint64_t>(m.kv, values.size());
    for (int32_t v : values) pod<int32_t>(m.kv, v);
    ++m.kv_count;
}

void put_string_array(Model& m, const std::string& key,
                      const std::vector<std::string>& values) {
    string_bytes(m.kv, key);
    pod<uint32_t>(m.kv, 9);
    pod<uint32_t>(m.kv, 8);  // GGUF string
    pod<uint64_t>(m.kv, values.size());
    for (const auto& s : values) string_bytes(m.kv, s);
    ++m.kv_count;
}

inline std::string encode_gpt2_byte_unicode_synth(unsigned char byte) {
    static const auto fwd = []() {
        std::vector<std::string> table(256);
        bool direct[256] = {};
        auto add_range = [&](int lo, int hi) {
            for (int b = lo; b <= hi; ++b) direct[b] = true;
        };
        add_range(33, 126);
        add_range(161, 172);
        add_range(174, 255);
        uint32_t n = 0;
        auto cp_to_utf8 = [](uint32_t cp) -> std::string {
            std::string s;
            if (cp < 0x80) {
                s.push_back(static_cast<char>(cp));
            } else if (cp < 0x800) {
                s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            } else {
                s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            }
            return s;
        };
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : (256u + n++);
            table[static_cast<size_t>(b)] = cp_to_utf8(cp);
        }
        return table;
    }();
    return fwd[byte];
}

inline void add_synthetic_tokenizer(Model& m) {
    std::vector<std::string> tokens(kVocab);
    std::vector<int32_t> ttypes(kVocab, 3);
    for (int i = 0; i < 38; ++i) {
        tokens[static_cast<size_t>(i)] = "<SPECIAL_" + std::to_string(i) + ">";
    }
    tokens[0]  = "<unk>";
    tokens[1]  = "<s>";
    tokens[2]  = "</s>";
    tokens[3]  = "[INST]";
    tokens[4]  = "[/INST]";
    tokens[5]  = "[AVAILABLE_TOOLS]";
    tokens[6]  = "[/AVAILABLE_TOOLS]";
    tokens[7]  = "[TOOL_RESULTS]";
    tokens[8]  = "[/TOOL_RESULTS]";
    tokens[9]  = "[TOOL_CALLS]";
    tokens[10] = "[IMG]";
    tokens[11] = "<pad>";
    tokens[12] = "[IMG_BREAK]";
    tokens[13] = "[IMG_END]";
    tokens[14] = "[PREFIX]";
    tokens[15] = "[MIDDLE]";
    tokens[16] = "[SUFFIX]";
    tokens[17] = "[SYSTEM_PROMPT]";
    tokens[18] = "[/SYSTEM_PROMPT]";
    tokens[19] = "[TOOL_CONTENT]";
    tokens[24] = "[AUDIO]";
    tokens[25] = "[BEGIN_AUDIO]";
    tokens[32] = "[ARGS]";
    tokens[33] = "[CALL_ID]";
    tokens[34] = "[THINK]";
    tokens[35] = "[/THINK]";
    tokens[36] = "[MODEL_SETTINGS]";
    tokens[37] = "[/MODEL_SETTINGS]";

    int id = 38;
    auto push_byte = [&](unsigned char b) {
        if (id >= kVocab) return;
        tokens[static_cast<size_t>(id)] = encode_gpt2_byte_unicode_synth(b);
        ttypes[static_cast<size_t>(id)] = 1;
        ++id;
    };
    push_byte('\t');
    push_byte('\n');
    push_byte('\r');
    for (int b = 0x20; b <= 0x7E; ++b) push_byte(static_cast<unsigned char>(b));
    for (int b = 0x80; b <= 0xF7 && id < kVocab; ++b) push_byte(static_cast<unsigned char>(b));

    put_string(m, "tokenizer.ggml.model", "gpt2");
    put_string(m, "tokenizer.ggml.pre", "tekken-num3");
    put_u32(m, "tokenizer.ggml.bos_token_id", 1);
    put_u32(m, "tokenizer.ggml.eos_token_id", 2);
    put_u32(m, "tokenizer.ggml.unknown_token_id", 0);
    put_u32(m, "tokenizer.ggml.padding_token_id", 11);
    put_string_array(m, "tokenizer.ggml.tokens", tokens);
    put_i32_array(m, "tokenizer.ggml.token_type", ttypes);
}

uint32_t seed_of(const std::string& name) {
    uint32_t h = 2166136261u;
    for (unsigned char c : name) h = (h ^ c) * 16777619u;
    return h;
}

constexpr int kMxValues[16] = {0, 1, 2, 3, 4, 6, 8, 12,
                               0, -1, -2, -3, -4, -6, -8, -12};

std::vector<float> make_values(size_t n, uint32_t seed, uint32_t type,
                               bool positive = false) {
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t x = seed + static_cast<uint32_t>(i) * 37u +
                           static_cast<uint32_t>(i / 32) * 11u;
        if (type == kTypeQ8_0) {
            const int q = positive ? static_cast<int>(x % 9) : static_cast<int>(x % 15) - 7;
            out[i] = static_cast<float>(q) * 0.125f;
        } else if (type == kTypeMXFP4) {
            const int code = positive ? static_cast<int>(x % 8) : static_cast<int>(x % 16);
            out[i] = static_cast<float>(kMxValues[code]) * 0.03125f;
        } else {
            const int q = positive ? static_cast<int>(x % 7) : static_cast<int>(x % 13) - 6;
            out[i] = static_cast<float>(q) * 0.0625f;
        }
    }
    return out;
}

void append_f32(Bytes& raw, const std::vector<float>& values) {
    const auto* p = reinterpret_cast<const uint8_t*>(values.data());
    raw.insert(raw.end(), p, p + values.size() * sizeof(float));
}

// Q8_0 blocks use an exactly representable FP16 scale 0.125 (0x3000).
// MXFP4 blocks use E8M0=123, whose dequantized scale is exact 0.03125 (2^-5).
void quantize(Tensor& t) {
    const size_t k = static_cast<size_t>(t.dims[0]);
    const size_t rows = t.values.size() / k;
    if (t.type == kTypeF32) {
        append_f32(t.raw, t.values);
        return;
    }
    if (k % 32 != 0) throw std::runtime_error("quantized synthetic row is not 32-aligned");
    t.raw.reserve(rows * (k / 32) * (t.type == kTypeQ8_0 ? 34 : 17));
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < k / 32; ++b) {
            const float* v = t.values.data() + r * k + b * 32;
            if (t.type == kTypeQ8_0) {
                pod<uint16_t>(t.raw, uint16_t(0x3000));
                for (int j = 0; j < 32; ++j) {
                    int q = static_cast<int>(std::lround(v[j] / 0.125f));
                    q = std::max(-127, std::min(127, q));
                    pod<int8_t>(t.raw, static_cast<int8_t>(q));
                    t.values[r * k + b * 32 + j] = static_cast<float>(q) * 0.125f;
                }
            } else if (t.type == kTypeMXFP4) {
                constexpr float kMxScale = 0.03125f; // e8m0_to_fp32_half(123) = 2^(123-127)*0.5
                pod<uint8_t>(t.raw, uint8_t(123));
                uint8_t packed[16] = {};
                for (int j = 0; j < 16; ++j) {
                    auto nearest = [&](float value) {
                        const float scaled = value / kMxScale;
                        int best = 0;
                        float best_err = 1e30f;
                        for (int c = 0; c < 16; ++c) {
                            const float err = std::fabs(scaled - float(kMxValues[c]));
                            if (err < best_err) { best_err = err; best = c; }
                        }
                        return best;
                    };
                    const int lo = nearest(v[j]);
                    const int hi = nearest(v[j + 16]);
                    packed[j] = static_cast<uint8_t>(lo | (hi << 4));
                    t.values[r * k + b * 32 + j] = static_cast<float>(kMxValues[lo]) * kMxScale;
                    t.values[r * k + b * 32 + j + 16] = static_cast<float>(kMxValues[hi]) * kMxScale;
                }
                t.raw.insert(t.raw.end(), packed, packed + 16);
            } else {
                throw std::runtime_error("unsupported synthetic quantization type");
            }
        }
    }
}

void add_tensor(Model& m, const std::string& name, std::vector<uint64_t> dims,
                uint32_t type, bool positive = false) {
    size_t count = 1;
    for (uint64_t d : dims) count *= static_cast<size_t>(d);
    Tensor t;
    t.name = name;
    t.dims = std::move(dims);
    t.type = type;
    t.values = make_values(count, seed_of(name), type, positive);
    quantize(t);
    m.tensors.push_back(std::move(t));
}

void add_norm(Model& m, const std::string& name, int n) {
    Tensor t;
    t.name = name;
    t.dims = {static_cast<uint64_t>(n)};
    t.type = kTypeF32;
    t.values.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) t.values[i] = 0.75f + float((i + seed_of(name)) % 5) * 0.125f;
    quantize(t);
    m.tensors.push_back(std::move(t));
}

void add_bias(Model& m, const std::string& name, int n) {
    add_tensor(m, name, {static_cast<uint64_t>(n)}, kTypeF32);
}

void add_hc(Model& m, const std::string& prefix, const std::string& kind) {
    add_tensor(m, prefix + "hc_" + kind + "_read.weight", {kStreams}, kTypeF32);
    add_tensor(m, prefix + "hc_" + kind + "_write.weight", {kStreams}, kTypeF32);
    Tensor mix;
    mix.name = prefix + "hc_" + kind + "_mix.weight";
    mix.dims = {kStreams, kStreams};
    mix.type = kTypeF32;
    mix.values.assign(kStreams * kStreams, 0.0f);
    for (int s = 0; s < kStreams; ++s) {
        for (int j = 0; j < kStreams; ++j) {
            mix.values[s * kStreams + j] = (s == j) ? 0.875f : 0.0625f;
        }
    }
    quantize(mix);
    m.tensors.push_back(std::move(mix));
}

void add_gdp(Model& m, int l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const int channels = kGDPChannels;
    add_tensor(m, p + "attn_q.weight", {kHidden, kGDPQ}, kTypeQ8_0);
    add_tensor(m, p + "attn_k.weight", {kHidden, kGDPK}, kTypeQ8_0);
    add_tensor(m, p + "attn_v.weight", {kHidden, kGDPV}, kTypeQ8_0);
    add_tensor(m, p + "attn_output.weight", {kInner, kHidden}, kTypeQ8_0);
    add_tensor(m, p + "attn_gate.weight", {kHidden, kInner}, kTypeQ8_0);
    add_tensor(m, p + "ssm_conv1d.weight", {kConv, channels}, kTypeF32);
    add_tensor(m, p + "ssm_alpha.weight", {kHidden, kGroups}, kTypeQ8_0);
    add_tensor(m, p + "ssm_beta.weight", {kHidden, kGroups * kHouseholder}, kTypeQ8_0);
    add_tensor(m, p + "ssm_a.weight", {kGroups}, kTypeF32);
    // Negative decays keep the synthetic recurrence bounded and exercise decay.
    for (size_t i = 0; i < m.tensors.back().values.size(); ++i)
        m.tensors.back().values[i] = -0.03125f - 0.01f * float(i);
    m.tensors.back().raw.clear();
    quantize(m.tensors.back());
    add_bias(m, p + "ssm_dt.bias", kGroups);
    add_norm(m, p + "ssm_norm.weight", kInner);
}

void add_mqa(Model& m, int l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    add_tensor(m, p + "attn_q.weight", {kHidden, kQueryHeads * kKeyLength}, kTypeQ8_0);
    add_tensor(m, p + "attn_k.weight", {kHidden, kKeyLength}, kTypeQ8_0);
    add_tensor(m, p + "attn_v.weight", {kHidden, kKeyLength}, kTypeQ8_0);
    add_tensor(m, p + "attn_output.weight", {kQueryHeads * kKeyLength, kHidden}, kTypeQ8_0);
    add_norm(m, p + "indexer.q_norm.weight", kHidden);
    add_bias(m, p + "indexer.q_norm.bias", kHidden);
    add_norm(m, p + "indexer.k_norm.weight", kIndexerKeyLength);
    add_bias(m, p + "indexer.k_norm.bias", kIndexerKeyLength);
    add_tensor(m, p + "indexer.attn_q_b.weight",
               {kHidden, kIndexerHeads * kIndexerKeyLength}, kTypeQ8_0);
    add_tensor(m, p + "indexer.attn_k.weight", {kHidden, kIndexerKeyLength}, kTypeQ8_0);
    add_tensor(m, p + "indexer.proj.weight", {kHidden, kIndexerHeads}, kTypeF32);
}

void add_moe(Model& m, int l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    add_tensor(m, p + "hc_moe_read.weight", {kStreams}, kTypeF32);
    add_norm(m, p + "ffn_pre_exp_norm.weight", kHidden);
    add_tensor(m, p + "ffn_gate_inp.weight", {kHidden, kExperts}, kTypeF32);
    add_bias(m, p + "exp_probs_b.bias", kExperts);
    add_tensor(m, p + "ffn_latent_down.weight", {kHidden, kLatent}, kTypeQ8_0);
    add_tensor(m, p + "ffn_latent_up.weight", {kLatent, kHidden}, kTypeQ8_0);
    add_norm(m, p + "ffn_routed_norm.weight", kLatent);
    add_tensor(m, p + "ffn_up_exps.weight", {kLatent, kExpertFF, kExperts}, kTypeMXFP4);
    add_tensor(m, p + "ffn_down_exps.weight", {kExpertFF, kLatent, kExperts}, kTypeMXFP4);
    add_tensor(m, p + "ffn_up_shexp.weight", {kHidden, kExpertFF}, kTypeQ8_0);
    add_tensor(m, p + "ffn_down_shexp.weight", {kExpertFF, kHidden}, kTypeQ8_0);
}

Model make_model(bool draft = false, bool include_tokenizer = false) {
    Model m;
    put_string(m, "general.architecture", "nemochonk");
    put_u32(m, "general.alignment", 32);
    put_u32(m, "nemochonk.block_count", draft ? kLayers + 1 : kLayers);
    put_u32(m, "nemochonk.nextn_predict_layers", draft ? 1u : 0u);
    put_u32(m, "nemochonk.context_length", 256);
    put_u32(m, "nemochonk.vocab_size", kVocab);
    put_u32(m, "nemochonk.embedding_length", kHidden);
    put_u32(m, "nemochonk.hyper_connection.count", kStreams);
    put_u32(m, "nemochonk.attention.head_count", kQueryHeads);
    put_i32_array(m, "nemochonk.attention.head_count_kv",
                  draft ? std::vector<int>{0, 0, 1, 0, 1, 0, 1}
                        : std::vector<int>{0, 0, 1, 0, 1, 0});
    put_u32(m, "nemochonk.attention.key_length", kKeyLength);
    put_u32(m, "nemochonk.attention.value_length", kKeyLength);
    put_u32(m, "nemochonk.attention.indexer.head_count", kIndexerHeads);
    put_u32(m, "nemochonk.attention.indexer.key_length", kIndexerKeyLength);
    put_u32(m, "nemochonk.attention.indexer.top_k", kIndexerTopK);
    put_u32(m, "nemochonk.ssm.conv_kernel", kConv);
    put_u32(m, "nemochonk.ssm.group_count", kGroups);
    put_u32(m, "nemochonk.ssm.state_size", kState);
    put_u32(m, "nemochonk.ssm.inner_size", kInner);
    put_float(m, "nemochonk.ssm.decay_min", -0.125f);
    put_float(m, "nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
    put_float(m, "nemochonk.attention.layer_norm_epsilon", 1e-6f);
    put_u32(m, "nemochonk.expert_count", kExperts);
    put_u32(m, "nemochonk.expert_used_count", kTopK);
    put_u32(m, "nemochonk.expert_shared_count", 1);
    put_u32(m, "nemochonk.moe_latent_size", kLatent);
    put_i32_array(m, "nemochonk.expert_feed_forward_length",
                  draft ? std::vector<int>{0, 0, kExpertFF, kExpertFF, kExpertFF, 0, kExpertFF}
                        : std::vector<int>{0, 0, kExpertFF, kExpertFF, kExpertFF, 0});
    put_i32_array(m, "nemochonk.feed_forward_length",
                  draft ? std::vector<int>{kDenseFF, 0, 0, 0, 0, kDenseFF, 0}
                        : std::vector<int>{kDenseFF, 0, 0, 0, 0, kDenseFF});
    put_u32(m, "nemochonk.expert_gating_func", 2);
    put_bool(m, "nemochonk.expert_weights_norm", true);
    put_float(m, "nemochonk.expert_weights_scale", 3.16f);
    put_string(m, "nemochonk.router_bias_space", "logit");
    put_float(m, "relu_clamp", 16.0f);
    put_u32(m, "ssm_householder_count", kHouseholder);
    if (include_tokenizer) add_synthetic_tokenizer(m);

    add_tensor(m, "token_embd.weight", {kHidden, kVocab}, kTypeQ8_0);
    add_tensor(m, "output.weight", {kHidden, kVocab}, kTypeQ8_0);
    add_norm(m, "output_norm.weight", kHidden);
    add_tensor(m, "hc_head_read.weight", {kStreams}, kTypeF32);
    const int layer_count = draft ? kLayers + 1 : kLayers;
    for (int l = 0; l < layer_count; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_norm(m, p + "attn_norm.weight", kHidden);
        add_hc(m, p, "attn");
        const bool draft_layer = draft && l == kLayers;
        const bool mqa = (l == 2 || l == 4) || draft_layer;
        if (mqa) add_mqa(m, l); else add_gdp(m, l);
        const bool moe = (l == 2 || l == 3 || l == 4) || draft_layer;
        const bool dense = (l == 0 || l == 5);
        if (!moe && !dense) continue;
        add_norm(m, p + "ffn_norm.weight", kHidden);
        add_hc(m, p, "ffn");
        if (dense) {
            add_tensor(m, p + "ffn_up.weight", {kHidden, kDenseFF}, kTypeQ8_0);
            add_tensor(m, p + "ffn_down.weight", {kDenseFF, kHidden}, kTypeQ8_0);
        } else if (moe) {
            add_moe(m, l);
        }
    }
    if (draft) {
        const std::string p = "blk." + std::to_string(kLayers) + ".nextn.";
        add_norm(m, p + "enorm.weight", kHidden);
        add_norm(m, p + "hnorm.weight", kHidden);
        add_norm(m, p + "shared_head_norm.weight", kHidden);
        add_tensor(m, p + "eh_proj.weight", {2 * kHidden, kHidden}, kTypeQ8_0);
    }
    return m;
}

void write_gguf(const std::filesystem::path& path, const Model& m) {
    Bytes directory;
    Bytes data;
    for (const auto& t : m.tensors) {
        string_bytes(directory, t.name);
        pod<uint32_t>(directory, static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) pod<uint64_t>(directory, d);
        pod<uint32_t>(directory, t.type);
        pod<uint64_t>(directory, data.size());
        data.insert(data.end(), t.raw.begin(), t.raw.end());
        while (data.size() % 32 != 0) data.push_back(0);
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot create synthetic GGUF: " + path.string());
    out.write("GGUF", 4);
    const uint32_t version = 3;
    const uint64_t tensor_count = m.tensors.size();
    out.write(reinterpret_cast<const char*>(&version), sizeof(version));
    out.write(reinterpret_cast<const char*>(&tensor_count), sizeof(tensor_count));
    out.write(reinterpret_cast<const char*>(&m.kv_count), sizeof(m.kv_count));
    out.write(reinterpret_cast<const char*>(m.kv.data()), static_cast<std::streamsize>(m.kv.size()));
    out.write(reinterpret_cast<const char*>(directory.data()), static_cast<std::streamsize>(directory.size()));
    const size_t data_base = (24 + m.kv.size() + directory.size() + 31) & ~size_t(31);
    std::vector<uint8_t> padding(data_base - (24 + m.kv.size() + directory.size()), 0);
    out.write(reinterpret_cast<const char*>(padding.data()), static_cast<std::streamsize>(padding.size()));
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    if (!out) throw std::runtime_error("cannot write synthetic GGUF: " + path.string());
}

inline void write_model(const std::filesystem::path& path, bool draft = false, bool include_tokenizer = false) {
    const Model m = make_model(draft, include_tokenizer);
    write_gguf(path, m);
}

}  // namespace nemochonk_synthetic
