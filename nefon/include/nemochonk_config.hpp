#pragma once

// Data-driven NemoChonk-Nano configuration. All per-layer topology comes from
// GGUF arrays; no trunk layer indices are hardcoded in this header.

#include "gguf_loader.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace hf {

struct NemoChonkLayerSpec {
    bool has_mqa       = false;
    bool has_gdp3      = false;
    bool has_dense_ffn = false;
    bool has_moe       = false;

    int n_head_kv = 0;
    int ff_dense  = 0;
    int ff_exp    = 0;

    // Ordinals within each layer family, not physical GGUF layer indices.
    int moe_layer_idx  = -1;
    int gdp3_layer_idx = -1;
    int mqa_layer_idx  = -1;
};

struct NemoChonkConfig {
    int num_layers = 40;
    int hidden_size = 3072;
    int vocab_size = 262144;
    int context_length = 1048576;
    int nextn_predict_layers = 0;

    float rms_norm_eps = 1e-5f;
    float indexer_norm_eps = 1e-6f;

    int hc_streams = 3;

    int attention_query_heads = 16;
    int attention_key_length = 256;
    int attention_value_length = 256;
    int indexer_heads = 4;
    int indexer_key_length = 128;
    int indexer_top_k = 2048;

    int ssm_conv_kernel = 4;
    int ssm_groups = 24;
    int ssm_key_size = 128;
    int ssm_inner_size = 1536;
    int ssm_householder_count = 3;
    float ssm_decay_min = 0.0f;

    int num_experts = 512;
    int top_k = 10;
    int shared_experts = 1;
    int moe_latent_size = 768;
    int expert_gating_func = 2;  // 2 = sigmoid
    bool expert_weights_norm = true;
    float expert_weights_scale = 3.16f;
    std::string router_bias_space = "score";
    bool router_bias_on_logits = false;
    float relu_clamp = 16.0f;

    std::vector<NemoChonkLayerSpec> layers;
    int n_gdp3_layers = 0;
    int n_mqa_layers = 0;
    int n_moe_layers = 0;
    int n_dense_ffn_layers = 0;
    int n_nextn_layers = 0;

    bool is_mtp_draft() const { return n_nextn_layers > 0; }

    int attention_query_dim() const {
        return attention_query_heads * attention_key_length;
    }
    int attention_value_dim() const {
        return attention_query_heads * attention_value_length;
    }
    int indexer_projection_dim() const {
        return indexer_heads * indexer_key_length;
    }
    float attention_scale() const {
        return 1.0f / std::sqrt(static_cast<float>(attention_key_length));
    }

    int gdp3_key_projection_dim() const {
        return ssm_groups * ssm_householder_count * ssm_key_size;
    }
    int gdp3_value_projection_dim() const {
        return ssm_householder_count * ssm_inner_size;
    }
    int gdp3_conv_channels() const {
        return hidden_size + gdp3_key_projection_dim() +
               gdp3_value_projection_dim();
    }
    int gdp3_value_per_head() const {
        return ssm_inner_size / ssm_groups;
    }
    int gdp3_conv_state_len() const { return ssm_conv_kernel - 1; }

    static NemoChonkConfig from_gguf(const GgufLoader& loader) {
        const std::string p = "nemochonk.";
        auto integer = [&](const std::string& suffix, int fallback) {
            return static_cast<int>(loader.get_int(p + suffix, fallback));
        };
        auto real = [&](const std::string& suffix, double fallback) {
            return static_cast<float>(loader.get_float(p + suffix, fallback));
        };

        NemoChonkConfig c;
        c.num_layers = integer("block_count", c.num_layers);
        c.nextn_predict_layers = integer("nextn_predict_layers", 0);
        c.context_length = integer("context_length", c.context_length);
        c.vocab_size = integer("vocab_size", c.vocab_size);
        c.hidden_size = integer("embedding_length", c.hidden_size);
        c.hc_streams = integer("hyper_connection.count", c.hc_streams);
        c.attention_query_heads = integer("attention.head_count",
                                          c.attention_query_heads);
        c.attention_key_length = integer("attention.key_length",
                                         c.attention_key_length);
        c.attention_value_length = integer("attention.value_length",
                                           c.attention_value_length);
        c.indexer_heads = integer("attention.indexer.head_count",
                                  c.indexer_heads);
        c.indexer_key_length = integer("attention.indexer.key_length",
                                       c.indexer_key_length);
        c.indexer_top_k = integer("attention.indexer.top_k", c.indexer_top_k);
        c.ssm_conv_kernel = integer("ssm.conv_kernel", c.ssm_conv_kernel);
        c.ssm_groups = integer("ssm.group_count", c.ssm_groups);
        c.ssm_key_size = integer("ssm.state_size", c.ssm_key_size);
        c.ssm_inner_size = integer("ssm.inner_size", c.ssm_inner_size);
        c.ssm_decay_min = real("ssm.decay_min", c.ssm_decay_min);
        c.rms_norm_eps = real("attention.layer_norm_rms_epsilon",
                              c.rms_norm_eps);
        c.indexer_norm_eps = real("attention.layer_norm_epsilon",
                                  c.indexer_norm_eps);
        c.num_experts = integer("expert_count", c.num_experts);
        c.top_k = integer("expert_used_count", c.top_k);
        c.shared_experts = integer("expert_shared_count", c.shared_experts);
        c.moe_latent_size = integer("moe_latent_size", c.moe_latent_size);
        c.expert_gating_func = integer("expert_gating_func",
                                       c.expert_gating_func);
        c.expert_weights_norm = loader.get_int(p + "expert_weights_norm", 1) != 0;
        c.expert_weights_scale = real("expert_weights_scale",
                                      c.expert_weights_scale);
        c.router_bias_space = loader.get_string(p + "router_bias_space",
                                                c.router_bias_space);
        c.router_bias_on_logits = c.router_bias_space == "logit";
        c.relu_clamp = static_cast<float>(loader.get_float("relu_clamp",
                           loader.get_float(p + "relu_clamp", c.relu_clamp)));
        c.ssm_householder_count = static_cast<int>(loader.get_int(
            "ssm_householder_count", loader.get_int(p + "ssm_householder_count",
                                                    c.ssm_householder_count)));

        // The embedding tensor is authoritative when vocab_size metadata is absent
        // or stale (common in GGUF conversion pipelines).
        if (loader.has_tensor("token_embd.weight")) {
            const auto& dims = loader.get_tensor("token_embd.weight").dims;
            if (dims.size() > 1 && dims[1] > 0) c.vocab_size = static_cast<int>(dims[1]);
        }

        if (c.num_layers <= 0) {
            throw std::runtime_error("NemoChonkConfig: block_count must be positive");
        }
        const auto head_kv = loader.get_int_array(p + "attention.head_count_kv");
        const auto ff_dense = loader.get_int_array(p + "feed_forward_length");
        const auto ff_exp = loader.get_int_array(p + "expert_feed_forward_length");
        if (static_cast<int>(head_kv.size()) < c.num_layers ||
            static_cast<int>(ff_dense.size()) < c.num_layers ||
            static_cast<int>(ff_exp.size()) < c.num_layers) {
            throw std::runtime_error(
                "NemoChonkConfig: per-layer GGUF arrays must cover block_count layers");
        }

        c.layers.assign(static_cast<size_t>(c.num_layers), {});
        for (int layer = 0; layer < c.num_layers; ++layer) {
            auto& spec = c.layers[static_cast<size_t>(layer)];
            spec.n_head_kv = static_cast<int>(head_kv[static_cast<size_t>(layer)]);
            spec.ff_dense = static_cast<int>(ff_dense[static_cast<size_t>(layer)]);
            spec.ff_exp = static_cast<int>(ff_exp[static_cast<size_t>(layer)]);
            if (spec.n_head_kv < 0 || spec.ff_dense < 0 || spec.ff_exp < 0) {
                throw std::runtime_error("NemoChonkConfig: negative per-layer dimension");
            }
            spec.has_mqa = spec.n_head_kv > 0;
            spec.has_gdp3 = spec.n_head_kv == 0;
            spec.has_dense_ffn = spec.ff_dense > 0;
            spec.has_moe = spec.ff_exp > 0;
            if (spec.has_gdp3) spec.gdp3_layer_idx = c.n_gdp3_layers++;
            if (spec.has_mqa) spec.mqa_layer_idx = c.n_mqa_layers++;
            if (spec.has_moe) spec.moe_layer_idx = c.n_moe_layers++;
            if (spec.has_dense_ffn) ++c.n_dense_ffn_layers;
        }
        c.n_nextn_layers = c.nextn_predict_layers;

        auto require_positive = [](int value, const char* name) {
            if (value <= 0) {
                throw std::runtime_error(std::string("NemoChonkConfig: ") +
                                         name + " must be positive");
            }
        };
        require_positive(c.hidden_size, "embedding_length");
        require_positive(c.vocab_size, "vocab_size");
        require_positive(c.context_length, "context_length");
        require_positive(c.hc_streams, "hyper_connection.count");
        require_positive(c.attention_key_length, "attention.key_length");
        require_positive(c.attention_value_length, "attention.value_length");
        require_positive(c.indexer_key_length, "indexer.key_length");
        require_positive(c.ssm_groups, "ssm.group_count");
        require_positive(c.ssm_key_size, "ssm.state_size");
        require_positive(c.ssm_inner_size, "ssm.inner_size");
        require_positive(c.ssm_householder_count, "ssm_householder_count");
        require_positive(c.num_experts, "expert_count");
        require_positive(c.top_k, "expert_used_count");
        if (c.nextn_predict_layers < 0 || c.nextn_predict_layers > c.num_layers) {
            throw std::runtime_error("NemoChonkConfig: invalid nextn_predict_layers");
        }
        if (c.top_k > c.num_experts || c.ssm_inner_size % c.ssm_groups != 0) {
            throw std::runtime_error("NemoChonkConfig: inconsistent MoE/GDP3 dimensions");
        }
        return c;
    }
};

}  // namespace hf
