#include "nemochonk_engine.hpp"

#include "nemochonk_engine_device.cuh"
#include "ggml_quants.cuh"
#include "gguf_loader.hpp"
#include "nemochonk_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace hf {
namespace {

inline float sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + std::exp(-x));
    const float e = std::exp(x);
    return e / (1.0f + e);
}
inline float silu(float x) { return x * sigmoid(x); }
inline float softplus(float x) {
    return std::max(x, 0.0f) + std::log1p(std::exp(-std::fabs(x)));
}
inline float relu_clamp_sqr(float x, float clamp_value) {
    const float c = std::max(clamp_value * std::tanh(x / clamp_value), 0.0f);
    return c * c;
}

}  // namespace

struct NemoChonkEngine::Impl {
    struct GdpState {
        std::vector<float> conv;
        std::vector<float> state;
    };
    struct MqaState {
        std::vector<float> k;
        std::vector<float> v;
        std::vector<float> indexer_k;
    };

    Options options;
    Stats stats;
    GgufLoader loader;
    NemoChonkConfig cfg;
    std::vector<GdpState> gdp;
    std::vector<MqaState> mqa;
    std::vector<int64_t> tokens;
    std::vector<float> logits;
    std::vector<float> hidden;
    int64_t sequence = 0;
    bool is_loaded = false;
    std::unique_ptr<NemoChonkSmallDevice> small_device;
    bool small_ready = false;

    void fresh_state() {
        sequence = 0;
        tokens.clear();
        logits.clear();
        hidden.clear();
        gdp.assign(static_cast<size_t>(cfg.num_layers), {});
        mqa.assign(static_cast<size_t>(cfg.num_layers), {});
        for (int l = 0; l < cfg.num_layers; ++l) {
            if (!cfg.layers[l].has_gdp3) continue;
            auto& s = gdp[l];
            s.conv.assign(static_cast<size_t>(cfg.gdp3_conv_state_len()) *
                          static_cast<size_t>(cfg.gdp3_conv_channels()), 0.0f);
            s.state.assign(static_cast<size_t>(cfg.ssm_groups) *
                           static_cast<size_t>(cfg.gdp3_value_per_head()) *
                           static_cast<size_t>(cfg.ssm_key_size), 0.0f);
        }
        if (small_ready && small_device) small_device->reset();
    }

    const GgufTensorInfo& info(const std::string& name) const {
        if (!loader.has_tensor(name)) throw std::runtime_error("NemoChonk tensor missing: " + name);
        return loader.get_tensor(name);
    }
    const void* raw(const std::string& name) const { return loader.raw_ptr(name); }
    const float* floats(const std::string& name) const {
        const auto& t = info(name);
        if (t.type != uint32_t(GgmlType::F32)) throw std::runtime_error("expected F32 tensor: " + name);
        return static_cast<const float*>(raw(name));
    }

    int rows(const GgufTensorInfo& t) const {
        return t.dims.size() > 1 ? static_cast<int>(t.dims[1]) : 1;
    }
    int cols(const GgufTensorInfo& t) const { return static_cast<int>(t.dims[0]); }

    void linear(const std::string& name, const std::vector<float>& x,
                std::vector<float>& y) const {
        const auto& t = info(name);
        const int k = cols(t);
        const int n = rows(t);
        if (static_cast<int>(x.size()) != k) throw std::runtime_error("linear input size mismatch: " + name);
        y.assign(static_cast<size_t>(n), 0.0f);
        const uint8_t* base = static_cast<const uint8_t*>(raw(name));
        if (t.type == uint32_t(GgmlType::F32) && (k & 31) != 0) {
            const float* w = reinterpret_cast<const float*>(base);
            for (int r = 0; r < n; ++r) {
                float sum = 0.0f;
                for (int j = 0; j < k; ++j) sum += w[size_t(r) * k + j] * x[j];
                y[r] = sum;
            }
            return;
        }
        const size_t rb = ggml_q::row_bytes(t.type, k);
        if (rb == 0) throw std::runtime_error("unsupported linear tensor type: " + name);
        for (int r = 0; r < n; ++r) {
            y[r] = ggml_q::vec_dot_cpu(t.type, base + size_t(r) * rb, x.data(), k);
        }
    }

    void expert_linear(const std::string& name, int expert,
                       const std::vector<float>& x, std::vector<float>& y) const {
        const auto& t = info(name);
        if (t.dims.size() != 3) throw std::runtime_error("expert tensor must be 3D: " + name);
        const int k = static_cast<int>(t.dims[0]);
        const int n = static_cast<int>(t.dims[1]);
        const int ecount = static_cast<int>(t.dims[2]);
        if (expert < 0 || expert >= ecount || static_cast<int>(x.size()) != k)
            throw std::runtime_error("expert linear input/expert mismatch: " + name);
        y.assign(static_cast<size_t>(n), 0.0f);
        const uint8_t* base = static_cast<const uint8_t*>(raw(name));
        const size_t rb = ggml_q::row_bytes(t.type, k);
        if (rb == 0) throw std::runtime_error("unsupported expert tensor type: " + name);
        base += static_cast<size_t>(expert) * static_cast<size_t>(n) * rb;
        for (int r = 0; r < n; ++r) {
            if (t.type == uint32_t(GgmlType::MXFP4)) {
                std::vector<float> w(static_cast<size_t>(k));
                ggml_q::dequant_row_cpu(t.type, base + size_t(r) * rb, w.data(), k);
                double sum = 0.0;
                for (int j = 0; j < k; ++j) sum += double(w[j]) * double(x[j]);
                y[r] = static_cast<float>(sum);
            } else {
                y[r] = ggml_q::vec_dot_cpu(t.type, base + size_t(r) * rb, x.data(), k);
            }
        }
    }

    void dequant_row(const std::string& name, int row, std::vector<float>& out) const {
        const auto& t = info(name);
        const int k = cols(t);
        out.resize(static_cast<size_t>(k));
        const uint8_t* base = static_cast<const uint8_t*>(raw(name));
        if (t.type == uint32_t(GgmlType::F32) && (k & 31) != 0) {
            const float* w = reinterpret_cast<const float*>(base) + static_cast<size_t>(row) * k;
            std::copy(w, w + k, out.begin());
            return;
        }
        const size_t rb = ggml_q::row_bytes(t.type, k);
        if (rb == 0) throw std::runtime_error("unsupported row tensor type: " + name);
        ggml_q::dequant_row_cpu(t.type, base + static_cast<size_t>(row) * rb, out.data(), k);
    }

    void rms(const std::vector<float>& x, const std::string& weight,
             float eps, std::vector<float>& y) const {
        const int n = static_cast<int>(x.size());
        if (n <= 0) { y.clear(); return; }
        double mean = 0.0;
        for (float v : x) mean += double(v) * double(v);
        mean /= n;
        const float scale = 1.0f / std::sqrt(static_cast<float>(mean) + eps);
        const float* w = floats(weight);
        y.resize(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) y[i] = x[i] * scale * w[i];
    }

    void layer_norm(const std::vector<float>& x, const std::string& weight,
                    const std::string& bias, float eps, std::vector<float>& y) const {
        const int n = static_cast<int>(x.size());
        double mean = std::accumulate(x.begin(), x.end(), 0.0) / n;
        double var = 0.0;
        for (float v : x) { const double d = double(v) - mean; var += d * d; }
        var /= n;
        const float scale = 1.0f / std::sqrt(static_cast<float>(var) + eps);
        const float* w = floats(weight);
        const float* b = floats(bias);
        y.resize(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) y[i] = (x[i] - static_cast<float>(mean)) * scale * w[i] + b[i];
    }

    void l2(const std::vector<float>& x, std::vector<float>& y, float eps = 1e-6f) const {
        double sum = 0.0;
        for (float v : x) sum += double(v) * double(v);
        const float scale = 1.0f / std::sqrt(static_cast<float>(sum) + eps);
        y.resize(x.size());
        for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * scale;
    }

    std::vector<float> read(const std::string& p, const std::string& kind,
                            const std::string& norm, const std::vector<float>& streams) const {
        const int h = cfg.hidden_size;
        const int s = cfg.hc_streams;
        const float* rw = floats(p + "hc_" + kind + "_read.weight");
        std::vector<float> sum(static_cast<size_t>(h), 0.0f);
        for (int i = 0; i < h; ++i) {
            float v = 0.0f;
            for (int j = 0; j < s; ++j) v += rw[j] * streams[size_t(j) * h + i];
            sum[i] = v;
        }
        std::vector<float> out;
        rms(sum, p + norm, cfg.rms_norm_eps, out);
        return out;
    }

    void write(const std::string& p, const std::string& kind,
               const std::vector<float>& update, std::vector<float>& streams) const {
        const int h = cfg.hidden_size;
        const int s = cfg.hc_streams;
        const float* mix = floats(p + "hc_" + kind + "_mix.weight");
        const float* ww = floats(p + "hc_" + kind + "_write.weight");
        const std::vector<float> old = streams;
        for (int j = 0; j < s; ++j) {
            for (int i = 0; i < h; ++i) {
                float v = ww[j] * update[i];
                for (int q = 0; q < s; ++q) v += mix[j * s + q] * old[size_t(q) * h + i];
                streams[size_t(j) * h + i] = v;
            }
        }
    }

    std::vector<float> gdp_forward(int layer, const std::vector<float>& x) {
        const std::string p = "blk." + std::to_string(layer) + ".";
        const int groups = cfg.ssm_groups;
        const int d = cfg.ssm_key_size;
        const int v = cfg.gdp3_value_per_head();
        const int r = cfg.ssm_householder_count;
        const int channels = cfg.gdp3_conv_channels();
        std::vector<float> q, k, val, gate, alpha, beta;
        linear(p + "attn_q.weight", x, q);
        linear(p + "attn_k.weight", x, k);
        linear(p + "attn_v.weight", x, val);
        linear(p + "attn_gate.weight", x, gate);
        linear(p + "ssm_alpha.weight", x, alpha);
        linear(p + "ssm_beta.weight", x, beta);
        std::vector<float> qkv;
        qkv.reserve(q.size() + k.size() + val.size());
        qkv.insert(qkv.end(), q.begin(), q.end());
        qkv.insert(qkv.end(), k.begin(), k.end());
        qkv.insert(qkv.end(), val.begin(), val.end());
        auto& state = gdp[layer];
        const int history = cfg.gdp3_conv_state_len();
        std::vector<float> window(static_cast<size_t>(cfg.ssm_conv_kernel) * channels, 0.0f);
        for (int j = 0; j < history; ++j)
            std::copy(state.conv.begin() + size_t(j) * channels,
                      state.conv.begin() + size_t(j + 1) * channels,
                      window.begin() + size_t(j) * channels);
        std::copy(qkv.begin(), qkv.end(), window.begin() + size_t(history) * channels);
        const float* cw = floats(p + "ssm_conv1d.weight");
        std::vector<float> mixed(channels);
        for (int c = 0; c < channels; ++c) {
            float sum = 0.0f;
            for (int j = 0; j < cfg.ssm_conv_kernel; ++j)
                sum += cw[c * cfg.ssm_conv_kernel + j] * window[size_t(j) * channels + c];
            mixed[c] = silu(sum);
        }
        for (int j = 0; j < history; ++j)
            std::copy(window.begin() + size_t(j + 1) * channels,
                      window.begin() + size_t(j + 2) * channels,
                      state.conv.begin() + size_t(j) * channels);

        const float* a = floats(p + "ssm_a.weight");
        const float* dt = floats(p + "ssm_dt.bias");
        const float* sn = floats(p + "ssm_norm.weight");
        std::vector<float> out(static_cast<size_t>(groups) * v, 0.0f);
        for (int g = 0; g < groups; ++g) {
            float graw = softplus(alpha[g] + dt[g]) * a[g];
            if (cfg.ssm_decay_min < 0.0f) graw = std::max(cfg.ssm_decay_min, std::min(0.0f, graw));
            const float decay = std::exp(graw);
            float* s = state.state.data() + (size_t(g) * d * v);
            for (size_t i = 0; i < static_cast<size_t>(d) * v; ++i) s[i] *= decay;

            std::vector<float> qn(d), kn(d);
            for (int i = 0; i < d; ++i) qn[i] = mixed[(size_t(g) * d) + i];
            l2(qn, qn);
            for (int step = 0; step < r; ++step) {
                const size_t koff = static_cast<size_t>(groups) * d +
                    (static_cast<size_t>(step) * groups + g) * d;
                for (int i = 0; i < d; ++i) kn[i] = mixed[koff + i];
                l2(kn, kn);
                const float b = sigmoid(beta[step * groups + g]);
                const size_t voff = static_cast<size_t>(groups) * d +
                    static_cast<size_t>(groups) * r * d +
                    (static_cast<size_t>(step) * groups + g) * v;
                for (int col = 0; col < v; ++col) {
                    float dot = 0.0f;
                    for (int i = 0; i < d; ++i) dot += s[size_t(i) * v + col] * kn[i];
                    const float e = b * (mixed[voff + col] - dot);
                    for (int i = 0; i < d; ++i) s[size_t(i) * v + col] += kn[i] * e;
                }
            }
            for (int col = 0; col < v; ++col) {
                float sum = 0.0f;
                for (int i = 0; i < d; ++i) sum += s[size_t(i) * v + col] * qn[i];
                out[size_t(g) * v + col] = sum / std::sqrt(static_cast<float>(d));
            }
        }
        for (size_t i = 0; i < out.size(); ++i) out[i] *= silu(gate[i]);
        for (int g = 0; g < groups; ++g) {
            double mean = 0.0;
            for (int j = 0; j < v; ++j) { const float z = out[size_t(g) * v + j]; mean += double(z) * z; }
            mean /= v;
            const float scale = 1.0f / std::sqrt(static_cast<float>(mean) + cfg.rms_norm_eps);
            for (int j = 0; j < v; ++j) out[size_t(g) * v + j] *= scale * sn[size_t(g) * v + j];
        }
        std::vector<float> result;
        linear(p + "attn_output.weight", out, result);
        return result;
    }

    std::vector<float> mqa_forward(int layer, const std::vector<float>& x) {
        const std::string p = "blk." + std::to_string(layer) + ".";
        const int nq = cfg.attention_query_heads;
        const int nkv = cfg.layers[layer].n_head_kv;
        const int dk = cfg.attention_key_length;
        const int dv = cfg.attention_value_length;
        const int di = cfg.indexer_key_length;
        const int hi = cfg.indexer_heads;
        std::vector<float> q, k, v;
        linear(p + "attn_q.weight", x, q);
        linear(p + "attn_k.weight", x, k);
        linear(p + "attn_v.weight", x, v);
        auto& state = mqa[layer];
        const int pos = static_cast<int>(sequence);
        if (static_cast<int>(state.k.size()) < (pos + 1) * nkv * dk)
            state.k.resize(static_cast<size_t>(pos + 1) * nkv * dk, 0.0f);
        if (static_cast<int>(state.v.size()) < (pos + 1) * nkv * dv)
            state.v.resize(static_cast<size_t>(pos + 1) * nkv * dv, 0.0f);
        std::copy(k.begin(), k.end(), state.k.begin() + static_cast<size_t>(pos) * nkv * dk);
        std::copy(v.begin(), v.end(), state.v.begin() + static_cast<size_t>(pos) * nkv * dv);

        // The indexer K write is unconditional, including the dense path.
        std::vector<float> ik, ikn;
        linear(p + "indexer.attn_k.weight", x, ik);
        layer_norm(ik, p + "indexer.k_norm.weight", p + "indexer.k_norm.bias",
                   cfg.indexer_norm_eps, ikn);
        if (static_cast<int>(state.indexer_k.size()) < (pos + 1) * di)
            state.indexer_k.resize(static_cast<size_t>(pos + 1) * di, 0.0f);
        std::copy(ikn.begin(), ikn.end(), state.indexer_k.begin() + static_cast<size_t>(pos) * di);
        const int n_kv = pos + 1;
        std::vector<std::vector<int>> selected;
        if (n_kv > cfg.indexer_top_k) {
            std::vector<float> qnorm, qi, iw;
            layer_norm(x, p + "indexer.q_norm.weight", p + "indexer.q_norm.bias",
                       cfg.indexer_norm_eps, qnorm);
            linear(p + "indexer.attn_q_b.weight", qnorm, qi);
            linear(p + "indexer.proj.weight", x, iw);
            const float iscale = 1.0f / std::sqrt(static_cast<float>(di * hi));
            for (int h = 0; h < hi; ++h) iw[h] *= iscale;
            selected.resize(1);
            std::vector<std::pair<float, int>> scores;
            scores.reserve(n_kv);
            for (int past = 0; past < n_kv; ++past) {
                float score = 0.0f;
                for (int h = 0; h < hi; ++h) {
                    float dot = 0.0f;
                    for (int j = 0; j < di; ++j)
                        dot += qi[h * di + j] * state.indexer_k[static_cast<size_t>(past) * di + j];
                    score += std::max(dot, 0.0f) * iw[h];
                }
                scores.emplace_back(score, past);
            }
            std::sort(scores.begin(), scores.end(), [](const auto& a, const auto& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            const int take = std::min(cfg.indexer_top_k, n_kv);
            for (int j = 0; j < take; ++j) selected[0].push_back(scores[j].second);
        }

        std::vector<float> attended(static_cast<size_t>(nq) * dv, 0.0f);
        const float scale = cfg.attention_scale();
        for (int h = 0; h < nq; ++h) {
            const int kh = nkv == 1 ? 0 : h * nkv / nq;
            std::vector<float> probs;
            if (selected.empty()) {
                probs.resize(n_kv);
                float mx = -std::numeric_limits<float>::infinity();
                for (int past = 0; past < n_kv; ++past) {
                    float dot = 0.0f;
                    for (int j = 0; j < dk; ++j)
                        dot += q[h * dk + j] * state.k[(static_cast<size_t>(past) * nkv + kh) * dk + j];
                    probs[past] = dot * scale;
                    mx = std::max(mx, probs[past]);
                }
                float sum = 0.0f;
                for (float& z : probs) { z = std::exp(z - mx); sum += z; }
                for (float& z : probs) z /= sum;
            } else {
                probs.resize(selected[0].size());
                float mx = -std::numeric_limits<float>::infinity();
                for (size_t j = 0; j < selected[0].size(); ++j) {
                    const int past = selected[0][j];
                    float dot = 0.0f;
                    for (int d = 0; d < dk; ++d)
                        dot += q[h * dk + d] * state.k[(static_cast<size_t>(past) * nkv + kh) * dk + d];
                    probs[j] = dot * scale;
                    mx = std::max(mx, probs[j]);
                }
                float sum = 0.0f;
                for (float& z : probs) { z = std::exp(z - mx); sum += z; }
                for (float& z : probs) z /= sum;
            }
            for (size_t j = 0; j < probs.size(); ++j) {
                const int past = selected.empty() ? static_cast<int>(j) : selected[0][j];
                for (int d = 0; d < dv; ++d)
                    attended[h * dv + d] += probs[j] * state.v[(static_cast<size_t>(past) * nkv + kh) * dv + d];
            }
        }
        std::vector<float> result;
        linear(p + "attn_output.weight", attended, result);
        return result;
    }

    std::vector<float> moe_forward(int layer, const std::vector<float>& shared_input,
                                   const std::vector<float>& routed_input) {
        const std::string p = "blk." + std::to_string(layer) + ".";
        std::vector<float> router, probs, bias, latent;
        linear(p + "ffn_gate_inp.weight", routed_input, router);
        linear(p + "ffn_latent_down.weight", routed_input, latent);
        const float* b = floats(p + "exp_probs_b.bias");
        bias.resize(router.size());
        probs.resize(router.size());
        for (size_t i = 0; i < router.size(); ++i) {
            probs[i] = sigmoid(router[i]);
            bias[i] = b[i];
        }
        const bool use_logits = cfg.router_bias_on_logits;
        std::vector<int> order(router.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int c) {
            const float sa = (use_logits ? router[a] : probs[a]) + bias[a];
            const float sc = (use_logits ? router[c] : probs[c]) + bias[c];
            return sa != sc ? sa > sc : a < c;
        });
        const int take = std::min(cfg.top_k, cfg.num_experts);
        std::vector<float> weights(take, 0.0f);
        float sum = 0.0f;
        for (int j = 0; j < take; ++j) {
            weights[j] = probs[order[j]];
            sum += weights[j];
        }
        if (cfg.expert_weights_norm) sum = std::max(sum, 6.103515625e-5f);
        else sum = 1.0f;
        for (float& w : weights) w = w / sum * cfg.expert_weights_scale;
        std::vector<float> routed(latent.size(), 0.0f);
        for (int j = 0; j < take; ++j) {
            const int e = order[j];
            std::vector<float> up, act, down;
            expert_linear(p + "ffn_up_exps.weight", e, latent, up);
            act.resize(up.size());
            for (size_t i = 0; i < up.size(); ++i) act[i] = relu_clamp_sqr(up[i], cfg.relu_clamp);
            expert_linear(p + "ffn_down_exps.weight", e, act, down);
            for (size_t i = 0; i < routed.size(); ++i) routed[i] += weights[j] * down[i];
        }
        std::vector<float> routed_norm;
        rms(routed, p + "ffn_routed_norm.weight", cfg.rms_norm_eps, routed_norm);
        std::vector<float> projected;
        linear(p + "ffn_latent_up.weight", routed_norm, projected);

        std::vector<float> shared_up, shared_act, shared;
        linear(p + "ffn_up_shexp.weight", shared_input, shared_up);
        shared_act.resize(shared_up.size());
        for (size_t i = 0; i < shared_up.size(); ++i)
            shared_act[i] = relu_clamp_sqr(shared_up[i], cfg.relu_clamp);
        linear(p + "ffn_down_shexp.weight", shared_act, shared);
        for (size_t i = 0; i < projected.size(); ++i) shared[i] += projected[i];
        return shared;
    }

    void forward_token(int64_t token, bool allow_graph = false) {
        if (!is_loaded) throw std::runtime_error("NemoChonk engine is not loaded");
        if (token < 0 || token >= cfg.vocab_size) throw std::runtime_error("token outside vocabulary");
        if (small_ready && small_device) {
            small_device->forward(token, allow_graph, logits, hidden);
            sequence = small_device->seq_len();
            tokens.push_back(token);
            stats.graph_captures = small_device->graph_captures();
            stats.graph_replays = small_device->graph_replays();
            return;
        }
        std::vector<float> emb;
        dequant_row("token_embd.weight", static_cast<int>(token), emb);
        const int h = cfg.hidden_size;
        const int s = cfg.hc_streams;
        std::vector<float> streams(static_cast<size_t>(s) * h);
        for (int j = 0; j < s; ++j) std::copy(emb.begin(), emb.end(), streams.begin() + size_t(j) * h);
        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& spec = cfg.layers[l];
            const std::string p = "blk." + std::to_string(l) + ".";
            std::vector<float> cur = read(p, "attn", "attn_norm.weight", streams);
            std::vector<float> shortcut;
            if (spec.has_moe) shortcut = read(p, "moe", "ffn_pre_exp_norm.weight", streams);
            std::vector<float> mixed = spec.has_mqa ? mqa_forward(l, cur) : gdp_forward(l, cur);
            write(p, "attn", mixed, streams);
            if (spec.has_dense_ffn || spec.has_moe) {
                std::vector<float> ffn_input = read(p, "ffn", "ffn_norm.weight", streams);
                std::vector<float> ffn_out;
                if (spec.has_moe) ffn_out = moe_forward(l, ffn_input, shortcut);
                else {
                    std::vector<float> up, act, down;
                    linear(p + "ffn_up.weight", ffn_input, up);
                    act.resize(up.size());
                    for (size_t i = 0; i < up.size(); ++i) act[i] = relu_clamp_sqr(up[i], cfg.relu_clamp);
                    linear(p + "ffn_down.weight", act, down);
                    ffn_out = std::move(down);
                }
                write(p, "ffn", ffn_out, streams);
            }
        }
        // hc_head_read is a global tensor, not a block tensor.
        hidden = read("", "head", "output_norm.weight", streams);
        linear("output.weight", hidden, logits);
        tokens.push_back(token);
        ++sequence;
    }

    void load_impl(const Options& opts) {
        options = opts;
        small_device.reset();
        small_ready = false;
        loader.close();
        loader.open(options.model_path);
        if (loader.get_string("general.architecture") != "nemochonk")
            throw std::runtime_error("GGUF is not a NemoChonk model");
        cfg = NemoChonkConfig::from_gguf(loader);
        if (options.encoder_layers > 0 && options.encoder_layers != cfg.num_layers)
            throw std::runtime_error("encoder_layers does not match block_count");
        if (options.encoder_experts > 0 && options.encoder_experts != cfg.num_experts)
            throw std::runtime_error("encoder_experts does not match expert_count");
        if (cfg.expert_gating_func != 2) throw std::runtime_error("only sigmoid NemoChonk routing is supported");
        fresh_state();
        stats = {};
        small_device = std::make_unique<NemoChonkSmallDevice>();
        small_ready = small_device->init(loader, cfg, options.graph_mode == NemoChonkGraphMode::Unified);
        if (small_ready) stats.vram_bytes = small_device->vram_bytes();
        is_loaded = true;
    }
};

NemoChonkEngine::NemoChonkEngine() : impl_(std::make_unique<Impl>()) {}
NemoChonkEngine::NemoChonkEngine(const Options& options) : impl_(std::make_unique<Impl>()) { load(options); }
NemoChonkEngine::~NemoChonkEngine() { if (impl_) impl_->loader.close(); }
NemoChonkEngine::NemoChonkEngine(NemoChonkEngine&&) noexcept = default;
NemoChonkEngine& NemoChonkEngine::operator=(NemoChonkEngine&&) noexcept = default;

void NemoChonkEngine::load(const Options& options) { impl_->load_impl(options); }
void NemoChonkEngine::reset() { if (impl_->is_loaded) impl_->fresh_state(); }
void NemoChonkEngine::release() {
    impl_->small_device.reset();
    impl_->small_ready = false;
    impl_->loader.close();
    impl_->is_loaded = false;
    impl_->fresh_state();
}
int NemoChonkEngine::prefill(const std::vector<int64_t>& input, std::atomic_bool& cancel) {
    if (!impl_->is_loaded) return -1;
    ++impl_->stats.prefill_calls;
    if (cancel.load()) { ++impl_->stats.cancelled; return -2; }
    if (input.empty()) return 0;
    size_t common = 0;
    const size_t limit = std::min(input.size(), impl_->tokens.size());
    while (common < limit && input[common] == impl_->tokens[common]) ++common;
    const bool extend = impl_->options.prefill_cache && input.size() >= impl_->tokens.size() &&
                        common == impl_->tokens.size();
    size_t begin = 0;
    if (extend) {
        begin = common;
        if (common > 0) ++impl_->stats.prefix_hits;
    } else {
        impl_->fresh_state();
        ++impl_->stats.prefix_misses;
    }
    for (size_t i = begin; i < input.size(); ++i) {
        if (cancel.load()) { ++impl_->stats.cancelled; return -2; }
        impl_->forward_token(input[i]);
        ++impl_->stats.tokens_processed;
    }
    return 0;
}
int NemoChonkEngine::decode_step(int64_t token, std::atomic_bool& cancel) {
    if (!impl_->is_loaded) return -1;
    ++impl_->stats.decode_calls;
    if (cancel.load()) { ++impl_->stats.cancelled; return -2; }
    impl_->forward_token(token, impl_->options.graph_mode == NemoChonkGraphMode::Unified);
    ++impl_->stats.tokens_processed;
    return 0;
}
int NemoChonkEngine::decode_greedy(int64_t token, std::atomic_bool& cancel) {
    const int rc = decode_step(token, cancel);
    if (rc != 0) return rc;
    return static_cast<int>(std::max_element(impl_->logits.begin(), impl_->logits.end()) - impl_->logits.begin());
}
const NemoChonkEngine::Stats& NemoChonkEngine::stats() const { return impl_->stats; }
int64_t NemoChonkEngine::seq_len() const { return impl_->sequence; }
bool NemoChonkEngine::loaded() const { return impl_->is_loaded; }
const std::vector<float>& NemoChonkEngine::logits_cpu() const { return impl_->logits; }
const std::vector<float>& NemoChonkEngine::last_hidden_normed_device() const { return impl_->hidden; }

}  // namespace hf
