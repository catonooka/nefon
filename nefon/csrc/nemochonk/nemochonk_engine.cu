#include "nemochonk_engine.hpp"

#include "nemochonk_draft.hpp"
#include "nemochonk_engine_device.cuh"
#include "ggml_quants.cuh"
#include "gguf_loader.hpp"
#include "nemochonk_config.hpp"
#include "prefix_ring_cache.cuh"
#include "prefix_disk_spill.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <list>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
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
    std::vector<float> hidden_history;
    std::unique_ptr<NemoChonkMtpDraft> draft;
    size_t draft_synced_len = 0;
    std::vector<std::vector<float>> draft_pending_prev_hidden;
    std::mt19937 spec_rng{std::random_device{}()};
    int64_t sequence = 0;
    int64_t state_kv_len = 0;
    bool photon_compressed = false;
    int photon_front = 0;
    int photon_tail = 0;
    int photon_c = 1;
    bool is_loaded = false;
    std::unique_ptr<NemoChonkSmallDevice> small_device;
    bool small_ready = false;

    struct SpecRollback {
        bool using_gpu = false;
        std::vector<std::vector<GdpState>> gdp_hist;
        std::vector<std::vector<float>> step_logits;
        std::vector<std::vector<float>> step_hiddens;
        std::vector<int64_t> tokens;
        std::vector<float> logits;
        std::vector<float> hidden;
        size_t hidden_history_size = 0;
        size_t draft_pending_size = 0;
        std::vector<int64_t> inputs;
        int64_t sequence = 0;
        int64_t kv_len = 0;
        bool photon_compressed = false;
        int photon_front = 0;
        int photon_tail = 0;
        int photon_c = 1;
        bool active = false;
    } spec_rollback;

    struct Snapshot {
        std::vector<GdpState> gdp;
        std::vector<MqaState> mqa;
        std::vector<int64_t> tokens;
        std::vector<float> logits;
        std::vector<float> hidden;
        int64_t sequence = 0;
        int64_t kv_len = 0;
        bool photon_compressed = false;
        int photon_front = 0;
        int photon_tail = 0;
        int photon_c = 1;
    };
    struct CacheEntry {
        Hash128 key;
        int64_t prefix_len = 0;
        Snapshot snapshot;
        size_t bytes = 0;
    };
    using Bytes = std::vector<uint8_t>;

    PrefixDiskSpill spill_;
    bool spill_ready = false;
    size_t disk_payload_bytes = 0;
    std::filesystem::path spill_root;
    std::filesystem::path index_path;
    std::unordered_map<Hash128, CacheEntry, Hash128Hasher> l2_cache;
    std::list<Hash128> l2_lru;
    size_t l2_bytes = 0;
    std::unordered_map<Hash128, int64_t, Hash128Hasher> disk_prefixes;

    static void put_pod(Bytes& b, const void* p, size_t n) {
        const size_t old = b.size();
        b.resize(old + n);
        std::memcpy(b.data() + old, p, n);
    }
    template <class T>
    static void put(Bytes& b, const T& value) { put_pod(b, &value, sizeof(T)); }
    static void put_floats(Bytes& b, const std::vector<float>& values) {
        put<uint64_t>(b, values.size());
        if (!values.empty()) put_pod(b, values.data(), values.size() * sizeof(float));
    }
    static void put_tokens(Bytes& b, const std::vector<int64_t>& values) {
        put<uint64_t>(b, values.size());
        if (!values.empty()) put_pod(b, values.data(), values.size() * sizeof(int64_t));
    }
    struct Reader {
        const uint8_t* data = nullptr;
        size_t size = 0;
        size_t pos = 0;
        bool ok = true;
        template <class T>
        T get() {
            if (pos + sizeof(T) > size) { ok = false; return T{}; }
            T value{};
            std::memcpy(&value, data + pos, sizeof(T));
            pos += sizeof(T);
            return value;
        }
        std::vector<float> floats() {
            const uint64_t n = get<uint64_t>();
            if (!ok || n > size / sizeof(float) || pos + n * sizeof(float) > size) {
                ok = false; return {};
            }
            std::vector<float> out(static_cast<size_t>(n));
            if (n) std::memcpy(out.data(), data + pos, static_cast<size_t>(n) * sizeof(float));
            pos += static_cast<size_t>(n) * sizeof(float);
            return out;
        }
        std::vector<int64_t> ints() {
            const uint64_t n = get<uint64_t>();
            if (!ok || n > size / sizeof(int64_t) || pos + n * sizeof(int64_t) > size) {
                ok = false; return {};
            }
            std::vector<int64_t> out(static_cast<size_t>(n));
            if (n) std::memcpy(out.data(), data + pos, static_cast<size_t>(n) * sizeof(int64_t));
            pos += static_cast<size_t>(n) * sizeof(int64_t);
            return out;
        }
    };

    uint64_t fingerprint() const {
        uint64_t h = 1469598103934665603ULL;
        auto mix = [&h](uint64_t v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        auto mix_f32 = [&](float f) {
            uint32_t bits = 0;
            std::memcpy(&bits, &f, sizeof(bits));
            mix(bits);
        };
        mix(static_cast<uint64_t>(cfg.num_layers));
        mix(static_cast<uint64_t>(cfg.hidden_size));
        mix(static_cast<uint64_t>(cfg.vocab_size));
        mix(static_cast<uint64_t>(cfg.hc_streams));
        mix(static_cast<uint64_t>(cfg.num_experts));
        mix(static_cast<uint64_t>(cfg.top_k));
        mix(static_cast<uint64_t>(cfg.moe_latent_size));
        mix(static_cast<uint64_t>(cfg.ssm_groups));
        mix(static_cast<uint64_t>(cfg.ssm_key_size));
        mix(static_cast<uint64_t>(cfg.ssm_inner_size));
        mix(static_cast<uint64_t>(cfg.ssm_conv_kernel));
        mix(static_cast<uint64_t>(cfg.ssm_householder_count));
        mix(static_cast<uint64_t>(cfg.attention_query_heads));
        mix(static_cast<uint64_t>(cfg.attention_key_length));
        mix(static_cast<uint64_t>(cfg.attention_value_length));
        mix(static_cast<uint64_t>(cfg.indexer_heads));
        mix(static_cast<uint64_t>(cfg.indexer_key_length));
        mix(static_cast<uint64_t>(cfg.indexer_top_k));
        mix(static_cast<uint64_t>(cfg.expert_weights_norm));
        mix(static_cast<uint64_t>(cfg.router_bias_on_logits));
        mix_f32(cfg.rms_norm_eps);
        mix_f32(cfg.indexer_norm_eps);
        mix_f32(cfg.relu_clamp);
        mix_f32(cfg.expert_weights_scale);
        mix_f32(cfg.ssm_decay_min);
        for (const auto& layer : cfg.layers) {
            mix(uint64_t(layer.has_mqa) | (uint64_t(layer.has_gdp3) << 1) |
                (uint64_t(layer.has_dense_ffn) << 2) | (uint64_t(layer.has_moe) << 3));
            mix(static_cast<uint64_t>(layer.n_head_kv));
        }
        for (unsigned char c : options.model_path) mix(c);
        return h;
    }

    Snapshot capture_snapshot() const {
        Snapshot s;
        if (small_ready && small_device) {
            std::vector<std::vector<float>> gdp_conv, gdp_state, mqa_k, mqa_v, mqa_ik;
            int64_t exported_kv_len = 0;
            if (small_device->export_state(gdp_conv, gdp_state, mqa_k, mqa_v, mqa_ik, exported_kv_len)) {
                s.gdp.resize(static_cast<size_t>(cfg.num_layers));
                s.mqa.resize(static_cast<size_t>(cfg.num_layers));
                for (int l = 0; l < cfg.num_layers; ++l) {
                    s.gdp[l].conv = std::move(gdp_conv[l]);
                    s.gdp[l].state = std::move(gdp_state[l]);
                    s.mqa[l].k = std::move(mqa_k[l]);
                    s.mqa[l].v = std::move(mqa_v[l]);
                    s.mqa[l].indexer_k = std::move(mqa_ik[l]);
                }
                s.kv_len = exported_kv_len;
            }
        } else {
            s.gdp = gdp;
            s.mqa = mqa;
            s.kv_len = state_kv_len;
        }
        s.tokens = tokens;
        s.logits = logits;
        s.hidden = hidden;
        s.sequence = sequence;
        s.photon_compressed = photon_compressed;
        s.photon_front = photon_front;
        s.photon_tail = photon_tail;
        s.photon_c = photon_c;
        return s;
    }

    Bytes snapshot_bytes(const Snapshot& s) const {
        Bytes b;
        const char magic[8] = {'N','C','S','N','A','P','0','1'};
        put_pod(b, magic, sizeof(magic));
        put<uint32_t>(b, 1);
        put<uint64_t>(b, fingerprint());
        put<int64_t>(b, s.sequence);
        put<int64_t>(b, s.kv_len);
        put<uint8_t>(b, uint8_t(s.photon_compressed));
        put<int32_t>(b, s.photon_front);
        put<int32_t>(b, s.photon_tail);
        put<int32_t>(b, s.photon_c);
        put<uint64_t>(b, s.gdp.size());
        for (const auto& state : s.gdp) { put_floats(b, state.conv); put_floats(b, state.state); }
        put<uint64_t>(b, s.mqa.size());
        for (const auto& state : s.mqa) {
            put_floats(b, state.k); put_floats(b, state.v); put_floats(b, state.indexer_k);
        }
        put_tokens(b, s.tokens);
        put_floats(b, s.logits);
        put_floats(b, s.hidden);
        return b;
    }

    bool snapshot_from_bytes(const Bytes& b, Snapshot& s) const {
        static const char magic[8] = {'N','C','S','N','A','P','0','1'};
        if (b.size() < 8 || std::memcmp(b.data(), magic, 8) != 0) return false;
        Reader r{b.data(), b.size(), 8, true};
        if (r.get<uint32_t>() != 1 || r.get<uint64_t>() != fingerprint()) return false;
        s = Snapshot{};
        s.sequence = r.get<int64_t>();
        s.kv_len = r.get<int64_t>();
        s.photon_compressed = r.get<uint8_t>() != 0;
        s.photon_front = r.get<int32_t>();
        s.photon_tail = r.get<int32_t>();
        s.photon_c = r.get<int32_t>();
        const uint64_t ng = r.get<uint64_t>();
        if (!r.ok || ng != static_cast<uint64_t>(cfg.num_layers)) return false;
        s.gdp.resize(static_cast<size_t>(ng));
        for (auto& state : s.gdp) { state.conv = r.floats(); state.state = r.floats(); }
        const uint64_t nm = r.get<uint64_t>();
        if (!r.ok || nm != static_cast<uint64_t>(cfg.num_layers)) return false;
        s.mqa.resize(static_cast<size_t>(nm));
        for (auto& state : s.mqa) {
            state.k = r.floats(); state.v = r.floats(); state.indexer_k = r.floats();
        }
        s.tokens = r.ints();
        s.logits = r.floats();
        s.hidden = r.floats();
        if (!r.ok || r.pos != b.size() || s.sequence < 0 || s.kv_len < 0 ||
            s.sequence != static_cast<int64_t>(s.tokens.size()) || s.kv_len > s.sequence)
            return false;
        return validate_snapshot(s);
    }

    bool validate_snapshot(const Snapshot& s) const {
        if (s.gdp.size() != static_cast<size_t>(cfg.num_layers) ||
            s.mqa.size() != static_cast<size_t>(cfg.num_layers) ||
            s.sequence != static_cast<int64_t>(s.tokens.size()) || s.kv_len < 0 ||
            s.kv_len > s.sequence) return false;
        if (s.photon_compressed && (s.photon_c <= 1 || s.kv_len >= s.sequence)) return false;
        if (!s.photon_compressed && s.kv_len != s.sequence) return false;
        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& spec = cfg.layers[l];
            if (spec.has_gdp3) {
                const size_t conv = static_cast<size_t>(cfg.gdp3_conv_state_len()) *
                                    static_cast<size_t>(cfg.gdp3_conv_channels());
                const size_t state = static_cast<size_t>(cfg.ssm_groups) *
                                     static_cast<size_t>(cfg.gdp3_value_per_head()) *
                                     static_cast<size_t>(cfg.ssm_key_size);
                if (s.gdp[l].conv.size() != conv || s.gdp[l].state.size() != state) return false;
            } else if (!s.gdp[l].conv.empty() || !s.gdp[l].state.empty()) {
                return false;
            }
            if (spec.has_mqa) {
                const size_t n = static_cast<size_t>(s.kv_len);
                const size_t nk = n * static_cast<size_t>(spec.n_head_kv) *
                                  static_cast<size_t>(cfg.attention_key_length);
                const size_t nv = n * static_cast<size_t>(spec.n_head_kv) *
                                  static_cast<size_t>(cfg.attention_value_length);
                const size_t ni = n * static_cast<size_t>(cfg.indexer_key_length);
                if (s.mqa[l].k.size() != nk || s.mqa[l].v.size() != nv ||
                    s.mqa[l].indexer_k.size() != ni) return false;
            } else if (!s.mqa[l].k.empty() || !s.mqa[l].v.empty() ||
                       !s.mqa[l].indexer_k.empty()) {
                return false;
            }
        }
        return true;
    }

    bool restore_snapshot(const Snapshot& s) {
        if (!validate_snapshot(s)) return false;
        bool imported_to_device = false;
        if (small_device && !options.force_cpu && !s.photon_compressed) {
            std::vector<std::vector<float>> gdp_conv(cfg.num_layers), gdp_state(cfg.num_layers),
                mqa_k(cfg.num_layers), mqa_v(cfg.num_layers), mqa_ik(cfg.num_layers);
            for (int l = 0; l < cfg.num_layers; ++l) {
                gdp_conv[l] = s.gdp[l].conv;
                gdp_state[l] = s.gdp[l].state;
                mqa_k[l] = s.mqa[l].k;
                mqa_v[l] = s.mqa[l].v;
                mqa_ik[l] = s.mqa[l].indexer_k;
            }
            imported_to_device = small_device->import_state(
                gdp_conv, gdp_state, mqa_k, mqa_v, mqa_ik, s.kv_len);
        }
        small_ready = imported_to_device;
        gdp = s.gdp;
        mqa = s.mqa;
        tokens = s.tokens;
        logits = s.logits;
        hidden = s.hidden;
        sequence = s.sequence;
        state_kv_len = s.kv_len;
        photon_compressed = s.photon_compressed;
        photon_front = s.photon_front;
        photon_tail = s.photon_tail;
        photon_c = s.photon_c;
        hidden_history.clear();
        draft_synced_len = 0;
        draft_pending_prev_hidden.clear();
        if (draft) draft->reset();
        update_kv_len();
        return true;
    }

    void sync_draft_from_trunk() {
        if (!draft) return;
        const size_t total = tokens.size();
        if (draft_synced_len > total) {
            draft->reset();
            draft_synced_len = 0;
            draft_pending_prev_hidden.clear();
        }
        if (draft_synced_len == total) return;

        const size_t width = static_cast<size_t>(cfg.hidden_size);
        const size_t need = total - draft_synced_len;
        std::vector<int64_t> slice_tokens(tokens.begin() + static_cast<ptrdiff_t>(draft_synced_len),
                                          tokens.end());
        if (draft_pending_prev_hidden.size() == need) {
            draft->ingest_trunk_states(slice_tokens, draft_pending_prev_hidden,
                                       static_cast<int>(need));
            draft_synced_len = total;
            draft_pending_prev_hidden.clear();
            return;
        }
        const size_t required = total * width;
        if (hidden_history.size() < required) {
            throw std::runtime_error("trunk hidden history is incomplete; cannot synchronize MTP draft");
        }
        std::vector<std::vector<float>> previous;
        previous.reserve(need);
        for (size_t i = draft_synced_len; i < total; ++i) {
            previous.emplace_back(width, 0.0f);
            if (i > 0) {
                const size_t offset = (i - 1) * width;
                std::copy(hidden_history.begin() + offset,
                          hidden_history.begin() + offset + width, previous.back().begin());
            }
        }
        draft->ingest_trunk_states(slice_tokens, previous, static_cast<int>(need));
        draft_synced_len = total;
        draft_pending_prev_hidden.clear();
        hidden_history.clear();
    }

    void load_draft_impl(const std::string& path) {
        auto next = std::make_unique<NemoChonkMtpDraft>();
        if (small_ready && small_device && small_device->token_embd_device() != nullptr) {
            NemoChonkMtpSharedEmbedding shared;
            shared.d_ptr = small_device->token_embd_device();
            shared.type = uint32_t(GgmlType::F32);
            shared.vocab_size = cfg.vocab_size;
            shared.hidden_size = cfg.hidden_size;
            next->load_shared_device(path, shared);
        } else {
            next->load_shared(path, loader);
        }
        draft = std::move(next);
        options.draft_model_path = path;
        stats.draft_vram_bytes = draft->vram_bytes();
        stats.draft_shared_embed = draft->uses_shared_embedding();
        draft_synced_len = 0;
        draft_pending_prev_hidden.clear();
        if (is_loaded && !tokens.empty()) sync_draft_from_trunk();
    }

    void fresh_state() {
        sequence = 0;
        state_kv_len = 0;
        stats.mqa_kv_len = 0;
        photon_compressed = false;
        photon_front = 0;
        photon_tail = 0;
        photon_c = 1;
        tokens.clear();
        logits.clear();
        hidden.clear();
        hidden_history.clear();
        if (draft) draft->reset();
        draft_synced_len = 0;
        draft_pending_prev_hidden.clear();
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
        if (small_device && !options.force_cpu) {
            small_device->reset();
            small_ready = true;
        } else {
            small_ready = false;
        }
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
        // Each layer owns its KV length.  Exact execution has sequence == pos;
        // PHOTON layers may deliberately have different compressed lengths.
        const size_t kv_width = static_cast<size_t>(nkv) * dk;
        const size_t vv_width = static_cast<size_t>(nkv) * dv;
        const size_t idx_width = static_cast<size_t>(di);
        if (kv_width == 0 || vv_width == 0 || idx_width == 0 ||
            state.k.size() % kv_width != 0 || state.v.size() % vv_width != 0 ||
            state.indexer_k.size() % idx_width != 0) {
            throw std::runtime_error("inconsistent NemoChonk MQA state widths");
        }
        const size_t pos = state.k.size() / kv_width;
        if (state.v.size() / vv_width != pos || state.indexer_k.size() / idx_width != pos ||
            pos >= static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("inconsistent NemoChonk MQA state lengths");
        }
        state.k.resize((pos + 1) * kv_width, 0.0f);
        state.v.resize((pos + 1) * vv_width, 0.0f);
        std::copy(k.begin(), k.end(), state.k.begin() + pos * kv_width);
        std::copy(v.begin(), v.end(), state.v.begin() + pos * vv_width);

        // The indexer K write is unconditional, including the dense path.
        std::vector<float> ik, ikn;
        linear(p + "indexer.attn_k.weight", x, ik);
        layer_norm(ik, p + "indexer.k_norm.weight", p + "indexer.k_norm.bias",
                   cfg.indexer_norm_eps, ikn);
        state.indexer_k.resize((pos + 1) * idx_width, 0.0f);
        std::copy(ikn.begin(), ikn.end(), state.indexer_k.begin() + pos * idx_width);
        const int n_kv = static_cast<int>(pos) + 1;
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

    int64_t current_kv_len() const {
        if (small_ready) return state_kv_len;
        int64_t result = 0;
        bool has_mqa = false;
        for (int l = 0; l < cfg.num_layers; ++l) {
            if (!cfg.layers[l].has_mqa) continue;
            has_mqa = true;
            const size_t width = static_cast<size_t>(cfg.layers[l].n_head_kv) *
                                 static_cast<size_t>(cfg.attention_key_length);
            if (width != 0)
                result = std::max(result, static_cast<int64_t>(mqa[l].k.size() / width));
        }
        // With no attention layers the token count is the only useful KV
        // position; for NemoChonk the attention layers define the compressed
        // length after PHOTON.
        return has_mqa ? result : sequence;
    }

    void update_kv_len() {
        state_kv_len = current_kv_len();
        stats.mqa_kv_len = static_cast<size_t>(std::max<int64_t>(state_kv_len, 0));
    }

    std::vector<float> initial_streams(int64_t token) const {
        std::vector<float> emb;
        dequant_row("token_embd.weight", static_cast<int>(token), emb);
        const int h = cfg.hidden_size;
        const int s = cfg.hc_streams;
        std::vector<float> streams(static_cast<size_t>(s) * h);
        for (int j = 0; j < s; ++j) std::copy(emb.begin(), emb.end(), streams.begin() + size_t(j) * h);
        return streams;
    }

    // Run one transformer layer without advancing the token counter.  The
    // PHOTON path uses this at layer level so its middle span can be pooled
    // before later layers, rather than compressing completed KV tensors.
    void forward_layer(int layer, std::vector<float>& streams) {
        const auto& spec = cfg.layers[layer];
        const std::string p = "blk." + std::to_string(layer) + ".";
        std::vector<float> cur = read(p, "attn", "attn_norm.weight", streams);
        std::vector<float> shortcut;
        if (spec.has_moe) shortcut = read(p, "moe", "ffn_pre_exp_norm.weight", streams);
        std::vector<float> mixed = spec.has_mqa ? mqa_forward(layer, cur) : gdp_forward(layer, cur);
        write(p, "attn", mixed, streams);
        if (spec.has_dense_ffn || spec.has_moe) {
            std::vector<float> ffn_input = read(p, "ffn", "ffn_norm.weight", streams);
            std::vector<float> ffn_out;
            if (spec.has_moe) ffn_out = moe_forward(layer, ffn_input, shortcut);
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

    void forward_token(int64_t token, bool allow_graph = false) {
        if (!is_loaded) throw std::runtime_error("NemoChonk engine is not loaded");
        if (token < 0 || token >= cfg.vocab_size) throw std::runtime_error("token outside vocabulary");
        const size_t width = static_cast<size_t>(cfg.hidden_size);
        std::vector<float> prev_h;
        if (draft) {
            if (!tokens.empty() && hidden.size() == width) prev_h = hidden;
            else prev_h.assign(width, 0.0f);
        }
        if (small_ready && small_device) {
            small_device->forward(token, allow_graph, logits, hidden);
            sequence = small_device->seq_len();
            tokens.push_back(token);
            state_kv_len = sequence;
            stats.mqa_kv_len = static_cast<size_t>(std::max<int64_t>(sequence, 0));
            stats.graph_captures = small_device->graph_captures();
            stats.graph_replays = small_device->graph_replays();
            if (draft) {
                draft_pending_prev_hidden.push_back(std::move(prev_h));
            } else if (hidden_history.size() < 4096 * width) {
                hidden_history.insert(hidden_history.end(), hidden.begin(), hidden.end());
            }
            return;
        }
        std::vector<float> streams = initial_streams(token);
        for (int l = 0; l < cfg.num_layers; ++l) forward_layer(l, streams);
        // hc_head_read is a global tensor, not a block tensor.
        hidden = read("", "head", "output_norm.weight", streams);
        linear("output.weight", hidden, logits);
        if (draft) {
            draft_pending_prev_hidden.push_back(std::move(prev_h));
        } else if (hidden_history.size() < 4096 * width) {
            hidden_history.insert(hidden_history.end(), hidden.begin(), hidden.end());
        }
        tokens.push_back(token);
        ++sequence;
        update_kv_len();
    }

    static int spec_argmax(const float* values, int n) {
        int best = 0;
        for (int i = 1; i < n; ++i)
            if (values[i] > values[best]) best = i;
        return best;
    }

    std::vector<int64_t> lookup_ngram_draft_impl(int64_t pending_token,
                                                  int max_draft, int ngram) const {
        if (max_draft <= 0 || ngram <= 0) return {};
        max_draft = std::min(max_draft, 7);
        const int len = static_cast<int>(tokens.size());
        const int oldest = len - (ngram - 1);
        if (oldest < 0) return {};
        // The candidate occurrence must end before the current history: at
        // least one token after it is needed to form a useful draft.
        for (int i = oldest; i >= 0; --i) {
            const int end = i + ngram;
            if (end >= len || tokens[i + ngram - 1] != pending_token) continue;
            bool match = true;
            for (int j = 0; j < ngram - 1; ++j) {
                if (tokens[i + j] != tokens[oldest + j]) { match = false; break; }
            }
            if (!match) continue;
            const int available = len - end;
            const int count = std::min(max_draft, available);
            return std::vector<int64_t>(tokens.begin() + end,
                                        tokens.begin() + end + count);
        }
        return {};
    }

    void restore_spec_base() {
        auto& rb = spec_rollback;
        if (rb.using_gpu && small_ready && small_device) {
            small_device->commit_verify(-1, static_cast<int>(rb.sequence));
        } else {
            // MQA/Indexer caches are append-only. Discard only the unverified
            // suffix instead of copying a complete KV cache for every draft token.
            for (int l = 0; l < cfg.num_layers; ++l) {
                const auto& layer = cfg.layers[l];
                if (!layer.has_mqa) continue;
                const size_t n = static_cast<size_t>(rb.kv_len);
                mqa[l].k.resize(n * static_cast<size_t>(layer.n_head_kv) *
                                static_cast<size_t>(cfg.attention_key_length));
                mqa[l].v.resize(n * static_cast<size_t>(layer.n_head_kv) *
                                static_cast<size_t>(cfg.attention_value_length));
                mqa[l].indexer_k.resize(n * static_cast<size_t>(cfg.indexer_key_length));
            }
            if (!rb.gdp_hist.empty()) gdp = rb.gdp_hist[0];
        }
        tokens = rb.tokens;
        logits = rb.logits;
        hidden = rb.hidden;
        hidden_history.resize(rb.hidden_history_size);
        draft_pending_prev_hidden.resize(rb.draft_pending_size);
        sequence = rb.sequence;
        state_kv_len = rb.kv_len;
        photon_compressed = rb.photon_compressed;
        photon_front = rb.photon_front;
        photon_tail = rb.photon_tail;
        photon_c = rb.photon_c;
        stats.mqa_kv_len = static_cast<size_t>(std::max<int64_t>(state_kv_len, 0));
    }

    std::vector<float> forward_verify_logits_impl(int64_t pending_token,
                                                   const std::vector<int64_t>& draft_tokens) {
        if (!is_loaded) throw std::runtime_error("NemoChonk engine is not loaded");
        if (photon_requested()) {
            throw std::runtime_error("speculative verify with PHOTON compression is not supported");
        }
        if (spec_rollback.active) throw std::runtime_error("speculative verify already active");
        if (draft_tokens.size() > 7) throw std::invalid_argument("draft_k must be <= 7");
        auto& rb = spec_rollback;
        rb = SpecRollback{};
        rb.using_gpu = (small_ready && small_device != nullptr);
        rb.tokens = tokens;
        rb.logits = logits;
        rb.hidden = hidden;
        rb.hidden_history_size = hidden_history.size();
        rb.draft_pending_size = draft_pending_prev_hidden.size();
        rb.sequence = sequence;
        rb.kv_len = state_kv_len;
        rb.photon_compressed = photon_compressed;
        rb.photon_front = photon_front;
        rb.photon_tail = photon_tail;
        rb.photon_c = photon_c;
        rb.inputs.reserve(draft_tokens.size() + 1);
        rb.inputs.push_back(pending_token);
        rb.inputs.insert(rb.inputs.end(), draft_tokens.begin(), draft_tokens.end());
        rb.step_logits.resize(rb.inputs.size());
        rb.step_hiddens.resize(rb.inputs.size());
        rb.active = true;

        std::vector<float> all_logits;
        all_logits.reserve(rb.inputs.size() * static_cast<size_t>(cfg.vocab_size));
        try {
            if (rb.using_gpu) {
                small_device->begin_verify();
                for (size_t i = 0; i < rb.inputs.size(); ++i) {
                    small_device->verify_step(static_cast<int>(i), rb.inputs[i],
                                              rb.step_logits[i], rb.step_hiddens[i]);
                    all_logits.insert(all_logits.end(),
                                      rb.step_logits[i].begin(), rb.step_logits[i].end());
                }
            } else {
                rb.gdp_hist.reserve(rb.inputs.size() + 1);
                rb.gdp_hist.push_back(gdp);
                for (size_t i = 0; i < rb.inputs.size(); ++i) {
                    const int64_t token = rb.inputs[i];
                    if (token < 0 || token >= cfg.vocab_size)
                        throw std::runtime_error("token outside vocabulary");
                    std::vector<float> streams = initial_streams(token);
                    for (int l = 0; l < cfg.num_layers; ++l) forward_layer(l, streams);
                    rb.step_hiddens[i] = read("", "head", "output_norm.weight", streams);
                    linear("output.weight", rb.step_hiddens[i], rb.step_logits[i]);
                    rb.gdp_hist.push_back(gdp);
                    all_logits.insert(all_logits.end(),
                                      rb.step_logits[i].begin(), rb.step_logits[i].end());
                }
            }
        } catch (...) {
            restore_spec_base();
            rb.active = false;
            rb.inputs.clear();
            rb.gdp_hist.clear();
            rb.step_logits.clear();
            rb.step_hiddens.clear();
            throw;
        }
        return all_logits;
    }

    void commit_verify_accept_impl(int n_accepted, int draft_k) {
        auto& rb = spec_rollback;
        if (!rb.active || draft_k != static_cast<int>(rb.inputs.size()) - 1 ||
            n_accepted < 0 || n_accepted > draft_k)
            throw std::invalid_argument("invalid speculative commit");

        const int n_commit = n_accepted + 1;
        const int64_t new_seq = rb.sequence + n_commit;
        const int64_t new_kv = rb.kv_len + n_commit;

        // O(1) rollback without replaying accepted tokens:
        // - GPU path calls launch_gdp3_rollback(..., accept_idx = n_accepted)
        //   and rewinds MQA/Indexer sequence length directly on device.
        // - CPU path restores gdp_hist[n_commit] and trims append-only MQA/Indexer tails.
        if (rb.using_gpu && small_ready && small_device) {
            small_device->commit_verify(n_accepted, static_cast<int>(new_seq));
        } else {
            gdp = rb.gdp_hist[static_cast<size_t>(n_commit)];
            for (int l = 0; l < cfg.num_layers; ++l) {
                const auto& layer = cfg.layers[l];
                if (!layer.has_mqa) continue;
                const size_t n = static_cast<size_t>(new_kv);
                mqa[l].k.resize(n * static_cast<size_t>(layer.n_head_kv) *
                                static_cast<size_t>(cfg.attention_key_length));
                mqa[l].v.resize(n * static_cast<size_t>(layer.n_head_kv) *
                                static_cast<size_t>(cfg.attention_value_length));
                mqa[l].indexer_k.resize(n * static_cast<size_t>(cfg.indexer_key_length));
            }
        }

        const size_t width = static_cast<size_t>(cfg.hidden_size);
        tokens = rb.tokens;
        hidden_history.resize(rb.hidden_history_size);
        draft_pending_prev_hidden.resize(rb.draft_pending_size);
        for (int i = 0; i < n_commit; ++i) {
            tokens.push_back(rb.inputs[static_cast<size_t>(i)]);
            if (draft) {
                if (i == 0) {
                    if (!rb.tokens.empty() && rb.hidden.size() == width) {
                        draft_pending_prev_hidden.push_back(rb.hidden);
                    } else {
                        draft_pending_prev_hidden.emplace_back(width, 0.0f);
                    }
                } else {
                    draft_pending_prev_hidden.push_back(rb.step_hiddens[static_cast<size_t>(i - 1)]);
                }
            } else if (hidden_history.size() < 4096 * width) {
                const auto& h_i = rb.step_hiddens[static_cast<size_t>(i)];
                hidden_history.insert(hidden_history.end(), h_i.begin(), h_i.end());
            }
        }

        logits = rb.step_logits[static_cast<size_t>(n_accepted)];
        hidden = rb.step_hiddens[static_cast<size_t>(n_accepted)];
        sequence = new_seq;
        state_kv_len = new_kv;
        stats.mqa_kv_len = static_cast<size_t>(std::max<int64_t>(state_kv_len, 0));

        rb.active = false;
        rb.inputs.clear();
        rb.gdp_hist.clear();
        rb.step_logits.clear();
        rb.step_hiddens.clear();
        rb.tokens.clear();
        rb.logits.clear();
        rb.hidden.clear();
    }

    std::vector<float> spec_probabilities(const float* logits, int n,
                                           float temperature, float top_p) const {
        std::vector<double> p(n);
        double mx = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < n; ++i) mx = std::max(mx, static_cast<double>(logits[i]) / temperature);
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            p[i] = std::exp(static_cast<double>(logits[i]) / temperature - mx);
            sum += p[i];
        }
        for (double& v : p) v /= sum;
        if (top_p < 1.0f) {
            std::vector<int> order(n);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return p[a] != p[b] ? p[a] > p[b] : a < b;
            });
            std::vector<bool> keep(n, false);
            double cumulative = 0.0;
            for (int idx : order) {
                keep[idx] = true;
                cumulative += p[idx];
                if (cumulative >= top_p) break;
            }
            sum = 0.0;
            for (int i = 0; i < n; ++i) {
                if (!keep[i]) p[i] = 0.0;
                sum += p[i];
            }
            for (double& v : p) v /= sum;
        }
        return std::vector<float>(p.begin(), p.end());
    }

    int spec_sample(const std::vector<float>& p) {
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        const double r = uniform(spec_rng);
        double cumulative = 0.0;
        for (size_t i = 0; i < p.size(); ++i) {
            cumulative += p[i];
            if (r <= cumulative) return static_cast<int>(i);
        }
        return static_cast<int>(p.size() - 1);
    }

    NemoChonkSpecVerifyResult verify_draft_tokens_impl(
        int64_t pending_token, const std::vector<int64_t>& draft_tokens,
        bool greedy, float temperature, float top_p,
        const std::vector<float>* draft_logits) {
        if (!(temperature > 0.0f) || top_p <= 0.0f || top_p > 1.0f)
            throw std::invalid_argument("invalid speculative sampling parameters");
        const int k = static_cast<int>(draft_tokens.size());
        if (!greedy && k > 0 &&
            (!draft_logits || draft_logits->size() != static_cast<size_t>(k) * cfg.vocab_size))
            throw std::invalid_argument("speculative sampling requires one draft logits row per token");
        const std::vector<float> all = forward_verify_logits_impl(pending_token, draft_tokens);
        const int vocab = cfg.vocab_size;
        int accepted = 0;
        int next = 0;
        auto finish = [&](int n_acc, int next_token) {
            NemoChonkSpecVerifyResult result;
            result.n_accepted = n_acc;
            result.n_forwarded = k + 1;
            result.tokens.insert(result.tokens.end(), draft_tokens.begin(),
                                 draft_tokens.begin() + n_acc);
            result.tokens.push_back(next_token);
            stats.spec_proposed += static_cast<uint64_t>(k);
            stats.spec_accepted += static_cast<uint64_t>(n_acc);
            commit_verify_accept_impl(n_acc, k);
            return result;
        };
        if (greedy) {
            for (; accepted < k; ++accepted) {
                const int target = spec_argmax(all.data() + accepted * vocab, vocab);
                if (target != draft_tokens[accepted]) break;
            }
            next = spec_argmax(all.data() + accepted * vocab, vocab);
            return finish(accepted, next);
        }

        // Speculative sampling: accept d with min(1, p(d)/q(d)); on
        // rejection sample the correction from normalized max(0, p-q).
        for (; accepted < k; ++accepted) {
            const auto p = spec_probabilities(all.data() + accepted * vocab, vocab,
                                               temperature, top_p);
            const auto q = spec_probabilities(draft_logits->data() + accepted * vocab, vocab,
                                               temperature, top_p);
            const int d = static_cast<int>(draft_tokens[accepted]);
            const double acceptance = q[d] > 0.0f ? std::min(1.0, double(p[d]) / q[d]) : 0.0;
            std::uniform_real_distribution<double> uniform(0.0, 1.0);
            if (uniform(spec_rng) < acceptance) continue;
            std::vector<float> adjusted(vocab, 0.0f);
            double sum = 0.0;
            for (int i = 0; i < vocab; ++i) {
                adjusted[i] = std::max(0.0f, p[i] - q[i]);
                sum += adjusted[i];
            }
            if (sum <= 0.0) adjusted = p;
            else for (float& v : adjusted) v = static_cast<float>(v / sum);
            return finish(accepted, spec_sample(adjusted));
        }
        const auto bonus = spec_probabilities(all.data() + accepted * vocab, vocab,
                                               temperature, top_p);
        return finish(accepted, spec_sample(bonus));
    }

    bool cache_enabled() const {
        return options.prefix_cache_slots > 0 || options.prefix_cache_mib > 0;
    }
    bool photon_requested() const { return options.photon_c > 1 && options.photon_threshold > 0; }
    bool photon_applicable(const std::vector<int64_t>& input) const {
        const int n = static_cast<int>(input.size());
        if (!photon_requested() || n < options.photon_threshold) return false;
        if (cfg.num_layers < 3 || cfg.layers[0].has_mqa || cfg.layers[1].has_mqa) return false;
        const int c = options.photon_c;
        const int front = std::max(0, std::min(n, options.photon_front_exact));
        int tail = std::max(0, std::min(n - front, options.photon_tail_exact));
        if (c <= 1 || tail <= 0 || n - front - tail < c) return false;
        int middle = (n - tail) - front;
        const int remainder = middle % c;
        middle -= remainder;
        tail += remainder;
        const int pooled_count = middle / c;
        return pooled_count > 0 && middle > 0 && tail > 0;
    }

    Hash128 tenant_salt_hash() const { return Hash128{options.tenant_salt_hi, options.tenant_salt}; }

    Hash128 prefix_hash(const std::vector<int64_t>& values, size_t count) const {
        if (count == 0) return Hash128{};
        const Hash128 salt = tenant_salt_hash();
        const size_t pinned = static_cast<size_t>(std::max(0, options.kvgov_pinned_prefix));
        Hash128 hash{};
        size_t offset = 0;
        while (offset < count) {
            const int n = static_cast<int>(std::min<size_t>(2048, count - offset));
            const size_t block_end = offset + static_cast<size_t>(n);
            Hash128 parent = hash;
            // KVGov boundary salting (matching lsa_auth.hpp::blake3_128_chain_salted):
            // blocks strictly inside [0 .. pinned) remain public; the first block
            // crossing `pinned` (or block 0 when pinned == 0) XORs tenant_salt.
            if (!salt.is_zero() && offset <= pinned && pinned < block_end) {
                parent.hi ^= salt.hi;
                parent.lo ^= salt.lo;
            }
            hash = blake3_128_chain(parent, values.data() + offset, n);
            offset = block_end;
        }
        return hash;
    }

    static bool atomic_write_bytes(const std::filesystem::path& path, const Bytes& bytes) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) return false;
        auto tmp = path;
        tmp += ".tmp";
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out) return false;
            if (!bytes.empty()) out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
            out.flush();
            if (!out) { out.close(); std::filesystem::remove(tmp, ec); return false; }
        }
        std::filesystem::rename(tmp, path, ec);
        if (ec) {
            std::error_code ignored;
            std::filesystem::remove(tmp, ignored);
            return false;
        }
        return true;
    }
    static bool read_bytes_file(const std::filesystem::path& path, Bytes& bytes) {
        std::ifstream in(path, std::ios::binary);
        if (!in) return false;
        in.seekg(0, std::ios::end);
        const std::streamoff n = in.tellg();
        if (n < 0) return false;
        in.seekg(0, std::ios::beg);
        bytes.resize(static_cast<size_t>(n));
        if (n && !in.read(reinterpret_cast<char*>(bytes.data()), n)) return false;
        return true;
    }

    void save_disk_index() {
        if (index_path.empty()) return;
        Bytes b;
        const char magic[8] = {'N','C','I','D','X','0','1','\0'};
        put_pod(b, magic, 8);
        put<uint64_t>(b, fingerprint());
        put<uint64_t>(b, disk_prefixes.size());
        for (const auto& item : disk_prefixes) {
            put<uint64_t>(b, item.first.hi);
            put<uint64_t>(b, item.first.lo);
            put<int64_t>(b, item.second);
        }
        atomic_write_bytes(index_path, b);
    }
    void load_disk_index() {
        disk_prefixes.clear();
        if (index_path.empty()) return;
        Bytes b;
        if (!read_bytes_file(index_path, b) || b.size() < 24) return;
        const char magic[8] = {'N','C','I','D','X','0','1','\0'};
        if (std::memcmp(b.data(), magic, 8) != 0) return;
        Reader r{b.data(), b.size(), 8, true};
        if (r.get<uint64_t>() != fingerprint()) return;
        const uint64_t count = r.get<uint64_t>();
        if (!r.ok || count > b.size() / 24) return;
        for (uint64_t i = 0; i < count; ++i) {
            Hash128 key{r.get<uint64_t>(), r.get<uint64_t>()};
            const int64_t prefix = r.get<int64_t>();
            if (!r.ok || prefix <= 0) return;
            if (spill_ready && spill_.has_state(key)) disk_prefixes[key] = prefix;
        }
    }

    size_t estimate_l3_slot_bytes() const {
        // Stable per-model L3 state slot size, decoupled from the L2 RAM budget
        // so changing --prefix-cache-mib never invalidates existing L3 files or
        // bloats per-entry NVMe allocations.
        size_t payload = 64ULL << 10;  // header + metadata headroom
        const size_t cap_seq = static_cast<size_t>(std::min(std::max(cfg.context_length, 256), 2048));
        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& spec = cfg.layers[l];
            if (spec.has_gdp3) {
                const size_t conv_n = static_cast<size_t>(cfg.gdp3_conv_state_len()) *
                                      static_cast<size_t>(cfg.gdp3_conv_channels());
                const size_t state_n = static_cast<size_t>(cfg.ssm_groups) *
                                       static_cast<size_t>(cfg.gdp3_value_per_head()) *
                                       static_cast<size_t>(cfg.ssm_key_size);
                payload += (conv_n + state_n) * sizeof(float);
            }
            if (spec.has_mqa) {
                const size_t nkv = static_cast<size_t>(spec.n_head_kv);
                const size_t per_tok = nkv * static_cast<size_t>(cfg.attention_key_length) +
                                       nkv * static_cast<size_t>(cfg.attention_value_length) +
                                       static_cast<size_t>(cfg.indexer_key_length);
                payload += cap_seq * per_tok * sizeof(float);
            }
        }
        payload += cap_seq * sizeof(int64_t);
        payload += (static_cast<size_t>(cfg.vocab_size) + static_cast<size_t>(cfg.hidden_size)) * sizeof(float);
        const size_t mib = (payload + (1ULL << 20) - 1) >> 20;
        return std::max<size_t>(1ULL << 20, mib << 20);
    }

    void init_prefix_cache() {
        if (spill_ready) { spill_.flush(); spill_.release(); spill_ready = false; }
        l2_cache.clear();
        l2_lru.clear();
        l2_bytes = 0;
        disk_prefixes.clear();
        spill_root.clear();
        index_path.clear();
        disk_payload_bytes = 0;
        if (!cache_enabled()) return;
        const std::string configured_dir = !options.prefix_spill_dir.empty()
            ? options.prefix_spill_dir : options.ssd_kv_dir;
        if (configured_dir.empty()) return;
        disk_payload_bytes = estimate_l3_slot_bytes();
        spill_root = std::filesystem::path(configured_dir) /
                     ("nemochonk-" + std::to_string(fingerprint()));
        index_path = std::filesystem::path(configured_dir) /
                     ("nemochonk-" + std::to_string(fingerprint()) + ".index");
        size_t max_bytes = options.prefix_spill_gb > 0
            ? static_cast<size_t>(options.prefix_spill_gb) << 30
            : std::max<size_t>(16ULL << 20, disk_payload_bytes * 4);
        max_bytes = std::max(max_bytes, disk_payload_bytes * 2);
        spill_ready = spill_.init(spill_root.string(), max_bytes, 0, disk_payload_bytes, 0x20);
        if (spill_ready) load_disk_index();
    }

    bool disk_read_snapshot(Hash128 key, Snapshot& snapshot) {
        if (!spill_ready || disk_payload_bytes < 8) return false;
        std::vector<uint8_t> padded(disk_payload_bytes, 0);
        if (!spill_.read_state(key, padded.data(), padded.size())) return false;
        uint64_t actual = 0;
        std::memcpy(&actual, padded.data(), sizeof(actual));
        if (actual == 0 || actual > disk_payload_bytes - 8) return false;
        Bytes bytes(padded.begin() + 8, padded.begin() + 8 + static_cast<size_t>(actual));
        return snapshot_from_bytes(bytes, snapshot);
    }

    void write_disk_snapshot(Hash128 key, int64_t prefix_len, const Bytes& bytes) {
        if (!spill_ready || bytes.size() + 8 > disk_payload_bytes) return;
        auto existing = disk_prefixes.find(key);
        if (existing != disk_prefixes.end() && existing->second == prefix_len && spill_.has_state(key)) {
            return;
        }
        Bytes padded(disk_payload_bytes, 0);
        const uint64_t actual = bytes.size();
        std::memcpy(padded.data(), &actual, sizeof(actual));
        std::memcpy(padded.data() + 8, bytes.data(), bytes.size());
        PrefixDiskSpill::StateDiskMeta meta;
        meta.prefix_tokens = static_cast<int>(std::min<int64_t>(prefix_len, std::numeric_limits<int>::max()));
        meta.comp_start = 0;
        meta.comp_end = meta.prefix_tokens;
        meta.n_tiles = 0;
        spill_.enqueue_state(key, meta, padded.data(), padded.size());
        spill_.flush();
        disk_prefixes[key] = prefix_len;
        ++stats.prefix_l3_spills;
        save_disk_index();
    }

    void cache_put_snapshot(Hash128 key, int64_t prefix_len, const Snapshot& snapshot) {
        if (!cache_enabled() || snapshot.photon_compressed || prefix_len <= 0) return;
        if (!validate_snapshot(snapshot)) return;
        const Bytes bytes = snapshot_bytes(snapshot);
        const size_t budget = options.prefix_cache_mib > 0
            ? options.prefix_cache_mib << 20 : std::numeric_limits<size_t>::max();
        if (bytes.size() > budget) {
            write_disk_snapshot(key, prefix_len, bytes);
            return;
        }
        auto old = l2_cache.find(key);
        if (old != l2_cache.end()) {
            l2_lru.remove(key);
            l2_bytes -= old->second.bytes;
            l2_cache.erase(old);
        }
        l2_cache.emplace(key, CacheEntry{key, prefix_len, snapshot, bytes.size()});
        l2_bytes += bytes.size();
        l2_lru.push_front(key);
        const size_t max_slots = options.prefix_cache_slots > 0
            ? static_cast<size_t>(options.prefix_cache_slots)
            : std::numeric_limits<size_t>::max();
        while (!l2_lru.empty() && (l2_cache.size() > max_slots || l2_bytes > budget)) {
            const Hash128 victim = l2_lru.back();
            auto it = l2_cache.find(victim);
            if (it != l2_cache.end()) {
                write_disk_snapshot(victim, it->second.prefix_len, snapshot_bytes(it->second.snapshot));
                l2_bytes -= it->second.bytes;
                l2_cache.erase(it);
            }
            l2_lru.pop_back();
        }
    }

    bool restore_prefix(const std::vector<int64_t>& input, size_t& begin, size_t min_len = 0) {
        if (!cache_enabled()) return false;
        std::set<int64_t, std::greater<int64_t>> lengths;
        for (const auto& item : l2_cache) lengths.insert(item.second.prefix_len);
        for (const auto& item : disk_prefixes) lengths.insert(item.second);
        for (int64_t len : lengths) {
            if (len <= static_cast<int64_t>(min_len) || static_cast<size_t>(len) > input.size()) continue;
            const size_t n = static_cast<size_t>(len);
            const Hash128 key = prefix_hash(input, n);
            auto lit = l2_cache.find(key);
            if (lit != l2_cache.end() && lit->second.prefix_len == len &&
                lit->second.snapshot.tokens.size() >= n &&
                std::equal(input.begin(), input.begin() + n, lit->second.snapshot.tokens.begin())) {
                Snapshot snapshot = lit->second.snapshot;
                if (!restore_snapshot(snapshot)) continue;
                l2_lru.remove(key);
                l2_lru.push_front(key);
                ++stats.prefix_cache_hits;
                ++stats.prefix_hits;
                stats.reused_tokens = n;
                begin = n;
                return true;
            }
            auto dit = disk_prefixes.find(key);
            if (dit == disk_prefixes.end() || dit->second != len) continue;
            if (!spill_ready || !spill_.has_state(key)) {
                disk_prefixes.erase(dit);
                save_disk_index();
                continue;
            }
            Snapshot snapshot;
            if (!disk_read_snapshot(key, snapshot) || snapshot.tokens.size() < n ||
                !std::equal(input.begin(), input.begin() + n, snapshot.tokens.begin())) continue;
            if (!restore_snapshot(snapshot)) continue;
            ++stats.prefix_cache_hits;
            ++stats.prefix_hits;
            ++stats.prefix_l3_hits;
            stats.reused_tokens = n;
            begin = n;
            // Re-materialize the frequently used prefix in L2; the eviction
            // path will spill another entry if the configured slot count is full.
            cache_put_snapshot(key, len, snapshot);
            return true;
        }
        return false;
    }

    std::filesystem::path session_path(const std::string& dir) const {
        const std::string selected = dir.empty() ? options.session_resume_dir : dir;
        if (selected.empty()) return {};
        return std::filesystem::path(selected) / "session.ncs";
    }
    bool save_session_impl(const std::string& dir) {
        const auto path = session_path(dir);
        if (path.empty()) return false;
        const Snapshot snap = capture_snapshot();
        if (!validate_snapshot(snap)) return false;
        return atomic_write_bytes(path, snapshot_bytes(snap));
    }
    bool restore_session_impl(const std::string& dir) {
        const auto path = session_path(dir);
        Bytes bytes;
        Snapshot snapshot;
        if (path.empty() || !read_bytes_file(path, bytes) || !snapshot_from_bytes(bytes, snapshot) ||
            !restore_snapshot(snapshot)) {
            ++stats.session_resume_misses;
            return false;
        }
        ++stats.session_resume_hits;
        return true;
    }

    // Return 1 when the requested layout is not applicable, 0 after a
    // successful compressed prefill, and -2 when cancelled.
    int photon_prefill(const std::vector<int64_t>& input, std::atomic_bool& cancel) {
        if (!photon_applicable(input)) return 1;
        const int n = static_cast<int>(input.size());
        for (int64_t token : input) {
            if (token < 0 || token >= cfg.vocab_size)
                throw std::runtime_error("token outside vocabulary");
        }
        const int c = options.photon_c;
        const int front = std::max(0, std::min(n, options.photon_front_exact));
        int tail = std::max(0, std::min(n - front, options.photon_tail_exact));
        int middle_end = n - tail;
        int middle = middle_end - front;
        const int remainder = middle % c;
        middle_end -= remainder;
        tail += remainder;
        middle -= remainder;
        const int pooled_count = middle / c;
        if (pooled_count <= 0 || middle_end <= front || tail <= 0) return 1;

        // PHOTON splits execution between layers 0..1 (exact 1x) and layers
        // 2..N-1 (1/C coarse), so run this sequence on the host layer path.
        small_ready = false;

        auto abort_clean = [&]() -> int {
            fresh_state();
            return -2;
        };

        for (int i = 0; i < front; ++i) {
            if (cancel.load(std::memory_order_relaxed)) return abort_clean();
            forward_token(input[i]);
        }
        if (cancel.load(std::memory_order_relaxed)) return abort_clean();

        auto front_gdp = gdp;
        auto front_mqa = mqa;
        const auto front_hidden = hidden;
        const auto front_logits = logits;

        // Exact 1x processing of layers 0..1 produces the streams that will
        // be pooled.  Their recurrent state is kept separately from the
        // coarse state of later layers.
        std::vector<std::vector<float>> exact_middle;
        exact_middle.reserve(static_cast<size_t>(middle));
        for (int i = front; i < middle_end; ++i) {
            if (cancel.load(std::memory_order_relaxed)) return abort_clean();
            auto streams = initial_streams(input[i]);
            forward_layer(0, streams);
            forward_layer(1, streams);
            exact_middle.push_back(std::move(streams));
        }
        auto middle_gdp = gdp;
        auto middle_mqa = mqa;

        // Later layers start at the front boundary and see only the pooled
        // middle stream.  Restoring the front state is essential: the exact
        // middle pass above must not advance layers 2..n-1 twice.
        gdp = front_gdp;
        mqa = front_mqa;
        const int h = cfg.hidden_size;
        const int streams_count = cfg.hc_streams;
        const double eps = static_cast<double>(cfg.rms_norm_eps);
        std::vector<std::vector<float>> pooled_streams;
        pooled_streams.reserve(static_cast<size_t>(pooled_count));
        for (int j = 0; j < pooled_count; ++j) {
            if (cancel.load(std::memory_order_relaxed)) return abort_clean();
            std::vector<float> pooled(static_cast<size_t>(streams_count) * h, 0.0f);
            for (int s = 0; s < streams_count; ++s) {
                double sum_rms = 0.0;
                for (int q = 0; q < c; ++q) {
                    const auto& x = exact_middle[static_cast<size_t>(j * c + q)];
                    double token_sq = 0.0;
                    for (int i = 0; i < h; ++i) {
                        const double v = x[static_cast<size_t>(s) * h + i];
                        token_sq += v * v;
                        pooled[static_cast<size_t>(s) * h + i] += static_cast<float>(v / c);
                    }
                    sum_rms += std::sqrt(token_sq / static_cast<double>(h) + eps);
                }
                const double mean_rms = sum_rms / static_cast<double>(c);
                double mean_energy = 0.0;
                for (int i = 0; i < h; ++i) {
                    const double v = pooled[static_cast<size_t>(s) * h + i];
                    mean_energy += v * v;
                }
                const double cur_rms = std::sqrt(mean_energy / static_cast<double>(h) + eps);
                const double gain = mean_rms / std::max(cur_rms, 1e-6);
                for (int i = 0; i < h; ++i)
                    pooled[static_cast<size_t>(s) * h + i] =
                        static_cast<float>(pooled[static_cast<size_t>(s) * h + i] * gain);
            }
            pooled_streams.push_back(std::move(pooled));
        }

        for (int j = 0; j < pooled_count; ++j) {
            if (cancel.load(std::memory_order_relaxed)) return abort_clean();
            auto streams = pooled_streams[j];
            for (int l = 2; l < cfg.num_layers; ++l) forward_layer(l, streams);
        }
        auto coarse_gdp = gdp;
        auto coarse_mqa = mqa;

        // Layers 0..1 retain their exact middle recurrent state; later
        // layers retain the coarse state.  MQA positions are derived from
        // each layer's own KV length, so tail and subsequent decode remain
        // causal even though the layer lengths differ.
        gdp = std::move(coarse_gdp);
        mqa = std::move(coarse_mqa);
        for (int l = 0; l < 2; ++l) {
            gdp[l] = middle_gdp[l];
            mqa[l] = middle_mqa[l];
        }
        tokens.assign(input.begin(), input.begin() + middle_end);
        sequence = middle_end;
        hidden = front_hidden;
        logits = front_logits;
        photon_compressed = true;
        photon_front = front;
        photon_tail = tail;
        photon_c = c;
        stats.photon_compressed_tokens = static_cast<size_t>(pooled_count);
        update_kv_len();

        // Exact 1x tail through every layer.  Each MQA layer appends at its
        // own current length; GDP layers simply advance their recurrence.
        for (int i = middle_end; i < n; ++i) {
            if (cancel.load(std::memory_order_relaxed)) return abort_clean();
            forward_token(input[i]);
        }
        photon_compressed = true;
        photon_front = front;
        photon_tail = tail;
        photon_c = c;
        stats.photon_compressed_tokens = static_cast<size_t>(pooled_count);
        update_kv_len();
        return 0;
    }

    void persist_session_if_configured() {
        if (!options.session_resume_dir.empty()) save_session_impl({});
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
        stats = {};
        if (!options.force_cpu) {
            small_device = std::make_unique<NemoChonkSmallDevice>();
            if (small_device->init(loader, cfg, options.graph_mode == NemoChonkGraphMode::Unified)) {
                small_ready = true;
                stats.vram_bytes = small_device->vram_bytes();
            } else {
                small_device.reset();
                small_ready = false;
            }
        }
        fresh_state();
        init_prefix_cache();
        is_loaded = true;
        if (!options.draft_model_path.empty()) load_draft_impl(options.draft_model_path);
        if (!options.session_resume_dir.empty()) restore_session_impl({});
    }
};

NemoChonkEngine::NemoChonkEngine() : impl_(std::make_unique<Impl>()) {}
NemoChonkEngine::NemoChonkEngine(const Options& options) : impl_(std::make_unique<Impl>()) { load(options); }
NemoChonkEngine::~NemoChonkEngine() {
    if (!impl_) return;
    if (impl_->spill_ready) { impl_->spill_.flush(); impl_->spill_.release(); }
    impl_->loader.close();
}
NemoChonkEngine::NemoChonkEngine(NemoChonkEngine&&) noexcept = default;
NemoChonkEngine& NemoChonkEngine::operator=(NemoChonkEngine&&) noexcept = default;

void NemoChonkEngine::load(const Options& options) { impl_->load_impl(options); }

void NemoChonkEngine::load_draft(const std::string& path) {
    if (!impl_ || !impl_->is_loaded) throw std::runtime_error("NemoChonk engine is not loaded");
    impl_->load_draft_impl(path);
}

std::vector<int64_t> NemoChonkEngine::propose_draft_tokens(int64_t pending_token, int max_draft,
                                                            std::vector<float>* draft_logits) {
    if (!impl_ || !impl_->is_loaded) throw std::runtime_error("NemoChonk engine is not loaded");
    if (draft_logits) draft_logits->clear();
    const int count = max_draft > 0 ? max_draft : impl_->options.draft_k;
    if (count <= 0) return {};

    // Prompt lookup is the cheap, exact prior: use it whenever the pending
    // suffix has a match, and fall through to native MTP otherwise.
    if (impl_->options.ngram_draft) {
        auto ngram = impl_->lookup_ngram_draft_impl(pending_token, count,
                                                     std::max(1, impl_->options.ngram_n));
        if (!ngram.empty()) return ngram;
    }
    if (!impl_->draft)
        throw std::runtime_error("no NemoChonk MTP or prompt-lookup drafter matched");
    impl_->sync_draft_from_trunk();

    const auto saved = impl_->draft->snapshot();
    try {
        std::vector<int64_t> result;
        if (impl_->small_ready && impl_->small_device && !impl_->tokens.empty() &&
            impl_->small_device->hidden_device() != nullptr) {
            result = impl_->draft->propose_tokens_device(
                pending_token, impl_->small_device->hidden_device(), count, draft_logits);
        } else {
            std::vector<float> trunk_hidden = impl_->hidden;
            const size_t width = static_cast<size_t>(impl_->cfg.hidden_size);
            if (trunk_hidden.size() != width) trunk_hidden.assign(width, 0.0f);
            result = impl_->draft->propose_tokens(pending_token, trunk_hidden, count, draft_logits);
        }
        impl_->draft->restore(saved);
        return result;
    } catch (...) {
        impl_->draft->restore(saved);
        throw;
    }
}

void NemoChonkEngine::reset() { if (impl_->is_loaded) impl_->fresh_state(); }
void NemoChonkEngine::release() {
    if (impl_->is_loaded) impl_->persist_session_if_configured();
    if (impl_->spill_ready) { impl_->spill_.flush(); impl_->spill_.release(); impl_->spill_ready = false; }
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
    impl_->stats.reused_tokens = 0;
    size_t begin = 0;
    bool cache_hit = false;
    if (impl_->photon_applicable(input)) {
        // A compressed snapshot has a different KV position from its token
        // count.  PHOTON prefill always starts from a clean exact state.
        impl_->fresh_state();
        ++impl_->stats.prefix_misses;
        if (impl_->cache_enabled()) ++impl_->stats.prefix_cache_misses;
        const int photon_rc = impl_->photon_prefill(input, cancel);
        if (photon_rc == 0) {
            impl_->stats.tokens_processed += input.size();
            impl_->persist_session_if_configured();
            return 0;
        }
        if (photon_rc < 0) {
            ++impl_->stats.cancelled;
            return photon_rc;
        }
    } else if (impl_->cache_enabled()) {
        size_t live_prefix_len = 0;
        if (impl_->options.prefill_cache && !impl_->photon_compressed && !impl_->tokens.empty() &&
            input.size() >= impl_->tokens.size() &&
            std::equal(impl_->tokens.begin(), impl_->tokens.end(), input.begin())) {
            live_prefix_len = impl_->tokens.size();
        }
        cache_hit = impl_->restore_prefix(input, begin, live_prefix_len);
        if (!cache_hit) {
            if (live_prefix_len > 0) {
                begin = live_prefix_len;
                impl_->stats.reused_tokens = live_prefix_len;
                ++impl_->stats.prefix_hits;
            } else {
                impl_->fresh_state();
                ++impl_->stats.prefix_cache_misses;
                ++impl_->stats.prefix_misses;
            }
        }
    } else {
        size_t common = 0;
        const size_t limit = std::min(input.size(), impl_->tokens.size());
        while (common < limit && input[common] == impl_->tokens[common]) ++common;
        const bool extend = impl_->options.prefill_cache && input.size() >= impl_->tokens.size() &&
                            common == impl_->tokens.size();
        if (extend) {
            begin = common;
            impl_->stats.reused_tokens = common;
            if (common > 0) ++impl_->stats.prefix_hits;
        } else {
            impl_->fresh_state();
            ++impl_->stats.prefix_misses;
        }
    }
    for (size_t i = begin; i < input.size(); ++i) {
        if (cancel.load()) { ++impl_->stats.cancelled; return -2; }
        impl_->forward_token(input[i]);
        ++impl_->stats.tokens_processed;
    }
    if (impl_->cache_enabled() && !impl_->tokens.empty() && !impl_->photon_compressed &&
        (!cache_hit || begin < input.size())) {
        const Hash128 key = impl_->prefix_hash(impl_->tokens, impl_->tokens.size());
        impl_->cache_put_snapshot(key, static_cast<int64_t>(impl_->tokens.size()), impl_->capture_snapshot());
    }
    impl_->persist_session_if_configured();
    return 0;
}
int NemoChonkEngine::decode_step(int64_t token, std::atomic_bool& cancel) {
    if (!impl_->is_loaded) return -1;
    ++impl_->stats.decode_calls;
    if (cancel.load()) { ++impl_->stats.cancelled; return -2; }
    impl_->forward_token(token, impl_->options.graph_mode == NemoChonkGraphMode::Unified);
    ++impl_->stats.tokens_processed;
    impl_->persist_session_if_configured();
    return 0;
}
int NemoChonkEngine::decode_greedy(int64_t token, std::atomic_bool& cancel) {
    const int rc = decode_step(token, cancel);
    if (rc != 0) return rc;
    return static_cast<int>(std::max_element(impl_->logits.begin(), impl_->logits.end()) - impl_->logits.begin());
}
std::vector<int64_t> NemoChonkEngine::lookup_ngram_draft(int64_t pending_token,
                                                          int max_draft, int ngram) const {
    return impl_->lookup_ngram_draft_impl(pending_token, max_draft, ngram);
}
std::vector<float> NemoChonkEngine::forward_verify_logits(
    int64_t pending_token, const std::vector<int64_t>& draft_tokens) {
    return impl_->forward_verify_logits_impl(pending_token, draft_tokens);
}
void NemoChonkEngine::commit_verify_accept(int n_accepted, int draft_k) {
    impl_->commit_verify_accept_impl(n_accepted, draft_k);
}
NemoChonkSpecVerifyResult NemoChonkEngine::verify_draft_tokens(
    int64_t pending_token, const std::vector<int64_t>& draft_tokens,
    bool greedy, float temperature, float top_p,
    const std::vector<float>* draft_logits) {
    return impl_->verify_draft_tokens_impl(pending_token, draft_tokens, greedy, temperature, top_p,
                                            draft_logits);
}
const NemoChonkEngine::Stats& NemoChonkEngine::stats() const { return impl_->stats; }
int64_t NemoChonkEngine::seq_len() const { return impl_->sequence; }
bool NemoChonkEngine::loaded() const { return impl_->is_loaded; }
void NemoChonkEngine::set_tenant_salt(uint64_t salt, uint64_t salt_hi) {
    impl_->options.tenant_salt = salt;
    impl_->options.tenant_salt_hi = salt_hi;
}
bool NemoChonkEngine::save_session(const std::string& dir) {
    return impl_->is_loaded && impl_->save_session_impl(dir);
}
bool NemoChonkEngine::restore_session(const std::string& dir) {
    return impl_->is_loaded && impl_->restore_session_impl(dir);
}
const std::vector<float>& NemoChonkEngine::logits_cpu() const { return impl_->logits; }
const std::vector<float>& NemoChonkEngine::last_hidden_normed_device() const { return impl_->hidden; }

}  // namespace hf
