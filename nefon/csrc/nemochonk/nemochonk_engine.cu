#include "nemochonk_engine.hpp"

#include "nemochonk_draft.hpp"
#include "nemochonk_engine_device.cuh"
#include "nemochonk_full_gpu.cuh"
#include "nemochonk_moe.cuh"
#include "mapped_host_store.cuh"
#include "arena_allocator.cuh"
#include "ggml_quants.cuh"
#include "gguf_loader.hpp"
#include "lsa_rope_utils.hpp"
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
#include <map>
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

inline void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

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
    std::unique_ptr<NemoChonkFullGpuRunner> full_gpu;
    bool full_gpu_ready = false;

    struct FullGpuPrefixEntry {
        Hash128 key{};
        std::vector<int64_t> tokens;
        std::vector<uint8_t> blob;
        std::vector<uint8_t> draft_blob;
        std::vector<float> logits;
        std::vector<float> hidden;
    };
    std::list<FullGpuPrefixEntry> full_gpu_prefix_lru;
    size_t full_gpu_prefix_lru_bytes = 0;

    static size_t full_gpu_entry_bytes(const FullGpuPrefixEntry& e) {
        return e.blob.size() + e.draft_blob.size() +
               e.tokens.size() * sizeof(int64_t) +
               e.logits.size() * sizeof(float) +
               e.hidden.size() * sizeof(float);
    }

    void refresh_full_gpu_stats() {
        if (!full_gpu_ready || !full_gpu) return;
        const auto ms = full_gpu->moe_stats();
        stats.cache_hits = ms.hits;
        stats.cache_misses = ms.misses;
        stats.moe_cache_slots = ms.num_slots;
        stats.moe_cache_vram_mib = ms.vram_mib;
        stats.moe_cache_bytes_fetched = ms.bytes_fetched;
        stats.graph_captures = full_gpu->graph_captures();
        stats.graph_replays = full_gpu->graph_replays();
        stats.vram_bytes = full_gpu->vram_bytes();
    }

    struct QsaExtractCapture {
        bool want_k = false;
        bool want_q = false;
        std::vector<int> layer_to_ord;
        std::vector<std::vector<float>> keys;    // [num_mqa][n_tokens * di]
        std::vector<std::vector<float>> queries; // [num_mqa][n_tokens * hi * di]
    };
    QsaExtractCapture* qsa_capture = nullptr;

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

    struct BatchItem {
        int slot = 0;
        int64_t token = 0;
        Snapshot snap;
        std::vector<GdpState> gdp;
        std::vector<MqaState> mqa;
        std::vector<float> streams;
        std::vector<float> hidden;
        std::vector<float> logits;
        int64_t sequence = 0;
        int64_t kv_len = 0;
    };

    struct BatchMoeState {
        std::unique_ptr<StaticGpuArena> arena;
        nemochonk::NemoChonkMoePool pool;
        cudaStream_t stream = nullptr;
        cublasHandle_t cublas = nullptr;
        float* d_shortcut = nullptr;
        float* d_latent = nullptr;
        float* d_routed = nullptr;
        __nv_bfloat16* d_bf16 = nullptr;
        float* d_f32 = nullptr;
        int max_batch = 0;
        size_t vram_bytes = 0;
        std::vector<int> layer_map;
        ~BatchMoeState() {
            pool.release();
            if (d_shortcut) cudaFree(d_shortcut);
            if (d_latent) cudaFree(d_latent);
            if (d_routed) cudaFree(d_routed);
            if (d_bf16) cudaFree(d_bf16);
            if (d_f32) cudaFree(d_f32);
            if (cublas) cublasDestroy(cublas);
            if (stream) cudaStreamDestroy(stream);
        }
    };
    std::unique_ptr<BatchMoeState> batch_moe;
    bool batch_moe_attempted = false;
    size_t base_vram_bytes = 0;
    // The engine's traditional members always describe active_slot.  The
    // remaining snapshots are the independent continuous-batching state pool.
    int active_slot = 0;
    std::vector<Snapshot> batch_slots;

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

    void initialize_batch_slots() {
        options.max_batch_slots = std::clamp(options.max_batch_slots, 1, 4);
        const int count = options.max_batch_slots;
        batch_slots.assign(static_cast<size_t>(count), Snapshot{});
        // Materialize every slot from a clean state.  The device has one
        // physical state arena; switching slots imports/exports the snapshot,
        // so existing single-slot graph and speculative paths remain intact.
        for (int slot = 0; slot < count; ++slot) {
            active_slot = slot;
            fresh_state();
            batch_slots[static_cast<size_t>(slot)] = capture_snapshot();
        }
        active_slot = 0;
        if (!restore_snapshot(batch_slots[0]))
            throw std::runtime_error("failed to initialize NemoChonk slot pool");
    }

    void sync_active_slot() {
        if (active_slot >= 0 && active_slot < static_cast<int>(batch_slots.size()))
            batch_slots[static_cast<size_t>(active_slot)] = capture_snapshot();
    }

    void switch_slot(int slot) {
        if (slot < 0 || slot >= static_cast<int>(batch_slots.size()))
            throw std::invalid_argument("NemoChonk slot out of range");
        if (slot == active_slot) return;
        sync_active_slot();
        active_slot = slot;
        if (!restore_snapshot(batch_slots[static_cast<size_t>(slot)]))
            throw std::runtime_error("failed to restore NemoChonk slot");
    }

    void check_slot(int slot) const {
        if (!is_loaded) throw std::runtime_error("NemoChonk engine is not loaded");
        if (slot < 0 || slot >= static_cast<int>(batch_slots.size()))
            throw std::invalid_argument("NemoChonk slot out of range");
    }

    struct SlotGuard {
        Impl* self;
        int prev_slot;
        explicit SlotGuard(Impl* impl, int slot)
            : self(impl), prev_slot(impl->active_slot) {
            self->switch_slot(slot);
        }
        ~SlotGuard() {
            try {
                self->sync_active_slot();
                self->switch_slot(prev_slot);
            } catch (...) {
                // The operation's original result/exception takes precedence.
            }
        }
    };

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
            if (full_gpu_ready || small_ready) {
                draft->ingest_trunk_kv_only(slice_tokens, draft_pending_prev_hidden,
                                            static_cast<int>(need));
            } else {
                draft->ingest_trunk_states(slice_tokens, draft_pending_prev_hidden,
                                           static_cast<int>(need));
            }
            draft_synced_len = total;
            std::vector<std::vector<float>>().swap(draft_pending_prev_hidden);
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
        std::vector<std::vector<float>>().swap(draft_pending_prev_hidden);
        hidden_history.clear();
    }

    void load_draft_impl(const std::string& path) {
        auto next = std::make_unique<NemoChonkMtpDraft>();
        NemoChonkMtpDraftOptions dopts;
        dopts.device_id = options.device_id;
        if (options.max_seq_len > 0) dopts.max_seq_len = std::min(options.max_seq_len, 262144);
        if (small_ready && small_device && small_device->token_embd_device() != nullptr) {
            NemoChonkMtpSharedEmbedding shared;
            shared.d_ptr = small_device->token_embd_device();
            shared.type = uint32_t(GgmlType::F32);
            shared.vocab_size = cfg.vocab_size;
            shared.hidden_size = cfg.hidden_size;
            next->load_shared_device(path, shared, dopts);
        } else if (full_gpu_ready && full_gpu && full_gpu->token_embd_device() != nullptr) {
            NemoChonkMtpSharedEmbedding shared;
            shared.d_ptr = full_gpu->token_embd_device();
            shared.type = full_gpu->token_embd_type();
            shared.vocab_size = cfg.vocab_size;
            shared.hidden_size = cfg.hidden_size;
            next->load_shared_device(path, shared, dopts);
        } else {
            next->load_shared(path, loader, dopts);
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
        if (full_gpu && !options.force_cpu) {
            full_gpu->reset();
            full_gpu_ready = true;
        } else {
            full_gpu_ready = false;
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

    // Continuous batching uses a real M=B GEMM, rather than calling the
    // single-row GEMV once per slot.  The quantized row is dequantized once
    // and then shared by every active row.  `active` is useful for the sparse
    // indexer path, where only some slots need an additional projection.
    void linear_batch(const std::string& name,
                      const std::vector<std::vector<float>>& xs,
                      std::vector<std::vector<float>>& ys,
                      const std::vector<int>* active = nullptr) const {
        const auto& t = info(name);
        const int k = cols(t);
        const int n = rows(t);
        std::vector<int> all(xs.size());
        std::iota(all.begin(), all.end(), 0);
        const std::vector<int>& rows_to_compute = active ? *active : all;
        for (int b : rows_to_compute) {
            if (b < 0 || b >= static_cast<int>(xs.size()) ||
                b >= static_cast<int>(ys.size()) ||
                static_cast<int>(xs[b].size()) != k)
                throw std::runtime_error("batched linear input/output size mismatch: " + name);
            ys[b].assign(static_cast<size_t>(n), 0.0f);
        }
        const uint8_t* base = static_cast<const uint8_t*>(raw(name));
        const size_t rb = ggml_q::row_bytes(t.type, k);
        if (rb == 0) throw std::runtime_error("unsupported batched linear tensor type: " + name);
        std::vector<float> w(static_cast<size_t>(k));
        for (int r = 0; r < n; ++r) {
            const uint8_t* row = base + static_cast<size_t>(r) * rb;
            if (t.type == uint32_t(GgmlType::F32) && (k & 31) != 0) {
                const float* fw = reinterpret_cast<const float*>(row);
                std::copy(fw, fw + k, w.begin());
            } else {
                ggml_q::dequant_row_cpu(t.type, row, w.data(), k);
            }
            for (int b : rows_to_compute) {
                double sum = 0.0;
                const std::vector<float>& x = xs[b];
                for (int j = 0; j < k; ++j) sum += double(w[j]) * double(x[j]);
                ys[b][r] = static_cast<float>(sum);
            }
        }
    }

    // Group rows by expert before entering this function.  Each weight row is
    // read once for the whole group, which is the CPU counterpart of the M=B
    // expert grouping performed by NemoChonkMoePool on the GPU path.
    void expert_linear_batch(const std::string& name, int expert,
                             const std::vector<std::vector<float>>& xs,
                             std::vector<std::vector<float>>& ys,
                             const std::vector<int>& active) const {
        const auto& t = info(name);
        if (t.dims.size() != 3) throw std::runtime_error("expert tensor must be 3D: " + name);
        const int k = static_cast<int>(t.dims[0]);
        const int n = static_cast<int>(t.dims[1]);
        const int ecount = static_cast<int>(t.dims[2]);
        if (expert < 0 || expert >= ecount) throw std::runtime_error("expert id outside tensor: " + name);
        const uint8_t* base = static_cast<const uint8_t*>(raw(name));
        const size_t rb = ggml_q::row_bytes(t.type, k);
        if (rb == 0) throw std::runtime_error("unsupported expert tensor type: " + name);
        base += static_cast<size_t>(expert) * static_cast<size_t>(n) * rb;
        for (int b : active) {
            if (b < 0 || b >= static_cast<int>(xs.size()) ||
                static_cast<int>(xs[b].size()) != k)
                throw std::runtime_error("expert batched input size mismatch: " + name);
            ys[b].assign(static_cast<size_t>(n), 0.0f);
        }
        std::vector<float> w(static_cast<size_t>(k));
        for (int r = 0; r < n; ++r) {
            ggml_q::dequant_row_cpu(t.type, base + static_cast<size_t>(r) * rb, w.data(), k);
            for (int b : active) {
                double sum = 0.0;
                for (int j = 0; j < k; ++j) sum += double(w[j]) * double(xs[b][j]);
                ys[b][r] = static_cast<float>(sum);
            }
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

    struct GdpProjection {
        std::vector<float> q, k, val, gate, alpha, beta;
    };

    std::vector<float> gdp_forward(int layer, const std::vector<float>& x,
                                   const GdpProjection* pre = nullptr,
                                   bool defer_output = false) {
        const std::string p = "blk." + std::to_string(layer) + ".";
        const int groups = cfg.ssm_groups;
        const int d = cfg.ssm_key_size;
        const int v = cfg.gdp3_value_per_head();
        const int r = cfg.ssm_householder_count;
        const int channels = cfg.gdp3_conv_channels();
        std::vector<float> q, k, val, gate, alpha, beta;
        if (pre) {
            q = pre->q; k = pre->k; val = pre->val;
            gate = pre->gate; alpha = pre->alpha; beta = pre->beta;
        } else {
            linear(p + "attn_q.weight", x, q);
            linear(p + "attn_k.weight", x, k);
            linear(p + "attn_v.weight", x, val);
            linear(p + "attn_gate.weight", x, gate);
            linear(p + "ssm_alpha.weight", x, alpha);
            linear(p + "ssm_beta.weight", x, beta);
        }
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
        if (defer_output) return out;
        std::vector<float> result;
        linear(p + "attn_output.weight", out, result);
        return result;
    }

    struct MqaProjection {
        std::vector<float> q, k, v, ik, ikn, qnorm, qi, iw;
        bool sparse = false;
    };

    std::vector<float> mqa_forward(int layer, const std::vector<float>& x,
                                   const MqaProjection* pre = nullptr,
                                   bool defer_output = false) {
        const std::string p = "blk." + std::to_string(layer) + ".";
        const int nq = cfg.attention_query_heads;
        const int nkv = cfg.layers[layer].n_head_kv;
        const int dk = cfg.attention_key_length;
        const int dv = cfg.attention_value_length;
        const int di = cfg.indexer_key_length;
        const int hi = cfg.indexer_heads;
        std::vector<float> q, k, v;
        if (pre) {
            q = pre->q; k = pre->k; v = pre->v;
        } else {
            linear(p + "attn_q.weight", x, q);
            linear(p + "attn_k.weight", x, k);
            linear(p + "attn_v.weight", x, v);
        }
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
        if (pre) {
            ik = pre->ik; ikn = pre->ikn;
        } else {
            linear(p + "indexer.attn_k.weight", x, ik);
            layer_norm(ik, p + "indexer.k_norm.weight", p + "indexer.k_norm.bias",
                       cfg.indexer_norm_eps, ikn);
        }
        state.indexer_k.resize((pos + 1) * idx_width, 0.0f);
        std::copy(ikn.begin(), ikn.end(), state.indexer_k.begin() + pos * idx_width);
        if (qsa_capture && layer < static_cast<int>(qsa_capture->layer_to_ord.size())) {
            const int ord = qsa_capture->layer_to_ord[static_cast<size_t>(layer)];
            if (ord >= 0) {
                if (qsa_capture->want_k) {
                    auto& dst = qsa_capture->keys[static_cast<size_t>(ord)];
                    dst.insert(dst.end(), ikn.begin(), ikn.end());
                }
                if (qsa_capture->want_q) {
                    std::vector<float> qnorm_cap, qi_cap;
                    if (pre && pre->sparse) {
                        qi_cap = pre->qi;
                    } else {
                        layer_norm(x, p + "indexer.q_norm.weight", p + "indexer.q_norm.bias",
                                   cfg.indexer_norm_eps, qnorm_cap);
                        linear(p + "indexer.attn_q_b.weight", qnorm_cap, qi_cap);
                    }
                    auto& qdst = qsa_capture->queries[static_cast<size_t>(ord)];
                    qdst.insert(qdst.end(), qi_cap.begin(), qi_cap.end());
                }
            }
        }
        const int n_kv = static_cast<int>(pos) + 1;
        std::vector<std::vector<int>> selected;
        if (n_kv > cfg.indexer_top_k) {
            std::vector<float> qnorm, qi, iw;
            if (pre && pre->sparse) {
                qnorm = pre->qnorm; qi = pre->qi; iw = pre->iw;
            } else {
                layer_norm(x, p + "indexer.q_norm.weight", p + "indexer.q_norm.bias",
                           cfg.indexer_norm_eps, qnorm);
                linear(p + "indexer.attn_q_b.weight", qnorm, qi);
                linear(p + "indexer.proj.weight", x, iw);
            }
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
        if (defer_output) return attended;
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

    // Execute one layer for all slots in lockstep.  Slot-local GDP/MQA state
    // updates remain independent, while every projection is an M=B GEMM and
    // the output projection is likewise shared by the whole batch.
    void forward_layer_batch(std::vector<BatchItem>& items, int layer) {
        const int B = static_cast<int>(items.size());
        const auto& spec = cfg.layers[layer];
        const std::string p = "blk." + std::to_string(layer) + ".";
        std::vector<std::vector<float>> cur(B), shortcut(B);
        for (int b = 0; b < B; ++b) {
            cur[b] = read(p, "attn", "attn_norm.weight", items[b].streams);
            if (spec.has_moe) shortcut[b] = read(p, "moe", "ffn_pre_exp_norm.weight", items[b].streams);
        }

        std::vector<std::vector<float>> mixed(B), attn_out(B);
        if (spec.has_mqa) {
            std::vector<MqaProjection> pre(B);
            std::vector<std::vector<float>> xs(B), q(B), k(B), v(B), ik(B), ikn(B);
            for (int b = 0; b < B; ++b) xs[b] = cur[b];
            linear_batch(p + "attn_q.weight", xs, q);
            linear_batch(p + "attn_k.weight", xs, k);
            linear_batch(p + "attn_v.weight", xs, v);
            linear_batch(p + "indexer.attn_k.weight", xs, ik);
            std::vector<int> sparse;
            for (int b = 0; b < B; ++b) {
                pre[b].q = std::move(q[b]); pre[b].k = std::move(k[b]); pre[b].v = std::move(v[b]);
                pre[b].ik = std::move(ik[b]);
                layer_norm(pre[b].ik, p + "indexer.k_norm.weight", p + "indexer.k_norm.bias",
                           cfg.indexer_norm_eps, pre[b].ikn);
                const auto& layer_cfg = cfg.layers[layer];
                const size_t width = static_cast<size_t>(layer_cfg.n_head_kv) *
                                     static_cast<size_t>(cfg.attention_key_length);
                const auto& state = items[b].mqa[layer];
                if (width != 0 && state.k.size() % width != 0)
                    throw std::runtime_error("invalid MQA K cache while preparing batch");
                const int64_t pos = width == 0 ? items[b].sequence : static_cast<int64_t>(state.k.size() / width);
                pre[b].sparse = pos + 1 > cfg.indexer_top_k;
                if (pre[b].sparse) {
                    layer_norm(cur[b], p + "indexer.q_norm.weight", p + "indexer.q_norm.bias",
                               cfg.indexer_norm_eps, pre[b].qnorm);
                    sparse.push_back(b);
                }
            }
            if (!sparse.empty()) {
                std::vector<std::vector<float>> qnorm_xs(B), qi(B), iw(B);
                for (int b : sparse) qnorm_xs[b] = pre[b].qnorm;
                linear_batch(p + "indexer.attn_q_b.weight", qnorm_xs, qi, &sparse);
                linear_batch(p + "indexer.proj.weight", xs, iw, &sparse);
                for (int b : sparse) {
                    pre[b].qi = std::move(qi[b]);
                    pre[b].iw = std::move(iw[b]);
                }
            }
            for (int b = 0; b < B; ++b) {
                mqa = std::move(items[b].mqa);
                mixed[b] = mqa_forward(layer, cur[b], &pre[b], true);
                items[b].mqa = std::move(mqa);
            }
        } else {
            std::vector<GdpProjection> pre(B);
            std::vector<std::vector<float>> xs(B), q(B), k(B), val(B), gate(B), alpha(B), beta(B);
            for (int b = 0; b < B; ++b) xs[b] = cur[b];
            linear_batch(p + "attn_q.weight", xs, q);
            linear_batch(p + "attn_k.weight", xs, k);
            linear_batch(p + "attn_v.weight", xs, val);
            linear_batch(p + "attn_gate.weight", xs, gate);
            linear_batch(p + "ssm_alpha.weight", xs, alpha);
            linear_batch(p + "ssm_beta.weight", xs, beta);
            for (int b = 0; b < B; ++b) {
                pre[b].q = std::move(q[b]); pre[b].k = std::move(k[b]); pre[b].val = std::move(val[b]);
                pre[b].gate = std::move(gate[b]); pre[b].alpha = std::move(alpha[b]); pre[b].beta = std::move(beta[b]);
                gdp = std::move(items[b].gdp);
                mixed[b] = gdp_forward(layer, cur[b], &pre[b], true);
                items[b].gdp = std::move(gdp);
            }
        }
        linear_batch(p + "attn_output.weight", mixed, attn_out);
        for (int b = 0; b < B; ++b) write(p, "attn", attn_out[b], items[b].streams);

        if (!spec.has_dense_ffn && !spec.has_moe) return;
        std::vector<std::vector<float>> ffn_input(B), ffn_out(B);
        for (int b = 0; b < B; ++b) ffn_input[b] = read(p, "ffn", "ffn_norm.weight", items[b].streams);
        if (spec.has_moe) {
            ffn_out = moe_forward_batch(layer, ffn_input, shortcut);
        } else {
            std::vector<std::vector<float>> up(B), act(B), down(B);
            linear_batch(p + "ffn_up.weight", ffn_input, up);
            for (int b = 0; b < B; ++b) {
                act[b].resize(up[b].size());
                for (size_t i = 0; i < up[b].size(); ++i)
                    act[b][i] = relu_clamp_sqr(up[b][i], cfg.relu_clamp);
            }
            linear_batch(p + "ffn_down.weight", act, down);
            ffn_out = std::move(down);
        }
        for (int b = 0; b < B; ++b) write(p, "ffn", ffn_out[b], items[b].streams);
    }

    std::vector<float> tensor_f32(const std::string& name) const {
        const auto& t = info(name);
        size_t count = 1;
        for (size_t d : t.dims) count *= d;
        std::vector<float> out(count);
        const uint8_t* base = static_cast<const uint8_t*>(raw(name));
        if (t.type == uint32_t(GgmlType::F32)) {
            std::copy(reinterpret_cast<const float*>(base),
                      reinterpret_cast<const float*>(base) + count, out.begin());
            return out;
        }
        const int k = t.dims.empty() ? static_cast<int>(count) : static_cast<int>(t.dims[0]);
        const int n = t.dims.size() <= 1 ? 1 : static_cast<int>(count / static_cast<size_t>(k));
        const size_t rb = ggml_q::row_bytes(t.type, k);
        if (rb == 0) throw std::runtime_error("unsupported tensor type: " + name);
        for (int r = 0; r < n; ++r)
            ggml_q::dequant_row_cpu(t.type, base + static_cast<size_t>(r) * rb,
                                    out.data() + static_cast<size_t>(r) * k, k);
        return out;
    }

    bool ensure_batch_moe(int batch_size) {
        if (options.force_cpu) return false;
        if (!cfg.expert_weights_norm || std::fabs(cfg.relu_clamp - 16.0f) > 1e-6f) return false;
        if (batch_moe) return batch_size <= batch_moe->max_batch;
        if (batch_moe_attempted) return false;
        batch_moe_attempted = true;
        std::vector<int> moe_layers;
        for (int l = 0; l < cfg.num_layers; ++l)
            if (cfg.layers[l].has_moe) moe_layers.push_back(l);
        if (moe_layers.empty()) return false;
        try {
            auto state = std::make_unique<BatchMoeState>();
            state->layer_map.assign(static_cast<size_t>(cfg.num_layers), -1);
            NemoChonkConfig moe_cfg = cfg;
            // The pool's H/D are the routed latent width.  Its shortcut input
            // remains the trunk hidden width, exactly like ffn_latent_down.
            moe_cfg.hidden_size = cfg.moe_latent_size;
            moe_cfg.moe_latent_size = cfg.moe_latent_size;
            std::vector<nemochonk::NemoChonkMoeLayer> specs(moe_layers.size());
            std::vector<std::vector<const void*>> up_ptrs(moe_layers.size());
            std::vector<std::vector<const void*>> down_ptrs(moe_layers.size());
            std::vector<size_t> up_bytes(moe_layers.size(), 0), down_bytes(moe_layers.size(), 0);
            for (size_t li = 0; li < moe_layers.size(); ++li) {
                const int l = moe_layers[li];
                state->layer_map[l] = static_cast<int>(li);
                const std::string p = "blk." + std::to_string(l) + ".";
                const auto& up_info = info(p + "ffn_up_exps.weight");
                const auto& down_info = info(p + "ffn_down_exps.weight");
                const int D = cfg.moe_latent_size;
                const int FF = cfg.layers[l].ff_exp;
                const int H = cfg.hidden_size;
                const int E = cfg.num_experts;
                if (up_info.dims.size() != 3 || down_info.dims.size() != 3 ||
                    static_cast<int>(up_info.dims[2]) != E ||
                    static_cast<int>(down_info.dims[2]) != E)
                    throw std::runtime_error("invalid NemoChonk expert tensor geometry");
                const size_t up_rb = ggml_q::row_bytes(up_info.type, D);
                const size_t down_rb = ggml_q::row_bytes(down_info.type, FF);
                if (up_rb == 0 || down_rb == 0) throw std::runtime_error("unsupported expert quantization");
                const uint8_t* up_base = static_cast<const uint8_t*>(raw(p + "ffn_up_exps.weight"));
                const uint8_t* down_base = static_cast<const uint8_t*>(raw(p + "ffn_down_exps.weight"));
                up_ptrs[li].reserve(E);
                down_ptrs[li].reserve(E);
                for (int e = 0; e < E; ++e) {
                    up_ptrs[li].push_back(up_base + static_cast<size_t>(e) * FF * up_rb);
                    down_ptrs[li].push_back(down_base + static_cast<size_t>(e) * D * down_rb);
                }
                auto& spec = specs[li];
                spec.ff = FF;
                spec.shortcut_size = H;
                spec.up_type = up_info.type;
                spec.down_type = down_info.type;
                spec.up = up_ptrs[li].data();
                spec.down = down_ptrs[li].data();
                spec.router_bias_on_logits = cfg.router_bias_on_logits;
                up_bytes[li] = up_rb * static_cast<size_t>(FF);
                down_bytes[li] = down_rb * static_cast<size_t>(D);
            }
            // Rebuild router storage with stable lifetime (the specs are copied
            // by pool::init, but their pointer fields must remain valid for it).
            std::vector<std::vector<float>> router_storage(moe_layers.size());
            std::vector<std::vector<float>> exp_storage(moe_layers.size());
            for (size_t li = 0; li < moe_layers.size(); ++li) {
                const int l = moe_layers[li];
                const std::string p = "blk." + std::to_string(l) + ".";
                router_storage[li] = tensor_f32(p + "ffn_gate_inp.weight");
                exp_storage[li] = tensor_f32(p + "exp_probs_b.bias");
                specs[li].router_weight = router_storage[li].data();
                // NemoChonk's exp_probs_b is a routing score bias, not an
                // additional logit bias.  The pool applies it through its
                // exp_probs_b argument; leave router_bias null to avoid adding
                // the same tensor twice.
                specs[li].router_bias = nullptr;
                specs[li].exp_probs_b = exp_storage[li].data();
            }
            std::vector<size_t> gate_bytes(moe_layers.size(), 0);
            const auto layout = MappedExpertLayout::make_heterogeneous(
                cfg.num_experts, gate_bytes, up_bytes, down_bytes);
            const size_t resident = moe_layers.size() * static_cast<size_t>(cfg.num_experts) *
                                    (layout.up_stride + layout.down_stride);
            const int B = std::max({1, options.max_batch_slots, batch_size});
            const int P = B * cfg.top_k;
            int max_ff = 0;
            for (int l : moe_layers) max_ff = std::max(max_ff, cfg.layers[l].ff_exp);
            const size_t bf16_elements = static_cast<size_t>(P) * cfg.moe_latent_size +
                                         static_cast<size_t>(P) * max_ff +
                                         static_cast<size_t>(cfg.moe_latent_size) * max_ff + 1024;
            const size_t f32_elements = static_cast<size_t>(P) * max_ff +
                                        static_cast<size_t>(P) * cfg.moe_latent_size + 1024;
            // Large checkpoints retain the proven CPU grouped path rather than
            // exhausting the engine's VRAM budget.  Tiny/synthetic checkpoints
            // use the real resident M=B pool here.
            if (base_vram_bytes + resident + bf16_elements * sizeof(__nv_bfloat16) +
                    f32_elements * sizeof(float) + (8ULL << 20) > (40ULL << 20))
                return false;
            const size_t arena_target = std::max<size_t>(1ULL << 20,
                (resident + (1ULL << 20) - 1) & ~((1ULL << 20) - 1));
            state->arena = std::make_unique<StaticGpuArena>();
            state->arena->init(0, arena_target);
            if (state->arena->capacity() < resident) return false;
            state->pool.init(moe_cfg, specs, state->arena->base(), state->arena->capacity(),
                             nemochonk::NemoChonkMoePoolMode::Resident, moe_layers.size() * cfg.num_experts, 4);
            check_cuda(cudaStreamCreateWithFlags(&state->stream, cudaStreamNonBlocking),
                       "NemoChonk batch MoE stream");
            if (cublasCreate(&state->cublas) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("NemoChonk batch MoE cublas init");
            if (cublasSetStream(state->cublas, state->stream) != CUBLAS_STATUS_SUCCESS)
                throw std::runtime_error("NemoChonk batch MoE cublas stream");
            size_t extra_bytes = 0;
            auto alloc = [&](void** ptr, size_t bytes, const char* what) {
                if (cudaMalloc(ptr, bytes) != cudaSuccess)
                    throw std::runtime_error(std::string("NemoChonk batch MoE allocation: ") + what);
                extra_bytes += bytes;
            };
            alloc(reinterpret_cast<void**>(&state->d_shortcut),
                  static_cast<size_t>(B) * cfg.hidden_size * sizeof(float), "shortcut");
            alloc(reinterpret_cast<void**>(&state->d_latent),
                  static_cast<size_t>(B) * cfg.moe_latent_size * sizeof(float), "latent");
            alloc(reinterpret_cast<void**>(&state->d_routed),
                  static_cast<size_t>(B) * cfg.moe_latent_size * sizeof(float), "routed");
            alloc(reinterpret_cast<void**>(&state->d_bf16), bf16_elements * sizeof(__nv_bfloat16), "bf16 scratch");
            alloc(reinterpret_cast<void**>(&state->d_f32), f32_elements * sizeof(float), "f32 scratch");
            state->max_batch = B;
            state->vram_bytes = state->arena->capacity() + extra_bytes;
            stats.vram_bytes = base_vram_bytes + state->vram_bytes;
            batch_moe = std::move(state);
            return true;
        } catch (const std::exception& e) {
            std::cerr << "NemoChonk batch MoE fallback: " << e.what() << "\n";
            batch_moe.reset();
            return false;
        } catch (...) {
            batch_moe.reset();
            return false;
        }
    }

    bool moe_pool_forward(int layer,
                          const std::vector<std::vector<float>>& shortcut,
                          const std::vector<std::vector<float>>& latent,
                          std::vector<std::vector<float>>& routed) {
        const int B = static_cast<int>(shortcut.size());
        if (B <= 0 || !ensure_batch_moe(B)) return false;
        auto& s = *batch_moe;
        if (B > s.max_batch) return false;
        const int pool_layer = s.layer_map[layer];
        if (pool_layer < 0) return false;
        std::vector<float> h_shortcut, h_latent;
        h_shortcut.reserve(static_cast<size_t>(B) * cfg.hidden_size);
        h_latent.reserve(static_cast<size_t>(B) * cfg.moe_latent_size);
        for (int b = 0; b < B; ++b) {
            h_shortcut.insert(h_shortcut.end(), shortcut[b].begin(), shortcut[b].end());
            h_latent.insert(h_latent.end(), latent[b].begin(), latent[b].end());
        }
        check_cuda(cudaMemcpyAsync(s.d_shortcut, h_shortcut.data(),
                                   h_shortcut.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, s.stream),
                   "NemoChonk batch MoE shortcut H2D");
        check_cuda(cudaMemcpyAsync(s.d_latent, h_latent.data(),
                                   h_latent.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, s.stream),
                   "NemoChonk batch MoE latent H2D");
        s.pool.begin_layer_async(pool_layer, s.d_shortcut, B, s.stream);
        s.pool.finish_layer(pool_layer, s.d_latent, s.d_routed, B,
                            s.d_bf16, s.d_f32, s.cublas, s.stream, false);
        std::vector<float> h_routed(static_cast<size_t>(B) * cfg.moe_latent_size);
        check_cuda(cudaMemcpyAsync(h_routed.data(), s.d_routed,
                                   h_routed.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, s.stream),
                   "NemoChonk batch MoE routed D2H");
        check_cuda(cudaStreamSynchronize(s.stream), "NemoChonk batch MoE sync");
        routed.assign(B, std::vector<float>(cfg.moe_latent_size));
        for (int b = 0; b < B; ++b) {
            const float* src = h_routed.data() + static_cast<size_t>(b) * cfg.moe_latent_size;
            std::copy(src, src + cfg.moe_latent_size, routed[b].begin());
        }
        return true;
    }

    std::vector<std::vector<float>> moe_finish_shared_batch(
        int layer, std::vector<std::vector<float>> routed,
        const std::vector<std::vector<float>>& shared_input) {
        const int B = static_cast<int>(routed.size());
        const std::string p = "blk." + std::to_string(layer) + ".";
        std::vector<std::vector<float>> routed_norm(B), projected(B);
        for (int b = 0; b < B; ++b)
            rms(routed[b], p + "ffn_routed_norm.weight", cfg.rms_norm_eps, routed_norm[b]);
        linear_batch(p + "ffn_latent_up.weight", routed_norm, projected);
        std::vector<std::vector<float>> shared_up(B), shared_act(B), shared(B);
        linear_batch(p + "ffn_up_shexp.weight", shared_input, shared_up);
        for (int b = 0; b < B; ++b) {
            shared_act[b].resize(shared_up[b].size());
            for (size_t i = 0; i < shared_up[b].size(); ++i)
                shared_act[b][i] = relu_clamp_sqr(shared_up[b][i], cfg.relu_clamp);
        }
        linear_batch(p + "ffn_down_shexp.weight", shared_act, shared);
        for (int b = 0; b < B; ++b)
            for (size_t i = 0; i < shared[b].size(); ++i) shared[b][i] += projected[b][i];
        return shared;
    }

    std::vector<std::vector<float>> moe_forward_batch(
        int layer, const std::vector<std::vector<float>>& shared_input,
        const std::vector<std::vector<float>>& routed_input) {
        const int B = static_cast<int>(shared_input.size());
        const std::string p = "blk." + std::to_string(layer) + ".";
        std::vector<std::vector<float>> latent(B);
        linear_batch(p + "ffn_latent_down.weight", routed_input, latent);
        std::vector<std::vector<float>> routed;
        if (moe_pool_forward(layer, routed_input, latent, routed))
            return moe_finish_shared_batch(layer, std::move(routed), shared_input);
        std::vector<std::vector<float>> router(B);
        linear_batch(p + "ffn_gate_inp.weight", routed_input, router);
        const float* bias_tensor = floats(p + "exp_probs_b.bias");
        const bool use_logits = cfg.router_bias_on_logits;
        const int take = std::min(cfg.top_k, cfg.num_experts);
        std::vector<std::vector<int>> order(B);
        std::vector<std::vector<float>> weights(B);
        for (int b = 0; b < B; ++b) {
            std::vector<float> probs(router[b].size()), bias(router[b].size());
            for (size_t i = 0; i < router[b].size(); ++i) {
                probs[i] = sigmoid(router[b][i]);
                bias[i] = bias_tensor[i];
            }
            order[b].resize(router[b].size());
            std::iota(order[b].begin(), order[b].end(), 0);
            std::sort(order[b].begin(), order[b].end(), [&](int a, int c) {
                const float sa = (use_logits ? router[b][a] : probs[a]) + bias[a];
                const float sc = (use_logits ? router[b][c] : probs[c]) + bias[c];
                return sa != sc ? sa > sc : a < c;
            });
            order[b].resize(take);
            weights[b].assign(take, 0.0f);
            float sum = 0.0f;
            for (int j = 0; j < take; ++j) {
                weights[b][j] = probs[order[b][j]];
                sum += weights[b][j];
            }
            if (cfg.expert_weights_norm) sum = std::max(sum, 6.103515625e-5f);
            else sum = 1.0f;
            for (float& w : weights[b]) w = w / sum * cfg.expert_weights_scale;
        }

        // Group (slot, top-k slot) pairs by expert.  A weight row is dequantized
        // once for the entire group, and each slot still accumulates in its
        // original router order below, preserving single-slot numerics.
        std::map<int, std::vector<std::pair<int, int>>> groups;
        for (int b = 0; b < B; ++b)
            for (int j = 0; j < take; ++j) groups[order[b][j]].push_back({b, j});
        std::vector<std::vector<std::vector<float>>> expert_down(B,
            std::vector<std::vector<float>>(take));
        for (const auto& entry : groups) {
            const int expert = entry.first;
            const auto& pairs = entry.second;
            const int P = static_cast<int>(pairs.size());
            std::vector<std::vector<float>> latent_rows(P), up(P), act(P), down(P);
            std::vector<int> all(P);
            std::iota(all.begin(), all.end(), 0);
            for (int i = 0; i < P; ++i) latent_rows[i] = latent[pairs[i].first];
            expert_linear_batch(p + "ffn_up_exps.weight", expert, latent_rows, up, all);
            for (int i = 0; i < P; ++i) {
                act[i].resize(up[i].size());
                for (size_t j = 0; j < up[i].size(); ++j)
                    act[i][j] = relu_clamp_sqr(up[i][j], cfg.relu_clamp);
            }
            expert_linear_batch(p + "ffn_down_exps.weight", expert, act, down, all);
            for (int i = 0; i < P; ++i)
                expert_down[pairs[i].first][pairs[i].second] = std::move(down[i]);
        }

        routed.assign(B, std::vector<float>());
        for (int b = 0; b < B; ++b) {
            routed[b].assign(latent[b].size(), 0.0f);
            for (int j = 0; j < take; ++j)
                for (size_t i = 0; i < routed[b].size(); ++i)
                    routed[b][i] += weights[b][j] * expert_down[b][j][i];
        }
        return moe_finish_shared_batch(layer, std::move(routed), shared_input);
    }

    bool forward_batch_items(std::vector<BatchItem>& items, std::atomic_bool& cancel) {
        const int B = static_cast<int>(items.size());
        if (B == 0) return true;
        std::vector<std::vector<float>> head_reads(B), all_logits(B);
        for (int b = 0; b < B; ++b) {
            BatchItem& item = items[b];
            if (item.token < 0 || item.token >= cfg.vocab_size)
                throw std::runtime_error("token outside vocabulary");
            if (static_cast<int>(item.gdp.size()) != cfg.num_layers ||
                static_cast<int>(item.mqa.size()) != cfg.num_layers)
                throw std::runtime_error("invalid batch slot state");
            item.streams = initial_streams(item.token);
        }
        for (int l = 0; l < cfg.num_layers; ++l) {
            if (cancel.load()) return false;
            forward_layer_batch(items, l);
        }
        if (cancel.load()) return false;
        for (int b = 0; b < B; ++b)
            head_reads[b] = read("", "head", "output_norm.weight", items[b].streams);
        linear_batch("output.weight", head_reads, all_logits);
        for (int b = 0; b < B; ++b) {
            items[b].hidden = std::move(head_reads[b]);
            items[b].logits = std::move(all_logits[b]);
            items[b].snap.tokens.push_back(items[b].token);
            ++items[b].sequence;
            items[b].kv_len = items[b].sequence;
        }
        return true;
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
        if (full_gpu_ready && full_gpu) {
            full_gpu->decode_one(token, logits, hidden);
            sequence = full_gpu->seq_len();
            tokens.push_back(token);
            state_kv_len = sequence;
            stats.mqa_kv_len = static_cast<size_t>(std::max<int64_t>(sequence, 0));
            refresh_full_gpu_stats();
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
        } else if (rb.using_gpu && full_gpu_ready && full_gpu) {
            full_gpu->commit_verify(-1, static_cast<int>(rb.sequence));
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
        rb.using_gpu = (small_ready && small_device != nullptr) ||
                       (full_gpu_ready && full_gpu != nullptr);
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
            if (rb.using_gpu && small_ready && small_device) {
                small_device->begin_verify();
                for (size_t i = 0; i < rb.inputs.size(); ++i) {
                    small_device->verify_step(static_cast<int>(i), rb.inputs[i],
                                              rb.step_logits[i], rb.step_hiddens[i]);
                    all_logits.insert(all_logits.end(),
                                      rb.step_logits[i].begin(), rb.step_logits[i].end());
                }
            } else if (rb.using_gpu && full_gpu_ready && full_gpu) {
                full_gpu->begin_verify();
                full_gpu->forward_verify(rb.inputs, all_logits, rb.step_hiddens);
                const size_t V = static_cast<size_t>(cfg.vocab_size);
                for (size_t i = 0; i < rb.inputs.size(); ++i) {
                    rb.step_logits[i].assign(all_logits.begin() + static_cast<ptrdiff_t>(i * V),
                                             all_logits.begin() + static_cast<ptrdiff_t>((i + 1) * V));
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
        } else if (rb.using_gpu && full_gpu_ready && full_gpu) {
            full_gpu->commit_verify(n_accepted, static_cast<int>(new_seq));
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

    std::vector<float> spec_probabilities(
        const float* logits, int n, float temperature, float top_p,
        int top_k = 0, float min_p = 0.0f, float presence_penalty = 0.0f,
        const std::unordered_set<int64_t>* seen_tokens = nullptr) const {
        const double inv_temp = 1.0 / static_cast<double>(temperature);
        const bool apply_pp = (presence_penalty != 0.0f && seen_tokens && !seen_tokens->empty());
        auto eff_scaled = [&](int i) -> double {
            const float raw = logits[i];
            if (!std::isfinite(raw)) return -std::numeric_limits<double>::infinity();
            double v = static_cast<double>(raw);
            if (apply_pp && seen_tokens->count(static_cast<int64_t>(i))) {
                v -= static_cast<double>(presence_penalty);
            }
            return v * inv_temp;
        };

        double mx = -std::numeric_limits<double>::infinity();
        int best_idx = 0;
        for (int i = 0; i < n; ++i) {
            const double v = eff_scaled(i);
            if (v > mx) {
                mx = v;
                best_idx = i;
            }
        }
        std::vector<float> out(static_cast<size_t>(n), 0.0f);
        if (!std::isfinite(mx)) {
            if (n > 0) out[0] = 1.0f;
            return out;
        }

        const double min_p_thresh = (min_p > 0.0f) ? static_cast<double>(min_p) : 0.0;
        const bool need_topk = (top_k > 0 && top_k < n);
        const bool need_topp = (top_p < 1.0f);

        if (!need_topk && !need_topp) {
            double sum = 0.0;
            std::vector<std::pair<int, double>> kept;
            kept.reserve(min_p_thresh > 0.0 ? 256u : static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) {
                const double v = eff_scaled(i);
                if (!std::isfinite(v)) continue;
                const double w = std::exp(v - mx);
                if (i != best_idx && min_p_thresh > 0.0 && w < min_p_thresh) continue;
                kept.emplace_back(i, w);
                sum += w;
            }
            if (!(sum > 0.0)) {
                out[static_cast<size_t>(best_idx)] = 1.0f;
                return out;
            }
            for (const auto& kv : kept) {
                out[static_cast<size_t>(kv.first)] = static_cast<float>(kv.second / sum);
            }
            return out;
        }

        std::vector<std::pair<int, double>> cands;
        cands.reserve(min_p_thresh > 0.0 ? 256u : static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            const double v = eff_scaled(i);
            if (!std::isfinite(v)) continue;
            const double w = std::exp(v - mx);
            if (i != best_idx && min_p_thresh > 0.0 && w < min_p_thresh) continue;
            cands.emplace_back(i, w);
        }
        if (cands.empty()) {
            out[static_cast<size_t>(best_idx)] = 1.0f;
            return out;
        }
        auto cmp = [](const std::pair<int, double>& a, const std::pair<int, double>& b) {
            return a.second != b.second ? a.second > b.second : a.first < b.first;
        };
        if (need_topk && static_cast<int>(cands.size()) > top_k) {
            std::partial_sort(cands.begin(), cands.begin() + top_k, cands.end(), cmp);
            cands.resize(static_cast<size_t>(top_k));
        } else if (need_topp) {
            std::sort(cands.begin(), cands.end(), cmp);
        }
        double sum = 0.0;
        for (const auto& kv : cands) sum += kv.second;
        if (!(sum > 0.0)) {
            out[static_cast<size_t>(best_idx)] = 1.0f;
            return out;
        }
        if (need_topp) {
            double cum = 0.0;
            size_t cut = 0;
            for (; cut < cands.size(); ++cut) {
                cum += cands[cut].second / sum;
                if (cum >= static_cast<double>(top_p)) {
                    ++cut;
                    break;
                }
            }
            if (cut == 0) cut = 1;
            cands.resize(cut);
            sum = 0.0;
            for (const auto& kv : cands) sum += kv.second;
        }
        for (const auto& kv : cands) {
            out[static_cast<size_t>(kv.first)] = static_cast<float>(kv.second / sum);
        }
        return out;
    }

    int spec_sample(const std::vector<float>& p) {
        double total = 0.0;
        int best_idx = 0;
        float best_p = -1.0f;
        for (size_t i = 0; i < p.size(); ++i) {
            const float v = p[i];
            if (v > 0.0f && std::isfinite(v)) {
                total += static_cast<double>(v);
                if (v > best_p) {
                    best_p = v;
                    best_idx = static_cast<int>(i);
                }
            }
        }
        if (!(total > 0.0)) return best_idx;
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        const double r = uniform(spec_rng) * total;
        double cumulative = 0.0;
        for (size_t i = 0; i < p.size(); ++i) {
            const float v = p[i];
            if (v > 0.0f && std::isfinite(v)) {
                cumulative += static_cast<double>(v);
                if (r <= cumulative) return static_cast<int>(i);
            }
        }
        return best_idx;
    }

    NemoChonkSpecVerifyResult verify_draft_tokens_impl(
        int64_t pending_token, const std::vector<int64_t>& draft_tokens,
        bool greedy, float temperature, float top_p,
        const std::vector<float>* draft_logits,
        int top_k = 0, float min_p = 0.0f, float presence_penalty = 0.0f,
        const std::unordered_set<int64_t>* seen_tokens = nullptr) {
        if (!(temperature > 0.0f) || top_p <= 0.0f || top_p > 1.0f)
            throw std::invalid_argument("invalid speculative sampling parameters");
        const int k = static_cast<int>(draft_tokens.size());
        if (!greedy && k > 0 &&
            (!draft_logits || draft_logits->size() != static_cast<size_t>(k) * cfg.vocab_size))
            throw std::invalid_argument("speculative sampling requires one draft logits row per token");

        // Fast GPU greedy path: compute argmax on device (copying only M*4 bytes
        // instead of M*V*4 = ~3.15 MiB logits D2H + host copies + CPU argmax).
        if (greedy && !(presence_penalty != 0.0f && seen_tokens && !seen_tokens->empty()) &&
            full_gpu_ready && full_gpu && !small_ready &&
            !photon_requested() && !spec_rollback.active && draft_tokens.size() <= 7) {
            std::vector<int64_t> inputs;
            inputs.reserve(static_cast<size_t>(k + 1));
            inputs.push_back(pending_token);
            inputs.insert(inputs.end(), draft_tokens.begin(), draft_tokens.end());

            std::vector<int32_t> argmax_ids;
            std::vector<std::vector<float>> step_hiddens;
            full_gpu->begin_verify();
            try {
                full_gpu->forward_verify_argmax(inputs, argmax_ids, step_hiddens);
            } catch (...) {
                full_gpu->commit_verify(-1, static_cast<int>(sequence));
                throw;
            }
            int accepted = 0;
            for (; accepted < k; ++accepted) {
                if (argmax_ids[static_cast<size_t>(accepted)] != draft_tokens[static_cast<size_t>(accepted)]) {
                    break;
                }
            }
            const int next_token = static_cast<int>(argmax_ids[static_cast<size_t>(accepted)]);
            const int n_commit = accepted + 1;
            const int64_t new_seq = sequence + n_commit;
            const int64_t new_kv = state_kv_len + n_commit;
            full_gpu->commit_verify(accepted, static_cast<int>(new_seq));

            const size_t width = static_cast<size_t>(cfg.hidden_size);
            const bool had_tokens = !tokens.empty();
            for (int i = 0; i < n_commit; ++i) {
                tokens.push_back(inputs[static_cast<size_t>(i)]);
                if (draft) {
                    if (i == 0) {
                        if (had_tokens && hidden.size() == width) {
                            draft_pending_prev_hidden.push_back(hidden);
                        } else {
                            draft_pending_prev_hidden.emplace_back(width, 0.0f);
                        }
                    } else {
                        draft_pending_prev_hidden.push_back(step_hiddens[static_cast<size_t>(i - 1)]);
                    }
                } else if (hidden_history.size() < 4096 * width) {
                    const auto& h_i = step_hiddens[static_cast<size_t>(i)];
                    hidden_history.insert(hidden_history.end(), h_i.begin(), h_i.end());
                }
            }
            hidden = std::move(step_hiddens[static_cast<size_t>(accepted)]);
            sequence = new_seq;
            state_kv_len = new_kv;
            stats.mqa_kv_len = static_cast<size_t>(std::max<int64_t>(state_kv_len, 0));

            NemoChonkSpecVerifyResult result;
            result.n_accepted = accepted;
            result.n_forwarded = k + 1;
            result.tokens.insert(result.tokens.end(), draft_tokens.begin(),
                                 draft_tokens.begin() + accepted);
            result.tokens.push_back(next_token);
            stats.spec_proposed += static_cast<uint64_t>(k);
            stats.spec_accepted += static_cast<uint64_t>(accepted);
            return result;
        }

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
            const bool apply_pp = (presence_penalty != 0.0f && seen_tokens && !seen_tokens->empty());
            auto greedy_pick = [&](const float* row) -> int {
                if (!apply_pp) return spec_argmax(row, vocab);
                int best = 0;
                double best_v = -std::numeric_limits<double>::infinity();
                for (int i = 0; i < vocab; ++i) {
                    if (!std::isfinite(row[i])) continue;
                    double v = static_cast<double>(row[i]);
                    if (seen_tokens->count(static_cast<int64_t>(i))) v -= static_cast<double>(presence_penalty);
                    if (v > best_v) {
                        best_v = v;
                        best = i;
                    }
                }
                return best;
            };
            for (; accepted < k; ++accepted) {
                const int target = greedy_pick(all.data() + accepted * vocab);
                if (target != draft_tokens[accepted]) break;
            }
            next = greedy_pick(all.data() + accepted * vocab);
            return finish(accepted, next);
        }

        // Speculative sampling: accept d with min(1, p(d)/q(d)); on
        // rejection sample the correction from normalized max(0, p-q).
        for (; accepted < k; ++accepted) {
            const auto p = spec_probabilities(all.data() + accepted * vocab, vocab,
                                               temperature, top_p, top_k, min_p,
                                               presence_penalty, seen_tokens);
            const auto q = spec_probabilities(draft_logits->data() + accepted * vocab, vocab,
                                               temperature, top_p, top_k, min_p,
                                               presence_penalty, seen_tokens);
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
            if (!(sum > 0.0)) adjusted = p;
            else for (float& v : adjusted) v = static_cast<float>(v / sum);
            return finish(accepted, spec_sample(adjusted));
        }
        const auto bonus = spec_probabilities(all.data() + accepted * vocab, vocab,
                                               temperature, top_p, top_k, min_p,
                                               presence_penalty, seen_tokens);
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
        stats.prefix_cache_bytes = l2_bytes;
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
        if (opts.device_id >= 0) (void)cudaSetDevice(opts.device_id);
        batch_moe.reset();
        batch_moe_attempted = false;
        base_vram_bytes = 0;
        options = opts;
        options.max_batch_slots = std::clamp(options.max_batch_slots, 1, 4);
        small_device.reset();
        small_ready = false;
        full_gpu.reset();
        full_gpu_ready = false;
        full_gpu_prefix_lru.clear();
        full_gpu_prefix_lru_bytes = 0;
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
                base_vram_bytes = small_device->vram_bytes();
                stats.vram_bytes = base_vram_bytes;
            } else {
                small_device.reset();
                small_ready = false;
                full_gpu = std::make_unique<NemoChonkFullGpuRunner>();
                if (full_gpu->init(loader, cfg, options)) {
                    full_gpu_ready = true;
                    base_vram_bytes = full_gpu->vram_bytes();
                    stats.vram_bytes = base_vram_bytes;
                    refresh_full_gpu_stats();
                } else {
                    full_gpu.reset();
                    full_gpu_ready = false;
                }
            }
        }
        fresh_state();
        init_prefix_cache();
        is_loaded = true;
        initialize_batch_slots();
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

    // Prompt lookup is the cheap, exact prior: use it in greedy mode whenever
    // the pending suffix has a match, and fall through to native MTP otherwise
    // (stochastic verification needs per-step draft_logits from MTP).
    if (impl_->options.ngram_draft && draft_logits == nullptr) {
        auto ngram = impl_->lookup_ngram_draft_impl(pending_token, count,
                                                     std::max(1, impl_->options.ngram_n));
        if (!ngram.empty()) return ngram;
    }
    if (!impl_->draft)
        throw std::runtime_error("no NemoChonk MTP or prompt-lookup drafter matched");
    if (impl_->draft->max_seq_len() > 0 &&
        static_cast<int64_t>(impl_->tokens.size()) + count > impl_->draft->max_seq_len()) {
        return {};
    }
    static const bool prof_draft = []() {
        const char* p = std::getenv("NEFON_NEMOCHONK_PROFILE");
        return p != nullptr && p[0] != '\0' && p[0] != '0';
    }();
    static uint64_t prof_d_calls = 0;
    static double prof_d_sync_ms = 0.0, prof_d_prop_ms = 0.0;
    const auto td0 = std::chrono::steady_clock::now();
    impl_->sync_draft_from_trunk();
    const auto td1 = std::chrono::steady_clock::now();

    const auto saved = impl_->draft->snapshot();
    try {
        std::vector<int64_t> result;
        if (impl_->small_ready && impl_->small_device && !impl_->tokens.empty() &&
            impl_->small_device->hidden_device() != nullptr) {
            result = impl_->draft->propose_tokens_device(
                pending_token, impl_->small_device->hidden_device(), count, draft_logits);
        } else if (impl_->full_gpu_ready && impl_->full_gpu && !impl_->tokens.empty() &&
                   impl_->full_gpu->last_hidden_normed_device() != nullptr) {
            result = impl_->draft->propose_tokens_device(
                pending_token, impl_->full_gpu->last_hidden_normed_device(), count, draft_logits);
        } else {
            std::vector<float> trunk_hidden = impl_->hidden;
            const size_t width = static_cast<size_t>(impl_->cfg.hidden_size);
            if (trunk_hidden.size() != width) trunk_hidden.assign(width, 0.0f);
            result = impl_->draft->propose_tokens(pending_token, trunk_hidden, count, draft_logits);
        }
        impl_->draft->restore(saved);
        if (prof_draft) {
            const auto td2 = std::chrono::steady_clock::now();
            prof_d_sync_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();
            prof_d_prop_ms += std::chrono::duration<double, std::milli>(td2 - td1).count();
            if ((++prof_d_calls % 50) == 0) {
                std::fprintf(stderr, "[PROFILE] draft(k=%d) n=%llu sync=%.2fms propose=%.2fms\n",
                             count, static_cast<unsigned long long>(prof_d_calls),
                             prof_d_sync_ms / 50.0, prof_d_prop_ms / 50.0);
                std::fflush(stderr);
                prof_d_sync_ms = 0.0;
                prof_d_prop_ms = 0.0;
            }
        }
        return result;
    } catch (...) {
        impl_->draft->restore(saved);
        throw;
    }
}

void NemoChonkEngine::reset() {
    if (impl_->is_loaded) {
        impl_->fresh_state();
        impl_->sync_active_slot();
    }
}
void NemoChonkEngine::release() {
    if (impl_->is_loaded) impl_->persist_session_if_configured();
    if (impl_->spill_ready) { impl_->spill_.flush(); impl_->spill_.release(); impl_->spill_ready = false; }
    impl_->batch_moe.reset();
    impl_->batch_moe_attempted = false;
    impl_->base_vram_bytes = 0;
    impl_->batch_slots.clear();
    impl_->active_slot = 0;
    impl_->small_device.reset();
    impl_->small_ready = false;
    impl_->full_gpu.reset();
    impl_->full_gpu_ready = false;
    impl_->full_gpu_prefix_lru.clear();
    impl_->full_gpu_prefix_lru_bytes = 0;
    impl_->stats.prefix_cache_bytes = 0;
    impl_->loader.close();
    impl_->is_loaded = false;
    impl_->fresh_state();
}
void NemoChonkEngine::extract_qsa_indexer_nope(const int64_t* tokens, int n_tokens,
                                                bool extract_keys, bool extract_queries,
                                                bool /*use_photon_compression*/,
                                                std::vector<uint16_t>& keys,
                                                std::vector<uint16_t>& queries) {
    keys.clear();
    queries.clear();
    if (!impl_ || !impl_->is_loaded) {
        throw std::runtime_error("NemoChonk engine is not loaded");
    }
    if (!tokens || n_tokens <= 0) return;
    if (impl_->full_gpu_ready && impl_->full_gpu) {
        impl_->full_gpu->extract_qsa_indexer_nope(tokens, n_tokens, extract_keys, extract_queries, keys, queries);
        return;
    }

    const auto& cfg = impl_->cfg;
    const int di = std::max(1, cfg.indexer_key_length);
    const int hi = std::max(1, cfg.indexer_heads);

    Impl::QsaExtractCapture cap;
    cap.want_k = extract_keys;
    cap.want_q = extract_queries;
    cap.layer_to_ord.assign(static_cast<size_t>(cfg.num_layers), -1);
    int num_mqa = 0;
    for (int l = 0; l < cfg.num_layers; ++l) {
        if (cfg.layers[l].has_mqa) {
            cap.layer_to_ord[static_cast<size_t>(l)] = num_mqa++;
        }
    }
    if (num_mqa == 0) {
        if (extract_keys) keys.assign(static_cast<size_t>(10) * static_cast<size_t>(n_tokens / 4) * 128u, 0u);
        if (extract_queries) queries.assign(static_cast<size_t>(10) * static_cast<size_t>(n_tokens) * 4u * 128u, 0u);
        return;
    }
    cap.keys.resize(static_cast<size_t>(num_mqa));
    cap.queries.resize(static_cast<size_t>(num_mqa));
    for (int m = 0; m < num_mqa; ++m) {
        if (extract_keys) cap.keys[static_cast<size_t>(m)].reserve(static_cast<size_t>(n_tokens) * static_cast<size_t>(di));
        if (extract_queries) cap.queries[static_cast<size_t>(m)].reserve(static_cast<size_t>(n_tokens) * static_cast<size_t>(hi) * static_cast<size_t>(di));
    }

    // Preserve active engine state so LSA memory extraction never perturbs live chat KV/GDP state.
    const Impl::Snapshot saved = impl_->capture_snapshot();
    const bool saved_small = impl_->small_ready;
    struct RestoreGuard {
        Impl* impl;
        const Impl::Snapshot& snap;
        bool small_flag;
        ~RestoreGuard() {
            impl->qsa_capture = nullptr;
            impl->small_ready = small_flag;
            (void)impl->restore_snapshot(snap);
        }
    } guard{impl_.get(), saved, saved_small};

    impl_->small_ready = false;
    impl_->fresh_state();
    impl_->qsa_capture = &cap;

    for (int t = 0; t < n_tokens; ++t) {
        int64_t tok = tokens[t];
        if (tok < 0 || tok >= cfg.vocab_size) tok = 0;
        impl_->forward_token(tok, false);
    }

    constexpr int kOutLayers = 10;
    constexpr int kRetLayers = 6;
    constexpr int kFullDim = 128;
    constexpr int kNopeOff = 64;
    constexpr int kNopeDim = 64;
    constexpr int kOutHeads = 4;

    if (extract_keys) {
        const int n_blks = n_tokens / 4;
        keys.assign(static_cast<size_t>(kOutLayers) * static_cast<size_t>(n_blks) * kFullDim, 0u);
        for (int rl = 0; rl < kRetLayers; ++rl) {
            const auto& src = cap.keys[static_cast<size_t>(rl % num_mqa)];
            for (int b = 0; b < n_blks; ++b) {
                uint16_t* dst = keys.data() + (static_cast<size_t>(rl) * static_cast<size_t>(n_blks) + static_cast<size_t>(b)) * kFullDim + kNopeOff;
                for (int d = 0; d < kNopeDim; ++d) {
                    const int sd = d % di;
                    float sum = 0.0f;
                    for (int off = 0; off < 4; ++off) {
                        const size_t idx = static_cast<size_t>(b * 4 + off) * static_cast<size_t>(di) + static_cast<size_t>(sd);
                        if (idx < src.size()) sum += src[idx];
                    }
                    dst[d] = lsa_f32_to_f16(sum * 0.25f);
                }
            }
        }
    }

    if (extract_queries) {
        queries.assign(static_cast<size_t>(kOutLayers) * static_cast<size_t>(n_tokens) * kOutHeads * kFullDim, 0u);
        for (int rl = 0; rl < kRetLayers; ++rl) {
            const auto& src = cap.queries[static_cast<size_t>(rl % num_mqa)];
            const size_t layer_base = static_cast<size_t>(rl) * static_cast<size_t>(n_tokens) * kOutHeads * kFullDim;
            for (int t = 0; t < n_tokens; ++t) {
                for (int h = 0; h < kOutHeads; ++h) {
                    const int sh = h % hi;
                    uint16_t* dst = queries.data() + layer_base + (static_cast<size_t>(t) * kOutHeads + static_cast<size_t>(h)) * kFullDim + kNopeOff;
                    for (int d = 0; d < kNopeDim; ++d) {
                        const int sd = d % di;
                        const size_t idx = (static_cast<size_t>(t) * static_cast<size_t>(hi) + static_cast<size_t>(sh)) * static_cast<size_t>(di) + static_cast<size_t>(sd);
                        const float v = (idx < src.size()) ? src[idx] : 0.0f;
                        dst[d] = lsa_f32_to_f16(v);
                    }
                }
            }
        }
    }
}

int NemoChonkEngine::prefill(const std::vector<int64_t>& input, std::atomic_bool& cancel) {
    if (!impl_->is_loaded) return -1;
    ++impl_->stats.prefill_calls;
    if (cancel.load()) { ++impl_->stats.cancelled; return -2; }
    if (input.empty()) return 0;
    impl_->stats.reused_tokens = 0;

    // Fast Full-Scale GPU path (40L 95B-A7B with InGraphMoeCache + Prefix LRU + MTP KV sync)
    if (impl_->full_gpu_ready && impl_->full_gpu) {
        size_t begin = 0;
        const size_t width = static_cast<size_t>(impl_->cfg.hidden_size);
        const size_t max_lru = impl_->options.prefix_cache_slots > 0
            ? static_cast<size_t>(impl_->options.prefix_cache_slots)
            : (impl_->options.prefix_cache_mib > 0 ? std::numeric_limits<size_t>::max() : size_t(8));
        const size_t budget_bytes = impl_->options.prefix_cache_mib > 0
            ? (impl_->options.prefix_cache_mib << 20)
            : std::numeric_limits<size_t>::max();

        // 1. Check live state first (pure append extension), then prefix LRU.
        bool restored = false;
        if (impl_->options.prefill_cache && !impl_->tokens.empty() &&
            input.size() >= impl_->tokens.size() &&
            std::equal(impl_->tokens.begin(), impl_->tokens.end(), input.begin())) {
            begin = impl_->tokens.size();
            impl_->stats.reused_tokens = begin;
            ++impl_->stats.prefix_hits;
            ++impl_->stats.prefix_cache_hits;
            restored = true;
        } else if (impl_->options.prefill_cache) {
            auto best_it = impl_->full_gpu_prefix_lru.end();
            size_t best_len = 0;
            for (auto it = impl_->full_gpu_prefix_lru.begin(); it != impl_->full_gpu_prefix_lru.end(); ++it) {
                const size_t elen = it->tokens.size();
                if (elen == 0 || elen > input.size() || elen <= best_len) continue;
                if (impl_->draft && it->draft_blob.empty()) continue;
                if (impl_->prefix_hash(input, elen) == it->key &&
                    std::equal(it->tokens.begin(), it->tokens.end(), input.begin())) {
                    best_it = it;
                    best_len = elen;
                }
            }
            if (best_it != impl_->full_gpu_prefix_lru.end() &&
                impl_->full_gpu->import_prefix_state(best_it->blob, static_cast<int64_t>(best_len))) {
                bool draft_ok = true;
                if (impl_->draft) {
                    draft_ok = impl_->draft->import_kv_state(best_it->draft_blob, static_cast<int64_t>(best_len));
                }
                if (draft_ok) {
                    impl_->full_gpu->set_last_hidden_normed(best_it->hidden);
                    impl_->tokens = best_it->tokens;
                    impl_->logits = best_it->logits;
                    impl_->hidden = best_it->hidden;
                    impl_->sequence = static_cast<int64_t>(best_len);
                    impl_->state_kv_len = impl_->sequence;
                    impl_->stats.mqa_kv_len = best_len;
                    impl_->stats.reused_tokens = best_len;
                    ++impl_->stats.prefix_hits;
                    ++impl_->stats.prefix_cache_hits;
                    if (impl_->draft) {
                        impl_->draft_synced_len = best_len;
                        std::vector<std::vector<float>>().swap(impl_->draft_pending_prev_hidden);
                    }
                    begin = best_len;
                    impl_->full_gpu_prefix_lru.splice(impl_->full_gpu_prefix_lru.begin(),
                                                      impl_->full_gpu_prefix_lru, best_it);
                    restored = true;
                }
            }
        }
        if (!restored) {
            impl_->fresh_state();
            ++impl_->stats.prefix_misses;
            ++impl_->stats.prefix_cache_misses;
        }

        auto save_lru = [&](size_t len) {
            if (!impl_->options.prefill_cache || len < 32 || max_lru == 0 || budget_bytes == 0) return;
            if (impl_->draft) {
                impl_->sync_draft_from_trunk();
            }
            std::vector<uint8_t> blob;
            if (!impl_->full_gpu->export_prefix_state(blob)) return;
            std::vector<uint8_t> draft_blob;
            if (impl_->draft && !impl_->draft->export_kv_state(draft_blob)) return;

            Impl::FullGpuPrefixEntry entry;
            entry.key = impl_->prefix_hash(impl_->tokens, len);
            entry.tokens.assign(impl_->tokens.begin(), impl_->tokens.begin() + static_cast<ptrdiff_t>(len));
            entry.blob = std::move(blob);
            entry.draft_blob = std::move(draft_blob);
            entry.logits = impl_->logits;
            entry.hidden = impl_->hidden;

            const size_t ebytes = Impl::full_gpu_entry_bytes(entry);
            if (ebytes > budget_bytes) return;

            for (auto it = impl_->full_gpu_prefix_lru.begin(); it != impl_->full_gpu_prefix_lru.end(); ++it) {
                if (it->key == entry.key && it->tokens.size() == len) {
                    const size_t old_bytes = Impl::full_gpu_entry_bytes(*it);
                    impl_->full_gpu_prefix_lru_bytes =
                        impl_->full_gpu_prefix_lru_bytes >= old_bytes ? impl_->full_gpu_prefix_lru_bytes - old_bytes : 0;
                    impl_->full_gpu_prefix_lru.erase(it);
                    break;
                }
            }
            impl_->full_gpu_prefix_lru.push_front(std::move(entry));
            impl_->full_gpu_prefix_lru_bytes += ebytes;
            while (!impl_->full_gpu_prefix_lru.empty() &&
                   (impl_->full_gpu_prefix_lru.size() > max_lru ||
                    impl_->full_gpu_prefix_lru_bytes > budget_bytes)) {
                const size_t victim_bytes = Impl::full_gpu_entry_bytes(impl_->full_gpu_prefix_lru.back());
                impl_->full_gpu_prefix_lru_bytes =
                    impl_->full_gpu_prefix_lru_bytes >= victim_bytes ? impl_->full_gpu_prefix_lru_bytes - victim_bytes : 0;
                impl_->full_gpu_prefix_lru.pop_back();
            }
            impl_->stats.prefix_cache_bytes = impl_->full_gpu_prefix_lru_bytes;
        };

        auto run_span = [&](size_t from, size_t to) -> int {
            const size_t span_chunk = static_cast<size_t>(std::max(1, impl_->options.prefill_batch));
            size_t cur = from;
            while (cur < to) {
                const size_t next = std::min(to, cur + span_chunk);
                std::vector<int64_t> slice(input.begin() + static_cast<ptrdiff_t>(cur),
                                           input.begin() + static_cast<ptrdiff_t>(next));
                std::vector<std::vector<float>> span_h;
                const bool want_h = static_cast<bool>(impl_->draft);
                const std::vector<float> prev_before = (!impl_->tokens.empty() && impl_->hidden.size() == width)
                    ? impl_->hidden : std::vector<float>(width, 0.0f);
                const int rc = impl_->full_gpu->prefill(slice, cancel, impl_->logits, impl_->hidden,
                                                        want_h ? &span_h : nullptr);
                if (rc != 0) {
                    if (rc == -2) ++impl_->stats.cancelled;
                    return rc;
                }
                impl_->tokens.insert(impl_->tokens.end(), slice.begin(), slice.end());
                impl_->sequence = impl_->full_gpu->seq_len();
                impl_->state_kv_len = impl_->sequence;
                impl_->stats.mqa_kv_len = static_cast<size_t>(std::max<int64_t>(impl_->sequence, 0));
                impl_->stats.tokens_processed += slice.size();
                if (want_h && span_h.size() == slice.size()) {
                    impl_->draft_pending_prev_hidden.reserve(
                        impl_->draft_pending_prev_hidden.size() + slice.size());
                    for (size_t i = 0; i < slice.size(); ++i) {
                        if (i == 0) impl_->draft_pending_prev_hidden.push_back(prev_before);
                        else impl_->draft_pending_prev_hidden.push_back(std::move(span_h[i - 1]));
                    }
                    std::vector<std::vector<float>>().swap(span_h);
                    impl_->sync_draft_from_trunk();
                }
                cur = next;
            }
            return 0;
        };

        // Checkpoint right after [/MODEL_SETTINGS] (37) or [/SYSTEM_PROMPT] (18) for system-prompt reuse.
        size_t sys_ckpt = 0;
        for (size_t i = begin; i + 1 < input.size(); ++i) {
            if (input[i] == 37 || input[i] == 18) sys_ckpt = i + 1;
        }
        if (sys_ckpt > begin + 32 && sys_ckpt < input.size()) {
            const int rc1 = run_span(begin, sys_ckpt);
            if (rc1 != 0) return rc1;
            save_lru(sys_ckpt);
            const int rc2 = run_span(sys_ckpt, input.size());
            if (rc2 != 0) return rc2;
        } else if (begin < input.size()) {
            const int rc = run_span(begin, input.size());
            if (rc != 0) return rc;
        }
        if (begin < input.size()) save_lru(input.size());
        impl_->refresh_full_gpu_stats();
        return 0;
    }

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
    const std::vector<float>* draft_logits,
    int top_k, float min_p, float presence_penalty,
    const std::unordered_set<int64_t>* seen_tokens) {
    return impl_->verify_draft_tokens_impl(pending_token, draft_tokens, greedy, temperature, top_p,
                                            draft_logits, top_k, min_p, presence_penalty, seen_tokens);
}
const NemoChonkEngine::Stats& NemoChonkEngine::stats() const { return impl_->stats; }
const NemoChonkEngine::Options& NemoChonkEngine::options() const { return impl_->options; }
const GgufLoader& NemoChonkEngine::gguf() const { return impl_->loader; }
const NemoChonkConfig& NemoChonkEngine::config() const { return impl_->cfg; }
bool NemoChonkEngine::has_draft() const { return impl_ && static_cast<bool>(impl_->draft); }
int NemoChonkEngine::context_length() const {
    if (!impl_) return 0;
    if (impl_->options.max_seq_len > 0) return impl_->options.max_seq_len;
    return impl_->cfg.context_length > 0 ? impl_->cfg.context_length : 131072;
}
int NemoChonkEngine::vocab_size() const { return impl_ ? impl_->cfg.vocab_size : 0; }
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
const std::vector<float>& NemoChonkEngine::last_hidden_normed_device() const {
    return impl_->hidden;
}

int NemoChonkEngine::prefill_slot(int slot, const std::vector<int64_t>& input,
                                  std::atomic_bool& cancel) {
    if (!impl_ || !impl_->is_loaded) return -1;
    impl_->check_slot(slot);
    Impl::SlotGuard guard(impl_.get(), slot);
    return prefill(input, cancel);
}

int NemoChonkEngine::decode_step_slot(int slot, int64_t token, std::atomic_bool& cancel) {
    if (!impl_ || !impl_->is_loaded) return -1;
    impl_->check_slot(slot);
    Impl::SlotGuard guard(impl_.get(), slot);
    return decode_step(token, cancel);
}

int NemoChonkEngine::decode_greedy_slot(int slot, int64_t token, std::atomic_bool& cancel) {
    if (!impl_ || !impl_->is_loaded) return -1;
    impl_->check_slot(slot);
    Impl::SlotGuard guard(impl_.get(), slot);
    const int rc = decode_step(token, cancel);
    if (rc != 0) return rc;
    return static_cast<int>(std::max_element(impl_->logits.begin(), impl_->logits.end()) -
                            impl_->logits.begin());
}

int NemoChonkEngine::decode_batch(const std::vector<int>& slot_ids,
                                  const std::vector<int64_t>& tokens,
                                  std::vector<std::vector<float>>& out_logits,
                                  std::atomic_bool& cancel) {
    if (!impl_ || !impl_->is_loaded) return -1;
    if (slot_ids.empty() || slot_ids.size() != tokens.size())
        throw std::invalid_argument("NemoChonk batch slot/token size mismatch");
    if (slot_ids.size() > static_cast<size_t>(impl_->batch_slots.size()))
        throw std::invalid_argument("NemoChonk batch exceeds max_batch_slots");
    std::set<int> unique_slots(slot_ids.begin(), slot_ids.end());
    if (unique_slots.size() != slot_ids.size())
        throw std::invalid_argument("NemoChonk batch contains duplicate slot ids");
    for (int slot : slot_ids) impl_->check_slot(slot);
    for (int64_t token : tokens)
        if (token < 0 || token >= impl_->cfg.vocab_size)
            throw std::invalid_argument("NemoChonk batch token outside vocabulary");
    if (cancel.load()) { ++impl_->stats.cancelled; return -2; }
    out_logits.clear();
    out_logits.reserve(slot_ids.size());

    // PHOTON-compressed and speculative states have their own cache invariants.
    // Keep the established sequential path for those states; ordinary decode
    // uses the lockstep M=B path below.
    impl_->sync_active_slot();
    bool needs_sequential = impl_->spec_rollback.active;
    for (int slot : unique_slots) {
        const auto& s = impl_->batch_slots[static_cast<size_t>(slot)];
        needs_sequential = needs_sequential || s.photon_compressed;
    }
    if (needs_sequential) {
        const int original_slot = impl_->active_slot;
        std::vector<std::pair<int, Impl::Snapshot>> saved;
        saved.reserve(unique_slots.size());
        for (int slot : unique_slots)
            saved.emplace_back(slot, impl_->batch_slots[static_cast<size_t>(slot)]);
        const Impl::Snapshot saved_active = impl_->batch_slots[static_cast<size_t>(original_slot)];
        auto rollback_seq = [&]() {
            for (const auto& entry : saved)
                impl_->batch_slots[static_cast<size_t>(entry.first)] = entry.second;
            impl_->active_slot = original_slot;
            (void)impl_->restore_snapshot(saved_active);
            out_logits.clear();
        };
        try {
            for (size_t i = 0; i < slot_ids.size(); ++i) {
                impl_->switch_slot(slot_ids[i]);
                const int rc = decode_step(tokens[i], cancel);
                if (rc != 0) {
                    rollback_seq();
                    return rc;
                }
                out_logits.push_back(impl_->logits);
            }
            impl_->sync_active_slot();
            impl_->switch_slot(original_slot);
            return 0;
        } catch (...) {
            rollback_seq();
            throw;
        }
    }

    const int original_slot = impl_->active_slot;
    const Impl::Snapshot original_snapshot = impl_->batch_slots[static_cast<size_t>(original_slot)];
    try {
        std::vector<Impl::BatchItem> items;
        items.reserve(slot_ids.size());
        for (size_t i = 0; i < slot_ids.size(); ++i) {
            Impl::BatchItem item;
            item.slot = slot_ids[i];
            item.token = tokens[i];
            item.snap = impl_->batch_slots[static_cast<size_t>(item.slot)];
            item.gdp = item.snap.gdp;
            item.mqa = item.snap.mqa;
            item.sequence = item.snap.sequence;
            item.kv_len = item.snap.kv_len;
            items.push_back(std::move(item));
        }
        const bool completed = impl_->forward_batch_items(items, cancel);
        if (!completed || cancel.load()) {
            impl_->active_slot = original_slot;
            (void)impl_->restore_snapshot(original_snapshot);
            ++impl_->stats.cancelled;
            return -2;
        }

        // Validate every row before committing so a malformed slot cannot
        // leave a partially advanced continuous batch.
        std::vector<Impl::Snapshot> updated_snaps;
        std::vector<std::vector<float>> staged_logits;
        updated_snaps.reserve(items.size());
        staged_logits.reserve(items.size());
        for (size_t i = 0; i < items.size(); ++i) {
            Impl::BatchItem& item = items[i];
            Impl::Snapshot updated = item.snap;
            updated.gdp = std::move(item.gdp);
            updated.mqa = std::move(item.mqa);
            updated.logits = item.logits;
            updated.hidden = item.hidden;
            updated.sequence = item.sequence;
            updated.kv_len = item.kv_len;
            if (!impl_->validate_snapshot(updated))
                throw std::runtime_error("invalid state after batched NemoChonk decode");
            updated_snaps.push_back(std::move(updated));
            staged_logits.push_back(std::move(item.logits));
        }
        for (size_t i = 0; i < items.size(); ++i)
            impl_->batch_slots[static_cast<size_t>(items[i].slot)] = std::move(updated_snaps[i]);
        out_logits = std::move(staged_logits);
        impl_->stats.decode_calls += static_cast<uint64_t>(items.size());
        impl_->stats.tokens_processed += static_cast<uint64_t>(items.size());
        impl_->active_slot = original_slot;
        if (!impl_->restore_snapshot(impl_->batch_slots[static_cast<size_t>(original_slot)]))
            throw std::runtime_error("failed to restore active NemoChonk slot");
        impl_->persist_session_if_configured();
        return 0;
    } catch (...) {
        impl_->active_slot = original_slot;
        (void)impl_->restore_snapshot(original_snapshot);
        out_logits.clear();
        throw;
    }
}

void NemoChonkEngine::reset_slot(int slot) {
    impl_->check_slot(slot);
    Impl::SlotGuard guard(impl_.get(), slot);
    impl_->fresh_state();
}

int NemoChonkEngine::max_batch_slots() const {
    return impl_ ? static_cast<int>(impl_->batch_slots.size()) : 0;
}

int64_t NemoChonkEngine::seq_len(int slot) const {
    impl_->check_slot(slot);
    if (slot == impl_->active_slot) return impl_->sequence;
    return impl_->batch_slots[static_cast<size_t>(slot)].sequence;
}

const std::vector<float>& NemoChonkEngine::logits_cpu(int slot) const {
    impl_->check_slot(slot);
    if (slot == impl_->active_slot) return impl_->logits;
    return impl_->batch_slots[static_cast<size_t>(slot)].logits;
}

const std::vector<float>& NemoChonkEngine::last_hidden_normed_device(int slot) const {
    impl_->check_slot(slot);
    if (slot == impl_->active_slot) return impl_->hidden;
    return impl_->batch_slots[static_cast<size_t>(slot)].hidden;
}

}  // namespace hf
