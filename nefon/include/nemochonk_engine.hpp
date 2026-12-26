#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hf {

// Portable NemoChonk trunk API.  The implementation is intentionally hidden:
// callers use the same interface for eager, cached and CUDA-Graph execution.
enum class NemoChonkGraphMode { EagerOnly, Unified };
enum class NemoChonkMoeMode { PrefillResident, PrefillBorrow };

struct NemoChonkEngineOptions {
    std::string model_path;
    int prefill_batch = 32;
    NemoChonkMoeMode moe_mode = NemoChonkMoeMode::PrefillBorrow;
    NemoChonkGraphMode graph_mode = NemoChonkGraphMode::Unified;
    bool prefill_cache = true;
    int moe_cache_capacity = 32;
    int encoder_layers = 0;
    int encoder_experts = 0;

    // Task 9 stateful execution is opt-in.  The CPU state path is used whenever
    // a snapshot/cache/session/PHOTON mode needs access to the recurrent state;
    // force_cpu is also useful for deterministic synthetic reference runs.
    bool force_cpu = false;
    int prefix_cache_slots = 0;
    size_t prefix_cache_mib = 0;
    std::string prefix_spill_dir;
    std::string ssd_kv_dir;  // compatibility alias for prefix_spill_dir
    uint64_t prefix_spill_gb = 0;
    std::string session_resume_dir;
    uint64_t tenant_salt = 0;
    uint64_t tenant_salt_hi = 0;
    int kvgov_pinned_prefix = 0;

    int photon_c = 1;
    int photon_threshold = 0;
    int photon_front_exact = 4;
    int photon_tail_exact = 4;
};

struct NemoChonkEngineStats {
    uint64_t prefill_calls = 0;
    uint64_t decode_calls = 0;
    uint64_t tokens_processed = 0;
    uint64_t cancelled = 0;
    uint64_t graph_captures = 0;
    uint64_t graph_replays = 0;
    uint64_t graph_fallbacks = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t prefix_hits = 0;
    uint64_t prefix_misses = 0;
    uint64_t prefix_cache_hits = 0;
    uint64_t prefix_cache_misses = 0;
    uint64_t prefix_l3_hits = 0;
    uint64_t prefix_l3_spills = 0;
    uint64_t reused_tokens = 0;
    uint64_t session_resume_hits = 0;
    uint64_t session_resume_misses = 0;
    uint64_t photon_compressed_tokens = 0;
    size_t mqa_kv_len = 0;
    size_t vram_bytes = 0;
};

class NemoChonkEngine {
public:
    using Options = NemoChonkEngineOptions;
    using Stats = NemoChonkEngineStats;

    NemoChonkEngine();
    explicit NemoChonkEngine(const Options& options);
    ~NemoChonkEngine();
    NemoChonkEngine(NemoChonkEngine&&) noexcept;
    NemoChonkEngine& operator=(NemoChonkEngine&&) noexcept;
    NemoChonkEngine(const NemoChonkEngine&) = delete;
    NemoChonkEngine& operator=(const NemoChonkEngine&) = delete;

    void load(const Options& options);
    void reset();
    void release();

    // Returns 0 on success and a negative code on cancellation/error.
    int prefill(const std::vector<int64_t>& tokens, std::atomic_bool& cancel);
    int decode_step(int64_t token, std::atomic_bool& cancel);
    int decode_greedy(int64_t token, std::atomic_bool& cancel);

    const Stats& stats() const;
    int64_t seq_len() const;
    bool loaded() const;

    void set_tenant_salt(uint64_t salt, uint64_t salt_hi = 0);
    bool save_session(const std::string& dir = {});
    bool restore_session(const std::string& dir = {});
    bool load_session(const std::string& dir = {}) { return restore_session(dir); }
    const std::vector<float>& logits_cpu() const;
    const std::vector<float>& last_hidden_normed_device() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hf
