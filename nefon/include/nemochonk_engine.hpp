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
    const std::vector<float>& logits_cpu() const;
    const std::vector<float>& last_hidden_normed_device() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hf
