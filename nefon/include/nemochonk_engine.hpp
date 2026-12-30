#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hf {

class GgufLoader;
struct NemoChonkConfig;

struct NemoChonkSpecVerifyResult {
    int n_accepted = 0;
    int n_forwarded = 0;
    std::vector<int64_t> tokens;  // accepted drafts + correction/bonus (pending)
};

// Portable NemoChonk trunk API.  The implementation is intentionally hidden:
// callers use the same interface for eager, cached and CUDA-Graph execution.
enum class NemoChonkGraphMode { EagerOnly, Unified };
enum class NemoChonkMoeMode { PrefillResident, PrefillBorrow };

struct NemoChonkEngineOptions {
    std::string model_path;
    int prefill_batch = 8192;
    NemoChonkMoeMode moe_mode = NemoChonkMoeMode::PrefillBorrow;
    NemoChonkGraphMode graph_mode = NemoChonkGraphMode::Unified;
    bool prefill_cache = true;
    int moe_cache_capacity = 32;
    int encoder_layers = 0;
    int encoder_experts = 0;
    int max_batch_slots = 1;  // independent continuous-batching slots (1..4)
    std::string draft_model_path;
    int draft_k = 2;
    bool ngram_draft = true;
    int ngram_n = 3;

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

    int device_id = 0;
    int max_seq_len = 0;
    bool moe_cache_fit = false;
    size_t moe_cache_mib = 0;
    int moe_fill_ctas = 0;
    bool moe_cache_psr = false;
    float moe_cache_psr_tau = 0.35f;
    int moe_cache_psr_protect = 4;
    float moe_tail_skip = 0.0f;
    std::string kv_cache_mode = "int8";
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
    uint64_t spec_proposed = 0;
    uint64_t spec_accepted = 0;
    size_t mqa_kv_len = 0;
    size_t vram_bytes = 0;
    size_t draft_vram_bytes = 0;
    int moe_cache_slots = 0;
    double moe_cache_vram_mib = 0.0;
    uint64_t moe_cache_bytes_fetched = 0;
    size_t prefix_cache_bytes = 0;
    bool draft_shared_embed = false;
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

    // Independent slot API.  Slot zero is also the default single-slot path;
    // the other slots retain their own recurrent, MQA/Indexer and token state.
    int prefill_slot(int slot, const std::vector<int64_t>& tokens, std::atomic_bool& cancel);
    int decode_step_slot(int slot, int64_t token, std::atomic_bool& cancel);
    int decode_greedy_slot(int slot, int64_t token, std::atomic_bool& cancel);
    int decode_batch(const std::vector<int>& slot_ids,
                     const std::vector<int64_t>& tokens,
                     std::vector<std::vector<float>>& out_logits,
                     std::atomic_bool& cancel);

    // Extract NoPE indexer states for the PHOTON-LSA bank. Keys use the
    // compact 4-token-block layout; queries use the per-token layout.
    void extract_qsa_indexer_nope(const int64_t* tokens, int n_tokens,
                                  bool extract_keys, bool extract_queries,
                                  bool use_photon_compression,
                                  std::vector<uint16_t>& keys_nope64_l05,
                                  std::vector<uint16_t>& queries_nope64_l05);
    void reset_slot(int slot);
    int max_batch_slots() const;

    // Prompt-lookup draft and lossless speculative verification.  The pending
    // token is not committed; verify commits pending + accepted draft tokens only.
    std::vector<int64_t> lookup_ngram_draft(int64_t pending_token, int max_draft,
                                            int ngram = 3) const;
    std::vector<float> forward_verify_logits(int64_t pending_token,
                                              const std::vector<int64_t>& draft_tokens);
    void commit_verify_accept(int n_accepted, int draft_k);
    NemoChonkSpecVerifyResult verify_draft_tokens(int64_t pending_token,
                                                   const std::vector<int64_t>& draft_tokens,
                                                   bool greedy = true,
                                                   float temperature = 1.0f,
                                                   float top_p = 1.0f,
                                                   const std::vector<float>* draft_logits = nullptr);

    void load_draft(const std::string& model_path);
    std::vector<int64_t> propose_draft_tokens(int64_t pending_token, int max_draft,
                                               std::vector<float>* draft_logits = nullptr);

    const Stats& stats() const;
    const Options& options() const;
    const GgufLoader& gguf() const;
    const NemoChonkConfig& config() const;
    bool has_draft() const;
    int context_length() const;
    int vocab_size() const;
    int64_t seq_len() const;
    int64_t seq_len(int slot) const;
    bool loaded() const;

    void set_tenant_salt(uint64_t salt, uint64_t salt_hi = 0);
    bool save_session(const std::string& dir = {});
    bool restore_session(const std::string& dir = {});
    bool load_session(const std::string& dir = {}) { return restore_session(dir); }
    const std::vector<float>& logits_cpu() const;
    const std::vector<float>& logits_cpu(int slot) const;
    const std::vector<float>& last_hidden_normed_device() const;
    const std::vector<float>& last_hidden_normed_device(int slot) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hf
