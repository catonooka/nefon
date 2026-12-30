#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hf {

class GgufLoader;

// O(1) snapshot of the MTP draft's append-only MQA/Indexer KV position and
// output vectors.  Because MQA INT8 KV and FP16 Indexer K are append-only in
// VRAM, restoring a snapshot rewinds only past_len without copying KV memory.
struct NemoChonkMtpDraftSnapshot {
    int64_t seq_len = 0;
    std::vector<float> hidden_normed;
    std::vector<float> logits;
};

// Optional zero-copy device embedding descriptor owned by the target trunk.
// Passing this to load_shared_device() avoids duplicating token_embd.weight
// in VRAM (~453 MiB saved on NemoChonk-Nano-95B-A7B).
struct NemoChonkMtpSharedEmbedding {
    const void* d_ptr = nullptr;
    uint32_t type = 0;
    int64_t vocab_size = 0;
    int64_t hidden_size = 0;
};

struct NemoChonkMtpDraftOptions {
    int max_seq_len = 0;       // 0 = auto (min(context_length, 256 for tiny / 65536 for real))
    int device_id = 0;
    size_t moe_vram_bytes = 0; // 0 = auto resident pool for blk.{L} experts
};

// GPU-resident quantized NemoChonk MTP extra-layer drafter (Spec §3.7).
// Keeps quantized dense weights, Latent MoE experts (via NemoChonkMoePool),
// and its own 1-layer INT8 MQA KV + FP16 Indexer K cache in a StaticGpuArena.
class NemoChonkMtpDraft {
public:
    NemoChonkMtpDraft();
    ~NemoChonkMtpDraft();
    NemoChonkMtpDraft(NemoChonkMtpDraft&&) noexcept;
    NemoChonkMtpDraft& operator=(NemoChonkMtpDraft&&) noexcept;
    NemoChonkMtpDraft(const NemoChonkMtpDraft&) = delete;
    NemoChonkMtpDraft& operator=(const NemoChonkMtpDraft&) = delete;

    void load(const std::string& model_path, const NemoChonkMtpDraftOptions& options = {});
    void load_shared(const std::string& model_path, const GgufLoader& trunk_loader,
                     const NemoChonkMtpDraftOptions& options = {});
    void load_shared_device(const std::string& model_path,
                            const NemoChonkMtpSharedEmbedding& trunk_embd,
                            const NemoChonkMtpDraftOptions& options = {});
    void reset();
    void rewind_to(int64_t new_pos);

    // Incrementally append `m` committed trunk tokens into the independent GPU
    // draft KV/Indexer state starting at sequence_length().  Each row in
    // previous_trunk_hidden is the normalized trunk hidden state immediately
    // preceding the corresponding token (zeros for position 0).
    void ingest_trunk_states(const std::vector<int64_t>& tokens,
                             const std::vector<std::vector<float>>& previous_trunk_hidden,
                             int m);

    // Fast KV-only ingestion of `m` committed trunk tokens (including the last
    // token) without running draft MQA/MoE/FFN or syncing to host; used on the
    // speculative decode path where propose_tokens_device consumes the trunk's
    // own normalized hidden state directly from VRAM.
    void ingest_trunk_kv_only(const std::vector<int64_t>& tokens,
                              const std::vector<std::vector<float>>& previous_trunk_hidden,
                              int m);

    // Zero-copy device ingestion of `m` committed trunk tokens where
    // d_prev_trunk_hidden is [m, hidden_size] FP32 in VRAM.
    void ingest_trunk_states_device(const std::vector<int64_t>& tokens,
                                    const float* d_prev_trunk_hidden,
                                    int m);

    // Run one extra-layer token on GPU.  trunk_hidden_normed is the target
    // trunk's final RMS-normalized hidden state for the preceding position.
    std::vector<float> forward_token(int64_t token,
                                     const std::vector<float>& trunk_hidden_normed);

    // Greedy recursive MTP proposal on GPU (draft_k = 1..6).
    std::vector<int64_t> propose_tokens(int64_t pending_token,
                                        const std::vector<float>& trunk_hidden_normed,
                                        int max_draft = 2,
                                        std::vector<float>* draft_logits = nullptr);

    // Zero-copy device proposal reading trunk's last normalized hidden state
    // directly from VRAM (`d_trunk_hidden_normed` [hidden_size] FP32).
    std::vector<int64_t> propose_tokens_device(int64_t pending_token,
                                               const float* d_trunk_hidden_normed,
                                               int max_draft = 2,
                                               std::vector<float>* draft_logits = nullptr);

    const std::vector<float>& last_hidden_normed() const;
    int64_t sequence_length() const;
    int64_t max_seq_len() const;
    size_t vram_bytes() const;
    bool uses_shared_embedding() const;

    NemoChonkMtpDraftSnapshot snapshot() const;
    void restore(const NemoChonkMtpDraftSnapshot& state);

    // Compact GPU KV + Indexer K prefix state export/import for L2 prefix cache
    // (~1.25 KiB/token FP16 instead of 16+ KiB/token FP32 hidden history).
    bool export_kv_state(std::vector<uint8_t>& blob) const;
    bool import_kv_state(const std::vector<uint8_t>& blob, int64_t expected_seq);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hf
