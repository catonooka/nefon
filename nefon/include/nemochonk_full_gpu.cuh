#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "gguf_loader.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_engine.hpp"
#include "nemochonk_moe.cuh"

namespace hf {

// Full-scale GPU runner for NemoChonk-Nano-95B-A7B (40-layer heterogeneous
// GDP3 + NoPE MQA/Indexer + 512x Latent MXFP4 MoE with InGraphMoeCache,
// Shortcut MoE Overlap, unified M=1 CUDA Graph, O(1) GDP3 speculative
// rollback, and zero-copy token_embd sharing with MTP-2 draft).
class NemoChonkFullGpuRunner {
public:
    NemoChonkFullGpuRunner();
    ~NemoChonkFullGpuRunner();

    NemoChonkFullGpuRunner(const NemoChonkFullGpuRunner&) = delete;
    NemoChonkFullGpuRunner& operator=(const NemoChonkFullGpuRunner&) = delete;

    bool init(const GgufLoader& loader,
              const NemoChonkConfig& cfg,
              const NemoChonkEngineOptions& options);
    void reset();
    void release();

    int prefill(const std::vector<int64_t>& tokens,
                std::atomic_bool& cancel,
                std::vector<float>& out_logits,
                std::vector<float>& out_hidden,
                std::vector<std::vector<float>>* out_all_hiddens = nullptr);

    void decode_one(int64_t token,
                    std::vector<float>& out_logits,
                    std::vector<float>& out_hidden);

    void begin_verify();
    void forward_verify(const std::vector<int64_t>& tokens,
                        std::vector<float>& out_all_logits,
                        std::vector<std::vector<float>>& out_step_hiddens);
    void forward_verify_argmax(const std::vector<int64_t>& tokens,
                               std::vector<int32_t>& out_argmax,
                               std::vector<std::vector<float>>& out_step_hiddens);
    void commit_verify(int accept_idx, int new_seq);

    bool export_prefix_state(std::vector<uint8_t>& blob) const;
    bool import_prefix_state(const std::vector<uint8_t>& blob, int64_t new_seq);

    // Extract NoPE Lightning Indexer K/Q directly on GPU for PHOTON-LSA memory.
    void extract_qsa_indexer_nope(const int64_t* tokens, int n_tokens,
                                  bool extract_keys, bool extract_queries,
                                  std::vector<uint16_t>& keys_out,
                                  std::vector<uint16_t>& queries_out);

    const void* token_embd_device() const;
    uint32_t token_embd_type() const;
    const float* last_hidden_normed_device() const;
    void set_last_hidden_normed(const std::vector<float>& hidden);

    size_t vram_bytes() const;
    int64_t seq_len() const;
    nemochonk::NemoChonkMoeCacheStats moe_stats() const;
    uint64_t graph_captures() const;
    uint64_t graph_replays() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hf
