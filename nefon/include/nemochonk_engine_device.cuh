#pragma once

#include "gguf_loader.hpp"
#include "nemochonk_config.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace hf {

// Small-model device path used by the synthetic NemoChonk parity tests.
// It keeps dequantized weights, recurrent/MQA state and scratch in one frozen
// arena and executes one complete token forward in a single CUDA block.
// Large checkpoints deliberately do not enter this path.
class NemoChonkSmallDevice {
public:
    NemoChonkSmallDevice();
    ~NemoChonkSmallDevice();

    NemoChonkSmallDevice(const NemoChonkSmallDevice&) = delete;
    NemoChonkSmallDevice& operator=(const NemoChonkSmallDevice&) = delete;

    // Returns false when the model is too large for the synthetic/device path.
    bool init(const GgufLoader& loader, const NemoChonkConfig& cfg, bool unified);
    void reset();
    void forward(int64_t token, bool allow_graph,
                 std::vector<float>& logits, std::vector<float>& hidden);

    // GPU speculative verification with O(1) launch_gdp3_rollback and O(1)
    // MQA/Indexer sequence-length rewind (supports M = 1 + draft_k <= 8).
    void begin_verify();
    void verify_step(int step_idx, int64_t token,
                     std::vector<float>& logits, std::vector<float>& hidden);
    // accept_idx in [-1 .. draft_k]: -1 restores pre-verify state; 0..draft_k
    // commits pending + accept_idx accepted draft tokens without replay.
    void commit_verify(int accept_idx, int new_seq);

    // Zero-copy device pointers for MTP draft embedding sharing & hidden feed.
    const float* token_embd_device() const;
    const float* hidden_device() const;

    bool export_state(std::vector<std::vector<float>>& gdp_conv,
                      std::vector<std::vector<float>>& gdp_state,
                      std::vector<std::vector<float>>& mqa_k,
                      std::vector<std::vector<float>>& mqa_v,
                      std::vector<std::vector<float>>& mqa_ik,
                      int64_t& out_kv_len) const;
    bool import_state(const std::vector<std::vector<float>>& gdp_conv,
                      const std::vector<std::vector<float>>& gdp_state,
                      const std::vector<std::vector<float>>& mqa_k,
                      const std::vector<std::vector<float>>& mqa_v,
                      const std::vector<std::vector<float>>& mqa_ik,
                      int64_t kv_len);

    int64_t seq_len() const;
    size_t vram_bytes() const;
    uint64_t graph_captures() const;
    uint64_t graph_replays() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hf
