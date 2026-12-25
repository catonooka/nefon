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

    int64_t seq_len() const;
    size_t vram_bytes() const;
    uint64_t graph_captures() const;
    uint64_t graph_replays() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hf
