#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "nemochonk_config.hpp"

namespace hf {
namespace nemochonk {

// Synthetic/GGUF-independent description of one two-matrix MoE layer. `up` and
// `down` are arrays of host pointers, one per expert. Up is [FF, D_latent],
// Down is [H, FF]; both use the GGML row layout accepted by ggml_quants.cuh.
// Router tensors are optional for callers that supply top-k directly, but are
// required by begin_layer_async(). Router weight is [E, shortcut_size].
struct NemoChonkMoeLayer {
    int ff = 0;
    uint32_t up_type = 0;
    uint32_t down_type = 0;
    const void* const* up = nullptr;       // [E] host expert pointers
    const void* const* down = nullptr;     // [E] host expert pointers

    int shortcut_size = 0;                 // router input width; usually D_latent
    const float* router_weight = nullptr;  // [E, shortcut_size], host FP32
    const float* router_bias = nullptr;    // [E], host FP32; null means zero
    const float* exp_probs_b = nullptr;    // [E], host FP32; null means zero
    bool router_bias_on_logits = false;
    bool mmap_backed = false;              // true when up/down point into file-backed GGUF mmap (enables per-layer MADV_DONTNEED)
};

enum class NemoChonkMoePoolMode {
    Auto,          // resident when the complete pool fits, otherwise InGraph cache
    Resident,      // Path C: every (layer, expert) is copied into the VRAM arena
    InGraphCache,  // Path A/B: zero-copy host slab + in-graph VRAM banks
    Legacy,        // Path D: synchronous host LRU + explicit staging copies
};

struct NemoChonkMoeCacheStats {
    bool enabled = false;
    int num_slots = 0;
    double vram_mib = 0.0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    double hit_rate = 0.0;
    uint64_t bytes_fetched = 0;
    int fill_ctas = 4;
    // Number of lookups served from a device-resident expert (resident pool or
    // cache hit). Kept separate from `hits` for health/end-point compatibility.
    uint64_t vram_hits = 0;
};

// Exact top-k router used by NemoChonk. logits = W @ shortcut, probs = sigmoid
// (logits), selection score = (router_bias_on_logits ? logits : probs) + b.
// Selected weights are probs / max(sum_selected_probs, 6.103515625e-5) * scale.
// E <= 512, K <= 16; ties are resolved by the lower expert id.
void launch_nemochonk_router(
    const float* d_router_weight,
    const float* d_router_bias,
    const float* d_exp_probs_b,
    const float* d_shortcut,
    int32_t* d_topk_ids,
    float* d_topk_weights,
    int M, int shortcut_size, int E, int K,
    bool router_bias_on_logits,
    float expert_weights_scale,
    cudaStream_t stream);

// Owns device metadata and the VRAM banks backed by the caller-provided arena.
// The arena itself is never freed by the pool. All hot M=1 paths are graph
// capturable; prefill and legacy paths may synchronize the CPU.
class NemoChonkMoePool {
public:
    NemoChonkMoePool() = default;
    ~NemoChonkMoePool();
    NemoChonkMoePool(const NemoChonkMoePool&) = delete;
    NemoChonkMoePool& operator=(const NemoChonkMoePool&) = delete;

    void init(const NemoChonkConfig& cfg,
              const std::vector<NemoChonkMoeLayer>& layers,
              void* vram_base, size_t vram_bytes,
              NemoChonkMoePoolMode mode = NemoChonkMoePoolMode::Auto,
              int num_slots = 0, int fill_ctas = 4);
    void release();

    // Direct top-k decode entry point. ids/weights must remain valid until the
    // corresponding finish call; for graph capture they must be graph-static.
    void begin_decode_m1(int moe_layer, const int32_t* d_ids,
                         const float* d_weights, cudaStream_t stream);
    void finish_decode_m1(int moe_layer, const float* d_latent,
                          float* d_routed_out, bool add_to_y,
                          cudaStream_t stream);

    // Router + overlap entry points. M=1..8 uses Path A/C; M>8 with a cache uses
    // Path B (stream_prefill_layer + launch_ggml_moe_expert_multi_m_relu2).
    void begin_layer_async(int moe_layer, const float* d_shortcut, int M,
                           cudaStream_t compute_stream);
    // Tiled prefill routing: routes M_sub tokens at token offset m_offset into
    // layer's pending top-k buffers without requiring a full [M, H] shortcut buffer.
    void route_slice(int moe_layer, const float* d_shortcut_slice,
                     int m_offset, int M_sub, cudaStream_t compute_stream);
    void finish_layer(int moe_layer, const float* d_latent,
                      float* d_routed_out, int M,
                      __nv_bfloat16* d_bf16_scratch, float* d_f32_scratch,
                      cublasHandle_t cublas, cudaStream_t compute_stream,
                      bool add_to_y = true);

    // Borrow/return prefill slots around a multi-layer Path B prefill chunk.
    // finish_layer(M>1) auto-borrows if not already active; calling begin/reset
    // once per chunk avoids redundant per-layer directory invalidation.
    void begin_prefill_borrow(cudaStream_t stream);
    void reset_directory_after_prefill(cudaStream_t stream);

    // Opt-in GPU-side tail-only cache-steered routing (PSR).
    // OFF by default (0 overhead). Protects top [0, protect_top) experts
    // unconditionally; substitutes cold tail misses with resident experts
    // within relative threshold `tau` (0..0.95) and renormalizes weights.
    void set_psr(bool enabled, float tau = 0.35f, int protect_top = 4);

    // Blocking health/test only. Never call from a capture/replay hot path.
    NemoChonkMoeCacheStats stats();
    void sync_all(cudaStream_t compute_stream);

    NemoChonkMoePoolMode mode() const;
    int num_slots() const;

private:
    struct State;
    State* state_ = nullptr;
};

}  // namespace nemochonk
}  // namespace hf
