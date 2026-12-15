#pragma once

#include "arena_allocator.cuh"
#include "inkling2_config.hpp"
#include "inkling2_moe.cuh"
#include "model_weights.cuh"
#include "safetensors_loader.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <vector>

namespace hf {
namespace inkling2 {

struct Int8Matrix {
    int8_t* w     = nullptr; // [N, K] INT8
    float*  scale = nullptr; // [N] FP32 per-row scale
};

struct MessageGateWeights {
    __nv_bfloat16* down_weight   = nullptr; // [gate_rank, 2 * H] BF16
    __nv_bfloat16* forget_weight = nullptr; // [H, gate_rank] BF16
    __nv_bfloat16* gain_weight   = nullptr; // [H, gate_rank] BF16
    Int8Matrix     down_i8{};               // [gate_rank, 2 * H] per-row INT8 decode shadow
    Int8Matrix     forget_i8{};             // [H, gate_rank] per-row INT8 decode shadow
    Int8Matrix     gain_i8{};               // [H, gate_rank] per-row INT8 decode shadow
};

struct Q4Matrix {
    uint8_t*       w     = nullptr; // [N, K/2] packed symmetric Q4_0 (nibble - 8 in [-7..+7])
    __nv_bfloat16* scale = nullptr; // [N, K/32] BF16 per-32-element group scale
};

enum class ExpertFormat : uint8_t {
    NVFP4 = 0,
    MXFP8 = 1,
    BF16  = 2,
    INT8  = 3,
    Q4    = 4,
    EXL3  = 5,
};

struct PhysicalLayerWeights {
    int layer_idx = 0;
    bool is_global = false;
    bool is_loop_core = false;
    ExpertFormat expert_format = ExpertFormat::NVFP4;

    // Block attention residual queries (FP32)
    // Sliding: [1, H], Global: [3, H] (layer 0 has null attn_query)
    float* attn_res_query = nullptr;
    float* mlp_res_query  = nullptr; // [1, H]

    // Input norms (BF16)
    __nv_bfloat16* attn_norm    = nullptr; // sliding layers [H]
    __nv_bfloat16* q_input_norm = nullptr; // global layers [H]
    __nv_bfloat16* k_input_norm = nullptr; // global layers [H]
    __nv_bfloat16* v_input_norm = nullptr; // global layers [H]
    __nv_bfloat16* mlp_norm     = nullptr; // [H]

    // Attention projections (BF16 + optional per-row INT8 shadows for M=1..8 decode)
    __nv_bfloat16* wq             = nullptr; // [H_q * D, H]
    __nv_bfloat16* wk             = nullptr; // [H_kv * D, H]
    __nv_bfloat16* wv             = nullptr; // [H_kv * D, H]
    __nv_bfloat16* wo             = nullptr; // [H, H_q * D]
    __nv_bfloat16* gate_attn      = nullptr; // [H_q * D, H]
    Int8Matrix wq_i8{};
    Int8Matrix wk_i8{};
    Int8Matrix wv_i8{};
    Int8Matrix wo_i8{};
    Int8Matrix gate_attn_i8{};
    Q4Matrix   wq_q4{};
    Q4Matrix   wk_q4{};
    Q4Matrix   wv_q4{};
    Q4Matrix   wo_q4{};
    Q4Matrix   gate_attn_q4{};
    Exl3Linear wq_exl3{};
    Exl3Linear wk_exl3{};
    Exl3Linear wv_exl3{};
    Exl3Linear wo_exl3{};
    Exl3Linear gate_attn_exl3{};
    __nv_bfloat16* sink_proj      = nullptr; // [H_q, H]
    __nv_bfloat16* wr_du          = nullptr; // [H_q * d_rel, H]
    __nv_bfloat16* rel_proj       = nullptr; // [d_rel, rel_extent]
    __nv_bfloat16* q_l2_scale     = nullptr; // [H_q, D]
    __nv_bfloat16* rel_l2_scale   = nullptr; // [H_q, d_rel]

    // Short convolutions (FP32 static weights, BF16 dynamic projections)
    float* k_sconv_static         = nullptr; // sliding: [H_kv*D, 4]; global: [4, H_kv*D]
    __nv_bfloat16* k_sconv_proj   = nullptr; // global only: [H_kv * 4, H]
    float* v_sconv_static         = nullptr; // sliding: [H_kv*D, 4]; global: [4, H_kv*D]
    __nv_bfloat16* v_sconv_proj   = nullptr; // global only: [H_kv * 4, H]
    float* attn_sconv_weight      = nullptr; // [H, 4]
    float* mlp_sconv_weight       = nullptr; // [H, 4]

    // Loop core message gates (layers 6..17 only)
    MessageGateWeights ctrl_q;
    MessageGateWeights ctrl_k;
    MessageGateWeights ctrl_v;
    MessageGateWeights ctrl_mlp;

    // Sparse MoE router (FP32)
    float* router_weight = nullptr; // [E, H]
    __nv_bfloat16* router_weight_bf16 = nullptr; // [E, H] BF16 for prefill Tensor Core GEMM
    float* router_bias   = nullptr; // [E]

    // Sparse MoE experts (NVFP4, MXFP8, BF16, INT8, Q4, or EXL3)
    Nvfp4ExpertsView nvfp4_experts{};
    Mxfp8ExpertsView mxfp8_experts{};
    Bf16ExpertsView  bf16_experts{};
    Int8ExpertsView  int8_experts{};
    Q4ExpertsView    q4_experts{};
    Exl3ExpertsView  exl3_experts{};
};

struct Inkling2Weights {
    Inkling2Config cfg;

    __nv_bfloat16* embed_weight = nullptr; // [vocab_size, H]
    __nv_bfloat16* embed_norm   = nullptr; // [H]
    float* final_res_query      = nullptr; // [H]
    __nv_bfloat16* final_norm   = nullptr; // [H]
    __nv_bfloat16* unembed      = nullptr; // [unpadded_vocab_size, H] (nullable if quantized)
    Int8Matrix     unembed_i8{};           // [unpadded_vocab_size, H] per-row INT8
    Q4Matrix       unembed_q4{};           // [unpadded_vocab_size, H] group-32 Q4_0 (3.55x faster decode)
    Exl3Linear     unembed_exl3{};         // [H -> unpadded_vocab_size] native EXL3 (mul1 4/6-bpw)

    bool has_exl3_linears() const {
        if (unembed_exl3.trellis != nullptr) return true;
        for (const auto& l : layers) {
            if (l.wq_exl3.trellis || l.wk_exl3.trellis || l.wv_exl3.trellis ||
                l.wo_exl3.trellis || l.gate_attn_exl3.trellis) return true;
        }
        return false;
    }

    // Cross-pass message queries for loop layers [loop_num_layers, 4, H] FP32
    // Ordered as (q, k, v, mlp) per loop layer idx in [0..12).
    float* cross_pass_queries   = nullptr;

    std::vector<PhysicalLayerWeights> layers; // size = num_hidden_layers (24)

    // Load all text LLM weights from a safetensors directory OR a .gguf file into `arena`.
    void load(const std::string& model_path, StaticGpuArena& arena, cudaStream_t stream = nullptr);
    void load_gguf(const std::string& gguf_path, StaticGpuArena& arena, cudaStream_t stream = nullptr);
};

} // namespace inkling2
} // namespace hf
