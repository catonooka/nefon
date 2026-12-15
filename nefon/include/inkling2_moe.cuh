#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace hf {
namespace inkling2 {

// NVFP4 MoE layer descriptors (layers 0..19, weight_block_shape = [1, 16]).
struct Nvfp4ExpertsView {
    const uint8_t* w13_weight;          // [E, 2*inter, H/2] packed E2M1
    const uint8_t* w13_scale;           // [E, 2*inter, H/16] E4M3FN
    const float*   w13_amax;            // [E] or [1] FP32
    float          w13_outer_denom;     // scalar FP32 (e.g. 2688.0)
    bool           w13_amax_per_expert; // true if w13_amax has E elements, false if scalar

    const uint8_t* w2_weight;           // [E, H, inter/2] packed E2M1
    const uint8_t* w2_scale;            // [E, H, inter/16] E4M3FN
    const float*   w2_amax;             // [E] or [1] FP32
    float          w2_outer_denom;      // scalar FP32
    bool           w2_amax_per_expert;
};

// MXFP8 MoE layer descriptors (layers 20..23, weight_block_shape = [32, 32]).
struct Mxfp8ExpertsView {
    const uint8_t* w13_weight;          // [E, 2*inter, H] E4M3FN
    const uint8_t* w13_scale;           // [E, (2*inter)/32, H/32] UE8M0

    const uint8_t* w2_weight;           // [E, H, inter] E4M3FN
    const uint8_t* w2_scale;            // [E, H/32, inter/32] UE8M0
};

// BF16 MoE layer descriptors (e.g. GGUF layers 20..23).
struct Bf16ExpertsView {
    const __nv_bfloat16* w13_weight;    // [E, 2*inter, H] BF16
    const __nv_bfloat16* w2_weight;     // [E, H, inter] BF16
};

// Per-row INT8 MoE layer descriptors (quantized on load from BF16 -> 2x smaller & faster).
struct Int8ExpertsView {
    const int8_t* w13_weight;           // [E, 2*inter, H] INT8
    const float*  w13_scale;            // [E, 2*inter] FP32
    const int8_t* w2_weight;            // [E, H, inter] INT8
    const float*  w2_scale;             // [E, H] FP32
};

// Group-32 symmetric Q4_0 MoE layer descriptors (nibble - 8 in [-7..+7], BF16 scale per 32 elems).
struct Q4ExpertsView {
    const uint8_t*       w13_weight;    // [E, 2*inter, H/2] packed Q4
    const __nv_bfloat16* w13_scale;     // [E, 2*inter, H/32] BF16
    const uint8_t*       w2_weight;     // [E, H, inter/2] packed Q4
    const __nv_bfloat16* w2_scale;      // [E, H, inter/32] BF16
};

// Native EXL3 (mul1 codebook, 4-bpw or 6-bpw) MoE layer descriptors (zero re-quantization loss).
struct Exl3ExpertsView {
    const uint16_t* gate_trellis = nullptr; // [E, H/16, inter/16, 16*bits]
    const half*     gate_suh     = nullptr; // [E, H]
    const half*     gate_svh     = nullptr; // [E, inter]
    const uint16_t* up_trellis   = nullptr; // [E, H/16, inter/16, 16*bits]
    const half*     up_suh       = nullptr; // [E, H]
    const half*     up_svh       = nullptr; // [E, inter]
    const uint16_t* down_trellis = nullptr; // [E, inter/16, H/16, 16*bits]
    const half*     down_suh     = nullptr; // [E, inter]
    const half*     down_svh     = nullptr; // [E, H]
    int             bits         = 4;       // 4 or 6
};

// Optional pre-allocated scratch for expert-grouped batched prefill (T > 1).
struct MoePrefillScratch {
    int32_t* expert_counts  = nullptr; // [num_experts]
    int32_t* expert_offsets = nullptr; // [num_experts + 1]
    int32_t* sorted_pairs   = nullptr; // [max_tokens * top_k] (packed: (token << 4) | k_slot)
    float*   out_f32        = nullptr; // [max_tokens * hidden_size]
    __nv_bfloat16* w2_partial = nullptr; // optional [max_tokens * top_k * hidden_size] lock-free w2 output
    size_t   out_f32_bytes  = 0;       // byte capacity of out_f32 (0 = unknown/legacy caller)
};

// Execute full Sparse MoE forward (w13 + softcapped SwiGLU -> inter_buf -> w2 weighted sum):
//   x:           [T, H] BF16
//   top_k_idx:   [T, top_k] int32
//   top_k_w:     [T, top_k] FP32
//   inter_buf:   [T, top_k, inter] BF16 scratch
//   out:         [T, H] BF16
void launch_moe_nvfp4_bf16(
    const __nv_bfloat16* x,
    const int32_t* top_k_idx,
    const float* top_k_w,
    const Nvfp4ExpertsView& experts,
    __nv_bfloat16* inter_buf,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_softcap,
    float up_softcap,
    cudaStream_t stream,
    const MoePrefillScratch* prefill_scratch = nullptr,
    int num_experts = 128);

void launch_moe_mxfp8_bf16(
    const __nv_bfloat16* x,
    const int32_t* top_k_idx,
    const float* top_k_w,
    const Mxfp8ExpertsView& experts,
    __nv_bfloat16* inter_buf,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_softcap,
    float up_softcap,
    cudaStream_t stream);

void launch_moe_bf16(
    const __nv_bfloat16* x,
    const int32_t* top_k_idx,
    const float* top_k_w,
    const Bf16ExpertsView& experts,
    __nv_bfloat16* inter_buf,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_softcap,
    float up_softcap,
    cudaStream_t stream,
    const MoePrefillScratch* prefill_scratch = nullptr,
    int num_experts = 128);

void launch_moe_int8_bf16(
    const __nv_bfloat16* x,
    const int32_t* top_k_idx,
    const float* top_k_w,
    const Int8ExpertsView& experts,
    __nv_bfloat16* inter_buf,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_softcap,
    float up_softcap,
    cudaStream_t stream,
    const MoePrefillScratch* prefill_scratch = nullptr,
    int num_experts = 128);

void launch_moe_q4_bf16(
    const __nv_bfloat16* x,
    const int32_t* top_k_idx,
    const float* top_k_w,
    const Q4ExpertsView& experts,
    __nv_bfloat16* inter_buf,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_softcap,
    float up_softcap,
    cudaStream_t stream,
    const MoePrefillScratch* prefill_scratch = nullptr,
    int num_experts = 128);

void launch_moe_exl3_bf16(
    const __nv_bfloat16* x,
    const int32_t* top_k_idx,
    const float* top_k_w,
    const Exl3ExpertsView& experts,
    __nv_bfloat16* inter_buf,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    int inter_size,
    int top_k,
    float gate_softcap,
    float up_softcap,
    cudaStream_t stream,
    const MoePrefillScratch* prefill_scratch = nullptr,
    int num_experts = 128,
    const float* sconv_w = nullptr,
    float* sconv_state = nullptr,
    const float* residual_f32 = nullptr,
    float* out_hidden_f32 = nullptr);

} // namespace inkling2
} // namespace hf
