#pragma once

#include "gguf_loader.hpp"

#include <cstddef>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

namespace hf {
namespace ggml_q {

// ============================================================================
// CPU Reference Dequantization & GEMV (bit-exact GGML spec)
// ============================================================================
void dequant_row_cpu(uint32_t type, const void* src, float* dst, int K);
float vec_dot_cpu(uint32_t type, const void* w_row, const float* x, int K);

// Computes y[N] = W[N, K] @ x[K] on CPU (multi-threaded optional via callers)
void gemv_cpu(uint32_t type, const void* W, const float* x, float* y, int N, int K);

// Computes one MoE expert on CPU: y_accum[H] += weight * (down @ (silu(gate @ x) * (up @ x)))
void moe_expert_accum_cpu(
    uint32_t gate_type, const void* gate_w,
    uint32_t up_type,   const void* up_w,
    uint32_t down_type, const void* down_w,
    const float* x, float* y_accum,
    float weight, int H, int FF);

// Row-range CPU MoE kernels (single GGML type dispatch per worker slice, zero per-row switch overhead)
void moe_gate_up_silu_rows_cpu(
    uint32_t gate_type, const void* gate_w,
    uint32_t up_type,   const void* up_w,
    const float* x, float* inter_out,
    int j0, int j1, int H);

void moe_down_accum_rows_cpu(
    uint32_t down_type,
    const void* const* down_ptrs,
    const float* weights,
    const float* inter_all,
    int num_experts,
    float* y_out,
    int d0, int d1, int FF);

// ============================================================================
// GPU Kernels (AMD HIP / NVIDIA CUDA)
// ============================================================================

// Returns row byte stride for a quantized matrix with inner dimension K.
inline size_t row_bytes(uint32_t type, int K) noexcept {
    const int bs = ggml_type_block_size(type);
    const int bb = ggml_type_block_bytes(type);
    return (bs > 0 && bb > 0) ? (size_t(K / bs) * size_t(bb)) : 0;
}

// High-bandwidth M=1 GEMV: y_f32[N] = W_quant[N, K] @ x_f32[K]
// If add_to_y is true, accumulates y_f32[n] += scale * dot(...)
void launch_ggml_gemv_f32(
    uint32_t type,
    const void* W_dev,
    const float* x_f32,
    float* y_f32,
    int N, int K,
    cudaStream_t stream,
    bool add_to_y = false,
    float scale = 1.0f);

// Fused M=1 GEMV + Greedy Argmax (for LM head when full logits are not needed):
// Computes argmax_n (W_quant[n, K] @ x_f32[K]) into d_argmax_out[0] without writing/reading full logits.
// d_scratch must have at least ((N + 15) / 16) * 2 floats (e.g. reuse d_logits_).
void launch_ggml_gemv_argmax_f32(
    uint32_t type,
    const void* W_dev,
    const float* x_f32,
    float* d_scratch,
    int32_t* d_argmax_out,
    int N, int K,
    cudaStream_t stream);

// Dequantize quantized matrix W[N, K] -> BF16 [N, K] in VRAM for rocBLAS/cuBLAS Tensor Core GEMM (M > 1)
void launch_ggml_dequant_bf16(
    uint32_t type,
    const void* W_dev,
    __nv_bfloat16* dst_bf16,
    int N, int K,
    cudaStream_t stream);

// General Linear Projection Y[M, N] (FP32) = X[M, K] (FP32) @ W[N, K]^T
// - For M == 1: runs fused launch_ggml_gemv_f32 directly (zero dequant scratch).
// - For M > 1: dequantizes W in N-tiles into scratch_bf16 and calls cublasGemmEx(BF16, BF16 -> BF16/F32, COMPUTE_32F).
void launch_ggml_linear(
    uint32_t type,
    const void* W_dev,
    const float* x_f32,
    float* y_f32,
    int M, int N, int K,
    __nv_bfloat16* x_bf16_buf,      // [M, K] BF16 scratch
    __nv_bfloat16* w_bf16_scratch,  // [tile_N, K] BF16 scratch
    size_t w_bf16_scratch_elems,
    __nv_bfloat16* y_bf16_scratch,  // [M, tile_N] BF16 scratch
    cublasHandle_t cublas,
    cudaStream_t stream);

// Same as launch_ggml_linear, but when M > tile_m and W fits in w_bf16_scratch, dequantizes W ONCE
// and streams X/Y in tile_m slices (eliminates 8x redundant dense weight dequant on 4K super-chunks!).
void launch_ggml_linear_tiled_m(
    uint32_t type,
    const void* W_dev,
    const float* x_f32,
    float* y_f32,
    int M, int N, int K, int tile_m,
    __nv_bfloat16* x_bf16_buf,
    __nv_bfloat16* w_bf16_scratch,
    size_t w_bf16_scratch_elems,
    __nv_bfloat16* y_bf16_scratch,
    cublasHandle_t cublas,
    cudaStream_t stream);

void launch_f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t n, cudaStream_t stream);

// Embed lookup for M tokens from quantized token_embd.weight [vocab, H] -> out_f32 [M, H]
void launch_ggml_embed_lookup(
    uint32_t type,
    const void* embd_dev,
    const int32_t* d_token_ids,
    float* out_f32,
    int M, int H,
    cudaStream_t stream);

// Fused M=1 MoE Gate+Up+SiLU across `num_active` experts (all residing in VRAM at d_gate_ptrs/d_up_ptrs):
//   inter_f32[e, j] = silu(dot(gate_ptrs[e][j], x)) * dot(up_ptrs[e][j], x)
// If `d_num_active != nullptr`, reads actual active count from device memory (with grid Y = num_active max).
void launch_ggml_moe_gate_up_silu_m1(
    uint32_t gate_type,
    uint32_t up_type,
    const void* const* d_gate_ptrs, // [num_active] device pointers
    const void* const* d_up_ptrs,   // [num_active] device pointers
    const float* x_f32,             // [H]
    float* inter_f32,               // [num_active, FF]
    int num_active, int H, int FF,
    cudaStream_t stream,
    const int32_t* d_num_active = nullptr);

// Fused M=1 MoE Down+Weighted-Sum across `num_active` experts:
//   y_out[row] = (add_to_y ? y_out[row] : 0) + sum_{e=0}^{num_active-1} weights[e] * dot(down_ptrs[e][row], inter[e])
// If `d_num_active != nullptr`, reads actual active count from device memory.
void launch_ggml_moe_down_accum_m1(
    uint32_t down_type,
    const void* const* d_down_ptrs, // [num_active] device pointers
    const float* d_weights,         // [num_active]
    const float* inter_f32,         // [num_active, FF]
    float* y_out_f32,               // [H]
    int num_active, int H, int FF,
    bool add_to_y,
    cudaStream_t stream,
    const int32_t* d_num_active = nullptr);

// Batched M>1 MoE expert GEMM for one active expert on `cnt` tokens (indexed by d_tok_idx[0..cnt-1]):
// Uses w_bf16_scratch for dequant + cublasGemmEx, then accumulates weighted down output into y_out_f32[tok_idx[t], :]
void launch_ggml_moe_expert_multi_m(
    uint32_t gate_type, const void* gate_dev,
    uint32_t up_type,   const void* up_dev,
    uint32_t down_type, const void* down_dev,
    const float* x_f32,             // [M, H]
    float* y_out_f32,               // [M, H] (accumulated +=)
    const int32_t* d_tok_idx,       // [cnt]
    const float* d_tok_weight,      // [cnt]
    int cnt, int H, int FF,
    __nv_bfloat16* scratch_bf16,    // needs >= max(cnt*H + H*FF + cnt*FF*2) BF16
    float* scratch_f32,             // needs >= cnt * FF + cnt * H floats
    cublasHandle_t cublas,
    cudaStream_t stream);

// Batched M>1 direct-quant MoE across many (expert, token) pairs in 2 total GPU launches!
//   Kernel 1: computes inter_f32[p, FF] = silu(gate_p @ x[pair_tok[p]]) * (up_p @ x[pair_tok[p]])
//   Kernel 2: for each token m in [0..M-1], sums tok_w[j] * (down_j @ inter_f32[tok_pair[j]]) into y_out_f32[m, :]
void launch_ggml_moe_batched_gate_up_silu(
    uint32_t gate_type, uint32_t up_type,
    const void* const* d_pair_gate_ptrs, // [num_pairs]
    const void* const* d_pair_up_ptrs,   // [num_pairs]
    const int32_t* d_pair_tok,           // [num_pairs]
    const float* x_f32,                  // [M, H]
    float* inter_f32,                    // [num_pairs, FF]
    int num_pairs, int H, int FF,
    cudaStream_t stream);

void launch_ggml_moe_batched_down_accum(
    uint32_t down_type,
    const void* const* d_tok_down_ptrs,  // [num_pairs] grouped by token m
    const int32_t* d_tok_pair_idx,       // [num_pairs] index into inter_f32
    const float* d_tok_weights,          // [num_pairs]
    const int32_t* d_tok_offsets,        // [M + 1] CSR offsets per token
    const float* inter_f32,              // [num_pairs, FF]
    float* y_out_f32,                    // [M, H] (accumulated +=)
    int M, int H, int FF,
    cudaStream_t stream);

// Expert-grouped multi-token (TILE_T=8) direct-quant MoE:
// Reads each expert's gate/up/down weights ONCE per tile of up to 8 tokens (up to 8x less GDDR6 traffic!).
// Each tile t in [0..num_tiles-1] owns expert (tile_gate[t], tile_up[t], tile_down[t]) and
// `tile_cnt[t]` (1..8) pairs starting at `tile_pair_off[t]` in `d_pair_tok` / `d_pair_w` / `inter_f32`.
void launch_ggml_moe_grouped_gate_up_silu(
    uint32_t gate_type, uint32_t up_type,
    const void* const* d_tile_gate_ptrs, // [num_tiles]
    const void* const* d_tile_up_ptrs,   // [num_tiles]
    const int32_t* d_tile_pair_off,      // [num_tiles]
    const int32_t* d_tile_cnt,           // [num_tiles] (1..8)
    const int32_t* d_pair_tok,           // [total_pairs]
    const float* x_f32,                  // [M, H]
    float* inter_f32,                    // [total_pairs, FF]
    int num_tiles, int H, int FF,
    cudaStream_t stream);

void launch_ggml_moe_grouped_down_accum(
    uint32_t down_type,
    const void* const* d_tile_down_ptrs, // [num_tiles]
    const int32_t* d_tile_pair_off,      // [num_tiles]
    const int32_t* d_tile_cnt,           // [num_tiles] (1..8)
    const int32_t* d_pair_tok,           // [total_pairs]
    const float* d_pair_w,               // [total_pairs]
    const float* inter_f32,              // [total_pairs, FF]
    float* y_out_f32,                    // [M, H] (accumulated via atomicAdd!)
    int num_tiles, int H, int FF,
    cudaStream_t stream);

// Wave-Batched BF16 Tensor Core (WMMA) MoE for B experts (B <= 12, total_pairs <= 2048):
// Batch-dequantizes all B experts in 1 GPU launch per matrix (gate/up/down), executes back-to-back
// BF16 WMMA cublasGemmEx across all B experts, fused silu_mul, and 1 atomic scatter_add!
void launch_ggml_moe_batched_wmma(
    uint32_t gate_type, uint32_t up_type, uint32_t down_type,
    const void* const* d_gate_ptrs, // [B] device pointers
    const void* const* d_up_ptrs,   // [B] device pointers
    const void* const* d_down_ptrs, // [B] device pointers
    const int* h_pair_off,          // [B] host pair offsets
    const int* h_cnt,               // [B] host token counts per expert
    int B, int total_pairs,
    const int32_t* d_pair_tok,      // [total_pairs]
    const float* d_pair_w,          // [total_pairs]
    const float* x_f32,             // [M, H]
    float* y_out_f32,               // [M, H] (accumulated via atomicAdd!)
    int H, int FF,
    __nv_bfloat16* scratch_bf16,    // 64 MiB (32M BF16) scratch
    cublasHandle_t cublas,
    cudaStream_t stream);

// Fused Dequant-in-LDS Grouped BF16 WMMA MoE (gfx1100 RDNA3):
// Runs ALL `num_exps` experts in 2 total GPU launches (Gate+Up+SiLU -> inter_bf16, Down+atomicAdd -> y_out_f32)
// with ZERO hipblasGemmEx calls, ZERO BF16 weight scratch, and 100% CU saturation across all experts!
bool has_fused_moe_wmma();
void launch_ggml_moe_fused_wmma(
    uint32_t gate_type, uint32_t up_type, uint32_t down_type,
    const void* const* d_gate_ptrs, // [num_exps]
    const void* const* d_up_ptrs,   // [num_exps]
    const void* const* d_down_ptrs, // [num_exps]
    const int32_t* d_pair_off,      // [num_exps]
    const int32_t* d_cnt,           // [num_exps]
    int num_exps,
    const int32_t* d_pair_tok,      // [total_pairs]
    const float* d_pair_w,          // [total_pairs]
    const __nv_bfloat16* x_bf16,    // [M, H] pre-converted ONCE per layer
    __nv_bfloat16* inter_bf16,      // [total_pairs, FF] scratch
    float* y_out_f32,               // [M, H] (accumulated via atomicAdd!)
    int H, int FF,
    cudaStream_t stream);

// Fused M=1 single-expert Gate+Up+SiLU (for dense Shared Expert: avoids 3 launches + intermediate buffer)
void launch_ggml_gate_up_silu_single_m1(
    uint32_t gate_type, const void* gate_dev,
    uint32_t up_type,   const void* up_dev,
    const float* x_f32, float* inter_f32,
    int H, int FF, cudaStream_t stream);

// Fused M=1 Shared Expert Down + Sigmoid(logit) * out -> y_out (replaces gemv + shexp_gated_add!)
void launch_ggml_shexp_down_gated_m1(
    uint32_t down_type, const void* down_dev,
    const float* inter_f32, const float* d_shexp_logit,
    float* y_out_f32, int H, int FF, bool add_to_y, cudaStream_t stream);

// ============================================================================
// NemoChonk 2-Matrix ReluClamp(16)^2 MoE Kernels (up + down only, no gate)
//   nemochonk_relu_clamp_sqr(z) = max(16.0f * tanhf(z * 0.0625f), 0.0f)^2
// ============================================================================

// M=1 MoE Up + ReluClamp(16)^2 across up to K_active experts:
//   d_inter[e * FF + r] = nemochonk_relu_clamp_sqr(dot(up[e][r, :], d_x))
// If d_num_active != nullptr, early-exits when e >= *d_num_active.
void launch_ggml_moe_up_relu2_m1(
    uint32_t up_type,
    const void* const* d_up_ptrs,
    const float* d_x,
    float* d_inter,
    int K_active, int FF, int D_in,
    cudaStream_t stream,
    const int32_t* d_num_active = nullptr);

// M=1 MoE Down + Weighted Sum across up to K_active experts:
//   d_out[d] = (accum_into_out ? d_out[d] : 0) + sum_{e=0}^{n_act-1} d_weights[e] * dot(down[e][d, :], d_inter[e, :])
// If d_num_active != nullptr, uses n_act = *d_num_active (clamped to K_active).
void launch_ggml_moe_down_weighted_m1(
    uint32_t down_type,
    const void* const* d_down_ptrs,
    const float* d_inter,
    const float* d_weights,
    float* d_out,
    int K_active, int D_out, int FF,
    bool accum_into_out,
    cudaStream_t stream,
    const int32_t* d_num_active = nullptr);

// Prefill M>1 path for a single 2-matrix ReluClamp(16)^2 expert on `num_toks` tokens:
//   dequant up -> BF16 -> cuBLAS GEMM -> ReluClamp(16)^2 -> dequant down -> cuBLAS GEMM
//   -> scatter-add weighted by d_tok_weights into d_out_all[d_tok_indices[i]].
// (Uses direct-quant FP32 fast path when num_toks <= 8, matching launch_ggml_moe_expert_multi_m.)
void launch_ggml_moe_expert_multi_m_relu2(
    uint32_t up_type, const void* d_up,
    uint32_t down_type, const void* d_down,
    const float* d_x_all, float* d_out_all,
    const int32_t* d_tok_indices, const float* d_tok_weights,
    int num_toks, int D, int FF,
    __nv_bfloat16* d_bf16_scratch, float* d_f32_scratch,
    cublasHandle_t cublas, cudaStream_t stream);

} // namespace ggml_q
} // namespace hf
