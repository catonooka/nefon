#pragma once

// NemoChonk Hyper-Connections, activation, normalization and vector kernels.
// All launches are asynchronous on the caller-provided stream and allocate no
// device memory, so they can be captured into a CUDA Graph.

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace hf::nemochonk {

// streams layout: [M, S, H], contiguous per stream.
void launch_hc_init_streams(
    const float* d_embed, float* d_streams, int M, int S, int H, cudaStream_t stream);

// Fused weighted stream sum and RMSNorm. One block handles one token.
void launch_hc_read_rmsnorm(
    const float* d_streams, const float* d_read_w, const float* d_norm_w,
    float* d_out, int M, int S, int H, float eps, cudaStream_t stream);

// In-place [M, S, H] update:
// new[s_out] = sum_s_in mix[s_out * S + s_in] * old[s_in]
//              + write_w[s_out] * update[m, h].
void launch_hc_write_mix(
    float* d_streams, const float* d_mix_w, const float* d_write_w,
    const float* d_update, int M, int S, int H, cudaStream_t stream);

void launch_relu_clamp_sqr_inplace(
    float* d_x, int64_t n, float limit, cudaStream_t stream);

void launch_layernorm_f32(
    const float* d_x, const float* d_w, const float* d_b,
    float* d_out, int M, int D, float eps, cudaStream_t stream);

void launch_rmsnorm_f32(
    const float* d_x, const float* d_w, float* d_out,
    int M, int D, float eps, cudaStream_t stream);

void launch_vec_add_inplace(
    float* d_dst, const float* d_src, int64_t n, cudaStream_t stream);

// Native rectangular GDP3 step. Q/K/V are concatenated on the fly as
// [M, C_q + C_k + C_v]. Conv state and history use [state_len, C], with
// history slot t containing the state after token t. Recurrence state and
// its history use [head, col, row], with history slot t after token t.
void launch_gdp3_conv1d_silu(
    const float* d_q, const float* d_k, const float* d_v,
    const float* d_conv_w, float* d_conv_state, float* d_mixed,
    int M, int C_q, int C_k, int C_v, int K_conv,
    float* d_conv_hist, int max_hist_steps, cudaStream_t stream);

void launch_gdp3_l2_norm_qk(
    float* d_mixed, int M, int H_ssm, int S_k, int R, float eps,
    cudaStream_t stream);

void launch_gdp3_alpha_beta_prep(
    const float* d_alpha_raw, const float* d_dt_bias, const float* d_a,
    const float* d_beta_raw, float* d_g, float* d_beta,
    int M, int H_ssm, int R, float decay_min, cudaStream_t stream);

void launch_gdp3_recurrence_rect(
    const float* d_mixed, const float* d_g, const float* d_beta,
    float* d_state, float* d_out, int M, int H_ssm, int S_k, int S_v, int R,
    float* d_state_hist, cudaStream_t stream);

void launch_gdp3_gate_rmsnorm(
    const float* d_out, const float* d_gate_raw, const float* d_ssm_norm,
    float* d_y, int M, int H_ssm, int S_v, float eps, cudaStream_t stream);

// Restore a token-indexed post-token snapshot. accept_idx=-1 addresses the
// pre-verify snapshot immediately before history slot zero.
void launch_gdp3_rollback(
    float* d_state, const float* d_state_hist,
    float* d_conv_state, const float* d_conv_hist, int accept_idx,
    size_t state_floats, size_t conv_floats, cudaStream_t stream);

// NemoChonk NoPE multi-query attention and Lightning Indexer.
// INT8 rows contain 256 signed codes followed by one FP32 row scale.
// KVarN uses the existing 128-token packed tile layout; the remaining tail is
// staged as two BF16 tiles and compacted asynchronously by the append launch.
enum class NemoChonkKvMode { INT8, KVARN_K4V4, KVARN_K4V2 };

struct NemoChonkKvCache {
    void* k = nullptr;                 // INT8 [capacity, D + 1] rows
    void* v = nullptr;                 // INT8 [capacity, D + 1] rows
    uint8_t* packed = nullptr;         // KVarN packed full tiles
    __nv_bfloat16* tail_k = nullptr;   // two staged BF16 K tiles
    __nv_bfloat16* tail_v = nullptr;   // two staged BF16 V tiles
    float* rot_scratch = nullptr;      // two [128, D] FP32 rotation workspaces
    int32_t* state = nullptr;          // number of compacted KVarN tiles
    int capacity_tokens = 0;
    int staging_tiles = 2;
};

void launch_mqa_append_kv(
    const float* d_k, const float* d_v, NemoChonkKvCache cache,
    int M, int D, NemoChonkKvMode mode, int past_len, cudaStream_t stream);
void launch_mqa_append_kv(
    const float* d_k, const float* d_v, NemoChonkKvCache cache,
    int M, int D, NemoChonkKvMode mode, const int32_t* d_past_len, cudaStream_t stream);

void launch_mqa_nope_attend(
    const float* d_q, float* d_out, NemoChonkKvCache cache, const int32_t* d_topk_idx,
    int M, int N_q, int D, int top_k, NemoChonkKvMode mode,
    int past_len, cudaStream_t stream);
void launch_mqa_nope_attend(
    const float* d_q, float* d_out, NemoChonkKvCache cache, const int32_t* d_topk_idx,
    int M, int N_q, int D, int top_k, NemoChonkKvMode mode,
    const int32_t* d_past_len, cudaStream_t stream);

void launch_indexer_write_k(
    const float* d_k_idx_f32, __half* d_k_cache,
    int M, int past_len, int D_idx, cudaStream_t stream);
void launch_indexer_write_k(
    const float* d_k_idx_f32, __half* d_k_cache,
    int M, const int32_t* d_past_len, int D_idx, cudaStream_t stream);

void launch_indexer_score_and_topk(
    const float* d_q_idx, const float* d_w_idx, const __half* d_k_cache,
    int32_t* d_topk_idx, float* d_scores,
    int M, int past_len, int D_idx, int H_idx, int top_k, cudaStream_t stream);
void launch_indexer_score_and_topk(
    const float* d_q_idx, const float* d_w_idx, const __half* d_k_cache,
    int32_t* d_topk_idx, float* d_scores,
    int M, const int32_t* d_past_len, int D_idx, int H_idx, int top_k, cudaStream_t stream);

void launch_mqa_advance_past_len(int32_t* d_past_len, int M, cudaStream_t stream);

} // namespace hf::nemochonk
