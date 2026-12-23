#pragma once

// NemoChonk Hyper-Connections, activation, normalization and vector kernels.
// All launches are asynchronous on the caller-provided stream and allocate no
// device memory, so they can be captured into a CUDA Graph.

#include <cstdint>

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

} // namespace hf::nemochonk
