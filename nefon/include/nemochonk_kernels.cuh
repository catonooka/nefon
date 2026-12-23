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

} // namespace hf::nemochonk
