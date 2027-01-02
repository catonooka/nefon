#include "nemochonk_kernels.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace hf::nemochonk {
namespace {

constexpr int kBlock = 256;

// Reduce one float across a 256-thread block. The final value is visible in
// shared[0] to every thread after the last barrier. A shared-memory tree is
// deliberately used here instead of warp shuffles: all threads execute the
// same barriers, including for tails where D is not a multiple of kBlock.
__device__ inline float block_sum(float value, float* shared) {
    const int tid = threadIdx.x;
    shared[tid] = value;
    __syncthreads();
    for (int offset = kBlock / 2; offset > 0; offset >>= 1) {
        if (tid < offset) shared[tid] += shared[tid + offset];
        __syncthreads();
    }
    return shared[0];
}

__global__ void hc_init_kernel(
    const float* __restrict__ embed, float* __restrict__ streams,
    int S, int H, int64_t total) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * kBlock + threadIdx.x;
    if (idx >= total) return;
    const int64_t mh = static_cast<int64_t>(H) * S;
    const int64_t m = idx / mh;
    const int64_t rem = idx - m * mh;
    const int64_t h = rem % H;
    streams[idx] = embed[m * H + h];
}

__global__ void hc_read_rmsnorm_kernel(
    const float* __restrict__ streams, const float* __restrict__ read_w,
    const float* __restrict__ norm_w, float* __restrict__ out,
    int S, int H, float eps) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float red[kBlock];
    __shared__ float inv_std;

    float local_sq = 0.0f;
    for (int h = tid; h < H; h += kBlock) {
        float sum = 0.0f;
        for (int s = 0; s < S; ++s) {
            sum += read_w[s] * streams[(static_cast<int64_t>(m) * S + s) * H + h];
        }
        local_sq += sum * sum;
    }
    const float total_sq = block_sum(local_sq, red);
    if (tid == 0) inv_std = rsqrtf(total_sq / static_cast<float>(H) + eps);
    __syncthreads();

    for (int h = tid; h < H; h += kBlock) {
        float sum = 0.0f;
        for (int s = 0; s < S; ++s) {
            sum += read_w[s] * streams[(static_cast<int64_t>(m) * S + s) * H + h];
        }
        out[static_cast<int64_t>(m) * H + h] = sum * inv_std * norm_w[h];
    }
}

__global__ void hc_write_mix_kernel(
    float* __restrict__ streams, const float* __restrict__ mix_w,
    const float* __restrict__ write_w, const float* __restrict__ update,
    int S, int H) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    extern __shared__ float old_tile[]; // [kBlock][S]

    // Process one h-tile at a time. All threads execute both barriers even
    // when H is not a multiple of the block size, and old values cannot be
    // overwritten by the next tile before every thread has consumed them.
    for (int h0 = 0; h0 < H; h0 += kBlock) {
        const int h = h0 + tid;
        if (h < H) {
            for (int s = 0; s < S; ++s) {
                old_tile[tid * S + s] = streams[(static_cast<int64_t>(m) * S + s) * H + h];
            }
        }
        __syncthreads();
        if (h < H) {
            const float u = update[static_cast<int64_t>(m) * H + h];
            for (int s_out = 0; s_out < S; ++s_out) {
                float sum = 0.0f;
                for (int s_in = 0; s_in < S; ++s_in) {
                    sum += mix_w[s_out * S + s_in] * old_tile[tid * S + s_in];
                }
                streams[(static_cast<int64_t>(m) * S + s_out) * H + h] =
                    sum + write_w[s_out] * u;
            }
        }
        __syncthreads();
    }
}

__global__ void relu_clamp_sqr_kernel(float* x, int64_t n, float limit) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * kBlock + threadIdx.x;
    if (idx >= n) return;
    const double c = static_cast<double>(limit) *
                     tanh(static_cast<double>(x[idx]) / static_cast<double>(limit));
    const double r = c > 0.0 ? c : 0.0;
    x[idx] = static_cast<float>(r * r);
}

__global__ void layernorm_kernel(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ b, float* __restrict__ out,
    int D, float eps) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = x + static_cast<int64_t>(m) * D;
    float* out_row = out + static_cast<int64_t>(m) * D;
    __shared__ float red[kBlock];
    __shared__ float mean_shared;
    __shared__ float inv_std_shared;

    float local_sum = 0.0f;
    for (int d = tid; d < D; d += kBlock) local_sum += row[d];
    const float total = block_sum(local_sum, red);
    if (tid == 0) mean_shared = total / static_cast<float>(D);
    __syncthreads();
    const float mean = mean_shared;

    float local_var = 0.0f;
    for (int d = tid; d < D; d += kBlock) {
        const float centered = row[d] - mean;
        local_var += centered * centered;
    }
    const float total_var = block_sum(local_var, red);
    if (tid == 0) inv_std_shared = rsqrtf(total_var / static_cast<float>(D) + eps);
    __syncthreads();
    const float inv_std = inv_std_shared;

    for (int d = tid; d < D; d += kBlock) {
        out_row[d] = (row[d] - mean) * inv_std * w[d] + b[d];
    }
}

__global__ void rmsnorm_kernel(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ out, int D, float eps) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = x + static_cast<int64_t>(m) * D;
    float* out_row = out + static_cast<int64_t>(m) * D;
    __shared__ float red[kBlock];
    __shared__ float inv_std_shared;

    float local_sq = 0.0f;
    for (int d = tid; d < D; d += kBlock) local_sq += row[d] * row[d];
    const float total_sq = block_sum(local_sq, red);
    if (tid == 0) inv_std_shared = rsqrtf(total_sq / static_cast<float>(D) + eps);
    __syncthreads();
    const float inv_std = inv_std_shared;

    for (int d = tid; d < D; d += kBlock) {
        out_row[d] = row[d] * inv_std * w[d];
    }
}

__global__ void vec_add_kernel(float* dst, const float* src, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * kBlock + threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
}

inline int blocks_for(int64_t n) {
    return static_cast<int>((n + kBlock - 1) / kBlock);
}

} // namespace

void launch_hc_init_streams(
    const float* d_embed, float* d_streams, int M, int S, int H, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(M) * S * H;
    if (total <= 0) return;
    hc_init_kernel<<<blocks_for(total), kBlock, 0, stream>>>(d_embed, d_streams, S, H, total);
}

void launch_hc_read_rmsnorm(
    const float* d_streams, const float* d_read_w, const float* d_norm_w,
    float* d_out, int M, int S, int H, float eps, cudaStream_t stream) {
    if (M <= 0 || H <= 0) return;
    hc_read_rmsnorm_kernel<<<M, kBlock, 0, stream>>>(
        d_streams, d_read_w, d_norm_w, d_out, S, H, eps);
}

void launch_hc_write_mix(
    float* d_streams, const float* d_mix_w, const float* d_write_w,
    const float* d_update, int M, int S, int H, cudaStream_t stream) {
    if (M <= 0 || H <= 0) return;
    const size_t shared_bytes = static_cast<size_t>(kBlock) * S * sizeof(float);
    hc_write_mix_kernel<<<M, kBlock, shared_bytes, stream>>>(
        d_streams, d_mix_w, d_write_w, d_update, S, H);
}

void launch_relu_clamp_sqr_inplace(
    float* d_x, int64_t n, float limit, cudaStream_t stream) {
    if (n <= 0) return;
    relu_clamp_sqr_kernel<<<blocks_for(n), kBlock, 0, stream>>>(d_x, n, limit);
}

void launch_layernorm_f32(
    const float* d_x, const float* d_w, const float* d_b,
    float* d_out, int M, int D, float eps, cudaStream_t stream) {
    if (M <= 0 || D <= 0) return;
    layernorm_kernel<<<M, kBlock, 0, stream>>>(d_x, d_w, d_b, d_out, D, eps);
}

void launch_rmsnorm_f32(
    const float* d_x, const float* d_w, float* d_out,
    int M, int D, float eps, cudaStream_t stream) {
    if (M <= 0 || D <= 0) return;
    rmsnorm_kernel<<<M, kBlock, 0, stream>>>(d_x, d_w, d_out, D, eps);
}

void launch_vec_add_inplace(
    float* d_dst, const float* d_src, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    vec_add_kernel<<<blocks_for(n), kBlock, 0, stream>>>(d_dst, d_src, n);
}

namespace {

constexpr int kGdp3Block = 128;
constexpr int kGdp3ConvBlock = 256;
// The public Task 5 signature intentionally fixes the model's value width;
// Q/K/V concatenation needs this stride to locate the V plane.
constexpr int kGdp3ValueWidth = 64;

__device__ __forceinline__ float gdp3_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float gdp3_softplus(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

// All 128 threads participate, including zero-padded tails. The final
// barrier makes red[0] visible to every thread before it is reused.
__device__ __forceinline__ float gdp3_reduce_128(float value, float* red) {
    const int tid = threadIdx.x;
    red[tid] = value;
    __syncthreads();
    for (int offset = kGdp3Block / 2; offset > 0; offset >>= 1) {
        if (tid < offset) red[tid] += red[tid + offset];
        __syncthreads();
    }
    return red[0];
}

__global__ void gdp3_conv1d_silu_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ w,
    float* __restrict__ state, float* __restrict__ mixed,
    int M, int C_q, int C_k, int C_v, int K_conv,
    float* __restrict__ hist, int max_hist_steps) {
    const int C = C_q + C_k + C_v;
    const int channel = blockIdx.x * kGdp3ConvBlock + threadIdx.x;
    if (channel >= C) return;
    const int state_len = K_conv - 1;

    // Each channel owns its circular window. Iterating tokens in one thread
    // preserves the causal dependency without a separate concatenation pass.
    for (int t = 0; t < M; ++t) {
        float current;
        if (channel < C_q) {
            current = q[static_cast<int64_t>(t) * C_q + channel];
        } else if (channel < C_q + C_k) {
            current = k[static_cast<int64_t>(t) * C_k + channel - C_q];
        } else {
            current = v[static_cast<int64_t>(t) * C_v + channel - C_q - C_k];
        }

        float sum = 0.0f;
        for (int j = 0; j < state_len; ++j) {
            sum = fmaf(state[static_cast<int64_t>(j) * C + channel],
                       w[static_cast<int64_t>(channel) * K_conv + j], sum);
        }
        sum = fmaf(current, w[static_cast<int64_t>(channel) * K_conv + state_len], sum);
        mixed[static_cast<int64_t>(t) * C + channel] = gdp3_silu(sum);

        // Oldest -> newest: discard the oldest row and append current.
        for (int j = 0; j < state_len - 1; ++j) {
            state[static_cast<int64_t>(j) * C + channel] =
                state[static_cast<int64_t>(j + 1) * C + channel];
        }
        state[static_cast<int64_t>(state_len - 1) * C + channel] = current;

        if (hist != nullptr && t < max_hist_steps) {
            for (int j = 0; j < state_len; ++j) {
                hist[(static_cast<int64_t>(t) * state_len + j) * C + channel] =
                    state[static_cast<int64_t>(j) * C + channel];
            }
        }
    }
}

__global__ void gdp3_l2_norm_qk_kernel(
    float* __restrict__ mixed, int H_ssm, int S_k, int R, float eps) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int part = blockIdx.z; // 0=q, 1..R=K parts
    const int tid = threadIdx.x;
    const int C_q = H_ssm * S_k;
    const int C_k = R * H_ssm * S_k;
    const int C_v = R * H_ssm * kGdp3ValueWidth;
    const int64_t stride = static_cast<int64_t>(C_q) + C_k + C_v;
    float* row;
    if (part == 0) {
        row = mixed + static_cast<int64_t>(m) * stride + h * S_k;
    } else {
        const int r = part - 1;
        row = mixed + static_cast<int64_t>(m) * stride + C_q
            + (static_cast<int64_t>(r) * H_ssm + h) * S_k;
    }
    __shared__ float red[kGdp3Block];
    const bool active = tid < S_k;
    const float x = active ? row[tid] : 0.0f;
    // rms_norm(x, eps/S_k) followed by 1/sqrt(S_k) is
    // x / sqrt(sum(x^2) + eps).
    const float sum_sq = gdp3_reduce_128(x * x, red);
    if (active) row[tid] = x * rsqrtf(sum_sq + eps);
}

__global__ void gdp3_alpha_beta_kernel(
    const float* __restrict__ alpha_raw, const float* __restrict__ dt_bias,
    const float* __restrict__ a, const float* __restrict__ beta_raw,
    float* __restrict__ g, float* __restrict__ beta,
    int M, int H_ssm, int R, float decay_min) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * kGdp3Block + threadIdx.x;
    const int64_t g_count = static_cast<int64_t>(M) * H_ssm;
    const int64_t total = g_count * (R + 1);
    if (idx >= total) return;
    if (idx < g_count) {
        const int h = static_cast<int>(idx % H_ssm);
        float value = gdp3_softplus(alpha_raw[idx] + dt_bias[h]) * a[h];
        if (decay_min < 0.0f) value = fminf(fmaxf(value, decay_min), 0.0f);
        g[idx] = value;
    } else {
        const int64_t beta_idx = idx - g_count;
        const float x = beta_raw[beta_idx];
        beta[beta_idx] = 1.0f / (1.0f + expf(-x));
    }
}

__global__ void gdp3_recurrence_rect_kernel(
    const float* __restrict__ mixed, const float* __restrict__ g,
    const float* __restrict__ beta, float* __restrict__ state,
    float* __restrict__ out, int M, int H_ssm, int S_k, int S_v, int R,
    float* __restrict__ hist) {
    const int h = blockIdx.x;
    const int col = blockIdx.y;
    const int tid = threadIdx.x;
    const bool active = tid < S_k;
    const int64_t C_q = static_cast<int64_t>(H_ssm) * S_k;
    const int64_t C_k = static_cast<int64_t>(R) * H_ssm * S_k;
    const int64_t C_v = static_cast<int64_t>(R) * H_ssm * S_v;
    const int64_t C = C_q + C_k + C_v;
    const int64_t state_idx = (static_cast<int64_t>(h) * S_v + col) * S_k + tid;
    float s = active ? state[state_idx] : 0.0f;
    __shared__ float red[kGdp3Block];
    __shared__ float scalar;
    const float output_scale = rsqrtf(static_cast<float>(S_k));

    for (int t = 0; t < M; ++t) {
        const float* mixed_t = mixed + static_cast<int64_t>(t) * C;
        const float decay = expf(g[static_cast<int64_t>(t) * H_ssm + h]);
        s *= decay;

        for (int r = 0; r < R; ++r) {
            const int64_t k_idx = C_q
                + (static_cast<int64_t>(r) * H_ssm + h) * S_k + tid;
            const float k = active ? mixed_t[k_idx] : 0.0f;
            const float dot = gdp3_reduce_128(s * k, red);
            if (tid == 0) {
                const float v = mixed_t[C_q + C_k
                    + (static_cast<int64_t>(r) * H_ssm + h) * S_v + col];
                const float b = beta[(static_cast<int64_t>(t) * R + r) * H_ssm + h];
                scalar = b * (v - dot);
            }
            __syncthreads();
            const float e = scalar;
            s = fmaf(k, e, s);
            // Do not let the next reduction overwrite red while any thread
            // is still consuming the previous dot product.
            __syncthreads();
        }

        const float q = active ? mixed_t[h * S_k + tid] : 0.0f;
        const float dot = gdp3_reduce_128(s * q, red);
        if (tid == 0) {
            out[(static_cast<int64_t>(t) * H_ssm + h) * S_v + col] =
                dot * output_scale;
        }
        __syncthreads();
        if (hist != nullptr && active) {
            hist[((static_cast<int64_t>(t) * H_ssm + h) * S_v + col) * S_k + tid] = s;
        }
    }
    if (active) state[state_idx] = s;
}

__global__ void gdp3_gate_rmsnorm_kernel(
    const float* __restrict__ out, const float* __restrict__ gate_raw,
    const float* __restrict__ ssm_norm, float* __restrict__ y,
    int H_ssm, int S_v, float eps) {
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int64_t offset = (static_cast<int64_t>(m) * H_ssm + h) * S_v;
    __shared__ float red[kGdp3Block];
    __shared__ float tmp[kGdp3Block];
    const bool active = tid < S_v;
    const float value = active ? out[offset + tid] * gdp3_silu(gate_raw[offset + tid]) : 0.0f;
    tmp[tid] = value;
    const float sum_sq = gdp3_reduce_128(value * value, red);
    const float inv_std = rsqrtf(sum_sq / static_cast<float>(S_v) + eps);
    if (active) {
        y[offset + tid] = tmp[tid] * inv_std * ssm_norm[static_cast<int64_t>(h) * S_v + tid];
    }
}

} // namespace

void launch_gdp3_conv1d_silu(
    const float* d_q, const float* d_k, const float* d_v,
    const float* d_conv_w, float* d_conv_state, float* d_mixed,
    int M, int C_q, int C_k, int C_v, int K_conv,
    float* d_conv_hist, int max_hist_steps, cudaStream_t stream) {
    if (M <= 0 || C_q <= 0 || C_k <= 0 || C_v <= 0 || K_conv < 2) return;
    const int C = C_q + C_k + C_v;
    const int blocks = (C + kGdp3ConvBlock - 1) / kGdp3ConvBlock;
    gdp3_conv1d_silu_kernel<<<blocks, kGdp3ConvBlock, 0, stream>>>(
        d_q, d_k, d_v, d_conv_w, d_conv_state, d_mixed,
        M, C_q, C_k, C_v, K_conv, d_conv_hist, max_hist_steps);
}

void launch_gdp3_l2_norm_qk(
    float* d_mixed, int M, int H_ssm, int S_k, int R, float eps,
    cudaStream_t stream) {
    if (M <= 0 || H_ssm <= 0 || S_k <= 0 || S_k > kGdp3Block || R <= 0) return;
    const dim3 grid(H_ssm, M, R + 1);
    gdp3_l2_norm_qk_kernel<<<grid, kGdp3Block, 0, stream>>>(
        d_mixed, H_ssm, S_k, R, eps);
}

void launch_gdp3_alpha_beta_prep(
    const float* d_alpha_raw, const float* d_dt_bias, const float* d_a,
    const float* d_beta_raw, float* d_g, float* d_beta,
    int M, int H_ssm, int R, float decay_min, cudaStream_t stream) {
    if (M <= 0 || H_ssm <= 0 || R <= 0) return;
    const int64_t total = static_cast<int64_t>(M) * H_ssm * (R + 1);
    const int blocks = static_cast<int>((total + kGdp3Block - 1) / kGdp3Block);
    gdp3_alpha_beta_kernel<<<blocks, kGdp3Block, 0, stream>>>(
        d_alpha_raw, d_dt_bias, d_a, d_beta_raw, d_g, d_beta,
        M, H_ssm, R, decay_min);
}

void launch_gdp3_recurrence_rect(
    const float* d_mixed, const float* d_g, const float* d_beta,
    float* d_state, float* d_out, int M, int H_ssm, int S_k, int S_v, int R,
    float* d_state_hist, cudaStream_t stream) {
    if (M <= 0 || H_ssm <= 0 || S_k <= 0 || S_k > kGdp3Block ||
        S_v <= 0 || R <= 0) return;
    const dim3 grid(H_ssm, S_v);
    gdp3_recurrence_rect_kernel<<<grid, kGdp3Block, 0, stream>>>(
        d_mixed, d_g, d_beta, d_state, d_out, M, H_ssm, S_k, S_v, R, d_state_hist);
}

void launch_gdp3_gate_rmsnorm(
    const float* d_out, const float* d_gate_raw, const float* d_ssm_norm,
    float* d_y, int M, int H_ssm, int S_v, float eps, cudaStream_t stream) {
    if (M <= 0 || H_ssm <= 0 || S_v <= 0 || S_v > kGdp3Block) return;
    const dim3 grid(M, H_ssm);
    gdp3_gate_rmsnorm_kernel<<<grid, kGdp3Block, 0, stream>>>(
        d_out, d_gate_raw, d_ssm_norm, d_y, H_ssm, S_v, eps);
}

void launch_gdp3_rollback(
    float* d_state, const float* d_state_hist,
    float* d_conv_state, const float* d_conv_hist, int accept_idx,
    size_t state_floats, size_t conv_floats, cudaStream_t stream) {
    if (d_state == nullptr || d_state_hist == nullptr ||
        d_conv_state == nullptr || d_conv_hist == nullptr) return;
    const int64_t state_offset = static_cast<int64_t>(accept_idx) * static_cast<int64_t>(state_floats);
    const int64_t conv_offset = static_cast<int64_t>(accept_idx) * static_cast<int64_t>(conv_floats);
    cudaMemcpyAsync(d_state, d_state_hist + state_offset,
                    state_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(d_conv_state, d_conv_hist + conv_offset,
                    conv_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream);
}

} // namespace hf::nemochonk
