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

} // namespace hf::nemochonk
