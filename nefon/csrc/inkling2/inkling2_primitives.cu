#include "inkling2_kernels.cuh"
#include <cmath>
#include <cfloat>
#include <type_traits>

namespace hf {
namespace inkling2 {

namespace {

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
    return __float2bfloat16(v);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

template <int BLOCK_THREADS>
__device__ __forceinline__ float block_sum(float v, float* smem) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = (lane < NUM_WARPS) ? smem[lane] : 0.0f;
        total = warp_sum(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    const float result = smem[0];
    __syncthreads();
    return result;
}

// ---------------------------------------------------------------------------
// 1. Weighted RMSNorm (BF16 -> BF16 and F32 -> BF16)
// ---------------------------------------------------------------------------
template <typename InT, int BLOCK_THREADS>
__global__ void rmsnorm_kernel(
    const InT* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int hidden_size,
    float eps)
{
    __shared__ float smem[BLOCK_THREADS / 32];
    const int row = blockIdx.x;
    const InT* x_row = x + (size_t)row * hidden_size;
    __nv_bfloat16* out_row = out + (size_t)row * hidden_size;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
        float v;
        if constexpr (std::is_same_v<InT, __nv_bfloat16>) {
            v = bf16_to_f32(x_row[i]);
        } else {
            v = x_row[i];
        }
        sq += v * v;
    }
    const float sum_sq = block_sum<BLOCK_THREADS>(sq, smem);
    const float inv_rms = rsqrtf(sum_sq / float(hidden_size) + eps);

    for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
        float v;
        if constexpr (std::is_same_v<InT, __nv_bfloat16>) {
            v = bf16_to_f32(x_row[i]);
        } else {
            v = x_row[i];
        }
        const float w = bf16_to_f32(weight[i]);
        out_row[i] = f32_to_bf16(v * inv_rms * w);
    }
}

// ---------------------------------------------------------------------------
// 2. Unweighted RMSNorm (per head / row)
// ---------------------------------------------------------------------------
template <int BLOCK_THREADS>
__global__ void unweighted_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int row_dim,
    float eps)
{
    __shared__ float smem[BLOCK_THREADS / 32];
    const int row = blockIdx.x;
    const __nv_bfloat16* x_row = x + (size_t)row * row_dim;
    __nv_bfloat16* out_row = out + (size_t)row * row_dim;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < row_dim; i += BLOCK_THREADS) {
        float v = bf16_to_f32(x_row[i]);
        sq += v * v;
    }
    const float sum_sq = block_sum<BLOCK_THREADS>(sq, smem);
    const float inv_rms = rsqrtf(sum_sq / float(row_dim) + eps);

    for (int i = threadIdx.x; i < row_dim; i += BLOCK_THREADS) {
        out_row[i] = f32_to_bf16(bf16_to_f32(x_row[i]) * inv_rms);
    }
}

// ---------------------------------------------------------------------------
// 3. L2Clip / ScaledL2Clip / LogScaledL2Clip per head
// ---------------------------------------------------------------------------
template <int BLOCK_THREADS>
__global__ void l2_clip_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int num_heads,
    int head_dim,
    float threshold,
    bool log_scaling,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    float log_alpha,
    float log_n_floor)
{
    __shared__ float smem[BLOCK_THREADS / 32];
    const int row = blockIdx.x; // token * num_heads + head
    const int token = row / num_heads;
    const int head = row % num_heads;
    const int base_pos = d_pos ? *d_pos : start_pos;
    const __nv_bfloat16* x_row = x + (size_t)row * head_dim;
    __nv_bfloat16* out_row = out + (size_t)row * head_dim;
    const __nv_bfloat16* s_row = scale ? (scale + (size_t)head * head_dim) : nullptr;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += BLOCK_THREADS) {
        float v = bf16_to_f32(x_row[d]);
        if (s_row) v *= bf16_to_f32(s_row[d]);
        sq += v * v;
    }
    const float norm = sqrtf(block_sum<BLOCK_THREADS>(sq, smem));
    float clip_factor = threshold / (norm + 1e-6f);
    if (clip_factor > 1.0f) clip_factor = 1.0f;

    float tau = 1.0f;
    if (log_scaling) {
        const float ratio = float(base_pos + token + 1) / log_n_floor;
        if (ratio > 1.0f) {
            tau = 1.0f + log_alpha * logf(ratio);
        }
    }

    for (int d = threadIdx.x; d < head_dim; d += BLOCK_THREADS) {
        float v = bf16_to_f32(x_row[d]);
        if (s_row) v *= bf16_to_f32(s_row[d]);
        // Match PyTorch: clip -> bf16 -> log_scale -> bf16
        float clipped = bf16_to_f32(f32_to_bf16(v * clip_factor));
        out_row[d] = f32_to_bf16(clipped * tau);
    }
}

// ---------------------------------------------------------------------------
// 4. Static Short Convolution (K = 4, residual scaled by 1 / sqrt(5))
// ---------------------------------------------------------------------------
__global__ void sconv_static_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ state,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ hist_out,
    int num_tokens,
    int channels)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    const float w0 = weight[c * 4 + 0]; // lag 3 (oldest)
    const float w1 = weight[c * 4 + 1]; // lag 2
    const float w2 = weight[c * 4 + 2]; // lag 1
    const float w3 = weight[c * 4 + 3]; // lag 0 (current)

    float s0 = state[c * 3 + 0]; // t - 3
    float s1 = state[c * 3 + 1]; // t - 2
    float s2 = state[c * 3 + 2]; // t - 1

    constexpr float INV_SQRT5 = 0.44721359549995793928f;

    for (int t = 0; t < num_tokens; ++t) {
        const float cur = bf16_to_f32(x[(size_t)t * channels + c]);
        if (hist_out) hist_out[(size_t)t * channels + c] = cur;
        const float conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        out[(size_t)t * channels + c] = f32_to_bf16((conv + cur) * INV_SQRT5);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }

    state[c * 3 + 0] = s0;
    state[c * 3 + 1] = s1;
    state[c * 3 + 2] = s2;
}

// ---------------------------------------------------------------------------
// 5. Dynamic Short Convolution (K = 4, residual scaled by 1 / 3)
// ---------------------------------------------------------------------------
__global__ void sconv_dynamic_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ static_w,
    const __nv_bfloat16* __restrict__ dyn_w,
    float* __restrict__ state,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ hist_out,
    int num_tokens,
    int num_heads,
    int head_dim)
{
    const int channels = num_heads * head_dim;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int h = c / head_dim;

    // static_w: [4, C], lag 0 = current token
    const float sw0 = static_w[0 * channels + c];
    const float sw1 = static_w[1 * channels + c];
    const float sw2 = static_w[2 * channels + c];
    const float sw3 = static_w[3 * channels + c];

    float s0 = state[c * 3 + 0]; // t - 3 (lag 3)
    float s1 = state[c * 3 + 1]; // t - 2 (lag 2)
    float s2 = state[c * 3 + 2]; // t - 1 (lag 1)

    constexpr float INV_3 = 1.0f / 3.0f;

    for (int t = 0; t < num_tokens; ++t) {
        const float cur = bf16_to_f32(x[(size_t)t * channels + c]);
        if (hist_out) hist_out[(size_t)t * channels + c] = cur;
        const __nv_bfloat16* dw = dyn_w + ((size_t)t * num_heads + h) * 4;
        const float d0 = bf16_to_f32(dw[0]); // lag 0
        const float d1 = bf16_to_f32(dw[1]); // lag 1
        const float d2 = bf16_to_f32(dw[2]); // lag 2
        const float d3 = bf16_to_f32(dw[3]); // lag 3

        const float conv = (sw0 + d0) * cur +
                           (sw1 + d1) * s2  +
                           (sw2 + d2) * s1  +
                           (sw3 + d3) * s0;
        out[(size_t)t * channels + c] = f32_to_bf16((conv + cur) * INV_3);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }

    state[c * 3 + 0] = s0;
    state[c * 3 + 1] = s1;
    state[c * 3 + 2] = s2;
}

// Parallel prefill ShortConv (T >= 16, x != out, hist_out == nullptr):
// 100% parallel across all (c, t) pairs, followed by 2 us state update.
__global__ void __launch_bounds__(256) sconv_static_parallel_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ state,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int channels)
{
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= channels || t >= num_tokens) return;

    const float w0 = weight[c * 4 + 0];
    const float w1 = weight[c * 4 + 1];
    const float w2 = weight[c * 4 + 2];
    const float w3 = weight[c * 4 + 3];

    const float cur = bf16_to_f32(x[(size_t)t * channels + c]);
    const float s2 = (t >= 1) ? bf16_to_f32(x[(size_t)(t - 1) * channels + c]) : state[c * 3 + 2];
    const float s1 = (t >= 2) ? bf16_to_f32(x[(size_t)(t - 2) * channels + c]) : state[c * 3 + (t + 1)];
    const float s0 = (t >= 3) ? bf16_to_f32(x[(size_t)(t - 3) * channels + c]) : state[c * 3 + t];

    constexpr float INV_SQRT5 = 0.44721359549995793928f;
    const float conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
    out[(size_t)t * channels + c] = f32_to_bf16((conv + cur) * INV_SQRT5);
}

__global__ void __launch_bounds__(256) sconv_dynamic_parallel_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ static_w,
    const __nv_bfloat16* __restrict__ dyn_w,
    const float* __restrict__ state,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int num_heads,
    int head_dim)
{
    const int channels = num_heads * head_dim;
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= channels || t >= num_tokens) return;
    const int h = c / head_dim;

    const float sw0 = static_w[0 * channels + c];
    const float sw1 = static_w[1 * channels + c];
    const float sw2 = static_w[2 * channels + c];
    const float sw3 = static_w[3 * channels + c];

    const __nv_bfloat16* dw = dyn_w + ((size_t)t * num_heads + h) * 4;
    const float cur = bf16_to_f32(x[(size_t)t * channels + c]);
    const float s2 = (t >= 1) ? bf16_to_f32(x[(size_t)(t - 1) * channels + c]) : state[c * 3 + 2];
    const float s1 = (t >= 2) ? bf16_to_f32(x[(size_t)(t - 2) * channels + c]) : state[c * 3 + (t + 1)];
    const float s0 = (t >= 3) ? bf16_to_f32(x[(size_t)(t - 3) * channels + c]) : state[c * 3 + t];

    constexpr float INV_3 = 1.0f / 3.0f;
    const float conv = (sw0 + bf16_to_f32(dw[0])) * cur +
                       (sw1 + bf16_to_f32(dw[1])) * s2  +
                       (sw2 + bf16_to_f32(dw[2])) * s1  +
                       (sw3 + bf16_to_f32(dw[3])) * s0;
    out[(size_t)t * channels + c] = f32_to_bf16((conv + cur) * INV_3);
}

__global__ void __launch_bounds__(256) sconv_update_state_kernel(
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ state,
    int num_tokens,
    int channels)
{
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= channels) return;
    // num_tokens >= 3 guaranteed by caller
    state[c * 3 + 0] = bf16_to_f32(x[(size_t)(num_tokens - 3) * channels + c]);
    state[c * 3 + 1] = bf16_to_f32(x[(size_t)(num_tokens - 2) * channels + c]);
    state[c * 3 + 2] = bf16_to_f32(x[(size_t)(num_tokens - 1) * channels + c]);
}

__global__ void sconv_commit_state_kernel(
    const float* __restrict__ pre_state,
    const float* __restrict__ hist,
    float* __restrict__ state_out,
    int channels,
    int num_accepted)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    // Stream is [pre_state[0], pre_state[1], pre_state[2], hist[0], ..., hist[num_accepted - 1]]
    // Final 3 elements are at indices (num_accepted), (num_accepted + 1), (num_accepted + 2)
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int idx = num_accepted + k;
        state_out[c * 3 + k] = (idx < 3) ? pre_state[c * 3 + idx]
                                         : hist[static_cast<size_t>(idx - 3) * channels + c];
    }
}

// ---------------------------------------------------------------------------
// 6. Block Attention Residual (num_blocks <= 6, num_queries <= 4)
// ---------------------------------------------------------------------------
template <int BLOCK_THREADS>
__global__ void block_attn_res_f32_kernel(
    const float* __restrict__ block_states, // [num_blocks, T, H]
    const float* __restrict__ partial,      // [T, H]
    const float* __restrict__ queries,      // [num_queries, H]
    float* __restrict__ out,                // [num_queries, T, H]
    int num_blocks,
    int num_tokens,
    int hidden_size,
    int num_queries,
    float eps)
{
    constexpr int MAX_S = 8; // num_blocks + 1 <= 8
    constexpr int MAX_Q = 4; // num_queries <= 4
    __shared__ float smem[BLOCK_THREADS / 32];
    __shared__ float inv_rms_s[MAX_S];
    __shared__ float weights_qs[MAX_Q][MAX_S];

    const int t = blockIdx.x;
    const int num_states = num_blocks + 1;

    // Pass 1 (fused): compute inv_rms and dot(query[q], state[s]) in ONE read of block_states
    const float scale = rsqrtf(float(hidden_size));
    const bool vec4 = ((hidden_size & 3) == 0);
    const int h4 = hidden_size >> 2;
    for (int s = 0; s < num_states; ++s) {
        const float* src = (s < num_blocks)
            ? (block_states + ((size_t)s * num_tokens + t) * hidden_size)
            : (partial + (size_t)t * hidden_size);
        float sq = 0.0f;
        float dots[MAX_Q];
#pragma unroll
        for (int q = 0; q < MAX_Q; ++q) dots[q] = 0.0f;

        if (vec4) {
            const float4* src4 = reinterpret_cast<const float4*>(src);
            for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
                const float4 v = src4[i];
                sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
                for (int q = 0; q < MAX_Q; ++q) {
                    if (q < num_queries) {
                        const float4 qv = reinterpret_cast<const float4*>(queries + (size_t)q * hidden_size)[i];
                        dots[q] += qv.x * v.x + qv.y * v.y + qv.z * v.z + qv.w * v.w;
                    }
                }
            }
        } else {
            for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
                const float v = src[i];
                sq += v * v;
#pragma unroll
                for (int q = 0; q < MAX_Q; ++q) {
                    if (q < num_queries) {
                        dots[q] += queries[(size_t)q * hidden_size + i] * v;
                    }
                }
            }
        }
        const float sum_sq = block_sum<BLOCK_THREADS>(sq, smem);
        const float ir = rsqrtf(sum_sq / float(hidden_size) + eps);
        if (threadIdx.x == 0) inv_rms_s[s] = ir;
#pragma unroll
        for (int q = 0; q < MAX_Q; ++q) {
            if (q < num_queries) {
                const float total = block_sum<BLOCK_THREADS>(dots[q], smem);
                if (threadIdx.x == 0) {
                    weights_qs[q][s] = total * ir * scale;
                }
            }
        }
        __syncthreads();
    }

    // Softmax over s for each query q
    if (threadIdx.x == 0) {
        for (int q = 0; q < num_queries; ++q) {
            float m = -FLT_MAX;
            for (int s = 0; s < num_states; ++s) {
                if (weights_qs[q][s] > m) m = weights_qs[q][s];
            }
            float denom = 0.0f;
            for (int s = 0; s < num_states; ++s) {
                weights_qs[q][s] = expf(weights_qs[q][s] - m);
                denom += weights_qs[q][s];
            }
            const float inv_denom = 1.0f / denom;
            for (int s = 0; s < num_states; ++s) {
                weights_qs[q][s] *= inv_denom;
            }
        }
    }
    __syncthreads();

    // Pass 2: weighted sum of normalized states -> out[q, t, i]
    if (vec4) {
        for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
            float4 acc[MAX_Q];
#pragma unroll
            for (int q = 0; q < MAX_Q; ++q) acc[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            for (int s = 0; s < num_states; ++s) {
                const float* src = (s < num_blocks)
                    ? (block_states + ((size_t)s * num_tokens + t) * hidden_size)
                    : (partial + (size_t)t * hidden_size);
                const float4 v = reinterpret_cast<const float4*>(src)[i];
                const float ir = inv_rms_s[s];
                const float vx = v.x * ir, vy = v.y * ir, vz = v.z * ir, vw = v.w * ir;
#pragma unroll
                for (int q = 0; q < MAX_Q; ++q) {
                    if (q < num_queries) {
                        const float w = weights_qs[q][s];
                        acc[q].x += w * vx;
                        acc[q].y += w * vy;
                        acc[q].z += w * vz;
                        acc[q].w += w * vw;
                    }
                }
            }
#pragma unroll
            for (int q = 0; q < MAX_Q; ++q) {
                if (q < num_queries) {
                    reinterpret_cast<float4*>(out + ((size_t)q * num_tokens + t) * hidden_size)[i] = acc[q];
                }
            }
        }
    } else {
        for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
            float acc[MAX_Q];
#pragma unroll
            for (int q = 0; q < MAX_Q; ++q) acc[q] = 0.0f;

            for (int s = 0; s < num_states; ++s) {
                const float* src = (s < num_blocks)
                    ? (block_states + ((size_t)s * num_tokens + t) * hidden_size)
                    : (partial + (size_t)t * hidden_size);
                const float val = src[i] * inv_rms_s[s];
#pragma unroll
                for (int q = 0; q < MAX_Q; ++q) {
                    if (q < num_queries) {
                        acc[q] += weights_qs[q][s] * val;
                    }
                }
            }
#pragma unroll
            for (int q = 0; q < MAX_Q; ++q) {
                if (q < num_queries) {
                    out[((size_t)q * num_tokens + t) * hidden_size + i] = acc[q];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7. MessageGate prep & apply
// ---------------------------------------------------------------------------
template <int BLOCK_THREADS>
__global__ void message_gate_prep_kernel(
    const float* __restrict__ h,
    const float* __restrict__ m,
    __nv_bfloat16* __restrict__ out_concat,
    int hidden_size,
    float eps)
{
    __shared__ float smem[BLOCK_THREADS / 32];
    const int t = blockIdx.x;
    const float* h_row = h + (size_t)t * hidden_size;
    const float* m_row = m + (size_t)t * hidden_size;
    __nv_bfloat16* out_row = out_concat + (size_t)t * (2 * hidden_size);

    float sq_h = 0.0f, sq_m = 0.0f;
    if ((hidden_size & 3) == 0) {
        const int h4 = hidden_size >> 2;
        const float4* h4p = reinterpret_cast<const float4*>(h_row);
        const float4* m4p = reinterpret_cast<const float4*>(m_row);
        for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
            const float4 vh = h4p[i];
            const float4 vm = m4p[i];
            sq_h += vh.x * vh.x + vh.y * vh.y + vh.z * vh.z + vh.w * vh.w;
            sq_m += vm.x * vm.x + vm.y * vm.y + vm.z * vm.z + vm.w * vm.w;
        }
        const float inv_h = rsqrtf(block_sum<BLOCK_THREADS>(sq_h, smem) / float(hidden_size) + eps);
        const float inv_m = rsqrtf(block_sum<BLOCK_THREADS>(sq_m, smem) / float(hidden_size) + eps);
        uint2* out_h = reinterpret_cast<uint2*>(out_row);
        uint2* out_m = reinterpret_cast<uint2*>(out_row + hidden_size);
        for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
            const float4 vh = h4p[i];
            const float4 vm = m4p[i];
            __nv_bfloat16 bh[4] = {
                f32_to_bf16(vh.x * inv_h), f32_to_bf16(vh.y * inv_h),
                f32_to_bf16(vh.z * inv_h), f32_to_bf16(vh.w * inv_h)
            };
            __nv_bfloat16 bm[4] = {
                f32_to_bf16(vm.x * inv_m), f32_to_bf16(vm.y * inv_m),
                f32_to_bf16(vm.z * inv_m), f32_to_bf16(vm.w * inv_m)
            };
            out_h[i] = *reinterpret_cast<const uint2*>(bh);
            out_m[i] = *reinterpret_cast<const uint2*>(bm);
        }
    } else {
        for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
            float vh = h_row[i];
            float vm = m_row[i];
            sq_h += vh * vh;
            sq_m += vm * vm;
        }
        const float inv_h = rsqrtf(block_sum<BLOCK_THREADS>(sq_h, smem) / float(hidden_size) + eps);
        const float inv_m = rsqrtf(block_sum<BLOCK_THREADS>(sq_m, smem) / float(hidden_size) + eps);

        for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
            out_row[i]               = f32_to_bf16(h_row[i] * inv_h);
            out_row[hidden_size + i] = f32_to_bf16(m_row[i] * inv_m);
        }
    }
}

__global__ void message_gate_apply_kernel(
    const float* __restrict__ h,
    const float* __restrict__ m,
    const float* __restrict__ forget_raw,
    const float* __restrict__ gain_raw,
    float* __restrict__ out,
    int num_elements)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;
    const float f = tanhf(forget_raw[idx]);
    const float g = tanhf(gain_raw[idx]);
    out[idx] = (1.0f - f) * h[idx] + g * m[idx];
}

// Fast M=1 vectorized 128-bit Wave32 GEMV (8 BF16 elements per lane per step, 0 LDS, 0 syncthreads)
template <typename OutT>
__global__ void gemv_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W,
    OutT* __restrict__ y,
    int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    const uint4* w8 = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    const int k8 = K >> 3;

    float acc = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        const uint4 xv = x8[i];
        const uint4 wv = w8[i];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc += bf16_to_f32(xp[j].x) * bf16_to_f32(wp[j].x) +
                   bf16_to_f32(xp[j].y) * bf16_to_f32(wp[j].y);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            y[row] = f32_to_bf16(acc);
        } else {
            y[row] = acc;
        }
    }
}

__global__ void gemv_f32_vec4_kernel(
    const float* __restrict__ x,
    const float* __restrict__ W,
    float* __restrict__ y,
    int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)row * K);
    const int k4 = K >> 2;

    float acc = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        const float4 xv = x4[i];
        const float4 wv = w4[i];
        acc += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Fused M=1 MessageGate second stage: each thread computes 1 output element (R=64 -> 16 float4 loads)
__global__ void message_gate_fused_m1_kernel(
    const float* __restrict__ z,
    const float* __restrict__ forget_w,
    const float* __restrict__ gain_w,
    const float* __restrict__ h,
    const float* __restrict__ m,
    float* __restrict__ out,
    int hidden_size,
    int gate_rank)
{
    extern __shared__ float s_z[];
    for (int i = threadIdx.x; i < gate_rank; i += blockDim.x) {
        s_z[i] = z[i];
    }
    __syncthreads();

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= hidden_size) return;

    const float4* z4 = reinterpret_cast<const float4*>(s_z);
    const float4* fw4 = reinterpret_cast<const float4*>(forget_w + (size_t)row * gate_rank);
    const float4* gw4 = reinterpret_cast<const float4*>(gain_w + (size_t)row * gate_rank);
    const int r4 = gate_rank >> 2;

    float f_acc = 0.0f;
    float g_acc = 0.0f;
    for (int i = 0; i < r4; ++i) {
        const float4 zv = z4[i];
        const float4 fv = fw4[i];
        const float4 gv = gw4[i];
        f_acc += zv.x * fv.x + zv.y * fv.y + zv.z * fv.z + zv.w * fv.w;
        g_acc += zv.x * gv.x + zv.y * gv.y + zv.z * gv.z + zv.w * gv.w;
    }
    out[row] = (1.0f - tanhf(f_acc)) * h[row] + tanhf(g_acc) * m[row];
}

// Small-M (2 <= M <= 8) vectorized 128-bit Wave32 BF16 GEMM:
// reads each weight row B[row, 0..K-1] ONCE from DRAM and dots against all M rows of A.
template <typename OutT>
__global__ void __launch_bounds__(128) gemm_small_m_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    OutT* __restrict__ C,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int K8 = K >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(B + (size_t)row * K);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int i = lane; i < K8; i += 32) {
        const uint4 wv = w4[i];
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
        float wf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = bf16_to_f32(wb[j]);
        for (int m = 0; m < M; ++m) {
            const uint4 xv = reinterpret_cast<const uint4*>(A + (size_t)m * K)[i];
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += wf[j] * bf16_to_f32(xb[j]);
            acc[m] += s;
        }
    }
    for (int m = 0; m < M; ++m) {
        const float v = warp_sum(acc[m]);
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, float>) {
                C[(size_t)m * N + row] = v;
            } else {
                C[(size_t)m * N + row] = f32_to_bf16(v);
            }
        }
    }
}

// Per-row INT8 vectorized 128-bit Wave32 GEMV (M=1, K % 16 == 0):
// 16 int8 weights per uint4 load -> 2x less DRAM bandwidth than BF16!
template <typename OutT>
__global__ void __launch_bounds__(128) gemv_int8_m1_vec16_kernel(
    const __nv_bfloat16* __restrict__ A,
    const int8_t* __restrict__ W_i8,
    const float* __restrict__ row_scale,
    OutT* __restrict__ C,
    int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* w16 = reinterpret_cast<const uint4*>(W_i8 + (size_t)row * K);
    const uint4* x8  = reinterpret_cast<const uint4*>(A);

    float acc = 0.0f;
    for (int i = lane; i < K16; i += 32) {
        const uint4 wv = w16[i];
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        const uint4 x0 = x8[i * 2 + 0];
        const uint4 x1 = x8[i * 2 + 1];
        const __nv_bfloat16* xb0 = reinterpret_cast<const __nv_bfloat16*>(&x0);
        const __nv_bfloat16* xb1 = reinterpret_cast<const __nv_bfloat16*>(&x1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc += float(wb[j])     * bf16_to_f32(xb0[j]);
            acc += float(wb[j + 8]) * bf16_to_f32(xb1[j]);
        }
    }
    const float v = warp_sum(acc) * row_scale[row];
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, float>) C[row] = v;
        else C[row] = f32_to_bf16(v);
    }
}

// Per-row INT8 small-M (2 <= M <= 8, K % 16 == 0): reads W_i8 row ONCE from DRAM
template <typename OutT>
__global__ void __launch_bounds__(128) gemm_small_m_int8_vec16_kernel(
    const __nv_bfloat16* __restrict__ A,
    const int8_t* __restrict__ W_i8,
    const float* __restrict__ row_scale,
    OutT* __restrict__ C,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* w16 = reinterpret_cast<const uint4*>(W_i8 + (size_t)row * K);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int i = lane; i < K16; i += 32) {
        const uint4 wv = w16[i];
        const int8_t* wb = reinterpret_cast<const int8_t*>(&wv);
        float wf[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) wf[j] = float(wb[j]);
        for (int m = 0; m < M; ++m) {
            const uint4* x8 = reinterpret_cast<const uint4*>(A + (size_t)m * K);
            const uint4 x0 = x8[i * 2 + 0];
            const uint4 x1 = x8[i * 2 + 1];
            const __nv_bfloat16* xb0 = reinterpret_cast<const __nv_bfloat16*>(&x0);
            const __nv_bfloat16* xb1 = reinterpret_cast<const __nv_bfloat16*>(&x1);
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s += wf[j]     * bf16_to_f32(xb0[j]);
                s += wf[j + 8] * bf16_to_f32(xb1[j]);
            }
            acc[m] += s;
        }
    }
    const float sc = row_scale[row];
    for (int m = 0; m < M; ++m) {
        const float v = warp_sum(acc[m]) * sc;
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, float>) C[(size_t)m * N + row] = v;
            else C[(size_t)m * N + row] = f32_to_bf16(v);
        }
    }
}

// Group-32 symmetric Q4_0 helper: dot 32 packed nibbles (uint4, nibble - 8) with 32 BF16 activations (4 x uint4)
__device__ __forceinline__ float q4_dot32_bf16(
    uint4 wv, float sc,
    uint4 x0, uint4 x1, uint4 x2, uint4 x3)
{
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
    const uint4 xs[4] = {x0, x1, x2, x3};
    float acc = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t w = words[p];
        const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xs[p]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t byte = (w >> (j * 8)) & 0xFFu;
            const float w_lo = float(int(byte & 0x0Fu) - 8);
            const float w_hi = float(int(byte >> 4) - 8);
            acc += w_lo * bf16_to_f32(xb[j * 2 + 0]) + w_hi * bf16_to_f32(xb[j * 2 + 1]);
        }
    }
    return acc * sc;
}

template <typename OutT, bool SIGMOID_MUL_INPLACE = false>
__global__ void __launch_bounds__(128) gemv_q4_m1_vec32_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W_q4,
    const __nv_bfloat16* __restrict__ blk_scale,
    OutT* __restrict__ C,
    int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int K32 = K >> 5;
    const uint4* w32 = reinterpret_cast<const uint4*>(W_q4 + (size_t)row * (K >> 1));
    const __nv_bfloat16* sc_row = blk_scale + (size_t)row * K32;
    const uint4* x8 = reinterpret_cast<const uint4*>(A);

    float acc = 0.0f;
    for (int blk = lane; blk < K32; blk += 32) {
        acc += q4_dot32_bf16(
            w32[blk], bf16_to_f32(sc_row[blk]),
            x8[blk * 4 + 0], x8[blk * 4 + 1], x8[blk * 4 + 2], x8[blk * 4 + 3]);
    }
    const float v = warp_sum(acc);
    if (lane == 0) {
        if constexpr (SIGMOID_MUL_INPLACE) {
            const float g = 1.0f / (1.0f + expf(-v));
            C[row] = f32_to_bf16(bf16_to_f32(C[row]) * g);
        } else if constexpr (std::is_same_v<OutT, float>) {
            C[row] = v;
        } else {
            C[row] = f32_to_bf16(v);
        }
    }
}

template <typename OutT, bool SIGMOID_MUL_INPLACE = false>
__global__ void __launch_bounds__(128) gemm_small_m_q4_vec32_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W_q4,
    const __nv_bfloat16* __restrict__ blk_scale,
    OutT* __restrict__ C,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int K32 = K >> 5;
    const uint4* w32 = reinterpret_cast<const uint4*>(W_q4 + (size_t)row * (K >> 1));
    const __nv_bfloat16* sc_row = blk_scale + (size_t)row * K32;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int blk = lane; blk < K32; blk += 32) {
        const uint4 wv = w32[blk];
        const float sc = bf16_to_f32(sc_row[blk]);
        for (int m = 0; m < M; ++m) {
            const uint4* x8 = reinterpret_cast<const uint4*>(A + (size_t)m * K);
            acc[m] += q4_dot32_bf16(
                wv, sc,
                x8[blk * 4 + 0], x8[blk * 4 + 1], x8[blk * 4 + 2], x8[blk * 4 + 3]);
        }
    }
    for (int m = 0; m < M; ++m) {
        const float v = warp_sum(acc[m]);
        if (lane == 0) {
            if constexpr (SIGMOID_MUL_INPLACE) {
                const float g = 1.0f / (1.0f + expf(-v));
                C[(size_t)m * N + row] = f32_to_bf16(bf16_to_f32(C[(size_t)m * N + row]) * g);
            } else if constexpr (std::is_same_v<OutT, float>) {
                C[(size_t)m * N + row] = v;
            } else {
                C[(size_t)m * N + row] = f32_to_bf16(v);
            }
        }
    }
}

// Fused dual BF16 GEMM (1 <= M <= 8, K % 8 == 0): rows [0..N1-1] -> C1, [N1..N1+N2-1] -> C2
__global__ void __launch_bounds__(128) gemm_dual_bf16_small_m_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ W1,
    const __nv_bfloat16* __restrict__ W2,
    __nv_bfloat16* __restrict__ C1,
    __nv_bfloat16* __restrict__ C2,
    int M, int N1, int N2, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g_row = blockIdx.x * 4 + warp;
    if (g_row >= N1 + N2) return;

    const bool is_second = (g_row >= N1);
    const int row = is_second ? (g_row - N1) : g_row;
    const uint4* w8 = reinterpret_cast<const uint4*>((is_second ? W2 : W1) + (size_t)row * K);
    const int K8 = K >> 3;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int blk = lane; blk < K8; blk += 32) {
        const uint4 wv = w8[blk];
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
        for (int m = 0; m < M; ++m) {
            const uint4 xv = reinterpret_cast<const uint4*>(A + (size_t)m * K)[blk];
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) d += bf16_to_f32(wb[i]) * bf16_to_f32(xb[i]);
            acc[m] += d;
        }
    }
    __nv_bfloat16* dst = is_second ? C2 : C1;
    const int stride = is_second ? N2 : N1;
    for (int m = 0; m < M; ++m) {
        const float v = warp_sum(acc[m]);
        if (lane == 0) dst[(size_t)m * stride + row] = f32_to_bf16(v);
    }
}

// Fused BF16 input x FP32 weights -> FP32 output (1 <= M <= 8, K % 8 == 0)
__global__ void __launch_bounds__(128) gemm_bf16_wf32_to_f32_small_m_kernel(
    const __nv_bfloat16* __restrict__ A,
    const float* __restrict__ W,
    float* __restrict__ C,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)row * K);
    const int K8 = K >> 3;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int blk = lane; blk < K8; blk += 32) {
        const float4 wa = w4[blk * 2 + 0];
        const float4 wb = w4[blk * 2 + 1];
        for (int m = 0; m < M; ++m) {
            const uint4 xv = reinterpret_cast<const uint4*>(A + (size_t)m * K)[blk];
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
            acc[m] += wa.x * bf16_to_f32(xb[0]) + wa.y * bf16_to_f32(xb[1]) +
                      wa.z * bf16_to_f32(xb[2]) + wa.w * bf16_to_f32(xb[3]) +
                      wb.x * bf16_to_f32(xb[4]) + wb.y * bf16_to_f32(xb[5]) +
                      wb.z * bf16_to_f32(xb[6]) + wb.w * bf16_to_f32(xb[7]);
        }
    }
    for (int m = 0; m < M; ++m) {
        const float v = warp_sum(acc[m]);
        if (lane == 0) C[(size_t)m * N + row] = v;
    }
}

// ---------------------------------------------------------------------------
// 8. Elementwise helpers: gated sigmoid mul, residual add, conversions, softcap, SwiGLU
// ---------------------------------------------------------------------------
__global__ void gated_sigmoid_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ attn_out,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int num_elements)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;
    const float a = bf16_to_f32(attn_out[idx]);
    const float g = bf16_to_f32(gate[idx]);
    const float sig = 1.0f / (1.0f + expf(-g));
    out[idx] = f32_to_bf16(a * sig);
}

__global__ void add_f32_bf16_kernel(
    const float* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    float* __restrict__ out,
    int num_elements)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;
    out[idx] = a[idx] + bf16_to_f32(b[idx]);
}

__global__ void bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    int num_elements)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;
    dst[idx] = bf16_to_f32(src[idx]);
}

__global__ void f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int num_elements)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;
    dst[idx] = f32_to_bf16(src[idx]);
}

__global__ void softcap_f32_kernel(float* __restrict__ x, int num_elements, float cap, float inv_cap) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;
    x[idx] = tanhf(x[idx] * inv_cap) * cap;
}

__global__ void softcapped_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int inter_size,
    float gate_cap,
    float inv_gate_cap,
    float up_cap,
    float inv_up_cap)
{
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= inter_size) return;
    const __nv_bfloat16* row = gate_up + (size_t)t * (2 * inter_size);
    const float g = bf16_to_f32(row[i]);
    const float u = bf16_to_f32(row[inter_size + i]);
    const float g_cap = tanhf(g * inv_gate_cap) * gate_cap;
    const float g_sig = 1.0f / (1.0f + expf(-g));
    const float u_cap = tanhf(u * inv_up_cap) * up_cap;
    out[(size_t)t * inter_size + i] = f32_to_bf16(g_cap * g_sig * u_cap);
}

// ---------------------------------------------------------------------------
// 9. Top-K Router (128 experts, top-8, sigmoid + bias, route_scale)
// ---------------------------------------------------------------------------
__global__ void router_topk_f32_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_indices,
    float* __restrict__ out_weights,
    int num_experts,
    int top_k,
    float route_scale)
{
    __shared__ float s_scores[256];
    __shared__ float s_biased[256];

    const int t = blockIdx.x;
    const float* row = logits + (size_t)t * num_experts;
    for (int e = threadIdx.x; e < num_experts; e += blockDim.x) {
        const float sc = 1.0f / (1.0f + expf(-row[e]));
        s_scores[e] = sc;
        s_biased[e] = sc + (bias ? bias[e] : 0.0f);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int32_t* idx_out = out_indices + (size_t)t * top_k;
        float* w_out = out_weights + (size_t)t * top_k;
        float sum_w = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float best_val = -FLT_MAX;
            int best_e = 0;
            for (int e = 0; e < num_experts; ++e) {
                if (s_biased[e] > best_val) {
                    best_val = s_biased[e];
                    best_e = e;
                }
            }
            s_biased[best_e] = -FLT_MAX;
            idx_out[k] = best_e;
            const float w = s_scores[best_e];
            w_out[k] = w;
            sum_w += w;
        }
        const float norm = route_scale / (sum_w + 1e-20f);
        for (int k = 0; k < top_k; ++k) {
            w_out[k] *= norm;
        }
    }
}

// ---------------------------------------------------------------------------
// 10. KV Cache Write & Inkling-2 Causal Attention (SWA / Full + RelBias + Sink)
// ---------------------------------------------------------------------------
__global__ void kv_cache_write_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_new,
    const __nv_bfloat16* __restrict__ v_new,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int num_tokens,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int kv_stride,
    int cache_slots,
    bool is_ring)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = num_tokens * kv_stride;
    if (idx >= total) return;
    const int t = idx / kv_stride;
    const int rem = idx % kv_stride;
    const int pos = (d_pos ? *d_pos : start_pos) + t;
    const int slot = is_ring ? (pos % cache_slots) : pos;
    k_cache[(size_t)slot * kv_stride + rem] = k_new[idx];
    v_cache[(size_t)slot * kv_stride + rem] = v_new[idx];
}

// Per-group-32 symmetric INT8 KV cache write (head_dim == 128 -> 4 warps = 4 groups of 32).
// Grid: num_tokens * num_kv_heads, Block: 128.
__global__ void __launch_bounds__(128) kv_cache_write_int8_kernel(
    const __nv_bfloat16* __restrict__ k_new,
    const __nv_bfloat16* __restrict__ v_new,
    int8_t* __restrict__ k_cache_i8,
    int8_t* __restrict__ v_cache_i8,
    __nv_bfloat16* __restrict__ k_scale,
    __nv_bfloat16* __restrict__ v_scale,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int num_kv_heads,
    int cache_slots,
    bool is_ring)
{
    const int row = blockIdx.x;
    const int t   = row / num_kv_heads;
    const int kvh = row % num_kv_heads;
    const int grp  = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;  // 0..31
    const int d    = threadIdx.x;       // 0..127

    const int pos  = (d_pos ? *d_pos : start_pos) + t;
    const int slot = is_ring ? (pos % cache_slots) : pos;

    const size_t src_off = (size_t)row * 128 + d;
    const float kf = bf16_to_f32(k_new[src_off]);
    const float vf = bf16_to_f32(v_new[src_off]);

    const float k_amax = warp_max(fabsf(kf));
    const float v_amax = warp_max(fabsf(vf));

    const float k_sc  = (k_amax > 1e-12f) ? (k_amax * (1.0f / 127.0f)) : 1.0f;
    const float v_sc  = (v_amax > 1e-12f) ? (v_amax * (1.0f / 127.0f)) : 1.0f;
    const float k_inv = (k_amax > 1e-12f) ? (127.0f / k_amax) : 0.0f;
    const float v_inv = (v_amax > 1e-12f) ? (127.0f / v_amax) : 0.0f;

    const int kq = static_cast<int>(rintf(fminf(fmaxf(kf * k_inv, -127.0f), 127.0f)));
    const int vq = static_cast<int>(rintf(fminf(fmaxf(vf * v_inv, -127.0f), 127.0f)));

    const size_t dst_head = (size_t)slot * num_kv_heads + kvh;
    k_cache_i8[dst_head * 128 + d] = static_cast<int8_t>(kq);
    v_cache_i8[dst_head * 128 + d] = static_cast<int8_t>(vq);

    if (lane == 0) {
        k_scale[dst_head * 4 + grp] = f32_to_bf16(k_sc);
        v_scale[dst_head * 4 + grp] = f32_to_bf16(v_sc);
    }
}

// 256 threads (8 Wave32 warps) per (token, q_head), head_dim == 128:
// Split-K FlashDecoding across 8 warps! Each warp handles a strided slice of keys with
// ZERO LDS / ZERO __syncthreads() in the K loop, then 1 final cross-warp merge + sink.
__global__ void inkling2_attention_d128_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int cache_slots,
    int sliding_window,
    const float* __restrict__ kv_logit_bias)
{
    constexpr int NW = 8;
    __shared__ float s_m[NW];
    __shared__ float s_l[NW];
    __shared__ float s_a[NW][128];

    const int t = blockIdx.y;
    const int qh = blockIdx.x;
    const int warp = threadIdx.x >> 5;   // 0..7
    const int lane = threadIdx.x & 31;   // 0..31 -> dims [lane*4 .. lane*4 + 3]
    const int gqa = num_q_heads / num_kv_heads;
    const int kvh = qh / gqa;
    const int kv_stride_u2 = num_kv_heads * 32;

    const uint2* q_u2 = reinterpret_cast<const uint2*>(q + ((size_t)t * num_q_heads + qh) * 128);
    const uint2 qv = q_u2[lane];
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
    const float q0 = bf16_to_f32(qp[0].x);
    const float q1 = bf16_to_f32(qp[0].y);
    const float q2 = bf16_to_f32(qp[1].x);
    const float q3 = bf16_to_f32(qp[1].y);

    const uint2* k_base = reinterpret_cast<const uint2*>(k_cache);
    const uint2* v_base = reinterpret_cast<const uint2*>(v_cache);
    const __nv_bfloat16* rel_row = rel_logits + ((size_t)t * num_q_heads + qh) * rel_extent;

    const int pos_q = (d_pos ? *d_pos : start_pos) + t;
    const int k_start = (sliding_window > 0 && pos_q >= sliding_window)
        ? (pos_q - sliding_window + 1)
        : 0;
    const int k_end = pos_q;

    constexpr float INV_SQRT128 = 0.08838834764831844f;

    float m = -FLT_MAX;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int pos_k = k_start + warp; pos_k <= k_end; pos_k += NW) {
        const int slot = (sliding_window > 0) ? (pos_k % cache_slots) : pos_k;
        const size_t kv_off = (size_t)slot * kv_stride_u2 + (size_t)kvh * 32 + lane;
        const uint2 kv = k_base[kv_off];
        const uint2 vv = v_base[kv_off];
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv);

        float dot = q0 * bf16_to_f32(kp[0].x) +
                    q1 * bf16_to_f32(kp[0].y) +
                    q2 * bf16_to_f32(kp[1].x) +
                    q3 * bf16_to_f32(kp[1].y);
        float score = warp_sum(dot) * INV_SQRT128;

        const int dist = pos_q - pos_k;
        if (dist >= 0 && dist < rel_extent) {
            score += bf16_to_f32(rel_row[dist]);
        }
        if (kv_logit_bias) {
            score += kv_logit_bias[pos_k];
        }

        const float m_new = fmaxf(m, score);
        const float alpha = (m == -FLT_MAX) ? 0.0f : expf(m - m_new);
        const float p = expf(score - m_new);
        l = l * alpha + p;
        a0 = a0 * alpha + p * bf16_to_f32(vp[0].x);
        a1 = a1 * alpha + p * bf16_to_f32(vp[0].y);
        a2 = a2 * alpha + p * bf16_to_f32(vp[1].x);
        a3 = a3 * alpha + p * bf16_to_f32(vp[1].y);
        m = m_new;
    }

    if (lane == 0) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
    s_a[warp][lane * 4 + 0] = a0;
    s_a[warp][lane * 4 + 1] = a1;
    s_a[warp][lane * 4 + 2] = a2;
    s_a[warp][lane * 4 + 3] = a3;
    __syncthreads();

    if (warp == 0) {
        const float sink_logit = bf16_to_f32(sinks[(size_t)t * num_q_heads + qh]);
        float m_final = sink_logit;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (s_m[w] > m_final) m_final = s_m[w];
        }
        float l_final = expf(sink_logit - m_final);
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (s_l[w] > 0.0f) {
                const float sc = expf(s_m[w] - m_final);
                l_final += s_l[w] * sc;
                o0 += s_a[w][lane * 4 + 0] * sc;
                o1 += s_a[w][lane * 4 + 1] * sc;
                o2 += s_a[w][lane * 4 + 2] * sc;
                o3 += s_a[w][lane * 4 + 3] * sc;
            }
        }
        const float inv_l = 1.0f / l_final;
        uint2 out_u2;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u2);
        op[0].x = f32_to_bf16(o0 * inv_l);
        op[0].y = f32_to_bf16(o1 * inv_l);
        op[1].x = f32_to_bf16(o2 * inv_l);
        op[1].y = f32_to_bf16(o3 * inv_l);
        reinterpret_cast<uint2*>(out + ((size_t)t * num_q_heads + qh) * 128)[lane] = out_u2;
    }
}

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
using fa_bf16x16_t = short __attribute__((ext_vector_type(16)));
using fa_f32x8_t   = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ fa_bf16x16_t fa_ld_bf16x16(const __nv_bfloat16* p) {
    fa_bf16x16_t v;
    const short* sp = reinterpret_cast<const short*>(p);
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = sp[i];
    return v;
}

__device__ __forceinline__ fa_f32x8_t fa_wmma_16x16x16(
    fa_bf16x16_t a, fa_bf16x16_t b, fa_f32x8_t c)
{
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

// RDNA 3.5 Wave32 BF16 WMMA FlashAttention-2 Prefill (BQ=64, BK=64, D=128)
// Grid: (num_q_heads, (num_tokens + 63)/64), Block: 128 (4 warps x 16 Q rows)
// Exact parity with inkling2_attention_d128_kernel (causal, SWA ring, rel_logits, attention sinks).
// INT8_KV=true reads per-group-32 int8 KV cache + BF16 scales and dequantizes on LDS load.
template <bool INT8_KV>
__global__ void __launch_bounds__(128) inkling2_flash_attn_wmma_d128_kernel(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ k_cache_void,
    const void* __restrict__ v_cache_void,
    const __nv_bfloat16* __restrict__ k_scale,
    const __nv_bfloat16* __restrict__ v_scale,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int start_pos,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int cache_slots,
    int sliding_window,
    const float* __restrict__ kv_logit_bias)
{
    constexpr int D_STRIDE = 136; // 128 + 8 BF16 padding
    constexpr int K_STRIDE = 72;  // 64 + 8 BF16 padding
    union SharedKV {
        __nv_bfloat16 k[64][D_STRIDE];
        __nv_bfloat16 vt[128][K_STRIDE];
    };
    __shared__ SharedKV s_kv;
    __shared__ __nv_bfloat16 s_p[64][K_STRIDE];
    __shared__ float s_kbias[64];

    const int qh = blockIdx.x;
    const int q_blk = blockIdx.y * 64;
    if (q_blk >= num_tokens) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int gqa = num_q_heads / num_kv_heads;
    const int kvh = qh / gqa;
    const int q_cnt = min(64, num_tokens - q_blk);

    // 1. Stage Q[64][128] into s_kv.k (coalesced uint4 loads), then load q_frag[8] into registers
    const int ld_r0 = tid >> 4; // 0..7 (8 passes -> 64 rows)
    const int ld_d8 = tid & 15; // 0..15 (16 x 8 = 128 BF16s)
#pragma unroll
    for (int pass = 0; pass < 8; ++pass) {
        const int r = pass * 8 + ld_r0;
        const int t_idx = q_blk + min(r, q_cnt - 1);
        const uint4* q8 = reinterpret_cast<const uint4*>(q + ((size_t)t_idx * num_q_heads + qh) * 128);
        *reinterpret_cast<uint4*>(&s_kv.k[r][ld_d8 * 8]) = q8[ld_d8];
    }
    __syncthreads();

    fa_bf16x16_t q_frag[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        q_frag[d] = fa_ld_bf16x16(&s_kv.k[warp * 16 + l16][d * 16]);
    }
    __syncthreads();

    // Per-Q-row online softmax state (l16 = local Q row in warp; hi=0/1 split K & D indices)
    const int q_local = warp * 16 + l16;
    const int q_tok = q_blk + q_local;
    const bool q_valid = (q_tok < num_tokens);
    const int pos_q = start_pos + q_tok;
    const __nv_bfloat16* rel_row = q_valid
        ? (rel_logits + ((size_t)q_tok * num_q_heads + qh) * rel_extent)
        : nullptr;

    float m_row = -FLT_MAX;
    float l_row = 0.0f;
    fa_f32x8_t o_acc[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) o_acc[d] = {0,0,0,0,0,0,0,0};

    const int pos_q_first = start_pos + q_blk;
    const int pos_q_last  = start_pos + q_blk + q_cnt - 1;
    const int k_min = (sliding_window > 0 && pos_q_first >= sliding_window)
        ? (pos_q_first - sliding_window + 1)
        : 0;
    const int k_max = pos_q_last;

    constexpr float INV_SQRT128 = 0.08838834764831844f;

    for (int k0 = k_min; k0 <= k_max; k0 += 64) {
        const int k_cnt = min(64, k_max - k0 + 1);

        // 2. Coalesced load of K[64][128] into s_kv.k (+ optional KV logit bias into LDS)
        if (tid < 64) {
            s_kbias[tid] = (kv_logit_bias && tid < k_cnt) ? kv_logit_bias[k0 + tid] : 0.0f;
        }
#pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            const int r = pass * 8 + ld_r0;
            const int pos_k = k0 + min(r, k_cnt - 1);
            const int slot = (sliding_window > 0) ? (pos_k % cache_slots) : pos_k;
            const size_t head_off = (size_t)slot * num_kv_heads + kvh;
            if constexpr (!INT8_KV) {
                const __nv_bfloat16* k_cache = reinterpret_cast<const __nv_bfloat16*>(k_cache_void);
                const uint4* k8 = reinterpret_cast<const uint4*>(k_cache + head_off * 128);
                *reinterpret_cast<uint4*>(&s_kv.k[r][ld_d8 * 8]) = k8[ld_d8];
            } else {
                const int8_t* k_cache_i8 = reinterpret_cast<const int8_t*>(k_cache_void);
                const uint2 ki = reinterpret_cast<const uint2*>(k_cache_i8 + head_off * 128)[ld_d8];
                const int8_t* kb = reinterpret_cast<const int8_t*>(&ki);
                const float ks = bf16_to_f32(k_scale[head_off * 4 + (ld_d8 >> 2)]);
                __nv_bfloat16 out8[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) out8[j] = f32_to_bf16(float(kb[j]) * ks);
                *reinterpret_cast<uint4*>(&s_kv.k[r][ld_d8 * 8]) = *reinterpret_cast<const uint4*>(out8);
            }
        }
        __syncthreads();

        // 3. S^T = K @ Q^T: 4 tiles of 16 keys -> s_acc[4] (l16 = Q row, 2*i+hi = K col)
        fa_f32x8_t s_acc[4];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) s_acc[kt] = {0,0,0,0,0,0,0,0};

#pragma unroll
        for (int d = 0; d < 8; ++d) {
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const fa_bf16x16_t k_frag = fa_ld_bf16x16(&s_kv.k[kt * 16 + l16][d * 16]);
                s_acc[kt] = fa_wmma_16x16x16(k_frag, q_frag[d], s_acc[kt]);
            }
        }
        __syncthreads();

        // 4. Online softmax + relative bias + causal/SWA mask (zero LDS reduction!)
        float tile_max = -FLT_MAX;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k_off = kt * 16 + 2 * i + hi;
                const int pos_k = k0 + k_off;
                const int dist = pos_q - pos_k;
                if (q_valid && k_off < k_cnt && pos_k <= pos_q &&
                    (sliding_window <= 0 || dist < sliding_window)) {
                    float sc = s_acc[kt][i] * INV_SQRT128;
                    if (dist >= 0 && dist < rel_extent) {
                        sc += bf16_to_f32(rel_row[dist]);
                    }
                    sc += s_kbias[k_off];
                    s_acc[kt][i] = sc;
                    if (sc > tile_max) tile_max = sc;
                } else {
                    s_acc[kt][i] = -FLT_MAX;
                }
            }
        }
        // Exchange max across hi=0 and hi=1 for the same Q row (l16)
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xFFFFFFFFu, tile_max, 16));

        const float m_new = fmaxf(m_row, tile_max);
        const float alpha = (m_row == -FLT_MAX) ? 0.0f : expf(m_row - m_new);

        float tile_sum = 0.0f;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k_off = kt * 16 + 2 * i + hi;
                float p = (s_acc[kt][i] > -1e30f) ? expf(s_acc[kt][i] - m_new) : 0.0f;
                tile_sum += p;
                s_p[q_local][k_off] = f32_to_bf16(p);
            }
        }
        tile_sum += __shfl_xor_sync(0xFFFFFFFFu, tile_sum, 16);

        // Rescale running O_acc and l_row in registers
        if (alpha != 1.0f) {
#pragma unroll
            for (int d = 0; d < 8; ++d) {
#pragma unroll
                for (int i = 0; i < 8; ++i) o_acc[d][i] *= alpha;
            }
        }
        l_row = l_row * alpha + tile_sum;
        m_row = m_new;

        // 5. Coalesced load of V[64][128] and transpose into s_kv.vt[128][64]
#pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            const int r = pass * 8 + ld_r0;
            const int pos_k = k0 + min(r, k_cnt - 1);
            const int slot = (sliding_window > 0) ? (pos_k % cache_slots) : pos_k;
            const size_t head_off = (size_t)slot * num_kv_heads + kvh;
            const int d_base = ld_d8 * 8;
            if constexpr (!INT8_KV) {
                const __nv_bfloat16* v_cache = reinterpret_cast<const __nv_bfloat16*>(v_cache_void);
                const uint4* v8 = reinterpret_cast<const uint4*>(v_cache + head_off * 128);
                const uint4 vv = v8[ld_d8];
                const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vv);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s_kv.vt[d_base + j][r] = vb[j];
                }
            } else {
                const int8_t* v_cache_i8 = reinterpret_cast<const int8_t*>(v_cache_void);
                const uint2 vi = reinterpret_cast<const uint2*>(v_cache_i8 + head_off * 128)[ld_d8];
                const int8_t* vb = reinterpret_cast<const int8_t*>(&vi);
                const float vs = bf16_to_f32(v_scale[head_off * 4 + (ld_d8 >> 2)]);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s_kv.vt[d_base + j][r] = f32_to_bf16(float(vb[j]) * vs);
                }
            }
        }
        __syncthreads();

        // 6. O^T += V^T @ P^T: l16 = Q row, 2*i+hi = D col!
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const fa_bf16x16_t p_frag = fa_ld_bf16x16(&s_p[q_local][kt * 16]);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const fa_bf16x16_t v_frag = fa_ld_bf16x16(&s_kv.vt[d * 16 + l16][kt * 16]);
                o_acc[d] = fa_wmma_16x16x16(v_frag, p_frag, o_acc[d]);
            }
        }
        __syncthreads();
    }

    // 7. Apply attention sink + final normalization and store O[q_tok, qh, 0..127]
    if (q_valid) {
        const float sink_logit = bf16_to_f32(sinks[(size_t)q_tok * num_q_heads + qh]);
        const float m_final = fmaxf(m_row, sink_logit);
        const float o_sc = (m_row == -FLT_MAX) ? 0.0f : expf(m_row - m_final);
        const float l_final = l_row * o_sc + expf(sink_logit - m_final);
        const float inv_l = (l_final > 0.0f) ? (o_sc / l_final) : 0.0f;

        __nv_bfloat16* o_ptr = out + ((size_t)q_tok * num_q_heads + qh) * 128;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                o_ptr[d * 16 + 2 * i + hi] = f32_to_bf16(o_acc[d][i] * inv_l);
            }
        }
    }
}
#endif

// Tiled TILE_T=16 Fused MessageGate second stage (R <= 64, R % 4 == 0):
// Grid: ((H + 255)/256, (T + 15)/16), Block: 256.
// Loads forget_w and gain_w ONCE per 16 tokens -> eliminates 2x F32 hipBLAS GEMM + 37.6 MB DRAM/call!
__global__ void __launch_bounds__(256) message_gate_fused_batch_kernel(
    const float* __restrict__ z,
    const float* __restrict__ forget_w,
    const float* __restrict__ gain_w,
    const float* __restrict__ h,
    const float* __restrict__ m,
    float* __restrict__ out,
    int num_tokens,
    int hidden_size,
    int gate_rank)
{
    constexpr int TILE_T = 64;
    constexpr int TILE_N = 64;
    constexpr int T_PER_THR = 16;
    __shared__ float s_z[TILE_T][64];
    __shared__ float s_fw[TILE_N][20]; // +4 pad avoids 4-way LDS bank conflicts on float4 loads
    __shared__ float s_gw[TILE_N][20];

    const int tid = threadIdx.x;
    const int n0  = blockIdx.x * TILE_N;
    const int t0  = blockIdx.y * TILE_T;
    const int cnt = min(TILE_T, num_tokens - t0);

    const int total_z = cnt * gate_rank;
    for (int idx = tid; idx < total_z; idx += 256) {
        const int dt = idx / gate_rank;
        const int r  = idx - dt * gate_rank;
        s_z[dt][r] = z[(size_t)(t0 + dt) * gate_rank + r];
    }

    const int row_local = tid & 63; // 0..63 (coalesced across warp!)
    const int t_grp     = tid >> 6; // 0..3
    const int dt_base   = t_grp * T_PER_THR;
    const int row       = n0 + row_local;

    const int w_r   = tid >> 2; // 0..63
    const int w_k4  = tid & 3;  // 0..3 (4 float4s = 16 floats)
    const int w_glb = min(n0 + w_r, hidden_size - 1);

    float f_acc[T_PER_THR] = {};
    float g_acc[T_PER_THR] = {};

    for (int k0 = 0; k0 < gate_rank; k0 += 16) {
        const int k_off = k0 + w_k4 * 4;
        if (k_off < gate_rank) {
            *reinterpret_cast<float4*>(&s_fw[w_r][w_k4 * 4]) =
                *reinterpret_cast<const float4*>(forget_w + (size_t)w_glb * gate_rank + k_off);
            *reinterpret_cast<float4*>(&s_gw[w_r][w_k4 * 4]) =
                *reinterpret_cast<const float4*>(gain_w + (size_t)w_glb * gate_rank + k_off);
        }
        __syncthreads();

        if (row < hidden_size && dt_base < cnt) {
            const int k_iters = min(4, (gate_rank - k0) >> 2);
            for (int i4 = 0; i4 < k_iters; ++i4) {
                const float4 fv = reinterpret_cast<const float4*>(s_fw[row_local])[i4];
                const float4 gv = reinterpret_cast<const float4*>(s_gw[row_local])[i4];
                const int zk4 = (k0 >> 2) + i4;
#pragma unroll
                for (int dt = 0; dt < T_PER_THR; ++dt) {
                    const float4 zv = reinterpret_cast<const float4*>(s_z[dt_base + dt])[zk4];
                    f_acc[dt] += zv.x * fv.x + zv.y * fv.y + zv.z * fv.z + zv.w * fv.w;
                    g_acc[dt] += zv.x * gv.x + zv.y * gv.y + zv.z * gv.z + zv.w * gv.w;
                }
            }
        }
        __syncthreads();
    }

    if (row < hidden_size) {
#pragma unroll
        for (int dt = 0; dt < T_PER_THR; ++dt) {
            const int t_loc = dt_base + dt;
            if (t_loc < cnt) {
                const size_t idx = (size_t)(t0 + t_loc) * hidden_size + row;
                out[idx] = (1.0f - tanhf(f_acc[dt])) * h[idx] + tanhf(g_acc[dt]) * m[idx];
            }
        }
    }
}

// Relative position logits: out[row, e] = sum_{r=0..d_rel-1} rel_st[row, r] * rel_proj[r, e]
// Grid: ((rel_extent + 255) / 256, num_rows), Block: 256
__global__ void rel_logits_bf16_kernel(
    const __nv_bfloat16* __restrict__ rel_st,
    const __nv_bfloat16* __restrict__ rel_proj,
    __nv_bfloat16* __restrict__ out,
    int rel_extent,
    int d_rel)
{
    __shared__ float s_st[32];
    const int row = blockIdx.y;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadIdx.x < d_rel) {
        s_st[threadIdx.x] = bf16_to_f32(rel_st[(size_t)row * d_rel + threadIdx.x]);
    }
    __syncthreads();
    if (e >= rel_extent) return;

    float acc = 0.0f;
    for (int r = 0; r < d_rel; ++r) {
        acc += s_st[r] * bf16_to_f32(rel_proj[(size_t)r * rel_extent + e]);
    }
    out[(size_t)row * rel_extent + e] = f32_to_bf16(acc);
}

// Helper: load/store 4 BF16s as float4
__device__ __forceinline__ float4 ld_bf16x4_as_f32(const __nv_bfloat16* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&u);
    return make_float4(bf16_to_f32(b[0]), bf16_to_f32(b[1]), bf16_to_f32(b[2]), bf16_to_f32(b[3]));
}

__device__ __forceinline__ void st_f32x4_as_bf16(__nv_bfloat16* p, float4 v) {
    __nv_bfloat16 b[4] = {f32_to_bf16(v.x), f32_to_bf16(v.y), f32_to_bf16(v.z), f32_to_bf16(v.w)};
    *reinterpret_cast<uint2*>(p) = *reinterpret_cast<const uint2*>(b);
}

// GQA-shared Split-KV decode/verify attention (D = 128, 1 <= M <= 8, gqa <= 16):
// Each block handles 1 KV head x 1 KV-split x TILE_M query tokens across ALL gqa Q-heads
// simultaneously, loading each K/V token from DRAM into LDS ONCE for all gqa * TILE_M queries!
// Grid: (num_kv_heads, num_splits, (num_tokens + TILE_M - 1) / TILE_M), Block: gqa * 32
template <int TILE_M>
__global__ void inkling2_attention_d128_gqa_split_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_scratch,
    int num_tokens,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int cache_slots,
    int sliding_window,
    int num_splits,
    const float* __restrict__ kv_logit_bias)
{
    constexpr int BK = 8;
    __shared__ uint2 s_K[BK][32];
    __shared__ uint2 s_V[BK][32];

    const int kvh  = blockIdx.x;
    const int sp   = blockIdx.y;
    const int t0   = blockIdx.z * TILE_M;
    const int cnt  = min(TILE_M, num_tokens - t0);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..gqa-1
    const int lane = tid & 31;   // 0..31 -> dims [lane*4 .. lane*4 + 3]
    const int gqa  = num_q_heads / num_kv_heads;
    const int qh   = kvh * gqa + warp;
    const int kv_stride_u2 = num_kv_heads * 32;

    float q0[TILE_M], q1[TILE_M], q2[TILE_M], q3[TILE_M];
    float m[TILE_M], l[TILE_M];
    float a0[TILE_M], a1[TILE_M], a2[TILE_M], a3[TILE_M];
#pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) {
        const int t_idx = (tm < cnt) ? (t0 + tm) : t0;
        const uint2 qv = reinterpret_cast<const uint2*>(
            q + ((size_t)t_idx * num_q_heads + qh) * 128)[lane];
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
        q0[tm] = bf16_to_f32(qp[0].x);
        q1[tm] = bf16_to_f32(qp[0].y);
        q2[tm] = bf16_to_f32(qp[1].x);
        q3[tm] = bf16_to_f32(qp[1].y);
        m[tm]  = -FLT_MAX;
        l[tm]  = 0.0f;
        a0[tm] = 0.0f; a1[tm] = 0.0f; a2[tm] = 0.0f; a3[tm] = 0.0f;
    }

    const int base_pos = d_pos ? *d_pos : start_pos;
    const int max_pos_q = base_pos + t0 + cnt - 1;
    const int min_k = (sliding_window > 0 && (base_pos + t0) >= sliding_window)
        ? (base_pos + t0 - sliding_window + 1)
        : 0;
    const int total_k = max_pos_q - min_k + 1;
    const int k_per_split = (total_k + num_splits - 1) / num_splits;
    const int sp_begin = min_k + sp * k_per_split;
    const int sp_end   = min(max_pos_q + 1, sp_begin + k_per_split);

    const uint2* k_base = reinterpret_cast<const uint2*>(k_cache);
    const uint2* v_base = reinterpret_cast<const uint2*>(v_cache);
    constexpr float INV_SQRT128 = 0.08838834764831844f;

    for (int kb = sp_begin; kb < sp_end; kb += BK) {
        const int bk_cnt = min(BK, sp_end - kb);
        for (int idx = tid; idx < bk_cnt * 32; idx += blockDim.x) {
            const int j = idx >> 5;
            const int col = idx & 31;
            const int pos_k = kb + j;
            const int slot = (sliding_window > 0) ? (pos_k % cache_slots) : pos_k;
            const size_t kv_off = (size_t)slot * kv_stride_u2 + (size_t)kvh * 32 + col;
            s_K[j][col] = k_base[kv_off];
            s_V[j][col] = v_base[kv_off];
        }
        __syncthreads();

        for (int j = 0; j < bk_cnt; ++j) {
            const int pos_k = kb + j;
            const uint2 kv = s_K[j][lane];
            const uint2 vv = s_V[j][lane];
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vv);
            const float k0 = bf16_to_f32(kp[0].x);
            const float k1 = bf16_to_f32(kp[0].y);
            const float k2 = bf16_to_f32(kp[1].x);
            const float k3 = bf16_to_f32(kp[1].y);
            const float v0 = bf16_to_f32(vp[0].x);
            const float v1 = bf16_to_f32(vp[0].y);
            const float v2 = bf16_to_f32(vp[1].x);
            const float v3 = bf16_to_f32(vp[1].y);

#pragma unroll
            for (int tm = 0; tm < TILE_M; ++tm) {
                if (tm < cnt) {
                    const int pos_q = base_pos + t0 + tm;
                    const int dist  = pos_q - pos_k;
                    if (dist >= 0 && (sliding_window <= 0 || dist < sliding_window)) {
                        float dot = q0[tm] * k0 + q1[tm] * k1 + q2[tm] * k2 + q3[tm] * k3;
                        float score = warp_sum(dot) * INV_SQRT128;
                        if (dist < rel_extent) {
                            const __nv_bfloat16* rel_row =
                                rel_logits + ((size_t)(t0 + tm) * num_q_heads + qh) * rel_extent;
                            score += bf16_to_f32(rel_row[dist]);
                        }
                        if (kv_logit_bias) {
                            score += kv_logit_bias[pos_k];
                        }
                        const float m_new = fmaxf(m[tm], score);
                        const float alpha = (m[tm] == -FLT_MAX) ? 0.0f : __expf(m[tm] - m_new);
                        const float p = __expf(score - m_new);
                        l[tm]  = l[tm]  * alpha + p;
                        a0[tm] = a0[tm] * alpha + p * v0;
                        a1[tm] = a1[tm] * alpha + p * v1;
                        a2[tm] = a2[tm] * alpha + p * v2;
                        a3[tm] = a3[tm] * alpha + p * v3;
                        m[tm]  = m_new;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (num_splits == 1) {
#pragma unroll
        for (int tm = 0; tm < TILE_M; ++tm) {
            if (tm < cnt) {
                const int t = t0 + tm;
                const float sink_logit = bf16_to_f32(sinks[(size_t)t * num_q_heads + qh]);
                const float m_final = fmaxf(m[tm], sink_logit);
                const float sc_a = (l[tm] > 0.0f) ? expf(m[tm] - m_final) : 0.0f;
                const float l_final = expf(sink_logit - m_final) + l[tm] * sc_a;
                const float inv_l = (l_final > 0.0f) ? (sc_a / l_final) : 0.0f;
                __nv_bfloat16* o_row = out + ((size_t)t * num_q_heads + qh) * 128 + lane * 4;
                st_f32x4_as_bf16(o_row, make_float4(a0[tm] * inv_l, a1[tm] * inv_l,
                                                    a2[tm] * inv_l, a3[tm] * inv_l));
            }
        }
    } else {
#pragma unroll
        for (int tm = 0; tm < TILE_M; ++tm) {
            if (tm < cnt) {
                const size_t slot_idx = ((size_t)(t0 + tm) * num_q_heads + qh) * num_splits + sp;
                float* dst = split_scratch + slot_idx * 130;
                if (lane == 0) {
                    dst[0] = m[tm];
                    dst[1] = l[tm];
                }
                dst[2 + lane * 4 + 0] = a0[tm];
                dst[2 + lane * 4 + 1] = a1[tm];
                dst[2 + lane * 4 + 2] = a2[tm];
                dst[2 + lane * 4 + 3] = a3[tm];
            }
        }
    }
}

// Merge Split-KV partials + sink -> out[M, H_q, 128] BF16
// Grid: (num_q_heads, num_tokens), Block: 32 (1 warp, 4 dims/lane)
__global__ void inkling2_attention_d128_gqa_reduce_kernel(
    const float* __restrict__ split_scratch,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int num_q_heads,
    int num_splits)
{
    const int qh   = blockIdx.x;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;

    const float sink_logit = bf16_to_f32(sinks[(size_t)t * num_q_heads + qh]);
    float m_final = sink_logit;
    const size_t base_slot = ((size_t)t * num_q_heads + qh) * num_splits;
    for (int sp = 0; sp < num_splits; ++sp) {
        const float ms = split_scratch[(base_slot + sp) * 130 + 0];
        if (ms > m_final) m_final = ms;
    }

    float l_final = expf(sink_logit - m_final);
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        const float* src = split_scratch + (base_slot + sp) * 130;
        const float ls = src[1];
        if (ls > 0.0f) {
            const float sc = expf(src[0] - m_final);
            l_final += ls * sc;
            o0 += src[2 + lane * 4 + 0] * sc;
            o1 += src[2 + lane * 4 + 1] * sc;
            o2 += src[2 + lane * 4 + 2] * sc;
            o3 += src[2 + lane * 4 + 3] * sc;
        }
    }
    const float inv_l = (l_final > 0.0f) ? (1.0f / l_final) : 0.0f;
    __nv_bfloat16* o_row = out + ((size_t)t * num_q_heads + qh) * 128 + lane * 4;
    st_f32x4_as_bf16(o_row, make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l));
}

// Per-group-32 INT8 KV fallback attention (8 Wave32 warps per (token, q_head), D=128)
__global__ void inkling2_attention_d128_int8kv_kernel(
    const __nv_bfloat16* __restrict__ q,
    const int8_t* __restrict__ k_cache_i8,
    const int8_t* __restrict__ v_cache_i8,
    const __nv_bfloat16* __restrict__ k_scale,
    const __nv_bfloat16* __restrict__ v_scale,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int cache_slots,
    int sliding_window,
    const float* __restrict__ kv_logit_bias)
{
    constexpr int NW = 8;
    __shared__ float s_m[NW];
    __shared__ float s_l[NW];
    __shared__ float s_a[NW][128];

    const int t = blockIdx.y;
    const int qh = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp  = lane >> 3; // 0..3
    const int gqa = num_q_heads / num_kv_heads;
    const int kvh = qh / gqa;
    const int kv_stride_u32 = num_kv_heads * 32;

    const uint2 qv = reinterpret_cast<const uint2*>(q + ((size_t)t * num_q_heads + qh) * 128)[lane];
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
    const float q0 = bf16_to_f32(qp[0].x);
    const float q1 = bf16_to_f32(qp[0].y);
    const float q2 = bf16_to_f32(qp[1].x);
    const float q3 = bf16_to_f32(qp[1].y);

    const uint32_t* k_base = reinterpret_cast<const uint32_t*>(k_cache_i8);
    const uint32_t* v_base = reinterpret_cast<const uint32_t*>(v_cache_i8);
    const __nv_bfloat16* rel_row = rel_logits + ((size_t)t * num_q_heads + qh) * rel_extent;

    const int pos_q = (d_pos ? *d_pos : start_pos) + t;
    const int k_start = (sliding_window > 0 && pos_q >= sliding_window)
        ? (pos_q - sliding_window + 1)
        : 0;
    const int k_end = pos_q;

    constexpr float INV_SQRT128 = 0.08838834764831844f;

    float m = -FLT_MAX;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int pos_k = k_start + warp; pos_k <= k_end; pos_k += NW) {
        const int slot = (sliding_window > 0) ? (pos_k % cache_slots) : pos_k;
        const size_t head_off = (size_t)slot * num_kv_heads + kvh;
        const size_t kv_off = (size_t)slot * kv_stride_u32 + (size_t)kvh * 32 + lane;
        const uint32_t kv = k_base[kv_off];
        const uint32_t vv = v_base[kv_off];
        const int8_t* kb = reinterpret_cast<const int8_t*>(&kv);
        const int8_t* vb = reinterpret_cast<const int8_t*>(&vv);
        const float ks = bf16_to_f32(k_scale[head_off * 4 + grp]);
        const float vs = bf16_to_f32(v_scale[head_off * 4 + grp]);

        float dot = (q0 * float(kb[0]) + q1 * float(kb[1]) +
                     q2 * float(kb[2]) + q3 * float(kb[3])) * ks;
        float score = warp_sum(dot) * INV_SQRT128;

        const int dist = pos_q - pos_k;
        if (dist >= 0 && dist < rel_extent) {
            score += bf16_to_f32(rel_row[dist]);
        }
        if (kv_logit_bias) {
            score += kv_logit_bias[pos_k];
        }

        const float m_new = fmaxf(m, score);
        const float alpha = (m == -FLT_MAX) ? 0.0f : expf(m - m_new);
        const float p = expf(score - m_new);
        const float pv = p * vs;
        l  = l  * alpha + p;
        a0 = a0 * alpha + pv * float(vb[0]);
        a1 = a1 * alpha + pv * float(vb[1]);
        a2 = a2 * alpha + pv * float(vb[2]);
        a3 = a3 * alpha + pv * float(vb[3]);
        m  = m_new;
    }

    if (lane == 0) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
    s_a[warp][lane * 4 + 0] = a0;
    s_a[warp][lane * 4 + 1] = a1;
    s_a[warp][lane * 4 + 2] = a2;
    s_a[warp][lane * 4 + 3] = a3;
    __syncthreads();

    if (warp == 0) {
        const float sink_logit = bf16_to_f32(sinks[(size_t)t * num_q_heads + qh]);
        float m_final = sink_logit;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (s_m[w] > m_final) m_final = s_m[w];
        }
        float l_final = expf(sink_logit - m_final);
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (s_l[w] > 0.0f) {
                const float sc = expf(s_m[w] - m_final);
                l_final += s_l[w] * sc;
                o0 += s_a[w][lane * 4 + 0] * sc;
                o1 += s_a[w][lane * 4 + 1] * sc;
                o2 += s_a[w][lane * 4 + 2] * sc;
                o3 += s_a[w][lane * 4 + 3] * sc;
            }
        }
        const float inv_l = 1.0f / l_final;
        __nv_bfloat16* o_row = out + ((size_t)t * num_q_heads + qh) * 128 + lane * 4;
        st_f32x4_as_bf16(o_row, make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l));
    }
}

// GQA-shared Split-KV decode/verify attention reading per-group-32 INT8 KV cache:
// 1.88x less DRAM bandwidth per KV token than BF16!
template <int TILE_M>
__global__ void inkling2_attention_d128_gqa_split_int8kv_kernel(
    const __nv_bfloat16* __restrict__ q,
    const int8_t* __restrict__ k_cache_i8,
    const int8_t* __restrict__ v_cache_i8,
    const __nv_bfloat16* __restrict__ k_scale,
    const __nv_bfloat16* __restrict__ v_scale,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_scratch,
    int num_tokens,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int cache_slots,
    int sliding_window,
    int num_splits,
    const float* __restrict__ kv_logit_bias)
{
    constexpr int BK = 8;
    __shared__ uint32_t s_K[BK][32];
    __shared__ uint32_t s_V[BK][32];
    __shared__ float s_KS[BK][4];
    __shared__ float s_VS[BK][4];

    const int kvh  = blockIdx.x;
    const int sp   = blockIdx.y;
    const int t0   = blockIdx.z * TILE_M;
    const int cnt  = min(TILE_M, num_tokens - t0);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 3; // 0..3
    const int gqa  = num_q_heads / num_kv_heads;
    const int qh   = kvh * gqa + warp;
    const int kv_stride_u32 = num_kv_heads * 32;

    float q0[TILE_M], q1[TILE_M], q2[TILE_M], q3[TILE_M];
    float m[TILE_M], l[TILE_M];
    float a0[TILE_M], a1[TILE_M], a2[TILE_M], a3[TILE_M];
#pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) {
        const int t_idx = (tm < cnt) ? (t0 + tm) : t0;
        const uint2 qv = reinterpret_cast<const uint2*>(
            q + ((size_t)t_idx * num_q_heads + qh) * 128)[lane];
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
        q0[tm] = bf16_to_f32(qp[0].x);
        q1[tm] = bf16_to_f32(qp[0].y);
        q2[tm] = bf16_to_f32(qp[1].x);
        q3[tm] = bf16_to_f32(qp[1].y);
        m[tm]  = -FLT_MAX;
        l[tm]  = 0.0f;
        a0[tm] = 0.0f; a1[tm] = 0.0f; a2[tm] = 0.0f; a3[tm] = 0.0f;
    }

    const int base_pos = d_pos ? *d_pos : start_pos;
    const int max_pos_q = base_pos + t0 + cnt - 1;
    const int min_k = (sliding_window > 0 && (base_pos + t0) >= sliding_window)
        ? (base_pos + t0 - sliding_window + 1)
        : 0;
    const int total_k = max_pos_q - min_k + 1;
    const int k_per_split = (total_k + num_splits - 1) / num_splits;
    const int sp_begin = min_k + sp * k_per_split;
    const int sp_end   = min(max_pos_q + 1, sp_begin + k_per_split);

    const uint32_t* k_base = reinterpret_cast<const uint32_t*>(k_cache_i8);
    const uint32_t* v_base = reinterpret_cast<const uint32_t*>(v_cache_i8);
    constexpr float INV_SQRT128 = 0.08838834764831844f;

    for (int kb = sp_begin; kb < sp_end; kb += BK) {
        const int bk_cnt = min(BK, sp_end - kb);
        for (int idx = tid; idx < bk_cnt * 32; idx += blockDim.x) {
            const int j = idx >> 5;
            const int col = idx & 31;
            const int pos_k = kb + j;
            const int slot = (sliding_window > 0) ? (pos_k % cache_slots) : pos_k;
            const size_t kv_off = (size_t)slot * kv_stride_u32 + (size_t)kvh * 32 + col;
            s_K[j][col] = k_base[kv_off];
            s_V[j][col] = v_base[kv_off];
            if (col < 4) {
                const size_t sc_off = ((size_t)slot * num_kv_heads + kvh) * 4 + col;
                s_KS[j][col] = bf16_to_f32(k_scale[sc_off]);
                s_VS[j][col] = bf16_to_f32(v_scale[sc_off]);
            }
        }
        __syncthreads();

        for (int j = 0; j < bk_cnt; ++j) {
            const int pos_k = kb + j;
            const uint32_t kv = s_K[j][lane];
            const uint32_t vv = s_V[j][lane];
            const int8_t* kb_p = reinterpret_cast<const int8_t*>(&kv);
            const int8_t* vb_p = reinterpret_cast<const int8_t*>(&vv);
            const float ks = s_KS[j][grp];
            const float vs = s_VS[j][grp];
            const float k0 = float(kb_p[0]) * ks;
            const float k1 = float(kb_p[1]) * ks;
            const float k2 = float(kb_p[2]) * ks;
            const float k3 = float(kb_p[3]) * ks;
            const float v0 = float(vb_p[0]) * vs;
            const float v1 = float(vb_p[1]) * vs;
            const float v2 = float(vb_p[2]) * vs;
            const float v3 = float(vb_p[3]) * vs;

#pragma unroll
            for (int tm = 0; tm < TILE_M; ++tm) {
                if (tm < cnt) {
                    const int pos_q = base_pos + t0 + tm;
                    const int dist  = pos_q - pos_k;
                    if (dist >= 0 && (sliding_window <= 0 || dist < sliding_window)) {
                        float dot = q0[tm] * k0 + q1[tm] * k1 + q2[tm] * k2 + q3[tm] * k3;
                        float score = warp_sum(dot) * INV_SQRT128;
                        if (dist < rel_extent) {
                            const __nv_bfloat16* rel_row =
                                rel_logits + ((size_t)(t0 + tm) * num_q_heads + qh) * rel_extent;
                            score += bf16_to_f32(rel_row[dist]);
                        }
                        if (kv_logit_bias) {
                            score += kv_logit_bias[pos_k];
                        }
                        const float m_new = fmaxf(m[tm], score);
                        const float alpha = (m[tm] == -FLT_MAX) ? 0.0f : __expf(m[tm] - m_new);
                        const float p = __expf(score - m_new);
                        l[tm]  = l[tm]  * alpha + p;
                        a0[tm] = a0[tm] * alpha + p * v0;
                        a1[tm] = a1[tm] * alpha + p * v1;
                        a2[tm] = a2[tm] * alpha + p * v2;
                        a3[tm] = a3[tm] * alpha + p * v3;
                        m[tm]  = m_new;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (num_splits == 1) {
#pragma unroll
        for (int tm = 0; tm < TILE_M; ++tm) {
            if (tm < cnt) {
                const int t = t0 + tm;
                const float sink_logit = bf16_to_f32(sinks[(size_t)t * num_q_heads + qh]);
                const float m_final = fmaxf(m[tm], sink_logit);
                const float sc_a = (l[tm] > 0.0f) ? expf(m[tm] - m_final) : 0.0f;
                const float l_final = expf(sink_logit - m_final) + l[tm] * sc_a;
                const float inv_l = (l_final > 0.0f) ? (sc_a / l_final) : 0.0f;
                __nv_bfloat16* o_row = out + ((size_t)t * num_q_heads + qh) * 128 + lane * 4;
                st_f32x4_as_bf16(o_row, make_float4(a0[tm] * inv_l, a1[tm] * inv_l,
                                                    a2[tm] * inv_l, a3[tm] * inv_l));
            }
        }
    } else {
#pragma unroll
        for (int tm = 0; tm < TILE_M; ++tm) {
            if (tm < cnt) {
                const size_t slot_idx = ((size_t)(t0 + tm) * num_q_heads + qh) * num_splits + sp;
                float* dst = split_scratch + slot_idx * 130;
                if (lane == 0) {
                    dst[0] = m[tm];
                    dst[1] = l[tm];
                }
                dst[2 + lane * 4 + 0] = a0[tm];
                dst[2 + lane * 4 + 1] = a1[tm];
                dst[2 + lane * 4 + 2] = a2[tm];
                dst[2 + lane * 4 + 3] = a3[tm];
            }
        }
    }
}

// ============================================================================
// Quest Min-Max Sparse Block Attention for INT8 Global KV Layers (B=64, D=128)
// ============================================================================
static constexpr int INK2_SPARSE_BLK       = 64;
static constexpr int INK2_SPARSE_SINK_BLKS = 2;    // first 128 tokens always exact
static constexpr int INK2_SPARSE_REC_BLKS  = 16;   // last 1,024 tokens always exact
static constexpr int INK2_SPARSE_TOPK_BLKS = 96;   // top 96 middle blocks = 6,144 tokens
static constexpr int INK2_SPARSE_MAX_SEL   = INK2_SPARSE_SINK_BLKS + INK2_SPARSE_TOPK_BLKS + INK2_SPARSE_REC_BLKS; // 114
static constexpr int INK2_SPARSE_STRIDE    = 128;  // ints per kv_head in sparse_blk_scratch

// Recompute exact elementwise min/max over each touched 64-token block directly from INT8 K cache.
// Grid: (num_kv_heads, num_touched_blocks), Block: 128 threads (1 thread per head_dim).
__global__ void __launch_bounds__(128) inkling2_update_k_minmax_int8_kernel(
    const int8_t* __restrict__ k_cache_i8,
    const __nv_bfloat16* __restrict__ k_scale,
    __nv_bfloat16* __restrict__ k_blk_min,
    __nv_bfloat16* __restrict__ k_blk_max,
    int num_tokens,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int num_kv_heads,
    int cache_slots)
{
    const int kvh = blockIdx.x;
    const int d   = threadIdx.x; // 0..127
    const int grp = d >> 5;      // 0..3
    const int base_pos = d_pos ? *d_pos : start_pos;
    const int end_pos  = min(cache_slots, base_pos + num_tokens);
    const int blk0     = base_pos / INK2_SPARSE_BLK;
    const int blk      = blk0 + blockIdx.y;
    const int t_beg    = blk * INK2_SPARSE_BLK;
    if (t_beg >= end_pos) return;
    const int t_end    = min(end_pos, t_beg + INK2_SPARSE_BLK);

    float mn = FLT_MAX;
    float mx = -FLT_MAX;
    for (int t = t_beg; t < t_end; ++t) {
        const size_t k_off  = ((size_t)t * num_kv_heads + kvh) * 128 + d;
        const size_t sc_off = ((size_t)t * num_kv_heads + kvh) * 4 + grp;
        const float v = float(k_cache_i8[k_off]) * bf16_to_f32(k_scale[sc_off]);
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    const size_t out_off = ((size_t)blk * num_kv_heads + kvh) * 128 + d;
    k_blk_min[out_off] = f32_to_bf16(mn);
    k_blk_max[out_off] = f32_to_bf16(mx);
}

// Select up to INK2_SPARSE_MAX_SEL (114) blocks per KV head via Quest Min-Max upper bound.
// Grid: (num_kv_heads), Block: 256 threads (8 warps).
__global__ void __launch_bounds__(256) inkling2_sparse_select_blocks_kernel(
    const __nv_bfloat16* __restrict__ q,          // [T, H_q, 128]
    const __nv_bfloat16* __restrict__ k_blk_min,  // [max_blks, H_kv, 128]
    const __nv_bfloat16* __restrict__ k_blk_max,  // [max_blks, H_kv, 128]
    const float* __restrict__ kv_logit_bias,      // nullable [max_seq]
    int32_t* __restrict__ out_blocks,             // [H_kv, 128]: [0]=cnt, [1..cnt]=blk_ids
    int num_tokens,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int num_q_heads,
    int num_kv_heads)
{
    __shared__ float s_q[8][128];
    __shared__ float s_scores[2048];

    const int kvh  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gqa  = min(8, num_q_heads / num_kv_heads);

    const int base_pos  = d_pos ? *d_pos : start_pos;
    const int max_pos_q = base_pos + num_tokens - 1;
    const int total_blks = (max_pos_q / INK2_SPARSE_BLK) + 1;
    int32_t* dst = out_blocks + (size_t)kvh * INK2_SPARSE_STRIDE;

    if (total_blks <= INK2_SPARSE_MAX_SEL) {
        if (tid == 0) dst[0] = total_blks;
        for (int b = tid; b < total_blks; b += 256) dst[1 + b] = b;
        return;
    }

    // Load Q of anchor token (t=0) for all GQA heads in this KV group
    for (int idx = tid; idx < gqa * 128; idx += 256) {
        const int g = idx >> 7;
        const int d = idx & 127;
        const int qh = kvh * gqa + g;
        s_q[g][d] = bf16_to_f32(q[(size_t)qh * 128 + d]);
    }
    __syncthreads();

    const int rec_beg  = total_blks - INK2_SPARSE_REC_BLKS;
    const int mid_cnt  = min(2048, rec_beg - INK2_SPARSE_SINK_BLKS);
    const uint2* kmin_u2 = reinterpret_cast<const uint2*>(k_blk_min);
    const uint2* kmax_u2 = reinterpret_cast<const uint2*>(k_blk_max);
    constexpr float INV_SQRT128 = 0.08838834764831844f;

    for (int mi = warp; mi < mid_cnt; mi += 8) {
        const int blk = INK2_SPARSE_SINK_BLKS + mi;
        const size_t off = ((size_t)blk * num_kv_heads + kvh) * 32 + lane;
        const uint2 mnv = kmin_u2[off];
        const uint2 mxv = kmax_u2[off];
        const __nv_bfloat162* mnp = reinterpret_cast<const __nv_bfloat162*>(&mnv);
        const __nv_bfloat162* mxp = reinterpret_cast<const __nv_bfloat162*>(&mxv);
        const float mn0 = bf16_to_f32(mnp[0].x), mn1 = bf16_to_f32(mnp[0].y);
        const float mn2 = bf16_to_f32(mnp[1].x), mn3 = bf16_to_f32(mnp[1].y);
        const float mx0 = bf16_to_f32(mxp[0].x), mx1 = bf16_to_f32(mxp[0].y);
        const float mx2 = bf16_to_f32(mxp[1].x), mx3 = bf16_to_f32(mxp[1].y);

        float best_g = -FLT_MAX;
        const int d0 = lane * 4;
        for (int g = 0; g < gqa; ++g) {
            const float q0 = s_q[g][d0 + 0], q1 = s_q[g][d0 + 1];
            const float q2 = s_q[g][d0 + 2], q3 = s_q[g][d0 + 3];
            float dot = fmaxf(q0 * mn0, q0 * mx0) + fmaxf(q1 * mn1, q1 * mx1) +
                        fmaxf(q2 * mn2, q2 * mx2) + fmaxf(q3 * mn3, q3 * mx3);
            float sc = warp_sum(dot) * INV_SQRT128;
            if (sc > best_g) best_g = sc;
        }
        if (lane == 0) {
            if (kv_logit_bias) best_g += kv_logit_bias[blk * INK2_SPARSE_BLK];
            s_scores[mi] = best_g;
        }
    }
    __syncthreads();

    // Thread 0 extracts exact top-96 middle blocks via min-heap in shared memory (0 scratch!)
    __shared__ float   heap_v[INK2_SPARSE_TOPK_BLKS];
    __shared__ int32_t heap_i[INK2_SPARSE_TOPK_BLKS];
    if (tid == 0) {
        for (int k = 0; k < INK2_SPARSE_TOPK_BLKS; ++k) {
            heap_v[k] = -FLT_MAX;
            heap_i[k] = INK2_SPARSE_SINK_BLKS + k;
        }
        for (int mi = 0; mi < mid_cnt; ++mi) {
            const float v = s_scores[mi];
            if (v <= heap_v[0]) continue;
            heap_v[0] = v;
            heap_i[0] = INK2_SPARSE_SINK_BLKS + mi;
            int p = 0;
            while (true) {
                int l = 2 * p + 1;
                if (l >= INK2_SPARSE_TOPK_BLKS) break;
                int r = l + 1;
                int sm = (r < INK2_SPARSE_TOPK_BLKS && heap_v[r] < heap_v[l]) ? r : l;
                if (heap_v[p] <= heap_v[sm]) break;
                float tv = heap_v[p]; heap_v[p] = heap_v[sm]; heap_v[sm] = tv;
                int32_t ti = heap_i[p]; heap_i[p] = heap_i[sm]; heap_i[sm] = ti;
                p = sm;
            }
        }
        int out_n = 0;
        for (int b = 0; b < INK2_SPARSE_SINK_BLKS; ++b) dst[1 + out_n++] = b;
        for (int k = 0; k < INK2_SPARSE_TOPK_BLKS; ++k) dst[1 + out_n++] = heap_i[k];
        for (int b = rec_beg; b < total_blks; ++b) dst[1 + out_n++] = b;
        dst[0] = out_n;
    }
}

// GQA-shared Split-KV Sparse Decode/Verify Attention over selected 64-token INT8 KV blocks
template <int TILE_M>
__global__ void inkling2_attention_d128_gqa_split_int8kv_sparse_kernel(
    const __nv_bfloat16* __restrict__ q,
    const int8_t* __restrict__ k_cache_i8,
    const int8_t* __restrict__ v_cache_i8,
    const __nv_bfloat16* __restrict__ k_scale,
    const __nv_bfloat16* __restrict__ v_scale,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_scratch,
    const int32_t* __restrict__ sparse_blocks,
    int num_tokens,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int num_splits,
    const float* __restrict__ kv_logit_bias)
{
    constexpr int BK = 8;
    __shared__ uint32_t s_K[BK][32];
    __shared__ uint32_t s_V[BK][32];
    __shared__ float s_KS[BK][4];
    __shared__ float s_VS[BK][4];

    const int kvh  = blockIdx.x;
    const int sp   = blockIdx.y;
    const int t0   = blockIdx.z * TILE_M;
    const int cnt  = min(TILE_M, num_tokens - t0);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 3;
    const int gqa  = num_q_heads / num_kv_heads;
    const int qh   = kvh * gqa + warp;
    const int kv_stride_u32 = num_kv_heads * 32;

    float q0[TILE_M], q1[TILE_M], q2[TILE_M], q3[TILE_M];
    float m[TILE_M], l[TILE_M];
    float a0[TILE_M], a1[TILE_M], a2[TILE_M], a3[TILE_M];
#pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) {
        const int t_idx = (tm < cnt) ? (t0 + tm) : t0;
        const uint2 qv = reinterpret_cast<const uint2*>(
            q + ((size_t)t_idx * num_q_heads + qh) * 128)[lane];
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
        q0[tm] = bf16_to_f32(qp[0].x);
        q1[tm] = bf16_to_f32(qp[0].y);
        q2[tm] = bf16_to_f32(qp[1].x);
        q3[tm] = bf16_to_f32(qp[1].y);
        m[tm]  = -FLT_MAX;
        l[tm]  = 0.0f;
        a0[tm] = 0.0f; a1[tm] = 0.0f; a2[tm] = 0.0f; a3[tm] = 0.0f;
    }

    const int base_pos  = d_pos ? *d_pos : start_pos;
    const int max_pos_q = base_pos + t0 + cnt - 1;
    const int32_t* blk_list = sparse_blocks + (size_t)kvh * INK2_SPARSE_STRIDE;
    const int num_sel   = blk_list[0];
    const int blks_per_sp = (num_sel + num_splits - 1) / num_splits;
    const int bi_beg    = sp * blks_per_sp;
    const int bi_end    = min(num_sel, bi_beg + blks_per_sp);

    const uint32_t* k_base = reinterpret_cast<const uint32_t*>(k_cache_i8);
    const uint32_t* v_base = reinterpret_cast<const uint32_t*>(v_cache_i8);
    constexpr float INV_SQRT128 = 0.08838834764831844f;

    for (int bi = bi_beg; bi < bi_end; ++bi) {
        const int blk = blk_list[1 + bi];
        const int b_start = blk * INK2_SPARSE_BLK;
        const int b_end   = min(max_pos_q + 1, b_start + INK2_SPARSE_BLK);
        for (int kb = b_start; kb < b_end; kb += BK) {
            const int bk_cnt = min(BK, b_end - kb);
            for (int idx = tid; idx < bk_cnt * 32; idx += blockDim.x) {
                const int j = idx >> 5;
                const int col = idx & 31;
                const int pos_k = kb + j;
                const size_t kv_off = (size_t)pos_k * kv_stride_u32 + (size_t)kvh * 32 + col;
                s_K[j][col] = k_base[kv_off];
                s_V[j][col] = v_base[kv_off];
                if (col < 4) {
                    const size_t sc_off = ((size_t)pos_k * num_kv_heads + kvh) * 4 + col;
                    s_KS[j][col] = bf16_to_f32(k_scale[sc_off]);
                    s_VS[j][col] = bf16_to_f32(v_scale[sc_off]);
                }
            }
            __syncthreads();

            for (int j = 0; j < bk_cnt; ++j) {
                const int pos_k = kb + j;
                const uint32_t kv = s_K[j][lane];
                const uint32_t vv = s_V[j][lane];
                const int8_t* kb_p = reinterpret_cast<const int8_t*>(&kv);
                const int8_t* vb_p = reinterpret_cast<const int8_t*>(&vv);
                const float ks = s_KS[j][grp];
                const float vs = s_VS[j][grp];
                const float k0 = float(kb_p[0]) * ks, k1 = float(kb_p[1]) * ks;
                const float k2 = float(kb_p[2]) * ks, k3 = float(kb_p[3]) * ks;
                const float v0 = float(vb_p[0]) * vs, v1 = float(vb_p[1]) * vs;
                const float v2 = float(vb_p[2]) * vs, v3 = float(vb_p[3]) * vs;

#pragma unroll
                for (int tm = 0; tm < TILE_M; ++tm) {
                    if (tm < cnt) {
                        const int pos_q = base_pos + t0 + tm;
                        const int dist  = pos_q - pos_k;
                        if (dist >= 0) {
                            float dot = q0[tm] * k0 + q1[tm] * k1 + q2[tm] * k2 + q3[tm] * k3;
                            float score = warp_sum(dot) * INV_SQRT128;
                            if (dist < rel_extent) {
                                const __nv_bfloat16* rel_row =
                                    rel_logits + ((size_t)(t0 + tm) * num_q_heads + qh) * rel_extent;
                                score += bf16_to_f32(rel_row[dist]);
                            }
                            if (kv_logit_bias) score += kv_logit_bias[pos_k];
                            const float m_new = fmaxf(m[tm], score);
                            const float alpha = (m[tm] == -FLT_MAX) ? 0.0f : __expf(m[tm] - m_new);
                            const float p = __expf(score - m_new);
                            l[tm]  = l[tm]  * alpha + p;
                            a0[tm] = a0[tm] * alpha + p * v0;
                            a1[tm] = a1[tm] * alpha + p * v1;
                            a2[tm] = a2[tm] * alpha + p * v2;
                            a3[tm] = a3[tm] * alpha + p * v3;
                            m[tm]  = m_new;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) {
        if (tm < cnt) {
            const size_t slot_idx = ((size_t)(t0 + tm) * num_q_heads + qh) * num_splits + sp;
            float* dst = split_scratch + slot_idx * 130;
            if (lane == 0) {
                dst[0] = m[tm];
                dst[1] = l[tm];
            }
            dst[2 + lane * 4 + 0] = a0[tm];
            dst[2 + lane * 4 + 1] = a1[tm];
            dst[2 + lane * 4 + 2] = a2[tm];
            dst[2 + lane * 4 + 3] = a3[tm];
        }
    }
}

// Training-free PHOTON C=4 RMS-preserving pooling (4 consecutive tokens -> 1 coarse token)
template <int BLOCK_THREADS, typename T>
__global__ void photon_rms_pool4_kernel(
    const T* __restrict__ in,
    T* __restrict__ out,
    int hidden_size,
    float eps)
{
    __shared__ float smem[BLOCK_THREADS / 32];
    const int m = blockIdx.x;
    const T* r0 = in + (size_t)(4 * m + 0) * hidden_size;
    const T* r1 = in + (size_t)(4 * m + 1) * hidden_size;
    const T* r2 = in + (size_t)(4 * m + 2) * hidden_size;
    const T* r3 = in + (size_t)(4 * m + 3) * hidden_size;
    T* dst = out + (size_t)m * hidden_size;

    float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f, sqm = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
        float v0, v1, v2, v3;
        if constexpr (sizeof(T) == 4) {
            v0 = r0[i]; v1 = r1[i]; v2 = r2[i]; v3 = r3[i];
        } else {
            v0 = bf16_to_f32(r0[i]); v1 = bf16_to_f32(r1[i]);
            v2 = bf16_to_f32(r2[i]); v3 = bf16_to_f32(r3[i]);
        }
        const float vm = 0.25f * (v0 + v1 + v2 + v3);
        sq0 += v0 * v0; sq1 += v1 * v1; sq2 += v2 * v2; sq3 += v3 * v3;
        sqm += vm * vm;
    }
    const float inv_h = 1.0f / float(hidden_size);
    const float rms0 = sqrtf(block_sum<BLOCK_THREADS>(sq0, smem) * inv_h + eps);
    const float rms1 = sqrtf(block_sum<BLOCK_THREADS>(sq1, smem) * inv_h + eps);
    const float rms2 = sqrtf(block_sum<BLOCK_THREADS>(sq2, smem) * inv_h + eps);
    const float rms3 = sqrtf(block_sum<BLOCK_THREADS>(sq3, smem) * inv_h + eps);
    const float rmsm = sqrtf(block_sum<BLOCK_THREADS>(sqm, smem) * inv_h + eps);
    const float gain = (0.25f * (rms0 + rms1 + rms2 + rms3)) / rmsm;

    for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
        float v0, v1, v2, v3;
        if constexpr (sizeof(T) == 4) {
            v0 = r0[i]; v1 = r1[i]; v2 = r2[i]; v3 = r3[i];
            dst[i] = 0.25f * (v0 + v1 + v2 + v3) * gain;
        } else {
            v0 = bf16_to_f32(r0[i]); v1 = bf16_to_f32(r1[i]);
            v2 = bf16_to_f32(r2[i]); v3 = bf16_to_f32(r3[i]);
            dst[i] = f32_to_bf16(0.25f * (v0 + v1 + v2 + v3) * gain);
        }
    }
}

__global__ void fill_f32_kernel(float* __restrict__ dst, float val, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

// BF16 block_states BlockAttnRes (halves DRAM reads on block_states; partial remains FP32)
template <int BLOCK_THREADS, typename OutT>
__global__ void block_attn_res_bf16_states_kernel(
    const __nv_bfloat16* __restrict__ block_states, // [num_blocks, T, H] BF16
    const float* __restrict__ partial,              // [T, H] FP32
    const float* __restrict__ queries,              // [num_queries, H] FP32
    OutT* __restrict__ out,                         // [num_queries, T, H]
    int num_blocks,
    int num_tokens,
    int hidden_size,
    int num_queries,
    float eps)
{
    constexpr int MAX_S = 8;
    constexpr int MAX_Q = 4;
    __shared__ float smem[BLOCK_THREADS / 32];
    __shared__ float inv_rms_s[MAX_S];
    __shared__ float weights_qs[MAX_Q][MAX_S];

    const int t = blockIdx.x;
    const int num_states = num_blocks + 1;
    const float scale = rsqrtf(float(hidden_size));
    const bool vec4 = ((hidden_size & 3) == 0);
    const int h4 = hidden_size >> 2;

    for (int s = 0; s < num_states; ++s) {
        const bool is_blk = (s < num_blocks);
        const __nv_bfloat16* b_src = is_blk ? (block_states + ((size_t)s * num_tokens + t) * hidden_size) : nullptr;
        const float* p_src = is_blk ? nullptr : (partial + (size_t)t * hidden_size);
        float sq = 0.0f;
        float dots[MAX_Q];
#pragma unroll
        for (int q = 0; q < MAX_Q; ++q) dots[q] = 0.0f;

        if (vec4) {
            for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
                const float4 v = is_blk ? ld_bf16x4_as_f32(b_src + i * 4)
                                        : reinterpret_cast<const float4*>(p_src)[i];
                sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
                for (int q = 0; q < MAX_Q; ++q) {
                    if (q < num_queries) {
                        const float4 qv = reinterpret_cast<const float4*>(queries + (size_t)q * hidden_size)[i];
                        dots[q] += qv.x * v.x + qv.y * v.y + qv.z * v.z + qv.w * v.w;
                    }
                }
            }
        } else {
            for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
                const float v = is_blk ? bf16_to_f32(b_src[i]) : p_src[i];
                sq += v * v;
#pragma unroll
                for (int q = 0; q < MAX_Q; ++q) {
                    if (q < num_queries) {
                        dots[q] += queries[(size_t)q * hidden_size + i] * v;
                    }
                }
            }
        }
        const float sum_sq = block_sum<BLOCK_THREADS>(sq, smem);
        const float ir = rsqrtf(sum_sq / float(hidden_size) + eps);
        if (threadIdx.x == 0) inv_rms_s[s] = ir;
#pragma unroll
        for (int q = 0; q < MAX_Q; ++q) {
            if (q < num_queries) {
                const float total = block_sum<BLOCK_THREADS>(dots[q], smem);
                if (threadIdx.x == 0) weights_qs[q][s] = total * ir * scale;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        for (int q = 0; q < num_queries; ++q) {
            float m = -FLT_MAX;
            for (int s = 0; s < num_states; ++s) {
                if (weights_qs[q][s] > m) m = weights_qs[q][s];
            }
            float denom = 0.0f;
            for (int s = 0; s < num_states; ++s) {
                weights_qs[q][s] = expf(weights_qs[q][s] - m);
                denom += weights_qs[q][s];
            }
            const float inv_denom = 1.0f / denom;
            for (int s = 0; s < num_states; ++s) {
                weights_qs[q][s] *= inv_denom;
            }
        }
    }
    __syncthreads();

    if (vec4) {
        for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
            float4 acc[MAX_Q];
#pragma unroll
            for (int q = 0; q < MAX_Q; ++q) acc[q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            for (int s = 0; s < num_states; ++s) {
                const bool is_blk = (s < num_blocks);
                const float4 v = is_blk
                    ? ld_bf16x4_as_f32(block_states + ((size_t)s * num_tokens + t) * hidden_size + i * 4)
                    : reinterpret_cast<const float4*>(partial + (size_t)t * hidden_size)[i];
                const float ir = inv_rms_s[s];
                const float vx = v.x * ir, vy = v.y * ir, vz = v.z * ir, vw = v.w * ir;
#pragma unroll
                for (int q = 0; q < MAX_Q; ++q) {
                    if (q < num_queries) {
                        const float w = weights_qs[q][s];
                        acc[q].x += w * vx;
                        acc[q].y += w * vy;
                        acc[q].z += w * vz;
                        acc[q].w += w * vw;
                    }
                }
            }
#pragma unroll
            for (int q = 0; q < MAX_Q; ++q) {
                if (q < num_queries) {
                    OutT* dst = out + ((size_t)q * num_tokens + t) * hidden_size + i * 4;
                    if constexpr (sizeof(OutT) == 4) {
                        *reinterpret_cast<float4*>(dst) = acc[q];
                    } else {
                        st_f32x4_as_bf16(dst, acc[q]);
                    }
                }
            }
        }
    } else {
        for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
            float acc[MAX_Q];
#pragma unroll
            for (int q = 0; q < MAX_Q; ++q) acc[q] = 0.0f;

            for (int s = 0; s < num_states; ++s) {
                const float raw = (s < num_blocks)
                    ? bf16_to_f32(block_states[((size_t)s * num_tokens + t) * hidden_size + i])
                    : partial[(size_t)t * hidden_size + i];
                const float val = raw * inv_rms_s[s];
#pragma unroll
                for (int q = 0; q < MAX_Q; ++q) {
                    if (q < num_queries) acc[q] += weights_qs[q][s] * val;
                }
            }
#pragma unroll
            for (int q = 0; q < MAX_Q; ++q) {
                if (q < num_queries) {
                    OutT* dst = out + ((size_t)q * num_tokens + t) * hidden_size + i;
                    if constexpr (sizeof(OutT) == 4) {
                        *dst = acc[q];
                    } else {
                        *dst = f32_to_bf16(acc[q]);
                    }
                }
            }
        }
    }
}

template <int BLOCK_THREADS>
__global__ void message_gate_prep_m_bf16_kernel(
    const float* __restrict__ h,
    const __nv_bfloat16* __restrict__ m,
    __nv_bfloat16* __restrict__ out_concat,
    int hidden_size,
    float eps)
{
    __shared__ float smem[BLOCK_THREADS / 32];
    const int t = blockIdx.x;
    const __nv_bfloat16* m_row = m + (size_t)t * hidden_size;
    __nv_bfloat16* out_row = out_concat + (size_t)t * (2 * hidden_size);

    if (h == nullptr) {
        // Reuse already-normalized h in out_row[0..H-1]; only normalize m into out_row[H..2H-1].
        float sq_m = 0.0f;
        if ((hidden_size & 3) == 0) {
            const int h4 = hidden_size >> 2;
            for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
                const float4 vm = ld_bf16x4_as_f32(m_row + i * 4);
                sq_m += vm.x * vm.x + vm.y * vm.y + vm.z * vm.z + vm.w * vm.w;
            }
            const float inv_m = rsqrtf(block_sum<BLOCK_THREADS>(sq_m, smem) / float(hidden_size) + eps);
            for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
                const float4 vm = ld_bf16x4_as_f32(m_row + i * 4);
                st_f32x4_as_bf16(out_row + hidden_size + i * 4,
                                 make_float4(vm.x * inv_m, vm.y * inv_m, vm.z * inv_m, vm.w * inv_m));
            }
        } else {
            for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
                const float vm = bf16_to_f32(m_row[i]);
                sq_m += vm * vm;
            }
            const float inv_m = rsqrtf(block_sum<BLOCK_THREADS>(sq_m, smem) / float(hidden_size) + eps);
            for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
                out_row[hidden_size + i] = f32_to_bf16(bf16_to_f32(m_row[i]) * inv_m);
            }
        }
        return;
    }

    const float* h_row = h + (size_t)t * hidden_size;
    float sq_h = 0.0f, sq_m = 0.0f;
    if ((hidden_size & 3) == 0) {
        const int h4 = hidden_size >> 2;
        const float4* h4p = reinterpret_cast<const float4*>(h_row);
        for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
            const float4 vh = h4p[i];
            const float4 vm = ld_bf16x4_as_f32(m_row + i * 4);
            sq_h += vh.x * vh.x + vh.y * vh.y + vh.z * vh.z + vh.w * vh.w;
            sq_m += vm.x * vm.x + vm.y * vm.y + vm.z * vm.z + vm.w * vm.w;
        }
        const float inv_h = rsqrtf(block_sum<BLOCK_THREADS>(sq_h, smem) / float(hidden_size) + eps);
        const float inv_m = rsqrtf(block_sum<BLOCK_THREADS>(sq_m, smem) / float(hidden_size) + eps);
        for (int i = threadIdx.x; i < h4; i += BLOCK_THREADS) {
            const float4 vh = h4p[i];
            const float4 vm = ld_bf16x4_as_f32(m_row + i * 4);
            st_f32x4_as_bf16(out_row + i * 4,
                             make_float4(vh.x * inv_h, vh.y * inv_h, vh.z * inv_h, vh.w * inv_h));
            st_f32x4_as_bf16(out_row + hidden_size + i * 4,
                             make_float4(vm.x * inv_m, vm.y * inv_m, vm.z * inv_m, vm.w * inv_m));
        }
    } else {
        for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
            const float vh = h_row[i];
            const float vm = bf16_to_f32(m_row[i]);
            sq_h += vh * vh;
            sq_m += vm * vm;
        }
        const float inv_h = rsqrtf(block_sum<BLOCK_THREADS>(sq_h, smem) / float(hidden_size) + eps);
        const float inv_m = rsqrtf(block_sum<BLOCK_THREADS>(sq_m, smem) / float(hidden_size) + eps);
        for (int i = threadIdx.x; i < hidden_size; i += BLOCK_THREADS) {
            out_row[i]               = f32_to_bf16(h_row[i] * inv_h);
            out_row[hidden_size + i] = f32_to_bf16(bf16_to_f32(m_row[i]) * inv_m);
        }
    }
}

__global__ void message_gate_fused_m1_m_bf16_kernel(
    const float* __restrict__ z,
    const float* __restrict__ forget_w,
    const float* __restrict__ gain_w,
    const float* __restrict__ h,
    const __nv_bfloat16* __restrict__ m,
    float* __restrict__ out,
    int hidden_size,
    int gate_rank)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= hidden_size) return;

    const float4* z4  = reinterpret_cast<const float4*>(z);
    const float4* fw4 = reinterpret_cast<const float4*>(forget_w + (size_t)row * gate_rank);
    const float4* gw4 = reinterpret_cast<const float4*>(gain_w   + (size_t)row * gate_rank);
    const int r4 = gate_rank >> 2;

    float f_acc = 0.0f, g_acc = 0.0f;
    for (int i = lane; i < r4; i += 32) {
        const float4 zv = z4[i];
        const float4 fv = fw4[i];
        const float4 gv = gw4[i];
        f_acc += zv.x * fv.x + zv.y * fv.y + zv.z * fv.z + zv.w * fv.w;
        g_acc += zv.x * gv.x + zv.y * gv.y + zv.z * gv.z + zv.w * gv.w;
    }
    f_acc = warp_sum(f_acc);
    g_acc = warp_sum(g_acc);
    if (lane == 0) {
        out[row] = (1.0f - tanhf(f_acc)) * h[row] + tanhf(g_acc) * bf16_to_f32(m[row]);
    }
}

__global__ void message_gate_fused_batch_bf16_sq_kernel(
    const float* __restrict__ z,
    const float* __restrict__ forget_w,
    const float* __restrict__ gain_w,
    const float* __restrict__ h,
    const __nv_bfloat16* __restrict__ m,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ sq_out,
    int num_tokens,
    int hidden_size,
    int gate_rank)
{
    constexpr int TILE_T = 64;
    constexpr int TILE_N = 64;
    constexpr int T_PER_THR = 16;
    __shared__ float s_z[TILE_T][64];
    __shared__ float s_fw[TILE_N][20]; // +4 pad avoids 4-way LDS bank conflicts on float4 loads
    __shared__ float s_gw[TILE_N][20];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int n0   = blockIdx.x * TILE_N;
    const int t0   = blockIdx.y * TILE_T;
    const int cnt  = min(TILE_T, num_tokens - t0);

    const int total_z = cnt * gate_rank;
    for (int idx = tid; idx < total_z; idx += 256) {
        const int dt = idx / gate_rank;
        const int r  = idx - dt * gate_rank;
        s_z[dt][r] = z[(size_t)(t0 + dt) * gate_rank + r];
    }

    const int row_local = tid & 63;
    const int t_grp     = tid >> 6;
    const int dt_base   = t_grp * T_PER_THR;
    const int row       = n0 + row_local;

    const int w_r   = tid >> 2;
    const int w_k4  = tid & 3;
    const int w_glb = min(n0 + w_r, hidden_size - 1);

    float f_acc[T_PER_THR] = {};
    float g_acc[T_PER_THR] = {};

    for (int k0 = 0; k0 < gate_rank; k0 += 16) {
        const int k_off = k0 + w_k4 * 4;
        if (k_off < gate_rank) {
            *reinterpret_cast<float4*>(&s_fw[w_r][w_k4 * 4]) =
                *reinterpret_cast<const float4*>(forget_w + (size_t)w_glb * gate_rank + k_off);
            *reinterpret_cast<float4*>(&s_gw[w_r][w_k4 * 4]) =
                *reinterpret_cast<const float4*>(gain_w + (size_t)w_glb * gate_rank + k_off);
        }
        __syncthreads();

        if (row < hidden_size && dt_base < cnt) {
            const int k_iters = min(4, (gate_rank - k0) >> 2);
            for (int i4 = 0; i4 < k_iters; ++i4) {
                const float4 fv = reinterpret_cast<const float4*>(s_fw[row_local])[i4];
                const float4 gv = reinterpret_cast<const float4*>(s_gw[row_local])[i4];
                const int zk4 = (k0 >> 2) + i4;
#pragma unroll
                for (int dt = 0; dt < T_PER_THR; ++dt) {
                    const float4 zv = reinterpret_cast<const float4*>(s_z[dt_base + dt])[zk4];
                    f_acc[dt] += zv.x * fv.x + zv.y * fv.y + zv.z * fv.z + zv.w * fv.w;
                    g_acc[dt] += zv.x * gv.x + zv.y * gv.y + zv.z * gv.z + zv.w * gv.w;
                }
            }
        }
        __syncthreads();
    }

    const bool valid_row = (row < hidden_size);
    const bool do_sq = (sq_out != nullptr);
#pragma unroll
    for (int dt = 0; dt < T_PER_THR; ++dt) {
        const int t_loc = dt_base + dt;
        if (t_loc < cnt) {
            float v = 0.0f;
            if (valid_row) {
                const size_t idx = (size_t)(t0 + t_loc) * hidden_size + row;
                v = (1.0f - tanhf(f_acc[dt])) * h[idx] + tanhf(g_acc[dt]) * bf16_to_f32(m[idx]);
                out_bf16[idx] = f32_to_bf16(v);
            }
            if (do_sq) {
                const float wsq = warp_sum(v * v);
                if (lane == 0) {
                    atomicAdd(&sq_out[t0 + t_loc], wsq);
                }
            }
        }
    }
}

__global__ void rmsnorm_scale_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ x,
    const float* __restrict__ sq,
    const __nv_bfloat16* __restrict__ norm_w,
    int hidden_size,
    float eps)
{
    const int t = blockIdx.y;
    const float inv_rms = rsqrtf(sq[t] / float(hidden_size) + eps);
    __nv_bfloat16* row = x + (size_t)t * hidden_size;
    if ((hidden_size & 3) == 0) {
        const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
        const int h4 = hidden_size >> 2;
        if (i4 >= h4) return;
        const float4 v = ld_bf16x4_as_f32(row + i4 * 4);
        const float4 w = ld_bf16x4_as_f32(norm_w + i4 * 4);
        st_f32x4_as_bf16(row + i4 * 4,
                         make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y,
                                     v.z * inv_rms * w.z, v.w * inv_rms * w.w));
    } else {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= hidden_size) return;
        row[i] = f32_to_bf16(bf16_to_f32(row[i]) * inv_rms * bf16_to_f32(norm_w[i]));
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Host launchers
// ---------------------------------------------------------------------------
void launch_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream)
{
    if (num_tokens <= 0) return;
    rmsnorm_kernel<__nv_bfloat16, 256><<<num_tokens, 256, 0, stream>>>(x, weight, out, hidden_size, eps);
}

void launch_rmsnorm_f32_to_bf16(
    const float* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream)
{
    if (num_tokens <= 0) return;
    rmsnorm_kernel<float, 256><<<num_tokens, 256, 0, stream>>>(x, weight, out, hidden_size, eps);
}

void launch_unweighted_rmsnorm_bf16(
    const __nv_bfloat16* x,
    __nv_bfloat16* out,
    int num_rows,
    int row_dim,
    float eps,
    cudaStream_t stream)
{
    if (num_rows <= 0) return;
    if (row_dim <= 128) {
        unweighted_rmsnorm_bf16_kernel<128><<<num_rows, 128, 0, stream>>>(x, out, row_dim, eps);
    } else {
        unweighted_rmsnorm_bf16_kernel<256><<<num_rows, 256, 0, stream>>>(x, out, row_dim, eps);
    }
}

void launch_l2_clip_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* scale,
    __nv_bfloat16* out,
    int num_tokens,
    int num_heads,
    int head_dim,
    float threshold,
    bool log_scaling,
    int start_pos,
    float log_alpha,
    float log_n_floor,
    cudaStream_t stream,
    const int32_t* d_pos)
{
    const int rows = num_tokens * num_heads;
    if (rows <= 0) return;
    if (head_dim <= 32) {
        l2_clip_bf16_kernel<32><<<rows, 32, 0, stream>>>(
            x, scale, out, num_heads, head_dim, threshold, log_scaling, start_pos, d_pos, log_alpha, log_n_floor);
    } else {
        l2_clip_bf16_kernel<128><<<rows, 128, 0, stream>>>(
            x, scale, out, num_heads, head_dim, threshold, log_scaling, start_pos, d_pos, log_alpha, log_n_floor);
    }
}

void launch_sconv_static_bf16(
    const __nv_bfloat16* x,
    const float* weight,
    float* state,
    __nv_bfloat16* out,
    int num_tokens,
    int channels,
    cudaStream_t stream,
    float* hist_out)
{
    if (num_tokens <= 0 || channels <= 0) return;
    const int blocks = (channels + 255) / 256;
    if (num_tokens >= 16 && hist_out == nullptr && x != out) {
        sconv_static_parallel_bf16_kernel<<<dim3(blocks, num_tokens), 256, 0, stream>>>(
            x, weight, state, out, num_tokens, channels);
        sconv_update_state_kernel<<<blocks, 256, 0, stream>>>(x, state, num_tokens, channels);
        return;
    }
    sconv_static_bf16_kernel<<<blocks, 256, 0, stream>>>(x, weight, state, out, hist_out, num_tokens, channels);
}

void launch_sconv_dynamic_bf16(
    const __nv_bfloat16* x,
    const float* static_w,
    const __nv_bfloat16* dyn_w,
    float* state,
    __nv_bfloat16* out,
    int num_tokens,
    int num_heads,
    int head_dim,
    cudaStream_t stream,
    float* hist_out)
{
    const int channels = num_heads * head_dim;
    if (num_tokens <= 0 || channels <= 0) return;
    const int blocks = (channels + 255) / 256;
    if (num_tokens >= 16 && hist_out == nullptr && x != out) {
        sconv_dynamic_parallel_bf16_kernel<<<dim3(blocks, num_tokens), 256, 0, stream>>>(
            x, static_w, dyn_w, state, out, num_tokens, num_heads, head_dim);
        sconv_update_state_kernel<<<blocks, 256, 0, stream>>>(x, state, num_tokens, channels);
        return;
    }
    sconv_dynamic_bf16_kernel<<<blocks, 256, 0, stream>>>(
        x, static_w, dyn_w, state, out, hist_out, num_tokens, num_heads, head_dim);
}

void launch_sconv_commit_state(
    const float* pre_state,
    const float* hist,
    float* state_out,
    int channels,
    int num_accepted,
    cudaStream_t stream)
{
    if (channels <= 0 || num_accepted < 0) return;
    const int blocks = (channels + 255) / 256;
    sconv_commit_state_kernel<<<blocks, 256, 0, stream>>>(pre_state, hist, state_out, channels, num_accepted);
}

void launch_block_attn_res_f32(
    const float* block_states,
    const float* partial,
    const float* queries,
    float* out,
    int num_blocks,
    int num_tokens,
    int hidden_size,
    int num_queries,
    float eps,
    cudaStream_t stream)
{
    if (num_tokens <= 0) return;
    block_attn_res_f32_kernel<256><<<num_tokens, 256, 0, stream>>>(
        block_states, partial, queries, out, num_blocks, num_tokens, hidden_size, num_queries, eps);
}

void launch_message_gate_prep(
    const float* h,
    const float* m,
    __nv_bfloat16* out_concat,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream)
{
    if (num_tokens <= 0) return;
    message_gate_prep_kernel<256><<<num_tokens, 256, 0, stream>>>(h, m, out_concat, hidden_size, eps);
}

void launch_message_gate_apply(
    const float* h,
    const float* m,
    const float* forget_raw,
    const float* gain_raw,
    float* out,
    int num_tokens,
    int hidden_size,
    cudaStream_t stream)
{
    const int n = num_tokens * hidden_size;
    if (n <= 0) return;
    message_gate_apply_kernel<<<(n + 255) / 256, 256, 0, stream>>>(h, m, forget_raw, gain_raw, out, n);
}

void launch_gemv_bf16_to_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    __nv_bfloat16* y,
    int N, int K,
    cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    gemv_bf16_vec8_kernel<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(x, W, y, N, K);
}

void launch_gemv_bf16_to_f32(
    const __nv_bfloat16* x,
    const __nv_bfloat16* W,
    float* y,
    int N, int K,
    cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    gemv_bf16_vec8_kernel<float><<<(N + 3) / 4, 128, 0, stream>>>(x, W, y, N, K);
}

void launch_gemm_small_m_bf16_to_bf16(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    __nv_bfloat16* C,
    int M, int N, int K,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    gemm_small_m_bf16_vec8_kernel<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(A, B, C, M, N, K);
}

void launch_gemm_small_m_bf16_to_f32(
    const __nv_bfloat16* A,
    const __nv_bfloat16* B,
    float* C,
    int M, int N, int K,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    gemm_small_m_bf16_vec8_kernel<float><<<(N + 3) / 4, 128, 0, stream>>>(A, B, C, M, N, K);
}

void launch_gemv_int8_to_bf16(
    const __nv_bfloat16* A,
    const int8_t* W_i8,
    const float* row_scale,
    __nv_bfloat16* C,
    int M, int N, int K,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M == 1) {
        gemv_int8_m1_vec16_kernel<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(A, W_i8, row_scale, C, N, K);
    } else {
        gemm_small_m_int8_vec16_kernel<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(A, W_i8, row_scale, C, M, N, K);
    }
}

void launch_gemv_int8_to_f32(
    const __nv_bfloat16* A,
    const int8_t* W_i8,
    const float* row_scale,
    float* C,
    int M, int N, int K,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M == 1) {
        gemv_int8_m1_vec16_kernel<float><<<(N + 3) / 4, 128, 0, stream>>>(A, W_i8, row_scale, C, N, K);
    } else {
        gemm_small_m_int8_vec16_kernel<float><<<(N + 3) / 4, 128, 0, stream>>>(A, W_i8, row_scale, C, M, N, K);
    }
}

void launch_gemv_q4_to_bf16(
    const __nv_bfloat16* A,
    const uint8_t* W_q4,
    const __nv_bfloat16* blk_scale,
    __nv_bfloat16* C,
    int M, int N, int K,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M == 1) {
        gemv_q4_m1_vec32_kernel<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(A, W_q4, blk_scale, C, N, K);
    } else {
        gemm_small_m_q4_vec32_kernel<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(A, W_q4, blk_scale, C, M, N, K);
    }
}

void launch_gemv_q4_to_f32(
    const __nv_bfloat16* A,
    const uint8_t* W_q4,
    const __nv_bfloat16* blk_scale,
    float* C,
    int M, int N, int K,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M == 1) {
        gemv_q4_m1_vec32_kernel<float><<<(N + 3) / 4, 128, 0, stream>>>(A, W_q4, blk_scale, C, N, K);
    } else {
        gemm_small_m_q4_vec32_kernel<float><<<(N + 3) / 4, 128, 0, stream>>>(A, W_q4, blk_scale, C, M, N, K);
    }
}

void launch_message_gate_fused_batch(
    const float* z,
    const float* forget_w,
    const float* gain_w,
    const float* h,
    const float* m,
    float* out,
    int num_tokens,
    int hidden_size,
    int gate_rank,
    cudaStream_t stream)
{
    if (num_tokens <= 0 || hidden_size <= 0 || gate_rank <= 0 || gate_rank > 64) return;
    dim3 grid((hidden_size + 63) / 64, (num_tokens + 63) / 64);
    message_gate_fused_batch_kernel<<<grid, 256, 0, stream>>>(
        z, forget_w, gain_w, h, m, out, num_tokens, hidden_size, gate_rank);
}

void launch_gemv_f32_to_f32(
    const float* x,
    const float* W,
    float* y,
    int N, int K,
    cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    gemv_f32_vec4_kernel<<<(N + 3) / 4, 128, 0, stream>>>(x, W, y, N, K);
}

void launch_message_gate_fused_m1(
    const float* z,
    const float* forget_w,
    const float* gain_w,
    const float* h,
    const float* m,
    float* out,
    int hidden_size,
    int gate_rank,
    cudaStream_t stream)
{
    if (hidden_size <= 0 || gate_rank <= 0) return;
    message_gate_fused_m1_kernel<<<(hidden_size + 255) / 256, 256, (size_t)gate_rank * sizeof(float), stream>>>(
        z, forget_w, gain_w, h, m, out, hidden_size, gate_rank);
}

void launch_gemm_q4_sigmoid_mul_bf16(
    const __nv_bfloat16* A,
    const uint8_t* W_q4,
    const __nv_bfloat16* blk_scale,
    __nv_bfloat16* attn_out_inout,
    int M, int N, int K,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int blocks = (N + 3) / 4;
    if (M == 1) {
        gemv_q4_m1_vec32_kernel<__nv_bfloat16, true><<<blocks, 128, 0, stream>>>(
            A, W_q4, blk_scale, attn_out_inout, N, K);
    } else {
        gemm_small_m_q4_vec32_kernel<__nv_bfloat16, true><<<blocks, 128, 0, stream>>>(
            A, W_q4, blk_scale, attn_out_inout, M, N, K);
    }
}

void launch_gemm_dual_bf16_small_m(
    const __nv_bfloat16* A,
    const __nv_bfloat16* W1,
    const __nv_bfloat16* W2,
    __nv_bfloat16* C1,
    __nv_bfloat16* C2,
    int M, int N1, int N2, int K,
    cudaStream_t stream)
{
    if (M <= 0 || (N1 + N2) <= 0 || K <= 0) return;
    const int blocks = (N1 + N2 + 3) / 4;
    gemm_dual_bf16_small_m_kernel<<<blocks, 128, 0, stream>>>(
        A, W1, W2, C1, C2, M, N1, N2, K);
}

void launch_gemm_bf16_wf32_to_f32_small_m(
    const __nv_bfloat16* A_bf16,
    const float* W_f32,
    float* C_f32,
    int M, int N, int K,
    cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int blocks = (N + 3) / 4;
    gemm_bf16_wf32_to_f32_small_m_kernel<<<blocks, 128, 0, stream>>>(
        A_bf16, W_f32, C_f32, M, N, K);
}

void launch_gated_sigmoid_mul_bf16(
    const __nv_bfloat16* attn_out,
    const __nv_bfloat16* gate,
    __nv_bfloat16* out,
    int num_elements,
    cudaStream_t stream)
{
    if (num_elements <= 0) return;
    gated_sigmoid_mul_bf16_kernel<<<(num_elements + 255) / 256, 256, 0, stream>>>(attn_out, gate, out, num_elements);
}

void launch_add_f32_bf16(
    const float* a,
    const __nv_bfloat16* b,
    float* out,
    int num_elements,
    cudaStream_t stream)
{
    if (num_elements <= 0) return;
    add_f32_bf16_kernel<<<(num_elements + 255) / 256, 256, 0, stream>>>(a, b, out, num_elements);
}

void launch_bf16_to_f32(
    const __nv_bfloat16* src,
    float* dst,
    int num_elements,
    cudaStream_t stream)
{
    if (num_elements <= 0) return;
    bf16_to_f32_kernel<<<(num_elements + 255) / 256, 256, 0, stream>>>(src, dst, num_elements);
}

void launch_f32_to_bf16(
    const float* src,
    __nv_bfloat16* dst,
    int num_elements,
    cudaStream_t stream)
{
    if (num_elements <= 0) return;
    f32_to_bf16_kernel<<<(num_elements + 255) / 256, 256, 0, stream>>>(src, dst, num_elements);
}

void launch_router_topk_f32(
    const float* logits,
    const float* bias,
    int32_t* out_indices,
    float* out_weights,
    int num_tokens,
    int num_experts,
    int top_k,
    float route_scale,
    cudaStream_t stream)
{
    if (num_tokens <= 0) return;
    router_topk_f32_kernel<<<num_tokens, 128, 0, stream>>>(
        logits, bias, out_indices, out_weights, num_experts, top_k, route_scale);
}

void launch_softcap_f32(
    float* x,
    int num_elements,
    float cap,
    cudaStream_t stream)
{
    if (num_elements <= 0) return;
    softcap_f32_kernel<<<(num_elements + 255) / 256, 256, 0, stream>>>(x, num_elements, cap, 1.0f / cap);
}

void launch_softcapped_swiglu_bf16(
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* out,
    int num_tokens,
    int inter_size,
    float gate_cap,
    float up_cap,
    cudaStream_t stream)
{
    if (num_tokens <= 0 || inter_size <= 0) return;
    dim3 grid((inter_size + 255) / 256, num_tokens);
    softcapped_swiglu_bf16_kernel<<<grid, 256, 0, stream>>>(
        gate_up, out, inter_size, gate_cap, 1.0f / gate_cap, up_cap, 1.0f / up_cap);
}

void launch_kv_cache_write_bf16(
    const __nv_bfloat16* k_new,
    const __nv_bfloat16* v_new,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int num_tokens,
    int start_pos,
    int num_kv_heads,
    int head_dim,
    int cache_slots,
    bool is_ring,
    cudaStream_t stream,
    const int32_t* d_pos)
{
    const int kv_stride = num_kv_heads * head_dim;
    if (is_ring && num_tokens > cache_slots) {
        const int skip = num_tokens - cache_slots;
        k_new += (size_t)skip * kv_stride;
        v_new += (size_t)skip * kv_stride;
        start_pos += skip;
        num_tokens = cache_slots;
    }
    const int total = num_tokens * kv_stride;
    if (total <= 0) return;
    kv_cache_write_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        k_new, v_new, k_cache, v_cache, num_tokens, start_pos, d_pos, kv_stride, cache_slots, is_ring);
}

void launch_kv_cache_write_int8(
    const __nv_bfloat16* k_new,
    const __nv_bfloat16* v_new,
    int8_t* k_cache_i8,
    int8_t* v_cache_i8,
    __nv_bfloat16* k_scale,
    __nv_bfloat16* v_scale,
    int num_tokens,
    int start_pos,
    int num_kv_heads,
    int head_dim,
    int cache_slots,
    bool is_ring,
    cudaStream_t stream,
    const int32_t* d_pos)
{
    if (num_tokens <= 0 || head_dim != 128) return;
    if (is_ring && num_tokens > cache_slots) {
        const int skip = num_tokens - cache_slots;
        k_new += (size_t)skip * num_kv_heads * 128;
        v_new += (size_t)skip * num_kv_heads * 128;
        start_pos += skip;
        num_tokens = cache_slots;
    }
    kv_cache_write_int8_kernel<<<num_tokens * num_kv_heads, 128, 0, stream>>>(
        k_new, v_new, k_cache_i8, v_cache_i8, k_scale, v_scale,
        start_pos, d_pos, num_kv_heads, cache_slots, is_ring);
}

void launch_inkling2_attention_bf16(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    const __nv_bfloat16* rel_logits,
    const __nv_bfloat16* sinks,
    __nv_bfloat16* out,
    int num_tokens,
    int start_pos,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rel_extent,
    int cache_slots,
    int sliding_window,
    cudaStream_t stream,
    const int32_t* d_pos,
    float* split_scratch,
    const float* kv_logit_bias)
{
    if (num_tokens <= 0 || head_dim != 128) return;
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (num_tokens >= 16 && d_pos == nullptr) {
        dim3 grid(num_q_heads, (num_tokens + 63) / 64);
        inkling2_flash_attn_wmma_d128_kernel<false><<<grid, 128, 0, stream>>>(
            q, k_cache, v_cache, nullptr, nullptr, rel_logits, sinks, out,
            num_tokens, start_pos, num_q_heads, num_kv_heads, rel_extent, cache_slots, sliding_window, kv_logit_bias);
        return;
    }
#endif
    const int gqa = (num_kv_heads > 0) ? (num_q_heads / num_kv_heads) : 1;
    if (num_tokens <= 8 && gqa >= 2 && gqa <= 16 && (num_q_heads % num_kv_heads) == 0 && split_scratch != nullptr) {
        constexpr int S = 8;
        const int block_threads = gqa * 32;
        if (num_tokens == 1) {
            dim3 grid(num_kv_heads, S, 1);
            inkling2_attention_d128_gqa_split_kernel<1><<<grid, block_threads, 0, stream>>>(
                q, k_cache, v_cache, rel_logits, sinks, out, split_scratch,
                1, start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, cache_slots, sliding_window, S, kv_logit_bias);
        } else {
            dim3 grid(num_kv_heads, S, (num_tokens + 3) / 4);
            inkling2_attention_d128_gqa_split_kernel<4><<<grid, block_threads, 0, stream>>>(
                q, k_cache, v_cache, rel_logits, sinks, out, split_scratch,
                num_tokens, start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, cache_slots, sliding_window, S, kv_logit_bias);
        }
        dim3 gr(num_q_heads, num_tokens);
        inkling2_attention_d128_gqa_reduce_kernel<<<gr, 32, 0, stream>>>(
            split_scratch, sinks, out, num_q_heads, S);
        return;
    }
    dim3 grid(num_q_heads, num_tokens);
    inkling2_attention_d128_kernel<<<grid, 256, 0, stream>>>(
        q, k_cache, v_cache, rel_logits, sinks, out,
        start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, cache_slots, sliding_window, kv_logit_bias);
}

void launch_kv_update_k_minmax_int8(
    const int8_t* k_cache_i8,
    const __nv_bfloat16* k_scale,
    __nv_bfloat16* k_blk_min,
    __nv_bfloat16* k_blk_max,
    int num_tokens,
    int start_pos,
    int num_kv_heads,
    int cache_slots,
    cudaStream_t stream,
    const int32_t* d_pos)
{
    if (num_tokens <= 0 || k_blk_min == nullptr || k_blk_max == nullptr) return;
    int num_blks;
    if (d_pos != nullptr) {
        num_blks = (num_tokens + INK2_SPARSE_BLK - 1) / INK2_SPARSE_BLK + 1;
    } else {
        const int blk0 = start_pos / INK2_SPARSE_BLK;
        const int blk1 = (start_pos + num_tokens - 1) / INK2_SPARSE_BLK;
        num_blks = blk1 - blk0 + 1;
    }
    dim3 grid(num_kv_heads, num_blks);
    inkling2_update_k_minmax_int8_kernel<<<grid, 128, 0, stream>>>(
        k_cache_i8, k_scale, k_blk_min, k_blk_max,
        num_tokens, start_pos, d_pos, num_kv_heads, cache_slots);
}

void launch_inkling2_attention_int8kv(
    const __nv_bfloat16* q,
    const int8_t* k_cache_i8,
    const int8_t* v_cache_i8,
    const __nv_bfloat16* k_scale,
    const __nv_bfloat16* v_scale,
    const __nv_bfloat16* rel_logits,
    const __nv_bfloat16* sinks,
    __nv_bfloat16* out,
    int num_tokens,
    int start_pos,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rel_extent,
    int cache_slots,
    int sliding_window,
    cudaStream_t stream,
    const int32_t* d_pos,
    float* split_scratch,
    const float* kv_logit_bias,
    const __nv_bfloat16* k_blk_min,
    const __nv_bfloat16* k_blk_max,
    int32_t* sparse_blk_scratch)
{
    if (num_tokens <= 0 || head_dim != 128) return;
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (num_tokens >= 16 && d_pos == nullptr) {
        dim3 grid(num_q_heads, (num_tokens + 63) / 64);
        inkling2_flash_attn_wmma_d128_kernel<true><<<grid, 128, 0, stream>>>(
            q, k_cache_i8, v_cache_i8, k_scale, v_scale, rel_logits, sinks, out,
            num_tokens, start_pos, num_q_heads, num_kv_heads, rel_extent, cache_slots, sliding_window, kv_logit_bias);
        return;
    }
#endif
    const int gqa = (num_kv_heads > 0) ? (num_q_heads / num_kv_heads) : 1;
    if (num_tokens <= 8 && gqa >= 2 && gqa <= 16 && (num_q_heads % num_kv_heads) == 0 && split_scratch != nullptr) {
        constexpr int S = 8;
        const int block_threads = gqa * 32;
        if (sliding_window <= 0 && k_blk_min != nullptr && k_blk_max != nullptr && sparse_blk_scratch != nullptr) {
            inkling2_sparse_select_blocks_kernel<<<num_kv_heads, 256, 0, stream>>>(
                q, k_blk_min, k_blk_max, kv_logit_bias, sparse_blk_scratch,
                num_tokens, start_pos, d_pos, num_q_heads, num_kv_heads);
            if (num_tokens == 1) {
                dim3 grid(num_kv_heads, S, 1);
                inkling2_attention_d128_gqa_split_int8kv_sparse_kernel<1><<<grid, block_threads, 0, stream>>>(
                    q, k_cache_i8, v_cache_i8, k_scale, v_scale, rel_logits, sinks, out, split_scratch,
                    sparse_blk_scratch, 1, start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, S, kv_logit_bias);
            } else if (num_tokens <= 4) {
                dim3 grid(num_kv_heads, S, 1);
                inkling2_attention_d128_gqa_split_int8kv_sparse_kernel<4><<<grid, block_threads, 0, stream>>>(
                    q, k_cache_i8, v_cache_i8, k_scale, v_scale, rel_logits, sinks, out, split_scratch,
                    sparse_blk_scratch, num_tokens, start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, S, kv_logit_bias);
            } else {
                dim3 grid(num_kv_heads, S, 1);
                inkling2_attention_d128_gqa_split_int8kv_sparse_kernel<8><<<grid, block_threads, 0, stream>>>(
                    q, k_cache_i8, v_cache_i8, k_scale, v_scale, rel_logits, sinks, out, split_scratch,
                    sparse_blk_scratch, num_tokens, start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, S, kv_logit_bias);
            }
            dim3 rgrid(num_q_heads, num_tokens);
            inkling2_attention_d128_gqa_reduce_kernel<<<rgrid, 32, 0, stream>>>(
                split_scratch, sinks, out, num_q_heads, S);
            return;
        }
        if (num_tokens == 1) {
            dim3 grid(num_kv_heads, S, 1);
            inkling2_attention_d128_gqa_split_int8kv_kernel<1><<<grid, block_threads, 0, stream>>>(
                q, k_cache_i8, v_cache_i8, k_scale, v_scale, rel_logits, sinks, out, split_scratch,
                1, start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, cache_slots, sliding_window, S, kv_logit_bias);
        } else if (num_tokens <= 4) {
            dim3 grid(num_kv_heads, S, 1);
            inkling2_attention_d128_gqa_split_int8kv_kernel<4><<<grid, block_threads, 0, stream>>>(
                q, k_cache_i8, v_cache_i8, k_scale, v_scale, rel_logits, sinks, out, split_scratch,
                num_tokens, start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, cache_slots, sliding_window, S, kv_logit_bias);
        } else {
            dim3 grid(num_kv_heads, S, 1);
            inkling2_attention_d128_gqa_split_int8kv_kernel<8><<<grid, block_threads, 0, stream>>>(
                q, k_cache_i8, v_cache_i8, k_scale, v_scale, rel_logits, sinks, out, split_scratch,
                num_tokens, start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, cache_slots, sliding_window, S, kv_logit_bias);
        }
        dim3 gr(num_q_heads, num_tokens);
        inkling2_attention_d128_gqa_reduce_kernel<<<gr, 32, 0, stream>>>(
            split_scratch, sinks, out, num_q_heads, S);
        return;
    }
    dim3 grid(num_q_heads, num_tokens);
    inkling2_attention_d128_int8kv_kernel<<<grid, 256, 0, stream>>>(
        q, k_cache_i8, v_cache_i8, k_scale, v_scale, rel_logits, sinks, out,
        start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, cache_slots, sliding_window, kv_logit_bias);
}

void launch_photon_rms_pool4_f32(
    const float* in,
    float* out,
    int num_coarse,
    int hidden_size,
    float eps,
    cudaStream_t stream)
{
    if (num_coarse <= 0) return;
    photon_rms_pool4_kernel<256, float><<<num_coarse, 256, 0, stream>>>(in, out, hidden_size, eps);
}

void launch_photon_rms_pool4_bf16(
    const __nv_bfloat16* in,
    __nv_bfloat16* out,
    int num_coarse,
    int hidden_size,
    float eps,
    cudaStream_t stream)
{
    if (num_coarse <= 0) return;
    photon_rms_pool4_kernel<256, __nv_bfloat16><<<num_coarse, 256, 0, stream>>>(in, out, hidden_size, eps);
}

void launch_fill_f32(
    float* dst,
    float val,
    int num_elements,
    cudaStream_t stream)
{
    if (num_elements <= 0) return;
    fill_f32_kernel<<<(num_elements + 255) / 256, 256, 0, stream>>>(dst, val, num_elements);
}

void launch_rel_logits_bf16(
    const __nv_bfloat16* rel_st,
    const __nv_bfloat16* rel_proj,
    __nv_bfloat16* out,
    int num_rows,
    int rel_extent,
    int d_rel,
    cudaStream_t stream)
{
    if (num_rows <= 0 || rel_extent <= 0) return;
    dim3 grid((rel_extent + 255) / 256, num_rows);
    rel_logits_bf16_kernel<<<grid, 256, 0, stream>>>(rel_st, rel_proj, out, rel_extent, d_rel);
}

void launch_block_attn_res_bf16_to_f32(
    const __nv_bfloat16* block_states,
    const float* partial,
    const float* queries,
    float* out,
    int num_blocks,
    int num_tokens,
    int hidden_size,
    int num_queries,
    float eps,
    cudaStream_t stream)
{
    if (num_tokens <= 0) return;
    block_attn_res_bf16_states_kernel<256, float><<<num_tokens, 256, 0, stream>>>(
        block_states, partial, queries, out, num_blocks, num_tokens, hidden_size, num_queries, eps);
}

void launch_block_attn_res_bf16_to_bf16(
    const __nv_bfloat16* block_states,
    const float* partial,
    const float* queries,
    __nv_bfloat16* out,
    int num_blocks,
    int num_tokens,
    int hidden_size,
    int num_queries,
    float eps,
    cudaStream_t stream)
{
    if (num_tokens <= 0) return;
    block_attn_res_bf16_states_kernel<256, __nv_bfloat16><<<num_tokens, 256, 0, stream>>>(
        block_states, partial, queries, out, num_blocks, num_tokens, hidden_size, num_queries, eps);
}

void launch_message_gate_prep_m_bf16(
    const float* h,
    const __nv_bfloat16* m,
    __nv_bfloat16* out_concat,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream)
{
    if (num_tokens <= 0) return;
    message_gate_prep_m_bf16_kernel<256><<<num_tokens, 256, 0, stream>>>(
        h, m, out_concat, hidden_size, eps);
}

void launch_message_gate_fused_m1_m_bf16(
    const float* z,
    const float* forget_w,
    const float* gain_w,
    const float* h,
    const __nv_bfloat16* m,
    float* out,
    int hidden_size,
    int gate_rank,
    cudaStream_t stream)
{
    if (hidden_size <= 0 || gate_rank <= 0) return;
    message_gate_fused_m1_m_bf16_kernel<<<(hidden_size + 3) / 4, 128, 0, stream>>>(
        z, forget_w, gain_w, h, m, out, hidden_size, gate_rank);
}

void launch_message_gate_fused_batch_bf16_norm(
    const float* z,
    const float* forget_w,
    const float* gain_w,
    const float* h,
    const __nv_bfloat16* m,
    const __nv_bfloat16* norm_w,
    float* sq_scratch,
    __nv_bfloat16* out_bf16,
    int num_tokens,
    int hidden_size,
    int gate_rank,
    float eps,
    cudaStream_t stream)
{
    if (num_tokens <= 0 || hidden_size <= 0 || gate_rank <= 0 || gate_rank > 64) return;
    dim3 g_mg((hidden_size + 63) / 64, (num_tokens + 63) / 64);
    if (num_tokens >= 32) {
        // Avoid contended global FP32 atomicAdd across 72 warps/token during prefill;
        // a single vectorized in-place RMSNorm pass over out_bf16 is faster and atomic-free.
        message_gate_fused_batch_bf16_sq_kernel<<<g_mg, 256, 0, stream>>>(
            z, forget_w, gain_w, h, m, out_bf16, nullptr, num_tokens, hidden_size, gate_rank);
        launch_rmsnorm_bf16(out_bf16, norm_w, out_bf16, num_tokens, hidden_size, eps, stream);
        return;
    }
    (void)cudaMemsetAsync(sq_scratch, 0, (size_t)num_tokens * sizeof(float), stream);
    message_gate_fused_batch_bf16_sq_kernel<<<g_mg, 256, 0, stream>>>(
        z, forget_w, gain_w, h, m, out_bf16, sq_scratch, num_tokens, hidden_size, gate_rank);
    const int n_units = ((hidden_size & 3) == 0) ? (hidden_size >> 2) : hidden_size;
    dim3 g_rn((n_units + 255) / 256, num_tokens);
    rmsnorm_scale_bf16_inplace_kernel<<<g_rn, 256, 0, stream>>>(
        out_bf16, sq_scratch, norm_w, hidden_size, eps);
}

// ============================================================================
// KVarN (K4V2 / K4V4, G=128) Global KV Cache Write, Flush & Causal Attention
// ============================================================================
namespace {

// Rotate (FWHT) and store BF16 K/V tokens into rotated sink [128] or tail ring [256].
// Grid: (num_tokens, num_kv_heads), Block: 32 (1 warp, 4 dims/lane).
__global__ void kvarn_rotate_copy_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_src,
    const __nv_bfloat16* __restrict__ v_src,
    __nv_bfloat16* __restrict__ k_dst,
    __nv_bfloat16* __restrict__ v_dst,
    int dst_start_pos,
    int dst_ring_mask,
    int num_kv_heads)
{
    const int t    = blockIdx.x;
    const int hk   = blockIdx.y;
    const int lane = threadIdx.x;
    const int kv_stride = num_kv_heads * 128;
    const size_t s_off = static_cast<size_t>(t) * kv_stride + hk * 128 + lane * 4;
    const int slot = (dst_start_pos + t) & dst_ring_mask;
    const size_t d_off = static_cast<size_t>(slot) * kv_stride + hk * 128 + lane * 4;

    float kr[4] = {
        bf16_to_f32(k_src[s_off + 0]), bf16_to_f32(k_src[s_off + 1]),
        bf16_to_f32(k_src[s_off + 2]), bf16_to_f32(k_src[s_off + 3])
    };
    kvarn::fwht_warp<128>(kr, lane);
    st_f32x4_as_bf16(k_dst + d_off, make_float4(kr[0], kr[1], kr[2], kr[3]));

    float vr[4] = {
        bf16_to_f32(v_src[s_off + 0]), bf16_to_f32(v_src[s_off + 1]),
        bf16_to_f32(v_src[s_off + 2]), bf16_to_f32(v_src[s_off + 3])
    };
    kvarn::fwht_warp<128>(vr, lane);
    st_f32x4_as_bf16(v_dst + d_off, make_float4(vr[0], vr[1], vr[2], vr[3]));
}

// Graph-capturable rotated write into sink [128] or 256-slot tail ring (pos & 255).
// Because the tail ring holds 2 tiles (even half [0..127], odd half [128..255]),
// writing up to 8 verify tokens across a 128-token boundary NEVER overwrites the
// completing tile's half and is 100% safe under speculative-verify rollback.
// Grid: (num_tokens, num_kv_heads), Block: 32.
__global__ void kvarn_write_dpos_rot_kernel(
    const __nv_bfloat16* __restrict__ k_new,
    const __nv_bfloat16* __restrict__ v_new,
    __nv_bfloat16* __restrict__ k_sink,
    __nv_bfloat16* __restrict__ v_sink,
    __nv_bfloat16* __restrict__ k_tail,
    __nv_bfloat16* __restrict__ v_tail,
    const int32_t* __restrict__ d_pos,
    int num_kv_heads,
    int cache_slots)
{
    const int t    = blockIdx.x;
    const int hk   = blockIdx.y;
    const int lane = threadIdx.x;
    const int pos  = (*d_pos) + t;
    if (pos < 0 || pos >= cache_slots) return;

    const int kv_stride = num_kv_heads * 128;
    const size_t s_off = static_cast<size_t>(t) * kv_stride + hk * 128 + lane * 4;
    float kr[4] = {
        bf16_to_f32(k_new[s_off + 0]), bf16_to_f32(k_new[s_off + 1]),
        bf16_to_f32(k_new[s_off + 2]), bf16_to_f32(k_new[s_off + 3])
    };
    kvarn::fwht_warp<128>(kr, lane);

    float vr[4] = {
        bf16_to_f32(v_new[s_off + 0]), bf16_to_f32(v_new[s_off + 1]),
        bf16_to_f32(v_new[s_off + 2]), bf16_to_f32(v_new[s_off + 3])
    };
    kvarn::fwht_warp<128>(vr, lane);

    if (pos < 128) {
        const size_t d_off = static_cast<size_t>(pos) * kv_stride + hk * 128 + lane * 4;
        st_f32x4_as_bf16(k_sink + d_off, make_float4(kr[0], kr[1], kr[2], kr[3]));
        st_f32x4_as_bf16(v_sink + d_off, make_float4(vr[0], vr[1], vr[2], vr[3]));
    } else {
        const size_t d_off = static_cast<size_t>(pos & 255) * kv_stride + hk * 128 + lane * 4;
        st_f32x4_as_bf16(k_tail + d_off, make_float4(kr[0], kr[1], kr[2], kr[3]));
        st_f32x4_as_bf16(v_tail + d_off, make_float4(vr[0], vr[1], vr[2], vr[3]));
    }
}

// Graph-capturable conditional tail flush: runs only when (pos0 >= 128) and a 128-token tile completes.
template <int V_BITS>
__global__ __launch_bounds__(256)
void kvarn_flush_tail_if_full_dpos_kernel(
    const __nv_bfloat16* __restrict__ k_tail,
    const __nv_bfloat16* __restrict__ v_tail,
    float* __restrict__ rot_scratch,
    uint8_t* __restrict__ kvarn_tiles,
    const int32_t* __restrict__ d_pos,
    int num_tokens,
    int num_kv_heads,
    int cache_slots)
{
    const int pos0 = *d_pos;
    const int end_pos = pos0 + num_tokens;
    const int tile0 = pos0 >> 7;
    const int tile_end = end_pos >> 7;
    if (tile0 < 1 || tile_end <= tile0 || (tile0 * 128) >= cache_slots) return;

    constexpr int D = 128;
    constexpr int G = kvarn::KVARN_GROUP;
    constexpr int V = D / 32;
    constexpr kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, V_BITS);

    const int hk   = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kv_stride = num_kv_heads * D;

    float* rot = rot_scratch + static_cast<size_t>(hk) * G * D;
    uint8_t* tile_out = kvarn_tiles
        + (static_cast<size_t>(tile0) * num_kv_heads + hk) * L.tile_bytes;

    const int tail_half_off = (tile0 & 1) * 128;
    const __nv_bfloat16* k_tile_in = k_tail + static_cast<size_t>(tail_half_off) * kv_stride + static_cast<size_t>(hk) * D;
    const __nv_bfloat16* v_tile_in = v_tail + static_cast<size_t>(tail_half_off) * kv_stride + static_cast<size_t>(hk) * D;

    __shared__ float s_col[D];
    __shared__ float s_row[G];
    __shared__ float log_sc[D];
    __shared__ float log_sr[G];
    __shared__ float sc_best[D];
    __shared__ float sr_best[G];
    __shared__ float tmp_std[D];
    __shared__ float warp_red[16];
    __shared__ float rtn_scale_s[D];
    __shared__ float rtn_zp_s[D];

    // 1. KEY PATH (k_tail is already Hadamard-rotated)
    for (int r = warp; r < G; r += 8) {
        const __nv_bfloat16* row_in = k_tile_in + static_cast<size_t>(r) * kv_stride;
        float* row_out = rot + r * D;
#pragma unroll
        for (int i = 0; i < V; ++i) row_out[lane * V + i] = bf16_to_f32(row_in[lane * V + i]);
    }
    __syncthreads();

    kvarn::kvarn_sinkhorn_cta<D>(rot, s_col, s_row, log_sc, log_sr, sc_best, sr_best, tmp_std, warp_red);

    if (tid < D) {
        const float sc = sc_best[tid];
        const float inv_sc = 1.0f / sc;
        float lo = 1e30f, hi = -1e30f;
        for (int r = 0; r < G; ++r) {
            float bal = rot[r * D + tid] * inv_sc / sr_best[r];
            lo = fminf(lo, bal);
            hi = fmaxf(hi, bal);
        }
        float scale = fmaxf((hi - lo) / 15.0f, 1e-10f);
        rtn_scale_s[tid] = scale;
        rtn_zp_s[tid]    = lo;
        reinterpret_cast<half*>(tile_out + L.k_s_col_off)[tid] = __float2half(sc * scale);
        reinterpret_cast<half*>(tile_out + L.k_zp_off)[tid]    = __float2half(sc * lo);
    }
    if (tid < G) {
        reinterpret_cast<half*>(tile_out + L.k_s_row_off)[tid] = __float2half(sr_best[tid]);
    }
    __syncthreads();

    uint8_t* k_packed_base = tile_out + L.k_packed_off;
    for (int r = warp; r < G; r += 8) {
        const float inv_sr = 1.0f / sr_best[r];
        const float* row_rot = rot + r * D;
        uint8_t* dst_row = k_packed_base + r * L.k_row_bytes;
        uint32_t qv[V];
#pragma unroll
        for (int i = 0; i < V; ++i) {
            const int d = lane * V + i;
            float bal = row_rot[d] * inv_sr / sc_best[d];
            float qf  = rintf((bal - rtn_zp_s[d]) / rtn_scale_s[d]);
            qv[i] = static_cast<uint32_t>(fminf(fmaxf(qf, 0.0f), 15.0f));
        }
        uint16_t packed = static_cast<uint16_t>(
            qv[0] | (qv[1] << 4) | (qv[2] << 8) | (qv[3] << 12));
        reinterpret_cast<uint16_t*>(dst_row)[lane] = packed;
    }
    __syncthreads();

    // 2. VALUE PATH (v_tail is already Hadamard-rotated)
    for (int r = warp; r < G; r += 8) {
        const __nv_bfloat16* row_in = v_tile_in + static_cast<size_t>(r) * kv_stride;
        float* row_out = rot + r * D;
#pragma unroll
        for (int i = 0; i < V; ++i) row_out[lane * V + i] = bf16_to_f32(row_in[lane * V + i]);
    }
    __syncthreads();

    kvarn::kvarn_sinkhorn_cta<D>(rot, s_col, s_row, log_sc, log_sr, sc_best, sr_best, tmp_std, warp_red);

    if (tid < D) {
        reinterpret_cast<half*>(tile_out + L.v_s_col_off)[tid] = __float2half(sc_best[tid]);
    }
    __syncthreads();

    constexpr float v_qmax = float((1 << V_BITS) - 1);
    uint8_t* v_packed_base = tile_out + L.v_packed_off;
    half* v_s_row_out = reinterpret_cast<half*>(tile_out + L.v_s_row_off);
    half* v_zp_out    = reinterpret_cast<half*>(tile_out + L.v_zp_off);
    for (int r = warp; r < G; r += 8) {
        const float sr = sr_best[r];
        const float inv_sr = 1.0f / sr;
        const float* row_rot = rot + r * D;
        float bal[V];
        float lo = 1e30f, hi = -1e30f;
#pragma unroll
        for (int i = 0; i < V; ++i) {
            const int d = lane * V + i;
            bal[i] = row_rot[d] * inv_sr / sc_best[d];
            lo = fminf(lo, bal[i]);
            hi = fmaxf(hi, bal[i]);
        }
        lo = kvarn::kv_warp_min(lo);
        hi = kvarn::kv_warp_max(hi);
        const float scale = fmaxf((hi - lo) / v_qmax, 1e-10f);
        const float inv_scale = 1.0f / scale;
        if (lane == 0) {
            v_s_row_out[r] = __float2half(sr * scale);
            v_zp_out[r]    = __float2half(sr * lo);
        }
        uint32_t qv[V];
#pragma unroll
        for (int i = 0; i < V; ++i) {
            float qf = rintf((bal[i] - lo) * inv_scale);
            qv[i] = static_cast<uint32_t>(fminf(fmaxf(qf, 0.0f), v_qmax));
        }
        uint8_t* dst_row = v_packed_base + r * L.v_row_bytes;
        if constexpr (V_BITS == 2) {
            dst_row[lane] = static_cast<uint8_t>(
                qv[0] | (qv[1] << 2) | (qv[2] << 4) | (qv[3] << 6));
        } else {
            reinterpret_cast<uint16_t*>(dst_row)[lane] = static_cast<uint16_t>(
                qv[0] | (qv[1] << 4) | (qv[2] << 8) | (qv[3] << 12));
        }
    }
}

// Helper: accumulate rotated BF16 KV slice [pos_base, pos_base + count) in Hadamard space.
__device__ __forceinline__ void kvarn_accum_bf16_slice(
    const float (&q_rot)[4],
    const __nv_bfloat16* __restrict__ k_buf,
    const __nv_bfloat16* __restrict__ v_buf,
    const __nv_bfloat16* __restrict__ rel_row,
    const float* __restrict__ kv_logit_bias,
    int pos_base,
    int count,
    int ring_mask,
    int pos_q,
    int rel_extent,
    int kvh,
    int num_kv_heads,
    int lane,
    float& m_val,
    float& l_val,
    float (&o_acc)[4])
{
    constexpr float INV_SQRT128 = 0.08838834764831844f;
    const int kv_stride = num_kv_heads * 128;
    for (int j = 0; j < count; ++j) {
        const int pos_k = pos_base + j;
        const int dist  = pos_q - pos_k;
        if (dist < 0) break;
        const int slot = pos_k & ring_mask;
        const size_t off = static_cast<size_t>(slot) * kv_stride + kvh * 128 + lane * 4;
        float k0 = bf16_to_f32(k_buf[off + 0]);
        float k1 = bf16_to_f32(k_buf[off + 1]);
        float k2 = bf16_to_f32(k_buf[off + 2]);
        float k3 = bf16_to_f32(k_buf[off + 3]);
        float dot = q_rot[0] * k0 + q_rot[1] * k1 + q_rot[2] * k2 + q_rot[3] * k3;
        float score = warp_sum(dot) * INV_SQRT128;
        if (dist < rel_extent) score += bf16_to_f32(rel_row[dist]);
        if (kv_logit_bias) score += kv_logit_bias[pos_k];

        const float m_new = fmaxf(m_val, score);
        const float alpha = (m_val == -FLT_MAX) ? 0.0f : __expf(m_val - m_new);
        const float p     = __expf(score - m_new);
        l_val    = l_val * alpha + p;
        o_acc[0] = o_acc[0] * alpha + p * bf16_to_f32(v_buf[off + 0]);
        o_acc[1] = o_acc[1] * alpha + p * bf16_to_f32(v_buf[off + 1]);
        o_acc[2] = o_acc[2] * alpha + p * bf16_to_f32(v_buf[off + 2]);
        o_acc[3] = o_acc[3] * alpha + p * bf16_to_f32(v_buf[off + 3]);
        m_val    = m_new;
    }
}

// Helper: accumulate one KVarN quantized tile (128 tokens, `valid_cnt` <= 128) in Hadamard space.
template <int V_BITS>
__device__ __forceinline__ void kvarn_accum_tile_d128(
    const float (&q_rot)[4],
    const uint8_t* __restrict__ tile,
    const __nv_bfloat16* __restrict__ rel_row,
    const float* __restrict__ kv_logit_bias,
    int tile_pos_base,
    int valid_cnt,
    int pos_q,
    int rel_extent,
    int lane,
    float* __restrict__ s_scores,
    float& m_val,
    float& l_val,
    float (&o_rot)[4])
{
    constexpr int D = 128;
    constexpr kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, V_BITS);
    constexpr float INV_SQRT128 = 0.08838834764831844f;

    const half* k_s_col = reinterpret_cast<const half*>(tile + L.k_s_col_off);
    const half* k_zp    = reinterpret_cast<const half*>(tile + L.k_zp_off);
    const half* k_s_row = reinterpret_cast<const half*>(tile + L.k_s_row_off);
    const uint8_t* k_pk = tile + L.k_packed_off;

    const half* v_s_col = reinterpret_cast<const half*>(tile + L.v_s_col_off);
    const half* v_s_row = reinterpret_cast<const half*>(tile + L.v_s_row_off);
    const half* v_zp    = reinterpret_cast<const half*>(tile + L.v_zp_off);
    const uint8_t* v_pk = tile + L.v_packed_off;

    float q_scaled[4];
    float zp_part = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane * 4 + i;
        q_scaled[i] = q_rot[i] * __half2float(k_s_col[d]);
        zp_part    += q_rot[i] * __half2float(k_zp[d]);
    }
    const float q_zp_bias = warp_sum(zp_part);

    float tile_max = -FLT_MAX;
    for (int g = 0; g < valid_cnt; ++g) {
        const int pos_k = tile_pos_base + g;
        const int dist  = pos_q - pos_k;
        float dot = warp_sum(kvarn::kvarn_dot_k4_lane<D>(k_pk + g * L.k_row_bytes, q_scaled, lane));
        float s   = __half2float(k_s_row[g]) * (dot + q_zp_bias) * INV_SQRT128;
        if (dist < rel_extent) s += bf16_to_f32(rel_row[dist]);
        if (kv_logit_bias) s += kv_logit_bias[pos_k];
        if (lane == 0) s_scores[g] = s;
        tile_max  = fmaxf(tile_max, s);
    }
    __syncwarp();

    const float m_new = fmaxf(m_val, tile_max);
    const float alpha = (m_val == -FLT_MAX) ? 0.0f : __expf(m_val - m_new);
    l_val *= alpha;
#pragma unroll
    for (int i = 0; i < 4; ++i) o_rot[i] *= alpha;

    float tile_v_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float tile_zp_sum = 0.0f;
    float tile_l = 0.0f;
    for (int g = 0; g < valid_cnt; ++g) {
        const float p = __expf(s_scores[g] - m_new);
        tile_l += p;
        const float w_scaled = p * __half2float(v_s_row[g]);
        tile_zp_sum += p * __half2float(v_zp[g]);
        kvarn::kvarn_acc_v_lane<D, V_BITS>(v_pk + g * L.v_row_bytes, w_scaled, tile_v_acc, lane);
    }
    __syncwarp();

    l_val += tile_l;
    m_val  = m_new;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane * 4 + i;
        o_rot[i] += __half2float(v_s_col[d]) * (tile_v_acc[i] + tile_zp_sum);
    }
}

// Split-K Decode / Speculative Verify attention kernel for Inkling-2 Global KVarN (D=128).
// Grid: (num_kv_heads, num_splits, num_tokens), Block: gqa * 32 (one warp per Q head in group).
// Writes original-space partials [m, l, o[0..127]] to `split_scratch`, compatible with
// `inkling2_attention_d128_gqa_reduce_kernel`.
template <int V_BITS>
__global__ void inkling2_attention_d128_kvarn_split_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_sink,
    const __nv_bfloat16* __restrict__ v_sink,
    const __nv_bfloat16* __restrict__ k_tail,
    const __nv_bfloat16* __restrict__ v_tail,
    const uint8_t* __restrict__ kvarn_tiles,
    const __nv_bfloat16* __restrict__ rel_logits,
    float* __restrict__ split_scratch,
    int num_tokens,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int num_splits,
    const float* __restrict__ kv_logit_bias)
{
    constexpr int D = 128;
    constexpr kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, V_BITS);

    const int kvh  = blockIdx.x;
    const int sp   = blockIdx.y;
    const int t    = blockIdx.z;
    const int gqa  = num_q_heads / num_kv_heads;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= gqa || t >= num_tokens) return;

    const int qh       = kvh * gqa + warp;
    const int base_pos = d_pos ? *d_pos : start_pos;
    const int pos_q    = base_pos + t;
    const int total_end = base_pos + num_tokens;
    const int num_full_tiles = total_end >> 7; // tiles [0 .. num_full_tiles - 1] are complete (tile 0 = sink)

    const __nv_bfloat16* q_row = q + (static_cast<size_t>(t) * num_q_heads + qh) * D + lane * 4;
    float q_orig[4] = {
        bf16_to_f32(q_row[0]), bf16_to_f32(q_row[1]),
        bf16_to_f32(q_row[2]), bf16_to_f32(q_row[3])
    };
    float q_rot[4] = {q_orig[0], q_orig[1], q_orig[2], q_orig[3]};
    kvarn::fwht_warp<D>(q_rot, lane);

    const __nv_bfloat16* rel_row = rel_logits + (static_cast<size_t>(t) * num_q_heads + qh) * rel_extent;

    // 1. KVarN quantized tiles assigned to this split (tiles 1 .. min(pos_q/128, num_full_tiles-1))
    __shared__ float s_scores[16][kvarn::KVARN_GROUP];
    float* warp_scores = s_scores[warp];
    float m_q = -FLT_MAX;
    float l_q = 0.0f;
    float o_q[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int max_q_tile = min(pos_q >> 7, num_full_tiles - 1);
    for (int tile_id = 1 + sp; tile_id <= max_q_tile; tile_id += num_splits) {
        const int tile_base = tile_id << 7;
        const int valid_cnt = min(128, pos_q + 1 - tile_base);
        const uint8_t* tile_ptr = kvarn_tiles
            + (static_cast<size_t>(tile_id) * num_kv_heads + kvh) * L.tile_bytes;
        kvarn_accum_tile_d128<V_BITS>(
            q_rot, tile_ptr, rel_row, kv_logit_bias,
            tile_base, valid_cnt, pos_q, rel_extent, lane, warp_scores, m_q, l_q, o_q);
    }

    // 2. Split 0 also covers rotated BF16 sink tile 0 and active rotated BF16 tail ring (all in Hadamard space)
    if (sp == 0) {
        const int sink_cnt = min(pos_q + 1, 128);
        kvarn_accum_bf16_slice(
            q_rot, k_sink, v_sink, rel_row, kv_logit_bias,
            0, sink_cnt, 127, pos_q, rel_extent, kvh, num_kv_heads, lane, m_q, l_q, o_q);
        if (num_full_tiles >= 1) {
            const int tail_base = num_full_tiles << 7;
            if (pos_q >= tail_base) {
                const int tail_cnt = pos_q + 1 - tail_base;
                kvarn_accum_bf16_slice(
                    q_rot, k_tail, v_tail, rel_row, kv_logit_bias,
                    tail_base, tail_cnt, 255, pos_q, rel_extent, kvh, num_kv_heads, lane, m_q, l_q, o_q);
            }
        }
    }

    // Single inverse FWHT converts the combined split output back to original space
    if (l_q > 0.0f) {
        kvarn::fwht_warp<D>(o_q, lane);
    }

    const size_t slot = (static_cast<size_t>(t) * num_q_heads + qh) * num_splits + sp;
    float* dst = split_scratch + slot * 130;
    if (lane == 0) {
        dst[0] = m_q;
        dst[1] = l_q;
    }
    dst[2 + lane * 4 + 0] = o_q[0];
    dst[2 + lane * 4 + 1] = o_q[1];
    dst[2 + lane * 4 + 2] = o_q[2];
    dst[2 + lane * 4 + 3] = o_q[3];
}

// Prefill causal attention kernel for Inkling-2 Global KVarN (D=128).
// Grid: (num_q_heads, num_tokens), Block: 32 (1 warp per (q_head, query_token)).
template <int V_BITS>
__global__ void inkling2_attention_d128_kvarn_prefill_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_sink,
    const __nv_bfloat16* __restrict__ v_sink,
    const __nv_bfloat16* __restrict__ k_tail,
    const __nv_bfloat16* __restrict__ v_tail,
    const uint8_t* __restrict__ kvarn_tiles,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int start_pos,
    int num_tokens,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    const float* __restrict__ kv_logit_bias)
{
    constexpr int D = 128;
    constexpr kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, V_BITS);

    const int qh   = blockIdx.x;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;
    const int gqa  = num_q_heads / num_kv_heads;
    const int kvh  = qh / gqa;
    const int pos_q = start_pos + t;
    const int total_end = start_pos + num_tokens;
    const int num_full_tiles = total_end >> 7;

    const __nv_bfloat16* q_row = q + (static_cast<size_t>(t) * num_q_heads + qh) * D + lane * 4;
    float q_orig[4] = {
        bf16_to_f32(q_row[0]), bf16_to_f32(q_row[1]),
        bf16_to_f32(q_row[2]), bf16_to_f32(q_row[3])
    };
    float q_rot[4] = {q_orig[0], q_orig[1], q_orig[2], q_orig[3]};
    kvarn::fwht_warp<D>(q_rot, lane);

    const __nv_bfloat16* rel_row = rel_logits + (static_cast<size_t>(t) * num_q_heads + qh) * rel_extent;

    float m_val = -FLT_MAX;
    float l_val = 0.0f;
    float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // 1. Quantized KVarN tiles 1 .. min(pos_q/128, num_full_tiles-1)
    __shared__ float s_scores[kvarn::KVARN_GROUP];
    const int max_q_tile = min(pos_q >> 7, num_full_tiles - 1);
    for (int tile_id = 1; tile_id <= max_q_tile; ++tile_id) {
        const int tile_base = tile_id << 7;
        const int valid_cnt = min(128, pos_q + 1 - tile_base);
        const uint8_t* tile_ptr = kvarn_tiles
            + (static_cast<size_t>(tile_id) * num_kv_heads + kvh) * L.tile_bytes;
        kvarn_accum_tile_d128<V_BITS>(
            q_rot, tile_ptr, rel_row, kv_logit_bias,
            tile_base, valid_cnt, pos_q, rel_extent, lane, s_scores, m_val, l_val, o_acc);
    }
    // 2. Rotated BF16 sink tile 0 (all in Hadamard space)
    kvarn_accum_bf16_slice(
        q_rot, k_sink, v_sink, rel_row, kv_logit_bias,
        0, min(pos_q + 1, 128), 127, pos_q, rel_extent, kvh, num_kv_heads, lane, m_val, l_val, o_acc);

    // 3. Rotated BF16 active tail ring (if any)
    if (num_full_tiles >= 1) {
        const int tail_base = num_full_tiles << 7;
        if (pos_q >= tail_base) {
            kvarn_accum_bf16_slice(
                q_rot, k_tail, v_tail, rel_row, kv_logit_bias,
                tail_base, pos_q + 1 - tail_base, 255, pos_q, rel_extent, kvh, num_kv_heads, lane, m_val, l_val, o_acc);
        }
    }

    if (l_val > 0.0f) {
        kvarn::fwht_warp<D>(o_acc, lane);
    }

    // 4. Merge learned attention sink logit and write BF16 output
    const float sink_logit = bf16_to_f32(sinks[static_cast<size_t>(t) * num_q_heads + qh]);
    const float m_final = fmaxf(m_val, sink_logit);
    const float sc_o    = (l_val > 0.0f) ? __expf(m_val - m_final) : 0.0f;
    const float l_final = l_val * sc_o + __expf(sink_logit - m_final);
    const float inv_l   = (l_final > 0.0f) ? (sc_o / l_final) : 0.0f;

    __nv_bfloat16* o_row = out + (static_cast<size_t>(t) * num_q_heads + qh) * D + lane * 4;
    st_f32x4_as_bf16(o_row, make_float4(o_acc[0] * inv_l, o_acc[1] * inv_l, o_acc[2] * inv_l, o_acc[3] * inv_l));
}

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
// RDNA3.5 WMMA FlashAttention Prefill for Inkling-2 Global KVarN (D=128, K4V2 / K4V4).
// Grid: (num_q_heads, ceil(num_tokens/64)), Block: 128 (4 Wave32 warps).
// Rotates Q once via FWHT, dequantizes KVarN 64-token half-tiles directly into LDS for WMMA,
// and un-rotates O once via FWHT at the end (~50x faster than scalar prefill, never trips TDR).
template <int V_BITS>
__global__ __launch_bounds__(128)
void inkling2_flash_attn_wmma_kvarn_d128_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_sink,
    const __nv_bfloat16* __restrict__ v_sink,
    const __nv_bfloat16* __restrict__ k_tail,
    const __nv_bfloat16* __restrict__ v_tail,
    const uint8_t* __restrict__ kvarn_tiles,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ sinks,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int start_pos,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    const float* __restrict__ kv_logit_bias)
{
    constexpr int D = 128;
    constexpr kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(D, 4, V_BITS);
    constexpr float INV_SQRT128 = 0.08838834764831844f;

    const int qh = blockIdx.x;
    const int q_blk = blockIdx.y * 64;
    if (q_blk >= num_tokens) return;
    const int q_cnt = min(64, num_tokens - q_blk);
    const int gqa = num_q_heads / num_kv_heads;
    const int kvh = qh / gqa;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    __shared__ union {
        __nv_bfloat16 k[64][136];
        __nv_bfloat16 vt[128][72];
    } s_kv;
    __shared__ __nv_bfloat16 s_p[64][72];
    __shared__ float s_kbias[64];

    const int ld_r0 = tid >> 4;   // 0..7
    const int ld_d8 = tid & 15;   // 0..15 -> 8 elems/thread

    // 1. Load Q[64][128] into s_kv.k and Hadamard-rotate all 64 rows in-place
    for (int r = warp; r < 64; r += 4) {
        const int t_idx = q_blk + min(r, q_cnt - 1);
        const __nv_bfloat16* q_row = q + (static_cast<size_t>(t_idx) * num_q_heads + qh) * D + lane * 4;
        float qr[4] = {
            bf16_to_f32(q_row[0]), bf16_to_f32(q_row[1]),
            bf16_to_f32(q_row[2]), bf16_to_f32(q_row[3])
        };
        kvarn::fwht_warp<D>(qr, lane);
        st_f32x4_as_bf16(&s_kv.k[r][lane * 4], make_float4(qr[0], qr[1], qr[2], qr[3]));
    }
    __syncthreads();

    fa_bf16x16_t q_frag[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        q_frag[d] = fa_ld_bf16x16(&s_kv.k[warp * 16 + l16][d * 16]);
    }
    __syncthreads();

    const int q_local = warp * 16 + l16;
    const int q_tok = q_blk + q_local;
    const bool q_valid = (q_tok < num_tokens);
    const int pos_q = start_pos + q_tok;
    const __nv_bfloat16* rel_row = q_valid
        ? (rel_logits + (static_cast<size_t>(q_tok) * num_q_heads + qh) * rel_extent)
        : nullptr;

    float m_row = -FLT_MAX;
    float l_row = 0.0f;
    fa_f32x8_t o_acc[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) o_acc[d] = {0,0,0,0,0,0,0,0};

    const int k_max = start_pos + q_blk + q_cnt - 1;
    const int total_end = start_pos + num_tokens;
    const int num_full_tiles = total_end >> 7;
    const int kv_stride = num_kv_heads * D;

    for (int k0 = 0; k0 <= k_max; k0 += 64) {
        const int k_cnt = min(64, k_max - k0 + 1);
        const int tile_id = k0 >> 7;
        const int half_off = k0 & 64; // 0 or 64
        const bool is_sink = (tile_id == 0);
        const bool is_quant = (!is_sink && tile_id < num_full_tiles);
        const uint8_t* tile_ptr = is_quant
            ? (kvarn_tiles + (static_cast<size_t>(tile_id) * num_kv_heads + kvh) * L.tile_bytes)
            : nullptr;

        if (tid < 64) {
            s_kbias[tid] = (kv_logit_bias && tid < k_cnt) ? kv_logit_bias[k0 + tid] : 0.0f;
        }

        // 2. Load / dequantize K[64][128] into s_kv.k (already in Hadamard basis)
        const int d_base = ld_d8 * 8;
        if (is_quant) {
            const half* k_s_col = reinterpret_cast<const half*>(tile_ptr + L.k_s_col_off);
            const half* k_zp    = reinterpret_cast<const half*>(tile_ptr + L.k_zp_off);
            const half* k_s_row = reinterpret_cast<const half*>(tile_ptr + L.k_s_row_off);
            const uint8_t* k_pk = tile_ptr + L.k_packed_off;
            float sc8[8], zp8[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sc8[j] = __half2float(k_s_col[d_base + j]);
                zp8[j] = __half2float(k_zp[d_base + j]);
            }
#pragma unroll
            for (int pass = 0; pass < 8; ++pass) {
                const int r = pass * 8 + ld_r0;
                const int g = half_off + min(r, k_cnt - 1);
                const uint32_t kp = reinterpret_cast<const uint32_t*>(k_pk + g * L.k_row_bytes)[ld_d8];
                const float sr = __half2float(k_s_row[g]);
                __nv_bfloat16 out8[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float qk = float((kp >> (j * 4)) & 0xFu);
                    out8[j] = f32_to_bf16((qk * sc8[j] + zp8[j]) * sr);
                }
                *reinterpret_cast<uint4*>(&s_kv.k[r][d_base]) = *reinterpret_cast<const uint4*>(out8);
            }
        } else {
            const __nv_bfloat16* k_buf = is_sink ? k_sink : k_tail;
            const int ring_mask = is_sink ? 127 : 255;
#pragma unroll
            for (int pass = 0; pass < 8; ++pass) {
                const int r = pass * 8 + ld_r0;
                const int pos_k = k0 + min(r, k_cnt - 1);
                const int slot = pos_k & ring_mask;
                const uint4* k8 = reinterpret_cast<const uint4*>(k_buf + static_cast<size_t>(slot) * kv_stride + kvh * D);
                *reinterpret_cast<uint4*>(&s_kv.k[r][d_base]) = k8[ld_d8];
            }
        }
        __syncthreads();

        // 3. S^T = K @ Q^T via WMMA
        fa_f32x8_t s_acc[4];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) s_acc[kt] = {0,0,0,0,0,0,0,0};
#pragma unroll
        for (int d = 0; d < 8; ++d) {
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const fa_bf16x16_t k_frag = fa_ld_bf16x16(&s_kv.k[kt * 16 + l16][d * 16]);
                s_acc[kt] = fa_wmma_16x16x16(k_frag, q_frag[d], s_acc[kt]);
            }
        }
        __syncthreads();

        // 4. Online softmax + relative bias + causal mask
        float tile_max = -FLT_MAX;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k_off = kt * 16 + 2 * i + hi;
                const int pos_k = k0 + k_off;
                const int dist = pos_q - pos_k;
                if (q_valid && k_off < k_cnt && pos_k <= pos_q) {
                    float sc = s_acc[kt][i] * INV_SQRT128;
                    if (dist >= 0 && dist < rel_extent) sc += bf16_to_f32(rel_row[dist]);
                    sc += s_kbias[k_off];
                    s_acc[kt][i] = sc;
                    if (sc > tile_max) tile_max = sc;
                } else {
                    s_acc[kt][i] = -FLT_MAX;
                }
            }
        }
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xFFFFFFFFu, tile_max, 16));

        const float m_new = fmaxf(m_row, tile_max);
        const float alpha = (m_row == -FLT_MAX) ? 0.0f : expf(m_row - m_new);

        float tile_sum = 0.0f;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k_off = kt * 16 + 2 * i + hi;
                float p = (s_acc[kt][i] > -1e30f) ? expf(s_acc[kt][i] - m_new) : 0.0f;
                tile_sum += p;
                s_p[q_local][k_off] = f32_to_bf16(p);
            }
        }
        tile_sum += __shfl_xor_sync(0xFFFFFFFFu, tile_sum, 16);

        if (alpha != 1.0f) {
#pragma unroll
            for (int d = 0; d < 8; ++d) {
#pragma unroll
                for (int i = 0; i < 8; ++i) o_acc[d][i] *= alpha;
            }
        }
        l_row = l_row * alpha + tile_sum;
        m_row = m_new;

        // 5. Load / dequantize V[64][128] transposed into s_kv.vt[128][64]
        if (is_quant) {
            const half* v_s_col = reinterpret_cast<const half*>(tile_ptr + L.v_s_col_off);
            const half* v_s_row = reinterpret_cast<const half*>(tile_ptr + L.v_s_row_off);
            const half* v_zp    = reinterpret_cast<const half*>(tile_ptr + L.v_zp_off);
            const uint8_t* v_pk = tile_ptr + L.v_packed_off;
            float sc8[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) sc8[j] = __half2float(v_s_col[d_base + j]);
#pragma unroll
            for (int pass = 0; pass < 8; ++pass) {
                const int r = pass * 8 + ld_r0;
                const int g = half_off + min(r, k_cnt - 1);
                const float sr = __half2float(v_s_row[g]);
                const float zp = __half2float(v_zp[g]);
                if constexpr (V_BITS == 2) {
                    const uint16_t vp = reinterpret_cast<const uint16_t*>(v_pk + g * L.v_row_bytes)[ld_d8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float qv = float((vp >> (j * 2)) & 0x3u);
                        s_kv.vt[d_base + j][r] = f32_to_bf16((qv * sr + zp) * sc8[j]);
                    }
                } else {
                    const uint32_t vp = reinterpret_cast<const uint32_t*>(v_pk + g * L.v_row_bytes)[ld_d8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float qv = float((vp >> (j * 4)) & 0xFu);
                        s_kv.vt[d_base + j][r] = f32_to_bf16((qv * sr + zp) * sc8[j]);
                    }
                }
            }
        } else {
            const __nv_bfloat16* v_buf = is_sink ? v_sink : v_tail;
            const int ring_mask = is_sink ? 127 : 255;
#pragma unroll
            for (int pass = 0; pass < 8; ++pass) {
                const int r = pass * 8 + ld_r0;
                const int pos_k = k0 + min(r, k_cnt - 1);
                const int slot = pos_k & ring_mask;
                const uint4* v8 = reinterpret_cast<const uint4*>(v_buf + static_cast<size_t>(slot) * kv_stride + kvh * D);
                const uint4 vv = v8[ld_d8];
                const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vv);
#pragma unroll
                for (int j = 0; j < 8; ++j) s_kv.vt[d_base + j][r] = vb[j];
            }
        }
        __syncthreads();

        // 6. O^T += V^T @ P^T via WMMA
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const fa_bf16x16_t p_frag = fa_ld_bf16x16(&s_p[q_local][kt * 16]);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const fa_bf16x16_t v_frag = fa_ld_bf16x16(&s_kv.vt[d * 16 + l16][kt * 16]);
                o_acc[d] = fa_wmma_16x16x16(v_frag, p_frag, o_acc[d]);
            }
        }
        __syncthreads();
    }

    // 7. Normalize with sink logit -> stage into s_kv.k -> inverse FWHT -> store out
    if (q_valid) {
        const float sink_logit = bf16_to_f32(sinks[static_cast<size_t>(q_tok) * num_q_heads + qh]);
        const float m_final = fmaxf(m_row, sink_logit);
        const float o_sc = (m_row == -FLT_MAX) ? 0.0f : expf(m_row - m_final);
        const float l_final = l_row * o_sc + expf(sink_logit - m_final);
        const float inv_l = (l_final > 0.0f) ? (o_sc / l_final) : 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_kv.k[q_local][d * 16 + 2 * i + hi] = f32_to_bf16(o_acc[d][i] * inv_l);
            }
        }
    }
    __syncthreads();

    for (int r = warp; r < q_cnt; r += 4) {
        float orot[4] = {
            bf16_to_f32(s_kv.k[r][lane * 4 + 0]), bf16_to_f32(s_kv.k[r][lane * 4 + 1]),
            bf16_to_f32(s_kv.k[r][lane * 4 + 2]), bf16_to_f32(s_kv.k[r][lane * 4 + 3])
        };
        kvarn::fwht_warp<D>(orot, lane);
        __nv_bfloat16* o_ptr = out + (static_cast<size_t>(q_blk + r) * num_q_heads + qh) * D + lane * 4;
        st_f32x4_as_bf16(o_ptr, make_float4(orot[0], orot[1], orot[2], orot[3]));
    }
}
#endif

} // namespace

void launch_kv_cache_write_kvarn(
    const __nv_bfloat16* k_new,
    const __nv_bfloat16* v_new,
    __nv_bfloat16* k_sink,
    __nv_bfloat16* v_sink,
    __nv_bfloat16* k_tail,
    __nv_bfloat16* v_tail,
    uint8_t* kvarn_tiles,
    float* rot_scratch,
    int max_batch_tiles,
    int num_tokens,
    int start_pos,
    int num_kv_heads,
    int cache_slots,
    kvarn::KVarNMode mode,
    cudaStream_t stream,
    const int32_t* d_pos)
{
    if (num_tokens <= 0 || mode == kvarn::KVarNMode::OFF) return;
    const int kv_stride = num_kv_heads * 128;
    const int v_bits = (mode == kvarn::KVarNMode::K4V2) ? 2 : 4;
    const kvarn::KVarNTileLayout L = kvarn::KVarNTileLayout::make(128, 4, v_bits);
    const size_t tile_stride = static_cast<size_t>(num_kv_heads) * L.tile_bytes;

    // Graph-capturable decode / verify path (d_pos != nullptr, num_tokens <= 8)
    if (d_pos != nullptr) {
        dim3 g_wr(num_tokens, num_kv_heads);
        kvarn_write_dpos_rot_kernel<<<g_wr, 32, 0, stream>>>(
            k_new, v_new, k_sink, v_sink, k_tail, v_tail, d_pos, num_kv_heads, cache_slots);
        dim3 g_fl(1, num_kv_heads);
        if (v_bits == 2) {
            kvarn_flush_tail_if_full_dpos_kernel<2><<<g_fl, 256, 0, stream>>>(
                k_tail, v_tail, rot_scratch, kvarn_tiles, d_pos, num_tokens, num_kv_heads, cache_slots);
        } else {
            kvarn_flush_tail_if_full_dpos_kernel<4><<<g_fl, 256, 0, stream>>>(
                k_tail, v_tail, rot_scratch, kvarn_tiles, d_pos, num_tokens, num_kv_heads, cache_slots);
        }
        return;
    }

    // Host-known prefill path: process tokens in [start_pos, end_pos)
    int pos = start_pos;
    int rem = num_tokens;
    int src_off = 0;

    // 1. Tokens in sink tile 0 ([0..127]) -> Hadamard-rotated BF16
    if (pos < 128 && rem > 0) {
        const int cnt = std::min(rem, 128 - pos);
        dim3 g_wr(cnt, num_kv_heads);
        kvarn_rotate_copy_bf16_kernel<<<g_wr, 32, 0, stream>>>(
            k_new + static_cast<size_t>(src_off) * kv_stride,
            v_new + static_cast<size_t>(src_off) * kv_stride,
            k_sink, v_sink, pos, 127, num_kv_heads);
        pos     += cnt;
        src_off += cnt;
        rem     -= cnt;
    }

    // 2. Finish any pre-existing partial tile in rotated 256-slot tail ring
    if (rem > 0 && (pos & 127) != 0) {
        const int slot = pos & 127;
        const int cnt  = std::min(rem, 128 - slot);
        dim3 g_wr(cnt, num_kv_heads);
        kvarn_rotate_copy_bf16_kernel<<<g_wr, 32, 0, stream>>>(
            k_new + static_cast<size_t>(src_off) * kv_stride,
            v_new + static_cast<size_t>(src_off) * kv_stride,
            k_tail, v_tail, pos, 255, num_kv_heads);
        const int tile_id = pos >> 7;
        pos     += cnt;
        src_off += cnt;
        rem     -= cnt;
        if ((pos & 127) == 0 && (tile_id * 128) < cache_slots) {
            const int half_off = (tile_id & 1) * 128;
            dim3 grid(1, num_kv_heads);
            if (v_bits == 2) {
                kvarn::kvarn_quantize_tiles_kernel<128, 4, 2, __nv_bfloat16, true><<<grid, 256, 0, stream>>>(
                    k_tail + static_cast<size_t>(half_off) * kv_stride,
                    v_tail + static_cast<size_t>(half_off) * kv_stride,
                    kv_stride, 128, rot_scratch, kvarn_tiles, tile_stride, L.tile_bytes, tile_id);
            } else {
                kvarn::kvarn_quantize_tiles_kernel<128, 4, 4, __nv_bfloat16, true><<<grid, 256, 0, stream>>>(
                    k_tail + static_cast<size_t>(half_off) * kv_stride,
                    v_tail + static_cast<size_t>(half_off) * kv_stride,
                    kv_stride, 128, rot_scratch, kvarn_tiles, tile_stride, L.tile_bytes, tile_id);
            }
        }
    }

    // 3. Batch-quantize all full 128-token tiles directly from unrotated k_new/v_new
    const int max_tiles = cache_slots >> 7;
    while (rem >= 128) {
        const int avail_tiles = rem >> 7;
        const int batch_tiles = std::min(avail_tiles, std::max(1, max_batch_tiles));
        const int tile_id = pos >> 7;
        const int safe_tiles = (tile_id >= 0 && tile_id < max_tiles)
            ? std::min(batch_tiles, max_tiles - tile_id) : 0;
        if (safe_tiles > 0) {
            dim3 grid(safe_tiles, num_kv_heads);
            if (v_bits == 2) {
                kvarn::kvarn_quantize_tiles_kernel<128, 4, 2, __nv_bfloat16, false><<<grid, 256, 0, stream>>>(
                    k_new + static_cast<size_t>(src_off) * kv_stride,
                    v_new + static_cast<size_t>(src_off) * kv_stride,
                    kv_stride, 128, rot_scratch, kvarn_tiles, tile_stride, L.tile_bytes, tile_id);
            } else {
                kvarn::kvarn_quantize_tiles_kernel<128, 4, 4, __nv_bfloat16, false><<<grid, 256, 0, stream>>>(
                    k_new + static_cast<size_t>(src_off) * kv_stride,
                    v_new + static_cast<size_t>(src_off) * kv_stride,
                    kv_stride, 128, rot_scratch, kvarn_tiles, tile_stride, L.tile_bytes, tile_id);
            }
        }
        const int cnt = batch_tiles * 128;
        pos     += cnt;
        src_off += cnt;
        rem     -= cnt;
    }

    // 4. Write trailing partial tokens (< 128) into rotated 256-slot tail ring
    if (rem > 0) {
        dim3 g_wr(rem, num_kv_heads);
        kvarn_rotate_copy_bf16_kernel<<<g_wr, 32, 0, stream>>>(
            k_new + static_cast<size_t>(src_off) * kv_stride,
            v_new + static_cast<size_t>(src_off) * kv_stride,
            k_tail, v_tail, pos, 255, num_kv_heads);
    }
}

void launch_inkling2_attention_kvarn(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k_sink,
    const __nv_bfloat16* v_sink,
    const __nv_bfloat16* k_tail,
    const __nv_bfloat16* v_tail,
    const uint8_t* kvarn_tiles,
    const __nv_bfloat16* rel_logits,
    const __nv_bfloat16* sinks,
    __nv_bfloat16* out,
    int num_tokens,
    int start_pos,
    int num_q_heads,
    int num_kv_heads,
    int rel_extent,
    int cache_slots,
    kvarn::KVarNMode mode,
    cudaStream_t stream,
    const int32_t* d_pos,
    float* split_scratch,
    const float* kv_logit_bias)
{
    (void)cache_slots;
    if (num_tokens <= 0 || mode == kvarn::KVarNMode::OFF) return;
    const int v_bits = (mode == kvarn::KVarNMode::K4V2) ? 2 : 4;
    const int gqa = (num_kv_heads > 0) ? (num_q_heads / num_kv_heads) : 1;

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (num_tokens >= 16 && d_pos == nullptr) {
        dim3 grid(num_q_heads, (num_tokens + 63) / 64);
        if (v_bits == 2) {
            inkling2_flash_attn_wmma_kvarn_d128_kernel<2><<<grid, 128, 0, stream>>>(
                q, k_sink, v_sink, k_tail, v_tail, kvarn_tiles, rel_logits, sinks, out,
                num_tokens, start_pos, num_q_heads, num_kv_heads, rel_extent, kv_logit_bias);
        } else {
            inkling2_flash_attn_wmma_kvarn_d128_kernel<4><<<grid, 128, 0, stream>>>(
                q, k_sink, v_sink, k_tail, v_tail, kvarn_tiles, rel_logits, sinks, out,
                num_tokens, start_pos, num_q_heads, num_kv_heads, rel_extent, kv_logit_bias);
        }
        return;
    }
#endif

    if (num_tokens <= 8 && gqa >= 1 && gqa <= 16 && (num_q_heads % num_kv_heads) == 0 && split_scratch != nullptr) {
        constexpr int S = 8;
        dim3 grid(num_kv_heads, S, num_tokens);
        const int block_threads = gqa * 32;
        if (v_bits == 2) {
            inkling2_attention_d128_kvarn_split_kernel<2><<<grid, block_threads, 0, stream>>>(
                q, k_sink, v_sink, k_tail, v_tail, kvarn_tiles, rel_logits, split_scratch,
                num_tokens, start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, S, kv_logit_bias);
        } else {
            inkling2_attention_d128_kvarn_split_kernel<4><<<grid, block_threads, 0, stream>>>(
                q, k_sink, v_sink, k_tail, v_tail, kvarn_tiles, rel_logits, split_scratch,
                num_tokens, start_pos, d_pos, num_q_heads, num_kv_heads, rel_extent, S, kv_logit_bias);
        }
        dim3 gr(num_q_heads, num_tokens);
        inkling2_attention_d128_gqa_reduce_kernel<<<gr, 32, 0, stream>>>(
            split_scratch, sinks, out, num_q_heads, S);
        return;
    }

    dim3 grid(num_q_heads, num_tokens);
    if (v_bits == 2) {
        inkling2_attention_d128_kvarn_prefill_kernel<2><<<grid, 32, 0, stream>>>(
            q, k_sink, v_sink, k_tail, v_tail, kvarn_tiles, rel_logits, sinks, out,
            start_pos, num_tokens, num_q_heads, num_kv_heads, rel_extent, kv_logit_bias);
    } else {
        inkling2_attention_d128_kvarn_prefill_kernel<4><<<grid, 32, 0, stream>>>(
            q, k_sink, v_sink, k_tail, v_tail, kvarn_tiles, rel_logits, sinks, out,
            start_pos, num_tokens, num_q_heads, num_kv_heads, rel_extent, kv_logit_bias);
    }
}

} // namespace inkling2
} // namespace hf
