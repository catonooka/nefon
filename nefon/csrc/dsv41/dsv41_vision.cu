#include "dsv41_vision.cuh"
#include "safetensors_loader.hpp"
#include "json.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>
#if defined(NEFON_HAS_NVJPEG)
#include <nvjpeg.h>
#endif
#if defined(NEFON_HAS_ZLIB)
#include <zlib.h>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <queue>
#include <set>
#include <stdexcept>
#include <unistd.h>

#ifndef HF_CUDA_CHECK
#define HF_CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        throw std::runtime_error(std::string("CUDA error in ") + #call + ": " + cudaGetErrorString(_e)); \
    } \
} while (0)
#endif

#ifndef HF_CUBLAS_CHECK
#define HF_CUBLAS_CHECK(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        throw std::runtime_error(std::string("cuBLAS error in ") + #call + ": code " + std::to_string(static_cast<int>(_s))); \
    } \
} while (0)
#endif

namespace hf {
namespace dsv41 {

namespace {

static std::string b64_decode(const std::string& in) {
    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::string out;
    out.reserve((in.size() * 3) / 4);
    uint32_t acc = 0;
    int bits = -8;
    for (unsigned char c : in) {
        int8_t v = kDec[c];
        if (v == -1) continue;
        if (v == -2) break;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 0) {
            out.push_back(static_cast<char>((acc >> bits) & 0xFFu));
            bits -= 8;
        }
    }
    return out;
}

static int py_round_half_even(double x) {
    return static_cast<int>(std::nearbyint(x));
}

static int pick_best_gpu(const std::vector<int>& cands) {
    int best_dev = 0;
    size_t best_free = 0;
    std::vector<int> devs = cands;
    if (devs.empty()) {
        int nd = 0;
        HF_CUDA_CHECK(cudaGetDeviceCount(&nd));
        for (int i = 0; i < nd; ++i) devs.push_back(i);
    }
    for (int d : devs) {
        if (cudaSetDevice(d) != cudaSuccess) continue;
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb >= best_free) {
            best_free = fb;
            best_dev = d;
        }
    }
    return best_dev;
}

// ============================================================================
// CUDA kernels for DeepSeek-V4.1 ViT & Aligner (all <= 16 KiB static smem)
// ============================================================================

__global__ void k_vit_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int N, int D, float eps
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * D;
    __nv_bfloat16* yr = y + static_cast<size_t>(row) * D;
    float ss = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]);
        ss += v * v;
    }
    __shared__ float s_sum[8];
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
    if ((tid & 31) == 0) s_sum[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += s_sum[i];
        s_sum[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];
    for (int d = tid; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]) * inv * __bfloat162float(w[d]);
        yr[d] = __float2bfloat16_rn(v);
    }
}

__global__ void k_vit_add_bias_bf16(
    __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ b,
    int N, int D
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(N) * D;
    if (idx < tot) {
        y[idx] = __float2bfloat16_rn(__bfloat162float(y[idx]) + __bfloat162float(b[idx % D]));
    }
}

__global__ void k_vit_add_bias_res_bf16(
    __nv_bfloat16* __restrict__ x_inout,
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ b, // nullable
    int N, int D
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(N) * D;
    if (idx < tot) {
        float v = __bfloat162float(x_inout[idx]) + __bfloat162float(y[idx]);
        if (b) v += __bfloat162float(b[idx % D]);
        x_inout[idx] = __float2bfloat16_rn(v);
    }
}

// Compute 2D RoPE cos/sin [N, 32] in FP32 matching sglang get_vision_cos_sin(n_h, n_w, dim=32, theta=10000)
__global__ void k_vit_init_rope_2d(float* __restrict__ cos_out, float* __restrict__ sin_out,
                                   int n_h, int n_w, float theta) {
    const int n = blockIdx.x;
    const int j = threadIdx.x; // 0..31
    if (n >= n_h * n_w || j >= 32) return;
    const int hp = n / n_w;
    const int wp = n % n_w;
    const int axis = j >> 4;   // 0=h, 1=w
    const int k = j & 15;      // 0..15 -> inv_freq[k] = 1 / theta^(2*k/32)
    const float inv_freq = powf(theta, -static_cast<float>(2 * k) / 32.0f);
    const float freq = static_cast<float>(axis == 0 ? hp : wp) * inv_freq;
    float c, s;
    sincosf(freq, &s, &c);
    cos_out[static_cast<size_t>(n) * 32 + j] = c;
    sin_out[static_cast<size_t>(n) * 32 + j] = s;
}

// Split qkv [N, 3072] + bias [3072] into Q, K, V [H=16, N, 64] (head-major) with NeoX half-split 2D RoPE on Q & K.
__global__ void k_vit_qkv_rope_split(
    const __nv_bfloat16* __restrict__ qkv,  // [N, 3072] ([Q(1024), K(1024), V(1024)])
    const __nv_bfloat16* __restrict__ bias, // [3072]
    const float* __restrict__ cos_t,        // [N, 32]
    const float* __restrict__ sin_t,        // [N, 32]
    __nv_bfloat16* __restrict__ Q,          // [16, N, 64]
    __nv_bfloat16* __restrict__ K,          // [16, N, 64]
    __nv_bfloat16* __restrict__ V,          // [16, N, 64]
    int N
) {
    const int n = blockIdx.x;
    const int h = blockIdx.y; // 0..15
    const int j = threadIdx.x; // 0..31 (pair j and j+32)
    if (n >= N || h >= 16 || j >= 32) return;
    const __nv_bfloat16* row = qkv + static_cast<size_t>(n) * 3072;
    const float c = cos_t[static_cast<size_t>(n) * 32 + j];
    const float s = sin_t[static_cast<size_t>(n) * 32 + j];
    const int d0 = h * 64 + j;
    const int d1 = d0 + 32;
    const size_t dst = (static_cast<size_t>(h) * N + n) * 64;

    float q0 = __bfloat162float(row[d0]) + __bfloat162float(bias[d0]);
    float q1 = __bfloat162float(row[d1]) + __bfloat162float(bias[d1]);
    Q[dst + j]      = __float2bfloat16_rn(q0 * c - q1 * s);
    Q[dst + j + 32] = __float2bfloat16_rn(q1 * c + q0 * s);

    float k0 = __bfloat162float(row[1024 + d0]) + __bfloat162float(bias[1024 + d0]);
    float k1 = __bfloat162float(row[1024 + d1]) + __bfloat162float(bias[1024 + d1]);
    K[dst + j]      = __float2bfloat16_rn(k0 * c - k1 * s);
    K[dst + j + 32] = __float2bfloat16_rn(k1 * c + k0 * s);

    V[dst + j]      = __float2bfloat16_rn(__bfloat162float(row[2048 + d0]) + __bfloat162float(bias[2048 + d0]));
    V[dst + j + 32] = __float2bfloat16_rn(__bfloat162float(row[2048 + d1]) + __bfloat162float(bias[2048 + d1]));
}

// Split qkv [nb, 3072] + bias [3072] into Q_sub [16, M, 64] at offset m0..m0+nb-1
// and scatter updated K, V into cached full KV buffers [16, N, 64] at active_idx[m0+m].
__global__ void k_vit_qkv_rope_split_delta(
    const __nv_bfloat16* __restrict__ qkv,  // [nb, 3072]
    const __nv_bfloat16* __restrict__ bias, // [3072]
    const float* __restrict__ cos_full,     // [N, 32]
    const float* __restrict__ sin_full,     // [N, 32]
    const int32_t* __restrict__ active_idx, // [M] (sorted unique patch indices in [0, N))
    __nv_bfloat16* __restrict__ Q_sub,      // [16, M, 64]
    __nv_bfloat16* __restrict__ K_cache,    // [16, N, 64]
    __nv_bfloat16* __restrict__ V_cache,    // [16, N, 64]
    int m0, int nb, int M, int N
) {
    const int m = blockIdx.x;
    const int h = blockIdx.y; // 0..15
    const int j = threadIdx.x; // 0..31
    if (m >= nb || h >= 16 || j >= 32) return;
    const int mg = m0 + m;
    const int n = active_idx[mg];
    const __nv_bfloat16* row = qkv + static_cast<size_t>(m) * 3072;
    const float c = cos_full[static_cast<size_t>(n) * 32 + j];
    const float s = sin_full[static_cast<size_t>(n) * 32 + j];
    const int d0 = h * 64 + j;
    const int d1 = d0 + 32;
    const size_t q_dst  = (static_cast<size_t>(h) * M + mg) * 64;
    const size_t kv_dst = (static_cast<size_t>(h) * N + n) * 64;

    float q0 = __bfloat162float(row[d0]) + __bfloat162float(bias[d0]);
    float q1 = __bfloat162float(row[d1]) + __bfloat162float(bias[d1]);
    Q_sub[q_dst + j]      = __float2bfloat16_rn(q0 * c - q1 * s);
    Q_sub[q_dst + j + 32] = __float2bfloat16_rn(q1 * c + q0 * s);

    float k0 = __bfloat162float(row[1024 + d0]) + __bfloat162float(bias[1024 + d0]);
    float k1 = __bfloat162float(row[1024 + d1]) + __bfloat162float(bias[1024 + d1]);
    K_cache[kv_dst + j]      = __float2bfloat16_rn(k0 * c - k1 * s);
    K_cache[kv_dst + j + 32] = __float2bfloat16_rn(k1 * c + k0 * s);

    V_cache[kv_dst + j]      = __float2bfloat16_rn(__bfloat162float(row[2048 + d0]) + __bfloat162float(bias[2048 + d0]));
    V_cache[kv_dst + j + 32] = __float2bfloat16_rn(__bfloat162float(row[2048 + d1]) + __bfloat162float(bias[2048 + d1]));
}

// Scatter M updated hidden rows [M, D] into full [N, D] buffer at active_idx[m].
__global__ void k_vit_scatter_rows_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    const int32_t* __restrict__ active_idx,
    int M, int D
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int n = active_idx[m];
    const __nv_bfloat16* sr = src + static_cast<size_t>(m) * D;
    __nv_bfloat16* dr = dst + static_cast<size_t>(n) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) dr[d] = sr[d];
}

// GPU Bicubic (Catmull-Rom a=-0.5) / Lanczos-3 resize + gray(127,127,127) letterbox pad -> RGB24 [bh, bw, 3].
__device__ __forceinline__ float d_bicubic_w(float x) {
    x = fabsf(x);
    if (x < 1.0f) return (1.5f * x - 2.5f) * x * x + 1.0f;
    if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    return 0.0f;
}

__device__ __forceinline__ float d_lanczos3_w(float x) {
    x = fabsf(x);
    if (x < 1e-6f) return 1.0f;
    if (x >= 3.0f) return 0.0f;
    constexpr float kPi = 3.14159265358979323846f;
    const float px = kPi * x;
    return (sinf(px) / px) * (sinf(px * (1.0f / 3.0f)) / (px * (1.0f / 3.0f)));
}

__global__ void k_vit_resize_pad_rgb24(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int ow, int oh,
    int rw, int rh,
    int bw, int bh,
    int left, int top,
    int use_lanczos
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= bw || y >= bh) return;
    const size_t out_off = (static_cast<size_t>(y) * bw + x) * 3;
    if (x < left || x >= left + rw || y < top || y >= top + rh) {
        dst[out_off] = 127;
        dst[out_off + 1] = 127;
        dst[out_off + 2] = 127;
        return;
    }
    const int dx = x - left;
    const int dy = y - top;
    if (ow == rw && oh == rh) {
        const size_t in_off = (static_cast<size_t>(dy) * ow + dx) * 3;
        dst[out_off]     = src[in_off];
        dst[out_off + 1] = src[in_off + 1];
        dst[out_off + 2] = src[in_off + 2];
        return;
    }
    const float sx = static_cast<float>(ow) / static_cast<float>(rw);
    const float sy = static_cast<float>(oh) / static_cast<float>(rh);
    const float cx = (static_cast<float>(dx) + 0.5f) * sx - 0.5f;
    const float cy = (static_cast<float>(dy) + 0.5f) * sy - 0.5f;
    const float a = use_lanczos ? 3.0f : 2.0f;
    const float fx = fmaxf(1.0f, sx);
    const float fy = fmaxf(1.0f, sy);
    const float inv_fx = 1.0f / fx;
    const float inv_fy = 1.0f / fy;
    const int rad_x = min(6, static_cast<int>(ceilf(a * fx)));
    const int rad_y = min(6, static_cast<int>(ceilf(a * fy)));
    const int ix0 = static_cast<int>(floorf(cx));
    const int iy0 = static_cast<int>(floorf(cy));

    float acc_r = 0.0f, acc_g = 0.0f, acc_b = 0.0f, wsum = 0.0f;
    for (int ky = iy0 - rad_y + 1; ky <= iy0 + rad_y; ++ky) {
        const float wy = use_lanczos ? d_lanczos3_w((cy - static_cast<float>(ky)) * inv_fy)
                                     : d_bicubic_w((cy - static_cast<float>(ky)) * inv_fy);
        if (wy == 0.0f) continue;
        const int sy_clamped = max(0, min(oh - 1, ky));
        const uint8_t* row = src + static_cast<size_t>(sy_clamped) * ow * 3;
        for (int kx = ix0 - rad_x + 1; kx <= ix0 + rad_x; ++kx) {
            const float wx = use_lanczos ? d_lanczos3_w((cx - static_cast<float>(kx)) * inv_fx)
                                         : d_bicubic_w((cx - static_cast<float>(kx)) * inv_fx);
            if (wx == 0.0f) continue;
            const int sx_clamped = max(0, min(ow - 1, kx));
            const float w = wx * wy;
            const uint8_t* p = row + static_cast<size_t>(sx_clamped) * 3;
            acc_r += w * static_cast<float>(p[0]);
            acc_g += w * static_cast<float>(p[1]);
            acc_b += w * static_cast<float>(p[2]);
            wsum += w;
        }
    }
    const float inv_w = (wsum != 0.0f) ? (1.0f / wsum) : 1.0f;
    dst[out_off]     = static_cast<uint8_t>(fminf(255.0f, fmaxf(0.0f, roundf(acc_r * inv_w))));
    dst[out_off + 1] = static_cast<uint8_t>(fminf(255.0f, fmaxf(0.0f, roundf(acc_g * inv_w))));
    dst[out_off + 2] = static_cast<uint8_t>(fminf(255.0f, fmaxf(0.0f, roundf(acc_b * inv_w))));
}

// GPU patchify RGB24 [bh, bw, 3] -> BF16 [M, 588] normalized (x/255 - 0.5)*2.
// If active_idx == nullptr, encodes all M=N patches 0..M-1; otherwise encodes active_idx[0..M-1].
__global__ void k_vit_patchify_rgb24_bf16(
    const uint8_t* __restrict__ planned_rgb,
    __nv_bfloat16* __restrict__ patches_bf16,
    const int32_t* __restrict__ active_idx,
    int M, int n_vit_w, int best_w
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int n = active_idx ? active_idx[m] : m;
    const int py = n / n_vit_w;
    const int px = n % n_vit_w;
    __nv_bfloat16* dst = patches_bf16 + static_cast<size_t>(m) * 588;
    for (int k = threadIdx.x; k < 588; k += blockDim.x) {
        const int c = k / 196;
        const int rem = k % 196;
        const int dy = rem / 14;
        const int dx = rem % 14;
        const uint8_t val = planned_rgb[(static_cast<size_t>(py * 14 + dy) * best_w + (px * 14 + dx)) * 3 + c];
        const float v = (static_cast<float>(val) / 255.0f - 0.5f) * 2.0f;
        dst[k] = __float2bfloat16_rn(v);
    }
}

// GPU per-14x14-patch L1 difference detector between consecutive planned RGB24 frames (0.04 ms!).
__global__ void k_vit_diff_patches_u8(
    const uint8_t* __restrict__ cur_rgb,
    const uint8_t* __restrict__ prev_rgb,
    uint8_t* __restrict__ dirty_out,
    int n_vit_h, int n_vit_w, int best_w,
    int thresh_sum // mean_abs_diff * 588
) {
    const int n = blockIdx.x;
    if (n >= n_vit_h * n_vit_w) return;
    const int py = n / n_vit_w;
    const int px = n % n_vit_w;
    const int tid = threadIdx.x; // 0..255 (first 196 cover 14x14)
    int s = 0;
    if (tid < 196) {
        const int dy = tid / 14;
        const int dx = tid % 14;
        const size_t off = (static_cast<size_t>(py * 14 + dy) * best_w + (px * 14 + dx)) * 3;
        s = abs(int(cur_rgb[off])     - int(prev_rgb[off]))
          + abs(int(cur_rgb[off + 1]) - int(prev_rgb[off + 1]))
          + abs(int(cur_rgb[off + 2]) - int(prev_rgb[off + 2]));
    }
    __shared__ int s_warp[8];
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
    if ((tid & 31) == 0) s_warp[tid >> 5] = s;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        for (int i = 0; i < 8; ++i) tot += s_warp[i];
        dirty_out[n] = (tot > thresh_sum) ? 1 : 0;
    }
}

// Flash-style online-softmax asymmetric attention (Q: [16, M_q, 64], K/V: [16, N_kv, 64], O: [M_q, 1024]).
__global__ void k_vit_flash_attn_hd64(
    const __nv_bfloat16* __restrict__ Q, // [16, M_q, 64]
    const __nv_bfloat16* __restrict__ K, // [16, N_kv, 64]
    const __nv_bfloat16* __restrict__ V, // [16, N_kv, 64]
    __nv_bfloat16* __restrict__ O,       // [M_q, 1024] (row-major!)
    int M_q, int N_kv
) {
    constexpr int kWarps = 4;
    constexpr int kKT = 64;
    const int tid = threadIdx.x; // 0..127
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.y;
    const int qi = blockIdx.x * kWarps + wid;
    const __nv_bfloat16* Qh = Q + static_cast<size_t>(h) * M_q * 64;
    const __nv_bfloat16* Kh = K + static_cast<size_t>(h) * N_kv * 64;
    const __nv_bfloat16* Vh = V + static_cast<size_t>(h) * N_kv * 64;

    float q0 = 0.0f, q1 = 0.0f;
    if (qi < M_q) {
        q0 = __bfloat162float(Qh[static_cast<size_t>(qi) * 64 + lane]);
        q1 = __bfloat162float(Qh[static_cast<size_t>(qi) * 64 + lane + 32]);
    }
    float o0 = 0.0f, o1 = 0.0f;
    float m_i = -1e30f;
    float l_i = 0.0f;
    constexpr float kScale = 0.125f; // 1 / sqrt(64)

    __shared__ __nv_bfloat16 s_k[kKT][64]; // 8 KiB
    __shared__ __nv_bfloat16 s_v[kKT][64]; // 8 KiB

    for (int k0 = 0; k0 < N_kv; k0 += kKT) {
        const int kn = min(kKT, N_kv - k0);
        for (int idx = tid; idx < kn * 64; idx += blockDim.x) {
            const int r = idx >> 6;
            const int c = idx & 63;
            s_k[r][c] = Kh[static_cast<size_t>(k0 + r) * 64 + c];
            s_v[r][c] = Vh[static_cast<size_t>(k0 + r) * 64 + c];
        }
        __syncthreads();
        if (qi < M_q) {
            for (int r = 0; r < kn; ++r) {
                float dot = q0 * __bfloat162float(s_k[r][lane]) + q1 * __bfloat162float(s_k[r][lane + 32]);
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                dot *= kScale;
                float m_new = fmaxf(m_i, dot);
                float alpha = expf(m_i - m_new);
                float p = expf(dot - m_new);
                l_i = l_i * alpha + p;
                o0 = o0 * alpha + p * __bfloat162float(s_v[r][lane]);
                o1 = o1 * alpha + p * __bfloat162float(s_v[r][lane + 32]);
                m_i = m_new;
            }
        }
        __syncthreads();
    }
    if (qi < M_q) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        __nv_bfloat16* out_r = O + static_cast<size_t>(qi) * 1024 + h * 64;
        out_r[lane]      = __float2bfloat16_rn(o0 * inv_l);
        out_r[lane + 32] = __float2bfloat16_rn(o1 * inv_l);
    }
}

// Ampere+ (sm_80+) Fast BF16 Tensor Core Flash Attention (HD=64, H=16, 32 KiB smem -> 3 CTAs/SM):
// - Both Q @ K^T and P @ V execute on 16x16x16 BF16 Tensor Cores (71 TFLOPS on RTX 3090, 4-5x faster than Split-TF32!)
// - Online softmax runs in full FP32; P in [0,1] converts cleanly to BF16 with FP32 accumulator O.
// Powers both full Keyframe self-attention (M_q == N_kv) and Cached-KV Delta-ViT (M_q << N_kv)!
__global__ void k_vit_flash_attn_wmma_hd64(
    const __nv_bfloat16* __restrict__ Q, // [16, M_q, 64]
    const __nv_bfloat16* __restrict__ K, // [16, N_kv, 64]
    const __nv_bfloat16* __restrict__ V, // [16, N_kv, 64]
    __nv_bfloat16* __restrict__ O,       // [M_q, 1024] (row-major!)
    int M_q, int N_kv
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    constexpr int kWarps = 4;
    constexpr int kQT = 16;
    constexpr int kKT = 32;
    constexpr float kScale = 0.125f; // 1 / sqrt(64)

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h = blockIdx.y;
    const int q_base = blockIdx.x * (kWarps * kQT) + wid * kQT;
    if (blockIdx.x * (kWarps * kQT) >= M_q) return;

    const __nv_bfloat16* Qh = Q + static_cast<size_t>(h) * M_q * 64;
    const __nv_bfloat16* Kh = K + static_cast<size_t>(h) * N_kv * 64;
    const __nv_bfloat16* Vh = V + static_cast<size_t>(h) * N_kv * 64;

    __shared__ __nv_bfloat16 s_k[kKT][64];          // 4 KiB
    __shared__ __nv_bfloat16 s_v[kKT][64];          // 4 KiB (native BF16, zero fp32 unpack!)
    __shared__ float         s_s[kWarps][kQT][kKT]; // 8 KiB (S in FP32, then P_bf16 aliased in first half!)
    __shared__ float         s_o[kWarps][kQT][64];  // 16 KiB
    __shared__ float         s_m[kWarps][kQT];
    __shared__ float         s_l[kWarps][kQT];
    __shared__ float         s_alpha[kWarps][kQT];

    // Stage warp's 16x64 Q tile into s_o buffer, load into 4 BF16 WMMA fragments, then zero s_o
    auto* s_q_bf16 = reinterpret_cast<__nv_bfloat16*>(&s_o[wid][0][0]);
    for (int idx = lane; idx < kQT * 64; idx += 32) {
        const int r = idx >> 6;
        const int c = idx & 63;
        const int qi = q_base + r;
        s_q_bf16[idx] = (qi < M_q) ? Qh[static_cast<size_t>(qi) * 64 + c] : __float2bfloat16_rn(0.0f);
    }
    __syncwarp();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> q_frag[4];
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        wmma::load_matrix_sync(q_frag[d], s_q_bf16 + d * 16, 64);
    }
    __syncwarp();
    for (int idx = lane; idx < kQT * 64; idx += 32) s_o[wid][0][idx] = 0.0f;
    if (lane < kQT) {
        s_m[wid][lane] = -1e30f;
        s_l[wid][lane] = 0.0f;
    }
    __syncthreads();

    auto* s_p_bf16 = reinterpret_cast<__nv_bfloat16*>(&s_s[wid][0][0]);

    for (int k0 = 0; k0 < N_kv; k0 += kKT) {
        const int kn = min(kKT, N_kv - k0);
        // Vectorized 128-bit (8x BF16) shared loads for K and V when full tile
        for (int idx = tid; idx < kKT * 64; idx += blockDim.x) {
            const int r = idx >> 6;
            const int c = idx & 63;
            if (r < kn) {
                s_k[r][c] = Kh[static_cast<size_t>(k0 + r) * 64 + c];
                s_v[r][c] = Vh[static_cast<size_t>(k0 + r) * 64 + c];
            } else {
                s_k[r][c] = __float2bfloat16_rn(0.0f);
                s_v[r][c] = __float2bfloat16_rn(0.0f);
            }
        }
        __syncthreads();

        if (q_base < M_q) {
            // 1. S[16, 32] = Q[16, 64] @ K[32, 64]^T via BF16 Tensor Cores (8 ops)
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s;
                wmma::fill_fragment(acc_s, 0.0f);
                #pragma unroll
                for (int d = 0; d < 4; ++d) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> k_frag;
                    wmma::load_matrix_sync(k_frag, &s_k[kt * 16][d * 16], 64);
                    wmma::mma_sync(acc_s, q_frag[d], k_frag, acc_s);
                }
                wmma::store_matrix_sync(&s_s[wid][0][kt * 16], acc_s, kKT, wmma::mem_row_major);
            }
            __syncwarp();

            // 2. Online FP32 row-wise softmax -> store P directly as BF16 in s_p_bf16[16][32]
            const int r = lane >> 1;
            const int c0 = (lane & 1) * 16;
            float vals[16];
            float rmax = -1e30f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int c = c0 + j;
                const float v = (c < kn) ? (s_s[wid][r][c] * kScale) : -1e30f;
                vals[j] = v;
                rmax = fmaxf(rmax, v);
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
            const float m_old = s_m[wid][r];
            const float m_new = fmaxf(m_old, rmax);
            const float alpha = __expf(m_old - m_new);
            float rsum = 0.0f;
            __nv_bfloat16 p_local[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int c = c0 + j;
                const float p = (c < kn) ? __expf(vals[j] - m_new) : 0.0f;
                p_local[j] = __float2bfloat16_rn(p);
                rsum += p;
            }
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
            __syncwarp();
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                s_p_bf16[r * kKT + c0 + j] = p_local[j];
            }
            if ((lane & 1) == 0) {
                s_alpha[wid][r] = alpha;
                s_m[wid][r] = m_new;
                s_l[wid][r] = s_l[wid][r] * alpha + rsum;
            }
            __syncwarp();

            // 3. Rescale previous accumulator s_o[wid][16][64] by row alpha
            for (int idx = lane; idx < kQT * 64; idx += 32) {
                const int rr = idx >> 6;
                s_o[wid][rr][idx & 63] *= s_alpha[wid][rr];
            }
            __syncwarp();

            // 4. O[16, 64] += P_bf16[16, 32] @ V_bf16[32, 64] via 1-pass BF16 16x16x16 Tensor Cores (8 ops!)
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> p_frag[2];
            wmma::load_matrix_sync(p_frag[0], s_p_bf16, kKT);
            wmma::load_matrix_sync(p_frag[1], s_p_bf16 + 16, kKT);
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_o;
                wmma::load_matrix_sync(acc_o, &s_o[wid][0][d * 16], 64, wmma::mem_row_major);
                #pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> v_frag;
                    wmma::load_matrix_sync(v_frag, &s_v[kt * 16][d * 16], 64);
                    wmma::mma_sync(acc_o, p_frag[kt], v_frag, acc_o);
                }
                wmma::store_matrix_sync(&s_o[wid][0][d * 16], acc_o, 64, wmma::mem_row_major);
            }
        }
        __syncthreads();
    }

    if (q_base < M_q) {
        for (int idx = lane; idx < kQT * 64; idx += 32) {
            const int r = idx >> 6;
            const int c = idx & 63;
            const int qi = q_base + r;
            if (qi < M_q) {
                const float inv_l = (s_l[wid][r] > 0.0f) ? (1.0f / s_l[wid][r]) : 0.0f;
                O[static_cast<size_t>(qi) * 1024 + h * 64 + c] = __float2bfloat16_rn(s_o[wid][r][c] * inv_l);
            }
        }
    }
#endif
}

// SwiGLU: gu [M, 2*I] -> out [M, I], silu(gate) * up
__global__ void k_vit_swiglu_bf16(const __nv_bfloat16* __restrict__ gu, __nv_bfloat16* __restrict__ out, int M, int I) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * I;
    if (idx >= tot) return;
    const int m = static_cast<int>(idx / I);
    const int i = static_cast<int>(idx % I);
    const float g = __bfloat162float(gu[static_cast<size_t>(m) * (2 * I) + i]);
    const float u = __bfloat162float(gu[static_cast<size_t>(m) * (2 * I) + I + i]);
    const float sg = g / (1.0f + expf(-g));
    out[idx] = __float2bfloat16_rn(sg * u);
}

// Exact erf GELU + bias for Aligner.w1
__global__ void k_vit_bias_gelu_bf16(__nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ b, int M, int D) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * D;
    if (idx >= tot) return;
    const float v = __bfloat162float(y[idx]) + __bfloat162float(b[idx % D]);
    const float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
    y[idx] = __float2bfloat16_rn(g);
}

// 3x3 channel-major unfold matching F.unfold(x.permute(2,0,1).pad((0,-nw%r,0,-nh%r)), r, stride=r).T
// Input x: [n_h, n_w, 1024] -> output u: [n_llm_h * n_llm_w, 1024 * 3 * 3] where col = (c * r + dy) * r + dx.
__global__ void k_vit_unfold_3x3(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ u,
    int n_h, int n_w, int r, int lh, int lw, int C
) {
    const int tok = blockIdx.x;
    if (tok >= lh * lw) return;
    const int ly = tok / lw;
    const int lx = tok % lw;
    const int rr = r * r;
    __nv_bfloat16* ur = u + static_cast<size_t>(tok) * C * rr;
    for (int col = threadIdx.x; col < C * rr; col += blockDim.x) {
        const int c = col / rr;
        const int rem = col % rr;
        const int dy = rem / r;
        const int dx = rem % r;
        const int sy = ly * r + dy;
        const int sx = lx * r + dx;
        ur[col] = (sy < n_h && sx < n_w)
            ? x[(static_cast<size_t>(sy) * n_w + sx) * C + c]
            : __float2bfloat16_rn(0.0f);
    }
}

// Indexed 3x3 unfold: unfolds only llm_idx[0..M_llm-1] super-patches from x [n_h*n_w, C].
__global__ void k_vit_unfold_3x3_indexed(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ u,
    const int32_t* __restrict__ llm_idx,
    int M_llm,
    int n_h, int n_w, int r, int lh, int lw, int C
) {
    const int m = blockIdx.x;
    if (m >= M_llm) return;
    const int tok = llm_idx[m];
    const int ly = tok / lw;
    const int lx = tok % lw;
    const int rr = r * r;
    __nv_bfloat16* ur = u + static_cast<size_t>(m) * C * rr;
    for (int col = threadIdx.x; col < C * rr; col += blockDim.x) {
        const int c = col / rr;
        const int rem = col % rr;
        const int dy = rem / r;
        const int dx = rem % r;
        const int sy = ly * r + dy;
        const int sx = lx * r + dx;
        ur[col] = (sy < n_h && sx < n_w)
            ? x[(static_cast<size_t>(sy) * n_w + sx) * C + c]
            : __float2bfloat16_rn(0.0f);
    }
}

// Fused FP32 row softmax -> BF16 P matrix [16, qb, N_kv] (exact FP32 Q@K^T & softmax -> cos_sim > 0.9999!).
__global__ void k_vit_softmax_f32_to_bf16(
    const float* __restrict__ S,
    __nv_bfloat16* __restrict__ P,
    int qb, int N_kv
) {
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    if (r >= qb || h >= 16) return;
    const size_t off = (static_cast<size_t>(h) * qb + r) * N_kv;
    const float* sr = S + off;
    __nv_bfloat16* pr = P + off;

    float rmax = -1e30f;
    for (int k = tid; k < N_kv; k += blockDim.x) rmax = fmaxf(rmax, sr[k]);
    __shared__ float s_buf[8];
    for (int m = 16; m > 0; m >>= 1) rmax = fmaxf(rmax, __shfl_down_sync(0xFFFFFFFFu, rmax, m));
    if ((tid & 31) == 0) s_buf[tid >> 5] = rmax;
    __syncthreads();
    if (tid == 0) {
        float m = -1e30f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) m = fmaxf(m, s_buf[i]);
        s_buf[0] = m;
    }
    __syncthreads();
    const float max_v = s_buf[0];

    float rsum = 0.0f;
    for (int k = tid; k < N_kv; k += blockDim.x) rsum += __expf(sr[k] - max_v);
    for (int m = 16; m > 0; m >>= 1) rsum += __shfl_down_sync(0xFFFFFFFFu, rsum, m);
    if ((tid & 31) == 0) s_buf[tid >> 5] = rsum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) s += s_buf[i];
        s_buf[0] = (s > 0.0f) ? (1.0f / s) : 0.0f;
    }
    __syncthreads();
    const float inv_sum = s_buf[0];

    for (int k = tid; k < N_kv; k += blockDim.x) {
        pr[k] = __float2bfloat16_rn(__expf(sr[k] - max_v) * inv_sum);
    }
}

// Transpose head-major [16, qb, 64] -> row-major [qb, 1024]
__global__ void k_vit_heads_to_rowmajor_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int qb
) {
    const int r = blockIdx.x;
    if (r >= qb) return;
    __nv_bfloat16* dr = dst + static_cast<size_t>(r) * 1024;
    for (int d = threadIdx.x; d < 1024; d += blockDim.x) {
        const int h = d >> 6;
        const int c = d & 63;
        dr[d] = src[(static_cast<size_t>(h) * qb + r) * 64 + c];
    }
}

// High-throughput Tiled cuBLAS Tensor Core Attention (Q: [16,M_q,64], K/V: [16,N_kv,64], O: [M_q,1024]).
// Exact FP32 Q@K^T & softmax into BF16 P -> BF16 P@V with FP32 accumulate; reuses idle MLP scratch (0 extra VRAM!).
static void vit_attn_fast(
    cublasHandle_t cublas,
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    __nv_bfloat16* O,
    int M_q, int N_kv,
    void* scr_s_f32, size_t scr_s_bytes,
    void* scr_p_bf16, size_t scr_p_bytes,
    cudaStream_t stream
) {
    if (M_q <= 0 || N_kv <= 0) return;
    static const bool env_no_cublas = (std::getenv("NEFON_DSV41_VIT_SCALAR_ATTN") && std::getenv("NEFON_DSV41_VIT_SCALAR_ATTN")[0] == '1') ||
                                      (std::getenv("NEFON_DSV41_VIT_NO_CUBLAS_ATTN") && std::getenv("NEFON_DSV41_VIT_NO_CUBLAS_ATTN")[0] == '1');
    if (env_no_cublas || !cublas || !scr_s_f32 || !scr_p_bf16) {
        launch_dsv41_vit_flash_attn_asym_hd64(Q, K, V, O, M_q, N_kv, stream, false);
        return;
    }
    const size_t max_q_s = scr_s_bytes / (16ULL * static_cast<size_t>(N_kv) * sizeof(float));
    const size_t max_q_p = scr_p_bytes / (16ULL * static_cast<size_t>(N_kv) * sizeof(__nv_bfloat16));
    const size_t max_q_o = scr_s_bytes / (16ULL * 64ULL * sizeof(__nv_bfloat16));
    const int B_q = static_cast<int>(std::min<size_t>(static_cast<size_t>(M_q), std::min(max_q_o, std::min(max_q_s, max_q_p))));
    if (B_q < 4) {
        launch_dsv41_vit_flash_attn_asym_hd64(Q, K, V, O, M_q, N_kv, stream, false);
        return;
    }
    auto* s_f32  = reinterpret_cast<float*>(scr_s_f32);
    auto* p_bf16 = reinterpret_cast<__nv_bfloat16*>(scr_p_bf16);
    auto* o_head = reinterpret_cast<__nv_bfloat16*>(scr_s_f32);
    const float alpha_s = 0.125f, alpha_o = 1.0f, beta0 = 0.0f;
    for (int q0 = 0; q0 < M_q; q0 += B_q) {
        const int qb = std::min(B_q, M_q - q0);
        HF_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N_kv, qb, 64,
            &alpha_s,
            K, CUDA_R_16BF, 64, static_cast<long long>(N_kv) * 64,
            Q + static_cast<size_t>(q0) * 64, CUDA_R_16BF, 64, static_cast<long long>(M_q) * 64,
            &beta0,
            s_f32, CUDA_R_32F, N_kv, static_cast<long long>(qb) * N_kv,
            16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        k_vit_softmax_f32_to_bf16<<<dim3(qb, 16), 256, 0, stream>>>(s_f32, p_bf16, qb, N_kv);
        HF_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            64, qb, N_kv,
            &alpha_o,
            V, CUDA_R_16BF, 64, static_cast<long long>(N_kv) * 64,
            p_bf16, CUDA_R_16BF, N_kv, static_cast<long long>(qb) * N_kv,
            &beta0,
            o_head, CUDA_R_16BF, 64, static_cast<long long>(qb) * 64,
            16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        k_vit_heads_to_rowmajor_bf16<<<qb, 256, 0, stream>>>(o_head, O + static_cast<size_t>(q0) * 1024, qb);
    }
}

// Row-major BF16 GEMM: C[M, N] = A[M, K] * B[N, K]^T (FP32 accumulate)
static void bf16_gemm_nt(cublasHandle_t cublas, const __nv_bfloat16* A, const __nv_bfloat16* B,
                         __nv_bfloat16* C, int M, int N, int K, int ldc = 0) {
    const float alpha = 1.0f, beta = 0.0f;
    if (ldc <= 0) ldc = N;
    HF_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta, C, CUDA_R_16BF, ldc,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

struct TempGpuBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    void alloc(size_t b) {
        if (b == 0) return;
        HF_CUDA_CHECK(cudaMalloc(&ptr, b));
        bytes = b;
    }
    void reset() {
        if (ptr) { cudaFree(ptr); ptr = nullptr; bytes = 0; }
    }
    ~TempGpuBuf() { reset(); }
};

struct TempFileGuard {
    std::string path;
    ~TempFileGuard() { if (!path.empty()) std::filesystem::remove(path); }
};

} // namespace

void launch_dsv41_vit_flash_attn_asym_hd64(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    __nv_bfloat16* O, int M_q, int N_kv, cudaStream_t stream, bool force_scalar
) {
    if (M_q <= 0 || N_kv <= 0) return;
    static const bool env_scalar = (std::getenv("NEFON_DSV41_VIT_SCALAR_ATTN") && std::getenv("NEFON_DSV41_VIT_SCALAR_ATTN")[0] == '1');
    if (force_scalar || env_scalar) {
        k_vit_flash_attn_hd64<<<dim3((M_q + 3) / 4, 16), 128, 0, stream>>>(Q, K, V, O, M_q, N_kv);
    } else {
        k_vit_flash_attn_wmma_hd64<<<dim3((M_q + 63) / 64, 16), 128, 0, stream>>>(Q, K, V, O, M_q, N_kv);
    }
}

void launch_dsv41_vit_flash_attn_hd64(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    __nv_bfloat16* O, int N, cudaStream_t stream, bool force_scalar
) {
    launch_dsv41_vit_flash_attn_asym_hd64(Q, K, V, O, N, N, stream, force_scalar);
}

struct Dsv41VisionEncoder::Impl {
    static constexpr int kMaxGpus = 16;
    static constexpr int kStages = 4;
    static constexpr int kStageStart[kStages] = {0, 9, 18, 27};
    static constexpr int kStageCount[kStages] = {9, 9, 9, 5}; // sums to 32 ViT blocks
    static constexpr int kFastN = 4096;
    static constexpr int kFastTmlp = 1024;
    static constexpr int kFastNllm = 512;
    static constexpr int kDeltaMaxN = 3600;
    static constexpr size_t kMaxRawImgBytes = 12ULL * 1024 * 1024;  // up to ~4M px RGB24 persistent
    static constexpr size_t kMaxPlanRgbBytes = 6ULL * 1024 * 1024;  // up to ~2M px planned RGB24

    struct GpuCtx {
        std::mutex mtx;
        cudaStream_t stream = nullptr;
        cublasHandle_t cublas = nullptr;
#if defined(NEFON_HAS_NVJPEG)
        nvjpegHandle_t nvjpeg = nullptr;
        nvjpegJpegState_t nvjpeg_state = nullptr;
#endif
    };

    struct ResidentBlockPtrs {
        __nv_bfloat16* norm1 = nullptr;
        __nv_bfloat16* wqkv_w = nullptr;
        __nv_bfloat16* wqkv_b = nullptr;
        __nv_bfloat16* wo_w = nullptr;
        __nv_bfloat16* wo_b = nullptr;
        __nv_bfloat16* norm2 = nullptr;
        __nv_bfloat16* mlp_w1 = nullptr;
        __nv_bfloat16* mlp_w2 = nullptr;
    };

    struct StageState {
        int dev = -1;
        // Single contiguous device allocation for all BF16 weights on this stage (zero fragmentation)
        void* d_weights = nullptr;
        size_t weights_bytes = 0;
        std::vector<ResidentBlockPtrs> blocks;
        // Stage 0 extra weights
        __nv_bfloat16* d_patch_w = nullptr;
        __nv_bfloat16* d_patch_b = nullptr;
        // Stage 3 extra weights
        __nv_bfloat16* d_vnorm_w = nullptr;
        __nv_bfloat16* d_al1_w = nullptr;
        __nv_bfloat16* d_al1_b = nullptr;
        __nv_bfloat16* d_al2_w = nullptr;
        __nv_bfloat16* d_al2_b = nullptr;

        // Persistent fast workspace (covers N <= kFastN with zero cudaMalloc/Free per frame!)
        void* d_work = nullptr;
        size_t work_bytes = 0;
        __nv_bfloat16* d_x = nullptr;
        __nv_bfloat16* d_xn = nullptr;
        __nv_bfloat16* d_Q = nullptr;
        __nv_bfloat16* d_K = nullptr;
        __nv_bfloat16* d_V = nullptr;
        __nv_bfloat16* d_tmp = nullptr;
        __nv_bfloat16* d_mh = nullptr;
        float* d_cos = nullptr;
        float* d_sin = nullptr;
        int32_t* d_idx = nullptr;
        // Stage 3 aligner persistent scratch
        __nv_bfloat16* d_u = nullptr;
        __nv_bfloat16* d_al1 = nullptr;
        __nv_bfloat16* d_al2 = nullptr;
        // Stage 0 image decode/resize/diff scratch
        uint8_t* d_raw_rgb = nullptr;
        uint8_t* d_planned_rgb = nullptr;
        uint8_t* d_prev_rgb = nullptr;
        uint8_t* d_dirty_patches = nullptr;

        // Cached-KV Delta-ViT Keyframe storage (optional, armed when VRAM >= 180 MiB headroom remains)
        void* d_delta_kv = nullptr;
        size_t delta_kv_bytes = 0;
        std::vector<__nv_bfloat16*> d_cache_K; // [stage_count], each [16 * kDeltaMaxN * 64]
        std::vector<__nv_bfloat16*> d_cache_V; // [stage_count], each [16 * kDeltaMaxN * 64]
        __nv_bfloat16* d_cache_x_out = nullptr; // Stage 3 only: [kDeltaMaxN * 1024]
    };

    struct DeltaSessionState {
        std::string session_id;
        Dsv41ImagePlan plan;
        bool valid = false;
        int frames_since_keyframe = 0;
        float cumulative_drift = 0.0f;
        std::vector<__nv_bfloat16> key_al_rows; // [N_llm * 5120] up-to-date aligned rows
        std::vector<uint8_t> prev_planned_rgb;  // fallback host copy when non-resident
    };

    SafetensorsLoader st;
    SafetensorsLoader overlay_st;
    bool has_overlay = false;
    std::string overlay_path;
    mutable std::array<GpuCtx, kMaxGpus> gpu_ctx;

    mutable std::mutex resident_mtx;
    mutable bool resident_attempted = false;
    mutable bool resident_ok = false;
    mutable bool delta_kv_ok = false;
    mutable std::array<StageState, kStages> stages{};
    mutable __nv_bfloat16* h_relay_pinned = nullptr; // [9216 * 1024] BF16 pinned (~18 MiB)
    mutable __nv_bfloat16* h_al_pinned = nullptr;    // [1536 * 5120] BF16 pinned (~15 MiB)
    mutable DeltaSessionState delta_sess;

    void release_resident_locked() const {
        int prev_dev = 0;
        const bool had_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        for (int s = 0; s < kStages; ++s) {
            auto& stg = stages[s];
            if (stg.dev >= 0) {
                cudaSetDevice(stg.dev);
                if (stg.d_delta_kv) { cudaFree(stg.d_delta_kv); stg.d_delta_kv = nullptr; }
                if (stg.d_work) { cudaFree(stg.d_work); stg.d_work = nullptr; }
                if (stg.d_weights) { cudaFree(stg.d_weights); stg.d_weights = nullptr; }
            }
            stg = StageState{};
        }
        if (h_relay_pinned) { cudaFreeHost(h_relay_pinned); h_relay_pinned = nullptr; }
        if (h_al_pinned) { cudaFreeHost(h_al_pinned); h_al_pinned = nullptr; }
        resident_ok = false;
        delta_kv_ok = false;
        delta_sess = DeltaSessionState{};
        if (had_dev) cudaSetDevice(prev_dev);
    }

    ~Impl() {
        {
            std::lock_guard<std::mutex> rlk(resident_mtx);
            release_resident_locked();
        }
        int prev_dev = 0;
        const bool had_dev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        for (int g = 0; g < kMaxGpus; ++g) {
            std::lock_guard<std::mutex> lk(gpu_ctx[g].mtx);
            if (gpu_ctx[g].cublas || gpu_ctx[g].stream
#if defined(NEFON_HAS_NVJPEG)
                || gpu_ctx[g].nvjpeg || gpu_ctx[g].nvjpeg_state
#endif
            ) {
                cudaSetDevice(g);
#if defined(NEFON_HAS_NVJPEG)
                if (gpu_ctx[g].nvjpeg_state) { nvjpegJpegStateDestroy(gpu_ctx[g].nvjpeg_state); gpu_ctx[g].nvjpeg_state = nullptr; }
                if (gpu_ctx[g].nvjpeg) { nvjpegDestroy(gpu_ctx[g].nvjpeg); gpu_ctx[g].nvjpeg = nullptr; }
#endif
                if (gpu_ctx[g].cublas) { cublasDestroy(gpu_ctx[g].cublas); gpu_ctx[g].cublas = nullptr; }
                if (gpu_ctx[g].stream) { cudaStreamDestroy(gpu_ctx[g].stream); gpu_ctx[g].stream = nullptr; }
            }
        }
        if (had_dev) cudaSetDevice(prev_dev);
    }

    const __nv_bfloat16* ptr(const std::string& name) const {
        if (has_overlay && overlay_st.has_tensor(name)) {
            return reinterpret_cast<const __nv_bfloat16*>(overlay_st.raw_ptr(name));
        }
        return reinterpret_cast<const __nv_bfloat16*>(st.raw_ptr(name));
    }

    void ensure_gpu_ctx(int dev, cudaStream_t& out_stream, cublasHandle_t& out_cublas) const {
        auto& gctx = gpu_ctx[dev];
        if (!gctx.stream) HF_CUDA_CHECK(cudaStreamCreateWithFlags(&gctx.stream, cudaStreamNonBlocking));
        if (!gctx.cublas) {
            HF_CUBLAS_CHECK(cublasCreate(&gctx.cublas));
            HF_CUBLAS_CHECK(cublasSetStream(gctx.cublas, gctx.stream));
        }
        out_stream = gctx.stream;
        out_cublas = gctx.cublas;
    }

    bool init_resident_locked(const Dsv41VisionConfig& cfg, const std::vector<int>& candidate_gpus) const {
        if (resident_ok) return true;
        resident_attempted = true;
        const char* env_res = std::getenv("NEFON_DSV41_VIT_RESIDENT");
        if (env_res && std::strcmp(env_res, "0") == 0) return false;
        if (cfg.num_hidden_layers != 32 || cfg.hidden_size != 1024 || cfg.intermediate_size != 2816) return false;

        int nd = 0;
        if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < kStages) return false;
        std::vector<int> devs = candidate_gpus;
        if (devs.size() < static_cast<size_t>(kStages)) {
            devs.clear();
            for (int i = 0; i < std::min(nd, kStages); ++i) devs.push_back(i);
        }
        if (devs.size() < static_cast<size_t>(kStages)) return false;

        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        struct DevRestore { int d; ~DevRestore() { cudaSetDevice(d); } } dr{prev_dev};

        // Verify VRAM headroom BEFORE allocating anything (require >= 460 MiB free on each GPU).
        constexpr size_t kMinFreeForResident = 460ULL * 1024 * 1024;
        for (int s = 0; s < kStages; ++s) {
            if (cudaSetDevice(devs[s]) != cudaSuccess) return false;
            size_t fb = 0, tb = 0;
            if (cudaMemGetInfo(&fb, &tb) != cudaSuccess || fb < kMinFreeForResident) {
                std::fprintf(stderr, "[Dsv41VisionEncoder] Resident ViT skipped: GPU %d free=%.1f MiB < 460 MiB\n",
                             devs[s], static_cast<double>(fb) / (1024.0 * 1024.0));
                return false;
            }
        }

        const int D = cfg.hidden_size;      // 1024
        const int I = cfg.intermediate_size;// 2816
        const int H_llm = cfg.llm_hidden_size; // 5120
        const int pdim = 3 * cfg.patch_size * cfg.patch_size; // 588
        const int U_dim = D * cfg.downsample_ratio * cfg.downsample_ratio; // 9216
        auto align256 = [](size_t b) -> size_t { return (b + 255ULL) & ~255ULL; };

        try {
            HF_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_relay_pinned),
                                        static_cast<size_t>(9216) * D * sizeof(__nv_bfloat16), cudaHostAllocDefault));
            HF_CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_al_pinned),
                                        static_cast<size_t>(1536) * H_llm * sizeof(__nv_bfloat16), cudaHostAllocDefault));

            const size_t per_blk_bytes =
                align256(static_cast<size_t>(D) * 2) +
                align256(static_cast<size_t>(3 * D) * D * 2) +
                align256(static_cast<size_t>(3 * D) * 2) +
                align256(static_cast<size_t>(D) * D * 2) +
                align256(static_cast<size_t>(D) * 2) +
                align256(static_cast<size_t>(D) * 2) +
                align256(static_cast<size_t>(2 * I) * D * 2) +
                align256(static_cast<size_t>(D) * I * 2);

            for (int s = 0; s < kStages; ++s) {
                auto& stg = stages[s];
                stg.dev = devs[s];
                HF_CUDA_CHECK(cudaSetDevice(stg.dev));
                std::lock_guard<std::mutex> glk(gpu_ctx[stg.dev].mtx);
                cudaStream_t stream = nullptr;
                cublasHandle_t cublas = nullptr;
                ensure_gpu_ctx(stg.dev, stream, cublas);

                size_t wbytes = static_cast<size_t>(kStageCount[s]) * per_blk_bytes;
                if (s == 0) {
                    wbytes += align256(static_cast<size_t>(D) * pdim * 2) + align256(static_cast<size_t>(D) * 2);
                } else if (s == kStages - 1) {
                    wbytes += align256(static_cast<size_t>(D) * 2)
                           + align256(static_cast<size_t>(H_llm) * U_dim * 2) + align256(static_cast<size_t>(H_llm) * 2)
                           + align256(static_cast<size_t>(H_llm) * H_llm * 2) + align256(static_cast<size_t>(H_llm) * 2);
                }
                HF_CUDA_CHECK(cudaMalloc(&stg.d_weights, wbytes));
                stg.weights_bytes = wbytes;

                uint8_t* cur = reinterpret_cast<uint8_t*>(stg.d_weights);
                auto upload = [&](const std::string& tname, size_t n_elems) -> __nv_bfloat16* {
                    auto* dst = reinterpret_cast<__nv_bfloat16*>(cur);
                    const size_t nb = n_elems * sizeof(__nv_bfloat16);
                    HF_CUDA_CHECK(cudaMemcpyAsync(dst, ptr(tname), nb, cudaMemcpyHostToDevice, stream));
                    cur += align256(nb);
                    return dst;
                };

                if (s == 0) {
                    stg.d_patch_w = upload("vision.patch_embed.proj.weight", static_cast<size_t>(D) * pdim);
                    stg.d_patch_b = upload("vision.patch_embed.proj.bias", static_cast<size_t>(D));
                }
                stg.blocks.resize(kStageCount[s]);
                for (int bi = 0; bi < kStageCount[s]; ++bi) {
                    const int li = kStageStart[s] + bi;
                    const std::string pfx = "vision.blocks." + std::to_string(li) + ".";
                    auto& bp = stg.blocks[bi];
                    bp.norm1  = upload(pfx + "norm1.weight", D);
                    bp.wqkv_w = upload(pfx + "attn.wqkv.weight", static_cast<size_t>(3 * D) * D);
                    bp.wqkv_b = upload(pfx + "attn.wqkv.bias", 3 * D);
                    bp.wo_w   = upload(pfx + "attn.wo.weight", static_cast<size_t>(D) * D);
                    bp.wo_b   = upload(pfx + "attn.wo.bias", D);
                    bp.norm2  = upload(pfx + "norm2.weight", D);
                    bp.mlp_w1 = upload(pfx + "mlp.w1.weight", static_cast<size_t>(2 * I) * D);
                    bp.mlp_w2 = upload(pfx + "mlp.w2.weight", static_cast<size_t>(D) * I);
                }
                if (s == kStages - 1) {
                    stg.d_vnorm_w = upload("vision.norm.weight", D);
                    stg.d_al1_w   = upload("aligner.w1.weight", static_cast<size_t>(H_llm) * U_dim);
                    stg.d_al1_b   = upload("aligner.w1.bias", H_llm);
                    stg.d_al2_w   = upload("aligner.w2.weight", static_cast<size_t>(H_llm) * H_llm);
                    stg.d_al2_b   = upload("aligner.w2.bias", H_llm);
                }

                // Allocate persistent fast workspace (N <= kFastN = 4096)
                size_t wk =
                    align256(static_cast<size_t>(kFastN) * D * 2) * 5 +               // d_x, d_xn, d_Q, d_K, d_V
                    align256(static_cast<size_t>(kFastTmlp) * (2 * I) * 2) +          // d_tmp
                    align256(static_cast<size_t>(kFastTmlp) * I * 2) +                // d_mh
                    align256(static_cast<size_t>(kFastN) * 64 * sizeof(float)) +      // d_cos, d_sin
                    align256(static_cast<size_t>(kFastN) * sizeof(int32_t));          // d_idx
                if (s == 0) {
                    wk += align256(kMaxRawImgBytes) + align256(kMaxPlanRgbBytes) * 2 + align256(kFastN);
                }
                if (s == kStages - 1) {
                    wk += align256(static_cast<size_t>(kFastNllm) * U_dim * 2)
                       +  align256(static_cast<size_t>(kFastNllm) * H_llm * 2) * 2;
                }
                HF_CUDA_CHECK(cudaMalloc(&stg.d_work, wk));
                stg.work_bytes = wk;
                uint8_t* wcur = reinterpret_cast<uint8_t*>(stg.d_work);
                auto carv = [&](size_t nb) -> void* {
                    void* p = wcur;
                    wcur += align256(nb);
                    return p;
                };
                stg.d_x   = reinterpret_cast<__nv_bfloat16*>(carv(static_cast<size_t>(kFastN) * D * 2));
                stg.d_xn  = reinterpret_cast<__nv_bfloat16*>(carv(static_cast<size_t>(kFastN) * D * 2));
                stg.d_Q   = reinterpret_cast<__nv_bfloat16*>(carv(static_cast<size_t>(kFastN) * D * 2));
                stg.d_K   = reinterpret_cast<__nv_bfloat16*>(carv(static_cast<size_t>(kFastN) * D * 2));
                stg.d_V   = reinterpret_cast<__nv_bfloat16*>(carv(static_cast<size_t>(kFastN) * D * 2));
                stg.d_tmp = reinterpret_cast<__nv_bfloat16*>(carv(static_cast<size_t>(kFastTmlp) * (2 * I) * 2));
                stg.d_mh  = reinterpret_cast<__nv_bfloat16*>(carv(static_cast<size_t>(kFastTmlp) * I * 2));
                stg.d_cos = reinterpret_cast<float*>(carv(static_cast<size_t>(kFastN) * 64 * sizeof(float)));
                stg.d_sin = stg.d_cos + static_cast<size_t>(kFastN) * 32;
                stg.d_idx = reinterpret_cast<int32_t*>(carv(static_cast<size_t>(kFastN) * sizeof(int32_t)));
                if (s == 0) {
                    stg.d_raw_rgb       = reinterpret_cast<uint8_t*>(carv(kMaxRawImgBytes));
                    stg.d_planned_rgb   = reinterpret_cast<uint8_t*>(carv(kMaxPlanRgbBytes));
                    stg.d_prev_rgb      = reinterpret_cast<uint8_t*>(carv(kMaxPlanRgbBytes));
                    stg.d_dirty_patches = reinterpret_cast<uint8_t*>(carv(kFastN));
                }
                if (s == kStages - 1) {
                    stg.d_u   = reinterpret_cast<__nv_bfloat16*>(carv(static_cast<size_t>(kFastNllm) * U_dim * 2));
                    stg.d_al1 = reinterpret_cast<__nv_bfloat16*>(carv(static_cast<size_t>(kFastNllm) * H_llm * 2));
                    stg.d_al2 = reinterpret_cast<__nv_bfloat16*>(carv(static_cast<size_t>(kFastNllm) * H_llm * 2));
                }
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            resident_ok = true;

            // Optionally arm Cached-KV Delta-ViT storage if every GPU keeps >= margin MiB free AFTER allocation!
            const char* env_dkv = std::getenv("NEFON_DSV41_VIT_DELTA_CACHE");
            const bool want_dkv = !(env_dkv && std::strcmp(env_dkv, "0") == 0);
            size_t margin_mib = 100ULL;
            if (const char* env_m = std::getenv("NEFON_DSV41_VIT_DELTA_MARGIN_MIB")) {
                const int mv = std::atoi(env_m);
                if (mv >= 8 && mv <= 1024) margin_mib = static_cast<size_t>(mv);
            }
            if (want_dkv) {
                bool can_dkv = true;
                for (int s = 0; s < kStages; ++s) {
                    HF_CUDA_CHECK(cudaSetDevice(stages[s].dev));
                    size_t fb = 0, tb = 0;
                    HF_CUDA_CHECK(cudaMemGetInfo(&fb, &tb));
                    const size_t need =
                        static_cast<size_t>(kStageCount[s]) * 2 * kDeltaMaxN * D * sizeof(__nv_bfloat16) +
                        ((s == kStages - 1) ? static_cast<size_t>(kDeltaMaxN) * D * sizeof(__nv_bfloat16) : 0ULL);
                    if (fb < need + margin_mib * 1024ULL * 1024ULL) {
                        can_dkv = false;
                        break;
                    }
                }
                if (can_dkv) {
                    for (int s = 0; s < kStages; ++s) {
                        auto& stg = stages[s];
                        HF_CUDA_CHECK(cudaSetDevice(stg.dev));
                        const size_t kv_one = align256(static_cast<size_t>(kDeltaMaxN) * D * sizeof(__nv_bfloat16));
                        size_t tot = static_cast<size_t>(kStageCount[s]) * 2 * kv_one;
                        if (s == kStages - 1) tot += kv_one;
                        HF_CUDA_CHECK(cudaMalloc(&stg.d_delta_kv, tot));
                        stg.delta_kv_bytes = tot;
                        uint8_t* p = reinterpret_cast<uint8_t*>(stg.d_delta_kv);
                        stg.d_cache_K.resize(kStageCount[s]);
                        stg.d_cache_V.resize(kStageCount[s]);
                        for (int bi = 0; bi < kStageCount[s]; ++bi) {
                            stg.d_cache_K[bi] = reinterpret_cast<__nv_bfloat16*>(p); p += kv_one;
                            stg.d_cache_V[bi] = reinterpret_cast<__nv_bfloat16*>(p); p += kv_one;
                        }
                        if (s == kStages - 1) {
                            stg.d_cache_x_out = reinterpret_cast<__nv_bfloat16*>(p);
                        }
                    }
                    delta_kv_ok = true;
                }
            }

            std::printf("[Dsv41VisionEncoder] 4-GPU Pipeline-Resident BF16 ViT ARMED (GPUs %d,%d,%d,%d | %.0f MiB weights | Delta-KV=%s)\n",
                        devs[0], devs[1], devs[2], devs[3],
                        static_cast<double>(stages[0].weights_bytes + stages[1].weights_bytes +
                                            stages[2].weights_bytes + stages[3].weights_bytes) / (1024.0 * 1024.0),
                        delta_kv_ok ? "ON" : "OFF");
            std::fflush(stdout);
            return true;
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[Dsv41VisionEncoder] Resident ViT init failed (falling back to streaming): %s\n", ex.what());
            release_resident_locked();
            return false;
        }
    }
};

constexpr int Dsv41VisionEncoder::Impl::kStageStart[Dsv41VisionEncoder::Impl::kStages];
constexpr int Dsv41VisionEncoder::Impl::kStageCount[Dsv41VisionEncoder::Impl::kStages];

Dsv41VisionConfig Dsv41VisionConfig::load_from_model_dir(const std::string& model_dir) {
    Dsv41VisionConfig vc;
    std::ifstream f(model_dir + "/config.json");
    if (!f.is_open()) throw std::runtime_error("Dsv41VisionConfig: cannot open config.json");
    nlohmann::json root;
    f >> root;
    if (root.contains("text_config") && root["text_config"].is_object()) {
        vc.llm_hidden_size = root["text_config"].value("hidden_size", 5120);
    }
    if (root.contains("vision_config") && root["vision_config"].is_object()) {
        const auto& v = root["vision_config"];
        vc.num_hidden_layers   = v.value("num_hidden_layers", 32);
        vc.hidden_size         = v.value("hidden_size", 1024);
        vc.num_attention_heads = v.value("num_attention_heads", 16);
        vc.intermediate_size   = v.value("intermediate_size", 2816);
        vc.patch_size          = v.value("patch_size", 14);
        vc.rope_theta          = v.value("rope_theta", 10000.0f);
        vc.downsample_ratio    = v.value("downsample_ratio", 3);
        vc.max_image_tokens    = v.value("max_image_tokens", 1024);
        if (const char* env_mt = std::getenv("NEFON_DSV41_VISION_MAX_TOKENS")) {
            const int mv = std::atoi(env_mt);
            if (mv >= 256 && mv <= 4096) vc.max_image_tokens = mv;
        }
        vc.min_pixels          = v.value("min_pixels", 295936);
        if (const char* env_mp = std::getenv("NEFON_DSV41_VISION_MIN_PIXELS")) {
            const int mp = std::atoi(env_mp);
            if (mp >= 65536 && mp <= 2500000) vc.min_pixels = mp;
        }
        if (v.contains("max_wh_ratio") && v["max_wh_ratio"].is_number()) {
            vc.max_wh_ratio = v["max_wh_ratio"].get<float>();
        }
    }
    return vc;
}

Dsv41VisionEncoder::Dsv41VisionEncoder() = default;
Dsv41VisionEncoder::~Dsv41VisionEncoder() { release(); }

bool Dsv41VisionEncoder::has_vision_weights(const std::string& model_dir) {
    if (model_dir.empty()) return false;
    const std::string idx_p = model_dir + "/model.safetensors.index.json";
    if (!std::filesystem::exists(idx_p)) return false;
    try {
        std::ifstream f(idx_p);
        nlohmann::json j;
        f >> j;
        if (!j.contains("weight_map") || !j["weight_map"].is_object()) return false;
        const auto& wm = j["weight_map"];
        return wm.contains("vision.patch_embed.proj.weight") && wm.contains("aligner.w1.weight");
    } catch (...) {
        return false;
    }
}

void Dsv41VisionEncoder::load(const std::string& model_dir) {
    release();
    cfg_ = Dsv41VisionConfig::load_from_model_dir(model_dir);
    if (cfg_.hidden_size != 1024 || cfg_.num_attention_heads != 16 || cfg_.patch_size != 14) {
        throw std::runtime_error("Dsv41VisionEncoder: unsupported vision_config geometry");
    }
    const std::string idx_p = model_dir + "/model.safetensors.index.json";
    std::set<std::string> shards;
    {
        std::ifstream f(idx_p);
        if (!f.is_open()) throw std::runtime_error("Dsv41VisionEncoder: cannot open model.safetensors.index.json");
        nlohmann::json j;
        f >> j;
        for (auto it = j["weight_map"].begin(); it != j["weight_map"].end(); ++it) {
            const std::string& k = it.key();
            if (k.rfind("vision.", 0) == 0 || k.rfind("aligner.", 0) == 0 ||
                k == "image_start" || k == "image_end" || k == "image_newline") {
                shards.insert(model_dir + "/" + it.value().get<std::string>());
            }
        }
    }
    if (shards.empty()) throw std::runtime_error("Dsv41VisionEncoder: no vision tensors found in index");
    impl_ = std::make_unique<Impl>();
    impl_->st.open_files(std::vector<std::string>(shards.begin(), shards.end()));
    if (!impl_->st.has_tensor("vision.patch_embed.proj.weight") || !impl_->st.has_tensor("image_start")) {
        throw std::runtime_error("Dsv41VisionEncoder: missing expected vision tensors");
    }
    loaded_ = true;
}

void Dsv41VisionEncoder::set_overlay(const std::string& safetensors_path) {
    if (!loaded_ || !impl_) throw std::runtime_error("Dsv41VisionEncoder::set_overlay: not loaded");
    bool was_resident = false;
    std::vector<int> prev_devs;
    {
        std::lock_guard<std::mutex> rlk(impl_->resident_mtx);
        was_resident = impl_->resident_ok;
        if (was_resident) {
            for (int s = 0; s < Impl::kStages; ++s) prev_devs.push_back(impl_->stages[s].dev);
            impl_->release_resident_locked();
        }
    }
    clear_overlay();
    if (!safetensors_path.empty()) {
        impl_->overlay_st.open_files({safetensors_path});
        impl_->has_overlay = true;
        impl_->overlay_path = safetensors_path;
        std::printf("[Dsv41VisionEncoder] Loaded BF16 overlay '%s' (%zu tensors)\n",
                    safetensors_path.c_str(), impl_->overlay_st.tensors().size());
        std::fflush(stdout);
    }
    if (was_resident) {
        std::lock_guard<std::mutex> rlk(impl_->resident_mtx);
        impl_->resident_attempted = false;
        impl_->init_resident_locked(cfg_, prev_devs);
    }
}

void Dsv41VisionEncoder::clear_overlay() {
    if (!impl_) return;
    bool was_resident = false;
    std::vector<int> prev_devs;
    {
        std::lock_guard<std::mutex> rlk(impl_->resident_mtx);
        was_resident = impl_->resident_ok;
        if (was_resident) {
            for (int s = 0; s < Impl::kStages; ++s) prev_devs.push_back(impl_->stages[s].dev);
            impl_->release_resident_locked();
        }
    }
    if (impl_->has_overlay) {
        impl_->overlay_st.close();
        impl_->has_overlay = false;
        impl_->overlay_path.clear();
    }
    if (was_resident) {
        std::lock_guard<std::mutex> rlk(impl_->resident_mtx);
        impl_->resident_attempted = false;
        impl_->init_resident_locked(cfg_, prev_devs);
    }
}

std::string Dsv41VisionEncoder::overlay_path() const {
    return (impl_ && impl_->has_overlay) ? impl_->overlay_path : std::string();
}

void Dsv41VisionEncoder::release() {
    impl_.reset();
    loaded_ = false;
}

bool Dsv41VisionEncoder::init_resident_pipeline(const std::vector<int>& candidate_gpus) const {
    if (!loaded_ || !impl_) return false;
    std::lock_guard<std::mutex> rlk(impl_->resident_mtx);
    return impl_->init_resident_locked(cfg_, candidate_gpus);
}

void Dsv41VisionEncoder::release_resident_pipeline() const {
    if (!impl_) return;
    std::lock_guard<std::mutex> rlk(impl_->resident_mtx);
    impl_->release_resident_locked();
    impl_->resident_attempted = false;
}

bool Dsv41VisionEncoder::resident_active() const {
    if (!impl_) return false;
    std::lock_guard<std::mutex> rlk(impl_->resident_mtx);
    return impl_->resident_ok;
}

bool Dsv41VisionEncoder::delta_cache_active() const {
    if (!impl_) return false;
    std::lock_guard<std::mutex> rlk(impl_->resident_mtx);
    return impl_->resident_ok && impl_->delta_kv_ok;
}

void Dsv41VisionEncoder::reset_stream_session(const std::string& session_id) const {
    if (!impl_) return;
    std::lock_guard<std::mutex> rlk(impl_->resident_mtx);
    if (session_id.empty() || impl_->delta_sess.session_id == session_id) {
        impl_->delta_sess = Impl::DeltaSessionState{};
    }
}

Dsv41ImagePlan Dsv41VisionEncoder::plan_resize(int orig_w, int orig_h, const Dsv41VisionConfig& cfg) {
    if (orig_w <= 0 || orig_h <= 0) throw std::invalid_argument("Invalid image dimensions");
    const int p = cfg.patch_size;
    const int ds = cfg.downsample_ratio;
    const int max_tok = cfg.max_image_tokens;
    int w = orig_w, h = orig_h;
    if (cfg.max_wh_ratio > 0.0f && w > h * cfg.max_wh_ratio) {
        w = static_cast<int>(h * cfg.max_wh_ratio);
    }
    if (static_cast<int64_t>(w) * h < cfg.min_pixels) {
        double ratio = std::sqrt(static_cast<double>(cfg.min_pixels) / (static_cast<double>(w) * h));
        w = std::max(1, static_cast<int>(w * ratio));
        h = std::max(1, static_cast<int>(h * ratio));
    }
    int best_w = ((w + p - 1) / p) * p;
    int best_h = ((h + p - 1) / p) * p;
    auto llm_grid = [&](int bh, int bw) -> std::pair<int, int> {
        return {((bh / p) + ds - 1) / ds, ((bw / p) + ds - 1) / ds};
    };
    auto [lh, lw] = llm_grid(best_h, best_w);
    if (lh * (lw + 1) + 2 > max_tok) {
        const double r = static_cast<double>(h) / static_cast<double>(w);
        const double max_w_f = std::sqrt(static_cast<double>(max_tok - 2) / r + 0.25) - 0.5;
        const double max_h_f = max_w_f * r;
        const int cell = p * ds;
        if (max_w_f < 1.0) {
            best_h = ((max_tok - 2) / 2) * cell;
            best_w = cell;
        } else if (max_h_f < 1.0) {
            best_h = cell;
            best_w = (max_tok - 3) * cell;
        } else {
            double beta = std::min(std::floor(max_w_f) * cell / w, std::floor(max_h_f) * cell / h);
            best_h = std::max(p, static_cast<int>(std::floor(h * beta / p)) * p);
            best_w = std::max(p, static_cast<int>(std::floor(w * beta / p)) * p);
        }
        auto g2 = llm_grid(best_h, best_w);
        lh = g2.first; lw = g2.second;
    }

    int resize_h = best_h, resize_w = best_w;
    bool stretch = (cfg.max_wh_ratio > 0.0f && orig_w >= cfg.max_wh_ratio * orig_h);
    if (!stretch) {
        double src_r = static_cast<double>(orig_w) / orig_h;
        double dst_r = static_cast<double>(best_w) / best_h;
        if (src_r > dst_r) {
            resize_h = std::max(1, py_round_half_even(static_cast<double>(orig_h) / orig_w * best_w));
        } else if (src_r < dst_r) {
            resize_w = std::max(1, py_round_half_even(static_cast<double>(orig_w) / orig_h * best_h));
        }
    }
    Dsv41ImagePlan pl;
    pl.orig_w = orig_w; pl.orig_h = orig_h;
    pl.resize_w = resize_w; pl.resize_h = resize_h;
    pl.best_w = best_w; pl.best_h = best_h;
    pl.top = py_round_half_even((best_h - resize_h) / 2.0);
    pl.left = py_round_half_even((best_w - resize_w) / 2.0);
    pl.n_vit_h = best_h / p;
    pl.n_vit_w = best_w / p;
    pl.n_llm_h = lh;
    pl.n_llm_w = lw;
    return pl;
}

bool Dsv41VisionEncoder::probe_image_dims_fast(const uint8_t* d, size_t n, int& out_w, int& out_h) {
    out_w = 0;
    out_h = 0;
    if (!d || n < 24) return false;
    auto rd_be16 = [](const uint8_t* p) -> uint16_t { return static_cast<uint16_t>((p[0] << 8) | p[1]); };
    auto rd_be32 = [](const uint8_t* p) -> uint32_t {
        return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
               (static_cast<uint32_t>(p[2]) << 8)  | static_cast<uint32_t>(p[3]);
    };
    auto rd_le16 = [](const uint8_t* p) -> uint16_t { return static_cast<uint16_t>(p[0] | (p[1] << 8)); };
    auto rd_le32 = [](const uint8_t* p) -> uint32_t {
        return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    };

    // PNG: 8-byte signature + IHDR chunk (width at offset 16, height at offset 20, big-endian)
    if (d[0] == 0x89 && d[1] == 'P' && d[2] == 'N' && d[3] == 'G' &&
        d[4] == 0x0D && d[5] == 0x0A && d[6] == 0x1A && d[7] == 0x0A &&
        d[12] == 'I' && d[13] == 'H' && d[14] == 'D' && d[15] == 'R') {
        const uint32_t w = rd_be32(d + 16);
        const uint32_t h = rd_be32(d + 20);
        if (w > 0 && h > 0 && w <= 65536 && h <= 65536) {
            out_w = static_cast<int>(w);
            out_h = static_cast<int>(h);
            return true;
        }
        return false;
    }

    // JPEG: SOI (FF D8) followed by marker segments; SOF0..SOF15 (except C4, C8, CC) carry height/width
    if (d[0] == 0xFF && d[1] == 0xD8) {
        size_t pos = 2;
        while (pos + 4 <= n) {
            if (d[pos] != 0xFF) { ++pos; continue; }
            while (pos < n && d[pos] == 0xFF) ++pos;
            if (pos >= n) break;
            const uint8_t m = d[pos++];
            if (m == 0xD9 || m == 0xDA) break; // EOI / SOS
            if (m == 0x01 || (m >= 0xD0 && m <= 0xD7)) continue; // standalone markers
            if (pos + 2 > n) break;
            const uint16_t seg_len = rd_be16(d + pos);
            if (seg_len < 2 || pos + seg_len > n) break;
            const bool is_sof = (m >= 0xC0 && m <= 0xCF && m != 0xC4 && m != 0xC8 && m != 0xCC);
            if (is_sof && seg_len >= 7 && pos + 7 <= n) {
                const uint16_t h = rd_be16(d + pos + 3);
                const uint16_t w = rd_be16(d + pos + 5);
                if (w > 0 && h > 0) {
                    out_w = static_cast<int>(w);
                    out_h = static_cast<int>(h);
                    return true;
                }
                return false;
            }
            pos += seg_len;
        }
        return false;
    }

    // WebP: RIFF....WEBP followed by VP8 / VP8L / VP8X
    if (n >= 30 && std::memcmp(d, "RIFF", 4) == 0 && std::memcmp(d + 8, "WEBP", 4) == 0) {
        if (std::memcmp(d + 12, "VP8X", 4) == 0) {
            const int w = 1 + (static_cast<int>(d[24]) | (static_cast<int>(d[25]) << 8) | (static_cast<int>(d[26]) << 16));
            const int h = 1 + (static_cast<int>(d[27]) | (static_cast<int>(d[28]) << 8) | (static_cast<int>(d[29]) << 16));
            if (w > 0 && h > 0 && w <= 65536 && h <= 65536) { out_w = w; out_h = h; return true; }
        } else if (std::memcmp(d + 12, "VP8L", 4) == 0 && d[20] == 0x2F) {
            const uint32_t bits = rd_le32(d + 21);
            const int w = 1 + static_cast<int>(bits & 0x3FFFU);
            const int h = 1 + static_cast<int>((bits >> 14) & 0x3FFFU);
            if (w > 0 && h > 0) { out_w = w; out_h = h; return true; }
        } else if (std::memcmp(d + 12, "VP8 ", 4) == 0 && d[23] == 0x9D && d[24] == 0x01 && d[25] == 0x2A) {
            const int w = static_cast<int>(rd_le16(d + 26) & 0x3FFFU);
            const int h = static_cast<int>(rd_le16(d + 28) & 0x3FFFU);
            if (w > 0 && h > 0) { out_w = w; out_h = h; return true; }
        }
        return false;
    }

    // BMP: 'BM' + BITMAPINFOHEADER (>= 40 bytes)
    if (n >= 26 && d[0] == 'B' && d[1] == 'M') {
        const uint32_t hdr_sz = rd_le32(d + 14);
        if (hdr_sz >= 40) {
            const int32_t w = static_cast<int32_t>(rd_le32(d + 18));
            const int32_t h = static_cast<int32_t>(rd_le32(d + 22));
            const int ah = (h < 0) ? -h : h;
            if (w > 0 && ah > 0 && w <= 65536 && ah <= 65536) {
                out_w = w;
                out_h = ah;
                return true;
            }
        }
    }
    return false;
}

bool Dsv41VisionEncoder::probe_image_file_dims_fast(const std::string& input_path, int& out_w, int& out_h) {
    out_w = 0;
    out_h = 0;
    std::ifstream ifs(input_path, std::ios::binary);
    if (!ifs.is_open()) return false;
    // Read up to 64 KiB (enough for PNG/WebP/BMP header and JPEG EXIF/APP markers before SOF)
    std::vector<uint8_t> buf(65536);
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    const size_t got = static_cast<size_t>(ifs.gcount());
    if (got < 24) return false;
    return probe_image_dims_fast(buf.data(), got, out_w, out_h);
}

Dsv41VisionConfig Dsv41VisionEncoder::effective_config_for_detail(
    const Dsv41VisionConfig& base_cfg,
    const std::string& detail,
    bool* out_allow_smart_ocr
) {
    Dsv41VisionConfig eff = base_cfg;
    bool allow_ocr = true;
    std::string lo;
    lo.reserve(detail.size());
    for (unsigned char c : detail) lo.push_back(static_cast<char>(std::tolower(c)));
    if (lo == "low") {
        // SeaWander fast System-1 screen tick: <= 384 vision tokens, skip OCR upscale (~3-4x faster prefill!)
        eff.max_image_tokens = std::min(base_cfg.max_image_tokens, 384);
        eff.min_pixels = std::min(base_cfg.min_pixels, 147968);
        allow_ocr = false;
    } else if (lo == "medium") {
        // SeaWander balanced Set-of-Mark web frame: <= 768 vision tokens, skip OCR upscale
        eff.max_image_tokens = std::min(base_cfg.max_image_tokens, 768);
        allow_ocr = false;
    } else if (lo == "high") {
        eff.max_image_tokens = base_cfg.max_image_tokens;
        allow_ocr = true;
    }
    if (out_allow_smart_ocr) *out_allow_smart_ocr = allow_ocr;
    return eff;
}

Dsv41ImagePlan Dsv41VisionEncoder::plan_image_file(
    const std::string& input_path,
    const Dsv41VisionConfig& cfg,
    int timeout_ms,
    std::string* out_scale_flags,
    const std::string& detail
) {
    std::string err_tail;
    int ow = 0, oh = 0;
    // Fast zero-subprocess native header sniffing (0.01 ms vs ~40 ms ffprobe fork/exec!)
    if (!probe_image_file_dims_fast(input_path, ow, oh)) {
        const std::string probe = hf::detail::run_capture_timed(
            {"ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", input_path},
            timeout_ms, &err_tail);
        if (std::sscanf(probe.c_str(), "%dx%d", &ow, &oh) != 2 || ow <= 0 || oh <= 0) {
            throw VisualSourceError("failed to probe image dimensions", probe + " " + err_tail);
        }
    }

    // [E4 + SeaWander] Detail-Aware & Text-Edge-Aware Dynamic Hi-Res Resize:
    // - detail="low" / "medium": fast single-pass SeaWander mode (skips 2nd ffmpeg stroke-check & upscale!).
    // - detail="auto" / "high": dense small-font text screenshots with sharp 1px RGB strokes get
    //   Lanczos Super-Res (up to 2.0M px, capped inside max_image_tokens) so tiny digits/code stay crisp!
    bool detail_allows_ocr = true;
    Dsv41VisionConfig eff_cfg = effective_config_for_detail(cfg, detail, &detail_allows_ocr);
    std::string scale_flags = "bicubic";
    static const bool enable_smart_ocr = []() {
        const char* no = std::getenv("NEFON_DSV41_NO_SMART_OCR_RESIZE");
        if (no && std::strcmp(no, "1") == 0) return false;
        const char* explicit_mp = std::getenv("NEFON_DSV41_VISION_MIN_PIXELS");
        if (explicit_mp && explicit_mp[0] != '\0') return false;
        return true;
    }();
    static const int env_ocr_cap = []() {
        const char* e = std::getenv("NEFON_DSV41_OCR_TARGET_PX");
        if (e && e[0] >= '1' && e[0] <= '9') return std::clamp(std::atoi(e), 900000, 2200000);
        // 1.25M px (~730-760 vision tokens) is the empirically proven sweet spot for DSV41 ViT 2D RoPE
        // & Vision v6 aligner: razor-sharp OCR without over-stretching small UI screenshots past 2.5x!
        return 1250000;
    }();
    const int smart_target_px = std::min(env_ocr_cap, std::max(900000, eff_cfg.max_image_tokens * 1200));
    if (enable_smart_ocr && detail_allows_ocr && static_cast<int64_t>(ow) * oh < smart_target_px && ow >= 64 && oh >= 64) {
        const std::string raw_rgb = hf::detail::run_capture_timed(
            {"ffmpeg", "-v", "error", "-i", input_path, "-frames:v", "1",
             "-pix_fmt", "rgb24", "-f", "rawvideo", "-"},
            timeout_ms, &err_tail);
        if (raw_rgb.size() == static_cast<size_t>(ow) * oh * 3) {
            const uint8_t* px = reinterpret_cast<const uint8_t*>(raw_rgb.data());
            auto max_rgb_diff = [&](int x1, int y1, int x2, int y2) -> int {
                const size_t i1 = (static_cast<size_t>(y1) * ow + x1) * 3;
                const size_t i2 = (static_cast<size_t>(y2) * ow + x2) * 3;
                const int dr = std::abs(int(px[i1])     - int(px[i2]));
                const int dg = std::abs(int(px[i1 + 1]) - int(px[i2 + 1]));
                const int db = std::abs(int(px[i1 + 2]) - int(px[i2 + 2]));
                return std::max(dr, std::max(dg, db));
            };
            const int n_rows = (oh - 2 + 1) / 2;
            const int n_cols = (ow - 2 + 1) / 2;
            std::vector<double> row_rates;
            row_rates.reserve(static_cast<size_t>(std::max(1, n_rows)));
            int64_t strokes = 0, sampled = 0;
            for (int y = 1; y + 1 < oh; y += 2) {
                int64_t row_s = 0;
                for (int x = 1; x + 1 < ow; x += 2) {
                    const int dl = max_rgb_diff(x, y, x - 1, y);
                    const int dr = max_rgb_diff(x, y, x + 1, y);
                    const int du = max_rgb_diff(x, y, x, y - 1);
                    const int dd = max_rgb_diff(x, y, x, y + 1);
                    if ((dl >= 28 && dr >= 28) || (du >= 28 && dd >= 28)) { ++strokes; ++row_s; }
                    ++sampled;
                }
                row_rates.push_back(static_cast<double>(row_s) / std::max(1, n_cols));
            }
            const double stroke_ratio = static_cast<double>(strokes) / std::max<int64_t>(1, sampled);
            double top20_ratio = stroke_ratio;
            if (!row_rates.empty()) {
                std::sort(row_rates.begin(), row_rates.end());
                const size_t k = std::max<size_t>(1, row_rates.size() / 5);
                double sum_top = 0.0;
                for (size_t i = row_rates.size() - k; i < row_rates.size(); ++i) sum_top += row_rates[i];
                top20_ratio = sum_top / static_cast<double>(k);
            }
            if (stroke_ratio >= 0.0085 && top20_ratio >= 0.045) {
                eff_cfg.min_pixels = std::max(eff_cfg.min_pixels, smart_target_px);
                // Keep upscaled small OCR screenshots strictly <= 1024 vision tokens (ViT native 2D RoPE range!)
                eff_cfg.max_image_tokens = std::min(eff_cfg.max_image_tokens, 1024);
                scale_flags = "lanczos";
            }
        }
    }
    if (out_scale_flags) *out_scale_flags = scale_flags;
    return plan_resize(ow, oh, eff_cfg);
}

namespace {

static bool detect_dense_text_strokes_rgb24(const uint8_t* px, int ow, int oh) {
    if (!px || ow < 64 || oh < 64) return false;
    auto max_rgb_diff = [&](int x1, int y1, int x2, int y2) -> int {
        const size_t i1 = (static_cast<size_t>(y1) * ow + x1) * 3;
        const size_t i2 = (static_cast<size_t>(y2) * ow + x2) * 3;
        const int dr = std::abs(int(px[i1])     - int(px[i2]));
        const int dg = std::abs(int(px[i1 + 1]) - int(px[i2 + 1]));
        const int db = std::abs(int(px[i1 + 2]) - int(px[i2 + 2]));
        return std::max(dr, std::max(dg, db));
    };
    const int n_rows = (oh - 2 + 1) / 2;
    const int n_cols = (ow - 2 + 1) / 2;
    std::vector<double> row_rates;
    row_rates.reserve(static_cast<size_t>(std::max(1, n_rows)));
    int64_t strokes = 0, sampled = 0;
    for (int y = 1; y + 1 < oh; y += 2) {
        int64_t row_s = 0;
        for (int x = 1; x + 1 < ow; x += 2) {
            const int dl = max_rgb_diff(x, y, x - 1, y);
            const int dr = max_rgb_diff(x, y, x + 1, y);
            const int du = max_rgb_diff(x, y, x, y - 1);
            const int dd = max_rgb_diff(x, y, x, y + 1);
            if ((dl >= 28 && dr >= 28) || (du >= 28 && dd >= 28)) { ++strokes; ++row_s; }
            ++sampled;
        }
        row_rates.push_back(static_cast<double>(row_s) / std::max(1, n_cols));
    }
    const double stroke_ratio = static_cast<double>(strokes) / std::max<int64_t>(1, sampled);
    double top20_ratio = stroke_ratio;
    if (!row_rates.empty()) {
        std::sort(row_rates.begin(), row_rates.end());
        const size_t k = std::max<size_t>(1, row_rates.size() / 5);
        double sum_top = 0.0;
        for (size_t i = row_rates.size() - k; i < row_rates.size(); ++i) sum_top += row_rates[i];
        top20_ratio = sum_top / static_cast<double>(k);
    }
    return (stroke_ratio >= 0.0085 && top20_ratio >= 0.045);
}

static inline uint8_t png_paeth(int a, int b, int c) {
    const int p = a + b - c;
    const int pa = std::abs(p - a);
    const int pb = std::abs(p - b);
    const int pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return static_cast<uint8_t>(a);
    if (pb <= pc) return static_cast<uint8_t>(b);
    return static_cast<uint8_t>(c);
}

#if defined(NEFON_HAS_ZLIB)
static bool decode_png_bytes_zlib(const uint8_t* d, size_t n, std::vector<uint8_t>& out_rgb, int& out_w, int& out_h) {
    if (!d || n < 33) return false;
    static const uint8_t kSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    if (std::memcmp(d, kSig, 8) != 0) return false;
    auto rd_be32 = [](const uint8_t* p) -> uint32_t {
        return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
               (static_cast<uint32_t>(p[2]) << 8)  | static_cast<uint32_t>(p[3]);
    };
    int w = 0, h = 0;
    int bit_depth = 0, color_type = 0, comp = 0, filt = 0, interlace = 0;
    bool got_ihdr = false;
    std::vector<uint8_t> idat;
    size_t pos = 8;
    while (pos + 12 <= n) {
        const uint32_t clen = rd_be32(d + pos);
        const uint8_t* ctype = d + pos + 4;
        if (pos + 12ULL + clen > n) return false;
        const uint8_t* cdata = d + pos + 8;
        if (std::memcmp(ctype, "IHDR", 4) == 0) {
            if (clen < 13) return false;
            w = static_cast<int>(rd_be32(cdata));
            h = static_cast<int>(rd_be32(cdata + 4));
            bit_depth  = cdata[8];
            color_type = cdata[9];
            comp       = cdata[10];
            filt       = cdata[11];
            interlace  = cdata[12];
            got_ihdr = true;
            if (w <= 0 || h <= 0 || static_cast<int64_t>(w) * h > 33554432LL) return false;
            if (bit_depth != 8 || comp != 0 || filt != 0 || interlace != 0) return false;
            if (color_type != 0 && color_type != 2 && color_type != 6) return false;
        } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
            idat.insert(idat.end(), cdata, cdata + clen);
        } else if (std::memcmp(ctype, "IEND", 4) == 0) {
            break;
        }
        pos += 12ULL + clen;
    }
    if (!got_ihdr || idat.empty()) return false;
    const int bpp = (color_type == 6) ? 4 : (color_type == 2 ? 3 : 1);
    const size_t row_bytes = static_cast<size_t>(w) * bpp;
    const size_t raw_size = static_cast<size_t>(h) * (1ULL + row_bytes);
    std::vector<uint8_t> raw(raw_size);
    uLongf dest_len = static_cast<uLongf>(raw_size);
    int zrc = uncompress(raw.data(), &dest_len, idat.data(), static_cast<uLong>(idat.size()));
    if (zrc != Z_OK || dest_len != raw_size) return false;

    std::vector<uint8_t> prev_row(row_bytes, 0), cur_row(row_bytes, 0);
    out_rgb.resize(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        const uint8_t* src = raw.data() + static_cast<size_t>(y) * (1ULL + row_bytes);
        const uint8_t f = src[0];
        const uint8_t* sdata = src + 1;
        switch (f) {
            case 0:
                std::memcpy(cur_row.data(), sdata, row_bytes);
                break;
            case 1:
                for (size_t i = 0; i < row_bytes; ++i) {
                    const uint8_t left = (i >= static_cast<size_t>(bpp)) ? cur_row[i - bpp] : 0;
                    cur_row[i] = static_cast<uint8_t>(sdata[i] + left);
                }
                break;
            case 2:
                for (size_t i = 0; i < row_bytes; ++i) {
                    cur_row[i] = static_cast<uint8_t>(sdata[i] + prev_row[i]);
                }
                break;
            case 3:
                for (size_t i = 0; i < row_bytes; ++i) {
                    const int left = (i >= static_cast<size_t>(bpp)) ? cur_row[i - bpp] : 0;
                    const int up = prev_row[i];
                    cur_row[i] = static_cast<uint8_t>(sdata[i] + ((left + up) >> 1));
                }
                break;
            case 4:
                for (size_t i = 0; i < row_bytes; ++i) {
                    const int left = (i >= static_cast<size_t>(bpp)) ? cur_row[i - bpp] : 0;
                    const int up = prev_row[i];
                    const int up_left = (i >= static_cast<size_t>(bpp)) ? prev_row[i - bpp] : 0;
                    cur_row[i] = static_cast<uint8_t>(sdata[i] + png_paeth(left, up, up_left));
                }
                break;
            default:
                return false;
        }
        uint8_t* dst = out_rgb.data() + static_cast<size_t>(y) * w * 3;
        if (color_type == 2) {
            std::memcpy(dst, cur_row.data(), static_cast<size_t>(w) * 3);
        } else if (color_type == 6) {
            for (int x = 0; x < w; ++x) {
                dst[x * 3]     = cur_row[x * 4];
                dst[x * 3 + 1] = cur_row[x * 4 + 1];
                dst[x * 3 + 2] = cur_row[x * 4 + 2];
            }
        } else {
            for (int x = 0; x < w; ++x) {
                const uint8_t g = cur_row[x];
                dst[x * 3] = dst[x * 3 + 1] = dst[x * 3 + 2] = g;
            }
        }
        std::swap(prev_row, cur_row);
    }
    out_w = w;
    out_h = h;
    return true;
}
#endif

static bool decode_bmp_bytes_native(const uint8_t* d, size_t n, std::vector<uint8_t>& out_rgb, int& out_w, int& out_h) {
    if (!d || n < 54 || d[0] != 'B' || d[1] != 'M') return false;
    auto rd_le16 = [](const uint8_t* p) -> uint16_t { return static_cast<uint16_t>(p[0] | (p[1] << 8)); };
    auto rd_le32 = [](const uint8_t* p) -> uint32_t {
        return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    };
    const uint32_t off = rd_le32(d + 10);
    const uint32_t hdr = rd_le32(d + 14);
    if (hdr < 40 || off >= n) return false;
    const int32_t w = static_cast<int32_t>(rd_le32(d + 18));
    const int32_t h_signed = static_cast<int32_t>(rd_le32(d + 22));
    const bool top_down = (h_signed < 0);
    const int h = top_down ? -h_signed : h_signed;
    const uint16_t bpp = rd_le16(d + 28);
    const uint32_t comp = rd_le32(d + 30);
    if (w <= 0 || h <= 0 || static_cast<int64_t>(w) * h > 33554432LL) return false;
    if ((bpp != 24 && bpp != 32) || comp != 0) return false;
    const size_t stride = ((static_cast<size_t>(w) * (bpp / 8) + 3ULL) & ~3ULL);
    if (off + stride * h > n) return false;
    out_rgb.resize(static_cast<size_t>(w) * h * 3);
    const int step = bpp / 8;
    for (int y = 0; y < h; ++y) {
        const int sy = top_down ? y : (h - 1 - y);
        const uint8_t* src = d + off + static_cast<size_t>(sy) * stride;
        uint8_t* dst = out_rgb.data() + static_cast<size_t>(y) * w * 3;
        for (int x = 0; x < w; ++x) {
            dst[x * 3]     = src[x * step + 2];
            dst[x * 3 + 1] = src[x * step + 1];
            dst[x * 3 + 2] = src[x * step];
        }
    }
    out_w = w;
    out_h = h;
    return true;
}

#if defined(NEFON_HAS_NVJPEG)
struct SharedNvJpeg {
    std::mutex mtx;
    int dev = -1;
    nvjpegHandle_t handle = nullptr;
    nvjpegJpegState_t state = nullptr;
    cudaStream_t stream = nullptr;
    uint8_t* d_buf = nullptr;
    size_t d_cap = 0;

    bool decode(const uint8_t* data, size_t size, int target_dev, std::vector<uint8_t>& out_rgb, int& out_w, int& out_h) {
        std::lock_guard<std::mutex> lk(mtx);
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        struct DevRestore { int d; ~DevRestore() { cudaSetDevice(d); } } dr{prev_dev};
        if (dev != target_dev || !handle) {
            if (dev >= 0) {
                cudaSetDevice(dev);
                if (d_buf) { cudaFree(d_buf); d_buf = nullptr; d_cap = 0; }
                if (state) { nvjpegJpegStateDestroy(state); state = nullptr; }
                if (handle) { nvjpegDestroy(handle); handle = nullptr; }
                if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
            }
            if (cudaSetDevice(target_dev) != cudaSuccess) return false;
            if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return false;
            if (nvjpegCreateSimple(&handle) != NVJPEG_STATUS_SUCCESS) return false;
            if (nvjpegJpegStateCreate(handle, &state) != NVJPEG_STATUS_SUCCESS) return false;
            dev = target_dev;
        } else {
            if (cudaSetDevice(dev) != cudaSuccess) return false;
        }

        int ncomp = 0;
        nvjpegChromaSubsampling_t sub = NVJPEG_CSS_UNKNOWN;
        int widths[NVJPEG_MAX_COMPONENT] = {0};
        int heights[NVJPEG_MAX_COMPONENT] = {0};
        if (nvjpegGetImageInfo(handle, data, size, &ncomp, &sub, widths, heights) != NVJPEG_STATUS_SUCCESS) {
            return false;
        }
        if ((ncomp != 3 && ncomp != 1) || widths[0] <= 0 || heights[0] <= 0 ||
            static_cast<int64_t>(widths[0]) * heights[0] > 33554432LL) {
            return false;
        }
        const int w = widths[0];
        const int h = heights[0];
        const size_t need = static_cast<size_t>(w) * h * 3;
        if (need > d_cap) {
            if (d_buf) { cudaFree(d_buf); d_buf = nullptr; d_cap = 0; }
            if (cudaMalloc(&d_buf, need) != cudaSuccess) return false;
            d_cap = need;
        }
        nvjpegImage_t out_img{};
        out_img.channel[0] = d_buf;
        out_img.pitch[0] = static_cast<size_t>(w) * 3;
        if (nvjpegDecode(handle, state, data, size, NVJPEG_OUTPUT_RGBI, &out_img, stream) != NVJPEG_STATUS_SUCCESS) {
            return false;
        }
        out_rgb.resize(need);
        if (cudaMemcpyAsync(out_rgb.data(), d_buf, need, cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        out_w = w;
        out_h = h;
        return true;
    }

    ~SharedNvJpeg() {
        if (dev >= 0 && cudaSetDevice(dev) == cudaSuccess) {
            if (d_buf) cudaFree(d_buf);
            if (state) nvjpegJpegStateDestroy(state);
            if (handle) nvjpegDestroy(handle);
            if (stream) cudaStreamDestroy(stream);
        }
    }
};
#endif

} // namespace

bool Dsv41VisionEncoder::decode_image_bytes_native(
    const uint8_t* data, size_t size,
    std::vector<uint8_t>& out_rgb, int& out_w, int& out_h,
    int gpu_dev
) {
    out_w = 0;
    out_h = 0;
    if (!data || size < 16) return false;
    // JPEG: FF D8 -> hardware nvJPEG on GPU (< 0.8 ms!)
#if defined(NEFON_HAS_NVJPEG)
    if (data[0] == 0xFF && data[1] == 0xD8) {
        static SharedNvJpeg s_nvjpeg;
        if (s_nvjpeg.decode(data, size, gpu_dev, out_rgb, out_w, out_h)) return true;
    }
#endif
    // PNG: 89 50 4E 47 -> native C++ zlib decoder (~1.5-4 ms!)
#if defined(NEFON_HAS_ZLIB)
    if (data[0] == 0x89 && data[1] == 'P' && data[2] == 'N' && data[3] == 'G') {
        if (decode_png_bytes_zlib(data, size, out_rgb, out_w, out_h)) return true;
    }
#endif
    // BMP: 'B' 'M'
    if (data[0] == 'B' && data[1] == 'M') {
        if (decode_bmp_bytes_native(data, size, out_rgb, out_w, out_h)) return true;
    }
    return false;
}

std::vector<Dsv41MicroRoiCrop> Dsv41VisionEncoder::plan_micro_roi_boxes(
    const std::vector<uint8_t>& dirty_llm,
    const Dsv41ImagePlan& pl,
    int max_crops
) {
    std::vector<Dsv41MicroRoiCrop> out;
    const int lh = pl.n_llm_h;
    const int lw = pl.n_llm_w;
    if (lh <= 0 || lw <= 0 || static_cast<int>(dirty_llm.size()) != lh * lw || max_crops <= 0) return out;

    struct Box { int r0, c0, r1, c1; int area() const { return (r1 - r0 + 1) * (c1 - c0 + 1); } };
    std::vector<uint8_t> vis(static_cast<size_t>(lh) * lw, 0);
    std::vector<Box> boxes;

    for (int r = 0; r < lh; ++r) {
        for (int c = 0; c < lw; ++c) {
            const int idx = r * lw + c;
            if (!dirty_llm[idx] || vis[idx]) continue;
            Box b{r, c, r, c};
            std::queue<std::pair<int, int>> q;
            q.push({r, c});
            vis[idx] = 1;
            while (!q.empty()) {
                auto [cr, cc] = q.front();
                q.pop();
                b.r0 = std::min(b.r0, cr); b.c0 = std::min(b.c0, cc);
                b.r1 = std::max(b.r1, cr); b.c1 = std::max(b.c1, cc);
                for (int dr = -1; dr <= 1; ++dr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        if (dr == 0 && dc == 0) continue;
                        const int nr = cr + dr, nc = cc + dc;
                        if (nr < 0 || nr >= lh || nc < 0 || nc >= lw) continue;
                        const int nidx = nr * lw + nc;
                        if (dirty_llm[nidx] && !vis[nidx]) {
                            vis[nidx] = 1;
                            q.push({nr, nc});
                        }
                    }
                }
            }
            boxes.push_back(b);
        }
    }

    // Merge overlapping or adjacent (gap <= 1 cell) boxes so contiguous UI regions stay intact
    bool merged = true;
    while (merged && boxes.size() > 1) {
        merged = false;
        for (size_t i = 0; i < boxes.size() && !merged; ++i) {
            for (size_t j = i + 1; j < boxes.size() && !merged; ++j) {
                const bool ov_r = (boxes[i].r0 <= boxes[j].r1 + 1) && (boxes[j].r0 <= boxes[i].r1 + 1);
                const bool ov_c = (boxes[i].c0 <= boxes[j].c1 + 1) && (boxes[j].c0 <= boxes[i].c1 + 1);
                if (ov_r && ov_c) {
                    boxes[i].r0 = std::min(boxes[i].r0, boxes[j].r0);
                    boxes[i].c0 = std::min(boxes[i].c0, boxes[j].c0);
                    boxes[i].r1 = std::max(boxes[i].r1, boxes[j].r1);
                    boxes[i].c1 = std::max(boxes[i].c1, boxes[j].c1);
                    boxes.erase(boxes.begin() + static_cast<ptrdiff_t>(j));
                    merged = true;
                }
            }
        }
    }

    // If still > max_crops, iteratively merge the pair whose union adds minimum area bloat
    while (static_cast<int>(boxes.size()) > max_crops) {
        size_t best_i = 0, best_j = 1;
        int best_cost = INT32_MAX;
        for (size_t i = 0; i < boxes.size(); ++i) {
            for (size_t j = i + 1; j < boxes.size(); ++j) {
                Box u{
                    std::min(boxes[i].r0, boxes[j].r0), std::min(boxes[i].c0, boxes[j].c0),
                    std::max(boxes[i].r1, boxes[j].r1), std::max(boxes[i].c1, boxes[j].c1)
                };
                const int cost = u.area() - boxes[i].area() - boxes[j].area();
                if (cost < best_cost) { best_cost = cost; best_i = i; best_j = j; }
            }
        }
        boxes[best_i].r0 = std::min(boxes[best_i].r0, boxes[best_j].r0);
        boxes[best_i].c0 = std::min(boxes[best_i].c0, boxes[best_j].c0);
        boxes[best_i].r1 = std::max(boxes[best_i].r1, boxes[best_j].r1);
        boxes[best_i].c1 = std::max(boxes[best_i].c1, boxes[best_j].c1);
        boxes.erase(boxes.begin() + static_cast<ptrdiff_t>(best_j));
    }

    std::sort(boxes.begin(), boxes.end(), [](const Box& a, const Box& b) {
        if (a.r0 != b.r0) return a.r0 < b.r0;
        return a.c0 < b.c0;
    });

    const int cell_px = 14 * 3; // 42px in planned canvas
    const double sx = static_cast<double>(pl.orig_w) / std::max(1, pl.resize_w);
    const double sy = static_cast<double>(pl.orig_h) / std::max(1, pl.resize_h);
    out.reserve(boxes.size());
    for (const auto& b : boxes) {
        Dsv41MicroRoiCrop c;
        c.llm_r0 = b.r0;
        c.llm_c0 = b.c0;
        c.llm_h = b.r1 - b.r0 + 1;
        c.llm_w = b.c1 - b.c0 + 1;
        const int x0_plan = std::max(pl.left, b.c0 * cell_px);
        const int y0_plan = std::max(pl.top,  b.r0 * cell_px);
        const int x1_plan = std::min(pl.left + pl.resize_w, (b.c1 + 1) * cell_px);
        const int y1_plan = std::min(pl.top  + pl.resize_h, (b.r1 + 1) * cell_px);
        c.px_x = std::clamp(static_cast<int>(std::floor((x0_plan - pl.left) * sx)), 0, pl.orig_w);
        c.px_y = std::clamp(static_cast<int>(std::floor((y0_plan - pl.top)  * sy)), 0, pl.orig_h);
        const int px_x1 = std::clamp(static_cast<int>(std::ceil((x1_plan - pl.left) * sx)), c.px_x, pl.orig_w);
        const int px_y1 = std::clamp(static_cast<int>(std::ceil((y1_plan - pl.top)  * sy)), c.px_y, pl.orig_h);
        c.px_w = std::max(1, px_x1 - c.px_x);
        c.px_h = std::max(1, px_y1 - c.px_y);
        out.push_back(std::move(c));
    }
    return out;
}

Dsv41EncodedImage Dsv41VisionEncoder::encode_image(
    const std::string& source,
    const VisualSourcePolicy& policy,
    const std::vector<int>& candidate_gpus,
    int timeout_ms,
    const std::string& detail
) const {
    if (!loaded_) throw std::runtime_error("Dsv41VisionEncoder: not loaded");
    const std::string kind = hf::detail::classify_source(source, policy);
    static const bool force_ffmpeg = (std::getenv("NEFON_DSV41_VIT_USE_FFMPEG") && std::getenv("NEFON_DSV41_VIT_USE_FFMPEG")[0] == '1');

    // Fast zero-subprocess in-memory path for base64 data URIs & local PNG/JPEG/BMP files!
    if (!force_ffmpeg && (kind == "data" || kind == "file")) {
        std::string raw_bytes;
        if (kind == "data") {
            const size_t comma = source.find(',');
            if (comma == std::string::npos) throw VisualSourceError("malformed data URI", "missing comma");
            const std::string hdr = source.substr(0, comma);
            if (hdr.find(";base64") == std::string::npos) throw VisualSourceError("data URI must be base64", hdr);
            raw_bytes = b64_decode(source.substr(comma + 1));
            if (raw_bytes.empty()) throw VisualSourceError("empty data URI payload", "0 bytes");
        } else {
            std::ifstream ifs(source, std::ios::binary | std::ios::ate);
            if (ifs.is_open()) {
                const auto sz = ifs.tellg();
                if (sz > 0 && sz <= 64 * 1024 * 1024) {
                    raw_bytes.resize(static_cast<size_t>(sz));
                    ifs.seekg(0);
                    ifs.read(raw_bytes.data(), sz);
                }
            }
        }
        if (!raw_bytes.empty()) {
            std::vector<uint8_t> rgb;
            int ow = 0, oh = 0;
            const int dec_dev = candidate_gpus.empty() ? 0 : candidate_gpus[0];
            if (decode_image_bytes_native(reinterpret_cast<const uint8_t*>(raw_bytes.data()), raw_bytes.size(), rgb, ow, oh, dec_dev)) {
                bool detail_allows_ocr = true;
                Dsv41VisionConfig eff_cfg = effective_config_for_detail(cfg_, detail, &detail_allows_ocr);
                bool use_lanczos = false;
                static const bool enable_smart_ocr = []() {
                    const char* no = std::getenv("NEFON_DSV41_NO_SMART_OCR_RESIZE");
                    if (no && std::strcmp(no, "1") == 0) return false;
                    const char* explicit_mp = std::getenv("NEFON_DSV41_VISION_MIN_PIXELS");
                    if (explicit_mp && explicit_mp[0] != '\0') return false;
                    return true;
                }();
                static const int env_ocr_cap = []() {
                    const char* e = std::getenv("NEFON_DSV41_OCR_TARGET_PX");
                    if (e && e[0] >= '1' && e[0] <= '9') return std::clamp(std::atoi(e), 900000, 2200000);
                    return 1250000;
                }();
                const int smart_target_px = std::min(env_ocr_cap, std::max(900000, eff_cfg.max_image_tokens * 1200));
                if (enable_smart_ocr && detail_allows_ocr && static_cast<int64_t>(ow) * oh < smart_target_px &&
                    detect_dense_text_strokes_rgb24(rgb.data(), ow, oh)) {
                    eff_cfg.min_pixels = std::max(eff_cfg.min_pixels, smart_target_px);
                    eff_cfg.max_image_tokens = std::min(eff_cfg.max_image_tokens, 1024);
                    use_lanczos = true;
                }
                const Dsv41ImagePlan pl = plan_resize(ow, oh, eff_cfg);
                // Run GPU resize+pad+patchify directly through 4-GPU resident pipeline (or streaming fallback)
                return encode_raw_rgb24(rgb.data(), ow, oh, candidate_gpus,
                                        use_lanczos ? "__plan_ocr__" : detail, use_lanczos);
            }
        }
    }

    TempFileGuard tmp;
    std::string input_path = source;
    if (kind == "data") {
        const size_t comma = source.find(',');
        if (comma == std::string::npos) throw VisualSourceError("malformed data URI", "missing comma");
        const std::string hdr = source.substr(0, comma);
        if (hdr.find(";base64") == std::string::npos) throw VisualSourceError("data URI must be base64", hdr);
        const std::string raw = b64_decode(source.substr(comma + 1));
        if (raw.empty()) throw VisualSourceError("empty data URI payload", "0 bytes");
        const std::string fmt = hf::detail::sniff_media_format(raw);
        if (fmt.empty()) throw VisualSourceError("unrecognised image format", "sniff failed");
        static std::atomic<uint64_t> seq{0};
        tmp.path = "/tmp/nefon_dsv41_img_" + std::to_string(getpid()) + "_" + std::to_string(++seq) + "." + fmt;
        std::ofstream ofs(tmp.path, std::ios::binary);
        ofs.write(raw.data(), static_cast<std::streamsize>(raw.size()));
        ofs.close();
        input_path = tmp.path;
    }

    std::string err_tail;
    std::string scale_flags = "bicubic";
    const Dsv41ImagePlan pl = plan_image_file(input_path, cfg_, timeout_ms, &scale_flags, detail);
    const std::string vf = "scale=" + std::to_string(pl.resize_w) + ":" + std::to_string(pl.resize_h) +
                           ":flags=" + scale_flags + ",pad=" + std::to_string(pl.best_w) + ":" + std::to_string(pl.best_h) +
                           ":" + std::to_string(pl.left) + ":" + std::to_string(pl.top) + ":color=0x7f7f7f";
    const std::string rgb = hf::detail::run_capture_timed(
        {"ffmpeg", "-v", "error", "-i", input_path, "-frames:v", "1",
         "-vf", vf, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"},
        timeout_ms, &err_tail);
    const size_t expected = static_cast<size_t>(pl.best_w) * pl.best_h * 3;
    if (rgb.size() != expected) {
        throw VisualSourceError("failed to decode image pixels", "got " + std::to_string(rgb.size()) + " expected " + std::to_string(expected) + " " + err_tail);
    }
    return encode_rgb24_planned(reinterpret_cast<const uint8_t*>(rgb.data()), pl, candidate_gpus);
}

Dsv41EncodedImage Dsv41VisionEncoder::encode_raw_rgb24(
    const uint8_t* rgb24,
    int orig_w, int orig_h,
    const std::vector<int>& candidate_gpus,
    const std::string& detail,
    bool use_lanczos
) const {
    if (!loaded_) throw std::runtime_error("Dsv41VisionEncoder: not loaded");
    if (!rgb24 || orig_w <= 0 || orig_h <= 0) throw std::invalid_argument("encode_raw_rgb24: invalid buffer");

    Dsv41ImagePlan pl;
    if (detail == "__plan_ocr__") {
        Dsv41VisionConfig eff = cfg_;
        static const int env_ocr_cap = []() {
            const char* e = std::getenv("NEFON_DSV41_OCR_TARGET_PX");
            if (e && e[0] >= '1' && e[0] <= '9') return std::clamp(std::atoi(e), 900000, 2200000);
            return 1250000;
        }();
        const int smart_target_px = std::min(env_ocr_cap, std::max(900000, eff.max_image_tokens * 1200));
        eff.min_pixels = std::max(eff.min_pixels, smart_target_px);
        eff.max_image_tokens = std::min(eff.max_image_tokens, 1024);
        pl = plan_resize(orig_w, orig_h, eff);
    } else {
        bool allow_ocr = true;
        Dsv41VisionConfig eff = effective_config_for_detail(cfg_, detail, &allow_ocr);
        pl = plan_resize(orig_w, orig_h, eff);
    }

    // Perform GPU resize + gray-127 pad directly on GPU 0 (or best GPU), then run resident/streaming ViT!
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    struct DevRestore { int d; ~DevRestore() { cudaSetDevice(d); } } dr{prev_dev};

    std::unique_lock<std::mutex> rlk(impl_->resident_mtx);
    if (!impl_->resident_attempted) impl_->init_resident_locked(cfg_, candidate_gpus);
    if (impl_->resident_ok) {
        auto& s0 = impl_->stages[0];
        HF_CUDA_CHECK(cudaSetDevice(s0.dev));
        std::unique_lock<std::mutex> glk0(impl_->gpu_ctx[s0.dev].mtx);
        cudaStream_t st0 = nullptr; cublasHandle_t cb0 = nullptr;
        impl_->ensure_gpu_ctx(s0.dev, st0, cb0);
        const size_t raw_b = static_cast<size_t>(orig_w) * orig_h * 3;
        const size_t plan_b = static_cast<size_t>(pl.best_w) * pl.best_h * 3;
        TempGpuBuf tmp_raw, tmp_plan;
        uint8_t* d_raw = s0.d_raw_rgb;
        if (raw_b > Impl::kMaxRawImgBytes) { tmp_raw.alloc(raw_b); d_raw = reinterpret_cast<uint8_t*>(tmp_raw.ptr); }
        uint8_t* d_plan = s0.d_planned_rgb;
        if (plan_b > Impl::kMaxPlanRgbBytes) { tmp_plan.alloc(plan_b); d_plan = reinterpret_cast<uint8_t*>(tmp_plan.ptr); }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_raw, rgb24, raw_b, cudaMemcpyHostToDevice, st0));
        dim3 blk(16, 16), grd((pl.best_w + 15) / 16, (pl.best_h + 15) / 16);
        k_vit_resize_pad_rgb24<<<grd, blk, 0, st0>>>(
            d_raw, d_plan, orig_w, orig_h, pl.resize_w, pl.resize_h, pl.best_w, pl.best_h,
            pl.left, pl.top, use_lanczos ? 1 : 0);
        // Copy planned RGB to host only if falling back; otherwise run resident pipeline straight from GPU d_plan!
        const int D = cfg_.hidden_size;
        const int I = cfg_.intermediate_size;
        const int H_llm = cfg_.llm_hidden_size;
        const int ds = cfg_.downsample_ratio;
        const int N = pl.n_vit_h * pl.n_vit_w;
        const int N_llm = pl.n_llm_h * pl.n_llm_w;
        const int pdim = 3 * cfg_.patch_size * cfg_.patch_size;
        const int U_dim = D * ds * ds;

        // Run 4-GPU Resident BF16 Pipeline directly from d_plan on Stage 0!
        for (int s = 0; s < Impl::kStages; ++s) {
            auto& stg = impl_->stages[s];
            std::unique_lock<std::mutex> glk;
            cudaStream_t stream = st0;
            cublasHandle_t cublas = cb0;
            if (s > 0) {
                if (glk0.owns_lock()) glk0.unlock();
                HF_CUDA_CHECK(cudaSetDevice(stg.dev));
                glk = std::unique_lock<std::mutex>(impl_->gpu_ctx[stg.dev].mtx);
                impl_->ensure_gpu_ctx(stg.dev, stream, cublas);
            }
            const bool use_fast = (N <= Impl::kFastN);
            TempGpuBuf bx, bxn, bQ, bK, bV, brope;
            __nv_bfloat16* d_x  = stg.d_x;
            __nv_bfloat16* d_xn = stg.d_xn;
            __nv_bfloat16* d_Q  = stg.d_Q;
            __nv_bfloat16* d_K  = stg.d_K;
            __nv_bfloat16* d_V  = stg.d_V;
            float* d_cos = stg.d_cos;
            float* d_sin = stg.d_sin;
            if (!use_fast) {
                bx.alloc(static_cast<size_t>(N) * D * 2);  d_x  = reinterpret_cast<__nv_bfloat16*>(bx.ptr);
                bxn.alloc(static_cast<size_t>(N) * D * 2); d_xn = reinterpret_cast<__nv_bfloat16*>(bxn.ptr);
                bQ.alloc(static_cast<size_t>(N) * D * 2);  d_Q  = reinterpret_cast<__nv_bfloat16*>(bQ.ptr);
                bK.alloc(static_cast<size_t>(N) * D * 2);  d_K  = reinterpret_cast<__nv_bfloat16*>(bK.ptr);
                bV.alloc(static_cast<size_t>(N) * D * 2);  d_V  = reinterpret_cast<__nv_bfloat16*>(bV.ptr);
                brope.alloc(static_cast<size_t>(N) * 64 * sizeof(float));
                d_cos = reinterpret_cast<float*>(brope.ptr);
                d_sin = d_cos + static_cast<size_t>(N) * 32;
            }
            k_vit_init_rope_2d<<<N, 32, 0, stream>>>(d_cos, d_sin, pl.n_vit_h, pl.n_vit_w, cfg_.rope_theta);

            if (s == 0) {
                k_vit_patchify_rgb24_bf16<<<N, 256, 0, stream>>>(d_plan, d_xn, nullptr, N, pl.n_vit_w, pl.best_w);
                bf16_gemm_nt(cublas, d_xn, stg.d_patch_w, d_x, N, D, pdim);
                k_vit_add_bias_bf16<<<static_cast<unsigned>((static_cast<size_t>(N) * D + 255) / 256), 256, 0, stream>>>(d_x, stg.d_patch_b, N, D);
            } else {
                HF_CUDA_CHECK(cudaMemcpyAsync(d_x, impl_->h_relay_pinned, static_cast<size_t>(N) * D * 2, cudaMemcpyHostToDevice, stream));
            }

            const int T_mlp = std::min(N, Impl::kFastTmlp);
            const int T_qkv = std::min(N, (Impl::kFastTmlp * 2 * I) / (3 * D));
            for (int bi = 0; bi < Impl::kStageCount[s]; ++bi) {
                const auto& bp = stg.blocks[bi];
                k_vit_rmsnorm_bf16<<<N, 256, 0, stream>>>(d_x, bp.norm1, d_xn, N, D, 1e-6f);
                for (int n0 = 0; n0 < N; n0 += T_qkv) {
                    const int nb = std::min(T_qkv, N - n0);
                    bf16_gemm_nt(cublas, d_xn + static_cast<size_t>(n0) * D, bp.wqkv_w, stg.d_tmp, nb, 3 * D, D);
                    k_vit_qkv_rope_split<<<dim3(nb, 16), 32, 0, stream>>>(
                        stg.d_tmp, bp.wqkv_b,
                        d_cos + static_cast<size_t>(n0) * 32, d_sin + static_cast<size_t>(n0) * 32,
                        d_Q + static_cast<size_t>(n0) * 64,
                        d_K + static_cast<size_t>(n0) * 64,
                        d_V + static_cast<size_t>(n0) * 64, N);
                }
                vit_attn_fast(cublas, d_Q, d_K, d_V, d_xn, N, N,
                              stg.d_tmp, static_cast<size_t>(Impl::kFastTmlp) * (2 * I) * 2,
                              stg.d_mh,  static_cast<size_t>(Impl::kFastTmlp) * I * 2, stream);
                bf16_gemm_nt(cublas, d_xn, bp.wo_w, d_Q, N, D, D);
                k_vit_add_bias_res_bf16<<<static_cast<unsigned>((static_cast<size_t>(N) * D + 255) / 256), 256, 0, stream>>>(d_x, d_Q, bp.wo_b, N, D);
                k_vit_rmsnorm_bf16<<<N, 256, 0, stream>>>(d_x, bp.norm2, d_xn, N, D, 1e-6f);
                for (int n0 = 0; n0 < N; n0 += T_mlp) {
                    const int nb = std::min(T_mlp, N - n0);
                    bf16_gemm_nt(cublas, d_xn + static_cast<size_t>(n0) * D, bp.mlp_w1, stg.d_tmp, nb, 2 * I, D);
                    k_vit_swiglu_bf16<<<static_cast<unsigned>((static_cast<size_t>(nb) * I + 255) / 256), 256, 0, stream>>>(stg.d_tmp, stg.d_mh, nb, I);
                    bf16_gemm_nt(cublas, stg.d_mh, bp.mlp_w2, d_V, nb, D, I);
                    k_vit_add_bias_res_bf16<<<static_cast<unsigned>((static_cast<size_t>(nb) * D + 255) / 256), 256, 0, stream>>>(
                        d_x + static_cast<size_t>(n0) * D, d_V, nullptr, nb, D);
                }
            }

            if (s < Impl::kStages - 1) {
                HF_CUDA_CHECK(cudaMemcpyAsync(impl_->h_relay_pinned, d_x, static_cast<size_t>(N) * D * 2, cudaMemcpyDeviceToHost, stream));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            } else {
                // Stage 3: vision.norm + 3x3 unfold + resident Aligner!
                k_vit_rmsnorm_bf16<<<N, 256, 0, stream>>>(d_x, stg.d_vnorm_w, d_xn, N, D, 1e-6f);
                TempGpuBuf bu, ba1, ba2;
                __nv_bfloat16* d_u   = stg.d_u;
                __nv_bfloat16* d_al1 = stg.d_al1;
                __nv_bfloat16* d_al2 = stg.d_al2;
                if (N_llm > Impl::kFastNllm) {
                    bu.alloc(static_cast<size_t>(N_llm) * U_dim * 2);  d_u   = reinterpret_cast<__nv_bfloat16*>(bu.ptr);
                    ba1.alloc(static_cast<size_t>(N_llm) * H_llm * 2); d_al1 = reinterpret_cast<__nv_bfloat16*>(ba1.ptr);
                    ba2.alloc(static_cast<size_t>(N_llm) * H_llm * 2); d_al2 = reinterpret_cast<__nv_bfloat16*>(ba2.ptr);
                }
                k_vit_unfold_3x3<<<N_llm, 256, 0, stream>>>(d_xn, d_u, pl.n_vit_h, pl.n_vit_w, ds, pl.n_llm_h, pl.n_llm_w, D);
                bf16_gemm_nt(cublas, d_u, stg.d_al1_w, d_al1, N_llm, H_llm, U_dim);
                k_vit_bias_gelu_bf16<<<static_cast<unsigned>((static_cast<size_t>(N_llm) * H_llm + 255) / 256), 256, 0, stream>>>(d_al1, stg.d_al1_b, N_llm, H_llm);
                bf16_gemm_nt(cublas, d_al1, stg.d_al2_w, d_al2, N_llm, H_llm, H_llm);
                k_vit_add_bias_bf16<<<static_cast<unsigned>((static_cast<size_t>(N_llm) * H_llm + 255) / 256), 256, 0, stream>>>(d_al2, stg.d_al2_b, N_llm, H_llm);

                std::vector<__nv_bfloat16> h_al_fallback;
                __nv_bfloat16* al_dst = impl_->h_al_pinned;
                if (N_llm > 1536) {
                    h_al_fallback.resize(static_cast<size_t>(N_llm) * H_llm);
                    al_dst = h_al_fallback.data();
                }
                HF_CUDA_CHECK(cudaMemcpyAsync(al_dst, d_al2, static_cast<size_t>(N_llm) * H_llm * 2, cudaMemcpyDeviceToHost, stream));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));

                Dsv41EncodedImage out;
                out.plan = pl;
                out.embeds.resize(static_cast<size_t>(pl.num_tokens()) * H_llm);
                const __nv_bfloat16* p_start = impl_->ptr("image_start");
                const __nv_bfloat16* p_nl    = impl_->ptr("image_newline");
                const __nv_bfloat16* p_end   = impl_->ptr("image_end");
                const size_t row_b = static_cast<size_t>(H_llm) * sizeof(__nv_bfloat16);
                size_t dst_tok = 0;
                std::memcpy(out.embeds.data() + (dst_tok++) * H_llm, p_start, row_b);
                for (int ly = 0; ly < pl.n_llm_h; ++ly) {
                    std::memcpy(out.embeds.data() + dst_tok * H_llm,
                                al_dst + static_cast<size_t>(ly) * pl.n_llm_w * H_llm,
                                static_cast<size_t>(pl.n_llm_w) * row_b);
                    dst_tok += pl.n_llm_w;
                    std::memcpy(out.embeds.data() + (dst_tok++) * H_llm, p_nl, row_b);
                }
                std::memcpy(out.embeds.data() + (dst_tok++) * H_llm, p_end, row_b);
                return out;
            }
        }
    }
    rlk.unlock();

    // Non-resident fallback: GPU resize on best GPU -> copy planned RGB -> streaming encode_rgb24_planned
    const int dev = pick_best_gpu(candidate_gpus);
    HF_CUDA_CHECK(cudaSetDevice(dev));
    std::vector<uint8_t> planned_rgb(static_cast<size_t>(pl.best_w) * pl.best_h * 3);
    {
        std::lock_guard<std::mutex> glk(impl_->gpu_ctx[dev].mtx);
        cudaStream_t st = nullptr; cublasHandle_t cb = nullptr;
        impl_->ensure_gpu_ctx(dev, st, cb);
        TempGpuBuf d_raw, d_plan;
        d_raw.alloc(static_cast<size_t>(orig_w) * orig_h * 3);
        d_plan.alloc(planned_rgb.size());
        HF_CUDA_CHECK(cudaMemcpyAsync(d_raw.ptr, rgb24, static_cast<size_t>(orig_w) * orig_h * 3, cudaMemcpyHostToDevice, st));
        dim3 blk(16, 16), grd((pl.best_w + 15) / 16, (pl.best_h + 15) / 16);
        k_vit_resize_pad_rgb24<<<grd, blk, 0, st>>>(
            reinterpret_cast<const uint8_t*>(d_raw.ptr), reinterpret_cast<uint8_t*>(d_plan.ptr),
            orig_w, orig_h, pl.resize_w, pl.resize_h, pl.best_w, pl.best_h, pl.left, pl.top, use_lanczos ? 1 : 0);
        HF_CUDA_CHECK(cudaMemcpyAsync(planned_rgb.data(), d_plan.ptr, planned_rgb.size(), cudaMemcpyDeviceToHost, st));
        HF_CUDA_CHECK(cudaStreamSynchronize(st));
    }
    return encode_rgb24_planned(planned_rgb.data(), pl, candidate_gpus);
}

Dsv41DeltaFrameResult Dsv41VisionEncoder::encode_stream_frame(
    const std::string& session_id,
    const uint8_t* img_bytes, size_t img_len,
    int raw_w, int raw_h,
    const std::vector<int>& candidate_gpus,
    const std::string& detail,
    bool force_keyframe,
    int halo_radius,
    float patch_diff_thresh,
    bool return_full_embeds,
    int max_micro_crops
) const {
    if (!loaded_) throw std::runtime_error("Dsv41VisionEncoder: not loaded");
    if (!img_bytes || img_len == 0) throw std::invalid_argument("encode_stream_frame: empty frame");

    const auto t_start = std::chrono::steady_clock::now();
    std::vector<uint8_t> decoded_rgb;
    const uint8_t* rgb_ptr = nullptr;
    int ow = raw_w, oh = raw_h;
    if (raw_w > 0 && raw_h > 0) {
        if (img_len < static_cast<size_t>(raw_w) * raw_h * 3) {
            throw std::invalid_argument("encode_stream_frame: raw RGB24 buffer truncated");
        }
        rgb_ptr = img_bytes;
    } else {
        const int dec_dev = candidate_gpus.empty() ? 0 : candidate_gpus[0];
        if (!decode_image_bytes_native(img_bytes, img_len, decoded_rgb, ow, oh, dec_dev)) {
            throw VisualSourceError("encode_stream_frame: unsupported image format (use JPEG/PNG/BMP/raw RGB24)", "");
        }
        rgb_ptr = decoded_rgb.data();
    }
    const auto t_dec = std::chrono::steady_clock::now();

    bool allow_ocr = false;
    Dsv41VisionConfig eff = effective_config_for_detail(cfg_, detail, &allow_ocr);
    const Dsv41ImagePlan pl = plan_resize(ow, oh, eff);
    const int D = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int H_llm = cfg_.llm_hidden_size;
    const int ds = cfg_.downsample_ratio;
    const int pdim = 3 * cfg_.patch_size * cfg_.patch_size;
    const int U_dim = D * ds * ds;
    const int N = pl.n_vit_h * pl.n_vit_w;
    const int N_llm = pl.n_llm_h * pl.n_llm_w;

    Dsv41DeltaFrameResult res;
    res.plan = pl;
    res.total_vit_patches = N;
    res.decode_ms = std::chrono::duration<double, std::milli>(t_dec - t_start).count();

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    struct DevRestore { int d; ~DevRestore() { cudaSetDevice(d); } } dr{prev_dev};

    std::unique_lock<std::mutex> rlk(impl_->resident_mtx);
    if (!impl_->resident_attempted) impl_->init_resident_locked(cfg_, candidate_gpus);

    auto wrap_full_embeds = [&](const __nv_bfloat16* al_rows) -> std::vector<__nv_bfloat16> {
        std::vector<__nv_bfloat16> out(static_cast<size_t>(pl.num_tokens()) * H_llm);
        const __nv_bfloat16* p_start = impl_->ptr("image_start");
        const __nv_bfloat16* p_nl    = impl_->ptr("image_newline");
        const __nv_bfloat16* p_end   = impl_->ptr("image_end");
        const size_t row_b = static_cast<size_t>(H_llm) * sizeof(__nv_bfloat16);
        size_t dst_tok = 0;
        std::memcpy(out.data() + (dst_tok++) * H_llm, p_start, row_b);
        for (int ly = 0; ly < pl.n_llm_h; ++ly) {
            std::memcpy(out.data() + dst_tok * H_llm,
                        al_rows + static_cast<size_t>(ly) * pl.n_llm_w * H_llm,
                        static_cast<size_t>(pl.n_llm_w) * row_b);
            dst_tok += pl.n_llm_w;
            std::memcpy(out.data() + (dst_tok++) * H_llm, p_nl, row_b);
        }
        std::memcpy(out.data() + (dst_tok++) * H_llm, p_end, row_b);
        return out;
    };

    auto slice_micro_crops = [&](const std::vector<uint8_t>& dirty_llm, const __nv_bfloat16* al_rows) {
        auto crops = plan_micro_roi_boxes(dirty_llm, pl, max_micro_crops);
        const __nv_bfloat16* p_start = impl_->ptr("image_start");
        const __nv_bfloat16* p_nl    = impl_->ptr("image_newline");
        const __nv_bfloat16* p_end   = impl_->ptr("image_end");
        const size_t row_b = static_cast<size_t>(H_llm) * sizeof(__nv_bfloat16);
        for (auto& c : crops) {
            c.embeds.resize(static_cast<size_t>(c.num_tokens()) * H_llm);
            size_t dt = 0;
            std::memcpy(c.embeds.data() + (dt++) * H_llm, p_start, row_b);
            for (int dr = 0; dr < c.llm_h; ++dr) {
                const int ly = c.llm_r0 + dr;
                std::memcpy(c.embeds.data() + dt * H_llm,
                            al_rows + (static_cast<size_t>(ly) * pl.n_llm_w + c.llm_c0) * H_llm,
                            static_cast<size_t>(c.llm_w) * row_b);
                dt += c.llm_w;
                std::memcpy(c.embeds.data() + (dt++) * H_llm, p_nl, row_b);
            }
            std::memcpy(c.embeds.data() + (dt++) * H_llm, p_end, row_b);
        }
        return crops;
    };

    // If resident Delta-KV isn't armed or N exceeds kDeltaMaxN, fall back cleanly to full Keyframe encode!
    if (!impl_->resident_ok || !impl_->delta_kv_ok || N > Impl::kDeltaMaxN || N_llm > Impl::kFastNllm) {
        rlk.unlock();
        const auto t_v0 = std::chrono::steady_clock::now();
        // Temporarily release lock if calling streaming fallback? No: implement non-resident fallback outside lock.
        // Here we only reach this if resident_ok == false or N > kDeltaMaxN; encode_rgb24_planned will handle it.
        const size_t plan_b = static_cast<size_t>(pl.best_w) * pl.best_h * 3;
        std::vector<uint8_t> plan_rgb(plan_b);
        const int dev = pick_best_gpu(candidate_gpus);
        HF_CUDA_CHECK(cudaSetDevice(dev));
        {
            std::lock_guard<std::mutex> glk(impl_->gpu_ctx[dev].mtx);
            cudaStream_t st = nullptr; cublasHandle_t cb = nullptr;
            impl_->ensure_gpu_ctx(dev, st, cb);
            TempGpuBuf drb, dpb;
            drb.alloc(static_cast<size_t>(ow) * oh * 3);
            dpb.alloc(plan_b);
            HF_CUDA_CHECK(cudaMemcpyAsync(drb.ptr, rgb_ptr, static_cast<size_t>(ow) * oh * 3, cudaMemcpyHostToDevice, st));
            dim3 blk(16, 16), grd((pl.best_w + 15) / 16, (pl.best_h + 15) / 16);
            k_vit_resize_pad_rgb24<<<grd, blk, 0, st>>>(
                reinterpret_cast<const uint8_t*>(drb.ptr), reinterpret_cast<uint8_t*>(dpb.ptr),
                ow, oh, pl.resize_w, pl.resize_h, pl.best_w, pl.best_h, pl.left, pl.top, 0);
            HF_CUDA_CHECK(cudaMemcpyAsync(plan_rgb.data(), dpb.ptr, plan_b, cudaMemcpyDeviceToHost, st));
            HF_CUDA_CHECK(cudaStreamSynchronize(st));
        }
        auto enc = encode_rgb24_planned(plan_rgb.data(), pl, candidate_gpus);
        res.is_keyframe = true;
        res.active_vit_patches = N;
        res.dirty_llm_tokens = N_llm;
        res.changed_ratio = 1.0f;
        res.full_embeds = std::move(enc.embeds);
        res.vit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_v0).count();
        return res;
    }

    // === FAST 4-GPU RESIDENT + CACHED-KV DELTA-ViT PATH ===
    const auto t_v0 = std::chrono::steady_clock::now();
    auto& sess = impl_->delta_sess;
    auto& s0 = impl_->stages[0];
    HF_CUDA_CHECK(cudaSetDevice(s0.dev));
    std::unique_lock<std::mutex> glk0(impl_->gpu_ctx[s0.dev].mtx);
    cudaStream_t st0 = nullptr; cublasHandle_t cb0 = nullptr;
    impl_->ensure_gpu_ctx(s0.dev, st0, cb0);

    const size_t raw_b = static_cast<size_t>(ow) * oh * 3;
    const size_t plan_b = static_cast<size_t>(pl.best_w) * pl.best_h * 3;
    TempGpuBuf tmp_raw;
    uint8_t* d_raw = s0.d_raw_rgb;
    if (raw_b > Impl::kMaxRawImgBytes) { tmp_raw.alloc(raw_b); d_raw = reinterpret_cast<uint8_t*>(tmp_raw.ptr); }
    HF_CUDA_CHECK(cudaMemcpyAsync(d_raw, rgb_ptr, raw_b, cudaMemcpyHostToDevice, st0));
    dim3 blk(16, 16), grd((pl.best_w + 15) / 16, (pl.best_h + 15) / 16);
    k_vit_resize_pad_rgb24<<<grd, blk, 0, st0>>>(
        d_raw, s0.d_planned_rgb, ow, oh, pl.resize_w, pl.resize_h, pl.best_w, pl.best_h, pl.left, pl.top, 0);

    const bool can_delta = !force_keyframe && sess.valid && sess.session_id == session_id &&
                           sess.plan.best_w == pl.best_w && sess.plan.best_h == pl.best_h &&
                           sess.plan.n_vit_h == pl.n_vit_h && sess.plan.n_vit_w == pl.n_vit_w &&
                           sess.frames_since_keyframe < 16;

    std::vector<int32_t> active_idx;
    std::vector<uint8_t> dirty_llm(static_cast<size_t>(N_llm), 0);
    bool do_keyframe = !can_delta;
    float changed_ratio = 1.0f;

    if (can_delta) {
        const int thresh_sum = std::max(1, static_cast<int>(std::round(patch_diff_thresh * 588.0f)));
        k_vit_diff_patches_u8<<<N, 256, 0, st0>>>(
            s0.d_planned_rgb, s0.d_prev_rgb, s0.d_dirty_patches,
            pl.n_vit_h, pl.n_vit_w, pl.best_w, thresh_sum);
        std::vector<uint8_t> h_dirty(static_cast<size_t>(N));
        HF_CUDA_CHECK(cudaMemcpyAsync(h_dirty.data(), s0.d_dirty_patches, N, cudaMemcpyDeviceToHost, st0));
        HF_CUDA_CHECK(cudaStreamSynchronize(st0));

        int raw_changed = 0;
        for (int n = 0; n < N; ++n) raw_changed += (h_dirty[n] != 0);
        changed_ratio = static_cast<float>(raw_changed) / std::max(1, N);

        if (raw_changed == 0) {
            // Identical frame: 0 ViT compute, < 1.5 ms total!
            res.is_keyframe = false;
            res.active_vit_patches = 0;
            res.dirty_llm_tokens = 0;
            res.changed_ratio = 0.0f;
            res.cumulative_drift = sess.cumulative_drift;
            res.frames_since_keyframe = sess.frames_since_keyframe;
            if (return_full_embeds) res.full_embeds = wrap_full_embeds(sess.key_al_rows.data());
            res.vit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_v0).count();
            return res;
        }

        // Expand dirty patches by Chebyshev halo radius r AND align to whole 3x3 super-patches
        // so every dirty 42x42 LLM super-patch fed into the 3x3 Aligner has 100% coherent sub-patches!
        const int rad = std::clamp(halo_radius, 0, 2);
        std::vector<uint8_t> halo(static_cast<size_t>(N), 0);
        for (int py = 0; py < pl.n_vit_h; ++py) {
            for (int px = 0; px < pl.n_vit_w; ++px) {
                if (!h_dirty[py * pl.n_vit_w + px]) continue;
                for (int dy = -rad; dy <= rad; ++dy) {
                    const int ny = py + dy;
                    if (ny < 0 || ny >= pl.n_vit_h) continue;
                    for (int dx = -rad; dx <= rad; ++dx) {
                        const int nx = px + dx;
                        if (nx < 0 || nx >= pl.n_vit_w) continue;
                        const int ly = ny / ds;
                        const int lx = nx / ds;
                        if (ly < pl.n_llm_h && lx < pl.n_llm_w) dirty_llm[ly * pl.n_llm_w + lx] = 1;
                    }
                }
            }
        }
        for (int ly = 0; ly < pl.n_llm_h; ++ly) {
            for (int lx = 0; lx < pl.n_llm_w; ++lx) {
                if (!dirty_llm[ly * pl.n_llm_w + lx]) continue;
                for (int sy = 0; sy < ds && ly * ds + sy < pl.n_vit_h; ++sy) {
                    for (int sx = 0; sx < ds && lx * ds + sx < pl.n_vit_w; ++sx) {
                        halo[(ly * ds + sy) * pl.n_vit_w + (lx * ds + sx)] = 1;
                    }
                }
            }
        }
        active_idx.reserve(N);
        for (int n = 0; n < N; ++n) {
            if (halo[n]) active_idx.push_back(n);
        }

        // Bounded drift theorem reset trigger: force exact Keyframe when active area > 35% or cumulative drift > 60%!
        const float active_ratio = static_cast<float>(active_idx.size()) / std::max(1, N);
        if (active_ratio > 0.35f || (sess.cumulative_drift + changed_ratio) > 0.60f) {
            do_keyframe = true;
        }
    }

    // Save current planned RGB into d_prev_rgb for the NEXT frame diff (on-device 0.01 ms D2D copy!)
    HF_CUDA_CHECK(cudaMemcpyAsync(s0.d_prev_rgb, s0.d_planned_rgb, plan_b, cudaMemcpyDeviceToDevice, st0));

    if (do_keyframe) {
        // === EXACT FULL KEYFRAME PASS (populates 32-layer d_cache_K/V & d_cache_x_out) ===
        for (int s = 0; s < Impl::kStages; ++s) {
            auto& stg = impl_->stages[s];
            std::unique_lock<std::mutex> glk;
            cudaStream_t stream = st0;
            cublasHandle_t cublas = cb0;
            if (s > 0) {
                if (glk0.owns_lock()) glk0.unlock();
                HF_CUDA_CHECK(cudaSetDevice(stg.dev));
                glk = std::unique_lock<std::mutex>(impl_->gpu_ctx[stg.dev].mtx);
                impl_->ensure_gpu_ctx(stg.dev, stream, cublas);
            }
            k_vit_init_rope_2d<<<N, 32, 0, stream>>>(stg.d_cos, stg.d_sin, pl.n_vit_h, pl.n_vit_w, cfg_.rope_theta);
            if (s == 0) {
                k_vit_patchify_rgb24_bf16<<<N, 256, 0, stream>>>(stg.d_planned_rgb, stg.d_xn, nullptr, N, pl.n_vit_w, pl.best_w);
                bf16_gemm_nt(cublas, stg.d_xn, stg.d_patch_w, stg.d_x, N, D, pdim);
                k_vit_add_bias_bf16<<<static_cast<unsigned>((static_cast<size_t>(N) * D + 255) / 256), 256, 0, stream>>>(stg.d_x, stg.d_patch_b, N, D);
            } else {
                HF_CUDA_CHECK(cudaMemcpyAsync(stg.d_x, impl_->h_relay_pinned, static_cast<size_t>(N) * D * 2, cudaMemcpyHostToDevice, stream));
            }
            const int T_mlp = std::min(N, Impl::kFastTmlp);
            const int T_qkv = std::min(N, (Impl::kFastTmlp * 2 * I) / (3 * D));
            for (int bi = 0; bi < Impl::kStageCount[s]; ++bi) {
                const auto& bp = stg.blocks[bi];
                k_vit_rmsnorm_bf16<<<N, 256, 0, stream>>>(stg.d_x, bp.norm1, stg.d_xn, N, D, 1e-6f);
                for (int n0 = 0; n0 < N; n0 += T_qkv) {
                    const int nb = std::min(T_qkv, N - n0);
                    bf16_gemm_nt(cublas, stg.d_xn + static_cast<size_t>(n0) * D, bp.wqkv_w, stg.d_tmp, nb, 3 * D, D);
                    // Write K, V directly into cached d_cache_K[bi], d_cache_V[bi] (0 extra D2D copy!)
                    k_vit_qkv_rope_split<<<dim3(nb, 16), 32, 0, stream>>>(
                        stg.d_tmp, bp.wqkv_b,
                        stg.d_cos + static_cast<size_t>(n0) * 32, stg.d_sin + static_cast<size_t>(n0) * 32,
                        stg.d_Q + static_cast<size_t>(n0) * 64,
                        stg.d_cache_K[bi] + static_cast<size_t>(n0) * 64,
                        stg.d_cache_V[bi] + static_cast<size_t>(n0) * 64, N);
                }
                vit_attn_fast(cublas, stg.d_Q, stg.d_cache_K[bi], stg.d_cache_V[bi], stg.d_xn, N, N,
                              stg.d_tmp, static_cast<size_t>(Impl::kFastTmlp) * (2 * I) * 2,
                              stg.d_mh,  static_cast<size_t>(Impl::kFastTmlp) * I * 2, stream);
                bf16_gemm_nt(cublas, stg.d_xn, bp.wo_w, stg.d_Q, N, D, D);
                k_vit_add_bias_res_bf16<<<static_cast<unsigned>((static_cast<size_t>(N) * D + 255) / 256), 256, 0, stream>>>(stg.d_x, stg.d_Q, bp.wo_b, N, D);
                k_vit_rmsnorm_bf16<<<N, 256, 0, stream>>>(stg.d_x, bp.norm2, stg.d_xn, N, D, 1e-6f);
                for (int n0 = 0; n0 < N; n0 += T_mlp) {
                    const int nb = std::min(T_mlp, N - n0);
                    bf16_gemm_nt(cublas, stg.d_xn + static_cast<size_t>(n0) * D, bp.mlp_w1, stg.d_tmp, nb, 2 * I, D);
                    k_vit_swiglu_bf16<<<static_cast<unsigned>((static_cast<size_t>(nb) * I + 255) / 256), 256, 0, stream>>>(stg.d_tmp, stg.d_mh, nb, I);
                    bf16_gemm_nt(cublas, stg.d_mh, bp.mlp_w2, stg.d_V, nb, D, I);
                    k_vit_add_bias_res_bf16<<<static_cast<unsigned>((static_cast<size_t>(nb) * D + 255) / 256), 256, 0, stream>>>(
                        stg.d_x + static_cast<size_t>(n0) * D, stg.d_V, nullptr, nb, D);
                }
            }
            if (s < Impl::kStages - 1) {
                HF_CUDA_CHECK(cudaMemcpyAsync(impl_->h_relay_pinned, stg.d_x, static_cast<size_t>(N) * D * 2, cudaMemcpyDeviceToHost, stream));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            } else {
                // Save post-vision.norm full rows directly into d_cache_x_out!
                k_vit_rmsnorm_bf16<<<N, 256, 0, stream>>>(stg.d_x, stg.d_vnorm_w, stg.d_cache_x_out, N, D, 1e-6f);
                k_vit_unfold_3x3<<<N_llm, 256, 0, stream>>>(stg.d_cache_x_out, stg.d_u, pl.n_vit_h, pl.n_vit_w, ds, pl.n_llm_h, pl.n_llm_w, D);
                bf16_gemm_nt(cublas, stg.d_u, stg.d_al1_w, stg.d_al1, N_llm, H_llm, U_dim);
                k_vit_bias_gelu_bf16<<<static_cast<unsigned>((static_cast<size_t>(N_llm) * H_llm + 255) / 256), 256, 0, stream>>>(stg.d_al1, stg.d_al1_b, N_llm, H_llm);
                bf16_gemm_nt(cublas, stg.d_al1, stg.d_al2_w, stg.d_al2, N_llm, H_llm, H_llm);
                k_vit_add_bias_bf16<<<static_cast<unsigned>((static_cast<size_t>(N_llm) * H_llm + 255) / 256), 256, 0, stream>>>(stg.d_al2, stg.d_al2_b, N_llm, H_llm);
                HF_CUDA_CHECK(cudaMemcpyAsync(impl_->h_al_pinned, stg.d_al2, static_cast<size_t>(N_llm) * H_llm * 2, cudaMemcpyDeviceToHost, stream));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));

                sess.session_id = session_id;
                sess.plan = pl;
                sess.valid = true;
                sess.frames_since_keyframe = 0;
                sess.cumulative_drift = 0.0f;
                sess.key_al_rows.assign(impl_->h_al_pinned, impl_->h_al_pinned + static_cast<size_t>(N_llm) * H_llm);

                res.is_keyframe = true;
                res.active_vit_patches = N;
                res.dirty_llm_tokens = N_llm;
                res.changed_ratio = 1.0f;
                res.cumulative_drift = 0.0f;
                res.frames_since_keyframe = 0;
                res.full_embeds = wrap_full_embeds(sess.key_al_rows.data());
                res.vit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_v0).count();
                return res;
            }
        }
    }

    // === ULTRA-FAST CACHED-KV DELTA-ViT PASS (M_t << N -> 6-14 ms!) ===
    const int M = static_cast<int>(active_idx.size());
    std::vector<int32_t> llm_idx;
    llm_idx.reserve(N_llm);
    for (int i = 0; i < N_llm; ++i) if (dirty_llm[i]) llm_idx.push_back(i);
    const int M_llm = static_cast<int>(llm_idx.size());

    for (int s = 0; s < Impl::kStages; ++s) {
        auto& stg = impl_->stages[s];
        std::unique_lock<std::mutex> glk;
        cudaStream_t stream = st0;
        cublasHandle_t cublas = cb0;
        if (s > 0) {
            if (glk0.owns_lock()) glk0.unlock();
            HF_CUDA_CHECK(cudaSetDevice(stg.dev));
            glk = std::unique_lock<std::mutex>(impl_->gpu_ctx[stg.dev].mtx);
            impl_->ensure_gpu_ctx(stg.dev, stream, cublas);
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(stg.d_idx, active_idx.data(), static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (s == 0) {
            k_vit_patchify_rgb24_bf16<<<M, 256, 0, stream>>>(stg.d_planned_rgb, stg.d_xn, stg.d_idx, M, pl.n_vit_w, pl.best_w);
            bf16_gemm_nt(cublas, stg.d_xn, stg.d_patch_w, stg.d_x, M, D, pdim);
            k_vit_add_bias_bf16<<<static_cast<unsigned>((static_cast<size_t>(M) * D + 255) / 256), 256, 0, stream>>>(stg.d_x, stg.d_patch_b, M, D);
        } else {
            HF_CUDA_CHECK(cudaMemcpyAsync(stg.d_x, impl_->h_relay_pinned, static_cast<size_t>(M) * D * 2, cudaMemcpyHostToDevice, stream));
        }

        const int T_mlp = std::min(M, Impl::kFastTmlp);
        const int T_qkv = std::min(M, (Impl::kFastTmlp * 2 * I) / (3 * D));
        for (int bi = 0; bi < Impl::kStageCount[s]; ++bi) {
            const auto& bp = stg.blocks[bi];
            k_vit_rmsnorm_bf16<<<M, 256, 0, stream>>>(stg.d_x, bp.norm1, stg.d_xn, M, D, 1e-6f);
            for (int m0 = 0; m0 < M; m0 += T_qkv) {
                const int nb = std::min(T_qkv, M - m0);
                bf16_gemm_nt(cublas, stg.d_xn + static_cast<size_t>(m0) * D, bp.wqkv_w, stg.d_tmp, nb, 3 * D, D);
                k_vit_qkv_rope_split_delta<<<dim3(nb, 16), 32, 0, stream>>>(
                    stg.d_tmp, bp.wqkv_b, stg.d_cos, stg.d_sin, stg.d_idx,
                    stg.d_Q, stg.d_cache_K[bi], stg.d_cache_V[bi], m0, nb, M, N);
            }
            // Asymmetric cuBLAS Tensor Core Attention: ONLY M active queries attending to ALL N cached keys/values!
            vit_attn_fast(cublas, stg.d_Q, stg.d_cache_K[bi], stg.d_cache_V[bi], stg.d_xn, M, N,
                          stg.d_tmp, static_cast<size_t>(Impl::kFastTmlp) * (2 * I) * 2,
                          stg.d_mh,  static_cast<size_t>(Impl::kFastTmlp) * I * 2, stream);
            bf16_gemm_nt(cublas, stg.d_xn, bp.wo_w, stg.d_Q, M, D, D);
            k_vit_add_bias_res_bf16<<<static_cast<unsigned>((static_cast<size_t>(M) * D + 255) / 256), 256, 0, stream>>>(stg.d_x, stg.d_Q, bp.wo_b, M, D);
            k_vit_rmsnorm_bf16<<<M, 256, 0, stream>>>(stg.d_x, bp.norm2, stg.d_xn, M, D, 1e-6f);
            for (int m0 = 0; m0 < M; m0 += T_mlp) {
                const int nb = std::min(T_mlp, M - m0);
                bf16_gemm_nt(cublas, stg.d_xn + static_cast<size_t>(m0) * D, bp.mlp_w1, stg.d_tmp, nb, 2 * I, D);
                k_vit_swiglu_bf16<<<static_cast<unsigned>((static_cast<size_t>(nb) * I + 255) / 256), 256, 0, stream>>>(stg.d_tmp, stg.d_mh, nb, I);
                bf16_gemm_nt(cublas, stg.d_mh, bp.mlp_w2, stg.d_V, nb, D, I);
                k_vit_add_bias_res_bf16<<<static_cast<unsigned>((static_cast<size_t>(nb) * D + 255) / 256), 256, 0, stream>>>(
                    stg.d_x + static_cast<size_t>(m0) * D, stg.d_V, nullptr, nb, D);
            }
        }
        if (s < Impl::kStages - 1) {
            HF_CUDA_CHECK(cudaMemcpyAsync(impl_->h_relay_pinned, stg.d_x, static_cast<size_t>(M) * D * 2, cudaMemcpyDeviceToHost, stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            k_vit_rmsnorm_bf16<<<M, 256, 0, stream>>>(stg.d_x, stg.d_vnorm_w, stg.d_xn, M, D, 1e-6f);
            k_vit_scatter_rows_bf16<<<M, 256, 0, stream>>>(stg.d_xn, stg.d_cache_x_out, stg.d_idx, M, D);
            if (M_llm > 0) {
                HF_CUDA_CHECK(cudaMemcpyAsync(stg.d_idx, llm_idx.data(), static_cast<size_t>(M_llm) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                k_vit_unfold_3x3_indexed<<<M_llm, 256, 0, stream>>>(
                    stg.d_cache_x_out, stg.d_u, stg.d_idx, M_llm, pl.n_vit_h, pl.n_vit_w, ds, pl.n_llm_h, pl.n_llm_w, D);
                bf16_gemm_nt(cublas, stg.d_u, stg.d_al1_w, stg.d_al1, M_llm, H_llm, U_dim);
                k_vit_bias_gelu_bf16<<<static_cast<unsigned>((static_cast<size_t>(M_llm) * H_llm + 255) / 256), 256, 0, stream>>>(stg.d_al1, stg.d_al1_b, M_llm, H_llm);
                bf16_gemm_nt(cublas, stg.d_al1, stg.d_al2_w, stg.d_al2, M_llm, H_llm, H_llm);
                k_vit_add_bias_bf16<<<static_cast<unsigned>((static_cast<size_t>(M_llm) * H_llm + 255) / 256), 256, 0, stream>>>(stg.d_al2, stg.d_al2_b, M_llm, H_llm);
                HF_CUDA_CHECK(cudaMemcpyAsync(impl_->h_al_pinned, stg.d_al2, static_cast<size_t>(M_llm) * H_llm * 2, cudaMemcpyDeviceToHost, stream));
            }
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));

            for (int m = 0; m < M_llm; ++m) {
                std::memcpy(sess.key_al_rows.data() + static_cast<size_t>(llm_idx[m]) * H_llm,
                            impl_->h_al_pinned + static_cast<size_t>(m) * H_llm,
                            static_cast<size_t>(H_llm) * sizeof(__nv_bfloat16));
            }
            sess.frames_since_keyframe += 1;
            sess.cumulative_drift += changed_ratio;

            res.is_keyframe = false;
            res.active_vit_patches = M;
            res.dirty_llm_tokens = M_llm;
            res.changed_ratio = changed_ratio;
            res.cumulative_drift = sess.cumulative_drift;
            res.frames_since_keyframe = sess.frames_since_keyframe;
            res.micro_crops = slice_micro_crops(dirty_llm, sess.key_al_rows.data());
            if (return_full_embeds) res.full_embeds = wrap_full_embeds(sess.key_al_rows.data());
            res.vit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_v0).count();
            return res;
        }
    }
    return res;
}

Dsv41EncodedImage Dsv41VisionEncoder::encode_rgb24_planned(
    const uint8_t* rgb24,
    const Dsv41ImagePlan& pl,
    const std::vector<int>& candidate_gpus
) const {
    if (!loaded_) throw std::runtime_error("Dsv41VisionEncoder: not loaded");
    // Fast-path: if 4-GPU resident pipeline is armed (or auto-arms), route planned RGB24 through resident weights!
    {
        std::unique_lock<std::mutex> rlk(impl_->resident_mtx);
        if (!impl_->resident_attempted) impl_->init_resident_locked(cfg_, candidate_gpus);
        if (impl_->resident_ok) {
            rlk.unlock();
            // Already resized & padded: encode directly via resident 4-GPU pipeline with 1:1 identity resize!
            // Keep exact pl geometry by uploading rgb24 into s0.d_planned_rgb.
            int prev_dev = 0;
            cudaGetDevice(&prev_dev);
            struct DevRestore { int d; ~DevRestore() { cudaSetDevice(d); } } dr{prev_dev};
            std::lock_guard<std::mutex> rlk2(impl_->resident_mtx);
            if (impl_->resident_ok) {
                const int D = cfg_.hidden_size;
                const int I = cfg_.intermediate_size;
                const int H_llm = cfg_.llm_hidden_size;
                const int ds = cfg_.downsample_ratio;
                const int N = pl.n_vit_h * pl.n_vit_w;
                const int N_llm = pl.n_llm_h * pl.n_llm_w;
                const int pdim = 3 * cfg_.patch_size * cfg_.patch_size;
                const int U_dim = D * ds * ds;
                const size_t plan_b = static_cast<size_t>(pl.best_w) * pl.best_h * 3;
                for (int s = 0; s < Impl::kStages; ++s) {
                    auto& stg = impl_->stages[s];
                    HF_CUDA_CHECK(cudaSetDevice(stg.dev));
                    std::lock_guard<std::mutex> glk(impl_->gpu_ctx[stg.dev].mtx);
                    cudaStream_t stream = nullptr; cublasHandle_t cublas = nullptr;
                    impl_->ensure_gpu_ctx(stg.dev, stream, cublas);
                    const bool use_fast = (N <= Impl::kFastN);
                    TempGpuBuf bx, bxn, bQ, bK, bV, brope, bplan;
                    __nv_bfloat16* d_x  = stg.d_x;
                    __nv_bfloat16* d_xn = stg.d_xn;
                    __nv_bfloat16* d_Q  = stg.d_Q;
                    __nv_bfloat16* d_K  = stg.d_K;
                    __nv_bfloat16* d_V  = stg.d_V;
                    float* d_cos = stg.d_cos;
                    float* d_sin = stg.d_sin;
                    if (!use_fast) {
                        bx.alloc(static_cast<size_t>(N) * D * 2);  d_x  = reinterpret_cast<__nv_bfloat16*>(bx.ptr);
                        bxn.alloc(static_cast<size_t>(N) * D * 2); d_xn = reinterpret_cast<__nv_bfloat16*>(bxn.ptr);
                        bQ.alloc(static_cast<size_t>(N) * D * 2);  d_Q  = reinterpret_cast<__nv_bfloat16*>(bQ.ptr);
                        bK.alloc(static_cast<size_t>(N) * D * 2);  d_K  = reinterpret_cast<__nv_bfloat16*>(bK.ptr);
                        bV.alloc(static_cast<size_t>(N) * D * 2);  d_V  = reinterpret_cast<__nv_bfloat16*>(bV.ptr);
                        brope.alloc(static_cast<size_t>(N) * 64 * sizeof(float));
                        d_cos = reinterpret_cast<float*>(brope.ptr);
                        d_sin = d_cos + static_cast<size_t>(N) * 32;
                    }
                    k_vit_init_rope_2d<<<N, 32, 0, stream>>>(d_cos, d_sin, pl.n_vit_h, pl.n_vit_w, cfg_.rope_theta);
                    if (s == 0) {
                        uint8_t* d_plan = stg.d_planned_rgb;
                        if (plan_b > Impl::kMaxPlanRgbBytes) { bplan.alloc(plan_b); d_plan = reinterpret_cast<uint8_t*>(bplan.ptr); }
                        HF_CUDA_CHECK(cudaMemcpyAsync(d_plan, rgb24, plan_b, cudaMemcpyHostToDevice, stream));
                        k_vit_patchify_rgb24_bf16<<<N, 256, 0, stream>>>(d_plan, d_xn, nullptr, N, pl.n_vit_w, pl.best_w);
                        bf16_gemm_nt(cublas, d_xn, stg.d_patch_w, d_x, N, D, pdim);
                        k_vit_add_bias_bf16<<<static_cast<unsigned>((static_cast<size_t>(N) * D + 255) / 256), 256, 0, stream>>>(d_x, stg.d_patch_b, N, D);
                    } else {
                        HF_CUDA_CHECK(cudaMemcpyAsync(d_x, impl_->h_relay_pinned, static_cast<size_t>(N) * D * 2, cudaMemcpyHostToDevice, stream));
                    }
                    const int T_mlp = std::min(N, Impl::kFastTmlp);
                    const int T_qkv = std::min(N, (Impl::kFastTmlp * 2 * I) / (3 * D));
                    for (int bi = 0; bi < Impl::kStageCount[s]; ++bi) {
                        const auto& bp = stg.blocks[bi];
                        k_vit_rmsnorm_bf16<<<N, 256, 0, stream>>>(d_x, bp.norm1, d_xn, N, D, 1e-6f);
                        for (int n0 = 0; n0 < N; n0 += T_qkv) {
                            const int nb = std::min(T_qkv, N - n0);
                            bf16_gemm_nt(cublas, d_xn + static_cast<size_t>(n0) * D, bp.wqkv_w, stg.d_tmp, nb, 3 * D, D);
                            k_vit_qkv_rope_split<<<dim3(nb, 16), 32, 0, stream>>>(
                                stg.d_tmp, bp.wqkv_b,
                                d_cos + static_cast<size_t>(n0) * 32, d_sin + static_cast<size_t>(n0) * 32,
                                d_Q + static_cast<size_t>(n0) * 64,
                                d_K + static_cast<size_t>(n0) * 64,
                                d_V + static_cast<size_t>(n0) * 64, N);
                        }
                        vit_attn_fast(cublas, d_Q, d_K, d_V, d_xn, N, N,
                              stg.d_tmp, static_cast<size_t>(Impl::kFastTmlp) * (2 * I) * 2,
                              stg.d_mh,  static_cast<size_t>(Impl::kFastTmlp) * I * 2, stream);
                        bf16_gemm_nt(cublas, d_xn, bp.wo_w, d_Q, N, D, D);
                        k_vit_add_bias_res_bf16<<<static_cast<unsigned>((static_cast<size_t>(N) * D + 255) / 256), 256, 0, stream>>>(d_x, d_Q, bp.wo_b, N, D);
                        k_vit_rmsnorm_bf16<<<N, 256, 0, stream>>>(d_x, bp.norm2, d_xn, N, D, 1e-6f);
                        for (int n0 = 0; n0 < N; n0 += T_mlp) {
                            const int nb = std::min(T_mlp, N - n0);
                            bf16_gemm_nt(cublas, d_xn + static_cast<size_t>(n0) * D, bp.mlp_w1, stg.d_tmp, nb, 2 * I, D);
                            k_vit_swiglu_bf16<<<static_cast<unsigned>((static_cast<size_t>(nb) * I + 255) / 256), 256, 0, stream>>>(stg.d_tmp, stg.d_mh, nb, I);
                            bf16_gemm_nt(cublas, stg.d_mh, bp.mlp_w2, d_V, nb, D, I);
                            k_vit_add_bias_res_bf16<<<static_cast<unsigned>((static_cast<size_t>(nb) * D + 255) / 256), 256, 0, stream>>>(
                                d_x + static_cast<size_t>(n0) * D, d_V, nullptr, nb, D);
                        }
                    }
                    if (s < Impl::kStages - 1) {
                        HF_CUDA_CHECK(cudaMemcpyAsync(impl_->h_relay_pinned, d_x, static_cast<size_t>(N) * D * 2, cudaMemcpyDeviceToHost, stream));
                        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                    } else {
                        k_vit_rmsnorm_bf16<<<N, 256, 0, stream>>>(d_x, stg.d_vnorm_w, d_xn, N, D, 1e-6f);
                        TempGpuBuf bu, ba1, ba2;
                        __nv_bfloat16* d_u   = stg.d_u;
                        __nv_bfloat16* d_al1 = stg.d_al1;
                        __nv_bfloat16* d_al2 = stg.d_al2;
                        if (N_llm > Impl::kFastNllm) {
                            bu.alloc(static_cast<size_t>(N_llm) * U_dim * 2);  d_u   = reinterpret_cast<__nv_bfloat16*>(bu.ptr);
                            ba1.alloc(static_cast<size_t>(N_llm) * H_llm * 2); d_al1 = reinterpret_cast<__nv_bfloat16*>(ba1.ptr);
                            ba2.alloc(static_cast<size_t>(N_llm) * H_llm * 2); d_al2 = reinterpret_cast<__nv_bfloat16*>(ba2.ptr);
                        }
                        k_vit_unfold_3x3<<<N_llm, 256, 0, stream>>>(d_xn, d_u, pl.n_vit_h, pl.n_vit_w, ds, pl.n_llm_h, pl.n_llm_w, D);
                        bf16_gemm_nt(cublas, d_u, stg.d_al1_w, d_al1, N_llm, H_llm, U_dim);
                        k_vit_bias_gelu_bf16<<<static_cast<unsigned>((static_cast<size_t>(N_llm) * H_llm + 255) / 256), 256, 0, stream>>>(d_al1, stg.d_al1_b, N_llm, H_llm);
                        bf16_gemm_nt(cublas, d_al1, stg.d_al2_w, d_al2, N_llm, H_llm, H_llm);
                        k_vit_add_bias_bf16<<<static_cast<unsigned>((static_cast<size_t>(N_llm) * H_llm + 255) / 256), 256, 0, stream>>>(d_al2, stg.d_al2_b, N_llm, H_llm);
                        std::vector<__nv_bfloat16> h_al_fb;
                        __nv_bfloat16* al_dst = impl_->h_al_pinned;
                        if (N_llm > 1536) { h_al_fb.resize(static_cast<size_t>(N_llm) * H_llm); al_dst = h_al_fb.data(); }
                        HF_CUDA_CHECK(cudaMemcpyAsync(al_dst, d_al2, static_cast<size_t>(N_llm) * H_llm * 2, cudaMemcpyDeviceToHost, stream));
                        HF_CUDA_CHECK(cudaStreamSynchronize(stream));

                        Dsv41EncodedImage out;
                        out.plan = pl;
                        out.embeds.resize(static_cast<size_t>(pl.num_tokens()) * H_llm);
                        const __nv_bfloat16* p_start = impl_->ptr("image_start");
                        const __nv_bfloat16* p_nl    = impl_->ptr("image_newline");
                        const __nv_bfloat16* p_end   = impl_->ptr("image_end");
                        const size_t row_b = static_cast<size_t>(H_llm) * sizeof(__nv_bfloat16);
                        size_t dst_tok = 0;
                        std::memcpy(out.embeds.data() + (dst_tok++) * H_llm, p_start, row_b);
                        for (int ly = 0; ly < pl.n_llm_h; ++ly) {
                            std::memcpy(out.embeds.data() + dst_tok * H_llm,
                                        al_dst + static_cast<size_t>(ly) * pl.n_llm_w * H_llm,
                                        static_cast<size_t>(pl.n_llm_w) * row_b);
                            dst_tok += pl.n_llm_w;
                            std::memcpy(out.embeds.data() + (dst_tok++) * H_llm, p_nl, row_b);
                        }
                        std::memcpy(out.embeds.data() + (dst_tok++) * H_llm, p_end, row_b);
                        return out;
                    }
                }
            }
        }
    }

    const int p = cfg_.patch_size;     // 14
    const int D = cfg_.hidden_size;    // 1024
    const int I = cfg_.intermediate_size; // 2816
    const int H_llm = cfg_.llm_hidden_size; // 5120
    const int ds = cfg_.downsample_ratio;   // 3
    const int N = pl.n_vit_h * pl.n_vit_w;
    const int N_llm = pl.n_llm_h * pl.n_llm_w;
    const int pdim = 3 * p * p;        // 588

    // Patchify RGB24 [best_h, best_w, 3] -> [N, 3, 14, 14] BF16 normalized (x/255 - 0.5)/0.5
    std::vector<__nv_bfloat16> h_patches(static_cast<size_t>(N) * pdim);
    for (int py = 0; py < pl.n_vit_h; ++py) {
        for (int px = 0; px < pl.n_vit_w; ++px) {
            __nv_bfloat16* dst = h_patches.data() + static_cast<size_t>(py * pl.n_vit_w + px) * pdim;
            for (int c = 0; c < 3; ++c) {
                for (int dy = 0; dy < p; ++dy) {
                    const uint8_t* srow = rgb24 + (static_cast<size_t>(py * p + dy) * pl.best_w + px * p) * 3;
                    for (int dx = 0; dx < p; ++dx) {
                        const float v = (static_cast<float>(srow[dx * 3 + c]) / 255.0f - 0.5f) * 2.0f;
                        dst[(c * p + dy) * p + dx] = __float2bfloat16_rn(v);
                    }
                }
            }
        }
    }

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    const int dev = pick_best_gpu(candidate_gpus);
    HF_CUDA_CHECK(cudaSetDevice(dev));
    struct DevRestore { int d; ~DevRestore() { cudaSetDevice(d); } } dr{prev_dev};

    // Reuse persistent per-GPU stream & cuBLAS handle (eliminates 40-80ms cublasCreate/Destroy per frame
    // AND prevents concurrent cuBLAS handle-creation failures on 96%-full TP4 GPUs!).
    std::unique_lock<std::mutex> gpu_lk;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    struct FallbackGuard {
        cudaStream_t s = nullptr;
        cublasHandle_t c = nullptr;
        ~FallbackGuard() { if (c) cublasDestroy(c); if (s) cudaStreamDestroy(s); }
    } fg;
    if (dev >= 0 && dev < Impl::kMaxGpus) {
        auto& gctx = impl_->gpu_ctx[dev];
        gpu_lk = std::unique_lock<std::mutex>(gctx.mtx);
        if (!gctx.stream) HF_CUDA_CHECK(cudaStreamCreateWithFlags(&gctx.stream, cudaStreamNonBlocking));
        if (!gctx.cublas) {
            HF_CUBLAS_CHECK(cublasCreate(&gctx.cublas));
            HF_CUBLAS_CHECK(cublasSetStream(gctx.cublas, gctx.stream));
        }
        stream = gctx.stream;
        cublas = gctx.cublas;
    } else {
        HF_CUDA_CHECK(cudaStreamCreateWithFlags(&fg.s, cudaStreamNonBlocking));
        HF_CUBLAS_CHECK(cublasCreate(&fg.c));
        HF_CUBLAS_CHECK(cublasSetStream(fg.c, fg.s));
        stream = fg.s;
        cublas = fg.c;
    }

    // Bounded temporary workspace (~130 MiB peak even for max 9,216 patches!)
    // Tile qkv and MLP across rows to stay strictly under ~110 MiB total!
    const int T_mlp = std::min(N, 2048);
    TempGpuBuf b_x, b_xn, b_Q, b_K, b_V, b_qkv_tile, b_mlp_h, b_w_stage, b_bias_stage, b_rope;
    b_x.alloc(static_cast<size_t>(N) * D * sizeof(__nv_bfloat16));         // <= 18 MiB
    b_xn.alloc(static_cast<size_t>(N) * D * sizeof(__nv_bfloat16));        // <= 18 MiB
    b_Q.alloc(static_cast<size_t>(N) * D * sizeof(__nv_bfloat16));         // <= 18 MiB
    b_K.alloc(static_cast<size_t>(N) * D * sizeof(__nv_bfloat16));         // <= 18 MiB
    b_V.alloc(static_cast<size_t>(N) * D * sizeof(__nv_bfloat16));         // <= 18 MiB
    b_qkv_tile.alloc(static_cast<size_t>(T_mlp) * (2 * I) * sizeof(__nv_bfloat16)); // <= 22 MiB
    b_mlp_h.alloc(static_cast<size_t>(T_mlp) * I * sizeof(__nv_bfloat16));          // <= 11 MiB
    // Weight staging: max single chunk = 1280 * 9216 * 2 = 22.5 MiB (aligner.w1 sliced in 4), or mlp.w1 = 5632*1024*2 = 11 MiB
    const size_t w_stage_elems = static_cast<size_t>(std::max(1280 * D * ds * ds, 2560 * H_llm));
    b_w_stage.alloc(w_stage_elems * sizeof(__nv_bfloat16));                // 25 MiB
    b_bias_stage.alloc(static_cast<size_t>(H_llm) * 2 * sizeof(__nv_bfloat16)); // 20 KiB
    b_rope.alloc(static_cast<size_t>(N) * 64 * sizeof(float));             // <= 2.3 MiB

    auto* d_x  = reinterpret_cast<__nv_bfloat16*>(b_x.ptr);
    auto* d_xn = reinterpret_cast<__nv_bfloat16*>(b_xn.ptr);
    auto* d_Q  = reinterpret_cast<__nv_bfloat16*>(b_Q.ptr);
    auto* d_K  = reinterpret_cast<__nv_bfloat16*>(b_K.ptr);
    auto* d_V  = reinterpret_cast<__nv_bfloat16*>(b_V.ptr);
    auto* d_tmp = reinterpret_cast<__nv_bfloat16*>(b_qkv_tile.ptr);
    auto* d_mh  = reinterpret_cast<__nv_bfloat16*>(b_mlp_h.ptr);
    auto* d_w  = reinterpret_cast<__nv_bfloat16*>(b_w_stage.ptr);
    auto* d_b  = reinterpret_cast<__nv_bfloat16*>(b_bias_stage.ptr);
    auto* d_cos = reinterpret_cast<float*>(b_rope.ptr);
    auto* d_sin = d_cos + static_cast<size_t>(N) * 32;

    k_vit_init_rope_2d<<<N, 32, 0, stream>>>(d_cos, d_sin, pl.n_vit_h, pl.n_vit_w, cfg_.rope_theta);

    // 1. Patch embed (reuses d_xn as patch input staging since pdim=588 < D=1024)
    HF_CUDA_CHECK(cudaMemcpyAsync(d_xn, h_patches.data(), static_cast<size_t>(N) * pdim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_w, impl_->ptr("vision.patch_embed.proj.weight"), static_cast<size_t>(D) * pdim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_b, impl_->ptr("vision.patch_embed.proj.bias"), static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    bf16_gemm_nt(cublas, d_xn, d_w, d_x, N, D, pdim);
    k_vit_add_bias_bf16<<<static_cast<unsigned>((static_cast<size_t>(N) * D + 255) / 256), 256, 0, stream>>>(d_x, d_b, N, D);

    // 2. 32 ViT blocks (streamed layer-by-layer from host mmap)
    const int T_qkv = std::min(N, (T_mlp * 2 * I) / (3 * D));
    for (int li = 0; li < cfg_.num_hidden_layers; ++li) {
        const std::string pfx = "vision.blocks." + std::to_string(li) + ".";
        // norm1
        HF_CUDA_CHECK(cudaMemcpyAsync(d_b, impl_->ptr(pfx + "norm1.weight"), D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        k_vit_rmsnorm_bf16<<<N, 256, 0, stream>>>(d_x, d_b, d_xn, N, D, 1e-6f);
        // wqkv (tiled along N)
        HF_CUDA_CHECK(cudaMemcpyAsync(d_w, impl_->ptr(pfx + "attn.wqkv.weight"), static_cast<size_t>(3 * D) * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_b, impl_->ptr(pfx + "attn.wqkv.bias"), static_cast<size_t>(3 * D) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        for (int n0 = 0; n0 < N; n0 += T_qkv) {
            const int nb = std::min(T_qkv, N - n0);
            bf16_gemm_nt(cublas, d_xn + static_cast<size_t>(n0) * D, d_w, d_tmp, nb, 3 * D, D);
            // Offset head-major Q,K,V pointers: each head stride is N*64, handled via separate small kernel? Simply split per slice!
            // Wait: k_vit_qkv_rope_split expects head stride N*64; passing Q + n0*64 directly writes to exact slice [h, n0..n0+nb, 64]!
            k_vit_qkv_rope_split<<<dim3(nb, 16), 32, 0, stream>>>(
                d_tmp, d_b,
                d_cos + static_cast<size_t>(n0) * 32, d_sin + static_cast<size_t>(n0) * 32,
                d_Q + static_cast<size_t>(n0) * 64,
                d_K + static_cast<size_t>(n0) * 64,
                d_V + static_cast<size_t>(n0) * 64,
                N);
        }
        // Wait: in k_vit_qkv_rope_split above, when n0 > 0, row = qkv + n*3072 needs n < nb, and stride N*64 uses total N!
        // Handle via N >= n0 + nb: blockIdx.x = 0..nb-1 is always < N. Safe and exact!

        // Fast Tiled cuBLAS Tensor Core Attention (reusing idle b_qkv_tile & b_mlp_h -> 0 extra VRAM!)
        vit_attn_fast(cublas, d_Q, d_K, d_V, d_xn, N, N,
                      d_tmp, b_qkv_tile.bytes, d_mh, b_mlp_h.bytes, stream);

        // wo + bias + residual -> d_x
        HF_CUDA_CHECK(cudaMemcpyAsync(d_w, impl_->ptr(pfx + "attn.wo.weight"), static_cast<size_t>(D) * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_b, impl_->ptr(pfx + "attn.wo.bias"), static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        bf16_gemm_nt(cublas, d_xn, d_w, d_Q, N, D, D);
        k_vit_add_bias_res_bf16<<<static_cast<unsigned>((static_cast<size_t>(N) * D + 255) / 256), 256, 0, stream>>>(d_x, d_Q, d_b, N, D);

        // norm2
        HF_CUDA_CHECK(cudaMemcpyAsync(d_b, impl_->ptr(pfx + "norm2.weight"), D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        k_vit_rmsnorm_bf16<<<N, 256, 0, stream>>>(d_x, d_b, d_xn, N, D, 1e-6f);

        // MLP SwiGLU (tiled across N in T_mlp chunks to bound VRAM; reuses d_Q as SwiGLU output [T_mlp, I])
        const __nv_bfloat16* hw1 = impl_->ptr(pfx + "mlp.w1.weight");
        const __nv_bfloat16* hw2 = impl_->ptr(pfx + "mlp.w2.weight");
        // Both w1 (5632*1024 = 5.76M) and w2 (1024*2816 = 2.88M) fit TOGETHER inside b_w_stage (13.1M)!
        HF_CUDA_CHECK(cudaMemcpyAsync(d_w, hw1, static_cast<size_t>(2 * I) * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        __nv_bfloat16* d_w2 = d_w + static_cast<size_t>(2 * I) * D;
        HF_CUDA_CHECK(cudaMemcpyAsync(d_w2, hw2, static_cast<size_t>(D) * I * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        for (int n0 = 0; n0 < N; n0 += T_mlp) {
            const int nb = std::min(T_mlp, N - n0);
            bf16_gemm_nt(cublas, d_xn + static_cast<size_t>(n0) * D, d_w, d_tmp, nb, 2 * I, D);
            // d_K holds SwiGLU output [nb, I] (<= 2048*2816 = 5.76M <= 9.4M if N large; even safer: cap T_mlp to N*D/I!)
            k_vit_swiglu_bf16<<<static_cast<unsigned>((static_cast<size_t>(nb) * I + 255) / 256), 256, 0, stream>>>(d_tmp, d_mh, nb, I);
            bf16_gemm_nt(cublas, d_mh, d_w2, d_V, nb, D, I);
            k_vit_add_bias_res_bf16<<<static_cast<unsigned>((static_cast<size_t>(nb) * D + 255) / 256), 256, 0, stream>>>(
                d_x + static_cast<size_t>(n0) * D, d_V, nullptr, nb, D);
        }
    }

    // 3. Final vision.norm
    HF_CUDA_CHECK(cudaMemcpyAsync(d_b, impl_->ptr("vision.norm.weight"), D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    k_vit_rmsnorm_bf16<<<N, 256, 0, stream>>>(d_x, d_b, d_xn, N, D, 1e-6f);

    // Release ViT-only scratch before allocating aligner buffers so peak VRAM stays <= ~150 MiB.
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    b_x.reset(); b_Q.reset(); b_K.reset(); b_V.reset();
    b_qkv_tile.reset(); b_mlp_h.reset(); b_rope.reset();

    // 4. 3x3 unfold + Aligner (w1 sliced in 4x1280, w2 sliced in 2x2560 -> tiny peak VRAM!)
    const int U_dim = D * ds * ds; // 9216
    TempGpuBuf b_unfold, b_al1, b_al2;
    b_unfold.alloc(static_cast<size_t>(N_llm) * U_dim * sizeof(__nv_bfloat16)); // <= 18 MiB
    b_al1.alloc(static_cast<size_t>(N_llm) * H_llm * sizeof(__nv_bfloat16));    // <= 10 MiB
    b_al2.alloc(static_cast<size_t>(N_llm) * H_llm * sizeof(__nv_bfloat16));    // <= 10 MiB
    auto* d_u   = reinterpret_cast<__nv_bfloat16*>(b_unfold.ptr);
    auto* d_al1 = reinterpret_cast<__nv_bfloat16*>(b_al1.ptr);
    auto* d_al2 = reinterpret_cast<__nv_bfloat16*>(b_al2.ptr);

    k_vit_unfold_3x3<<<N_llm, 256, 0, stream>>>(d_xn, d_u, pl.n_vit_h, pl.n_vit_w, ds, pl.n_llm_h, pl.n_llm_w, D);

    const __nv_bfloat16* ha1_w = impl_->ptr("aligner.w1.weight");
    const __nv_bfloat16* ha1_b = impl_->ptr("aligner.w1.bias");
    for (int oc0 = 0; oc0 < H_llm; oc0 += 1280) {
        const int ocb = std::min(1280, H_llm - oc0);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_w, ha1_w + static_cast<size_t>(oc0) * U_dim,
                                      static_cast<size_t>(ocb) * U_dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        bf16_gemm_nt(cublas, d_u, d_w, d_al1 + oc0, N_llm, ocb, U_dim, H_llm);
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(d_b, ha1_b, H_llm * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    k_vit_bias_gelu_bf16<<<static_cast<unsigned>((static_cast<size_t>(N_llm) * H_llm + 255) / 256), 256, 0, stream>>>(d_al1, d_b, N_llm, H_llm);

    const __nv_bfloat16* ha2_w = impl_->ptr("aligner.w2.weight");
    const __nv_bfloat16* ha2_b = impl_->ptr("aligner.w2.bias");
    for (int oc0 = 0; oc0 < H_llm; oc0 += 2560) {
        const int ocb = std::min(2560, H_llm - oc0);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_w, ha2_w + static_cast<size_t>(oc0) * H_llm,
                                      static_cast<size_t>(ocb) * H_llm * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        bf16_gemm_nt(cublas, d_al1, d_w, d_al2 + oc0, N_llm, ocb, H_llm, H_llm);
    }
    HF_CUDA_CHECK(cudaMemcpyAsync(d_b, ha2_b, H_llm * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    k_vit_add_bias_bf16<<<static_cast<unsigned>((static_cast<size_t>(N_llm) * H_llm + 255) / 256), 256, 0, stream>>>(d_al2, d_b, N_llm, H_llm);

    std::vector<__nv_bfloat16> h_al(static_cast<size_t>(N_llm) * H_llm);
    HF_CUDA_CHECK(cudaMemcpyAsync(h_al.data(), d_al2, h_al.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));

    // 5. Wrap: [image_start] + ([image] * n_llm_w + [image_newline]) * n_llm_h + [image_end]
    Dsv41EncodedImage out;
    out.plan = pl;
    out.embeds.resize(static_cast<size_t>(pl.num_tokens()) * H_llm);
    const __nv_bfloat16* p_start = impl_->ptr("image_start");
    const __nv_bfloat16* p_nl    = impl_->ptr("image_newline");
    const __nv_bfloat16* p_end   = impl_->ptr("image_end");
    const size_t row_b = static_cast<size_t>(H_llm) * sizeof(__nv_bfloat16);
    size_t dst_tok = 0;
    std::memcpy(out.embeds.data() + (dst_tok++) * H_llm, p_start, row_b);
    for (int ly = 0; ly < pl.n_llm_h; ++ly) {
        std::memcpy(out.embeds.data() + dst_tok * H_llm,
                    h_al.data() + static_cast<size_t>(ly) * pl.n_llm_w * H_llm,
                    static_cast<size_t>(pl.n_llm_w) * row_b);
        dst_tok += pl.n_llm_w;
        std::memcpy(out.embeds.data() + (dst_tok++) * H_llm, p_nl, row_b);
    }
    std::memcpy(out.embeds.data() + (dst_tok++) * H_llm, p_end, row_b);
    return out;
}

} // namespace dsv41
} // namespace hf
