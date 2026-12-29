#include "nemochonk_kernels.cuh"
#include "kvarn_kv.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace hf::nemochonk {
namespace {

constexpr int kBlock = 256;
constexpr int kGroup = 128;
constexpr float kNegInf = -1.0e29f;

struct PastRef {
    const int32_t* ptr;
    int value;
};

__device__ __forceinline__ int past_value(PastRef p) {
    return p.ptr != nullptr ? *p.ptr : p.value;
}

__device__ __forceinline__ float warp_sum(float x) {
    return hf::kvarn::kv_warp_sum(x);
}

__device__ __forceinline__ uint32_t ordered_float(float x) {
    const uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// ---------------------------------------------------------------------------
// KV append: INT8 rows are [D codes][FP32 scale], padded to a 4-byte stride.
// KVarN tails use absolute tile modulo staging_tiles, so compaction can advance
// state without changing the location of an uncompacted tail.
// ---------------------------------------------------------------------------
__global__ void mqa_append_int8_kernel(
    const float* __restrict__ k, const float* __restrict__ v,
    NemoChonkKvCache cache, int M, int D, PastRef past) {
    const int m = blockIdx.x;
    const int which = blockIdx.y;
    const int pos = past_value(past) + m;
    if (pos < 0 || pos >= cache.capacity_tokens) return;
    const int tid = threadIdx.x;
    const int stride = (D + 4) & ~3;
    uint8_t* base = static_cast<uint8_t*>(which == 0 ? cache.k : cache.v);
    uint8_t* row = base + static_cast<size_t>(pos) * stride;
    const float* src = (which == 0 ? k : v) + static_cast<size_t>(m) * D;
    __shared__ float red[kBlock];
    __shared__ float scale_shared;

    float local = 0.0f;
    for (int d = tid; d < D; d += kBlock) local = fmaxf(local, fabsf(src[d]));
    red[tid] = local;
    __syncthreads();
    for (int offset = kBlock / 2; offset > 0; offset >>= 1) {
        if (tid < offset) red[tid] = fmaxf(red[tid], red[tid + offset]);
        __syncthreads();
    }
    const float amax = red[0];
    if (tid == 0) {
        const float scale = amax > 1.0e-10f ? amax / 127.0f : 1.0f;
        scale_shared = scale;
        *reinterpret_cast<float*>(row + D) = scale;
    }
    __syncthreads();
    const float scale = scale_shared;
    if (tid < D) {
        float q = rintf(src[tid] / scale);
        q = fminf(fmaxf(q, -127.0f), 127.0f);
        row[tid] = static_cast<uint8_t>(static_cast<int8_t>(q));
    }
}

__global__ void mqa_append_kvarn_kernel(
    const float* __restrict__ k, const float* __restrict__ v,
    NemoChonkKvCache cache, int M, int D, PastRef past) {
    const int m = blockIdx.x;
    const int pos = past_value(past) + m;
    if (pos < 0 || pos >= cache.capacity_tokens || cache.state == nullptr) return;
    const int tile = pos / kGroup;
    if (tile < cache.state[0]) return;
    const int slot = tile % cache.staging_tiles;
    const int offset = pos % kGroup;
    const int tid = threadIdx.x;
    const size_t base = (static_cast<size_t>(slot) * kGroup + offset) * D;
    if (tid < D) {
        cache.tail_k[base + tid] = __float2bfloat16_rn(k[static_cast<size_t>(m) * D + tid]);
        cache.tail_v[base + tid] = __float2bfloat16_rn(v[static_cast<size_t>(m) * D + tid]);
    }
}

// Adapted from the shared KVarN tile quantizer. The tile and staging slot are
// device-side values, which makes this kernel CUDA Graph replay safe.
template <int D, int V_BITS>
__global__ __launch_bounds__(256) void mqa_kvarn_quantize_kernel(
    NemoChonkKvCache cache, int M, PastRef past) {
    static_assert(D == 128 || D == 256, "KVarN supports D=128 or D=256");
    static_assert(V_BITS == 2 || V_BITS == 4, "V bits must be 2 or 4");
    constexpr int G = kGroup;
    constexpr int V = D / 32;
    constexpr hf::kvarn::KVarNTileLayout L =
        hf::kvarn::KVarNTileLayout::make(D, 4, V_BITS);
    const int base_tile = cache.state[0];
    const int full_tiles = (past_value(past) + M) / G;
    const int tile = base_tile + blockIdx.x;
    if (tile >= full_tiles) return;
    const int slot = tile % cache.staging_tiles;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* k_tile = cache.tail_k + static_cast<size_t>(slot) * G * D;
    const __nv_bfloat16* v_tile = cache.tail_v + static_cast<size_t>(slot) * G * D;
    uint8_t* tile_out = cache.packed + static_cast<size_t>(tile) * L.tile_bytes;
    float* rot = cache.rot_scratch + static_cast<size_t>(blockIdx.x) * G * D;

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

    // K: orthonormal FWHT, Sinkhorn, per-channel RTN and 4-bit packing.
    for (int r = warp; r < G; r += 8) {
        const __nv_bfloat16* row_in = k_tile + static_cast<size_t>(r) * D;
        float reg[V];
#pragma unroll
        for (int i = 0; i < V; ++i) reg[i] = __bfloat162float(row_in[lane * V + i]);
        hf::kvarn::fwht_warp<D>(reg, lane);
#pragma unroll
        for (int i = 0; i < V; ++i) rot[r * D + lane * V + i] = reg[i];
    }
    __syncthreads();
    hf::kvarn::kvarn_sinkhorn_cta<D>(rot, s_col, s_row, log_sc, log_sr,
                                     sc_best, sr_best, tmp_std, warp_red);
    constexpr float k_qmax = 15.0f;
    if (tid < D) {
        const float sc = sc_best[tid];
        const float inv_sc = 1.0f / sc;
        float lo = 1.0e30f, hi = -1.0e30f;
        for (int r = 0; r < G; ++r) {
            const float bal = rot[r * D + tid] * inv_sc / sr_best[r];
            lo = fminf(lo, bal);
            hi = fmaxf(hi, bal);
        }
        const float scale = fmaxf((hi - lo) / k_qmax, 1.0e-10f);
        rtn_scale_s[tid] = scale;
        rtn_zp_s[tid] = lo;
        reinterpret_cast<half*>(tile_out + L.k_s_col_off)[tid] = __float2half(sc * scale);
        reinterpret_cast<half*>(tile_out + L.k_zp_off)[tid] = __float2half(sc * lo);
    }
    if (tid < G) {
        reinterpret_cast<half*>(tile_out + L.k_s_row_off)[tid] = __float2half(sr_best[tid]);
    }
    __syncthreads();
    uint8_t* k_packed = tile_out + L.k_packed_off;
    const half* k_s_col_h = reinterpret_cast<const half*>(tile_out + L.k_s_col_off);
    const half* k_zp_h = reinterpret_cast<const half*>(tile_out + L.k_zp_off);
    half* k_s_row_out = reinterpret_cast<half*>(tile_out + L.k_s_row_off);
    for (int r = warp; r < G; r += 8) {
        hf::kvarn::kvarn_pack_k_row<D, 4>(
            rot + r * D, sc_best, sr_best[r], rtn_scale_s, rtn_zp_s,
            k_packed + r * L.k_row_bytes, k_s_col_h, k_zp_h,
            k_s_row_out, r, lane, true);
    }
    __syncthreads();

    // V: FWHT, Sinkhorn, per-token RTN and 2-/4-bit packing.
    for (int r = warp; r < G; r += 8) {
        const __nv_bfloat16* row_in = v_tile + static_cast<size_t>(r) * D;
        float reg[V];
#pragma unroll
        for (int i = 0; i < V; ++i) reg[i] = __bfloat162float(row_in[lane * V + i]);
        hf::kvarn::fwht_warp<D>(reg, lane);
#pragma unroll
        for (int i = 0; i < V; ++i) rot[r * D + lane * V + i] = reg[i];
    }
    __syncthreads();
    hf::kvarn::kvarn_sinkhorn_cta<D>(rot, s_col, s_row, log_sc, log_sr,
                                     sc_best, sr_best, tmp_std, warp_red);
    if (tid < D) {
        reinterpret_cast<half*>(tile_out + L.v_s_col_off)[tid] = __float2half(sc_best[tid]);
    }
    __syncthreads();
    constexpr float v_qmax = (V_BITS == 4) ? 15.0f : 3.0f;
    uint8_t* v_packed = tile_out + L.v_packed_off;
    half* v_s_row_out = reinterpret_cast<half*>(tile_out + L.v_s_row_off);
    half* v_zp_out = reinterpret_cast<half*>(tile_out + L.v_zp_off);
    for (int r = warp; r < G; r += 8) {
        const float sr = sr_best[r];
        const float inv_sr = 1.0f / sr;
        const float* row_rot = rot + r * D;
        float bal[V];
        float lo = 1.0e30f, hi = -1.0e30f;
#pragma unroll
        for (int i = 0; i < V; ++i) {
            const int d = lane * V + i;
            bal[i] = row_rot[d] * inv_sr / sc_best[d];
            lo = fminf(lo, bal[i]);
            hi = fmaxf(hi, bal[i]);
        }
        lo = hf::kvarn::kv_warp_min(lo);
        hi = hf::kvarn::kv_warp_max(hi);
        const float scale = fmaxf((hi - lo) / v_qmax, 1.0e-10f);
        const float inv_scale = 1.0f / scale;
        if (lane == 0) {
            v_s_row_out[r] = __float2half(sr * scale);
            v_zp_out[r] = __float2half(sr * lo);
        }
        uint32_t qv[V];
#pragma unroll
        for (int i = 0; i < V; ++i) {
            const float qf = rintf((bal[i] - lo) * inv_scale);
            qv[i] = static_cast<uint32_t>(fminf(fmaxf(qf, 0.0f), v_qmax));
        }
        uint8_t* dst = v_packed + r * L.v_row_bytes;
        if constexpr (D == 128 && V_BITS == 2) {
            dst[lane] = static_cast<uint8_t>(qv[0] | (qv[1] << 2) | (qv[2] << 4) | (qv[3] << 6));
        } else if constexpr (D == 128 && V_BITS == 4) {
            reinterpret_cast<uint16_t*>(dst)[lane] = static_cast<uint16_t>(
                qv[0] | (qv[1] << 4) | (qv[2] << 8) | (qv[3] << 12));
        } else if constexpr (D == 256 && V_BITS == 2) {
            reinterpret_cast<uint16_t*>(dst)[lane] = static_cast<uint16_t>(
                qv[0] | (qv[1] << 2) | (qv[2] << 4) | (qv[3] << 6) |
                (qv[4] << 8) | (qv[5] << 10) | (qv[6] << 12) | (qv[7] << 14));
        } else {
            reinterpret_cast<uint32_t*>(dst)[lane] =
                qv[0] | (qv[1] << 4) | (qv[2] << 8) | (qv[3] << 12) |
                (qv[4] << 16) | (qv[5] << 20) | (qv[6] << 24) | (qv[7] << 28);
        }
    }
}

__global__ void mqa_kvarn_commit_kernel(NemoChonkKvCache cache, int M, PastRef past) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int full = (past_value(past) + M) / kGroup;
        if (full > cache.state[0]) cache.state[0] = full;
    }
}

// ---------------------------------------------------------------------------
// Lightning Indexer: FP16 K cache, four-head ReLU score and causal top-K.
// ---------------------------------------------------------------------------
__global__ void indexer_write_k_kernel(
    const float* __restrict__ src, __half* __restrict__ dst,
    int M, int D_idx, PastRef past) {
    const int m = blockIdx.x;
    const int pos = past_value(past) + m;
    const int tid = threadIdx.x;
    for (int d = tid; d < D_idx; d += kBlock) {
        dst[static_cast<size_t>(pos) * D_idx + d] =
            __float2half_rn(src[static_cast<size_t>(m) * D_idx + d]);
    }
}

__global__ void indexer_score_kernel(
    const float* __restrict__ q, const float* __restrict__ w,
    const __half* __restrict__ k_cache, float* __restrict__ scores,
    int M, int m_offset, int D_idx, int H_idx, int top_k, PastRef past) {
    const int past_len = past_value(past) + m_offset;
    const int n_kv = past_len + M;
    // When every query in this slice sees <= top_k keys, indexer_topk_kernel
    // selects [0..valid-1] directly without reading scores.
    if (n_kv <= top_k) return;
    const int stride = gridDim.x * blockDim.x;
    // Grid-stride scoring keeps launch dimensions graph-static: the device
    // past-length pointer is read only on device, never on the host.
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < n_kv * M; idx += stride) {
        const int p = idx / M;
        const int m = idx - p * M;
        if (p > past_len + m) {
            scores[idx] = kNegInf;
            continue;
        }
        const float* qm = q + static_cast<size_t>(m) * H_idx * D_idx;
        const float* wm = w + static_cast<size_t>(m) * H_idx;
        const __half* kr = k_cache + static_cast<size_t>(p) * D_idx;
        float total = 0.0f;
        for (int h = 0; h < H_idx; ++h) {
            float dot = 0.0f;
            for (int d = 0; d < D_idx; ++d) {
                dot += qm[h * D_idx + d] * __half2float(kr[d]);
            }
            total += fmaxf(dot, 0.0f) * wm[h] * rsqrtf(static_cast<float>(D_idx * H_idx));
        }
        scores[idx] = total;
    }
}

__global__ void indexer_topk_kernel(
    const float* __restrict__ scores, int32_t* __restrict__ out,
    int M, int m_offset, int top_k, PastRef past) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int valid = past_value(past) + m_offset + m + 1;
    int32_t* row = out + static_cast<size_t>(m) * top_k;
    for (int i = tid; i < top_k; i += kBlock) row[i] = -1;
    __shared__ uint32_t sc[512];
    __shared__ uint32_t sh[kBlock];
    for (int i = tid; i < 512; i += kBlock) sc[i] = 0u;
    __syncthreads();
    if (valid <= top_k) {
        for (int i = tid; i < valid; i += kBlock) row[i] = i;
        return;
    }
    if (tid == 0) sc[257] = static_cast<uint32_t>(top_k); // rank within prefix
    __syncthreads();

    // Four 8-bit radix passes, matching the existing DSV4.1 selection.
    for (int shift = 24; shift >= 0; shift -= 8) {
        const uint32_t mask = (shift == 24) ? 0u : ~((1u << (shift + 8)) - 1u);
        for (int i = tid; i < 256; i += kBlock) sc[i] = 0u;
        sh[tid] = 0u;
        __syncthreads();
        const uint32_t prefix = sc[256];
        for (int p = tid; p < valid; p += kBlock) {
            const uint32_t u = ordered_float(scores[static_cast<size_t>(p) * M + m]);
            if ((u & mask) == prefix) atomicAdd(&sh[(u >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = sc[257];
            for (int b = 255; b >= 0; --b) {
                const uint32_t count = sh[b];
                if (rem <= count) {
                    sc[256] |= static_cast<uint32_t>(b) << shift;
                    sc[257] = rem;
                    break;
                }
                rem -= count;
            }
        }
        __syncthreads();
    }

    if (tid == 0) sc[258] = 0u;
    __syncthreads();
    const uint32_t threshold = sc[256];
    for (int p = tid; p < valid; p += kBlock) {
        const uint32_t u = ordered_float(scores[static_cast<size_t>(p) * M + m]);
        if (u > threshold) {
            const uint32_t pos = atomicAdd(&sc[258], 1u);
            if (pos < static_cast<uint32_t>(top_k)) row[pos] = p;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int filled = static_cast<int>(sc[258]);
        int need = top_k - filled;
        for (int p = 0; p < valid && need > 0; ++p) {
            if (ordered_float(scores[static_cast<size_t>(p) * M + m]) == threshold) {
                row[filled++] = p;
                --need;
            }
        }
        for (int i = filled; i < top_k; ++i) row[i] = -1;
    }
}

__global__ void advance_past_kernel(int32_t* past, int M) {
    if (threadIdx.x == 0) *past += M;
}

// ---------------------------------------------------------------------------
// NoPE MQA attention. One CTA handles one query head. KVarN full tiles use the
// orthonormal rotation domain; raw tails use the original domain. The final
// inverse FWHT converts only the packed-V contribution, then raw-tail output is
// added. This preserves the original NoPE dot product and output layout.
// ---------------------------------------------------------------------------
template <int D, int V_BITS>
__global__ __launch_bounds__(256) void mqa_nope_attend_kernel(
    const float* __restrict__ q, float* __restrict__ out,
    NemoChonkKvCache cache, const int32_t* __restrict__ topk_idx,
    int M, int N_q, int top_k, PastRef past) {
    static_assert(D == 128 || D == 256, "attention supports D=128 or D=256");
    static_assert(V_BITS == 0 || V_BITS == 2 || V_BITS == 4, "invalid V width");
    constexpr int V = D / 32;
    constexpr hf::kvarn::KVarNTileLayout L = V_BITS == 0
        ? hf::kvarn::KVarNTileLayout{}
        : hf::kvarn::KVarNTileLayout::make(D, 4, V_BITS);
    const int head = blockIdx.x;
    const int m = head / N_q;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int past_len = past_value(past);
    const int n_kv = past_len + M;
    const bool sparse = top_k > 0 && n_kv > top_k && topk_idx != nullptr;
    const int n_keys = sparse ? top_k : n_kv;
    if (n_keys <= 0) return;
    const int pos = past_len + m;
    extern __shared__ float s_scores[];
    __shared__ float red[kBlock];
    __shared__ float max_shared;
    __shared__ float sum_shared;

    float q_orig[V];
    float q_rot[V];
#pragma unroll
    for (int i = 0; i < V; ++i) {
        const int d = lane * V + i;
        q_orig[i] = q[static_cast<size_t>(head) * D + d];
        q_rot[i] = q_orig[i];
    }
    if constexpr (V_BITS != 0) hf::kvarn::fwht_warp<D>(q_rot, lane);
    const int compacted = (V_BITS != 0 && cache.state != nullptr) ? cache.state[0] : 0;

    for (int j = warp; j < n_keys; j += 8) {
        const int p = sparse ? topk_idx[static_cast<size_t>(m) * top_k + j] : j;
        const bool valid = p >= 0 && p <= pos;
        float dot = 0.0f;
        if (valid) {
            const int tile = p / kGroup;
            const int g = p % kGroup;
            if constexpr (V_BITS != 0) {
                if (tile < compacted) {
                    const uint8_t* tile_base = cache.packed + static_cast<size_t>(tile) * L.tile_bytes;
                    const uint8_t* krow = tile_base + L.k_packed_off + g * L.k_row_bytes;
                    const half* ks_col = reinterpret_cast<const half*>(tile_base + L.k_s_col_off);
                    const half* k_zp = reinterpret_cast<const half*>(tile_base + L.k_zp_off);
                    const half* ks_row = reinterpret_cast<const half*>(tile_base + L.k_s_row_off);
                    const uint32_t packed = reinterpret_cast<const uint32_t*>(krow)[lane];
#pragma unroll
                    for (int i = 0; i < V; ++i) {
                        const int d = lane * V + i;
                        const uint32_t code = (packed >> (4 * i)) & 0xFu;
                        const float kd = static_cast<float>(code) * __half2float(ks_col[d])
                                       + __half2float(k_zp[d]);
                        dot += q_rot[i] * kd;
                    }
                    dot = warp_sum(dot);
                    dot *= __half2float(ks_row[g]);
                } else {
                    const int slot = tile % cache.staging_tiles;
                    const __nv_bfloat16* krow = cache.tail_k
                        + (static_cast<size_t>(slot) * kGroup + g) * D;
#pragma unroll
                    for (int i = 0; i < V; ++i) {
                        const int d = lane * V + i;
                        dot += q_orig[i] * __bfloat162float(krow[d]);
                    }
                    dot = warp_sum(dot);
                }
            } else {
                const int stride = (D + 4) & ~3;
                const uint8_t* row = static_cast<const uint8_t*>(cache.k)
                    + static_cast<size_t>(p) * stride;
                const float scale = *reinterpret_cast<const float*>(row + D);
#pragma unroll
                for (int i = 0; i < V; ++i) {
                    const int d = lane * V + i;
                    const int8_t code = reinterpret_cast<const int8_t*>(row)[d];
                    dot += q_orig[i] * static_cast<float>(code) * scale;
                }
                dot = warp_sum(dot);
            }
        }
        if (lane == 0) s_scores[j] = valid ? dot * rsqrtf(static_cast<float>(D)) : kNegInf;
    }
    __syncthreads();

    float local_max = kNegInf;
    for (int j = tid; j < n_keys; j += kBlock) local_max = fmaxf(local_max, s_scores[j]);
    red[tid] = local_max;
    __syncthreads();
    for (int offset = kBlock / 2; offset > 0; offset >>= 1) {
        if (tid < offset) red[tid] = fmaxf(red[tid], red[tid + offset]);
        __syncthreads();
    }
    if (tid == 0) max_shared = red[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int j = tid; j < n_keys; j += kBlock) {
        float e = 0.0f;
        if (s_scores[j] > kNegInf / 2) e = expf(s_scores[j] - max_shared);
        s_scores[j] = e;
        local_sum += e;
    }
    red[tid] = local_sum;
    __syncthreads();
    for (int offset = kBlock / 2; offset > 0; offset >>= 1) {
        if (tid < offset) red[tid] += red[tid + offset];
        __syncthreads();
    }
    if (tid == 0) sum_shared = red[0];
    __syncthreads();
    const float inv_sum = sum_shared > 0.0f ? 1.0f / sum_shared : 0.0f;
    for (int j = tid; j < n_keys; j += kBlock) s_scores[j] *= inv_sum;
    __syncthreads();

    float acc_rot[V] = {};
    float acc_orig[V] = {};
    for (int j = warp; j < n_keys; j += 8) {
        const int p = sparse ? topk_idx[static_cast<size_t>(m) * top_k + j] : j;
        const float prob = s_scores[j];
        if (p < 0 || p > pos || prob == 0.0f) continue;
        const int tile = p / kGroup;
        const int g = p % kGroup;
        if constexpr (V_BITS != 0) {
            if (tile < compacted) {
                const uint8_t* tile_base = cache.packed + static_cast<size_t>(tile) * L.tile_bytes;
                const uint8_t* vrow = tile_base + L.v_packed_off + g * L.v_row_bytes;
                const half* vs_col = reinterpret_cast<const half*>(tile_base + L.v_s_col_off);
                const half* vs_row = reinterpret_cast<const half*>(tile_base + L.v_s_row_off);
                const half* v_zp = reinterpret_cast<const half*>(tile_base + L.v_zp_off);
                const float sr = __half2float(vs_row[g]);
                const float zp = __half2float(v_zp[g]);
                if constexpr (V_BITS == 2) {
                    const uint16_t packed = reinterpret_cast<const uint16_t*>(vrow)[lane];
#pragma unroll
                    for (int i = 0; i < V; ++i) {
                        const int d = lane * V + i;
                        const uint32_t code = (packed >> (2 * i)) & 0x3u;
                        const float vd = (static_cast<float>(code) * sr + zp)
                                       * __half2float(vs_col[d]);
                        acc_rot[i] += prob * vd;
                    }
                } else {
                    const uint32_t packed = reinterpret_cast<const uint32_t*>(vrow)[lane];
#pragma unroll
                    for (int i = 0; i < V; ++i) {
                        const int d = lane * V + i;
                        const uint32_t code = (packed >> (4 * i)) & 0xFu;
                        const float vd = (static_cast<float>(code) * sr + zp)
                                       * __half2float(vs_col[d]);
                        acc_rot[i] += prob * vd;
                    }
                }
            } else {
                const int slot = tile % cache.staging_tiles;
                const __nv_bfloat16* vrow = cache.tail_v
                    + (static_cast<size_t>(slot) * kGroup + g) * D;
#pragma unroll
                for (int i = 0; i < V; ++i) {
                    const int d = lane * V + i;
                    acc_orig[i] += prob * __bfloat162float(vrow[d]);
                }
            }
        } else {
            const int stride = (D + 4) & ~3;
            const uint8_t* row = static_cast<const uint8_t*>(cache.v)
                + static_cast<size_t>(p) * stride;
            const float scale = *reinterpret_cast<const float*>(row + D);
#pragma unroll
            for (int i = 0; i < V; ++i) {
                const int d = lane * V + i;
                const int8_t code = reinterpret_cast<const int8_t*>(row)[d];
                acc_orig[i] += prob * static_cast<float>(code) * scale;
            }
        }
    }
    if constexpr (V_BITS != 0) {
        hf::kvarn::fwht_warp<D>(acc_rot, lane); // orthonormal inverse
#pragma unroll
        for (int i = 0; i < V; ++i) acc_orig[i] += acc_rot[i];
    }
    // Every warp owns the same lane/dimension coordinates but a different
    // subset of keys. Reduce those partial vectors before writing the head.
    __shared__ float out_red[kBlock][V];
#pragma unroll
    for (int i = 0; i < V; ++i) out_red[tid][i] = acc_orig[i];
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int i = 0; i < V; ++i) {
            float total = 0.0f;
            for (int w = 0; w < 8; ++w) total += out_red[w * 32 + lane][i];
            const int d = lane * V + i;
            out[static_cast<size_t>(head) * D + d] = total;
        }
    }
}

} // namespace

void launch_mqa_append_kv(
    const float* d_k, const float* d_v, NemoChonkKvCache cache,
    int M, int D, NemoChonkKvMode mode, int past_len, cudaStream_t stream) {
    if (M <= 0 || D <= 0 || D > 256) return;
    const PastRef past{nullptr, past_len};
    if (mode == NemoChonkKvMode::INT8) {
        mqa_append_int8_kernel<<<dim3(M, 2), kBlock, 0, stream>>>(
            d_k, d_v, cache, M, D, past);
    } else {
        mqa_append_kvarn_kernel<<<M, kBlock, 0, stream>>>(d_k, d_v, cache, M, D, past);
        if (D == 256) {
            if (mode == NemoChonkKvMode::KVARN_K4V2) {
                mqa_kvarn_quantize_kernel<256, 2><<<2, kBlock, 0, stream>>>(cache, M, past);
            } else {
                mqa_kvarn_quantize_kernel<256, 4><<<2, kBlock, 0, stream>>>(cache, M, past);
            }
        } else if (D == 128) {
            if (mode == NemoChonkKvMode::KVARN_K4V2) {
                mqa_kvarn_quantize_kernel<128, 2><<<2, kBlock, 0, stream>>>(cache, M, past);
            } else {
                mqa_kvarn_quantize_kernel<128, 4><<<2, kBlock, 0, stream>>>(cache, M, past);
            }
        }
        mqa_kvarn_commit_kernel<<<1, 1, 0, stream>>>(cache, M, past);
    }
}

void launch_mqa_append_kv(
    const float* d_k, const float* d_v, NemoChonkKvCache cache,
    int M, int D, NemoChonkKvMode mode, const int32_t* d_past_len, cudaStream_t stream) {
    if (M <= 0 || D <= 0 || D > 256 || d_past_len == nullptr) return;
    const PastRef past{d_past_len, 0};
    if (mode == NemoChonkKvMode::INT8) {
        mqa_append_int8_kernel<<<dim3(M, 2), kBlock, 0, stream>>>(
            d_k, d_v, cache, M, D, past);
    } else {
        mqa_append_kvarn_kernel<<<M, kBlock, 0, stream>>>(d_k, d_v, cache, M, D, past);
        if (D == 256) {
            if (mode == NemoChonkKvMode::KVARN_K4V2) {
                mqa_kvarn_quantize_kernel<256, 2><<<2, kBlock, 0, stream>>>(cache, M, past);
            } else {
                mqa_kvarn_quantize_kernel<256, 4><<<2, kBlock, 0, stream>>>(cache, M, past);
            }
        } else if (D == 128) {
            if (mode == NemoChonkKvMode::KVARN_K4V2) {
                mqa_kvarn_quantize_kernel<128, 2><<<2, kBlock, 0, stream>>>(cache, M, past);
            } else {
                mqa_kvarn_quantize_kernel<128, 4><<<2, kBlock, 0, stream>>>(cache, M, past);
            }
        }
        mqa_kvarn_commit_kernel<<<1, 1, 0, stream>>>(cache, M, past);
    }
}

void launch_mqa_nope_attend(
    const float* d_q, float* d_out, NemoChonkKvCache cache, const int32_t* d_topk_idx,
    int M, int N_q, int D, int top_k, NemoChonkKvMode mode,
    int past_len, cudaStream_t stream) {
    if (M <= 0 || N_q <= 0 || top_k <= 0) return;
    const PastRef past{nullptr, past_len};
    const size_t shared_bytes = static_cast<size_t>(top_k) * sizeof(float);
    const int blocks = M * N_q;
    if (mode == NemoChonkKvMode::INT8) {
        if (D == 256) mqa_nope_attend_kernel<256, 0><<<blocks, kBlock, shared_bytes, stream>>>(
            d_q, d_out, cache, d_topk_idx, M, N_q, top_k, past);
        else if (D == 128) mqa_nope_attend_kernel<128, 0><<<blocks, kBlock, shared_bytes, stream>>>(
            d_q, d_out, cache, d_topk_idx, M, N_q, top_k, past);
    } else if (mode == NemoChonkKvMode::KVARN_K4V2) {
        if (D == 256) mqa_nope_attend_kernel<256, 2><<<blocks, kBlock, shared_bytes, stream>>>(
            d_q, d_out, cache, d_topk_idx, M, N_q, top_k, past);
        else if (D == 128) mqa_nope_attend_kernel<128, 2><<<blocks, kBlock, shared_bytes, stream>>>(
            d_q, d_out, cache, d_topk_idx, M, N_q, top_k, past);
    } else {
        if (D == 256) mqa_nope_attend_kernel<256, 4><<<blocks, kBlock, shared_bytes, stream>>>(
            d_q, d_out, cache, d_topk_idx, M, N_q, top_k, past);
        else if (D == 128) mqa_nope_attend_kernel<128, 4><<<blocks, kBlock, shared_bytes, stream>>>(
            d_q, d_out, cache, d_topk_idx, M, N_q, top_k, past);
    }
}

void launch_mqa_nope_attend(
    const float* d_q, float* d_out, NemoChonkKvCache cache, const int32_t* d_topk_idx,
    int M, int N_q, int D, int top_k, NemoChonkKvMode mode,
    const int32_t* d_past_len, cudaStream_t stream) {
    if (M <= 0 || N_q <= 0 || top_k <= 0 || d_past_len == nullptr) return;
    const PastRef past{d_past_len, 0};
    const size_t shared_bytes = static_cast<size_t>(top_k) * sizeof(float);
    const int blocks = M * N_q;
    if (mode == NemoChonkKvMode::INT8) {
        if (D == 256) mqa_nope_attend_kernel<256, 0><<<blocks, kBlock, shared_bytes, stream>>>(
            d_q, d_out, cache, d_topk_idx, M, N_q, top_k, past);
        else if (D == 128) mqa_nope_attend_kernel<128, 0><<<blocks, kBlock, shared_bytes, stream>>>(
            d_q, d_out, cache, d_topk_idx, M, N_q, top_k, past);
    } else if (mode == NemoChonkKvMode::KVARN_K4V2) {
        if (D == 256) mqa_nope_attend_kernel<256, 2><<<blocks, kBlock, shared_bytes, stream>>>(
            d_q, d_out, cache, d_topk_idx, M, N_q, top_k, past);
        else if (D == 128) mqa_nope_attend_kernel<128, 2><<<blocks, kBlock, shared_bytes, stream>>>(
            d_q, d_out, cache, d_topk_idx, M, N_q, top_k, past);
    } else {
        if (D == 256) mqa_nope_attend_kernel<256, 4><<<blocks, kBlock, shared_bytes, stream>>>(
            d_q, d_out, cache, d_topk_idx, M, N_q, top_k, past);
        else if (D == 128) mqa_nope_attend_kernel<128, 4><<<blocks, kBlock, shared_bytes, stream>>>(
            d_q, d_out, cache, d_topk_idx, M, N_q, top_k, past);
    }
}

void launch_indexer_write_k(
    const float* d_k_idx_f32, __half* d_k_cache,
    int M, int past_len, int D_idx, cudaStream_t stream) {
    if (M <= 0 || D_idx <= 0) return;
    const PastRef past{nullptr, past_len};
    indexer_write_k_kernel<<<M, kBlock, 0, stream>>>(d_k_idx_f32, d_k_cache, M, D_idx, past);
}

void launch_indexer_write_k(
    const float* d_k_idx_f32, __half* d_k_cache,
    int M, const int32_t* d_past_len, int D_idx, cudaStream_t stream) {
    if (M <= 0 || D_idx <= 0 || d_past_len == nullptr) return;
    const PastRef past{d_past_len, 0};
    indexer_write_k_kernel<<<M, kBlock, 0, stream>>>(d_k_idx_f32, d_k_cache, M, D_idx, past);
}

void launch_indexer_score_and_topk(
    const float* d_q_idx, const float* d_w_idx, const __half* d_k_cache,
    int32_t* d_topk_idx, float* d_scores,
    int M, int past_len, int D_idx, int H_idx, int top_k, cudaStream_t stream) {
    if (M <= 0 || D_idx <= 0 || H_idx <= 0 || top_k <= 0) return;
    const PastRef past{nullptr, past_len};
    constexpr int kIdxSlice = 64;
    for (int off = 0; off < M; off += kIdxSlice) {
        const int sub = (M - off < kIdxSlice) ? (M - off) : kIdxSlice;
        indexer_score_kernel<<<256, kBlock, 0, stream>>>(
            d_q_idx + static_cast<size_t>(off) * H_idx * D_idx,
            d_w_idx + static_cast<size_t>(off) * H_idx,
            d_k_cache, d_scores, sub, off, D_idx, H_idx, top_k, past);
        indexer_topk_kernel<<<sub, kBlock, 0, stream>>>(
            d_scores, d_topk_idx + static_cast<size_t>(off) * top_k,
            sub, off, top_k, past);
    }
}

void launch_indexer_score_and_topk(
    const float* d_q_idx, const float* d_w_idx, const __half* d_k_cache,
    int32_t* d_topk_idx, float* d_scores,
    int M, const int32_t* d_past_len, int D_idx, int H_idx, int top_k, cudaStream_t stream) {
    if (M <= 0 || D_idx <= 0 || H_idx <= 0 || top_k <= 0 || d_past_len == nullptr) return;
    const PastRef past{d_past_len, 0};
    constexpr int kIdxSlice = 64;
    for (int off = 0; off < M; off += kIdxSlice) {
        const int sub = (M - off < kIdxSlice) ? (M - off) : kIdxSlice;
        indexer_score_kernel<<<256, kBlock, 0, stream>>>(
            d_q_idx + static_cast<size_t>(off) * H_idx * D_idx,
            d_w_idx + static_cast<size_t>(off) * H_idx,
            d_k_cache, d_scores, sub, off, D_idx, H_idx, top_k, past);
        indexer_topk_kernel<<<sub, kBlock, 0, stream>>>(
            d_scores, d_topk_idx + static_cast<size_t>(off) * top_k,
            sub, off, top_k, past);
    }
}

void launch_mqa_advance_past_len(int32_t* d_past_len, int M, cudaStream_t stream) {
    if (d_past_len == nullptr || M <= 0) return;
    advance_past_kernel<<<1, 1, 0, stream>>>(d_past_len, M);
}

} // namespace hf::nemochonk
