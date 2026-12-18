#include "lm_head_screen.cuh"
#include "kernel_contract.cuh"
#include "arena_allocator.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace hf {
namespace {

// ---------------------------------------------------------------------------
// Stage 1a: quantize x_rot [M, K] per 128-element group to symmetric INT8
// (Q8_1-style warp reduction: 32 lanes x 4 values = 128 elements per group).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(32)
void lm_head_quant_x_kernel(
    const half* __restrict__ x_rot,
    uint32_t* __restrict__ xq,
    float* __restrict__ x_scale,
    int32_t* __restrict__ x_sum,
    int M, int K
) {
    const int G = K >> 7;
    const int gidx = blockIdx.x; // 0 .. M*G-1
    const int m = gidx / G;
    const int g = gidx - m * G;
    const int lane = threadIdx.x;
    const int base = g * 128 + lane * 4;

    const uint2 raw = *reinterpret_cast<const uint2*>(x_rot + static_cast<size_t>(m) * K + base);
    const half2 h0 = *reinterpret_cast<const half2*>(&raw.x);
    const half2 h1 = *reinterpret_cast<const half2*>(&raw.y);
    const float v0 = __low2float(h0), v1 = __high2float(h0);
    const float v2 = __low2float(h1), v3 = __high2float(h1);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float scale = amax * (1.0f / 127.0f);
    const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

    int q0 = static_cast<int>(rintf(v0 * inv));
    int q1 = static_cast<int>(rintf(v1 * inv));
    int q2 = static_cast<int>(rintf(v2 * inv));
    int q3 = static_cast<int>(rintf(v3 * inv));
    q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0);
    q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
    q2 = q2 > 127 ? 127 : (q2 < -127 ? -127 : q2);
    q3 = q3 > 127 ? 127 : (q3 < -127 ? -127 : q3);

    const uint32_t packed = (static_cast<uint32_t>(q0) & 0xFFu) |
                            ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                            ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
    xq[(static_cast<size_t>(m) * G + g) * 32 + lane] = packed;

    int32_t sum = q0 + q1 + q2 + q3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    if (lane == 0) {
        x_scale[m * G + g] = scale;
        x_sum[m * G + g] = sum;
    }
}

// ---------------------------------------------------------------------------
// Stage 1b: 2-bit Lloyd-Max screen over all N rows for M tokens.
// Each CTA handles one 128-row chunk; 128 threads = 1 row/thread. The chunk
// layout is transposed per group so scales and code words are coalesced across
// the 128 row threads. x_rot is staged in shared memory and broadcast across
// rows; dp4a uses signed Q8 x bytes and unsigned {0,1,2,3} weight codes.
// ---------------------------------------------------------------------------
template <int M>
__global__ __launch_bounds__(128)
void lm_head_screen_kernel(
    const uint8_t* __restrict__ w2bit,
    const uint32_t* __restrict__ xq,
    const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum,
    float* __restrict__ scores,
    int K, int N
) {
    constexpr int MAX_M = 8;
    constexpr int MAX_K = 2048;
    constexpr uint32_t GROUP_BYTES = 4352u; // 128 f16 scales (256B) + 8*128 u32 codes (4096B)
    __shared__ uint32_t s_qx[MAX_M][MAX_K / 4];
    __shared__ float s_sx[MAX_M][MAX_K / 128];
    __shared__ int32_t s_sum[MAX_M][MAX_K / 128];

    const int G = K >> 7;
    const int tid = threadIdx.x; // 0..127 row within chunk
    const int chunk = blockIdx.x;
    const int nthreads = 128;

    const int words_per_tok = K >> 2;
    const int total_words = M * words_per_tok;
    for (int i = tid; i < total_words; i += nthreads) {
        const int m = i / words_per_tok;
        const int w = i - m * words_per_tok;
        s_qx[m][w] = xq[i];
    }
    const int total_sg = M * G;
    for (int i = tid; i < total_sg; i += nthreads) {
        const int m = i / G;
        const int g = i - m * G;
        s_sx[m][g] = x_scale[i];
        s_sum[m][g] = x_sum[i];
    }
    __syncthreads();

    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    const int row = chunk * 128 + tid;
    const size_t chunk_off = static_cast<size_t>(chunk) * static_cast<size_t>(G) * GROUP_BYTES;
    for (int g = 0; g < G; ++g) {
        const uint8_t* gbase = w2bit + chunk_off + static_cast<size_t>(g) * GROUP_BYTES;
        const half* sc = reinterpret_cast<const half*>(gbase);
        const float sw = __half2float(sc[tid]);
        const uint32_t* codes = reinterpret_cast<const uint32_t*>(gbase + 256);

        int di[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) di[m] = 0;
        for (int w = 0; w < 8; ++w) {
            const uint32_t cw = codes[static_cast<size_t>(w) * 128 + tid];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t codes4 = (cw >> (2 * q)) & 0x03030303u;
                const int xoff = g * 32 + w * 4 + q;
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint32_t qxw = s_qx[m][xoff];
                    di[m] = __dp4a(static_cast<int>(qxw), static_cast<int>(codes4), di[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float sx = s_sx[m][g];
            const float sq = static_cast<float>(s_sum[m][g]);
            acc[m] += sw * sx * (static_cast<float>(di[m]) - 1.5f * sq);
        }
    }

    #pragma unroll
    for (int m = 0; m < M; ++m) {
        scores[static_cast<size_t>(m) * N + row] = acc[m];
    }
}

// ---------------------------------------------------------------------------
// Stage 1c: exact GPU radix top-K per token over scores [M, N].
// One CTA per token; 4 byte passes over order-preserving float keys, then a
// threshold collect pass with deterministic ascending-index tie breaking.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t lm_head_order_key(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ __launch_bounds__(256)
void lm_head_topk_kernel(
    const float* __restrict__ scores,
    int N, int K,
    int32_t* __restrict__ out_ids
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* row = scores + static_cast<size_t>(blockIdx.x) * N;
    int32_t* out = out_ids + static_cast<size_t>(blockIdx.x) * K;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_cnt[8];
    __shared__ uint32_t s_cum, s_prefix, s_eq, s_out_cnt;

    uint32_t prefix = 0;
    uint32_t rank = static_cast<uint32_t>(K);
    uint32_t eq_count = 0;

    for (int pass = 0; pass < 4; ++pass) {
        if (tid < 256) s_hist[tid] = 0;
        __syncthreads();
        const int shift = 24 - 8 * pass;
        const uint32_t high_shift = static_cast<uint32_t>(shift + 8);
        for (int i = tid; i < N; i += 256) {
            const uint32_t key = lm_head_order_key(row[i]);
            const bool ok = (pass == 0) || ((key >> high_shift) == prefix);
            if (ok) {
                const uint32_t b = (key >> shift) & 0xFFu;
                atomicAdd(&s_hist[b], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t cum = 0;
            uint32_t chosen = 0;
            uint32_t eq = 0;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (cum + c >= rank) {
                    chosen = static_cast<uint32_t>(b);
                    eq = c;
                    break;
                }
                cum += c;
            }
            s_cum = cum;
            s_eq = eq;
            s_prefix = (prefix << 8) | chosen;
        }
        __syncthreads();
        prefix = s_prefix;
        rank -= s_cum;
        eq_count = s_eq;
        __syncthreads();
    }

    if (tid == 0) s_out_cnt = 0;
    __syncthreads();

    if (eq_count <= rank) {
        for (int i = tid; i < N; i += 256) {
            if (lm_head_order_key(row[i]) >= prefix) {
                const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if (pos < static_cast<uint32_t>(K)) out[pos] = i;
            }
        }
        __syncthreads();
    } else {
        for (int i = tid; i < N; i += 256) {
            if (lm_head_order_key(row[i]) > prefix) {
                const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if (pos < static_cast<uint32_t>(K)) out[pos] = i;
            }
        }
        __syncthreads();
        const uint32_t gt_count = s_out_cnt;
        uint32_t tie_taken = 0;
        for (int base = 0; base < N; base += 256) {
            const int i = base + tid;
            const bool is_tie = (i < N) && (lm_head_order_key(row[i]) == prefix);
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_tie);
            const uint32_t in_warp = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
            if (lane == 0) s_warp_cnt[warp] = static_cast<uint32_t>(__popc(mask));
            __syncthreads();
            uint32_t warp_off = 0;
            uint32_t tile_total = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) warp_off += s_warp_cnt[w];
                tile_total += s_warp_cnt[w];
            }
            const uint32_t ord = warp_off + in_warp;
            if (is_tie && (tie_taken + ord) < rank) {
                const uint32_t pos = gt_count + tie_taken + ord;
                if (pos < static_cast<uint32_t>(K)) out[pos] = i;
            }
            __syncthreads();
            tie_taken += tile_total;
            if (tie_taken >= rank) break;
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 2 helpers: initialize full logits to -1e30f + zero the block mask,
// scatter candidate 128-col blocks into the mask, then run exact masked EXL3.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void lm_head_fill_logits_mask_kernel(
    float* __restrict__ y,
    int total_logits,
    uint32_t* __restrict__ mask,
    int n_mask_words
) {
    const int stride = gridDim.x * blockDim.x;
    const int start = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = start; i < total_logits; i += stride) y[i] = -1e30f;
    for (int i = start; i < n_mask_words; i += stride) mask[i] = 0u;
}

__global__ __launch_bounds__(256)
void lm_head_mask_from_candidates_kernel(
    const int32_t* __restrict__ cand,
    uint32_t* __restrict__ mask,
    int total_cand
) {
    const int stride = gridDim.x * blockDim.x;
    const int start = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = start; i < total_cand; i += stride) {
        const int blk = cand[i] >> 7;
        atomicOr(&mask[blk >> 5], 1u << (blk & 31));
    }
}

// ---------------------------------------------------------------------------
// Load-time builder: Lloyd-Max 2-bit quantization of dequantized W_eff chunks.
// One warp per (chunk row, 128-element group); 4 Lloyd-Max scale iterations.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void lm_head_pack_w2bit_kernel(
    const half* __restrict__ tmp_w_eff,
    uint8_t* __restrict__ w2bit,
    int cur_chunks,
    int base_chunk,
    int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groups_per_row = K >> 7;
    const int total_groups = cur_chunks * 128 * groups_per_row;
    const int gid = blockIdx.x * 8 + warp;
    if (gid >= total_groups) return;

    const int g_local = gid % groups_per_row;
    const int rem = gid / groups_per_row;
    const int r = rem & 127;
    const int c_local = rem >> 7;
    const int row = c_local * 128 + r;

    const half* src = tmp_w_eff + static_cast<size_t>(row) * K + g_local * 128 + lane * 4;
    const uint2 raw = *reinterpret_cast<const uint2*>(src);
    const half2 h0 = *reinterpret_cast<const half2*>(&raw.x);
    const half2 h1 = *reinterpret_cast<const half2*>(&raw.y);
    const float v0 = __low2float(h0), v1 = __high2float(h0);
    const float v2 = __low2float(h1), v3 = __high2float(h1);

    float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    }
    float s = 0.9957f * sqrtf(fmaxf(ss * (1.0f / 128.0f), 0.0f));

    for (int it = 0; it < 4; ++it) {
        if (!(s > 0.0f)) break;
        const float inv = 1.0f / s;
        float c0 = rintf(v0 * inv + 1.5f);
        float c1 = rintf(v1 * inv + 1.5f);
        float c2 = rintf(v2 * inv + 1.5f);
        float c3 = rintf(v3 * inv + 1.5f);
        c0 = fminf(3.0f, fmaxf(0.0f, c0));
        c1 = fminf(3.0f, fmaxf(0.0f, c1));
        c2 = fminf(3.0f, fmaxf(0.0f, c2));
        c3 = fminf(3.0f, fmaxf(0.0f, c3));
        const float l0 = c0 - 1.5f, l1 = c1 - 1.5f, l2 = c2 - 1.5f, l3 = c3 - 1.5f;
        float num = v0 * l0 + v1 * l1 + v2 * l2 + v3 * l3;
        float den = l0 * l0 + l1 * l1 + l2 * l2 + l3 * l3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            num += __shfl_xor_sync(0xFFFFFFFFu, num, off);
            den += __shfl_xor_sync(0xFFFFFFFFu, den, off);
        }
        if (!(num > 0.0f) || !(den > 0.0f)) break;
        s = num / den;
    }

    const half sh = __float2half(s);
    const float sq = __half2float(sh);
    const float invq = (sq > 0.0f) ? (1.0f / sq) : 0.0f;
    float q0 = rintf(v0 * invq + 1.5f);
    float q1 = rintf(v1 * invq + 1.5f);
    float q2 = rintf(v2 * invq + 1.5f);
    float q3 = rintf(v3 * invq + 1.5f);
    q0 = fminf(3.0f, fmaxf(0.0f, q0));
    q1 = fminf(3.0f, fmaxf(0.0f, q1));
    q2 = fminf(3.0f, fmaxf(0.0f, q2));
    q3 = fminf(3.0f, fmaxf(0.0f, q3));
    const uint32_t c0 = static_cast<uint32_t>(q0);
    const uint32_t c1 = static_cast<uint32_t>(q1);
    const uint32_t c2 = static_cast<uint32_t>(q2);
    const uint32_t c3 = static_cast<uint32_t>(q3);
    const uint32_t codes4 = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);

    const int q = lane & 3;
    uint32_t word = codes4 << (2 * q);
    word |= __shfl_xor_sync(0xFFFFFFFFu, word, 1);
    word |= __shfl_xor_sync(0xFFFFFFFFu, word, 2);
    const int word_idx = lane >> 2;

    const size_t chunk_stride = static_cast<size_t>(groups_per_row) * 4352u;
    const int global_chunk = base_chunk + c_local;
    uint8_t* gbase = w2bit + static_cast<size_t>(global_chunk) * chunk_stride +
                     static_cast<size_t>(g_local) * 4352u;
    if (lane == 0) {
        reinterpret_cast<half*>(gbase)[r] = sh;
    }
    if (q == 0) {
        reinterpret_cast<uint32_t*>(gbase + 256)[static_cast<size_t>(word_idx) * 128 + r] = word;
    }
}

} // namespace

void LmHeadScreen::release() {
    if (w2bit != nullptr) {
        (void)cudaFree(w2bit);
        w2bit = nullptr;
    }
    in_features = 0;
    out_features = 0;
    bits = 0;
    topk = 0;
    n_chunks = 0;
}

LmHeadScreen build_lm_head_screen(const Exl3Linear& lm_head, int topk, cudaStream_t stream) {
    LmHeadScreen s{};
    if (topk <= 0) topk = 256;
    if (topk > 4096) topk = 4096;
    if ((lm_head.bits != 4 && lm_head.bits != 6) ||
        lm_head.in_features <= 0 || lm_head.in_features > 2048 ||
        (lm_head.in_features % 128) != 0 ||
        lm_head.out_features <= 0 || (lm_head.out_features % 128) != 0) {
        std::fprintf(stderr, "[LMHeadScreen] unsupported lm_head geometry (K=%d N=%d bits=%d); screen disabled\n",
                     lm_head.in_features, lm_head.out_features, lm_head.bits);
        return s;
    }

    const int K = lm_head.in_features;
    const int N = lm_head.out_features;
    const int G = K >> 7;
    const int n_chunks = N >> 7;
    if (topk > N) topk = N;
    const size_t chunk_bytes = static_cast<size_t>(G) * 4352u;
    const size_t total_bytes = static_cast<size_t>(n_chunks) * chunk_bytes;

    uint8_t* buf = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&buf), total_bytes) != cudaSuccess) {
        std::fprintf(stderr, "[LMHeadScreen] cudaMalloc %.2f MiB failed; falling back to exact lm_head\n",
                     static_cast<double>(total_bytes) / (1024.0 * 1024.0));
        (void)cudaGetLastError();
        return s;
    }

    constexpr int kGroupChunks = 20; // 20*128*2048*2B = 10 MiB temp (peak)
    half* temp = nullptr;
    const size_t temp_bytes = static_cast<size_t>(kGroupChunks) * 128u * static_cast<size_t>(K) * sizeof(half);
    if (cudaMalloc(reinterpret_cast<void**>(&temp), temp_bytes) != cudaSuccess) {
        (void)cudaFree(buf);
        std::fprintf(stderr, "[LMHeadScreen] temp cudaMalloc %.2f MiB failed; falling back to exact lm_head\n",
                     static_cast<double>(temp_bytes) / (1024.0 * 1024.0));
        (void)cudaGetLastError();
        return s;
    }

    for (int base = 0; base < n_chunks; base += kGroupChunks) {
        const int cur = (n_chunks - base < kGroupChunks) ? (n_chunks - base) : kGroupChunks;
        launch_exl3_dequant_wht_svh_f16_chunk(lm_head, temp, base * 128, cur, stream);
        const int total_groups = cur * 128 * G;
        const int blocks = (total_groups + 7) / 8;
        lm_head_pack_w2bit_kernel<<<blocks, 256, 0, stream>>>(temp, buf, cur, base, K);
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    (void)cudaFree(temp);

    s.w2bit = buf;
    s.in_features = K;
    s.out_features = N;
    s.bits = lm_head.bits;
    s.topk = topk;
    s.n_chunks = n_chunks;
    std::fprintf(stderr,
                 "[LMHeadScreen] Built 2-bit Lloyd-Max screen: %.2f MiB (K=%d N=%d bits=%d topk=%d)\n",
                 static_cast<double>(total_bytes) / (1024.0 * 1024.0), K, N, lm_head.bits, topk);
    return s;
}

void launch_lm_head_screen(
    const half* x,
    void* scratch,
    size_t scratch_bytes,
    const Exl3Linear& lm_head,
    const LmHeadScreen& screen,
    float* y_f32,
    int M,
    cudaStream_t stream
) {
    if (!screen.valid() || y_f32 == nullptr) {
        throw std::runtime_error("launch_lm_head_screen: invalid screen or null output");
    }
    if (M < 1 || M > 8 || lm_head.in_features != screen.in_features ||
        lm_head.out_features != screen.out_features || lm_head.bits != screen.bits ||
        lm_head.in_features > 2048 || (lm_head.in_features % 128) != 0 ||
        (lm_head.out_features % 128) != 0) {
        throw std::runtime_error("launch_lm_head_screen: unsupported geometry or M");
    }

    const int K = lm_head.in_features;
    const int N = lm_head.out_features;
    const int G = K >> 7;
    const int topk = std::min(screen.topk, N);
    const int n_blocks128 = N >> 7;
    const int mask_words = (n_blocks128 + 31) >> 5;

    ScratchBumpAllocator sb(scratch, scratch_bytes);
    half* x_rot = sb.alloc_typed<half>(static_cast<size_t>(M) * K);
    uint32_t* xq = sb.alloc_typed<uint32_t>(static_cast<size_t>(M) * (K >> 2));
    float* x_scale = sb.alloc_typed<float>(static_cast<size_t>(M) * G);
    int32_t* x_sum = sb.alloc_typed<int32_t>(static_cast<size_t>(M) * G);
    float* scores = sb.alloc_typed<float>(static_cast<size_t>(M) * N);
    int32_t* cands = sb.alloc_typed<int32_t>(static_cast<size_t>(M) * topk);
    uint32_t* mask = sb.alloc_typed<uint32_t>(static_cast<size_t>(mask_words));

    // 1. x_rot = H_K(x * suh) (identical to exact EXL3 decode input rotation).
    launch_wht128_in_f16(x, lm_head.suh, x_rot, M, K, stream);

    // 2. Group-128 symmetric INT8 quantization of x_rot.
    lm_head_quant_x_kernel<<<M * G, 32, 0, stream>>>(x_rot, xq, x_scale, x_sum, M, K);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    // 3. Stage-1 2-bit Lloyd-Max screen -> scores [M, N].
    switch (M) {
        case 1: lm_head_screen_kernel<1><<<n_blocks128, 128, 0, stream>>>(
            screen.w2bit, xq, x_scale, x_sum, scores, K, N); break;
        case 2: lm_head_screen_kernel<2><<<n_blocks128, 128, 0, stream>>>(
            screen.w2bit, xq, x_scale, x_sum, scores, K, N); break;
        case 3: lm_head_screen_kernel<3><<<n_blocks128, 128, 0, stream>>>(
            screen.w2bit, xq, x_scale, x_sum, scores, K, N); break;
        case 4: lm_head_screen_kernel<4><<<n_blocks128, 128, 0, stream>>>(
            screen.w2bit, xq, x_scale, x_sum, scores, K, N); break;
        case 5: lm_head_screen_kernel<5><<<n_blocks128, 128, 0, stream>>>(
            screen.w2bit, xq, x_scale, x_sum, scores, K, N); break;
        case 6: lm_head_screen_kernel<6><<<n_blocks128, 128, 0, stream>>>(
            screen.w2bit, xq, x_scale, x_sum, scores, K, N); break;
        case 7: lm_head_screen_kernel<7><<<n_blocks128, 128, 0, stream>>>(
            screen.w2bit, xq, x_scale, x_sum, scores, K, N); break;
        case 8: lm_head_screen_kernel<8><<<n_blocks128, 128, 0, stream>>>(
            screen.w2bit, xq, x_scale, x_sum, scores, K, N); break;
        default: break;
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());

    // 4. Exact top-K candidate vocab IDs per token.
    lm_head_topk_kernel<<<M, 256, 0, stream>>>(scores, N, topk, cands);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    // 5. Fill output with -1e30f and clear the 128-col block mask.
    const int total_logits = M * N;
    const int max_work = std::max(total_logits, mask_words);
    const int fill_blocks = std::min(4096, std::max(1, (max_work + 255) / 256));
    lm_head_fill_logits_mask_kernel<<<fill_blocks, 256, 0, stream>>>(y_f32, total_logits, mask, mask_words);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    // 6. Scatter candidate block bits.
    const int total_cand = M * topk;
    const int cand_blocks = std::max(1, (total_cand + 255) / 256);
    lm_head_mask_from_candidates_kernel<<<cand_blocks, 256, 0, stream>>>(cands, mask, total_cand);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    // 7. Stage-2 exact EXL3 rescore for the selected 128-col blocks only.
    launch_exl3_linear_decode_masked(x_rot, lm_head, y_f32, mask, M, stream);
}

} // namespace hf
