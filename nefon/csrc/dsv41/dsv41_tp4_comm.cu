#include "dsv41_tp4_comm.cuh"
#include "arena_allocator.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdlib>

#include <sys/mman.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#if !defined(__CUDA_ARCH__) && defined(__AVX2__)
#include <immintrin.h>
#endif

namespace hf {
namespace dsv41 {

namespace {

inline size_t align_up(size_t n, size_t a) { return (n + a - 1) & ~(a - 1); }

__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t val;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
#else
    val = *reinterpret_cast<const volatile uint32_t*>(ptr);
    __threadfence_system();
#endif
    return val;
}

__device__ __forceinline__ void st_wt_f32(float* ptr, float val) {
#if defined(__CUDA_ARCH__)
    __stwt(ptr, val);
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ float ld_cv_f32(const float* ptr) {
#if defined(__CUDA_ARCH__)
    return __ldcv(ptr);
#else
    return *ptr;
#endif
}

template <int kSlots, int kMaxCtas>
__device__ __forceinline__ uint32_t tp4_cta_begin(
    uint32_t* cta_seq_rank, int b
) {
    __shared__ uint32_t s_seq;
    if (threadIdx.x == 0) {
        const uint32_t ns = cta_seq_rank[b] + 1u;
        cta_seq_rank[b] = ns;
        s_seq = ns;
    }
    __syncthreads();
    return s_seq;
}

template <int kSlots, int kMaxCtas>
__device__ __forceinline__ void tp4_cta_barrier(
    Tp4FlagSlot* flags, int rank, int b, uint32_t seq, uint32_t slot
) {
    __syncthreads();
    if (threadIdx.x == 0) {
        Tp4FlagSlot* fbase = flags + (static_cast<size_t>(slot) * kMaxCtas + b) * 4;
        st_release_sys_u32(&fbase[rank].seq, seq);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r == rank) continue;
            while (ld_acquire_sys_u32(&fbase[r].seq) < seq) {
                // Brief spin-wait (~2-5 us across PCIe 4.0 x16)
            }
        }
    }
    __syncthreads();
}

// Fast-path vectorized AllReduce: gridDim.x = 20, blockDim.x = 256 (5120 dims), T <= 16.
// Uses coalesced uint4 (BF16x8 = 16 B) or float4 (16 B) 128-byte PCIe cacheline bursts,
// and skips reading self rank from host memory (keeps own partial in registers).
// kArMode: 0 = canonical FP32 1-shot, 1 = BF16, 2 = block-32 INT16,
//          3 = Asymmetric Fast-Rank 2-Shot Canonical FP32 (GPUs 0/1 reduce 10 CTAs each; GPUs 2/3 read 1x instead of 3x!)
template <bool kFuseHcPost, int kArMode>
__global__ void k_dsv41_tp4_allreduce(
    int rank,
    const float* __restrict__ d_in,
    float* __restrict__ d_out,
    float* __restrict__ d_h,
    const float* __restrict__ d_post,
    const float* __restrict__ d_comb,
    float* __restrict__ ring_data,   // [kSlots, 4, stride_elems]
    Tp4FlagSlot* __restrict__ flags, // [kSlots, kMaxCtas, 4]
    uint32_t* __restrict__ cta_seq,  // [kMaxCtas]
    int T, int H, int hc, int stride_elems,
    const float* __restrict__ d_extra_in = nullptr,
    const float* __restrict__ d_copy_pre_src = nullptr,
    float* __restrict__ d_copy_pre_dst = nullptr
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    if constexpr (kFuseHcPost) {
        if (b == 0 && d_copy_pre_src != nullptr && d_copy_pre_dst != nullptr) {
            const int n_pre = T * hc;
            for (int i = tid; i < n_pre; i += blockDim.x) {
                d_copy_pre_dst[i] = d_copy_pre_src[i];
            }
        }
    }
    // 256 floats/CTA per token -> 64 float4 vectors/token; use threads 0..63 for T=1 or all 256 across (t, d4)
    const int d0 = b * 256;
    const int n_vec4 = T * 64; // 64 float4s = 256 floats per token

    auto load_in_f4 = [&](int t, int d) -> float4 {
        const size_t off = static_cast<size_t>(t) * H + d;
        float4 v = *reinterpret_cast<const float4*>(d_in + off);
        if (d_extra_in != nullptr) {
            const float4 e = __ldcv(reinterpret_cast<const float4*>(d_extra_in + off));
            v.x += e.x; v.y += e.y; v.z += e.z; v.w += e.w;
        }
        return v;
    };

    auto store_out_f4 = [&](int t, int d, float4 acc) {
        if constexpr (kFuseHcPost) {
            float vals[4] = {acc.x, acc.y, acc.z, acc.w};
            const float* pt = d_post + static_cast<size_t>(t) * hc;
            const float* ct = d_comb + static_cast<size_t>(t) * hc * hc;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float* ht = d_h + static_cast<size_t>(t) * hc * H + d + j;
                float hv[4];
                #pragma unroll
                for (int s = 0; s < 4; ++s) hv[s] = ht[s * H];
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    float r = pt[s] * vals[j];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) r += ct[k * 4 + s] * hv[k];
                    ht[s * H] = r;
                }
            }
        } else {
            *reinterpret_cast<float4*>(d_out + static_cast<size_t>(t) * H + d) = acc;
        }
    };

    if constexpr (kArMode == 3) {
        // Asymmetric Fast-Rank 2-Shot Canonical FP32 AllReduce (100% bit-exact ((v0+v1)+v2)+v3, CUDA-Graph safe):
        // Uses 2 consecutive monotonic seq numbers (seq1, seq2) so barrier slots never collide with 1-shot calls,
        // and stores reduced float4s into the unused upper half of reducer's ring_data slot (0 extra host RAM).
        __shared__ uint32_t s_seq1;
        if (tid == 0) {
            const uint32_t prev = cta_seq[b];
            cta_seq[b] = prev + 2u;
            s_seq1 = prev + 1u;
        }
        __syncthreads();
        const uint32_t seq1  = s_seq1;
        const uint32_t seq2  = s_seq1 + 1u;
        const uint32_t slot1 = seq1 & (Dsv41Tp4Comm::kSlots - 1);
        const uint32_t slot2 = seq2 & (Dsv41Tp4Comm::kSlots - 1);
        const int reducer = b & 1; // Fast GPUs 0 & 1 reduce 10 CTAs each (even -> GPU0, odd -> GPU1)

        float4* my_slot = reinterpret_cast<float4*>(ring_data + (static_cast<size_t>(slot1) * 4 + rank) * stride_elems);
        float4 own_cache[4];
        int ci = 0;
        for (int vi = tid; vi < n_vec4; vi += 256) {
            const int t = vi >> 6;
            const int d = d0 + ((vi & 63) << 2);
            const float4 v = load_in_f4(t, d);
            if (ci < 4) own_cache[ci++] = v;
            __stwt(&my_slot[t * (H >> 2) + (d >> 2)], v);
        }
        __syncthreads();

        Tp4FlagSlot* fbase1 = flags + (static_cast<size_t>(slot1) * Dsv41Tp4Comm::kMaxCtas + b) * 4;
        Tp4FlagSlot* fbase2 = flags + (static_cast<size_t>(slot2) * Dsv41Tp4Comm::kMaxCtas + b) * 4;
        if (tid == 0) {
            st_release_sys_u32(&fbase1[rank].seq, seq1);
        }

        const size_t half_off = static_cast<size_t>(stride_elems) >> 1;
        float4* sum_buf = reinterpret_cast<float4*>(
            ring_data + (static_cast<size_t>(slot1) * 4 + reducer) * stride_elems + half_off);

        if (rank == reducer) {
            if (tid == 0) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (r == rank) continue;
                    while (ld_acquire_sys_u32(&fbase1[r].seq) < seq1) {}
                }
            }
            __syncthreads();

            const float4* r0 = reinterpret_cast<const float4*>(ring_data + (static_cast<size_t>(slot1) * 4 + 0) * stride_elems);
            const float4* r1 = reinterpret_cast<const float4*>(ring_data + (static_cast<size_t>(slot1) * 4 + 1) * stride_elems);
            const float4* r2 = reinterpret_cast<const float4*>(ring_data + (static_cast<size_t>(slot1) * 4 + 2) * stride_elems);
            const float4* r3 = reinterpret_cast<const float4*>(ring_data + (static_cast<size_t>(slot1) * 4 + 3) * stride_elems);

            ci = 0;
            for (int vi = tid; vi < n_vec4; vi += 256) {
                const int t = vi >> 6;
                const int d = d0 + ((vi & 63) << 2);
                const int widx = t * (H >> 2) + (d >> 2);
                const float4 own = (ci < 4) ? own_cache[ci++] : load_in_f4(t, d);
                const float4 v0 = (rank == 0) ? own : __ldcv(&r0[widx]);
                const float4 v1 = (rank == 1) ? own : __ldcv(&r1[widx]);
                const float4 v2 = __ldcv(&r2[widx]);
                const float4 v3 = __ldcv(&r3[widx]);
                const float4 acc = make_float4(((v0.x + v1.x) + v2.x) + v3.x,
                                               ((v0.y + v1.y) + v2.y) + v3.y,
                                               ((v0.z + v1.z) + v2.z) + v3.z,
                                               ((v0.w + v1.w) + v2.w) + v3.w);
                __stwt(&sum_buf[widx], acc);
                store_out_f4(t, d, acc);
            }
            __syncthreads();
            if (tid == 0) {
                st_release_sys_u32(&fbase2[reducer].seq, seq2);
            }
        } else {
            if (tid == 0) {
                while (ld_acquire_sys_u32(&fbase2[reducer].seq) < seq2) {}
            }
            __syncthreads();
            for (int vi = tid; vi < n_vec4; vi += 256) {
                const int t = vi >> 6;
                const int d = d0 + ((vi & 63) << 2);
                const int widx = t * (H >> 2) + (d >> 2);
                const float4 acc = __ldcv(&sum_buf[widx]);
                store_out_f4(t, d, acc);
            }
        }
        return;
    }

    const uint32_t seq = tp4_cta_begin<Dsv41Tp4Comm::kSlots, Dsv41Tp4Comm::kMaxCtas>(cta_seq, b);
    const uint32_t slot = seq & (Dsv41Tp4Comm::kSlots - 1);

    if constexpr (kArMode == 2) {
        const size_t q_stride_u2 = static_cast<size_t>(stride_elems) >> 1;
        const size_t sc_off_f = static_cast<size_t>(stride_elems) - static_cast<size_t>(Dsv41Tp4Comm::kMaxTokensFast) * (H >> 5);
        float* my_base = ring_data + (static_cast<size_t>(slot) * 4 + rank) * stride_elems;
        uint2* my_q = reinterpret_cast<uint2*>(my_base);
        float* my_s = my_base + sc_off_f;
        uint2 own_q[4];
        float own_s[4];
        int ci = 0;
        for (int vi = tid; vi < n_vec4; vi += 256) {
            const int t = vi >> 6;
            const int d = d0 + ((vi & 63) << 2);
            const float4 v = load_in_f4(t, d);
            float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            // 8 consecutive threads = 32 consecutive floats = 1 block (n_vec4 is always a multiple of 64 -> warp-convergent)
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
            const float sc = (am > 1e-30f) ? (am * (1.0f / 32767.0f)) : 0.0f;
            const float inv_sc = (am > 1e-30f) ? (32767.0f / am) : 0.0f;
            auto q16 = [&](float x) -> uint16_t {
                int qi = __float2int_rn(fmaxf(-32767.0f, fminf(32767.0f, x * inv_sc)));
                return static_cast<uint16_t>(static_cast<int16_t>(qi));
            };
            const uint2 pk = make_uint2(
                static_cast<uint32_t>(q16(v.x)) | (static_cast<uint32_t>(q16(v.y)) << 16),
                static_cast<uint32_t>(q16(v.z)) | (static_cast<uint32_t>(q16(v.w)) << 16));
            if (ci < 4) { own_q[ci] = pk; own_s[ci] = sc; ++ci; }
            __stwt(&my_q[t * (H >> 2) + (d >> 2)], pk);
            if ((tid & 7) == 0) st_wt_f32(&my_s[t * (H >> 5) + (d >> 5)], sc);
        }
        tp4_cta_barrier<Dsv41Tp4Comm::kSlots, Dsv41Tp4Comm::kMaxCtas>(flags, rank, b, seq, slot);
        const float* rb0 = ring_data + (static_cast<size_t>(slot) * 4 + 0) * stride_elems;
        const float* rb1 = ring_data + (static_cast<size_t>(slot) * 4 + 1) * stride_elems;
        const float* rb2 = ring_data + (static_cast<size_t>(slot) * 4 + 2) * stride_elems;
        const float* rb3 = ring_data + (static_cast<size_t>(slot) * 4 + 3) * stride_elems;
        const uint2* rq0 = reinterpret_cast<const uint2*>(rb0); const float* rs0 = rb0 + sc_off_f;
        const uint2* rq1 = reinterpret_cast<const uint2*>(rb1); const float* rs1 = rb1 + sc_off_f;
        const uint2* rq2 = reinterpret_cast<const uint2*>(rb2); const float* rs2 = rb2 + sc_off_f;
        const uint2* rq3 = reinterpret_cast<const uint2*>(rb3); const float* rs3 = rb3 + sc_off_f;
        auto dq4 = [](uint2 u, float s) -> float4 {
            return make_float4(
                static_cast<float>(static_cast<int16_t>(u.x & 0xFFFFu)) * s,
                static_cast<float>(static_cast<int16_t>(u.x >> 16)) * s,
                static_cast<float>(static_cast<int16_t>(u.y & 0xFFFFu)) * s,
                static_cast<float>(static_cast<int16_t>(u.y >> 16)) * s);
        };
        (void)q_stride_u2;
        ci = 0;
        for (int vi = tid; vi < n_vec4; vi += 256) {
            const int t = vi >> 6;
            const int d = d0 + ((vi & 63) << 2);
            const int widx = t * (H >> 2) + (d >> 2);
            const int sidx = t * (H >> 5) + (d >> 5);
            uint2 oq; float os;
            if (ci < 4) { oq = own_q[ci]; os = own_s[ci]; ++ci; }
            else { oq = __ldcv(&my_q[widx]); os = ld_cv_f32(&my_s[sidx]); }
            const float4 own = dq4(oq, os);
            const int lead = tid & ~7;
            const bool is_lead = (tid & 7) == 0;
            const float s0 = __shfl_sync(0xFFFFFFFFu, (is_lead && rank != 0) ? ld_cv_f32(&rs0[sidx]) : 0.0f, lead);
            const float s1 = __shfl_sync(0xFFFFFFFFu, (is_lead && rank != 1) ? ld_cv_f32(&rs1[sidx]) : 0.0f, lead);
            const float s2 = __shfl_sync(0xFFFFFFFFu, (is_lead && rank != 2) ? ld_cv_f32(&rs2[sidx]) : 0.0f, lead);
            const float s3 = __shfl_sync(0xFFFFFFFFu, (is_lead && rank != 3) ? ld_cv_f32(&rs3[sidx]) : 0.0f, lead);
            const float4 v0 = (rank == 0) ? own : dq4(__ldcv(&rq0[widx]), s0);
            const float4 v1 = (rank == 1) ? own : dq4(__ldcv(&rq1[widx]), s1);
            const float4 v2 = (rank == 2) ? own : dq4(__ldcv(&rq2[widx]), s2);
            const float4 v3 = (rank == 3) ? own : dq4(__ldcv(&rq3[widx]), s3);
            const float4 acc = make_float4(((v0.x + v1.x) + v2.x) + v3.x,
                                           ((v0.y + v1.y) + v2.y) + v3.y,
                                           ((v0.z + v1.z) + v2.z) + v3.z,
                                           ((v0.w + v1.w) + v2.w) + v3.w);
            if constexpr (kFuseHcPost) {
                float vals[4] = {acc.x, acc.y, acc.z, acc.w};
                const float* pt = d_post + static_cast<size_t>(t) * hc;
                const float* ct = d_comb + static_cast<size_t>(t) * hc * hc;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float* ht = d_h + static_cast<size_t>(t) * hc * H + d + j;
                    float hv[4];
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) hv[s] = ht[s * H];
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        float r = pt[s] * vals[j];
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) r += ct[k * 4 + s] * hv[k];
                        ht[s * H] = r;
                    }
                }
            } else {
                *reinterpret_cast<float4*>(d_out + static_cast<size_t>(t) * H + d) = acc;
            }
        }
    } else if constexpr (kArMode == 1) {
        // Pack 4 floats -> uint2 (4 x __nv_bfloat16 = 8 bytes) in 1 coalesced 64-bit write/read
        const int p_stride = stride_elems / 2; // uint32 count
        uint2* my_slot = reinterpret_cast<uint2*>(reinterpret_cast<uint32_t*>(ring_data) + (static_cast<size_t>(slot) * 4 + rank) * p_stride);
        float4 own_cache[4]; // T <= 16 -> max 16*64/256 = 4 iterations/thread!
        int ci = 0;
        for (int vi = tid; vi < n_vec4; vi += 256) {
            const int t = vi >> 6;
            const int d = d0 + ((vi & 63) << 2);
            float4 v = load_in_f4(t, d);
            if (ci < 4) own_cache[ci++] = v;
            uint32_t lo = (__bfloat16_as_ushort(__float2bfloat16(v.x))) |
                          (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(v.y))) << 16);
            uint32_t hi = (__bfloat16_as_ushort(__float2bfloat16(v.z))) |
                          (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(v.w))) << 16);
            __stwt(&my_slot[t * (H >> 2) + (d >> 2)], make_uint2(lo, hi));
        }

        tp4_cta_barrier<Dsv41Tp4Comm::kSlots, Dsv41Tp4Comm::kMaxCtas>(flags, rank, b, seq, slot);

        const uint2* r0 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint32_t*>(ring_data) + (static_cast<size_t>(slot) * 4 + 0) * p_stride);
        const uint2* r1 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint32_t*>(ring_data) + (static_cast<size_t>(slot) * 4 + 1) * p_stride);
        const uint2* r2 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint32_t*>(ring_data) + (static_cast<size_t>(slot) * 4 + 2) * p_stride);
        const uint2* r3 = reinterpret_cast<const uint2*>(reinterpret_cast<const uint32_t*>(ring_data) + (static_cast<size_t>(slot) * 4 + 3) * p_stride);

        auto u2_to_f4 = [](uint2 u) {
            return make_float4(
                __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(u.x & 0xFFFFu))),
                __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(u.x >> 16))),
                __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(u.y & 0xFFFFu))),
                __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(u.y >> 16)))
            );
        };
        auto f4_round_bf16 = [](float4 v) {
            return make_float4(
                __bfloat162float(__float2bfloat16(v.x)),
                __bfloat162float(__float2bfloat16(v.y)),
                __bfloat162float(__float2bfloat16(v.z)),
                __bfloat162float(__float2bfloat16(v.w))
            );
        };

        ci = 0;
        for (int vi = tid; vi < n_vec4; vi += 256) {
            const int t = vi >> 6;
            const int d = d0 + ((vi & 63) << 2);
            const int widx = t * (H >> 2) + (d >> 2);
            const float4 own = f4_round_bf16((ci < 4) ? own_cache[ci++] : load_in_f4(t, d));
            const float4 v0 = (rank == 0) ? own : u2_to_f4(__ldcv(&r0[widx]));
            const float4 v1 = (rank == 1) ? own : u2_to_f4(__ldcv(&r1[widx]));
            const float4 v2 = (rank == 2) ? own : u2_to_f4(__ldcv(&r2[widx]));
            const float4 v3 = (rank == 3) ? own : u2_to_f4(__ldcv(&r3[widx]));
            float4 acc = make_float4(((v0.x + v1.x) + v2.x) + v3.x,
                                     ((v0.y + v1.y) + v2.y) + v3.y,
                                     ((v0.z + v1.z) + v2.z) + v3.z,
                                     ((v0.w + v1.w) + v2.w) + v3.w);
            if constexpr (kFuseHcPost) {
                float vals[4] = {acc.x, acc.y, acc.z, acc.w};
                const float* pt = d_post + static_cast<size_t>(t) * hc;
                const float* ct = d_comb + static_cast<size_t>(t) * hc * hc;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float* ht = d_h + static_cast<size_t>(t) * hc * H + d + j;
                    float hv[4];
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) hv[s] = ht[s * H];
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        float r = pt[s] * vals[j];
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) r += ct[k * 4 + s] * hv[k];
                        ht[s * H] = r;
                    }
                }
            } else {
                *reinterpret_cast<float4*>(d_out + static_cast<size_t>(t) * H + d) = acc;
            }
        }
    } else {
        float4* my_slot = reinterpret_cast<float4*>(ring_data + (static_cast<size_t>(slot) * 4 + rank) * stride_elems);
        float4 own_cache[4];
        int ci = 0;
        for (int vi = tid; vi < n_vec4; vi += 256) {
            const int t = vi >> 6;
            const int d = d0 + ((vi & 63) << 2);
            float4 v = load_in_f4(t, d);
            if (ci < 4) own_cache[ci++] = v;
            __stwt(&my_slot[t * (H >> 2) + (d >> 2)], v);
        }

        tp4_cta_barrier<Dsv41Tp4Comm::kSlots, Dsv41Tp4Comm::kMaxCtas>(flags, rank, b, seq, slot);

        const float4* r0 = reinterpret_cast<const float4*>(ring_data + (static_cast<size_t>(slot) * 4 + 0) * stride_elems);
        const float4* r1 = reinterpret_cast<const float4*>(ring_data + (static_cast<size_t>(slot) * 4 + 1) * stride_elems);
        const float4* r2 = reinterpret_cast<const float4*>(ring_data + (static_cast<size_t>(slot) * 4 + 2) * stride_elems);
        const float4* r3 = reinterpret_cast<const float4*>(ring_data + (static_cast<size_t>(slot) * 4 + 3) * stride_elems);

        ci = 0;
        for (int vi = tid; vi < n_vec4; vi += 256) {
            const int t = vi >> 6;
            const int d = d0 + ((vi & 63) << 2);
            const int widx = t * (H >> 2) + (d >> 2);
            const float4 own = (ci < 4) ? own_cache[ci++] : load_in_f4(t, d);
            const float4 v0 = (rank == 0) ? own : __ldcv(&r0[widx]);
            const float4 v1 = (rank == 1) ? own : __ldcv(&r1[widx]);
            const float4 v2 = (rank == 2) ? own : __ldcv(&r2[widx]);
            const float4 v3 = (rank == 3) ? own : __ldcv(&r3[widx]);
            float4 acc = make_float4(((v0.x + v1.x) + v2.x) + v3.x,
                                     ((v0.y + v1.y) + v2.y) + v3.y,
                                     ((v0.z + v1.z) + v2.z) + v3.z,
                                     ((v0.w + v1.w) + v2.w) + v3.w);
            store_out_f4(t, d, acc);
        }
    }
}

__global__ void k_dsv41_tp4_broadcast(
    int rank, int src_rank,
    const float* __restrict__ d_src,
    float* __restrict__ d_dst,
    float* __restrict__ ring_data,
    Tp4FlagSlot* __restrict__ flags,
    uint32_t* __restrict__ cta_seq,
    int n_floats, int stride_elems
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int total_threads = gridDim.x * blockDim.x;
    const int gid = b * blockDim.x + tid;

    const uint32_t seq = tp4_cta_begin<Dsv41Tp4Comm::kSlots, Dsv41Tp4Comm::kMaxCtas>(cta_seq, b);
    const uint32_t slot = seq & (Dsv41Tp4Comm::kSlots - 1);
    float* s_buf = ring_data + (static_cast<size_t>(slot) * 4 + src_rank) * stride_elems;
    const bool vec4_ok = ((n_floats & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(d_src) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(d_dst) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(s_buf) & 15u) == 0u);

    if (vec4_ok) {
        const int n4 = n_floats >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(d_src);
        float4* dst4 = reinterpret_cast<float4*>(d_dst);
        float4* sb4  = reinterpret_cast<float4*>(s_buf);
        if (rank == src_rank) {
            for (int i = gid; i < n4; i += total_threads) {
                __stwt(&sb4[i], src4[i]);
            }
        }
        tp4_cta_barrier<Dsv41Tp4Comm::kSlots, Dsv41Tp4Comm::kMaxCtas>(flags, rank, b, seq, slot);
        if (rank != src_rank) {
            for (int i = gid; i < n4; i += total_threads) {
                dst4[i] = __ldcv(&sb4[i]);
            }
        } else if (d_dst != d_src) {
            for (int i = gid; i < n4; i += total_threads) {
                dst4[i] = src4[i];
            }
        }
        return;
    }

    if (rank == src_rank) {
        for (int i = gid; i < n_floats; i += total_threads) {
            st_wt_f32(&s_buf[i], d_src[i]);
        }
    }

    tp4_cta_barrier<Dsv41Tp4Comm::kSlots, Dsv41Tp4Comm::kMaxCtas>(flags, rank, b, seq, slot);

    if (rank != src_rank) {
        for (int i = gid; i < n_floats; i += total_threads) {
            d_dst[i] = ld_cv_f32(&s_buf[i]);
        }
    } else if (d_dst != d_src) {
        for (int i = gid; i < n_floats; i += total_threads) {
            d_dst[i] = d_src[i];
        }
    }
}

__global__ void k_dsv41_tp4_allgather_fast(
    int rank,
    const float* __restrict__ d_src,
    float* __restrict__ d_dst,
    float* __restrict__ ring_data,
    Tp4FlagSlot* __restrict__ flags,
    uint32_t* __restrict__ cta_seq,
    int n_per_rank, int stride_elems
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int total_threads = gridDim.x * blockDim.x;
    const int gid = b * blockDim.x + tid;

    const uint32_t seq = tp4_cta_begin<Dsv41Tp4Comm::kSlots, Dsv41Tp4Comm::kMaxCtas>(cta_seq, b);
    const uint32_t slot = seq & (Dsv41Tp4Comm::kSlots - 1);
    float* my_buf = ring_data + (static_cast<size_t>(slot) * 4 + rank) * stride_elems;
    for (int i = gid; i < n_per_rank; i += total_threads) {
        st_wt_f32(&my_buf[i], d_src[i]);
    }
    tp4_cta_barrier<Dsv41Tp4Comm::kSlots, Dsv41Tp4Comm::kMaxCtas>(flags, rank, b, seq, slot);
    #pragma unroll
    for (int sr = 0; sr < 4; ++sr) {
        float* dst_r = d_dst + static_cast<size_t>(sr) * n_per_rank;
        if (sr == rank) {
            if (dst_r != d_src) {
                for (int i = gid; i < n_per_rank; i += total_threads) dst_r[i] = d_src[i];
            }
        } else {
            const float* s_buf = ring_data + (static_cast<size_t>(slot) * 4 + sr) * stride_elems;
            for (int i = gid; i < n_per_rank; i += total_threads) dst_r[i] = ld_cv_f32(&s_buf[i]);
        }
    }
}

struct Tp4ArgmaxPair {
    float val;
    int32_t gid;
};

__global__ void k_dsv41_tp4_local_argmax(
    int rank, const float* __restrict__ d_logits, int T, int local_vocab, int vocab_offset,
    Tp4ArgmaxPair* __restrict__ shared_pairs, // [kSlots, 4, kMaxArgmaxTokens]
    Tp4FlagSlot* __restrict__ flags,
    uint32_t* __restrict__ cta_seq,
    int32_t* __restrict__ d_out_gid,
    float* __restrict__ d_out_val
) {
    // 1 CTA of 256 threads per call (b = 0..kMaxCtas-1 must all increment cta_seq to stay in sync!)
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const uint32_t seq = tp4_cta_begin<Dsv41Tp4Comm::kSlots, Dsv41Tp4Comm::kMaxCtas>(cta_seq, b);
    const uint32_t slot = seq & (Dsv41Tp4Comm::kSlots - 1);

    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];

    for (int t = b; t < T; t += Dsv41Tp4Comm::kMaxCtas) {
        const float* row = d_logits + static_cast<size_t>(t) * local_vocab;
        float bv = -1e38f;
        int32_t bi = 0;
        for (int i = tid; i < local_vocab; i += 256) {
            const float v = row[i];
            if (v > bv) { bv = v; bi = i; }
        }
        s_v[tid] = bv;
        s_i[tid] = bi + vocab_offset;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st) {
                if (s_v[tid + st] > s_v[tid] ||
                    (s_v[tid + st] == s_v[tid] && s_i[tid + st] < s_i[tid])) {
                    s_v[tid] = s_v[tid + st];
                    s_i[tid] = s_i[tid + st];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            Tp4ArgmaxPair* dst = shared_pairs + (static_cast<size_t>(slot) * 4 + rank) * Dsv41Tp4Comm::kMaxArgmaxTokens + t;
            st_wt_f32(&dst->val, s_v[0]);
            __stwt(&dst->gid, s_i[0]);
        }
        __syncthreads();
    }

    tp4_cta_barrier<Dsv41Tp4Comm::kSlots, Dsv41Tp4Comm::kMaxCtas>(flags, rank, b, seq, slot);

    if (tid == 0) {
        for (int t = b; t < T; t += Dsv41Tp4Comm::kMaxCtas) {
            float best_v = -1e38f;
            int32_t best_g = 0;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const Tp4ArgmaxPair* p = shared_pairs + (static_cast<size_t>(slot) * 4 + r) * Dsv41Tp4Comm::kMaxArgmaxTokens + t;
                const float v = ld_cv_f32(&p->val);
                const int32_t g = __ldcv(&p->gid);
                if (v > best_v || (v == best_v && g < best_g)) { best_v = v; best_g = g; }
            }
            if (d_out_gid) d_out_gid[t] = best_g;
            if (d_out_val) d_out_val[t] = best_v;
        }
    }
}

struct Tp4Top2Pair {
    float v1;
    int32_t g1;
    float v2;
    int32_t g2;
};

__device__ __forceinline__ void tp4_top2_insert(float& v1, int32_t& g1, float& v2, int32_t& g2, float v, int32_t g) {
    if (v > v1 || (v == v1 && g < g1)) {
        if (g != g1) { v2 = v1; g2 = g1; }
        v1 = v; g1 = g;
    } else if (g != g1 && (v > v2 || (v == v2 && g < g2))) {
        v2 = v; g2 = g;
    }
}

// Stage 1 (dim3(64, B_rows) x 256 threads): 100%-coalesced warp/half-warp-per-row fused Markov dot
// (MR=256: 8 warps/CTA x 32 lanes = 512 B/load; MR=128: 16 half-warps/CTA x 16 lanes = 256 B/load)
// + strided base_logits add + block top-1 (or top-2) argmax!
template <int MR, bool WANT_TOP2>
__global__ void k_dsv41_tp4_markov_block_argmax(
    const half* __restrict__ w2,       // [local_vocab, MR] row-major F16
    const half* __restrict__ m1,       // [B_rows, MR] F16
    const float* __restrict__ base_lg, // [B_rows, base_row_stride] F32 (only first local_vocab used)
    int B_rows, int base_row_stride, int local_vocab, int vocab_offset,
    Tp4ArgmaxPair* __restrict__ out_pairs,   // [B_rows, gridDim.x] (when !WANT_TOP2)
    Tp4Top2Pair*   __restrict__ out_top2     // [B_rows, gridDim.x] (when WANT_TOP2)
) {
    constexpr int kVec = MR / 8;         // 16 for MR=128, 32 for MR=256 (1 uint4 per lane -> 100% coalesced!)
    constexpr int kGroups = 256 / kVec;  // 16 half-warps for MR=128, 8 warps for MR=256
    __shared__ uint4 s_m1_u4[kVec];
    const int tid = threadIdx.x;
    const int row = blockIdx.y;
    if (row >= B_rows) return;
    if (tid < kVec) {
        s_m1_u4[tid] = reinterpret_cast<const uint4*>(m1 + static_cast<size_t>(row) * MR)[tid];
    }
    __syncthreads();

    const int grp  = tid / kVec;   // 0..kGroups-1
    const int lane = tid % kVec;   // 0..kVec-1
    const uint4 x8 = s_m1_u4[lane];
    const half2* xh = reinterpret_cast<const half2*>(&x8);
    const float2 xf0 = __half22float2(xh[0]);
    const float2 xf1 = __half22float2(xh[1]);
    const float2 xf2 = __half22float2(xh[2]);
    const float2 xf3 = __half22float2(xh[3]);

    const float* base_row = base_lg + static_cast<size_t>(row) * base_row_stride;
    const int stride = gridDim.x * kGroups;
    int v = blockIdx.x * kGroups + grp;
    float bv1 = -1e38f, bv2 = -1e38f;
    int32_t bi1 = 0x7FFFFFFF, bi2 = 0x7FFFFFFF;
    for (; v < local_vocab; v += stride) {
        const uint4* wrow = reinterpret_cast<const uint4*>(w2 + static_cast<size_t>(v) * MR);
        const uint4 w8 = __ldg(wrow + lane);
        const half2* wh = reinterpret_cast<const half2*>(&w8);
        const float2 wf0 = __half22float2(wh[0]);
        const float2 wf1 = __half22float2(wh[1]);
        const float2 wf2 = __half22float2(wh[2]);
        const float2 wf3 = __half22float2(wh[3]);
        float dot = (wf0.x * xf0.x + wf0.y * xf0.y) + (wf1.x * xf1.x + wf1.y * xf1.y) +
                    (wf2.x * xf2.x + wf2.y * xf2.y) + (wf3.x * xf3.x + wf3.y * xf3.y);
        if constexpr (kVec == 32) {
            dot += __shfl_down_sync(0xFFFFFFFFu, dot, 16);
        }
        dot += __shfl_down_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_down_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_down_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_down_sync(0xFFFFFFFFu, dot, 1);
        if (lane == 0) {
            const float tot = base_row[v] + dot;
            const int32_t gid = v + vocab_offset;
            if constexpr (WANT_TOP2) {
                tp4_top2_insert(bv1, bi1, bv2, bi2, tot, gid);
            } else {
                if (tot > bv1 || (tot == bv1 && gid < bi1)) {
                    bv1 = tot;
                    bi1 = gid;
                }
            }
        }
    }

    __shared__ float s_v1[kGroups];
    __shared__ int32_t s_i1[kGroups];
    __shared__ float s_v2[kGroups];
    __shared__ int32_t s_i2[kGroups];
    if (lane == 0) {
        s_v1[grp] = bv1;
        s_i1[grp] = bi1;
        if constexpr (WANT_TOP2) {
            s_v2[grp] = bv2;
            s_i2[grp] = bi2;
        }
    }
    __syncthreads();
    for (int st = kGroups >> 1; st > 0; st >>= 1) {
        if (tid < st) {
            if constexpr (WANT_TOP2) {
                float tv1 = s_v1[tid], tv2 = s_v2[tid];
                int32_t ti1 = s_i1[tid], ti2 = s_i2[tid];
                tp4_top2_insert(tv1, ti1, tv2, ti2, s_v1[tid + st], s_i1[tid + st]);
                tp4_top2_insert(tv1, ti1, tv2, ti2, s_v2[tid + st], s_i2[tid + st]);
                s_v1[tid] = tv1; s_i1[tid] = ti1;
                s_v2[tid] = tv2; s_i2[tid] = ti2;
            } else {
                if (s_v1[tid + st] > s_v1[tid] || (s_v1[tid + st] == s_v1[tid] && s_i1[tid + st] < s_i1[tid])) {
                    s_v1[tid] = s_v1[tid + st];
                    s_i1[tid] = s_i1[tid + st];
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        const size_t idx = static_cast<size_t>(row) * gridDim.x + blockIdx.x;
        if constexpr (WANT_TOP2) {
            out_top2[idx] = {s_v1[0], s_i1[0], s_v2[0], s_i2[0]};
        } else {
            out_pairs[idx].val = s_v1[0];
            out_pairs[idx].gid = s_i1[0];
        }
    }
}

// Stage 2 (kMaxCtas=20 CTAs so cta_seq stays in sync): reduces `n_pairs` per row for B_rows, exchanges across TP4 barrier.
template <bool WANT_TOP2>
__global__ void k_dsv41_tp4_reduce_pairs_argmax(
    int rank,
    const Tp4ArgmaxPair* __restrict__ in_pairs,
    const Tp4Top2Pair*   __restrict__ in_top2,
    int B_rows, int n_pairs,
    Tp4ArgmaxPair* __restrict__ shared_pairs,
    Tp4FlagSlot* __restrict__ flags,
    uint32_t* __restrict__ cta_seq,
    int32_t* __restrict__ d_out_gid,
    float* __restrict__ d_out_val,
    int32_t* __restrict__ d_out_gid2
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const uint32_t seq = tp4_cta_begin<Dsv41Tp4Comm::kSlots, Dsv41Tp4Comm::kMaxCtas>(cta_seq, b);
    const uint32_t slot = seq & (Dsv41Tp4Comm::kSlots - 1);

    __shared__ float s_v1[256];
    __shared__ int32_t s_i1[256];
    __shared__ float s_v2[256];
    __shared__ int32_t s_i2[256];

    for (int row = b; row < B_rows; row += Dsv41Tp4Comm::kMaxCtas) {
        float bv1 = -1e38f, bv2 = -1e38f;
        int32_t bi1 = 0x7FFFFFFF, bi2 = 0x7FFFFFFF;
        if constexpr (WANT_TOP2) {
            const Tp4Top2Pair* rp = in_top2 + static_cast<size_t>(row) * n_pairs;
            for (int i = tid; i < n_pairs; i += blockDim.x) {
                tp4_top2_insert(bv1, bi1, bv2, bi2, rp[i].v1, rp[i].g1);
                tp4_top2_insert(bv1, bi1, bv2, bi2, rp[i].v2, rp[i].g2);
            }
            s_v1[tid] = bv1; s_i1[tid] = bi1;
            s_v2[tid] = bv2; s_i2[tid] = bi2;
            __syncthreads();
            for (int st = 128; st > 0; st >>= 1) {
                if (tid < st) {
                    float tv1 = s_v1[tid], tv2 = s_v2[tid];
                    int32_t ti1 = s_i1[tid], ti2 = s_i2[tid];
                    tp4_top2_insert(tv1, ti1, tv2, ti2, s_v1[tid + st], s_i1[tid + st]);
                    tp4_top2_insert(tv1, ti1, tv2, ti2, s_v2[tid + st], s_i2[tid + st]);
                    s_v1[tid] = tv1; s_i1[tid] = ti1;
                    s_v2[tid] = tv2; s_i2[tid] = ti2;
                }
                __syncthreads();
            }
            if (tid == 0) {
                Tp4ArgmaxPair* dst = shared_pairs + (static_cast<size_t>(slot) * 4 + rank) * Dsv41Tp4Comm::kMaxArgmaxTokens + row * 2;
                st_wt_f32(&dst[0].val, s_v1[0]); __stwt(&dst[0].gid, s_i1[0]);
                st_wt_f32(&dst[1].val, s_v2[0]); __stwt(&dst[1].gid, s_i2[0]);
            }
        } else {
            const Tp4ArgmaxPair* rp = in_pairs + static_cast<size_t>(row) * n_pairs;
            for (int i = tid; i < n_pairs; i += blockDim.x) {
                const float v = rp[i].val;
                const int32_t g = rp[i].gid;
                if (v > bv1 || (v == bv1 && g < bi1)) { bv1 = v; bi1 = g; }
            }
            s_v1[tid] = bv1;
            s_i1[tid] = bi1;
            __syncthreads();
            for (int st = 128; st > 0; st >>= 1) {
                if (tid < st) {
                    if (s_v1[tid + st] > s_v1[tid] || (s_v1[tid + st] == s_v1[tid] && s_i1[tid + st] < s_i1[tid])) {
                        s_v1[tid] = s_v1[tid + st];
                        s_i1[tid] = s_i1[tid + st];
                    }
                }
                __syncthreads();
            }
            if (tid == 0) {
                Tp4ArgmaxPair* dst = shared_pairs + (static_cast<size_t>(slot) * 4 + rank) * Dsv41Tp4Comm::kMaxArgmaxTokens + row;
                st_wt_f32(&dst->val, s_v1[0]);
                __stwt(&dst->gid, s_i1[0]);
            }
        }
        __syncthreads();
    }

    tp4_cta_barrier<Dsv41Tp4Comm::kSlots, Dsv41Tp4Comm::kMaxCtas>(flags, rank, b, seq, slot);

    if (tid == 0) {
        for (int row = b; row < B_rows; row += Dsv41Tp4Comm::kMaxCtas) {
            if constexpr (WANT_TOP2) {
                float best_v1 = -1e38f, best_v2 = -1e38f;
                int32_t best_g1 = 0x7FFFFFFF, best_g2 = 0x7FFFFFFF;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const Tp4ArgmaxPair* p = shared_pairs + (static_cast<size_t>(slot) * 4 + r) * Dsv41Tp4Comm::kMaxArgmaxTokens + row * 2;
                    tp4_top2_insert(best_v1, best_g1, best_v2, best_g2, ld_cv_f32(&p[0].val), __ldcv(&p[0].gid));
                    tp4_top2_insert(best_v1, best_g1, best_v2, best_g2, ld_cv_f32(&p[1].val), __ldcv(&p[1].gid));
                }
                if (d_out_gid)  d_out_gid[row]  = best_g1;
                if (d_out_val)  d_out_val[row]  = best_v1;
                if (d_out_gid2) d_out_gid2[row] = best_g2;
            } else {
                float best_v = -1e38f;
                int32_t best_g = 0;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const Tp4ArgmaxPair* p = shared_pairs + (static_cast<size_t>(slot) * 4 + r) * Dsv41Tp4Comm::kMaxArgmaxTokens + row;
                    const float v = ld_cv_f32(&p->val);
                    const int32_t g = __ldcv(&p->gid);
                    if (v > best_v || (v == best_v && g < best_g)) { best_v = v; best_g = g; }
                }
                if (d_out_gid) d_out_gid[row] = best_g;
                if (d_out_val) d_out_val[row] = best_v;
            }
        }
    }
}

__global__ void k_tp4_pack_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void k_tp4_unpack_bf16_to_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

static inline float cpu_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t cpu_f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

} // namespace

void Dsv41Tp4Comm::init(const int gpu_ids[kRanks], int /*max_chunk_tokens*/) {
    release();
    for (int r = 0; r < kRanks; ++r) gpus_[r] = gpu_ids[r];

    const size_t flags_b = static_cast<size_t>(kSlots) * kMaxCtas * kRanks * sizeof(Tp4FlagSlot);
    const size_t fast_stride = static_cast<size_t>(kMaxTokensFast) * 4 * kHidden; // allows broadcast of [T<=16, hc=4, H]
    const size_t data_b = static_cast<size_t>(kSlots) * kRanks * fast_stride * sizeof(float);
    const size_t large_stride = static_cast<size_t>(large_tile_t_) * kHidden;
    const size_t large_data_b = static_cast<size_t>(kSlots) * kRanks * large_stride * sizeof(float);
    const size_t argmax_b = static_cast<size_t>(kSlots) * kRanks * kMaxArgmaxTokens * sizeof(Tp4ArgmaxPair);

    off_flags_ = 0;
    off_data_ = align_up(off_flags_ + flags_b, 4096);
    off_large_flags_ = align_up(off_data_ + data_b, 4096);
    off_large_data_ = align_up(off_large_flags_ + flags_b, 4096);
    off_argmax_ = align_up(off_large_data_ + large_data_b, 4096);
    host_bytes_ = align_up(off_argmax_ + argmax_b, 2ULL << 20);

    // Prefer 2MB HugePages mapped across all 4 GPUs (portable + mapped)
    void* p = mmap(nullptr, host_bytes_, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_POPULATE, -1, 0);
    if (p != MAP_FAILED) {
        std::memset(p, 0, host_bytes_);
        cudaError_t err = cudaHostRegister(p, host_bytes_, cudaHostRegisterPortable | cudaHostRegisterMapped);
        if (err == cudaSuccess) {
            h_base_ = p;
            hugetlb_ = true;
        } else {
            munmap(p, host_bytes_);
        }
    }
    if (!h_base_) {
        HF_CUDA_CHECK(cudaHostAlloc(&h_base_, host_bytes_, cudaHostAllocPortable | cudaHostAllocMapped));
        std::memset(h_base_, 0, host_bytes_);
        hugetlb_ = false;
    }

    for (int r = 0; r < kRanks; ++r) {
        HF_CUDA_CHECK(cudaSetDevice(gpus_[r]));
        HF_CUDA_CHECK(cudaHostGetDevicePointer(&d_base_[r], h_base_, 0));
        HF_CUDA_CHECK(cudaMalloc(&d_cta_seq_[r], static_cast<size_t>(kMaxCtas) * sizeof(uint32_t)));
        HF_CUDA_CHECK(cudaMemset(d_cta_seq_[r], 0, static_cast<size_t>(kMaxCtas) * sizeof(uint32_t)));
    }
    const char* bf_env = std::getenv("NEFON_DSV41_AR_BF16");
    ar_bf16_ = (bf_env != nullptr && bf_env[0] == '1');
    const char* lbf_env = std::getenv("NEFON_DSV41_AR_LARGE_BF16");
    ar_large_bf16_ = (lbf_env != nullptr && lbf_env[0] == '1');
    const char* i16 = std::getenv("NEFON_DSV41_AR_INT16");
    ar_int16_ = (i16 && i16[0] == '1');
    ar_2shot_min_t_ = 4;
    if (const char* e2s = std::getenv("NEFON_DSV41_AR_2SHOT_MIN_T"); e2s && e2s[0]) {
        ar_2shot_min_t_ = std::max(0, std::atoi(e2s));
    } else if (const char* e2b = std::getenv("NEFON_DSV41_AR_2SHOT"); e2b && e2b[0] == '0') {
        ar_2shot_min_t_ = 0;
    }
    init_ = true;
}

void Dsv41Tp4Comm::release() {
    if (!init_) return;
    for (int r = 0; r < kRanks; ++r) {
        cudaSetDevice(gpus_[r]);
        if (d_cta_seq_[r]) { cudaFree(d_cta_seq_[r]); d_cta_seq_[r] = nullptr; }
        d_base_[r] = nullptr;
    }
    if (h_base_) {
        if (hugetlb_) {
            cudaHostUnregister(h_base_);
            munmap(h_base_, host_bytes_);
        } else {
            cudaFreeHost(h_base_);
        }
        h_base_ = nullptr;
    }
    host_bytes_ = 0;
    hugetlb_ = false;
    init_ = false;
}

void Dsv41Tp4Comm::allreduce_f32(int rank, const float* d_in, float* d_out, int T, cudaStream_t stream,
                                 const float* d_extra_in) {
    if (T <= 0) return;
    if (T > kMaxTokensFast) {
        allreduce_large_f32(rank, d_in, d_out, T, stream);
        return;
    }
    uint8_t* base = static_cast<uint8_t*>(d_base_[rank]);
    auto* flags = reinterpret_cast<Tp4FlagSlot*>(base + off_flags_);
    auto* data  = reinterpret_cast<float*>(base + off_data_);
    const int stride = kMaxTokensFast * 4 * kHidden;
    const bool use_2shot = (!ar_bf16_ && !ar_int16_ && ar_2shot_min_t_ > 0 && T >= ar_2shot_min_t_ &&
                            static_cast<size_t>(T) * kHidden <= static_cast<size_t>(stride) / 2);
    if (ar_bf16_) k_dsv41_tp4_allreduce<false, 1><<<kMaxCtas, 256, 0, stream>>>(rank, d_in, d_out, nullptr, nullptr, nullptr, data, flags, d_cta_seq_[rank], T, kHidden, 4, stride, d_extra_in);
    else if (ar_int16_) k_dsv41_tp4_allreduce<false, 2><<<kMaxCtas, 256, 0, stream>>>(rank, d_in, d_out, nullptr, nullptr, nullptr, data, flags, d_cta_seq_[rank], T, kHidden, 4, stride, d_extra_in);
    else if (use_2shot) k_dsv41_tp4_allreduce<false, 3><<<kMaxCtas, 256, 0, stream>>>(rank, d_in, d_out, nullptr, nullptr, nullptr, data, flags, d_cta_seq_[rank], T, kHidden, 4, stride, d_extra_in);
    else k_dsv41_tp4_allreduce<false, 0><<<kMaxCtas, 256, 0, stream>>>(
        rank, d_in, d_out, nullptr, nullptr, nullptr, data, flags, d_cta_seq_[rank], T, kHidden, 4, stride, d_extra_in);
}

void Dsv41Tp4Comm::allreduce_hc_post_f32(
    int rank, const float* d_in, float* d_h,
    const float* d_post, const float* d_comb,
    int T, int hc, cudaStream_t stream,
    const float* d_extra_in,
    const float* d_copy_pre_src,
    float* d_copy_pre_dst
) {
    if (T <= 0) return;
    uint8_t* base = static_cast<uint8_t*>(d_base_[rank]);
    auto* flags = reinterpret_cast<Tp4FlagSlot*>(base + off_flags_);
    auto* data  = reinterpret_cast<float*>(base + off_data_);
    const int stride = kMaxTokensFast * 4 * kHidden;
    for (int t0 = 0; t0 < T; t0 += kMaxTokensFast) {
        const int tb = std::min(kMaxTokensFast, T - t0);
        const float* ext_sub = d_extra_in ? (d_extra_in + static_cast<size_t>(t0) * kHidden) : nullptr;
        const float* cps_sub = d_copy_pre_src ? (d_copy_pre_src + static_cast<size_t>(t0) * hc) : nullptr;
        float*       cpd_sub = d_copy_pre_dst ? (d_copy_pre_dst + static_cast<size_t>(t0) * hc) : nullptr;
        const bool use_2shot = (!ar_bf16_ && !ar_int16_ && ar_2shot_min_t_ > 0 && tb >= ar_2shot_min_t_ &&
                                static_cast<size_t>(tb) * kHidden <= static_cast<size_t>(stride) / 2);
        if (ar_bf16_) k_dsv41_tp4_allreduce<true, 1><<<kMaxCtas, 256, 0, stream>>>(rank, d_in + static_cast<size_t>(t0) * kHidden, nullptr, d_h + static_cast<size_t>(t0) * hc * kHidden, d_post + static_cast<size_t>(t0) * hc, d_comb + static_cast<size_t>(t0) * hc * hc, data, flags, d_cta_seq_[rank], tb, kHidden, hc, stride, ext_sub, cps_sub, cpd_sub);
        else if (ar_int16_) k_dsv41_tp4_allreduce<true, 2><<<kMaxCtas, 256, 0, stream>>>(rank, d_in + static_cast<size_t>(t0) * kHidden, nullptr, d_h + static_cast<size_t>(t0) * hc * kHidden, d_post + static_cast<size_t>(t0) * hc, d_comb + static_cast<size_t>(t0) * hc * hc, data, flags, d_cta_seq_[rank], tb, kHidden, hc, stride, ext_sub, cps_sub, cpd_sub);
        else if (use_2shot) k_dsv41_tp4_allreduce<true, 3><<<kMaxCtas, 256, 0, stream>>>(rank, d_in + static_cast<size_t>(t0) * kHidden, nullptr, d_h + static_cast<size_t>(t0) * hc * kHidden, d_post + static_cast<size_t>(t0) * hc, d_comb + static_cast<size_t>(t0) * hc * hc, data, flags, d_cta_seq_[rank], tb, kHidden, hc, stride, ext_sub, cps_sub, cpd_sub);
        else k_dsv41_tp4_allreduce<true, 0><<<kMaxCtas, 256, 0, stream>>>(
            rank,
            d_in + static_cast<size_t>(t0) * kHidden,
            nullptr,
            d_h + static_cast<size_t>(t0) * hc * kHidden,
            d_post + static_cast<size_t>(t0) * hc,
            d_comb + static_cast<size_t>(t0) * hc * hc,
            data, flags, d_cta_seq_[rank], tb, kHidden, hc, stride, ext_sub, cps_sub, cpd_sub);
    }
}

void Dsv41Tp4Comm::allreduce_large_f32(int rank, const float* d_in, float* d_out, int T, cudaStream_t stream) {
    uint8_t* base = static_cast<uint8_t*>(d_base_[rank]);
    auto* flags = reinterpret_cast<Tp4FlagSlot*>(base + off_flags_);
    auto* data  = reinterpret_cast<float*>(base + off_large_data_);
    const int stride = large_tile_t_ * kHidden;
    for (int t0 = 0; t0 < T; t0 += large_tile_t_) {
        const int tb = std::min(large_tile_t_, T - t0);
        k_dsv41_tp4_allreduce<false, 0><<<kMaxCtas, 256, 0, stream>>>(
            rank,
            d_in + static_cast<size_t>(t0) * kHidden,
            d_out + static_cast<size_t>(t0) * kHidden,
            nullptr, nullptr, nullptr, data, flags, d_cta_seq_[rank], tb, kHidden, 4, stride);
    }
}

void Dsv41Tp4Comm::host_barrier() {
    const uint64_t g = bar_gen_.load(std::memory_order_relaxed);
    if (bar_cnt_.fetch_add(1, std::memory_order_acq_rel) == kRanks - 1) {
        bar_cnt_.store(0, std::memory_order_relaxed);
        bar_gen_.store(g + 1, std::memory_order_release);
    } else {
        while (bar_gen_.load(std::memory_order_acquire) == g) {
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#endif
        }
    }
}

void Dsv41Tp4Comm::allreduce_large_host_f32(
    int rank, const float* d_in, float* d_out, int T, cudaStream_t stream,
    void* d_bf16_scratch, cudaStream_t h2d_stream, const float* h_extra_cpu
) {
    if (T <= 0) return;
    if (std::getenv("NEFON_DSV41_AR_LARGE_ZC") && std::getenv("NEFON_DSV41_AR_LARGE_ZC")[0] == '1') {
        allreduce_large_f32(rank, d_in, d_out, T, stream);
        return;
    }
    const size_t large_bytes = static_cast<size_t>(kSlots) * kRanks * large_tile_t_ * kHidden * sizeof(float);
    uint8_t* base_u8 = static_cast<uint8_t*>(h_base_) + off_large_data_;
    const bool use_bf16 = (d_bf16_scratch != nullptr) &&
        (ar_large_bf16_ || (std::getenv("NEFON_DSV41_AR_LARGE_BF16") && std::getenv("NEFON_DSV41_AR_LARGE_BF16")[0] == '1'));
    int env_tile = 0;
    if (const char* et = std::getenv("NEFON_DSV41_AR_LARGE_TILE"); et && et[0] >= '1' && et[0] <= '9') {
        env_tile = std::atoi(et);
    }

    auto avx_sum_bf16_slice = [&](uint16_t* const h_r[kRanks], size_t nf) {
        const size_t s0 = (nf * static_cast<size_t>(rank)) / kRanks;
        const size_t s1 = (nf * static_cast<size_t>(rank + 1)) / kRanks;
        uint16_t* __restrict__ p0 = h_r[0];
        const uint16_t* __restrict__ p1 = h_r[1];
        const uint16_t* __restrict__ p2 = h_r[2];
        const uint16_t* __restrict__ p3 = h_r[3];
        size_t i = s0;
#if !defined(__CUDA_ARCH__) && defined(__AVX2__)
        const __m256i v_abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
        const __m256i v_inf_bits = _mm256_set1_epi32(0x7F800000);
        const __m256i v_bias     = _mm256_set1_epi32(0x00007FFF);
        const __m256i v_one      = _mm256_set1_epi32(1);
        const __m256i v_qnan_bit = _mm256_set1_epi32(0x0040);
        for (; i + 8 <= s1; i += 8) {
            __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i))), 16));
            __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i))), 16));
            __m256 f2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i))), 16));
            __m256 f3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i))), 16));
            __m256 sum = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(f0, f1), f2), f3);
            __m256i u = _mm256_castps_si256(sum);
            __m256i is_nan = _mm256_cmpgt_epi32(_mm256_and_si256(u, v_abs_mask), v_inf_bits);
            __m256i hi16 = _mm256_srli_epi32(u, 16);
            __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(u, v_bias), _mm256_and_si256(hi16, v_one)), 16);
            __m256i qnan = _mm256_or_si256(hi16, v_qnan_bit);
            __m256i res32 = _mm256_blendv_epi8(rounded, qnan, is_nan);
            __m256i pk = _mm256_permute4x64_epi64(_mm256_packus_epi32(res32, res32), 0xD8);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p0 + i), _mm256_castsi256_si128(pk));
        }
#endif
        for (; i < s1; ++i) {
            const float sum = ((cpu_bf16_to_f32(p0[i]) + cpu_bf16_to_f32(p1[i])) +
                               cpu_bf16_to_f32(p2[i])) + cpu_bf16_to_f32(p3[i]);
            p0[i] = cpu_f32_to_bf16_rne(sum);
        }
    };

    if (use_bf16) {
        static const bool allow_pipe = !(std::getenv("NEFON_DSV41_AR_LARGE_PIPE") && std::getenv("NEFON_DSV41_AR_LARGE_PIPE")[0] == '0');
        const size_t max_t_pipe = (large_bytes / (2 * kRanks)) / (static_cast<size_t>(kHidden) * sizeof(uint16_t));
        if (allow_pipe && h2d_stream != nullptr && h2d_stream != stream && T >= 1024 && max_t_pipe >= 256) {
            // Full-duplex 2-slot pipelined BF16 Large-AR: overlaps tile k+1 D2H (stream) with tile k CPU AVX2 sum
            // and tile k H2D+unpack (h2d_stream). Default tile_t=512 (20 MiB total, L3-cache resident, 87.5% overlap at 8K).
            const int max_t_safe = std::min<int>(1024, std::min<int>(T / 4, static_cast<int>(max_t_pipe)));
            const int def_t = std::min<int>(512, max_t_safe);
            const int tile_t = std::clamp(env_tile > 0 ? env_tile : def_t, 256, max_t_safe);
            const size_t per_rank_u16 = static_cast<size_t>(tile_t) * kHidden;
            const size_t slot_u16 = static_cast<size_t>(kRanks) * per_rank_u16;
            uint16_t* h_slots[2][kRanks];
            for (int sl = 0; sl < 2; ++sl) {
                for (int r = 0; r < kRanks; ++r) {
                    h_slots[sl][r] = reinterpret_cast<uint16_t*>(base_u8) + sl * slot_u16 + static_cast<size_t>(r) * per_rank_u16;
                }
            }
            auto* d_bf_base = reinterpret_cast<__nv_bfloat16*>(d_bf16_scratch);
            __nv_bfloat16* d_bf_d2h[2] = { d_bf_base, d_bf_base + per_rank_u16 };
            __nv_bfloat16* d_bf_h2d[2] = { d_bf_base + 2 * per_rank_u16, d_bf_base + 3 * per_rank_u16 };
            const int n_tiles = (T + tile_t - 1) / tile_t;

            auto launch_d2h = [&](int step) {
                const int sl = step & 1;
                const int t0 = step * tile_t;
                const int tb = std::min(tile_t, T - t0);
                const size_t nf = static_cast<size_t>(tb) * kHidden;
                k_tp4_pack_f32_to_bf16<<<static_cast<unsigned>((nf + 255) / 256), 256, 0, stream>>>(
                    d_in + static_cast<size_t>(t0) * kHidden, d_bf_d2h[sl], nf);
                HF_CUDA_CHECK(cudaMemcpyAsync(h_slots[sl][rank], d_bf_d2h[sl], nf * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            };

            launch_d2h(0);
            for (int step = 0; step < n_tiles; ++step) {
                const int cur = step & 1;
                const int t0 = step * tile_t;
                const int tb = std::min(tile_t, T - t0);
                const size_t nf = static_cast<size_t>(tb) * kHidden;

                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                if (step >= 1) {
                    HF_CUDA_CHECK(cudaStreamSynchronize(h2d_stream));
                }
                host_barrier();

                // Slot (step+1)&1 is now free across all 4 ranks -> start tile step+1 D2H concurrently!
                if (step + 1 < n_tiles) {
                    launch_d2h(step + 1);
                }

                avx_sum_bf16_slice(h_slots[cur], nf);
                host_barrier();

                // Launch tile step H2D + unpack on h2d_stream in full-duplex with tile step+1 D2H on stream!
                HF_CUDA_CHECK(cudaMemcpyAsync(d_bf_h2d[cur], h_slots[cur][0], nf * sizeof(uint16_t), cudaMemcpyHostToDevice, h2d_stream));
                k_tp4_unpack_bf16_to_f32<<<static_cast<unsigned>((nf + 255) / 256), 256, 0, h2d_stream>>>(
                    d_bf_h2d[cur], d_out + static_cast<size_t>(t0) * kHidden, nf);
            }
            HF_CUDA_CHECK(cudaStreamSynchronize(h2d_stream));
            host_barrier();
            return;
        }

        // Non-pipelined BF16 fallback (small T < 1024 or h2d_stream == nullptr)
        const size_t max_t = (large_bytes / kRanks) / (static_cast<size_t>(kHidden) * sizeof(uint16_t));
        const int tile_t = std::clamp(env_tile > 0 ? env_tile : 8192, 1, static_cast<int>(max_t));
        const size_t per_rank_u16 = static_cast<size_t>(tile_t) * kHidden;
        uint16_t* h_r[kRanks];
        for (int r = 0; r < kRanks; ++r) h_r[r] = reinterpret_cast<uint16_t*>(base_u8) + static_cast<size_t>(r) * per_rank_u16;
        auto* d_bf = reinterpret_cast<__nv_bfloat16*>(d_bf16_scratch);
        for (int t0 = 0; t0 < T; t0 += tile_t) {
            const int tb = std::min(tile_t, T - t0);
            const size_t nf = static_cast<size_t>(tb) * kHidden;
            k_tp4_pack_f32_to_bf16<<<static_cast<unsigned>((nf + 255) / 256), 256, 0, stream>>>(
                d_in + static_cast<size_t>(t0) * kHidden, d_bf, nf);
            HF_CUDA_CHECK(cudaMemcpyAsync(h_r[rank], d_bf, nf * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            host_barrier();

            avx_sum_bf16_slice(h_r, nf);
            host_barrier();

            HF_CUDA_CHECK(cudaMemcpyAsync(d_bf, h_r[0], nf * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            k_tp4_unpack_bf16_to_f32<<<static_cast<unsigned>((nf + 255) / 256), 256, 0, stream>>>(
                d_bf, d_out + static_cast<size_t>(t0) * kHidden, nf);
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            host_barrier();
        }
        return;
    }

    // Lossless FP32 canonical order ((v0 + v1) + v2) + v3 (+ optional host CPU-cold contribution directly in AVX2!)
    auto avx_sum_f32_slice = [&](float* const h_r[kRanks], size_t nf, int t_off) {
        const size_t s0 = (nf * static_cast<size_t>(rank)) / kRanks;
        const size_t s1 = (nf * static_cast<size_t>(rank + 1)) / kRanks;
        float* __restrict__ p0 = h_r[0];
        const float* __restrict__ p1 = h_r[1];
        const float* __restrict__ p2 = h_r[2];
        const float* __restrict__ p3 = h_r[3];
        const float* __restrict__ pe = h_extra_cpu ? (h_extra_cpu + static_cast<size_t>(t_off) * kHidden) : nullptr;
        size_t i = s0;
#if !defined(__CUDA_ARCH__) && defined(__AVX2__)
        if (pe != nullptr) {
            for (; i + 8 <= s1; i += 8) {
                __m256 v0 = _mm256_add_ps(_mm256_loadu_ps(p0 + i), _mm256_loadu_ps(pe + i));
                __m256 v1 = _mm256_loadu_ps(p1 + i);
                __m256 v2 = _mm256_loadu_ps(p2 + i);
                __m256 v3 = _mm256_loadu_ps(p3 + i);
                _mm256_storeu_ps(p0 + i, _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(v0, v1), v2), v3));
            }
        } else {
            for (; i + 8 <= s1; i += 8) {
                __m256 v0 = _mm256_loadu_ps(p0 + i);
                __m256 v1 = _mm256_loadu_ps(p1 + i);
                __m256 v2 = _mm256_loadu_ps(p2 + i);
                __m256 v3 = _mm256_loadu_ps(p3 + i);
                _mm256_storeu_ps(p0 + i, _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(v0, v1), v2), v3));
            }
        }
#endif
        for (; i < s1; ++i) {
            const float v0 = pe ? (p0[i] + pe[i]) : p0[i];
            p0[i] = ((v0 + p1[i]) + p2[i]) + p3[i];
        }
    };

    static const bool allow_f32_pipe = !(std::getenv("NEFON_DSV41_AR_LARGE_PIPE") && std::getenv("NEFON_DSV41_AR_LARGE_PIPE")[0] == '0');
    const size_t max_t_pipe_f32 = (large_bytes / (2 * kRanks)) / (static_cast<size_t>(kHidden) * sizeof(float));
    if (allow_f32_pipe && h2d_stream != nullptr && h2d_stream != stream && T >= 1024 && max_t_pipe_f32 >= 256) {
        // 2-Slot Full-Duplex Pipelined Lossless FP32 Large-AR:
        // Overlaps tile step+1 D2H (stream) with tile step AVX2 sum + tile step H2D (h2d_stream).
        // Default tile_t=512 (40 MiB/slot, 80 MiB total inside existing 320 MiB buffer, L3-cache resident!).
        const int max_t_safe = std::min<int>(1024, std::min<int>(T / 2, static_cast<int>(max_t_pipe_f32)));
        const int def_t = std::min<int>(512, max_t_safe);
        const int tile_t = std::clamp(env_tile > 0 ? env_tile : def_t, 256, max_t_safe);
        const size_t per_rank_f32 = static_cast<size_t>(tile_t) * kHidden;
        const size_t slot_f32 = static_cast<size_t>(kRanks) * per_rank_f32;
        float* h_slots[2][kRanks];
        for (int sl = 0; sl < 2; ++sl) {
            for (int r = 0; r < kRanks; ++r) {
                h_slots[sl][r] = reinterpret_cast<float*>(base_u8) + sl * slot_f32 + static_cast<size_t>(r) * per_rank_f32;
            }
        }
        const int n_tiles = (T + tile_t - 1) / tile_t;
        auto launch_d2h_f32 = [&](int step) {
            const int sl = step & 1;
            const int t0 = step * tile_t;
            const int tb = std::min(tile_t, T - t0);
            const size_t nf = static_cast<size_t>(tb) * kHidden;
            HF_CUDA_CHECK(cudaMemcpyAsync(h_slots[sl][rank], d_in + static_cast<size_t>(t0) * kHidden,
                                          nf * sizeof(float), cudaMemcpyDeviceToHost, stream));
        };

        launch_d2h_f32(0);
        for (int step = 0; step < n_tiles; ++step) {
            const int cur = step & 1;
            const int t0 = step * tile_t;
            const int tb = std::min(tile_t, T - t0);
            const size_t nf = static_cast<size_t>(tb) * kHidden;

            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            if (step >= 1) {
                HF_CUDA_CHECK(cudaStreamSynchronize(h2d_stream));
            }
            host_barrier();

            // Slot (step+1)&1 is now free across all 4 ranks -> overlap next tile D2H with CPU sum + H2D!
            if (step + 1 < n_tiles) {
                launch_d2h_f32(step + 1);
            }

            avx_sum_f32_slice(h_slots[cur], nf, t0);
            host_barrier();

            HF_CUDA_CHECK(cudaMemcpyAsync(d_out + static_cast<size_t>(t0) * kHidden, h_slots[cur][0],
                                          nf * sizeof(float), cudaMemcpyHostToDevice, h2d_stream));
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(h2d_stream));
        host_barrier();
        return;
    }

    // Non-pipelined FP32 fallback; default tile_t=512 (40 MiB total -> L3-cache resident!)
    const size_t max_t = (large_bytes / kRanks) / (static_cast<size_t>(kHidden) * sizeof(float));
    const int tile_t = std::clamp(env_tile > 0 ? env_tile : 512, 1, static_cast<int>(max_t));
    const size_t per_rank_floats = static_cast<size_t>(tile_t) * kHidden;
    float* base_f = reinterpret_cast<float*>(base_u8);
    float* h_r[kRanks];
    for (int r = 0; r < kRanks; ++r) h_r[r] = base_f + static_cast<size_t>(r) * per_rank_floats;

    for (int t0 = 0; t0 < T; t0 += tile_t) {
        const int tb = std::min(tile_t, T - t0);
        const size_t nf = static_cast<size_t>(tb) * kHidden;
        HF_CUDA_CHECK(cudaMemcpyAsync(h_r[rank], d_in + static_cast<size_t>(t0) * kHidden,
                                      nf * sizeof(float), cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        host_barrier();

        avx_sum_f32_slice(h_r, nf, t0);
        host_barrier();

        HF_CUDA_CHECK(cudaMemcpyAsync(d_out + static_cast<size_t>(t0) * kHidden, h_r[0],
                                      nf * sizeof(float), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        host_barrier();
    }
}

void Dsv41Tp4Comm::allgather_large_host_bytes(
    int rank, const void* d_src, void* d_dst,
    const size_t rank_offs[kRanks], const size_t rank_bytes[kRanks],
    cudaStream_t stream
) {
    size_t total_end = 0;
    for (int r = 0; r < kRanks; ++r) total_end = std::max(total_end, rank_offs[r] + rank_bytes[r]);
    if (total_end == 0) return;
    const size_t cap_bytes = static_cast<size_t>(kSlots) * kRanks * large_tile_t_ * kHidden * sizeof(float);
    uint8_t* h_buf = static_cast<uint8_t*>(h_base_) + off_large_data_;
    if (total_end <= cap_bytes) {
        if (rank_bytes[rank] > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(h_buf + rank_offs[rank], d_src, rank_bytes[rank], cudaMemcpyDeviceToHost, stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        host_barrier();
        uint8_t* d_dst_u8 = static_cast<uint8_t*>(d_dst);
        const bool in_place_own = (rank_bytes[rank] > 0) &&
            (static_cast<const uint8_t*>(d_src) == d_dst_u8 + rank_offs[rank]);
        if (in_place_own) {
            const size_t off = rank_offs[rank];
            const size_t end = off + rank_bytes[rank];
            if (off > 0) {
                HF_CUDA_CHECK(cudaMemcpyAsync(d_dst_u8, h_buf, off, cudaMemcpyHostToDevice, stream));
            }
            if (end < total_end) {
                HF_CUDA_CHECK(cudaMemcpyAsync(d_dst_u8 + end, h_buf + end, total_end - end, cudaMemcpyHostToDevice, stream));
            }
            if (off > 0 || end < total_end) {
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        } else {
            HF_CUDA_CHECK(cudaMemcpyAsync(d_dst, h_buf, total_end, cudaMemcpyHostToDevice, stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        host_barrier();
        return;
    }
    // Chunked fallback if total_end > 160 MiB
    const uint8_t* s_u8 = static_cast<const uint8_t*>(d_src);
    uint8_t* d_u8 = static_cast<uint8_t*>(d_dst);
    for (int src_r = 0; src_r < kRanks; ++src_r) {
        const size_t nb = rank_bytes[src_r];
        const size_t off0 = rank_offs[src_r];
        for (size_t p = 0; p < nb; p += cap_bytes) {
            const size_t cur = std::min(cap_bytes, nb - p);
            if (rank == src_r) {
                HF_CUDA_CHECK(cudaMemcpyAsync(h_buf, s_u8 + p, cur, cudaMemcpyDeviceToHost, stream));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            host_barrier();
            if (rank != src_r) {
                HF_CUDA_CHECK(cudaMemcpyAsync(d_u8 + off0 + p, h_buf, cur, cudaMemcpyHostToDevice, stream));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            } else if (d_u8 + off0 + p != s_u8 + p) {
                HF_CUDA_CHECK(cudaMemcpyAsync(d_u8 + off0 + p, s_u8 + p, cur, cudaMemcpyDeviceToDevice, stream));
            }
            host_barrier();
        }
    }
}

void Dsv41Tp4Comm::broadcast_large_host_f32(int rank, int src_rank, const float* d_src, float* d_dst, int n_floats, cudaStream_t stream) {
    if (n_floats <= 0) return;
    if (std::getenv("NEFON_DSV41_AR_LARGE_ZC") && std::getenv("NEFON_DSV41_AR_LARGE_ZC")[0] == '1') {
        broadcast_f32(rank, src_rank, d_src, d_dst, n_floats, stream);
        return;
    }
    const size_t cap_floats = static_cast<size_t>(kSlots) * kRanks * large_tile_t_ * kHidden; // 41.9M * 4 = 167.8M floats (671 MB? No, 41.9M floats = 167.8 MB)
    float* h_buf = reinterpret_cast<float*>(static_cast<uint8_t*>(h_base_) + off_large_data_);
    for (int off = 0; off < n_floats; ) {
        const int nf = static_cast<int>(std::min<size_t>(cap_floats, static_cast<size_t>(n_floats - off)));
        if (rank == src_rank) {
            HF_CUDA_CHECK(cudaMemcpyAsync(h_buf, d_src + off, static_cast<size_t>(nf) * sizeof(float), cudaMemcpyDeviceToHost, stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        host_barrier();
        if (rank != src_rank) {
            HF_CUDA_CHECK(cudaMemcpyAsync(d_dst + off, h_buf, static_cast<size_t>(nf) * sizeof(float), cudaMemcpyHostToDevice, stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        } else if (d_dst != d_src) {
            HF_CUDA_CHECK(cudaMemcpyAsync(d_dst + off, d_src + off, static_cast<size_t>(nf) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
        host_barrier();
        off += nf;
    }
}

void Dsv41Tp4Comm::broadcast_f32(
    int rank, int src_rank, const float* d_src, float* d_dst, int n_floats, cudaStream_t stream
) {
    if (n_floats <= 0) return;
    uint8_t* base = static_cast<uint8_t*>(d_base_[rank]);
    auto* flags = reinterpret_cast<Tp4FlagSlot*>(base + off_flags_);
    auto* data  = reinterpret_cast<float*>(base + off_data_);
    const int stride = kMaxTokensFast * 4 * kHidden;
    for (int off = 0; off < n_floats; off += stride) {
        const int nf = std::min(stride, n_floats - off);
        k_dsv41_tp4_broadcast<<<kMaxCtas, 256, 0, stream>>>(
            rank, src_rank, d_src + off, d_dst + off, data, flags, d_cta_seq_[rank], nf, stride);
    }
}

void Dsv41Tp4Comm::allgather_fast_f32(
    int rank, const float* d_src, float* d_dst, int n_floats_per_rank, cudaStream_t stream
) {
    if (n_floats_per_rank <= 0) return;
    uint8_t* base = static_cast<uint8_t*>(d_base_[rank]);
    auto* flags = reinterpret_cast<Tp4FlagSlot*>(base + off_flags_);
    auto* data  = reinterpret_cast<float*>(base + off_data_);
    const int stride = kMaxTokensFast * 4 * kHidden;
    for (int off = 0; off < n_floats_per_rank; off += stride) {
        const int nf = std::min(stride, n_floats_per_rank - off);
        // Note: allgather_fast_f32 callers pass n_floats_per_rank <= stride (327,680 floats).
        if (off == 0) {
            k_dsv41_tp4_allgather_fast<<<kMaxCtas, 256, 0, stream>>>(
                rank, d_src, d_dst, data, flags, d_cta_seq_[rank], nf, stride);
        } else {
            for (int sr = 0; sr < kRanks; ++sr) {
                k_dsv41_tp4_broadcast<<<kMaxCtas, 256, 0, stream>>>(
                    rank, sr, d_src + off, d_dst + static_cast<size_t>(sr) * n_floats_per_rank + off,
                    data, flags, d_cta_seq_[rank], nf, stride);
            }
        }
    }
}

void Dsv41Tp4Comm::argmax_sharded_f32(
    int rank, const float* d_logits, int T, int local_vocab, int vocab_offset,
    int32_t* d_out_gid, float* d_out_val, cudaStream_t stream
) {
    if (T <= 0) return;
    uint8_t* base = static_cast<uint8_t*>(d_base_[rank]);
    auto* flags = reinterpret_cast<Tp4FlagSlot*>(base + off_flags_);
    auto* pairs = reinterpret_cast<Tp4ArgmaxPair*>(base + off_argmax_);
    for (int t0 = 0; t0 < T; t0 += kMaxArgmaxTokens) {
        const int tb = std::min(kMaxArgmaxTokens, T - t0);
        k_dsv41_tp4_local_argmax<<<kMaxCtas, 256, 0, stream>>>(
            rank, d_logits + static_cast<size_t>(t0) * local_vocab, tb, local_vocab, vocab_offset,
            pairs, flags, d_cta_seq_[rank],
            d_out_gid ? (d_out_gid + t0) : nullptr,
            d_out_val ? (d_out_val + t0) : nullptr);
    }
}

void Dsv41Tp4Comm::argmax_markov_sharded_f32(
    int rank, const void* d_markov_w2_f16, const void* d_m1_f16, const float* d_base_logits,
    int local_vocab, int vocab_offset, int markov_rank,
    void* d_pair_scratch, int32_t* d_out_gid, float* d_out_val, cudaStream_t stream,
    int32_t* d_out_gid2
) {
    argmax_markov_batch_sharded_f32(
        rank, d_markov_w2_f16, d_m1_f16, d_base_logits,
        1, local_vocab, local_vocab, vocab_offset, markov_rank,
        d_pair_scratch, d_out_gid, d_out_val, stream, d_out_gid2);
}

void Dsv41Tp4Comm::argmax_markov_batch_sharded_f32(
    int rank, const void* d_markov_w2_f16, const void* d_m1_f16, const float* d_base_logits,
    int B_rows, int base_row_stride, int local_vocab, int vocab_offset, int markov_rank,
    void* d_pair_scratch, int32_t* d_out_gid, float* d_out_val, cudaStream_t stream,
    int32_t* d_out_gid2
) {
    if (local_vocab <= 0 || B_rows <= 0 || (markov_rank != 128 && markov_rank != 256)) return;
    constexpr int kBlocks = 64;
    const bool want_top2 = (d_out_gid2 != nullptr);
    const int max_b_chunk = want_top2 ? (kMaxArgmaxTokens / 2) : kMaxArgmaxTokens;
    uint8_t* base = static_cast<uint8_t*>(d_base_[rank]);
    auto* flags = reinterpret_cast<Tp4FlagSlot*>(base + off_flags_);
    auto* pairs = reinterpret_cast<Tp4ArgmaxPair*>(base + off_argmax_);
    const auto* w2_h = reinterpret_cast<const half*>(d_markov_w2_f16);
    const auto* m1_h = reinterpret_cast<const half*>(d_m1_f16);

    for (int b0 = 0; b0 < B_rows; b0 += max_b_chunk) {
        const int bc = std::min(max_b_chunk, B_rows - b0);
        const half*  m1_sub = m1_h + static_cast<size_t>(b0) * markov_rank;
        const float* lg_sub = d_base_logits + static_cast<size_t>(b0) * base_row_stride;
        int32_t* g1_sub = d_out_gid  ? (d_out_gid  + b0) : nullptr;
        float*   v1_sub = d_out_val  ? (d_out_val  + b0) : nullptr;
        int32_t* g2_sub = d_out_gid2 ? (d_out_gid2 + b0) : nullptr;
        dim3 s1_grid(kBlocks, bc);
        if (want_top2) {
            auto* scr2 = reinterpret_cast<Tp4Top2Pair*>(d_pair_scratch);
            if (markov_rank == 256) {
                k_dsv41_tp4_markov_block_argmax<256, true><<<s1_grid, 256, 0, stream>>>(
                    w2_h, m1_sub, lg_sub, bc, base_row_stride, local_vocab, vocab_offset, nullptr, scr2);
            } else {
                k_dsv41_tp4_markov_block_argmax<128, true><<<s1_grid, 256, 0, stream>>>(
                    w2_h, m1_sub, lg_sub, bc, base_row_stride, local_vocab, vocab_offset, nullptr, scr2);
            }
            k_dsv41_tp4_reduce_pairs_argmax<true><<<kMaxCtas, 256, 0, stream>>>(
                rank, nullptr, scr2, bc, kBlocks, pairs, flags, d_cta_seq_[rank], g1_sub, v1_sub, g2_sub);
        } else {
            auto* scr1 = reinterpret_cast<Tp4ArgmaxPair*>(d_pair_scratch);
            if (markov_rank == 256) {
                k_dsv41_tp4_markov_block_argmax<256, false><<<s1_grid, 256, 0, stream>>>(
                    w2_h, m1_sub, lg_sub, bc, base_row_stride, local_vocab, vocab_offset, scr1, nullptr);
            } else {
                k_dsv41_tp4_markov_block_argmax<128, false><<<s1_grid, 256, 0, stream>>>(
                    w2_h, m1_sub, lg_sub, bc, base_row_stride, local_vocab, vocab_offset, scr1, nullptr);
            }
            k_dsv41_tp4_reduce_pairs_argmax<false><<<kMaxCtas, 256, 0, stream>>>(
                rank, scr1, nullptr, bc, kBlocks, pairs, flags, d_cta_seq_[rank], g1_sub, v1_sub, nullptr);
        }
    }
}

} // namespace dsv41
} // namespace hf
