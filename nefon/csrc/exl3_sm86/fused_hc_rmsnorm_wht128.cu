#include "kernel_contract.cuh"
#include "exl3_sm86/mcg_codebook.cuh"
#include "arena_allocator.cuh"

#include <cmath>
#include <stdexcept>
#include <cstdlib>
namespace hf {

// ============================================================================
// 1. Expand BF16 input embeddings [M, 2048] -> 4 identical FP32 residual streams [M, 4, 2048]
// ============================================================================
__global__ __launch_bounds__(256)
void expand_streams_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ emb,
    float* __restrict__ streams,
    int M
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int m = idx / D;
    int d = idx - m * D;
    float v = __bfloat162float(emb[idx]);
    float* dst = streams + static_cast<size_t>(m) * (4 * D) + d;
    dst[0 * D] = v;
    dst[1 * D] = v;
    dst[2 * D] = v;
    dst[3 * D] = v;
}

void launch_expand_streams_bf16_to_f32(
    const __nv_bfloat16* embed_bf16,
    float* streams_f32,
    int M,
    cudaStream_t stream
) {
    int total = M * ModelConfig::HIDDEN_SIZE;
    expand_streams_bf16_to_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(embed_bf16, streams_f32, M);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// 2. Standalone GatedResidual Apply: streams[m, h, d] += post[m, h] * y[m, d]
// ============================================================================
__global__ __launch_bounds__(256)
void gated_residual_apply_kernel(
    float* __restrict__ streams,
    const float* __restrict__ y,
    const float* __restrict__ post,
    int M
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int m = idx / D;
    int d = idx - m * D;
    float yv = y[idx];
    float* dst = streams + static_cast<size_t>(m) * (4 * D) + d;
    const float* pm = post + m * 4;
    dst[0 * D] += pm[0] * yv;
    dst[1 * D] += pm[1] * yv;
    dst[2 * D] += pm[2] * yv;
    dst[3 * D] += pm[3] * yv;
}

void launch_gated_residual_apply(
    float* streams_f32,
    const float* y_f32,
    const float* post_f32,
    int M,
    cudaStream_t stream
) {
    int total = M * ModelConfig::HIDDEN_SIZE;
    gated_residual_apply_kernel<<<(total + 255) / 256, 256, 0, stream>>>(streams_f32, y_f32, post_f32, M);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// 3. Fused [optional deferred apply_] + Per-Stream FP32 RMSNorm (1 + w) -> flat_normed_f16 [M, 8192]
//    Grid: (M, 4 streams), 256 threads/CTA (each thread owns 8 contiguous channels of 2048).
// ============================================================================
__global__ __launch_bounds__(256)
void gr_apply_and_rmsnorm_kernel(
    float* __restrict__ streams,       // [M, 4, 2048] FP32 (updated in-place if y_prev != nullptr)
    const float* __restrict__ y_prev,  // [M, 2048] or nullptr
    const float* __restrict__ post_prev, // [M, 4] or nullptr
    const half* __restrict__ norm_w_p1,// [4, 2048] FP16 (already + 1.0)
    float* __restrict__ normed_f32,    // [M, 4, 2048] FP32
    half* __restrict__ normed_f16,     // [M, 8192] FP16 (input to down & inject GEMMs)
    int M
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE; // 2048
    const int m = blockIdx.x;
    const int h = blockIdx.y; // 0..3
    if (m >= M) return;

    const int tid = threadIdx.x; // 0..255
    const int d0 = tid * 8;      // 8 elements/thread = 2048
    float* s_ptr = streams + (static_cast<size_t>(m) * 4 + h) * D + d0;
    const half* w_ptr = norm_w_p1 + h * D + d0;

    float4 v0 = *reinterpret_cast<const float4*>(s_ptr);
    float4 v1 = *reinterpret_cast<const float4*>(s_ptr + 4);

    if (y_prev != nullptr) {
        const float p = post_prev[m * 4 + h];
        const float4 y0 = *reinterpret_cast<const float4*>(y_prev + m * D + d0);
        const float4 y1 = *reinterpret_cast<const float4*>(y_prev + m * D + d0 + 4);
        v0.x += p * y0.x; v0.y += p * y0.y; v0.z += p * y0.z; v0.w += p * y0.w;
        v1.x += p * y1.x; v1.y += p * y1.y; v1.z += p * y1.z; v1.w += p * y1.w;
        *reinterpret_cast<float4*>(s_ptr)     = v0;
        *reinterpret_cast<float4*>(s_ptr + 4) = v1;
    }

    float sq = v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w
             + v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;

    // Warp + block reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_red[8];
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid < 8) {
        float val = s_red[tid];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) val += __shfl_down_sync(0xFFu, val, off);
        if (tid == 0) s_red[0] = rsqrtf(val / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();

    const float inv = s_red[0];
    const uint4 wv = *reinterpret_cast<const uint4*>(w_ptr);
    half2 w0 = *reinterpret_cast<const half2*>(&wv.x);
    half2 w1 = *reinterpret_cast<const half2*>(&wv.y);
    half2 w2 = *reinterpret_cast<const half2*>(&wv.z);
    half2 w3 = *reinterpret_cast<const half2*>(&wv.w);

    v0.x *= inv * __low2float(w0);
    v0.y *= inv * __high2float(w0);
    v0.z *= inv * __low2float(w1);
    v0.w *= inv * __high2float(w1);
    v1.x *= inv * __low2float(w2);
    v1.y *= inv * __high2float(w2);
    v1.z *= inv * __low2float(w3);
    v1.w *= inv * __high2float(w3);

    if (normed_f32 != nullptr) {
        float* nf_ptr = normed_f32 + (static_cast<size_t>(m) * 4 + h) * D + d0;
        *reinterpret_cast<float4*>(nf_ptr)     = v0;
        *reinterpret_cast<float4*>(nf_ptr + 4) = v1;
    }

    uint4 hv;
    half2 h0 = __floats2half2_rn(v0.x, v0.y);
    half2 h1 = __floats2half2_rn(v0.z, v0.w);
    half2 h2 = __floats2half2_rn(v1.x, v1.y);
    half2 h3 = __floats2half2_rn(v1.z, v1.w);
    hv.x = *reinterpret_cast<const uint32_t*>(&h0);
    hv.y = *reinterpret_cast<const uint32_t*>(&h1);
    hv.z = *reinterpret_cast<const uint32_t*>(&h2);
    hv.w = *reinterpret_cast<const uint32_t*>(&h3);
    *reinterpret_cast<uint4*>(normed_f16 + (static_cast<size_t>(m) * 4 + h) * D + d0) = hv;
}

// ============================================================================
// 3b. Prefill Fused 4-Stream Apply + RMSNorm + gr.inject (1 CTA/token -> 4x less y_prev reads + eliminates gr.inject cuBLAS GEMM!)
// ============================================================================
__global__ __launch_bounds__(256)
void gr_apply_rmsnorm_inject_4h_kernel(
    float* __restrict__ streams,          // [M, 4, 2048] FP32
    const float* __restrict__ y_prev,     // [M, 2048] or nullptr
    const float* __restrict__ post_prev,  // [M, 4] or nullptr
    const half* __restrict__ norm_w_p1,   // [4, 2048] FP16
    const half* __restrict__ inject_w,    // [4, 8192] FP16 or nullptr
    half* __restrict__ normed_f16,        // [M, 8192] FP16
    float* __restrict__ out_post_f32,     // [M, 4] FP32 or nullptr
    int M
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE; // 2048
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..255
    const int d0  = tid * 8;

    float4 y0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 y1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (y_prev != nullptr) {
        y0 = *reinterpret_cast<const float4*>(y_prev + static_cast<size_t>(m) * D + d0);
        y1 = *reinterpret_cast<const float4*>(y_prev + static_cast<size_t>(m) * D + d0 + 4);
    }

    __shared__ float s_red[8];
    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool do_inj = (inject_w != nullptr && out_post_f32 != nullptr);

    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        float* s_ptr = streams + (static_cast<size_t>(m) * 4 + h) * D + d0;
        float4 v0 = *reinterpret_cast<const float4*>(s_ptr);
        float4 v1 = *reinterpret_cast<const float4*>(s_ptr + 4);

        if (y_prev != nullptr) {
            const float p = post_prev[m * 4 + h];
            v0.x += p * y0.x; v0.y += p * y0.y; v0.z += p * y0.z; v0.w += p * y0.w;
            v1.x += p * y1.x; v1.y += p * y1.y; v1.z += p * y1.z; v1.w += p * y1.w;
            *reinterpret_cast<float4*>(s_ptr)     = v0;
            *reinterpret_cast<float4*>(s_ptr + 4) = v1;
        }

        float sq = v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w
                 + v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
        if ((tid & 31) == 0) s_red[tid >> 5] = sq;
        __syncthreads();
        if (tid < 8) {
            float val = s_red[tid];
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) val += __shfl_down_sync(0xFFu, val, off);
            if (tid == 0) s_red[0] = rsqrtf(val / float(D) + ModelConfig::RMS_NORM_EPS);
        }
        __syncthreads();

        const float inv = s_red[0];
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_w_p1 + h * D + d0));
        const half2 w0 = *reinterpret_cast<const half2*>(&wv.x);
        const half2 w1 = *reinterpret_cast<const half2*>(&wv.y);
        const half2 w2 = *reinterpret_cast<const half2*>(&wv.z);
        const half2 w3 = *reinterpret_cast<const half2*>(&wv.w);

        half2 h0 = __floats2half2_rn(v0.x * inv * __low2float(w0), v0.y * inv * __high2float(w0));
        half2 h1 = __floats2half2_rn(v0.z * inv * __low2float(w1), v0.w * inv * __high2float(w1));
        half2 h2 = __floats2half2_rn(v1.x * inv * __low2float(w2), v1.y * inv * __high2float(w2));
        half2 h3 = __floats2half2_rn(v1.z * inv * __low2float(w3), v1.w * inv * __high2float(w3));

        uint4 hv;
        hv.x = *reinterpret_cast<const uint32_t*>(&h0);
        hv.y = *reinterpret_cast<const uint32_t*>(&h1);
        hv.z = *reinterpret_cast<const uint32_t*>(&h2);
        hv.w = *reinterpret_cast<const uint32_t*>(&h3);
        *reinterpret_cast<uint4*>(normed_f16 + (static_cast<size_t>(m) * 4 + h) * D + d0) = hv;

        if (do_inj) {
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            const float2 f2 = __half22float2(h2);
            const float2 f3 = __half22float2(h3);
            const int flat_off = h * D + d0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 iv = __ldg(reinterpret_cast<const uint4*>(inject_w + j * ModelConfig::HC_FLAT_DIM + flat_off));
                const float2 i0 = __half22float2(*reinterpret_cast<const half2*>(&iv.x));
                const float2 i1 = __half22float2(*reinterpret_cast<const half2*>(&iv.y));
                const float2 i2 = __half22float2(*reinterpret_cast<const half2*>(&iv.z));
                const float2 i3 = __half22float2(*reinterpret_cast<const half2*>(&iv.w));
                inj_acc[j] = fmaf(f0.x, i0.x, fmaf(f0.y, i0.y, fmaf(f1.x, i1.x, fmaf(f1.y, i1.y,
                             fmaf(f2.x, i2.x, fmaf(f2.y, i2.y, fmaf(f3.x, i3.x, fmaf(f3.y, i3.y, inj_acc[j]))))))));
            }
        }
        __syncthreads();
    }

    if (do_inj) {
        __shared__ float s_inj[4][8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = inj_acc[j];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if ((tid & 31) == 0) s_inj[j][tid >> 5] = v;
        }
        __syncthreads();
        if (tid < 4) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_inj[tid][w];
            const float x = sum * 0.25f;
            out_post_f32[m * 4 + tid] = 2.0f / (1.0f + __expf(-x));
        }
    }
}

static inline bool gr_hc_rms4_singlepass_enabled() {
#if defined(__HIP_PLATFORM_AMD__)
    static const bool enabled = []() {
        const char* s = std::getenv("NEFON_HIP_HC_RMS4_SINGLEPASS");
        if (s && *s) return std::atoi(s) != 0;
        return true;
    }();
    return enabled;
#else
    return false;
#endif
}

// Single-pass variant of gr_apply_rmsnorm_inject_4h_kernel: all 4 streams share
// one RMS-reduction pass (three barriers total instead of 13 on the inject path)
// and use 144 B shared memory. Arithmetic and reduction order match the original.
__global__ __launch_bounds__(256)
void gr_apply_rmsnorm_inject_4h_singlepass_kernel(
    float* __restrict__ streams,          // [M, 4, 2048] FP32
    const float* __restrict__ y_prev,     // [M, 2048] or nullptr
    const float* __restrict__ post_prev,  // [M, 4] or nullptr
    const half* __restrict__ norm_w_p1,   // [4, 2048] FP16
    const half* __restrict__ inject_w,    // [4, 8192] FP16 or nullptr
    half* __restrict__ normed_f16,        // [M, 8192] FP16
    float* __restrict__ out_post_f32,     // [M, 4] FP32 or nullptr
    int M
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE; // 2048
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..255
    const int d0  = tid * 8;

    float4 y0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 y1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (y_prev != nullptr) {
        y0 = *reinterpret_cast<const float4*>(y_prev + static_cast<size_t>(m) * D + d0);
        y1 = *reinterpret_cast<const float4*>(y_prev + static_cast<size_t>(m) * D + d0 + 4);
    }

    __shared__ float s_red[4][8]; // per-head warp partials, reused for inject partials
    __shared__ float s_inv[4];    // per-head rsqrt scale (total 144 B)
    float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool do_inj = (inject_w != nullptr && out_post_f32 != nullptr);
    float4 v0h[4], v1h[4];

    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        float* s_ptr = streams + (static_cast<size_t>(m) * 4 + h) * D + d0;
        float4 v0 = *reinterpret_cast<const float4*>(s_ptr);
        float4 v1 = *reinterpret_cast<const float4*>(s_ptr + 4);

        if (y_prev != nullptr) {
            const float p = post_prev[m * 4 + h];
            v0.x += p * y0.x; v0.y += p * y0.y; v0.z += p * y0.z; v0.w += p * y0.w;
            v1.x += p * y1.x; v1.y += p * y1.y; v1.z += p * y1.z; v1.w += p * y1.w;
            *reinterpret_cast<float4*>(s_ptr)     = v0;
            *reinterpret_cast<float4*>(s_ptr + 4) = v1;
        }
        v0h[h] = v0;
        v1h[h] = v1;

        float sq = v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w
                 + v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
        if ((tid & 31) == 0) s_red[h][tid >> 5] = sq;
    }
    __syncthreads();
    if (tid < 32) {
        const int h = tid >> 3;
        const int w = tid & 7;
        float val = s_red[h][w];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off, 8);
        if (w == 0) s_inv[h] = rsqrtf(val / float(D) + ModelConfig::RMS_NORM_EPS);
    }
    __syncthreads();

    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float inv = s_inv[h];
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_w_p1 + h * D + d0));
        const half2 w0 = *reinterpret_cast<const half2*>(&wv.x);
        const half2 w1 = *reinterpret_cast<const half2*>(&wv.y);
        const half2 w2 = *reinterpret_cast<const half2*>(&wv.z);
        const half2 w3 = *reinterpret_cast<const half2*>(&wv.w);
        const float4 v0 = v0h[h];
        const float4 v1 = v1h[h];

        half2 h0 = __floats2half2_rn(v0.x * inv * __low2float(w0), v0.y * inv * __high2float(w0));
        half2 h1 = __floats2half2_rn(v0.z * inv * __low2float(w1), v0.w * inv * __high2float(w1));
        half2 h2 = __floats2half2_rn(v1.x * inv * __low2float(w2), v1.y * inv * __high2float(w2));
        half2 h3 = __floats2half2_rn(v1.z * inv * __low2float(w3), v1.w * inv * __high2float(w3));

        uint4 hv;
        hv.x = *reinterpret_cast<const uint32_t*>(&h0);
        hv.y = *reinterpret_cast<const uint32_t*>(&h1);
        hv.z = *reinterpret_cast<const uint32_t*>(&h2);
        hv.w = *reinterpret_cast<const uint32_t*>(&h3);
        *reinterpret_cast<uint4*>(normed_f16 + (static_cast<size_t>(m) * 4 + h) * D + d0) = hv;

        if (do_inj) {
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            const float2 f2 = __half22float2(h2);
            const float2 f3 = __half22float2(h3);
            const int flat_off = h * D + d0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4 iv = __ldg(reinterpret_cast<const uint4*>(inject_w + j * ModelConfig::HC_FLAT_DIM + flat_off));
                const float2 i0 = __half22float2(*reinterpret_cast<const half2*>(&iv.x));
                const float2 i1 = __half22float2(*reinterpret_cast<const half2*>(&iv.y));
                const float2 i2 = __half22float2(*reinterpret_cast<const half2*>(&iv.z));
                const float2 i3 = __half22float2(*reinterpret_cast<const half2*>(&iv.w));
                inj_acc[j] = fmaf(f0.x, i0.x, fmaf(f0.y, i0.y, fmaf(f1.x, i1.x, fmaf(f1.y, i1.y,
                             fmaf(f2.x, i2.x, fmaf(f2.y, i2.y, fmaf(f3.x, i3.x, fmaf(f3.y, i3.y, inj_acc[j]))))))));
            }
        }
    }

    if (do_inj) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = inj_acc[j];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if ((tid & 31) == 0) s_red[j][tid >> 5] = v;
        }
        __syncthreads();
        if (tid < 4) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_red[tid][w];
            const float x = sum * 0.25f;
            out_post_f32[m * 4 + tid] = 2.0f / (1.0f + __expf(-x));
        }
    }
}

// ============================================================================
// 4. High-Bandwidth Decode/Verify HyperConnections (M in 1..8)
//    - M == 1: 260-CTA 128t gr_down (8 coalesced uint4 passes) + 512-CTA 1-barrier
//      zero-s_t gr_up (~6.5 + 6.6 us/layer -> -230 us across 81 calls!)
//    - M in 2..8: Zero-Smem-Weight Tensor Core mma_m16n8k16_f32_f16 gr_down (K_SPLITS=32)
//      + 128-CTA fused Tensor Core mma_m16n8k16_f32_f16 gr_up (~350-450 us saved on M=6!)
//      Exact FP32 accumulation -> ZERO precision loss!
// ============================================================================
__global__ __launch_bounds__(128)
void gr_down_inject_m1_128t_kernel(
    const half* __restrict__ normed_f16, // [8192]
    const half* __restrict__ down_w,     // [256, 8192]
    const half* __restrict__ inject_w,   // [4, 8192] or nullptr
    half* __restrict__ t_out_f16,        // [256]
    float* __restrict__ post_out_f32     // [4]
) {
    constexpr int K = ModelConfig::HC_FLAT_DIM; // 8192
    const int row = blockIdx.x;  // 0..255 = down, 256..259 = inject
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;

    const half* w_row = (row < 256)
        ? (down_w + static_cast<size_t>(row) * K)
        : (inject_w + static_cast<size_t>(row - 256) * K);

    float acc = 0.0f;
    // 8 coalesced 128-bit passes: 128 threads x 8 halfs = 1024 halfs/pass x 8 = 8192!
    #pragma unroll
    for (int pass = 0; pass < 8; ++pass) {
        const int col = pass * 1024 + tid * 8;
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + col));
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(normed_f16 + col));
        half2 p = __hmul2(*reinterpret_cast<const half2*>(&xv.x), *reinterpret_cast<const half2*>(&wv.x));
        p = __hfma2(*reinterpret_cast<const half2*>(&xv.y), *reinterpret_cast<const half2*>(&wv.y), p);
        p = __hfma2(*reinterpret_cast<const half2*>(&xv.z), *reinterpret_cast<const half2*>(&wv.z), p);
        p = __hfma2(*reinterpret_cast<const half2*>(&xv.w), *reinterpret_cast<const half2*>(&wv.w), p);
        acc += __low2float(p) + __high2float(p);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ float s_red[4];
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();

    if (tid == 0) {
        const float scaled = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * 0.25f;
        if (row < 256) {
            t_out_f16[row] = __float2half(scaled / (1.0f + __expf(-scaled)));
        } else {
            post_out_f32[row - 256] = 2.0f / (1.0f + __expf(-scaled));
        }
    }
}

__global__ __launch_bounds__(256)
void gr_up_m1_512cta_1sync_kernel(
    const half* __restrict__ t_f16,      // [256] (512 B L1-resident -> zero Smem copy, 1 barrier!)
    const half* __restrict__ up_w,       // [4, 2048, 256]
    const float* __restrict__ normed_f32,// [4, 2048]
    half* __restrict__ mixed_f16         // [2048]
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE; // 2048
    constexpr int R = ModelConfig::HC_RANK;     // 256

    const int d_base = blockIdx.x * 4;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int d_loc  = warp >> 1; // 0..3
    const int h_pair = warp & 1;  // 0 -> streams 0,1; 1 -> streams 2,3
    const int d      = d_base + d_loc;
    const int r0     = lane * 8;

    const uint4 tv = __ldg(reinterpret_cast<const uint4*>(t_f16 + r0));
    const half2 t0 = *reinterpret_cast<const half2*>(&tv.x);
    const half2 t1 = *reinterpret_cast<const half2*>(&tv.y);
    const half2 t2 = *reinterpret_cast<const half2*>(&tv.z);
    const half2 t3 = *reinterpret_cast<const half2*>(&tv.w);

    const uint4 wv0 = __ldg(reinterpret_cast<const uint4*>(up_w + (static_cast<size_t>(h_pair * 2 + 0) * D + d) * R + r0));
    const uint4 wv1 = __ldg(reinterpret_cast<const uint4*>(up_w + (static_cast<size_t>(h_pair * 2 + 1) * D + d) * R + r0));

    auto dot8 = [&](uint4 wv) -> float {
        half2 p = __hmul2(t0, *reinterpret_cast<const half2*>(&wv.x));
        p = __hfma2(t1, *reinterpret_cast<const half2*>(&wv.y), p);
        p = __hfma2(t2, *reinterpret_cast<const half2*>(&wv.z), p);
        p = __hfma2(t3, *reinterpret_cast<const half2*>(&wv.w), p);
        return __low2float(p) + __high2float(p);
    };
    float g0 = dot8(wv0);
    float g1 = dot8(wv1);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g0 += __shfl_down_sync(0xFFFFFFFFu, g0, off);
        g1 += __shfl_down_sync(0xFFFFFFFFu, g1, off);
    }

    __shared__ float s_gate[4][4];
    if (lane == 0) {
        s_gate[d_loc][h_pair * 2 + 0] = 1.0f / (1.0f + __expf(-g0));
        s_gate[d_loc][h_pair * 2 + 1] = 1.0f / (1.0f + __expf(-g1));
    }
    __syncthreads();

    if (tid < 4) {
        const int dc = d_base + tid;
        float mix = s_gate[tid][0] * __ldg(normed_f32 + 0 * D + dc)
                  + s_gate[tid][1] * __ldg(normed_f32 + 1 * D + dc)
                  + s_gate[tid][2] * __ldg(normed_f32 + 2 * D + dc)
                  + s_gate[tid][3] * __ldg(normed_f32 + 3 * D + dc);
        mixed_f16[dc] = __float2half(mix * 0.25f);
    }
}

// ============================================================================
// 4b. Symmetric Per-Row INT8 GatedResidual Kernels (2x less DRAM on M=1..8 + frees ~320 MiB VRAM!)
// ============================================================================
__device__ __forceinline__ float dot8_i8_f16(uint2 w8, uint4 x8) {
    const int8_t* wb = reinterpret_cast<const int8_t*>(&w8);
#if defined(__HIP_PLATFORM_AMD__)
    using hc_f16x2_t = _Float16 __attribute__((ext_vector_type(2)));
    const hc_f16x2_t w0 = {static_cast<_Float16>(wb[0]), static_cast<_Float16>(wb[1])};
    const hc_f16x2_t w1 = {static_cast<_Float16>(wb[2]), static_cast<_Float16>(wb[3])};
    const hc_f16x2_t w2 = {static_cast<_Float16>(wb[4]), static_cast<_Float16>(wb[5])};
    const hc_f16x2_t w3 = {static_cast<_Float16>(wb[6]), static_cast<_Float16>(wb[7])};
    float acc = __builtin_amdgcn_fdot2(w0, *reinterpret_cast<const hc_f16x2_t*>(&x8.x), 0.0f, false);
    acc       = __builtin_amdgcn_fdot2(w1, *reinterpret_cast<const hc_f16x2_t*>(&x8.y), acc,  false);
    acc       = __builtin_amdgcn_fdot2(w2, *reinterpret_cast<const hc_f16x2_t*>(&x8.z), acc,  false);
    return      __builtin_amdgcn_fdot2(w3, *reinterpret_cast<const hc_f16x2_t*>(&x8.w), acc,  false);
#else
    const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&x8.x));
    const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&x8.y));
    const float2 x2 = __half22float2(*reinterpret_cast<const half2*>(&x8.z));
    const float2 x3 = __half22float2(*reinterpret_cast<const half2*>(&x8.w));
    return fmaf(float(wb[0]), x0.x, fmaf(float(wb[1]), x0.y,
           fmaf(float(wb[2]), x1.x, fmaf(float(wb[3]), x1.y,
           fmaf(float(wb[4]), x2.x, fmaf(float(wb[5]), x2.y,
           fmaf(float(wb[6]), x3.x, float(wb[7]) * x3.y)))))));
#endif
}

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
__device__ __forceinline__ wmma_hv_t ld_wmma_hv_smem(const half* p, int hi) {
#if defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
    return *reinterpret_cast<const wmma_hv_t*>(p + hi * 8);
#else
    (void)hi;
    return *reinterpret_cast<const wmma_hv_t*>(p);
#endif
}

__device__ __forceinline__ wmma_hv_t ld_wmma_hv_i8(const int8_t* p, int hi) {
#if defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
    const uint2 w8 = __ldg(reinterpret_cast<const uint2*>(p + hi * 8));
    const int8_t* b = reinterpret_cast<const int8_t*>(&w8);
    wmma_hv_t v = {
        static_cast<_Float16>(b[0]), static_cast<_Float16>(b[1]),
        static_cast<_Float16>(b[2]), static_cast<_Float16>(b[3]),
        static_cast<_Float16>(b[4]), static_cast<_Float16>(b[5]),
        static_cast<_Float16>(b[6]), static_cast<_Float16>(b[7])
    };
    return v;
#else
    (void)hi;
    const uint4 w16 = __ldg(reinterpret_cast<const uint4*>(p));
    const int8_t* b = reinterpret_cast<const int8_t*>(&w16);
    wmma_hv_t v = {
        static_cast<_Float16>(b[0]),  static_cast<_Float16>(b[1]),
        static_cast<_Float16>(b[2]),  static_cast<_Float16>(b[3]),
        static_cast<_Float16>(b[4]),  static_cast<_Float16>(b[5]),
        static_cast<_Float16>(b[6]),  static_cast<_Float16>(b[7]),
        static_cast<_Float16>(b[8]),  static_cast<_Float16>(b[9]),
        static_cast<_Float16>(b[10]), static_cast<_Float16>(b[11]),
        static_cast<_Float16>(b[12]), static_cast<_Float16>(b[13]),
        static_cast<_Float16>(b[14]), static_cast<_Float16>(b[15])
    };
    return v;
#endif
}
#else
__device__ __forceinline__ uint32_t ld_half2_from_i8(const int8_t* p) {
    const uint16_t raw = __ldg(reinterpret_cast<const uint16_t*>(p));
    const int8_t* b = reinterpret_cast<const int8_t*>(&raw);
    const half2 h = __floats2half2_rn(static_cast<float>(b[0]), static_cast<float>(b[1]));
    return *reinterpret_cast<const uint32_t*>(&h);
}
#endif

__global__ __launch_bounds__(128)
void gr_down_inject_m1_i8_128t_kernel(
    const half* __restrict__ normed_f16,  // [8192]
    const int8_t* __restrict__ down_i8,   // [256, 8192]
    const float* __restrict__ down_scale, // [256]
    const half* __restrict__ inject_w,    // [4, 8192] or nullptr
    half* __restrict__ t_out_f16,         // [256]
    float* __restrict__ post_out_f32      // [4]
) {
    constexpr int K = ModelConfig::HC_FLAT_DIM; // 8192
    const int row = blockIdx.x;  // 0..255 = down (INT8), 256..259 = inject (FP16)
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float acc = 0.0f;
    if (row < 256) {
        const int8_t* w_row = down_i8 + static_cast<size_t>(row) * K;
        const float* sc4 = down_scale + row * 4;
        // 4 streams x 2 passes (2048 elements/stream), 1 scale per stream -> 4x tighter quantization!
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int c0 = (s * 2 + 0) * 1024 + tid * 8;
            const int c1 = (s * 2 + 1) * 1024 + tid * 8;
            const float s_acc = dot8_i8_f16(__ldg(reinterpret_cast<const uint2*>(w_row + c0)),
                                            __ldg(reinterpret_cast<const uint4*>(normed_f16 + c0)))
                              + dot8_i8_f16(__ldg(reinterpret_cast<const uint2*>(w_row + c1)),
                                            __ldg(reinterpret_cast<const uint4*>(normed_f16 + c1)));
            acc = fmaf(s_acc, __ldg(sc4 + s), acc);
        }
    } else {
        const half* w_row = inject_w + static_cast<size_t>(row - 256) * K;
        #pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            const int col = pass * 1024 + tid * 8;
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + col));
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(normed_f16 + col));
            half2 p = __hmul2(*reinterpret_cast<const half2*>(&xv.x), *reinterpret_cast<const half2*>(&wv.x));
            p = __hfma2(*reinterpret_cast<const half2*>(&xv.y), *reinterpret_cast<const half2*>(&wv.y), p);
            p = __hfma2(*reinterpret_cast<const half2*>(&xv.z), *reinterpret_cast<const half2*>(&wv.z), p);
            p = __hfma2(*reinterpret_cast<const half2*>(&xv.w), *reinterpret_cast<const half2*>(&wv.w), p);
            acc += __low2float(p) + __high2float(p);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ float s_red[4];
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();

    if (tid == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        if (row < 256) {
            const float scaled = tot * 0.25f;
            t_out_f16[row] = __float2half(scaled / (1.0f + __expf(-scaled)));
        } else {
            const float scaled = tot * 0.25f;
            post_out_f32[row - 256] = 2.0f / (1.0f + __expf(-scaled));
        }
    }
}

#if defined(__HIP_PLATFORM_AMD__)
// 256-CTA (8 channels/CTA) M=1 INT8 up-proj: each warp computes 2 channels x 2 streams = 4 rows
// reusing the same uint4 t_f16 in VGPRs (2x fewer CTAs, 2x fewer t_f16 loads, 2x fewer barriers).
__global__ __launch_bounds__(256)
void gr_up_m1_i8_256cta_kernel(
    const half* __restrict__ t_f16,      // [256]
    const int8_t* __restrict__ up_i8,    // [4, 2048, 256]
    const float* __restrict__ up_scale,  // [4, 2048]
    const float* __restrict__ normed_f32,// [4, 2048]
    half* __restrict__ mixed_f16         // [2048]
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE; // 2048
    constexpr int R = ModelConfig::HC_RANK;     // 256

    const int d_base = blockIdx.x * 8;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int d_pair = (warp >> 1) * 2; // 0, 2, 4, 6
    const int h_pair = warp & 1;        // 0 -> streams 0,1; 1 -> streams 2,3
    const int d0     = d_base + d_pair;
    const int d1     = d0 + 1;
    const int r0     = lane * 8;

    const uint4 tv = __ldg(reinterpret_cast<const uint4*>(t_f16 + r0));
    const size_t row00 = static_cast<size_t>(h_pair * 2 + 0) * D + d0;
    const size_t row01 = static_cast<size_t>(h_pair * 2 + 1) * D + d0;
    const size_t row10 = static_cast<size_t>(h_pair * 2 + 0) * D + d1;
    const size_t row11 = static_cast<size_t>(h_pair * 2 + 1) * D + d1;

    float g00 = dot8_i8_f16(__ldg(reinterpret_cast<const uint2*>(up_i8 + row00 * R + r0)), tv);
    float g01 = dot8_i8_f16(__ldg(reinterpret_cast<const uint2*>(up_i8 + row01 * R + r0)), tv);
    float g10 = dot8_i8_f16(__ldg(reinterpret_cast<const uint2*>(up_i8 + row10 * R + r0)), tv);
    float g11 = dot8_i8_f16(__ldg(reinterpret_cast<const uint2*>(up_i8 + row11 * R + r0)), tv);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g00 += __shfl_down_sync(0xFFFFFFFFu, g00, off);
        g01 += __shfl_down_sync(0xFFFFFFFFu, g01, off);
        g10 += __shfl_down_sync(0xFFFFFFFFu, g10, off);
        g11 += __shfl_down_sync(0xFFFFFFFFu, g11, off);
    }

    __shared__ float s_gate[8][4];
    if (lane == 0) {
        g00 *= up_scale[row00];
        g01 *= up_scale[row01];
        g10 *= up_scale[row10];
        g11 *= up_scale[row11];
        s_gate[d_pair + 0][h_pair * 2 + 0] = 1.0f / (1.0f + __expf(-g00));
        s_gate[d_pair + 0][h_pair * 2 + 1] = 1.0f / (1.0f + __expf(-g01));
        s_gate[d_pair + 1][h_pair * 2 + 0] = 1.0f / (1.0f + __expf(-g10));
        s_gate[d_pair + 1][h_pair * 2 + 1] = 1.0f / (1.0f + __expf(-g11));
    }
    __syncthreads();

    if (tid < 8) {
        const int dc = d_base + tid;
        float mix = s_gate[tid][0] * __ldg(normed_f32 + 0 * D + dc)
                  + s_gate[tid][1] * __ldg(normed_f32 + 1 * D + dc)
                  + s_gate[tid][2] * __ldg(normed_f32 + 2 * D + dc)
                  + s_gate[tid][3] * __ldg(normed_f32 + 3 * D + dc);
        mixed_f16[dc] = __float2half(mix * 0.25f);
    }
}
#endif

__global__ __launch_bounds__(256)
void gr_up_m1_i8_512cta_1sync_kernel(
    const half* __restrict__ t_f16,      // [256]
    const int8_t* __restrict__ up_i8,    // [4, 2048, 256]
    const float* __restrict__ up_scale,  // [4, 2048]
    const float* __restrict__ normed_f32,// [4, 2048]
    half* __restrict__ mixed_f16         // [2048]
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE; // 2048
    constexpr int R = ModelConfig::HC_RANK;     // 256

    const int d_base = blockIdx.x * 4;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int d_loc  = warp >> 1; // 0..3
    const int h_pair = warp & 1;  // 0 -> streams 0,1; 1 -> streams 2,3
    const int d      = d_base + d_loc;
    const int r0     = lane * 8;

    const uint4 tv = __ldg(reinterpret_cast<const uint4*>(t_f16 + r0));
    const size_t row0 = static_cast<size_t>(h_pair * 2 + 0) * D + d;
    const size_t row1 = static_cast<size_t>(h_pair * 2 + 1) * D + d;
    const uint2 wv0 = __ldg(reinterpret_cast<const uint2*>(up_i8 + row0 * R + r0));
    const uint2 wv1 = __ldg(reinterpret_cast<const uint2*>(up_i8 + row1 * R + r0));

    float g0 = dot8_i8_f16(wv0, tv);
    float g1 = dot8_i8_f16(wv1, tv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g0 += __shfl_down_sync(0xFFFFFFFFu, g0, off);
        g1 += __shfl_down_sync(0xFFFFFFFFu, g1, off);
    }

    __shared__ float s_gate[4][4];
    if (lane == 0) {
        g0 *= up_scale[row0];
        g1 *= up_scale[row1];
        s_gate[d_loc][h_pair * 2 + 0] = 1.0f / (1.0f + __expf(-g0));
        s_gate[d_loc][h_pair * 2 + 1] = 1.0f / (1.0f + __expf(-g1));
    }
    __syncthreads();

    if (tid < 4) {
        const int dc = d_base + tid;
        float mix = s_gate[tid][0] * __ldg(normed_f32 + 0 * D + dc)
                  + s_gate[tid][1] * __ldg(normed_f32 + 1 * D + dc)
                  + s_gate[tid][2] * __ldg(normed_f32 + 2 * D + dc)
                  + s_gate[tid][3] * __ldg(normed_f32 + 3 * D + dc);
        mixed_f16[dc] = __float2half(mix * 0.25f);
    }
}

template <int M_CAP, int K_SPLITS>
__global__ __launch_bounds__(128)
void gr_down_inject_mma_i8_kernel(
    const half* __restrict__ normed_f16,  // [M, 8192]
    const int8_t* __restrict__ down_i8,   // [256, 8192]
    const float* __restrict__ down_scale, // [256]
    const half* __restrict__ inject_w,    // [4, 8192] or nullptr
    float* __restrict__ partials,         // [K_SPLITS, M, 260]
    int M_act = M_CAP
) {
    constexpr int K = ModelConfig::HC_FLAT_DIM; // 8192
    constexpr int K_CTA = K / K_SPLITS;
    constexpr int K_WARP = K_CTA / 4;

    const int rt   = blockIdx.x; // 0..15 = down (INT8), 16 = inject (FP16)
    const int ks   = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid_g = lane & 3;
    const int k_base = ks * K_CTA + warp * K_WARP;

    const bool is_inj = (rt == 16);
    __shared__ float s_w[4][M_CAP][16];
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    {
        const int l16 = lane & 15;
        const int hi  = lane >> 4;
        const bool vr = !is_inj || (l16 < 4);
        const bool vb = (l16 < M_act);
        const half* x_wptr = vb ? (normed_f16 + static_cast<size_t>(l16) * K) : normed_f16;
        wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const wmma_hv_t zero_hv = {};
        if (!is_inj) {
            const int8_t* w_i8 = down_i8 + static_cast<size_t>(rt * 16 + l16) * K;
            #pragma unroll
            for (int k = 0; k < K_WARP; k += 16) {
                const wmma_hv_t a_hv = ld_wmma_hv_i8(w_i8 + k_base + k, hi);
                const wmma_hv_t b_hv = vb ? ld_wmma_hv(x_wptr + k_base + k, hi) : zero_hv;
                wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
            }
            if (vb) {
                const int stream_idx = (ks * 4) / K_SPLITS;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int r_loc = wmma_acc_row(j, hi);
                    s_w[warp][l16][r_loc] = wacc[j] * down_scale[(rt * 16 + r_loc) * 4 + stream_idx];
                }
            }
        } else {
            const half* w_ptr = vr ? (inject_w + static_cast<size_t>(l16) * K) : inject_w;
            #pragma unroll
            for (int k = 0; k < K_WARP; k += 16) {
                const wmma_hv_t a_hv = vr ? ld_wmma_hv(w_ptr + k_base + k, hi) : zero_hv;
                const wmma_hv_t b_hv = vb ? ld_wmma_hv(x_wptr + k_base + k, hi) : zero_hv;
                wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
            }
            if (vb) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) s_w[warp][l16][wmma_acc_row(j, hi)] = wacc[j];
            }
        }
    }
#else
    const bool valid_b = (gid < M_act);
    const half* x_ptr  = valid_b ? (normed_f16 + static_cast<size_t>(gid) * K) : normed_f16;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if (!is_inj) {
        const int row0 = rt * 16 + gid;
        const int row1 = row0 + 8;
        const int8_t* w0_ptr = down_i8 + static_cast<size_t>(row0) * K;
        const int8_t* w1_ptr = down_i8 + static_cast<size_t>(row1) * K;
        #pragma unroll
        for (int k = 0; k < K_WARP; k += 16) {
            const int kc = k_base + k + tid_g * 2;
            uint32_t a0 = ld_half2_from_i8(w0_ptr + kc);
            uint32_t a2 = ld_half2_from_i8(w0_ptr + kc + 8);
            uint32_t a1 = ld_half2_from_i8(w1_ptr + kc);
            uint32_t a3 = ld_half2_from_i8(w1_ptr + kc + 8);
            uint32_t b0 = valid_b ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + kc))     : 0u;
            uint32_t b1 = valid_b ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + kc + 8)) : 0u;
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        const int stream_idx = (ks * 4) / K_SPLITS;
        const float sc0 = down_scale[row0 * 4 + stream_idx];
        const float sc1 = down_scale[row1 * 4 + stream_idx];
        d0 *= sc0; d1 *= sc0; d2 *= sc1; d3 *= sc1;
    } else {
        const bool vr0 = (gid < 4);
        const half* w0_ptr = vr0 ? (inject_w + static_cast<size_t>(gid) * K) : inject_w;
        #pragma unroll
        for (int k = 0; k < K_WARP; k += 16) {
            const int kc = k_base + k + tid_g * 2;
            uint32_t a0 = vr0 ? __ldg(reinterpret_cast<const uint32_t*>(w0_ptr + kc))     : 0u;
            uint32_t a2 = vr0 ? __ldg(reinterpret_cast<const uint32_t*>(w0_ptr + kc + 8)) : 0u;
            uint32_t b0 = valid_b ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + kc))     : 0u;
            uint32_t b1 = valid_b ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + kc + 8)) : 0u;
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
        }
    }
    const int m0 = tid_g * 2;
    const int m1 = m0 + 1;
    if (m0 < M_act) { s_w[warp][m0][gid] = d0; s_w[warp][m0][gid + 8] = d2; }
    if (m1 < M_act) { s_w[warp][m1][gid] = d1; s_w[warp][m1][gid + 8] = d3; }
#endif
    __syncthreads();

    for (int idx = threadIdx.x; idx < M_act * 16; idx += 128) {
        const int m  = idx >> 4;
        const int r  = idx & 15;
        const int gr = rt * 16 + r;
        if (gr < 260) {
            partials[(ks * M_act + m) * 260 + gr] =
                s_w[0][m][r] + s_w[1][m][r] + s_w[2][m][r] + s_w[3][m][r];
        }
    }
}

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
__device__ __forceinline__ wmma_hv_t ld_wmma_hv_i4(
    const uint8_t* w_row_i4,
    const half* sc_row,
    int col,
    int hi
) {
#if defined(NEFON_HIP_WMMA_GFX12) || defined(__gfx1200__) || defined(__gfx1201__)
    const int c = col + hi * 8;
    const uint16_t s16 = __ldg(reinterpret_cast<const uint16_t*>(sc_row + (c >> 5)));
    const uint32_t s32 = static_cast<uint32_t>(s16) * 0x00010001u;
    const half2 s2 = *reinterpret_cast<const half2*>(&s32);
    const uint32_t w8 = __ldg(reinterpret_cast<const uint32_t*>(w_row_i4 + (c >> 1)));
    const uint32_t b = w8 ^ 0x88888888u;
    const uint32_t p0 = ((b & 0x000Fu) | ((b << 12) & 0x000F0000u)) | 0x64006400u;
    const uint32_t p1 = (((b >> 8) & 0x000Fu) | ((b << 4) & 0x000F0000u)) | 0x64006400u;
    const uint32_t p2 = (((b >> 16) & 0x000Fu) | ((b >> 4) & 0x000F0000u)) | 0x64006400u;
    const uint32_t p3 = (((b >> 24) & 0x000Fu) | ((b >> 12) & 0x000F0000u)) | 0x64006400u;
    const uint32_t c1032_u = 0x64086408u;
    const half2 h1032 = *reinterpret_cast<const half2*>(&c1032_u);
    const half2 h0 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&p0), h1032), s2);
    const half2 h1 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&p1), h1032), s2);
    const half2 h2 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&p2), h1032), s2);
    const half2 h3 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&p3), h1032), s2);
    const _Float16* f0 = reinterpret_cast<const _Float16*>(&h0);
    const _Float16* f1 = reinterpret_cast<const _Float16*>(&h1);
    const _Float16* f2 = reinterpret_cast<const _Float16*>(&h2);
    const _Float16* f3 = reinterpret_cast<const _Float16*>(&h3);
    wmma_hv_t v = {f0[0], f0[1], f1[0], f1[1], f2[0], f2[1], f3[0], f3[1]};
    return v;
#else
    (void)hi;
    const uint16_t s16 = __ldg(reinterpret_cast<const uint16_t*>(sc_row + (col >> 5)));
    const uint32_t s32 = static_cast<uint32_t>(s16) * 0x00010001u;
    const half2 s2 = *reinterpret_cast<const half2*>(&s32);
    const uint2 w16 = __ldg(reinterpret_cast<const uint2*>(w_row_i4 + (col >> 1)));
    const uint32_t c1032_u = 0x64086408u;
    const half2 h1032 = *reinterpret_cast<const half2*>(&c1032_u);
    auto unpack4_scaled = [&](uint32_t w8, half2& h0, half2& h1, half2& h2, half2& h3) {
        const uint32_t b = w8 ^ 0x88888888u;
        const uint32_t p0 = ((b & 0x000Fu) | ((b << 12) & 0x000F0000u)) | 0x64006400u;
        const uint32_t p1 = (((b >> 8) & 0x000Fu) | ((b << 4) & 0x000F0000u)) | 0x64006400u;
        const uint32_t p2 = (((b >> 16) & 0x000Fu) | ((b >> 4) & 0x000F0000u)) | 0x64006400u;
        const uint32_t p3 = (((b >> 24) & 0x000Fu) | ((b >> 12) & 0x000F0000u)) | 0x64006400u;
        h0 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&p0), h1032), s2);
        h1 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&p1), h1032), s2);
        h2 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&p2), h1032), s2);
        h3 = __hmul2(__hsub2(*reinterpret_cast<const half2*>(&p3), h1032), s2);
    };
    half2 h0, h1, h2, h3, h4, h5, h6, h7;
    unpack4_scaled(w16.x, h0, h1, h2, h3);
    unpack4_scaled(w16.y, h4, h5, h6, h7);
    const _Float16* f0 = reinterpret_cast<const _Float16*>(&h0);
    const _Float16* f1 = reinterpret_cast<const _Float16*>(&h1);
    const _Float16* f2 = reinterpret_cast<const _Float16*>(&h2);
    const _Float16* f3 = reinterpret_cast<const _Float16*>(&h3);
    const _Float16* f4 = reinterpret_cast<const _Float16*>(&h4);
    const _Float16* f5 = reinterpret_cast<const _Float16*>(&h5);
    const _Float16* f6 = reinterpret_cast<const _Float16*>(&h6);
    const _Float16* f7 = reinterpret_cast<const _Float16*>(&h7);
    wmma_hv_t v = {
        f0[0], f0[1], f1[0], f1[1], f2[0], f2[1], f3[0], f3[1],
        f4[0], f4[1], f5[0], f5[1], f6[0], f6[1], f7[0], f7[1]
    };
    return v;
#endif
}
#else
__device__ __forceinline__ uint32_t ld_half2_from_i4(
    const uint8_t* w_row_i4,
    const half* sc_row,
    int col
) {
    const uint8_t b = __ldg(w_row_i4 + (col >> 1));
    const uint16_t s16 = __ldg(reinterpret_cast<const uint16_t*>(sc_row + (col >> 5)));
    const uint32_t s32 = static_cast<uint32_t>(s16) * 0x00010001u;
    const uint32_t bx = static_cast<uint32_t>(b) ^ 0x88u;
    const uint32_t p = ((bx & 0x0Fu) | ((bx << 12) & 0x000F0000u)) | 0x64006400u;
    const uint32_t c1032_u = 0x64086408u;
    const half2 h = __hmul2(
        __hsub2(*reinterpret_cast<const half2*>(&p), *reinterpret_cast<const half2*>(&c1032_u)),
        *reinterpret_cast<const half2*>(&s32));
    return *reinterpret_cast<const uint32_t*>(&h);
}
#endif

template <int M_CAP, int K_SPLITS = 0>
__global__ __launch_bounds__(256)
void gr_up_mma_i8_128cta_fused_kernel(
    const half* __restrict__ t_f16,       // [M, 256] (used when K_SPLITS == 0)
    const int8_t* __restrict__ up_i8,     // [4, 2048, 256]
    const float* __restrict__ up_scale,   // [4, 2048]
    const half* __restrict__ normed_f16,  // [M, 4, 2048]
    half* __restrict__ mixed_f16,         // [M, 2048]
    const float* __restrict__ partials     = nullptr, // [K_SPLITS, M, 260] (used when K_SPLITS > 0)
    float* __restrict__ post_out_f32       = nullptr, // [M, 4] or nullptr
    int M_act                              = M_CAP
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE; // 2048
    constexpr int R = ModelConfig::HC_RANK;     // 256
    const int d_base = blockIdx.x * 16;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int h      = warp >> 1;
    const int kh     = warp & 1;
    const int gid    = lane >> 2;
    const int tid_g  = lane & 3;
    const int k_base = kh * 128;

    __shared__ half  s_t[K_SPLITS > 0 ? M_CAP : 1][K_SPLITS > 0 ? 256 : 1];
    __shared__ float s_g[4][2][M_CAP][16];

    if constexpr (K_SPLITS > 0) {
        for (int m = 0; m < M_act; ++m) {
            float tot = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < K_SPLITS; ++ks) {
                tot += __ldg(partials + (ks * M_act + m) * 260 + tid);
            }
            const float sc = tot * 0.25f;
            s_t[m][tid] = __float2half(sc / (1.0f + __expf(-sc)));
        }
        if (blockIdx.x == 0 && post_out_f32 != nullptr && tid < M_act * 4) {
            const int m = tid >> 2;
            const int r = tid & 3;
            float tot = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < K_SPLITS; ++ks) {
                tot += __ldg(partials + (ks * M_act + m) * 260 + 256 + r);
            }
            const float sc = tot * 0.25f;
            post_out_f32[m * 4 + r] = 2.0f / (1.0f + __expf(-sc));
        }
        __syncthreads();
    }

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    {
        const int l16 = lane & 15;
        const int hi  = lane >> 4;
        const int8_t* w_ptr = up_i8 + (static_cast<size_t>(h) * D + d_base + l16) * R;
        const bool vb = (l16 < M_act);
        const half* t_wptr = (K_SPLITS > 0)
            ? (vb ? &s_t[l16][0] : &s_t[0][0])
            : (vb ? (t_f16 + static_cast<size_t>(l16) * R) : t_f16);
        wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const wmma_hv_t zero_hv = {};
        #pragma unroll
        for (int k = 0; k < 128; k += 16) {
            const wmma_hv_t a_hv = ld_wmma_hv_i8(w_ptr + k_base + k, hi);
            const wmma_hv_t b_hv = vb
                ? ((K_SPLITS > 0) ? ld_wmma_hv_smem(t_wptr + k_base + k, hi) : ld_wmma_hv(t_wptr + k_base + k, hi))
                : zero_hv;
            wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
        }
        if (vb) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d_loc = wmma_acc_row(j, hi);
                s_g[h][kh][l16][d_loc] = wacc[j] * up_scale[static_cast<size_t>(h) * D + d_base + d_loc];
            }
        }
    }
#else
    const int8_t* w0_ptr = up_i8 + (static_cast<size_t>(h) * D + d_base + gid) * R;
    const int8_t* w1_ptr = up_i8 + (static_cast<size_t>(h) * D + d_base + gid + 8) * R;
    const bool valid_b = (gid < M_act);
    const half* t_ptr  = (K_SPLITS > 0)
        ? (valid_b ? &s_t[gid][0] : &s_t[0][0])
        : (valid_b ? (t_f16 + static_cast<size_t>(gid) * R) : t_f16);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 128; k += 16) {
        const int kc = k_base + k + tid_g * 2;
        uint32_t a0 = ld_half2_from_i8(w0_ptr + kc);
        uint32_t a2 = ld_half2_from_i8(w0_ptr + kc + 8);
        uint32_t a1 = ld_half2_from_i8(w1_ptr + kc);
        uint32_t a3 = ld_half2_from_i8(w1_ptr + kc + 8);
        uint32_t b0 = valid_b ? ((K_SPLITS > 0) ? *reinterpret_cast<const uint32_t*>(t_ptr + kc) : __ldg(reinterpret_cast<const uint32_t*>(t_ptr + kc))) : 0u;
        uint32_t b1 = valid_b ? ((K_SPLITS > 0) ? *reinterpret_cast<const uint32_t*>(t_ptr + kc + 8) : __ldg(reinterpret_cast<const uint32_t*>(t_ptr + kc + 8))) : 0u;
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    const float sc0 = up_scale[static_cast<size_t>(h) * D + d_base + gid];
    const float sc1 = up_scale[static_cast<size_t>(h) * D + d_base + gid + 8];
    const int m0 = tid_g * 2;
    const int m1 = m0 + 1;
    if (m0 < M_act) { s_g[h][kh][m0][gid] = d0 * sc0; s_g[h][kh][m0][gid + 8] = d2 * sc1; }
    if (m1 < M_act) { s_g[h][kh][m1][gid] = d1 * sc0; s_g[h][kh][m1][gid + 8] = d3 * sc1; }
#endif
    __syncthreads();

    if (tid < M_act * 16) {
        const int m  = tid >> 4;
        const int dl = tid & 15;
        const int dc = d_base + dl;
        float sum = 0.0f;
        #pragma unroll
        for (int hh = 0; hh < 4; ++hh) {
            const float g = s_g[hh][0][m][dl] + s_g[hh][1][m][dl];
            sum = fmaf(1.0f / (1.0f + __expf(-g)), __half2float(__ldg(normed_f16 + (static_cast<size_t>(m) * 4 + hh) * D + dc)), sum);
        }
        mixed_f16[static_cast<size_t>(m) * D + dc] = __float2half(sum * 0.25f);
    }
}

__global__ __launch_bounds__(256)
void dequant_i8_grouped_to_f16_kernel(
    const int8_t* __restrict__ src_i8,
    const float* __restrict__ grp_scale,
    half* __restrict__ dst_f16,
    int total_vec8,
    int grp_div8)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec8) return;
    const int grp = idx / grp_div8;
    const float sc = __ldg(grp_scale + grp);
    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(src_i8) + idx);
    const int8_t* qb = reinterpret_cast<const int8_t*>(&qv);
    half2 h0 = __floats2half2_rn(float(qb[0]) * sc, float(qb[1]) * sc);
    half2 h1 = __floats2half2_rn(float(qb[2]) * sc, float(qb[3]) * sc);
    half2 h2 = __floats2half2_rn(float(qb[4]) * sc, float(qb[5]) * sc);
    half2 h3 = __floats2half2_rn(float(qb[6]) * sc, float(qb[7]) * sc);
    uint4 ov;
    ov.x = *reinterpret_cast<const uint32_t*>(&h0);
    ov.y = *reinterpret_cast<const uint32_t*>(&h1);
    ov.z = *reinterpret_cast<const uint32_t*>(&h2);
    ov.w = *reinterpret_cast<const uint32_t*>(&h3);
    reinterpret_cast<uint4*>(dst_f16)[idx] = ov;
}

__global__ __launch_bounds__(256)
void quantize_hc_f16_to_i8_kernel(
    const half* __restrict__ src_f16,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_scale,
    int group_size)
{
    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const half* sp = src_f16 + static_cast<size_t>(g) * group_size;
    int8_t* dp = dst_i8 + static_cast<size_t>(g) * group_size;

    float amax = 0.0f;
    for (int i = tid; i < group_size; i += 256) {
        amax = fmaxf(amax, fabsf(__half2float(sp[i])));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xFFFFFFFFu, amax, off));
    __shared__ float s_max[8];
    if ((tid & 31) == 0) s_max[tid >> 5] = amax;
    __syncthreads();
    if (tid < 8) {
        float v = s_max[tid];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFu, v, off));
        if (tid == 0) s_max[0] = v;
    }
    __syncthreads();

    const float gmax = s_max[0];
    const float sc   = (gmax > 1e-12f) ? (gmax / 127.0f) : 1.0f;
    const float inv  = (gmax > 1e-12f) ? (127.0f / gmax) : 0.0f;
    if (tid == 0) dst_scale[g] = sc;
    for (int i = tid; i < group_size; i += 256) {
        int q = __float2int_rn(__half2float(sp[i]) * inv);
        q = max(-127, min(127, q));
        dp[i] = static_cast<int8_t>(q);
    }
}

void launch_quantize_hc_f16_to_i8(
    const half* src_f16,
    int8_t* dst_i8,
    float* dst_scale,
    int num_groups,
    int group_size,
    cudaStream_t stream)
{
    if (num_groups <= 0 || group_size <= 0) return;
    quantize_hc_f16_to_i8_kernel<<<num_groups, 256, 0, stream>>>(src_f16, dst_i8, dst_scale, group_size);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// 4c. WHT-128 Block-Rotated Symmetric INT4 (g=32, [-7..+7]) Helpers, Quantizer & Kernels
// ============================================================================
__device__ __forceinline__ void unpack_i4x8_to_f16x2(
    uint32_t w8, half2& h0, half2& h1, half2& h2, half2& h3
) {
    const uint32_t b = w8 ^ 0x88888888u;
    const uint32_t p0 = ((b & 0x000Fu) | ((b << 12) & 0x000F0000u)) | 0x64006400u;
    const uint32_t p1 = (((b >> 8) & 0x000Fu) | ((b << 4) & 0x000F0000u)) | 0x64006400u;
    const uint32_t p2 = (((b >> 16) & 0x000Fu) | ((b >> 4) & 0x000F0000u)) | 0x64006400u;
    const uint32_t p3 = (((b >> 24) & 0x000Fu) | ((b >> 12) & 0x000F0000u)) | 0x64006400u;
    const uint32_t c1032_u = 0x64086408u; // half2(1032.0, 1032.0) = 1024 + 8
    const half2 h1032 = *reinterpret_cast<const half2*>(&c1032_u);
    h0 = __hsub2(*reinterpret_cast<const half2*>(&p0), h1032);
    h1 = __hsub2(*reinterpret_cast<const half2*>(&p1), h1032);
    h2 = __hsub2(*reinterpret_cast<const half2*>(&p2), h1032);
    h3 = __hsub2(*reinterpret_cast<const half2*>(&p3), h1032);
}

__device__ __forceinline__ void unpack_i4x4_to_f16x2(
    uint16_t w4, half2& h0, half2& h1
) {
    const uint32_t b = static_cast<uint32_t>(w4) ^ 0x8888u;
    const uint32_t p0 = ((b & 0x000Fu) | ((b << 12) & 0x000F0000u)) | 0x64006400u;
    const uint32_t p1 = (((b >> 8) & 0x000Fu) | ((b << 4) & 0x000F0000u)) | 0x64006400u;
    const uint32_t c1032_u = 0x64086408u;
    const half2 h1032 = *reinterpret_cast<const half2*>(&c1032_u);
    h0 = __hsub2(*reinterpret_cast<const half2*>(&p0), h1032);
    h1 = __hsub2(*reinterpret_cast<const half2*>(&p1), h1032);
}

__device__ __forceinline__ float dot8_unpacked_i4_f16(
    half2 w0, half2 w1, half2 w2, half2 w3, uint4 x8
) {
#if defined(__HIP_PLATFORM_AMD__)
    float acc = dot2_f16_acc(*reinterpret_cast<const uint32_t*>(&w0), x8.x, 0.0f);
    acc       = dot2_f16_acc(*reinterpret_cast<const uint32_t*>(&w1), x8.y, acc);
    acc       = dot2_f16_acc(*reinterpret_cast<const uint32_t*>(&w2), x8.z, acc);
    return      dot2_f16_acc(*reinterpret_cast<const uint32_t*>(&w3), x8.w, acc);
#else
    const float2 fw0 = __half22float2(w0);
    const float2 fw1 = __half22float2(w1);
    const float2 fw2 = __half22float2(w2);
    const float2 fw3 = __half22float2(w3);
    const float2 fx0 = __half22float2(*reinterpret_cast<const half2*>(&x8.x));
    const float2 fx1 = __half22float2(*reinterpret_cast<const half2*>(&x8.y));
    const float2 fx2 = __half22float2(*reinterpret_cast<const half2*>(&x8.z));
    const float2 fx3 = __half22float2(*reinterpret_cast<const half2*>(&x8.w));
    return fmaf(fw0.x, fx0.x, fmaf(fw0.y, fx0.y,
           fmaf(fw1.x, fx1.x, fmaf(fw1.y, fx1.y,
           fmaf(fw2.x, fx2.x, fmaf(fw2.y, fx2.y,
           fmaf(fw3.x, fx3.x, fw3.y * fx3.y)))))));
#endif
}

__device__ __forceinline__ float dot8_i4_f16(uint32_t w8, uint4 x8) {
    half2 h0, h1, h2, h3;
    unpack_i4x8_to_f16x2(w8, h0, h1, h2, h3);
    return dot8_unpacked_i4_f16(h0, h1, h2, h3, x8);
}

__device__ __forceinline__ float dot4_i4_f16(uint16_t w4, uint2 x4) {
    half2 h0, h1;
    unpack_i4x4_to_f16x2(w4, h0, h1);
#if defined(__HIP_PLATFORM_AMD__)
    float acc = dot2_f16_acc(*reinterpret_cast<const uint32_t*>(&h0), x4.x, 0.0f);
    return      dot2_f16_acc(*reinterpret_cast<const uint32_t*>(&h1), x4.y, acc);
#else
    const float2 fw0 = __half22float2(h0);
    const float2 fw1 = __half22float2(h1);
    const float2 fx0 = __half22float2(*reinterpret_cast<const half2*>(&x4.x));
    const float2 fx1 = __half22float2(*reinterpret_cast<const half2*>(&x4.y));
    return fmaf(fw0.x, fx0.x, fmaf(fw0.y, fx0.y, fmaf(fw1.x, fx1.x, fw1.y * fx1.y)));
#endif
}

__device__ __forceinline__ float dot8_f16_f32(uint4 w8, uint4 x8) {
#if defined(__HIP_PLATFORM_AMD__)
    float acc = dot2_f16_acc(w8.x, x8.x, 0.0f);
    acc       = dot2_f16_acc(w8.y, x8.y, acc);
    acc       = dot2_f16_acc(w8.z, x8.z, acc);
    return      dot2_f16_acc(w8.w, x8.w, acc);
#else
    const float2 fw0 = __half22float2(*reinterpret_cast<const half2*>(&w8.x));
    const float2 fw1 = __half22float2(*reinterpret_cast<const half2*>(&w8.y));
    const float2 fw2 = __half22float2(*reinterpret_cast<const half2*>(&w8.z));
    const float2 fw3 = __half22float2(*reinterpret_cast<const half2*>(&w8.w));
    const float2 fx0 = __half22float2(*reinterpret_cast<const half2*>(&x8.x));
    const float2 fx1 = __half22float2(*reinterpret_cast<const half2*>(&x8.y));
    const float2 fx2 = __half22float2(*reinterpret_cast<const half2*>(&x8.z));
    const float2 fx3 = __half22float2(*reinterpret_cast<const half2*>(&x8.w));
    return fmaf(fw0.x, fx0.x, fmaf(fw0.y, fx0.y,
           fmaf(fw1.x, fx1.x, fmaf(fw1.y, fx1.y,
           fmaf(fw2.x, fx2.x, fmaf(fw2.y, fx2.y,
           fmaf(fw3.x, fx3.x, fw3.y * fx3.y)))))));
#endif
}

// 1 warp per 128-element WHT block; each 8-lane sub-group (lane & 7) owns one 32-element quant group.
__global__ __launch_bounds__(256)
void quantize_hc_f16_to_rot_i4_kernel(
    const half* __restrict__ src_f16,
    uint8_t* __restrict__ dst_i4,
    half* __restrict__ dst_scale,
    int rows,
    int cols
) {
    const int k_blocks = cols >> 7;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= rows * k_blocks) return;

    const int row = warp_global / k_blocks;
    const int kb = warp_global - row * k_blocks;
    const int lane = threadIdx.x & 31;
    const int col = (kb << 7) + (lane << 2);

    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(src_f16 + static_cast<size_t>(row) * cols + col));
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
    float v0 = f0.x, v1 = f0.y, v2 = f1.x, v3 = f1.y;
    wht128_warp_f32(v0, v1, v2, v3, lane);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }

    half best_sc_h = __float2half(1.0f);
    int q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    if (amax > 1e-12f) {
        bool has_best = false;
        float best_err = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float ratio = 1.0f - 0.02f * static_cast<float>(k); // 1.00 .. 0.70
            const half sc_h = __float2half_rn((amax * ratio) / 7.0f);
            const float sc = __half2float(sc_h);
            if (sc <= 0.0f) continue;
            const float inv = 1.0f / sc;
            const int c0 = max(-7, min(7, __float2int_rn(v0 * inv)));
            const int c1 = max(-7, min(7, __float2int_rn(v1 * inv)));
            const int c2 = max(-7, min(7, __float2int_rn(v2 * inv)));
            const int c3 = max(-7, min(7, __float2int_rn(v3 * inv)));
            const float e0 = v0 - static_cast<float>(c0) * sc;
            const float e1 = v1 - static_cast<float>(c1) * sc;
            const float e2 = v2 - static_cast<float>(c2) * sc;
            const float e3 = v3 - static_cast<float>(c3) * sc;
            float err = e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                err += __shfl_xor_sync(0xFFFFFFFFu, err, off);
            }
            if (!has_best || err < best_err) {
                has_best = true;
                best_err = err;
                best_sc_h = sc_h;
                q0 = c0; q1 = c1; q2 = c2; q3 = c3;
            }
        }
        if (!has_best) {
            best_sc_h = __float2half_rn(amax / 7.0f);
            const float sc = __half2float(best_sc_h);
            if (sc > 0.0f) {
                const float inv = 1.0f / sc;
                q0 = max(-7, min(7, __float2int_rn(v0 * inv)));
                q1 = max(-7, min(7, __float2int_rn(v1 * inv)));
                q2 = max(-7, min(7, __float2int_rn(v2 * inv)));
                q3 = max(-7, min(7, __float2int_rn(v3 * inv)));
            }
        }
    }

    const uint8_t b0 = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
    const uint8_t b1 = static_cast<uint8_t>((q2 & 0x0F) | ((q3 & 0x0F) << 4));
    const uint16_t packed16 = static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
    const size_t out_u16_off = (static_cast<size_t>(row) * (cols >> 1) + (static_cast<size_t>(kb) << 6)) >> 1;
    reinterpret_cast<uint16_t*>(dst_i4)[out_u16_off + lane] = packed16;
    if ((lane & 7) == 0) {
        dst_scale[static_cast<size_t>(row) * (cols >> 5) + (kb << 2) + (lane >> 3)] = best_sc_h;
    }
}

void quantize_hc_f16_to_rot_i4(
    const half* src_f16,
    uint8_t* dst_i4,
    half* dst_scale,
    int rows,
    int cols,
    cudaStream_t stream
) {
    if (rows <= 0 || cols <= 0) return;
    if ((cols & 127) != 0) {
        throw std::invalid_argument("quantize_hc_f16_to_rot_i4: cols must be a multiple of 128");
    }
    const int total_warps = rows * (cols >> 7);
    const int blocks = (total_warps + 7) / 8;
    quantize_hc_f16_to_rot_i4_kernel<<<blocks, 256, 0, stream>>>(src_f16, dst_i4, dst_scale, rows, cols);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ __launch_bounds__(256)
void hc_wht128_f16_kernel(
    const half* __restrict__ src,
    half* __restrict__ dst,
    int M,
    int K
) {
    const int k_blocks = K >> 7;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= M * k_blocks) return;

    const int m = warp_global / k_blocks;
    const int kb = warp_global - m * k_blocks;
    const int lane = threadIdx.x & 31;
    const int col = (kb << 7) + (lane << 2);
    const size_t idx = static_cast<size_t>(m) * K + col;

    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(src + idx));
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&xv.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&xv.y));
    float v0 = f0.x, v1 = f0.y, v2 = f1.x, v3 = f1.y;
    wht128_warp_f32(v0, v1, v2, v3, lane);

    const half2 o0 = __floats2half2_rn(v0, v1);
    const half2 o1 = __floats2half2_rn(v2, v3);
    uint2 ov;
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(dst + idx) = ov;
}

__global__ __launch_bounds__(128)
void gr_down_inject_m1_i4_128t_kernel(
    const half* __restrict__ normed_f16,     // [8192] unrotated (for inject)
    const half* __restrict__ normed_rot_f16, // [8192] WHT-128 rotated (for down_i4)
    const uint8_t* __restrict__ down_i4,     // [256, 4096]
    const half* __restrict__ down_i4_scale,  // [256, 256]
    const half* __restrict__ inject_w,       // [4, 8192] or nullptr
    half* __restrict__ t_out_f16,            // [256]
    float* __restrict__ post_out_f32         // [4] or nullptr
) {
    constexpr int K = ModelConfig::HC_FLAT_DIM; // 8192
    const int row = blockIdx.x;  // 0..255 = down (INT4), 256..259 = inject (FP16)
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float acc = 0.0f;
    if (row < 256) {
        const uint8_t* w_row = down_i4 + static_cast<size_t>(row) * (K >> 1);
        const half* sc_row   = down_i4_scale + static_cast<size_t>(row) * (K >> 5);
        #pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            const int col = pass * 1024 + tid * 8;
            const uint32_t w8 = __ldg(reinterpret_cast<const uint32_t*>(w_row + (col >> 1)));
            const uint4 x8    = __ldg(reinterpret_cast<const uint4*>(normed_rot_f16 + col));
            const float sc    = __half2float(__ldg(sc_row + (col >> 5)));
            acc = fmaf(dot8_i4_f16(w8, x8), sc, acc);
        }
    } else {
        const half* w_row = inject_w + static_cast<size_t>(row - 256) * K;
        #pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            const int col = pass * 1024 + tid * 8;
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + col));
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(normed_f16 + col));
            acc += dot8_f16_f32(wv, xv);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ float s_red[4];
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();

    if (tid == 0) {
        const float scaled = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * 0.25f;
        if (row < 256) {
            t_out_f16[row] = __float2half(scaled / (1.0f + __expf(-scaled)));
        } else if (post_out_f32 != nullptr) {
            post_out_f32[row - 256] = 2.0f / (1.0f + __expf(-scaled));
        }
    }
}

__global__ __launch_bounds__(256)
void gr_up_m1_i4_256cta_kernel(
    const half* __restrict__ t_f16,          // [256] unrotated
    const uint8_t* __restrict__ up_i4,       // [4, 2048, 128]
    const half* __restrict__ up_i4_scale,    // [4, 2048, 8]
    const float* __restrict__ normed_f32,    // [4, 2048]
    half* __restrict__ mixed_f16             // [2048]
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE; // 2048
    constexpr int R = ModelConfig::HC_RANK;     // 256

    const int d_base = blockIdx.x * 8;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int d_pair = (warp >> 1) * 2; // 0, 2, 4, 6
    const int h_pair = warp & 1;        // 0 -> streams 0,1; 1 -> streams 2,3
    const int d0     = d_base + d_pair;
    const int d1     = d0 + 1;

    uint2 xv0, xv1;
    {
        const uint2 tv0 = __ldg(reinterpret_cast<const uint2*>(t_f16 + lane * 4));
        const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&tv0.x));
        const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&tv0.y));
        float u0 = a0.x, u1 = a0.y, u2 = a1.x, u3 = a1.y;
        wht128_warp_f32(u0, u1, u2, u3, lane);
        const half2 h0 = __floats2half2_rn(u0, u1);
        const half2 h1 = __floats2half2_rn(u2, u3);
        xv0.x = *reinterpret_cast<const uint32_t*>(&h0);
        xv0.y = *reinterpret_cast<const uint32_t*>(&h1);
    }
    {
        const uint2 tv1 = __ldg(reinterpret_cast<const uint2*>(t_f16 + 128 + lane * 4));
        const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&tv1.x));
        const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&tv1.y));
        float u0 = a0.x, u1 = a0.y, u2 = a1.x, u3 = a1.y;
        wht128_warp_f32(u0, u1, u2, u3, lane);
        const half2 h0 = __floats2half2_rn(u0, u1);
        const half2 h1 = __floats2half2_rn(u2, u3);
        xv1.x = *reinterpret_cast<const uint32_t*>(&h0);
        xv1.y = *reinterpret_cast<const uint32_t*>(&h1);
    }

    auto eval_row = [&](size_t row) -> float {
        const uint8_t* wp = up_i4 + row * (R >> 1);
        const half* sp    = up_i4_scale + row * (R >> 5);
        const uint16_t w0 = __ldg(reinterpret_cast<const uint16_t*>(wp + lane * 2));
        const uint16_t w1 = __ldg(reinterpret_cast<const uint16_t*>(wp + 64 + lane * 2));
        const float sc0   = __half2float(__ldg(sp + (lane >> 3)));
        const float sc1   = __half2float(__ldg(sp + 4 + (lane >> 3)));
        return fmaf(dot4_i4_f16(w0, xv0), sc0, dot4_i4_f16(w1, xv1) * sc1);
    };

    const size_t row00 = static_cast<size_t>(h_pair * 2 + 0) * D + d0;
    const size_t row01 = static_cast<size_t>(h_pair * 2 + 1) * D + d0;
    const size_t row10 = static_cast<size_t>(h_pair * 2 + 0) * D + d1;
    const size_t row11 = static_cast<size_t>(h_pair * 2 + 1) * D + d1;

    float g00 = eval_row(row00);
    float g01 = eval_row(row01);
    float g10 = eval_row(row10);
    float g11 = eval_row(row11);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g00 += __shfl_down_sync(0xFFFFFFFFu, g00, off);
        g01 += __shfl_down_sync(0xFFFFFFFFu, g01, off);
        g10 += __shfl_down_sync(0xFFFFFFFFu, g10, off);
        g11 += __shfl_down_sync(0xFFFFFFFFu, g11, off);
    }

    __shared__ float s_gate[8][4];
    if (lane == 0) {
        s_gate[d_pair + 0][h_pair * 2 + 0] = 1.0f / (1.0f + __expf(-g00));
        s_gate[d_pair + 0][h_pair * 2 + 1] = 1.0f / (1.0f + __expf(-g01));
        s_gate[d_pair + 1][h_pair * 2 + 0] = 1.0f / (1.0f + __expf(-g10));
        s_gate[d_pair + 1][h_pair * 2 + 1] = 1.0f / (1.0f + __expf(-g11));
    }
    __syncthreads();

    if (tid < 8) {
        const int dc = d_base + tid;
        float mix = s_gate[tid][0] * __ldg(normed_f32 + 0 * D + dc)
                  + s_gate[tid][1] * __ldg(normed_f32 + 1 * D + dc)
                  + s_gate[tid][2] * __ldg(normed_f32 + 2 * D + dc)
                  + s_gate[tid][3] * __ldg(normed_f32 + 3 * D + dc);
        mixed_f16[dc] = __float2half(mix * 0.25f);
    }
}

template <int M_CAP, int K_SPLITS>
__global__ __launch_bounds__(128)
void gr_down_inject_mma_i4_kernel(
    const half* __restrict__ normed_f16,     // [M, 8192] unrotated (for inject)
    const half* __restrict__ normed_rot_f16, // [M, 8192] WHT-128 rotated (for down_i4)
    const uint8_t* __restrict__ down_i4,     // [256, 4096]
    const half* __restrict__ down_i4_scale,  // [256, 256]
    const half* __restrict__ inject_w,       // [4, 8192] or nullptr
    float* __restrict__ partials,            // [K_SPLITS, M, 260]
    int M_act = M_CAP
) {
    constexpr int K = ModelConfig::HC_FLAT_DIM; // 8192
    constexpr int K_CTA = K / K_SPLITS;
    constexpr int K_WARP = K_CTA / 4;

    const int rt   = blockIdx.x; // 0..15 = down (INT4), 16 = inject (FP16)
    const int ks   = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid_g = lane & 3;
    const int k_base = ks * K_CTA + warp * K_WARP;

    const bool is_inj = (rt == 16);
    __shared__ float s_w[4][M_CAP][16];
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    {
        const int l16 = lane & 15;
        const int hi  = lane >> 4;
        const bool vr = !is_inj || (l16 < 4);
        const bool vb = (l16 < M_act);
        wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const wmma_hv_t zero_hv = {};
        if (!is_inj) {
            const int r = rt * 16 + l16;
            const uint8_t* w_i4 = down_i4 + static_cast<size_t>(r) * (K >> 1);
            const half*    w_sc = down_i4_scale + static_cast<size_t>(r) * (K >> 5);
            const half* x_wptr  = vb ? (normed_rot_f16 + static_cast<size_t>(l16) * K) : normed_rot_f16;
            #pragma unroll
            for (int k = 0; k < K_WARP; k += 16) {
                const wmma_hv_t a_hv = ld_wmma_hv_i4(w_i4, w_sc, k_base + k, hi);
                const wmma_hv_t b_hv = vb ? ld_wmma_hv(x_wptr + k_base + k, hi) : zero_hv;
                wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
            }
            if (vb) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s_w[warp][l16][wmma_acc_row(j, hi)] = wacc[j];
                }
            }
        } else {
            const half* w_ptr  = vr ? (inject_w + static_cast<size_t>(l16) * K) : inject_w;
            const half* x_wptr = vb ? (normed_f16 + static_cast<size_t>(l16) * K) : normed_f16;
            #pragma unroll
            for (int k = 0; k < K_WARP; k += 16) {
                const wmma_hv_t a_hv = vr ? ld_wmma_hv(w_ptr + k_base + k, hi) : zero_hv;
                const wmma_hv_t b_hv = vb ? ld_wmma_hv(x_wptr + k_base + k, hi) : zero_hv;
                wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
            }
            if (vb) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) s_w[warp][l16][wmma_acc_row(j, hi)] = wacc[j];
            }
        }
    }
#else
    const bool valid_b = (gid < M_act);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if (!is_inj) {
        const int row0 = rt * 16 + gid;
        const int row1 = row0 + 8;
        const uint8_t* w0_i4 = down_i4 + static_cast<size_t>(row0) * (K >> 1);
        const uint8_t* w1_i4 = down_i4 + static_cast<size_t>(row1) * (K >> 1);
        const half* sc0_ptr  = down_i4_scale + static_cast<size_t>(row0) * (K >> 5);
        const half* sc1_ptr  = down_i4_scale + static_cast<size_t>(row1) * (K >> 5);
        const half* x_ptr    = valid_b ? (normed_rot_f16 + static_cast<size_t>(gid) * K) : normed_rot_f16;
        #pragma unroll
        for (int k = 0; k < K_WARP; k += 16) {
            const int kc = k_base + k + tid_g * 2;
            uint32_t a0 = ld_half2_from_i4(w0_i4, sc0_ptr, kc);
            uint32_t a2 = ld_half2_from_i4(w0_i4, sc0_ptr, kc + 8);
            uint32_t a1 = ld_half2_from_i4(w1_i4, sc1_ptr, kc);
            uint32_t a3 = ld_half2_from_i4(w1_i4, sc1_ptr, kc + 8);
            uint32_t b0 = valid_b ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + kc))     : 0u;
            uint32_t b1 = valid_b ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + kc + 8)) : 0u;
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
    } else {
        const bool vr0 = (gid < 4);
        const half* w0_ptr = vr0 ? (inject_w + static_cast<size_t>(gid) * K) : inject_w;
        const half* x_ptr  = valid_b ? (normed_f16 + static_cast<size_t>(gid) * K) : normed_f16;
        #pragma unroll
        for (int k = 0; k < K_WARP; k += 16) {
            const int kc = k_base + k + tid_g * 2;
            uint32_t a0 = vr0 ? __ldg(reinterpret_cast<const uint32_t*>(w0_ptr + kc))     : 0u;
            uint32_t a2 = vr0 ? __ldg(reinterpret_cast<const uint32_t*>(w0_ptr + kc + 8)) : 0u;
            uint32_t b0 = valid_b ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + kc))     : 0u;
            uint32_t b1 = valid_b ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + kc + 8)) : 0u;
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
        }
    }
    const int m0 = tid_g * 2;
    const int m1 = m0 + 1;
    if (m0 < M_act) { s_w[warp][m0][gid] = d0; s_w[warp][m0][gid + 8] = d2; }
    if (m1 < M_act) { s_w[warp][m1][gid] = d1; s_w[warp][m1][gid + 8] = d3; }
#endif
    __syncthreads();

    for (int idx = threadIdx.x; idx < M_act * 16; idx += 128) {
        const int m  = idx >> 4;
        const int r  = idx & 15;
        const int gr = rt * 16 + r;
        if (gr < 260) {
            float tot = s_w[0][m][r] + s_w[1][m][r] + s_w[2][m][r] + s_w[3][m][r];
            partials[(ks * M_act + m) * 260 + gr] = tot;
        }
    }
}

template <int M_CAP, int K_SPLITS>
__global__ __launch_bounds__(256)
void gr_up_mma_i4_128cta_fused_kernel(
    const uint8_t* __restrict__ up_i4,    // [4, 2048, 128]
    const half* __restrict__ up_i4_scale, // [4, 2048, 8]
    const half* __restrict__ normed_f16,  // [M, 4, 2048]
    half* __restrict__ mixed_f16,         // [M, 2048]
    const float* __restrict__ partials,   // [K_SPLITS, M, 260]
    float* __restrict__ post_out_f32 = nullptr,
    int M_act = M_CAP
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE; // 2048
    constexpr int R = ModelConfig::HC_RANK;     // 256
    const int d_base = blockIdx.x * 16;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int h      = warp >> 1;
    const int kh     = warp & 1;
    const int gid    = lane >> 2;
    const int tid_g  = lane & 3;
    const int k_base = kh * 128;

    __align__(16) __shared__ half s_t[M_CAP][R];       // max 8 * 256 * 2 = 4 KiB
    __shared__ float s_g[4][2][M_CAP][16];             // max 4 * 2 * 8 * 16 * 4 = 4 KiB

    for (int m = 0; m < M_act; ++m) {
        float tot = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < K_SPLITS; ++ks) {
            tot += __ldg(partials + (ks * M_act + m) * 260 + tid);
        }
        const float sc = tot * 0.25f;
        s_t[m][tid] = __float2half(sc / (1.0f + __expf(-sc)));
    }
    if (blockIdx.x == 0 && post_out_f32 != nullptr && tid < M_act * 4) {
        const int m = tid >> 2;
        const int r = tid & 3;
        float tot = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < K_SPLITS; ++ks) {
            tot += __ldg(partials + (ks * M_act + m) * 260 + 256 + r);
        }
        const float sc = tot * 0.25f;
        post_out_f32[m * 4 + r] = 2.0f / (1.0f + __expf(-sc));
    }
    __syncthreads();

    for (int blk = warp; blk < M_act * 2; blk += 8) {
        const int m_idx = blk >> 1;
        const int b_idx = blk & 1;
        const int off   = b_idx * 128 + lane * 4;
        const uint2 tv  = *reinterpret_cast<const uint2*>(&s_t[m_idx][off]);
        const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&tv.x));
        const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&tv.y));
        float v0 = a0.x, v1 = a0.y, v2 = a1.x, v3 = a1.y;
        wht128_warp_f32(v0, v1, v2, v3, lane);
        const half2 o0 = __floats2half2_rn(v0, v1);
        const half2 o1 = __floats2half2_rn(v2, v3);
        uint2 ov;
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(&s_t[m_idx][off]) = ov;
    }
    __syncthreads();

#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    {
        const int l16 = lane & 15;
        const int hi  = lane >> 4;
        const size_t row_off = static_cast<size_t>(h) * D + d_base + l16;
        const uint8_t* w_i4  = up_i4 + row_off * (R >> 1);
        const half*    w_sc  = up_i4_scale + row_off * (R >> 5);
        const bool vb = (l16 < M_act);
        const half* t_wptr = vb ? &s_t[l16][0] : &s_t[0][0];
        wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const wmma_hv_t zero_hv = {};
        #pragma unroll
        for (int k = 0; k < 128; k += 16) {
            const wmma_hv_t a_hv = ld_wmma_hv_i4(w_i4, w_sc, k_base + k, hi);
            const wmma_hv_t b_hv = vb ? ld_wmma_hv_smem(t_wptr + k_base + k, hi) : zero_hv;
            wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
        }
        if (vb) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                s_g[h][kh][l16][wmma_acc_row(j, hi)] = wacc[j];
            }
        }
    }
#else
    const size_t row0 = static_cast<size_t>(h) * D + d_base + gid;
    const size_t row1 = row0 + 8;
    const uint8_t* w0_i4 = up_i4 + row0 * (R >> 1);
    const uint8_t* w1_i4 = up_i4 + row1 * (R >> 1);
    const half* sc0_ptr  = up_i4_scale + row0 * (R >> 5);
    const half* sc1_ptr  = up_i4_scale + row1 * (R >> 5);
    const bool valid_b   = (gid < M_act);
    const half* t_ptr    = valid_b ? &s_t[gid][0] : &s_t[0][0];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 128; k += 16) {
        const int kc = k_base + k + tid_g * 2;
        uint32_t a0 = ld_half2_from_i4(w0_i4, sc0_ptr, kc);
        uint32_t a2 = ld_half2_from_i4(w0_i4, sc0_ptr, kc + 8);
        uint32_t a1 = ld_half2_from_i4(w1_i4, sc1_ptr, kc);
        uint32_t a3 = ld_half2_from_i4(w1_i4, sc1_ptr, kc + 8);
        uint32_t b0 = valid_b ? *reinterpret_cast<const uint32_t*>(t_ptr + kc)     : 0u;
        uint32_t b1 = valid_b ? *reinterpret_cast<const uint32_t*>(t_ptr + kc + 8) : 0u;
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }
    const int m0 = tid_g * 2;
    const int m1 = m0 + 1;
    if (m0 < M_act) { s_g[h][kh][m0][gid] = d0; s_g[h][kh][m0][gid + 8] = d2; }
    if (m1 < M_act) { s_g[h][kh][m1][gid] = d1; s_g[h][kh][m1][gid + 8] = d3; }
#endif
    __syncthreads();

    if (tid < M_act * 16) {
        const int m  = tid >> 4;
        const int dl = tid & 15;
        const int dc = d_base + dl;
        float sum = 0.0f;
        #pragma unroll
        for (int hh = 0; hh < 4; ++hh) {
            const float g = s_g[hh][0][m][dl] + s_g[hh][1][m][dl];
            sum = fmaf(1.0f / (1.0f + __expf(-g)), __half2float(__ldg(normed_f16 + (static_cast<size_t>(m) * 4 + hh) * D + dc)), sum);
        }
        mixed_f16[static_cast<size_t>(m) * D + dc] = __float2half(sum * 0.25f);
    }
}

__global__ __launch_bounds__(256)
void dequant_i4_g32_to_f16_kernel(
    const uint8_t* __restrict__ src_i4,
    const half* __restrict__ grp_scale,
    half* __restrict__ dst_f16,
    int total_vec8
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec8) return;
    const int grp = idx >> 2; // 32 elements per group = 4 vec8 chunks
    const float sc = __half2float(__ldg(grp_scale + grp));
    const uint32_t q8 = __ldg(reinterpret_cast<const uint32_t*>(src_i4) + idx);
    half2 h0, h1, h2, h3;
    unpack_i4x8_to_f16x2(q8, h0, h1, h2, h3);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    const float2 f2 = __half22float2(h2);
    const float2 f3 = __half22float2(h3);
    const half2 o0 = __floats2half2_rn(f0.x * sc, f0.y * sc);
    const half2 o1 = __floats2half2_rn(f1.x * sc, f1.y * sc);
    const half2 o2 = __floats2half2_rn(f2.x * sc, f2.y * sc);
    const half2 o3 = __floats2half2_rn(f3.x * sc, f3.y * sc);
    uint4 ov;
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
    ov.z = *reinterpret_cast<const uint32_t*>(&o2);
    ov.w = *reinterpret_cast<const uint32_t*>(&o3);
    reinterpret_cast<uint4*>(dst_f16)[idx] = ov;
}

__global__ __launch_bounds__(256)
void gr_silu_f16_inplace_kernel(half* __restrict__ buf, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = __half2float(buf[i]);
        buf[i] = __float2half(v / (1.0f + __expf(-v)));
    }
}

// Tensor Core MMA m16n8k16_f32_f16 gr_down + inject for M in [2, 8] (exact FP32 accum, 0 loop barriers!)
template <int M_FIXED, int K_SPLITS>
__global__ __launch_bounds__(128)
void gr_down_inject_mma_kernel(
    const half* __restrict__ normed_f16, // [M, 8192]
    const half* __restrict__ down_w,     // [256, 8192]
    const half* __restrict__ inject_w,   // [4, 8192] or nullptr
    float* __restrict__ partials         // [K_SPLITS, M, 260]
) {
    constexpr int K = ModelConfig::HC_FLAT_DIM; // 8192
    constexpr int K_CTA = K / K_SPLITS;         // 256 for K_SPLITS=32
    constexpr int K_WARP = K_CTA / 4;           // 64 cols/warp = exact 128B L1 line!

    const int rt   = blockIdx.x; // 0..15 = down, 16 = inject (if launched with 17)
    const int ks   = blockIdx.y; // 0..K_SPLITS-1
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;  // 0..7
    const int tid_g = lane & 3;  // 0..3
    const int k_base = ks * K_CTA + warp * K_WARP;

    const bool is_inj = (rt == 16);
    __shared__ float s_w[4][M_FIXED][16];
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    {
        const int l16 = lane & 15;
        const int hi  = lane >> 4;
        const bool vr = !is_inj || (l16 < 4);
        const half* w_ptr = is_inj ? (vr ? (inject_w + static_cast<size_t>(l16) * K) : down_w)
                                   : (down_w + static_cast<size_t>(rt * 16 + l16) * K);
        const bool vb = (l16 < M_FIXED);
        const half* x_wptr = vb ? (normed_f16 + static_cast<size_t>(l16) * K) : normed_f16;
        wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const wmma_hv_t zero_hv = {};
        #pragma unroll
        for (int k = 0; k < K_WARP; k += 16) {
            const wmma_hv_t a_hv = vr ? ld_wmma_hv(w_ptr + k_base + k, hi) : zero_hv;
            const wmma_hv_t b_hv = vb ? ld_wmma_hv(x_wptr + k_base + k, hi) : zero_hv;
            wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
        }
        if (vb) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_w[warp][l16][wmma_acc_row(j, hi)] = wacc[j];
        }
    }
#else
    const int row0 = is_inj ? gid : (rt * 16 + gid);
    const int row1 = row0 + 8;
    const bool vr0 = !is_inj || (row0 < 4);
    const bool vr1 = !is_inj;
    const half* w0_ptr = is_inj ? (vr0 ? (inject_w + static_cast<size_t>(row0) * K) : down_w)
                                : (down_w + static_cast<size_t>(row0) * K);
    const half* w1_ptr = is_inj ? down_w : (down_w + static_cast<size_t>(row1) * K);
    const bool valid_b = (gid < M_FIXED);
    const half* x_ptr  = valid_b ? (normed_f16 + static_cast<size_t>(gid) * K) : normed_f16;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int k = 0; k < K_WARP; k += 16) {
        const int kc = k_base + k + tid_g * 2;
        uint32_t a0 = vr0 ? __ldg(reinterpret_cast<const uint32_t*>(w0_ptr + kc))     : 0u;
        uint32_t a2 = vr0 ? __ldg(reinterpret_cast<const uint32_t*>(w0_ptr + kc + 8)) : 0u;
        uint32_t a1 = vr1 ? __ldg(reinterpret_cast<const uint32_t*>(w1_ptr + kc))     : 0u;
        uint32_t a3 = vr1 ? __ldg(reinterpret_cast<const uint32_t*>(w1_ptr + kc + 8)) : 0u;
        uint32_t b0 = valid_b ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + kc))     : 0u;
        uint32_t b1 = valid_b ? __ldg(reinterpret_cast<const uint32_t*>(x_ptr + kc + 8)) : 0u;
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }

    const int m0 = tid_g * 2;
    const int m1 = m0 + 1;
    if (m0 < M_FIXED) { s_w[warp][m0][gid] = d0; s_w[warp][m0][gid + 8] = d2; }
    if (m1 < M_FIXED) { s_w[warp][m1][gid] = d1; s_w[warp][m1][gid + 8] = d3; }
#endif
    __syncthreads();

    for (int idx = threadIdx.x; idx < M_FIXED * 16; idx += 128) {
        const int m  = idx >> 4;
        const int r  = idx & 15;
        const int gr = rt * 16 + r;
        if (gr < 260) {
            partials[(ks * M_FIXED + m) * 260 + gr] =
                s_w[0][m][r] + s_w[1][m][r] + s_w[2][m][r] + s_w[3][m][r];
        }
    }
}

template <int M_FIXED, int K_SPLITS>
__global__ __launch_bounds__(260)
void gr_down_mma_epilogue_kernel(
    const float* __restrict__ partials, // [K_SPLITS, M, 260]
    half* __restrict__ t_out_f16,       // [M, 256]
    float* __restrict__ post_out_f32,   // [M, 4] or nullptr
    int down_rows                       // 256 or 260
) {
    const int m   = blockIdx.x;
    const int row = threadIdx.x;
    if (row >= down_rows) return;
    float tot = 0.0f;
    #pragma unroll
    for (int ks = 0; ks < K_SPLITS; ++ks) {
        tot += __ldg(partials + (ks * M_FIXED + m) * 260 + row);
    }
    const float sc = tot * 0.25f;
    if (row < 256) {
        t_out_f16[m * 256 + row] = __float2half(sc / (1.0f + __expf(-sc)));
    } else if (post_out_f32 != nullptr) {
        post_out_f32[m * 4 + (row - 256)] = 2.0f / (1.0f + __expf(-sc));
    }
}

// Tensor Core MMA m16n8k16_f32_f16 fused gr_up + sigmoid-mean for M in [2, 8] (128 CTAs x 256t, 0 loop barriers!)
template <int M_FIXED>
__global__ __launch_bounds__(256)
void gr_up_mma_128cta_fused_kernel(
    const half* __restrict__ t_f16,      // [M, 256]
    const half* __restrict__ up_w,       // [4, 2048, 256]
    const half* __restrict__ normed_f16, // [M, 4, 2048] FP16 (saves 10.4 MiB/step FP32 DRAM!)
    half* __restrict__ mixed_f16         // [M, 2048]
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE; // 2048
    constexpr int R = ModelConfig::HC_RANK;     // 256
    const int d_base = blockIdx.x * 16; // 0..127 -> 16 channels
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;        // 0..7 -> h = warp>>1 (0..3), kh = warp&1 (0..1)
    const int lane   = tid & 31;
    const int h      = warp >> 1;
    const int kh     = warp & 1;
    const int gid    = lane >> 2;
    const int tid_g  = lane & 3;
    const int k_base = kh * 128;

    __shared__ float s_g[4][2][M_FIXED][16];
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    {
        const int l16 = lane & 15;
        const int hi  = lane >> 4;
        const half* w_ptr = up_w + (static_cast<size_t>(h) * D + d_base + l16) * R;
        const bool vb = (l16 < M_FIXED);
        const half* t_wptr = vb ? (t_f16 + static_cast<size_t>(l16) * R) : t_f16;
        wmma_fv8_t wacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const wmma_hv_t zero_hv = {};
        #pragma unroll
        for (int k = 0; k < 128; k += 16) {
            const wmma_hv_t a_hv = ld_wmma_hv(w_ptr + k_base + k, hi);
            const wmma_hv_t b_hv = vb ? ld_wmma_hv(t_wptr + k_base + k, hi) : zero_hv;
            wacc = wmma_f16_f32_16x16x16(a_hv, b_hv, wacc);
        }
        if (vb) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_g[h][kh][l16][wmma_acc_row(j, hi)] = wacc[j];
        }
    }
#else
    const half* w0_ptr = up_w + (static_cast<size_t>(h) * D + d_base + gid) * R;
    const half* w1_ptr = up_w + (static_cast<size_t>(h) * D + d_base + gid + 8) * R;
    const bool valid_b = (gid < M_FIXED);
    const half* t_ptr  = valid_b ? (t_f16 + static_cast<size_t>(gid) * R) : t_f16;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 128; k += 16) {
        const int kc = k_base + k + tid_g * 2;
        uint32_t a0 = __ldg(reinterpret_cast<const uint32_t*>(w0_ptr + kc));
        uint32_t a2 = __ldg(reinterpret_cast<const uint32_t*>(w0_ptr + kc + 8));
        uint32_t a1 = __ldg(reinterpret_cast<const uint32_t*>(w1_ptr + kc));
        uint32_t a3 = __ldg(reinterpret_cast<const uint32_t*>(w1_ptr + kc + 8));
        uint32_t b0 = valid_b ? __ldg(reinterpret_cast<const uint32_t*>(t_ptr + kc))     : 0u;
        uint32_t b1 = valid_b ? __ldg(reinterpret_cast<const uint32_t*>(t_ptr + kc + 8)) : 0u;
        mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
    }

    const int m0 = tid_g * 2;
    const int m1 = m0 + 1;
    if (m0 < M_FIXED) { s_g[h][kh][m0][gid] = d0; s_g[h][kh][m0][gid + 8] = d2; }
    if (m1 < M_FIXED) { s_g[h][kh][m1][gid] = d1; s_g[h][kh][m1][gid + 8] = d3; }
#endif
    __syncthreads();

    if (tid < M_FIXED * 16) {
        const int m  = tid >> 4;
        const int dl = tid & 15;
        const int dc = d_base + dl;
        float sum = 0.0f;
        #pragma unroll
        for (int hh = 0; hh < 4; ++hh) {
            const float g = s_g[hh][0][m][dl] + s_g[hh][1][m][dl];
            sum = fmaf(1.0f / (1.0f + __expf(-g)), __half2float(__ldg(normed_f16 + (static_cast<size_t>(m) * 4 + hh) * D + dc)), sum);
        }
        mixed_f16[static_cast<size_t>(m) * D + dc] = __float2half(sum * 0.25f);
    }
}

// Prefill helpers (M > 8): cuBLAS GEMMs + vectorized elementwise activations
__global__ __launch_bounds__(256)
void gr_silu_div4_kernel(const float* __restrict__ in, half* __restrict__ out, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float x = in[i] * 0.25f;
    out[i] = __float2half(x / (1.0f + __expf(-x)));
}

__global__ __launch_bounds__(256)
void gr_post_2sig_div4_kernel(const float* __restrict__ in, float* __restrict__ out, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float x = in[i] * 0.25f;
    out[i] = 2.0f / (1.0f + __expf(-x));
}

// Vectorized 4-channel-per-thread sigmoid gated mean reading normed_f16 (saves 48 MiB DRAM traffic/layer!)
__global__ __launch_bounds__(256)
void gr_sigmoid_mean_vec4_kernel(
    const float* __restrict__ gate_logits, // [M, 4, 2048]
    const half* __restrict__ normed_f16,   // [M, 4, 2048]
    half* __restrict__ mixed_f16,          // [M, 2048]
    int M
) {
    constexpr int D4 = ModelConfig::HIDDEN_SIZE / 4; // 512
    const int vec = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec >= M * D4) return;
    const int m  = vec / D4;
    const int d4 = (vec - m * D4) * 4;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const size_t off = (static_cast<size_t>(m) * 4 + h) * ModelConfig::HIDDEN_SIZE + d4;
        const float4 gl = *reinterpret_cast<const float4*>(gate_logits + off);
        const uint2  nh = *reinterpret_cast<const uint2*>(normed_f16 + off);
        const float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nh.x));
        const float2 n1 = __half22float2(*reinterpret_cast<const half2*>(&nh.y));
        a0 = fmaf(1.0f / (1.0f + __expf(-gl.x)), n0.x, a0);
        a1 = fmaf(1.0f / (1.0f + __expf(-gl.y)), n0.y, a1);
        a2 = fmaf(1.0f / (1.0f + __expf(-gl.z)), n1.x, a2);
        a3 = fmaf(1.0f / (1.0f + __expf(-gl.w)), n1.y, a3);
    }
    uint2 ov;
    half2 o0 = __floats2half2_rn(a0 * 0.25f, a1 * 0.25f);
    half2 o1 = __floats2half2_rn(a2 * 0.25f, a3 * 0.25f);
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(mixed_f16 + static_cast<size_t>(m) * ModelConfig::HIDDEN_SIZE + d4) = ov;
}

// ============================================================================
// 5. Prefill Vectorized Half2 Sigmoid-Mean Kernel (reads 16 MiB up_f16 instead of 32 MiB up_f32!)
//    Paired with GA102 142-TFLOPS CUBLAS_COMPUTE_16F GEMM for gr.up [M, 256] @ [256, 8192] -> f16!
// ============================================================================
__global__ __launch_bounds__(256)
void gr_silu_div4_f16_kernel(const half* __restrict__ in_f16, half* __restrict__ out_f16, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = __half2float(in_f16[i]) * 0.25f;
        out_f16[i] = __float2half(v / (1.0f + __expf(-v)));
    }
}

__global__ __launch_bounds__(256)
void gr_sigmoid_mean_vec4_f16_kernel(
    const half* __restrict__ up_f16,     // [M, 4, 2048] FP16
    const half* __restrict__ normed_f16, // [M, 4, 2048] FP16
    half* __restrict__ mixed_f16,        // [M, 2048] FP16
    int M
) {
    constexpr int D = ModelConfig::HIDDEN_SIZE; // 2048
    constexpr int D8 = D / 8;                   // 256 (uint4 = 8 halfs!)
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D8) return;
    const int m  = idx / D8;
    const int d8 = (idx - m * D8) * 8;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const size_t off = (static_cast<size_t>(m) * 4 + h) * D + d8;
        const uint4 uv = __ldg(reinterpret_cast<const uint4*>(up_f16 + off));
        const uint4 nv = __ldg(reinterpret_cast<const uint4*>(normed_f16 + off));
        const float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&uv.x));
        const float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&uv.y));
        const float2 u2 = __half22float2(*reinterpret_cast<const half2*>(&uv.z));
        const float2 u3 = __half22float2(*reinterpret_cast<const half2*>(&uv.w));
        const float2 n0 = __half22float2(*reinterpret_cast<const half2*>(&nv.x));
        const float2 n1 = __half22float2(*reinterpret_cast<const half2*>(&nv.y));
        const float2 n2 = __half22float2(*reinterpret_cast<const half2*>(&nv.z));
        const float2 n3 = __half22float2(*reinterpret_cast<const half2*>(&nv.w));
        a0 = fmaf(1.0f / (1.0f + __expf(-u0.x)), n0.x, a0);
        a1 = fmaf(1.0f / (1.0f + __expf(-u0.y)), n0.y, a1);
        a2 = fmaf(1.0f / (1.0f + __expf(-u1.x)), n1.x, a2);
        a3 = fmaf(1.0f / (1.0f + __expf(-u1.y)), n1.y, a3);
        a4 = fmaf(1.0f / (1.0f + __expf(-u2.x)), n2.x, a4);
        a5 = fmaf(1.0f / (1.0f + __expf(-u2.y)), n2.y, a5);
        a6 = fmaf(1.0f / (1.0f + __expf(-u3.x)), n3.x, a6);
        a7 = fmaf(1.0f / (1.0f + __expf(-u3.y)), n3.y, a7);
    }
    uint4 ov;
    half2 o0 = __floats2half2_rn(a0 * 0.25f, a1 * 0.25f);
    half2 o1 = __floats2half2_rn(a2 * 0.25f, a3 * 0.25f);
    half2 o2 = __floats2half2_rn(a4 * 0.25f, a5 * 0.25f);
    half2 o3 = __floats2half2_rn(a6 * 0.25f, a7 * 0.25f);
    ov.x = *reinterpret_cast<const uint32_t*>(&o0);
    ov.y = *reinterpret_cast<const uint32_t*>(&o1);
    ov.z = *reinterpret_cast<const uint32_t*>(&o2);
    ov.w = *reinterpret_cast<const uint32_t*>(&o3);
    *reinterpret_cast<uint4*>(mixed_f16 + static_cast<size_t>(m) * D + d8) = ov;
}

void launch_gated_residual_mix(
    float* streams_f32,
    const GatedResidualWeights& gr,
    const float* y_prev_f32,
    const float* post_prev_f32,
    half* out_mixed_f16,
    float* out_post_f32,
    void* scratch,
    cublasHandle_t cublas,
    int M,
    cudaStream_t stream
) {
    ScratchBumpAllocator sb(scratch, (M > 1024) ? (384ULL << 20) : (160ULL << 20));
    float* normed_f32 = (M == 1) ? sb.alloc_typed<float>(static_cast<size_t>(M) * ModelConfig::HC_FLAT_DIM) : nullptr;
    auto*  normed_f16 = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::HC_FLAT_DIM);
    auto*  t_f16      = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::HC_RANK);

    const bool use_i4 = (gr.down_i4 != nullptr && gr.up_i4 != nullptr);
    const bool use_i8 = (!use_i4 && gr.down_i8 != nullptr && gr.up_i8 != nullptr);
#if defined(__HIP_PLATFORM_AMD__) && (defined(NEFON_HIP_WMMA_GFX11) || defined(NEFON_HIP_WMMA_GFX12))
    const int max_mma_m = use_i8 ? 16 : 8;
#else
    const int max_mma_m = 8;
#endif

    // Step 1: optional fused residual apply_ + per-stream FP32 RMSNorm (1 + w)
    if (M > max_mma_m) {
        if (gr_hc_rms4_singlepass_enabled()) {
            gr_apply_rmsnorm_inject_4h_singlepass_kernel<<<M, 256, 0, stream>>>(
                streams_f32, y_prev_f32, post_prev_f32, gr.hc_norm_plus1,
                gr.has_inject ? gr.inject : nullptr, normed_f16,
                gr.has_inject ? out_post_f32 : nullptr, M);
        } else {
            gr_apply_rmsnorm_inject_4h_kernel<<<M, 256, 0, stream>>>(
                streams_f32, y_prev_f32, post_prev_f32, gr.hc_norm_plus1,
                gr.has_inject ? gr.inject : nullptr, normed_f16,
                gr.has_inject ? out_post_f32 : nullptr, M);
        }
    } else {
        dim3 grid_norm(M, ModelConfig::HC_MULT);
        gr_apply_and_rmsnorm_kernel<<<grid_norm, 256, 0, stream>>>(
            streams_f32, y_prev_f32, post_prev_f32, gr.hc_norm_plus1, normed_f32, normed_f16, M);
    }

    if (use_i4) {
        auto* normed_rot_f16 = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::HC_FLAT_DIM);
        const int wht_in_warps = M * (ModelConfig::HC_FLAT_DIM >> 7);
        hc_wht128_f16_kernel<<<(wht_in_warps + 7) / 8, 256, 0, stream>>>(
            normed_f16, normed_rot_f16, M, ModelConfig::HC_FLAT_DIM);

        if (M == 1) {
            const int down_rows = gr.has_inject ? (ModelConfig::HC_RANK + 4) : ModelConfig::HC_RANK;
            gr_down_inject_m1_i4_128t_kernel<<<down_rows, 128, 0, stream>>>(
                normed_f16, normed_rot_f16, gr.down_i4, gr.down_i4_scale,
                gr.has_inject ? gr.inject : nullptr, t_f16,
                gr.has_inject ? out_post_f32 : nullptr);
            gr_up_m1_i4_256cta_kernel<<<ModelConfig::HIDDEN_SIZE / 8, 256, 0, stream>>>(
                t_f16, gr.up_i4, gr.up_i4_scale, normed_f32, out_mixed_f16);
        } else if (M <= max_mma_m) {
            constexpr int K_SPLITS_I4 = 32;
            const int down_tiles = gr.has_inject ? 17 : 16;
            auto* partials = sb.alloc_typed<float>(static_cast<size_t>(K_SPLITS_I4) * M * 260);
            gr_down_inject_mma_i4_kernel<8, K_SPLITS_I4><<<dim3(down_tiles, K_SPLITS_I4), 128, 0, stream>>>(
                normed_f16, normed_rot_f16, gr.down_i4, gr.down_i4_scale,
                gr.has_inject ? gr.inject : nullptr, partials, M);
            gr_up_mma_i4_128cta_fused_kernel<8, K_SPLITS_I4><<<ModelConfig::HIDDEN_SIZE / 16, 256, 0, stream>>>(
                gr.up_i4, gr.up_i4_scale, normed_f16, out_mixed_f16,
                partials, gr.has_inject ? out_post_f32 : nullptr, M);
        } else {
            cublasSetStream(cublas, stream);
            float alpha = 1.0f, alpha_div4 = 0.25f, beta = 0.0f;
            auto* up_f16    = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::HC_FLAT_DIM);
            auto* t_rot_f16 = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::HC_RANK);
            constexpr int W_ELEMS = ModelConfig::HC_RANK * ModelConfig::HC_FLAT_DIM; // 256 * 8192 = 2,097,152 (4 MiB)
            constexpr int VEC8    = W_ELEMS / 8;
            half* tmp_w_f16 = sb.alloc_typed<half>(W_ELEMS);

            dequant_i4_g32_to_f16_kernel<<<(VEC8 + 255) / 256, 256, 0, stream>>>(
                gr.down_i4, gr.down_i4_scale, tmp_w_f16, VEC8);

            cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         ModelConfig::HC_RANK, M, ModelConfig::HC_FLAT_DIM,
                         &alpha_div4,
                         tmp_w_f16, CUDA_R_16F, ModelConfig::HC_FLAT_DIM,
                         normed_rot_f16, CUDA_R_16F, ModelConfig::HC_FLAT_DIM,
                         &beta,
                         t_f16, CUDA_R_16F, ModelConfig::HC_RANK,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            int n_t = M * ModelConfig::HC_RANK;
            gr_silu_f16_inplace_kernel<<<(n_t + 255) / 256, 256, 0, stream>>>(t_f16, n_t);

            const int wht_t_warps = M * (ModelConfig::HC_RANK >> 7);
            hc_wht128_f16_kernel<<<(wht_t_warps + 7) / 8, 256, 0, stream>>>(
                t_f16, t_rot_f16, M, ModelConfig::HC_RANK);

            dequant_i4_g32_to_f16_kernel<<<(VEC8 + 255) / 256, 256, 0, stream>>>(
                gr.up_i4, gr.up_i4_scale, tmp_w_f16, VEC8);

            cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         ModelConfig::HC_FLAT_DIM, M, ModelConfig::HC_RANK,
                         &alpha,
                         tmp_w_f16, CUDA_R_16F, ModelConfig::HC_RANK,
                         t_rot_f16, CUDA_R_16F, ModelConfig::HC_RANK,
                         &beta,
                         up_f16, CUDA_R_16F, ModelConfig::HC_FLAT_DIM,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

            int n_vec8 = M * (ModelConfig::HIDDEN_SIZE / 8);
            gr_sigmoid_mean_vec4_f16_kernel<<<(n_vec8 + 255) / 256, 256, 0, stream>>>(up_f16, normed_f16, out_mixed_f16, M);
        }

        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }

    if (M == 1) {
        const int down_rows = gr.has_inject ? (ModelConfig::HC_RANK + 4) : ModelConfig::HC_RANK;
        if (use_i8) {
            gr_down_inject_m1_i8_128t_kernel<<<down_rows, 128, 0, stream>>>(
                normed_f16, gr.down_i8, gr.down_scale, gr.inject, t_f16, out_post_f32);
#if defined(__HIP_PLATFORM_AMD__)
            gr_up_m1_i8_256cta_kernel<<<ModelConfig::HIDDEN_SIZE / 8, 256, 0, stream>>>(
                t_f16, gr.up_i8, gr.up_scale, normed_f32, out_mixed_f16);
#else
            gr_up_m1_i8_512cta_1sync_kernel<<<ModelConfig::HIDDEN_SIZE / 4, 256, 0, stream>>>(
                t_f16, gr.up_i8, gr.up_scale, normed_f32, out_mixed_f16);
#endif
        } else {
            gr_down_inject_m1_128t_kernel<<<down_rows, 128, 0, stream>>>(
                normed_f16, gr.down, gr.inject, t_f16, out_post_f32);
            gr_up_m1_512cta_1sync_kernel<<<ModelConfig::HIDDEN_SIZE / 4, 256, 0, stream>>>(
                t_f16, gr.up, normed_f32, out_mixed_f16);
        }
    } else if (M <= max_mma_m) {
        // Tensor Core MMA/WMMA decode/verify path (exact FP32 accum, 0 loop barriers!)
#if defined(__HIP_PLATFORM_AMD__)
        constexpr int K_SPLITS = 16; // 17x16=272 CTAs (full CU saturation, 2x fewer partials, 2x more WMMA/warp)
#else
        constexpr int K_SPLITS = 32;
#endif
        const int down_tiles = gr.has_inject ? 17 : 16;
        const int down_rows  = gr.has_inject ? 260 : 256;
        auto* partials = sb.alloc_typed<float>(static_cast<size_t>(K_SPLITS) * M * 260);
        auto dispatch_m_i8 = [&]<int MCAP>() {
            gr_down_inject_mma_i8_kernel<MCAP, K_SPLITS><<<dim3(down_tiles, K_SPLITS), 128, 0, stream>>>(
                normed_f16, gr.down_i8, gr.down_scale, gr.inject, partials, M);
            gr_up_mma_i8_128cta_fused_kernel<MCAP, K_SPLITS><<<ModelConfig::HIDDEN_SIZE / 16, 256, 0, stream>>>(
                nullptr, gr.up_i8, gr.up_scale, normed_f16, out_mixed_f16,
                partials, gr.has_inject ? out_post_f32 : nullptr, M);
        };
        auto dispatch_m_f16 = [&]<int MF>() {
            gr_down_inject_mma_kernel<MF, K_SPLITS><<<dim3(down_tiles, K_SPLITS), 128, 0, stream>>>(
                normed_f16, gr.down, gr.inject, partials);
            gr_down_mma_epilogue_kernel<MF, K_SPLITS><<<MF, 260, 0, stream>>>(
                partials, t_f16, out_post_f32, down_rows);
            gr_up_mma_128cta_fused_kernel<MF><<<ModelConfig::HIDDEN_SIZE / 16, 256, 0, stream>>>(
                t_f16, gr.up, normed_f16, out_mixed_f16);
        };
        if (use_i8) {
            switch (M) {
                case 2: dispatch_m_i8.template operator()<2>(); break;
                case 3: dispatch_m_i8.template operator()<3>(); break;
                case 4: dispatch_m_i8.template operator()<4>(); break;
                case 5: dispatch_m_i8.template operator()<5>(); break;
                case 6: dispatch_m_i8.template operator()<6>(); break;
                case 7: dispatch_m_i8.template operator()<7>(); break;
                case 8: dispatch_m_i8.template operator()<8>(); break;
                default:
                    if (M <= 12) dispatch_m_i8.template operator()<12>();
                    else         dispatch_m_i8.template operator()<16>();
                    break;
            }
        } else {
            // `max_mma_m` is 8 whenever `!use_i8` (M > 8 takes the cuBLAS/rocBLAS path below).
            switch (M) {
                case 2: dispatch_m_f16.template operator()<2>(); break;
                case 3: dispatch_m_f16.template operator()<3>(); break;
                case 4: dispatch_m_f16.template operator()<4>(); break;
                case 5: dispatch_m_f16.template operator()<5>(); break;
                case 6: dispatch_m_f16.template operator()<6>(); break;
                case 7: dispatch_m_f16.template operator()<7>(); break;
                case 8: dispatch_m_f16.template operator()<8>(); break;
                default: break;
            }
        }
    } else {
        // Step 2 (Prefill): FP32-accum -> FP16 output with alpha=0.25 (avoids rocBLAS 6.8x F16->F32 fallback AND prevents FP16 overflow!)
        cublasSetStream(cublas, stream);
        float alpha = 1.0f, alpha_div4 = 0.25f, beta = 0.0f;
        auto* up_f16 = sb.alloc_typed<half>(static_cast<size_t>(M) * ModelConfig::HC_FLAT_DIM);
        constexpr int W_ELEMS = ModelConfig::HC_RANK * ModelConfig::HC_FLAT_DIM; // 256 * 8192 = 2,097,152 (4 MiB)
        half* tmp_w_f16 = use_i8 ? sb.alloc_typed<half>(W_ELEMS) : nullptr;

        const half* down_ptr = gr.down;
        if (use_i8) {
            constexpr int VEC8 = W_ELEMS / 8;
            dequant_i8_grouped_to_f16_kernel<<<(VEC8 + 255) / 256, 256, 0, stream>>>(
                gr.down_i8, gr.down_scale, tmp_w_f16, VEC8, ModelConfig::HIDDEN_SIZE / 8);
            down_ptr = tmp_w_f16;
        }

        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     ModelConfig::HC_RANK, M, ModelConfig::HC_FLAT_DIM,
                     &alpha_div4,
                     down_ptr, CUDA_R_16F, ModelConfig::HC_FLAT_DIM,
                     normed_f16, CUDA_R_16F, ModelConfig::HC_FLAT_DIM,
                     &beta,
                     t_f16, CUDA_R_16F, ModelConfig::HC_RANK,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        int n_t = M * ModelConfig::HC_RANK;
        gr_silu_f16_inplace_kernel<<<(n_t + 255) / 256, 256, 0, stream>>>(t_f16, n_t);

        // gr.inject + 2*sigmoid(x/4) already fused into gr_apply_rmsnorm_inject_4h_kernel above!

        const half* up_ptr = gr.up;
        if (use_i8) {
            constexpr int VEC8 = W_ELEMS / 8;
            dequant_i8_grouped_to_f16_kernel<<<(VEC8 + 255) / 256, 256, 0, stream>>>(
                gr.up_i8, gr.up_scale, tmp_w_f16, VEC8, ModelConfig::HC_RANK / 8);
            up_ptr = tmp_w_f16;
        }

        // FP32-accum -> FP16 output (exact precision + 2x smaller up_f16 DRAM traffic: 16 MiB vs 32 MiB!)
        cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                     ModelConfig::HC_FLAT_DIM, M, ModelConfig::HC_RANK,
                     &alpha,
                     up_ptr, CUDA_R_16F, ModelConfig::HC_RANK,
                     t_f16, CUDA_R_16F, ModelConfig::HC_RANK,
                     &beta,
                     up_f16, CUDA_R_16F, ModelConfig::HC_FLAT_DIM,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        int n_vec8 = M * (ModelConfig::HIDDEN_SIZE / 8);
        gr_sigmoid_mean_vec4_f16_kernel<<<(n_vec8 + 255) / 256, 256, 0, stream>>>(up_f16, normed_f16, out_mixed_f16, M);
    }

    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Test-only entry point for comparing the baseline and single-pass 4-stream RMSNorm kernels.
void test_launch_gr_apply_rmsnorm_inject_4h(
    bool singlepass,
    float* streams,
    const float* y_prev,
    const float* post_prev,
    const half* norm_w_p1,
    const half* inject_w,
    half* normed_f16,
    float* out_post_f32,
    int M,
    cudaStream_t stream
) {
    if (singlepass) {
        gr_apply_rmsnorm_inject_4h_singlepass_kernel<<<M, 256, 0, stream>>>(
            streams, y_prev, post_prev, norm_w_p1, inject_w, normed_f16, out_post_f32, M);
    } else {
        gr_apply_rmsnorm_inject_4h_kernel<<<M, 256, 0, stream>>>(
            streams, y_prev, post_prev, norm_w_p1, inject_w, normed_f16, out_post_f32, M);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace hf
