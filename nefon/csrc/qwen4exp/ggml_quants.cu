#include "ggml_quants.cuh"
#include "ggml_iq_tables.cuh"
#include "arena_allocator.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace hf {
namespace ggml_q {

namespace {

// Portable IEEE-754 fp16 -> fp32 conversion for host & device
__host__ __device__ __forceinline__ float fp16_bits_to_f32(uint16_t h) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __half2float(*reinterpret_cast<const __half*>(&h));
#else
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(float));
    return out;
#endif
}

__host__ __device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
#else
    uint32_t u = uint32_t(b) << 16;
    float out;
    std::memcpy(&out, &u, sizeof(float));
    return out;
#endif
}

// Doubled E2M1 lookup table for GGML_TYPE_MXFP4 (type 39; matches ggml-common.h kvalues_fp4).
// Uses L1-cached __device__ const on device (matching d_kvalues_iq4nl) to avoid divergent
// constant-cache replay serialization across threads on CUDA and AMD RDNA3 HIP.
[[maybe_unused]] constexpr int8_t h_kvalues_mxfp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

[[maybe_unused]] static __device__ const int8_t d_kvalues_mxfp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

// Exact E8M0 -> FP32 * 0.5f (matches ggml-impl.h ggml_e8m0_to_fp32(e) * 0.5f).
__host__ __device__ __forceinline__ float e8m0_to_fp32_half(uint8_t e) {
    const uint32_t bits = (e == 0) ? 0x00400000u : (static_cast<uint32_t>(e) << 23);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(bits) * 0.5f;
#else
    float f;
    std::memcpy(&f, &bits, sizeof(float));
    return f * 0.5f;
#endif
}

__device__ __forceinline__ float relu_clamp16_sqr_device(float z) {
    float c = 16.0f * tanhf(z * 0.0625f);
    c = fmaxf(c, 0.0f);
    return c * c;
}

__host__ __device__ __forceinline__ uint16_t load_u16(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__x86_64__)
    uint16_t v;
    __builtin_memcpy(&v, p, 2);
    return v;
#else
    return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
#endif
}

__host__ __device__ __forceinline__ uint32_t load_u32(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__x86_64__)
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
#else
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
#endif
}

__host__ __device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

__host__ __device__ __forceinline__ uint32_t ksigns_parity(uint32_t x7) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return x7 | ((uint32_t(__popc(x7)) & 1u) << 7);
#else
    return x7 | ((uint32_t(__builtin_popcount(x7)) & 1u) << 7);
#endif
}

// ============================================================================
// Unified Bit-Exact 32-Element Group Dequantizer (Host + Device)
// Every supported GGML type divides cleanly into 32-element groups g32 = 0..K/32-1.
// ============================================================================
template <uint32_t TYPE>
__host__ __device__ __forceinline__ void dequant_group32(const uint8_t* __restrict__ row, int g32, float out[32]) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const auto* tbl_mxfp4  = d_kvalues_mxfp4;
    const auto* tbl_iq4nl  = d_kvalues_iq4nl;
    const auto* tbl_iq2xxs = d_iq2xxs_grid;
    const auto* tbl_iq2xs  = d_iq2xs_grid;
    const auto* tbl_iq2s   = d_iq2s_grid;
    const auto* tbl_iq3xxs = d_iq3xxs_grid;
    const auto* tbl_iq3s   = d_iq3s_grid;
#else
    const auto* tbl_mxfp4  = h_kvalues_mxfp4;
    const auto* tbl_iq4nl  = h_kvalues_iq4nl;
    const auto* tbl_iq2xxs = h_iq2xxs_grid;
    const auto* tbl_iq2xs  = h_iq2xs_grid;
    const auto* tbl_iq2s   = h_iq2s_grid;
    const auto* tbl_iq3xxs = h_iq3xxs_grid;
    const auto* tbl_iq3s   = h_iq3s_grid;
#endif

    if constexpr (TYPE == uint32_t(GgmlType::F32)) {
        const float* p = reinterpret_cast<const float*>(row) + size_t(g32) * 32;
        #pragma unroll
        for (int j = 0; j < 32; ++j) out[j] = p[j];
    } else if constexpr (TYPE == uint32_t(GgmlType::F16)) {
        const uint8_t* p = row + size_t(g32) * 64;
        #pragma unroll
        for (int j = 0; j < 32; ++j) out[j] = fp16_bits_to_f32(load_u16(p + j * 2));
    } else if constexpr (TYPE == uint32_t(GgmlType::BF16)) {
        const uint8_t* p = row + size_t(g32) * 64;
        #pragma unroll
        for (int j = 0; j < 32; ++j) out[j] = bf16_bits_to_f32(load_u16(p + j * 2));
    } else if constexpr (TYPE == uint32_t(GgmlType::MXFP4)) {
        const uint8_t* b = row + size_t(g32) * 17;
        const float d = e8m0_to_fp32_half(b[0]);
        const uint8_t* qs = b + 1;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            out[j]      = d * float(tbl_mxfp4[qs[j] & 0x0Fu]);
            out[j + 16] = d * float(tbl_mxfp4[qs[j] >> 4]);
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q4_0)) {
        const uint8_t* b = row + size_t(g32) * 18;
        const float d = fp16_bits_to_f32(load_u16(b));
        const uint8_t* qs = b + 2;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            out[j]      = float(int(qs[j] & 0x0Fu) - 8) * d;
            out[j + 16] = float(int(qs[j] >> 4)    - 8) * d;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q5_0)) {
        const uint8_t* b = row + size_t(g32) * 22;
        const float d = fp16_bits_to_f32(load_u16(b));
        const uint32_t qh = load_u32(b + 2);
        const uint8_t* qs = b + 6;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int xh0 = int(((qh >> j) << 4) & 0x10u);
            const int xh1 = int((qh >> (j + 12)) & 0x10u);
            out[j]      = float((int(qs[j] & 0x0Fu) | xh0) - 16) * d;
            out[j + 16] = float((int(qs[j] >> 4)    | xh1) - 16) * d;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q8_0)) {
        const uint8_t* b = row + size_t(g32) * 34;
        const float d = fp16_bits_to_f32(load_u16(b));
        const int8_t* qs = reinterpret_cast<const int8_t*>(b + 2);
        #pragma unroll
        for (int j = 0; j < 32; ++j) out[j] = float(qs[j]) * d;
    } else if constexpr (TYPE == uint32_t(GgmlType::Q2_0)) {
        // 64 elems per 18-byte block: fp16 d + 16B sequential 2-bit quants, val = (q - 1) * d
        const uint8_t* b = row + size_t(g32 >> 1) * 18;
        const float d = fp16_bits_to_f32(load_u16(b));
        const int e0 = (g32 & 1) * 32;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int e = e0 + j;
            const int q = (b[2 + (e >> 2)] >> ((e & 3) * 2)) & 3;
            out[j] = float(q - 1) * d;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ4_NL)) {
        const uint8_t* b = row + size_t(g32) * 18;
        const float d = fp16_bits_to_f32(load_u16(b));
        const uint8_t* qs = b + 2;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            out[j]      = d * float(tbl_iq4nl[qs[j] & 0x0Fu]);
            out[j + 16] = d * float(tbl_iq4nl[qs[j] >> 4]);
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q4_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 144;
        const float d    = fp16_bits_to_f32(load_u16(b + 0));
        const float dmin = fp16_bits_to_f32(load_u16(b + 2));
        uint8_t sc, m;
        get_scale_min_k4(ib, b + 4, sc, m);
        const float ds = d * float(sc);
        const float dm = dmin * float(m);
        const uint8_t* ql = b + 16 + (ib >> 1) * 32;
        if ((ib & 1) == 0) {
            #pragma unroll
            for (int l = 0; l < 32; ++l) out[l] = ds * float(ql[l] & 0x0Fu) - dm;
        } else {
            #pragma unroll
            for (int l = 0; l < 32; ++l) out[l] = ds * float(ql[l] >> 4) - dm;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q5_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 176;
        const float d    = fp16_bits_to_f32(load_u16(b + 0));
        const float dmin = fp16_bits_to_f32(load_u16(b + 2));
        uint8_t sc, m;
        get_scale_min_k4(ib, b + 4, sc, m);
        const float ds = d * float(sc);
        const float dm = dmin * float(m);
        const uint8_t* qh = b + 16;
        const uint8_t* ql = b + 48 + (ib >> 1) * 32;
        const uint8_t u = uint8_t(1u << ib);
        if ((ib & 1) == 0) {
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                out[l] = ds * float(int(ql[l] & 0x0Fu) + ((qh[l] & u) ? 16 : 0)) - dm;
            }
        } else {
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                out[l] = ds * float(int(ql[l] >> 4) + ((qh[l] & u) ? 16 : 0)) - dm;
            }
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q6_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const int half128 = ib >> 2;
        const int qtr = ib & 3;
        const uint8_t* b = row + size_t(sb) * 210;
        const uint8_t* ql = b + half128 * 64;
        const uint8_t* qh = b + 128 + half128 * 32;
        const int8_t*  sc = reinterpret_cast<const int8_t*>(b + 192) + half128 * 8;
        const float d = fp16_bits_to_f32(load_u16(b + 208));
        const int ql_off = (qtr & 1) * 32;
        const int ql_shr = (qtr >= 2) ? 4 : 0;
        const int qh_shr = qtr * 2;
        const int sc_off = qtr * 2;
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int is = l >> 4;
            const int q = int(((ql[ql_off + l] >> ql_shr) & 0x0Fu) | (((qh[l] >> qh_shr) & 3u) << 4)) - 32;
            out[l] = d * float(sc[sc_off + is]) * float(q);
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ4_XS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 136;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint16_t scales_h = load_u16(b + 2);
        const uint8_t* scales_l = b + 4;
        const int ls = int((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                       int(((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * float(ls - 32);
        const uint8_t* qs = b + 8 + ib * 16;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            out[j]      = dl * float(tbl_iq4nl[qs[j] & 0x0Fu]);
            out[j + 16] = dl * float(tbl_iq4nl[qs[j] >> 4]);
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ3_XXS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 98;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t* qs = b + 2 + ib * 8;
        const uint32_t aux32 = load_u32(b + 66 + ib * 4);
        const float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t signs = ksigns_parity((aux32 >> (7 * l)) & 127u);
            const uint32_t g1 = tbl_iq3xxs[qs[2 * l + 0]];
            const uint32_t g2 = tbl_iq3xxs[qs[2 * l + 1]];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v1 = float((g1 >> (8 * j)) & 0xFFu);
                const float v2 = float((g2 >> (8 * j)) & 0xFFu);
                out[l * 8 + j + 0] = db * v1 * ((signs & (1u << (j + 0))) ? -1.0f : 1.0f);
                out[l * 8 + j + 4] = db * v2 * ((signs & (1u << (j + 4))) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ3_S)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 110;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t* qs    = b + 2 + ib * 8;
        const uint8_t  qh_b  = b[66 + ib];
        const uint8_t* signs = b + 74 + ib * 4;
        const uint8_t  sc_b  = b[106 + (ib >> 1)];
        const int sc4 = (ib & 1) ? (sc_b >> 4) : (sc_b & 0x0Fu);
        const float db = d * float(1 + 2 * sc4);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx1 = uint32_t(qs[2 * l + 0]) | ((uint32_t(qh_b) << (8 - 2 * l)) & 256u);
            const uint32_t idx2 = uint32_t(qs[2 * l + 1]) | ((uint32_t(qh_b) << (7 - 2 * l)) & 256u);
            const uint32_t g1 = tbl_iq3s[idx1];
            const uint32_t g2 = tbl_iq3s[idx2];
            const uint8_t sg = signs[l];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v1 = float((g1 >> (8 * j)) & 0xFFu);
                const float v2 = float((g2 >> (8 * j)) & 0xFFu);
                out[l * 8 + j + 0] = db * v1 * ((sg & (1u << (j + 0))) ? -1.0f : 1.0f);
                out[l * 8 + j + 4] = db * v2 * ((sg & (1u << (j + 4))) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_XXS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 66;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint32_t aux0 = load_u32(b + 2 + ib * 8);
        const uint32_t aux1 = load_u32(b + 2 + ib * 8 + 4);
        const float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = (aux0 >> (8 * l)) & 0xFFu;
            const uint32_t signs = ksigns_parity((aux1 >> (7 * l)) & 127u);
            const uint64_t g = tbl_iq2xxs[idx];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = float((g >> (8 * j)) & 0xFFu);
                out[l * 8 + j] = db * v * ((signs & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_XS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 74;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t sc_b = b[66 + ib];
        const float db0 = d * (0.5f + float(sc_b & 0x0Fu)) * 0.25f;
        const float db1 = d * (0.5f + float(sc_b >> 4))    * 0.25f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float db = (l < 2) ? db0 : db1;
            const uint16_t q16 = load_u16(b + 2 + (4 * ib + l) * 2);
            const uint64_t g = tbl_iq2xs[q16 & 511u];
            const uint32_t signs = ksigns_parity(uint32_t(q16 >> 9));
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = float((g >> (8 * j)) & 0xFFu);
                out[l * 8 + j] = db * v * ((signs & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_S)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 82;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t* qs    = b + 2 + ib * 4;
        const uint8_t* signs = b + 34 + ib * 4;
        const uint8_t  qh_b  = b[66 + ib];
        const uint8_t  sc_b  = b[74 + ib];
        const float db0 = d * (0.5f + float(sc_b & 0x0Fu)) * 0.25f;
        const float db1 = d * (0.5f + float(sc_b >> 4))    * 0.25f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float db = (l < 2) ? db0 : db1;
            const uint32_t idx = uint32_t(qs[l]) | ((uint32_t(qh_b) << (8 - 2 * l)) & 0x300u);
            const uint64_t g = tbl_iq2s[idx];
            const uint8_t sg = signs[l];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = float((g >> (8 * j)) & 0xFFu);
                out[l * 8 + j] = db * v * ((sg & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q2_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 84;
        const uint8_t* scales = b + 0;
        const uint8_t* qs = b + 16 + (ib >> 2) * 32 + ((ib & 1) ? 16 : 0);
        const int shift = ((ib & 3) >> 1) * 4;
        // Q2_K layout: 2 halves of 128 elems, each 128 = 4 groups of 32 (shift 0,2,4,6 across 32 bytes)
        const int half128 = ib >> 2;
        const int sub = ib & 3; // 0..3 -> shift = 0,2,4,6
        const uint8_t* qptr = b + 16 + half128 * 32;
        const float d    = fp16_bits_to_f32(load_u16(b + 80));
        const float dmin = fp16_bits_to_f32(load_u16(b + 82));
        const uint8_t sc0 = scales[half128 * 8 + sub * 2 + 0];
        const uint8_t sc1 = scales[half128 * 8 + sub * 2 + 1];
        const float dl0 = d * float(sc0 & 0x0Fu), ml0 = dmin * float(sc0 >> 4);
        const float dl1 = d * float(sc1 & 0x0Fu), ml1 = dmin * float(sc1 >> 4);
        const int sh = sub * 2;
        (void)qs; (void)shift;
        #pragma unroll
        for (int l = 0; l < 16; ++l) {
            out[l]      = dl0 * float((qptr[l]      >> sh) & 3u) - ml0;
            out[l + 16] = dl1 * float((qptr[l + 16] >> sh) & 3u) - ml1;
        }
    } else if constexpr (TYPE == uint32_t(GgmlType::Q3_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 110;
        const uint8_t* hmask = b + 0;
        const uint8_t* qs    = b + 32;
        const uint8_t* sc_p  = b + 96;
        const float d_all = fp16_bits_to_f32(load_u16(b + 108));
        // Unpack 16 6-bit scales
        uint32_t aux[4];
        aux[0] = load_u32(sc_p + 0);
        aux[1] = load_u32(sc_p + 4);
        aux[2] = load_u32(sc_p + 8);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & 0x0F0F0F0Fu) | (((tmp >> 4) & 0x03030303u) << 4);
        aux[3] = ((aux[1] >> 4) & 0x0F0F0F0Fu) | (((tmp >> 6) & 0x03030303u) << 4);
        aux[0] = (aux[0] & 0x0F0F0F0Fu) | (((tmp >> 0) & 0x03030303u) << 4);
        aux[1] = (aux[1] & 0x0F0F0F0Fu) | (((tmp >> 2) & 0x03030303u) << 4);
        const int8_t* scales = reinterpret_cast<const int8_t*>(aux);

        const int half128 = ib >> 2;
        const int sub = ib & 3;
        const uint8_t* qptr = qs + half128 * 32;
        const int sh = sub * 2;
        const uint8_t m = uint8_t(1u << ib);
        const float dl0 = d_all * float(int(scales[ib * 2 + 0]) - 32);
        const float dl1 = d_all * float(int(scales[ib * 2 + 1]) - 32);
        #pragma unroll
        for (int l = 0; l < 16; ++l) {
            const int q0 = int((qptr[l]      >> sh) & 3u) - ((hmask[l]      & m) ? 0 : 4);
            const int q1 = int((qptr[l + 16] >> sh) & 3u) - ((hmask[l + 16] & m) ? 0 : 4);
            out[l]      = dl0 * float(q0);
            out[l + 16] = dl1 * float(q1);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 32; ++j) out[j] = 0.0f;
    }
}

__host__ __device__ __forceinline__ float4 load_f4(const float* p) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return *reinterpret_cast<const float4*>(p);
#else
    return float4{p[0], p[1], p[2], p[3]};
#endif
}

__host__ __device__ __forceinline__ float dot4_u32_signed(uint32_t g, uint32_t signs, float4 x) {
    const float v0 = float(g & 0xFFu);
    const float v1 = float((g >> 8) & 0xFFu);
    const float v2 = float((g >> 16) & 0xFFu);
    const float v3 = float(g >> 24);
    const float x0 = (signs & 1u) ? -x.x : x.x;
    const float x1 = (signs & 2u) ? -x.y : x.y;
    const float x2 = (signs & 4u) ? -x.z : x.z;
    const float x3 = (signs & 8u) ? -x.w : x.w;
    return fmaf(v0, x0, fmaf(v1, x1, fmaf(v2, x2, v3 * x3)));
}

// Direct-register, float4-vectorized 32-element quantized dot product.
// Eliminates the float w[32] local array (cuts VGPRs from 97-142 down to <= 48-64 for 2-4x occupancy!)
// and factors out block scales once per group/subgroup instead of 32x per element.
template <uint32_t TYPE>
__host__ __device__ __forceinline__ float dot_group32(const uint8_t* __restrict__ row, int g32, const float* __restrict__ x32) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const auto* tbl_mxfp4  = d_kvalues_mxfp4;
    const auto* tbl_iq4nl  = d_kvalues_iq4nl;
    const auto* tbl_iq2xxs = d_iq2xxs_grid;
    const auto* tbl_iq2xs  = d_iq2xs_grid;
    const auto* tbl_iq2s   = d_iq2s_grid;
    const auto* tbl_iq3xxs = d_iq3xxs_grid;
    const auto* tbl_iq3s   = d_iq3s_grid;
#else
    const auto* tbl_mxfp4  = h_kvalues_mxfp4;
    const auto* tbl_iq4nl  = h_kvalues_iq4nl;
    const auto* tbl_iq2xxs = h_iq2xxs_grid;
    const auto* tbl_iq2xs  = h_iq2xs_grid;
    const auto* tbl_iq2s   = h_iq2s_grid;
    const auto* tbl_iq3xxs = h_iq3xxs_grid;
    const auto* tbl_iq3s   = h_iq3s_grid;
#endif

    if constexpr (TYPE == uint32_t(GgmlType::MXFP4)) {
        const uint8_t* b = row + size_t(g32) * 17;
        const float d = e8m0_to_fp32_half(b[0]);
        const uint8_t* qs = b + 1;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint8_t q0 = qs[4 * k + 0], q1 = qs[4 * k + 1];
            const uint8_t q2 = qs[4 * k + 2], q3 = qs[4 * k + 3];
            const float4 xlo = load_f4(x32 + k * 4);
            const float4 xhi = load_f4(x32 + 16 + k * 4);
            acc = fmaf(float(tbl_mxfp4[q0 & 0x0Fu]), xlo.x,
                  fmaf(float(tbl_mxfp4[q1 & 0x0Fu]), xlo.y,
                  fmaf(float(tbl_mxfp4[q2 & 0x0Fu]), xlo.z,
                  fmaf(float(tbl_mxfp4[q3 & 0x0Fu]), xlo.w,
                  fmaf(float(tbl_mxfp4[q0 >> 4]), xhi.x,
                  fmaf(float(tbl_mxfp4[q1 >> 4]), xhi.y,
                  fmaf(float(tbl_mxfp4[q2 >> 4]), xhi.z,
                  fmaf(float(tbl_mxfp4[q3 >> 4]), xhi.w, acc))))))));
        }
        return d * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::Q2_0)) {
        const uint8_t* b = row + size_t(g32 >> 1) * 18;
        const float d = fp16_bits_to_f32(load_u16(b));
        const uint8_t* qs = b + 2 + ((g32 & 1) ? 8 : 0);
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint8_t q = qs[k];
            const float4 x = load_f4(x32 + k * 4);
            acc = fmaf(float(int(q & 3u) - 1), x.x,
                  fmaf(float(int((q >> 2) & 3u) - 1), x.y,
                  fmaf(float(int((q >> 4) & 3u) - 1), x.z,
                  fmaf(float(int(q >> 6) - 1), x.w, acc))));
        }
        return d * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ4_NL)) {
        const uint8_t* b = row + size_t(g32) * 18;
        const float d = fp16_bits_to_f32(load_u16(b));
        const uint8_t* qs = b + 2;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint8_t q0 = qs[4 * k + 0], q1 = qs[4 * k + 1];
            const uint8_t q2 = qs[4 * k + 2], q3 = qs[4 * k + 3];
            const float4 xlo = load_f4(x32 + k * 4);
            const float4 xhi = load_f4(x32 + 16 + k * 4);
            acc = fmaf(float(tbl_iq4nl[q0 & 0x0Fu]), xlo.x,
                  fmaf(float(tbl_iq4nl[q1 & 0x0Fu]), xlo.y,
                  fmaf(float(tbl_iq4nl[q2 & 0x0Fu]), xlo.z,
                  fmaf(float(tbl_iq4nl[q3 & 0x0Fu]), xlo.w,
                  fmaf(float(tbl_iq4nl[q0 >> 4]), xhi.x,
                  fmaf(float(tbl_iq4nl[q1 >> 4]), xhi.y,
                  fmaf(float(tbl_iq4nl[q2 >> 4]), xhi.z,
                  fmaf(float(tbl_iq4nl[q3 >> 4]), xhi.w, acc))))))));
        }
        return d * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ4_XS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 136;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint16_t scales_h = load_u16(b + 2);
        const uint8_t* scales_l = b + 4;
        const int ls = int((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                       int(((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * float(ls - 32);
        const uint8_t* qs = b + 8 + ib * 16;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q4 = load_u32(qs + 4 * k);
            const uint32_t q0 = q4 & 0xFFu, q1 = (q4 >> 8) & 0xFFu;
            const uint32_t q2 = (q4 >> 16) & 0xFFu, q3 = q4 >> 24;
            const float4 xlo = load_f4(x32 + k * 4);
            const float4 xhi = load_f4(x32 + 16 + k * 4);
            acc = fmaf(float(tbl_iq4nl[q0 & 0x0Fu]), xlo.x,
                  fmaf(float(tbl_iq4nl[q1 & 0x0Fu]), xlo.y,
                  fmaf(float(tbl_iq4nl[q2 & 0x0Fu]), xlo.z,
                  fmaf(float(tbl_iq4nl[q3 & 0x0Fu]), xlo.w,
                  fmaf(float(tbl_iq4nl[q0 >> 4]), xhi.x,
                  fmaf(float(tbl_iq4nl[q1 >> 4]), xhi.y,
                  fmaf(float(tbl_iq4nl[q2 >> 4]), xhi.z,
                  fmaf(float(tbl_iq4nl[q3 >> 4]), xhi.w, acc))))))));
        }
        return dl * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_XXS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 66;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint32_t aux0 = load_u32(b + 2 + ib * 8);
        const uint32_t aux1 = load_u32(b + 2 + ib * 8 + 4);
        const float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
        float acc = 0.0f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = (aux0 >> (8 * l)) & 0xFFu;
            const uint32_t sg = ksigns_parity((aux1 >> (7 * l)) & 127u);
            const uint64_t g = tbl_iq2xxs[idx];
            acc += dot4_u32_signed(uint32_t(g), sg, load_f4(x32 + l * 8));
            acc += dot4_u32_signed(uint32_t(g >> 32), sg >> 4, load_f4(x32 + l * 8 + 4));
        }
        return db * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_XS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 74;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t sc_b = b[66 + ib];
        const float db0 = d * (0.5f + float(sc_b & 0x0Fu)) * 0.25f;
        const float db1 = d * (0.5f + float(sc_b >> 4))    * 0.25f;
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            const uint16_t q16 = load_u16(b + 2 + (4 * ib + l) * 2);
            const uint64_t g = tbl_iq2xs[q16 & 511u];
            const uint32_t sg = ksigns_parity(uint32_t(q16 >> 9));
            acc0 += dot4_u32_signed(uint32_t(g), sg, load_f4(x32 + l * 8));
            acc0 += dot4_u32_signed(uint32_t(g >> 32), sg >> 4, load_f4(x32 + l * 8 + 4));
        }
        #pragma unroll
        for (int l = 2; l < 4; ++l) {
            const uint16_t q16 = load_u16(b + 2 + (4 * ib + l) * 2);
            const uint64_t g = tbl_iq2xs[q16 & 511u];
            const uint32_t sg = ksigns_parity(uint32_t(q16 >> 9));
            acc1 += dot4_u32_signed(uint32_t(g), sg, load_f4(x32 + l * 8));
            acc1 += dot4_u32_signed(uint32_t(g >> 32), sg >> 4, load_f4(x32 + l * 8 + 4));
        }
        return fmaf(db0, acc0, db1 * acc1);
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ2_S)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 82;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t* qs    = b + 2 + ib * 4;
        const uint8_t* signs = b + 34 + ib * 4;
        const uint8_t  qh_b  = b[66 + ib];
        const uint8_t  sc_b  = b[74 + ib];
        const float db0 = d * (0.5f + float(sc_b & 0x0Fu)) * 0.25f;
        const float db1 = d * (0.5f + float(sc_b >> 4))    * 0.25f;
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            const uint32_t idx = uint32_t(qs[l]) | ((uint32_t(qh_b) << (8 - 2 * l)) & 0x300u);
            const uint64_t g = tbl_iq2s[idx];
            const uint32_t sg = signs[l];
            acc0 += dot4_u32_signed(uint32_t(g), sg, load_f4(x32 + l * 8));
            acc0 += dot4_u32_signed(uint32_t(g >> 32), sg >> 4, load_f4(x32 + l * 8 + 4));
        }
        #pragma unroll
        for (int l = 2; l < 4; ++l) {
            const uint32_t idx = uint32_t(qs[l]) | ((uint32_t(qh_b) << (8 - 2 * l)) & 0x300u);
            const uint64_t g = tbl_iq2s[idx];
            const uint32_t sg = signs[l];
            acc1 += dot4_u32_signed(uint32_t(g), sg, load_f4(x32 + l * 8));
            acc1 += dot4_u32_signed(uint32_t(g >> 32), sg >> 4, load_f4(x32 + l * 8 + 4));
        }
        return fmaf(db0, acc0, db1 * acc1);
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ3_XXS)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 98;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t* qs = b + 2 + ib * 8;
        const uint32_t aux32 = load_u32(b + 66 + ib * 4);
        const float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
        float acc = 0.0f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t sg = ksigns_parity((aux32 >> (7 * l)) & 127u);
            const uint32_t g1 = tbl_iq3xxs[qs[2 * l + 0]];
            const uint32_t g2 = tbl_iq3xxs[qs[2 * l + 1]];
            acc += dot4_u32_signed(g1, sg, load_f4(x32 + l * 8));
            acc += dot4_u32_signed(g2, sg >> 4, load_f4(x32 + l * 8 + 4));
        }
        return db * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::IQ3_S)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 110;
        const float d = fp16_bits_to_f32(load_u16(b + 0));
        const uint8_t* qs    = b + 2 + ib * 8;
        const uint8_t  qh_b  = b[66 + ib];
        const uint8_t* signs = b + 74 + ib * 4;
        const uint8_t  sc_b  = b[106 + (ib >> 1)];
        const int sc4 = (ib & 1) ? (sc_b >> 4) : (sc_b & 0x0Fu);
        const float db = d * float(1 + 2 * sc4);
        float acc = 0.0f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx1 = uint32_t(qs[2 * l + 0]) | ((uint32_t(qh_b) << (8 - 2 * l)) & 256u);
            const uint32_t idx2 = uint32_t(qs[2 * l + 1]) | ((uint32_t(qh_b) << (7 - 2 * l)) & 256u);
            const uint32_t g1 = tbl_iq3s[idx1];
            const uint32_t g2 = tbl_iq3s[idx2];
            const uint32_t sg = signs[l];
            acc += dot4_u32_signed(g1, sg, load_f4(x32 + l * 8));
            acc += dot4_u32_signed(g2, sg >> 4, load_f4(x32 + l * 8 + 4));
        }
        return db * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::Q4_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 144;
        const float d    = fp16_bits_to_f32(load_u16(b + 0));
        const float dmin = fp16_bits_to_f32(load_u16(b + 2));
        uint8_t sc, m;
        get_scale_min_k4(ib, b + 4, sc, m);
        const float ds = d * float(sc);
        const float dm = dmin * float(m);
        const uint8_t* ql = b + 16 + (ib >> 1) * 32;
        float sum_q = 0.0f, sum_x = 0.0f;
        if ((ib & 1) == 0) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float4 x = load_f4(x32 + k * 4);
                sum_q = fmaf(float(ql[4*k+0] & 0x0Fu), x.x,
                        fmaf(float(ql[4*k+1] & 0x0Fu), x.y,
                        fmaf(float(ql[4*k+2] & 0x0Fu), x.z,
                        fmaf(float(ql[4*k+3] & 0x0Fu), x.w, sum_q))));
                sum_x += (x.x + x.y) + (x.z + x.w);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float4 x = load_f4(x32 + k * 4);
                sum_q = fmaf(float(ql[4*k+0] >> 4), x.x,
                        fmaf(float(ql[4*k+1] >> 4), x.y,
                        fmaf(float(ql[4*k+2] >> 4), x.z,
                        fmaf(float(ql[4*k+3] >> 4), x.w, sum_q))));
                sum_x += (x.x + x.y) + (x.z + x.w);
            }
        }
        return fmaf(ds, sum_q, -dm * sum_x);
    } else if constexpr (TYPE == uint32_t(GgmlType::Q5_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const uint8_t* b = row + size_t(sb) * 176;
        const float d    = fp16_bits_to_f32(load_u16(b + 0));
        const float dmin = fp16_bits_to_f32(load_u16(b + 2));
        uint8_t sc, m;
        get_scale_min_k4(ib, b + 4, sc, m);
        const float ds = d * float(sc);
        const float dm = dmin * float(m);
        const uint8_t* qh = b + 16;
        const uint8_t* ql = b + 48 + (ib >> 1) * 32;
        const uint32_t u = uint32_t(1u << ib);
        float sum_q = 0.0f, sum_x = 0.0f;
        if ((ib & 1) == 0) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float4 x = load_f4(x32 + k * 4);
                const uint32_t ql4 = load_u32(ql + 4 * k);
                const uint32_t qh4 = load_u32(qh + 4 * k);
                sum_q = fmaf(float(int(ql4 & 0x0Fu) + ((qh4 & u) ? 16 : 0)), x.x,
                        fmaf(float(int((ql4 >> 8) & 0x0Fu) + (((qh4 >> 8) & u) ? 16 : 0)), x.y,
                        fmaf(float(int((ql4 >> 16) & 0x0Fu) + (((qh4 >> 16) & u) ? 16 : 0)), x.z,
                        fmaf(float(int((ql4 >> 24) & 0x0Fu) + (((qh4 >> 24) & u) ? 16 : 0)), x.w, sum_q))));
                sum_x += (x.x + x.y) + (x.z + x.w);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float4 x = load_f4(x32 + k * 4);
                const uint32_t ql4 = load_u32(ql + 4 * k);
                const uint32_t qh4 = load_u32(qh + 4 * k);
                sum_q = fmaf(float(int((ql4 >> 4) & 0x0Fu) + ((qh4 & u) ? 16 : 0)), x.x,
                        fmaf(float(int((ql4 >> 12) & 0x0Fu) + (((qh4 >> 8) & u) ? 16 : 0)), x.y,
                        fmaf(float(int((ql4 >> 20) & 0x0Fu) + (((qh4 >> 16) & u) ? 16 : 0)), x.z,
                        fmaf(float(int(ql4 >> 28) + (((qh4 >> 24) & u) ? 16 : 0)), x.w, sum_q))));
                sum_x += (x.x + x.y) + (x.z + x.w);
            }
        }
        return fmaf(ds, sum_q, -dm * sum_x);
    } else if constexpr (TYPE == uint32_t(GgmlType::Q6_K)) {
        const int sb = g32 >> 3;
        const int ib = g32 & 7;
        const int half128 = ib >> 2;
        const int qtr = ib & 3;
        const uint8_t* b = row + size_t(sb) * 210;
        const uint8_t* ql = b + half128 * 64 + (qtr & 1) * 32;
        const uint8_t* qh = b + 128 + half128 * 32;
        const int8_t*  sc = reinterpret_cast<const int8_t*>(b + 192) + half128 * 8;
        const float d = fp16_bits_to_f32(load_u16(b + 208));
        const int ql_shr = (qtr >= 2) ? 4 : 0;
        const int qh_shr = qtr * 2;
        const int sc_off = qtr * 2;
        float s0 = 0.0f, s1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 x = load_f4(x32 + k * 4);
            const int l0 = 4 * k;
            const int q0 = int(((ql[l0+0] >> ql_shr) & 0x0Fu) | (((qh[l0+0] >> qh_shr) & 3u) << 4)) - 32;
            const int q1 = int(((ql[l0+1] >> ql_shr) & 0x0Fu) | (((qh[l0+1] >> qh_shr) & 3u) << 4)) - 32;
            const int q2 = int(((ql[l0+2] >> ql_shr) & 0x0Fu) | (((qh[l0+2] >> qh_shr) & 3u) << 4)) - 32;
            const int q3 = int(((ql[l0+3] >> ql_shr) & 0x0Fu) | (((qh[l0+3] >> qh_shr) & 3u) << 4)) - 32;
            s0 = fmaf(float(q0), x.x, fmaf(float(q1), x.y, fmaf(float(q2), x.z, fmaf(float(q3), x.w, s0))));
        }
        #pragma unroll
        for (int k = 4; k < 8; ++k) {
            const float4 x = load_f4(x32 + k * 4);
            const int l0 = 4 * k;
            const int q0 = int(((ql[l0+0] >> ql_shr) & 0x0Fu) | (((qh[l0+0] >> qh_shr) & 3u) << 4)) - 32;
            const int q1 = int(((ql[l0+1] >> ql_shr) & 0x0Fu) | (((qh[l0+1] >> qh_shr) & 3u) << 4)) - 32;
            const int q2 = int(((ql[l0+2] >> ql_shr) & 0x0Fu) | (((qh[l0+2] >> qh_shr) & 3u) << 4)) - 32;
            const int q3 = int(((ql[l0+3] >> ql_shr) & 0x0Fu) | (((qh[l0+3] >> qh_shr) & 3u) << 4)) - 32;
            s1 = fmaf(float(q0), x.x, fmaf(float(q1), x.y, fmaf(float(q2), x.z, fmaf(float(q3), x.w, s1))));
        }
        return d * fmaf(float(sc[sc_off]), s0, float(sc[sc_off + 1]) * s1);
    } else if constexpr (TYPE == uint32_t(GgmlType::Q8_0)) {
        const uint8_t* b = row + size_t(g32) * 34;
        const float d = fp16_bits_to_f32(load_u16(b));
        const int8_t* qs = reinterpret_cast<const int8_t*>(b + 2);
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 x = load_f4(x32 + k * 4);
            acc = fmaf(float(qs[4*k+0]), x.x,
                  fmaf(float(qs[4*k+1]), x.y,
                  fmaf(float(qs[4*k+2]), x.z,
                  fmaf(float(qs[4*k+3]), x.w, acc))));
        }
        return d * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::Q4_0)) {
        const uint8_t* b = row + size_t(g32) * 18;
        const float d = fp16_bits_to_f32(load_u16(b));
        const uint8_t* qs = b + 2;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint8_t q0 = qs[4*k+0], q1 = qs[4*k+1], q2 = qs[4*k+2], q3 = qs[4*k+3];
            const float4 xlo = load_f4(x32 + k * 4);
            const float4 xhi = load_f4(x32 + 16 + k * 4);
            acc = fmaf(float(int(q0 & 0x0Fu) - 8), xlo.x,
                  fmaf(float(int(q1 & 0x0Fu) - 8), xlo.y,
                  fmaf(float(int(q2 & 0x0Fu) - 8), xlo.z,
                  fmaf(float(int(q3 & 0x0Fu) - 8), xlo.w,
                  fmaf(float(int(q0 >> 4) - 8), xhi.x,
                  fmaf(float(int(q1 >> 4) - 8), xhi.y,
                  fmaf(float(int(q2 >> 4) - 8), xhi.z,
                  fmaf(float(int(q3 >> 4) - 8), xhi.w, acc))))))));
        }
        return d * acc;
    } else if constexpr (TYPE == uint32_t(GgmlType::Q5_0)) {
        const uint8_t* b = row + size_t(g32) * 22;
        const float d = fp16_bits_to_f32(load_u16(b));
        const uint32_t qh = load_u32(b + 2);
        const uint8_t* qs = b + 6;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 xlo = load_f4(x32 + k * 4);
            const float4 xhi = load_f4(x32 + 16 + k * 4);
            const int j0 = 4 * k;
            const int a0 = (int(qs[j0+0] & 0x0Fu) | int(((qh >> (j0+0)) << 4) & 0x10u)) - 16;
            const int a1 = (int(qs[j0+1] & 0x0Fu) | int(((qh >> (j0+1)) << 4) & 0x10u)) - 16;
            const int a2 = (int(qs[j0+2] & 0x0Fu) | int(((qh >> (j0+2)) << 4) & 0x10u)) - 16;
            const int a3 = (int(qs[j0+3] & 0x0Fu) | int(((qh >> (j0+3)) << 4) & 0x10u)) - 16;
            const int b0 = (int(qs[j0+0] >> 4)    | int((qh >> (j0+12)) & 0x10u)) - 16;
            const int b1 = (int(qs[j0+1] >> 4)    | int((qh >> (j0+13)) & 0x10u)) - 16;
            const int b2 = (int(qs[j0+2] >> 4)    | int((qh >> (j0+14)) & 0x10u)) - 16;
            const int b3 = (int(qs[j0+3] >> 4)    | int((qh >> (j0+15)) & 0x10u)) - 16;
            acc = fmaf(float(a0), xlo.x, fmaf(float(a1), xlo.y, fmaf(float(a2), xlo.z, fmaf(float(a3), xlo.w,
                  fmaf(float(b0), xhi.x, fmaf(float(b1), xhi.y, fmaf(float(b2), xhi.z, fmaf(float(b3), xhi.w, acc))))))));
        }
        return d * acc;
    } else {
        float w[32];
        dequant_group32<TYPE>(row, g32, w);
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 x = load_f4(x32 + k * 4);
            acc = fmaf(w[4*k+0], x.x, fmaf(w[4*k+1], x.y, fmaf(w[4*k+2], x.z, fmaf(w[4*k+3], x.w, acc))));
        }
        return acc;
    }
}

// ============================================================================
// Runtime Type Dispatch Macro (covers all 20 GGML quant types cleanly)
// ============================================================================
#define DISPATCH_GGML_TYPE(TYPE_VAR, FN, ...)                                    \
    do {                                                                         \
        switch (TYPE_VAR) {                                                      \
            case uint32_t(GgmlType::F32):     FN<uint32_t(GgmlType::F32)>(__VA_ARGS__); break;     \
            case uint32_t(GgmlType::F16):     FN<uint32_t(GgmlType::F16)>(__VA_ARGS__); break;     \
            case uint32_t(GgmlType::BF16):    FN<uint32_t(GgmlType::BF16)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::MXFP4):   FN<uint32_t(GgmlType::MXFP4)>(__VA_ARGS__); break;   \
            case uint32_t(GgmlType::Q4_0):    FN<uint32_t(GgmlType::Q4_0)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q5_0):    FN<uint32_t(GgmlType::Q5_0)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q8_0):    FN<uint32_t(GgmlType::Q8_0)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q2_0):    FN<uint32_t(GgmlType::Q2_0)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q2_K):    FN<uint32_t(GgmlType::Q2_K)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q3_K):    FN<uint32_t(GgmlType::Q3_K)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q4_K):    FN<uint32_t(GgmlType::Q4_K)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q5_K):    FN<uint32_t(GgmlType::Q5_K)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::Q6_K):    FN<uint32_t(GgmlType::Q6_K)>(__VA_ARGS__); break;    \
            case uint32_t(GgmlType::IQ4_NL):  FN<uint32_t(GgmlType::IQ4_NL)>(__VA_ARGS__); break;  \
            case uint32_t(GgmlType::IQ4_XS):  FN<uint32_t(GgmlType::IQ4_XS)>(__VA_ARGS__); break;  \
            case uint32_t(GgmlType::IQ3_XXS): FN<uint32_t(GgmlType::IQ3_XXS)>(__VA_ARGS__); break; \
            case uint32_t(GgmlType::IQ3_S):   FN<uint32_t(GgmlType::IQ3_S)>(__VA_ARGS__); break;   \
            case uint32_t(GgmlType::IQ2_XXS): FN<uint32_t(GgmlType::IQ2_XXS)>(__VA_ARGS__); break; \
            case uint32_t(GgmlType::IQ2_XS):  FN<uint32_t(GgmlType::IQ2_XS)>(__VA_ARGS__); break;  \
            case uint32_t(GgmlType::IQ2_S):   FN<uint32_t(GgmlType::IQ2_S)>(__VA_ARGS__); break;   \
            default:                                                             \
                throw std::runtime_error("ggml_q: unsupported GGML type " + std::to_string(TYPE_VAR)); \
        }                                                                        \
    } while (0)

template <uint32_t TYPE>
void dequant_row_cpu_impl(const void* src, float* dst, int K) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    const int ng = K / 32;
    for (int g = 0; g < ng; ++g) {
        dequant_group32<TYPE>(p, g, dst + g * 32);
    }
}

template <uint32_t TYPE>
void vec_dot_cpu_impl(const void* w_row, const float* x, int K, float* out) {
    const uint8_t* p = static_cast<const uint8_t*>(w_row);
    const int ng = K / 32;
    float sum = 0.0f;
    for (int g = 0; g < ng; ++g) {
        sum += dot_group32<TYPE>(p, g, x + g * 32);
    }
    *out = sum;
}

template <uint32_t TYPE>
void gemv_rows_cpu_impl(const void* W, const float* x, float* y, int r0, int r1, int K) {
    const uint8_t* base = static_cast<const uint8_t*>(W);
    const size_t rb = row_bytes(TYPE, K);
    const int ng = K / 32;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* p = base + size_t(r) * rb;
        float sum = 0.0f;
        for (int g = 0; g < ng; ++g) sum += dot_group32<TYPE>(p, g, x + g * 32);
        y[r] = sum;
    }
}

template <uint32_t TYPE>
void moe_down_accum_rows_cpu_impl(
    const void* const* down_ptrs, const float* weights, const float* inter_all,
    int num_experts, float* y_out, int d0, int d1, int FF)
{
    const size_t rb = row_bytes(TYPE, FF);
    const int ng = FF / 32;
    for (int d = d0; d < d1; ++d) {
        float acc = 0.0f;
        for (int e = 0; e < num_experts; ++e) {
            const uint8_t* p = static_cast<const uint8_t*>(down_ptrs[e]) + size_t(d) * rb;
            const float* inter = inter_all + size_t(e) * size_t(FF);
            float sum = 0.0f;
            for (int g = 0; g < ng; ++g) sum += dot_group32<TYPE>(p, g, inter + g * 32);
            acc += weights[e] * sum;
        }
        y_out[d] = acc;
    }
}

// ============================================================================
// GPU Kernels
// ============================================================================

// M=1 GEMV: 128 threads (4 warps) per CTA, 1 warp = 1 output row (4 rows/CTA).
// Each lane processes strided 32-element groups g32 = lane, lane+32, ...
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_f32_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K, size_t rbytes,
    bool add_to_y, float scale)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint8_t* w_row = W + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        const float val = acc * scale;
        if (add_to_y) y[row] += val;
        else          y[row]  = val;
    }
}

// Fast vectorized BF16 GEMV: 128-bit coalesced uint4 loads (8 BF16 weights + 2x float4 x per step)
// Accelerates HC down/up/inject (97x/tok), router (48x/tok), and GDN alpha/beta (72x/tok) by ~2.5x!
__global__ __launch_bounds__(128)
void ggml_gemv_bf16_vec8_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K,
    bool add_to_y, float scale)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + size_t(row) * size_t(K));
    const float4* x4   = reinterpret_cast<const float4*>(x);
    const int n8 = K >> 3;
    float acc = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        const uint4 wv = __ldg(w_row + i);
        const float4 xa = x4[i * 2 + 0];
        const float4 xb = x4[i * 2 + 1];
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&wv.z);
        const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&wv.w);
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);
        acc = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w,
              fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc))))))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        const float val = acc * scale;
        if (add_to_y) y[row] += val;
        else          y[row]  = val;
    }
}

// M=1 GEMV for K with (ng <= 20) or ((ng & 31) == 16) (e.g. K=640, K=2560):
// 16-lane half-warp per row (8 rows/128-thread CTA)
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_f32_halfwarp_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K, size_t rbytes,
    bool add_to_y, float scale)
{
    const int hw   = threadIdx.x >> 4; // 0..7
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    if (row >= N) return;

    const uint8_t* w_row = W + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    }
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
    if (lane == 0) {
        const float val = acc * scale;
        if (add_to_y) y[row] += val;
        else          y[row]  = val;
    }
}

// Fast 4-warp Split-K BF16 GEMV (1 block per row) for small/medium N <= 512, K >= 2048
// Saturates all 48 WGPs on router (512x2560), gdn_alpha/beta (48x2560), shexp_gate_inp (1x2560)!
__global__ __launch_bounds__(128)
void ggml_gemv_bf16_vec8_splitk_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N, int K,
    bool add_to_y, float scale)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + size_t(row) * size_t(K));
    const float4* x4   = reinterpret_cast<const float4*>(x);
    const int n8 = K >> 3;
    float acc = 0.0f;
    for (int i = tid; i < n8; i += 128) {
        const uint4 wv = __ldg(w_row + i);
        const float4 xa = x4[i * 2 + 0];
        const float4 xb = x4[i * 2 + 1];
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&wv.z);
        const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&wv.w);
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2);
        const float2 f3 = __bfloat1622float2(b3);
        acc = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w,
              fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc))))))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    __shared__ float s_w[4];
    if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        const float val = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * scale;
        if (add_to_y) y[row] += val;
        else          y[row]  = val;
    }
}

// Fused LM-Head M=1 GEMV + CTA-level Argmax (16-lane half-warps, 8 rows/CTA, ZERO x-LDS overhead!):
// Reduces 248,320 rows -> 31,040 (max_val, max_idx) pairs without writing/reading full logits in VRAM!
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemv_argmax_halfwarp_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ block_max_val,
    int32_t* __restrict__ block_max_idx,
    int N, int K, size_t rbytes)
{
    const int hw   = threadIdx.x >> 4; // 0..7
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    const int ng   = K >> 5;

    float val = -3.402823466e+38f;
    if (row < N) {
        const uint8_t* w_row = W + size_t(row) * rbytes;
        float acc = 0.0f;
        for (int g = lane; g < ng; g += 16) {
            acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
        }
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
        val = acc;
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) {
        s_v[hw] = val;
        s_i[hw] = (row < N) ? row : 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = s_v[0];
        int32_t bi = s_i[0];
        #pragma unroll
        for (int j = 1; j < 8; ++j) {
            if (s_v[j] > bv) { bv = s_v[j]; bi = s_i[j]; }
        }
        block_max_val[blockIdx.x] = bv;
        block_max_idx[blockIdx.x] = bi;
    }
}

__global__ __launch_bounds__(256)
void ggml_argmax_reduce_blocks_kernel(
    const float* __restrict__ vals,
    const int32_t* __restrict__ idxs,
    int32_t* __restrict__ out_argmax,
    int nblocks)
{
    const int tid = threadIdx.x;
    float bv = -3.402823466e+38f;
    int32_t bi = 0;
    for (int i = tid; i < nblocks; i += 256) {
        const float v = vals[i];
        if (v > bv) { bv = v; bi = idxs[i]; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if ((tid & 31) == 0) {
        sv[tid >> 5] = bv;
        si[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = sv[0];
        int32_t fi = si[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > fv) { fv = sv[w]; fi = si[w]; }
        }
        *out_argmax = fi;
    }
}

template <uint32_t TYPE>
void launch_gemv_impl(const void* W, const float* x, float* y, int N, int K,
                      cudaStream_t stream, bool add_to_y, float scale) {
    if constexpr (TYPE == uint32_t(GgmlType::BF16)) {
        if ((K & 7) == 0) {
            if (N <= 512 && K >= 1024) {
                ggml_gemv_bf16_vec8_splitk_kernel<<<N, 128, 0, stream>>>(
                    static_cast<const uint16_t*>(W), x, y, N, K, add_to_y, scale);
                HF_CUDA_CHECK(cudaPeekAtLastError());
                return;
            }
            const int blocks = (N + 3) / 4;
            ggml_gemv_bf16_vec8_kernel<<<blocks, 128, 0, stream>>>(
                static_cast<const uint16_t*>(W), x, y, N, K, add_to_y, scale);
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
    }
    const size_t rb = row_bytes(TYPE, K);
    const int ng = K >> 5;
    // Use 16-lane half-warps when ng is not a multiple of 32 (e.g. K=640 ng=20, K=2560 ng=80 -> 5 exact iters, 0 idle lanes!)
    if ((ng <= 20) || ((ng & 31) == 16)) {
        const int blocks = (N + 7) / 8;
        ggml_gemv_f32_halfwarp_kernel<TYPE><<<blocks, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W), x, y, N, K, rb, add_to_y, scale);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        return;
    }
    const int blocks = (N + 3) / 4;
    ggml_gemv_f32_kernel<TYPE><<<blocks, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W), x, y, N, K, rb, add_to_y, scale);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_gemv_argmax_impl(const void* W, const float* x, float* d_scratch, int32_t* d_argmax,
                             int N, int K, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, K);
    const int blocks = (N + 7) / 8;
    float* b_vals = d_scratch;
    int32_t* b_idxs = reinterpret_cast<int32_t*>(d_scratch + blocks);
    ggml_gemv_argmax_halfwarp_kernel<TYPE><<<blocks, 128, 0, stream>>>(
        static_cast<const uint8_t*>(W), x, b_vals, b_idxs, N, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
    ggml_argmax_reduce_blocks_kernel<<<1, 256, 0, stream>>>(b_vals, b_idxs, d_argmax, blocks);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// GPU Dequantize W[N, K] -> BF16 [N, K]: 1 thread per 32-element group, vectorized 4x uint4 (128-bit) stores!
template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void ggml_dequant_bf16_kernel(
    const uint8_t* __restrict__ W,
    __nv_bfloat16* __restrict__ dst,
    int N, int K, size_t rbytes)
{
    const int ng = K >> 5;
    const size_t total_g = size_t(N) * size_t(ng);
    const size_t gid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total_g) return;
    const int row = int(gid / size_t(ng));
    const int g32 = int(gid - size_t(row) * size_t(ng));

    float vals[32];
    dequant_group32<TYPE>(W + size_t(row) * rbytes, g32, vals);
    uint4* out4 = reinterpret_cast<uint4*>(dst + size_t(row) * size_t(K) + size_t(g32) * 32);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const __nv_bfloat162 b0 = __halves2bfloat162(__float2bfloat16(vals[8*k+0]), __float2bfloat16(vals[8*k+1]));
        const __nv_bfloat162 b1 = __halves2bfloat162(__float2bfloat16(vals[8*k+2]), __float2bfloat16(vals[8*k+3]));
        const __nv_bfloat162 b2 = __halves2bfloat162(__float2bfloat16(vals[8*k+4]), __float2bfloat16(vals[8*k+5]));
        const __nv_bfloat162 b3 = __halves2bfloat162(__float2bfloat16(vals[8*k+6]), __float2bfloat16(vals[8*k+7]));
        uint4 v;
        v.x = *reinterpret_cast<const uint32_t*>(&b0);
        v.y = *reinterpret_cast<const uint32_t*>(&b1);
        v.z = *reinterpret_cast<const uint32_t*>(&b2);
        v.w = *reinterpret_cast<const uint32_t*>(&b3);
        out4[k] = v;
    }
}

template <uint32_t TYPE>
void launch_dequant_bf16_impl(const void* W, __nv_bfloat16* dst, int N, int K, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, K);
    const size_t total_g = size_t(N) * size_t(K >> 5);
    const int blocks = int((total_g + 255) / 256);
    ggml_dequant_bf16_kernel<TYPE><<<blocks, 256, 0, stream>>>(
        static_cast<const uint8_t*>(W), dst, N, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ __launch_bounds__(256)
void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2bfloat16(src[idx]);
}

__global__ __launch_bounds__(256)
void f32_to_bf16_vec4_kernel(const float4* __restrict__ src, uint2* __restrict__ dst, size_t n4) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    const float4 v = src[idx];
    const __nv_bfloat162 b0 = __halves2bfloat162(__float2bfloat16(v.x), __float2bfloat16(v.y));
    const __nv_bfloat162 b1 = __halves2bfloat162(__float2bfloat16(v.z), __float2bfloat16(v.w));
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&b0);
    out.y = *reinterpret_cast<const uint32_t*>(&b1);
    dst[idx] = out;
}

__global__ __launch_bounds__(256)
void bf16_tile_to_f32_strided_kernel(
    const __nv_bfloat16* __restrict__ src, // [M, tile_N]
    float* __restrict__ dst,               // [M, N]
    int M, int N, int n0, int tile_N)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = size_t(M) * size_t(tile_N);
    if (idx >= tot) return;
    const int m = int(idx / size_t(tile_N));
    const int j = int(idx - size_t(m) * size_t(tile_N));
    dst[size_t(m) * size_t(N) + size_t(n0 + j)] = __bfloat162float(src[idx]);
}

__global__ __launch_bounds__(256)
void bf16_tile_to_f32_strided_vec4_kernel(
    const uint2* __restrict__ src4, // [M, tile_N/4]
    float4* __restrict__ dst4,      // [M, N/4]
    int M, int N4, int n0_4, int tile_N4)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = size_t(M) * size_t(tile_N4);
    if (idx >= tot) return;
    const int m = int(idx / size_t(tile_N4));
    const int j = int(idx - size_t(m) * size_t(tile_N4));
    const uint2 u = src4[idx];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    dst4[size_t(m) * size_t(N4) + size_t(n0_4 + j)] = make_float4(f0.x, f0.y, f1.x, f1.y);
}

// Embed lookup for M tokens: 1 thread per 32-element group
template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void ggml_embed_lookup_kernel(
    const uint8_t* __restrict__ embd,
    const int32_t* __restrict__ tok_ids,
    float* __restrict__ out,
    int M, int H, size_t rbytes)
{
    const int ng = H >> 5;
    const size_t gid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= size_t(M) * size_t(ng)) return;
    const int m = int(gid / size_t(ng));
    const int g = int(gid - size_t(m) * size_t(ng));
    const int tok = tok_ids[m];
    float vals[32];
    dequant_group32<TYPE>(embd + size_t(tok) * rbytes, g, vals);
    float* dst = out + size_t(m) * size_t(H) + size_t(g) * 32;
    #pragma unroll
    for (int j = 0; j < 32; ++j) dst[j] = vals[j];
}

template <uint32_t TYPE>
void launch_embed_impl(const void* embd, const int32_t* tok_ids, float* out, int M, int H, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    const size_t tot = size_t(M) * size_t(H >> 5);
    const int blocks = int((tot + 255) / 256);
    ggml_embed_lookup_kernel<TYPE><<<blocks, 256, 0, stream>>>(
        static_cast<const uint8_t*>(embd), tok_ids, out, M, H, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Fused M=1 MoE Gate+Up+SiLU across `num_active` experts (16-lane half-warp, 0 idle lanes for H=2560!)
template <uint32_t GTYPE, uint32_t UTYPE>
__global__ __launch_bounds__(128)
void ggml_moe_gate_up_silu_m1_kernel(
    const void* const* __restrict__ gate_ptrs,
    const void* const* __restrict__ up_ptrs,
    const float* __restrict__ x,
    float* __restrict__ inter,
    int num_active, int H, int FF,
    size_t g_rbytes, size_t u_rbytes,
    const int32_t* __restrict__ d_num_active)
{
    const int e    = blockIdx.y;
    const int n_act = d_num_active ? *d_num_active : num_active;
    const int hw   = threadIdx.x >> 4; // 0..7 (16-lane half-warp: H=2560 -> ng=80 -> 5 exact iters, 0 idle lanes!)
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    if (e >= n_act || row >= FF) return;

    const uint8_t* g_row = static_cast<const uint8_t*>(gate_ptrs[e]) + size_t(row) * g_rbytes;
    const uint8_t* u_row = static_cast<const uint8_t*>(up_ptrs[e])   + size_t(row) * u_rbytes;
    const int ng = H >> 5;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        const float* x32 = x + (g << 5);
        g_acc += dot_group32<GTYPE>(g_row, g, x32);
        u_acc += dot_group32<UTYPE>(u_row, g, x32);
    }
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 8);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 8);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 4);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 4);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 2);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 2);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 1);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 1);
    if (lane == 0) {
        const float silu_g = g_acc / (1.0f + __expf(-g_acc));
        inter[e * FF + row] = silu_g * u_acc;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_proj_m1_kernel(
    const void* const* __restrict__ ptrs,
    const float* __restrict__ x,
    float* __restrict__ out,
    int num_active, int H, int FF, size_t rbytes,
    const int32_t* __restrict__ d_num_active)
{
    const int e    = blockIdx.y;
    const int n_act = d_num_active ? *d_num_active : num_active;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (e >= n_act || row >= FF) return;
    const uint8_t* w_row = static_cast<const uint8_t*>(ptrs[e]) + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) out[e * FF + row] = acc;
}

__global__ __launch_bounds__(256)
void relu_clamp16_sqr_f32_kernel(
    float* __restrict__ values,
    int num_active, int FF,
    const int32_t* __restrict__ d_num_active)
{
    int n_act = d_num_active ? *d_num_active : num_active;
    n_act = n_act < 0 ? 0 : (n_act > num_active ? num_active : n_act);
    const size_t active = size_t(n_act) * size_t(FF);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= active) return;
    values[idx] = relu_clamp16_sqr_device(values[idx]);
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_up_mul_silu_m1_kernel(
    const void* const* __restrict__ ptrs,
    const float* __restrict__ x,
    float* __restrict__ gate_inout,
    int num_active, int H, int FF, size_t rbytes,
    const int32_t* __restrict__ d_num_active)
{
    const int e    = blockIdx.y;
    const int n_act = d_num_active ? *d_num_active : num_active;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (e >= n_act || row >= FF) return;
    const uint8_t* w_row = static_cast<const uint8_t*>(ptrs[e]) + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(w_row, g, x + (g << 5));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        const float gv = gate_inout[e * FF + row];
        gate_inout[e * FF + row] = (gv / (1.0f + __expf(-gv))) * acc;
    }
}

template <uint32_t TYPE>
void launch_moe_gate_up_same_impl(const void* const* g_ptrs, const void* const* u_ptrs,
                                  const float* x, float* inter, int num_active, int H, int FF,
                                  const int32_t* d_num_active, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 7) / 8, num_active);
    ggml_moe_gate_up_silu_m1_kernel<TYPE, TYPE><<<grid, 128, 0, stream>>>(
        g_ptrs, u_ptrs, x, inter, num_active, H, FF, rb, rb, d_num_active);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_gate_only_impl(const void* const* g_ptrs, const float* x, float* inter,
                               int num_active, int H, int FF,
                               const int32_t* d_num_active, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 3) / 4, num_active);
    ggml_moe_proj_m1_kernel<TYPE><<<grid, 128, 0, stream>>>(
        g_ptrs, x, inter, num_active, H, FF, rb, d_num_active);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_up_mul_impl(const void* const* u_ptrs, const float* x, float* inter,
                            int num_active, int H, int FF,
                            const int32_t* d_num_active, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 3) / 4, num_active);
    ggml_moe_up_mul_silu_m1_kernel<TYPE><<<grid, 128, 0, stream>>>(
        u_ptrs, x, inter, num_active, H, FF, rb, d_num_active);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Fused M=1 MoE Down+Accumulate across `num_active` experts (16-lane half-warps, 8 rows/CTA)
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_down_accum_m1_hw_kernel(
    const void* const* __restrict__ down_ptrs,
    const float* __restrict__ weights,
    const float* __restrict__ inter,
    float* __restrict__ y_out,
    int num_active, int H, int FF, size_t rbytes, bool add_to_y,
    const int32_t* __restrict__ d_num_active)
{
    int n_act = d_num_active ? *d_num_active : num_active;
    n_act = n_act < 0 ? 0 : (n_act > num_active ? num_active : n_act);
    if (n_act <= 0 && add_to_y) return;
    const int hw   = threadIdx.x >> 4; // 0..7
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    if (row >= H) return;

    const int ng = FF >> 5;
    float total = 0.0f;
    for (int e = 0; e < n_act; ++e) {
        const uint8_t* w_row = static_cast<const uint8_t*>(down_ptrs[e]) + size_t(row) * rbytes;
        const float* in_e = inter + size_t(e) * size_t(FF);
        float acc = 0.0f;
        for (int g = lane; g < ng; g += 16) {
            acc += dot_group32<TYPE>(w_row, g, in_e + (g << 5));
        }
        total = fmaf(weights[e], acc, total);
    }
    total += __shfl_down_sync(0xFFFFFFFFu, total, 8);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 4);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 2);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 1);
    if (lane == 0) {
        if (add_to_y) y_out[row] += total;
        else          y_out[row]  = total;
    }
}

template <uint32_t TYPE>
void launch_moe_down_impl(const void* const* d_ptrs, const float* weights, const float* inter,
                          float* y_out, int num_active, int H, int FF, bool add_to_y,
                          const int32_t* d_num_active, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, FF);
    const int blocks = (H + 7) / 8;
    ggml_moe_down_accum_m1_hw_kernel<TYPE><<<blocks, 128, 0, stream>>>(
        d_ptrs, weights, inter, y_out, num_active, H, FF, rb, add_to_y, d_num_active);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Fused M=1 Shared Expert Gate+Up+SiLU (16-lane half-warps: H=2560 -> ng=80 -> 5 exact iters, 0 idle lanes!)
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gate_up_silu_single_same_m1_kernel(
    const uint8_t* __restrict__ gate_w,
    const uint8_t* __restrict__ up_w,
    const float* __restrict__ x,
    float* __restrict__ inter,
    int H, int FF, size_t rbytes)
{
    const int hw   = threadIdx.x >> 4; // 0..7
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    if (row >= FF) return;
    const uint8_t* g_row = gate_w + size_t(row) * rbytes;
    const uint8_t* u_row = up_w   + size_t(row) * rbytes;
    const int ng = H >> 5;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        const float* x32 = x + (g << 5);
        g_acc += dot_group32<TYPE>(g_row, g, x32);
        u_acc += dot_group32<TYPE>(u_row, g, x32);
    }
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 8);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 8);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 4);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 4);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 2);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 2);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 1);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 1);
    if (lane == 0) {
        inter[row] = (g_acc / (1.0f + __expf(-g_acc))) * u_acc;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_up_mul_silu_single_m1_kernel(
    const uint8_t* __restrict__ up_w,
    const float* __restrict__ x,
    float* __restrict__ gate_inout,
    int H, int FF, size_t rbytes)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= FF) return;
    const uint8_t* u_row = up_w + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(u_row, g, x + (g << 5));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        const float gv = gate_inout[row];
        gate_inout[row] = (gv / (1.0f + __expf(-gv))) * acc;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_shexp_down_gated_m1_kernel(
    const uint8_t* __restrict__ down_w,
    const float* __restrict__ inter,
    const float* __restrict__ d_logit,
    float* __restrict__ y_out,
    int H, int FF, size_t rbytes, bool add_to_y)
{
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (row >= H) return;
    const uint8_t* w_row = down_w + size_t(row) * rbytes;
    const int ng = FF >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 16) acc += dot_group32<TYPE>(w_row, g, inter + (g << 5));
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
    if (lane == 0) {
        const float g = 1.0f / (1.0f + __expf(-d_logit[0]));
        const float val = g * acc;
        if (add_to_y) y_out[row] += val;
        else          y_out[row]  = val;
    }
}

template <uint32_t TYPE>
void launch_gate_up_single_same_impl(const void* g_dev, const void* u_dev, const float* x,
                                     float* inter, int H, int FF, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    ggml_gate_up_silu_single_same_m1_kernel<TYPE><<<(FF + 7) / 8, 128, 0, stream>>>(
        static_cast<const uint8_t*>(g_dev), static_cast<const uint8_t*>(u_dev), x, inter, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_up_mul_silu_single_impl(const void* u_dev, const float* x, float* inter,
                                    int H, int FF, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    ggml_up_mul_silu_single_m1_kernel<TYPE><<<(FF + 3) / 4, 128, 0, stream>>>(
        static_cast<const uint8_t*>(u_dev), x, inter, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_shexp_down_gated_impl(const void* d_dev, const float* inter, const float* d_logit,
                                  float* y_out, int H, int FF, bool add_to_y, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, FF);
    ggml_shexp_down_gated_m1_kernel<TYPE><<<(H + 7) / 8, 128, 0, stream>>>(
        static_cast<const uint8_t*>(d_dev), inter, d_logit, y_out, H, FF, rb, add_to_y);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Batched M>1 direct-quant MoE across many (expert, token) pairs in 2 total GPU launches!
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_batched_gate_up_silu_same_kernel(
    const void* const* __restrict__ pair_gate_ptrs,
    const void* const* __restrict__ pair_up_ptrs,
    const int32_t* __restrict__ pair_tok,
    const float* __restrict__ x_f32,
    float* __restrict__ inter_f32,
    int num_pairs, int H, int FF, size_t rbytes)
{
    const int p    = blockIdx.y;
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (p >= num_pairs || row >= FF) return;

    const float* xt = x_f32 + size_t(pair_tok[p]) * size_t(H);
    const uint8_t* g_row = static_cast<const uint8_t*>(pair_gate_ptrs[p]) + size_t(row) * rbytes;
    const uint8_t* u_row = static_cast<const uint8_t*>(pair_up_ptrs[p])   + size_t(row) * rbytes;
    const int ng = H >> 5;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (int g = lane; g < ng; g += 16) {
        const float* x32 = xt + (g << 5);
        g_acc += dot_group32<TYPE>(g_row, g, x32);
        u_acc += dot_group32<TYPE>(u_row, g, x32);
    }
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 8);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 8);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 4);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 4);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 2);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 2);
    g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, 1);
    u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, 1);
    if (lane == 0) {
        inter_f32[size_t(p) * size_t(FF) + size_t(row)] = (g_acc / (1.0f + __expf(-g_acc))) * u_acc;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_batched_proj_kernel(
    const void* const* __restrict__ pair_w_ptrs,
    const int32_t* __restrict__ pair_tok,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32,
    int num_pairs, int H, int FF, size_t rbytes, bool mul_silu)
{
    const int p    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (p >= num_pairs || row >= FF) return;

    const float* xt = x_f32 + size_t(pair_tok[p]) * size_t(H);
    const uint8_t* w_row = static_cast<const uint8_t*>(pair_w_ptrs[p]) + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(w_row, g, xt + (g << 5));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        const size_t idx = size_t(p) * size_t(FF) + size_t(row);
        if (mul_silu) {
            const float gv = out_f32[idx];
            out_f32[idx] = (gv / (1.0f + __expf(-gv))) * acc;
        } else {
            out_f32[idx] = acc;
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_batched_down_accum_kernel(
    const void* const* __restrict__ tok_down_ptrs,
    const int32_t* __restrict__ tok_pair_idx,
    const float* __restrict__ tok_weights,
    const int32_t* __restrict__ tok_offsets,
    const float* __restrict__ inter_f32,
    float* __restrict__ y_out_f32,
    int M, int H, int FF, size_t rbytes)
{
    const int m    = blockIdx.y;
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (m >= M || row >= H) return;

    const int beg = tok_offsets[m];
    const int end = tok_offsets[m + 1];
    if (beg >= end) return;

    const int ng = FF >> 5;
    float total = 0.0f;
    for (int j = beg; j < end; ++j) {
        const uint8_t* w_row = static_cast<const uint8_t*>(tok_down_ptrs[j]) + size_t(row) * rbytes;
        const float* in_p = inter_f32 + size_t(tok_pair_idx[j]) * size_t(FF);
        float acc = 0.0f;
        for (int g = lane; g < ng; g += 16) {
            acc += dot_group32<TYPE>(w_row, g, in_p + (g << 5));
        }
        total = fmaf(tok_weights[j], acc, total);
    }
    total += __shfl_down_sync(0xFFFFFFFFu, total, 8);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 4);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 2);
    total += __shfl_down_sync(0xFFFFFFFFu, total, 1);
    if (lane == 0) {
        y_out_f32[size_t(m) * size_t(H) + size_t(row)] += total;
    }
}

template <uint32_t TYPE>
void launch_moe_batched_gate_up_same_impl(
    const void* const* g_ptrs, const void* const* u_ptrs, const int32_t* pair_tok,
    const float* x, float* inter, int num_pairs, int H, int FF, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 7) / 8, num_pairs);
    ggml_moe_batched_gate_up_silu_same_kernel<TYPE><<<grid, 128, 0, stream>>>(
        g_ptrs, u_ptrs, pair_tok, x, inter, num_pairs, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_batched_proj_impl(
    const void* const* w_ptrs, const int32_t* pair_tok,
    const float* x, float* out, int num_pairs, int H, int FF, bool mul_silu, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 3) / 4, num_pairs);
    ggml_moe_batched_proj_kernel<TYPE><<<grid, 128, 0, stream>>>(
        w_ptrs, pair_tok, x, out, num_pairs, H, FF, rb, mul_silu);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_batched_down_impl(
    const void* const* d_ptrs, const int32_t* pair_idx, const float* weights,
    const int32_t* tok_offsets, const float* inter, float* y_out,
    int M, int H, int FF, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, FF);
    dim3 grid((H + 7) / 8, M);
    ggml_moe_batched_down_accum_kernel<TYPE><<<grid, 128, 0, stream>>>(
        d_ptrs, pair_idx, weights, tok_offsets, inter, y_out, M, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Direct-quant small-M (cnt <= 8) MoE kernels for prefill: avoids 10 MB BF16 dequant + 3x rocBLAS GEMM!
template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_gate_up_silu_small_m_same_kernel(
    const uint8_t* __restrict__ gate_w,
    const uint8_t* __restrict__ up_w,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ tok_idx,
    float* __restrict__ inter_f32,
    int cnt, int H, int FF, size_t rbytes)
{
    const int t    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (t >= cnt || row >= FF) return;

    const float* xt = x_f32 + size_t(tok_idx[t]) * size_t(H);
    const uint8_t* g_row = gate_w + size_t(row) * rbytes;
    const uint8_t* u_row = up_w   + size_t(row) * rbytes;
    const int ng = H >> 5;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        const float* x32 = xt + (g << 5);
        g_acc += dot_group32<TYPE>(g_row, g, x32);
        u_acc += dot_group32<TYPE>(u_row, g, x32);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        g_acc += __shfl_down_sync(0xFFFFFFFFu, g_acc, off);
        u_acc += __shfl_down_sync(0xFFFFFFFFu, u_acc, off);
    }
    if (lane == 0) {
        inter_f32[size_t(t) * size_t(FF) + size_t(row)] = (g_acc / (1.0f + __expf(-g_acc))) * u_acc;
    }
}

__device__ __forceinline__ double shfl_down_f64(double v, int delta) {
    uint64_t bits;
    memcpy(&bits, &v, sizeof(bits));
    uint32_t lo = static_cast<uint32_t>(bits);
    uint32_t hi = static_cast<uint32_t>(bits >> 32);
    lo = __shfl_down_sync(0xFFFFFFFFu, lo, delta);
    hi = __shfl_down_sync(0xFFFFFFFFu, hi, delta);
    bits = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    double out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

__device__ __forceinline__ double dot_group32_mxfp4_f64(
    const uint8_t* __restrict__ row, int g32, const float* __restrict__ x32)
{
    const uint8_t* b = row + size_t(g32) * 17;
    const double d = static_cast<double>(e8m0_to_fp32_half(b[0]));
    const uint8_t* qs = b + 1;
    double acc = 0.0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        acc += static_cast<double>(d_kvalues_mxfp4[qs[j] & 0x0Fu]) * static_cast<double>(x32[j]);
        acc += static_cast<double>(d_kvalues_mxfp4[qs[j] >> 4]) * static_cast<double>(x32[j + 16]);
    }
    return d * acc;
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_proj_small_m_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ tok_idx,
    float* __restrict__ out_f32,
    int cnt, int H, int FF, size_t rbytes, bool mul_silu)
{
    const int t    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (t >= cnt || row >= FF) return;

    const float* xt = x_f32 + size_t(tok_idx[t]) * size_t(H);
    const uint8_t* w_row = W + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc_f32 = 0.0f;
    if constexpr (TYPE == uint32_t(GgmlType::MXFP4)) {
        double acc = 0.0;
        for (int g = lane; g < ng; g += 32) acc += dot_group32_mxfp4_f64(w_row, g, xt + (g << 5));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += shfl_down_f64(acc, off);
        acc_f32 = static_cast<float>(acc);
    } else {
        float acc = 0.0f;
        for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(w_row, g, xt + (g << 5));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        acc_f32 = acc;
    }
    if (lane == 0) {
        const size_t idx = size_t(t) * size_t(FF) + size_t(row);
        if (mul_silu) {
            const float gv = out_f32[idx];
            out_f32[idx] = (gv / (1.0f + __expf(-gv))) * acc_f32;
        } else {
            out_f32[idx] = acc_f32;
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_down_scatter_small_m_kernel(
    const uint8_t* __restrict__ down_w,
    const float* __restrict__ inter_f32,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ tok_w,
    float* __restrict__ y_out_f32,
    int cnt, int H, int FF, size_t rbytes)
{
    const int t    = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (t >= cnt || row >= H) return;

    const uint8_t* w_row = down_w + size_t(row) * rbytes;
    const float* in_t = inter_f32 + size_t(t) * size_t(FF);
    const int ng = FF >> 5;
    float acc_f32 = 0.0f;
    if constexpr (TYPE == uint32_t(GgmlType::MXFP4)) {
        double acc = 0.0;
        for (int g = lane; g < ng; g += 32) acc += dot_group32_mxfp4_f64(w_row, g, in_t + (g << 5));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += shfl_down_f64(acc, off);
        acc_f32 = static_cast<float>(acc);
    } else {
        float acc = 0.0f;
        for (int g = lane; g < ng; g += 32) acc += dot_group32<TYPE>(w_row, g, in_t + (g << 5));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        acc_f32 = acc;
    }
    if (lane == 0) {
        y_out_f32[size_t(tok_idx[t]) * size_t(H) + size_t(row)] += tok_w[t] * acc_f32;
    }
}

template <uint32_t TYPE>
void launch_moe_gate_up_small_same_impl(const void* g_dev, const void* u_dev, const float* x,
                                        const int32_t* tok_idx, float* inter, int cnt, int H, int FF, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 3) / 4, cnt);
    ggml_moe_gate_up_silu_small_m_same_kernel<TYPE><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(g_dev), static_cast<const uint8_t*>(u_dev),
        x, tok_idx, inter, cnt, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_proj_small_impl(const void* w_dev, const float* x, const int32_t* tok_idx,
                                float* out, int cnt, int H, int FF, bool mul_silu, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 3) / 4, cnt);
    ggml_moe_proj_small_m_kernel<TYPE><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(w_dev), x, tok_idx, out, cnt, H, FF, rb, mul_silu);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_down_scatter_small_impl(const void* d_dev, const float* inter, const int32_t* tok_idx,
                                        const float* tok_w, float* y_out, int cnt, int H, int FF, cudaStream_t stream) {
    const size_t rb = row_bytes(TYPE, FF);
    dim3 grid((H + 3) / 4, cnt);
    ggml_moe_down_scatter_small_m_kernel<TYPE><<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(d_dev), inter, tok_idx, tok_w, y_out, cnt, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// ============================================================================
// Expert-Grouped Multi-Token (TILE_T=8) Direct-Quant MoE Kernels
// Reads & dequantizes each expert weight matrix ONCE per tile of up to 8 tokens!
// ============================================================================
__device__ __forceinline__ float dot32_w_x_f4(const float w[32], const float* __restrict__ x32) {
    const float4* x4 = reinterpret_cast<const float4*>(x32);
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float4 x = x4[k];
        acc = fmaf(w[4*k+0], x.x, fmaf(w[4*k+1], x.y, fmaf(w[4*k+2], x.z, fmaf(w[4*k+3], x.w, acc))));
    }
    return acc;
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_grouped_gate_up_silu_same_kernel(
    const void* const* __restrict__ tile_gate_ptrs,
    const void* const* __restrict__ tile_up_ptrs,
    const int32_t* __restrict__ tile_pair_off,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ pair_tok,
    const float* __restrict__ x_f32,
    float* __restrict__ inter_f32,
    int num_tiles, int H, int FF, size_t rbytes)
{
    const int tile = blockIdx.y;
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (tile >= num_tiles) return;

    const int p0  = tile_pair_off[tile];
    const int cnt = tile_cnt[tile];
    __shared__ const float* s_x[8];
    if (threadIdx.x < cnt) {
        s_x[threadIdx.x] = x_f32 + size_t(pair_tok[p0 + threadIdx.x]) * size_t(H);
    }
    __syncthreads();
    if (row >= FF) return;

    const uint8_t* g_row = static_cast<const uint8_t*>(tile_gate_ptrs[tile]) + size_t(row) * rbytes;
    const uint8_t* u_row = static_cast<const uint8_t*>(tile_up_ptrs[tile])   + size_t(row) * rbytes;
    const int ng = H >> 5;

    if (cnt == 1) {
        const float* x0 = s_x[0];
        float ga = 0.0f, ua = 0.0f;
        for (int g = lane; g < ng; g += 16) {
            const float* x32 = x0 + (g << 5);
            ga += dot_group32<TYPE>(g_row, g, x32);
            ua += dot_group32<TYPE>(u_row, g, x32);
        }
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 8); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 8);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 4); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 4);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 2); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 2);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 1); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 1);
        if (lane == 0) {
            inter_f32[size_t(p0) * size_t(FF) + size_t(row)] = (ga / (1.0f + __expf(-ga))) * ua;
        }
        return;
    }

    float g_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float u_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float w[32];
    for (int g = lane; g < ng; g += 16) {
        const int xoff = g << 5;
        dequant_group32<TYPE>(g_row, g, w);
        for (int t = 0; t < cnt; ++t) {
            g_acc[t] += dot32_w_x_f4(w, s_x[t] + xoff);
        }
        dequant_group32<TYPE>(u_row, g, w);
        for (int t = 0; t < cnt; ++t) {
            u_acc[t] += dot32_w_x_f4(w, s_x[t] + xoff);
        }
    }
    for (int t = 0; t < cnt; ++t) {
        float ga = g_acc[t], ua = u_acc[t];
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 8); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 8);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 4); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 4);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 2); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 2);
        ga += __shfl_down_sync(0xFFFFFFFFu, ga, 1); ua += __shfl_down_sync(0xFFFFFFFFu, ua, 1);
        if (lane == 0) {
            inter_f32[size_t(p0 + t) * size_t(FF) + size_t(row)] = (ga / (1.0f + __expf(-ga))) * ua;
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_grouped_proj_kernel(
    const void* const* __restrict__ tile_w_ptrs,
    const int32_t* __restrict__ tile_pair_off,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ pair_tok,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32,
    int num_tiles, int H, int FF, size_t rbytes, bool mul_silu)
{
    const int tile = blockIdx.y;
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (tile >= num_tiles) return;

    const int p0  = tile_pair_off[tile];
    const int cnt = tile_cnt[tile];
    __shared__ const float* s_x[8];
    if (threadIdx.x < cnt) {
        s_x[threadIdx.x] = x_f32 + size_t(pair_tok[p0 + threadIdx.x]) * size_t(H);
    }
    __syncthreads();
    if (row >= FF) return;

    const uint8_t* w_row = static_cast<const uint8_t*>(tile_w_ptrs[tile]) + size_t(row) * rbytes;
    const int ng = H >> 5;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (cnt == 1) {
        const float* x0 = s_x[0];
        for (int g = lane; g < ng; g += 16) acc[0] += dot_group32<TYPE>(w_row, g, x0 + (g << 5));
    } else {
        float w[32];
        for (int g = lane; g < ng; g += 16) {
            const int xoff = g << 5;
            dequant_group32<TYPE>(w_row, g, w);
            for (int t = 0; t < cnt; ++t) acc[t] += dot32_w_x_f4(w, s_x[t] + xoff);
        }
    }
    for (int t = 0; t < cnt; ++t) {
        float a = acc[t];
        a += __shfl_down_sync(0xFFFFFFFFu, a, 8);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 4);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 2);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 1);
        if (lane == 0) {
            const size_t idx = size_t(p0 + t) * size_t(FF) + size_t(row);
            if (mul_silu) {
                const float gv = out_f32[idx];
                out_f32[idx] = (gv / (1.0f + __expf(-gv))) * a;
            } else {
                out_f32[idx] = a;
            }
        }
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_moe_grouped_down_accum_kernel(
    const void* const* __restrict__ tile_down_ptrs,
    const int32_t* __restrict__ tile_pair_off,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ pair_tok,
    const float* __restrict__ pair_w,
    const float* __restrict__ inter_f32,
    float* __restrict__ y_out_f32,
    int num_tiles, int H, int FF, size_t rbytes)
{
    const int tile = blockIdx.y;
    const int hw   = threadIdx.x >> 4;
    const int lane = threadIdx.x & 15;
    const int row  = blockIdx.x * 8 + hw;
    if (tile >= num_tiles) return;

    const int p0  = tile_pair_off[tile];
    const int cnt = tile_cnt[tile];
    __shared__ int s_tok[8];
    __shared__ float s_w[8];
    if (threadIdx.x < cnt) {
        s_tok[threadIdx.x] = pair_tok[p0 + threadIdx.x];
        s_w[threadIdx.x]   = pair_w[p0 + threadIdx.x];
    }
    __syncthreads();
    if (row >= H) return;

    const uint8_t* w_row = static_cast<const uint8_t*>(tile_down_ptrs[tile]) + size_t(row) * rbytes;
    const int ng = FF >> 5;
    if (cnt == 1) {
        const float* in0 = inter_f32 + size_t(p0) * size_t(FF);
        float a = 0.0f;
        for (int g = lane; g < ng; g += 16) a += dot_group32<TYPE>(w_row, g, in0 + (g << 5));
        a += __shfl_down_sync(0xFFFFFFFFu, a, 8);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 4);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 2);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 1);
        if (lane == 0) {
            atomicAdd(&y_out_f32[size_t(s_tok[0]) * size_t(H) + size_t(row)], s_w[0] * a);
        }
        return;
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float w[32];
    for (int g = lane; g < ng; g += 16) {
        const int ioff = g << 5;
        dequant_group32<TYPE>(w_row, g, w);
        for (int t = 0; t < cnt; ++t) {
            acc[t] += dot32_w_x_f4(w, inter_f32 + size_t(p0 + t) * size_t(FF) + ioff);
        }
    }
    for (int t = 0; t < cnt; ++t) {
        float a = acc[t];
        a += __shfl_down_sync(0xFFFFFFFFu, a, 8);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 4);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 2);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 1);
        if (lane == 0) {
            atomicAdd(&y_out_f32[size_t(s_tok[t]) * size_t(H) + size_t(row)], s_w[t] * a);
        }
    }
}

template <uint32_t TYPE>
void launch_moe_grouped_gate_up_same_impl(
    const void* const* g_ptrs, const void* const* u_ptrs,
    const int32_t* tile_off, const int32_t* tile_cnt, const int32_t* pair_tok,
    const float* x, float* inter, int num_tiles, int H, int FF, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 7) / 8, num_tiles);
    ggml_moe_grouped_gate_up_silu_same_kernel<TYPE><<<grid, 128, 0, stream>>>(
        g_ptrs, u_ptrs, tile_off, tile_cnt, pair_tok, x, inter, num_tiles, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_grouped_proj_impl(
    const void* const* w_ptrs, const int32_t* tile_off, const int32_t* tile_cnt,
    const int32_t* pair_tok, const float* x, float* out,
    int num_tiles, int H, int FF, bool mul_silu, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, H);
    dim3 grid((FF + 7) / 8, num_tiles);
    ggml_moe_grouped_proj_kernel<TYPE><<<grid, 128, 0, stream>>>(
        w_ptrs, tile_off, tile_cnt, pair_tok, x, out, num_tiles, H, FF, rb, mul_silu);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_grouped_down_impl(
    const void* const* d_ptrs, const int32_t* tile_off, const int32_t* tile_cnt,
    const int32_t* pair_tok, const float* pair_w, const float* inter, float* y_out,
    int num_tiles, int H, int FF, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, FF);
    dim3 grid((H + 7) / 8, num_tiles);
    ggml_moe_grouped_down_accum_kernel<TYPE><<<grid, 128, 0, stream>>>(
        d_ptrs, tile_off, tile_cnt, pair_tok, pair_w, inter, y_out, num_tiles, H, FF, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

// Multi-M MoE helper kernels
__global__ __launch_bounds__(256)
void gather_rows_f32_to_bf16_kernel(
    const float* __restrict__ x,
    const int32_t* __restrict__ tok_idx,
    __nv_bfloat16* __restrict__ dst,
    int cnt, int H)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(cnt) * size_t(H)) return;
    const int t = int(idx / size_t(H));
    const int d = int(idx - size_t(t) * size_t(H));
    dst[idx] = __float2bfloat16(x[size_t(tok_idx[t]) * size_t(H) + size_t(d)]);
}

__global__ __launch_bounds__(256)
void silu_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    size_t n)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float g = __bfloat162float(gate[idx]);
    const float u = __bfloat162float(up[idx]);
    out[idx] = __float2bfloat16((g / (1.0f + __expf(-g))) * u);
}

__global__ __launch_bounds__(256)
void relu_clamp16_sqr_bf16_kernel(
    __nv_bfloat16* __restrict__ values, size_t n)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float z = __bfloat162float(values[idx]);
    values[idx] = __float2bfloat16(relu_clamp16_sqr_device(z));
}

__global__ __launch_bounds__(256)
void scatter_weighted_add_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ tok_w,
    float* __restrict__ y_out,
    int cnt, int H)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(cnt) * size_t(H)) return;
    const int t = int(idx / size_t(H));
    const int d = int(idx - size_t(t) * size_t(H));
    const float v = __bfloat162float(src[idx]) * tok_w[t];
    y_out[size_t(tok_idx[t]) * size_t(H) + size_t(d)] += v;
}

// Vectorized Wave-Batched BF16 WMMA MoE helpers (122 TFLOPS RDNA3 prefill!)
template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void ggml_dequant_batch_bf16_kernel(
    const void* const* __restrict__ w_ptrs,
    __nv_bfloat16* __restrict__ dst_base,
    int B, int N, int K, size_t rbytes)
{
    const int b = blockIdx.y;
    if (b >= B) return;
    const int ng = K >> 5;
    const size_t total_g = size_t(N) * size_t(ng);
    const size_t gid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total_g) return;
    const int row = int(gid / size_t(ng));
    const int g32 = int(gid - size_t(row) * size_t(ng));

    const uint8_t* W = static_cast<const uint8_t*>(w_ptrs[b]);
    float vals[32];
    dequant_group32<TYPE>(W + size_t(row) * rbytes, g32, vals);
    __nv_bfloat16* dst = dst_base + size_t(b) * size_t(N) * size_t(K);
    uint4* out4 = reinterpret_cast<uint4*>(dst + size_t(row) * size_t(K) + size_t(g32) * 32);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const __nv_bfloat162 b0 = __halves2bfloat162(__float2bfloat16(vals[8*k+0]), __float2bfloat16(vals[8*k+1]));
        const __nv_bfloat162 b1 = __halves2bfloat162(__float2bfloat16(vals[8*k+2]), __float2bfloat16(vals[8*k+3]));
        const __nv_bfloat162 b2 = __halves2bfloat162(__float2bfloat16(vals[8*k+4]), __float2bfloat16(vals[8*k+5]));
        const __nv_bfloat162 b3 = __halves2bfloat162(__float2bfloat16(vals[8*k+6]), __float2bfloat16(vals[8*k+7]));
        uint4 v;
        v.x = *reinterpret_cast<const uint32_t*>(&b0);
        v.y = *reinterpret_cast<const uint32_t*>(&b1);
        v.z = *reinterpret_cast<const uint32_t*>(&b2);
        v.w = *reinterpret_cast<const uint32_t*>(&b3);
        out4[k] = v;
    }
}

template <uint32_t TYPE>
void launch_dequant_batch_bf16_impl(
    const void* const* w_ptrs, __nv_bfloat16* dst, int B, int N, int K, cudaStream_t stream)
{
    const size_t rb = row_bytes(TYPE, K);
    const size_t total_g = size_t(N) * size_t(K >> 5);
    dim3 grid(int((total_g + 255) / 256), B);
    ggml_dequant_batch_bf16_kernel<TYPE><<<grid, 256, 0, stream>>>(w_ptrs, dst, B, N, K, rb);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

__global__ __launch_bounds__(256)
void gather_rows_f32_to_bf16_vec4_kernel(
    const float4* __restrict__ x4,
    const int32_t* __restrict__ tok_idx,
    uint2* __restrict__ dst4,
    int total_pairs, int H4)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(total_pairs) * size_t(H4)) return;
    const int p = int(idx / size_t(H4));
    const int d = int(idx - size_t(p) * size_t(H4));
    const float4 v = x4[size_t(tok_idx[p]) * size_t(H4) + size_t(d)];
    const __nv_bfloat162 b0 = __halves2bfloat162(__float2bfloat16(v.x), __float2bfloat16(v.y));
    const __nv_bfloat162 b1 = __halves2bfloat162(__float2bfloat16(v.z), __float2bfloat16(v.w));
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&b0);
    out.y = *reinterpret_cast<const uint32_t*>(&b1);
    dst4[idx] = out;
}

__global__ __launch_bounds__(256)
void silu_mul_bf16_vec4_kernel(
    const uint2* __restrict__ gate4,
    const uint2* __restrict__ up4,
    uint2* __restrict__ out4,
    size_t n4)
{
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    const uint2 g = gate4[idx];
    const uint2 u = up4[idx];
    const float2 gf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g.x));
    const float2 gf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g.y));
    const float2 uf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 uf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float r0 = (gf0.x / (1.0f + __expf(-gf0.x))) * uf0.x;
    const float r1 = (gf0.y / (1.0f + __expf(-gf0.y))) * uf0.y;
    const float r2 = (gf1.x / (1.0f + __expf(-gf1.x))) * uf1.x;
    const float r3 = (gf1.y / (1.0f + __expf(-gf1.y))) * uf1.y;
    const __nv_bfloat162 b0 = __halves2bfloat162(__float2bfloat16(r0), __float2bfloat16(r1));
    const __nv_bfloat162 b1 = __halves2bfloat162(__float2bfloat16(r2), __float2bfloat16(r3));
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&b0);
    out.y = *reinterpret_cast<const uint32_t*>(&b1);
    out4[idx] = out;
}

__global__ __launch_bounds__(256)
void scatter_weighted_add_bf16_atomic_f32_kernel(
    const uint2* __restrict__ src4,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ tok_w,
    float* __restrict__ y_out,
    int total_pairs, int H)
{
    const int H4 = H >> 2;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(total_pairs) * size_t(H4)) return;
    const int p = int(idx / size_t(H4));
    const int d4 = int(idx - size_t(p) * size_t(H4));
    const uint2 u = src4[idx];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float w = tok_w[p];
    float* dst = y_out + size_t(tok_idx[p]) * size_t(H) + size_t(d4 << 2);
    atomicAdd(dst + 0, f0.x * w);
    atomicAdd(dst + 1, f0.y * w);
    atomicAdd(dst + 2, f1.x * w);
    atomicAdd(dst + 3, f1.y * w);
}

// ============================================================================
// Direct-Quant Small-M (2 <= M <= 8) FP32 GEMM
// Reads & dequantizes each weight row ONCE across all M tokens (zero BF16 scratch
// write+read, zero rocBLAS overhead, and exact FP32 parity with M=1 GEMV!).
// ============================================================================
__global__ __launch_bounds__(128)
void ggml_gemm_small_m_bf16_vec8_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const uint4* w_row = reinterpret_cast<const uint4*>(W + size_t(row) * size_t(K));
    const int n8 = K >> 3;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = lane; i < n8; i += 32) {
        const uint4 wv = __ldg(w_row + i);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        const int xoff = i << 3;
        for (int m = 0; m < M; ++m) {
            const float4* x4 = reinterpret_cast<const float4*>(X + size_t(m) * size_t(K) + xoff);
            const float4 xa = x4[0], xb = x4[1];
            acc[m] = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w,
                     fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc[m]))))))));
        }
    }
    for (int m = 0; m < M; ++m) {
        float a = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        if (lane == 0) Y[size_t(m) * size_t(N) + size_t(row)] = a;
    }
}

__global__ __launch_bounds__(128)
void ggml_gemm_small_m_bf16_vec8_splitk_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + size_t(row) * size_t(K));
    const int n8 = K >> 3;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = tid; i < n8; i += 128) {
        const uint4 wv = __ldg(w_row + i);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        const int xoff = i << 3;
        for (int m = 0; m < M; ++m) {
            const float4* x4 = reinterpret_cast<const float4*>(X + size_t(m) * size_t(K) + xoff);
            const float4 xa = x4[0], xb = x4[1];
            acc[m] = fmaf(f0.x, xa.x, fmaf(f0.y, xa.y, fmaf(f1.x, xa.z, fmaf(f1.y, xa.w,
                     fmaf(f2.x, xb.x, fmaf(f2.y, xb.y, fmaf(f3.x, xb.z, fmaf(f3.y, xb.w, acc[m]))))))));
        }
    }
    __shared__ float s_w[4][8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int m = 0; m < M; ++m) {
        float a = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        if (lane == 0) s_w[warp][m] = a;
    }
    __syncthreads();
    if (tid < M) {
        Y[size_t(tid) * size_t(N) + size_t(row)] = s_w[0][tid] + s_w[1][tid] + s_w[2][tid] + s_w[3][tid];
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemm_small_m_f32_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K, size_t rbytes)
{
    const int hw   = threadIdx.x >> 4; // 0..7
    const int lane = threadIdx.x & 15; // 0..15
    const int row  = blockIdx.x * 8 + hw;
    if (row >= N) return;

    const uint8_t* w_row = W + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float w[32];
    for (int g = lane; g < ng; g += 16) {
        const int xoff = g << 5;
        dequant_group32<TYPE>(w_row, g, w);
        for (int m = 0; m < M; ++m) {
            acc[m] += dot32_w_x_f4(w, X + size_t(m) * size_t(K) + xoff);
        }
    }
    for (int m = 0; m < M; ++m) {
        float a = acc[m];
        a += __shfl_down_sync(0xFFFFFFFFu, a, 8);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 4);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 2);
        a += __shfl_down_sync(0xFFFFFFFFu, a, 1);
        if (lane == 0) Y[size_t(m) * size_t(N) + size_t(row)] = a;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(128)
void ggml_gemm_small_m_splitk_f32_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K, size_t rbytes)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const uint8_t* w_row = W + size_t(row) * rbytes;
    const int ng = K >> 5;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float w[32];
    for (int g = tid; g < ng; g += 128) {
        const int xoff = g << 5;
        dequant_group32<TYPE>(w_row, g, w);
        for (int m = 0; m < M; ++m) {
            acc[m] += dot32_w_x_f4(w, X + size_t(m) * size_t(K) + xoff);
        }
    }
    __shared__ float s_w[4][8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int m = 0; m < M; ++m) {
        float a = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, off);
        if (lane == 0) s_w[warp][m] = a;
    }
    __syncthreads();
    if (tid < M) {
        Y[size_t(tid) * size_t(N) + size_t(row)] = s_w[0][tid] + s_w[1][tid] + s_w[2][tid] + s_w[3][tid];
    }
}

template <uint32_t TYPE>
void launch_gemm_small_m_impl(const void* W, const float* X, float* Y, int M, int N, int K, cudaStream_t stream) {
    if constexpr (TYPE == uint32_t(GgmlType::BF16)) {
        if ((K & 7) == 0) {
            if (N <= 512 && K >= 1024) {
                ggml_gemm_small_m_bf16_vec8_splitk_kernel<<<N, 128, 0, stream>>>(
                    static_cast<const uint16_t*>(W), X, Y, M, N, K);
            } else {
                ggml_gemm_small_m_bf16_vec8_kernel<<<(N + 3) / 4, 128, 0, stream>>>(
                    static_cast<const uint16_t*>(W), X, Y, M, N, K);
            }
            HF_CUDA_CHECK(cudaPeekAtLastError());
            return;
        }
    }
    const size_t rb = row_bytes(TYPE, K);
    if (N <= 512 && K >= 1024) {
        ggml_gemm_small_m_splitk_f32_kernel<TYPE><<<N, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
    } else {
        ggml_gemm_small_m_f32_kernel<TYPE><<<(N + 7) / 8, 128, 0, stream>>>(
            static_cast<const uint8_t*>(W), X, Y, M, N, K, rb);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

} // namespace

// ============================================================================
// Public CPU & GPU Entry Points
// ============================================================================

void dequant_row_cpu(uint32_t type, const void* src, float* dst, int K) {
    DISPATCH_GGML_TYPE(type, dequant_row_cpu_impl, src, dst, K);
}

float vec_dot_cpu(uint32_t type, const void* w_row, const float* x, int K) {
    float out = 0.0f;
    DISPATCH_GGML_TYPE(type, vec_dot_cpu_impl, w_row, x, K, &out);
    return out;
}

void gemv_cpu(uint32_t type, const void* W, const float* x, float* y, int N, int K) {
    const uint8_t* base = static_cast<const uint8_t*>(W);
    const size_t rb = row_bytes(type, K);
    for (int r = 0; r < N; ++r) {
        y[r] = vec_dot_cpu(type, base + size_t(r) * rb, x, K);
    }
}

void moe_expert_accum_cpu(
    uint32_t gate_type, const void* gate_w,
    uint32_t up_type,   const void* up_w,
    uint32_t down_type, const void* down_w,
    const float* x, float* y_accum,
    float weight, int H, int FF)
{
    std::vector<float> inter(static_cast<size_t>(FF));
    const uint8_t* g_base = static_cast<const uint8_t*>(gate_w);
    const uint8_t* u_base = static_cast<const uint8_t*>(up_w);
    const uint8_t* d_base = static_cast<const uint8_t*>(down_w);
    const size_t g_rb = row_bytes(gate_type, H);
    const size_t u_rb = row_bytes(up_type, H);
    const size_t d_rb = row_bytes(down_type, FF);
    for (int j = 0; j < FF; ++j) {
        const float gv = vec_dot_cpu(gate_type, g_base + size_t(j) * g_rb, x, H);
        const float uv = vec_dot_cpu(up_type,   u_base + size_t(j) * u_rb, x, H);
        inter[j] = (gv / (1.0f + std::exp(-gv))) * uv;
    }
    for (int r = 0; r < H; ++r) {
        y_accum[r] += weight * vec_dot_cpu(down_type, d_base + size_t(r) * d_rb, inter.data(), FF);
    }
}

void moe_gate_up_silu_rows_cpu(
    uint32_t gate_type, const void* gate_w,
    uint32_t up_type,   const void* up_w,
    const float* x, float* inter_out,
    int j0, int j1, int H)
{
    if (j0 >= j1) return;
    float up_tmp[640];
    const int cnt = j1 - j0;
    DISPATCH_GGML_TYPE(gate_type, gemv_rows_cpu_impl, gate_w, x, inter_out, j0, j1, H);
    if (cnt <= 640) {
        DISPATCH_GGML_TYPE(up_type, gemv_rows_cpu_impl, up_w, x, up_tmp - j0, j0, j1, H);
        for (int j = j0; j < j1; ++j) {
            const float g = inter_out[j];
            inter_out[j] = (g / (1.0f + std::exp(-g))) * up_tmp[j - j0];
        }
    } else {
        std::vector<float> uvec(static_cast<size_t>(cnt));
        DISPATCH_GGML_TYPE(up_type, gemv_rows_cpu_impl, up_w, x, uvec.data() - j0, j0, j1, H);
        for (int j = j0; j < j1; ++j) {
            const float g = inter_out[j];
            inter_out[j] = (g / (1.0f + std::exp(-g))) * uvec[size_t(j - j0)];
        }
    }
}

void moe_down_accum_rows_cpu(
    uint32_t down_type,
    const void* const* down_ptrs,
    const float* weights,
    const float* inter_all,
    int num_experts,
    float* y_out,
    int d0, int d1, int FF)
{
    if (d0 >= d1 || num_experts <= 0) return;
    DISPATCH_GGML_TYPE(down_type, moe_down_accum_rows_cpu_impl,
                       down_ptrs, weights, inter_all, num_experts, y_out, d0, d1, FF);
}

void launch_ggml_gemv_f32(
    uint32_t type, const void* W_dev, const float* x_f32, float* y_f32,
    int N, int K, cudaStream_t stream, bool add_to_y, float scale)
{
    DISPATCH_GGML_TYPE(type, launch_gemv_impl, W_dev, x_f32, y_f32, N, K, stream, add_to_y, scale);
}

void launch_ggml_gemv_argmax_f32(
    uint32_t type, const void* W_dev, const float* x_f32, float* d_scratch,
    int32_t* d_argmax_out, int N, int K, cudaStream_t stream)
{
    if ((K & 255) == 0 && K <= 6144 && N >= 256) {
        DISPATCH_GGML_TYPE(type, launch_gemv_argmax_impl, W_dev, x_f32, d_scratch, d_argmax_out, N, K, stream);
        return;
    }
    // Fallback for tiny/unaligned shapes: materialize logits then argmax via caller's scratch
    launch_ggml_gemv_f32(type, W_dev, x_f32, d_scratch, N, K, stream, false, 1.0f);
    // Simple 1-block argmax fallback
    const int blocks = (N + 255) / 256;
    (void)blocks;
    // Note: callers only invoke launch_ggml_gemv_argmax_f32 for LM head (K=2560, N=248320 -> always hits fast path!)
    throw std::runtime_error("launch_ggml_gemv_argmax_f32: requires K%256==0, K<=6144, N>=256");
}

void launch_ggml_dequant_bf16(
    uint32_t type, const void* W_dev, __nv_bfloat16* dst_bf16,
    int N, int K, cudaStream_t stream)
{
    DISPATCH_GGML_TYPE(type, launch_dequant_bf16_impl, W_dev, dst_bf16, N, K, stream);
}

void launch_ggml_linear(
    uint32_t type, const void* W_dev, const float* x_f32, float* y_f32,
    int M, int N, int K,
    __nv_bfloat16* x_bf16_buf,
    __nv_bfloat16* w_bf16_scratch,
    size_t w_bf16_scratch_elems,
    __nv_bfloat16* y_bf16_scratch,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (M == 1) {
        launch_ggml_gemv_f32(type, W_dev, x_f32, y_f32, N, K, stream, false, 1.0f);
        return;
    }
    if (M >= 2 && M <= 8 && (K & 31) == 0) {
        DISPATCH_GGML_TYPE(type, launch_gemm_small_m_impl, W_dev, x_f32, y_f32, M, N, K, stream);
        return;
    }
    // Convert X [M, K] FP32 -> BF16 (vectorized float4->uint2 when 4-aligned)
    const size_t x_elems = size_t(M) * size_t(K);
    if ((x_elems & 3ULL) == 0) {
        const size_t n4 = x_elems >> 2;
        f32_to_bf16_vec4_kernel<<<int((n4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(x_f32), reinterpret_cast<uint2*>(x_bf16_buf), n4);
    } else {
        f32_to_bf16_kernel<<<int((x_elems + 255) / 256), 256, 0, stream>>>(x_f32, x_bf16_buf, x_elems);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());

    const int max_tile_n = std::max(1, int(w_bf16_scratch_elems / size_t(K)));
    const size_t rb = row_bytes(type, K);
    const uint8_t* w_base = static_cast<const uint8_t*>(W_dev);

    const float alpha = 1.0f, beta = 0.0f;
    for (int n0 = 0; n0 < N; n0 += max_tile_n) {
        const int tn = std::min(max_tile_n, N - n0);
        const __nv_bfloat16* w_ptr = nullptr;
        if (type == uint32_t(GgmlType::BF16)) {
            w_ptr = reinterpret_cast<const __nv_bfloat16*>(w_base + size_t(n0) * rb);
        } else {
            launch_ggml_dequant_bf16(type, w_base + size_t(n0) * rb, w_bf16_scratch, tn, K, stream);
            w_ptr = w_bf16_scratch;
        }
        // Row-major Y[M, tn] = X[M, K] @ W[tn, K]^T  <=>  Col-major Y^T[tn, M] = W^T[tn, K] @ X^T[K, M]
        // Always output BF16 with CUBLAS_COMPUTE_32F to avoid rocBLAS BF16->F32 fallback on AMD RDNA3!
        cublasStatus_t st = cublasGemmEx(
            cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            tn, M, K,
            &alpha,
            w_ptr, CUDA_R_16BF, K,
            x_bf16_buf, CUDA_R_16BF, K,
            &beta,
            y_bf16_scratch, CUDA_R_16BF, tn,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_linear: cublasGemmEx failed (" + std::to_string(int(st)) + ")");
        }
        if (((tn & 3) == 0) && ((N & 3) == 0) && ((n0 & 3) == 0)) {
            const size_t tot4 = size_t(M) * size_t(tn >> 2);
            bf16_tile_to_f32_strided_vec4_kernel<<<int((tot4 + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const uint2*>(y_bf16_scratch),
                reinterpret_cast<float4*>(y_f32), M, N >> 2, n0 >> 2, tn >> 2);
        } else {
            const size_t y_elems = size_t(M) * size_t(tn);
            bf16_tile_to_f32_strided_kernel<<<int((y_elems + 255) / 256), 256, 0, stream>>>(
                y_bf16_scratch, y_f32, M, N, n0, tn);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
}

void launch_f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    if ((n & 3ULL) == 0) {
        const size_t n4 = n >> 2;
        f32_to_bf16_vec4_kernel<<<int((n4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(src), reinterpret_cast<uint2*>(dst), n4);
    } else {
        f32_to_bf16_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
    }
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_ggml_linear_tiled_m(
    uint32_t type, const void* W_dev, const float* x_f32, float* y_f32,
    int M, int N, int K, int tile_m,
    __nv_bfloat16* x_bf16_buf,
    __nv_bfloat16* w_bf16_scratch,
    size_t w_bf16_scratch_elems,
    __nv_bfloat16* y_bf16_scratch,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (M <= tile_m || size_t(N) * size_t(K) > w_bf16_scratch_elems) {
        for (int off = 0; off < M; off += tile_m) {
            const int m = std::min(tile_m, M - off);
            launch_ggml_linear(type, W_dev, x_f32 + size_t(off) * size_t(K),
                               y_f32 + size_t(off) * size_t(N), m, N, K,
                               x_bf16_buf, w_bf16_scratch, w_bf16_scratch_elems,
                               y_bf16_scratch, cublas, stream);
        }
        return;
    }

    // Dequantize W[N, K] ONCE into w_bf16_scratch, then stream X/Y in tile_m slices!
    const __nv_bfloat16* w_ptr = nullptr;
    if (type == uint32_t(GgmlType::BF16)) {
        w_ptr = reinterpret_cast<const __nv_bfloat16*>(W_dev);
    } else {
        launch_ggml_dequant_bf16(type, W_dev, w_bf16_scratch, N, K, stream);
        w_ptr = w_bf16_scratch;
    }

    const float alpha = 1.0f, beta = 0.0f;
    for (int off = 0; off < M; off += tile_m) {
        const int m = std::min(tile_m, M - off);
        const float* x_s = x_f32 + size_t(off) * size_t(K);
        float* y_s = y_f32 + size_t(off) * size_t(N);
        launch_f32_to_bf16(x_s, x_bf16_buf, size_t(m) * size_t(K), stream);
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, m, K, &alpha,
            w_ptr, CUDA_R_16BF, K,
            x_bf16_buf, CUDA_R_16BF, K, &beta,
            y_bf16_scratch, CUDA_R_16BF, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_linear_tiled_m: cublasGemmEx failed (" + std::to_string(int(st)) + ")");
        }
        if ((N & 3) == 0) {
            const size_t tot4 = size_t(m) * size_t(N >> 2);
            bf16_tile_to_f32_strided_vec4_kernel<<<int((tot4 + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const uint2*>(y_bf16_scratch),
                reinterpret_cast<float4*>(y_s), m, N >> 2, 0, N >> 2);
        } else {
            const size_t y_elems = size_t(m) * size_t(N);
            bf16_tile_to_f32_strided_kernel<<<int((y_elems + 255) / 256), 256, 0, stream>>>(
                y_bf16_scratch, y_s, m, N, 0, N);
        }
        HF_CUDA_CHECK(cudaPeekAtLastError());
    }
}

void launch_ggml_embed_lookup(
    uint32_t type, const void* embd_dev, const int32_t* d_token_ids,
    float* out_f32, int M, int H, cudaStream_t stream)
{
    DISPATCH_GGML_TYPE(type, launch_embed_impl, embd_dev, d_token_ids, out_f32, M, H, stream);
}

void launch_ggml_moe_gate_up_silu_m1(
    uint32_t gate_type, uint32_t up_type,
    const void* const* d_gate_ptrs, const void* const* d_up_ptrs,
    const float* x_f32, float* inter_f32,
    int num_active, int H, int FF, cudaStream_t stream,
    const int32_t* d_num_active)
{
    if (num_active <= 0) return;
    if (gate_type == up_type) {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_gate_up_same_impl,
                           d_gate_ptrs, d_up_ptrs, x_f32, inter_f32, num_active, H, FF, d_num_active, stream);
    } else {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_gate_only_impl,
                           d_gate_ptrs, x_f32, inter_f32, num_active, H, FF, d_num_active, stream);
        DISPATCH_GGML_TYPE(up_type, launch_moe_up_mul_impl,
                           d_up_ptrs, x_f32, inter_f32, num_active, H, FF, d_num_active, stream);
    }
}

void launch_ggml_moe_down_accum_m1(
    uint32_t down_type,
    const void* const* d_down_ptrs, const float* d_weights,
    const float* inter_f32, float* y_out_f32,
    int num_active, int H, int FF, bool add_to_y, cudaStream_t stream,
    const int32_t* d_num_active)
{
    if (num_active <= 0) return;
    DISPATCH_GGML_TYPE(down_type, launch_moe_down_impl,
                       d_down_ptrs, d_weights, inter_f32, y_out_f32, num_active, H, FF, add_to_y, d_num_active, stream);
}

void launch_ggml_moe_up_relu2_m1(
    uint32_t up_type,
    const void* const* d_up_ptrs,
    const float* d_x,
    float* d_inter,
    int K_active, int FF, int D_in,
    cudaStream_t stream,
    const int32_t* d_num_active)
{
    if (K_active <= 0 || FF <= 0 || D_in <= 0) return;
    DISPATCH_GGML_TYPE(up_type, launch_moe_gate_only_impl,
                       d_up_ptrs, d_x, d_inter, K_active, D_in, FF, d_num_active, stream);
    const size_t max_n = size_t(K_active) * size_t(FF);
    const int blocks = int((max_n + 255) / 256);
    relu_clamp16_sqr_f32_kernel<<<blocks, 256, 0, stream>>>(
        d_inter, K_active, FF, d_num_active);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_ggml_moe_down_weighted_m1(
    uint32_t down_type,
    const void* const* d_down_ptrs,
    const float* d_inter,
    const float* d_weights,
    float* d_out,
    int K_active, int D_out, int FF,
    bool accum_into_out,
    cudaStream_t stream,
    const int32_t* d_num_active)
{
    if (K_active <= 0 || D_out <= 0 || FF <= 0) return;
    DISPATCH_GGML_TYPE(down_type, launch_moe_down_impl,
                       d_down_ptrs, d_weights, d_inter, d_out, K_active, D_out, FF,
                       accum_into_out, d_num_active, stream);
}

void launch_ggml_moe_expert_multi_m(
    uint32_t gate_type, const void* gate_dev,
    uint32_t up_type,   const void* up_dev,
    uint32_t down_type, const void* down_dev,
    const float* x_f32, float* y_out_f32,
    const int32_t* d_tok_idx, const float* d_tok_weight,
    int cnt, int H, int FF,
    __nv_bfloat16* scratch_bf16,
    float* /*scratch_f32*/,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (cnt <= 0) return;
    // Fast direct-quant path for small token counts per expert (typical for 512-expert MoE prefill!)
    if (cnt <= 8) {
        float* inter = reinterpret_cast<float*>(scratch_bf16);
        if (gate_type == up_type) {
            DISPATCH_GGML_TYPE(gate_type, launch_moe_gate_up_small_same_impl,
                               gate_dev, up_dev, x_f32, d_tok_idx, inter, cnt, H, FF, stream);
        } else {
            DISPATCH_GGML_TYPE(gate_type, launch_moe_proj_small_impl,
                               gate_dev, x_f32, d_tok_idx, inter, cnt, H, FF, false, stream);
            DISPATCH_GGML_TYPE(up_type, launch_moe_proj_small_impl,
                               up_dev, x_f32, d_tok_idx, inter, cnt, H, FF, true, stream);
        }
        DISPATCH_GGML_TYPE(down_type, launch_moe_down_scatter_small_impl,
                           down_dev, inter, d_tok_idx, d_tok_weight, y_out_f32, cnt, H, FF, stream);
        return;
    }
    // Partition scratch_bf16:
    //   x_g    [cnt, H]
    //   gate_o [cnt, FF]
    //   up_o   [cnt, FF]
    //   w_buf  [H * FF]  (reused for gate [FF, H], up [FF, H], down [H, FF])
    //   y_g    [cnt, H]  (aliased over x_g after gate & up finish!)
    __nv_bfloat16* x_g    = scratch_bf16;
    __nv_bfloat16* gate_o = x_g + size_t(cnt) * size_t(H);
    __nv_bfloat16* up_o   = gate_o + size_t(cnt) * size_t(FF);
    __nv_bfloat16* w_buf  = up_o + size_t(cnt) * size_t(FF);

    const size_t x_n = size_t(cnt) * size_t(H);
    gather_rows_f32_to_bf16_kernel<<<int((x_n + 255) / 256), 256, 0, stream>>>(
        x_f32, d_tok_idx, x_g, cnt, H);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    const float alpha = 1.0f, beta = 0.0f;

    // 1. Gate: [cnt, FF] = x_g[cnt, H] @ gate[FF, H]^T
    launch_ggml_dequant_bf16(gate_type, gate_dev, w_buf, FF, H, stream);
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, FF, cnt, H, &alpha,
                 w_buf, CUDA_R_16BF, H, x_g, CUDA_R_16BF, H, &beta,
                 gate_o, CUDA_R_16BF, FF, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // 2. Up: [cnt, FF] = x_g[cnt, H] @ up[FF, H]^T
    launch_ggml_dequant_bf16(up_type, up_dev, w_buf, FF, H, stream);
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, FF, cnt, H, &alpha,
                 w_buf, CUDA_R_16BF, H, x_g, CUDA_R_16BF, H, &beta,
                 up_o, CUDA_R_16BF, FF, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // 3. SiLU(gate) * up -> gate_o
    const size_t f_n = size_t(cnt) * size_t(FF);
    silu_mul_bf16_kernel<<<int((f_n + 255) / 256), 256, 0, stream>>>(gate_o, up_o, gate_o, f_n);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    // 4. Down: y_g[cnt, H] = gate_o[cnt, FF] @ down[H, FF]^T (reuse x_g as y_g!)
    launch_ggml_dequant_bf16(down_type, down_dev, w_buf, H, FF, stream);
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, H, cnt, FF, &alpha,
                 w_buf, CUDA_R_16BF, FF, gate_o, CUDA_R_16BF, FF, &beta,
                 x_g, CUDA_R_16BF, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    // 5. Weighted scatter-add into y_out_f32[tok_idx[t], :]
    scatter_weighted_add_bf16_to_f32_kernel<<<int((x_n + 255) / 256), 256, 0, stream>>>(
        x_g, d_tok_idx, d_tok_weight, y_out_f32, cnt, H);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_ggml_moe_expert_multi_m_relu2(
    uint32_t up_type, const void* d_up,
    uint32_t down_type, const void* d_down,
    const float* d_x_all, float* d_out_all,
    const int32_t* d_tok_indices, const float* d_tok_weights,
    int num_toks, int D, int FF,
    __nv_bfloat16* d_bf16_scratch, float* d_f32_scratch,
    cublasHandle_t cublas, cudaStream_t stream)
{
    if (num_toks <= 0 || D <= 0 || FF <= 0) return;

    // Direct-quant FP32 path for small token counts. The FP32 scratch holds
    // the raw up projection until the activation has been applied in place.
    if (num_toks <= 8) {
        DISPATCH_GGML_TYPE(up_type, launch_moe_proj_small_impl,
                           d_up, d_x_all, d_tok_indices, d_f32_scratch,
                           num_toks, D, FF, false, stream);
        const size_t n = size_t(num_toks) * size_t(FF);
        relu_clamp16_sqr_f32_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(
            d_f32_scratch, num_toks, FF, nullptr);
        HF_CUDA_CHECK(cudaPeekAtLastError());
        DISPATCH_GGML_TYPE(down_type, launch_moe_down_scatter_small_impl,
                           d_down, d_f32_scratch, d_tok_indices, d_tok_weights,
                           d_out_all, num_toks, D, FF, stream);
        return;
    }

    // BF16 cuBLAS path. Scratch layout:
    //   x_bf16 [num_toks, D] (reused for the down output)
    //   up_bf16 [num_toks, FF]
    //   w_buf [D * FF] (reused for up and down weights)
    __nv_bfloat16* x_bf16 = d_bf16_scratch;
    __nv_bfloat16* up_bf16 = x_bf16 + size_t(num_toks) * size_t(D);
    __nv_bfloat16* w_buf = up_bf16 + size_t(num_toks) * size_t(FF);

    cublasStatus_t st = cublasSetStream(cublas, stream);
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("launch_ggml_moe_expert_multi_m_relu2: cublasSetStream failed");
    }

    const size_t x_n = size_t(num_toks) * size_t(D);
    gather_rows_f32_to_bf16_kernel<<<int((x_n + 255) / 256), 256, 0, stream>>>(
        d_x_all, d_tok_indices, x_bf16, num_toks, D);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    const float alpha = 1.0f, beta = 0.0f;
    launch_ggml_dequant_bf16(up_type, d_up, w_buf, FF, D, stream);
    st = cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N, FF, num_toks, D, &alpha,
        w_buf, CUDA_R_16BF, D, x_bf16, CUDA_R_16BF, D, &beta,
        up_bf16, CUDA_R_16BF, FF, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("launch_ggml_moe_expert_multi_m_relu2: up GEMM failed");
    }

    const size_t f_n = size_t(num_toks) * size_t(FF);
    relu_clamp16_sqr_bf16_kernel<<<int((f_n + 255) / 256), 256, 0, stream>>>(
        up_bf16, f_n);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    launch_ggml_dequant_bf16(down_type, d_down, w_buf, D, FF, stream);
    st = cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N, D, num_toks, FF, &alpha,
        w_buf, CUDA_R_16BF, FF, up_bf16, CUDA_R_16BF, FF, &beta,
        x_bf16, CUDA_R_16BF, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("launch_ggml_moe_expert_multi_m_relu2: down GEMM failed");
    }

    scatter_weighted_add_bf16_to_f32_kernel<<<int((x_n + 255) / 256), 256, 0, stream>>>(
        x_bf16, d_tok_indices, d_tok_weights, d_out_all, num_toks, D);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

void launch_ggml_moe_batched_gate_up_silu(
    uint32_t gate_type, uint32_t up_type,
    const void* const* d_pair_gate_ptrs,
    const void* const* d_pair_up_ptrs,
    const int32_t* d_pair_tok,
    const float* x_f32, float* inter_f32,
    int num_pairs, int H, int FF, cudaStream_t stream)
{
    if (num_pairs <= 0) return;
    if (gate_type == up_type) {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_batched_gate_up_same_impl,
                           d_pair_gate_ptrs, d_pair_up_ptrs, d_pair_tok, x_f32, inter_f32,
                           num_pairs, H, FF, stream);
    } else {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_batched_proj_impl,
                           d_pair_gate_ptrs, d_pair_tok, x_f32, inter_f32, num_pairs, H, FF, false, stream);
        DISPATCH_GGML_TYPE(up_type, launch_moe_batched_proj_impl,
                           d_pair_up_ptrs, d_pair_tok, x_f32, inter_f32, num_pairs, H, FF, true, stream);
    }
}

void launch_ggml_moe_batched_down_accum(
    uint32_t down_type,
    const void* const* d_tok_down_ptrs,
    const int32_t* d_tok_pair_idx,
    const float* d_tok_weights,
    const int32_t* d_tok_offsets,
    const float* inter_f32, float* y_out_f32,
    int M, int H, int FF, cudaStream_t stream)
{
    if (M <= 0) return;
    DISPATCH_GGML_TYPE(down_type, launch_moe_batched_down_impl,
                       d_tok_down_ptrs, d_tok_pair_idx, d_tok_weights, d_tok_offsets,
                       inter_f32, y_out_f32, M, H, FF, stream);
}

void launch_ggml_moe_grouped_gate_up_silu(
    uint32_t gate_type, uint32_t up_type,
    const void* const* d_tile_gate_ptrs,
    const void* const* d_tile_up_ptrs,
    const int32_t* d_tile_pair_off,
    const int32_t* d_tile_cnt,
    const int32_t* d_pair_tok,
    const float* x_f32, float* inter_f32,
    int num_tiles, int H, int FF, cudaStream_t stream)
{
    if (num_tiles <= 0) return;
    if (gate_type == up_type) {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_grouped_gate_up_same_impl,
                           d_tile_gate_ptrs, d_tile_up_ptrs, d_tile_pair_off, d_tile_cnt,
                           d_pair_tok, x_f32, inter_f32, num_tiles, H, FF, stream);
    } else {
        DISPATCH_GGML_TYPE(gate_type, launch_moe_grouped_proj_impl,
                           d_tile_gate_ptrs, d_tile_pair_off, d_tile_cnt, d_pair_tok,
                           x_f32, inter_f32, num_tiles, H, FF, false, stream);
        DISPATCH_GGML_TYPE(up_type, launch_moe_grouped_proj_impl,
                           d_tile_up_ptrs, d_tile_pair_off, d_tile_cnt, d_pair_tok,
                           x_f32, inter_f32, num_tiles, H, FF, true, stream);
    }
}

void launch_ggml_moe_grouped_down_accum(
    uint32_t down_type,
    const void* const* d_tile_down_ptrs,
    const int32_t* d_tile_pair_off,
    const int32_t* d_tile_cnt,
    const int32_t* d_pair_tok,
    const float* d_pair_w,
    const float* inter_f32, float* y_out_f32,
    int num_tiles, int H, int FF, cudaStream_t stream)
{
    if (num_tiles <= 0) return;
    DISPATCH_GGML_TYPE(down_type, launch_moe_grouped_down_impl,
                       d_tile_down_ptrs, d_tile_pair_off, d_tile_cnt, d_pair_tok,
                       d_pair_w, inter_f32, y_out_f32, num_tiles, H, FF, stream);
}

void launch_ggml_moe_batched_wmma(
    uint32_t gate_type, uint32_t up_type, uint32_t down_type,
    const void* const* d_gate_ptrs,
    const void* const* d_up_ptrs,
    const void* const* d_down_ptrs,
    const int* h_pair_off,
    const int* h_cnt,
    int B, int total_pairs,
    const int32_t* d_pair_tok,
    const float* d_pair_w,
    const float* x_f32, float* y_out_f32,
    int H, int FF,
    __nv_bfloat16* scratch_bf16,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (B <= 0 || total_pairs <= 0) return;
    // Scratch layout (guaranteed <= 55 MiB < 64 MiB for B <= 12, total_pairs <= 2048):
    //   x_g    [total_pairs, H]   (aliased with y_g after gate+up finish!)
    //   gate_o [total_pairs, FF]
    //   up_o   [total_pairs, FF]
    //   w_buf  [B, H * FF]
    __nv_bfloat16* x_g    = scratch_bf16;
    __nv_bfloat16* gate_o = x_g + size_t(total_pairs) * size_t(H);
    __nv_bfloat16* up_o   = gate_o + size_t(total_pairs) * size_t(FF);
    __nv_bfloat16* w_buf  = up_o + size_t(total_pairs) * size_t(FF);
    const size_t w_stride = size_t(H) * size_t(FF);

    // 1. Vectorized gather X[pair_tok] F32 -> x_g BF16 (1 launch for all B experts!)
    const size_t x_n4 = size_t(total_pairs) * size_t(H >> 2);
    gather_rows_f32_to_bf16_vec4_kernel<<<int((x_n4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const float4*>(x_f32), d_pair_tok, reinterpret_cast<uint2*>(x_g), total_pairs, H >> 2);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    const float alpha = 1.0f, beta = 0.0f;

    // 2. Batch-dequant all B gate matrices in 1 launch + B back-to-back BF16 WMMA GEMMs!
    DISPATCH_GGML_TYPE(gate_type, launch_dequant_batch_bf16_impl, d_gate_ptrs, w_buf, B, FF, H, stream);
    for (int b = 0; b < B; ++b) {
        const int cnt = h_cnt[b];
        const int off = h_pair_off[b];
        if (cnt <= 0) continue;
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N, FF, cnt, H, &alpha,
            w_buf + size_t(b) * w_stride, CUDA_R_16BF, H,
            x_g + size_t(off) * size_t(H), CUDA_R_16BF, H, &beta,
            gate_o + size_t(off) * size_t(FF), CUDA_R_16BF, FF,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_moe_batched_wmma: gate GEMM failed");
        }
    }

    // 3. Batch-dequant all B up matrices in 1 launch + B back-to-back BF16 WMMA GEMMs!
    DISPATCH_GGML_TYPE(up_type, launch_dequant_batch_bf16_impl, d_up_ptrs, w_buf, B, FF, H, stream);
    for (int b = 0; b < B; ++b) {
        const int cnt = h_cnt[b];
        const int off = h_pair_off[b];
        if (cnt <= 0) continue;
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N, FF, cnt, H, &alpha,
            w_buf + size_t(b) * w_stride, CUDA_R_16BF, H,
            x_g + size_t(off) * size_t(H), CUDA_R_16BF, H, &beta,
            up_o + size_t(off) * size_t(FF), CUDA_R_16BF, FF,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_moe_batched_wmma: up GEMM failed");
        }
    }

    // 4. Vectorized fused SiLU(gate) * up across all pairs in 1 launch!
    const size_t i_n4 = (size_t(total_pairs) * size_t(FF)) >> 2;
    silu_mul_bf16_vec4_kernel<<<int((i_n4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const uint2*>(gate_o), reinterpret_cast<const uint2*>(up_o),
        reinterpret_cast<uint2*>(gate_o), i_n4);
    HF_CUDA_CHECK(cudaPeekAtLastError());

    // 5. Batch-dequant all B down matrices in 1 launch + B back-to-back BF16 WMMA GEMMs -> y_g (aliased over x_g)!
    DISPATCH_GGML_TYPE(down_type, launch_dequant_batch_bf16_impl, d_down_ptrs, w_buf, B, H, FF, stream);
    __nv_bfloat16* y_g = x_g;
    for (int b = 0; b < B; ++b) {
        const int cnt = h_cnt[b];
        const int off = h_pair_off[b];
        if (cnt <= 0) continue;
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N, H, cnt, FF, &alpha,
            w_buf + size_t(b) * w_stride, CUDA_R_16BF, FF,
            gate_o + size_t(off) * size_t(FF), CUDA_R_16BF, FF, &beta,
            y_g + size_t(off) * size_t(H), CUDA_R_16BF, H,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("launch_ggml_moe_batched_wmma: down GEMM failed");
        }
    }

    // 6. Single vectorized atomic scatter-add into y_out_f32!
    scatter_weighted_add_bf16_atomic_f32_kernel<<<int((x_n4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const uint2*>(y_g), d_pair_tok, d_pair_w, y_out_f32, total_pairs, H);
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
namespace {
using wmma_bf16x16_t = short __attribute__((ext_vector_type(16)));
using wmma_f32x8_t   = float __attribute__((ext_vector_type(8)));
using wmma_u32x8_t   = uint32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ wmma_bf16x16_t ld_bf16x16_wmma(const __nv_bfloat16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *(reinterpret_cast<const uint4*>(p) + 1);
    wmma_u32x8_t v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(wmma_bf16x16_t, v);
}

__device__ __forceinline__ wmma_f32x8_t wmma_bf16_16x16x16(wmma_bf16x16_t a, wmma_bf16x16_t b, wmma_f32x8_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    (void)a; (void)b; return c;
#endif
}

__device__ __forceinline__ void store_f32x32_to_bf16_lds(const float vals[32], __nv_bfloat16* dst) {
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint16_t h[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t u = __float_as_uint(vals[k * 8 + j]);
            u += 0x7FFFu + ((u >> 16) & 1u);
            h[j] = uint16_t(u >> 16);
        }
        uint4 v;
        v.x = uint32_t(h[0]) | (uint32_t(h[1]) << 16);
        v.y = uint32_t(h[2]) | (uint32_t(h[3]) << 16);
        v.z = uint32_t(h[4]) | (uint32_t(h[5]) << 16);
        v.w = uint32_t(h[6]) | (uint32_t(h[7]) << 16);
        d4[k] = v;
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void moe_ggml_gate_up_silu_wmma_gfx11_kernel(
    const void* const* __restrict__ d_gate_ptrs,
    const void* const* __restrict__ d_up_ptrs,
    const int32_t* __restrict__ d_pair_off,
    const int32_t* __restrict__ d_cnt,
    const int32_t* __restrict__ d_pair_tok,
    const __nv_bfloat16* __restrict__ x_bf16,
    __nv_bfloat16* __restrict__ inter_bf16,
    int H, int FF, size_t row_bytes_h)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bg[32][K_STRIDE];
    __shared__ __nv_bfloat16 s_Bu[32][K_STRIDE];
    __shared__ int32_t s_tok[64];

    const int e = blockIdx.y;
    const int total_cnt = d_cnt[e];
    if (total_cnt <= 0) return;
    const int p_base = d_pair_off[e];

    const uint8_t* gate_base = static_cast<const uint8_t*>(d_gate_ptrs[e]);
    const uint8_t* up_base   = static_cast<const uint8_t*>(d_up_ptrs[e]);

    const int cta_row = blockIdx.x * 32;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = warp >> 1; // 0..3 (16 tokens/warp -> 64 tokens/CTA)
    const int wn   = warp & 1;  // 0..1 (16 rows/warp   -> 32 rows/CTA)

    // Precompute weight row pointers for warps 0..3 (gate: 0..63, up: 64..127)
    const uint8_t* w_row_ptr = nullptr;
    int b_r = 0, b_g = 0;
    if (tid < 128) {
        const bool is_up = (tid >= 64);
        const int t64 = tid & 63;
        b_r = t64 >> 1; // 0..31
        b_g = t64 & 1;  // 0..1
        const int gr = min(cta_row + b_r, FF - 1);
        w_row_ptr = (is_up ? up_base : gate_base) + size_t(gr) * row_bytes_h;
    }

    const int t128 = tid & 127;
    const int a_r0 = t128 >> 3; // 0..15
    const int a_k8 = t128 & 7;  // 0..7

    for (int p0 = 0; p0 < total_cnt; p0 += 64) {
        const int cnt = min(64, total_cnt - p0);
        if (tid < 64) {
            s_tok[tid] = (tid < cnt) ? d_pair_tok[p_base + p0 + tid] : d_pair_tok[p_base + p0];
        }
        __syncthreads();

        const uint4* x_rows[4];
        if (tid >= 128) {
            #pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                x_rows[t4] = reinterpret_cast<const uint4*>(x_bf16 + size_t(s_tok[t4 * 16 + a_r0]) * size_t(H));
            }
        }

        wmma_f32x8_t g_acc = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_f32x8_t u_acc = {0, 0, 0, 0, 0, 0, 0, 0};

        for (int k0 = 0; k0 < H; k0 += 64) {
            if (tid < 128) {
                float vals[32];
                dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                __nv_bfloat16* dst = (tid < 64) ? &s_Bg[b_r][b_g * 32] : &s_Bu[b_r][b_g * 32];
                store_f32x32_to_bf16_lds(vals, dst);
            } else {
                const int k8_off = (k0 >> 3) + a_k8;
                #pragma unroll
                for (int t4 = 0; t4 < 4; ++t4) {
                    *reinterpret_cast<uint4*>(&s_A[t4 * 16 + a_r0][a_k8 * 8]) = x_rows[t4][k8_off];
                }
            }
            __syncthreads();

            if (cta_row + wn * 16 < FF && wm * 16 < cnt) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a  = ld_bf16x16_wmma(&s_A[wm * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bg = ld_bf16x16_wmma(&s_Bg[wn * 16 + l16][ks * 16]);
                    const wmma_bf16x16_t bu = ld_bf16x16_wmma(&s_Bu[wn * 16 + l16][ks * 16]);
                    g_acc = wmma_bf16_16x16x16(a, bg, g_acc);
                    u_acc = wmma_bf16_16x16x16(a, bu, u_acc);
                }
            }
            __syncthreads();
        }

        const int out_row = cta_row + wn * 16 + l16;
        if (out_row < FF) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ti = wm * 16 + 2 * i + hi;
                if (ti < cnt) {
                    const float g = g_acc[i];
                    const float act = (g / (1.0f + __expf(-g))) * u_acc[i];
                    inter_bf16[size_t(p_base + p0 + ti) * size_t(FF) + size_t(out_row)] = __float2bfloat16(act);
                }
            }
        }
        __syncthreads();
    }
}

template <uint32_t TYPE>
__global__ __launch_bounds__(256)
void moe_ggml_down_scatter_wmma_gfx11_kernel(
    const void* const* __restrict__ d_down_ptrs,
    const int32_t* __restrict__ d_pair_off,
    const int32_t* __restrict__ d_cnt,
    const int32_t* __restrict__ d_pair_tok,
    const float* __restrict__ d_pair_w,
    const __nv_bfloat16* __restrict__ inter_bf16,
    float* __restrict__ y_out_f32,
    int H, int FF, size_t row_bytes_ff)
{
    constexpr int K_STRIDE = 72;
    __shared__ __nv_bfloat16 s_A[64][K_STRIDE];
    __shared__ __nv_bfloat16 s_B[64][K_STRIDE];
    __shared__ int32_t s_tok[64];
    __shared__ float s_w[64];

    const int e = blockIdx.y;
    const int total_cnt = d_cnt[e];
    if (total_cnt <= 0) return;
    const int p_base = d_pair_off[e];
    const uint8_t* down_base = static_cast<const uint8_t*>(d_down_ptrs[e]);

    const int cta_col = blockIdx.x * 64;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int wm   = warp >> 2; // 0..1 (32 tokens/warp -> 64 tokens/CTA)
    const int wn   = warp & 3;  // 0..3 (16 cols/warp   -> 64 cols/CTA)

    const uint8_t* w_row_ptr = nullptr;
    int b_r = 0, b_g = 0;
    if (tid < 128) {
        b_r = tid >> 1; // 0..63
        b_g = tid & 1;  // 0..1
        const int gc = min(cta_col + b_r, H - 1);
        w_row_ptr = down_base + size_t(gc) * row_bytes_ff;
    }

    const int t128 = tid & 127;
    const int a_r0 = t128 >> 3; // 0..15
    const int a_k8 = t128 & 7;  // 0..7

    for (int p0 = 0; p0 < total_cnt; p0 += 64) {
        const int cnt = min(64, total_cnt - p0);
        if (tid < 64) {
            const int pidx = p_base + p0 + ((tid < cnt) ? tid : 0);
            s_tok[tid] = d_pair_tok[pidx];
            s_w[tid]   = d_pair_w[pidx];
        }
        __syncthreads();

        const uint4* a_rows[4];
        if (tid >= 128) {
            #pragma unroll
            for (int t4 = 0; t4 < 4; ++t4) {
                const int r = t4 * 16 + a_r0;
                const int pr = p_base + p0 + ((r < cnt) ? r : 0);
                a_rows[t4] = reinterpret_cast<const uint4*>(inter_bf16 + size_t(pr) * size_t(FF));
            }
        }

        wmma_f32x8_t acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
        wmma_f32x8_t acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

        for (int k0 = 0; k0 < FF; k0 += 64) {
            if (tid < 128) {
                float vals[32];
                dequant_group32<TYPE>(w_row_ptr, (k0 >> 5) + b_g, vals);
                store_f32x32_to_bf16_lds(vals, &s_B[b_r][b_g * 32]);
            } else {
                const int k8_off = (k0 >> 3) + a_k8;
                #pragma unroll
                for (int t4 = 0; t4 < 4; ++t4) {
                    *reinterpret_cast<uint4*>(&s_A[t4 * 16 + a_r0][a_k8 * 8]) = a_rows[t4][k8_off];
                }
            }
            __syncthreads();

            if (cta_col + wn * 16 < H && wm * 32 < cnt) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const wmma_bf16x16_t a0 = ld_bf16x16_wmma(&s_A[wm * 32 +  0 + l16][ks * 16]);
                    const wmma_bf16x16_t a1 = ld_bf16x16_wmma(&s_A[wm * 32 + 16 + l16][ks * 16]);
                    const wmma_bf16x16_t b  = ld_bf16x16_wmma(&s_B[wn * 16 + l16][ks * 16]);
                    acc0 = wmma_bf16_16x16x16(a0, b, acc0);
                    acc1 = wmma_bf16_16x16x16(a1, b, acc1);
                }
            }
            __syncthreads();
        }

        const int out_col = cta_col + wn * 16 + l16;
        if (out_col < H) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ti0 = wm * 32 + 2 * i + hi;
                if (ti0 < cnt) {
                    atomicAdd(&y_out_f32[size_t(s_tok[ti0]) * size_t(H) + size_t(out_col)], s_w[ti0] * acc0[i]);
                }
                const int ti1 = wm * 32 + 16 + 2 * i + hi;
                if (ti1 < cnt) {
                    atomicAdd(&y_out_f32[size_t(s_tok[ti1]) * size_t(H) + size_t(out_col)], s_w[ti1] * acc1[i]);
                }
            }
        }
        __syncthreads();
    }
}

template <uint32_t TYPE>
void launch_moe_fused_gu_wmma_impl(
    const void* const* d_gate_ptrs, const void* const* d_up_ptrs,
    const int32_t* d_pair_off, const int32_t* d_cnt, const int32_t* d_pair_tok,
    const __nv_bfloat16* x_bf16, __nv_bfloat16* inter_bf16,
    int num_exps, int H, int FF, cudaStream_t stream)
{
    dim3 grid((FF + 31) / 32, num_exps);
    moe_ggml_gate_up_silu_wmma_gfx11_kernel<TYPE><<<grid, 256, 0, stream>>>(
        d_gate_ptrs, d_up_ptrs, d_pair_off, d_cnt, d_pair_tok,
        x_bf16, inter_bf16, H, FF, row_bytes(TYPE, H));
    HF_CUDA_CHECK(cudaPeekAtLastError());
}

template <uint32_t TYPE>
void launch_moe_fused_down_wmma_impl(
    const void* const* d_down_ptrs,
    const int32_t* d_pair_off, const int32_t* d_cnt,
    const int32_t* d_pair_tok, const float* d_pair_w,
    const __nv_bfloat16* inter_bf16, float* y_out_f32,
    int num_exps, int H, int FF, cudaStream_t stream)
{
    dim3 grid((H + 63) / 64, num_exps);
    moe_ggml_down_scatter_wmma_gfx11_kernel<TYPE><<<grid, 256, 0, stream>>>(
        d_down_ptrs, d_pair_off, d_cnt, d_pair_tok, d_pair_w,
        inter_bf16, y_out_f32, H, FF, row_bytes(TYPE, FF));
    HF_CUDA_CHECK(cudaPeekAtLastError());
}
} // namespace
#endif

bool has_fused_moe_wmma() {
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    return true;
#else
    return false;
#endif
}

void launch_ggml_moe_fused_wmma(
    uint32_t gate_type, uint32_t up_type, uint32_t down_type,
    const void* const* d_gate_ptrs,
    const void* const* d_up_ptrs,
    const void* const* d_down_ptrs,
    const int32_t* d_pair_off,
    const int32_t* d_cnt,
    int num_exps,
    const int32_t* d_pair_tok,
    const float* d_pair_w,
    const __nv_bfloat16* x_bf16,
    __nv_bfloat16* inter_bf16,
    float* y_out_f32,
    int H, int FF,
    cudaStream_t stream)
{
    if (num_exps <= 0) return;
#if defined(__HIP_PLATFORM_AMD__) && defined(NEFON_HIP_WMMA_GFX11)
    if (gate_type != up_type || (H & 63) != 0 || (FF & 63) != 0) {
        throw std::runtime_error("launch_ggml_moe_fused_wmma: requires gate_type==up_type and H,FF % 64 == 0");
    }
    DISPATCH_GGML_TYPE(gate_type, launch_moe_fused_gu_wmma_impl,
                       d_gate_ptrs, d_up_ptrs, d_pair_off, d_cnt, d_pair_tok,
                       x_bf16, inter_bf16, num_exps, H, FF, stream);
    DISPATCH_GGML_TYPE(down_type, launch_moe_fused_down_wmma_impl,
                       d_down_ptrs, d_pair_off, d_cnt, d_pair_tok, d_pair_w,
                       inter_bf16, y_out_f32, num_exps, H, FF, stream);
#else
    (void)gate_type; (void)up_type; (void)down_type;
    (void)d_gate_ptrs; (void)d_up_ptrs; (void)d_down_ptrs;
    (void)d_pair_off; (void)d_cnt; (void)num_exps;
    (void)d_pair_tok; (void)d_pair_w; (void)x_bf16;
    (void)inter_bf16; (void)y_out_f32; (void)H; (void)FF; (void)stream;
    throw std::runtime_error("launch_ggml_moe_fused_wmma: unsupported on this architecture");
#endif
}

void launch_ggml_gate_up_silu_single_m1(
    uint32_t gate_type, const void* gate_dev,
    uint32_t up_type,   const void* up_dev,
    const float* x_f32, float* inter_f32,
    int H, int FF, cudaStream_t stream)
{
    if (gate_type == up_type) {
        DISPATCH_GGML_TYPE(gate_type, launch_gate_up_single_same_impl,
                           gate_dev, up_dev, x_f32, inter_f32, H, FF, stream);
    } else {
        launch_ggml_gemv_f32(gate_type, gate_dev, x_f32, inter_f32, FF, H, stream, false, 1.0f);
        DISPATCH_GGML_TYPE(up_type, launch_up_mul_silu_single_impl,
                           up_dev, x_f32, inter_f32, H, FF, stream);
    }
}

void launch_ggml_shexp_down_gated_m1(
    uint32_t down_type, const void* down_dev,
    const float* inter_f32, const float* d_shexp_logit,
    float* y_out_f32, int H, int FF, bool add_to_y, cudaStream_t stream)
{
    DISPATCH_GGML_TYPE(down_type, launch_shexp_down_gated_impl,
                       down_dev, inter_f32, d_shexp_logit, y_out_f32, H, FF, add_to_y, stream);
}

} // namespace ggml_q
} // namespace hf
