#include "dsv41_cpu_exl3.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <utility>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define DSV41_AVX2 __attribute__((target("avx2,fma,f16c")))
#else
#define DSV41_AVX2
#endif

namespace hf {
namespace dsv41 {

namespace {

constexpr uint32_t kExl3Mul1 = 0x83DCD12Du;
constexpr float kHadScale = 0.08838834764831845f; // 1 / sqrt(128)

inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t f32 = 0;
    if (exp == 0) {
        if (mant == 0) f32 = sign;
        else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            f32 = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f32 = sign | 0x7F800000u | (mant << 13);
    } else {
        f32 = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f32, sizeof(out));
    return out;
}

inline float round_fp16_scalar(float f) {
#if defined(__x86_64__) || defined(_M_X64)
    return fp16_bits_to_f32(static_cast<uint16_t>(__half_raw(__float2half(f)).x));
#else
    return __half2float(__float2half(f));
#endif
}

static const float kCodebookInv  = fp16_bits_to_f32(0x1EEEu);
static const float kCodebookBias = fp16_bits_to_f32(0xC931u);
static const float kCodebookAff  = 1024.0f * kCodebookInv + kCodebookBias;

inline int exl3_k2_from_bits(int bits) {
    return (bits == 15 || bits == 25 || bits == 35) ? (bits / 5) : (bits * 2);
}

inline void had128_inplace_scalar(float* v) {
    for (int w = 1; w < 128; w <<= 1) {
        for (int b = 0; b < 128; b += 2 * w) {
            for (int i = 0; i < w; ++i) {
                const float a = v[b + i], c = v[b + w + i];
                v[b + i] = a + c;
                v[b + w + i] = a - c;
            }
        }
    }
}

#if defined(__x86_64__) || defined(_M_X64)
// 0-ULP bit-exact AVX2 128-point Walsh-Hadamard transform across 16 YMM vectors.
DSV41_AVX2 inline void had128_inplace_avx2(float* v) {
    __m256 r[16];
    #pragma GCC unroll 16
    for (int i = 0; i < 16; ++i) {
        __m256 x = _mm256_loadu_ps(v + i * 8);
        // w = 1
        __m256 a1 = _mm256_moveldup_ps(x);
        __m256 c1 = _mm256_movehdup_ps(x);
        x = _mm256_blend_ps(_mm256_add_ps(a1, c1), _mm256_sub_ps(a1, c1), 0xAA);
        // w = 2
        __m256 a2 = _mm256_permute_ps(x, _MM_SHUFFLE(1, 0, 1, 0));
        __m256 c2 = _mm256_permute_ps(x, _MM_SHUFFLE(3, 2, 3, 2));
        x = _mm256_blend_ps(_mm256_add_ps(a2, c2), _mm256_sub_ps(a2, c2), 0xCC);
        // w = 4
        __m128 a4 = _mm256_castps256_ps128(x);
        __m128 c4 = _mm256_extractf128_ps(x, 1);
        r[i] = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_add_ps(a4, c4)), _mm_sub_ps(a4, c4), 1);
    }
    // w = 8
    #pragma GCC unroll 8
    for (int b = 0; b < 16; b += 2) {
        const __m256 a = r[b], c = r[b + 1];
        r[b] = _mm256_add_ps(a, c);
        r[b + 1] = _mm256_sub_ps(a, c);
    }
    // w = 16
    #pragma GCC unroll 4
    for (int b = 0; b < 16; b += 4) {
        #pragma GCC unroll 2
        for (int i = 0; i < 2; ++i) {
            const __m256 a = r[b + i], c = r[b + 2 + i];
            r[b + i] = _mm256_add_ps(a, c);
            r[b + 2 + i] = _mm256_sub_ps(a, c);
        }
    }
    // w = 32
    #pragma GCC unroll 2
    for (int b = 0; b < 16; b += 8) {
        #pragma GCC unroll 4
        for (int i = 0; i < 4; ++i) {
            const __m256 a = r[b + i], c = r[b + 4 + i];
            r[b + i] = _mm256_add_ps(a, c);
            r[b + 4 + i] = _mm256_sub_ps(a, c);
        }
    }
    // w = 64
    #pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) {
        const __m256 a = r[i], c = r[8 + i];
        _mm256_storeu_ps(v + i * 8, _mm256_add_ps(a, c));
        _mm256_storeu_ps(v + (8 + i) * 8, _mm256_sub_ps(a, c));
    }
}
#endif

inline void had128_inplace(float* v) {
#if defined(__x86_64__) || defined(_M_X64)
    had128_inplace_avx2(v);
#else
    had128_inplace_scalar(v);
#endif
}

inline void permute_rows16(const float* xt16, float* xp32) {
#if defined(__x86_64__) || defined(_M_X64)
    // For q in 0..3 (r0 = 2*q): [xt[r0], xt[r0+1], xt[r0+8], xt[r0+9]] repeated across both 128-bit lanes!
    for (int q = 0; q < 4; ++q) {
        const int r0 = 2 * q;
        const __m128 lo = _mm_castpd_ps(_mm_loadl_pd(_mm_undefined_pd(), reinterpret_cast<const double*>(xt16 + r0)));
        const __m128 pair = _mm_castpd_ps(_mm_loadh_pd(_mm_castps_pd(lo), reinterpret_cast<const double*>(xt16 + r0 + 8)));
        _mm256_storeu_ps(xp32 + q * 8, _mm256_insertf128_ps(_mm256_castps128_ps256(pair), pair, 1));
    }
#else
    for (int q = 0; q < 4; ++q) {
        const int r0 = 2 * q;
        const int rows[8] = { r0, r0 + 1, r0 + 8, r0 + 9, r0, r0 + 1, r0 + 8, r0 + 9 };
        for (int l = 0; l < 8; ++l) xp32[q * 8 + l] = xt16[rows[l]];
    }
#endif
}

// -----------------------------------------------------------------------------
// Zero-gather vpshufb EXL3 tile unpacking tables for K2=5 (2.5bpw, 80B/tile)
// and K2=6 (3.0bpw, 96B/tile). Pattern adapted from MIT-licensed FreeToken
// ft_core.h and generalized to half-bit EXL3 (K2=5).
// -----------------------------------------------------------------------------
#if defined(__x86_64__) || defined(_M_X64)

template <int K2>
struct ShuffleTables {
    static constexpr int TILE_BYTES = 16 * K2; // 80 (2.5bpw) or 96 (3.0bpw)
    alignas(32) uint8_t ctrl[32][32] = {};
    alignas(32) int32_t shv[32][8] = {};
    int woff[32] = {};

    static inline int mem_of_stream(int q) {
        q = ((q % TILE_BYTES) + TILE_BYTES) % TILE_BYTES;
        return 4 * (q / 4) + (3 - (q & 3));
    }

    ShuffleTables() {
        for (int g = 0; g < 32; ++g) {
            int m_min = TILE_BYTES;
            bool wraps = false;
            int q0s[8], offs[8];
            for (int j = 0; j < 8; ++j) {
                const int p = g * 8 + j;
                const int b1 = ((p + 1) * K2) / 2 + 128 * K2;
                const int b0 = b1 - 16;
                q0s[j] = b0 / 8;
                offs[j] = b0 & 7;
                shv[g][j] = 16 - offs[j];
                for (int k = 0; k < 3; ++k) {
                    if (k == 2 && offs[j] == 0) continue;
                    const int q = q0s[j] + k;
                    if (q < TILE_BYTES) wraps = true;
                    if (!wraps) m_min = std::min(m_min, mem_of_stream(q));
                }
            }
            int win[16];
            if (wraps) {
                woff[g] = -1;
                for (int b = 0; b < 4; ++b) win[b] = TILE_BYTES - 4 + b;
                for (int b = 4; b < 16; ++b) win[b] = b - 4;
            } else {
                const int L = std::min(4 * (m_min / 4), TILE_BYTES - 16);
                woff[g] = L;
                for (int b = 0; b < 16; ++b) win[b] = L + b;
            }
            auto wpos = [&](int q, bool needed) -> int {
                if (!needed) return -1;
                const int m = mem_of_stream(q);
                for (int b = 0; b < 16; ++b) if (win[b] == m) return b;
                return -2;
            };
            for (int j = 0; j < 8; ++j) {
                const int q0 = q0s[j];
                const int src[4] = {
                    -1,
                    wpos(q0 + 2, offs[j] != 0),
                    wpos(q0 + 1, true),
                    wpos(q0 + 0, true)
                };
                for (int b = 0; b < 4; ++b) {
                    ctrl[g][(j < 4 ? 0 : 16) + (j % 4) * 4 + b] = (src[b] < 0) ? 0x80u : static_cast<uint8_t>(src[b]);
                }
            }
        }
    }
};

static const ShuffleTables<5> kShuffleTab5;
static const ShuffleTables<6> kShuffleTab6;

struct AvxConsts {
    __m256i m16, mul, one8, one16;
};

DSV41_AVX2 __attribute__((always_inline)) inline AvxConsts load_avx_consts() {
    return {
        _mm256_set1_epi32(0xFFFF),
        _mm256_set1_epi32(static_cast<int>(kExl3Mul1)),
        _mm256_set1_epi8(1),
        _mm256_set1_epi16(1)
    };
}

DSV41_AVX2 inline void prep_block_from_f16(const uint16_t* x_h16, const uint16_t* suh_h16, float* xt128) {
    for (int i = 0; i < 128; i += 8) {
        const __m256 xv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x_h16 + i)));
        const __m256 sv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(suh_h16 + i)));
        _mm256_storeu_ps(xt128 + i, _mm256_mul_ps(xv, sv));
    }
    had128_inplace(xt128);
    const __m256 hs = _mm256_set1_ps(kHadScale);
    for (int i = 0; i < 128; i += 8) {
        const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(xt128 + i), hs);
        // Round through FP16 to match GPU WHT128 storage precision
        const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_ps(xt128 + i, _mm256_cvtph_ps(h));
    }
}

DSV41_AVX2 inline void prep_block_from_f32(const float* x_f32, const uint16_t* suh_h16, float* xt128) {
    for (int i = 0; i < 128; i += 8) {
        const __m256 xv = _mm256_loadu_ps(x_f32 + i);
        const __m256 sv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(suh_h16 + i)));
        _mm256_storeu_ps(xt128 + i, _mm256_mul_ps(xv, sv));
    }
    had128_inplace(xt128);
    const __m256 hs = _mm256_set1_ps(kHadScale);
    for (int i = 0; i < 128; i += 8) {
        const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(xt128 + i), hs);
        const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_ps(xt128 + i, _mm256_cvtph_ps(h));
    }
}

DSV41_AVX2 inline void out_block_f32(float* y128, const uint16_t* svh_h16) {
    had128_inplace(y128);
    const __m256 hs = _mm256_set1_ps(kHadScale);
    for (int i = 0; i < 128; i += 8) {
        const __m256 yv = _mm256_loadu_ps(y128 + i);
        const __m256 sv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(svh_h16 + i)));
        _mm256_storeu_ps(y128 + i, _mm256_mul_ps(_mm256_mul_ps(yv, hs), sv));
    }
}

DSV41_AVX2 inline float round_fp16_avx(float f) {
    const __m128i h = _mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT);
    return _mm_cvtss_f32(_mm_cvtph_ps(h));
}

template <int K2, int g>
DSV41_AVX2 __attribute__((always_inline)) inline __m256 decode8_k2(
    const uint8_t* tile, const ShuffleTables<K2>& T, const AvxConsts& K
) {
    __m256i win;
    if constexpr (g == 0) {
        const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile));
        const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + ShuffleTables<K2>::TILE_BYTES - 16));
        win = _mm256_broadcastsi128_si256(_mm_alignr_epi8(a, b, 12));
    } else {
        win = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + T.woff[g])));
    }
    const __m256i sh = _mm256_load_si256(reinterpret_cast<const __m256i*>(T.shv[g]));
    const __m256i st = _mm256_and_si256(_mm256_srlv_epi32(
        _mm256_shuffle_epi8(win, _mm256_load_si256(reinterpret_cast<const __m256i*>(T.ctrl[g]))), sh), K.m16);
    const __m256i s = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_mullo_epi32(st, K.mul), K.one8), K.one16);
    return _mm256_cvtepi32_ps(s);
}

template <int K2, int M, int C = 0>
DSV41_AVX2 __attribute__((always_inline)) inline void tile_accum_k2(
    const uint8_t* tile, const float* const* X, float* acc,
    const ShuffleTables<K2>& T, const AvxConsts& K
) {
    if constexpr (C < 8) {
        __m256 a[M];
        #pragma GCC unroll 8
        for (int i = 0; i < M; ++i) a[i] = _mm256_loadu_ps(acc + (C * M + i) * 8);
        auto step = [&](__m256 s, int q) {
            #pragma GCC unroll 8
            for (int i = 0; i < M; ++i) a[i] = _mm256_fmadd_ps(s, _mm256_loadu_ps(X[i] + q * 8), a[i]);
        };
        step(decode8_k2<K2, 4 * C + 0>(tile, T, K), 0);
        step(decode8_k2<K2, 4 * C + 1>(tile, T, K), 1);
        step(decode8_k2<K2, 4 * C + 2>(tile, T, K), 2);
        step(decode8_k2<K2, 4 * C + 3>(tile, T, K), 3);
        #pragma GCC unroll 8
        for (int i = 0; i < M; ++i) _mm256_storeu_ps(acc + (C * M + i) * 8, a[i]);
        tile_accum_k2<K2, M, C + 1>(tile, X, acc, T, K);
    }
}

template <int K2, int M>
DSV41_AVX2 void gemv_block_k2(
    const uint8_t* __restrict__ tr, int K_dim, int N_dim, int blk,
    const float* const* xp, const float* sumx, float* out_m128
) {
    constexpr int TB = ShuffleTables<K2>::TILE_BYTES;
    const auto& T = []() -> const ShuffleTables<K2>& {
        if constexpr (K2 == 5) return kShuffleTab5;
        else return kShuffleTab6;
    }();
    alignas(64) float acc[8][8 * M * 8];
    std::memset(acc, 0, sizeof(acc));
    const AvxConsts K = load_avx_consts();
    const int tiles_k = K_dim >> 4;
    const int tiles_n = N_dim >> 4;
    const size_t row_stride = static_cast<size_t>(tiles_n) * TB;
    const uint8_t* p = tr + static_cast<size_t>(blk) * 8 * TB;
    const float* X[M];
    constexpr int kPfLines = (8 * TB + 63) / 64;
    for (int tk = 0; tk < tiles_k; ++tk, p += row_stride) {
        if (tk + 6 < tiles_k) {
            const char* pf = reinterpret_cast<const char*>(p + 6 * row_stride);
            #pragma GCC unroll 12
            for (int l = 0; l < kPfLines; ++l) _mm_prefetch(pf + l * 64, _MM_HINT_T0);
        }
        for (int i = 0; i < M; ++i) X[i] = xp[i] + static_cast<size_t>(tk) * 32;
        #pragma GCC unroll 1
        for (int t = 0; t < 8; ++t) tile_accum_k2<K2, M>(p + t * TB, X, acc[t], T, K);
    }
    const float kinv = kCodebookInv;
    const float caff = kCodebookAff;
    for (int i = 0; i < M; ++i) {
        const float fix = caff * sumx[i];
        float* oi = out_m128 + static_cast<size_t>(i) * 128;
        for (int t = 0; t < 8; ++t) {
            for (int c = 0; c < 8; ++c) {
                const float* v = acc[t] + (c * M + i) * 8;
                oi[t * 16 + c]     = kinv * ((v[0] + v[1]) + (v[2] + v[3])) + fix;
                oi[t * 16 + c + 8] = kinv * ((v[4] + v[5]) + (v[6] + v[7])) + fix;
            }
        }
    }
}

// V9-11: Zero-spill register-resident AVX2 GEMV specialization for M == 1 (keeps all 8 YMM accumulators
// a0..a7 + 4 X vectors x0..x3 in registers across the entire K-loop -> eliminates 40,960 stack loads/stores per block, 0-ULP!).
template <int K2>
DSV41_AVX2 void gemv_block_k2_m1(
    const uint8_t* __restrict__ tr, int K_dim, int N_dim, int blk,
    const float* __restrict__ xp0, float sumx0, float* __restrict__ oi
) {
    constexpr int TB = ShuffleTables<K2>::TILE_BYTES;
    const auto& T = []() -> const ShuffleTables<K2>& {
        if constexpr (K2 == 5) return kShuffleTab5;
        else return kShuffleTab6;
    }();
    const AvxConsts K = load_avx_consts();
    const int tiles_k = K_dim >> 4;
    const int tiles_n = N_dim >> 4;
    const size_t row_stride = static_cast<size_t>(tiles_n) * TB;
    const uint8_t* p_base = tr + static_cast<size_t>(blk) * 8 * TB;
    const __m256 v_kinv = _mm256_set1_ps(kCodebookInv);
    const __m256 v_fix  = _mm256_set1_ps(kCodebookAff * sumx0);

    for (int t = 0; t < 8; ++t) {
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
        __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
        const uint8_t* pt = p_base + static_cast<size_t>(t) * TB;
        const float* xptr = xp0;
        for (int tk = 0; tk < tiles_k; ++tk, pt += row_stride, xptr += 32) {
            if (tk + 8 < tiles_k) {
                const char* pf = reinterpret_cast<const char*>(pt + 8 * row_stride);
                _mm_prefetch(pf, _MM_HINT_T0);
                _mm_prefetch(pf + 64, _MM_HINT_T0);
            }
            const __m256 x0 = _mm256_loadu_ps(xptr + 0);
            const __m256 x1 = _mm256_loadu_ps(xptr + 8);
            const __m256 x2 = _mm256_loadu_ps(xptr + 16);
            const __m256 x3 = _mm256_loadu_ps(xptr + 24);

            a0 = _mm256_fmadd_ps(decode8_k2<K2,  0>(pt, T, K), x0, a0);
            a0 = _mm256_fmadd_ps(decode8_k2<K2,  1>(pt, T, K), x1, a0);
            a0 = _mm256_fmadd_ps(decode8_k2<K2,  2>(pt, T, K), x2, a0);
            a0 = _mm256_fmadd_ps(decode8_k2<K2,  3>(pt, T, K), x3, a0);

            a1 = _mm256_fmadd_ps(decode8_k2<K2,  4>(pt, T, K), x0, a1);
            a1 = _mm256_fmadd_ps(decode8_k2<K2,  5>(pt, T, K), x1, a1);
            a1 = _mm256_fmadd_ps(decode8_k2<K2,  6>(pt, T, K), x2, a1);
            a1 = _mm256_fmadd_ps(decode8_k2<K2,  7>(pt, T, K), x3, a1);

            a2 = _mm256_fmadd_ps(decode8_k2<K2,  8>(pt, T, K), x0, a2);
            a2 = _mm256_fmadd_ps(decode8_k2<K2,  9>(pt, T, K), x1, a2);
            a2 = _mm256_fmadd_ps(decode8_k2<K2, 10>(pt, T, K), x2, a2);
            a2 = _mm256_fmadd_ps(decode8_k2<K2, 11>(pt, T, K), x3, a2);

            a3 = _mm256_fmadd_ps(decode8_k2<K2, 12>(pt, T, K), x0, a3);
            a3 = _mm256_fmadd_ps(decode8_k2<K2, 13>(pt, T, K), x1, a3);
            a3 = _mm256_fmadd_ps(decode8_k2<K2, 14>(pt, T, K), x2, a3);
            a3 = _mm256_fmadd_ps(decode8_k2<K2, 15>(pt, T, K), x3, a3);

            a4 = _mm256_fmadd_ps(decode8_k2<K2, 16>(pt, T, K), x0, a4);
            a4 = _mm256_fmadd_ps(decode8_k2<K2, 17>(pt, T, K), x1, a4);
            a4 = _mm256_fmadd_ps(decode8_k2<K2, 18>(pt, T, K), x2, a4);
            a4 = _mm256_fmadd_ps(decode8_k2<K2, 19>(pt, T, K), x3, a4);

            a5 = _mm256_fmadd_ps(decode8_k2<K2, 20>(pt, T, K), x0, a5);
            a5 = _mm256_fmadd_ps(decode8_k2<K2, 21>(pt, T, K), x1, a5);
            a5 = _mm256_fmadd_ps(decode8_k2<K2, 22>(pt, T, K), x2, a5);
            a5 = _mm256_fmadd_ps(decode8_k2<K2, 23>(pt, T, K), x3, a5);

            a6 = _mm256_fmadd_ps(decode8_k2<K2, 24>(pt, T, K), x0, a6);
            a6 = _mm256_fmadd_ps(decode8_k2<K2, 25>(pt, T, K), x1, a6);
            a6 = _mm256_fmadd_ps(decode8_k2<K2, 26>(pt, T, K), x2, a6);
            a6 = _mm256_fmadd_ps(decode8_k2<K2, 27>(pt, T, K), x3, a6);

            a7 = _mm256_fmadd_ps(decode8_k2<K2, 28>(pt, T, K), x0, a7);
            a7 = _mm256_fmadd_ps(decode8_k2<K2, 29>(pt, T, K), x1, a7);
            a7 = _mm256_fmadd_ps(decode8_k2<K2, 30>(pt, T, K), x2, a7);
            a7 = _mm256_fmadd_ps(decode8_k2<K2, 31>(pt, T, K), x3, a7);
        }
        // Exact tree-order ((v0+v1)+(v2+v3)) and ((v4+v5)+(v6+v7)) horizontal reduction in registers!
        const __m256 s0123 = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
        const __m256 s4567 = _mm256_hadd_ps(_mm256_hadd_ps(a4, a5), _mm256_hadd_ps(a6, a7));
        const __m256 lo8 = _mm256_permute2f128_ps(s0123, s4567, 0x20);
        const __m256 hi8 = _mm256_permute2f128_ps(s0123, s4567, 0x31);
        _mm256_storeu_ps(oi + t * 16 + 0, _mm256_fmadd_ps(v_kinv, lo8, v_fix));
        _mm256_storeu_ps(oi + t * 16 + 8, _mm256_fmadd_ps(v_kinv, hi8, v_fix));
    }
}

// V9-11: Zero-spill register-resident AVX2 GEMV specialization for M == 2 (2 halves of 4x2 = 8 YMM accumulators).
template <int K2>
DSV41_AVX2 void gemv_block_k2_m2(
    const uint8_t* __restrict__ tr, int K_dim, int N_dim, int blk,
    const float* const* xp, const float* sumx, float* __restrict__ out_m128
) {
    constexpr int TB = ShuffleTables<K2>::TILE_BYTES;
    const auto& T = []() -> const ShuffleTables<K2>& {
        if constexpr (K2 == 5) return kShuffleTab5;
        else return kShuffleTab6;
    }();
    const AvxConsts K = load_avx_consts();
    const int tiles_k = K_dim >> 4;
    const int tiles_n = N_dim >> 4;
    const size_t row_stride = static_cast<size_t>(tiles_n) * TB;
    const uint8_t* p_base = tr + static_cast<size_t>(blk) * 8 * TB;
    const __m128 v_kinv = _mm_set1_ps(kCodebookInv);
    const __m128 v_fix0 = _mm_set1_ps(kCodebookAff * sumx[0]);
    const __m128 v_fix1 = _mm_set1_ps(kCodebookAff * sumx[1]);
    float* o0 = out_m128;
    float* o1 = out_m128 + 128;

    for (int t = 0; t < 8; ++t) {
        const uint8_t* pt0 = p_base + static_cast<size_t>(t) * TB;
        // Half 0: C = 0..3 (8 YMM accumulators)
        {
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
            __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
            const uint8_t* pt = pt0;
            const float* xp_a = xp[0];
            const float* xp_b = xp[1];
            for (int tk = 0; tk < tiles_k; ++tk, pt += row_stride, xp_a += 32, xp_b += 32) {
                if (tk + 8 < tiles_k) {
                    const char* pf = reinterpret_cast<const char*>(pt + 8 * row_stride);
                    _mm_prefetch(pf, _MM_HINT_T0);
                    _mm_prefetch(pf + 64, _MM_HINT_T0);
                }
                #define DSV41_M2_STEP(acc0, acc1, G, Q) do { \
                    const __m256 wv = decode8_k2<K2, (G)>(pt, T, K); \
                    (acc0) = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xp_a + (Q) * 8), (acc0)); \
                    (acc1) = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xp_b + (Q) * 8), (acc1)); \
                } while (0)
                DSV41_M2_STEP(a00, a01,  0, 0); DSV41_M2_STEP(a00, a01,  1, 1); DSV41_M2_STEP(a00, a01,  2, 2); DSV41_M2_STEP(a00, a01,  3, 3);
                DSV41_M2_STEP(a10, a11,  4, 0); DSV41_M2_STEP(a10, a11,  5, 1); DSV41_M2_STEP(a10, a11,  6, 2); DSV41_M2_STEP(a10, a11,  7, 3);
                DSV41_M2_STEP(a20, a21,  8, 0); DSV41_M2_STEP(a20, a21,  9, 1); DSV41_M2_STEP(a20, a21, 10, 2); DSV41_M2_STEP(a20, a21, 11, 3);
                DSV41_M2_STEP(a30, a31, 12, 0); DSV41_M2_STEP(a30, a31, 13, 1); DSV41_M2_STEP(a30, a31, 14, 2); DSV41_M2_STEP(a30, a31, 15, 3);
            }
            const __m256 r0 = _mm256_hadd_ps(_mm256_hadd_ps(a00, a10), _mm256_hadd_ps(a20, a30));
            const __m256 r1 = _mm256_hadd_ps(_mm256_hadd_ps(a01, a11), _mm256_hadd_ps(a21, a31));
            _mm_storeu_ps(o0 + t * 16 + 0, _mm_fmadd_ps(v_kinv, _mm256_castps256_ps128(r0), v_fix0));
            _mm_storeu_ps(o0 + t * 16 + 8, _mm_fmadd_ps(v_kinv, _mm256_extractf128_ps(r0, 1), v_fix0));
            _mm_storeu_ps(o1 + t * 16 + 0, _mm_fmadd_ps(v_kinv, _mm256_castps256_ps128(r1), v_fix1));
            _mm_storeu_ps(o1 + t * 16 + 8, _mm_fmadd_ps(v_kinv, _mm256_extractf128_ps(r1, 1), v_fix1));
        }
        // Half 1: C = 4..7 (8 YMM accumulators, 100% L2-hot trellis tile!)
        {
            __m256 a40 = _mm256_setzero_ps(), a41 = _mm256_setzero_ps();
            __m256 a50 = _mm256_setzero_ps(), a51 = _mm256_setzero_ps();
            __m256 a60 = _mm256_setzero_ps(), a61 = _mm256_setzero_ps();
            __m256 a70 = _mm256_setzero_ps(), a71 = _mm256_setzero_ps();
            const uint8_t* pt = pt0;
            const float* xp_a = xp[0];
            const float* xp_b = xp[1];
            for (int tk = 0; tk < tiles_k; ++tk, pt += row_stride, xp_a += 32, xp_b += 32) {
                DSV41_M2_STEP(a40, a41, 16, 0); DSV41_M2_STEP(a40, a41, 17, 1); DSV41_M2_STEP(a40, a41, 18, 2); DSV41_M2_STEP(a40, a41, 19, 3);
                DSV41_M2_STEP(a50, a51, 20, 0); DSV41_M2_STEP(a50, a51, 21, 1); DSV41_M2_STEP(a50, a51, 22, 2); DSV41_M2_STEP(a50, a51, 23, 3);
                DSV41_M2_STEP(a60, a61, 24, 0); DSV41_M2_STEP(a60, a61, 25, 1); DSV41_M2_STEP(a60, a61, 26, 2); DSV41_M2_STEP(a60, a61, 27, 3);
                DSV41_M2_STEP(a70, a71, 28, 0); DSV41_M2_STEP(a70, a71, 29, 1); DSV41_M2_STEP(a70, a71, 30, 2); DSV41_M2_STEP(a70, a71, 31, 3);
                #undef DSV41_M2_STEP
            }
            const __m256 r0 = _mm256_hadd_ps(_mm256_hadd_ps(a40, a50), _mm256_hadd_ps(a60, a70));
            const __m256 r1 = _mm256_hadd_ps(_mm256_hadd_ps(a41, a51), _mm256_hadd_ps(a61, a71));
            _mm_storeu_ps(o0 + t * 16 + 4,  _mm_fmadd_ps(v_kinv, _mm256_castps256_ps128(r0), v_fix0));
            _mm_storeu_ps(o0 + t * 16 + 12, _mm_fmadd_ps(v_kinv, _mm256_extractf128_ps(r0, 1), v_fix0));
            _mm_storeu_ps(o1 + t * 16 + 4,  _mm_fmadd_ps(v_kinv, _mm256_castps256_ps128(r1), v_fix1));
            _mm_storeu_ps(o1 + t * 16 + 12, _mm_fmadd_ps(v_kinv, _mm256_extractf128_ps(r1, 1), v_fix1));
        }
    }
}

template <int K2>
DSV41_AVX2 void gemv_block_k2_m(
    int M, const uint8_t* tr, int K_dim, int N_dim, int blk,
    const float* const* xp, const float* sumx, float* out_m128
) {
    switch (M) {
        case 1: gemv_block_k2_m1<K2>(tr, K_dim, N_dim, blk, xp[0], sumx[0], out_m128); break;
        case 2: gemv_block_k2_m2<K2>(tr, K_dim, N_dim, blk, xp, sumx, out_m128); break;
        case 3: gemv_block_k2<K2, 3>(tr, K_dim, N_dim, blk, xp, sumx, out_m128); break;
        case 4: gemv_block_k2<K2, 4>(tr, K_dim, N_dim, blk, xp, sumx, out_m128); break;
        case 5: gemv_block_k2<K2, 5>(tr, K_dim, N_dim, blk, xp, sumx, out_m128); break;
        case 6: gemv_block_k2<K2, 6>(tr, K_dim, N_dim, blk, xp, sumx, out_m128); break;
        case 7: gemv_block_k2<K2, 7>(tr, K_dim, N_dim, blk, xp, sumx, out_m128); break;
        default: gemv_block_k2<K2, 8>(tr, K_dim, N_dim, blk, xp, sumx, out_m128); break;
    }
}

#endif // x86_64

// Generic scalar fallback (used on non-x86_64 or uncommon bit-widths K2=8/10/12)
void gemv_block_generic(
    int K2, int M, const uint8_t* tr, int K_dim, int N_dim, int blk,
    const float* const* xp, const float* sumx, float* out_m128
) {
    const int W = 4 * K2;
    const int tiles_k = K_dim >> 4;
    const int tiles_n = N_dim >> 4;
    const size_t tile_bytes = static_cast<size_t>(W) * 4;
    const size_t row_stride = static_cast<size_t>(tiles_n) * tile_bytes;

    alignas(32) float acc[Dsv41CpuExl3Pool::kMaxM][128] = {};
    for (int tk = 0; tk < tiles_k; ++tk) {
        const uint8_t* row_p = tr + static_cast<size_t>(tk) * row_stride + static_cast<size_t>(blk) * 8 * tile_bytes;
        for (int t = 0; t < 8; ++t) {
            const uint32_t* words = reinterpret_cast<const uint32_t*>(row_p + static_cast<size_t>(t) * tile_bytes);
            for (int p = 0; p < 256; ++p) {
                const int b1 = ((p + 1) * K2) / 2 + 128 * K2;
                const int w1 = (b1 - 1) >> 5;
                const int w0 = (b1 - 16) >> 5;
                const int sh = ((w1 + 1) << 5) - b1;
                const uint64_t merged = (static_cast<uint64_t>(words[w0 % W]) << 32) | words[w1 % W];
                const uint16_t st = static_cast<uint16_t>(merged >> sh);
                const uint32_t xv = static_cast<uint32_t>(st) * kExl3Mul1;
                const int bs = static_cast<int>((xv & 0xFFu) + ((xv >> 8) & 0xFFu) + ((xv >> 16) & 0xFFu) + (xv >> 24));
                const float w = static_cast<float>(bs);

                const int lane = p >> 3, j = p & 7;
                const int q = lane & 3;
                const int col = t * 16 + (lane >> 2) + 8 * (j >> 2);
                const int xidx = tk * 32 + q * 8 + j;
                for (int m = 0; m < M; ++m) acc[m][col] += w * xp[m][xidx];
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        const float fix = kCodebookAff * sumx[m];
        for (int c = 0; c < 128; ++c) {
            out_m128[m * 128 + c] = kCodebookInv * acc[m][c] + fix;
        }
    }
}

inline void run_gemv_block(
    const Exl3Linear& w, int blk, int M,
    const float* const* xp, const float* sumx, float* out_m128
) {
    const int k2 = exl3_k2_from_bits(w.bits);
    const uint8_t* tr = reinterpret_cast<const uint8_t*>(w.trellis);
#if defined(__x86_64__) || defined(_M_X64)
    if (k2 == 6) {
        gemv_block_k2_m<6>(M, tr, w.in_features, w.out_features, blk, xp, sumx, out_m128);
        return;
    }
    if (k2 == 5) {
        gemv_block_k2_m<5>(M, tr, w.in_features, w.out_features, blk, xp, sumx, out_m128);
        return;
    }
#endif
    gemv_block_generic(k2, M, tr, w.in_features, w.out_features, blk, xp, sumx, out_m128);
}

inline void prep_block_dispatch_f16(const half* x_h16, const half* suh, float* xt128) {
#if defined(__x86_64__) || defined(_M_X64)
    prep_block_from_f16(reinterpret_cast<const uint16_t*>(x_h16), reinterpret_cast<const uint16_t*>(suh), xt128);
#else
    const uint16_t* xu = reinterpret_cast<const uint16_t*>(x_h16);
    const uint16_t* su = reinterpret_cast<const uint16_t*>(suh);
    for (int i = 0; i < 128; ++i) xt128[i] = fp16_bits_to_f32(xu[i]) * fp16_bits_to_f32(su[i]);
    had128_inplace(xt128);
    for (int i = 0; i < 128; ++i) xt128[i] = round_fp16_scalar(xt128[i] * kHadScale);
#endif
}

inline void prep_block_dispatch_f32(const float* x_f32, const half* suh, float* xt128) {
#if defined(__x86_64__) || defined(_M_X64)
    prep_block_from_f32(x_f32, reinterpret_cast<const uint16_t*>(suh), xt128);
#else
    const uint16_t* su = reinterpret_cast<const uint16_t*>(suh);
    for (int i = 0; i < 128; ++i) xt128[i] = x_f32[i] * fp16_bits_to_f32(su[i]);
    had128_inplace(xt128);
    for (int i = 0; i < 128; ++i) xt128[i] = round_fp16_scalar(xt128[i] * kHadScale);
#endif
}

inline void out_block_dispatch(float* y128, const half* svh) {
#if defined(__x86_64__) || defined(_M_X64)
    out_block_f32(y128, reinterpret_cast<const uint16_t*>(svh));
#else
    const uint16_t* sv = reinterpret_cast<const uint16_t*>(svh);
    had128_inplace(y128);
    for (int i = 0; i < 128; ++i) y128[i] = y128[i] * kHadScale * fp16_bits_to_f32(sv[i]);
#endif
}

inline float round_fp16_fast(float f) {
#if defined(__x86_64__) || defined(_M_X64)
    return round_fp16_avx(f);
#else
    return round_fp16_scalar(f);
#endif
}

DSV41_AVX2 inline void weighted_add_128(float* dst, const float* src, float wt) {
#if defined(__x86_64__) || defined(_M_X64)
    const __m256 wv = _mm256_set1_ps(wt);
    for (int i = 0; i < 128; i += 8) {
        const __m256 d = _mm256_loadu_ps(dst + i);
        const __m256 s = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(wv, s, d));
    }
#else
    for (int i = 0; i < 128; ++i) dst[i] += wt * src[i];
#endif
}

std::vector<int> select_physical_cores(bool avoid_tp4_rank_cores) {
    std::vector<int> phys;
    const int ncpu = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
#if defined(__linux__)
    std::vector<std::pair<int, int>> seen;
    for (int c = 0; c < ncpu; ++c) {
        std::ifstream f1("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/core_id");
        std::ifstream f2("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/physical_package_id");
        int core = -1, pkg = 0;
        if (f1 >> core) {
            f2 >> pkg;
            auto key = std::make_pair(pkg, core);
            if (std::find(seen.begin(), seen.end(), key) == seen.end()) {
                seen.push_back(key);
                phys.push_back(c);
            }
        }
    }
#endif
    if (phys.empty()) {
        for (int c = 0; c < ncpu; ++c) phys.push_back(c);
    }
    if (avoid_tp4_rank_cores && phys.size() >= 16) {
        // TP4 rank threads pin to cores {0, 4, 8, 12} (1 per CCX on Threadripper).
        // Put the 12 disjoint physical cores first, then append rank cores at the tail if >12 requested.
        std::vector<int> non_rank, rank_c;
        for (int c : phys) {
            if (c == 0 || c == 4 || c == 8 || c == 12) rank_c.push_back(c);
            else non_rank.push_back(c);
        }
        // Prefer borrowing rank 2/3 cores (8, 12) before rank 0/1 (0, 4) if >12 threads requested
        std::sort(rank_c.begin(), rank_c.end(), [](int a, int b) {
            auto ord = [](int x) { return (x == 8) ? 0 : (x == 12) ? 1 : (x == 4) ? 2 : 3; };
            return ord(a) < ord(b);
        });
        non_rank.insert(non_rank.end(), rank_c.begin(), rank_c.end());
        return non_rank;
    }
    return phys;
}

inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

} // namespace

Dsv41CpuExl3Pool::~Dsv41CpuExl3Pool() {
    shutdown();
}

void Dsv41CpuExl3Pool::init(int num_threads, bool avoid_tp4_rank_cores) {
    shutdown();
    const auto phys = select_physical_cores(avoid_tp4_rank_cores);
    const int max_phys = std::max(1, static_cast<int>(phys.size()));
    if (num_threads <= 0) {
        n_threads_ = (avoid_tp4_rank_cores && max_phys >= 16) ? 12 : std::min(max_phys, 16);
    } else {
        n_threads_ = std::clamp(num_threads, 1, max_phys);
    }
    stop_.store(false, std::memory_order_relaxed);
    in_flight_ = false;
    job_epoch_.store(0, std::memory_order_relaxed);
    sleepers_.store(0, std::memory_order_relaxed);
    batch_done_.store(true, std::memory_order_relaxed);
    waiter_sleeping_.store(false, std::memory_order_relaxed);

    threads_.reserve(static_cast<size_t>(n_threads_));
    for (int i = 0; i < n_threads_; ++i) {
        const int pin_cpu = phys[static_cast<size_t>(i) % phys.size()];
        threads_.emplace_back(&Dsv41CpuExl3Pool::worker_loop, this, i, pin_cpu);
    }
}

void Dsv41CpuExl3Pool::shutdown() {
    if (in_flight_) wait_tp4_cold_shards();
    if (!threads_.empty()) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_seq_cst);
            job_epoch_.fetch_add(1, std::memory_order_seq_cst);
        }
        cv_.notify_all();
        for (auto& th : threads_) {
            if (th.joinable()) th.join();
        }
        threads_.clear();
    }
    n_threads_ = 0;
}

void Dsv41CpuExl3Pool::worker_loop(int tid, int pin_cpu) {
#if defined(__linux__)
    if (pin_cpu >= 0) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(pin_cpu, &cs);
        (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
    }
#else
    (void)pin_cpu;
#endif
    uint64_t seen = 0;
    while (true) {
        // Hybrid spin (~1.5 ms across consecutive decode layers) -> sleep (0% idle CPU)
        uint64_t cur = job_epoch_.load(std::memory_order_acquire);
        for (int sp = 0; sp < 150000 && cur == seen; ++sp) {
            cpu_pause();
            cur = job_epoch_.load(std::memory_order_acquire);
        }
        if (cur == seen) {
            std::unique_lock<std::mutex> lk(mu_);
            sleepers_.fetch_add(1, std::memory_order_seq_cst);
            cv_.wait(lk, [&] { return stop_.load(std::memory_order_acquire) || job_epoch_.load(std::memory_order_acquire) != seen; });
            sleepers_.fetch_sub(1, std::memory_order_relaxed);
            if (stop_.load(std::memory_order_acquire)) return;
            cur = job_epoch_.load(std::memory_order_acquire);
        } else if (stop_.load(std::memory_order_acquire)) {
            return;
        }
        seen = cur;

        execute_batch_worker(tid);

        if (phase_done_[4].fetch_add(1, std::memory_order_acq_rel) + 1 == n_threads_) {
            batch_done_.store(true, std::memory_order_seq_cst);
            if (waiter_sleeping_.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(mu_);
                done_cv_.notify_one();
            }
        }
    }
}

void Dsv41CpuExl3Pool::execute_batch_worker(int /*tid*/) {
    const int n_tasks = static_cast<int>(tasks_.size());
    const int H = batch_H_;
    const int BH = H >> 7;
    const size_t XH = static_cast<size_t>(H) * 2;
    const int nw = n_threads_;

    // Phase 0: Prepare permuted w1 & w3 inputs for all (slot, w1|w3)
    const int u0_total = n_slots_ * 2;
    while (true) {
        const int u = phase_next_[0].fetch_add(1, std::memory_order_relaxed);
        if (u >= u0_total) break;
        const size_t s = static_cast<size_t>(u >> 1);
        const int is_w3 = u & 1;
        int j = 0;
        while (j + 1 < n_tasks && task_slot_off_[j + 1] <= s) ++j;
        const auto& Tsk = tasks_[j];
        const int m = static_cast<int>(s - task_slot_off_[j]);
        const int row = Tsk.rows[m];
        Exl3Linear w1, w3, w2;
        Tsk.lw->expert_layout.build_views(Tsk.lw->expert_host_ptrs[Tsk.expert_id], w1, w3, w2);
        const Exl3Linear& wm = is_w3 ? w3 : w1;
        float* xp = (is_w3 ? xu_ : xg_).data() + s * XH;
        float sum = 0.0f;
        alignas(32) float xt[128];
        for (int b = 0; b < BH; ++b) {
            if (batch_x_f16_) {
                prep_block_dispatch_f16(batch_x_f16_ + static_cast<size_t>(row) * H + b * 128, wm.suh + b * 128, xt);
            } else {
                prep_block_dispatch_f32(batch_x_f32_ + static_cast<size_t>(row) * H + b * 128, wm.suh + b * 128, xt);
            }
            for (int r = 0; r < 128; ++r) sum += xt[r];
            for (int tt = 0; tt < 8; ++tt) permute_rows16(xt + tt * 16, xp + (static_cast<size_t>(b) * 8 + tt) * 32);
        }
        (is_w3 ? su_ : sg_)[s] = sum;
    }
    phase_done_[0].fetch_add(1, std::memory_order_acq_rel);
    while (phase_done_[0].load(std::memory_order_acquire) < nw) cpu_pause();

    // V9-11: Adaptive Phase 1+2 fusion:
    // - When u1b_total >= nw (>=2 cold shards -> >=12 blocks): fuse w1(blk) + w3(blk) + SwiGLU + w2_prep(blk)
    //   directly in L1D cache, eliminating yg_/yu_ memory traffic and the cross-CCX phase_done_[1] barrier!
    // - When u1b_total < nw (single cold shard -> 6 blocks): split w1 & w3 across 2*6=12 cores for 2x lower latency!
    const int u1b_total = static_cast<int>(p1b_units_.size());
    if (u1b_total >= nw) {
        while (true) {
            const int u = phase_next_[2].fetch_add(1, std::memory_order_relaxed);
            if (u >= u1b_total) break;
            const auto& pu = p1b_units_[u];
            const int j = pu.task_idx;
            const int blk = pu.blk;
            const auto& Tsk = tasks_[j];
            const int M = Tsk.M;
            const int inter = task_inter_[j];
            const int BI = inter >> 7;
            const size_t XI = static_cast<size_t>(inter) * 2;
            const size_t s0 = task_slot_off_[j];
            Exl3Linear w1, w3, w2;
            Tsk.lw->expert_layout.build_views(Tsk.lw->expert_host_ptrs[Tsk.expert_id], w1, w3, w2);

            const float* xpg[kMaxM];
            const float* xpu[kMaxM];
            for (int i = 0; i < M; ++i) {
                xpg[i] = xg_.data() + (s0 + i) * XH;
                xpu[i] = xu_.data() + (s0 + i) * XH;
            }
            alignas(32) float yg_loc[kMaxM * 128];
            alignas(32) float yu_loc[kMaxM * 128];
            run_gemv_block(w1, blk, M, xpg, sg_.data() + s0, yg_loc);
            run_gemv_block(w3, blk, M, xpu, su_.data() + s0, yu_loc);

            const float lim = batch_swiglu_limit_;
            for (int i = 0; i < M; ++i) {
                float* g  = yg_loc + static_cast<size_t>(i) * 128;
                float* up = yu_loc + static_cast<size_t>(i) * 128;
                out_block_dispatch(g,  w1.svh + blk * 128);
                out_block_dispatch(up, w3.svh + blk * 128);
                alignas(32) float a[128], xt[128];
                for (int r = 0; r < 128; ++r) {
                    const float gv = std::min(g[r], lim);
                    const float uv = std::max(-lim, std::min(lim, up[r]));
                    const float sv = gv / (1.0f + std::exp(-gv));
                    a[r] = round_fp16_fast(sv * uv);
                }
                prep_block_dispatch_f32(a, w2.suh + blk * 128, xt);
                float* xp = xd_.data() + task_xd_off_[j] + static_cast<size_t>(i) * XI;
                float sum = 0.0f;
                for (int r = 0; r < 128; ++r) sum += xt[r];
                for (int tt = 0; tt < 8; ++tt) permute_rows16(xt + tt * 16, xp + (static_cast<size_t>(blk) * 8 + tt) * 32);
                sd_[task_sd_off_[j] + static_cast<size_t>(i) * BI + blk] = sum;
            }
        }
    } else {
        const int u1_total = static_cast<int>(p1_units_.size());
        while (true) {
            const int u = phase_next_[1].fetch_add(1, std::memory_order_relaxed);
            if (u >= u1_total) break;
            const auto& pu = p1_units_[u];
            const int j = pu.task_idx;
            const int blk = pu.blk;
            const int is_w3 = pu.is_w3;
            const auto& Tsk = tasks_[j];
            const int M = Tsk.M;
            const int inter = task_inter_[j];
            const size_t s0 = task_slot_off_[j];
            Exl3Linear w1, w3, w2;
            Tsk.lw->expert_layout.build_views(Tsk.lw->expert_host_ptrs[Tsk.expert_id], w1, w3, w2);
            const Exl3Linear& wm = is_w3 ? w3 : w1;
            const float* xp_base = (is_w3 ? xu_ : xg_).data();
            const float* sum_base = (is_w3 ? su_ : sg_).data() + s0;
            const float* xps[kMaxM];
            for (int i = 0; i < M; ++i) xps[i] = xp_base + (s0 + i) * XH;

            alignas(32) float ytmp[kMaxM * 128];
            run_gemv_block(wm, blk, M, xps, sum_base, ytmp);
            float* dst_mat = (is_w3 ? yu_ : yg_).data() + task_gu_off_[j];
            for (int i = 0; i < M; ++i) {
                float* yi = ytmp + static_cast<size_t>(i) * 128;
                out_block_dispatch(yi, wm.svh + blk * 128);
                std::memcpy(dst_mat + static_cast<size_t>(i) * inter + blk * 128, yi, 128 * sizeof(float));
            }
        }
        phase_done_[1].fetch_add(1, std::memory_order_acq_rel);
        while (phase_done_[1].load(std::memory_order_acquire) < nw) cpu_pause();

        while (true) {
            const int u = phase_next_[2].fetch_add(1, std::memory_order_relaxed);
            if (u >= u1b_total) break;
            const auto& pu = p1b_units_[u];
            const int j = pu.task_idx;
            const int blk = pu.blk;
            const auto& Tsk = tasks_[j];
            const int M = Tsk.M;
            const int inter = task_inter_[j];
            const int BI = inter >> 7;
            const size_t XI = static_cast<size_t>(inter) * 2;
            Exl3Linear w1, w3, w2;
            Tsk.lw->expert_layout.build_views(Tsk.lw->expert_host_ptrs[Tsk.expert_id], w1, w3, w2);
            const float lim = batch_swiglu_limit_;
            const float* g_mat = yg_.data() + task_gu_off_[j];
            const float* u_mat = yu_.data() + task_gu_off_[j];
            for (int i = 0; i < M; ++i) {
                const float* g = g_mat + static_cast<size_t>(i) * inter + blk * 128;
                const float* up = u_mat + static_cast<size_t>(i) * inter + blk * 128;
                alignas(32) float a[128], xt[128];
                for (int r = 0; r < 128; ++r) {
                    const float gv = std::min(g[r], lim);
                    const float uv = std::max(-lim, std::min(lim, up[r]));
                    const float sv = gv / (1.0f + std::exp(-gv));
                    a[r] = round_fp16_fast(sv * uv);
                }
                prep_block_dispatch_f32(a, w2.suh + blk * 128, xt);
                float* xp = xd_.data() + task_xd_off_[j] + static_cast<size_t>(i) * XI;
                float sum = 0.0f;
                for (int r = 0; r < 128; ++r) sum += xt[r];
                for (int tt = 0; tt < 8; ++tt) permute_rows16(xt + tt * 16, xp + (static_cast<size_t>(blk) * 8 + tt) * 32);
                sd_[task_sd_off_[j] + static_cast<size_t>(i) * BI + blk] = sum;
            }
        }
    }
    phase_done_[2].fetch_add(1, std::memory_order_acq_rel);
    while (phase_done_[2].load(std::memory_order_acquire) < nw) cpu_pause();

    // V9-11: Fused Phase 3 + Phase 4 over BH = 40 independent 128-col output blocks:
    // Each worker claims column block `blk`, runs w2(blk) + out WHT128 in L1D stack scratch across j=0..n_tasks-1,
    // and accumulates directly into batch_y_out_f32_ (0 yd_ buffer traffic, 0 phase_done_[3] barrier, 0-ULP deterministic!).
    while (true) {
        const int blk = phase_next_[4].fetch_add(1, std::memory_order_relaxed);
        if (blk >= BH) break;
        const size_t col0 = static_cast<size_t>(blk) * 128;
        if (!batch_accumulate_) {
            for (int t = 0; t < batch_T_; ++t) {
                std::memset(batch_y_out_f32_ + static_cast<size_t>(t) * H + col0, 0, 128 * sizeof(float));
            }
        }
        alignas(32) float y[kMaxM * 128];
        for (int j = 0; j < n_tasks; ++j) {
            const auto& Tsk = tasks_[j];
            const int M = Tsk.M;
            const int inter = task_inter_[j];
            const int BI = inter >> 7;
            const size_t XI = static_cast<size_t>(inter) * 2;
            Exl3Linear w1, w3, w2;
            Tsk.lw->expert_layout.build_views(Tsk.lw->expert_host_ptrs[Tsk.expert_id], w1, w3, w2);

            const float* xpd[kMaxM];
            float sumd[kMaxM];
            for (int i = 0; i < M; ++i) {
                xpd[i] = xd_.data() + task_xd_off_[j] + static_cast<size_t>(i) * XI;
                float s = 0.0f;
                const float* sb = sd_.data() + task_sd_off_[j] + static_cast<size_t>(i) * BI;
                for (int b = 0; b < BI; ++b) s += sb[b];
                sumd[i] = s;
            }
            run_gemv_block(w2, blk, M, xpd, sumd, y);
            for (int i = 0; i < M; ++i) {
                float* yi = y + static_cast<size_t>(i) * 128;
                out_block_dispatch(yi, w2.svh + blk * 128);
                float* dst = batch_y_out_f32_ + static_cast<size_t>(Tsk.rows[i]) * H + col0;
                weighted_add_128(dst, yi, Tsk.wts[i]);
            }
        }
    }
}

void Dsv41CpuExl3Pool::dispatch_tp4_cold_shards(
    const Tp4ColdShardTask* tasks, int n_tasks,
    const half* h_x_f16, int T, int H, float swiglu_limit,
    float* h_y_out_f32,
    bool accumulate
) {
    if (in_flight_) wait_tp4_cold_shards();
    if (n_tasks <= 0 || T <= 0 || n_threads_ <= 0) {
        if (!accumulate && h_y_out_f32 && T > 0 && H > 0) {
            std::memset(h_y_out_f32, 0, static_cast<size_t>(T) * H * sizeof(float));
        }
        return;
    }

    tasks_.clear();
    task_slot_off_.clear();
    task_inter_.clear();
    task_gu_off_.clear();
    task_xd_off_.clear();
    task_sd_off_.clear();
    p1_units_.clear();
    p1b_units_.clear();

    size_t cur_slot = 0, cur_gu = 0, cur_xd = 0, cur_sd = 0;
    for (int i = 0; i < n_tasks; ++i) {
        const auto& t = tasks[i];
        if (!t.lw || t.expert_id < 0 || t.M <= 0 || t.M > kMaxM) continue;
        if (t.lw->expert_host_ptrs[t.expert_id] == nullptr) continue;
        const int inter = t.lw->expert_layout.inter_features;
        const int ti = static_cast<int>(tasks_.size());
        tasks_.push_back(t);
        task_slot_off_.push_back(cur_slot);
        task_inter_.push_back(inter);
        task_gu_off_.push_back(cur_gu);
        task_xd_off_.push_back(cur_xd);
        task_sd_off_.push_back(cur_sd);
        const int bi = inter >> 7;
        for (int b = 0; b < bi; ++b) {
            p1_units_.push_back({ti, b, 0});
            p1_units_.push_back({ti, b, 1});
            p1b_units_.push_back({ti, b, 0});
        }
        cur_slot += static_cast<size_t>(t.M);
        cur_gu   += static_cast<size_t>(t.M) * static_cast<size_t>(inter);
        cur_xd   += static_cast<size_t>(t.M) * static_cast<size_t>(inter) * 2;
        cur_sd   += static_cast<size_t>(t.M) * static_cast<size_t>(bi);
    }

    if (tasks_.empty()) {
        if (!accumulate && h_y_out_f32) {
            std::memset(h_y_out_f32, 0, static_cast<size_t>(T) * H * sizeof(float));
        }
        return;
    }

    n_slots_ = static_cast<int>(cur_slot);
    batch_T_ = T;
    batch_H_ = H;
    batch_swiglu_limit_ = swiglu_limit;
    batch_accumulate_ = accumulate;
    batch_x_f16_ = h_x_f16;
    batch_x_f32_ = nullptr;
    batch_y_out_f32_ = h_y_out_f32;

    auto grow = [](std::vector<float>& v, size_t n) { if (v.size() < n) v.resize(n); };
    grow(xg_, cur_slot * static_cast<size_t>(H) * 2);
    grow(xu_, cur_slot * static_cast<size_t>(H) * 2);
    grow(sg_, cur_slot);
    grow(su_, cur_slot);
    grow(yg_, cur_gu);
    grow(yu_, cur_gu);
    grow(xd_, cur_xd);
    grow(sd_, cur_sd);
    grow(yd_, cur_slot * static_cast<size_t>(H));

    for (int p = 0; p < 5; ++p) {
        phase_next_[p].store(0, std::memory_order_relaxed);
        phase_done_[p].store(0, std::memory_order_relaxed);
    }
    batch_done_.store(false, std::memory_order_release);
    in_flight_ = true;

    job_epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (sleepers_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(mu_);
        cv_.notify_all();
    }
}

void Dsv41CpuExl3Pool::wait_tp4_cold_shards() {
    if (!in_flight_) return;
    for (int sp = 0; sp < 80000 && !batch_done_.load(std::memory_order_acquire); ++sp) {
        cpu_pause();
    }
    if (!batch_done_.load(std::memory_order_acquire)) {
        std::unique_lock<std::mutex> lk(mu_);
        waiter_sleeping_.store(true, std::memory_order_seq_cst);
        done_cv_.wait(lk, [&] { return batch_done_.load(std::memory_order_acquire); });
        waiter_sleeping_.store(false, std::memory_order_relaxed);
    }
    in_flight_ = false;
}

void Dsv41CpuExl3Pool::run_cold_experts(
    const Dsv41DenseLayerWeights& lw,
    const float* x_f32, int T, int H, int /*inter*/, float swiglu_limit,
    const std::vector<int>& cold_experts,
    const std::vector<std::vector<int32_t>>& exp_rows,
    const std::vector<std::vector<float>>& exp_wts,
    float* y_out_f32
) {
    if (cold_experts.empty() || n_threads_ <= 0) return;
    if (in_flight_) wait_tp4_cold_shards();

    tasks_.clear();
    task_slot_off_.clear();
    task_inter_.clear();
    task_gu_off_.clear();
    task_xd_off_.clear();
    task_sd_off_.clear();
    p1_units_.clear();
    p1b_units_.clear();

    size_t cur_slot = 0, cur_gu = 0, cur_xd = 0, cur_sd = 0;
    const int inter = lw.expert_layout.inter_features;
    const int bi = inter >> 7;
    for (int e : cold_experts) {
        if (e < 0 || e >= static_cast<int>(exp_rows.size()) || lw.expert_host_ptrs[e] == nullptr) continue;
        const int M_all = static_cast<int>(exp_rows[e].size());
        for (int off = 0; off < M_all; off += kMaxM) {
            const int M = std::min(kMaxM, M_all - off);
            Tp4ColdShardTask t;
            t.lw = &lw;
            t.expert_id = e;
            t.M = M;
            for (int m = 0; m < M; ++m) {
                t.rows[m] = exp_rows[e][off + m];
                t.wts[m]  = exp_wts[e][off + m];
            }
            const int ti = static_cast<int>(tasks_.size());
            tasks_.push_back(t);
            task_slot_off_.push_back(cur_slot);
            task_inter_.push_back(inter);
            task_gu_off_.push_back(cur_gu);
            task_xd_off_.push_back(cur_xd);
            task_sd_off_.push_back(cur_sd);
            for (int b = 0; b < bi; ++b) {
                p1_units_.push_back({ti, b, 0});
                p1_units_.push_back({ti, b, 1});
                p1b_units_.push_back({ti, b, 0});
            }
            cur_slot += static_cast<size_t>(M);
            cur_gu   += static_cast<size_t>(M) * static_cast<size_t>(inter);
            cur_xd   += static_cast<size_t>(M) * static_cast<size_t>(inter) * 2;
            cur_sd   += static_cast<size_t>(M) * static_cast<size_t>(bi);
        }
    }
    if (tasks_.empty()) return;

    n_slots_ = static_cast<int>(cur_slot);
    batch_T_ = T;
    batch_H_ = H;
    batch_swiglu_limit_ = swiglu_limit;
    batch_accumulate_ = true;
    batch_x_f16_ = nullptr;
    batch_x_f32_ = x_f32;
    batch_y_out_f32_ = y_out_f32;

    auto grow = [](std::vector<float>& v, size_t n) { if (v.size() < n) v.resize(n); };
    grow(xg_, cur_slot * static_cast<size_t>(H) * 2);
    grow(xu_, cur_slot * static_cast<size_t>(H) * 2);
    grow(sg_, cur_slot);
    grow(su_, cur_slot);
    grow(yg_, cur_gu);
    grow(yu_, cur_gu);
    grow(xd_, cur_xd);
    grow(sd_, cur_sd);
    grow(yd_, cur_slot * static_cast<size_t>(H));

    for (int p = 0; p < 5; ++p) {
        phase_next_[p].store(0, std::memory_order_relaxed);
        phase_done_[p].store(0, std::memory_order_relaxed);
    }
    batch_done_.store(false, std::memory_order_release);
    in_flight_ = true;

    job_epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (sleepers_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(mu_);
        cv_.notify_all();
    }
    wait_tp4_cold_shards();
}

} // namespace dsv41
} // namespace hf
