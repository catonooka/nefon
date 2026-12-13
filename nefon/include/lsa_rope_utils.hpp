#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace hf {

// Pure C++20 IEEE-754 FP16 <-> FP32 conversion (no CUDA headers required; CPU-testable).
inline float lsa_f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            // Subnormal
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline uint16_t lsa_f32_to_f16(float x) noexcept {
    uint32_t f;
    std::memcpy(&f, &x, sizeof(f));
    const uint32_t sign = (f >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        if (exp == 128 + 15 && mant != 0) {
            return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    // Round to nearest-even
    const uint32_t round_bit = 0x00001000u;
    mant += round_bit;
    if (mant & 0x00800000u) {
        mant = 0;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

// Exact NEOX partial RoPE forward (inverse=false) or inverse (inverse=true) in-place on FP32 vector.
// Matches qsa_paged_int8.cu:
//   Forward:  v'[p] = v[p]*cos(a) - v[p+H]*sin(a),  v'[p+H] = v[p+H]*cos(a) + v[p]*sin(a)
//   Inverse:  v[p]  = v'[p]*cos(a) + v'[p+H]*sin(a), v[p+H] = v'[p+H]*cos(a) - v'[p]*sin(a)
// Dims [rope_dim .. dim-1] are pure NoPE and untouched.
inline void apply_neox_rope_f32_inplace(
    float* vec,
    int dim,
    int rope_dim,
    float pos,
    float theta,
    bool inverse
) noexcept {
    if (pos == 0.0f || rope_dim <= 0 || rope_dim > dim) return;
    const int half_r = rope_dim / 2;
    const double d_theta = static_cast<double>(theta);
    const double d_pos = static_cast<double>(pos);
    for (int pair = 0; pair < half_r; ++pair) {
        const double inv_freq = std::pow(d_theta, -2.0 * static_cast<double>(pair) / static_cast<double>(rope_dim));
        const double ang = d_pos * inv_freq;
        const float cs = static_cast<float>(std::cos(ang));
        const float sn = static_cast<float>(std::sin(ang));
        const float x0 = vec[pair];
        const float x1 = vec[pair + half_r];
        if (!inverse) {
            vec[pair]          = x0 * cs - x1 * sn;
            vec[pair + half_r] = x1 * cs + x0 * sn;
        } else {
            vec[pair]          = x0 * cs + x1 * sn;
            vec[pair + half_r] = x1 * cs - x0 * sn;
        }
    }
}

// Un-rotate QSA indexer pooled block keys `[num_layers, num_blks, 128]` FP16 in-place.
// Each block `b` was rotated at `start_pos = (start_blk_id + b) * 4` with partial RoPE (first 64 dims, theta=1e7).
inline void unrotate_qsa_idx_pool_f16(
    uint16_t* pool_f16,
    int num_layers,
    int num_blks,
    int start_blk_id = 0,
    int head_dim = 128,
    int rope_dim = 64,
    float theta = 10000000.0f
) noexcept {
    const int half_r = rope_dim / 2;
    float inv_freqs[64];
    for (int pair = 0; pair < half_r; ++pair) {
        inv_freqs[pair] = static_cast<float>(
            std::pow(static_cast<double>(theta), -2.0 * static_cast<double>(pair) / static_cast<double>(rope_dim))
        );
    }
    for (int b = 0; b < num_blks; ++b) {
        const double pos = static_cast<double>((start_blk_id + b) * 4);
        if (pos == 0.0) continue;
        float cs_arr[64], sn_arr[64];
        for (int pair = 0; pair < half_r; ++pair) {
            const double ang = pos * static_cast<double>(inv_freqs[pair]);
            cs_arr[pair] = static_cast<float>(std::cos(ang));
            sn_arr[pair] = static_cast<float>(std::sin(ang));
        }
        for (int l = 0; l < num_layers; ++l) {
            uint16_t* row = pool_f16 + (static_cast<size_t>(l) * num_blks + b) * head_dim;
            for (int pair = 0; pair < half_r; ++pair) {
                const float x0 = lsa_f16_to_f32(row[pair]);
                const float x1 = lsa_f16_to_f32(row[pair + half_r]);
                row[pair]          = lsa_f32_to_f16(x0 * cs_arr[pair] + x1 * sn_arr[pair]);
                row[pair + half_r] = lsa_f32_to_f16(x1 * cs_arr[pair] - x0 * sn_arr[pair]);
            }
        }
    }
}

} // namespace hf
