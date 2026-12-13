#include "lsa_rope_utils.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace hf;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

int main() {
    // 1. FP32 forward + inverse NEOX partial RoPE roundtrip across wide position range
    const float positions[] = {0.0f, 4.0f, 1024.0f, 100000.0f, 1000000.0f};
    constexpr int D = 128;
    constexpr int R = 64;
    constexpr float THETA = 10000000.0f;

    std::vector<float> orig(D);
    for (int d = 0; d < D; ++d) {
        orig[d] = std::sin(0.37f * float(d + 1)) * 1.5f;
    }

    for (float pos : positions) {
        std::vector<float> v = orig;
        apply_neox_rope_f32_inplace(v.data(), D, R, pos, THETA, /*inverse=*/false);
        // NoPE half [64..127] must be bit-identical
        for (int d = R; d < D; ++d) {
            check(v[d] == orig[d], "NoPE dims must not change under partial RoPE");
        }
        apply_neox_rope_f32_inplace(v.data(), D, R, pos, THETA, /*inverse=*/true);
        float max_err = 0.0f;
        for (int d = 0; d < D; ++d) {
            max_err = std::fmax(max_err, std::fabs(v[d] - orig[d]));
        }
        check(max_err < 1e-5f, "FP32 RoPE roundtrip error exceeded 1e-5");
    }

    // 2. FP16 pool un-rotation roundtrip across 10 QSA layers x 32 blocks
    constexpr int L = 10;
    constexpr int B = 32;
    std::vector<uint16_t> pool(L * B * D);
    std::vector<float> ref(L * B * D);
    for (int l = 0; l < L; ++l) {
        for (int b = 0; b < B; ++b) {
            std::vector<float> row(D);
            for (int d = 0; d < D; ++d) {
                row[d] = std::cos(0.19f * float(l * 13 + b * 7 + d + 1));
                ref[(l * B + b) * D + d] = row[d];
            }
            apply_neox_rope_f32_inplace(row.data(), D, R, float((100 + b) * 4), THETA, /*inverse=*/false);
            for (int d = 0; d < D; ++d) {
                pool[(l * B + b) * D + d] = lsa_f32_to_f16(row[d]);
            }
        }
    }

    unrotate_qsa_idx_pool_f16(pool.data(), L, B, /*start_blk_id=*/100);
    float max_f16_err = 0.0f;
    for (size_t i = 0; i < pool.size(); ++i) {
        max_f16_err = std::fmax(max_f16_err, std::fabs(lsa_f16_to_f32(pool[i]) - ref[i]));
    }
    check(max_f16_err < 3e-3f, "FP16 pool un-rotation roundtrip error exceeded 3e-3");

    std::printf("PASS test_lsa_rope_utils (max_f16_err=%.6f)\n", max_f16_err);
    return 0;
}
