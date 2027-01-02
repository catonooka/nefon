#include "ggml_quants.cuh"
#include "arena_allocator.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace hf;
using namespace hf::ggml_q;

namespace {

constexpr int8_t kOracleMxfp4Values[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

float oracle_e8m0_to_fp32(uint8_t x) {
    const uint32_t bits = (x == 0) ? 0x00400000u : (static_cast<uint32_t>(x) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

float bf16_to_f32_host(__nv_bfloat16 v) {
    uint16_t raw = 0;
    std::memcpy(&raw, &v, sizeof(uint16_t));
    const uint32_t u = static_cast<uint32_t>(raw) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

void oracle_dequant_mxfp4_row(const uint8_t* row, float* out, int K) {
    const int nb = K / 32;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * 17;
        const float d = oracle_e8m0_to_fp32(blk[0]) * 0.5f;
        for (int j = 0; j < 16; ++j) {
            out[b * 32 + j]      = d * static_cast<float>(kOracleMxfp4Values[blk[1 + j] & 0x0Fu]);
            out[b * 32 + j + 16] = d * static_cast<float>(kOracleMxfp4Values[blk[1 + j] >> 4]);
        }
    }
}

void oracle_gemm_mxfp4_fp64(
    const uint8_t* W, const float* X, std::vector<double>& Y, int M, int N, int K)
{
    const size_t rb = row_bytes(uint32_t(GgmlType::MXFP4), K);
    Y.assign(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0);
    std::vector<float> w_row(static_cast<size_t>(K));
    for (int n = 0; n < N; ++n) {
        oracle_dequant_mxfp4_row(W + static_cast<size_t>(n) * rb, w_row.data(), K);
        for (int m = 0; m < M; ++m) {
            const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(K);
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(w_row[k]) * static_cast<double>(xm[k]);
            }
            Y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] = acc;
        }
    }
}

void fill_random_mxfp4(
    std::vector<uint8_t>& buf, int N, int K,
    int exp_lo, int exp_hi, std::mt19937& rng)
{
    const size_t rb = row_bytes(uint32_t(GgmlType::MXFP4), K);
    const int nb = K / 32;
    buf.resize(static_cast<size_t>(N) * rb);
    std::uniform_int_distribution<int> exp_dist(exp_lo, exp_hi);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (int r = 0; r < N; ++r) {
        uint8_t* row = buf.data() + static_cast<size_t>(r) * rb;
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = row + static_cast<size_t>(b) * 17;
            blk[0] = static_cast<uint8_t>(exp_dist(rng));
            for (int j = 0; j < 16; ++j) {
                blk[1 + j] = static_cast<uint8_t>(byte_dist(rng));
            }
        }
    }
}

bool test_1_1_e8m0_edge_cases() {
    const uint32_t type = uint32_t(GgmlType::MXFP4);
    if (ggml_type_block_size(type) != 32 || ggml_type_block_bytes(type) != 17 ||
        row_bytes(type, 32) != 17 || row_bytes(type, 768) != 408 || row_bytes(type, 4096) != 2176) {
        std::fprintf(stderr, "FAIL Test 1.1: unexpected MXFP4 block geometry\n");
        return false;
    }

    const uint8_t exponents[] = {0, 1, 126, 127, 128, 134};
    float max_abs_err = 0.0f;

    // Two blocks per exponent (K=64):
    //   block 0: low nibbles 0..15, high nibbles 15..0
    //   block 1: low nibbles 15..0, high nibbles 0..15 (ensures all 16 codes including -0 at code 8 in both halves)
    for (uint8_t e : exponents) {
        uint8_t raw[34] = {};
        raw[0] = e;
        raw[17] = e;
        for (int j = 0; j < 16; ++j) {
            raw[1 + j]      = static_cast<uint8_t>((j & 0x0F) | (((15 - j) & 0x0F) << 4));
            raw[17 + 1 + j] = static_cast<uint8_t>(((15 - j) & 0x0F) | ((j & 0x0F) << 4));
        }

        float ref[64] = {};
        float got[64] = {};
        oracle_dequant_mxfp4_row(raw, ref, 64);
        dequant_row_cpu(type, raw, got, 64);

        // Explicitly check hand-derived expected scale values for e = 0, 127, 128, 134
        const float expected_d = (e == 0)   ? (0x1p-127f * 0.5f) :
                                 (e == 127) ? (1.0f * 0.5f) :
                                 (e == 128) ? (2.0f * 0.5f) :
                                 (e == 134) ? (128.0f * 0.5f) :
                                              (oracle_e8m0_to_fp32(e) * 0.5f);

        for (int i = 0; i < 64; ++i) {
            const float err = std::fabs(got[i] - ref[i]);
            max_abs_err = std::max(max_abs_err, err);
            uint32_t bits_got = 0, bits_ref = 0;
            std::memcpy(&bits_got, &got[i], 4);
            std::memcpy(&bits_ref, &ref[i], 4);
            if (bits_got != bits_ref) {
                std::fprintf(stderr,
                    "FAIL Test 1.1: bit mismatch at e=%u idx=%d got=0x%08x (%.9g) ref=0x%08x (%.9g)\n",
                    unsigned(e), i, bits_got, got[i], bits_ref, ref[i]);
                return false;
            }
        }
        // Spot check code 1 (+1), code 7 (+12), code 8 (-0 -> 0.0f), code 15 (-12)
        if (got[1] != expected_d * 1.0f || got[7] != expected_d * 12.0f ||
            got[8] != 0.0f || got[15] != expected_d * -12.0f ||
            got[16 + 7] != 0.0f /* code 8 in high nibble */) {
            std::fprintf(stderr, "FAIL Test 1.1: hand-checked nibble mismatch at e=%u\n", unsigned(e));
            return false;
        }
    }

    // Also verify GPU dot_group32<MXFP4> preserves e=0 subnormal and e=127/128/134 exactness via one-hot GEMV
    {
        uint8_t raw[17] = {};
        raw[0] = 0; // subnormal 2^-127 * 0.5 = 2^-128
        for (int j = 0; j < 16; ++j) {
            raw[1 + j] = static_cast<uint8_t>((j & 0x0F) | (((15 - j) & 0x0F) << 4));
        }
        float ref[32] = {};
        oracle_dequant_mxfp4_row(raw, ref, 32);

        void* d_w = nullptr;
        float* d_x = nullptr;
        float* d_y = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&d_w, 17));
        HF_CUDA_CHECK(cudaMalloc(&d_x, 32 * sizeof(float)));
        HF_CUDA_CHECK(cudaMalloc(&d_y, sizeof(float)));
        HF_CUDA_CHECK(cudaMemcpy(d_w, raw, 17, cudaMemcpyHostToDevice));

        for (int pos : {0, 1, 7, 8, 15, 16, 23, 31}) {
            float hx[32] = {};
            hx[pos] = 1.0f;
            HF_CUDA_CHECK(cudaMemcpy(d_x, hx, 32 * sizeof(float), cudaMemcpyHostToDevice));
            launch_ggml_gemv_f32(type, d_w, d_x, d_y, 1, 32, nullptr);
            HF_CUDA_CHECK(cudaDeviceSynchronize());
            float hy = 0.0f;
            HF_CUDA_CHECK(cudaMemcpy(&hy, d_y, sizeof(float), cudaMemcpyDeviceToHost));
            const float err = std::fabs(hy - ref[pos]);
            max_abs_err = std::max(max_abs_err, err);
            if (hy != ref[pos]) {
                std::fprintf(stderr,
                    "FAIL Test 1.1: GPU subnormal GEMV mismatch at e=0 pos=%d got=%.9g ref=%.9g\n",
                    pos, hy, ref[pos]);
                (void)cudaFree(d_w); (void)cudaFree(d_x); (void)cudaFree(d_y);
                return false;
            }
        }
        (void)cudaFree(d_w);
        (void)cudaFree(d_x);
        (void)cudaFree(d_y);
    }

    std::printf("[Test 1.1 e8m0_edge_cases] PASS (max_abs_err=%.2e)\n", max_abs_err);
    return max_abs_err == 0.0f;
}

bool run_shape_1_2(int N, int K, cublasHandle_t cublas, std::mt19937& rng) {
    const uint32_t type = uint32_t(GgmlType::MXFP4);
    const size_t rb = row_bytes(type, K);
    std::vector<uint8_t> h_w;
    // Realistic neural network scale exponents: d in [2^-12, 2^-8], |w| <= 0.046875
    fill_random_mxfp4(h_w, N, K, 116, 120, rng);

    // 1. CPU dequant_row_cpu vs scalar oracle (exact 0.0f)
    std::vector<float> cpu_deq(static_cast<size_t>(N) * static_cast<size_t>(K));
    std::vector<float> ref_deq(static_cast<size_t>(K));
    float max_cpu_deq_err = 0.0f;
    for (int r = 0; r < N; ++r) {
        const uint8_t* row = h_w.data() + static_cast<size_t>(r) * rb;
        float* dst = cpu_deq.data() + static_cast<size_t>(r) * static_cast<size_t>(K);
        dequant_row_cpu(type, row, dst, K);
        oracle_dequant_mxfp4_row(row, ref_deq.data(), K);
        for (int k = 0; k < K; ++k) {
            max_cpu_deq_err = std::max(max_cpu_deq_err, std::fabs(dst[k] - ref_deq[k]));
        }
    }
    if (max_cpu_deq_err != 0.0f) {
        std::fprintf(stderr, "FAIL Test 1.2 [%d,%d]: dequant_row_cpu err=%.3e\n", N, K, max_cpu_deq_err);
        return false;
    }

    void* d_w = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
    HF_CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));

    // 2. GPU launch_ggml_dequant_bf16 vs CPU dequant (<= 1e-2)
    // Peak VRAM here for [768, 4096]: 1.59 MiB (d_w) + 6.00 MiB (d_w_bf16) = 7.59 MiB <= 8 MiB
    float max_bf16_deq_err = 0.0f;
    {
        __nv_bfloat16* d_w_bf16 = nullptr;
        const size_t total_elems = static_cast<size_t>(N) * static_cast<size_t>(K);
        HF_CUDA_CHECK(cudaMalloc(&d_w_bf16, total_elems * sizeof(__nv_bfloat16)));
        launch_ggml_dequant_bf16(type, d_w, d_w_bf16, N, K, nullptr);
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> h_w_bf16(total_elems);
        HF_CUDA_CHECK(cudaMemcpy(h_w_bf16.data(), d_w_bf16,
                                 total_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaFree(d_w_bf16));

        for (size_t i = 0; i < total_elems; ++i) {
            const float gv = bf16_to_f32_host(h_w_bf16[i]);
            max_bf16_deq_err = std::max(max_bf16_deq_err, std::fabs(gv - cpu_deq[i]));
        }
        if (max_bf16_deq_err > 1e-2f || std::isnan(max_bf16_deq_err)) {
            std::fprintf(stderr, "FAIL Test 1.2 [%d,%d]: dequant_bf16 err=%.3e > 1e-2\n",
                         N, K, max_bf16_deq_err);
            (void)cudaFree(d_w);
            return false;
        }
    }

    // 3. GPU launch_ggml_gemv_f32 vs FP64 CPU golden dot product (<= 1e-4)
    // 4. GPU launch_ggml_linear M=7 (direct-quant small-M) and M=9 (cuBLAS BF16 tiled) vs FP64 oracle (<= 2e-2)
    constexpr int M_MAX = 9;
    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);
    std::vector<float> h_x(static_cast<size_t>(M_MAX) * static_cast<size_t>(K));
    for (float& v : h_x) v = x_dist(rng);

    std::vector<double> ref_y;
    oracle_gemm_mxfp4_fp64(h_w.data(), h_x.data(), ref_y, M_MAX, N, K);

    float* d_x = nullptr;
    float* d_y = nullptr;
    __nv_bfloat16* d_x_bf16 = nullptr;
    __nv_bfloat16* d_w_tile_bf16 = nullptr;
    __nv_bfloat16* d_y_bf16 = nullptr;
    const int tile_n = std::min(N, 128);
    const size_t w_tile_elems = static_cast<size_t>(tile_n) * static_cast<size_t>(K); // <= 1.0 MiB

    HF_CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_y, static_cast<size_t>(M_MAX) * static_cast<size_t>(N) * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_x_bf16, h_x.size() * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&d_w_tile_bf16, w_tile_elems * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&d_y_bf16, static_cast<size_t>(M_MAX) * static_cast<size_t>(tile_n) * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    // M=1 GEMV
    launch_ggml_gemv_f32(type, d_w, d_x, d_y, N, K, nullptr);
    HF_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_y_gemv(static_cast<size_t>(N));
    HF_CUDA_CHECK(cudaMemcpy(h_y_gemv.data(), d_y, static_cast<size_t>(N) * sizeof(float), cudaMemcpyDeviceToHost));
    float max_gemv_err = 0.0f;
    for (int n = 0; n < N; ++n) {
        max_gemv_err = std::max(max_gemv_err, static_cast<float>(std::fabs(static_cast<double>(h_y_gemv[n]) - ref_y[n])));
    }

    // M=7 linear
    constexpr int M7 = 7;
    launch_ggml_linear(type, d_w, d_x, d_y, M7, N, K, d_x_bf16, d_w_tile_bf16, w_tile_elems, d_y_bf16, cublas, nullptr);
    HF_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_y_m7(static_cast<size_t>(M7) * static_cast<size_t>(N));
    HF_CUDA_CHECK(cudaMemcpy(h_y_m7.data(), d_y, h_y_m7.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float max_m7_err = 0.0f;
    for (size_t i = 0; i < h_y_m7.size(); ++i) {
        max_m7_err = std::max(max_m7_err, static_cast<float>(std::fabs(static_cast<double>(h_y_m7[i]) - ref_y[i])));
    }

    // M=9 linear (exercises BF16 cuBLAS tiled path)
    launch_ggml_linear(type, d_w, d_x, d_y, M_MAX, N, K, d_x_bf16, d_w_tile_bf16, w_tile_elems, d_y_bf16, cublas, nullptr);
    HF_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_y_m9(static_cast<size_t>(M_MAX) * static_cast<size_t>(N));
    HF_CUDA_CHECK(cudaMemcpy(h_y_m9.data(), d_y, h_y_m9.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float max_m9_err = 0.0f;
    for (size_t i = 0; i < h_y_m9.size(); ++i) {
        max_m9_err = std::max(max_m9_err, static_cast<float>(std::fabs(static_cast<double>(h_y_m9[i]) - ref_y[i])));
    }

    (void)cudaFree(d_w);
    (void)cudaFree(d_x);
    (void)cudaFree(d_y);
    (void)cudaFree(d_x_bf16);
    (void)cudaFree(d_w_tile_bf16);
    (void)cudaFree(d_y_bf16);

    std::printf("[Test 1.2 dequant_and_gemv %dx%d] cpu_deq=%.2e bf16_deq=%.2e gemv=%.2e lin_M7=%.2e lin_M9=%.2e\n",
                N, K, max_cpu_deq_err, max_bf16_deq_err, max_gemv_err, max_m7_err, max_m9_err);

    if (max_gemv_err > 1e-4f || std::isnan(max_gemv_err)) {
        std::fprintf(stderr, "FAIL Test 1.2 [%d,%d]: gemv err=%.3e > 1e-4\n", N, K, max_gemv_err);
        return false;
    }
    if (max_m7_err > 2e-2f || std::isnan(max_m7_err)) {
        std::fprintf(stderr, "FAIL Test 1.2 [%d,%d]: linear M=7 err=%.3e > 2e-2\n", N, K, max_m7_err);
        return false;
    }
    if (max_m9_err > 2e-2f || std::isnan(max_m9_err)) {
        std::fprintf(stderr, "FAIL Test 1.2 [%d,%d]: linear M=9 err=%.3e > 2e-2\n", N, K, max_m9_err);
        return false;
    }
    return true;
}

bool test_1_2_dequant_and_gemv_cpu_vs_gpu(cublasHandle_t cublas) {
    std::mt19937 rng(12345);
    return run_shape_1_2(256, 768, cublas, rng) &&
           run_shape_1_2(768, 4096, cublas, rng);
}

double oracle_relu_clamp16_sqr(double z) {
    const double c = 16.0 * std::tanh(z * 0.0625);
    const double r = (c > 0.0) ? c : 0.0;
    return r * r;
}

void craft_sign_aligned_mxfp4_row(
    uint8_t* row_dst, const float* x, int D, uint8_t exp_byte, bool same_sign)
{
    const int nb = D / 32;
    for (int b = 0; b < nb; ++b) {
        uint8_t* blk = row_dst + static_cast<size_t>(b) * 17;
        blk[0] = exp_byte;
        for (int j = 0; j < 16; ++j) {
            const float x_lo = x[b * 32 + j];
            const float x_hi = x[b * 32 + j + 16];
            // code 7 -> +12, code 15 -> -12
            const uint8_t n_lo = ((x_lo >= 0.0f) == same_sign) ? 7u : 15u;
            const uint8_t n_hi = ((x_hi >= 0.0f) == same_sign) ? 7u : 15u;
            blk[1 + j] = static_cast<uint8_t>(n_lo | (n_hi << 4));
        }
    }
}

void oracle_moe_expert_relu2_fp64(
    const uint8_t* up_w, const uint8_t* down_w,
    const float* x, std::vector<double>& inter_out, std::vector<double>& y_accum,
    double weight, int D, int FF)
{
    const uint32_t type = uint32_t(GgmlType::MXFP4);
    const size_t up_rb = row_bytes(type, D);
    const size_t dn_rb = row_bytes(type, FF);
    inter_out.resize(static_cast<size_t>(FF));
    std::vector<float> w_up(static_cast<size_t>(D));
    for (int r = 0; r < FF; ++r) {
        oracle_dequant_mxfp4_row(up_w + static_cast<size_t>(r) * up_rb, w_up.data(), D);
        double dot = 0.0;
        for (int d = 0; d < D; ++d) dot += static_cast<double>(w_up[d]) * static_cast<double>(x[d]);
        inter_out[r] = oracle_relu_clamp16_sqr(dot);
    }
    std::vector<float> w_dn(static_cast<size_t>(FF));
    for (int d = 0; d < D; ++d) {
        oracle_dequant_mxfp4_row(down_w + static_cast<size_t>(d) * dn_rb, w_dn.data(), FF);
        double dot = 0.0;
        for (int r = 0; r < FF; ++r) dot += static_cast<double>(w_dn[r]) * inter_out[r];
        y_accum[d] += weight * dot;
    }
}

bool test_1_3_moe_relu2_m1_and_multi_m(cublasHandle_t cublas) {
    const uint32_t type = uint32_t(GgmlType::MXFP4);
    constexpr int D = 768;
    constexpr int FF = 512;
    constexpr int K_active = 10;
    const size_t up_rb = row_bytes(type, D);

    std::mt19937 rng(67890);
    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);

    std::vector<float> h_x(D);
    for (float& v : h_x) v = x_dist(rng);

    std::vector<std::vector<uint8_t>> h_up(K_active), h_down(K_active);
    std::vector<float> h_weights(K_active);
    std::vector<void*> d_up_vec(K_active, nullptr), d_down_vec(K_active, nullptr);

    for (int e = 0; e < K_active; ++e) {
        // up: |w| <= 0.1875; down: |w| <= 0.0117 (well-scaled for BF16 cuBLAS tolerance <= 2e-2)
        fill_random_mxfp4(h_up[e], FF, D, 119, 122, rng);
        fill_random_mxfp4(h_down[e], D, FF, 114, 118, rng);
        h_weights[e] = 0.15f + 0.04f * static_cast<float>(e);
    }

    // Craft 3 sentinel rows in expert 0's `up` matrix to exercise all 3 regimes of ReluClamp(16)^2:
    //   row 0: strong positive (z > 100 -> saturates to 16^2 = 256.0)
    //   row 1: strong negative (z < -100 -> ReLU zeroes to 0.0)
    //   row 2: intermediate positive (z ~ 18 -> 16*tanh(18/16)^2 ~ 168, distinct from both z^2 and 256)
    craft_sign_aligned_mxfp4_row(h_up[0].data() + 0 * up_rb, h_x.data(), D, 123, true);
    craft_sign_aligned_mxfp4_row(h_up[0].data() + 1 * up_rb, h_x.data(), D, 123, false);
    craft_sign_aligned_mxfp4_row(h_up[0].data() + 2 * up_rb, h_x.data(), D, 120, true);

    for (int e = 0; e < K_active; ++e) {
        HF_CUDA_CHECK(cudaMalloc(&d_up_vec[e], h_up[e].size()));
        HF_CUDA_CHECK(cudaMalloc(&d_down_vec[e], h_down[e].size()));
        HF_CUDA_CHECK(cudaMemcpy(d_up_vec[e], h_up[e].data(), h_up[e].size(), cudaMemcpyHostToDevice));
        HF_CUDA_CHECK(cudaMemcpy(d_down_vec[e], h_down[e].data(), h_down[e].size(), cudaMemcpyHostToDevice));
    }

    // FP64 CPU oracle for M=1 across all 10 experts
    std::vector<double> ref_inter_all(static_cast<size_t>(K_active) * FF, 0.0);
    std::vector<double> ref_y_m1(D, 0.0);
    for (int e = 0; e < K_active; ++e) {
        std::vector<double> inter_e;
        oracle_moe_expert_relu2_fp64(
            h_up[e].data(), h_down[e].data(), h_x.data(), inter_e, ref_y_m1,
            static_cast<double>(h_weights[e]), D, FF);
        for (int r = 0; r < FF; ++r) {
            ref_inter_all[static_cast<size_t>(e) * FF + r] = inter_e[r];
        }
    }

    void **d_up_ptrs = nullptr, **d_down_ptrs = nullptr;
    float *d_x = nullptr, *d_inter = nullptr, *d_weights = nullptr, *d_out = nullptr;
    int32_t* d_num_active = nullptr;

    HF_CUDA_CHECK(cudaMalloc(&d_up_ptrs, K_active * sizeof(void*)));
    HF_CUDA_CHECK(cudaMalloc(&d_down_ptrs, K_active * sizeof(void*)));
    HF_CUDA_CHECK(cudaMalloc(&d_x, D * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_inter, static_cast<size_t>(K_active) * FF * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_weights, K_active * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_out, D * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_num_active, sizeof(int32_t)));

    HF_CUDA_CHECK(cudaMemcpy(d_up_ptrs, d_up_vec.data(), K_active * sizeof(void*), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_down_ptrs, d_down_vec.data(), K_active * sizeof(void*), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_weights, h_weights.data(), K_active * sizeof(float), cudaMemcpyHostToDevice));

    bool ok = true;

    // 1. M=1 single-pass (K_active=10, accum_into_out=false, d_num_active=nullptr)
    launch_ggml_moe_up_relu2_m1(type, d_up_ptrs, d_x, d_inter, K_active, FF, D, nullptr);
    launch_ggml_moe_down_weighted_m1(type, d_down_ptrs, d_inter, d_weights, d_out, K_active, D, FF, false, nullptr);
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_inter(static_cast<size_t>(K_active) * FF);
    std::vector<float> h_y_single(D);
    HF_CUDA_CHECK(cudaMemcpy(h_inter.data(), d_inter, h_inter.size() * sizeof(float), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_y_single.data(), d_out, D * sizeof(float), cudaMemcpyDeviceToHost));

    // Verify all 3 ReluClamp(16)^2 regimes were hit
    if (!(h_inter[0] > 255.9f && h_inter[0] <= 256.001f &&
          h_inter[1] == 0.0f &&
          h_inter[2] > 100.0f && h_inter[2] < 240.0f)) {
        std::fprintf(stderr, "FAIL Test 1.3: sentinel ReluClamp(16)^2 regimes unexpected: r0=%.4f r1=%.4f r2=%.4f\n",
                     h_inter[0], h_inter[1], h_inter[2]);
        ok = false;
    }

    float max_inter_err = 0.0f;
    for (size_t i = 0; i < h_inter.size(); ++i) {
        max_inter_err = std::max(max_inter_err,
            static_cast<float>(std::fabs(static_cast<double>(h_inter[i]) - ref_inter_all[i])));
    }
    float max_m1_single_err = 0.0f;
    for (int d = 0; d < D; ++d) {
        max_m1_single_err = std::max(max_m1_single_err,
            static_cast<float>(std::fabs(static_cast<double>(h_y_single[d]) - ref_y_m1[d])));
    }

    // 2. M=1 Hit + Miss split accumulation with d_num_active (6 hits accum=false + 4 misses accum=true)
    constexpr int N_HIT = 6;
    constexpr int N_MISS = K_active - N_HIT;
    // Sentinel fill d_inter to verify e >= *d_num_active is NOT overwritten on early-exit
    std::vector<float> sentinel(static_cast<size_t>(K_active) * FF, -999.0f);
    HF_CUDA_CHECK(cudaMemcpy(d_inter, sentinel.data(), sentinel.size() * sizeof(float), cudaMemcpyHostToDevice));
    // Pre-fill d_out with garbage to ensure accum_into_out=false overwrites cleanly
    std::vector<float> garbage(D, 12345.0f);
    HF_CUDA_CHECK(cudaMemcpy(d_out, garbage.data(), D * sizeof(float), cudaMemcpyHostToDevice));

    int32_t n_act_host = N_HIT;
    HF_CUDA_CHECK(cudaMemcpy(d_num_active, &n_act_host, sizeof(int32_t), cudaMemcpyHostToDevice));
    launch_ggml_moe_up_relu2_m1(type, d_up_ptrs, d_x, d_inter, K_active, FF, D, nullptr, d_num_active);
    launch_ggml_moe_down_weighted_m1(type, d_down_ptrs, d_inter, d_weights, d_out, K_active, D, FF, false, nullptr, d_num_active);
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    // Confirm early-exit did not touch slots [N_HIT .. K_active-1]
    HF_CUDA_CHECK(cudaMemcpy(h_inter.data(), d_inter, h_inter.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int e = N_HIT; e < K_active; ++e) {
        for (int r = 0; r < FF; ++r) {
            if (h_inter[static_cast<size_t>(e) * FF + r] != -999.0f) {
                std::fprintf(stderr, "FAIL Test 1.3: d_num_active early-exit violated at e=%d r=%d\n", e, r);
                ok = false;
                break;
            }
        }
    }

    // Pass 2: misses (experts N_HIT .. K_active-1) with accum_into_out = true
    n_act_host = N_MISS;
    HF_CUDA_CHECK(cudaMemcpy(d_num_active, &n_act_host, sizeof(int32_t), cudaMemcpyHostToDevice));
    launch_ggml_moe_up_relu2_m1(type, d_up_ptrs + N_HIT, d_x, d_inter, K_active, FF, D, nullptr, d_num_active);
    launch_ggml_moe_down_weighted_m1(type, d_down_ptrs + N_HIT, d_inter, d_weights + N_HIT, d_out,
                                     K_active, D, FF, true, nullptr, d_num_active);
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_y_split(D);
    HF_CUDA_CHECK(cudaMemcpy(h_y_split.data(), d_out, D * sizeof(float), cudaMemcpyDeviceToHost));
    float max_m1_split_err = 0.0f;
    float max_split_vs_single = 0.0f;
    for (int d = 0; d < D; ++d) {
        max_m1_split_err = std::max(max_m1_split_err,
            static_cast<float>(std::fabs(static_cast<double>(h_y_split[d]) - ref_y_m1[d])));
        max_split_vs_single = std::max(max_split_vs_single, std::fabs(h_y_split[d] - h_y_single[d]));
    }

    // 3. d_num_active == 0 edge cases: accum=true leaves d_out untouched, accum=false zeroes d_out
    n_act_host = 0;
    HF_CUDA_CHECK(cudaMemcpy(d_num_active, &n_act_host, sizeof(int32_t), cudaMemcpyHostToDevice));
    launch_ggml_moe_down_weighted_m1(type, d_down_ptrs, d_inter, d_weights, d_out,
                                     K_active, D, FF, true, nullptr, d_num_active);
    HF_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_y_zero_accum(D);
    HF_CUDA_CHECK(cudaMemcpy(h_y_zero_accum.data(), d_out, D * sizeof(float), cudaMemcpyDeviceToHost));
    for (int d = 0; d < D; ++d) {
        if (h_y_zero_accum[d] != h_y_split[d]) {
            std::fprintf(stderr, "FAIL Test 1.3: d_num_active=0 accum=true modified d_out[%d]\n", d);
            ok = false;
            break;
        }
    }
    launch_ggml_moe_down_weighted_m1(type, d_down_ptrs, d_inter, d_weights, d_out,
                                     K_active, D, FF, false, nullptr, d_num_active);
    HF_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_y_zero_clear(D);
    HF_CUDA_CHECK(cudaMemcpy(h_y_zero_clear.data(), d_out, D * sizeof(float), cudaMemcpyDeviceToHost));
    for (int d = 0; d < D; ++d) {
        if (h_y_zero_clear[d] != 0.0f) {
            std::fprintf(stderr, "FAIL Test 1.3: d_num_active=0 accum=false did not zero d_out[%d]=%.6g\n",
                         d, h_y_zero_clear[d]);
            ok = false;
            break;
        }
    }

    // 4. Multi-M path: launch_ggml_moe_expert_multi_m_relu2 (M=9 BF16 cuBLAS + M=4 small-M direct-quant)
    constexpr int M_POOL = 13; // token 12 left untouched to verify scatter-add bounds
    constexpr int M9 = 9;
    constexpr int M4 = 4;
    std::vector<float> h_x_all(static_cast<size_t>(M_POOL) * D);
    for (float& v : h_x_all) v = x_dist(rng);
    // Copy h_x into token 0 so expert 0's sentinel rows are exercised on multi-M too
    std::memcpy(h_x_all.data(), h_x.data(), D * sizeof(float));

    const int32_t tok_idx_e0[M9] = {11, 2, 7, 0, 9, 4, 1, 8, 5};
    const float   tok_w_e0[M9]   = {0.22f, 0.31f, 0.14f, 0.27f, 0.19f, 0.35f, 0.12f, 0.25f, 0.18f};
    const int32_t tok_idx_e1[M9] = {5, 10, 0, 3, 7, 2, 11, 6, 4};
    const float   tok_w_e1[M9]   = {0.16f, 0.28f, 0.21f, 0.33f, 0.15f, 0.24f, 0.29f, 0.11f, 0.20f};
    const int32_t tok_idx_e2[M4] = {1, 3, 8, 10};
    const float   tok_w_e2[M4]   = {0.25f, 0.17f, 0.30f, 0.22f};

    std::vector<double> ref_out_all(static_cast<size_t>(M_POOL) * D, 0.0);
    auto accum_oracle_multi = [&](int e, const int32_t* tidx, const float* tw, int cnt) {
        for (int i = 0; i < cnt; ++i) {
            const int tok = tidx[i];
            std::vector<double> inter_tmp;
            std::vector<double> y_row(D, 0.0);
            oracle_moe_expert_relu2_fp64(
                h_up[e].data(), h_down[e].data(),
                h_x_all.data() + static_cast<size_t>(tok) * D,
                inter_tmp, y_row, static_cast<double>(tw[i]), D, FF);
            for (int d = 0; d < D; ++d) {
                ref_out_all[static_cast<size_t>(tok) * D + d] += y_row[d];
            }
        }
    };
    accum_oracle_multi(0, tok_idx_e0, tok_w_e0, M9);
    accum_oracle_multi(1, tok_idx_e1, tok_w_e1, M9);
    accum_oracle_multi(2, tok_idx_e2, tok_w_e2, M4);

    float *d_x_all = nullptr, *d_out_all = nullptr, *d_tok_w = nullptr, *d_f32_scratch = nullptr;
    int32_t* d_tok_idx = nullptr;
    __nv_bfloat16* d_bf16_scratch = nullptr;
    const size_t bf16_scratch_elems = static_cast<size_t>(M9) * D + static_cast<size_t>(M9) * FF + static_cast<size_t>(D) * FF;
    const size_t f32_scratch_elems  = static_cast<size_t>(M9) * FF + static_cast<size_t>(M9) * D;

    HF_CUDA_CHECK(cudaMalloc(&d_x_all, h_x_all.size() * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_out_all, h_x_all.size() * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_tok_idx, M9 * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_tok_w, M9 * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_bf16_scratch, bf16_scratch_elems * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&d_f32_scratch, f32_scratch_elems * sizeof(float)));

    HF_CUDA_CHECK(cudaMemcpy(d_x_all, h_x_all.data(), h_x_all.size() * sizeof(float), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemset(d_out_all, 0, h_x_all.size() * sizeof(float)));

    // Expert 0 (M=9 -> BF16 cuBLAS path)
    HF_CUDA_CHECK(cudaMemcpy(d_tok_idx, tok_idx_e0, M9 * sizeof(int32_t), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_tok_w, tok_w_e0, M9 * sizeof(float), cudaMemcpyHostToDevice));
    launch_ggml_moe_expert_multi_m_relu2(
        type, d_up_vec[0], type, d_down_vec[0],
        d_x_all, d_out_all, d_tok_idx, d_tok_w,
        M9, D, FF, d_bf16_scratch, d_f32_scratch, cublas, nullptr);

    // Expert 1 (M=9 -> BF16 cuBLAS path, accumulating into overlapping token rows)
    HF_CUDA_CHECK(cudaMemcpy(d_tok_idx, tok_idx_e1, M9 * sizeof(int32_t), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_tok_w, tok_w_e1, M9 * sizeof(float), cudaMemcpyHostToDevice));
    launch_ggml_moe_expert_multi_m_relu2(
        type, d_up_vec[1], type, d_down_vec[1],
        d_x_all, d_out_all, d_tok_idx, d_tok_w,
        M9, D, FF, d_bf16_scratch, d_f32_scratch, cublas, nullptr);

    // Expert 2 (M=4 -> small-M direct-quant FP32 path, accumulating into overlapping token rows)
    HF_CUDA_CHECK(cudaMemcpy(d_tok_idx, tok_idx_e2, M4 * sizeof(int32_t), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_tok_w, tok_w_e2, M4 * sizeof(float), cudaMemcpyHostToDevice));
    launch_ggml_moe_expert_multi_m_relu2(
        type, d_up_vec[2], type, d_down_vec[2],
        d_x_all, d_out_all, d_tok_idx, d_tok_w,
        M4, D, FF, d_bf16_scratch, d_f32_scratch, cublas, nullptr);

    HF_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> h_out_all(h_x_all.size());
    HF_CUDA_CHECK(cudaMemcpy(h_out_all.data(), d_out_all, h_out_all.size() * sizeof(float), cudaMemcpyDeviceToHost));

    float max_multi_err = 0.0f;
    for (int m = 0; m < M_POOL; ++m) {
        for (int d = 0; d < D; ++d) {
            const size_t idx = static_cast<size_t>(m) * D + d;
            if (m == M_POOL - 1 && h_out_all[idx] != 0.0f) {
                std::fprintf(stderr, "FAIL Test 1.3: untouched token %d modified at d=%d (val=%.6g)\n",
                             m, d, h_out_all[idx]);
                ok = false;
            }
            max_multi_err = std::max(max_multi_err,
                static_cast<float>(std::fabs(static_cast<double>(h_out_all[idx]) - ref_out_all[idx])));
        }
    }

    // Standalone small-M (M=4) tight FP32 accuracy check (<= 5e-4)
    HF_CUDA_CHECK(cudaMemset(d_out_all, 0, h_x_all.size() * sizeof(float)));
    launch_ggml_moe_expert_multi_m_relu2(
        type, d_up_vec[2], type, d_down_vec[2],
        d_x_all, d_out_all, d_tok_idx, d_tok_w,
        M4, D, FF, d_bf16_scratch, d_f32_scratch, cublas, nullptr);
    HF_CUDA_CHECK(cudaDeviceSynchronize());
    HF_CUDA_CHECK(cudaMemcpy(h_out_all.data(), d_out_all, h_out_all.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<double> ref_m4(h_x_all.size(), 0.0);
    for (int i = 0; i < M4; ++i) {
        const int tok = tok_idx_e2[i];
        std::vector<double> inter_tmp;
        std::vector<double> y_row(D, 0.0);
        oracle_moe_expert_relu2_fp64(
            h_up[2].data(), h_down[2].data(),
            h_x_all.data() + static_cast<size_t>(tok) * D,
            inter_tmp, y_row, static_cast<double>(tok_w_e2[i]), D, FF);
        for (int d = 0; d < D; ++d) ref_m4[static_cast<size_t>(tok) * D + d] += y_row[d];
    }
    float max_m4_err = 0.0f;
    for (size_t i = 0; i < h_out_all.size(); ++i) {
        max_m4_err = std::max(max_m4_err,
            static_cast<float>(std::fabs(static_cast<double>(h_out_all[i]) - ref_m4[i])));
    }

    for (int e = 0; e < K_active; ++e) {
        (void)cudaFree(d_up_vec[e]);
        (void)cudaFree(d_down_vec[e]);
    }
    (void)cudaFree(d_up_ptrs);
    (void)cudaFree(d_down_ptrs);
    (void)cudaFree(d_x);
    (void)cudaFree(d_inter);
    (void)cudaFree(d_weights);
    (void)cudaFree(d_out);
    (void)cudaFree(d_num_active);
    (void)cudaFree(d_x_all);
    (void)cudaFree(d_out_all);
    (void)cudaFree(d_tok_idx);
    (void)cudaFree(d_tok_w);
    (void)cudaFree(d_bf16_scratch);
    (void)cudaFree(d_f32_scratch);

    std::printf("[Test 1.3 moe_relu2_m1_and_multi_m] inter=%.2e m1_single=%.2e m1_split=%.2e split_diff=%.2e multi_M9=%.2e multi_M4=%.2e\n",
                max_inter_err, max_m1_single_err, max_m1_split_err, max_split_vs_single, max_multi_err, max_m4_err);

    if (max_inter_err > 5e-4f || std::isnan(max_inter_err) ||
        max_m1_single_err > 5e-4f || std::isnan(max_m1_single_err) ||
        max_m1_split_err > 5e-4f || std::isnan(max_m1_split_err) ||
        max_split_vs_single > 1e-5f ||
        max_multi_err > 2e-2f || std::isnan(max_multi_err) ||
        max_m4_err > 5e-4f || std::isnan(max_m4_err)) {
        std::fprintf(stderr, "FAIL Test 1.3: error threshold exceeded\n");
        ok = false;
    }
    return ok;
}

} // namespace

int main() {
    cublasHandle_t cublas = nullptr;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "FAIL: cublasCreate failed\n");
        return 1;
    }

    bool ok = true;
    ok = test_1_1_e8m0_edge_cases() && ok;
    ok = test_1_2_dequant_and_gemv_cpu_vs_gpu(cublas) && ok;
    ok = test_1_3_moe_relu2_m1_and_multi_m(cublas) && ok;

    cublasDestroy(cublas);
    if (!ok) return 1;
    std::printf("[test_mxfp4_quants] ALL PASSED!\n");
    return 0;
}
