// GPU parity and edge-case tests for W3-7: Low-Rank HC-Mixer WHT-128 Rotated INT4 (g=32).
//
// Covered paths:
//   1. NEFON_HC_INT4=0 (*_i4 == nullptr) bit-exact parity vs baseline INT8 and FP16 paths.
//   2. quantize_hc_f16_to_rot_i4 edge cases: zero rows, impulse/outlier rows verifying
//      WHT-128 variance spreading beats unrotated INT4-g32, and strict [-7, +7] clamp.
//   3. Full launch_gated_residual_mix with down_i4/up_i4 across M=1, M=2, M=4, M=8, M=32
//      against FP16 reference (cosine > 0.995, finite, nonzero, exact out_post_f32).
//   4. has_inject=false (final_mixer mode) across M=1, M=4, M=32.
//
// Needs a CUDA/HIP GPU; does not load model weights.
// Exit code: 0 = all checks passed, 1 = at least one check failed.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "arena_allocator.cuh"
#include "kernel_contract.cuh"

using namespace hf;

namespace {

constexpr int kHidden = ModelConfig::HIDDEN_SIZE;  // 2048
constexpr int kHcMult = ModelConfig::HC_MULT;      // 4
constexpr int kHcFlat = ModelConfig::HC_FLAT_DIM;  // 8192
constexpr int kHcRank = ModelConfig::HC_RANK;      // 256

int g_pass = 0;
int g_fail = 0;

void check(bool condition, const char* label) {
    if (condition) {
        ++g_pass;
        std::printf("  [ok]   %s\n", label);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", label);
    }
}

template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;
    size_t count = 0;

    explicit DeviceBuffer(size_t n) : count(n) {
        if (n > 0) {
            HF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)));
        }
    }
    ~DeviceBuffer() {
        if (ptr != nullptr) (void)cudaFree(ptr);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void upload(const std::vector<T>& src) const {
        if (!src.empty()) {
            HF_CUDA_CHECK(cudaMemcpy(ptr, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
        }
    }
    void download(std::vector<T>& dst) const {
        if (!dst.empty()) {
            HF_CUDA_CHECK(cudaMemcpy(dst.data(), ptr, dst.size() * sizeof(T), cudaMemcpyDeviceToHost));
        }
    }
};

struct CublasHandle {
    cublasHandle_t handle = nullptr;

    CublasHandle() {
        if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("cublasCreate failed");
        }
    }
    ~CublasHandle() {
        if (handle != nullptr) (void)cublasDestroy(handle);
    }
    CublasHandle(const CublasHandle&) = delete;
    CublasHandle& operator=(const CublasHandle&) = delete;
};

uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return x;
}

float pattern_f(size_t i, uint32_t salt, float scale) {
    uint32_t x = static_cast<uint32_t>(i) * 2654435761u + salt * 2246822519u + 0x9e3779b9u;
    x = hash_u32(x);
    return (static_cast<float>(x & 0xFFFFu) * (2.0f / 65535.0f) - 1.0f) * scale;
}

std::vector<float> make_f32(size_t n, uint32_t salt, float scale, float bias = 0.0f) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = bias + pattern_f(i, salt, scale);
    return v;
}

std::vector<half> make_f16(size_t n, uint32_t salt, float scale, float bias = 0.0f) {
    std::vector<half> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = __float2half_rn(bias + pattern_f(i, salt, scale));
    return v;
}

std::vector<uint16_t> read_half_bits(const half* d_ptr, size_t n) {
    std::vector<uint16_t> bits(n);
    HF_CUDA_CHECK(cudaMemcpy(bits.data(), d_ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    return bits;
}

float half_bits_to_float(uint16_t bits) {
    half h;
    std::memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

void wht128_cpu_inplace(float* v) {
    for (int len = 1; len < 128; len <<= 1) {
        const int step = len << 1;
        for (int i = 0; i < 128; i += step) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j]       = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    constexpr float inv_sqrt128 = 0.08838834764831844f;
    for (int i = 0; i < 128; ++i) v[i] *= inv_sqrt128;
}

int decode_signed_nibble(uint8_t nib) {
    nib &= 0x0Fu;
    return (nib & 0x08u) ? (static_cast<int>(nib) - 16) : static_cast<int>(nib);
}

struct VecStats {
    double cosine = 0.0;
    float max_abs = 0.0f;
    float rms_ref = 0.0f;
    float rms_got = 0.0f;
    bool all_finite = true;
};

VecStats compare_f32(const std::vector<float>& ref, const std::vector<float>& got) {
    VecStats s{};
    double dot = 0.0, nr = 0.0, ng = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float r = ref[i];
        const float g = got[i];
        if (!std::isfinite(r) || !std::isfinite(g)) {
            s.all_finite = false;
            continue;
        }
        dot += static_cast<double>(r) * static_cast<double>(g);
        nr  += static_cast<double>(r) * static_cast<double>(r);
        ng  += static_cast<double>(g) * static_cast<double>(g);
        s.max_abs = std::max(s.max_abs, std::fabs(r - g));
    }
    s.rms_ref = static_cast<float>(std::sqrt(nr / std::max<size_t>(1, ref.size())));
    s.rms_got = static_cast<float>(std::sqrt(ng / std::max<size_t>(1, got.size())));
    s.cosine = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 0.0;
    return s;
}

VecStats compare_f16_bits(const std::vector<uint16_t>& ref_bits, const std::vector<uint16_t>& got_bits) {
    std::vector<float> ref(ref_bits.size()), got(got_bits.size());
    for (size_t i = 0; i < ref_bits.size(); ++i) {
        ref[i] = half_bits_to_float(ref_bits[i]);
        got[i] = half_bits_to_float(got_bits[i]);
    }
    return compare_f32(ref, got);
}

bool bits_equal(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(uint16_t)) == 0;
}

bool f32_bits_equal(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// Shared test fixture holding synthetic HC weights in FP16, INT8, and WHT-128 INT4-g32.
struct HcFixture {
    DeviceBuffer<half>    hc_norm_plus1;
    DeviceBuffer<half>    down_f16;
    DeviceBuffer<half>    up_f16;
    DeviceBuffer<half>    inject_f16;
    DeviceBuffer<int8_t>  down_i8;
    DeviceBuffer<float>   down_i8_scale;
    DeviceBuffer<int8_t>  up_i8;
    DeviceBuffer<float>   up_i8_scale;
    DeviceBuffer<uint8_t> down_i4;
    DeviceBuffer<half>    down_i4_scale;
    DeviceBuffer<uint8_t> up_i4;
    DeviceBuffer<half>    up_i4_scale;
    DeviceBuffer<uint8_t> scratch;

    HcFixture()
        : hc_norm_plus1(kHcFlat),
          down_f16(static_cast<size_t>(kHcRank) * kHcFlat),
          up_f16(static_cast<size_t>(kHcFlat) * kHcRank),
          inject_f16(static_cast<size_t>(kHcMult) * kHcFlat),
          down_i8(static_cast<size_t>(kHcRank) * kHcFlat),
          down_i8_scale(static_cast<size_t>(kHcRank) * kHcMult),
          up_i8(static_cast<size_t>(kHcFlat) * kHcRank),
          up_i8_scale(kHcFlat),
          down_i4(static_cast<size_t>(kHcRank) * (kHcFlat / 2)),
          down_i4_scale(static_cast<size_t>(kHcRank) * (kHcFlat / 32)),
          up_i4(static_cast<size_t>(kHcFlat) * (kHcRank / 2)),
          up_i4_scale(static_cast<size_t>(kHcFlat) * (kHcRank / 32)),
          scratch(32ULL << 20)
    {
        hc_norm_plus1.upload(make_f16(kHcFlat, 101u, 0.15f, 1.0f));
        down_f16.upload(make_f16(static_cast<size_t>(kHcRank) * kHcFlat, 202u, 0.03f));
        up_f16.upload(make_f16(static_cast<size_t>(kHcFlat) * kHcRank, 303u, 0.03f));
        inject_f16.upload(make_f16(static_cast<size_t>(kHcMult) * kHcFlat, 404u, 0.05f));

        launch_quantize_hc_f16_to_i8(down_f16.ptr, down_i8.ptr, down_i8_scale.ptr,
                                     kHcRank * kHcMult, kHidden, nullptr);
        launch_quantize_hc_f16_to_i8(up_f16.ptr, up_i8.ptr, up_i8_scale.ptr,
                                     kHcFlat, kHcRank, nullptr);
        quantize_hc_f16_to_rot_i4(down_f16.ptr, down_i4.ptr, down_i4_scale.ptr,
                                  kHcRank, kHcFlat, nullptr);
        quantize_hc_f16_to_rot_i4(up_f16.ptr, up_i4.ptr, up_i4_scale.ptr,
                                  kHcFlat, kHcRank, nullptr);
        HF_CUDA_CHECK(cudaDeviceSynchronize());
    }

    GatedResidualWeights make_fp16(bool has_inject) const {
        GatedResidualWeights gr{};
        gr.hc_norm_plus1 = hc_norm_plus1.ptr;
        gr.down = down_f16.ptr;
        gr.up = up_f16.ptr;
        gr.has_inject = has_inject;
        gr.inject = has_inject ? inject_f16.ptr : nullptr;
        return gr;
    }

    GatedResidualWeights make_i8(bool has_inject) const {
        GatedResidualWeights gr{};
        gr.hc_norm_plus1 = hc_norm_plus1.ptr;
        gr.down_i8 = down_i8.ptr;
        gr.down_scale = down_i8_scale.ptr;
        gr.up_i8 = up_i8.ptr;
        gr.up_scale = up_i8_scale.ptr;
        gr.has_inject = has_inject;
        gr.inject = has_inject ? inject_f16.ptr : nullptr;
        return gr;
    }

    GatedResidualWeights make_i4(bool has_inject) const {
        GatedResidualWeights gr{};
        gr.hc_norm_plus1 = hc_norm_plus1.ptr;
        gr.down_i4 = down_i4.ptr;
        gr.down_i4_scale = down_i4_scale.ptr;
        gr.up_i4 = up_i4.ptr;
        gr.up_i4_scale = up_i4_scale.ptr;
        gr.has_inject = has_inject;
        gr.inject = has_inject ? inject_f16.ptr : nullptr;
        return gr;
    }
};

void test_baseline_i4_null_bit_exact(const HcFixture& fx, cublasHandle_t cublas) {
    std::printf("\n[1] Baseline bit-exact parity when *_i4 == nullptr (NEFON_HC_INT4=0)\n");
    const int Ms[] = {1, 4, 32};
    for (int M : Ms) {
        const auto h_streams = make_f32(static_cast<size_t>(M) * kHcFlat, 501u + M, 0.5f);
        const auto h_yprev   = make_f32(static_cast<size_t>(M) * kHidden, 601u + M, 0.25f);
        const auto h_pprev   = make_f32(static_cast<size_t>(M) * kHcMult, 701u + M, 0.75f);

        DeviceBuffer<float> d_streams_a(h_streams.size()), d_streams_b(h_streams.size());
        DeviceBuffer<float> d_yprev(h_yprev.size()), d_pprev(h_pprev.size());
        DeviceBuffer<half>  d_out_a(static_cast<size_t>(M) * kHidden), d_out_b(static_cast<size_t>(M) * kHidden);
        DeviceBuffer<float> d_post_a(static_cast<size_t>(M) * kHcMult), d_post_b(static_cast<size_t>(M) * kHcMult);
        d_yprev.upload(h_yprev);
        d_pprev.upload(h_pprev);

        // INT8 baseline vs explicit nullptr INT4 fields
        d_streams_a.upload(h_streams);
        d_streams_b.upload(h_streams);
        GatedResidualWeights gr_i8_a = fx.make_i8(true);
        GatedResidualWeights gr_i8_b = fx.make_i8(true);
        gr_i8_b.down_i4 = nullptr; gr_i8_b.down_i4_scale = nullptr;
        gr_i8_b.up_i4 = nullptr;   gr_i8_b.up_i4_scale = nullptr;

        launch_gated_residual_mix(d_streams_a.ptr, gr_i8_a, d_yprev.ptr, d_pprev.ptr,
                                  d_out_a.ptr, d_post_a.ptr, fx.scratch.ptr, cublas, M, nullptr);
        launch_gated_residual_mix(d_streams_b.ptr, gr_i8_b, d_yprev.ptr, d_pprev.ptr,
                                  d_out_b.ptr, d_post_b.ptr, fx.scratch.ptr, cublas, M, nullptr);
        HF_CUDA_CHECK(cudaDeviceSynchronize());

        auto out_a = read_half_bits(d_out_a.ptr, static_cast<size_t>(M) * kHidden);
        auto out_b = read_half_bits(d_out_b.ptr, static_cast<size_t>(M) * kHidden);
        std::vector<float> post_a(d_post_a.count), post_b(d_post_b.count);
        std::vector<float> str_a(d_streams_a.count), str_b(d_streams_b.count);
        d_post_a.download(post_a); d_post_b.download(post_b);
        d_streams_a.download(str_a); d_streams_b.download(str_b);

        char label[128];
        std::snprintf(label, sizeof(label), "M=%d INT8 baseline bit-exact (*_i4 == nullptr)", M);
        check(bits_equal(out_a, out_b) && f32_bits_equal(post_a, post_b) && f32_bits_equal(str_a, str_b), label);

        // FP16 baseline vs explicit nullptr INT4 fields
        d_streams_a.upload(h_streams);
        d_streams_b.upload(h_streams);
        GatedResidualWeights gr_f16_a = fx.make_fp16(true);
        GatedResidualWeights gr_f16_b = fx.make_fp16(true);
        gr_f16_b.down_i4 = nullptr; gr_f16_b.down_i4_scale = nullptr;
        gr_f16_b.up_i4 = nullptr;   gr_f16_b.up_i4_scale = nullptr;

        launch_gated_residual_mix(d_streams_a.ptr, gr_f16_a, d_yprev.ptr, d_pprev.ptr,
                                  d_out_a.ptr, d_post_a.ptr, fx.scratch.ptr, cublas, M, nullptr);
        launch_gated_residual_mix(d_streams_b.ptr, gr_f16_b, d_yprev.ptr, d_pprev.ptr,
                                  d_out_b.ptr, d_post_b.ptr, fx.scratch.ptr, cublas, M, nullptr);
        HF_CUDA_CHECK(cudaDeviceSynchronize());

        out_a = read_half_bits(d_out_a.ptr, static_cast<size_t>(M) * kHidden);
        out_b = read_half_bits(d_out_b.ptr, static_cast<size_t>(M) * kHidden);
        d_post_a.download(post_a); d_post_b.download(post_b);
        std::snprintf(label, sizeof(label), "M=%d FP16 baseline bit-exact (*_i4 == nullptr)", M);
        check(bits_equal(out_a, out_b) && f32_bits_equal(post_a, post_b), label);
    }
}

void test_quantizer_edge_cases() {
    std::printf("\n[2] quantize_hc_f16_to_rot_i4 edge cases\n");
    constexpr int rows = 4;
    constexpr int cols = 256; // 2 WHT-128 blocks/row, 8 groups of 32/row

    std::vector<half> h_src(rows * cols, __float2half(0.0f));
    std::vector<float> ref_rows(rows * cols, 0.0f);

    // Row 0: all zeros (already 0.0f)

    // Row 1: strong impulse + moderate background -> Hadamard spreads outlier variance
    for (int c = 0; c < cols; ++c) {
        float v = ((c % 3) == 0 ? 0.25f : -0.20f);
        if (c == 0) v = 12.0f;
        if (c == 128) v = -12.0f;
        ref_rows[1 * cols + c] = v;
        h_src[1 * cols + c] = __float2half_rn(v);
    }

    // Row 2: construct spatial vector via inverse WHT of an outlier-heavy spectrum to trigger +/-7 clamp
    {
        std::vector<float> spec(cols, 0.0f);
        for (int c = 0; c < cols; ++c) spec[c] = pattern_f(static_cast<size_t>(c), 888u, 0.4f);
        spec[0] = 10.0f;
        spec[32] = -10.0f;
        spec[128] = 10.0f;
        spec[160] = -10.0f;
        wht128_cpu_inplace(spec.data());
        wht128_cpu_inplace(spec.data() + 128);
        for (int c = 0; c < cols; ++c) {
            h_src[2 * cols + c] = __float2half_rn(spec[c]);
            ref_rows[2 * cols + c] = __half2float(h_src[2 * cols + c]);
        }
    }

    // Row 3: dense random-like pattern
    for (int c = 0; c < cols; ++c) {
        h_src[3 * cols + c] = __float2half_rn(pattern_f(static_cast<size_t>(c), 999u, 0.05f));
        ref_rows[3 * cols + c] = __half2float(h_src[3 * cols + c]);
    }

    DeviceBuffer<half>    d_src(rows * cols);
    DeviceBuffer<uint8_t> d_i4(rows * (cols / 2));
    DeviceBuffer<half>    d_sc(rows * (cols / 32));
    d_src.upload(h_src);
    quantize_hc_f16_to_rot_i4(d_src.ptr, d_i4.ptr, d_sc.ptr, rows, cols, nullptr);
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_i4(rows * (cols / 2));
    std::vector<half>    h_sc(rows * (cols / 32));
    d_i4.download(h_i4);
    d_sc.download(h_sc);

    bool all_in_range = true;
    bool zero_row_exact = true;
    bool saw_clamp_7 = false;
    std::vector<float> recon(rows * cols, 0.0f);

    for (int r = 0; r < rows; ++r) {
        for (int kb = 0; kb < cols / 128; ++kb) {
            float blk[128]{};
            for (int c = 0; c < 128; ++c) {
                const int col = kb * 128 + c;
                const uint8_t byte = h_i4[r * (cols / 2) + (col >> 1)];
                const int q = decode_signed_nibble((col & 1) ? (byte >> 4) : (byte & 0x0Fu));
                if (q < -7 || q > 7) all_in_range = false;
                if (r == 0 && q != 0) zero_row_exact = false;
                if (r == 2 && (q == 7 || q == -7)) saw_clamp_7 = true;
                const float sc = __half2float(h_sc[r * (cols / 32) + (col >> 5)]);
                if (!std::isfinite(sc)) all_in_range = false;
                blk[c] = static_cast<float>(q) * sc;
            }
            wht128_cpu_inplace(blk);
            for (int c = 0; c < 128; ++c) recon[r * cols + kb * 128 + c] = blk[c];
        }
    }

    check(all_in_range, "All unpacked nibbles in [-7, +7] and all scales finite");
    check(zero_row_exact, "Zero row quantizes to exact zeros");
    check(saw_clamp_7, "Outlier row exercises +/-7 symmetric clamp");

    // Compare Row 1 (impulse) rotated INT4-g32 vs unrotated INT4-g32
    double rot_mse = 0.0;
    double unrot_mse = 0.0;
    for (int g = 0; g < cols / 32; ++g) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            amax = std::max(amax, std::fabs(ref_rows[1 * cols + g * 32 + i]));
        }
        const float sc = (amax > 1e-12f) ? (amax / 7.0f) : 1.0f;
        for (int i = 0; i < 32; ++i) {
            const float x = ref_rows[1 * cols + g * 32 + i];
            const int q = std::max(-7, std::min(7, static_cast<int>(std::lrintf(x / sc))));
            const double du = static_cast<double>(x - static_cast<float>(q) * sc);
            const double dr = static_cast<double>(x - recon[1 * cols + g * 32 + i]);
            unrot_mse += du * du;
            rot_mse   += dr * dr;
        }
    }
    rot_mse   /= cols;
    unrot_mse /= cols;
    std::printf("    impulse row MSE: rot_i4=%.6f vs unrot_i4=%.6f\n", rot_mse, unrot_mse);
    check(rot_mse < unrot_mse * 0.5, "Hadamard variance spreading beats unrotated INT4 on impulse row");

    std::vector<float> row3_ref(ref_rows.begin() + 3 * cols, ref_rows.end());
    std::vector<float> row3_got(recon.begin() + 3 * cols, recon.end());
    const VecStats row3_st = compare_f32(row3_ref, row3_got);
    std::printf("    dense row cosine=%.6f\n", row3_st.cosine);
    check(row3_st.all_finite && row3_st.cosine > 0.99, "Dense row roundtrip cosine > 0.99");
}

void run_mix_parity_case(const HcFixture& fx, cublasHandle_t cublas, int M, bool has_inject, bool with_yprev) {
    const auto h_streams = make_f32(static_cast<size_t>(M) * kHcFlat, 1100u + M, 0.5f);
    const auto h_yprev   = make_f32(static_cast<size_t>(M) * kHidden, 1200u + M, 0.25f);
    const auto h_pprev   = make_f32(static_cast<size_t>(M) * kHcMult, 1300u + M, 0.75f);

    DeviceBuffer<float> d_streams_ref(h_streams.size()), d_streams_i4(h_streams.size());
    DeviceBuffer<float> d_yprev(h_yprev.size()), d_pprev(h_pprev.size());
    DeviceBuffer<half>  d_out_ref(static_cast<size_t>(M) * kHidden), d_out_i4(static_cast<size_t>(M) * kHidden);
    DeviceBuffer<float> d_post_ref(has_inject ? static_cast<size_t>(M) * kHcMult : 0);
    DeviceBuffer<float> d_post_i4(has_inject ? static_cast<size_t>(M) * kHcMult : 0);

    d_streams_ref.upload(h_streams);
    d_streams_i4.upload(h_streams);
    d_yprev.upload(h_yprev);
    d_pprev.upload(h_pprev);

    const float* y_ptr = with_yprev ? d_yprev.ptr : nullptr;
    const float* p_ptr = with_yprev ? d_pprev.ptr : nullptr;

    GatedResidualWeights gr_ref = fx.make_fp16(has_inject);
    GatedResidualWeights gr_i4  = fx.make_i4(has_inject);

    launch_gated_residual_mix(d_streams_ref.ptr, gr_ref, y_ptr, p_ptr,
                              d_out_ref.ptr, has_inject ? d_post_ref.ptr : nullptr,
                              fx.scratch.ptr, cublas, M, nullptr);
    launch_gated_residual_mix(d_streams_i4.ptr, gr_i4, y_ptr, p_ptr,
                              d_out_i4.ptr, has_inject ? d_post_i4.ptr : nullptr,
                              fx.scratch.ptr, cublas, M, nullptr);
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    const auto ref_bits = read_half_bits(d_out_ref.ptr, static_cast<size_t>(M) * kHidden);
    const auto i4_bits  = read_half_bits(d_out_i4.ptr,  static_cast<size_t>(M) * kHidden);
    const VecStats mix_st = compare_f16_bits(ref_bits, i4_bits);

    std::vector<float> str_ref(d_streams_ref.count), str_i4(d_streams_i4.count);
    d_streams_ref.download(str_ref);
    d_streams_i4.download(str_i4);
    const VecStats str_st = compare_f32(str_ref, str_i4);

    bool post_ok = true;
    float post_max_diff = 0.0f;
    if (has_inject) {
        std::vector<float> post_ref(d_post_ref.count), post_i4(d_post_i4.count);
        d_post_ref.download(post_ref);
        d_post_i4.download(post_i4);
        const VecStats pst = compare_f32(post_ref, post_i4);
        post_max_diff = pst.max_abs;
        post_ok = pst.all_finite && pst.rms_got > 1e-3f && pst.max_abs < 2e-3f;
    }

    std::printf("    M=%2d inject=%d yprev=%d: mix_cos=%.6f rms=%.4f str_max=%.2e post_max=%.2e\n",
                M, has_inject ? 1 : 0, with_yprev ? 1 : 0,
                mix_st.cosine, mix_st.rms_got, str_st.max_abs, post_max_diff);

    char label[128];
    std::snprintf(label, sizeof(label),
                  "M=%d has_inject=%d y_prev=%d INT4 vs FP16 (cos>0.995, finite, nonzero)",
                  M, has_inject ? 1 : 0, with_yprev ? 1 : 0);
    check(mix_st.all_finite && mix_st.rms_got > 1e-4f && mix_st.cosine > 0.995 &&
          str_st.all_finite && str_st.max_abs < 1e-5f && post_ok,
          label);
}

void test_int4_mix_parity(const HcFixture& fx, cublasHandle_t cublas) {
    std::printf("\n[3] launch_gated_residual_mix INT4 vs FP16 parity (has_inject=true)\n");
    run_mix_parity_case(fx, cublas, 1,  true, false);
    run_mix_parity_case(fx, cublas, 1,  true, true);
    run_mix_parity_case(fx, cublas, 2,  true, true);
    run_mix_parity_case(fx, cublas, 4,  true, true);
    run_mix_parity_case(fx, cublas, 8,  true, true);
    run_mix_parity_case(fx, cublas, 32, true, false);
    run_mix_parity_case(fx, cublas, 32, true, true);

    std::printf("\n[4] launch_gated_residual_mix INT4 vs FP16 parity (has_inject=false / final_mixer)\n");
    run_mix_parity_case(fx, cublas, 1,  false, true);
    run_mix_parity_case(fx, cublas, 4,  false, true);
    run_mix_parity_case(fx, cublas, 32, false, true);
}

} // namespace

int main() {
    int dev_count = 0;
    cudaError_t err = cudaGetDeviceCount(&dev_count);
    if (err != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "No CUDA/HIP device available (%s)\n", cudaGetErrorString(err));
        return 1;
    }
    HF_CUDA_CHECK(cudaSetDevice(0));

    std::printf("== HC-Mixer WHT-128 Rotated INT4-g32 GPU Parity Suite ==\n");
    CublasHandle cublas;
    HcFixture fx;

    test_baseline_i4_null_bit_exact(fx, cublas.handle);
    test_quantizer_edge_cases();
    test_int4_mix_parity(fx, cublas.handle);

    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
