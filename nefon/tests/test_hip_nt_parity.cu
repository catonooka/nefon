// Parity test for NEFON_HIP_NONTEMPORAL_W (Quick Win 2: RDNA3 SLC=1 streaming weight loads).
//
// Launches explicit NT=false and NT=true variants (via the nt_override test hook, so no
// process-global env cache needs clearing) and asserts bit-exact outputs with finite,
// non-zero results for:
//   1. moe_trellis_verify dense EXL3 linear (4-bpw and 6-bpw, M=1 and M=4, fp32 and fp16 output)
//   2. moe_trellis_verify MoE decode/verify path (M=1 and M=4)
//   3. fused_hc_rmsnorm_wht128 INT8 HC mixer (M=1 and M=4)
//
// Needs a CUDA/HIP GPU; does not load model weights.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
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
        HF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)));
    }
    ~DeviceBuffer() {
        if (ptr != nullptr) (void)cudaFree(ptr);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

__device__ __forceinline__ uint32_t hash_dev(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return x;
}

__global__ void fill_f16_pattern_kernel(half* dst, size_t n, uint32_t salt, float scale) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t x = hash_dev(static_cast<uint32_t>(i) * 2654435761u + salt * 2246822519u + 0x9e3779b9u);
    const float u = static_cast<float>(x & 0xFFFFu) * (2.0f / 65535.0f) - 1.0f;
    dst[i] = __float2half_rn(u * scale);
}

__global__ void fill_u16_pattern_kernel(uint16_t* dst, size_t n, uint32_t salt) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t x = hash_dev(static_cast<uint32_t>(i) * 2654435761u + salt * 2246822519u + 0x9e3779b9u);
    dst[i] = static_cast<uint16_t>(x >> 16);
}

__global__ void fill_i8_pattern_kernel(int8_t* dst, size_t n, uint32_t salt) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t x = hash_dev(static_cast<uint32_t>(i) * 2654435761u + salt * 2246822519u + 0x9e3779b9u);
    dst[i] = static_cast<int8_t>(static_cast<int>(x & 127u) - 64);
}

__global__ void fill_f32_pattern_kernel(float* dst, size_t n, uint32_t salt, float scale) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t x = hash_dev(static_cast<uint32_t>(i) * 2654435761u + salt * 2246822519u + 0x9e3779b9u);
    const float u = static_cast<float>(x & 0xFFFFu) * (2.0f / 65535.0f) - 1.0f;
    dst[i] = u * scale;
}

__global__ void fill_f32_pos_pattern_kernel(float* dst, size_t n, uint32_t salt, float scale) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t x = hash_dev(static_cast<uint32_t>(i) * 2654435761u + salt * 2246822519u + 0x9e3779b9u);
    const float u = static_cast<float>(x & 0xFFFFu) / 65535.0f;
    dst[i] = (0.5f + 0.5f * u) * scale;
}

void fill_f16(half* dst, size_t n, uint32_t salt, float scale) {
    const unsigned int blocks = static_cast<unsigned int>((n + 255) / 256);
    fill_f16_pattern_kernel<<<blocks, 256>>>(dst, n, salt, scale);
}

void fill_u16(uint16_t* dst, size_t n, uint32_t salt) {
    const unsigned int blocks = static_cast<unsigned int>((n + 255) / 256);
    fill_u16_pattern_kernel<<<blocks, 256>>>(dst, n, salt);
}

void fill_i8(int8_t* dst, size_t n, uint32_t salt) {
    const unsigned int blocks = static_cast<unsigned int>((n + 255) / 256);
    fill_i8_pattern_kernel<<<blocks, 256>>>(dst, n, salt);
}

void fill_f32(float* dst, size_t n, uint32_t salt, float scale) {
    const unsigned int blocks = static_cast<unsigned int>((n + 255) / 256);
    fill_f32_pattern_kernel<<<blocks, 256>>>(dst, n, salt, scale);
}

void fill_f32_pos(float* dst, size_t n, uint32_t salt, float scale) {
    const unsigned int blocks = static_cast<unsigned int>((n + 255) / 256);
    fill_f32_pos_pattern_kernel<<<blocks, 256>>>(dst, n, salt, scale);
}

float half_bits_to_float(uint16_t bits) {
    half h;
    std::memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

bool check_f32_exact(const char* label, const std::vector<float>& ref, const std::vector<float>& got) {
    float max_abs = 0.0f;
    bool all_finite = true;
    size_t nonzero = 0;
    const size_t n = std::min(ref.size(), got.size());
    for (size_t i = 0; i < n; ++i) {
        max_abs = std::max(max_abs, std::fabs(ref[i] - got[i]));
        all_finite = all_finite && std::isfinite(ref[i]) && std::isfinite(got[i]);
        if (got[i] != 0.0f) ++nonzero;
    }
    const bool ok = (max_abs == 0.0f) && all_finite && nonzero > 0 && ref.size() == got.size();
    std::printf("  %-58s max_abs_diff=%.6g nonzero=%zu finite=%d\n",
                label, max_abs, nonzero, all_finite ? 1 : 0);
    check(ok, label);
    return ok;
}

bool check_half_exact(const char* label,
                      const std::vector<uint16_t>& ref,
                      const std::vector<uint16_t>& got) {
    float max_abs = 0.0f;
    size_t bit_diffs = 0;
    size_t nonzero = 0;
    bool all_finite = true;
    const size_t n = std::min(ref.size(), got.size());
    for (size_t i = 0; i < n; ++i) {
        if (ref[i] != got[i]) ++bit_diffs;
        const float fr = half_bits_to_float(ref[i]);
        const float fg = half_bits_to_float(got[i]);
        max_abs = std::max(max_abs, std::fabs(fr - fg));
        all_finite = all_finite && std::isfinite(fr) && std::isfinite(fg);
        if (fg != 0.0f) ++nonzero;
    }
    const bool ok = (max_abs == 0.0f) && bit_diffs == 0 && all_finite &&
                    nonzero > 0 && ref.size() == got.size();
    std::printf("  %-58s max_abs_diff=%.6g bit_diffs=%zu nonzero=%zu finite=%d\n",
                label, max_abs, bit_diffs, nonzero, all_finite ? 1 : 0);
    check(ok, label);
    return ok;
}

void test_dense_exl3_linear() {
    std::printf("[Test 1] EXL3 dense linear NT=false vs NT=true parity\n");
    cudaStream_t stream = nullptr;
    constexpr int K = 2048;
    constexpr int N = 2048;
    DeviceBuffer<uint8_t> d_scratch(64ULL << 20);

    for (int bits : {4, 6}) {
        const size_t words = static_cast<size_t>(K / 16) * static_cast<size_t>(N / 16) *
                             static_cast<size_t>(16 * bits);
        DeviceBuffer<uint16_t> d_trellis(words);
        DeviceBuffer<half> d_suh(K);
        DeviceBuffer<half> d_svh(N);
        fill_u16(d_trellis.ptr, words, 101u + static_cast<uint32_t>(bits));
        fill_f16(d_suh.ptr, K, 111u + static_cast<uint32_t>(bits), 0.5f);
        fill_f16(d_svh.ptr, N, 121u + static_cast<uint32_t>(bits), 0.5f);

        Exl3Linear w{};
        w.trellis = d_trellis.ptr;
        w.suh = d_suh.ptr;
        w.svh = d_svh.ptr;
        w.in_features = K;
        w.out_features = N;
        w.bits = bits;

        for (int M : {1, 2, 3, 4, 5, 6, 7}) {
            DeviceBuffer<half> d_x(static_cast<size_t>(M) * K);
            fill_f16(d_x.ptr, static_cast<size_t>(M) * K,
                     131u + static_cast<uint32_t>(bits * 10 + M), 0.25f);

            const size_t out_count = static_cast<size_t>(M) * N;

            // FP32 output path
            DeviceBuffer<float> d_y0(out_count);
            DeviceBuffer<float> d_y1(out_count);
            launch_exl3_linear(d_x.ptr, d_scratch.ptr, w, d_y0.ptr, nullptr, M, stream, 0);
            launch_exl3_linear(d_x.ptr, d_scratch.ptr, w, d_y1.ptr, nullptr, M, stream, 1);
            HF_CUDA_CHECK(cudaGetLastError());
            HF_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> h_y0(out_count), h_y1(out_count);
            HF_CUDA_CHECK(cudaMemcpy(h_y0.data(), d_y0.ptr, out_count * sizeof(float), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(h_y1.data(), d_y1.ptr, out_count * sizeof(float), cudaMemcpyDeviceToHost));
            char label[160];
            std::snprintf(label, sizeof(label),
                          "dense EXL3 %d-bpw M=%d y_f32 NT=false vs NT=true", bits, M);
            check_f32_exact(label, h_y0, h_y1);

            // FP16 output path
            DeviceBuffer<half> d_h0(out_count);
            DeviceBuffer<half> d_h1(out_count);
            launch_exl3_linear(d_x.ptr, d_scratch.ptr, w, nullptr, d_h0.ptr, M, stream, 0);
            launch_exl3_linear(d_x.ptr, d_scratch.ptr, w, nullptr, d_h1.ptr, M, stream, 1);
            HF_CUDA_CHECK(cudaGetLastError());
            HF_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<uint16_t> h_h0(out_count), h_h1(out_count);
            HF_CUDA_CHECK(cudaMemcpy(h_h0.data(), d_h0.ptr, out_count * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            HF_CUDA_CHECK(cudaMemcpy(h_h1.data(), d_h1.ptr, out_count * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            std::snprintf(label, sizeof(label),
                          "dense EXL3 %d-bpw M=%d y_f16 NT=false vs NT=true", bits, M);
            check_half_exact(label, h_h0, h_h1);
        }
    }
}

void test_moe_decode_verify() {
    std::printf("[Test 2] MoE decode/verify NT=false vs NT=true parity\n");
    cudaStream_t stream = nullptr;

    constexpr int H = ModelConfig::HIDDEN_SIZE;          // 2048
    constexpr int EI = ModelConfig::MOE_INTERMEDIATE;    // 512
    constexpr int SH = ModelConfig::SHARED_INTERMEDIATE; // 512
    constexpr int NE = ModelConfig::NUM_EXPERTS;         // 256
    constexpr size_t ESTRIDE = MoEWeights::EXPERT_TRELLIS_U16_STRIDE;

    DeviceBuffer<uint16_t> d_gate_tr(static_cast<size_t>(NE) * ESTRIDE);
    DeviceBuffer<uint16_t> d_up_tr(static_cast<size_t>(NE) * ESTRIDE);
    DeviceBuffer<uint16_t> d_down_tr(static_cast<size_t>(NE) * ESTRIDE);
    fill_u16(d_gate_tr.ptr, static_cast<size_t>(NE) * ESTRIDE, 201u);
    fill_u16(d_up_tr.ptr, static_cast<size_t>(NE) * ESTRIDE, 202u);
    fill_u16(d_down_tr.ptr, static_cast<size_t>(NE) * ESTRIDE, 203u);

    const size_t sh_gu_words = static_cast<size_t>(H / 16) * static_cast<size_t>(EI / 16) * 96ULL;
    const size_t sh_down_words = static_cast<size_t>(EI / 16) * static_cast<size_t>(H / 16) * 96ULL;
    DeviceBuffer<uint16_t> d_sh_gate_tr(sh_gu_words);
    DeviceBuffer<uint16_t> d_sh_up_tr(sh_gu_words);
    DeviceBuffer<uint16_t> d_sh_down_tr(sh_down_words);
    fill_u16(d_sh_gate_tr.ptr, sh_gu_words, 204u);
    fill_u16(d_sh_up_tr.ptr, sh_gu_words, 205u);
    fill_u16(d_sh_down_tr.ptr, sh_down_words, 206u);

    DeviceBuffer<half> d_router_gate(static_cast<size_t>(NE) * H);
    DeviceBuffer<half> d_shared_gate_gate(H);
    DeviceBuffer<half> d_gate_suh(static_cast<size_t>(NE) * H);
    DeviceBuffer<half> d_up_suh(static_cast<size_t>(NE) * H);
    DeviceBuffer<half> d_gate_svh(static_cast<size_t>(NE) * EI);
    DeviceBuffer<half> d_up_svh(static_cast<size_t>(NE) * EI);
    DeviceBuffer<half> d_down_suh(static_cast<size_t>(NE) * EI);
    DeviceBuffer<half> d_down_svh(static_cast<size_t>(NE) * H);
    DeviceBuffer<half> d_sh_gate_suh(H);
    DeviceBuffer<half> d_sh_up_suh(H);
    DeviceBuffer<half> d_sh_gate_svh(EI);
    DeviceBuffer<half> d_sh_up_svh(EI);
    DeviceBuffer<half> d_sh_down_suh(EI);
    DeviceBuffer<half> d_sh_down_svh(H);

    fill_f16(d_router_gate.ptr, static_cast<size_t>(NE) * H, 211u, 0.1f);
    fill_f16(d_shared_gate_gate.ptr, H, 212u, 0.1f);
    fill_f16(d_gate_suh.ptr, static_cast<size_t>(NE) * H, 213u, 0.5f);
    fill_f16(d_up_suh.ptr, static_cast<size_t>(NE) * H, 214u, 0.5f);
    fill_f16(d_gate_svh.ptr, static_cast<size_t>(NE) * EI, 215u, 0.5f);
    fill_f16(d_up_svh.ptr, static_cast<size_t>(NE) * EI, 216u, 0.5f);
    fill_f16(d_down_suh.ptr, static_cast<size_t>(NE) * EI, 217u, 0.5f);
    fill_f16(d_down_svh.ptr, static_cast<size_t>(NE) * H, 218u, 0.5f);
    fill_f16(d_sh_gate_suh.ptr, H, 219u, 0.5f);
    fill_f16(d_sh_up_suh.ptr, H, 220u, 0.5f);
    fill_f16(d_sh_gate_svh.ptr, SH, 221u, 0.5f);
    fill_f16(d_sh_up_svh.ptr, SH, 222u, 0.5f);
    fill_f16(d_sh_down_suh.ptr, SH, 223u, 0.5f);
    fill_f16(d_sh_down_svh.ptr, H, 224u, 0.5f);

    MoEWeights moe{};
    moe.router_gate = d_router_gate.ptr;
    moe.shared_expert_gate = d_shared_gate_gate.ptr;
    moe.shared_gate.trellis = d_sh_gate_tr.ptr;
    moe.shared_gate.suh = d_sh_gate_suh.ptr;
    moe.shared_gate.svh = d_sh_gate_svh.ptr;
    moe.shared_gate.in_features = H;
    moe.shared_gate.out_features = SH;
    moe.shared_gate.bits = 6;
    moe.shared_up.trellis = d_sh_up_tr.ptr;
    moe.shared_up.suh = d_sh_up_suh.ptr;
    moe.shared_up.svh = d_sh_up_svh.ptr;
    moe.shared_up.in_features = H;
    moe.shared_up.out_features = SH;
    moe.shared_up.bits = 6;
    moe.shared_down.trellis = d_sh_down_tr.ptr;
    moe.shared_down.suh = d_sh_down_suh.ptr;
    moe.shared_down.svh = d_sh_down_svh.ptr;
    moe.shared_down.in_features = EI;
    moe.shared_down.out_features = H;
    moe.shared_down.bits = 6;

    moe.gate_trellis = d_gate_tr.ptr;
    moe.gate_suh = d_gate_suh.ptr;
    moe.gate_svh = d_gate_svh.ptr;
    moe.up_trellis = d_up_tr.ptr;
    moe.up_suh = d_up_suh.ptr;
    moe.up_svh = d_up_svh.ptr;
    moe.down_trellis = d_down_tr.ptr;
    moe.down_suh = d_down_suh.ptr;
    moe.down_svh = d_down_svh.ptr;

    DeviceBuffer<uint8_t> d_scratch(96ULL << 20);

    for (int M : {1, 2, 3, 4, 5, 6, 7}) {
        DeviceBuffer<half> d_x(static_cast<size_t>(M) * H);
        fill_f16(d_x.ptr, static_cast<size_t>(M) * H, 231u + static_cast<uint32_t>(M), 0.25f);

        const size_t out_count = static_cast<size_t>(M) * H;
        DeviceBuffer<float> d_out0(out_count);
        DeviceBuffer<float> d_out1(out_count);
        launch_moe_forward(d_x.ptr, moe, d_out0.ptr, d_scratch.ptr, M, stream,
                           nullptr, nullptr, nullptr, -1, nullptr, 0);
        launch_moe_forward(d_x.ptr, moe, d_out1.ptr, d_scratch.ptr, M, stream,
                           nullptr, nullptr, nullptr, -1, nullptr, 1);
        HF_CUDA_CHECK(cudaGetLastError());
        HF_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> h_out0(out_count), h_out1(out_count);
        HF_CUDA_CHECK(cudaMemcpy(h_out0.data(), d_out0.ptr, out_count * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(h_out1.data(), d_out1.ptr, out_count * sizeof(float), cudaMemcpyDeviceToHost));
        char label[160];
        std::snprintf(label, sizeof(label), "MoE verify M=%d NT=false vs NT=true", M);
        check_f32_exact(label, h_out0, h_out1);
    }
}

void test_hc_mixer_i8() {
    std::printf("[Test 3] HC INT8 mixer NT=false vs NT=true parity\n");
    cudaStream_t stream = nullptr;
    constexpr int D = ModelConfig::HIDDEN_SIZE; // 2048
    constexpr int R = ModelConfig::HC_RANK;     // 256
    constexpr int FLAT = ModelConfig::HC_FLAT_DIM; // 8192

    DeviceBuffer<half> d_norm(static_cast<size_t>(4) * D);
    DeviceBuffer<int8_t> d_down_i8(static_cast<size_t>(R) * FLAT);
    DeviceBuffer<float> d_down_scale(static_cast<size_t>(R) * 4);
    DeviceBuffer<int8_t> d_up_i8(static_cast<size_t>(FLAT) * R);
    DeviceBuffer<float> d_up_scale(FLAT);
    DeviceBuffer<half> d_inject(static_cast<size_t>(4) * FLAT);

    fill_f16(d_norm.ptr, static_cast<size_t>(4) * D, 301u, 0.25f);
    fill_i8(d_down_i8.ptr, static_cast<size_t>(R) * FLAT, 302u);
    fill_f32_pos(d_down_scale.ptr, static_cast<size_t>(R) * 4, 303u, 0.001f);
    fill_i8(d_up_i8.ptr, static_cast<size_t>(FLAT) * R, 304u);
    fill_f32_pos(d_up_scale.ptr, FLAT, 305u, 0.001f);
    fill_f16(d_inject.ptr, static_cast<size_t>(4) * FLAT, 306u, 0.1f);

    GatedResidualWeights gr{};
    gr.hc_norm_plus1 = d_norm.ptr;
    gr.down_i8 = d_down_i8.ptr;
    gr.down_scale = d_down_scale.ptr;
    gr.up_i8 = d_up_i8.ptr;
    gr.up_scale = d_up_scale.ptr;
    gr.inject = d_inject.ptr;
    gr.has_inject = true;

    DeviceBuffer<uint8_t> d_scratch(16ULL << 20);

    for (int M : {1, 2, 3, 4, 5, 6, 7}) {
        const size_t stream_count = static_cast<size_t>(M) * 4 * D;
        DeviceBuffer<float> d_streams0(stream_count);
        DeviceBuffer<float> d_streams1(stream_count);
        DeviceBuffer<float> d_y_prev(static_cast<size_t>(M) * D);
        DeviceBuffer<float> d_post_prev(static_cast<size_t>(M) * 4);
        fill_f32(d_streams0.ptr, stream_count, 311u + static_cast<uint32_t>(M), 0.25f);
        fill_f32(d_streams1.ptr, stream_count, 311u + static_cast<uint32_t>(M), 0.25f);
        fill_f32(d_y_prev.ptr, static_cast<size_t>(M) * D, 312u, 0.2f);
        fill_f32(d_post_prev.ptr, static_cast<size_t>(M) * 4, 313u, 0.5f);

        DeviceBuffer<half> d_mixed0(static_cast<size_t>(M) * D);
        DeviceBuffer<half> d_mixed1(static_cast<size_t>(M) * D);
        DeviceBuffer<float> d_post0(static_cast<size_t>(M) * 4);
        DeviceBuffer<float> d_post1(static_cast<size_t>(M) * 4);

        launch_gated_residual_mix(d_streams0.ptr, gr, d_y_prev.ptr, d_post_prev.ptr,
                                  d_mixed0.ptr, d_post0.ptr, d_scratch.ptr, nullptr,
                                  M, stream, 0);
        launch_gated_residual_mix(d_streams1.ptr, gr, d_y_prev.ptr, d_post_prev.ptr,
                                  d_mixed1.ptr, d_post1.ptr, d_scratch.ptr, nullptr,
                                  M, stream, 1);
        HF_CUDA_CHECK(cudaGetLastError());
        HF_CUDA_CHECK(cudaDeviceSynchronize());

        const size_t vec_count = static_cast<size_t>(M) * D;
        std::vector<uint16_t> h_mixed0(vec_count), h_mixed1(vec_count);
        HF_CUDA_CHECK(cudaMemcpy(h_mixed0.data(), d_mixed0.ptr, vec_count * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(h_mixed1.data(), d_mixed1.ptr, vec_count * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        char label[160];
        std::snprintf(label, sizeof(label), "HC INT8 mixer M=%d out_mixed_f16", M);
        check_half_exact(label, h_mixed0, h_mixed1);

        std::vector<float> h_post0(static_cast<size_t>(M) * 4), h_post1(static_cast<size_t>(M) * 4);
        HF_CUDA_CHECK(cudaMemcpy(h_post0.data(), d_post0.ptr, h_post0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(h_post1.data(), d_post1.ptr, h_post1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::snprintf(label, sizeof(label), "HC INT8 mixer M=%d out_post_f32", M);
        check_f32_exact(label, h_post0, h_post1);

        std::vector<float> h_streams0(stream_count), h_streams1(stream_count);
        HF_CUDA_CHECK(cudaMemcpy(h_streams0.data(), d_streams0.ptr, stream_count * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(h_streams1.data(), d_streams1.ptr, stream_count * sizeof(float), cudaMemcpyDeviceToHost));
        std::snprintf(label, sizeof(label), "HC INT8 mixer M=%d streams", M);
        check_f32_exact(label, h_streams0, h_streams1);
    }
}

} // namespace

int main() {
    try {
        HF_CUDA_CHECK(cudaSetDevice(0));
        test_dense_exl3_linear();
        test_moe_decode_verify();
        test_hc_mixer_i8();
    } catch (const std::exception& e) {
        std::printf("[FAIL] uncaught exception: %s\n", e.what());
        return 1;
    }
    std::printf("summary: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
