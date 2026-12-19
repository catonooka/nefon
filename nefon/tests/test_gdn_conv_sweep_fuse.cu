// GPU parity tests for Wave-3 W3-8 GDN M=1 Conv1d+Sweep fusion.
//
// Compares fuse_override=0 (baseline path) against fuse_override=1 (fused
// gdn_conv1d_silu_register_sweep_kernel) across 8 sequential M=1 steps:
//   1. Linear decode (speculative_verify=false): conv_state exact match,
//      FP32 gdn_state and out_f32 parity (max_abs_diff < 1e-5, cosine > 0.999999).
//   2. Speculative verify (speculative_verify=true): committed-slot isolation
//      (committed gdn_state/gdn_conv untouched bit-for-bit), working-slot
//      conv_state_w exact match, gdn_state_w/out_f32/replay buffer parity.
//   3. stream_aux overlap path (when stream_aux + events are supplied).
//   4. NEFON_GDN_FUSE_CONV_SWEEP=0 (fuse_override=-1) matches fuse_override=0
//      bit-for-bit.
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
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "arena_allocator.cuh"
#include "kernel_contract.cuh"

using namespace hf;

namespace {

constexpr int kHidden = ModelConfig::HIDDEN_SIZE;       // 2048
constexpr int kGdnQkv = ModelConfig::GDN_QKV_DIM;       // 8192
constexpr int kGdnV   = ModelConfig::GDN_V_DIM;         // 4096
constexpr int kGdnK   = ModelConfig::GDN_K_DIM;         // 2048
constexpr int kHeads  = ModelConfig::GDN_NUM_V_HEADS;   // 32
constexpr int kBits   = 6;
constexpr int kSteps  = 8;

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

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    if (_putenv_s(name, value) != 0) {
        throw std::runtime_error("failed to set env var");
    }
#else
    if (setenv(name, value, 1) != 0) {
        throw std::runtime_error("failed to set env var");
    }
#endif
}

template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;
    size_t count = 0;

    explicit DeviceBuffer(size_t n) : count(n) {
        HF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr), (n == 0 ? 1 : n) * sizeof(T)));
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

std::vector<float> make_f32(size_t n, uint32_t salt, float scale) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = pattern_f(i, salt, scale);
    return v;
}

std::vector<half> make_f16(size_t n, uint32_t salt, float scale) {
    std::vector<half> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = __float2half_rn(pattern_f(i, salt, scale));
    return v;
}

size_t exl3_trellis_words(int K, int N, int bits) {
    return static_cast<size_t>(K / 16) * static_cast<size_t>(N / 16) *
           static_cast<size_t>(16 * bits);
}

std::vector<uint16_t> make_trellis(size_t words, uint32_t salt) {
    std::vector<uint16_t> v(words);
    for (size_t i = 0; i < words; ++i) {
        const uint32_t x = hash_u32(static_cast<uint32_t>(i) * 2654435761u + salt * 97u);
        v[i] = static_cast<uint16_t>(x >> 16);
    }
    return v;
}

std::vector<uint16_t> read_half_bits(const half* d_ptr, size_t n) {
    std::vector<uint16_t> bits(n);
    HF_CUDA_CHECK(cudaMemcpy(bits.data(), d_ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    return bits;
}

float half_bits_to_float(uint16_t bits) {
    half h{};
    std::memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

struct F32Stats {
    size_t bit_diffs = 0;
    float max_abs = 0.0f;
    float cosine = 0.0f;
    bool finite = true;
    bool nonzero = false;
};

F32Stats compare_f32_stats(const std::vector<float>& a, const std::vector<float>& b) {
    F32Stats s;
    const size_t n = std::min(a.size(), b.size());
    double dot = 0.0, norm_a = 0.0, norm_b = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) s.finite = false;
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], sizeof(ua));
        std::memcpy(&ub, &b[i], sizeof(ub));
        if (ua != ub) ++s.bit_diffs;
        s.max_abs = std::max(s.max_abs, std::fabs(a[i] - b[i]));
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        norm_a += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        norm_b += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    s.nonzero = (norm_a > 0.0 && norm_b > 0.0);
    s.cosine = s.nonzero ? static_cast<float>(dot / std::sqrt(norm_a * norm_b)) : 0.0f;
    return s;
}

float compare_half_max_abs(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, size_t& bit_diffs) {
    bit_diffs = 0;
    float max_abs = 0.0f;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) ++bit_diffs;
        const float diff = std::fabs(half_bits_to_float(a[i]) - half_bits_to_float(b[i]));
        max_abs = std::max(max_abs, diff);
    }
    return max_abs;
}

struct SyntheticGdn {
    DeviceBuffer<uint16_t> qkv_tr;
    DeviceBuffer<uint16_t> z_tr;
    DeviceBuffer<uint16_t> out_tr;
    DeviceBuffer<half> qkv_suh, qkv_svh;
    DeviceBuffer<half> z_suh, z_svh;
    DeviceBuffer<half> out_suh, out_svh;
    DeviceBuffer<half> in_a, in_b;
    DeviceBuffer<float> a_log, dt_bias, norm_w;
    DeviceBuffer<half> conv_w;
    GDNWeights gdn{};

    SyntheticGdn()
        : qkv_tr(exl3_trellis_words(kHidden, kGdnQkv, kBits)),
          z_tr(exl3_trellis_words(kHidden, kGdnV, kBits)),
          out_tr(exl3_trellis_words(kGdnV, kHidden, kBits)),
          qkv_suh(kHidden), qkv_svh(kGdnQkv),
          z_suh(kHidden), z_svh(kGdnV),
          out_suh(kGdnV), out_svh(kHidden),
          in_a(kHeads * kHidden), in_b(kHeads * kHidden),
          a_log(kHeads), dt_bias(kHeads), norm_w(ModelConfig::GDN_K_HEAD_DIM),
          conv_w(kGdnQkv * ModelConfig::GDN_CONV_K) {
        qkv_tr.upload(make_trellis(qkv_tr.count, 801u));
        z_tr.upload(make_trellis(z_tr.count, 802u));
        out_tr.upload(make_trellis(out_tr.count, 803u));

        qkv_suh.upload(make_f16(kHidden, 811u, 0.5f));
        qkv_svh.upload(make_f16(kGdnQkv, 812u, 0.5f));
        z_suh.upload(make_f16(kHidden, 813u, 0.5f));
        z_svh.upload(make_f16(kGdnV, 814u, 0.5f));
        out_suh.upload(make_f16(kGdnV, 815u, 0.5f));
        out_svh.upload(make_f16(kHidden, 816u, 0.5f));

        in_a.upload(make_f16(kHeads * kHidden, 821u, 0.12f));
        in_b.upload(make_f16(kHeads * kHidden, 822u, 0.12f));
        conv_w.upload(make_f16(kGdnQkv * ModelConfig::GDN_CONV_K, 825u, 0.15f));

        std::vector<float> h_a_log(kHeads), h_dt_bias(kHeads), h_norm_w(ModelConfig::GDN_K_HEAD_DIM);
        for (int i = 0; i < kHeads; ++i) {
            h_a_log[i] = -2.0f + 0.03f * static_cast<float>(i);
            h_dt_bias[i] = pattern_f(static_cast<size_t>(i), 823u, 0.15f);
        }
        for (int i = 0; i < ModelConfig::GDN_K_HEAD_DIM; ++i) {
            h_norm_w[i] = 1.0f + pattern_f(static_cast<size_t>(i), 824u, 0.25f);
        }
        a_log.upload(h_a_log);
        dt_bias.upload(h_dt_bias);
        norm_w.upload(h_norm_w);

        gdn.in_proj_qkv.trellis = qkv_tr.ptr;
        gdn.in_proj_qkv.suh = qkv_suh.ptr;
        gdn.in_proj_qkv.svh = qkv_svh.ptr;
        gdn.in_proj_qkv.in_features = kHidden;
        gdn.in_proj_qkv.out_features = kGdnQkv;
        gdn.in_proj_qkv.bits = kBits;

        gdn.in_proj_z.trellis = z_tr.ptr;
        gdn.in_proj_z.suh = z_suh.ptr;
        gdn.in_proj_z.svh = z_svh.ptr;
        gdn.in_proj_z.in_features = kHidden;
        gdn.in_proj_z.out_features = kGdnV;
        gdn.in_proj_z.bits = kBits;

        gdn.out_proj.trellis = out_tr.ptr;
        gdn.out_proj.suh = out_suh.ptr;
        gdn.out_proj.svh = out_svh.ptr;
        gdn.out_proj.in_features = kGdnV;
        gdn.out_proj.out_features = kHidden;
        gdn.out_proj.bits = kBits;

        gdn.in_proj_a = in_a.ptr;
        gdn.in_proj_b = in_b.ptr;
        gdn.a_log = a_log.ptr;
        gdn.dt_bias = dt_bias.ptr;
        gdn.conv1d = conv_w.ptr;
        gdn.norm = norm_w.ptr;
    }
};

struct SingleLayerGdnState {
    static constexpr size_t kStateElems = DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
    static constexpr size_t kConvElems  = DualSlotRecurrentState::GDN_LAYER_CONV_HALFS;
    static constexpr size_t kMaxVer     = DualSlotRecurrentState::MAX_VERIFY_TOK;

    DeviceBuffer<float> state0, state1;
    DeviceBuffer<half>  conv0, conv1;
    DeviceBuffer<float> rep_k, rep_v, rep_g, rep_b;
    DeviceBuffer<half>  rep_raw;
    DualSlotRecurrentState view{};

    SingleLayerGdnState()
        : state0(kStateElems), state1(kStateElems),
          conv0(kConvElems), conv1(kConvElems),
          rep_k(kMaxVer * kGdnK),
          rep_v(kMaxVer * kGdnV),
          rep_g(kMaxVer * kHeads),
          rep_b(kMaxVer * kHeads),
          rep_raw(kMaxVer * kGdnQkv) {
        view.gdn_state[0] = state0.ptr;
        view.gdn_state[1] = state1.ptr;
        view.gdn_conv[0]  = conv0.ptr;
        view.gdn_conv[1]  = conv1.ptr;
        view.gdn_replay_k = rep_k.ptr;
        view.gdn_replay_v = rep_v.ptr;
        view.gdn_replay_g = rep_g.ptr;
        view.gdn_replay_beta = rep_b.ptr;
        view.gdn_replay_qkv_raw = rep_raw.ptr;
        view.committed = 0;
        view.working = 1;
    }

    void seed(const std::vector<float>& s0, const std::vector<float>& s1,
              const std::vector<half>& c0, const std::vector<half>& c1) {
        state0.upload(s0);
        state1.upload(s1);
        conv0.upload(c0);
        conv1.upload(c1);
        view.committed = 0;
        view.working = 1;
    }
};

void test_linear_m1_steps(
    const SyntheticGdn& sg,
    cublasHandle_t cublas,
    cudaStream_t stream,
    cudaStream_t stream_aux,
    cudaEvent_t ev_fork,
    cudaEvent_t ev_join,
    const char* tag
) {
    std::printf("[Test] 8 sequential M=1 steps (speculative_verify=false, %s)\n", tag);

    const size_t state_elems = SingleLayerGdnState::kStateElems;
    const size_t conv_elems  = SingleLayerGdnState::kConvElems;
    const auto h_s_init = make_f32(state_elems, 901u, 0.05f);
    const auto h_c_init = make_f16(conv_elems, 902u, 0.12f);

    SingleLayerGdnState st_base, st_fuse;
    st_base.seed(h_s_init, h_s_init, h_c_init, h_c_init);
    st_fuse.seed(h_s_init, h_s_init, h_c_init, h_c_init);

    DeviceBuffer<half> d_x(kHidden);
    DeviceBuffer<float> d_out0(kHidden), d_out1(kHidden);
    DeviceBuffer<uint8_t> d_scratch(64ULL << 20);

    for (int step = 0; step < kSteps; ++step) {
        d_x.upload(make_f16(kHidden, 1000u + static_cast<uint32_t>(step) * 19u, 0.25f));

        launch_gdn_forward(
            d_x.ptr, sg.gdn, 0, st_base.view, /*speculative_verify=*/false,
            d_out0.ptr, d_scratch.ptr, cublas, 1, stream,
            stream_aux, ev_fork, ev_join,
            nullptr, false, 0xFFFFFFFFu, nullptr, nullptr, nullptr, nullptr,
            /*fuse_override=*/0);

        launch_gdn_forward(
            d_x.ptr, sg.gdn, 0, st_fuse.view, /*speculative_verify=*/false,
            d_out1.ptr, d_scratch.ptr, cublas, 1, stream,
            stream_aux, ev_fork, ev_join,
            nullptr, false, 0xFFFFFFFFu, nullptr, nullptr, nullptr, nullptr,
            /*fuse_override=*/1);

        HF_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> out0(kHidden), out1(kHidden);
        d_out0.download(out0);
        d_out1.download(out1);
        const auto out_s = compare_f32_stats(out0, out1);

        size_t conv_bdiffs = 0;
        const float conv_max = compare_half_max_abs(
            read_half_bits(st_base.conv0.ptr, conv_elems),
            read_half_bits(st_fuse.conv0.ptr, conv_elems),
            conv_bdiffs);

        char lbl[160];
        std::snprintf(lbl, sizeof(lbl), "%s step %d conv_state exact (diff=%.6g, bdiffs=%zu)",
                      tag, step, conv_max, conv_bdiffs);
        check(conv_max < 1e-6f && conv_max == 0.0f, lbl);

        std::snprintf(lbl, sizeof(lbl), "%s step %d out_f32 parity (max_abs=%.6g, cos=%.8f)",
                      tag, step, out_s.max_abs, out_s.cosine);
        check(out_s.finite && out_s.nonzero && out_s.max_abs < 1e-5f && out_s.cosine > 0.999999f, lbl);
    }

    std::vector<float> s0(state_elems), s1(state_elems);
    st_base.state0.download(s0);
    st_fuse.state0.download(s1);
    const auto st_s = compare_f32_stats(s0, s1);

    char lbl[160];
    std::snprintf(lbl, sizeof(lbl), "%s final gdn_state parity (max_abs=%.6g, cos=%.8f)",
                  tag, st_s.max_abs, st_s.cosine);
    check(st_s.finite && st_s.nonzero && st_s.max_abs < 1e-5f && st_s.cosine > 0.999999f, lbl);
}

void test_speculative_verify_m1_steps(const SyntheticGdn& sg, cublasHandle_t cublas, cudaStream_t stream) {
    std::printf("[Test] 8 sequential M=1 steps (speculative_verify=true working-slot isolation)\n");

    const size_t state_elems = SingleLayerGdnState::kStateElems;
    const size_t conv_elems  = SingleLayerGdnState::kConvElems;
    const auto h_s0 = make_f32(state_elems, 1101u, 0.05f);
    const auto h_s1 = make_f32(state_elems, 1102u, 0.09f);
    const auto h_c0 = make_f16(conv_elems, 1103u, 0.12f);
    const auto h_c1 = make_f16(conv_elems, 1104u, 0.21f);

    SingleLayerGdnState st_base, st_fuse;
    st_base.seed(h_s0, h_s1, h_c0, h_c1);
    st_fuse.seed(h_s0, h_s1, h_c0, h_c1);

    DeviceBuffer<half> d_x(kHidden);
    DeviceBuffer<float> d_out0(kHidden), d_out1(kHidden);
    DeviceBuffer<uint8_t> d_scratch(64ULL << 20);

    for (int step = 0; step < kSteps; ++step) {
        const int c_slot = st_base.view.committed;
        const int w_slot = st_base.view.working;

        std::vector<float> base_c_state_before(state_elems), fuse_c_state_before(state_elems);
        HF_CUDA_CHECK(cudaMemcpy(base_c_state_before.data(), st_base.view.gdn_state[c_slot],
                                 state_elems * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(fuse_c_state_before.data(), st_fuse.view.gdn_state[c_slot],
                                 state_elems * sizeof(float), cudaMemcpyDeviceToHost));
        const auto base_c_conv_before = read_half_bits(st_base.view.gdn_conv[c_slot], conv_elems);
        const auto fuse_c_conv_before = read_half_bits(st_fuse.view.gdn_conv[c_slot], conv_elems);

        d_x.upload(make_f16(kHidden, 1200u + static_cast<uint32_t>(step) * 23u, 0.25f));

        launch_gdn_forward(
            d_x.ptr, sg.gdn, 0, st_base.view, /*speculative_verify=*/true,
            d_out0.ptr, d_scratch.ptr, cublas, 1, stream,
            nullptr, nullptr, nullptr,
            nullptr, false, 0xFFFFFFFFu, nullptr, nullptr, nullptr, nullptr,
            /*fuse_override=*/0);

        launch_gdn_forward(
            d_x.ptr, sg.gdn, 0, st_fuse.view, /*speculative_verify=*/true,
            d_out1.ptr, d_scratch.ptr, cublas, 1, stream,
            nullptr, nullptr, nullptr,
            nullptr, false, 0xFFFFFFFFu, nullptr, nullptr, nullptr, nullptr,
            /*fuse_override=*/1);

        HF_CUDA_CHECK(cudaDeviceSynchronize());

        // 1. Committed slot must remain bit-for-bit untouched on both baseline & fused.
        std::vector<float> base_c_state_after(state_elems), fuse_c_state_after(state_elems);
        HF_CUDA_CHECK(cudaMemcpy(base_c_state_after.data(), st_base.view.gdn_state[c_slot],
                                 state_elems * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(fuse_c_state_after.data(), st_fuse.view.gdn_state[c_slot],
                                 state_elems * sizeof(float), cudaMemcpyDeviceToHost));
        const auto base_c_conv_after = read_half_bits(st_base.view.gdn_conv[c_slot], conv_elems);
        const auto fuse_c_conv_after = read_half_bits(st_fuse.view.gdn_conv[c_slot], conv_elems);

        const bool committed_untouched =
            (std::memcmp(base_c_state_before.data(), base_c_state_after.data(), state_elems * sizeof(float)) == 0) &&
            (std::memcmp(fuse_c_state_before.data(), fuse_c_state_after.data(), state_elems * sizeof(float)) == 0) &&
            (base_c_conv_before == base_c_conv_after) &&
            (fuse_c_conv_before == fuse_c_conv_after);
        char lbl[160];
        std::snprintf(lbl, sizeof(lbl), "verify step %d committed gdn_state/conv_state untouched", step);
        check(committed_untouched, lbl);

        // 2. Working conv_state_w exact match.
        size_t conv_w_bdiffs = 0;
        const float conv_w_max = compare_half_max_abs(
            read_half_bits(st_base.view.gdn_conv[w_slot], conv_elems),
            read_half_bits(st_fuse.view.gdn_conv[w_slot], conv_elems),
            conv_w_bdiffs);
        std::snprintf(lbl, sizeof(lbl), "verify step %d conv_state_w exact (diff=%.6g, bdiffs=%zu)",
                      step, conv_w_max, conv_w_bdiffs);
        check(conv_w_max < 1e-6f && conv_w_max == 0.0f, lbl);

        // 3. Working gdn_state_w and out_f32 parity.
        std::vector<float> ws0(state_elems), ws1(state_elems), out0(kHidden), out1(kHidden);
        HF_CUDA_CHECK(cudaMemcpy(ws0.data(), st_base.view.gdn_state[w_slot],
                                 state_elems * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(ws1.data(), st_fuse.view.gdn_state[w_slot],
                                 state_elems * sizeof(float), cudaMemcpyDeviceToHost));
        d_out0.download(out0);
        d_out1.download(out1);
        const auto ws_s = compare_f32_stats(ws0, ws1);
        const auto out_s = compare_f32_stats(out0, out1);

        std::snprintf(lbl, sizeof(lbl), "verify step %d out_f32 parity (max_abs=%.6g, cos=%.8f)",
                      step, out_s.max_abs, out_s.cosine);
        check(out_s.finite && out_s.nonzero && out_s.max_abs < 1e-5f && out_s.cosine > 0.999999f, lbl);

        std::snprintf(lbl, sizeof(lbl), "verify step %d gdn_state_w parity (max_abs=%.6g, cos=%.8f)",
                      step, ws_s.max_abs, ws_s.cosine);
        check(ws_s.finite && ws_s.nonzero && ws_s.max_abs < 1e-5f && ws_s.cosine > 0.999999f, lbl);

        // 4. Speculative replay buffers parity (raw, k, v, g, beta).
        size_t raw_bdiffs = 0;
        const float raw_max = compare_half_max_abs(
            read_half_bits(st_base.rep_raw.ptr, kGdnQkv),
            read_half_bits(st_fuse.rep_raw.ptr, kGdnQkv),
            raw_bdiffs);
        std::vector<float> rk0(kGdnK), rk1(kGdnK), rv0(kGdnV), rv1(kGdnV);
        std::vector<float> rg0(kHeads), rg1(kHeads), rb0(kHeads), rb1(kHeads);
        HF_CUDA_CHECK(cudaMemcpy(rk0.data(), st_base.rep_k.ptr, kGdnK * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(rk1.data(), st_fuse.rep_k.ptr, kGdnK * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(rv0.data(), st_base.rep_v.ptr, kGdnV * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(rv1.data(), st_fuse.rep_v.ptr, kGdnV * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(rg0.data(), st_base.rep_g.ptr, kHeads * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(rg1.data(), st_fuse.rep_g.ptr, kHeads * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(rb0.data(), st_base.rep_b.ptr, kHeads * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(rb1.data(), st_fuse.rep_b.ptr, kHeads * sizeof(float), cudaMemcpyDeviceToHost));

        const auto rk_s = compare_f32_stats(rk0, rk1);
        const auto rv_s = compare_f32_stats(rv0, rv1);
        const auto rg_s = compare_f32_stats(rg0, rg1);
        const auto rb_s = compare_f32_stats(rb0, rb1);
        std::snprintf(lbl, sizeof(lbl), "verify step %d replay buffers parity (raw=%zu rk=%.6g rv=%.6g)",
                      step, raw_bdiffs, rk_s.max_abs, rv_s.max_abs);
        check(raw_max == 0.0f && raw_bdiffs == 0 &&
              rk_s.max_abs < 1e-5f && rv_s.max_abs < 1e-5f &&
              rg_s.max_abs < 1e-5f && rb_s.max_abs < 1e-5f, lbl);

        // Commit working -> committed for next sequential step (exercises 0->1 and 1->0).
        std::swap(st_base.view.committed, st_base.view.working);
        std::swap(st_fuse.view.committed, st_fuse.view.working);
    }
}

void test_env_toggle_parity(const SyntheticGdn& sg, cublasHandle_t cublas, cudaStream_t stream) {
    std::printf("[Test] NEFON_GDN_FUSE_CONV_SWEEP=0 (fuse_override=-1) bit-for-bit vs fuse_override=0\n");

    const size_t state_elems = SingleLayerGdnState::kStateElems;
    const size_t conv_elems  = SingleLayerGdnState::kConvElems;
    const auto h_s0 = make_f32(state_elems, 1401u, 0.05f);
    const auto h_s1 = make_f32(state_elems, 1402u, 0.05f);
    const auto h_c0 = make_f16(conv_elems, 1403u, 0.12f);
    const auto h_c1 = make_f16(conv_elems, 1404u, 0.12f);

    DeviceBuffer<half> d_x(kHidden);
    d_x.upload(make_f16(kHidden, 1405u, 0.25f));
    DeviceBuffer<float> d_out0(kHidden), d_out_env(kHidden);
    DeviceBuffer<uint8_t> d_scratch(64ULL << 20);

    // Must be set before the first fuse_override=-1 invocation in this process.
    set_env_var("NEFON_GDN_FUSE_CONV_SWEEP", "0");

    for (int mode = 0; mode < 2; ++mode) {
        const bool spec_verify = (mode == 1);
        SingleLayerGdnState st_ovr, st_env;
        st_ovr.seed(h_s0, h_s1, h_c0, h_c1);
        st_env.seed(h_s0, h_s1, h_c0, h_c1);

        launch_gdn_forward(
            d_x.ptr, sg.gdn, 0, st_ovr.view, spec_verify,
            d_out0.ptr, d_scratch.ptr, cublas, 1, stream,
            nullptr, nullptr, nullptr,
            nullptr, false, 0xFFFFFFFFu, nullptr, nullptr, nullptr, nullptr,
            /*fuse_override=*/0);

        launch_gdn_forward(
            d_x.ptr, sg.gdn, 0, st_env.view, spec_verify,
            d_out_env.ptr, d_scratch.ptr, cublas, 1, stream,
            nullptr, nullptr, nullptr,
            nullptr, false, 0xFFFFFFFFu, nullptr, nullptr, nullptr, nullptr,
            /*fuse_override=*/-1);

        HF_CUDA_CHECK(cudaDeviceSynchronize());

        const int chk_slot = spec_verify ? st_ovr.view.working : st_ovr.view.committed;
        std::vector<float> out0(kHidden), out_e(kHidden);
        d_out0.download(out0);
        d_out_env.download(out_e);
        const auto out_s = compare_f32_stats(out0, out_e);

        std::vector<float> s0(state_elems), se(state_elems);
        HF_CUDA_CHECK(cudaMemcpy(s0.data(), st_ovr.view.gdn_state[chk_slot],
                                 state_elems * sizeof(float), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(se.data(), st_env.view.gdn_state[chk_slot],
                                 state_elems * sizeof(float), cudaMemcpyDeviceToHost));
        const auto st_s = compare_f32_stats(s0, se);

        size_t conv_bdiffs = 0;
        (void)compare_half_max_abs(
            read_half_bits(st_ovr.view.gdn_conv[chk_slot], conv_elems),
            read_half_bits(st_env.view.gdn_conv[chk_slot], conv_elems),
            conv_bdiffs);

        char lbl[160];
        std::snprintf(lbl, sizeof(lbl), "NEFON_GDN_FUSE_CONV_SWEEP=0 (%s) bit-for-bit match",
                      spec_verify ? "verify" : "linear");
        check(out_s.bit_diffs == 0 && st_s.bit_diffs == 0 && conv_bdiffs == 0, lbl);
    }
}

} // namespace

int main() {
    try {
        HF_CUDA_CHECK(cudaSetDevice(0));
        cudaStream_t stream = nullptr;
        CublasHandle cublas;
        SyntheticGdn sg;

        test_linear_m1_steps(sg, cublas.handle, stream, nullptr, nullptr, nullptr, "single-stream");

        cudaStream_t stream_aux = nullptr;
        cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
        HF_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_aux, cudaStreamNonBlocking));
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
        test_linear_m1_steps(sg, cublas.handle, stream, stream_aux, ev_fork, ev_join, "stream_aux");
        HF_CUDA_CHECK(cudaEventDestroy(ev_fork));
        HF_CUDA_CHECK(cudaEventDestroy(ev_join));
        HF_CUDA_CHECK(cudaStreamDestroy(stream_aux));

        test_speculative_verify_m1_steps(sg, cublas.handle, stream);
        test_env_toggle_parity(sg, cublas.handle, stream);
    } catch (const std::exception& e) {
        std::printf("[FAIL] uncaught exception: %s\n", e.what());
        return 1;
    }
    std::printf("summary: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
