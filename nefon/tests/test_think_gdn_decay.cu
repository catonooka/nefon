// Think-scoped GDN log-decay control unit tests (arXiv:2611.40077).
// Verifies:
//  1. nullptr shift vs *shift == 0.0f is bit-exact on M=1 fused/non-fused and
//     M=4 speculative-verify GDN kernels (output + FP32 recurrent state).
//  2. shift = ln(1.5f) matches an independent CPU FP32 decay reference
//     (max_abs_diff < 1e-4), decays state strictly faster, and changes scaling.
//  3. Resetting the device shift back to 0.0f restores the exact baseline rate
//     on the next step.
//  4. Prefill (M=16) ignores the shift and stays bit-exact vs baseline.
// Needs a CUDA/HIP GPU; does not load model weights.
#include "kernel_contract.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using namespace hf;

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char* what) {
    if (ok) {
        ++g_pass;
        std::printf("  [PASS] %s\n", what);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what);
    }
}

template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;
    size_t count = 0;

    explicit DeviceBuffer(size_t n) : count(n) {
        const size_t bytes = std::max<size_t>(1, n) * sizeof(T);
        HF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr), bytes));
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
    x *= 0x846ca68bu;
    x ^= x >> 16;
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

struct CompareStats {
    size_t bit_diffs = 0;
    float max_abs = 0.0f;
};

CompareStats compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    CompareStats s;
    const size_t n = std::min(a.size(), b.size());
    if (a.size() != b.size()) ++s.bit_diffs;
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], sizeof(ua));
        std::memcpy(&ub, &b[i], sizeof(ub));
        if (ua != ub) ++s.bit_diffs;
        s.max_abs = std::max(s.max_abs, std::fabs(a[i] - b[i]));
    }
    return s;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    return compare_f32(a, b).max_abs;
}

double l2_norm(const std::vector<float>& v) {
    double sum = 0.0;
    for (float x : v) sum += static_cast<double>(x) * static_cast<double>(x);
    return std::sqrt(sum);
}

constexpr int kHidden = ModelConfig::HIDDEN_SIZE;  // 2048
constexpr int kGdnQkv = ModelConfig::GDN_QKV_DIM;  // 8192
constexpr int kGdnV = ModelConfig::GDN_V_DIM;      // 4096
constexpr int kHeads = ModelConfig::GDN_NUM_V_HEADS;
constexpr int kHeadDim = ModelConfig::GDN_V_HEAD_DIM;
constexpr int kLayerState = DualSlotRecurrentState::GDN_LAYER_STATE_FLOATS;
constexpr int kLayerConv = DualSlotRecurrentState::GDN_LAYER_CONV_HALFS;
constexpr int kMaxVerify = DualSlotRecurrentState::MAX_VERIFY_TOK;

struct GdnTestState {
    DeviceBuffer<float> state0;
    DeviceBuffer<float> state1;
    DeviceBuffer<half> conv0;
    DeviceBuffer<half> conv1;
    DeviceBuffer<float> replay_k;
    DeviceBuffer<float> replay_v;
    DeviceBuffer<float> replay_g;
    DeviceBuffer<float> replay_beta;
    DeviceBuffer<half> replay_raw;

    explicit GdnTestState(float state_fill_scale, bool zero_state)
        : state0(kLayerState), state1(kLayerState), conv0(kLayerConv), conv1(kLayerConv),
          replay_k(static_cast<size_t>(kMaxVerify) * ModelConfig::GDN_K_DIM),
          replay_v(static_cast<size_t>(kMaxVerify) * ModelConfig::GDN_V_DIM),
          replay_g(static_cast<size_t>(kMaxVerify) * kHeads),
          replay_beta(static_cast<size_t>(kMaxVerify) * kHeads),
          replay_raw(static_cast<size_t>(kMaxVerify) * kGdnQkv) {
        std::vector<float> s0(state0.count, 0.0f);
        std::vector<float> s1(state1.count, 0.0f);
        std::vector<half> c0(conv0.count, __float2half(0.0f));
        std::vector<half> c1(conv1.count, __float2half(0.0f));
        if (!zero_state) {
            s0 = make_f32(state0.count, 441u, state_fill_scale);
            s1 = make_f32(state1.count, 442u, state_fill_scale);
            c0 = make_f16(conv0.count, 443u, 0.1f);
            c1 = make_f16(conv1.count, 444u, 0.1f);
        }
        state0.upload(s0);
        state1.upload(s1);
        conv0.upload(c0);
        conv1.upload(c1);
    }

    void bind(DualSlotRecurrentState& st) {
        st = DualSlotRecurrentState{};
        st.gdn_state[0] = state0.ptr;
        st.gdn_state[1] = state1.ptr;
        st.gdn_conv[0] = conv0.ptr;
        st.gdn_conv[1] = conv1.ptr;
        st.gdn_replay_k = replay_k.ptr;
        st.gdn_replay_v = replay_v.ptr;
        st.gdn_replay_g = replay_g.ptr;
        st.gdn_replay_beta = replay_beta.ptr;
        st.gdn_replay_qkv_raw = replay_raw.ptr;
        st.committed = 0;
        st.working = 1;
    }
};

void run_gdn_layer(const half* x, const GDNWeights& gdn, DualSlotRecurrentState& st,
                   float* out, void* scratch, cublasHandle_t cublas, int M,
                   cudaStream_t stream, bool speculative_verify,
                   cudaStream_t stream_aux, cudaEvent_t ev_fork, cudaEvent_t ev_join,
                   const float* d_gdn_log_decay_shift) {
    launch_gdn_forward(
        x, gdn, /*gdn_ord=*/0, st, speculative_verify, out, scratch, cublas, M, stream,
        stream_aux, ev_fork, ev_join,
        /*photon_gate=*/nullptr, /*reset_per_64=*/false, 0xFFFFFFFFu,
        /*s_anchor_layer_f16=*/nullptr, /*d_branch_b_idx=*/nullptr,
        /*batch_gdn_state_ptrs=*/nullptr, /*batch_gdn_conv_ptrs=*/nullptr,
        d_gdn_log_decay_shift);
}

// Independent CPU FP32 reference for the M=1, x=0, conv_state=0 path:
// q/k/v/z=0, a_proj=b_proj=0 => gate g = -exp(a_log + shift) * softplus(dt_bias),
// state S1 = exp(g) * S0 per V-head, and output is exactly zero.
std::vector<float> cpu_zero_input_state_ref(const std::vector<float>& s0,
                                           const std::vector<float>& a_log,
                                           const std::vector<float>& dt_bias,
                                           float shift) {
    std::vector<float> out(s0.size(), 0.0f);
    const size_t head_elems = static_cast<size_t>(kHeadDim) * kHeadDim;
    for (int h = 0; h < kHeads; ++h) {
        const float av = dt_bias[h];
        const float sp = (av > 20.0f) ? av : std::log1p(std::exp(av));
        const float a_val_log = a_log[h] + shift;
        const float g = -std::exp(a_val_log) * sp;
        const float alpha = std::exp(g);
        const size_t base = static_cast<size_t>(h) * head_elems;
        for (size_t i = 0; i < head_elems; ++i) out[base + i] = alpha * s0[base + i];
    }
    return out;
}

void test_think_gdn_decay() {
    std::printf("[Test] Think-scoped GDN log-decay control\n");
    cudaStream_t stream = nullptr;
    constexpr int kBits = 6;

    // Synthetic 6-bpw GDN weights (same layout/helpers as test_hip_fused_parity).
    const size_t qkv_words = exl3_trellis_words(kHidden, kGdnQkv, kBits);
    const size_t z_words = exl3_trellis_words(kHidden, kGdnV, kBits);
    const size_t out_words = exl3_trellis_words(kGdnV, kHidden, kBits);

    DeviceBuffer<uint16_t> d_qkv_tr(qkv_words);
    DeviceBuffer<uint16_t> d_z_tr(z_words);
    DeviceBuffer<uint16_t> d_out_tr(out_words);
    d_qkv_tr.upload(make_trellis(qkv_words, 401u));
    d_z_tr.upload(make_trellis(z_words, 402u));
    d_out_tr.upload(make_trellis(out_words, 403u));

    DeviceBuffer<half> d_qkv_suh(kHidden);
    DeviceBuffer<half> d_qkv_svh(kGdnQkv);
    DeviceBuffer<half> d_z_suh(kHidden);
    DeviceBuffer<half> d_z_svh(kGdnV);
    DeviceBuffer<half> d_out_suh(kGdnV);
    DeviceBuffer<half> d_out_svh(kHidden);
    d_qkv_suh.upload(make_f16(kHidden, 411u, 0.5f));
    d_qkv_svh.upload(make_f16(kGdnQkv, 412u, 0.5f));
    d_z_suh.upload(make_f16(kHidden, 413u, 0.5f));
    d_z_svh.upload(make_f16(kGdnV, 414u, 0.5f));
    d_out_suh.upload(make_f16(kGdnV, 415u, 0.5f));
    d_out_svh.upload(make_f16(kHidden, 416u, 0.5f));

    GDNWeights gdn{};
    gdn.in_proj_qkv.trellis = d_qkv_tr.ptr;
    gdn.in_proj_qkv.suh = d_qkv_suh.ptr;
    gdn.in_proj_qkv.svh = d_qkv_svh.ptr;
    gdn.in_proj_qkv.in_features = kHidden;
    gdn.in_proj_qkv.out_features = kGdnQkv;
    gdn.in_proj_qkv.bits = kBits;

    gdn.in_proj_z.trellis = d_z_tr.ptr;
    gdn.in_proj_z.suh = d_z_suh.ptr;
    gdn.in_proj_z.svh = d_z_svh.ptr;
    gdn.in_proj_z.in_features = kHidden;
    gdn.in_proj_z.out_features = kGdnV;
    gdn.in_proj_z.bits = kBits;

    gdn.out_proj.trellis = d_out_tr.ptr;
    gdn.out_proj.suh = d_out_suh.ptr;
    gdn.out_proj.svh = d_out_svh.ptr;
    gdn.out_proj.in_features = kGdnV;
    gdn.out_proj.out_features = kHidden;
    gdn.out_proj.bits = kBits;

    DeviceBuffer<half> d_in_a(32 * kHidden);
    DeviceBuffer<half> d_in_b(32 * kHidden);
    DeviceBuffer<float> d_a_log(32);
    DeviceBuffer<float> d_dt_bias(32);
    DeviceBuffer<half> d_conv_w(kGdnQkv * ModelConfig::GDN_CONV_K);
    DeviceBuffer<float> d_norm_w(ModelConfig::GDN_K_HEAD_DIM);
    d_in_a.upload(make_f16(32 * kHidden, 421u, 0.12f));
    d_in_b.upload(make_f16(32 * kHidden, 422u, 0.12f));

    std::vector<float> h_a_log(32), h_dt_bias(32), h_norm_w(ModelConfig::GDN_K_HEAD_DIM);
    for (int i = 0; i < 32; ++i) {
        h_a_log[i] = -2.0f + 0.02f * static_cast<float>(i);
        h_dt_bias[i] = pattern_f(static_cast<size_t>(i), 423u, 0.1f);
    }
    for (int i = 0; i < ModelConfig::GDN_K_HEAD_DIM; ++i) {
        h_norm_w[i] = 1.0f + pattern_f(static_cast<size_t>(i), 424u, 0.25f);
    }
    d_a_log.upload(h_a_log);
    d_dt_bias.upload(h_dt_bias);
    d_norm_w.upload(h_norm_w);
    d_conv_w.upload(make_f16(kGdnQkv * ModelConfig::GDN_CONV_K, 425u, 0.08f));

    gdn.in_proj_a = d_in_a.ptr;
    gdn.in_proj_b = d_in_b.ptr;
    gdn.a_log = d_a_log.ptr;
    gdn.dt_bias = d_dt_bias.ptr;
    gdn.conv1d = d_conv_w.ptr;
    gdn.norm = d_norm_w.ptr;

    // Inputs: x=0 for the analytic decay reference; nonzero for kernel parity.
    const std::vector<half> h_x_zero = make_f16(static_cast<size_t>(16) * kHidden, 431u, 0.0f);
    const std::vector<half> h_x_nz = make_f16(static_cast<size_t>(16) * kHidden, 432u, 0.2f);
    DeviceBuffer<half> d_x_zero(h_x_zero.size());
    DeviceBuffer<half> d_x_nz(h_x_nz.size());
    d_x_zero.upload(h_x_zero);
    d_x_nz.upload(h_x_nz);

    DeviceBuffer<float> d_out0(static_cast<size_t>(16) * kHidden);
    DeviceBuffer<float> d_out1(static_cast<size_t>(16) * kHidden);
    DeviceBuffer<uint8_t> d_scratch(340ULL << 20);
    DeviceBuffer<float> d_shift(1);
    CublasHandle cublas;

    cudaStream_t aux_stream = nullptr;
    cudaEvent_t ev_fork = nullptr;
    cudaEvent_t ev_join = nullptr;
#if !defined(__HIP_PLATFORM_AMD__)
    HF_CUDA_CHECK(cudaStreamCreateWithFlags(&aux_stream, cudaStreamNonBlocking));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
#endif

    const float kShift = std::log(1.5f);

    // ------------------------------------------------------------------------
    // 1. nullptr shift vs *shift == 0.0f: bit-exact on M=1 fused/non-fused and
    //    M=4 speculative-verify kernels.
    // ------------------------------------------------------------------------
    {
        const std::vector<float> h_zero_shift(1, 0.0f);
        d_shift.upload(h_zero_shift);

        // M=1 fused decode path (fused conv + fused in_proj_a/b sweep).
        {
            GdnTestState st_a(0.05f, false), st_b(0.05f, false);
            DualSlotRecurrentState a{}, b{};
            st_a.bind(a);
            st_b.bind(b);
            const size_t out_n = static_cast<size_t>(1) * kHidden;
            run_gdn_layer(d_x_nz.ptr, gdn, a, d_out0.ptr, d_scratch.ptr, cublas.handle,
                          1, stream, false, nullptr, nullptr, nullptr, nullptr);
            run_gdn_layer(d_x_nz.ptr, gdn, b, d_out1.ptr, d_scratch.ptr, cublas.handle,
                          1, stream, false, nullptr, nullptr, nullptr, d_shift.ptr);
            HF_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> out_a(out_n), out_b(out_n);
            std::vector<float> st_a_h(kLayerState), st_b_h(kLayerState);
            d_out0.download(out_a);
            d_out1.download(out_b);
            st_a.state0.download(st_a_h);
            st_b.state0.download(st_b_h);
            const auto os = compare_f32(out_a, out_b);
            const auto ss = compare_f32(st_a_h, st_b_h);
            check(os.bit_diffs == 0 && os.max_abs == 0.0f,
                  "M=1 fused decode nullptr vs *shift=0 out bit-exact");
            check(ss.bit_diffs == 0 && ss.max_abs == 0.0f,
                  "M=1 fused decode nullptr vs *shift=0 state bit-exact");
        }

        // M=1 non-fused verify-config path: separate conv1d + (CUDA overlap) gate kernel.
        {
            GdnTestState st_a(0.05f, false), st_b(0.05f, false);
            DualSlotRecurrentState a{}, b{};
            st_a.bind(a);
            st_b.bind(b);
            const size_t out_n = static_cast<size_t>(1) * kHidden;
            run_gdn_layer(d_x_nz.ptr, gdn, a, d_out0.ptr, d_scratch.ptr, cublas.handle,
                          1, stream, true, aux_stream, ev_fork, ev_join, nullptr);
            run_gdn_layer(d_x_nz.ptr, gdn, b, d_out1.ptr, d_scratch.ptr, cublas.handle,
                          1, stream, true, aux_stream, ev_fork, ev_join, d_shift.ptr);
            HF_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> out_a(out_n), out_b(out_n);
            std::vector<float> st_a_h(kLayerState), st_b_h(kLayerState);
            d_out0.download(out_a);
            d_out1.download(out_b);
            st_a.state1.download(st_a_h);
            st_b.state1.download(st_b_h);
            const auto os = compare_f32(out_a, out_b);
            const auto ss = compare_f32(st_a_h, st_b_h);
            check(os.bit_diffs == 0 && os.max_abs == 0.0f,
                  "M=1 non-fused decode nullptr vs *shift=0 out bit-exact");
            check(ss.bit_diffs == 0 && ss.max_abs == 0.0f,
                  "M=1 non-fused decode nullptr vs *shift=0 state bit-exact");
        }

        // M=4 speculative verify kernels (committed -> working + replay capture).
        {
            GdnTestState st_a(0.05f, false), st_b(0.05f, false);
            DualSlotRecurrentState a{}, b{};
            st_a.bind(a);
            st_b.bind(b);
            const size_t out_n = static_cast<size_t>(4) * kHidden;
            run_gdn_layer(d_x_nz.ptr, gdn, a, d_out0.ptr, d_scratch.ptr, cublas.handle,
                          4, stream, true, nullptr, nullptr, nullptr, nullptr);
            run_gdn_layer(d_x_nz.ptr, gdn, b, d_out1.ptr, d_scratch.ptr, cublas.handle,
                          4, stream, true, nullptr, nullptr, nullptr, d_shift.ptr);
            HF_CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> out_a(out_n), out_b(out_n);
            std::vector<float> st_a_h(kLayerState), st_b_h(kLayerState);
            d_out0.download(out_a);
            d_out1.download(out_b);
            st_a.state1.download(st_a_h);
            st_b.state1.download(st_b_h);
            const auto os = compare_f32(out_a, out_b);
            const auto ss = compare_f32(st_a_h, st_b_h);
            check(os.bit_diffs == 0 && os.max_abs == 0.0f,
                  "M=4 verify nullptr vs *shift=0 out bit-exact");
            check(ss.bit_diffs == 0 && ss.max_abs == 0.0f,
                  "M=4 verify nullptr vs *shift=0 state bit-exact");
        }
    }

    // ------------------------------------------------------------------------
    // 2. *shift = ln(1.5f): CPU FP32 reference + strictly faster decay +
    //    distinct scaling, and reset-to-0 on next step restores baseline rate.
    // ------------------------------------------------------------------------
    {
        std::vector<float> h_shift(1, kShift);
        d_shift.upload(h_shift);
        GdnTestState st_k(0.05f, false), st_b(0.05f, false);
        // Zero conv state is required for the x=0 analytic reference.
        {
            std::vector<half> cz(kLayerConv, __float2half(0.0f));
            st_k.conv0.upload(cz);
            st_b.conv0.upload(cz);
        }
        std::vector<float> s0(kLayerState);
        st_k.state0.download(s0);
        st_b.state0.download(s0);

        DualSlotRecurrentState sk{}, sb{};
        st_k.bind(sk);
        st_b.bind(sb);
        const size_t out_n = static_cast<size_t>(1) * kHidden;
        run_gdn_layer(d_x_zero.ptr, gdn, sk, d_out0.ptr, d_scratch.ptr, cublas.handle,
                      1, stream, false, nullptr, nullptr, nullptr, d_shift.ptr);
        run_gdn_layer(d_x_zero.ptr, gdn, sb, d_out1.ptr, d_scratch.ptr, cublas.handle,
                      1, stream, false, nullptr, nullptr, nullptr, nullptr);
        HF_CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> out_k(out_n), out_b(out_n);
        std::vector<float> s1_k(kLayerState), s1_b(kLayerState);
        d_out0.download(out_k);
        d_out1.download(out_b);
        st_k.state0.download(s1_k);
        st_b.state0.download(s1_b);

        const auto ref_k = cpu_zero_input_state_ref(s0, h_a_log, h_dt_bias, kShift);
        const auto ref_b = cpu_zero_input_state_ref(s0, h_a_log, h_dt_bias, 0.0f);
        const std::vector<float> zero_out(out_n, 0.0f);
        check(max_abs_diff(s1_k, ref_k) < 1e-4f,
              "shift=ln(1.5) updated FP32 gdn_state matches CPU FP32 reference (<1e-4)");
        check(max_abs_diff(out_k, zero_out) < 1e-4f,
              "shift=ln(1.5) GDN output matches CPU FP32 reference (<1e-4)");
        check(max_abs_diff(s1_b, ref_b) < 1e-4f,
              "baseline updated FP32 gdn_state matches CPU FP32 reference (<1e-4)");
        check(l2_norm(s1_k) < l2_norm(s1_b),
              "shift=ln(1.5) strictly faster decay: ||S_kappa||_F < ||S_base||_F");
        check(compare_f32(s1_k, s1_b).max_abs > 1e-4f &&
                  compare_f32(out_k, out_b).bit_diffs == 0,
              "shift=ln(1.5) has distinct log-decay scaling from baseline");

        // Reset the device scalar to 0.0f and run the next step on the shifted state:
        // its decay factor must match the exact CPU baseline alpha (next step restored).
        std::vector<float> h_zero_shift(1, 0.0f);
        d_shift.upload(h_zero_shift);
        run_gdn_layer(d_x_zero.ptr, gdn, sk, d_out0.ptr, d_scratch.ptr, cublas.handle,
                      1, stream, false, nullptr, nullptr, nullptr, d_shift.ptr);
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> s2_k(kLayerState);
        st_k.state0.download(s2_k);
        // Expected: baseline alpha (shift=0) applied to the shifted state s1_k.
        std::vector<float> s1_k_cpu(s1_k.size());
        // Use CPU baseline factor relative to s1_k by applying alpha_base per head.
        const size_t head_elems = static_cast<size_t>(kHeadDim) * kHeadDim;
        for (int h = 0; h < kHeads; ++h) {
            const float av = h_dt_bias[h];
            const float sp = (av > 20.0f) ? av : std::log1p(std::exp(av));
            const float g = -std::exp(h_a_log[h]) * sp;
            const float alpha = std::exp(g);
            const size_t base = static_cast<size_t>(h) * head_elems;
            for (size_t i = 0; i < head_elems; ++i) s1_k_cpu[base + i] = alpha * s1_k[base + i];
        }
        check(max_abs_diff(s2_k, s1_k_cpu) < 1e-4f,
              "reset *shift=0 on next step restores exact baseline decay rate");

        // Also confirm zero shift after a nonzero step is bit-identical to a fresh
        // baseline run (state reset to s0 and same device scalar pointer).
        // Reuse st_k: restore s0, zero shift, rerun one step.
        st_k.state0.upload(s0);
        DualSlotRecurrentState sk2{};
        st_k.bind(sk2);
        run_gdn_layer(d_x_zero.ptr, gdn, sk2, d_out0.ptr, d_scratch.ptr, cublas.handle,
                      1, stream, false, nullptr, nullptr, nullptr, d_shift.ptr);
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> s1_reset(kLayerState);
        st_k.state0.download(s1_reset);
        const auto reset_stats = compare_f32(s1_reset, s1_b);
        check(reset_stats.bit_diffs == 0 && reset_stats.max_abs == 0.0f,
              "reset *shift=0 single step bit-exact vs nullptr baseline");
    }

    // ------------------------------------------------------------------------
    // 3. Prefill (M=16) ignores the device shift and stays bit-exact baseline.
    // ------------------------------------------------------------------------
    {
        std::vector<float> h_shift(1, kShift);
        d_shift.upload(h_shift);
        GdnTestState st_k(0.05f, false), st_b(0.05f, false);
        DualSlotRecurrentState sk{}, sb{};
        st_k.bind(sk);
        st_b.bind(sb);
        const size_t out_n = static_cast<size_t>(16) * kHidden;
        run_gdn_layer(d_x_nz.ptr, gdn, sk, d_out0.ptr, d_scratch.ptr, cublas.handle,
                      16, stream, false, nullptr, nullptr, nullptr, d_shift.ptr);
        run_gdn_layer(d_x_nz.ptr, gdn, sb, d_out1.ptr, d_scratch.ptr, cublas.handle,
                      16, stream, false, nullptr, nullptr, nullptr, nullptr);
        HF_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> out_k(out_n), out_b(out_n);
        std::vector<float> s_k(kLayerState), s_b(kLayerState);
        d_out0.download(out_k);
        d_out1.download(out_b);
        st_k.state0.download(s_k);
        st_b.state0.download(s_b);
        const auto os = compare_f32(out_k, out_b);
        const auto ss = compare_f32(s_k, s_b);
        check(os.bit_diffs == 0 && os.max_abs == 0.0f,
              "Prefill M=16 ignores shift: out bit-exact baseline");
        check(ss.bit_diffs == 0 && ss.max_abs == 0.0f,
              "Prefill M=16 ignores shift: state bit-exact baseline");
    }

#if !defined(__HIP_PLATFORM_AMD__)
    if (aux_stream != nullptr) (void)cudaStreamDestroy(aux_stream);
    if (ev_fork != nullptr) (void)cudaEventDestroy(ev_fork);
    if (ev_join != nullptr) (void)cudaEventDestroy(ev_join);
#endif
}

} // namespace

int main() {
    try {
        HF_CUDA_CHECK(cudaSetDevice(0));
        test_think_gdn_decay();
    } catch (const std::exception& e) {
        std::printf("[FAIL] uncaught exception: %s\n", e.what());
        return 1;
    }
    std::printf("summary: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
