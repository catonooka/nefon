// NemoChonk native rectangular GDP3 kernel tests.
// The CPU oracle below is intentionally independent of the CUDA implementation.
// All tensors are synthetic; the complete test stays below 24 MiB VRAM.

#include "nemochonk_kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

constexpr int H_SSM = 24;
constexpr int S_K = 128;
constexpr int S_V = 64;
constexpr int R = 3;
constexpr int K_CONV = 4;
constexpr int C_Q = H_SSM * S_K;
constexpr int C_K = R * H_SSM * S_K;
constexpr int C_V = R * H_SSM * S_V;
constexpr int C = C_Q + C_K + C_V;
constexpr int STATE_N = H_SSM * S_V * S_K;
constexpr int CONV_STATE_N = (K_CONV - 1) * C;
constexpr int OUT_N = H_SSM * S_V;
constexpr float L2_EPS = 1e-6f;
constexpr float RMS_EPS = 1e-5f;

int failures = 0;
size_t live_device_bytes = 0;
size_t peak_device_bytes = 0;
size_t baseline_free_bytes = 0;
size_t peak_free_delta_bytes = 0;

void expect(bool condition, const char* message) {
    if (!condition) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", message);
    }
}

#define CUDA_OK(call) do { \
    cudaError_t error__ = (call); \
    if (error__ != cudaSuccess) { \
        std::fprintf(stderr, "CUDA failure at %s:%d: %s\n", \
                     __FILE__, __LINE__, cudaGetErrorString(error__)); \
        std::exit(2); \
    } \
} while (0)

template <typename T>
struct DeviceBuffer {
    T* p = nullptr;
    size_t bytes_ = 0;
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t n) { alloc(n); }
    ~DeviceBuffer() {
        if (p != nullptr) {
            cudaFree(p);
            live_device_bytes -= bytes_;
        }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void alloc(size_t n) {
        if (n == 0) return;
        bytes_ = n * sizeof(T);
        CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&p), bytes_));
        live_device_bytes += bytes_;
        peak_device_bytes = std::max(peak_device_bytes, live_device_bytes);
        // Sample while this and all earlier test allocations are still live.
        // This includes driver/allocator overhead instead of only summing the
        // requested allocation sizes.
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        CUDA_OK(cudaMemGetInfo(&free_bytes, &total_bytes));
        if (free_bytes <= baseline_free_bytes) {
            peak_free_delta_bytes = std::max(peak_free_delta_bytes,
                                             baseline_free_bytes - free_bytes);
        }
    }
};

template <typename T>
void upload(DeviceBuffer<T>& dst, const std::vector<T>& src) {
    CUDA_OK(cudaMemcpy(dst.p, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
}

template <typename T>
std::vector<T> device_read(const T* src, size_t count) {
    std::vector<T> dst(count);
    CUDA_OK(cudaMemcpy(dst.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost));
    return dst;
}

void check_close(const std::vector<float>& actual,
                 const std::vector<double>& expected,
                 double tolerance, const char* message) {
    expect(actual.size() == expected.size(), "reference and device sizes match");
    double worst = 0.0;
    if (actual.size() == expected.size()) {
        for (size_t i = 0; i < actual.size(); ++i) {
            const double error = std::abs(static_cast<double>(actual[i]) - expected[i]);
            if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) ||
                !std::isfinite(error)) {
                worst = std::numeric_limits<double>::infinity();
            } else {
                worst = std::max(worst, error);
            }
        }
    }
    if (!(worst <= tolerance)) {
        std::fprintf(stderr, "  %s: max_abs_err=%.9g (tolerance %.9g)\n",
                     message, worst, tolerance);
    }
    expect(worst <= tolerance, message);
}

void check_close(const std::vector<float>& actual,
                 const std::vector<float>& expected,
                 double tolerance, const char* message) {
    std::vector<double> expected_double(expected.begin(), expected.end());
    check_close(actual, expected_double, tolerance, message);
}

void check_exact(const std::vector<float>& actual,
                 const std::vector<float>& expected, const char* message) {
    expect(actual.size() == expected.size(), "exact comparison sizes match");
    bool same = actual.size() == expected.size();
    if (same) {
        for (size_t i = 0; i < actual.size(); ++i) {
            if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) ||
                actual[i] != expected[i]) {
                same = false;
                break;
            }
        }
    }
    if (!same) std::fprintf(stderr, "  %s: values differ\n", message);
    expect(same, message);
}

std::vector<float> slice(const std::vector<float>& values, size_t offset, size_t count) {
    expect(offset + count <= values.size(), "slice is in bounds");
    if (offset + count > values.size()) return {};
    return std::vector<float>(values.begin() + offset, values.begin() + offset + count);
}

// History contract used by this test:
//   hist[t] is the state/conv_state AFTER token t, with t increasing from 0.
//   A pre-verify snapshot, when requested, is stored immediately BEFORE hist[0].
//   Thus accept_idx >= 0 restores hist[accept_idx], and accept_idx == -1 restores
//   that pre-verify snapshot. This is the token-indexed layout from Spec 3.4,
//   not the newest-first layout of the upstream compact GDP operation.
struct Token {
    std::vector<float> q;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> alpha;
    std::vector<float> beta_raw;
    std::vector<float> gate_raw;
};

struct Shared {
    std::vector<float> conv_w;
    std::vector<float> dt_bias;
    std::vector<float> a;
    std::vector<float> ssm_norm;
};

struct Case {
    std::vector<Token> tokens;
    Shared shared;
    std::vector<float> initial_state;
    std::vector<float> initial_conv;
};

Token make_token(int index, int salt) {
    Token token;
    token.q.resize(C_Q);
    token.k.resize(C_K);
    token.v.resize(C_V);
    token.alpha.resize(H_SSM);
    token.beta_raw.resize(R * H_SSM);
    token.gate_raw.resize(OUT_N);
    for (int i = 0; i < C_Q; ++i) {
        token.q[i] = static_cast<float>(0.055 * std::sin(0.013 * (i + 1) + 0.17 * index + 0.03 * salt)
                                      + 0.002 * ((i % 5) - 2));
    }
    for (int i = 0; i < C_K; ++i) {
        token.k[i] = static_cast<float>(0.045 * std::cos(0.011 * (i + 1) + 0.19 * index + 0.02 * salt)
                                      + 0.0015 * ((i % 7) - 3));
    }
    for (int i = 0; i < C_V; ++i) {
        token.v[i] = static_cast<float>(0.070 * std::sin(0.009 * (i + 1) + 0.23 * index + 0.04 * salt));
    }
    for (int h = 0; h < H_SSM; ++h) {
        token.alpha[h] = static_cast<float>(-0.7 + 0.25 * std::sin(0.31 * h + 0.7 * index + 0.11 * salt));
    }
    for (int i = 0; i < R * H_SSM; ++i) {
        token.beta_raw[i] = static_cast<float>(0.45 * std::sin(0.07 * (i + 1) + 0.29 * index + 0.05 * salt));
    }
    for (int i = 0; i < OUT_N; ++i) {
        token.gate_raw[i] = static_cast<float>(0.35 * std::cos(0.017 * (i + 1) + 0.13 * index + 0.06 * salt));
    }
    return token;
}

Case make_case(int M, int salt) {
    Case c;
    c.tokens.reserve(M);
    for (int t = 0; t < M; ++t) c.tokens.push_back(make_token(t, salt));
    c.shared.conv_w.resize(C * K_CONV);
    c.shared.dt_bias.resize(H_SSM);
    c.shared.a.resize(H_SSM);
    c.shared.ssm_norm.resize(OUT_N);
    for (int i = 0; i < C * K_CONV; ++i) {
        c.shared.conv_w[i] = static_cast<float>(0.012 * ((i * 7 + salt) % 9) - 0.048);
    }
    for (int h = 0; h < H_SSM; ++h) {
        c.shared.dt_bias[h] = static_cast<float>(0.12 * std::cos(0.21 * h + 0.07 * salt));
        // Both signs exercise the upper clamp at zero when decay_min < 0.
        c.shared.a[h] = (h % 4 == 0) ? 0.08f : -0.18f - 0.005f * (h % 3);
    }
    for (int i = 0; i < OUT_N; ++i) {
        c.shared.ssm_norm[i] = 0.9f + 0.002f * (i % 11);
    }
    c.initial_state.resize(STATE_N);
    c.initial_conv.resize(CONV_STATE_N);
    for (int i = 0; i < STATE_N; ++i) {
        c.initial_state[i] = static_cast<float>(0.0015 * std::sin(0.007 * (i + 1) + 0.05 * salt));
    }
    for (int i = 0; i < CONV_STATE_N; ++i) {
        c.initial_conv[i] = static_cast<float>(0.002 * std::cos(0.009 * (i + 1) + 0.04 * salt));
    }
    return c;
}

struct RefResult {
    std::vector<double> mixed;
    std::vector<double> g;
    std::vector<double> beta;
    std::vector<double> state;
    std::vector<double> conv_state;
    std::vector<double> out;
    std::vector<double> y;
    std::vector<double> state_hist;
    std::vector<double> conv_hist;
};

double silu(double x) { return x / (1.0 + std::exp(-x)); }
double softplus(double x) { return x > 20.0 ? x : std::log1p(std::exp(x)); }
double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// Full independent FP64 reference. The separate case wrapper converts the
// float initial tensors once, while recurrence itself remains entirely double.
RefResult ref_run_case(const Case& c, int M, float decay_min, bool save_hist,
                       const std::vector<double>* initial_state = nullptr,
                       const std::vector<double>* initial_conv = nullptr) {
    std::vector<double> state = initial_state != nullptr
        ? *initial_state : std::vector<double>(c.initial_state.begin(), c.initial_state.end());
    std::vector<double> conv = initial_conv != nullptr
        ? *initial_conv : std::vector<double>(c.initial_conv.begin(), c.initial_conv.end());
    RefResult result;
    result.mixed.assign(static_cast<size_t>(M) * C, 0.0);
    result.g.assign(static_cast<size_t>(M) * H_SSM, 0.0);
    result.beta.assign(static_cast<size_t>(M) * R * H_SSM, 0.0);
    result.out.assign(static_cast<size_t>(M) * OUT_N, 0.0);
    result.y.assign(static_cast<size_t>(M) * OUT_N, 0.0);
    if (save_hist) {
        result.state_hist.assign(static_cast<size_t>(M) * STATE_N, 0.0);
        result.conv_hist.assign(static_cast<size_t>(M) * CONV_STATE_N, 0.0);
    }

    for (int t = 0; t < M; ++t) {
        const Token& token = c.tokens[t];
        double* mixed_t = result.mixed.data() + static_cast<size_t>(t) * C;
        // Causal depthwise convolution. State rows are oldest -> newest;
        // weights are [channel][oldest ... current].
        for (int channel = 0; channel < C; ++channel) {
            double qkv = channel < C_Q ? token.q[channel]
                : channel < C_Q + C_K ? token.k[channel - C_Q]
                : token.v[channel - C_Q - C_K];
            double window[K_CONV];
            for (int j = 0; j < K_CONV - 1; ++j) {
                window[j] = conv[static_cast<size_t>(j) * C + channel];
            }
            window[K_CONV - 1] = qkv;
            double sum = 0.0;
            for (int j = 0; j < K_CONV; ++j) {
                sum += window[j] * static_cast<double>(c.shared.conv_w[channel * K_CONV + j]);
            }
            mixed_t[channel] = silu(sum);
        }
        std::vector<double> next_conv(CONV_STATE_N);
        for (int channel = 0; channel < C; ++channel) {
            const double qkv = channel < C_Q ? token.q[channel]
                : channel < C_Q + C_K ? token.k[channel - C_Q]
                : token.v[channel - C_Q - C_K];
            next_conv[channel] = conv[C + channel];
            next_conv[C + channel] = conv[2 * C + channel];
            next_conv[2 * C + channel] = qkv;
        }
        conv.swap(next_conv);
        if (save_hist) {
            std::copy(conv.begin(), conv.end(), result.conv_hist.begin() + static_cast<size_t>(t) * CONV_STATE_N);
        }

        // L2 normalization is u / sqrt(sum(u^2) + eps), exactly the
        // build_gdn_l2_norm RMSNorm + 1/sqrt(S_k) composition.
        for (int h = 0; h < H_SSM; ++h) {
            double sum_sq = 0.0;
            for (int i = 0; i < S_K; ++i) {
                const double u = mixed_t[h * S_K + i];
                sum_sq += u * u;
            }
            const double inv_norm = 1.0 / std::sqrt(sum_sq + static_cast<double>(L2_EPS));
            for (int i = 0; i < S_K; ++i) mixed_t[h * S_K + i] *= inv_norm;
        }
        for (int r = 0; r < R; ++r) {
            for (int h = 0; h < H_SSM; ++h) {
                const int offset = C_Q + (r * H_SSM + h) * S_K;
                double sum_sq = 0.0;
                for (int i = 0; i < S_K; ++i) {
                    const double u = mixed_t[offset + i];
                    sum_sq += u * u;
                }
                const double inv_norm = 1.0 / std::sqrt(sum_sq + static_cast<double>(L2_EPS));
                for (int i = 0; i < S_K; ++i) mixed_t[offset + i] *= inv_norm;
            }
        }

        for (int h = 0; h < H_SSM; ++h) {
            double g = softplus(static_cast<double>(token.alpha[h]) + c.shared.dt_bias[h]) * c.shared.a[h];
            if (decay_min < 0.0f) g = std::max(static_cast<double>(decay_min), std::min(0.0, g));
            result.g[static_cast<size_t>(t) * H_SSM + h] = g;
            for (int r = 0; r < R; ++r) {
                const int index = r * H_SSM + h;
                result.beta[static_cast<size_t>(t) * R * H_SSM + index] =
                    sigmoid(token.beta_raw[index]);
            }
        }

        const double output_scale = 1.0 / std::sqrt(static_cast<double>(S_K));
        for (int h = 0; h < H_SSM; ++h) {
            const double decay = std::exp(result.g[static_cast<size_t>(t) * H_SSM + h]);
            for (int col = 0; col < S_V; ++col) {
                double* s = state.data() + (h * S_V + col) * S_K;
                for (int i = 0; i < S_K; ++i) s[i] *= decay;
                for (int r = 0; r < R; ++r) {
                    const int k_offset = C_Q + (r * H_SSM + h) * S_K;
                    const int v_offset = C_Q + C_K + (r * H_SSM + h) * S_V + col;
                    double dot = 0.0;
                    for (int i = 0; i < S_K; ++i) dot += s[i] * mixed_t[k_offset + i];
                    const double beta = result.beta[static_cast<size_t>(t) * R * H_SSM + r * H_SSM + h];
                    const double e = beta * (mixed_t[v_offset] - dot);
                    for (int i = 0; i < S_K; ++i) s[i] += mixed_t[k_offset + i] * e;
                }
                double dot = 0.0;
                for (int i = 0; i < S_K; ++i) dot += s[i] * mixed_t[h * S_K + i];
                result.out[static_cast<size_t>(t) * OUT_N + h * S_V + col] = dot * output_scale;
            }
            if (save_hist) {
                std::copy(state.begin() + static_cast<size_t>(h) * S_V * S_K,
                          state.begin() + static_cast<size_t>(h + 1) * S_V * S_K,
                          result.state_hist.begin() + (static_cast<size_t>(t) * H_SSM + h) * S_V * S_K);
            }
        }
        if (save_hist) {
            // The per-head copies above fill the same token slot; no transpose
            // or newest-first reversal is permitted here.
        }

        for (int h = 0; h < H_SSM; ++h) {
            const size_t out_offset = static_cast<size_t>(t) * OUT_N + h * S_V;
            double sum_sq = 0.0;
            for (int col = 0; col < S_V; ++col) {
                const double tmp = result.out[out_offset + col] * silu(token.gate_raw[h * S_V + col]);
                result.y[out_offset + col] = tmp; // temporarily stores tmp
                sum_sq += tmp * tmp;
            }
            const double scale = 1.0 / std::sqrt(sum_sq / S_V + static_cast<double>(RMS_EPS));
            for (int col = 0; col < S_V; ++col) {
                result.y[out_offset + col] *= scale * c.shared.ssm_norm[h * S_V + col];
            }
        }
    }
    result.state = std::move(state);
    result.conv_state = std::move(conv);
    return result;
}

struct Workspace {
    DeviceBuffer<float> q, k, v, conv_w, conv_state, mixed;
    DeviceBuffer<float> alpha, dt_bias, a, beta_raw, g, beta;
    DeviceBuffer<float> state, out, gate_raw, ssm_norm, y;
    DeviceBuffer<float> state_hist_storage, conv_hist_storage;
    float* state_hist = nullptr;
    float* conv_hist = nullptr;
    cudaStream_t stream = nullptr;
    int M;

    explicit Workspace(const Case& c, bool history = false, bool preverify = false,
                       const std::vector<float>* initial_state = nullptr,
                       const std::vector<float>* initial_conv = nullptr)
        : M(static_cast<int>(c.tokens.size())) {
        CUDA_OK(cudaStreamCreate(&stream));
        std::vector<float> q_flat(static_cast<size_t>(M) * C_Q);
        std::vector<float> k_flat(static_cast<size_t>(M) * C_K);
        std::vector<float> v_flat(static_cast<size_t>(M) * C_V);
        std::vector<float> alpha_flat(static_cast<size_t>(M) * H_SSM);
        std::vector<float> beta_flat(static_cast<size_t>(M) * R * H_SSM);
        std::vector<float> gate_flat(static_cast<size_t>(M) * OUT_N);
        for (int t = 0; t < M; ++t) {
            std::copy(c.tokens[t].q.begin(), c.tokens[t].q.end(), q_flat.begin() + static_cast<size_t>(t) * C_Q);
            std::copy(c.tokens[t].k.begin(), c.tokens[t].k.end(), k_flat.begin() + static_cast<size_t>(t) * C_K);
            std::copy(c.tokens[t].v.begin(), c.tokens[t].v.end(), v_flat.begin() + static_cast<size_t>(t) * C_V);
            std::copy(c.tokens[t].alpha.begin(), c.tokens[t].alpha.end(), alpha_flat.begin() + static_cast<size_t>(t) * H_SSM);
            std::copy(c.tokens[t].beta_raw.begin(), c.tokens[t].beta_raw.end(), beta_flat.begin() + static_cast<size_t>(t) * R * H_SSM);
            std::copy(c.tokens[t].gate_raw.begin(), c.tokens[t].gate_raw.end(), gate_flat.begin() + static_cast<size_t>(t) * OUT_N);
        }
        q.alloc(q_flat.size()); k.alloc(k_flat.size()); v.alloc(v_flat.size());
        mixed.alloc(q_flat.size() + k_flat.size() + v_flat.size());
        alpha.alloc(alpha_flat.size()); beta_raw.alloc(beta_flat.size()); gate_raw.alloc(gate_flat.size());
        g.alloc(alpha_flat.size()); beta.alloc(beta_flat.size()); out.alloc(gate_flat.size()); y.alloc(gate_flat.size());
        conv_w.alloc(c.shared.conv_w.size()); dt_bias.alloc(c.shared.dt_bias.size());
        a.alloc(c.shared.a.size()); ssm_norm.alloc(c.shared.ssm_norm.size());
        conv_state.alloc(CONV_STATE_N); state.alloc(STATE_N);
        upload(q, q_flat); upload(k, k_flat); upload(v, v_flat); upload(mixed, std::vector<float>(mixed.p == nullptr ? 0 : static_cast<size_t>(M) * C, 0.0f));
        upload(alpha, alpha_flat); upload(beta_raw, beta_flat); upload(gate_raw, gate_flat);
        upload(conv_w, c.shared.conv_w); upload(dt_bias, c.shared.dt_bias); upload(a, c.shared.a); upload(ssm_norm, c.shared.ssm_norm);
        const std::vector<float>& state0 = initial_state != nullptr ? *initial_state : c.initial_state;
        const std::vector<float>& conv0 = initial_conv != nullptr ? *initial_conv : c.initial_conv;
        upload(state, state0); upload(conv_state, conv0);
        CUDA_OK(cudaMemset(g.p, 0, g.p == nullptr ? 0 : alpha_flat.size() * sizeof(float)));
        CUDA_OK(cudaMemset(beta.p, 0, beta.p == nullptr ? 0 : beta_flat.size() * sizeof(float)));
        CUDA_OK(cudaMemset(out.p, 0, out.p == nullptr ? 0 : gate_flat.size() * sizeof(float)));
        CUDA_OK(cudaMemset(y.p, 0, y.p == nullptr ? 0 : gate_flat.size() * sizeof(float)));

        const size_t hist_slots = history ? static_cast<size_t>(M) + (preverify ? 1 : 0) : 0;
        state_hist_storage.alloc(hist_slots * STATE_N);
        conv_hist_storage.alloc(hist_slots * CONV_STATE_N);
        if (history) {
            state_hist = state_hist_storage.p + (preverify ? STATE_N : 0);
            conv_hist = conv_hist_storage.p + (preverify ? CONV_STATE_N : 0);
            if (preverify) {
                CUDA_OK(cudaMemcpy(state_hist_storage.p, state0.data(), STATE_N * sizeof(float), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(conv_hist_storage.p, conv0.data(), CONV_STATE_N * sizeof(float), cudaMemcpyHostToDevice));
            }
        }
    }
    ~Workspace() { if (stream != nullptr) cudaStreamDestroy(stream); }

    void update_token(const Token& token, cudaStream_t update_stream) {
        CUDA_OK(cudaMemcpyAsync(q.p, token.q.data(), token.q.size() * sizeof(float), cudaMemcpyHostToDevice, update_stream));
        CUDA_OK(cudaMemcpyAsync(k.p, token.k.data(), token.k.size() * sizeof(float), cudaMemcpyHostToDevice, update_stream));
        CUDA_OK(cudaMemcpyAsync(v.p, token.v.data(), token.v.size() * sizeof(float), cudaMemcpyHostToDevice, update_stream));
        CUDA_OK(cudaMemcpyAsync(alpha.p, token.alpha.data(), token.alpha.size() * sizeof(float), cudaMemcpyHostToDevice, update_stream));
        CUDA_OK(cudaMemcpyAsync(beta_raw.p, token.beta_raw.data(), token.beta_raw.size() * sizeof(float), cudaMemcpyHostToDevice, update_stream));
        CUDA_OK(cudaMemcpyAsync(gate_raw.p, token.gate_raw.data(), token.gate_raw.size() * sizeof(float), cudaMemcpyHostToDevice, update_stream));
    }
};

void launch_all(Workspace& w, int token_offset, int M, float decay_min,
                cudaStream_t stream, bool synchronize = true) {
    hf::nemochonk::launch_gdp3_conv1d_silu(
        w.q.p + static_cast<size_t>(token_offset) * C_Q,
        w.k.p + static_cast<size_t>(token_offset) * C_K,
        w.v.p + static_cast<size_t>(token_offset) * C_V,
        w.conv_w.p, w.conv_state.p, w.mixed.p + static_cast<size_t>(token_offset) * C,
        M, C_Q, C_K, C_V, K_CONV,
        w.conv_hist != nullptr ? w.conv_hist + static_cast<size_t>(token_offset) * CONV_STATE_N : nullptr,
        M, stream);
    hf::nemochonk::launch_gdp3_l2_norm_qk(
        w.mixed.p + static_cast<size_t>(token_offset) * C, M, H_SSM, S_K, R, L2_EPS, stream);
    hf::nemochonk::launch_gdp3_alpha_beta_prep(
        w.alpha.p + static_cast<size_t>(token_offset) * H_SSM, w.dt_bias.p, w.a.p,
        w.beta_raw.p + static_cast<size_t>(token_offset) * R * H_SSM,
        w.g.p + static_cast<size_t>(token_offset) * H_SSM,
        w.beta.p + static_cast<size_t>(token_offset) * R * H_SSM,
        M, H_SSM, R, decay_min, stream);
    hf::nemochonk::launch_gdp3_recurrence_rect(
        w.mixed.p + static_cast<size_t>(token_offset) * C,
        w.g.p + static_cast<size_t>(token_offset) * H_SSM,
        w.beta.p + static_cast<size_t>(token_offset) * R * H_SSM,
        w.state.p, w.out.p + static_cast<size_t>(token_offset) * OUT_N,
        M, H_SSM, S_K, S_V, R,
        w.state_hist != nullptr ? w.state_hist + static_cast<size_t>(token_offset) * STATE_N : nullptr,
        stream);
    hf::nemochonk::launch_gdp3_gate_rmsnorm(
        w.out.p + static_cast<size_t>(token_offset) * OUT_N,
        w.gate_raw.p + static_cast<size_t>(token_offset) * OUT_N,
        w.ssm_norm.p, w.y.p + static_cast<size_t>(token_offset) * OUT_N,
        M, H_SSM, S_V, RMS_EPS, stream);
    if (synchronize) CUDA_OK(cudaStreamSynchronize(stream));
}

void run_parity_case(float decay_min) {
    Case c = make_case(8, 7);
    Workspace sequential(c), chunked(c);
    for (int t = 0; t < 8; ++t) launch_all(sequential, t, 1, decay_min, sequential.stream);
    launch_all(chunked, 0, 8, decay_min, chunked.stream);
    const RefResult expected = ref_run_case(c, 8, decay_min, false);
    check_close(device_read(sequential.out.p, 8 * OUT_N), expected.out, 5e-5,
                "M=1 step-by-step output matches independent FP64");
    check_close(device_read(sequential.state.p, STATE_N), expected.state, 5e-5,
                "M=1 step-by-step final rectangular state matches FP64");
    check_close(device_read(sequential.conv_state.p, CONV_STATE_N), expected.conv_state, 5e-5,
                "M=1 step-by-step convolution state matches FP64");
    check_close(device_read(sequential.mixed.p, 8 * C), expected.mixed, 5e-5,
                "Q/K L2 normalization and mixed layout match FP64");
    check_close(device_read(chunked.out.p, 8 * OUT_N),
                device_read(sequential.out.p, 8 * OUT_N), 2e-5,
                "M=8 chunked prefill output matches sequential calls");
    check_close(device_read(chunked.state.p, STATE_N),
                device_read(sequential.state.p, STATE_N), 2e-5,
                "M=8 chunked prefill state matches sequential calls");
    check_close(device_read(chunked.conv_state.p, CONV_STATE_N),
                device_read(sequential.conv_state.p, CONV_STATE_N), 2e-5,
                "M=8 chunked prefill convolution state matches sequential calls");
}

void run_rollback_case() {
    Case c = make_case(5, 31);
    Workspace speculative(c, true, false);
    launch_all(speculative, 0, 5, -4.0f, speculative.stream);
    const RefResult expected = ref_run_case(c, 5, -4.0f, true);
    check_close(device_read(speculative.state_hist, 5 * STATE_N), expected.state_hist, 5e-5,
                "state history is token-indexed after each token");
    check_close(device_read(speculative.conv_hist, 5 * CONV_STATE_N), expected.conv_hist, 5e-5,
                "convolution history is token-indexed after each token");

    hf::nemochonk::launch_gdp3_rollback(
        speculative.state.p, speculative.state_hist, speculative.conv_state.p,
        speculative.conv_hist, 2, STATE_N, CONV_STATE_N, speculative.stream);
    CUDA_OK(cudaStreamSynchronize(speculative.stream));
    const std::vector<float> restored_state = device_read(speculative.state.p, STATE_N);
    const std::vector<float> restored_conv = device_read(speculative.conv_state.p, CONV_STATE_N);
    check_close(restored_state,
                std::vector<double>(expected.state_hist.begin() + 2 * STATE_N,
                                    expected.state_hist.begin() + 3 * STATE_N), 5e-5,
                "accept_idx=2 restores the post-token-2 state");
    check_close(restored_conv,
                std::vector<double>(expected.conv_hist.begin() + 2 * CONV_STATE_N,
                                    expected.conv_hist.begin() + 3 * CONV_STATE_N), 5e-5,
                "accept_idx=2 restores the post-token-2 convolution state");

    Case advance;
    advance.shared = c.shared;
    advance.tokens = {make_token(3, 77), make_token(4, 77)};
    advance.initial_state = restored_state;
    advance.initial_conv = restored_conv;
    Workspace advanced(advance);
    launch_all(advanced, 0, 2, -4.0f, advanced.stream);

    Case clean = c;
    clean.tokens[3] = advance.tokens[0];
    clean.tokens[4] = advance.tokens[1];
    Workspace clean_workspace(clean);
    launch_all(clean_workspace, 0, 5, -4.0f, clean_workspace.stream);
    const std::vector<float> clean_out = device_read(clean_workspace.out.p, 5 * OUT_N);
    check_close(device_read(advanced.out.p, 2 * OUT_N), slice(clean_out, 3 * OUT_N, 2 * OUT_N), 1e-6,
                "rollback followed by two new tokens matches clean speculative run");
    check_close(device_read(advanced.state.p, STATE_N),
                device_read(clean_workspace.state.p, STATE_N), 1e-6,
                "rollback final state matches clean run exactly");
    check_close(device_read(advanced.conv_state.p, CONV_STATE_N),
                device_read(clean_workspace.conv_state.p, CONV_STATE_N), 1e-6,
                "rollback final convolution state matches clean run exactly");

    // Negative accept_idx is explicitly the pre-verify snapshot immediately
    // before hist[0], not an alias for hist[0] or an uninitialized slot.
    // Establish the actual pre-verify state after tokens 0 and 1. The snapshot
    // used below is immediately before the replacement token, not before token 0.
    Case prefix = make_case(2, 41);
    std::vector<float> prefix_state;
    std::vector<float> prefix_conv;
    {
        Workspace prefix_workspace(prefix);
        launch_all(prefix_workspace, 0, 2, -4.0f, prefix_workspace.stream);
        prefix_state = device_read(prefix_workspace.state.p, STATE_N);
        prefix_conv = device_read(prefix_workspace.conv_state.p, CONV_STATE_N);
    }

    Case pre_case;
    pre_case.shared = prefix.shared;
    pre_case.tokens = {make_token(2, 88)};
    pre_case.initial_state = prefix_state;
    pre_case.initial_conv = prefix_conv;
    Workspace preverify(pre_case, true, true);
    launch_all(preverify, 0, 1, -4.0f, preverify.stream);
    hf::nemochonk::launch_gdp3_rollback(
        preverify.state.p, preverify.state_hist, preverify.conv_state.p,
        preverify.conv_hist, -1, STATE_N, CONV_STATE_N, preverify.stream);
    CUDA_OK(cudaStreamSynchronize(preverify.stream));
    check_exact(device_read(preverify.state.p, STATE_N), prefix_state,
                "accept_idx=-1 restores the pre-verify state snapshot");
    check_exact(device_read(preverify.conv_state.p, CONV_STATE_N), prefix_conv,
                "accept_idx=-1 restores the pre-verify convolution snapshot");

    Case pre_advance = pre_case;
    Workspace pre_advanced(pre_advance);
    launch_all(pre_advanced, 0, 1, -4.0f, pre_advanced.stream);

    // The clean run processes the original prefix and then the same replacement
    // token. The rollback path starts at the saved post-prefix state instead.
    Case pre_clean = prefix;
    pre_clean.tokens.push_back(make_token(2, 88));
    Workspace pre_clean_workspace(pre_clean);
    launch_all(pre_clean_workspace, 0, 3, -4.0f, pre_clean_workspace.stream);
    check_close(device_read(pre_advanced.out.p, OUT_N),
                slice(device_read(pre_clean_workspace.out.p, 3 * OUT_N),
                      2 * OUT_N, OUT_N), 1e-6,
                "pre-verify rollback followed by a new token matches clean run");
    check_close(device_read(pre_advanced.state.p, STATE_N),
                device_read(pre_clean_workspace.state.p, STATE_N), 1e-6,
                "pre-verify rollback final state matches clean run");
    check_close(device_read(pre_advanced.conv_state.p, CONV_STATE_N),
                device_read(pre_clean_workspace.conv_state.p, CONV_STATE_N), 1e-6,
                "pre-verify rollback final convolution state matches clean run");
}

void run_graph_case() {
    Case all_tokens = make_case(4, 61);
    Case one;
    one.shared = all_tokens.shared;
    one.tokens = {all_tokens.tokens[0]};
    one.initial_state = all_tokens.initial_state;
    one.initial_conv = all_tokens.initial_conv;
    Workspace graph_workspace(one), eager_workspace(one);

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_OK(cudaStreamBeginCapture(graph_workspace.stream, cudaStreamCaptureModeThreadLocal));
    launch_all(graph_workspace, 0, 1, -4.0f, graph_workspace.stream, false);
    CUDA_OK(cudaStreamEndCapture(graph_workspace.stream, &graph));
    CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    expect(graph != nullptr && exec != nullptr, "full M=1 GDP3 step captures into a CUDA Graph");

    std::vector<double> cpu_state(all_tokens.initial_state.begin(), all_tokens.initial_state.end());
    std::vector<double> cpu_conv(all_tokens.initial_conv.begin(), all_tokens.initial_conv.end());
    for (int step = 0; step < 4; ++step) {
        graph_workspace.update_token(all_tokens.tokens[step], graph_workspace.stream);
        eager_workspace.update_token(all_tokens.tokens[step], eager_workspace.stream);
        Case step_case;
        step_case.shared = all_tokens.shared;
        step_case.tokens = {all_tokens.tokens[step]};
        const RefResult expected = ref_run_case(step_case, 1, -4.0f, false, &cpu_state, &cpu_conv);
        cpu_state = expected.state;
        cpu_conv = expected.conv_state;

        CUDA_OK(cudaGraphLaunch(exec, graph_workspace.stream));
        CUDA_OK(cudaStreamSynchronize(graph_workspace.stream));
        launch_all(eager_workspace, 0, 1, -4.0f, eager_workspace.stream);
        const std::vector<float> graph_out = device_read(graph_workspace.out.p, OUT_N);
        const std::vector<float> eager_out = device_read(eager_workspace.out.p, OUT_N);
        check_exact(graph_out, eager_out, "CUDA Graph replay output is bit-exact vs eager");
        check_exact(device_read(graph_workspace.state.p, STATE_N),
                    device_read(eager_workspace.state.p, STATE_N),
                    "CUDA Graph replay state is bit-exact vs eager");
        check_exact(device_read(graph_workspace.conv_state.p, CONV_STATE_N),
                    device_read(eager_workspace.conv_state.p, CONV_STATE_N),
                    "CUDA Graph replay convolution state is bit-exact vs eager");
        check_exact(device_read(graph_workspace.y.p, OUT_N),
                    device_read(eager_workspace.y.p, OUT_N),
                    "CUDA Graph replay gate/RMSNorm output is bit-exact vs eager");
        check_close(graph_out, expected.out, 5e-5,
                    "CUDA Graph replay output matches independent FP64");
        check_close(device_read(graph_workspace.state.p, STATE_N), expected.state, 5e-5,
                    "CUDA Graph replay state matches independent FP64");
    }
#if !defined(__HIP_PLATFORM_AMD__)
    size_t node_count = 0;
    CUDA_OK(cudaGraphGetNodes(graph, nullptr, &node_count));
    expect(node_count > 0, "CUDA Graph contains kernel nodes");
#endif
    CUDA_OK(cudaGraphExecDestroy(exec));
    CUDA_OK(cudaGraphDestroy(graph));
}

} // namespace

int main() {
    std::printf("== test_nemochonk_gdp3 ==\n");
    CUDA_OK(cudaFree(nullptr));
    size_t baseline_total_bytes = 0;
    CUDA_OK(cudaMemGetInfo(&baseline_free_bytes, &baseline_total_bytes));
    run_parity_case(-4.0f);
    run_parity_case(0.0f);
    run_rollback_case();
    run_graph_case();
    expect(peak_device_bytes < 24ull * 1024 * 1024,
           "GDP3 test peak requested allocations are strictly below 24 MiB");
    expect(peak_free_delta_bytes < 24ull * 1024 * 1024,
           "GDP3 test measured free-memory delta is strictly below 24 MiB");
    expect(live_device_bytes == 0, "all GDP3 test device buffers are released");
    std::printf("[test_nemochonk_gdp3] peak_device_allocation=%.2f MiB\n",
                static_cast<double>(peak_device_bytes) / (1024.0 * 1024.0));
    std::printf("[test_nemochonk_gdp3] peak_free_memory_delta=%.2f MiB\n",
                static_cast<double>(peak_free_delta_bytes) / (1024.0 * 1024.0));
    if (failures == 0) {
        std::puts("[test_nemochonk_gdp3] ALL PASSED");
        return 0;
    }
    std::fprintf(stderr, "[test_nemochonk_gdp3] %d FAILURES\n", failures);
    return 1;
}
