// Synthetic NemoChonk two-matrix MoE pool tests (Task 7).
// No model checkpoint is opened: all tensors are small, deterministic MXFP4/F32
// synthetic data.  The CPU oracle below dequantizes independently and accumulates
// in double precision; it does not call the CUDA MoE kernels.
#include "nemochonk_moe.cuh"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

int failures = 0;
size_t g_vram_start = 0;
cublasHandle_t g_cublas = nullptr;

void expect(bool condition, const char* message) {
    if (!condition) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", message);
    }
}

#define CUDA_OK(call) do { \
    cudaError_t error__ = (call); \
    if (error__ != cudaSuccess) { \
        std::fprintf(stderr, "CUDA failure at %s:%d: %s -> %s\n", \
                     __FILE__, __LINE__, #call, cudaGetErrorString(error__)); \
        std::exit(2); \
    } \
} while (0)

#define CUBLAS_OK(call) do { \
    cublasStatus_t status__ = (call); \
    if (status__ != CUBLAS_STATUS_SUCCESS) { \
        std::fprintf(stderr, "cuBLAS failure at %s:%d: %s -> %d\n", \
                     __FILE__, __LINE__, #call, int(status__)); \
        std::exit(2); \
    } \
} while (0)

using hf::GgmlType;
using hf::NemoChonkConfig;
using hf::nemochonk::NemoChonkMoeLayer;
using hf::nemochonk::NemoChonkMoePool;
using hf::nemochonk::NemoChonkMoePoolMode;

constexpr int kLayers = 2;
constexpr int kExperts = 32;
constexpr int kTopK = 4;
constexpr int kH = 256;
constexpr int kD = 128;
constexpr int kFF = 256;
constexpr int kMaxM = 9;
constexpr float kWeightFloor = 6.103515625e-5f;
constexpr float kWeightScale = 3.16f;
// Exact synthetic banks are 3,342,336 and 835,584 bytes respectively.
constexpr size_t kResidentArenaBytes = 3342336;
constexpr size_t kCacheArenaBytes = 835584;
constexpr size_t kScratchBytes = 256 * 1024;

float det_float(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return (float(state & 0xFFFFu) / 32768.0f) - 1.0f;
}

// ---------------------------------------------------------------------------
// Independent MXFP4 codec/oracle.  A block is 1 E8M0 byte + 16 packed bytes;
// the low nibble is element j and the high nibble is element j+16.
// ---------------------------------------------------------------------------
constexpr int8_t kFp4Values[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

float mxfp4_scale(uint8_t e) {
    const uint32_t bits = (e == 0) ? 0x00400000u : (uint32_t(e) << 23);
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value * 0.5f;
}

void fill_mxfp4(std::vector<uint8_t>& dst, int rows, int cols, uint32_t seed) {
    const size_t row_bytes = size_t(cols / 32) * 17;
    dst.assign(static_cast<size_t>(rows) * row_bytes, 0);
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = dst.data() + static_cast<size_t>(r) * row_bytes;
        for (int b = 0; b < cols / 32; ++b) {
            uint8_t* block = row + b * 17;
            // E8M0 120/121 gives a useful but well-conditioned synthetic signal.
            block[0] = static_cast<uint8_t>(120 + ((seed + r + b) & 1u));
            for (int j = 0; j < 16; ++j) {
                const uint32_t v = seed + uint32_t(r * 37 + b * 101 + j * 13);
                block[1 + j] = static_cast<uint8_t>(v ^ (v >> 5));
            }
        }
    }
}

std::vector<float> dequant_mxfp4(const std::vector<uint8_t>& bytes, int rows, int cols) {
    std::vector<float> out(static_cast<size_t>(rows) * cols, 0.0f);
    const size_t row_bytes = size_t(cols / 32) * 17;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = bytes.data() + static_cast<size_t>(r) * row_bytes;
        float* dst = out.data() + static_cast<size_t>(r) * cols;
        for (int b = 0; b < cols / 32; ++b) {
            const uint8_t* block = row + b * 17;
            const float scale = mxfp4_scale(block[0]);
            for (int j = 0; j < 16; ++j) {
                dst[b * 32 + j] = scale * kFp4Values[block[1 + j] & 0x0F];
                dst[b * 32 + j + 16] = scale * kFp4Values[block[1 + j] >> 4];
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// FP64 router oracle, including exact tie-breaking and the normalization floor.
// ---------------------------------------------------------------------------
struct Route {
    std::vector<int32_t> ids;
    std::vector<float> weights;
    double selected_prob_sum = 0.0;
};

Route cpu_route(const std::vector<float>& weight,
                const std::vector<float>& bias,
                const std::vector<float>& exp_b,
                const std::vector<float>& shortcut,
                int M, int E, int K, int S, bool bias_on_logits) {
    Route result;
    result.ids.assign(static_cast<size_t>(M) * K, -1);
    result.weights.assign(static_cast<size_t>(M) * K, 0.0f);
    for (int m = 0; m < M; ++m) {
        std::vector<double> logits(E, 0.0), probs(E, 0.0), scores(E, 0.0);
        for (int e = 0; e < E; ++e) {
            double dot = 0.0;
            for (int s = 0; s < S; ++s) {
                dot += double(weight[static_cast<size_t>(e) * S + s]) *
                       double(shortcut[static_cast<size_t>(m) * S + s]);
            }
            if (bias.size() == static_cast<size_t>(E)) dot += bias[e];
            logits[e] = dot;
            if (dot >= 0.0) probs[e] = 1.0 / (1.0 + std::exp(-dot));
            else {
                const double ez = std::exp(dot);
                probs[e] = ez / (1.0 + ez);
            }
            const double b = exp_b.size() == static_cast<size_t>(E) ? exp_b[e] : 0.0;
            scores[e] = (bias_on_logits ? logits[e] : probs[e]) + b;
        }
        std::vector<int> order(E);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (scores[a] != scores[b]) return scores[a] > scores[b];
            return a < b;
        });
        double sum = 0.0;
        for (int k = 0; k < K; ++k) {
            result.ids[static_cast<size_t>(m) * K + k] = order[k];
            sum += probs[order[k]];
        }
        result.selected_prob_sum = sum;
        const double denom = std::max(sum, double(kWeightFloor));
        for (int k = 0; k < K; ++k) {
            const int e = order[k];
            result.weights[static_cast<size_t>(m) * K + k] =
                static_cast<float>(probs[e] / denom * kWeightScale);
        }
    }
    return result;
}

void run_router_case(bool bias_on_logits, bool floor_case) {
    constexpr int E = 32, K = 10, S = 8, M = 2;
    std::vector<float> weight(static_cast<size_t>(E) * S, 0.0f);
    std::vector<float> bias(E, 0.0f), exp_b(E, 0.0f), shortcut(M * S, 0.0f);
    uint32_t seed = bias_on_logits ? 0x91827364u : 0x12345678u;
    if (floor_case) {
        // All selected probabilities are far below the floor.  The tiny bias
        // gradient still makes the expected top-10 order deterministic.
        for (int e = 0; e < E; ++e) bias[e] = -20.0f - 0.01f * e;
    } else {
        for (float& v : weight) v = det_float(seed) * 0.15f;
        for (float& v : shortcut) v = det_float(seed) * 0.20f;
        for (int e = 0; e < E; ++e) {
            bias[e] = 0.03f * float((e % 7) - 3);
            exp_b[e] = 0.02f * float((e % 5) - 2);
        }
    }

    float *d_weight = nullptr, *d_bias = nullptr, *d_exp_b = nullptr, *d_shortcut = nullptr;
    int32_t* d_ids = nullptr;
    float* d_weights = nullptr;
    CUDA_OK(cudaMalloc(&d_weight, weight.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_bias, bias.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_exp_b, exp_b.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_shortcut, shortcut.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_ids, M * K * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_weights, M * K * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_weight, weight.data(), weight.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_bias, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_exp_b, exp_b.data(), exp_b.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_shortcut, shortcut.data(), shortcut.size() * sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    hf::nemochonk::launch_nemochonk_router(
        d_weight, d_bias, d_exp_b, d_shortcut, d_ids, d_weights,
        M, S, E, K, bias_on_logits, kWeightScale, stream);

    std::vector<int32_t> got_ids(M * K);
    std::vector<float> got_weights(M * K);
    CUDA_OK(cudaMemcpyAsync(got_ids.data(), d_ids, got_ids.size() * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaMemcpyAsync(got_weights.data(), d_weights, got_weights.size() * sizeof(float),
                            cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    const Route expected = cpu_route(weight, bias, exp_b, shortcut, M, E, K, S, bias_on_logits);
    double max_err = 0.0;
    for (int i = 0; i < M * K; ++i) {
        expect(got_ids[i] == expected.ids[i], "router top-k IDs must match FP64 oracle");
        max_err = std::max(max_err, std::abs(double(got_weights[i]) - expected.weights[i]));
    }
    expect(max_err <= 1e-5, "router weights must match FP64 oracle within 1e-5");
    if (floor_case) {
        expect(expected.selected_prob_sum < kWeightFloor,
               "floor test must actually exercise sum(probs) < 6.103515625e-5");
    }
    std::printf("[router %s%s] max_abs_err=%.3e\n",
                bias_on_logits ? "logit" : "score", floor_case ? "+floor" : "",
                max_err);

    CUDA_OK(cudaStreamDestroy(stream));
    CUDA_OK(cudaFree(d_weight));
    CUDA_OK(cudaFree(d_bias));
    CUDA_OK(cudaFree(d_exp_b));
    CUDA_OK(cudaFree(d_shortcut));
    CUDA_OK(cudaFree(d_ids));
    CUDA_OK(cudaFree(d_weights));
}

// ---------------------------------------------------------------------------
// Synthetic model and independent FP64 expert oracle.
// ---------------------------------------------------------------------------
struct Expert {
    std::vector<uint8_t> up_bytes;
    std::vector<uint8_t> down_bytes;
    std::vector<float> up;
    std::vector<float> down;
};

struct SyntheticModel {
    NemoChonkConfig cfg;
    std::vector<Expert> experts;
    std::vector<const void*> up_ptrs;
    std::vector<const void*> down_ptrs;
    std::vector<NemoChonkMoeLayer> layers;
    std::vector<std::vector<float>> router_weight;
    std::vector<std::vector<float>> router_bias;
    std::vector<std::vector<float>> exp_probs_b;

    SyntheticModel() {
        cfg.num_layers = kLayers;
        cfg.hidden_size = kH;
        cfg.num_experts = kExperts;
        cfg.top_k = kTopK;
        cfg.moe_latent_size = kD;
        cfg.expert_weights_norm = true;
        cfg.expert_weights_scale = kWeightScale;
        cfg.router_bias_on_logits = false;
        cfg.relu_clamp = 16.0f;
        cfg.layers.resize(kLayers);
        experts.resize(kLayers * kExperts);
        up_ptrs.resize(kLayers * kExperts);
        down_ptrs.resize(kLayers * kExperts);
        layers.resize(kLayers);
        router_weight.resize(kLayers);
        router_bias.resize(kLayers);
        exp_probs_b.resize(kLayers);

        for (int l = 0; l < kLayers; ++l) {
            cfg.layers[l].has_moe = true;
            cfg.layers[l].ff_exp = kFF;
            cfg.layers[l].moe_layer_idx = l;
            layers[l].ff = kFF;
            layers[l].up_type = uint32_t(GgmlType::MXFP4);
            layers[l].down_type = uint32_t(GgmlType::MXFP4);
            layers[l].shortcut_size = kExperts;
            layers[l].up = up_ptrs.data() + l * kExperts;
            layers[l].down = down_ptrs.data() + l * kExperts;
            router_weight[l].assign(static_cast<size_t>(kExperts) * kExperts, 0.0f);
            router_bias[l].assign(kExperts, 0.0f);
            exp_probs_b[l].assign(kExperts, 0.0f);
            // Identity router makes the graph test's routing schedule explicit:
            // the four largest shortcut entries are the selected experts.
            for (int e = 0; e < kExperts; ++e) {
                router_weight[l][static_cast<size_t>(e) * kExperts + e] = 1.0f;
                layers[l].router_weight = router_weight[l].data();
                layers[l].router_bias = router_bias[l].data();
                layers[l].exp_probs_b = exp_probs_b[l].data();
                layers[l].router_bias_on_logits = false;
            }
            for (int e = 0; e < kExperts; ++e) {
                Expert& expert = experts[l * kExperts + e];
                fill_mxfp4(expert.up_bytes, kFF, kD,
                           uint32_t(1000 + l * 1009 + e * 37));
                fill_mxfp4(expert.down_bytes, kH, kFF,
                           uint32_t(2000 + l * 1013 + e * 41));
                expert.up = dequant_mxfp4(expert.up_bytes, kFF, kD);
                expert.down = dequant_mxfp4(expert.down_bytes, kH, kFF);
                up_ptrs[l * kExperts + e] = expert.up_bytes.data();
                down_ptrs[l * kExperts + e] = expert.down_bytes.data();
            }
        }
    }
};

void cpu_expert_accum(const Expert& expert, const float* x, double weight,
                      std::vector<double>& out) {
    std::vector<double> inter(kFF, 0.0);
    for (int r = 0; r < kFF; ++r) {
        double dot = 0.0;
        const float* row = expert.up.data() + static_cast<size_t>(r) * kD;
        for (int d = 0; d < kD; ++d) dot += double(row[d]) * double(x[d]);
        const double c = 16.0 * std::tanh(dot / 16.0);
        inter[r] = (c > 0.0 ? c : 0.0) * (c > 0.0 ? c : 0.0);
    }
    for (int d = 0; d < kH; ++d) {
        double dot = 0.0;
        const float* row = expert.down.data() + static_cast<size_t>(d) * kFF;
        for (int r = 0; r < kFF; ++r) dot += double(row[r]) * inter[r];
        out[d] += weight * dot;
    }
}

std::vector<double> cpu_layer_batch(const SyntheticModel& model, int layer,
                                    const Route& route, const std::vector<float>& x, int M) {
    std::vector<double> out(static_cast<size_t>(M) * kH, 0.0);
    for (int m = 0; m < M; ++m) {
        std::vector<double> row(kH, 0.0);
        for (int k = 0; k < kTopK; ++k) {
            const int e = route.ids[static_cast<size_t>(m) * kTopK + k];
            if (e < 0 || e >= kExperts) continue;
            cpu_expert_accum(model.experts[layer * kExperts + e],
                             x.data() + static_cast<size_t>(m) * kD,
                             route.weights[static_cast<size_t>(m) * kTopK + k], row);
        }
        std::copy(row.begin(), row.end(), out.begin() + static_cast<size_t>(m) * kH);
    }
    return out;
}

Route model_route(const SyntheticModel& model, int layer,
                  const std::vector<float>& shortcut, int M) {
    return cpu_route(model.router_weight[layer], model.router_bias[layer],
                     model.exp_probs_b[layer], shortcut, M, kExperts, kTopK,
                     kExperts, false);
}

std::vector<int32_t> route_for_step(int step) {
    std::vector<int32_t> ids(kTopK);
    for (int k = 0; k < kTopK; ++k) ids[k] = (step * 3 + k * 5) % kExperts;
    return ids;
}

std::vector<float> shortcut_for_step(int step, int M = 1) {
    std::vector<float> shortcut(static_cast<size_t>(M) * kExperts, 0.0f);
    for (int m = 0; m < M; ++m) {
        const auto ids = route_for_step(step + m);
        for (int e = 0; e < kExperts; ++e) {
            shortcut[static_cast<size_t>(m) * kExperts + e] = 0.001f * e;
        }
        for (int k = 0; k < kTopK; ++k) {
            shortcut[static_cast<size_t>(m) * kExperts + ids[k]] = 10.0f + 0.01f * k;
        }
    }
    return shortcut;
}

__global__ void dummy_overlap_kernel(float* value, float increment) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *value += increment;
}

struct DeviceBuffers {
    void* arena = nullptr;
    float* x = nullptr;
    float* out = nullptr;
    float* shortcut = nullptr;
    int32_t* ids = nullptr;
    float* weights = nullptr;
    __nv_bfloat16* bf16 = nullptr;
    float* f32 = nullptr;
    float* overlap = nullptr;
    cublasHandle_t cublas = nullptr;
    cudaStream_t stream = nullptr;

    void init(size_t arena_bytes, int max_m, bool need_cublas) {
        CUDA_OK(cudaMalloc(&arena, arena_bytes));
        CUDA_OK(cudaMalloc(&x, static_cast<size_t>(max_m) * kD * sizeof(float)));
        CUDA_OK(cudaMalloc(&out, static_cast<size_t>(max_m) * kH * sizeof(float)));
        CUDA_OK(cudaMalloc(&shortcut, static_cast<size_t>(max_m) * kExperts * sizeof(float)));
        CUDA_OK(cudaMalloc(&ids, static_cast<size_t>(max_m) * kTopK * sizeof(int32_t)));
        CUDA_OK(cudaMalloc(&weights, static_cast<size_t>(max_m) * kTopK * sizeof(float)));
        CUDA_OK(cudaMalloc(&overlap, sizeof(float)));
        CUDA_OK(cudaMemset(overlap, 0, sizeof(float)));
        if (need_cublas) {
            CUDA_OK(cudaMalloc(&bf16, kScratchBytes));
            CUDA_OK(cudaMalloc(&f32, kScratchBytes));
            cublas = g_cublas;
            if (!cublas) throw std::runtime_error("shared cuBLAS handle is not initialized");
        }
        CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        if (cublas) CUBLAS_OK(cublasSetStream(cublas, stream));
    }

    void destroy() {
        cublas = nullptr;  // owned by main's shared handle
        if (stream) { CUDA_OK(cudaStreamDestroy(stream)); stream = nullptr; }
        if (arena) { CUDA_OK(cudaFree(arena)); arena = nullptr; }
        if (x) { CUDA_OK(cudaFree(x)); x = nullptr; }
        if (out) { CUDA_OK(cudaFree(out)); out = nullptr; }
        if (shortcut) { CUDA_OK(cudaFree(shortcut)); shortcut = nullptr; }
        if (ids) { CUDA_OK(cudaFree(ids)); ids = nullptr; }
        if (weights) { CUDA_OK(cudaFree(weights)); weights = nullptr; }
        if (bf16) { CUDA_OK(cudaFree(bf16)); bf16 = nullptr; }
        if (f32) { CUDA_OK(cudaFree(f32)); f32 = nullptr; }
        if (overlap) { CUDA_OK(cudaFree(overlap)); overlap = nullptr; }
    }
};

template <typename T>
double max_abs_diff(const std::vector<float>& got, const std::vector<T>& expected) {
    double result = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) return 1e30;
        result = std::max(result, std::abs(double(got[i]) - expected[i]));
    }
    return result;
}

void snapshot_vram(const char* label, size_t& peak) {
    size_t free_now = 0, total = 0;
    CUDA_OK(cudaMemGetInfo(&free_now, &total));
    peak = std::min(peak, free_now);
    std::printf("[vram %s] delta=%lld bytes\n", label,
                static_cast<long long>(g_vram_start) - static_cast<long long>(free_now));
}

std::vector<float> read_out(DeviceBuffers& dev, int M) {
    std::vector<float> result(static_cast<size_t>(M) * kH);
    CUDA_OK(cudaMemcpyAsync(result.data(), dev.out, result.size() * sizeof(float),
                            cudaMemcpyDeviceToHost, dev.stream));
    CUDA_OK(cudaStreamSynchronize(dev.stream));
    return result;
}

void set_shortcut(DeviceBuffers& dev, const std::vector<float>& host, int M) {
    CUDA_OK(cudaMemcpyAsync(dev.shortcut, host.data(), host.size() * sizeof(float),
                            cudaMemcpyHostToDevice, dev.stream));
    (void)M;
}

void set_latent(DeviceBuffers& dev, const std::vector<float>& host, int M) {
    CUDA_OK(cudaMemcpyAsync(dev.x, host.data(), host.size() * sizeof(float),
                            cudaMemcpyHostToDevice, dev.stream));
    (void)M;
}

void run_pool_layer(NemoChonkMoePool& pool, DeviceBuffers& dev, int layer, int M,
                    bool add_to_y) {
    pool.begin_layer_async(layer, dev.shortcut, M, dev.stream);
    dummy_overlap_kernel<<<1, 1, 0, dev.stream>>>(dev.overlap, 1.0f);
    pool.finish_layer(layer, dev.x, dev.out, M, dev.bf16, dev.f32, dev.cublas,
                      dev.stream, add_to_y);
}

std::vector<float> make_latent(int M, uint32_t seed = 0xCAFEBABEu) {
    std::vector<float> x(static_cast<size_t>(M) * kD);
    for (float& v : x) v = det_float(seed) * 0.04f;
    return x;
}

// ---------------------------------------------------------------------------
// Resident path and actual resident outputs used as the graph parity reference.
// ---------------------------------------------------------------------------
std::vector<std::vector<float>> test_resident(const SyntheticModel& model,
                                               size_t* peak_free) {
    DeviceBuffers dev;
    dev.init(kResidentArenaBytes, 1, false);
    snapshot_vram("resident buffers", *peak_free);
    NemoChonkMoePool pool;
    pool.init(model.cfg, model.layers, dev.arena, kResidentArenaBytes,
              NemoChonkMoePoolMode::Resident, 0, 2);
    snapshot_vram("resident pool", *peak_free);
    expect(pool.mode() == NemoChonkMoePoolMode::Resident,
           "resident pool must select Path C");

    const std::vector<float> x = make_latent(1);
    set_latent(dev, x, 1);
    const std::vector<int32_t> ids = {0, 1, 2, 3};
    const std::vector<float> weights = {0.2f, 0.3f, 0.4f, 0.5f};
    CUDA_OK(cudaMemcpyAsync(dev.ids, ids.data(), ids.size() * sizeof(int32_t),
                            cudaMemcpyHostToDevice, dev.stream));
    CUDA_OK(cudaMemcpyAsync(dev.weights, weights.data(), weights.size() * sizeof(float),
                            cudaMemcpyHostToDevice, dev.stream));
    Route direct;
    direct.ids = ids;
    direct.weights = weights;
    const auto expected = cpu_layer_batch(model, 0, direct, x, 1);
    pool.begin_decode_m1(0, dev.ids, dev.weights, dev.stream);
    pool.finish_decode_m1(0, dev.x, dev.out, false, dev.stream);
    const auto got = read_out(dev, 1);
    const double direct_err = max_abs_diff(got, expected);
    expect(direct_err <= 5e-4, "resident Path C must match FP64 MXFP4 oracle");
    std::printf("[resident direct] max_abs_err=%.3e\n", direct_err);

    std::vector<std::vector<float>> graph_reference;
    for (int step = 0; step < 10; ++step) {
        const auto shortcut = shortcut_for_step(step);
        set_shortcut(dev, shortcut, 1);
        const Route route = model_route(model, 0, shortcut, 1);
        auto expected_step = cpu_layer_batch(model, 0, route, x, 1);
        const auto route1 = model_route(model, 1, shortcut, 1);
        const auto expected1 = cpu_layer_batch(model, 1, route1, x, 1);
        for (int d = 0; d < kH; ++d) expected_step[d] += expected1[d];
        run_pool_layer(pool, dev, 0, 1, false);
        run_pool_layer(pool, dev, 1, 1, true);
        graph_reference.push_back(read_out(dev, 1));
    }
    size_t free_now = 0, total = 0;
    CUDA_OK(cudaMemGetInfo(&free_now, &total));
    *peak_free = std::min(*peak_free, free_now);

    pool.release();
    dev.destroy();
    return graph_reference;
}

// ---------------------------------------------------------------------------
// In-graph cache: cold/warm direct decode, one graph for both layers, prefill.
// ---------------------------------------------------------------------------
void test_ingraph(const SyntheticModel& model,
                  const std::vector<std::vector<float>>& resident_graph_reference,
                  size_t* peak_free) {
    DeviceBuffers dev;
    dev.init(kCacheArenaBytes, kMaxM, true);
    snapshot_vram("cache buffers+cublas", *peak_free);
    NemoChonkMoePool pool;
    pool.init(model.cfg, model.layers, dev.arena, kCacheArenaBytes,
              NemoChonkMoePoolMode::InGraphCache, 16, 2);
    snapshot_vram("cache pool", *peak_free);
    expect(pool.mode() == NemoChonkMoePoolMode::InGraphCache && pool.num_slots() == 16,
           "cache pool must select Path A/B with 16 slots");

    const std::vector<float> x = make_latent(1);
    set_latent(dev, x, 1);
    const std::vector<int32_t> ids = {0, 1, 2, 3};
    const std::vector<float> weights = {0.2f, 0.3f, 0.4f, 0.5f};
    CUDA_OK(cudaMemcpyAsync(dev.ids, ids.data(), ids.size() * sizeof(int32_t),
                            cudaMemcpyHostToDevice, dev.stream));
    CUDA_OK(cudaMemcpyAsync(dev.weights, weights.data(), weights.size() * sizeof(float),
                            cudaMemcpyHostToDevice, dev.stream));
    Route direct;
    direct.ids = ids;
    direct.weights = weights;
    const auto expected = cpu_layer_batch(model, 0, direct, x, 1);
    for (int pass = 0; pass < 2; ++pass) {
        pool.begin_decode_m1(0, dev.ids, dev.weights, dev.stream);
        pool.finish_decode_m1(0, dev.x, dev.out, false, dev.stream);
        const auto got = read_out(dev, 1);
        const double err = max_abs_diff(got, expected);
        expect(err <= 5e-4, "cache direct decode must match FP64 oracle");
        std::printf("[cache direct pass %d] max_abs_err=%.3e\n", pass, err);
    }
    const auto direct_stats = pool.stats();
    expect(direct_stats.hits >= kTopK && direct_stats.misses >= kTopK,
           "cold+warm direct decode must record both hits and misses");

    // Warm up lazy CUDA/cuBLAS/event state before capture.  The stats baseline
    // excludes this warm-up, so the replay delta is exactly 10*2*K lookups.
    const auto shortcut0 = shortcut_for_step(0);
    set_shortcut(dev, shortcut0, 1);
    run_pool_layer(pool, dev, 0, 1, false);
    run_pool_layer(pool, dev, 1, 1, true);
    pool.sync_all(dev.stream);

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_OK(cudaStreamBeginCapture(dev.stream, cudaStreamCaptureModeRelaxed));
    run_pool_layer(pool, dev, 0, 1, false);
    run_pool_layer(pool, dev, 1, 1, true);
    CUDA_OK(cudaStreamEndCapture(dev.stream, &graph));
    CUDA_OK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    expect(graph != nullptr && graph_exec != nullptr, "two-layer MoE step must capture into one graph");

    const auto stats_before = pool.stats();
    uint64_t previous_total = stats_before.hits + stats_before.misses;
    double worst_graph_err = 0.0;
    for (int step = 0; step < 10; ++step) {
        const auto shortcut = shortcut_for_step(step);
        set_shortcut(dev, shortcut, 1);
        CUDA_OK(cudaGraphLaunch(graph_exec, dev.stream));
        const auto got = read_out(dev, 1);
        const double err = max_abs_diff(got, resident_graph_reference[step]);
        worst_graph_err = std::max(worst_graph_err, err);
        expect(err <= 1e-5, "each graph replay step must match resident Path C within 1e-5");
        const auto now = pool.stats();
        const uint64_t total = now.hits + now.misses;
        expect(total >= previous_total, "cache telemetry must be monotonic during graph replay");
        previous_total = total;
    }
    const auto stats_after = pool.stats();
    const uint64_t replay_lookups =
        (stats_after.hits + stats_after.misses) - (stats_before.hits + stats_before.misses);
    expect(replay_lookups == 10ULL * kLayers * kTopK,
           "10 graph steps must account for exactly 10*2*4 lookups");
    expect(stats_after.hits > stats_before.hits && stats_after.misses > stats_before.misses,
           "graph schedule must exercise both warm hits and cold misses/evictions");
    std::printf("[cache graph] max_abs_err=%.3e replay_lookups=%llu hits=%llu misses=%llu\n",
                worst_graph_err, (unsigned long long)replay_lookups,
                (unsigned long long)stats_after.hits, (unsigned long long)stats_after.misses);

    CUDA_OK(cudaGraphExecDestroy(graph_exec));
    CUDA_OK(cudaGraphDestroy(graph));

    // Path B: M=9 prefill with borrowed banks, then a clean M=1 decode.
    const int M = 9;
    const auto latent = make_latent(M, 0x13572468u);
    const auto shortcut = shortcut_for_step(20, M);
    set_latent(dev, latent, M);
    set_shortcut(dev, shortcut, M);
    const Route prefill_route = model_route(model, 0, shortcut, M);
    const auto prefill_expected = cpu_layer_batch(model, 0, prefill_route, latent, M);
    run_pool_layer(pool, dev, 0, M, false);
    const auto prefill_got = read_out(dev, M);
    const double prefill_err = max_abs_diff(prefill_got, prefill_expected);
    expect(prefill_err <= 2e-2, "M=9 Path B prefill must match FP64 oracle within 2e-2");
    std::printf("[cache prefill M=9] max_abs_err=%.3e\n", prefill_err);

    const auto decode_shortcut = shortcut_for_step(40);
    set_latent(dev, x, 1);
    set_shortcut(dev, decode_shortcut, 1);
    const Route decode_route = model_route(model, 0, decode_shortcut, 1);
    const auto decode_expected = cpu_layer_batch(model, 0, decode_route, x, 1);
    run_pool_layer(pool, dev, 0, 1, false);
    const auto decode_got = read_out(dev, 1);
    const double decode_err = max_abs_diff(decode_got, decode_expected);
    expect(decode_err <= 5e-4, "M=1 decode after prefill must have a clean directory");
    std::printf("[cache post-prefill decode] max_abs_err=%.3e\n", decode_err);

    // Verify opt-in PSR (tail-only cache-steered routing):
    // 1. PSR off => exact identity against oracle.
    // 2. PSR on (protect_top=1, tau=0.6) => finite output, and disabling PSR restores exact identity.
    pool.set_psr(false, 0.35f, 2);
    run_pool_layer(pool, dev, 0, 1, false);
    expect(max_abs_diff(read_out(dev, 1), decode_expected) <= 5e-4,
           "PSR disabled must match exact FP64 oracle");

    pool.set_psr(true, 0.60f, 1);
    const auto psr_shortcut = shortcut_for_step(41);
    set_shortcut(dev, psr_shortcut, 1);
    run_pool_layer(pool, dev, 0, 1, false);
    const auto psr_on_got = read_out(dev, 1);
    bool psr_finite = true;
    for (float v : psr_on_got) {
        if (!std::isfinite(v)) psr_finite = false;
    }
    expect(psr_finite, "PSR enabled output must be finite");
    pool.set_psr(false, 0.35f, 2);
    set_shortcut(dev, decode_shortcut, 1);
    run_pool_layer(pool, dev, 0, 1, false);
    expect(max_abs_diff(read_out(dev, 1), decode_expected) <= 5e-4,
           "re-disabling PSR must restore exact FP64 oracle");
    std::printf("[cache PSR toggle] OK\n");

    size_t free_now = 0, total = 0;
    CUDA_OK(cudaMemGetInfo(&free_now, &total));
    *peak_free = std::min(*peak_free, free_now);

    pool.release();
    dev.destroy();
}

}  // namespace

int main() {
    // Initialize one shared cuBLAS context before measuring the synthetic
    // allocations; creating it separately in each phase inflates the peak.
    CUBLAS_OK(cublasCreate(&g_cublas));
    size_t free_start = 0, total_vram = 0;
    CUDA_OK(cudaMemGetInfo(&free_start, &total_vram));
    g_vram_start = free_start;
    size_t peak_free = free_start;
    try {
        run_router_case(false, false);
        run_router_case(true, false);
        run_router_case(false, true);

        SyntheticModel model;
        const auto resident_reference = test_resident(model, &peak_free);
        test_ingraph(model, resident_reference, &peak_free);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: exception: %s\n", error.what());
        return 1;
    }
    size_t free_end = 0;
    CUDA_OK(cudaMemGetInfo(&free_end, &total_vram));
    const int64_t vram_delta = static_cast<int64_t>(free_start) - static_cast<int64_t>(free_end);
    const int64_t peak_delta = static_cast<int64_t>(free_start) - static_cast<int64_t>(peak_free);
    std::printf("[test_nemochonk_moe_pool] VRAM delta=%lld bytes peak=%lld bytes\n",
                static_cast<long long>(vram_delta), static_cast<long long>(peak_delta));
    CUBLAS_OK(cublasDestroy(g_cublas));
    g_cublas = nullptr;
    expect(peak_delta <= 48LL * 1024 * 1024,
           "synthetic MoE pool test must stay under 48 MiB VRAM");
    expect(peak_delta < 12LL * 1024 * 1024,
           "Task 7 synthetic pool scenario must stay under 12 MiB VRAM");

    if (failures) {
        std::fprintf(stderr, "[test_nemochonk_moe_pool] %d FAILURES\n", failures);
        return 1;
    }
    std::puts("[test_nemochonk_moe_pool] ALL PASSED");
    return 0;
}
