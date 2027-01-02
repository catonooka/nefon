// NemoChonk Hyper-Connections / activation / normalization CUDA kernel tests.
// All device tensors are synthetic and small; the complete test stays below 12 MiB VRAM.

#include "nemochonk_kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

int failures = 0;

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
T* device_copy(const std::vector<T>& host) {
    T* device = nullptr;
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&device), host.size() * sizeof(T)));
    CUDA_OK(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return device;
}

template <typename T>
std::vector<T> device_read(const T* device, size_t count) {
    std::vector<T> host(count);
    CUDA_OK(cudaMemcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
}

void check_close(const std::vector<float>& actual,
                 const std::vector<double>& expected,
                 double tolerance,
                 const char* message) {
    expect(actual.size() == expected.size(), "reference and device sizes match");
    double worst = 0.0;
    if (actual.size() == expected.size()) {
        for (size_t i = 0; i < actual.size(); ++i) {
            const double error = std::abs(static_cast<double>(actual[i]) - expected[i]);
            // std::max() does not propagate NaN when it is the second argument.
            // Treat every non-finite value/error as a failure instead of letting
            // a NaN output look like zero error.
            if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) ||
                !std::isfinite(error)) {
                worst = std::numeric_limits<double>::infinity();
            } else {
                worst = std::max(worst, error);
            }
        }
    }
    if (!(worst <= tolerance)) {
        std::fprintf(stderr, "  %s: max_abs_err=%.9g (tolerance %.9g)\n", message, worst, tolerance);
    }
    expect(worst <= tolerance, message);
}

void run_hc_case(int M) {
    constexpr int S = 3;
    constexpr int H = 3072;
    constexpr float eps = 1e-5f;
    const size_t embed_count = static_cast<size_t>(M) * H;
    const size_t stream_count = embed_count * S;

    std::vector<float> embed(embed_count);
    std::vector<float> update(embed_count);
    std::vector<float> norm_w(H);
    for (size_t i = 0; i < embed_count; ++i) {
        embed[i] = static_cast<float>(std::sin(0.017 * static_cast<double>(i)) + 0.001 * (i % 7));
        update[i] = static_cast<float>(0.2 * std::cos(0.013 * static_cast<double>(i)));
    }
    for (int h = 0; h < H; ++h) norm_w[h] = 0.75f + 0.001f * (h % 13);
    const std::vector<float> read_w = {0.3f, -0.2f, 0.5f};
    // Deliberately non-symmetric: catches mix row/column transposition.
    const std::vector<float> mix = {0.20f, 0.10f, -0.05f,
                                    -0.10f, 0.40f, 0.20f,
                                    0.05f, -0.15f, 0.30f};
    const std::vector<float> write_w = {0.25f, -0.35f, 0.15f};
    std::vector<float> streams(stream_count, -999.0f);
    std::vector<float> read_out(embed_count, -999.0f);

    float* d_embed = device_copy(embed);
    float* d_update = device_copy(update);
    float* d_norm_w = device_copy(norm_w);
    float* d_read_w = device_copy(read_w);
    float* d_mix = device_copy(mix);
    float* d_write_w = device_copy(write_w);
    float* d_streams = device_copy(streams);
    float* d_read_out = device_copy(read_out);

    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));
    hf::nemochonk::launch_hc_init_streams(d_embed, d_streams, M, S, H, stream);
    CUDA_OK(cudaStreamSynchronize(stream));
    const auto actual_init = device_read(d_streams, stream_count);

    std::vector<double> expected_init(stream_count);
    std::vector<double> expected_read(embed_count);
    std::vector<double> weighted(embed_count, 0.0);
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < H; ++h) {
            const double x = embed[static_cast<size_t>(m) * H + h];
            for (int s = 0; s < S; ++s) {
                expected_init[(static_cast<size_t>(m) * S + s) * H + h] = x;
                weighted[static_cast<size_t>(m) * H + h] += read_w[s] * x;
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        double sum_sq = 0.0;
        for (int h = 0; h < H; ++h) {
            const double v = weighted[static_cast<size_t>(m) * H + h];
            sum_sq += v * v;
        }
        const double scale = 1.0 / std::sqrt(sum_sq / H + static_cast<double>(eps));
        for (int h = 0; h < H; ++h) {
            expected_read[static_cast<size_t>(m) * H + h] =
                weighted[static_cast<size_t>(m) * H + h] * scale * norm_w[h];
        }
    }
    check_close(actual_init, expected_init, 0.0, "hc_init broadcasts every stream exactly");

    hf::nemochonk::launch_hc_read_rmsnorm(
        d_streams, d_read_w, d_norm_w, d_read_out, M, S, H, eps, stream);
    CUDA_OK(cudaStreamSynchronize(stream));
    const auto actual_read = device_read(d_read_out, embed_count);
    check_close(actual_read, expected_read, 2e-5, "hc_read weighted sum + RMSNorm matches FP64");

    hf::nemochonk::launch_hc_write_mix(
        d_streams, d_mix, d_write_w, d_update, M, S, H, stream);
    CUDA_OK(cudaStreamSynchronize(stream));
    const auto actual_write = device_read(d_streams, stream_count);
    std::vector<double> expected_write(stream_count);
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < H; ++h) {
            const double u = update[static_cast<size_t>(m) * H + h];
            for (int s_out = 0; s_out < S; ++s_out) {
                double sum = 0.0;
                for (int s_in = 0; s_in < S; ++s_in) {
                    sum += static_cast<double>(mix[s_out * S + s_in]) *
                           expected_init[(static_cast<size_t>(m) * S + s_in) * H + h];
                }
                expected_write[(static_cast<size_t>(m) * S + s_out) * H + h] =
                    sum + write_w[s_out] * u;
            }
        }
    }
    check_close(actual_write, expected_write, 2e-5, "hc_write_mix uses row-major non-symmetric mix");

    CUDA_OK(cudaStreamDestroy(stream));
    CUDA_OK(cudaFree(d_embed));
    CUDA_OK(cudaFree(d_update));
    CUDA_OK(cudaFree(d_norm_w));
    CUDA_OK(cudaFree(d_read_w));
    CUDA_OK(cudaFree(d_mix));
    CUDA_OK(cudaFree(d_write_w));
    CUDA_OK(cudaFree(d_streams));
    CUDA_OK(cudaFree(d_read_out));
}

void run_activation_case() {
    const std::vector<float> x = {-100.0f, -1.0f, 0.0f, 1e-4f,
                                  8.0f, 16.0f, 50.0f, 1000.0f, 100000.0f};
    constexpr float limit = 16.0f;
    float* d_x = device_copy(x);
    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));
    hf::nemochonk::launch_relu_clamp_sqr_inplace(d_x, x.size(), limit, stream);
    CUDA_OK(cudaStreamSynchronize(stream));
    const auto actual = device_read(d_x, x.size());
    std::vector<double> expected(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const double c = std::max(0.0, limit * std::tanh(static_cast<double>(x[i]) / limit));
        expected[i] = c * c;
    }
    check_close(actual, expected, 1e-5, "ReluClamp(16)^2 matches FP64 at edge inputs");
    expect(actual[7] == 256.0f && actual[8] == 256.0f,
           "large positive inputs saturate at exact clamp ceiling 256");
    CUDA_OK(cudaStreamDestroy(stream));
    CUDA_OK(cudaFree(d_x));
}

void run_norm_case(int M, int D, bool layer_norm) {
    const size_t count = static_cast<size_t>(M) * D;
    std::vector<float> x(count), w(D), b(D), out(count, -999.0f);
    for (size_t i = 0; i < count; ++i) {
        x[i] = static_cast<float>(0.03 * std::sin(0.031 * static_cast<double>(i)) +
                                  0.002 * (i % 11));
    }
    for (int d = 0; d < D; ++d) {
        w[d] = 0.8f + 0.002f * (d % 17);
        b[d] = -0.01f + 0.001f * (d % 7);
    }
    const float eps = layer_norm ? 1e-6f : 1e-5f;
    float* d_x = device_copy(x);
    float* d_w = device_copy(w);
    float* d_b = device_copy(b);
    float* d_out = device_copy(out);
    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));
    if (layer_norm) {
        hf::nemochonk::launch_layernorm_f32(d_x, d_w, d_b, d_out, M, D, eps, stream);
    } else {
        hf::nemochonk::launch_rmsnorm_f32(d_x, d_w, d_out, M, D, eps, stream);
    }
    CUDA_OK(cudaStreamSynchronize(stream));
    const auto actual = device_read(d_out, count);
    std::vector<double> expected(count);
    for (int m = 0; m < M; ++m) {
        const float* row = x.data() + static_cast<size_t>(m) * D;
        double mean = 0.0;
        if (layer_norm) {
            for (int d = 0; d < D; ++d) mean += row[d];
            mean /= D;
        }
        double variance = 0.0;
        for (int d = 0; d < D; ++d) {
            const double centered = layer_norm ? row[d] - mean : row[d];
            variance += centered * centered;
        }
        variance /= D;
        const double scale = 1.0 / std::sqrt(variance + static_cast<double>(eps));
        for (int d = 0; d < D; ++d) {
            const double centered = layer_norm ? row[d] - mean : row[d];
            expected[static_cast<size_t>(m) * D + d] =
                centered * scale * w[d] + (layer_norm ? b[d] : 0.0);
        }
    }
    check_close(actual, expected, 1e-5,
                layer_norm ? "LayerNorm matches FP64 mean/variance" : "RMSNorm matches FP64");
    CUDA_OK(cudaStreamDestroy(stream));
    CUDA_OK(cudaFree(d_x));
    CUDA_OK(cudaFree(d_w));
    CUDA_OK(cudaFree(d_b));
    CUDA_OK(cudaFree(d_out));
}

void run_vec_add_case() {
    constexpr int64_t n = 4099; // also exercises the scalar tail
    std::vector<float> dst(n), src(n);
    for (int64_t i = 0; i < n; ++i) {
        dst[i] = static_cast<float>(0.001 * (i % 13));
        src[i] = static_cast<float>(-0.002 * (i % 17));
    }
    float* d_dst = device_copy(dst);
    float* d_src = device_copy(src);
    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));
    hf::nemochonk::launch_vec_add_inplace(d_dst, d_src, n, stream);
    CUDA_OK(cudaStreamSynchronize(stream));
    const auto actual = device_read(d_dst, n);
    std::vector<double> expected(n);
    for (int64_t i = 0; i < n; ++i) expected[i] = static_cast<double>(dst[i]) + src[i];
    check_close(actual, expected, 1e-6, "vec_add_inplace matches FP64 including tail");
    CUDA_OK(cudaStreamDestroy(stream));
    CUDA_OK(cudaFree(d_dst));
    CUDA_OK(cudaFree(d_src));
}

void run_graph_case() {
    constexpr int M = 2, S = 3, H = 128, D = 128;
    constexpr int64_t n = 8;
    const size_t mh = static_cast<size_t>(M) * H;
    const size_t msh = mh * S;
    std::vector<float> embed(mh), update(mh), norm_w(H), read_w(S), mix(S * S), write_w(S);
    std::vector<float> streams(msh, 0.0f), read_out(mh, 0.0f);
    std::vector<float> act(n), ln_x(mh), ln_w(D), ln_b(D), ln_out(mh, 0.0f);
    std::vector<float> rms_x(mh), rms_w(D), rms_out(mh, 0.0f);
    std::vector<float> add_dst(n), add_src(n);
    for (size_t i = 0; i < mh; ++i) {
        embed[i] = static_cast<float>(0.01 * (i % 19));
        update[i] = static_cast<float>(-0.02 * (i % 7));
        ln_x[i] = static_cast<float>(0.03 * (i % 11));
        rms_x[i] = static_cast<float>(0.04 * (i % 13));
    }
    for (int h = 0; h < H; ++h) norm_w[h] = 1.0f + 0.001f * h;
    for (int s = 0; s < S; ++s) {
        read_w[s] = 0.2f * (s + 1);
        write_w[s] = -0.1f * (s + 1);
    }
    for (int i = 0; i < S * S; ++i) mix[i] = 0.05f * (i + 1) - 0.2f;
    for (int d = 0; d < D; ++d) {
        ln_w[d] = 0.9f + 0.001f * d;
        ln_b[d] = 0.01f * (d % 3);
        rms_w[d] = 1.1f + 0.001f * d;
    }
    for (int64_t i = 0; i < n; ++i) {
        act[i] = static_cast<float>(i - 3);
        add_dst[i] = static_cast<float>(0.1f * i);
        add_src[i] = static_cast<float>(-0.03f * i);
    }

    float* d_embed = device_copy(embed);
    float* d_update = device_copy(update);
    float* d_norm_w = device_copy(norm_w);
    float* d_read_w = device_copy(read_w);
    float* d_mix = device_copy(mix);
    float* d_write_w = device_copy(write_w);
    float* d_streams = device_copy(streams);
    float* d_read_out = device_copy(read_out);
    float* d_act = device_copy(act);
    float* d_ln_x = device_copy(ln_x);
    float* d_ln_w = device_copy(ln_w);
    float* d_ln_b = device_copy(ln_b);
    float* d_ln_out = device_copy(ln_out);
    float* d_rms_x = device_copy(rms_x);
    float* d_rms_w = device_copy(rms_w);
    float* d_rms_out = device_copy(rms_out);
    float* d_add_dst = device_copy(add_dst);
    float* d_add_src = device_copy(add_src);

    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    hf::nemochonk::launch_hc_init_streams(d_embed, d_streams, M, S, H, stream);
    hf::nemochonk::launch_hc_read_rmsnorm(
        d_streams, d_read_w, d_norm_w, d_read_out, M, S, H, 1e-5f, stream);
    hf::nemochonk::launch_hc_write_mix(
        d_streams, d_mix, d_write_w, d_update, M, S, H, stream);
    hf::nemochonk::launch_relu_clamp_sqr_inplace(d_act, n, 16.0f, stream);
    hf::nemochonk::launch_layernorm_f32(
        d_ln_x, d_ln_w, d_ln_b, d_ln_out, M, D, 1e-6f, stream);
    hf::nemochonk::launch_rmsnorm_f32(
        d_rms_x, d_rms_w, d_rms_out, M, D, 1e-5f, stream);
    hf::nemochonk::launch_vec_add_inplace(d_add_dst, d_add_src, n, stream);
    CUDA_OK(cudaStreamEndCapture(stream, &graph));
    CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    expect(graph != nullptr && exec != nullptr, "all seven kernels capture and instantiate");
#if !defined(__HIP_PLATFORM_AMD__)
    size_t node_count = 0;
    CUDA_OK(cudaGraphGetNodes(graph, nullptr, &node_count));
    std::vector<cudaGraphNode_t> nodes(node_count);
    CUDA_OK(cudaGraphGetNodes(graph, nodes.data(), &node_count));
    size_t kernel_nodes = 0;
    for (size_t i = 0; i < node_count; ++i) {
        cudaGraphNodeType type = cudaGraphNodeTypeKernel;
        CUDA_OK(cudaGraphNodeGetType(nodes[i], &type));
        if (type == cudaGraphNodeTypeKernel) ++kernel_nodes;
    }
    expect(kernel_nodes == 7, "CUDA graph contains exactly seven kernel nodes");
#endif

    auto restore_inputs = [&]() {
        auto copy = [&](float* dst, const std::vector<float>& src) {
            CUDA_OK(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, stream));
        };
        copy(d_embed, embed);
        copy(d_update, update);
        copy(d_norm_w, norm_w);
        copy(d_read_w, read_w);
        copy(d_mix, mix);
        copy(d_write_w, write_w);
        copy(d_streams, streams);
        copy(d_read_out, read_out);
        copy(d_act, act);
        copy(d_ln_x, ln_x);
        copy(d_ln_w, ln_w);
        copy(d_ln_b, ln_b);
        copy(d_ln_out, ln_out);
        copy(d_rms_x, rms_x);
        copy(d_rms_w, rms_w);
        copy(d_rms_out, rms_out);
        copy(d_add_dst, add_dst);
        copy(d_add_src, add_src);
    };

    // Independent FP64 golden outputs. The graph must not be used as its own
    // reference: a missing or reordered kernel could otherwise replay the same
    // wrong result twice and pass.
    std::vector<double> expected_init(msh), expected_read(mh), expected_write(msh);
    std::vector<double> expected_act(n), expected_ln(mh), expected_rms(mh), expected_add(n);
    std::vector<double> weighted(mh, 0.0);
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < H; ++h) {
            const size_t mh_idx = static_cast<size_t>(m) * H + h;
            const double x = embed[mh_idx];
            for (int s = 0; s < S; ++s) {
                expected_init[(static_cast<size_t>(m) * S + s) * H + h] = x;
                weighted[mh_idx] += static_cast<double>(read_w[s]) * x;
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        double sum_sq = 0.0;
        for (int h = 0; h < H; ++h) {
            const double v = weighted[static_cast<size_t>(m) * H + h];
            sum_sq += v * v;
        }
        const double scale = 1.0 / std::sqrt(sum_sq / H + 1e-5);
        for (int h = 0; h < H; ++h) {
            const size_t mh_idx = static_cast<size_t>(m) * H + h;
            expected_read[mh_idx] = weighted[mh_idx] * scale * norm_w[h];
        }
    }
    for (int m = 0; m < M; ++m) {
        for (int h = 0; h < H; ++h) {
            const size_t mh_idx = static_cast<size_t>(m) * H + h;
            const double u = update[mh_idx];
            for (int s_out = 0; s_out < S; ++s_out) {
                double sum = 0.0;
                for (int s_in = 0; s_in < S; ++s_in) {
                    sum += static_cast<double>(mix[s_out * S + s_in]) *
                           expected_init[(static_cast<size_t>(m) * S + s_in) * H + h];
                }
                expected_write[(static_cast<size_t>(m) * S + s_out) * H + h] =
                    sum + static_cast<double>(write_w[s_out]) * u;
            }
        }
    }
    for (size_t i = 0; i < n; ++i) {
        const double c = std::max(0.0, 16.0 * std::tanh(static_cast<double>(act[i]) / 16.0));
        expected_act[i] = c * c;
        expected_add[i] = static_cast<double>(add_dst[i]) + add_src[i];
    }
    for (int m = 0; m < M; ++m) {
        double mean = 0.0;
        for (int d = 0; d < D; ++d) mean += ln_x[static_cast<size_t>(m) * D + d];
        mean /= D;
        double variance = 0.0;
        for (int d = 0; d < D; ++d) {
            const double centered = ln_x[static_cast<size_t>(m) * D + d] - mean;
            variance += centered * centered;
        }
        const double ln_scale = 1.0 / std::sqrt(variance / D + 1e-6);
        double rms_sq = 0.0;
        for (int d = 0; d < D; ++d) {
            const double v = rms_x[static_cast<size_t>(m) * D + d];
            rms_sq += v * v;
        }
        const double rms_scale = 1.0 / std::sqrt(rms_sq / D + 1e-5);
        for (int d = 0; d < D; ++d) {
            const size_t mh_idx = static_cast<size_t>(m) * D + d;
            expected_ln[mh_idx] =
                (ln_x[mh_idx] - mean) * ln_scale * ln_w[d] + ln_b[d];
            expected_rms[mh_idx] = rms_x[mh_idx] * rms_scale * rms_w[d];
        }
    }

    restore_inputs();
    CUDA_OK(cudaGraphLaunch(exec, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    check_close(device_read(d_streams, msh), expected_write, 2e-5,
                "graph initial launch: HC init/read/write matches FP64");
    check_close(device_read(d_read_out, mh), expected_read, 2e-5,
                "graph initial launch: fused read RMSNorm matches FP64");
    check_close(device_read(d_act, n), expected_act, 1e-5,
                "graph initial launch: activation matches FP64");
    check_close(device_read(d_ln_out, mh), expected_ln, 1e-5,
                "graph initial launch: LayerNorm matches FP64");
    check_close(device_read(d_rms_out, mh), expected_rms, 1e-5,
                "graph initial launch: RMSNorm matches FP64");
    check_close(device_read(d_add_dst, n), expected_add, 1e-6,
                "graph initial launch: vec_add matches FP64");

    restore_inputs();
    CUDA_OK(cudaGraphLaunch(exec, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    check_close(device_read(d_streams, msh), expected_write, 2e-5,
                "graph replay: HC init/read/write matches independent FP64");
    check_close(device_read(d_read_out, mh), expected_read, 2e-5,
                "graph replay: fused read RMSNorm matches independent FP64");
    check_close(device_read(d_act, n), expected_act, 1e-5,
                "graph replay: activation matches independent FP64");
    check_close(device_read(d_ln_out, mh), expected_ln, 1e-5,
                "graph replay: LayerNorm matches independent FP64");
    check_close(device_read(d_rms_out, mh), expected_rms, 1e-5,
                "graph replay: RMSNorm matches independent FP64");
    check_close(device_read(d_add_dst, n), expected_add, 1e-6,
                "graph replay: vec_add matches independent FP64");

    CUDA_OK(cudaGraphExecDestroy(exec));
    CUDA_OK(cudaGraphDestroy(graph));
    CUDA_OK(cudaStreamDestroy(stream));
    CUDA_OK(cudaFree(d_embed));
    CUDA_OK(cudaFree(d_update));
    CUDA_OK(cudaFree(d_norm_w));
    CUDA_OK(cudaFree(d_read_w));
    CUDA_OK(cudaFree(d_mix));
    CUDA_OK(cudaFree(d_write_w));
    CUDA_OK(cudaFree(d_streams));
    CUDA_OK(cudaFree(d_read_out));
    CUDA_OK(cudaFree(d_act));
    CUDA_OK(cudaFree(d_ln_x));
    CUDA_OK(cudaFree(d_ln_w));
    CUDA_OK(cudaFree(d_ln_b));
    CUDA_OK(cudaFree(d_ln_out));
    CUDA_OK(cudaFree(d_rms_x));
    CUDA_OK(cudaFree(d_rms_w));
    CUDA_OK(cudaFree(d_rms_out));
    CUDA_OK(cudaFree(d_add_dst));
    CUDA_OK(cudaFree(d_add_src));
}

} // namespace

int main() {
    std::printf("== test_nemochonk_hc_ffn ==\n");
    CUDA_OK(cudaFree(nullptr));
    run_hc_case(1);
    run_hc_case(17);
    run_activation_case();
    for (int M : {1, 17}) {
        run_norm_case(M, 3072, true);
        run_norm_case(M, 128, true);
        run_norm_case(M, 768, false);
        run_norm_case(M, 3072, false);
        run_norm_case(M, 64, false);
    }
    run_vec_add_case();
    run_graph_case();
    if (failures == 0) {
        std::puts("[test_nemochonk_hc_ffn] ALL PASSED");
        return 0;
    }
    std::fprintf(stderr, "[test_nemochonk_hc_ffn] %d FAILURES\n", failures);
    return 1;
}
