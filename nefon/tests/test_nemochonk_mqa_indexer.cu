// NemoChonk NoPE MQA + Lightning Indexer tests.
// The CPU oracle below is independent of the CUDA kernels and uses FP64.
// All tensors are synthetic; peak VRAM is strictly below 32 MiB.

#include "nemochonk_kernels.cuh"
#include "kvarn_kv.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <vector>

namespace {

using namespace hf::nemochonk;

constexpr int N_Q = 16;
constexpr int D = 256;
constexpr int H_IDX = 4;
constexpr int D_IDX = 128;
constexpr int GROUP = 128;
constexpr int STAGING_TILES = 2;
constexpr float NEG_INF = -1.0e29f;

int failures = 0;
size_t live_device_bytes = 0;
size_t peak_device_bytes = 0;
size_t baseline_free_bytes = 0;
size_t peak_free_delta_bytes = 0;
cudaStream_t stream = nullptr;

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
void upload(DeviceBuffer<T>& dst, const T* src, size_t count) {
    CUDA_OK(cudaMemcpyAsync(dst.p, src, count * sizeof(T), cudaMemcpyHostToDevice, stream));
}

template <typename T>
std::vector<T> device_read(const T* src, size_t count) {
    std::vector<T> dst(count);
    CUDA_OK(cudaMemcpyAsync(dst.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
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

double cosine(const std::vector<float>& a, const std::vector<double>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        aa += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        bb += b[i] * b[i];
    }
    return dot / std::sqrt(std::max(aa * bb, 1.0e-300));
}

struct Data {
    std::vector<float> q;   // [M, N_Q, D]
    std::vector<float> k;   // [n_kv, D]
    std::vector<float> v;   // [n_kv, D]
    std::vector<float> qi;  // [M, H_IDX, D_IDX]
    std::vector<float> w;   // [M, H_IDX]
    std::vector<float> ki;  // [n_kv, D_IDX]
    int n_kv = 0;
    int m = 0;
};

Data make_data(int n_kv, int m, int salt) {
    Data x;
    x.n_kv = n_kv;
    x.m = m;
    x.q.resize(static_cast<size_t>(n_kv) * N_Q * D);
    x.k.resize(static_cast<size_t>(n_kv) * D);
    x.v.resize(static_cast<size_t>(n_kv) * D);
    x.qi.resize(static_cast<size_t>(n_kv) * H_IDX * D_IDX);
    x.w.resize(static_cast<size_t>(n_kv) * H_IDX);
    x.ki.resize(static_cast<size_t>(n_kv) * D_IDX);
    for (int i = 0; i < n_kv * N_Q * D; ++i) {
        x.q[i] = static_cast<float>(0.11 * std::sin(0.017 * (i % D + 1) + 0.13 * (i / (N_Q * D)) + 0.07 * salt)
                                  + 0.01 * std::cos(0.031 * (i % D + 1) + 0.05 * salt));
    }
    for (int p = 0; p < n_kv; ++p) {
        for (int d = 0; d < D; ++d) {
            x.k[static_cast<size_t>(p) * D + d] = static_cast<float>(
                0.16 * std::cos(0.013 * (d + 1) + 0.11 * p + 0.05 * salt));
            x.v[static_cast<size_t>(p) * D + d] = static_cast<float>(
                0.22 * std::sin(0.009 * (d + 1) + 0.17 * p + 0.03 * salt));
        }
        for (int d = 0; d < D_IDX; ++d) {
            x.ki[static_cast<size_t>(p) * D_IDX + d] = static_cast<float>(
                0.14 * std::cos(0.015 * (d + 1) + 0.07 * p + 0.09 * salt));
        }
    }
    for (int i = 0; i < n_kv * H_IDX * D_IDX; ++i) {
        x.qi[i] = static_cast<float>(0.18 * std::sin(0.021 * (i % D_IDX + 1) + 0.19 * (i / (H_IDX * D_IDX)) + 0.04 * salt)
                                   + 0.02 * std::cos(0.037 * (i % D_IDX + 1) + 0.02 * salt));
    }
    for (int i = 0; i < n_kv * H_IDX; ++i) {
        x.w[i] = static_cast<float>(0.35 * std::cos(0.31 * (i % H_IDX) + 0.23 * (i / H_IDX) + 0.11 * salt));
    }
    return x;
}

struct CacheBuffers {
    DeviceBuffer<uint8_t> k;
    DeviceBuffer<uint8_t> v;
    DeviceBuffer<uint8_t> packed;
    DeviceBuffer<uint8_t> tail_k;
    DeviceBuffer<uint8_t> tail_v;
    DeviceBuffer<float> rot;
    DeviceBuffer<int32_t> state;
    NemoChonkKvCache cache{};

    void init(NemoChonkKvMode mode, int capacity) {
        cache = NemoChonkKvCache{};
        cache.capacity_tokens = capacity;
        cache.staging_tiles = STAGING_TILES;
        if (mode == NemoChonkKvMode::INT8) {
            k.alloc(static_cast<size_t>(capacity) * 260);
            v.alloc(static_cast<size_t>(capacity) * 260);
            cache.k = k.p;
            cache.v = v.p;
        } else {
            const int vb = (mode == NemoChonkKvMode::KVARN_K4V2) ? 2 : 4;
            const auto layout = hf::kvarn::KVarNTileLayout::make(D, 4, vb);
            const int tiles = (capacity + GROUP - 1) / GROUP;
            packed.alloc(static_cast<size_t>(tiles) * layout.tile_bytes);
            tail_k.alloc(static_cast<size_t>(STAGING_TILES) * GROUP * D * sizeof(__nv_bfloat16));
            tail_v.alloc(static_cast<size_t>(STAGING_TILES) * GROUP * D * sizeof(__nv_bfloat16));
            rot.alloc(static_cast<size_t>(STAGING_TILES) * GROUP * D);
            state.alloc(1);
            CUDA_OK(cudaMemsetAsync(state.p, 0, sizeof(int32_t), stream));
            cache.packed = packed.p;
            cache.tail_k = reinterpret_cast<__nv_bfloat16*>(tail_k.p);
            cache.tail_v = reinterpret_cast<__nv_bfloat16*>(tail_v.p);
            cache.rot_scratch = rot.p;
            cache.state = state.p;
        }
    }
};

std::vector<double> ref_topk_scores(const Data& x, int past, int m, int p) {
    std::vector<double> score(H_IDX, 0.0);
    const double scale = 1.0 / std::sqrt(static_cast<double>(D_IDX * H_IDX));
    for (int h = 0; h < H_IDX; ++h) {
        double dot = 0.0;
        for (int d = 0; d < D_IDX; ++d) {
            const double q = x.qi[((static_cast<size_t>(past) + m) * H_IDX + h) * D_IDX + d];
            const double k = __half2float(__float2half(
                x.ki[static_cast<size_t>(p) * D_IDX + d]));
            dot += q * k;
        }
        score[h] = std::max(dot, 0.0) * x.w[(static_cast<size_t>(past) + m) * H_IDX + h] * scale;
    }
    double total = 0.0;
    for (double s : score) total += s;
    return {total};
}

std::vector<std::vector<int>> ref_topk(const Data& x, int past, int top_k) {
    std::vector<std::vector<int>> result(x.m);
    for (int m = 0; m < x.m; ++m) {
        const int n_valid = past + m + 1;
        std::vector<int> ids(n_valid);
        std::iota(ids.begin(), ids.end(), 0);
        std::sort(ids.begin(), ids.end(), [&](int a, int b) {
            const double sa = ref_topk_scores(x, past, m, a)[0];
            const double sb = ref_topk_scores(x, past, m, b)[0];
            if (sa != sb) return sa > sb;
            return a < b;
        });
        if (static_cast<int>(ids.size()) > top_k) ids.resize(top_k);
        std::sort(ids.begin(), ids.end());
        result[m] = std::move(ids);
    }
    return result;
}

std::vector<double> ref_attend(const Data& x, int past,
                               const std::vector<std::vector<int>>* selected = nullptr) {
    std::vector<double> out(static_cast<size_t>(x.m) * N_Q * D, 0.0);
    for (int m = 0; m < x.m; ++m) {
        const int pos = past + m;
        for (int h = 0; h < N_Q; ++h) {
            std::vector<int> ids;
            if (selected != nullptr) {
                ids = (*selected)[m];
            } else {
                ids.resize(pos + 1);
                std::iota(ids.begin(), ids.end(), 0);
            }
            std::vector<double> scores(ids.size(), NEG_INF);
            double max_score = NEG_INF;
            for (size_t j = 0; j < ids.size(); ++j) {
                const int p = ids[j];
                if (p < 0 || p > pos) continue;
                double dot = 0.0;
                for (int d = 0; d < D; ++d) {
                    dot += static_cast<double>(x.q[((static_cast<size_t>(past) + m) * N_Q + h) * D + d]) *
                           x.k[static_cast<size_t>(p) * D + d];
                }
                scores[j] = dot * 0.0625;
                max_score = std::max(max_score, scores[j]);
            }
            double sum = 0.0;
            for (size_t j = 0; j < ids.size(); ++j) {
                if (scores[j] > NEG_INF / 2) {
                    scores[j] = std::exp(scores[j] - max_score);
                    sum += scores[j];
                } else {
                    scores[j] = 0.0;
                }
            }
            if (sum <= 0.0) continue;
            for (size_t j = 0; j < ids.size(); ++j) {
                const int p = ids[j];
                if (p < 0 || p > pos) continue;
                const double prob = scores[j] / sum;
                for (int d = 0; d < D; ++d) {
                    out[(static_cast<size_t>(m) * N_Q + h) * D + d] +=
                        prob * x.v[static_cast<size_t>(p) * D + d];
                }
            }
        }
    }
    return out;
}

void upload_chunk(DeviceBuffer<float>& kb, DeviceBuffer<float>& vb,
                  const Data& x, int begin, int count) {
    upload(kb, x.k.data() + static_cast<size_t>(begin) * D, static_cast<size_t>(count) * D);
    upload(vb, x.v.data() + static_cast<size_t>(begin) * D, static_cast<size_t>(count) * D);
}

std::vector<float> compute_dense(NemoChonkKvMode mode, const Data& x, int past) {
    CacheBuffers cb;
    cb.init(mode, x.n_kv);
    DeviceBuffer<float> kb(static_cast<size_t>(7) * D);
    DeviceBuffer<float> vb(static_cast<size_t>(7) * D);
    int built = 0;
    while (built < past) {
        const int count = std::min(7, past - built);
        upload_chunk(kb, vb, x, built, count);
        launch_mqa_append_kv(kb.p, vb.p, cb.cache, count, D, mode, built, stream);
        CUDA_OK(cudaStreamSynchronize(stream));
        built += count;
    }
    const int m = x.m;
    upload_chunk(kb, vb, x, past, m);
    launch_mqa_append_kv(kb.p, vb.p, cb.cache, m, D, mode, past, stream);
    DeviceBuffer<float> q(static_cast<size_t>(m) * N_Q * D);
    DeviceBuffer<float> out(static_cast<size_t>(m) * N_Q * D);
    upload(q, x.q.data() + static_cast<size_t>(past) * N_Q * D,
           static_cast<size_t>(m) * N_Q * D);
    launch_mqa_nope_attend(q.p, out.p, cb.cache, nullptr, m, N_Q, D, 2048, mode, past, stream);
    CUDA_OK(cudaStreamSynchronize(stream));
    return device_read(out.p, static_cast<size_t>(m) * N_Q * D);
}

void run_dense_case(NemoChonkKvMode mode, int m, int n_kv, int salt) {
    Data x = make_data(n_kv, m, salt);
    const int past = n_kv - m;
    const std::vector<float> actual = compute_dense(mode, x, past);
    const std::vector<double> expected = ref_attend(x, past);
    if (mode == NemoChonkKvMode::INT8) {
        check_close(actual, expected, 2.0e-2, "dense INT8 MQA matches FP64");
        expect(cosine(actual, expected) >= 0.9995, "dense INT8 cosine >= 0.9995");
    } else if (mode == NemoChonkKvMode::KVARN_K4V4) {
        expect(cosine(actual, expected) >= 0.995, "dense K4V4 cosine >= 0.995");
    } else {
        expect(cosine(actual, expected) >= 0.985, "dense K4V2 cosine >= 0.985");
    }
}

void run_no_rope_case() {
    Data a = make_data(64, 1, 91);
    for (int d = 0; d < D; ++d) a.k[5 * D + d] = a.k[50 * D + d];
    Data b = a;
    for (int d = 0; d < D; ++d) std::swap(b.v[5 * D + d], b.v[50 * D + d]);
    const std::vector<float> out_a = compute_dense(NemoChonkKvMode::INT8, a, 63);
    const std::vector<float> out_b = compute_dense(NemoChonkKvMode::INT8, b, 63);
    check_close(out_b, std::vector<double>(out_a.begin(), out_a.end()), 1.0e-5,
                "swapping equal-K/V rows is position invariant (zero RoPE)");
}

void run_sparse_case() {
    constexpr int N_KV = 256;
    constexpr int M = 5;
    constexpr int TOP_K = 32;
    const int past = N_KV - M;
    Data x = make_data(N_KV, M, 17);
    CacheBuffers cb;
    cb.init(NemoChonkKvMode::INT8, N_KV);
    DeviceBuffer<float> kb(static_cast<size_t>(7) * D);
    DeviceBuffer<float> vb(static_cast<size_t>(7) * D);
    int built = 0;
    while (built < past) {
        const int count = std::min(7, past - built);
        upload_chunk(kb, vb, x, built, count);
        launch_mqa_append_kv(kb.p, vb.p, cb.cache, count, D, NemoChonkKvMode::INT8, built, stream);
        CUDA_OK(cudaStreamSynchronize(stream));
        built += count;
    }
    upload_chunk(kb, vb, x, past, M);
    launch_mqa_append_kv(kb.p, vb.p, cb.cache, M, D, NemoChonkKvMode::INT8, past, stream);

    DeviceBuffer<float> ki(static_cast<size_t>(N_KV) * D_IDX);
    DeviceBuffer<__half> kcache(static_cast<size_t>(N_KV) * D_IDX);
    upload(ki, x.ki.data(), x.ki.size());
    launch_indexer_write_k(ki.p, kcache.p, N_KV, 0, D_IDX, stream);
    DeviceBuffer<float> q(static_cast<size_t>(M) * N_Q * D);
    DeviceBuffer<float> qi(static_cast<size_t>(M) * H_IDX * D_IDX);
    DeviceBuffer<float> w(static_cast<size_t>(M) * H_IDX);
    DeviceBuffer<float> out(static_cast<size_t>(M) * N_Q * D);
    upload(q, x.q.data() + static_cast<size_t>(past) * N_Q * D, static_cast<size_t>(M) * N_Q * D);
    upload(qi, x.qi.data() + static_cast<size_t>(past) * H_IDX * D_IDX, static_cast<size_t>(M) * H_IDX * D_IDX);
    upload(w, x.w.data() + static_cast<size_t>(past) * H_IDX, static_cast<size_t>(M) * H_IDX);
    DeviceBuffer<int32_t> topk(static_cast<size_t>(M) * TOP_K);
    DeviceBuffer<float> scores(static_cast<size_t>(N_KV) * M);
    launch_indexer_score_and_topk(qi.p, w.p, kcache.p, topk.p, scores.p,
                                  M, past, D_IDX, H_IDX, TOP_K, stream);
    launch_mqa_nope_attend(q.p, out.p, cb.cache, topk.p, M, N_Q, D, TOP_K,
                           NemoChonkKvMode::INT8, past, stream);
    CUDA_OK(cudaStreamSynchronize(stream));

    const std::vector<int32_t> actual_topk = device_read(topk.p, static_cast<size_t>(M) * TOP_K);
    const auto expected_topk = ref_topk(x, past, TOP_K);
    for (int m = 0; m < M; ++m) {
        std::vector<int> actual;
        for (int j = 0; j < TOP_K; ++j) {
            const int p = actual_topk[static_cast<size_t>(m) * TOP_K + j];
            expect(p <= past + m, "causal top-K contains no future index");
            if (p >= 0) actual.push_back(p);
        }
        std::sort(actual.begin(), actual.end());
        expect(actual == expected_topk[m], "100% causal top-K recall vs FP64");
    }
    const std::vector<double> expected = ref_attend(x, past, &expected_topk);
    check_close(device_read(out.p, static_cast<size_t>(M) * N_Q * D), expected, 2.0e-2,
                "sparse MQA matches independent FP64 top-K oracle");
}

void run_graph_boundary_case() {
    constexpr int N_KV = 34;
    constexpr int TOP_K = 32;
    Data x = make_data(N_KV, 1, 123);
    CacheBuffers cb;
    cb.init(NemoChonkKvMode::INT8, N_KV);
    DeviceBuffer<float> kb(D);
    DeviceBuffer<float> vb(D);
    for (int p = 0; p < 30; ++p) {
        upload(kb, x.k.data() + static_cast<size_t>(p) * D, D);
        upload(vb, x.v.data() + static_cast<size_t>(p) * D, D);
        launch_mqa_append_kv(kb.p, vb.p, cb.cache, 1, D, NemoChonkKvMode::INT8, p, stream);
        CUDA_OK(cudaStreamSynchronize(stream));
    }
    DeviceBuffer<float> ki_all(static_cast<size_t>(30) * D_IDX);
    DeviceBuffer<__half> kcache(static_cast<size_t>(N_KV) * D_IDX);
    upload(ki_all, x.ki.data(), ki_all.bytes_ / sizeof(float));
    launch_indexer_write_k(ki_all.p, kcache.p, 30, 0, D_IDX, stream);
    CUDA_OK(cudaStreamSynchronize(stream));

    DeviceBuffer<int32_t> past(1);
    const int32_t initial_past = 30;
    CUDA_OK(cudaMemcpyAsync(past.p, &initial_past, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    DeviceBuffer<float> q(D * N_Q), qi(H_IDX * D_IDX), w(H_IDX);
    DeviceBuffer<float> k_tok(D), v_tok(D), ki_tok(D_IDX);
    DeviceBuffer<float> out(N_Q * D);
    DeviceBuffer<int32_t> topk(TOP_K);
    DeviceBuffer<float> scores(N_KV);

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    launch_mqa_append_kv(k_tok.p, v_tok.p, cb.cache, 1, D, NemoChonkKvMode::INT8, past.p, stream);
    launch_indexer_write_k(ki_tok.p, kcache.p, 1, past.p, D_IDX, stream);
    launch_indexer_score_and_topk(qi.p, w.p, kcache.p, topk.p, scores.p,
                                  1, past.p, D_IDX, H_IDX, TOP_K, stream);
    launch_mqa_nope_attend(q.p, out.p, cb.cache, topk.p, 1, N_Q, D, TOP_K,
                           NemoChonkKvMode::INT8, past.p, stream);
    launch_mqa_advance_past_len(past.p, 1, stream);
    CUDA_OK(cudaStreamEndCapture(stream, &graph));
    CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    expect(graph != nullptr && exec != nullptr, "M=1 MQA+Indexer step captures into CUDA Graph");

    for (int step = 0; step < 4; ++step) {
        const int p = 30 + step;
        upload(q, x.q.data() + static_cast<size_t>(p) * N_Q * D, N_Q * D);
        upload(qi, x.qi.data() + static_cast<size_t>(p) * H_IDX * D_IDX, H_IDX * D_IDX);
        upload(w, x.w.data() + static_cast<size_t>(p) * H_IDX, H_IDX);
        upload(k_tok, x.k.data() + static_cast<size_t>(p) * D, D);
        upload(v_tok, x.v.data() + static_cast<size_t>(p) * D, D);
        upload(ki_tok, x.ki.data() + static_cast<size_t>(p) * D_IDX, D_IDX);
        CUDA_OK(cudaStreamSynchronize(stream));

        Data one = x;
        one.m = 1;
        // q/qi/w remain full sequence arrays; the oracle uses past + m.
        std::vector<double> expected;
        std::vector<std::vector<int>> expected_topk;
        if (p + 1 > TOP_K) {
            expected_topk = ref_topk(one, p, TOP_K);
            expected = ref_attend(one, p, &expected_topk);
        } else {
            expected = ref_attend(one, p);
        }
        CUDA_OK(cudaGraphLaunch(exec, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        check_close(device_read(out.p, N_Q * D), expected, 2.0e-2,
                    "CUDA Graph replay matches FP64 across top-K boundary");
        const int32_t got_past = device_read(past.p, 1)[0];
        expect(got_past == p + 1, "CUDA Graph advances device past_len");
        if (p + 1 > TOP_K) {
            const std::vector<int32_t> got = device_read(topk.p, TOP_K);
            std::vector<int> actual;
            for (int j = 0; j < TOP_K; ++j) if (got[j] >= 0) actual.push_back(got[j]);
            std::sort(actual.begin(), actual.end());
            expect(actual == expected_topk[0], "CUDA Graph sparse top-K remains exact");
        }
    }
    CUDA_OK(cudaGraphExecDestroy(exec));
    CUDA_OK(cudaGraphDestroy(graph));
}

} // namespace

int main() {
    std::printf("== test_nemochonk_mqa_indexer ==\n");
    CUDA_OK(cudaFree(nullptr));
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    size_t baseline_total_bytes = 0;
    CUDA_OK(cudaMemGetInfo(&baseline_free_bytes, &baseline_total_bytes));

    for (int m : {1, 7}) {
        run_dense_case(NemoChonkKvMode::INT8, m, 64, 10 + m);
        run_dense_case(NemoChonkKvMode::KVARN_K4V4, m, 64, 20 + m);
        run_dense_case(NemoChonkKvMode::KVARN_K4V2, m, 64, 30 + m);
    }
    run_no_rope_case();
    run_sparse_case();
    run_graph_boundary_case();

    expect(peak_device_bytes < 32ull * 1024 * 1024,
           "MQA/Indexer test peak requested allocations are strictly below 32 MiB");
    expect(peak_free_delta_bytes < 32ull * 1024 * 1024,
           "MQA/Indexer test measured free-memory delta is strictly below 32 MiB");
    expect(live_device_bytes == 0, "all MQA/Indexer test device buffers are released");
    std::printf("[test_nemochonk_mqa_indexer] peak_device_allocation=%.2f MiB\n",
                static_cast<double>(peak_device_bytes) / (1024.0 * 1024.0));
    std::printf("[test_nemochonk_mqa_indexer] peak_free_memory_delta=%.2f MiB\n",
                static_cast<double>(peak_free_delta_bytes) / (1024.0 * 1024.0));
    CUDA_OK(cudaStreamDestroy(stream));
    if (failures == 0) {
        std::puts("[test_nemochonk_mqa_indexer] ALL PASSED");
        return 0;
    }
    std::fprintf(stderr, "[test_nemochonk_mqa_indexer] %d FAILURES\n", failures);
    return 1;
}
