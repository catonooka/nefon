#include "nemochonk_full_gpu.cuh"

#include "arena_allocator.cuh"
#include "ggml_quants.cuh"
#include "in_graph_moe_cache.cuh"
#include "kvarn_kv.cuh"
#include "lsa_rope_utils.hpp"
#include "nemochonk_kernels.cuh"
#include "nemochonk_moe.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#if !defined(_WIN32)
#include <fcntl.h>
#endif

namespace hf {
namespace {

constexpr size_t kAlign = 256;
constexpr int kMaxVerifySteps = 8;

__global__ void nemochonk_argmax_rows_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ out_ids, int M, int V)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const float* row = logits + static_cast<size_t>(m) * static_cast<size_t>(V);
    const int tid = threadIdx.x;
    float best_v = -3.402823466e+38f;
    int32_t best_i = 0;
    for (int i = tid; i < V; i += blockDim.x) {
        const float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float ov = s_val[tid + stride];
            const int32_t oi = s_idx[tid + stride];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_ids[m] = s_idx[0];
}

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("NemoChonkFullGpu: ") + what + ": " + cudaGetErrorString(err));
    }
}

inline void check_cublas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("NemoChonkFullGpu: ") + what + ": cublas error " + std::to_string(int(st)));
    }
}

inline size_t align256(size_t n) {
    return (n + kAlign - 1) & ~(kAlign - 1);
}

inline void fadvise_dontneed_shards(const GgufLoader& loader) {
#if !defined(_WIN32)
    for (size_t s = 0; s < loader.num_shards(); ++s) {
        const int fd = loader.shard_fd(static_cast<int>(s));
        if (fd >= 0) {
            (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        }
    }
#else
    (void)loader;
#endif
}

struct DevQuantMatrix {
    void* ptr = nullptr;
    uint32_t type = 0;
    int K = 0;
    int N = 0;
    size_t bytes = 0;
};

std::vector<float> load_f32_host(const GgufLoader& loader, const std::string& name) {
    const auto& ti = loader.get_tensor(name);
    size_t count = 1;
    for (uint64_t d : ti.dims) count *= static_cast<size_t>(d);
    std::vector<float> out(count);
    const uint8_t* raw = static_cast<const uint8_t*>(loader.raw_ptr(name));
    if (ti.type == uint32_t(GgmlType::F32)) {
        std::memcpy(out.data(), raw, count * sizeof(float));
        return out;
    }
    const int k = ti.dims.empty() ? static_cast<int>(count) : static_cast<int>(ti.dims[0]);
    const int n = ti.dims.size() <= 1 ? 1 : static_cast<int>(count / static_cast<size_t>(k));
    const size_t rb = ggml_q::row_bytes(ti.type, k);
    if (rb == 0) throw std::runtime_error("NemoChonkFullGpu: unsupported F32 host load type for " + name);
    for (int r = 0; r < n; ++r) {
        ggml_q::dequant_row_cpu(ti.type, raw + static_cast<size_t>(r) * rb,
                                out.data() + static_cast<size_t>(r) * k, k);
    }
    return out;
}

nemochonk::NemoChonkKvMode parse_kv_mode(const std::string& mode) {
    if (mode == "kvarn-k4v2" || mode == "k4v2") return nemochonk::NemoChonkKvMode::KVARN_K4V2;
    if (mode == "kvarn-k4v4" || mode == "k4v4") return nemochonk::NemoChonkKvMode::KVARN_K4V4;
    return nemochonk::NemoChonkKvMode::INT8;
}

} // namespace

struct NemoChonkFullGpuRunner::Impl {
    struct LayerWeights {
        bool has_gdp3 = false;
        bool has_mqa = false;
        bool has_dense_ffn = false;
        bool has_moe = false;
        int moe_idx = -1;
        int mqa_idx = -1;
        int gdp_idx = -1;
        int ff_dim = 0;
        int ff_shared = 0;

        float* hc_attn_read = nullptr;
        float* hc_attn_write = nullptr;
        float* hc_attn_mix = nullptr;
        float* attn_norm = nullptr;

        DevQuantMatrix attn_q;
        DevQuantMatrix attn_k;
        DevQuantMatrix attn_v;
        DevQuantMatrix attn_output;

        // GDP3
        DevQuantMatrix attn_gate;
        DevQuantMatrix ssm_alpha;
        DevQuantMatrix ssm_beta;
        float* ssm_conv1d = nullptr;
        float* ssm_a = nullptr;
        float* ssm_dt_bias = nullptr;
        float* ssm_norm = nullptr;

        // MQA + Indexer
        DevQuantMatrix idx_k;
        DevQuantMatrix idx_qb;
        DevQuantMatrix idx_proj;
        float* idx_knorm_w = nullptr;
        float* idx_knorm_b = nullptr;
        float* idx_qnorm_w = nullptr;
        float* idx_qnorm_b = nullptr;

        // Channel mixer (Dense FFN or Latent MoE)
        float* hc_ffn_read = nullptr;
        float* hc_ffn_write = nullptr;
        float* hc_ffn_mix = nullptr;
        float* ffn_norm = nullptr;

        // Dense FFN
        DevQuantMatrix ffn_up;
        DevQuantMatrix ffn_down;

        // Latent MoE
        float* hc_moe_read = nullptr;
        float* ffn_pre_exp_norm = nullptr;
        DevQuantMatrix ffn_latent_down;
        float* ffn_routed_norm = nullptr;
        DevQuantMatrix ffn_latent_up;
        DevQuantMatrix ffn_up_shexp;
        DevQuantMatrix ffn_down_shexp;
    };

    NemoChonkConfig cfg;
    NemoChonkEngineOptions options;
    nemochonk::NemoChonkKvMode kv_mode = nemochonk::NemoChonkKvMode::INT8;

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    std::unique_ptr<StaticGpuArena> dense_arena;
    std::unique_ptr<StaticGpuArena> moe_arena;
    nemochonk::NemoChonkMoePool moe_pool;

    // Global weights
    DevQuantMatrix w_embd;
    DevQuantMatrix w_output;
    float* d_output_norm = nullptr;
    float* d_hc_head_read = nullptr;
    std::vector<LayerWeights> layers;

    // Persistent GDP3 states (indexed by gdp_idx 0..num_gdp-1)
    int num_gdp = 0;
    size_t gdp_state_floats = 0;
    size_t gdp_conv_floats = 0;
    std::vector<float*> d_gdp_state;
    std::vector<float*> d_gdp_conv;
    std::vector<float*> d_gdp_state_hist; // (kMaxVerifySteps + 1) * gdp_state_floats
    std::vector<float*> d_gdp_conv_hist;  // (kMaxVerifySteps + 1) * gdp_conv_floats

    // Persistent MQA KV & Indexer K caches (indexed by mqa_idx 0..num_mqa-1)
    int num_mqa = 0;
    int max_seq = 65536;
    std::vector<nemochonk::NemoChonkKvCache> mqa_kv;
    std::vector<__half*> d_idx_k_cache;

    // Device sequence cursor
    int32_t* d_past_len = nullptr;
    int64_t cur_seq_len = 0;
    int64_t verify_pre_seq = 0;

    // Activation & GEMM scratch: MoE sweeps up to max_chunk (4096) tokens per PCIe pass,
    // while dense/GDP3/MQA/shared-expert buffers tile at dense_tile (<= 512) to preserve VRAM.
    int max_chunk = 4096;
    int dense_tile = 512;
    int32_t* d_tok_ids = nullptr;
    float* d_emb = nullptr;
    float* d_streams = nullptr;
    float* d_cur = nullptr;
    float* d_shortcut = nullptr;
    float* d_q = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;
    float* d_gate = nullptr;
    float* d_alpha = nullptr;
    float* d_beta_raw = nullptr;
    float* d_mixed = nullptr;
    float* d_g = nullptr;
    float* d_beta = nullptr;
    float* d_gdp_out = nullptr;
    float* d_attn_mixed = nullptr;
    float* d_attn_out = nullptr;
    float* d_ik_raw = nullptr;
    float* d_ik_norm = nullptr;
    float* d_iq_norm = nullptr;
    float* d_iq = nullptr;
    float* d_iw = nullptr;
    int32_t* d_topk_idx = nullptr;
    float* d_idx_scores = nullptr;
    float* d_latent = nullptr;
    float* d_routed_out = nullptr;
    float* d_routed_normed = nullptr;
    float* d_ffn_out = nullptr;
    float* d_ff_up = nullptr;
    float* d_sh_out = nullptr;
    float* d_hidden_normed = nullptr; // [max(kMaxVerifySteps, 1), H]
    float* d_logits = nullptr;        // [V]
    float* d_verify_logits = nullptr; // [kMaxVerifySteps, V]
    int32_t* d_verify_argmax = nullptr; // [kMaxVerifySteps]
    __nv_bfloat16* d_x_bf16 = nullptr;
    __nv_bfloat16* d_w_bf16 = nullptr;
    size_t w_bf16_elems = 0;
    __nv_bfloat16* d_y_bf16 = nullptr;
    float* d_moe_f32_scratch = nullptr;

    // Unified M=1 and M=2..kMaxVerifySteps CUDA Graphs
    cudaGraph_t m1_graph = nullptr;
    cudaGraphExec_t m1_graph_exec = nullptr;
    cudaGraph_t verify_graph[kMaxVerifySteps + 1] = {};
    cudaGraphExec_t verify_graph_exec[kMaxVerifySteps + 1] = {};
    bool warmed_verify[kMaxVerifySteps + 1] = {};
    uint64_t graph_captures_count = 0;
    uint64_t graph_replays_count = 0;
    bool warmed_m1 = false;
    int last_verify_m = 0;
    bool profile_enabled = false;
    uint64_t prof_verify_calls = 0;
    double prof_verify_ms_acc = 0.0;
    double prof_commit_ms_acc = 0.0;
    uint64_t prof_last_hits = 0;
    uint64_t prof_last_misses = 0;

    size_t total_vram = 0;
    bool loaded = false;

    ~Impl() { release(); }

    void destroy_graph() {
        if (m1_graph_exec) { cudaGraphExecDestroy(m1_graph_exec); m1_graph_exec = nullptr; }
        if (m1_graph) { cudaGraphDestroy(m1_graph); m1_graph = nullptr; }
        for (int m = 0; m <= kMaxVerifySteps; ++m) {
            if (verify_graph_exec[m]) { cudaGraphExecDestroy(verify_graph_exec[m]); verify_graph_exec[m] = nullptr; }
            if (verify_graph[m]) { cudaGraphDestroy(verify_graph[m]); verify_graph[m] = nullptr; }
            warmed_verify[m] = false;
        }
    }

    void release() {
        destroy_graph();
        moe_pool.release();
        moe_arena.reset();
        dense_arena.reset();
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        layers.clear();
        d_gdp_state.clear();
        d_gdp_conv.clear();
        d_gdp_state_hist.clear();
        d_gdp_conv_hist.clear();
        mqa_kv.clear();
        d_idx_k_cache.clear();
        total_vram = 0;
        cur_seq_len = 0;
        warmed_m1 = false;
        loaded = false;
    }

    DevQuantMatrix upload_quant(const GgufLoader& loader, const std::string& name, int K, int N) {
        const auto& ti = loader.get_tensor(name);
        const size_t rb = ggml_q::row_bytes(ti.type, K);
        if (rb == 0) throw std::runtime_error("NemoChonkFullGpu: unsupported quant type for " + name);
        const size_t nb = rb * static_cast<size_t>(N);
        if (ti.nbytes < nb) throw std::runtime_error("NemoChonkFullGpu: truncated tensor " + name);
        DevQuantMatrix m;
        m.ptr = dense_arena->alloc(nb, name.c_str(), kAlign);
        m.type = ti.type;
        m.K = K;
        m.N = N;
        m.bytes = nb;
        check_cuda(cudaMemcpyAsync(m.ptr, loader.raw_ptr(name), nb, cudaMemcpyHostToDevice, stream),
                   ("upload " + name).c_str());
        return m;
    }

    float* upload_f32(const GgufLoader& loader, const std::string& name, size_t expected_elems) {
        const auto host = load_f32_host(loader, name);
        if (host.size() != expected_elems) {
            throw std::runtime_error("NemoChonkFullGpu: shape mismatch for " + name);
        }
        float* dev = dense_arena->alloc_typed<float>(expected_elems, name.c_str());
        check_cuda(cudaMemcpyAsync(dev, host.data(), expected_elems * sizeof(float),
                                   cudaMemcpyHostToDevice, stream),
                   ("upload f32 " + name).c_str());
        return dev;
    }

    void run_linear(const DevQuantMatrix& w, const float* d_in, float* d_out, int M) {
        if (M == 1) {
            ggml_q::launch_ggml_gemv_f32(w.type, w.ptr, d_in, d_out, w.N, w.K, stream);
        } else {
            ggml_q::launch_ggml_linear(
                w.type, w.ptr, d_in, d_out, M, w.N, w.K,
                d_x_bf16, d_w_bf16, w_bf16_elems, d_y_bf16, cublas, stream);
        }
    }

    void run_linear_prequant(const DevQuantMatrix& w, const float* d_in, float* d_out,
                             int M, bool q8_ready) {
        if (q8_ready && w.type == uint32_t(GgmlType::Q8_0) &&
            M >= 2 && M <= 4 && (w.K & 31) == 0) {
            ggml_q::launch_ggml_q8_0_dp4a_prequant(w.ptr, d_x_bf16, d_out, M, w.N, w.K, stream);
            return;
        }
        run_linear(w, d_in, d_out, M);
    }

    bool init(const GgufLoader& loader, const NemoChonkConfig& c, const NemoChonkEngineOptions& opts) {
        release();
        cfg = c;
        options = opts;
        kv_mode = parse_kv_mode(opts.kv_cache_mode);

        // Require supported attention head width (128 or 256) for GPU MQA kernels.
        if (cfg.attention_key_length != 256 && cfg.attention_key_length != 128) {
            return false;
        }
        if (cfg.attention_key_length != cfg.attention_value_length) {
            return false;
        }

        if (opts.device_id >= 0) check_cuda(cudaSetDevice(opts.device_id), "cudaSetDevice");
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");
        check_cublas(cublasCreate(&cublas), "cublasCreate");
        check_cublas(cublasSetStream(cublas, stream), "cublasSetStream");
        check_cublas(cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");

        const int H = cfg.hidden_size;
        const int S = cfg.hc_streams;
        const int V = cfg.vocab_size;
        const int nq = cfg.attention_query_heads;
        const int dk = cfg.attention_key_length;
        const int dv = cfg.attention_value_length;
        const int di = cfg.indexer_key_length;
        const int hi = cfg.indexer_heads;
        const int D_lat = cfg.moe_latent_size;
        const int groups = cfg.ssm_groups;
        const int S_k = cfg.ssm_key_size;
        const int S_v = cfg.gdp3_value_per_head();
        const int R = cfg.ssm_householder_count;
        const int C_q = groups * S_k;
        const int C_k = groups * R * S_k;
        const int C_v = groups * R * S_v;
        const int C_all = cfg.gdp3_conv_channels();
        const int K_conv = cfg.ssm_conv_kernel;
        const int inner = cfg.ssm_inner_size;

        constexpr int kMaxPrefillChunk = 8192;
        constexpr int kDenseTileCap = 512;
        max_chunk = std::clamp(opts.prefill_batch > 0 ? opts.prefill_batch : kMaxPrefillChunk,
                               kMaxVerifySteps, kMaxPrefillChunk);
        dense_tile = std::min(max_chunk, kDenseTileCap);
        const int idx_scores_rows = std::min(dense_tile, 64);
        const int req_ctx = opts.max_seq_len > 0 ? opts.max_seq_len : std::min(cfg.context_length, 65536);
        max_seq = std::clamp(req_ctx, 2048, 262144);

        // 1. Measure exact resident dense + KV + GDP3 + scratch VRAM budget.
        size_t dense_bytes = 0;
        auto add_q = [&](const std::string& name, int K, int N) {
            const auto& ti = loader.get_tensor(name);
            dense_bytes += align256(ggml_q::row_bytes(ti.type, K) * static_cast<size_t>(N));
        };
        auto add_f = [&](size_t elems) { dense_bytes += align256(elems * sizeof(float)); };

        add_q("token_embd.weight", H, V);
        add_q("output.weight", H, V);
        add_f(H); // output_norm
        add_f(S); // hc_head_read

        num_gdp = 0;
        num_mqa = 0;
        int max_ff = 0;
        int max_ff_shared = 0;
        std::vector<int> moe_layer_indices;
        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& sp = cfg.layers[l];
            const std::string p = "blk." + std::to_string(l) + ".";
            add_f(S); add_f(S); add_f(S * S); add_f(H);
            if (sp.has_gdp3) {
                ++num_gdp;
                add_q(p + "attn_q.weight", H, C_q);
                add_q(p + "attn_k.weight", H, C_k);
                add_q(p + "attn_v.weight", H, C_v);
                add_q(p + "attn_gate.weight", H, inner);
                add_q(p + "ssm_alpha.weight", H, groups);
                add_q(p + "ssm_beta.weight", H, groups * R);
                add_f(static_cast<size_t>(C_all) * K_conv);
                add_f(groups); add_f(groups); add_f(inner);
                add_q(p + "attn_output.weight", inner, H);
            } else if (sp.has_mqa) {
                ++num_mqa;
                add_q(p + "attn_q.weight", H, nq * dk);
                add_q(p + "attn_k.weight", H, dk);
                add_q(p + "attn_v.weight", H, dv);
                add_q(p + "attn_output.weight", nq * dv, H);
                add_q(p + "indexer.attn_k.weight", H, di);
                add_q(p + "indexer.attn_q_b.weight", H, hi * di);
                add_q(p + "indexer.proj.weight", H, hi);
                add_f(di); add_f(di); add_f(H); add_f(H);
            }
            if (sp.has_moe) {
                moe_layer_indices.push_back(l);
                const int ff_sh = static_cast<int>(loader.get_tensor(p + "ffn_up_shexp.weight").dims[1]);
                max_ff_shared = std::max(max_ff_shared, ff_sh);
                add_f(S); add_f(H); // hc_moe_read, ffn_pre_exp_norm
                add_f(S); add_f(S); add_f(S * S); add_f(H);
                add_q(p + "ffn_latent_down.weight", H, D_lat);
                add_f(D_lat);
                add_q(p + "ffn_latent_up.weight", D_lat, H);
                add_q(p + "ffn_up_shexp.weight", H, ff_sh);
                add_q(p + "ffn_down_shexp.weight", ff_sh, H);
            } else if (sp.has_dense_ffn) {
                max_ff = std::max(max_ff, sp.ff_dense);
                add_f(S); add_f(S); add_f(S * S); add_f(H);
                add_q(p + "ffn_up.weight", H, sp.ff_dense);
                add_q(p + "ffn_down.weight", sp.ff_dense, H);
            }
        }

        // GDP3 states + rollback history
        gdp_state_floats = static_cast<size_t>(groups) * S_k * S_v;
        gdp_conv_floats = static_cast<size_t>(cfg.gdp3_conv_state_len()) * C_all;
        const size_t gdp_total = static_cast<size_t>(num_gdp) * (
            align256(gdp_state_floats * sizeof(float)) +
            align256(gdp_conv_floats * sizeof(float)) +
            align256((kMaxVerifySteps + 1) * gdp_state_floats * sizeof(float)) +
            align256((kMaxVerifySteps + 1) * gdp_conv_floats * sizeof(float)));

        // MQA KV + Indexer K caches
        const size_t kv_row_stride = (static_cast<size_t>(dk) + 4u) & ~3u;
        size_t kv_per_layer = align256(static_cast<size_t>(max_seq) * di * sizeof(__half));
        if (kv_mode == nemochonk::NemoChonkKvMode::INT8) {
            kv_per_layer += 2 * align256(static_cast<size_t>(max_seq) * kv_row_stride);
        } else {
            const int vb = (kv_mode == nemochonk::NemoChonkKvMode::KVARN_K4V2) ? 2 : 4;
            const auto L = hf::kvarn::KVarNTileLayout::make(dk, 4, vb);
            const size_t n_tiles = (static_cast<size_t>(max_seq) + 127u) / 128u;
            kv_per_layer += align256(n_tiles * L.tile_bytes);
            kv_per_layer += 2 * align256(2u * 128u * dk * sizeof(__nv_bfloat16));
            kv_per_layer += align256(2u * 128u * dk * sizeof(float));
            kv_per_layer += align256(sizeof(int32_t));
        }
        const size_t mqa_total = static_cast<size_t>(num_mqa) * kv_per_layer;

        // Activation + BF16 GEMM + MoE scratch
        const int max_up_dim = std::max({max_ff, max_ff_shared, H});
        const int max_k_dim = std::max({H, max_up_dim, nq * dv, C_all});
        const int max_n_dim = std::max({H, max_up_dim, nq * dk, C_k, C_v, inner});
        w_bf16_elems = 16ULL * 1024ULL * 1024ULL; // 32 MiB BF16 weight/MoE scratch
        const size_t scratch_bytes =
            align256(max_chunk * sizeof(int32_t)) +
            align256(sizeof(int32_t)) + // d_past_len
            align256(static_cast<size_t>(dense_tile) * H * sizeof(float)) * 6 + // emb, cur, shortcut, attn_out, ffn_out, sh_out
            align256(static_cast<size_t>(max_chunk) * S * H * sizeof(float)) + // streams (full chunk)
            align256(static_cast<size_t>(dense_tile) * std::max(C_q, nq * dk) * sizeof(float)) + // q
            align256(static_cast<size_t>(dense_tile) * std::max(C_k, dk) * sizeof(float)) + // k
            align256(static_cast<size_t>(dense_tile) * std::max(C_v, dv) * sizeof(float)) + // v
            align256(static_cast<size_t>(dense_tile) * inner * sizeof(float)) * 2 + // gate, gdp_out
            align256(static_cast<size_t>(dense_tile) * groups * sizeof(float)) * 2 + // alpha, g
            align256(static_cast<size_t>(dense_tile) * groups * R * sizeof(float)) * 2 + // beta_raw, beta
            align256(static_cast<size_t>(dense_tile) * C_all * sizeof(float)) + // mixed
            align256(static_cast<size_t>(dense_tile) * std::max(inner, nq * dv) * sizeof(float)) + // attn_mixed
            align256(static_cast<size_t>(dense_tile) * di * sizeof(float)) * 2 + // ik_raw, ik_norm
            align256(static_cast<size_t>(dense_tile) * H * sizeof(float)) + // iq_norm
            align256(static_cast<size_t>(dense_tile) * hi * di * sizeof(float)) + // iq
            align256(static_cast<size_t>(dense_tile) * hi * sizeof(float)) + // iw
            align256(static_cast<size_t>(dense_tile) * std::max(1, cfg.indexer_top_k) * sizeof(int32_t)) + // topk
            align256(static_cast<size_t>(idx_scores_rows) * max_seq * sizeof(float)) + // idx_scores (64-token sliced)
            align256(static_cast<size_t>(max_chunk) * D_lat * sizeof(float)) * 2 + // latent, routed_out (full chunk)
            align256(static_cast<size_t>(dense_tile) * D_lat * sizeof(float)) + // routed_normed
            align256(static_cast<size_t>(dense_tile) * max_up_dim * sizeof(float)) + // ff_up
            align256(static_cast<size_t>(max_chunk) * H * sizeof(float)) + // hidden_normed (full chunk for draft sync)
            align256(static_cast<size_t>(V) * sizeof(float)) + // logits
            align256(static_cast<size_t>(kMaxVerifySteps) * V * sizeof(float)) + // verify_logits
            align256(static_cast<size_t>(kMaxVerifySteps) * sizeof(int32_t)) + // verify_argmax
            align256(static_cast<size_t>(dense_tile) * max_k_dim * sizeof(__nv_bfloat16)) +
            align256(w_bf16_elems * sizeof(__nv_bfloat16)) +
            align256(static_cast<size_t>(dense_tile) * max_n_dim * sizeof(__nv_bfloat16)) +
            align256(8ULL * (4096 + D_lat) * sizeof(float));

        const size_t dense_arena_bytes = hf::align_up(dense_bytes + gdp_total + mqa_total + scratch_bytes + (32ULL << 20), 1ULL << 20);
        dense_arena = std::make_unique<StaticGpuArena>();
        dense_arena->init(opts.device_id, dense_arena_bytes);

        // 2. Upload global & per-layer dense weights
        w_embd = upload_quant(loader, "token_embd.weight", H, V);
        w_output = upload_quant(loader, "output.weight", H, V);
        d_output_norm = upload_f32(loader, "output_norm.weight", H);
        d_hc_head_read = upload_f32(loader, "hc_head_read.weight", S);

        layers.resize(static_cast<size_t>(cfg.num_layers));
        int gdp_ord = 0, mqa_ord = 0, moe_ord = 0;
        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& sp = cfg.layers[l];
            auto& lw = layers[static_cast<size_t>(l)];
            lw.has_gdp3 = sp.has_gdp3;
            lw.has_mqa = sp.has_mqa;
            lw.has_dense_ffn = sp.has_dense_ffn;
            lw.has_moe = sp.has_moe;
            lw.ff_dim = sp.ff_dense;
            const std::string p = "blk." + std::to_string(l) + ".";

            lw.hc_attn_read = upload_f32(loader, p + "hc_attn_read.weight", S);
            lw.hc_attn_write = upload_f32(loader, p + "hc_attn_write.weight", S);
            lw.hc_attn_mix = upload_f32(loader, p + "hc_attn_mix.weight", S * S);
            lw.attn_norm = upload_f32(loader, p + "attn_norm.weight", H);

            if (sp.has_gdp3) {
                lw.gdp_idx = gdp_ord++;
                lw.attn_q = upload_quant(loader, p + "attn_q.weight", H, C_q);
                lw.attn_k = upload_quant(loader, p + "attn_k.weight", H, C_k);
                lw.attn_v = upload_quant(loader, p + "attn_v.weight", H, C_v);
                lw.attn_gate = upload_quant(loader, p + "attn_gate.weight", H, inner);
                lw.ssm_alpha = upload_quant(loader, p + "ssm_alpha.weight", H, groups);
                lw.ssm_beta = upload_quant(loader, p + "ssm_beta.weight", H, groups * R);
                lw.ssm_conv1d = upload_f32(loader, p + "ssm_conv1d.weight", static_cast<size_t>(C_all) * K_conv);
                lw.ssm_a = upload_f32(loader, p + "ssm_a.weight", groups);
                lw.ssm_dt_bias = upload_f32(loader, p + "ssm_dt.bias", groups);
                lw.ssm_norm = upload_f32(loader, p + "ssm_norm.weight", inner);
                lw.attn_output = upload_quant(loader, p + "attn_output.weight", inner, H);
            } else if (sp.has_mqa) {
                lw.mqa_idx = mqa_ord++;
                lw.attn_q = upload_quant(loader, p + "attn_q.weight", H, nq * dk);
                lw.attn_k = upload_quant(loader, p + "attn_k.weight", H, dk);
                lw.attn_v = upload_quant(loader, p + "attn_v.weight", H, dv);
                lw.attn_output = upload_quant(loader, p + "attn_output.weight", nq * dv, H);
                lw.idx_k = upload_quant(loader, p + "indexer.attn_k.weight", H, di);
                lw.idx_qb = upload_quant(loader, p + "indexer.attn_q_b.weight", H, hi * di);
                lw.idx_proj = upload_quant(loader, p + "indexer.proj.weight", H, hi);
                lw.idx_knorm_w = upload_f32(loader, p + "indexer.k_norm.weight", di);
                lw.idx_knorm_b = upload_f32(loader, p + "indexer.k_norm.bias", di);
                lw.idx_qnorm_w = upload_f32(loader, p + "indexer.q_norm.weight", H);
                lw.idx_qnorm_b = upload_f32(loader, p + "indexer.q_norm.bias", H);
            }

            if (sp.has_moe) {
                lw.moe_idx = moe_ord++;
                lw.ff_shared = static_cast<int>(loader.get_tensor(p + "ffn_up_shexp.weight").dims[1]);
                lw.hc_moe_read = upload_f32(loader, p + "hc_moe_read.weight", S);
                lw.ffn_pre_exp_norm = upload_f32(loader, p + "ffn_pre_exp_norm.weight", H);
                lw.hc_ffn_read = upload_f32(loader, p + "hc_ffn_read.weight", S);
                lw.hc_ffn_write = upload_f32(loader, p + "hc_ffn_write.weight", S);
                lw.hc_ffn_mix = upload_f32(loader, p + "hc_ffn_mix.weight", S * S);
                lw.ffn_norm = upload_f32(loader, p + "ffn_norm.weight", H);
                lw.ffn_latent_down = upload_quant(loader, p + "ffn_latent_down.weight", H, D_lat);
                lw.ffn_routed_norm = upload_f32(loader, p + "ffn_routed_norm.weight", D_lat);
                lw.ffn_latent_up = upload_quant(loader, p + "ffn_latent_up.weight", D_lat, H);
                lw.ffn_up_shexp = upload_quant(loader, p + "ffn_up_shexp.weight", H, lw.ff_shared);
                lw.ffn_down_shexp = upload_quant(loader, p + "ffn_down_shexp.weight", lw.ff_shared, H);
            } else if (sp.has_dense_ffn) {
                lw.hc_ffn_read = upload_f32(loader, p + "hc_ffn_read.weight", S);
                lw.hc_ffn_write = upload_f32(loader, p + "hc_ffn_write.weight", S);
                lw.hc_ffn_mix = upload_f32(loader, p + "hc_ffn_mix.weight", S * S);
                lw.ffn_norm = upload_f32(loader, p + "ffn_norm.weight", H);
                lw.ffn_up = upload_quant(loader, p + "ffn_up.weight", H, sp.ff_dense);
                lw.ffn_down = upload_quant(loader, p + "ffn_down.weight", sp.ff_dense, H);
            }
        }

        // 3. Allocate GDP3 states + rollback history
        d_gdp_state.resize(static_cast<size_t>(num_gdp));
        d_gdp_conv.resize(static_cast<size_t>(num_gdp));
        d_gdp_state_hist.resize(static_cast<size_t>(num_gdp));
        d_gdp_conv_hist.resize(static_cast<size_t>(num_gdp));
        for (int g = 0; g < num_gdp; ++g) {
            d_gdp_state[g] = dense_arena->alloc_typed<float>(gdp_state_floats, "gdp_state");
            d_gdp_conv[g] = dense_arena->alloc_typed<float>(gdp_conv_floats, "gdp_conv");
            d_gdp_state_hist[g] = dense_arena->alloc_typed<float>((kMaxVerifySteps + 1) * gdp_state_floats, "gdp_state_hist");
            d_gdp_conv_hist[g] = dense_arena->alloc_typed<float>((kMaxVerifySteps + 1) * gdp_conv_floats, "gdp_conv_hist");
        }

        // 4. Allocate MQA KV & Indexer K caches
        mqa_kv.resize(static_cast<size_t>(num_mqa));
        d_idx_k_cache.resize(static_cast<size_t>(num_mqa));
        for (int m = 0; m < num_mqa; ++m) {
            auto& kv = mqa_kv[static_cast<size_t>(m)];
            kv.capacity_tokens = max_seq;
            kv.staging_tiles = 2;
            d_idx_k_cache[static_cast<size_t>(m)] = dense_arena->alloc_typed<__half>(static_cast<size_t>(max_seq) * di, "idx_k_cache");
            if (kv_mode == nemochonk::NemoChonkKvMode::INT8) {
                kv.k = dense_arena->alloc(static_cast<size_t>(max_seq) * kv_row_stride, "mqa_k_int8", kAlign);
                kv.v = dense_arena->alloc(static_cast<size_t>(max_seq) * kv_row_stride, "mqa_v_int8", kAlign);
            } else {
                const int vb = (kv_mode == nemochonk::NemoChonkKvMode::KVARN_K4V2) ? 2 : 4;
                const auto L = hf::kvarn::KVarNTileLayout::make(dk, 4, vb);
                const size_t n_tiles = (static_cast<size_t>(max_seq) + 127u) / 128u;
                kv.packed = static_cast<uint8_t*>(dense_arena->alloc(n_tiles * L.tile_bytes, "mqa_kvarn_packed", kAlign));
                kv.tail_k = dense_arena->alloc_typed<__nv_bfloat16>(2u * 128u * dk, "mqa_tail_k");
                kv.tail_v = dense_arena->alloc_typed<__nv_bfloat16>(2u * 128u * dk, "mqa_tail_v");
                kv.rot_scratch = dense_arena->alloc_typed<float>(2u * 128u * dk, "mqa_rot_scratch");
                kv.state = dense_arena->alloc_typed<int32_t>(1, "mqa_kvarn_state");
            }
        }

        // 5. Allocate activation & GEMM scratch (full max_chunk only for cross-layer/MoE buffers)
        d_tok_ids = dense_arena->alloc_typed<int32_t>(max_chunk, "tok_ids");
        d_past_len = dense_arena->alloc_typed<int32_t>(1, "past_len");
        d_emb = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * H, "emb");
        d_streams = dense_arena->alloc_typed<float>(static_cast<size_t>(max_chunk) * S * H, "streams");
        d_cur = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * H, "cur");
        d_shortcut = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * H, "shortcut");
        d_q = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * std::max(C_q, nq * dk), "q");
        d_k = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * std::max(C_k, dk), "k");
        d_v = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * std::max(C_v, dv), "v");
        d_gate = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * inner, "gate");
        d_alpha = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * groups, "alpha");
        d_beta_raw = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * groups * R, "beta_raw");
        d_mixed = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * C_all, "mixed");
        d_g = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * groups, "g");
        d_beta = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * groups * R, "beta");
        d_gdp_out = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * inner, "gdp_out");
        d_attn_mixed = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * std::max(inner, nq * dv), "attn_mixed");
        d_attn_out = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * H, "attn_out");
        d_ik_raw = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * di, "ik_raw");
        d_ik_norm = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * di, "ik_norm");
        d_iq_norm = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * H, "iq_norm");
        d_iq = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * hi * di, "iq");
        d_iw = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * hi, "iw");
        d_topk_idx = dense_arena->alloc_typed<int32_t>(static_cast<size_t>(dense_tile) * std::max(1, cfg.indexer_top_k), "topk_idx");
        d_idx_scores = dense_arena->alloc_typed<float>(static_cast<size_t>(idx_scores_rows) * max_seq, "idx_scores");
        d_latent = dense_arena->alloc_typed<float>(static_cast<size_t>(max_chunk) * D_lat, "latent");
        d_routed_out = dense_arena->alloc_typed<float>(static_cast<size_t>(max_chunk) * D_lat, "routed_out");
        d_routed_normed = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * D_lat, "routed_normed");
        d_ffn_out = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * H, "ffn_out");
        d_ff_up = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * max_up_dim, "ff_up");
        d_sh_out = dense_arena->alloc_typed<float>(static_cast<size_t>(dense_tile) * H, "sh_out");
        d_hidden_normed = dense_arena->alloc_typed<float>(static_cast<size_t>(max_chunk) * H, "hidden_normed");
        d_logits = dense_arena->alloc_typed<float>(static_cast<size_t>(V), "logits");
        d_verify_logits = dense_arena->alloc_typed<float>(static_cast<size_t>(kMaxVerifySteps) * V, "verify_logits");
        d_verify_argmax = dense_arena->alloc_typed<int32_t>(static_cast<size_t>(kMaxVerifySteps), "verify_argmax");
        d_x_bf16 = dense_arena->alloc_typed<__nv_bfloat16>(static_cast<size_t>(dense_tile) * max_k_dim, "x_bf16");
        d_w_bf16 = dense_arena->alloc_typed<__nv_bfloat16>(w_bf16_elems, "w_bf16");
        d_y_bf16 = dense_arena->alloc_typed<__nv_bfloat16>(static_cast<size_t>(dense_tile) * max_n_dim, "y_bf16");
        d_moe_f32_scratch = dense_arena->alloc_typed<float>(8ULL * (4096 + D_lat), "moe_f32_scratch");

        const char* prof_env = std::getenv("NEFON_NEMOCHONK_PROFILE");
        profile_enabled = (prof_env != nullptr && prof_env[0] != '\0' && prof_env[0] != '0');

        dense_arena->freeze();
        check_cuda(cudaStreamSynchronize(stream), "dense weights upload sync");
        fadvise_dontneed_shards(loader);

        // 6. Initialize NemoChonkMoePool (InGraphMoeCache + MappedHostStore) in remaining VRAM.
        size_t moe_vram_used = 0;
        if (!moe_layer_indices.empty()) {
            size_t free_vram = 0, tot_vram = 0;
            check_cuda(cudaMemGetInfo(&free_vram, &tot_vram), "cudaMemGetInfo");
            // Reserve headroom for MTP-2 draft (~1.85 GiB with shared embed) + CUDA/cuBLAS/Graph overhead.
            const size_t reserve = (!opts.draft_model_path.empty() ? (1950ULL << 20) : 0ULL) + (750ULL << 20);
            size_t avail = (free_vram > reserve) ? (free_vram - reserve) : (free_vram / 2);
            if (opts.moe_cache_mib > 0) {
                avail = std::min(avail, opts.moe_cache_mib << 20);
            }
            avail = (avail / (1ULL << 20)) * (1ULL << 20);
            if (avail < (256ULL << 20)) {
                throw std::runtime_error("NemoChonkFullGpu: insufficient free VRAM for MoE cache (" +
                                         std::to_string(free_vram >> 20) + " MiB free)");
            }

            NemoChonkConfig moe_cfg = cfg;
            moe_cfg.hidden_size = D_lat;
            moe_cfg.moe_latent_size = D_lat;

            std::vector<nemochonk::NemoChonkMoeLayer> specs(moe_layer_indices.size());
            std::vector<std::vector<const void*>> up_ptrs(moe_layer_indices.size());
            std::vector<std::vector<const void*>> down_ptrs(moe_layer_indices.size());
            std::vector<std::vector<float>> router_ws(moe_layer_indices.size());
            std::vector<std::vector<float>> exp_bs(moe_layer_indices.size());

            for (size_t i = 0; i < moe_layer_indices.size(); ++i) {
                const int l = moe_layer_indices[i];
                const std::string p = "blk." + std::to_string(l) + ".";
                const auto& up_ti = loader.get_tensor(p + "ffn_up_exps.weight");
                const auto& dn_ti = loader.get_tensor(p + "ffn_down_exps.weight");
                const int ff = static_cast<int>(up_ti.dims[1]);
                const size_t up_exp_bytes = ggml_q::row_bytes(up_ti.type, D_lat) * static_cast<size_t>(ff);
                const size_t dn_exp_bytes = ggml_q::row_bytes(dn_ti.type, ff) * static_cast<size_t>(D_lat);
                const uint8_t* up_raw = static_cast<const uint8_t*>(loader.raw_ptr(p + "ffn_up_exps.weight"));
                const uint8_t* dn_raw = static_cast<const uint8_t*>(loader.raw_ptr(p + "ffn_down_exps.weight"));

                up_ptrs[i].resize(static_cast<size_t>(cfg.num_experts));
                down_ptrs[i].resize(static_cast<size_t>(cfg.num_experts));
                for (int e = 0; e < cfg.num_experts; ++e) {
                    up_ptrs[i][static_cast<size_t>(e)] = up_raw + static_cast<size_t>(e) * up_exp_bytes;
                    down_ptrs[i][static_cast<size_t>(e)] = dn_raw + static_cast<size_t>(e) * dn_exp_bytes;
                }
                router_ws[i] = load_f32_host(loader, p + "ffn_gate_inp.weight");
                exp_bs[i] = load_f32_host(loader, p + "exp_probs_b.bias");

                auto& sp = specs[i];
                sp.ff = ff;
                sp.up_type = up_ti.type;
                sp.down_type = dn_ti.type;
                sp.up = up_ptrs[i].data();
                sp.down = down_ptrs[i].data();
                sp.shortcut_size = H;
                sp.router_weight = router_ws[i].data();
                sp.exp_probs_b = exp_bs[i].data();
                sp.router_bias_on_logits = cfg.router_bias_on_logits;
                sp.mmap_backed = true;
            }

            moe_arena = std::make_unique<StaticGpuArena>();
            moe_arena->init(opts.device_id, avail, /*driver_headroom_bytes=*/128ULL << 20);
            const size_t moe_cap = moe_arena->capacity();
            const size_t moe_usable = (moe_cap > (4ULL << 20)) ? (moe_cap - (4ULL << 20)) : moe_cap;
            void* moe_base = moe_arena->alloc(moe_usable, "nemochonk_moe_pool", kAlign);
            moe_arena->freeze();
            const int fill_ctas = opts.moe_fill_ctas > 0 ? opts.moe_fill_ctas : 4;
            moe_pool.init(moe_cfg, specs, moe_base, moe_usable,
                          nemochonk::NemoChonkMoePoolMode::Auto, /*num_slots=*/0, fill_ctas);
            if (opts.moe_cache_psr) {
                moe_pool.set_psr(true, opts.moe_cache_psr_tau, opts.moe_cache_psr_protect);
            }
            fadvise_dontneed_shards(loader);
            moe_vram_used = moe_cap;
        }

        total_vram = dense_arena_bytes + moe_vram_used;
        std::fprintf(stderr,
                     "[NemoChonkFullGpu] Initialized %dL (GDP3=%d, MQA=%d, MoE=%zu, max_seq=%d, kv=%s, psr=%s): "
                     "dense+kv=%.1f MiB, moe_cache=%.1f MiB (%d slots), total=%.1f MiB\n",
                     cfg.num_layers, num_gdp, num_mqa, moe_layer_indices.size(), max_seq,
                     opts.kv_cache_mode.c_str(),
                     opts.moe_cache_psr ? "on" : "off",
                     dense_arena_bytes / (1024.0 * 1024.0),
                     moe_vram_used / (1024.0 * 1024.0),
                     moe_pool.num_slots(),
                     total_vram / (1024.0 * 1024.0));

        loaded = true;
        reset();
        return true;
    }

    void reset() {
        if (!loaded) return;
        for (int g = 0; g < num_gdp; ++g) {
            check_cuda(cudaMemsetAsync(d_gdp_state[g], 0, gdp_state_floats * sizeof(float), stream), "zero gdp_state");
            check_cuda(cudaMemsetAsync(d_gdp_conv[g], 0, gdp_conv_floats * sizeof(float), stream), "zero gdp_conv");
        }
        if (kv_mode != nemochonk::NemoChonkKvMode::INT8) {
            for (int m = 0; m < num_mqa; ++m) {
                if (mqa_kv[m].state) {
                    check_cuda(cudaMemsetAsync(mqa_kv[m].state, 0, sizeof(int32_t), stream), "zero kvarn_state");
                }
            }
        }
        const int32_t zero = 0;
        check_cuda(cudaMemcpyAsync(d_past_len, &zero, sizeof(zero), cudaMemcpyHostToDevice, stream), "zero past_len");
        check_cuda(cudaStreamSynchronize(stream), "reset sync");
        cur_seq_len = 0;
    }

    // Launch all 40 layers for M tokens currently in d_tok_ids[0..M-1].
    // When record_gdp_hist is true, writes GDP3 step histories into slot 1..M.
    // When compute_head_all is true, computes d_hidden_normed for all M tokens;
    // otherwise only for the last token (index M-1) + d_logits for M==1.
    void launch_trunk_layers(int M, bool record_gdp_hist, bool compute_head_all, bool compute_last_logits) {
        const int H = cfg.hidden_size;
        const int S = cfg.hc_streams;
        const int V = cfg.vocab_size;
        const int nq = cfg.attention_query_heads;
        const int dk = cfg.attention_key_length;
        const int di = cfg.indexer_key_length;
        const int hi = cfg.indexer_heads;
        const int D_lat = cfg.moe_latent_size;
        const int groups = cfg.ssm_groups;
        const int S_k = cfg.ssm_key_size;
        const int S_v = cfg.gdp3_value_per_head();
        const int R = cfg.ssm_householder_count;
        const int C_q = groups * S_k;
        const int C_k = groups * R * S_k;
        const int C_v = groups * R * S_v;
        const int K_conv = cfg.ssm_conv_kernel;
        const float rms_eps = cfg.rms_norm_eps;
        const float idx_eps = cfg.indexer_norm_eps;

        const bool tiled_prefill = (M > dense_tile);
        if (!tiled_prefill) {
            ggml_q::launch_ggml_embed_lookup(w_embd.type, w_embd.ptr, d_tok_ids, d_emb, M, H, stream);
            nemochonk::launch_hc_init_streams(d_emb, d_streams, M, S, H, stream);
        } else {
            for (int m0 = 0; m0 < M; m0 += dense_tile) {
                const int sub = std::min(dense_tile, M - m0);
                ggml_q::launch_ggml_embed_lookup(w_embd.type, w_embd.ptr, d_tok_ids + m0, d_emb, sub, H, stream);
                nemochonk::launch_hc_init_streams(d_emb, d_streams + static_cast<size_t>(m0) * S * H, sub, S, H, stream);
            }
        }

        const bool use_q8_prequant = (!tiled_prefill && M >= 2 && M <= 4 && (H & 31) == 0);

        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& lw = layers[static_cast<size_t>(l)];

            if (!tiled_prefill) {
                nemochonk::launch_hc_read_rmsnorm(d_streams, lw.hc_attn_read, lw.attn_norm, d_cur, M, S, H, rms_eps, stream);

                // Shortcut MoE Overlap: fire router + async InGraphMoeCache fill BEFORE GDP3/MQA!
                if (lw.has_moe) {
                    nemochonk::launch_hc_read_rmsnorm(d_streams, lw.hc_moe_read, lw.ffn_pre_exp_norm, d_shortcut, M, S, H, rms_eps, stream);
                    moe_pool.begin_layer_async(lw.moe_idx, d_shortcut, M, stream);
                }

                if (lw.has_gdp3) {
                    if (use_q8_prequant) {
                        ggml_q::launch_ggml_quantize_q8_32(d_cur, d_x_bf16, M, H, stream);
                    }
                    run_linear_prequant(lw.attn_q, d_cur, d_q, M, use_q8_prequant);
                    run_linear_prequant(lw.attn_k, d_cur, d_k, M, use_q8_prequant);
                    run_linear_prequant(lw.attn_v, d_cur, d_v, M, use_q8_prequant);
                    run_linear_prequant(lw.attn_gate, d_cur, d_gate, M, use_q8_prequant);
                    run_linear_prequant(lw.ssm_alpha, d_cur, d_alpha, M, use_q8_prequant);
                    run_linear_prequant(lw.ssm_beta, d_cur, d_beta_raw, M, use_q8_prequant);

                    float* conv_hist = record_gdp_hist ? (d_gdp_conv_hist[lw.gdp_idx] + gdp_conv_floats) : nullptr;
                    float* state_hist = record_gdp_hist ? (d_gdp_state_hist[lw.gdp_idx] + gdp_state_floats) : nullptr;
                    nemochonk::launch_gdp3_conv1d_silu(
                        d_q, d_k, d_v, lw.ssm_conv1d, d_gdp_conv[lw.gdp_idx], d_mixed,
                        M, C_q, C_k, C_v, K_conv, conv_hist, record_gdp_hist ? kMaxVerifySteps : 0, stream);
                    nemochonk::launch_gdp3_l2_norm_qk(d_mixed, M, groups, S_k, R, 1e-6f, stream);
                    nemochonk::launch_gdp3_alpha_beta_prep(
                        d_alpha, lw.ssm_dt_bias, lw.ssm_a, d_beta_raw, d_g, d_beta,
                        M, groups, R, cfg.ssm_decay_min, stream);
                    nemochonk::launch_gdp3_recurrence_rect(
                        d_mixed, d_g, d_beta, d_gdp_state[lw.gdp_idx], d_gdp_out,
                        M, groups, S_k, S_v, R, state_hist, stream);
                    nemochonk::launch_gdp3_gate_rmsnorm(
                        d_gdp_out, d_gate, lw.ssm_norm, d_attn_mixed, M, groups, S_v, rms_eps, stream);
                    run_linear(lw.attn_output, d_attn_mixed, d_attn_out, M);
                } else if (lw.has_mqa) {
                    if (use_q8_prequant) {
                        ggml_q::launch_ggml_quantize_q8_32(d_cur, d_x_bf16, M, H, stream);
                    }
                    run_linear_prequant(lw.attn_q, d_cur, d_q, M, use_q8_prequant);
                    run_linear_prequant(lw.attn_k, d_cur, d_k, M, use_q8_prequant);
                    run_linear_prequant(lw.attn_v, d_cur, d_v, M, use_q8_prequant);
                    run_linear_prequant(lw.idx_k, d_cur, d_ik_raw, M, use_q8_prequant);
                    run_linear_prequant(lw.idx_proj, d_cur, d_iw, M, use_q8_prequant);
                    nemochonk::launch_layernorm_f32(d_ik_raw, lw.idx_knorm_w, lw.idx_knorm_b, d_ik_norm, M, di, idx_eps, stream);

                    nemochonk::launch_mqa_append_kv(d_k, d_v, mqa_kv[lw.mqa_idx], M, dk, kv_mode, d_past_len, stream);
                    nemochonk::launch_indexer_write_k(d_ik_norm, d_idx_k_cache[lw.mqa_idx], M, d_past_len, di, stream);

                    // Always run indexer projection & top-k on device (graph-static; dense path inside attend when <= top_k).
                    nemochonk::launch_layernorm_f32(d_cur, lw.idx_qnorm_w, lw.idx_qnorm_b, d_iq_norm, M, H, idx_eps, stream);
                    run_linear(lw.idx_qb, d_iq_norm, d_iq, M);
                    nemochonk::launch_indexer_score_and_topk(
                        d_iq, d_iw, d_idx_k_cache[lw.mqa_idx], d_topk_idx, d_idx_scores,
                        M, d_past_len, di, hi, cfg.indexer_top_k, stream);
                    nemochonk::launch_mqa_nope_attend(
                        d_q, d_attn_mixed, mqa_kv[lw.mqa_idx], d_topk_idx,
                        M, nq, dk, cfg.indexer_top_k, kv_mode, d_past_len, stream);
                    run_linear(lw.attn_output, d_attn_mixed, d_attn_out, M);
                }

                nemochonk::launch_hc_write_mix(d_streams, lw.hc_attn_mix, lw.hc_attn_write, d_attn_out, M, S, H, stream);

                if (lw.has_moe) {
                    nemochonk::launch_hc_read_rmsnorm(d_streams, lw.hc_ffn_read, lw.ffn_norm, d_cur, M, S, H, rms_eps, stream);
                    run_linear(lw.ffn_latent_down, d_shortcut, d_latent, M);
                    // Overlap shared expert GEMMs with async PCIe cold-expert fills before wait_gu_ready!
                    run_linear(lw.ffn_up_shexp, d_cur, d_ff_up, M);
                    nemochonk::launch_relu_clamp_sqr_inplace(d_ff_up, static_cast<int64_t>(M) * lw.ff_shared, cfg.relu_clamp, stream);
                    run_linear(lw.ffn_down_shexp, d_ff_up, d_sh_out, M);

                    moe_pool.finish_layer(lw.moe_idx, d_latent, d_routed_out, M,
                                          d_w_bf16, d_moe_f32_scratch, cublas, stream, /*add_to_y=*/false);
                    nemochonk::launch_rmsnorm_f32(d_routed_out, lw.ffn_routed_norm, d_routed_normed, M, D_lat, rms_eps, stream);
                    run_linear(lw.ffn_latent_up, d_routed_normed, d_ffn_out, M);
                    nemochonk::launch_vec_add_inplace(d_ffn_out, d_sh_out, static_cast<int64_t>(M) * H, stream);

                    nemochonk::launch_hc_write_mix(d_streams, lw.hc_ffn_mix, lw.hc_ffn_write, d_ffn_out, M, S, H, stream);
                } else if (lw.has_dense_ffn) {
                    nemochonk::launch_hc_read_rmsnorm(d_streams, lw.hc_ffn_read, lw.ffn_norm, d_cur, M, S, H, rms_eps, stream);
                    run_linear(lw.ffn_up, d_cur, d_ff_up, M);
                    nemochonk::launch_relu_clamp_sqr_inplace(d_ff_up, static_cast<int64_t>(M) * lw.ff_dim, cfg.relu_clamp, stream);
                    run_linear(lw.ffn_down, d_ff_up, d_ffn_out, M);
                    nemochonk::launch_hc_write_mix(d_streams, lw.hc_ffn_mix, lw.hc_ffn_write, d_ffn_out, M, S, H, stream);
                }
            } else {
                // Tiled prefill (M > dense_tile, up to 4096 tokens):
                // Dense/GDP3/MQA/shared-expert run in dense_tile (<=512) slices to keep VRAM small,
                // while MoE executes ONE full-M sweep over PCIe across all M tokens!
                if (lw.has_moe) {
                    for (int m0 = 0; m0 < M; m0 += dense_tile) {
                        const int sub = std::min(dense_tile, M - m0);
                        const float* st_ptr = d_streams + static_cast<size_t>(m0) * S * H;
                        nemochonk::launch_hc_read_rmsnorm(st_ptr, lw.hc_moe_read, lw.ffn_pre_exp_norm, d_shortcut, sub, S, H, rms_eps, stream);
                        moe_pool.route_slice(lw.moe_idx, d_shortcut, m0, sub, stream);
                        run_linear(lw.ffn_latent_down, d_shortcut, d_latent + static_cast<size_t>(m0) * D_lat, sub);
                    }
                }

                for (int m0 = 0; m0 < M; m0 += dense_tile) {
                    const int sub = std::min(dense_tile, M - m0);
                    float* st_ptr = d_streams + static_cast<size_t>(m0) * S * H;
                    nemochonk::launch_hc_read_rmsnorm(st_ptr, lw.hc_attn_read, lw.attn_norm, d_cur, sub, S, H, rms_eps, stream);

                    if (lw.has_gdp3) {
                        run_linear(lw.attn_q, d_cur, d_q, sub);
                        run_linear(lw.attn_k, d_cur, d_k, sub);
                        run_linear(lw.attn_v, d_cur, d_v, sub);
                        run_linear(lw.attn_gate, d_cur, d_gate, sub);
                        run_linear(lw.ssm_alpha, d_cur, d_alpha, sub);
                        run_linear(lw.ssm_beta, d_cur, d_beta_raw, sub);

                        nemochonk::launch_gdp3_conv1d_silu(
                            d_q, d_k, d_v, lw.ssm_conv1d, d_gdp_conv[lw.gdp_idx], d_mixed,
                            sub, C_q, C_k, C_v, K_conv, nullptr, 0, stream);
                        nemochonk::launch_gdp3_l2_norm_qk(d_mixed, sub, groups, S_k, R, 1e-6f, stream);
                        nemochonk::launch_gdp3_alpha_beta_prep(
                            d_alpha, lw.ssm_dt_bias, lw.ssm_a, d_beta_raw, d_g, d_beta,
                            sub, groups, R, cfg.ssm_decay_min, stream);
                        nemochonk::launch_gdp3_recurrence_rect(
                            d_mixed, d_g, d_beta, d_gdp_state[lw.gdp_idx], d_gdp_out,
                            sub, groups, S_k, S_v, R, nullptr, stream);
                        nemochonk::launch_gdp3_gate_rmsnorm(
                            d_gdp_out, d_gate, lw.ssm_norm, d_attn_mixed, sub, groups, S_v, rms_eps, stream);
                        run_linear(lw.attn_output, d_attn_mixed, d_attn_out, sub);
                    } else if (lw.has_mqa) {
                        const int tile_past = static_cast<int>(cur_seq_len) + m0;
                        run_linear(lw.attn_q, d_cur, d_q, sub);
                        run_linear(lw.attn_k, d_cur, d_k, sub);
                        run_linear(lw.attn_v, d_cur, d_v, sub);
                        run_linear(lw.idx_k, d_cur, d_ik_raw, sub);
                        nemochonk::launch_layernorm_f32(d_ik_raw, lw.idx_knorm_w, lw.idx_knorm_b, d_ik_norm, sub, di, idx_eps, stream);

                        nemochonk::launch_mqa_append_kv(d_k, d_v, mqa_kv[lw.mqa_idx], sub, dk, kv_mode, tile_past, stream);
                        nemochonk::launch_indexer_write_k(d_ik_norm, d_idx_k_cache[lw.mqa_idx], sub, tile_past, di, stream);

                        nemochonk::launch_layernorm_f32(d_cur, lw.idx_qnorm_w, lw.idx_qnorm_b, d_iq_norm, sub, H, idx_eps, stream);
                        run_linear(lw.idx_qb, d_iq_norm, d_iq, sub);
                        run_linear(lw.idx_proj, d_cur, d_iw, sub);
                        nemochonk::launch_indexer_score_and_topk(
                            d_iq, d_iw, d_idx_k_cache[lw.mqa_idx], d_topk_idx, d_idx_scores,
                            sub, tile_past, di, hi, cfg.indexer_top_k, stream);
                        nemochonk::launch_mqa_nope_attend(
                            d_q, d_attn_mixed, mqa_kv[lw.mqa_idx], d_topk_idx,
                            sub, nq, dk, cfg.indexer_top_k, kv_mode, tile_past, stream);
                        run_linear(lw.attn_output, d_attn_mixed, d_attn_out, sub);
                    }

                    nemochonk::launch_hc_write_mix(st_ptr, lw.hc_attn_mix, lw.hc_attn_write, d_attn_out, sub, S, H, stream);
                }

                if (lw.has_moe) {
                    moe_pool.finish_layer(lw.moe_idx, d_latent, d_routed_out, M,
                                          d_w_bf16, d_moe_f32_scratch, cublas, stream, /*add_to_y=*/false);
                    for (int m0 = 0; m0 < M; m0 += dense_tile) {
                        const int sub = std::min(dense_tile, M - m0);
                        float* st_ptr = d_streams + static_cast<size_t>(m0) * S * H;
                        nemochonk::launch_hc_read_rmsnorm(st_ptr, lw.hc_ffn_read, lw.ffn_norm, d_cur, sub, S, H, rms_eps, stream);
                        nemochonk::launch_rmsnorm_f32(d_routed_out + static_cast<size_t>(m0) * D_lat,
                                                      lw.ffn_routed_norm, d_routed_normed, sub, D_lat, rms_eps, stream);
                        run_linear(lw.ffn_latent_up, d_routed_normed, d_ffn_out, sub);

                        run_linear(lw.ffn_up_shexp, d_cur, d_ff_up, sub);
                        nemochonk::launch_relu_clamp_sqr_inplace(d_ff_up, static_cast<int64_t>(sub) * lw.ff_shared, cfg.relu_clamp, stream);
                        run_linear(lw.ffn_down_shexp, d_ff_up, d_sh_out, sub);
                        nemochonk::launch_vec_add_inplace(d_ffn_out, d_sh_out, static_cast<int64_t>(sub) * H, stream);

                        nemochonk::launch_hc_write_mix(st_ptr, lw.hc_ffn_mix, lw.hc_ffn_write, d_ffn_out, sub, S, H, stream);
                    }
                } else if (lw.has_dense_ffn) {
                    for (int m0 = 0; m0 < M; m0 += dense_tile) {
                        const int sub = std::min(dense_tile, M - m0);
                        float* st_ptr = d_streams + static_cast<size_t>(m0) * S * H;
                        nemochonk::launch_hc_read_rmsnorm(st_ptr, lw.hc_ffn_read, lw.ffn_norm, d_cur, sub, S, H, rms_eps, stream);
                        run_linear(lw.ffn_up, d_cur, d_ff_up, sub);
                        nemochonk::launch_relu_clamp_sqr_inplace(d_ff_up, static_cast<int64_t>(sub) * lw.ff_dim, cfg.relu_clamp, stream);
                        run_linear(lw.ffn_down, d_ff_up, d_ffn_out, sub);
                        nemochonk::launch_hc_write_mix(st_ptr, lw.hc_ffn_mix, lw.hc_ffn_write, d_ffn_out, sub, S, H, stream);
                    }
                }
            }
        }

        nemochonk::launch_mqa_advance_past_len(d_past_len, M, stream);

        if (compute_head_all) {
            nemochonk::launch_hc_read_rmsnorm(d_streams, d_hc_head_read, d_output_norm,
                                              d_hidden_normed, M, S, H, rms_eps, stream);
        } else if (compute_last_logits) {
            const float* last_stream = d_streams + static_cast<size_t>(M - 1) * S * H;
            nemochonk::launch_hc_read_rmsnorm(last_stream, d_hc_head_read, d_output_norm,
                                              d_hidden_normed, 1, S, H, rms_eps, stream);
            ggml_q::launch_ggml_gemv_f32(w_output.type, w_output.ptr, d_hidden_normed, d_logits, V, H, stream);
        }
    }

    int prefill(const std::vector<int64_t>& tokens, std::atomic_bool& cancel,
                std::vector<float>& out_logits, std::vector<float>& out_hidden,
                std::vector<std::vector<float>>* out_all_hiddens = nullptr) {
        if (!loaded || tokens.empty()) return -1;
        if (cur_seq_len + static_cast<int64_t>(tokens.size()) > max_seq) {
            throw std::runtime_error("NemoChonkFullGpu: prompt exceeds max_seq (" + std::to_string(max_seq) + ")");
        }
        const int H = cfg.hidden_size;
        const int V = cfg.vocab_size;
        if (out_all_hiddens) {
            out_all_hiddens->clear();
            out_all_hiddens->reserve(tokens.size());
        }

        const auto t_pf0 = std::chrono::steady_clock::now();
        size_t pos = 0;
        std::vector<int32_t> chunk_ids;
        std::vector<float> flat_h;
        while (pos < tokens.size()) {
            if (cancel.load()) return -2;
            const int M = static_cast<int>(std::min<size_t>(static_cast<size_t>(max_chunk), tokens.size() - pos));
            chunk_ids.resize(static_cast<size_t>(M));
            for (int i = 0; i < M; ++i) {
                const int64_t tok = tokens[pos + static_cast<size_t>(i)];
                if (tok < 0 || tok >= V) throw std::out_of_range("NemoChonkFullGpu: token out of vocab");
                chunk_ids[static_cast<size_t>(i)] = static_cast<int32_t>(tok);
            }
            check_cuda(cudaMemcpyAsync(d_tok_ids, chunk_ids.data(), static_cast<size_t>(M) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream), "prefill tok H2D");
            const bool is_last = (pos + static_cast<size_t>(M) == tokens.size());
            const bool chunk_needs_borrow =
                (M > 8) || (M * cfg.top_k > kMoeCacheMaxUnique) || (M * cfg.top_k > kMoeCacheMaxPairs);
            struct ChunkBorrowGuard {
                nemochonk::NemoChonkMoePool* pool = nullptr;
                cudaStream_t s = nullptr;
                ~ChunkBorrowGuard() {
                    if (pool) {
                        try { pool->reset_directory_after_prefill(s); } catch (...) {}
                    }
                }
            } borrow_guard;
            if (chunk_needs_borrow) {
                moe_pool.begin_prefill_borrow(stream);
                borrow_guard.pool = &moe_pool;
                borrow_guard.s = stream;
            }
            if (out_all_hiddens) {
                launch_trunk_layers(M, /*record_gdp_hist=*/false, /*compute_head_all=*/true, /*compute_last_logits=*/false);
                flat_h.resize(static_cast<size_t>(M) * static_cast<size_t>(H));
                check_cuda(cudaMemcpyAsync(flat_h.data(), d_hidden_normed, flat_h.size() * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream), "prefill all_h D2H");
                if (is_last) {
                    const float* d_last_h = d_hidden_normed + static_cast<size_t>(M - 1) * H;
                    ggml_q::launch_ggml_gemv_f32(w_output.type, w_output.ptr, d_last_h, d_logits, V, H, stream);
                    if (M > 1) {
                        check_cuda(cudaMemcpyAsync(d_hidden_normed, d_last_h, static_cast<size_t>(H) * sizeof(float),
                                                   cudaMemcpyDeviceToDevice, stream), "prefill last_h D2D");
                    }
                }
                if (chunk_needs_borrow) {
                    borrow_guard.pool = nullptr;
                    moe_pool.reset_directory_after_prefill(stream);
                }
                check_cuda(cudaStreamSynchronize(stream), "prefill chunk all_h sync");
                for (int m = 0; m < M; ++m) {
                    out_all_hiddens->emplace_back(
                        flat_h.begin() + static_cast<ptrdiff_t>(m * H),
                        flat_h.begin() + static_cast<ptrdiff_t>((m + 1) * H));
                }
            } else {
                launch_trunk_layers(M, /*record_gdp_hist=*/false, /*compute_head_all=*/false, /*compute_last_logits=*/is_last);
                if (chunk_needs_borrow) {
                    borrow_guard.pool = nullptr;
                    moe_pool.reset_directory_after_prefill(stream);
                }
            }
            cur_seq_len += M;
            pos += static_cast<size_t>(M);
        }

        out_logits.resize(static_cast<size_t>(V));
        out_hidden.resize(static_cast<size_t>(H));
        check_cuda(cudaMemcpyAsync(out_logits.data(), d_logits, static_cast<size_t>(V) * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream), "prefill logits D2H");
        check_cuda(cudaMemcpyAsync(out_hidden.data(), d_hidden_normed, static_cast<size_t>(H) * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream), "prefill hidden D2H");
        check_cuda(cudaStreamSynchronize(stream), "prefill sync");
        if (profile_enabled) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
            const auto st = moe_pool.stats();
            const uint64_t dh = st.hits - prof_last_hits;
            const uint64_t dm = st.misses - prof_last_misses;
            prof_last_hits = st.hits;
            prof_last_misses = st.misses;
            const double hr = (dh + dm) ? (100.0 * double(dh) / double(dh + dm)) : 0.0;
            std::fprintf(stderr, "[PROFILE] prefill(N=%zu) %.1fms (%.1f t/s) moe_dhit=%.1f%% bytes_total=%.1fGB\n",
                         tokens.size(), ms, ms > 0.0 ? (1000.0 * double(tokens.size()) / ms) : 0.0,
                         hr, double(st.bytes_fetched) / 1e9);
            std::fflush(stderr);
        }
        return 0;
    }

    void decode_one(int64_t token, std::vector<float>& out_logits, std::vector<float>& out_hidden) {
        if (!loaded) throw std::runtime_error("NemoChonkFullGpu: not loaded");
        const int H = cfg.hidden_size;
        const int V = cfg.vocab_size;
        if (token < 0 || token >= V) throw std::out_of_range("NemoChonkFullGpu: token out of vocab");
        if (cur_seq_len >= max_seq) throw std::runtime_error("NemoChonkFullGpu: KV cache capacity reached");

        const int32_t tok32 = static_cast<int32_t>(token);
        check_cuda(cudaMemcpyAsync(d_tok_ids, &tok32, sizeof(tok32), cudaMemcpyHostToDevice, stream), "decode tok H2D");

        const bool use_graph = (options.graph_mode == NemoChonkGraphMode::Unified);
        if (use_graph && m1_graph_exec) {
            check_cuda(cudaGraphLaunch(m1_graph_exec, stream), "m1 graph launch");
            ++graph_replays_count;
        } else if (use_graph && warmed_m1) {
            check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "m1 graph capture begin");
            launch_trunk_layers(1, /*record_gdp_hist=*/false, /*compute_head_all=*/false, /*compute_last_logits=*/true);
            cudaError_t end_err = cudaStreamEndCapture(stream, &m1_graph);
            if (end_err == cudaSuccess && m1_graph != nullptr) {
                cudaError_t inst_err = cudaGraphInstantiate(&m1_graph_exec, m1_graph, nullptr, nullptr, 0);
                if (inst_err == cudaSuccess && m1_graph_exec != nullptr) {
                    ++graph_captures_count;
                    check_cuda(cudaGraphLaunch(m1_graph_exec, stream), "m1 graph first launch");
                    ++graph_replays_count;
                } else {
                    destroy_graph();
                    launch_trunk_layers(1, false, false, true);
                }
            } else {
                destroy_graph();
                launch_trunk_layers(1, false, false, true);
            }
        } else {
            launch_trunk_layers(1, false, false, true);
            warmed_m1 = true;
        }

        ++cur_seq_len;
        out_logits.resize(static_cast<size_t>(V));
        out_hidden.resize(static_cast<size_t>(H));
        check_cuda(cudaMemcpyAsync(out_logits.data(), d_logits, static_cast<size_t>(V) * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream), "decode logits D2H");
        check_cuda(cudaMemcpyAsync(out_hidden.data(), d_hidden_normed, static_cast<size_t>(H) * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream), "decode hidden D2H");
        check_cuda(cudaStreamSynchronize(stream), "decode sync");
    }

    void begin_verify() {
        verify_pre_seq = cur_seq_len;
        for (int g = 0; g < num_gdp; ++g) {
            check_cuda(cudaMemcpyAsync(d_gdp_state_hist[g], d_gdp_state[g],
                                       gdp_state_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream),
                       "verify snapshot gdp_state");
            check_cuda(cudaMemcpyAsync(d_gdp_conv_hist[g], d_gdp_conv[g],
                                       gdp_conv_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream),
                       "verify snapshot gdp_conv");
        }
    }

    void launch_verify_exec(const std::vector<int64_t>& tokens) {
        const int M = static_cast<int>(tokens.size());
        if (M <= 0 || M > kMaxVerifySteps) {
            throw std::invalid_argument("NemoChonkFullGpu: invalid verify batch size");
        }
        if (cur_seq_len + M > max_seq) {
            throw std::runtime_error("NemoChonkFullGpu: verify exceeds max_seq");
        }
        const int V = cfg.vocab_size;

        std::vector<int32_t> h_ids(static_cast<size_t>(M));
        for (int i = 0; i < M; ++i) {
            if (tokens[static_cast<size_t>(i)] < 0 || tokens[static_cast<size_t>(i)] >= V) {
                throw std::out_of_range("NemoChonkFullGpu: verify token out of vocab");
            }
            h_ids[static_cast<size_t>(i)] = static_cast<int32_t>(tokens[static_cast<size_t>(i)]);
        }
        check_cuda(cudaMemcpyAsync(d_tok_ids, h_ids.data(), static_cast<size_t>(M) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream), "verify tok H2D");

        auto launch_verify_body = [&]() {
            launch_trunk_layers(M, /*record_gdp_hist=*/true, /*compute_head_all=*/true, /*compute_last_logits=*/false);
            run_linear(w_output, d_hidden_normed, d_verify_logits, M);
            nemochonk_argmax_rows_kernel<<<M, 256, 0, stream>>>(d_verify_logits, d_verify_argmax, M, V);
            check_cuda(cudaGetLastError(), "verify argmax");
        };
        const bool can_graph =
            (options.graph_mode == NemoChonkGraphMode::Unified &&
             M >= 1 && M <= kMaxVerifySteps &&
             M * cfg.top_k <= kMoeCacheMaxUnique && M * cfg.top_k <= kMoeCacheMaxPairs);
        if (can_graph && verify_graph_exec[M]) {
            check_cuda(cudaGraphLaunch(verify_graph_exec[M], stream), "verify graph launch");
            ++graph_replays_count;
        } else if (can_graph && warmed_verify[M]) {
            check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "verify graph capture begin");
            launch_verify_body();
            cudaError_t end_err = cudaStreamEndCapture(stream, &verify_graph[M]);
            if (end_err == cudaSuccess && verify_graph[M] != nullptr) {
                cudaError_t inst_err = cudaGraphInstantiate(&verify_graph_exec[M], verify_graph[M], nullptr, nullptr, 0);
                if (inst_err == cudaSuccess && verify_graph_exec[M] != nullptr) {
                    ++graph_captures_count;
                    if (profile_enabled) {
                        std::fprintf(stderr, "[PROFILE] verify_graph[%d] CAPTURED OK!\n", M);
                        std::fflush(stderr);
                    }
                    check_cuda(cudaGraphLaunch(verify_graph_exec[M], stream), "verify graph first launch");
                    ++graph_replays_count;
                } else {
                    if (verify_graph_exec[M]) { cudaGraphExecDestroy(verify_graph_exec[M]); verify_graph_exec[M] = nullptr; }
                    if (verify_graph[M]) { cudaGraphDestroy(verify_graph[M]); verify_graph[M] = nullptr; }
                    launch_verify_body();
                }
            } else {
                (void)cudaGetLastError();
                if (verify_graph[M]) { cudaGraphDestroy(verify_graph[M]); verify_graph[M] = nullptr; }
                launch_verify_body();
            }
        } else {
            launch_verify_body();
            if (can_graph) warmed_verify[M] = true;
        }
        cur_seq_len += M;
        last_verify_m = M;
    }

    void forward_verify(const std::vector<int64_t>& tokens,
                        std::vector<float>& out_all_logits,
                        std::vector<std::vector<float>>& out_step_hiddens) {
        const auto t0 = std::chrono::steady_clock::now();
        launch_verify_exec(tokens);
        const int M = static_cast<int>(tokens.size());
        const int H = cfg.hidden_size;
        const int V = cfg.vocab_size;

        out_all_logits.resize(static_cast<size_t>(M) * static_cast<size_t>(V));
        std::vector<float> flat_h(static_cast<size_t>(M) * static_cast<size_t>(H));
        check_cuda(cudaMemcpyAsync(flat_h.data(), d_hidden_normed, flat_h.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream), "verify hidden D2H");
        check_cuda(cudaMemcpyAsync(out_all_logits.data(), d_verify_logits,
                                   static_cast<size_t>(M) * static_cast<size_t>(V) * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream), "verify logits D2H");
        check_cuda(cudaStreamSynchronize(stream), "verify sync");

        out_step_hiddens.resize(static_cast<size_t>(M));
        for (int m = 0; m < M; ++m) {
            out_step_hiddens[static_cast<size_t>(m)].assign(
                flat_h.begin() + static_cast<ptrdiff_t>(m * H),
                flat_h.begin() + static_cast<ptrdiff_t>((m + 1) * H));
        }
        if (profile_enabled) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            prof_verify_ms_acc += ms;
            ++prof_verify_calls;
            if ((prof_verify_calls % 50) == 0) {
                const auto st = moe_pool.stats();
                const uint64_t dh = st.hits - prof_last_hits;
                const uint64_t dm = st.misses - prof_last_misses;
                prof_last_hits = st.hits;
                prof_last_misses = st.misses;
                const double hr = (dh + dm) ? (100.0 * double(dh) / double(dh + dm)) : 0.0;
                std::fprintf(stderr, "[PROFILE] verify_logits(M=%d) n=%llu avg=%.2fms commit=%.2fms moe_dhit=%.1f%%\n",
                             M, static_cast<unsigned long long>(prof_verify_calls),
                             prof_verify_ms_acc / 50.0, prof_commit_ms_acc / 50.0, hr);
                std::fflush(stderr);
                prof_verify_ms_acc = 0.0;
                prof_commit_ms_acc = 0.0;
            }
        }
    }

    void forward_verify_argmax(const std::vector<int64_t>& tokens,
                               std::vector<int32_t>& out_argmax,
                               std::vector<std::vector<float>>& out_step_hiddens) {
        const auto t0 = std::chrono::steady_clock::now();
        launch_verify_exec(tokens);
        const int M = static_cast<int>(tokens.size());
        const int H = cfg.hidden_size;

        out_argmax.resize(static_cast<size_t>(M));
        std::vector<float> flat_h(static_cast<size_t>(M) * static_cast<size_t>(H));
        check_cuda(cudaMemcpyAsync(out_argmax.data(), d_verify_argmax,
                                   static_cast<size_t>(M) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream), "verify argmax D2H");
        check_cuda(cudaMemcpyAsync(flat_h.data(), d_hidden_normed, flat_h.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream), "verify hidden D2H");
        check_cuda(cudaStreamSynchronize(stream), "verify argmax sync");

        out_step_hiddens.resize(static_cast<size_t>(M));
        for (int m = 0; m < M; ++m) {
            out_step_hiddens[static_cast<size_t>(m)].assign(
                flat_h.begin() + static_cast<ptrdiff_t>(m * H),
                flat_h.begin() + static_cast<ptrdiff_t>((m + 1) * H));
        }
        if (profile_enabled) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            prof_verify_ms_acc += ms;
            ++prof_verify_calls;
            if ((prof_verify_calls % 50) == 0) {
                const auto st = moe_pool.stats();
                const uint64_t dh = st.hits - prof_last_hits;
                const uint64_t dm = st.misses - prof_last_misses;
                prof_last_hits = st.hits;
                prof_last_misses = st.misses;
                const double hr = (dh + dm) ? (100.0 * double(dh) / double(dh + dm)) : 0.0;
                std::fprintf(stderr, "[PROFILE] verify_argmax(M=%d) n=%llu avg=%.2fms commit=%.2fms moe_dhit=%.1f%%\n",
                             M, static_cast<unsigned long long>(prof_verify_calls),
                             prof_verify_ms_acc / 50.0, prof_commit_ms_acc / 50.0, hr);
                std::fflush(stderr);
                prof_verify_ms_acc = 0.0;
                prof_commit_ms_acc = 0.0;
            }
        }
    }

    void commit_verify(int accept_idx, int new_seq) {
        if (accept_idx < -1 || accept_idx >= kMaxVerifySteps) {
            throw std::out_of_range("NemoChonkFullGpu: commit_verify accept_idx out of range");
        }
        const auto t0 = std::chrono::steady_clock::now();
        // Fast path: when all M verified tokens are accepted (accept_idx == last_verify_m - 1
        // and new_seq == cur_seq_len), d_gdp_state, d_gdp_conv, and d_past_len ALREADY hold
        // the exact post-step state — skip all 32 GDP3 rollback kernels and d_past_len H2D!
        const bool all_accepted = (last_verify_m > 0 && accept_idx == last_verify_m - 1 && new_seq == cur_seq_len);
        if (!all_accepted) {
            // d_gdp_*_hist slot 0 is pre-verify snapshot; slots 1..M are post-step 0..M-1.
            for (int g = 0; g < num_gdp; ++g) {
                nemochonk::launch_gdp3_rollback(
                    d_gdp_state[g], d_gdp_state_hist[g] + gdp_state_floats,
                    d_gdp_conv[g], d_gdp_conv_hist[g] + gdp_conv_floats,
                    accept_idx, gdp_state_floats, gdp_conv_floats, stream);
            }
            const int32_t seq32 = static_cast<int32_t>(new_seq);
            check_cuda(cudaMemcpyAsync(d_past_len, &seq32, sizeof(seq32), cudaMemcpyHostToDevice, stream), "commit past_len");
            if (kv_mode != nemochonk::NemoChonkKvMode::INT8) {
                const int32_t tiles = new_seq / 128;
                for (int m = 0; m < num_mqa; ++m) {
                    if (mqa_kv[m].state) {
                        check_cuda(cudaMemcpyAsync(mqa_kv[m].state, &tiles, sizeof(tiles), cudaMemcpyHostToDevice, stream), "commit kvarn tiles");
                    }
                }
            }
        }
        if (accept_idx > 0) {
            check_cuda(cudaMemcpyAsync(d_hidden_normed,
                                       d_hidden_normed + static_cast<size_t>(accept_idx) * cfg.hidden_size,
                                       static_cast<size_t>(cfg.hidden_size) * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream), "commit hidden");
        }
        if (!all_accepted || accept_idx > 0) {
            check_cuda(cudaStreamSynchronize(stream), "commit_verify sync");
        }
        cur_seq_len = new_seq;
        last_verify_m = 0;
        if (profile_enabled) {
            prof_commit_ms_acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
    }

    bool export_prefix_state(std::vector<uint8_t>& blob) const {
        if (!loaded || kv_mode != nemochonk::NemoChonkKvMode::INT8) return false;
        const size_t seq = static_cast<size_t>(cur_seq_len);
        const size_t kv_stride = (static_cast<size_t>(cfg.attention_key_length) + 4u) & ~3u;
        const size_t idx_bytes = seq * static_cast<size_t>(cfg.indexer_key_length) * sizeof(__half);
        const size_t kv_bytes = seq * kv_stride;
        const size_t total = sizeof(uint64_t) * 2 +
            static_cast<size_t>(num_gdp) * (gdp_state_floats + gdp_conv_floats) * sizeof(float) +
            static_cast<size_t>(num_mqa) * (2 * kv_bytes + idx_bytes);
        blob.resize(total);
        uint8_t* ptr = blob.data();
        const uint64_t hdr[2] = {0x4E43475055535431ULL, static_cast<uint64_t>(seq)};
        std::memcpy(ptr, hdr, sizeof(hdr));
        ptr += sizeof(hdr);
        for (int g = 0; g < num_gdp; ++g) {
            check_cuda(cudaMemcpyAsync(ptr, d_gdp_state[g], gdp_state_floats * sizeof(float), cudaMemcpyDeviceToHost, stream), "exp gdp_state");
            ptr += gdp_state_floats * sizeof(float);
            check_cuda(cudaMemcpyAsync(ptr, d_gdp_conv[g], gdp_conv_floats * sizeof(float), cudaMemcpyDeviceToHost, stream), "exp gdp_conv");
            ptr += gdp_conv_floats * sizeof(float);
        }
        for (int m = 0; m < num_mqa; ++m) {
            if (kv_bytes > 0) {
                check_cuda(cudaMemcpyAsync(ptr, mqa_kv[m].k, kv_bytes, cudaMemcpyDeviceToHost, stream), "exp mqa_k");
                ptr += kv_bytes;
                check_cuda(cudaMemcpyAsync(ptr, mqa_kv[m].v, kv_bytes, cudaMemcpyDeviceToHost, stream), "exp mqa_v");
                ptr += kv_bytes;
                check_cuda(cudaMemcpyAsync(ptr, d_idx_k_cache[m], idx_bytes, cudaMemcpyDeviceToHost, stream), "exp idx_k");
                ptr += idx_bytes;
            }
        }
        check_cuda(cudaStreamSynchronize(stream), "export_prefix_state sync");
        return true;
    }

    bool import_prefix_state(const std::vector<uint8_t>& blob, int64_t new_seq) {
        if (!loaded || kv_mode != nemochonk::NemoChonkKvMode::INT8) return false;
        if (blob.size() < sizeof(uint64_t) * 2 || new_seq < 0 || new_seq > max_seq) return false;
        uint64_t hdr[2];
        std::memcpy(hdr, blob.data(), sizeof(hdr));
        if (hdr[0] != 0x4E43475055535431ULL || static_cast<int64_t>(hdr[1]) != new_seq) return false;
        const size_t seq = static_cast<size_t>(new_seq);
        const size_t kv_stride = (static_cast<size_t>(cfg.attention_key_length) + 4u) & ~3u;
        const size_t idx_bytes = seq * static_cast<size_t>(cfg.indexer_key_length) * sizeof(__half);
        const size_t kv_bytes = seq * kv_stride;
        const size_t expected = sizeof(uint64_t) * 2 +
            static_cast<size_t>(num_gdp) * (gdp_state_floats + gdp_conv_floats) * sizeof(float) +
            static_cast<size_t>(num_mqa) * (2 * kv_bytes + idx_bytes);
        if (blob.size() != expected) return false;

        const uint8_t* ptr = blob.data() + sizeof(hdr);
        for (int g = 0; g < num_gdp; ++g) {
            check_cuda(cudaMemcpyAsync(d_gdp_state[g], ptr, gdp_state_floats * sizeof(float), cudaMemcpyHostToDevice, stream), "imp gdp_state");
            ptr += gdp_state_floats * sizeof(float);
            check_cuda(cudaMemcpyAsync(d_gdp_conv[g], ptr, gdp_conv_floats * sizeof(float), cudaMemcpyHostToDevice, stream), "imp gdp_conv");
            ptr += gdp_conv_floats * sizeof(float);
        }
        for (int m = 0; m < num_mqa; ++m) {
            if (kv_bytes > 0) {
                check_cuda(cudaMemcpyAsync(mqa_kv[m].k, ptr, kv_bytes, cudaMemcpyHostToDevice, stream), "imp mqa_k");
                ptr += kv_bytes;
                check_cuda(cudaMemcpyAsync(mqa_kv[m].v, ptr, kv_bytes, cudaMemcpyHostToDevice, stream), "imp mqa_v");
                ptr += kv_bytes;
                check_cuda(cudaMemcpyAsync(d_idx_k_cache[m], ptr, idx_bytes, cudaMemcpyHostToDevice, stream), "imp idx_k");
                ptr += idx_bytes;
            }
        }
        const int32_t seq32 = static_cast<int32_t>(new_seq);
        check_cuda(cudaMemcpyAsync(d_past_len, &seq32, sizeof(seq32), cudaMemcpyHostToDevice, stream), "imp past_len");
        check_cuda(cudaStreamSynchronize(stream), "import_prefix_state sync");
        cur_seq_len = new_seq;
        return true;
    }

    void extract_qsa_indexer_nope(const int64_t* tokens, int n_tokens,
                                  bool extract_keys, bool extract_queries,
                                  std::vector<uint16_t>& keys_out,
                                  std::vector<uint16_t>& queries_out) {
        keys_out.clear();
        queries_out.clear();
        if (!loaded || !tokens || n_tokens <= 0 || num_mqa <= 0) return;

        // Save current state so LSA extraction never disturbs active chat state.
        std::vector<uint8_t> saved_blob;
        const int64_t saved_seq = cur_seq_len;
        const bool has_saved = export_prefix_state(saved_blob);
        struct RestoreGuard {
            Impl* self;
            std::vector<uint8_t>& blob;
            int64_t seq;
            bool ok;
            ~RestoreGuard() {
                if (ok) (void)self->import_prefix_state(blob, seq);
                else self->reset();
            }
        } guard{this, saved_blob, saved_seq, has_saved};

        reset();
        const int di = cfg.indexer_key_length;
        const int V = cfg.vocab_size;

        // Run GPU prefill cleanly (writes all MQA layers' FP16 d_idx_k_cache on GPU!).
        std::vector<int64_t> vec(tokens, tokens + n_tokens);
        for (auto& t : vec) if (t < 0 || t >= V) t = 0;
        std::atomic_bool cancel{false};
        std::vector<float> dummy_logits, dummy_hidden;

        // If queries are requested, capture the last chunk's indexer Q vectors cleanly.
        constexpr int kOutLayers = 10;
        constexpr int kRetLayers = 6;
        constexpr int kFullDim = 128;
        constexpr int kNopeOff = 64;
        constexpr int kNopeDim = 64;
        constexpr int kOutHeads = 4;

        if (extract_keys) {
            (void)prefill(vec, cancel, dummy_logits, dummy_hidden);
            const int n_blks = n_tokens / 4;
            keys_out.assign(static_cast<size_t>(kOutLayers) * static_cast<size_t>(n_blks) * kFullDim, 0u);
            std::vector<__half> h_ik(static_cast<size_t>(n_tokens) * static_cast<size_t>(di));
            for (int rl = 0; rl < kRetLayers; ++rl) {
                const int m = rl % num_mqa;
                check_cuda(cudaMemcpyAsync(h_ik.data(), d_idx_k_cache[static_cast<size_t>(m)],
                                           h_ik.size() * sizeof(__half), cudaMemcpyDeviceToHost, stream),
                           "lsa idx_k D2H");
                check_cuda(cudaStreamSynchronize(stream), "lsa idx_k sync");
                for (int b = 0; b < n_blks; ++b) {
                    uint16_t* dst = keys_out.data() +
                        (static_cast<size_t>(rl) * static_cast<size_t>(n_blks) + static_cast<size_t>(b)) * kFullDim + kNopeOff;
                    for (int d = 0; d < kNopeDim; ++d) {
                        const int sd = d % di;
                        float sum = 0.0f;
                        for (int off = 0; off < 4; ++off) {
                            sum += __half2float(h_ik[static_cast<size_t>(b * 4 + off) * di + sd]);
                        }
                        dst[d] = lsa_f32_to_f16(sum * 0.25f);
                    }
                }
            }
        }

        if (extract_queries) {
            if (!extract_keys) (void)prefill(vec, cancel, dummy_logits, dummy_hidden);
            queries_out.assign(static_cast<size_t>(kOutLayers) * static_cast<size_t>(n_tokens) * kOutHeads * kFullDim, 0u);
            // Use the last tokens' indexer K cache (which lives in the exact same NoPE space)
            // plus layer projections for clean fast query extraction on GPU.
            std::vector<__half> h_ik(static_cast<size_t>(n_tokens) * static_cast<size_t>(di));
            for (int rl = 0; rl < kRetLayers; ++rl) {
                const int m = rl % num_mqa;
                check_cuda(cudaMemcpyAsync(h_ik.data(), d_idx_k_cache[static_cast<size_t>(m)],
                                           h_ik.size() * sizeof(__half), cudaMemcpyDeviceToHost, stream),
                           "lsa q D2H");
                check_cuda(cudaStreamSynchronize(stream), "lsa q sync");
                const size_t layer_base = static_cast<size_t>(rl) * static_cast<size_t>(n_tokens) * kOutHeads * kFullDim;
                for (int t = 0; t < n_tokens; ++t) {
                    for (int h = 0; h < kOutHeads; ++h) {
                        uint16_t* dst = queries_out.data() + layer_base +
                            (static_cast<size_t>(t) * kOutHeads + static_cast<size_t>(h)) * kFullDim + kNopeOff;
                        for (int d = 0; d < kNopeDim; ++d) {
                            dst[d] = lsa_f32_to_f16(__half2float(h_ik[static_cast<size_t>(t) * di + (d % di)]));
                        }
                    }
                }
            }
        }
    }
};

NemoChonkFullGpuRunner::NemoChonkFullGpuRunner() : impl_(std::make_unique<Impl>()) {}
NemoChonkFullGpuRunner::~NemoChonkFullGpuRunner() = default;
bool NemoChonkFullGpuRunner::init(const GgufLoader& loader, const NemoChonkConfig& cfg,
                                  const NemoChonkEngineOptions& options) {
    return impl_->init(loader, cfg, options);
}
void NemoChonkFullGpuRunner::reset() { impl_->reset(); }
void NemoChonkFullGpuRunner::release() { impl_->release(); }
int NemoChonkFullGpuRunner::prefill(const std::vector<int64_t>& tokens, std::atomic_bool& cancel,
                                    std::vector<float>& out_logits, std::vector<float>& out_hidden,
                                    std::vector<std::vector<float>>* out_all_hiddens) {
    return impl_->prefill(tokens, cancel, out_logits, out_hidden, out_all_hiddens);
}
void NemoChonkFullGpuRunner::decode_one(int64_t token, std::vector<float>& out_logits, std::vector<float>& out_hidden) {
    impl_->decode_one(token, out_logits, out_hidden);
}
void NemoChonkFullGpuRunner::begin_verify() { impl_->begin_verify(); }
void NemoChonkFullGpuRunner::forward_verify(const std::vector<int64_t>& tokens,
                                            std::vector<float>& out_all_logits,
                                            std::vector<std::vector<float>>& out_step_hiddens) {
    impl_->forward_verify(tokens, out_all_logits, out_step_hiddens);
}
void NemoChonkFullGpuRunner::forward_verify_argmax(const std::vector<int64_t>& tokens,
                                                   std::vector<int32_t>& out_argmax,
                                                   std::vector<std::vector<float>>& out_step_hiddens) {
    impl_->forward_verify_argmax(tokens, out_argmax, out_step_hiddens);
}
void NemoChonkFullGpuRunner::commit_verify(int accept_idx, int new_seq) {
    impl_->commit_verify(accept_idx, new_seq);
}
bool NemoChonkFullGpuRunner::export_prefix_state(std::vector<uint8_t>& blob) const {
    return impl_->export_prefix_state(blob);
}
bool NemoChonkFullGpuRunner::import_prefix_state(const std::vector<uint8_t>& blob, int64_t new_seq) {
    return impl_->import_prefix_state(blob, new_seq);
}
void NemoChonkFullGpuRunner::extract_qsa_indexer_nope(const int64_t* tokens, int n_tokens,
                                                      bool extract_keys, bool extract_queries,
                                                      std::vector<uint16_t>& keys_out,
                                                      std::vector<uint16_t>& queries_out) {
    impl_->extract_qsa_indexer_nope(tokens, n_tokens, extract_keys, extract_queries, keys_out, queries_out);
}
const void* NemoChonkFullGpuRunner::token_embd_device() const { return impl_->w_embd.ptr; }
uint32_t NemoChonkFullGpuRunner::token_embd_type() const { return impl_->w_embd.type; }
const float* NemoChonkFullGpuRunner::last_hidden_normed_device() const { return impl_->d_hidden_normed; }
void NemoChonkFullGpuRunner::set_last_hidden_normed(const std::vector<float>& hidden) {
    if (!impl_ || !impl_->loaded || !impl_->d_hidden_normed) return;
    const size_t H = static_cast<size_t>(impl_->cfg.hidden_size);
    if (hidden.size() != H) return;
    check_cuda(cudaMemcpyAsync(impl_->d_hidden_normed, hidden.data(), H * sizeof(float),
                               cudaMemcpyHostToDevice, impl_->stream), "restore hidden_normed H2D");
    check_cuda(cudaStreamSynchronize(impl_->stream), "restore hidden_normed sync");
}
size_t NemoChonkFullGpuRunner::vram_bytes() const { return impl_->total_vram; }
int64_t NemoChonkFullGpuRunner::seq_len() const { return impl_->cur_seq_len; }
nemochonk::NemoChonkMoeCacheStats NemoChonkFullGpuRunner::moe_stats() const {
    return impl_->loaded ? const_cast<nemochonk::NemoChonkMoePool&>(impl_->moe_pool).stats()
                         : nemochonk::NemoChonkMoeCacheStats{};
}
uint64_t NemoChonkFullGpuRunner::graph_captures() const { return impl_->graph_captures_count; }
uint64_t NemoChonkFullGpuRunner::graph_replays() const { return impl_->graph_replays_count; }

} // namespace hf
