#include "nemochonk_draft.hpp"

#include "arena_allocator.cuh"
#include "ggml_quants.cuh"
#include "gguf_loader.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_kernels.cuh"
#include "nemochonk_moe.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace hf {
namespace {

constexpr size_t kAlign = 256;

inline int64_t dim_at(const GgufTensorInfo& info, size_t idx) {
    return idx < info.dims.size() ? info.dims[idx] : 1;
}

inline void check_trailing_ones(const GgufTensorInfo& info, size_t rank,
                                const std::string& name) {
    if (info.dims.size() < rank)
        throw std::runtime_error("MTP tensor rank too small: " + name);
    for (size_t i = rank; i < info.dims.size(); ++i) {
        if (info.dims[i] != 1)
            throw std::runtime_error("MTP tensor unexpected extra dim: " + name);
    }
}

struct QuantWeight {
    const void* ptr = nullptr;
    uint32_t type = 0;
    int rows = 0;
    int cols = 0;
    size_t nbytes = 0;
};

__global__ void mtp_argmax_kernel(const float* __restrict__ logits, int n,
                                  int32_t* __restrict__ out) {
    constexpr int kBlock = 256;
    __shared__ float s_val[kBlock];
    __shared__ int32_t s_idx[kBlock];

    const int tid = threadIdx.x;
    float best_val = -3.402823466e+38f;
    int32_t best_idx = 0;
    bool has = false;
    for (int i = tid; i < n; i += kBlock) {
        const float v = logits[i];
        if (!has || v > best_val || (v == best_val && i < best_idx)) {
            best_val = v;
            best_idx = i;
            has = true;
        }
    }
    s_val[tid] = has ? best_val : -3.402823466e+38f;
    s_idx[tid] = has ? best_idx : n;
    __syncthreads();

    for (int offset = kBlock / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            const float ov = s_val[tid + offset];
            const int32_t oi = s_idx[tid + offset];
            if (oi < n && (s_idx[tid] >= n || ov > s_val[tid] ||
                           (ov == s_val[tid] && oi < s_idx[tid]))) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out[0] = s_idx[0] < n ? s_idx[0] : 0;
}

__global__ void mtp_mqa_append_fp16_kernel(
    const float* __restrict__ k, const float* __restrict__ v,
    __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    int pos, int D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const size_t off = static_cast<size_t>(pos) * static_cast<size_t>(D) + d;
    k_cache[off] = __float2half_rn(k[d]);
    v_cache[off] = __float2half_rn(v[d]);
}

__global__ void mtp_mqa_append_fp16_dev_kernel(
    const float* __restrict__ k, const float* __restrict__ v,
    __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    const int32_t* __restrict__ d_past_len, int D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const int pos = *d_past_len;
    const size_t off = static_cast<size_t>(pos) * static_cast<size_t>(D) + d;
    k_cache[off] = __float2half_rn(k[d]);
    v_cache[off] = __float2half_rn(v[d]);
}

// NoPE MQA attention over FP16 1-layer KV cache (works for any D <= 512,
// supporting both dense full-prefix and sparse Lightning Indexer top-k).
__global__ void mtp_mqa_attend_fp16_kernel(
    const float* __restrict__ q, float* __restrict__ out,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const int32_t* __restrict__ topk_idx,
    int N_q, int D, int n_kv_arg, int top_k,
    const int32_t* __restrict__ d_past_len = nullptr) {
    constexpr int kBlock = 256;
    constexpr float kNegInf = -1.0e29f;
    const int head = blockIdx.x;
    if (head >= N_q) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_kv = (d_past_len != nullptr) ? (*d_past_len + 1) : n_kv_arg;
    const bool sparse = (top_k > 0 && n_kv > top_k && topk_idx != nullptr);
    const int n_keys = sparse ? top_k : n_kv;
    if (n_keys <= 0) return;

    extern __shared__ float s_scores[];
    __shared__ float s_q[512];
    __shared__ float s_red[kBlock];
    __shared__ float s_max;
    __shared__ float s_sum;

    const float* qh = q + static_cast<size_t>(head) * static_cast<size_t>(D);
    for (int d = tid; d < D; d += kBlock) s_q[d] = qh[d];
    __syncthreads();

    const float scale = rsqrtf(static_cast<float>(D));
    for (int j = warp; j < n_keys; j += 8) {
        const int p = sparse ? topk_idx[j] : j;
        const bool valid = (p >= 0 && p < n_kv);
        float dot = 0.0f;
        if (valid) {
            const __half* kr = k_cache + static_cast<size_t>(p) * static_cast<size_t>(D);
            for (int d = lane; d < D; d += 32) {
                dot = fmaf(s_q[d], __half2float(kr[d]), dot);
            }
            for (int off = 16; off > 0; off >>= 1) {
#if !defined(__HIP_PLATFORM_AMD__)
                dot += __shfl_down_sync(0xffffffffu, dot, off);
#else
                dot += __shfl_down(dot, off, 32);
#endif
            }
        }
        if (lane == 0) s_scores[j] = valid ? dot * scale : kNegInf;
    }
    __syncthreads();

    float lmax = kNegInf;
    for (int j = tid; j < n_keys; j += kBlock) lmax = fmaxf(lmax, s_scores[j]);
    s_red[tid] = lmax;
    __syncthreads();
    for (int off = kBlock / 2; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        __syncthreads();
    }
    if (tid == 0) s_max = s_red[0];
    __syncthreads();

    float lsum = 0.0f;
    for (int j = tid; j < n_keys; j += kBlock) {
        const float e = (s_scores[j] > kNegInf * 0.5f) ? expf(s_scores[j] - s_max) : 0.0f;
        s_scores[j] = e;
        lsum += e;
    }
    s_red[tid] = lsum;
    __syncthreads();
    for (int off = kBlock / 2; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    if (tid == 0) s_sum = s_red[0];
    __syncthreads();
    const float inv_sum = s_sum > 0.0f ? 1.0f / s_sum : 0.0f;
    for (int j = tid; j < n_keys; j += kBlock) s_scores[j] *= inv_sum;
    __syncthreads();

    float* oh = out + static_cast<size_t>(head) * static_cast<size_t>(D);
    for (int d = tid; d < D; d += kBlock) {
        float acc = 0.0f;
        for (int j = 0; j < n_keys; ++j) {
            const int p = sparse ? topk_idx[j] : j;
            const float prob = s_scores[j];
            if (p >= 0 && p < n_kv && prob != 0.0f) {
                acc = fmaf(prob, __half2float(v_cache[static_cast<size_t>(p) * D + d]), acc);
            }
        }
        oh[d] = acc;
    }
}

std::vector<float> load_f32_host(const GgufLoader& loader, const std::string& name) {
    const auto& info = loader.get_tensor(name);
    int64_t elems = 1;
    for (int64_t d : info.dims) elems *= d;
    if (elems <= 0) throw std::runtime_error("empty MTP tensor: " + name);
    std::vector<float> out(static_cast<size_t>(elems));
    const char* raw = static_cast<const char*>(loader.raw_ptr(name));
    if (info.type == uint32_t(GgmlType::F32)) {
        if (info.nbytes != static_cast<size_t>(elems) * sizeof(float))
            throw std::runtime_error("invalid F32 MTP tensor size: " + name);
        std::memcpy(out.data(), raw, info.nbytes);
        return out;
    }
    const int k = static_cast<int>(info.dims[0]);
    const int64_t rows = elems / k;
    const size_t rb = ggml_q::row_bytes(info.type, k);
    if (rb == 0) throw std::runtime_error("unsupported small MTP tensor type: " + name);
    for (int64_t r = 0; r < rows; ++r) {
        ggml_q::dequant_row_cpu(info.type, raw + static_cast<size_t>(r) * rb,
                                out.data() + static_cast<size_t>(r) * k, k);
    }
    return out;
}

}  // namespace

struct NemoChonkMtpDraft::Impl {
    GgufLoader loader;
    NemoChonkConfig cfg;
    StaticGpuArena arena;
    nemochonk::NemoChonkMoePool moe_pool;
    cudaStream_t stream = nullptr;

    int layer = 0;
    int ff_exp = 0;
    int ff_shared = 0;
    int max_seq = 0;
    int64_t past_len = 0;
    bool loaded = false;
    bool shared_embed = false;
    bool has_pre_exp_norm = false;

    // Quantized GPU weights (raw GGML blocks in VRAM, zero FP32 dequantization)
    QuantWeight w_embd;
    QuantWeight w_eh_proj;
    QuantWeight w_attn_q;
    QuantWeight w_attn_k;
    QuantWeight w_attn_v;
    QuantWeight w_attn_o;
    QuantWeight w_idx_k;
    QuantWeight w_idx_qb;
    QuantWeight w_idx_proj;
    QuantWeight w_latent_down;
    QuantWeight w_latent_up;
    QuantWeight w_up_shexp;
    QuantWeight w_down_shexp;
    QuantWeight w_output;

    // 1D FP32 norm/bias weights in VRAM
    float* d_enorm = nullptr;
    float* d_hnorm = nullptr;
    float* d_attn_norm = nullptr;
    float* d_ffn_norm = nullptr;
    float* d_ffn_pre_exp_norm = nullptr;
    float* d_routed_norm = nullptr;
    float* d_shared_head_norm = nullptr;
    float* d_idx_knorm_w = nullptr;
    float* d_idx_knorm_b = nullptr;
    float* d_idx_qnorm_w = nullptr;
    float* d_idx_qnorm_b = nullptr;

    // Independent 1-layer GPU FP16 MQA KV cache + FP16 Lightning Indexer K cache
    __half* d_kv_k = nullptr;
    __half* d_kv_v = nullptr;
    __half* d_idx_k_cache = nullptr;
    float* d_idx_scores = nullptr;
    int32_t* d_topk_idx = nullptr;

    // Activation scratch in VRAM
    int32_t* d_tok_id = nullptr;
    int32_t* d_argmax = nullptr;
    int32_t* d_past_len = nullptr;
    int32_t* d_draft_out = nullptr;
    float* d_prev_h = nullptr;
    float* d_emb = nullptr;
    float* d_eh = nullptr;
    float* d_base = nullptr;
    float* d_cur = nullptr;
    float* d_x = nullptr;
    float* d_res = nullptr;
    float* d_q = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;
    float* d_attn_out = nullptr;
    float* d_ik_raw = nullptr;
    float* d_ik_norm = nullptr;
    float* d_iq_norm = nullptr;
    float* d_iq = nullptr;
    float* d_iw = nullptr;
    float* d_cur_ffn = nullptr;
    float* d_routed_in = nullptr;
    float* d_latent = nullptr;
    float* d_routed_out = nullptr;
    float* d_routed_normed = nullptr;
    float* d_moe_out = nullptr;
    float* d_sh_up = nullptr;
    float* d_hidden_normed = nullptr;
    float* d_logits = nullptr;

    cudaGraph_t step_graph = nullptr;
    cudaGraphExec_t step_graph_exec = nullptr;
    bool step_graph_warmed = false;

    std::vector<float> host_hidden_normed;
    std::vector<float> host_logits;

    ~Impl() { release(); }

    void destroy_graph() {
        if (step_graph_exec) {
            cudaGraphExecDestroy(step_graph_exec);
            step_graph_exec = nullptr;
        }
        if (step_graph) {
            cudaGraphDestroy(step_graph);
            step_graph = nullptr;
        }
        step_graph_warmed = false;
    }

    void release() {
        destroy_graph();
        moe_pool.release();
        if (stream) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
        arena.release();
        loader.close();
        d_kv_k = nullptr;
        d_kv_v = nullptr;
        loaded = false;
        shared_embed = false;
        past_len = 0;
        host_hidden_normed.clear();
        host_logits.clear();
    }

    QuantWeight upload_quant(const GgufLoader& src_loader, const std::string& name,
                             int expect_cols, int expect_rows) {
        const auto& info = src_loader.get_tensor(name);
        check_trailing_ones(info, 2, name);
        const int cols = static_cast<int>(dim_at(info, 0));
        const int rows = static_cast<int>(dim_at(info, 1));
        if ((expect_cols > 0 && cols != expect_cols) ||
            (expect_rows > 0 && rows != expect_rows)) {
            throw std::runtime_error("MTP tensor shape mismatch for " + name +
                                     ": got [" + std::to_string(cols) + ", " +
                                     std::to_string(rows) + "]");
        }
        const size_t rb = ggml_q::row_bytes(info.type, cols);
        if (rb == 0 || info.nbytes != rb * static_cast<size_t>(rows)) {
            throw std::runtime_error("MTP tensor layout invalid: " + name);
        }
        void* dst = arena.alloc(info.nbytes, name.c_str(), kAlign);
        HF_CUDA_CHECK(cudaMemcpyAsync(dst, src_loader.raw_ptr(name), info.nbytes,
                                      cudaMemcpyHostToDevice, stream));
        return QuantWeight{dst, info.type, rows, cols, info.nbytes};
    }

    float* upload_f32_vec(const std::string& name, int expect_n) {
        const auto host = load_f32_host(loader, name);
        if (expect_n > 0 && static_cast<int>(host.size()) != expect_n)
            throw std::runtime_error("MTP 1D weight shape mismatch: " + name);
        float* dst = arena.alloc_typed<float>(host.size(), name.c_str());
        HF_CUDA_CHECK(cudaMemcpyAsync(dst, host.data(), host.size() * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
        return dst;
    }

    void load_impl(const std::string& path,
                   const GgufLoader* shared_trunk_loader,
                   const NemoChonkMtpSharedEmbedding* shared_trunk_dev,
                   const NemoChonkMtpDraftOptions& opts) {
        release();
        loader.open(path);
        cfg = NemoChonkConfig::from_gguf(loader);
        if (cfg.num_layers < 1 || !cfg.layers.back().has_mqa || !cfg.layers.back().has_moe)
            throw std::runtime_error("MTP GGUF must end with an MQA+MoE extra layer");
        layer = cfg.num_layers - 1;
        const auto& lspec = cfg.layers[layer];
        if (lspec.n_head_kv != 1)
            throw std::runtime_error("MTP GPU drafter expects MQA n_head_kv == 1");
        const std::string p = "blk." + std::to_string(layer) + ".";

        const int H = cfg.hidden_size;
        const int V = cfg.vocab_size;
        const int nq = cfg.attention_query_heads;
        const int dk = cfg.attention_key_length;
        const int dv = cfg.attention_value_length;
        const int di = cfg.indexer_key_length;
        const int hi = cfg.indexer_heads;
        const int D_lat = cfg.moe_latent_size;
        const int E = cfg.num_experts;

        if (dk != dv) throw std::runtime_error("MTP GPU drafter expects dk == dv");
        if (dk <= 0 || dk > 512)
            throw std::runtime_error("MTP GPU drafter supports MQA dk in [1, 512]");

        const auto& up_exps_info = loader.get_tensor(p + "ffn_up_exps.weight");
        const auto& down_exps_info = loader.get_tensor(p + "ffn_down_exps.weight");
        check_trailing_ones(up_exps_info, 3, p + "ffn_up_exps.weight");
        check_trailing_ones(down_exps_info, 3, p + "ffn_down_exps.weight");
        ff_exp = static_cast<int>(dim_at(up_exps_info, 1));
        if (dim_at(up_exps_info, 0) != D_lat || dim_at(up_exps_info, 2) != E ||
            dim_at(down_exps_info, 0) != ff_exp || dim_at(down_exps_info, 1) != D_lat ||
            dim_at(down_exps_info, 2) != E) {
            throw std::runtime_error("MTP Latent MoE expert shape mismatch");
        }
        const auto& up_sh_info = loader.get_tensor(p + "ffn_up_shexp.weight");
        check_trailing_ones(up_sh_info, 2, p + "ffn_up_shexp.weight");
        ff_shared = static_cast<int>(dim_at(up_sh_info, 1));
        has_pre_exp_norm = loader.has_tensor(p + "ffn_pre_exp_norm.weight");

        if (opts.max_seq_len > 0) {
            max_seq = std::min(opts.max_seq_len, cfg.context_length);
        } else {
            max_seq = std::min(cfg.context_length, H <= 256 ? 256 : 65536);
        }

        const bool use_dev_embed = (shared_trunk_dev != nullptr && shared_trunk_dev->d_ptr != nullptr);
        if (use_dev_embed) {
            if (shared_trunk_dev->hidden_size != H || shared_trunk_dev->vocab_size != V)
                throw std::runtime_error("MTP/trunk shared device embedding shape mismatch");
        }

        // Compute exact VRAM arena requirement
        size_t need = 0;
        auto add_bytes = [&](size_t b) { need += align_up(b); };
        auto add_tensor_bytes = [&](const GgufLoader& src, const std::string& name) {
            add_bytes(src.get_tensor(name).nbytes);
        };

        if (!use_dev_embed) {
            if (shared_trunk_loader) add_tensor_bytes(*shared_trunk_loader, "token_embd.weight");
            else add_tensor_bytes(loader, "token_embd.weight");
        }
        add_tensor_bytes(loader, p + "nextn.eh_proj.weight");
        add_tensor_bytes(loader, p + "attn_q.weight");
        add_tensor_bytes(loader, p + "attn_k.weight");
        add_tensor_bytes(loader, p + "attn_v.weight");
        add_tensor_bytes(loader, p + "attn_output.weight");
        add_tensor_bytes(loader, p + "indexer.attn_k.weight");
        add_tensor_bytes(loader, p + "indexer.attn_q_b.weight");
        add_tensor_bytes(loader, p + "indexer.proj.weight");
        add_tensor_bytes(loader, p + "ffn_latent_down.weight");
        add_tensor_bytes(loader, p + "ffn_latent_up.weight");
        add_tensor_bytes(loader, p + "ffn_up_shexp.weight");
        add_tensor_bytes(loader, p + "ffn_down_shexp.weight");
        add_tensor_bytes(loader, "output.weight");

        // 1D FP32 norms/biases
        add_bytes(size_t(H) * sizeof(float) * 8);
        add_bytes(size_t(D_lat) * sizeof(float));
        add_bytes(size_t(di) * sizeof(float) * 2);
        add_bytes(size_t(H) * sizeof(float) * 2);

        // Latent MoE bank (256-byte aligned expert strides)
        const size_t up_exp_bytes = ggml_q::row_bytes(up_exps_info.type, D_lat) * static_cast<size_t>(ff_exp);
        const size_t down_exp_bytes = ggml_q::row_bytes(down_exps_info.type, ff_exp) * static_cast<size_t>(D_lat);
        const size_t slot_bytes = align_up(up_exp_bytes) + align_up(down_exp_bytes);
        const size_t resident_moe_bytes = static_cast<size_t>(E) * slot_bytes;
        const size_t moe_bank_bytes = (opts.moe_vram_bytes > 0)
            ? std::min(opts.moe_vram_bytes, resident_moe_bytes)
            : resident_moe_bytes;
        add_bytes(moe_bank_bytes);

        // 1-layer FP16 MQA KV + FP16 Indexer K cache + scores/topk
        const size_t kv_elems = static_cast<size_t>(max_seq) * static_cast<size_t>(dk);
        const size_t kv_bytes = kv_elems * sizeof(__half);
        add_bytes(kv_bytes);
        add_bytes(kv_bytes);
        add_bytes(static_cast<size_t>(max_seq) * static_cast<size_t>(di) * sizeof(__half));
        add_bytes(static_cast<size_t>(max_seq) * sizeof(float));
        add_bytes(static_cast<size_t>(std::max(1, cfg.indexer_top_k)) * sizeof(int32_t));

        // Activation scratch
        const size_t scratch_floats =
            size_t(H) * 14 + size_t(nq) * dk * 2 + size_t(dk) * 2 +
            size_t(di) * (hi + 2) + size_t(hi) + size_t(D_lat) * 3 +
            size_t(ff_shared) + size_t(V) + 128;
        add_bytes(scratch_floats * sizeof(float) + 32 * kAlign);

        HF_CUDA_CHECK(cudaSetDevice(opts.device_id));
        HF_CUDA_CHECK(cudaStreamCreate(&stream));
        arena.init(opts.device_id, align_up(need + (256ULL << 10), 1ULL << 20));

        // 1. Embedding (zero-copy shared device OR quantized upload)
        if (use_dev_embed) {
            w_embd = QuantWeight{shared_trunk_dev->d_ptr, shared_trunk_dev->type,
                                 V, H, 0};
            shared_embed = true;
        } else if (shared_trunk_loader) {
            w_embd = upload_quant(*shared_trunk_loader, "token_embd.weight", H, V);
            shared_embed = false;
        } else {
            w_embd = upload_quant(loader, "token_embd.weight", H, V);
            shared_embed = false;
        }

        // 2. Dense quantized weights
        w_eh_proj = upload_quant(loader, p + "nextn.eh_proj.weight", 2 * H, H);
        w_attn_q = upload_quant(loader, p + "attn_q.weight", H, nq * dk);
        w_attn_k = upload_quant(loader, p + "attn_k.weight", H, dk);
        w_attn_v = upload_quant(loader, p + "attn_v.weight", H, dv);
        w_attn_o = upload_quant(loader, p + "attn_output.weight", nq * dv, H);
        w_idx_k = upload_quant(loader, p + "indexer.attn_k.weight", H, di);
        w_idx_qb = upload_quant(loader, p + "indexer.attn_q_b.weight", H, hi * di);
        w_idx_proj = upload_quant(loader, p + "indexer.proj.weight", H, hi);
        w_latent_down = upload_quant(loader, p + "ffn_latent_down.weight", H, D_lat);
        w_latent_up = upload_quant(loader, p + "ffn_latent_up.weight", D_lat, H);
        w_up_shexp = upload_quant(loader, p + "ffn_up_shexp.weight", H, ff_shared);
        w_down_shexp = upload_quant(loader, p + "ffn_down_shexp.weight", ff_shared, H);
        w_output = upload_quant(loader, "output.weight", H, V);

        // 3. 1D FP32 norms/biases
        d_enorm = upload_f32_vec(p + "nextn.enorm.weight", H);
        d_hnorm = upload_f32_vec(p + "nextn.hnorm.weight", H);
        d_attn_norm = upload_f32_vec(p + "attn_norm.weight", H);
        d_ffn_norm = upload_f32_vec(p + "ffn_norm.weight", H);
        if (has_pre_exp_norm) {
            d_ffn_pre_exp_norm = upload_f32_vec(p + "ffn_pre_exp_norm.weight", H);
        } else {
            d_ffn_pre_exp_norm = d_ffn_norm;
        }
        d_routed_norm = upload_f32_vec(p + "ffn_routed_norm.weight", D_lat);
        d_shared_head_norm = upload_f32_vec(p + "nextn.shared_head_norm.weight", H);
        d_idx_knorm_w = upload_f32_vec(p + "indexer.k_norm.weight", di);
        d_idx_knorm_b = upload_f32_vec(p + "indexer.k_norm.bias", di);
        d_idx_qnorm_w = upload_f32_vec(p + "indexer.q_norm.weight", H);
        d_idx_qnorm_b = upload_f32_vec(p + "indexer.q_norm.bias", H);

        // 4. Latent MoE pool (Resident by default, or InGraphCache if budget capped)
        void* moe_vram_base = arena.alloc(moe_bank_bytes, "mtp_moe_bank", kAlign);
        std::vector<const void*> up_ptrs(E), down_ptrs(E);
        const uint8_t* up_raw = static_cast<const uint8_t*>(loader.raw_ptr(p + "ffn_up_exps.weight"));
        const uint8_t* down_raw = static_cast<const uint8_t*>(loader.raw_ptr(p + "ffn_down_exps.weight"));
        for (int e = 0; e < E; ++e) {
            up_ptrs[e] = up_raw + static_cast<size_t>(e) * up_exp_bytes;
            down_ptrs[e] = down_raw + static_cast<size_t>(e) * down_exp_bytes;
        }
        const auto router_w = load_f32_host(loader, p + "ffn_gate_inp.weight");
        const auto exp_b = load_f32_host(loader, p + "exp_probs_b.bias");
        if (static_cast<int>(router_w.size()) != E * H || static_cast<int>(exp_b.size()) != E)
            throw std::runtime_error("MTP router weight/bias shape mismatch");

        NemoChonkConfig moe_cfg = cfg;
        // Latent MoE down projection outputs D_latent (not H); router reads shortcut_size=H.
        moe_cfg.hidden_size = D_lat;
        nemochonk::NemoChonkMoeLayer moe_layer;
        moe_layer.ff = ff_exp;
        moe_layer.up_type = up_exps_info.type;
        moe_layer.down_type = down_exps_info.type;
        moe_layer.up = up_ptrs.data();
        moe_layer.down = down_ptrs.data();
        moe_layer.shortcut_size = H;
        moe_layer.router_weight = router_w.data();
        moe_layer.exp_probs_b = exp_b.data();
        moe_layer.router_bias_on_logits = cfg.router_bias_on_logits;
        moe_pool.init(moe_cfg, {moe_layer}, moe_vram_base, moe_bank_bytes,
                      nemochonk::NemoChonkMoePoolMode::Auto);

        // 5. Independent 1-layer GPU FP16 MQA KV cache & FP16 Indexer K cache
        d_kv_k = arena.alloc_typed<__half>(kv_elems, "mtp_mqa_k");
        d_kv_v = arena.alloc_typed<__half>(kv_elems, "mtp_mqa_v");
        d_idx_k_cache = arena.alloc_typed<__half>(static_cast<size_t>(max_seq) * di, "mtp_idx_k");
        d_idx_scores = arena.alloc_typed<float>(static_cast<size_t>(max_seq), "mtp_idx_scores");
        d_topk_idx = arena.alloc_typed<int32_t>(std::max(1, cfg.indexer_top_k), "mtp_idx_topk");

        // 6. Activation scratch buffers
        d_tok_id = arena.alloc_typed<int32_t>(1, "mtp_tok_id");
        d_argmax = arena.alloc_typed<int32_t>(1, "mtp_argmax");
        d_past_len = arena.alloc_typed<int32_t>(1, "mtp_past_len");
        d_draft_out = arena.alloc_typed<int32_t>(8, "mtp_draft_out");
        d_prev_h = arena.alloc_typed<float>(H, "mtp_prev_h");
        d_emb = arena.alloc_typed<float>(H, "mtp_emb");
        d_eh = arena.alloc_typed<float>(2 * H, "mtp_eh");
        d_base = arena.alloc_typed<float>(H, "mtp_base");
        d_cur = arena.alloc_typed<float>(H, "mtp_cur");
        d_x = arena.alloc_typed<float>(H, "mtp_x");
        d_res = arena.alloc_typed<float>(H, "mtp_res");
        d_q = arena.alloc_typed<float>(nq * dk, "mtp_q");
        d_k = arena.alloc_typed<float>(dk, "mtp_k");
        d_v = arena.alloc_typed<float>(dv, "mtp_v");
        d_attn_out = arena.alloc_typed<float>(nq * dv, "mtp_attn_out");
        d_ik_raw = arena.alloc_typed<float>(di, "mtp_ik_raw");
        d_ik_norm = arena.alloc_typed<float>(di, "mtp_ik_norm");
        d_iq_norm = arena.alloc_typed<float>(H, "mtp_iq_norm");
        d_iq = arena.alloc_typed<float>(hi * di, "mtp_iq");
        d_iw = arena.alloc_typed<float>(hi, "mtp_iw");
        d_cur_ffn = arena.alloc_typed<float>(H, "mtp_cur_ffn");
        d_routed_in = arena.alloc_typed<float>(H, "mtp_routed_in");
        d_latent = arena.alloc_typed<float>(D_lat, "mtp_latent");
        d_routed_out = arena.alloc_typed<float>(D_lat, "mtp_routed_out");
        d_routed_normed = arena.alloc_typed<float>(D_lat, "mtp_routed_normed");
        d_moe_out = arena.alloc_typed<float>(H, "mtp_moe_out");
        d_sh_up = arena.alloc_typed<float>(ff_shared, "mtp_sh_up");
        d_hidden_normed = arena.alloc_typed<float>(H, "mtp_hidden_normed");
        d_logits = arena.alloc_typed<float>(V, "mtp_logits");

        arena.freeze();
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        loaded = true;
        reset();
    }

    void reset() {
        past_len = 0;
        host_hidden_normed.clear();
        host_logits.clear();
        if (loaded && d_hidden_normed && d_logits) {
            HF_CUDA_CHECK(cudaMemsetAsync(d_hidden_normed, 0,
                                          static_cast<size_t>(cfg.hidden_size) * sizeof(float), stream));
            HF_CUDA_CHECK(cudaMemsetAsync(d_logits, 0,
                                          static_cast<size_t>(cfg.vocab_size) * sizeof(float), stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }

    void rewind_to(int64_t new_pos) {
        if (!loaded) return;
        if (new_pos < 0 || new_pos > past_len)
            throw std::out_of_range("MTP draft rewind_to out of range");
        past_len = new_pos;
    }

    void forward_one_gpu(int64_t token, const float* d_trunk_h, bool compute_logits) {
        if (!loaded) throw std::runtime_error("MTP draft is not loaded");
        if (token < 0 || token >= cfg.vocab_size)
            throw std::out_of_range("MTP draft token outside vocabulary");
        if (past_len >= max_seq)
            throw std::runtime_error("MTP draft KV cache capacity exceeded");

        const int H = cfg.hidden_size;
        const int V = cfg.vocab_size;
        const int nq = cfg.attention_query_heads;
        const int dk = cfg.attention_key_length;
        const int dv = cfg.attention_value_length;
        const int di = cfg.indexer_key_length;
        const int hi = cfg.indexer_heads;
        const int D_lat = cfg.moe_latent_size;
        const float rms_eps = cfg.rms_norm_eps;
        const float idx_eps = cfg.indexer_norm_eps;

        // 1. Embedding lookup + enorm(e) || hnorm(h) -> eh_proj
        const int32_t tok32 = static_cast<int32_t>(token);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_id, &tok32, sizeof(tok32),
                                      cudaMemcpyHostToDevice, stream));
        ggml_q::launch_ggml_embed_lookup(w_embd.type, w_embd.ptr, d_tok_id, d_emb, 1, H, stream);
        nemochonk::launch_rmsnorm_f32(d_emb, d_enorm, d_eh, 1, H, rms_eps, stream);
        nemochonk::launch_rmsnorm_f32(d_trunk_h, d_hnorm, d_eh + H, 1, H, rms_eps, stream);
        ggml_q::launch_ggml_gemv_f32(w_eh_proj.type, w_eh_proj.ptr, d_eh, d_base, H, 2 * H, stream);

        // 2. Attention norm + NoPE MQA + Lightning Indexer
        nemochonk::launch_rmsnorm_f32(d_base, d_attn_norm, d_cur, 1, H, rms_eps, stream);
        ggml_q::launch_ggml_gemv_f32(w_attn_q.type, w_attn_q.ptr, d_cur, d_q, nq * dk, H, stream);
        ggml_q::launch_ggml_gemv_f32(w_attn_k.type, w_attn_k.ptr, d_cur, d_k, dk, H, stream);
        ggml_q::launch_ggml_gemv_f32(w_attn_v.type, w_attn_v.ptr, d_cur, d_v, dv, H, stream);
        ggml_q::launch_ggml_gemv_f32(w_idx_k.type, w_idx_k.ptr, d_cur, d_ik_raw, di, H, stream);
        nemochonk::launch_layernorm_f32(d_ik_raw, d_idx_knorm_w, d_idx_knorm_b, d_ik_norm, 1, di, idx_eps, stream);

        const int pos = static_cast<int>(past_len);
        mtp_mqa_append_fp16_kernel<<<(dk + 255) / 256, 256, 0, stream>>>(
            d_k, d_v, d_kv_k, d_kv_v, pos, dk);
        HF_CUDA_CHECK(cudaGetLastError());
        nemochonk::launch_indexer_write_k(d_ik_norm, d_idx_k_cache, 1, pos, di, stream);

        const int n_kv = pos + 1;
        const int32_t* topk_ptr = nullptr;
        if (n_kv > cfg.indexer_top_k) {
            nemochonk::launch_layernorm_f32(d_cur, d_idx_qnorm_w, d_idx_qnorm_b, d_iq_norm, 1, H, idx_eps, stream);
            ggml_q::launch_ggml_gemv_f32(w_idx_qb.type, w_idx_qb.ptr, d_iq_norm, d_iq, hi * di, H, stream);
            ggml_q::launch_ggml_gemv_f32(w_idx_proj.type, w_idx_proj.ptr, d_cur, d_iw, hi, H, stream);
            nemochonk::launch_indexer_score_and_topk(
                d_iq, d_iw, d_idx_k_cache, d_topk_idx, d_idx_scores,
                1, pos, di, hi, cfg.indexer_top_k, stream);
            topk_ptr = d_topk_idx;
        }
        const int n_keys = (topk_ptr != nullptr && n_kv > cfg.indexer_top_k)
            ? cfg.indexer_top_k : n_kv;
        const size_t attend_smem = static_cast<size_t>(std::max(1, n_keys)) * sizeof(float);
        mtp_mqa_attend_fp16_kernel<<<nq, 256, attend_smem, stream>>>(
            d_q, d_attn_out, d_kv_k, d_kv_v, topk_ptr, nq, dk, n_kv, cfg.indexer_top_k);
        HF_CUDA_CHECK(cudaGetLastError());
        ++past_len;

        ggml_q::launch_ggml_gemv_f32(w_attn_o.type, w_attn_o.ptr, d_attn_out, d_res, H, nq * dv, stream);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_x, d_base, static_cast<size_t>(H) * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream));
        nemochonk::launch_vec_add_inplace(d_x, d_res, H, stream);

        // 3. Latent MoE + Shared Expert (Spec §3.7)
        nemochonk::launch_rmsnorm_f32(d_x, d_ffn_norm, d_cur_ffn, 1, H, rms_eps, stream);
        if (has_pre_exp_norm) {
            nemochonk::launch_rmsnorm_f32(d_base, d_ffn_pre_exp_norm, d_routed_in, 1, H, rms_eps, stream);
        } else {
            HF_CUDA_CHECK(cudaMemcpyAsync(d_routed_in, d_cur_ffn, static_cast<size_t>(H) * sizeof(float),
                                          cudaMemcpyDeviceToDevice, stream));
        }

        moe_pool.begin_layer_async(0, d_routed_in, 1, stream);
        ggml_q::launch_ggml_gemv_f32(w_latent_down.type, w_latent_down.ptr, d_routed_in, d_latent, D_lat, H, stream);
        moe_pool.finish_decode_m1(0, d_latent, d_routed_out, false, stream);
        nemochonk::launch_rmsnorm_f32(d_routed_out, d_routed_norm, d_routed_normed, 1, D_lat, rms_eps, stream);
        ggml_q::launch_ggml_gemv_f32(w_latent_up.type, w_latent_up.ptr, d_routed_normed, d_moe_out, H, D_lat, stream);

        ggml_q::launch_ggml_gemv_f32(w_up_shexp.type, w_up_shexp.ptr, d_cur_ffn, d_sh_up, ff_shared, H, stream);
        nemochonk::launch_relu_clamp_sqr_inplace(d_sh_up, ff_shared, cfg.relu_clamp, stream);
        ggml_q::launch_ggml_gemv_f32(w_down_shexp.type, w_down_shexp.ptr, d_sh_up, d_moe_out,
                                     H, ff_shared, stream, /*add_to_y=*/true, 1.0f);
        nemochonk::launch_vec_add_inplace(d_x, d_moe_out, H, stream);

        // 4. Shared head norm + optional LM head logits
        nemochonk::launch_rmsnorm_f32(d_x, d_shared_head_norm, d_hidden_normed, 1, H, rms_eps, stream);
        if (compute_logits) {
            ggml_q::launch_ggml_gemv_f32(w_output.type, w_output.ptr, d_hidden_normed, d_logits, V, H, stream);
        }
    }

    // Fast KV-only ingestion for non-final prefix tokens in a 1-layer MTP draft:
    // K[t], V[t], and Idx_K[t] depend ONLY on (token[t], prev_trunk_h[t]), so
    // attention, MoE, and shared FFN are completely unneeded until the last token!
    void ingest_kv_only_gpu(int64_t token, const float* d_trunk_h) {
        if (!loaded) throw std::runtime_error("MTP draft is not loaded");
        if (token < 0 || token >= cfg.vocab_size)
            throw std::out_of_range("MTP draft token outside vocabulary");
        if (past_len >= max_seq)
            throw std::runtime_error("MTP draft KV cache capacity exceeded");
        const int H = cfg.hidden_size;
        const int dk = cfg.attention_key_length;
        const int dv = cfg.attention_value_length;
        const int di = cfg.indexer_key_length;
        const float rms_eps = cfg.rms_norm_eps;
        const float idx_eps = cfg.indexer_norm_eps;

        const int32_t tok32 = static_cast<int32_t>(token);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_id, &tok32, sizeof(tok32),
                                      cudaMemcpyHostToDevice, stream));
        ggml_q::launch_ggml_embed_lookup(w_embd.type, w_embd.ptr, d_tok_id, d_emb, 1, H, stream);
        nemochonk::launch_rmsnorm_f32(d_emb, d_enorm, d_eh, 1, H, rms_eps, stream);
        nemochonk::launch_rmsnorm_f32(d_trunk_h, d_hnorm, d_eh + H, 1, H, rms_eps, stream);
        ggml_q::launch_ggml_gemv_f32(w_eh_proj.type, w_eh_proj.ptr, d_eh, d_base, H, 2 * H, stream);

        nemochonk::launch_rmsnorm_f32(d_base, d_attn_norm, d_cur, 1, H, rms_eps, stream);
        ggml_q::launch_ggml_gemv_f32(w_attn_k.type, w_attn_k.ptr, d_cur, d_k, dk, H, stream);
        ggml_q::launch_ggml_gemv_f32(w_attn_v.type, w_attn_v.ptr, d_cur, d_v, dv, H, stream);
        ggml_q::launch_ggml_gemv_f32(w_idx_k.type, w_idx_k.ptr, d_cur, d_ik_raw, di, H, stream);
        nemochonk::launch_layernorm_f32(d_ik_raw, d_idx_knorm_w, d_idx_knorm_b, d_ik_norm, 1, di, idx_eps, stream);

        const int pos = static_cast<int>(past_len);
        mtp_mqa_append_fp16_kernel<<<(dk + 255) / 256, 256, 0, stream>>>(
            d_k, d_v, d_kv_k, d_kv_v, pos, dk);
        HF_CUDA_CHECK(cudaGetLastError());
        nemochonk::launch_indexer_write_k(d_ik_norm, d_idx_k_cache, 1, pos, di, stream);
        ++past_len;
    }

    std::vector<float> forward_host(int64_t token, const std::vector<float>& trunk_hidden) {
        if (!loaded) throw std::runtime_error("MTP draft is not loaded");
        if (static_cast<int>(trunk_hidden.size()) != cfg.hidden_size)
            throw std::invalid_argument("MTP trunk hidden state shape mismatch");
        HF_CUDA_CHECK(cudaMemcpyAsync(d_prev_h, trunk_hidden.data(),
                                      trunk_hidden.size() * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
        forward_one_gpu(token, d_prev_h, /*compute_logits=*/true);
        host_hidden_normed.resize(static_cast<size_t>(cfg.hidden_size));
        host_logits.resize(static_cast<size_t>(cfg.vocab_size));
        HF_CUDA_CHECK(cudaMemcpyAsync(host_hidden_normed.data(), d_hidden_normed,
                                      host_hidden_normed.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(host_logits.data(), d_logits,
                                      host_logits.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        return host_logits;
    }

    void forward_one_graph_body() {
        const int H = cfg.hidden_size;
        const int V = cfg.vocab_size;
        const int nq = cfg.attention_query_heads;
        const int dk = cfg.attention_key_length;
        const int dv = cfg.attention_value_length;
        const int di = cfg.indexer_key_length;
        const int hi = cfg.indexer_heads;
        const int D_lat = cfg.moe_latent_size;
        const float rms_eps = cfg.rms_norm_eps;
        const float idx_eps = cfg.indexer_norm_eps;

        ggml_q::launch_ggml_embed_lookup(w_embd.type, w_embd.ptr, d_tok_id, d_emb, 1, H, stream);
        nemochonk::launch_rmsnorm_f32(d_emb, d_enorm, d_eh, 1, H, rms_eps, stream);
        nemochonk::launch_rmsnorm_f32(d_prev_h, d_hnorm, d_eh + H, 1, H, rms_eps, stream);
        ggml_q::launch_ggml_gemv_f32(w_eh_proj.type, w_eh_proj.ptr, d_eh, d_base, H, 2 * H, stream);

        nemochonk::launch_rmsnorm_f32(d_base, d_attn_norm, d_cur, 1, H, rms_eps, stream);
        ggml_q::launch_ggml_gemv_f32(w_attn_q.type, w_attn_q.ptr, d_cur, d_q, nq * dk, H, stream);
        ggml_q::launch_ggml_gemv_f32(w_attn_k.type, w_attn_k.ptr, d_cur, d_k, dk, H, stream);
        ggml_q::launch_ggml_gemv_f32(w_attn_v.type, w_attn_v.ptr, d_cur, d_v, dv, H, stream);
        ggml_q::launch_ggml_gemv_f32(w_idx_k.type, w_idx_k.ptr, d_cur, d_ik_raw, di, H, stream);
        nemochonk::launch_layernorm_f32(d_ik_raw, d_idx_knorm_w, d_idx_knorm_b, d_ik_norm, 1, di, idx_eps, stream);

        mtp_mqa_append_fp16_dev_kernel<<<(dk + 255) / 256, 256, 0, stream>>>(
            d_k, d_v, d_kv_k, d_kv_v, d_past_len, dk);
        HF_CUDA_CHECK(cudaGetLastError());
        nemochonk::launch_indexer_write_k(d_ik_norm, d_idx_k_cache, 1, d_past_len, di, stream);

        nemochonk::launch_layernorm_f32(d_cur, d_idx_qnorm_w, d_idx_qnorm_b, d_iq_norm, 1, H, idx_eps, stream);
        ggml_q::launch_ggml_gemv_f32(w_idx_qb.type, w_idx_qb.ptr, d_iq_norm, d_iq, hi * di, H, stream);
        ggml_q::launch_ggml_gemv_f32(w_idx_proj.type, w_idx_proj.ptr, d_cur, d_iw, hi, H, stream);
        nemochonk::launch_indexer_score_and_topk(
            d_iq, d_iw, d_idx_k_cache, d_topk_idx, d_idx_scores,
            1, d_past_len, di, hi, cfg.indexer_top_k, stream);

        const size_t attend_smem = static_cast<size_t>(std::max(1, cfg.indexer_top_k)) * sizeof(float);
        mtp_mqa_attend_fp16_kernel<<<nq, 256, attend_smem, stream>>>(
            d_q, d_attn_out, d_kv_k, d_kv_v, d_topk_idx, nq, dk, 0, cfg.indexer_top_k, d_past_len);
        HF_CUDA_CHECK(cudaGetLastError());
        nemochonk::launch_mqa_advance_past_len(d_past_len, 1, stream);

        ggml_q::launch_ggml_gemv_f32(w_attn_o.type, w_attn_o.ptr, d_attn_out, d_res, H, nq * dv, stream);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_x, d_base, static_cast<size_t>(H) * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream));
        nemochonk::launch_vec_add_inplace(d_x, d_res, H, stream);

        nemochonk::launch_rmsnorm_f32(d_x, d_ffn_norm, d_cur_ffn, 1, H, rms_eps, stream);
        if (has_pre_exp_norm) {
            nemochonk::launch_rmsnorm_f32(d_base, d_ffn_pre_exp_norm, d_routed_in, 1, H, rms_eps, stream);
        } else {
            HF_CUDA_CHECK(cudaMemcpyAsync(d_routed_in, d_cur_ffn, static_cast<size_t>(H) * sizeof(float),
                                          cudaMemcpyDeviceToDevice, stream));
        }

        moe_pool.begin_layer_async(0, d_routed_in, 1, stream);
        ggml_q::launch_ggml_gemv_f32(w_latent_down.type, w_latent_down.ptr, d_routed_in, d_latent, D_lat, H, stream);
        moe_pool.finish_decode_m1(0, d_latent, d_routed_out, false, stream);
        nemochonk::launch_rmsnorm_f32(d_routed_out, d_routed_norm, d_routed_normed, 1, D_lat, rms_eps, stream);
        ggml_q::launch_ggml_gemv_f32(w_latent_up.type, w_latent_up.ptr, d_routed_normed, d_moe_out, H, D_lat, stream);

        ggml_q::launch_ggml_gemv_f32(w_up_shexp.type, w_up_shexp.ptr, d_cur_ffn, d_sh_up, ff_shared, H, stream);
        nemochonk::launch_relu_clamp_sqr_inplace(d_sh_up, ff_shared, cfg.relu_clamp, stream);
        ggml_q::launch_ggml_gemv_f32(w_down_shexp.type, w_down_shexp.ptr, d_sh_up, d_moe_out,
                                     H, ff_shared, stream, /*add_to_y=*/true, 1.0f);
        nemochonk::launch_vec_add_inplace(d_x, d_moe_out, H, stream);

        nemochonk::launch_rmsnorm_f32(d_x, d_shared_head_norm, d_hidden_normed, 1, H, rms_eps, stream);
        ggml_q::launch_ggml_gemv_f32(w_output.type, w_output.ptr, d_hidden_normed, d_logits, V, H, stream);
        mtp_argmax_kernel<<<1, 256, 0, stream>>>(d_logits, V, d_argmax);
        HF_CUDA_CHECK(cudaGetLastError());
    }

    std::vector<int64_t> propose_device(int64_t pending_token, const float* d_trunk_h,
                                        int max_draft, std::vector<float>* draft_logits) {
        if (!loaded) throw std::runtime_error("MTP draft is not loaded");
        if (max_draft <= 0) return {};
        max_draft = std::min(max_draft, 7);

        // Fast graphed greedy path: captures 1-step draft forward+argmax as a CUDA Graph
        // and chains all `max_draft` steps on GPU with ZERO intermediate host syncs!
        const bool can_graph =
            (draft_logits == nullptr &&
             moe_pool.mode() == nemochonk::NemoChonkMoePoolMode::Resident &&
             cfg.indexer_top_k > 0 && cfg.indexer_top_k <= 4096 &&
             past_len + max_draft <= max_seq &&
             pending_token >= 0 && pending_token < cfg.vocab_size);
        if (can_graph) {
            const int32_t tok0 = static_cast<int32_t>(pending_token);
            const int32_t p0 = static_cast<int32_t>(past_len);
            HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_id, &tok0, sizeof(tok0),
                                          cudaMemcpyHostToDevice, stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(d_past_len, &p0, sizeof(p0),
                                          cudaMemcpyHostToDevice, stream));
            if (d_trunk_h != d_prev_h) {
                HF_CUDA_CHECK(cudaMemcpyAsync(d_prev_h, d_trunk_h,
                                              static_cast<size_t>(cfg.hidden_size) * sizeof(float),
                                              cudaMemcpyDeviceToDevice, stream));
            }
            for (int step = 0; step < max_draft; ++step) {
                if (step_graph_exec) {
                    HF_CUDA_CHECK(cudaGraphLaunch(step_graph_exec, stream));
                } else if (step_graph_warmed) {
                    HF_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
                    forward_one_graph_body();
                    cudaError_t end_err = cudaStreamEndCapture(stream, &step_graph);
                    if (end_err == cudaSuccess && step_graph != nullptr) {
                        cudaError_t inst_err = cudaGraphInstantiate(&step_graph_exec, step_graph, nullptr, nullptr, 0);
                        if (inst_err == cudaSuccess && step_graph_exec != nullptr) {
                            HF_CUDA_CHECK(cudaGraphLaunch(step_graph_exec, stream));
                        } else {
                            if (step_graph_exec) { cudaGraphExecDestroy(step_graph_exec); step_graph_exec = nullptr; }
                            if (step_graph) { cudaGraphDestroy(step_graph); step_graph = nullptr; }
                            forward_one_graph_body();
                        }
                    } else {
                        (void)cudaGetLastError();
                        if (step_graph) { cudaGraphDestroy(step_graph); step_graph = nullptr; }
                        forward_one_graph_body();
                    }
                } else {
                    forward_one_graph_body();
                    step_graph_warmed = true;
                }
                ++past_len;
                HF_CUDA_CHECK(cudaMemcpyAsync(d_draft_out + step, d_argmax, sizeof(int32_t),
                                              cudaMemcpyDeviceToDevice, stream));
                if (step + 1 < max_draft) {
                    HF_CUDA_CHECK(cudaMemcpyAsync(d_tok_id, d_argmax, sizeof(int32_t),
                                                  cudaMemcpyDeviceToDevice, stream));
                    HF_CUDA_CHECK(cudaMemcpyAsync(d_prev_h, d_hidden_normed,
                                                  static_cast<size_t>(cfg.hidden_size) * sizeof(float),
                                                  cudaMemcpyDeviceToDevice, stream));
                }
            }
            int32_t h_out[8] = {};
            HF_CUDA_CHECK(cudaMemcpyAsync(h_out, d_draft_out,
                                          static_cast<size_t>(max_draft) * sizeof(int32_t),
                                          cudaMemcpyDeviceToHost, stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<int64_t> out;
            out.reserve(static_cast<size_t>(max_draft));
            for (int step = 0; step < max_draft; ++step) out.push_back(h_out[step]);
            return out;
        }

        if (draft_logits) {
            draft_logits->clear();
            draft_logits->reserve(static_cast<size_t>(max_draft) * static_cast<size_t>(cfg.vocab_size));
        }
        std::vector<int64_t> out;
        out.reserve(static_cast<size_t>(max_draft));
        int64_t current = pending_token;
        const float* cur_h = d_trunk_h;
        std::vector<float> step_logits;
        if (draft_logits) step_logits.resize(static_cast<size_t>(cfg.vocab_size));

        for (int step = 0; step < max_draft; ++step) {
            forward_one_gpu(current, cur_h, /*compute_logits=*/true);
            mtp_argmax_kernel<<<1, 256, 0, stream>>>(d_logits, cfg.vocab_size, d_argmax);
            HF_CUDA_CHECK(cudaGetLastError());
            int32_t next_tok = 0;
            HF_CUDA_CHECK(cudaMemcpyAsync(&next_tok, d_argmax, sizeof(next_tok),
                                          cudaMemcpyDeviceToHost, stream));
            if (draft_logits) {
                HF_CUDA_CHECK(cudaMemcpyAsync(step_logits.data(), d_logits,
                                              step_logits.size() * sizeof(float),
                                              cudaMemcpyDeviceToHost, stream));
            }
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
            if (draft_logits) {
                draft_logits->insert(draft_logits->end(), step_logits.begin(), step_logits.end());
            }
            out.push_back(next_tok);
            current = next_tok;
            if (step + 1 < max_draft) {
                HF_CUDA_CHECK(cudaMemcpyAsync(d_prev_h, d_hidden_normed,
                                              static_cast<size_t>(cfg.hidden_size) * sizeof(float),
                                              cudaMemcpyDeviceToDevice, stream));
                cur_h = d_prev_h;
            }
        }
        if (draft_logits) {
            host_hidden_normed.resize(static_cast<size_t>(cfg.hidden_size));
            HF_CUDA_CHECK(cudaMemcpyAsync(host_hidden_normed.data(), d_hidden_normed,
                                          host_hidden_normed.size() * sizeof(float),
                                          cudaMemcpyDeviceToHost, stream));
            host_logits = step_logits;
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        return out;
    }
};

NemoChonkMtpDraft::NemoChonkMtpDraft() : impl_(std::make_unique<Impl>()) {}
NemoChonkMtpDraft::~NemoChonkMtpDraft() = default;
NemoChonkMtpDraft::NemoChonkMtpDraft(NemoChonkMtpDraft&&) noexcept = default;
NemoChonkMtpDraft& NemoChonkMtpDraft::operator=(NemoChonkMtpDraft&&) noexcept = default;

void NemoChonkMtpDraft::load(const std::string& model_path, const NemoChonkMtpDraftOptions& options) {
    impl_->load_impl(model_path, nullptr, nullptr, options);
}

void NemoChonkMtpDraft::load_shared(const std::string& model_path, const GgufLoader& trunk_loader,
                                    const NemoChonkMtpDraftOptions& options) {
    impl_->load_impl(model_path, &trunk_loader, nullptr, options);
}

void NemoChonkMtpDraft::load_shared_device(const std::string& model_path,
                                           const NemoChonkMtpSharedEmbedding& trunk_embd,
                                           const NemoChonkMtpDraftOptions& options) {
    impl_->load_impl(model_path, nullptr, &trunk_embd, options);
}

void NemoChonkMtpDraft::reset() { impl_->reset(); }

void NemoChonkMtpDraft::rewind_to(int64_t new_pos) { impl_->rewind_to(new_pos); }

void NemoChonkMtpDraft::ingest_trunk_states(
    const std::vector<int64_t>& tokens,
    const std::vector<std::vector<float>>& previous_trunk_hidden, int m) {
    if (!impl_->loaded) throw std::runtime_error("MTP draft is not loaded");
    if (m < 0 || static_cast<size_t>(m) > tokens.size() ||
        static_cast<size_t>(m) > previous_trunk_hidden.size())
        throw std::invalid_argument("MTP trunk ingest shape mismatch");
    if (m == 0) return;
    const size_t H = static_cast<size_t>(impl_->cfg.hidden_size);
    for (int i = 0; i < m; ++i) {
        if (previous_trunk_hidden[i].size() != H)
            throw std::invalid_argument("MTP trunk hidden shape mismatch");
        HF_CUDA_CHECK(cudaMemcpyAsync(impl_->d_prev_h, previous_trunk_hidden[i].data(),
                                      H * sizeof(float), cudaMemcpyHostToDevice, impl_->stream));
        if (i + 1 < m) {
            impl_->ingest_kv_only_gpu(tokens[i], impl_->d_prev_h);
        } else {
            impl_->forward_one_gpu(tokens[i], impl_->d_prev_h, /*compute_logits=*/false);
        }
    }
    impl_->host_hidden_normed.resize(H);
    HF_CUDA_CHECK(cudaMemcpyAsync(impl_->host_hidden_normed.data(), impl_->d_hidden_normed,
                                  H * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
}

void NemoChonkMtpDraft::ingest_trunk_kv_only(
    const std::vector<int64_t>& tokens,
    const std::vector<std::vector<float>>& previous_trunk_hidden, int m) {
    if (!impl_->loaded) throw std::runtime_error("MTP draft is not loaded");
    if (m < 0 || static_cast<size_t>(m) > tokens.size() ||
        static_cast<size_t>(m) > previous_trunk_hidden.size())
        throw std::invalid_argument("MTP trunk ingest shape mismatch");
    if (m == 0) return;
    const size_t H = static_cast<size_t>(impl_->cfg.hidden_size);
    for (int i = 0; i < m; ++i) {
        if (previous_trunk_hidden[i].size() != H)
            throw std::invalid_argument("MTP trunk hidden shape mismatch");
        HF_CUDA_CHECK(cudaMemcpyAsync(impl_->d_prev_h, previous_trunk_hidden[i].data(),
                                      H * sizeof(float), cudaMemcpyHostToDevice, impl_->stream));
        impl_->ingest_kv_only_gpu(tokens[i], impl_->d_prev_h);
    }
    // Wait only if host memory might be freed immediately after return (unpinned H2D).
    HF_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
}

void NemoChonkMtpDraft::ingest_trunk_states_device(
    const std::vector<int64_t>& tokens, const float* d_prev_trunk_hidden, int m) {
    if (!impl_->loaded) throw std::runtime_error("MTP draft is not loaded");
    if (m < 0 || static_cast<size_t>(m) > tokens.size() || (m > 0 && !d_prev_trunk_hidden))
        throw std::invalid_argument("MTP device trunk ingest shape mismatch");
    if (m == 0) return;
    const size_t H = static_cast<size_t>(impl_->cfg.hidden_size);
    for (int i = 0; i < m; ++i) {
        const float* h_ptr = d_prev_trunk_hidden + static_cast<size_t>(i) * H;
        if (i + 1 < m) {
            impl_->ingest_kv_only_gpu(tokens[i], h_ptr);
        } else {
            impl_->forward_one_gpu(tokens[i], h_ptr, /*compute_logits=*/false);
        }
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
}

std::vector<float> NemoChonkMtpDraft::forward_token(
    int64_t token, const std::vector<float>& trunk_hidden_normed) {
    return impl_->forward_host(token, trunk_hidden_normed);
}

std::vector<int64_t> NemoChonkMtpDraft::propose_tokens(
    int64_t pending_token, const std::vector<float>& trunk_hidden_normed,
    int max_draft, std::vector<float>* draft_logits) {
    if (!impl_->loaded) throw std::runtime_error("MTP draft is not loaded");
    if (static_cast<int>(trunk_hidden_normed.size()) != impl_->cfg.hidden_size)
        throw std::invalid_argument("MTP trunk hidden state shape mismatch");
    if (max_draft <= 0) return {};
    HF_CUDA_CHECK(cudaMemcpyAsync(impl_->d_prev_h, trunk_hidden_normed.data(),
                                  trunk_hidden_normed.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, impl_->stream));
    return impl_->propose_device(pending_token, impl_->d_prev_h, max_draft, draft_logits);
}

std::vector<int64_t> NemoChonkMtpDraft::propose_tokens_device(
    int64_t pending_token, const float* d_trunk_hidden_normed,
    int max_draft, std::vector<float>* draft_logits) {
    if (!impl_->loaded) throw std::runtime_error("MTP draft is not loaded");
    if (!d_trunk_hidden_normed)
        throw std::invalid_argument("MTP device trunk hidden pointer is null");
    return impl_->propose_device(pending_token, d_trunk_hidden_normed, max_draft, draft_logits);
}

const std::vector<float>& NemoChonkMtpDraft::last_hidden_normed() const {
    return impl_->host_hidden_normed;
}

int64_t NemoChonkMtpDraft::sequence_length() const { return impl_->past_len; }

int64_t NemoChonkMtpDraft::max_seq_len() const { return impl_->max_seq; }

size_t NemoChonkMtpDraft::vram_bytes() const { return impl_->arena.used(); }

bool NemoChonkMtpDraft::uses_shared_embedding() const { return impl_->shared_embed; }

NemoChonkMtpDraftSnapshot NemoChonkMtpDraft::snapshot() const {
    if (!impl_ || !impl_->loaded) throw std::runtime_error("MTP draft is not loaded");
    NemoChonkMtpDraftSnapshot s;
    s.seq_len = impl_->past_len;
    s.hidden_normed = impl_->host_hidden_normed;
    s.logits = impl_->host_logits;
    return s;
}

void NemoChonkMtpDraft::restore(const NemoChonkMtpDraftSnapshot& state) {
    if (!impl_ || !impl_->loaded) throw std::runtime_error("MTP draft is not loaded");
    if (state.seq_len < 0 || state.seq_len > impl_->max_seq)
        throw std::invalid_argument("invalid MTP draft snapshot seq_len");
    impl_->past_len = state.seq_len;
    impl_->host_hidden_normed = state.hidden_normed;
    impl_->host_logits = state.logits;
    if (state.hidden_normed.size() == static_cast<size_t>(impl_->cfg.hidden_size)) {
        HF_CUDA_CHECK(cudaMemcpyAsync(impl_->d_hidden_normed, state.hidden_normed.data(),
                                      state.hidden_normed.size() * sizeof(float),
                                      cudaMemcpyHostToDevice, impl_->stream));
    }
}

bool NemoChonkMtpDraft::export_kv_state(std::vector<uint8_t>& blob) const {
    if (!impl_ || !impl_->loaded) return false;
    const size_t seq = static_cast<size_t>(std::max<int64_t>(impl_->past_len, 0));
    const size_t kv_bytes = seq * static_cast<size_t>(impl_->cfg.attention_key_length) * sizeof(__half);
    const size_t idx_bytes = seq * static_cast<size_t>(impl_->cfg.indexer_key_length) * sizeof(__half);
    const size_t total = sizeof(uint64_t) * 2 + 2 * kv_bytes + idx_bytes;
    blob.resize(total);
    uint8_t* ptr = blob.data();
    const uint64_t hdr[2] = {0x4E434D54504B5631ULL, static_cast<uint64_t>(seq)};
    std::memcpy(ptr, hdr, sizeof(hdr));
    ptr += sizeof(hdr);
    if (seq > 0) {
        HF_CUDA_CHECK(cudaMemcpyAsync(ptr, impl_->d_kv_k, kv_bytes, cudaMemcpyDeviceToHost, impl_->stream));
        ptr += kv_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(ptr, impl_->d_kv_v, kv_bytes, cudaMemcpyDeviceToHost, impl_->stream));
        ptr += kv_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(ptr, impl_->d_idx_k_cache, idx_bytes, cudaMemcpyDeviceToHost, impl_->stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
    }
    return true;
}

bool NemoChonkMtpDraft::import_kv_state(const std::vector<uint8_t>& blob, int64_t expected_seq) {
    if (!impl_ || !impl_->loaded) return false;
    if (expected_seq < 0 || expected_seq > impl_->max_seq) return false;
    if (blob.size() < sizeof(uint64_t) * 2) return false;
    uint64_t hdr[2];
    std::memcpy(hdr, blob.data(), sizeof(hdr));
    if (hdr[0] != 0x4E434D54504B5631ULL || static_cast<int64_t>(hdr[1]) != expected_seq) return false;
    const size_t seq = static_cast<size_t>(expected_seq);
    const size_t kv_bytes = seq * static_cast<size_t>(impl_->cfg.attention_key_length) * sizeof(__half);
    const size_t idx_bytes = seq * static_cast<size_t>(impl_->cfg.indexer_key_length) * sizeof(__half);
    const size_t total = sizeof(uint64_t) * 2 + 2 * kv_bytes + idx_bytes;
    if (blob.size() != total) return false;
    const uint8_t* ptr = blob.data() + sizeof(hdr);
    if (seq > 0) {
        HF_CUDA_CHECK(cudaMemcpyAsync(impl_->d_kv_k, ptr, kv_bytes, cudaMemcpyHostToDevice, impl_->stream));
        ptr += kv_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(impl_->d_kv_v, ptr, kv_bytes, cudaMemcpyHostToDevice, impl_->stream));
        ptr += kv_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(impl_->d_idx_k_cache, ptr, idx_bytes, cudaMemcpyHostToDevice, impl_->stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
    }
    impl_->past_len = expected_seq;
    impl_->host_hidden_normed.clear();
    impl_->host_logits.clear();
    return true;
}

}  // namespace hf
