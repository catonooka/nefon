#include "inkling2_engine.hpp"
#include "inkling2_kernels.cuh"
#include "inkling2_moe.cuh"
#include "kernel_contract.cuh"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace hf {
namespace inkling2 {

namespace {

#define HF_CUBLAS_CHECK(call)                                                     \
    do {                                                                          \
        cublasStatus_t _st = (call);                                              \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                       \
            throw std::runtime_error(std::string("cuBLAS/hipBLAS error at ") +    \
                                     __FILE__ + ":" + std::to_string(__LINE__) +  \
                                     " status=" + std::to_string(int(_st)));      \
        }                                                                         \
    } while (0)

__global__ void embed_lookup_bf16_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ embed_table,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int hidden_size,
    int vocab_size)
{
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= num_tokens || i >= hidden_size) return;
    int32_t tid = token_ids[t];
    if (tid < 0 || tid >= vocab_size) tid = 0;
    out[(size_t)t * hidden_size + i] = embed_table[(size_t)tid * hidden_size + i];
}

} // namespace

Inkling2Engine::~Inkling2Engine() {
    release();
}

void Inkling2Engine::release() {
    for (int k = 0; k <= MAX_VERIFY_K; ++k) {
        if (verify_graph_execs_[k]) {
            (void)cudaGraphExecDestroy(verify_graph_execs_[k]);
            verify_graph_execs_[k] = nullptr;
        }
        if (verify_graphs_[k]) {
            (void)cudaGraphDestroy(verify_graphs_[k]);
            verify_graphs_[k] = nullptr;
        }
    }
    if (decode_graph_exec_) {
        (void)cudaGraphExecDestroy(decode_graph_exec_);
        decode_graph_exec_ = nullptr;
    }
    if (decode_graph_) {
        (void)cudaGraphDestroy(decode_graph_);
        decode_graph_ = nullptr;
    }
    if (cublas_) {
        cublasDestroy(cublas_);
        cublas_ = nullptr;
    }
    if (stream_) {
        (void)cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    logical_states_.clear();
    schedule_.clear();
    arena_.release();
    cur_pos_ = 0;
}

void Inkling2Engine::init(const std::string& model_dir, const Inkling2EngineOptions& opts) {
    release();
    opts_ = opts;

    HF_CUDA_CHECK(cudaSetDevice(opts_.device_id));
    HF_CUDA_CHECK(cudaStreamCreate(&stream_));
    HF_CUBLAS_CHECK(cublasCreate(&cublas_));
    HF_CUBLAS_CHECK(cublasSetStream(cublas_, stream_));

    arena_.init(opts_.device_id, opts_.vram_budget_bytes);
    weights_.load(model_dir, arena_, stream_);

    const auto& cfg = weights_.cfg;
    schedule_ = cfg.build_schedule();

    const int H = cfg.hidden_size;
    const int H_q = cfg.num_attention_heads;
    const int H_kv = cfg.num_key_value_heads;
    const int D = cfg.head_dim;
    const int T = opts_.max_chunk_tokens;

    // Allocate per-logical-layer KV caches and conv states (48 logical layers)
    if (opts_.kvarn_mode == kvarn::KVarNMode::OFF) {
        if (const char* env_kv = std::getenv("NEFON_KV_CACHE"); env_kv && env_kv[0]) {
            kvarn::KVarNMode parsed = kvarn::KVarNMode::OFF;
            if (kvarn::parse_kvarn_mode(env_kv, parsed)) {
                opts_.kvarn_mode = parsed;
            }
        }
    }
    if (const char* env_bf16_kv = std::getenv("NEFON_INK2_BF16_KV"); env_bf16_kv && env_bf16_kv[0] == '1') {
        opts_.int8_global_kv = false;
        opts_.kvarn_mode = kvarn::KVarNMode::OFF;
    }
    sparse_global_kv_ = true;
    if (const char* env_sp = std::getenv("NEFON_INK2_SPARSE_KV"); env_sp && env_sp[0] == '0') {
        sparse_global_kv_ = false;
    }
    const bool use_kvarn_global = (opts_.kvarn_mode != kvarn::KVarNMode::OFF) && (D == 128);
    const int kvarn_v_bits = (opts_.kvarn_mode == kvarn::KVarNMode::K4V2) ? 2 : 4;
    const kvarn::KVarNTileLayout kvarn_layout = kvarn::KVarNTileLayout::make(128, 4, kvarn_v_bits);
    if (use_kvarn_global) {
        kvarn_max_batch_tiles_ = std::max(1, (T + 127) / 128);
        d_kvarn_rot_scratch_ = arena_.alloc_typed<float>(
            (size_t)kvarn_max_batch_tiles_ * H_kv * kvarn::KVARN_GROUP * D, "kvarn_rot_scratch");
    }
    logical_states_.resize(schedule_.size());
    for (size_t idx = 0; idx < schedule_.size(); ++idx) {
        const auto& sl = schedule_[idx];
        auto& st = logical_states_[idx];
        st.physical_idx = sl.phys_layer;
        st.is_global    = !sl.is_local;
        st.use_kvarn_kv = st.is_global && use_kvarn_global;
        st.use_int8_kv  = st.is_global && !st.use_kvarn_kv && opts_.int8_global_kv && (D == 128);
        st.cache_slots  = st.is_global ? opts_.max_seq_len : cfg.sliding_window_size;

        const size_t kv_elems = (size_t)st.cache_slots * H_kv * D;
        if (st.use_kvarn_kv) {
            st.kvarn_num_tiles  = (st.cache_slots + kvarn::KVARN_GROUP - 1) / kvarn::KVARN_GROUP;
            st.kvarn_tile_bytes = kvarn_layout.tile_bytes;
            const size_t tile_pool_bytes = (size_t)st.kvarn_num_tiles * H_kv * st.kvarn_tile_bytes;
            const size_t buf128_elems    = (size_t)kvarn::KVARN_GROUP * H_kv * D;
            const size_t buf256_elems    = (size_t)(2 * kvarn::KVARN_GROUP) * H_kv * D;
            st.kvarn_tiles  = arena_.alloc_typed<uint8_t>(tile_pool_bytes, "kv_global_kvarn");
            st.k_kvarn_sink = arena_.alloc_typed<__nv_bfloat16>(buf128_elems, "kv_kvarn_sink_k");
            st.v_kvarn_sink = arena_.alloc_typed<__nv_bfloat16>(buf128_elems, "kv_kvarn_sink_v");
            st.k_kvarn_tail = arena_.alloc_typed<__nv_bfloat16>(buf256_elems, "kv_kvarn_tail_k");
            st.v_kvarn_tail = arena_.alloc_typed<__nv_bfloat16>(buf256_elems, "kv_kvarn_tail_v");
        } else if (st.use_int8_kv) {
            const size_t sc_elems = (size_t)st.cache_slots * H_kv * 4;
            st.k_cache_i8 = arena_.alloc_typed<int8_t>(kv_elems, "kv_global_k_i8");
            st.v_cache_i8 = arena_.alloc_typed<int8_t>(kv_elems, "kv_global_v_i8");
            st.k_scale    = arena_.alloc_typed<__nv_bfloat16>(sc_elems, "kv_global_k_sc");
            st.v_scale    = arena_.alloc_typed<__nv_bfloat16>(sc_elems, "kv_global_v_sc");
            if (sparse_global_kv_) {
                const size_t max_blks = size_t((st.cache_slots + 63) / 64);
                st.k_blk_min = arena_.alloc_typed<__nv_bfloat16>(max_blks * H_kv * D, "kv_global_k_min");
                st.k_blk_max = arena_.alloc_typed<__nv_bfloat16>(max_blks * H_kv * D, "kv_global_k_max");
            }
        } else {
            st.k_cache = arena_.alloc_typed<__nv_bfloat16>(kv_elems, st.is_global ? "kv_global_k" : "kv_swa_k");
            st.v_cache = arena_.alloc_typed<__nv_bfloat16>(kv_elems, st.is_global ? "kv_global_v" : "kv_swa_v");
        }
        st.k_conv_state    = arena_.alloc_typed<float>((size_t)H_kv * D * 3, "k_conv_state");
        st.v_conv_state    = arena_.alloc_typed<float>((size_t)H_kv * D * 3, "v_conv_state");
        st.attn_conv_state = arena_.alloc_typed<float>((size_t)H * 3, "attn_conv_state");
        st.mlp_conv_state  = arena_.alloc_typed<float>((size_t)H * 3, "mlp_conv_state");
        st.k_conv_pre      = arena_.alloc_typed<float>((size_t)H_kv * D * 3, "k_conv_pre");
        st.v_conv_pre      = arena_.alloc_typed<float>((size_t)H_kv * D * 3, "v_conv_pre");
        st.attn_conv_pre   = arena_.alloc_typed<float>((size_t)H * 3, "attn_conv_pre");
        st.mlp_conv_pre    = arena_.alloc_typed<float>((size_t)H * 3, "mlp_conv_pre");
        st.k_conv_hist     = arena_.alloc_typed<float>((size_t)MAX_VERIFY_K * H_kv * D, "k_conv_hist");
        st.v_conv_hist     = arena_.alloc_typed<float>((size_t)MAX_VERIFY_K * H_kv * D, "v_conv_hist");
        st.attn_conv_hist  = arena_.alloc_typed<float>((size_t)MAX_VERIFY_K * H, "attn_conv_hist");
        st.mlp_conv_hist   = arena_.alloc_typed<float>((size_t)MAX_VERIFY_K * H, "mlp_conv_hist");
    }

    // Allocate scratch buffers for max_chunk_tokens
    d_token_ids_      = arena_.alloc_typed<int32_t>(T, "token_ids");
    d_cur_pos_        = arena_.alloc_typed<int32_t>(1, "cur_pos");
    d_hidden_         = arena_.alloc_typed<float>((size_t)T * H, "hidden");
    d_block_states_   = arena_.alloc_typed<__nv_bfloat16>((size_t)MAX_BLOCKS * T * H, "block_states");
    d_pre_loop_hidden_= arena_.alloc_typed<float>((size_t)T * H, "pre_loop_hidden");
    d_pre_loop_blocks_= arena_.alloc_typed<__nv_bfloat16>((size_t)MAX_BLOCKS * T * H, "pre_loop_blocks");
    d_prev_pass_hidden_= arena_.alloc_typed<float>((size_t)T * H, "prev_pass_hidden");
    d_prev_pass_blocks_= arena_.alloc_typed<__nv_bfloat16>((size_t)MAX_BLOCKS * T * H, "prev_pass_blocks");
    d_messages_       = arena_.alloc_typed<__nv_bfloat16>((size_t)4 * T * H, "messages");
    d_attn_in_        = arena_.alloc_typed<float>((size_t)3 * T * H, "attn_in");
    d_mlp_in_         = arena_.alloc_typed<float>((size_t)T * H, "mlp_in");
    d_residual_       = arena_.alloc_typed<float>((size_t)T * H, "residual");
    d_block_res_      = arena_.alloc_typed<float>((size_t)T * H, "block_res");

    d_norm_q_    = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H, "norm_q");
    d_norm_k_    = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H, "norm_k");
    d_norm_v_    = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H, "norm_v");
    d_q_         = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H_q * D, "q");
    d_k_         = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H_kv * D, "k");
    d_v_         = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H_kv * D, "v");
    d_k_conv_    = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H_kv * D, "k_conv");
    d_v_conv_    = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H_kv * D, "v_conv");
    d_dyn_w_     = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H_kv * 4, "dyn_w");
    d_rel_st_    = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H_q * cfg.d_rel, "rel_st");
    d_rel_log_   = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H_q * cfg.rel_extent, "rel_log");
    d_sinks_     = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H_q, "sinks");
    d_attn_out_      = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H_q * D, "attn_out");
    d_attn_split_    = arena_.alloc_typed<float>((size_t)MAX_VERIFY_K * H_q * 8 * 130, "attn_split");
    d_sparse_blocks_ = arena_.alloc_typed<int32_t>((size_t)H_kv * 128, "sparse_blocks");
    d_kv_logit_bias_ = arena_.alloc_typed<float>((size_t)opts_.max_seq_len, "kv_logit_bias");
    d_gate_out_  = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H_q * D, "gate_out");
    d_proj_bf16_ = arena_.alloc_typed<__nv_bfloat16>((size_t)T * H, "proj_bf16");
    d_sconv_bf16_= arena_.alloc_typed<__nv_bfloat16>((size_t)T * H, "sconv_bf16");

    d_mg_concat_ = arena_.alloc_typed<__nv_bfloat16>((size_t)T * 2 * H, "mg_concat");
    d_mg_z_      = arena_.alloc_typed<float>((size_t)T * cfg.gate_rank, "mg_z");
    d_mg_sq_     = arena_.alloc_typed<float>((size_t)T, "mg_sq");
    d_mg_forget_ = arena_.alloc_typed<float>((size_t)T * H, "mg_forget");
    d_mg_gain_   = arena_.alloc_typed<float>((size_t)T * H, "mg_gain");

    d_router_x_      = arena_.alloc_typed<float>((size_t)T * H, "router_x");
    d_router_logits_ = arena_.alloc_typed<float>((size_t)T * cfg.n_routed_experts, "router_logits");
    d_topk_idx_      = arena_.alloc_typed<int32_t>((size_t)T * cfg.num_experts_per_tok, "topk_idx");
    d_topk_w_        = arena_.alloc_typed<float>((size_t)T * cfg.num_experts_per_tok, "topk_w");
    d_moe_inter_     = arena_.alloc_typed<__nv_bfloat16>((size_t)T * cfg.num_experts_per_tok * cfg.intermediate_size, "moe_inter");
    moe_scratch_.expert_counts  = arena_.alloc_typed<int32_t>((size_t)cfg.n_routed_experts, "moe_exp_cnt");
    moe_scratch_.expert_offsets = arena_.alloc_typed<int32_t>((size_t)cfg.n_routed_experts + 1, "moe_exp_off");
    moe_scratch_.sorted_pairs   = arena_.alloc_typed<int32_t>((size_t)T * cfg.num_experts_per_tok, "moe_sorted");
    moe_scratch_.out_f32        = arena_.alloc_typed<float>((size_t)T * H, "moe_out_f32");
    moe_scratch_.w2_partial     = arena_.alloc_typed<__nv_bfloat16>((size_t)T * cfg.num_experts_per_tok * H, "moe_w2_partial");

    const int logits_stride = std::max(cfg.unpadded_vocab_size, weights_.unembed_exl3.out_features);
    d_logits_ = arena_.alloc_typed<float>((size_t)MAX_VERIFY_K * logits_stride, "logits");
    if (weights_.has_exl3_linears()) {
        const size_t max_dim = static_cast<size_t>(std::max(H, H_q * D));
        d_exl3_scratch_ = arena_.alloc(64ULL << 20, "exl3_scratch");
        d_exl3_x_f16_   = arena_.alloc_typed<half>((size_t)T * max_dim, "exl3_x_f16");
        d_exl3_y_f16_   = arena_.alloc_typed<half>((size_t)T * max_dim, "exl3_y_f16");
    }
    for (int ti = 0; ti < 4; ++ti) {
        d_taps_[ti] = arena_.alloc_typed<float>((size_t)T * H, "dspark_tap");
    }

    // Allocate 2 compact prefix snapshots (SWA-512 rings + 48x4 ShortConv states, ~18.9 MiB each)
    {
        const size_t kv_conv_bytes = (size_t)H_kv * D * 3 * sizeof(float);
        const size_t h_conv_bytes  = (size_t)H * 3 * sizeof(float);
        size_t snap_bytes = 0;
        for (const auto& st : logical_states_) {
            if (!st.is_global) {
                snap_bytes += 2 * (size_t)st.cache_slots * H_kv * D * sizeof(__nv_bfloat16);
            } else if (st.use_kvarn_kv) {
                snap_bytes += 2 * (size_t)(2 * kvarn::KVARN_GROUP) * H_kv * D * sizeof(__nv_bfloat16);
            }
            snap_bytes += 2 * kv_conv_bytes + 2 * h_conv_bytes;
        }
        for (int s = 0; s < NUM_PREFIX_SNAPS; ++s) {
            prefix_snaps_[s].buf   = arena_.alloc_typed<uint8_t>(snap_bytes, "prefix_snap");
            prefix_snaps_[s].bytes = snap_bytes;
            prefix_snaps_[s].pos   = -1;
        }
    }

    // Do not freeze arena yet if a drafter (e.g. DSpark) may allocate from it;
    // Inkling2Engine itself performs zero allocations after init().
    reset_cache();

    const char* kv_label = use_kvarn_global
        ? kvarn::kvarn_mode_name(opts_.kvarn_mode)
        : (opts_.int8_global_kv ? "INT8" : "BF16");
    std::printf("[Inkling2Engine] Ready. Total arena used: %.2f GiB / %.2f GiB (max_seq=%d, chunk=%d, global_kv=%s)\n",
                double(arena_.used()) / (1024.0 * 1024.0 * 1024.0),
                double(arena_.capacity()) / (1024.0 * 1024.0 * 1024.0),
                opts_.max_seq_len, opts_.max_chunk_tokens,
                kv_label);
}

void Inkling2Engine::reset_cache() {
    const auto& cfg = weights_.cfg;
    const size_t kv_conv_bytes = (size_t)cfg.num_key_value_heads * cfg.head_dim * 3 * sizeof(float);
    const size_t h_conv_bytes  = (size_t)cfg.hidden_size * 3 * sizeof(float);
    for (auto& st : logical_states_) {
        HF_CUDA_CHECK(cudaMemsetAsync(st.k_conv_state, 0, kv_conv_bytes, stream_));
        HF_CUDA_CHECK(cudaMemsetAsync(st.v_conv_state, 0, kv_conv_bytes, stream_));
        HF_CUDA_CHECK(cudaMemsetAsync(st.attn_conv_state, 0, h_conv_bytes, stream_));
        HF_CUDA_CHECK(cudaMemsetAsync(st.mlp_conv_state, 0, h_conv_bytes, stream_));
    }
    HF_CUDA_CHECK(cudaMemsetAsync(d_kv_logit_bias_, 0, (size_t)opts_.max_seq_len * sizeof(float), stream_));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
    cur_pos_ = 0;
}

void Inkling2Engine::save_prefix_snapshot(int slot) {
    if (slot < 0 || slot >= NUM_PREFIX_SNAPS || !prefix_snaps_[slot].buf) return;
    const auto& cfg = weights_.cfg;
    const size_t kv_conv_bytes = (size_t)cfg.num_key_value_heads * cfg.head_dim * 3 * sizeof(float);
    const size_t h_conv_bytes  = (size_t)cfg.hidden_size * 3 * sizeof(float);
    uint8_t* dst = prefix_snaps_[slot].buf;
    for (const auto& st : logical_states_) {
        if (!st.is_global) {
            const size_t ring_bytes = (size_t)st.cache_slots * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16);
            HF_CUDA_CHECK(cudaMemcpyAsync(dst, st.k_cache, ring_bytes, cudaMemcpyDeviceToDevice, stream_));
            dst += ring_bytes;
            HF_CUDA_CHECK(cudaMemcpyAsync(dst, st.v_cache, ring_bytes, cudaMemcpyDeviceToDevice, stream_));
            dst += ring_bytes;
        } else if (st.use_kvarn_kv) {
            const size_t tail_bytes = (size_t)(2 * kvarn::KVARN_GROUP) * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16);
            HF_CUDA_CHECK(cudaMemcpyAsync(dst, st.k_kvarn_tail, tail_bytes, cudaMemcpyDeviceToDevice, stream_));
            dst += tail_bytes;
            HF_CUDA_CHECK(cudaMemcpyAsync(dst, st.v_kvarn_tail, tail_bytes, cudaMemcpyDeviceToDevice, stream_));
            dst += tail_bytes;
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(dst, st.k_conv_state, kv_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        dst += kv_conv_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(dst, st.v_conv_state, kv_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        dst += kv_conv_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(dst, st.attn_conv_state, h_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        dst += h_conv_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(dst, st.mlp_conv_state, h_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        dst += h_conv_bytes;
    }
    prefix_snaps_[slot].pos = cur_pos_;
}

void Inkling2Engine::restore_prefix_snapshot(int slot) {
    if (slot < 0 || slot >= NUM_PREFIX_SNAPS || !prefix_snaps_[slot].buf || prefix_snaps_[slot].pos < 0) return;
    const auto& cfg = weights_.cfg;
    const size_t kv_conv_bytes = (size_t)cfg.num_key_value_heads * cfg.head_dim * 3 * sizeof(float);
    const size_t h_conv_bytes  = (size_t)cfg.hidden_size * 3 * sizeof(float);
    const uint8_t* src = prefix_snaps_[slot].buf;
    for (auto& st : logical_states_) {
        if (!st.is_global) {
            const size_t ring_bytes = (size_t)st.cache_slots * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16);
            HF_CUDA_CHECK(cudaMemcpyAsync(st.k_cache, src, ring_bytes, cudaMemcpyDeviceToDevice, stream_));
            src += ring_bytes;
            HF_CUDA_CHECK(cudaMemcpyAsync(st.v_cache, src, ring_bytes, cudaMemcpyDeviceToDevice, stream_));
            src += ring_bytes;
        } else if (st.use_kvarn_kv) {
            const size_t tail_bytes = (size_t)(2 * kvarn::KVARN_GROUP) * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16);
            HF_CUDA_CHECK(cudaMemcpyAsync(st.k_kvarn_tail, src, tail_bytes, cudaMemcpyDeviceToDevice, stream_));
            src += tail_bytes;
            HF_CUDA_CHECK(cudaMemcpyAsync(st.v_kvarn_tail, src, tail_bytes, cudaMemcpyDeviceToDevice, stream_));
            src += tail_bytes;
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(st.k_conv_state, src, kv_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        src += kv_conv_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(st.v_conv_state, src, kv_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        src += kv_conv_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(st.attn_conv_state, src, h_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        src += h_conv_bytes;
        HF_CUDA_CHECK(cudaMemcpyAsync(st.mlp_conv_state, src, h_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        src += h_conv_bytes;
    }
    cur_pos_ = prefix_snaps_[slot].pos;
    if (cur_pos_ < opts_.max_seq_len) {
        HF_CUDA_CHECK(cudaMemsetAsync(
            d_kv_logit_bias_ + cur_pos_, 0,
            (size_t)(opts_.max_seq_len - cur_pos_) * sizeof(float), stream_));
    }
}

namespace {
struct Ink2SessionHeader {
    char magic[8];
    uint32_t version;
    int32_t cur_pos;
    uint32_t num_logical;
    uint32_t int8_global_kv;
    uint64_t cached_len;
    int32_t snap_pos[Inkling2Engine::NUM_PREFIX_SNAPS];
    uint64_t snap_tok_len[Inkling2Engine::NUM_PREFIX_SNAPS];
    uint64_t snap_bytes[Inkling2Engine::NUM_PREFIX_SNAPS];
};
} // namespace

bool Inkling2Engine::save_session(
    const std::string& path,
    const std::vector<int32_t>& cached_tokens,
    const std::vector<int32_t> snap_tokens[NUM_PREFIX_SNAPS])
{
    if (path.empty() || cur_pos_ <= 0) return false;
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::error_code ec;
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);

    const std::string tmp_path = path + ".tmp";
    std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
    if (!f.is_open()) return false;

    Ink2SessionHeader hdr{};
    std::memcpy(hdr.magic, "INK2SESS", 8);
    hdr.version = 1;
    hdr.cur_pos = cur_pos_;
    hdr.num_logical = uint32_t(logical_states_.size());
    hdr.int8_global_kv = (opts_.kvarn_mode == kvarn::KVarNMode::K4V2) ? 2u
                       : (opts_.kvarn_mode == kvarn::KVarNMode::K4V4) ? 3u
                       : (opts_.int8_global_kv ? 1u : 0u);
    hdr.cached_len = cached_tokens.size();
    for (int s = 0; s < NUM_PREFIX_SNAPS; ++s) {
        hdr.snap_pos[s] = prefix_snaps_[s].pos;
        hdr.snap_tok_len[s] = snap_tokens[s].size();
        hdr.snap_bytes[s] = (prefix_snaps_[s].pos >= 0 && prefix_snaps_[s].buf) ? prefix_snaps_[s].bytes : 0;
    }
    f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    if (!cached_tokens.empty()) {
        f.write(reinterpret_cast<const char*>(cached_tokens.data()), std::streamsize(cached_tokens.size() * sizeof(int32_t)));
    }
    for (int s = 0; s < NUM_PREFIX_SNAPS; ++s) {
        if (!snap_tokens[s].empty()) {
            f.write(reinterpret_cast<const char*>(snap_tokens[s].data()), std::streamsize(snap_tokens[s].size() * sizeof(int32_t)));
        }
    }

    std::vector<uint8_t> hbuf;
    auto write_dev = [&](const void* d_ptr, size_t bytes) -> bool {
        if (bytes == 0) return true;
        hbuf.resize(bytes);
        HF_CUDA_CHECK(cudaMemcpy(hbuf.data(), d_ptr, bytes, cudaMemcpyDeviceToHost));
        f.write(reinterpret_cast<const char*>(hbuf.data()), std::streamsize(bytes));
        return bool(f);
    };

    if (!write_dev(d_kv_logit_bias_, size_t(cur_pos_) * sizeof(float))) return false;

    const auto& cfg = weights_.cfg;
    const size_t kv_conv_bytes = (size_t)cfg.num_key_value_heads * cfg.head_dim * 3 * sizeof(float);
    const size_t h_conv_bytes  = (size_t)cfg.hidden_size * 3 * sizeof(float);

    for (const auto& st : logical_states_) {
        if (st.is_global) {
            const size_t kv_elems = (size_t)cur_pos_ * cfg.num_key_value_heads * cfg.head_dim;
            if (st.use_kvarn_kv) {
                const int num_tiles = cur_pos_ >> 7;
                const size_t tile_bytes = (size_t)num_tiles * cfg.num_key_value_heads * st.kvarn_tile_bytes;
                const size_t buf128_bytes = (size_t)kvarn::KVARN_GROUP * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16);
                const size_t buf256_bytes = 2 * buf128_bytes;
                if (!write_dev(st.kvarn_tiles, tile_bytes) ||
                    !write_dev(st.k_kvarn_sink, buf128_bytes) || !write_dev(st.v_kvarn_sink, buf128_bytes) ||
                    !write_dev(st.k_kvarn_tail, buf256_bytes) || !write_dev(st.v_kvarn_tail, buf256_bytes)) return false;
            } else if (st.use_int8_kv) {
                const size_t sc_bytes = (size_t)cur_pos_ * cfg.num_key_value_heads * 4 * sizeof(__nv_bfloat16);
                if (!write_dev(st.k_cache_i8, kv_elems) || !write_dev(st.v_cache_i8, kv_elems) ||
                    !write_dev(st.k_scale, sc_bytes)    || !write_dev(st.v_scale, sc_bytes)) return false;
            } else {
                const size_t bytes = kv_elems * sizeof(__nv_bfloat16);
                if (!write_dev(st.k_cache, bytes) || !write_dev(st.v_cache, bytes)) return false;
            }
        } else {
            const size_t ring_bytes = (size_t)st.cache_slots * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16);
            if (!write_dev(st.k_cache, ring_bytes) || !write_dev(st.v_cache, ring_bytes)) return false;
        }
        if (!write_dev(st.k_conv_state, kv_conv_bytes) || !write_dev(st.v_conv_state, kv_conv_bytes) ||
            !write_dev(st.attn_conv_state, h_conv_bytes) || !write_dev(st.mlp_conv_state, h_conv_bytes)) return false;
    }

    for (int s = 0; s < NUM_PREFIX_SNAPS; ++s) {
        if (hdr.snap_bytes[s] > 0) {
            if (!write_dev(prefix_snaps_[s].buf, hdr.snap_bytes[s])) return false;
        }
    }

    f.flush();
    const double mib = double(f.tellp()) / (1024.0 * 1024.0);
    f.close();
    if (!f) return false;
    std::filesystem::rename(tmp_path, path, ec);
    if (ec) return false;
    std::printf("[Inkling2Session] Saved %d tokens (%.1f MiB) to %s\n", cur_pos_, mib, path.c_str());
    return true;
}

bool Inkling2Engine::load_session(
    const std::string& path,
    std::vector<int32_t>& cached_tokens,
    std::vector<int32_t> snap_tokens[NUM_PREFIX_SNAPS])
{
    if (path.empty()) return false;
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;

    Ink2SessionHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!f || std::memcmp(hdr.magic, "INK2SESS", 8) != 0 || hdr.version != 1) return false;
    if (hdr.cur_pos <= 0 || hdr.cur_pos > opts_.max_seq_len) return false;
    if (hdr.num_logical != logical_states_.size()) return false;
    const uint32_t expected_kv_mode = (opts_.kvarn_mode == kvarn::KVarNMode::K4V2) ? 2u
                                    : (opts_.kvarn_mode == kvarn::KVarNMode::K4V4) ? 3u
                                    : (opts_.int8_global_kv ? 1u : 0u);
    if (hdr.int8_global_kv != expected_kv_mode) return false;

    std::vector<int32_t> tmp_cached(hdr.cached_len);
    if (hdr.cached_len > 0) {
        f.read(reinterpret_cast<char*>(tmp_cached.data()), std::streamsize(hdr.cached_len * sizeof(int32_t)));
    }
    std::vector<int32_t> tmp_snaps[NUM_PREFIX_SNAPS];
    for (int s = 0; s < NUM_PREFIX_SNAPS; ++s) {
        tmp_snaps[s].resize(hdr.snap_tok_len[s]);
        if (hdr.snap_tok_len[s] > 0) {
            f.read(reinterpret_cast<char*>(tmp_snaps[s].data()), std::streamsize(hdr.snap_tok_len[s] * sizeof(int32_t)));
        }
    }
    if (!f) return false;

    std::vector<uint8_t> hbuf;
    auto read_dev = [&](void* d_ptr, size_t bytes) -> bool {
        if (bytes == 0) return true;
        hbuf.resize(bytes);
        f.read(reinterpret_cast<char*>(hbuf.data()), std::streamsize(bytes));
        if (!f) return false;
        HF_CUDA_CHECK(cudaMemcpy(d_ptr, hbuf.data(), bytes, cudaMemcpyHostToDevice));
        return true;
    };

    HF_CUDA_CHECK(cudaMemset(d_kv_logit_bias_, 0, (size_t)opts_.max_seq_len * sizeof(float)));
    if (!read_dev(d_kv_logit_bias_, size_t(hdr.cur_pos) * sizeof(float))) return false;

    const auto& cfg = weights_.cfg;
    const size_t kv_conv_bytes = (size_t)cfg.num_key_value_heads * cfg.head_dim * 3 * sizeof(float);
    const size_t h_conv_bytes  = (size_t)cfg.hidden_size * 3 * sizeof(float);

    for (auto& st : logical_states_) {
        if (st.is_global) {
            const size_t kv_elems = (size_t)hdr.cur_pos * cfg.num_key_value_heads * cfg.head_dim;
            if (st.use_kvarn_kv) {
                const int num_tiles = hdr.cur_pos >> 7;
                const size_t tile_bytes = (size_t)num_tiles * cfg.num_key_value_heads * st.kvarn_tile_bytes;
                const size_t buf128_bytes = (size_t)kvarn::KVARN_GROUP * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16);
                const size_t buf256_bytes = 2 * buf128_bytes;
                if (!read_dev(st.kvarn_tiles, tile_bytes) ||
                    !read_dev(st.k_kvarn_sink, buf128_bytes) || !read_dev(st.v_kvarn_sink, buf128_bytes) ||
                    !read_dev(st.k_kvarn_tail, buf256_bytes) || !read_dev(st.v_kvarn_tail, buf256_bytes)) return false;
            } else if (st.use_int8_kv) {
                const size_t sc_bytes = (size_t)hdr.cur_pos * cfg.num_key_value_heads * 4 * sizeof(__nv_bfloat16);
                if (!read_dev(st.k_cache_i8, kv_elems) || !read_dev(st.v_cache_i8, kv_elems) ||
                    !read_dev(st.k_scale, sc_bytes)    || !read_dev(st.v_scale, sc_bytes)) return false;
                if (st.k_blk_min && st.k_blk_max && hdr.cur_pos > 0) {
                    launch_kv_update_k_minmax_int8(
                        st.k_cache_i8, st.k_scale, st.k_blk_min, st.k_blk_max,
                        int(hdr.cur_pos), 0, cfg.num_key_value_heads, st.cache_slots, stream_);
                }
            } else {
                const size_t bytes = kv_elems * sizeof(__nv_bfloat16);
                if (!read_dev(st.k_cache, bytes) || !read_dev(st.v_cache, bytes)) return false;
            }
        } else {
            const size_t ring_bytes = (size_t)st.cache_slots * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16);
            if (!read_dev(st.k_cache, ring_bytes) || !read_dev(st.v_cache, ring_bytes)) return false;
        }
        if (!read_dev(st.k_conv_state, kv_conv_bytes) || !read_dev(st.v_conv_state, kv_conv_bytes) ||
            !read_dev(st.attn_conv_state, h_conv_bytes) || !read_dev(st.mlp_conv_state, h_conv_bytes)) return false;
    }

    for (int s = 0; s < NUM_PREFIX_SNAPS; ++s) {
        if (hdr.snap_bytes[s] > 0 && hdr.snap_bytes[s] == prefix_snaps_[s].bytes && prefix_snaps_[s].buf) {
            if (!read_dev(prefix_snaps_[s].buf, hdr.snap_bytes[s])) return false;
            prefix_snaps_[s].pos = hdr.snap_pos[s];
        } else {
            prefix_snaps_[s].pos = -1;
            tmp_snaps[s].clear();
        }
    }

    cur_pos_ = hdr.cur_pos;
    cached_tokens = std::move(tmp_cached);
    for (int s = 0; s < NUM_PREFIX_SNAPS; ++s) snap_tokens[s] = std::move(tmp_snaps[s]);
    std::printf("[Inkling2Session] Resumed %d tokens (snap0=%zu, snap1=%zu) from %s\n",
                cur_pos_, snap_tokens[0].size(), snap_tokens[1].size(), path.c_str());
    return true;
}

// Row-major C[M, N] = A[M, K] @ B[N, K]^T  <=>  Col-major C^T[N, M] = B^T[K, N]^T @ A^T[K, M]
void Inkling2Engine::gemm_bf16(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
    int M, int N, int K)
{
    if (M == 1 && (K & 7) == 0) {
        launch_gemv_bf16_to_bf16(A, B, C, N, K, stream_);
        return;
    }
    if (M >= 2 && M <= 8 && (K & 7) == 0) {
        launch_gemm_small_m_bf16_to_bf16(A, B, C, M, N, K, stream_);
        return;
    }
    const float alpha = 1.0f, beta = 0.0f;
    HF_CUBLAS_CHECK(cublasGemmEx(
        cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void Inkling2Engine::gemm_bf16_or_quant(
    const __nv_bfloat16* A, const __nv_bfloat16* B_bf16, const Int8Matrix& B_i8, const Q4Matrix& B_q4,
    __nv_bfloat16* C, int M, int N, int K, const Exl3Linear* B_exl3)
{
    if (B_exl3 != nullptr && B_exl3->trellis != nullptr) {
        launch_bf16_to_f16(A, d_exl3_x_f16_, M * K, stream_);
        launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, *B_exl3, nullptr, d_exl3_y_f16_, M, stream_);
        launch_f16_to_bf16(d_exl3_y_f16_, C, M * N, stream_);
        return;
    }
    if (M >= 1 && M <= 8 && B_q4.w != nullptr && (K & 31) == 0) {
        launch_gemv_q4_to_bf16(A, B_q4.w, B_q4.scale, C, M, N, K, stream_);
        return;
    }
    if (M >= 1 && M <= 8 && B_i8.w != nullptr && (K & 15) == 0) {
        launch_gemv_int8_to_bf16(A, B_i8.w, B_i8.scale, C, M, N, K, stream_);
        return;
    }
    gemm_bf16(A, B_bf16, C, M, N, K);
}

void Inkling2Engine::project_unembed_f32(const __nv_bfloat16* x_bf16, float* logits_f32, int M) {
    const auto& cfg = weights_.cfg;
    const int H = cfg.hidden_size;
    if (weights_.unembed_exl3.trellis != nullptr) {
        launch_bf16_to_f16(x_bf16, d_exl3_x_f16_, M * H, stream_);
        launch_exl3_linear(d_exl3_x_f16_, d_exl3_scratch_, weights_.unembed_exl3, logits_f32, nullptr, M, stream_);
        if (M > 1 && weights_.unembed_exl3.out_features > cfg.unpadded_vocab_size) {
            // Compact padded EXL3 row stride (e.g. 201088) -> unpadded_vocab_size (e.g. 200058)
            for (int m = 1; m < M; ++m) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    logits_f32 + static_cast<size_t>(m) * cfg.unpadded_vocab_size,
                    logits_f32 + static_cast<size_t>(m) * weights_.unembed_exl3.out_features,
                    static_cast<size_t>(cfg.unpadded_vocab_size) * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream_));
            }
        }
    } else if (weights_.unembed_q4.w != nullptr) {
        launch_gemv_q4_to_f32(x_bf16, weights_.unembed_q4.w, weights_.unembed_q4.scale, logits_f32, M, cfg.unpadded_vocab_size, H, stream_);
    } else if (weights_.unembed_i8.w != nullptr) {
        launch_gemv_int8_to_f32(x_bf16, weights_.unembed_i8.w, weights_.unembed_i8.scale, logits_f32, M, cfg.unpadded_vocab_size, H, stream_);
    } else {
        gemm_bf16_to_f32(x_bf16, weights_.unembed, logits_f32, M, cfg.unpadded_vocab_size, H);
    }
}

// Row-major C[M, N] = A[M, K] @ B[K, N]  <=>  Col-major C^T[N, M] = B^T[N, K] @ A^T[K, M]
void Inkling2Engine::gemm_bf16_nt(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
    int M, int N, int K)
{
    const float alpha = 1.0f, beta = 0.0f;
    HF_CUBLAS_CHECK(cublasGemmEx(
        cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, N,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void Inkling2Engine::gemm_bf16_to_f32(
    const __nv_bfloat16* A, const __nv_bfloat16* B, float* C,
    int M, int N, int K)
{
    if (M == 1 && (K & 7) == 0) {
        launch_gemv_bf16_to_f32(A, B, C, N, K, stream_);
        return;
    }
    if (M >= 2 && M <= 8 && (K & 7) == 0) {
        launch_gemm_small_m_bf16_to_f32(A, B, C, M, N, K, stream_);
        return;
    }
    const float alpha = 1.0f, beta = 0.0f;
    HF_CUBLAS_CHECK(cublasGemmEx(
        cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void Inkling2Engine::gemm_f32(
    const float* A, const float* B, float* C,
    int M, int N, int K)
{
    if (M == 1 && (K & 3) == 0) {
        launch_gemv_f32_to_f32(A, B, C, N, K, stream_);
        return;
    }
    const float alpha = 1.0f, beta = 0.0f;
    HF_CUBLAS_CHECK(cublasGemmEx(
        cublas_, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_32F, K,
        A, CUDA_R_32F, K,
        &beta,
        C, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void Inkling2Engine::apply_message_gate_norm(
    const MessageGateWeights& gw,
    const float* d_h,
    const __nv_bfloat16* d_m,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* d_out_bf16,
    int num_tokens,
    bool reuse_h_norm)
{
    const auto& cfg = weights_.cfg;
    const int H = cfg.hidden_size;
    const int R = cfg.gate_rank;
    launch_message_gate_prep_m_bf16(reuse_h_norm ? nullptr : d_h, d_m, d_mg_concat_, num_tokens, H, cfg.rms_norm_eps, stream_);
    gemm_bf16_to_f32(d_mg_concat_, gw.down_weight, d_mg_z_, num_tokens, R, 2 * H);
    if (num_tokens == 1 && (R & 3) == 0) {
        launch_message_gate_fused_m1_m_bf16(d_mg_z_, gw.forget_weight, gw.gain_weight, d_h, d_m, d_mlp_in_, H, R, stream_);
        launch_rmsnorm_f32_to_bf16(d_mlp_in_, norm_w, d_out_bf16, 1, H, cfg.rms_norm_eps, stream_);
        return;
    }
    if ((R & 3) == 0 && R <= 64) {
        launch_message_gate_fused_batch_bf16_norm(
            d_mg_z_, gw.forget_weight, gw.gain_weight, d_h, d_m, norm_w,
            d_mg_sq_, d_out_bf16, num_tokens, H, R, cfg.rms_norm_eps, stream_);
        return;
    }
    launch_bf16_to_f32(d_m, d_router_x_, num_tokens * H, stream_);
    gemm_f32(d_mg_z_, gw.forget_weight, d_mg_forget_, num_tokens, H, R);
    gemm_f32(d_mg_z_, gw.gain_weight, d_mg_gain_, num_tokens, H, R);
    launch_message_gate_apply(d_h, d_router_x_, d_mg_forget_, d_mg_gain_, d_mlp_in_, num_tokens, H, stream_);
    launch_rmsnorm_f32_to_bf16(d_mlp_in_, norm_w, d_out_bf16, num_tokens, H, cfg.rms_norm_eps, stream_);
}

void Inkling2Engine::run_layer(
    int logical_idx,
    int num_tokens,
    int start_pos,
    const int32_t* d_pos,
    float* d_hidden,
    __nv_bfloat16* d_block_states,
    int& num_blocks,
    const __nv_bfloat16* d_messages,
    bool record_conv_hist)
{
    const auto& cfg = weights_.cfg;
    const auto& st = logical_states_[logical_idx];
    const auto& lw = weights_.layers[st.physical_idx];
    const int H = cfg.hidden_size;
    const int H_q = cfg.num_attention_heads;
    const int H_kv = cfg.num_key_value_heads;
    const int D = cfg.head_dim;
    const size_t th = (size_t)num_tokens * H;
    const bool is_block_boundary = (lw.layer_idx % cfg.n_layers_per_attn_res_block) == 0;

    const bool lprof = (num_tokens >= 256 && logical_idx == 20 && std::getenv("NEFON_INK2_LAYER_PROF") != nullptr);
    auto lnow = [&]() -> double {
        if (!lprof) return 0.0;
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    double lt0 = lnow();

    // Save block_residual = input hidden_states
    HF_CUDA_CHECK(cudaMemcpyAsync(d_block_res_, d_hidden, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));

    // 1. Block Attention Residual for attention input
    __nv_bfloat16* q_in = d_norm_q_;
    __nv_bfloat16* k_in = d_norm_k_;
    __nv_bfloat16* v_in = d_norm_v_;

    if (!lw.is_global) {
        const float* attn_h = d_hidden;
        if (lw.attn_res_query != nullptr) {
            launch_block_attn_res_bf16_to_f32(
                d_block_states, d_hidden, lw.attn_res_query, d_attn_in_,
                num_blocks, num_tokens, H, 1, cfg.rms_norm_eps, stream_);
            attn_h = d_attn_in_;
        }
        if (d_messages == nullptr) {
            launch_rmsnorm_f32_to_bf16(attn_h, lw.attn_norm, d_norm_q_, num_tokens, H, cfg.rms_norm_eps, stream_);
            k_in = d_norm_q_;
            v_in = d_norm_q_;
        } else {
            apply_message_gate_norm(lw.ctrl_q, attn_h, d_messages + 0 * th, lw.attn_norm, d_norm_q_, num_tokens, false);
            apply_message_gate_norm(lw.ctrl_k, attn_h, d_messages + 1 * th, lw.attn_norm, d_norm_k_, num_tokens, true);
            apply_message_gate_norm(lw.ctrl_v, attn_h, d_messages + 2 * th, lw.attn_norm, d_norm_v_, num_tokens, true);
        }
    } else {
        // Global attention layer: 3 separate attention_input queries (q, k, v)
        launch_block_attn_res_bf16_to_f32(
            d_block_states, d_hidden, lw.attn_res_query, d_attn_in_,
            num_blocks, num_tokens, H, 3, cfg.rms_norm_eps, stream_);
        float* q_h = d_attn_in_ + 0 * th;
        float* k_h = d_attn_in_ + 1 * th;
        float* v_h = d_attn_in_ + 2 * th;
        if (d_messages != nullptr) {
            apply_message_gate_norm(lw.ctrl_q, q_h, d_messages + 0 * th, lw.q_input_norm, d_norm_q_, num_tokens);
            apply_message_gate_norm(lw.ctrl_k, k_h, d_messages + 1 * th, lw.k_input_norm, d_norm_k_, num_tokens);
            apply_message_gate_norm(lw.ctrl_v, v_h, d_messages + 2 * th, lw.v_input_norm, d_norm_v_, num_tokens);
        } else {
            launch_rmsnorm_f32_to_bf16(q_h, lw.q_input_norm, d_norm_q_, num_tokens, H, cfg.rms_norm_eps, stream_);
            launch_rmsnorm_f32_to_bf16(k_h, lw.k_input_norm, d_norm_k_, num_tokens, H, cfg.rms_norm_eps, stream_);
            launch_rmsnorm_f32_to_bf16(v_h, lw.v_input_norm, d_norm_v_, num_tokens, H, cfg.rms_norm_eps, stream_);
        }
    }

    double lt1 = lnow(); // after pre_norm + msg_gate
    // 2. Q / K / V projections + Short Convolutions + L2Clip / RMSNorm
    gemm_bf16_or_quant(q_in, lw.wq, lw.wq_i8, lw.wq_q4, d_q_, num_tokens, H_q * D, H, &lw.wq_exl3);
    launch_l2_clip_bf16(
        d_q_, lw.q_l2_scale, d_q_,
        num_tokens, H_q, D, cfg.qk_l2_clip_threshold,
        lw.is_global, start_pos, cfg.log_scaling_alpha, float(cfg.log_scaling_n_floor), stream_, d_pos);

    gemm_bf16_or_quant(k_in, lw.wk, lw.wk_i8, lw.wk_q4, d_k_, num_tokens, H_kv * D, H, &lw.wk_exl3);
    gemm_bf16_or_quant(v_in, lw.wv, lw.wv_i8, lw.wv_q4, d_v_, num_tokens, H_kv * D, H, &lw.wv_exl3);

    if (!lw.is_global) {
        launch_sconv_static_bf16(d_k_, lw.k_sconv_static, st.k_conv_state, d_k_conv_, num_tokens, H_kv * D, stream_,
                                 record_conv_hist ? st.k_conv_hist : nullptr);
        launch_sconv_static_bf16(d_v_, lw.v_sconv_static, st.v_conv_state, d_v_conv_, num_tokens, H_kv * D, stream_,
                                 record_conv_hist ? st.v_conv_hist : nullptr);
    } else {
        gemm_bf16(k_in, lw.k_sconv_proj, d_dyn_w_, num_tokens, H_kv * 4, H);
        launch_sconv_dynamic_bf16(d_k_, lw.k_sconv_static, d_dyn_w_, st.k_conv_state, d_k_conv_, num_tokens, H_kv, D, stream_,
                                  record_conv_hist ? st.k_conv_hist : nullptr);
        gemm_bf16(v_in, lw.v_sconv_proj, d_dyn_w_, num_tokens, H_kv * 4, H);
        launch_sconv_dynamic_bf16(d_v_, lw.v_sconv_static, d_dyn_w_, st.v_conv_state, d_v_conv_, num_tokens, H_kv, D, stream_,
                                  record_conv_hist ? st.v_conv_hist : nullptr);
    }

    launch_l2_clip_bf16(
        d_k_conv_, nullptr, d_k_conv_,
        num_tokens, H_kv, D, cfg.qk_l2_clip_threshold,
        false, start_pos, cfg.log_scaling_alpha, float(cfg.log_scaling_n_floor), stream_, d_pos);
    launch_unweighted_rmsnorm_bf16(d_v_conv_, d_v_conv_, num_tokens * H_kv, D, cfg.rms_norm_eps, stream_);

    // 3. KV Cache write
    if (st.use_kvarn_kv) {
        launch_kv_cache_write_kvarn(
            d_k_conv_, d_v_conv_, st.k_kvarn_sink, st.v_kvarn_sink, st.k_kvarn_tail, st.v_kvarn_tail,
            st.kvarn_tiles, d_kvarn_rot_scratch_, kvarn_max_batch_tiles_,
            num_tokens, start_pos, H_kv, st.cache_slots, opts_.kvarn_mode, stream_, d_pos);
    } else if (st.use_int8_kv) {
        launch_kv_cache_write_int8(
            d_k_conv_, d_v_conv_, st.k_cache_i8, st.v_cache_i8, st.k_scale, st.v_scale,
            num_tokens, start_pos, H_kv, D, st.cache_slots, !lw.is_global, stream_, d_pos);
        if (st.k_blk_min && st.k_blk_max) {
            launch_kv_update_k_minmax_int8(
                st.k_cache_i8, st.k_scale, st.k_blk_min, st.k_blk_max,
                num_tokens, start_pos, H_kv, st.cache_slots, stream_, d_pos);
        }
    } else {
        launch_kv_cache_write_bf16(
            d_k_conv_, d_v_conv_, st.k_cache, st.v_cache,
            num_tokens, start_pos, H_kv, D, st.cache_slots, !lw.is_global, stream_, d_pos);
    }

    double lt2 = lnow(); // after Q/K/V + sconv + KV write
    // 4. Relative Position Bias + Attention Sinks (fused dual GEMM on small-M decode/verify)
    if (num_tokens <= 8 && (H % 8) == 0) {
        launch_gemm_dual_bf16_small_m(
            q_in, lw.wr_du, lw.sink_proj, d_rel_st_, d_sinks_,
            num_tokens, H_q * cfg.d_rel, H_q, H, stream_);
    } else {
        gemm_bf16(q_in, lw.wr_du, d_rel_st_, num_tokens, H_q * cfg.d_rel, H);
        gemm_bf16(q_in, lw.sink_proj, d_sinks_, num_tokens, H_q, H);
    }
    launch_l2_clip_bf16(
        d_rel_st_, lw.rel_l2_scale, d_rel_st_,
        num_tokens, H_q, cfg.d_rel, cfg.rel_l2_clip_threshold,
        lw.is_global, start_pos, cfg.log_scaling_alpha, float(cfg.log_scaling_n_floor), stream_, d_pos);
    if (num_tokens == 1) {
        launch_rel_logits_bf16(d_rel_st_, lw.rel_proj, d_rel_log_, H_q, cfg.rel_extent, cfg.d_rel, stream_);
    } else {
        gemm_bf16_nt(d_rel_st_, lw.rel_proj, d_rel_log_, num_tokens * H_q, cfg.rel_extent, cfg.d_rel);
    }

    double lt3 = lnow(); // after rel_logits + sinks
    // 5. Causal Attention (SWA or Full) + Gated Output Projection + Post-Attention ShortConv
    if (st.use_kvarn_kv) {
        launch_inkling2_attention_kvarn(
            d_q_, st.k_kvarn_sink, st.v_kvarn_sink, st.k_kvarn_tail, st.v_kvarn_tail, st.kvarn_tiles,
            d_rel_log_, d_sinks_, d_attn_out_,
            num_tokens, start_pos, H_q, H_kv, cfg.rel_extent, st.cache_slots,
            opts_.kvarn_mode, stream_, d_pos, d_attn_split_,
            lw.is_global ? d_kv_logit_bias_ : nullptr);
    } else if (st.use_int8_kv) {
        launch_inkling2_attention_int8kv(
            d_q_, st.k_cache_i8, st.v_cache_i8, st.k_scale, st.v_scale, d_rel_log_, d_sinks_, d_attn_out_,
            num_tokens, start_pos, H_q, H_kv, D, cfg.rel_extent, st.cache_slots,
            lw.is_global ? 0 : cfg.sliding_window_size, stream_, d_pos, d_attn_split_,
            lw.is_global ? d_kv_logit_bias_ : nullptr,
            lw.is_global ? st.k_blk_min : nullptr,
            lw.is_global ? st.k_blk_max : nullptr,
            lw.is_global ? d_sparse_blocks_ : nullptr);
    } else {
        launch_inkling2_attention_bf16(
            d_q_, st.k_cache, st.v_cache, d_rel_log_, d_sinks_, d_attn_out_,
            num_tokens, start_pos, H_q, H_kv, D, cfg.rel_extent, st.cache_slots,
            lw.is_global ? 0 : cfg.sliding_window_size, stream_, d_pos, d_attn_split_,
            lw.is_global ? d_kv_logit_bias_ : nullptr);
    }
    double lt4 = lnow(); // after attention

    if (num_tokens <= 8 && lw.gate_attn_q4.w != nullptr && (H % 32) == 0) {
        launch_gemm_q4_sigmoid_mul_bf16(
            q_in, lw.gate_attn_q4.w, lw.gate_attn_q4.scale, d_attn_out_,
            num_tokens, H_q * D, H, stream_);
    } else {
        gemm_bf16_or_quant(q_in, lw.gate_attn, lw.gate_attn_i8, lw.gate_attn_q4, d_gate_out_, num_tokens, H_q * D, H, &lw.gate_attn_exl3);
        launch_gated_sigmoid_mul_bf16(d_attn_out_, d_gate_out_, d_attn_out_, num_tokens * H_q * D, stream_);
    }
    gemm_bf16_or_quant(d_attn_out_, lw.wo, lw.wo_i8, lw.wo_q4, d_proj_bf16_, num_tokens, H, H_q * D, &lw.wo_exl3);
    launch_sconv_static_bf16(d_proj_bf16_, lw.attn_sconv_weight, st.attn_conv_state, d_sconv_bf16_, num_tokens, H, stream_,
                             record_conv_hist ? st.attn_conv_hist : nullptr);

    // 6. Block boundary & attention residual (block_states stored in BF16)
    if (is_block_boundary) {
        launch_f32_to_bf16(d_block_res_, d_block_states + (size_t)num_blocks * th, int(th), stream_);
        num_blocks++;
        launch_bf16_to_f32(d_sconv_bf16_, d_residual_, int(th), stream_);
    } else {
        launch_add_f32_bf16(d_block_res_, d_sconv_bf16_, d_residual_, int(th), stream_);
    }

    // 7. Block Attention Residual for MLP input + optional MLP message gate
    launch_block_attn_res_bf16_to_f32(
        d_block_states, d_residual_, lw.mlp_res_query, d_mlp_in_,
        num_blocks, num_tokens, H, 1, cfg.rms_norm_eps, stream_);
    if (d_messages != nullptr) {
        apply_message_gate_norm(lw.ctrl_mlp, d_mlp_in_, d_messages + 3 * th, lw.mlp_norm, d_proj_bf16_, num_tokens);
    } else {
        launch_rmsnorm_f32_to_bf16(d_mlp_in_, lw.mlp_norm, d_proj_bf16_, num_tokens, H, cfg.rms_norm_eps, stream_);
    }
    double lt5 = lnow(); // after gate+wo+sconv+mlp_res+mlp_mg+mlp_norm

    // 8. Sparse MoE Router (BF16 WMMA on prefill, FP32 on decode) + NVFP4 / MXFP8 Experts + Post-MLP ShortConv
    if (num_tokens >= 16 && lw.router_weight_bf16 != nullptr) {
        gemm_bf16_to_f32(d_proj_bf16_, lw.router_weight_bf16, d_router_logits_, num_tokens, cfg.n_routed_experts, H);
    } else if (num_tokens <= 8 && (H % 8) == 0) {
        launch_gemm_bf16_wf32_to_f32_small_m(
            d_proj_bf16_, lw.router_weight, d_router_logits_, num_tokens, cfg.n_routed_experts, H, stream_);
    } else {
        launch_bf16_to_f32(d_proj_bf16_, d_router_x_, int(th), stream_);
        gemm_f32(d_router_x_, lw.router_weight, d_router_logits_, num_tokens, cfg.n_routed_experts, H);
    }
    launch_router_topk_f32(
        d_router_logits_, lw.router_bias, d_topk_idx_, d_topk_w_,
        num_tokens, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.route_scale, stream_);

    if (lw.expert_format == ExpertFormat::NVFP4) {
        launch_moe_nvfp4_bf16(
            d_proj_bf16_, d_topk_idx_, d_topk_w_, lw.nvfp4_experts,
            d_moe_inter_, d_sconv_bf16_,
            num_tokens, H, cfg.intermediate_size, cfg.num_experts_per_tok,
            cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream_,
            &moe_scratch_, cfg.n_routed_experts);
    } else if (lw.expert_format == ExpertFormat::MXFP8) {
        launch_moe_mxfp8_bf16(
            d_proj_bf16_, d_topk_idx_, d_topk_w_, lw.mxfp8_experts,
            d_moe_inter_, d_sconv_bf16_,
            num_tokens, H, cfg.intermediate_size, cfg.num_experts_per_tok,
            cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream_);
    } else if (lw.expert_format == ExpertFormat::INT8) {
        launch_moe_int8_bf16(
            d_proj_bf16_, d_topk_idx_, d_topk_w_, lw.int8_experts,
            d_moe_inter_, d_sconv_bf16_,
            num_tokens, H, cfg.intermediate_size, cfg.num_experts_per_tok,
            cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream_,
            &moe_scratch_, cfg.n_routed_experts);
    } else if (lw.expert_format == ExpertFormat::Q4) {
        launch_moe_q4_bf16(
            d_proj_bf16_, d_topk_idx_, d_topk_w_, lw.q4_experts,
            d_moe_inter_, d_sconv_bf16_,
            num_tokens, H, cfg.intermediate_size, cfg.num_experts_per_tok,
            cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream_,
            &moe_scratch_, cfg.n_routed_experts);
    } else if (lw.expert_format == ExpertFormat::EXL3) {
        launch_moe_exl3_bf16(
            d_proj_bf16_, d_topk_idx_, d_topk_w_, lw.exl3_experts,
            d_moe_inter_, d_sconv_bf16_,
            num_tokens, H, cfg.intermediate_size, cfg.num_experts_per_tok,
            cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream_,
            &moe_scratch_, cfg.n_routed_experts);
    } else {
        launch_moe_bf16(
            d_proj_bf16_, d_topk_idx_, d_topk_w_, lw.bf16_experts,
            d_moe_inter_, d_sconv_bf16_,
            num_tokens, H, cfg.intermediate_size, cfg.num_experts_per_tok,
            cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream_,
            &moe_scratch_, cfg.n_routed_experts);
    }

    launch_sconv_static_bf16(d_sconv_bf16_, lw.mlp_sconv_weight, st.mlp_conv_state, d_proj_bf16_, num_tokens, H, stream_,
                             record_conv_hist ? st.mlp_conv_hist : nullptr);
    launch_add_f32_bf16(d_residual_, d_proj_bf16_, d_hidden, int(th), stream_);
    double lt6 = lnow();
    if (lprof) {
        std::printf("[INK2 LAYER20 T=%d pos=%d] pre_mg=%.2fms qkv_sconv=%.2fms rel_bias=%.2fms attn=%.2fms o_mlpmg=%.2fms router_moe=%.2fms TOTAL=%.2fms\n",
                    num_tokens, start_pos, lt1-lt0, lt2-lt1, lt3-lt2, lt4-lt3, lt5-lt4, lt6-lt5, lt6-lt0);
    }
}

void Inkling2Engine::run_decode_step_body() {
    const auto& cfg = weights_.cfg;
    const int H = cfg.hidden_size;
    const size_t th = (size_t)H;
    const int loop_start = cfg.core_start;
    const int loop_end   = cfg.core_end;
    const int n_loop     = loop_end - loop_start;

    // 1. Embed + embed_norm -> d_hidden_
    dim3 emb_grid((H + 255) / 256, 1);
    embed_lookup_bf16_kernel<<<emb_grid, 256, 0, stream_>>>(
        d_token_ids_, weights_.embed_weight, d_proj_bf16_, 1, H, cfg.vocab_size);
    launch_rmsnorm_bf16(d_proj_bf16_, weights_.embed_norm, d_sconv_bf16_, 1, H, cfg.rms_norm_eps, stream_);
    launch_bf16_to_f32(d_sconv_bf16_, d_hidden_, int(th), stream_);

    int num_blocks = 0;
    int logical_idx = 0;
    for (int l = 0; l < loop_start; ++l, ++logical_idx) {
        run_layer(logical_idx, 1, 0, d_cur_pos_, d_hidden_, d_block_states_, num_blocks, nullptr);
    }

    const int num_pre_loop_blocks = num_blocks;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_pre_loop_hidden_, d_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    if (num_pre_loop_blocks > 0) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_pre_loop_blocks_, d_block_states_, (size_t)num_pre_loop_blocks * th * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream_));
    }

    for (int i = 0; i < n_loop; ++i, ++logical_idx) {
        run_layer(logical_idx, 1, 0, d_cur_pos_, d_hidden_, d_block_states_, num_blocks, nullptr);
    }

    for (int pass = 1; pass < cfg.num_passes; ++pass) {
        const int skip = num_pre_loop_blocks + 1;
        const int num_prev_blocks = std::max(0, num_blocks - skip);
        if (num_prev_blocks > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_prev_pass_blocks_, d_block_states_ + (size_t)skip * th,
                (size_t)num_prev_blocks * th * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_prev_pass_hidden_, d_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_hidden_, d_pre_loop_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        if (num_pre_loop_blocks > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_block_states_, d_pre_loop_blocks_, (size_t)num_pre_loop_blocks * th * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
        num_blocks = num_pre_loop_blocks;

        for (int i = 0; i < n_loop; ++i, ++logical_idx) {
            const float* q_ptr = weights_.cross_pass_queries + (size_t)i * 4 * H;
            launch_block_attn_res_bf16_to_bf16(
                d_prev_pass_blocks_, d_prev_pass_hidden_, q_ptr, d_messages_,
                num_prev_blocks, 1, H, 4, cfg.rms_norm_eps, stream_);
            run_layer(logical_idx, 1, 0, d_cur_pos_, d_hidden_, d_block_states_, num_blocks, d_messages_);
        }
    }

    for (int l = loop_end; l < cfg.num_physical_layers; ++l, ++logical_idx) {
        run_layer(logical_idx, 1, 0, d_cur_pos_, d_hidden_, d_block_states_, num_blocks, nullptr);
    }

    launch_block_attn_res_bf16_to_f32(
        d_block_states_, d_hidden_, weights_.final_res_query, d_mlp_in_,
        num_blocks, 1, H, 1, cfg.rms_norm_eps, stream_);
    launch_rmsnorm_f32_to_bf16(d_mlp_in_, weights_.final_norm, d_proj_bf16_, 1, H, cfg.rms_norm_eps, stream_);
    project_unembed_f32(d_proj_bf16_, d_logits_, 1);
    launch_softcap_f32(d_logits_, cfg.unpadded_vocab_size, cfg.final_logit_softcapping, stream_);
}

void Inkling2Engine::run_verify_step_body(int K) {
    const auto& cfg = weights_.cfg;
    const int H = cfg.hidden_size;
    const size_t th = (size_t)K * H;
    const size_t kv_conv_bytes = (size_t)cfg.num_key_value_heads * cfg.head_dim * 3 * sizeof(float);
    const size_t h_conv_bytes  = (size_t)H * 3 * sizeof(float);

    // 0. Snapshot all 48 logical layers' conv states inside the graph
    for (auto& st : logical_states_) {
        HF_CUDA_CHECK(cudaMemcpyAsync(st.k_conv_pre, st.k_conv_state, kv_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(st.v_conv_pre, st.v_conv_state, kv_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(st.attn_conv_pre, st.attn_conv_state, h_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(st.mlp_conv_pre, st.mlp_conv_state, h_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
    }

    // 1. Embed + embed_norm -> d_hidden_ (FP32)
    dim3 emb_grid((H + 255) / 256, K);
    embed_lookup_bf16_kernel<<<emb_grid, 256, 0, stream_>>>(
        d_token_ids_, weights_.embed_weight, d_proj_bf16_, K, H, cfg.vocab_size);
    launch_rmsnorm_bf16(d_proj_bf16_, weights_.embed_norm, d_sconv_bf16_, K, H, cfg.rms_norm_eps, stream_);
    launch_bf16_to_f32(d_sconv_bf16_, d_hidden_, int(th), stream_);

    int num_blocks = 0;
    const int loop_start = cfg.core_start;
    const int loop_end   = cfg.core_end;
    const int n_loop     = loop_end - loop_start;
    int logical_idx = 0;

    for (int l = 0; l < loop_start; ++l, ++logical_idx) {
        run_layer(logical_idx, K, 0, d_cur_pos_, d_hidden_, d_block_states_, num_blocks, nullptr, true);
    }

    const int num_pre_loop_blocks = num_blocks;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_pre_loop_hidden_, d_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    if (num_pre_loop_blocks > 0) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_pre_loop_blocks_, d_block_states_, (size_t)num_pre_loop_blocks * th * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream_));
    }

    for (int i = 0; i < n_loop; ++i, ++logical_idx) {
        run_layer(logical_idx, K, 0, d_cur_pos_, d_hidden_, d_block_states_, num_blocks, nullptr, true);
    }

    for (int pass = 1; pass < cfg.num_passes; ++pass) {
        const int skip = num_pre_loop_blocks + 1;
        const int num_prev_blocks = std::max(0, num_blocks - skip);
        if (num_prev_blocks > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_prev_pass_blocks_, d_block_states_ + (size_t)skip * th,
                (size_t)num_prev_blocks * th * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_prev_pass_hidden_, d_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_hidden_, d_pre_loop_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        if (num_pre_loop_blocks > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_block_states_, d_pre_loop_blocks_, (size_t)num_pre_loop_blocks * th * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
        num_blocks = num_pre_loop_blocks;

        for (int i = 0; i < n_loop; ++i, ++logical_idx) {
            const float* q_ptr = weights_.cross_pass_queries + (size_t)i * 4 * H;
            launch_block_attn_res_bf16_to_bf16(
                d_prev_pass_blocks_, d_prev_pass_hidden_, q_ptr, d_messages_,
                num_prev_blocks, K, H, 4, cfg.rms_norm_eps, stream_);
            run_layer(logical_idx, K, 0, d_cur_pos_, d_hidden_, d_block_states_, num_blocks, d_messages_, true);
        }
    }

    for (int l = loop_end; l < cfg.num_physical_layers; ++l, ++logical_idx) {
        run_layer(logical_idx, K, 0, d_cur_pos_, d_hidden_, d_block_states_, num_blocks, nullptr, true);
    }

    launch_block_attn_res_bf16_to_f32(
        d_block_states_, d_hidden_, weights_.final_res_query, d_mlp_in_,
        num_blocks, K, H, 1, cfg.rms_norm_eps, stream_);
    launch_rmsnorm_f32_to_bf16(d_mlp_in_, weights_.final_norm, d_proj_bf16_, K, H, cfg.rms_norm_eps, stream_);
    project_unembed_f32(d_proj_bf16_, d_logits_, K);
    launch_softcap_f32(d_logits_, K * cfg.unpadded_vocab_size, cfg.final_logit_softcapping, stream_);
}

void Inkling2Engine::forward_chunk(const int32_t* h_tokens, int num_tokens, bool compute_last_logits, bool verify_all_logits) {
    const auto& cfg = weights_.cfg;
    const int H = cfg.hidden_size;
    const size_t th = (size_t)num_tokens * H;
    const int start_pos = cur_pos_;

    if (start_pos + num_tokens > opts_.max_seq_len) {
        throw std::runtime_error("Inkling2Engine: sequence length exceeds max_seq_len");
    }

    // Optional lightweight stage timing when NEFON_INK2_PROF=1
    const bool prof = (std::getenv("NEFON_INK2_PROF") != nullptr);
    const bool use_graph = (num_tokens == 1 && compute_last_logits && !verify_all_logits &&
                            !capture_taps_ && !prof && std::getenv("NEFON_NO_GRAPH") == nullptr);

    if (use_graph) {
        HF_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, h_tokens, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_cur_pos_, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        if (!decode_graph_exec_) {
            HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            run_decode_step_body();
            HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &decode_graph_));
            HF_CUDA_CHECK(cudaGraphInstantiate(&decode_graph_exec_, decode_graph_, nullptr, nullptr, 0));
        }
        HF_CUDA_CHECK(cudaGraphLaunch(decode_graph_exec_, stream_));
        cur_pos_ += 1;
        return;
    }
    auto now_ms = [&]() -> double {
        if (!prof) return 0.0;
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    double t_embed = 0, t_prelude = 0, t_loop0 = 0, t_loop12 = 0, t_epilogue = 0, t_unembed = 0;
    double ts0 = now_ms();

    // 1. Embed + embed_norm -> d_hidden_ (FP32)
    HF_CUDA_CHECK(cudaMemcpyAsync(
        d_token_ids_, h_tokens, (size_t)num_tokens * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    dim3 emb_grid((H + 255) / 256, num_tokens);
    embed_lookup_bf16_kernel<<<emb_grid, 256, 0, stream_>>>(
        d_token_ids_, weights_.embed_weight, d_proj_bf16_, num_tokens, H, cfg.vocab_size);
    launch_rmsnorm_bf16(d_proj_bf16_, weights_.embed_norm, d_sconv_bf16_, num_tokens, H, cfg.rms_norm_eps, stream_);
    launch_bf16_to_f32(d_sconv_bf16_, d_hidden_, int(th), stream_);
    double ts1 = now_ms(); t_embed = ts1 - ts0;

    int num_blocks = 0;
    const int loop_start = cfg.core_start;
    const int loop_end   = cfg.core_end;
    const int n_loop     = loop_end - loop_start;

    auto maybe_tap = [&](int v) {
        if (!capture_taps_) return;
        float* dst = nullptr;
        if (v == 5)       dst = d_taps_[0];
        else if (v == 23) dst = d_taps_[1];
        else if (v == 41) dst = d_taps_[2];
        if (dst) {
            HF_CUDA_CHECK(cudaMemcpyAsync(dst, d_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        }
    };

    // 2. Prelude: physical layers 0..5 (logical 0..5)
    int logical_idx = 0;
    for (int l = 0; l < loop_start; ++l, ++logical_idx) {
        maybe_tap(logical_idx);
        run_layer(logical_idx, num_tokens, start_pos, nullptr, d_hidden_, d_block_states_, num_blocks, nullptr, verify_all_logits);
    }
    double ts2 = now_ms(); t_prelude = ts2 - ts1;

    // Save pre-loop states
    const int num_pre_loop_blocks = num_blocks;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_pre_loop_hidden_, d_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    if (num_pre_loop_blocks > 0) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_pre_loop_blocks_, d_block_states_, (size_t)num_pre_loop_blocks * th * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, stream_));
    }

    // 3. First pass over loop core: physical layers 6..17 (logical 6..17)
    for (int i = 0; i < n_loop; ++i, ++logical_idx) {
        maybe_tap(logical_idx);
        run_layer(logical_idx, num_tokens, start_pos, nullptr, d_hidden_, d_block_states_, num_blocks, nullptr, verify_all_logits);
    }
    double ts3 = now_ms(); t_loop0 = ts3 - ts2;

    // 4. Subsequent passes (passes 1..loop_num_passes-1) with cross-pass messages
    for (int pass = 1; pass < cfg.num_passes; ++pass) {
        const int skip = num_pre_loop_blocks + 1;
        const int num_prev_blocks = std::max(0, num_blocks - skip);
        if (num_prev_blocks > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_prev_pass_blocks_, d_block_states_ + (size_t)skip * th,
                (size_t)num_prev_blocks * th * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_prev_pass_hidden_, d_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));

        // Reset hidden_states and block_states to pre-loop state
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_hidden_, d_pre_loop_hidden_, th * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        if (num_pre_loop_blocks > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_block_states_, d_pre_loop_blocks_, (size_t)num_pre_loop_blocks * th * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }
        num_blocks = num_pre_loop_blocks;

        for (int i = 0; i < n_loop; ++i, ++logical_idx) {
            const float* q_ptr = weights_.cross_pass_queries + (size_t)i * 4 * H;
            launch_block_attn_res_bf16_to_bf16(
                d_prev_pass_blocks_, d_prev_pass_hidden_, q_ptr, d_messages_,
                num_prev_blocks, num_tokens, H, 4, cfg.rms_norm_eps, stream_);
            maybe_tap(logical_idx);
            run_layer(logical_idx, num_tokens, start_pos, nullptr, d_hidden_, d_block_states_, num_blocks, d_messages_, verify_all_logits);
        }
    }
    double ts4 = now_ms(); t_loop12 = ts4 - ts3;

    // 5. Epilogue: physical layers 18..23 (logical 42..47)
    for (int l = loop_end; l < cfg.num_physical_layers; ++l, ++logical_idx) {
        maybe_tap(logical_idx);
        run_layer(logical_idx, num_tokens, start_pos, nullptr, d_hidden_, d_block_states_, num_blocks, nullptr, verify_all_logits);
    }
    double ts5 = now_ms(); t_epilogue = ts5 - ts4;

    // 6. Final Block Attention Residual -> Final RMSNorm -> Unembed -> Logit Softcap
    if (verify_all_logits || capture_taps_) {
        launch_block_attn_res_bf16_to_f32(
            d_block_states_, d_hidden_, weights_.final_res_query, d_mlp_in_,
            num_blocks, num_tokens, H, 1, cfg.rms_norm_eps, stream_);
        launch_rmsnorm_f32_to_bf16(d_mlp_in_, weights_.final_norm, d_proj_bf16_, num_tokens, H, cfg.rms_norm_eps, stream_);
        if (capture_taps_) {
            launch_bf16_to_f32(d_proj_bf16_, d_taps_[3], int(th), stream_);
            if (tap_cb_ && !verify_all_logits) tap_cb_(d_taps_, start_pos, num_tokens);
        }
        if (verify_all_logits) {
            project_unembed_f32(d_proj_bf16_, d_logits_, num_tokens);
            launch_softcap_f32(d_logits_, num_tokens * cfg.unpadded_vocab_size, cfg.final_logit_softcapping, stream_);
        } else if (compute_last_logits) {
            const __nv_bfloat16* last_bf16 = d_proj_bf16_ + (size_t)(num_tokens - 1) * H;
            project_unembed_f32(last_bf16, d_logits_, 1);
            launch_softcap_f32(d_logits_, cfg.unpadded_vocab_size, cfg.final_logit_softcapping, stream_);
        }
    } else if (compute_last_logits) {
        launch_block_attn_res_bf16_to_f32(
            d_block_states_, d_hidden_, weights_.final_res_query, d_mlp_in_,
            num_blocks, num_tokens, H, 1, cfg.rms_norm_eps, stream_);
        const float* last_h = d_mlp_in_ + (size_t)(num_tokens - 1) * H;
        launch_rmsnorm_f32_to_bf16(last_h, weights_.final_norm, d_proj_bf16_, 1, H, cfg.rms_norm_eps, stream_);
        project_unembed_f32(d_proj_bf16_, d_logits_, 1);
        launch_softcap_f32(d_logits_, cfg.unpadded_vocab_size, cfg.final_logit_softcapping, stream_);
    }
    double ts6 = now_ms(); t_unembed = ts6 - ts5;
    if (prof) {
        std::printf("[INK2 PROF T=%d pos=%d] embed=%.1fms prelude(6)=%.1fms loop0(12)=%.1fms loop1+2(24)=%.1fms epilogue(6)=%.1fms unembed=%.1fms TOTAL=%.1fms\n",
                    num_tokens, start_pos, t_embed, t_prelude, t_loop0, t_loop12, t_epilogue, t_unembed, ts6 - ts0);
    }

    cur_pos_ += num_tokens;
}

void Inkling2Engine::forward(const int32_t* h_tokens, int num_tokens, float* h_logits_out) {
    if (num_tokens <= 0) return;
    constexpr int kTapWindow = 512; // DFlash-2 SWA window; earlier prefill tokens are overwritten before decode
    const bool saved_capture = capture_taps_;
    int offset = 0;
    while (offset < num_tokens) {
        const int chunk = std::min(opts_.max_chunk_tokens, num_tokens - offset);
        const bool is_last = (offset + chunk == num_tokens);
        if (saved_capture) {
            capture_taps_ = (offset + chunk > num_tokens - kTapWindow);
        }
        forward_chunk(h_tokens + offset, chunk, is_last && (h_logits_out != nullptr));
        offset += chunk;
    }
    capture_taps_ = saved_capture;
    if (h_logits_out != nullptr) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            h_logits_out, d_logits_, (size_t)weights_.cfg.unpadded_vocab_size * sizeof(float),
            cudaMemcpyDeviceToHost, stream_));
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Inkling2Engine::forward_photon_middle(const int32_t* h_tokens, int num_tokens) {
    if (num_tokens <= 0) return;
    const auto& cfg = weights_.cfg;
    const int H = cfg.hidden_size;
    const int loop_start = cfg.core_start;
    const int loop_end   = cfg.core_end;
    const int n_loop     = loop_end - loop_start;
    constexpr int C = 4;
    constexpr float kLogC = 1.3862943611198906f; // logf(4.0f)

    int offset = 0;
    while (offset < num_tokens) {
        int chunk = std::min(opts_.max_chunk_tokens, num_tokens - offset);
        chunk &= ~(C - 1);
        if (chunk <= 0) {
            // Tail < 4 tokens: run exact
            forward_chunk(h_tokens + offset, num_tokens - offset, false, false);
            break;
        }
        const int M_c = chunk / C;
        const int start_pos = cur_pos_;
        if (start_pos + M_c > opts_.max_seq_len) {
            throw std::runtime_error("Inkling2Engine::forward_photon_middle: sequence length exceeds max_seq_len");
        }
        const size_t th_full = (size_t)chunk * H;
        const size_t th_c    = (size_t)M_c * H;

        // 1. Exact 1x embed + preamble (L0..L5, all SWA-512)
        HF_CUDA_CHECK(cudaMemcpyAsync(
            d_token_ids_, h_tokens + offset, (size_t)chunk * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        dim3 emb_grid((H + 255) / 256, chunk);
        embed_lookup_bf16_kernel<<<emb_grid, 256, 0, stream_>>>(
            d_token_ids_, weights_.embed_weight, d_proj_bf16_, chunk, H, cfg.vocab_size);
        launch_rmsnorm_bf16(d_proj_bf16_, weights_.embed_norm, d_sconv_bf16_, chunk, H, cfg.rms_norm_eps, stream_);
        launch_bf16_to_f32(d_sconv_bf16_, d_hidden_, int(th_full), stream_);

        int num_blocks = 0;
        int logical_idx = 0;
        for (int l = 0; l < loop_start; ++l, ++logical_idx) {
            run_layer(logical_idx, chunk, start_pos, nullptr, d_hidden_, d_block_states_, num_blocks, nullptr, false);
        }

        // 2. Training-free C=4 RMS-preserving pool of hidden + pre-loop block states
        launch_photon_rms_pool4_f32(d_hidden_, d_pre_loop_hidden_, M_c, H, cfg.rms_norm_eps, stream_);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_hidden_, d_pre_loop_hidden_, th_c * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        const int num_pre_loop_blocks = num_blocks;
        for (int b = 0; b < num_pre_loop_blocks; ++b) {
            launch_photon_rms_pool4_bf16(
                d_block_states_ + (size_t)b * th_full,
                d_pre_loop_blocks_ + (size_t)b * th_c,
                M_c, H, cfg.rms_norm_eps, stream_);
        }
        if (num_pre_loop_blocks > 0) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_block_states_, d_pre_loop_blocks_, (size_t)num_pre_loop_blocks * th_c * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream_));
        }

        // Mark these M_c global KV slots with log(4) bias
        launch_fill_f32(d_kv_logit_bias_ + start_pos, kLogC, M_c, stream_);

        // 3. Coarse deep layers (Loop Passes 0..2 + Epilogue, 42 layers on M_c tokens)
        for (int i = 0; i < n_loop; ++i, ++logical_idx) {
            run_layer(logical_idx, M_c, start_pos, nullptr, d_hidden_, d_block_states_, num_blocks, nullptr, false);
        }
        for (int pass = 1; pass < cfg.num_passes; ++pass) {
            const int skip = num_pre_loop_blocks + 1;
            const int num_prev_blocks = std::max(0, num_blocks - skip);
            if (num_prev_blocks > 0) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_prev_pass_blocks_, d_block_states_ + (size_t)skip * th_c,
                    (size_t)num_prev_blocks * th_c * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, stream_));
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_prev_pass_hidden_, d_hidden_, th_c * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(
                d_hidden_, d_pre_loop_hidden_, th_c * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
            if (num_pre_loop_blocks > 0) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    d_block_states_, d_pre_loop_blocks_, (size_t)num_pre_loop_blocks * th_c * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, stream_));
            }
            num_blocks = num_pre_loop_blocks;

            for (int i = 0; i < n_loop; ++i, ++logical_idx) {
                const float* q_ptr = weights_.cross_pass_queries + (size_t)i * 4 * H;
                launch_block_attn_res_bf16_to_bf16(
                    d_prev_pass_blocks_, d_prev_pass_hidden_, q_ptr, d_messages_,
                    num_prev_blocks, M_c, H, 4, cfg.rms_norm_eps, stream_);
                run_layer(logical_idx, M_c, start_pos, nullptr, d_hidden_, d_block_states_, num_blocks, d_messages_, false);
            }
        }
        for (int l = loop_end; l < cfg.num_physical_layers; ++l, ++logical_idx) {
            run_layer(logical_idx, M_c, start_pos, nullptr, d_hidden_, d_block_states_, num_blocks, nullptr, false);
        }

        cur_pos_ += M_c;
        offset += chunk;
    }
}

int32_t Inkling2Engine::forward_greedy(const int32_t* h_tokens, int num_tokens) {
    std::vector<float> logits(weights_.cfg.unpadded_vocab_size);
    forward(h_tokens, num_tokens, logits.data());
    int32_t best = 0;
    float best_v = logits[0];
    for (int32_t i = 1; i < int32_t(logits.size()); ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return best;
}

void Inkling2Engine::forward_verify(const int32_t* h_tokens, int K, float* h_logits_out) {
    if (K <= 0 || K > MAX_VERIFY_K) {
        throw std::runtime_error("Inkling2Engine::forward_verify: K must be in [1, MAX_VERIFY_K]");
    }
    const auto& cfg = weights_.cfg;
    const size_t kv_conv_bytes = (size_t)cfg.num_key_value_heads * cfg.head_dim * 3 * sizeof(float);
    const size_t h_conv_bytes  = (size_t)cfg.hidden_size * 3 * sizeof(float);

    verify_saved_pos_ = cur_pos_;
    verify_k_ = K;

    const bool use_graph = (K >= 2 && K <= MAX_VERIFY_K && !capture_taps_ &&
                            std::getenv("NEFON_INK2_PROF") == nullptr &&
                            std::getenv("NEFON_NO_GRAPH") == nullptr);
    if (use_graph) {
        if (cur_pos_ + K > opts_.max_seq_len) {
            throw std::runtime_error("Inkling2Engine: sequence length exceeds max_seq_len");
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_token_ids_, h_tokens, (size_t)K * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_cur_pos_, &cur_pos_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        if (!verify_graph_execs_[K]) {
            HF_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            run_verify_step_body(K);
            HF_CUDA_CHECK(cudaStreamEndCapture(stream_, &verify_graphs_[K]));
            HF_CUDA_CHECK(cudaGraphInstantiate(&verify_graph_execs_[K], verify_graphs_[K], nullptr, nullptr, 0));
        }
        HF_CUDA_CHECK(cudaGraphLaunch(verify_graph_execs_[K], stream_));
        cur_pos_ += K;
    } else {
        // Snapshot all 48 logical layers' conv states before speculative verification
        for (auto& st : logical_states_) {
            HF_CUDA_CHECK(cudaMemcpyAsync(st.k_conv_pre, st.k_conv_state, kv_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(st.v_conv_pre, st.v_conv_state, kv_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(st.attn_conv_pre, st.attn_conv_state, h_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
            HF_CUDA_CHECK(cudaMemcpyAsync(st.mlp_conv_pre, st.mlp_conv_state, h_conv_bytes, cudaMemcpyDeviceToDevice, stream_));
        }

        forward_chunk(h_tokens, K, true, true);
    }

    if (h_logits_out != nullptr) {
        HF_CUDA_CHECK(cudaMemcpyAsync(
            h_logits_out, d_logits_, (size_t)K * cfg.unpadded_vocab_size * sizeof(float),
            cudaMemcpyDeviceToHost, stream_));
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void Inkling2Engine::commit_verify(int num_accepted) {
    if (num_accepted < 0 || num_accepted > verify_k_) {
        throw std::runtime_error("Inkling2Engine::commit_verify: invalid num_accepted");
    }
    cur_pos_ = verify_saved_pos_ + num_accepted;
    if (capture_taps_ && tap_cb_ && num_accepted > 0) {
        tap_cb_(d_taps_, verify_saved_pos_, num_accepted);
    }
    if (num_accepted == verify_k_) {
        verify_k_ = 0;
        return; // All K tokens accepted -> conv states are already exact!
    }
    const auto& cfg = weights_.cfg;
    const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    const int H = cfg.hidden_size;
    for (auto& st : logical_states_) {
        launch_sconv_commit_state(st.k_conv_pre, st.k_conv_hist, st.k_conv_state, kv_dim, num_accepted, stream_);
        launch_sconv_commit_state(st.v_conv_pre, st.v_conv_hist, st.v_conv_state, kv_dim, num_accepted, stream_);
        launch_sconv_commit_state(st.attn_conv_pre, st.attn_conv_hist, st.attn_conv_state, H, num_accepted, stream_);
        launch_sconv_commit_state(st.mlp_conv_pre, st.mlp_conv_hist, st.mlp_conv_state, H, num_accepted, stream_);
    }
    verify_k_ = 0;
}

} // namespace inkling2
} // namespace hf
