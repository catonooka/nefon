#include "inkling2_weights.cuh"
#include "inkling2_kernels.cuh"
#include "gguf_loader.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace hf {
namespace inkling2 {

namespace {

float bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = uint32_t(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            float v = std::ldexp(float(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_f16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    const uint16_t sign = uint16_t((u >> 16) & 0x8000u);
    const int exp = int((u >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) return sign;
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | (uint16_t(exp) << 10) | uint16_t((mant + 0x1000u) >> 13));
}

half* load_f16_gpu(
    const SafetensorsLoader& st,
    const std::string& name,
    StaticGpuArena& arena,
    cudaStream_t stream)
{
    const auto& info = st.get_info(name);
    size_t nelems = 1;
    for (int64_t d : info.shape) nelems *= size_t(d);
    auto* d_ptr = arena.alloc_typed<half>(nelems, name.c_str());
    if (info.dtype == "F16") {
        st.copy_to_gpu(name, d_ptr, nelems * 2, stream);
    } else if (info.dtype == "BF16") {
        std::vector<uint16_t> tmp(nelems);
        st.copy_to_host(name, tmp.data(), nelems * 2);
        for (size_t i = 0; i < nelems; ++i) tmp[i] = f32_to_f16_bits(bf16_bits_to_f32(tmp[i]));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_ptr, tmp.data(), nelems * 2, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    } else if (info.dtype == "F32") {
        std::vector<float> tmp(nelems);
        st.copy_to_host(name, tmp.data(), nelems * 4);
        std::vector<uint16_t> f16(nelems);
        for (size_t i = 0; i < nelems; ++i) f16[i] = f32_to_f16_bits(tmp[i]);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_ptr, f16.data(), nelems * 2, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        throw std::runtime_error("Inkling2Weights: unsupported dtype " + info.dtype + " for F16 tensor " + name);
    }
    return d_ptr;
}

void copy_f16_host(const SafetensorsLoader& st, const std::string& name, half* dst, size_t nelems) {
    const auto& info = st.get_info(name);
    if (info.dtype == "F16") {
        st.copy_to_host(name, dst, nelems * 2);
    } else if (info.dtype == "BF16") {
        std::vector<uint16_t> tmp(nelems);
        st.copy_to_host(name, tmp.data(), nelems * 2);
        auto* out = reinterpret_cast<uint16_t*>(dst);
        for (size_t i = 0; i < nelems; ++i) out[i] = f32_to_f16_bits(bf16_bits_to_f32(tmp[i]));
    } else if (info.dtype == "F32") {
        std::vector<float> tmp(nelems);
        st.copy_to_host(name, tmp.data(), nelems * 4);
        auto* out = reinterpret_cast<uint16_t*>(dst);
        for (size_t i = 0; i < nelems; ++i) out[i] = f32_to_f16_bits(tmp[i]);
    } else {
        throw std::runtime_error("Inkling2Weights: unsupported dtype " + info.dtype + " for host F16 " + name);
    }
}

// Load a linear layer from either standard BF16/F16/F32 `.weight` OR EXL3 `.trellis/.suh/.svh`.
// Native 4/6-bpw mul1 tensors with K%128==0 && N%128==0 stay native in `out_exl3` (zero re-quant loss);
// any other EXL3 bitrate is dequantized on GPU into `out_bf16` as a seamless fallback.
void load_linear_bf16_or_exl3(
    const SafetensorsLoader& st,
    const std::string& prefix,
    __nv_bfloat16*& out_bf16,
    Exl3Linear* out_exl3,
    StaticGpuArena& arena,
    cudaStream_t stream,
    bool force_bf16 = false)
{
    const std::string tkey = prefix + ".trellis";
    if (!st.has_tensor(tkey)) {
        // Standard unquantized safetensors weight
        const auto& info = st.get_info(prefix + ".weight");
        size_t nelems = 1;
        for (int64_t d : info.shape) nelems *= size_t(d);
        out_bf16 = arena.alloc_typed<__nv_bfloat16>(nelems, (prefix + ".weight").c_str());
        if (info.dtype == "BF16") {
            st.copy_to_gpu(prefix + ".weight", out_bf16, nelems * 2, stream);
        } else if (info.dtype == "F16") {
            std::vector<uint16_t> tmp(nelems);
            st.copy_to_host(prefix + ".weight", tmp.data(), nelems * 2);
            for (size_t i = 0; i < nelems; ++i) tmp[i] = f32_to_bf16_bits(f16_bits_to_f32(tmp[i]));
            HF_CUDA_CHECK(cudaMemcpyAsync(out_bf16, tmp.data(), nelems * 2, cudaMemcpyHostToDevice, stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            std::vector<float> tmp(nelems);
            st.copy_to_host(prefix + ".weight", tmp.data(), nelems * 4);
            std::vector<uint16_t> bf(nelems);
            for (size_t i = 0; i < nelems; ++i) bf[i] = f32_to_bf16_bits(tmp[i]);
            HF_CUDA_CHECK(cudaMemcpyAsync(out_bf16, bf.data(), nelems * 2, cudaMemcpyHostToDevice, stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        return;
    }

    const auto& ti = st.get_info(tkey);
    if (ti.shape.size() != 3) {
        throw std::runtime_error("Inkling2Weights: unexpected EXL3 trellis shape for " + tkey);
    }
    const int K = static_cast<int>(ti.shape[0]) * 16;
    const int N = static_cast<int>(ti.shape[1]) * 16;
    const int bits = static_cast<int>(ti.shape[2]) / 16;
    const bool is_mul1 = st.has_tensor(prefix + ".mul1") || !st.has_tensor(prefix + ".mcg");
    const bool can_native = !force_bf16 && (out_exl3 != nullptr) && is_mul1
        && (bits == 4 || bits == 6) && ((K & 127) == 0) && ((N & 127) == 0);

    if (can_native) {
        auto* d_tr = arena.alloc_typed<uint16_t>(ti.nbytes / 2, tkey.c_str());
        st.copy_to_gpu(tkey, d_tr, ti.nbytes, stream);
        out_exl3->trellis = d_tr;
        out_exl3->suh     = load_f16_gpu(st, prefix + ".suh", arena, stream);
        out_exl3->svh     = load_f16_gpu(st, prefix + ".svh", arena, stream);
        out_exl3->in_features  = K;
        out_exl3->out_features = N;
        out_exl3->bits         = bits;
        out_bf16          = nullptr;
        return;
    }

    // Fallback: dequantize arbitrary EXL3 bitrate (1..8 bpw) into BF16 on GPU
    uint16_t* d_tr = nullptr;
    half* d_suh = nullptr;
    half* d_svh = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_tr, ti.nbytes));
    HF_CUDA_CHECK(cudaMalloc(&d_suh, size_t(K) * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_svh, size_t(N) * sizeof(half)));
    st.copy_to_gpu(tkey, d_tr, ti.nbytes, stream);
    {
        std::vector<half> h_suh(K), h_svh(N);
        copy_f16_host(st, prefix + ".suh", h_suh.data(), K);
        copy_f16_host(st, prefix + ".svh", h_svh.data(), N);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_suh, h_suh.data(), size_t(K) * sizeof(half), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_svh, h_svh.data(), size_t(N) * sizeof(half), cudaMemcpyHostToDevice, stream));
    }
    out_bf16 = arena.alloc_typed<__nv_bfloat16>(size_t(N) * K, (prefix + ".bf16_dq").c_str());
    launch_exl3_dequant_to_bf16(d_tr, d_suh, d_svh, out_bf16, K, N, bits, stream);
    HF_CUDA_CHECK(cudaFree(d_tr));
    HF_CUDA_CHECK(cudaFree(d_suh));
    HF_CUDA_CHECK(cudaFree(d_svh));
}

// Load a tensor as BF16 on GPU (supports BF16 direct copy or F32->BF16 downcast).
__nv_bfloat16* load_bf16(
    const SafetensorsLoader& st,
    const std::string& name,
    StaticGpuArena& arena,
    cudaStream_t stream)
{
    const auto& info = st.get_info(name);
    size_t nelems = 1;
    for (int64_t d : info.shape) nelems *= size_t(d);
    auto* d_ptr = arena.alloc_typed<__nv_bfloat16>(nelems, name.c_str());

    if (info.dtype == "BF16") {
        st.copy_to_gpu(name, d_ptr, nelems * 2, stream);
    } else if (info.dtype == "F16") {
        std::vector<uint16_t> tmp(nelems);
        st.copy_to_host(name, tmp.data(), nelems * 2);
        for (size_t i = 0; i < nelems; ++i) tmp[i] = f32_to_bf16_bits(f16_bits_to_f32(tmp[i]));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_ptr, tmp.data(), nelems * 2, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    } else if (info.dtype == "F32") {
        std::vector<float> tmp(nelems);
        st.copy_to_host(name, tmp.data(), nelems * 4);
        std::vector<uint16_t> bf(nelems);
        for (size_t i = 0; i < nelems; ++i) bf[i] = f32_to_bf16_bits(tmp[i]);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_ptr, bf.data(), nelems * 2, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        throw std::runtime_error("Inkling2Weights: unsupported dtype " + info.dtype + " for BF16 tensor " + name);
    }
    return d_ptr;
}

// Load a tensor as FP32 on GPU (supports F32 direct copy or BF16->F32 upcast).
float* load_f32(
    const SafetensorsLoader& st,
    const std::string& name,
    StaticGpuArena& arena,
    cudaStream_t stream)
{
    const auto& info = st.get_info(name);
    size_t nelems = 1;
    for (int64_t d : info.shape) nelems *= size_t(d);
    auto* d_ptr = arena.alloc_typed<float>(nelems, name.c_str());

    if (info.dtype == "F32") {
        st.copy_to_gpu(name, d_ptr, nelems * 4, stream);
    } else if (info.dtype == "F16") {
        std::vector<uint16_t> tmp(nelems);
        st.copy_to_host(name, tmp.data(), nelems * 2);
        std::vector<float> f32(nelems);
        for (size_t i = 0; i < nelems; ++i) f32[i] = f16_bits_to_f32(tmp[i]);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_ptr, f32.data(), nelems * 4, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    } else if (info.dtype == "BF16") {
        std::vector<uint16_t> tmp(nelems);
        st.copy_to_host(name, tmp.data(), nelems * 2);
        std::vector<float> f32(nelems);
        for (size_t i = 0; i < nelems; ++i) f32[i] = bf16_bits_to_f32(tmp[i]);
        HF_CUDA_CHECK(cudaMemcpyAsync(d_ptr, f32.data(), nelems * 4, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        throw std::runtime_error("Inkling2Weights: unsupported dtype " + info.dtype + " for F32 tensor " + name);
    }
    return d_ptr;
}

uint8_t* load_u8(
    const SafetensorsLoader& st,
    const std::string& name,
    StaticGpuArena& arena,
    cudaStream_t stream)
{
    const auto& info = st.get_info(name);
    auto* d_ptr = arena.alloc_typed<uint8_t>(info.nbytes, name.c_str());
    st.copy_to_gpu(name, d_ptr, info.nbytes, stream);
    return d_ptr;
}

float load_scalar_f32(const SafetensorsLoader& st, const std::string& name) {
    const auto& info = st.get_info(name);
    if (info.dtype == "F32") {
        float v = 1.0f;
        st.copy_to_host(name, &v, 4);
        return v;
    } else if (info.dtype == "BF16") {
        uint16_t b = 0;
        st.copy_to_host(name, &b, 2);
        return bf16_bits_to_f32(b);
    }
    throw std::runtime_error("Inkling2Weights: unsupported scalar dtype " + info.dtype + " for " + name);
}

void load_f32_host(const SafetensorsLoader& st, const std::string& name, std::vector<float>& out) {
    const auto& info = st.get_info(name);
    size_t nelems = 1;
    for (int64_t d : info.shape) nelems *= size_t(d);
    out.resize(nelems);
    if (info.dtype == "F32") {
        st.copy_to_host(name, out.data(), nelems * 4);
    } else if (info.dtype == "F16") {
        std::vector<uint16_t> tmp(nelems);
        st.copy_to_host(name, tmp.data(), nelems * 2);
        for (size_t i = 0; i < nelems; ++i) out[i] = f16_bits_to_f32(tmp[i]);
    } else if (info.dtype == "BF16") {
        std::vector<uint16_t> tmp(nelems);
        st.copy_to_host(name, tmp.data(), nelems * 2);
        for (size_t i = 0; i < nelems; ++i) out[i] = bf16_bits_to_f32(tmp[i]);
    } else {
        throw std::runtime_error("Inkling2Weights: unsupported host F32 dtype " + info.dtype + " for " + name);
    }
}

void quantize_message_gate_i8(
    MessageGateWeights& dst,
    int hidden_size,
    int gate_rank,
    const std::string& tag,
    StaticGpuArena& arena,
    cudaStream_t stream)
{
    const char* env_bf16 = std::getenv("NEFON_INK2_MG_BF16");
    if (env_bf16 && env_bf16[0] == '1') return;
    const size_t down_elems   = size_t(gate_rank) * (2 * hidden_size);
    const size_t fg_elems     = size_t(hidden_size) * gate_rank;
    const size_t needed_bytes = down_elems + 2 * fg_elems + (size_t(gate_rank) + 2 * hidden_size) * sizeof(float) + (64ULL << 20);
    if (arena.remaining() < needed_bytes) return;

    dst.down_i8.w     = arena.alloc_typed<int8_t>(down_elems, (tag + ".down.i8").c_str());
    dst.down_i8.scale = arena.alloc_typed<float>(gate_rank, (tag + ".down.i8s").c_str());
    launch_quantize_bf16_to_i8_rowwise(dst.down_weight, dst.down_i8.w, dst.down_i8.scale, gate_rank, 2 * hidden_size, stream);

    dst.forget_i8.w     = arena.alloc_typed<int8_t>(fg_elems, (tag + ".forget.i8").c_str());
    dst.forget_i8.scale = arena.alloc_typed<float>(hidden_size, (tag + ".forget.i8s").c_str());
    launch_quantize_bf16_to_i8_rowwise(dst.forget_weight, dst.forget_i8.w, dst.forget_i8.scale, hidden_size, gate_rank, stream);

    dst.gain_i8.w     = arena.alloc_typed<int8_t>(fg_elems, (tag + ".gain.i8").c_str());
    dst.gain_i8.scale = arena.alloc_typed<float>(hidden_size, (tag + ".gain.i8s").c_str());
    launch_quantize_bf16_to_i8_rowwise(dst.gain_weight, dst.gain_i8.w, dst.gain_i8.scale, hidden_size, gate_rank, stream);
}

void load_message_gate(
    const SafetensorsLoader& st,
    const std::string& prefix,
    MessageGateWeights& dst,
    int hidden_size,
    int gate_rank,
    StaticGpuArena& arena,
    cudaStream_t stream)
{
    dst.down_weight   = load_bf16(st, prefix + ".down_weight", arena, stream);
    dst.forget_weight = load_bf16(st, prefix + ".forget_weight", arena, stream);
    dst.gain_weight   = load_bf16(st, prefix + ".gain_weight", arena, stream);
    quantize_message_gate_i8(dst, hidden_size, gate_rank, prefix, arena, stream);
}

} // namespace

void Inkling2Weights::load(const std::string& model_dir, StaticGpuArena& arena, cudaStream_t stream) {
    if (model_dir.size() >= 5 && model_dir.compare(model_dir.size() - 5, 5, ".gguf") == 0) {
        load_gguf(model_dir, arena, stream);
        return;
    }
    cfg = Inkling2Config::from_json_file(model_dir + "/config.json");

    SafetensorsLoader st;
    st.open_directory(model_dir);

    std::printf("[Inkling2Weights] Loading %d physical layers (%d logical) from %s...\n",
                cfg.num_physical_layers, cfg.num_logical_layers(), model_dir.c_str());

    // Embeddings & output head (supports both standard BF16 and EXL3 quantized embed/unembed)
    if (st.has_tensor("model.llm.embed.weight")) {
        embed_weight = load_bf16(st, "model.llm.embed.weight", arena, stream);
    } else if (st.has_tensor("model.llm.embed.trellis") && st.has_tensor("model.llm.embed.signs")) {
        const auto& ti = st.get_info("model.llm.embed.trellis");
        const auto& si = st.get_info("model.llm.embed.signs");
        const int vocab_sz = static_cast<int>(ti.shape[0]);
        const int row_words = static_cast<int>(ti.shape[1]);
        const int groups = static_cast<int>(si.shape[0]);
        const int group_dim = (si.shape.size() >= 2) ? static_cast<int>(si.shape[1]) : 128;
        const int K_bits = ((row_words / groups) - 1) * 16 / group_dim;
        int16_t* d_etr = nullptr;
        half* d_esg = nullptr;
        HF_CUDA_CHECK(cudaMalloc(&d_etr, ti.nbytes));
        HF_CUDA_CHECK(cudaMalloc(&d_esg, size_t(groups) * group_dim * sizeof(half)));
        st.copy_to_gpu("model.llm.embed.trellis", d_etr, ti.nbytes, stream);
        {
            std::vector<half> h_sg(size_t(groups) * group_dim);
            copy_f16_host(st, "model.llm.embed.signs", h_sg.data(), h_sg.size());
            HF_CUDA_CHECK(cudaMemcpyAsync(d_esg, h_sg.data(), h_sg.size() * sizeof(half), cudaMemcpyHostToDevice, stream));
        }
        embed_weight = arena.alloc_typed<__nv_bfloat16>(size_t(vocab_sz) * cfg.hidden_size, "embed.bf16_dq");
        launch_exl3_embed_dequant_bf16(d_etr, d_esg, embed_weight, vocab_sz, cfg.hidden_size, groups, group_dim, K_bits, stream);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        HF_CUDA_CHECK(cudaFree(d_etr));
        HF_CUDA_CHECK(cudaFree(d_esg));
    } else {
        throw std::runtime_error("Inkling2Weights: missing model.llm.embed.weight or model.llm.embed.trellis");
    }
    embed_norm      = load_bf16(st, "model.llm.embed_norm.weight", arena, stream);
    final_res_query = load_f32(st, "model.llm.attn_res.output_query", arena, stream);
    final_norm      = load_bf16(st, "model.llm.norm.weight", arena, stream);
    load_linear_bf16_or_exl3(st, "model.llm.unembed", unembed, &unembed_exl3, arena, stream);

    // Interleave cross-pass message queries into [loop_num_layers, 4, H] ordered (q, k, v, mlp)
    const int n_loop = cfg.core_end - cfg.core_start;
    const int H = cfg.hidden_size;
    {
        std::vector<float> q_am, q_kv;
        load_f32_host(st, "model.llm.middle_cycle_cross_pass_queries", q_am);
        load_f32_host(st, "model.llm.middle_cycle_cross_pass_kv_queries", q_kv);
        std::vector<float> packed((size_t)n_loop * 4 * H, 0.0f);
        for (int i = 0; i < n_loop; ++i) {
            const float* src_q   = q_am.data() + ((size_t)i * 2 + 0) * H;
            const float* src_mlp = q_am.data() + ((size_t)i * 2 + 1) * H;
            const float* src_k   = q_kv.data() + ((size_t)i * 2 + 0) * H;
            const float* src_v   = q_kv.data() + ((size_t)i * 2 + 1) * H;
            float* dst = packed.data() + (size_t)i * 4 * H;
            std::memcpy(dst + 0 * H, src_q,   (size_t)H * sizeof(float));
            std::memcpy(dst + 1 * H, src_k,   (size_t)H * sizeof(float));
            std::memcpy(dst + 2 * H, src_v,   (size_t)H * sizeof(float));
            std::memcpy(dst + 3 * H, src_mlp, (size_t)H * sizeof(float));
        }
        cross_pass_queries = arena.alloc_typed<float>(packed.size(), "cross_pass_queries");
        HF_CUDA_CHECK(cudaMemcpyAsync(
            cross_pass_queries, packed.data(), packed.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Physical layers 0..num_physical_layers-1
    // ExLlamaV3 exports attn_res.attn_queries as 0-based (0..22 for layers 1..23) while HF uses 1..23.
    const bool attn_q_zero_based =
        !st.has_tensor("model.llm.attn_res.attn_queries." + std::to_string(cfg.num_physical_layers - 1)) &&
        st.has_tensor("model.llm.attn_res.attn_queries.0");
    layers.resize(cfg.num_physical_layers);
    for (int l = 0; l < cfg.num_physical_layers; ++l) {
        auto& lw = layers[l];
        lw.layer_idx    = l;
        lw.is_global    = !cfg.is_local_layer[l];
        lw.is_loop_core = (l >= cfg.core_start && l < cfg.core_end);

        const std::string lp = "model.llm.layers." + std::to_string(l);

        // Block attention residual queries
        if (l > 0) {
            const int aq_idx = attn_q_zero_based ? (l - 1) : l;
            lw.attn_res_query = load_f32(st, "model.llm.attn_res.attn_queries." + std::to_string(aq_idx), arena, stream);
        }
        lw.mlp_res_query = load_f32(st, "model.llm.attn_res.mlp_queries." + std::to_string(l), arena, stream);

        // Norms
        if (lw.is_global) {
            lw.q_input_norm = load_bf16(st, lp + ".q_input_norm.weight", arena, stream);
            lw.k_input_norm = load_bf16(st, lp + ".k_input_norm.weight", arena, stream);
            lw.v_input_norm = load_bf16(st, lp + ".v_input_norm.weight", arena, stream);
        } else {
            lw.attn_norm = load_bf16(st, lp + ".attn_norm.weight", arena, stream);
        }
        lw.mlp_norm = load_bf16(st, lp + ".mlp_norm.weight", arena, stream);

        // Attention projections (native EXL3 4/6-bpw mul1 when present; wr_du stays BF16 for fused dual GEMM)
        load_linear_bf16_or_exl3(st, lp + ".attn.wq_du",     lw.wq,        &lw.wq_exl3,        arena, stream);
        load_linear_bf16_or_exl3(st, lp + ".attn.wk_dv",     lw.wk,        &lw.wk_exl3,        arena, stream);
        load_linear_bf16_or_exl3(st, lp + ".attn.wv_dv",     lw.wv,        &lw.wv_exl3,        arena, stream);
        load_linear_bf16_or_exl3(st, lp + ".attn.wo_ud",     lw.wo,        &lw.wo_exl3,        arena, stream);
        load_linear_bf16_or_exl3(st, lp + ".attn.gate_attn", lw.gate_attn, &lw.gate_attn_exl3, arena, stream);
        if (std::getenv("NEFON_NO_Q4_DECODE") == nullptr) {
            auto make_q4_shadow = [&](const __nv_bfloat16* src_bf16, Q4Matrix& dst, int N, int K, const char* tag) {
                if (src_bf16 == nullptr || (K & 31) != 0) return;
                dst.w     = arena.alloc_typed<uint8_t>(size_t(N) * (K / 2), tag);
                dst.scale = arena.alloc_typed<__nv_bfloat16>(size_t(N) * (K / 32), tag);
                launch_quantize_bf16_to_q4(src_bf16, dst.w, dst.scale, N, K, stream);
            };
            const int D    = cfg.head_dim;
            const int qdim = cfg.num_attention_heads * D;
            const int kvdim = cfg.num_key_value_heads * D;
            make_q4_shadow(lw.wq,        lw.wq_q4,        qdim,  H,    "attn_wq_q4");
            make_q4_shadow(lw.wk,        lw.wk_q4,        kvdim, H,    "attn_wk_q4");
            make_q4_shadow(lw.wv,        lw.wv_q4,        kvdim, H,    "attn_wv_q4");
            make_q4_shadow(lw.wo,        lw.wo_q4,        H,     qdim, "attn_wo_q4");
            make_q4_shadow(lw.gate_attn, lw.gate_attn_q4, qdim,  H,    "attn_gate_q4");
        }
        lw.sink_proj    = load_bf16(st, lp + ".attn.attn_sink_proj.weight", arena, stream);
        load_linear_bf16_or_exl3(st, lp + ".attn.wr_du",     lw.wr_du,     nullptr,            arena, stream, /*force_bf16=*/true);
        lw.rel_proj     = load_bf16(st, lp + ".attn.rel_logits_proj.proj", arena, stream);
        lw.q_l2_scale   = load_bf16(st, lp + ".attn.q_l2_clip.scale", arena, stream);
        lw.rel_l2_scale = load_bf16(st, lp + ".attn.rel_l2_clip.scale", arena, stream);

        // Short convolutions
        if (lw.is_global) {
            lw.k_sconv_static = load_f32(st, lp + ".attn.k_sconv.static_w", arena, stream);
            lw.k_sconv_proj   = load_bf16(st, lp + ".attn.k_sconv.weight_proj", arena, stream);
            lw.v_sconv_static = load_f32(st, lp + ".attn.v_sconv.static_w", arena, stream);
            lw.v_sconv_proj   = load_bf16(st, lp + ".attn.v_sconv.weight_proj", arena, stream);
        } else {
            lw.k_sconv_static = load_f32(st, lp + ".attn.k_sconv.weight", arena, stream);
            lw.v_sconv_static = load_f32(st, lp + ".attn.v_sconv.weight", arena, stream);
        }
        lw.attn_sconv_weight = load_f32(st, lp + ".attn_sconv.weight", arena, stream);
        lw.mlp_sconv_weight  = load_f32(st, lp + ".mlp_sconv.weight", arena, stream);

        // Cross-loop controllers
        if (lw.is_loop_core) {
            load_message_gate(st, lp + ".controllers.attn", lw.ctrl_q,   H, cfg.gate_rank, arena, stream);
            load_message_gate(st, lp + ".controllers.k",    lw.ctrl_k,   H, cfg.gate_rank, arena, stream);
            load_message_gate(st, lp + ".controllers.v",    lw.ctrl_v,   H, cfg.gate_rank, arena, stream);
            load_message_gate(st, lp + ".controllers.mlp",  lw.ctrl_mlp, H, cfg.gate_rank, arena, stream);
        }

        // MoE Router
        lw.router_weight      = load_f32(st, lp + ".mlp.gate.weight", arena, stream);
        lw.router_weight_bf16 = load_bf16(st, lp + ".mlp.gate.weight", arena, stream);
        lw.router_bias        = load_f32(st, lp + ".mlp.gate.bias", arena, stream);

        // MoE Experts: detect EXL3 per-expert trellis vs NVFP4 vs MXFP8
        const std::string ep = lp + ".mlp.experts";
        if (st.has_tensor(ep + ".0.gate_proj.trellis")) {
            const int E = cfg.n_routed_experts;
            const int I = cfg.intermediate_size;
            const auto& gti = st.get_info(ep + ".0.gate_proj.trellis");
            const auto& uti = st.get_info(ep + ".0.up_proj.trellis");
            const auto& dti = st.get_info(ep + ".0.down_proj.trellis");
            const int g_bits = static_cast<int>(gti.shape[2]) / 16;
            const int u_bits = static_cast<int>(uti.shape[2]) / 16;
            const int d_bits = static_cast<int>(dti.shape[2]) / 16;
            const bool is_mul1 = st.has_tensor(ep + ".0.gate_proj.mul1") || !st.has_tensor(ep + ".0.gate_proj.mcg");
            const bool native_exl3 = is_mul1 && (g_bits == u_bits) && (g_bits == d_bits)
                && (g_bits == 4 || g_bits == 6) && ((H & 127) == 0) && ((I & 127) == 0);

            if (native_exl3) {
                lw.expert_format = ExpertFormat::EXL3;
                const size_t TS_u16 = static_cast<size_t>(H / 16) * (I / 16) * 16 * g_bits;
                auto* g_tr = arena.alloc_typed<uint16_t>(size_t(E) * TS_u16, "ink2.exl3.gate.tr");
                auto* g_su = arena.alloc_typed<half>(size_t(E) * H, "ink2.exl3.gate.suh");
                auto* g_sv = arena.alloc_typed<half>(size_t(E) * I, "ink2.exl3.gate.svh");
                auto* u_tr = arena.alloc_typed<uint16_t>(size_t(E) * TS_u16, "ink2.exl3.up.tr");
                auto* u_su = arena.alloc_typed<half>(size_t(E) * H, "ink2.exl3.up.suh");
                auto* u_sv = arena.alloc_typed<half>(size_t(E) * I, "ink2.exl3.up.svh");
                auto* d_tr = arena.alloc_typed<uint16_t>(size_t(E) * TS_u16, "ink2.exl3.down.tr");
                auto* d_su = arena.alloc_typed<half>(size_t(E) * I, "ink2.exl3.down.suh");
                auto* d_sv = arena.alloc_typed<half>(size_t(E) * H, "ink2.exl3.down.svh");

                std::vector<uint16_t> h_tr(size_t(E) * TS_u16);
                std::vector<half> h_su_h(size_t(E) * H), h_sv_i(size_t(E) * I);

                auto load_group = [&](const char* proj, uint16_t* dst_tr, half* dst_su, half* dst_sv, int su_dim, int sv_dim) {
                    std::vector<half> h_su(size_t(E) * su_dim), h_sv(size_t(E) * sv_dim);
                    for (int e = 0; e < E; ++e) {
                        const std::string p = ep + "." + std::to_string(e) + "." + proj;
                        st.copy_to_host(p + ".trellis", h_tr.data() + size_t(e) * TS_u16, TS_u16 * 2);
                        copy_f16_host(st, p + ".suh", h_su.data() + size_t(e) * su_dim, su_dim);
                        copy_f16_host(st, p + ".svh", h_sv.data() + size_t(e) * sv_dim, sv_dim);
                    }
                    HF_CUDA_CHECK(cudaMemcpyAsync(dst_tr, h_tr.data(), h_tr.size() * 2, cudaMemcpyHostToDevice, stream));
                    HF_CUDA_CHECK(cudaMemcpyAsync(dst_su, h_su.data(), h_su.size() * 2, cudaMemcpyHostToDevice, stream));
                    HF_CUDA_CHECK(cudaMemcpyAsync(dst_sv, h_sv.data(), h_sv.size() * 2, cudaMemcpyHostToDevice, stream));
                    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                };
                load_group("gate_proj", g_tr, g_su, g_sv, H, I);
                load_group("up_proj",   u_tr, u_su, u_sv, H, I);
                load_group("down_proj", d_tr, d_su, d_sv, I, H);

                lw.exl3_experts.gate_trellis = g_tr; lw.exl3_experts.gate_suh = g_su; lw.exl3_experts.gate_svh = g_sv;
                lw.exl3_experts.up_trellis   = u_tr; lw.exl3_experts.up_suh   = u_su; lw.exl3_experts.up_svh   = u_sv;
                lw.exl3_experts.down_trellis = d_tr; lw.exl3_experts.down_suh = d_su; lw.exl3_experts.down_svh = d_sv;
                lw.exl3_experts.bits         = g_bits;
            } else {
                // Fallback for non-4/6 bpw EXL3 experts (e.g. 2/3/5-bpw mixed layers): dequant on GPU -> BF16
                lw.expert_format = ExpertFormat::BF16;
                auto* d_w13 = arena.alloc_typed<__nv_bfloat16>(size_t(E) * 2 * I * H, "ink2.exl3_fb.w13");
                auto* d_w2  = arena.alloc_typed<__nv_bfloat16>(size_t(E) * H * I,     "ink2.exl3_fb.w2");
                auto dq_expert = [&](const std::string& p, __nv_bfloat16* dst, int K, int N) {
                    const auto& ti = st.get_info(p + ".trellis");
                    const int b = static_cast<int>(ti.shape[2]) / 16;
                    uint16_t* tmp_tr = nullptr;
                    half* tmp_su = nullptr;
                    half* tmp_sv = nullptr;
                    HF_CUDA_CHECK(cudaMalloc(&tmp_tr, ti.nbytes));
                    HF_CUDA_CHECK(cudaMalloc(&tmp_su, size_t(K) * sizeof(half)));
                    HF_CUDA_CHECK(cudaMalloc(&tmp_sv, size_t(N) * sizeof(half)));
                    st.copy_to_gpu(p + ".trellis", tmp_tr, ti.nbytes, stream);
                    std::vector<half> h_su(K), h_sv(N);
                    copy_f16_host(st, p + ".suh", h_su.data(), K);
                    copy_f16_host(st, p + ".svh", h_sv.data(), N);
                    HF_CUDA_CHECK(cudaMemcpyAsync(tmp_su, h_su.data(), size_t(K) * sizeof(half), cudaMemcpyHostToDevice, stream));
                    HF_CUDA_CHECK(cudaMemcpyAsync(tmp_sv, h_sv.data(), size_t(N) * sizeof(half), cudaMemcpyHostToDevice, stream));
                    launch_exl3_dequant_to_bf16(tmp_tr, tmp_su, tmp_sv, dst, K, N, b, stream);
                    HF_CUDA_CHECK(cudaFree(tmp_tr));
                    HF_CUDA_CHECK(cudaFree(tmp_su));
                    HF_CUDA_CHECK(cudaFree(tmp_sv));
                };
                for (int e = 0; e < E; ++e) {
                    const std::string pe = ep + "." + std::to_string(e);
                    dq_expert(pe + ".gate_proj", d_w13 + size_t(e) * 2 * I * H,         H, I);
                    dq_expert(pe + ".up_proj",   d_w13 + (size_t(e) * 2 + 1) * I * H,   H, I);
                    dq_expert(pe + ".down_proj", d_w2  + size_t(e) * H * I,             I, H);
                }
                lw.bf16_experts.w13_weight = d_w13;
                lw.bf16_experts.w2_weight  = d_w2;
            }
        } else {
        const bool is_mxfp8 = !st.has_tensor(ep + ".w13_weight_amax");
        lw.expert_format = is_mxfp8 ? ExpertFormat::MXFP8 : ExpertFormat::NVFP4;
        if (!is_mxfp8) {
            auto& ex = lw.nvfp4_experts;
            ex.w13_weight      = load_u8(st, ep + ".w13_weight", arena, stream);
            ex.w13_scale       = load_u8(st, ep + ".w13_weight_scale", arena, stream);
            ex.w13_amax        = load_f32(st, ep + ".w13_weight_amax", arena, stream);
            ex.w13_outer_denom = load_scalar_f32(st, ep + ".w13_weight_outer_scale_denominator");
            {
                const auto& ai = st.get_info(ep + ".w13_weight_amax");
                size_t ne = 1;
                for (int64_t d : ai.shape) ne *= size_t(d);
                ex.w13_amax_per_expert = (ne > 1);
            }

            ex.w2_weight      = load_u8(st, ep + ".w2_weight", arena, stream);
            ex.w2_scale       = load_u8(st, ep + ".w2_weight_scale", arena, stream);
            ex.w2_amax        = load_f32(st, ep + ".w2_weight_amax", arena, stream);
            ex.w2_outer_denom = load_scalar_f32(st, ep + ".w2_weight_outer_scale_denominator");
            {
                const auto& ai = st.get_info(ep + ".w2_weight_amax");
                size_t ne = 1;
                for (int64_t d : ai.shape) ne *= size_t(d);
                ex.w2_amax_per_expert = (ne > 1);
            }
        } else {
            auto& ex = lw.mxfp8_experts;
            ex.w13_weight = load_u8(st, ep + ".w13_weight", arena, stream);
            ex.w13_scale  = load_u8(st, ep + ".w13_weight_scale", arena, stream);
            ex.w2_weight  = load_u8(st, ep + ".w2_weight", arena, stream);
            ex.w2_scale   = load_u8(st, ep + ".w2_weight_scale", arena, stream);
        }
        }
    }

    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::printf("[Inkling2Weights] Loaded successfully. Arena used: %.2f GiB\n",
                double(arena.used()) / (1024.0 * 1024.0 * 1024.0));
}

void Inkling2Weights::load_gguf(const std::string& gguf_path, StaticGpuArena& arena, cudaStream_t stream) {
    GgufLoader gg;
    gg.open(gguf_path);

    // Populate Inkling2Config from GGUF KV metadata
    cfg = Inkling2Config{};
    cfg.hidden_size                 = int(gg.get_int("inkling2.embedding_length", 2304));
    cfg.vocab_size                  = int(gg.get_int("inkling2.vocab_size", 201024));
    cfg.unpadded_vocab_size         = int(gg.get_int("inkling2.vocab_size_unpadded", 200058));
    cfg.head_dim                    = int(gg.get_int("inkling2.attention.key_length", 128));
    cfg.sliding_window_size         = int(gg.get_int("inkling2.attention.sliding_window", 1024));
    cfg.d_rel                       = int(gg.get_int("inkling2.attention.relative_length", 16));
    cfg.rel_extent                  = int(gg.get_int("inkling2.attention.relative_extent", 1024));
    cfg.sconv_kernel_size           = int(gg.get_int("inkling2.shortconv.l_cache", 4));
    cfg.log_scaling_n_floor         = int(gg.get_int("inkling2.attention.log_scale_floor", 8192));
    cfg.log_scaling_alpha           = float(gg.get_float("inkling2.attention.log_scale_alpha", 0.1));
    cfg.rms_norm_eps                = float(gg.get_float("inkling2.attention.layer_norm_rms_epsilon", 1e-6));
    cfg.qk_l2_clip_threshold        = float(gg.get_float("inkling2.attention.qk_clip", 22.627416997969522));
    cfg.rel_l2_clip_threshold       = float(gg.get_float("inkling2.attention.relative_clip", 8.0));
    cfg.final_logit_softcapping     = float(gg.get_float("inkling2.final_logit_softcapping", 30.0));
    cfg.n_layers_per_attn_res_block = int(gg.get_int("inkling2.attn_res.block_size", 6));
    cfg.n_routed_experts            = int(gg.get_int("inkling2.expert_count", 128));
    cfg.num_experts_per_tok         = int(gg.get_int("inkling2.expert_used_count", 8));
    cfg.intermediate_size           = int(gg.get_int("inkling2.expert_feed_forward_length", 1152));
    cfg.mlp_gate_softcap            = float(gg.get_float("inkling2.activation.situ_beta", 4.0));
    cfg.mlp_up_softcap              = float(gg.get_float("inkling2.activation.situ_linear_beta", 25.0));
    cfg.route_scale                 = float(gg.get_float("inkling2.expert_weights_scale", 8.0));
    cfg.core_start                  = int(gg.get_int("inkling2.loop.core_start", 6));
    cfg.core_end                    = int(gg.get_int("inkling2.loop.core_end", 18));
    cfg.num_passes                  = int(gg.get_int("inkling2.num_loops", 3));
    cfg.gate_rank                   = int(gg.get_int("inkling2.loop.gate_rank", 64));

    // Count physical layers present in GGUF
    int n_phys = 0;
    while (gg.has_tensor("blk." + std::to_string(n_phys) + ".attn_q.weight")) ++n_phys;
    cfg.num_physical_layers = n_phys;
    cfg.is_local_layer.fill(false);
    for (int l = 0; l < n_phys; ++l) {
        cfg.is_local_layer[l] = !gg.has_tensor("blk." + std::to_string(l) + ".attn_q_inp_norm.weight");
    }

    const int H = cfg.hidden_size;
    const int H_kv = cfg.num_key_value_heads;
    const int D = cfg.head_dim;
    const int E = cfg.n_routed_experts;
    const int inter = cfg.intermediate_size;

    std::printf("[Inkling2Weights] Loading GGUF (%d physical, %d logical) from %s...\n",
                cfg.num_physical_layers, cfg.num_logical_layers(), gguf_path.c_str());

    auto fp16_bits_to_f32 = [](uint16_t h) -> float {
        const uint32_t sign = uint32_t(h & 0x8000u) << 16;
        uint32_t exp  = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x03FFu;
        uint32_t bits = 0;
        if (exp == 0) {
            if (mant != 0) {
                float v = std::ldexp(float(mant), -24);
                return sign ? -v : v;
            }
            bits = sign;
        } else if (exp == 31) {
            bits = sign | 0x7F800000u | (mant << 13);
        } else {
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float out;
        std::memcpy(&out, &bits, 4);
        return out;
    };

    auto ggml_row_nbytes = [](uint32_t type, size_t cols) -> size_t {
        switch (type) {
            case uint32_t(GgmlType::F32):  return cols * 4;
            case uint32_t(GgmlType::F16):  return cols * 2;
            case uint32_t(GgmlType::BF16): return cols * 2;
            case uint32_t(GgmlType::Q4_0): return (cols / 32) * 18;
            case uint32_t(GgmlType::Q8_0): return (cols / 32) * 34;
            case uint32_t(GgmlType::Q4_K): return (cols / 256) * 144;
            case uint32_t(GgmlType::Q6_K): return (cols / 256) * 210;
            default: return 0;
        }
    };

    auto dequant_ggml_row_to_f32 = [&](uint32_t type, const uint8_t* src, size_t cols, float* dst) {
        if (type == uint32_t(GgmlType::F32)) {
            std::memcpy(dst, src, cols * 4);
        } else if (type == uint32_t(GgmlType::BF16)) {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < cols; ++i) dst[i] = bf16_bits_to_f32(p[i]);
        } else if (type == uint32_t(GgmlType::F16)) {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < cols; ++i) dst[i] = fp16_bits_to_f32(p[i]);
        } else if (type == uint32_t(GgmlType::Q8_0)) {
            const size_t nb = cols / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 34;
                uint16_t dh; std::memcpy(&dh, blk, 2);
                const float d = fp16_bits_to_f32(dh);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                for (int i = 0; i < 32; ++i) dst[b * 32 + i] = float(qs[i]) * d;
            }
        } else if (type == uint32_t(GgmlType::Q4_0)) {
            const size_t nb = cols / 32;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 18;
                uint16_t dh; std::memcpy(&dh, blk, 2);
                const float d = fp16_bits_to_f32(dh);
                const uint8_t* qs = blk + 2;
                for (int i = 0; i < 16; ++i) {
                    dst[b * 32 + i]      = float(int(qs[i] & 0x0Fu) - 8) * d;
                    dst[b * 32 + i + 16] = float(int(qs[i] >> 4)    - 8) * d;
                }
            }
        } else if (type == uint32_t(GgmlType::Q4_K)) {
            const size_t nb = cols / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 144;
                uint16_t dh, dmh;
                std::memcpy(&dh, blk, 2);
                std::memcpy(&dmh, blk + 2, 2);
                const float d = fp16_bits_to_f32(dh);
                const float dmin = fp16_bits_to_f32(dmh);
                const uint8_t* sc = blk + 4;
                const uint8_t* q  = blk + 16;
                auto get_sm = [&](int j, uint8_t& s_out, uint8_t& m_out) {
                    if (j < 4) {
                        s_out = sc[j] & 63;
                        m_out = sc[j + 4] & 63;
                    } else {
                        s_out = (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4);
                        m_out = (sc[j + 4] >> 4)   | ((sc[j]     >> 6) << 4);
                    }
                };
                float* out = dst + b * 256;
                for (int g = 0; g < 4; ++g) {
                    uint8_t s0, m0, s1, m1;
                    get_sm(2 * g + 0, s0, m0);
                    get_sm(2 * g + 1, s1, m1);
                    const float d1 = d * float(s0), mn1 = dmin * float(m0);
                    const float d2 = d * float(s1), mn2 = dmin * float(m1);
                    const uint8_t* qg = q + g * 32;
                    for (int l = 0; l < 32; ++l) {
                        out[g * 64 + l]      = d1 * float(qg[l] & 0x0Fu) - mn1;
                        out[g * 64 + 32 + l] = d2 * float(qg[l] >> 4)    - mn2;
                    }
                }
            }
        } else if (type == uint32_t(GgmlType::Q6_K)) {
            const size_t nb = cols / 256;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + b * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
                uint16_t dh; std::memcpy(&dh, blk + 208, 2);
                const float d = fp16_bits_to_f32(dh);
                float* out = dst + b * 256;
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* ql_n = ql + n * 64;
                    const uint8_t* qh_n = qh + n * 32;
                    const int8_t*  sc_n = sc + n * 8;
                    float* y = out + n * 128;
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = int((ql_n[l]      & 0x0Fu) | (((qh_n[l] >> 0) & 3u) << 4)) - 32;
                        const int q2 = int((ql_n[l + 32] & 0x0Fu) | (((qh_n[l] >> 2) & 3u) << 4)) - 32;
                        const int q3 = int((ql_n[l]      >> 4)    | (((qh_n[l] >> 4) & 3u) << 4)) - 32;
                        const int q4 = int((ql_n[l + 32] >> 4)    | (((qh_n[l] >> 6) & 3u) << 4)) - 32;
                        y[l +  0] = d * float(sc_n[is + 0]) * float(q1);
                        y[l + 32] = d * float(sc_n[is + 2]) * float(q2);
                        y[l + 64] = d * float(sc_n[is + 4]) * float(q3);
                        y[l + 96] = d * float(sc_n[is + 6]) * float(q4);
                    }
                }
            }
        } else {
            throw std::runtime_error("Inkling2Weights::load_gguf: unsupported GGML type " + std::to_string(type));
        }
    };

    auto gg_copy_bf16 = [&](const std::string& name, size_t max_elems = 0) -> __nv_bfloat16* {
        const auto& ti = gg.get_tensor(name);
        size_t ne = 1;
        for (int64_t d : ti.dims) ne *= size_t(d);
        if (max_elems > 0 && max_elems < ne) ne = max_elems;
        auto* d_ptr = arena.alloc_typed<__nv_bfloat16>(ne, name.c_str());
        const uint8_t* src = static_cast<const uint8_t*>(gg.raw_ptr(name));
        if (ti.type == uint32_t(GgmlType::BF16)) {
            HF_CUDA_CHECK(cudaMemcpyAsync(d_ptr, src, ne * 2, cudaMemcpyHostToDevice, stream));
        } else {
            const size_t cols = size_t(ti.dims[0]);
            const size_t rows = (ne + cols - 1) / cols;
            const size_t rb = ggml_row_nbytes(ti.type, cols);
            if (rb == 0) {
                throw std::runtime_error("Inkling2Weights::load_gguf: unsupported BF16 tensor type for " + name);
            }
            std::vector<uint16_t> bf(ne);
#pragma omp parallel for schedule(static)
            for (size_t r = 0; r < rows; ++r) {
                std::vector<float> tmp(cols);
                dequant_ggml_row_to_f32(ti.type, src + r * rb, cols, tmp.data());
                const size_t base = r * cols;
                const size_t lim = std::min(cols, ne - base);
                for (size_t c = 0; c < lim; ++c) bf[base + c] = f32_to_bf16_bits(tmp[c]);
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(d_ptr, bf.data(), ne * 2, cudaMemcpyHostToDevice, stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        return d_ptr;
    };

    auto gg_copy_f32 = [&](const std::string& name) -> float* {
        const auto& ti = gg.get_tensor(name);
        size_t ne = 1;
        for (int64_t d : ti.dims) ne *= size_t(d);
        auto* d_ptr = arena.alloc_typed<float>(ne, name.c_str());
        const void* src = gg.raw_ptr(name);
        if (ti.type == uint32_t(GgmlType::F32)) {
            HF_CUDA_CHECK(cudaMemcpyAsync(d_ptr, src, ne * 4, cudaMemcpyHostToDevice, stream));
        } else if (ti.type == uint32_t(GgmlType::BF16)) {
            const auto* bp = static_cast<const uint16_t*>(src);
            std::vector<float> f32(ne);
            for (size_t i = 0; i < ne; ++i) f32[i] = bf16_bits_to_f32(bp[i]);
            HF_CUDA_CHECK(cudaMemcpyAsync(d_ptr, f32.data(), ne * 4, cudaMemcpyHostToDevice, stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            throw std::runtime_error("Inkling2Weights::load_gguf: unsupported F32 tensor type for " + name);
        }
        return d_ptr;
    };

    auto gg_read_f32_host = [&](const std::string& name, std::vector<float>& out) {
        const auto& ti = gg.get_tensor(name);
        size_t ne = 1;
        for (int64_t d : ti.dims) ne *= size_t(d);
        out.resize(ne);
        const void* src = gg.raw_ptr(name);
        if (ti.type == uint32_t(GgmlType::F32)) {
            std::memcpy(out.data(), src, ne * 4);
        } else if (ti.type == uint32_t(GgmlType::BF16)) {
            const auto* bp = static_cast<const uint16_t*>(src);
            for (size_t i = 0; i < ne; ++i) out[i] = bf16_bits_to_f32(bp[i]);
        } else {
            throw std::runtime_error("Inkling2Weights::load_gguf: unsupported host F32 type for " + name);
        }
    };

    // Embeddings & output head
    embed_weight    = gg_copy_bf16("token_embd.weight");
    embed_norm      = gg_copy_bf16("token_embd_norm.weight");
    final_res_query = gg_copy_f32("output_res_query.weight");
    final_norm      = gg_copy_bf16("output_norm.weight");
    // Host OpenMP per-row -> INT8 quantizer (absmax / 127.0f per row).
    auto gg_quantize_bf16_to_int8 = [&](const std::string& name, size_t rows, size_t cols) -> Int8Matrix {
        const auto& ti = gg.get_tensor(name);
        const size_t rb = ggml_row_nbytes(ti.type, cols);
        if (rb == 0) {
            throw std::runtime_error("Inkling2Weights::load_gguf: unsupported type for INT8 quant of " + name);
        }
        const uint8_t* src = static_cast<const uint8_t*>(gg.raw_ptr(name));
        std::vector<int8_t> h_q(rows * cols);
        std::vector<float>  h_s(rows);
#pragma omp parallel for schedule(static)
        for (size_t r = 0; r < rows; ++r) {
            std::vector<float> row(cols);
            dequant_ggml_row_to_f32(ti.type, src + r * rb, cols, row.data());
            float amax = 0.0f;
            for (size_t c = 0; c < cols; ++c) {
                float av = std::fabs(row[c]);
                if (av > amax) amax = av;
            }
            const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            h_s[r] = sc;
            int8_t* dst = h_q.data() + r * cols;
            for (size_t c = 0; c < cols; ++c) {
                int q = int(std::lrintf(row[c] * inv));
                dst[c] = int8_t(std::max(-127, std::min(127, q)));
            }
        }
        Int8Matrix mat;
        mat.w     = arena.alloc_typed<int8_t>(h_q.size(), (name + ".i8").c_str());
        mat.scale = arena.alloc_typed<float>(h_s.size(), (name + ".i8s").c_str());
        HF_CUDA_CHECK(cudaMemcpyAsync(mat.w, h_q.data(), h_q.size(), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(mat.scale, h_s.data(), h_s.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        return mat;
    };

    // Host OpenMP group-32 symmetric -> Q4_0 quantizer (18 bytes per 32 elements = 0.5625 B/param).
    auto gg_quantize_bf16_to_q4 = [&](const std::string& name, size_t rows, size_t cols) -> Q4Matrix {
        const auto& ti = gg.get_tensor(name);
        const size_t rb = ggml_row_nbytes(ti.type, cols);
        if (rb == 0) {
            throw std::runtime_error("Inkling2Weights::load_gguf: unsupported type for Q4 quant of " + name);
        }
        const uint8_t* src = static_cast<const uint8_t*>(gg.raw_ptr(name));
        const size_t n_blk = cols / 32;
        std::vector<uint8_t>  h_w(rows * (cols / 2));
        std::vector<uint16_t> h_s(rows * n_blk);
#pragma omp parallel for schedule(static)
        for (size_t r = 0; r < rows; ++r) {
            std::vector<float> row(cols);
            dequant_ggml_row_to_f32(ti.type, src + r * rb, cols, row.data());
            uint8_t*  dst_w = h_w.data() + r * (cols / 2);
            uint16_t* dst_s = h_s.data() + r * n_blk;
            for (size_t b = 0; b < n_blk; ++b) {
                const float* vals = row.data() + b * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    float av = std::fabs(vals[i]);
                    if (av > amax) amax = av;
                }
                const float sc = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
                const float inv = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
                dst_s[b] = f32_to_bf16_bits(sc);
                uint8_t* out = dst_w + b * 16;
                for (int i = 0; i < 16; ++i) {
                    int q0 = std::max(-7, std::min(7, int(std::lrintf(vals[2 * i + 0] * inv)))) + 8;
                    int q1 = std::max(-7, std::min(7, int(std::lrintf(vals[2 * i + 1] * inv)))) + 8;
                    out[i] = uint8_t((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                }
            }
        }
        Q4Matrix mat;
        mat.w     = arena.alloc_typed<uint8_t>(h_w.size(), (name + ".q4").c_str());
        mat.scale = arena.alloc_typed<__nv_bfloat16>(h_s.size(), (name + ".q4s").c_str());
        HF_CUDA_CHECK(cudaMemcpyAsync(mat.w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(mat.scale, h_s.data(), h_s.size() * 2, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        return mat;
    };

    const bool use_int8_decode = (std::getenv("NEFON_NO_INT8_DECODE") == nullptr);
    const bool use_q4_decode   = use_int8_decode && (std::getenv("NEFON_NO_Q4_DECODE") == nullptr);
    if (use_q4_decode) {
        unembed_q4 = gg_quantize_bf16_to_q4("output.weight", size_t(cfg.unpadded_vocab_size), size_t(H));
        unembed    = nullptr;
    } else if (use_int8_decode) {
        unembed_i8 = gg_quantize_bf16_to_int8("output.weight", size_t(cfg.unpadded_vocab_size), size_t(H));
        unembed    = nullptr;
    } else {
        unembed    = gg_copy_bf16("output.weight", size_t(cfg.unpadded_vocab_size) * H);
    }

    // Cross-pass message queries: loop_res_query [2*n_loop, H] + loop_kv_res_query [2*n_loop, H]
    const int n_loop = cfg.core_end - cfg.core_start;
    {
        std::vector<float> q_am, q_kv;
        gg_read_f32_host("loop_res_query.weight", q_am);
        gg_read_f32_host("loop_kv_res_query.weight", q_kv);
        std::vector<float> packed((size_t)n_loop * 4 * H, 0.0f);
        for (int i = 0; i < n_loop; ++i) {
            float* dst = packed.data() + (size_t)i * 4 * H;
            std::memcpy(dst + 0 * H, q_am.data() + ((size_t)i * 2 + 0) * H, (size_t)H * 4);
            std::memcpy(dst + 1 * H, q_kv.data() + ((size_t)i * 2 + 0) * H, (size_t)H * 4);
            std::memcpy(dst + 2 * H, q_kv.data() + ((size_t)i * 2 + 1) * H, (size_t)H * 4);
            std::memcpy(dst + 3 * H, q_am.data() + ((size_t)i * 2 + 1) * H, (size_t)H * 4);
        }
        cross_pass_queries = arena.alloc_typed<float>(packed.size(), "cross_pass_queries");
        HF_CUDA_CHECK(cudaMemcpyAsync(
            cross_pass_queries, packed.data(), packed.size() * 4, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    // Physical layers
    layers.resize(cfg.num_physical_layers);
    for (int l = 0; l < cfg.num_physical_layers; ++l) {
        auto& lw = layers[l];
        lw.layer_idx    = l;
        lw.is_global    = !cfg.is_local_layer[l];
        lw.is_loop_core = (l >= cfg.core_start && l < cfg.core_end);
        const std::string b = "blk." + std::to_string(l) + ".";

        if (l > 0) lw.attn_res_query = gg_copy_f32(b + "attn_res_query.weight");
        lw.mlp_res_query = gg_copy_f32(b + "ffn_res_query.weight");

        if (lw.is_global) {
            lw.q_input_norm = gg_copy_bf16(b + "attn_q_inp_norm.weight");
            lw.k_input_norm = gg_copy_bf16(b + "attn_k_inp_norm.weight");
            lw.v_input_norm = gg_copy_bf16(b + "attn_v_inp_norm.weight");
        } else {
            lw.attn_norm = gg_copy_bf16(b + "attn_norm.weight");
        }
        lw.mlp_norm = gg_copy_bf16(b + "ffn_norm.weight");

        lw.wq           = gg_copy_bf16(b + "attn_q.weight");
        lw.wk           = gg_copy_bf16(b + "attn_k.weight");
        lw.wv           = gg_copy_bf16(b + "attn_v.weight");
        lw.wo           = gg_copy_bf16(b + "attn_output.weight");
        lw.gate_attn    = gg_copy_bf16(b + "attn_gate.weight");
        if (use_q4_decode) {
            const int q_dim = cfg.num_attention_heads * D;
            lw.wq_q4        = gg_quantize_bf16_to_q4(b + "attn_q.weight", size_t(q_dim), size_t(H));
            lw.wk_q4        = gg_quantize_bf16_to_q4(b + "attn_k.weight", size_t(H_kv * D), size_t(H));
            lw.wv_q4        = gg_quantize_bf16_to_q4(b + "attn_v.weight", size_t(H_kv * D), size_t(H));
            lw.wo_q4        = gg_quantize_bf16_to_q4(b + "attn_output.weight", size_t(H), size_t(q_dim));
            lw.gate_attn_q4 = gg_quantize_bf16_to_q4(b + "attn_gate.weight", size_t(q_dim), size_t(H));
        } else if (use_int8_decode) {
            const int q_dim = cfg.num_attention_heads * D;
            lw.wq_i8        = gg_quantize_bf16_to_int8(b + "attn_q.weight", size_t(q_dim), size_t(H));
            lw.wk_i8        = gg_quantize_bf16_to_int8(b + "attn_k.weight", size_t(H_kv * D), size_t(H));
            lw.wv_i8        = gg_quantize_bf16_to_int8(b + "attn_v.weight", size_t(H_kv * D), size_t(H));
            lw.wo_i8        = gg_quantize_bf16_to_int8(b + "attn_output.weight", size_t(H), size_t(q_dim));
            lw.gate_attn_i8 = gg_quantize_bf16_to_int8(b + "attn_gate.weight", size_t(q_dim), size_t(H));
        }
        lw.sink_proj    = gg_copy_bf16(b + "attn_sink_proj.weight");
        lw.wr_du        = gg_copy_bf16(b + "attn_rel.weight");
        lw.q_l2_scale   = gg_copy_bf16(b + "attn_q_clip.weight");
        lw.rel_l2_scale = gg_copy_bf16(b + "attn_rel_clip.weight");

        // attn_rel_bias.weight: GGUF stores [rel_extent, d_rel]; transpose to [d_rel, rel_extent] BF16
        {
            std::vector<float> rp;
            gg_read_f32_host(b + "attn_rel_bias.weight", rp);
            std::vector<uint16_t> tr((size_t)cfg.d_rel * cfg.rel_extent);
            for (int e = 0; e < cfg.rel_extent; ++e) {
                for (int r = 0; r < cfg.d_rel; ++r) {
                    tr[(size_t)r * cfg.rel_extent + e] = f32_to_bf16_bits(rp[(size_t)e * cfg.d_rel + r]);
                }
            }
            lw.rel_proj = arena.alloc_typed<__nv_bfloat16>(tr.size(), "rel_proj");
            HF_CUDA_CHECK(cudaMemcpyAsync(lw.rel_proj, tr.data(), tr.size() * 2, cudaMemcpyHostToDevice, stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        // Short convolutions
        lw.attn_sconv_weight = gg_copy_f32(b + "attn_post_conv.weight");
        lw.mlp_sconv_weight  = gg_copy_f32(b + "ffn_post_conv.weight");
        if (!lw.is_global) {
            lw.k_sconv_static = gg_copy_f32(b + "attn_k_conv.weight");
            lw.v_sconv_static = gg_copy_f32(b + "attn_v_conv.weight");
        } else {
            // Global GGUF stores [kv_dim, 4] lag 3..0 -> reverse & transpose to [4, kv_dim] lag 0..3
            const int kv_dim = H_kv * D;
            std::vector<float> kc, vc;
            gg_read_f32_host(b + "attn_k_conv.weight", kc);
            gg_read_f32_host(b + "attn_v_conv.weight", vc);
            std::vector<float> ks((size_t)4 * kv_dim), vs((size_t)4 * kv_dim);
            for (int ch = 0; ch < kv_dim; ++ch) {
                for (int lag = 0; lag < 4; ++lag) {
                    ks[(size_t)lag * kv_dim + ch] = kc[(size_t)ch * 4 + (3 - lag)];
                    vs[(size_t)lag * kv_dim + ch] = vc[(size_t)ch * 4 + (3 - lag)];
                }
            }
            lw.k_sconv_static = arena.alloc_typed<float>(ks.size(), "k_sconv_static");
            lw.v_sconv_static = arena.alloc_typed<float>(vs.size(), "v_sconv_static");
            HF_CUDA_CHECK(cudaMemcpyAsync(lw.k_sconv_static, ks.data(), ks.size() * 4, cudaMemcpyHostToDevice, stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(lw.v_sconv_static, vs.data(), vs.size() * 4, cudaMemcpyHostToDevice, stream));
            HF_CUDA_CHECK(cudaStreamSynchronize(stream));

            lw.k_sconv_proj = gg_copy_bf16(b + "attn_k_conv_proj.weight");
            lw.v_sconv_proj = gg_copy_bf16(b + "attn_v_conv_proj.weight");
        }

        // Cross-loop controllers
        if (lw.is_loop_core) {
            auto load_ctrl = [&](const std::string& tag, MessageGateWeights& dst) {
                dst.down_weight   = gg_copy_bf16(b + "loop_" + tag + "_down.weight");
                dst.forget_weight = gg_copy_bf16(b + "loop_" + tag + "_forget.weight");
                dst.gain_weight   = gg_copy_bf16(b + "loop_" + tag + "_gain.weight");
                quantize_message_gate_i8(dst, H, cfg.gate_rank, b + "loop_" + tag, arena, stream);
            };
            load_ctrl("attn", lw.ctrl_q);
            load_ctrl("k",    lw.ctrl_k);
            load_ctrl("v",    lw.ctrl_v);
            load_ctrl("mlp",  lw.ctrl_mlp);
        }

        // MoE router
        lw.router_weight      = gg_copy_f32(b + "ffn_gate_inp.weight");
        lw.router_weight_bf16 = gg_copy_bf16(b + "ffn_gate_inp.weight");
        lw.router_bias        = gg_copy_f32(b + "exp_probs_b.bias");

        // MoE experts: GGML_TYPE_NVFP4 (40) or GGML_TYPE_BF16 (30)
        const auto& w13_ti = gg.get_tensor(b + "ffn_gate_up_exps.weight");
        if (w13_ti.type == uint32_t(GgmlType::NVFP4)) {
            lw.expert_format = ExpertFormat::NVFP4;
            auto& ex = lw.nvfp4_experts;

            auto repack_3d_nvfp4 = [&](const std::string& wname, int rows_per_exp, int cols,
                                       const uint8_t*& d_w_out, const uint8_t*& d_s_out) {
                const uint8_t* src = static_cast<const uint8_t*>(gg.raw_ptr(wname));
                const size_t total_rows = (size_t)E * rows_per_exp;
                const size_t src_row_bytes = (size_t)(cols / 64) * 36;
                const size_t dst_w_row = (size_t)(cols / 2);
                const size_t dst_s_row = (size_t)(cols / 16);

                std::vector<uint8_t> h_w(total_rows * dst_w_row);
                std::vector<uint8_t> h_s(total_rows * dst_s_row);
#pragma omp parallel for schedule(static)
                for (size_t r = 0; r < total_rows; ++r) {
                    repack_gguf_nvfp4_row(
                        src + r * src_row_bytes,
                        h_w.data() + r * dst_w_row,
                        h_s.data() + r * dst_s_row,
                        cols);
                }
                auto* dw = arena.alloc_typed<uint8_t>(h_w.size(), (wname + ".w").c_str());
                auto* ds = arena.alloc_typed<uint8_t>(h_s.size(), (wname + ".s").c_str());
                HF_CUDA_CHECK(cudaMemcpyAsync(dw, h_w.data(), h_w.size(), cudaMemcpyHostToDevice, stream));
                HF_CUDA_CHECK(cudaMemcpyAsync(ds, h_s.data(), h_s.size(), cudaMemcpyHostToDevice, stream));
                HF_CUDA_CHECK(cudaStreamSynchronize(stream));
                d_w_out = dw;
                d_s_out = ds;
            };

            repack_3d_nvfp4(b + "ffn_gate_up_exps.weight", 2 * inter, H, ex.w13_weight, ex.w13_scale);
            ex.w13_amax            = gg_copy_f32(b + "ffn_gate_up_exps.scale");
            ex.w13_outer_denom     = 1.0f;
            ex.w13_amax_per_expert = true;

            repack_3d_nvfp4(b + "ffn_down_exps.weight", H, inter, ex.w2_weight, ex.w2_scale);
            ex.w2_amax            = gg_copy_f32(b + "ffn_down_exps.scale");
            ex.w2_outer_denom     = 1.0f;
            ex.w2_amax_per_expert = true;
        } else if (w13_ti.type == uint32_t(GgmlType::Q4_0) ||
                   w13_ti.type == uint32_t(GgmlType::Q4_K) ||
                   (std::getenv("NEFON_INK2_Q4_EXPERTS") != nullptr && ggml_row_nbytes(w13_ti.type, size_t(H)) > 0)) {
            lw.expert_format = ExpertFormat::Q4;
            auto m13 = gg_quantize_bf16_to_q4(b + "ffn_gate_up_exps.weight", size_t(E) * 2 * inter, size_t(H));
            auto m2  = gg_quantize_bf16_to_q4(b + "ffn_down_exps.weight", size_t(E) * H, size_t(inter));
            lw.q4_experts.w13_weight = m13.w;
            lw.q4_experts.w13_scale  = m13.scale;
            lw.q4_experts.w2_weight  = m2.w;
            lw.q4_experts.w2_scale   = m2.scale;
        } else if (ggml_row_nbytes(w13_ti.type, size_t(H)) > 0) {
            if (use_int8_decode) {
                lw.expert_format = ExpertFormat::INT8;
                auto m13 = gg_quantize_bf16_to_int8(b + "ffn_gate_up_exps.weight", size_t(E) * 2 * inter, size_t(H));
                auto m2  = gg_quantize_bf16_to_int8(b + "ffn_down_exps.weight", size_t(E) * H, size_t(inter));
                lw.int8_experts.w13_weight = m13.w;
                lw.int8_experts.w13_scale  = m13.scale;
                lw.int8_experts.w2_weight  = m2.w;
                lw.int8_experts.w2_scale   = m2.scale;
            } else {
                lw.expert_format = ExpertFormat::BF16;
                lw.bf16_experts.w13_weight = gg_copy_bf16(b + "ffn_gate_up_exps.weight");
                lw.bf16_experts.w2_weight  = gg_copy_bf16(b + "ffn_down_exps.weight");
            }
        } else {
            throw std::runtime_error("Inkling2Weights::load_gguf: unsupported expert GGML type " +
                                     std::to_string(w13_ti.type) + " at layer " + std::to_string(l));
        }
    }

    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::printf("[Inkling2Weights] GGUF loaded successfully. Arena used: %.2f GiB\n",
                double(arena.used()) / (1024.0 * 1024.0 * 1024.0));
}

} // namespace inkling2
} // namespace hf
