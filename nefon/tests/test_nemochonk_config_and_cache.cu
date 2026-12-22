// NemoChonk synthetic GGUF topology and zero-gate MoE cache regression test.
// Cache dimensions are tiny: 2 layers x 16 experts, 4096-byte up/down tensors.

#include "in_graph_moe_cache.cuh"
#include "inkling2_config.hpp"
#include "mapped_host_store.cuh"
#include "nemochonk_config.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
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

using Bytes = std::vector<uint8_t>;

template <typename T>
void append_pod(Bytes& out, const T& value) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&value);
    out.insert(out.end(), p, p + sizeof(T));
}

void append_string(Bytes& out, const std::string& value) {
    append_pod<uint64_t>(out, value.size());
    out.insert(out.end(), value.begin(), value.end());
}

void put_string(Bytes& kv, const std::string& key, const std::string& value) {
    append_string(kv, key);
    append_pod<uint32_t>(kv, 8);  // GGUF string
    append_string(kv, value);
}

void put_u32(Bytes& kv, const std::string& key, uint32_t value) {
    append_string(kv, key);
    append_pod<uint32_t>(kv, 4);  // GGUF uint32
    append_pod<uint32_t>(kv, value);
}

void put_float(Bytes& kv, const std::string& key, float value) {
    append_string(kv, key);
    append_pod<uint32_t>(kv, 6);  // GGUF float32
    append_pod<float>(kv, value);
}

void put_bool(Bytes& kv, const std::string& key, bool value) {
    append_string(kv, key);
    append_pod<uint32_t>(kv, 7);  // GGUF bool
    append_pod<uint8_t>(kv, value ? 1 : 0);
}

void put_i32_array(Bytes& kv, const std::string& key,
                   const std::vector<int32_t>& values) {
    append_string(kv, key);
    append_pod<uint32_t>(kv, 9);  // GGUF array
    append_pod<uint32_t>(kv, 5);  // GGUF int32
    append_pod<uint64_t>(kv, values.size());
    for (int32_t value : values) append_pod<int32_t>(kv, value);
}

void write_synthetic_gguf(const std::filesystem::path& path, bool draft) {
    Bytes kv;
    put_string(kv, "general.architecture", "nemochonk");
    put_u32(kv, "nemochonk.block_count", 6);
    put_u32(kv, "nemochonk.nextn_predict_layers", draft ? 1u : 0u);
    put_u32(kv, "nemochonk.context_length", 256);
    put_u32(kv, "nemochonk.vocab_size", 128);
    put_u32(kv, "nemochonk.embedding_length", 64);
    put_u32(kv, "nemochonk.hyper_connection.count", 3);
    put_u32(kv, "nemochonk.attention.head_count", 4);
    put_i32_array(kv, "nemochonk.attention.head_count_kv", {0, 0, 1, 0, 1, 0});
    put_u32(kv, "nemochonk.attention.key_length", 8);
    put_u32(kv, "nemochonk.attention.value_length", 8);
    put_u32(kv, "nemochonk.attention.indexer.head_count", 2);
    put_u32(kv, "nemochonk.attention.indexer.key_length", 4);
    put_u32(kv, "nemochonk.attention.indexer.top_k", 16);
    put_u32(kv, "nemochonk.ssm.conv_kernel", 3);
    put_u32(kv, "nemochonk.ssm.group_count", 2);
    put_u32(kv, "nemochonk.ssm.state_size", 8);
    put_u32(kv, "nemochonk.ssm.inner_size", 16);
    put_float(kv, "nemochonk.ssm.decay_min", -0.125f);
    put_float(kv, "nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
    put_float(kv, "nemochonk.attention.layer_norm_epsilon", 1e-6f);
    put_u32(kv, "nemochonk.expert_count", 8);
    put_u32(kv, "nemochonk.expert_used_count", 2);
    put_u32(kv, "nemochonk.expert_shared_count", 1);
    put_u32(kv, "nemochonk.moe_latent_size", 12);
    put_i32_array(kv, "nemochonk.expert_feed_forward_length", {0, 0, 12, 12, 12, 0});
    put_i32_array(kv, "nemochonk.feed_forward_length", {24, 0, 0, 0, 0, 24});
    put_u32(kv, "nemochonk.expert_gating_func", 2);
    put_bool(kv, "nemochonk.expert_weights_norm", true);
    put_float(kv, "nemochonk.expert_weights_scale", 3.16f);
    put_string(kv, "nemochonk.router_bias_space", "logit");
    put_float(kv, "relu_clamp", 16.0f);
    put_u32(kv, "ssm_householder_count", 3);

    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot create synthetic GGUF: " + path.string());
    out.write("GGUF", 4);
    const uint32_t version = 3;
    const uint64_t tensor_count = 0;
    const uint64_t kv_count = 33;
    out.write(reinterpret_cast<const char*>(&version), sizeof(version));
    out.write(reinterpret_cast<const char*>(&tensor_count), sizeof(tensor_count));
    out.write(reinterpret_cast<const char*>(&kv_count), sizeof(kv_count));
    out.write(reinterpret_cast<const char*>(kv.data()), kv.size());
    if (!out) throw std::runtime_error("cannot write synthetic GGUF: " + path.string());
}

void expect_layer(const hf::NemoChonkLayerSpec& layer, bool gdp3, bool mqa,
                  bool dense, bool moe, int gdp3_idx, int mqa_idx, int moe_idx) {
    expect(layer.has_gdp3 == gdp3 && layer.has_mqa == mqa &&
           layer.has_dense_ffn == dense && layer.has_moe == moe,
           "synthetic layer archetype flags");
    expect(layer.gdp3_layer_idx == gdp3_idx &&
           layer.mqa_layer_idx == mqa_idx && layer.moe_layer_idx == moe_idx,
           "synthetic per-family layer ordinals");
}

void run_config_tests() {
    const char* tmp = std::getenv("TMPDIR");
    const std::filesystem::path dir = tmp ? std::filesystem::path(tmp)
                                         : std::filesystem::temp_directory_path();
    const auto trunk_path = dir / "nefon-nemochonk-synthetic-trunk.gguf";
    const auto draft_path = dir / "nefon-nemochonk-synthetic-draft.gguf";
    write_synthetic_gguf(trunk_path, false);
    write_synthetic_gguf(draft_path, true);

    expect(hf::detect_model_arch(trunk_path.string()) == hf::ModelArch::NemoChonk,
           "detect_model_arch must recognize general.architecture=nemochonk");
    expect(hf::detect_model_arch(draft_path.string()) == hf::ModelArch::NemoChonk,
           "MTP GGUF must use the same architecture detection");

    hf::GgufLoader trunk;
    trunk.open(trunk_path.string());
    const hf::NemoChonkConfig cfg = hf::NemoChonkConfig::from_gguf(trunk);
    expect(cfg.num_layers == 6 && cfg.hidden_size == 64 && cfg.vocab_size == 128 &&
           cfg.context_length == 256 && cfg.hc_streams == 3,
           "NemoChonk global counts and Hyper-Connection streams");
    expect(cfg.attention_query_heads == 4 && cfg.attention_key_length == 8 &&
           cfg.attention_value_length == 8 && cfg.indexer_heads == 2 &&
           cfg.indexer_key_length == 4 && cfg.indexer_top_k == 16,
           "NemoChonk MQA and Lightning Indexer dimensions");
    expect(cfg.ssm_conv_kernel == 3 && cfg.ssm_groups == 2 &&
           cfg.ssm_key_size == 8 && cfg.ssm_inner_size == 16 &&
           cfg.ssm_householder_count == 3 && cfg.ssm_decay_min == -0.125f,
           "NemoChonk GDP3 dimensions and decay clamp");
    expect(cfg.num_experts == 8 && cfg.top_k == 2 && cfg.shared_experts == 1 &&
           cfg.moe_latent_size == 12 && cfg.expert_gating_func == 2 &&
           cfg.expert_weights_norm && cfg.expert_weights_scale == 3.16f &&
           cfg.relu_clamp == 16.0f,
           "NemoChonk MoE counts, gating and activation");
    expect(cfg.router_bias_space == "logit" && cfg.router_bias_on_logits,
           "router_bias_on_logits must match router_bias_space=logit");
    expect(cfg.rms_norm_eps == 1e-5f && cfg.indexer_norm_eps == 1e-6f,
           "NemoChonk RMSNorm and Indexer LayerNorm epsilons");
    expect(cfg.layers.size() == 6 && cfg.n_gdp3_layers == 4 &&
           cfg.n_mqa_layers == 2 && cfg.n_moe_layers == 3 &&
           cfg.n_dense_ffn_layers == 2 && cfg.n_nextn_layers == 0 &&
           !cfg.is_mtp_draft(),
           "trunk topology counts and non-draft flag");
    expect_layer(cfg.layers[0], true, false, true, false, 0, -1, -1);
    expect_layer(cfg.layers[1], true, false, false, false, 1, -1, -1);
    expect_layer(cfg.layers[2], false, true, false, true, -1, 0, 0);
    expect_layer(cfg.layers[3], true, false, false, true, 2, -1, 1);
    expect_layer(cfg.layers[4], false, true, false, true, -1, 1, 2);
    expect_layer(cfg.layers[5], true, false, true, false, 3, -1, -1);
    expect(cfg.layers[0].ff_dense == 24 && cfg.layers[0].ff_exp == 0 &&
           cfg.layers[2].ff_dense == 0 && cfg.layers[2].ff_exp == 12 &&
           cfg.layers[2].n_head_kv == 1,
           "per-layer dense/expert widths and KV head counts");
    trunk.close();

    hf::GgufLoader draft;
    draft.open(draft_path.string());
    const hf::NemoChonkConfig draft_cfg = hf::NemoChonkConfig::from_gguf(draft);
    expect(draft_cfg.n_nextn_layers == 1 && draft_cfg.is_mtp_draft(),
           "nextn_predict_layers=1 must enable the MTP draft config");
    draft.close();

    std::filesystem::remove(trunk_path);
    std::filesystem::remove(draft_path);
}

}  // namespace

int main() {
    using namespace hf;

    try {
        run_config_tests();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: synthetic NemoChonk GGUF: %s\n", error.what());
        return 1;
    }

    size_t free_at_start = 0, total_vram = 0;
    CUDA_OK(cudaMemGetInfo(&free_at_start, &total_vram));

    constexpr int kLayers = 2;
    constexpr int kExperts = 16;
    constexpr int kSlots = 12;
    constexpr size_t kTensorBytes = 4096;
    constexpr int kTopK = 4;

    const std::vector<size_t> gate_bytes(kLayers, 0);
    const std::vector<size_t> up_bytes(kLayers, kTensorBytes);
    const std::vector<size_t> down_bytes(kLayers, kTensorBytes);
    const MappedExpertLayout layout = MappedExpertLayout::make_heterogeneous(
        kExperts, gate_bytes, up_bytes, down_bytes);

    expect(layout.total_slab_bytes() ==
               static_cast<size_t>(kLayers) * kExperts * 2 * kTensorBytes,
           "zero-gate heterogeneous layout must contain only up/down bytes");

    MappedHostExpertStore store;
    if (!store.init(0, layout)) {
        std::fprintf(stderr, "FAIL: MappedHostExpertStore::init\n");
        return 1;
    }

    bool gate_host_null = true;
    bool gate_device_null = true;
    bool up_down_host_valid = true;
    for (int layer = 0; layer < kLayers; ++layer) {
        for (int expert = 0; expert < kExperts; ++expert) {
            gate_host_null &= store.host_expert_ptr(
                layer, expert, MoeTensorKind::Gate) == nullptr;
            gate_device_null &= store.device_expert_ptr(
                layer, expert, MoeTensorKind::Gate) == nullptr;
            uint8_t* up = store.host_expert_ptr(layer, expert, MoeTensorKind::Up);
            uint8_t* down = store.host_expert_ptr(layer, expert, MoeTensorKind::Down);
            up_down_host_valid &= up != nullptr && down != nullptr;
            if (up && down) {
                for (size_t i = 0; i < kTensorBytes; ++i) {
                    const uint32_t seed = static_cast<uint32_t>(
                        layer * 100003 + expert * 1009 + i);
                    up[i] = static_cast<uint8_t>(seed ^ (seed >> 8));
                    down[i] = static_cast<uint8_t>(seed * 33u ^ (seed >> 3));
                }
            }
        }
    }
    expect(gate_host_null, "absent gate tensors must have null host pointers");
    expect(gate_device_null, "absent gate tensors must have null device pointers");
    expect(up_down_host_valid, "up/down host pointers must remain valid");

    constexpr size_t kCacheBytes = static_cast<size_t>(kSlots) * 2 * kTensorBytes;
    uint8_t* vram_bank = nullptr;
    CUDA_OK(cudaMalloc(&vram_bank, kCacheBytes));

    MoeCacheConfig config;
    config.num_layers = kLayers;
    config.num_experts = kExperts;
    config.num_slots = kSlots;
    config.fill_ctas = 2;
    config.enable_split_join = true;

    InGraphMoeCache cache;
    cache.init(config, store, vram_bank, kCacheBytes, 0);
    expect(cache.bank_ptr(MoeTensorKind::Gate) == nullptr,
           "zero-gate cache must not allocate a gate bank");
    expect(cache.bank_ptr(MoeTensorKind::Up) != nullptr &&
           cache.bank_ptr(MoeTensorKind::Down) != nullptr,
           "up/down cache banks must remain allocated");

    cudaStream_t compute = nullptr;
    CUDA_OK(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));

    std::vector<int32_t> ids(kTopK);
    std::vector<float> weights(kTopK, 0.25f);
    for (int i = 0; i < kTopK; ++i) ids[i] = i;
    int32_t* d_ids = nullptr;
    float* d_weights = nullptr;
    CUDA_OK(cudaMalloc(&d_ids, ids.size() * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_weights, weights.size() * sizeof(float)));
    CUDA_OK(cudaMemcpyAsync(d_ids, ids.data(), ids.size() * sizeof(int32_t),
                            cudaMemcpyHostToDevice, compute));
    CUDA_OK(cudaMemcpyAsync(d_weights, weights.data(), weights.size() * sizeof(float),
                            cudaMemcpyHostToDevice, compute));

    auto sync_all = [&]() { cache.sync_all(compute); };
    auto launch_assign_fill_book = [&]() {
        cache.launch_assign(0, d_ids, d_weights, 1, kTopK, compute);
        cache.launch_fill_async(compute, 0);
        cache.launch_book_async(compute);
        cache.wait_down_ready(compute);
        cache.wait_book_ready(compute);
        sync_all();
    };
    auto check_filled_experts = [&](const char* phase) {
        std::vector<int32_t> host_map(kLayers * kExperts);
        CUDA_OK(cudaMemcpy(host_map.data(), cache.d_map(),
                           host_map.size() * sizeof(int32_t),
                           cudaMemcpyDeviceToHost));
        const uint8_t* up_bank = cache.bank_ptr(MoeTensorKind::Up);
        const uint8_t* down_bank = cache.bank_ptr(MoeTensorKind::Down);
        for (int expert : ids) {
            const int slot = host_map[expert];
            expect(slot >= 0 && slot < kSlots, "filled expert must have a valid slot");
            if (slot < 0 || slot >= kSlots) continue;
            std::vector<uint8_t> got_up(kTensorBytes), got_down(kTensorBytes);
            CUDA_OK(cudaMemcpy(got_up.data(), up_bank + slot * kTensorBytes,
                               kTensorBytes, cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(got_down.data(), down_bank + slot * kTensorBytes,
                               kTensorBytes, cudaMemcpyDeviceToHost));
            const uint8_t* host_up = store.host_expert_ptr(0, expert, MoeTensorKind::Up);
            const uint8_t* host_down = store.host_expert_ptr(0, expert, MoeTensorKind::Down);
            expect(std::memcmp(got_up.data(), host_up, kTensorBytes) == 0,
                   phase);
            expect(std::memcmp(got_down.data(), host_down, kTensorBytes) == 0,
                   phase);
        }
    };

    // Cold miss: assign -> split/join fill -> asynchronous book.
    launch_assign_fill_book();
    MoeCacheStats stats = cache.read_stats_sync(compute);
    expect(stats.total_lookups == kTopK && stats.total_hits == 0 &&
           stats.total_misses == kTopK,
           "cold assign must report K misses and no hits");
    check_filled_experts("cold fill must copy up/down tensors byte-exactly");

    // Resident repeat: all K lookups hit and no additional miss is recorded.
    launch_assign_fill_book();
    stats = cache.read_stats_sync(compute);
    expect(stats.total_lookups == 2 * kTopK && stats.total_hits == kTopK &&
           stats.total_misses == kTopK,
           "resident repeat must report K hits and zero new misses");
    check_filled_experts("resident repeat must preserve byte-exact tensors");

    // Capture the same cold assign/fill path in a real CUDA graph.
    cache.reset(compute);
    CUDA_OK(cudaStreamSynchronize(compute));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_OK(cudaStreamBeginCapture(compute, cudaStreamCaptureModeRelaxed));
    cache.launch_assign(0, d_ids, d_weights, 1, kTopK, compute);
    launch_moe_cache_fill_split_join(
        store, cache.bank_ptr(MoeTensorKind::Gate), cache.bank_ptr(MoeTensorKind::Up),
        cache.bank_ptr(MoeTensorKind::Down), cache.d_fills(), cache.d_n_fills(),
        config.fill_ctas, compute, cache.ev_gu_done(), cache.ev_down_done(), 0);
    cache.wait_down_ready(compute);
    CUDA_OK(cudaStreamEndCapture(compute, &graph));
    CUDA_OK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    CUDA_OK(cudaGraphLaunch(graph_exec, compute));
    CUDA_OK(cudaStreamSynchronize(compute));
    check_filled_experts("CUDA graph fill must copy up/down tensors byte-exactly");
    CUDA_OK(cudaGraphExecDestroy(graph_exec));
    CUDA_OK(cudaGraphDestroy(graph));

    // Streaming prefill must use null gate pointers and skip zero-byte copies.
    cache.reset(compute);
    CUDA_OK(cudaStreamSynchronize(compute));
    cache.begin_prefill_borrow(4, compute);
    std::vector<int32_t> all_ids(kExperts);
    for (int i = 0; i < kExperts; ++i) all_ids[i] = i;
    int prefill_waves = 0;
    PrefillWaveCallback callback;
    callback.run_wave = [&](const int32_t* expert_ids,
                            const uint8_t* const* gate_ptrs,
                            const uint8_t* const* up_ptrs,
                            const uint8_t* const* down_ptrs,
                            int count, cudaEvent_t wait_down,
                            cudaStream_t stream) {
        ++prefill_waves;
        if (wait_down) CUDA_OK(cudaStreamWaitEvent(stream, wait_down, 0));
        for (int w = 0; w < count; ++w) {
            const int expert = expert_ids[w];
            expect(gate_ptrs[w] == nullptr,
                   "prefill must dispatch null pointers for absent gate tensors");
            std::vector<uint8_t> got_up(kTensorBytes), got_down(kTensorBytes);
            CUDA_OK(cudaMemcpyAsync(got_up.data(), up_ptrs[w], kTensorBytes,
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaMemcpyAsync(got_down.data(), down_ptrs[w], kTensorBytes,
                                    cudaMemcpyDeviceToHost, stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            const uint8_t* host_up = store.host_expert_ptr(
                0, expert, MoeTensorKind::Up);
            const uint8_t* host_down = store.host_expert_ptr(
                0, expert, MoeTensorKind::Down);
            expect(std::memcmp(got_up.data(), host_up, kTensorBytes) == 0 &&
                   std::memcmp(got_down.data(), host_down, kTensorBytes) == 0,
                   "prefill must copy up/down tensors byte-exactly");
        }
    };
    cache.stream_prefill_layer(0, all_ids.data(), all_ids.size(), callback, compute);
    cache.end_prefill_borrow(compute);
    CUDA_OK(cudaStreamSynchronize(compute));
    expect(prefill_waves > 0, "zero-gate prefill must dispatch at least one wave");

    // All store/cache/routing allocations are still live here, including driver
    // graph allocations. This is the test's measured high-water approximation.
    size_t free_at_peak = 0;
    CUDA_OK(cudaMemGetInfo(&free_at_peak, &total_vram));
    const int64_t vram_delta = static_cast<int64_t>(free_at_start) -
                               static_cast<int64_t>(free_at_peak);
    std::printf("[test_nemochonk_config_and_cache] measured VRAM delta: %lld bytes\n",
                static_cast<long long>(vram_delta));
    expect(vram_delta <= 48LL * 1024 * 1024,
           "synthetic config/cache test must stay within 48 MiB VRAM");

    CUDA_OK(cudaFree(d_ids));
    CUDA_OK(cudaFree(d_weights));
    CUDA_OK(cudaStreamDestroy(compute));
    cache.release();
    store.release();
    CUDA_OK(cudaFree(vram_bank));

    if (failures == 0) {
        std::puts("[test_nemochonk_config_and_cache] ALL PASSED");
        return 0;
    }
    std::fprintf(stderr, "[test_nemochonk_config_and_cache] %d FAILURES\n", failures);
    return 1;
}
