#include "nemochonk_moe.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif

#include "arena_allocator.cuh"
#include "ggml_quants.cuh"
#include "in_graph_moe_cache.cuh"
#include "mapped_host_store.cuh"

namespace hf {
namespace nemochonk {
namespace {

constexpr int kMaxUnique = kMoeCacheMaxUnique;
constexpr int kMaxPairs = kMoeCacheMaxPairs;
constexpr int kMaxTokens = kMoeCacheMaxBatchM;
constexpr int kMaxRouterE = 512;
constexpr int kMaxRouterK = 16;
constexpr float kWeightFloor = 6.103515625e-5f;

__global__ void nemochonk_router_kernel(
    const float* __restrict__ weight, const float* __restrict__ bias,
    const float* __restrict__ exp_b, const float* __restrict__ shortcut,
    int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
    int shortcut_size, int E, int K, bool bias_on_logits, float scale) {
    __shared__ float logits[kMaxRouterE];
    const int m = blockIdx.x;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x / 32;

    for (int e = warp; e < E; e += warps) {
        float acc = 0.0f;
        const float* w = weight + static_cast<size_t>(e) * shortcut_size;
        const float* x = shortcut + static_cast<size_t>(m) * shortcut_size;
        for (int h = lane; h < shortcut_size; h += 32) {
            acc = fmaf(w[h], x[h], acc);
        }
        for (int off = 16; off > 0; off >>= 1) {
#if !defined(__HIP_PLATFORM_AMD__)
            acc += __shfl_down_sync(0xffffffffu, acc, off);
#else
            acc += __shfl_down(acc, off, 32);
#endif
        }
        if (lane == 0) {
            logits[e] = acc + (bias ? bias[e] : 0.0f);
        }
    }
    __syncthreads();

    if (threadIdx.x != 0) return;
    float selected_score[kMaxRouterK];
    float selected_prob[kMaxRouterK];
    int selected_id[kMaxRouterK];
    for (int k = 0; k < K; ++k) {
        selected_score[k] = -std::numeric_limits<float>::infinity();
        selected_prob[k] = 0.0f;
        selected_id[k] = std::numeric_limits<int>::max();
    }

    for (int e = 0; e < E; ++e) {
        const float z = logits[e];
        const float p = (z >= 0.0f)
            ? 1.0f / (1.0f + expf(-z))
            : expf(z) / (1.0f + expf(z));
        const float score = (bias_on_logits ? z : p) + (exp_b ? exp_b[e] : 0.0f);
        int pos = K;
        for (int k = 0; k < K; ++k) {
            if (score > selected_score[k] ||
                (score == selected_score[k] && e < selected_id[k])) {
                pos = k;
                break;
            }
        }
        if (pos == K) continue;
        for (int k = K - 1; k > pos; --k) {
            selected_score[k] = selected_score[k - 1];
            selected_prob[k] = selected_prob[k - 1];
            selected_id[k] = selected_id[k - 1];
        }
        selected_score[pos] = score;
        selected_prob[pos] = p;
        selected_id[pos] = e;
    }

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) sum += selected_prob[k];
    const float denom = fmaxf(sum, kWeightFloor);
    for (int k = 0; k < K; ++k) {
        out_ids[static_cast<size_t>(m) * K + k] = selected_id[k];
        out_weights[static_cast<size_t>(m) * K + k] =
            selected_prob[k] / denom * scale;
    }
}

__global__ void resident_desc_kernel(
    const int32_t* __restrict__ ids, const float* __restrict__ weights,
    int K, int E, int layer, const uint8_t* __restrict__ bank_up,
    const uint8_t* __restrict__ bank_down, size_t up_stride, size_t down_stride,
    void** __restrict__ up_desc, void** __restrict__ down_desc,
    float* __restrict__ weight_desc, int32_t* __restrict__ count) {
    if (threadIdx.x != 0) return;
    int n = 0;
    for (int k = 0; k < K && n < kMaxUnique; ++k) {
        const int e = ids[k];
        if (e < 0 || e >= E) continue;
        const size_t slot = static_cast<size_t>(layer) * E + e;
        up_desc[n] = const_cast<uint8_t*>(bank_up + slot * up_stride);
        down_desc[n] = const_cast<uint8_t*>(bank_down + slot * down_stride);
        weight_desc[n] = weights[k];
        ++n;
    }
    count[0] = n;
}

__global__ void cache_desc_kernel(
    const MoeCacheDispatchList* __restrict__ hit,
    const MoeCacheDispatchList* __restrict__ miss,
    const uint8_t* __restrict__ bank_up, const uint8_t* __restrict__ bank_down,
    size_t up_stride, size_t down_stride,
    void** __restrict__ up_desc, void** __restrict__ down_desc,
    float* __restrict__ weight_desc,
    void** __restrict__ miss_up_desc, void** __restrict__ miss_down_desc,
    float* __restrict__ miss_weight_desc,
    int32_t* __restrict__ hit_count, int32_t* __restrict__ miss_count) {
    const int u = threadIdx.x;
    if (u < kMaxUnique) {
        if (u < hit->num_unique) {
            const int slot = hit->slot_id[u];
            const int row = hit->row_off[u];
            up_desc[u] = const_cast<uint8_t*>(bank_up + static_cast<size_t>(slot) * up_stride);
            down_desc[u] = const_cast<uint8_t*>(bank_down + static_cast<size_t>(slot) * down_stride);
            weight_desc[u] = (row >= 0 && row < hit->num_pairs) ? hit->row_wt[row] : 0.0f;
        }
        if (u < miss->num_unique) {
            const int slot = miss->slot_id[u];
            const int row = miss->row_off[u];
            miss_up_desc[u] = const_cast<uint8_t*>(bank_up + static_cast<size_t>(slot) * up_stride);
            miss_down_desc[u] = const_cast<uint8_t*>(bank_down + static_cast<size_t>(slot) * down_stride);
            miss_weight_desc[u] = (row >= 0 && row < miss->num_pairs) ? miss->row_wt[row] : 0.0f;
        }
    }
    if (u == 0) {
        hit_count[0] = hit->num_unique;
        miss_count[0] = miss->num_unique;
    }
}

__global__ void legacy_desc_kernel(
    const int32_t* __restrict__ slot, const float* __restrict__ weight,
    const uint8_t* __restrict__ bank_up, const uint8_t* __restrict__ bank_down,
    size_t up_stride, size_t down_stride,
    void** __restrict__ up_desc, void** __restrict__ down_desc,
    float* __restrict__ weight_desc) {
    if (threadIdx.x != 0) return;
    up_desc[0] = const_cast<uint8_t*>(bank_up + static_cast<size_t>(slot[0]) * up_stride);
    down_desc[0] = const_cast<uint8_t*>(bank_down + static_cast<size_t>(slot[0]) * down_stride);
    weight_desc[0] = weight[0];
}

__global__ void resident_stats_kernel(
    uint64_t* __restrict__ lookups, uint64_t* __restrict__ hits, int M, int K) {
    if (threadIdx.x == 0) {
        lookups[0] += static_cast<uint64_t>(M) * K;
        hits[0] += static_cast<uint64_t>(M) * K;
    }
}

void check_cuda(cudaError_t st, const char* what) {
    if (st != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(st));
    }
}

}  // namespace

struct NemoChonkMoePool::State {
    struct LayerRuntime {
        int E = 0;
        int ff = 0;
        int H = 0;
        int D = 0;
        int shortcut = 0;
        uint32_t up_type = 0;
        uint32_t down_type = 0;
        float* d_router_weight = nullptr;
        float* d_router_bias = nullptr;
        float* d_exp_probs_b = nullptr;
        int32_t* d_topk_ids = nullptr;
        float* d_topk_w = nullptr;
        bool router_bias_on_logits = false;
    };

    NemoChonkConfig cfg;
    std::vector<LayerRuntime> rt;
    std::vector<const int32_t*> pending_ids;
    std::vector<const float*> pending_w;
    MappedExpertLayout layout;
    MappedHostExpertStore store;
    InGraphMoeCache cache;
    NemoChonkMoePoolMode actual_mode = NemoChonkMoePoolMode::Resident;
    void* arena = nullptr;
    size_t arena_bytes = 0;
    size_t bank_bytes = 0;
    uint8_t* bank_up = nullptr;
    uint8_t* bank_down = nullptr;
    int slots = 0;
    int fill_ctas = 4;
    int max_ff = 0;

    void** d_up_desc = nullptr;
    void** d_down_desc = nullptr;
    float* d_weight_desc = nullptr;
    float* d_inter = nullptr;
    int32_t* d_resident_count = nullptr;
    int32_t* d_hit_count = nullptr;
    int32_t* d_miss_count = nullptr;
    uint64_t* d_lookups = nullptr;
    uint64_t* d_hits = nullptr;
    int32_t* d_legacy_slot = nullptr;
    float* d_legacy_weight = nullptr;
    int32_t* d_prefill_idx = nullptr;
    float* d_prefill_w = nullptr;
    cudaStream_t last_stream = nullptr;

    // Path D host-side LRU and telemetry. Slots are explicit staging banks.
    std::vector<int32_t> legacy_owner_layer;
    std::vector<int32_t> legacy_owner_expert;
    std::vector<int> legacy_lru;  // MRU at front
    uint64_t legacy_lookups = 0;
    uint64_t legacy_hits = 0;
    uint64_t legacy_misses = 0;
    uint64_t legacy_bytes = 0;

    // Path B telemetry is accumulated on the CPU because prefill is allowed to sync.
    uint64_t prefill_lookups = 0;
    uint64_t prefill_hits = 0;
    uint64_t prefill_misses = 0;
    uint64_t prefill_bytes = 0;

    ~State() {
        if (cache.is_initialized()) cache.release();
        store.release();
        if (d_up_desc) cudaFree(d_up_desc);
        if (d_down_desc) cudaFree(d_down_desc);
        if (d_weight_desc) cudaFree(d_weight_desc);
        if (d_inter) cudaFree(d_inter);
        if (d_resident_count) cudaFree(d_resident_count);
        if (d_hit_count) cudaFree(d_hit_count);
        if (d_miss_count) cudaFree(d_miss_count);
        if (d_lookups) cudaFree(d_lookups);
        if (d_hits) cudaFree(d_hits);
        if (d_legacy_slot) cudaFree(d_legacy_slot);
        if (d_legacy_weight) cudaFree(d_legacy_weight);
        if (d_prefill_idx) cudaFree(d_prefill_idx);
        if (d_prefill_w) cudaFree(d_prefill_w);
        for (auto& r : rt) {
            if (r.d_router_weight) cudaFree(r.d_router_weight);
            if (r.d_router_bias) cudaFree(r.d_router_bias);
            if (r.d_exp_probs_b) cudaFree(r.d_exp_probs_b);
            if (r.d_topk_ids) cudaFree(r.d_topk_ids);
            if (r.d_topk_w) cudaFree(r.d_topk_w);
        }
    }

    LayerRuntime& layer(int index) {
        if (index < 0 || index >= static_cast<int>(rt.size())) {
            throw std::runtime_error("NemoChonkMoePool: invalid MoE layer");
        }
        return rt[index];
    }

    void finish_resident_one(int index, const float* latent, float* out,
                             bool add_to_y, cudaStream_t stream,
                             bool count_stats = true) {
        auto& r = layer(index);
        resident_desc_kernel<<<1, 64, 0, stream>>>(
            pending_ids[index], pending_w[index], cfg.top_k, r.E, index,
            bank_up, bank_down, layout.up_stride, layout.down_stride,
            d_up_desc, d_down_desc, d_weight_desc, d_resident_count);
        check_cuda(cudaGetLastError(), "resident_desc_kernel");
        if (!add_to_y) {
            check_cuda(cudaMemsetAsync(out, 0, static_cast<size_t>(r.H) * sizeof(float), stream),
                       "resident output clear");
        }
        ggml_q::launch_ggml_moe_up_relu2_m1(
            r.up_type, reinterpret_cast<const void* const*>(d_up_desc), latent,
            d_inter, cfg.top_k, r.ff, r.D, stream, d_resident_count);
        ggml_q::launch_ggml_moe_down_weighted_m1(
            r.down_type, reinterpret_cast<const void* const*>(d_down_desc), d_inter,
            d_weight_desc, out, cfg.top_k, r.H, r.ff, true, stream, d_resident_count);
        if (count_stats) {
            resident_stats_kernel<<<1, 1, 0, stream>>>(d_lookups, d_hits, 1, cfg.top_k);
            check_cuda(cudaGetLastError(), "resident_stats_kernel");
        }
    }

    void finish_cache_one(int index, const float* latent, float* out,
                          bool add_to_y, cudaStream_t stream) {
        auto& r = layer(index);
        cache_desc_kernel<<<1, kMaxUnique, 0, stream>>>(
            cache.d_hit_list(), cache.d_miss_list(), bank_up, bank_down,
            layout.up_stride, layout.down_stride,
            d_up_desc, d_down_desc, d_weight_desc,
            d_up_desc + kMaxUnique, d_down_desc + kMaxUnique,
            d_weight_desc + kMaxUnique, d_hit_count, d_miss_count);
        check_cuda(cudaGetLastError(), "cache_desc_kernel");
        if (!add_to_y) {
            check_cuda(cudaMemsetAsync(out, 0, static_cast<size_t>(r.H) * sizeof(float), stream),
                       "cache output clear");
        }

        // Hits consume the already resident banks immediately. Miss Up/Down are
        // joined independently with the split fill events.
        ggml_q::launch_ggml_moe_up_relu2_m1(
            r.up_type, reinterpret_cast<const void* const*>(d_up_desc), latent,
            d_inter, kMaxUnique, r.ff, r.D, stream, d_hit_count);
        ggml_q::launch_ggml_moe_down_weighted_m1(
            r.down_type, reinterpret_cast<const void* const*>(d_down_desc), d_inter,
            d_weight_desc, out, kMaxUnique, r.H, r.ff, true, stream, d_hit_count);
        cache.wait_gu_ready(stream);
        ggml_q::launch_ggml_moe_up_relu2_m1(
            r.up_type, reinterpret_cast<const void* const*>(d_up_desc + kMaxUnique), latent,
            d_inter, kMaxUnique, r.ff, r.D, stream, d_miss_count);
        cache.wait_down_ready(stream);
        ggml_q::launch_ggml_moe_down_weighted_m1(
            r.down_type, reinterpret_cast<const void* const*>(d_down_desc + kMaxUnique), d_inter,
            d_weight_desc + kMaxUnique, out, kMaxUnique, r.H, r.ff, true, stream, d_miss_count);
        cache.wait_book_ready(stream);
    }

    int legacy_find_slot(int index, int expert) const {
        for (int s = 0; s < slots; ++s) {
            if (legacy_owner_layer[s] == index && legacy_owner_expert[s] == expert) return s;
        }
        return -1;
    }

    void legacy_touch(int slot) {
        legacy_lru.erase(std::remove(legacy_lru.begin(), legacy_lru.end(), slot), legacy_lru.end());
        legacy_lru.insert(legacy_lru.begin(), slot);
    }

    void finish_legacy_one(int index, const int32_t* ids, const float* weights,
                           const float* latent, float* out, bool add_to_y,
                           cudaStream_t stream) {
        auto& r = layer(index);
        std::vector<int32_t> h_ids(cfg.top_k);
        std::vector<float> h_w(cfg.top_k);
        check_cuda(cudaMemcpyAsync(h_ids.data(), ids, cfg.top_k * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream), "legacy ids D2H");
        check_cuda(cudaMemcpyAsync(h_w.data(), weights, cfg.top_k * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream), "legacy weights D2H");
        check_cuda(cudaStreamSynchronize(stream), "legacy routing sync");
        if (!add_to_y) {
            check_cuda(cudaMemsetAsync(out, 0, static_cast<size_t>(r.H) * sizeof(float), stream),
                       "legacy output clear");
        }

        for (int k = 0; k < cfg.top_k; ++k) {
            const int e = h_ids[k];
            if (e < 0 || e >= r.E) continue;
            ++legacy_lookups;
            int slot = legacy_find_slot(index, e);
            if (slot >= 0) {
                ++legacy_hits;
                legacy_touch(slot);
            } else {
                ++legacy_misses;
                slot = -1;
                for (int s = 0; s < slots; ++s) {
                    if (legacy_owner_layer[s] < 0) { slot = s; break; }
                }
                if (slot < 0 && !legacy_lru.empty()) slot = legacy_lru.back();
                if (slot < 0) slot = 0;
                if (legacy_owner_layer[slot] >= 0) {
                    legacy_lru.erase(std::remove(legacy_lru.begin(), legacy_lru.end(), slot),
                                     legacy_lru.end());
                }
                const uint8_t* hu = store.host_expert_ptr(index, e, MoeTensorKind::Up);
                const uint8_t* hd = store.host_expert_ptr(index, e, MoeTensorKind::Down);
                const size_t ub = layout.layer_bytes(index, MoeTensorKind::Up);
                const size_t db = layout.layer_bytes(index, MoeTensorKind::Down);
                check_cuda(cudaMemcpyAsync(bank_up + static_cast<size_t>(slot) * layout.up_stride,
                                           hu, ub, cudaMemcpyHostToDevice, stream),
                           "legacy Up staging");
                check_cuda(cudaMemcpyAsync(bank_down + static_cast<size_t>(slot) * layout.down_stride,
                                           hd, db, cudaMemcpyHostToDevice, stream),
                           "legacy Down staging");
                // Path D is deliberately synchronous: no compute may observe a
                // partially staged expert.
                check_cuda(cudaStreamSynchronize(stream), "legacy staging sync");
                legacy_owner_layer[slot] = index;
                legacy_owner_expert[slot] = e;
                legacy_bytes += layout.layer_total_bytes(index);
                legacy_touch(slot);
            }

            check_cuda(cudaMemcpyAsync(d_legacy_slot, &slot, sizeof(slot),
                                       cudaMemcpyHostToDevice, stream), "legacy slot H2D");
            check_cuda(cudaMemcpyAsync(d_legacy_weight, &h_w[k], sizeof(float),
                                       cudaMemcpyHostToDevice, stream), "legacy weight H2D");
            legacy_desc_kernel<<<1, 1, 0, stream>>>(
                d_legacy_slot, d_legacy_weight, bank_up, bank_down,
                layout.up_stride, layout.down_stride,
                d_up_desc, d_down_desc, d_weight_desc);
            check_cuda(cudaGetLastError(), "legacy_desc_kernel");
            ggml_q::launch_ggml_moe_up_relu2_m1(
                r.up_type, reinterpret_cast<const void* const*>(d_up_desc), latent,
                d_inter, 1, r.ff, r.D, stream);
            ggml_q::launch_ggml_moe_down_weighted_m1(
                r.down_type, reinterpret_cast<const void* const*>(d_down_desc), d_inter,
                d_weight_desc, out, 1, r.H, r.ff, true, stream);
        }
    }

    void finish_sequential(int index, const float* latent, float* out, int M,
                           bool add_to_y, cudaStream_t stream) {
        auto& r = layer(index);
        for (int m = 0; m < M; ++m) {
            const int32_t* ids = pending_ids[index] + static_cast<size_t>(m) * cfg.top_k;
            const float* weights = pending_w[index] + static_cast<size_t>(m) * cfg.top_k;
            const float* x = latent + static_cast<size_t>(m) * r.D;
            float* y = out + static_cast<size_t>(m) * r.H;
            if (actual_mode == NemoChonkMoePoolMode::Resident) {
                pending_ids[index] = ids;
                pending_w[index] = weights;
                finish_resident_one(index, x, y, m == 0 ? add_to_y : true, stream, false);
            } else {
                finish_legacy_one(index, ids, weights, x, y, m == 0 ? add_to_y : true, stream);
            }
        }
        // Restore the row base for the next layer/driver call.
        pending_ids[index] -= static_cast<size_t>(M - 1) * cfg.top_k;
        pending_w[index] -= static_cast<size_t>(M - 1) * cfg.top_k;
        if (actual_mode == NemoChonkMoePoolMode::Resident) {
            resident_stats_kernel<<<1, 1, 0, stream>>>(d_lookups, d_hits, M, cfg.top_k);
            check_cuda(cudaGetLastError(), "resident_stats_kernel");
        }
        (void)r;
    }

    void finish_resident_batch(int index, const float* latent, float* out, int M,
                               __nv_bfloat16* bf16_scratch, float* f32_scratch,
                               cublasHandle_t cublas, bool add_to_y, cudaStream_t stream) {
        auto& r = layer(index);
        if (M <= 0 || M > kMaxTokens || M * cfg.top_k > kMaxPairs)
            throw std::runtime_error("NemoChonkMoePool: resident batch exceeds dispatch bounds");
        if (!add_to_y) {
            check_cuda(cudaMemsetAsync(out, 0, static_cast<size_t>(M) * r.H * sizeof(float), stream),
                       "resident batch output clear");
        }
        std::vector<int32_t> h_ids(static_cast<size_t>(M) * cfg.top_k);
        std::vector<float> h_w(h_ids.size());
        check_cuda(cudaMemcpyAsync(h_ids.data(), pending_ids[index],
                                   h_ids.size() * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream), "resident batch ids D2H");
        check_cuda(cudaMemcpyAsync(h_w.data(), pending_w[index],
                                   h_w.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream), "resident batch weights D2H");
        check_cuda(cudaStreamSynchronize(stream), "resident batch routing sync");

        std::map<int, std::vector<std::pair<int, float>>> grouped;
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < cfg.top_k; ++k) {
                const int e = h_ids[static_cast<size_t>(m) * cfg.top_k + k];
                if (e >= 0 && e < r.E)
                    grouped[e].push_back({m, h_w[static_cast<size_t>(m) * cfg.top_k + k]});
            }
        }
        std::vector<int32_t> flat_idx;
        std::vector<float> flat_w;
        std::vector<int> offsets(r.E, 0), counts(r.E, 0);
        flat_idx.reserve(h_ids.size());
        flat_w.reserve(h_w.size());
        for (const auto& entry : grouped) {
            const int e = entry.first;
            offsets[e] = static_cast<int>(flat_idx.size());
            counts[e] = static_cast<int>(entry.second.size());
            for (const auto& pair : entry.second) {
                flat_idx.push_back(pair.first);
                flat_w.push_back(pair.second);
            }
        }
        if (flat_idx.empty()) return;
        check_cuda(cudaMemcpyAsync(d_prefill_idx, flat_idx.data(),
                                   flat_idx.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream), "resident batch indices H2D");
        check_cuda(cudaMemcpyAsync(d_prefill_w, flat_w.data(),
                                   flat_w.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, stream), "resident batch weights H2D");
        check_cuda(cudaStreamSynchronize(stream), "resident batch dispatch sync");
        for (const auto& entry : grouped) {
            const int e = entry.first;
            const int off = offsets[e];
            const int cnt = counts[e];
            const size_t slot = static_cast<size_t>(index) * r.E + e;
            const uint8_t* up = bank_up + slot * layout.up_stride;
            const uint8_t* down = bank_down + slot * layout.down_stride;
            ggml_q::launch_ggml_moe_expert_multi_m_relu2(
                r.up_type, up, r.down_type, down,
                latent, out, d_prefill_idx + off, d_prefill_w + off,
                cnt, r.D, r.ff, bf16_scratch, f32_scratch, cublas, stream);
        }
        resident_stats_kernel<<<1, 1, 0, stream>>>(d_lookups, d_hits, M, cfg.top_k);
        check_cuda(cudaGetLastError(), "resident batch stats");
    }

    void finish_prefill(int index, const float* latent, float* out, int M,
                        __nv_bfloat16* bf16_scratch, float* f32_scratch,
                        cublasHandle_t cublas, bool add_to_y, cudaStream_t stream) {
        auto& r = layer(index);
        if (M <= 0 || M > kMaxTokens || M * cfg.top_k > kMaxPairs) {
            throw std::runtime_error("NemoChonkMoePool: prefill exceeds dispatch bounds");
        }
        if (!add_to_y) {
            check_cuda(cudaMemsetAsync(out, 0, static_cast<size_t>(M) * r.H * sizeof(float), stream),
                       "prefill output clear");
        }

        std::vector<int32_t> h_ids(static_cast<size_t>(M) * cfg.top_k);
        std::vector<float> h_w(h_ids.size());
        check_cuda(cudaMemcpyAsync(h_ids.data(), pending_ids[index], h_ids.size() * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream), "prefill ids D2H");
        check_cuda(cudaMemcpyAsync(h_w.data(), pending_w[index], h_w.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream), "prefill weights D2H");
        check_cuda(cudaStreamSynchronize(stream), "prefill routing sync");

        std::vector<int32_t> row_idx(r.E, -1);
        std::vector<int32_t> unique;
        std::vector<std::vector<std::pair<int, float>>> rows;
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < cfg.top_k; ++k) {
                const int e = h_ids[static_cast<size_t>(m) * cfg.top_k + k];
                if (e < 0 || e >= r.E) continue;
                if (row_idx[e] < 0) {
                    row_idx[e] = static_cast<int>(unique.size());
                    unique.push_back(e);
                    rows.emplace_back();
                }
                rows[row_idx[e]].emplace_back(m, h_w[static_cast<size_t>(m) * cfg.top_k + k]);
            }
        }
        if (unique.empty()) return;

        std::vector<int32_t> flat_idx;
        std::vector<float> flat_w;
        std::vector<int> offsets(r.E, 0), counts(r.E, 0);
        flat_idx.reserve(h_ids.size());
        flat_w.reserve(h_w.size());
        for (int e : unique) {
            offsets[e] = static_cast<int>(flat_idx.size());
            counts[e] = static_cast<int>(rows[row_idx[e]].size());
            for (auto& tw : rows[row_idx[e]]) {
                flat_idx.push_back(tw.first);
                flat_w.push_back(tw.second);
            }
        }
        check_cuda(cudaMemcpyAsync(d_prefill_idx, flat_idx.data(), flat_idx.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream), "prefill indices H2D");
        check_cuda(cudaMemcpyAsync(d_prefill_w, flat_w.data(), flat_w.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, stream), "prefill weights H2D");
        check_cuda(cudaStreamSynchronize(stream), "prefill dispatch sync");

        // Determine the same head-hit/cold-miss split that stream_prefill_layer
        // will use, before borrowing and invalidating the tail directory range.
        std::vector<int32_t> h_map(r.E);
        check_cuda(cudaMemcpyAsync(h_map.data(), cache.d_map() + static_cast<size_t>(index) * r.E,
                                   r.E * sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
                   "prefill map D2H");
        check_cuda(cudaStreamSynchronize(stream), "prefill map sync");
        const int borrow = std::max(1, std::min(slots, slots / 3));
        const int head_slots = slots - borrow;
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < cfg.top_k; ++k) {
                const int e = h_ids[static_cast<size_t>(m) * cfg.top_k + k];
                if (e < 0 || e >= r.E) continue;
                ++prefill_lookups;
                if (h_map[e] >= 0 && h_map[e] < head_slots) ++prefill_hits;
                else ++prefill_misses;
            }
        }
        for (int e : unique) {
            if (!(h_map[e] >= 0 && h_map[e] < head_slots)) {
                prefill_bytes += layout.layer_total_bytes(index);
            }
        }

        cache.begin_prefill_borrow(borrow, stream);
        PrefillWaveCallback cb;
        cb.run_wave = [&](const int32_t* expert_ids, const uint8_t* const*,
                          const uint8_t* const* up_ptrs, const uint8_t* const* down_ptrs,
                          int count, cudaEvent_t ev_wait_down, cudaStream_t wave_stream) {
            if (ev_wait_down) check_cuda(cudaStreamWaitEvent(wave_stream, ev_wait_down, 0),
                                         "prefill wave wait");
            for (int w = 0; w < count; ++w) {
                const int e = expert_ids[w];
                const int off = offsets[e];
                const int cnt = counts[e];
                if (cnt <= 0) continue;
                ggml_q::launch_ggml_moe_expert_multi_m_relu2(
                    r.up_type, up_ptrs[w], r.down_type, down_ptrs[w],
                    latent, out, d_prefill_idx + off, d_prefill_w + off,
                    cnt, r.D, r.ff, bf16_scratch, f32_scratch, cublas, wave_stream);
            }
        };
        cache.stream_prefill_layer(index, unique.data(), static_cast<int>(unique.size()), cb, stream);
        cache.end_prefill_borrow(stream);
    }
};

void launch_nemochonk_router(
    const float* d_router_weight, const float* d_router_bias,
    const float* d_exp_probs_b, const float* d_shortcut,
    int32_t* d_topk_ids, float* d_topk_weights,
    int M, int shortcut_size, int E, int K,
    bool router_bias_on_logits, float expert_weights_scale, cudaStream_t stream) {
    if (M <= 0 || shortcut_size <= 0 || E <= 0 || E > kMaxRouterE ||
        K <= 0 || K > kMaxRouterK || K > E || !d_router_weight || !d_shortcut ||
        !d_topk_ids || !d_topk_weights) {
        throw std::runtime_error("launch_nemochonk_router: invalid geometry or pointers");
    }
    nemochonk_router_kernel<<<M, 256, 0, stream>>>(
        d_router_weight, d_router_bias, d_exp_probs_b, d_shortcut,
        d_topk_ids, d_topk_weights, shortcut_size, E, K,
        router_bias_on_logits, expert_weights_scale);
    check_cuda(cudaGetLastError(), "nemochonk_router_kernel");
}

NemoChonkMoePool::~NemoChonkMoePool() { release(); }

void NemoChonkMoePool::init(const NemoChonkConfig& cfg,
                            const std::vector<NemoChonkMoeLayer>& layers,
                            void* vram_base, size_t vram_bytes,
                            NemoChonkMoePoolMode mode, int num_slots, int fill_ctas) {
    release();
    state_ = new State;
    try {
        State& s = *state_;
        if (layers.empty() || cfg.num_experts <= 0 || cfg.hidden_size <= 0 ||
            cfg.moe_latent_size <= 0 || cfg.top_k <= 0 || cfg.top_k > kMaxRouterK ||
            !vram_base || vram_bytes == 0) {
            throw std::runtime_error("NemoChonkMoePool::init: invalid configuration");
        }
        s.cfg = cfg;
        s.cfg.n_moe_layers = static_cast<int>(layers.size());
        s.arena = vram_base;
        s.arena_bytes = vram_bytes;
        s.fill_ctas = fill_ctas > 0 ? fill_ctas : 4;
        s.rt.resize(layers.size());
        s.pending_ids.resize(layers.size(), nullptr);
        s.pending_w.resize(layers.size(), nullptr);

        const int L = static_cast<int>(layers.size());
        const int E = cfg.num_experts;
        std::vector<size_t> gate_bytes(L, 0), up_bytes(L), down_bytes(L);
        for (int l = 0; l < L; ++l) {
            const auto& spec = layers[l];
            if (spec.ff <= 0 || !spec.up || !spec.down) {
                throw std::runtime_error("NemoChonkMoePool::init: incomplete layer spec");
            }
            auto& r = s.rt[l];
            r.E = E;
            r.ff = spec.ff;
            r.H = cfg.hidden_size;
            r.D = cfg.moe_latent_size;
            r.shortcut = spec.shortcut_size > 0 ? spec.shortcut_size : r.D;
            r.up_type = spec.up_type;
            r.down_type = spec.down_type;
            r.router_bias_on_logits = spec.router_bias_on_logits;
            s.max_ff = std::max(s.max_ff, r.ff);
            up_bytes[l] = ggml_q::row_bytes(spec.up_type, r.D) * static_cast<size_t>(r.ff);
            down_bytes[l] = ggml_q::row_bytes(spec.down_type, r.ff) * static_cast<size_t>(r.H);
        }
        s.layout = MappedExpertLayout::make_heterogeneous(E, gate_bytes, up_bytes, down_bytes);
        const size_t slot_bytes = s.layout.up_stride + s.layout.down_stride;
        if (slot_bytes == 0) throw std::runtime_error("NemoChonkMoePool::init: empty expert layout");

        const size_t resident_bytes = static_cast<size_t>(L) * E * slot_bytes;
        if (mode == NemoChonkMoePoolMode::Auto && resident_bytes <= vram_bytes) {
            mode = NemoChonkMoePoolMode::Resident;
        } else if (mode == NemoChonkMoePoolMode::Auto) {
            mode = NemoChonkMoePoolMode::InGraphCache;
        }
        s.actual_mode = mode;

        if (mode == NemoChonkMoePoolMode::Resident) {
            s.slots = L * E;
            s.bank_bytes = resident_bytes;
        } else {
            if (num_slots <= 0) num_slots = static_cast<int>(vram_bytes / slot_bytes);
            s.slots = num_slots;
            if (s.slots <= 0) throw std::runtime_error("NemoChonkMoePool::init: no VRAM slots");
            s.bank_bytes = static_cast<size_t>(s.slots) * slot_bytes;
            if (s.bank_bytes > vram_bytes) {
                throw std::runtime_error("NemoChonkMoePool::init: VRAM bank budget exceeded");
            }
            if (mode == NemoChonkMoePoolMode::Legacy) s.slots = std::min(s.slots, L * E);
            if (mode == NemoChonkMoePoolMode::Legacy) {
                s.bank_bytes = static_cast<size_t>(s.slots) * slot_bytes;
            }
        }
        if (s.bank_bytes > vram_bytes) throw std::runtime_error("NemoChonkMoePool::init: arena too small");
        s.bank_up = static_cast<uint8_t*>(vram_base);
        s.bank_down = s.bank_up + static_cast<size_t>(s.slots) * s.layout.up_stride;

        MappedHostStoreOptions store_opts;
        store_opts.allow_zero_copy = (mode == NemoChonkMoePoolMode::InGraphCache);
        if (!s.store.init(0, s.layout, store_opts)) {
            if (mode == NemoChonkMoePoolMode::InGraphCache) {
                throw std::runtime_error("NemoChonkMoePool::init: zero-copy host store unavailable");
            }
        }
        for (int l = 0; l < L; ++l) {
            const auto& spec = layers[l];
            const size_t up_b = s.layout.layer_bytes(l, MoeTensorKind::Up);
            const size_t dn_b = s.layout.layer_bytes(l, MoeTensorKind::Down);
            if (mode == NemoChonkMoePoolMode::Resident) {
                for (int e = 0; e < E; ++e) {
                    uint8_t* hu = s.store.host_expert_ptr(l, e, MoeTensorKind::Up);
                    uint8_t* hd = s.store.host_expert_ptr(l, e, MoeTensorKind::Down);
                    if (!hu || !hd) throw std::runtime_error("NemoChonkMoePool::init: host expert store");
                    std::memcpy(hu, spec.up[e], up_b);
                    std::memcpy(hd, spec.down[e], dn_b);
                    const size_t slot = static_cast<size_t>(l) * E + e;
                    check_cuda(cudaMemcpyAsync(s.bank_up + slot * s.layout.up_stride,
                                               spec.up[e], up_b,
                                               cudaMemcpyHostToDevice, nullptr),
                               "resident Up upload");
                    check_cuda(cudaMemcpyAsync(s.bank_down + slot * s.layout.down_stride,
                                               spec.down[e], dn_b,
                                               cudaMemcpyHostToDevice, nullptr),
                               "resident Down upload");
                }
            } else {
                const int n_threads = std::min(E, 16);
                if (n_threads <= 1 || up_b * static_cast<size_t>(E) < (8ULL << 20)) {
                    for (int e = 0; e < E; ++e) {
                        uint8_t* hu = s.store.host_expert_ptr(l, e, MoeTensorKind::Up);
                        uint8_t* hd = s.store.host_expert_ptr(l, e, MoeTensorKind::Down);
                        if (hu && spec.up[e]) std::memcpy(hu, spec.up[e], up_b);
                        if (hd && spec.down[e]) std::memcpy(hd, spec.down[e], dn_b);
                    }
                } else {
                    std::vector<std::thread> workers;
                    workers.reserve(static_cast<size_t>(n_threads));
                    for (int t = 0; t < n_threads; ++t) {
                        const int e0 = (t * E) / n_threads;
                        const int e1 = ((t + 1) * E) / n_threads;
                        workers.emplace_back([&, e0, e1]() {
                            for (int e = e0; e < e1; ++e) {
                                uint8_t* hu = s.store.host_expert_ptr(l, e, MoeTensorKind::Up);
                                uint8_t* hd = s.store.host_expert_ptr(l, e, MoeTensorKind::Down);
                                if (hu && spec.up[e]) std::memcpy(hu, spec.up[e], up_b);
                                if (hd && spec.down[e]) std::memcpy(hd, spec.down[e], dn_b);
                            }
                        });
                    }
                    for (auto& w : workers) w.join();
                }
            }
#if !defined(_WIN32)
            if (spec.mmap_backed && E > 0) {
                auto drop_mmap = [](const void* base, size_t len) {
                    if (!base || len < 4096) return;
                    const uintptr_t a = reinterpret_cast<uintptr_t>(base);
                    const uintptr_t start = (a + 4095u) & ~uintptr_t(4095u);
                    const uintptr_t end = (a + len) & ~uintptr_t(4095u);
                    if (end > start) (void)madvise(reinterpret_cast<void*>(start), end - start, MADV_DONTNEED);
                };
                drop_mmap(spec.up[0], up_b * static_cast<size_t>(E));
                drop_mmap(spec.down[0], dn_b * static_cast<size_t>(E));
            }
#endif
        }
        if (mode == NemoChonkMoePoolMode::Resident) check_cuda(cudaDeviceSynchronize(), "resident upload sync");

        if (mode == NemoChonkMoePoolMode::InGraphCache) {
            MoeCacheConfig cc;
            cc.num_layers = L;
            cc.num_experts = E;
            cc.num_slots = s.slots;
            cc.fill_ctas = s.fill_ctas;
            s.cache.init(cc, s.store, vram_base, s.bank_bytes, 0);
            s.bank_up = s.cache.bank_ptr(MoeTensorKind::Up);
            s.bank_down = s.cache.bank_ptr(MoeTensorKind::Down);
        } else if (mode == NemoChonkMoePoolMode::Legacy) {
            s.legacy_owner_layer.assign(s.slots, -1);
            s.legacy_owner_expert.assign(s.slots, -1);
        }

        for (int l = 0; l < L; ++l) {
            const auto& spec = layers[l];
            auto& r = s.rt[l];
            if (spec.router_weight) {
                check_cuda(cudaMalloc(&r.d_router_weight, static_cast<size_t>(E) * r.shortcut * sizeof(float)),
                           "router weight alloc");
                check_cuda(cudaMemcpy(r.d_router_weight, spec.router_weight,
                                      static_cast<size_t>(E) * r.shortcut * sizeof(float),
                                      cudaMemcpyHostToDevice), "router weight upload");
            }
            if (spec.router_bias) {
                check_cuda(cudaMalloc(&r.d_router_bias, E * sizeof(float)), "router bias alloc");
                check_cuda(cudaMemcpy(r.d_router_bias, spec.router_bias, E * sizeof(float),
                                      cudaMemcpyHostToDevice), "router bias upload");
            }
            if (spec.exp_probs_b) {
                check_cuda(cudaMalloc(&r.d_exp_probs_b, E * sizeof(float)), "router exp_b alloc");
                check_cuda(cudaMemcpy(r.d_exp_probs_b, spec.exp_probs_b, E * sizeof(float),
                                      cudaMemcpyHostToDevice), "router exp_b upload");
            }
            check_cuda(cudaMalloc(&r.d_topk_ids, kMaxTokens * cfg.top_k * sizeof(int32_t)),
                       "top-k ids alloc");
            check_cuda(cudaMalloc(&r.d_topk_w, kMaxTokens * cfg.top_k * sizeof(float)),
                       "top-k weights alloc");
        }

        check_cuda(cudaMalloc(&s.d_up_desc, 2 * kMaxUnique * sizeof(void*)), "Up descriptors alloc");
        check_cuda(cudaMalloc(&s.d_down_desc, 2 * kMaxUnique * sizeof(void*)), "Down descriptors alloc");
        check_cuda(cudaMalloc(&s.d_weight_desc, 2 * kMaxUnique * sizeof(float)), "weight descriptors alloc");
        check_cuda(cudaMalloc(&s.d_inter, static_cast<size_t>(kMaxUnique) * s.max_ff * sizeof(float)),
                   "MoE intermediate alloc");
        check_cuda(cudaMalloc(&s.d_resident_count, sizeof(int32_t)), "resident count alloc");
        check_cuda(cudaMalloc(&s.d_hit_count, sizeof(int32_t)), "hit count alloc");
        check_cuda(cudaMalloc(&s.d_miss_count, sizeof(int32_t)), "miss count alloc");
        check_cuda(cudaMalloc(&s.d_lookups, sizeof(uint64_t)), "lookup stats alloc");
        check_cuda(cudaMalloc(&s.d_hits, sizeof(uint64_t)), "hit stats alloc");
        check_cuda(cudaMalloc(&s.d_legacy_slot, sizeof(int32_t)), "legacy slot alloc");
        check_cuda(cudaMalloc(&s.d_legacy_weight, sizeof(float)), "legacy weight alloc");
        check_cuda(cudaMalloc(&s.d_prefill_idx, kMaxPairs * sizeof(int32_t)), "prefill indices alloc");
        check_cuda(cudaMalloc(&s.d_prefill_w, kMaxPairs * sizeof(float)), "prefill weights alloc");
        check_cuda(cudaMemset(s.d_lookups, 0, sizeof(uint64_t)), "lookup stats reset");
        check_cuda(cudaMemset(s.d_hits, 0, sizeof(uint64_t)), "hit stats reset");
    } catch (...) {
        release();
        throw;
    }
}

void NemoChonkMoePool::release() {
    delete state_;
    state_ = nullptr;
}

void NemoChonkMoePool::begin_decode_m1(int moe_layer, const int32_t* d_ids,
                                       const float* d_weights, cudaStream_t stream) {
    if (!state_ || !d_ids || !d_weights) throw std::runtime_error("NemoChonkMoePool::begin_decode_m1");
    State& s = *state_;
    s.layer(moe_layer);
    s.pending_ids[moe_layer] = d_ids;
    s.pending_w[moe_layer] = d_weights;
    s.last_stream = stream;
    // The direct decode entry point must perform the same cache directory
    // assign/fill/book as begin_layer_async(M=1).  Without these launches the
    // hit/miss lists are stale even though the MoE launchers themselves run.
    if (s.actual_mode == NemoChonkMoePoolMode::InGraphCache) {
        s.cache.launch_assign(moe_layer, d_ids, d_weights, 1, s.cfg.top_k, stream);
        s.cache.launch_fill_async(stream, moe_layer);
        s.cache.launch_book_async(stream);
    }
}

void NemoChonkMoePool::finish_decode_m1(int moe_layer, const float* d_latent,
                                        float* d_routed_out, bool add_to_y,
                                        cudaStream_t stream) {
    finish_layer(moe_layer, d_latent, d_routed_out, 1, nullptr, nullptr, nullptr, stream, add_to_y);
}

void NemoChonkMoePool::begin_layer_async(int moe_layer, const float* d_shortcut, int M,
                                         cudaStream_t compute_stream) {
    if (!state_ || !d_shortcut || M <= 0 || M > kMaxTokens || M * state_->cfg.top_k > kMaxPairs) {
        throw std::runtime_error("NemoChonkMoePool::begin_layer_async: invalid batch");
    }
    State& s = *state_;
    auto& r = s.layer(moe_layer);
    if (!r.d_router_weight) throw std::runtime_error("NemoChonkMoePool::begin_layer_async: no router");
    launch_nemochonk_router(r.d_router_weight, r.d_router_bias, r.d_exp_probs_b, d_shortcut,
                            r.d_topk_ids, r.d_topk_w, M, r.shortcut, r.E, s.cfg.top_k,
                            r.router_bias_on_logits, s.cfg.expert_weights_scale, compute_stream);
    s.pending_ids[moe_layer] = r.d_topk_ids;
    s.pending_w[moe_layer] = r.d_topk_w;
    s.last_stream = compute_stream;
    if (s.actual_mode == NemoChonkMoePoolMode::InGraphCache && M <= 8) {
        s.cache.launch_assign(moe_layer, r.d_topk_ids, r.d_topk_w, 1, s.cfg.top_k, compute_stream);
        s.cache.launch_fill_async(compute_stream, moe_layer);
        s.cache.launch_book_async(compute_stream);
    }
}

void NemoChonkMoePool::finish_layer(int moe_layer, const float* d_latent,
                                    float* d_routed_out, int M,
                                    __nv_bfloat16* d_bf16_scratch, float* d_f32_scratch,
                                    cublasHandle_t cublas, cudaStream_t compute_stream,
                                    bool add_to_y) {
    if (!state_ || !d_latent || !d_routed_out || M <= 0) {
        throw std::runtime_error("NemoChonkMoePool::finish_layer: invalid arguments");
    }
    State& s = *state_;
    auto& r = s.layer(moe_layer);
    if (!s.pending_ids[moe_layer] || !s.pending_w[moe_layer]) {
        throw std::runtime_error("NemoChonkMoePool::finish_layer: begin call required");
    }
    s.last_stream = compute_stream;
    if (M == 1) {
        if (s.actual_mode == NemoChonkMoePoolMode::InGraphCache) {
            s.finish_cache_one(moe_layer, d_latent, d_routed_out, add_to_y, compute_stream);
        } else if (s.actual_mode == NemoChonkMoePoolMode::Resident) {
            s.finish_resident_one(moe_layer, d_latent, d_routed_out, add_to_y, compute_stream);
        } else {
            s.finish_legacy_one(moe_layer, s.pending_ids[moe_layer], s.pending_w[moe_layer],
                                d_latent, d_routed_out, add_to_y, compute_stream);
        }
    } else if (s.actual_mode == NemoChonkMoePoolMode::InGraphCache && M <= 8) {
        // Small verify/decode batches (e.g. MTP-2 M=3): keep the in-graph VRAM cache hot
        // with zero CPU syncs instead of borrowing/resetting the cache directory.
        // Token 0 was already assigned/filled in begin_layer_async (overlapping GDP3/MQA).
        s.finish_cache_one(moe_layer, d_latent, d_routed_out, add_to_y, compute_stream);
        const int K = s.cfg.top_k;
        for (int m = 1; m < M; ++m) {
            s.cache.launch_assign(moe_layer, s.pending_ids[moe_layer] + static_cast<size_t>(m) * K,
                                  s.pending_w[moe_layer] + static_cast<size_t>(m) * K,
                                  1, K, compute_stream);
            s.cache.launch_fill_async(compute_stream, moe_layer);
            s.cache.launch_book_async(compute_stream);
            s.finish_cache_one(moe_layer,
                               d_latent + static_cast<size_t>(m) * r.D,
                               d_routed_out + static_cast<size_t>(m) * r.H,
                               add_to_y, compute_stream);
        }
    } else if (s.actual_mode == NemoChonkMoePoolMode::InGraphCache) {
        if (!d_bf16_scratch || !d_f32_scratch || !cublas) {
            throw std::runtime_error("NemoChonkMoePool::finish_layer: prefill scratch required");
        }
        s.finish_prefill(moe_layer, d_latent, d_routed_out, M,
                         d_bf16_scratch, d_f32_scratch, cublas, add_to_y, compute_stream);
    } else if (s.actual_mode == NemoChonkMoePoolMode::Resident &&
               d_bf16_scratch && d_f32_scratch && cublas) {
        s.finish_resident_batch(moe_layer, d_latent, d_routed_out, M,
                                d_bf16_scratch, d_f32_scratch, cublas,
                                add_to_y, compute_stream);
    } else {
        s.finish_sequential(moe_layer, d_latent, d_routed_out, M, add_to_y, compute_stream);
    }
}

void NemoChonkMoePool::reset_directory_after_prefill(cudaStream_t stream) {
    if (!state_) return;
    if (state_->actual_mode == NemoChonkMoePoolMode::InGraphCache &&
        state_->cache.prefill_borrow_active()) {
        state_->cache.end_prefill_borrow(stream);
    }
}

NemoChonkMoeCacheStats NemoChonkMoePool::stats() {
    NemoChonkMoeCacheStats out;
    if (!state_) return out;
    State& s = *state_;
    out.enabled = (s.actual_mode == NemoChonkMoePoolMode::InGraphCache);
    out.num_slots = s.slots;
    out.vram_mib = static_cast<double>(s.arena_bytes) / (1024.0 * 1024.0);
    out.fill_ctas = s.fill_ctas;
    if (s.actual_mode == NemoChonkMoePoolMode::InGraphCache) {
        MoeCacheStats c = s.cache.read_stats_sync(s.last_stream);
        out.hits = c.total_hits + s.prefill_hits;
        out.misses = c.total_misses + s.prefill_misses;
        out.bytes_fetched = c.total_bytes_h2d + s.prefill_bytes;
        const uint64_t lookups = c.total_lookups + s.prefill_lookups;
        out.hit_rate = lookups ? static_cast<double>(out.hits) / lookups : 0.0;
    } else if (s.actual_mode == NemoChonkMoePoolMode::Resident) {
        uint64_t lookups = 0, hits = 0;
        cudaStream_t stream = s.last_stream;
        check_cuda(cudaMemcpyAsync(&lookups, s.d_lookups, sizeof(lookups), cudaMemcpyDeviceToHost, stream),
                   "resident stats D2H");
        check_cuda(cudaMemcpyAsync(&hits, s.d_hits, sizeof(hits), cudaMemcpyDeviceToHost, stream),
                   "resident hits D2H");
        check_cuda(cudaStreamSynchronize(stream), "resident stats sync");
        out.hits = hits;
        out.misses = 0;
        out.hit_rate = lookups ? static_cast<double>(hits) / lookups : 0.0;
    } else {
        out.hits = s.legacy_hits;
        out.misses = s.legacy_misses;
        out.bytes_fetched = s.legacy_bytes;
        const uint64_t lookups = s.legacy_lookups;
        out.hit_rate = lookups ? static_cast<double>(out.hits) / lookups : 0.0;
    }
    out.vram_hits = out.hits;
    return out;
}

void NemoChonkMoePool::sync_all(cudaStream_t compute_stream) {
    if (!state_) return;
    if (state_->actual_mode == NemoChonkMoePoolMode::InGraphCache) {
        state_->cache.sync_all(compute_stream);
    } else {
        check_cuda(cudaStreamSynchronize(compute_stream), "pool stream sync");
    }
}

NemoChonkMoePoolMode NemoChonkMoePool::mode() const {
    return state_ ? state_->actual_mode : NemoChonkMoePoolMode::Resident;
}

int NemoChonkMoePool::num_slots() const { return state_ ? state_->slots : 0; }

}  // namespace nemochonk
}  // namespace hf
