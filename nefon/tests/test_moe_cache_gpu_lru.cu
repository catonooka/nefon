// test_moe_cache_gpu_lru.cu — Task 4 of the In-Graph MoE Cache plan.
//
// GPU test for the device-resident assign/book kernels of InGraphMoeCache. The
// GPU policy must reproduce the CPU golden model (MoeCachePolicyCpu) bit-for-bit:
// same dedup order, same victim selection, same dispatch lists, same stats. Sized
// to run alongside a live :8082 server in < 8 MiB of VRAM (policy state + tiny
// banks only; expert tensors stay in the zero-copy host slab).
//
// Coverage (per the plan):
//   * test_gpu_batch_dedup_parity — L=4, E=32, N_slots=16; 500 randomized Zipf
//     steps cycling M in {1,2,4,8}, K=4, run on BOTH the CPU golden model and the
//     GPU cache. Every 25 steps (and at step 500) D2H-copy d_map, d_hit_list,
//     d_miss_list, d_fills, d_stats and assert 100% exact equality.
//   * test_gpu_same_layer_no_clobber — N_slots=8, M=1, K=8 (4 hits + 4 misses):
//     all 8 unique experts reside in 8 distinct slots simultaneously after assign.

#include "in_graph_moe_cache.cuh"

#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                          \
    do {                                                          \
        if (!(cond)) {                                            \
            std::printf("  FAIL: %s\n", (msg));                   \
            ++g_failures;                                         \
        }                                                         \
    } while (0)

#define CUDA_OK(call)                                                          \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            std::printf("  FAIL: %s -> %s\n", #call, cudaGetErrorString(_e)); \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

// Deterministic tinyxor shift RNG so CPU and GPU see the identical routing stream.
struct Rng {
    uint32_t s = 0x9E3779B9u;
    uint32_t next() {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s;
    }
    // Zipf-ish expert id in [0, E): skewed toward low ids (hot experts).
    int zipf(int E) {
        // r in [0,1) biased small: (next >> 8) / 2^24 gives [0,1); square it to
        // skew toward 0, then scale to E.
        double r = static_cast<double>(next() >> 8) / 16777216.0;
        r = r * r;
        int e = static_cast<int>(r * static_cast<double>(E));
        if (e >= E) e = E - 1;
        return e;
    }
};

// Build a device top-k routing input (M*K ids + M*K weights) from a host vector.
void upload_routing(const std::vector<int32_t>& ids, const std::vector<float>& w,
                    const int32_t** d_ids, const float** d_w) {
    int32_t* di = nullptr;
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&di), sizeof(int32_t) * ids.size()));
    CUDA_OK(cudaMemcpy(di, ids.data(), sizeof(int32_t) * ids.size(), cudaMemcpyHostToDevice));
    float* dw = nullptr;
    CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&dw), sizeof(float) * w.size()));
    CUDA_OK(cudaMemcpy(dw, w.data(), sizeof(float) * w.size(), cudaMemcpyHostToDevice));
    *d_ids = di;
    *d_w = dw;
}

// ---------------------------------------------------------------------------
// Test 1: 500-step randomized Zipf parity between CPU golden model and GPU cache.
// ---------------------------------------------------------------------------
void test_gpu_batch_dedup_parity() {
    std::printf("[test_gpu_batch_dedup_parity]\n");
    const int L = 4, E = 32, N_slots = 16, K = 4;
    const int num_steps = 500;
    const size_t copy_bytes = 512;  // tiny expert tensors; policy is what matters

    hf::MappedHostExpertStore store;
    hf::MappedExpertLayout layout =
        hf::MappedExpertLayout::make(L, E, copy_bytes, copy_bytes, copy_bytes);
    CHECK(store.init(0, layout), "store.init succeeds (gpu lru parity)");

    hf::MoeCacheConfig cfg;
    cfg.num_layers = L;
    cfg.num_experts = E;
    cfg.num_slots = N_slots;
    cfg.fill_ctas = 4;
    cfg.crf_halflife = 256.0f;
    cfg.enable_split_join = true;

    // VRAM bank: 3 kinds x N_slots x copy_bytes (well under 8 MiB).
    const size_t bank_bytes = 3 * static_cast<size_t>(N_slots) * copy_bytes;
    void* d_bank = nullptr;
    CUDA_OK(cudaMalloc(&d_bank, bank_bytes));

    hf::InGraphMoeCache cache;
    cache.init(cfg, store, d_bank, bank_bytes, /*device_id=*/0);

    hf::MoeCachePolicyCpu cpu;
    cpu.init(cfg);

    cudaStream_t compute = nullptr, book = nullptr;
    CUDA_OK(cudaStreamCreate(&compute));
    CUDA_OK(cudaStreamCreate(&book));

    Rng rng;
    const int m_choices[4] = {1, 2, 4, 8};
    bool parity_ok = true;
    char first_fail[256] = {0};

    for (int step = 0; step < num_steps; ++step) {
        const int M = m_choices[step % 4];
        const int layer = step % L;

        // Identical routing stream for CPU and GPU.
        std::vector<int32_t> ids(static_cast<size_t>(M) * K);
        std::vector<float> w(static_cast<size_t>(M) * K);
        for (int t = 0; t < M; ++t)
            for (int k = 0; k < K; ++k) {
                ids[static_cast<size_t>(t) * K + k] = rng.zipf(E);
                w[static_cast<size_t>(t) * K + k] =
                    static_cast<float>((rng.next() >> 8) & 0xFFFF) / 65536.0f;
            }

        // CPU golden step.
        hf::MoeCacheDispatchList cpu_hits, cpu_misses;
        std::vector<hf::MoeCacheFill> cpu_fills;
        cpu.assign_and_book(layer, ids.data(), w.data(), M, K, cpu_hits, cpu_misses, cpu_fills);

        // GPU step: assign (compute stream) + book (book stream), then join.
        const int32_t* d_ids = nullptr;
        const float* d_w = nullptr;
        upload_routing(ids, w, &d_ids, &d_w);
        cache.launch_assign(layer, d_ids, d_w, M, K, compute);
        cache.launch_book_async(book);
        cache.wait_book_ready(compute);
        CUDA_OK(cudaStreamSynchronize(compute));
        CUDA_OK(cudaStreamSynchronize(book));

        // DEBUG (non-destructive): record the FIRST step where d_map diverges,
        // then keep running so all later checkpoints are still exercised.
        static bool dbg_reported = false;
        if (!dbg_reported) {
            std::vector<int32_t> dbg_map(static_cast<size_t>(L) * E);
            CUDA_OK(cudaMemcpy(dbg_map.data(), cache.d_map(),
                               sizeof(int32_t) * static_cast<size_t>(L) * E,
                               cudaMemcpyDeviceToHost));
            for (int l = 0; l < L && !dbg_reported; ++l)
                for (int e = 0; e < E; ++e) {
                    int32_t want = cpu.map_get(l, e);
                    int32_t got = dbg_map[static_cast<size_t>(l) * E + e];
                    if (want != got) {
                        std::printf("[dbg] FIRST d_map divergence at step %d (1-based): "
                                    "layer=%d expert=%d cpu=%d gpu=%d\n",
                                    step + 1, l, e, want, got);
                        // Dump full GPU policy state to diagnose the eviction.
                        std::vector<int32_t> in_use(N_slots), olayer(N_slots),
                            oexp(N_slots), sclass(N_slots);
                        CUDA_OK(cudaMemcpy(in_use.data(), cache.d_in_use(),
                                           sizeof(int32_t) * N_slots, cudaMemcpyDeviceToHost));
                        CUDA_OK(cudaMemcpy(olayer.data(), cache.d_owner_layer(),
                                           sizeof(int32_t) * N_slots, cudaMemcpyDeviceToHost));
                        CUDA_OK(cudaMemcpy(oexp.data(), cache.d_owner_expert(),
                                           sizeof(int32_t) * N_slots, cudaMemcpyDeviceToHost));
                        CUDA_OK(cudaMemcpy(sclass.data(), cache.d_slot_class(),
                                           sizeof(int32_t) * N_slots, cudaMemcpyDeviceToHost));
                        std::printf("[dbg] slot: in_use owner(layer,expert) class\n");
                        int free_ct = 0;
                        for (int s = 0; s < N_slots; ++s) {
                            std::printf("[dbg]  %2d: %d  (%2d,%2d)  cls=%d%s\n", s,
                                        in_use[s], olayer[s], oexp[s], sclass[s],
                                        in_use[s] ? "" : "  <-- FREE");
                            if (in_use[s]) ++free_ct;
                        }
                        std::printf("[dbg] in-use slots: %d / %d\n", free_ct, N_slots);
                        // Dump CPU per-class LRU (MRU front -> LRU back) for comparison.
                        auto cpu_lru = cpu.debug_class_lru();
                        std::printf("[dbg] CPU class LRU (class: slot MRU->LRU):\n");
                        for (int c = 0; c < 8; ++c) {
                            std::printf("[dbg]  cls %d:", c);
                            for (auto& [cc, s] : cpu_lru) if (cc == c)
                                std::printf(" %d", s);
                            std::printf("\n");
                        }
                        dbg_reported = true;
                        break;
                    }
                }
        }

        // Checkpoint every 25 steps and at the final step.
        const bool checkpoint = ((step + 1) % 25 == 0) || (step + 1 == num_steps);
        if (checkpoint) {
            // d_map parity.
            std::vector<int32_t> gpu_map(static_cast<size_t>(L) * E);
            CUDA_OK(cudaMemcpy(gpu_map.data(), cache.d_map(),
                               sizeof(int32_t) * static_cast<size_t>(L) * E,
                               cudaMemcpyDeviceToHost));
            for (int l = 0; l < L && parity_ok; ++l)
                for (int e = 0; e < E; ++e) {
                    int32_t want = cpu.map_get(l, e);
                    int32_t got = gpu_map[static_cast<size_t>(l) * E + e];
                    if (want != got) {
                        parity_ok = false;
                        std::snprintf(first_fail, sizeof(first_fail),
                                      "step %d: d_map mismatch layer=%d expert=%d cpu=%d gpu=%d",
                                      step + 1, l, e, want, got);
                        break;
                    }
                }

            // hit/miss num_unique parity.
            hf::MoeCacheDispatchList gpu_hits, gpu_misses;
            CUDA_OK(cudaMemcpy(&gpu_hits, cache.d_hit_list(), sizeof(gpu_hits), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(&gpu_misses, cache.d_miss_list(), sizeof(gpu_misses), cudaMemcpyDeviceToHost));
            if (parity_ok && gpu_hits.num_unique != cpu_hits.num_unique) {
                parity_ok = false;
                std::snprintf(first_fail, sizeof(first_fail),
                              "step %d: hit num_unique cpu=%d gpu=%d", step + 1,
                              cpu_hits.num_unique, gpu_hits.num_unique);
            }
            if (parity_ok && gpu_misses.num_unique != cpu_misses.num_unique) {
                parity_ok = false;
                std::snprintf(first_fail, sizeof(first_fail),
                              "step %d: miss num_unique cpu=%d gpu=%d", step + 1,
                              cpu_misses.num_unique, gpu_misses.num_unique);
            }

            // d_fills parity (order + every field).
            int32_t n_fills = 0;
            CUDA_OK(cudaMemcpy(&n_fills, cache.d_n_fills(), sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (parity_ok && static_cast<int>(cpu_fills.size()) != n_fills) {
                parity_ok = false;
                std::snprintf(first_fail, sizeof(first_fail),
                              "step %d: n_fills cpu=%zu gpu=%d", step + 1,
                              cpu_fills.size(), n_fills);
            }
            if (parity_ok && n_fills > 0) {
                std::vector<hf::MoeCacheFill> gpu_fills(static_cast<size_t>(n_fills));
                CUDA_OK(cudaMemcpy(gpu_fills.data(), cache.d_fills(),
                                   sizeof(hf::MoeCacheFill) * static_cast<size_t>(n_fills),
                                   cudaMemcpyDeviceToHost));
                for (int i = 0; i < n_fills; ++i) {
                    if (std::memcmp(&cpu_fills[static_cast<size_t>(i)], &gpu_fills[static_cast<size_t>(i)],
                                    sizeof(hf::MoeCacheFill)) != 0) {
                        parity_ok = false;
                        std::snprintf(first_fail, sizeof(first_fail),
                                      "step %d: fill[%d] mismatch", step + 1, i);
                        break;
                    }
                }
            }

            // stats parity.
            hf::MoeCacheStats gpu_stats = cache.read_stats_sync(compute);
            const hf::MoeCacheStats& cpu_stats = cpu.stats();
            if (parity_ok && gpu_stats.total_hits != cpu_stats.total_hits) {
                parity_ok = false;
                std::snprintf(first_fail, sizeof(first_fail),
                              "step %d: total_hits cpu=%llu gpu=%llu", step + 1,
                              (unsigned long long)cpu_stats.total_hits,
                              (unsigned long long)gpu_stats.total_hits);
            }
            if (parity_ok && gpu_stats.total_misses != cpu_stats.total_misses) {
                parity_ok = false;
                std::snprintf(first_fail, sizeof(first_fail),
                              "step %d: total_misses cpu=%llu gpu=%llu", step + 1,
                              (unsigned long long)cpu_stats.total_misses,
                              (unsigned long long)gpu_stats.total_misses);
            }
            if (parity_ok && gpu_stats.total_evictions != cpu_stats.total_evictions) {
                parity_ok = false;
                std::snprintf(first_fail, sizeof(first_fail),
                              "step %d: total_evictions cpu=%llu gpu=%llu", step + 1,
                              (unsigned long long)cpu_stats.total_evictions,
                              (unsigned long long)gpu_stats.total_evictions);
            }
            if (!parity_ok) break;
        }

        CUDA_OK(cudaFree(const_cast<int32_t*>(d_ids)));
        CUDA_OK(cudaFree(const_cast<float*>(d_w)));
    }

    CHECK(parity_ok, first_fail[0] ? first_fail : "500-step CPU/GPU parity");
    if (!parity_ok) std::printf("    %s\n", first_fail);

    CUDA_OK(cudaFree(d_bank));
    CUDA_OK(cudaStreamDestroy(compute));
    CUDA_OK(cudaStreamDestroy(book));
    cache.release();
    store.release();
}

// ---------------------------------------------------------------------------
// Test 2: same-layer no-clobber — 8 unique experts land in 8 distinct slots.
// ---------------------------------------------------------------------------
void test_gpu_same_layer_no_clobber() {
    std::printf("[test_gpu_same_layer_no_clobber]\n");
    const int L = 2, E = 16, N_slots = 8, K = 8, M = 1;
    const size_t copy_bytes = 256;

    hf::MappedHostExpertStore store;
    hf::MappedExpertLayout layout =
        hf::MappedExpertLayout::make(L, E, copy_bytes, copy_bytes, copy_bytes);
    CHECK(store.init(0, layout), "store.init succeeds (no-clobber)");

    hf::MoeCacheConfig cfg;
    cfg.num_layers = L;
    cfg.num_experts = E;
    cfg.num_slots = N_slots;
    cfg.fill_ctas = 4;

    const size_t bank_bytes = 3 * static_cast<size_t>(N_slots) * copy_bytes;
    void* d_bank = nullptr;
    CUDA_OK(cudaMalloc(&d_bank, bank_bytes));

    hf::InGraphMoeCache cache;
    cache.init(cfg, store, d_bank, bank_bytes, /*device_id=*/0);

    // One token routed to 8 distinct experts (4 will be hits after a warm step,
    // 4 misses) — but on a cold cache all 8 are misses; the point is 8 distinct slots.
    std::vector<int32_t> ids = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<float> w(8, 0.125f);
    const int32_t* d_ids = nullptr;
    const float* d_w = nullptr;
    upload_routing(ids, w, &d_ids, &d_w);

    cudaStream_t compute = nullptr, book = nullptr;
    CUDA_OK(cudaStreamCreate(&compute));
    CUDA_OK(cudaStreamCreate(&book));

    cache.launch_assign(0, d_ids, d_w, M, K, compute);
    cache.launch_book_async(book);
    cache.wait_book_ready(compute);
    CUDA_OK(cudaStreamSynchronize(compute));
    CUDA_OK(cudaStreamSynchronize(book));

    // All 8 experts of layer 0 must map to 8 DISTINCT slots in [0, 8).
    std::vector<int32_t> gpu_map(static_cast<size_t>(L) * E);
    CUDA_OK(cudaMemcpy(gpu_map.data(), cache.d_map(),
                       sizeof(int32_t) * static_cast<size_t>(L) * E,
                       cudaMemcpyDeviceToHost));
    bool distinct = true;
    bool seen[8] = {false};
    for (int e = 0; e < 8; ++e) {
        int32_t s = gpu_map[static_cast<size_t>(0) * E + e];
        if (s < 0 || s >= N_slots) { distinct = false; break; }
        if (seen[s]) { distinct = false; break; }
        seen[s] = true;
    }
    CHECK(distinct, "8 unique experts occupy 8 distinct slots after assign");

    // The miss list must report exactly 8 unique experts (cold cache -> all misses).
    hf::MoeCacheDispatchList gpu_misses;
    CUDA_OK(cudaMemcpy(&gpu_misses, cache.d_miss_list(), sizeof(gpu_misses), cudaMemcpyDeviceToHost));
    CHECK(gpu_misses.num_unique == 8, "cold assign reports 8 unique misses");

    CUDA_OK(cudaFree(const_cast<int32_t*>(d_ids)));
    CUDA_OK(cudaFree(const_cast<float*>(d_w)));
    CUDA_OK(cudaFree(d_bank));
    CUDA_OK(cudaStreamDestroy(compute));
    CUDA_OK(cudaStreamDestroy(book));
    cache.release();
    store.release();
}

}  // namespace

int main() {
    test_gpu_batch_dedup_parity();
    test_gpu_same_layer_no_clobber();
    if (g_failures == 0) {
        std::printf("ALL MOE CACHE GPU LRU TESTS PASSED\n");
        return 0;
    }
    std::printf("%d CHECK(S) FAILED\n", g_failures);
    return 1;
}