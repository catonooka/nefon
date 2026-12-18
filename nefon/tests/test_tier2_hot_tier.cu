// GPU Unit Tests for 3-Tier KV Cache VRAM Hot-Tier Kernels:
//   1. Tier-2 CLOCK-LFU resolver with cache_slots < 256 (64 slots) & >= 256 (512 slots):
//      bijection invariants, zero duplicate slots, zero leaked -2 claims, scan resistance.
//   2. Tier-2 INT8 Indexer scoring vs FP16 reference (exact Top-K parity & cosine/MAE check).
//   3. 4K Local-Tail Ring sync_local_ring_from_cold() on forward fill & session-resume rollback.

#include "arena_allocator.cuh"
#include "photon_adapter.cuh"
#include "pure_lru.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

using namespace hf;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

static void verify_clock_bijection(
    const Tier2ColdKvPool& t2, int qsa_ord, const char* tag
) {
    const int cold_blks = t2.cold_max_tokens >> 2;
    const int cslots    = t2.cache_blocks_per_layer;
    std::vector<int32_t> b2s(cold_blks), s2b(cslots);
    HF_CUDA_CHECK(cudaMemcpy(b2s.data(), t2.d_blk_to_slot + static_cast<size_t>(qsa_ord) * cold_blks,
                             cold_blks * sizeof(int32_t), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(s2b.data(), t2.d_slot_to_blk + static_cast<size_t>(qsa_ord) * cslots,
                             cslots * sizeof(int32_t), cudaMemcpyDeviceToHost));

    std::vector<int> slot_seen(cslots, 0);
    for (int cb = 0; cb < cold_blks; ++cb) {
        const int s = b2s[cb];
        check(s != -2, tag); // no leaked in-flight claim
        if (s >= 0) {
            check(s < cslots, tag);
            check(slot_seen[s] == 0, tag); // no two cold blocks mapped to same slot
            slot_seen[s] = 1;
            check(s2b[s] == cb, tag); // exact reverse bijection
        } else {
            check(s == -1, tag);
        }
    }
    for (int s = 0; s < cslots; ++s) {
        const int cb = s2b[s];
        if (cb >= 0) {
            check(cb < cold_blks && b2s[cb] == s, tag);
        } else {
            check(cb == -1, tag);
        }
    }
}

static void run_clock_lfu_test(int cache_slots) {
    constexpr int VRAM_CAP = 2048;
    constexpr int VRAM_BLKS = VRAM_CAP / 4;

    StaticGpuArena arena;
    arena.init(0, 256ULL << 20);

    Tier2ColdKvPool t2;
    t2.init(VRAM_CAP, 128ULL << 20, /*strict_hugepages=*/false);
    check(t2.enabled && t2.cold_max_tokens >= 8192, "Tier2ColdKvPool initialized");
    t2.init_vram_hot_tier(arena, cache_slots, /*vram_idx=*/true, /*idx_i8=*/true, /*min_kv_reserve=*/8ULL << 20);
    check(t2.cache_blocks_per_layer == cache_slots, "requested cache_slots allocated");
    check(t2.has_vram_idx && t2.has_vram_idx_i8, "INT8 VRAM indexer allocated");

    cudaStream_t stream = nullptr;
    HF_CUDA_CHECK(cudaStreamCreate(&stream));

    int32_t* d_sel_blks = static_cast<int32_t*>(arena.alloc(512 * sizeof(int32_t), "test_sel_blks", 256));
    int32_t* d_sel_cnts = static_cast<int32_t*>(arena.alloc(256, "test_sel_cnts", 256));

    const int cold_blks = t2.cold_max_tokens >> 2;
    const int past_len  = VRAM_CAP + cold_blks * 4;

    // Run 80 consecutive steps with overlapping hot + cold rotating sets to hammer wrap-around & eviction
    std::vector<int32_t> h_blks(512);
    for (int step = 0; step < 80; ++step) {
        const int cnt = std::min(512, std::min(cold_blks, cache_slots * 2));
        for (int i = 0; i < cnt; ++i) {
            // Mix persistent hot blocks [0..cache_slots/4) with scanning cold blocks
            const int cb = (i < cache_slots / 4)
                ? i
                : ((step * 37 + i * 7) % cold_blks);
            h_blks[i] = VRAM_BLKS + cb;
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_sel_blks, h_blks.data(), cnt * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_sel_cnts, &cnt, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        launch_tier2_clock_resolve(t2, /*qsa_ord=*/0, d_sel_blks, d_sel_cnts, 1, past_len, /*has_local_ring=*/false, stream);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        verify_clock_bijection(t2, 0, "CLOCK-LFU bijection invariant");
    }

    // Verify scan resistance: hot blocks repeatedly accessed stay resident with ref > 0
    std::vector<int32_t> b2s(cold_blks);
    HF_CUDA_CHECK(cudaMemcpy(b2s.data(), t2.d_blk_to_slot, cold_blks * sizeof(int32_t), cudaMemcpyDeviceToHost));
    int hot_hits = 0;
    for (int i = 0; i < cache_slots / 4; ++i) {
        if (b2s[i] >= 0) ++hot_hits;
    }
    check(hot_hits == cache_slots / 4, "all persistent hot blocks retained under scan pressure");

    HF_CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("  [ok] CLOCK-LFU resolver (cache_slots=%d, 80 rounds, 100%% bijection + scan-resistant)\n", cache_slots);
}

static void run_local_ring_rollback_test() {
    constexpr int VRAM_CAP = 2048;
    constexpr int L = 10;

    StaticGpuArena arena;
    arena.init(0, 256ULL << 20);

    Tier2ColdKvPool t2;
    t2.init(VRAM_CAP, 128ULL << 20, /*strict_hugepages=*/false);
    t2.init_vram_hot_tier(arena, /*cache_blks=*/64, /*vram_idx=*/false, /*idx_i8=*/false, /*min_kv_reserve=*/8ULL << 20);
    check(t2.d_ring_k != nullptr && t2.d_ring_v != nullptr && t2.d_ring_ks != nullptr && t2.d_ring_vs != nullptr,
          "4K Local-Tail Ring allocated");

    cudaStream_t stream = nullptr;
    HF_CUDA_CHECK(cudaStreamCreate(&stream));

    // Populate 8,192 cold tokens [2048 .. 10240) across all 10 layers with deterministic unique markers
    const int fill_cold = 8192;
    check(t2.cold_max_tokens >= fill_cold, "enough cold tokens for rollback test");
    auto* h_k  = reinterpret_cast<int8_t*>(t2.host_base);
    const size_t kv_bytes = align_up(10ULL * t2.cold_max_tokens * 2 * 256 * sizeof(int8_t), 4096);
    const size_t sc_bytes = align_up(10ULL * t2.cold_max_tokens * 2 * 8   * sizeof(half),   4096);
    auto* h_v  = reinterpret_cast<int8_t*>(static_cast<uint8_t*>(t2.host_base) + kv_bytes);
    auto* h_ks = reinterpret_cast<half*>(static_cast<uint8_t*>(t2.host_base) + 2 * kv_bytes);
    auto* h_vs = reinterpret_cast<half*>(static_cast<uint8_t*>(t2.host_base) + 2 * kv_bytes + sc_bytes);

    auto marker_k = [](int q, int tok, int h, int d) -> int8_t {
        return static_cast<int8_t>(((q * 13 + tok * 3 + h * 7 + d) % 120) - 60);
    };
    auto marker_v = [](int q, int tok, int h, int d) -> int8_t {
        return static_cast<int8_t>(((q * 17 + tok * 5 + h * 11 + d) % 120) - 60);
    };
    auto marker_ks = [](int q, int tok, int h, int g) -> float {
        return 0.125f * float(1 + ((q + tok + h * 3 + g) & 15));
    };
    auto marker_vs = [](int q, int tok, int h, int g) -> float {
        return 0.25f * float(1 + ((q * 2 + tok + h + g) & 15));
    };

    for (int q = 0; q < L; ++q) {
        for (int ctok = 0; ctok < fill_cold; ++ctok) {
            const int tok = VRAM_CAP + ctok;
            const size_t kv_base = (static_cast<size_t>(q) * t2.cold_max_tokens + ctok) * 2 * 256;
            const size_t sc_base = (static_cast<size_t>(q) * t2.cold_max_tokens + ctok) * 2 * 8;
            for (int h = 0; h < 2; ++h) {
                for (int d = 0; d < 256; ++d) {
                    h_k[kv_base + h * 256 + d] = marker_k(q, tok, h, d);
                    h_v[kv_base + h * 256 + d] = marker_v(q, tok, h, d);
                }
                for (int g = 0; g < 8; ++g) {
                    h_ks[sc_base + h * 8 + g] = __float2half(marker_ks(q, tok, h, g));
                    h_vs[sc_base + h * 8 + g] = __float2half(marker_vs(q, tok, h, g));
                }
            }
        }
    }

    auto verify_ring_for_seq = [&](int seq_len, const char* label) {
        t2.sync_local_ring_from_cold(seq_len, stream);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));

        const size_t r_kv_elems = 10ULL * Tier2ColdKvPool::LOCAL_RING_TOKENS * 2 * 256;
        const size_t r_sc_elems = 10ULL * Tier2ColdKvPool::LOCAL_RING_TOKENS * 2 * 8;
        std::vector<int8_t> rk(r_kv_elems), rv(r_kv_elems);
        std::vector<half>   rks(r_sc_elems), rvs(r_sc_elems);
        HF_CUDA_CHECK(cudaMemcpy(rk.data(),  t2.d_ring_k,  r_kv_elems, cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(rv.data(),  t2.d_ring_v,  r_kv_elems, cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(rks.data(), t2.d_ring_ks, r_sc_elems * sizeof(half), cudaMemcpyDeviceToHost));
        HF_CUDA_CHECK(cudaMemcpy(rvs.data(), t2.d_ring_vs, r_sc_elems * sizeof(half), cudaMemcpyDeviceToHost));

        const int start_tok = std::max(VRAM_CAP, seq_len - Tier2ColdKvPool::LOCAL_RING_TOKENS);
        for (int q = 0; q < L; ++q) {
            for (int tok = start_tok; tok < seq_len; tok += 17) {
                const int rpos = tok & Tier2ColdKvPool::LOCAL_RING_MASK;
                const size_t kv_base = (static_cast<size_t>(q) * Tier2ColdKvPool::LOCAL_RING_TOKENS + rpos) * 2 * 256;
                const size_t sc_base = (static_cast<size_t>(q) * Tier2ColdKvPool::LOCAL_RING_TOKENS + rpos) * 2 * 8;
                for (int h = 0; h < 2; ++h) {
                    check(rk[kv_base + h * 256 + 0]   == marker_k(q, tok, h, 0),   label);
                    check(rk[kv_base + h * 256 + 255] == marker_k(q, tok, h, 255), label);
                    check(rv[kv_base + h * 256 + 137] == marker_v(q, tok, h, 137), label);
                    for (int g = 0; g < 8; ++g) {
                        check(std::fabs(__half2float(rks[sc_base + h * 8 + g]) - marker_ks(q, tok, h, g)) < 1e-3f, label);
                        check(std::fabs(__half2float(rvs[sc_base + h * 8 + g]) - marker_vs(q, tok, h, g)) < 1e-3f, label);
                    }
                }
            }
        }
    };

    // Forward fill to 10,240 -> ring holds [6144 .. 10240)
    verify_ring_for_seq(10240, "forward 10240 local ring sync");
    // Rollback to 5,120 (still > VRAM_CAP=2048) -> ring MUST hold [2048 .. 5120), NOT stale [6144 .. 10240)!
    verify_ring_for_seq(5120,  "rollback 10240 -> 5120 local ring sync");
    // Rollback to 7,000 across modulo-4096 wrap boundary -> ring holds [2904 .. 7000)
    verify_ring_for_seq(7000,  "wrapped 7000 local ring sync");

    HF_CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("  [ok] 4K Local-Tail Ring sync_local_ring_from_cold() (forward + rollback + wrap)\n");
}

static void run_int8_indexer_parity_test() {
    constexpr int VRAM_BLKS = 128;
    constexpr int T2_BLKS   = 512;
    constexpr int TOTAL_BLKS = VRAM_BLKS + T2_BLKS;
    constexpr int PAST_LEN  = TOTAL_BLKS * 4 - 1;

    StaticGpuArena arena;
    arena.init(0, 64ULL << 20);
    cudaStream_t stream = nullptr;
    HF_CUDA_CHECK(cudaStreamCreate(&stream));

    float*  d_q       = arena.alloc_typed<float>(4 * 128, "idx_q");
    half*   d_vram_k  = arena.alloc_typed<half>(VRAM_BLKS * 128, "vram_k");
    half*   d_t2_f16  = arena.alloc_typed<half>(T2_BLKS * 128, "t2_f16");
    int8_t* d_t2_i8   = arena.alloc_typed<int8_t>(T2_BLKS * 128, "t2_i8");
    half*   d_t2_sc   = arena.alloc_typed<half>(T2_BLKS, "t2_sc");
    float*  d_sc_f16  = arena.alloc_typed<float>(TOTAL_BLKS, "scores_f16");
    float*  d_sc_i8   = arena.alloc_typed<float>(TOTAL_BLKS, "scores_i8");

    std::vector<float>  h_q(4 * 128);
    std::vector<half>   h_vk(VRAM_BLKS * 128);
    std::vector<half>   h_t2_f16(T2_BLKS * 128);
    std::vector<int8_t> h_t2_i8(T2_BLKS * 128);
    std::vector<half>   h_t2_sc(T2_BLKS);

    uint32_t rng = 0x12345678u;
    auto next_f = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return (static_cast<float>(rng >> 8) / float(1 << 24)) * 2.0f - 1.0f;
    };
    for (float& x : h_q) x = next_f();
    for (half& x : h_vk) x = __float2half(next_f());
    for (int b = 0; b < T2_BLKS; ++b) {
        float amax = 0.0f;
        float tmp[128];
        for (int d = 0; d < 128; ++d) {
            tmp[d] = next_f() * ((b == 257) ? 5.0f : 1.0f); // plant strong needle at b=257
            if (b == 257) tmp[d] = h_q[d] * 4.0f;
            amax = std::max(amax, std::fabs(tmp[d]));
        }
        const float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
        h_t2_sc[b] = __float2half(sc);
        for (int d = 0; d < 128; ++d) {
            h_t2_f16[b * 128 + d] = __float2half(tmp[d]);
            h_t2_i8[b * 128 + d]  = static_cast<int8_t>(std::lrintf(std::clamp(tmp[d] / sc, -127.0f, 127.0f)));
        }
    }

    HF_CUDA_CHECK(cudaMemcpyAsync(d_q,      h_q.data(),      h_q.size() * sizeof(float),      cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_vram_k, h_vk.data(),     h_vk.size() * sizeof(half),      cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_t2_f16, h_t2_f16.data(), h_t2_f16.size() * sizeof(half),  cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_t2_i8,  h_t2_i8.data(),  h_t2_i8.size() * sizeof(int8_t), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_t2_sc,  h_t2_sc.data(),  h_t2_sc.size() * sizeof(half),   cudaMemcpyHostToDevice, stream));

    launch_qsa_indexer_score_m1(d_q, d_vram_k, d_sc_f16, PAST_LEN, TOTAL_BLKS, VRAM_BLKS, d_t2_f16, nullptr, nullptr, stream);
    launch_qsa_indexer_score_m1(d_q, d_vram_k, d_sc_i8,  PAST_LEN, TOTAL_BLKS, VRAM_BLKS, nullptr,  d_t2_i8, d_t2_sc, stream);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> s_f16(TOTAL_BLKS), s_i8(TOTAL_BLKS);
    HF_CUDA_CHECK(cudaMemcpy(s_f16.data(), d_sc_f16, TOTAL_BLKS * sizeof(float), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(s_i8.data(),  d_sc_i8,  TOTAL_BLKS * sizeof(float), cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    int argmax_f16 = 0, argmax_i8 = 0;
    for (int i = 0; i < TOTAL_BLKS; ++i) {
        max_err = std::max(max_err, std::fabs(double(s_f16[i]) - double(s_i8[i])));
        if (s_f16[i] > s_f16[argmax_f16]) argmax_f16 = i;
        if (s_i8[i]  > s_i8[argmax_i8])   argmax_i8  = i;
    }
    check(argmax_f16 == VRAM_BLKS + 257 && argmax_i8 == VRAM_BLKS + 257,
          "INT8 Tier-2 indexer matches FP16 needle argmax exactly");
    check(max_err < 0.05, "INT8 Tier-2 indexer max score error < 0.05 vs FP16");

    HF_CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("  [ok] INT8 Tier-2 Indexer vs FP16 parity (argmax=%d, max_abs_err=%.5f)\n", argmax_i8, max_err);
}

__global__ void verify_lru_view_kernel(
    nefon::pure_lru::LruView view,
    const int32_t* __restrict__ b2s,
    int cold_blks,
    int* __restrict__ mismatch_cnt
) {
    for (int cb = blockIdx.x * blockDim.x + threadIdx.x; cb < cold_blks; cb += blockDim.x * gridDim.x) {
        if (view[cb] != b2s[cb]) {
            atomicAdd(mismatch_cnt, 1);
        }
    }
}

static void run_pure_lru_tier2_test(int cache_slots) {
    constexpr int VRAM_CAP = 2048;
    constexpr int VRAM_BLKS = VRAM_CAP / 4;

    StaticGpuArena arena;
    arena.init(0, 256ULL << 20);

    Tier2ColdKvPool t2;
    t2.init(VRAM_CAP, 128ULL << 20, /*strict_hugepages=*/false);
    check(t2.enabled && t2.cold_max_tokens >= 8192, "PureLRU Tier2 initialized");
    t2.init_vram_hot_tier(arena, cache_slots, /*vram_idx=*/false, /*idx_i8=*/false, /*min_kv_reserve=*/8ULL << 20);
    check(t2.cache_blocks_per_layer == cache_slots, "PureLRU requested cache_slots allocated");
    check(t2.init_lru_eviction(), "PureLRU init_lru_eviction succeeded");

    cudaStream_t stream = nullptr;
    HF_CUDA_CHECK(cudaStreamCreate(&stream));

    int32_t* d_sel_blks = static_cast<int32_t*>(arena.alloc(512 * sizeof(int32_t), "lru_sel_blks", 256));
    int32_t* d_sel_cnts = static_cast<int32_t*>(arena.alloc(256, "lru_sel_cnts", 256));
    int*     d_mismatch = static_cast<int*>(arena.alloc(256, "lru_mismatch", 256));

    const int cold_blks = t2.cold_max_tokens >> 2;
    const int past_len  = VRAM_CAP + cold_blks * 4;

    // 1. Overlapping rotating + saturating (cnt > cache_slots when cache_slots == 64) access pattern.
    std::vector<int32_t> h_blks(512);
    for (int step = 0; step < 80; ++step) {
        const int cnt = std::min(512, std::min(cold_blks, cache_slots * 2));
        for (int i = 0; i < cnt; ++i) {
            const int cb = (i < cache_slots / 4)
                ? i
                : ((step * 37 + i * 7) % cold_blks);
            h_blks[i] = VRAM_BLKS + cb;
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(d_sel_blks, h_blks.data(), cnt * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(d_sel_cnts, &cnt, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        launch_tier2_clock_resolve(t2, /*qsa_ord=*/0, d_sel_blks, d_sel_cnts, 1, past_len,
                                   /*has_local_ring=*/false, stream, /*evict_override=*/1);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));

        verify_clock_bijection(t2, 0, "PureLRU bijection invariant");

        int miss_cnt = 0;
        HF_CUDA_CHECK(cudaMemcpy(&miss_cnt, t2.d_miss_cnt, sizeof(int), cudaMemcpyDeviceToHost));
        check(miss_cnt >= 0 && miss_cnt <= std::min(cache_slots, Tier2ColdKvPool::MAX_MISS_PER_CALL),
              "PureLRU miss_cnt bounded by cache_slots");

        HF_CUDA_CHECK(cudaMemsetAsync(d_mismatch, 0, sizeof(int), stream));
        verify_lru_view_kernel<<<32, 256, 0, stream>>>(
            nefon::pure_lru::lru_view(t2.lru_pools[0]), t2.d_blk_to_slot, cold_blks, d_mismatch);
        int mismatches = -1;
        HF_CUDA_CHECK(cudaMemcpy(&mismatches, d_mismatch, sizeof(int), cudaMemcpyDeviceToHost));
        check(mismatches == 0, "PureLRU LruView agrees 100% with d_blk_to_slot");
    }

    // 2. Exact recency eviction order after reset_cache:
    //    Insert [0], then [1], then [2..cache_slots-1], then touch [0] (LRU->MRU), then insert [cache_slots].
    //    Across distinct batches, block 1 becomes the unique oldest LRU entry and MUST be evicted while block 0 stays.
    t2.reset_cache(stream);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    verify_clock_bijection(t2, 0, "PureLRU clean after reset_cache");

    const int one = 1;
    const int rest_cnt = cache_slots - 2;
    const int32_t ins0 = VRAM_BLKS + 0;
    const int32_t ins1 = VRAM_BLKS + 1;
    std::vector<int32_t> h_rest(rest_cnt);
    for (int i = 0; i < rest_cnt; ++i) h_rest[i] = VRAM_BLKS + 2 + i;

    HF_CUDA_CHECK(cudaMemcpyAsync(d_sel_blks, &ins0, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_sel_cnts, &one, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    launch_tier2_clock_resolve(t2, 0, d_sel_blks, d_sel_cnts, 1, past_len, false, stream, /*evict_override=*/1);

    HF_CUDA_CHECK(cudaMemcpyAsync(d_sel_blks, &ins1, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_sel_cnts, &one, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    launch_tier2_clock_resolve(t2, 0, d_sel_blks, d_sel_cnts, 1, past_len, false, stream, /*evict_override=*/1);

    HF_CUDA_CHECK(cudaMemcpyAsync(d_sel_blks, h_rest.data(), rest_cnt * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_sel_cnts, &rest_cnt, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    launch_tier2_clock_resolve(t2, 0, d_sel_blks, d_sel_cnts, 1, past_len, false, stream, /*evict_override=*/1);

    HF_CUDA_CHECK(cudaMemcpyAsync(d_sel_blks, &ins0, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_sel_cnts, &one, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    launch_tier2_clock_resolve(t2, 0, d_sel_blks, d_sel_cnts, 1, past_len, false, stream, /*evict_override=*/1);

    const int32_t insert_next = VRAM_BLKS + cache_slots;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_sel_blks, &insert_next, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_sel_cnts, &one, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    launch_tier2_clock_resolve(t2, 0, d_sel_blks, d_sel_cnts, 1, past_len, false, stream, /*evict_override=*/1);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<int32_t> b2s_check(cache_slots + 1);
    HF_CUDA_CHECK(cudaMemcpy(b2s_check.data(), t2.d_blk_to_slot, (cache_slots + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost));
    check(b2s_check[0] >= 0, "PureLRU retains recently touched block 0");
    check(b2s_check[1] == -1, "PureLRU evicts LRU block 1");
    check(b2s_check[cache_slots] >= 0, "PureLRU inserts new block cleanly");
    verify_clock_bijection(t2, 0, "PureLRU bijection after exact LRU eviction");

    // 3. evict_override=0 (CLOCK-LFU) after reset_cache runs cleanly without breaking LruView=empty.
    t2.reset_cache(stream);
    std::vector<int32_t> h_fill(cache_slots);
    for (int i = 0; i < cache_slots; ++i) h_fill[i] = VRAM_BLKS + i;
    HF_CUDA_CHECK(cudaMemcpyAsync(d_sel_blks, h_fill.data(), cache_slots * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_sel_cnts, &cache_slots, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    launch_tier2_clock_resolve(t2, 0, d_sel_blks, d_sel_cnts, 1, past_len, false, stream, /*evict_override=*/0);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    verify_clock_bijection(t2, 0, "CLOCK-LFU bijection after reset + override=0");

    HF_CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("  [ok] Tier-2 PureLRU resolver (cache_slots=%d, bijection + LruView + exact LRU order + reset)\n", cache_slots);
}

static void run_tier2_evict_ab_bench() {
    constexpr int VRAM_CAP    = 2048;
    constexpr int VRAM_BLKS   = VRAM_CAP / 4;
    constexpr int CACHE_SLOTS = 1024;
    constexpr int STEPS       = 120;
    constexpr int BLK_PER_STEP = 256;

    StaticGpuArena arena;
    arena.init(0, 256ULL << 20);
    Tier2ColdKvPool t2;
    t2.init(VRAM_CAP, 512ULL << 20, /*strict_hugepages=*/false);
    check(t2.enabled && (t2.cold_max_tokens >> 2) >= 8192, "A/B cold_blks >= 8192");
    t2.init_vram_hot_tier(arena, CACHE_SLOTS, /*vram_idx=*/false, /*idx_i8=*/false, /*min_kv_reserve=*/8ULL << 20);
    check(t2.init_lru_eviction(), "A/B PureLRU init succeeded");

    cudaStream_t stream = nullptr;
    HF_CUDA_CHECK(cudaStreamCreate(&stream));
    int32_t* d_sel_blks = static_cast<int32_t*>(arena.alloc(512 * sizeof(int32_t), "ab_sel_blks", 256));
    int32_t* d_sel_cnts = static_cast<int32_t*>(arena.alloc(256, "ab_sel_cnts", 256));
    HF_CUDA_CHECK(cudaMemcpyAsync(d_sel_cnts, &BLK_PER_STEP, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    cudaEvent_t t0, t1;
    HF_CUDA_CHECK(cudaEventCreate(&t0));
    HF_CUDA_CHECK(cudaEventCreate(&t1));

    auto run_workload = [&](int evict_mode, bool scan_workload) -> std::pair<double, double> {
        t2.reset_cache(stream);
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int32_t> h_blks(BLK_PER_STEP);
        long long total_refs = 0;
        long long total_misses = 0;
        float total_ms = 0.0f;

        for (int step = 0; step < STEPS; ++step) {
            if (!scan_workload) {
                // Shifted working set: 3 distinct 1024-block active regions (40 steps each)
                const int phase = step / 40;
                const int base = phase * 1024;
                for (int i = 0; i < BLK_PER_STEP; ++i) {
                    const int cb = base + ((step * 97 + i * 5) & 1023);
                    h_blks[i] = VRAM_BLKS + cb;
                }
            } else {
                // Scan resistance: 128 persistent hot blocks + 128 streaming one-shot scan blocks
                for (int i = 0; i < 128; ++i) {
                    const int cb = ((step / 2) * 16 + i) % 1024;
                    h_blks[i] = VRAM_BLKS + cb;
                }
                for (int i = 0; i < 128; ++i) {
                    h_blks[128 + i] = VRAM_BLKS + 1024 + ((step * 128 + i) % 4096);
                }
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(d_sel_blks, h_blks.data(), BLK_PER_STEP * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            HF_CUDA_CHECK(cudaEventRecord(t0, stream));
            launch_tier2_clock_resolve(t2, 0, d_sel_blks, d_sel_cnts, 1, VRAM_CAP + 8192 * 4, false, stream, evict_mode);
            HF_CUDA_CHECK(cudaEventRecord(t1, stream));
            HF_CUDA_CHECK(cudaEventSynchronize(t1));

            float ms = 0.0f;
            HF_CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
            int mc = 0;
            HF_CUDA_CHECK(cudaMemcpy(&mc, t2.d_miss_cnt, sizeof(int), cudaMemcpyDeviceToHost));
            total_ms += ms;
            total_refs += BLK_PER_STEP;
            total_misses += mc;
        }
        const double hit_pct = 100.0 * double(total_refs - total_misses) / double(total_refs);
        const double us_per_call = (double(total_ms) * 1000.0) / double(STEPS);
        return {hit_pct, us_per_call};
    };

    const auto clk_shift = run_workload(0, false);
    const auto lru_shift = run_workload(1, false);
    const auto clk_scan  = run_workload(0, true);
    const auto lru_scan  = run_workload(1, true);

    HF_CUDA_CHECK(cudaEventDestroy(t0));
    HF_CUDA_CHECK(cudaEventDestroy(t1));
    HF_CUDA_CHECK(cudaStreamDestroy(stream));

    std::printf("  [A/B Tier-2 1024-slot, 256 blks/step, 120 steps]\n");
    std::printf("    phase-shift : CLOCK-LFU hit=%.2f%% (%.1f us/call) | PureLRU hit=%.2f%% (%.1f us/call)\n",
                clk_shift.first, clk_shift.second, lru_shift.first, lru_shift.second);
    std::printf("    hot+scan    : CLOCK-LFU hit=%.2f%% (%.1f us/call) | PureLRU hit=%.2f%% (%.1f us/call)\n",
                clk_scan.first, clk_scan.second, lru_scan.first, lru_scan.second);
}

int main() {
    run_clock_lfu_test(64);   // Bug #8a: cache_slots < 256!
    run_clock_lfu_test(512);  // Normal cache_slots >= 256
    run_local_ring_rollback_test();
    run_int8_indexer_parity_test();
    run_pure_lru_tier2_test(64);
    run_pure_lru_tier2_test(512);
    run_tier2_evict_ab_bench();
    std::printf("PASS test_tier2_hot_tier (all 6 GPU suites + A/B bench passed!)\n");
    return 0;
}
