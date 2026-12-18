// GPU verification for nefon::pure_lru::PureLRU (HIP Wave32 / CUDA Warp32).
// Adapted from MFlashKV-PLE-RDNA lru/hip/test_lru.cc (MIT License; see
// include/pure_lru.cuh for attribution).
// Covers creation, dense & sparse seeding, hit/miss tracking, exact LRU
// eviction order, capacity limits, cooperative kernel execution, randomized
// stress against a CPU reference, and device-side LruView queries.
#include "pure_lru.cuh"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <vector>

namespace {

using namespace nefon::pure_lru;

#define CHECK_CUDA(expr)                                                                      \
    do {                                                                                      \
        cudaError_t _e = (expr);                                                              \
        if (_e != cudaSuccess) {                                                              \
            std::fprintf(stderr, "CUDA error %d (%s) at %s:%d: %s\n", int(_e),                \
                         cudaGetErrorString(_e), __FILE__, __LINE__, #expr);                  \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

#define CHECK_TRUE(cond, ...)                                                                 \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "ASSERT FAILED at %s:%d: ", __FILE__, __LINE__);             \
            std::fprintf(stderr, __VA_ARGS__);                                                \
            std::fprintf(stderr, "\n");                                                       \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

__global__ void read_view_kernel(LruView view, int num_keys, int* out_slots) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_keys) out_slots[idx] = view[idx];
}

// Reference model tracking exact residency, recency order (LRU front -> MRU back),
// and free/empty slots. Concurrent misses may claim the oldest victim slots in any order,
// so we track exact recency equivalence classes for batch misses while matching GPU slot IDs.
struct RefLRU {
    int num_keys = 0;
    int num_slots = 0;
    std::vector<int> key_to_slot; // -1 if absent
    std::vector<int> slot_to_key; // -1 if empty
    // Ordered LRU (front) -> MRU (back). Empty slots always sit at the very front.
    std::vector<int> order;

    void reset(int nk, int ns) {
        num_keys = nk;
        num_slots = ns;
        key_to_slot.assign(nk, -1);
        slot_to_key.assign(ns, -1);
        order.resize(ns);
        for (int i = 0; i < ns; ++i) order[i] = i;
    }

    void seed(const std::vector<int>& keys, const std::vector<int>& perm) {
        std::fill(key_to_slot.begin(), key_to_slot.end(), -1);
        std::fill(slot_to_key.begin(), slot_to_key.end(), -1);
        for (int s = 0; s < static_cast<int>(keys.size()); ++s) {
            if (keys[s] >= 0) {
                key_to_slot[keys[s]] = s;
                slot_to_key[s] = keys[s];
            }
        }
        if (!perm.empty()) {
            order = perm;
        } else {
            // Empty slots first, then dense [0, count) oldest first.
            order.clear();
            for (int s = static_cast<int>(keys.size()); s < num_slots; ++s) order.push_back(s);
            for (int s = 0; s < static_cast<int>(keys.size()); ++s) order.push_back(s);
        }
    }

    // Verify GPU outputs for a batch of distinct keys and advance the reference model.
    void verify_and_apply(const std::vector<int>& batch_keys, const std::vector<int>& gpu_slots,
                          const std::vector<uint8_t>& gpu_misses,
                          const std::vector<int>& gpu_evicted) {
        const int n = static_cast<int>(batch_keys.size());
        std::set<int> hit_slots;
        int expected_misses = 0;

        for (int i = 0; i < n; ++i) {
            const int k = batch_keys[i];
            const int prev_slot = key_to_slot[k];
            if (prev_slot >= 0) {
                CHECK_TRUE(!gpu_misses[i], "key %d expected HIT, got MISS", k);
                CHECK_TRUE(gpu_slots[i] == prev_slot, "key %d hit slot %d != expected %d", k,
                           gpu_slots[i], prev_slot);
                CHECK_TRUE(gpu_evicted[i] == -1, "key %d hit evicted %d != -1", k, gpu_evicted[i]);
                hit_slots.insert(prev_slot);
            } else {
                CHECK_TRUE(gpu_misses[i], "key %d expected MISS, got HIT", k);
                ++expected_misses;
            }
        }

        // The oldest `expected_misses` slots in `order` not in `hit_slots` MUST be the victim set.
        std::set<int> expected_victims;
        std::vector<int> survivors;
        survivors.reserve(num_slots);
        for (int s : order) {
            if (hit_slots.count(s)) continue;
            if (static_cast<int>(expected_victims.size()) < expected_misses)
                expected_victims.insert(s);
            else
                survivors.push_back(s);
        }
        CHECK_TRUE(static_cast<int>(expected_victims.size()) == expected_misses,
                   "internal ref error: victim count mismatch");

        // Verify each GPU miss claimed a unique slot from `expected_victims` and reported its old key.
        std::set<int> claimed;
        for (int i = 0; i < n; ++i) {
            if (!gpu_misses[i]) continue;
            const int s = gpu_slots[i];
            CHECK_TRUE(expected_victims.count(s) == 1, "miss key %d claimed non-victim slot %d",
                       batch_keys[i], s);
            CHECK_TRUE(claimed.insert(s).second, "duplicate victim slot %d claimed", s);
            CHECK_TRUE(gpu_evicted[i] == slot_to_key[s], "miss key %d evicted %d != old key %d in slot %d",
                       batch_keys[i], gpu_evicted[i], slot_to_key[s], s);
        }

        // Apply state transition matching exact GPU slot assignments.
        for (int i = 0; i < n; ++i) {
            if (!gpu_misses[i]) continue;
            const int s = gpu_slots[i];
            const int old_k = slot_to_key[s];
            if (old_k >= 0) key_to_slot[old_k] = -1;
            slot_to_key[s] = batch_keys[i];
            key_to_slot[batch_keys[i]] = s;
        }

        // New recency order: untouched survivors (oldest->newest), followed by batch inputs in order.
        order = std::move(survivors);
        for (int i = 0; i < n; ++i) order.push_back(gpu_slots[i]);
    }
};

struct GpuBuffers {
    int max_cap = 0;
    int num_keys = 0;
    int* d_keys = nullptr;
    int* d_count = nullptr;
    int* d_slots = nullptr;
    bool* d_misses = nullptr;
    int* d_evicted = nullptr;
    int* d_view_out = nullptr;

    void init(int cap, int nk) {
        max_cap = cap;
        num_keys = nk;
        CHECK_CUDA(cudaMalloc(&d_keys, cap * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_count, sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_slots, cap * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_misses, cap * sizeof(bool)));
        CHECK_CUDA(cudaMalloc(&d_evicted, cap * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_view_out, nk * sizeof(int)));
    }
    void destroy() {
        CHECK_CUDA(cudaFree(d_keys));
        CHECK_CUDA(cudaFree(d_count));
        CHECK_CUDA(cudaFree(d_slots));
        CHECK_CUDA(cudaFree(d_misses));
        CHECK_CUDA(cudaFree(d_evicted));
        CHECK_CUDA(cudaFree(d_view_out));
    }

    void run_and_check(PureLRU* lru, RefLRU& ref, const std::vector<int>& keys, int cap,
                       cudaStream_t stream) {
        const int n = static_cast<int>(keys.size());
        CHECK_TRUE(n <= cap && cap <= max_cap, "bad n=%d cap=%d", n, cap);
        if (n > 0) CHECK_CUDA(cudaMemcpy(d_keys, keys.data(), n * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_count, &n, sizeof(int), cudaMemcpyHostToDevice));
        if (n > 0) {
            CHECK_CUDA(cudaMemset(d_slots, 0xEE, n * sizeof(int)));
            CHECK_CUDA(cudaMemset(d_misses, 0xEE, n * sizeof(bool)));
            CHECK_CUDA(cudaMemset(d_evicted, 0xEE, n * sizeof(int)));
        }
        CHECK_CUDA(access_lru(lru, d_keys, d_count, cap, d_slots, d_misses, d_evicted, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<int> h_slots(n), h_evicted(n);
        std::vector<uint8_t> h_misses(n);
        if (n > 0) {
            CHECK_CUDA(cudaMemcpy(h_slots.data(), d_slots, n * sizeof(int), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_misses.data(), d_misses, n * sizeof(bool), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_evicted.data(), d_evicted, n * sizeof(int), cudaMemcpyDeviceToHost));
        }
        ref.verify_and_apply(keys, h_slots, h_misses, h_evicted);

        // Verify device-side LruView matches exact reference directory for every key.
        const int threads = 256;
        const int blocks = (num_keys + threads - 1) / threads;
        read_view_kernel<<<blocks, threads, 0, stream>>>(lru_view(lru), num_keys, d_view_out);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaStreamSynchronize(stream));
        std::vector<int> h_view(num_keys);
        CHECK_CUDA(cudaMemcpy(h_view.data(), d_view_out, num_keys * sizeof(int), cudaMemcpyDeviceToHost));
        for (int k = 0; k < num_keys; ++k) {
            CHECK_TRUE(h_view[k] == ref.key_to_slot[k], "LruView[%d]=%d != expected %d", k,
                       h_view[k], ref.key_to_slot[k]);
        }
    }
};

} // namespace

int main() {
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("PureLRU GPU Test\n");
    std::printf("  GPU %d: %s, warpSize=%d, SMs=%d, coopLaunch=%d\n", dev, prop.name,
                prop.warpSize, prop.multiProcessorCount, prop.cooperativeLaunch);

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    // --- Host error handling / creation ---
    {
        std::printf("[Test 0] Creation validation + null destroy... ");
        PureLRU* bad = nullptr;
        CHECK_TRUE(create_lru(&bad, 0, 16) != cudaSuccess, "num_keys=0 must fail");
        CHECK_TRUE(create_lru(&bad, 16, 0) != cudaSuccess, "num_slots=0 must fail");
        CHECK_TRUE(destroy_lru(nullptr) == cudaSuccess, "null destroy must succeed");
        std::printf("PASS\n");
    }

    // --- Tests 1..5: Small deterministic pool (64 keys, 16 slots) ---
    {
        std::printf("[Test 1] Creation + cold fill + empty batch (count=0)... ");
        constexpr int kKeys = 64, kSlots = 16;
        PureLRU* lru = nullptr;
        CHECK_CUDA(create_lru(&lru, kKeys, kSlots));
        CHECK_TRUE(lru != nullptr, "create_lru returned null");
        RefLRU ref;
        ref.reset(kKeys, kSlots);
        GpuBuffers buf;
        buf.init(kSlots, kKeys);

        // Invalid seed counts are rejected on the host.
        std::vector<int> one = {0};
        CHECK_TRUE(seed_lru(lru, one.data(), -1) != cudaSuccess, "negative seed count must fail");
        CHECK_TRUE(seed_lru(lru, one.data(), kSlots + 1) != cudaSuccess, "oversized seed must fail");

        buf.run_and_check(lru, ref, {}, kSlots, stream);
        buf.run_and_check(lru, ref, {0, 1, 2, 3, 4, 5, 6, 7}, kSlots, stream);
        buf.run_and_check(lru, ref, {8, 9, 10, 11, 12, 13, 14, 15}, kSlots, stream);
        std::printf("PASS\n");

        std::printf("[Test 2] Hits promote LRU->MRU & protect from eviction... ");
        // Promote oldest 4 keys {0,1,2,3}, then miss 4 new keys {20,21,22,23}.
        // Victims MUST be {4,5,6,7}, NOT {0,1,2,3}!
        buf.run_and_check(lru, ref, {0, 1, 2, 3}, kSlots, stream);
        buf.run_and_check(lru, ref, {20, 21, 22, 23}, kSlots, stream);
        std::printf("PASS\n");

        std::printf("[Test 3] Mixed hits + misses + full-pool replacement + capacity limit... ");
        // Touch oldest survivors {8,9} + new misses {30,31,32,33}; victims must skip {8,9}.
        buf.run_and_check(lru, ref, {8, 30, 9, 31, 32, 33}, kSlots, stream);
        // Full-pool replacement (count == num_slots).
        buf.run_and_check(lru, ref,
                          {40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55}, kSlots,
                          stream);
        // Capacity bounds the per-call batch size; batches smaller than the pool stay valid.
        buf.run_and_check(lru, ref, {}, 0, stream);
        buf.run_and_check(lru, ref, {40, 41, 50, 51, 60, 61, 62, 63}, 8, stream);
        buf.run_and_check(lru, ref, {40, 63, 62, 42}, 4, stream);
        std::printf("PASS\n");

        std::printf("[Test 4] Dense seed + sparse seed with holes... ");
        std::vector<int> dense_seed = {10, 11, 12, 13, 14, 15};
        CHECK_CUDA(seed_lru(lru, dense_seed.data(), static_cast<int>(dense_seed.size())));
        ref.seed(dense_seed, {});
        buf.run_and_check(lru, ref, {10, 20, 21, 22}, kSlots, stream);

        // Sparse seed: holes at slots 2, 5, 9, 14; explicit permutation with empty slots first.
        std::vector<int> sparse_keys(kSlots, -1);
        std::vector<int> order = {2, 5, 9, 14};
        int key_cursor = 1;
        for (int s = 0; s < kSlots; ++s) {
            if (s == 2 || s == 5 || s == 9 || s == 14) continue;
            sparse_keys[s] = key_cursor++;
            order.push_back(s);
        }
        CHECK_CUDA(seed_lru(lru, sparse_keys.data(), kSlots, order.data()));
        ref.seed(sparse_keys, order);
        // 6 misses: first 4 must take holes {2,5,9,14} (evicted=-1), next 2 take oldest occupied.
        buf.run_and_check(lru, ref, {50, 51, 52, 53, 54, 55}, kSlots, stream);
        std::printf("PASS\n");

        // Clear the pool (nullptr, 0).
        CHECK_CUDA(seed_lru(lru, nullptr, 0));
        ref.reset(kKeys, kSlots);
        buf.run_and_check(lru, ref, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                          kSlots, stream);

        buf.destroy();
        CHECK_CUDA(destroy_lru(lru));
    }

    // --- Test 5: Randomized stress + throughput microbenchmark (8192 keys, 1024 slots) ---
    {
        std::printf("[Test 5] Randomized KV-scale stress (8192 keys, 1024 slots, 30 batches)... ");
        constexpr int kKeys = 8192, kSlots = 1024;
        PureLRU* lru = nullptr;
        CHECK_CUDA(create_lru(&lru, kKeys, kSlots));
        RefLRU ref;
        ref.reset(kKeys, kSlots);
        GpuBuffers buf;
        buf.init(kSlots, kKeys);

        std::mt19937 rng(0xC0FFEE42u);
        for (int step = 0; step < 30; ++step) {
            const int n = (step == 0) ? 0
                        : (step == 29) ? kSlots
                                       : static_cast<int>(1 + (rng() % 384));
            // Skewed distribution so we get a rich mix of hits and misses.
            std::vector<int> batch;
            batch.reserve(n);
            std::vector<uint8_t> used(kKeys, 0);
            while (static_cast<int>(batch.size()) < n) {
                const int k = (rng() % 100 < 65) ? static_cast<int>(rng() % (kSlots + 256))
                                                 : static_cast<int>(rng() % kKeys);
                if (!used[k]) {
                    used[k] = 1;
                    batch.push_back(k);
                }
            }
            buf.run_and_check(lru, ref, batch, kSlots, stream);
        }
        std::printf("PASS\n");

        // Quick throughput measurement (500 batches of 256 keys, no per-step D2H sync).
        constexpr int kBenchN = 256, kIters = 500;
        std::vector<int> bench_keys(kBenchN);
        for (int i = 0; i < kBenchN; ++i) bench_keys[i] = i * 7 % kKeys;
        CHECK_CUDA(cudaMemcpy(buf.d_keys, bench_keys.data(), kBenchN * sizeof(int),
                              cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(buf.d_count, &kBenchN, sizeof(int), cudaMemcpyHostToDevice));
        for (int i = 0; i < 10; ++i)
            CHECK_CUDA(access_lru(lru, buf.d_keys, buf.d_count, kBenchN, buf.d_slots, buf.d_misses,
                                  buf.d_evicted, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i)
            CHECK_CUDA(access_lru(lru, buf.d_keys, buf.d_count, kBenchN, buf.d_slots, buf.d_misses,
                                  buf.d_evicted, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  Throughput (1024 slots, 256 keys/batch): %.2f us/batch (%.2f M keys/s)\n",
                    (sec / kIters) * 1e6, (double(kIters) * kBenchN) / (sec * 1e6));

        buf.destroy();
        CHECK_CUDA(destroy_lru(lru));
    }

    CHECK_CUDA(cudaStreamDestroy(stream));
    std::printf("ALL PURELRU GPU TESTS PASSED!\n");
    return 0;
}
