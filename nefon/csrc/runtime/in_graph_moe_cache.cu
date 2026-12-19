// in_graph_moe_cache.cu — Task 3 of the In-Graph MoE Cache plan.
//
// GPU streaming fill kernels that copy routed-expert tensors out of the zero-copy
// mapped host slab (MappedHostExpertStore) into device-resident VRAM banks. The copy
// is a flat byte stream per expert tensor, done with 4x-unrolled __ldcs streaming
// loads so the PCIe read stays saturated and the kernel stays 100% CUDA-Graph
// capturable (no CPU sync, no host callback). Sized to run alongside a live :8082
// server in < 16 MiB of VRAM: the source slab is host RAM, only small device banks
// and pointer tables live on the GPU.
//
// Two entry points (declared in in_graph_moe_cache.cuh):
//   * launch_moe_cache_fill_tensor  — fill one tensor kind for every entry in d_fills.
//   * launch_moe_cache_fill_split_join — fill gate+up (record ev_gu_done), then down
//     (record ev_down_done) so compute can join on gate+up while down still streams.

#include "in_graph_moe_cache.cuh"

#include <cstdint>

#include "arena_allocator.cuh"  // HF_CUDA_CHECK

namespace hf {
namespace {

// Streaming load of one aligned chunk. __ldcs marks the line evict-first (streaming)
// on CUDA so a one-shot expert fill does not pollute L2; under HIP we fall back to a
// plain load. `T` is the chunk type (uint4/uint2/uint/uchar); the caller guarantees
// the pointer is aligned to sizeof(T).
template <typename T>
__device__ __forceinline__ T moe_ldcs(const T* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return *p;
#else
    return __ldcs(p);
#endif
}

// Copy one aligned chunk of one fill:
//   src = d_host_layer_bases[layer] + expert*host_stride + elem*chunk
//   dst = d_bank + dst_slot*bank_stride + elem*chunk
// `chunk` is the vector width in bytes; the caller has verified the computed
// addresses are aligned to it (see moe_pick_chunk).
template <typename T>
__device__ __forceinline__ void moe_copy_chunk(
        const uint8_t* const* d_host_layer_bases, uint8_t* d_bank,
        const MoeCacheFill* d_fills, size_t host_stride, size_t bank_stride,
        size_t idx, size_t chunks_per_fill) {
    const int f = static_cast<int>(idx / chunks_per_fill);
    const size_t elem = idx % chunks_per_fill;
    const MoeCacheFill& fill = d_fills[f];
    const T* src = reinterpret_cast<const T*>(
        d_host_layer_bases[fill.layer_id] +
        static_cast<size_t>(fill.expert_id) * host_stride + elem * sizeof(T));
    T* dst = reinterpret_cast<T*>(
        d_bank + static_cast<size_t>(fill.dst_slot) * bank_stride + elem * sizeof(T));
    *dst = moe_ldcs(src);
}

// One byte of one fill's tail (copy_bytes % chunk leftover bytes).
__device__ __forceinline__ void moe_copy_tail_byte(
        const uint8_t* const* d_host_layer_bases, uint8_t* d_bank,
        const MoeCacheFill* d_fills, size_t host_stride, size_t bank_stride,
        size_t t, size_t chunk, size_t copy_bytes) {
    const size_t tail = copy_bytes % chunk;  // leftover bytes per expert
    const int f = static_cast<int>(t / tail);
    const size_t b = t % tail;
    const MoeCacheFill& fill = d_fills[f];
    const uint8_t* src = d_host_layer_bases[fill.layer_id] +
                          static_cast<size_t>(fill.expert_id) * host_stride;
    uint8_t* dst = d_bank + static_cast<size_t>(fill.dst_slot) * bank_stride;
    dst[copy_bytes - tail + b] = src[copy_bytes - tail + b];
}

// Pick the widest power-of-two vector width (16/8/4/1 bytes) that the per-slot
// destination base stays aligned to, given the caller's bank_stride. The host
// source stride comes from MappedExpertLayout and is already 256-byte aligned, so
// the destination (bank_stride) is the binding constraint. Returns a chunk size in
// bytes; the kernel then copies copy_bytes/chunk whole chunks plus the byte tail.
__host__ __device__ inline size_t moe_pick_chunk(size_t bank_stride) {
    if (bank_stride % 16 == 0) return 16;  // uint4
    if (bank_stride % 8  == 0) return 8;   // uint2
    if (bank_stride % 4  == 0) return 4;   // uint
    return 1;                              // byte
}

// Grid-stride streaming copy of copy_bytes from each fill's host expert tensor into
// its device bank slot. Uses the widest aligned vector the stride allows (4x-unrolled
// for the bulk) plus a safe byte loop for the copy_bytes % chunk tail. Early-exits
// when *d_n_fills<=0.
__global__ void moe_cache_fill_ldcs_kernel(
        const uint8_t* const* d_host_layer_bases, uint8_t* d_bank,
        const MoeCacheFill* d_fills, const int32_t* d_n_fills,
        size_t host_stride, size_t bank_stride, size_t copy_bytes) {
    // Warp-0 early exit: with no fills there is nothing to stream.
    const int nf = *d_n_fills;
    if (nf <= 0) return;

    const size_t chunk = moe_pick_chunk(bank_stride);  // bytes per vector element
    const size_t chunks_per_fill = copy_bytes / chunk;  // whole chunks per expert
    const size_t tail_bytes = copy_bytes % chunk;       // leftover bytes per expert

    const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    // 4x-unrolled grid-stride over (fill, chunk-element) pairs.
    const size_t total_chunks = static_cast<size_t>(nf) * chunks_per_fill;
    size_t i = tid * 4;
    const size_t step = stride * 4;
    if (chunk == 16) {
        for (; i + 3 < total_chunks; i += step) {
            moe_copy_chunk<uint4>(d_host_layer_bases, d_bank, d_fills, host_stride, bank_stride, i + 0, chunks_per_fill);
            moe_copy_chunk<uint4>(d_host_layer_bases, d_bank, d_fills, host_stride, bank_stride, i + 1, chunks_per_fill);
            moe_copy_chunk<uint4>(d_host_layer_bases, d_bank, d_fills, host_stride, bank_stride, i + 2, chunks_per_fill);
            moe_copy_chunk<uint4>(d_host_layer_bases, d_bank, d_fills, host_stride, bank_stride, i + 3, chunks_per_fill);
        }
        for (; i < total_chunks; ++i)
            moe_copy_chunk<uint4>(d_host_layer_bases, d_bank, d_fills, host_stride, bank_stride, i, chunks_per_fill);
    } else if (chunk == 8) {
        for (; i + 3 < total_chunks; i += step) {
            moe_copy_chunk<uint2>(d_host_layer_bases, d_bank, d_fills, host_stride, bank_stride, i + 0, chunks_per_fill);
            moe_copy_chunk<uint2>(d_host_layer_bases, d_bank, d_fills, host_stride, bank_stride, i + 1, chunks_per_fill);
            moe_copy_chunk<uint2>(d_host_layer_bases, d_bank, d_fills, host_stride, bank_stride, i + 2, chunks_per_fill);
            moe_copy_chunk<uint2>(d_host_layer_bases, d_bank, d_fills, host_stride, bank_stride, i + 3, chunks_per_fill);
        }
        for (; i < total_chunks; ++i)
            moe_copy_chunk<uint2>(d_host_layer_bases, d_bank, d_fills, host_stride, bank_stride, i, chunks_per_fill);
    } else if (chunk == 4) {
        for (; i + 3 < total_chunks; i += step) {
            moe_copy_chunk<uint>(d_host_layer_bases, d_bank, d_fills, host_stride, bank_stride, i + 0, chunks_per_fill);
            moe_copy_chunk<uint>(d_host_layer_bases, d_bank, d_fills, host_stride, bank_stride, i + 1, chunks_per_fill);
            moe_copy_chunk<uint>(d_host_layer_bases, d_bank, d_fills, host_stride, bank_stride, i + 2, chunks_per_fill);
            moe_copy_chunk<uint>(d_host_layer_bases, d_bank, d_fills, host_stride, bank_stride, i + 3, chunks_per_fill);
        }
        for (; i < total_chunks; ++i)
            moe_copy_chunk<uint>(d_host_layer_bases, d_bank, d_fills, host_stride, bank_stride, i, chunks_per_fill);
    } else {  // chunk == 1: byte copies
        for (; i + 3 < total_chunks; i += step) {
            moe_copy_chunk<unsigned char>(d_host_layer_bases, d_bank, d_fills, host_stride, bank_stride, i + 0, chunks_per_fill);
            moe_copy_chunk<unsigned char>(d_host_layer_bases, d_bank, d_fills, host_stride, bank_stride, i + 1, chunks_per_fill);
            moe_copy_chunk<unsigned char>(d_host_layer_bases, d_bank, d_fills, host_stride, bank_stride, i + 2, chunks_per_fill);
            moe_copy_chunk<unsigned char>(d_host_layer_bases, d_bank, d_fills, host_stride, bank_stride, i + 3, chunks_per_fill);
        }
        for (; i < total_chunks; ++i)
            moe_copy_chunk<unsigned char>(d_host_layer_bases, d_bank, d_fills, host_stride, bank_stride, i, chunks_per_fill);
    }

    // Byte tail: copy_bytes % chunk leftover bytes for each fill (safe scalar loop).
    if (tail_bytes > 0) {
        const size_t total_tail = static_cast<size_t>(nf) * tail_bytes;
        for (size_t t = tid; t < total_tail; t += stride) {
            moe_copy_tail_byte(d_host_layer_bases, d_bank, d_fills, host_stride,
                               bank_stride, t, chunk, copy_bytes);
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// launch_moe_cache_fill_tensor
// ---------------------------------------------------------------------------
void launch_moe_cache_fill_tensor(
        const uint8_t* const* d_host_layer_bases, uint8_t* d_bank,
        const MoeCacheFill* d_fills, const int32_t* d_n_fills,
        size_t host_stride, size_t bank_stride, size_t copy_bytes,
        int fill_ctas, cudaStream_t stream) {
    if (fill_ctas <= 0) fill_ctas = 4;  // sane default (plan: 4 CTAs)
    const int threads = 256;
    const int blocks = fill_ctas;
    moe_cache_fill_ldcs_kernel<<<blocks, threads, 0, stream>>>(
        d_host_layer_bases, d_bank, d_fills, d_n_fills,
        host_stride, bank_stride, copy_bytes);
    HF_CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// launch_moe_cache_fill_split_join
// ---------------------------------------------------------------------------
void launch_moe_cache_fill_split_join(
        const MappedHostExpertStore& store,
        uint8_t* d_bank_gate, uint8_t* d_bank_up, uint8_t* d_bank_down,
        const MoeCacheFill* d_fills, const int32_t* d_n_fills,
        int fill_ctas, cudaStream_t stream_fill,
        cudaEvent_t ev_gu_done, cudaEvent_t ev_down_done) {
    const MappedExpertLayout& L = store.layout();
    const int num_layers = L.num_layers;

    // Hand the kernel a graph-capturable pointer table per kind. The store caches
    // these device arrays for its lifetime, so no allocation happens inside the
    // captured region and the tables stay valid across graph replays.
    const uint8_t* const* d_gate_bases = store.device_layer_bases(MoeTensorKind::Gate);
    const uint8_t* const* d_up_bases   = store.device_layer_bases(MoeTensorKind::Up);
    const uint8_t* const* d_down_bases = store.device_layer_bases(MoeTensorKind::Down);

    // 1. fill(Gate) + fill(Up) -> record ev_gu_done. The device bank mirrors the host
    //    expert layout, so the per-slot bank stride equals the per-expert host stride.
    launch_moe_cache_fill_tensor(d_gate_bases, d_bank_gate, d_fills, d_n_fills,
                                 L.stride(MoeTensorKind::Gate),
                                 L.stride(MoeTensorKind::Gate),
                                 L.bytes(MoeTensorKind::Gate), fill_ctas, stream_fill);
    launch_moe_cache_fill_tensor(d_up_bases, d_bank_up, d_fills, d_n_fills,
                                 L.stride(MoeTensorKind::Up),
                                 L.stride(MoeTensorKind::Up),
                                 L.bytes(MoeTensorKind::Up), fill_ctas, stream_fill);
    HF_CUDA_CHECK(cudaEventRecord(ev_gu_done, stream_fill));

    // 2. fill(Down) -> record ev_down_done.
    launch_moe_cache_fill_tensor(d_down_bases, d_bank_down, d_fills, d_n_fills,
                                 L.stride(MoeTensorKind::Down),
                                 L.stride(MoeTensorKind::Down),
                                 L.bytes(MoeTensorKind::Down), fill_ctas, stream_fill);
    HF_CUDA_CHECK(cudaEventRecord(ev_down_done, stream_fill));

    // NOTE: the pointer tables above are owned and cached by the store (built lazily
    // by device_layer_bases and freed in release()). We must NOT free them here: the
    // fill kernels read them asynchronously on stream_fill, and the store reuses the
    // cached tables on subsequent calls (e.g. inside a captured graph).
}

// ---------------------------------------------------------------------------
// Task 4: GPU-resident InGraphMoeCache — assign/book kernels.
//
// The policy state lives in small device arrays. The assign kernel is a faithful
// single-threaded port of MoeCachePolicyCpu::assign_and_book so the GPU reproduces
// the CPU golden model bit-for-bit (same dedup order, same victim selection, same
// CRF refresh, same dispatch-list CSR). The book kernel performs the 8-class
// Decayed-CRF LRU re-bucketing. Both run with zero CPU sync, so the whole dispatch
// is CUDA-Graph capturable.
// ---------------------------------------------------------------------------
namespace {

// Device-side helpers mirroring the header's __host__ __device__ policy math.
// (moe_crf_update / moe_crf_to_class are already __host__ __device__ in the header,
// so we reuse them directly here.)

// Remove `slot` from its current class LRU (doubly-linked list splice).
__device__ __forceinline__ void gpu_remove_from_lru(
        int32_t* d_lru_next, int32_t* d_lru_prev,
        int32_t* d_class_head, int32_t* d_class_tail,
        int32_t* d_slot_class, int slot) {
    const int cls = d_slot_class[slot];
    if (cls < 0 || cls >= kMoeCacheClasses) return;
    const int32_t nxt = d_lru_next[slot];
    const int32_t prv = d_lru_prev[slot];
    // Unlink: patch neighbors (or head/tail when slot is an endpoint).
    if (prv >= 0) d_lru_next[prv] = nxt; else d_class_head[cls] = nxt;
    if (nxt >= 0) d_lru_prev[nxt] = prv; else d_class_tail[cls] = prv;
    d_lru_next[slot] = -1;
    d_lru_prev[slot] = -1;
}

// Insert `slot` at the MRU (front) of class `cls`'s LRU.
__device__ __forceinline__ void gpu_lru_push_front(
        int32_t* d_lru_next, int32_t* d_lru_prev,
        int32_t* d_class_head, int32_t* d_class_tail,
        int32_t* d_slot_class, int slot, int cls) {
    const int32_t head = d_class_head[cls];
    d_lru_next[slot] = head;
    d_lru_prev[slot] = -1;
    if (head >= 0) d_lru_prev[head] = slot; else d_class_tail[cls] = slot;
    d_class_head[cls] = slot;
    d_slot_class[slot] = cls;
}

// Re-bucket: remove from old class, insert at MRU of new class.
__device__ __forceinline__ void gpu_rebucket(
        int32_t* d_lru_next, int32_t* d_lru_prev,
        int32_t* d_class_head, int32_t* d_class_tail,
        int32_t* d_slot_class, int slot, int cls) {
    gpu_remove_from_lru(d_lru_next, d_lru_prev, d_class_head, d_class_tail,
                        d_slot_class, slot);
    gpu_lru_push_front(d_lru_next, d_lru_prev, d_class_head, d_class_tail,
                       d_slot_class, slot, cls);
}

// Choose a slot for a new (layer, expert) miss — faithful port of
// MoeCachePolicyCpu::allocate_slot. Prefers a free (not-in-use) slot outside the
// borrowed range; else evicts the coldest non-pinned slot (walk classes coldest-
// first, LRU tail), unmapping its owner. Increments *total_evictions on eviction.
__device__ __forceinline__ int gpu_allocate_slot(
        const int32_t* d_in_use, const int32_t* d_pinned,
        int32_t* d_owner_layer, int32_t* d_owner_expert, int32_t* d_in_use_w,
        int32_t* d_map, int num_experts, int num_slots,
        int32_t borrow_begin, int32_t borrow_end,
        int32_t* d_lru_next, int32_t* d_lru_prev,
        int32_t* d_class_head, int32_t* d_class_tail, int32_t* d_slot_class,
        uint64_t* total_evictions) {
    // 1. Prefer a free slot outside the borrowed range.
    for (int s = 0; s < num_slots; ++s) {
        if (borrow_begin >= 0 && s >= borrow_begin && s < borrow_end) continue;
        if (!d_in_use[s]) return s;
    }
    // 2. No free slot: evict the coldest non-pinned slot outside the borrowed range.
    ++(*total_evictions);
    for (int c = 0; c < kMoeCacheClasses; ++c) {
        for (int32_t it = d_class_tail[c]; it >= 0; it = d_lru_prev[it]) {
            const int victim = it;
            if (borrow_begin >= 0 && victim >= borrow_begin && victim < borrow_end)
                continue;
            if (d_pinned[victim]) continue;  // skip protected hits
            // Unmap the victim so the slot is truly free for the new occupant.
            // NOTE: do NOT unlink the victim from the LRU here — the caller
            // re-buckets it via gpu_rebucket, which handles the LRU splice.
            const int l = d_owner_layer[victim];
            const int e = d_owner_expert[victim];
            if (l >= 0) d_map[static_cast<size_t>(l) * num_experts + e] = -1;
            d_in_use_w[victim] = 0;
            d_owner_layer[victim] = -1;
            d_owner_expert[victim] = -1;
            return victim;
        }
    }
    // 3. Fallback: every allocatable slot is pinned — reuse the coldest class tail.
    for (int c = 0; c < kMoeCacheClasses; ++c) {
        for (int32_t it = d_class_tail[c]; it >= 0; it = d_lru_prev[it]) {
            const int victim = it;
            if (borrow_begin >= 0 && victim >= borrow_begin && victim < borrow_end)
                continue;
            const int l = d_owner_layer[victim];
            const int e = d_owner_expert[victim];
            if (l >= 0) d_map[static_cast<size_t>(l) * num_experts + e] = -1;
            d_in_use_w[victim] = 0;
            d_owner_layer[victim] = -1;
            d_owner_expert[victim] = -1;
            return victim;
        }
    }
    return 0;  // last resort
}

// ---------------------------------------------------------------------------
// Assign kernel — faithful single-threaded port of MoeCachePolicyCpu::assign_and_book.
// Runs on one thread (control flow is tiny: U<=64 unique experts, K<=8) so it is
// fully deterministic and matches the CPU golden model bit-for-bit.
// ---------------------------------------------------------------------------
__global__ void moe_cache_assign_kernel(
        int layer_id, const int32_t* d_topk_ids, const float* d_topk_w,
        int M, int K,
        int32_t* d_map, float* d_crf, int32_t* d_last_step,
        int32_t* d_owner_layer, int32_t* d_owner_expert,
        int32_t* d_in_use, int32_t* d_pinned, int32_t* d_tick,
        int32_t* d_borrow_begin, int32_t* d_borrow_end,
        int32_t* d_lru_next, int32_t* d_lru_prev,
        int32_t* d_class_head, int32_t* d_class_tail, int32_t* d_slot_class,
        int32_t* d_row_idx, int32_t* d_uniq_exp, int32_t* d_uniq_cnt,
        int32_t* d_pair_tok, int32_t* d_pair_exp, float* d_pair_wt,
        int32_t* d_pair_off, int32_t* d_pair_cnt,
        MoeCacheDispatchList* d_hit_list, MoeCacheDispatchList* d_miss_list,
        MoeCacheFill* d_fills, int32_t* d_n_fills,
        MoeCacheStats* d_stats,
        int num_experts, int num_slots, float crf_halflife) {
    // Fresh step: clear the per-step dispatch lists and pin flags (the CPU resets
    // out_hits/out_misses to a default-constructed struct each step).
    for (int s = 0; s < num_slots; ++s) d_pinned[s] = 0;
    d_hit_list->num_unique = 0;
    d_hit_list->num_pairs  = 0;
    d_miss_list->num_unique = 0;
    d_miss_list->num_pairs  = 0;
    for (int u = 0; u < kMoeCacheMaxUnique; ++u) {
        d_pair_off[u] = 0;
        d_pair_cnt[u] = 0;
    }

    // Dedup (layer, expert) pairs across the batch, preserving first-seen order.
    // The unique-expert scratch is sized kMoeCacheMaxUnique, so at most that many
    // distinct experts are tracked per step (matches the dispatch-list budget).
    for (int e = 0; e < num_experts; ++e) d_row_idx[e] = -1;
    int32_t uniq = 0;
    for (int t = 0; t < M; ++t) {
        for (int k = 0; k < K; ++k) {
            const int32_t e = d_topk_ids[static_cast<size_t>(t) * K + k];
            const float w = d_topk_w[static_cast<size_t>(t) * K + k];
            if (e < 0 || e >= num_experts) continue;  // bounds guard
            if (d_row_idx[e] < 0) {
                d_row_idx[e] = uniq;
                if (uniq < kMoeCacheMaxUnique) d_uniq_exp[uniq] = e;
                ++uniq;
            }
            // Record the (token, weight) pair in the flat CSR pair arrays. Each
            // unique expert's pairs are packed contiguously starting at d_pair_off[row].
            const int32_t row = d_row_idx[e];
            const int32_t off = d_pair_off[row];
            const int32_t cnt = d_pair_cnt[row];
            const int32_t slot_idx = off + cnt;
            if (slot_idx < kMoeCacheMaxPairs) {
                d_pair_tok[slot_idx] = t;
                d_pair_exp[slot_idx] = e;
                d_pair_wt[slot_idx] = w;
                d_pair_cnt[row] = cnt + 1;
                d_pair_off[row] = off;  // unchanged; kept explicit for clarity
            }
        }
    }
    d_uniq_cnt[0] = uniq;

    d_stats->total_lookups += static_cast<uint64_t>(M) * K;

    const int32_t tick = *d_tick;
    const int32_t borrow_begin = *d_borrow_begin;
    const int32_t borrow_end = *d_borrow_end;

    int32_t pair_cursor = 0;  // running CSR row index across all unique experts
    int32_t n_fills = 0;

    // Process at most kMoeCacheMaxUnique unique experts (the scratch/dispatch-list
    // budget). uniq may exceed this for very wide batches; the excess is still
    // counted but only the first kMoeCacheMaxUnique get a dispatch row / fill.
    const int32_t process = uniq < kMoeCacheMaxUnique ? uniq : kMoeCacheMaxUnique;
    for (int32_t u = 0; u < process; ++u) {
        const int32_t e = d_uniq_exp[u];
        const int slot = d_map[static_cast<size_t>(layer_id) * num_experts + e];
        const bool hit = (slot >= 0);

        // Refresh CRF and re-bucket the expert into its new class.
        if (hit) {
            const int dt = tick - d_last_step[slot];
            d_crf[slot] = moe_crf_update(d_crf[slot], dt, crf_halflife);
            d_last_step[slot] = tick;
            const int cls = moe_crf_to_class(d_crf[slot]);
            gpu_rebucket(d_lru_next, d_lru_prev, d_class_head, d_class_tail,
                         d_slot_class, slot, cls);
        }

        // Choose the destination dispatch list (hits vs misses).
        MoeCacheDispatchList* list = hit ? d_hit_list : d_miss_list;

        // Allocate a slot for misses (hits already own one).
        int dst = slot;
        if (!hit) {
            dst = gpu_allocate_slot(d_in_use, d_pinned, d_owner_layer, d_owner_expert,
                                    d_in_use, d_map, num_experts, num_slots,
                                    borrow_begin, borrow_end,
                                    d_lru_next, d_lru_prev, d_class_head, d_class_tail,
                                    d_slot_class, &d_stats->total_evictions);
            d_crf[dst] = 1.0f;
            d_last_step[dst] = tick;
            d_owner_layer[dst] = layer_id;
            d_owner_expert[dst] = e;
            d_in_use[dst] = 1;
            d_map[static_cast<size_t>(layer_id) * num_experts + e] = dst;
            const int cls = moe_crf_to_class(d_crf[dst]);
            gpu_rebucket(d_lru_next, d_lru_prev, d_class_head, d_class_tail,
                         d_slot_class, dst, cls);

            if (n_fills < kMoeCacheMaxUnique) {
                MoeCacheFill& f = d_fills[n_fills];
                f.dst_slot = dst;
                f.layer_id = layer_id;
                f.expert_id = e;
                f.pad = 0;
                ++n_fills;
            }
        }

        // Pin protection: accessed (hit) experts are never chosen as eviction victims.
        if (hit) d_pinned[dst] = 1;

        // Record this unique expert in the dispatch list (bounded).
        if (list->num_unique < kMoeCacheMaxUnique) {
            const int32_t off = pair_cursor;
            int32_t cnt = 0;
            const int32_t row = d_row_idx[e];
            const int32_t row_off = d_pair_off[row];
            const int32_t row_cnt = d_pair_cnt[row];
            for (int32_t p = 0; p < row_cnt; ++p) {
                if (pair_cursor >= kMoeCacheMaxPairs) break;
                const int32_t idx = row_off + p;
                list->tok_row[pair_cursor] = d_pair_tok[idx];
                list->exp_of_row[pair_cursor] = d_pair_exp[idx];
                list->row_wt[pair_cursor] = d_pair_wt[idx];
                ++pair_cursor;
                ++cnt;
            }
            list->slot_id[list->num_unique] = dst;
            list->expert_id[list->num_unique] = e;
            list->row_off[list->num_unique] = off;
            list->row_cnt[list->num_unique] = cnt;
            ++list->num_unique;
        }

        if (hit) ++d_stats->total_hits;
        else ++d_stats->total_misses;
    }

    d_n_fills[0] = n_fills;
    *d_tick = tick + 1;
}

// ---------------------------------------------------------------------------
// Book kernel — async 8-class Decayed-CRF LRU re-bucketing.
//
// The assign kernel already refreshed CRF and re-bucketed each accessed slot, so
// this kernel performs the idempotent LRU commit: it re-buckets every slot that is
// currently in use into its CRF class, guaranteeing the 8-class LRU is consistent
// with the policy state even if assign's in-kernel re-bucket was skipped. Runs on
// one thread (<= num_slots splices), zero CPU sync.
// ---------------------------------------------------------------------------
__global__ void moe_cache_book_kernel(
        const float* d_crf, const int32_t* d_last_step, int32_t* d_in_use,
        int32_t* d_lru_next, int32_t* d_lru_prev,
        int32_t* d_class_head, int32_t* d_class_tail, int32_t* d_slot_class,
        int num_slots) {
    // Re-bucket each in-use slot into its CRF class, preserving access-recency
    // order within the class (higher d_last_step = more recent = closer to MRU).
    // Uses dynamic shared memory (sized at launch) to avoid stack overflow on
    // the single-threaded <<<1,1>>> bookkeeping launch.
    //
    // Shared layout:
    //   [0 .. num_slots)                 : slot indices that are in use
    //   [num_slots .. 2*num_slots)       : their class ids
    //   [2*num_slots .. 3*num_slots)     : scratch for per-class member lists
    extern __shared__ int32_t smem[];
    int32_t* slots   = smem;                       // num_slots entries
    int32_t* classes = smem + num_slots;           // num_slots entries
    int32_t* members = smem + 2 * num_slots;       // num_slots entries

    // Collect in-use slots and their classes. Iterate each class's EXISTING LRU
    // (maintained incrementally by the assign kernel's gpu_rebucket) so that slots
    // tied on d_last_step keep the assign kernel's access-recency order — matching
    // the CPU golden model's insert-at-front rebucket. Falling back to slot-index
    // order would break ties differently and diverge from the CPU's eviction choice.
    int32_t n = 0;
    for (int c = 0; c < kMoeCacheClasses; ++c) {
        for (int32_t s = d_class_head[c]; s >= 0; s = d_lru_next[s]) {
            if (!d_in_use[s]) continue;
            slots[n]   = s;
            classes[n] = moe_crf_to_class(d_crf[s]);
            ++n;
        }
    }
    // Any in-use slot not yet collected (e.g. assign's re-bucket was skipped for it)
    // is appended in slot-index order so it still gets a class and an LRU position.
    for (int s = 0; s < num_slots; ++s) {
        if (!d_in_use[s]) continue;
        bool seen = false;
        for (int i = 0; i < n; ++i) if (slots[i] == s) { seen = true; break; }
        if (seen) continue;
        slots[n]   = s;
        classes[n] = moe_crf_to_class(d_crf[s]);
        ++n;
    }
    // Reset class head/tail (the rebuild below repopulates them; empty classes stay -1).
    for (int c = 0; c < kMoeCacheClasses; ++c) {
        d_class_head[c] = -1;
        d_class_tail[c] = -1;
    }
    // For each class, gather its slots and build the LRU list with most-recent at
    // head (MRU) and least-recent at tail (LRU). The CPU golden model maintains each
    // class LRU via insert-at-front on every access, so within a class the order is
    // access-recency: higher d_last_step = more recent = closer to MRU. Ties (same
    // d_last_step, i.e. accessed in the same step) keep first-seen/dedup order; we
    // reproduce that by a stable insertion sort on d_last_step descending over the
    // slot-index collection order, which is exactly the dedup order for a step.
    for (int c = 0; c < kMoeCacheClasses; ++c) {
        int32_t nm = 0;
        for (int i = 0; i < n; ++i) {
            if (classes[i] == c) members[nm++] = slots[i];
        }
        // Stable insertion sort by d_last_step descending. Equal d_last_step keeps
        // the incoming (slot-index = dedup) order, matching the CPU's insert-at-front.
        for (int i = 1; i < nm; ++i) {
            const int32_t key      = members[i];
            const int32_t key_step = d_last_step[key];
            int j = i - 1;
            while (j >= 0 && d_last_step[members[j]] < key_step) {
                members[j + 1] = members[j];
                --j;
            }
            members[j + 1] = key;
        }
        // Build LRU list: most-recent (highest d_last_step) at head/MRU.
        for (int i = 0; i < nm; ++i) {
            const int32_t s = members[i];
            d_slot_class[s] = c;
            d_lru_next[s] = -1;
            d_lru_prev[s] = (i == 0) ? -1 : members[i - 1];
            if (i > 0) d_lru_next[members[i - 1]] = s;
        }
        if (nm > 0) {
            d_class_head[c] = members[0];
            d_class_tail[c] = members[nm - 1];
        }
    }
}

// Reset kernel — cold cache: clear map/owner/in_use/pinned, tick, stats, LRU.
__global__ void moe_cache_reset_kernel(
        int32_t* d_map, float* d_crf, int32_t* d_last_step,
        int32_t* d_owner_layer, int32_t* d_owner_expert,
        int32_t* d_in_use, int32_t* d_pinned, int32_t* d_tick,
        int32_t* d_borrow_begin, int32_t* d_borrow_end,
        int32_t* d_lru_next, int32_t* d_lru_prev,
        int32_t* d_class_head, int32_t* d_class_tail, int32_t* d_slot_class,
        MoeCacheDispatchList* d_hit_list, MoeCacheDispatchList* d_miss_list,
        int32_t* d_n_fills, MoeCacheStats* d_stats,
        int num_layers, int num_experts, int num_slots) {
    for (int l = 0; l < num_layers; ++l)
        for (int e = 0; e < num_experts; ++e)
            d_map[static_cast<size_t>(l) * num_experts + e] = -1;
    for (int s = 0; s < num_slots; ++s) {
        d_crf[s] = 1.0f;
        d_last_step[s] = 0;
        d_owner_layer[s] = -1;
        d_owner_expert[s] = -1;
        d_in_use[s] = 0;
        d_pinned[s] = 0;
        d_slot_class[s] = -1;
        d_lru_next[s] = -1;
        d_lru_prev[s] = -1;
    }
    for (int c = 0; c < kMoeCacheClasses; ++c) {
        d_class_head[c] = -1;
        d_class_tail[c] = -1;
    }
    d_borrow_begin[0] = -1;
    d_borrow_end[0] = -1;
    *d_tick = 0;
    d_hit_list->num_unique = 0;
    d_hit_list->num_pairs = 0;
    d_miss_list->num_unique = 0;
    d_miss_list->num_pairs = 0;
    d_n_fills[0] = 0;
    d_stats->total_lookups = 0;
    d_stats->total_hits = 0;
    d_stats->total_misses = 0;
    d_stats->total_evictions = 0;
    d_stats->total_bytes_h2d = 0;
}

}  // namespace

// ---------------------------------------------------------------------------
// InGraphMoeCache method implementations.
// ---------------------------------------------------------------------------
void InGraphMoeCache::init(const MoeCacheConfig& cfg,
                           const MappedHostExpertStore& store,
                           void* vram_bank_base, size_t vram_bank_bytes,
                           int device_id) {
    release();  // idempotent: free any prior state
    cfg_ = cfg;
    store_ = &store;
    d_bank_base_ = vram_bank_base;
    bank_bytes_ = vram_bank_bytes;
    device_id_ = device_id;

    const int L = cfg.num_layers;
    const int E = cfg.num_experts;
    const int S = cfg.num_slots;

    // Policy state.
    HF_CUDA_CHECK(cudaMalloc(&d_map_, sizeof(int32_t) * static_cast<size_t>(L) * E));
    HF_CUDA_CHECK(cudaMalloc(&d_crf_, sizeof(float) * S));
    HF_CUDA_CHECK(cudaMalloc(&d_last_step_, sizeof(int32_t) * S));
    HF_CUDA_CHECK(cudaMalloc(&d_owner_layer_, sizeof(int32_t) * S));
    HF_CUDA_CHECK(cudaMalloc(&d_owner_expert_, sizeof(int32_t) * S));
    HF_CUDA_CHECK(cudaMalloc(&d_in_use_, sizeof(int32_t) * S));
    HF_CUDA_CHECK(cudaMalloc(&d_pinned_, sizeof(int32_t) * S));
    HF_CUDA_CHECK(cudaMalloc(&d_tick_, sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_borrow_begin_, sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_borrow_end_, sizeof(int32_t)));
    // 8-class LRU as per-slot doubly-linked lists + per-class head/tail.
    HF_CUDA_CHECK(cudaMalloc(&d_lru_next_, sizeof(int32_t) * S));
    HF_CUDA_CHECK(cudaMalloc(&d_lru_prev_, sizeof(int32_t) * S));
    HF_CUDA_CHECK(cudaMalloc(&d_class_head_, sizeof(int32_t) * kMoeCacheClasses));
    HF_CUDA_CHECK(cudaMalloc(&d_class_tail_, sizeof(int32_t) * kMoeCacheClasses));
    HF_CUDA_CHECK(cudaMalloc(&d_slot_class_, sizeof(int32_t) * S));
    // Dedup scratch.
    HF_CUDA_CHECK(cudaMalloc(&d_row_idx_, sizeof(int32_t) * E));
    HF_CUDA_CHECK(cudaMalloc(&d_uniq_exp_, sizeof(int32_t) * kMoeCacheMaxUnique));
    HF_CUDA_CHECK(cudaMalloc(&d_uniq_cnt_, sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_pair_tok_, sizeof(int32_t) * kMoeCacheMaxPairs));
    HF_CUDA_CHECK(cudaMalloc(&d_pair_exp_, sizeof(int32_t) * kMoeCacheMaxPairs));
    HF_CUDA_CHECK(cudaMalloc(&d_pair_wt_, sizeof(float) * kMoeCacheMaxPairs));
    HF_CUDA_CHECK(cudaMalloc(&d_pair_off_, sizeof(int32_t) * kMoeCacheMaxUnique));
    HF_CUDA_CHECK(cudaMalloc(&d_pair_cnt_, sizeof(int32_t) * kMoeCacheMaxUnique));
    // Dispatch outputs.
    HF_CUDA_CHECK(cudaMalloc(&d_hit_list_, sizeof(MoeCacheDispatchList)));
    HF_CUDA_CHECK(cudaMalloc(&d_miss_list_, sizeof(MoeCacheDispatchList)));
    HF_CUDA_CHECK(cudaMalloc(&d_fills_, sizeof(MoeCacheFill) * kMoeCacheMaxUnique));
    HF_CUDA_CHECK(cudaMalloc(&d_n_fills_, sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(&d_stats_, sizeof(MoeCacheStats)));

    // Streams + events.
    HF_CUDA_CHECK(cudaStreamCreate(&stream_fill_));
    HF_CUDA_CHECK(cudaStreamCreate(&stream_book_));
    HF_CUDA_CHECK(cudaEventCreate(&ev_assign_done_));
    HF_CUDA_CHECK(cudaEventCreate(&ev_gu_done_));
    HF_CUDA_CHECK(cudaEventCreate(&ev_down_done_));
    HF_CUDA_CHECK(cudaEventCreate(&ev_book_done_));

    // Cold-cache reset on the fill stream, then sync so init returns a ready cache.
    reset(stream_fill_);
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_fill_));
}

void InGraphMoeCache::release() {
    if (d_map_) cudaFree(d_map_);
    if (d_crf_) cudaFree(d_crf_);
    if (d_last_step_) cudaFree(d_last_step_);
    if (d_owner_layer_) cudaFree(d_owner_layer_);
    if (d_owner_expert_) cudaFree(d_owner_expert_);
    if (d_in_use_) cudaFree(d_in_use_);
    if (d_pinned_) cudaFree(d_pinned_);
    if (d_tick_) cudaFree(d_tick_);
    if (d_borrow_begin_) cudaFree(d_borrow_begin_);
    if (d_borrow_end_) cudaFree(d_borrow_end_);
    if (d_lru_next_) cudaFree(d_lru_next_);
    if (d_lru_prev_) cudaFree(d_lru_prev_);
    if (d_class_head_) cudaFree(d_class_head_);
    if (d_class_tail_) cudaFree(d_class_tail_);
    if (d_slot_class_) cudaFree(d_slot_class_);
    if (d_row_idx_) cudaFree(d_row_idx_);
    if (d_uniq_exp_) cudaFree(d_uniq_exp_);
    if (d_uniq_cnt_) cudaFree(d_uniq_cnt_);
    if (d_pair_tok_) cudaFree(d_pair_tok_);
    if (d_pair_exp_) cudaFree(d_pair_exp_);
    if (d_pair_wt_) cudaFree(d_pair_wt_);
    if (d_pair_off_) cudaFree(d_pair_off_);
    if (d_pair_cnt_) cudaFree(d_pair_cnt_);
    if (d_hit_list_) cudaFree(d_hit_list_);
    if (d_miss_list_) cudaFree(d_miss_list_);
    if (d_fills_) cudaFree(d_fills_);
    if (d_n_fills_) cudaFree(d_n_fills_);
    if (d_stats_) cudaFree(d_stats_);
    if (stream_fill_) cudaStreamDestroy(stream_fill_);
    if (stream_book_) cudaStreamDestroy(stream_book_);
    if (ev_assign_done_) cudaEventDestroy(ev_assign_done_);
    if (ev_gu_done_) cudaEventDestroy(ev_gu_done_);
    if (ev_down_done_) cudaEventDestroy(ev_down_done_);
    if (ev_book_done_) cudaEventDestroy(ev_book_done_);
    d_map_ = nullptr; d_crf_ = nullptr; d_last_step_ = nullptr;
    d_owner_layer_ = nullptr; d_owner_expert_ = nullptr;
    d_in_use_ = nullptr; d_pinned_ = nullptr; d_tick_ = nullptr;
    d_borrow_begin_ = nullptr; d_borrow_end_ = nullptr;
    d_lru_next_ = nullptr; d_lru_prev_ = nullptr;
    d_class_head_ = nullptr; d_class_tail_ = nullptr; d_slot_class_ = nullptr;
    d_row_idx_ = nullptr; d_uniq_exp_ = nullptr; d_uniq_cnt_ = nullptr;
    d_pair_tok_ = nullptr; d_pair_exp_ = nullptr; d_pair_wt_ = nullptr;
    d_pair_off_ = nullptr; d_pair_cnt_ = nullptr;
    d_hit_list_ = nullptr; d_miss_list_ = nullptr; d_fills_ = nullptr;
    d_n_fills_ = nullptr; d_stats_ = nullptr;
    stream_fill_ = nullptr; stream_book_ = nullptr;
    ev_assign_done_ = nullptr; ev_gu_done_ = nullptr;
    ev_down_done_ = nullptr; ev_book_done_ = nullptr;
    d_bank_base_ = nullptr; bank_bytes_ = 0; store_ = nullptr;
}

void InGraphMoeCache::reset(cudaStream_t stream) {
    const int L = cfg_.num_layers;
    const int E = cfg_.num_experts;
    const int S = cfg_.num_slots;
    moe_cache_reset_kernel<<<1, 1, 0, stream>>>(
        d_map_, d_crf_, d_last_step_, d_owner_layer_, d_owner_expert_,
        d_in_use_, d_pinned_, d_tick_, d_borrow_begin_, d_borrow_end_,
        d_lru_next_, d_lru_prev_, d_class_head_, d_class_tail_, d_slot_class_,
        d_hit_list_, d_miss_list_, d_n_fills_, d_stats_, L, E, S);
    HF_CUDA_CHECK(cudaGetLastError());
}

void InGraphMoeCache::launch_assign(int layer_id, const int32_t* d_topk_ids,
                                    const float* d_topk_w, int M, int K,
                                    cudaStream_t compute_stream) {
    const int L = cfg_.num_layers;
    const int E = cfg_.num_experts;
    const int S = cfg_.num_slots;
    moe_cache_assign_kernel<<<1, 1, 0, compute_stream>>>(
        layer_id, d_topk_ids, d_topk_w, M, K,
        d_map_, d_crf_, d_last_step_, d_owner_layer_, d_owner_expert_,
        d_in_use_, d_pinned_, d_tick_, d_borrow_begin_, d_borrow_end_,
        d_lru_next_, d_lru_prev_, d_class_head_, d_class_tail_, d_slot_class_,
        d_row_idx_, d_uniq_exp_, d_uniq_cnt_,
        d_pair_tok_, d_pair_exp_, d_pair_wt_, d_pair_off_, d_pair_cnt_,
        d_hit_list_, d_miss_list_, d_fills_, d_n_fills_, d_stats_,
        E, S, cfg_.crf_halflife);
    HF_CUDA_CHECK(cudaGetLastError());
    // Signal that assign is done so fill/book streams can join.
    HF_CUDA_CHECK(cudaEventRecord(ev_assign_done_, compute_stream));
}

void InGraphMoeCache::launch_fill_async(cudaStream_t compute_stream) {
    if (!store_ || !d_bank_base_) return;
    // Fill stream waits for assign, then streams gate/up/down with split-join events.
    HF_CUDA_CHECK(cudaStreamWaitEvent(stream_fill_, ev_assign_done_, 0));
    const int S = cfg_.num_slots;
    const size_t per_kind = bank_bytes_ / 3;  // banks partitioned evenly across kinds
    uint8_t* base = static_cast<uint8_t*>(d_bank_base_);
    // Each kind's bank is sized num_slots * per-slot-stride; the split-join launcher
    // derives strides/bytes from store.layout(). We pass the three kind bases.
    launch_moe_cache_fill_split_join(
        *store_,
        base,
        base + per_kind,
        base + 2 * per_kind,
        d_fills_, d_n_fills_, cfg_.fill_ctas, stream_fill_,
        ev_gu_done_, ev_down_done_);
    (void)S;
}

void InGraphMoeCache::launch_book_async(cudaStream_t compute_stream) {
    const int S = cfg_.num_slots;
    // Book stream waits for assign, then re-buckets the 8-class CRF-LRU.
    HF_CUDA_CHECK(cudaStreamWaitEvent(stream_book_, ev_assign_done_, 0));
    // Dynamic shared memory: 3 arrays of num_slots int32 (slots, classes, members).
    const size_t smem_bytes = static_cast<size_t>(S) * 3 * sizeof(int32_t);
    moe_cache_book_kernel<<<1, 1, smem_bytes, stream_book_>>>(
        d_crf_, d_last_step_, d_in_use_, d_lru_next_, d_lru_prev_,
        d_class_head_, d_class_tail_, d_slot_class_, S);
    HF_CUDA_CHECK(cudaGetLastError());
    HF_CUDA_CHECK(cudaEventRecord(ev_book_done_, stream_book_));
    (void)compute_stream;
}

void InGraphMoeCache::wait_gu_ready(cudaStream_t compute_stream) {
    HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_gu_done_, 0));
}

void InGraphMoeCache::wait_down_ready(cudaStream_t compute_stream) {
    HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_down_done_, 0));
}

void InGraphMoeCache::wait_book_ready(cudaStream_t compute_stream) {
    HF_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_book_done_, 0));
}

uint8_t* InGraphMoeCache::bank_ptr(MoeTensorKind k) const {
    if (!d_bank_base_) return nullptr;
    const size_t per_kind = bank_bytes_ / 3;
    size_t off = 0;
    switch (k) {
        case MoeTensorKind::Gate: off = 0; break;
        case MoeTensorKind::Up:   off = per_kind; break;
        case MoeTensorKind::Down: off = 2 * per_kind; break;
    }
    return static_cast<uint8_t*>(d_bank_base_) + off;
}

MoeCacheStats InGraphMoeCache::read_stats_sync(cudaStream_t stream) const {
    MoeCacheStats s{};
    // Blocking read: D2H + sync. Only for /health or tests, never the hot path.
    HF_CUDA_CHECK(cudaMemcpy(&s, d_stats_, sizeof(MoeCacheStats), cudaMemcpyDeviceToHost));
    (void)stream;
    return s;
}

}  // namespace hf