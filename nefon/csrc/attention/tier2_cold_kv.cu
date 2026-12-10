#include "photon_adapter.cuh"

#include <sys/mman.h>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace hf {

void Tier2ColdKvPool::init_from_mapped_region(void* mapped_host_ptr, size_t bytes, int vram_cap_tokens) {
    destroy();
    if (!mapped_host_ptr || bytes < (64ULL << 20)) return;

    vram_token_cap = vram_cap_tokens;
    constexpr size_t PAGE_TOK = QsaPagedKvCache::PAGE_SIZE;
    constexpr size_t BLK_PAGE = QsaPagedKvCache::BLOCKS_PAGE;
    constexpr size_t BYTES_PER_PAGE_10L =
        10ULL * (2ULL * PAGE_TOK * QsaPagedKvCache::KV_HEADS * QsaPagedKvCache::HEAD_DIM * sizeof(int8_t) +
                 2ULL * PAGE_TOK * QsaPagedKvCache::KV_HEADS * QsaPagedKvCache::GROUPS_HEAD * sizeof(half) +
                 1ULL * BLK_PAGE * QsaPagedKvCache::IDX_DIM * sizeof(half));

    const size_t num_pages = (bytes - (4ULL << 20)) / BYTES_PER_PAGE_10L;
    if (num_pages == 0) return;
    cold_max_tokens = static_cast<int>(num_pages * PAGE_TOK);

    const size_t kv_bytes  = align_up(10ULL * cold_max_tokens * 2 * 256 * sizeof(int8_t), 4096);
    const size_t sc_bytes  = align_up(10ULL * cold_max_tokens * 2 * 8   * sizeof(half),   4096);

    host_base = mapped_host_ptr;
    host_bytes = bytes;
    owns_mapping = false;
    used_hugetlb = true;

    void* d_base_v = nullptr;
    HF_CUDA_CHECK(cudaHostGetDevicePointer(&d_base_v, host_base, 0));
    uint8_t* p = static_cast<uint8_t*>(d_base_v);
    d_k_int8   = reinterpret_cast<int8_t*>(p); p += kv_bytes;
    d_v_int8   = reinterpret_cast<int8_t*>(p); p += kv_bytes;
    d_k_scale  = reinterpret_cast<half*>(p);   p += sc_bytes;
    d_v_scale  = reinterpret_cast<half*>(p);   p += sc_bytes;
    d_idx_pool = reinterpret_cast<half*>(p);

    enabled = true;
    std::fprintf(stderr,
                 "[Tier2 Cold KV] Attached %.2f GiB 2MB HugePages -> +%d cold Mode-A tokens (total capacity %d tokens!)\n",
                 double(host_bytes) / (1024.0 * 1024.0 * 1024.0),
                 cold_max_tokens, vram_token_cap + cold_max_tokens);
}

void Tier2ColdKvPool::init(int vram_cap_tokens, size_t max_host_bytes, bool strict_hugepages) {
    destroy();
    if (max_host_bytes < (64ULL << 20)) return;

    vram_token_cap = vram_cap_tokens;

    // Per-256-token page across all 10 QSA layers = 2,949,120 B (2.8125 MiB = 11.25 KiB/tok)
    constexpr size_t PAGE_TOK = QsaPagedKvCache::PAGE_SIZE; // 256
    constexpr size_t BLK_PAGE = QsaPagedKvCache::BLOCKS_PAGE; // 64
    constexpr size_t BYTES_PER_PAGE_10L =
        10ULL * (2ULL * PAGE_TOK * QsaPagedKvCache::KV_HEADS * QsaPagedKvCache::HEAD_DIM * sizeof(int8_t) +
                 2ULL * PAGE_TOK * QsaPagedKvCache::KV_HEADS * QsaPagedKvCache::GROUPS_HEAD * sizeof(half) +
                 1ULL * BLK_PAGE * QsaPagedKvCache::IDX_DIM * sizeof(half));

    const size_t usable = max_host_bytes - (4ULL << 20);
    const size_t num_pages = usable / BYTES_PER_PAGE_10L;
    if (num_pages == 0) return;

    cold_max_tokens = static_cast<int>(num_pages * PAGE_TOK);

    const size_t kv_bytes  = align_up(10ULL * cold_max_tokens * 2 * 256 * sizeof(int8_t), 4096);
    const size_t sc_bytes  = align_up(10ULL * cold_max_tokens * 2 * 8   * sizeof(half),   4096);
    const size_t idx_bytes = align_up(10ULL * (cold_max_tokens / 4) * 128 * sizeof(half), 4096);
    const size_t total_raw = kv_bytes * 2 + sc_bytes * 2 + idx_bytes;
    host_bytes = align_up(total_raw, 2ULL << 20); // 2 MiB HugePage alignment

    void* ptr = mmap(nullptr, host_bytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_POPULATE, -1, 0);
    if (ptr != MAP_FAILED) {
        used_hugetlb = true;
    } else {
        if (strict_hugepages) {
            throw std::runtime_error("Tier2ColdKvPool failed 2MB HugePage mmap (" +
                                     std::to_string(host_bytes >> 20) + " MiB)");
        }
        ptr = mmap(nullptr, host_bytes, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr == MAP_FAILED) {
            throw std::runtime_error("Tier2ColdKvPool failed fallback mmap");
        }
#ifdef MADV_HUGEPAGE
        madvise(ptr, host_bytes, MADV_HUGEPAGE);
#endif
        used_hugetlb = false;
    }

    host_base = ptr;
    owns_mapping = true;
    HF_CUDA_CHECK(cudaHostRegister(host_base, host_bytes, cudaHostRegisterMapped));

    void* d_base_v = nullptr;
    HF_CUDA_CHECK(cudaHostGetDevicePointer(&d_base_v, host_base, 0));
    uint8_t* p = static_cast<uint8_t*>(d_base_v);

    d_k_int8   = reinterpret_cast<int8_t*>(p); p += kv_bytes;
    d_v_int8   = reinterpret_cast<int8_t*>(p); p += kv_bytes;
    d_k_scale  = reinterpret_cast<half*>(p);   p += sc_bytes;
    d_v_scale  = reinterpret_cast<half*>(p);   p += sc_bytes;
    d_idx_pool = reinterpret_cast<half*>(p);

    enabled = true;
    std::fprintf(stderr,
                 "[Tier2 Cold KV] Mapped %.2f GiB %s -> +%d cold Mode-A tokens (total capacity %d tokens!)\n",
                 double(host_bytes) / (1024.0 * 1024.0 * 1024.0),
                 used_hugetlb ? "2MB HugePages" : "THP mmap",
                 cold_max_tokens, vram_token_cap + cold_max_tokens);
}

size_t Tier2ColdKvPool::estimate_host_bytes_for_tokens(int cold_tokens) {
    if (cold_tokens <= 0) return 20ULL << 30;
    constexpr size_t PAGE_TOK = QsaPagedKvCache::PAGE_SIZE;
    constexpr size_t BLK_PAGE = QsaPagedKvCache::BLOCKS_PAGE;
    const size_t pages = (static_cast<size_t>(cold_tokens) + PAGE_TOK - 1) / PAGE_TOK;
    const size_t BYTES_PER_PAGE_10L =
        10ULL * (2ULL * PAGE_TOK * QsaPagedKvCache::KV_HEADS * QsaPagedKvCache::HEAD_DIM * sizeof(int8_t) +
                 2ULL * PAGE_TOK * QsaPagedKvCache::KV_HEADS * QsaPagedKvCache::GROUPS_HEAD * sizeof(half) +
                 1ULL * BLK_PAGE * QsaPagedKvCache::IDX_DIM * sizeof(half));
    // Add 8 MiB headroom for init_from_mapped_region's 4 MiB subtraction + 4 KiB alignments + 2 MiB HugePage align
    return align_up(pages * BYTES_PER_PAGE_10L + (8ULL << 20), 2ULL << 20);
}

size_t Tier2ColdKvPool::estimate_vram_hot_tier_bytes(int cold_tokens, int cache_blks_per_layer, bool vram_idx, bool idx_i8) {
    if (cold_tokens <= 0) return 0;
    constexpr size_t PAGE_TOK = QsaPagedKvCache::PAGE_SIZE;
    const size_t aligned_toks = ((static_cast<size_t>(cold_tokens) + PAGE_TOK - 1) / PAGE_TOK) * PAGE_TOK;
    const size_t cold_blks = aligned_toks >> 2;
    size_t total = 0;
    if (vram_idx) {
        if (idx_i8) {
            total += align_up(10ULL * cold_blks * 128ULL * sizeof(int8_t), 256);
            total += align_up(10ULL * cold_blks * sizeof(half), 256);
        } else {
            total += align_up(10ULL * cold_blks * 128ULL * sizeof(half), 256);
        }
    }
    if (cache_blks_per_layer > 0) {
        const size_t cblks = static_cast<size_t>(cache_blks_per_layer);
        const size_t ctoks = cblks * 4ULL;
        const size_t kv_b  = align_up(10ULL * ctoks * 2ULL * 256ULL * sizeof(int8_t), 256);
        const size_t sc_b  = align_up(10ULL * ctoks * 2ULL * 8ULL   * sizeof(half),   256);
        const size_t b2s_b = align_up(10ULL * cold_blks * sizeof(int32_t), 256);
        const size_t s2b_b = align_up(10ULL * cblks * sizeof(int32_t), 256);
        const size_t ref_b = align_up(10ULL * cblks * sizeof(uint8_t), 256);
        const size_t gen_b = align_up(10ULL * cblks * sizeof(uint32_t), 256);
        const size_t ctl_b = align_up(10ULL * sizeof(int32_t), 256)
                           + align_up(10ULL * sizeof(uint32_t), 256)
                           + align_up(MAX_MISS_PER_CALL * sizeof(int32_t), 256) * 2
                           + 256;
        const size_t r_kv_b = align_up(10ULL * LOCAL_RING_TOKENS * 2ULL * 256ULL * sizeof(int8_t), 256);
        const size_t r_sc_b = align_up(10ULL * LOCAL_RING_TOKENS * 2ULL * 8ULL   * sizeof(half),   256);
        total += kv_b * 2 + sc_b * 2 + r_kv_b * 2 + r_sc_b * 2 + b2s_b + s2b_b + ref_b + gen_b + ctl_b;
    }
    return total;
}

void Tier2ColdKvPool::init_vram_hot_tier(StaticGpuArena& arena, int cache_blks_per_layer, bool vram_idx,
                                         bool idx_i8, size_t min_kv_reserve_bytes) {
    if (!enabled || cold_max_tokens <= 0) return;

    const size_t cold_blks = static_cast<size_t>(cold_max_tokens) >> 2;
    size_t vram_idx_bytes = 0;
    if (vram_idx) {
        if (idx_i8) {
            const size_t i8_b = align_up(10ULL * cold_blks * 128ULL * sizeof(int8_t), 256);
            const size_t sc_b = align_up(10ULL * cold_blks * sizeof(half), 256);
            vram_idx_bytes = i8_b + sc_b;
            const size_t avail = arena.remaining();
            if (avail > vram_idx_bytes + min_kv_reserve_bytes) {
                d_idx_i8 = static_cast<int8_t*>(arena.alloc(i8_b, "t2_vram_idx_i8", 256));
                d_idx_sc = static_cast<half*>(arena.alloc(sc_b, "t2_vram_idx_sc", 256));
                has_vram_idx = true;
                has_vram_idx_i8 = true;
            } else {
                const size_t max_idx_budget = (avail > min_kv_reserve_bytes) ? (avail - min_kv_reserve_bytes) : 0;
                const size_t per_page = 10ULL * QsaPagedKvCache::BLOCKS_PAGE * (128ULL * sizeof(int8_t) + sizeof(half));
                const size_t max_pages = max_idx_budget / per_page;
                if (max_pages >= 256) {
                    cold_max_tokens = static_cast<int>(max_pages * QsaPagedKvCache::PAGE_SIZE);
                    const size_t adj_blks = static_cast<size_t>(cold_max_tokens) >> 2;
                    const size_t ai8 = align_up(10ULL * adj_blks * 128ULL * sizeof(int8_t), 256);
                    const size_t asc = align_up(10ULL * adj_blks * sizeof(half), 256);
                    vram_idx_bytes = ai8 + asc;
                    d_idx_i8 = static_cast<int8_t*>(arena.alloc(ai8, "t2_vram_idx_i8", 256));
                    d_idx_sc = static_cast<half*>(arena.alloc(asc, "t2_vram_idx_sc", 256));
                    has_vram_idx = true;
                    has_vram_idx_i8 = true;
                }
            }
        } else {
            // 10 layers * cold_blks * 128 * sizeof(half) = 0.625 KiB/token
            vram_idx_bytes = align_up(10ULL * cold_blks * 128ULL * sizeof(half), 256);
            const size_t avail = arena.remaining();
            if (avail > vram_idx_bytes + min_kv_reserve_bytes) {
                d_idx_pool = static_cast<half*>(arena.alloc(vram_idx_bytes, "t2_vram_idx_pool", 256));
                has_vram_idx = true;
                has_vram_idx_i8 = false;
            } else {
                const size_t max_idx_budget = (avail > min_kv_reserve_bytes) ? (avail - min_kv_reserve_bytes) : 0;
                const size_t max_pages = max_idx_budget / (10ULL * QsaPagedKvCache::BLOCKS_PAGE * 128ULL * sizeof(half));
                if (max_pages >= 256) {
                    cold_max_tokens = static_cast<int>(max_pages * QsaPagedKvCache::PAGE_SIZE);
                    const size_t adj_blks = static_cast<size_t>(cold_max_tokens) >> 2;
                    vram_idx_bytes = align_up(10ULL * adj_blks * 128ULL * sizeof(half), 256);
                    d_idx_pool = static_cast<half*>(arena.alloc(vram_idx_bytes, "t2_vram_idx_pool", 256));
                    has_vram_idx = true;
                    has_vram_idx_i8 = false;
                }
            }
        }
    }

    size_t vram_cache_bytes = 0;
    if (cache_blks_per_layer > 0) {
        const size_t cblks = static_cast<size_t>(cache_blks_per_layer);
        const size_t ctoks = cblks * 4ULL;
        const size_t cur_cold_blks = static_cast<size_t>(cold_max_tokens) >> 2;
        const size_t kv_b  = align_up(10ULL * ctoks * 2ULL * 256ULL * sizeof(int8_t), 256);
        const size_t sc_b  = align_up(10ULL * ctoks * 2ULL * 8ULL   * sizeof(half),   256);
        const size_t b2s_b = align_up(10ULL * cur_cold_blks * sizeof(int32_t), 256);
        const size_t s2b_b = align_up(10ULL * cblks * sizeof(int32_t), 256);
        const size_t ref_b = align_up(10ULL * cblks * sizeof(uint8_t), 256);
        const size_t gen_b = align_up(10ULL * cblks * sizeof(uint32_t), 256);
        const size_t ctl_b = align_up(10ULL * sizeof(int32_t), 256)
                           + align_up(10ULL * sizeof(uint32_t), 256)
                           + align_up(MAX_MISS_PER_CALL * sizeof(int32_t), 256) * 2
                           + 256;
        const size_t r_kv_b = align_up(10ULL * LOCAL_RING_TOKENS * 2ULL * 256ULL * sizeof(int8_t), 256);
        const size_t r_sc_b = align_up(10ULL * LOCAL_RING_TOKENS * 2ULL * 8ULL   * sizeof(half),   256);
        const size_t need  = kv_b * 2 + sc_b * 2 + r_kv_b * 2 + r_sc_b * 2 + b2s_b + s2b_b + ref_b + gen_b + ctl_b;
        const size_t kv_guard = std::min(min_kv_reserve_bytes, size_t(256ULL << 20));
        if (arena.remaining() >= need + kv_guard) {
            d_ring_k      = static_cast<int8_t*>(arena.alloc(r_kv_b, "t2_ring_k", 256));
            d_ring_v      = static_cast<int8_t*>(arena.alloc(r_kv_b, "t2_ring_v", 256));
            d_ring_ks     = static_cast<half*>(arena.alloc(r_sc_b, "t2_ring_ks", 256));
            d_ring_vs     = static_cast<half*>(arena.alloc(r_sc_b, "t2_ring_vs", 256));
            d_cache_k     = static_cast<int8_t*>(arena.alloc(kv_b, "t2_cache_k", 256));
            d_cache_v     = static_cast<int8_t*>(arena.alloc(kv_b, "t2_cache_v", 256));
            d_cache_ks    = static_cast<half*>(arena.alloc(sc_b, "t2_cache_ks", 256));
            d_cache_vs    = static_cast<half*>(arena.alloc(sc_b, "t2_cache_vs", 256));
            d_blk_to_slot = static_cast<int32_t*>(arena.alloc(b2s_b, "t2_blk_to_slot", 256));
            d_slot_to_blk = static_cast<int32_t*>(arena.alloc(s2b_b, "t2_slot_to_blk", 256));
            d_slot_ref    = static_cast<uint8_t*>(arena.alloc(ref_b, "t2_slot_ref", 256));
            d_slot_gen    = static_cast<uint32_t*>(arena.alloc(gen_b, "t2_slot_gen", 256));
            d_clock_hand  = static_cast<int32_t*>(arena.alloc(align_up(10ULL * sizeof(int32_t), 256), "t2_clock_hand", 256));
            d_gen_counter = static_cast<uint32_t*>(arena.alloc(align_up(10ULL * sizeof(uint32_t), 256), "t2_gen_counter", 256));
            d_miss_cb     = static_cast<int32_t*>(arena.alloc(align_up(MAX_MISS_PER_CALL * sizeof(int32_t), 256), "t2_miss_cb", 256));
            d_miss_slot   = static_cast<int32_t*>(arena.alloc(align_up(MAX_MISS_PER_CALL * sizeof(int32_t), 256), "t2_miss_slot", 256));
            d_miss_cnt    = static_cast<int32_t*>(arena.alloc(256, "t2_miss_cnt", 256));
            cache_blocks_per_layer = cache_blks_per_layer;
            vram_cache_bytes = need;
            reset_cache(nullptr);
        }
    }

    std::fprintf(stderr,
                 "[Tier2 VRAM Hot Tier] vram_idx=%s (%.1f MiB for %d cold tok) | CLOCK-1 cache=%d blks/L (%d tok/L, %.1f MiB VRAM)\n",
                 has_vram_idx ? (has_vram_idx_i8 ? "ON-INT8" : "ON-FP16") : "OFF",
                 double(vram_idx_bytes) / (1024.0 * 1024.0),
                 cold_max_tokens,
                 cache_blocks_per_layer,
                 cache_blocks_per_layer * 4,
                 double(vram_cache_bytes) / (1024.0 * 1024.0));
}

void Tier2ColdKvPool::reset_cache(cudaStream_t stream) {
    if (!enabled || cache_blocks_per_layer <= 0 || !d_blk_to_slot) return;
    const size_t cold_blks = static_cast<size_t>(cold_max_tokens) >> 2;
    const size_t cblks     = static_cast<size_t>(cache_blocks_per_layer);
    HF_CUDA_CHECK(cudaMemsetAsync(d_blk_to_slot, 0xFF, 10ULL * cold_blks * sizeof(int32_t), stream));
    HF_CUDA_CHECK(cudaMemsetAsync(d_slot_to_blk, 0xFF, 10ULL * cblks * sizeof(int32_t), stream));
    HF_CUDA_CHECK(cudaMemsetAsync(d_slot_ref,    0,    10ULL * cblks * sizeof(uint8_t), stream));
    HF_CUDA_CHECK(cudaMemsetAsync(d_slot_gen,    0,    10ULL * cblks * sizeof(uint32_t), stream));
    HF_CUDA_CHECK(cudaMemsetAsync(d_clock_hand,  0,    10ULL * sizeof(int32_t), stream));
    HF_CUDA_CHECK(cudaMemsetAsync(d_gen_counter, 0,    10ULL * sizeof(uint32_t), stream));
}

void Tier2ColdKvPool::destroy() {
    if (host_base && owns_mapping) {
        cudaHostUnregister(host_base);
        munmap(host_base, host_bytes);
    }
    host_base = nullptr;
    owns_mapping = false;
    d_k_int8 = nullptr;
    d_v_int8 = nullptr;
    d_k_scale = nullptr;
    d_v_scale = nullptr;
    d_idx_pool = nullptr;
    d_idx_i8 = nullptr;
    d_idx_sc = nullptr;
    has_vram_idx = false;
    has_vram_idx_i8 = false;
    cache_blocks_per_layer = 0;
    d_ring_k = nullptr;
    d_ring_v = nullptr;
    d_ring_ks = nullptr;
    d_ring_vs = nullptr;
    d_cache_k = nullptr;
    d_cache_v = nullptr;
    d_cache_ks = nullptr;
    d_cache_vs = nullptr;
    d_blk_to_slot = nullptr;
    d_slot_to_blk = nullptr;
    d_slot_ref = nullptr;
    d_slot_gen = nullptr;
    d_clock_hand = nullptr;
    d_gen_counter = nullptr;
    d_miss_cb = nullptr;
    d_miss_slot = nullptr;
    d_miss_cnt = nullptr;
    host_bytes = 0;
    vram_token_cap = 0;
    cold_max_tokens = 0;
    used_hugetlb = false;
    enabled = false;
}

} // namespace hf
