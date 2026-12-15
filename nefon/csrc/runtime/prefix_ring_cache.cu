#include "prefix_ring_cache.cuh"
#include "arena_allocator.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace hf {

namespace {

// ============================================================================
// Pure C++20 BLAKE3-128 (exact RFC/spec G-function & 7 rounds, zero external deps!)
// ============================================================================
constexpr uint32_t B3_IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
};

constexpr uint8_t B3_MSG_PERM[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};

inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

inline void b3_g(uint32_t s[16], int a, int b, int c, int d, uint32_t mx, uint32_t my) {
    s[a] = s[a] + s[b] + mx;
    s[d] = rotr32(s[d] ^ s[a], 16);
    s[c] = s[c] + s[d];
    s[b] = rotr32(s[b] ^ s[c], 12);
    s[a] = s[a] + s[b] + my;
    s[d] = rotr32(s[d] ^ s[a], 8);
    s[c] = s[c] + s[d];
    s[b] = rotr32(s[b] ^ s[c], 7);
}

inline void b3_round(uint32_t s[16], const uint32_t m[16]) {
    b3_g(s, 0, 4,  8, 12, m[0],  m[1]);
    b3_g(s, 1, 5,  9, 13, m[2],  m[3]);
    b3_g(s, 2, 6, 10, 14, m[4],  m[5]);
    b3_g(s, 3, 7, 11, 15, m[6],  m[7]);
    b3_g(s, 0, 5, 10, 15, m[8],  m[9]);
    b3_g(s, 1, 6, 11, 12, m[10], m[11]);
    b3_g(s, 2, 7,  8, 13, m[12], m[13]);
    b3_g(s, 3, 4,  9, 14, m[14], m[15]);
}

inline void b3_compress(uint32_t cv[8], const uint32_t block[16], uint64_t counter, uint32_t block_len, uint32_t flags) {
    uint32_t s[16] = {
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        B3_IV[0], B3_IV[1], B3_IV[2], B3_IV[3],
        static_cast<uint32_t>(counter), static_cast<uint32_t>(counter >> 32),
        block_len, flags
    };
    uint32_t m[16];
    std::memcpy(m, block, 64);
    for (int r = 0; r < 7; ++r) {
        b3_round(s, m);
        if (r < 6) {
            uint32_t pm[16];
            for (int i = 0; i < 16; ++i) pm[i] = m[B3_MSG_PERM[i]];
            std::memcpy(m, pm, 64);
        }
    }
    for (int i = 0; i < 8; ++i) cv[i] = s[i] ^ s[i + 8];
}

// ============================================================================
// GPU Pack / Unpack Kernels for 2,048-token QSA KV Chunks (22.5 MiB contiguous)
// Overlaps 100% with PCIe Gen4 DMA (~0.8 ms GPU vs ~0.92 ms PCIe per chunk!)
// ============================================================================
__global__ __launch_bounds__(256)
void prefix_pack_kv_chunk_kernel(
    const int8_t* __restrict__ k_int8,
    const int8_t* __restrict__ v_int8,
    const half* __restrict__ k_scale,
    const half* __restrict__ v_scale,
    const half* __restrict__ idx_pool,
    uint8_t* __restrict__ packed_dst,
    int max_tokens,
    int max_blocks,
    int tok_start
) {
    constexpr int T = PrefixRingCache::BLOCK_TOKENS; // 2048
    constexpr int B = PrefixRingCache::BLOCK_IDX_BLKS; // 512
    const int l = blockIdx.y; // 0..9
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    // 1. K & V int8: per layer T * 512 = 1,048,576 bytes = 65,536 uint4
    constexpr int KV_U4 = (T * 512) / 16;
    const size_t l_kv_stride = static_cast<size_t>(max_tokens) * 512;
    const uint4* src_k = reinterpret_cast<const uint4*>(k_int8 + l * l_kv_stride + static_cast<size_t>(tok_start) * 512);
    const uint4* src_v = reinterpret_cast<const uint4*>(v_int8 + l * l_kv_stride + static_cast<size_t>(tok_start) * 512);
    uint4* dst_k = reinterpret_cast<uint4*>(packed_dst + static_cast<size_t>(l) * T * 512);
    uint4* dst_v = reinterpret_cast<uint4*>(packed_dst + PrefixRingCache::KV_CHUNK_K_BYTES + static_cast<size_t>(l) * T * 512);
    for (int i = tid; i < KV_U4; i += stride) {
        dst_k[i] = src_k[i];
        dst_v[i] = src_v[i];
    }

    // 2. K & V scales: per layer T * 16 halfs = 65,536 bytes = 4,096 uint4
    constexpr int SC_U4 = (T * 16 * 2) / 16;
    const size_t l_sc_stride = static_cast<size_t>(max_tokens) * 16;
    const uint4* src_ks = reinterpret_cast<const uint4*>(k_scale + l * l_sc_stride + static_cast<size_t>(tok_start) * 16);
    const uint4* src_vs = reinterpret_cast<const uint4*>(v_scale + l * l_sc_stride + static_cast<size_t>(tok_start) * 16);
    const size_t sc_base = 2 * PrefixRingCache::KV_CHUNK_K_BYTES;
    uint4* dst_ks = reinterpret_cast<uint4*>(packed_dst + sc_base + static_cast<size_t>(l) * T * 16 * 2);
    uint4* dst_vs = reinterpret_cast<uint4*>(packed_dst + sc_base + PrefixRingCache::KV_CHUNK_SC_BYTES + static_cast<size_t>(l) * T * 16 * 2);
    for (int i = tid; i < SC_U4; i += stride) {
        dst_ks[i] = src_ks[i];
        dst_vs[i] = src_vs[i];
    }

    // 3. Indexer pool: per layer 512 * 128 halfs = 131,072 bytes = 8,192 uint4
    constexpr int IDX_U4 = (B * 128 * 2) / 16;
    const size_t l_idx_stride = static_cast<size_t>(max_blocks) * 128;
    const int blk_start = tok_start >> 2;
    const uint4* src_idx = reinterpret_cast<const uint4*>(idx_pool + l * l_idx_stride + static_cast<size_t>(blk_start) * 128);
    const size_t idx_base = 2 * PrefixRingCache::KV_CHUNK_K_BYTES + 2 * PrefixRingCache::KV_CHUNK_SC_BYTES;
    uint4* dst_idx = reinterpret_cast<uint4*>(packed_dst + idx_base + static_cast<size_t>(l) * B * 128 * 2);
    for (int i = tid; i < IDX_U4; i += stride) {
        dst_idx[i] = src_idx[i];
    }
}

__global__ __launch_bounds__(256)
void prefix_unpack_kv_chunk_kernel(
    const uint8_t* __restrict__ packed_src,
    int8_t* __restrict__ k_int8,
    int8_t* __restrict__ v_int8,
    half* __restrict__ k_scale,
    half* __restrict__ v_scale,
    half* __restrict__ idx_pool,
    int max_tokens,
    int max_blocks,
    int tok_start
) {
    constexpr int T = PrefixRingCache::BLOCK_TOKENS;
    constexpr int B = PrefixRingCache::BLOCK_IDX_BLKS;
    const int l = blockIdx.y; // 0..9
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    constexpr int KV_U4 = (T * 512) / 16;
    const size_t l_kv_stride = static_cast<size_t>(max_tokens) * 512;
    const uint4* src_k = reinterpret_cast<const uint4*>(packed_src + static_cast<size_t>(l) * T * 512);
    const uint4* src_v = reinterpret_cast<const uint4*>(packed_src + PrefixRingCache::KV_CHUNK_K_BYTES + static_cast<size_t>(l) * T * 512);
    uint4* dst_k = reinterpret_cast<uint4*>(k_int8 + l * l_kv_stride + static_cast<size_t>(tok_start) * 512);
    uint4* dst_v = reinterpret_cast<uint4*>(v_int8 + l * l_kv_stride + static_cast<size_t>(tok_start) * 512);
    for (int i = tid; i < KV_U4; i += stride) {
        dst_k[i] = src_k[i];
        dst_v[i] = src_v[i];
    }

    constexpr int SC_U4 = (T * 16 * 2) / 16;
    const size_t l_sc_stride = static_cast<size_t>(max_tokens) * 16;
    const size_t sc_base = 2 * PrefixRingCache::KV_CHUNK_K_BYTES;
    const uint4* src_ks = reinterpret_cast<const uint4*>(packed_src + sc_base + static_cast<size_t>(l) * T * 16 * 2);
    const uint4* src_vs = reinterpret_cast<const uint4*>(packed_src + sc_base + PrefixRingCache::KV_CHUNK_SC_BYTES + static_cast<size_t>(l) * T * 16 * 2);
    uint4* dst_ks = reinterpret_cast<uint4*>(k_scale + l * l_sc_stride + static_cast<size_t>(tok_start) * 16);
    uint4* dst_vs = reinterpret_cast<uint4*>(v_scale + l * l_sc_stride + static_cast<size_t>(tok_start) * 16);
    for (int i = tid; i < SC_U4; i += stride) {
        dst_ks[i] = src_ks[i];
        dst_vs[i] = src_vs[i];
    }

    if (idx_pool != nullptr) {
        constexpr int IDX_U4 = (B * 128 * 2) / 16;
        const size_t l_idx_stride = static_cast<size_t>(max_blocks) * 128;
        const int blk_start = tok_start >> 2;
        const size_t idx_base = 2 * PrefixRingCache::KV_CHUNK_K_BYTES + 2 * PrefixRingCache::KV_CHUNK_SC_BYTES;
        const uint4* src_idx = reinterpret_cast<const uint4*>(packed_src + idx_base + static_cast<size_t>(l) * B * 128 * 2);
        uint4* dst_idx = reinterpret_cast<uint4*>(idx_pool + l * l_idx_stride + static_cast<size_t>(blk_start) * 128);
        for (int i = tid; i < IDX_U4; i += stride) {
            dst_idx[i] = src_idx[i];
        }
    }
}

// ============================================================================
// Tier-2 Cold KV (Host DRAM) <-> packed 22.5 MiB chunk.  K/V/scales are a plain
// host memcpy (zero PCIe); only the 1.25 MiB idx_pool slice crosses the bus when
// the indexer pool lives in VRAM (has_vram_idx).
// ============================================================================
void pack_tier2_chunk_to_host(
    const Tier2ColdKvPool& t2,
    int ctok_start,
    uint8_t* h_dst,
    cudaStream_t stream
) {
    constexpr size_t T = PrefixRingCache::BLOCK_TOKENS; // 2048
    constexpr size_t B = PrefixRingCache::BLOCK_IDX_BLKS; // 512
    const size_t t2_kv_stride = static_cast<size_t>(t2.cold_max_tokens) * 512;
    const size_t t2_sc_stride = static_cast<size_t>(t2.cold_max_tokens) * 16;
    const size_t t2_idx_stride = static_cast<size_t>(t2.cold_max_tokens >> 2) * 128;

    const size_t sc_base  = 2 * PrefixRingCache::KV_CHUNK_K_BYTES;
    const size_t idx_base = sc_base + 2 * PrefixRingCache::KV_CHUNK_SC_BYTES;

    const size_t kv_bytes = align_up(10ULL * t2.cold_max_tokens * 2 * 256 * sizeof(int8_t), 4096);
    const size_t sc_bytes = align_up(10ULL * t2.cold_max_tokens * 2 * 8 * sizeof(half), 4096);
    const uint8_t* hp = static_cast<const uint8_t*>(t2.host_base);
    const int8_t* h_k_int8   = reinterpret_cast<const int8_t*>(hp); hp += kv_bytes;
    const int8_t* h_v_int8   = reinterpret_cast<const int8_t*>(hp); hp += kv_bytes;
    const half*   h_k_scale  = reinterpret_cast<const half*>(hp);   hp += sc_bytes;
    const half*   h_v_scale  = reinterpret_cast<const half*>(hp);   hp += sc_bytes;
    const half*   h_idx_pool = reinterpret_cast<const half*>(hp);

    // Make GPU writes to Tier-2 mapped memory / d_idx_pool visible before the CPU copies.
    HF_CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int l = 0; l < 10; ++l) {
        std::memcpy(h_dst + static_cast<size_t>(l) * T * 512,
                    h_k_int8 + l * t2_kv_stride + static_cast<size_t>(ctok_start) * 512,
                    T * 512);
        std::memcpy(h_dst + PrefixRingCache::KV_CHUNK_K_BYTES + static_cast<size_t>(l) * T * 512,
                    h_v_int8 + l * t2_kv_stride + static_cast<size_t>(ctok_start) * 512,
                    T * 512);
        std::memcpy(h_dst + sc_base + static_cast<size_t>(l) * T * 16 * 2,
                    h_k_scale + l * t2_sc_stride + static_cast<size_t>(ctok_start) * 16,
                    T * 16 * 2);
        std::memcpy(h_dst + sc_base + PrefixRingCache::KV_CHUNK_SC_BYTES + static_cast<size_t>(l) * T * 16 * 2,
                    h_v_scale + l * t2_sc_stride + static_cast<size_t>(ctok_start) * 16,
                    T * 16 * 2);
    }

    const int cblk_start = ctok_start >> 2;
    if (t2.has_vram_idx && t2.has_vram_idx_i8 && t2.d_idx_i8 != nullptr && t2.d_idx_sc != nullptr) {
        const size_t t2_sc_blk_stride = static_cast<size_t>(t2.cold_max_tokens >> 2);
        std::vector<int8_t> tmp_i8(10ULL * B * 128);
        std::vector<half>   tmp_sc(10ULL * B);
        for (int l = 0; l < 10; ++l) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                tmp_i8.data() + static_cast<size_t>(l) * B * 128,
                t2.d_idx_i8 + l * t2_idx_stride + static_cast<size_t>(cblk_start) * 128,
                B * 128, cudaMemcpyDeviceToHost, stream));
            HF_CUDA_CHECK(cudaMemcpyAsync(
                tmp_sc.data() + static_cast<size_t>(l) * B,
                t2.d_idx_sc + l * t2_sc_blk_stride + static_cast<size_t>(cblk_start),
                B * sizeof(half), cudaMemcpyDeviceToHost, stream));
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        half* dst_idx = reinterpret_cast<half*>(h_dst + idx_base);
        for (int l = 0; l < 10; ++l) {
            for (size_t b = 0; b < B; ++b) {
                const float sc = __half2float(tmp_sc[static_cast<size_t>(l) * B + b]);
                const int8_t* src_row = tmp_i8.data() + (static_cast<size_t>(l) * B + b) * 128;
                half* dst_row = dst_idx + (static_cast<size_t>(l) * B + b) * 128;
                for (int d = 0; d < 128; ++d) dst_row[d] = __float2half(float(src_row[d]) * sc);
            }
        }
    } else if (t2.has_vram_idx) {
        for (int l = 0; l < 10; ++l) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                h_dst + idx_base + static_cast<size_t>(l) * B * 128 * 2,
                t2.d_idx_pool + l * t2_idx_stride + static_cast<size_t>(cblk_start) * 128,
                B * 128 * 2, cudaMemcpyDeviceToHost, stream));
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        for (int l = 0; l < 10; ++l) {
            std::memcpy(h_dst + idx_base + static_cast<size_t>(l) * B * 128 * 2,
                        h_idx_pool + l * t2_idx_stride + static_cast<size_t>(cblk_start) * 128,
                        B * 128 * 2);
        }
    }
}

void unpack_host_chunk_to_tier2(
    const uint8_t* h_src,
    Tier2ColdKvPool& t2,
    int ctok_start,
    cudaStream_t stream_dma
) {
    constexpr size_t T = PrefixRingCache::BLOCK_TOKENS;
    constexpr size_t B = PrefixRingCache::BLOCK_IDX_BLKS;
    const size_t t2_kv_stride = static_cast<size_t>(t2.cold_max_tokens) * 512;
    const size_t t2_sc_stride = static_cast<size_t>(t2.cold_max_tokens) * 16;
    const size_t t2_idx_stride = static_cast<size_t>(t2.cold_max_tokens >> 2) * 128;

    const size_t sc_base  = 2 * PrefixRingCache::KV_CHUNK_K_BYTES;
    const size_t idx_base = sc_base + 2 * PrefixRingCache::KV_CHUNK_SC_BYTES;

    const size_t kv_bytes = align_up(10ULL * t2.cold_max_tokens * 2 * 256 * sizeof(int8_t), 4096);
    const size_t sc_bytes = align_up(10ULL * t2.cold_max_tokens * 2 * 8 * sizeof(half), 4096);
    uint8_t* hp = static_cast<uint8_t*>(t2.host_base);
    int8_t* h_k_int8   = reinterpret_cast<int8_t*>(hp); hp += kv_bytes;
    int8_t* h_v_int8   = reinterpret_cast<int8_t*>(hp); hp += kv_bytes;
    half*   h_k_scale  = reinterpret_cast<half*>(hp);   hp += sc_bytes;
    half*   h_v_scale  = reinterpret_cast<half*>(hp);   hp += sc_bytes;
    half*   h_idx_pool = reinterpret_cast<half*>(hp);

    for (int l = 0; l < 10; ++l) {
        std::memcpy(h_k_int8 + l * t2_kv_stride + static_cast<size_t>(ctok_start) * 512,
                    h_src + static_cast<size_t>(l) * T * 512,
                    T * 512);
        std::memcpy(h_v_int8 + l * t2_kv_stride + static_cast<size_t>(ctok_start) * 512,
                    h_src + PrefixRingCache::KV_CHUNK_K_BYTES + static_cast<size_t>(l) * T * 512,
                    T * 512);
        std::memcpy(h_k_scale + l * t2_sc_stride + static_cast<size_t>(ctok_start) * 16,
                    h_src + sc_base + static_cast<size_t>(l) * T * 16 * 2,
                    T * 16 * 2);
        std::memcpy(h_v_scale + l * t2_sc_stride + static_cast<size_t>(ctok_start) * 16,
                    h_src + sc_base + PrefixRingCache::KV_CHUNK_SC_BYTES + static_cast<size_t>(l) * T * 16 * 2,
                    T * 16 * 2);
    }

    const int cblk_start = ctok_start >> 2;
    if (t2.has_vram_idx && t2.has_vram_idx_i8 && t2.d_idx_i8 != nullptr && t2.d_idx_sc != nullptr) {
        const size_t t2_sc_blk_stride = static_cast<size_t>(t2.cold_max_tokens >> 2);
        std::vector<int8_t> tmp_i8(10ULL * B * 128);
        std::vector<half>   tmp_sc(10ULL * B);
        const half* src_idx = reinterpret_cast<const half*>(h_src + idx_base);
        for (int l = 0; l < 10; ++l) {
            for (size_t b = 0; b < B; ++b) {
                const half* src_row = src_idx + (static_cast<size_t>(l) * B + b) * 128;
                float mx = 0.0f;
                for (int d = 0; d < 128; ++d) {
                    float a = std::fabs(__half2float(src_row[d]));
                    if (a > mx) mx = a;
                }
                const float sc = (mx > 1e-8f) ? (mx / 127.0f) : 1.0f;
                const float inv_sc = 1.0f / sc;
                tmp_sc[static_cast<size_t>(l) * B + b] = __float2half(sc);
                int8_t* dst_row = tmp_i8.data() + (static_cast<size_t>(l) * B + b) * 128;
                for (int d = 0; d < 128; ++d) {
                    float q = std::nearbyint(__half2float(src_row[d]) * inv_sc);
                    if (q > 127.0f) q = 127.0f;
                    if (q < -127.0f) q = -127.0f;
                    dst_row[d] = static_cast<int8_t>(q);
                }
            }
        }
        for (int l = 0; l < 10; ++l) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                t2.d_idx_i8 + l * t2_idx_stride + static_cast<size_t>(cblk_start) * 128,
                tmp_i8.data() + static_cast<size_t>(l) * B * 128,
                B * 128, cudaMemcpyHostToDevice, stream_dma));
            HF_CUDA_CHECK(cudaMemcpyAsync(
                t2.d_idx_sc + l * t2_sc_blk_stride + static_cast<size_t>(cblk_start),
                tmp_sc.data() + static_cast<size_t>(l) * B,
                B * sizeof(half), cudaMemcpyHostToDevice, stream_dma));
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_dma));
    } else if (t2.has_vram_idx) {
        for (int l = 0; l < 10; ++l) {
            HF_CUDA_CHECK(cudaMemcpyAsync(
                t2.d_idx_pool + l * t2_idx_stride + static_cast<size_t>(cblk_start) * 128,
                h_src + idx_base + static_cast<size_t>(l) * B * 128 * 2,
                B * 128 * 2, cudaMemcpyHostToDevice, stream_dma));
        }
    } else {
        for (int l = 0; l < 10; ++l) {
            std::memcpy(h_idx_pool + l * t2_idx_stride + static_cast<size_t>(cblk_start) * 128,
                        h_src + idx_base + static_cast<size_t>(l) * B * 128 * 2,
                        B * 128 * 2);
        }
    }
}

__global__ __launch_bounds__(256)
void prefix_pack_kvarn_chunk_kernel(
    const uint8_t* __restrict__ kvarn_tiles,
    const half* __restrict__ k_sink,
    const half* __restrict__ v_sink,
    const half* __restrict__ idx_pool,
    uint8_t* __restrict__ packed_dst,
    int kvarn_num_tiles,
    int kvarn_tile_bytes,
    int max_blocks,
    int tok_start
) {
    constexpr int TILES_CHUNK = PrefixRingCache::BLOCK_TOKENS / 128; // 16
    constexpr int B = PrefixRingCache::BLOCK_IDX_BLKS;               // 512
    const int l = blockIdx.y; // 0..9
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    // 1. KVarN tiles: 16 tiles * 2 KV heads * kvarn_tile_bytes per layer (<= 10.7 MiB total)
    const size_t layer_chunk_bytes = static_cast<size_t>(TILES_CHUNK) * 2ULL * kvarn_tile_bytes;
    const size_t tile_u4 = layer_chunk_bytes / 16;
    const size_t l_tile_stride = static_cast<size_t>(kvarn_num_tiles) * 2ULL * kvarn_tile_bytes;
    const int tile_start = tok_start >> 7;
    const uint4* src_t = reinterpret_cast<const uint4*>(
        kvarn_tiles + l * l_tile_stride + static_cast<size_t>(tile_start) * 2ULL * kvarn_tile_bytes);
    uint4* dst_t = reinterpret_cast<uint4*>(packed_dst + static_cast<size_t>(l) * layer_chunk_bytes);
    for (size_t i = tid; i < tile_u4; i += stride) {
        dst_t[i] = src_t[i];
    }

    // 2. Indexer pool at fixed 16 MiB offset: 512 * 128 halfs = 131,072 B per layer (1.25 MiB total)
    constexpr size_t IDX_BASE = 16ULL << 20;
    constexpr int IDX_U4 = (B * 128 * 2) / 16;
    const size_t l_idx_stride = static_cast<size_t>(max_blocks) * 128;
    const int blk_start = tok_start >> 2;
    const uint4* src_idx = reinterpret_cast<const uint4*>(idx_pool + l * l_idx_stride + static_cast<size_t>(blk_start) * 128);
    uint4* dst_idx = reinterpret_cast<uint4*>(packed_dst + IDX_BASE + static_cast<size_t>(l) * B * 128 * 2);
    for (int i = tid; i < IDX_U4; i += stride) {
        dst_idx[i] = src_idx[i];
    }

    // 3. Rotated FP16 sink tile 0 (only when tok_start == 0) at fixed 18 MiB offset (2.5 MiB total)
    if (tok_start == 0) {
        constexpr size_t SINK_BASE = 18ULL << 20;
        constexpr size_t SINK_LAYER_BYTES = 128ULL * 2ULL * 256ULL * sizeof(half); // 131,072 B
        constexpr size_t SINK_U4 = SINK_LAYER_BYTES / 16;
        const uint4* src_ks = reinterpret_cast<const uint4*>(k_sink + l * (128ULL * 2ULL * 256ULL));
        const uint4* src_vs = reinterpret_cast<const uint4*>(v_sink + l * (128ULL * 2ULL * 256ULL));
        uint4* dst_ks = reinterpret_cast<uint4*>(packed_dst + SINK_BASE + static_cast<size_t>(l) * SINK_LAYER_BYTES);
        uint4* dst_vs = reinterpret_cast<uint4*>(packed_dst + SINK_BASE + 10ULL * SINK_LAYER_BYTES + static_cast<size_t>(l) * SINK_LAYER_BYTES);
        for (size_t i = tid; i < SINK_U4; i += stride) {
            dst_ks[i] = src_ks[i];
            dst_vs[i] = src_vs[i];
        }
    }
}

__global__ __launch_bounds__(256)
void prefix_unpack_kvarn_chunk_kernel(
    const uint8_t* __restrict__ packed_src,
    uint8_t* __restrict__ kvarn_tiles,
    half* __restrict__ k_sink,
    half* __restrict__ v_sink,
    half* __restrict__ idx_pool,
    int kvarn_num_tiles,
    int kvarn_tile_bytes,
    int max_blocks,
    int tok_start
) {
    constexpr int TILES_CHUNK = PrefixRingCache::BLOCK_TOKENS / 128; // 16
    constexpr int B = PrefixRingCache::BLOCK_IDX_BLKS;               // 512
    const int l = blockIdx.y; // 0..9
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    const size_t layer_chunk_bytes = static_cast<size_t>(TILES_CHUNK) * 2ULL * kvarn_tile_bytes;
    const size_t tile_u4 = layer_chunk_bytes / 16;
    const size_t l_tile_stride = static_cast<size_t>(kvarn_num_tiles) * 2ULL * kvarn_tile_bytes;
    const int tile_start = tok_start >> 7;
    const uint4* src_t = reinterpret_cast<const uint4*>(packed_src + static_cast<size_t>(l) * layer_chunk_bytes);
    uint4* dst_t = reinterpret_cast<uint4*>(
        kvarn_tiles + l * l_tile_stride + static_cast<size_t>(tile_start) * 2ULL * kvarn_tile_bytes);
    for (size_t i = tid; i < tile_u4; i += stride) {
        dst_t[i] = src_t[i];
    }

    constexpr size_t IDX_BASE = 16ULL << 20;
    constexpr int IDX_U4 = (B * 128 * 2) / 16;
    const size_t l_idx_stride = static_cast<size_t>(max_blocks) * 128;
    const int blk_start = tok_start >> 2;
    const uint4* src_idx = reinterpret_cast<const uint4*>(packed_src + IDX_BASE + static_cast<size_t>(l) * B * 128 * 2);
    uint4* dst_idx = reinterpret_cast<uint4*>(idx_pool + l * l_idx_stride + static_cast<size_t>(blk_start) * 128);
    for (int i = tid; i < IDX_U4; i += stride) {
        dst_idx[i] = src_idx[i];
    }

    if (tok_start == 0) {
        constexpr size_t SINK_BASE = 18ULL << 20;
        constexpr size_t SINK_LAYER_BYTES = 128ULL * 2ULL * 256ULL * sizeof(half);
        constexpr size_t SINK_U4 = SINK_LAYER_BYTES / 16;
        const uint4* src_ks = reinterpret_cast<const uint4*>(packed_src + SINK_BASE + static_cast<size_t>(l) * SINK_LAYER_BYTES);
        const uint4* src_vs = reinterpret_cast<const uint4*>(packed_src + SINK_BASE + 10ULL * SINK_LAYER_BYTES + static_cast<size_t>(l) * SINK_LAYER_BYTES);
        uint4* dst_ks = reinterpret_cast<uint4*>(k_sink + l * (128ULL * 2ULL * 256ULL));
        uint4* dst_vs = reinterpret_cast<uint4*>(v_sink + l * (128ULL * 2ULL * 256ULL));
        for (size_t i = tid; i < SINK_U4; i += stride) {
            dst_ks[i] = src_ks[i];
            dst_vs[i] = src_vs[i];
        }
    }
}

} // namespace

void kv_chunk_pack(const QsaPagedKvCache& kv, int tok_start, uint8_t* d_dst, cudaStream_t stream) {
    const int max_blocks = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    if (kv.kvarn_mode != kvarn::KVarNMode::OFF) {
        prefix_pack_kvarn_chunk_kernel<<<dim3(64, 10), 256, 0, stream>>>(
            kv.kvarn_tiles, kv.k_kvarn_sink, kv.v_kvarn_sink, kv.idx_pool, d_dst,
            kv.kvarn_num_tiles, kv.kvarn_tile_bytes, max_blocks, tok_start);
        return;
    }
    prefix_pack_kv_chunk_kernel<<<dim3(64, 10), 256, 0, stream>>>(
        kv.k_int8, kv.v_int8, kv.k_scale, kv.v_scale, kv.idx_pool, d_dst,
        kv.max_tokens, max_blocks, tok_start);
}

void kv_chunk_unpack(QsaPagedKvCache& kv, int tok_start, const uint8_t* d_src, cudaStream_t stream) {
    const int max_blocks = kv.num_pages * QsaPagedKvCache::BLOCKS_PAGE;
    if (kv.kvarn_mode != kvarn::KVarNMode::OFF) {
        prefix_unpack_kvarn_chunk_kernel<<<dim3(64, 10), 256, 0, stream>>>(
            d_src, kv.kvarn_tiles, kv.k_kvarn_sink, kv.v_kvarn_sink, kv.idx_pool,
            kv.kvarn_num_tiles, kv.kvarn_tile_bytes, max_blocks, tok_start);
        return;
    }
    prefix_unpack_kv_chunk_kernel<<<dim3(64, 10), 256, 0, stream>>>(
        d_src, kv.k_int8, kv.v_int8, kv.k_scale, kv.v_scale, kv.idx_pool,
        kv.max_tokens, max_blocks, tok_start);
}

Hash128 blake3_128_chain(const Hash128& parent, const int64_t* tokens, int count) {
    uint32_t cv[8];
    std::memcpy(cv, B3_IV, sizeof(cv));

    // Block 0: inject 16-byte parent hash + count + first 10 int32-low/high words
    uint32_t blk[16] = {};
    blk[0] = static_cast<uint32_t>(parent.hi);
    blk[1] = static_cast<uint32_t>(parent.hi >> 32);
    blk[2] = static_cast<uint32_t>(parent.lo);
    blk[3] = static_cast<uint32_t>(parent.lo >> 32);
    blk[4] = static_cast<uint32_t>(count);
    b3_compress(cv, blk, 0, 64, 1u); // CHUNK_START

    uint64_t ctr = 1;
    int idx = 0;
    while (idx < count) {
        std::memset(blk, 0, sizeof(blk));
        int take = std::min(8, count - idx); // 8 x int64 = 64 bytes
        std::memcpy(blk, tokens + idx, static_cast<size_t>(take) * sizeof(int64_t));
        uint32_t flags = (idx + take >= count) ? (2u | 8u) : 0u; // CHUNK_END | ROOT on last block
        b3_compress(cv, blk, ctr++, static_cast<uint32_t>(take * 8), flags);
        idx += take;
    }

    Hash128 out;
    out.hi = (static_cast<uint64_t>(cv[1]) << 32) | cv[0];
    out.lo = (static_cast<uint64_t>(cv[3]) << 32) | cv[2];
    return out;
}

Hash128 PrefixRingCache::chain_hash(const int64_t* tokens, int n_blocks) {
    Hash128 h{};
    for (int b = 0; b < n_blocks; ++b) {
        h = blake3_128_chain(h, tokens + static_cast<size_t>(b) * BLOCK_TOKENS, BLOCK_TOKENS);
    }
    return h;
}

void PrefixRingCache::pack_exact_mask_512(const uint8_t* bytes_512, uint64_t out_mask[8]) {
    if (!bytes_512) {
        for (int w = 0; w < 8; ++w) out_mask[w] = ~0ULL;
        return;
    }
    for (int w = 0; w < 8; ++w) {
        uint64_t word = 0;
        const uint8_t* p = bytes_512 + w * 64;
        for (int b = 0; b < 64; ++b) {
            if (p[b] != 0) word |= (1ULL << b);
        }
        out_mask[w] = word;
    }
}

void PrefixRingCache::unpack_exact_mask_512(const uint64_t in_mask[8], uint8_t* out_bytes_512) {
    for (int w = 0; w < 8; ++w) {
        uint64_t word = in_mask[w];
        uint8_t* p = out_bytes_512 + w * 64;
        for (int b = 0; b < 64; ++b) {
            p[b] = static_cast<uint8_t>((word >> b) & 1ULL);
        }
    }
}

bool PrefixRingCache::kv_slot_live(const ImprintEntry& e) const {
    return e.kv_slot >= 0 && e.kv_slot < num_kv_slots_ && kv_slot_gen_[e.kv_slot] == e.kv_gen;
}

bool PrefixRingCache::state_slot_live(const ImprintEntry& e) const {
    return e.state_slot >= 0 && e.state_slot < num_state_slots_ && state_slot_gen_[e.state_slot] == e.state_gen;
}

void PrefixRingCache::init(void* hugepage_base, size_t total_bytes, int kv_pct) {
    clear(/*clear_disk=*/false);
    if (!hugepage_base || total_bytes < KV_CHUNK_BYTES + STATE_TOTAL_BYTES) {
        enabled_ = false;
        return;
    }

    // Default kv_pct == 67 preserves the exact 2/3 KV : 1/3 state split.
    // Higher kv_pct (e.g. 85) dedicates more pinned DRAM to KV chunks for 200K+ multi-user workloads.
    const size_t kv_budget = (kv_pct == 67)
        ? ((total_bytes * 2) / 3)
        : ((total_bytes * static_cast<size_t>(std::clamp(kv_pct, 50, 92))) / 100);
    const size_t state_budget = total_bytes - kv_budget;

    num_kv_slots_    = static_cast<int>(kv_budget / KV_CHUNK_BYTES);
    num_state_slots_ = static_cast<int>(state_budget / STATE_TOTAL_BYTES);
    kv_pool_base_    = static_cast<uint8_t*>(hugepage_base);
    state_pool_base_ = kv_pool_base_ + static_cast<size_t>(num_kv_slots_) * KV_CHUNK_BYTES;

    kv_slot_gen_.assign(num_kv_slots_, 0);
    kv_slot_owner_.assign(num_kv_slots_, Hash128{});
    kv_slot_epoch_.assign(num_kv_slots_, 0);
    kv_slot_hits_.assign(num_kv_slots_, 0);
    kv_slot_pinned_.assign(num_kv_slots_, 0);
    kv_slot_has_exact_mask_.assign(num_kv_slots_, 0);
    kv_slot_exact_mask_.assign(static_cast<size_t>(num_kv_slots_) * 8, ~0ULL);

    state_slot_gen_.assign(num_state_slots_, 0);
    state_slot_owner_.assign(num_state_slots_, Hash128{});
    state_slot_epoch_.assign(num_state_slots_, 0);
    state_slot_hits_.assign(num_state_slots_, 0);
    state_slot_pinned_.assign(num_state_slots_, 0);

    gen_counter_ = 1;
    access_epoch_ = 1;
    enabled_ = (num_kv_slots_ > 0 && num_state_slots_ > 0);

    std::fprintf(stderr,
                 "[PrefixRing] Initialized %.2f GiB HugePage ring (kv_pct=%d%%): %d KV chunks (%.2fM tok) + %d recurrent imprints\n",
                 double(total_bytes) / double(1ULL << 30), kv_pct,
                 num_kv_slots_, double(num_kv_slots_ * BLOCK_TOKENS) / 1e6, num_state_slots_);
}

bool PrefixRingCache::init_disk_spill(const std::string& spill_dir, size_t max_bytes, uint32_t kv_layout_tag) {
    if (!enabled_ || spill_dir.empty()) return false;
    return spill_.init(spill_dir, max_bytes, KV_CHUNK_BYTES, STATE_TOTAL_BYTES, kv_layout_tag);
}

void PrefixRingCache::spill_all_live_to_disk() {
    if (!enabled_ || !spill_.enabled()) return;
    int queued = 0;
    for (int i = 0; i < num_kv_slots_; ++i) {
        if (kv_slot_gen_[i] == 0) continue;
        if (kv_slot_hits_[i] == 0 && !kv_slot_pinned_[i]) continue;
        const Hash128 owner = kv_slot_owner_[i];
        if (spill_.has_kv(owner)) continue;
        spill_kv_slot_if_protected(i);
        if (++queued >= 4) {
            spill_.flush();
            queued = 0;
        }
    }
    for (int i = 0; i < num_state_slots_; ++i) {
        if (state_slot_gen_[i] == 0) continue;
        const Hash128 owner = state_slot_owner_[i];
        auto it = entries_.find(owner);
        if (it == entries_.end()) continue;
        const ImprintEntry& se = it->second;
        if (state_slot_hits_[i] == 0 && !state_slot_pinned_[i] && se.prefix_len < 4 * BLOCK_TOKENS) continue;
        // Also persist live ancestor KV chunks of this state leaf (even if hits == 0),
        // so a single-turn cold session survives graceful restart with an intact chain.
        Hash128 cur = owner;
        const int max_hops = std::max(1, se.prefix_len / BLOCK_TOKENS);
        for (int hop = 0; hop < max_hops && !cur.is_zero(); ++hop) {
            auto cit = entries_.find(cur);
            if (cit == entries_.end()) break;
            const ImprintEntry& ce = cit->second;
            if (kv_slot_live(ce) && !spill_.has_kv(cur)) {
                PrefixDiskSpill::KvDiskMeta km{};
                km.parent_hash = ce.parent_hash;
                km.prefix_tokens = ce.prefix_len;
                km.has_exact_mask = (kv_slot_has_exact_mask_[ce.kv_slot] != 0);
                std::memcpy(km.exact_mask, &kv_slot_exact_mask_[static_cast<size_t>(ce.kv_slot) * 8], sizeof(km.exact_mask));
                const uint8_t* payload = kv_pool_base_ + static_cast<size_t>(ce.kv_slot) * KV_CHUNK_BYTES;
                spill_.enqueue_kv(cur, km, payload, KV_CHUNK_BYTES);
                if (++queued >= 4) {
                    spill_.flush();
                    queued = 0;
                }
            }
            cur = ce.parent_hash;
        }
        if (!spill_.has_state(owner)) {
            spill_state_slot_if_protected(i);
            if (++queued >= 4) {
                spill_.flush();
                queued = 0;
            }
        }
    }
    spill_.flush();
}

void PrefixRingCache::flush_disk_spill() {
    spill_.flush();
}

void PrefixRingCache::clear(bool clear_disk) {
    entries_.clear();
    std::fill(kv_slot_gen_.begin(), kv_slot_gen_.end(), 0);
    std::fill(kv_slot_owner_.begin(), kv_slot_owner_.end(), Hash128{});
    std::fill(kv_slot_epoch_.begin(), kv_slot_epoch_.end(), 0);
    std::fill(kv_slot_hits_.begin(), kv_slot_hits_.end(), 0);
    std::fill(kv_slot_pinned_.begin(), kv_slot_pinned_.end(), 0);
    std::fill(kv_slot_has_exact_mask_.begin(), kv_slot_has_exact_mask_.end(), 0);
    std::fill(kv_slot_exact_mask_.begin(), kv_slot_exact_mask_.end(), ~0ULL);

    std::fill(state_slot_gen_.begin(), state_slot_gen_.end(), 0);
    std::fill(state_slot_owner_.begin(), state_slot_owner_.end(), Hash128{});
    std::fill(state_slot_epoch_.begin(), state_slot_epoch_.end(), 0);
    std::fill(state_slot_hits_.begin(), state_slot_hits_.end(), 0);
    std::fill(state_slot_pinned_.begin(), state_slot_pinned_.end(), 0);

    gen_counter_ = 1;
    access_epoch_ = 1;
    if (clear_disk) spill_.clear();
}

int PrefixRingCache::live_kv_slots() const {
    int n = 0;
    for (uint64_t g : kv_slot_gen_) if (g != 0) ++n;
    return n;
}

int PrefixRingCache::live_state_slots() const {
    int n = 0;
    for (uint64_t g : state_slot_gen_) if (g != 0) ++n;
    return n;
}

int PrefixRingCache::pinned_kv_slots() const {
    int n = 0;
    for (int i = 0; i < num_kv_slots_; ++i) if (kv_slot_gen_[i] != 0 && kv_slot_pinned_[i]) ++n;
    return n;
}

int PrefixRingCache::pinned_state_slots() const {
    int n = 0;
    for (int i = 0; i < num_state_slots_; ++i) if (state_slot_gen_[i] != 0 && state_slot_pinned_[i]) ++n;
    return n;
}

void PrefixRingCache::pin_boundary(const Hash128& boundary_hash) {
    if (!enabled_) return;
    auto it = entries_.find(boundary_hash);
    if (it == entries_.end()) return;
    const ImprintEntry& e = it->second;
    const int max_pin_kv = std::max(1, num_kv_slots_ / 5);       // <= 20% of KV pool
    const int max_pin_st = std::max(1, num_state_slots_ / 4);    // <= 25% of state pool
    if (kv_slot_live(e) && !kv_slot_pinned_[e.kv_slot] && pinned_kv_slots() < max_pin_kv) {
        kv_slot_pinned_[e.kv_slot] = 1;
    }
    if (state_slot_live(e) && !state_slot_pinned_[e.state_slot] && pinned_state_slots() < max_pin_st) {
        state_slot_pinned_[e.state_slot] = 1;
    }
}

void PrefixRingCache::spill_kv_slot_if_protected(int slot) const {
    if (!spill_.enabled() || slot < 0 || slot >= num_kv_slots_ || kv_slot_gen_[slot] == 0) return;
    // Spill protected (re-used) or pinned chunks to L3 NVMe; drop one-shot probation scans
    if (kv_slot_hits_[slot] == 0 && !kv_slot_pinned_[slot]) return;
    const Hash128 owner = kv_slot_owner_[slot];
    auto it = entries_.find(owner);
    if (it == entries_.end()) return;
    const ImprintEntry& e = it->second;
    PrefixDiskSpill::KvDiskMeta meta{};
    meta.parent_hash = e.parent_hash;
    meta.prefix_tokens = e.prefix_len;
    meta.has_exact_mask = (kv_slot_has_exact_mask_[slot] != 0);
    std::memcpy(meta.exact_mask, &kv_slot_exact_mask_[static_cast<size_t>(slot) * 8], sizeof(meta.exact_mask));
    const uint8_t* payload = kv_pool_base_ + static_cast<size_t>(slot) * KV_CHUNK_BYTES;
    spill_.enqueue_kv(owner, meta, payload, KV_CHUNK_BYTES);
}

void PrefixRingCache::spill_state_slot_if_protected(int slot) const {
    if (!spill_.enabled() || slot < 0 || slot >= num_state_slots_ || state_slot_gen_[slot] == 0) return;
    // Always spill protected/pinned states, and also spill deep multi-turn leaves (>= 8K) so cold users survive eviction
    const Hash128 owner = state_slot_owner_[slot];
    auto it = entries_.find(owner);
    if (it == entries_.end()) return;
    const ImprintEntry& e = it->second;
    if (state_slot_hits_[slot] == 0 && !state_slot_pinned_[slot] && e.prefix_len < 4 * BLOCK_TOKENS) return;
    PrefixDiskSpill::StateDiskMeta meta{};
    meta.parent_hash = e.parent_hash;
    meta.prefix_tokens = e.prefix_len;
    meta.comp_start = e.comp_start;
    meta.comp_end = e.comp_end;
    meta.n_tiles = std::min(e.n_tiles, PrefixDiskSpill::MAX_HDR_TILES);
    std::memcpy(meta.tiles, e.tiles, static_cast<size_t>(meta.n_tiles) * sizeof(int));
    meta.ple_last_ids[0] = e.ple_last_ids[0];
    meta.ple_last_ids[1] = e.ple_last_ids[1];
    meta.kv_has_exact_mask = e.kv_has_exact_mask;
    const uint8_t* payload = state_pool_base_ + static_cast<size_t>(slot) * STATE_TOTAL_BYTES;
    spill_.enqueue_state(owner, meta, payload, STATE_TOTAL_BYTES);
}

int PrefixRingCache::alloc_kv_slot_locked(const Hash128* skip_hashes, size_t skip_count) const {
    // 1. First free slot
    for (int i = 0; i < num_kv_slots_; ++i) {
        if (kv_slot_gen_[i] == 0) return i;
    }

    auto is_skipped = [&](int i) -> bool {
        if (!skip_hashes || skip_count == 0) return false;
        const Hash128& o = kv_slot_owner_[i];
        for (size_t k = 0; k < skip_count; ++k) {
            if (skip_hashes[k] == o) return true;
        }
        return false;
    };

    // 2. Scan-resistant 2Q LRU: never self-evict chunks captured during the current request
    //    (epoch >= capture_guard_epoch_). If >20% of pool is un-reused probation from PRIOR
    //    requests (hits == 0), evict oldest prior probation first; otherwise evict oldest
    //    unpinned slot (spilling protected entries to L3 NVMe).
    const uint64_t guard_ep = capture_guard_epoch_;
    int prob_count = 0;
    int best_prob = -1;
    uint64_t best_prob_ep = UINT64_MAX;
    int best_unpinned = -1;
    uint64_t best_unpinned_ep = UINT64_MAX;
    int best_any = -1;
    uint64_t best_any_ep = UINT64_MAX;

    for (int i = 0; i < num_kv_slots_; ++i) {
        if (is_skipped(i)) continue;
        const uint64_t ep = kv_slot_epoch_[i];
        if (ep < best_any_ep) {
            best_any_ep = ep;
            best_any = i;
        }
        const bool in_current_capture = (guard_ep != 0 && ep >= guard_ep);
        if (!kv_slot_pinned_[i] && !in_current_capture) {
            if (ep < best_unpinned_ep) {
                best_unpinned_ep = ep;
                best_unpinned = i;
            }
            if (kv_slot_hits_[i] == 0) {
                ++prob_count;
                if (ep < best_prob_ep) {
                    best_prob_ep = ep;
                    best_prob = i;
                }
            }
        }
    }

    const int prob_threshold = std::max(1, num_kv_slots_ / 5);
    int victim = -1;
    if (best_prob >= 0 && prob_count > prob_threshold) {
        victim = best_prob;
    } else if (best_unpinned >= 0) {
        victim = best_unpinned;
    } else {
        victim = best_any;
    }
    if (victim < 0) return -1;

    spill_kv_slot_if_protected(victim);
    return victim;
}

int PrefixRingCache::alloc_state_slot_locked(const Hash128& preferred_parent, bool supersede_parent) const {
    // Leaf supersede: when growing a single branch, reuse the parent's unpinned intermediate
    // state slot (keeping its KV chunk alive as a KV-only link) unless parent is a 32K anchor.
    if (supersede_parent && !preferred_parent.is_zero()) {
        auto pit = entries_.find(preferred_parent);
        if (pit != entries_.end()) {
            const ImprintEntry& pe = pit->second;
            constexpr int SPARSE_ANCHOR_TOKENS = 16 * BLOCK_TOKENS; // 32,768
            if (state_slot_live(pe) &&
                !state_slot_pinned_[pe.state_slot] &&
                pe.prefix_len > 0 &&
                (pe.prefix_len % SPARSE_ANCHOR_TOKENS) != 0) {
                return pe.state_slot;
            }
        }
    }

    // 1. First free slot
    for (int i = 0; i < num_state_slots_; ++i) {
        if (state_slot_gen_[i] == 0) return i;
    }

    // 2. 2Q LRU over unpinned state slots (skip slots from the active capture session)
    const uint64_t guard_ep = capture_guard_epoch_;
    int prob_count = 0;
    int best_prob = -1;
    uint64_t best_prob_ep = UINT64_MAX;
    int best_unpinned = -1;
    uint64_t best_unpinned_ep = UINT64_MAX;
    int best_any = 0;
    uint64_t best_any_ep = UINT64_MAX;

    for (int i = 0; i < num_state_slots_; ++i) {
        const uint64_t ep = state_slot_epoch_[i];
        if (ep < best_any_ep) {
            best_any_ep = ep;
            best_any = i;
        }
        const bool in_current_capture = (guard_ep != 0 && ep >= guard_ep);
        if (!state_slot_pinned_[i] && !in_current_capture) {
            if (ep < best_unpinned_ep) {
                best_unpinned_ep = ep;
                best_unpinned = i;
            }
            if (state_slot_hits_[i] == 0) {
                ++prob_count;
                if (ep < best_prob_ep) {
                    best_prob_ep = ep;
                    best_prob = i;
                }
            }
        }
    }

    const int prob_threshold = std::max(1, num_state_slots_ / 5);
    int victim = -1;
    if (best_prob >= 0 && prob_count > prob_threshold) {
        victim = best_prob;
    } else if (best_unpinned >= 0) {
        victim = best_unpinned;
    } else {
        victim = best_any;
    }

    spill_state_slot_if_protected(victim);
    return victim;
}

int PrefixRingCache::lookup_longest_prefix(const int64_t* tokens, int total_len, Hash128& out_hash,
                                           int pinned_prefix, Hash128 tenant_salt) const {
    if (!enabled_ || total_len <= BLOCK_TOKENS) return 0;

    Hash128 h{};
    int best_len = 0;
    Hash128 best_hash{};
    std::vector<int> touched_kv_slots;
    int best_touched_count = 0;
    int best_state_slot = -1;

    // Leave at least 1 token un-restored so forward_tokens computes exact final logits!
    const int max_prefix = ((total_len - 1) / BLOCK_TOKENS) * BLOCK_TOKENS;
    touched_kv_slots.reserve(static_cast<size_t>(max_prefix / BLOCK_TOKENS));

    for (int off = 0; off < max_prefix; off += BLOCK_TOKENS) {
        Hash128 eff_parent = h;
        const int cur_prefix = off + BLOCK_TOKENS;
        // KVGov Boundary Salting: mix tenant_salt at the first block crossing pinned_prefix
        if (!tenant_salt.is_zero() && off <= pinned_prefix && pinned_prefix < cur_prefix) {
            eff_parent.hi ^= tenant_salt.hi;
            eff_parent.lo ^= tenant_salt.lo;
        }
        h = blake3_128_chain(eff_parent, tokens + off, BLOCK_TOKENS);

        bool kv_ok = false;
        bool st_ok = false;
        int cur_kv_slot = -1;
        int cur_st_slot = -1;

        auto it = entries_.find(h);
        if (it != entries_.end()) {
            const auto& e = it->second;
            if (kv_slot_live(e)) {
                kv_ok = true;
                cur_kv_slot = e.kv_slot;
            }
            if (state_slot_live(e)) {
                st_ok = true;
                cur_st_slot = e.state_slot;
            }
        }

        if (!kv_ok && spill_.enabled() && spill_.has_kv(h)) {
            kv_ok = true;
        }
        if (!kv_ok) break; // chain broken in both L2 and L3

        touched_kv_slots.push_back(cur_kv_slot);

        if (!st_ok && spill_.enabled() && spill_.has_state(h)) {
            st_ok = true;
        }
        if (st_ok) {
            best_len = cur_prefix;
            best_hash = h;
            best_touched_count = static_cast<int>(touched_kv_slots.size());
            best_state_slot = cur_st_slot;
        }
    }

    if (best_len > 0) {
        out_hash = best_hash;
        for (int i = 0; i < best_touched_count; ++i) {
            const int ks = touched_kv_slots[static_cast<size_t>(i)];
            if (ks >= 0) {
                kv_slot_epoch_[ks] = ++access_epoch_;
                if (kv_slot_hits_[ks] < UINT32_MAX) ++kv_slot_hits_[ks];
            }
        }
        if (best_state_slot >= 0) {
            state_slot_epoch_[best_state_slot] = ++access_epoch_;
            if (state_slot_hits_[best_state_slot] < UINT32_MAX) ++state_slot_hits_[best_state_slot];
        }
    }
    return best_len;
}

int PrefixRingCache::restore_prefix(
    const Hash128& target_hash,
    DualSlotRecurrentState& state,
    QsaPagedKvCache& kv,
    void* gpu_scratch,
    cudaStream_t stream_dma,
    cudaStream_t stream_compute,
    LeafInfo* out_info,
    std::vector<uint8_t>* out_exact_blk_mask,
    Tier2ColdKvPool* tier2
) const {
    if (!enabled_) return 0;
    const auto t_start = std::chrono::steady_clock::now();

    // 1. Resolve leaf state (L2 live, or promote from L3 disk spill)
    int leaf_state_slot = -1;
    ImprintEntry leaf_meta{};
    {
        auto it = entries_.find(target_hash);
        if (it != entries_.end() && state_slot_live(it->second)) {
            leaf_meta = it->second;
            leaf_state_slot = leaf_meta.state_slot;
            state_slot_epoch_[leaf_state_slot] = ++access_epoch_;
            if (state_slot_hits_[leaf_state_slot] < UINT32_MAX) ++state_slot_hits_[leaf_state_slot];
        } else if (spill_.enabled() && spill_.has_state(target_hash)) {
            PrefixDiskSpill::StateDiskMeta sm{};
            const int st_slot = alloc_state_slot_locked(Hash128{}, /*supersede_parent=*/false);
            if (st_slot < 0) return 0;
            state_slot_gen_[st_slot] = 0; // invalidate victim before overwriting its buffer
            uint8_t* h_st = state_pool_base_ + static_cast<size_t>(st_slot) * STATE_TOTAL_BYTES;
            if (!spill_.read_state(target_hash, h_st, STATE_TOTAL_BYTES, &sm)) return 0;
            const uint64_t st_gen = ++gen_counter_;
            state_slot_gen_[st_slot] = st_gen;
            state_slot_owner_[st_slot] = target_hash;
            state_slot_epoch_[st_slot] = ++access_epoch_;
            state_slot_hits_[st_slot] = 1;
            state_slot_pinned_[st_slot] = 0;

            ImprintEntry& e = entries_[target_hash];
            e.hash = target_hash;
            e.parent_hash = sm.parent_hash;
            e.prefix_len = sm.prefix_tokens;
            e.state_slot = st_slot;
            e.state_gen = st_gen;
            e.comp_start = sm.comp_start;
            e.comp_end = sm.comp_end;
            e.n_tiles = std::min(sm.n_tiles, MAX_LEAF_TILES);
            std::memcpy(e.tiles, sm.tiles, static_cast<size_t>(e.n_tiles) * sizeof(int));
            e.ple_last_ids[0] = sm.ple_last_ids[0];
            e.ple_last_ids[1] = sm.ple_last_ids[1];
            e.kv_has_exact_mask = sm.kv_has_exact_mask;
            leaf_meta = e;
            leaf_state_slot = st_slot;
        } else {
            return 0;
        }
    }

    const int tier2_cap = (tier2 && tier2->enabled) ? tier2->cold_max_tokens : 0;
    if (leaf_meta.prefix_len <= 0 || (leaf_meta.prefix_len % BLOCK_TOKENS) != 0 ||
        leaf_meta.prefix_len > kv.max_tokens + tier2_cap) {
        return 0;
    }

    // 2. Walk ancestor chain from leaf back to block 0 (checking both L2 and L3 metadata first)
    const int num_chunks = leaf_meta.prefix_len / BLOCK_TOKENS;
    std::vector<Hash128> chain_hashes(static_cast<size_t>(num_chunks));
    std::vector<int> kv_slots(static_cast<size_t>(num_chunks), -1);
    Hash128 cur = target_hash;
    for (int c = num_chunks - 1; c >= 0; --c) {
        chain_hashes[static_cast<size_t>(c)] = cur;
        auto cit = entries_.find(cur);
        if (cit != entries_.end() && kv_slot_live(cit->second)) {
            kv_slots[static_cast<size_t>(c)] = cit->second.kv_slot;
            kv_slot_epoch_[cit->second.kv_slot] = ++access_epoch_;
            if (kv_slot_hits_[cit->second.kv_slot] < UINT32_MAX) ++kv_slot_hits_[cit->second.kv_slot];
            cur = cit->second.parent_hash;
        } else if (spill_.enabled()) {
            PrefixDiskSpill::KvDiskMeta km{};
            if (!spill_.has_kv(cur, &km)) return 0;
            cur = km.parent_hash;
        } else {
            return 0;
        }
    }

    // 3. Promote any L3-only chunks into L2 pinned slots (protecting the active chain from self-eviction)
    for (int c = 0; c < num_chunks; ++c) {
        if (kv_slots[static_cast<size_t>(c)] >= 0) continue;
        const Hash128 ch = chain_hashes[static_cast<size_t>(c)];
        const int ks = alloc_kv_slot_locked(chain_hashes.data(), chain_hashes.size());
        if (ks < 0) return 0;
        kv_slot_gen_[ks] = 0; // invalidate victim before overwriting its buffer
        uint8_t* h_kv = kv_pool_base_ + static_cast<size_t>(ks) * KV_CHUNK_BYTES;
        PrefixDiskSpill::KvDiskMeta km{};
        if (!spill_.read_kv(ch, h_kv, KV_CHUNK_BYTES, &km)) return 0;
        const uint64_t kg = ++gen_counter_;
        kv_slot_gen_[ks] = kg;
        kv_slot_owner_[ks] = ch;
        kv_slot_epoch_[ks] = ++access_epoch_;
        kv_slot_hits_[ks] = 1;
        kv_slot_pinned_[ks] = 0;
        kv_slot_has_exact_mask_[ks] = km.has_exact_mask ? 1 : 0;
        std::memcpy(&kv_slot_exact_mask_[static_cast<size_t>(ks) * 8], km.exact_mask, 8 * sizeof(uint64_t));

        ImprintEntry& ce = entries_[ch];
        ce.hash = ch;
        ce.parent_hash = km.parent_hash;
        ce.prefix_len = km.prefix_tokens;
        ce.kv_slot = ks;
        ce.kv_gen = kg;
        kv_slots[static_cast<size_t>(c)] = ks;
    }

    // 4. Blast 61.56 MiB recurrent state directly into GPU committed slot on stream_dma!
    const uint8_t* st_src = state_pool_base_ + static_cast<size_t>(leaf_state_slot) * STATE_TOTAL_BYTES;
    const size_t off_gdn_conv = STATE_GDN_BYTES;
    const size_t off_ple_conv = off_gdn_conv + STATE_GDN_CONV_BYTES;
    const size_t off_idx_raw  = off_ple_conv + STATE_PLE_CONV_BYTES;

    HF_CUDA_CHECK(cudaMemcpyAsync(state.gdn_state[state.committed], st_src, STATE_GDN_BYTES, cudaMemcpyHostToDevice, stream_dma));
    HF_CUDA_CHECK(cudaMemcpyAsync(state.gdn_conv[state.committed],  st_src + off_gdn_conv, STATE_GDN_CONV_BYTES, cudaMemcpyHostToDevice, stream_dma));
    HF_CUDA_CHECK(cudaMemcpyAsync(state.ple_conv[state.committed],  st_src + off_ple_conv, STATE_PLE_CONV_BYTES, cudaMemcpyHostToDevice, stream_dma));
    HF_CUDA_CHECK(cudaMemcpyAsync(kv.idx_raw,                       st_src + off_idx_raw,  STATE_IDX_RAW_BYTES,  cudaMemcpyHostToDevice, stream_dma));

    // 5. Double-buffered 22.5 MiB contiguous DMA + GPU unpack for all KV chunks (100% PCIe wire speed!)
    ScratchBumpAllocator sb(gpu_scratch, 64ULL << 20);
    uint8_t* stage[2] = {
        static_cast<uint8_t*>(sb.alloc(KV_CHUNK_BYTES, 256)),
        static_cast<uint8_t*>(sb.alloc(KV_CHUNK_BYTES, 256))
    };

    cudaEvent_t ev_dma_done[2], ev_gpu_done[2];
    for (int i = 0; i < 2; ++i) {
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_dma_done[i], cudaEventDisableTiming));
        HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_gpu_done[i], cudaEventDisableTiming));
    }

    if (out_exact_blk_mask) {
        out_exact_blk_mask->assign(static_cast<size_t>(num_chunks) * BLOCK_IDX_BLKS, 1u);
    }

    const bool use_tier2 = (tier2 != nullptr) && tier2->enabled && leaf_meta.prefix_len > kv.max_tokens;
    if (use_tier2) {
        // Tier-2 pages are addressed cold-token-relative; drop stale CLOCK cache lines first.
        tier2->reset_cache(stream_compute);
    }
    int tier2_chunks = 0;
    int gpu_stage_idx = 0;
    for (int c = 0; c < num_chunks; ++c) {
        const int ks = kv_slots[static_cast<size_t>(c)];
        const uint8_t* h_chunk = kv_pool_base_ + static_cast<size_t>(ks) * KV_CHUNK_BYTES;
        const int tok_start = c * BLOCK_TOKENS;

        if (out_exact_blk_mask) {
            unpack_exact_mask_512(
                &kv_slot_exact_mask_[static_cast<size_t>(ks) * 8],
                out_exact_blk_mask->data() + static_cast<size_t>(c) * BLOCK_IDX_BLKS);
        }

        if (tok_start + BLOCK_TOKENS <= kv.max_tokens) {
            const int buf = gpu_stage_idx & 1;
            if (gpu_stage_idx >= 2) {
                HF_CUDA_CHECK(cudaStreamWaitEvent(stream_dma, ev_gpu_done[buf], 0));
            }
            HF_CUDA_CHECK(cudaMemcpyAsync(stage[buf], h_chunk, KV_CHUNK_BYTES, cudaMemcpyHostToDevice, stream_dma));
            HF_CUDA_CHECK(cudaEventRecord(ev_dma_done[buf], stream_dma));

            HF_CUDA_CHECK(cudaStreamWaitEvent(stream_compute, ev_dma_done[buf], 0));
            kv_chunk_unpack(kv, tok_start, stage[buf], stream_compute);
            HF_CUDA_CHECK(cudaEventRecord(ev_gpu_done[buf], stream_compute));
            ++gpu_stage_idx;
        } else if (use_tier2) {
            // Host-DRAM unpack into the Tier-2 cold pool (K/V/scales never touch PCIe).
            const int ctok_start = tok_start - kv.max_tokens;
            unpack_host_chunk_to_tier2(h_chunk, *tier2, ctok_start, stream_dma);
            ++tier2_chunks;

            // Mirror the last chunks into the 4,096-token VRAM Local-Tail Ring so DFly2 and
            // the QSA local tail read VRAM from the first decoded token.
            if (tier2->d_ring_k != nullptr &&
                tok_start >= leaf_meta.prefix_len - Tier2ColdKvPool::LOCAL_RING_TOKENS) {
                const int buf = gpu_stage_idx & 1;
                if (gpu_stage_idx >= 2) {
                    HF_CUDA_CHECK(cudaStreamWaitEvent(stream_dma, ev_gpu_done[buf], 0));
                }
                const size_t ring_bytes = 2 * KV_CHUNK_K_BYTES + 2 * KV_CHUNK_SC_BYTES;
                HF_CUDA_CHECK(cudaMemcpyAsync(stage[buf], h_chunk, ring_bytes, cudaMemcpyHostToDevice, stream_dma));
                HF_CUDA_CHECK(cudaEventRecord(ev_dma_done[buf], stream_dma));

                HF_CUDA_CHECK(cudaStreamWaitEvent(stream_compute, ev_dma_done[buf], 0));
                prefix_unpack_kv_chunk_kernel<<<dim3(64, 10), 256, 0, stream_compute>>>(
                    stage[buf], tier2->d_ring_k, tier2->d_ring_v, tier2->d_ring_ks, tier2->d_ring_vs, nullptr,
                    Tier2ColdKvPool::LOCAL_RING_TOKENS, 0, tok_start & Tier2ColdKvPool::LOCAL_RING_MASK);
                HF_CUDA_CHECK(cudaEventRecord(ev_gpu_done[buf], stream_compute));
                ++gpu_stage_idx;
            }
        }
    }
    dram_chunk_hits_ += static_cast<uint64_t>(num_chunks);

    // Ensure stream_compute waits for final recurrent DMA as well
    cudaEvent_t ev_all_dma;
    HF_CUDA_CHECK(cudaEventCreateWithFlags(&ev_all_dma, cudaEventDisableTiming));
    HF_CUDA_CHECK(cudaEventRecord(ev_all_dma, stream_dma));
    HF_CUDA_CHECK(cudaStreamWaitEvent(stream_compute, ev_all_dma, 0));

    HF_CUDA_CHECK(cudaEventDestroy(ev_all_dma));
    for (int i = 0; i < 2; ++i) {
        HF_CUDA_CHECK(cudaEventDestroy(ev_dma_done[i]));
        HF_CUDA_CHECK(cudaEventDestroy(ev_gpu_done[i]));
    }

    kv.seq_len = leaf_meta.prefix_len;
    state.ple_last_ids[0] = leaf_meta.ple_last_ids[0];
    state.ple_last_ids[1] = leaf_meta.ple_last_ids[1];
    if (out_info) {
        out_info->comp_start = leaf_meta.comp_start;
        out_info->comp_end   = leaf_meta.comp_end;
        out_info->n_tiles    = std::min(leaf_meta.n_tiles, MAX_LEAF_TILES);
        for (int i = 0; i < out_info->n_tiles; ++i) out_info->tiles[i] = leaf_meta.tiles[i];
        out_info->kv_has_exact_mask = leaf_meta.kv_has_exact_mask;
    }
    if (tier2_chunks > 0) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        std::fprintf(stderr, "[PrefixRing] Restored %d tok (%d chunks: %d VRAM + %d Tier-2) in %.1f ms (%.2f GB/s)\n",
                     leaf_meta.prefix_len, num_chunks, num_chunks - tier2_chunks, tier2_chunks,
                     ms, (double(num_chunks) * KV_CHUNK_BYTES + STATE_TOTAL_BYTES) / (ms * 1e6));
    }
    return leaf_meta.prefix_len;
}

void PrefixRingCache::attach_tiles(const Hash128& leaf_hash, const std::vector<int>& sorted_tiles) {
    if (!enabled_) return;
    auto it = entries_.find(leaf_hash);
    if (it == entries_.end()) return;
    ImprintEntry& e = it->second;
    e.n_tiles = std::min(static_cast<int>(sorted_tiles.size()), MAX_LEAF_TILES);
    for (int i = 0; i < e.n_tiles; ++i) e.tiles[i] = sorted_tiles[static_cast<size_t>(i)];
}

void PrefixRingCache::mark_leaf_exact_mask_live(const Hash128& leaf_hash) {
    if (!enabled_) return;
    auto it = entries_.find(leaf_hash);
    if (it == entries_.end()) return;
    it->second.kv_has_exact_mask = true;
}

bool PrefixRingCache::update_kv_chunk_exact(
    const Hash128& chunk_hash,
    int prefix_len,
    const QsaPagedKvCache& kv,
    const uint8_t* chunk_exact_blk_mask_512,
    void* gpu_scratch,
    cudaStream_t stream_compute,
    const Tier2ColdKvPool* tier2
) {
    if (!enabled_ || prefix_len < BLOCK_TOKENS || (prefix_len % BLOCK_TOKENS) != 0) return false;
    const int tok_start = prefix_len - BLOCK_TOKENS;
    const bool fits_vram = tok_start + BLOCK_TOKENS <= kv.max_tokens;
    const bool use_tier2 = !fits_vram && tier2 != nullptr && tier2->enabled &&
                           tok_start + BLOCK_TOKENS <= kv.max_tokens + tier2->cold_max_tokens;
    if (!fits_vram && !use_tier2) return false;
    auto it = entries_.find(chunk_hash);
    if (it == entries_.end() || !kv_slot_live(it->second)) return false;

    const int kv_slot = it->second.kv_slot;
    uint8_t* h_kv = kv_pool_base_ + static_cast<size_t>(kv_slot) * KV_CHUNK_BYTES;
    if (fits_vram) {
        ScratchBumpAllocator sb(gpu_scratch, 32ULL << 20);
        uint8_t* stage = static_cast<uint8_t*>(sb.alloc(KV_CHUNK_BYTES, 256));
        kv_chunk_pack(kv, tok_start, stage, stream_compute);
        HF_CUDA_CHECK(cudaMemcpyAsync(h_kv, stage, KV_CHUNK_BYTES, cudaMemcpyDeviceToHost, stream_compute));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute));
    } else {
        pack_tier2_chunk_to_host(*tier2, tok_start - kv.max_tokens, h_kv, stream_compute);
    }

    uint64_t new_mask[8];
    pack_exact_mask_512(chunk_exact_blk_mask_512, new_mask);
    uint64_t* dst_mask = &kv_slot_exact_mask_[static_cast<size_t>(kv_slot) * 8];
    if (kv_slot_has_exact_mask_[kv_slot]) {
        for (int w = 0; w < 8; ++w) dst_mask[w] |= new_mask[w];
    } else {
        std::memcpy(dst_mask, new_mask, sizeof(new_mask));
        kv_slot_has_exact_mask_[kv_slot] = 1;
    }
    kv_slot_epoch_[kv_slot] = ++access_epoch_;

    // Keep L3 copy in sync if this chunk was already spilled to disk
    if (spill_.enabled() && spill_.has_kv(chunk_hash)) {
        PrefixDiskSpill::KvDiskMeta meta{};
        meta.parent_hash = it->second.parent_hash;
        meta.prefix_tokens = it->second.prefix_len;
        meta.has_exact_mask = true;
        std::memcpy(meta.exact_mask, dst_mask, sizeof(meta.exact_mask));
        spill_.enqueue_kv(chunk_hash, meta, h_kv, KV_CHUNK_BYTES);
    }
    return true;
}

bool PrefixRingCache::leaf_info(const Hash128& leaf_hash, LeafInfo& out) const {
    if (!enabled_) return false;
    auto it = entries_.find(leaf_hash);
    if (it != entries_.end()) {
        const ImprintEntry& e = it->second;
        LeafInfo info;
        info.comp_start = e.comp_start;
        info.comp_end   = e.comp_end;
        info.n_tiles    = std::min(e.n_tiles, MAX_LEAF_TILES);
        for (int i = 0; i < info.n_tiles; ++i) info.tiles[i] = e.tiles[i];
        info.kv_has_exact_mask = e.kv_has_exact_mask;
        out = info;
        return true;
    }
    if (spill_.enabled()) {
        PrefixDiskSpill::StateDiskMeta sm{};
        if (spill_.has_state(leaf_hash, &sm)) {
            LeafInfo info;
            info.comp_start = sm.comp_start;
            info.comp_end   = sm.comp_end;
            info.n_tiles    = std::min(sm.n_tiles, MAX_LEAF_TILES);
            for (int i = 0; i < info.n_tiles; ++i) info.tiles[i] = sm.tiles[i];
            info.kv_has_exact_mask = sm.kv_has_exact_mask;
            out = info;
            return true;
        }
    }
    return false;
}

bool PrefixRingCache::copy_gdn_state(const Hash128& leaf_hash, void* dst_gpu, cudaStream_t stream) const {
    if (!enabled_ || dst_gpu == nullptr) return false;
    auto it = entries_.find(leaf_hash);
    if (it != entries_.end() && state_slot_live(it->second)) {
        const ImprintEntry& e = it->second;
        state_slot_epoch_[e.state_slot] = ++access_epoch_;
        const uint8_t* st_src = state_pool_base_ + static_cast<size_t>(e.state_slot) * STATE_TOTAL_BYTES;
        HF_CUDA_CHECK(cudaMemcpyAsync(dst_gpu, st_src, STATE_GDN_BYTES, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        return true;
    }
    if (spill_.enabled() && spill_.has_state(leaf_hash)) {
        PrefixDiskSpill::StateDiskMeta sm{};
        const int st_slot = alloc_state_slot_locked(Hash128{}, /*supersede_parent=*/false);
        if (st_slot < 0) return false;
        state_slot_gen_[st_slot] = 0; // invalidate victim before overwriting its buffer
        uint8_t* h_st = state_pool_base_ + static_cast<size_t>(st_slot) * STATE_TOTAL_BYTES;
        if (!spill_.read_state(leaf_hash, h_st, STATE_TOTAL_BYTES, &sm)) return false;
        const uint64_t st_gen = ++gen_counter_;
        state_slot_gen_[st_slot] = st_gen;
        state_slot_owner_[st_slot] = leaf_hash;
        state_slot_epoch_[st_slot] = ++access_epoch_;
        state_slot_hits_[st_slot] = 1;
        state_slot_pinned_[st_slot] = 0;

        ImprintEntry& e = entries_[leaf_hash];
        e.hash = leaf_hash;
        e.parent_hash = sm.parent_hash;
        e.prefix_len = sm.prefix_tokens;
        e.state_slot = st_slot;
        e.state_gen = st_gen;
        e.comp_start = sm.comp_start;
        e.comp_end = sm.comp_end;
        e.n_tiles = std::min(sm.n_tiles, MAX_LEAF_TILES);
        std::memcpy(e.tiles, sm.tiles, static_cast<size_t>(e.n_tiles) * sizeof(int));
        e.ple_last_ids[0] = sm.ple_last_ids[0];
        e.ple_last_ids[1] = sm.ple_last_ids[1];
        e.kv_has_exact_mask = sm.kv_has_exact_mask;

        HF_CUDA_CHECK(cudaMemcpyAsync(dst_gpu, h_st, STATE_GDN_BYTES, cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        return true;
    }
    return false;
}

void PrefixRingCache::capture_boundary(
    const Hash128& parent_hash,
    const Hash128& boundary_hash,
    int prefix_len,
    const DualSlotRecurrentState& state,
    const QsaPagedKvCache& kv,
    void* gpu_scratch,
    cudaStream_t stream_compute,
    int comp_start,
    int comp_end,
    bool pin,
    bool supersede_parent_state,
    const uint8_t* chunk_exact_blk_mask_512,
    const Tier2ColdKvPool* tier2
) {
    if (!enabled_ || prefix_len < BLOCK_TOKENS || (prefix_len % BLOCK_TOKENS) != 0) return;
    // The newest chunk sits either in the VRAM pool or (beyond its cap) in Tier-2 Cold KV.
    const int tok_start = prefix_len - BLOCK_TOKENS;
    const bool fits_vram = tok_start + BLOCK_TOKENS <= kv.max_tokens;
    const bool use_tier2 = !fits_vram && tier2 != nullptr && tier2->enabled &&
                           tok_start + BLOCK_TOKENS <= kv.max_tokens + tier2->cold_max_tokens;
    if (!fits_vram && !use_tier2) return;

    // Prune evicted stale entries periodically so long multi-day sessions never grow entries_ unbounded
    if (entries_.size() > 4096) {
        for (auto it = entries_.begin(); it != entries_.end(); ) {
            const auto& e = it->second;
            if (!kv_slot_live(e) && !state_slot_live(e)) it = entries_.erase(it);
            else ++it;
        }
    }

    // Skip if already present and both slots are still live (still honor pin request)
    auto existing = entries_.find(boundary_hash);
    if (existing != entries_.end()) {
        const auto& e = existing->second;
        if (kv_slot_live(e) && state_slot_live(e)) {
            if (pin) pin_boundary(boundary_hash);
            return;
        }
    }

    const int kv_slot = (existing != entries_.end() && kv_slot_live(existing->second))
        ? existing->second.kv_slot
        : alloc_kv_slot_locked();
    const bool reuse_live_kv = (existing != entries_.end() && kv_slot_live(existing->second));
    const uint64_t kv_gen = reuse_live_kv ? existing->second.kv_gen : ++gen_counter_;
    if (!reuse_live_kv) {
        kv_slot_gen_[kv_slot] = kv_gen;
        kv_slot_owner_[kv_slot] = boundary_hash;
        kv_slot_epoch_[kv_slot] = ++access_epoch_;
        kv_slot_hits_[kv_slot] = 0;
        kv_slot_pinned_[kv_slot] = 0;
    }

    const int st_slot = alloc_state_slot_locked(parent_hash, supersede_parent_state);
    const uint64_t st_gen = ++gen_counter_;
    state_slot_gen_[st_slot] = st_gen;
    state_slot_owner_[st_slot] = boundary_hash;
    state_slot_epoch_[st_slot] = ++access_epoch_;
    state_slot_hits_[st_slot] = 0;
    state_slot_pinned_[st_slot] = 0;

    if (!reuse_live_kv) {
        // Pack the newest 2,048-token QSA KV chunk (GPU staging -> D2H, or host-side from Tier-2)
        uint8_t* h_kv = kv_pool_base_ + static_cast<size_t>(kv_slot) * KV_CHUNK_BYTES;
        if (fits_vram) {
            ScratchBumpAllocator sb(gpu_scratch, 32ULL << 20);
            uint8_t* stage = static_cast<uint8_t*>(sb.alloc(KV_CHUNK_BYTES, 256));
            kv_chunk_pack(kv, tok_start, stage, stream_compute);
            HF_CUDA_CHECK(cudaMemcpyAsync(h_kv, stage, KV_CHUNK_BYTES, cudaMemcpyDeviceToHost, stream_compute));
        } else {
            pack_tier2_chunk_to_host(*tier2, tok_start - kv.max_tokens, h_kv, stream_compute);
        }

        pack_exact_mask_512(chunk_exact_blk_mask_512, &kv_slot_exact_mask_[static_cast<size_t>(kv_slot) * 8]);
        kv_slot_has_exact_mask_[kv_slot] = (chunk_exact_blk_mask_512 != nullptr) ? 1 : 0;
    }

    // Copy 61.56 MiB recurrent state -> HugePage state slot
    uint8_t* h_st = state_pool_base_ + static_cast<size_t>(st_slot) * STATE_TOTAL_BYTES;
    const size_t off_gdn_conv = STATE_GDN_BYTES;
    const size_t off_ple_conv = off_gdn_conv + STATE_GDN_CONV_BYTES;
    const size_t off_idx_raw  = off_ple_conv + STATE_PLE_CONV_BYTES;

    HF_CUDA_CHECK(cudaMemcpyAsync(h_st,                state.gdn_state[state.committed], STATE_GDN_BYTES,      cudaMemcpyDeviceToHost, stream_compute));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_st + off_gdn_conv, state.gdn_conv[state.committed],  STATE_GDN_CONV_BYTES, cudaMemcpyDeviceToHost, stream_compute));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_st + off_ple_conv, state.ple_conv[state.committed],  STATE_PLE_CONV_BYTES, cudaMemcpyDeviceToHost, stream_compute));
    HF_CUDA_CHECK(cudaMemcpyAsync(h_st + off_idx_raw,  kv.idx_raw,                       STATE_IDX_RAW_BYTES,  cudaMemcpyDeviceToHost, stream_compute));
    HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute));

    ImprintEntry e{};
    e.hash = boundary_hash;
    e.parent_hash = parent_hash;
    e.prefix_len = prefix_len;
    e.state_slot = st_slot;
    e.state_gen = st_gen;
    e.kv_slot = kv_slot;
    e.kv_gen = kv_gen;
    e.ple_last_ids[0] = state.ple_last_ids[0];
    e.ple_last_ids[1] = state.ple_last_ids[1];
    e.comp_start = comp_start;
    e.comp_end   = comp_end;
    entries_[boundary_hash] = e;

    if (pin) pin_boundary(boundary_hash);
}

void PrefixRingCache::capture_kv_only_boundary(
    const Hash128& parent_hash,
    const Hash128& boundary_hash,
    int prefix_len,
    const QsaPagedKvCache& kv,
    void* gpu_scratch,
    cudaStream_t stream_compute,
    bool pin,
    const uint8_t* chunk_exact_blk_mask_512,
    const Tier2ColdKvPool* tier2
) {
    if (!enabled_ || prefix_len < BLOCK_TOKENS || (prefix_len % BLOCK_TOKENS) != 0) return;
    const int tok_start = prefix_len - BLOCK_TOKENS;
    const bool fits_vram = tok_start + BLOCK_TOKENS <= kv.max_tokens;
    const bool use_tier2 = !fits_vram && tier2 != nullptr && tier2->enabled &&
                           tok_start + BLOCK_TOKENS <= kv.max_tokens + tier2->cold_max_tokens;
    if (!fits_vram && !use_tier2) return;

    auto existing = entries_.find(boundary_hash);
    if (existing != entries_.end()) {
        const auto& e = existing->second;
        if (kv_slot_live(e)) {
            if (pin) pin_boundary(boundary_hash);
            return; // KV chunk already live (preserve any existing state_slot too!)
        }
    }

    const int kv_slot = alloc_kv_slot_locked();
    const uint64_t kv_gen = ++gen_counter_;
    kv_slot_gen_[kv_slot] = kv_gen;
    kv_slot_owner_[kv_slot] = boundary_hash;
    kv_slot_epoch_[kv_slot] = ++access_epoch_;
    kv_slot_hits_[kv_slot] = 0;
    kv_slot_pinned_[kv_slot] = 0;

    uint8_t* h_kv = kv_pool_base_ + static_cast<size_t>(kv_slot) * KV_CHUNK_BYTES;
    if (fits_vram) {
        ScratchBumpAllocator sb(gpu_scratch, 32ULL << 20);
        uint8_t* stage = static_cast<uint8_t*>(sb.alloc(KV_CHUNK_BYTES, 256));
        kv_chunk_pack(kv, tok_start, stage, stream_compute);
        HF_CUDA_CHECK(cudaMemcpyAsync(h_kv, stage, KV_CHUNK_BYTES, cudaMemcpyDeviceToHost, stream_compute));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream_compute));
    } else {
        pack_tier2_chunk_to_host(*tier2, tok_start - kv.max_tokens, h_kv, stream_compute);
    }

    pack_exact_mask_512(chunk_exact_blk_mask_512, &kv_slot_exact_mask_[static_cast<size_t>(kv_slot) * 8]);
    kv_slot_has_exact_mask_[kv_slot] = (chunk_exact_blk_mask_512 != nullptr) ? 1 : 0;

    ImprintEntry e{};
    e.hash = boundary_hash;
    e.parent_hash = parent_hash;
    e.prefix_len = prefix_len;
    // An existing entry keeps its imprint: this call only replaces an evicted KV chunk,
    // and a leaf that was a restore point must stay one.
    if (existing != entries_.end()) {
        e.state_slot    = existing->second.state_slot;
        e.state_gen     = existing->second.state_gen;
        e.comp_start    = existing->second.comp_start;
        e.comp_end      = existing->second.comp_end;
        e.n_tiles       = existing->second.n_tiles;
        e.kv_has_exact_mask = existing->second.kv_has_exact_mask;
        std::memcpy(e.tiles, existing->second.tiles, sizeof(e.tiles));
        e.ple_last_ids[0] = existing->second.ple_last_ids[0];
        e.ple_last_ids[1] = existing->second.ple_last_ids[1];
    } else {
        e.state_slot = -1;
        e.state_gen  = 0;
    }
    e.kv_slot = kv_slot;
    e.kv_gen = kv_gen;
    entries_[boundary_hash] = e;

    if (pin) pin_boundary(boundary_hash);
}

} // namespace hf
