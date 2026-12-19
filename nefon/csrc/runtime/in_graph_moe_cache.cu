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

}  // namespace hf