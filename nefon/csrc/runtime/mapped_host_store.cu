// MappedHostExpertStore implementation (Task 1 of the In-Graph MoE Cache plan).
//
// Allocates a 2 MiB hugepage-backed host slab, registers it with
// cudaHostRegisterMapped | cudaHostRegisterPortable for zero-copy device reads,
// and caches the device-visible base pointer. Falls back to a host-only store
// (zero_copy_mapped() == false) when registration is unavailable or disabled.

#include "mapped_host_store.cuh"

#include <stdexcept>
#include <string>

#include "arena_allocator.cuh"  // HF_CUDA_CHECK, hf::align_up

namespace hf {

// --- MappedExpertLayout -------------------------------------------------------

MappedExpertLayout MappedExpertLayout::make(int num_layers, int num_experts,
                                            size_t gate_bytes, size_t up_bytes,
                                            size_t down_bytes) {
    MappedExpertLayout L;
    L.num_layers = num_layers;
    L.num_experts = num_experts;
    L.gate_bytes = gate_bytes;
    L.up_bytes = up_bytes;
    L.down_bytes = down_bytes;
    // 256-byte aligned per-expert strides (matches StaticGpuArena alignment).
    L.gate_stride = align_up(gate_bytes, 256);
    L.up_stride = align_up(up_bytes, 256);
    L.down_stride = align_up(down_bytes, 256);
    return L;
}

size_t MappedExpertLayout::stride(MoeTensorKind kind) const {
    switch (kind) {
        case MoeTensorKind::Gate: return gate_stride;
        case MoeTensorKind::Up: return up_stride;
        case MoeTensorKind::Down: return down_stride;
    }
    return 0;
}

size_t MappedExpertLayout::bytes(MoeTensorKind kind) const {
    switch (kind) {
        case MoeTensorKind::Gate: return gate_bytes;
        case MoeTensorKind::Up: return up_bytes;
        case MoeTensorKind::Down: return down_bytes;
    }
    return 0;
}

size_t MappedExpertLayout::total_slab_bytes() const {
    if (num_layers <= 0 || num_experts <= 0) return 0;
    return static_cast<size_t>(num_layers) * static_cast<size_t>(num_experts) *
           (gate_stride + up_stride + down_stride);
}

size_t MappedHostExpertStore::slab_bytes_for(const MappedExpertLayout& layout) {
    return layout.total_slab_bytes();
}

// --- MappedHostExpertStore ----------------------------------------------------

MappedHostExpertStore::~MappedHostExpertStore() { release(); }

bool MappedHostExpertStore::valid_layer(int layer) { return layer >= 0; }

bool MappedHostExpertStore::valid_kind(MoeTensorKind kind) {
    const int k = static_cast<int>(kind);
    return k == static_cast<int>(MoeTensorKind::Gate) ||
           k == static_cast<int>(MoeTensorKind::Up) ||
           k == static_cast<int>(MoeTensorKind::Down);
}

size_t MappedHostExpertStore::offset_of(int layer, int expert, MoeTensorKind kind) const {
    const size_t E = static_cast<size_t>(layout_.num_experts);
    const size_t per_layer = E * (layout_.gate_stride + layout_.up_stride + layout_.down_stride);
    const size_t base = static_cast<size_t>(layer) * per_layer;

    size_t kind_off = 0;
    size_t stride = 0;
    switch (kind) {
        case MoeTensorKind::Gate:
            kind_off = 0;
            stride = layout_.gate_stride;
            break;
        case MoeTensorKind::Up:
            kind_off = E * layout_.gate_stride;
            stride = layout_.up_stride;
            break;
        case MoeTensorKind::Down:
            kind_off = E * (layout_.gate_stride + layout_.up_stride);
            stride = layout_.down_stride;
            break;
    }
    return base + kind_off + static_cast<size_t>(expert) * stride;
}

bool MappedHostExpertStore::init(int device_id, const MappedExpertLayout& layout,
                                 const MappedHostStoreOptions& opts) {
    release();  // idempotent: free any prior slab first
    layout_ = layout;
    device_id_ = device_id;
    zero_copy_mapped_ = false;
    d_slab_ = nullptr;

    HF_CUDA_CHECK(cudaSetDevice(device_id));

    const size_t total = layout.total_slab_bytes();
    if (total == 0) return false;  // empty layout: nothing to allocate
    if (opts.max_total_bytes > 0 && total > opts.max_total_bytes) {
        throw std::runtime_error(
            "MappedHostExpertStore: slab " + std::to_string(total) +
            " B exceeds cap " + std::to_string(opts.max_total_bytes) + " B");
    }

    // 2 MiB hugepage-backed host slab. register_cuda=false because we register
    // ourselves below so we can add cudaHostRegisterPortable.
    region_ = HostHugePageDma::alloc_hugepage(total, /*read_only=*/false,
                                              /*strict_hugepages=*/false,
                                              /*register_cuda=*/false);

    if (!opts.allow_zero_copy) return false;  // host-only fallback

    // Zero-copy registration: mapped + portable so any stream/device can read it.
    cudaError_t reg = cudaHostRegister(region_.ptr, region_.bytes,
                                       cudaHostRegisterMapped | cudaHostRegisterPortable);
    if (reg != cudaSuccess) {
        cudaGetLastError();  // clear the sticky error; fall back to host-only
        return false;
    }
    region_.cuda_registered = true;

    // Cache the device-visible base pointer. Under UVA this equals the host
    // pointer; if the query fails we still use the host pointer (valid on device).
    void* d_ptr = nullptr;
    cudaError_t dp = cudaHostGetDevicePointer(&d_ptr, region_.ptr, 0);
    d_slab_ = (dp == cudaSuccess && d_ptr != nullptr)
                  ? static_cast<const uint8_t*>(d_ptr)
                  : static_cast<const uint8_t*>(region_.ptr);
    zero_copy_mapped_ = true;
    return true;
}

void MappedHostExpertStore::release() {
    if (region_.ptr != nullptr) {
        // free_hugepage calls cudaHostUnregister when cuda_registered is set.
        HostHugePageDma::free_hugepage(region_);
    }
    // Free any cached device pointer tables built by device_layer_bases().
    for (auto& t : d_layer_base_tables_) {
        if (t != nullptr) {
            cudaFree(const_cast<const uint8_t**>(t));
            t = nullptr;
        }
    }
    d_slab_ = nullptr;
    zero_copy_mapped_ = false;
    layout_ = MappedExpertLayout{};
}

const uint8_t* MappedHostExpertStore::host_expert_ptr(int layer, int expert,
                                                      MoeTensorKind kind) const {
    if (!initialized() || !valid_layer(layer) || expert < 0 ||
        expert >= layout_.num_experts || !valid_kind(kind)) {
        return nullptr;
    }
    return static_cast<const uint8_t*>(region_.ptr) + offset_of(layer, expert, kind);
}

uint8_t* MappedHostExpertStore::host_expert_ptr(int layer, int expert, MoeTensorKind kind) {
    return const_cast<uint8_t*>(
        static_cast<const MappedHostExpertStore*>(this)->host_expert_ptr(layer, expert, kind));
}

const uint8_t* MappedHostExpertStore::device_expert_ptr(int layer, int expert,
                                                        MoeTensorKind kind) const {
    if (!zero_copy_mapped_ || d_slab_ == nullptr) return nullptr;
    if (!valid_layer(layer) || expert < 0 || expert >= layout_.num_experts ||
        !valid_kind(kind)) {
        return nullptr;
    }
    return d_slab_ + offset_of(layer, expert, kind);
}

const uint8_t* MappedHostExpertStore::device_layer_base(int layer, MoeTensorKind kind) const {
    if (!zero_copy_mapped_ || d_slab_ == nullptr) return nullptr;
    if (!valid_layer(layer) || !valid_kind(kind)) return nullptr;

    const size_t E = static_cast<size_t>(layout_.num_experts);
    const size_t per_layer = E * (layout_.gate_stride + layout_.up_stride + layout_.down_stride);
    const size_t base = static_cast<size_t>(layer) * per_layer;

    size_t kind_off = 0;
    switch (kind) {
        case MoeTensorKind::Gate:
            kind_off = 0;
            break;
        case MoeTensorKind::Up:
            kind_off = E * layout_.gate_stride;
            break;
        case MoeTensorKind::Down:
            kind_off = E * (layout_.gate_stride + layout_.up_stride);
            break;
    }
    return d_slab_ + base + kind_off;
}

const uint8_t* const* MappedHostExpertStore::device_layer_bases(MoeTensorKind kind) const {
    if (!zero_copy_mapped_ || d_slab_ == nullptr) return nullptr;
    if (!valid_kind(kind)) return nullptr;

    const int idx = static_cast<int>(kind);
    if (idx < 0 || idx > 2) return nullptr;

    // Build once, cache for the store's lifetime. Stream-ordered allocation keeps
    // this capture-safe so the fill launchers can call it inside a CUDA graph.
    if (d_layer_base_tables_[idx] == nullptr) {
        const int L = layout_.num_layers;
        const size_t bytes = sizeof(const uint8_t*) * static_cast<size_t>(L);
        void* raw = nullptr;
        HF_CUDA_CHECK(cudaMallocAsync(&raw, bytes, /*stream=*/nullptr));
        std::vector<const uint8_t*> host_table(static_cast<size_t>(L), nullptr);
        for (int l = 0; l < L; ++l)
            host_table[l] = device_layer_base(l, kind);
        HF_CUDA_CHECK(cudaMemcpyAsync(raw, host_table.data(), bytes,
                                      cudaMemcpyHostToDevice, /*stream=*/nullptr));
        HF_CUDA_CHECK(cudaStreamSynchronize(nullptr));  // make table readable before first kernel
        d_layer_base_tables_[idx] = reinterpret_cast<const uint8_t* const*>(raw);
    }
    return d_layer_base_tables_[idx];
}

}  // namespace hf
