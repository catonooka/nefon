// SPDX-License-Identifier: MIT
//
// PureLRU — GPU-resident LRU cache manager (HIP Wave32 + CUDA Warp32).
// Ported from MFlashKV-PLE-RDNA (https://github.com/inscora-oss/MFlashKV-PLE-RDNA):
//   include/mflashkv/lru/hip.hpp, lru/hip/lru.hpp, lru/hip/lru.hip,
//   lru/cuda/lru.cuh, lru/cuda/lru.cu
// which is a fork of MiniMax-AI/MFlashKV (https://github.com/MiniMax-AI/MFlashKV).
//
// MIT License
//
// Copyright (c) 2026 MiniMax-AI
// Copyright (c) 2026 Inscora (modifications and RDNA/NVMe extensions)
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include <cuda_runtime.h>

namespace nefon::pure_lru {

// One metadata pool on the current GPU. The application owns the slot payloads.
struct PureLRU;

// A borrowed, read-only view for device code. Queries do not change recency.
struct LruView {
    const int2* directory;
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP__)
    __device__ int operator[](int key) const { return directory[key].y; } // -1 if absent
#endif
};

[[nodiscard]] cudaError_t create_lru(PureLRU** out, int num_keys, int num_slots, bool force_single_cta = false);
[[nodiscard]] cudaError_t destroy_lru(PureLRU* lru);
LruView lru_view(const PureLRU* lru);

// Replace the pool contents from host arrays. keys[i] occupies slot i.
// Nonempty keys must be distinct and in [0, num_keys).
// By default slots [0, count) are dense, oldest first. For sparse seeds use
// -1 for holes and supply a permutation of all slots, empty first, then LRU to MRU.
// Pass nullptr and count 0 to clear the pool. Creation and seeding are synchronous.
[[nodiscard]] cudaError_t seed_lru(PureLRU* lru, const int* keys, int count, const int* order = nullptr);
[[nodiscard]] cudaError_t reset_lru(PureLRU* lru, cudaStream_t stream = nullptr);

// All arrays and count are on the GPU. The first *count keys must be distinct
// and in [0, num_keys). *count must fit both capacity and the pool. Hits keep
// their slots. Misses take the oldest unreferenced slots. Input order defines
// recency, last key newest. Concurrent misses can take those slots in any
// order. Optional evicted_keys gets -1 if no key was evicted for that input.
// Serialize operations on one pool and retire its graphs before destroying it.
[[nodiscard]] cudaError_t access_lru(PureLRU* lru, const int* keys, const int* count, int capacity,
                                     int* slots, bool* misses, int* evicted_keys, cudaStream_t stream);

} // namespace nefon::pure_lru
