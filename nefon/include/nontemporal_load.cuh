#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

namespace hf {

namespace detail {

template <typename T, typename U>
__device__ __forceinline__ T ld_weight_bitcast(const U& value) {
    static_assert(sizeof(T) == sizeof(U), "ld_weight bitcast size mismatch");
    T out;
#if defined(__clang__)
    __builtin_memcpy(&out, &value, sizeof(T));
#else
    std::memcpy(&out, &value, sizeof(T));
#endif
    return out;
}

} // namespace detail

// Portable non-temporal (streaming, cache-bypassing) weight load.
// NT=false is the plain cached load. NT=true uses AMDGPU nontemporal loads via
// integer builtin types (avoids Clang overload issues on __half/bf16/uintN
// vectors) and CUDA __ldcs where supported; other targets fall back to *ptr.
template <bool NT, typename T>
__device__ __forceinline__ T ld_weight(const T* ptr) {
    if constexpr (!NT) {
        return *ptr;
    } else {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
        if constexpr (sizeof(T) == 1) {
            const uint8_t raw = __builtin_nontemporal_load(reinterpret_cast<const uint8_t*>(ptr));
            return detail::ld_weight_bitcast<T>(raw);
        } else if constexpr (sizeof(T) == 2) {
            const uint16_t raw = __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(ptr));
            return detail::ld_weight_bitcast<T>(raw);
        } else if constexpr (sizeof(T) == 4) {
            const uint32_t raw = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(ptr));
            return detail::ld_weight_bitcast<T>(raw);
        } else if constexpr (sizeof(T) == 8) {
            const uint64_t raw = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(ptr));
            return detail::ld_weight_bitcast<T>(raw);
        } else if constexpr (sizeof(T) == 16) {
            const uint64_t lo = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(ptr));
            const uint64_t hi = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(ptr) + 1);
            const uint64_t pair[2] = {lo, hi};
            return detail::ld_weight_bitcast<T>(pair);
        } else {
            return *ptr;
        }
#elif defined(__CUDA_ARCH__)
        if constexpr (sizeof(T) == 4) {
            const uint32_t raw = __ldcs(reinterpret_cast<const uint32_t*>(ptr));
            return detail::ld_weight_bitcast<T>(raw);
        } else if constexpr (sizeof(T) == 8) {
            const unsigned long long raw = __ldcs(reinterpret_cast<const unsigned long long*>(ptr));
            return detail::ld_weight_bitcast<T>(raw);
        } else if constexpr (sizeof(T) == 16) {
            const uint4 raw = __ldcs(reinterpret_cast<const uint4*>(ptr));
            return detail::ld_weight_bitcast<T>(raw);
        } else {
            return *ptr;
        }
#else
        return *ptr;
#endif
    }
}

} // namespace hf
