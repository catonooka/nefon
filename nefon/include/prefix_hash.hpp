#pragma once

#include <cstddef>
#include <cstdint>

namespace hf {

struct Hash128 {
    uint64_t hi = 0;
    uint64_t lo = 0;
    bool operator==(const Hash128& o) const noexcept { return hi == o.hi && lo == o.lo; }
    bool operator!=(const Hash128& o) const noexcept { return !(*this == o); }
    bool is_zero() const noexcept { return hi == 0 && lo == 0; }
};

struct Hash128Hasher {
    size_t operator()(const Hash128& h) const noexcept {
        return static_cast<size_t>(h.hi ^ (h.lo * 0x9E3779B97F4A7C15ULL));
    }
};

} // namespace hf
