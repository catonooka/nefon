#pragma once

namespace hf {

inline constexpr int kGuestMaxFootprintTokens = 8192; // <= 4 KV chunks = ~90 MiB of host RAM
inline constexpr int kGuestMinSessionTokens   = 1024; // never hold tiny <1K sessions hostage
inline constexpr int kGuestMaxConsecutive     = 3;    // yield stale session after 3 consecutive unrelated requests

// Decide whether an unrelated incoming request should run as a temporary "guest"
// (preserving the active session in host RAM) or take over the session slot.
// Protects long active sessions (e.g. 5K..130K agent conversations) against short
// side-requests (title generation, compaction helpers, health probes) while allowing
// new full conversations to take over cleanly instead of starving at hit=0.
inline bool should_run_as_guest(
    int session_len,
    int req_tokens,
    int footprint,
    int photon_threshold,
    int consecutive_guests
) {
    if (session_len < kGuestMinSessionTokens) return false;
    if (req_tokens <= 0 || footprint > kGuestMaxFootprintTokens) return false;
    if (req_tokens >= photon_threshold) return false;
    if (consecutive_guests >= kGuestMaxConsecutive) return false;
    // Only protect the session against strictly smaller side-requests (< half the session).
    if (session_len < req_tokens * 2) return false;
    return true;
}

} // namespace hf
