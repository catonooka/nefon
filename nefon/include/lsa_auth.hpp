#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "json.hpp"
#include "prefix_hash.hpp"
#include "prefix_ring_cache.cuh"

namespace hf {

// Async-signal-safe flag set by SIGHUP handler to force ACL reload on next check.
inline std::atomic<bool> g_lsa_acl_reload_requested{false};

struct PrincipalPolicy {
    std::string principal_id;
    std::string token;
    std::string write_scope;
    std::vector<std::string> read_scopes;
    std::unordered_set<std::string> read_scope_set;
    Hash128 tenant_salt{};
    bool ephemeral = false;  // true => temporary benchmark/test principal allowed to drop its own write_scope
};

// Constant-time string comparison for Bearer tokens (prevents timing oracle).
inline bool lsa_ct_equal(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    unsigned char diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff |= static_cast<unsigned char>(a[i]) ^ static_cast<unsigned char>(b[i]);
    }
    return diff == 0;
}

// Derive a 128-bit keyed tenant boundary salt via BLAKE3-128 over (server_secret || 0x1F || principal_id).
inline Hash128 derive_tenant_salt(std::string_view server_secret, std::string_view principal_id) {
    if (principal_id.empty()) return Hash128{};
    std::vector<int64_t> words;
    words.reserve(server_secret.size() + principal_id.size() + 4);
    words.push_back(0x4B56474F5653414CLL); // domain separator "KVGOVSAL"
    for (unsigned char c : server_secret) words.push_back(static_cast<int64_t>(c));
    words.push_back(0x1F1F1F1FLL);
    for (unsigned char c : principal_id) words.push_back(static_cast<int64_t>(c));
    return blake3_128_chain(Hash128{}, words.data(), static_cast<int>(words.size()));
}

// KVGov Boundary Salting (arXiv:2608.09225):
//   - Blocks strictly inside [0 .. pinned_prefix) remain PUBLIC (shared system+tools across users).
//   - The first block crossing `pinned_prefix` (or block 0 when pinned_prefix == 0) XORs
//     `tenant_salt` into its parent hash, isolating every subsequent private prefix block.
//   - When `tenant_salt.is_zero()`, bit-identical to `blake3_128_chain`.
inline Hash128 blake3_128_chain_salted(
    const Hash128& parent,
    const int64_t* tokens,
    int count,
    int block_end_pos,
    int pinned_prefix,
    const Hash128& tenant_salt
) {
    Hash128 eff_parent = parent;
    if (!tenant_salt.is_zero()) {
        const int block_start_pos = block_end_pos - count;
        if (block_start_pos <= pinned_prefix && pinned_prefix < block_end_pos) {
            eff_parent.hi ^= tenant_salt.hi;
            eff_parent.lo ^= tenant_salt.lo;
        }
    }
    return blake3_128_chain(eff_parent, tokens, count);
}

// Multi-tenant Bearer token registry & scope ACL (uniformly enforced across all memory & chat routes).
// Supports thread-safe live hot-reload via immutable Snapshot swap:
//   - Automatic stat-based reload on (inode, size, mtime_ns) change or SIGHUP
//   - Explicit reload_from_file() for POST /v1/memory/reload_acl
//   - Malformed auto-reloads preserve the last-known-good Snapshot without dropping live traffic.
class LsaAuthRegistry {
public:
    bool enabled() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return static_cast<bool>(snap_);
    }

    void load_from_file(const std::string& path) {
        std::ifstream fin(path);
        if (!fin) {
            throw std::runtime_error("LsaAuthRegistry: failed to open ACL file: " + path);
        }
        nlohmann::json j = nlohmann::json::parse(fin);
        auto next_snap = build_snapshot(j);
        FileStamp st = stat_file(path);

        std::lock_guard<std::mutex> lk(mtx_);
        acl_path_ = path;
        snap_ = std::move(next_snap);
        last_stamp_ = st;
        last_bad_stamp_ = FileStamp{};
        ++generation_;
    }

    void load_from_json(const nlohmann::json& j) {
        auto next_snap = build_snapshot(j);
        std::lock_guard<std::mutex> lk(mtx_);
        acl_path_.clear();
        snap_ = std::move(next_snap);
        last_stamp_ = FileStamp{};
        last_bad_stamp_ = FileStamp{};
        ++generation_;
    }

    // Force an explicit reload from the configured ACL file path.
    // Throws std::runtime_error if no file path is configured or if the new JSON is invalid
    // (preserving the currently active Snapshot untouched on error).
    size_t reload_from_file() {
        std::string path;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            path = acl_path_;
        }
        if (path.empty()) {
            throw std::runtime_error("LsaAuthRegistry: no --memory-acl file path configured");
        }
        std::ifstream fin(path);
        if (!fin) {
            throw std::runtime_error("LsaAuthRegistry: failed to open ACL file: " + path);
        }
        nlohmann::json j = nlohmann::json::parse(fin);
        auto next_snap = build_snapshot(j);
        FileStamp st = stat_file(path);

        size_t count = next_snap->principals.size();
        uint64_t gen = 0;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            snap_ = std::move(next_snap);
            last_stamp_ = st;
            last_bad_stamp_ = FileStamp{};
            gen = ++generation_;
        }
        std::fprintf(stderr, "[nefon-serve] LSA auth ACL reloaded (%zu principals, gen=%llu) from %s\n",
                     count, static_cast<unsigned long long>(gen), path.c_str());
        return count;
    }

    // Non-throwing automatic hot-reload when the on-disk ACL file's (inode, size, mtime_ns) changes
    // or SIGHUP sets g_lsa_acl_reload_requested. Keeps last-known-good Snapshot on parse/validation errors.
    bool maybe_reload_if_changed() const noexcept {
        try {
            const bool sighup = g_lsa_acl_reload_requested.exchange(false, std::memory_order_acq_rel);
            std::string path;
            FileStamp prev_stamp;
            FileStamp prev_bad;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (acl_path_.empty()) return false;
                path = acl_path_;
                prev_stamp = last_stamp_;
                prev_bad = last_bad_stamp_;
            }

            const FileStamp cur = stat_file(path);
            if (!sighup) {
                if (!cur.valid || cur == prev_stamp || cur == prev_bad) {
                    return false;
                }
            } else if (!cur.valid) {
                return false;
            }

            std::lock_guard<std::mutex> lk(mtx_);
            if (!sighup && (cur == last_stamp_ || cur == last_bad_stamp_)) {
                return false;
            }
            try {
                std::ifstream fin(acl_path_);
                if (!fin) {
                    throw std::runtime_error("failed to open " + acl_path_);
                }
                nlohmann::json j = nlohmann::json::parse(fin);
                auto next_snap = build_snapshot(j);
                const size_t count = next_snap->principals.size();
                snap_ = std::move(next_snap);
                last_stamp_ = stat_file(acl_path_);
                last_bad_stamp_ = FileStamp{};
                const uint64_t gen = ++generation_;
                std::fprintf(stderr, "[nefon-serve] LSA auth ACL hot-reloaded (%zu principals, gen=%llu) from %s\n",
                             count, static_cast<unsigned long long>(gen), acl_path_.c_str());
                return true;
            } catch (const std::exception& e) {
                last_bad_stamp_ = cur;
                std::fprintf(stderr, "[nefon-serve] WARNING: LSA auth ACL hot-reload skipped (keeping active ACL): %s\n",
                             e.what());
                return false;
            }
        } catch (...) {
            return false;
        }
    }

    Hash128 unauth_salt() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return snap_ ? snap_->unauth_salt : Hash128{};
    }

    // Parse "Authorization: Bearer <token>" and return an aliasing shared_ptr to the matching
    // immutable PrincipalPolicy (keeping its Snapshot alive across concurrent reloads), or nullptr.
    std::shared_ptr<const PrincipalPolicy> authenticate_header(std::string_view auth_header) const noexcept {
        maybe_reload_if_changed();
        std::shared_ptr<const Snapshot> snap;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            snap = snap_;
        }
        if (!snap) return nullptr;
        constexpr std::string_view kPrefix = "Bearer ";
        if (auth_header.size() <= kPrefix.size()) return nullptr;
        // Case-insensitive "bearer " check
        for (size_t i = 0; i < kPrefix.size(); ++i) {
            char c1 = auth_header[i];
            char c2 = kPrefix[i];
            if (c1 >= 'A' && c1 <= 'Z') c1 = static_cast<char>(c1 - 'A' + 'a');
            if (c2 >= 'A' && c2 <= 'Z') c2 = static_cast<char>(c2 - 'A' + 'a');
            if (c1 != c2) return nullptr;
        }
        std::string_view tok = auth_header.substr(kPrefix.size());
        while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\r' || tok.back() == '\n')) {
            tok.remove_suffix(1);
        }
        const PrincipalPolicy* matched = nullptr;
        for (const auto& p : snap->principals) {
            if (lsa_ct_equal(tok, p.token)) {
                matched = &p;
            }
        }
        if (!matched) return nullptr;
        return std::shared_ptr<const PrincipalPolicy>(snap, matched);
    }

    // Check whether `scope` is an ephemeral session scope owned by `p`:
    //   format: "session:<principal_id>:<session_slug>" where session_slug is [A-Za-z0-9_.-]{1,128}.
    static bool is_owned_session_scope(const PrincipalPolicy& p, std::string_view scope) noexcept {
        if (p.principal_id.empty()) return false;
        constexpr std::string_view kPrefix = "session:";
        if (scope.size() <= kPrefix.size() + p.principal_id.size() + 1) return false;
        if (scope.substr(0, kPrefix.size()) != kPrefix) return false;
        if (scope.substr(kPrefix.size(), p.principal_id.size()) != p.principal_id) return false;
        if (scope[kPrefix.size() + p.principal_id.size()] != ':') return false;
        std::string_view slug = scope.substr(kPrefix.size() + p.principal_id.size() + 1);
        if (slug.empty() || slug.size() > 128 || slug == "." || slug == "..") return false;
        for (char c : slug) {
            const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                            (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
            if (!ok) return false;
        }
        return true;
    }

    static bool can_read(const PrincipalPolicy& p, const std::string& scope) noexcept {
        return p.read_scope_set.find(scope) != p.read_scope_set.end() || is_owned_session_scope(p, scope);
    }

    static bool can_write(const PrincipalPolicy& p, const std::string& scope) noexcept {
        return p.write_scope == scope || is_owned_session_scope(p, scope);
    }

    // Ephemeral `session:<principal_id>:*` scopes (and explicitly `ephemeral: true` benchmark principal
    // write_scopes) may be dropped; permanent private/shared scopes are strictly protected.
    static bool can_drop_scope(const PrincipalPolicy& p, std::string_view scope) noexcept {
        return is_owned_session_scope(p, scope) || (p.ephemeral && p.write_scope == scope);
    }

    // Validate requested read scopes against policy; if requested is empty, returns all allowed read_scopes.
    // Returns false if any requested scope is forbidden.
    static bool resolve_read_scopes(
        const PrincipalPolicy& p,
        const std::vector<std::string>& requested,
        std::vector<std::string>& out_scopes
    ) {
        out_scopes.clear();
        if (requested.empty()) {
            out_scopes = p.read_scopes;
            return true;
        }
        for (const auto& s : requested) {
            if (!can_read(p, s)) return false;
            out_scopes.push_back(s);
        }
        return true;
    }

    size_t num_principals() const noexcept {
        maybe_reload_if_changed();
        std::lock_guard<std::mutex> lk(mtx_);
        return snap_ ? snap_->principals.size() : 0;
    }

    uint64_t generation() const noexcept {
        maybe_reload_if_changed();
        std::lock_guard<std::mutex> lk(mtx_);
        return generation_;
    }

    bool has_acl_file() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return !acl_path_.empty();
    }

private:
    struct Snapshot {
        std::string server_secret;
        Hash128 unauth_salt{};
        std::vector<PrincipalPolicy> principals;
        std::unordered_map<std::string, size_t> by_id;
    };

    struct FileStamp {
        bool valid = false;
        uint64_t dev = 0;
        uint64_t ino = 0;
        int64_t size = 0;
        int64_t mtime_sec = 0;
        int64_t mtime_nsec = 0;

        bool operator==(const FileStamp& o) const noexcept {
            return valid == o.valid && dev == o.dev && ino == o.ino &&
                   size == o.size && mtime_sec == o.mtime_sec && mtime_nsec == o.mtime_nsec;
        }
        bool operator!=(const FileStamp& o) const noexcept { return !(*this == o); }
    };

    static FileStamp stat_file(const std::string& path) noexcept {
        FileStamp fs{};
        struct stat st{};
        if (::stat(path.c_str(), &st) == 0) {
            fs.valid = true;
            fs.dev = static_cast<uint64_t>(st.st_dev);
            fs.ino = static_cast<uint64_t>(st.st_ino);
            fs.size = static_cast<int64_t>(st.st_size);
#if defined(__APPLE__)
            fs.mtime_sec = static_cast<int64_t>(st.st_mtimespec.tv_sec);
            fs.mtime_nsec = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
            fs.mtime_sec = static_cast<int64_t>(st.st_mtim.tv_sec);
            fs.mtime_nsec = static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
        }
        return fs;
    }

    static std::shared_ptr<Snapshot> build_snapshot(const nlohmann::json& j) {
        auto snap = std::make_shared<Snapshot>();
        snap->server_secret = j.value("server_secret", std::string("nefon-lsa-default-secret"));
        const auto& pmap = j.at("principals");
        if (!pmap.is_object() || pmap.empty()) {
            throw std::runtime_error("LsaAuthRegistry: 'principals' must be a non-empty object");
        }
        snap->principals.reserve(pmap.size());
        for (auto it = pmap.begin(); it != pmap.end(); ++it) {
            PrincipalPolicy pol;
            pol.principal_id = it.key();
            pol.token        = it.value().at("token").get<std::string>();
            pol.write_scope  = it.value().at("write_scope").get<std::string>();
            pol.ephemeral    = it.value().value("ephemeral", false);
            for (const auto& rs : it.value().at("read_scopes")) {
                std::string s = rs.get<std::string>();
                if (pol.read_scope_set.insert(s).second) {
                    pol.read_scopes.push_back(std::move(s));
                }
            }
            if (pol.token.empty() || pol.write_scope.empty()) {
                throw std::runtime_error("LsaAuthRegistry: empty token or write_scope for " + pol.principal_id);
            }
            pol.tenant_salt = derive_tenant_salt(snap->server_secret, pol.principal_id);
            snap->principals.push_back(std::move(pol));
        }
        for (size_t i = 0; i < snap->principals.size(); ++i) {
            snap->by_id[snap->principals[i].principal_id] = i;
        }
        snap->unauth_salt = derive_tenant_salt(snap->server_secret, "__unauth__");
        return snap;
    }

    mutable std::mutex mtx_;
    std::string acl_path_;
    mutable std::shared_ptr<const Snapshot> snap_;
    mutable FileStamp last_stamp_{};
    mutable FileStamp last_bad_stamp_{};
    mutable uint64_t generation_ = 0;
};

} // namespace hf
