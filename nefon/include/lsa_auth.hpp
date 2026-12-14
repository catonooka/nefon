#pragma once

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "json.hpp"
#include "prefix_hash.hpp"
#include "prefix_ring_cache.cuh"

namespace hf {

struct PrincipalPolicy {
    std::string principal_id;
    std::string token;
    std::string write_scope;
    std::vector<std::string> read_scopes;
    std::unordered_set<std::string> read_scope_set;
    Hash128 tenant_salt{};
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
class LsaAuthRegistry {
public:
    bool enabled() const noexcept { return enabled_; }

    void load_from_file(const std::string& path) {
        std::ifstream fin(path);
        if (!fin) {
            throw std::runtime_error("LsaAuthRegistry: failed to open ACL file: " + path);
        }
        nlohmann::json j = nlohmann::json::parse(fin);
        load_from_json(j);
    }

    void load_from_json(const nlohmann::json& j) {
        principals_.clear();
        by_id_.clear();
        server_secret_ = j.value("server_secret", std::string("nefon-lsa-default-secret"));
        const auto& pmap = j.at("principals");
        if (!pmap.is_object() || pmap.empty()) {
            throw std::runtime_error("LsaAuthRegistry: 'principals' must be a non-empty object");
        }
        principals_.reserve(pmap.size());
        for (auto it = pmap.begin(); it != pmap.end(); ++it) {
            PrincipalPolicy pol;
            pol.principal_id = it.key();
            pol.token        = it.value().at("token").get<std::string>();
            pol.write_scope  = it.value().at("write_scope").get<std::string>();
            for (const auto& rs : it.value().at("read_scopes")) {
                std::string s = rs.get<std::string>();
                if (pol.read_scope_set.insert(s).second) {
                    pol.read_scopes.push_back(std::move(s));
                }
            }
            if (pol.token.empty() || pol.write_scope.empty()) {
                throw std::runtime_error("LsaAuthRegistry: empty token or write_scope for " + pol.principal_id);
            }
            pol.tenant_salt = derive_tenant_salt(server_secret_, pol.principal_id);
            principals_.push_back(std::move(pol));
        }
        for (size_t i = 0; i < principals_.size(); ++i) {
            by_id_[principals_[i].principal_id] = i;
        }
        unauth_salt_ = derive_tenant_salt(server_secret_, "__unauth__");
        enabled_ = true;
    }

    Hash128 unauth_salt() const noexcept { return unauth_salt_; }

    // Parse "Authorization: Bearer <token>" and return matching PrincipalPolicy or nullptr.
    const PrincipalPolicy* authenticate_header(std::string_view auth_header) const noexcept {
        if (!enabled_) return nullptr;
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
        for (const auto& p : principals_) {
            if (lsa_ct_equal(tok, p.token)) {
                matched = &p;
            }
        }
        return matched;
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

    // Only ephemeral `session:<principal_id>:*` scopes may ever be dropped; permanent scopes are protected.
    static bool can_drop_scope(const PrincipalPolicy& p, std::string_view scope) noexcept {
        return is_owned_session_scope(p, scope);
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

    size_t num_principals() const noexcept { return principals_.size(); }

private:
    bool enabled_ = false;
    std::string server_secret_;
    Hash128 unauth_salt_{};
    std::vector<PrincipalPolicy> principals_;
    std::unordered_map<std::string, size_t> by_id_;
};

} // namespace hf
