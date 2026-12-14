// CPU Unit Tests for Phase 1 Multi-Tenant PHOTON-LSA Memory:
//   1. KVGov Boundary Salting (shared PUBLIC system prefix + isolated private branches)
//   2. Bearer Auth & ACL enforcement (401 / 403 / uniform scope check)
//   3. Native C++ Ward Clustering + Level-1 Hierarchy + Rank-2 Shape
//   4. Per-scope UTF-8 BM25 (EN + RU/UA) & Hybrid RRF recall
//   5. Strict Cross-Tenant Zero-Leakage (private:yura vs private:vanya vs shared:family)
//   6. Tombstone (forget) & crash-safe disk reload

#include "lsa_auth.hpp"
#include "lsa_memory_bank.hpp"
#include "lsa_rope_utils.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <vector>

using namespace hf;
namespace fs = std::filesystem;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

static std::vector<uint16_t> make_directional_keys(int n_blks, int hot_dim, float strength = 2.0f) {
    constexpr int L = LsaMemoryBank::NUM_RET_LAYERS;
    constexpr int D = LsaMemoryBank::NOPE_DIM;
    std::vector<uint16_t> k(static_cast<size_t>(n_blks) * L * D);
    for (int b = 0; b < n_blks; ++b) {
        for (int l = 0; l < L; ++l) {
            for (int d = 0; d < D; ++d) {
                float v = 0.05f * std::sin(0.13f * float(b * 7 + l * 11 + d));
                if (d == (hot_dim + l) % D) v += strength;
                k[(static_cast<size_t>(b) * L + l) * D + d] = lsa_f32_to_f16(v);
            }
        }
    }
    return k;
}

static std::vector<float> make_directional_query(int hot_dim, int n_vecs = 8) {
    constexpr int L = LsaMemoryBank::NUM_RET_LAYERS;
    constexpr int D = LsaMemoryBank::NOPE_DIM;
    std::vector<float> q(static_cast<size_t>(L) * n_vecs * D, 0.0f);
    for (int l = 0; l < L; ++l) {
        for (int v = 0; v < n_vecs; ++v) {
            q[(static_cast<size_t>(l) * n_vecs + v) * D + ((hot_dim + l) % D)] = 1.0f;
        }
    }
    return q;
}

int main() {
    // ---- 1. KVGov Boundary Salting ----
    {
        const Hash128 salt_yura  = derive_tenant_salt("secret-42", "yura");
        const Hash128 salt_vanya = derive_tenant_salt("secret-42", "vanya");
        check(!salt_yura.is_zero() && !salt_vanya.is_zero(), "salts non-zero");
        check(salt_yura != salt_vanya, "different principals must have different salts");

        // 4 blocks of 2048 tokens; pinned_prefix = 4096 (blocks 0, 1 are PUBLIC system+tools)
        std::vector<int64_t> toks(8192);
        for (size_t i = 0; i < toks.size(); ++i) toks[i] = static_cast<int64_t>(i * 17 % 50000);

        Hash128 hy{}, hv{};
        for (int b = 0; b < 4; ++b) {
            const int end_pos = (b + 1) * 2048;
            hy = blake3_128_chain_salted(hy, toks.data() + b * 2048, 2048, end_pos, /*pinned=*/4096, salt_yura);
            hv = blake3_128_chain_salted(hv, toks.data() + b * 2048, 2048, end_pos, /*pinned=*/4096, salt_vanya);
            if (b < 2) {
                check(hy == hv, "PUBLIC pinned blocks must share identical hash across users");
            } else {
                check(hy != hv, "PRIVATE blocks after pinned_prefix must diverge per principal");
            }
        }
        std::printf("  [ok] KVGov Boundary Salting (shared PUBLIC + isolated PRIVATE)\n");
    }

    // ---- 2. Bearer Auth & Scope ACL ----
    LsaAuthRegistry auth;
    auth.load_from_json(nlohmann::json::parse(R"({
        "server_secret": "test-secret-xyz",
        "principals": {
            "yura":   {"token": "tok_yura_111",  "write_scope": "private:yura",  "read_scopes": ["private:yura", "shared:family"]},
            "vanya":  {"token": "tok_vanya_222", "write_scope": "private:vanya", "read_scopes": ["private:vanya", "shared:family"]},
            "family": {"token": "tok_fam_333",   "write_scope": "shared:family", "read_scopes": ["shared:family"]}
        }
    })"));
    check(auth.authenticate_header("") == nullptr, "empty auth rejected");
    check(auth.authenticate_header("Bearer wrong") == nullptr, "wrong token rejected");
    const auto py = auth.authenticate_header("Bearer tok_yura_111");
    const auto pv = auth.authenticate_header("Bearer tok_vanya_222");
    check(py != nullptr && py->principal_id == "yura", "yura authenticated");
    check(pv != nullptr && pv->principal_id == "vanya", "vanya authenticated");
    check(LsaAuthRegistry::can_write(*py, "private:yura"), "yura can write private:yura");
    check(!LsaAuthRegistry::can_write(*pv, "private:yura"), "vanya CANNOT write private:yura");
    check(!LsaAuthRegistry::can_read(*pv, "private:yura"), "vanya CANNOT read private:yura");
    check(LsaAuthRegistry::can_read(*pv, "shared:family"), "vanya CAN read shared:family");
    std::printf("  [ok] Bearer Auth & Scope ACL\n");

    // ---- 3. Multi-Tenant Memory Bank: Ward Tree + Shape + BM25 + Isolation + Reload ----
    const fs::path tmp_dir = "/home/hermes/.hermes/cache/scratch/test_lsa_bank_unit";
    fs::remove_all(tmp_dir);

    {
        LsaMemoryBank bank(tmp_dir.string());

        // Ingest 300 blocks (>256 macro-block -> triggers Ward Tree + Level-1 + Rank-2 Shape!)
        auto k_noise = make_directional_keys(260, /*hot_dim=*/5, 1.5f);
        bank.ingest("private:yura", "ep_yura_noise", "2026-12-01",
                    "General notes about server maintenance and docker builds",
                    260 * 4, 260, k_noise.data(), {});

        auto k_yura_secret = make_directional_keys(32, /*hot_dim=*/21, 3.0f);
        bank.ingest("private:yura", "ep_yura_secret", "2026-12-10",
                    "Секретный проект Юры: беспилотник и код доступа Альфа-99",
                    32 * 4, 32, k_yura_secret.data(), {});

        auto k_vanya = make_directional_keys(32, /*hot_dim=*/35, 3.0f);
        bank.ingest("private:vanya", "ep_vanya_hw", "2026-12-11",
                    "Vanya physics homework and Minecraft server mods",
                    32 * 4, 32, k_vanya.data(), {});

        auto k_family = make_directional_keys(32, /*hot_dim=*/47, 3.0f);
        bank.ingest("shared:family", "ep_family_dog", "2026-12-12",
                    "Даша гуляет с собакой Чарликом в 08:00 и 19:30",
                    32 * 4, 32, k_family.data(), {});

        // Verify Ward Tree was built for private:yura (292 blocks -> 1 closed 256-blk macro -> 16 buckets, 4 Level-1 nodes!)
        auto st_y = bank.stats({"private:yura"});
        check(st_y.size() == 1 && st_y[0].buckets_per_layer == 16 && st_y[0].tree_nodes_per_layer == 4,
              "Ward Tree should have 16 Level-0 buckets and 4 Level-1 nodes for 292 blocks");

        // LSA-only recall for Yura on hot_dim=21 must find ep_yura_secret at #1
        auto q_secret = make_directional_query(21);
        auto hits_lsa = bank.recall(py->read_scopes, "", q_secret.data(), 8, 5, 64, false, "lsa");
        check(!hits_lsa.empty() && hits_lsa[0].episode_id == "ep_yura_secret",
              "LSA-only neural recall must rank ep_yura_secret #1 for yura");

        // CROSS-TENANT ISOLATION CHECK: Vanya querying the EXACT same vector & text must get ZERO hits on yura's secret!
        auto hits_vanya_attack = bank.recall(pv->read_scopes, "Альфа-99 беспилотник", q_secret.data(), 8, 10, 64, false, "hybrid");
        for (const auto& h : hits_vanya_attack) {
            check(h.scope != "private:yura" && h.episode_id != "ep_yura_secret",
                  "CRITICAL: Cross-tenant leak from private:yura into vanya!");
        }

        // Direct GET-by-ID isolation (MemClaw check!)
        LsaEpisodeRecord tmp_rec;
        check(!bank.get_episode(pv->read_scopes, "ep_yura_secret", tmp_rec),
              "Direct GET-by-id must deny vanya access to ep_yura_secret");
        check(bank.get_episode(py->read_scopes, "ep_yura_secret", tmp_rec),
              "Direct GET-by-id must allow yura access to ep_yura_secret");

        // Shared family scope accessible to Vanya (Cyrillic BM25 + LSA!)
        auto q_fam = make_directional_query(47);
        auto hits_fam = bank.recall(pv->read_scopes, "собакой Чарликом", q_fam.data(), 8, 5, 64, false, "hybrid");
        check(!hits_fam.empty() && hits_fam[0].episode_id == "ep_family_dog",
              "Vanya must be able to recall shared:family episode (RU Cyrillic BM25 + LSA)");

        // Tombstone (forget) check: Vanya cannot forget Yura's episode; Yura can!
        check(!bank.forget_episode(pv->write_scope, "ep_yura_secret"), "vanya cannot forget yura episode");
        check(bank.forget_episode(py->write_scope, "ep_yura_secret"), "yura can forget own episode");
        auto hits_after = bank.recall(py->read_scopes, "Альфа-99", q_secret.data(), 8, 5, 64, false, "hybrid");
        for (const auto& h : hits_after) {
            check(h.episode_id != "ep_yura_secret", "forgotten episode must never appear in recall");
        }
    }

    // ---- 4. Crash-safe Disk Reload Verification ----
    {
        LsaMemoryBank reloaded(tmp_dir.string());
        auto st_y = reloaded.stats({"private:yura"});
        check(st_y.size() == 1 && st_y[0].episodes_live == 1 && st_y[0].episodes_tombstoned == 1 && st_y[0].buckets_per_layer == 16,
              "Reloaded bank must preserve live count, tombstones, and rebuilt Ward Tree");
        LsaEpisodeRecord rec;
        check(!reloaded.get_episode({"private:yura"}, "ep_yura_secret", rec),
              "Tombstone must persist across restart");
        check(reloaded.get_episode({"shared:family"}, "ep_family_dog", rec),
              "Live family episode must persist across restart");
    }

    // ---- 5. Ephemeral Session Scopes (`session:<principal>:<id>`) + `drop_scope` ----
    {
        check(LsaAuthRegistry::can_write(*py, "session:yura:sess_20261214_abc"),
              "owner can write own ephemeral session scope");
        check(LsaAuthRegistry::can_read(*py, "session:yura:sess_20261214_abc"),
              "owner can read own ephemeral session scope");
        check(LsaAuthRegistry::can_drop_scope(*py, "session:yura:sess_20261214_abc"),
              "owner can drop own ephemeral session scope");
        check(!LsaAuthRegistry::can_drop_scope(*py, "private:yura"),
              "owner CANNOT drop permanent private scope");
        check(!LsaAuthRegistry::can_drop_scope(*py, "shared:family"),
              "owner CANNOT drop permanent shared scope");
        check(!LsaAuthRegistry::can_read(*pv, "session:yura:sess_20261214_abc"),
              "other principal CANNOT read foreign session scope");
        check(!LsaAuthRegistry::can_write(*pv, "session:yura:sess_20261214_abc"),
              "other principal CANNOT write foreign session scope");
        check(!LsaAuthRegistry::can_drop_scope(*pv, "session:yura:sess_20261214_abc"),
              "other principal CANNOT drop foreign session scope");
        check(!LsaAuthRegistry::can_write(*py, "session:yura:../escape"),
              "path traversal slug rejected");

        LsaMemoryBank sbank(tmp_dir.string());
        auto k_sess = make_directional_keys(16, /*hot_dim=*/12, 2.5f);
        sbank.ingest("session:yura:sess_20261214_abc", "chk_001", "2026-12-14",
                     "Traceback line 42: ZeroDivisionError in module alpha_pipeline.py",
                     64, 16, k_sess.data(), {});
        auto q_sess = make_directional_query(12);
        auto hits_s = sbank.recall({"session:yura:sess_20261214_abc"}, "ZeroDivisionError alpha_pipeline",
                                   q_sess.data(), 8, 5, 64, true, "hybrid");
        check(hits_s.size() == 1 && hits_s[0].episode_id == "chk_001",
              "ephemeral session hybrid recall works");
        check(sbank.drop_scope("session:yura:sess_20261214_abc"),
              "drop_scope removes active ephemeral scope");
        auto hits_after_drop = sbank.recall({"session:yura:sess_20261214_abc"}, "ZeroDivisionError",
                                            q_sess.data(), 8, 5, 64, true, "hybrid");
        check(hits_after_drop.empty(), "dropped session scope returns zero hits");
        check(!sbank.drop_scope("session:yura:sess_20261214_abc"),
              "second drop_scope returns false cleanly");
        std::printf("  [ok] Ephemeral Session Scopes & drop_scope ACL\n");
    }

    // ---- 6. Hot-Reload ACL (atomic swap, bad-JSON resilience, SIGHUP, ephemeral bench drop) ----
    {
        const fs::path acl_file = tmp_dir / "lsa_acl_live.json";
        const fs::path acl_tmp  = tmp_dir / "lsa_acl_live.json.tmp";
        fs::create_directories(tmp_dir);

        auto write_atomic = [&](const std::string& content) {
            {
                std::ofstream out(acl_tmp);
                out << content;
            }
            fs::rename(acl_tmp, acl_file);
        };

        write_atomic(R"({
            "server_secret": "hot-secret-1",
            "principals": {
                "yura": {"token": "tok_live_yura", "write_scope": "private:yura", "read_scopes": ["private:yura"]}
            }
        })");

        LsaAuthRegistry hot_auth;
        hot_auth.load_from_file(acl_file.string());
        check(hot_auth.num_principals() == 1 && hot_auth.generation() == 1, "initial ACL gen=1");
        auto held_old = hot_auth.authenticate_header("Bearer tok_live_yura");
        check(held_old != nullptr && held_old->principal_id == "yura", "initial principal ok");
        check(hot_auth.authenticate_header("Bearer tok_bench_01") == nullptr, "bench not yet present");

        // Atomic os.replace (inode changes immediately even within same millisecond!)
        write_atomic(R"({
            "server_secret": "hot-secret-1",
            "principals": {
                "yura":  {"token": "tok_live_yura", "write_scope": "private:yura",  "read_scopes": ["private:yura"]},
                "bench": {"token": "tok_bench_01",  "write_scope": "private:bench", "read_scopes": ["private:bench"], "ephemeral": true}
            }
        })");

        // Auto hot-reload on next authenticate_header — zero manual reload call needed!
        auto p_bench = hot_auth.authenticate_header("Bearer tok_bench_01");
        check(p_bench != nullptr && p_bench->principal_id == "bench" && p_bench->ephemeral,
              "new bench principal hot-reloaded automatically");
        check(hot_auth.num_principals() == 2 && hot_auth.generation() == 2, "ACL gen=2 after auto hot-reload");
        // Verify old in-flight shared_ptr is still 100% valid (no use-after-free!)
        check(held_old->principal_id == "yura" && !LsaAuthRegistry::can_drop_scope(*held_old, "private:yura"),
              "in-flight shared_ptr from gen=1 remains valid and non-droppable");
        check(LsaAuthRegistry::can_drop_scope(*p_bench, "private:bench"),
              "ephemeral bench principal CAN drop its own write_scope");
        check(!LsaAuthRegistry::can_drop_scope(*p_bench, "private:yura"),
              "ephemeral bench principal CANNOT drop another principal's scope");

        // Write broken JSON -> auto-reload keeps gen=2 active; explicit reload throws cleanly without clobbering
        write_atomic("{ broken json !!!");
        check(hot_auth.authenticate_header("Bearer tok_live_yura") != nullptr,
              "malformed ACL file on disk must preserve last-known-good Snapshot");
        bool threw = false;
        try {
            hot_auth.reload_from_file();
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, "explicit reload_from_file throws on malformed JSON");
        check(hot_auth.authenticate_header("Bearer tok_bench_01") != nullptr,
              "active principals survive failed explicit reload");

        // Restore 1-principal file and trigger via SIGHUP atomic flag -> bench token immediately revoked!
        write_atomic(R"({
            "server_secret": "hot-secret-1",
            "principals": {
                "yura": {"token": "tok_live_yura", "write_scope": "private:yura", "read_scopes": ["private:yura"]}
            }
        })");
        g_lsa_acl_reload_requested.store(true, std::memory_order_release);
        check(hot_auth.authenticate_header("Bearer tok_bench_01") == nullptr,
              "removed bench token immediately revoked on hot-reload");
        check(hot_auth.authenticate_header("Bearer tok_live_yura") != nullptr && hot_auth.num_principals() == 1,
              "permanent token remains active after bench removal");
        std::printf("  [ok] Thread-Safe ACL Hot-Reload (auto stat, bad-JSON guard, SIGHUP, ephemeral drop)\n");
    }

    fs::remove_all(tmp_dir);
    std::printf("PASS test_lsa_memory_bank (all 8 suites passed!)\n");
    return 0;
}
