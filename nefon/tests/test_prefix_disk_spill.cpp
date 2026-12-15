// CPU unit tests + optional throughput check for PrefixDiskSpill (L3 NVMe spillover).
//
// Verifies:
//   1. Async KV + state spill, zero-race pending read, and bit-exact disk round-trip.
//   2. Per-chunk 64-byte exact_mask and ple_last_ids persistence in headers.
//   3. Restart persistence: a freshly constructed PrefixDiskSpill scans headers and recovers entries.
//   4. Disk budget LRU enforcement (evicts oldest files when max_bytes is exceeded).
//   5. Per-prefix PHOTON-DSA FP16 GDN checkpoint write/read/prune.
//
// usage: test_prefix_disk_spill [--dir <path>]   Exit code: 0 = passed, 1 = failed.

#include "prefix_disk_spill.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <vector>

using namespace hf;
namespace fs = std::filesystem;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* what) {
    if (cond) {
        ++g_pass;
        std::printf("  [ok]   %s\n", what);
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what);
    }
}

Hash128 mk_hash(uint64_t seed) {
    return Hash128{seed * 0x9E3779B97F4A7C15ULL + 1ULL, seed * 0xBF58476D1CE4E5B9ULL + 7ULL};
}

std::vector<uint8_t> mk_payload(size_t bytes, uint8_t tag) {
    std::vector<uint8_t> v(bytes);
    for (size_t i = 0; i < bytes; ++i) {
        v[i] = static_cast<uint8_t>((i * 31u + tag * 17u) & 0xFFu);
    }
    return v;
}

} // namespace

int main(int argc, char** argv) {
    std::string base_dir = fs::temp_directory_path().string();
    bool run_bench = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dir" && i + 1 < argc) base_dir = argv[++i];
        else if (a == "--bench") run_bench = true;
    }

    const std::string test_dir = base_dir + "/test_prefix_disk_spill_" + std::to_string(getpid());
    std::printf("== prefix disk spill (%s) ==\n", test_dir.c_str());

    constexpr size_t KV_SZ = 256 * 1024;    // 256 KiB test chunks (fast unit test)
    constexpr size_t ST_SZ = 512 * 1024;    // 512 KiB test state
    constexpr size_t GDN_SZ = 128 * 1024;   // 128 KiB test GDN ckpt

    {
        PrefixDiskSpill sp;
        check(sp.init(test_dir, 4ULL << 20, KV_SZ, ST_SZ), "init() enables L3 spill");

        const Hash128 h1 = mk_hash(1), h2 = mk_hash(2), h3 = mk_hash(3);
        auto kv1 = mk_payload(KV_SZ, 11);
        auto kv2 = mk_payload(KV_SZ, 22);
        auto st2 = mk_payload(ST_SZ, 33);

        PrefixDiskSpill::KvDiskMeta km1{};
        km1.parent_hash = Hash128{};
        km1.prefix_tokens = 2048;
        km1.has_exact_mask = true;
        km1.exact_mask[0] = 0xDEADBEEFCAFEBABEULL;
        km1.exact_mask[7] = 0x0123456789ABCDEFULL;

        PrefixDiskSpill::KvDiskMeta km2{};
        km2.parent_hash = h1;
        km2.prefix_tokens = 4096;
        km2.has_exact_mask = true;

        PrefixDiskSpill::StateDiskMeta sm2{};
        sm2.parent_hash = h1;
        sm2.prefix_tokens = 4096;
        sm2.comp_start = 2048;
        sm2.comp_end = 4096;
        sm2.n_tiles = 3;
        sm2.tiles[0] = 1; sm2.tiles[1] = 5; sm2.tiles[2] = 9;
        sm2.ple_last_ids[0] = 12345;
        sm2.ple_last_ids[1] = 67890;
        sm2.kv_has_exact_mask = true;

        sp.enqueue_kv(h1, km1, kv1.data(), KV_SZ);
        sp.enqueue_kv(h2, km2, kv2.data(), KV_SZ);
        sp.enqueue_state(h2, sm2, st2.data(), ST_SZ);

        // Zero-race read immediately (may hit pending queue or disk)
        std::vector<uint8_t> rd_kv1(KV_SZ, 0);
        PrefixDiskSpill::KvDiskMeta out_km{};
        check(sp.read_kv(h1, rd_kv1.data(), KV_SZ, &out_km) && rd_kv1 == kv1,
              "immediate read_kv() is bit-exact before/during flush");
        check(out_km.has_exact_mask && out_km.exact_mask[0] == 0xDEADBEEFCAFEBABEULL &&
                  out_km.exact_mask[7] == 0x0123456789ABCDEFULL,
              "exact_mask preserved in KvDiskMeta");

        sp.flush();
        check(sp.num_kv_entries() == 2 && sp.num_state_entries() == 1 && sp.l3_spills() >= 3,
              "flush() persists 2 KV + 1 state entries on disk");

        // Per-prefix GDN checkpoint write/read/prune
        auto gdn_a = mk_payload(GDN_SZ, 77);
        auto gdn_b = mk_payload(GDN_SZ, 88);
        check(sp.write_gdn_ckpt(h1, 0, gdn_a.data(), GDN_SZ) &&
                  sp.write_gdn_ckpt(h1, 16128, gdn_b.data(), GDN_SZ),
              "write_gdn_ckpt() writes per-prefix checkpoints");
        std::vector<uint8_t> rd_gdn(GDN_SZ, 0);
        check(sp.read_gdn_ckpt(h1, 16128, rd_gdn.data(), GDN_SZ) && rd_gdn == gdn_b,
              "read_gdn_ckpt() returns bit-exact FP16 GDN checkpoint");
        sp.prune_gdn_ckpts_for_prefix(h1);
        check(!sp.read_gdn_ckpt(h1, 16128, rd_gdn.data(), GDN_SZ),
              "prune_gdn_ckpts_for_prefix() removes all checkpoints for prefix");

        // Ensure unknown hash returns false
        check(!sp.has_kv(h3) && !sp.has_state(h3), "unknown hash misses cleanly");
    }

    // Cross-KV-mode isolation + KVarN KV/State round-trip persistence test
    {
        const Hash128 hk = mk_hash(9001);
        const std::string kvarn_dir = test_dir + "_kvarn";
        fs::remove_all(kvarn_dir);
        {
            PrefixDiskSpill sp_kvarn;
            check(sp_kvarn.init(test_dir, 4ULL << 20, KV_SZ, ST_SZ, /*kv_layout_tag=*/2),
                  "kv-mode isolation: kvarn-k4v4 instance mounts existing int8 dir");
            check(sp_kvarn.num_kv_entries() == 0 && sp_kvarn.num_state_entries() == 0 && !sp_kvarn.has_kv(mk_hash(1)),
                  "kv-mode isolation: int8 KV + state files are skipped under kvarn-k4v4 tag");
        }
        {
            PrefixDiskSpill sp_kw;
            check(sp_kw.init(kvarn_dir, 4ULL << 20, KV_SZ, ST_SZ, /*kv_layout_tag=*/2),
                  "kvarn-k4v4 spill dir initializes cleanly");
            PrefixDiskSpill::KvDiskMeta km{}; km.prefix_tokens = 2048; km.has_exact_mask = true;
            PrefixDiskSpill::StateDiskMeta sm{}; sm.prefix_tokens = 2048; sm.kv_has_exact_mask = true;
            auto kv_k = mk_payload(KV_SZ, 55);
            auto st_k = mk_payload(ST_SZ, 66);
            sp_kw.enqueue_kv(hk, km, kv_k.data(), KV_SZ);
            sp_kw.enqueue_state(hk, sm, st_k.data(), ST_SZ);
            sp_kw.flush();
        }
        {
            PrefixDiskSpill sp_kr;
            check(sp_kr.init(kvarn_dir, 4ULL << 20, KV_SZ, ST_SZ, /*kv_layout_tag=*/2),
                  "kvarn-k4v4 restart mounts same dir");
            std::vector<uint8_t> rd_kv(KV_SZ, 0), rd_st(ST_SZ, 0);
            check(sp_kr.num_kv_entries() == 1 && sp_kr.num_state_entries() == 1 &&
                  sp_kr.read_kv(hk, rd_kv.data(), KV_SZ) && rd_kv == mk_payload(KV_SZ, 55) &&
                  sp_kr.read_state(hk, rd_st.data(), ST_SZ) && rd_st == mk_payload(ST_SZ, 66),
                  "kvarn-k4v4 restart recovers both KV and state bit-exact");
        }
        fs::remove_all(kvarn_dir);
    }

    // Restart persistence test: fresh PrefixDiskSpill mounts same directory
    {
        PrefixDiskSpill sp2;
        check(sp2.init(test_dir, 4ULL << 20, KV_SZ, ST_SZ), "restart: second instance mounts same dir");
        const Hash128 h1 = mk_hash(1), h2 = mk_hash(2);
        check(sp2.num_kv_entries() == 2 && sp2.num_state_entries() == 1,
              "restart: startup header scan recovered 2 KV + 1 state entries");

        std::vector<uint8_t> rd_kv1(KV_SZ, 0), rd_st2(ST_SZ, 0);
        PrefixDiskSpill::KvDiskMeta out_km{};
        PrefixDiskSpill::StateDiskMeta out_sm{};
        check(sp2.read_kv(h1, rd_kv1.data(), KV_SZ, &out_km) && rd_kv1 == mk_payload(KV_SZ, 11) &&
                  out_km.exact_mask[0] == 0xDEADBEEFCAFEBABEULL,
              "restart: KV chunk + exact_mask recovered bit-exact");
        check(sp2.read_state(h2, rd_st2.data(), ST_SZ, &out_sm) && rd_st2 == mk_payload(ST_SZ, 33) &&
                  out_sm.ple_last_ids[0] == 12345 && out_sm.ple_last_ids[1] == 67890 &&
                  out_sm.comp_start == 2048 && out_sm.comp_end == 4096 && out_sm.kv_has_exact_mask,
              "restart: state + ple_last_ids + comp range + kv_has_exact_mask recovered bit-exact");

        // Disk budget LRU eviction test (4 MiB budget, push 20 x 256 KiB = 5 MiB)
        for (uint64_t k = 10; k < 30; ++k) {
            PrefixDiskSpill::KvDiskMeta m{};
            m.prefix_tokens = 2048;
            auto p = mk_payload(KV_SZ, static_cast<uint8_t>(k));
            sp2.enqueue_kv(mk_hash(k), m, p.data(), KV_SZ);
            if ((k % 4) == 0) sp2.flush();
        }
        sp2.flush();
        check(sp2.total_bytes() <= (4ULL << 20), "budget enforcement keeps disk usage <= max_bytes");
        check(sp2.has_kv(mk_hash(29)), "LRU disk eviction retains newest entries");
        sp2.clear();
    }

    if (run_bench) {
        // Real 22.5 MiB chunk throughput benchmark on target NVMe (20 chunks = 450 MiB)
        constexpr size_t REAL_KV = 23592960;
        constexpr size_t REAL_ST = 64552960;
        const std::string bdir = test_dir + "_bench";
        PrefixDiskSpill spb;
        spb.init(bdir, 4ULL << 30, REAL_KV, REAL_ST);
        std::vector<uint8_t> buf(REAL_KV, 0x5A);
        PrefixDiskSpill::KvDiskMeta km{};
        km.prefix_tokens = 2048;

        auto t0 = std::chrono::steady_clock::now();
        constexpr int N = 20;
        for (int i = 0; i < N; ++i) {
            spb.enqueue_kv(mk_hash(1000 + i), km, buf.data(), REAL_KV);
            if ((i % 4) == 3) spb.flush();
        }
        spb.flush();
        auto t1 = std::chrono::steady_clock::now();
        double w_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        auto t2 = std::chrono::steady_clock::now();
        for (int i = 0; i < N; ++i) {
            bool ok = spb.read_kv(mk_hash(1000 + i), buf.data(), REAL_KV, nullptr);
            if (!ok) ++g_fail;
        }
        auto t3 = std::chrono::steady_clock::now();
        double r_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

        double mb = static_cast<double>(N) * static_cast<double>(REAL_KV) / (1024.0 * 1024.0);
        std::printf("  [bench] %d x 22.5 MiB (%.1f MiB): write=%.1f ms (%.2f GB/s), read=%.1f ms (%.2f GB/s)\n",
                    N, mb, w_ms, (mb / 1024.0) / (w_ms / 1000.0), r_ms, (mb / 1024.0) / (r_ms / 1000.0));
        std::printf("  [bench] projected 200K restore (100 chunks = 2.25 GiB): %.0f ms\n", r_ms * (100.0 / N));
        spb.clear();
        std::error_code ec;
        fs::remove_all(bdir, ec);
    }

    std::error_code ec;
    fs::remove_all(test_dir, ec);
    std::printf("== prefix disk spill: %d passed, %d failed ==\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
