#include "nemochonk_engine.hpp"
#include "nemochonk_synthetic_gguf.hpp"

#include <cuda_runtime.h>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using hf::NemoChonkEngine;
using hf::NemoChonkGraphMode;
using hf::NemoChonkMoeMode;
namespace fs = std::filesystem;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    require(a.size() == b.size(), "logit vector size mismatch");
    float result = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite logit");
        result = std::max(result, std::fabs(a[i] - b[i]));
    }
    return result;
}

bool finite_vector(const std::vector<float>& values) {
    for (float value : values) if (!std::isfinite(value)) return false;
    return true;
}

fs::path scratch_base_dir() {
    if (const char* env_tmp = std::getenv("TMPDIR"); env_tmp && env_tmp[0] != '\0') {
        return fs::path(env_tmp);
    }
    return fs::temp_directory_path();
}

int current_pid() {
#ifdef _WIN32
    return _getpid();
#else
    return static_cast<int>(::getpid());
#endif
}

struct Fixture {
    fs::path root;
    fs::path model;

    Fixture() {
        root = scratch_base_dir() / ("nemochonk_prefix_photon_tmp_" + std::to_string(current_pid()));
        fs::remove_all(root);
        fs::create_directories(root);
        model = root / "synthetic.gguf";
        nemochonk_synthetic::write_model(model);
    }
    ~Fixture() { std::error_code ec; fs::remove_all(root, ec); }

    NemoChonkEngine::Options options() const {
        NemoChonkEngine::Options o;
        o.model_path = model.string();
        o.prefill_batch = 64;
        o.moe_mode = NemoChonkMoeMode::PrefillBorrow;
        o.graph_mode = NemoChonkGraphMode::EagerOnly;
        o.prefill_cache = true;
        o.moe_cache_capacity = 0;
        o.encoder_layers = nemochonk_synthetic::kLayers;
        o.encoder_experts = nemochonk_synthetic::kExperts;
        o.force_cpu = true;
        return o;
    }
};

std::vector<int64_t> tokens(size_t n, int64_t salt = 0) {
    std::vector<int64_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<int64_t>((i * 17 + salt * 31 + 3) % 251);
    return out;
}

void prefix_cache_l2_hit_bit_exact(const Fixture& f) {
    auto o = f.options();
    o.prefix_cache_slots = 4;
    o.prefix_cache_mib = 4;
    o.tenant_salt = 0x1111;
    NemoChonkEngine warm(o);
    auto cold_o = o;
    cold_o.prefix_cache_slots = 0;
    cold_o.tenant_salt = 0;
    NemoChonkEngine cold(cold_o);
    std::atomic_bool cancel{false};
    const auto prefix = tokens(12, 3);
    auto extended = prefix;
    extended.push_back(41);
    extended.push_back(42);
    require(warm.prefill(prefix, cancel) == 0, "cold prefix prefill failed");
    warm.reset();
    const uint64_t tokens_before_warm = warm.stats().tokens_processed;
    require(warm.prefill(extended, cancel) == 0, "warm extended prefill failed");
    require(warm.stats().tokens_processed - tokens_before_warm == 2,
            "L2 hit computed tokens outside the suffix");
    require(warm.stats().prefix_cache_hits == 1, "L2 prefix hit was not observed");
    require(warm.stats().reused_tokens == 12, "L2 hit reused the wrong token count");
    require(cold.prefill(extended, cancel) == 0, "cold full prefill failed");
    require(max_abs_diff(cold.logits_cpu(), warm.logits_cpu()) <= 1e-5f,
            "L2 cache hit is not bit-exact against cold prefill");
}

void prefix_cache_mib_enforces_total_l2_budget(const Fixture& f) {
    auto o = f.options();
    o.prefix_cache_slots = 64;
    o.prefix_cache_mib = 1;
    o.prefix_spill_dir = (f.root / "budget_spill").string();
    NemoChonkEngine engine(o);
    std::atomic_bool cancel{false};

    std::vector<std::vector<int64_t>> prefixes;
    for (int i = 0; i < 8; ++i) {
        auto prefix = tokens(12, 10 + i);
        prefixes.push_back(prefix);
        engine.reset();
        require(engine.prefill(prefix, cancel) == 0, "L2 budget prefix prefill failed");
    }

    // Each synthetic snapshot is below 1 MiB, but together they exceed the
    // configured L2 budget.  The oldest entry must therefore be in L3.
    require(engine.stats().prefix_cache_bytes > 0 &&
                engine.stats().prefix_cache_bytes <= (o.prefix_cache_mib << 20),
            "prefix_cache_bytes exceeded configured L2 budget");
    engine.reset();
    auto extended = prefixes.front();
    extended.push_back(99);
    const uint64_t tokens_before = engine.stats().tokens_processed;
    require(engine.prefill(extended, cancel) == 0, "L3 budget reload failed");
    require(engine.stats().tokens_processed - tokens_before == 1,
            "L2 budget eviction recomputed the cached prefix");
    require(engine.stats().prefix_cache_hits == 1, "budgeted prefix was not reused");
    require(engine.stats().prefix_l3_hits == 1, "total L2 budget did not spill to L3");

    auto cold_o = o;
    cold_o.prefix_cache_slots = 0;
    cold_o.prefix_spill_dir.clear();
    NemoChonkEngine cold(cold_o);
    require(cold.prefill(extended, cancel) == 0, "cold budget comparison prefill failed");
    require(max_abs_diff(cold.logits_cpu(), engine.logits_cpu()) <= 1e-5f,
            "L3 reload after L2 budget eviction changed logits");
}

void kvgov_tenant_salt_isolation(const Fixture& f) {
    auto o = f.options();
    o.prefix_cache_slots = 4;
    o.prefix_cache_mib = 4;
    o.tenant_salt = 0x1111;
    NemoChonkEngine engine(o);
    const auto p = tokens(8, 1);
    std::atomic_bool cancel{false};
    require(engine.prefill(p, cancel) == 0, "salt prefill failed");
    engine.reset();
    engine.set_tenant_salt(0x2222);
    require(engine.prefill(p, cancel) == 0, "salt isolation prefill failed");
    require(engine.stats().prefix_cache_hits == 0, "tenant salt reused another tenant prefix");
}

void prefix_l3_nvme_spill_and_session_resume(const Fixture& f) {
    auto o = f.options();
    o.prefix_cache_slots = 1;
    o.prefix_cache_mib = 4;
    o.prefix_spill_dir = (f.root / "spill").string();
    o.tenant_salt = 0x3333;
    NemoChonkEngine engine(o);
    std::atomic_bool cancel{false};
    const auto a = tokens(8, 2);
    const auto b = tokens(8, 7);
    require(engine.prefill(a, cancel) == 0, "prefix A prefill failed");
    engine.reset();
    require(engine.prefill(b, cancel) == 0, "prefix B prefill failed");
    require(engine.stats().prefix_l3_spills >= 1, "L2 eviction did not spill to L3");
    engine.reset();
    auto a_ext = a;
    a_ext.push_back(19);
    require(engine.prefill(a_ext, cancel) == 0, "prefix A L3 reload failed");
    require(engine.stats().prefix_l3_hits >= 1, "L3 disk hit was not observed");
    engine.release();
    NemoChonkEngine reloaded(o);
    require(reloaded.prefill(a_ext, cancel) == 0, "L3 restart reload failed");
    require(reloaded.stats().prefix_l3_hits >= 1, "L3 index did not survive engine restart");

    auto session_o = f.options();
    session_o.session_resume_dir = (f.root / "session").string();
    NemoChonkEngine original(session_o);
    require(original.prefill(a_ext, cancel) == 0, "session prefill failed");
    require(original.save_session(), "session save failed");
    // Preserve the pre-decode checkpoint: decode_step also persists the live
    // state, as required for a real restart after generation.
    const fs::path restore_dir = f.root / "session_restore";
    fs::create_directories(restore_dir);
    fs::copy_file(fs::path(session_o.session_resume_dir) / "session.ncs",
                  restore_dir / "session.ncs", fs::copy_options::overwrite_existing);
    const int64_t next = 23;
    require(original.decode_step(next, cancel) == 0, "original session decode failed");
    const auto expected = original.logits_cpu();

    auto restored_o = session_o;
    restored_o.session_resume_dir = restore_dir.string();
    NemoChonkEngine restored(restored_o);
    require(restored.restore_session(), "session restore failed");
    require(restored.decode_step(next, cancel) == 0, "restored session decode failed");
    require(max_abs_diff(expected, restored.logits_cpu()) <= 1e-5f,
            "session resume changed the next-token logits");
}

void photon_post_l2_compression_sanity(const Fixture& f) {
    auto o = f.options();
    o.photon_c = 2;
    o.photon_threshold = 16;
    o.photon_front_exact = 4;
    o.photon_tail_exact = 4;
    NemoChonkEngine engine(o);
    std::atomic_bool cancel{false};
    require(engine.prefill(tokens(40, 4), cancel) == 0, "PHOTON prefill failed");
    require(engine.stats().photon_compressed_tokens == 16, "PHOTON middle span was not pooled");
    require(engine.stats().mqa_kv_len == 24, "PHOTON MQA KV length is not front+pooled+tail");
    require(engine.stats().mqa_kv_len < 40, "PHOTON did not compress MQA KV");
    require(finite_vector(engine.logits_cpu()), "PHOTON produced non-finite logits");
    require(finite_vector(engine.last_hidden_normed_device()), "PHOTON produced non-finite hidden state");
    require(engine.decode_step(29, cancel) == 0, "PHOTON post-compression decode failed");
    require(finite_vector(engine.logits_cpu()), "PHOTON decode produced non-finite logits");

    auto session_o = o;
    session_o.session_resume_dir = (f.root / "photon_session").string();
    NemoChonkEngine original(session_o);
    const auto input = tokens(40, 4);
    require(original.prefill(input, cancel) == 0, "PHOTON session prefill failed");
    require(original.save_session(), "PHOTON session save failed");
    const fs::path restore_dir = f.root / "photon_session_restore";
    fs::create_directories(restore_dir);
    fs::copy_file(fs::path(session_o.session_resume_dir) / "session.ncs",
                  restore_dir / "session.ncs", fs::copy_options::overwrite_existing);
    require(original.decode_step(29, cancel) == 0, "PHOTON original decode failed");
    const auto expected = original.logits_cpu();
    session_o.session_resume_dir = restore_dir.string();
    NemoChonkEngine restored(session_o);
    require(restored.restore_session(), "PHOTON session restore failed");
    require(restored.decode_step(29, cancel) == 0, "PHOTON restored decode failed");
    require(max_abs_diff(expected, restored.logits_cpu()) <= 1e-5f,
            "PHOTON session resume changed the next-token logits");
}

void prefix_cache_mib_only_and_l3_survives_mib_change(const Fixture& f) {
    auto o = f.options();
    o.prefix_cache_slots = 0;
    o.prefix_cache_mib = 1;
    o.ssd_kv_dir = (f.root / "mib_only_spill").string();
    NemoChonkEngine engine(o);
    std::atomic_bool cancel{false};

    std::vector<std::vector<int64_t>> prefixes;
    for (int i = 0; i < 8; ++i) {
        auto p = tokens(12, 30 + i);
        prefixes.push_back(p);
        engine.reset();
        require(engine.prefill(p, cancel) == 0, "mib-only prefix prefill failed");
    }
    require(engine.stats().prefix_l3_spills >= 1,
            "prefix_cache_mib-only mode (slots=0) did not activate L2/L3 cache");
    engine.release();

    // Reopen the same L3 spill directory with a different L2 MiB budget.
    // L3 slot size must NOT be coupled to L2 MiB budget.
    auto o2 = o;
    o2.prefix_cache_mib = 4;
    NemoChonkEngine reopened(o2);
    auto ext = prefixes.front();
    ext.push_back(77);
    const uint64_t before = reopened.stats().tokens_processed;
    require(reopened.prefill(ext, cancel) == 0, "reopened L3 prefill failed");
    require(reopened.stats().prefix_l3_hits >= 1,
            "L3 disk entries were invalidated when prefix_cache_mib changed");
    require(reopened.stats().tokens_processed - before == 1,
            "reopened L3 reload recomputed cached prefix tokens");

    auto cold_o = f.options();
    NemoChonkEngine cold(cold_o);
    require(cold.prefill(ext, cancel) == 0, "cold mib-change comparison failed");
    require(max_abs_diff(cold.logits_cpu(), reopened.logits_cpu()) <= 1e-5f,
            "reopened L3 reload diverged from cold prefill");
}

void prefix_cache_live_extension_and_no_duplicate_l3_spill(const Fixture& f) {
    auto o = f.options();
    o.prefix_cache_slots = 4;
    o.prefix_cache_mib = 4;
    NemoChonkEngine engine(o);
    std::atomic_bool cancel{false};

    auto base = tokens(8, 5);
    require(engine.prefill(base, cancel) == 0, "live base prefill failed");
    require(engine.decode_step(41, cancel) == 0, "live decode 1 failed");
    require(engine.decode_step(42, cancel) == 0, "live decode 2 failed");

    auto extended = base;
    extended.push_back(41);
    extended.push_back(42);
    extended.push_back(43);
    const uint64_t before = engine.stats().tokens_processed;
    require(engine.prefill(extended, cancel) == 0, "live extension prefill failed");
    require(engine.stats().tokens_processed - before == 1,
            "prefix cache rolled back longer live state to shorter L2 snapshot");

    // Verify re-evicting an entry that already exists in L3 does not duplicate spills.
    auto o_l3 = f.options();
    o_l3.prefix_cache_slots = 1;
    o_l3.prefix_cache_mib = 4;
    o_l3.prefix_spill_dir = (f.root / "dedup_spill").string();
    NemoChonkEngine l3eng(o_l3);
    const auto a = tokens(8, 11);
    const auto b = tokens(8, 12);
    require(l3eng.prefill(a, cancel) == 0, "dedup A prefill failed");
    l3eng.reset();
    require(l3eng.prefill(b, cancel) == 0, "dedup B prefill failed");
    require(l3eng.stats().prefix_l3_spills == 1, "expected exactly 1 spill for A");
    l3eng.reset();
    auto a_ext = a;
    a_ext.push_back(55);
    require(l3eng.prefill(a_ext, cancel) == 0, "dedup A_ext prefill failed");
    require(l3eng.stats().prefix_l3_hits == 1, "expected L3 hit on A");
    // B spills when A reloads into L2, then A is evicted when A_ext is stored — A is already in L3!
    require(l3eng.stats().prefix_l3_spills == 2,
            "duplicate L3 spill occurred for already-spilled entry");
}

void kvgov_l3_isolation_and_pinned_prefix_boundary(const Fixture& f) {
    // 1. L3 cross-tenant isolation
    auto o = f.options();
    o.prefix_cache_slots = 1;
    o.prefix_cache_mib = 4;
    o.prefix_spill_dir = (f.root / "kvgov_l3_spill").string();
    o.tenant_salt = 0xAAAA;
    NemoChonkEngine engine(o);
    std::atomic_bool cancel{false};
    const auto a = tokens(8, 21);
    const auto b = tokens(8, 22);
    require(engine.prefill(a, cancel) == 0, "kvgov L3 A failed");
    engine.reset();
    require(engine.prefill(b, cancel) == 0, "kvgov L3 B failed");
    require(engine.stats().prefix_l3_spills >= 1, "kvgov L3 A did not spill");
    engine.reset();
    engine.set_tenant_salt(0xBBBB);
    require(engine.prefill(a, cancel) == 0, "kvgov L3 other tenant failed");
    require(engine.stats().prefix_cache_hits == 0 && engine.stats().prefix_l3_hits == 0,
            "cross-tenant hit leaked via L3 spill");

    // 2. KVGov pinned public prefix boundary: [0..8) is shared, >8 is tenant-isolated.
    auto op = f.options();
    op.prefix_cache_slots = 4;
    op.prefix_cache_mib = 4;
    op.tenant_salt = 0x1111;
    op.kvgov_pinned_prefix = 8;
    NemoChonkEngine pinned_eng(op);
    const auto sys_prefix = tokens(8, 40);
    auto full = sys_prefix;
    full.push_back(71);
    full.push_back(72);
    full.push_back(73);
    full.push_back(74);
    require(pinned_eng.prefill(sys_prefix, cancel) == 0, "pinned shared prefix failed");
    pinned_eng.reset();
    require(pinned_eng.prefill(full, cancel) == 0, "pinned tenant A full failed");
    pinned_eng.reset();
    pinned_eng.set_tenant_salt(0x2222);
    const uint64_t before = pinned_eng.stats().tokens_processed;
    require(pinned_eng.prefill(full, cancel) == 0, "pinned tenant B full failed");
    // Tenant B must reuse ONLY the 8-token public pinned prefix, NOT tenant A's 12-token full prompt!
    require(pinned_eng.stats().reused_tokens == 8,
            "KVGov pinned_prefix did not share public prefix or leaked private suffix");
    require(pinned_eng.stats().tokens_processed - before == 4,
            "KVGov pinned_prefix computed wrong number of private suffix tokens");
}

void session_resume_metadata_and_corruption_rejection(const Fixture& f) {
    auto o = f.options();
    o.session_resume_dir = (f.root / "sess_meta").string();
    NemoChonkEngine orig(o);
    std::atomic_bool cancel{false};
    require(orig.prefill(tokens(10, 9), cancel) == 0, "sess meta prefill failed");
    require(orig.stats().mqa_kv_len == 10, "orig mqa_kv_len wrong");
    require(orig.save_session(), "sess meta save failed");
    const auto saved_logits = orig.logits_cpu();

    orig.reset();
    require(orig.stats().mqa_kv_len == 0, "reset() did not clear stats().mqa_kv_len");

    NemoChonkEngine restored(o);
    require(restored.stats().session_resume_hits == 1, "auto session resume on load failed");
    require(restored.stats().mqa_kv_len == 10,
            "restore_session() did not sync stats().mqa_kv_len");

    // Corrupt session file must be rejected cleanly without clobbering live state.
    const fs::path bad_dir = f.root / "sess_corrupt";
    fs::create_directories(bad_dir);
    {
        std::ofstream bad(bad_dir / "session.ncs", std::ios::binary | std::ios::trunc);
        const char garbage[] = "CORRUPT_HEADER_BYTES";
        bad.write(garbage, sizeof(garbage));
    }
    const uint64_t misses_before = restored.stats().session_resume_misses;
    require(!restored.restore_session(bad_dir.string()),
            "corrupted session file was accepted");
    require(restored.stats().session_resume_misses == misses_before + 1,
            "corrupted session did not increment session_resume_misses");
    require(restored.seq_len() == 10 && restored.stats().mqa_kv_len == 10,
            "rejected restore_session clobbered live state");
    require(max_abs_diff(saved_logits, restored.logits_cpu()) <= 1e-6f,
            "rejected restore_session clobbered logits");
}

void photon_c2_c4_c8_coexistence_and_cancel(const Fixture& f) {
    std::atomic_bool cancel{false};

    // 1. PHOTON + Prefix Cache coexistence: prompts shorter than threshold MUST use prefix cache.
    auto oc = f.options();
    oc.prefix_cache_slots = 4;
    oc.prefix_cache_mib = 4;
    oc.photon_c = 2;
    oc.photon_threshold = 24;
    oc.photon_front_exact = 4;
    oc.photon_tail_exact = 4;
    NemoChonkEngine coex(oc);
    const auto short_p = tokens(12, 6);
    auto short_ext = short_p;
    short_ext.push_back(61);
    short_ext.push_back(62);
    require(coex.prefill(short_p, cancel) == 0, "coex short prefix failed");
    coex.reset();
    const uint64_t before = coex.stats().tokens_processed;
    require(coex.prefill(short_ext, cancel) == 0, "coex short ext failed");
    require(coex.stats().prefix_cache_hits == 1 && coex.stats().reused_tokens == 12,
            "PHOTON enabled disabled prefix cache for sub-threshold prompts");
    require(coex.stats().tokens_processed - before == 2,
            "sub-threshold prompt with PHOTON recomputed cached prefix");

    // 2. C = 4 and C = 8 compression ratios on 40 tokens (front=4, mid=32, tail=4).
    for (int c : {4, 8}) {
        auto op = f.options();
        op.photon_c = c;
        op.photon_threshold = 16;
        op.photon_front_exact = 4;
        op.photon_tail_exact = 4;
        NemoChonkEngine eng(op);
        require(eng.prefill(tokens(40, c), cancel) == 0, "PHOTON C=4/8 prefill failed");
        const size_t expected_pooled = static_cast<size_t>(32 / c);
        require(eng.stats().photon_compressed_tokens == expected_pooled,
                "PHOTON C=4/8 compressed token count mismatch");
        require(eng.stats().mqa_kv_len == 8 + expected_pooled,
                "PHOTON C=4/8 MQA KV len mismatch");
        require(finite_vector(eng.logits_cpu()), "PHOTON C=4/8 non-finite logits");
        require(eng.decode_step(17, cancel) == 0, "PHOTON C=4/8 decode failed");
        require(finite_vector(eng.logits_cpu()), "PHOTON C=4/8 decode non-finite logits");
    }

    // 3. Cancellation leaves clean state.
    auto ocan = f.options();
    ocan.photon_c = 2;
    ocan.photon_threshold = 16;
    NemoChonkEngine ceng(ocan);
    cancel.store(true);
    require(ceng.prefill(tokens(40, 8), cancel) == -2, "PHOTON cancel did not return -2");
    require(ceng.seq_len() == 0 && ceng.stats().mqa_kv_len == 0,
            "PHOTON cancel left dirty state");
    cancel.store(false);
    require(ceng.prefill(tokens(40, 8), cancel) == 0, "PHOTON recovery after cancel failed");
}

void gpu_small_device_prefix_cache_l3_and_session_resume(const Fixture& f) {
    size_t free_before = 0, total_vram = 0;
    require(cudaMemGetInfo(&free_before, &total_vram) == cudaSuccess, "cudaMemGetInfo before failed");

    auto o = f.options();
    o.force_cpu = false;
    o.graph_mode = NemoChonkGraphMode::Unified;
    o.prefix_cache_slots = 1;
    o.prefix_cache_mib = 4;
    o.prefix_spill_dir = (f.root / "gpu_spill").string();
    o.tenant_salt = 0x7777;
    NemoChonkEngine gpu_eng(o);

    size_t free_live = 0;
    require(cudaMemGetInfo(&free_live, &total_vram) == cudaSuccess, "cudaMemGetInfo live failed");
    const size_t vram_delta = free_before > free_live ? (free_before - free_live) : 0;
    std::cout << "nemochonk_prefix_photon: GPU small_device vram_bytes="
              << (gpu_eng.stats().vram_bytes / (1024.0 * 1024.0)) << " MiB, live_free_delta="
              << (vram_delta / (1024.0 * 1024.0)) << " MiB\n";
    require(gpu_eng.stats().vram_bytes > 0, "GPU small_device was bypassed when prefix cache enabled");
    require(gpu_eng.stats().vram_bytes < (48ULL << 20), "GPU vram_bytes exceeded 48 MiB budget");
    require(vram_delta < (48ULL << 20), "live GPU free-memory delta exceeded 48 MiB budget");

    std::atomic_bool cancel{false};
    const auto a = tokens(12, 3);
    const auto b = tokens(12, 4);
    auto a_ext = a;
    a_ext.push_back(41);
    a_ext.push_back(42);

    // Cold GPU reference
    auto cold_o = o;
    cold_o.prefix_cache_slots = 0;
    cold_o.prefix_cache_mib = 0;
    cold_o.prefix_spill_dir.clear();
    cold_o.tenant_salt = 0;
    NemoChonkEngine cold_gpu(cold_o);
    require(cold_gpu.stats().vram_bytes > 0, "cold GPU small_device not active");
    require(cold_gpu.prefill(a_ext, cancel) == 0, "cold GPU prefill failed");
    const auto cold_logits = cold_gpu.logits_cpu();
    require(cold_gpu.decode_step(43, cancel) == 0, "cold GPU decode failed");
    const auto cold_decode_logits = cold_gpu.logits_cpu();
    cold_gpu.release();

    // Warm GPU L2 hit
    require(gpu_eng.prefill(a, cancel) == 0, "GPU prefix A prefill failed");
    gpu_eng.reset();
    const uint64_t t0 = gpu_eng.stats().tokens_processed;
    require(gpu_eng.prefill(a_ext, cancel) == 0, "GPU L2 warm prefill failed");
    require(gpu_eng.stats().prefix_cache_hits == 1 && gpu_eng.stats().reused_tokens == 12,
            "GPU L2 hit not recorded");
    require(gpu_eng.stats().tokens_processed - t0 == 2, "GPU L2 hit computed non-suffix tokens");
    require(max_abs_diff(cold_logits, gpu_eng.logits_cpu()) <= 1e-5f,
            "GPU L2 warm logits diverged from cold GPU");

    // Evict A_ext with B -> spill -> reload A from L3
    gpu_eng.reset();
    require(gpu_eng.prefill(b, cancel) == 0, "GPU prefix B prefill failed");
    require(gpu_eng.stats().prefix_l3_spills >= 1, "GPU L2 eviction did not spill to L3");
    gpu_eng.reset();
    require(gpu_eng.prefill(a_ext, cancel) == 0, "GPU L3 reload failed");
    require(gpu_eng.stats().prefix_l3_hits >= 1, "GPU L3 hit not recorded");
    require(max_abs_diff(cold_logits, gpu_eng.logits_cpu()) <= 1e-5f,
            "GPU L3 reloaded logits diverged from cold GPU");

    // Explicit GPU save_session -> fresh GPU engine restore_session -> Unified CUDA Graph decode!
    const fs::path gpu_sess_dir = f.root / "gpu_session";
    require(gpu_eng.save_session(gpu_sess_dir.string()), "GPU save_session failed");
    gpu_eng.release();

    auto rest_o = cold_o;
    NemoChonkEngine rest_gpu(rest_o);
    require(rest_gpu.stats().vram_bytes > 0, "restored GPU small_device not active");
    require(rest_gpu.restore_session(gpu_sess_dir.string()), "GPU restore_session failed");
    require(rest_gpu.stats().mqa_kv_len == a_ext.size(), "GPU restored mqa_kv_len mismatch");
    require(rest_gpu.decode_step(43, cancel) == 0, "GPU restored decode failed");
    require(rest_gpu.stats().graph_captures >= 1 && rest_gpu.stats().graph_replays >= 1,
            "GPU restored decode did not execute CUDA graph");
    require(max_abs_diff(cold_decode_logits, rest_gpu.logits_cpu()) <= 1e-5f,
            "GPU restored decode logits diverged from cold GPU");
}

} // namespace

int main() {
    try {
        Fixture f;
        prefix_cache_l2_hit_bit_exact(f);
        prefix_cache_mib_enforces_total_l2_budget(f);
        kvgov_tenant_salt_isolation(f);
        prefix_l3_nvme_spill_and_session_resume(f);
        photon_post_l2_compression_sanity(f);
        prefix_cache_mib_only_and_l3_survives_mib_change(f);
        prefix_cache_live_extension_and_no_duplicate_l3_spill(f);
        kvgov_l3_isolation_and_pinned_prefix_boundary(f);
        session_resume_metadata_and_corruption_rejection(f);
        photon_c2_c4_c8_coexistence_and_cancel(f);
        gpu_small_device_prefix_cache_l3_and_session_resume(f);
        std::cout << "nemochonk_prefix_photon: ALL PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "nemochonk_prefix_photon: " << e.what() << '\n';
        return 1;
    }
}
