#include "nemochonk_engine.hpp"
#include "nemochonk_synthetic_gguf.hpp"

#include <atomic>
#include <cmath>
#include <filesystem>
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

struct Fixture {
    fs::path root;
    fs::path model;

    Fixture() {
        root = fs::current_path() / "nemochonk_prefix_photon_tmp";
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

} // namespace

int main() {
    try {
        Fixture f;
        prefix_cache_l2_hit_bit_exact(f);
        prefix_cache_mib_enforces_total_l2_budget(f);
        kvgov_tenant_salt_isolation(f);
        prefix_l3_nvme_spill_and_session_resume(f);
        photon_post_l2_compression_sanity(f);
        std::cout << "nemochonk_prefix_photon: ALL PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "nemochonk_prefix_photon: " << e.what() << '\n';
        return 1;
    }
}
