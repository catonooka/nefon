#include "nemochonk_engine.hpp"
#include "nemochonk_synthetic_gguf.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using hf::NemoChonkEngine;

NemoChonkEngine::Options options_for(const std::string& path, int slots,
                                     hf::NemoChonkGraphMode graph_mode = hf::NemoChonkGraphMode::EagerOnly) {
    NemoChonkEngine::Options o;
    o.model_path = path;
    o.prefill_batch = 9;
    o.graph_mode = graph_mode;
    o.prefill_cache = false;
    o.encoder_layers = 6;
    o.encoder_experts = 8;
    o.max_batch_slots = slots;
    o.force_cpu = false;
    return o;
}

bool close_vector(const std::string& label, const std::vector<float>& got,
                  const std::vector<float>& want, double tolerance = 2e-2) {
    if (got.size() != want.size()) {
        std::cerr << "FAIL: " << label << " size mismatch\n";
        return false;
    }
    double error = 0.0;
    for (size_t i = 0; i < got.size(); ++i)
        error = std::max(error, std::fabs(double(got[i]) - double(want[i])));
    if (error > tolerance) {
        std::cerr << "FAIL: " << label << " max_abs_err=" << error << "\n";
        size_t reported = 0;
        size_t different = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double delta = std::fabs(double(got[i]) - double(want[i]));
            if (delta > 1e-5) ++different;
            if (delta > 1e-5 && reported < 12) {
                std::cerr << "  idx " << i << " got=" << got[i] << " want=" << want[i]
                          << " delta=" << delta << "\n";
                ++reported;
            }
        }
        std::cerr << "  differing elements (>1e-5): " << different << "/" << got.size() << "\n";
        return false;
    }
    return true;
}

int argmax(const std::vector<float>& values) {
    return static_cast<int>(std::max_element(values.begin(), values.end()) - values.begin());
}

bool test_parity_and_recycle(const std::string& path) {
    const std::vector<std::vector<int64_t>> prompts = {
        {1, 2, 3, 4, 5},
        {2, 3, 4, 5, 6, 7, 8, 9, 10},
        {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    };
    std::atomic_bool cancel{false};

    size_t free_before = 0, total_vram = 0;
    cudaDeviceSynchronize();
    cudaMemGetInfo(&free_before, &total_vram);

    NemoChonkEngine batch;
    batch.load(options_for(path, 3));
    if (batch.max_batch_slots() != 3) {
        std::cerr << "FAIL: expected max_batch_slots() == 3\n";
        return false;
    }
    for (int slot = 0; slot < 3; ++slot) {
        if (batch.prefill_slot(slot, prompts[slot], cancel) != 0) {
            std::cerr << "FAIL: batch prefill slot " << slot << "\n";
            return false;
        }
    }

    // Exercise a smaller B=2 step first (followed by B=3 steps) to verify
    // BatchMoeState sizes its buffers for max_batch_slots rather than the first B.
    std::vector<NemoChonkEngine> refs;
    refs.reserve(3);
    std::vector<int64_t> pending(3);
    for (int slot = 0; slot < 3; ++slot) {
        refs.emplace_back();
        auto ro = options_for(path, 1);
        ro.force_cpu = true;  // deterministic reference oracle; saves 3x GPU arenas under compute-sanitizer
        refs.back().load(ro);
        if (refs.back().prefill(prompts[slot], cancel) != 0) return false;
        pending[slot] = slot + 16;
    }

    {
        std::vector<std::vector<float>> warmup_logits;
        if (batch.decode_batch({2, 0}, {pending[2], pending[0]}, warmup_logits, cancel) != 0 ||
            warmup_logits.size() != 2) {
            std::cerr << "FAIL: initial B=2 non-sorted decode_batch\n";
            return false;
        }
        const int slots2[2] = {2, 0};
        for (int i = 0; i < 2; ++i) {
            const int slot = slots2[i];
            const int want = refs[slot].decode_greedy(pending[slot], cancel);
            const int got = argmax(warmup_logits[i]);
            if (got != want || !close_vector("b2_warmup_" + std::to_string(slot),
                                             warmup_logits[i], refs[slot].logits_cpu())) {
                return false;
            }
            pending[slot] = got;
        }
    }

    // Measure live VRAM delta for the batched GPU engine (small_device + M=B MoE pool
    // + cuBLAS handle) while all of its device allocations remain live.
    size_t free_live = 0;
    cudaDeviceSynchronize();
    cudaMemGetInfo(&free_live, &total_vram);
    const size_t total_live_delta = free_before > free_live ? (free_before - free_live) : 0;
    std::cout << "test_nemochonk_batch_decode: batch.stats().vram_bytes="
              << (double(batch.stats().vram_bytes) / (1024.0 * 1024.0))
              << " MiB, live_free_delta="
              << (double(total_live_delta) / (1024.0 * 1024.0)) << " MiB\n";
    if (batch.stats().vram_bytes == 0 || batch.stats().vram_bytes >= 48ull * 1024 * 1024) {
        std::cerr << "FAIL: batch VRAM budget (" << batch.stats().vram_bytes << " bytes)\n";
        return false;
    }
    if (total_live_delta >= 48ull * 1024 * 1024) {
        std::cerr << "FAIL: live VRAM delta exceeded 48 MiB (" << total_live_delta << " bytes)\n";
        return false;
    }

    std::vector<std::vector<int>> generated(3);
    for (int step = 0; step < 8; ++step) {
        std::vector<int64_t> tokens(3);
        for (int slot = 0; slot < 3; ++slot) tokens[slot] = pending[slot];
        std::vector<std::vector<float>> logits;
        if (batch.decode_batch({0, 1, 2}, tokens, logits, cancel) != 0 || logits.size() != 3) {
            std::cerr << "FAIL: decode_batch step " << step << "\n";
            return false;
        }
        for (int slot = 0; slot < 3; ++slot) {
            const int want = refs[slot].decode_greedy(pending[slot], cancel);
            const int got = argmax(logits[slot]);
            generated[slot].push_back(got);
            if (got != want || !close_vector("batch_logits_" + std::to_string(slot),
                                             logits[slot], refs[slot].logits_cpu())) {
                std::cerr << "FAIL: parity slot " << slot << " step " << step
                          << " got=" << got << " want=" << want << "\n";
                return false;
            }
            pending[slot] = got;
        }
    }
    for (int slot = 0; slot < 3; ++slot) {
        if (batch.seq_len(slot) != refs[slot].seq_len() ||
            !close_vector("final_logits_" + std::to_string(slot),
                          batch.logits_cpu(slot), refs[slot].logits_cpu()) ||
            !close_vector("final_hidden_" + std::to_string(slot),
                          batch.last_hidden_normed_device(slot),
                          refs[slot].last_hidden_normed_device())) {
            return false;
        }
    }
    if (batch.stats().decode_calls != 26 || batch.stats().mqa_kv_len != static_cast<size_t>(batch.seq_len(0))) {
        std::cerr << "FAIL: unexpected batch stats decode_calls=" << batch.stats().decode_calls
                  << " mqa_kv_len=" << batch.stats().mqa_kv_len << "\n";
        return false;
    }

    // Leave slot 1 and recycle it with a new prompt.  Slots 0 and 2 must continue
    // without inheriting either the old slot-1 state or the new prompt's state.
    const std::vector<int64_t> recycled_prompt = {15, 14, 13, 12, 11, 10};
    if (batch.prefill_slot(1, recycled_prompt, cancel) != 0) return false;
    NemoChonkEngine recycled_ref;
    recycled_ref.load(options_for(path, 1));
    if (recycled_ref.prefill(recycled_prompt, cancel) != 0) return false;
    if (!close_vector("recycled_prefill", batch.logits_cpu(1), recycled_ref.logits_cpu()) ||
        batch.seq_len(1) != recycled_ref.seq_len()) {
        std::cerr << "FAIL: recycled slot contamination\n";
        return false;
    }

    const std::vector<int64_t> next_tokens = {pending[0], pending[2]};
    std::vector<std::vector<float>> remaining_logits;
    if (batch.decode_batch({0, 2}, next_tokens, remaining_logits, cancel) != 0 ||
        remaining_logits.size() != 2) return false;
    for (int i = 0; i < 2; ++i) {
        const int slot = i == 0 ? 0 : 2;
        const int want = refs[slot].decode_greedy(pending[slot], cancel);
        const int got = argmax(remaining_logits[i]);
        if (got != want ||
            !close_vector("post_leave_logits_" + std::to_string(slot),
                          remaining_logits[i], refs[slot].logits_cpu())) {
            std::cerr << "FAIL: slot leave contamination\n";
            return false;
        }
        pending[slot] = got;
    }

    // Resetting slot 1 clears only slot 1 without disturbing slots 0 and 2.
    batch.reset_slot(1);
    if (batch.seq_len(1) != 0 || batch.seq_len(0) != refs[0].seq_len() ||
        batch.seq_len(2) != refs[2].seq_len()) {
        std::cerr << "FAIL: reset_slot disturbed another slot\n";
        return false;
    }
    if (batch.decode_batch({0, 2}, {pending[0], pending[2]}, remaining_logits, cancel) != 0 ||
        remaining_logits.size() != 2) return false;
    for (int i = 0; i < 2; ++i) {
        const int slot = i == 0 ? 0 : 2;
        const int want = refs[slot].decode_greedy(pending[slot], cancel);
        if (argmax(remaining_logits[i]) != want ||
            !close_vector("post_reset_logits_" + std::to_string(slot),
                          remaining_logits[i], refs[slot].logits_cpu())) {
            std::cerr << "FAIL: post-reset slot contamination\n";
            return false;
        }
    }
    return true;
}

bool test_edge_cases_and_regressions(const std::string& path) {
    std::atomic_bool cancel{false};

    // Unloaded engine must return -1 consistently across all slot step/prefill/batch APIs.
    {
        NemoChonkEngine unloaded;
        std::vector<std::vector<float>> out;
        if (unloaded.prefill_slot(0, {1, 2}, cancel) != -1 ||
            unloaded.decode_step_slot(0, 1, cancel) != -1 ||
            unloaded.decode_greedy_slot(0, 1, cancel) != -1 ||
            unloaded.decode_batch({0}, {1}, out, cancel) != -1) {
            std::cerr << "FAIL: unloaded slot API did not return -1\n";
            return false;
        }
    }

    {
        NemoChonkEngine engine;
        engine.load(options_for(path, 3));
        if (engine.prefill_slot(0, {1, 2, 3, 4}, cancel) != 0 ||
            engine.prefill_slot(1, {5, 6, 7}, cancel) != 0) {
            return false;
        }
        const auto slot0_logits = engine.logits_cpu(0);
        const auto slot1_logits = engine.logits_cpu(1);
        const int64_t slot0_seq = engine.seq_len(0);
        const int64_t slot1_seq = engine.seq_len(1);

        // Duplicate slots, out-of-range slots, mismatched sizes, and invalid tokens must throw.
        auto expect_invalid = [](auto fn, const char* label) {
            try {
                fn();
            } catch (const std::invalid_argument&) {
                return true;
            }
            std::cerr << "FAIL: expected std::invalid_argument for " << label << "\n";
            return false;
        };
        std::vector<std::vector<float>> ignored;
        if (!expect_invalid([&] { engine.decode_batch({0, 0}, {1, 2}, ignored, cancel); }, "duplicate slots") ||
            !expect_invalid([&] { engine.decode_batch({}, {}, ignored, cancel); }, "empty batch") ||
            !expect_invalid([&] { engine.decode_batch({0, 1}, {1}, ignored, cancel); }, "size mismatch") ||
            !expect_invalid([&] { engine.decode_batch({3}, {1}, ignored, cancel); }, "slot out of range") ||
            !expect_invalid([&] { engine.decode_batch({-1}, {1}, ignored, cancel); }, "negative slot") ||
            !expect_invalid([&] { engine.decode_batch({0}, {99999}, ignored, cancel); }, "token out of vocab")) {
            return false;
        }

        // Empty prefill_slot must preserve existing slot state (matching legacy prefill).
        if (engine.prefill_slot(0, {}, cancel) != 0 ||
            engine.seq_len(0) != slot0_seq ||
            !close_vector("empty_prefill_slot", engine.logits_cpu(0), slot0_logits, 0.0)) {
            std::cerr << "FAIL: empty prefill_slot clobbered slot state\n";
            return false;
        }

        // Pre-cancelled prefill_slot and decode_batch must return -2 without mutating any slot.
        std::atomic_bool cancelled{true};
        const uint64_t cancels_before = engine.stats().cancelled;
        if (engine.prefill_slot(0, {9, 10}, cancelled) != -2 ||
            engine.decode_batch({0, 1}, {8, 9}, ignored, cancelled) != -2) {
            std::cerr << "FAIL: cancelled slot ops did not return -2\n";
            return false;
        }
        if (engine.stats().cancelled != cancels_before + 2 ||
            engine.seq_len(0) != slot0_seq || engine.seq_len(1) != slot1_seq ||
            !close_vector("cancelled_slot0", engine.logits_cpu(0), slot0_logits, 0.0) ||
            !close_vector("cancelled_slot1", engine.logits_cpu(1), slot1_logits, 0.0)) {
            std::cerr << "FAIL: cancelled ops mutated slot state or stats\n";
            return false;
        }

        // Operating on slot 1 via decode_step_slot must leave slot 0 active and intact.
        if (engine.decode_step_slot(1, 11, cancel) != 0 ||
            engine.seq_len() != slot0_seq ||
            engine.seq_len(1) != slot1_seq + 1 ||
            !close_vector("active_slot0_preserved", engine.logits_cpu(), slot0_logits, 0.0)) {
            std::cerr << "FAIL: decode_step_slot did not preserve active slot 0\n";
            return false;
        }
    }

    // Unified CUDA Graph single-slot path must still capture and replay when max_batch_slots > 1.
    {
        NemoChonkEngine unified;
        unified.load(options_for(path, 2, hf::NemoChonkGraphMode::Unified));
        NemoChonkEngine eager_ref;
        eager_ref.load(options_for(path, 1, hf::NemoChonkGraphMode::EagerOnly));
        const std::vector<int64_t> gprompt = {1, 2, 3, 4, 5, 6};
        if (unified.prefill(gprompt, cancel) != 0 || eager_ref.prefill(gprompt, cancel) != 0) return false;
        for (int t = 7; t <= 10; ++t) {
            if (unified.decode_step(t, cancel) != 0 || eager_ref.decode_step(t, cancel) != 0) return false;
            if (!close_vector("unified_graph_step_" + std::to_string(t),
                              unified.logits_cpu(), eager_ref.logits_cpu(), 1e-4)) {
                return false;
            }
        }
        if (unified.stats().graph_captures < 1 || unified.stats().graph_replays < 2) {
            std::cerr << "FAIL: Unified graph regression captures=" << unified.stats().graph_captures
                      << " replays=" << unified.stats().graph_replays << "\n";
            return false;
        }
    }

    // PHOTON-compressed slot + ordinary slot must fall back cleanly to sequential decode_batch.
    auto photon_opts = options_for(path, 2);
    photon_opts.photon_c = 2;
    photon_opts.photon_threshold = 8;
    photon_opts.photon_front_exact = 2;
    photon_opts.photon_tail_exact = 2;
    NemoChonkEngine photon_batch;
    photon_batch.load(photon_opts);
    const std::vector<int64_t> long_prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    const std::vector<int64_t> short_prompt = {4, 5, 6};
    if (photon_batch.prefill_slot(0, long_prompt, cancel) != 0 ||
        photon_batch.prefill_slot(1, short_prompt, cancel) != 0) {
        return false;
    }
    NemoChonkEngine photon_ref0, photon_ref1;
    photon_ref0.load(photon_opts);
    photon_ref1.load(photon_opts);
    if (photon_ref0.prefill(long_prompt, cancel) != 0 ||
        photon_ref1.prefill(short_prompt, cancel) != 0) {
        return false;
    }
    std::vector<std::vector<float>> photon_logits;
    if (photon_batch.decode_batch({0, 1}, {11, 12}, photon_logits, cancel) != 0 ||
        photon_logits.size() != 2 ||
        photon_ref0.decode_step(11, cancel) != 0 ||
        photon_ref1.decode_step(12, cancel) != 0 ||
        !close_vector("photon_batch_0", photon_logits[0], photon_ref0.logits_cpu(), 1e-4) ||
        !close_vector("photon_batch_1", photon_logits[1], photon_ref1.logits_cpu(), 1e-4)) {
        std::cerr << "FAIL: PHOTON sequential fallback in decode_batch\n";
        return false;
    }
    return true;
}

}  // namespace

int main() {
    const char* env_tmp = std::getenv("TMPDIR");
    const std::filesystem::path tmp_dir =
        (env_tmp && env_tmp[0] != '\0') ? std::filesystem::path(env_tmp)
                                        : std::filesystem::temp_directory_path();
    const std::filesystem::path path = tmp_dir / "nemochonk_batch_decode.gguf";
    std::filesystem::create_directories(path.parent_path());
    nemochonk_synthetic::write_model(path);
    int rc = 0;
    try {
        if (!test_parity_and_recycle(path.string())) rc = 1;
        else if (!test_edge_cases_and_regressions(path.string())) rc = 1;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: exception: " << e.what() << "\n";
        rc = 1;
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    if (rc != 0) return rc;
    std::cout << "test_nemochonk_batch_decode ALL PASSED\n";
    return 0;
}
