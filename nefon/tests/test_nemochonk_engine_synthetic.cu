#include "nemochonk_engine.hpp"
#include "nemochonk_synthetic_gguf.hpp"
#include "nemochonk_synthetic_oracle.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

using hf::NemoChonkEngine;
using nemochonk_synthetic::Oracle;

bool close_vector(const std::string& label, const std::vector<float>& got,
                  const std::vector<double>& want, double tolerance = 2e-3) {
    if (got.size() != want.size()) {
        std::cerr << "FAIL: " << label << " size " << got.size() << " != " << want.size() << "\n";
        return false;
    }
    double max_err = 0.0;
    for (size_t i = 0; i < got.size(); ++i)
        max_err = std::max(max_err, std::fabs(double(got[i]) - want[i]));
    std::cout << "[" << label << "] max_abs_err=" << max_err << "\n";
    if (max_err > tolerance) {
        std::cerr << "FAIL: " << label << " exceeds " << tolerance << "\n";
        return false;
    }
    return true;
}

bool close_vector(const std::string& label, const std::vector<float>& got,
                  const std::vector<float>& want, double tolerance = 2e-3) {
    return close_vector(label, got, std::vector<double>(want.begin(), want.end()), tolerance);
}

NemoChonkEngine::Options options_for(const std::string& path,
        hf::NemoChonkGraphMode graph = hf::NemoChonkGraphMode::EagerOnly,
        int cache_capacity = 32) {
    NemoChonkEngine::Options o;
    o.model_path = path;
    o.prefill_batch = 9;
    o.moe_mode = hf::NemoChonkMoeMode::PrefillBorrow;
    o.graph_mode = graph;
    o.prefill_cache = true;
    o.moe_cache_capacity = cache_capacity;
    o.encoder_layers = 6;
    o.encoder_experts = 8;
    return o;
}

bool check_step(const std::string& label, NemoChonkEngine& engine, Oracle& oracle) {
    return close_vector(label + "_logits", engine.logits_cpu(), oracle.logits) &&
           close_vector(label + "_hidden", engine.last_hidden_normed_device(), oracle.hidden);
}

}  // namespace

int main() {
    const char* env_tmp = std::getenv("TMPDIR");
    const std::filesystem::path tmp_dir =
        (env_tmp && env_tmp[0] != '\0') ? std::filesystem::path(env_tmp)
                                        : std::filesystem::temp_directory_path();
    const std::filesystem::path path = tmp_dir / "nemochonk_engine_synthetic.gguf";
    std::filesystem::create_directories(path.parent_path());
    const auto model = nemochonk_synthetic::make_model();
    nemochonk_synthetic::write_model(path);

    const std::vector<int64_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    const std::vector<int64_t> decode_tokens = {11, 12, 13};
    std::atomic_bool cancel{false};

    NemoChonkEngine eager;
    try { eager.load(options_for(path.string())); }
    catch (const std::exception& e) { std::cerr << "FAIL: eager load: " << e.what() << "\n"; return 1; }

    Oracle oracle(model);
    oracle.run(prompt);
    if (eager.prefill(prompt, cancel) != 0 || eager.seq_len() != static_cast<int64_t>(prompt.size()) ||
        !check_step("prefill", eager, oracle)) return 1;

    const auto prefill_logits = eager.logits_cpu();
    const auto prefill_hidden = eager.last_hidden_normed_device();
    std::vector<std::vector<float>> eager_logits, eager_hidden;
    for (int64_t token : decode_tokens) {
        if (eager.decode_step(token, cancel) != 0) { std::cerr << "FAIL: eager decode_step\n"; return 1; }
        oracle.forward(token);
        if (!check_step("decode_" + std::to_string(token), eager, oracle)) return 1;
        eager_logits.push_back(eager.logits_cpu());
        eager_hidden.push_back(eager.last_hidden_normed_device());
    }

    const int greedy = eager.decode_greedy(14, cancel);
    oracle.forward(14);
    const int want_greedy = static_cast<int>(std::max_element(oracle.logits.begin(), oracle.logits.end()) - oracle.logits.begin());
    if (greedy != want_greedy || !check_step("greedy", eager, oracle)) {
        std::cerr << "FAIL: greedy token " << greedy << " != " << want_greedy << "\n";
        return 1;
    }

    const auto eager_greedy_logits = eager.logits_cpu();

    {
        NemoChonkEngine unified;
        try { unified.load(options_for(path.string(), hf::NemoChonkGraphMode::Unified)); }
        catch (const std::exception& e) { std::cerr << "FAIL: unified load: " << e.what() << "\n"; return 1; }
        Oracle unified_oracle(model);
        unified_oracle.run(prompt);
        if (unified.prefill(prompt, cancel) != 0 ||
            !close_vector("unified_prefill", unified.logits_cpu(), prefill_logits) ||
            !close_vector("unified_prefill_hidden", unified.last_hidden_normed_device(), prefill_hidden) ||
            !check_step("unified_prefill_oracle", unified, unified_oracle)) return 1;
        for (size_t i = 0; i < decode_tokens.size(); ++i) {
            if (unified.decode_step(decode_tokens[i], cancel) != 0 ||
                !close_vector("unified_decode_" + std::to_string(i), unified.logits_cpu(), eager_logits[i]) ||
                !close_vector("unified_decode_hidden_" + std::to_string(i), unified.last_hidden_normed_device(), eager_hidden[i])) return 1;
        }
        if (unified.decode_greedy(14, cancel) < 0 ||
            !close_vector("unified_greedy", unified.logits_cpu(), eager_greedy_logits)) return 1;
        const auto& us = unified.stats();
        if (us.vram_bytes > 48ull * 1024 * 1024) {
            std::cerr << "FAIL: synthetic engine VRAM budget\n";
            return 1;
        }
        if (us.graph_captures < 1 || us.graph_replays < 1) {
            std::cerr << "FAIL: unified mode did not capture/replay a CUDA graph\n";
            return 1;
        }
    }

    {
        NemoChonkEngine cached;
        try { cached.load(options_for(path.string(), hf::NemoChonkGraphMode::Unified, 8)); }
        catch (const std::exception& e) { std::cerr << "FAIL: cached load: " << e.what() << "\n"; return 1; }
        if (cached.prefill(prompt, cancel) != 0) return 1;
        for (size_t i = 0; i < decode_tokens.size(); ++i) {
            if (cached.decode_step(decode_tokens[i], cancel) != 0 ||
                !close_vector("cached_decode_" + std::to_string(i), cached.logits_cpu(), eager_logits[i])) return 1;
        }
    }

    {
        NemoChonkEngine prefix;
        try { prefix.load(options_for(path.string())); }
        catch (const std::exception& e) { std::cerr << "FAIL: prefix load: " << e.what() << "\n"; return 1; }
        const std::vector<int64_t> short_prompt(prompt.begin(), prompt.begin() + 4);
        if (prefix.prefill(short_prompt, cancel) != 0 || prefix.prefill(prompt, cancel) != 0 ||
            prefix.seq_len() != static_cast<int64_t>(prompt.size()) ||
            prefix.stats().prefix_hits < 1 || prefix.stats().tokens_processed != 9) {
            std::cerr << "FAIL: prefix cache extension/statistics\n";
            return 1;
        }
    }

    eager.reset();
    Oracle reset_oracle(model);
    const std::vector<int64_t> reset_prompt = {7, 8, 9};
    reset_oracle.run(reset_prompt);
    if (eager.prefill(reset_prompt, cancel) != 0 || eager.seq_len() != 3 ||
        !check_step("reset", eager, reset_oracle)) return 1;

    {
        NemoChonkEngine cancelled;
        try { cancelled.load(options_for(path.string())); }
        catch (const std::exception& e) { std::cerr << "FAIL: cancelled load: " << e.what() << "\n"; return 1; }
        std::atomic_bool stop{false};
        std::vector<int64_t> long_prompt;
        for (int i = 0; i < 128; ++i) long_prompt.push_back(1 + (i % 17));
        std::thread canceller([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            stop.store(true);
        });
        const int cancel_rc = cancelled.prefill(long_prompt, stop);
        canceller.join();
        if (cancel_rc == 0 || cancelled.seq_len() == 0 || cancelled.seq_len() == static_cast<int64_t>(long_prompt.size()) ||
            cancelled.stats().cancelled < 1) {
            std::cerr << "FAIL: cancellation must stop mid-prefill without completing the sequence\n";
            return 1;
        }
        cancelled.reset();
        stop.store(false);
        if (cancelled.prefill(reset_prompt, stop) != 0 || cancelled.seq_len() != 3) {
            std::cerr << "FAIL: reset after cancellation\n";
            return 1;
        }
    }

    const auto& es = eager.stats();
    if (es.vram_bytes > 48ull * 1024 * 1024) {
        std::cerr << "FAIL: synthetic engine VRAM budget\n";
        return 1;
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    std::cout << "test_nemochonk_engine_synthetic ALL PASSED\n";
    return 0;
}
