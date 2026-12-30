#include "nemochonk_http_server.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#define CPPHTTPLIB_TCP_NODELAY true
#include "httplib.h"
#include "json.hpp"
#include "lsa_auth.hpp"
#include "lsa_memory_bank.hpp"
#include "nemochonk_chat.hpp"
#include "nemochonk_config.hpp"
#include "server_helpers.hpp"
#include "think_budget.hpp"
#include "web_ui.hpp"

namespace hf {
namespace {

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

inline uint64_t now_unix() {
    return static_cast<uint64_t>(std::chrono::system_clock::to_time_t(std::chrono::system_clock::now()));
}

void send_json(httplib::Response& res, const json& value, int status = 200) {
    res.status = status;
    res.set_content(value.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
}

void send_error(httplib::Response& res, int status, const std::string& message) {
    send_json(res, json{{"error", {{"message", message}}}}, status);
}

std::vector<std::string> parse_stops(const json& body, const char* key) {
    std::vector<std::string> out;
    if (!body.contains(key)) return out;
    const auto& s = body[key];
    if (s.is_string()) {
        const auto v = s.get<std::string>();
        if (!v.empty()) out.push_back(v);
    } else if (s.is_array()) {
        for (const auto& item : s) {
            if (item.is_string()) {
                const auto v = item.get<std::string>();
                if (!v.empty()) out.push_back(v);
            }
        }
    }
    return out;
}

bool has_stop_match(const std::string& text, const std::vector<std::string>& stops,
                    size_t& cut_pos, std::string& matched) {
    cut_pos = std::string::npos;
    matched.clear();
    for (const auto& s : stops) {
        if (s.empty()) continue;
        const size_t pos = text.find(s);
        if (pos != std::string::npos && (cut_pos == std::string::npos || pos < cut_pos)) {
            cut_pos = pos;
            matched = s;
        }
    }
    return cut_pos != std::string::npos;
}

struct GenerateOptions {
    float temperature = 0.7f;
    float top_p = 1.0f;
    int top_k = 40;
    float min_p = 0.0f;
    float presence_penalty = 0.0f;
    int max_tokens = 256;
    uint64_t seed = 0;
    int think_budget = 0; // 0 = unlimited
    bool start_in_think = false;
    bool is_anthropic = false;
    bool stream = false;
    Hash128 tenant_salt{};
    std::vector<std::string> stop;
};

struct GenerateResult {
    std::string raw_text;
    std::vector<int64_t> output_ids;
    size_t prompt_tokens = 0;
    size_t cached_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int spec_steps = 0;
    int spec_accepted = 0;
    std::string finish_reason = "length";
    std::string matched_stop;
};

int64_t sample_token(const std::vector<float>& logits, const GenerateOptions& opts,
                     std::mt19937_64& rng,
                     const std::unordered_set<int64_t>* seen_tokens = nullptr) {
    NemoChonkSampleParams p;
    p.temperature = opts.temperature;
    p.top_p = opts.top_p;
    p.top_k = opts.top_k;
    p.min_p = opts.min_p;
    p.presence_penalty = opts.presence_penalty;
    return nemochonk_sample_token(logits, p, rng, seen_tokens);
}

} // namespace

int64_t nemochonk_sample_token(const std::vector<float>& logits,
                               const NemoChonkSampleParams& params,
                               std::mt19937_64& rng,
                               const std::unordered_set<int64_t>* seen_tokens) {
    if (logits.empty()) throw std::runtime_error("empty NemoChonk logits");
    const size_t n = logits.size();
    const bool apply_pp = (params.presence_penalty != 0.0f && seen_tokens && !seen_tokens->empty());
    auto eff_logit = [&](size_t i) -> double {
        const float raw = logits[i];
        if (!std::isfinite(raw)) return -std::numeric_limits<double>::infinity();
        double v = static_cast<double>(raw);
        if (apply_pp && seen_tokens->count(static_cast<int64_t>(i))) {
            v -= static_cast<double>(params.presence_penalty);
        }
        return v;
    };

    double max_logit = -std::numeric_limits<double>::infinity();
    size_t best_idx = 0;
    for (size_t i = 0; i < n; ++i) {
        const double v = eff_logit(i);
        if (v > max_logit) {
            max_logit = v;
            best_idx = i;
        }
    }
    if (!std::isfinite(max_logit)) return 0;
    if (params.temperature <= 1e-5f) {
        return static_cast<int64_t>(best_idx);
    }

    const double inv_temp = 1.0 / static_cast<double>(params.temperature);
    const double min_p_thresh = (params.min_p > 0.0f) ? static_cast<double>(params.min_p) : 0.0;
    const bool need_topk = (params.top_k > 0 && static_cast<size_t>(params.top_k) < n);
    const bool need_topp = (params.top_p > 0.0f && params.top_p < 1.0f);

    if (!need_topk && !need_topp) {
        std::vector<std::pair<int64_t, double>> kept;
        kept.reserve(min_p_thresh > 0.0 ? 256u : n);
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double v = eff_logit(i);
            if (!std::isfinite(v)) continue;
            const double w = std::exp((v - max_logit) * inv_temp);
            if (i != best_idx && min_p_thresh > 0.0 && w < min_p_thresh) continue;
            if (w > 0.0) {
                kept.emplace_back(static_cast<int64_t>(i), w);
                sum += w;
            }
        }
        if (!(sum > 0.0) || kept.empty()) return static_cast<int64_t>(best_idx);
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        const double r = uniform(rng) * sum;
        double cumulative = 0.0;
        for (const auto& kv : kept) {
            cumulative += kv.second;
            if (cumulative >= r) return kv.first;
        }
        return static_cast<int64_t>(best_idx);
    }

    std::vector<std::pair<int64_t, double>> cands;
    cands.reserve(min_p_thresh > 0.0 ? 256u : n);
    for (size_t i = 0; i < n; ++i) {
        const double v = eff_logit(i);
        if (!std::isfinite(v)) continue;
        const double w = std::exp((v - max_logit) * inv_temp);
        if (i != best_idx && min_p_thresh > 0.0 && w < min_p_thresh) continue;
        if (w > 0.0) cands.emplace_back(static_cast<int64_t>(i), w);
    }
    if (cands.empty()) return static_cast<int64_t>(best_idx);

    auto cmp = [](const std::pair<int64_t, double>& a, const std::pair<int64_t, double>& b) {
        return a.second != b.second ? a.second > b.second : a.first < b.first;
    };
    if (need_topk && cands.size() > static_cast<size_t>(params.top_k)) {
        std::partial_sort(cands.begin(), cands.begin() + params.top_k, cands.end(), cmp);
        cands.resize(static_cast<size_t>(params.top_k));
    } else if (need_topp) {
        std::sort(cands.begin(), cands.end(), cmp);
    }

    double sum = 0.0;
    for (const auto& kv : cands) sum += kv.second;
    if (!(sum > 0.0)) return static_cast<int64_t>(best_idx);

    if (need_topp) {
        double cum = 0.0;
        size_t cut = 0;
        for (; cut < cands.size(); ++cut) {
            cum += cands[cut].second / sum;
            if (cum >= static_cast<double>(params.top_p)) {
                ++cut;
                break;
            }
        }
        if (cut == 0) cut = 1;
        cands.resize(cut);
        sum = 0.0;
        for (const auto& kv : cands) sum += kv.second;
        if (!(sum > 0.0)) return static_cast<int64_t>(best_idx);
    }

    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    const double r = uniform(rng) * sum;
    double cumulative = 0.0;
    for (const auto& kv : cands) {
        cumulative += kv.second;
        if (cumulative >= r) return kv.first;
    }
    return static_cast<int64_t>(best_idx);
}

struct NemoChonkHttpServer::Impl {
    NemoChonkEngine& engine_;
    const hf::Qwen4Tokenizer& tok_;
    ServerConfig cfg_;
    hf::nemochonk::NemoChonkChatEncoder chat_;
    httplib::Server svr;
    std::mutex gen_mtx_;
    std::atomic<int> active_requests_{0};
    std::atomic<uint64_t> requests_{0}, errors_{0}, output_tokens_{0}, prompt_tokens_{0};
    std::atomic<double> prefill_seconds_{0.0}, decode_seconds_{0.0};
    std::atomic<double> last_ttft_ms_{0.0}, last_tok_per_sec_{0.0};
    std::unique_ptr<LsaMemoryBank> lsa_memory_;
    LsaAuthRegistry lsa_auth_;
    LiveTelemetry telemetry_;
    std::atomic<uint64_t> request_seq_{0};
    int bound_port_ = -1;
    bool bound_ = false;

    Impl(NemoChonkEngine& engine, const hf::Qwen4Tokenizer& tok, const ServerConfig& cfg)
        : engine_(engine), tok_(tok), cfg_(cfg), chat_(tok) {
        if (cfg_.model_id.empty() || cfg_.model_id == "qwen4-35b-a3b-heretic-exl3-4bpw")
            cfg_.model_id = "nemochonk";
        if (!cfg_.memory_dir.empty()) {
            lsa_memory_ = std::make_unique<LsaMemoryBank>(cfg_.memory_dir);
        }
        if (!cfg_.memory_acl.empty()) {
            lsa_auth_.load_from_file(cfg_.memory_acl);
        }
        register_routes();
    }

    int effective_max_ctx() const {
        if (cfg_.max_context_override > 0) return cfg_.max_context_override;
        const int eng_ctx = engine_.context_length();
        return eng_ctx > 0 ? eng_ctx : 131072;
    }

    size_t count_memory_scopes() const {
        if (!lsa_memory_ || cfg_.memory_dir.empty()) return 0;
        size_t count = 0;
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(cfg_.memory_dir, ec)) {
            if (entry.is_directory(ec) && std::filesystem::exists(entry.path() / "scope.json", ec)) {
                ++count;
            }
        }
        return count;
    }

    std::shared_ptr<const PrincipalPolicy> auth_memory_req(const httplib::Request& req,
                                                            httplib::Response& res) {
        if (!lsa_memory_) {
            send_error(res, 503, "LSA memory disabled (start with --memory-dir)");
            return nullptr;
        }
        if (lsa_auth_.enabled()) {
            auto pol = lsa_auth_.authenticate_header(req.get_header_value("Authorization"));
            if (!pol) {
                ++errors_;
                send_error(res, 401, "Unauthorized: valid Bearer token required");
                return nullptr;
            }
            return pol;
        }
        auto out = std::make_shared<PrincipalPolicy>();
        out->principal_id = "default";
        out->write_scope = "private:default";
        out->read_scopes = {"private:default"};
        out->read_scope_set = {"private:default"};
        return out;
    }

    bool auth_chat_req(const httplib::Request& req, httplib::Response& res, Hash128& out_salt) {
        out_salt = Hash128{};
        if (!lsa_auth_.enabled()) return true;
        auto pol = lsa_auth_.authenticate_header(req.get_header_value("Authorization"));
        if (pol) {
            out_salt = pol->tenant_salt;
            return true;
        }
        if (cfg_.memory_acl_strict_chat) {
            ++errors_;
            send_error(res, 401, "Unauthorized: valid Bearer token required");
            return false;
        }
        out_salt = lsa_auth_.unauth_salt();
        return true;
    }

    GenerateResult generate(uint64_t rid,
                            const std::vector<int64_t>& prompt,
                            const GenerateOptions& opts,
                            std::atomic_bool& cancel,
                            const std::function<bool(int64_t)>& on_token = {},
                            const std::function<bool()>& is_cancelled = {}) {
        GenerateResult result;
        result.prompt_tokens = prompt.size();
        if (prompt.empty()) throw std::invalid_argument("empty prompt");
        if (static_cast<int>(prompt.size()) >= effective_max_ctx() - 1)
            throw std::invalid_argument("prompt exceeds context length");

        std::lock_guard<std::mutex> lock(gen_mtx_);
        ++active_requests_;
        struct ActiveDec {
            std::atomic<int>& counter;
            ~ActiveDec() { --counter; }
        } active_guard{active_requests_};
        LiveTelemetry::ActiveGuard tele_guard(telemetry_);
        telemetry_.begin_prefill(rid, opts.is_anthropic, prompt.size());

        if (lsa_auth_.enabled()) {
            engine_.set_tenant_salt(opts.tenant_salt.lo, opts.tenant_salt.hi);
        }

        const auto started = Clock::now();
        int rc = engine_.prefill(prompt, cancel);
        const auto prefilled = Clock::now();
        result.prefill_ms = ms_since(started);
        if (rc != 0) {
            if (cancel.load()) throw std::runtime_error("request cancelled");
            throw std::runtime_error("NemoChonk prefill failed");
        }
        result.cached_tokens = engine_.stats().reused_tokens;
        last_ttft_ms_.store(result.prefill_ms, std::memory_order_relaxed);
        telemetry_.mark_prefill_done(result.cached_tokens, 0);

        std::mt19937_64 rng(opts.seed ? opts.seed : std::random_device{}());
        const int max_out = std::max(1, std::min(opts.max_tokens, cfg_.cap_max_tokens));
        const int64_t force_close_id = hf::nemochonk::NemoChonkChatEncoder::think_force_close_token_id(tok_);
        const bool greedy = (opts.temperature <= 1e-5f);
        const auto& eopts = engine_.options();
        const bool photon_active = (eopts.photon_c > 1 && eopts.photon_threshold > 0 &&
                                    static_cast<int>(prompt.size()) >= eopts.photon_threshold);
        const bool can_mtp_spec = engine_.has_draft() && eopts.draft_k > 0 && !photon_active;
        const bool can_ngram_spec = cfg_.ngram_draft && eopts.ngram_draft && greedy && eopts.draft_k > 0 && !photon_active;

        bool in_think = opts.start_in_think;
        int think_tokens = 0;
        bool forced_think_close = false;
        int generated = 0;
        std::string raw;
        std::unordered_set<int64_t> seen_output_tokens;

        auto emit_token = [&](int64_t token) -> bool {
            if (tok_.is_stop_token(token)) {
                result.finish_reason = "stop";
                return false;
            }
            result.output_ids.push_back(token);
            if (opts.presence_penalty != 0.0f) {
                seen_output_tokens.insert(token);
            }
            const std::string piece = tok_.decode_one(token, /*skip_special_tokens=*/false);
            raw += piece;
            ++generated;
            ++output_tokens_;
            if (in_think) {
                ++think_tokens;
                if (token == force_close_id || piece.find("[/THINK]") != std::string::npos) {
                    in_think = false;
                }
            }
            telemetry_.add_output_tokens(1, in_think ? 1 : 0);
            if (on_token && !on_token(token)) {
                cancel.store(true);
                result.finish_reason = "cancelled";
                return false;
            }
            if (!opts.stop.empty()) {
                size_t cut_pos = std::string::npos;
                std::string matched;
                if (has_stop_match(raw, opts.stop, cut_pos, matched)) {
                    raw.resize(cut_pos);
                    result.finish_reason = "stop";
                    result.matched_stop = matched;
                    return false;
                }
            }
            return true;
        };

        int64_t next_tok = sample_token(engine_.logits_cpu(), opts, rng,
                                        opts.presence_penalty != 0.0f ? &seen_output_tokens : nullptr);

        while (generated < max_out) {
            if (cancel.load() || (is_cancelled && is_cancelled())) {
                cancel.store(true);
                result.finish_reason = "cancelled";
                break;
            }
            if (!emit_token(next_tok)) break;
            if (generated >= max_out) break;

            if (opts.think_budget > 0 && in_think && !forced_think_close &&
                think_tokens >= opts.think_budget && force_close_id >= 0 &&
                force_close_id < engine_.vocab_size()) {
                rc = engine_.decode_step(next_tok, cancel);
                if (rc != 0) break;
                forced_think_close = true;
                in_think = false;
                next_tok = force_close_id;
                continue;
            }

            const int remaining = max_out - generated;
            bool used_spec = false;
            if ((can_mtp_spec || can_ngram_spec) && remaining >= 2 &&
                !(opts.think_budget > 0 && in_think && !forced_think_close &&
                  think_tokens + 2 >= opts.think_budget)) {
                const int k_want = std::min(eopts.draft_k, std::min(remaining - 1, 7));
                std::vector<int64_t> drafts;
                std::vector<float> draft_logits;
                if (can_ngram_spec) {
                    drafts = engine_.lookup_ngram_draft(next_tok, k_want, std::max(1, eopts.ngram_n));
                }
                if (drafts.empty() && can_mtp_spec) {
                    try {
                        drafts = engine_.propose_draft_tokens(next_tok, k_want, greedy ? nullptr : &draft_logits);
                    } catch (...) {
                        drafts.clear();
                        draft_logits.clear();
                    }
                }
                const bool logits_ok = greedy ||
                    (draft_logits.size() == drafts.size() * static_cast<size_t>(engine_.vocab_size()));
                if (!drafts.empty() && logits_ok) {
                    try {
                        auto vr = engine_.verify_draft_tokens(
                            next_tok, drafts, greedy,
                            std::max(opts.temperature, 1e-5f), opts.top_p,
                            greedy ? nullptr : &draft_logits,
                            opts.top_k, opts.min_p, opts.presence_penalty,
                            opts.presence_penalty != 0.0f ? &seen_output_tokens : nullptr);
                        used_spec = true;
                        ++result.spec_steps;
                        result.spec_accepted += vr.n_accepted;
                        bool keep_going = true;
                        for (int i = 0; i < vr.n_accepted && generated < max_out; ++i) {
                            if (!emit_token(vr.tokens[static_cast<size_t>(i)])) {
                                keep_going = false;
                                break;
                            }
                        }
                        if (!keep_going || generated >= max_out || vr.tokens.empty()) break;
                        next_tok = vr.tokens.back();
                    } catch (...) {
                        used_spec = false;
                    }
                }
            }

            if (!used_spec) {
                rc = engine_.decode_step(next_tok, cancel);
                if (rc != 0) {
                    if (cancel.load()) {
                        result.finish_reason = "cancelled";
                        break;
                    }
                    throw std::runtime_error("NemoChonk decode failed");
                }
                next_tok = sample_token(engine_.logits_cpu(), opts, rng,
                                        opts.presence_penalty != 0.0f ? &seen_output_tokens : nullptr);
            }
        }

        result.raw_text = std::move(raw);
        result.decode_ms = ms_since(prefilled);
        prompt_tokens_.fetch_add(result.prompt_tokens, std::memory_order_relaxed);
        prefill_seconds_.store(prefill_seconds_.load(std::memory_order_relaxed) + result.prefill_ms / 1000.0,
                               std::memory_order_relaxed);
        decode_seconds_.store(decode_seconds_.load(std::memory_order_relaxed) + result.decode_ms / 1000.0,
                              std::memory_order_relaxed);
        if (result.decode_ms > 0.0 && !result.output_ids.empty()) {
            last_tok_per_sec_.store(double(result.output_ids.size()) / (result.decode_ms / 1000.0),
                                    std::memory_order_relaxed);
        }

        LiveTelemetry::RequestRecord rec;
        rec.id = rid;
        rec.api = opts.is_anthropic ? "anthropic" : "openai";
        rec.in_tokens = result.prompt_tokens;
        rec.prefix_hit = result.cached_tokens;
        rec.out_tokens = result.output_ids.size();
        rec.prefill_ms = result.prefill_ms;
        rec.decode_ms = result.decode_ms;
        rec.spec_steps = result.spec_steps;
        rec.spec_accepted = result.spec_accepted;
        rec.finish_reason = result.finish_reason;
        rec.stream = opts.stream;
        telemetry_.record_history(std::move(rec));
        return result;
    }

    json health_json() const {
        const auto& s = engine_.stats();
        const auto& eo = engine_.options();
        const double moe_hit_rate = (s.cache_hits + s.cache_misses)
            ? double(s.cache_hits) / double(s.cache_hits + s.cache_misses) : 0.0;
        const double spec_rate = s.spec_proposed
            ? double(s.spec_accepted) / double(s.spec_proposed) : 0.0;
        const size_t n_scopes = count_memory_scopes();
        return {
            {"ok", true},
            {"status", "ok"},
            {"arch", "nemochonk"},
            {"engine", "nemochonk"},
            {"model", cfg_.model_id},
            {"model_id", cfg_.model_id},
            {"context_length", effective_max_ctx()},
            {"kv_mode", eo.kv_cache_mode.empty() ? "int8" : eo.kv_cache_mode},
            {"moe_cache", {
                {"enabled", eo.moe_cache_fit || eo.moe_cache_mib > 0 || eo.moe_cache_capacity > 0 || s.moe_cache_slots > 0},
                {"num_slots", s.moe_cache_slots > 0 ? s.moe_cache_slots : eo.moe_cache_capacity},
                {"vram_mib", s.moe_cache_vram_mib > 0.0 ? std::round(s.moe_cache_vram_mib * 100.0) / 100.0
                                                        : std::round((s.vram_bytes / (1024.0 * 1024.0)) * 100.0) / 100.0},
                {"hits", s.cache_hits},
                {"misses", s.cache_misses},
                {"hit_rate", moe_hit_rate},
                {"bytes_fetched", s.moe_cache_bytes_fetched},
                {"fill_ctas", eo.moe_fill_ctas > 0 ? eo.moe_fill_ctas : 4},
                {"psr_enabled", eo.moe_cache_psr},
                {"psr_tau", eo.moe_cache_psr_tau},
                {"psr_protect_top", eo.moe_cache_psr_protect}
            }},
            {"mtp_draft", {
                {"enabled", engine_.has_draft()},
                {"draft_k", eo.draft_k},
                {"accepted", s.spec_accepted},
                {"proposed", s.spec_proposed},
                {"acceptance_rate", spec_rate}
            }},
            {"prefix_cache", {
                {"hits", s.prefix_cache_hits + s.prefix_hits},
                {"misses", s.prefix_cache_misses + s.prefix_misses},
                {"l2_slots", eo.prefix_cache_slots},
                {"l2_budget_mib", eo.prefix_cache_mib},
                {"l2_used_mib", std::round((s.prefix_cache_bytes / (1024.0 * 1024.0)) * 10.0) / 10.0},
                {"l3_spill", s.prefix_l3_spills}
            }},
            {"lsa_memory", {
                {"enabled", static_cast<bool>(lsa_memory_)},
                {"scopes", n_scopes}
            }},
            {"vram_bytes", s.vram_bytes},
            {"draft_vram_bytes", s.draft_vram_bytes},
            {"seq_len", engine_.seq_len()}
        };
    }

    json stats_json() const {
        const auto& s = engine_.stats();
        const auto& eo = engine_.options();
        return {
            {"engine", "nemochonk"},
            {"backend", "cuda"},
            {"model_id", cfg_.model_id},
            {"kv_cache", eo.kv_cache_mode.empty() ? "int8" : eo.kv_cache_mode},
            {"drafter", engine_.has_draft() ? "mtp+ngram" : (cfg_.ngram_draft ? "ngram" : "none")},
            {"vram", {
                {"used_mib", std::round((s.vram_bytes / (1024.0 * 1024.0)) * 100.0) / 100.0},
                {"draft_mib", std::round((s.draft_vram_bytes / (1024.0 * 1024.0)) * 100.0) / 100.0}
            }},
            {"context", {
                {"seq_len", engine_.seq_len()},
                {"max_context", effective_max_ctx()}
            }},
            {"active", telemetry_.active_json()},
            {"recent", telemetry_.recent_json()},
            {"totals", {
                {"requests", requests_.load()},
                {"errors", errors_.load()},
                {"prompt_tokens", prompt_tokens_.load()},
                {"output_tokens", output_tokens_.load()},
                {"prefill_s", prefill_seconds_.load()},
                {"decode_s", decode_seconds_.load()},
                {"spec_steps", s.spec_proposed},
                {"spec_accepted", s.spec_accepted}
            }},
            {"uptime_s", telemetry_.uptime_seconds()},
            {"web_fetch_enabled", cfg_.web_fetch_enabled},
            {"web_search_enabled", cfg_.web_search_enabled}
        };
    }

    void register_routes() {
        svr.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
            send_json(res, health_json());
        });

        svr.Get("/metrics", [&](const httplib::Request&, httplib::Response& res) {
            const auto& s = engine_.stats();
            const double dec_s = decode_seconds_.load(std::memory_order_relaxed);
            const uint64_t out_t = output_tokens_.load(std::memory_order_relaxed);
            const double tps = (dec_s > 1e-6 && out_t > 0) ? (double(out_t) / dec_s)
                                                          : last_tok_per_sec_.load(std::memory_order_relaxed);
            const double ttft = last_ttft_ms_.load(std::memory_order_relaxed);
            const int active = active_requests_.load(std::memory_order_relaxed);

            std::string out =
                "# HELP nemochonk_requests_total Total HTTP generation requests\n"
                "# TYPE nemochonk_requests_total counter\n"
                "nemochonk_requests_total " + std::to_string(requests_.load()) + "\n"
                "# TYPE nemochonk_errors_total counter\n"
                "nemochonk_errors_total " + std::to_string(errors_.load()) + "\n"
                "# TYPE nemochonk_output_tokens_total counter\n"
                "nemochonk_output_tokens_total " + std::to_string(out_t) + "\n"
                "# TYPE nemochonk_prompt_tokens_total counter\n"
                "nemochonk_prompt_tokens_total " + std::to_string(prompt_tokens_.load()) + "\n"
                "# TYPE nemochonk_prefill_calls_total counter\n"
                "nemochonk_prefill_calls_total " + std::to_string(s.prefill_calls) + "\n"
                "# TYPE nemochonk_decode_calls_total counter\n"
                "nemochonk_decode_calls_total " + std::to_string(s.decode_calls) + "\n"
                "# TYPE nemochonk_moe_cache_hits_total counter\n"
                "nemochonk_moe_cache_hits_total " + std::to_string(s.cache_hits) + "\n"
                "# TYPE nemochonk_moe_cache_misses_total counter\n"
                "nemochonk_moe_cache_misses_total " + std::to_string(s.cache_misses) + "\n"
                "# TYPE nemochonk_prefix_cache_hits_total counter\n"
                "nemochonk_prefix_cache_hits_total " + std::to_string(s.prefix_cache_hits + s.prefix_hits) + "\n"
                "# TYPE nemochonk_prefix_cache_misses_total counter\n"
                "nemochonk_prefix_cache_misses_total " + std::to_string(s.prefix_cache_misses + s.prefix_misses) + "\n"
                "# TYPE nemochonk_prefix_l3_spills_total counter\n"
                "nemochonk_prefix_l3_spills_total " + std::to_string(s.prefix_l3_spills) + "\n"
                "# TYPE nemochonk_spec_accepted_total counter\n"
                "nemochonk_spec_accepted_total " + std::to_string(s.spec_accepted) + "\n"
                "# TYPE nemochonk_spec_proposed_total counter\n"
                "nemochonk_spec_proposed_total " + std::to_string(s.spec_proposed) + "\n"
                "# TYPE nemochonk_active_requests gauge\n"
                "nemochonk_active_requests " + std::to_string(active) + "\n"
                "# TYPE active_requests gauge\n"
                "active_requests " + std::to_string(active) + "\n"
                "# TYPE nemochonk_tok_per_sec gauge\n"
                "nemochonk_tok_per_sec " + std::to_string(tps) + "\n"
                "# TYPE tok_per_sec gauge\n"
                "tok_per_sec " + std::to_string(tps) + "\n"
                "# TYPE nemochonk_ttft_ms gauge\n"
                "nemochonk_ttft_ms " + std::to_string(ttft) + "\n"
                "# TYPE ttft_ms gauge\n"
                "ttft_ms " + std::to_string(ttft) + "\n";
            res.set_content(out, "text/plain; version=0.0.4");
        });

        svr.Get("/api/stats", [&](const httplib::Request&, httplib::Response& res) {
            send_json(res, stats_json());
        });

        auto ui = [&](const httplib::Request&, httplib::Response& res) {
            res.set_content(std::string(web_ui_html()), "text/html; charset=utf-8");
        };
        svr.Get("/", ui);
        svr.Get("/ui", ui);

        svr.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
            send_json(res, json{
                {"object", "list"},
                {"data", json::array({
                    json{
                        {"id", cfg_.model_id},
                        {"object", "model"},
                        {"created", now_unix()},
                        {"owned_by", "nefon"},
                        {"context_length", effective_max_ctx()}
                    }
                })}
            });
        });

        // =====================================================================
        // POST /v1/chat/completions (OpenAI Chat Completions API: JSON + SSE)
        // =====================================================================
        svr.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
            Hash128 req_salt{};
            if (!auth_chat_req(req, res, req_salt)) return;
            ++requests_;

            json body;
            try {
                body = json::parse(req.body);
            } catch (const std::exception& e) {
                ++errors_;
                send_error(res, 400, e.what());
                return;
            }

            try {
                json messages = body.value("messages", json::array());
                if (!messages.is_array() || messages.empty()) {
                    ++errors_;
                    send_error(res, 400, "'messages' must be a non-empty array");
                    return;
                }
                messages = hf::nemochonk::NemoChonkChatEncoder::sanitize_messages(messages, true);
                json tools = body.contains("tools")
                    ? hf::nemochonk::NemoChonkChatEncoder::normalize_tools(body["tools"])
                    : json::array();

                bool parse_tools = !tools.empty();
                std::string forced_tool_name;
                bool force_tool = false;
                if (body.contains("tool_choice")) {
                    const auto& tc = body["tool_choice"];
                    if (tc.is_string()) {
                        const std::string mode = tc.get<std::string>();
                        if (mode == "none") {
                            parse_tools = false;
                            tools = json::array();
                        } else if (mode == "required") {
                            force_tool = true;
                        }
                    } else if (tc.is_object()) {
                        if (tc.contains("function") && tc["function"].is_object()) {
                            forced_tool_name = tc["function"].value("name", std::string());
                        } else if (tc.contains("name") && tc["name"].is_string()) {
                            forced_tool_name = tc["name"].get<std::string>();
                        }
                        if (!forced_tool_name.empty()) force_tool = true;
                    }
                }

                std::optional<bool> req_enable_thinking;
                if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean()) {
                    req_enable_thinking = body["enable_thinking"].get<bool>();
                } else if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object() &&
                           body["chat_template_kwargs"].contains("enable_thinking") &&
                           body["chat_template_kwargs"]["enable_thinking"].is_boolean()) {
                    req_enable_thinking = body["chat_template_kwargs"]["enable_thinking"].get<bool>();
                }
                const std::string req_effort = body.value("reasoning_effort", cfg_.default_reasoning_effort);
                auto [effort, think_enabled] = hf::nemochonk::NemoChonkChatEncoder::normalize_thinking_controls(
                    req_enable_thinking, req_effort);

                ChatEncodeOptions encode_opts;
                encode_opts.add_generation_prompt = true;
                encode_opts.enable_thinking = think_enabled;
                encode_opts.reasoning_effort = effort;
                encode_opts.preserve_thinking = body.value("preserve_thinking", cfg_.preserve_thinking);

                std::vector<int64_t> prompt_ids = chat_.render_tokens(messages, tools, encode_opts);
                std::string forced_prefix;
                if (force_tool) {
                    auto fsegs = hf::nemochonk::NemoChonkChatEncoder::forced_tool_segments(forced_tool_name);
                    for (const auto& seg : fsegs) {
                        forced_prefix += seg.text;
                        auto seg_ids = tok_.tokenize_segment(seg.text, seg.allow_special);
                        prompt_ids.insert(prompt_ids.end(), seg_ids.begin(), seg_ids.end());
                    }
                }

                GenerateOptions opts;
                opts.temperature = body.value("temperature", 0.7f);
                opts.top_p = std::clamp(body.value("top_p", 1.0f), 1e-5f, 1.0f);
                opts.top_k = body.value("top_k", 40);
                opts.min_p = std::clamp(body.value("min_p", 0.0f), 0.0f, 1.0f);
                opts.presence_penalty = body.value("presence_penalty", 0.0f);
                int req_max = cfg_.default_max_tokens;
                if (body.contains("max_completion_tokens") && body["max_completion_tokens"].is_number_integer()) {
                    req_max = body["max_completion_tokens"].get<int>();
                } else if (body.contains("max_tokens") && body["max_tokens"].is_number_integer()) {
                    req_max = body["max_tokens"].get<int>();
                }
                opts.max_tokens = std::clamp(req_max, 1, cfg_.cap_max_tokens);
                opts.seed = body.value("seed", uint64_t(0));
                opts.stop = parse_stops(body, "stop");
                opts.start_in_think = think_enabled && !force_tool;
                opts.is_anthropic = false;
                opts.stream = body.value("stream", false);
                opts.tenant_salt = req_salt;

                int client_tb = body.value("think_budget", 0);
                if (client_tb <= 0 && cfg_.think_budget_from_effort && !req_effort.empty()) {
                    client_tb = effort_think_budget(req_effort, opts.max_tokens);
                }
                opts.think_budget = think_limit(cfg_.think_budget, client_tb, opts.max_tokens);

                const bool include_usage = body.contains("stream_options") && body["stream_options"].is_object() &&
                                           body["stream_options"].value("include_usage", false);
                const uint64_t rid = ++request_seq_;
                const std::string id = "chatcmpl-nc-" + std::to_string(rid);
                const std::string model_out = cfg_.model_id;
                const uint64_t created_ts = now_unix();
                const std::string call_prefix = "call_" + std::to_string(rid) + "_";

                if (!opts.stream) {
                    std::atomic_bool cancel{false};
                    auto result = generate(rid, prompt_ids, opts, cancel);
                    const std::string combined = forced_prefix + result.raw_text;
                    auto parsed = hf::nemochonk::parse_nemochonk_response(
                        combined, opts.start_in_think, call_prefix, parse_tools, 0);
                    json message = {{"role", "assistant"}, {"content", parsed.content}};
                    if (!parsed.reasoning_content.empty()) {
                        message["reasoning_content"] = parsed.reasoning_content;
                    }
                    if (!parsed.tool_calls.empty()) {
                        message["tool_calls"] = parsed.openai_tool_calls();
                    }
                    const std::string finish = !parsed.tool_calls.empty() ? "tool_calls" : result.finish_reason;
                    const double decode_tps = (result.decode_ms > 0.0 && !result.output_ids.empty())
                        ? double(result.output_ids.size()) / (result.decode_ms / 1000.0) : 0.0;
                    send_json(res, json{
                        {"id", id},
                        {"object", "chat.completion"},
                        {"created", created_ts},
                        {"model", model_out},
                        {"choices", json::array({
                            json{
                                {"index", 0},
                                {"message", std::move(message)},
                                {"finish_reason", finish}
                            }
                        })},
                        {"usage", make_openai_usage(result.prompt_tokens,
                                                    static_cast<int>(result.output_ids.size()),
                                                    static_cast<int>(result.cached_tokens))},
                        {"timings", {
                            {"prompt_ms", result.prefill_ms},
                            {"decode_ms", result.decode_ms},
                            {"tokens_per_second", decode_tps},
                            {"spec_steps", result.spec_steps},
                            {"spec_accepted", result.spec_accepted}
                        }}
                    });
                    return;
                }

                // True incremental SSE streaming with Utf8StreamDecoder + NemoChonkStreamParser + cancel.
                res.set_chunked_content_provider(
                    "text/event-stream",
                    [this, rid, id, model_out, created_ts, call_prefix, prompt_ids, opts,
                     forced_prefix, parse_tools, include_usage](size_t, httplib::DataSink& sink) mutable -> bool {
                        auto send_chunk = [&](const json& delta, const json& finish_reason,
                                              const json* usage = nullptr) -> bool {
                            json chunk = {
                                {"id", id},
                                {"object", "chat.completion.chunk"},
                                {"created", created_ts},
                                {"model", model_out},
                                {"choices", json::array({
                                    json{{"index", 0}, {"delta", delta}, {"finish_reason", finish_reason}}
                                })}
                            };
                            if (usage) chunk["usage"] = *usage;
                            const std::string line = "data: " + chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                            return sink.write(line.data(), line.size());
                        };

                        if (!send_chunk(json{{"role", "assistant"}}, nullptr)) {
                            sink.done();
                            return false;
                        }

                        hf::nemochonk::NemoChonkStreamParser parser(opts.start_in_think, call_prefix, parse_tools, 0);
                        Utf8StreamDecoder utf8;
                        int tool_index = 0;

                        auto emit_delta = [&](const hf::nemochonk::NemoChonkStreamDelta& d) -> bool {
                            if (!d.reasoning_delta.empty()) {
                                if (!send_chunk(json{{"reasoning_content", d.reasoning_delta}}, nullptr)) return false;
                            }
                            if (!d.content_delta.empty()) {
                                if (!send_chunk(json{{"content", d.content_delta}}, nullptr)) return false;
                            }
                            for (const auto& tc : d.tool_calls) {
                                json jtc = tc.to_openai_json();
                                jtc["index"] = tool_index++;
                                if (!send_chunk(json{{"tool_calls", json::array({std::move(jtc)})}}, nullptr)) return false;
                            }
                            return true;
                        };

                        if (!forced_prefix.empty()) {
                            if (!emit_delta(parser.feed(forced_prefix))) {
                                sink.done();
                                return false;
                            }
                        }

                        std::atomic_bool cancel{false};
                        GenerateResult gres;
                        try {
                            gres = generate(
                                rid, prompt_ids, opts, cancel,
                                [&](int64_t tok_id) -> bool {
                                    if (!sink.is_writable()) return false;
                                    const std::string piece = utf8.push(tok_.decode_one(tok_id, /*skip_special_tokens=*/false));
                                    if (!piece.empty()) {
                                        if (!emit_delta(parser.feed(piece))) return false;
                                    }
                                    return sink.is_writable();
                                },
                                [&]() -> bool { return !sink.is_writable(); });
                        } catch (const std::exception& e) {
                            ++errors_;
                            std::fprintf(stderr, "[NemoChonkServer] stream error (rid=%llu): %s\n",
                                         static_cast<unsigned long long>(rid), e.what());
                            std::fflush(stderr);
                            const std::string msg = e.what();
                            sink.done();
                            if (msg.find("illegal memory access") != std::string::npos ||
                                msg.find("unspecified launch failure") != std::string::npos ||
                                msg.find("an illegal instruction") != std::string::npos) {
                                std::fprintf(stderr, "[NemoChonkServer] FATAL sticky CUDA error — exiting for systemd auto-restart\n");
                                std::fflush(stderr);
                                std::_Exit(1);
                            }
                            return true;
                        } catch (...) {
                            ++errors_;
                            std::fprintf(stderr, "[NemoChonkServer] stream unknown exception (rid=%llu)\n",
                                         static_cast<unsigned long long>(rid));
                            std::fflush(stderr);
                            sink.done();
                            return true;
                        }

                        const std::string tail_u8 = utf8.flush();
                        (void)emit_delta(parser.finish(tail_u8));

                        const std::string finish = (tool_index > 0) ? "tool_calls" : gres.finish_reason;
                        (void)send_chunk(json::object(), finish);
                        if (include_usage) {
                            const json usage = make_openai_usage(
                                gres.prompt_tokens,
                                static_cast<int>(gres.output_ids.size()),
                                static_cast<int>(gres.cached_tokens));
                            json uj = {
                                {"id", id},
                                {"object", "chat.completion.chunk"},
                                {"created", created_ts},
                                {"model", model_out},
                                {"choices", json::array()},
                                {"usage", usage}
                            };
                            const std::string uline = "data: " + uj.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                            (void)sink.write(uline.data(), uline.size());
                        }
                        const std::string done = "data: [DONE]\n\n";
                        (void)sink.write(done.data(), done.size());
                        sink.done();
                        return true;
                    });
            } catch (const std::exception& e) {
                ++errors_;
                send_error(res, 500, e.what());
            }
        });

        // =====================================================================
        // POST /v1/messages/count_tokens & POST /v1/messages (Anthropic API)
        // =====================================================================
        svr.Post("/v1/messages/count_tokens", [&](const httplib::Request& req, httplib::Response& res) {
            Hash128 req_salt{};
            if (!auth_chat_req(req, res, req_salt)) return;
            try {
                const auto body = json::parse(req.body);
                json messages, tools;
                convert_anthropic_to_openai(body, messages, tools);
                messages = hf::nemochonk::NemoChonkChatEncoder::sanitize_messages(messages, true);
                tools = hf::nemochonk::NemoChonkChatEncoder::normalize_tools(tools);
                ChatEncodeOptions copts = parse_anthropic_think_opts(body);
                copts.preserve_thinking = cfg_.preserve_thinking;
                auto ids = chat_.render_tokens(messages, tools, copts);
                send_json(res, json{{"input_tokens", ids.size()}});
            } catch (const std::exception& e) {
                ++errors_;
                send_error(res, 400, e.what());
            }
        });

        svr.Post("/v1/messages", [&](const httplib::Request& req, httplib::Response& res) {
            Hash128 req_salt{};
            if (!auth_chat_req(req, res, req_salt)) return;
            ++requests_;

            json body;
            try {
                body = json::parse(req.body);
            } catch (const std::exception& e) {
                ++errors_;
                send_error(res, 400, e.what());
                return;
            }

            try {
                json messages, tools;
                convert_anthropic_to_openai(body, messages, tools);
                if (!messages.is_array() || messages.empty()) {
                    ++errors_;
                    send_error(res, 400, "'messages' must be a non-empty array");
                    return;
                }
                messages = hf::nemochonk::NemoChonkChatEncoder::sanitize_messages(messages, true);
                tools = hf::nemochonk::NemoChonkChatEncoder::normalize_tools(tools);

                ChatEncodeOptions copts = parse_anthropic_think_opts(body);
                copts.add_generation_prompt = true;
                copts.preserve_thinking = cfg_.preserve_thinking;
                auto [effort, think_enabled] = hf::nemochonk::NemoChonkChatEncoder::normalize_thinking_controls(
                    copts.enable_thinking, copts.reasoning_effort);
                copts.enable_thinking = think_enabled;
                copts.reasoning_effort = effort;

                const bool parse_tools = !tools.empty();
                std::vector<int64_t> prompt_ids = chat_.render_tokens(messages, tools, copts);

                GenerateOptions opts;
                opts.temperature = body.value("temperature", 1.0f);
                opts.top_p = std::clamp(body.value("top_p", 1.0f), 1e-5f, 1.0f);
                opts.top_k = body.value("top_k", 40);
                opts.min_p = std::clamp(body.value("min_p", 0.0f), 0.0f, 1.0f);
                opts.presence_penalty = body.value("presence_penalty", 0.0f);
                opts.max_tokens = std::clamp(body.value("max_tokens", cfg_.default_max_tokens), 1, cfg_.cap_max_tokens);
                opts.seed = body.value("seed", uint64_t(0));
                opts.stop = parse_stops(body, "stop_sequences");
                opts.start_in_think = think_enabled;
                opts.is_anthropic = true;
                opts.stream = body.value("stream", false);
                opts.tenant_salt = req_salt;
                const int anthropic_tb = resolve_anthropic_think_budget(body, cfg_.think_budget);
                opts.think_budget = think_limit(cfg_.think_budget, anthropic_tb > 0 ? anthropic_tb : 0, opts.max_tokens);

                const uint64_t rid = ++request_seq_;
                const std::string msg_id = "msg_nc_" + std::to_string(rid);
                const std::string model_out = cfg_.model_id;
                const std::string call_prefix = "toolu_" + std::to_string(rid) + "_";

                if (!opts.stream) {
                    std::atomic_bool cancel{false};
                    auto result = generate(rid, prompt_ids, opts, cancel);
                    auto parsed = hf::nemochonk::parse_nemochonk_response(
                        result.raw_text, opts.start_in_think, call_prefix, parse_tools, 0);
                    json content = json::array();
                    if (!parsed.reasoning_content.empty()) {
                        content.push_back(json{{"type", "thinking"}, {"thinking", parsed.reasoning_content}, {"signature", ""}});
                    }
                    if (!parsed.content.empty() || parsed.tool_calls.empty()) {
                        content.push_back(json{{"type", "text"}, {"text", parsed.content}});
                    }
                    for (const auto& tc : parsed.tool_calls) {
                        json input_obj = json::object();
                        try { input_obj = json::parse(tc.arguments); } catch (...) {}
                        content.push_back(json{{"type", "tool_use"}, {"id", tc.id}, {"name", tc.name}, {"input", std::move(input_obj)}});
                    }
                    const std::string stop_reason = !parsed.tool_calls.empty()
                        ? "tool_use"
                        : (result.finish_reason == "stop" ? "end_turn" : "max_tokens");
                    send_json(res, json{
                        {"id", msg_id},
                        {"type", "message"},
                        {"role", "assistant"},
                        {"model", model_out},
                        {"content", std::move(content)},
                        {"stop_reason", stop_reason},
                        {"stop_sequence", result.matched_stop.empty() ? json(nullptr) : json(result.matched_stop)},
                        {"usage", {
                            {"input_tokens", result.prompt_tokens},
                            {"output_tokens", result.output_ids.size()},
                            {"cache_read_input_tokens", result.cached_tokens}
                        }}
                    });
                    return;
                }

                // True incremental Anthropic SSE stream
                res.set_chunked_content_provider(
                    "text/event-stream",
                    [this, rid, msg_id, model_out, call_prefix, prompt_ids, opts, parse_tools]
                    (size_t, httplib::DataSink& sink) mutable -> bool {
                        auto send_event = [&](const std::string& type, const json& data) -> bool {
                            const std::string ev = "event: " + type + "\ndata: " +
                                data.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                            return sink.write(ev.data(), ev.size());
                        };

                        if (!send_event("message_start", json{
                                {"type", "message_start"},
                                {"message", {
                                    {"id", msg_id},
                                    {"type", "message"},
                                    {"role", "assistant"},
                                    {"model", model_out},
                                    {"content", json::array()},
                                    {"stop_reason", nullptr},
                                    {"stop_sequence", nullptr},
                                    {"usage", {{"input_tokens", prompt_ids.size()}, {"output_tokens", 0}}}
                                }}
                            })) {
                            sink.done();
                            return false;
                        }

                        hf::nemochonk::NemoChonkStreamParser parser(opts.start_in_think, call_prefix, parse_tools, 0);
                        Utf8StreamDecoder utf8;
                        int block_idx = 0;
                        int open_kind = 0; // 0=none, 1=thinking, 2=text
                        bool any_tool = false;
                        bool any_block_emitted = false;

                        auto close_open_block = [&]() -> bool {
                            if (open_kind == 0) return true;
                            const bool ok = send_event("content_block_stop", json{
                                {"type", "content_block_stop"}, {"index", block_idx}
                            });
                            ++block_idx;
                            open_kind = 0;
                            return ok;
                        };

                        auto emit_delta = [&](const hf::nemochonk::NemoChonkStreamDelta& d) -> bool {
                            if (!d.reasoning_delta.empty()) {
                                if (open_kind != 1) {
                                    if (!close_open_block()) return false;
                                    if (!send_event("content_block_start", json{
                                            {"type", "content_block_start"},
                                            {"index", block_idx},
                                            {"content_block", {{"type", "thinking"}, {"thinking", ""}}}
                                        })) return false;
                                    open_kind = 1;
                                    any_block_emitted = true;
                                }
                                if (!send_event("content_block_delta", json{
                                        {"type", "content_block_delta"},
                                        {"index", block_idx},
                                        {"delta", {{"type", "thinking_delta"}, {"thinking", d.reasoning_delta}}}
                                    })) return false;
                            }
                            if (!d.content_delta.empty()) {
                                if (open_kind != 2) {
                                    if (!close_open_block()) return false;
                                    if (!send_event("content_block_start", json{
                                            {"type", "content_block_start"},
                                            {"index", block_idx},
                                            {"content_block", {{"type", "text"}, {"text", ""}}}
                                        })) return false;
                                    open_kind = 2;
                                    any_block_emitted = true;
                                }
                                if (!send_event("content_block_delta", json{
                                        {"type", "content_block_delta"},
                                        {"index", block_idx},
                                        {"delta", {{"type", "text_delta"}, {"text", d.content_delta}}}
                                    })) return false;
                            }
                            for (const auto& tc : d.tool_calls) {
                                if (!close_open_block()) return false;
                                any_tool = true;
                                any_block_emitted = true;
                                if (!send_event("content_block_start", json{
                                        {"type", "content_block_start"},
                                        {"index", block_idx},
                                        {"content_block", {{"type", "tool_use"}, {"id", tc.id}, {"name", tc.name}, {"input", json::object()}}}
                                    })) return false;
                                if (!send_event("content_block_delta", json{
                                        {"type", "content_block_delta"},
                                        {"index", block_idx},
                                        {"delta", {{"type", "input_json_delta"}, {"partial_json", tc.arguments}}}
                                    })) return false;
                                if (!send_event("content_block_stop", json{
                                        {"type", "content_block_stop"}, {"index", block_idx}
                                    })) return false;
                                ++block_idx;
                            }
                            return true;
                        };

                        std::atomic_bool cancel{false};
                        GenerateResult gres;
                        try {
                            gres = generate(
                                rid, prompt_ids, opts, cancel,
                                [&](int64_t tok_id) -> bool {
                                    if (!sink.is_writable()) return false;
                                    const std::string piece = utf8.push(tok_.decode_one(tok_id, /*skip_special_tokens=*/false));
                                    if (!piece.empty()) {
                                        if (!emit_delta(parser.feed(piece))) return false;
                                    }
                                    return sink.is_writable();
                                },
                                [&]() -> bool { return !sink.is_writable(); });
                        } catch (const std::exception& e) {
                            ++errors_;
                            std::fprintf(stderr, "[NemoChonkServer] stream error (rid=%llu): %s\n",
                                         static_cast<unsigned long long>(rid), e.what());
                            std::fflush(stderr);
                            const std::string msg = e.what();
                            sink.done();
                            if (msg.find("illegal memory access") != std::string::npos ||
                                msg.find("unspecified launch failure") != std::string::npos ||
                                msg.find("an illegal instruction") != std::string::npos) {
                                std::fprintf(stderr, "[NemoChonkServer] FATAL sticky CUDA error — exiting for systemd auto-restart\n");
                                std::fflush(stderr);
                                std::_Exit(1);
                            }
                            return true;
                        } catch (...) {
                            ++errors_;
                            std::fprintf(stderr, "[NemoChonkServer] stream unknown exception (rid=%llu)\n",
                                         static_cast<unsigned long long>(rid));
                            std::fflush(stderr);
                            sink.done();
                            return true;
                        }

                        const std::string tail_u8 = utf8.flush();
                        (void)emit_delta(parser.finish(tail_u8));

                        if (!any_block_emitted) {
                            (void)send_event("content_block_start", json{
                                {"type", "content_block_start"},
                                {"index", block_idx},
                                {"content_block", {{"type", "text"}, {"text", ""}}}
                            });
                            (void)send_event("content_block_delta", json{
                                {"type", "content_block_delta"},
                                {"index", block_idx},
                                {"delta", {{"type", "text_delta"}, {"text", ""}}}
                            });
                            open_kind = 2;
                        }
                        (void)close_open_block();

                        const std::string stop_reason = any_tool
                            ? "tool_use"
                            : (gres.finish_reason == "stop" ? "end_turn" : "max_tokens");
                        (void)send_event("message_delta", json{
                            {"type", "message_delta"},
                            {"delta", {
                                {"stop_reason", stop_reason},
                                {"stop_sequence", gres.matched_stop.empty() ? json(nullptr) : json(gres.matched_stop)}
                            }},
                            {"usage", {{"output_tokens", gres.output_ids.size()}}}
                        });
                        (void)send_event("message_stop", json{{"type", "message_stop"}});
                        sink.done();
                        return true;
                    });
            } catch (const std::exception& e) {
                ++errors_;
                send_error(res, 500, e.what());
            }
        });

        register_memory_routes();
    }

    void register_memory_routes() {
        svr.Post("/v1/memory/ingest", [&](const httplib::Request& req, httplib::Response& res) {
            const auto pol = auth_memory_req(req, res);
            if (!pol) return;

            json body;
            try { body = json::parse(req.body); }
            catch (const std::exception& e) { ++errors_; send_error(res, 400, e.what()); return; }

            const std::string text = body.value("text", std::string());
            if (text.empty()) { send_error(res, 400, "'text' is required"); return; }
            const std::string scope = body.value("scope", pol->write_scope);
            if (lsa_auth_.enabled() && !LsaAuthRegistry::can_write(*pol, scope)) {
                ++errors_;
                send_error(res, 403, "Forbidden: principal cannot write to scope " + scope);
                return;
            }

            const std::string timestamp = body.value("timestamp", std::string());
            const std::string episode_id = body.value("episode_id",
                "ep_" + std::to_string(now_unix()) + "_" + std::to_string(++request_seq_));
            const bool use_photon = body.value("use_photon", true);
            const json metadata = body.value("metadata", json::object());

            const auto t0 = Clock::now();
            try {
                std::string full_text = text;
                if (!timestamp.empty() && text.rfind("[Episode ", 0) != 0) {
                    full_text = "[Episode " + timestamp + " | user: default]\n" + text;
                }
                std::vector<int64_t> ids = tok_.tokenize_segment(full_text, /*allow_special=*/true);
                const int max_ep_toks = std::min(std::max(16, effective_max_ctx() - 64), 32768);
                if (static_cast<int>(ids.size()) > max_ep_toks) ids.resize(static_cast<size_t>(max_ep_toks));
                const int orig_tokens = static_cast<int>(ids.size());
                const int64_t pad_id = (tok_.eot_token_id() >= 0) ? tok_.eot_token_id() : 2;
                while ((ids.size() & 3u) != 0u || ids.empty()) ids.push_back(pad_id);
                const int n_blks = static_cast<int>(ids.size()) / 4;

                std::vector<uint16_t> full_k, q_dummy;
                double gpu_ms = 0.0;
                {
                    std::lock_guard<std::mutex> lock(gen_mtx_);
                    const auto tg0 = Clock::now();
                    engine_.extract_qsa_indexer_nope(
                        ids.data(), static_cast<int>(ids.size()),
                        /*extract_keys=*/true, /*extract_queries=*/false,
                        use_photon, full_k, q_dummy);
                    gpu_ms = ms_since(tg0);
                }

                auto keys = pack_qsa_keys_nope64_l05(full_k.data(), n_blks);
                std::vector<std::string> block_texts;
                block_texts.reserve(static_cast<size_t>(n_blks));
                for (int b = 0; b < n_blks; ++b) {
                    std::vector<int64_t> slice(ids.begin() + b * 4, ids.begin() + (b + 1) * 4);
                    block_texts.push_back(tok_.decode(slice, /*skip_special_tokens=*/true));
                }

                auto ir = lsa_memory_->ingest(
                    scope, episode_id, timestamp, text, orig_tokens, n_blks,
                    keys.data(), block_texts, metadata);
                const double total_ms = ms_since(t0);
                send_json(res, json{
                    {"episode_id", ir.episode_id},
                    {"scope", ir.scope},
                    {"n_tokens", ir.n_tokens},
                    {"n_blks", ir.n_blks},
                    {"total_scope_episodes", ir.total_scope_episodes},
                    {"total_scope_buckets", ir.total_scope_buckets},
                    {"gpu_ms", std::round(gpu_ms * 100.0) / 100.0},
                    {"index_ms", std::round(ir.index_ms * 100.0) / 100.0},
                    {"total_ms", std::round(total_ms * 100.0) / 100.0}
                });
            } catch (const std::exception& e) {
                ++errors_;
                send_error(res, 500, e.what());
            }
        });

        svr.Post("/v1/memory/recall", [&](const httplib::Request& req, httplib::Response& res) {
            const auto pol = auth_memory_req(req, res);
            if (!pol) return;

            json body;
            try { body = json::parse(req.body); }
            catch (const std::exception& e) { ++errors_; send_error(res, 400, e.what()); return; }

            const std::string query = body.value("query", std::string());
            if (query.empty()) { send_error(res, 400, "'query' is required"); return; }

            const int top_k = std::clamp(body.value("top_k", 5), 1, 50);
            const int top_buckets = std::clamp(body.value("top_buckets", 96), 8, 512);
            const bool include_text = body.value("include_text", false);
            const std::string mode = body.value("mode", std::string("hybrid"));

            std::vector<std::string> req_scopes;
            if (body.contains("scopes") && body["scopes"].is_array()) {
                req_scopes = body["scopes"].get<std::vector<std::string>>();
            }
            std::vector<std::string> allowed;
            if (lsa_auth_.enabled()) {
                if (!LsaAuthRegistry::resolve_read_scopes(*pol, req_scopes, allowed)) {
                    ++errors_;
                    send_error(res, 403, "Forbidden: requested scope not in principal read_scopes");
                    return;
                }
            } else {
                allowed = req_scopes.empty() ? pol->read_scopes : req_scopes;
            }

            const auto t0 = Clock::now();
            try {
                std::vector<float> q_nope;
                int n_q_vecs = 0;
                double gpu_q_ms = 0.0;
                if (mode != "bm25") {
                    const std::string q_prompt = "[Query | user: default]\nuser: " + query;
                    std::vector<int64_t> q_ids = tok_.tokenize_segment(q_prompt, /*allow_special=*/true);
                    if (q_ids.size() > 512) q_ids.resize(512);
                    if (!q_ids.empty()) {
                        std::vector<uint16_t> k_dummy, q_full;
                        {
                            std::lock_guard<std::mutex> lock(gen_mtx_);
                            const auto tg0 = Clock::now();
                            engine_.extract_qsa_indexer_nope(
                                q_ids.data(), static_cast<int>(q_ids.size()),
                                /*extract_keys=*/false, /*extract_queries=*/true,
                                /*use_photon=*/false, k_dummy, q_full);
                            gpu_q_ms = ms_since(tg0);
                        }
                        q_nope = pack_qsa_queries_nope64_l05(q_full.data(), static_cast<int>(q_ids.size()), 0, 2);
                        n_q_vecs = static_cast<int>(q_nope.size() / (LsaMemoryBank::NUM_RET_LAYERS * LsaMemoryBank::NOPE_DIM));
                    }
                }
                auto hits = lsa_memory_->recall(
                    allowed, query, q_nope.empty() ? nullptr : q_nope.data(), n_q_vecs,
                    top_k, top_buckets, include_text, mode);
                json arr = json::array();
                for (const auto& h : hits) {
                    json item = {
                        {"episode_id", h.episode_id},
                        {"scope", h.scope},
                        {"timestamp", h.timestamp},
                        {"score", h.score},
                        {"lsa_score", h.lsa_score},
                        {"bm25_score", h.bm25_score},
                        {"snippet", h.snippet},
                        {"metadata", h.metadata}
                    };
                    if (include_text) item["text"] = h.text;
                    arr.push_back(std::move(item));
                }
                const double total_ms = ms_since(t0);
                send_json(res, json{
                    {"results", std::move(arr)},
                    {"scopes_searched", allowed},
                    {"mode", mode},
                    {"gpu_q_ms", std::round(gpu_q_ms * 100.0) / 100.0},
                    {"recall_ms", std::round(total_ms * 100.0) / 100.0}
                });
            } catch (const std::exception& e) {
                ++errors_;
                send_error(res, 500, e.what());
            }
        });

        auto handle_get_episode = [&](const httplib::Request& req, httplib::Response& res,
                                      const std::string& ep_id) {
            const auto pol = auth_memory_req(req, res);
            if (!pol) return;
            if (ep_id.empty()) { send_error(res, 400, "'episode_id' is required"); return; }
            std::vector<std::string> scopes = pol->read_scopes;
            if (req.has_param("scope")) {
                const auto scope = req.get_param_value("scope");
                if (lsa_auth_.enabled() && !LsaAuthRegistry::can_read(*pol, scope)) {
                    ++errors_;
                    send_error(res, 403, "Forbidden: cannot read scope " + scope);
                    return;
                }
                scopes = {scope};
            }
            LsaEpisodeRecord rec;
            if (!lsa_memory_->get_episode(scopes, ep_id, rec)) {
                send_error(res, 404, "Episode not found");
                return;
            }
            send_json(res, json{
                {"episode_id", rec.episode_id},
                {"scope", rec.scope},
                {"timestamp", rec.timestamp},
                {"n_tokens", rec.n_tokens},
                {"n_blks", rec.n_blks},
                {"text", rec.text},
                {"metadata", rec.metadata}
            });
        };

        svr.Get(R"(/v1/memory/episode/(.+))", [handle_get_episode](const httplib::Request& req, httplib::Response& res) {
            handle_get_episode(req, res, req.matches[1].str());
        });
        svr.Get("/v1/memory/episode", [handle_get_episode](const httplib::Request& req, httplib::Response& res) {
            handle_get_episode(req, res, req.has_param("episode_id") ? req.get_param_value("episode_id") : std::string());
        });

        svr.Post("/v1/memory/drop_scope", [&](const httplib::Request& req, httplib::Response& res) {
            const auto pol = auth_memory_req(req, res);
            if (!pol) return;
            try {
                const auto body = json::parse(req.body);
                const auto scope = body.value("scope", std::string());
                if (scope.empty()) { send_error(res, 400, "'scope' is required"); return; }
                if (!LsaAuthRegistry::can_drop_scope(*pol, scope)) {
                    ++errors_;
                    send_error(res, 403, "Forbidden: only owned session:<principal>:<id> or ephemeral scopes can be dropped");
                    return;
                }
                send_json(res, json{{"dropped", lsa_memory_->drop_scope(scope)}, {"scope", scope}});
            } catch (const std::exception& e) {
                ++errors_;
                send_error(res, 400, e.what());
            }
        });

        auto handle_forget = [&](const httplib::Request& req, httplib::Response& res,
                                 const std::string& ep_id) {
            const auto pol = auth_memory_req(req, res);
            if (!pol) return;
            if (ep_id.empty()) { send_error(res, 400, "'episode_id' is required"); return; }
            if (!lsa_memory_->forget_episode(pol->write_scope, ep_id)) {
                send_error(res, 404, "Episode not found in writable scope");
                return;
            }
            send_json(res, json{{"forgotten", true}, {"episode_id", ep_id}, {"scope", pol->write_scope}});
        };

        svr.Post(R"(/v1/memory/forget/(.+))", [handle_forget](const httplib::Request& req, httplib::Response& res) {
            handle_forget(req, res, req.matches[1].str());
        });
        svr.Post("/v1/memory/forget", [&, handle_forget](const httplib::Request& req, httplib::Response& res) {
            std::string ep_id;
            try {
                if (!req.body.empty()) ep_id = json::parse(req.body).value("episode_id", std::string());
            } catch (const std::exception& e) {
                ++errors_;
                send_error(res, 400, e.what());
                return;
            }
            handle_forget(req, res, ep_id);
        });

        svr.Post("/v1/memory/compact", [&](const httplib::Request& req, httplib::Response& res) {
            const auto pol = auth_memory_req(req, res);
            if (!pol) return;
            const auto t0 = Clock::now();
            const bool ok = lsa_memory_->compact_scope(pol->write_scope);
            const double ms = ms_since(t0);
            send_json(res, json{
                {"compacted", ok},
                {"scope", pol->write_scope},
                {"compact_ms", std::round(ms * 100.0) / 100.0}
            });
        });

        svr.Get("/v1/memory/stats", [&](const httplib::Request& req, httplib::Response& res) {
            const auto pol = auth_memory_req(req, res);
            if (!pol) return;
            json arr = json::array();
            for (const auto& s : lsa_memory_->stats(pol->read_scopes)) {
                arr.push_back({
                    {"scope", s.scope},
                    {"episodes_live", s.episodes_live},
                    {"episodes_tombstoned", s.episodes_tombstoned},
                    {"total_blocks", s.total_blocks},
                    {"total_tokens", s.total_tokens},
                    {"buckets_per_layer", s.buckets_per_layer},
                    {"tree_nodes_per_layer", s.tree_nodes_per_layer},
                    {"index_kib_fp32", std::round(s.index_kib_fp32 * 100.0) / 100.0}
                });
            }
            send_json(res, json{{"principal", pol->principal_id}, {"scopes", std::move(arr)}});
        });

        svr.Post("/v1/memory/reload_acl", [&](const httplib::Request& req, httplib::Response& res) {
            if (!lsa_auth_.enabled() || !lsa_auth_.has_acl_file()) {
                send_error(res, 400, "LSA auth ACL file is not configured (start with --memory-acl)");
                return;
            }
            const auto pol = lsa_auth_.authenticate_header(req.get_header_value("Authorization"));
            if (!pol) {
                ++errors_;
                send_error(res, 401, "Unauthorized: valid Bearer token required");
                return;
            }
            if (!pol->admin) {
                ++errors_;
                send_error(res, 403, "Forbidden: admin principal required for ACL reload");
                return;
            }
            try {
                const size_t count = lsa_auth_.reload_from_file();
                send_json(res, json{
                    {"reloaded", true},
                    {"principals", count},
                    {"generation", lsa_auth_.generation()}
                });
            } catch (const std::exception& e) {
                ++errors_;
                send_error(res, 400, e.what());
            }
        });
    }

    int bind() {
        if (bound_) return bound_port_;
        if (cfg_.port == 0) {
            bound_port_ = svr.bind_to_any_port(cfg_.host);
            if (bound_port_ <= 0) {
                throw std::runtime_error("NemoChonkHttpServer failed to bind ephemeral port on " + cfg_.host);
            }
        } else {
            if (!svr.bind_to_port(cfg_.host, cfg_.port)) {
                throw std::runtime_error("NemoChonkHttpServer failed to bind " + cfg_.host + ":" + std::to_string(cfg_.port));
            }
            bound_port_ = cfg_.port;
        }
        bound_ = true;
        return bound_port_;
    }

    void listen_after_bind() {
        if (!bound_) (void)bind();
        std::fprintf(stderr, "[NemoChonkServer] Listening on http://%s:%d/v1 (OpenAI + Anthropic + LSA, model=%s)\n",
                     cfg_.host.c_str(), bound_port_, cfg_.model_id.c_str());
        svr.listen_after_bind();
    }

    void run() {
        (void)bind();
        listen_after_bind();
    }

    void stop() { svr.stop(); }
};

NemoChonkHttpServer::NemoChonkHttpServer(NemoChonkEngine& engine,
                                         const hf::Qwen4Tokenizer& tokenizer,
                                         const ServerConfig& config)
    : impl_(std::make_unique<Impl>(engine, tokenizer, config)) {}
NemoChonkHttpServer::~NemoChonkHttpServer() = default;
int NemoChonkHttpServer::bind() { return impl_->bind(); }
void NemoChonkHttpServer::listen_after_bind() { impl_->listen_after_bind(); }
void NemoChonkHttpServer::run() { impl_->run(); }
void NemoChonkHttpServer::stop() { impl_->stop(); }
int NemoChonkHttpServer::bound_port() const { return impl_->bound_port_; }

} // namespace hf
