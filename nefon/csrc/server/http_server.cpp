#include "http_server.hpp"
#include "server_helpers.hpp"
#ifndef NEFON_VERSION
#define NEFON_VERSION "dev"
#endif
#define CPPHTTPLIB_TCP_NODELAY true
#include "httplib.h"
#include "json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <ctime>
#include <memory>
#include <numeric>
#include <random>

namespace hf {

namespace {

static uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double uniform01(uint64_t& rng) {
    return static_cast<double>(splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0);
}

static std::string make_req_id(uint64_t seq) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "chatcmpl-hf-%08llx",
                  static_cast<unsigned long long>(seq ^ static_cast<uint64_t>(std::time(nullptr))));
    return buf;
}

static std::string make_anthropic_msg_id(uint64_t seq) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "msg_hf_%08llx",
                  static_cast<unsigned long long>(seq ^ static_cast<uint64_t>(std::time(nullptr))));
    return buf;
}

// Convert Anthropic Messages API request (`system`, `messages`, `tools`) into OpenAI-style
// messages + tools consumable by Qwen4ChatEncoder::render_tokens!
static void convert_anthropic_to_openai(
    const nlohmann::json& body,
    nlohmann::json& out_messages,
    nlohmann::json& out_tools
) {
    out_messages = nlohmann::json::array();
    out_tools    = nlohmann::json::array();

    // 1. Top-level `system` (string OR array of {type:"text", text:...})
    if (body.contains("system")) {
        const auto& sys = body["system"];
        std::string sys_text;
        if (sys.is_string()) {
            sys_text = sys.get<std::string>();
        } else if (sys.is_array()) {
            for (const auto& blk : sys) {
                if (blk.is_object() && blk.value("type", "") == "text" && blk.contains("text") && blk["text"].is_string()) {
                    if (!sys_text.empty()) sys_text += "\n\n";
                    sys_text += blk["text"].get<std::string>();
                }
            }
        }
        if (!sys_text.empty()) {
            out_messages.push_back({{"role", "system"}, {"content", sys_text}});
        }
    }

    // 2. `messages` array
    if (body.contains("messages") && body["messages"].is_array()) {
        for (const auto& m : body["messages"]) {
            if (!m.is_object()) continue;
            const std::string role = m.value("role", "user");
            if (!m.contains("content")) {
                out_messages.push_back({{"role", role}, {"content", ""}});
                continue;
            }
            const auto& content = m["content"];
            if (content.is_string()) {
                out_messages.push_back({{"role", role}, {"content", content.get<std::string>()}});
                continue;
            }
            if (!content.is_array()) {
                out_messages.push_back({{"role", role}, {"content", content.dump()}});
                continue;
            }

            if (role == "assistant") {
                std::string text_acc, think_acc;
                nlohmann::json tcalls = nlohmann::json::array();
                for (const auto& blk : content) {
                    if (!blk.is_object()) continue;
                    const std::string btype = blk.value("type", "");
                    if (btype == "text" && blk.contains("text") && blk["text"].is_string()) {
                        text_acc += blk["text"].get<std::string>();
                    } else if (btype == "thinking" && blk.contains("thinking") && blk["thinking"].is_string()) {
                        think_acc += blk["thinking"].get<std::string>();
                    } else if (btype == "tool_use") {
                        const std::string tid   = blk.value("id", "");
                        const std::string tname = blk.value("name", "");
                        std::string args_str = "{}";
                        if (blk.contains("input")) {
                            args_str = blk["input"].is_string() ? blk["input"].get<std::string>() : blk["input"].dump();
                        }
                        tcalls.push_back({
                            {"id", tid},
                            {"type", "function"},
                            {"function", {{"name", tname}, {"arguments", args_str}}}
                        });
                    }
                }
                nlohmann::json omsg = {{"role", "assistant"}, {"content", text_acc}};
                if (!think_acc.empty()) omsg["reasoning_content"] = think_acc;
                if (!tcalls.empty())    omsg["tool_calls"] = tcalls;
                out_messages.push_back(std::move(omsg));
            } else {
                // User message: tool_result blocks become separate "tool"
                // messages; text/image/video blocks are collected into an
                // OpenAI-style content array (prepare_visuals expands the
                // visual ones into vision placeholders downstream).
                nlohmann::json user_blocks = nlohmann::json::array();
                bool emitted_tool = false;
                for (const auto& blk : content) {
                    if (!blk.is_object()) continue;
                    const std::string btype = blk.value("type", "");
                    if (btype == "tool_result") {
                        std::string tr_text;
                        if (blk.contains("content")) {
                            const auto& trc = blk["content"];
                            if (trc.is_string()) {
                                tr_text = trc.get<std::string>();
                            } else if (trc.is_array()) {
                                for (const auto& sb : trc) {
                                    if (sb.is_object() && sb.value("type", "") == "text" && sb.contains("text") && sb["text"].is_string()) {
                                        if (!tr_text.empty()) tr_text += "\n";
                                        tr_text += sb["text"].get<std::string>();
                                    }
                                }
                            } else if (!trc.is_null()) {
                                tr_text = trc.dump();
                            }
                        }
                        out_messages.push_back({
                            {"role", "tool"},
                            {"tool_call_id", blk.value("tool_use_id", "")},
                            {"content", tr_text}
                        });
                        emitted_tool = true;
                    } else if (btype == "text" && blk.contains("text") && blk["text"].is_string()) {
                        user_blocks.push_back({{"type", "text"}, {"text", blk["text"].get<std::string>()}});
                    } else if (btype == "image" || btype == "video") {
                        user_blocks.push_back(blk);  // pass through for prepare_visuals
                    }
                }
                if (!user_blocks.empty() || !emitted_tool) {
                    out_messages.push_back({{"role", "user"}, {"content", std::move(user_blocks)}});
                }
            }
        }
    }

    // 3. `tools` array ({name, description, input_schema} -> OpenAI function tool)
    if (body.contains("tools") && body["tools"].is_array()) {
        for (const auto& t : body["tools"]) {
            if (!t.is_object()) continue;
            const std::string tname = t.value("name", "");
            if (tname.empty()) continue;
            nlohmann::json params = (t.contains("input_schema") && t["input_schema"].is_object())
                ? t["input_schema"]
                : nlohmann::json{{"type", "object"}, {"properties", nlohmann::json::object()}};
            out_tools.push_back({
                {"type", "function"},
                {"function", {
                    {"name", tname},
                    {"description", t.value("description", "")},
                    {"parameters", std::move(params)}
                }}
            });
        }
    }
}

static ChatEncodeOptions parse_anthropic_think_opts(const nlohmann::json& body) {
    ChatEncodeOptions copts;
    copts.add_generation_prompt = true;
    copts.preserve_thinking = false;
    if (body.contains("thinking") && body["thinking"].is_object()) {
        const std::string ttype = body["thinking"].value("type", "disabled");
        copts.enable_thinking = (ttype != "disabled");
    } else if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean()) {
        copts.enable_thinking = body["enable_thinking"].get<bool>();
    } else {
        // Strict Anthropic Messages API: emit thinking blocks only when explicitly requested
        copts.enable_thinking = false;
    }
    return copts;
}

static bool has_stop_match(const std::string& text, const std::vector<std::string>& stops, size_t& cut_pos) {
    cut_pos = std::string::npos;
    for (const auto& s : stops) {
        if (s.empty()) continue;
        size_t pos = text.find(s);
        if (pos != std::string::npos && (cut_pos == std::string::npos || pos < cut_pos)) {
            cut_pos = pos;
        }
    }
    return cut_pos != std::string::npos;
}

static float json_float_or(const nlohmann::json& obj, const char* key, float def) {
    auto it = obj.find(key);
    if (it != obj.end() && it->is_number()) return it->get<float>();
    return def;
}

static int json_int_or(const nlohmann::json& obj, const char* key, int def) {
    auto it = obj.find(key);
    if (it != obj.end() && it->is_number_integer()) return it->get<int>();
    return def;
}

// Incremental SSE splitter separating normal assistant text from <tool_call>...</tool_call> blocks
// so OpenAI-compatible coding agents (e.g. omp) receive streaming delta.content AND delta.tool_calls!
class ToolCallStreamParser {
public:
    ToolCallStreamParser(const nlohmann::json& tools, std::string id_prefix)
        : tools_(tools), id_prefix_(std::move(id_prefix)) {}

    template <typename EmitContentFn, typename EmitToolFn>
    void feed(const std::string& delta, EmitContentFn&& on_content, EmitToolFn&& on_tool) {
        static const std::string OPEN = "<tool_call>";
        static const std::string CLOSE = "</tool_call>";
        buf_ += delta;
        while (!buf_.empty()) {
            if (!in_call_) {
                size_t pos = buf_.find(OPEN);
                if (pos != std::string::npos) {
                    if (pos > 0) on_content(buf_.substr(0, pos));
                    buf_.erase(0, pos + OPEN.size());
                    in_call_ = true;
                    continue;
                }
                // Hold back only a trailing suffix that could be a partial "<tool_call>"
                size_t safe = buf_.size();
                for (size_t k = std::min(OPEN.size() - 1, buf_.size()); k >= 1; --k) {
                    if (buf_.compare(buf_.size() - k, k, OPEN, 0, k) == 0) {
                        safe = buf_.size() - k;
                        break;
                    }
                }
                if (safe > 0) {
                    on_content(buf_.substr(0, safe));
                    buf_.erase(0, safe);
                }
                break;
            } else {
                size_t pos = buf_.find(CLOSE);
                if (pos == std::string::npos) break;
                std::string block = OPEN + buf_.substr(0, pos) + CLOSE;
                buf_.erase(0, pos + CLOSE.size());
                in_call_ = false;
                std::string dummy_clean;
                nlohmann::json parsed;
                Qwen4ChatEncoder::parse_tool_calls(block, dummy_clean, parsed, tools_, id_prefix_);
                if (parsed.is_array()) {
                    for (auto& tc : parsed) {
                        tc["index"] = tool_idx_;
                        tc["id"] = id_prefix_ + std::to_string(tool_idx_ + 1);
                        ++tool_idx_;
                        on_tool(tc);
                    }
                }
            }
        }
    }

    template <typename EmitContentFn, typename EmitToolFn>
    void finish(EmitContentFn&& on_content, EmitToolFn&& on_tool) {
        if (buf_.empty()) return;
        if (!in_call_) {
            on_content(buf_);
        } else {
            std::string block = "<tool_call>" + buf_ + "</tool_call>";
            std::string dummy_clean;
            nlohmann::json parsed;
            Qwen4ChatEncoder::parse_tool_calls(block, dummy_clean, parsed, tools_, id_prefix_);
            if (parsed.is_array() && !parsed.empty()) {
                for (auto& tc : parsed) {
                    tc["index"] = tool_idx_;
                    tc["id"] = id_prefix_ + std::to_string(tool_idx_ + 1);
                    ++tool_idx_;
                    on_tool(tc);
                }
            } else {
                on_content("<tool_call>" + buf_);
            }
        }
        buf_.clear();
        in_call_ = false;
    }

    bool emitted_any_tool() const { return tool_idx_ > 0; }

private:
    nlohmann::json tools_;
    std::string id_prefix_;
    std::string buf_;
    bool in_call_ = false;
    int tool_idx_ = 0;
};

struct BusyGuard {
    std::atomic<bool>& flag;
    explicit BusyGuard(std::atomic<bool>& f) : flag(f) { flag.store(true); }
    ~BusyGuard() { flag.store(false); }
};

// Lets the engine abort a long prefill once the client of the current request is gone.
struct CancelScope {
    HyperFoldEngine& engine;
    CancelScope(HyperFoldEngine& e, std::function<bool()> f) : engine(e) { engine.set_cancel_check(std::move(f)); }
    ~CancelScope() { engine.set_cancel_check(nullptr); }
    CancelScope(const CancelScope&) = delete;
    CancelScope& operator=(const CancelScope&) = delete;
};

// Server-side thinking budget: once a request has spent `limit` tokens inside <think> without closing it, a
// closing phrase is forced so the rest of max_tokens goes to the answer / tool call. Without it a long
// reasoning pass hits max_tokens mid-thought and the client sees finish_reason=length with no tool call.
struct ThinkBudget {
    bool in_think = false;
    int limit = 0; // 0 = disabled
    int used = 0;
    int64_t close_id = 0;
    std::vector<int64_t> forced;

    // cfg_budget: >0 fixed token budget, 0 = half of max_tokens, <0 disabled.
    static ThinkBudget make(bool start_in_think, int cfg_budget, int max_tokens, const Qwen4Tokenizer& tok) {
        ThinkBudget b;
        const int limit = compute_think_budget_limit(start_in_think, cfg_budget, max_tokens);
        if (limit <= 0) return b;
        b.in_think = true;
        b.limit = limit;
        b.close_id = tok.think_close_id();
        const char* close_phrase = (max_tokens <= 256)
            ? "\n</think>\n"
            : "\n\nI have reached my thinking budget, so I will stop reasoning here and act on what I have.\n</think>\n\n";
        b.forced = tok.tokenize_segment(close_phrase, true);
        return b;
    }
    void observe(int64_t t) {
        if (!in_think) return;
        if (t == close_id) in_think = false; else ++used;
    }
    bool due() const { return in_think && used >= limit; }

    // `pending` is the last emitted, not yet fed token. Feeds it plus the closing phrase in one pass, emits the
    // phrase, then samples and emits the first token of the answer. Returns false when generation must stop.
    template <class Emit>
    bool force_close(HyperFoldEngine& eng, int64_t& pending, const SamplingParams& sp, uint64_t& step_ctr,
                     int max_ctx, Emit&& emit, const std::vector<int64_t>* extra_after = nullptr) {
        in_think = false;
        std::vector<int64_t> seq;
        seq.reserve(forced.size() + 1 + (extra_after ? extra_after->size() : 0));
        seq.push_back(pending);
        seq.insert(seq.end(), forced.begin(), forced.end());
        if (extra_after) seq.insert(seq.end(), extra_after->begin(), extra_after->end());
        if (eng.seq_len() + static_cast<int>(seq.size()) + 1 > max_ctx) return true; // no headroom; the loop's length check ends the request
        eng.forward_tokens(seq.data(), static_cast<int>(seq.size()), true);
        for (int64_t t : forced) {
            if (!emit(t)) return false;
        }
        if (extra_after) {
            for (int64_t t : *extra_after) {
                if (!emit(t)) return false;
            }
        }
        pending = eng.sample_token_gpu(sp, step_ctr++);
        return emit(pending);
    }
};

// Forces `<tool_call>\n<function=...>` right after `</think>` when tool_choice is required/named
// and thinking is active. While waiting for `</think>`, speculative decoding is paused so `</think>`
// always lands as a single uncommitted `pending` token.
struct ToolChoiceForce {
    bool waiting_close = false;
    bool triggered = false;
    int64_t close_id = 0;
    std::vector<int64_t> tokens;

    static ToolChoiceForce make(bool start_in_think,
                                const std::vector<int64_t>& forced_ids,
                                const Qwen4Tokenizer& tok) {
        ToolChoiceForce f;
        if (start_in_think && !forced_ids.empty()) {
            f.waiting_close = true;
            f.close_id = tok.think_close_id();
            f.tokens = forced_ids;
        }
        return f;
    }

    bool active() const { return waiting_close; }
    bool due() const { return triggered; }

    void observe(int64_t tok_id) {
        if (waiting_close && tok_id == close_id) {
            waiting_close = false;
            triggered = true;
        }
    }

    const std::vector<int64_t>* consume_for_think_close() {
        if (!waiting_close) return nullptr;
        waiting_close = false;
        triggered = false;
        return &tokens;
    }

    template <class Emit>
    bool inject(HyperFoldEngine& eng, int64_t& pending, const SamplingParams& sp, uint64_t& step_ctr,
                int max_ctx, Emit&& emit) {
        triggered = false;
        if (tokens.empty()) return true;
        std::vector<int64_t> seq;
        seq.reserve(tokens.size() + 1);
        seq.push_back(pending);
        seq.insert(seq.end(), tokens.begin(), tokens.end());
        if (eng.seq_len() + static_cast<int>(seq.size()) + 1 > max_ctx) return true;
        eng.forward_tokens(seq.data(), static_cast<int>(seq.size()), true);
        for (int64_t t : tokens) {
            if (!emit(t)) return false;
        }
        pending = eng.sample_token_gpu(sp, step_ctr++);
        return emit(pending);
    }
};

} // namespace

OpenAiHttpServer::OpenAiHttpServer(HyperFoldEngine& engine,
                                   const Qwen4Tokenizer& tokenizer,
                                   const ServerConfig& cfg)
    : engine_(engine), tok_(tokenizer), chat_(tokenizer), cfg_(cfg) {
    // Eagerly load the vision tower when a model directory is provided so the
    // first multimodal request doesn't pay the weight-load cost. Failure is
    // non-fatal: the server keeps serving text-only requests (visual blocks
    // still expand to their token placeholders, just without ViT embeddings).
    if (!cfg_.model_dir.empty()) {
        try {
            vision_ = std::make_unique<VisionTower>();
            vision_->load_from_model_dir(cfg_.model_dir);
            std::fprintf(stderr, "[nefon-serve] vision tower loaded from %s\n",
                         cfg_.model_dir.c_str());
        } catch (const std::exception& e) {
            std::fprintf(stderr,
                         "[nefon-serve] vision tower load failed (%s); "
                         "multimodal requests fall back to placeholder tokens\n",
                         e.what());
            vision_.reset();
        }
    }
}

bool OpenAiHttpServer::prepare_visuals(const nlohmann::json& messages,

int64_t OpenAiHttpServer::sample_token_from_logits(
    const std::vector<float>& logits,
    float temperature,
    float top_p,
    int top_k,
    uint64_t& rng_state
) const {
    const int V = static_cast<int>(logits.size());
    if (temperature <= 1e-5f) {
        return static_cast<int64_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }

    // Fast Top-K partial sort (default top_k = 64 if unset, avoiding full 248K sort on CPU!)
    const int k = (top_k > 0 && top_k < V) ? top_k : std::min(128, V);
    std::vector<std::pair<float, int>> cand;
    cand.reserve(static_cast<size_t>(k) + 1);

    // Track threshold to skip 99.9% of 248K tokens in O(V)
    float min_in_heap = -1e30f;
    for (int i = 0; i < V; ++i) {
        float v = logits[i];
        if (static_cast<int>(cand.size()) < k) {
            cand.emplace_back(v, i);
            if (static_cast<int>(cand.size()) == k) {
                std::make_heap(cand.begin(), cand.end(),
                               [](const auto& a, const auto& b) { return a.first > b.first; });
                min_in_heap = cand.front().first;
            }
        } else if (v > min_in_heap) {
            std::pop_heap(cand.begin(), cand.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
            cand.back() = {v, i};
            std::push_heap(cand.begin(), cand.end(),
                           [](const auto& a, const auto& b) { return a.first > b.first; });
            min_in_heap = cand.front().first;
        }
    }

    std::sort(cand.begin(), cand.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    const float inv_t = 1.0f / temperature;
    const float max_v = cand[0].first;
    double sum_p = 0.0;
    std::vector<double> probs(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) {
        probs[i] = std::exp(static_cast<double>((cand[i].first - max_v) * inv_t));
        sum_p += probs[i];
    }
    for (double& p : probs) p /= sum_p;

    // Nucleus top-p cutoff
    size_t keep = cand.size();
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= static_cast<double>(top_p)) {
                keep = i + 1;
                break;
            }
        }
    }

    double renorm = 0.0;
    for (size_t i = 0; i < keep; ++i) renorm += probs[i];
    double r = uniform01(rng_state) * renorm;
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (r <= acc) return static_cast<int64_t>(cand[i].second);
    }
    return static_cast<int64_t>(cand[keep - 1].second);
}

void OpenAiHttpServer::stop() {
    if (svr_ptr_) {
        static_cast<httplib::Server*>(svr_ptr_)->stop();
    }
}

void OpenAiHttpServer::run() {
    std::signal(SIGPIPE, SIG_IGN);
    httplib::Server svr;
    svr_ptr_ = &svr;
    svr.set_read_timeout(600, 0);
    svr.set_write_timeout(600, 0);
    svr.set_keep_alive_timeout(30);
    svr.set_payload_max_length(64ULL << 20); // 64 MiB JSON body for 400K..2M prompts

    const auto effective_max_ctx = [&]() -> int {
        int cap = engine_.total_context_capacity();
        if (cfg_.max_context_override > 0) cap = std::min(cap, cfg_.max_context_override);
        return std::max(1, cap);
    };

    svr.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        nlohmann::json j = {
            {"status", "ok"},
            {"engine", "hyperfold-3090"},
            {"version", NEFON_VERSION},
#if defined(NEFON_USE_HIP)
            {"backend", "hip"},
#else
            {"backend", "cuda"},
#endif
            // What this server can do beyond plain prefill and decode; clients may key off it.
            {"features", [&] {
                nlohmann::json f = nlohmann::json::array({"prefix_ring_capture", "cancel", "ngram_draft",
                                                          "pin_system_prefix", "think_budget"});
                if (engine_.session_resume_enabled()) {
                    f.push_back("session_resume");
                    f.push_back("guest");
                }
                return f;
            }()},
            {"think_budget", cfg_.think_budget},
            {"model_id", cfg_.model_id},
            {"busy", busy_.load()},
            {"requests", req_count_.load()},
            {"errors", err_count_.load()},
            {"vram_arena_mib", engine_.vram_total_mib()},
            {"vram_weights_mib", engine_.vram_weights_mib()},
            {"vram_used_gib", std::round((tot_b - free_b) / 10737418.24) / 100.0},
            {"vram_total_gib", std::round(tot_b / 10737418.24) / 100.0},
            {"max_context_tokens", engine_.max_context_tokens()},
            {"effective_max_context", effective_max_ctx()},
            {"seq_len", engine_.seq_len()},
            {"dfly2_enabled", engine_.has_dfly2()},
            {"dfly2_vram_mib", engine_.vram_dfly2_mib()},
            {"mtp_enabled", engine_.has_mtp()},
            {"photon_enabled", engine_.has_photon()},
            {"photon_threshold", cfg_.photon_threshold},
            {"photon_vram_mib", engine_.vram_photon_mib()},
            {"tier2_kv_enabled", engine_.has_tier2_kv()},
            {"total_context_capacity", engine_.total_context_capacity()},
            {"default_max_tokens", cfg_.default_max_tokens},
            {"prefix_ring_enabled", engine_.prefix_ring().enabled()}
        };
        res.set_content(j.dump(), "application/json");
    });

    svr.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        nlohmann::json j = make_models_response(
            cfg_.model_id,
            engine_.total_context_capacity(),
            cfg_.max_context_override,
            static_cast<int64_t>(std::time(nullptr)));
        res.set_content(j.dump(), "application/json");
    });

    svr.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", e.what()}}}}.dump(), "application/json");
            return;
        }

        if (!body.contains("messages") || !body["messages"].is_array()) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", "messages array required"}}}}.dump(), "application/json");
            return;
        }

        const bool stream = (body.contains("stream") && body["stream"].is_boolean()) ? body["stream"].get<bool>() : false;
        const float temperature = json_float_or(body, "temperature", 0.6f);
        const float top_p = json_float_or(body, "top_p", 0.95f);
        const int top_k = json_int_or(body, "top_k", 64);
        int max_tokens = cfg_.default_max_tokens;
        if (body.contains("max_tokens") && body["max_tokens"].is_number_integer()) {
            max_tokens = body["max_tokens"].get<int>();
        } else if (body.contains("max_completion_tokens") && body["max_completion_tokens"].is_number_integer()) {
            max_tokens = body["max_completion_tokens"].get<int>();
        }
        max_tokens = std::clamp(max_tokens, 1, cfg_.cap_max_tokens);
        const bool has_explicit_seed = body.contains("seed") && body["seed"].is_number_integer();
        uint64_t seed = has_explicit_seed
            ? static_cast<uint64_t>(body["seed"].get<int64_t>())
            : static_cast<uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count());

        std::vector<std::string> stops;
        if (body.contains("stop")) {
            if (body["stop"].is_string()) stops.push_back(body["stop"].get<std::string>());
            else if (body["stop"].is_array()) {
                for (const auto& s : body["stop"]) if (s.is_string()) stops.push_back(s.get<std::string>());
            }
        }

        ChatEncodeOptions copts;
        copts.add_generation_prompt = true;
        const nlohmann::json* ctk = (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object())
            ? &body["chat_template_kwargs"] : nullptr;
        if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean()) {
            copts.enable_thinking = body["enable_thinking"].get<bool>();
        } else if (ctk && ctk->contains("enable_thinking") && (*ctk)["enable_thinking"].is_boolean()) {
            copts.enable_thinking = (*ctk)["enable_thinking"].get<bool>();
        }
        if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
            copts.reasoning_effort = body["reasoning_effort"].get<std::string>();
        } else if (ctk && ctk->contains("reasoning_effort") && (*ctk)["reasoning_effort"].is_string()) {
            copts.reasoning_effort = (*ctk)["reasoning_effort"].get<std::string>();
        }
        if (body.contains("preserve_thinking") && body["preserve_thinking"].is_boolean()) {
            copts.preserve_thinking = body["preserve_thinking"].get<bool>();
        } else if (ctk && ctk->contains("preserve_thinking") && (*ctk)["preserve_thinking"].is_boolean()) {
            copts.preserve_thinking = (*ctk)["preserve_thinking"].get<bool>();
        }
        nlohmann::json tools = (body.contains("tools") && body["tools"].is_array()) ? body["tools"] : nlohmann::json::array();
        const bool allow_parallel = parse_allow_parallel_tool_calls(body, /*is_anthropic=*/false);
        const int max_tools_cap = allow_parallel ? 0 : 1;

        std::vector<int64_t> prompt_ids;
        bool start_in_think = true;
        ToolChoiceSpec tool_choice;
        std::vector<int64_t> forced_tool_ids;
        std::string forced_tool_text;
        bool prefill_forced_tool = false;
        try {
            tool_choice = parse_tool_choice(body, tools, /*is_anthropic=*/false);
            apply_tool_choice_to_tools(tool_choice, tools);
            std::string eff = Qwen4ChatEncoder::normalize_thinking_controls(copts.enable_thinking, copts.reasoning_effort);
            start_in_think = (eff != "off");
            prompt_ids = chat_.render_tokens(body["messages"], tools, copts);
            if (tool_choice.forces_tool()) {
                forced_tool_text = tool_choice.forced_prefix();
                for (const auto& seg : tool_choice.forced_segments()) {
                    auto piece = tok_.tokenize_segment(seg.text, seg.allow_special);
                    forced_tool_ids.insert(forced_tool_ids.end(), piece.begin(), piece.end());
                }
                if (!start_in_think && !forced_tool_ids.empty()) {
                    prompt_ids.insert(prompt_ids.end(), forced_tool_ids.begin(), forced_tool_ids.end());
                    prefill_forced_tool = true;
                }
            }
        } catch (const std::exception& e) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}.dump(), "application/json");
            return;
        }

        const int max_ctx = effective_max_ctx();
        if (prompt_ids.empty()) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{{"error", {{"message", "Rendered prompt is empty"}, {"type", "invalid_request_error"}}}}.dump(), "application/json");
            return;
        }
        if (static_cast<int>(prompt_ids.size()) >= max_ctx) {
            ++err_count_;
            res.status = 400;
            std::string msg = "This model's maximum context length is " + std::to_string(max_ctx) +
                              " tokens. However, your messages resulted in " + std::to_string(prompt_ids.size()) +
                              " tokens. Please reduce the length of the messages or compact the conversation.";
            res.set_content(nlohmann::json{{"error", {
                {"message", msg},
                {"type", "invalid_request_error"},
                {"param", "messages"},
                {"code", "context_length_exceeded"}
            }}}.dump(), "application/json");
            return;
        }
        // Gracefully cap max_tokens to remaining context headroom so decode never throws at max_ctx
        const int rem_ctx = max_ctx - static_cast<int>(prompt_ids.size());
        max_tokens = std::min(max_tokens, std::max(1, rem_ctx));

        const uint64_t rseq = ++req_count_;
        const std::string req_id = make_req_id(rseq);
        const std::string call_prefix = "call_" + std::to_string(rseq) + "_";
        const int64_t created = static_cast<int64_t>(std::time(nullptr));

        if (!stream) {
            std::lock_guard<std::mutex> lk(gen_mtx_);
            BusyGuard bg(busy_);
            try {
                auto t_start = std::chrono::steady_clock::now();
                // Multimodal: inject ViT embeddings at the pad positions and
                // bypass the prefix ring — identical token IDs can carry
                // different visual content, so a restored prefix would hold
                // stale visual KV.
                if (has_visuals && !visual_rows.empty()) apply_visual_override(prompt_ids, visual_rows);
                CancelScope cancel(engine_, [&req] { return req.is_connection_closed(); });
                GuestScope guest(engine_, prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                                 static_cast<int>(prompt_ids.size()) + max_tokens + 16);
                const int restored = engine_.prefill_with_prefix_cache(
                    prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                    /*compute_logits=*/true, /*save_imprints=*/!has_visuals,
                    /*use_prefix_cache=*/!has_visuals,
                    static_cast<int>(chat_.system_prefix_len(prompt_ids.data(), prompt_ids.size())));
                if (has_visuals) engine_.clear_visual_embedding_override();

                auto think = ThinkBudget::make(start_in_think, cfg_.think_budget, max_tokens, tok_);
                auto force_tool = ToolChoiceForce::make(start_in_think, forced_tool_ids, tok_);
                ThinkSplit splitter(start_in_think);
                Utf8StreamDecoder utf8;
                std::string acc_reasoning, acc_content, acc_raw;
                if (prefill_forced_tool) acc_content = forced_tool_text;
                std::string finish_reason = "length";
                int out_tokens = 0;

                SamplingParams sp{};
                sp.temperature = temperature;
                sp.top_p = top_p;
                sp.top_k = top_k;
                sp.seed = seed;

                auto emit_token = [&](int64_t tok_id) -> bool {
                    if (req.is_connection_closed()) { finish_reason = "stop"; return false; }
                    ++out_tokens;
                    think.observe(tok_id);
                    force_tool.observe(tok_id);
                    if (tok_.is_stop_token(tok_id)) {
                        finish_reason = "stop";
                        return false;
                    }
                    std::string piece = utf8.push(tok_.decode_one(tok_id, false));
                    acc_raw += piece;
                    auto [dr, dc] = splitter.feed(piece);
                    acc_reasoning += dr;
                    acc_content += dc;
                    size_t cut = std::string::npos;
                    if (!stops.empty() && has_stop_match(acc_content, stops, cut)) {
                        acc_content.resize(cut);
                        finish_reason = "stop";
                        return false;
                    }
                    return out_tokens < max_tokens;
                };

                int64_t first_id = engine_.sample_token_gpu(sp, 0);
                auto t_prefill = std::chrono::steady_clock::now();
                bool cont = emit_token(first_id);
                uint64_t step_ctr = 1;
                int64_t pending = first_id;
                if (cont && force_tool.due()) {
                    cont = force_tool.inject(engine_, pending, sp, step_ctr, max_ctx, emit_token);
                }

                // Self-tuning DFly2 adaptive controller: active across ALL temperatures (Prose, Vietnamese,
                // <think> reasoning, Coding, JSON) with dynamic K ladder (5 <-> 3 <-> 2 <-> M=1 CUDA Graph)!
                AdaptiveSpecController spec;
                const int spec_bucket = (prompt_ids.size() >= 2048) ? 1 : 0;
                spec.init(engine_.has_spec_drafter(), engine_.spec_max_draft_k(), sp.temperature,
                          static_cast<int>(prompt_ids.size()), has_explicit_seed, calibrated_m1_ms_[spec_bucket]);
                while (cont) {
                    if (engine_.seq_len() + 1 > max_ctx) {
                        finish_reason = "length";
                        break;
                    }
                    auto ts0 = std::chrono::steady_clock::now();
                    const int spec_room = engine_.has_dfly2()
                        ? (max_ctx - engine_.seq_len() - 1)
                        : std::min(max_ctx - engine_.seq_len() - 1, engine_.mtp_remaining_slots() - 1);
                    const bool can_spec = !force_tool.active() && (spec.use_spec || engine_.has_ngram_lookup_match(pending)) && (spec_room >= 1);
                    if (can_spec) {
                        const int k_req = std::min(spec.cur_k, spec_room);
                        auto r = engine_.decode_step_speculative(pending, k_req, sp, step_ctr++);
                        double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                        const bool had_oh = engine_.consume_step_overhead();
                        for (int j = 0; j < r.num_emitted && cont; ++j) {
                            cont = emit_token(r.emitted_tokens[j]);
                        }
                        pending = r.emitted_tokens[r.num_emitted - 1];
                        spec.observe_spec(r.num_accepted_drafts, r.num_emitted, step_ms, had_oh);
                    } else {
                        engine_.forward_tokens(&pending, 1, true);
                        pending = engine_.sample_token_gpu(sp, step_ctr++);
                        double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                        const bool had_oh = engine_.consume_step_overhead();
                        cont = emit_token(pending);
                        spec.observe_m1(step_ms, had_oh);
                    }
                    if (cont && force_tool.due()) {
                        cont = force_tool.inject(engine_, pending, sp, step_ctr, max_ctx, emit_token);
                    }
                    if (cont && think.due()) {
                        cont = think.force_close(engine_, pending, sp, step_ctr, max_ctx, emit_token,
                                                 force_tool.consume_for_think_close());
                    }
                }
                if (spec.m1_seeded) calibrated_m1_ms_[spec_bucket] = spec.m1_ms_per_tok;

                std::string rem = utf8.flush();
                if (!rem.empty()) {
                    auto [dr, dc] = splitter.feed(rem);
                    acc_reasoning += dr;
                    acc_content += dc;
                }
                auto [fr, fc] = splitter.finish();
                acc_reasoning += fr;
                acc_content += fc;

                auto t_end = std::chrono::steady_clock::now();

                double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
                double decode_ms  = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
                double dec_tps    = (out_tokens > 1 && decode_ms > 0.0) ? ((out_tokens - 1) * 1000.0 / decode_ms) : 0.0;

                std::string clean_content;
                nlohmann::json tool_calls;
                parse_tool_calls_if_enabled(acc_content, clean_content, tool_calls, tools, call_prefix);
                enforce_tool_call_cap(tool_calls, allow_parallel);
                if (!tool_calls.empty()) finish_reason = "tool_calls";

                nlohmann::json msg = {{"role", "assistant"}, {"content", clean_content}};
                if (!acc_reasoning.empty()) msg["reasoning_content"] = acc_reasoning;
                if (!tool_calls.empty()) msg["tool_calls"] = tool_calls;

                nlohmann::json resp = {
                    {"id", req_id},
                    {"object", "chat.completion"},
                    {"created", created},
                    {"model", cfg_.model_id},
                    {"choices", {{
                        {"index", 0},
                        {"message", msg},
                        {"finish_reason", finish_reason}
                    }}},
                    {"usage", make_openai_usage(prompt_ids.size(), out_tokens, restored)},
                    {"timings", {
                        {"prompt_ms", prefill_ms},
                        {"prompt_per_second", prompt_ids.size() * 1000.0 / std::max(prefill_ms, 0.001)},
                        {"predicted_ms", decode_ms},
                        {"predicted_per_second", dec_tps},
                        {"prefix_cached_tokens", restored},
                        {"spec_steps", spec.total_spec_steps},
                        {"m1_steps", spec.total_m1_steps},
                        {"avg_accepted", spec.total_spec_steps > 0 ? double(spec.total_accepted) / spec.total_spec_steps : 0.0}
                    }}
                };
                res.set_content(resp.dump(), "application/json");
                std::fprintf(stderr,
                    "[Req #%llu] in=%zu(hit=%d) out=%d dec=%.1f tok/s | prefill=%.0fms | spec=%d m1=%d acc=%.2f | T=%.2f stream=0\n",
                    static_cast<unsigned long long>(rseq), prompt_ids.size(), restored, out_tokens, dec_tps, prefill_ms,
                    spec.total_spec_steps, spec.total_m1_steps,
                    spec.total_spec_steps > 0 ? double(spec.total_accepted) / spec.total_spec_steps : 0.0,
                    double(sp.temperature));
            } catch (const RequestCancelled&) {
                std::fprintf(stderr, "[Req #%llu] client disconnected, cancelled\n", static_cast<unsigned long long>(rseq));
            } catch (const std::exception& e) {
                ++err_count_;
                std::fprintf(stderr, "[Req #%llu ERROR] %s\n", static_cast<unsigned long long>(rseq), e.what());
                res.status = 500;
                res.set_content(nlohmann::json{{"error", {{"message", e.what()}, {"type", "server_error"}}}}.dump(), "application/json");
            }
            return;
        }

        // Streaming SSE response (share prompt_ids & tools via shared_ptr to avoid copying multi-MB vectors)
        auto sp_prompt = std::make_shared<std::vector<int64_t>>(std::move(prompt_ids));
        auto sp_tools  = std::make_shared<nlohmann::json>(std::move(tools));
        auto sp_stops  = std::make_shared<std::vector<std::string>>(std::move(stops));
        auto sp_forced_ids = std::make_shared<std::vector<int64_t>>(std::move(forced_tool_ids));
        res.set_chunked_content_provider("text/event-stream",
            [=, this](size_t, httplib::DataSink& sink) {
                std::lock_guard<std::mutex> lk(gen_mtx_);
                BusyGuard bg(busy_);
                try {
                    const auto& pids = *sp_prompt;
                    const auto& tdefs = *sp_tools;
                    const auto& stop_list = *sp_stops;

                    ToolCallStreamParser tc_parser(tdefs, call_prefix, tdefs.is_array() && !tdefs.empty(), max_tools_cap);
                    auto steady_now_ms = []() -> int64_t {
                        return std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();
                    };
                    SseKeepAlive keep_alive(steady_now_ms(), 2000);

                    std::string sse_buf;
                    sse_buf.reserve(4096);
                    auto queue_sse = [&](const nlohmann::json& chunk) {
                        sse_buf += "data: ";
                        sse_buf += chunk.dump();
                        sse_buf += "\n\n";
                    };
                    auto flush_sse = [&]() {
                        if (!sink.is_writable()) return;
                        const int64_t now_ms = steady_now_ms();
                        if (!sse_buf.empty()) {
                            sink.write(sse_buf.data(), sse_buf.size());
                            sse_buf.clear();
                            keep_alive.mark_emitted(now_ms);
                        } else if (keep_alive.due(now_ms, tc_parser.is_buffering())) {
                            const char* ping = SseKeepAlive::openai_ping_frame();
                            sink.write(ping, std::char_traits<char>::length(ping));
                            keep_alive.mark_emitted(now_ms);
                        }
                    };
                    auto write_sse = [&](const nlohmann::json& chunk) {
                        queue_sse(chunk);
                        flush_sse();
                    };

                    auto t_start = std::chrono::steady_clock::now();
                // Multimodal: inject ViT embeddings at the pad positions and
                // bypass the prefix ring — identical token IDs can carry
                // different visual content, so a restored prefix would hold
                // stale visual KV.
                if (has_visuals && !visual_rows.empty()) apply_visual_override(prompt_ids, visual_rows);
                CancelScope cancel(engine_, [&sink] { return !sink.is_writable(); });
                GuestScope guest(engine_, prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                                 static_cast<int>(prompt_ids.size()) + max_tokens + 16);
                const int restored = engine_.prefill_with_prefix_cache(
                    prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                    /*compute_logits=*/true, /*save_imprints=*/!has_visuals,
                    /*use_prefix_cache=*/!has_visuals,
                    static_cast<int>(chat_.system_prefix_len(prompt_ids.data(), prompt_ids.size())));
                if (has_visuals) engine_.clear_visual_embedding_override();
                    int out_tokens = 0;

                    // Initial role delta
                    queue_sse({
                        {"id", req_id}, {"object", "chat.completion.chunk"},
                        {"created", created}, {"model", cfg_.model_id},
                        {"choices", {{{"index", 0}, {"delta", {{"role", "assistant"}}}, {"finish_reason", nullptr}}}}
                    });

                    auto emit_content_delta = [&](const std::string& txt) {
                        if (txt.empty()) return;
                        queue_sse({
                            {"id", req_id}, {"object", "chat.completion.chunk"},
                            {"created", created}, {"model", cfg_.model_id},
                            {"choices", {{{"index", 0}, {"delta", {{"content", txt}}}, {"finish_reason", nullptr}}}}
                        });
                    };
                    auto emit_tool_delta = [&](const nlohmann::json& tc) {
                        queue_sse({
                            {"id", req_id}, {"object", "chat.completion.chunk"},
                            {"created", created}, {"model", cfg_.model_id},
                            {"choices", {{{"index", 0}, {"delta", {{"tool_calls", nlohmann::json::array({tc})}}}, {"finish_reason", nullptr}}}}
                        });
                    };
                    if (prefill_forced_tool) {
                        tc_parser.feed(forced_tool_text, emit_content_delta, emit_tool_delta);
                    }

                    SamplingParams sp{};
                    sp.temperature = temperature;
                    sp.top_p = top_p;
                    sp.top_k = top_k;
                    sp.seed = seed;

                    auto emit_sse_tok = [&](int64_t tok_id) -> bool {
                        if (!sink.is_writable()) {
                            finish_reason = "stop";
                            return false;
                        }
                        ++out_tokens;
                        think.observe(tok_id);
                        force_tool.observe(tok_id);
                        if (tok_.is_stop_token(tok_id)) {
                            finish_reason = "stop";
                            return false;
                        }
                        std::string piece = utf8.push(tok_.decode_one(tok_id, false));
                        if (!piece.empty()) {
                            auto [dr, dc] = splitter.feed(piece);
                            if (!dr.empty()) {
                                queue_sse({
                                    {"id", req_id}, {"object", "chat.completion.chunk"},
                                    {"created", created}, {"model", cfg_.model_id},
                                    {"choices", {{{"index", 0}, {"delta", {{"reasoning_content", dr}}}, {"finish_reason", nullptr}}}}
                                });
                            }
                            if (!dc.empty()) {
                                std::string safe_dc = dc;
                                bool hit_stop = stop_win.active() && stop_win.feed(dc, safe_dc);
                                if (!safe_dc.empty()) {
                                    tc_parser.feed(safe_dc, emit_content_delta, emit_tool_delta);
                                }
                                if (hit_stop) {
                                    finish_reason = "stop";
                                    return false;
                                }
                                if (tc_parser.reached_tool_cap()) {
                                    finish_reason = "tool_calls";
                                    return false;
                                }
                            }
                        }
                        return out_tokens < max_tokens;
                    };

                    int64_t first_id = engine_.sample_token_gpu(sp, 0);
                    bool cont = emit_sse_tok(first_id);
                    flush_sse();
                    uint64_t step_ctr = 1;
                    int64_t pending = first_id;
                    if (cont && force_tool.due()) {
                        cont = force_tool.inject(engine_, pending, sp, step_ctr, max_ctx, emit_sse_tok);
                        flush_sse();
                    }

                    AdaptiveSpecController spec;
                    const int spec_bucket = (pids.size() >= 2048) ? 1 : 0;
                    spec.init(engine_.has_spec_drafter(), engine_.spec_max_draft_k(), sp.temperature,
                              static_cast<int>(pids.size()), has_explicit_seed, calibrated_m1_ms_[spec_bucket]);
                    while (cont && sink.is_writable()) {
                        if (engine_.seq_len() + 1 > max_ctx) {
                            finish_reason = "length";
                            break;
                        }
                        auto ts0 = std::chrono::steady_clock::now();
                        const int spec_room = engine_.has_dfly2()
                            ? (max_ctx - engine_.seq_len() - 1)
                            : std::min(max_ctx - engine_.seq_len() - 1, engine_.mtp_remaining_slots() - 1);
                        const bool can_spec = !force_tool.active() && (spec.use_spec || engine_.has_ngram_lookup_match(pending)) && (spec_room >= 1);
                        if (can_spec) {
                            const int k_req = std::min(spec.cur_k, spec_room);
                            auto r = engine_.decode_step_speculative(pending, k_req, sp, step_ctr++);
                            double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                            const bool had_oh = engine_.consume_step_overhead();
                            for (int j = 0; j < r.num_emitted && cont; ++j) {
                                cont = emit_sse_tok(r.emitted_tokens[j]);
                            }
                            flush_sse();
                            pending = r.emitted_tokens[r.num_emitted - 1];
                            spec.observe_spec(r.num_accepted_drafts, r.num_emitted, step_ms, had_oh);
                        } else {
                            engine_.forward_tokens(&pending, 1, true);
                            pending = engine_.sample_token_gpu(sp, step_ctr++);
                            double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                            const bool had_oh = engine_.consume_step_overhead();
                            cont = emit_sse_tok(pending);
                            flush_sse();
                            spec.observe_m1(step_ms, had_oh);
                        }
                        if (cont && force_tool.due()) {
                            cont = force_tool.inject(engine_, pending, sp, step_ctr, max_ctx, emit_sse_tok);
                            flush_sse();
                        }
                        if (cont && think.due()) {
                            cont = think.force_close(engine_, pending, sp, step_ctr, max_ctx, emit_sse_tok,
                                                     force_tool.consume_for_think_close());
                            flush_sse();
                        }
                    }
                    if (spec.m1_seeded) calibrated_m1_ms_[spec_bucket] = spec.m1_ms_per_tok;

                    std::string rem = utf8.flush();
                    if (!rem.empty()) {
                        auto [dr, dc] = splitter.feed(rem);
                        if (!dr.empty()) {
                            queue_sse({
                                {"id", req_id}, {"object", "chat.completion.chunk"},
                                {"created", created}, {"model", cfg_.model_id},
                                {"choices", {{{"index", 0}, {"delta", {{"reasoning_content", dr}}}, {"finish_reason", nullptr}}}}
                            });
                        }
                        if (!dc.empty()) tc_parser.feed(dc, emit_content_delta, emit_tool_delta);
                    }
                    auto [fr, fc] = splitter.finish();
                    if (!fr.empty()) {
                        queue_sse({
                            {"id", req_id}, {"object", "chat.completion.chunk"},
                            {"created", created}, {"model", cfg_.model_id},
                            {"choices", {{{"index", 0}, {"delta", {{"reasoning_content", fr}}}, {"finish_reason", nullptr}}}}
                        });
                    }
                    if (!fc.empty()) {
                        std::string safe_fc = fc;
                        if (stop_win.active()) stop_win.feed(fc, safe_fc);
                        if (!safe_fc.empty()) tc_parser.feed(safe_fc, emit_content_delta, emit_tool_delta);
                    }
                    if (stop_win.active()) {
                        std::string tail_stop = stop_win.flush();
                        if (!tail_stop.empty()) tc_parser.feed(tail_stop, emit_content_delta, emit_tool_delta);
                    }
                    tc_parser.finish(emit_content_delta, emit_tool_delta);
                    flush_sse();
                    if (tc_parser.emitted_any_tool()) finish_reason = "tool_calls";

                    auto t_end = std::chrono::steady_clock::now();
                    double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
                    double decode_ms  = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
                    double dec_tps    = (out_tokens > 1 && decode_ms > 0.0) ? ((out_tokens - 1) * 1000.0 / decode_ms) : 0.0;

                    write_sse({
                        {"id", req_id}, {"object", "chat.completion.chunk"},
                        {"created", created}, {"model", cfg_.model_id},
                        {"choices", {{{"index", 0}, {"delta", nlohmann::json::object()}, {"finish_reason", finish_reason}}}},
                        {"usage", make_openai_usage(pids.size(), out_tokens, restored)},
                        {"timings", {
                            {"prompt_ms", prefill_ms},
                            {"predicted_ms", decode_ms},
                            {"predicted_per_second", dec_tps},
                            {"prefix_cached_tokens", restored},
                            {"spec_steps", spec.total_spec_steps},
                            {"m1_steps", spec.total_m1_steps},
                            {"avg_accepted", spec.total_spec_steps > 0 ? double(spec.total_accepted) / spec.total_spec_steps : 0.0}
                        }}
                    });
                    if (sink.is_writable()) {
                        const std::string done = "data: [DONE]\n\n";
                        sink.write(done.data(), done.size());
                    }
                    sink.done();
                    std::fprintf(stderr,
                        "[Req #%llu] in=%zu(hit=%d) out=%d dec=%.1f tok/s | prefill=%.0fms | spec=%d m1=%d acc=%.2f | T=%.2f stream=1\n",
                        static_cast<unsigned long long>(rseq), pids.size(), restored, out_tokens, dec_tps, prefill_ms,
                        spec.total_spec_steps, spec.total_m1_steps,
                        spec.total_spec_steps > 0 ? double(spec.total_accepted) / spec.total_spec_steps : 0.0,
                        double(sp.temperature));
                } catch (const RequestCancelled&) {
                    std::fprintf(stderr, "[Req #%llu] client disconnected, cancelled\n", static_cast<unsigned long long>(rseq));
                    sink.done();
                } catch (const std::exception& e) {
                    ++err_count_;
                    std::fprintf(stderr, "[Req #%llu SSE ERROR] %s\n", static_cast<unsigned long long>(rseq), e.what());
                    if (sink.is_writable()) {
                        std::string err_sse = "data: " + nlohmann::json{{"error", {{"message", e.what()}, {"type", "server_error"}}}}.dump() + "\n\ndata: [DONE]\n\n";
                        sink.write(err_sse.data(), err_sse.size());
                    }
                    sink.done();
                }
                return false;
            });
    });

    // =========================================================================
    // Native Anthropic Messages API (POST /v1/messages/count_tokens & /v1/messages)
    // Enables direct zero-proxy connection from Claude Code & Claude Desktop!
    // =========================================================================
    svr.Post("/v1/messages/count_tokens", [&](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
            nlohmann::json o_msgs, o_tools;
            convert_anthropic_to_openai(body, o_msgs, o_tools);
            ToolChoiceSpec tc = parse_tool_choice(body, o_tools, /*is_anthropic=*/true);
            apply_tool_choice_to_tools(tc, o_tools);
            ChatEncodeOptions copts = parse_anthropic_think_opts(body);
            auto pids = chat_.render_tokens(o_msgs, o_tools, copts);
            res.set_content(nlohmann::json{{"input_tokens", pids.size()}}.dump(), "application/json");
        } catch (const std::exception& e) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{
                {"type", "error"},
                {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}
            }.dump(), "application/json");
        }
    });

    svr.Post("/v1/messages", [&](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{
                {"type", "error"},
                {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}
            }.dump(), "application/json");
            return;
        }

        if (!body.contains("messages") || !body["messages"].is_array()) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{
                {"type", "error"},
                {"error", {{"type", "invalid_request_error"}, {"message", "messages array required"}}}
            }.dump(), "application/json");
            return;
        }

        const bool stream = (body.contains("stream") && body["stream"].is_boolean()) ? body["stream"].get<bool>() : false;
        const float temperature = json_float_or(body, "temperature", 0.6f);
        const float top_p = json_float_or(body, "top_p", 0.95f);
        const int top_k = json_int_or(body, "top_k", 64);
        int max_tokens = cfg_.default_max_tokens;
        if (body.contains("max_tokens") && body["max_tokens"].is_number_integer()) {
            max_tokens = body["max_tokens"].get<int>();
        }
        max_tokens = std::clamp(max_tokens, 1, cfg_.cap_max_tokens);
        const std::string req_model = body.value("model", cfg_.model_id);
        const int anthropic_think_budget = resolve_anthropic_think_budget(body, cfg_.think_budget);
        const bool has_explicit_seed = body.contains("seed") && body["seed"].is_number_integer();
        const uint64_t seed = parse_request_seed(
            body, static_cast<uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count()));

        std::vector<std::string> stops;
        if (body.contains("stop_sequences") && body["stop_sequences"].is_array()) {
            for (const auto& s : body["stop_sequences"]) {
                if (s.is_string() && !s.get<std::string>().empty()) stops.push_back(s.get<std::string>());
            }
        }

        nlohmann::json o_msgs, tools;
        ChatEncodeOptions copts = parse_anthropic_think_opts(body);
        const bool allow_parallel = parse_allow_parallel_tool_calls(body, /*is_anthropic=*/true);
        const int max_tools_cap = allow_parallel ? 0 : 1;
        std::vector<int64_t> prompt_ids;
        bool start_in_think = false;
        ToolChoiceSpec tool_choice;
        std::vector<int64_t> forced_tool_ids;
        std::string forced_tool_text;
        bool prefill_forced_tool = false;
        try {
            convert_anthropic_to_openai(body, o_msgs, tools);
            preserve_anthropic_tool_input_order(req.body, o_msgs);
            tool_choice = parse_tool_choice(body, tools, /*is_anthropic=*/true);
            apply_tool_choice_to_tools(tool_choice, tools);
            std::string eff = Qwen4ChatEncoder::normalize_thinking_controls(copts.enable_thinking, copts.reasoning_effort);
            start_in_think = (eff != "off");
            prompt_ids = chat_.render_tokens(o_msgs, tools, copts);
            if (tool_choice.forces_tool()) {
                forced_tool_text = tool_choice.forced_prefix();
                for (const auto& seg : tool_choice.forced_segments()) {
                    auto piece = tok_.tokenize_segment(seg.text, seg.allow_special);
                    forced_tool_ids.insert(forced_tool_ids.end(), piece.begin(), piece.end());
                }
                if (!start_in_think && !forced_tool_ids.empty()) {
                    prompt_ids.insert(prompt_ids.end(), forced_tool_ids.begin(), forced_tool_ids.end());
                    prefill_forced_tool = true;
                }
            }
        } catch (const std::exception& e) {
            ++err_count_;
            res.status = 400;
            res.set_content(nlohmann::json{
                {"type", "error"},
                {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}
            }.dump(), "application/json");
            return;
        }

        const int max_ctx = effective_max_ctx();
        if (prompt_ids.empty() || static_cast<int>(prompt_ids.size()) >= max_ctx) {
            ++err_count_;
            res.status = 400;
            std::string msg = prompt_ids.empty()
                ? "Rendered prompt is empty"
                : ("prompt is too long: " + std::to_string(prompt_ids.size()) + " tokens > " + std::to_string(max_ctx) + " maximum");
            res.set_content(nlohmann::json{
                {"type", "error"},
                {"error", {{"type", "invalid_request_error"}, {"message", msg}}}
            }.dump(), "application/json");
            return;
        }
        const int rem_ctx = max_ctx - static_cast<int>(prompt_ids.size());
        max_tokens = std::min(max_tokens, std::max(1, rem_ctx));

        const uint64_t rseq = ++req_count_;
        const std::string msg_id = make_anthropic_msg_id(rseq);
        const std::string call_prefix = "toolu_hf_" + std::to_string(rseq) + "_";

        if (!stream) {
            std::lock_guard<std::mutex> lk(gen_mtx_);
            BusyGuard bg(busy_);
            try {
                auto t_start = std::chrono::steady_clock::now();
                // Multimodal: inject ViT embeddings at the pad positions and
                // bypass the prefix ring — identical token IDs can carry
                // different visual content, so a restored prefix would hold
                // stale visual KV.
                if (has_visuals && !visual_rows.empty()) apply_visual_override(prompt_ids, visual_rows);
                CancelScope cancel(engine_, [&req] { return req.is_connection_closed(); });
                GuestScope guest(engine_, prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                                 static_cast<int>(prompt_ids.size()) + max_tokens + 16);
                const int restored = engine_.prefill_with_prefix_cache(
                    prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                    /*compute_logits=*/true, /*save_imprints=*/!has_visuals,
                    /*use_prefix_cache=*/!has_visuals,
                    static_cast<int>(chat_.system_prefix_len(prompt_ids.data(), prompt_ids.size())));
                if (has_visuals) engine_.clear_visual_embedding_override();
                std::string stop_reason = "max_tokens";
                int out_tokens = 0;

                SamplingParams sp{};
                sp.temperature = temperature;
                sp.top_p = top_p;
                sp.top_k = top_k;
                sp.seed = seed;

                auto emit_token = [&](int64_t tok_id) -> bool {
                    if (req.is_connection_closed()) { stop_reason = "end_turn"; return false; }
                    ++out_tokens;
                    think.observe(tok_id);
                    force_tool.observe(tok_id);
                    if (tok_.is_stop_token(tok_id)) {
                        stop_reason = "end_turn";
                        return false;
                    }
                    std::string piece = utf8.push(tok_.decode_one(tok_id, false));
                    auto [dr, dc] = splitter.feed(piece);
                    acc_reasoning += dr;
                    acc_content += dc;
                    size_t cut = std::string::npos;
                    if (!stops.empty() && has_stop_match(acc_content, stops, cut)) {
                        acc_content.resize(cut);
                        stop_reason = "stop_sequence";
                        return false;
                    }
                    return out_tokens < max_tokens;
                };

                int64_t first_id = engine_.sample_token_gpu(sp, 0);
                auto t_prefill = std::chrono::steady_clock::now();
                bool cont = emit_token(first_id);
                uint64_t step_ctr = 1;
                int64_t pending = first_id;
                if (cont && force_tool.due()) {
                    cont = force_tool.inject(engine_, pending, sp, step_ctr, max_ctx, emit_token);
                }

                AdaptiveSpecController spec;
                const int spec_bucket = (prompt_ids.size() >= 2048) ? 1 : 0;
                spec.init(engine_.has_spec_drafter(), engine_.spec_max_draft_k(), sp.temperature,
                          static_cast<int>(prompt_ids.size()), has_explicit_seed, calibrated_m1_ms_[spec_bucket]);
                while (cont) {
                    if (engine_.seq_len() + 1 > max_ctx) { stop_reason = "max_tokens"; break; }
                    auto ts0 = std::chrono::steady_clock::now();
                    const int spec_room = engine_.has_dfly2()
                        ? (max_ctx - engine_.seq_len() - 1)
                        : std::min(max_ctx - engine_.seq_len() - 1, engine_.mtp_remaining_slots() - 1);
                    const bool can_spec = !force_tool.active() && (spec.use_spec || engine_.has_ngram_lookup_match(pending)) && (spec_room >= 1);
                    if (can_spec) {
                        const int k_req = std::min(spec.cur_k, spec_room);
                        auto r = engine_.decode_step_speculative(pending, k_req, sp, step_ctr++);
                        double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                        const bool had_oh = engine_.consume_step_overhead();
                        for (int j = 0; j < r.num_emitted && cont; ++j) cont = emit_token(r.emitted_tokens[j]);
                        pending = r.emitted_tokens[r.num_emitted - 1];
                        spec.observe_spec(r.num_accepted_drafts, r.num_emitted, step_ms, had_oh);
                    } else {
                        engine_.forward_tokens(&pending, 1, true);
                        pending = engine_.sample_token_gpu(sp, step_ctr++);
                        double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                        const bool had_oh = engine_.consume_step_overhead();
                        cont = emit_token(pending);
                        spec.observe_m1(step_ms, had_oh);
                    }
                    if (cont && force_tool.due()) {
                        cont = force_tool.inject(engine_, pending, sp, step_ctr, max_ctx, emit_token);
                    }
                    if (cont && think.due()) {
                        cont = think.force_close(engine_, pending, sp, step_ctr, max_ctx, emit_token,
                                                 force_tool.consume_for_think_close());
                    }
                }
                if (spec.m1_seeded) calibrated_m1_ms_[spec_bucket] = spec.m1_ms_per_tok;

                std::string rem = utf8.flush();
                if (!rem.empty()) {
                    auto [dr, dc] = splitter.feed(rem);
                    acc_reasoning += dr; acc_content += dc;
                }
                auto [fr, fc] = splitter.finish();
                acc_reasoning += fr; acc_content += fc;

                std::string clean_content;
                nlohmann::json tool_calls;
                parse_tool_calls_if_enabled(acc_content, clean_content, tool_calls, tools, call_prefix);
                enforce_tool_call_cap(tool_calls, allow_parallel);

                nlohmann::json content_blocks = nlohmann::json::array();
                if (!acc_reasoning.empty()) {
                    content_blocks.push_back({{"type", "thinking"}, {"thinking", acc_reasoning}, {"signature", "hf-local"}});
                }
                if (!clean_content.empty()) {
                    content_blocks.push_back({{"type", "text"}, {"text", clean_content}});
                }
                if (tool_calls.is_array() && !tool_calls.empty()) {
                    stop_reason = "tool_use";
                    for (const auto& tc : tool_calls) {
                        const auto& fn = tc["function"];
                        nlohmann::json input_obj = nlohmann::json::object();
                        try {
                            auto parsed_in = nlohmann::json::parse(fn["arguments"].get<std::string>());
                            if (parsed_in.is_object()) input_obj = std::move(parsed_in);
                        } catch (...) {}
                        content_blocks.push_back({
                            {"type", "tool_use"},
                            {"id", tc["id"]},
                            {"name", fn["name"]},
                            {"input", std::move(input_obj)}
                        });
                    }
                }
                if (content_blocks.empty()) {
                    content_blocks.push_back({{"type", "text"}, {"text", ""}});
                }

                auto t_end = std::chrono::steady_clock::now();
                double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
                double decode_ms  = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
                double dec_tps    = (out_tokens > 1 && decode_ms > 0.0) ? ((out_tokens - 1) * 1000.0 / decode_ms) : 0.0;

                const size_t uncached_in = (prompt_ids.size() > static_cast<size_t>(restored))
                    ? (prompt_ids.size() - static_cast<size_t>(restored)) : 0;
                nlohmann::json resp = {
                    {"id", msg_id},
                    {"type", "message"},
                    {"role", "assistant"},
                    {"model", req_model},
                    {"content", std::move(content_blocks)},
                    {"stop_reason", stop_reason},
                    {"stop_sequence", nullptr},
                    {"usage", {
                        {"input_tokens", uncached_in},
                        {"cache_creation_input_tokens", 0},
                        {"cache_read_input_tokens", restored},
                        {"output_tokens", out_tokens}
                    }}
                };
                res.set_content(resp.dump(), "application/json");
                std::fprintf(stderr,
                    "[Anthropic #%llu] in=%zu(hit=%d) out=%d dec=%.1f tok/s | prefill=%.0fms | stop=%s stream=0\n",
                    static_cast<unsigned long long>(rseq), prompt_ids.size(), restored, out_tokens, dec_tps, prefill_ms, stop_reason.c_str());
            } catch (const RequestCancelled&) {
                std::fprintf(stderr, "[Anthropic #%llu] client disconnected, cancelled\n", static_cast<unsigned long long>(rseq));
            } catch (const std::exception& e) {
                ++err_count_;
                res.status = 500;
                res.set_content(nlohmann::json{
                    {"type", "error"},
                    {"error", {{"type", "api_error"}, {"message", e.what()}}}
                }.dump(), "application/json");
            }
            return;
        }

        // Anthropic Messages API Streaming SSE
        auto sp_prompt = std::make_shared<std::vector<int64_t>>(std::move(prompt_ids));
        auto sp_tools  = std::make_shared<nlohmann::json>(std::move(tools));
        auto sp_stops  = std::make_shared<std::vector<std::string>>(std::move(stops));
        auto sp_forced_ids = std::make_shared<std::vector<int64_t>>(std::move(forced_tool_ids));
        res.set_chunked_content_provider("text/event-stream",
            [=, this](size_t, httplib::DataSink& sink) {
                std::lock_guard<std::mutex> lk(gen_mtx_);
                BusyGuard bg(busy_);
                try {
                    const auto& pids = *sp_prompt;
                    const auto& tdefs = *sp_tools;
                    const auto& stop_list = *sp_stops;

                    ToolCallStreamParser tc_parser(tdefs, call_prefix, tdefs.is_array() && !tdefs.empty(), max_tools_cap);
                    auto steady_now_ms = []() -> int64_t {
                        return std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();
                    };
                    SseKeepAlive keep_alive(steady_now_ms(), 2000);

                    std::string sse_buf;
                    sse_buf.reserve(4096);
                    auto queue_ev = [&](const char* ev_name, const nlohmann::json& payload) {
                        sse_buf += "event: ";
                        sse_buf += ev_name;
                        sse_buf += "\ndata: ";
                        sse_buf += payload.dump();
                        sse_buf += "\n\n";
                    };
                    auto flush_ev = [&]() {
                        if (!sink.is_writable()) return;
                        const int64_t now_ms = steady_now_ms();
                        if (!sse_buf.empty()) {
                            sink.write(sse_buf.data(), sse_buf.size());
                            sse_buf.clear();
                            keep_alive.mark_emitted(now_ms);
                        } else if (keep_alive.due(now_ms, tc_parser.is_buffering())) {
                            const char* ping = SseKeepAlive::anthropic_ping_frame();
                            sink.write(ping, std::char_traits<char>::length(ping));
                            keep_alive.mark_emitted(now_ms);
                        }
                    };

                    auto t_start = std::chrono::steady_clock::now();
                // Multimodal: inject ViT embeddings at the pad positions and
                // bypass the prefix ring — identical token IDs can carry
                // different visual content, so a restored prefix would hold
                // stale visual KV.
                if (has_visuals && !visual_rows.empty()) apply_visual_override(prompt_ids, visual_rows);
                CancelScope cancel(engine_, [&sink] { return !sink.is_writable(); });
                GuestScope guest(engine_, prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                                 static_cast<int>(prompt_ids.size()) + max_tokens + 16);
                const int restored = engine_.prefill_with_prefix_cache(
                    prompt_ids.data(), static_cast<int>(prompt_ids.size()),
                    /*compute_logits=*/true, /*save_imprints=*/!has_visuals,
                    /*use_prefix_cache=*/!has_visuals,
                    static_cast<int>(chat_.system_prefix_len(prompt_ids.data(), prompt_ids.size())));
                if (has_visuals) engine_.clear_visual_embedding_override();
                    auto t_prefill = std::chrono::steady_clock::now();

                    const size_t uncached_in = (pids.size() > static_cast<size_t>(restored))
                        ? (pids.size() - static_cast<size_t>(restored)) : 0;
                    queue_ev("message_start", {
                        {"type", "message_start"},
                        {"message", {
                            {"id", msg_id},
                            {"type", "message"},
                            {"role", "assistant"},
                            {"model", req_model},
                            {"content", nlohmann::json::array()},
                            {"stop_reason", nullptr},
                            {"stop_sequence", nullptr},
                            {"usage", {
                                {"input_tokens", uncached_in},
                                {"cache_creation_input_tokens", 0},
                                {"cache_read_input_tokens", restored},
                                {"output_tokens", 0}
                            }}
                        }}
                    });

                    enum class BlkType { None, Thinking, Text };
                    BlkType cur_blk = BlkType::None;
                    int cur_blk_idx = -1;
                    int next_blk_idx = 0;

                    auto close_open_blk = [&]() {
                        if (cur_blk == BlkType::Thinking) {
                            queue_ev("content_block_delta", {
                                {"type", "content_block_delta"},
                                {"index", cur_blk_idx},
                                {"delta", {{"type", "signature_delta"}, {"signature", "hf-local"}}}
                            });
                            queue_ev("content_block_stop", {{"type", "content_block_stop"}, {"index", cur_blk_idx}});
                        } else if (cur_blk == BlkType::Text) {
                            queue_ev("content_block_stop", {{"type", "content_block_stop"}, {"index", cur_blk_idx}});
                        }
                        cur_blk = BlkType::None;
                    };
                    auto emit_think_delta = [&](const std::string& dr) {
                        if (dr.empty()) return;
                        if (cur_blk != BlkType::Thinking) {
                            close_open_blk();
                            cur_blk_idx = next_blk_idx++;
                            cur_blk = BlkType::Thinking;
                            queue_ev("content_block_start", {
                                {"type", "content_block_start"},
                                {"index", cur_blk_idx},
                                {"content_block", {{"type", "thinking"}, {"thinking", ""}}}
                            });
                        }
                        queue_ev("content_block_delta", {
                            {"type", "content_block_delta"},
                            {"index", cur_blk_idx},
                            {"delta", {{"type", "thinking_delta"}, {"thinking", dr}}}
                        });
                    };
                    auto emit_text_delta = [&](const std::string& txt) {
                        if (txt.empty()) return;
                        if (cur_blk != BlkType::Text) {
                            close_open_blk();
                            cur_blk_idx = next_blk_idx++;
                            cur_blk = BlkType::Text;
                            queue_ev("content_block_start", {
                                {"type", "content_block_start"},
                                {"index", cur_blk_idx},
                                {"content_block", {{"type", "text"}, {"text", ""}}}
                            });
                        }
                        queue_ev("content_block_delta", {
                            {"type", "content_block_delta"},
                            {"index", cur_blk_idx},
                            {"delta", {{"type", "text_delta"}, {"text", txt}}}
                        });
                    };
                    auto emit_tool_block = [&](const nlohmann::json& tc) {
                        close_open_blk();
                        const int tidx = next_blk_idx++;
                        const auto& fn = tc["function"];
                        const std::string args_str = fn["arguments"].is_string()
                            ? fn["arguments"].get<std::string>() : fn["arguments"].dump();
                        queue_ev("content_block_start", {
                            {"type", "content_block_start"},
                            {"index", tidx},
                            {"content_block", {
                                {"type", "tool_use"},
                                {"id", tc["id"]},
                                {"name", fn["name"]},
                                {"input", nlohmann::json::object()}
                            }}
                        });
                        if (!args_str.empty()) {
                            queue_ev("content_block_delta", {
                                {"type", "content_block_delta"},
                                {"index", tidx},
                                {"delta", {{"type", "input_json_delta"}, {"partial_json", args_str}}}
                            });
                        }
                        queue_ev("content_block_stop", {{"type", "content_block_stop"}, {"index", tidx}});
                    };

                    auto think = ThinkBudget::make(start_in_think, anthropic_think_budget, max_tokens, tok_);
                    auto force_tool = ToolChoiceForce::make(start_in_think, *sp_forced_ids, tok_);
                    ThinkSplit splitter(start_in_think);
                    if (prefill_forced_tool) {
                        tc_parser.feed(forced_tool_text, emit_text_delta, emit_tool_block);
                    }
                    Utf8StreamDecoder utf8;
                    std::string stop_reason = "max_tokens";
                    StreamingStopWindow stop_win(stop_list);
                    int out_tokens = 0;

                    SamplingParams sp{};
                    sp.temperature = temperature;
                    sp.top_p = top_p;
                    sp.top_k = top_k;
                    sp.seed = seed;

                    auto emit_sse_tok = [&](int64_t tok_id) -> bool {
                        if (!sink.is_writable()) { stop_reason = "end_turn"; return false; }
                        ++out_tokens;
                        think.observe(tok_id);
                        force_tool.observe(tok_id);
                        if (tok_.is_stop_token(tok_id)) { stop_reason = "end_turn"; return false; }
                        std::string piece = utf8.push(tok_.decode_one(tok_id, false));
                        if (!piece.empty()) {
                            auto [dr, dc] = splitter.feed(piece);
                            if (!dr.empty()) emit_think_delta(dr);
                            if (!dc.empty()) {
                                std::string safe_dc = dc;
                                bool hit_stop = stop_win.active() && stop_win.feed(dc, safe_dc);
                                if (!safe_dc.empty()) {
                                    tc_parser.feed(safe_dc, emit_text_delta, emit_tool_block);
                                }
                                if (hit_stop) {
                                    stop_reason = "stop_sequence";
                                    return false;
                                }
                                if (tc_parser.reached_tool_cap()) {
                                    stop_reason = "tool_use";
                                    return false;
                                }
                            }
                        }
                        return out_tokens < max_tokens;
                    };

                    int64_t first_id = engine_.sample_token_gpu(sp, 0);
                    bool cont = emit_sse_tok(first_id);
                    flush_ev();
                    uint64_t step_ctr = 1;
                    int64_t pending = first_id;
                    if (cont && force_tool.due()) {
                        cont = force_tool.inject(engine_, pending, sp, step_ctr, max_ctx, emit_sse_tok);
                        flush_ev();
                    }

                    AdaptiveSpecController spec;
                    const int spec_bucket = (pids.size() >= 2048) ? 1 : 0;
                    spec.init(engine_.has_spec_drafter(), engine_.spec_max_draft_k(), sp.temperature,
                              static_cast<int>(pids.size()), has_explicit_seed, calibrated_m1_ms_[spec_bucket]);
                    while (cont && sink.is_writable()) {
                        if (engine_.seq_len() + 1 > max_ctx) { stop_reason = "max_tokens"; break; }
                        auto ts0 = std::chrono::steady_clock::now();
                        const int spec_room = engine_.has_dfly2()
                            ? (max_ctx - engine_.seq_len() - 1)
                            : std::min(max_ctx - engine_.seq_len() - 1, engine_.mtp_remaining_slots() - 1);
                        const bool can_spec = !force_tool.active() && (spec.use_spec || engine_.has_ngram_lookup_match(pending)) && (spec_room >= 1);
                        if (can_spec) {
                            const int k_req = std::min(spec.cur_k, spec_room);
                            auto r = engine_.decode_step_speculative(pending, k_req, sp, step_ctr++);
                            double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                            const bool had_oh = engine_.consume_step_overhead();
                            for (int j = 0; j < r.num_emitted && cont; ++j) cont = emit_sse_tok(r.emitted_tokens[j]);
                            flush_ev();
                            pending = r.emitted_tokens[r.num_emitted - 1];
                            spec.observe_spec(r.num_accepted_drafts, r.num_emitted, step_ms, had_oh);
                        } else {
                            engine_.forward_tokens(&pending, 1, true);
                            pending = engine_.sample_token_gpu(sp, step_ctr++);
                            double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                            const bool had_oh = engine_.consume_step_overhead();
                            cont = emit_sse_tok(pending);
                            flush_ev();
                            spec.observe_m1(step_ms, had_oh);
                        }
                        if (cont && force_tool.due()) {
                            cont = force_tool.inject(engine_, pending, sp, step_ctr, max_ctx, emit_sse_tok);
                            flush_ev();
                        }
                        if (cont && think.due()) {
                            cont = think.force_close(engine_, pending, sp, step_ctr, max_ctx, emit_sse_tok,
                                                     force_tool.consume_for_think_close());
                            flush_ev();
                        }
                    }
                    if (spec.m1_seeded) calibrated_m1_ms_[spec_bucket] = spec.m1_ms_per_tok;

                    std::string rem = utf8.flush();
                    if (!rem.empty()) {
                        auto [dr, dc] = splitter.feed(rem);
                        if (!dr.empty()) emit_think_delta(dr);
                        if (!dc.empty()) tc_parser.feed(dc, emit_text_delta, emit_tool_block);
                    }
                    auto [fr, fc] = splitter.finish();
                    if (!fr.empty()) emit_think_delta(fr);
                    if (!fc.empty()) {
                        std::string safe_fc = fc;
                        if (stop_win.active()) stop_win.feed(fc, safe_fc);
                        if (!safe_fc.empty()) tc_parser.feed(safe_fc, emit_text_delta, emit_tool_block);
                    }
                    if (stop_win.active()) {
                        std::string tail_stop = stop_win.flush();
                        if (!tail_stop.empty()) tc_parser.feed(tail_stop, emit_text_delta, emit_tool_block);
                    }
                    tc_parser.finish(emit_text_delta, emit_tool_block);
                    close_open_blk();
                    if (tc_parser.emitted_any_tool()) stop_reason = "tool_use";

                    queue_ev("message_delta", {
                        {"type", "message_delta"},
                        {"delta", {{"stop_reason", stop_reason}, {"stop_sequence", nullptr}}},
                        {"usage", {{"output_tokens", out_tokens}}}
                    });
                    queue_ev("message_stop", {{"type", "message_stop"}});
                    flush_ev();
                    sink.done();

                    auto t_end = std::chrono::steady_clock::now();
                    double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
                    double decode_ms  = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
                    double dec_tps    = (out_tokens > 1 && decode_ms > 0.0) ? ((out_tokens - 1) * 1000.0 / decode_ms) : 0.0;
                    std::fprintf(stderr,
                        "[Anthropic #%llu] in=%zu(hit=%d) out=%d dec=%.1f tok/s | prefill=%.0fms | stop=%s stream=1\n",
                        static_cast<unsigned long long>(rseq), pids.size(), restored, out_tokens, dec_tps, prefill_ms, stop_reason.c_str());
                } catch (const RequestCancelled&) {
                    std::fprintf(stderr, "[Anthropic #%llu] client disconnected, cancelled\n", static_cast<unsigned long long>(rseq));
                    sink.done();
                } catch (const std::exception& e) {
                    ++err_count_;
                    std::fprintf(stderr, "[Anthropic #%llu SSE ERROR] %s\n", static_cast<unsigned long long>(rseq), e.what());
                    if (sink.is_writable()) {
                        std::string err_sse = "event: error\ndata: " + nlohmann::json{
                            {"type", "error"},
                            {"error", {{"type", "api_error"}, {"message", e.what()}}}
                        }.dump() + "\n\n";
                        sink.write(err_sse.data(), err_sse.size());
                    }
                    sink.done();
                }
                return false;
            });
    });

    std::fprintf(stderr, "[Server] HyperFold-3090 (100%% C++20/CUDA) listening on http://%s:%d/v1 (OpenAI + Anthropic Messages API, model=%s)\n",
                 cfg_.host.c_str(), cfg_.port, cfg_.model_id.c_str());
    svr.listen(cfg_.host, cfg_.port);
    svr_ptr_ = nullptr;
}

} // namespace hf
