#include "inkling2_http_server.hpp"
#include "web_tools.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <httplib.h>
#include <json.hpp>
#include <numeric>
#include <random>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace hf {
namespace inkling2 {

namespace {

uint64_t xorshift64(uint64_t& state) {
    uint64_t x = state ? state : 0x9E3779B97F4A7C15ULL;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    state = x;
    return x;
}

// Stage-3 Question-Probed Sparse Exact Span Refresh for PHOTON C=4:
// Scores 64-token spans in `middle` [mid_begin .. mid_end) against the query at the end of `tail`
// using IDF-weighted unigram + bigram overlap, returning up to `max_tokens` exact tokens.
std::vector<int32_t> select_photon_refresh_tokens(
    const std::vector<int32_t>& prompt_ids,
    size_t mid_begin,
    size_t mid_end,
    size_t max_spans,
    size_t max_tokens = 320)
{
    if (max_spans == 0 || mid_end <= mid_begin + 64 || mid_end >= prompt_ids.size()) return {};

    constexpr int32_t kSpecialStart = 200000;
    const size_t tail_len = prompt_ids.size() - mid_end;
    const size_t q_begin = prompt_ids.size() - std::min(tail_len, size_t(160));

    std::unordered_set<int32_t> q_unigrams;
    std::unordered_set<uint64_t> q_bigrams;
    int32_t prev_tok = -1;
    for (size_t i = q_begin; i < prompt_ids.size(); ++i) {
        const int32_t tok = prompt_ids[i];
        if (tok < 0 || tok >= kSpecialStart) {
            prev_tok = -1;
            continue;
        }
        q_unigrams.insert(tok);
        if (prev_tok >= 0) {
            q_bigrams.insert((uint64_t(uint32_t(prev_tok)) << 32) | uint32_t(tok));
        }
        prev_tok = tok;
    }
    if (q_unigrams.empty()) return {};

    constexpr size_t kSpanSize = 64;
    const size_t mid_len = mid_end - mid_begin;
    const size_t num_spans = (mid_len + kSpanSize - 1) / kSpanSize;

    std::unordered_map<int32_t, uint32_t> df;
    df.reserve(q_unigrams.size() * 2);

    std::vector<std::vector<int32_t>> span_uni(num_spans);
    std::vector<std::vector<uint64_t>> span_bi(num_spans);
    std::unordered_set<int32_t> seen_u;
    std::unordered_set<uint64_t> seen_b;

    for (size_t s = 0; s < num_spans; ++s) {
        const size_t sb = mid_begin + s * kSpanSize;
        const size_t se = std::min(mid_end, sb + kSpanSize);
        seen_u.clear();
        seen_b.clear();
        int32_t prev = -1;
        for (size_t i = sb; i < se; ++i) {
            const int32_t tok = prompt_ids[i];
            if (tok < 0 || tok >= kSpecialStart) {
                prev = -1;
                continue;
            }
            if (q_unigrams.count(tok) && seen_u.insert(tok).second) {
                span_uni[s].push_back(tok);
                df[tok] += 1;
            }
            if (prev >= 0) {
                const uint64_t bg = (uint64_t(uint32_t(prev)) << 32) | uint32_t(tok);
                if (q_bigrams.count(bg) && seen_b.insert(bg).second) {
                    span_bi[s].push_back(bg);
                }
            }
            prev = tok;
        }
    }

    auto idf_of = [&](int32_t tok) -> float {
        auto it = df.find(tok);
        if (it == df.end() || it->second == 0 || it->second >= num_spans) return 0.0f;
        return std::log((float(num_spans) + 1.0f) / (float(it->second) + 1.0f));
    };

    std::vector<std::pair<float, size_t>> scored;
    scored.reserve(num_spans);
    for (size_t s = 0; s < num_spans; ++s) {
        if (span_uni[s].empty()) continue;
        float sc = 0.0f;
        for (int32_t tok : span_uni[s]) sc += idf_of(tok);
        for (uint64_t bg : span_bi[s]) {
            const int32_t a = int32_t(uint32_t(bg >> 32));
            const int32_t b = int32_t(uint32_t(bg & 0xFFFFFFFFu));
            sc += 2.0f * (idf_of(a) + idf_of(b));
        }
        if (sc > 1.5f) scored.emplace_back(sc, s);
    }
    if (scored.empty()) return {};

    const size_t take = std::min(max_spans, scored.size());
    std::partial_sort(scored.begin(), scored.begin() + take, scored.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });

    std::vector<std::pair<size_t, size_t>> intervals;
    intervals.reserve(take);
    for (size_t i = 0; i < take; ++i) {
        const size_t s = scored[i].second;
        const size_t sb = mid_begin + s * kSpanSize;
        const size_t se = std::min(mid_end, sb + kSpanSize);
        const size_t eb = (sb >= mid_begin + 16) ? (sb - 16) : mid_begin;
        const size_t ee = std::min(mid_end, se + 16);
        intervals.emplace_back(eb, ee);
    }
    std::sort(intervals.begin(), intervals.end());

    std::vector<int32_t> out;
    out.reserve(max_tokens);
    size_t cur_b = intervals[0].first;
    size_t cur_e = intervals[0].second;
    auto flush_iv = [&](size_t b, size_t e) {
        for (size_t i = b; i < e && out.size() < max_tokens; ++i) {
            out.push_back(prompt_ids[i]);
        }
    };
    for (size_t i = 1; i < intervals.size(); ++i) {
        if (intervals[i].first <= cur_e) {
            cur_e = std::max(cur_e, intervals[i].second);
        } else {
            flush_iv(cur_b, cur_e);
            cur_b = intervals[i].first;
            cur_e = intervals[i].second;
        }
    }
    flush_iv(cur_b, cur_e);
    return out;
}

// Prompt-lookup N-gram drafter: searches `history` backwards for the longest match (n=4,3,2)
// ending with the current suffix, and proposes up to `max_draft` continuation tokens.
int draft_ngram_tokens(
    const std::vector<int32_t>& history,
    int max_draft,
    int32_t* out_draft)
{
    const int n_hist = int(history.size());
    if (n_hist < 3 || max_draft <= 0) return 0;
    for (int ng = 4; ng >= 3; --ng) {
        if (n_hist < ng + 1) continue;
        // Search from most recent occurrence backwards (capped to last 4096 tokens for speed)
        const int start_i = std::max(0, n_hist - 4096);
        for (int i = n_hist - ng - 1; i >= start_i; --i) {
            bool match = true;
            for (int j = 0; j < ng; ++j) {
                if (history[size_t(i + j)] != history[size_t(n_hist - ng + j)]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                int avail = std::min(max_draft, n_hist - (i + ng));
                for (int k = 0; k < avail; ++k) {
                    out_draft[k] = history[size_t(i + ng + k)];
                }
                return avail;
            }
        }
    }
    return 0;
}

// Choose adaptive draft length n_draft in {0, 2..max_d} maximizing E[tokens] / verify_cost(1 + n_draft).
// For MoE verify (Inkling-2 EXL3), verify has a fixed multi-expert step cost above M=1:
//   RX 7900 XTX: M=1 ~10.96ms, K=4 ~19.16+1.94ms (1.92x), K=8 ~21.46+1.94ms (2.13x) -> cost(n) = 1.75 + 0.055*n.
int choose_adaptive_draft_len(const float conf[7], int max_d, bool is_igpu, bool dspark_moe_cost = false) {
    if (max_d < 2) return 0;
    const int limit = std::min(7, max_d);
    const float base  = dspark_moe_cost ? (is_igpu ? 2.00f : 1.72f) : 1.0f;
    const float slope = dspark_moe_cost ? (is_igpu ? 0.14f : 0.055f) : (is_igpu ? 0.28f : 0.08f);
    float best_rate = dspark_moe_cost ? 1.05f : 1.0f; // require >=5% expected gain over M=1 for D-Spark
    int best_n = 0;
    float cum_p = 1.0f;
    float exp_tok = 1.0f;
    for (int d = 0; d < limit; ++d) {
        cum_p *= std::max(0.0f, std::min(1.0f, conf[d]));
        exp_tok += cum_p;
        if (d + 1 >= 2) {
            const float cost = base + slope * float(d + 1);
            const float rate = exp_tok / cost;
            if (rate > best_rate) {
                best_rate = rate;
                best_n = d + 1;
            }
        }
    }
    return best_n;
}

// Extract the longest valid complete UTF-8 prefix from `buf`, leaving any trailing
// incomplete multi-byte sequence in `buf` for the next token.
std::string pop_complete_utf8(std::string& buf) {
    if (buf.empty()) return {};
    size_t n = buf.size();
    // Inspect up to the last 3 bytes to see if a multi-byte sequence is cut short
    size_t cut = n;
    for (size_t back = 1; back <= 3 && back <= n; ++back) {
        unsigned char c = static_cast<unsigned char>(buf[n - back]);
        if ((c & 0xC0) == 0x80) continue; // continuation byte
        size_t expected = 1;
        if ((c & 0xE0) == 0xC0) expected = 2;
        else if ((c & 0xF0) == 0xE0) expected = 3;
        else if ((c & 0xF8) == 0xF0) expected = 4;
        if (back < expected) cut = n - back;
        break;
    }
    if (cut == 0) return {};
    std::string out = buf.substr(0, cut);
    buf.erase(0, cut);
    return out;
}

// Token-by-token streaming parser for Inkling-2-Mini control tags:
//   <|content_thinking|> ... <|end_message|>
//   <|content_text|>     ... <|end_message|>
//   <|content_invoke_tool_json|> ... <|end_message|>
class Inkling2StreamParser {
public:
    enum class Mode { None, Thinking, Text, ToolCall };

    struct Callbacks {
        std::function<bool(const std::string&)> on_thinking;
        std::function<bool(const std::string&)> on_text;
        std::function<bool(const std::string& id, const std::string& name, const std::string& args_json)> on_tool_call;
    };

    Inkling2StreamParser(
        const Inkling2Tokenizer& tok,
        int32_t tok_think,
        int32_t tok_text,
        int32_t tok_tool,
        int32_t tok_end_msg,
        int32_t tok_model,
        bool start_in_text,
        Callbacks cb,
        bool start_in_tool = false,
        std::string initial_tool_prefix = {},
        std::string id_prefix = "call_inkling2_")
        : tok_(tok),
          tok_think_(tok_think),
          tok_text_(tok_text),
          tok_tool_(tok_tool),
          tok_end_msg_(tok_end_msg),
          tok_model_(tok_model),
          mode_(start_in_tool ? Mode::ToolCall : (start_in_text ? Mode::Text : Mode::None)),
          seen_control_tag_(start_in_text || start_in_tool),
          cb_(std::move(cb)),
          tool_buf_(std::move(initial_tool_prefix)),
          id_prefix_(std::move(id_prefix)) {}

    bool feed(int32_t tok_id) {
        if (tok_id == tok_think_) {
            if (!flush_utf8()) return false;
            mode_ = Mode::Thinking;
            seen_control_tag_ = true;
            return true;
        }
        if (tok_id == tok_text_) {
            if (!flush_utf8()) return false;
            mode_ = Mode::Text;
            seen_control_tag_ = true;
            return true;
        }
        if (tok_id == tok_tool_) {
            if (!flush_utf8()) return false;
            mode_ = Mode::ToolCall;
            seen_control_tag_ = true;
            tool_buf_.clear();
            return true;
        }
        if (tok_id == tok_end_msg_) {
            if (!flush_utf8()) return false;
            if (mode_ == Mode::ToolCall) {
                if (!emit_tool_call()) return false;
            }
            mode_ = Mode::None;
            seen_control_tag_ = true;
            return true;
        }
        if (tok_id == tok_model_) {
            seen_control_tag_ = true;
            return true;
        }

        // After a control tag (e.g. <|message_model|> or <|end_message|>), tokens emitted
        // before the next <|content_*|> tag are message headers (such as the tool name
        // before <|content_invoke_tool_json|>) and must not leak into assistant text.
        if (mode_ == Mode::None && seen_control_tag_) {
            return true;
        }

        std::string piece = tok_.decode_one(tok_id, true);
        if (piece.empty()) return true;

        if (mode_ == Mode::ToolCall) {
            tool_buf_ += piece;
            return true;
        }
        utf8_buf_ += piece;
        std::string ready = pop_complete_utf8(utf8_buf_);
        if (ready.empty()) return true;
        if (mode_ == Mode::Thinking) {
            return cb_.on_thinking ? cb_.on_thinking(ready) : true;
        }
        return cb_.on_text ? cb_.on_text(ready) : true;
    }

    bool finish() {
        if (!flush_utf8()) return false;
        if (mode_ == Mode::ToolCall && !tool_buf_.empty()) {
            if (!emit_tool_call()) return false;
        }
        return true;
    }

    bool emitted_tool_call() const { return tool_count_ > 0; }

private:
    bool flush_utf8() {
        if (utf8_buf_.empty()) return true;
        std::string rem = std::move(utf8_buf_);
        utf8_buf_.clear();
        if (mode_ == Mode::Thinking) {
            return cb_.on_thinking ? cb_.on_thinking(rem) : true;
        }
        return cb_.on_text ? cb_.on_text(rem) : true;
    }

    bool emit_tool_call() {
        std::string body = std::move(tool_buf_);
        tool_buf_.clear();
        try {
            auto j = nlohmann::json::parse(body);
            std::string name = j.value("name", "");
            std::string args_str = "{}";
            const nlohmann::json* arg_val = nullptr;
            if (j.contains("args")) arg_val = &j["args"];
            else if (j.contains("arguments")) arg_val = &j["arguments"];
            if (arg_val) {
                if (arg_val->is_string()) {
                    try {
                        auto parsed_args = nlohmann::json::parse(arg_val->get<std::string>());
                        args_str = parsed_args.dump();
                    } catch (...) {
                        args_str = arg_val->get<std::string>();
                    }
                } else if (!arg_val->is_null()) {
                    args_str = arg_val->dump();
                }
            }
            std::string id = id_prefix_ + std::to_string(++tool_count_);
            if (cb_.on_tool_call) return cb_.on_tool_call(id, name, args_str);
        } catch (...) {
        }
        return true;
    }

    const Inkling2Tokenizer& tok_;
    int32_t tok_think_ = -1;
    int32_t tok_text_ = -1;
    int32_t tok_tool_ = -1;
    int32_t tok_end_msg_ = -1;
    int32_t tok_model_ = -1;
    Mode mode_ = Mode::None;
    bool seen_control_tag_ = false;
    Callbacks cb_;
    std::string utf8_buf_;
    std::string tool_buf_;
    std::string id_prefix_;
    int tool_count_ = 0;
};

void convert_anthropic_request(
    const nlohmann::json& body,
    nlohmann::json& oai_msgs,
    nlohmann::json& oai_tools,
    bool& disable_thinking,
    int& req_think_budget,
    std::string& effort)
{
    oai_msgs = nlohmann::json::array();
    if (body.contains("system")) {
        std::string sys_text;
        if (body["system"].is_string()) {
            sys_text = body["system"].get<std::string>();
        } else if (body["system"].is_array()) {
            for (const auto& blk : body["system"]) {
                if (blk.is_object() && blk.value("type", "") == "text") {
                    if (!sys_text.empty()) sys_text += "\n";
                    sys_text += blk.value("text", "");
                }
            }
        }
        if (!sys_text.empty()) {
            oai_msgs.push_back({{"role", "system"}, {"content", sys_text}});
        }
    }

    if (body.contains("messages") && body["messages"].is_array()) {
        for (const auto& m : body["messages"]) {
            const std::string role = m.value("role", "user");
            if (!m.contains("content") || m["content"].is_string()) {
                oai_msgs.push_back({{"role", role}, {"content", m.value("content", "")}});
                continue;
            }
            if (!m["content"].is_array()) continue;

            std::string text_acc;
            std::string think_acc;
            nlohmann::json tool_calls = nlohmann::json::array();
            std::vector<nlohmann::json> tool_results;

            for (const auto& blk : m["content"]) {
                if (!blk.is_object()) continue;
                const std::string btype = blk.value("type", "");
                if (btype == "text") {
                    text_acc += blk.value("text", "");
                } else if (btype == "thinking") {
                    think_acc += blk.value("thinking", "");
                } else if (btype == "tool_use") {
                    const std::string tid = blk.value("id", "call_inkling2");
                    const std::string tname = blk.value("name", "");
                    const std::string targs = blk.contains("input") ? blk["input"].dump() : "{}";
                    tool_calls.push_back({
                        {"id", tid},
                        {"type", "function"},
                        {"function", {{"name", tname}, {"arguments", targs}}}
                    });
                } else if (btype == "tool_result") {
                    std::string out_str;
                    if (blk.contains("content")) {
                        if (blk["content"].is_string()) {
                            out_str = blk["content"].get<std::string>();
                        } else if (blk["content"].is_array()) {
                            for (const auto& sub : blk["content"]) {
                                if (sub.is_object() && sub.value("type", "") == "text") {
                                    if (!out_str.empty()) out_str += "\n";
                                    out_str += sub.value("text", "");
                                }
                            }
                        } else {
                            out_str = blk["content"].dump();
                        }
                    }
                    tool_results.push_back({
                        {"role", "tool"},
                        {"tool_call_id", blk.value("tool_use_id", "")},
                        {"content", out_str}
                    });
                }
            }

            for (auto& tr : tool_results) oai_msgs.push_back(std::move(tr));
            if (!text_acc.empty() || !think_acc.empty() || !tool_calls.empty()) {
                nlohmann::json om = {{"role", role}, {"content", text_acc}};
                if (!think_acc.empty()) om["reasoning_content"] = think_acc;
                if (!tool_calls.empty()) om["tool_calls"] = std::move(tool_calls);
                oai_msgs.push_back(std::move(om));
            }
        }
    }

    oai_tools = nlohmann::json();
    if (body.contains("tools") && body["tools"].is_array() && !body["tools"].empty()) {
        oai_tools = nlohmann::json::array();
        for (const auto& t : body["tools"]) {
            if (!t.is_object()) continue;
            nlohmann::json fn = {
                {"name", t.value("name", "")},
                {"description", t.value("description", "")},
                {"parameters", t.contains("input_schema") ? t["input_schema"] : nlohmann::json::object()}
            };
            oai_tools.push_back({{"type", "function"}, {"function", std::move(fn)}});
        }
    }

    disable_thinking = false;
    req_think_budget = -1;
    if (body.contains("thinking") && body["thinking"].is_object()) {
        const std::string ttype = body["thinking"].value("type", "enabled");
        if (ttype == "disabled") {
            disable_thinking = true;
        } else if (body["thinking"].contains("budget_tokens") && body["thinking"]["budget_tokens"].is_number_integer()) {
            req_think_budget = body["thinking"]["budget_tokens"].get<int>();
        }
    }
    effort = body.value("reasoning_effort", disable_thinking ? "none" : "high");
}

struct Inkling2ToolChoice {
    enum class Kind { Auto, None, Required, Named };
    Kind kind = Kind::Auto;
    std::string name;
};

Inkling2ToolChoice parse_inkling2_tool_choice(const nlohmann::json& body, bool is_anthropic) {
    Inkling2ToolChoice tc;
    if (!body.contains("tool_choice") || body["tool_choice"].is_null()) return tc;
    const auto& v = body["tool_choice"];
    if (v.is_string()) {
        const std::string s = v.get<std::string>();
        if (s == "none") tc.kind = Inkling2ToolChoice::Kind::None;
        else if (s == "required" || s == "any") tc.kind = Inkling2ToolChoice::Kind::Required;
        return tc;
    }
    if (v.is_object()) {
        const std::string t = v.value("type", "");
        if (t == "none") {
            tc.kind = Inkling2ToolChoice::Kind::None;
        } else if (t == "any" || t == "required") {
            tc.kind = Inkling2ToolChoice::Kind::Required;
        } else if (is_anthropic && t == "tool") {
            tc.kind = Inkling2ToolChoice::Kind::Named;
            tc.name = v.value("name", "");
        } else if (!is_anthropic && t == "function" && v.contains("function") && v["function"].is_object()) {
            tc.kind = Inkling2ToolChoice::Kind::Named;
            tc.name = v["function"].value("name", "");
        }
    }
    return tc;
}

std::vector<std::string> parse_stop_sequences(const nlohmann::json& body, const char* key) {
    std::vector<std::string> out;
    if (!body.contains(key) || body[key].is_null()) return out;
    const auto& v = body[key];
    if (v.is_string()) {
        std::string s = v.get<std::string>();
        if (!s.empty()) out.push_back(std::move(s));
    } else if (v.is_array()) {
        for (const auto& item : v) {
            if (item.is_string()) {
                std::string s = item.get<std::string>();
                if (!s.empty()) out.push_back(std::move(s));
            }
        }
    }
    return out;
}

void strip_stop_sequence(std::string& text, const std::string& stop) {
    if (stop.empty()) return;
    size_t pos = text.rfind(stop);
    if (pos != std::string::npos && pos + stop.size() == text.size()) {
        text.erase(pos);
    }
}

} // namespace

Inkling2HttpServer::Inkling2HttpServer(
    Inkling2Engine& engine,
    const Inkling2Tokenizer& tokenizer,
    const ServerConfig& cfg,
    DSparkDrafter* dspark,
    DFlash2Drafter* dflash2,
    bool is_igpu,
    std::string session_file,
    bool use_photon)
    : engine_(engine), tok_(tokenizer), cfg_(cfg), dspark_(dspark), dflash2_(dflash2),
      is_igpu_(is_igpu), use_photon_(use_photon), session_file_(std::move(session_file))
{
    auto one_id = [&](std::string_view tag) -> int32_t {
        auto v = tok_.encode(tag, true);
        return v.size() == 1 ? v[0] : -1;
    };
    tok_think_   = one_id("<|content_thinking|>");
    tok_text_    = one_id("<|content_text|>");
    tok_tool_    = one_id("<|content_invoke_tool_json|>");
    tok_end_msg_ = one_id("<|end_message|>");
    tok_model_   = one_id("<|message_model|>");
    forced_close_think_ = tok_.encode("<|end_message|><|message_model|><|content_text|>", true);
    if (!session_file_.empty()) {
        (void)engine_.load_session(session_file_, cached_tokens_, snap_tokens_);
    }
}

void Inkling2HttpServer::stop() {
    stop_requested_.store(true, std::memory_order_relaxed);
    if (svr_ptr_) {
        static_cast<httplib::Server*>(svr_ptr_)->stop();
    }
}

struct Ink2BatchJob {
    std::vector<int32_t> prompt_ids;
    float temperature = 0.0f;
    float top_p = 0.95f;
    int top_k = 40;
    int max_tokens = 256;
    uint64_t rng = 1;
    bool adopted_slot0 = false;
    int32_t adopted_pending_tok = 0;

    std::mutex mtx;
    std::condition_variable cv;
    std::deque<int32_t> token_q;
    double prefill_ms = 0.0;
    bool done = false;
    std::string error_msg;
    int batch_steps = 0;

    std::atomic<bool> cancel{false};

    bool pop_next(int32_t& out_tok) {
        std::unique_lock<std::mutex> lk(mtx);
        cv.wait(lk, [&]() { return !token_q.empty() || done; });
        if (!token_q.empty()) {
            out_tok = token_q.front();
            token_q.pop_front();
            return true;
        }
        if (!error_msg.empty()) throw std::runtime_error(error_msg);
        return false;
    }
};

struct Inkling2HttpServer::BatchScheduler {
    Inkling2HttpServer& owner;
    std::mutex mtx;
    std::condition_variable cv;
    std::condition_variable idle_cv;
    std::deque<std::shared_ptr<Ink2BatchJob>> pending;
    std::shared_ptr<Ink2BatchJob> adopted_slot0;
    bool sched_busy = false;
    bool stop_flag = false;
    std::thread worker;

    struct ActiveSlot {
        int slot = 0;
        std::shared_ptr<Ink2BatchJob> job;
        int32_t pending_tok = 0;
        int emitted = 0;
        uint64_t rng = 1;
    };

    explicit BatchScheduler(Inkling2HttpServer& o) : owner(o) {}
    ~BatchScheduler() { stop_and_join(); }

    void start() {
        stop_flag = false;
        worker = std::thread([this]() { loop(); });
    }

    void stop_and_join() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop_flag = true;
        }
        cv.notify_all();
        idle_cv.notify_all();
        if (worker.joinable()) worker.join();
    }

    bool has_work() {
        std::lock_guard<std::mutex> lk(mtx);
        return sched_busy || !pending.empty() || adopted_slot0 != nullptr;
    }

    bool has_pending() {
        std::lock_guard<std::mutex> lk(mtx);
        return !pending.empty();
    }

    void submit(std::shared_ptr<Ink2BatchJob> job) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            pending.push_back(std::move(job));
        }
        cv.notify_one();
    }

    // Atomically mark scheduler busy with an already-prefilled slot 0 before caller releases gen_mtx_
    void submit_adopted_slot0(std::shared_ptr<Ink2BatchJob> job) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            sched_busy = true;
            adopted_slot0 = std::move(job);
        }
        cv.notify_one();
    }

    void wait_until_idle() {
        std::unique_lock<std::mutex> lk(mtx);
        idle_cv.wait(lk, [&]() { return stop_flag || (!sched_busy && pending.empty() && adopted_slot0 == nullptr); });
    }

    void wake() { cv.notify_all(); }

    void finish_job(const std::shared_ptr<Ink2BatchJob>& job, const std::string& err = {}) {
        std::lock_guard<std::mutex> jlk(job->mtx);
        if (!err.empty()) job->error_msg = err;
        job->done = true;
        job->cv.notify_all();
    }

    void loop() {
        (void)cudaSetDevice(owner.cfg_.device_id);
        const int max_slots = owner.engine_.max_batch_slots();
        const int slot_cap  = owner.engine_.slot_kv_cap();
        const int V         = owner.engine_.vocab_size();
        std::vector<float> single_logits(static_cast<size_t>(V));
        std::vector<float> batch_logits(static_cast<size_t>(max_slots) * V);
        std::vector<ActiveSlot> active;
        std::vector<bool> slot_used(static_cast<size_t>(max_slots), false);

        auto pick_free_slot = [&]() -> int {
            for (int s = 0; s < max_slots; ++s) {
                if (!slot_used[static_cast<size_t>(s)]) return s;
            }
            return -1;
        };

        auto evict_idx = [&](size_t idx, const std::string& err = {}) {
            auto& a = active[idx];
            finish_job(a.job, err);
            slot_used[static_cast<size_t>(a.slot)] = false;
            active.erase(active.begin() + static_cast<std::ptrdiff_t>(idx));
        };

        for (;;) {
            if (active.empty()) {
                std::unique_lock<std::mutex> lk(mtx);
                sched_busy = false;
                idle_cv.notify_all();
                cv.wait(lk, [&]() {
                    return stop_flag || adopted_slot0 != nullptr ||
                           (!pending.empty() && owner.exclusive_waiters_.load(std::memory_order_acquire) == 0);
                });
                if (stop_flag && pending.empty() && adopted_slot0 == nullptr) break;
                if (pending.empty() && adopted_slot0 == nullptr) continue;
                sched_busy = true;
            }

            std::unique_lock<std::mutex> glk(owner.gen_mtx_);
            owner.busy_.store(true, std::memory_order_relaxed);
            struct BusyClr {
                std::atomic<bool>& b;
                ~BusyClr() { b.store(false, std::memory_order_relaxed); }
            } bclr{owner.busy_};
            owner.cached_tokens_.clear();

            while (true) {
                // 0. Adopt handed-off live slot 0 if present
                {
                    std::shared_ptr<Ink2BatchJob> ad;
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        ad = std::move(adopted_slot0);
                    }
                    if (ad) {
                        slot_used[0] = true;
                        ActiveSlot as;
                        as.slot = 0;
                        as.pending_tok = ad->adopted_pending_tok;
                        as.emitted = 0;
                        as.rng = ad->rng;
                        as.job = std::move(ad);
                        active.push_back(std::move(as));
                    }
                }

                // 1. Evict cancelled active jobs
                for (size_t i = active.size(); i-- > 0;) {
                    if (active[i].job->cancel.load(std::memory_order_acquire) ||
                        owner.stop_requested_.load(std::memory_order_relaxed)) {
                        evict_idx(i);
                    }
                }

                // 2. Admit pending jobs into free slots
                while (static_cast<int>(active.size()) < max_slots) {
                    if (owner.exclusive_waiters_.load(std::memory_order_acquire) > 0) break;
                    std::shared_ptr<Ink2BatchJob> next_job;
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        if (pending.empty()) break;
                        next_job = std::move(pending.front());
                        pending.pop_front();
                    }
                    if (next_job->cancel.load(std::memory_order_acquire) ||
                        owner.stop_requested_.load(std::memory_order_relaxed)) {
                        finish_job(next_job);
                        continue;
                    }
                    const int s = pick_free_slot();
                    if (s < 0) {
                        std::lock_guard<std::mutex> lk(mtx);
                        pending.push_front(std::move(next_job));
                        break;
                    }
                    slot_used[static_cast<size_t>(s)] = true;
                    try {
                        auto tp0 = std::chrono::steady_clock::now();
                        owner.engine_.reset_slot(s);
                        owner.engine_.prefill_slot(
                            s, next_job->prompt_ids.data(),
                            static_cast<int>(next_job->prompt_ids.size()), single_logits.data());
                        uint64_t jrng = next_job->rng;
                        const int32_t first_id = owner.sample_logits(
                            single_logits.data(), V, next_job->temperature, next_job->top_p, next_job->top_k, jrng);
                        const double pms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - tp0).count();
                        const bool stop_now = owner.tok_.is_stop_token(first_id) || (1 >= next_job->max_tokens);
                        {
                            std::lock_guard<std::mutex> jlk(next_job->mtx);
                            next_job->prefill_ms = pms;
                            next_job->token_q.push_back(first_id);
                            if (stop_now) next_job->done = true;
                            next_job->cv.notify_all();
                        }
                        if (stop_now) {
                            slot_used[static_cast<size_t>(s)] = false;
                        } else {
                            ActiveSlot as;
                            as.slot = s;
                            as.pending_tok = first_id;
                            as.emitted = 1;
                            as.rng = jrng;
                            as.job = std::move(next_job);
                            active.push_back(std::move(as));
                        }
                    } catch (const std::exception& e) {
                        slot_used[static_cast<size_t>(s)] = false;
                        finish_job(next_job, e.what());
                    }
                }

                if (active.empty()) break;

                // 3. Batched decode step (B = 1..max_slots, single HIP Graph launch!)
                const int B = static_cast<int>(active.size());
                int32_t sids[Inkling2Engine::MAX_BATCH_SLOTS];
                int32_t cur_toks[Inkling2Engine::MAX_BATCH_SLOTS];
                int32_t nxt_toks[Inkling2Engine::MAX_BATCH_SLOTS];
                bool all_greedy = true;
                for (int m = 0; m < B; ++m) {
                    sids[m]     = active[m].slot;
                    cur_toks[m] = active[m].pending_tok;
                    if (active[m].job->temperature > 1e-5f) all_greedy = false;
                }
                try {
                    if (all_greedy) {
                        owner.engine_.forward_batch_decode(sids, cur_toks, B, nullptr, nxt_toks);
                    } else {
                        owner.engine_.forward_batch_decode(sids, cur_toks, B, batch_logits.data(), nullptr);
                        for (int m = 0; m < B; ++m) {
                            const auto& j = *active[m].job;
                            nxt_toks[m] = owner.sample_logits(
                                batch_logits.data() + static_cast<size_t>(m) * V,
                                V, j.temperature, j.top_p, j.top_k, active[m].rng);
                        }
                    }
                    std::vector<size_t> to_evict;
                    for (int m = 0; m < B; ++m) {
                        auto& a = active[m];
                        const int32_t tid = nxt_toks[m];
                        a.pending_tok = tid;
                        ++a.emitted;
                        const bool finished = owner.tok_.is_stop_token(tid) ||
                                              a.emitted >= a.job->max_tokens ||
                                              owner.engine_.slot_seq_len(a.slot) + 1 >= slot_cap;
                        {
                            std::lock_guard<std::mutex> jlk(a.job->mtx);
                            ++a.job->batch_steps;
                            a.job->token_q.push_back(tid);
                            a.job->cv.notify_all();
                        }
                        if (finished) to_evict.push_back(static_cast<size_t>(m));
                    }
                    for (size_t k = to_evict.size(); k-- > 0;) {
                        evict_idx(to_evict[k]);
                    }
                } catch (const std::exception& e) {
                    for (size_t i = active.size(); i-- > 0;) {
                        evict_idx(i, e.what());
                    }
                }
            }
        }
    }
};

Inkling2HttpServer::~Inkling2HttpServer() {
    if (scheduler_) scheduler_->stop_and_join();
}

size_t Inkling2HttpServer::prefill_with_prefix_cache(
    const std::vector<int32_t>& prompt_ids,
    const std::string& prompt_text,
    float* logits_out)
{
    const bool allow_cache = (std::getenv("NEFON_NO_PREFIX_CACHE") == nullptr);
    const bool use_photon  = use_photon_ || (std::getenv("NEFON_INK2_PHOTON") != nullptr);
    size_t photon_thresh = 4096;
    if (const char* th_env = std::getenv("NEFON_INK2_PHOTON_THRESHOLD")) {
        int v = std::atoi(th_env);
        if (v >= 1024) photon_thresh = size_t(v);
    }
    size_t photon_refresh_spans = 4;
    if (const char* rs_env = std::getenv("NEFON_INK2_PHOTON_REFRESH_SPANS")) {
        int v = std::atoi(rs_env);
        photon_refresh_spans = (v <= 0) ? 0 : size_t(std::min(v, 16));
    }
    constexpr size_t kExactTail = 512;
    const size_t N = prompt_ids.size();

    auto run_suffix = [&](size_t start_idx) {
        const size_t rem = N - start_idx;
        if (use_photon && rem >= photon_thresh && rem > kExactTail + 256) {
            const size_t raw_mid = rem - kExactTail;
            const size_t mid_len = raw_mid & ~size_t(3);
            const size_t tail_start = start_idx + mid_len;
            engine_.forward_photon_middle(prompt_ids.data() + start_idx, int(mid_len));
            if (photon_refresh_spans > 0) {
                auto refresh_toks = select_photon_refresh_tokens(
                    prompt_ids, start_idx, tail_start, photon_refresh_spans);
                if (!refresh_toks.empty()) {
                    engine_.forward(refresh_toks.data(), int(refresh_toks.size()), nullptr);
                }
            }
            engine_.forward(prompt_ids.data() + tail_start, int(N - tail_start), logits_out);
        } else {
            engine_.forward(prompt_ids.data() + start_idx, int(rem), logits_out);
        }
    };

    if (allow_cache && N > 1) {
        // 1. Exact multi-turn continuation: prompt_ids strictly extends cached_tokens_
        if (!cached_tokens_.empty() &&
            cached_tokens_.size() == size_t(engine_.seq_len()) &&
            N > cached_tokens_.size() &&
            std::equal(cached_tokens_.begin(), cached_tokens_.end(), prompt_ids.begin()))
        {
            const size_t hit = cached_tokens_.size();
            run_suffix(hit);
            if (!use_photon && N > 64) {
                engine_.save_prefix_snapshot(1);
                snap_tokens_[1] = prompt_ids;
            }
            return hit;
        }

        // 2. Snapshot hit (slot 1 = last prefill, slot 0 = system/tools prefix).
        // Valid iff global KV [0..snap_len-1] is intact (cached_tokens_ also begins with snap_tokens_[s]).
        int best_slot = -1;
        size_t best_len = 0;
        for (int s = 0; s < Inkling2Engine::NUM_PREFIX_SNAPS; ++s) {
            const auto& st = snap_tokens_[s];
            if (!st.empty() && st.size() > best_len && N > st.size() &&
                cached_tokens_.size() >= st.size() &&
                std::equal(st.begin(), st.end(), cached_tokens_.begin()) &&
                std::equal(st.begin(), st.end(), prompt_ids.begin()))
            {
                best_slot = s;
                best_len = st.size();
            }
        }
        if (best_slot >= 0) {
            engine_.restore_prefix_snapshot(best_slot);
            run_suffix(best_len);
            // Advance slot 1 across multi-turn conversations (even when clients strip thinking
            // between turns), while avoiding clobbering a long session with a short sidecar request.
            const bool is_short_sidecar = (best_slot == 0 && snap_tokens_[1].size() >= 1024 && N * 2 < snap_tokens_[1].size());
            if (!use_photon && N > 64 && !is_short_sidecar) {
                engine_.save_prefix_snapshot(1);
                snap_tokens_[1] = prompt_ids;
            }
            return best_len;
        }

        // 2b. Multi-slot NVMe disk session LRU (4 slots) when switching between workspaces:
        if (!session_file_.empty()) {
            constexpr int kDiskSlots = 4;
            auto slot_bin = [&](int i) { return session_file_ + ".slot" + std::to_string(i); };
            auto slot_tok = [&](int i) { return session_file_ + ".slot" + std::to_string(i) + ".tok"; };
            auto read_tok_file = [&](const std::string& p, std::vector<int32_t>& out) -> bool {
                std::ifstream f(p, std::ios::binary);
                if (!f) return false;
                uint32_t cnt = 0;
                if (!f.read(reinterpret_cast<char*>(&cnt), sizeof(cnt)) || cnt == 0 || cnt > 1048576u) return false;
                out.resize(cnt);
                return bool(f.read(reinterpret_cast<char*>(out.data()), size_t(cnt) * sizeof(int32_t)));
            };
            auto write_tok_file = [&](const std::string& p, const std::vector<int32_t>& toks) {
                std::ofstream f(p + ".tmp", std::ios::binary | std::ios::trunc);
                if (!f) return;
                uint32_t cnt = uint32_t(toks.size());
                f.write(reinterpret_cast<const char*>(&cnt), sizeof(cnt));
                if (cnt > 0) f.write(reinterpret_cast<const char*>(toks.data()), size_t(cnt) * sizeof(int32_t));
                f.close();
                std::error_code ec;
                std::filesystem::rename(p + ".tmp", p, ec);
            };

            // Spill the outgoing live session (>= 1024 tok) before resetting VRAM
            if (cached_tokens_.size() >= 1024 && cached_tokens_.size() == size_t(engine_.seq_len())) {
                int target_slot = -1;
                std::filesystem::file_time_type oldest_ts = std::filesystem::file_time_type::max();
                for (int i = 0; i < kDiskSlots; ++i) {
                    std::vector<int32_t> stoks;
                    if (read_tok_file(slot_tok(i), stoks) &&
                        stoks.size() <= cached_tokens_.size() &&
                        std::equal(stoks.begin(), stoks.end(), cached_tokens_.begin())) {
                        target_slot = i;
                        break;
                    }
                    std::error_code ec;
                    if (!std::filesystem::exists(slot_bin(i), ec)) {
                        target_slot = i;
                        break;
                    }
                    auto mt = std::filesystem::last_write_time(slot_bin(i), ec);
                    if (!ec && mt < oldest_ts) {
                        oldest_ts = mt;
                        target_slot = i;
                    }
                }
                if (target_slot < 0) target_slot = 0;
                if (engine_.save_session(slot_bin(target_slot), cached_tokens_, snap_tokens_)) {
                    write_tok_file(slot_tok(target_slot), cached_tokens_);
                }
            }

            // Look up the best matching disk slot whose saved tokens strictly prefix prompt_ids
            int hit_slot = -1;
            size_t hit_len = 511; // require >= 512 matching prefix tokens
            for (int i = 0; i < kDiskSlots; ++i) {
                std::vector<int32_t> stoks;
                if (read_tok_file(slot_tok(i), stoks) &&
                    stoks.size() > hit_len && N > stoks.size() &&
                    std::equal(stoks.begin(), stoks.end(), prompt_ids.begin())) {
                    hit_slot = i;
                    hit_len = stoks.size();
                }
            }
            if (hit_slot >= 0) {
                std::vector<int32_t> loaded_toks;
                std::vector<int32_t> loaded_snaps[Inkling2Engine::NUM_PREFIX_SNAPS];
                if (engine_.load_session(slot_bin(hit_slot), loaded_toks, loaded_snaps) &&
                    loaded_toks.size() == size_t(engine_.seq_len()) &&
                    N > loaded_toks.size() &&
                    std::equal(loaded_toks.begin(), loaded_toks.end(), prompt_ids.begin()))
                {
                    if (dspark_) dspark_->reset();
                    if (dflash2_) dflash2_->reset();
                    cached_tokens_ = std::move(loaded_toks);
                    for (int s = 0; s < Inkling2Engine::NUM_PREFIX_SNAPS; ++s) {
                        snap_tokens_[s] = std::move(loaded_snaps[s]);
                    }
                    const size_t hit = cached_tokens_.size();
                    std::printf("[Inkling2Session] Restored disk slot %d (%zu cached tokens)\n", hit_slot, hit);
                    run_suffix(hit);
                    return hit;
                }
            }
        }
    }

    // 3. Cache miss: full reset + optional system/tools boundary snapshot (slot 0)
    engine_.reset_cache();
    if (dspark_) dspark_->reset();
    if (dflash2_) dflash2_->reset();
    cached_tokens_.clear();
    for (int s = 0; s < Inkling2Engine::NUM_PREFIX_SNAPS; ++s) snap_tokens_[s].clear();

    size_t sys_toks = 0;
    if (allow_cache) {
        const size_t user_pos = prompt_text.find("<|message_user|>");
        if (user_pos != std::string::npos && user_pos > 32) {
            auto sys_ids = tok_.encode(prompt_text.substr(0, user_pos), true);
            if (sys_ids.size() >= 32 && sys_ids.size() < N &&
                std::equal(sys_ids.begin(), sys_ids.end(), prompt_ids.begin()))
            {
                sys_toks = sys_ids.size();
            }
        }
    }

    if (use_photon && N >= photon_thresh && N > sys_toks + kExactTail + 256) {
        const size_t prefix_len = (sys_toks > 0) ? sys_toks : 64;
        engine_.forward(prompt_ids.data(), int(prefix_len), nullptr);
        if (sys_toks > 0) {
            engine_.save_prefix_snapshot(0);
            snap_tokens_[0].assign(prompt_ids.begin(), prompt_ids.begin() + sys_toks);
        }
        run_suffix(prefix_len);
        return 0;
    }

    if (sys_toks > 0) {
        engine_.forward(prompt_ids.data(), int(sys_toks), nullptr);
        engine_.save_prefix_snapshot(0);
        snap_tokens_[0].assign(prompt_ids.begin(), prompt_ids.begin() + sys_toks);
        engine_.forward(prompt_ids.data() + sys_toks, int(N - sys_toks), logits_out);
    } else {
        engine_.forward(prompt_ids.data(), int(N), logits_out);
    }
    if (allow_cache && N > 64) {
        engine_.save_prefix_snapshot(1);
        snap_tokens_[1] = prompt_ids;
    }
    return 0;
}

void Inkling2HttpServer::update_cached_tokens(const std::vector<int32_t>& history) {
    const size_t n = std::min(history.size(), size_t(std::max(0, engine_.seq_len())));
    cached_tokens_.assign(history.begin(), history.begin() + n);
}

int32_t Inkling2HttpServer::sample_logits(
    const float* logits,
    int V,
    float temperature,
    float top_p,
    int top_k,
    uint64_t& rng_state) const
{
    if (temperature <= 1e-5f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int32_t i = 1; i < V; ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best = i;
            }
        }
        return best;
    }

    const int K = (top_k > 0 && top_k < V) ? top_k : std::min(V, 64);
    std::vector<int32_t> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    idx.resize(K);

    const float inv_t = 1.0f / temperature;
    const float max_l = logits[idx[0]] * inv_t;
    std::vector<float> probs(K);
    float sum = 0.0f;
    for (int i = 0; i < K; ++i) {
        probs[i] = std::exp(logits[idx[i]] * inv_t - max_l);
        sum += probs[i];
    }
    for (float& p : probs) p /= sum;

    int cut = K;
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        for (int i = 0; i < K; ++i) {
            cum += probs[i];
            if (cum >= top_p) {
                cut = i + 1;
                break;
            }
        }
    }

    float r = float(xorshift64(rng_state) & 0xFFFFFFu) / float(0x1000000u);
    float total_cut = 0.0f;
    for (int i = 0; i < cut; ++i) total_cut += probs[i];
    r *= total_cut;

    float cum = 0.0f;
    for (int i = 0; i < cut; ++i) {
        cum += probs[i];
        if (r <= cum) return idx[i];
    }
    return idx[cut - 1];
}

bool Inkling2HttpServer::verify_draft_token_stochastic(
    const float* logits,
    int V,
    int32_t draft_tok,
    float temperature,
    float top_p,
    int top_k,
    uint64_t& rng_state,
    int32_t& resample_tok,
    const int32_t* q_ids,
    const float* q_probs,
    int q_count) const
{
    const int K = (top_k > 0 && top_k < V) ? top_k : std::min(V, 64);
    std::vector<int32_t> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    idx.resize(K);

    const float inv_t = 1.0f / temperature;
    const float max_l = logits[idx[0]] * inv_t;
    std::vector<float> probs(K);
    float sum = 0.0f;
    for (int i = 0; i < K; ++i) {
        probs[i] = std::exp(logits[idx[i]] * inv_t - max_l);
        sum += probs[i];
    }
    for (float& p : probs) p /= sum;

    int cut = K;
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        for (int i = 0; i < K; ++i) {
            cum += probs[i];
            if (cum >= top_p) {
                cut = i + 1;
                break;
            }
        }
    }
    float total_cut = 0.0f;
    int draft_pos = -1;
    for (int i = 0; i < cut; ++i) {
        total_cut += probs[i];
        if (idx[i] == draft_tok) draft_pos = i;
    }
    const float inv_cut = (total_cut > 0.0f) ? (1.0f / total_cut) : 0.0f;
    const float p_draft = (draft_pos >= 0) ? (probs[draft_pos] * inv_cut) : 0.0f;

    if (q_ids != nullptr && q_probs != nullptr && q_count > 0) {
        // Exact lossless Leviathan speculative rejection sampling with drafter PDF q:
        // accept with probability min(1, p(d) / q(d)); on reject sample from norm(max(0, p - q)).
        float q_draft = 0.0f;
        for (int j = 0; j < q_count; ++j) {
            if (q_ids[j] == draft_tok) {
                q_draft = q_probs[j];
                break;
            }
        }
        const float acc_prob = (q_draft > 1e-12f) ? std::min(1.0f, p_draft / q_draft) : 0.0f;
        const float u = float(xorshift64(rng_state) & 0xFFFFFFu) / float(0x1000000u);
        if (u < acc_prob) {
            return true;
        }
        std::vector<float> res(cut, 0.0f);
        float res_sum = 0.0f;
        for (int i = 0; i < cut; ++i) {
            const float p_i = probs[i] * inv_cut;
            float q_i = 0.0f;
            const int32_t tok_i = idx[i];
            for (int j = 0; j < q_count; ++j) {
                if (q_ids[j] == tok_i) { q_i = q_probs[j]; break; }
            }
            const float diff = p_i - q_i;
            if (diff > 0.0f) {
                res[i] = diff;
                res_sum += diff;
            }
        }
        if (res_sum <= 1e-12f) {
            // Numerical fallback: sample directly from p
            float r = (float(xorshift64(rng_state) & 0xFFFFFFu) / float(0x1000000u)) * total_cut;
            float cum = 0.0f;
            for (int i = 0; i < cut; ++i) {
                cum += probs[i];
                if (r <= cum) { resample_tok = idx[i]; return false; }
            }
            resample_tok = idx[cut - 1];
            return false;
        }
        float r = (float(xorshift64(rng_state) & 0xFFFFFFu) / float(0x1000000u)) * res_sum;
        float cum = 0.0f;
        for (int i = 0; i < cut; ++i) {
            if (res[i] <= 0.0f) continue;
            cum += res[i];
            if (r <= cum) {
                resample_tok = idx[i];
                return false;
            }
        }
        for (int i = cut - 1; i >= 0; --i) {
            if (res[i] > 0.0f) { resample_tok = idx[i]; return false; }
        }
        resample_tok = idx[0];
        return false;
    }

    // Exact rejection sampling for deterministic drafter q(draft_tok) = 1:
    // accept with probability p_target(draft_tok); else resample from residual (p_target with draft_tok zeroed).
    const float u = float(xorshift64(rng_state) & 0xFFFFFFu) / float(0x1000000u);
    if (u < p_draft) {
        return true;
    }

    float rem_sum = 0.0f;
    for (int i = 0; i < cut; ++i) {
        if (i != draft_pos) rem_sum += probs[i];
    }
    if (rem_sum <= 1e-12f) {
        resample_tok = idx[0];
        return (resample_tok == draft_tok);
    }
    float r = (float(xorshift64(rng_state) & 0xFFFFFFu) / float(0x1000000u)) * rem_sum;
    float cum = 0.0f;
    for (int i = 0; i < cut; ++i) {
        if (i == draft_pos) continue;
        cum += probs[i];
        if (r <= cum) {
            resample_tok = idx[i];
            return false;
        }
    }
    resample_tok = idx[(cut - 1 == draft_pos && cut > 1) ? (cut - 2) : (cut - 1)];
    return false;
}

int Inkling2HttpServer::resolve_think_budget(
    int req_budget,
    const std::string& effort,
    int max_tokens,
    bool disable_thinking) const
{
    if (disable_thinking || effort == "none") return -1;
    int b = (req_budget >= 0) ? req_budget : cfg_.think_budget;
    if (b < 0 && cfg_.think_budget_from_effort) {
        if (effort == "minimal") b = 256;
        else if (effort == "low") b = 512;
        else if (effort == "medium") b = 1024;
        else if (effort == "high") b = 2048;
        else if (effort == "xhigh" || effort == "max") b = 4096;
    }
    if (b == 0) return std::max(64, max_tokens / 2);
    return b;
}

Inkling2GenResult Inkling2HttpServer::run_generation_loop(
    uint64_t rid,
    const std::vector<int32_t>& prompt_ids,
    const std::string& prompt_text,
    const Inkling2GenParams& params,
    uint64_t& rng,
    const std::function<bool(int32_t)>& on_token,
    bool is_anthropic,
    bool is_stream)
{
    const bool can_batch = (scheduler_ != nullptr) &&
                           (engine_.max_batch_slots() > 1) &&
                           (params.think_budget < 0) &&
                           params.forced_after_think.empty() &&
                           (static_cast<int>(prompt_ids.size()) + params.max_tokens + 16 <= engine_.slot_kv_cap());

    std::unique_lock<std::mutex> lk(gen_mtx_, std::defer_lock);
    bool use_batch_direct = false;
    if (can_batch) {
        if (!scheduler_->has_work() && lk.try_lock()) {
            use_batch_direct = false; // lone request on slot 0 -> full D-Spark + mid-flight handoff
        } else {
            use_batch_direct = true;  // concurrent request -> submit directly to BatchScheduler!
        }
    } else {
        if (scheduler_) {
            exclusive_waiters_.fetch_add(1, std::memory_order_acq_rel);
            scheduler_->wait_until_idle();
            lk.lock();
            exclusive_waiters_.fetch_sub(1, std::memory_order_acq_rel);
        } else {
            lk.lock();
        }
    }

    if (use_batch_direct) {
        Inkling2GenResult res;
        const auto t0 = std::chrono::steady_clock::now();
        const int max_tokens = std::max(1, std::min(params.max_tokens, engine_.slot_kv_cap() - int(prompt_ids.size()) - 1));
        res.gen_ids.reserve(size_t(max_tokens));

        auto job = std::make_shared<Ink2BatchJob>();
        job->prompt_ids  = prompt_ids;
        job->temperature = params.temperature;
        job->top_p       = params.top_p;
        job->top_k       = params.top_k;
        job->max_tokens  = max_tokens;
        job->rng         = xorshift64(rng);
        scheduler_->submit(job);

        bool in_thinking = false;
        std::string text_tail;
        size_t max_stop_len = 0;
        for (const auto& s : params.stop_sequences) max_stop_len = std::max(max_stop_len, s.size());

        auto t_prefill = t0;
        bool got_first = false;
        int32_t tok_id = 0;
        while (job->pop_next(tok_id)) {
            if (!got_first) {
                t_prefill = std::chrono::steady_clock::now();
                got_first = true;
            }
            if (tok_.is_stop_token(tok_id)) {
                res.finish_reason = "stop";
                job->cancel.store(true, std::memory_order_release);
                scheduler_->wake();
                break;
            }
            res.gen_ids.push_back(tok_id);
            telemetry_.add_output_tokens(1);
            if (tok_id == tok_think_) in_thinking = true;
            else if (tok_id == tok_end_msg_ || tok_id == tok_text_ || tok_id == tok_tool_) in_thinking = false;

            bool hit_stop_seq = false;
            if (!params.stop_sequences.empty() && !in_thinking &&
                tok_id != tok_think_ && tok_id != tok_text_ && tok_id != tok_tool_ && tok_id != tok_end_msg_ && tok_id != tok_model_) {
                std::string piece = tok_.decode_one(tok_id, true);
                if (!piece.empty()) {
                    text_tail += piece;
                    if (text_tail.size() > max_stop_len + 64) {
                        text_tail.erase(0, text_tail.size() - (max_stop_len + 64));
                    }
                    for (const auto& stop : params.stop_sequences) {
                        if (text_tail.size() >= stop.size() &&
                            text_tail.compare(text_tail.size() - stop.size(), stop.size(), stop) == 0) {
                            res.finish_reason = "stop";
                            res.matched_stop_sequence = stop;
                            hit_stop_seq = true;
                            break;
                        }
                    }
                }
            }
            if (stop_requested_.load(std::memory_order_relaxed) || (on_token && !on_token(tok_id))) {
                res.aborted = true;
                job->cancel.store(true, std::memory_order_release);
                scheduler_->wake();
                break;
            }
            if (hit_stop_seq || int(res.gen_ids.size()) >= max_tokens) {
                job->cancel.store(true, std::memory_order_release);
                scheduler_->wake();
                break;
            }
        }

        const auto t_end = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> jlk(job->mtx);
            res.batch_steps = job->batch_steps;
            res.prefill_ms = job->prefill_ms > 0.0
                ? job->prefill_ms
                : std::chrono::duration<double, std::milli>(t_prefill - t0).count();
        }
        res.decode_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
        total_prompt_tokens_.fetch_add(prompt_ids.size(), std::memory_order_relaxed);
        total_gen_tokens_.fetch_add(res.gen_ids.size(), std::memory_order_relaxed);
        total_prefill_us_.fetch_add(static_cast<uint64_t>(res.prefill_ms * 1000.0), std::memory_order_relaxed);
        if (res.gen_ids.size() > 1) {
            total_decode_us_.fetch_add(static_cast<uint64_t>(res.decode_ms * 1000.0), std::memory_order_relaxed);
            total_decode_tokens_.fetch_add(res.gen_ids.size() - 1, std::memory_order_relaxed);
        }
        {
            LiveTelemetry::RequestRecord rec;
            rec.id = rid;
            rec.api = is_anthropic ? "anthropic" : "openai";
            rec.in_tokens = prompt_ids.size();
            rec.out_tokens = res.gen_ids.size();
            rec.prefill_ms = res.prefill_ms;
            rec.decode_ms = res.decode_ms;
            rec.finish_reason = res.aborted ? "aborted" : res.finish_reason;
            rec.stream = is_stream;
            telemetry_.record_history(std::move(rec));
        }
        const double dec_tps = (res.decode_ms > 0.0 && res.gen_ids.size() > 1)
            ? (1000.0 * double(res.gen_ids.size() - 1) / res.decode_ms) : 0.0;
        std::printf("[Inkling2 Req #%llu] in=%zu(hit=0) out=%zu%s | prefill=%.1fms | dec=%.2f tok/s | spec=0 bat=%d\n",
                    static_cast<unsigned long long>(rid), prompt_ids.size(), res.gen_ids.size(),
                    res.aborted ? "(aborted)" : "", res.prefill_ms, dec_tps, res.batch_steps);
        std::fflush(stdout);
        return res;
    }

    bool handed_off_to_batch = false;
    busy_.store(true, std::memory_order_relaxed);
    LiveTelemetry::ActiveGuard tguard(telemetry_);
    struct BusyReset {
        std::atomic<bool>& b;
        const bool& handed_off;
        ~BusyReset() {
            if (!handed_off) b.store(false, std::memory_order_relaxed);
        }
    } busy_reset{busy_, handed_off_to_batch};
    telemetry_.begin_prefill(rid, is_anthropic, prompt_ids.size());
    Inkling2GenResult res;
    const auto t0 = std::chrono::steady_clock::now();
    const int V = engine_.vocab_size();
    std::vector<float> logits(V);
    res.prefix_hit = prefill_with_prefix_cache(prompt_ids, prompt_text, logits.data());
    const auto t_prefill = std::chrono::steady_clock::now();
    telemetry_.mark_prefill_done(res.prefix_hit, 0);

    const int remaining_ctx = std::max(0, engine_.max_seq_len() - engine_.seq_len() - 1);
    const int max_tokens = std::min(std::max(1, params.max_tokens), remaining_ctx);
    res.gen_ids.reserve(size_t(max_tokens));
    std::vector<int32_t> history = prompt_ids;
    history.reserve(prompt_ids.size() + size_t(max_tokens));

    const bool has_dflash2 = (dflash2_ != nullptr && dflash2_->is_ready());
    const bool has_dspark  = (dspark_ != nullptr && dspark_->is_ready());
    const bool use_spec = (has_dflash2 || has_dspark || cfg_.ngram_draft);
    const bool is_greedy = (params.temperature <= 1e-5f);
    std::vector<float> verify_logits;
    if (use_spec) verify_logits.resize(size_t(Inkling2Engine::MAX_VERIFY_K) * V);
    DSparkDrafter::StochasticOut dspark_stoch{};
    int dspark_cooldown = 0;
    int dspark_low_streak = 0;
    float dspark_ema_acc = 3.2f;

    bool in_thinking = false;
    bool think_closed_by_budget = false;
    bool forced_tool_injected = params.start_in_tool;
    int thinking_tokens = 0;
    std::string text_tail;
    size_t max_stop_len = 0;
    for (const auto& s : params.stop_sequences) max_stop_len = std::max(max_stop_len, s.size());

    auto emit_one = [&](int32_t t, bool& hit_stop_seq) -> bool {
        res.gen_ids.push_back(t);
        history.push_back(t);
        telemetry_.add_output_tokens(1);
        bool was_thinking = in_thinking;
        if (t == tok_think_) {
            in_thinking = true;
        } else if (t == tok_end_msg_ || t == tok_text_ || t == tok_tool_) {
            in_thinking = false;
        } else if (in_thinking) {
            ++thinking_tokens;
        }
        (void)was_thinking;
        if (!params.stop_sequences.empty() && !in_thinking &&
            t != tok_think_ && t != tok_text_ && t != tok_tool_ && t != tok_end_msg_ && t != tok_model_)
        {
            std::string piece = tok_.decode_one(t, true);
            if (!piece.empty()) {
                text_tail += piece;
                if (text_tail.size() > max_stop_len + 64) {
                    text_tail.erase(0, text_tail.size() - (max_stop_len + 64));
                }
                for (const auto& stop : params.stop_sequences) {
                    if (text_tail.size() >= stop.size() &&
                        text_tail.compare(text_tail.size() - stop.size(), stop.size(), stop) == 0)
                    {
                        res.finish_reason = "stop";
                        res.matched_stop_sequence = stop;
                        hit_stop_seq = true;
                        break;
                    }
                }
            }
        }
        if (stop_requested_.load(std::memory_order_relaxed)) {
            res.aborted = true;
            return false;
        }
        if (on_token && !on_token(t)) {
            res.aborted = true;
            return false;
        }
        return true;
    };

    auto inject_sequence = [&](const std::vector<int32_t>& seq, int32_t& next_tok) -> bool {
        if (seq.empty()) return true;
        engine_.forward(seq.data(), int(seq.size()), logits.data());
        bool dummy_stop = false;
        for (int32_t ft : seq) {
            if (!emit_one(ft, dummy_stop)) return false;
        }
        next_tok = sample_logits(logits.data(), V, params.temperature, params.top_p, params.top_k, rng);
        return true;
    };

    auto force_close_thinking_if_needed = [&](int32_t& next_tok) -> bool {
        if (params.think_budget <= 0 || !in_thinking || think_closed_by_budget ||
            thinking_tokens < params.think_budget || forced_close_think_.empty()) {
            return true;
        }
        think_closed_by_budget = true;
        in_thinking = false;
        if (!params.forced_after_think.empty() && !forced_tool_injected) {
            forced_tool_injected = true;
            std::vector<int32_t> seq;
            if (tok_end_msg_ >= 0) seq.push_back(tok_end_msg_);
            seq.insert(seq.end(), params.forced_after_think.begin(), params.forced_after_think.end());
            return inject_sequence(seq, next_tok);
        }
        return inject_sequence(forced_close_think_, next_tok);
    };

    int32_t pending_tok = sample_logits(logits.data(), V, params.temperature, params.top_p, params.top_k, rng);
    while (int(res.gen_ids.size()) < max_tokens) {
        if (tok_.is_stop_token(pending_tok)) {
            res.finish_reason = "stop";
            break;
        }
        const bool closing_think_naturally = (in_thinking && pending_tok == tok_end_msg_ &&
                                              !params.forced_after_think.empty() && !forced_tool_injected);
        bool hit_stop_seq = false;
        if (!emit_one(pending_tok, hit_stop_seq)) break;
        if (hit_stop_seq) break;
        if (int(res.gen_ids.size()) >= max_tokens) break;

        // Dynamic mid-flight handoff: if another concurrent request arrived while we hold slot 0,
        // seamlessly hand off live slot 0 to BatchScheduler so all active requests batch together!
        if (can_batch && scheduler_->has_pending() &&
            exclusive_waiters_.load(std::memory_order_acquire) == 0 &&
            engine_.seq_len() + (max_tokens - int(res.gen_ids.size())) + 8 <= engine_.slot_kv_cap()) {
            auto job = std::make_shared<Ink2BatchJob>();
            job->adopted_slot0       = true;
            job->adopted_pending_tok = pending_tok;
            job->temperature         = params.temperature;
            job->top_p               = params.top_p;
            job->top_k               = params.top_k;
            job->max_tokens          = max_tokens - int(res.gen_ids.size());
            job->rng                 = xorshift64(rng);

            scheduler_->submit_adopted_slot0(job);
            handed_off_to_batch = true;
            lk.unlock();

            int32_t btok = 0;
            while (job->pop_next(btok)) {
                if (tok_.is_stop_token(btok)) {
                    res.finish_reason = "stop";
                    job->cancel.store(true, std::memory_order_release);
                    scheduler_->wake();
                    break;
                }
                bool bstop = false;
                if (!emit_one(btok, bstop) || bstop || int(res.gen_ids.size()) >= max_tokens) {
                    job->cancel.store(true, std::memory_order_release);
                    scheduler_->wake();
                    break;
                }
            }
            {
                std::lock_guard<std::mutex> jlk(job->mtx);
                res.batch_steps = job->batch_steps;
            }
            break;
        }

        if (closing_think_naturally) {
            forced_tool_injected = true;
            engine_.forward(&pending_tok, 1, logits.data());
            if (!inject_sequence(params.forced_after_think, pending_tok)) break;
            continue;
        }

        if (params.think_budget > 0 && in_thinking && !think_closed_by_budget &&
            thinking_tokens >= params.think_budget && !forced_close_think_.empty())
        {
            engine_.forward(&pending_tok, 1, logits.data());
            if (!force_close_thinking_if_needed(pending_tok)) break;
            continue;
        }

        int32_t draft[Inkling2Engine::MAX_VERIFY_K];
        int n_draft = 0;
        int branch_b_idx = 0;
        int branch_b_fork = 0;
        int32_t branch_b_tok = -1;
        bool dspark_used = false;
        bool dspark_used_stoch = false;
        const bool dec_prof = (std::getenv("NEFON_INK2_DEC_PROF") != nullptr && res.spec_steps < 5);
        const auto td0 = dec_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (use_spec) {
            int max_d = std::min(7, max_tokens - int(res.gen_ids.size()));
            if (params.think_budget > 0 && in_thinking && !think_closed_by_budget) {
                max_d = std::min(max_d, std::max(0, params.think_budget - thinking_tokens));
            }
            if (has_dflash2 && max_d >= 2) {
                // Fast zero-cost prompt/history n-gram check first: when >= 4 exact tokens match
                // (e.g. code edits, JSON keys, needle recall), skip the neural draft pass entirely.
                int ng = cfg_.ngram_draft ? draft_ngram_tokens(history, max_d, draft + 1) : 0;
                if (ng >= 4) {
                    n_draft = ng;
                } else {
                    int32_t d7[7];
                    float c7[7];
                    int nd = dflash2_->draft_block8(pending_tok, engine_.seq_len(), d7, c7);
                    int adapt = choose_adaptive_draft_len(c7, std::min(nd, max_d), is_igpu_);
                    if (adapt >= 2) {
                        n_draft = adapt;
                        for (int k = 0; k < n_draft; ++k) draft[1 + k] = d7[k];
                    } else if (ng >= 2) {
                        n_draft = ng;
                    }
                }
            } else if (has_dspark && max_d >= 2) {
                // Fast zero-cost n-gram check first (exact matches bypass neural drafter completely).
                int ng = cfg_.ngram_draft ? draft_ngram_tokens(history, max_d, draft + 1) : 0;
                if (ng >= 4) {
                    n_draft = ng;
                    dspark_cooldown = 0;
                    dspark_low_streak = 0;
                } else if (params.temperature > 0.35f && std::getenv("NEFON_DSPARK_STOCH_ALL") == nullptr) {
                    // High-temperature creative spans have < 2.0 expected acceptance on 3-layer D-Spark;
                    // use zero-cost n-gram drafting so M=1 throughput never regresses.
                    if (ng >= 3) n_draft = ng;
                } else if (dspark_cooldown > 0) {
                    --dspark_cooldown;
                    if (ng >= 3) n_draft = ng;
                } else {
                    int32_t d7[7];
                    float c7[7];
                    const bool use_stoch_q = (!is_greedy);
                    const uint32_t dseed = use_stoch_q ? static_cast<uint32_t>(xorshift64(rng)) : 0u;
                    int nd = dspark_->draft_block8(
                        pending_tok, engine_.seq_len(), d7, c7,
                        use_stoch_q ? params.temperature : 0.0f,
                        dseed,
                        use_stoch_q ? &dspark_stoch : nullptr);
                    int adapt = use_stoch_q
                        ? std::min(std::min(nd, max_d), (params.temperature > 0.5f ? 5 : 7))
                        : choose_adaptive_draft_len(c7, std::min(nd, max_d), is_igpu_, true);
                    if (adapt >= 2) {
                        n_draft = adapt;
                        dspark_used = true;
                        dspark_used_stoch = use_stoch_q;
                        for (int k = 0; k < n_draft; ++k) draft[1 + k] = d7[k];
                        // Optimal-fork 1-token Branch B inside ONE 16x16x16 BF16 WMMA tile (K <= 9):
                        static const bool ink2_tree_en = []() {
                            const char* s = std::getenv("NEFON_INK2_TREE");
                            if (s) return std::atoi(s) != 0;
                            return (Inkling2Engine::MAX_VERIFY_K >= 9);
                        }();
                        if (ink2_tree_en && (1 + n_draft) < Inkling2Engine::MAX_VERIFY_K &&
                            engine_.kvarn_mode() == kvarn::KVarNMode::OFF &&
                            engine_.seq_len() + 2 + n_draft <= engine_.max_seq_len()) {
                            float reach = 1.0f;
                            float exp_a = 1.0f;
                            for (int f = 0; f < n_draft; ++f) {
                                reach *= std::max(0.0f, std::min(1.0f, c7[f]));
                                exp_a += reach;
                            }
                            reach = 1.0f;
                            float best_gain = 0.0f;
                            int best_f = -1;
                            int32_t best_alt = -1;
                            const int f_lim = std::min(n_draft, 4);
                            for (int f = 0; f < f_lim; ++f) {
                                const int32_t alt = dspark_->last_alt_tok(f);
                                const float p2 = dspark_->last_alt_conf(f);
                                const float gain = reach * p2;
                                if (alt >= 0 && alt != d7[f] && gain > best_gain) {
                                    best_gain = gain;
                                    best_f = f;
                                    best_alt = alt;
                                }
                                reach *= std::max(0.0f, std::min(1.0f, c7[f]));
                            }
                            // Only attach Branch B when marginal expected tok/s strictly beats Branch A alone
                            const float cost_a = (is_igpu_ ? 2.00f : 1.72f) + (is_igpu_ ? 0.14f : 0.055f) * float(n_draft);
                            const float extra_b = (1 + n_draft == 8) ? 0.22f : 0.11f;
                            if (best_f >= 0 && (exp_a + best_gain) / (cost_a + extra_b) > exp_a / cost_a) {
                                branch_b_idx = 1 + n_draft;
                                branch_b_fork = best_f;
                                branch_b_tok = best_alt;
                                draft[branch_b_idx] = best_alt;
                            }
                        }
                    } else {
                        ++dspark_low_streak;
                        dspark_cooldown = std::min(4, dspark_low_streak);
                        if (ng >= 3) n_draft = ng;
                    }
                }
            } else if (cfg_.ngram_draft && max_d >= 2) {
                n_draft = draft_ngram_tokens(history, max_d, draft + 1);
            }
        }
        const auto td1 = dec_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        if (n_draft >= 2) {
            draft[0] = pending_tok;
            const int branch_a_k = 1 + n_draft;
            const int K = (branch_b_idx > 0) ? (branch_b_idx + 1) : branch_a_k;
            const int branch_b_spec = (branch_b_idx > 0) ? (branch_b_idx | (branch_b_fork << 8)) : 0;
            int accepted_drafts = 0;
            int32_t bonus_tok = 0;
            std::chrono::steady_clock::time_point td2{};
            if (is_greedy) {
                int32_t argmax_ids[Inkling2Engine::MAX_VERIFY_K];
                engine_.forward_verify_argmax(draft, K, argmax_ids, branch_b_spec);
                td2 = dec_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                for (int i = 0; i < branch_a_k; ++i) {
                    if (i < n_draft) {
                        if (argmax_ids[i] == draft[i + 1]) {
                            accepted_drafts++;
                        } else {
                            bonus_tok = argmax_ids[i];
                            break;
                        }
                    } else {
                        bonus_tok = argmax_ids[i];
                    }
                }
                if (branch_b_idx > 0 && accepted_drafts == branch_b_fork && bonus_tok == branch_b_tok) {
                    engine_.compact_verify_branch_b(branch_b_idx, branch_b_fork);
                    draft[1 + branch_b_fork] = branch_b_tok;
                    accepted_drafts = branch_b_fork + 1;
                    bonus_tok = argmax_ids[branch_b_idx];
                }
            } else {
                engine_.forward_verify(draft, K, verify_logits.data(), branch_b_spec);
                td2 = dec_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                for (int i = 0; i < branch_a_k; ++i) {
                    const float* row = verify_logits.data() + (size_t)i * V;
                    if (i < n_draft) {
                        int32_t resampled = 0;
                        const int32_t* qi = dspark_used_stoch ? dspark_stoch.cand_ids[i] : nullptr;
                        const float*   qp = dspark_used_stoch ? dspark_stoch.cand_probs[i] : nullptr;
                        const int      qc = dspark_used_stoch ? 256 : 0;
                        if (verify_draft_token_stochastic(row, V, draft[i + 1], params.temperature, params.top_p, params.top_k, rng, resampled, qi, qp, qc)) {
                            accepted_drafts++;
                        } else {
                            bonus_tok = resampled;
                            break;
                        }
                    } else {
                        bonus_tok = sample_logits(row, V, params.temperature, params.top_p, params.top_k, rng);
                    }
                }
                if (branch_b_idx > 0 && accepted_drafts == branch_b_fork && bonus_tok == branch_b_tok) {
                    engine_.compact_verify_branch_b(branch_b_idx, branch_b_fork);
                    draft[1 + branch_b_fork] = branch_b_tok;
                    accepted_drafts = branch_b_fork + 1;
                    const float* brow = verify_logits.data() + (size_t)branch_b_idx * V;
                    bonus_tok = sample_logits(brow, V, params.temperature, params.top_p, params.top_k, rng);
                }
            }
            engine_.commit_verify(1 + accepted_drafts);
            const auto td3 = dec_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            if (dec_prof) {
                double d_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
                double v_ms = std::chrono::duration<double, std::milli>(td2 - td1).count();
                double c_ms = std::chrono::duration<double, std::milli>(td3 - td2).count();
                std::printf("[INK2 DEC_PROF step=%d pos=%d K=%d acc=%d] draft=%.1fms verify=%.1fms commit=%.1fms total=%.1fms\n",
                            res.spec_steps, engine_.seq_len(), K, 1 + accepted_drafts, d_ms, v_ms, c_ms, d_ms + v_ms + c_ms);
                std::fflush(stdout);
            }
            res.spec_steps++;
            res.spec_accepted_total += 1 + accepted_drafts;
            if (dspark_used) {
                const float acc_f = float(1 + accepted_drafts);
                dspark_ema_acc = 0.75f * dspark_ema_acc + 0.25f * acc_f;
                if (1 + accepted_drafts >= 3) {
                    dspark_low_streak = 0;
                    dspark_cooldown = 0;
                    if (dspark_ema_acc < 2.8f) dspark_ema_acc = 2.8f;
                } else {
                    ++dspark_low_streak;
                    if (dspark_ema_acc < 2.25f) {
                        dspark_cooldown = 12; // high-entropy span: probe sparingly to preserve M=1 speed
                    } else if (dspark_low_streak >= 2) {
                        dspark_cooldown = std::min(4, dspark_low_streak);
                    }
                }
            }

            bool stop_now = false;
            bool need_forced_tool = false;
            for (int a = 0; a < accepted_drafts && int(res.gen_ids.size()) < max_tokens; ++a) {
                int32_t t = draft[1 + a];
                if (tok_.is_stop_token(t)) {
                    res.finish_reason = "stop";
                    stop_now = true;
                    break;
                }
                const bool closing_think = (in_thinking && t == tok_end_msg_ &&
                                            !params.forced_after_think.empty() && !forced_tool_injected);
                bool hit_ss = false;
                if (!emit_one(t, hit_ss) || hit_ss) {
                    stop_now = true;
                    break;
                }
                if (closing_think) {
                    need_forced_tool = true;
                    break;
                }
            }
            if (stop_now) break;
            if (need_forced_tool) {
                forced_tool_injected = true;
                if (!inject_sequence(params.forced_after_think, pending_tok)) break;
                continue;
            }
            pending_tok = bonus_tok;
            if (!force_close_thinking_if_needed(pending_tok)) break;
        } else {
            if (is_greedy) {
                pending_tok = engine_.forward_greedy(&pending_tok, 1);
            } else {
                engine_.forward(&pending_tok, 1, logits.data());
                pending_tok = sample_logits(logits.data(), V, params.temperature, params.top_p, params.top_k, rng);
            }
            if (!force_close_thinking_if_needed(pending_tok)) break;
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    if (!handed_off_to_batch) {
        update_cached_tokens(history);
        if (lk.owns_lock()) lk.unlock();
        if (scheduler_) scheduler_->wake();
    }
    total_prompt_tokens_.fetch_add(prompt_ids.size(), std::memory_order_relaxed);
    total_prefix_hit_tokens_.fetch_add(res.prefix_hit, std::memory_order_relaxed);
    total_gen_tokens_.fetch_add(res.gen_ids.size(), std::memory_order_relaxed);
    total_spec_steps_.fetch_add(uint64_t(res.spec_steps), std::memory_order_relaxed);
    total_spec_accepted_.fetch_add(uint64_t(res.spec_accepted_total), std::memory_order_relaxed);
    res.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t0).count();
    res.decode_ms  = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
    total_prefill_us_.fetch_add(static_cast<uint64_t>(res.prefill_ms * 1000.0), std::memory_order_relaxed);
    if (res.gen_ids.size() > 1) {
        total_decode_us_.fetch_add(static_cast<uint64_t>(res.decode_ms * 1000.0), std::memory_order_relaxed);
        total_decode_tokens_.fetch_add(res.gen_ids.size() - 1, std::memory_order_relaxed);
    }
    {
        LiveTelemetry::RequestRecord rec;
        rec.id = rid;
        rec.api = is_anthropic ? "anthropic" : "openai";
        rec.in_tokens = prompt_ids.size();
        rec.prefix_hit = res.prefix_hit;
        rec.out_tokens = res.gen_ids.size();
        rec.prefill_ms = res.prefill_ms;
        rec.decode_ms = res.decode_ms;
        rec.spec_steps = res.spec_steps;
        rec.spec_accepted = res.spec_accepted_total;
        rec.finish_reason = res.aborted ? "aborted" : res.finish_reason;
        rec.stream = is_stream;
        telemetry_.record_history(std::move(rec));
    }
    const double dec_tps = (res.decode_ms > 0.0 && !res.gen_ids.empty()) ? (1000.0 * double(res.gen_ids.size()) / res.decode_ms) : 0.0;
    const double avg_acc = (res.spec_steps > 0) ? (double(res.spec_accepted_total) / double(res.spec_steps)) : 1.0;

    std::printf("[Inkling2 Req #%llu] in=%zu(hit=%zu) out=%zu%s | prefill=%.1fms | dec=%.2f tok/s | spec=%d bat=%d acc=%.2f\n",
                static_cast<unsigned long long>(rid), prompt_ids.size(), res.prefix_hit, res.gen_ids.size(),
                res.aborted ? "(aborted)" : "", res.prefill_ms, dec_tps, res.spec_steps, res.batch_steps, avg_acc);
    std::fflush(stdout);
    return res;
}

void Inkling2HttpServer::run() {
    httplib::Server svr;
    svr_ptr_ = &svr;
    svr.set_read_timeout(600, 0);
    svr.set_write_timeout(600, 0);
    svr.set_keep_alive_timeout(5);

    if (engine_.max_batch_slots() > 1) {
        scheduler_ = std::make_unique<BatchScheduler>(*this);
        scheduler_->start();
    }
    struct Ink2SchedStopGuard {
        std::unique_ptr<BatchScheduler>& s;
        ~Ink2SchedStopGuard() { if (s) { s->stop_and_join(); s.reset(); } }
    } sched_stop_guard{scheduler_};

    auto kv_mode_name = [this]() -> const char* {
        if (engine_.kvarn_mode() == kvarn::KVarNMode::K4V4) return "kvarn-k4v4";
        if (engine_.kvarn_mode() == kvarn::KVarNMode::K4V2) return "kvarn-k4v2";
        return engine_.int8_global_kv() ? "int8" : "bf16";
    };

    auto serve_web_ui = [](const httplib::Request&, httplib::Response& res) {
        const auto html = web_ui_html();
        res.set_content(html.data(), html.size(), "text/html; charset=utf-8");
    };
    svr.Get("/", serve_web_ui);
    svr.Get("/ui", serve_web_ui);
    web_tools::register_web_tool_routes(svr, cfg_.web_fetch_enabled, cfg_.web_search_enabled);

    svr.Get("/api/stats", [this, kv_mode_name](const httplib::Request&, httplib::Response& res) {
        (void)cudaSetDevice(cfg_.device_id);
        size_t free_b = 0, tot_b = 0;
        (void)cudaMemGetInfo(&free_b, &tot_b);
        const char* drafter = (dflash2_ && dflash2_->is_ready()) ? "dflash2"
                            : ((dspark_ && dspark_->is_ready()) ? "dspark"
                            : (cfg_.ngram_draft ? "ngram" : "none"));
        const bool photon_on = (std::getenv("NEFON_INK2_PHOTON") != nullptr);
        const uint64_t reqs = req_count_.load(std::memory_order_relaxed);
        nlohmann::json j = {
            {"engine", "inkling2"},
            {"version", NEFON_VERSION},
#if defined(NEFON_USE_HIP)
            {"backend", "hip"},
#else
            {"backend", "cuda"},
#endif
            {"model_id", cfg_.model_id},
            {"kv_cache", kv_mode_name()},
            {"max_batch_slots", engine_.max_batch_slots()},
            {"drafter", drafter},
            {"photon_enabled", photon_on},
            {"web_fetch_enabled", cfg_.web_fetch_enabled},
            {"web_search_enabled", cfg_.web_search_enabled},
            {"busy", busy_.load(std::memory_order_relaxed)},
            {"uptime_s", telemetry_.uptime_seconds()},
            {"vram", {
                {"used_mib", std::round((tot_b - free_b) / 104857.6) / 10.0},
                {"total_mib", std::round(tot_b / 104857.6) / 10.0},
                {"arena_mib", std::round(engine_.arena().used() / 104857.6) / 10.0},
                {"weights_mib", 0.0}
            }},
            {"context", {
                {"seq_len", engine_.seq_len()},
                {"max_context", engine_.max_seq_len()}
            }},
            {"prefix_ring", {
                {"enabled", false}
            }},
            {"totals", {
                {"requests", reqs},
                {"completed", reqs},
                {"errors", total_errors_.load(std::memory_order_relaxed)},
                {"cancelled", 0},
                {"prompt_tokens", total_prompt_tokens_.load(std::memory_order_relaxed)},
                {"prefix_hit_tokens", total_prefix_hit_tokens_.load(std::memory_order_relaxed)},
                {"output_tokens", total_gen_tokens_.load(std::memory_order_relaxed)},
                {"reasoning_tokens", 0},
                {"prefill_s", total_prefill_us_.load(std::memory_order_relaxed) / 1e6},
                {"decode_s", total_decode_us_.load(std::memory_order_relaxed) / 1e6},
                {"decode_tokens", total_decode_tokens_.load(std::memory_order_relaxed)},
                {"spec_steps", total_spec_steps_.load(std::memory_order_relaxed)},
                {"spec_accepted", total_spec_accepted_.load(std::memory_order_relaxed)}
            }},
            {"active", telemetry_.active_json()},
            {"recent", telemetry_.recent_json()}
        };
        res.set_content(j.dump(), "application/json");
    });

    svr.Get("/health", [this, kv_mode_name](const httplib::Request&, httplib::Response& res) {
        const char* drafter = (dflash2_ && dflash2_->is_ready()) ? "dflash2"
                            : ((dspark_ && dspark_->is_ready()) ? "dspark"
                            : (cfg_.ngram_draft ? "ngram" : "none"));
        const bool photon_on = (std::getenv("NEFON_INK2_PHOTON") != nullptr);
        nlohmann::json body = {
            {"status", "ok"},
            {"arch", "inkling2_loop"},
            {"model", cfg_.model_id},
            {"max_seq_len", engine_.max_seq_len()},
            {"global_kv", kv_mode_name()},
            {"drafter", drafter},
            {"photon_enabled", photon_on},
            {"arena_used_bytes", engine_.arena().used()},
            {"arena_capacity_bytes", engine_.arena().capacity()},
            {"requests_total", req_count_.load(std::memory_order_relaxed)},
            {"features", nlohmann::json::array({
                "openai_chat", "anthropic_messages", "count_tokens",
                "sse_streaming", "tool_choice", "stop_sequences",
                "think_budget", "prefix_cache", "stochastic_spec"
            })}
        };
        res.set_content(body.dump(), "application/json");
    });

    svr.Get("/metrics", [this](const httplib::Request&, httplib::Response& res) {
        const uint64_t reqs   = req_count_.load(std::memory_order_relaxed);
        const uint64_t pt     = total_prompt_tokens_.load(std::memory_order_relaxed);
        const uint64_t hit    = total_prefix_hit_tokens_.load(std::memory_order_relaxed);
        const uint64_t gt     = total_gen_tokens_.load(std::memory_order_relaxed);
        const uint64_t ss     = total_spec_steps_.load(std::memory_order_relaxed);
        const uint64_t sa     = total_spec_accepted_.load(std::memory_order_relaxed);
        char buf[1024];
        int n = std::snprintf(
            buf, sizeof(buf),
            "# TYPE nefon_requests_total counter\n"
            "nefon_requests_total %llu\n"
            "# TYPE nefon_prompt_tokens_total counter\n"
            "nefon_prompt_tokens_total %llu\n"
            "# TYPE nefon_prefix_hit_tokens_total counter\n"
            "nefon_prefix_hit_tokens_total %llu\n"
            "# TYPE nefon_generated_tokens_total counter\n"
            "nefon_generated_tokens_total %llu\n"
            "# TYPE nefon_spec_steps_total counter\n"
            "nefon_spec_steps_total %llu\n"
            "# TYPE nefon_spec_accepted_total counter\n"
            "nefon_spec_accepted_total %llu\n"
            "# TYPE nefon_arena_used_bytes gauge\n"
            "nefon_arena_used_bytes %zu\n"
            "# TYPE nefon_arena_capacity_bytes gauge\n"
            "nefon_arena_capacity_bytes %zu\n",
            static_cast<unsigned long long>(reqs),
            static_cast<unsigned long long>(pt),
            static_cast<unsigned long long>(hit),
            static_cast<unsigned long long>(gt),
            static_cast<unsigned long long>(ss),
            static_cast<unsigned long long>(sa),
            engine_.arena().used(),
            engine_.arena().capacity());
        res.set_content(std::string(buf, size_t(std::max(0, n))), "text/plain; version=0.0.4");
    });

    svr.Get("/v1/models", [this](const httplib::Request&, httplib::Response& res) {
        nlohmann::json body = {
            {"object", "list"},
            {"data", {{
                {"id", cfg_.model_id},
                {"object", "model"},
                {"owned_by", "nefon-inkling2"}
            }}}
        };
        res.set_content(body.dump(), "application/json");
    });

    svr.Post("/v1/chat/completions", [this](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(nlohmann::json({{"error", e.what()}}).dump(), "application/json");
            return;
        }

        const auto messages = body.contains("messages") ? body["messages"] : nlohmann::json::array();
        nlohmann::json tools = body.contains("tools") ? body["tools"] : nlohmann::json();
        const Inkling2ToolChoice tc = parse_inkling2_tool_choice(body, /*is_anthropic=*/false);
        if (tc.kind == Inkling2ToolChoice::Kind::None) {
            tools = nlohmann::json();
        }
        const bool disable_thinking =
            body.contains("enable_thinking") && body["enable_thinking"].is_boolean() &&
            !body["enable_thinking"].get<bool>();
        std::string effort = body.value("reasoning_effort", disable_thinking ? "none" : "high");

        Inkling2GenParams params;
        params.temperature = body.value("temperature", 0.0f);
        params.top_p = body.value("top_p", 0.95f);
        params.top_k = body.value("top_k", 40);
        const int req_max = body.contains("max_completion_tokens")
            ? body.value("max_completion_tokens", cfg_.default_max_tokens)
            : body.value("max_tokens", cfg_.default_max_tokens);
        params.max_tokens = std::min(req_max, cfg_.cap_max_tokens);
        params.stop_sequences = parse_stop_sequences(body, "stop");
        const int req_think_budget = body.contains("think_budget")
            ? body.value("think_budget", -1)
            : body.value("thinking_budget", -1);
        params.think_budget = resolve_think_budget(req_think_budget, effort, params.max_tokens, disable_thinking);
        const bool stream = body.value("stream", false);

        const bool force_tool = (tc.kind == Inkling2ToolChoice::Kind::Required ||
                                 (tc.kind == Inkling2ToolChoice::Kind::Named && !tc.name.empty())) &&
                                tools.is_array() && !tools.empty();
        std::string forced_tool_str;
        std::string forced_tool_json_prefix;
        if (force_tool) {
            forced_tool_str = "<|message_model|><|content_invoke_tool_json|>";
            if (tc.kind == Inkling2ToolChoice::Kind::Named) {
                forced_tool_json_prefix = "{\"name\":" + nlohmann::json(tc.name).dump() + ",\"args\":";
                forced_tool_str += forced_tool_json_prefix;
            }
        }

        std::string prompt = format_inkling2_chat_prompt(messages, tools, effort);
        if (disable_thinking) {
            if (force_tool) {
                prompt += forced_tool_str;
                params.start_in_tool = true;
                params.initial_tool_prefix = forced_tool_json_prefix;
            } else {
                prompt += "<|message_model|><|content_text|>";
                params.start_in_text = true;
            }
        } else if (force_tool) {
            params.forced_after_think = tok_.encode(forced_tool_str, true);
        }
        const std::vector<int32_t> prompt_ids = tok_.encode(prompt, true);
        if (int(prompt_ids.size()) >= engine_.max_seq_len()) {
            res.status = 400;
            res.set_content(nlohmann::json({
                {"error", {
                    {"message", "Prompt length (" + std::to_string(prompt_ids.size()) +
                                " tokens) exceeds maximum context length (" +
                                std::to_string(engine_.max_seq_len()) + " tokens)."},
                    {"type", "invalid_request_error"},
                    {"code", "context_length_exceeded"}
                }}
            }).dump(), "application/json");
            return;
        }

        const uint64_t rid = ++req_count_;
        const std::string req_id = "chatcmpl-inkling2-" + std::to_string(rid);
        uint64_t rng = 0x517CC1B727220A95ULL ^ rid;
        if (body.contains("seed") && body["seed"].is_number_integer()) {
            rng = static_cast<uint64_t>(body["seed"].get<int64_t>()) ^ 0x9E3779B97F4A7C15ULL;
        }

        if (!stream) {
            auto gen = run_generation_loop(rid, prompt_ids, prompt, params, rng, nullptr, false, false);
            std::string raw = tok_.decode(gen.gen_ids, false);
            if (params.start_in_tool) {
                raw = "<|content_invoke_tool_json|>" + params.initial_tool_prefix + raw;
            }
            auto parsed = parse_inkling2_response(raw);
            strip_stop_sequence(parsed.content, gen.matched_stop_sequence);
            std::string finish_reason = gen.finish_reason;
            if (!parsed.tool_calls.empty()) finish_reason = "tool_calls";

            nlohmann::json msg = {{"role", "assistant"}, {"content", parsed.content}};
            if (!parsed.reasoning_content.empty()) msg["reasoning_content"] = parsed.reasoning_content;
            if (!parsed.tool_calls.empty()) msg["tool_calls"] = parsed.tool_calls;

            const double prefill_tps = (gen.prefill_ms > 0.0) ? (1000.0 * double(prompt_ids.size()) / gen.prefill_ms) : 0.0;
            const double dec_tps = (gen.decode_ms > 0.0 && !gen.gen_ids.empty()) ? (1000.0 * double(gen.gen_ids.size()) / gen.decode_ms) : 0.0;
            const double avg_acc = (gen.spec_steps > 0) ? (double(gen.spec_accepted_total) / double(gen.spec_steps)) : 1.0;

            nlohmann::json resp = {
                {"id", req_id},
                {"object", "chat.completion"},
                {"model", cfg_.model_id},
                {"choices", {{
                    {"index", 0},
                    {"message", msg},
                    {"finish_reason", finish_reason}
                }}},
                {"usage", {
                    {"prompt_tokens", prompt_ids.size()},
                    {"completion_tokens", gen.gen_ids.size()},
                    {"total_tokens", prompt_ids.size() + gen.gen_ids.size()}
                }},
                {"timings", {
                    {"prompt_ms", gen.prefill_ms},
                    {"prompt_per_second", prefill_tps},
                    {"prefix_hit_tokens", gen.prefix_hit},
                    {"predicted_ms", gen.decode_ms},
                    {"predicted_per_second", dec_tps},
                    {"spec_steps", gen.spec_steps},
                    {"batch_steps", gen.batch_steps},
                    {"m1_steps", 0},
                    {"avg_accepted", avg_acc}
                }}
            };
            res.set_content(resp.dump(), "application/json");
            return;
        }

        // Streaming SSE mode with structured reasoning_content, content, and tool_calls deltas
        res.set_chunked_content_provider("text/event-stream",
            [this, rid, prompt_ids, prompt, params, req_id, rng](size_t, httplib::DataSink& sink) mutable {
                auto send_delta = [&](const nlohmann::json& delta) -> bool {
                    nlohmann::json chunk = {
                        {"id", req_id},
                        {"object", "chat.completion.chunk"},
                        {"model", cfg_.model_id},
                        {"choices", {{
                            {"index", 0},
                            {"delta", delta},
                            {"finish_reason", nullptr}
                        }}}
                    };
                    std::string line = "data: " + chunk.dump() + "\n\n";
                    return sink.write(line.data(), line.size());
                };

                int tc_out_idx = 0;
                Inkling2StreamParser::Callbacks cb;
                cb.on_thinking = [&](const std::string& s) {
                    return send_delta({{"reasoning_content", s}});
                };
                cb.on_text = [&](const std::string& s) {
                    return send_delta({{"content", s}});
                };
                cb.on_tool_call = [&](const std::string& id, const std::string& name, const std::string& args) {
                    return send_delta({{"tool_calls", {{
                        {"index", tc_out_idx++},
                        {"id", id},
                        {"type", "function"},
                        {"function", {{"name", name}, {"arguments", args}}}
                    }}}});
                };

                Inkling2StreamParser parser(
                    tok_, tok_think_, tok_text_, tok_tool_, tok_end_msg_, tok_model_,
                    params.start_in_text, std::move(cb), params.start_in_tool, params.initial_tool_prefix,
                    "call_ink_" + std::to_string(rid) + "_");

                auto gen = run_generation_loop(rid, prompt_ids, prompt, params, rng,
                    [&](int32_t tok_id) { return parser.feed(tok_id); }, false, true);

                if (gen.aborted) return false;
                if (!parser.finish()) return false;

                std::string finish_reason = parser.emitted_tool_call() ? "tool_calls" : gen.finish_reason;
                const double dec_tps = (gen.decode_ms > 0.0 && gen.gen_ids.size() > 1)
                    ? (1000.0 * double(gen.gen_ids.size() - 1) / gen.decode_ms) : 0.0;
                nlohmann::json done_chunk = {
                    {"id", req_id},
                    {"object", "chat.completion.chunk"},
                    {"model", cfg_.model_id},
                    {"choices", {{
                        {"index", 0},
                        {"delta", nlohmann::json::object()},
                        {"finish_reason", finish_reason}
                    }}},
                    {"usage", {
                        {"prompt_tokens", prompt_ids.size()},
                        {"completion_tokens", gen.gen_ids.size()},
                        {"total_tokens", prompt_ids.size() + gen.gen_ids.size()}
                    }},
                    {"timings", {
                        {"prompt_ms", gen.prefill_ms},
                        {"predicted_ms", gen.decode_ms},
                        {"predicted_per_second", dec_tps},
                        {"spec_steps", gen.spec_steps},
                        {"batch_steps", gen.batch_steps}
                    }}
                };
                std::string end_str = "data: " + done_chunk.dump() + "\n\ndata: [DONE]\n\n";
                sink.write(end_str.data(), end_str.size());
                sink.done();
                return true;
            });
    });

    // Anthropic Messages API (/v1/messages/count_tokens & /v1/messages)
    svr.Post("/v1/messages/count_tokens", [this](const httplib::Request& req, httplib::Response& res) {
        try {
            const nlohmann::json body = nlohmann::json::parse(req.body);
            nlohmann::json oai_msgs, oai_tools;
            bool disable_thinking = false;
            int req_think_budget = -1;
            std::string effort;
            convert_anthropic_request(body, oai_msgs, oai_tools, disable_thinking, req_think_budget, effort);
            std::string prompt = format_inkling2_chat_prompt(oai_msgs, oai_tools, effort);
            if (disable_thinking) {
                prompt += "<|message_model|><|content_text|>";
            }
            const auto prompt_ids = tok_.encode(prompt, true);
            res.set_content(nlohmann::json({{"input_tokens", prompt_ids.size()}}).dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(nlohmann::json({
                {"type", "error"},
                {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}
            }).dump(), "application/json");
        }
    });

    svr.Post("/v1/messages", [this](const httplib::Request& req, httplib::Response& res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(nlohmann::json({{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}}).dump(), "application/json");
            return;
        }

        nlohmann::json oai_msgs, oai_tools;
        bool disable_thinking = false;
        int req_think_budget = -1;
        std::string effort;
        convert_anthropic_request(body, oai_msgs, oai_tools, disable_thinking, req_think_budget, effort);
        const Inkling2ToolChoice tc = parse_inkling2_tool_choice(body, /*is_anthropic=*/true);
        if (tc.kind == Inkling2ToolChoice::Kind::None) {
            oai_tools = nlohmann::json();
        }

        Inkling2GenParams params;
        params.temperature = body.value("temperature", 0.0f);
        params.top_p = body.value("top_p", 0.95f);
        params.top_k = body.value("top_k", 40);
        params.max_tokens = std::min(body.value("max_tokens", cfg_.default_max_tokens), cfg_.cap_max_tokens);
        params.stop_sequences = parse_stop_sequences(body, "stop_sequences");
        params.think_budget = resolve_think_budget(req_think_budget, effort, params.max_tokens, disable_thinking);
        const bool stream = body.value("stream", false);

        const bool force_tool = (tc.kind == Inkling2ToolChoice::Kind::Required ||
                                 (tc.kind == Inkling2ToolChoice::Kind::Named && !tc.name.empty())) &&
                                oai_tools.is_array() && !oai_tools.empty();
        std::string forced_tool_str;
        std::string forced_tool_json_prefix;
        if (force_tool) {
            forced_tool_str = "<|message_model|><|content_invoke_tool_json|>";
            if (tc.kind == Inkling2ToolChoice::Kind::Named) {
                forced_tool_json_prefix = "{\"name\":" + nlohmann::json(tc.name).dump() + ",\"args\":";
                forced_tool_str += forced_tool_json_prefix;
            }
        }

        std::string prompt = format_inkling2_chat_prompt(oai_msgs, oai_tools, effort);
        if (disable_thinking) {
            if (force_tool) {
                prompt += forced_tool_str;
                params.start_in_tool = true;
                params.initial_tool_prefix = forced_tool_json_prefix;
            } else {
                prompt += "<|message_model|><|content_text|>";
                params.start_in_text = true;
            }
        } else if (force_tool) {
            params.forced_after_think = tok_.encode(forced_tool_str, true);
        }
        const std::vector<int32_t> prompt_ids = tok_.encode(prompt, true);
        if (int(prompt_ids.size()) >= engine_.max_seq_len()) {
            res.status = 400;
            res.set_content(nlohmann::json({
                {"type", "error"},
                {"error", {
                    {"type", "invalid_request_error"},
                    {"code", "context_length_exceeded"},
                    {"message", "Prompt length (" + std::to_string(prompt_ids.size()) +
                                " tokens) exceeds maximum context length (" +
                                std::to_string(engine_.max_seq_len()) + " tokens)."}
                }}
            }).dump(), "application/json");
            return;
        }

        const uint64_t rid = ++req_count_;
        const std::string msg_id = "msg_inkling2_" + std::to_string(rid);
        uint64_t rng = 0x517CC1B727220A95ULL ^ rid;
        if (body.contains("seed") && body["seed"].is_number_integer()) {
            rng = static_cast<uint64_t>(body["seed"].get<int64_t>()) ^ 0x9E3779B97F4A7C15ULL;
        }

        if (!stream) {
            auto gen = run_generation_loop(rid, prompt_ids, prompt, params, rng, nullptr, true, false);
            std::string raw = tok_.decode(gen.gen_ids, false);
            if (params.start_in_tool) {
                raw = "<|content_invoke_tool_json|>" + params.initial_tool_prefix + raw;
            }
            auto parsed = parse_inkling2_response(raw);
            strip_stop_sequence(parsed.content, gen.matched_stop_sequence);

            nlohmann::json content = nlohmann::json::array();
            if (!parsed.reasoning_content.empty()) {
                content.push_back({{"type", "thinking"}, {"thinking", parsed.reasoning_content}});
            }
            if (!parsed.content.empty()) {
                content.push_back({{"type", "text"}, {"text", parsed.content}});
            }
            for (const auto& tc_item : parsed.tool_calls) {
                nlohmann::json inp = nlohmann::json::object();
                try {
                    inp = nlohmann::json::parse(tc_item["function"].value("arguments", "{}"));
                } catch (...) {}
                content.push_back({
                    {"type", "tool_use"},
                    {"id", tc_item.value("id", "call_inkling2")},
                    {"name", tc_item["function"].value("name", "")},
                    {"input", std::move(inp)}
                });
            }
            std::string stop_reason = !parsed.tool_calls.empty()
                ? "tool_use"
                : (!gen.matched_stop_sequence.empty()
                    ? "stop_sequence"
                    : (gen.finish_reason == "length" ? "max_tokens" : "end_turn"));

            nlohmann::json resp = {
                {"id", msg_id},
                {"type", "message"},
                {"role", "assistant"},
                {"model", cfg_.model_id},
                {"content", std::move(content)},
                {"stop_reason", stop_reason},
                {"stop_sequence", gen.matched_stop_sequence.empty() ? nlohmann::json(nullptr) : nlohmann::json(gen.matched_stop_sequence)},
                {"usage", {
                    {"input_tokens", prompt_ids.size()},
                    {"output_tokens", gen.gen_ids.size()}
                }}
            };
            res.set_content(resp.dump(), "application/json");
            return;
        }

        // Anthropic Messages SSE streaming
        res.set_chunked_content_provider("text/event-stream",
            [this, rid, prompt_ids, prompt, params, msg_id, rng](size_t, httplib::DataSink& sink) mutable {
                auto send_evt = [&](const char* evt, const nlohmann::json& data) -> bool {
                    std::string s = std::string("event: ") + evt + "\ndata: " + data.dump() + "\n\n";
                    return sink.write(s.data(), s.size());
                };

                if (!send_evt("message_start", {
                    {"type", "message_start"},
                    {"message", {
                        {"id", msg_id},
                        {"type", "message"},
                        {"role", "assistant"},
                        {"model", cfg_.model_id},
                        {"content", nlohmann::json::array()},
                        {"stop_reason", nullptr},
                        {"stop_sequence", nullptr},
                        {"usage", {{"input_tokens", prompt_ids.size()}, {"output_tokens", 0}}}
                    }}
                })) return false;

                int block_idx = -1;
                std::string active_block_type;

                auto close_block = [&]() -> bool {
                    if (active_block_type.empty()) return true;
                    active_block_type.clear();
                    return send_evt("content_block_stop", {{"type", "content_block_stop"}, {"index", block_idx}});
                };

                auto ensure_block = [&](const std::string& btype) -> bool {
                    if (active_block_type == btype) return true;
                    if (!close_block()) return false;
                    ++block_idx;
                    active_block_type = btype;
                    nlohmann::json cb = (btype == "thinking")
                        ? nlohmann::json({{"type", "thinking"}, {"thinking", ""}})
                        : nlohmann::json({{"type", "text"}, {"text", ""}});
                    return send_evt("content_block_start", {
                        {"type", "content_block_start"},
                        {"index", block_idx},
                        {"content_block", std::move(cb)}
                    });
                };

                Inkling2StreamParser::Callbacks cb;
                cb.on_thinking = [&](const std::string& s) {
                    if (!ensure_block("thinking")) return false;
                    return send_evt("content_block_delta", {
                        {"type", "content_block_delta"},
                        {"index", block_idx},
                        {"delta", {{"type", "thinking_delta"}, {"thinking", s}}}
                    });
                };
                cb.on_text = [&](const std::string& s) {
                    if (!ensure_block("text")) return false;
                    return send_evt("content_block_delta", {
                        {"type", "content_block_delta"},
                        {"index", block_idx},
                        {"delta", {{"type", "text_delta"}, {"text", s}}}
                    });
                };
                cb.on_tool_call = [&](const std::string& id, const std::string& name, const std::string& args) {
                    if (!close_block()) return false;
                    ++block_idx;
                    if (!send_evt("content_block_start", {
                        {"type", "content_block_start"},
                        {"index", block_idx},
                        {"content_block", {{"type", "tool_use"}, {"id", id}, {"name", name}, {"input", nlohmann::json::object()}}}
                    })) return false;
                    if (!send_evt("content_block_delta", {
                        {"type", "content_block_delta"},
                        {"index", block_idx},
                        {"delta", {{"type", "input_json_delta"}, {"partial_json", args}}}
                    })) return false;
                    return send_evt("content_block_stop", {{"type", "content_block_stop"}, {"index", block_idx}});
                };

                Inkling2StreamParser parser(
                    tok_, tok_think_, tok_text_, tok_tool_, tok_end_msg_, tok_model_,
                    params.start_in_text, std::move(cb), params.start_in_tool, params.initial_tool_prefix,
                    "toolu_ink_" + std::to_string(rid) + "_");

                auto gen = run_generation_loop(rid, prompt_ids, prompt, params, rng,
                    [&](int32_t tok_id) { return parser.feed(tok_id); }, true, true);

                if (gen.aborted) return false;
                if (!parser.finish()) return false;
                if (!close_block()) return false;

                std::string stop_reason = parser.emitted_tool_call()
                    ? "tool_use"
                    : (!gen.matched_stop_sequence.empty()
                        ? "stop_sequence"
                        : (gen.finish_reason == "length" ? "max_tokens" : "end_turn"));
                if (!send_evt("message_delta", {
                    {"type", "message_delta"},
                    {"delta", {
                        {"stop_reason", stop_reason},
                        {"stop_sequence", gen.matched_stop_sequence.empty() ? nlohmann::json(nullptr) : nlohmann::json(gen.matched_stop_sequence)}
                    }},
                    {"usage", {{"output_tokens", gen.gen_ids.size()}}}
                })) return false;
                send_evt("message_stop", {{"type", "message_stop"}});
                sink.done();
                return true;
            });
    });

    std::printf("[Server] Nefon Inkling-2-Mini (48-pass Looped MoE) listening on http://%s:%d/v1 (OpenAI + Anthropic Messages API, Web UI: http://%s:%d/, model=%s)\n",
                cfg_.host.c_str(), cfg_.port, cfg_.host.c_str(), cfg_.port, cfg_.model_id.c_str());
    svr.listen(cfg_.host, cfg_.port);
    svr_ptr_ = nullptr;
    if (!session_file_.empty() && engine_.seq_len() > 0) {
        std::lock_guard<std::mutex> lk(gen_mtx_);
        (void)engine_.save_session(session_file_, cached_tokens_, snap_tokens_);
    }
}

} // namespace inkling2
} // namespace hf
