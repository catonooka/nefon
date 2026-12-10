#pragma once

#include <algorithm>
#include <string>

#include "chat_encoder.hpp"
#include "json.hpp"

namespace hf {

inline std::string trim_ascii_ws(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\n' || s[b] == '\r')) ++b;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n' || s[e - 1] == '\r')) --e;
    return s.substr(b, e - b);
}

// Parse <tool_call> blocks only when tools are provided; otherwise preserve raw text verbatim (trimmed)
// so prose mentioning <tool_call> is never hijacked into fake tool calls.
inline void parse_tool_calls_if_enabled(
    const std::string& content_raw,
    std::string& out_clean_content,
    nlohmann::json& out_tool_calls,
    const nlohmann::json& tools,
    const std::string& id_prefix
) {
    if (!tools.is_array() || tools.empty()) {
        out_tool_calls = nlohmann::json::array();
        out_clean_content = trim_ascii_ws(content_raw);
        return;
    }
    Qwen4ChatEncoder::parse_tool_calls(content_raw, out_clean_content, out_tool_calls, tools, id_prefix);
}

enum class ToolChoiceMode { Auto, None, Required, Named };

struct ToolChoiceSpec {
    ToolChoiceMode mode = ToolChoiceMode::Auto;
    std::string function_name;

    bool forces_tool() const {
        return mode == ToolChoiceMode::Required || mode == ToolChoiceMode::Named;
    }

    std::string forced_prefix() const {
        if (mode == ToolChoiceMode::Named && !function_name.empty()) {
            return "<tool_call>\n<function=" + function_name + ">\n";
        }
        if (mode == ToolChoiceMode::Required) {
            return "<tool_call>\n<function=";
        }
        return "";
    }

    std::vector<EncodeSegment> forced_segments() const {
        if (mode == ToolChoiceMode::Named && !function_name.empty()) {
            return {{"<tool_call>\n", true}, {"<function=" + function_name + ">\n", false}};
        }
        if (mode == ToolChoiceMode::Required) {
            return {{"<tool_call>\n", true}, {"<function=", false}};
        }
        return {};
    }
};

inline std::string tool_name_from_def(const nlohmann::json& tool) {
    if (!tool.is_object()) return "";
    if (tool.contains("function") && tool["function"].is_object()) {
        return tool["function"].value("name", "");
    }
    return tool.value("name", "");
}

inline bool tools_contain_name(const nlohmann::json& tools, const std::string& name) {
    if (!tools.is_array() || name.empty()) return false;
    for (const auto& t : tools) {
        if (tool_name_from_def(t) == name) return true;
    }
    return false;
}

// Parse OpenAI (`"auto"|"none"|"required"|{"type":"function","function":{"name":...}}`)
// or Anthropic (`{"type":"auto"|"none"|"any"}|{"type":"tool","name":...}`) tool_choice.
inline ToolChoiceSpec parse_tool_choice(
    const nlohmann::json& body,
    const nlohmann::json& tools,
    bool is_anthropic = false
) {
    ToolChoiceSpec spec;
    if (!body.contains("tool_choice") || body["tool_choice"].is_null()) {
        return spec;
    }
    const auto& tc = body["tool_choice"];
    if (tc.is_string()) {
        const std::string s = tc.get<std::string>();
        if (s == "auto") {
            spec.mode = ToolChoiceMode::Auto;
        } else if (s == "none") {
            spec.mode = ToolChoiceMode::None;
        } else if (s == "required" || s == "any") {
            spec.mode = ToolChoiceMode::Required;
        } else {
            throw std::runtime_error("Unsupported tool_choice: " + s);
        }
    } else if (tc.is_object()) {
        const std::string t = tc.value("type", "");
        if (t == "auto" || t.empty()) {
            spec.mode = ToolChoiceMode::Auto;
        } else if (t == "none") {
            spec.mode = ToolChoiceMode::None;
        } else if (t == "required" || t == "any") {
            spec.mode = ToolChoiceMode::Required;
        } else if (t == "function" || t == "tool") {
            std::string fn_name;
            if (tc.contains("function") && tc["function"].is_object()) {
                fn_name = tc["function"].value("name", "");
            } else if (tc.contains("name") && tc["name"].is_string()) {
                fn_name = tc["name"].get<std::string>();
            }
            if (fn_name.empty()) {
                throw std::runtime_error("tool_choice requires a non-empty function/tool name");
            }
            spec.mode = ToolChoiceMode::Named;
            spec.function_name = std::move(fn_name);
        } else {
            throw std::runtime_error(
                std::string("Unsupported ") + (is_anthropic ? "Anthropic" : "OpenAI") + " tool_choice type: " + t);
        }
    } else {
        throw std::runtime_error("tool_choice must be a string or object");
    }

    if (spec.mode == ToolChoiceMode::Required) {
        if (!tools.is_array() || tools.empty()) {
            throw std::runtime_error("tool_choice requires at least one tool definition");
        }
        if (tools.size() == 1) {
            std::string sole = tool_name_from_def(tools[0]);
            if (!sole.empty()) {
                spec.mode = ToolChoiceMode::Named;
                spec.function_name = std::move(sole);
            }
        }
    } else if (spec.mode == ToolChoiceMode::Named) {
        if (!tools_contain_name(tools, spec.function_name)) {
            throw std::runtime_error("tool_choice references unknown tool: " + spec.function_name);
        }
    }
    return spec;
}

inline void apply_tool_choice_to_tools(const ToolChoiceSpec& spec, nlohmann::json& tools) {
    if (spec.mode == ToolChoiceMode::None) {
        tools = nlohmann::json::array();
    }
}

inline bool parse_allow_parallel_tool_calls(const nlohmann::json& body, bool is_anthropic) {
    if (!is_anthropic) {
        if (body.contains("parallel_tool_calls") && body["parallel_tool_calls"].is_boolean()) {
            return body["parallel_tool_calls"].get<bool>();
        }
        return true;
    }
    if (body.contains("tool_choice") && body["tool_choice"].is_object()) {
        const auto& tc = body["tool_choice"];
        if (tc.contains("disable_parallel_tool_use") && tc["disable_parallel_tool_use"].is_boolean()) {
            return !tc["disable_parallel_tool_use"].get<bool>();
        }
    }
    return true;
}

inline void enforce_tool_call_cap(nlohmann::json& tool_calls, bool allow_parallel) {
    if (!allow_parallel && tool_calls.is_array() && tool_calls.size() > 1) {
        tool_calls.erase(tool_calls.begin() + 1, tool_calls.end());
    }
}

// Compute effective thinking token budget so short max_tokens requests (e.g. 128..384)
// still force </think> cleanly with enough headroom for an answer or tool call.
inline int compute_think_budget_limit(bool start_in_think, int cfg_budget, int max_tokens) {
    if (!start_in_think || cfg_budget < 0 || max_tokens <= 32) return 0;
    const int answer_reserve = std::min(256, std::max(32, max_tokens / 2));
    const int cap = max_tokens - answer_reserve;
    const int raw_limit = (cfg_budget > 0) ? cfg_budget : (max_tokens / 2);
    return std::max(0, std::min(raw_limit, cap));
}

// Preserve original JSON key order inside Anthropic assistant tool_use.input objects
// (nlohmann::json sorts object keys on parse, which would break multi-turn KV prefix identity).
inline void preserve_anthropic_tool_input_order(const std::string& raw_body, nlohmann::json& o_msgs) {
    bool has_tool_calls = false;
    if (o_msgs.is_array()) {
        for (const auto& m : o_msgs) {
            if (m.is_object() && m.value("role", "") == "assistant" &&
                m.contains("tool_calls") && m["tool_calls"].is_array() && !m["tool_calls"].empty()) {
                has_tool_calls = true;
                break;
            }
        }
    }
    if (!has_tool_calls || raw_body.empty()) return;
    try {
        auto obody = nlohmann::ordered_json::parse(raw_body);
        if (!obody.contains("messages") || !obody["messages"].is_array()) return;
        std::vector<std::string> ordered_inputs;
        for (const auto& m : obody["messages"]) {
            if (!m.is_object() || m.value("role", "") != "assistant") continue;
            if (!m.contains("content") || !m["content"].is_array()) continue;
            for (const auto& blk : m["content"]) {
                if (!blk.is_object() || blk.value("type", "") != "tool_use") continue;
                std::string args_str = "{}";
                if (blk.contains("input")) {
                    args_str = blk["input"].is_string()
                        ? blk["input"].get<std::string>()
                        : blk["input"].dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
                }
                ordered_inputs.push_back(std::move(args_str));
            }
        }
        size_t idx = 0;
        for (auto& m : o_msgs) {
            if (!m.is_object() || m.value("role", "") != "assistant") continue;
            if (!m.contains("tool_calls") || !m["tool_calls"].is_array()) continue;
            for (auto& tc : m["tool_calls"]) {
                if (idx >= ordered_inputs.size()) return;
                if (tc.is_object() && tc.contains("function") && tc["function"].is_object()) {
                    tc["function"]["arguments"] = ordered_inputs[idx];
                }
                ++idx;
            }
        }
    } catch (...) {}
}

inline nlohmann::json make_models_response(
    const std::string& model_id,
    int engine_context_cap,
    int max_context_override,
    int64_t created_ts)
{
    int ctx_len = engine_context_cap;
    if (max_context_override > 0) {
        ctx_len = (ctx_len > 0) ? std::min(ctx_len, max_context_override) : max_context_override;
    }
    return {
        {"object", "list"},
        {"data", {{
            {"id", model_id},
            {"object", "model"},
            {"created", created_ts},
            {"owned_by", "hyperfold-3090"},
            {"context_length", ctx_len},
            {"max_model_len", ctx_len}
        }}}
    };
}

inline uint64_t parse_request_seed(const nlohmann::json& body, uint64_t fallback_seed) {
    if (body.contains("seed") && body["seed"].is_number_integer()) {
        return static_cast<uint64_t>(body["seed"].get<int64_t>());
    }
    return fallback_seed;
}

inline int resolve_anthropic_think_budget(const nlohmann::json& body, int default_think_budget) {
    if (body.contains("thinking") && body["thinking"].is_object()) {
        const auto& th = body["thinking"];
        if (th.contains("budget_tokens") && th["budget_tokens"].is_number_integer()) {
            const int bt = th["budget_tokens"].get<int>();
            if (bt > 0) return bt;
        }
    }
    return default_think_budget;
}

inline ChatEncodeOptions parse_anthropic_think_opts(const nlohmann::json& body) {
    ChatEncodeOptions copts;
    copts.add_generation_prompt = true;
    copts.preserve_thinking = false;

    std::string effort;
    if (body.contains("output_config") && body["output_config"].is_object() &&
        body["output_config"].contains("effort") && body["output_config"]["effort"].is_string()) {
        effort = body["output_config"]["effort"].get<std::string>();
    } else if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
        effort = body["reasoning_effort"].get<std::string>();
    }
    if (!effort.empty()) {
        for (char& c : effort) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        copts.reasoning_effort = effort;
    }

    if (body.contains("thinking") && body["thinking"].is_object()) {
        const std::string ttype = body["thinking"].value("type", "disabled");
        copts.enable_thinking = (ttype != "disabled");
    } else if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean()) {
        copts.enable_thinking = body["enable_thinking"].get<bool>();
    } else if (!copts.reasoning_effort.empty()) {
        copts.enable_thinking = (copts.reasoning_effort != "off" && copts.reasoning_effort != "none");
    } else {
        // Strict Anthropic Messages API: emit thinking blocks only when explicitly requested
        copts.enable_thinking = false;
    }
    return copts;
}

inline void convert_anthropic_to_openai(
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
                // User message: may contain tool_result blocks and/or text blocks
                std::string user_text;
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
                        const bool is_err = blk.contains("is_error") && blk["is_error"].is_boolean() && blk["is_error"].get<bool>();
                        if (is_err) {
                            tr_text = tr_text.empty() ? "[tool error]" : ("[tool error] " + tr_text);
                        }
                        out_messages.push_back({
                            {"role", "tool"},
                            {"tool_call_id", blk.value("tool_use_id", "")},
                            {"content", tr_text}
                        });
                        emitted_tool = true;
                    } else if (btype == "text" && blk.contains("text") && blk["text"].is_string()) {
                        if (!user_text.empty()) user_text += "\n";
                        user_text += blk["text"].get<std::string>();
                    }
                }
                if (!user_text.empty() || !emitted_tool) {
                    out_messages.push_back({{"role", "user"}, {"content", user_text}});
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

// OpenAI Chat Completions usage object including standard prompt_tokens_details.cached_tokens
// so Hermes Agent and OpenAI SDK clients report accurate prefix cache hit rates.
inline nlohmann::json make_openai_usage(size_t prompt_tokens, int completion_tokens, int cached_tokens) {
    const size_t clamped_cached = (cached_tokens > 0)
        ? std::min(static_cast<size_t>(cached_tokens), prompt_tokens)
        : 0;
    return {
        {"prompt_tokens", prompt_tokens},
        {"completion_tokens", completion_tokens},
        {"total_tokens", prompt_tokens + static_cast<size_t>(std::max(0, completion_tokens))},
        {"prompt_tokens_details", {
            {"cached_tokens", clamped_cached}
        }}
    };
}

// Incremental SSE splitter separating normal assistant text from <tool_call>...</tool_call> blocks
// so OpenAI-compatible coding agents receive streaming delta.content AND delta.tool_calls.
// When `enabled` is false (e.g. tools=[] or tool_choice="none"), passes all text straight through.
class ToolCallStreamParser {
public:
    ToolCallStreamParser(const nlohmann::json& tools, std::string id_prefix)
        : ToolCallStreamParser(tools, std::move(id_prefix), tools.is_array() && !tools.empty(), 0) {}

    ToolCallStreamParser(const nlohmann::json& tools, std::string id_prefix, bool enabled, int max_tools = 0)
        : tools_(tools), id_prefix_(std::move(id_prefix)), enabled_(enabled), max_tools_(max_tools) {}

    template <typename EmitContentFn, typename EmitToolFn>
    void feed(const std::string& delta, EmitContentFn&& on_content, EmitToolFn&& on_tool) {
        if (!enabled_) {
            if (!delta.empty()) on_content(delta);
            return;
        }
        if (reached_tool_cap()) return;
        static const std::string OPEN = "<tool_call>";
        static const std::string CLOSE = "</tool_call>";
        buf_ += delta;
        while (!buf_.empty()) {
            if (reached_tool_cap()) {
                buf_.clear();
                in_call_ = false;
                break;
            }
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
                size_t pos = find_closing_tool_call(buf_);
                if (pos == std::string::npos) break;
                std::string block = OPEN + buf_.substr(0, pos) + CLOSE;
                buf_.erase(0, pos + CLOSE.size());
                in_call_ = false;
                std::string dummy_clean;
                nlohmann::json parsed;
                Qwen4ChatEncoder::parse_tool_calls(block, dummy_clean, parsed, tools_, id_prefix_);
                if (parsed.is_array()) {
                    for (auto& tc : parsed) {
                        if (reached_tool_cap()) break;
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
        if (!enabled_ || buf_.empty() || reached_tool_cap()) {
            buf_.clear();
            in_call_ = false;
            return;
        }
        if (!in_call_) {
            on_content(buf_);
        } else {
            // Only recover a missing trailing </tool_call> if the inner </function> or
            // JSON object is already complete; truncated calls on max_tokens must NOT be
            // emitted as corrupted partial tool calls.
            std::string block = "<tool_call>" + buf_;
            std::string dummy_clean;
            nlohmann::json parsed;
            Qwen4ChatEncoder::parse_tool_calls(block, dummy_clean, parsed, tools_, id_prefix_);
            if (parsed.is_array() && !parsed.empty()) {
                for (auto& tc : parsed) {
                    if (reached_tool_cap()) break;
                    tc["index"] = tool_idx_;
                    tc["id"] = id_prefix_ + std::to_string(tool_idx_ + 1);
                    ++tool_idx_;
                    on_tool(tc);
                }
            } else {
                on_content(block);
            }
        }
        buf_.clear();
        in_call_ = false;
    }

    bool emitted_any_tool() const { return tool_idx_ > 0; }
    bool reached_tool_cap() const { return max_tools_ > 0 && tool_idx_ >= max_tools_; }
    bool in_call() const { return in_call_; }
    bool is_buffering() const { return in_call_; }
    bool enabled() const { return enabled_; }

private:
    static bool preceded_by_token_ws(const std::string& s, size_t pos, const char* suffix) {
        const size_t slen = std::char_traits<char>::length(suffix);
        size_t e = pos;
        while (e > 0 && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n' || s[e - 1] == '\r')) --e;
        return e >= slen && s.compare(e - slen, slen, suffix) == 0;
    }

    static size_t find_closing_tool_call(const std::string& s) {
        static const std::string OPEN = "<tool_call>";
        static const std::string CLOSE = "</tool_call>";
        size_t search = 0;
        int depth = 0;
        while (search < s.size()) {
            size_t o = s.find(OPEN, search);
            size_t c = s.find(CLOSE, search);
            if (c == std::string::npos) return std::string::npos;
            if (o != std::string::npos && o < c) {
                ++depth;
                search = o + OPEN.size();
                continue;
            }
            if (depth > 0) {
                --depth;
                search = c + CLOSE.size();
                continue;
            }
            if (preceded_by_token_ws(s, c, "</function>") || preceded_by_token_ws(s, c, "}")) {
                return c;
            }
            search = c + CLOSE.size();
        }
        return std::string::npos;
    }

    nlohmann::json tools_;
    std::string id_prefix_;
    bool enabled_ = true;
    int max_tools_ = 0;
    std::string buf_;
    bool in_call_ = false;
    int tool_idx_ = 0;
};

// Bounded rolling window for streaming stop-sequence detection (O(1) memory & time per token).
struct StreamingStopWindow {
    std::vector<std::string> stops;
    size_t max_len = 0;
    std::string tail;

    explicit StreamingStopWindow(const std::vector<std::string>& stop_list) : stops(stop_list) {
        for (const auto& s : stops) max_len = std::max(max_len, s.size());
    }

    bool active() const { return max_len > 0; }

    // Feeds `delta`. Returns true if a stop sequence matched, trimming `out_safe_prefix` to the
    // part of `delta` preceding the stop sequence (when the match begins within `delta`).
    bool feed(const std::string& delta, std::string& out_safe_prefix) {
        if (!active() || delta.empty()) {
            out_safe_prefix = delta;
            return false;
        }
        const size_t prev_len = tail.size();
        tail += delta;
        size_t best = std::string::npos;
        for (const auto& s : stops) {
            if (s.empty()) continue;
            size_t p = tail.find(s);
            if (p != std::string::npos && (best == std::string::npos || p < best)) best = p;
        }
        if (best != std::string::npos) {
            if (best > prev_len) out_safe_prefix = delta.substr(0, best - prev_len);
            else out_safe_prefix.clear();
            tail.clear();
            return true;
        }
        out_safe_prefix = delta;
        if (tail.size() > max_len) {
            tail.erase(0, tail.size() - max_len);
        }
        return false;
    }
};

// Periodic SSE keep-alive tracker during long buffered <tool_call> generation
// so HTTP clients/proxies never hit stream idle timeouts while writing large files.
struct SseKeepAlive {
    int64_t interval_ms = 2000;
    int64_t last_emit_ms = 0;

    explicit SseKeepAlive(int64_t now_ms, int64_t interval_ms_in = 2000)
        : interval_ms(interval_ms_in), last_emit_ms(now_ms) {}

    void mark_emitted(int64_t now_ms) { last_emit_ms = now_ms; }

    bool due(int64_t now_ms, bool buffering) const {
        return buffering && interval_ms > 0 && (now_ms - last_emit_ms) >= interval_ms;
    }

    static const char* openai_ping_frame() { return ": ping\n\n"; }
    static const char* anthropic_ping_frame() { return "event: ping\ndata: {\"type\":\"ping\"}\n\n"; }
};

} // namespace hf
