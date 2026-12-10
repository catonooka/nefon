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
        : ToolCallStreamParser(tools, std::move(id_prefix), tools.is_array() && !tools.empty()) {}

    ToolCallStreamParser(const nlohmann::json& tools, std::string id_prefix, bool enabled)
        : tools_(tools), id_prefix_(std::move(id_prefix)), enabled_(enabled) {}

    template <typename EmitContentFn, typename EmitToolFn>
    void feed(const std::string& delta, EmitContentFn&& on_content, EmitToolFn&& on_tool) {
        if (!enabled_) {
            if (!delta.empty()) on_content(delta);
            return;
        }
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
        if (!enabled_ || buf_.empty()) {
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
    std::string buf_;
    bool in_call_ = false;
    int tool_idx_ = 0;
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
