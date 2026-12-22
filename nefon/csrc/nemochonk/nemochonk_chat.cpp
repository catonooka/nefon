#include "nemochonk_chat.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <unordered_map>

namespace hf::nemochonk {

namespace {

static std::string lstrip_ws(std::string_view s) {
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    return std::string(s.substr(i));
}

static std::string rstrip_ws(std::string_view s) {
    size_t e = s.size();
    while (e > 0 && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n' || s[e - 1] == '\r')) --e;
    return std::string(s.substr(0, e));
}

static std::string strip_ws(std::string_view s) {
    return rstrip_ws(lstrip_ws(s));
}

static std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static std::string extract_text_and_thinking(
    const nlohmann::json& msg,
    std::string* out_thinking = nullptr,
    bool* out_has_images = nullptr,
    int* out_image_count = nullptr)
{
    if (out_thinking) out_thinking->clear();
    if (out_has_images) *out_has_images = false;
    if (out_image_count) *out_image_count = 0;

    if (out_thinking) {
        if (msg.contains("reasoning_content") && msg["reasoning_content"].is_string()) {
            *out_thinking = msg["reasoning_content"].get<std::string>();
        } else if (msg.contains("reasoning") && msg["reasoning"].is_string()) {
            *out_thinking = msg["reasoning"].get<std::string>();
        }
    }

    if (!msg.contains("content") || msg["content"].is_null()) return {};
    const auto& c = msg["content"];
    if (c.is_string()) return c.get<std::string>();
    if (!c.is_array()) return c.dump();

    std::string text;
    for (const auto& part : c) {
        if (part.is_string()) {
            text += part.get<std::string>();
            continue;
        }
        if (!part.is_object()) continue;
        const std::string t = part.value("type", "");
        if (t == "thinking") {
            if (out_thinking && part.contains("thinking") && part["thinking"].is_string()) {
                if (!out_thinking->empty()) *out_thinking += "\n";
                *out_thinking += part["thinking"].get<std::string>();
            }
        } else if (t == "image" || t == "image_url") {
            if (out_has_images) *out_has_images = true;
            if (out_image_count) ++(*out_image_count);
        } else if (part.contains("text") && part["text"].is_string()) {
            text += part["text"].get<std::string>();
        }
    }
    return text;
}

static bool assistant_is_empty(const nlohmann::json& m) {
    std::string th;
    const std::string txt = extract_text_and_thinking(m, &th);
    const bool has_tc = m.contains("tool_calls") && m["tool_calls"].is_array() && !m["tool_calls"].empty();
    return strip_ws(txt).empty() && strip_ws(th).empty() && !has_tc;
}

static nlohmann::json reorder_tool_run(
    const std::vector<nlohmann::json>& run,
    const std::vector<std::string>& call_ids)
{
    nlohmann::json out = nlohmann::json::array();
    std::vector<bool> used(run.size(), false);
    for (const auto& id : call_ids) {
        if (id.empty()) continue;
        for (size_t i = 0; i < run.size(); ++i) {
            if (!used[i] && run[i].value("tool_call_id", "") == id) {
                out.push_back(run[i]);
                used[i] = true;
            }
        }
    }
    for (size_t i = 0; i < run.size(); ++i) {
        if (!used[i]) out.push_back(run[i]);
    }
    return out;
}

// Compute max trailing bytes of `s` that match a proper prefix of any marker in `markers`.
static size_t longest_marker_suffix(std::string_view s, const std::vector<std::string_view>& markers) {
    size_t hold = 0;
    for (std::string_view m : markers) {
        if (m.size() <= 1) continue;
        const size_t max_k = std::min(s.size(), m.size() - 1);
        for (size_t k = max_k; k > hold; --k) {
            if (s.substr(s.size() - k) == m.substr(0, k)) {
                hold = k;
                break;
            }
        }
    }
    return hold;
}

// Find end of a top-level JSON value starting at `start` (skipping leading whitespace).
// Returns index right after the complete JSON value, or `npos` if incomplete / not JSON.
static size_t find_complete_json_end(std::string_view s, size_t start = 0) {
    size_t i = start;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    if (i >= s.size()) return std::string_view::npos;

    const char c0 = s[i];
    if (c0 != '{' && c0 != '[') return std::string_view::npos;

    int depth = 0;
    bool in_str = false;
    bool esc = false;
    for (; i < s.size(); ++i) {
        const char c = s[i];
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
        } else if (c == '{' || c == '[') {
            ++depth;
        } else if (c == '}' || c == ']') {
            --depth;
            if (depth == 0) return i + 1;
            if (depth < 0) return std::string_view::npos;
        }
    }
    return std::string_view::npos;
}

static std::string infer_json_schema_type(const nlohmann::json& schema) {
    if (!schema.is_object()) return "";
    if (schema.contains("type")) {
        const auto& t = schema["type"];
        if (t.is_string()) return to_lower_ascii(t.get<std::string>());
        if (t.is_array()) {
            for (const auto& item : t) {
                if (item.is_string() && item.get<std::string>() != "null") {
                    return to_lower_ascii(item.get<std::string>());
                }
            }
        }
    }
    for (const char* uk : {"anyOf", "oneOf"}) {
        if (schema.contains(uk) && schema[uk].is_array()) {
            for (const auto& ch : schema[uk]) {
                std::string k = infer_json_schema_type(ch);
                if (!k.empty() && k != "null") return k;
            }
        }
    }
    if (schema.contains("properties")) return "object";
    if (schema.contains("items")) return "array";
    return "";
}

} // namespace

// ============================================================================
// NemoChonkChatEncoder
// ============================================================================

std::pair<std::string, bool> NemoChonkChatEncoder::normalize_thinking_controls(
    std::optional<bool> enable_thinking,
    const std::string& reasoning_effort)
{
    std::string re = to_lower_ascii(strip_ws(reasoning_effort));
    bool think_on = true;

    if (re == "none" || re == "off") {
        think_on = false;
        re = "low";
    } else if (re == "minimal") {
        re = "low";
    } else if (re == "medium" || re.empty()) {
        re = "high";
    } else if (re == "xhigh") {
        re = "max";
    } else if (re != "low" && re != "high" && re != "max") {
        re = "high";
    }

    if (enable_thinking.has_value() && !*enable_thinking) {
        think_on = false;
    }
    return {re, think_on};
}

nlohmann::json NemoChonkChatEncoder::normalize_tools(const nlohmann::json& tools) {
    nlohmann::json out = nlohmann::json::array();
    if (!tools.is_array()) return out;
    for (const auto& t : tools) {
        if (!t.is_object()) continue;
        if (t.contains("function") && t["function"].is_object()) {
            out.push_back(t);
            continue;
        }
        const std::string name = t.value("name", "");
        if (name.empty()) continue;
        nlohmann::json params = (t.contains("input_schema") && t["input_schema"].is_object())
            ? t["input_schema"]
            : (t.contains("parameters") && t["parameters"].is_object()
                   ? t["parameters"]
                   : nlohmann::json::object());
        out.push_back({
            {"type", "function"},
            {"function", {
                {"name", name},
                {"description", t.value("description", "")},
                {"parameters", std::move(params)}
            }}
        });
    }
    return out;
}

nlohmann::json NemoChonkChatEncoder::sanitize_messages(
    const nlohmann::json& messages,
    bool add_generation_prompt)
{
    nlohmann::json out = nlohmann::json::array();
    if (!messages.is_array()) {
        out.push_back({{"role", "user"}, {"content", ""}});
        return out;
    }

    // 1. Coalesce leading system / developer messages into one leading system message.
    std::string lead_sys;
    size_t idx = 0;
    while (idx < messages.size() && messages[idx].is_object()) {
        const std::string r = messages[idx].value("role", "");
        if (r != "system" && r != "developer") break;
        const std::string txt = extract_text_and_thinking(messages[idx]);
        if (!txt.empty()) {
            if (!lead_sys.empty()) lead_sys += "\n\n";
            lead_sys += txt;
        }
        ++idx;
    }
    if (!lead_sys.empty()) {
        out.push_back({{"role", "system"}, {"content", lead_sys}});
    }

    // 2. Process conversation turns, folding mid-chat system notes into the next user turn,
    //    merging consecutive user/assistant turns, and ensuring valid tool placement.
    std::string pending_sys_note;
    std::vector<std::string> last_assistant_call_ids;
    bool seen_user = false;

    auto flush_pending_note_to_user = [&](std::string& user_text) {
        if (pending_sys_note.empty()) return;
        std::string note = "[System note]: " + pending_sys_note;
        pending_sys_note.clear();
        if (user_text.empty()) user_text = std::move(note);
        else user_text = note + "\n\n" + user_text;
    };

    while (idx < messages.size()) {
        if (!messages[idx].is_object()) { ++idx; continue; }
        const auto& m = messages[idx];
        std::string role = m.value("role", "user");
        if (role == "developer") role = "system";

        if (role == "system") {
            const std::string txt = extract_text_and_thinking(m);
            if (!txt.empty()) {
                if (!pending_sys_note.empty()) pending_sys_note += "\n\n";
                pending_sys_note += txt;
            }
            ++idx;
            continue;
        }

        if (role == "tool" || role == "tool_results") {
            std::vector<nlohmann::json> tool_run;
            while (idx < messages.size() && messages[idx].is_object()) {
                const std::string tr = messages[idx].value("role", "");
                if (tr != "tool" && tr != "tool_results") break;
                nlohmann::json tm = messages[idx];
                tm["role"] = "tool";
                tool_run.push_back(std::move(tm));
                ++idx;
            }
            // If tool results appear before any user/assistant turn (orphan tool message),
            // fold them cleanly into a synthetic user context block so [INST]...[/INST] stays valid!
            if (!seen_user || out.empty() || out.back().value("role", "") != "assistant") {
                std::string folded;
                for (const auto& tm : tool_run) {
                    const std::string ttxt = extract_text_and_thinking(tm);
                    if (!folded.empty()) folded += "\n\n";
                    folded += "[Tool result]: " + ttxt;
                }
                flush_pending_note_to_user(folded);
                if (!out.empty() && out.back().value("role", "") == "user" && out.back()["content"].is_string()) {
                    std::string prev = out.back()["content"].get<std::string>();
                    out.back()["content"] = prev.empty() ? folded : (prev + "\n\n" + folded);
                } else {
                    out.push_back({{"role", "user"}, {"content", folded}});
                    seen_user = true;
                }
            } else {
                nlohmann::json ordered = reorder_tool_run(tool_run, last_assistant_call_ids);
                for (auto& tm : ordered) out.push_back(std::move(tm));
                last_assistant_call_ids.clear();
            }
            continue;
        }

        if (role == "user") {
            seen_user = true;
            bool has_img = false;
            std::string utxt = extract_text_and_thinking(m, nullptr, &has_img);
            flush_pending_note_to_user(utxt);

            if (!has_img) {
                if (!out.empty() && out.back().value("role", "") == "user" && out.back()["content"].is_string()) {
                    std::string prev = out.back()["content"].get<std::string>();
                    if (!utxt.empty()) {
                        out.back()["content"] = prev.empty() ? utxt : (prev + "\n\n" + utxt);
                    }
                } else {
                    out.push_back({{"role", "user"}, {"content", utxt}});
                }
            } else {
                // Preserve multimodal array blocks while merging consecutive user messages cleanly
                nlohmann::json blocks = nlohmann::json::array();
                if (!out.empty() && out.back().value("role", "") == "user") {
                    if (out.back()["content"].is_array()) {
                        blocks = out.back()["content"];
                    } else if (out.back()["content"].is_string() && !out.back()["content"].get<std::string>().empty()) {
                        blocks.push_back({{"type", "text"}, {"text", out.back()["content"].get<std::string>() + "\n\n"}});
                    }
                    for (const auto& p : m["content"]) blocks.push_back(p);
                    out.back()["content"] = std::move(blocks);
                } else {
                    out.push_back(m);
                }
            }
            ++idx;
            continue;
        }

        if (role == "assistant") {
            if (!seen_user) {
                // Leading assistant message with no user message: insert an empty user turn first
                std::string uinit;
                flush_pending_note_to_user(uinit);
                out.push_back({{"role", "user"}, {"content", uinit}});
                seen_user = true;
            }
            std::string rthink;
            std::string atxt = extract_text_and_thinking(m, &rthink);
            nlohmann::json tcs = (m.contains("tool_calls") && m["tool_calls"].is_array())
                ? m["tool_calls"]
                : nlohmann::json::array();

            if (!out.empty() && out.back().value("role", "") == "assistant") {
                // Merge consecutive assistant messages cleanly
                auto& prev = out.back();
                std::string prev_think = prev.value("reasoning_content", "");
                if (!rthink.empty()) {
                    prev["reasoning_content"] = prev_think.empty() ? rthink : (prev_think + "\n\n" + rthink);
                }
                std::string prev_txt = prev.value("content", "");
                if (!atxt.empty()) {
                    prev["content"] = prev_txt.empty() ? atxt : (prev_txt + "\n\n" + atxt);
                }
                if (!tcs.empty()) {
                    if (!prev.contains("tool_calls") || !prev["tool_calls"].is_array()) {
                        prev["tool_calls"] = nlohmann::json::array();
                    }
                    for (const auto& tc : tcs) prev["tool_calls"].push_back(tc);
                }
            } else {
                nlohmann::json am = {{"role", "assistant"}, {"content", atxt}};
                if (!rthink.empty()) am["reasoning_content"] = rthink;
                if (!tcs.empty()) am["tool_calls"] = tcs;
                if (m.contains("prefix") && m["prefix"].is_boolean()) am["prefix"] = m["prefix"];
                out.push_back(std::move(am));
            }

            last_assistant_call_ids.clear();
            const auto& cur_a = out.back();
            if (cur_a.contains("tool_calls") && cur_a["tool_calls"].is_array()) {
                for (const auto& tc : cur_a["tool_calls"]) {
                    if (tc.is_object()) last_assistant_call_ids.push_back(tc.value("id", ""));
                }
            }
            ++idx;
            continue;
        }

        // Any unknown role -> treat as user content safely (never throw!)
        seen_user = true;
        std::string utxt = extract_text_and_thinking(m);
        flush_pending_note_to_user(utxt);
        if (!out.empty() && out.back().value("role", "") == "user" && out.back()["content"].is_string()) {
            std::string prev = out.back()["content"].get<std::string>();
            out.back()["content"] = prev.empty() ? utxt : (prev + "\n\n" + utxt);
        } else {
            out.push_back({{"role", "user"}, {"content", utxt}});
        }
        ++idx;
    }

    // Trailing mid-chat system note with no following user message -> append or merge into user turn
    if (!pending_sys_note.empty()) {
        std::string utxt;
        flush_pending_note_to_user(utxt);
        if (!out.empty() && out.back().value("role", "") == "user" && out.back()["content"].is_string()) {
            std::string prev = out.back()["content"].get<std::string>();
            out.back()["content"] = prev.empty() ? utxt : (prev + "\n\n" + utxt);
        } else {
            out.push_back({{"role", "user"}, {"content", utxt}});
        }
    }

    // Drop trailing empty assistant messages when preparing a generation prompt
    if (add_generation_prompt) {
        while (!out.empty() && out.back().value("role", "") == "assistant" && assistant_is_empty(out.back())) {
            out.erase(out.end() - 1);
        }
    }

    // Ensure at least one user turn exists so `[INST]...[/INST]` is always well-formed
    bool any_non_sys = false;
    for (const auto& item : out) {
        if (item.value("role", "") != "system") { any_non_sys = true; break; }
    }
    if (!any_non_sys) {
        out.push_back({{"role", "user"}, {"content", ""}});
    }

    return out;
}

std::vector<EncodeSegment> NemoChonkChatEncoder::encode_segments(
    const nlohmann::json& messages,
    const nlohmann::json& tools,
    const ChatEncodeOptions& opts) const
{
    const auto [effort, think_on] = normalize_thinking_controls(opts.enable_thinking, opts.reasoning_effort);
    const nlohmann::json san = sanitize_messages(messages, opts.add_generation_prompt);
    const nlohmann::json norm_tools = normalize_tools(tools);

    std::vector<EncodeSegment> segs;
    auto sp = [&](const std::string& t) { if (!t.empty()) segs.push_back({t, true}); };
    auto dt = [&](const std::string& t) { if (!t.empty()) segs.push_back({t, false}); };

    // 1. BOS token `<s>`
    sp("<s>");

    size_t start_idx = 0;
    // 2. Optional `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`
    if (!san.empty() && san[0].value("role", "") == "system") {
        sp("[SYSTEM_PROMPT]");
        dt(san[0].value("content", ""));
        sp("[/SYSTEM_PROMPT]");
        start_idx = 1;
    }

    // 3. Optional `[AVAILABLE_TOOLS]<json>[/AVAILABLE_TOOLS]`
    if (norm_tools.is_array() && !norm_tools.empty()) {
        sp("[AVAILABLE_TOOLS]");
        dt(norm_tools.dump());
        sp("[/AVAILABLE_TOOLS]");
    }

    // 4. `[MODEL_SETTINGS]{"reasoning_effort": "<low|high|max>"}[/MODEL_SETTINGS]`
    sp("[MODEL_SETTINGS]");
    dt("{\"reasoning_effort\": \"" + effort + "\"}");
    sp("[/MODEL_SETTINGS]");

    // Find last user message index for `preserve_thinking`
    int last_user_idx = -1;
    for (size_t i = start_idx; i < san.size(); ++i) {
        if (san[i].value("role", "") == "user") last_user_idx = static_cast<int>(i);
    }

    // 5. Conversation turns
    for (size_t i = start_idx; i < san.size(); ++i) {
        const auto& m = san[i];
        const std::string role = m.value("role", "");

        if (role == "user") {
            sp("[INST]");
            if (m.contains("content") && m["content"].is_array()) {
                std::string text_buf;
                auto flush_txt = [&]() {
                    if (!text_buf.empty()) {
                        dt(text_buf);
                        text_buf.clear();
                    }
                };
                for (const auto& part : m["content"]) {
                    if (part.is_string()) {
                        text_buf += part.get<std::string>();
                    } else if (part.is_object()) {
                        const std::string pt = part.value("type", "");
                        if (pt == "image" || pt == "image_url") {
                            flush_txt();
                            sp("[IMG]");
                        } else if (part.contains("text") && part["text"].is_string()) {
                            text_buf += part["text"].get<std::string>();
                        }
                    }
                }
                flush_txt();
            } else {
                dt(extract_text_and_thinking(m));
            }
            sp("[/INST]");
        } else if (role == "assistant") {
            const bool include_think = opts.preserve_thinking || (static_cast<int>(i) > last_user_idx);
            std::string rthink;
            const std::string atxt = extract_text_and_thinking(m, &rthink);
            if (include_think && !rthink.empty()) {
                sp("[THINK]");
                dt(rthink);
                sp("[/THINK]");
            }
            if (!atxt.empty()) {
                dt(atxt);
            }
            if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                for (const auto& tc : m["tool_calls"]) {
                    if (!tc.is_object()) continue;
                    std::string fn_name;
                    std::string args_str = "{}";
                    if (tc.contains("function") && tc["function"].is_object()) {
                        const auto& fn = tc["function"];
                        fn_name = fn.value("name", "");
                        if (fn.contains("arguments")) {
                            if (fn["arguments"].is_string()) {
                                args_str = fn["arguments"].get<std::string>();
                                if (args_str.empty()) args_str = "{}";
                            } else {
                                args_str = fn["arguments"].dump();
                            }
                        }
                    } else {
                        fn_name = tc.value("name", "");
                        if (tc.contains("arguments")) {
                            args_str = tc["arguments"].is_string()
                                ? tc["arguments"].get<std::string>()
                                : tc["arguments"].dump();
                        }
                    }
                    sp("[TOOL_CALLS]");
                    dt(fn_name);
                    sp("[ARGS]");
                    dt(args_str);
                }
            }
            const bool is_prefix = m.contains("prefix") && m["prefix"].is_boolean() && m["prefix"].get<bool>();
            if (!is_prefix) {
                sp("</s>");
            }
        } else if (role == "tool") {
            sp("[TOOL_RESULTS]");
            dt(extract_text_and_thinking(m));
            sp("[/TOOL_RESULTS]");
        }
    }

    // 6. Generation prompt pre-fill when thinking is disabled (`reasoning_effort="none"` or `enable_thinking=false`)
    if (opts.add_generation_prompt && !think_on) {
        const std::string last_role = san.empty() ? "" : san.back().value("role", "");
        if (last_role == "user" || last_role == "tool") {
            sp("[THINK][/THINK]");
        }
    }

    return segs;
}

std::string NemoChonkChatEncoder::format_prompt(
    const nlohmann::json& messages,
    const nlohmann::json& tools,
    const ChatEncodeOptions& opts) const
{
    const auto segs = encode_segments(messages, tools, opts);
    std::string out;
    for (const auto& s : segs) out += s.text;
    return out;
}

std::vector<int64_t> NemoChonkChatEncoder::render_tokens(
    const nlohmann::json& messages,
    const nlohmann::json& tools,
    const ChatEncodeOptions& opts) const
{
    const auto segs = encode_segments(messages, tools, opts);
    std::vector<int64_t> ids;
    for (const auto& seg : segs) {
        auto piece = tok_.tokenize_segment(seg.text, seg.allow_special);
        ids.insert(ids.end(), piece.begin(), piece.end());
    }
    return ids;
}

size_t NemoChonkChatEncoder::system_prefix_len(const int64_t* ids, size_t n) const {
    if (!ids || n == 0) return 0;
    const int64_t inst_id = tok_.special_token_id("[INST]");
    if (inst_id < 0) return 0;
    for (size_t i = 0; i < n; ++i) {
        if (ids[i] == inst_id) return i;
    }
    return n;
}

int64_t NemoChonkChatEncoder::think_force_close_token_id(const Qwen4Tokenizer& tok) {
    const int64_t id = tok.special_token_id("[/THINK]");
    if (id >= 0) return id;
    if (tok.think_close_id() >= 0) return tok.think_close_id();
    return kDefaultThinkCloseTokenId;
}

std::vector<EncodeSegment> NemoChonkChatEncoder::forced_tool_segments(const std::string& forced_tool_name) {
    if (!forced_tool_name.empty()) {
        return {{"[TOOL_CALLS]", true}, {forced_tool_name, false}, {"[ARGS]", true}};
    }
    return {{"[TOOL_CALLS]", true}};
}

// ============================================================================
// NemoChonkStreamParser & parse_nemochonk_response
// ============================================================================

NemoChonkStreamParser::NemoChonkStreamParser(
    bool start_in_think,
    std::string id_prefix,
    bool parse_tools,
    int max_tools)
    : mode_(Mode::Init),
      start_in_think_(start_in_think),
      id_prefix_(std::move(id_prefix)),
      parse_tools_(parse_tools),
      max_tools_(max_tools)
{}

void NemoChonkStreamParser::step(NemoChonkStreamDelta& out, bool finishing) {
    static constexpr std::string_view kThinkOpen  = "[THINK]";
    static constexpr std::string_view kThinkClose = "[/THINK]";
    static constexpr std::string_view kToolCalls  = "[TOOL_CALLS]";
    static constexpr std::string_view kCallId     = "[CALL_ID]";
    static constexpr std::string_view kArgs       = "[ARGS]";
    static constexpr std::string_view kEos        = "</s>";

    while (!buf_.empty()) {
        // Strip trailing/embedded EOS marker `</s>` if decoded without skip_special_tokens
        if (mode_ == Mode::Init) {
            if (buf_.rfind(kThinkOpen, 0) == 0) {
                buf_.erase(0, kThinkOpen.size());
                mode_ = Mode::Thinking;
                continue;
            }
            if (!finishing && kThinkOpen.substr(0, std::min(buf_.size(), kThinkOpen.size())) == buf_) {
                return; // wait to see if `[THINK]` completes
            }
            mode_ = start_in_think_ ? Mode::Thinking : Mode::Content;
            continue;
        }

        if (mode_ == Mode::Thinking) {
            // Strip redundant leading `[THINK]` if pre-filled + echoed
            if (buf_.rfind(kThinkOpen, 0) == 0) {
                buf_.erase(0, kThinkOpen.size());
                continue;
            }
            const size_t close_pos = buf_.find(kThinkClose);
            if (close_pos != std::string::npos) {
                if (close_pos > 0) out.reasoning_delta.append(buf_, 0, close_pos);
                buf_.erase(0, close_pos + kThinkClose.size());
                mode_ = Mode::Content;
                continue;
            }
            // Also transition cleanly if `[TOOL_CALLS]` appears directly (e.g. unclosed think)
            if (parse_tools_) {
                const size_t tc_pos = buf_.find(kToolCalls);
                if (tc_pos != std::string::npos) {
                    if (tc_pos > 0) out.reasoning_delta.append(buf_, 0, tc_pos);
                    buf_.erase(0, tc_pos + kToolCalls.size());
                    cur_tool_name_.clear();
                    cur_call_id_.clear();
                    mode_ = Mode::ToolHeader;
                    continue;
                }
            }
            if (finishing) {
                const size_t eos_pos = buf_.find(kEos);
                const size_t take = (eos_pos == std::string::npos) ? buf_.size() : eos_pos;
                if (take > 0) out.reasoning_delta.append(buf_, 0, take);
                buf_.clear();
                return;
            }
            std::vector<std::string_view> watch = {kThinkClose, kThinkOpen, kEos};
            if (parse_tools_) watch.push_back(kToolCalls);
            const size_t hold = longest_marker_suffix(buf_, watch);
            const size_t emit_len = buf_.size() - hold;
            if (emit_len > 0) {
                out.reasoning_delta.append(buf_, 0, emit_len);
                buf_.erase(0, emit_len);
            }
            return;
        }

        if (mode_ == Mode::Content) {
            // Handle explicit `[THINK]...[/THINK]` block emitted after `start_in_think == false`
            const size_t think_pos = buf_.find(kThinkOpen);
            const size_t tc_pos = parse_tools_ ? buf_.find(kToolCalls) : std::string::npos;
            const size_t eos_pos = buf_.find(kEos);

            size_t earliest = std::string::npos;
            int which = 0; // 1=think, 2=tool, 3=eos
            if (think_pos != std::string::npos) { earliest = think_pos; which = 1; }
            if (tc_pos != std::string::npos && (earliest == std::string::npos || tc_pos < earliest)) {
                earliest = tc_pos; which = 2;
            }
            if (eos_pos != std::string::npos && (earliest == std::string::npos || eos_pos < earliest)) {
                earliest = eos_pos; which = 3;
            }

            if (which == 1) {
                if (earliest > 0) out.content_delta.append(buf_, 0, earliest);
                buf_.erase(0, earliest + kThinkOpen.size());
                mode_ = Mode::Thinking;
                continue;
            }
            if (which == 2) {
                if (earliest > 0) out.content_delta.append(buf_, 0, earliest);
                buf_.erase(0, earliest + kToolCalls.size());
                cur_tool_name_.clear();
                cur_call_id_.clear();
                mode_ = Mode::ToolHeader;
                continue;
            }
            if (which == 3) {
                if (earliest > 0) out.content_delta.append(buf_, 0, earliest);
                buf_.clear();
                return;
            }

            if (finishing) {
                out.content_delta += buf_;
                buf_.clear();
                return;
            }
            std::vector<std::string_view> watch = {kThinkOpen, kEos};
            if (parse_tools_) watch.push_back(kToolCalls);
            const size_t hold = longest_marker_suffix(buf_, watch);
            const size_t emit_len = buf_.size() - hold;
            if (emit_len > 0) {
                out.content_delta.append(buf_, 0, emit_len);
                buf_.erase(0, emit_len);
            }
            return;
        }

        if (mode_ == Mode::ToolHeader) {
            const size_t args_pos = buf_.find(kArgs);
            if (args_pos != std::string::npos) {
                const std::string_view hdr(buf_.data(), args_pos);
                const size_t cid_pos = hdr.find(kCallId);
                if (cid_pos != std::string_view::npos) {
                    cur_tool_name_ = strip_ws(hdr.substr(0, cid_pos));
                    cur_call_id_ = strip_ws(hdr.substr(cid_pos + kCallId.size()));
                } else {
                    cur_tool_name_ = strip_ws(hdr);
                    cur_call_id_.clear();
                }
                buf_.erase(0, args_pos + kArgs.size());
                mode_ = Mode::ToolArgs;
                continue;
            }
            // Fallback: Mistral v3/Nemo JSON array `[TOOL_CALLS][{"name":..., "arguments":...}]` without `[ARGS]`
            const std::string trimmed = lstrip_ws(buf_);
            if (!trimmed.empty() && trimmed.front() == '[') {
                const size_t jend = find_complete_json_end(buf_, 0);
                if (jend != std::string_view::npos) {
                    try {
                        auto arr = nlohmann::json::parse(buf_.substr(0, jend));
                        if (arr.is_array()) {
                            for (const auto& item : arr) {
                                if (max_tools_ > 0 && call_idx_ >= max_tools_) break;
                                if (!item.is_object()) continue;
                                std::string fn = item.value("name", "");
                                if (fn.empty() && item.contains("function") && item["function"].is_object()) {
                                    fn = item["function"].value("name", "");
                                }
                                if (fn.empty()) continue;
                                std::string cid = item.value("id", "");
                                if (cid.empty()) cid = id_prefix_ + std::to_string(++call_idx_);
                                else ++call_idx_;
                                std::string a_str = "{}";
                                if (item.contains("arguments")) {
                                    a_str = item["arguments"].is_string()
                                        ? item["arguments"].get<std::string>()
                                        : item["arguments"].dump();
                                }
                                out.tool_calls.push_back({std::move(cid), std::move(fn), std::move(a_str)});
                            }
                        }
                    } catch (...) {}
                    buf_.erase(0, jend);
                    mode_ = Mode::Content;
                    continue;
                }
            }
            if (finishing) {
                buf_.clear();
                mode_ = Mode::Content;
            }
            return;
        }

        if (mode_ == Mode::ToolArgs) {
            const size_t jend = find_complete_json_end(buf_, 0);
            if (jend != std::string_view::npos) {
                std::string json_args = strip_ws(std::string_view(buf_.data(), jend));
                // Check for optional trailing `[CALL_ID]<id>` only if present right before next marker/EOS
                buf_.erase(0, jend);
                if (!cur_tool_name_.empty() && (max_tools_ <= 0 || call_idx_ < max_tools_)) {
                    ++call_idx_;
                    std::string cid = cur_call_id_.empty()
                        ? (id_prefix_ + std::to_string(call_idx_))
                        : cur_call_id_;
                    out.tool_calls.push_back({std::move(cid), cur_tool_name_, std::move(json_args)});
                }
                cur_tool_name_.clear();
                cur_call_id_.clear();
                // Skip leading whitespace before another `[TOOL_CALLS]` or `</s>`
                size_t ws = 0;
                while (ws < buf_.size() && (buf_[ws] == ' ' || buf_[ws] == '\t' || buf_[ws] == '\n' || buf_[ws] == '\r')) ++ws;
                if (ws > 0 && ws < buf_.size() &&
                    (buf_.compare(ws, kToolCalls.size(), kToolCalls) == 0 ||
                     buf_.compare(ws, kEos.size(), kEos) == 0)) {
                    buf_.erase(0, ws);
                }
                mode_ = Mode::Content;
                continue;
            }
            if (finishing) {
                // Truncated JSON on max_tokens cutoff: discard incomplete partial call cleanly (never emit corrupt JSON)
                buf_.clear();
                cur_tool_name_.clear();
                cur_call_id_.clear();
                mode_ = Mode::Content;
            }
            return;
        }
    }
}

NemoChonkStreamDelta NemoChonkStreamParser::feed(std::string_view delta) {
    NemoChonkStreamDelta out;
    if (!delta.empty()) buf_.append(delta.data(), delta.size());
    step(out, /*finishing=*/false);
    return out;
}

NemoChonkStreamDelta NemoChonkStreamParser::finish(std::string_view tail_delta) {
    NemoChonkStreamDelta out;
    if (!tail_delta.empty()) buf_.append(tail_delta.data(), tail_delta.size());
    step(out, /*finishing=*/true);
    return out;
}

ParsedNemoChonkResponse parse_nemochonk_response(
    std::string_view raw_text,
    bool start_in_think,
    const std::string& id_prefix,
    bool parse_tools,
    int max_tools)
{
    NemoChonkStreamParser parser(start_in_think, id_prefix, parse_tools, max_tools);
    auto d1 = parser.feed(raw_text);
    auto d2 = parser.finish();

    ParsedNemoChonkResponse res;
    res.reasoning_content = std::move(d1.reasoning_delta);
    res.reasoning_content += d2.reasoning_delta;
    res.content = std::move(d1.content_delta);
    res.content += d2.content_delta;
    res.tool_calls = std::move(d1.tool_calls);
    for (auto& tc : d2.tool_calls) res.tool_calls.push_back(std::move(tc));
    return res;
}

// ============================================================================
// MistralGaaDLiteDrafter
// ============================================================================

MistralGaaDLiteDrafter::MistralGaaDLiteDrafter(
    std::vector<MistralGaaDToolDef> tools,
    EncodeFn encode,
    std::string forced_tool_name,
    bool enabled)
    : tools_(std::move(tools)),
      encode_(std::move(encode)),
      forced_tool_name_(std::move(forced_tool_name)),
      enabled_(enabled)
{}

std::vector<MistralGaaDToolDef> MistralGaaDLiteDrafter::extract_tools(const nlohmann::json& tools) {
    std::vector<MistralGaaDToolDef> out;
    if (!tools.is_array()) return out;

    for (const auto& tool : tools) {
        if (!tool.is_object()) continue;
        const nlohmann::json* fn = &tool;
        if (tool.contains("function") && tool["function"].is_object()) fn = &tool["function"];

        MistralGaaDToolDef def;
        def.name = fn->value("name", "");
        if (def.name.empty()) continue;

        const nlohmann::json* schema = nullptr;
        if (fn->contains("parameters") && (*fn)["parameters"].is_object()) {
            schema = &(*fn)["parameters"];
        } else if (fn->contains("input_schema") && (*fn)["input_schema"].is_object()) {
            schema = &(*fn)["input_schema"];
        }
        if (schema) {
            const nlohmann::json props =
                (schema->contains("properties") && (*schema)["properties"].is_object())
                    ? (*schema)["properties"]
                    : nlohmann::json::object();

            auto add_param = [&](const std::string& pname, bool is_req) {
                if (pname.empty()) return;
                for (const auto& existing : def.params) {
                    if (existing.name == pname) return;
                }
                std::string ptype;
                if (props.contains(pname)) ptype = infer_json_schema_type(props[pname]);
                def.params.push_back({pname, std::move(ptype), is_req});
            };

            if (schema->contains("required") && (*schema)["required"].is_array()) {
                for (const auto& r : (*schema)["required"]) {
                    if (r.is_string()) add_param(r.get<std::string>(), true);
                }
            }
            for (auto it = props.begin(); it != props.end(); ++it) {
                add_param(it.key(), false);
            }
        }
        out.push_back(std::move(def));
    }
    return out;
}

const MistralGaaDToolDef* MistralGaaDLiteDrafter::find_tool(std::string_view name) const {
    for (const auto& t : tools_) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

const MistralGaaDToolDef* MistralGaaDLiteDrafter::tool_for_prefix(std::string_view prefix) const {
    if (prefix.empty()) {
        if (!forced_tool_name_.empty()) return find_tool(forced_tool_name_);
        if (tools_.size() == 1) return &tools_[0];
        return nullptr;
    }
    if (!forced_tool_name_.empty()) {
        const auto* forced = find_tool(forced_tool_name_);
        if (forced && forced->name.size() >= prefix.size() &&
            std::string_view(forced->name).substr(0, prefix.size()) == prefix) {
            return forced;
        }
        return nullptr;
    }
    const MistralGaaDToolDef* matched = nullptr;
    for (const auto& t : tools_) {
        if (t.name.size() >= prefix.size() &&
            std::string_view(t.name).substr(0, prefix.size()) == prefix) {
            if (matched) return nullptr;
            matched = &t;
        }
    }
    return matched;
}

namespace {

static std::string key_opening_for_param(const MistralGaaDParam& p, char lead) {
    std::string out;
    out.push_back(lead);
    out += "\"" + p.name + "\":";
    if (p.type == "string") out.push_back('"');
    else if (p.type == "object") out.push_back('{');
    else if (p.type == "array") out.push_back('[');
    return out;
}

// Parse a partial top-level JSON object inside `[ARGS]{...}` to determine if `json_tail`
// ends right at a completed top-level key's value boundary (string `"..."`, object `{...}`,
// array `[...]`, or boolean `true`/`false`/`null`). Numbers have ambiguous length until the
// model emits `,` or `}`, so bare digits never trigger premature jump-forward.
struct PartialJsonObjectState {
    bool at_value_end = false;
    bool after_comma = false;
    std::vector<std::string> emitted_keys;
};

static PartialJsonObjectState inspect_partial_json_args(std::string_view s) {
    PartialJsonObjectState st;
    if (s.empty() || s.front() != '{') return st;

    size_t i = 1;
    auto skip_ws = [&]() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    };

    auto parse_string = [&](std::string* out_val) -> bool {
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        std::string acc;
        bool esc = false;
        while (i < s.size()) {
            const char c = s[i++];
            if (esc) {
                acc.push_back(c);
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                if (out_val) *out_val = std::move(acc);
                return true;
            } else {
                acc.push_back(c);
            }
        }
        return false; // unclosed string (or ended right after `\"`!)
    };

    while (i < s.size()) {
        skip_ws();
        if (i >= s.size()) break;
        if (s[i] == '}') return {}; // already closed object -> no further draft

        std::string key;
        if (!parse_string(&key)) return {};
        skip_ws();
        if (i >= s.size() || s[i] != ':') return {};
        ++i;
        skip_ws();
        if (i >= s.size()) return {};

        st.emitted_keys.push_back(std::move(key));

        // Parse top-level value
        const char vc = s[i];
        bool unambiguous_end = false;
        if (vc == '"') {
            if (!parse_string(nullptr)) return {};
            unambiguous_end = true;
        } else if (vc == '{' || vc == '[') {
            const size_t vend = find_complete_json_end(s, i);
            if (vend == std::string_view::npos) return {};
            i = vend;
            unambiguous_end = true;
        } else if (s.compare(i, 4, "true") == 0) {
            i += 4;
            unambiguous_end = true;
        } else if (s.compare(i, 5, "false") == 0) {
            i += 5;
            unambiguous_end = true;
        } else if (s.compare(i, 4, "null") == 0) {
            i += 4;
            unambiguous_end = true;
        } else {
            // Number: scan until `,` or `}`; if still at end of buffer, number may have more digits!
            size_t num_start = i;
            while (i < s.size() && s[i] != ',' && s[i] != '}' &&
                   s[i] != ' ' && s[i] != '\t' && s[i] != '\n' && s[i] != '\r') {
                ++i;
            }
            if (i == num_start) return {};
            unambiguous_end = false;
        }

        if (i == s.size()) {
            st.at_value_end = unambiguous_end;
            return st;
        }
        skip_ws();
        if (i == s.size()) {
            st.at_value_end = true; // trailing whitespace after number/value finishes it
            return st;
        }
        if (s[i] == ',') {
            ++i;
            if (i == s.size()) {
                st.after_comma = true;
                return st;
            }
            continue;
        }
        return {};
    }
    return {};
}

} // namespace

MistralGaaDLiteDrafter::Candidate MistralGaaDLiteDrafter::candidate(std::string_view tail) const {
    static constexpr std::string_view kTC   = "[TOOL_CALLS]";
    static constexpr std::string_view kCID  = "[CALL_ID]";
    static constexpr std::string_view kARGS = "[ARGS]";

    const size_t tc_pos = tail.rfind(kTC);
    if (tc_pos == std::string_view::npos) return {};

    const std::string_view after_tc = tail.substr(tc_pos + kTC.size());
    const size_t args_pos = after_tc.find(kARGS);

    auto first_json_step = [](const MistralGaaDToolDef& tool) -> std::string {
        if (tool.params.empty()) return "{}";
        if (tool.params[0].required || tool.params.size() == 1) {
            return key_opening_for_param(tool.params[0], '{');
        }
        return "{";
    };

    if (args_pos == std::string_view::npos) {
        // Still inside `[TOOL_CALLS]<partial_name>` before `[ARGS]`
        if (after_tc.find(kCID) != std::string_view::npos) return {};
        const MistralGaaDToolDef* tool = tool_for_prefix(after_tc);
        if (!tool) return {};
        return {
            tool->name.substr(after_tc.size()) + std::string(kARGS) + first_json_step(*tool),
            std::string(after_tc)
        };
    }

    std::string_view hdr = after_tc.substr(0, args_pos);
    const size_t cid_pos = hdr.find(kCID);
    if (cid_pos != std::string_view::npos) hdr = hdr.substr(0, cid_pos);
    const std::string tool_name = strip_ws(hdr);
    const MistralGaaDToolDef* tool = find_tool(tool_name);
    if (!tool) return {};

    const std::string_view json_tail = after_tc.substr(args_pos + kARGS.size());
    if (json_tail.empty()) {
        return {first_json_step(*tool), std::string(kARGS)};
    }
    if (json_tail == "{") {
        if (tool->params.empty()) return {"}", "{"};
        if (tool->params[0].required || tool->params.size() == 1) {
            return {key_opening_for_param(tool->params[0], '{').substr(1), "{"};
        }
        return {};
    }

    const PartialJsonObjectState pst = inspect_partial_json_args(json_tail);
    if (!pst.at_value_end && !pst.after_comma) return {};

    // Verify emitted keys match the declared prefix in order
    if (pst.emitted_keys.size() > tool->params.size()) return {};
    for (size_t i = 0; i < pst.emitted_keys.size(); ++i) {
        if (pst.emitted_keys[i] != tool->params[i].name) return {};
    }

    const std::string anchor(1, json_tail.back());
    if (pst.emitted_keys.size() == tool->params.size()) {
        // All declared parameters have been emitted -> close JSON object `}`
        if (pst.after_comma) return {};
        return {"}", anchor};
    }

    const MistralGaaDParam& next_p = tool->params[pst.emitted_keys.size()];
    if (pst.after_comma) {
        if (!next_p.required && (pst.emitted_keys.size() + 1 < tool->params.size())) return {};
        return {key_opening_for_param(next_p, ',').substr(1), anchor};
    }
    if (!next_p.required) return {};
    return {key_opening_for_param(next_p, ','), anchor};
}

std::vector<int> MistralGaaDLiteDrafter::encode_suffix(
    const std::string& suffix,
    const std::string& anchor) const
{
    if (!encode_) return {};
    std::vector<int> alone = encode_(suffix);
    if (alone.empty() || anchor.empty()) return alone;
    std::vector<int> pre = encode_(anchor);
    if (pre.empty()) return alone;
    std::string combined;
    combined.reserve(anchor.size() + suffix.size());
    combined += anchor;
    combined += suffix;
    std::vector<int> full = encode_(combined);
    if (full.size() > pre.size() &&
        std::equal(pre.begin(), pre.end(), full.begin())) {
        return std::vector<int>(full.begin() + static_cast<std::ptrdiff_t>(pre.size()), full.end());
    }
    return alone;
}

std::string MistralGaaDLiteDrafter::draft_text(std::string_view tail) const {
    if (!enabled_) return {};
    return candidate(tail).suffix;
}

std::vector<int64_t> MistralGaaDLiteDrafter::draft(std::string_view tail, int max_draft, int64_t seq_len) {
    if (!enabled_ || max_draft <= 0 || !encode_) return {};
    if (cooldown_active_ && seq_len == cooldown_seq_len_ && tail == cooldown_tail_) {
        return {};
    }
    const Candidate cand = candidate(tail);
    if (cand.suffix.empty()) return {};
    std::vector<int> ids = encode_suffix(cand.suffix, cand.anchor);
    if (ids.empty()) return {};

    const size_t limit = static_cast<size_t>(
        std::min({max_draft, kMaxDraftTokens, static_cast<int>(ids.size())}));
    if (limit == 0) return {};
    if (ids.size() > limit) ids.resize(limit);

    last_seq_len_ = seq_len;
    last_tail_ = std::string(tail);
    return std::vector<int64_t>(ids.begin(), ids.end());
}

void MistralGaaDLiteDrafter::observe(int64_t seq_len, int accepted_drafts) {
    if (accepted_drafts <= 0) {
        cooldown_active_ = true;
        cooldown_seq_len_ = seq_len;
        cooldown_tail_ = (last_seq_len_ == seq_len) ? last_tail_ : std::string{};
    } else {
        cooldown_active_ = false;
        cooldown_seq_len_ = 0;
        cooldown_tail_.clear();
    }
}

} // namespace hf::nemochonk
