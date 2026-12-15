#include "chat_encoder.hpp"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <unordered_map>

namespace hf {

namespace {

static std::string lstrip_ws(std::string s) {
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    return s.substr(i);
}

static std::string rstrip_ws(std::string s) {
    size_t e = s.size();
    while (e > 0 && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n' || s[e - 1] == '\r')) --e;
    return s.substr(0, e);
}

static std::string strip_ws(std::string s) {
    return rstrip_ws(lstrip_ws(std::move(s)));
}

// Convert a message content value (string OR array of blocks) to plain text.
// Array blocks: parts are concatenated in order with no separator, exactly as
// v0.2.5 rendered text-only arrays, so text-only prompts stay token-identical
// (prefix-ring / session-resume hits, golden tests). image/video/audio parts
// contribute a one-pad placeholder scaffold; the server replaces a visual
// block with a {type: nefon_visual_placeholder} part carrying the real pad
// count once the media is decoded.
static std::string json_to_text(const nlohmann::json& v) {
    if (v.is_null()) return "";
    if (v.is_string()) return v.get<std::string>();
    if (v.is_array()) {
        std::string acc;
        for (const auto& part : v) {
            if (part.is_string()) acc += part.get<std::string>();
            else if (part.is_object() && part.contains("text") && part["text"].is_string()) {
                acc += part["text"].get<std::string>();
            } else if (part.is_object()) {
                const std::string t = part.value("type", "");
                if (t == "image" || t == "image_url") {
                    acc += "<|vision_start|><|image_pad|><|vision_end|>";
                } else if (t == "video" || t == "video_url") {
                    acc += "<|vision_start|><|video_pad|><|vision_end|>";
                } else if (t == "audio" || t == "audio_url") {
                    acc += "<|audio_start|><|audio_pad|><|audio_end|>";
                }
            }
        }
        return acc;
    }
    return v.dump();
}

// Emit a multimodal placeholder string safely: ONLY the 7 exact vision/audio
// control tokens are tokenized with allow_special=true; timestamps (e.g.
// "<0.5 seconds>") and any other text stay ordinary text (dt) so chat control
// tokens like <|im_end|> can never be injected through user content.
template <typename SpFn, typename DtFn>
static void emit_multimodal_placeholder(const std::string& ph, SpFn&& sp, DtFn&& dt) {
    static constexpr const char* kVisionTokens[] = {
        "<|vision_start|>", "<|vision_end|>",
        "<|image_pad|>", "<|video_pad|>",
        "<|audio_start|>", "<|audio_pad|>", "<|audio_end|>"
    };
    size_t pos = 0;
    while (pos < ph.size()) {
        size_t best_pos = std::string::npos;
        size_t best_len = 0;
        for (const char* tok : kVisionTokens) {
            size_t found = ph.find(tok, pos);
            if (found != std::string::npos && (best_pos == std::string::npos || found < best_pos)) {
                best_pos = found;
                best_len = std::char_traits<char>::length(tok);
            }
        }
        if (best_pos == std::string::npos) {
            dt(ph.substr(pos));
            break;
        }
        if (best_pos > pos) {
            dt(ph.substr(pos, best_pos - pos));
        }
        sp(ph.substr(best_pos, best_len));
        pos = best_pos + best_len;
    }
}

} // namespace

std::string Qwen4ChatEncoder::normalize_thinking_controls(
    std::optional<bool> enable_thinking,
    const std::string& reasoning_effort
) {
    // Normalize OpenAI/omp aliases -> exact Qwen4 levels (off/low/high/xhigh)
    std::string re = reasoning_effort;
    if (re == "none")    re = "off";
    if (re == "minimal") re = "low";
    if (re == "medium")  re = "high";
    if (re == "max")     re = "xhigh";

    if (!re.empty() && re != "off" && re != "low" && re != "high" && re != "xhigh") {
        throw std::runtime_error("Unsupported reasoning_effort: " + re);
    }

    if (!enable_thinking.has_value()) {
        return re.empty() ? "high" : re;
    }
    if (*enable_thinking == false) {
        return "off";
    }
    // enable_thinking == true
    if (re == "off") {
        return "off";
    }
    return re.empty() ? "high" : re;
}

static nlohmann::json reorder_tool_results(const nlohmann::json& messages) {
    // Faithful port of encoding_qwen4.py::_reorder_tool_results:
    // Reorder each run of consecutive `tool` messages to match the preceding
    // assistant's `tool_calls` order by `tool_call_id == tool_calls[].id`.
    // Runs with missing/unknown ids are left untouched; side-effect free and idempotent.
    nlohmann::json out = nlohmann::json::array();
    std::unordered_map<std::string, size_t> id_index;

    auto extract_id = [](const nlohmann::json& obj, const char* primary, const char* fallback) -> std::string {
        const nlohmann::json* v = nullptr;
        if (obj.contains(primary) && !obj[primary].is_null()) v = &obj[primary];
        else if (fallback && obj.contains(fallback) && !obj[fallback].is_null()) v = &obj[fallback];
        if (!v) return "";
        if (v->is_string()) return v->get<std::string>();
        return v->dump();
    };

    const size_t n = messages.size();
    size_t i = 0;
    while (i < n) {
        const auto& m = messages[i];
        const std::string role = m.value("role", "");
        if (role == "assistant") {
            id_index.clear();
            if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                const auto& tcs = m["tool_calls"];
                for (size_t pos = 0; pos < tcs.size(); ++pos) {
                    if (!tcs[pos].is_object()) continue;
                    std::string cid = extract_id(tcs[pos], "id", "call_id");
                    if (!cid.empty() && !id_index.count(cid)) {
                        id_index.emplace(std::move(cid), pos);
                    }
                }
            }
            out.push_back(m);
            ++i;
            continue;
        }
        if (role != "tool") {
            out.push_back(m);
            ++i;
            continue;
        }

        struct RunItem {
            size_t pos;
            size_t orig;
            const nlohmann::json* msg;
        };
        std::vector<RunItem> run;
        bool unresolved = false;
        size_t off = 0;
        while (i < n && messages[i].value("role", "") == "tool") {
            const auto& tm = messages[i];
            std::string cid = extract_id(tm, "tool_call_id", "id");
            auto it = cid.empty() ? id_index.end() : id_index.find(cid);
            if (it == id_index.end()) {
                unresolved = true;
                run.push_back({0, off, &tm});
            } else {
                run.push_back({it->second, off, &tm});
            }
            ++off;
            ++i;
        }
        if (!unresolved) {
            std::stable_sort(run.begin(), run.end(), [](const RunItem& a, const RunItem& b) {
                if (a.pos != b.pos) return a.pos < b.pos;
                return a.orig < b.orig;
            });
        }
        for (const auto& item : run) {
            out.push_back(*item.msg);
        }
    }
    return out;
}

std::vector<EncodeSegment> Qwen4ChatEncoder::encode_segments(
    const nlohmann::json& messages,
    const nlohmann::json& tools,
    const ChatEncodeOptions& opts
) const {
    const std::string eff = normalize_thinking_controls(opts.enable_thinking, opts.reasoning_effort);

    nlohmann::json msgs = nlohmann::json::array();
    // Prepend Qwen4 reasoning effort system instruction (matches encoding_qwen4.py exactly!)
    msgs.push_back({{"role", "system"}, {"content", "Reasoning effort is set to " + eff + "."}});

    for (const auto& m : messages) {
        nlohmann::json mc = m;
        if (mc.value("role", "") == "developer") mc["role"] = "system";
        if (!mc.contains("reasoning_content") && mc.contains("reasoning")) {
            mc["reasoning_content"] = mc["reasoning"];
        }
        msgs.push_back(std::move(mc));
    }

    msgs = reorder_tool_results(msgs);

    if (!opts.preserve_thinking) {
        int last_user = -1;
        for (int i = static_cast<int>(msgs.size()) - 1; i >= 0; --i) {
            if (msgs[i].value("role", "") == "user") { last_user = i; break; }
        }
        for (int i = 0; i < last_user; ++i) {
            if (msgs[i].value("role", "") == "assistant") {
                msgs[i]["reasoning_content"] = "";
            }
        }
    }

    const bool has_tools = tools.is_array() && !tools.empty();
    int tools_target = has_tools ? 0 : -1;

    std::vector<EncodeSegment> segs;
    auto sp = [&](const std::string& t) { segs.push_back({t, true}); };
    auto dt = [&](const std::string& t) { if (!t.empty()) segs.push_back({t, false}); };

    for (size_t i = 0; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        const std::string role = m.value("role", "");
        const std::string content = m.contains("content") ? json_to_text(m["content"]) : "";

        if (role == "system") {
            sp("<|im_start|>system\n");
            dt(content);
            if (static_cast<int>(i) == tools_target) {
                if (!content.empty()) sp("\n\n");
                sp("# Tools\n\n"
                   "You may call one or more functions to assist with the user query.\n\n"
                   "You are provided with function signatures within <tools></tools> XML tags:\n"
                   "<tools>\n");
                for (const auto& t : tools) {
                    dt(t.dump());
                    sp("\n");
                }
                sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n");
                dt("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
                sp("</tool_call>");
            }
            sp("<|im_end|>\n");
        } else if (role == "user") {
            sp("<|im_start|>user\n");
            if (m.contains("content") && m["content"].is_array()) {
                // Consecutive ordinary text parts share ONE segment: BPE is not
                // compositional across segment boundaries, so emitting each part on
                // its own would change the tokens of a text-only prompt. With this,
                // a text-only array renders token-identically to v0.2.5 and to the
                // same text as a plain string.
                std::string text;
                auto flush = [&]() {
                    if (!text.empty()) {
                        dt(text);
                        text.clear();
                    }
                };
                for (const auto& part : m["content"]) {
                    if (part.is_string()) {
                        text += part.get<std::string>();
                    } else if (part.is_object()) {
                        const std::string t = part.value("type", "");
                        if (t == "nefon_visual_placeholder" && part.contains("text") && part["text"].is_string()) {
                            flush();
                            emit_multimodal_placeholder(part["text"].get<std::string>(), sp, dt);
                        } else if (part.contains("text") && part["text"].is_string()) {
                            // Plain user text stays ordinary (allow_special=false) so user
                            // input cannot inject <|im_end|>, <|im_start|> or <tool_call>.
                            text += part["text"].get<std::string>();
                        } else if (t == "image" || t == "image_url") {
                            flush();
                            sp("<|vision_start|><|image_pad|><|vision_end|>");
                        } else if (t == "video" || t == "video_url") {
                            flush();
                            sp("<|vision_start|><|video_pad|><|vision_end|>");
                        } else if (t == "audio" || t == "audio_url") {
                            flush();
                            sp("<|audio_start|><|audio_pad|><|audio_end|>");
                        }
                    }
                }
                flush();
            } else {
                dt(content);
            }
            sp("<|im_end|>\n");
        } else if (role == "tool") {
            sp("<|im_start|>tool\n");
            dt(content);
            sp("\n<|im_end|>\n");
        } else if (role == "assistant") {
            sp("<|im_start|>assistant\n");
            std::string rc = m.contains("reasoning_content") ? strip_ws(json_to_text(m["reasoning_content"])) : "";
            sp("<think>");
            dt(rc);
            sp("</think>");
            dt(strip_ws(content));
            if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                for (const auto& tc : m["tool_calls"]) {
                    std::string fn_name;
                    nlohmann::json args_raw;
                    if (tc.contains("function") && tc["function"].is_object()) {
                        fn_name = tc["function"].value("name", "");
                        args_raw = tc["function"].value("arguments", nlohmann::json::object());
                    } else {
                        fn_name = tc.value("name", "");
                        args_raw = tc.value("arguments", nlohmann::json::object());
                    }
                    // Parse arguments with ordered_json so key order matches the model's emission
                    // order instead of alphabetical sorting, preserving KV prefix cache / session-resume.
                    nlohmann::ordered_json args = nlohmann::ordered_json::object();
                    if (args_raw.is_string()) {
                        std::string as = strip_ws(args_raw.get<std::string>());
                        if (!as.empty()) {
                            try {
                                args = nlohmann::ordered_json::parse(as);
                            } catch (...) {
                                args = nlohmann::ordered_json::object();
                            }
                        }
                    } else if (args_raw.is_object()) {
                        try {
                            args = nlohmann::ordered_json::parse(args_raw.dump());
                        } catch (...) {
                            args = nlohmann::ordered_json::object();
                        }
                    }
                    std::string body = "<function=" + fn_name + ">\n";
                    if (args.is_object()) {
                        for (auto it = args.begin(); it != args.end(); ++it) {
                            body += "<parameter=" + it.key() + ">\n";
                            body += it.value().is_string()
                                ? it.value().get<std::string>()
                                : it.value().dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
                            body += "\n</parameter>\n";
                        }
                    }
                    body += "</function>\n";
                    sp("<tool_call>\n");
                    dt(body);
                    sp("</tool_call>");
                }
            }
            sp("<|im_end|>\n");
        }
    }

    if (opts.add_generation_prompt) {
        sp("<|im_start|>assistant\n<think>");
        if (eff == "off") {
            sp("</think>");
        }
    }

    return segs;
}

std::vector<int64_t> Qwen4ChatEncoder::render_tokens(
    const nlohmann::json& messages,
    const nlohmann::json& tools,
    const ChatEncodeOptions& opts
) const {
    auto segs = encode_segments(messages, tools, opts);
    std::vector<int64_t> ids;
    for (const auto& seg : segs) {
        auto piece = tok_.tokenize_segment(seg.text, seg.allow_special);
        ids.insert(ids.end(), piece.begin(), piece.end());
    }
    return ids;
}

size_t Qwen4ChatEncoder::system_prefix_len(const int64_t* ids, size_t n) const {
    const auto hdr = tok_.tokenize_segment("<|im_start|>system\n", true);
    const auto end = tok_.tokenize_segment("<|im_end|>\n", true);
    size_t pos = 0;
    while (pos + hdr.size() <= n && std::equal(hdr.begin(), hdr.end(), ids + pos)) {
        const int64_t* e = std::find(ids + pos, ids + n, tok_.im_end_id());
        if (e == ids + n) break;
        pos = static_cast<size_t>(e - ids) + 1;
        if (pos < n && end.size() > 1 && ids[pos] == end[1]) ++pos;
    }
    return pos;
}

static std::string infer_schema_type(const nlohmann::json& schema) {
    if (!schema.is_object()) return "";
    if (schema.contains("type")) {
        const auto& t = schema["type"];
        if (t.is_string()) {
            std::string s = t.get<std::string>();
            std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            return s;
        }
        if (t.is_array()) {
            for (const auto& item : t) {
                if (item.is_string() && item.get<std::string>() != "null") {
                    std::string s = item.get<std::string>();
                    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                    return s;
                }
            }
            return "null";
        }
    }
    for (const char* uk : {"anyOf", "oneOf"}) {
        if (schema.contains(uk) && schema[uk].is_array()) {
            for (const auto& choice : schema[uk]) {
                std::string k = infer_schema_type(choice);
                if (!k.empty() && k != "null") return k;
            }
        }
    }
    if (schema.contains("properties")) return "object";
    if (schema.contains("items")) return "array";
    return "";
}

static nlohmann::json find_tool_properties(const nlohmann::json& tools, const std::string& fn_name) {
    if (!tools.is_array()) return nlohmann::json::object();
    for (const auto& tool : tools) {
        if (!tool.is_object()) continue;
        const nlohmann::json* fn = nullptr;
        if (tool.contains("function") && tool["function"].is_object()) fn = &tool["function"];
        else fn = &tool;
        if (fn->value("name", "") == fn_name) {
            if (fn->contains("parameters") && (*fn)["parameters"].is_object() &&
                (*fn)["parameters"].contains("properties") && (*fn)["parameters"]["properties"].is_object()) {
                return (*fn)["parameters"]["properties"];
            }
            return nlohmann::json::object();
        }
    }
    return nlohmann::json::object();
}

// Unquote a JSON string literal; anything else comes back unchanged.
static std::string unquote_json_string(const std::string& s) {
    if (s.size() < 2 || s.front() != '"' || s.back() != '"') return s;
    try {
        const nlohmann::json v = nlohmann::json::parse(s);
        if (v.is_string()) return v.get<std::string>();
    } catch (...) {
    }
    return s;
}

// A boolean-typed property written as a Python or prose literal. Long after the tool
// schema left the model's attention it writes `True` / `False` for a boolean, which is
// not JSON: without this the call went out as the string "True" and failed the schema.
static bool boolean_from_text(const std::string& raw, bool& out) {
    std::string t = strip_ws(unquote_json_string(raw));
    std::transform(t.begin(), t.end(), t.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (t == "true" || t == "yes" || t == "1") { out = true; return true; }
    if (t == "false" || t == "no" || t == "0") { out = false; return true; }
    return false;
}

static std::string strip_markdown_code_fence(const std::string& s) {
    std::string t = strip_ws(s);
    if (t.size() < 6 || t.compare(0, 3, "```") != 0) return t;
    size_t nl = t.find('\n', 3);
    if (nl == std::string::npos) return t;
    size_t end_fence = t.rfind("```");
    if (end_fence == std::string::npos || end_fence <= nl) return t;
    return strip_ws(t.substr(nl + 1, end_fence - (nl + 1)));
}

static nlohmann::ordered_json decode_tool_param_value(const std::string& raw, const nlohmann::json& prop_schema) {
    const std::string kind = infer_schema_type(prop_schema);
    if (kind == "string") return raw;
    if (kind == "boolean") {
        bool b = false;
        if (boolean_from_text(raw, b)) return nlohmann::ordered_json(b);
    }
    try {
        // A number typed as a quoted string ("50") or signed ("+50") is the same drift; read past it.
        std::string text = (kind == "integer" || kind == "number")
            ? strip_ws(unquote_json_string(strip_ws(raw)))
            : strip_ws(raw);
        if ((kind == "integer" || kind == "number") && text.size() >= 2 && text[0] == '+' &&
            (std::isdigit(static_cast<unsigned char>(text[1])) || text[1] == '.')) {
            text.erase(0, 1);
        }
        nlohmann::ordered_json val;
        bool parsed_ok = false;
        try {
            val = nlohmann::ordered_json::parse(text);
            parsed_ok = true;
        } catch (...) {
            if (kind == "object" || kind == "array") {
                std::string unfenced = strip_markdown_code_fence(text);
                if (unfenced != text) {
                    val = nlohmann::ordered_json::parse(unfenced);
                    parsed_ok = true;
                }
            }
        }
        if (!parsed_ok) return raw;

        // Unwrap one layer of double-encoded JSON string for object/array properties (e.g. "\"{\\\"a\\\":1}\"")
        if ((kind == "object" || kind == "array") && val.is_string()) {
            try {
                auto inner = nlohmann::ordered_json::parse(strip_markdown_code_fence(val.get<std::string>()));
                if ((kind == "object" && inner.is_object()) || (kind == "array" && inner.is_array())) {
                    return inner;
                }
            } catch (...) {}
        }

        if (kind == "integer") {
            if (val.is_number_integer()) return val;
            if (val.is_number_float()) {
                double d = val.get<double>();
                if (d == static_cast<double>(static_cast<int64_t>(d))) return static_cast<int64_t>(d);
            }
            return raw;
        }
        if (kind == "number")  return val.is_number() ? val : nlohmann::ordered_json(raw);
        if (kind == "boolean") return val.is_boolean() ? val : nlohmann::ordered_json(raw);
        if (kind == "object")  return val.is_object() ? val : nlohmann::ordered_json(raw);
        if (kind == "array")   return val.is_array() ? val : nlohmann::ordered_json(raw);
        if (kind == "null")    return val.is_null() ? val : nlohmann::ordered_json(raw);
        return val;
    } catch (...) {
        return raw;
    }
}

// Structural XML boundary finders for parse_tool_calls so literal </parameter>, </function>,
// or nested <tool_call>...</tool_call> inside code/file-content parameters never truncate the value.
static bool preceded_by_token_ws(const std::string& s, size_t pos, const char* suffix) {
    const size_t slen = std::char_traits<char>::length(suffix);
    size_t e = pos;
    while (e > 0 && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n' || s[e - 1] == '\r')) --e;
    return e >= slen && s.compare(e - slen, slen, suffix) == 0;
}

static size_t find_tool_call_close(const std::string& s, size_t start) {
    static const std::string OPEN = "<tool_call>";
    static const std::string CLOSE = "</tool_call>";
    size_t first_any = std::string::npos;
    size_t search = start;
    int depth = 0;
    while (search < s.size()) {
        size_t o = s.find(OPEN, search);
        size_t c = s.find(CLOSE, search);
        if (c == std::string::npos) break;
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
        if (first_any == std::string::npos) first_any = c;
        if (preceded_by_token_ws(s, c, "</function>") || preceded_by_token_ws(s, c, "}")) {
            // Guard against an unbalanced stray "</function>\n</tool_call>" inside a parameter
            // followed later by the real outer "</parameter>\n</function>\n</tool_call>".
            size_t after = c + CLOSE.size();
            size_t next_open = s.find(OPEN, after);
            size_t bound = (next_open == std::string::npos) ? s.size() : next_open;
            size_t later_param = s.find("</parameter>", after);
            size_t later_close = s.find(CLOSE, after);
            if (later_param != std::string::npos && later_param < bound &&
                later_close != std::string::npos && later_close < bound) {
                search = c + CLOSE.size();
                continue;
            }
            return c;
        }
        search = c + CLOSE.size();
    }
    return first_any;
}

static size_t find_parameter_close(
    const std::string& body,
    size_t start,
    const nlohmann::json& props,
    const nlohmann::json& cur_prop_schema = nlohmann::json()
) {
    static const std::string PCLOSE = "</parameter>";
    static const std::string POPEN  = "<parameter=";
    const bool has_schema = props.is_object() && !props.empty();
    const std::string cur_kind = infer_schema_type(cur_prop_schema);

    auto prefix_matches_structured_schema = [&](size_t pc) -> bool {
        if (cur_kind != "array" && cur_kind != "object") return false;
        std::string cand = strip_ws(body.substr(start, pc - start));
        if (cand.empty()) return false;
        try {
            auto parsed = nlohmann::json::parse(cand);
            return (cur_kind == "array" && parsed.is_array()) ||
                   (cur_kind == "object" && parsed.is_object());
        } catch (...) {
            return false;
        }
    };

    auto is_clean_param_name = [](const std::string& name) -> bool {
        if (name.empty()) return false;
        for (unsigned char ch : name) {
            if (!(std::isalnum(ch) || ch == '_' || ch == '-')) return false;
        }
        return true;
    };

    // Check whether the remainder of `body` starting at `start_pc` (pointing to a `</parameter>`)
    // consists strictly of well-formed `<parameter=clean_name>...</parameter>` blocks up to
    // `body.size()`, with only whitespace between tags and no trailing non-tag text.
    // This distinguishes genuine extra/hallucinated parameters (e.g. `offset`/`limit` on a
    // `read` tool whose schema only declares `path`) from literal XML snippets embedded inside
    // a string parameter value (which are followed by non-tag text before the real `</parameter>`).
    auto tail_is_clean_param_sequence = [&](size_t start_pc) -> bool {
        size_t pos = start_pc;
        while (pos < body.size()) {
            if (body.compare(pos, PCLOSE.size(), PCLOSE) != 0) return false;
            pos += PCLOSE.size();
            while (pos < body.size() &&
                   (body[pos] == ' ' || body[pos] == '\t' || body[pos] == '\n' || body[pos] == '\r')) {
                ++pos;
            }
            if (pos == body.size()) return true;
            if (body.compare(pos, POPEN.size(), POPEN) != 0) return false;
            size_t gt = body.find('>', pos + POPEN.size());
            if (gt == std::string::npos) return false;
            std::string pname = strip_ws(body.substr(pos + POPEN.size(), gt - (pos + POPEN.size())));
            if (!is_clean_param_name(pname)) return false;
            size_t next_pc = body.find(PCLOSE, gt + 1);
            if (next_pc == std::string::npos) return false;
            pos = next_pc;
        }
        return false;
    };

    size_t first_any = std::string::npos;
    size_t fallback_unschemed = std::string::npos;
    size_t search = start;
    while (search < body.size()) {
        size_t pc = body.find(PCLOSE, search);
        if (pc == std::string::npos) break;
        if (first_any == std::string::npos) first_any = pc;

        size_t after = pc + PCLOSE.size();
        while (after < body.size() &&
               (body[after] == ' ' || body[after] == '\t' || body[after] == '\n' || body[after] == '\r')) {
            ++after;
        }
        if (after == body.size()) {
            if (fallback_unschemed != std::string::npos &&
                tail_is_clean_param_sequence(fallback_unschemed)) {
                return fallback_unschemed;
            }
            return pc; // Final closing </parameter> right before </function>
        }
        if (body.compare(after, POPEN.size(), POPEN) == 0) {
            size_t gt = body.find('>', after + POPEN.size());
            if (gt != std::string::npos) {
                std::string next_name = strip_ws(body.substr(after + POPEN.size(), gt - (after + POPEN.size())));
                bool clean_name = !next_name.empty() &&
                                  next_name.find('\n') == std::string::npos &&
                                  next_name.find('<') == std::string::npos;
                if (clean_name) {
                    if (!has_schema || props.contains(next_name) || prefix_matches_structured_schema(pc)) {
                        return pc;
                    }
                    if (fallback_unschemed == std::string::npos) fallback_unschemed = pc;
                }
            }
        }
        search = pc + PCLOSE.size();
    }
    return (fallback_unschemed != std::string::npos) ? fallback_unschemed : first_any;
}

void Qwen4ChatEncoder::parse_tool_calls(
    const std::string& content_raw,
    std::string& out_clean_content,
    nlohmann::json& out_tool_calls,
    const nlohmann::json& tools,
    const std::string& id_prefix
) {
    out_tool_calls = nlohmann::json::array();
    out_clean_content.clear();

    const std::string OPEN = "<tool_call>";
    const std::string CLOSE = "</tool_call>";
    size_t pos = 0;
    int call_idx = 0;

    while (pos < content_raw.size()) {
        size_t o = content_raw.find(OPEN, pos);
        if (o == std::string::npos) {
            out_clean_content += content_raw.substr(pos);
            break;
        }
        out_clean_content += content_raw.substr(pos, o - pos);
        size_t c = find_tool_call_close(content_raw, o + OPEN.size());
        bool implicit_close = false;
        if (c == std::string::npos) {
            // Recover an unclosed <tool_call> ONLY if the inner </function> or complete JSON object
            // already closed before EOS; never emit a truncated partial call on max_tokens cutoff.
            std::string tail = content_raw.substr(o + OPEN.size());
            std::string tail_norm = tail;
            tail_norm.erase(std::remove(tail_norm.begin(), tail_norm.end(), '\r'), tail_norm.end());
            size_t fn_pos_t = tail_norm.find("<function=");
            size_t fn_close_t = tail_norm.rfind("</function>");
            bool has_complete_xml = (fn_pos_t != std::string::npos && fn_close_t != std::string::npos && fn_close_t > fn_pos_t);
            bool has_complete_json = false;
            if (!has_complete_xml) {
                std::string tr = strip_ws(tail_norm);
                if (tr.size() >= 2 && tr.front() == '{' && tr.back() == '}') {
                    try {
                        auto j = nlohmann::ordered_json::parse(tr);
                        has_complete_json = j.is_object() && j.contains("name") && j["name"].is_string();
                    } catch (...) {}
                }
            }
            if (!has_complete_xml && !has_complete_json) {
                out_clean_content += content_raw.substr(o);
                break;
            }
            c = content_raw.size();
            implicit_close = true;
        }

        std::string block = content_raw.substr(o + OPEN.size(), c - (o + OPEN.size()));
        // Normalize CRLF -> LF for robust tag matching
        block.erase(std::remove(block.begin(), block.end(), '\r'), block.end());

        size_t fn_pos = block.find("<function=");
        size_t fn_end = (fn_pos != std::string::npos) ? block.find('>', fn_pos + 10) : std::string::npos;
        if (fn_pos != std::string::npos && fn_end != std::string::npos) {
            std::string fn_name = strip_ws(block.substr(fn_pos + 10, fn_end - (fn_pos + 10)));
            nlohmann::json props = find_tool_properties(tools, fn_name);
            nlohmann::ordered_json args = nlohmann::ordered_json::object();
            size_t fn_close = block.rfind("</function>");
            if (fn_close != std::string::npos && fn_close <= fn_end) fn_close = std::string::npos;
            std::string body = (fn_close != std::string::npos)
                ? block.substr(fn_end + 1, fn_close - (fn_end + 1))
                : block.substr(fn_end + 1);

            bool truncated_param = false;
            size_t p = 0;
            while (true) {
                size_t ps = body.find("<parameter=", p);
                if (ps == std::string::npos) break;
                size_t pe = body.find('>', ps + 11);
                if (pe == std::string::npos) {
                    truncated_param = true;
                    break;
                }
                std::string pname = strip_ws(body.substr(ps + 11, pe - (ps + 11)));
                const nlohmann::json prop_schema =
                    (props.is_object() && props.contains(pname)) ? props[pname] : nlohmann::json();
                size_t pc = find_parameter_close(body, pe + 1, props, prop_schema);
                std::string pval;
                if (pc == std::string::npos) {
                    if (fn_close != std::string::npos) {
                        // Complete </function> present: recover final parameter missing </parameter>
                        pval = body.substr(pe + 1);
                        p = body.size();
                    } else {
                        truncated_param = true;
                        break;
                    }
                } else {
                    pval = body.substr(pe + 1, pc - (pe + 1));
                    p = pc + 12;
                }
                // Strip single leading/trailing newline from XML wrapper
                if (!pval.empty() && pval.front() == '\n') pval.erase(0, 1);
                if (!pval.empty() && pval.back() == '\n') pval.pop_back();
                args[pname] = decode_tool_param_value(pval, prop_schema);
                if (pc == std::string::npos) break;
            }
            if (!fn_name.empty() && !truncated_param) {
                out_tool_calls.push_back({
                    {"id", id_prefix + std::to_string(++call_idx)},
                    {"type", "function"},
                    {"function", {
                        {"name", fn_name},
                        {"arguments", args.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace)}
                    }}
                });
            } else if (truncated_param) {
                out_clean_content += content_raw.substr(o, (implicit_close ? c : c + CLOSE.size()) - o);
            }
        } else {
            // Fallback: JSON-encoded tool call inside <tool_call>{"name":..., "arguments":...}</tool_call>
            std::string trimmed = strip_ws(block);
            if (!trimmed.empty() && trimmed.front() == '{') {
                try {
                    auto j = nlohmann::ordered_json::parse(trimmed);
                    if (j.is_object() && j.contains("name") && j["name"].is_string()) {
                        std::string fn_name = strip_ws(j["name"].get<std::string>());
                        nlohmann::ordered_json args = nlohmann::ordered_json::object();
                        if (j.contains("arguments")) args = j["arguments"];
                        else if (j.contains("parameters")) args = j["parameters"];
                        if (args.is_string()) {
                            try {
                                auto parsed_args = nlohmann::ordered_json::parse(args.get<std::string>());
                                if (parsed_args.is_object()) args = std::move(parsed_args);
                            } catch (...) {}
                        }
                        if (args.is_object()) {
                            nlohmann::json props = find_tool_properties(tools, fn_name);
                            if (props.is_object() && !props.empty()) {
                                for (auto it = args.begin(); it != args.end(); ++it) {
                                    if (props.contains(it.key()) && it.value().is_string()) {
                                        it.value() = decode_tool_param_value(it.value().get<std::string>(), props[it.key()]);
                                    }
                                }
                            }
                        }
                        std::string args_str = args.is_string()
                            ? args.get<std::string>()
                            : args.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
                        if (!fn_name.empty()) {
                            out_tool_calls.push_back({
                                {"id", id_prefix + std::to_string(++call_idx)},
                                {"type", "function"},
                                {"function", {
                                    {"name", fn_name},
                                    {"arguments", args_str}
                                }}
                            });
                        }
                    }
                } catch (...) {}
            }
        }
        pos = implicit_close ? c : (c + CLOSE.size());
    }
    out_clean_content = strip_ws(out_clean_content);
}

// ============================================================================
// ThinkSplit: exact incremental <think>...</think> splitter
// ============================================================================
ThinkSplit::ThinkSplit(bool start_in_think) : in_think_(start_in_think) {
    if (!start_in_think) {
        close_at_ = 0;
    }
}

size_t ThinkSplit::safe_len(const std::string& s) const {
    static const std::string CLOSE = "</think>";
    for (size_t k = CLOSE.size() - 1; k >= 1; --k) {
        if (s.size() >= k && s.compare(s.size() - k, k, CLOSE, 0, k) == 0) {
            return s.size() - k;
        }
    }
    return s.size();
}

std::pair<std::string, std::string> ThinkSplit::feed(const std::string& delta) {
    static const std::string OPEN = "<think>";
    static const std::string CLOSE = "</think>";

    full_ += delta;
    if (close_at_ == std::string::npos) {
        size_t i = full_.find(CLOSE);
        if (i != std::string::npos) close_at_ = i;
    }

    std::string out_r, out_c;
    if (close_at_ == std::string::npos) {
        size_t sl = safe_len(full_);
        if (sl > sent_) {
            out_r = full_.substr(sent_, sl - sent_);
            sent_ = sl;
        }
    } else {
        if (in_think_) {
            if (close_at_ > sent_) out_r = full_.substr(sent_, close_at_ - sent_);
            sent_ = close_at_ + CLOSE.size();
            in_think_ = false;
        }
        if (full_.size() > sent_) {
            out_c = full_.substr(sent_);
            sent_ = full_.size();
        }
    }
    if (out_r.rfind(OPEN, 0) == 0) out_r.erase(0, OPEN.size());
    return {out_r, out_c};
}

std::pair<std::string, std::string> ThinkSplit::finish() {
    static const std::string OPEN = "<think>";
    std::string out_r, out_c;
    if (close_at_ == std::string::npos) {
        if (sent_ < full_.size()) out_r = full_.substr(sent_);
    } else {
        if (sent_ < full_.size()) out_c = full_.substr(sent_);
    }
    sent_ = full_.size();
    if (out_r.rfind(OPEN, 0) == 0) out_r.erase(0, OPEN.size());
    return {out_r, out_c};
}

} // namespace hf
