#include "inkling2_chat.hpp"
#include <cstdio>
#include <json.hpp>
#include <string>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        g_fail++;
    } else {
        std::printf("[PASS] %s\n", msg);
    }
}

} // namespace

int main(int argc, char** argv) {
    using namespace hf::inkling2;

    // 1. Standard system + user prompt with reasoning_effort = "high" (0.9)
    {
        nlohmann::json msgs = {
            {{"role", "system"}, {"content", "Be concise."}},
            {{"role", "user"}, {"content", "Why is the sky blue?"}}
        };
        std::string got = format_inkling2_chat_prompt(msgs, nlohmann::json(), "high");
        std::string expect =
            "<|message_system|><|content_text|>Be concise.<|end_message|>"
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
            "<|message_user|><|content_text|>Why is the sky blue?<|end_message|>";
        check(got == expect, "System + user + effort=high matches chat_template.jinja");
    }

    // 2. Effort = "none" -> "0", tools declaration + assistant tool call + tool result
    {
        nlohmann::json tools = {{
            {"type", "function"},
            {"function", {
                {"name", "get_weather"},
                {"description", "Get weather"},
                {"parameters", {{"type", "object"}}}
            }}
        }};
        nlohmann::json msgs = {
            {{"role", "user"}, {"content", "Weather in Helsinki?"}},
            {{"role", "assistant"}, {"content", ""}, {"tool_calls", {{
                {"id", "call_1"},
                {"type", "function"},
                {"function", {{"name", "get_weather"}, {"arguments", R"({"city":"Helsinki"})"}}}
            }}}},
            {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "5C"}}
        };
        std::string got = format_inkling2_chat_prompt(msgs, tools, "none");
        check(got.find("<|message_system|>tool_declare<|content_xml|>") == 0,
              "Tools declared via <|message_system|>tool_declare<|content_xml|>");
        check(got.find("Thinking effort level: 0<|end_message|>") != std::string::npos,
              "Effort=none renders as 0");
        check(got.find("<|message_model|>get_weather<|content_invoke_tool_json|>") != std::string::npos,
              "Assistant tool call uses <|content_invoke_tool_json|>");
        check(got.find("<|content_model_end_sampling|>") != std::string::npos,
              "Assistant turn ends with <|content_model_end_sampling|>");
        check(got.find("<|message_tool|>get_weather<|content_text|>5C<|end_message|>") != std::string::npos,
              "Tool message resolves function name from tool_call_id");
    }

    // 3. Parse reasoning_content + content + tool_calls
    {
        std::string raw =
            "<|message_model|><|content_thinking|>Let me check.<|end_message|>"
            "<|message_model|><|content_text|>Checking now.<|end_message|>"
            "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Helsinki\"}}<|end_message|>"
            "<|content_model_end_sampling|>";
        auto parsed = parse_inkling2_response(raw);
        check(parsed.reasoning_content == "Let me check.", "Parsed reasoning_content");
        check(parsed.content == "Checking now.", "Parsed text content");
        check(parsed.tool_calls.size() == 1 &&
              parsed.tool_calls[0]["function"]["name"] == "get_weather",
              "Parsed tool_calls JSON");

        // Consecutive turns must produce distinct tool_call IDs
        auto parsed2 = parse_inkling2_response(
            "<|message_model|>read<|content_invoke_tool_json|>{\"name\":\"read\",\"arguments\":{\"path\":\"a.rs\"}}<|end_message|>");
        check(parsed2.tool_calls.size() == 1 &&
              parsed2.tool_calls[0]["id"] != parsed.tool_calls[0]["id"] &&
              parsed2.tool_calls[0]["function"]["arguments"] == "{\"path\":\"a.rs\"}",
              "Distinct tool_call IDs across turns and 'arguments' fallback");
    }

    // 3b. Duplicate tool_call_id across turns resolves to the most recent tool name (no concatenation)
    {
        nlohmann::json msgs = {
            {{"role", "user"}, {"content", "check"}},
            {{"role", "assistant"}, {"content", ""}, {"tool_calls", {{
                {"id", "dup_1"}, {"type", "function"},
                {"function", {{"name", "read"}, {"arguments", "{}"}}}
            }}}},
            {{"role", "tool"}, {"tool_call_id", "dup_1"}, {"content", "r1"}},
            {{"role", "assistant"}, {"content", ""}, {"tool_calls", {{
                {"id", "dup_1"}, {"type", "function"},
                {"function", {{"name", "bash"}, {"arguments", "{}"}}}
            }}}},
            {{"role", "tool"}, {"tool_call_id", "dup_1"}, {"content", "r2"}}
        };
        std::string got = format_inkling2_chat_prompt(msgs, nlohmann::json(), "none");
        check(got.find("<|message_tool|>readbash<|content_text|>") == std::string::npos &&
              got.find("<|message_tool|>bash<|content_text|>r2<|end_message|>") != std::string::npos,
              "Duplicate tool_call_id resolves cleanly to most recent tool name without concatenating");
    }

    // 4. Optional real tokenizer.json round-trip check when dir is passed
    if (argc > 1) {
        Inkling2Tokenizer tok;
        tok.load(argv[1]);
        check(tok.vocab_size() == 200058, "Real tokenizer.json vocab_size == 200058");
        check(tok.eos_token_id() == 200006, "Real tokenizer.json eos_token_id == 200006");
        std::string sample =
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
            "<|message_user|><|content_text|>Explain in one sentence why the sky's blue in 2026.<|end_message|>";
        auto ids = tok.encode(sample, true);
        std::string decoded = tok.decode(ids, false);
        check(decoded == sample, "Real tokenizer.json encode -> decode round-trips bit-exact");
        std::printf("[INFO] Encoded %zu bytes -> %zu tokens\n", sample.size(), ids.size());
    }

    return g_fail ? 1 : 0;
}
