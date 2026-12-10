// Unit tests for HTTP server helpers (tool-call gating, tool_choice, usage, Anthropic mapping, SSE keep-alive). CPU only.

#include "server_helpers.hpp"
#include "json.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace hf;
using nlohmann::json;

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    std::printf("  [%s] %s\n", cond ? "ok  " : "FAIL", what);
    if (!cond) ++g_fail;
}

json sample_tools() {
    return json::parse(R"([
      {"type":"function","function":{"name":"read_file","description":"Read file",
       "parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}},
      {"type":"function","function":{"name":"write_file","description":"Write file",
       "parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}}
    ])");
}

void test_p0_2_empty_tools_gating() {
    const std::string xml_prose =
        "Example:\n<tool_call>\n<function=demo>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>";

    // Non-stream gating with tools=[]
    {
        std::string clean;
        json calls;
        parse_tool_calls_if_enabled(xml_prose, clean, calls, json::array(), "call_");
        check(calls.is_array() && calls.empty(), "non-stream: tools=[] emits zero tool_calls");
        check(clean == xml_prose, "non-stream: tools=[] preserves literal <tool_call> prose");
    }

    // Non-stream gating with non-empty tools still parses
    {
        const std::string real_call =
            "<tool_call>\n<function=read_file>\n<parameter=path>\n/etc/hosts\n</parameter>\n</function>\n</tool_call>";
        std::string clean;
        json calls;
        parse_tool_calls_if_enabled(real_call, clean, calls, sample_tools(), "call_");
        check(calls.size() == 1 && calls[0]["function"]["name"] == "read_file",
              "non-stream: non-empty tools parses <tool_call>");
        check(clean.empty(), "non-stream: parsed <tool_call> stripped from content");
    }

    // Stream parser with tools=[] passes through directly
    {
        ToolCallStreamParser parser(json::array(), "call_");
        check(!parser.enabled(), "stream: parser disabled when tools=[]");
        std::string out_text;
        std::vector<json> out_tools;
        // Feed char-by-char to exercise chunk boundaries
        for (char ch : xml_prose) {
            parser.feed(std::string(1, ch),
                        [&](const std::string& s) { out_text += s; },
                        [&](const json& tc) { out_tools.push_back(tc); });
        }
        parser.finish([&](const std::string& s) { out_text += s; },
                      [&](const json& tc) { out_tools.push_back(tc); });
        check(!parser.emitted_any_tool() && out_tools.empty(), "stream: tools=[] emits zero tool_calls");
        check(out_text == xml_prose, "stream: tools=[] preserves full literal <tool_call> prose");
    }

    // Stream parser with non-empty tools parses normally
    {
        ToolCallStreamParser parser(sample_tools(), "call_");
        check(parser.enabled(), "stream: parser enabled when tools non-empty");
        std::string out_text;
        std::vector<json> out_tools;
        const std::string mixed =
            "Reading now.\n<tool_call>\n<function=read_file>\n<parameter=path>\n/tmp/a.txt\n</parameter>\n</function>\n</tool_call>";
        for (size_t i = 0; i < mixed.size(); i += 7) {
            parser.feed(mixed.substr(i, 7),
                        [&](const std::string& s) { out_text += s; },
                        [&](const json& tc) { out_tools.push_back(tc); });
        }
        parser.finish([&](const std::string& s) { out_text += s; },
                      [&](const json& tc) { out_tools.push_back(tc); });
        check(parser.emitted_any_tool() && out_tools.size() == 1, "stream: non-empty tools emits tool_call");
        check(out_text == "Reading now.\n", "stream: prose before <tool_call> preserved");
    }
}

} // namespace

int main() {
    std::printf("== server helpers ==\n");
    test_p0_2_empty_tools_gating();
    std::printf("== server helpers: %s (%d failed) ==\n", g_fail ? "FAILED" : "passed", g_fail);
    return g_fail ? 1 : 0;
}
