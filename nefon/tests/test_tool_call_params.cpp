// Tool-call parameter decoding in Qwen4ChatEncoder::parse_tool_calls. CPU only.
//
// A boolean property that the model wrote as a Python literal used to leave the server
// as the string "True" and fail the caller's schema. Seen on a 134K-token agent
// conversation (tests/test_photon_prefix_e2e.py, T2 turns 3 and 4): the tool schema sat
// far back in the context and the model wrote True / False instead of true / false.
//
// usage: test_tool_call_params        Exit code: 0 = passed, 1 = failed.

#include "chat_encoder.hpp"
#include "json.hpp"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

using namespace hf;
using nlohmann::json;

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    std::printf("  [%s] %s\n", cond ? "ok  " : "FAIL", what);
    if (!cond) ++g_fail;
}

json tools() {
    return json::parse(R"([
      {"type":"function","function":{"name":"write_file","description":"",
       "parameters":{"type":"object","properties":{
         "path":{"type":"string"},
         "content":{"type":"string"},
         "overwrite":{"type":"boolean"},
         "recursive":{"type":"boolean"},
         "limit":{"type":"integer"},
         "label":{"type":"string"},
         "meta":{"type":"object"}}}}},
      {"type":"function","function":{"name":"no_schema",
       "parameters":{"type":"object","properties":{}}}}
    ])");
}

std::string call(const std::string& fn, const std::vector<std::pair<std::string, std::string>>& params) {
    std::string s = "<tool_call>\n<function=" + fn + ">\n";
    for (const auto& kv : params) {
        s += "<parameter=" + kv.first + ">\n" + kv.second + "\n</parameter>\n";
    }
    return s + "</function>\n</tool_call>";
}

// Arguments of the first parsed call; an empty value when nothing parsed.
json args_of(const std::string& content) {
    std::string clean;
    json calls;
    Qwen4ChatEncoder::parse_tool_calls(content, clean, calls, tools(), "call_");
    if (!calls.is_array() || calls.empty()) return json();
    return json::parse(calls[0]["function"]["arguments"].get<std::string>());
}

bool is_bool(const json& a, const char* key, bool want) {
    return a.is_object() && a.contains(key) && a[key].is_boolean() && a[key].get<bool>() == want;
}

} // namespace

int main() {
    std::printf("== tool call params ==\n");

    const json a = args_of(call("write_file", {{"path", "/tmp/a.txt"},
                                               {"overwrite", "True"},
                                               {"recursive", "False"},
                                               {"limit", "\"50\""},
                                               {"label", "true"}}));
    check(a["overwrite"].is_boolean() && a["overwrite"].get<bool>(), "boolean written as True decodes to true");
    check(a["recursive"].is_boolean() && !a["recursive"].get<bool>(), "boolean written as False decodes to false");
    check(a["limit"].is_number_integer() && a["limit"].get<int>() == 50, "integer written as a quoted string decodes to 50");
    check(a["label"].is_string() && a["label"].get<std::string>() == "true", "a string property keeps the text true as text");
    check(a["path"].is_string() && a["path"].get<std::string>() == "/tmp/a.txt", "a string property is unchanged");

    struct Text { const char* text; bool want; const char* what; };
    const Text cases[] = {
        {"yes", true, "yes decodes to true"},
        {"NO", false, "NO decodes to false"},
        {"1", true, "1 decodes to true"},
        {"0", false, "0 decodes to false"},
        {"\"TRUE\"", true, "a quoted TRUE decodes to true"},
        {" true ", true, "surrounding whitespace is ignored"},
        {"false", false, "JSON false stays false"},
    };
    for (const Text& c : cases) {
        check(is_bool(args_of(call("write_file", {{"overwrite", c.text}})), "overwrite", c.want), c.what);
    }

    const json unreadable = args_of(call("write_file", {{"overwrite", "maybe"}}));
    check(unreadable["overwrite"].is_string() && unreadable["overwrite"].get<std::string>() == "maybe",
          "a boolean the text does not settle stays text, so the caller sees it");
    const json unschemed = args_of(call("no_schema", {{"flag", "True"}}));
    check(unschemed["flag"].is_string() && unschemed["flag"].get<std::string>() == "True",
          "without a schema nothing is guessed");

    // P1-1: literal </parameter>, </function>, and </tool_call> inside parameter values must not truncate
    {
        const std::string tricky_param = "line1\ntag=</parameter>\nline3_after_tag";
        const json r = args_of(call("write_file", {{"path", "/tmp/parser_test.txt"}, {"content", tricky_param}}));
        check(r["path"] == "/tmp/parser_test.txt" && r["content"] == tricky_param,
              "literal </parameter> inside last parameter is preserved without truncation");
    }
    {
        const std::string standalone_close = "before\n</parameter>\nafter";
        const json r = args_of(call("write_file", {{"content", standalone_close}, {"path", "/tmp/second.txt"}}));
        check(r["content"] == standalone_close && r["path"] == "/tmp/second.txt",
              "standalone </parameter> line before another parameter is preserved");
    }
    {
        const std::string fake_xml = "doc:\n</parameter>\n<parameter=fake_not_in_schema>\nval\n</parameter>\nend";
        const json r = args_of(call("write_file", {{"path", "/tmp/doc.md"}, {"content", fake_xml}}));
        check(r["content"] == fake_xml,
              "embedded </parameter>\\n<parameter=unknown> inside content is not mistaken for real param");
    }
    {
        const std::string with_fn_and_tc = "code:\n</function>\nstill_here\n</tool_call>\nfinal_line";
        const json r = args_of(call("write_file", {{"path", "/tmp/xml.txt"}, {"content", with_fn_and_tc}}));
        check(r["content"] == with_fn_and_tc,
              "literal </function> and </tool_call> inside parameter are preserved");
    }
    {
        // Two parallel tool calls where first call contains literal </parameter> and </tool_call>
        std::string dual = call("write_file", {{"path", "/tmp/1.txt"}, {"content", "a </parameter> b </tool_call> c"}})
                         + "\n"
                         + call("write_file", {{"path", "/tmp/2.txt"}, {"content", "second"}});
        std::string clean;
        json calls;
        Qwen4ChatEncoder::parse_tool_calls(dual, clean, calls, tools(), "call_");
        check(calls.size() == 2, "parallel calls with embedded closing tags parse into 2 calls");
        if (calls.size() == 2) {
            auto a0 = json::parse(calls[0]["function"]["arguments"].get<std::string>());
            auto a1 = json::parse(calls[1]["function"]["arguments"].get<std::string>());
            check(a0["content"] == "a </parameter> b </tool_call> c" && a1["content"] == "second",
                  "both parallel calls preserve exact parameter values");
        }
    }

    // P1-4: parameter key order is preserved across parse_tool_calls -> encode_segments
    // so multi-turn KV prefix / in-place session-resume does not break from alphabetical reordering.
    {
        // Model emits "path" BEFORE "content" (reverse alphabetical) and nested object keys z -> a
        std::string raw = call("write_file", {
            {"path", "/tmp/order.py"},
            {"content", "print(1)"},
            {"meta", "{\"z\":1,\"a\":2}"}
        });
        std::string clean;
        json calls;
        Qwen4ChatEncoder::parse_tool_calls(raw, clean, calls, tools(), "call_");
        check(calls.size() == 1, "P1-4 parsed 1 tool call");
        if (calls.size() == 1) {
            const std::string args_str = calls[0]["function"]["arguments"].get<std::string>();
            const size_t pos_path = args_str.find("\"path\"");
            const size_t pos_content = args_str.find("\"content\"");
            const size_t pos_meta = args_str.find("\"meta\"");
            const size_t pos_z = args_str.find("\"z\"");
            const size_t pos_a = args_str.find("\"a\"");
            check(pos_path != std::string::npos && pos_content != std::string::npos &&
                  pos_meta != std::string::npos && pos_path < pos_content && pos_content < pos_meta,
                  "parse_tool_calls preserves emission order: path -> content -> meta");
            check(pos_z != std::string::npos && pos_a != std::string::npos && pos_z < pos_a,
                  "parse_tool_calls preserves nested object key order: z -> a");

            // Round-trip back through encode_segments: <parameter=path> must precede <parameter=content>
            Qwen4Tokenizer dummy_tok;
            Qwen4ChatEncoder enc(dummy_tok);
            json msgs = json::array({
                {{"role", "user"}, {"content", "write it"}},
                {{"role", "assistant"}, {"content", ""}, {"tool_calls", calls}},
                {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "ok"}}
            });
            ChatEncodeOptions opts;
            auto segs = enc.encode_segments(msgs, tools(), opts);
            std::string rendered;
            for (const auto& sg : segs) rendered += sg.text;
            const size_t p_path = rendered.find("<parameter=path>");
            const size_t p_content = rendered.find("<parameter=content>");
            const size_t p_meta = rendered.find("<parameter=meta>");
            check(p_path != std::string::npos && p_content != std::string::npos &&
                  p_meta != std::string::npos && p_path < p_content && p_content < p_meta,
                  "encode_segments re-emits parameters in exact emission order (path -> content -> meta)");
        }
    }

    // P2-2: _reorder_tool_results reorders consecutive tool messages to match
    // preceding assistant.tool_calls[].id order (matching encoding_qwen4.py).
    {
        Qwen4Tokenizer dummy_tok;
        Qwen4ChatEncoder enc(dummy_tok);
        ChatEncodeOptions opts;
        json msgs = json::array({
            {{"role", "user"}, {"content", "check 3 files"}},
            {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
                {{"id", "call_A"}, {"type", "function"}, {"function", {{"name", "read"}, {"arguments", "{\"p\":\"a\"}"}}}},
                {{"id", "call_B"}, {"type", "function"}, {"function", {{"name", "read"}, {"arguments", "{\"p\":\"b\"}"}}}},
                {{"id", "call_C"}, {"type", "function"}, {"function", {{"name", "read"}, {"arguments", "{\"p\":\"c\"}"}}}}
            })}},
            // Async tool executor returned results out of order: C, A, B
            {{"role", "tool"}, {"tool_call_id", "call_C"}, {"content", "RESULT_C"}},
            {{"role", "tool"}, {"tool_call_id", "call_A"}, {"content", "RESULT_A"}},
            {{"role", "tool"}, {"tool_call_id", "call_B"}, {"content", "RESULT_B"}}
        });
        auto segs = enc.encode_segments(msgs, tools(), opts);
        std::string rendered;
        for (const auto& sg : segs) rendered += sg.text;
        const size_t pA = rendered.find("RESULT_A");
        const size_t pB = rendered.find("RESULT_B");
        const size_t pC = rendered.find("RESULT_C");
        check(pA != std::string::npos && pB != std::string::npos && pC != std::string::npos &&
              pA < pB && pB < pC,
              "P2-2 reorders out-of-order parallel tool results to match tool_calls[].id (A -> B -> C)");

        // Unresolved tool_call_id leaves the run untouched in original order
        json msgs_unresolved = json::array({
            {{"role", "user"}, {"content", "check"}},
            {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({
                {{"id", "call_A"}, {"type", "function"}, {"function", {{"name", "read"}, {"arguments", "{}"}}}}
            })}},
            {{"role", "tool"}, {"tool_call_id", "call_UNKNOWN"}, {"content", "RES_UNK"}},
            {{"role", "tool"}, {"tool_call_id", "call_A"}, {"content", "RES_A"}}
        });
        auto segs2 = enc.encode_segments(msgs_unresolved, tools(), opts);
        std::string rendered2;
        for (const auto& sg : segs2) rendered2 += sg.text;
        check(rendered2.find("RES_UNK") < rendered2.find("RES_A"),
              "P2-2 leaves tool result run untouched when any tool_call_id is unresolved");
    }

    std::printf("== tool call params: %s (%d failed) ==\n", g_fail ? "FAILED" : "passed", g_fail);
    return g_fail ? 1 : 0;
}
