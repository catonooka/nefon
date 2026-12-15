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
         "score":{"type":"number"},
         "tags":{"type":"array","items":{"type":"string"}},
         "opt_int":{"anyOf":[{"type":"integer"},{"type":"null"}]},
         "nullable_bool":{"type":["boolean","null"]},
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
        // Regression test: model emits extra/unschemed trailing parameters (e.g. offset/limit on read)
        // after a schema-defined parameter (`path`); `path` must not swallow the trailing XML tags.
        const json r = args_of(call("write_file", {
            {"path", "return-service/src/pipeline.rs"},
            {"offset", "44"},
            {"extra_limit", "50"}
        }));
        check(r["path"] == "return-service/src/pipeline.rs" &&
              r["offset"] == 44 &&
              r["extra_limit"] == 50,
              "trailing unschemed parameters parse separately without corrupting preceding schema param");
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

    // Hardened XML / nesting / truncation / schema coercion / JSON fallback tests
    {
        // 1. Multiple nested <tool_call>...</tool_call> snippets inside a single parameter
        const std::string nested_two =
            "Example 1:\n<tool_call>\n<function=demo>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>\n"
            "Example 2:\n<tool_call>\n<function=demo2>\n<parameter=y>\n2\n</parameter>\n</function>\n</tool_call>\nDone.";
        const json r = args_of(call("write_file", {{"path", "/tmp/docs.md"}, {"content", nested_two}}));
        check(r.is_object() && r["path"] == "/tmp/docs.md" && r["content"] == nested_two,
              "two nested <tool_call>...</tool_call> examples inside parameter are preserved verbatim");
    }
    {
        // 2. Truncated tool call (e.g. max_tokens cut off mid-parameter, no </function> or </tool_call>)
        const std::string truncated =
            "<tool_call>\n<function=write_file>\n<parameter=path>\n/tmp/a.py\n</parameter>\n"
            "<parameter=content>\ndef big_fn():\n    return 1";
        std::string clean;
        json calls;
        Qwen4ChatEncoder::parse_tool_calls(truncated, clean, calls, tools(), "call_");
        check(calls.empty() && clean.find("<tool_call>") != std::string::npos,
              "truncated mid-parameter tool call does NOT emit partial corrupted tool call");
    }
    {
        // 3. Complete </function> present at EOF, only trailing </tool_call> omitted -> recover cleanly
        const std::string missing_outer =
            "<tool_call>\n<function=write_file>\n<parameter=path>\n/tmp/a.py\n</parameter>\n"
            "<parameter=content>\nprint(1)\n</parameter>\n</function>";
        const json r = args_of(missing_outer);
        check(r.is_object() && r["path"] == "/tmp/a.py" && r["content"] == "print(1)",
              "complete </function> missing only final </tool_call> at EOF recovers cleanly");
    }
    {
        // 4. Complete </function> present, final parameter omitted </parameter> -> recover value
        const std::string missing_pclose =
            "<tool_call>\n<function=write_file>\n<parameter=path>\n/tmp/b.py\n</parameter>\n"
            "<parameter=content>\nhello\n</function>\n</tool_call>";
        const json r = args_of(missing_pclose);
        check(r.is_object() && r["path"] == "/tmp/b.py" && r["content"] == "hello",
              "missing </parameter> right before </function> recovers final parameter");
    }
    {
        // 5. Schema coercion: +42 integer, +3.5 float, anyOf Optional[int], type:[bool,null],
        // double-encoded JSON object, markdown-fenced JSON array, empty string parameter
        const json r = args_of(call("write_file", {
            {"path", ""},
            {"limit", "+42"},
            {"score", "+3.5"},
            {"opt_int", "\"99\""},
            {"nullable_bool", "True"},
            {"meta", "\"{\\\"k\\\": 7, \\\"v\\\": true}\""},
            {"tags", "```json\n[\"alpha\", \"beta\"]\n```"}
        }));
        check(r["path"].is_string() && r["path"] == "", "empty string parameter preserved");
        check(r["limit"].is_number_integer() && r["limit"] == 42, "+42 decodes to integer 42");
        check(r["score"].is_number_float() && r["score"].get<double>() == 3.5, "+3.5 decodes to float 3.5");
        check(r["opt_int"].is_number_integer() && r["opt_int"] == 99, "anyOf[integer,null] unquotes \"99\" -> 99");
        check(r["nullable_bool"].is_boolean() && r["nullable_bool"] == true, "type:[boolean,null] decodes True -> true");
        check(r["meta"].is_object() && r["meta"]["k"] == 7 && r["meta"]["v"] == true,
              "double-encoded JSON object string unwraps to object");
        check(r["tags"].is_array() && r["tags"].size() == 2 && r["tags"][0] == "alpha",
              "markdown-fenced JSON array unwraps to array");
    }
    {
        // 6. Zero-parameter tool call
        const std::string zero_arg = "<tool_call>\n<function=no_schema>\n</function>\n</tool_call>";
        const json r = args_of(zero_arg);
        check(r.is_object() && r.empty(), "zero-parameter tool call decodes to empty object {}");
    }
    {
        // 7. JSON fallback with "parameters" alias + stringified schema coercion + key order preservation
        const std::string jfb =
            "<tool_call>{\"name\":\"write_file\",\"parameters\":{\"path\":\"/tmp/j.py\",\"limit\":\"25\",\"overwrite\":\"True\"}}</tool_call>";
        std::string clean;
        json calls;
        Qwen4ChatEncoder::parse_tool_calls(jfb, clean, calls, tools(), "call_");
        check(calls.size() == 1, "JSON fallback with 'parameters' key parses cleanly");
        if (calls.size() == 1) {
            const std::string as = calls[0]["function"]["arguments"].get<std::string>();
            auto a = json::parse(as);
            check(a["path"] == "/tmp/j.py" && a["limit"] == 25 && a["overwrite"] == true,
                  "JSON fallback applies schema coercion for int and bool");
            check(as.find("\"path\"") < as.find("\"limit\"") && as.find("\"limit\"") < as.find("\"overwrite\""),
                  "JSON fallback preserves key order");
        }
    }
    {
        // 8. Multi-line blank lines inside parameter preserved (only single XML wrapper \n stripped)
        const std::string multi_nl = "\nline1\n\nline2\n";
        const json r = args_of(call("write_file", {{"content", multi_nl}}));
        check(r["content"] == multi_nl, "leading/trailing intentional blank lines inside parameter preserved");
    }
    {
        // 9. Extra unschemed parameter emitted after a valid array/object JSON parameter must not
        //    swallow `</parameter>\n<parameter=name>...` into the JSON parameter and break it.
        const std::string raw = call("write_file", {
            {"tags", "[\"alpha\", \"beta\"]"},
            {"hallucinated_name", "terminal"}
        });
        const json r = args_of(raw);
        check(r["tags"].is_array() && r["tags"].size() == 2 && r["tags"][0] == "alpha" && r["tags"][1] == "beta",
              "extra unschemed parameter after valid JSON array keeps array intact");
        check(r.contains("hallucinated_name") && r["hallucinated_name"] == "terminal",
              "extra unschemed parameter parsed separately instead of corrupting array");

        const std::string raw_obj = call("write_file", {
            {"meta", "{\"cmd\":\"echo ok\"}"},
            {"name", "tool_call"}
        });
        const json ro = args_of(raw_obj);
        check(ro["meta"].is_object() && ro["meta"]["cmd"] == "echo ok",
              "extra unschemed parameter after valid JSON object keeps object intact");
    }

    std::printf("== tool call params: %s (%d failed) ==\n", g_fail ? "FAILED" : "passed", g_fail);
    return g_fail ? 1 : 0;
}
