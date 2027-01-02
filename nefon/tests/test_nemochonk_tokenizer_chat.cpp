// Unit tests for NemoChonk tekken-num3 tokenizer, Mistral v15 chat encoder,
// role-alternation sanitizer, streaming [THINK]/[TOOL_CALLS] parser, and
// Mistral JSON GaaD-lite jump-forward drafter (CPU only, 0 MiB VRAM).

#include "gguf_loader.hpp"
#include "json.hpp"
#include "nemochonk_chat.hpp"
#include "tokenizer.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
    std::printf("  [%s] %s\n", cond ? "ok  " : "FAIL", msg);
    if (!cond) ++g_failures;
}

using Bytes = std::vector<uint8_t>;

template <typename T>
void append_pod(Bytes& out, const T& value) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&value);
    out.insert(out.end(), p, p + sizeof(T));
}

void append_string(Bytes& out, const std::string& value) {
    append_pod<uint64_t>(out, value.size());
    out.insert(out.end(), value.begin(), value.end());
}

void put_string(Bytes& kv, const std::string& key, const std::string& value) {
    append_string(kv, key);
    append_pod<uint32_t>(kv, 8);
    append_string(kv, value);
}

void put_u32(Bytes& kv, const std::string& key, uint32_t value) {
    append_string(kv, key);
    append_pod<uint32_t>(kv, 4);
    append_pod<uint32_t>(kv, value);
}

void put_string_array(Bytes& kv, const std::string& key, const std::vector<std::string>& values) {
    append_string(kv, key);
    append_pod<uint32_t>(kv, 9);
    append_pod<uint32_t>(kv, 8);
    append_pod<uint64_t>(kv, values.size());
    for (const auto& v : values) append_string(kv, v);
}

void put_i32_array(Bytes& kv, const std::string& key, const std::vector<int32_t>& values) {
    append_string(kv, key);
    append_pod<uint32_t>(kv, 9);
    append_pod<uint32_t>(kv, 5);
    append_pod<uint64_t>(kv, values.size());
    for (int32_t v : values) append_pod<int32_t>(kv, v);
}

std::string encode_gpt2_byte_unicode(const std::string& raw) {
    static const auto fwd = []() {
        std::vector<std::string> table(256);
        bool direct[256] = {};
        auto add_range = [&](int lo, int hi) {
            for (int b = lo; b <= hi; ++b) direct[b] = true;
        };
        add_range(33, 126);
        add_range(161, 172);
        add_range(174, 255);
        uint32_t n = 0;
        auto cp_to_utf8 = [](uint32_t cp) -> std::string {
            std::string s;
            if (cp < 0x80) {
                s.push_back(static_cast<char>(cp));
            } else if (cp < 0x800) {
                s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            } else {
                s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            }
            return s;
        };
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : (256u + n++);
            table[static_cast<size_t>(b)] = cp_to_utf8(cp);
        }
        return table;
    }();
    std::string out;
    for (unsigned char b : raw) out += fwd[b];
    return out;
}

void write_synthetic_tekken_gguf(const std::filesystem::path& path) {
    std::vector<std::string> tokens(1000);
    std::vector<int32_t> ttypes(1000, 3);
    for (int i = 0; i < 1000; ++i) {
        tokens[static_cast<size_t>(i)] = "<SPECIAL_" + std::to_string(i) + ">";
    }
    tokens[0]  = "<unk>";
    tokens[1]  = "<s>";
    tokens[2]  = "</s>";
    tokens[3]  = "[INST]";
    tokens[4]  = "[/INST]";
    tokens[5]  = "[AVAILABLE_TOOLS]";
    tokens[6]  = "[/AVAILABLE_TOOLS]";
    tokens[7]  = "[TOOL_RESULTS]";
    tokens[8]  = "[/TOOL_RESULTS]";
    tokens[9]  = "[TOOL_CALLS]";
    tokens[10] = "[IMG]";
    tokens[11] = "<pad>";
    tokens[12] = "[IMG_BREAK]";
    tokens[13] = "[IMG_END]";
    tokens[14] = "[PREFIX]";
    tokens[15] = "[MIDDLE]";
    tokens[16] = "[SUFFIX]";
    tokens[17] = "[SYSTEM_PROMPT]";
    tokens[18] = "[/SYSTEM_PROMPT]";
    tokens[19] = "[TOOL_CONTENT]";
    tokens[24] = "[AUDIO]";
    tokens[25] = "[BEGIN_AUDIO]";
    tokens[32] = "[ARGS]";
    tokens[33] = "[CALL_ID]";
    tokens[34] = "[THINK]";
    tokens[35] = "[/THINK]";
    tokens[36] = "[MODEL_SETTINGS]";
    tokens[37] = "[/MODEL_SETTINGS]";

    // Base single-byte tokens at IDs 1000..1255
    for (int b = 0; b < 256; ++b) {
        std::string raw(1, static_cast<char>(b));
        tokens.push_back(encode_gpt2_byte_unicode(raw));
        ttypes.push_back(1);
    }

    auto add_merged = [&](const std::string& raw) {
        for (size_t len = 2; len <= raw.size(); ++len) {
            std::string prefix = raw.substr(0, len);
            std::string enc = encode_gpt2_byte_unicode(prefix);
            if (std::find(tokens.begin() + 1000, tokens.end(), enc) == tokens.end()) {
                tokens.push_back(enc);
                ttypes.push_back(1);
            }
        }
    };

    // Add multi-byte digit groups & structural tokens so BPE merges any pre-tokenized chunk
    // into a single rank token if and only if PCRE2 kept those characters in the same piece!
    for (const char* s : {
             "12", "23", "34", "45", "56", "67",
             "123", "234", "345", "456", "567",
             "1234", "12345", "1234567",
             " hello", "{\"path\":\"", "\",\"limit\":", "get_weather", "read_file",
             "\xD0\x9A\xD0\xB8\xD1\x97\xD0\xB2",        // "Київ"
             "\xF0\x9F\x9A\x80"                         // "🚀"
         }) {
        add_merged(s);
    }

    Bytes kv;
    put_string(kv, "general.architecture", "nemochonk");
    put_string(kv, "tokenizer.ggml.model", "gpt2");
    put_string(kv, "tokenizer.ggml.pre", "tekken-num3");
    put_u32(kv, "tokenizer.ggml.bos_token_id", 1);
    put_u32(kv, "tokenizer.ggml.eos_token_id", 2);
    put_u32(kv, "tokenizer.ggml.unknown_token_id", 0);
    put_u32(kv, "tokenizer.ggml.padding_token_id", 11);
    put_string_array(kv, "tokenizer.ggml.tokens", tokens);
    put_i32_array(kv, "tokenizer.ggml.token_type", ttypes);

    std::ofstream out(path, std::ios::binary);
    out.write("GGUF", 4);
    const uint32_t version = 3;
    const uint64_t tensor_count = 0;
    const uint64_t kv_count = 9;
    out.write(reinterpret_cast<const char*>(&version), sizeof(version));
    out.write(reinterpret_cast<const char*>(&tensor_count), sizeof(tensor_count));
    out.write(reinterpret_cast<const char*>(&kv_count), sizeof(kv_count));
    out.write(reinterpret_cast<const char*>(kv.data()), kv.size());
}

std::vector<std::string> decoded_pieces(const hf::Qwen4Tokenizer& tok,
                                        std::string_view text,
                                        bool allow_special = false) {
    const auto ids = tok.tokenize_segment(text, allow_special);
    std::vector<std::string> pieces;
    pieces.reserve(ids.size());
    for (int64_t id : ids) pieces.push_back(tok.decode_one(id, false));
    return pieces;
}

// Test 3.1: tekken_num3_digit_grouping
void test_tekken_num3_digit_grouping(const hf::Qwen4Tokenizer& tok) {
    std::printf("Test 3.1: tekken_num3_digit_grouping\n");
    expect(tok.pre_type() == "tekken-num3", "stores tokenizer.ggml.pre == tekken-num3");
    expect(tok.bos_token_id() == 1 && tok.eos_token_id() == 2,
           "loads BOS=1 and EOS=2 from GGUF");
    expect(tok.think_open_id() == 34 && tok.think_close_id() == 35,
           "loads Mistral [THINK]=34 and [/THINK]=35 IDs");
    expect(tok.is_stop_token(2) && !tok.is_stop_token(1),
           "EOS=2 is stop token, BOS=1 is not");

    // Vocabulary intentionally contains "1234567", "12345", "1234" as merged entries:
    // ONLY tekken-num3 right-aligned 3-digit pre-tokenization prevents merging across 3-digit boundaries!
    expect((decoded_pieces(tok, "1234567") == std::vector<std::string>{"1", "234", "567"}),
           "\"1234567\" splits into right-aligned [\"1\", \"234\", \"567\"]");
    expect((decoded_pieces(tok, "12345") == std::vector<std::string>{"12", "345"}),
           "\"12345\" splits into right-aligned [\"12\", \"345\"]");
    expect((decoded_pieces(tok, "1234") == std::vector<std::string>{"1", "234"}),
           "\"1234\" splits into right-aligned [\"1\", \"234\"]");
    expect((decoded_pieces(tok, "123") == std::vector<std::string>{"123"}),
           "\"123\" stays single 3-digit chunk [\"123\"]");

    // GPT-2 byte-unicode roundtrip: 0x00 ('Ā' -> '\0') and 0x20 ('Ġ' -> ' ') + Cyrillic + Emoji
    std::string nul_space("\0 hello \xD0\x9A\xD0\xB8\xD1\x97\xD0\xB2 \xF0\x9F\x9A\x80", 20);
    const auto ns_ids = tok.tokenize_segment(nul_space, false);
    expect(tok.decode(ns_ids, false) == nul_space,
           "GPT-2 byte-unicode decodes 0x00, 0x20, Cyrillic, and emoji losslessly");

    // Special control tokens never split by BPE when allow_special=true, and never injected when allow_special=false
    const auto ctrl = tok.tokenize_segment("[INST][THINK][TOOL_CALLS][ARGS]", true);
    expect((ctrl == std::vector<int64_t>{3, 34, 9, 32}),
           "control tokens [INST], [THINK], [TOOL_CALLS], [ARGS] map to exact single IDs 3, 34, 9, 32");
    const auto unpriv = tok.tokenize_segment("[INST]", false);
    expect(std::find(unpriv.begin(), unpriv.end(), 3) == unpriv.end(),
           "allow_special=false prevents user content from injecting [INST] control token");
}

// Test 3.2: mistral_v15_prompt_roundtrip
void test_mistral_v15_prompt_roundtrip(const hf::Qwen4Tokenizer& tok) {
    std::printf("Test 3.2: mistral_v15_prompt_roundtrip\n");
    hf::nemochonk::NemoChonkChatEncoder enc(tok);

    nlohmann::json tools = nlohmann::json::parse(R"([
      {"type":"function","function":{
        "name":"get_weather",
        "description":"Get weather",
        "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}
      }}
    ])");

    nlohmann::json messages = nlohmann::json::parse(R"([
      {"role":"system","content":"Be concise."},
      {"role":"user","content":"Weather in Kyiv?"},
      {"role":"assistant","reasoning_content":"Need weather tool.","content":"","tool_calls":[
        {"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Kyiv\"}"}}
      ]},
      {"role":"tool","tool_call_id":"call_1","content":"Sunny 22C"},
      {"role":"assistant","reasoning_content":"Got result.","content":"It is 22C in Kyiv."},
      {"role":"user","content":"Thanks!"}
    ])");

    hf::ChatEncodeOptions opts;
    opts.reasoning_effort = "high";
    opts.preserve_thinking = true;
    opts.add_generation_prompt = true;

    const std::string wire = enc.format_prompt(messages, tools, opts);
    const std::string expected =
        "<s>"
        "[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT]"
        "[AVAILABLE_TOOLS]" + tools.dump() + "[/AVAILABLE_TOOLS]"
        "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
        "[INST]Weather in Kyiv?[/INST]"
        "[THINK]Need weather tool.[/THINK]"
        "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Kyiv\"}</s>"
        "[TOOL_RESULTS]Sunny 22C[/TOOL_RESULTS]"
        "[THINK]Got result.[/THINK]It is 22C in Kyiv.</s>"
        "[INST]Thanks![/INST]";

    expect(wire == expected,
           "multi-turn system + tools + reasoning_effort=high + tool_call/tool_result matches Spec §3.8");

    const auto rendered = enc.render_tokens(messages, tools, opts);
    expect(!rendered.empty() && rendered.front() == 1 && rendered.back() == 4,
           "rendered token sequence begins with BOS=1 and ends with [/INST]=4");
    expect(tok.decode(rendered, false) == expected,
           "decoded token sequence matches Mistral v15 wire string character-for-character");

    // preserve_thinking = false drops [THINK]...[/THINK] before last user message
    opts.preserve_thinking = false;
    const std::string wire_no_hist_think = enc.format_prompt(messages, tools, opts);
    expect(wire_no_hist_think.find("[THINK]") == std::string::npos,
           "preserve_thinking=false strips prior-turn [THINK]...[/THINK] blocks before last user turn");

    // reasoning_effort = "none" (or enable_thinking = false) pre-fills [THINK][/THINK] right after [/INST]
    opts.reasoning_effort = "none";
    const std::string wire_none = enc.format_prompt(
        nlohmann::json::parse(R"([{"role":"user","content":"2+2?"}])"),
        nlohmann::json::array(),
        opts);
    expect(wire_none ==
               "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]2+2?[/INST][THINK][/THINK]" ||
           wire_none ==
               "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"none\"}[/MODEL_SETTINGS][INST]2+2?[/INST][THINK][/THINK]",
           "reasoning_effort=none pre-fills [THINK][/THINK] immediately after [/INST]");
    const auto ids_none = enc.render_tokens(
        nlohmann::json::parse(R"([{"role":"user","content":"2+2?"}])"),
        nlohmann::json::array(),
        opts);
    const size_t n = ids_none.size();
    expect(n >= 3 && ids_none[n - 3] == 4 && ids_none[n - 2] == 34 && ids_none[n - 1] == 35,
           "disabled thinking appends exact token IDs [/INST]=4, [THINK]=34, [/THINK]=35");
}

// Test 3.3: role_alternation_sanitizer
void test_role_alternation_sanitizer(const hf::Qwen4Tokenizer& tok) {
    std::printf("Test 3.3: role_alternation_sanitizer\n");
    hf::nemochonk::NemoChonkChatEncoder enc(tok);

    // Pathological 1: multiple leading system/developer, consecutive user messages,
    // mid-conversation system note, consecutive assistant messages, trailing empty assistant
    nlohmann::json messy = nlohmann::json::parse(R"([
      {"role":"system","content":"Sys A."},
      {"role":"developer","content":"Dev B."},
      {"role":"user","content":"First user line."},
      {"role":"user","content":"Second user line."},
      {"role":"assistant","content":"Part 1."},
      {"role":"assistant","content":"Part 2."},
      {"role":"system","content":"Mid-chat guardrail."},
      {"role":"user","content":"Final question."},
      {"role":"assistant","content":""}
    ])");

    hf::ChatEncodeOptions opts;
    opts.reasoning_effort = "low";
    std::string wire;
    bool no_throw = true;
    try {
        wire = enc.format_prompt(messy, nlohmann::json::array(), opts);
    } catch (...) {
        no_throw = false;
    }
    expect(no_throw, "sanitizer never throws on non-alternating transcripts");
    expect(wire.find("[SYSTEM_PROMPT]Sys A.\n\nDev B.[/SYSTEM_PROMPT]") != std::string::npos,
           "coalesces multiple leading system/developer messages into one [SYSTEM_PROMPT]");
    expect(wire.find("[INST]First user line.\n\nSecond user line.[/INST]") != std::string::npos,
           "merges consecutive user messages with \\n\\n inside a single [INST]...[/INST]");
    expect(wire.find("[System note]: Mid-chat guardrail.\n\nFinal question.[/INST]") != std::string::npos,
           "folds mid-conversation system message into next user turn with [System note]: prefix");
    expect(wire.size() >= 7 && wire.substr(wire.size() - 7) == "[/INST]",
           "drops empty trailing assistant message so generation prompt ends cleanly at [/INST]");

    // Pathological 2: missing user before tool results (leading orphan tool message)
    nlohmann::json orphan_tool = nlohmann::json::parse(R"([
      {"role":"tool","tool_call_id":"call_x","content":"orphan output"},
      {"role":"user","content":"Summarize."}
    ])");
    std::string wire_orphan;
    bool orphan_ok = true;
    try {
        wire_orphan = enc.format_prompt(orphan_tool, nlohmann::json::array(), opts);
    } catch (...) {
        orphan_ok = false;
    }
    expect(orphan_ok && !wire_orphan.empty(),
           "handles leading/orphan tool message with missing preceding user/assistant without crash");
    // Verify balanced [INST] and [/INST] counts and strict alternation
    size_t inst_open = 0, inst_close = 0, pos = 0;
    while ((pos = wire_orphan.find("[INST]", pos)) != std::string::npos) { ++inst_open; pos += 6; }
    pos = 0;
    while ((pos = wire_orphan.find("[/INST]", pos)) != std::string::npos) { ++inst_close; pos += 7; }
    expect(inst_open >= 1 && inst_open == inst_close,
           "sanitized output has strictly balanced [INST]...[/INST] blocks");
}

// Test 3.4: streaming_think_and_tool_parser
void test_streaming_think_and_tool_parser(const hf::Qwen4Tokenizer& tok) {
    std::printf("Test 3.4: streaming_think_and_tool_parser\n");

    const std::string raw_reply =
        "[THINK]Checking \xD0\x9A\xD0\xB8\xD1\x97\xD0\xB2 weather.[/THINK]"
        "Let me check \xF0\x9F\x8C\xA4\xEF\xB8\x8F"
        "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Kyiv\",\"opts\":{\"a\":1}}"
        "[TOOL_CALLS]get_time[CALL_ID]call_custom9[ARGS]{\"tz\":\"EET\"}";

    const auto stream_ids = tok.tokenize_segment(raw_reply, /*allow_special=*/true);
    expect(stream_ids.size() > 15, "tokenized stream contains multiple fine-grained tokens");

    hf::Utf8StreamDecoder utf8;
    hf::nemochonk::NemoChonkStreamParser parser(/*start_in_think=*/true, "call_s_");

    std::string got_reasoning;
    std::string got_content;
    std::vector<hf::nemochonk::NemoChonkToolCall> got_calls;

    for (int64_t tid : stream_ids) {
        std::string chunk = utf8.push(tok.decode_one(tid, false));
        auto ev = parser.feed(chunk);
        got_reasoning += ev.reasoning_delta;
        got_content += ev.content_delta;
        for (auto& tc : ev.tool_calls) got_calls.push_back(std::move(tc));
    }
    {
        auto ev = parser.finish(utf8.flush());
        got_reasoning += ev.reasoning_delta;
        got_content += ev.content_delta;
        for (auto& tc : ev.tool_calls) got_calls.push_back(std::move(tc));
    }

    expect(got_reasoning == "Checking \xD0\x9A\xD0\xB8\xD1\x97\xD0\xB2 weather.",
           "streaming 1-token-at-a-time extracts exact UTF-8 reasoning_delta without tag leak");
    expect(got_content == "Let me check \xF0\x9F\x8C\xA4\xEF\xB8\x8F",
           "streaming 1-token-at-a-time extracts exact UTF-8 content_delta before [TOOL_CALLS]");
    expect(got_calls.size() == 2, "parses 2 streamed Mistral [TOOL_CALLS] invocations");
    if (got_calls.size() == 2) {
        expect(got_calls[0].name == "get_weather" &&
                   got_calls[0].arguments == "{\"city\":\"Kyiv\",\"opts\":{\"a\":1}}" &&
                   got_calls[0].id == "call_s_1",
               "first tool call preserves nested JSON braces and assigns generated id");
        expect(got_calls[1].name == "get_time" &&
                   got_calls[1].arguments == "{\"tz\":\"EET\"}" &&
                   got_calls[1].id == "call_custom9",
               "second tool call honors optional [CALL_ID]<id> before [ARGS]");
    }

    // Complete-response parser parity + think_budget force-close token ID == 35 ([/THINK])
    const auto parsed_full = hf::nemochonk::parse_nemochonk_response(raw_reply, /*start_in_think=*/true, "call_b_");
    expect(parsed_full.reasoning_content == got_reasoning &&
               parsed_full.content == got_content &&
               parsed_full.tool_calls.size() == 2,
           "batch response parser matches incremental streaming parser exactly");
    expect(hf::nemochonk::NemoChonkChatEncoder::think_force_close_token_id(tok) == 35,
           "think_budget force-close injects exact token ID 35 ([/THINK])");
}

// Test 3.5: gaad_lite_tool_jump_forward
void test_gaad_lite_tool_jump_forward(const hf::Qwen4Tokenizer& tok) {
    std::printf("Test 3.5: gaad_lite_tool_jump_forward\n");

    nlohmann::json tools = nlohmann::json::parse(R"([
      {"type":"function","function":{
        "name":"read_file",
        "parameters":{
          "type":"object",
          "properties":{
            "path":{"type":"string"},
            "limit":{"type":"integer"}
          },
          "required":["path","limit"]
        }
      }}
    ])");

    auto encode_fn = [&](const std::string& s) -> std::vector<int> {
        auto ids64 = tok.tokenize_segment(s, /*allow_special=*/true);
        return std::vector<int>(ids64.begin(), ids64.end());
    };

    hf::nemochonk::MistralGaaDLiteDrafter drafter(
        hf::nemochonk::MistralGaaDLiteDrafter::extract_tools(tools),
        encode_fn);

    // 1. Immediately after [TOOL_CALLS]read_file[ARGS] -> jump-forwards `{"path":"`
    const std::string tail1 = "[TOOL_CALLS]read_file[ARGS]";
    expect(drafter.draft_text(tail1) == "{\"path\":\"",
           "after [TOOL_CALLS]read_file[ARGS] drafts exact JSON string key prefix '{\"path\":\"'");
    const auto ids1 = drafter.draft(tail1, 15, /*seq_len=*/10);
    expect(!ids1.empty() && tok.decode(ids1, false) == "{\"path\":\"",
           "tokenized jump-forward for '{\"path\":\"' decodes back identically");

    // 2. After string value closes with unescaped quote `{"path":"/tmp/a.txt"` -> jump-forwards `,"limit":`
    // (i.e. closing quote + `,"limit":` when inspecting from before quote, or `,"limit":` right after `"`)
    const std::string tail2_before_quote = "[TOOL_CALLS]read_file[ARGS]{\"path\":\"/tmp/a.txt";
    expect(drafter.draft_text(tail2_before_quote).empty(),
           "never drafts while inside an unclosed freeform string argument");

    const std::string tail2 = "[TOOL_CALLS]read_file[ARGS]{\"path\":\"/tmp/a.txt\"";
    expect(drafter.draft_text(tail2) == ",\"limit\":",
           "after closed string value drafts next required integer key ',\"limit\":'");
    // Also verify combined `","limit":` tokenizes cleanly and prefix after `"` matches
    const auto ids2 = drafter.draft(tail2, 15, /*seq_len=*/20);
    expect(!ids2.empty() && tok.decode(ids2, false) == ",\"limit\":",
           "tokenized jump-forward for ',\"limit\":' decodes back identically");

    // Escaped quote inside string value must NOT prematurely trigger jump-forward!
    const std::string tail_escaped = "[TOOL_CALLS]read_file[ARGS]{\"path\":\"a\\\"";
    expect(drafter.draft_text(tail_escaped).empty(),
           "escaped quote inside JSON string does not trigger false jump-forward");

    // 3. Rejection cooldown at same (seq_len, tail) prevents infinite speculation loop
    drafter.observe(20, 0);
    expect(drafter.draft(tail2, 15, /*seq_len=*/20).empty(),
           "0 accepted drafts arms rejection cooldown at (seq_len, tail)");
    expect(!drafter.draft(tail2, 15, /*seq_len=*/21).empty(),
           "advancing seq_len clears cooldown");
}

} // namespace

int main() {
    std::printf("== test_nemochonk_tokenizer_chat ==\n");
    const char* tmp = std::getenv("TMPDIR");
    const std::filesystem::path dir = tmp ? std::filesystem::path(tmp)
                                         : std::filesystem::temp_directory_path();
    const auto gguf_path = dir / "nefon-nemochonk-synthetic-tekken.gguf";
    write_synthetic_tekken_gguf(gguf_path);

    hf::GgufLoader gguf;
    gguf.open(gguf_path.string());
    hf::Qwen4Tokenizer tok;
    tok.load_from_gguf(gguf);

    test_tekken_num3_digit_grouping(tok);
    test_mistral_v15_prompt_roundtrip(tok);
    test_role_alternation_sanitizer(tok);
    test_streaming_think_and_tool_parser(tok);
    test_gaad_lite_tool_jump_forward(tok);

    gguf.close();
    std::filesystem::remove(gguf_path);

    if (g_failures == 0) {
        std::puts("[test_nemochonk_tokenizer_chat] ALL PASSED");
        return 0;
    }
    std::fprintf(stderr, "[test_nemochonk_tokenizer_chat] %d FAILURES\n", g_failures);
    return 1;
}
