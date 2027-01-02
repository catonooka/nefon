#pragma once

// Mistral v15 chat encoder, role-alternation sanitizer, streaming [THINK]/[TOOL_CALLS]
// parser, OpenAI/Anthropic converters, and Mistral JSON GaaD-lite jump-forward drafter
// for NemoChonk-Nano-95B-A7B (Spec §3.8).
//
// Pure C++20 / CPU only (0 MiB VRAM).

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chat_encoder.hpp"
#include "json.hpp"
#include "tokenizer.hpp"

namespace hf::nemochonk {

struct NemoChonkToolCall {
    std::string id;
    std::string name;
    std::string arguments; // JSON object string

    nlohmann::json to_openai_json() const {
        return {
            {"id", id},
            {"type", "function"},
            {"function", {
                {"name", name},
                {"arguments", arguments}
            }}
        };
    }
};

struct ParsedNemoChonkResponse {
    std::string reasoning_content;
    std::string content;
    std::vector<NemoChonkToolCall> tool_calls;

    nlohmann::json openai_tool_calls() const {
        nlohmann::json arr = nlohmann::json::array();
        for (const auto& tc : tool_calls) arr.push_back(tc.to_openai_json());
        return arr;
    }
};

struct NemoChonkStreamDelta {
    std::string reasoning_delta;
    std::string content_delta;
    std::vector<NemoChonkToolCall> tool_calls;
};

// Mistral v15 Chat Encoder + Role-Alternation Sanitizer (Spec §3.8).
class NemoChonkChatEncoder {
public:
    static constexpr int64_t kDefaultBosTokenId        = 1;  // <s>
    static constexpr int64_t kDefaultEosTokenId        = 2;  // </s>
    static constexpr int64_t kDefaultThinkOpenTokenId  = 34; // [THINK]
    static constexpr int64_t kDefaultThinkCloseTokenId = 35; // [/THINK]

    explicit NemoChonkChatEncoder(const Qwen4Tokenizer& tok) : tok_(tok) {}

    // Returns canonical MODEL_SETTINGS effort ("low", "high", "max") and whether
    // thinking is enabled (when false, `[THINK][/THINK]` is pre-filled after `[/INST]`).
    static std::pair<std::string, bool> normalize_thinking_controls(
        std::optional<bool> enable_thinking,
        const std::string& reasoning_effort);

    // Role-alternation sanitizer:
    //  - Coalesces leading system/developer messages into one system message
    //  - Folds mid-conversation system/developer messages into the next user turn (`[System note]: ...`)
    //  - Merges consecutive user messages with `\n\n`
    //  - Merges consecutive assistant messages cleanly
    //  - Reorders consecutive tool messages to match preceding assistant tool_calls IDs
    //  - Ensures non-empty conversation and drops empty trailing assistant messages when generating
    static nlohmann::json sanitize_messages(
        const nlohmann::json& messages,
        bool add_generation_prompt = true);

    // Normalize OpenAI or Anthropic tool definitions into OpenAI function-tool JSON array.
    static nlohmann::json normalize_tools(const nlohmann::json& tools);

    std::vector<EncodeSegment> encode_segments(
        const nlohmann::json& messages,
        const nlohmann::json& tools = nlohmann::json::array(),
        const ChatEncodeOptions& opts = {}) const;

    std::string format_prompt(
        const nlohmann::json& messages,
        const nlohmann::json& tools = nlohmann::json::array(),
        const ChatEncodeOptions& opts = {}) const;

    std::vector<int64_t> render_tokens(
        const nlohmann::json& messages,
        const nlohmann::json& tools = nlohmann::json::array(),
        const ChatEncodeOptions& opts = {}) const;

    // Shared prefix length covering `<s>` + `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]` +
    // `[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]` + `[MODEL_SETTINGS]...[/MODEL_SETTINGS]`.
    size_t system_prefix_len(const int64_t* ids, size_t n) const;

    // Exact token ID (`35` = `[/THINK]`) injected when `think_budget` is exhausted.
    static int64_t think_force_close_token_id(const Qwen4Tokenizer& tok);

    // Forced tool-call prompt suffix segments (`[TOOL_CALLS]<name>[ARGS]` or `[TOOL_CALLS]`).
    static std::vector<EncodeSegment> forced_tool_segments(const std::string& forced_tool_name = {});

private:
    const Qwen4Tokenizer& tok_;
};

// Incremental streaming state machine for Mistral v15 assistant output:
// splits `[THINK]...[/THINK]` into `reasoning_delta`, prose into `content_delta`,
// and `[TOOL_CALLS]<name>([CALL_ID]<id>)?[ARGS]<json>` into `NemoChonkToolCall`s
// without leaking partial control markers across token boundaries.
class NemoChonkStreamParser {
public:
    explicit NemoChonkStreamParser(
        bool start_in_think = true,
        std::string id_prefix = "call_",
        bool parse_tools = true,
        int max_tools = 0);

    NemoChonkStreamDelta feed(std::string_view delta);
    NemoChonkStreamDelta finish(std::string_view tail_delta = {});

    bool in_think() const { return mode_ == Mode::Thinking; }
    bool in_tool_call() const { return mode_ == Mode::ToolHeader || mode_ == Mode::ToolArgs; }
    int emitted_tool_count() const { return call_idx_; }

private:
    enum class Mode {
        Init,
        Thinking,
        Content,
        ToolHeader,
        ToolArgs
    };

    void step(NemoChonkStreamDelta& out, bool finishing);

    Mode mode_ = Mode::Init;
    bool start_in_think_ = true;
    std::string id_prefix_;
    bool parse_tools_ = true;
    int max_tools_ = 0;
    int call_idx_ = 0;
    std::string buf_;
    std::string cur_tool_name_;
    std::string cur_call_id_;
};

// Complete-response parser built on the exact same state machine for 100% streaming/batch parity.
ParsedNemoChonkResponse parse_nemochonk_response(
    std::string_view raw_text,
    bool start_in_think = true,
    const std::string& id_prefix = "call_",
    bool parse_tools = true,
    int max_tools = 0);

// Tool parameter schema for Mistral JSON GaaD-lite jump-forward drafting.
struct MistralGaaDParam {
    std::string name;
    std::string type; // "string", "integer", "number", "boolean", "object", "array", ""
    bool required = false;
};

struct MistralGaaDToolDef {
    std::string name;
    std::vector<MistralGaaDParam> params; // required order first
};

// Deterministic JSON grammar jump-forward drafter for Mistral `[TOOL_CALLS]<name>[ARGS]`:
// emits structural JSON prefixes (`{"<p0>":"` / `{"<p0>":`, `,"<p_next>":"` / `,"<p_next>":`, `}`)
// at unambiguous schema boundaries with zero VRAM overhead.
class MistralGaaDLiteDrafter {
public:
    using EncodeFn = std::function<std::vector<int>(const std::string&)>;
    static constexpr int kMaxDraftTokens = 15;

    MistralGaaDLiteDrafter() = default;
    MistralGaaDLiteDrafter(
        std::vector<MistralGaaDToolDef> tools,
        EncodeFn encode,
        std::string forced_tool_name = {},
        bool enabled = true);

    static std::vector<MistralGaaDToolDef> extract_tools(const nlohmann::json& tools);

    bool enabled() const { return enabled_; }
    void set_enabled(bool v) { enabled_ = v; }

    std::string draft_text(std::string_view tail) const;
    std::vector<int64_t> draft(std::string_view tail, int max_draft, int64_t seq_len = 0);
    void observe(int64_t seq_len, int accepted_drafts);

private:
    struct Candidate {
        std::string suffix;
        std::string anchor;
    };

    const MistralGaaDToolDef* find_tool(std::string_view name) const;
    const MistralGaaDToolDef* tool_for_prefix(std::string_view prefix) const;
    Candidate candidate(std::string_view tail) const;
    std::vector<int> encode_suffix(const std::string& suffix, const std::string& anchor) const;

    std::vector<MistralGaaDToolDef> tools_;
    EncodeFn encode_;
    std::string forced_tool_name_;
    bool enabled_ = true;

    bool cooldown_active_ = false;
    int64_t cooldown_seq_len_ = 0;
    std::string cooldown_tail_;
    int64_t last_seq_len_ = 0;
    std::string last_tail_;
};

} // namespace hf::nemochonk
