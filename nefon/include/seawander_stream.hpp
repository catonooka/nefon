#pragma once
// SeaWander LiveStream v1.0 Primitives for Nefon (C++20, zero external dependencies):
//   1. Exact 1-Pass Jev-CUA Logit Decision & Shannon Entropy Gate
//   2. Compact Action Bytecode (CAB) Parser -> Structured Actions (2-12 tokens vs 70-175 JSON tokens!)
//   3. Zero-Dependency RFC 6455 Binary WebSocket Server (persistent full-duplex frame/cancel streaming)

#include <atomic>
#include <cstdint>
#include <functional>
#include <json.hpp>
#include <string>
#include <thread>
#include <vector>

namespace hf {
namespace dsv41 {

// ---------------------------------------------------------------------------
// 1. Exact 1-Pass Jev Logit Softmax & Shannon Entropy Evaluator
// ---------------------------------------------------------------------------

struct JevCandidate {
    std::string label;
    int32_t token_id = -1;
};

struct JevDecision {
    std::string choice;
    int best_index = -1;
    double probability = 0.0;
    double entropy_nats = 0.0;
    double max_entropy_nats = 0.0;
    double normalized_entropy = 0.0; // entropy / ln(K) in [0, 1]
    double p_act = 0.0;
    double p_wait = 0.0;
    double p_esc = 0.0;
    bool escalate_s2 = false;
    std::vector<std::pair<std::string, double>> distribution;

    nlohmann::json to_json() const;
};

// Compute exact softmax & Shannon entropy over candidate token IDs directly from full FP32 logits.
JevDecision evaluate_jev_logits(
    const float* logits,
    int vocab_size,
    const std::vector<JevCandidate>& candidates,
    double temperature = 1.0,
    double entropy_threshold = 0.78
);

// SH-1: 3-Way Orthogonal Jev-CUA Gate ({ACT, WAIT, ESC}) immune to synonymous-opcode entropy misfires!
// Escalates to System-2 <think> ONLY when p_esc > esc_threshold OR stuck_streak >= 2 (never when C vs B vs K split!).
JevDecision evaluate_jev_cua_orthogonal(
    const float* logits,
    int vocab_size,
    const std::vector<JevCandidate>& candidates,
    int stuck_streak = 0,
    double esc_threshold = 0.35,
    double temperature = 1.0
);

// ---------------------------------------------------------------------------
// 2. Compact Action Bytecode (CAB) Parser
// ---------------------------------------------------------------------------
// Grammar (single line terminated by '\n'):
//   C <id>                 -> click(id)
//   DC <id>                -> click(id, clicks=2)
//   RC <id>                -> click(id, button="right")
//   X <x> <y>              -> click_xy(x, y)
//   DX <x> <y>             -> click_xy(x, y, clicks=2)
//   RX <x> <y>             -> click_xy(x, y, button="right")
//   DR <x1> <y1> <x2> <y2> -> drag(x1, y1, x2, y2)
//   F <id> "<text>"        -> fill(id, text)
//   T "<text>"             -> type(text)
//   TE "<text>"            -> type(text, press_enter=true)
//   K <k1+k2...>           -> hotkey([k1, k2, ...])
//   S <dir> <amt>          -> scroll(direction, amount)
//   O "<app>"              -> open_app(app)
//   H <id> "<tip>"         -> highlight_overlay(id, tip)  (Skydive App Guidance!)
//   HX <x> <y> "<tip>"     -> highlight_xy(x, y, tip)
//   W <ms>                 -> wait(ms)
//   D "<answer>"           -> done(final_answer)
//   WA "<substr>" <ms> C   -> AAPT server-compiled guard: wait up to <ms> for AX matching <substr>, then click (~15ms reaction!)
//   WD "<substr>" <ms>     -> AAPT server-compiled guard: wait for AX <substr> value to change, then finish with verified value
//   B <cmd1> ; <cmd2> ...  -> MPC batched trajectory chunk (up to 12 actions!)
//   ?                      -> escalate to System-2 <think>

struct CabParseResult {
    std::string raw_cab;
    std::string status = "continue"; // "continue" | "done" | "wait" | "escalate" | "error"
    std::string final_answer;
    nlohmann::json actions = nlohmann::json::array();
    nlohmann::json overlays = nlohmann::json::array();
    int wait_ms = 0;

    nlohmann::json to_json() const;
};

CabParseResult parse_cab_line(const std::string& line);

// Default system prompt teaching DeepSeek-V4.1-Flash the ultra-compact CAB codebook & Video-Tube format.
const char* seawander_cab_system_prompt();

// ---------------------------------------------------------------------------
// 3. Zero-Dependency RFC 6455 Binary WebSocket Server (Loopback / Ingress Proxy)
// ---------------------------------------------------------------------------
// Wire framing for SeaWander LiveStream binary frames:
//   Client -> Server:
//     [0x01] FRAME:   4B header_json_len (big-endian uint32) + header_json UTF-8 + raw image bytes (JPEG/PNG/RGB24)
//     [0x02] CANCEL:  instant barge-in cancel (aborts in-flight LLM generation on this connection!)
//     [0x03] RESET:   reset streaming session & Delta-ViT keyframe
//     [0x04] PING:    keepalive ping -> Server replies [0x84] PONG
//   Server -> Client:
//     [0x81] ACTION:  UTF-8 JSON payload (actions, overlays, status, gate, entropy, timings)
//     [0x82] ACK:     UTF-8 JSON ack for CANCEL / RESET
//     [0x83] ERROR:   UTF-8 JSON error
//     [0x84] PONG:    empty or echoed payload

enum class SwFrameType : uint8_t {
    ClientFrame     = 0x01,
    ClientCancel    = 0x02,
    ClientReset     = 0x03,
    ClientPing      = 0x04,
    ClientPreEncode = 0x05,
    ClientIngest    = 0x06,
    ServerAction    = 0x81,
    ServerAck       = 0x82,
    ServerError     = 0x83,
    ServerPong      = 0x84,
};

// Pure-C++ (<0.5 ms, 0 VRAM) zero-AX visual button box proposal (for Canvas / Blender / Games)
std::string detect_visual_boxes_compact(
    const uint8_t* rgb24,
    int img_w,
    int img_h,
    int logical_w,
    int logical_h,
    int max_boxes = 12
);

// RFC 6455 Sec-WebSocket-Accept helper (pure C++20 SHA-1 + Base64, exposed for unit tests)
std::string ws_compute_accept_key(const std::string& client_key);

class SeaWanderWsServer {
public:
    using AuthFn = std::function<bool(const std::string& auth_header, const std::string& x_api_key, const std::string& query_key)>;
    using FrameHandlerFn = std::function<std::string(
        const std::string& conn_id,
        const nlohmann::json& header,
        const uint8_t* img_bytes,
        size_t img_len,
        const std::atomic<bool>& cancel_flag
    )>;
    using PreEncodeHandlerFn = std::function<std::string(
        const std::string& conn_id,
        const nlohmann::json& header,
        const uint8_t* img_bytes,
        size_t img_len
    )>;
    using ResetHandlerFn = std::function<void(const std::string& conn_id, const std::string& session_id)>;

    SeaWanderWsServer() = default;
    ~SeaWanderWsServer();

    SeaWanderWsServer(const SeaWanderWsServer&) = delete;
    SeaWanderWsServer& operator=(const SeaWanderWsServer&) = delete;

    bool start(const std::string& host, int port,
               AuthFn auth_fn,
               FrameHandlerFn on_frame,
               ResetHandlerFn on_reset,
               PreEncodeHandlerFn on_pre_encode = nullptr,
               PreEncodeHandlerFn on_ingest = nullptr);
    void stop();
    bool running() const { return running_.load(std::memory_order_acquire); }
    int port() const { return port_; }

private:
    void accept_loop();
    void handle_client(int fd, std::string conn_id);

    int listen_fd_ = -1;
    int port_ = 0;
    std::atomic<bool> running_{false};
    std::thread accept_thread_;
    AuthFn auth_fn_;
    FrameHandlerFn on_frame_;
    ResetHandlerFn on_reset_;
    PreEncodeHandlerFn on_pre_encode_;
    PreEncodeHandlerFn on_ingest_;
};

} // namespace dsv41
} // namespace hf
