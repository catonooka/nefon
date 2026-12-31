#include "seawander_stream.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <sstream>

namespace hf {
namespace dsv41 {

using json = nlohmann::json;

// ===========================================================================
// 1. Exact 1-Pass Jev Logit Softmax & Shannon Entropy Evaluator
// ===========================================================================

json JevDecision::to_json() const {
    json dist = json::object();
    for (const auto& [k, v] : distribution) dist[k] = v;
    return {
        {"choice", choice},
        {"best_index", best_index},
        {"probability", probability},
        {"entropy_nats", entropy_nats},
        {"max_entropy_nats", max_entropy_nats},
        {"normalized_entropy", normalized_entropy},
        {"escalate_s2", escalate_s2},
        {"distribution", std::move(dist)}
    };
}

JevDecision evaluate_jev_logits(
    const float* logits,
    int vocab_size,
    const std::vector<JevCandidate>& candidates,
    double temperature,
    double entropy_threshold
) {
    JevDecision out;
    if (!logits || vocab_size <= 0 || candidates.empty()) return out;
    const double inv_t = 1.0 / std::max(1e-4, temperature);
    std::vector<double> vals;
    vals.reserve(candidates.size());
    double max_v = -1e300;
    for (const auto& c : candidates) {
        double v = -1e30;
        if (c.token_id >= 0 && c.token_id < vocab_size) {
            v = static_cast<double>(logits[c.token_id]) * inv_t;
        }
        vals.push_back(v);
        if (v > max_v) max_v = v;
    }
    double sum_e = 0.0;
    std::vector<double> probs(candidates.size(), 0.0);
    for (size_t i = 0; i < vals.size(); ++i) {
        probs[i] = std::exp(vals[i] - max_v);
        sum_e += probs[i];
    }
    if (sum_e <= 0.0) sum_e = 1.0;

    double best_p = -1.0;
    int best_i = 0;
    double ent = 0.0;
    out.distribution.reserve(candidates.size());
    for (size_t i = 0; i < probs.size(); ++i) {
        const double p = probs[i] / sum_e;
        out.distribution.emplace_back(candidates[i].label, p);
        if (p > 1e-15) ent -= p * std::log(p);
        if (p > best_p) {
            best_p = p;
            best_i = static_cast<int>(i);
        }
    }
    out.best_index = best_i;
    out.choice = candidates[static_cast<size_t>(best_i)].label;
    out.probability = best_p;
    out.entropy_nats = ent;
    out.max_entropy_nats = (candidates.size() > 1) ? std::log(static_cast<double>(candidates.size())) : 1.0;
    out.normalized_entropy = (out.max_entropy_nats > 0.0) ? (ent / out.max_entropy_nats) : 0.0;
    out.escalate_s2 = (out.choice == "?" || out.choice == "THINK" || ent > entropy_threshold);
    return out;
}

// ===========================================================================
// 2. Compact Action Bytecode (CAB) Parser & Codebook Prompt
// ===========================================================================

namespace {

static std::string trim_cab(std::string s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

// Tokenize a single CAB command respecting quoted strings "..."
static std::vector<std::string> split_cab_args(const std::string& s) {
    std::vector<std::string> args;
    size_t i = 0, n = s.size();
    while (i < n) {
        while (i < n && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        if (i >= n) break;
        if (s[i] == '"' || s[i] == '\'') {
            const char q = s[i++];
            std::string tok;
            while (i < n && s[i] != q) {
                if (s[i] == '\\' && i + 1 < n) {
                    const char nx = s[++i];
                    if (nx == 'n') tok.push_back('\n');
                    else if (nx == 't') tok.push_back('\t');
                    else tok.push_back(nx);
                } else {
                    tok.push_back(s[i]);
                }
                ++i;
            }
            if (i < n && s[i] == q) ++i;
            args.push_back(std::move(tok));
        } else {
            const size_t start = i;
            while (i < n && !std::isspace(static_cast<unsigned char>(s[i]))) ++i;
            args.push_back(s.substr(start, i - start));
        }
    }
    return args;
}

static bool parse_int_strict(const std::string& s, int& out) {
    if (s.empty()) return false;
    try {
        size_t pos = 0;
        // Tolerate "#14" or "[14]" prefixes if model emits them
        std::string clean = s;
        if (!clean.empty() && clean.front() == '#') clean.erase(clean.begin());
        if (clean.size() >= 2 && clean.front() == '[' && clean.back() == ']') {
            clean = clean.substr(1, clean.size() - 2);
        }
        int v = std::stoi(clean, &pos);
        if (pos == 0) return false;
        out = v;
        return true;
    } catch (...) {
        return false;
    }
}

static bool parse_single_cab_cmd(const std::string& raw, CabParseResult& out) {
    std::string cmd = trim_cab(raw);
    if (cmd.empty()) return false;
    auto args = split_cab_args(cmd);
    if (args.empty()) return false;

    std::string op = args[0];
    for (auto& c : op) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));

    if (op == "?" || op == "THINK" || op == "ESCALATE") {
        out.status = "escalate";
        return true;
    }
    if (op == "W" || op == "WAIT") {
        int ms = 80;
        if (args.size() >= 2) parse_int_strict(args[1], ms);
        out.wait_ms = std::clamp(ms, 20, 5000);
        if (out.actions.empty()) out.status = "wait";
        else out.actions.push_back({{"type", "wait"}, {"ms", out.wait_ms}});
        return true;
    }
    if (op == "D" || op == "DONE") {
        // Never allow a premature D inside a B action batch to swallow unexecuted actions!
        if (!out.actions.empty()) return true;
        out.status = "done";
        if (args.size() >= 2) {
            std::string ans = args[1];
            for (size_t k = 2; k < args.size(); ++k) { ans.push_back(' '); ans += args[k]; }
            out.final_answer = std::move(ans);
        }
        return true;
    }
    if (op == "C" || op == "DC" || op == "RC") {
        int id = 0;
        if (args.size() < 2 || !parse_int_strict(args[1], id)) return false;
        json act = {{"type", "click"}, {"id", id}};
        if (op == "DC") act["clicks"] = 2;
        if (op == "RC") act["button"] = "right";
        out.actions.push_back(std::move(act));
        return true;
    }
    if (op == "X" || op == "DX" || op == "RX") {
        int x = 0, y = 0;
        if (args.size() < 3 || !parse_int_strict(args[1], x) || !parse_int_strict(args[2], y)) return false;
        json act = {{"type", "click_xy"}, {"x", x}, {"y", y}};
        if (op == "DX") act["clicks"] = 2;
        if (op == "RX") act["button"] = "right";
        out.actions.push_back(std::move(act));
        return true;
    }
    if (op == "DR" || op == "DRAG") {
        int x1 = 0, y1 = 0, x2 = 0, y2 = 0;
        if (args.size() < 5 || !parse_int_strict(args[1], x1) || !parse_int_strict(args[2], y1) ||
            !parse_int_strict(args[3], x2) || !parse_int_strict(args[4], y2)) return false;
        out.actions.push_back({{"type", "drag"}, {"x1", x1}, {"y1", y1}, {"x2", x2}, {"y2", y2}});
        return true;
    }
    if (op == "F" || op == "FILL") {
        int id = 0;
        if (args.size() < 3 || !parse_int_strict(args[1], id)) return false;
        out.actions.push_back({{"type", "fill"}, {"id", id}, {"text", args[2]}, {"clear_first", true}});
        return true;
    }
    if (op == "T" || op == "TE" || op == "TYPE") {
        if (args.size() < 2) return false;
        std::string txt = args[1];
        for (size_t k = 2; k < args.size(); ++k) { txt.push_back(' '); txt += args[k]; }
        out.actions.push_back({{"type", "type"}, {"text", txt}, {"press_enter", op == "TE"}});
        return true;
    }
    if (op == "K" || op == "HK" || op == "HOTKEY") {
        if (args.size() < 2) return false;
        json keys = json::array();
        std::stringstream ss(args[1]);
        std::string item;
        while (std::getline(ss, item, '+')) {
            item = trim_cab(item);
            if (!item.empty()) keys.push_back(item);
        }
        if (keys.empty()) return false;
        out.actions.push_back({{"type", "hotkey"}, {"keys", std::move(keys)}});
        return true;
    }
    if (op == "S" || op == "SCROLL") {
        std::string dir = (args.size() >= 2) ? args[1] : "down";
        for (auto& c : dir) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (dir != "up" && dir != "down" && dir != "left" && dir != "right") dir = "down";
        int amt = 5;
        if (args.size() >= 3) parse_int_strict(args[2], amt);
        out.actions.push_back({{"type", "scroll"}, {"direction", dir}, {"amount", std::clamp(amt, 1, 40)}});
        return true;
    }
    if (op == "O" || op == "OPEN") {
        if (args.size() < 2) return false;
        std::string app = args[1];
        for (size_t k = 2; k < args.size(); ++k) { app.push_back(' '); app += args[k]; }
        out.actions.push_back({{"type", "open_app"}, {"app", app}});
        return true;
    }
    if (op == "H" || op == "HL") {
        int id = 0;
        if (args.size() < 2 || !parse_int_strict(args[1], id)) return false;
        std::string tip = (args.size() >= 3) ? args[2] : "";
        out.overlays.push_back({{"type", "highlight_id"}, {"id", id}, {"label", tip}});
        return true;
    }
    if (op == "HX") {
        int x = 0, y = 0;
        if (args.size() < 3 || !parse_int_strict(args[1], x) || !parse_int_strict(args[2], y)) return false;
        std::string tip = (args.size() >= 4) ? args[3] : "";
        out.overlays.push_back({{"type", "highlight_xy"}, {"x", x}, {"y", y}, {"label", tip}});
        return true;
    }
    return false;
}

} // namespace

json CabParseResult::to_json() const {
    return {
        {"raw_cab", raw_cab},
        {"status", status},
        {"final_answer", final_answer},
        {"actions", actions},
        {"overlays", overlays},
        {"wait_ms", wait_ms}
    };
}

CabParseResult parse_cab_line(const std::string& raw_line) {
    CabParseResult out;
    std::string line = trim_cab(raw_line);
    // Strip optional leading "A:" or markdown backticks if present
    if (line.size() >= 2 && (line[0] == 'A' || line[0] == 'a') && line[1] == ':') {
        line = trim_cab(line.substr(2));
    }
    if (line.size() >= 2 && line.front() == '`' && line.back() == '`') {
        line = trim_cab(line.substr(1, line.size() - 2));
    }
    // Keep only first non-empty line
    const size_t nl = line.find('\n');
    if (nl != std::string::npos) line = trim_cab(line.substr(0, nl));
    out.raw_cab = line;
    if (line.empty()) {
        out.status = "wait";
        out.wait_ms = 66;
        return out;
    }

    // Batch chunk: "B cmd1 ; cmd2 ; ..." (up to 8 MPC actions!)
    if ((line.size() >= 2 && (line[0] == 'B' || line[0] == 'b') && std::isspace(static_cast<unsigned char>(line[1])))) {
        std::string rest = trim_cab(line.substr(2));
        // Split by ';' outside quotes
        std::vector<std::string> parts;
        bool in_q = false;
        char qch = 0;
        size_t start = 0;
        for (size_t i = 0; i < rest.size(); ++i) {
            const char c = rest[i];
            if (in_q) {
                if (c == '\\' && i + 1 < rest.size()) { ++i; continue; }
                if (c == qch) in_q = false;
            } else {
                if (c == '"' || c == '\'') { in_q = true; qch = c; }
                else if (c == ';') {
                    parts.push_back(rest.substr(start, i - start));
                    start = i + 1;
                }
            }
        }
        parts.push_back(rest.substr(start));
        int parsed = 0;
        for (const auto& p : parts) {
            if (parsed >= 8) break;
            if (parse_single_cab_cmd(p, out)) ++parsed;
        }
        if (parsed == 0) out.status = "error";
        return out;
    }

    if (!parse_single_cab_cmd(line, out)) {
        out.status = "error";
    }
    return out;
}

const char* seawander_cab_system_prompt() {
    return
        "You are SeaWander-Live, a real-time (<200ms) streaming macOS Computer-Use Agent.\n"
        "You receive a Keyframe desktop image followed by causal space-time delta packets:\n"
        "  [t=+dtms state=SETTLED|TRANSITIONING flow=(vx,vy) cur=(x,y)] + tight Micro-ROI crop(s) of changed pixels + AX UI list.\n"
        "Respond with EXACTLY ONE Compact Action Bytecode (CAB) line (NO prose, NO JSON, NO markdown):\n"
        "  C <id>                  click Set-of-Mark element [id]\n"
        "  DC <id> / RC <id>       double-click / right-click [id]\n"
        "  X <x> <y>               click logical screen coords (x,y)\n"
        "  DR <x1> <y1> <x2> <y2>  drag from (x1,y1) to (x2,y2)\n"
        "  F <id> \"<text>\"         focus & fill input [id]\n"
        "  T \"<text>\" / TE \"<text>\" type text (TE presses Enter)\n"
        "  K <k1+k2>               hotkey e.g. K cmd+l or K cmd+space or K escape\n"
        "  S <up|down|left|right> <amt>  scroll\n"
        "  O \"<App>\"               open/focus macOS app\n"
        "  B <cmd1> ; <cmd2> ...   batch 2..8 fast actions on the SAME stable window (e.g. B K escape ; TE \"1024*7058=\")\n"
        "  H <id> \"<tip>\"          highlight element on screen without clicking (guidance mode)\n"
        "  W <ms>                  wait if UI is still TRANSITIONING/loading\n"
        "  D \"<answer>\"            goal verified complete on screen; concise final answer\n"
        "  ?                       escalate to System-2 deep thinking (complex error/dialog)\n"
        "RULES: Prefer B batching & keyboard shortcuts (e.g. TE \"1024*7058=\" in Calculator) over slow 1-by-1 clicks. "
        "NEVER combine D inside a B batch: execute actions first, then emit D \"<answer>\" ALONE on the next frame after verifying the result on screen. "
        "Never click destructive buttons (Delete/Pay/Erase) without escalating `?`. Emit ONLY the single CAB line.";
}

// ===========================================================================
// 3. Zero-Dependency RFC 6455 Binary WebSocket Server (SHA-1 + Base64 + Full-Duplex)
// ===========================================================================

namespace {

// Minimal RFC 3174 SHA-1 for RFC 6455 Sec-WebSocket-Accept handshake
static std::array<uint8_t, 20> sha1_bytes(const std::string& msg) {
    uint32_t h0 = 0x67452301u, h1 = 0xEFCDAB89u, h2 = 0x98BADCFEu, h3 = 0x10325476u, h4 = 0xC3D2E1F0u;
    std::vector<uint8_t> data(msg.begin(), msg.end());
    const uint64_t bit_len = static_cast<uint64_t>(data.size()) * 8ULL;
    data.push_back(0x80u);
    while ((data.size() % 64) != 56) data.push_back(0x00u);
    for (int i = 7; i >= 0; --i) data.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu));

    auto rol = [](uint32_t v, int bits) -> uint32_t { return (v << bits) | (v >> (32 - bits)); };
    for (size_t off = 0; off < data.size(); off += 64) {
        uint32_t w[80];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(data[off + i * 4]) << 24) |
                   (static_cast<uint32_t>(data[off + i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(data[off + i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(data[off + i * 4 + 3]);
        }
        for (int i = 16; i < 80; ++i) w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
        for (int i = 0; i < 80; ++i) {
            uint32_t f = 0, k = 0;
            if (i < 20)      { f = (b & c) | ((~b) & d); k = 0x5A827999u; }
            else if (i < 40) { f = b ^ c ^ d;            k = 0x6ED9EBA1u; }
            else if (i < 60) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDCu; }
            else             { f = b ^ c ^ d;            k = 0xCA62C1D6u; }
            uint32_t tmp = rol(a, 5) + f + e + k + w[i];
            e = d; d = c; c = rol(b, 30); b = a; a = tmp;
        }
        h0 += a; h1 += b; h2 += c; h3 += d; h4 += e;
    }
    std::array<uint8_t, 20> digest{};
    uint32_t hs[5] = {h0, h1, h2, h3, h4};
    for (int i = 0; i < 5; ++i) {
        digest[i * 4]     = static_cast<uint8_t>((hs[i] >> 24) & 0xFFu);
        digest[i * 4 + 1] = static_cast<uint8_t>((hs[i] >> 16) & 0xFFu);
        digest[i * 4 + 2] = static_cast<uint8_t>((hs[i] >> 8) & 0xFFu);
        digest[i * 4 + 3] = static_cast<uint8_t>(hs[i] & 0xFFu);
    }
    return digest;
}

static std::string b64_encode(const uint8_t* data, size_t len) {
    static const char* kTab = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < len) v |= static_cast<uint32_t>(data[i + 1]) << 8;
        if (i + 2 < len) v |= static_cast<uint32_t>(data[i + 2]);
        out.push_back(kTab[(v >> 18) & 63]);
        out.push_back(kTab[(v >> 12) & 63]);
        out.push_back((i + 1 < len) ? kTab[(v >> 6) & 63] : '=');
        out.push_back((i + 2 < len) ? kTab[v & 63] : '=');
    }
    return out;
}

static bool send_all(int fd, const void* buf, size_t len) {
    const auto* p = reinterpret_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

static bool recv_exact(int fd, void* buf, size_t len, const std::atomic<bool>& running) {
    auto* p = reinterpret_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < len) {
        if (!running.load(std::memory_order_acquire)) return false;
        struct pollfd pfd{fd, POLLIN, 0};
        int pr = ::poll(&pfd, 1, 250);
        if (pr == 0) continue;
        if (pr < 0) return false;
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return false;
        ssize_t n = ::recv(fd, p + got, len - got, 0);
        if (n <= 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

static bool ws_send_frame(int fd, std::mutex& send_mtx, uint8_t opcode, const uint8_t* payload, size_t len) {
    std::vector<uint8_t> hdr;
    hdr.reserve(10);
    hdr.push_back(static_cast<uint8_t>(0x80u | (opcode & 0x0Fu)));
    if (len < 126) {
        hdr.push_back(static_cast<uint8_t>(len));
    } else if (len <= 65535) {
        hdr.push_back(126);
        hdr.push_back(static_cast<uint8_t>((len >> 8) & 0xFFu));
        hdr.push_back(static_cast<uint8_t>(len & 0xFFu));
    } else {
        hdr.push_back(127);
        for (int i = 7; i >= 0; --i) hdr.push_back(static_cast<uint8_t>((len >> (i * 8)) & 0xFFu));
    }
    std::lock_guard<std::mutex> lk(send_mtx);
    if (!send_all(fd, hdr.data(), hdr.size())) return false;
    if (len > 0 && payload && !send_all(fd, payload, len)) return false;
    return true;
}

static bool ws_send_typed(int fd, std::mutex& send_mtx, SwFrameType ftype, const std::string& body) {
    std::vector<uint8_t> buf(1 + body.size());
    buf[0] = static_cast<uint8_t>(ftype);
    if (!body.empty()) std::memcpy(buf.data() + 1, body.data(), body.size());
    return ws_send_frame(fd, send_mtx, 0x02 /* binary */, buf.data(), buf.size());
}

static std::string to_lower_ascii(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static std::string extract_query_param(const std::string& target, const std::string& key) {
    const size_t q = target.find('?');
    if (q == std::string::npos) return {};
    const std::string qs = target.substr(q + 1);
    const std::string pat = key + "=";
    size_t pos = 0;
    while (pos < qs.size()) {
        size_t amp = qs.find('&', pos);
        if (amp == std::string::npos) amp = qs.size();
        const std::string seg = qs.substr(pos, amp - pos);
        if (seg.rfind(pat, 0) == 0) return seg.substr(pat.size());
        pos = amp + 1;
    }
    return {};
}

} // namespace

std::string ws_compute_accept_key(const std::string& client_key) {
    static const std::string kGuid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    const auto d = sha1_bytes(trim_cab(client_key) + kGuid);
    return b64_encode(d.data(), d.size());
}

SeaWanderWsServer::~SeaWanderWsServer() {
    stop();
}

bool SeaWanderWsServer::start(
    const std::string& host, int port,
    AuthFn auth_fn,
    FrameHandlerFn on_frame,
    ResetHandlerFn on_reset
) {
    stop();
    auth_fn_ = std::move(auth_fn);
    on_frame_ = std::move(on_frame);
    on_reset_ = std::move(on_reset);

    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    int yes = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (host.empty() || host == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else {
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        }
    }
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return false;
    }
    if (::listen(fd, 16) != 0) {
        ::close(fd);
        return false;
    }
    socklen_t alen = sizeof(addr);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
        port_ = ntohs(addr.sin_port);
    } else {
        port_ = port;
    }
    listen_fd_ = fd;
    running_.store(true, std::memory_order_release);
    accept_thread_ = std::thread(&SeaWanderWsServer::accept_loop, this);
    return true;
}

void SeaWanderWsServer::stop() {
    running_.store(false, std::memory_order_release);
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (accept_thread_.joinable()) accept_thread_.join();
}

void SeaWanderWsServer::accept_loop() {
    static std::atomic<uint64_t> conn_seq{0};
    while (running_.load(std::memory_order_acquire)) {
        struct pollfd pfd{listen_fd_, POLLIN, 0};
        int pr = ::poll(&pfd, 1, 250);
        if (pr <= 0) continue;
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (cfd < 0) continue;
        int one = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        std::string cid = "sw_ws_" + std::to_string(++conn_seq);
        std::thread([this, cfd, cid = std::move(cid)]() mutable {
            handle_client(cfd, std::move(cid));
        }).detach();
    }
}

void SeaWanderWsServer::handle_client(int fd, std::string conn_id) {
    struct FdGuard { int f; ~FdGuard() { if (f >= 0) ::close(f); } } fg{fd};

    // 1. Read HTTP/1.1 Upgrade request header (bounded <= 16 KiB)
    std::string req;
    req.reserve(1024);
    char ch_buf[1024];
    while (req.find("\r\n\r\n") == std::string::npos && req.size() < 16384) {
        struct pollfd pfd{fd, POLLIN, 0};
        int pr = ::poll(&pfd, 1, 5000);
        if (pr <= 0) return;
        ssize_t n = ::recv(fd, ch_buf, sizeof(ch_buf), 0);
        if (n <= 0) return;
        req.append(ch_buf, static_cast<size_t>(n));
    }
    const size_t hdr_end = req.find("\r\n\r\n");
    if (hdr_end == std::string::npos) return;

    std::istringstream iss(req.substr(0, hdr_end));
    std::string method, target, http_ver;
    iss >> method >> target >> http_ver;
    std::string line;
    std::getline(iss, line);

    std::string ws_key, auth_hdr, x_api_key;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        const std::string k = to_lower_ascii(trim_cab(line.substr(0, colon)));
        const std::string v = trim_cab(line.substr(colon + 1));
        if (k == "sec-websocket-key") ws_key = v;
        else if (k == "authorization") auth_hdr = v;
        else if (k == "x-api-key") x_api_key = v;
    }

    const std::string q_key = extract_query_param(target, "api_key");
    if (auth_fn_ && !auth_fn_(auth_hdr, x_api_key, q_key)) {
        const char* r401 = "HTTP/1.1 401 Unauthorized\r\nContent-Length: 27\r\nConnection: close\r\n\r\n{\"error\":\"invalid_api_key\"}";
        send_all(fd, r401, std::strlen(r401));
        return;
    }
    if (ws_key.empty()) {
        const char* r400 = "HTTP/1.1 400 Bad Request\r\nContent-Length: 29\r\nConnection: close\r\n\r\n{\"error\":\"missing_ws_key\"}";
        send_all(fd, r400, std::strlen(r400));
        return;
    }

    const std::string accept = ws_compute_accept_key(ws_key);
    const std::string resp =
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Accept: " + accept + "\r\n\r\n";
    if (!send_all(fd, resp.data(), resp.size())) return;

    // Preserve any bytes already read past \r\n\r\n (rare pipelined frame)
    std::vector<uint8_t> prefetched(req.begin() + static_cast<ptrdiff_t>(hdr_end + 4), req.end());
    size_t pf_off = 0;
    auto read_bytes = [&](void* dst, size_t n) -> bool {
        auto* out = reinterpret_cast<uint8_t*>(dst);
        size_t got = 0;
        if (pf_off < prefetched.size()) {
            const size_t avail = std::min(n, prefetched.size() - pf_off);
            std::memcpy(out, prefetched.data() + pf_off, avail);
            pf_off += avail;
            got += avail;
        }
        if (got < n) return recv_exact(fd, out + got, n - got, running_);
        return true;
    };

    // Full-duplex worker state: reader stays awake for instant <1ms [0x02] CANCEL barge-in!
    std::mutex send_mtx;
    std::atomic<bool> cancel_flag{false};
    std::mutex work_mtx;
    std::thread worker;
    auto join_worker = [&]() {
        if (worker.joinable()) worker.join();
    };

    std::vector<uint8_t> msg_buf;
    uint8_t msg_op = 0;

    while (running_.load(std::memory_order_acquire)) {
        uint8_t h2[2];
        if (!read_bytes(h2, 2)) break;
        const bool fin = (h2[0] & 0x80u) != 0;
        const uint8_t opcode = h2[0] & 0x0Fu;
        const bool masked = (h2[1] & 0x80u) != 0;
        uint64_t plen = h2[1] & 0x7Fu;
        if (plen == 126) {
            uint8_t ext[2];
            if (!read_bytes(ext, 2)) break;
            plen = (static_cast<uint64_t>(ext[0]) << 8) | ext[1];
        } else if (plen == 127) {
            uint8_t ext[8];
            if (!read_bytes(ext, 8)) break;
            plen = 0;
            for (int i = 0; i < 8; ++i) plen = (plen << 8) | ext[i];
        }
        if (plen > 32ULL * 1024 * 1024) break; // 32 MiB cap

        uint8_t mask_key[4] = {0, 0, 0, 0};
        if (masked && !read_bytes(mask_key, 4)) break;
        std::vector<uint8_t> payload(static_cast<size_t>(plen));
        if (plen > 0 && !read_bytes(payload.data(), static_cast<size_t>(plen))) break;
        if (masked) {
            for (size_t i = 0; i < payload.size(); ++i) payload[i] ^= mask_key[i & 3];
        }

        if (opcode == 0x08) { // Close
            ws_send_frame(fd, send_mtx, 0x08, nullptr, 0);
            break;
        }
        if (opcode == 0x09) { // Ping -> Pong
            ws_send_frame(fd, send_mtx, 0x0A, payload.data(), payload.size());
            continue;
        }
        if (opcode == 0x0A) continue; // Pong

        if (opcode != 0x00) {
            msg_op = opcode;
            msg_buf = std::move(payload);
        } else {
            msg_buf.insert(msg_buf.end(), payload.begin(), payload.end());
        }
        if (!fin) continue;
        if (msg_buf.empty()) continue;

        // Dispatch complete SeaWander message (either Binary [type_byte...] or Text JSON)
        if (msg_op == 0x01) {
            // Text JSON convenience mode ({"type":"cancel"|"reset"|"ping"})
            try {
                auto j = json::parse(msg_buf.begin(), msg_buf.end());
                const std::string t = j.value("type", "");
                if (t == "cancel") {
                    cancel_flag.store(true, std::memory_order_release);
                    ws_send_typed(fd, send_mtx, SwFrameType::ServerAck, "{\"ok\":true,\"event\":\"cancelled\"}");
                } else if (t == "reset") {
                    cancel_flag.store(true, std::memory_order_release);
                    join_worker();
                    cancel_flag.store(false, std::memory_order_release);
                    if (on_reset_) on_reset_(conn_id, j.value("session_id", conn_id));
                    ws_send_typed(fd, send_mtx, SwFrameType::ServerAck, "{\"ok\":true,\"event\":\"reset\"}");
                } else if (t == "ping") {
                    ws_send_typed(fd, send_mtx, SwFrameType::ServerPong, "{\"pong\":true}");
                }
            } catch (const std::exception& ex) {
                ws_send_typed(fd, send_mtx, SwFrameType::ServerError, json({{"error", ex.what()}}).dump());
            }
            msg_buf.clear();
            continue;
        }

        const auto ftype = static_cast<SwFrameType>(msg_buf[0]);
        if (ftype == SwFrameType::ClientCancel) {
            // INSTANT <1ms HARDWARE BARGE-IN CANCEL!
            cancel_flag.store(true, std::memory_order_release);
            ws_send_typed(fd, send_mtx, SwFrameType::ServerAck, "{\"ok\":true,\"event\":\"cancelled\"}");
        } else if (ftype == SwFrameType::ClientPing) {
            std::string echo(msg_buf.begin() + 1, msg_buf.end());
            ws_send_typed(fd, send_mtx, SwFrameType::ServerPong, echo.empty() ? "{\"pong\":true}" : echo);
        } else if (ftype == SwFrameType::ClientReset) {
            cancel_flag.store(true, std::memory_order_release);
            join_worker();
            cancel_flag.store(false, std::memory_order_release);
            std::string sid = conn_id;
            if (msg_buf.size() > 1) {
                try {
                    auto j = json::parse(msg_buf.begin() + 1, msg_buf.end());
                    sid = j.value("session_id", conn_id);
                } catch (...) {}
            }
            if (on_reset_) on_reset_(conn_id, sid);
            ws_send_typed(fd, send_mtx, SwFrameType::ServerAck, "{\"ok\":true,\"event\":\"reset\"}");
        } else if (ftype == SwFrameType::ClientFrame) {
            if (msg_buf.size() < 5) {
                ws_send_typed(fd, send_mtx, SwFrameType::ServerError, "{\"error\":\"truncated_frame\"}");
                msg_buf.clear();
                continue;
            }
            const uint32_t hlen = (static_cast<uint32_t>(msg_buf[1]) << 24) |
                                  (static_cast<uint32_t>(msg_buf[2]) << 16) |
                                  (static_cast<uint32_t>(msg_buf[3]) << 8) |
                                  static_cast<uint32_t>(msg_buf[4]);
            if (5ULL + hlen > msg_buf.size()) {
                ws_send_typed(fd, send_mtx, SwFrameType::ServerError, "{\"error\":\"invalid_header_len\"}");
                msg_buf.clear();
                continue;
            }
            json hdr;
            try {
                hdr = json::parse(msg_buf.begin() + 5, msg_buf.begin() + 5 + hlen);
            } catch (const std::exception& ex) {
                ws_send_typed(fd, send_mtx, SwFrameType::ServerError, json({{"error", ex.what()}}).dump());
                msg_buf.clear();
                continue;
            }
            std::vector<uint8_t> img_copy(msg_buf.begin() + 5 + hlen, msg_buf.end());

            // Preempt any stale in-flight frame if client sends supersede=true (latest-frame-wins streaming!)
            if (hdr.value("supersede", false)) {
                cancel_flag.store(true, std::memory_order_release);
            }
            join_worker();
            cancel_flag.store(false, std::memory_order_release);

            worker = std::thread([this, fd, &send_mtx, &cancel_flag, conn_id,
                                  hdr = std::move(hdr), img = std::move(img_copy)]() {
                try {
                    std::string out_json = on_frame_
                        ? on_frame_(conn_id, hdr, img.data(), img.size(), cancel_flag)
                        : std::string("{\"error\":\"no_handler\"}");
                    ws_send_typed(fd, send_mtx, SwFrameType::ServerAction, out_json);
                } catch (const std::exception& ex) {
                    ws_send_typed(fd, send_mtx, SwFrameType::ServerError, json({{"error", ex.what()}}).dump());
                }
            });
        }
        msg_buf.clear();
    }

    cancel_flag.store(true, std::memory_order_release);
    join_worker();
    if (on_reset_) on_reset_(conn_id, conn_id);
}

} // namespace dsv41
} // namespace hf
