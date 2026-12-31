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
        {"p_act", p_act},
        {"p_wait", p_wait},
        {"p_esc", p_esc},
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

JevDecision evaluate_jev_cua_orthogonal(
    const float* logits,
    int vocab_size,
    const std::vector<JevCandidate>& candidates,
    int stuck_streak,
    double esc_threshold,
    double temperature
) {
    JevDecision out = evaluate_jev_logits(logits, vocab_size, candidates, temperature, 1e9);
    double p_act = 0.0, p_wait = 0.0, p_esc = 0.0;
    for (const auto& [lbl, p] : out.distribution) {
        if (lbl == "?" || lbl == "THINK") p_esc += p;
        else if (lbl == "W" || lbl == "WAIT") p_wait += p;
        else p_act += p;
    }
    double orth_ent = 0.0;
    for (double p : {p_act, p_wait, p_esc}) {
        if (p > 1e-15) orth_ent -= p * std::log(p);
    }
    out.p_act = p_act;
    out.p_wait = p_wait;
    out.p_esc = p_esc;
    out.entropy_nats = orth_ent;
    out.max_entropy_nats = std::log(3.0);
    out.normalized_entropy = orth_ent / out.max_entropy_nats;
    out.escalate_s2 = (out.choice == "?" || out.choice == "THINK" || p_esc >= esc_threshold || stuck_streak >= 2);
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
        if (args.size() < 2) {
            if (op == "TE") {
                out.actions.push_back({{"type", "hotkey"}, {"keys", json::array({"return"})}});
                return true;
            }
            return false;
        }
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
    if (op == "WA" || op == "WAIT_AX") {
        // SH-4 AAPT Server-Compiled Reactive Guard: WA "<label_substr>" <timeout_ms> [C|DC]
        if (args.size() < 2) return false;
        int ms = 2500;
        if (args.size() >= 3) parse_int_strict(args[2], ms);
        std::string act_op = (args.size() >= 4) ? args[3] : "click";
        for (auto& c : act_op) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (act_op == "c") act_op = "click";
        else if (act_op == "dc") act_op = "double_click";
        out.actions.push_back({
            {"type", "wait_ax"},
            {"match", args[1]},
            {"timeout_ms", std::clamp(ms, 100, 10000)},
            {"action", act_op}
        });
        return true;
    }
    if (op == "WD" || op == "WAIT_DONE") {
        // SH-4 AAPT Server-Compiled Reactive Guard: WD "<label_substr>" <timeout_ms>
        if (args.size() < 2) return false;
        int ms = 1200;
        if (args.size() >= 3) parse_int_strict(args[2], ms);
        out.actions.push_back({
            {"type", "wait_done_ax"},
            {"match", args[1]},
            {"timeout_ms", std::clamp(ms, 100, 10000)}
        });
        return true;
    }
    if (op == "WP" || op == "WAIT_POS") {
        // v1.2 Spatial AAPT Reactive Guard: WP <target> <x|y> <ge|le|gt|lt|>=|<=|>|<|==> <px> <sub_cmd...>
        // Example: WP green x >= 420 K down  |  WP T1 y <= 150 K left
        if (args.size() < 6) return false;
        std::string target = args[1];
        std::string axis = args[2];
        for (auto& c : axis) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (axis != "x" && axis != "y") return false;
        std::string cmp = args[3];
        for (auto& c : cmp) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (cmp == "ge" || cmp == ">=") cmp = ">=";
        else if (cmp == "le" || cmp == "<=") cmp = "<=";
        else if (cmp == "gt" || cmp == ">") cmp = ">";
        else if (cmp == "lt" || cmp == "<") cmp = "<";
        else if (cmp == "eq" || cmp == "==" || cmp == "=") cmp = "==";
        else return false;
        int px_val = 0;
        if (!parse_int_strict(args[4], px_val)) return false;
        std::string sub_cmd;
        for (size_t k = 5; k < args.size(); ++k) {
            if (k > 5) sub_cmd.push_back(' ');
            // Re-quote arguments containing whitespace so parse_cab_line preserves them
            if (args[k].find(' ') != std::string::npos) {
                sub_cmd.push_back('"');
                sub_cmd += args[k];
                sub_cmd.push_back('"');
            } else {
                sub_cmd += args[k];
            }
        }
        CabParseResult sub = parse_cab_line(sub_cmd);
        if (sub.actions.empty()) return false;
        out.actions.push_back({
            {"type", "wait_pos"},
            {"target", target},
            {"axis", axis},
            {"cmp", cmp},
            {"value", px_val},
            {"timeout_ms", 2500},
            {"then", sub.actions[0]}
        });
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

    // Batch chunk: "B cmd1 ; cmd2 ; ..." OR implicit ';'-separated commands outside quotes (up to 12 MPC actions!)
    auto has_unquoted_semi = [](const std::string& s) -> bool {
        bool iq = false; char qch = 0;
        for (size_t i = 0; i < s.size(); ++i) {
            if (iq) { if (s[i] == '\\' && i + 1 < s.size()) { ++i; continue; } if (s[i] == qch) iq = false; }
            else { if (s[i] == '"' || s[i] == '\'') { iq = true; qch = s[i]; } else if (s[i] == ';') return true; }
        }
        return false;
    };
    const bool explicit_b = (line.size() >= 2 && (line[0] == 'B' || line[0] == 'b') && std::isspace(static_cast<unsigned char>(line[1])));
    if (explicit_b || has_unquoted_semi(line)) {
        std::string rest = explicit_b ? trim_cab(line.substr(2)) : line;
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
            if (parsed >= 12) break;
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
        "  B <cmd1> ; <cmd2> ...   batch 2..12 fast actions on the SAME stable window (e.g. B F 1 \"a\" ; F 2 \"b\" ; C 3)\n"
        "  WA \"<label>\" <ms> C     AAPT reactive rule: AFTER triggering a UI event, wait up to <ms> for button <label> to appear, then click it (~15ms) e.g. B C 1 ; WA \"Confirm Now\" 2500 C\n"
        "  WD \"<label>\" <ms>       AAPT reactive rule: AFTER submitting/computing, wait up to <ms> for AX status/display <label> to change, then finish with its exact value e.g. B K escape ; TE \"1024*7058=\" ; WD \"Display\" 1200\n"
        "  H <id> \"<tip>\"          highlight element on screen without clicking (guidance mode)\n"
        "  W <ms>                  wait if UI is still TRANSITIONING/loading\n"
        "  D \"<answer>\"            goal verified complete on screen; ultra-short answer (1-6 words)\n"
        "  ?                       escalate to System-2 deep thinking (ONLY on complex error/stuck)\n"
        "RULES: Prefer B batching (up to 12 actions in ONE line) & AAPT rules (`WA` for appearing popups/buttons, `WD` after computing/saving to read verified output in 1 turn!). "
        "NEVER combine D inside a B batch. NEVER emit D unless you SEE the verified final state on screen (if NO_CHANGE_RETRY appears, adjust coords or retry!). "
        "If `[vis_boxes]` or a pink coordinate grid is shown (Canvas/zero-AX), use the exact `(x,y)` center of the matching box for `X <x> <y>`. "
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

std::string detect_visual_boxes_compact(
    const uint8_t* rgb24,
    int img_w,
    int img_h,
    int logical_w,
    int logical_h,
    int max_boxes
) {
    if (!rgb24 || img_w < 64 || img_h < 64 || max_boxes <= 0) return "";
    const int lw = (logical_w > 0) ? logical_w : img_w;
    const int lh = (logical_h > 0) ? logical_h : img_h;
    const int step = 4;
    const int sw = img_w / step;
    const int sh = img_h / step;
    if (sw < 16 || sh < 16) return "";

    // Estimate dominant background color from border pixels
    std::vector<int> br_r, br_g, br_b;
    br_r.reserve(static_cast<size_t>(2 * (sw + sh)));
    br_g.reserve(static_cast<size_t>(2 * (sw + sh)));
    br_b.reserve(static_cast<size_t>(2 * (sw + sh)));
    auto sample_px = [&](int sx, int sy, int& r, int& g, int& b) {
        const size_t off = (static_cast<size_t>(sy * step) * img_w + static_cast<size_t>(sx * step)) * 3;
        r = rgb24[off]; g = rgb24[off + 1]; b = rgb24[off + 2];
    };
    for (int x = 0; x < sw; ++x) {
        int r, g, b;
        sample_px(x, 0, r, g, b); br_r.push_back(r); br_g.push_back(g); br_b.push_back(b);
        sample_px(x, sh - 1, r, g, b); br_r.push_back(r); br_g.push_back(g); br_b.push_back(b);
    }
    for (int y = 0; y < sh; ++y) {
        int r, g, b;
        sample_px(0, y, r, g, b); br_r.push_back(r); br_g.push_back(g); br_b.push_back(b);
        sample_px(sw - 1, y, r, g, b); br_r.push_back(r); br_g.push_back(g); br_b.push_back(b);
    }
    std::nth_element(br_r.begin(), br_r.begin() + br_r.size() / 2, br_r.end());
    std::nth_element(br_g.begin(), br_g.begin() + br_g.size() / 2, br_g.end());
    std::nth_element(br_b.begin(), br_b.begin() + br_b.size() / 2, br_b.end());
    const int bg_r = br_r[br_r.size() / 2];
    const int bg_g = br_g[br_g.size() / 2];
    const int bg_b = br_b[br_b.size() / 2];

    std::vector<uint8_t> mask(static_cast<size_t>(sw) * sh, 0);
    for (int y = 1; y < sh - 1; ++y) {
        for (int x = 1; x < sw - 1; ++x) {
            int r, g, b;
            sample_px(x, y, r, g, b);
            const int sat = std::max({r, g, b}) - std::min({r, g, b});
            const int dist = std::max({std::abs(r - bg_r), std::abs(g - bg_g), std::abs(b - bg_b)});
            if (sat >= 42 && dist >= 45) {
                mask[static_cast<size_t>(y) * sw + x] = 1;
            }
        }
    }

    struct VBox { int cx, cy, w, h; std::string col; };
    std::vector<VBox> boxes;
    std::vector<uint8_t> vis(static_cast<size_t>(sw) * sh, 0);
    std::vector<std::pair<int, int>> stk;
    stk.reserve(512);

    for (int y = 1; y < sh - 1; ++y) {
        for (int x = 1; x < sw - 1; ++x) {
            const size_t idx = static_cast<size_t>(y) * sw + x;
            if (!mask[idx] || vis[idx]) continue;
            vis[idx] = 1;
            stk.clear();
            stk.push_back({x, y});
            int x0 = x, x1 = x, y0 = y, y1 = y, cnt = 0;
            int64_t rs = 0, gs = 0, bs = 0;
            while (!stk.empty()) {
                auto [cx, cy] = stk.back();
                stk.pop_back();
                ++cnt;
                int r, g, b;
                sample_px(cx, cy, r, g, b);
                rs += r; gs += g; bs += b;
                x0 = std::min(x0, cx); x1 = std::max(x1, cx);
                y0 = std::min(y0, cy); y1 = std::max(y1, cy);
                const int dirs[4][2] = {{-1,0},{1,0},{0,-1},{0,1}};
                for (auto& d : dirs) {
                    const int nx = cx + d[0], ny = cy + d[1];
                    if (nx >= 1 && nx < sw - 1 && ny >= 1 && ny < sh - 1) {
                        const size_t ni = static_cast<size_t>(ny) * sw + nx;
                        if (mask[ni] && !vis[ni]) { vis[ni] = 1; stk.push_back({nx, ny}); }
                    }
                }
            }
            const int bw = (x1 - x0 + 1) * step;
            const int bh = (y1 - y0 + 1) * step;
            const float fill = static_cast<float>(cnt) / std::max(1, (x1 - x0 + 1) * (y1 - y0 + 1));
            if (bw >= 40 && bw <= img_w * 0.6 && bh >= 24 && bh <= img_h * 0.45 && fill >= 0.45f) {
                const double mr = static_cast<double>(rs) / cnt;
                const double mg = static_cast<double>(gs) / cnt;
                const double mb = static_cast<double>(bs) / cnt;
                std::string cname = "box";
                if (mg > mr + 35 && mg > mb + 25) cname = "green";
                else if (mr > mg + 40 && mr > mb + 40) cname = "red";
                else if (mb > mr + 35 && mb > mg + 15) cname = "blue";
                else if (mr > 100 && mb > 140 && mg < 110) cname = "purple";
                else if (mr > 180 && mg > 120 && mb < 90) cname = "yellow";
                const int lcx = static_cast<int>(std::round(((x0 + x1 + 1) * 0.5 * step) * lw / img_w));
                const int lcy = static_cast<int>(std::round(((y0 + y1 + 1) * 0.5 * step) * lh / img_h));
                const int lbw = static_cast<int>(std::round(bw * static_cast<double>(lw) / img_w));
                const int lbh = static_cast<int>(std::round(bh * static_cast<double>(lh) / img_h));
                boxes.push_back({lcx, lcy, lbw, lbh, std::move(cname)});
            }
        }
    }
    if (boxes.empty()) return "";
    std::sort(boxes.begin(), boxes.end(), [](const VBox& a, const VBox& b) {
        if (a.cy / 32 != b.cy / 32) return a.cy < b.cy;
        return a.cx < b.cx;
    });
    std::string out = "[vis_boxes]";
    const int lim = std::min<int>(max_boxes, static_cast<int>(boxes.size()));
    for (int i = 0; i < lim; ++i) {
        out += " [V" + std::to_string(i + 1) + "]" + boxes[i].col +
               "@(" + std::to_string(boxes[i].cx) + "," + std::to_string(boxes[i].cy) + ")";
    }
    return out;
}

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
    ResetHandlerFn on_reset,
    PreEncodeHandlerFn on_pre_encode,
    PreEncodeHandlerFn on_ingest
) {
    stop();
    auth_fn_ = std::move(auth_fn);
    on_frame_ = std::move(on_frame);
    on_reset_ = std::move(on_reset);
    on_pre_encode_ = std::move(on_pre_encode);
    on_ingest_ = std::move(on_ingest);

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
        } else if (ftype == SwFrameType::ClientPreEncode) {
            // SH-3 Overlapped Background Vision Pre-Encode (runs OUTSIDE worker/gen_mtx_!)
            if (msg_buf.size() >= 5) {
                const uint32_t hlen = (static_cast<uint32_t>(msg_buf[1]) << 24) |
                                      (static_cast<uint32_t>(msg_buf[2]) << 16) |
                                      (static_cast<uint32_t>(msg_buf[3]) << 8) |
                                      static_cast<uint32_t>(msg_buf[4]);
                if (5ULL + hlen <= msg_buf.size()) {
                    try {
                        json hdr = json::parse(msg_buf.begin() + 5, msg_buf.begin() + 5 + hlen);
                        std::vector<uint8_t> img_copy(msg_buf.begin() + 5 + hlen, msg_buf.end());
                        std::string ack = on_pre_encode_
                            ? on_pre_encode_(conn_id, hdr, img_copy.data(), img_copy.size())
                            : std::string("{\"ok\":true,\"event\":\"pre_encoded\"}");
                        ws_send_typed(fd, send_mtx, SwFrameType::ServerAck, ack);
                    } catch (const std::exception& ex) {
                        ws_send_typed(fd, send_mtx, SwFrameType::ServerError, json({{"error", ex.what()}}).dump());
                    }
                }
            }
        } else if (ftype == SwFrameType::ClientIngest) {
            // Level-2 24 FPS Continuous Spatial Velocity Bank Ingest (runs 100% OUTSIDE worker/gen_mtx_!)
            if (msg_buf.size() >= 5) {
                const uint32_t hlen = (static_cast<uint32_t>(msg_buf[1]) << 24) |
                                      (static_cast<uint32_t>(msg_buf[2]) << 16) |
                                      (static_cast<uint32_t>(msg_buf[3]) << 8) |
                                      static_cast<uint32_t>(msg_buf[4]);
                if (5ULL + hlen <= msg_buf.size()) {
                    try {
                        json hdr = json::parse(msg_buf.begin() + 5, msg_buf.begin() + 5 + hlen);
                        std::vector<uint8_t> img_copy(msg_buf.begin() + 5 + hlen, msg_buf.end());
                        std::string ack = on_ingest_
                            ? on_ingest_(conn_id, hdr, img_copy.data(), img_copy.size())
                            : std::string("{\"ok\":true,\"event\":\"ingested\"}");
                        ws_send_typed(fd, send_mtx, SwFrameType::ServerAck, ack);
                    } catch (const std::exception& ex) {
                        ws_send_typed(fd, send_mtx, SwFrameType::ServerError,
                                      json({{"error", ex.what()}}).dump());
                    }
                }
            }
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
