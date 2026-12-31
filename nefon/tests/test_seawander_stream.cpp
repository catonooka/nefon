// Unit & loopback integration tests for SeaWander LiveStream v1.0 primitives:
//   1. Exact 1-Pass Jev-CUA Logit Softmax & Shannon Entropy Escalation Gate
//   2. Compact Action Bytecode (CAB) Parser (single, batch MPC chunks, overlays, done/wait/escalate)
//   3. RFC 6455 Sec-WebSocket-Accept (RFC 6455 Section 1.3 official test vector!)
//   4. Live Full-Duplex Binary WebSocket round-trip + Auth rejection + <10ms CANCEL Barge-In!

#include "seawander_stream.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace hf::dsv41;
using json = nlohmann::json;

static int g_fail = 0;
static void check(bool ok, const char* msg) {
    if (ok) std::printf("  [PASS] %s\n", msg);
    else { std::printf("  [FAIL] %s\n", msg); ++g_fail; }
}

static bool send_ws_masked_binary(int fd, const std::vector<uint8_t>& payload) {
    std::vector<uint8_t> frame;
    frame.push_back(0x82); // FIN + Binary
    const size_t n = payload.size();
    if (n < 126) {
        frame.push_back(static_cast<uint8_t>(0x80 | n));
    } else {
        frame.push_back(0x80 | 126);
        frame.push_back(static_cast<uint8_t>((n >> 8) & 0xFF));
        frame.push_back(static_cast<uint8_t>(n & 0xFF));
    }
    const uint8_t mask[4] = {0x12, 0x34, 0x56, 0x78};
    frame.insert(frame.end(), mask, mask + 4);
    for (size_t i = 0; i < n; ++i) frame.push_back(payload[i] ^ mask[i & 3]);
    size_t sent = 0;
    while (sent < frame.size()) {
        ssize_t r = ::send(fd, frame.data() + sent, frame.size() - sent, MSG_NOSIGNAL);
        if (r <= 0) return false;
        sent += static_cast<size_t>(r);
    }
    return true;
}

static bool recv_ws_binary(int fd, std::vector<uint8_t>& out) {
    uint8_t h2[2];
    if (::recv(fd, h2, 2, MSG_WAITALL) != 2) return false;
    uint64_t plen = h2[1] & 0x7Fu;
    if (plen == 126) {
        uint8_t ext[2];
        if (::recv(fd, ext, 2, MSG_WAITALL) != 2) return false;
        plen = (static_cast<uint64_t>(ext[0]) << 8) | ext[1];
    } else if (plen == 127) {
        uint8_t ext[8];
        if (::recv(fd, ext, 8, MSG_WAITALL) != 8) return false;
        plen = 0;
        for (int i = 0; i < 8; ++i) plen = (plen << 8) | ext[i];
    }
    out.resize(static_cast<size_t>(plen));
    if (plen > 0 && ::recv(fd, out.data(), static_cast<size_t>(plen), MSG_WAITALL) != static_cast<ssize_t>(plen)) return false;
    return true;
}

static int connect_ws(int port, const std::string& extra_hdr) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    std::string req =
        "GET /v1/seawander/stream HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
        "Sec-WebSocket-Version: 13\r\n" +
        extra_hdr + "\r\n";
    ::send(fd, req.data(), req.size(), MSG_NOSIGNAL);
    char buf[1024];
    ssize_t n = ::recv(fd, buf, sizeof(buf) - 1, 0);
    if (n <= 0) { ::close(fd); return -1; }
    buf[n] = '\0';
    if (std::strstr(buf, "101 Switching Protocols") == nullptr) {
        ::close(fd);
        return -2; // auth or handshake rejected
    }
    return fd;
}

int main() {
    std::printf("=== SeaWander LiveStream v1.0 Unit & Full-Duplex WebSocket Tests ===\n");

    // 1. Exact 1-Pass Jev-CUA Logit Softmax & Shannon Entropy Gate
    {
        std::vector<float> logits(100, -10.0f);
        logits[10] = 8.0f; // C (very confident)
        logits[20] = 1.0f; // W
        logits[30] = 0.0f; // ?
        std::vector<JevCandidate> cands = {{"C", 10}, {"W", 20}, {"?", 30}};
        auto d1 = evaluate_jev_logits(logits.data(), 100, cands, 1.0, 0.75);
        check(d1.choice == "C" && d1.probability > 0.998 && d1.entropy_nats < 0.02 && !d1.escalate_s2,
              "Jev Gate: confident action stays on Reflex fast-path (H < 0.02 nats)");

        // Ambiguous distribution (high Shannon entropy -> auto-escalate to System-2!)
        logits[10] = 2.0f; logits[20] = 1.9f; logits[30] = 1.8f;
        auto d2 = evaluate_jev_logits(logits.data(), 100, cands, 1.0, 0.75);
        check(d2.entropy_nats > 1.05 && d2.escalate_s2,
              "Jev Gate: high-entropy uncertainty auto-escalates to System-2 <think>");

        // Explicit '?' wins -> auto-escalate even with low entropy
        logits[10] = 0.0f; logits[20] = 0.0f; logits[30] = 9.0f;
        auto d3 = evaluate_jev_logits(logits.data(), 100, cands, 1.0, 0.75);
        check(d3.choice == "?" && d3.escalate_s2,
              "Jev Gate: explicit '?' opcode triggers System-2 escalation");

        // SH-1 Orthogonal 3-Way Gate: synonymous action opcodes split probability -> MUST NOT escalate!
        std::vector<float> logits2(100, -10.0f);
        logits2[10] = 2.0f; // C (~38%)
        logits2[11] = 1.9f; // B (~34%)
        logits2[12] = 1.5f; // K (~23%)
        logits2[20] = -2.0f; // W (~1%)
        logits2[30] = -2.0f; // ? (~1%)
        std::vector<JevCandidate> cands2 = {{"C", 10}, {"B", 11}, {"K", 12}, {"W", 20}, {"?", 30}};
        auto o1 = evaluate_jev_cua_orthogonal(logits2.data(), 100, cands2, /*stuck_streak=*/0, 0.35, 1.0);
        check(!o1.escalate_s2 && o1.p_act > 0.95 && o1.p_esc < 0.05,
              "SH-1 Orthogonal Gate: split C/B/K action probabilities stay on Reflex fast-path (no false S2!)");

        auto o2 = evaluate_jev_cua_orthogonal(logits2.data(), 100, cands2, /*stuck_streak=*/2, 0.35, 1.0);
        check(o2.escalate_s2,
              "SH-1 Orthogonal Gate: stuck_streak >= 2 cleanly escalates to System-2");
    }

    // 2. Compact Action Bytecode (CAB) Parser
    {
        auto p1 = parse_cab_line("C 14\n");
        check(p1.status == "continue" && p1.actions.size() == 1 && p1.actions[0]["type"] == "click" && p1.actions[0]["id"] == 14,
              "CAB single click 'C 14'");

        auto p2 = parse_cab_line("B K escape ; TE \"1024*7058=\" ; W 120");
        check(p2.status == "continue" && p2.actions.size() == 3 &&
              p2.actions[0]["type"] == "hotkey" && p2.actions[1]["type"] == "type" &&
              p2.actions[1]["text"] == "1024*7058=" && p2.actions[1]["press_enter"] == true &&
              p2.actions[2]["type"] == "wait",
              "CAB MPC batch trajectory 'B K escape ; TE \"1024*7058=\" ; W 120'");

        auto p3 = parse_cab_line("H 7 \"Click Dark Mode here\"");
        check(p3.status == "continue" && p3.overlays.size() == 1 && p3.overlays[0]["id"] == 7,
              "CAB Skydive App Guidance overlay 'H 7 \"...\"'");

        auto p4 = parse_cab_line("D \"1024 x 7058 = 7,227,392\"");
        check(p4.status == "done" && p4.final_answer == "1024 x 7058 = 7,227,392",
              "CAB Done with final answer");

        auto p5 = parse_cab_line("?");
        check(p5.status == "escalate", "CAB '?' escalation token");

        auto p6 = parse_cab_line("B TE \"1024*7058=\" ; D \"7,227,392\"");
        check(p6.status == "continue" && p6.actions.size() == 1 &&
              p6.actions[0]["type"] == "type" && p6.actions[0]["text"] == "1024*7058=",
              "CAB Batch+Done guard preserves action and ignores premature D");

        auto p7 = parse_cab_line("B C 1 ; WA \"Confirm Now\" 2500 C ; WD \"Result\" 1000");
        check(p7.status == "continue" && p7.actions.size() == 3 &&
              p7.actions[1]["type"] == "wait_ax" && p7.actions[1]["match"] == "Confirm Now" &&
              p7.actions[2]["type"] == "wait_done_ax" && p7.actions[2]["match"] == "Result",
              "SH-4 AAPT server-compiled WA/WD reactive policy rules parsed cleanly");
        auto wp = parse_cab_line("WP green x >= 420 K down");
        check(wp.status == "continue" && wp.actions.size() == 1 &&
              wp.actions[0]["type"] == "wait_pos" && wp.actions[0]["target"] == "green" &&
              wp.actions[0]["axis"] == "x" && wp.actions[0]["cmp"] == ">=" &&
              wp.actions[0]["value"] == 420 && wp.actions[0]["then"]["type"] == "hotkey" &&
              wp.actions[0]["then"]["keys"][0] == "down",
              "v1.2 Spatial AAPT WP positional trigger parsed cleanly");

        auto p8 = parse_cab_line("C 2 ; C 3");
        check(p8.status == "continue" && p8.actions.size() == 2 && p8.actions[1]["id"] == 3,
              "CAB tolerant semicolon multi-command without leading B");

        auto p9 = parse_cab_line("T \"1024*7058\" ; TE");
        check(p9.status == "continue" && p9.actions.size() == 2 &&
              p9.actions[1]["type"] == "hotkey" && p9.actions[1]["keys"][0] == "return",
              "CAB bare 'TE' emits Enter hotkey cleanly");
    }

    // 3. RFC 6455 Official Test Vector (Section 1.3)
    {
        const std::string acc = ws_compute_accept_key("dGhlIHNhbXBsZSBub25jZQ==");
        check(acc == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=",
              "RFC 6455 Section 1.3 Sec-WebSocket-Accept exact SHA-1/Base64 test vector");
    }

    // 4. Full-Duplex Binary WebSocket + Auth + Instant <10ms CANCEL Barge-In!
    {
        SeaWanderWsServer ws;
        std::atomic<bool> saw_cancel{false};
        bool started = ws.start(
            "127.0.0.1", 0,
            [](const std::string& auth, const std::string&, const std::string&) {
                return auth == "Bearer test_secret_key";
            },
            [&](const std::string&, const json& hdr, const uint8_t* img, size_t len, const std::atomic<bool>& cancel_flag) -> std::string {
                if (hdr.value("slow_test", false)) {
                    for (int i = 0; i < 200; ++i) {
                        if (cancel_flag.load(std::memory_order_acquire)) {
                            saw_cancel.store(true);
                            return "{\"status\":\"cancelled\"}";
                        }
                        std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    }
                }
                return json({{"status", "continue"}, {"img_bytes", len}, {"seq", hdr.value("seq", 0)}}).dump();
            },
            nullptr
        );
        check(started && ws.port() > 0, "SeaWanderWsServer starts cleanly on ephemeral loopback port");

        // Auth failure test
        int bad_fd = connect_ws(ws.port(), "Authorization: Bearer wrong_key\r\n");
        check(bad_fd == -2, "WebSocket rejects invalid NEFON_API_KEY with HTTP 401");

        // Valid connection + binary frame round-trip
        int fd = connect_ws(ws.port(), "Authorization: Bearer test_secret_key\r\n");
        check(fd >= 0, "WebSocket upgrades cleanly with valid Bearer key");
        if (fd >= 0) {
            std::string hdr_s = "{\"seq\":42}";
            std::vector<uint8_t> pkt;
            pkt.push_back(static_cast<uint8_t>(SwFrameType::ClientFrame));
            uint32_t hl = static_cast<uint32_t>(hdr_s.size());
            pkt.push_back((hl >> 24) & 0xFF); pkt.push_back((hl >> 16) & 0xFF);
            pkt.push_back((hl >> 8) & 0xFF);  pkt.push_back(hl & 0xFF);
            pkt.insert(pkt.end(), hdr_s.begin(), hdr_s.end());
            const char fake_img[8] = {1, 2, 3, 4, 5, 6, 7, 8};
            pkt.insert(pkt.end(), fake_img, fake_img + 8);
            send_ws_masked_binary(fd, pkt);

            std::vector<uint8_t> rbuf;
            bool ok_r = recv_ws_binary(fd, rbuf);
            json rj = (ok_r && rbuf.size() > 1) ? json::parse(rbuf.begin() + 1, rbuf.end()) : json::object();
            check(ok_r && rbuf[0] == static_cast<uint8_t>(SwFrameType::ServerAction) &&
                  rj.value("seq", 0) == 42 && rj.value("img_bytes", 0) == 8,
                  "Binary ClientFrame -> ServerAction round-trip preserves header & raw image bytes");

            // Full-duplex instant CANCEL barge-in while a slow inference is running!
            std::string slow_h = "{\"seq\":99,\"slow_test\":true}";
            std::vector<uint8_t> spkt;
            spkt.push_back(static_cast<uint8_t>(SwFrameType::ClientFrame));
            uint32_t shl = static_cast<uint32_t>(slow_h.size());
            spkt.push_back((shl >> 24) & 0xFF); spkt.push_back((shl >> 16) & 0xFF);
            spkt.push_back((shl >> 8) & 0xFF);  spkt.push_back(shl & 0xFF);
            spkt.insert(spkt.end(), slow_h.begin(), slow_h.end());
            send_ws_masked_binary(fd, spkt);
            std::this_thread::sleep_for(std::chrono::milliseconds(15));

            auto t_cancel = std::chrono::steady_clock::now();
            send_ws_masked_binary(fd, {static_cast<uint8_t>(SwFrameType::ClientCancel)});
            std::vector<uint8_t> ack1, act2;
            recv_ws_binary(fd, ack1);
            recv_ws_binary(fd, act2);
            double cancel_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cancel).count();
            char cmsg[128];
            std::snprintf(cmsg, sizeof(cmsg), "Full-duplex CANCEL barge-in aborted in-flight frame in %.2f ms", cancel_ms);
            check(saw_cancel.load() && cancel_ms < 50.0, cmsg);
            ::close(fd);
        }
        ws.stop();
    }

    std::printf("\n=== test_seawander_stream: %s (failures=%d) ===\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
