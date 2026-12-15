#pragma once

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>

#include <json.hpp>

namespace hf {

// Live in-flight request telemetry + recent request history ring buffer shared
// between both Qwen4 (OpenAiHttpServer) and Inkling-2-Mini (Inkling2HttpServer).
class LiveTelemetry {
public:
    static constexpr size_t kMaxHistory = 32;

    struct RequestRecord {
        uint64_t id = 0;
        int64_t ts_ms = 0;
        std::string api;           // "openai" | "anthropic"
        size_t in_tokens = 0;
        size_t prefix_hit = 0;
        size_t out_tokens = 0;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        int spec_steps = 0;
        int spec_accepted = 0;
        std::string finish_reason;
        bool stream = true;
    };

    struct ActiveGuard {
        LiveTelemetry& t;
        explicit ActiveGuard(LiveTelemetry& telemetry) : t(telemetry) {}
        ~ActiveGuard() { t.end_request(); }
        ActiveGuard(const ActiveGuard&) = delete;
        ActiveGuard& operator=(const ActiveGuard&) = delete;
    };

    LiveTelemetry() : server_start_ms_(now_ms()) {}

    static int64_t now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    }

    double uptime_seconds() const {
        int64_t diff = now_ms() - server_start_ms_;
        return diff > 0 ? (diff / 1000.0) : 0.0;
    }

    void begin_prefill(uint64_t req_id, bool is_anthropic, size_t prompt_tokens) {
        active_req_id_.store(req_id, std::memory_order_relaxed);
        active_api_.store(is_anthropic ? 1 : 0, std::memory_order_relaxed);
        active_prompt_tokens_.store(prompt_tokens, std::memory_order_relaxed);
        active_prefix_hit_.store(0, std::memory_order_relaxed);
        active_output_tokens_.store(0, std::memory_order_relaxed);
        active_reasoning_tokens_.store(0, std::memory_order_relaxed);
        active_start_ms_.store(now_ms(), std::memory_order_relaxed);
        active_first_token_ms_.store(0, std::memory_order_relaxed);
        active_phase_.store(1, std::memory_order_release);
    }

    void mark_prefill_done(size_t prefix_hit, size_t initial_out_tokens = 1) {
        active_prefix_hit_.store(prefix_hit, std::memory_order_relaxed);
        active_output_tokens_.store(initial_out_tokens, std::memory_order_relaxed);
        active_first_token_ms_.store(now_ms(), std::memory_order_relaxed);
        active_phase_.store(2, std::memory_order_release);
    }

    void add_output_tokens(size_t n_tokens, size_t n_reasoning = 0) {
        if (n_tokens > 0) {
            active_output_tokens_.fetch_add(n_tokens, std::memory_order_relaxed);
        }
        if (n_reasoning > 0) {
            active_reasoning_tokens_.fetch_add(n_reasoning, std::memory_order_relaxed);
        }
    }

    void end_request() {
        active_phase_.store(0, std::memory_order_release);
    }

    void record_history(RequestRecord rec) {
        if (rec.ts_ms == 0) rec.ts_ms = now_ms();
        std::lock_guard<std::mutex> lk(hist_mtx_);
        history_.push_front(std::move(rec));
        while (history_.size() > kMaxHistory) {
            history_.pop_back();
        }
    }

    nlohmann::json active_json() const {
        const int phase = active_phase_.load(std::memory_order_acquire);
        const char* phase_str = (phase == 1) ? "prefill" : ((phase == 2) ? "decode" : "idle");
        const int64_t now = now_ms();
        const int64_t start = active_start_ms_.load(std::memory_order_relaxed);
        const int64_t first = active_first_token_ms_.load(std::memory_order_relaxed);
        const size_t out_toks = active_output_tokens_.load(std::memory_order_relaxed);
        const double elapsed_ms = (phase > 0 && start > 0 && now >= start) ? double(now - start) : 0.0;
        double live_tps = 0.0;
        if (phase == 2 && first > 0 && now > first && out_toks > 1) {
            live_tps = double(out_toks - 1) / (double(now - first) / 1000.0);
        }
        return {
            {"phase", phase_str},
            {"req_id", active_req_id_.load(std::memory_order_relaxed)},
            {"api", active_api_.load(std::memory_order_relaxed) == 1 ? "anthropic" : "openai"},
            {"prompt_tokens", active_prompt_tokens_.load(std::memory_order_relaxed)},
            {"prefix_hit", active_prefix_hit_.load(std::memory_order_relaxed)},
            {"output_tokens", out_toks},
            {"reasoning_tokens", active_reasoning_tokens_.load(std::memory_order_relaxed)},
            {"elapsed_ms", std::round(elapsed_ms)},
            {"prefill_ms", (phase == 2 && first >= start) ? double(first - start) : (phase == 1 ? elapsed_ms : 0.0)},
            {"live_decode_tps", std::round(live_tps * 10.0) / 10.0}
        };
    }

    nlohmann::json recent_json() const {
        nlohmann::json arr = nlohmann::json::array();
        std::lock_guard<std::mutex> lk(hist_mtx_);
        for (const auto& r : history_) {
            const size_t new_prefill = (r.in_tokens > r.prefix_hit) ? (r.in_tokens - r.prefix_hit) : 0;
            const double prefill_tps = (r.prefill_ms > 1.0 && new_prefill > 0)
                ? (double(new_prefill) / (r.prefill_ms / 1000.0)) : 0.0;
            const double decode_tps = (r.decode_ms > 1.0 && r.out_tokens > 1)
                ? (double(r.out_tokens - 1) / (r.decode_ms / 1000.0)) : 0.0;
            const double spec_avg = (r.spec_steps > 0)
                ? (double(r.spec_accepted) / double(r.spec_steps)) : 0.0;
            arr.push_back({
                {"id", r.id},
                {"ts_ms", r.ts_ms},
                {"api", r.api},
                {"in_tokens", r.in_tokens},
                {"prefix_hit", r.prefix_hit},
                {"out_tokens", r.out_tokens},
                {"prefill_ms", std::round(r.prefill_ms * 10.0) / 10.0},
                {"decode_ms", std::round(r.decode_ms * 10.0) / 10.0},
                {"prefill_tps", std::round(prefill_tps * 10.0) / 10.0},
                {"decode_tps", std::round(decode_tps * 10.0) / 10.0},
                {"spec_steps", r.spec_steps},
                {"spec_accepted", r.spec_accepted},
                {"spec_avg", std::round(spec_avg * 100.0) / 100.0},
                {"finish_reason", r.finish_reason},
                {"stream", r.stream}
            });
        }
        return arr;
    }

private:
    int64_t server_start_ms_ = 0;
    std::atomic<int> active_phase_{0}; // 0=idle, 1=prefill, 2=decode
    std::atomic<uint64_t> active_req_id_{0};
    std::atomic<int> active_api_{0};
    std::atomic<size_t> active_prompt_tokens_{0};
    std::atomic<size_t> active_prefix_hit_{0};
    std::atomic<size_t> active_output_tokens_{0};
    std::atomic<size_t> active_reasoning_tokens_{0};
    std::atomic<int64_t> active_start_ms_{0};
    std::atomic<int64_t> active_first_token_ms_{0};

    mutable std::mutex hist_mtx_;
    std::deque<RequestRecord> history_;
};

// Self-contained single-page Web UI (zero external dependencies) for realtime
// telemetry and interactive streaming chat across both Qwen4 and Inkling-2-Mini.
inline std::string_view web_ui_html() {
    static constexpr std::string_view kHtml = R"NEFON_WEB_UI(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Nefon Studio — Realtime Stats & Chat</title>
<style>
:root{
  --bg:#0b0f17;--panel:#111827;--panel2:#161f30;--border:#243045;
  --text:#e5ecf6;--muted:#8a99b3;--accent:#38bdf8;--accent2:#818cf8;
  --ok:#34d399;--warn:#fbbf24;--err:#f87171;--code-bg:#0a0e16;
  --btn-hover:#1b263b;--user-bg:#16243a;--user-border:#264166;
  --spark-line:#38bdf8;--spark-grid:rgba(56,189,248,0.14);--spark-fill:rgba(56,189,248,0.28);
  --radius:10px;--font:Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
  --mono:ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace;
}
[data-theme="light"]{
  --bg:#f3f6fb;--panel:#ffffff;--panel2:#eef2f8;--border:#d4dce8;
  --text:#0f172a;--muted:#526077;--accent:#0284c7;--accent2:#4f46e5;
  --ok:#059669;--warn:#d97706;--err:#dc2626;--code-bg:#f8fafc;
  --btn-hover:#e2e8f0;--user-bg:#e0f2fe;--user-border:#7dd3fc;
  --spark-line:#0284c7;--spark-grid:rgba(2,132,199,0.14);--spark-fill:rgba(2,132,199,0.22);
}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--text);font-family:var(--font);font-size:14px;overflow:hidden}
.app{display:flex;flex-direction:column;height:100vh}
header{
  display:flex;align-items:center;justify-content:space-between;gap:12px;
  padding:10px 16px;background:var(--panel);border-bottom:1px solid var(--border);flex-shrink:0;flex-wrap:wrap;
}
.brand{display:flex;align-items:center;gap:10px;min-width:0}
.logo{
  width:28px;height:28px;border-radius:8px;
  background:linear-gradient(135deg,var(--accent),var(--accent2));
  display:grid;place-items:center;font-weight:800;color:#06101c;font-size:15px;flex-shrink:0;
}
.title{font-weight:700;font-size:15px;white-space:nowrap}
.badges{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.badge{
  font-size:11px;font-family:var(--mono);padding:3px 8px;border-radius:999px;
  background:var(--panel2);border:1px solid var(--border);color:var(--muted);white-space:nowrap;
}
.badge.accent{color:var(--accent);border-color:rgba(56,189,248,.35)}
.badge.ok{color:var(--ok);border-color:rgba(52,211,153,.35)}
.badge.warn{color:var(--warn);border-color:rgba(251,191,36,.35)}
.badge.err{color:var(--err);border-color:rgba(248,113,113,.35)}
.phase-pill{display:inline-flex;align-items:center;gap:6px;font-weight:600}
.dot{width:8px;height:8px;border-radius:50%;background:var(--ok)}
.dot.prefill{background:var(--warn);animation:pulse 1s infinite}
.dot.decode{background:var(--accent);animation:pulse .7s infinite}
.dot.offline{background:var(--err)}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.4;transform:scale(.8)}}
.controls{display:flex;align-items:center;gap:6px}
.btn{
  background:var(--panel2);color:var(--text);border:1px solid var(--border);
  border-radius:7px;padding:6px 11px;font-size:12px;cursor:pointer;font-weight:500;
  transition:border-color .15s,background .15s;
}
.btn:hover{border-color:var(--accent);background:var(--btn-hover)}
.btn.active{background:rgba(56,189,248,.16);border-color:var(--accent);color:var(--accent)}
.btn.primary{background:var(--accent);color:#ffffff;border-color:var(--accent);font-weight:600}
.btn.primary:hover{filter:brightness(1.1)}
.btn.danger{background:rgba(248,113,113,.15);border-color:rgba(248,113,113,.45);color:var(--err)}
.btn:disabled{opacity:.45;cursor:not-allowed}

main{display:flex;flex:1;min-height:0;overflow:hidden}
.chat-pane{display:flex;flex-direction:column;flex:1 1 58%;min-width:0;border-right:1px solid var(--border)}
.stats-pane{
  flex:0 0 430px;max-width:46%;display:flex;flex-direction:column;
  overflow-y:auto;padding:14px;gap:12px;background:var(--bg);
}
main.mode-chat .stats-pane{display:none}
main.mode-chat .chat-pane{border-right:none}
main.mode-stats .chat-pane{display:none}
main.mode-stats .stats-pane{flex:1 1 100%;max-width:100%}
@media (max-width:960px){
  main{flex-direction:column}
  .chat-pane{border-right:none;border-bottom:1px solid var(--border)}
  .stats-pane{flex:0 0 42%;max-width:100%}
}

/* Chat */
.settings-bar{
  background:var(--panel);border-bottom:1px solid var(--border);padding:10px 14px;
  display:none;flex-direction:column;gap:8px;
}
.settings-bar.open{display:flex}
.settings-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px}
.field{display:flex;flex-direction:column;gap:3px}
.field label{font-size:11px;color:var(--muted)}
.field input,.field select,.field textarea{
  background:var(--bg);color:var(--text);border:1px solid var(--border);
  border-radius:6px;padding:6px 8px;font-family:var(--mono);font-size:12px;
}
.field textarea{font-family:var(--font);resize:vertical;min-height:48px}
.messages{flex:1;overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:14px}
.empty-state{
  margin:auto;text-align:center;max-width:440px;color:var(--muted);line-height:1.6;
}
.empty-state h2{color:var(--text);margin:0 0 6px;font-size:18px}
.msg{display:flex;flex-direction:column;gap:5px;max-width:92%}
.msg.user{align-self:flex-end}
.msg.assistant{align-self:flex-start;width:100%;max-width:96%}
.msg-role{font-size:11px;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:.04em}
.msg.user .msg-role{text-align:right}
.bubble{
  padding:11px 14px;border-radius:var(--radius);line-height:1.58;word-break:break-word;
  background:var(--panel);border:1px solid var(--border);
}
.msg.user .bubble{background:var(--user-bg);border-color:var(--user-border)}
.msg-meta{font-size:11px;font-family:var(--mono);color:var(--muted)}
.think-box{
  border:1px solid var(--border);border-radius:8px;background:rgba(129,140,248,.06);
  margin-bottom:8px;overflow:hidden;
}
.think-box summary{
  padding:6px 10px;font-size:12px;color:var(--accent2);cursor:pointer;user-select:none;
  font-weight:500;display:flex;align-items:center;justify-content:space-between;
}
.think-body{
  padding:8px 10px;border-top:1px solid var(--border);font-family:var(--mono);
  font-size:12px;color:var(--muted);white-space:pre-wrap;max-height:260px;overflow-y:auto;
}
.tool-card{
  border:1px solid var(--border);border-radius:8px;background:var(--panel2);
  margin:6px 0;overflow:hidden;font-family:var(--mono);font-size:12px;
}
.tool-card summary{
  padding:6px 10px;cursor:pointer;user-select:none;display:flex;
  align-items:center;justify-content:space-between;gap:8px;color:var(--accent);font-weight:600;
}
.tool-card .tool-status{font-size:11px;font-weight:500;color:var(--muted)}
.tool-card .tool-status.ok{color:var(--ok)}
.tool-card .tool-status.err{color:var(--err)}
.tool-body{
  padding:8px 10px;border-top:1px solid var(--border);color:var(--muted);
  white-space:pre-wrap;max-height:220px;overflow-y:auto;background:var(--code-bg);
}
.bubble pre{
  background:var(--code-bg);border:1px solid var(--border);border-radius:8px;
  padding:10px;overflow-x:auto;position:relative;margin:8px 0;
}
.bubble code{font-family:var(--mono);font-size:12.5px}
.bubble :not(pre)>code{background:var(--code-bg);padding:2px 5px;border-radius:4px;border:1px solid var(--border)}
.bubble h2,.bubble h3,.bubble h4{margin:10px 0 6px;line-height:1.3}
.bubble h2{font-size:16px}.bubble h3{font-size:15px}.bubble h4{font-size:14px}
.bubble ul,.bubble ol{margin:6px 0;padding-left:22px}
.bubble li{margin:2px 0}
.bubble blockquote{margin:6px 0;padding:4px 10px;border-left:3px solid var(--accent);color:var(--muted);background:var(--panel2);border-radius:0 6px 6px 0}
.bubble hr{border:none;border-top:1px solid var(--border);margin:10px 0}
.bubble a{color:var(--accent);text-decoration:underline}
.md-table-wrap{overflow-x:auto;margin:8px 0;border:1px solid var(--border);border-radius:8px}
.bubble table.md-table{width:100%;border-collapse:collapse;font-family:var(--font);font-size:13px}
.bubble table.md-table th,.bubble table.md-table td{
  padding:7px 10px;border-bottom:1px solid var(--border);border-right:1px solid var(--border);
  text-align:left;white-space:normal;vertical-align:top;
}
.bubble table.md-table th:last-child,.bubble table.md-table td:last-child{border-right:none}
.bubble table.md-table tr:last-child td{border-bottom:none}
.bubble table.md-table thead th{background:var(--panel2);color:var(--text);font-weight:600;position:static}
.bubble table.md-table tbody tr:nth-child(even){background:rgba(128,128,128,.04)}
.copy-btn{
  position:absolute;top:6px;right:6px;font-size:11px;padding:2px 7px;
  background:var(--panel2);color:var(--muted);border:1px solid var(--border);border-radius:5px;cursor:pointer;
}
.copy-btn:hover{color:var(--text);border-color:var(--accent)}
.composer{
  padding:12px 14px;background:var(--panel);border-top:1px solid var(--border);
  display:flex;gap:8px;align-items:flex-end;
}
.composer textarea{
  flex:1;background:var(--bg);color:var(--text);border:1px solid var(--border);
  border-radius:8px;padding:10px 12px;font-family:var(--font);font-size:14px;
  resize:none;min-height:44px;max-height:180px;line-height:1.45;outline:none;
}
.composer textarea:focus{border-color:var(--accent)}

/* Stats */
.card{
  background:var(--panel);border:1px solid var(--border);border-radius:var(--radius);
  padding:12px;display:flex;flex-direction:column;gap:8px;
}
.card-title{
  font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);
  font-weight:700;display:flex;justify-content:space-between;align-items:center;
}
.kpi-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}
.kpi{background:var(--panel2);border:1px solid var(--border);border-radius:8px;padding:10px}
.kpi-label{font-size:11px;color:var(--muted)}
.kpi-val{font-size:20px;font-weight:700;font-family:var(--mono);margin-top:2px;color:var(--text)}
.kpi-sub{font-size:11px;font-family:var(--mono);color:var(--muted);margin-top:2px}
.bar-row{display:flex;flex-direction:column;gap:4px}
.bar-head{display:flex;justify-content:space-between;font-size:12px;font-family:var(--mono)}
.bar-track{height:8px;border-radius:999px;background:var(--bg);overflow:hidden;border:1px solid var(--border)}
.bar-fill{height:100%;border-radius:999px;background:linear-gradient(90deg,var(--accent),var(--accent2));transition:width .25s}
.bar-fill.ok{background:linear-gradient(90deg,#10b981,#34d399)}
.bar-fill.warn{background:linear-gradient(90deg,#f59e0b,#fbbf24)}
.active-banner{
  background:rgba(56,189,248,.08);border:1px solid rgba(56,189,248,.35);
  border-radius:8px;padding:9px 11px;font-family:var(--mono);font-size:12px;
  display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;
}
.active-banner.idle{background:var(--panel2);border-color:var(--border);color:var(--muted)}
canvas.spark{width:100%;height:74px;display:block;background:var(--code-bg);border:1px solid var(--border);border-radius:6px}
.tbl-wrap{overflow-x:auto;max-height:240px;overflow-y:auto}
table{width:100%;border-collapse:collapse;font-family:var(--mono);font-size:11.5px}
th,td{padding:5px 6px;border-bottom:1px solid var(--border);text-align:right;white-space:nowrap}
th{color:var(--muted);font-weight:600;position:sticky;top:0;background:var(--panel)}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand">
      <div class="logo">N</div>
      <div class="title">Nefon</div>
      <div class="badges">
        <span class="badge accent" id="b-model">connecting...</span>
        <span class="badge" id="b-engine">—</span>
        <span class="badge" id="b-kv">—</span>
        <span class="badge" id="b-drafter">—</span>
        <span class="badge phase-pill" id="b-phase"><span class="dot" id="b-dot"></span><span id="b-phase-txt">IDLE</span></span>
      </div>
    </div>
    <div class="controls">
      <button class="btn active" id="v-split" onclick="setView('split')">Split</button>
      <button class="btn" id="v-chat" onclick="setView('chat')">Chat</button>
      <button class="btn" id="v-stats" onclick="setView('stats')">Stats</button>
      <button class="btn active" id="btn-tools" onclick="toggleTools()" title="Enable/disable built-in chat tools (web_fetch, web_search, calculate, time, server stats)">Tools: ON</button>
      <button class="btn" id="btn-settings" onclick="toggleSettings()">Settings</button>
      <button class="btn" id="btn-theme" onclick="toggleTheme()" title="Toggle light/dark mode">Light</button>
      <button class="btn" onclick="clearChat()">Clear</button>
    </div>
  </header>

  <main id="main" class="mode-split">
    <section class="chat-pane">
      <div class="settings-bar" id="settings-bar">
        <div class="field">
          <label>System Prompt</label>
          <textarea id="sys-prompt" placeholder="Optional system prompt..."></textarea>
        </div>
        <div class="settings-grid">
          <div class="field"><label>Temperature</label><input id="opt-temp" type="number" step="0.05" min="0" max="2" value="0.6"></div>
          <div class="field"><label>Top-P</label><input id="opt-topp" type="number" step="0.05" min="0.05" max="1" value="0.95"></div>
          <div class="field"><label>Max Tokens</label><input id="opt-max" type="number" step="128" min="16" max="32768" value="4096"></div>
          <div class="field">
            <label>Reasoning Effort</label>
            <select id="opt-effort">
              <option value="">Server Default</option>
              <option value="none">none (no thinking)</option>
              <option value="low">low</option>
              <option value="medium">medium</option>
              <option value="high">high</option>
            </select>
          </div>
          <div class="field"><label>Think Budget (-1=off)</label><input id="opt-think" type="number" step="128" min="-1" max="16384" value="-1"></div>
        </div>
      </div>

      <div class="messages" id="messages">
        <div class="empty-state" id="empty-state">
          <h2>Nefon Local Inference</h2>
          <p>Chat directly with the running server while watching live GPU, KV cache, prefix-hit, and speculative decoding telemetry in real time.</p>
        </div>
      </div>

      <div class="composer">
        <textarea id="input" rows="1" placeholder="Send a message... (Enter to send, Shift+Enter for newline)"></textarea>
        <button class="btn primary" id="btn-send" onclick="sendMessage()">Send</button>
        <button class="btn danger" id="btn-stop" style="display:none" onclick="stopGen()">Stop</button>
      </div>
    </section>

    <aside class="stats-pane">
      <div class="active-banner idle" id="active-banner">
        <span id="active-left">Idle — waiting for requests</span>
        <span id="active-right">uptime 0s</span>
      </div>

      <div class="kpi-grid">
        <div class="kpi">
          <div class="kpi-label">Decode Speed</div>
          <div class="kpi-val" id="k-dec">—</div>
          <div class="kpi-sub" id="k-dec-sub">avg tok/s</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Prefill Speed</div>
          <div class="kpi-val" id="k-pre">—</div>
          <div class="kpi-sub" id="k-pre-sub">avg tok/s</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Prefix Cache Hit</div>
          <div class="kpi-val" id="k-hit">—</div>
          <div class="kpi-sub" id="k-hit-sub">0 / 0 tok</div>
        </div>
        <div class="kpi">
          <div class="kpi-label">Speculative Accept</div>
          <div class="kpi-val" id="k-spec">—</div>
          <div class="kpi-sub" id="k-spec-sub">0 steps</div>
        </div>
      </div>

      <div class="card">
        <div class="card-title"><span>Resources</span><span id="r-reqs">0 reqs</span></div>
        <div class="bar-row">
          <div class="bar-head"><span>VRAM</span><span id="r-vram">—</span></div>
          <div class="bar-track"><div class="bar-fill" id="bar-vram" style="width:0%"></div></div>
        </div>
        <div class="bar-row">
          <div class="bar-head"><span>Context</span><span id="r-ctx">—</span></div>
          <div class="bar-track"><div class="bar-fill ok" id="bar-ctx" style="width:0%"></div></div>
        </div>
        <div class="bar-row" id="row-ring" style="display:none">
          <div class="bar-head"><span>Prefix Ring / L3 Spill</span><span id="r-ring">—</span></div>
          <div class="bar-track"><div class="bar-fill warn" id="bar-ring" style="width:0%"></div></div>
        </div>
      </div>

      <div class="card">
        <div class="card-title"><span>Decode Throughput (tok/s)</span><span id="spark-max">—</span></div>
        <canvas class="spark" id="spark-dec" width="380" height="74"></canvas>
      </div>

      <div class="card">
        <div class="card-title"><span>Recent Requests</span><span id="hist-count">0</span></div>
        <div class="tbl-wrap">
          <table>
            <thead><tr><th>#</th><th>API</th><th>In (Hit)</th><th>Out</th><th>Prefill</th><th>Dec</th><th>Stop</th></tr></thead>
            <tbody id="hist-body"><tr><td colspan="7" style="text-align:center;color:var(--muted)">No completed requests yet</td></tr></tbody>
          </table>
        </div>
      </div>
    </aside>
  </main>
</div>

<script>
let historyMsgs = [];
let abortCtrl = null;
let modelId = '';
let toolsEnabled = true;
let webFetchEnabled = false;
let webSearchEnabled = false;
const decSeries = [];
const MAX_POINTS = 60;

const BUILTIN_TOOLS = [
  {
    type: 'function',
    function: {
      name: 'web_fetch',
      description: 'Fetch a public http:// or https:// web page and return its readable text content.',
      parameters: {
        type: 'object',
        properties: {
          url: { type: 'string', description: 'The http:// or https:// URL to fetch.' },
          max_chars: { type: 'integer', description: 'Maximum characters to return (500..32000, default 12000).' }
        },
        required: ['url']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'web_search',
      description: 'Search the web using DuckDuckGo and return top result titles, URLs, and snippets.',
      parameters: {
        type: 'object',
        properties: {
          query: { type: 'string', description: 'Search query string.' },
          max_results: { type: 'integer', description: 'Number of results to return (1..10, default 5).' }
        },
        required: ['query']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'get_current_time',
      description: 'Return the current local date, time, weekday, and timezone.',
      parameters: { type: 'object', properties: {} }
    }
  },
  {
    type: 'function',
    function: {
      name: 'calculate',
      description: 'Evaluate a mathematical expression (supports +, -, *, /, %, ^, parentheses, and Math functions like sqrt, sin, cos, log, abs, pow, round, PI, E).',
      parameters: {
        type: 'object',
        properties: {
          expression: { type: 'string', description: 'Arithmetic or math expression to evaluate.' }
        },
        required: ['expression']
      }
    }
  },
  {
    type: 'function',
    function: {
      name: 'get_server_stats',
      description: 'Inspect live Nefon inference server statistics (model, KV cache, VRAM, context usage, decode/prefill throughput, prefix hit rate).',
      parameters: { type: 'object', properties: {} }
    }
  }
];

function applyToolsState(on){
  toolsEnabled = !!on;
  const btn = document.getElementById('btn-tools');
  if(btn){
    btn.textContent = toolsEnabled ? 'Tools: ON' : 'Tools: OFF';
    btn.classList.toggle('active', toolsEnabled);
  }
  try{ localStorage.setItem('nefon_tools', toolsEnabled ? '1' : '0'); } catch{}
}

function toggleTools(){
  applyToolsState(!toolsEnabled);
}

(function initTools(){
  let saved = null;
  try{ saved = localStorage.getItem('nefon_tools'); } catch{}
  applyToolsState(saved === null ? true : saved === '1');
})();

function safeCalc(expr){
  const s = String(expr || '').trim();
  if(!s || s.length > 256) throw new Error('Expression empty or too long');
  const FUNCS = {
    sqrt:Math.sqrt, abs:Math.abs, sin:Math.sin, cos:Math.cos, tan:Math.tan,
    asin:Math.asin, acos:Math.acos, atan:Math.atan, log:Math.log, log10:Math.log10,
    log2:Math.log2, exp:Math.exp, pow:Math.pow, min:Math.min, max:Math.max,
    floor:Math.floor, ceil:Math.ceil, round:Math.round, cbrt:Math.cbrt, hypot:Math.hypot
  };
  const CONSTS = { PI:Math.PI, E:Math.E };
  let i = 0;
  const skipWs = () => { while(i < s.length && /\s/.test(s[i])) i++; };
  const parseExpr = () => {
    let v = parseTerm();
    while(true){
      skipWs();
      if(s[i] === '+'){ i++; v += parseTerm(); }
      else if(s[i] === '-'){ i++; v -= parseTerm(); }
      else break;
    }
    return v;
  };
  const parseTerm = () => {
    let v = parsePow();
    while(true){
      skipWs();
      if(s[i] === '*' && s[i+1] !== '*'){ i++; v *= parsePow(); }
      else if(s[i] === '/'){ i++; v /= parsePow(); }
      else if(s[i] === '%'){ i++; v %= parsePow(); }
      else break;
    }
    return v;
  };
  const parsePow = () => {
    let v = parseUnary();
    skipWs();
    if(s[i] === '^'){ i++; v = Math.pow(v, parsePow()); }
    else if(s[i] === '*' && s[i+1] === '*'){ i += 2; v = Math.pow(v, parsePow()); }
    return v;
  };
  const parseUnary = () => {
    skipWs();
    if(s[i] === '+'){ i++; return parseUnary(); }
    if(s[i] === '-'){ i++; return -parseUnary(); }
    return parsePrimary();
  };
  const parsePrimary = () => {
    skipWs();
    if(s[i] === '('){
      i++;
      const v = parseExpr();
      skipWs();
      if(s[i] !== ')') throw new Error('Expected closing parenthesis');
      i++;
      return v;
    }
    const numM = /^(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?/.exec(s.slice(i));
    if(numM){ i += numM[0].length; return Number(numM[0]); }
    const idM = /^[A-Za-z_][A-Za-z0-9_]*/.exec(s.slice(i));
    if(idM){
      const name = idM[0];
      i += name.length;
      if(Object.prototype.hasOwnProperty.call(CONSTS, name)) return CONSTS[name];
      if(Object.prototype.hasOwnProperty.call(FUNCS, name)){
        skipWs();
        if(s[i] !== '(') throw new Error('Expected ( after ' + name);
        i++;
        const args = [];
        skipWs();
        if(s[i] !== ')'){
          args.push(parseExpr());
          while(true){
            skipWs();
            if(s[i] === ','){ i++; args.push(parseExpr()); }
            else break;
          }
        }
        if(s[i] !== ')') throw new Error('Expected ) after arguments to ' + name);
        i++;
        return FUNCS[name](...args);
      }
      throw new Error('Unsupported identifier: ' + name);
    }
    throw new Error('Unexpected token at position ' + i);
  };
  const val = parseExpr();
  skipWs();
  if(i !== s.length) throw new Error('Unexpected trailing input at position ' + i);
  if(typeof val !== 'number' || !Number.isFinite(val)) throw new Error('Result is not a finite number');
  return val;
}

async function executeBuiltinTool(name, rawArgs, signal){
  let args = {};
  if(typeof rawArgs === 'string'){
    try{ args = rawArgs.trim() ? JSON.parse(rawArgs) : {}; } catch{ args = {}; }
  } else if(rawArgs && typeof rawArgs === 'object'){
    args = rawArgs;
  }

  if(name === 'get_current_time'){
    const now = new Date();
    return JSON.stringify({
      iso: now.toISOString(),
      local: now.toString(),
      timezone: Intl.DateTimeFormat().resolvedOptions().timeZone || 'local',
      unix_ms: now.getTime()
    });
  }
  if(name === 'calculate'){
    try{
      const result = safeCalc(args.expression);
      return JSON.stringify({ expression: args.expression, result });
    } catch(e){
      return JSON.stringify({ error: e.message });
    }
  }
  if(name === 'get_server_stats'){
    const r = await fetch('/api/stats', { signal, cache:'no-store' });
    const d = await r.json();
    return JSON.stringify({
      engine: d.engine, model_id: d.model_id, kv_cache: d.kv_cache, drafter: d.drafter,
      vram: d.vram, context: d.context, totals: d.totals, uptime_s: Math.round(d.uptime_s || 0)
    });
  }
  if(name === 'web_fetch'){
    const r = await fetch('/api/tools/web_fetch', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({ url: args.url || '', max_chars: args.max_chars || 12000 }),
      signal
    });
    const d = await r.json();
    return JSON.stringify(d);
  }
  if(name === 'web_search'){
    const r = await fetch('/api/tools/web_search', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({ query: args.query || '', max_results: args.max_results || 5 }),
      signal
    });
    const d = await r.json();
    return JSON.stringify(d);
  }
  return JSON.stringify({ error: 'Unknown tool: ' + name });
}

function escHtml(s){
  return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function renderInline(raw){
  const codeSpans = [];
  let s = String(raw).replace(/`([^`\n]+)`/g, (_, c) => {
    const idx = codeSpans.length;
    codeSpans.push('<code>' + escHtml(c) + '</code>');
    return '\x00IC' + idx + '\x00';
  });
  s = escHtml(s)
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/~~([^~]+)~~/g, '<del>$1</del>')
    .replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,!?:;]|$)/g, '$1<em>$2</em>');
  return s.replace(/\x00IC(\d+)\x00/g, (_, i) => codeSpans[Number(i)]);
}

function splitMdRow(line){
  let s = line.trim();
  if(s.startsWith('|')) s = s.slice(1);
  if(s.endsWith('|') && !s.endsWith('\\|')) s = s.slice(0, -1);
  const cells = [];
  let cur = '';
  for(let i = 0; i < s.length; i++){
    if(s[i] === '\\' && i + 1 < s.length && s[i + 1] === '|'){
      cur += '|';
      i++;
    } else if(s[i] === '|'){
      cells.push(cur.trim());
      cur = '';
    } else {
      cur += s[i];
    }
  }
  cells.push(cur.trim());
  return cells;
}

function parseTableAligns(sepLine){
  const trimmed = sepLine.trim();
  if(!trimmed.includes('-')) return null;
  if(!/^\|?(\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?$/.test(trimmed) &&
     !/^\|\s*:?-{2,}:?\s*\|$/.test(trimmed)){
    return null;
  }
  return splitMdRow(trimmed).map(c => {
    const l = c.startsWith(':'), r = c.endsWith(':');
    if(l && r) return 'center';
    if(r) return 'right';
    return 'left';
  });
}

function renderMd(raw){
  if(!raw) return '';
  const blocks = [];
  let text = String(raw).replace(/```([a-zA-Z0-9_+-]*)\r?\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = blocks.length;
    blocks.push('<pre><button class="copy-btn" onclick="copyCode(this)">Copy</button><code>' + escHtml(code) + '</code></pre>');
    return '\n\x00BLOCK' + idx + '\x00\n';
  });

  const lines = text.split(/\r?\n/);
  const out = [];
  let para = [];
  const flushPara = () => {
    if(!para.length) return;
    out.push(para.map(l => renderInline(l)).join('<br>'));
    para = [];
  };

  for(let i = 0; i < lines.length; i++){
    const line = lines[i];
    const trimmed = line.trim();

    if(!trimmed){
      flushPara();
      continue;
    }
    const blkMatch = /^\x00BLOCK(\d+)\x00$/.exec(trimmed);
    if(blkMatch){
      flushPara();
      out.push(blocks[Number(blkMatch[1])]);
      continue;
    }
    // GFM Table: header row + separator row + 0+ body rows
    if(line.includes('|') && i + 1 < lines.length){
      const aligns = parseTableAligns(lines[i + 1]);
      if(aligns && aligns.length > 0){
        flushPara();
        const headers = splitMdRow(line);
        const colCount = Math.max(headers.length, aligns.length);
        let thtml = '<div class="md-table-wrap"><table class="md-table"><thead><tr>';
        for(let c = 0; c < colCount; c++){
          const al = aligns[c] || 'left';
          thtml += '<th style="text-align:' + al + '">' + renderInline(headers[c] || '') + '</th>';
        }
        thtml += '</tr></thead><tbody>';
        i += 2;
        while(i < lines.length && lines[i].trim() && lines[i].includes('|')){
          if(/^\x00BLOCK\d+\x00$/.test(lines[i].trim())) break;
          const cells = splitMdRow(lines[i]);
          thtml += '<tr>';
          for(let c = 0; c < colCount; c++){
            const al = aligns[c] || 'left';
            thtml += '<td style="text-align:' + al + '">' + renderInline(cells[c] || '') + '</td>';
          }
          thtml += '</tr>';
          i++;
        }
        i--;
        thtml += '</tbody></table></div>';
        out.push(thtml);
        continue;
      }
    }
    // Headings
    const hMatch = /^(#{1,4})\s+(.+)$/.exec(trimmed);
    if(hMatch){
      flushPara();
      const lvl = Math.min(4, hMatch[1].length + 1);
      out.push('<h' + lvl + '>' + renderInline(hMatch[2]) + '</h' + lvl + '>');
      continue;
    }
    // Horizontal rule
    if(/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)){
      flushPara();
      out.push('<hr>');
      continue;
    }
    // Blockquote
    if(trimmed.startsWith('> ')){
      flushPara();
      const qLines = [];
      while(i < lines.length && lines[i].trim().startsWith('> ')){
        qLines.push(renderInline(lines[i].trim().slice(2)));
        i++;
      }
      i--;
      out.push('<blockquote>' + qLines.join('<br>') + '</blockquote>');
      continue;
    }
    // Unordered list
    if(/^[-*+]\s+/.test(trimmed)){
      flushPara();
      const items = [];
      while(i < lines.length && /^[-*+]\s+/.test(lines[i].trim())){
        items.push('<li>' + renderInline(lines[i].trim().replace(/^[-*+]\s+/, '')) + '</li>');
        i++;
      }
      i--;
      out.push('<ul>' + items.join('') + '</ul>');
      continue;
    }
    // Ordered list
    if(/^\d+\.\s+/.test(trimmed)){
      flushPara();
      const items = [];
      while(i < lines.length && /^\d+\.\s+/.test(lines[i].trim())){
        items.push('<li>' + renderInline(lines[i].trim().replace(/^\d+\.\s+/, '')) + '</li>');
        i++;
      }
      i--;
      out.push('<ol>' + items.join('') + '</ol>');
      continue;
    }
    para.push(line);
  }
  flushPara();
  return out.join('').replace(/\x00BLOCK(\d+)\x00/g, (_, i) => blocks[Number(i)]);
}

function copyCode(btn){
  const code = btn.nextElementSibling ? btn.nextElementSibling.innerText : '';
  navigator.clipboard.writeText(code).then(() => {
    btn.textContent = 'Copied';
    setTimeout(() => btn.textContent = 'Copy', 1200);
  });
}

function setView(mode){
  const m = document.getElementById('main');
  m.className = 'mode-' + mode;
  for(const k of ['split','chat','stats']){
    document.getElementById('v-' + k).classList.toggle('active', k === mode);
  }
}

function toggleSettings(){
  document.getElementById('settings-bar').classList.toggle('open');
  document.getElementById('btn-settings').classList.toggle('active');
}

function applyTheme(theme){
  document.documentElement.setAttribute('data-theme', theme);
  const btn = document.getElementById('btn-theme');
  if(btn) btn.textContent = (theme === 'light') ? 'Dark' : 'Light';
  try{ localStorage.setItem('nefon_theme', theme); } catch{}
  if(decSeries.length > 1) drawSpark(document.getElementById('spark-dec'), decSeries);
}

function toggleTheme(){
  const cur = document.documentElement.getAttribute('data-theme') || 'dark';
  applyTheme(cur === 'light' ? 'dark' : 'light');
}

(function initTheme(){
  let saved = null;
  try{ saved = localStorage.getItem('nefon_theme'); } catch{}
  if(saved === 'light' || saved === 'dark'){
    applyTheme(saved);
  } else if(window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches){
    applyTheme('light');
  } else {
    applyTheme('dark');
  }
})();

function clearChat(){
  if(abortCtrl) stopGen();
  historyMsgs = [];
  const box = document.getElementById('messages');
  box.innerHTML = '<div class="empty-state" id="empty-state"><h2>Nefon Local Inference</h2><p>Conversation cleared. Start a new prompt below.</p></div>';
}

function fmtNum(n){
  if(n >= 1e6) return (n/1e6).toFixed(2) + 'M';
  if(n >= 1e3) return (n/1e3).toFixed(1) + 'k';
  return String(Math.round(n));
}

function fmtDur(s){
  s = Math.floor(s || 0);
  const h = Math.floor(s/3600), m = Math.floor((s%3600)/60), sec = s%60;
  if(h > 0) return h + 'h ' + m + 'm';
  if(m > 0) return m + 'm ' + sec + 's';
  return sec + 's';
}

function drawSpark(canvas, pts){
  const ctx = canvas.getContext('2d');
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  if(pts.length < 2) return;
  const maxV = Math.max(1, ...pts) * 1.15;
  document.getElementById('spark-max').textContent = 'peak ' + Math.max(...pts).toFixed(1) + ' tok/s';
  const cs = getComputedStyle(document.documentElement);
  const gridCol = cs.getPropertyValue('--spark-grid').trim() || 'rgba(56,189,248,0.14)';
  const lineCol = cs.getPropertyValue('--spark-line').trim() || '#38bdf8';
  const fillCol = cs.getPropertyValue('--spark-fill').trim() || 'rgba(56,189,248,0.28)';
  ctx.strokeStyle = gridCol;
  ctx.lineWidth = 1;
  for(let g = 1; g <= 3; g++){
    const y = h - (h * g / 4);
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
  }
  ctx.beginPath();
  pts.forEach((v, i) => {
    const x = (i / (MAX_POINTS - 1)) * w;
    const y = h - (v / maxV) * (h - 8) - 4;
    if(i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = lineCol;
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.lineTo(((pts.length - 1) / (MAX_POINTS - 1)) * w, h);
  ctx.lineTo(0, h);
  ctx.closePath();
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, fillCol);
  grad.addColorStop(1, 'rgba(56,189,248,0.0)');
  ctx.fillStyle = grad;
  ctx.fill();
}

async function pollStats(){
  try{
    const res = await fetch('/api/stats', {cache:'no-store'});
    if(!res.ok) throw new Error('HTTP ' + res.status);
    const d = await res.json();
    modelId = d.model_id || '';
    if(typeof d.web_fetch_enabled === 'boolean') webFetchEnabled = d.web_fetch_enabled;
    if(typeof d.web_search_enabled === 'boolean') webSearchEnabled = d.web_search_enabled;
    document.getElementById('b-model').textContent = modelId || 'model';
    document.getElementById('b-engine').textContent = (d.engine || 'nefon') + ' · ' + (d.backend || 'gpu');
    document.getElementById('b-kv').textContent = 'KV: ' + (d.kv_cache || 'int8');
    document.getElementById('b-drafter').textContent = 'Draft: ' + (d.drafter || 'none') + (d.photon_enabled ? ' + PHOTON' : '');

    const act = d.active || {};
    const phase = act.phase || (d.busy ? 'decode' : 'idle');
    const dot = document.getElementById('b-dot');
    dot.className = 'dot ' + (phase === 'idle' ? '' : phase);
    document.getElementById('b-phase-txt').textContent =
      phase === 'decode' ? ('DECODE ' + (act.live_decode_tps || 0).toFixed(1) + ' t/s')
      : (phase === 'prefill' ? ('PREFILL ' + fmtNum(act.prompt_tokens || 0)) : 'IDLE');

    const banner = document.getElementById('active-banner');
    banner.className = 'active-banner' + (phase === 'idle' ? ' idle' : '');
    if(phase === 'prefill'){
      document.getElementById('active-left').textContent =
        '#' + act.req_id + ' [' + act.api + '] Prefilling ' + fmtNum(act.prompt_tokens) + ' tok (' + ((act.elapsed_ms||0)/1000).toFixed(1) + 's)';
    } else if(phase === 'decode'){
      document.getElementById('active-left').textContent =
        '#' + act.req_id + ' [' + act.api + '] Decoding ' + act.output_tokens + ' tok @ ' + (act.live_decode_tps||0).toFixed(1) + ' tok/s (hit ' + fmtNum(act.prefix_hit||0) + ')';
    } else {
      document.getElementById('active-left').textContent = 'Idle — ready';
    }
    document.getElementById('active-right').textContent = 'uptime ' + fmtDur(d.uptime_s);

    const t = d.totals || {};
    const avgDec = (t.decode_s > 0 && t.decode_tokens > 0) ? (t.decode_tokens / t.decode_s) : 0;
    const newPre = Math.max(0, (t.prompt_tokens || 0) - (t.prefix_hit_tokens || 0));
    const avgPre = (t.prefill_s > 0 && newPre > 0) ? (newPre / t.prefill_s) : 0;
    const hitPct = (t.prompt_tokens > 0) ? (100.0 * (t.prefix_hit_tokens || 0) / t.prompt_tokens) : 0;
    const specAvg = (t.spec_steps > 0) ? ((t.spec_accepted || 0) / t.spec_steps) : 0;

    const showDec = (phase === 'decode' && act.live_decode_tps > 0) ? act.live_decode_tps : avgDec;
    document.getElementById('k-dec').textContent = showDec > 0 ? showDec.toFixed(1) + ' t/s' : '—';
    document.getElementById('k-dec-sub').textContent = (phase === 'decode' ? 'live · ' : '') + 'avg ' + avgDec.toFixed(1) + ' t/s (' + fmtNum(t.output_tokens||0) + ' out)';
    document.getElementById('k-pre').textContent = avgPre > 0 ? avgPre.toFixed(0) + ' t/s' : '—';
    document.getElementById('k-pre-sub').textContent = fmtNum(newPre) + ' new / ' + (t.prefill_s||0).toFixed(1) + 's';
    document.getElementById('k-hit').textContent = (t.prompt_tokens > 0) ? hitPct.toFixed(1) + '%' : '—';
    document.getElementById('k-hit-sub').textContent = fmtNum(t.prefix_hit_tokens||0) + ' / ' + fmtNum(t.prompt_tokens||0) + ' tok';
    document.getElementById('k-spec').textContent = (t.spec_steps > 0) ? ('+' + specAvg.toFixed(2)) : '—';
    document.getElementById('k-spec-sub').textContent = fmtNum(t.spec_accepted||0) + ' / ' + fmtNum(t.spec_steps||0) + ' steps';

    const v = d.vram || {};
    const vPct = v.total_mib > 0 ? Math.min(100, 100 * v.used_mib / v.total_mib) : 0;
    document.getElementById('r-vram').textContent =
      (v.used_mib/1024).toFixed(2) + ' / ' + (v.total_mib/1024).toFixed(2) + ' GiB' +
      (v.arena_mib ? (' (arena ' + (v.arena_mib/1024).toFixed(1) + 'G)') : '');
    document.getElementById('bar-vram').style.width = vPct.toFixed(1) + '%';

    const c = d.context || {};
    const cPct = c.max_context > 0 ? Math.min(100, 100 * c.seq_len / c.max_context) : 0;
    document.getElementById('r-ctx').textContent = fmtNum(c.seq_len||0) + ' / ' + fmtNum(c.max_context||0) + ' tok';
    document.getElementById('bar-ctx').style.width = cPct.toFixed(1) + '%';
    document.getElementById('r-reqs').textContent = (t.requests||0) + ' reqs · ' + (t.errors||0) + ' err';

    const pr = d.prefix_ring;
    if(pr && pr.enabled){
      document.getElementById('row-ring').style.display = 'flex';
      const pPct = pr.kv_slots > 0 ? Math.min(100, 100 * pr.kv_live / pr.kv_slots) : 0;
      document.getElementById('r-ring').textContent =
        pr.kv_live + '/' + pr.kv_slots + ' KV' +
        (pr.spill_enabled ? (' · L3 ' + pr.l3_hits + ' hits (' + (pr.spill_mib||0).toFixed(0) + ' MiB)') : '');
      document.getElementById('bar-ring').style.width = pPct.toFixed(1) + '%';
    } else {
      document.getElementById('row-ring').style.display = 'none';
    }

    const sampleDec = (phase === 'decode' && act.live_decode_tps > 0)
      ? act.live_decode_tps
      : ((d.recent && d.recent.length > 0) ? (d.recent[0].decode_tps || 0) : 0);
    if(sampleDec > 0 || decSeries.length > 0){
      decSeries.push(sampleDec);
      if(decSeries.length > MAX_POINTS) decSeries.shift();
      drawSpark(document.getElementById('spark-dec'), decSeries);
    }

    const recent = d.recent || [];
    document.getElementById('hist-count').textContent = recent.length;
    const tb = document.getElementById('hist-body');
    if(recent.length === 0){
      tb.innerHTML = '<tr><td colspan="7" style="text-align:center;color:var(--muted)">No completed requests yet</td></tr>';
    } else {
      tb.innerHTML = recent.map(r =>
        '<tr><td>#' + r.id + '</td><td>' + escHtml(r.api === 'anthropic' ? 'anth' : 'oai') +
        '</td><td>' + fmtNum(r.in_tokens) + (r.prefix_hit ? (' (' + fmtNum(r.prefix_hit) + ')') : '') +
        '</td><td>' + r.out_tokens +
        '</td><td>' + (r.prefill_ms >= 1000 ? (r.prefill_ms/1000).toFixed(1)+'s' : Math.round(r.prefill_ms)+'ms') +
        '</td><td>' + (r.decode_tps > 0 ? r.decode_tps.toFixed(1) : '—') +
        '</td><td>' + escHtml(r.finish_reason || '—') + '</td></tr>'
      ).join('');
    }
  } catch(e){
    document.getElementById('b-dot').className = 'dot offline';
    document.getElementById('b-phase-txt').textContent = 'OFFLINE';
  }
}

function appendMsgEl(role, text){
  const empty = document.getElementById('empty-state');
  if(empty) empty.remove();
  const box = document.getElementById('messages');
  const el = document.createElement('div');
  el.className = 'msg ' + role;
  el.innerHTML = '<div class="msg-role">' + role + '</div><div class="bubble"></div><div class="msg-meta"></div>';
  if(role === 'user') el.querySelector('.bubble').innerHTML = renderMd(text);
  box.appendChild(el);
  box.scrollTop = box.scrollHeight;
  return el;
}

function stopGen(){
  if(abortCtrl){ abortCtrl.abort(); abortCtrl = null; }
}

async function sendMessage(){
  const ta = document.getElementById('input');
  const prompt = ta.value.trim();
  if(!prompt || abortCtrl) return;
  ta.value = '';
  ta.style.height = 'auto';

  appendMsgEl('user', prompt);
  historyMsgs.push({role:'user', content:prompt});

  abortCtrl = new AbortController();
  document.getElementById('btn-send').style.display = 'none';
  document.getElementById('btn-stop').style.display = 'inline-block';

  const MAX_TOOL_ROUNDS = 12;
  try{
    for(let round = 0; round <= MAX_TOOL_ROUNDS; round++){
      const allowToolsThisRound = toolsEnabled && (round < MAX_TOOL_ROUNDS);
      const msgsPayload = [];
      const sys = document.getElementById('sys-prompt').value.trim();
      if(sys) msgsPayload.push({role:'system', content:sys});
      for(const m of historyMsgs) msgsPayload.push(m);

      const body = {
        model: modelId || 'default',
        messages: msgsPayload,
        stream: true,
        temperature: parseFloat(document.getElementById('opt-temp').value) || 0,
        top_p: parseFloat(document.getElementById('opt-topp').value) || 0.95,
        max_tokens: parseInt(document.getElementById('opt-max').value, 10) || 4096
      };
      if(allowToolsThisRound){
        body.tools = BUILTIN_TOOLS.filter(t => {
          const n = t.function.name;
          if(n === 'web_fetch' && !webFetchEnabled) return false;
          if(n === 'web_search' && !webSearchEnabled) return false;
          return true;
        });
      }
      const effort = document.getElementById('opt-effort').value;
      if(effort) body.reasoning_effort = effort;
      const tb = parseInt(document.getElementById('opt-think').value, 10);
      if(!isNaN(tb) && tb >= 0) body.think_budget = tb;

      const aEl = appendMsgEl('assistant', '');
      const bubble = aEl.querySelector('.bubble');
      const meta = aEl.querySelector('.msg-meta');
      bubble.innerHTML = '<span style="color:var(--muted)">Waiting for first token...</span>';

      let thinkAcc = '', textAcc = '';
      let tokCount = 0;
      let finishReason = '';
      const toolCallsMap = new Map();
      const toolResultsView = [];
      const t0 = performance.now();
      let tFirst = 0;

      const paint = () => {
        let html = '';
        if(thinkAcc){
          html += '<details class="think-box"' + ((textAcc || toolResultsView.length) ? '' : ' open') + '><summary><span>Thinking</span><span>' + thinkAcc.length + ' chars</span></summary><div class="think-body">' + escHtml(thinkAcc) + '</div></details>';
        }
        if(textAcc){
          html += renderMd(textAcc);
        }
        for(const tv of toolResultsView){
          const stCls = tv.status === 'ok' ? 'ok' : (tv.status === 'err' ? 'err' : '');
          html += '<details class="tool-card"' + (tv.status === 'running' ? ' open' : '') + '>' +
            '<summary><span>Tool: ' + escHtml(tv.name) + '</span><span class="tool-status ' + stCls + '">' + escHtml(tv.label) + '</span></summary>' +
            '<div class="tool-body">Args: ' + escHtml(tv.args) + (tv.result !== null ? ('\n\nResult:\n' + escHtml(tv.result.slice(0, 2000)) + (tv.result.length > 2000 ? '\n... [preview truncated]' : '')) : '') + '</div></details>';
        }
        if(!html) html = '<span style="color:var(--muted)">...</span>';
        bubble.innerHTML = html;
        const box = document.getElementById('messages');
        box.scrollTop = box.scrollHeight;
      };

      const resp = await fetch('/v1/chat/completions', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify(body),
        signal:abortCtrl.signal
      });
      if(!resp.ok){
        const errTxt = await resp.text();
        throw new Error('HTTP ' + resp.status + ': ' + errTxt);
      }
      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      while(true){
        const {value, done} = await reader.read();
        if(done) break;
        buf += dec.decode(value, {stream:true});
        let nl;
        while((nl = buf.indexOf('\n')) !== -1){
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if(!line.startsWith('data:')) continue;
          const data = line.slice(5).trim();
          if(data === '[DONE]') continue;
          let obj;
          try{ obj = JSON.parse(data); } catch{ continue; }
          const ch = obj.choices && obj.choices[0];
          if(!ch) continue;
          const dl = ch.delta || {};
          if(dl.reasoning_content){
            if(!tFirst) tFirst = performance.now();
            thinkAcc += dl.reasoning_content;
            tokCount++;
            paint();
          }
          if(dl.content){
            if(!tFirst) tFirst = performance.now();
            textAcc += dl.content;
            tokCount++;
            paint();
          }
          if(Array.isArray(dl.tool_calls)){
            if(!tFirst) tFirst = performance.now();
            for(const tc of dl.tool_calls){
              const idx = (tc.index !== undefined) ? tc.index : toolCallsMap.size;
              let entry = toolCallsMap.get(idx);
              if(!entry){
                entry = { id: tc.id || ('call_ui_' + round + '_' + idx), type: 'function', function: { name: '', arguments: '' } };
                toolCallsMap.set(idx, entry);
              }
              if(tc.id) entry.id = tc.id;
              if(tc.function){
                if(tc.function.name) entry.function.name += tc.function.name;
                if(tc.function.arguments) entry.function.arguments += tc.function.arguments;
              }
            }
          }
          if(ch.finish_reason){
            finishReason = ch.finish_reason;
            const tEnd = performance.now();
            const ttft = tFirst ? (tFirst - t0) : (tEnd - t0);
            const decS = tFirst ? Math.max(0.001, (tEnd - tFirst)/1000) : 0;
            meta.textContent = 'TTFT ' + Math.round(ttft) + 'ms · ' + tokCount + ' chunks' +
              (decS > 0 && tokCount > 1 ? (' · ' + ((tokCount - 1)/decS).toFixed(1) + ' ch/s') : '') +
              ' · stop=' + finishReason;
          }
        }
      }

      const toolCalls = Array.from(toolCallsMap.entries()).sort((a,b) => a[0]-b[0]).map(x => x[1]);
      if(toolCalls.length > 0 && allowToolsThisRound){
        historyMsgs.push({
          role: 'assistant',
          content: textAcc || '',
          tool_calls: toolCalls
        });
        for(const tc of toolCalls){
          const tv = { name: tc.function.name, args: tc.function.arguments || '{}', result: null, status: 'running', label: 'running...' };
          toolResultsView.push(tv);
          paint();
          let outStr = '';
          try{
            outStr = await executeBuiltinTool(tc.function.name, tc.function.arguments, abortCtrl.signal);
            tv.status = 'ok';
            tv.label = 'done (' + outStr.length + ' chars)';
            tv.result = outStr;
          } catch(err){
            if(err.name === 'AbortError') throw err;
            outStr = JSON.stringify({ error: err.message });
            tv.status = 'err';
            tv.label = 'error';
            tv.result = outStr;
          }
          paint();
          historyMsgs.push({
            role: 'tool',
            tool_call_id: tc.id,
            name: tc.function.name,
            content: outStr
          });
        }
        continue; // run next assistant turn with tool results
      }

      if(textAcc) historyMsgs.push({role:'assistant', content:textAcc});
      break;
    }
  } catch(e){
    if(e.name === 'AbortError'){
      const lastMeta = document.querySelector('#messages .msg:last-child .msg-meta');
      if(lastMeta) lastMeta.textContent = 'Stopped by user';
    } else {
      const lastBubble = document.querySelector('#messages .msg:last-child .bubble');
      if(lastBubble) lastBubble.innerHTML = '<span style="color:var(--err)">Error: ' + escHtml(e.message) + '</span>';
    }
  } finally {
    abortCtrl = null;
    document.getElementById('btn-send').style.display = 'inline-block';
    document.getElementById('btn-stop').style.display = 'none';
    pollStats();
  }
}

const ta = document.getElementById('input');
ta.addEventListener('keydown', e => {
  if(e.key === 'Enter' && !e.shiftKey){
    e.preventDefault();
    sendMessage();
  }
});
ta.addEventListener('input', () => {
  ta.style.height = 'auto';
  ta.style.height = Math.min(180, ta.scrollHeight) + 'px';
});

pollStats();
setInterval(pollStats, 500);
</script>
</body>
</html>
)NEFON_WEB_UI";
    return kHtml;
}

} // namespace hf
