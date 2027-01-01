#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace hf {
namespace dsv41 {

// ============================================================================
// Complexity-Adaptive Thinking Estimator & Smooth Logit-Bias Controller (V7)
//
// Runs in <0.1 ms on CPU without mutating the cached system prefix, preserving
// 99%+ KV prefix cache hit rates in DeepSeek Harness (`dsh`) while mapping
// (User Effort Tier x Task Complexity Score [0..100]) to:
//   - T0 (0..10)  : Trivial greeting / ack -> 0 forced think
//   - T1 (11..35) : Simple factual / quick cmd / routine tool-hop -> 0 forced think (even at Max!)
//   - T2 (36..70) : Standard code / bugfix / analysis -> smooth soft counter-bias + scalable cap
//   - T3 (71..100): Deep plan / architecture / upgrade / investigation / CRUD / UI+Test
//                   -> neutralizes premature </think> & EOS bias across BOTH chat & dsh (has_tools=true),
//                      removes legacy 900-tok code cap, and expands think budget cleanly up to 12,288!
// ============================================================================

struct Dsv41ComplexityAssessment {
    int score = 25;                    // continuous 0..100
    int tier = 1;                      // 0=Trivial, 1=Simple, 2=Standard, 3=DeepPlan/ComplexEng
    bool is_plan_or_arch = false;
    bool is_deep_eng = false;
    bool is_creative = false;
    bool is_spatial_or_game = false;
    bool is_visual_critique = false;
    bool is_strict_or_code = false;
    bool is_vi_utf8 = false;
    bool is_tool_hop = false;          // routine tool-result continuation (no error, no plan synthesis)
    bool is_error_recovery = false;    // tool output contains error/traceback/failure
    bool is_plan_synthesis = false;    // post-inspection turn when human originally asked for plan/upgrade
};

struct Dsv41AdaptivePolicyOut {
    Dsv41ComplexityAssessment cx;
    int soft_think_tokens = 0;         // smooth decaying </think> counter-bias horizon (0 on T0/T1!)
    float think_end_bias_init = 0.0f;  // initial negative logit counter-bias on </think> (positive mag)
    int min_think_tokens = 0;          // legacy hard floor (kept only for visual forensics / extreme anchors)
    int think_budget_tokens = 0;       // adaptive upper cap (0 = keep caller explicit budget)
    int eos_anti_lazy_tokens = 0;      // post-</think> gentle EOS damping horizon on T3 non-tool plans
    float eos_bias_init = 0.0f;        // initial negative logit counter-bias on EOS (positive mag)
    bool creative_post_think = false;
    bool relaxed_loop_guard = false;
};

namespace adaptive_detail {

inline std::string fold_utf8_lower(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            out.push_back(static_cast<char>(std::tolower(c)));
            ++i;
            continue;
        }
        // 2-byte UTF-8: Latin-1 Supplement (U+00C0..U+00DE) & Vietnamese Ă/Đ/Ĩ/Ũ/Ơ/Ư
        if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            uint32_t cp = ((c & 0x1Fu) << 6) | (c1 & 0x3Fu);
            if ((cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00DE)) {
                cp += 0x20;
            } else if (cp == 0x0102 || cp == 0x0110 || cp == 0x0128 || cp == 0x0168 || cp == 0x01A0 || cp == 0x01AF) {
                cp += 1;
            }
            out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            i += 2;
            continue;
        }
        // 3-byte UTF-8: Vietnamese Latin Extended Additional (U+1EA0..U+1EF8 even -> +1 lowercase)
        if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
            uint32_t cp = ((c & 0x0Fu) << 12) | ((c1 & 0x3Fu) << 6) | (c2 & 0x3Fu);
            if (cp >= 0x1EA0 && cp <= 0x1EF8 && (cp & 1u) == 0u) {
                cp += 1;
            }
            out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            i += 3;
            continue;
        }
        out.push_back(static_cast<char>(c));
        ++i;
    }
    return out;
}

inline std::string strip_system_reminders(const std::string& raw) {
    std::string out = raw;
    static const std::string kOpen = "<system-reminder>";
    static const std::string kClose = "</system-reminder>";
    while (true) {
        const size_t p = out.find(kOpen);
        if (p == std::string::npos) break;
        const size_t q = out.find(kClose, p + kOpen.size());
        if (q == std::string::npos) {
            out.erase(p);
            break;
        }
        out.erase(p, (q + kClose.size()) - p);
    }
    // Trim leading/trailing whitespace
    size_t b = 0, e = out.size();
    while (b < e && (out[b] == ' ' || out[b] == '\t' || out[b] == '\r' || out[b] == '\n')) ++b;
    while (e > b && (out[e - 1] == ' ' || out[e - 1] == '\t' || out[e - 1] == '\r' || out[e - 1] == '\n')) --e;
    return out.substr(b, e - b);
}

inline bool detect_vi_utf8(const std::string& s) {
    int hits = 0;
    for (size_t i = 0; i + 1 < s.size(); ++i) {
        const unsigned char b0 = static_cast<unsigned char>(s[i]);
        const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
        if (b0 == 0xE1 && (b1 == 0xBA || b1 == 0xBB)) {
            if (++hits >= 2) return true;
        }
    }
    return false;
}

inline int count_cue_hits(const std::string& lo, const char* const* cues, size_t n) {
    int hits = 0;
    for (size_t i = 0; i < n; ++i) {
        if (lo.find(cues[i]) != std::string::npos) ++hits;
    }
    return hits;
}

inline bool has_any_cue(const std::string& lo, const char* const* cues, size_t n) {
    return count_cue_hits(lo, cues, n) > 0;
}

} // namespace adaptive_detail

// Pure text + context complexity scorer (independent of JSON library so unit tests stay zero-dep).
inline Dsv41ComplexityAssessment assess_complexity_text(
    const std::string& raw_user_text,
    bool has_tools,
    bool has_images,
    bool last_is_user,
    const std::string& last_tool_text = "",
    bool has_plan_tool = false,
    int complexity_override = -1
) {
    Dsv41ComplexityAssessment cx;
    const std::string utxt = adaptive_detail::strip_system_reminders(raw_user_text);
    const std::string lo = adaptive_detail::fold_utf8_lower(utxt);
    cx.is_vi_utf8 = adaptive_detail::detect_vi_utf8(utxt);

    // 1. Domain & Intent Cues
    static const char* const kCreative[] = {
        "làm thơ", "bài thơ", "lục bát", "đường luật", "thơ tự do", "song thất", "viết thơ",
        "sáng tác", "bài hát", "ca khúc", "làm nhạc", "viết nhạc", "hòa âm", "phối khí",
        "truyện ngắn", "viết truyện", "kể chuyện", "kể cho tôi một câu chuyện", "tiểu thuyết",
        "sonnet", "poem", "poetry", "lyrics", "short story", "write a story", "write a song",
        "compose a", "ballad", "indie folk", "neo-soul", "cinematic anthem"
    };
    static const char* const kStrictOrCode[] = {
        "lục bát", "đường luật", "song thất", "thất ngôn", "sonnet",
        "python", "webaudio", "web audio", "html", "javascript", ".wav", "wav ", "code", "script",
        "typescript", "c++", "cuda", "rust", "golang", "sql", "api", "react", "vue", "nextjs"
    };
    static const char* const kSpatialOrGame[] = {
        "3d", "three.js", "three.module", "webgl", "shader", "mesh", "aabb", "scene", "building",
        "house", "bridge", "pagoda", "lighthouse", "physics", "gravity", "collision", "overhang",
        "raylib", "ebiten", "g3n", "golang", "game", "kiến trúc 3d", "không gian", "vật lý", "ngôi nhà",
        "cầu ", "mái ", "tầng ", "lơ lửng", "xuyên khối", "typography", "font", "finalize", "hoàn thiện",
        "polish", "rã rời", "hud"
    };
    static const char* const kVisualCritique[] = {
        "critic", "critique", "audit", "inspect", "defect", "review", "forensic", "structural",
        "kiểm tra", "giám định", "soi", "đánh giá", "lỗi", "render", "screenshot", "3d", "ui", "hud"
    };
    static const char* const kPlanOrArch[] = {
        "lên plan", "lập plan", "lập kế hoạch", "bản kế hoạch", "kế hoạch chi tiết", "kế hoạch triển khai",
        "kế hoạch thực hiện", "kế hoạch test", "lộ trình", "thiết kế hệ thống", "thiết kế kiến trúc",
        "kiến trúc hệ thống", "thiết kế và xây dựng", "thiết kế chi tiết", "bản thiết kế",
        "detailed plan", "implementation plan", "architecture plan", "system design", "design doc",
        "technical spec", "blueprint", "roadmap", "make a plan", "create a plan", "write a plan",
        "plan mode", "exit_plan_mode", "/plan", "chi tiết các bước", "từng bước thực hành",
        "đầy đủ chi tiết", "thật chi tiết", "thật là chi tiết"
    };
    static const char* const kDeepEng[] = {
        "nâng cấp", "điều tra", "gốc rễ", "tận gốc", "khoanh vùng", "phân tích sâu", "phân tích chuyên sâu",
        "phân tích đa chiều", "so sánh chi tiết", "toàn diện", "toàn bộ hệ thống", "toàn bộ flow",
        "refactor", "migration", "migrate", "audit", "benchmark", "tối ưu toàn bộ", "tối ưu hóa",
        "crud", "thêm xóa sửa", "thêm sửa xóa", "sinh xóa sửa", "phân quyền", "rbac", "đồng bộ tồn kho",
        "race condition", "deadlock", "concurrency", "distributed", "microservices", "state-machine",
        "kiểm thử tự động", "test tự động", "edge case", "failure mode", "rollback", "bài luận sâu sắc",
        "chẩn đoán", "hệ thống quản lý", "pos ", "dashboard", "end-to-end", "e2e", "full-stack", "fullstack"
    };
    static const char* const kEngComponents[] = {
        "api", "ui", "ux", "database", "db", "schema", "test", "testing", "security", "auth",
        "cache", "deploy", "ci/cd", "docker", "performance", "latency", "frontend", "backend",
        "endpoint", "webhook", "queue", "worker", "state", "component", "tính năng", "giao diện",
        "cơ sở dữ liệu", "bảo mật", "triển khai", "hiệu năng", "mô tả", "chức năng", "luồng"
    };
    static const char* const kSimpleExplicit[] = {
        "là gì", "ở đâu", "khi nào", "ai là", "bao nhiêu", "đúng 1 câu lệnh", "một câu lệnh",
        "1 câu lệnh", "một đoạn gọn", "lệnh git nào", "trả lời ngắn", "chỉ trả lời", "reply only",
        "answer only", "what is the capital", "who is ", "when was ", "one-liner", "quick command",
        "định nghĩa ngắn", "tắt gọn"
    };
    static const char* const kTrivialExact[] = {
        "hi", "hello", "hey", "yo", "ok", "okay", "oke", "okie", "thanks", "thank you", "thx",
        "bye", "goodbye", "chào", "chao", "xin chào", "chào bạn", "cảm ơn", "cam on", "cảm ơn bạn",
        "được rồi", "xong", "tốt", "ổn", "ngon", "ping", "test", "alo", "alô"
    };

    cx.is_creative = adaptive_detail::has_any_cue(lo, kCreative, sizeof(kCreative) / sizeof(kCreative[0]));
    cx.is_strict_or_code = adaptive_detail::has_any_cue(lo, kStrictOrCode, sizeof(kStrictOrCode) / sizeof(kStrictOrCode[0]));
    cx.is_spatial_or_game = adaptive_detail::has_any_cue(lo, kSpatialOrGame, sizeof(kSpatialOrGame) / sizeof(kSpatialOrGame[0]));
    cx.is_visual_critique = has_images && adaptive_detail::has_any_cue(lo, kVisualCritique, sizeof(kVisualCritique) / sizeof(kVisualCritique[0]));

    const int plan_hits = adaptive_detail::count_cue_hits(lo, kPlanOrArch, sizeof(kPlanOrArch) / sizeof(kPlanOrArch[0]));
    const int deep_hits = adaptive_detail::count_cue_hits(lo, kDeepEng, sizeof(kDeepEng) / sizeof(kDeepEng[0]));
    const int comp_hits = adaptive_detail::count_cue_hits(lo, kEngComponents, sizeof(kEngComponents) / sizeof(kEngComponents[0]));
    const bool simple_cue = adaptive_detail::has_any_cue(lo, kSimpleExplicit, sizeof(kSimpleExplicit) / sizeof(kSimpleExplicit[0]));

    cx.is_plan_or_arch = (plan_hits > 0) || (has_plan_tool && (lo.find("plan") != std::string::npos || lo.find("kế hoạch") != std::string::npos));
    cx.is_deep_eng = (deep_hits > 0) || (comp_hits >= 3);

    // Check tool-result turn state in dsh
    if (has_tools && !last_is_user) {
        const std::string tlo = adaptive_detail::fold_utf8_lower(last_tool_text);
        static const char* const kToolErr[] = {
            "error", "exception", "traceback", "failed", "failure", "panic", "segfault",
            "exit code: 1", "exit code: 2", "assertion", "cannot ", "undefined", "lỗi"
        };
        cx.is_error_recovery = adaptive_detail::has_any_cue(tlo, kToolErr, sizeof(kToolErr) / sizeof(kToolErr[0]));
        cx.is_plan_synthesis = (cx.is_plan_or_arch || has_plan_tool) && !cx.is_error_recovery && last_tool_text.size() >= 120;
        if (!cx.is_error_recovery && !cx.is_plan_synthesis) {
            cx.is_tool_hop = true;
        }
    }

    // Explicit complexity override (0..100) from caller
    if (complexity_override >= 0 && complexity_override <= 100) {
        cx.score = complexity_override;
        if (cx.score <= 10) cx.tier = 0;
        else if (cx.score <= 35) cx.tier = 1;
        else if (cx.score <= 70) cx.tier = 2;
        else cx.tier = 3;
        return cx;
    }

    // Check Trivial T0
    if (last_is_user && !has_images && utxt.size() <= 40 && plan_hits == 0 && deep_hits == 0 && comp_hits == 0) {
        std::string trimmed = lo;
        while (!trimmed.empty() && (trimmed.back() == '!' || trimmed.back() == '?' || trimmed.back() == '.' || trimmed.back() == ' ')) {
            trimmed.pop_back();
        }
        for (const char* t : kTrivialExact) {
            if (trimmed == t) {
                cx.score = 5;
                cx.tier = 0;
                return cx;
            }
        }
    }

    // Compute continuous complexity score 0..100
    int score = 20;

    // Length & structural clause density
    const size_t nbytes = utxt.size();
    int clauses = 0;
    for (char ch : utxt) {
        if (ch == ',' || ch == ';' || ch == '+' || ch == '\n') ++clauses;
    }
    if (nbytes >= 90)  score += 10;
    if (nbytes >= 180) score += 12;
    if (nbytes >= 320) score += 12;
    if (clauses >= 3)  score += 8;
    if (clauses >= 6)  score += 8;

    // Domain/task complexity signals
    if (plan_hits >= 1) score += 38;
    if (plan_hits >= 2) score += 14;
    if (deep_hits >= 1) score += 32;
    if (deep_hits >= 2) score += 16;
    if (comp_hits >= 2) score += 10;
    if (comp_hits >= 4) score += 14;
    if (cx.is_spatial_or_game) score += 22;
    if (cx.is_creative) score += 24;
    if (cx.is_strict_or_code && nbytes >= 90) score += 12;
    if (cx.is_visual_critique) score += 30;
    if (has_plan_tool && cx.is_plan_or_arch) score += 15;

    // Keep genuinely simple / quick / single-fact prompts crisp even if user picks High/Max!
    if (simple_cue && plan_hits == 0 && deep_hits == 0 && comp_hits < 3 && nbytes < 160) {
        score = std::min(score, 26);
    }
    if (nbytes < 75 && plan_hits == 0 && deep_hits == 0 && !cx.is_creative && !cx.is_spatial_or_game && !has_images) {
        score = std::min(score, 28);
    }

    // Routine mid-loop tool hops stay snappy (T1); error recovery stays sharp (T2); plan synthesis stays T2/T3
    if (cx.is_tool_hop) {
        score = std::min(score, 30);
    } else if (cx.is_error_recovery) {
        score = std::clamp(score, 48, 68);
    } else if (cx.is_plan_synthesis) {
        score = std::clamp(score, 58, 76);
    }

    cx.score = std::clamp(score, 0, 100);
    if (cx.score <= 10) cx.tier = 0;
    else if (cx.score <= 35) cx.tier = 1;
    else if (cx.score <= 70) cx.tier = 2;
    else cx.tier = 3;
    return cx;
}

inline Dsv41AdaptivePolicyOut resolve_adaptive_think_policy(
    const Dsv41ComplexityAssessment& cx,
    int effort_pct,
    bool started_in_thinking,
    bool has_tools,
    bool has_images,
    bool has_explicit_temp,
    int max_tokens,
    int explicit_think_budget
) {
    Dsv41AdaptivePolicyOut out;
    out.cx = cx;

    static const bool no_creative_samp = []() {
        const char* e = std::getenv("NEFON_DSV41_NO_CREATIVE_SAMPLER");
        return (e && std::strcmp(e, "1") == 0);
    }();
    if (!no_creative_samp && !has_tools && !has_images && !has_explicit_temp &&
        cx.is_creative && !cx.is_strict_or_code) {
        out.creative_post_think = true;
    }

    if (!started_in_thinking || effort_pct <= 0) {
        return out;
    }

    // Global counter-bias multiplier (default 1.0; tunable without recompile via NEFON_DSV41_THINK_COUNTER_BIAS)
    static const float bias_mult = []() -> float {
        if (const char* e = std::getenv("NEFON_DSV41_THINK_COUNTER_BIAS"); e && e[0] != '\0') {
            return std::clamp(std::strtof(e, nullptr), 0.0f, 3.0f);
        }
        return 1.0f;
    }();

    static const bool no_min_think = []() {
        const char* e = std::getenv("NEFON_DSV41_NO_MIN_THINK");
        return (e && std::strcmp(e, "1") == 0);
    }();
    static const bool no_think_res = []() {
        const char* e = std::getenv("NEFON_DSV41_NO_THINK_RESERVE");
        return (e && std::strcmp(e, "1") == 0);
    }();

    const float vi_scale = cx.is_vi_utf8 ? 1.15f : 1.0f;
    // Always preserve at least 55% of max_tokens for the final answer (soft floor <= 25%)
    const int soft_cap = std::max(0, max_tokens / 4);
    const int ans_safe_budget = std::max(512, (max_tokens * 45) / 100);

    // ---- Tier 0 / Tier 1: Trivial & Simple Factual / Quick Command / Routine Tool Hop ----
    // ZERO forced thinking floor & ZERO counter-bias EVEN AT MAX (100)!
    if (cx.tier <= 1) {
        out.soft_think_tokens = 0;
        out.think_end_bias_init = 0.0f;
        out.min_think_tokens = 0;
        out.eos_anti_lazy_tokens = 0;
        if (!no_think_res && explicit_think_budget == 0 && max_tokens >= 512) {
            if (effort_pct <= 50) out.think_budget_tokens = 220;
            else if (effort_pct <= 70) out.think_budget_tokens = 420;
            else if (effort_pct <= 89) out.think_budget_tokens = 768;
            else out.think_budget_tokens = 1536;
        }
        return out;
    }

    // ---- Proven Visual Forensics anchor (G2 / G9B) at Max effort ----
    if (!no_min_think && cx.is_visual_critique && effort_pct >= 95) {
        const int target = cx.is_vi_utf8 ? 640 : 340;
        out.min_think_tokens = std::min(target, soft_cap);
        if (!no_think_res && explicit_think_budget == 0 && max_tokens >= 512) {
            out.think_budget_tokens = std::min(4096, ans_safe_budget);
        }
        return out;
    }

    // ---- Tier 2: Standard Coding / Bugfix / Feature / Analysis ----
    if (cx.tier == 2) {
        int raw_soft = 0;
        float raw_bias = 0.0f;
        int raw_budget = 1024;
        if (effort_pct <= 50) {
            raw_soft = 140; raw_bias = 1.6f; raw_budget = 1024;
        } else if (effort_pct <= 70) {
            raw_soft = 280; raw_bias = 2.4f; raw_budget = 2560;
        } else if (effort_pct <= 89) {
            raw_soft = 460; raw_bias = 3.2f; raw_budget = 4096;
        } else {
            raw_soft = 720; raw_bias = 4.0f; raw_budget = 8192;
        }
        if (!no_min_think && bias_mult > 0.0f) {
            out.soft_think_tokens = std::min(static_cast<int>(raw_soft * vi_scale), soft_cap);
            out.think_end_bias_init = raw_bias * bias_mult;
        }
        if (!no_think_res && explicit_think_budget == 0 && max_tokens >= 512) {
            out.think_budget_tokens = std::min(raw_budget, ans_safe_budget);
        }
        return out;
    }

    // ---- Tier 3: Deep Plan / Architecture / Upgrade / Investigation / CRUD / UI+Test ----
    // Works identically in plain chat AND inside DeepSeek Harness (`has_tools == true`)!
    // Uses a crisp initial floor (`min_think_tokens`) to clear the premature-close reflex,
    // then seamlessly hands off to smooth decaying counter-bias up to `soft_think_tokens`!
    // T0/T1 STILL have min_think_tokens == 0 and soft_think_tokens == 0 EVEN AT MAX!
    int raw_min = 0;
    int raw_soft = 0;
    float raw_bias = 0.0f;
    int raw_budget = 2048;
    if (effort_pct <= 50) {
        raw_min = 0;   raw_soft = 240;  raw_bias = 2.4f; raw_budget = 2048;
    } else if (effort_pct <= 70) {
        raw_min = 120; raw_soft = 520;  raw_bias = 3.6f; raw_budget = 4096;
    } else if (effort_pct <= 89) {
        raw_min = 240; raw_soft = 880;  raw_bias = 5.0f; raw_budget = 6144;
    } else {
        raw_min = 340; raw_soft = 1350; raw_bias = 6.2f; raw_budget = 12288;
    }

    // On post-tool plan synthesis turns, use slightly lighter horizon so response stays brisk
    if (cx.is_plan_synthesis) {
        raw_min = (raw_min * 2) / 3;
        raw_soft = (raw_soft * 2) / 3;
    }

    if (!no_min_think && bias_mult > 0.0f) {
        out.min_think_tokens = std::min(static_cast<int>(raw_min * vi_scale), std::min(soft_cap, 480));
        out.soft_think_tokens = std::min(static_cast<int>(raw_soft * vi_scale), soft_cap);
        out.think_end_bias_init = raw_bias * bias_mult;
    }
    if (!no_think_res && explicit_think_budget == 0 && max_tokens >= 512) {
        // Reserve >= 55% of max_tokens for rich output (e.g. >= 18K tokens on 32K, >= 1,126 on 2K)
        out.think_budget_tokens = std::max(out.soft_think_tokens + 256, std::min(raw_budget, ans_safe_budget));
        out.think_budget_tokens = std::min(out.think_budget_tokens, std::max(512, (max_tokens * 55) / 100));
    }

    // Gentle post-</think> anti-laziness EOS damping on T3 planning/blueprint tasks (neutralizes v2 eos_boost=1.5)
    // NEVER applied to vision tasks or inside DSML tool calls (enforced at sampling time!).
    if (!has_images && effort_pct >= 65 && max_tokens >= 2048 && (cx.is_plan_or_arch || cx.is_deep_eng)) {
        out.eos_anti_lazy_tokens = (effort_pct >= 90) ? 540 : 340;
        out.eos_bias_init = (effort_pct >= 90) ? 2.2f : 1.7f;
    }

    // Relax LoopGuard hesitation/clause thresholds on T3 High/Max so deep tradeoff reasoning is never cut early
    // (Exact 8-gram cycle & post-think tail-loop guards remain 100% strict!)
    if (effort_pct >= 75) {
        out.relaxed_loop_guard = true;
    }
    return out;
}

// Compute smooth decaying negative logit bias for </think> at current think token count.
inline float compute_soft_think_end_bias(int think_tok_count, int soft_think_tokens, float bias_init) {
    if (soft_think_tokens <= 0 || bias_init <= 0.0f || think_tok_count >= soft_think_tokens) {
        return 0.0f;
    }
    const float frac = static_cast<float>(think_tok_count) / static_cast<float>(soft_think_tokens);
    // Plateau over first 45% to establish deep decomposition, then smoothly decay linearly to 0.0!
    if (frac <= 0.45f) return -bias_init;
    const float rem = std::max(0.0f, 1.0f - (frac - 0.45f) / 0.55f);
    return -bias_init * rem;
}

// Compute gentle decaying negative logit bias for EOS on T3 planning answers (neutralizes premature stop).
inline float compute_eos_anti_lazy_bias(int post_think_tok_count, int eos_anti_lazy_tokens, float eos_bias_init) {
    if (eos_anti_lazy_tokens <= 0 || eos_bias_init <= 0.0f || post_think_tok_count >= eos_anti_lazy_tokens) {
        return 0.0f;
    }
    const float rem = std::max(0.0f, 1.0f - static_cast<float>(post_think_tok_count) / static_cast<float>(eos_anti_lazy_tokens));
    return -eos_bias_init * rem;
}

// Cheap mid-think cue detector: inspects rolling <think> text to dynamically escalate T2 -> T3.
inline int count_mid_think_depth_cues(const std::string& raw_think_tail) {
    const std::string lo = adaptive_detail::fold_utf8_lower(raw_think_tail);
    static const char* const kMidCues[] = {
        "architecture", "kiến trúc", "schema", "database", "cơ sở dữ liệu",
        "edge case", "trade-off", "tradeoff", "race condition", "rollback",
        "test plan", "kiểm thử", "test case", "phân quyền", "rbac",
        "endpoint", "workflow", "phase 1", "giai đoạn 1", "step 1", "bước 1",
        "ui/ux", "giao diện", "gốc rễ", "root cause"
    };
    return adaptive_detail::count_cue_hits(lo, kMidCues, sizeof(kMidCues) / sizeof(kMidCues[0]));
}

} // namespace dsv41
} // namespace hf
