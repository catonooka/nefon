#include "dsv41_adaptive_think.hpp"
#include "dsv41_loop_guard.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>

using namespace hf::dsv41;

static int g_pass = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); \
        return 1; \
    } \
    ++g_pass; \
} while (0)

int main() {
    // 1. Trivial greetings -> T0, zero forced think even at Max(100)!
    {
        auto cx = assess_complexity_text("Chào bạn!", true, false, true);
        CHECK(cx.tier == 0 && cx.score <= 10, "Vietnamese greeting -> T0");
        auto pol = resolve_adaptive_think_policy(cx, 100, true, true, false, false, 8192, 0);
        CHECK(pol.soft_think_tokens == 0 && pol.min_think_tokens == 0 && pol.think_end_bias_init == 0.0f,
              "T0 has 0 forced think even at Max(100)");
    }

    // 2. Easy factual question WITH dsh <system-reminder> injected -> T1, ZERO forced think even at Max(100)!
    {
        std::string wrapped =
            "<system-reminder>\nCurrent working directory: /repo\nLong harness block...\n</system-reminder>\n"
            "Thủ đô của Nhật Bản là gì?";
        auto cx = assess_complexity_text(wrapped, true, false, true);
        CHECK(cx.tier == 1 && cx.score <= 35, "Easy factual wrapped in system-reminder -> T1");
        auto pol = resolve_adaptive_think_policy(cx, 100, true, true, false, false, 32768, 0);
        CHECK(pol.soft_think_tokens == 0 && pol.min_think_tokens == 0 && pol.eos_anti_lazy_tokens == 0,
              "Easy factual at Max(100) must have 0 forced floor & 0 EOS bias");
    }

    // 3. Quick single command -> T1, stays concise
    {
        auto cx = assess_complexity_text("Cho mình đúng 1 câu lệnh bash tìm 10 file lớn nhất.", false, false, true);
        CHECK(cx.tier == 1, "Quick bash command -> T1");
        auto pol = resolve_adaptive_think_policy(cx, 100, true, false, false, false, 4096, 0);
        CHECK(pol.soft_think_tokens == 0, "Quick command gets 0 soft floor");
    }

    // 4. Deep Planning inside dsh (has_tools=true) -> T3 with deep soft horizon, high think budget, relaxed LoopGuard, EOS anti-lazy!
    {
        std::string plan_p =
            "Hãy lập một bản kế hoạch (plan) thật chi tiết để thiết kế và xây dựng hệ thống quản lý kho hàng "
            "và bán lẻ (POS + Dashboard UI + Backend API + phân quyền + xử lý đồng bộ tồn kho + kế hoạch test tự động).";
        auto cx = assess_complexity_text(plan_p, true, false, true, "", true);
        CHECK(cx.tier == 3 && cx.score >= 75 && cx.is_plan_or_arch && cx.is_vi_utf8,
              "Vietnamese full-stack POS plan in dsh -> T3");
        auto pol_hi = resolve_adaptive_think_policy(cx, 80, true, true, false, false, 32768, 0);
        CHECK(pol_hi.min_think_tokens >= 240 && pol_hi.soft_think_tokens >= 800 && pol_hi.think_end_bias_init >= 4.5f,
              "T3 High(80) gets initial floor + strong soft </think> counter-bias in dsh");
        CHECK(pol_hi.think_budget_tokens >= 6144, "T3 High(80) removes legacy 900-tok code cap");
        CHECK(pol_hi.eos_anti_lazy_tokens >= 240 && pol_hi.relaxed_loop_guard,
              "T3 High(80) enables EOS anti-laziness & relaxed LoopGuard");

        auto pol_max = resolve_adaptive_think_policy(cx, 100, true, true, false, false, 32768, 0);
        CHECK(pol_max.min_think_tokens > pol_hi.min_think_tokens && pol_max.soft_think_tokens > pol_hi.soft_think_tokens,
              "Max > High initial floor & soft horizon");
        CHECK(pol_max.think_budget_tokens >= 12288, "T3 Max(100) allows up to 12288 think tokens on 32K max_tokens");
    }

    // 5. Complex Upgrade / Investigation / CRUD prompt -> T3 even without the word "plan"
    {
        std::string crud_p =
            "Điều tra gốc rễ lỗi race condition khi thêm sửa xóa bản ghi đồng thời trong API thanh toán, "
            "đề xuất nâng cấp schema database và viết kế hoạch kiểm thử tự động.";
        auto cx = assess_complexity_text(crud_p, true, false, true);
        CHECK(cx.tier == 3 && cx.is_deep_eng, "Upgrade + Investigation + CRUD -> T3");
    }

    // 6. Routine tool-result hop in dsh -> T1 (no slowdown on bash/read hops!), error tool-result -> T2
    {
        std::string plan_p = "Lên plan nâng cấp toàn bộ hệ thống authentication và RBAC.";
        auto cx_hop = assess_complexity_text(plan_p, true, false, false, "file1.py\nfile2.py\n", false);
        CHECK(cx_hop.is_tool_hop && cx_hop.tier == 1, "Routine short tool hop stays T1 fast");
        auto cx_err = assess_complexity_text(plan_p, true, false, false, "Traceback: KeyError: 'role' [exit code: 1]", false);
        CHECK(cx_err.is_error_recovery && cx_err.tier == 2, "Tool error triggers T2 recovery thinking");
    }

    // 7. Smooth </think> counter-bias curve properties
    {
        float b0 = compute_soft_think_end_bias(0, 1000, 5.0f);
        float b40 = compute_soft_think_end_bias(400, 1000, 5.0f);
        float b75 = compute_soft_think_end_bias(725, 1000, 5.0f);
        float b100 = compute_soft_think_end_bias(1000, 1000, 5.0f);
        CHECK(std::fabs(b0 + 5.0f) < 1e-4f && std::fabs(b40 + 5.0f) < 1e-4f, "Plateau over first 45%");
        CHECK(b75 < -2.0f && b75 > -3.0f, "Smooth linear decay past 45%");
        CHECK(std::fabs(b100) < 1e-6f, "Decays cleanly to 0 at horizon");
    }

    // 8. Mid-think depth cue detection
    {
        int h0 = count_mid_think_depth_cues("Tokyo is the capital of Japan.");
        int h2 = count_mid_think_depth_cues("1. Kiến trúc hệ thống và schema database, phân quyền RBAC, kế hoạch kiểm thử.");
        CHECK(h0 == 0 && h2 >= 3, "Mid-think depth cue escalation triggers only on deep multi-part thoughts");
    }

    // 9. Relaxed Dsv41LoopGuard on T3 allows 10 hesitations without false ForceCloseThink, but STILL catches exact 8-gram loop!
    {
        Dsv41LoopGuard g_strict, g_relax;
        g_strict.init(true, true, 99999, false);
        g_relax.init(true, true, 99999, true);
        bool strict_tripped = false, relax_tripped = false;
        for (int i = 0; i < 320; ++i) {
            std::string p = (i % 32 == 0) ? " wait," : (" tok" + std::to_string(i) + " ");
            if (g_strict.observe(1000 + i, p) == Dsv41LoopGuard::Action::ForceCloseThink) strict_tripped = true;
            if (g_relax.observe(1000 + i, p) == Dsv41LoopGuard::Action::ForceCloseThink) relax_tripped = true;
        }
        CHECK(strict_tripped && !relax_tripped, "Relaxed LoopGuard prevents false hesitation cut on T3 deep plan");

        // Exact 8-gram cycle MUST still trip even in relaxed mode!
        bool cycle_tripped = false;
        for (int r = 0; r < 10; ++r) {
            for (int k = 0; k < 8; ++k) {
                if (g_relax.observe(500 + k, " x") == Dsv41LoopGuard::Action::ForceCloseThink) cycle_tripped = true;
            }
        }
        CHECK(cycle_tripped, "Exact 8-gram cycle guard remains 100% strict even in relaxed T3 mode");
    }

    // 10. Explicit complexity_override=95 overrides short prompt cleanly
    {
        auto cx = assess_complexity_text("Check this.", false, false, true, "", false, 95);
        CHECK(cx.tier == 3 && cx.score == 95, "Explicit complexity_override respected");
    }

    std::printf("ALL %d DSV41 ADAPTIVE THINKING UNIT CHECKS PASSED!\n", g_pass);
    return 0;
}
