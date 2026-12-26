// CPU-only unit tests for the EVICT-lite MTP cost-utility planner
// (include/evict_planner.hpp). No GPU, no model weights, no CUDA headers.
//
// Covered contracts:
//   - exact argmax of E_tok(k) / C(k) under flat, default and steep cost curves
//   - high-acceptance regime climbs to k = 5, low-acceptance regime drops to k = 1
//   - the periodic exploration probe re-discovers a recovered acceptance regime
//   - NaN / zero / negative / infinite costs and survivals never poison a decision
//   - monotonic survival enforcement during evaluation
//   - only draft positions actually tested are updated
//   - opt-in default is disabled and reset_session() restores the priors

#include "evict_planner.hpp"

#include <cmath>
#include <cstdio>

namespace {

int g_fails = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::printf("FAIL: %s\n", what);
        ++g_fails;
    }
}

void check_near(float got, float want, const char* what) {
    if (!(std::fabs(got - want) <= 1e-4f)) {
        std::printf("FAIL: %s (got %.6f, want %.6f)\n", what, got, want);
        ++g_fails;
    }
}

// Drives `steps` verified rounds with a fixed per-position acceptance pattern.
void drive(hf::EvictPlanner& p, int k, int accepted, int steps) {
    for (int i = 0; i < steps; ++i) p.observe(k, accepted);
}

} // namespace

int main() {
    using hf::EvictPlanner;

    // --- opt-in default is disabled -----------------------------------------
    {
        hf::EvictConfig cfg;
        check(!cfg.enabled, "EvictConfig defaults to disabled (upstream behaviour)");
        check_near(cfg.alpha, 0.06f, "default alpha");
        check(cfg.probe_interval == 32, "default probe interval");
    }

    // --- exact argmax under three cost curves --------------------------------
    {
        EvictPlanner p; // prior survival: 0.82 0.65 0.50 0.36 0.24
        check_near(p.expected_tokens(1), 1.82f, "E_tok(1)");
        check_near(p.expected_tokens(3), 2.97f, "E_tok(3)");
        check(p.select_k(5) == 4, "default cost curve picks k=4");

        for (int k = 1; k <= EvictPlanner::MAX_K; ++k) p.set_cost(k, 1.0f);
        check(p.select_k(5) == 5, "flat cost curve picks k=5 (E_tok strictly grows)");

        const float steep[EvictPlanner::MAX_K + 1] = {0.0f, 1.0f, 4.0f, 9.0f, 16.0f, 25.0f};
        for (int k = 1; k <= EvictPlanner::MAX_K; ++k) p.set_cost(k, steep[k]);
        check(p.select_k(5) == 1, "steep cost curve picks k=1");

        // max_k is a hard cap on the search.
        p.set_cost(1, 1.0f);
        p.set_cost(2, 1.2f);
        p.set_cost(3, 1.5f);
        p.set_cost(4, 1.6f);
        p.set_cost(5, 1.7f);
        check(p.select_k(2) == 2, "max_k caps the candidate set");
        check(p.select_k(1) == 1, "max_k=1 forces k=1");
        check(p.select_k(0) == 1, "max_k=0 is clamped to 1");
        check(p.select_k(99) == 5, "max_k above MAX_K is clamped");
    }

    // --- high / low acceptance regimes ---------------------------------------
    {
        EvictPlanner p;
        drive(p, 5, 5, 120); // every drafted position accepted
        check(p.select_k(5) == 5, "high-acceptance regime picks k=5");

        EvictPlanner q;
        drive(q, 5, 0, 120); // every drafted position rejected
        check(q.select_k(5) == 1, "low-acceptance regime drops to k=1");
    }

    // --- periodic probe recovers a low -> high regime ------------------------
    {
        EvictPlanner p;
        p.probe_interval = 4;
        p.probe_countdown_ = 4;
        for (int i = 0; i < 80; ++i) { // realistic closed loop, acceptance is zero
            const int k = p.select_k(5);
            p.observe(k, 0);
        }
        check(p.select_k(5) == 1, "pegged at k=1 before the regime change");
        int seen_above_one = 0;
        for (int i = 0; i < 400; ++i) {
            const int k = p.select_k(5);
            if (k > 1) ++seen_above_one;
            p.observe(k, k); // acceptance is high again
        }
        check(seen_above_one > 0, "probe explores above k=1 after acceptance recovers");
        check(p.select_k(5) == 5, "probe lets the planner recover to k=5");
    }

    // --- NaN / zero / negative / infinite cost safety ------------------------
    {
        EvictPlanner p;
        p.cost_ms[2] = 0.0f;
        p.cost_ms[3] = std::nanf("");
        p.cost_ms[4] = -3.0f;
        p.cost_ms[5] = INFINITY;
        const int k = p.select_k(5);
        check(k >= 1 && k <= 5, "invalid costs still yield a valid k");
        check(k == 4, "invalid costs fall back to the linear default curve");
        check(std::isfinite(p.utility(k)), "utility stays finite with invalid costs");

        EvictPlanner s;
        s.surv_ema[0] = std::nanf("");
        s.surv_ema[2] = INFINITY;
        s.surv_ema[4] = -1.0f;
        const int ks = s.select_k(5);
        check(ks >= 1 && ks <= 5, "invalid survivals still yield a valid k");
        check(std::isfinite(s.expected_tokens(5)), "E_tok stays finite with invalid survivals");
    }

    // --- monotonic survival enforcement in evaluation -----------------------
    {
        EvictPlanner p;
        p.surv_ema[0] = 0.90f;
        p.surv_ema[1] = 0.10f;
        p.surv_ema[2] = 0.95f; // noisy rise must not add tokens
        p.surv_ema[3] = 0.20f;
        p.surv_ema[4] = 0.99f;
        check_near(p.expected_tokens(5), 1.0f + 0.90f + 4 * 0.10f, "monotonic E_tok");
    }

    // --- only tested positions are updated ----------------------------------
    {
        EvictPlanner p;
        const float before[EvictPlanner::MAX_K] = {p.surv_ema[0], p.surv_ema[1], p.surv_ema[2],
                                                  p.surv_ema[3], p.surv_ema[4]};
        p.observe(2, 1);
        check(p.surv_ema[0] != before[0], "position 0 updated");
        check(p.surv_ema[1] != before[1], "position 1 updated");
        check(p.surv_ema[2] == before[2], "untested position 2 untouched");
        check(p.surv_ema[3] == before[3], "untested position 3 untouched");
        check(p.surv_ema[4] == before[4], "untested position 4 untouched");
        check(p.steps == 1, "observe counts one step");

        // Out-of-range observations are clamped, not propagated.
        p.observe(99, -5);
        for (int j = 0; j < EvictPlanner::MAX_K; ++j) {
            check(p.surv_ema[j] >= EvictPlanner::MIN_SURV && p.surv_ema[j] <= EvictPlanner::MAX_SURV,
                  "survival clamped to [0.01, 0.99]");
        }
    }

    // --- reset_session restores the priors ----------------------------------
    {
        EvictPlanner p;
        drive(p, 5, 0, 50);
        p.reset_session();
        check(p.steps == 0, "reset clears step count");
        check_near(p.surv_ema[0], 0.82f, "reset restores prior surv[0]");
        check_near(p.surv_ema[4], 0.24f, "reset restores prior surv[4]");
        check(p.probe_k_ == 0, "reset clears a pending probe");
    }

    // --- alpha override and invalid alpha fallback --------------------------
    {
        EvictPlanner p;
        p.alpha = 0.5f;
        p.observe(1, 1);
        check_near(p.surv_ema[0], 0.5f * 1.0f + 0.5f * 0.82f, "alpha=0.5 EMA step");

        EvictPlanner q;
        q.alpha = std::nanf("");
        q.observe(1, 1);
        check(std::isfinite(q.surv_ema[0]), "invalid alpha falls back to the default");
        check_near(q.surv_ema[0], 0.06f * 1.0f + 0.94f * 0.82f, "invalid alpha uses 0.06");
    }

    // --- CostBasedDraftPlanner (k=0 floor, multi-source, Suffix3 gate, probe) -
    {
        using hf::CostBasedDraftPlanner;
        using hf::DraftSource;
        CostBasedDraftPlanner cp;

        // Baseline k=0 utility = 1 / 7.03
        check_near(cp.baseline_utility(), 1.0f / 7.03f, "CostBased baseline utility");

        // Suffix3 starts below k=0 utility (conservative prior) so it is NOT selected cold.
        check(cp.best_k_for_source(DraftSource::Suffix3, 4) == 0,
              "Suffix3 stays gated OFF cold");
        // Suffix4/5/6 and Clm start above k=0 utility because draft cost is zero.
        check(cp.best_k_for_source(DraftSource::Suffix4, 4) >= 1,
              "Suffix4 beats k=0 cold");
        check(cp.best_k_for_source(DraftSource::Clm4, 4) >= 1,
              "Clm4 beats k=0 cold");
        // Higher match length beats shorter match length.
        check(cp.utility(DraftSource::Suffix6, 4) > cp.utility(DraftSource::Suffix4, 4),
              "Suffix6 utility > Suffix4 utility");

        // Low-acceptance MTP falls below k=0 and selects None (k=0).
        for (int i = 0; i < 30; ++i) {
            cp.record_outcome(DraftSource::Mtp, 2, 0, 2.0f, 9.6f, false);
        }
        check(cp.best_k_for_source(DraftSource::Mtp, 3) == 0,
              "Cold/failing MTP drops to k=0");
        CostBasedDraftPlanner::Candidate cands[1] = {{DraftSource::Mtp, 3}};
        // Disable probing by clearing budget -> guaranteed k=0 decision.
        cp.probe_budget_frac = 0.0f;
        const auto d_off = cp.choose_best(cands, 1, true);
        check(d_off.source == DraftSource::None && d_off.k == 0,
              "Zero probe budget enforces exact k=0 floor");

        // With 1% probe budget and enough elapsed decode time, a single probe fires.
        cp.probe_budget_frac = 0.01f;
        cp.elapsed_decode_ms = 2000.0f; // budget = 20 ms
        cp.probe_spent_ms = 0.0f;
        cp.steps_since_probe = cp.probe_cooldown;
        const auto d_probe = cp.choose_best(cands, 1, true);
        check(d_probe.source == DraftSource::Mtp && d_probe.k == 1 && d_probe.is_probe,
              "1% probe budget allows k=1 probe of losing source");
        // Immediately after probing, cooldown blocks repeat probing.
        const auto d_cool = cp.choose_best(cands, 1, true);
        check(d_cool.source == DraftSource::None && d_cool.k == 0,
              "Cooldown blocks back-to-back probes");

        // Reset session restores survival EMAs while preserving blended learned costs (P2-4).
        const float expected_m1 = 0.25f * 6.5f + 0.75f * cp.t_m1_ms;
        cp.record_m1(6.5f);
        cp.reset_session();
        check(cp.best_k_for_source(DraftSource::Mtp, 3) >= 1,
              "reset_session restores MTP prior");
        check_near(cp.t_m1_ms, expected_m1, "reset_session preserves learned t_m1_ms");

        // Suffix3 can unlock once observed survival beats k=0.
        for (int i = 0; i < 30; ++i) {
            cp.record_outcome(DraftSource::Suffix3, 2, 2, 0.0f, 9.6f, false);
        }
        check(cp.best_k_for_source(DraftSource::Suffix3, 2) >= 1,
              "Suffix3 unlocks once observed acceptance beats k=0");

        // P2-7: Clm4 < Suffix5 cold, while Clm12 > Suffix6 cold.
        CostBasedDraftPlanner cp2;
        check(cp2.utility(DraftSource::Clm4, 4) < cp2.utility(DraftSource::Suffix5, 4),
              "P2-7: Clm4 utility < Suffix5 utility");
        check(cp2.utility(DraftSource::Clm12, 4) > cp2.utility(DraftSource::Suffix6, 4),
              "P2-7: Clm12 utility > Suffix6 utility");

        // P2-4: First timing sample blends (doesn't overwrite) and outlier >2.5x is rejected.
        const float orig_m1 = cp2.t_m1_ms;
        cp2.record_m1(5.0f);
        check_near(cp2.t_m1_ms, 0.25f * 5.0f + 0.75f * orig_m1, "P2-4: first M=1 sample blends");
        const float after_first = cp2.t_m1_ms;
        cp2.record_m1(50.0f); // > 2.5x outlier spike
        check_near(cp2.t_m1_ms, after_first, "P2-4: outlier M=1 spike rejected");

        // P1-2: Passing verify_ms = -1.0f for Mtp does NOT poison verify_cost[pre_ext_dk].
        const float v1_before = cp2.verify_cost_ms[1];
        cp2.record_outcome(DraftSource::Mtp, 1, 1, 1.5f, -1.0f, false);
        check_near(cp2.verify_cost_ms[1], v1_before, "P1-2: negative verify_ms leaves verify_cost[1] untouched");
        cp2.record_outcome(DraftSource::Hybrid, 4, 3, 0.0f, 11.67f, false);
        check(cp2.verify_obs[4] == 1 && cp2.verify_obs[1] == 0,
              "P1-2: Hybrid records verify_cost[4] only");

        // P2-5: Successful probe (all accepted) credits emitted tokens -> 0 extra probe spend.
        cp2.probe_spent_ms = 0.0f;
        cp2.t_m1_ms = 7.0f;
        cp2.record_outcome(DraftSource::Mtp, 1, 1, 1.5f, 8.6f, /*is_probe=*/true);
        check_near(cp2.probe_spent_ms, 0.0f, "P2-5: successful probe credits emitted tokens");
        // Failed probe (0 accepted) charges excess over 1 * T_m1.
        cp2.record_outcome(DraftSource::Mtp, 1, 0, 1.5f, 8.6f, /*is_probe=*/true);
        check_near(cp2.probe_spent_ms, (1.5f + 8.6f) - 7.0f, "P2-5: failed probe charges net overhead");

        // P2-5: should_extend_hybrid compares base and extended on same non-abstain basis.
        check(cp2.should_extend_hybrid(1, 2), "P2-5: should_extend_hybrid accepts profitable tail");
    }

    if (g_fails == 0) {
        std::printf("ok\n");
        return 0;
    }
    std::printf("FAILED (%d)\n", g_fails);
    return 1;
}
