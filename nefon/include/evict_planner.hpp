#pragma once

// EVICT-lite: startup cost-model / survival-EMA planner for adaptive MTP
// verification depth (arXiv:2605.00342).
//
// For a draft length k the engine pays one draft of k tokens plus one verify of
// k + 1 tokens, and earns 1 + sum_{j<k} P(accepted >= j + 1) emitted tokens.
// The planner keeps a measured cost table C(k) and a per-position survival EMA,
// and picks k* = argmax_k E_tok(k) / C(k).
//
// Header-only and GPU-free: engine.cu and the pure CPU unit test
// (tests/test_evict_mtp.cpp) share exactly this implementation. No CUDA types
// are referenced here, and every decision is host-side (zero per-step syncs).

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace hf {

// Opt-in configuration. Defaults are the upstream behaviour: disabled.
struct EvictConfig {
    bool  enabled        = false;
    float alpha          = 0.06f;
    int   probe_interval = 32;
};

struct EvictPlanner {
    static constexpr int   MAX_K                  = 5;
    static constexpr float DEFAULT_ALPHA          = 0.06f;
    static constexpr int   DEFAULT_PROBE_INTERVAL = 32;
    static constexpr float MIN_SURV               = 0.01f;
    static constexpr float MAX_SURV               = 0.99f;
    // Exploration only probes one position deeper while the current frontier
    // still looks promising; below this the draft is simply too weak to spend on.
    static constexpr float PROBE_SURV_FLOOR       = 0.35f;

    // C(k) = C_draft(k) + C_verify(k + 1) in milliseconds. Index 0 is unused.
    // Defaults are the linear fallback C(k) = 1.0 + 0.12 * k used whenever the
    // startup micro-profiler cannot run (graph capture off, no MTP, failure).
    float cost_ms[MAX_K + 1] = {0.0f, 1.12f, 1.24f, 1.36f, 1.48f, 1.60f};

    // surv_ema[j] = P(accepted >= j + 1), i.e. the probability that draft
    // position j survives verification. Initialised from the EVICT-lite prior.
    float surv_ema[MAX_K] = {0.82f, 0.65f, 0.50f, 0.36f, 0.24f};

    float alpha          = DEFAULT_ALPHA;
    int   probe_interval = DEFAULT_PROBE_INTERVAL;
    int   steps          = 0;

    // Exploration bookkeeping. `select_k` is const, so consuming a pending
    // probe and remembering the last decision happen through mutable fields.
    mutable int probe_k_        = 0;
    mutable int last_selected_k_ = 1;
    mutable int last_max_k_      = MAX_K;
    int         probe_countdown_ = DEFAULT_PROBE_INTERVAL;

    static constexpr float default_cost(int k) {
        return 1.0f + 0.12f * static_cast<float>(k);
    }

    static constexpr float default_survival(int j) {
        constexpr float kInit[MAX_K] = {0.82f, 0.65f, 0.50f, 0.36f, 0.24f};
        return (j >= 0 && j < MAX_K) ? kInit[j] : MIN_SURV;
    }

    // Sanitised cost: out-of-range, zero, negative, NaN and Inf entries fall
    // back to the linear default so a bad measurement can never poison argmax.
    float cost(int k) const {
        if (k < 0 || k > MAX_K) return default_cost(std::max(1, std::min(k, MAX_K)));
        const float c = cost_ms[k];
        return (std::isfinite(c) && c > 0.0f) ? c : default_cost(k);
    }

    // Sanitised and range-clamped survival for position j (no monotonic fix).
    float survival(int j) const {
        if (j < 0 || j >= MAX_K) return MIN_SURV;
        const float s = surv_ema[j];
        if (!std::isfinite(s)) return default_survival(j);
        return std::min(MAX_SURV, std::max(MIN_SURV, s));
    }

    // Expected emitted tokens for draft length k:
    //   E_tok(k) = 1 + sum_{j=0}^{k-1} surv[j]
    // Survival is made monotonically non-increasing during evaluation
    // (surv[j] <= surv[j-1]) so a noisy EMA can never invent an extra token.
    float expected_tokens(int k) const {
        k = std::max(0, std::min(k, MAX_K));
        float e = 1.0f;
        float prev = 1.0f;
        for (int j = 0; j < k; ++j) {
            const float s = std::min(prev, survival(j));
            prev = s;
            e += s;
        }
        return e;
    }

    // Cost-normalised utility E_tok(k) / C(k); exposed for tests and telemetry.
    float utility(int k) const {
        k = std::max(1, std::min(k, MAX_K));
        return expected_tokens(k) / cost(k);
    }

    // k* = argmax_{1..max_k} E_tok(k) / C(k). Ties prefer the smaller (cheaper)
    // k. A pending exploration probe may lift the choice by exactly one.
    int select_k(int max_k) const {
        max_k = std::max(1, std::min(max_k, MAX_K));
        int best = 1;
        float best_u = -1.0f;
        for (int k = 1; k <= max_k; ++k) {
            const float u = utility(k);
            if (u > best_u + 1e-9f) {
                best_u = u;
                best = k;
            }
        }
        if (probe_k_ > best && probe_k_ <= max_k) best = probe_k_;
        probe_k_ = 0;
        last_selected_k_ = best;
        last_max_k_ = max_k;
        return best;
    }

    // Feed one verified step: drafted_k positions were tested, accepted_cnt
    // of them accepted (accepted_cnt <= drafted_k). Only tested positions are
    // updated. Every `probe_interval` steps, if k < max_k and the frontier still
    // survives reasonably often, arm a one-step probe at k + 1 so a later rise
    // in acceptance can be re-discovered instead of locking in a small k.
    void observe(int drafted_k, int accepted_cnt) {
        drafted_k = std::max(0, std::min(drafted_k, MAX_K));
        accepted_cnt = std::max(0, std::min(accepted_cnt, drafted_k));
        const float a = (std::isfinite(alpha) && alpha > 0.0f && alpha < 1.0f) ? alpha : DEFAULT_ALPHA;
        for (int j = 0; j < drafted_k; ++j) {
            const float obs = (j < accepted_cnt) ? 1.0f : 0.0f;
            float next = a * obs + (1.0f - a) * survival(j);
            if (!std::isfinite(next)) next = default_survival(j);
            surv_ema[j] = std::min(MAX_SURV, std::max(MIN_SURV, next));
        }
        ++steps;
        const int interval = std::max(1, probe_interval);
        if (probe_countdown_ > interval) probe_countdown_ = interval;
        if (--probe_countdown_ <= 0) {
            probe_countdown_ = interval;
            const int k = std::max(1, std::min(last_selected_k_, MAX_K));
            if (k < last_max_k_ && survival(k - 1) > PROBE_SURV_FLOOR) probe_k_ = k + 1;
        }
    }

    void set_cost(int k, float ms) {
        if (k < 1 || k > MAX_K) return;
        cost_ms[k] = (std::isfinite(ms) && ms > 0.0f) ? ms : default_cost(k);
    }

    void reset_cost_curve() {
        for (int k = 1; k <= MAX_K; ++k) cost_ms[k] = default_cost(k);
    }

    // Clean reset for a fresh prompt/request. The engine keeps warmed EMAs
    // across requests by default (acceptance behaviour is model, not prompt,
    // specific); call this when a caller wants a cold planner.
    void reset_session() {
        for (int j = 0; j < MAX_K; ++j) surv_ema[j] = default_survival(j);
        steps = 0;
        probe_k_ = 0;
        last_selected_k_ = 1;
        last_max_k_ = MAX_K;
        probe_countdown_ = std::max(1, probe_interval);
    }
};

// ============================================================================
// Cost-Based Multi-Source EVICT Draft Planner with k=0 Baseline
// ============================================================================
// Compares every candidate (source, k) with k in [1..MAX_K] against pure M=1
// (k=0 -> U_0 = 1 / T_m1):
//   U(src, k) = (1 + sum_{j<k} mono_surv(src, j)) / (C_verify[k] + D_src[k])
// Tracks per-source survival EMAs shrunk toward a prior, online T_m1 / C_verify
// / D_src costs, and a ~1% elapsed-time probe budget for recovering sources.

enum class DraftSource : int {
    None = 0,   // k=0 (pure M=1)
    Mtp,
    Suffix3,
    Suffix4,
    Suffix5,
    Suffix6,    // match length >= 6
    Clm4,       // CLM match length 4..5
    Clm6,       // CLM match length 6..7
    Clm8,       // CLM match length 8..11
    Clm12,      // CLM match length >= 12
    Hybrid,     // MTP + suffix tail extension
    Gaad,
    Count
};

inline const char* draft_source_name(DraftSource s) noexcept {
    switch (s) {
        case DraftSource::None:    return "none";
        case DraftSource::Mtp:     return "mtp";
        case DraftSource::Suffix3: return "suffix3";
        case DraftSource::Suffix4: return "suffix4";
        case DraftSource::Suffix5: return "suffix5";
        case DraftSource::Suffix6: return "suffix6";
        case DraftSource::Clm4:    return "clm4";
        case DraftSource::Clm6:    return "clm6";
        case DraftSource::Clm8:    return "clm8";
        case DraftSource::Clm12:   return "clm12";
        case DraftSource::Hybrid:  return "hybrid";
        case DraftSource::Gaad:    return "gaad";
        default:                   return "unknown";
    }
}

inline DraftSource suffix_source_for_match_len(int match_len) noexcept {
    if (match_len >= 6) return DraftSource::Suffix6;
    if (match_len == 5) return DraftSource::Suffix5;
    if (match_len == 4) return DraftSource::Suffix4;
    if (match_len == 3) return DraftSource::Suffix3;
    return DraftSource::None;
}

inline DraftSource clm_source_for_match_len(size_t match_len) noexcept {
    if (match_len >= 12) return DraftSource::Clm12;
    if (match_len >= 8)  return DraftSource::Clm8;
    if (match_len >= 6)  return DraftSource::Clm6;
    if (match_len >= 4)  return DraftSource::Clm4;
    return DraftSource::None;
}

struct CostBasedDraftPlanner {
    static constexpr int   MAX_K       = 6;
    static constexpr int   NUM_SOURCES = static_cast<int>(DraftSource::Count);
    static constexpr float MIN_SURV    = 0.01f;
    static constexpr float MAX_SURV    = 0.99f;

    struct SourceState {
        float    prior_surv[MAX_K]    = {};
        float    surv_ema[MAX_K]      = {};
        uint32_t obs_cnt[MAX_K]       = {};
        float    draft_ms[MAX_K + 1]          = {};
        uint32_t draft_obs[MAX_K + 1]         = {};
        uint8_t  draft_outlier_streak[MAX_K + 1] = {};
        float    abstain_ema          = 0.0f;
        uint32_t abstain_obs          = 0;
        float    prior_n              = 2.0f;
        uint32_t rounds               = 0;
    };

    struct Candidate {
        DraftSource source = DraftSource::None;
        int         max_k  = 0;
    };

    struct Decision {
        DraftSource source   = DraftSource::None;
        int         k        = 0;
        float       utility  = 0.0f;
        bool        is_probe = false;
    };

    SourceState sources[NUM_SOURCES] = {};

    // Online wall-clock cost tables (milliseconds).
    float    t_m1_ms                        = 7.03f;
    uint32_t m1_obs                         = 0;
    uint8_t  m1_outlier_streak              = 0;
    float    verify_cost_ms[MAX_K + 1]      = {7.03f, 8.61f, 9.63f, 10.65f, 11.67f, 12.69f, 13.71f};
    uint32_t verify_obs[MAX_K + 1]          = {};
    uint8_t  verify_outlier_streak[MAX_K + 1] = {};

    float    surv_alpha         = 0.08f;
    float    cost_alpha         = 0.12f;
    float    probe_budget_frac  = 0.01f;   // ~1% elapsed decode time
    float    min_elapsed_probe  = 25.0f;   // ms before probing is allowed
    int      probe_cooldown     = 12;      // minimum steps between probes
    float    elapsed_decode_ms  = 0.0f;
    float    probe_spent_ms     = 0.0f;
    int      steps_since_probe  = 0;
    uint64_t total_probes       = 0;
    uint64_t total_decisions    = 0;

    CostBasedDraftPlanner() {
        reset_all();
    }

    static float default_verify_cost(int k) noexcept {
        k = std::max(0, std::min(k, MAX_K));
        if (k == 0) return 7.03f;
        return 8.61f + 1.02f * static_cast<float>(k - 1);
    }

    static float default_mtp_draft_cost(int k) noexcept {
        k = std::max(0, std::min(k, MAX_K));
        if (k == 0) return 0.0f;
        // Calibrated from measured E7b (MTP_CHAIN_K=1, INGRAPH_MTP_KV=1, NT=1): ~1.59 ms at k_bar=1.23.
        return 1.50f + 0.35f * static_cast<float>(k - 1);
    }

    static bool is_free_source(DraftSource s) noexcept {
        return s == DraftSource::Suffix3 || s == DraftSource::Suffix4 ||
               s == DraftSource::Suffix5 || s == DraftSource::Suffix6 ||
               s == DraftSource::Clm4    || s == DraftSource::Clm6    ||
               s == DraftSource::Clm8    || s == DraftSource::Clm12   ||
               s == DraftSource::Gaad;
    }

    void init_source_priors(DraftSource s) noexcept {
        auto& st = sources[static_cast<int>(s)];
        for (int k = 0; k <= MAX_K; ++k) {
            st.draft_ms[k] = 0.0f;
            st.draft_obs[k] = 0;
            st.draft_outlier_streak[k] = 0;
        }
        for (int j = 0; j < MAX_K; ++j) {
            st.obs_cnt[j] = 0;
        }
        st.abstain_ema = 0.0f;
        st.abstain_obs = 0;
        st.rounds = 0;
        switch (s) {
            case DraftSource::Mtp: {
                // Calibrated for confidence-gated MTP (k_cap=3; step 1..2 only execute when confident).
                constexpr float p[MAX_K] = {0.62f, 0.50f, 0.40f, 0.22f, 0.14f, 0.08f};
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = p[j];
                for (int k = 1; k <= MAX_K; ++k) st.draft_ms[k] = default_mtp_draft_cost(k);
                st.abstain_ema = 0.20f;
                st.prior_n = 3.0f;
                break;
            }
            case DraftSource::Suffix3: {
                // Conservative prior: suffix@len=3 stays gated OFF until evidence proves it beats k=0.
                constexpr float p[MAX_K] = {0.18f, 0.08f, 0.04f, 0.02f, 0.01f, 0.01f};
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = p[j];
                st.prior_n = 3.0f;
                break;
            }
            case DraftSource::Suffix4: {
                // Zero draft cost: break-even is ~16% per position, so allow full k=5..6 unless rejected.
                constexpr float p[MAX_K] = {0.60f, 0.48f, 0.38f, 0.30f, 0.24f, 0.20f};
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = p[j];
                st.prior_n = 2.0f;
                break;
            }
            case DraftSource::Suffix5: {
                constexpr float p[MAX_K] = {0.72f, 0.60f, 0.50f, 0.42f, 0.35f, 0.28f};
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = p[j];
                st.prior_n = 2.0f;
                break;
            }
            case DraftSource::Suffix6: {
                constexpr float p[MAX_K] = {0.85f, 0.76f, 0.68f, 0.60f, 0.52f, 0.44f};
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = p[j];
                st.prior_n = 2.0f;
                break;
            }
            case DraftSource::Clm4: {
                // P2-7: 4..5-gram CLM sits below in-context Suffix5+ so exact local context wins.
                constexpr float p[MAX_K] = {0.62f, 0.50f, 0.40f, 0.32f, 0.25f, 0.20f};
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = p[j];
                st.prior_n = 2.0f;
                break;
            }
            case DraftSource::Clm6: {
                constexpr float p[MAX_K] = {0.74f, 0.64f, 0.54f, 0.45f, 0.37f, 0.30f};
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = p[j];
                st.prior_n = 2.0f;
                break;
            }
            case DraftSource::Clm8: {
                constexpr float p[MAX_K] = {0.82f, 0.74f, 0.66f, 0.58f, 0.50f, 0.42f};
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = p[j];
                st.prior_n = 2.0f;
                break;
            }
            case DraftSource::Clm12: {
                constexpr float p[MAX_K] = {0.88f, 0.82f, 0.76f, 0.70f, 0.64f, 0.58f};
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = p[j];
                st.prior_n = 2.0f;
                break;
            }
            case DraftSource::Hybrid: {
                constexpr float p[MAX_K] = {0.65f, 0.50f, 0.40f, 0.32f, 0.25f, 0.20f};
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = p[j];
                for (int k = 1; k <= MAX_K; ++k) st.draft_ms[k] = default_mtp_draft_cost(std::min(k, 3));
                st.prior_n = 2.0f;
                break;
            }
            case DraftSource::Gaad: {
                constexpr float p[MAX_K] = {0.55f, 0.40f, 0.28f, 0.18f, 0.12f, 0.08f};
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = p[j];
                st.prior_n = 2.0f;
                break;
            }
            default: {
                for (int j = 0; j < MAX_K; ++j) st.prior_surv[j] = st.surv_ema[j] = MIN_SURV;
                st.prior_n = 1.0f;
                break;
            }
        }
    }

    void reset_all() noexcept {
        for (int i = 0; i < NUM_SOURCES; ++i) {
            init_source_priors(static_cast<DraftSource>(i));
        }
        t_m1_ms = 7.03f;
        m1_obs = 0;
        m1_outlier_streak = 0;
        for (int k = 0; k <= MAX_K; ++k) {
            verify_cost_ms[k] = default_verify_cost(k);
            verify_obs[k] = 0;
            verify_outlier_streak[k] = 0;
        }
        elapsed_decode_ms = 0.0f;
        probe_spent_ms = 0.0f;
        steps_since_probe = 0;
        total_probes = 0;
        total_decisions = 0;
    }

    // Per-request reset: preserves learned hardware cost model (T_m1, C_verify, D_src),
    // resets per-source survival EMAs and probe budget so each prompt adapts cleanly.
    void reset_session() noexcept {
        for (int i = 0; i < NUM_SOURCES; ++i) {
            auto& st = sources[i];
            for (int j = 0; j < MAX_K; ++j) {
                st.surv_ema[j] = st.prior_surv[j];
                st.obs_cnt[j] = 0;
            }
            st.abstain_ema = (i == static_cast<int>(DraftSource::Mtp)) ? 0.20f : 0.0f;
            st.abstain_obs = 0;
            st.rounds = 0;
        }
        elapsed_decode_ms = 0.0f;
        probe_spent_ms = 0.0f;
        steps_since_probe = 0;
        total_probes = 0;
        total_decisions = 0;
    }

    float baseline_utility() const noexcept {
        const float t = (std::isfinite(t_m1_ms) && t_m1_ms > 0.05f) ? t_m1_ms : 7.03f;
        return 1.0f / t;
    }

    float verify_cost(int k) const noexcept {
        k = std::max(0, std::min(k, MAX_K));
        const float c = verify_cost_ms[k];
        return (std::isfinite(c) && c > 0.05f) ? c : default_verify_cost(k);
    }

    float draft_cost(DraftSource s, int k) const noexcept {
        k = std::max(0, std::min(k, MAX_K));
        if (s == DraftSource::None || k == 0 || is_free_source(s)) return 0.0f;
        const float d = sources[static_cast<int>(s)].draft_ms[k];
        return (std::isfinite(d) && d >= 0.0f) ? d : 0.0f;
    }

    // Survival probability shrunk toward the source prior.
    float eff_survival(DraftSource s, int j) const noexcept {
        const int si = static_cast<int>(s);
        if (si <= 0 || si >= NUM_SOURCES || j < 0 || j >= MAX_K) return MIN_SURV;
        const auto& st = sources[si];
        const float p0 = std::min(MAX_SURV, std::max(MIN_SURV, st.prior_surv[j]));
        const float em = std::isfinite(st.surv_ema[j])
            ? std::min(MAX_SURV, std::max(MIN_SURV, st.surv_ema[j]))
            : p0;
        const float n_eff = static_cast<float>(std::min<uint32_t>(st.obs_cnt[j], 64u));
        const float pn = (std::isfinite(st.prior_n) && st.prior_n >= 0.0f) ? st.prior_n : 2.0f;
        const float denom = pn + n_eff;
        const float v = (denom > 0.0f) ? ((pn * p0 + n_eff * em) / denom) : p0;
        return std::min(MAX_SURV, std::max(MIN_SURV, v));
    }

    float expected_tokens(DraftSource s, int k) const noexcept {
        k = std::max(0, std::min(k, MAX_K));
        float e = 1.0f;
        float prev = 1.0f;
        for (int j = 0; j < k; ++j) {
            const float sv = std::min(prev, eff_survival(s, j));
            prev = sv;
            e += sv;
        }
        return e;
    }

    float utility(DraftSource s, int k) const noexcept {
        if (s == DraftSource::None || k <= 0) return baseline_utility();
        k = std::min(k, MAX_K);
        const float d_ms = draft_cost(s, k);
        const float v_ms = verify_cost(k);
        if (s == DraftSource::Mtp) {
            // Exact attempt utility incorporating abstain rate (P2-5: expected draft cost uses D(1) on abstain):
            //   U = (p_abs * 1 + (1 - p_abs) * E_tok(k)) / (p_abs * D(1) + (1 - p_abs) * D(k) + p_abs * T_m1 + (1 - p_abs) * C_verify(k))
            const auto& st = sources[static_cast<int>(s)];
            const float p_abs = std::min(0.95f, std::max(0.0f, st.abstain_ema));
            const float t_m1 = (std::isfinite(t_m1_ms) && t_m1_ms > 0.05f) ? t_m1_ms : 7.03f;
            const float d1 = draft_cost(s, 1);
            const float e_draft = p_abs * d1 + (1.0f - p_abs) * d_ms;
            const float e_tok = p_abs * 1.0f + (1.0f - p_abs) * expected_tokens(s, k);
            const float e_cost = e_draft + p_abs * t_m1 + (1.0f - p_abs) * v_ms;
            if (!(std::isfinite(e_cost) && e_cost > 0.05f)) return 0.0f;
            return e_tok / e_cost;
        }
        const float cost = v_ms + d_ms;
        if (!(std::isfinite(cost) && cost > 0.05f)) return 0.0f;
        return expected_tokens(s, k) / cost;
    }

    // Best k in [0..max_k] for a single source (returns 0 if k=0 wins).
    int best_k_for_source(DraftSource s, int max_k, float* out_u = nullptr) const noexcept {
        const float u0 = baseline_utility();
        int best_k = 0;
        float best_u = u0;
        max_k = std::max(0, std::min(max_k, MAX_K));
        if (s != DraftSource::None) {
            for (int k = 1; k <= max_k; ++k) {
                const float u = utility(s, k);
                if (u > best_u + 1e-6f) {
                    best_u = u;
                    best_k = k;
                }
            }
        }
        if (out_u) *out_u = best_u;
        return best_k;
    }

    bool can_probe(float est_overhead_ms) const noexcept {
        if (probe_budget_frac <= 0.0f) return false;
        if (elapsed_decode_ms < min_elapsed_probe) return false;
        if (steps_since_probe < std::max(1, probe_cooldown)) return false;
        const float est = std::max(0.0f, est_overhead_ms);
        return (probe_spent_ms + est) <= (probe_budget_frac * elapsed_decode_ms);
    }

    // Select highest-utility (source, k) among `cands`, falling back to k=0
    // unless a losing source fits within the ~1% elapsed-time probe budget.
    Decision choose_best(const Candidate* cands, int n_cands, bool allow_probe = true) noexcept {
        ++total_decisions;
        ++steps_since_probe;
        const float u0 = baseline_utility();
        Decision best{DraftSource::None, 0, u0, false};
        if (!cands || n_cands <= 0) return best;

        for (int i = 0; i < n_cands; ++i) {
            const DraftSource s = cands[i].source;
            const int mk = std::max(0, std::min(cands[i].max_k, MAX_K));
            if (s == DraftSource::None || mk == 0) continue;
            float u = u0;
            const int bk = best_k_for_source(s, mk, &u);
            if (bk > 0 && u > best.utility + 1e-6f) {
                best = Decision{s, bk, u, false};
            }
        }
        if (best.k > 0 || !allow_probe) return best;

        // No candidate beat k=0: pick the best-utility losing candidate if probe budget allows.
        DraftSource probe_s = DraftSource::None;
        float probe_u = -1.0f;
        float probe_oh = 0.0f;
        for (int i = 0; i < n_cands; ++i) {
            const DraftSource s = cands[i].source;
            const int mk = std::max(0, std::min(cands[i].max_k, MAX_K));
            if (s == DraftSource::None || mk == 0) continue;
            // Always probe with k=1 to minimize overhead.
            const float u = utility(s, 1);
            const float oh = std::max(0.5f, (verify_cost(1) + draft_cost(s, 1)) - t_m1_ms);
            if (u > probe_u) {
                probe_u = u;
                probe_s = s;
                probe_oh = oh;
            }
        }
        if (probe_s != DraftSource::None && can_probe(probe_oh)) {
            steps_since_probe = 0;
            ++total_probes;
            return Decision{probe_s, 1, probe_u, true};
        }
        return best;
    }

    // Marginal check: should we extend an already-drafted chain from `cur_k` to `cur_k + extra_k`
    // using a zero-draft-cost suffix tail?
    bool should_extend_hybrid(int cur_k, int extra_k) const noexcept {
        if (extra_k <= 0 || cur_k < 1 || cur_k >= MAX_K) return false;
        const int tot_k = std::min(cur_k + extra_k, MAX_K);
        const float base_cost = verify_cost(cur_k) + draft_cost(DraftSource::Mtp, cur_k);
        const float ext_cost = verify_cost(tot_k) + draft_cost(DraftSource::Mtp, cur_k);
        if (!(std::isfinite(ext_cost) && ext_cost > 0.05f && std::isfinite(base_cost) && base_cost > 0.05f)) {
            return false;
        }
        // P2-5: Compare base and extended utilities on the same non-abstain conditional basis.
        const float e_base = expected_tokens(DraftSource::Mtp, cur_k);
        float e_ext = e_base;
        float prev = eff_survival(DraftSource::Mtp, cur_k - 1);
        for (int j = cur_k; j < tot_k; ++j) {
            const float sv = std::min(prev, eff_survival(DraftSource::Hybrid, j));
            prev = sv;
            e_ext += sv;
        }
        return (e_ext / ext_cost) > ((e_base / base_cost) + 1e-6f);
    }

    static bool is_cost_outlier(float sample, float cur_est) noexcept {
        return (std::isfinite(cur_est) && cur_est > 0.05f && sample > 2.5f * cur_est);
    }

    void update_cost_ema(float& est, uint32_t& obs, uint8_t& outlier_streak, float sample) const noexcept {
        if (!(std::isfinite(sample) && sample > 0.05f && sample < 500.0f)) return;
        // P2-4 + R2: Reject transient outlier spikes (e.g. one-time HIP graph capture),
        // but accept sustained regime shifts after 3 consecutive high samples.
        if (is_cost_outlier(sample, est)) {
            if (outlier_streak < 2) {
                ++outlier_streak;
                return;
            }
            outlier_streak = 0;
        } else {
            outlier_streak = 0;
        }
        const float a = (obs < 4) ? 0.25f : cost_alpha;
        est = (std::isfinite(est) && est > 0.05f) ? (a * sample + (1.0f - a) * est) : sample;
        ++obs;
    }

    void record_m1(float ms) noexcept {
        if (!(std::isfinite(ms) && ms > 0.1f && ms < 500.0f)) return;
        elapsed_decode_ms += ms;
        update_cost_ema(t_m1_ms, m1_obs, m1_outlier_streak, ms);
        verify_cost_ms[0] = t_m1_ms;
    }

    void record_draft_only(DraftSource s, int drafted_k, float draft_ms, bool is_probe = false) noexcept {
        const int si = static_cast<int>(s);
        if (si <= 0 || si >= NUM_SOURCES) return;
        const int dk = std::max(0, std::min(drafted_k, MAX_K));
        auto& st = sources[si];
        if (std::isfinite(draft_ms) && draft_ms >= 0.0f && draft_ms < 500.0f) {
            elapsed_decode_ms += draft_ms;
            if (is_probe) probe_spent_ms += draft_ms;
            if (!is_free_source(s)) {
                const int ck = std::max(1, dk);
                update_cost_ema(st.draft_ms[ck], st.draft_obs[ck], st.draft_outlier_streak[ck], draft_ms);
            }
        }
        // Track abstain rate separately (exact mixture utility) instead of crushing surv_ema[0]
        // on a brief early streak of confidence-gate abstentions.
        if (dk == 0) {
            const float a = 0.08f;
            st.abstain_ema = std::min(0.95f, std::max(0.0f, a * 1.0f + (1.0f - a) * st.abstain_ema));
            ++st.abstain_obs;
            ++st.rounds;
        }
    }

    void record_outcome(
        DraftSource s,
        int drafted_k,
        int accepted_k,
        float draft_ms,
        float verify_ms,
        bool is_probe = false) noexcept
    {
        const int si = static_cast<int>(s);
        if (si <= 0 || si >= NUM_SOURCES) return;
        const int dk = std::max(0, std::min(drafted_k, MAX_K));
        const int ak = std::max(0, std::min(accepted_k, dk));
        auto& st = sources[si];

        const float a_s = (std::isfinite(surv_alpha) && surv_alpha > 0.0f && surv_alpha < 1.0f) ? surv_alpha : 0.08f;
        for (int j = 0; j < dk; ++j) {
            const float obs = (j < ak) ? 1.0f : 0.0f;
            float next = a_s * obs + (1.0f - a_s) * st.surv_ema[j];
            if (!std::isfinite(next)) next = st.prior_surv[j];
            st.surv_ema[j] = std::min(MAX_SURV, std::max(MIN_SURV, next));
            ++st.obs_cnt[j];
        }
        if (dk >= 1 && s == DraftSource::Mtp) {
            const float a_abs = 0.08f;
            st.abstain_ema = std::min(0.95f, std::max(0.0f, (1.0f - a_abs) * st.abstain_ema));
            ++st.abstain_obs;
        }
        ++st.rounds;

        if (std::isfinite(draft_ms) && draft_ms >= 0.0f && draft_ms < 500.0f) {
            elapsed_decode_ms += draft_ms;
            if (!is_free_source(s) && dk >= 1) {
                update_cost_ema(st.draft_ms[dk], st.draft_obs[dk], st.draft_outlier_streak[dk], draft_ms);
            }
        }
        if (std::isfinite(verify_ms) && verify_ms > 0.1f && verify_ms < 500.0f && dk >= 1) {
            elapsed_decode_ms += verify_ms;
            update_cost_ema(verify_cost_ms[dk], verify_obs[dk], verify_outlier_streak[dk], verify_ms);
        }
        if (is_probe) {
            // P2-5: Credit emitted tokens (1 + accepted_k) at T_m1 so successful probes aren't charged as pure loss.
            const float total_round = (std::isfinite(draft_ms) ? draft_ms : 0.0f) +
                                      (std::isfinite(verify_ms) ? verify_ms : 0.0f);
            const float equiv_m1 = static_cast<float>(1 + ak) * t_m1_ms;
            const float extra = total_round - equiv_m1;
            if (extra > 0.0f) probe_spent_ms += extra;
        }
    }
};

} // namespace hf
