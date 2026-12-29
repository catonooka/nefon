// ============================================================================
// GPU unit tests for LuckySpec Module A (CoPrune+ Safe).
//
// Drives the test-only entry point hf::test_launch_coprune_worklist (declared in
// kernel_contract.cuh) and checks its outputs against an independent CPU
// reference of CoPrune+ (arXiv:2612.19204, Eq. 3-6 + Corollary 1):
//
//   Eq. 3  baseline top-8 router:       p_e = partial0_e + partial1_e,
//                                      w   = softmax(top-8 logits)
//   Eq. 4  survival-discounted utility: U(e) = sum_t lambda^t * w_{t,e}
//   Eq. 5  window-normalized threshold: w_min_eff = w_min * S_M / S_4,
//                                      S_M = sum_{t<M} lambda^t
//   Eq. 6  utility admission:          e in A  iff  U(e) >= w_min_eff
//   Cor. 1 core floor + free reuse:     draft slot 1 keeps its top k_min
//                                      experts, deeper drafts the top k_min-1,
//                                      +1 on QSA-adjacent layers; any expert
//                                      already in A is reused for free.
//
// Token 0 is the verified anchor and always keeps all 8 experts. Pruned slots
// become (id = -1, weight = 0) and the surviving weights are renormalized per
// token. The worklist packs unique experts in expert-id order together with
// their multiplicity.
//
// Needs a CUDA/HIP GPU; does not load model weights.
// Exit code: 0 = all checks passed, 1 = at least one check failed.

#include <cuda_runtime.h>

#include "kernel_contract.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using hf::ModelConfig;

constexpr int kExperts    = 256;
constexpr int kTopK       = 8;
constexpr int kMaxM       = 8;
constexpr int kMaxSlots   = kMaxM * kTopK;
constexpr int kRouterCols = kExperts + 1; // 256 routed experts + 1 shared gate
constexpr int kNumLayers  = ModelConfig::NUM_LAYERS;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& what) {
    if (cond) {
        ++g_pass;
        std::printf("  [ok]   %s\n", what.c_str());
    } else {
        ++g_fail;
        std::printf("  [FAIL] %s\n", what.c_str());
    }
}

void cuda_check(cudaError_t err, const char* call, int line) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err) +
                                 " at line " + std::to_string(line) + " (" + call + ")");
    }
}
#define TEST_CUDA_CHECK(call) ::cuda_check((call), #call, __LINE__)

// ---------------------------------------------------------------------------
// Deterministic inputs
// ---------------------------------------------------------------------------

uint32_t lcg_next(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

float lcg_unit(uint32_t& s) {
    return static_cast<float>(lcg_next(s) >> 8) * (1.0f / 16777216.0f);
}

int64_t partial_index(int M, int split, int token, int col) {
    return (static_cast<int64_t>(split) * M + token) * kRouterCols + col;
}

// Dispersed, realistic routing: every token gets a random tail plus two hot
// experts drawn from a small shared pool, so some experts are reused across the
// verify window while most tail slots stay low-utility.
std::vector<float> make_dispersed_partials(int M, uint32_t seed) {
    std::vector<float> p(static_cast<size_t>(2) * M * kRouterCols, 0.0f);
    uint32_t s = seed;
    const int hot_pool[4] = {3, 77, 128, 201};
    for (int m = 0; m < M; ++m) {
        for (int e = 0; e < kExperts; ++e) {
            p[partial_index(M, 0, m, e)] = -6.0f + 6.0f * lcg_unit(s);
        }
        p[partial_index(M, 0, m, hot_pool[m % 4])]       = 6.0f + 0.5f * lcg_unit(s);
        p[partial_index(M, 0, m, hot_pool[(m + 1) % 4])] = 5.0f + 0.5f * lcg_unit(s);
        p[partial_index(M, 0, m, kExperts)]              = -1.0f + 2.0f * lcg_unit(s);
    }
    // Split every router logit over the two partial buffers so the kernel's
    // p0 + p1 reduction is exercised.
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < kRouterCols; ++c) {
            const float v = p[partial_index(M, 0, m, c)];
            p[partial_index(M, 0, m, c)] = 0.7f * v;
            p[partial_index(M, 1, m, c)] = 0.3f * v;
        }
    }
    return p;
}

// (expert id, logit) pairs in intended rank order.
using TokenSpec = std::vector<std::pair<int, float>>;

std::vector<float> make_crafted_partials(int M, const std::vector<TokenSpec>& specs) {
    std::vector<float> p(static_cast<size_t>(2) * M * kRouterCols, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int e = 0; e < kExperts; ++e) p[partial_index(M, 0, m, e)] = -30.0f;
        p[partial_index(M, 0, m, kExperts)] = 0.0f;
        for (const auto& entry : specs[m]) {
            p[partial_index(M, 0, m, entry.first)] = entry.second;
        }
    }
    return p;
}

// ---------------------------------------------------------------------------
// CPU reference: baseline router
// ---------------------------------------------------------------------------

struct Route {
    int ids[kTopK];
    float logits[kTopK];
    float weights[kTopK];
    float shared_scale;
};

Route route_token(const float* partials, int M, int m) {
    Route r{};
    const float* p0 = partials + partial_index(M, 0, m, 0);
    const float* p1 = partials + partial_index(M, 1, m, 0);

    float logits[kExperts];
    for (int e = 0; e < kExperts; ++e) logits[e] = p0[e] + p1[e];
    r.shared_scale = 1.0f / (1.0f + expf(-(p0[kExperts] + p1[kExperts])));

    // Iterative arg-max with the kernel's tie-break (lower expert id wins).
    bool used[kExperts] = {};
    for (int k = 0; k < kTopK; ++k) {
        float best_v = -INFINITY;
        int best_i = kExperts;
        for (int e = 0; e < kExperts; ++e) {
            if (used[e]) continue;
            if (logits[e] > best_v || (logits[e] == best_v && e < best_i)) {
                best_v = logits[e];
                best_i = e;
            }
        }
        used[best_i] = true;
        r.ids[k] = best_i;
        r.logits[k] = best_v;
    }

    // softmax over just the 8 winners == renorm(softmax(all)[top-8]).
    const float mx = r.logits[0];
    float ex[kTopK];
    float sum = 0.0f;
    for (int k = 0; k < kTopK; ++k) {
        ex[k] = expf(r.logits[k] - mx);
        sum += ex[k];
    }
    for (int k = 0; k < kTopK; ++k) r.weights[k] = ex[k] / sum;
    return r;
}

int raw_union(const float* partials, int M) {
    bool seen[kExperts] = {};
    int n = 0;
    for (int m = 0; m < M; ++m) {
        const Route r = route_token(partials, M, m);
        for (int k = 0; k < kTopK; ++k) {
            if (!seen[r.ids[k]]) {
                seen[r.ids[k]] = true;
                ++n;
            }
        }
    }
    return n;
}

// ---------------------------------------------------------------------------
// CPU reference: CoPrune+ admission and worklist
// ---------------------------------------------------------------------------

struct CopruneParams {
    int M = 0;
    int layer = -1;
    int force_enable = 0;
    int k_min = 3;
    float w_min = 0.18f;
    float lambda = 0.75f;
    int protect_head = 2;
    int protect_tail = 2;
};

CopruneParams defaults(int M) {
    CopruneParams p;
    p.M = M;
    return p;
}

int clamp_int(int v, int lo, int hi) {
    return std::max(lo, std::min(hi, v));
}

float clamp_float(float v, float lo, float hi) {
    return std::max(lo, std::min(hi, v));
}

bool coprune_enabled(const CopruneParams& p) {
    // The unit test never relies on the environment switch: it passes
    // force_enable=1 whenever pruning is expected, so "env off" is assumed here.
    if (p.M < 2 || p.layer < 0 || p.force_enable == 0) return false;
    const int head = clamp_int(p.protect_head, 0, kNumLayers);
    const int tail = clamp_int(p.protect_tail, 0, kNumLayers);
    return p.layer >= head && p.layer < kNumLayers - tail;
}

// Mirrors the runtime clamp in coprune_make_cfg: lambda in (0, 1].
float coprune_lambda(const CopruneParams& p) {
    return clamp_float(p.lambda, 1e-3f, 1.0f);
}

float window_discount(int M, float lambda) {
    float s = 0.0f;
    float term = 1.0f;
    for (int t = 0; t < M; ++t) {
        s += term;
        term *= lambda;
    }
    return s;
}

float w_min_effective(const CopruneParams& p) {
    const float lam = coprune_lambda(p);
    return clamp_float(p.w_min, 0.0f, 4.0f) * window_discount(p.M, lam) /
           window_discount(4, lam);
}

struct Workload {
    Route routes[kMaxM];
    bool enabled = false;
    int kmin = 0;      // draft slot 1 core floor
    int ktail = 0;     // draft slots t >= 2 core floor
    int qsa_boost = 0; // +1 on QSA-adjacent layers
    float threshold = 0.0f;
    float utility[kExperts] = {};
    bool admitted[kExperts] = {};

    int core_floor(int m) const {
        if (m == 0) return kTopK; // verified anchor
        return std::min(kTopK, ((m == 1) ? kmin : ktail) + qsa_boost);
    }
};

Workload analyze(const float* partials, const CopruneParams& p) {
    Workload w{};
    for (int m = 0; m < p.M; ++m) w.routes[m] = route_token(partials, p.M, m);
    w.enabled = coprune_enabled(p);
    w.kmin = clamp_int(p.k_min, 1, kTopK);
    w.ktail = std::max(1, w.kmin - 1);
    w.qsa_boost = (p.layer >= 0 && ModelConfig::is_qsa_layer(p.layer)) ? 1 : 0;
    w.threshold = w_min_effective(p);
    if (!w.enabled) return w;

    // Corollary 1: token 0 is the anchor (all 8); draft tokens keep their core.
    for (int m = 0; m < p.M; ++m) {
        const int floor = w.core_floor(m);
        for (int r = 0; r < floor; ++r) w.admitted[w.routes[m].ids[r]] = true;
    }

    // Eq. 4: survival-discounted utility over the verify window.
    const float lam = coprune_lambda(p);
    float disc = 1.0f;
    for (int m = 0; m < p.M; ++m) {
        for (int r = 0; r < kTopK; ++r) {
            w.utility[w.routes[m].ids[r]] += disc * w.routes[m].weights[r];
        }
        disc *= lam;
    }

    // Eq. 5-6: window-normalized threshold admission (free reuse is implicit:
    // admission is a set property, so every slot of an admitted expert rides).
    for (int e = 0; e < kExperts; ++e) {
        if (!w.admitted[e] && w.utility[e] >= w.threshold) w.admitted[e] = true;
    }
    return w;
}

struct RefResult {
    int32_t topk_ids[kMaxSlots] = {};
    float topk_weights[kMaxSlots] = {};
    float shared_scale[kMaxM] = {};
    int32_t item_expert_ids[kMaxSlots] = {};
    int32_t item_counts[kMaxSlots] = {};
    int32_t num_items = 0;
};

RefResult coprune_reference(const float* partials, const CopruneParams& p) {
    const Workload w = analyze(partials, p);
    RefResult out{};
    for (int m = 0; m < p.M; ++m) out.shared_scale[m] = w.routes[m].shared_scale;

    for (int m = 0; m < p.M; ++m) {
        const int base = m * kTopK;
        if (!w.enabled) {
            for (int r = 0; r < kTopK; ++r) {
                out.topk_ids[base + r] = w.routes[m].ids[r];
                out.topk_weights[base + r] = w.routes[m].weights[r];
            }
            continue;
        }
        float kept_sum = 0.0f;
        for (int r = 0; r < kTopK; ++r) {
            if (w.admitted[w.routes[m].ids[r]]) kept_sum += w.routes[m].weights[r];
        }
        for (int r = 0; r < kTopK; ++r) {
            const int e = w.routes[m].ids[r];
            if (w.admitted[e] && kept_sum > 0.0f) {
                out.topk_ids[base + r] = e;
                out.topk_weights[base + r] = w.routes[m].weights[r] / kept_sum;
            } else {
                out.topk_ids[base + r] = -1;
                out.topk_weights[base + r] = 0.0f;
            }
        }
    }

    // Worklist: unique experts ordered by expert id (the kernel's ballot order)
    // with their kept-slot multiplicity.
    int counts[kExperts] = {};
    for (int s = 0; s < p.M * kTopK; ++s) {
        const int e = out.topk_ids[s];
        if (e >= 0) ++counts[e];
    }
    int n = 0;
    for (int e = 0; e < kExperts; ++e) {
        if (counts[e] == 0) continue;
        out.item_expert_ids[n] = e;
        out.item_counts[n] = counts[e];
        ++n;
    }
    out.num_items = n;
    for (int i = n; i < kMaxSlots; ++i) {
        out.item_expert_ids[i] = -1;
        out.item_counts[i] = 0;
    }
    return out;
}

RefResult coprune_reference(const std::vector<float>& partials, const CopruneParams& p) {
    return coprune_reference(partials.data(), p);
}

// ---------------------------------------------------------------------------
// GPU driver
// ---------------------------------------------------------------------------

template <typename T>
struct DeviceArray {
    T* ptr = nullptr;
    explicit DeviceArray(size_t n) { TEST_CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T))); }
    ~DeviceArray() {
        if (ptr != nullptr) (void)cudaFree(ptr);
    }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;
    T* get() const { return ptr; }
};

struct GpuResult {
    int32_t topk_ids[kMaxSlots] = {};
    float topk_weights[kMaxSlots] = {};
    float shared_scale[kMaxM] = {};
    int32_t item_expert_ids[kMaxSlots] = {};
    int32_t item_counts[kMaxSlots] = {};
    int32_t num_items = 0;
};

GpuResult run_gpu(const std::vector<float>& partials, const CopruneParams& p) {
    const size_t n_part = static_cast<size_t>(2) * p.M * kRouterCols;
    DeviceArray<float> d_partials(n_part);
    DeviceArray<int32_t> d_topk_ids(kMaxSlots);
    DeviceArray<float> d_topk_weights(kMaxSlots);
    DeviceArray<float> d_shared_scale(kMaxM);
    DeviceArray<int32_t> d_item_expert_ids(kMaxSlots);
    DeviceArray<int32_t> d_item_counts(kMaxSlots);
    DeviceArray<int32_t> d_num_items(1);

    TEST_CUDA_CHECK(cudaMemset(d_topk_ids.get(), 0xFF, kMaxSlots * sizeof(int32_t)));
    TEST_CUDA_CHECK(cudaMemset(d_topk_weights.get(), 0, kMaxSlots * sizeof(float)));
    TEST_CUDA_CHECK(cudaMemset(d_shared_scale.get(), 0, kMaxM * sizeof(float)));
    TEST_CUDA_CHECK(cudaMemset(d_item_expert_ids.get(), 0xFF, kMaxSlots * sizeof(int32_t)));
    TEST_CUDA_CHECK(cudaMemset(d_item_counts.get(), 0, kMaxSlots * sizeof(int32_t)));
    TEST_CUDA_CHECK(cudaMemset(d_num_items.get(), 0, sizeof(int32_t)));
    TEST_CUDA_CHECK(cudaMemcpy(d_partials.get(), partials.data(), n_part * sizeof(float),
                              cudaMemcpyHostToDevice));

    hf::test_launch_coprune_worklist(
        d_partials.get(), d_topk_ids.get(), d_topk_weights.get(), d_shared_scale.get(),
        d_item_expert_ids.get(), d_item_counts.get(), d_num_items.get(),
        p.M, p.layer, p.force_enable, p.k_min, p.w_min, p.lambda, p.protect_head, p.protect_tail,
        /*stream=*/nullptr);
    TEST_CUDA_CHECK(cudaDeviceSynchronize());

    GpuResult g{};
    TEST_CUDA_CHECK(cudaMemcpy(g.topk_ids, d_topk_ids.get(), p.M * kTopK * sizeof(int32_t),
                              cudaMemcpyDeviceToHost));
    TEST_CUDA_CHECK(cudaMemcpy(g.topk_weights, d_topk_weights.get(), p.M * kTopK * sizeof(float),
                              cudaMemcpyDeviceToHost));
    TEST_CUDA_CHECK(cudaMemcpy(g.shared_scale, d_shared_scale.get(), p.M * sizeof(float),
                              cudaMemcpyDeviceToHost));
    TEST_CUDA_CHECK(cudaMemcpy(g.item_expert_ids, d_item_expert_ids.get(),
                              kMaxSlots * sizeof(int32_t), cudaMemcpyDeviceToHost));
    TEST_CUDA_CHECK(cudaMemcpy(g.item_counts, d_item_counts.get(), kMaxSlots * sizeof(int32_t),
                              cudaMemcpyDeviceToHost));
    TEST_CUDA_CHECK(cudaMemcpy(&g.num_items, d_num_items.get(), sizeof(int32_t),
                              cudaMemcpyDeviceToHost));
    return g;
}

// ---------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------

int count_pruned(const GpuResult& g, int M) {
    int n = 0;
    for (int s = 0; s < M * kTopK; ++s) {
        if (g.topk_ids[s] < 0) ++n;
    }
    return n;
}

void check_weight_preservation(const std::string& label, const GpuResult& g, int M) {
    bool sums_ok = true;
    bool holes_ok = true;
    for (int m = 0; m < M; ++m) {
        float sum = 0.0f;
        for (int r = 0; r < kTopK; ++r) {
            const int i = m * kTopK + r;
            sum += g.topk_weights[i];
            if (g.topk_ids[i] < 0) {
                if (g.topk_weights[i] != 0.0f) holes_ok = false; // pruned => weight 0
            } else {
                if (g.topk_ids[i] >= kExperts || !(g.topk_weights[i] > 0.0f)) holes_ok = false;
            }
        }
        if (std::fabs(sum - 1.0f) >= 1e-5f) sums_ok = false;
    }
    check(sums_ok, label + ": per-token weights sum to 1 (abs_err < 1e-5)");
    check(holes_ok, label + ": pruned slots are (id=-1, weight=0), kept slots positive");
}

void check_worklist_invariants(const std::string& label, const GpuResult& g, int M) {
    const int n = std::max(0, std::min(g.num_items, M * kTopK));
    bool unique = true;
    int count_sum = 0;
    int kept_slots = 0;
    for (int s = 0; s < M * kTopK; ++s) {
        if (g.topk_ids[s] >= 0) ++kept_slots;
    }
    for (int i = 0; i < n; ++i) {
        if (g.item_expert_ids[i] < 0 || g.item_expert_ids[i] >= kExperts) unique = false;
        for (int j = 0; j < i; ++j) {
            if (g.item_expert_ids[j] == g.item_expert_ids[i]) unique = false;
        }
        if (g.item_counts[i] <= 0) unique = false;
        count_sum += g.item_counts[i];
        // The item count must equal the number of kept slots using that expert.
        int occurrences = 0;
        for (int s = 0; s < M * kTopK; ++s) {
            if (g.topk_ids[s] == g.item_expert_ids[i]) ++occurrences;
        }
        if (occurrences != g.item_counts[i]) unique = false;
    }
    check(unique, label + ": admitted item expert ids are unique in 0..255 with exact counts");
    check(count_sum == kept_slots, label + ": sum(item_counts) == kept slots");
}

void compare_all(const std::string& label, const GpuResult& g, const RefResult& r, int M) {
    int id_bad = 0;
    float max_w = 0.0f;
    for (int i = 0; i < M * kTopK; ++i) {
        if (g.topk_ids[i] != r.topk_ids[i]) ++id_bad;
        max_w = std::max(max_w, std::fabs(g.topk_weights[i] - r.topk_weights[i]));
    }
    check(id_bad == 0, label + ": topk_ids match CPU reference");
    check(max_w < 1e-5f, label + ": topk_weights match CPU reference (max_abs_err < 1e-5)");

    float max_s = 0.0f;
    for (int m = 0; m < M; ++m) {
        max_s = std::max(max_s, std::fabs(g.shared_scale[m] - r.shared_scale[m]));
    }
    check(max_s < 1e-5f, label + ": shared_scale matches CPU reference");

    check(g.num_items == r.num_items && g.num_items >= 0 && g.num_items <= M * kTopK,
          label + ": num_items matches CPU reference");
    const int n = std::max(0, std::min(std::min(g.num_items, r.num_items), M * kTopK));
    int item_bad = 0;
    for (int i = 0; i < n; ++i) {
        if (g.item_expert_ids[i] != r.item_expert_ids[i] ||
            g.item_counts[i] != r.item_counts[i]) {
            ++item_bad;
        }
    }
    check(item_bad == 0, label + ": worklist (expert ids + counts) matches CPU reference");

    check_weight_preservation(label, g, M);
}

bool bitwise_equal(const GpuResult& a, const GpuResult& b, int M) {
    if (std::memcmp(a.topk_ids, b.topk_ids, sizeof(int32_t) * M * kTopK) != 0) return false;
    if (std::memcmp(a.topk_weights, b.topk_weights, sizeof(float) * M * kTopK) != 0) return false;
    if (std::memcmp(a.shared_scale, b.shared_scale, sizeof(float) * M) != 0) return false;
    if (a.num_items != b.num_items) return false;
    for (int i = 0; i < a.num_items; ++i) {
        if (a.item_expert_ids[i] != b.item_expert_ids[i] ||
            a.item_counts[i] != b.item_counts[i]) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// 1. Disabled path and protected boundary layers
// ---------------------------------------------------------------------------

void test_disabled_and_protected() {
    std::printf("-- 1. disabled / protected layers --\n");
    const int M = 4;
    const std::vector<float> partials = make_dispersed_partials(M, 0xC0FFEEu);

    CopruneParams off = defaults(M);
    off.layer = -1;
    off.force_enable = 0;
    const GpuResult gpu_off = run_gpu(partials, off);
    const RefResult ref_off = coprune_reference(partials, off);
    compare_all("disabled (l=-1, force=0)", gpu_off, ref_off, M);
    check(count_pruned(gpu_off, M) == 0, "disabled: 0 pruned slots");
    check(gpu_off.num_items == raw_union(partials.data(), M),
          "disabled: worklist equals the raw top-8 union");

    for (int layer : {0, 1, 38, 39}) {
        CopruneParams p = defaults(M);
        p.layer = layer;
        p.force_enable = 1; // force on: protection alone must disable pruning
        const GpuResult g = run_gpu(partials, p);
        const RefResult r = coprune_reference(partials, p);
        const std::string label = "protected l=" + std::to_string(layer);
        compare_all(label, g, r, M);
        check(count_pruned(g, M) == 0, label + ": 0 pruned slots");
        check(bitwise_equal(g, gpu_off, M), label + ": bit-identical to the disabled baseline");
    }
}

// ---------------------------------------------------------------------------
// 2. Anchor preservation (token 0)
// ---------------------------------------------------------------------------

void test_anchor_preservation() {
    std::printf("-- 2. anchor preservation (token 0) --\n");
    for (int M : {4, 6}) {
        const std::vector<float> partials = make_dispersed_partials(M, 0xA11CE0u + M);
        CopruneParams p = defaults(M);
        p.layer = 10;
        p.force_enable = 1;
        const GpuResult g = run_gpu(partials, p);
        const RefResult r = coprune_reference(partials, p);
        const std::string label = "anchor M=" + std::to_string(M);
        compare_all(label, g, r, M);

        const Route r0 = route_token(partials.data(), M, 0);
        bool ids_ok = true;
        float max_err = 0.0f;
        for (int k = 0; k < kTopK; ++k) {
            if (g.topk_ids[k] != r0.ids[k]) ids_ok = false;
            max_err = std::max(max_err, std::fabs(g.topk_weights[k] - r0.weights[k]));
        }
        check(ids_ok, label + ": token 0 keeps all 8 original experts in order");
        check(max_err < 1e-5f, label + ": token 0 weights unchanged (max_abs_err < 1e-5)");
        check(count_pruned(g, M) > 0, label + ": draft tokens are actually pruned");
    }
}

// ---------------------------------------------------------------------------
// 3. Core floor, free core reuse, utility rule
// ---------------------------------------------------------------------------

void test_core_reuse_and_utility() {
    std::printf("-- 3. core floor / free reuse / utility --\n");
    for (int M : {4, 6}) {
        const std::vector<float> partials = make_dispersed_partials(M, 0x5EEDu + M);
        CopruneParams p = defaults(M);
        p.layer = 10;
        p.force_enable = 1;
        const GpuResult g = run_gpu(partials, p);
        const RefResult r = coprune_reference(partials, p);
        const std::string label = "dispersed M=" + std::to_string(M);
        compare_all(label, g, r, M);
        check_worklist_invariants(label, g, M);

        const int raw = raw_union(partials.data(), M);
        check(g.num_items < raw,
              label + ": num_items drops below the raw union (" + std::to_string(g.num_items) +
                  " < " + std::to_string(raw) + ")");

        const Workload w = analyze(partials.data(), p);
        bool floor_ok = true;
        for (int m = 0; m < M; ++m) {
            int kept = 0;
            for (int k = 0; k < kTopK; ++k) {
                if (g.topk_ids[m * kTopK + k] >= 0) ++kept;
            }
            const int need = w.core_floor(m);
            if (kept < need) floor_ok = false;
        }
        check(floor_ok, label + ": every token keeps at least its core floor");
    }

    // Core-reuse edge case: token 2's tiny rank-7 expert is token 0's anchor
    // expert, so it is admitted for free; the same tiny weight on a unique
    // expert in token 3 is utility-pruned.
    {
        const int M = 4;
        const int E0 = 17;
        const int E1 = 18;
        std::vector<TokenSpec> specs(M);
        specs[0] = {{E0, 10.0f}, {40, 9.0f}, {41, 8.0f}, {42, 7.0f},
                    {43, 6.0f},  {44, 5.0f}, {45, 4.0f}, {46, 3.0f}};
        specs[1] = {{50, 10.0f}, {51, 9.0f}, {52, 8.0f}, {53, 7.0f},
                    {54, 6.0f},  {55, 5.0f}, {56, 4.0f}, {57, 3.0f}};
        specs[2] = {{60, 10.0f}, {61, 9.0f}, {62, 8.0f}, {63, 7.0f},
                    {64, 6.0f},  {65, 5.0f}, {66, 4.0f}, {E0, 0.2f}};
        specs[3] = {{70, 10.0f}, {71, 9.0f}, {72, 8.0f}, {73, 7.0f},
                    {74, 6.0f},  {75, 5.0f}, {76, 4.0f}, {E1, 0.2f}};
        const std::vector<float> partials = make_crafted_partials(M, specs);
        CopruneParams p = defaults(M);
        p.layer = 10;
        p.force_enable = 1;
        const GpuResult g = run_gpu(partials, p);
        const RefResult r = coprune_reference(partials, p);
        compare_all("core reuse", g, r, M);

        const Workload w = analyze(partials.data(), p);
        check(g.topk_ids[2 * kTopK + 7] == E0,
              "core reuse: token 2 rank 7 is token 0's anchor expert");
        check(g.topk_ids[2 * kTopK + 7] >= 0,
              "core reuse: duplicate expert is admitted for free");
        const float own_u = std::pow(p.lambda, 2) * w.routes[2].weights[7];
        check(own_u < w.threshold,
              "core reuse: token 2's own utility for it is below the threshold");
        check(w.admitted[E0], "core reuse: expert is in the admitted set");
        check(g.topk_ids[3 * kTopK + 7] == -1,
              "core reuse: unique low-utility control expert is pruned");
    }
}

// ---------------------------------------------------------------------------
// 4. Weight-sum preservation (explicit sweep; also checked in every case)
// ---------------------------------------------------------------------------

void test_weight_preservation() {
    std::printf("-- 4. weight-sum preservation --\n");
    for (int M : {2, 4, 6, 8}) {
        const std::vector<float> partials = make_dispersed_partials(M, 0xBADCAFEu + M);
        CopruneParams p = defaults(M);
        p.layer = 10;
        p.force_enable = 1;
        const GpuResult g = run_gpu(partials, p);
        const RefResult r = coprune_reference(partials, p);
        const std::string label = "weights M=" + std::to_string(M);
        compare_all(label, g, r, M);
        bool any_pruned = count_pruned(g, M) > 0;
        check(any_pruned, label + ": pruning occurred, so renormalization is exercised");
    }
}

// ---------------------------------------------------------------------------
// 5. QSA-adjacent +1 core boost
// ---------------------------------------------------------------------------

void test_qsa_adjacent_boost() {
    std::printf("-- 5. QSA-adjacent +1 core boost --\n");
    const int M = 4;
    const int P = 99;
    std::vector<TokenSpec> specs(M);
    specs[0] = {{100, 10.0f}, {101, 9.0f}, {102, 8.0f}, {103, 7.0f},
                {104, 6.0f},  {105, 5.0f}, {106, 4.0f}, {107, 3.0f}};
    specs[1] = {{110, 9.0f}, {111, 8.0f}, {112, 7.0f}, {P, 1.0f},
                {113, 0.8f}, {114, 0.6f}, {115, 0.4f}, {116, 0.2f}};
    specs[2] = {{120, 10.0f}, {121, 9.0f}, {122, 8.0f}, {123, 7.0f},
                {124, 6.0f},  {125, 5.0f}, {126, 4.0f}, {127, 3.0f}};
    specs[3] = {{130, 10.0f}, {131, 9.0f}, {132, 8.0f}, {133, 7.0f},
                {134, 6.0f},  {135, 5.0f}, {136, 4.0f}, {137, 3.0f}};
    const std::vector<float> partials = make_crafted_partials(M, specs);

    auto run = [&](int layer) {
        CopruneParams p = defaults(M);
        p.layer = layer;
        p.force_enable = 1;
        const GpuResult g = run_gpu(partials, p);
        const RefResult r = coprune_reference(partials, p);
        compare_all("qsa l=" + std::to_string(layer), g, r, M);
        return std::make_pair(g, analyze(partials.data(), p));
    };
    const auto res_qsa = run(3);
    const auto res_plain = run(4);
    const GpuResult& g3 = res_qsa.first;
    const GpuResult& g4 = res_plain.first;
    const Workload& w3 = res_qsa.second;
    const Workload& w4 = res_plain.second;

    check(ModelConfig::is_qsa_layer(3), "l=3 is a QSA layer (3 % 4 == 3)");
    check(!ModelConfig::is_qsa_layer(4), "l=4 is not a QSA layer");
    check(w3.core_floor(1) == w4.core_floor(1) + 1,
          "QSA-adjacent layer gets +1 core floor for draft slot 1 (4 vs 3)");
    check(w4.kmin == 3 && w4.ktail == 2,
          "defaults: slot-1 floor 3, deeper-draft floor 2");
    check(g3.topk_ids[1 * kTopK + 3] == P, "l=3 keeps draft slot 1 rank 3 (floor 4)");
    check(g4.topk_ids[1 * kTopK + 3] == -1, "l=4 prunes draft slot 1 rank 3 (floor 3)");
    check(!w4.admitted[P], "l=4: rank-3 expert is not admitted by utility either");
}

// ---------------------------------------------------------------------------
// 6. Window-length normalization
// ---------------------------------------------------------------------------

// Probe template: three equal high experts at ranks 0-2, the probe expert 3 at
// rank 3 (tie-break by id), four negligible tail experts. Returns rank-3 weight.
float probe_weight(float probe_logit) {
    std::vector<TokenSpec> spec(1);
    spec[0] = {{0, 0.1f}, {1, 0.1f}, {2, 0.1f}, {3, probe_logit},
               {4, -20.0f}, {5, -20.0f}, {6, -20.0f}, {7, -20.0f}};
    const std::vector<float> partials = make_crafted_partials(1, spec);
    const Route r = route_token(partials.data(), 1, 0);
    int rank = -1;
    for (int k = 0; k < kTopK; ++k) {
        if (r.ids[k] == 3) rank = k;
    }
    if (rank != 3) return -1.0f; // probe left its slot: bisection must stay below
    return r.weights[rank];
}

float solve_probe_logit(float target_u, int M, float lambda) {
    float disc = 0.0f;
    float term = lambda; // t = 1..M-1
    for (int t = 1; t < M; ++t) {
        disc += term;
        term *= lambda;
    }
    const float target_w = target_u / disc;
    float lo = -15.0f;
    float hi = 0.099f;
    for (int it = 0; it < 80; ++it) {
        const float mid = 0.5f * (lo + hi);
        if (probe_weight(mid) < target_w) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5f * (lo + hi);
}

void test_window_normalization() {
    std::printf("-- 6. window-length normalization --\n");
    // Two accumulated utilities: 0.13 is only admitted at M=2, 0.184 only up to
    // M=4; both flip exactly at the window-normalized threshold.
    const float targets[2] = {0.13f, 0.184f};
    for (int M : {2, 4, 6, 8}) {
        for (float target : targets) {
            const float h = solve_probe_logit(target, M, 0.75f);
            std::vector<TokenSpec> specs(M);
            specs[0] = {{200, 5.0f}, {201, 4.5f}, {202, 4.0f}, {203, 3.5f},
                        {204, 3.0f}, {205, 2.5f}, {206, 2.0f}, {207, 1.5f}};
            for (int m = 1; m < M; ++m) {
                specs[m] = {{0, 0.1f}, {1, 0.1f}, {2, 0.1f}, {3, h},
                            {4, -20.0f}, {5, -20.0f}, {6, -20.0f}, {7, -20.0f}};
            }
            const std::vector<float> partials = make_crafted_partials(M, specs);
            CopruneParams p = defaults(M);
            p.layer = 4;
            p.force_enable = 1;
            const GpuResult g = run_gpu(partials, p);
            const RefResult r = coprune_reference(partials, p);
            const std::string label = "window M=" + std::to_string(M) +
                                      " target=" + std::to_string(target).substr(0, 5);
            compare_all(label, g, r, M);

            const Workload w = analyze(partials.data(), p);
            float u_probe = 0.0f;
            float disc = p.lambda; // token index 1
            bool ranks_ok = true;
            for (int m = 1; m < M; ++m) {
                int rank = -1;
                for (int k = 0; k < kTopK; ++k) {
                    if (w.routes[m].ids[k] == 3) rank = k;
                }
                if (rank != 3) ranks_ok = false;
                u_probe += disc * w.routes[m].weights[rank >= 0 ? rank : 0];
                disc *= p.lambda;
            }
            check(ranks_ok, label + ": probe stays at rank 3 in every draft token");
            check(std::fabs(u_probe - target) < 0.01f,
                  label + ": accumulated probe utility matches the target");

            const float formula_thr =
                p.w_min * window_discount(M, p.lambda) / window_discount(4, p.lambda);
            check(std::fabs(w.threshold - formula_thr) < 1e-6f,
                  label + ": w_min_eff follows w_min * S_M / S_4");
            const bool expected_keep = u_probe >= formula_thr;
            check(w.admitted[3] == expected_keep,
                  label + ": admission follows the window-normalized threshold");
            // Explicit cross-M expectations for the two probe levels.
            if (target == targets[0]) {
                check(w.admitted[3] == (M == 2), label + ": 0.13 admitted only at M=2");
            } else {
                check(w.admitted[3] == (M <= 4), label + ": 0.184 admitted only up to M=4");
            }
        }
    }
}

} // namespace

int main() {
    std::printf("== coprune verify worklist ==\n");
    try {
        TEST_CUDA_CHECK(cudaSetDevice(0));
        test_disabled_and_protected();
        test_anchor_preservation();
        test_core_reuse_and_utility();
        test_weight_preservation();
        test_qsa_adjacent_boost();
        test_window_normalization();
    } catch (const std::exception& e) {
        std::printf("[FAIL] uncaught exception: %s\n", e.what());
        ++g_fail;
    }
    std::printf("== coprune verify: %s (%d passed, %d failed) ==\n",
                g_fail == 0 ? "ALL PASS" : "FAIL", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
