// GPU parity test for the opt-in two-stage 2-bit Lloyd-Max LM-head screen
// (ROCm/plasm OPT-GEMM-04) vs the full exact EXL3 lm_head decode path.
//
// Synthetic test weights: K=2048, N=32768, EXL3 K=6 mul1 trellis.
//   - Background rows: uniformly random 16-bit trellis states (Gaussian decoded weights).
//   - Structured hot rows: 20 distinct 128-col blocks whose trellis tiles decode to
//     constant positive weights (period-2 bitstreams 0xAAAA -> +0.715, 0x5555 -> +0.357),
//     producing clear top-1 margin plus close runners-up across tokens.
// Checks M=1 and M=4:
//   * 100% exact top-1 argmax parity with full launch_exl3_linear
//   * exact top-16 candidate recall and rescored logit max_abs_diff < 1e-3
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>

#include "kernel_contract.cuh"
#include "lm_head_screen.cuh"

using namespace hf;

namespace {

constexpr int kK = 2048;
constexpr int kN = 32768; // 256 128-col blocks: full decode uses fused K1 path (>= 256 blocks)
constexpr int kBits = 6;
constexpr int kTileU16 = 16 * kBits; // 96 uint16 per 16x16 trellis tile
constexpr int kTopK = 256;
constexpr int kHotBlocks = 20;
constexpr int kMaxM = 4;

uint32_t g_rng = 0x1234ABCDu;
uint32_t next_u32() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}

bool check_case(int M, const half* d_x, const half* d_suh, const half* d_svh,
                const Exl3Linear& w, const LmHeadScreen& screen,
                void* d_scratch_full, void* d_scratch_screen, size_t scratch_bytes) {
    float* d_ref = nullptr;
    float* d_out = nullptr;
    const size_t logits_elems = static_cast<size_t>(M) * kN;
    HF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_ref), logits_elems * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_out), logits_elems * sizeof(float)));

    launch_exl3_linear(d_x, d_scratch_full, w, d_ref, nullptr, M, 0);
    launch_lm_head_screen(d_x, d_scratch_screen, scratch_bytes, w, screen, d_out, M, 0);
    HF_CUDA_CHECK(cudaGetLastError());
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_ref(logits_elems);
    std::vector<float> h_out(logits_elems);
    HF_CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, logits_elems * sizeof(float), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, logits_elems * sizeof(float), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaFree(d_ref));
    HF_CUDA_CHECK(cudaFree(d_out));

    bool ok = true;
    for (int m = 0; m < M; ++m) {
        const float* ref = h_ref.data() + static_cast<size_t>(m) * kN;
        const float* out = h_out.data() + static_cast<size_t>(m) * kN;
        std::vector<int> order(kN);
        std::iota(order.begin(), order.end(), 0);
        const int top_n = 16;
        std::partial_sort(order.begin(), order.begin() + top_n, order.end(),
                          [&](int a, int b) {
                              const float va = ref[a], vb = ref[b];
                              if (va != vb) return va > vb;
                              return a < b;
                          });

        const int exact_top1 = order[0];
        int screen_top1 = 0;
        float screen_max = -1e31f;
        for (int n = 0; n < kN; ++n) {
            if (out[n] > screen_max) { screen_max = out[n]; screen_top1 = n; }
        }

        float max_abs = 0.0f;
        int recalled = 0;
        bool rescored_ok = true;
        for (int r = 0; r < top_n; ++r) {
            const int id = order[r];
            const float sv = out[id];
            if (sv <= -1e29f) {
                rescored_ok = false;
            } else {
                const float diff = std::fabs(sv - ref[id]);
                if (diff > max_abs) max_abs = diff;
                if (diff >= 1e-3f) rescored_ok = false;
                ++recalled;
            }
        }

        // Screen top-16 set must equal exact top-16 set (all candidates rescored).
        std::vector<int> sorder(kN);
        std::iota(sorder.begin(), sorder.end(), 0);
        std::partial_sort(sorder.begin(), sorder.begin() + top_n, sorder.end(),
                          [&](int a, int b) {
                              const float va = out[a], vb = out[b];
                              if (va != vb) return va > vb;
                              return a < b;
                          });
        std::vector<int> exact_set(order.begin(), order.begin() + top_n);
        std::vector<int> screen_set(sorder.begin(), sorder.begin() + top_n);
        std::sort(exact_set.begin(), exact_set.end());
        std::sort(screen_set.begin(), screen_set.end());

        const bool case_ok = (screen_top1 == exact_top1) && (recalled == top_n) &&
                             rescored_ok && (exact_set == screen_set);
        std::printf("  M=%d tok=%d top1=%d/%d top16_recall=%d/%d max_abs_diff=%.3e %s\n",
                    M, m, screen_top1, exact_top1, recalled, top_n, max_abs,
                    case_ok ? "ok" : "FAIL");
        ok = ok && case_ok;
    }
    return ok;
}

} // namespace

int main() {
    const int n_tiles_n = kN / 16;
    const int n_chunks = kN / 128;
    const size_t trellis_elems = static_cast<size_t>(kK / 16) * n_tiles_n * kTileU16;

    std::vector<uint16_t> h_tr(trellis_elems);
    for (size_t i = 0; i < trellis_elems; ++i) {
        h_tr[i] = static_cast<uint16_t>(next_u32() >> 16);
    }

    std::vector<half> h_suh(kK);
    std::vector<half> h_svh(kN);
    for (int i = 0; i < kK; ++i) h_suh[i] = __float2half((next_u32() & 1u) ? 1.0f : -1.0f);
    for (int i = 0; i < kN; ++i) h_svh[i] = __float2half((next_u32() & 1u) ? 1.0f : -1.0f);

    // Structured hot blocks: constant positive decoded weights from period-2 tile bitstreams.
    std::vector<int> hot_blocks;
    for (int b = 0; b < n_chunks && static_cast<int>(hot_blocks.size()) < kHotBlocks; ++b) {
        if (__half2float(h_svh[b * 128]) > 0.0f) hot_blocks.push_back(b);
    }
    if (static_cast<int>(hot_blocks.size()) != kHotBlocks) {
        std::fprintf(stderr, "FAIL: could not select %d positive-svh hot blocks\n", kHotBlocks);
        return 1;
    }
    uint16_t hot_state[kHotBlocks][16];
    for (int hb = 0; hb < kHotBlocks; ++hb) {
        for (int g = 0; g < 16; ++g) {
            // 0xAAAA -> +0.715, 0x5555 -> +0.357 (constant 16-bit states across even bit windows).
            hot_state[hb][g] = ((next_u32() & 3u) == 0u) ? 0x5555u : 0xAAAAu;
        }
    }
    // Make the first two hot blocks near-ties: same profile except one low-weight group.
    for (int g = 0; g < 15; ++g) hot_state[1][g] = hot_state[0][g];
    hot_state[1][15] = (hot_state[0][15] == 0xAAAAu) ? 0x5555u : 0xAAAAu;

    for (int hb = 0; hb < kHotBlocks; ++hb) {
        const int b = hot_blocks[hb];
        for (int g = 0; g < 16; ++g) {
            const uint16_t state = hot_state[hb][g];
            for (int kt_in = 0; kt_in < 8; ++kt_in) {
                const int kt = g * 8 + kt_in;
                for (int nt_in = 0; nt_in < 8; ++nt_in) {
                    const int nt = b * 8 + nt_in;
                    const size_t base = (static_cast<size_t>(kt) * n_tiles_n + nt) * kTileU16;
                    for (int i = 0; i < kTileU16; ++i) h_tr[base + i] = state;
                }
            }
        }
    }

    // Hidden states: x * suh is nearly constant per 128-group, aligned for structured rows.
    float p[kMaxM][16];
    for (int m = 0; m < kMaxM; ++m) {
        for (int g = 0; g < 16; ++g) {
            p[m][g] = 0.010f + 0.006f * (static_cast<float>(next_u32() & 0xFFFFu) / 65535.0f);
        }
        // Low weight on group 15 keeps the first two structured rows as close runners-up.
        p[m][15] = 0.0005f;
    }
    std::vector<half> h_x(static_cast<size_t>(kMaxM) * kK);
    for (int m = 0; m < kMaxM; ++m) {
        for (int k = 0; k < kK; ++k) {
            const int g = k >> 7;
            const float nz = static_cast<float>(static_cast<int>(next_u32() & 0xFFFFu) - 32768) / 32768.0f;
            const float v = __half2float(h_suh[k]) * p[m][g] * (1.0f + 0.05f * nz);
            h_x[static_cast<size_t>(m) * kK + k] = __float2half(v);
        }
    }

    uint16_t* d_tr = nullptr;
    half* d_suh = nullptr;
    half* d_svh = nullptr;
    half* d_x = nullptr;
    void* d_scratch_full = nullptr;
    void* d_scratch_screen = nullptr;
    constexpr size_t kScratch = 32ULL << 20;
    HF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_tr), trellis_elems * sizeof(uint16_t)));
    HF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_suh), h_suh.size() * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_svh), h_svh.size() * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_x), h_x.size() * sizeof(half)));
    HF_CUDA_CHECK(cudaMalloc(&d_scratch_full, kScratch));
    HF_CUDA_CHECK(cudaMalloc(&d_scratch_screen, kScratch));

    HF_CUDA_CHECK(cudaMemcpy(d_tr, h_tr.data(), trellis_elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(half), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(half), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice));

    Exl3Linear w{};
    w.trellis = d_tr;
    w.suh = d_suh;
    w.svh = d_svh;
    w.in_features = kK;
    w.out_features = kN;
    w.bits = kBits;

    LmHeadScreen screen = build_lm_head_screen(w, kTopK, 0);
    if (!screen.valid()) {
        std::fprintf(stderr, "FAIL: build_lm_head_screen returned invalid screen\n");
        return 1;
    }

    bool ok = true;
    ok &= check_case(1, d_x, d_suh, d_svh, w, screen, d_scratch_full, d_scratch_screen, kScratch);
    ok &= check_case(4, d_x, d_suh, d_svh, w, screen, d_scratch_full, d_scratch_screen, kScratch);

    screen.release();
    HF_CUDA_CHECK(cudaFree(d_tr));
    HF_CUDA_CHECK(cudaFree(d_suh));
    HF_CUDA_CHECK(cudaFree(d_svh));
    HF_CUDA_CHECK(cudaFree(d_x));
    HF_CUDA_CHECK(cudaFree(d_scratch_full));
    HF_CUDA_CHECK(cudaFree(d_scratch_screen));

    if (!ok) {
        std::fprintf(stderr, "FAIL: test_lm_head_screen\n");
        return 1;
    }
    std::printf("PASS: test_lm_head_screen\n");
    return 0;
}
