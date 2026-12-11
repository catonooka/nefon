#include "vision_tower.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "json.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

#include "safetensors_loader.hpp"

namespace hf {

namespace {

constexpr float kLnEps = 1e-6f;

#ifdef _OPENMP
// OpenMP team size for this compute-bound, memory-streaming kernel.
//
// The library default is one thread per logical CPU. On a 16-core / 32-thread Zen 2 that
// makes embed() for a 448x448 image take 2.7-5.1 s instead of 1.5 s, and erratically: SMT
// siblings, the HTTP worker threads and the CUDA driver all compete for the same cores.
// 28 of 32 was both the fastest and the most stable setting there. An explicit
// OMP_NUM_THREADS (below the CPU count) is respected as is.
int vit_thread_count() {
    const int procs = omp_get_num_procs();   // logical CPUs; unaffected by OMP_NUM_THREADS
    const int want = omp_get_max_threads();  // honours OMP_NUM_THREADS
    if (want < procs) return want;
    return std::max(1, procs - std::max(2, procs / 8));
}

struct OmpThreadGuard {
    int saved;
    explicit OmpThreadGuard(int n) : saved(omp_get_max_threads()) { omp_set_num_threads(n); }
    ~OmpThreadGuard() { omp_set_num_threads(saved); }
};
#else
struct OmpThreadGuard {
    explicit OmpThreadGuard(int) {}
};
#endif

// Exact GELU (torch nn.GELU(), erf form): the merger's activation. The block MLPs
// use gelu_pytorch_tanh below instead.
inline float gelu_exact(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.70710678118654752f));
}

// x[i0, i1) in place.
void gelu_exact_range(float* x, size_t i0, size_t i1) {
    for (size_t i = i0; i < i1; ++i) x[i] = gelu_exact(x[i]);
}

// BF16 (big-endian upper half of FP32) -> FP32, element-wise.
void bf16_to_f32(const uint16_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = static_cast<uint32_t>(src[i]) << 16;
        float f;
        std::memcpy(&f, &u, sizeof(f));
        dst[i] = f;
    }
}

// out[m, n] = bias[n] + sum_k A[m, k] * B[k, n], row-major.
//
// B is stored transposed at load time (one row per input element k), so the
// inner loop streams B and the output tile contiguously and vectorizes without
// a floating-point reduction. A dot-product form (A[m,:] . B[n,:] over a
// [N, K] weight) re-streams the whole weight matrix for every row of A, which
// for this tower is ~20 MB per row and makes the vision tower memory-bound.
//
// Blocking: k-panels (kKt) are shared through L3 by all threads, output columns
// (kNt) and four rows of A live in L1, and every B load feeds four FMAs.
// lda / ldb / ldc are row strides (0 = tight).
constexpr int kKt = 256;   // k-panel: streamed once through L3 by every thread
constexpr int kNt = 512;   // output columns per pass: 2 KB per row in L1
constexpr int kRows = 4;   // rows of A per block: four FMAs per B load

#ifdef _OPENMP
// A sense-reversing spin barrier for one OpenMP team.
//
// The whole ViT forward pass runs in a single `omp parallel` region and synchronises with
// this instead of `omp barrier` or work-sharing constructs. libgomp decides per process
// whether waiting threads spin or sleep, and inside nefon-serve (many OpenMP teams: every
// HTTP worker thread that ran the ViT owns one) it makes them sleep, which turns each of the
// several thousand sync points of one embed into a futex round trip for the whole team.
// Measured in the server: ~135,000 futex calls per image and the team off-CPU ~60% of a
// 448x448 embed, i.e. 2.0-2.5 s instead of 1.3 s. Here the threads always spin: the phases
// are balanced, so nobody spins for long, and nothing else runs while they do (the team is
// smaller than the CPU count and the server is single-request).
struct SpinBarrier {
    std::atomic<int> arrived{0};
    std::atomic<unsigned> generation{0};
    void wait(int n) {
        const unsigned g = generation.load(std::memory_order_acquire);
        if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
            arrived.store(0, std::memory_order_relaxed);
            generation.fetch_add(1, std::memory_order_release);
        } else {
            while (generation.load(std::memory_order_acquire) == g) {
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
            }
        }
    }
};
#endif

// Who I am in the team that runs one embed. `sync` is a barrier for the whole team; `split`
// hands out contiguous ranges. Every thread executes the same sequence of `sync` calls.
struct Team {
    int tid = 0;
    int nth = 1;
#ifdef _OPENMP
    SpinBarrier* barrier = nullptr;
#endif
    double* waited_ms = nullptr;  // optional: accumulates this thread's barrier wait time
    void sync() const {
#ifdef _OPENMP
        if (barrier) {
            if (waited_ms) {
                const auto t0 = std::chrono::steady_clock::now();
                barrier->wait(nth);
                *waited_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            } else {
                barrier->wait(nth);
            }
        }
#else
        (void)waited_ms;
#endif
    }
    void split(int n, int& i0, int& i1) const {
        const int per = (n + nth - 1) / nth;
        i0 = std::min(n, tid * per);
        i1 = std::min(n, (tid + 1) * per);
    }
};

// One k-panel [kt, ke) x column tile [nt, ne) of
//   out[m, n] = bias[n] + sum_k A[m, k] * B[k, n]
// for the 4-row blocks of A with index in [mb0, mb1). `init` writes bias (or zero) where
// the other panels accumulate. A row is only ever touched by the thread that owns its
// block, and always accumulates in ascending k.
void gemm_panel_f32(const float* A, int M, const float* B, const float* bias, int N, float* out, int lda, int ldb,
                    int ldc, int mb0, int mb1, int kt, int ke, int nt, int ne, bool init) {
    for (int mb = mb0; mb < mb1; ++mb) {
        const int m0 = mb * kRows;
        const int rows = std::min(kRows, M - m0);
        const float* a0 = A + static_cast<size_t>(m0) * lda;
        float* o0 = out + static_cast<size_t>(m0) * ldc;
        if (rows == kRows) {
            float* o1 = o0 + ldc;
            float* o2 = o0 + 2 * ldc;
            float* o3 = o0 + 3 * ldc;
            const float* a1 = a0 + lda;
            const float* a2 = a0 + 2 * lda;
            const float* a3 = a0 + 3 * lda;
            if (init) {
                for (int n = nt; n < ne; ++n) {
                    const float v = bias ? bias[n] : 0.0f;
                    o0[n] = v; o1[n] = v; o2[n] = v; o3[n] = v;
                }
            }
            for (int k = kt; k < ke; ++k) {
                const float* b = B + static_cast<size_t>(k) * ldb;
                const float a0k = a0[k], a1k = a1[k], a2k = a2[k], a3k = a3[k];
                #pragma omp simd
                for (int n = nt; n < ne; ++n) {
                    const float w = b[n];  // one B load feeds four FMAs
                    o0[n] += a0k * w;
                    o1[n] += a1k * w;
                    o2[n] += a2k * w;
                    o3[n] += a3k * w;
                }
            }
        } else {
            for (int r = 0; r < rows; ++r) {
                const float* a = a0 + static_cast<size_t>(r) * lda;
                float* o = o0 + static_cast<size_t>(r) * ldc;
                if (init) {
                    for (int n = nt; n < ne; ++n) o[n] = bias ? bias[n] : 0.0f;
                }
                for (int k = kt; k < ke; ++k) {
                    const float ak = a[k];
                    const float* b = B + static_cast<size_t>(k) * ldb;
                    #pragma omp simd
                    for (int n = nt; n < ne; ++n) o[n] += ak * b[n];
                }
            }
        }
    }
}

// out[M, N] = bias[N] + A[M, K] @ B[K, N], row-major, on the calling thread only, for the
// 4-row blocks of A with index in [mb0, mb1). Used for the small attention matmuls, which
// run several at a time on different threads. lda / ldb / ldc are row strides (0 = tight).
void linear_f32_part(const float* A, int M, const float* B, const float* bias, int K, int N, float* out,
                     int lda, int ldb, int ldc, int mb0, int mb1) {
    if (M <= 0 || N <= 0) return;
    if (lda <= 0) lda = K;
    if (ldb <= 0) ldb = N;
    if (ldc <= 0) ldc = N;
    const int blocks = (M + kRows - 1) / kRows;
    mb0 = std::clamp(mb0, 0, blocks);
    mb1 = std::clamp(mb1, mb0, blocks);
    for (int kt = 0;; kt += kKt) {
        const int ke = std::min(kt + kKt, K);
        for (int nt = 0; nt < N; nt += kNt)
            gemm_panel_f32(A, M, B, bias, N, out, lda, ldb, ldc, mb0, mb1, kt, ke, nt, std::min(nt + kNt, N), kt == 0);
        if (ke >= K) break;
    }
}

// out[M, N] = bias[N] + A[M, K] @ B[K, N], row-major, on the calling team: one call is
// one unit of work for all threads, each computing a contiguous range of the 4-row blocks
// and meeting the others at the team barrier after every k-panel / column tile. The barrier
// is what keeps the team streaming the same ~512 KB of B, so B is fetched once per GEMM
// instead of once per thread. B is stored transposed at load time (one row per input
// element k) so that the inner loop streams B and the output tile contiguously and
// vectorizes without a floating-point reduction. lda / ldb / ldc are row strides (0 = tight).
void linear_f32_team(const Team& tm, const float* A, int M, const float* B, const float* bias, int K, int N, float* out,
                     int lda = 0, int ldb = 0, int ldc = 0) {
    if (M <= 0 || N <= 0) return;
    if (lda <= 0) lda = K;
    if (ldb <= 0) ldb = N;
    if (ldc <= 0) ldc = N;
    const int blocks = (M + kRows - 1) / kRows;
    int mb0 = 0, mb1 = 0;
    tm.split(blocks, mb0, mb1);
    for (int kt = 0; kt < std::max(K, kKt); kt += kKt) {  // K == 0: one pass that writes the bias only
        const int ke = std::min(kt + kKt, K);
        for (int nt = 0; nt < N; nt += kNt) {
            gemm_panel_f32(A, M, B, bias, N, out, lda, ldb, ldc, mb0, mb1, kt, ke, nt, std::min(nt + kNt, N),
                           kt == 0);
            tm.sync();
        }
    }
}

// [rows, cols] -> [cols, rows]; applied once to every weight at load so that
// linear_f32 can stream it as [K, N].
std::vector<float> transpose_f32(std::vector<float> w, int rows, int cols) {
    std::vector<float> t(w.size());
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) t[static_cast<size_t>(c) * rows + r] = w[static_cast<size_t>(r) * cols + c];
    return t;
}

// Per-row affine LayerNorm: (x - mean) / sqrt(var + eps) * w + b, for rows [r0, r1).
void layernorm_rows(const float* x, const float* w, const float* b, int r0, int r1, int cols, float* out) {
    for (int r = r0; r < r1; ++r) {
        const float* xr = x + static_cast<size_t>(r) * cols;
        float* orow = out + static_cast<size_t>(r) * cols;
        double mean = 0.0, var = 0.0;
        for (int c = 0; c < cols; ++c) mean += xr[c];
        mean /= cols;
        for (int c = 0; c < cols; ++c) {
            double d = xr[c] - mean;
            var += d * d;
        }
        var /= cols;
        float inv = 1.0f / std::sqrt(static_cast<float>(var) + kLnEps);
        for (int c = 0; c < cols; ++c) orow[c] = (xr[c] - mean) * inv * w[c] + b[c];
    }
}

// GELU (tanh approximation, gelu_pytorch_tanh).
inline float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + std::tanh(0.7978845608028654f *
                                          (x + 0.044715f * x * x * x)));
}

void gelu_tanh_range(float* x, size_t i0, size_t i1) {
    for (size_t i = i0; i < i1; ++i) x[i] = gelu_tanh(x[i]);
}

// Bilinear-interpolate the [pos_grid x pos_grid] position embedding to a
// [gh x gw] patch grid; writes gh*gw*hidden floats (row-major per grid cell).
void interp_pos_embed(const std::vector<float>& pos, int pos_grid, int hidden,
                      int gh, int gw, std::vector<float>& out) {
    out.resize(static_cast<size_t>(gh) * gw * hidden);
    const float scale = static_cast<float>(pos_grid - 1);
    for (int gy = 0; gy < gh; ++gy) {
        double fy = (gh == 1) ? 0.0 : (scale * gy) / (gh - 1);
        int y0 = static_cast<int>(fy);
        int y1 = std::min(y0 + 1, pos_grid - 1);
        float wy = static_cast<float>(fy - y0);
        for (int gx = 0; gx < gw; ++gx) {
            double fx = (gw == 1) ? 0.0 : (scale * gx) / (gw - 1);
            int x0 = static_cast<int>(fx);
            int x1 = std::min(x0 + 1, pos_grid - 1);
            float wx = static_cast<float>(fx - x0);
            const float* p00 = pos.data() + (y0 * pos_grid + x0) * hidden;
            const float* p01 = pos.data() + (y0 * pos_grid + x1) * hidden;
            const float* p10 = pos.data() + (y1 * pos_grid + x0) * hidden;
            const float* p11 = pos.data() + (y1 * pos_grid + x1) * hidden;
            float* dst = out.data() + (gy * gw + gx) * hidden;
            for (int c = 0; c < hidden; ++c) {
                float top = p00[c] * (1.0f - wx) + p01[c] * wx;
                float bot = p10[c] * (1.0f - wx) + p11[c] * wx;
                dst[c] = top * (1.0f - wy) + bot * wy;
            }
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Weight loading
// ---------------------------------------------------------------------------
void VisionTower::load_from_model_dir(const std::string& model_dir) {
    // Architecture comes from the checkpoint, not from the compiled-in defaults.
    const std::filesystem::path cfg_path = std::filesystem::path(model_dir) / "config.json";
    if (std::filesystem::exists(cfg_path)) {
        std::ifstream f(cfg_path);
        if (f) {
            const auto j = nlohmann::json::parse(f);
            if (j.contains("vision_config") && j["vision_config"].is_object()) {
                const auto& v = j["vision_config"];
                auto geti = [&](const char* k, int& dst) {
                    if (v.contains(k) && v[k].is_number_integer()) dst = v[k].get<int>();
                };
                geti("depth", cfg_.depth);
                geti("hidden_size", cfg_.hidden_size);
                geti("num_heads", cfg_.num_heads);
                geti("intermediate_size", cfg_.intermediate_size);
                geti("out_hidden_size", cfg_.out_hidden_size);
                geti("patch_size", cfg_.patch_size);
                geti("spatial_merge_size", cfg_.spatial_merge_size);
                geti("temporal_patch_size", cfg_.temporal_patch_size);
                geti("in_channels", cfg_.in_channels);
                int npe = cfg_.pos_grid * cfg_.pos_grid;
                geti("num_position_embeddings", npe);
                cfg_.pos_grid = static_cast<int>(std::lround(std::sqrt(static_cast<double>(npe))));
                if (v.contains("rope_parameters") && v["rope_parameters"].is_object() &&
                    v["rope_parameters"].contains("rope_theta") && v["rope_parameters"]["rope_theta"].is_number()) {
                    cfg_.rope_theta = v["rope_parameters"]["rope_theta"].get<float>();
                }
            }
        }
    }
    if (cfg_.hidden_size % cfg_.num_heads != 0 || (cfg_.hidden_size / cfg_.num_heads) % 4 != 0)
        throw std::runtime_error("vision tower: head dim must be a multiple of 4 for axial RoPE");

    SafetensorsLoader loader;
    loader.open_directory(model_dir);

    auto load_f32 = [&](const std::string& name, size_t expect) -> std::vector<float> {
        if (!loader.has_tensor(name))
            throw std::runtime_error("vision tower: missing tensor " + name);
        const auto& info = loader.get_info(name);
        if (info.dtype != "BF16")
            throw std::runtime_error("vision tower: expected a BF16 tensor for '" + name +
                                     "', found " + info.dtype);
        std::vector<uint16_t> raw(expect);
        loader.copy_to_host(name, raw.data(), expect * sizeof(uint16_t));
        std::vector<float> f32(expect);
        bf16_to_f32(raw.data(), f32.data(), expect);
        return f32;
    };

    const int H = cfg_.hidden_size;
    const int I = cfg_.intermediate_size;
    const int P = cfg_.patch_size;
    const int TP = cfg_.temporal_patch_size;
    const int C = cfg_.in_channels;

    patch_embed_w_ = load_f32("model.visual.patch_embed.proj.weight",
                              H * C * TP * P * P);
    patch_embed_b_ = load_f32("model.visual.patch_embed.proj.bias", H);
    pos_embed_ = load_f32("model.visual.pos_embed.weight",
                          cfg_.pos_grid * cfg_.pos_grid * H);

    blocks_.resize(cfg_.depth);
    for (int l = 0; l < cfg_.depth; ++l) {
        auto& b = blocks_[l];
        const std::string p = "model.visual.blocks." + std::to_string(l) + ".";
        b.qkv_w   = transpose_f32(load_f32(p + "attn.qkv.weight",   3 * H * H), 3 * H, H);
        b.qkv_b   = load_f32(p + "attn.qkv.bias",     3 * H);
        b.proj_w  = transpose_f32(load_f32(p + "attn.proj.weight",  H * H), H, H);
        b.proj_b  = load_f32(p + "attn.proj.bias",    H);
        b.norm1_w = load_f32(p + "norm1.weight",      H);
        b.norm1_b = load_f32(p + "norm1.bias",        H);
        b.norm2_w = load_f32(p + "norm2.weight",      H);
        b.norm2_b = load_f32(p + "norm2.bias",        H);
        b.fc1_w   = transpose_f32(load_f32(p + "mlp.linear_fc1.weight", I * H), I, H);
        b.fc1_b   = load_f32(p + "mlp.linear_fc1.bias",   I);
        b.fc2_w   = transpose_f32(load_f32(p + "mlp.linear_fc2.weight", H * I), H, I);
        b.fc2_b   = load_f32(p + "mlp.linear_fc2.bias",   H);
    }

    const int M4 = 4 * H; // 2x2 spatial merge concat width
    merger_norm_w_ = load_f32("model.visual.merger.norm.weight", H);
    merger_norm_b_ = load_f32("model.visual.merger.norm.bias",   H);
    merger_fc1_w_  = transpose_f32(load_f32("model.visual.merger.linear_fc1.weight", M4 * M4), M4, M4);
    merger_fc1_b_  = load_f32("model.visual.merger.linear_fc1.bias",   M4);
    merger_fc2_w_  = transpose_f32(load_f32("model.visual.merger.linear_fc2.weight",
                              cfg_.out_hidden_size * M4),
                              cfg_.out_hidden_size, M4);
    merger_fc2_b_  = load_f32("model.visual.merger.linear_fc2.bias",
                              cfg_.out_hidden_size);

    loader.close();
    loaded_ = true;
}

// Bidirectional attention inside every temporal patch (frame pair): q, k, v are the
// [N][3H] rows of `qkv` (k already carries RoPE and is also given transposed as
// k_t[head][dim][token]), out is attn[N][H]. The (head, segment, 64-row block) items are
// dealt out over the team; every item does QK^T, its row softmax and PV on its own thread
// with a per-thread scratch block of scores, so no score row is ever shared between heads.
void attention_f32_team(const Team& tm, const float* qkv, const float* k_t, int N, int H, int nheads, int seg_len,
                        float inv_sqrt_hd, float* attn) {
    const int hd = H / nheads;
    const int segs = std::max(1, N / seg_len);
    const int per_seg = (seg_len + 63) / 64;
    const int items = nheads * segs * per_seg;
    std::vector<float> scratch(static_cast<size_t>(64) * seg_len);  // this thread's score rows
    for (int it = tm.tid; it < items; it += tm.nth) {
        const int h = it / (segs * per_seg);
        const int rem = it % (segs * per_seg);
        const int sb = (rem / per_seg) * seg_len;   // first token of the segment
        const int r0 = (rem % per_seg) * 64;         // first row inside the segment
        const int rows = std::min(64, seg_len - r0);
        float* srows = scratch.data();
        // scores[m, n] = q_m . k_n / sqrt(hd), for n in the whole segment
        linear_f32_part(qkv + static_cast<size_t>(sb + r0) * 3 * H + h * hd, rows,
                        k_t + static_cast<size_t>(h) * hd * N + sb, nullptr, hd, seg_len,
                        srows, 3 * H, N, seg_len, 0, (rows + 3) / 4);
        for (int m = 0; m < rows; ++m) {
            float* srow = srows + static_cast<size_t>(m) * seg_len;
            float mx = srow[0];
            for (int n = 1; n < seg_len; ++n) mx = std::max(mx, srow[n]);
            mx *= inv_sqrt_hd;
            double sum = 0.0;
            for (int n = 0; n < seg_len; ++n) {
                srow[n] = std::exp(srow[n] * inv_sqrt_hd - mx);
                sum += srow[n];
            }
            const float inv_sum = static_cast<float>(1.0 / sum);
            for (int n = 0; n < seg_len; ++n) srow[n] *= inv_sum;
        }
        // attn[sb + r0 + m][head] = sum_n p[m, n] * v_n   (v rows are strided in qkv)
        linear_f32_part(srows, rows, qkv + static_cast<size_t>(sb) * 3 * H + 2 * H + h * hd, nullptr, seg_len, hd,
                        attn + static_cast<size_t>(sb + r0) * H + h * hd, seg_len, 3 * H, H, 0, (rows + 3) / 4);
    }
}

// ---------------------------------------------------------------------------
// Forward: preprocessed frames -> merged visual embeddings
// ---------------------------------------------------------------------------
std::vector<float> VisionTower::embed(const PreprocessedClip& pp) const {
#ifdef _OPENMP
    const OmpThreadGuard vit_threads(vit_thread_count());
#endif
    // NEFON_VISION_DEBUG=1: one stderr line per embed with the team size actually used.
    const bool debug = std::getenv("NEFON_VISION_DEBUG") != nullptr;
    const auto t_embed0 = std::chrono::steady_clock::now();
    double t_qkv = 0.0, t_attn = 0.0, t_mlp = 0.0;  // per-phase totals for the debug line
    if (!loaded_)
        throw std::runtime_error("VisionTower::embed: weights not loaded");
    if (pp.pixels.empty())
        throw std::runtime_error("VisionTower::embed: empty preprocessed clip");

    const int H = cfg_.hidden_size;
    const int P = cfg_.patch_size;
    const int TP = cfg_.temporal_patch_size;
    const int C = cfg_.in_channels;
    const int gh = pp.height / P;   // patch grid rows per frame
    const int gw = pp.width / P;    // patch grid cols per frame
    const int T = pp.temporal_patches;
    const int N = T * gh * gw;      // total patches
    if (gh < 1 || gw < 1 || T < 1)
        throw std::runtime_error("VisionTower::embed: degenerate patch grid");

    // --- 1..4 run on ONE OpenMP team --------------------------------------------
    // The token axis is partitioned once, into the GEMM's 4-row blocks, and a thread keeps
    // the same rows through every phase, so x, normed, qkv and the MLP buffers are only ever
    // touched by their owner. What crosses threads is read-only (the weights) or covered by
    // an explicit team barrier: the transposed keys before attention, the attention output
    // after it, and the merger's LayerNorm before its 2x2 concat.
    const int nheads = cfg_.num_heads;
    const int hd = H / nheads; // 72
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(hd));
    // Axial 2D RoPE of the reference ViT (Qwen4MoeVisionRotaryEmbedding, rope_type
    // "axial"): head_dim // 4 frequencies per axis, the h coordinate rotated into the
    // first half of the head and the w coordinate into the second. Angles depend only
    // on a patch's grid cell, so they are computed once and reused by every block.
    const int hd_half = hd / 2;
    const int n_freq = hd_half / 2;
    const int seg_len = gh * gw;
    std::vector<float> inv_freq(n_freq);
    for (int i = 0; i < n_freq; ++i) {
        inv_freq[i] = std::pow(cfg_.rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(hd_half));
    }
    std::vector<float> rope_cos(static_cast<size_t>(N) * hd_half), rope_sin(static_cast<size_t>(N) * hd_half);
    for (int p = 0; p < N; ++p) {
        const int rem = p % seg_len;
        const int gy = rem / gw;
        const int gx = rem % gw;
        for (int d = 0; d < hd_half; ++d) {
            const float coord = static_cast<float>((d < n_freq) ? gy : gx);
            const float ang = coord * inv_freq[d % n_freq];
            rope_cos[static_cast<size_t>(p) * hd_half + d] = std::cos(ang);
            rope_sin[static_cast<size_t>(p) * hd_half + d] = std::sin(ang);
        }
    }
    // pos_embed: interpolate 48x48 -> gh x gw, added per patch below.
    std::vector<float> pos;
    interp_pos_embed(pos_embed_, cfg_.pos_grid, H, gh, gw, pos);

    const int I = cfg_.intermediate_size;
    const int merge = cfg_.spatial_merge_size;
    const int mgh = gh / merge;
    const int mgw = gw / merge;
    const int M4 = merge * merge * H; // 2x2 spatial merge concat width
    const int N_out = T * mgh * mgw;
    std::vector<float> x(static_cast<size_t>(N) * H);
    std::vector<float> normed(static_cast<size_t>(N) * H);
    std::vector<float> qkv(static_cast<size_t>(N) * 3 * H);
    std::vector<float> attn(static_cast<size_t>(N) * H);
    std::vector<float> k_t(static_cast<size_t>(nheads) * hd * N); // transposed keys
    std::vector<float> proj_out(static_cast<size_t>(N) * H);
    std::vector<float> mlp_mid(static_cast<size_t>(N) * I);
    std::vector<float> mlp_out(static_cast<size_t>(N) * H);
    std::vector<float> merged(static_cast<size_t>(N_out) * M4);
    std::vector<float> fc1_out(static_cast<size_t>(N_out) * M4);
    std::vector<float> out(static_cast<size_t>(N_out) * cfg_.out_hidden_size);
    int used = 1;
    double ms_team_start = 0.0;   // debug: time from entry to the start of the team region
    double waited_master = 0.0, waited_others_mean = 0.0, waited_others_max = 0.0;  // debug: barrier wait
    const auto t_team = std::chrono::steady_clock::now();

    const auto run = [&](const Team& tm) {
        if (tm.tid == 0) {
            used = tm.nth;
            ms_team_start = std::chrono::duration<double, std::milli>(t_team - t_embed0).count();
        }
        int mb0 = 0, mb1 = 0;
        tm.split((N + kRows - 1) / kRows, mb0, mb1); // this thread's 4-token blocks
        const int p0 = std::min(N, mb0 * kRows);
        const int p1 = std::min(N, mb1 * kRows);

        // --- 1. patch_embed: conv3d per spatial patch over the tp stacked frames.
        // Weight layout [H_out, C, TP, P, P]; input vector index
        // i = (c * TP + k) * P * P + py * P + px.
        const int conv_in = C * TP * P * P;
        for (int p = p0; p < p1; ++p) {
            const int t = p / (gh * gw);
            const int rem = p % (gh * gw);
            const int gy = rem / gw;
            const int gx = rem % gw;
            const size_t patch_base = static_cast<size_t>(t) * TP * pp.height * pp.width * 3;
            const float* wrow_base = patch_embed_w_.data();
            float* xrow = x.data() + static_cast<size_t>(p) * H;
            for (int o = 0; o < H; ++o) {
                const float* wrow = wrow_base + static_cast<size_t>(o) * conv_in;
                float acc = patch_embed_b_[o];
                for (int c = 0; c < C; ++c) {
                    for (int k = 0; k < TP; ++k) {
                        const float* fbase = pp.pixels.data() + patch_base +
                                             static_cast<size_t>(k) * pp.height * pp.width * 3;
                        for (int py = 0; py < P; ++py) {
                            for (int px = 0; px < P; ++px) {
                                float v = fbase[(gy * P + py) * pp.width * 3 +
                                                 (gx * P + px) * 3 + c];
                                acc += wrow[(c * TP + k) * P * P + py * P + px] * v;
                            }
                        }
                    }
                }
                xrow[o] = acc;
            }
        }

        // --- 2. pos_embed, same rows (owner-private, so no barrier is needed).
        for (int p = p0; p < p1; ++p) {
            float* xrow = x.data() + static_cast<size_t>(p) * H;
            const float* prow = pos.data() + static_cast<size_t>(p % seg_len) * H;
            for (int c = 0; c < H; ++c) xrow[c] += prow[c];
        }

        // --- 3. transformer blocks (pre-norm; axial-RoPE attention within each frame segment).
        for (int l = 0; l < cfg_.depth; ++l) {
            const auto t_l = std::chrono::steady_clock::now();
            const auto& b = blocks_[l];
            // Sublayer A: attention.
            layernorm_rows(x.data(), b.norm1_w.data(), b.norm1_b.data(), p0, p1, H, normed.data());
            const auto t_a = std::chrono::steady_clock::now();
            linear_f32_team(tm, normed.data(), N, b.qkv_w.data(), b.qkv_b.data(), H, 3 * H, qkv.data());
            // Axial RoPE on q and k (NEOX pairing d <-> d + hd_half). k is written out
            // transposed ([head][dim][token]) so that QK^T goes through the same
            // row-major GEMM as every other matmul.
            for (int m = p0; m < p1; ++m) {
                const float* c = rope_cos.data() + static_cast<size_t>(m) * hd_half;
                const float* s = rope_sin.data() + static_cast<size_t>(m) * hd_half;
                for (int h = 0; h < nheads; ++h) {
                    float* q = qkv.data() + static_cast<size_t>(m) * 3 * H + h * hd;
                    float* k = q + H;
                    float* kt = k_t.data() + static_cast<size_t>(h) * hd * N + m;
                    for (int d = 0; d < hd_half; ++d) {
                        const float q1 = q[d];
                        const float q2 = q[d + hd_half];
                        q[d] = q1 * c[d] - q2 * s[d];
                        q[d + hd_half] = q2 * c[d] + q1 * s[d];
                        const float k1 = k[d];
                        const float k2 = k[d + hd_half];
                        kt[static_cast<size_t>(d) * N] = k1 * c[d] - k2 * s[d];
                        kt[static_cast<size_t>(d + hd_half) * N] = k2 * c[d] + k1 * s[d];
                    }
                }
            }
            tm.sync(); // attention reads every token's keys
            const auto t_b = std::chrono::steady_clock::now();
            attention_f32_team(tm, qkv.data(), k_t.data(), N, H, nheads, seg_len, inv_sqrt_hd, attn.data());
            tm.sync(); // its output rows are not aligned with the owner's blocks
            const auto t_c = std::chrono::steady_clock::now();
            // proj + residual
            linear_f32_team(tm, attn.data(), N, b.proj_w.data(), b.proj_b.data(), H, H, proj_out.data());
            for (int p = p0; p < p1; ++p) {
                float* xr = x.data() + static_cast<size_t>(p) * H;
                const float* o = proj_out.data() + static_cast<size_t>(p) * H;
                for (int c = 0; c < H; ++c) xr[c] += o[c];
            }
            const auto t_d = std::chrono::steady_clock::now();
            // Sublayer B: MLP.
            layernorm_rows(x.data(), b.norm2_w.data(), b.norm2_b.data(), p0, p1, H, normed.data());
            linear_f32_team(tm, normed.data(), N, b.fc1_w.data(), b.fc1_b.data(), H, I, mlp_mid.data());
            for (int p = p0; p < p1; ++p)
                gelu_tanh_range(mlp_mid.data(), static_cast<size_t>(p) * I, static_cast<size_t>(p + 1) * I);
            // fc2 then residual
            linear_f32_team(tm, mlp_mid.data(), N, b.fc2_w.data(), b.fc2_b.data(), I, H, mlp_out.data());
            for (int p = p0; p < p1; ++p) {
                float* xr = x.data() + static_cast<size_t>(p) * H;
                const float* o = mlp_out.data() + static_cast<size_t>(p) * H;
                for (int c = 0; c < H; ++c) xr[c] += o[c];
            }
            const auto t_e = std::chrono::steady_clock::now();
            if (tm.tid == 0) {
                t_qkv += std::chrono::duration<double, std::milli>(t_a - t_l).count();
                t_attn += std::chrono::duration<double, std::milli>(t_c - t_b).count();
                t_mlp += std::chrono::duration<double, std::milli>(t_e - t_d).count();
            }
        }

        // --- 4. merger: LayerNorm -> 2x2 spatial concat -> fc1 -> GELU -> fc2.
        layernorm_rows(x.data(), merger_norm_w_.data(), merger_norm_b_.data(), p0, p1, H, normed.data());
        tm.sync(); // the concat gathers rows from other threads
        int ob0 = 0, ob1 = 0;
        tm.split((N_out + kRows - 1) / kRows, ob0, ob1);
        const int q0 = std::min(N_out, ob0 * kRows);
        const int q1 = std::min(N_out, ob1 * kRows);
        for (int q = q0; q < q1; ++q) {
            const int t = q / (mgh * mgw);
            const int rem = q % (mgh * mgw);
            const int my = rem / mgw;
            const int mx = rem % mgw;
            float* dst = merged.data() + static_cast<size_t>(q) * M4;
            for (int sy = 0; sy < merge; ++sy) {
                for (int sx = 0; sx < merge; ++sx) {
                    const int gy = my * merge + sy;
                    const int gx = mx * merge + sx;
                    const float* src = normed.data() + static_cast<size_t>(t * gh * gw + gy * gw + gx) * H;
                    std::memcpy(dst + (sy * merge + sx) * H, src, static_cast<size_t>(H) * sizeof(float));
                }
            }
        }
        linear_f32_team(tm, merged.data(), N_out, merger_fc1_w_.data(), merger_fc1_b_.data(), M4, M4, fc1_out.data());
        for (int q = q0; q < q1; ++q)
            gelu_exact_range(fc1_out.data(), static_cast<size_t>(q) * M4, static_cast<size_t>(q + 1) * M4); // nn.GELU()
        linear_f32_team(tm, fc1_out.data(), N_out, merger_fc2_w_.data(), merger_fc2_b_.data(),
                        M4, cfg_.out_hidden_size, out.data());
    };

#ifdef _OPENMP
    SpinBarrier barrier;
    std::vector<double> waited(debug ? static_cast<size_t>(omp_get_max_threads()) : 0, 0.0);
    #pragma omp parallel
    {
        Team tm;
        tm.tid = omp_get_thread_num();
        tm.nth = omp_get_num_threads();
        tm.barrier = &barrier;
        tm.waited_ms = debug ? &waited[static_cast<size_t>(tm.tid)] : nullptr;
        run(tm);
    }
    if (debug) {
        double others_sum = 0.0, others_max = 0.0;
        for (size_t t = 1; t < waited.size() && t < static_cast<size_t>(used); ++t) {
            others_sum += waited[t];
            others_max = std::max(others_max, waited[t]);
        }
        waited_master = waited.empty() ? 0.0 : waited[0];
        waited_others_mean = used > 1 ? others_sum / (used - 1) : 0.0;
        waited_others_max = others_max;
    }
#else
    {
        const Team tm;
        run(tm);
    }
#endif

    if (debug) {
        std::fprintf(stderr, "[Vision] embed: %d patches, %d threads, %.0f ms "
                     "(setup before the team %.0f, norm+qkv+rope %.0f, attention %.0f, proj+mlp %.0f; "
                     "barrier wait master %.0f, others mean %.0f / max %.0f)\n", N, used,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_embed0).count(),
                     ms_team_start, t_qkv, t_attn, t_mlp, waited_master, waited_others_mean, waited_others_max);
    }
    return out;
}

} // namespace hf