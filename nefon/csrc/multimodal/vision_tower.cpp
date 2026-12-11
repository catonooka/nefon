#include "vision_tower.hpp"

#include <cmath>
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

void gelu_exact_inplace(float* x, size_t n) {
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) x[i] = gelu_exact(x[i]);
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
constexpr int kKt = 256;
constexpr int kNt = 512;

void linear_f32(const float* A, int M, const float* B, const float* bias, int K, int N, float* out,
                int lda = 0, int ldb = 0, int ldc = 0) {
    if (M <= 0 || N <= 0) return;
    if (lda <= 0) lda = K;
    if (ldb <= 0) ldb = N;
    if (ldc <= 0) ldc = N;
    if (K == 0) {
        #pragma omp parallel for schedule(static)
        for (int m = 0; m < M; ++m) {
            float* o = out + static_cast<size_t>(m) * ldc;
            if (bias) std::memcpy(o, bias, static_cast<size_t>(N) * sizeof(float));
            else std::fill(o, o + N, 0.0f);
        }
        return;
    }
    // The first k-panel initialises the output (bias, or zero) itself.
    const int blocks = (M + 3) / 4;
    for (int kt = 0; kt < K; kt += kKt) {
        const int ke = std::min(kt + kKt, K);
        for (int nt = 0; nt < N; nt += kNt) {
            const int ne = std::min(nt + kNt, N);
            #pragma omp parallel for schedule(static)
            for (int mb = 0; mb < blocks; ++mb) {
                const int m0 = mb * 4;
                const int rows = std::min(4, M - m0);
                const float* a0 = A + static_cast<size_t>(m0) * lda;
                float* o0 = out + static_cast<size_t>(m0) * ldc;
                const bool init = (kt == 0);
                if (rows == 4) {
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

// Per-row affine LayerNorm: (x - mean) / sqrt(var + eps) * w + b.
void layernorm_f32(const float* x, const float* w, const float* b,
                   int rows, int cols, float* out) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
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

void gelu_inplace(float* x, size_t n) {
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) x[i] = gelu_tanh(x[i]);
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

// ---------------------------------------------------------------------------
// Forward: preprocessed frames -> merged visual embeddings
// ---------------------------------------------------------------------------
std::vector<float> VisionTower::embed(const PreprocessedClip& pp) const {
#ifdef _OPENMP
    const OmpThreadGuard vit_threads(vit_thread_count());
#else
    const OmpThreadGuard vit_threads(0);
#endif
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

    // --- 1. patch_embed: conv3d per spatial patch over the tp stacked frames.
    // Weight layout [H_out, C, TP, P, P]; input vector index
    // i = (c * TP + k) * P * P + py * P + px.
    std::vector<float> x(static_cast<size_t>(N) * H);
    const int conv_in = C * TP * P * P;
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < N; ++p) {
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

    // --- 2. pos_embed: interpolate 48x48 -> gh x gw, add per patch.
    std::vector<float> pos;
    interp_pos_embed(pos_embed_, cfg_.pos_grid, H, gh, gw, pos);
    for (int t = 0; t < T; ++t) {
        for (int gy = 0; gy < gh; ++gy) {
            for (int gx = 0; gx < gw; ++gx) {
                float* xrow = x.data() + (t * gh * gw + gy * gw + gx) * H;
                const float* prow = pos.data() + (gy * gw + gx) * H;
                for (int c = 0; c < H; ++c) xrow[c] += prow[c];
            }
        }
    }

    // --- 3. transformer blocks (pre-norm; axial-RoPE attention within each frame segment).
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
    std::vector<float> normed(static_cast<size_t>(N) * H);
    std::vector<float> qkv(static_cast<size_t>(N) * 3 * H);
    std::vector<float> attn(static_cast<size_t>(N) * H);
    std::vector<float> scores; // [token][segment], reused across heads
    std::vector<float> k_t(static_cast<size_t>(nheads) * hd * N); // transposed keys
    std::vector<float> proj_out(static_cast<size_t>(N) * H);
    std::vector<float> mlp_mid(static_cast<size_t>(N) * cfg_.intermediate_size);
    std::vector<float> mlp_out(static_cast<size_t>(N) * H);

    for (int l = 0; l < cfg_.depth; ++l) {
        const auto& b = blocks_[l];
        // Sublayer A: attention.
        layernorm_f32(x.data(), b.norm1_w.data(), b.norm1_b.data(), N, H, normed.data());
        linear_f32(normed.data(), N, b.qkv_w.data(), b.qkv_b.data(), H, 3 * H, qkv.data());
        // Axial RoPE on q and k (NEOX pairing d <-> d + hd_half). k is written out
        // transposed ([head][dim][token]) so that QK^T goes through the same
        // row-major GEMM as every other matmul.
        #pragma omp parallel for schedule(static)
        for (int m = 0; m < N; ++m) {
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
        // Each temporal patch (frame pair) is its own bidirectional attention segment.
        // scores[m, n] = q_m . k_n / sqrt(hd) for n in m's segment.
        scores.resize(static_cast<size_t>(N) * static_cast<size_t>(seg_len));
        for (int h = 0; h < nheads; ++h) {
            for (int sb = 0; sb < N; sb += seg_len) {
                const int L = std::min(seg_len, N - sb);
                linear_f32(qkv.data() + static_cast<size_t>(sb) * 3 * H + h * hd, L,
                           k_t.data() + static_cast<size_t>(h) * hd * N + sb, nullptr, hd, L,
                           scores.data() + static_cast<size_t>(sb) * seg_len, 3 * H, N, seg_len);
                #pragma omp parallel for schedule(static)
                for (int m = 0; m < L; ++m) {
                    float* srow = scores.data() + static_cast<size_t>(sb + m) * seg_len;
                    float mx = srow[0];
                    for (int n = 1; n < L; ++n) mx = std::max(mx, srow[n]);
                    mx *= inv_sqrt_hd;
                    double sum = 0.0;
                    for (int n = 0; n < L; ++n) {
                        srow[n] = std::exp(srow[n] * inv_sqrt_hd - mx);
                        sum += srow[n];
                    }
                    const float inv_sum = static_cast<float>(1.0 / sum);
                    for (int n = 0; n < L; ++n) srow[n] *= inv_sum;
                }
                // attn[sb + m][head] = sum_n p[m, n] * v_n   (v rows are strided in qkv)
                linear_f32(scores.data() + static_cast<size_t>(sb) * seg_len, L,
                           qkv.data() + static_cast<size_t>(sb) * 3 * H + 2 * H + h * hd, nullptr, L, hd,
                           attn.data() + static_cast<size_t>(sb) * H + h * hd, seg_len, 3 * H, H);
            }
        }
        // proj + residual
        linear_f32(attn.data(), N, b.proj_w.data(), b.proj_b.data(), H, H, proj_out.data());
        for (size_t i = 0; i < x.size(); ++i) x[i] += proj_out[i];
        // Sublayer B: MLP.
        layernorm_f32(x.data(), b.norm2_w.data(), b.norm2_b.data(), N, H, normed.data());
        linear_f32(normed.data(), N, b.fc1_w.data(), b.fc1_b.data(),
                   H, cfg_.intermediate_size, mlp_mid.data());
        gelu_inplace(mlp_mid.data(), static_cast<size_t>(N) * cfg_.intermediate_size);
        // fc2 then residual
        linear_f32(mlp_mid.data(), N, b.fc2_w.data(), b.fc2_b.data(), cfg_.intermediate_size,
                   H, mlp_out.data());
        for (size_t i = 0; i < x.size(); ++i) x[i] += mlp_out[i];
    }

    // --- 4. merger: LayerNorm -> 2x2 spatial concat -> fc1 -> GELU -> fc2.
    layernorm_f32(x.data(), merger_norm_w_.data(), merger_norm_b_.data(), N, H, normed.data());
    const int mgh = gh / cfg_.spatial_merge_size;
    const int mgw = gw / cfg_.spatial_merge_size;
    const int M4 = 4 * H;
    const int N_out = T * mgh * mgw;
    std::vector<float> merged(static_cast<size_t>(N_out) * M4);
    for (int t = 0; t < T; ++t) {
        for (int my = 0; my < mgh; ++my) {
            for (int mx = 0; mx < mgw; ++mx) {
                float* dst = merged.data() + (t * mgh * mgw + my * mgw + mx) * M4;
                for (int sy = 0; sy < cfg_.spatial_merge_size; ++sy) {
                    for (int sx = 0; sx < cfg_.spatial_merge_size; ++sx) {
                        const int gy = my * cfg_.spatial_merge_size + sy;
                        const int gx = mx * cfg_.spatial_merge_size + sx;
                        const float* src = normed.data() + (t * gh * gw + gy * gw + gx) * H;
                        std::memcpy(dst + (sy * cfg_.spatial_merge_size + sx) * H, src,
                                    H * sizeof(float));
                    }
                }
            }
        }
    }
    std::vector<float> fc1_out(static_cast<size_t>(N_out) * M4);
    linear_f32(merged.data(), N_out, merger_fc1_w_.data(), merger_fc1_b_.data(),
               M4, M4, fc1_out.data());
    gelu_exact_inplace(fc1_out.data(), static_cast<size_t>(N_out) * M4); // nn.GELU() in the merger
    std::vector<float> out(static_cast<size_t>(N_out) * cfg_.out_hidden_size);
    linear_f32(fc1_out.data(), N_out, merger_fc2_w_.data(), merger_fc2_b_.data(),
               M4, cfg_.out_hidden_size, out.data());
    return out;
}

} // namespace hf