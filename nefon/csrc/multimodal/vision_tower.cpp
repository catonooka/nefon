#include "vision_tower.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>

#include "safetensors_loader.hpp"

namespace hf {

namespace {

constexpr float kLnEps = 1e-6f;

// BF16 (big-endian upper half of FP32) -> FP32, element-wise.
void bf16_to_f32(const uint16_t* src, float* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = static_cast<uint32_t>(src[i]) << 16;
        float f;
        std::memcpy(&f, &u, sizeof(f));
        dst[i] = f;
    }
}

// out[m, n] = bias[n] + dot(A[m, :], B[n, :])  (A: [M,K], B: [N,K] row-major)
// Parallel over output rows (OpenMP).
void linear_f32(const float* A, int M, const float* B, const float* bias,
                int N, int K, float* out) {
    #pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        const float* arow = A + static_cast<size_t>(m) * K;
        float* orow = out + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const float* brow = B + static_cast<size_t>(n) * K;
            float acc = bias ? bias[n] : 0.0f;
            for (int k = 0; k < K; ++k) acc += arow[k] * brow[k];
            orow[n] = acc;
        }
    }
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
    SafetensorsLoader loader;
    loader.open_directory(model_dir);

    auto load_f32 = [&](const std::string& name, size_t expect) -> std::vector<float> {
        if (!loader.has_tensor(name))
            throw std::runtime_error("vision tower: missing tensor " + name);
        const auto& info = loader.get_info(name);
        std::vector<uint16_t> raw(expect);
        loader.copy_to_host(name, raw.data(), expect * sizeof(uint16_t));
        std::vector<float> f32(expect);
        bf16_to_f32(raw.data(), f32.data(), expect);
        (void)info;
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
        b.qkv_w   = load_f32(p + "attn.qkv.weight",   3 * H * H);
        b.qkv_b   = load_f32(p + "attn.qkv.bias",     3 * H);
        b.proj_w  = load_f32(p + "attn.proj.weight",  H * H);
        b.proj_b  = load_f32(p + "attn.proj.bias",    H);
        b.norm1_w = load_f32(p + "norm1.weight",      H);
        b.norm1_b = load_f32(p + "norm1.bias",        H);
        b.norm2_w = load_f32(p + "norm2.weight",      H);
        b.norm2_b = load_f32(p + "norm2.bias",        H);
        b.fc1_w   = load_f32(p + "mlp.linear_fc1.weight", I * H);
        b.fc1_b   = load_f32(p + "mlp.linear_fc1.bias",   I);
        b.fc2_w   = load_f32(p + "mlp.linear_fc2.weight", H * I);
        b.fc2_b   = load_f32(p + "mlp.linear_fc2.bias",   H);
    }

    const int M4 = 4 * H; // 2x2 spatial merge concat width
    merger_norm_w_ = load_f32("model.visual.merger.norm.weight", H);
    merger_norm_b_ = load_f32("model.visual.merger.norm.bias",   H);
    merger_fc1_w_  = load_f32("model.visual.merger.linear_fc1.weight", M4 * M4);
    merger_fc1_b_  = load_f32("model.visual.merger.linear_fc1.bias",   M4);
    merger_fc2_w_  = load_f32("model.visual.merger.linear_fc2.weight",
                              cfg_.out_hidden_size * M4);
    merger_fc2_b_  = load_f32("model.visual.merger.linear_fc2.bias",
                              cfg_.out_hidden_size);

    loader.close();
    loaded_ = true;
}

// ---------------------------------------------------------------------------
// Forward: preprocessed frames -> merged visual embeddings
// ---------------------------------------------------------------------------
std::vector<float> VisionTower::embed(const PreprocessedClip& pp) const {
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

    // --- 3. transformer blocks (pre-norm, full bidirectional attention).
    const int nheads = cfg_.num_heads;
    const int hd = H / nheads; // 72
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<float> normed(static_cast<size_t>(N) * H);
    std::vector<float> qkv(static_cast<size_t>(N) * 3 * H);
    std::vector<float> attn(static_cast<size_t>(N) * H);
    std::vector<float> scores; // reused across heads
    std::vector<float> proj_out(static_cast<size_t>(N) * H);
    std::vector<float> mlp_mid(static_cast<size_t>(N) * cfg_.intermediate_size);
    std::vector<float> mlp_out(static_cast<size_t>(N) * H);

    for (int l = 0; l < cfg_.depth; ++l) {
        const auto& b = blocks_[l];
        // Sublayer A: attention.
        layernorm_f32(x.data(), b.norm1_w.data(), b.norm1_b.data(), N, H, normed.data());
        linear_f32(normed.data(), N, b.qkv_w.data(), b.qkv_b.data(), 3 * H, H, qkv.data());
        scores.resize(static_cast<size_t>(N) * N);
        for (int h = 0; h < nheads; ++h) {
            // scores[m, n] = dot(q_m^h, k_n^h) / sqrt(hd)
            #pragma omp parallel for schedule(static)
            for (int m = 0; m < N; ++m) {
                const float* q = qkv.data() + m * 3 * H + h * hd;
                float* srow = scores.data() + static_cast<size_t>(m) * N;
                for (int n = 0; n < N; ++n) {
                    const float* k = qkv.data() + n * 3 * H + H + h * hd;
                    float acc = 0.0f;
                    for (int d = 0; d < hd; ++d) acc += q[d] * k[d];
                    srow[n] = acc * inv_sqrt_hd;
                }
                // softmax over n
                float mx = srow[0];
                for (int n = 1; n < N; ++n) mx = std::max(mx, srow[n]);
                double sum = 0.0;
                for (int n = 0; n < N; ++n) {
                    srow[n] = std::exp(srow[n] - mx);
                    sum += srow[n];
                }
                float inv_sum = static_cast<float>(1.0 / sum);
                for (int n = 0; n < N; ++n) srow[n] *= inv_sum;
                // attn[m] += sum_n p[m,n] * v_n^h  (into head slice)
                float* arow = attn.data() + static_cast<size_t>(m) * H + h * hd;
                for (int d = 0; d < hd; ++d) arow[d] = 0.0f;
                for (int n = 0; n < N; ++n) {
                    const float* v = qkv.data() + n * 3 * H + 2 * H + h * hd;
                    float p = srow[n];
                    for (int d = 0; d < hd; ++d) arow[d] += p * v[d];
                }
            }
        }
        // proj + residual
        linear_f32(attn.data(), N, b.proj_w.data(), b.proj_b.data(), H, H, proj_out.data());
        for (size_t i = 0; i < x.size(); ++i) x[i] += proj_out[i];
        // Sublayer B: MLP.
        layernorm_f32(x.data(), b.norm2_w.data(), b.norm2_b.data(), N, H, normed.data());
        linear_f32(normed.data(), N, b.fc1_w.data(), b.fc1_b.data(),
                   cfg_.intermediate_size, H, mlp_mid.data());
        gelu_inplace(mlp_mid.data(), static_cast<size_t>(N) * cfg_.intermediate_size);
        // fc2 then residual
        linear_f32(mlp_mid.data(), N, b.fc2_w.data(), b.fc2_b.data(), H,
                   cfg_.intermediate_size, mlp_out.data());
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
    gelu_inplace(fc1_out.data(), static_cast<size_t>(N_out) * M4);
    std::vector<float> out(static_cast<size_t>(N_out) * cfg_.out_hidden_size);
    linear_f32(fc1_out.data(), N_out, merger_fc2_w_.data(), merger_fc2_b_.data(),
               cfg_.out_hidden_size, M4, out.data());
    return out;
}

} // namespace hf