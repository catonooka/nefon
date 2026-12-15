#include "inkling2_kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        g_fail++;
    } else {
        std::printf("[PASS] %s\n", msg);
    }
}

void chk(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[CUDA/HIP ERR] %s: %d\n", what, int(err));
        g_fail++;
    }
}

__nv_bfloat16 to_bf16(float f) { return __float2bfloat16(f); }
float from_bf16(__nv_bfloat16 b) { return __bfloat162float(b); }

} // namespace

int main() {
    using namespace hf::inkling2;

    // 1. RMSNorm + Unweighted RMSNorm
    {
        const int T = 3, H = 256;
        std::vector<__nv_bfloat16> h_x(T * H), h_w(H), h_out(T * H);
        for (int i = 0; i < T * H; ++i) h_x[i] = to_bf16(std::sin(0.13f * i) * 2.5f);
        for (int i = 0; i < H; ++i) h_w[i] = to_bf16(0.5f + 0.01f * (i % 37));

        __nv_bfloat16 *d_x, *d_w, *d_out;
        chk(cudaMalloc(&d_x, T * H * 2), "malloc");
        chk(cudaMalloc(&d_w, H * 2), "malloc");
        chk(cudaMalloc(&d_out, T * H * 2), "malloc");
        chk(cudaMemcpy(d_x, h_x.data(), T * H * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_w, h_w.data(), H * 2, cudaMemcpyHostToDevice), "h2d");

        launch_rmsnorm_bf16(d_x, d_w, d_out, T, H, 1e-6f, nullptr);
        chk(cudaMemcpy(h_out.data(), d_out, T * H * 2, cudaMemcpyDeviceToHost), "d2h");

        float max_err = 0.0f;
        for (int t = 0; t < T; ++t) {
            float sq = 0.0f;
            for (int i = 0; i < H; ++i) {
                float v = from_bf16(h_x[t * H + i]);
                sq += v * v;
            }
            float inv = 1.0f / std::sqrt(sq / H + 1e-6f);
            for (int i = 0; i < H; ++i) {
                float ref = from_bf16(h_x[t * H + i]) * inv * from_bf16(h_w[i]);
                max_err = std::max(max_err, std::fabs(from_bf16(h_out[t * H + i]) - ref));
            }
        }
        check(max_err < 2e-2f, "RMSNorm BF16 matches FP32 reference");

        launch_unweighted_rmsnorm_bf16(d_x, d_out, T, H, 1e-6f, nullptr);
        chk(cudaMemcpy(h_out.data(), d_out, T * H * 2, cudaMemcpyDeviceToHost), "d2h");
        max_err = 0.0f;
        for (int t = 0; t < T; ++t) {
            float sq = 0.0f;
            for (int i = 0; i < H; ++i) {
                float v = from_bf16(h_x[t * H + i]);
                sq += v * v;
            }
            float inv = 1.0f / std::sqrt(sq / H + 1e-6f);
            for (int i = 0; i < H; ++i) {
                float ref = from_bf16(h_x[t * H + i]) * inv;
                max_err = std::max(max_err, std::fabs(from_bf16(h_out[t * H + i]) - ref));
            }
        }
        check(max_err < 2e-2f, "Unweighted RMSNorm BF16 matches FP32 reference");

        chk(cudaFree(d_x), "free");
        chk(cudaFree(d_w), "free");
        chk(cudaFree(d_out), "free");
    }

    // 2. LogScaledL2Clip (at pos = 16384 > n_floor = 8192)
    {
        const int T = 2, H = 4, D = 128;
        const float thresh = 22.627416997969522f;
        const float alpha = 0.1f, n_floor = 8192.0f;
        const int start_pos = 16384;
        std::vector<__nv_bfloat16> h_x(T * H * D), h_s(H * D), h_out(T * H * D);
        for (int i = 0; i < T * H * D; ++i) h_x[i] = to_bf16(3.0f * std::cos(0.17f * i));
        for (int i = 0; i < H * D; ++i) h_s[i] = to_bf16(1.2f + 0.05f * (i % 7));

        __nv_bfloat16 *d_x, *d_s, *d_out;
        chk(cudaMalloc(&d_x, T * H * D * 2), "malloc");
        chk(cudaMalloc(&d_s, H * D * 2), "malloc");
        chk(cudaMalloc(&d_out, T * H * D * 2), "malloc");
        chk(cudaMemcpy(d_x, h_x.data(), T * H * D * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_s, h_s.data(), H * D * 2, cudaMemcpyHostToDevice), "h2d");

        launch_l2_clip_bf16(d_x, d_s, d_out, T, H, D, thresh, true, start_pos, alpha, n_floor, nullptr);
        chk(cudaMemcpy(h_out.data(), d_out, T * H * D * 2, cudaMemcpyDeviceToHost), "d2h");

        float max_err = 0.0f;
        for (int t = 0; t < T; ++t) {
            float tau = 1.0f + alpha * std::log(std::max(float(start_pos + t + 1) / n_floor, 1.0f));
            for (int h = 0; h < H; ++h) {
                float sq = 0.0f;
                for (int d = 0; d < D; ++d) {
                    float v = from_bf16(h_x[(t * H + h) * D + d]) * from_bf16(h_s[h * D + d]);
                    sq += v * v;
                }
                float cf = std::min(thresh / (std::sqrt(sq) + 1e-6f), 1.0f);
                for (int d = 0; d < D; ++d) {
                    float v = from_bf16(h_x[(t * H + h) * D + d]) * from_bf16(h_s[h * D + d]);
                    float ref = from_bf16(to_bf16(v * cf)) * tau;
                    max_err = std::max(max_err, std::fabs(from_bf16(h_out[(t * H + h) * D + d]) - ref));
                }
            }
        }
        check(max_err < 3e-2f, "LogScaledL2Clip matches PyTorch reference");

        chk(cudaFree(d_x), "free");
        chk(cudaFree(d_s), "free");
        chk(cudaFree(d_out), "free");
    }

    // 3. Static Short Convolution (prefill T=5 + decode T=1)
    {
        const int T_all = 6, C = 128;
        std::vector<__nv_bfloat16> h_x(T_all * C), h_out(T_all * C);
        std::vector<float> h_w(C * 4);
        for (int i = 0; i < T_all * C; ++i) h_x[i] = to_bf16(std::sin(0.21f * i));
        for (int i = 0; i < C * 4; ++i) h_w[i] = 0.25f * std::cos(0.31f * i);

        __nv_bfloat16 *d_x, *d_out;
        float *d_w, *d_state;
        chk(cudaMalloc(&d_x, T_all * C * 2), "malloc");
        chk(cudaMalloc(&d_out, T_all * C * 2), "malloc");
        chk(cudaMalloc(&d_w, C * 4 * sizeof(float)), "malloc");
        chk(cudaMalloc(&d_state, C * 3 * sizeof(float)), "malloc");
        chk(cudaMemset(d_state, 0, C * 3 * sizeof(float)), "memset");
        chk(cudaMemcpy(d_x, h_x.data(), T_all * C * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_w, h_w.data(), C * 4 * sizeof(float), cudaMemcpyHostToDevice), "h2d");

        // Prefill 5 tokens, then decode 1 token
        launch_sconv_static_bf16(d_x, d_w, d_state, d_out, 5, C, nullptr);
        launch_sconv_static_bf16(d_x + 5 * C, d_w, d_state, d_out + 5 * C, 1, C, nullptr);
        chk(cudaMemcpy(h_out.data(), d_out, T_all * C * 2, cudaMemcpyDeviceToHost), "d2h");

        float max_err = 0.0f;
        for (int t = 0; t < T_all; ++t) {
            for (int c = 0; c < C; ++c) {
                float cur = from_bf16(h_x[t * C + c]);
                float acc = 0.0f;
                for (int k = 0; k < 4; ++k) {
                    int lag = 3 - k;
                    float xval = (t - lag >= 0) ? from_bf16(h_x[(t - lag) * C + c]) : 0.0f;
                    acc += h_w[c * 4 + k] * xval;
                }
                float ref = (acc + cur) / std::sqrt(5.0f);
                max_err = std::max(max_err, std::fabs(from_bf16(h_out[t * C + c]) - ref));
            }
        }
        check(max_err < 1.5e-2f, "Static ShortConv prefill+decode matches PyTorch reference");

        chk(cudaFree(d_x), "free");
        chk(cudaFree(d_out), "free");
        chk(cudaFree(d_w), "free");
        chk(cudaFree(d_state), "free");
    }

    // 4. Dynamic Short Convolution (prefill T=4 + decode T=1)
    {
        const int T_all = 5, H = 4, D = 32, C = H * D;
        std::vector<__nv_bfloat16> h_x(T_all * C), h_dyn(T_all * H * 4), h_out(T_all * C);
        std::vector<float> h_sw(4 * C);
        for (int i = 0; i < T_all * C; ++i) h_x[i] = to_bf16(std::sin(0.19f * i));
        for (int i = 0; i < 4 * C; ++i) h_sw[i] = 0.2f * std::sin(0.11f * i);
        for (int i = 0; i < T_all * H * 4; ++i) h_dyn[i] = to_bf16(0.3f * std::cos(0.27f * i));

        __nv_bfloat16 *d_x, *d_dyn, *d_out;
        float *d_sw, *d_state;
        chk(cudaMalloc(&d_x, T_all * C * 2), "malloc");
        chk(cudaMalloc(&d_dyn, T_all * H * 4 * 2), "malloc");
        chk(cudaMalloc(&d_out, T_all * C * 2), "malloc");
        chk(cudaMalloc(&d_sw, 4 * C * sizeof(float)), "malloc");
        chk(cudaMalloc(&d_state, C * 3 * sizeof(float)), "malloc");
        chk(cudaMemset(d_state, 0, C * 3 * sizeof(float)), "memset");
        chk(cudaMemcpy(d_x, h_x.data(), T_all * C * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_dyn, h_dyn.data(), T_all * H * 4 * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_sw, h_sw.data(), 4 * C * sizeof(float), cudaMemcpyHostToDevice), "h2d");

        launch_sconv_dynamic_bf16(d_x, d_sw, d_dyn, d_state, d_out, 4, H, D, nullptr);
        launch_sconv_dynamic_bf16(d_x + 4 * C, d_sw, d_dyn + 4 * H * 4, d_state, d_out + 4 * C, 1, H, D, nullptr);
        chk(cudaMemcpy(h_out.data(), d_out, T_all * C * 2, cudaMemcpyDeviceToHost), "d2h");

        float max_err = 0.0f;
        for (int t = 0; t < T_all; ++t) {
            for (int c = 0; c < C; ++c) {
                int h = c / D;
                float cur = from_bf16(h_x[t * C + c]);
                float acc = 0.0f;
                for (int lag = 0; lag < 4; ++lag) {
                    float xval = (t - lag >= 0) ? from_bf16(h_x[(t - lag) * C + c]) : 0.0f;
                    float w = h_sw[lag * C + c] + from_bf16(h_dyn[(t * H + h) * 4 + lag]);
                    acc += w * xval;
                }
                float ref = (acc + cur) / 3.0f;
                max_err = std::max(max_err, std::fabs(from_bf16(h_out[t * C + c]) - ref));
            }
        }
        check(max_err < 1.5e-2f, "Dynamic ShortConv prefill+decode matches PyTorch reference");

        chk(cudaFree(d_x), "free");
        chk(cudaFree(d_dyn), "free");
        chk(cudaFree(d_out), "free");
        chk(cudaFree(d_sw), "free");
        chk(cudaFree(d_state), "free");
    }

    // 5. Block Attention Residual (B=3, Q=3, T=2, H=256)
    {
        const int B = 3, Q = 3, T = 2, H = 256;
        std::vector<float> h_blk(B * T * H), h_part(T * H), h_q(Q * H), h_out(Q * T * H);
        for (int i = 0; i < B * T * H; ++i) h_blk[i] = std::sin(0.07f * i) * 1.5f;
        for (int i = 0; i < T * H; ++i) h_part[i] = std::cos(0.13f * i) * 2.0f;
        for (int i = 0; i < Q * H; ++i) h_q[i] = std::sin(0.29f * i) * 0.5f;

        float *d_blk, *d_part, *d_q, *d_out;
        chk(cudaMalloc(&d_blk, h_blk.size() * 4), "malloc");
        chk(cudaMalloc(&d_part, h_part.size() * 4), "malloc");
        chk(cudaMalloc(&d_q, h_q.size() * 4), "malloc");
        chk(cudaMalloc(&d_out, h_out.size() * 4), "malloc");
        chk(cudaMemcpy(d_blk, h_blk.data(), h_blk.size() * 4, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_part, h_part.data(), h_part.size() * 4, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "h2d");

        launch_block_attn_res_f32(d_blk, d_part, d_q, d_out, B, T, H, Q, 1e-6f, nullptr);
        chk(cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost), "d2h");

        float max_err = 0.0f;
        for (int t = 0; t < T; ++t) {
            std::vector<std::vector<float>> normed(B + 1, std::vector<float>(H));
            for (int s = 0; s < B + 1; ++s) {
                const float* src = (s < B) ? &h_blk[(s * T + t) * H] : &h_part[t * H];
                float sq = 0.0f;
                for (int i = 0; i < H; ++i) sq += src[i] * src[i];
                float inv = 1.0f / std::sqrt(sq / H + 1e-6f);
                for (int i = 0; i < H; ++i) normed[s][i] = src[i] * inv;
            }
            for (int q = 0; q < Q; ++q) {
                std::vector<float> logits(B + 1);
                float mx = -1e30f;
                for (int s = 0; s < B + 1; ++s) {
                    float dot = 0.0f;
                    for (int i = 0; i < H; ++i) dot += h_q[q * H + i] * normed[s][i];
                    logits[s] = dot / std::sqrt(float(H));
                    mx = std::max(mx, logits[s]);
                }
                float denom = 0.0f;
                for (int s = 0; s < B + 1; ++s) { logits[s] = std::exp(logits[s] - mx); denom += logits[s]; }
                for (int i = 0; i < H; ++i) {
                    float ref = 0.0f;
                    for (int s = 0; s < B + 1; ++s) ref += (logits[s] / denom) * normed[s][i];
                    max_err = std::max(max_err, std::fabs(h_out[(q * T + t) * H + i] - ref));
                }
            }
        }
        check(max_err < 1e-5f, "BlockAttentionResidual (B=3, Q=3) matches FP32 reference");

        chk(cudaFree(d_blk), "free");
        chk(cudaFree(d_part), "free");
        chk(cudaFree(d_q), "free");
        chk(cudaFree(d_out), "free");
    }

    // 6. Top-K Router (128 experts, top-8, bias + route_scale=8.0)
    {
        const int T = 2, E = 128, K = 8;
        std::vector<float> h_logits(T * E), h_bias(E), h_w(T * K);
        std::vector<int32_t> h_idx(T * K);
        for (int i = 0; i < T * E; ++i) h_logits[i] = std::sin(0.37f * i) * 3.0f;
        for (int e = 0; e < E; ++e) h_bias[e] = 0.1f * std::cos(0.53f * e);

        float *d_logits, *d_bias, *d_w;
        int32_t *d_idx;
        chk(cudaMalloc(&d_logits, h_logits.size() * 4), "malloc");
        chk(cudaMalloc(&d_bias, h_bias.size() * 4), "malloc");
        chk(cudaMalloc(&d_w, h_w.size() * 4), "malloc");
        chk(cudaMalloc(&d_idx, h_idx.size() * 4), "malloc");
        chk(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * 4, cudaMemcpyHostToDevice), "h2d");

        launch_router_topk_f32(d_logits, d_bias, d_idx, d_w, T, E, K, 8.0f, nullptr);
        chk(cudaMemcpy(h_idx.data(), d_idx, h_idx.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        chk(cudaMemcpy(h_w.data(), d_w, h_w.size() * 4, cudaMemcpyDeviceToHost), "d2h");

        bool ok = true;
        for (int t = 0; t < T; ++t) {
            std::vector<std::pair<float, int>> sc(E);
            std::vector<float> raw_sc(E);
            for (int e = 0; e < E; ++e) {
                raw_sc[e] = 1.0f / (1.0f + std::exp(-h_logits[t * E + e]));
                sc[e] = {raw_sc[e] + h_bias[e], e};
            }
            std::sort(sc.begin(), sc.end(), [](auto a, auto b) { return a.first > b.first; });
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) sum += raw_sc[sc[k].second];
            for (int k = 0; k < K; ++k) {
                float ref_w = raw_sc[sc[k].second] / (sum + 1e-20f) * 8.0f;
                if (h_idx[t * K + k] != sc[k].second || std::fabs(h_w[t * K + k] - ref_w) > 1e-5f) {
                    std::fprintf(stderr, "  TopKRouter mismatch t=%d k=%d: got=(%d, %.7f) ref=(%d, %.7f)\n",
                                 t, k, h_idx[t * K + k], h_w[t * K + k], sc[k].second, ref_w);
                    ok = false;
                }
            }
        }
        check(ok, "TopKRouter (128 experts, top-8, bias, scale=8.0) matches reference");

        chk(cudaFree(d_logits), "free");
        chk(cudaFree(d_bias), "free");
        chk(cudaFree(d_w), "free");
        chk(cudaFree(d_idx), "free");
    }

    // 7. Inkling-2 Causal Attention (SWA ring wraparound + RelBias + Sink)
    {
        const int num_q_heads = 6, num_kv_heads = 2, D = 128;
        const int W = 8; // small ring buffer to test wraparound
        const int rel_extent = 8;
        const int total_seq = 12; // wraps past W=8!
        std::vector<__nv_bfloat16> h_q(total_seq * num_q_heads * D);
        std::vector<__nv_bfloat16> h_k(total_seq * num_kv_heads * D);
        std::vector<__nv_bfloat16> h_v(total_seq * num_kv_heads * D);
        std::vector<__nv_bfloat16> h_rel(total_seq * num_q_heads * rel_extent);
        std::vector<__nv_bfloat16> h_sink(total_seq * num_q_heads);

        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = to_bf16(0.5f * std::sin(0.11f * i));
        for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = to_bf16(0.5f * std::cos(0.13f * i));
        for (size_t i = 0; i < h_v.size(); ++i) h_v[i] = to_bf16(0.7f * std::sin(0.17f * i));
        for (size_t i = 0; i < h_rel.size(); ++i) h_rel[i] = to_bf16(0.4f * std::cos(0.23f * i));
        for (size_t i = 0; i < h_sink.size(); ++i) h_sink[i] = to_bf16(1.2f + 0.2f * std::sin(float(i)));

        __nv_bfloat16 *d_q, *d_k, *d_v, *d_kc, *d_vc, *d_rel, *d_sink, *d_out;
        chk(cudaMalloc(&d_q, h_q.size() * 2), "malloc");
        chk(cudaMalloc(&d_k, h_k.size() * 2), "malloc");
        chk(cudaMalloc(&d_v, h_v.size() * 2), "malloc");
        chk(cudaMalloc(&d_kc, W * num_kv_heads * D * 2), "malloc");
        chk(cudaMalloc(&d_vc, W * num_kv_heads * D * 2), "malloc");
        chk(cudaMalloc(&d_rel, h_rel.size() * 2), "malloc");
        chk(cudaMalloc(&d_sink, h_sink.size() * 2), "malloc");
        chk(cudaMalloc(&d_out, num_q_heads * D * 2), "malloc");

        chk(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_rel, h_rel.data(), h_rel.size() * 2, cudaMemcpyHostToDevice), "h2d");
        chk(cudaMemcpy(d_sink, h_sink.data(), h_sink.size() * 2, cudaMemcpyHostToDevice), "h2d");

        // Write first 11 tokens as prefill, then 12th token as decode
        launch_kv_cache_write_bf16(d_k, d_v, d_kc, d_vc, 11, 0, num_kv_heads, D, W, true, nullptr);
        launch_kv_cache_write_bf16(
            d_k + 11 * num_kv_heads * D, d_v + 11 * num_kv_heads * D,
            d_kc, d_vc, 1, 11, num_kv_heads, D, W, true, nullptr);

        // Compute attention for token 11 (pos_q = 11, window = [4..11])
        launch_inkling2_attention_bf16(
            d_q + 11 * num_q_heads * D, d_kc, d_vc,
            d_rel + 11 * num_q_heads * rel_extent,
            d_sink + 11 * num_q_heads,
            d_out,
            1, 11, num_q_heads, num_kv_heads, D, rel_extent, W, W, nullptr);

        std::vector<__nv_bfloat16> h_out(num_q_heads * D);
        chk(cudaMemcpy(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost), "d2h");

        float max_err = 0.0f;
        const int pos_q = 11;
        const int gqa = num_q_heads / num_kv_heads;
        for (int qh = 0; qh < num_q_heads; ++qh) {
            int kvh = qh / gqa;
            std::vector<float> logits(W + 1);
            float mx = -1e30f;
            for (int idx = 0; idx < W; ++idx) {
                int pos_k = pos_q - W + 1 + idx; // 4..11
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) {
                    dot += from_bf16(h_q[(pos_q * num_q_heads + qh) * D + d]) *
                           from_bf16(h_k[(pos_k * num_kv_heads + kvh) * D + d]);
                }
                int dist = pos_q - pos_k;
                float sc = dot / std::sqrt(float(D)) + from_bf16(h_rel[(pos_q * num_q_heads + qh) * rel_extent + dist]);
                logits[idx] = sc;
                mx = std::max(mx, sc);
            }
            logits[W] = from_bf16(h_sink[pos_q * num_q_heads + qh]);
            mx = std::max(mx, logits[W]);
            float denom = 0.0f;
            for (int i = 0; i <= W; ++i) { logits[i] = std::exp(logits[i] - mx); denom += logits[i]; }
            for (int d = 0; d < D; ++d) {
                float ref = 0.0f;
                for (int idx = 0; idx < W; ++idx) {
                    int pos_k = pos_q - W + 1 + idx;
                    ref += (logits[idx] / denom) * from_bf16(h_v[(pos_k * num_kv_heads + kvh) * D + d]);
                }
                max_err = std::max(max_err, std::fabs(from_bf16(h_out[qh * D + d]) - ref));
            }
        }
        check(max_err < 1.5e-2f, "Inkling-2 SWA Ring Attention + RelBias + Sink matches FP32 reference");

        chk(cudaFree(d_q), "free");
        chk(cudaFree(d_k), "free");
        chk(cudaFree(d_v), "free");
        chk(cudaFree(d_kc), "free");
        chk(cudaFree(d_vc), "free");
        chk(cudaFree(d_rel), "free");
        chk(cudaFree(d_sink), "free");
        chk(cudaFree(d_out), "free");
    }

    return g_fail ? 1 : 0;
}
