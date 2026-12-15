#include "kvarn_kv.cuh"
#include "inkling2_kernels.cuh"
#include "kernel_contract.cuh"
#include "prefix_ring_cache.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace hf::kvarn;

namespace {

template <int D>
__global__ void test_fwht_roundtrip_kernel(const float* in, float* mid, float* out) {
    constexpr int V = D / 32;
    const int lane = threadIdx.x;
    float reg[V];
#pragma unroll
    for (int i = 0; i < V; ++i) reg[i] = in[lane * V + i];
    fwht_warp<D>(reg, lane);
#pragma unroll
    for (int i = 0; i < V; ++i) mid[lane * V + i] = reg[i];
    fwht_warp<D>(reg, lane);
#pragma unroll
    for (int i = 0; i < V; ++i) out[lane * V + i] = reg[i];
}

// Single-query attention over `num_tiles` KVarN tiles (1 KV head) using the exact
// fused algebraic scale-folding path.
template <int D, int V_BITS>
__global__ void test_kvarn_attn_kernel(
    const float* __restrict__ q_in,
    const uint8_t* __restrict__ tiles,
    int num_tiles,
    float* __restrict__ out) {
    constexpr int V = D / 32;
    constexpr int G = KVARN_GROUP;
    constexpr KVarNTileLayout L = KVarNTileLayout::make(D, 4, V_BITS);
    const int lane = threadIdx.x;
    const float inv_sqrt_d = 1.0f / sqrtf(float(D));

    float q_rot[V];
#pragma unroll
    for (int i = 0; i < V; ++i) q_rot[i] = q_in[lane * V + i];
    fwht_warp<D>(q_rot, lane);

    float out_acc[V];
#pragma unroll
    for (int i = 0; i < V; ++i) out_acc[i] = 0.0f;

    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (int t = 0; t < num_tiles; ++t) {
        const uint8_t* tile = tiles + static_cast<size_t>(t) * L.tile_bytes;
        const half* k_s_col = reinterpret_cast<const half*>(tile + L.k_s_col_off);
        const half* k_zp    = reinterpret_cast<const half*>(tile + L.k_zp_off);
        const half* k_s_row = reinterpret_cast<const half*>(tile + L.k_s_row_off);
        const uint8_t* k_pk = tile + L.k_packed_off;

        const half* v_s_col = reinterpret_cast<const half*>(tile + L.v_s_col_off);
        const half* v_s_row = reinterpret_cast<const half*>(tile + L.v_s_row_off);
        const half* v_zp    = reinterpret_cast<const half*>(tile + L.v_zp_off);
        const uint8_t* v_pk = tile + L.v_packed_off;

        float q_scaled[V];
        float zp_part = 0.0f;
#pragma unroll
        for (int i = 0; i < V; ++i) {
            const int d = lane * V + i;
            q_scaled[i] = q_rot[i] * __half2float(k_s_col[d]);
            zp_part    += q_rot[i] * __half2float(k_zp[d]);
        }
        const float q_zp_bias = kv_warp_sum(zp_part);

        float scores[G];
        float tile_max = -1e30f;
        for (int g = 0; g < G; ++g) {
            float dot = kv_warp_sum(kvarn_dot_k4_lane<D>(k_pk + g * L.k_row_bytes, q_scaled, lane));
            float s = __half2float(k_s_row[g]) * (dot + q_zp_bias) * inv_sqrt_d;
            scores[g] = s;
            tile_max = fmaxf(tile_max, s);
        }

        const float m_new = fmaxf(m_max, tile_max);
        const float alpha = expf(m_max - m_new);
        l_sum *= alpha;
#pragma unroll
        for (int i = 0; i < V; ++i) out_acc[i] *= alpha;

        float tile_v_acc[V];
#pragma unroll
        for (int i = 0; i < V; ++i) tile_v_acc[i] = 0.0f;
        float tile_zp_sum = 0.0f;
        float tile_l = 0.0f;

        for (int g = 0; g < G; ++g) {
            const float p = expf(scores[g] - m_new);
            tile_l += p;
            const float w_scaled = p * __half2float(v_s_row[g]);
            tile_zp_sum += p * __half2float(v_zp[g]);
            kvarn_acc_v_lane<D, V_BITS>(v_pk + g * L.v_row_bytes, w_scaled, tile_v_acc, lane);
        }

        l_sum += tile_l;
        m_max = m_new;
#pragma unroll
        for (int i = 0; i < V; ++i) {
            const int d = lane * V + i;
            out_acc[i] += __half2float(v_s_col[d]) * (tile_v_acc[i] + tile_zp_sum);
        }
    }

    const float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
#pragma unroll
    for (int i = 0; i < V; ++i) out_acc[i] *= inv_l;

    fwht_warp<D>(out_acc, lane);
#pragma unroll
    for (int i = 0; i < V; ++i) out[lane * V + i] = out_acc[i];
}

template <int D>
bool test_fwht() {
    std::mt19937 rng(42 + D);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_in(D), h_mid(D), h_out(D);
    double norm_in = 0.0;
    for (int i = 0; i < D; ++i) {
        h_in[i] = nd(rng) * (i == 3 ? 15.0f : 1.0f);
        norm_in += double(h_in[i]) * h_in[i];
    }

    float *d_in = nullptr, *d_mid = nullptr, *d_out = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_in, D * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_mid, D * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_out, D * sizeof(float)));
    HF_CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), D * sizeof(float), cudaMemcpyHostToDevice));

    test_fwht_roundtrip_kernel<D><<<1, 32>>>(d_in, d_mid, d_out);
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    HF_CUDA_CHECK(cudaMemcpy(h_mid.data(), d_mid, D * sizeof(float), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, D * sizeof(float), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaFree(d_in));
    HF_CUDA_CHECK(cudaFree(d_mid));
    HF_CUDA_CHECK(cudaFree(d_out));

    double norm_mid = 0.0, max_err = 0.0;
    for (int i = 0; i < D; ++i) {
        norm_mid += double(h_mid[i]) * h_mid[i];
        max_err = std::max(max_err, std::abs(double(h_out[i]) - double(h_in[i])));
    }
    double norm_err = std::abs(norm_mid - norm_in) / std::max(norm_in, 1e-12);
    std::printf("[FWHT D=%d] roundtrip max_err=%.3e norm_rel_err=%.3e\n", D, max_err, norm_err);
    return (max_err < 1e-4 && norm_err < 1e-5);
}

template <int D, int V_BITS>
bool test_kvarn_attention() {
    constexpr int NUM_TILES = 4;
    constexpr int T = NUM_TILES * KVARN_GROUP;
    constexpr KVarNTileLayout L = KVarNTileLayout::make(D, 4, V_BITS);

    std::mt19937 rng(1234 + D * 10 + V_BITS);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<float> h_q(D);
    std::vector<float> h_k(T * D), h_v(T * D);
    std::vector<__nv_bfloat16> h_k_bf16(T * D), h_v_bf16(T * D);

    for (int d = 0; d < D; ++d) h_q[d] = nd(rng);

    // Inject realistic LLM KV outliers: heavy channel outliers + token scale outliers.
    for (int t = 0; t < T; ++t) {
        const float tok_scale = (t % 37 == 0) ? 6.0f : ((t % 19 == 0) ? 0.2f : 1.0f);
        for (int d = 0; d < D; ++d) {
            const float chan_scale = (d == 5 || d == 41 || d == 97) ? 8.0f : 1.0f;
            float kv = nd(rng) * tok_scale * chan_scale;
            float vv = nd(rng) * tok_scale * ((d == 11 || d == 73) ? 4.0f : 1.0f);
            h_k_bf16[t * D + d] = __float2bfloat16(kv);
            h_v_bf16[t * D + d] = __float2bfloat16(vv);
            h_k[t * D + d] = __bfloat162float(h_k_bf16[t * D + d]);
            h_v[t * D + d] = __bfloat162float(h_v_bf16[t * D + d]);
        }
    }

    __nv_bfloat16 *d_k = nullptr, *d_v = nullptr;
    float *d_q = nullptr, *d_rot = nullptr, *d_out = nullptr;
    uint8_t* d_tiles = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_k, T * D * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&d_v, T * D * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&d_q, D * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_rot, NUM_TILES * KVARN_GROUP * D * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_tiles, NUM_TILES * L.tile_bytes));
    HF_CUDA_CHECK(cudaMalloc(&d_out, D * sizeof(float)));

    HF_CUDA_CHECK(cudaMemcpy(d_k, h_k_bf16.data(), T * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_v, h_v_bf16.data(), T * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), D * sizeof(float), cudaMemcpyHostToDevice));

    dim3 grid(NUM_TILES, 1);
    kvarn_quantize_tiles_kernel<D, 4, V_BITS, __nv_bfloat16><<<grid, 256>>>(
        d_k, d_v, D, D, d_rot, d_tiles, L.tile_bytes, L.tile_bytes, 0);
    test_kvarn_attn_kernel<D, V_BITS><<<1, 32>>>(d_q, d_tiles, NUM_TILES, d_out);
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_out(D);
    HF_CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, D * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<uint8_t> h_tiles(NUM_TILES * L.tile_bytes);
    HF_CUDA_CHECK(cudaMemcpy(h_tiles.data(), d_tiles, h_tiles.size(), cudaMemcpyDeviceToHost));

    auto cpu_fwht = [](std::vector<double>& x) {
        const int n = static_cast<int>(x.size());
        for (int len = 1; len < n; len <<= 1) {
            for (int i = 0; i < n; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    double u = x[i + j], v = x[i + j + len];
                    x[i + j]       = u + v;
                    x[i + j + len] = u - v;
                }
            }
        }
        const double inv = 1.0 / std::sqrt(double(n));
        for (double& v : x) v *= inv;
    };

    std::vector<double> q_rot(D);
    for (int d = 0; d < D; ++d) q_rot[d] = h_q[d];
    cpu_fwht(q_rot);

    std::vector<double> dq_scores(T);
    std::vector<std::vector<double>> dq_v_rot(T, std::vector<double>(D));
    double m_max = -1e30;
    const double inv_sqrt_d = 1.0 / std::sqrt(double(D));

    double k_err2 = 0.0, k_ref2 = 0.0, v_err2 = 0.0, v_ref2 = 0.0;
    for (int ti = 0; ti < NUM_TILES; ++ti) {
        const uint8_t* tile = h_tiles.data() + ti * L.tile_bytes;
        const half* k_sc = reinterpret_cast<const half*>(tile + L.k_s_col_off);
        const half* k_zp = reinterpret_cast<const half*>(tile + L.k_zp_off);
        const half* k_sr = reinterpret_cast<const half*>(tile + L.k_s_row_off);
        const uint8_t* k_pk = tile + L.k_packed_off;
        const half* v_sc = reinterpret_cast<const half*>(tile + L.v_s_col_off);
        const half* v_sr = reinterpret_cast<const half*>(tile + L.v_s_row_off);
        const half* v_zp = reinterpret_cast<const half*>(tile + L.v_zp_off);
        const uint8_t* v_pk = tile + L.v_packed_off;
        for (int g = 0; g < KVARN_GROUP; ++g) {
            const int t = ti * KVARN_GROUP + g;
            std::vector<double> kr(D), vr(D);
            for (int d = 0; d < D; ++d) {
                kr[d] = h_k[t * D + d];
                vr[d] = h_v[t * D + d];
            }
            cpu_fwht(kr);
            cpu_fwht(vr);
            const double ksr = __half2float(k_sr[g]);
            const double vsr = __half2float(v_sr[g]);
            const double vzp = __half2float(v_zp[g]);
            double dot_qk = 0.0;
            for (int d = 0; d < D; ++d) {
                uint8_t kb = k_pk[g * L.k_row_bytes + (d / 2)];
                int qk = (kb >> ((d & 1) * 4)) & 0xF;
                double kd = (double(qk) * __half2float(k_sc[d]) + __half2float(k_zp[d])) * ksr;
                k_err2 += (kd - kr[d]) * (kd - kr[d]);
                k_ref2 += kr[d] * kr[d];
                dot_qk += q_rot[d] * kd;

                constexpr int VPACK = 8 / V_BITS;
                constexpr int VMASK = (1 << V_BITS) - 1;
                uint8_t vb = v_pk[g * L.v_row_bytes + (d / VPACK)];
                int qv = (vb >> ((d % VPACK) * V_BITS)) & VMASK;
                double vd = (double(qv) * vsr + vzp) * __half2float(v_sc[d]);
                v_err2 += (vd - vr[d]) * (vd - vr[d]);
                v_ref2 += vr[d] * vr[d];
                dq_v_rot[t][d] = vd;
            }
            dq_scores[t] = dot_qk * inv_sqrt_d;
            m_max = std::max(m_max, dq_scores[t]);
        }
    }
    double l_sum = 0.0;
    for (int t = 0; t < T; ++t) {
        dq_scores[t] = std::exp(dq_scores[t] - m_max);
        l_sum += dq_scores[t];
    }
    std::vector<double> cpu_dq_out(D, 0.0);
    for (int t = 0; t < T; ++t) {
        const double p = dq_scores[t] / l_sum;
        for (int d = 0; d < D; ++d) cpu_dq_out[d] += p * dq_v_rot[t][d];
    }
    cpu_fwht(cpu_dq_out);

    HF_CUDA_CHECK(cudaFree(d_k));
    HF_CUDA_CHECK(cudaFree(d_v));
    HF_CUDA_CHECK(cudaFree(d_q));
    HF_CUDA_CHECK(cudaFree(d_rot));
    HF_CUDA_CHECK(cudaFree(d_tiles));
    HF_CUDA_CHECK(cudaFree(d_out));

    double err_sq = 0.0, ref_sq = 0.0;
    for (int d = 0; d < D; ++d) {
        double diff = cpu_dq_out[d] - double(h_out[d]);
        err_sq += diff * diff;
        ref_sq += cpu_dq_out[d] * cpu_dq_out[d];
    }
    const double fused_rel_l2 = std::sqrt(err_sq / (ref_sq + 1e-12));
    const double k_rel = std::sqrt(k_err2 / k_ref2);
    const double v_rel = std::sqrt(v_err2 / v_ref2);
    const double max_v_rel = (V_BITS == 4) ? 0.13 : 0.60;

    std::printf("[KVarN D=%d K4V%d tile=%dB] K_rel=%.4f V_rel=%.4f fused_parity_rel=%.3e\n",
                D, V_BITS, L.tile_bytes, k_rel, v_rel, fused_rel_l2);
    return (k_rel < 0.12 && v_rel < max_v_rel && fused_rel_l2 < 1e-4);
}

} // namespace

bool test_inkling2_kvarn_end_to_end(KVarNMode mode) {
    using namespace hf::inkling2;
    constexpr int H_Q = 24, H_KV = 8, D = 128, REL_EXT = 1024;
    constexpr int T1 = 512, T2 = 200, T_TOT = T1 + T2;
    const int v_bits = (mode == KVarNMode::K4V2) ? 2 : 4;
    const KVarNTileLayout L = KVarNTileLayout::make(D, 4, v_bits);
    const int max_tiles = (T_TOT + 256) / 128;

    std::mt19937 rng(777 + v_bits);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    std::vector<__nv_bfloat16> h_q(T_TOT * H_Q * D);
    std::vector<__nv_bfloat16> h_k(T_TOT * H_KV * D);
    std::vector<__nv_bfloat16> h_v(T_TOT * H_KV * D);
    std::vector<__nv_bfloat16> h_rel(T_TOT * H_Q * REL_EXT);
    std::vector<__nv_bfloat16> h_sinks(T_TOT * H_Q);

    for (auto& x : h_q) x = __float2bfloat16(nd(rng));
    for (auto& x : h_k) x = __float2bfloat16(nd(rng));
    for (auto& x : h_v) x = __float2bfloat16(nd(rng));
    for (auto& x : h_rel) x = __float2bfloat16(nd(rng) * 0.1f);
    for (auto& x : h_sinks) x = __float2bfloat16(nd(rng) * 0.5f);

    __nv_bfloat16 *d_q, *d_k, *d_v, *d_rel, *d_sinks, *d_out_ref, *d_out_kv;
    __nv_bfloat16 *d_k_bf16, *d_v_bf16, *d_k_sink, *d_v_sink, *d_k_tail, *d_v_tail;
    uint8_t* d_tiles;
    float *d_rot, *d_split;
    int32_t* d_pos;

    HF_CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&d_k, h_k.size() * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&d_v, h_v.size() * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&d_rel, h_rel.size() * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&d_sinks, h_sinks.size() * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&d_out_ref, h_q.size() * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&d_out_kv, h_q.size() * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&d_k_bf16, T_TOT * H_KV * D * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&d_v_bf16, T_TOT * H_KV * D * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&d_k_sink, 128 * H_KV * D * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&d_v_sink, 128 * H_KV * D * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&d_k_tail, 256 * H_KV * D * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&d_v_tail, 256 * H_KV * D * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMalloc(&d_tiles, max_tiles * H_KV * L.tile_bytes));
    HF_CUDA_CHECK(cudaMalloc(&d_rot, 8 * H_KV * 128 * D * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_split, 8 * H_Q * 8 * 130 * sizeof(float)));
    HF_CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int32_t)));

    HF_CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_rel, h_rel.data(), h_rel.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // Chunk 1: prefill [0..511]
    launch_kv_cache_write_bf16(d_k, d_v, d_k_bf16, d_v_bf16, T1, 0, H_KV, D, T_TOT, false, 0);
    launch_inkling2_attention_bf16(d_q, d_k_bf16, d_v_bf16, d_rel, d_sinks, d_out_ref, T1, 0, H_Q, H_KV, D, REL_EXT, T_TOT, 0, 0, nullptr, d_split);
    launch_kv_cache_write_kvarn(d_k, d_v, d_k_sink, d_v_sink, d_k_tail, d_v_tail, d_tiles, d_rot, 8, T1, 0, H_KV, T_TOT, mode, 0);
    launch_inkling2_attention_kvarn(d_q, d_k_sink, d_v_sink, d_k_tail, d_v_tail, d_tiles, d_rel, d_sinks, d_out_kv, T1, 0, H_Q, H_KV, REL_EXT, T_TOT, mode, 0, nullptr, d_split);

    // Chunk 2: prefill [512..710] (199 tokens, leaves 71 tokens in tail)
    const int T2_PRE = T2 - 1;
    launch_kv_cache_write_bf16(d_k + T1 * H_KV * D, d_v + T1 * H_KV * D, d_k_bf16, d_v_bf16, T2_PRE, T1, H_KV, D, T_TOT, false, 0);
    launch_inkling2_attention_bf16(d_q + T1 * H_Q * D, d_k_bf16, d_v_bf16, d_rel + T1 * H_Q * REL_EXT, d_sinks + T1 * H_Q, d_out_ref + T1 * H_Q * D, T2_PRE, T1, H_Q, H_KV, D, REL_EXT, T_TOT, 0, 0, nullptr, d_split);
    launch_kv_cache_write_kvarn(d_k + T1 * H_KV * D, d_v + T1 * H_KV * D, d_k_sink, d_v_sink, d_k_tail, d_v_tail, d_tiles, d_rot, 8, T2_PRE, T1, H_KV, T_TOT, mode, 0);
    launch_inkling2_attention_kvarn(d_q + T1 * H_Q * D, d_k_sink, d_v_sink, d_k_tail, d_v_tail, d_tiles, d_rel + T1 * H_Q * REL_EXT, d_sinks + T1 * H_Q, d_out_kv + T1 * H_Q * D, T2_PRE, T1, H_Q, H_KV, REL_EXT, T_TOT, mode, 0, nullptr, d_split);

    // Decode step: last token via d_pos (split-K path)
    int32_t last_pos = T_TOT - 1;
    HF_CUDA_CHECK(cudaMemcpy(d_pos, &last_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
    launch_kv_cache_write_bf16(d_k + last_pos * H_KV * D, d_v + last_pos * H_KV * D, d_k_bf16, d_v_bf16, 1, last_pos, H_KV, D, T_TOT, false, 0, d_pos);
    launch_inkling2_attention_bf16(d_q + last_pos * H_Q * D, d_k_bf16, d_v_bf16, d_rel + last_pos * H_Q * REL_EXT, d_sinks + last_pos * H_Q, d_out_ref + last_pos * H_Q * D, 1, last_pos, H_Q, H_KV, D, REL_EXT, T_TOT, 0, 0, d_pos, d_split);
    launch_kv_cache_write_kvarn(d_k + last_pos * H_KV * D, d_v + last_pos * H_KV * D, d_k_sink, d_v_sink, d_k_tail, d_v_tail, d_tiles, d_rot, 8, 1, last_pos, H_KV, T_TOT, mode, 0, d_pos);
    launch_inkling2_attention_kvarn(d_q + last_pos * H_Q * D, d_k_sink, d_v_sink, d_k_tail, d_v_tail, d_tiles, d_rel + last_pos * H_Q * REL_EXT, d_sinks + last_pos * H_Q, d_out_kv + last_pos * H_Q * D, 1, last_pos, H_Q, H_KV, REL_EXT, T_TOT, mode, 0, d_pos, d_split);
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> o_ref(h_q.size()), o_kv(h_q.size());
    HF_CUDA_CHECK(cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(o_kv.data(), d_out_kv, o_kv.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    auto calc_cos = [&](int t_begin, int t_end) {
        double dot = 0.0, nr = 0.0, ng = 0.0;
        for (int t = t_begin; t < t_end; ++t) {
            for (int c = 0; c < H_Q * D; ++c) {
                double r = __bfloat162float(o_ref[t * H_Q * D + c]);
                double g = __bfloat162float(o_kv[t * H_Q * D + c]);
                dot += r * g; nr += r * r; ng += g * g;
            }
        }
        return dot / (std::sqrt(nr * ng) + 1e-12);
    };
    const double cos_c1  = calc_cos(0, T1);
    const double cos_c2  = calc_cos(T1, T_TOT - 1);
    const double cos_dec = calc_cos(T_TOT - 1, T_TOT);
    std::printf("[Ink2 KVarN %s] prefill_c1 cos=%.6f  prefill_c2 cos=%.6f  decode cos=%.6f\n",
                kvarn_mode_name(mode), cos_c1, cos_c2, cos_dec);

    HF_CUDA_CHECK(cudaFree(d_q)); HF_CUDA_CHECK(cudaFree(d_k)); HF_CUDA_CHECK(cudaFree(d_v));
    HF_CUDA_CHECK(cudaFree(d_rel)); HF_CUDA_CHECK(cudaFree(d_sinks));
    HF_CUDA_CHECK(cudaFree(d_out_ref)); HF_CUDA_CHECK(cudaFree(d_out_kv));
    HF_CUDA_CHECK(cudaFree(d_k_bf16)); HF_CUDA_CHECK(cudaFree(d_v_bf16));
    HF_CUDA_CHECK(cudaFree(d_k_sink)); HF_CUDA_CHECK(cudaFree(d_v_sink));
    HF_CUDA_CHECK(cudaFree(d_k_tail)); HF_CUDA_CHECK(cudaFree(d_v_tail));
    HF_CUDA_CHECK(cudaFree(d_tiles)); HF_CUDA_CHECK(cudaFree(d_rot));
    HF_CUDA_CHECK(cudaFree(d_split)); HF_CUDA_CHECK(cudaFree(d_pos));

    const double thr = (mode == KVarNMode::K4V4) ? 0.990 : 0.900;
    return (cos_c1 >= thr && cos_c2 >= thr && cos_dec >= thr);
}

bool test_qwen4_prefix_ring_kvarn_roundtrip(KVarNMode mode) {
    using namespace hf;
    const int v_bits = (mode == KVarNMode::K4V2) ? 2 : 4;
    const KVarNTileLayout L = KVarNTileLayout::make(256, 4, v_bits);

    // 2 chunks of 2048 tokens = 4096 tokens = 16 pages = 32 tiles across 10 QSA layers
    QsaPagedKvCache kv{};
    kv.kvarn_mode = mode;
    kv.num_pages = 16;
    kv.max_tokens = 4096;
    kv.kvarn_num_tiles = 32;
    kv.kvarn_tile_bytes = L.tile_bytes;

    const size_t tiles_bytes = 10ULL * 32 * 2 * L.tile_bytes;
    const size_t sink_bytes  = 10ULL * 128 * 2 * 256 * sizeof(half);
    const size_t idx_bytes   = 10ULL * 16 * 64 * 128 * sizeof(half);

    HF_CUDA_CHECK(cudaMalloc(&kv.kvarn_tiles, tiles_bytes));
    HF_CUDA_CHECK(cudaMalloc(&kv.k_kvarn_sink, sink_bytes));
    HF_CUDA_CHECK(cudaMalloc(&kv.v_kvarn_sink, sink_bytes));
    HF_CUDA_CHECK(cudaMalloc(&kv.idx_pool, idx_bytes));
    uint8_t *d_stage0 = nullptr, *d_stage1 = nullptr;
    HF_CUDA_CHECK(cudaMalloc(&d_stage0, PrefixRingCache::KV_CHUNK_BYTES));
    HF_CUDA_CHECK(cudaMalloc(&d_stage1, PrefixRingCache::KV_CHUNK_BYTES));

    std::vector<uint8_t> h_tiles(tiles_bytes), h_sink_k(sink_bytes), h_sink_v(sink_bytes), h_idx(idx_bytes);
    for (size_t i = 0; i < tiles_bytes; ++i) h_tiles[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFF);
    for (size_t i = 0; i < sink_bytes; ++i) {
        h_sink_k[i] = static_cast<uint8_t>((i * 73 + 5) & 0xFF);
        h_sink_v[i] = static_cast<uint8_t>((i * 97 + 11) & 0xFF);
    }
    for (size_t i = 0; i < idx_bytes; ++i) h_idx[i] = static_cast<uint8_t>((i * 53 + 3) & 0xFF);

    HF_CUDA_CHECK(cudaMemcpy(kv.kvarn_tiles, h_tiles.data(), tiles_bytes, cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(kv.k_kvarn_sink, h_sink_k.data(), sink_bytes, cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(kv.v_kvarn_sink, h_sink_v.data(), sink_bytes, cudaMemcpyHostToDevice));
    HF_CUDA_CHECK(cudaMemcpy(kv.idx_pool, h_idx.data(), idx_bytes, cudaMemcpyHostToDevice));

    // Pack chunk 0 (tok_start=0, includes rotated sink) and chunk 1 (tok_start=2048)
    kv_chunk_pack(kv, 0, d_stage0, 0);
    kv_chunk_pack(kv, 2048, d_stage1, 0);

    // Zero out GPU KV buffers, then unpack both chunks back
    HF_CUDA_CHECK(cudaMemset(kv.kvarn_tiles, 0, tiles_bytes));
    HF_CUDA_CHECK(cudaMemset(kv.k_kvarn_sink, 0, sink_bytes));
    HF_CUDA_CHECK(cudaMemset(kv.v_kvarn_sink, 0, sink_bytes));
    HF_CUDA_CHECK(cudaMemset(kv.idx_pool, 0, idx_bytes));

    kv_chunk_unpack(kv, 0, d_stage0, 0);
    kv_chunk_unpack(kv, 2048, d_stage1, 0);
    HF_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> g_tiles(tiles_bytes), g_sink_k(sink_bytes), g_sink_v(sink_bytes), g_idx(idx_bytes);
    HF_CUDA_CHECK(cudaMemcpy(g_tiles.data(), kv.kvarn_tiles, tiles_bytes, cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(g_sink_k.data(), kv.k_kvarn_sink, sink_bytes, cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(g_sink_v.data(), kv.v_kvarn_sink, sink_bytes, cudaMemcpyDeviceToHost));
    HF_CUDA_CHECK(cudaMemcpy(g_idx.data(), kv.idx_pool, idx_bytes, cudaMemcpyDeviceToHost));

    HF_CUDA_CHECK(cudaFree(kv.kvarn_tiles));
    HF_CUDA_CHECK(cudaFree(kv.k_kvarn_sink));
    HF_CUDA_CHECK(cudaFree(kv.v_kvarn_sink));
    HF_CUDA_CHECK(cudaFree(kv.idx_pool));
    HF_CUDA_CHECK(cudaFree(d_stage0));
    HF_CUDA_CHECK(cudaFree(d_stage1));

    const bool ok = (g_tiles == h_tiles) && (g_sink_k == h_sink_k) &&
                    (g_sink_v == h_sink_v) && (g_idx == h_idx);
    std::printf("[Qwen4 PrefixRing KVarN %s] bit-exact 2-chunk pack/unpack: %s\n",
                kvarn_mode_name(mode), ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    bool ok = true;
    ok &= test_fwht<128>();
    ok &= test_fwht<256>();
    ok &= test_kvarn_attention<128, 4>();
    ok &= test_kvarn_attention<128, 2>();
    ok &= test_kvarn_attention<256, 4>();
    ok &= test_kvarn_attention<256, 2>();
    ok &= test_inkling2_kvarn_end_to_end(KVarNMode::K4V4);
    ok &= test_inkling2_kvarn_end_to_end(KVarNMode::K4V2);
    ok &= test_qwen4_prefix_ring_kvarn_roundtrip(KVarNMode::K4V4);
    ok &= test_qwen4_prefix_ring_kvarn_roundtrip(KVarNMode::K4V2);

    KVarNMode m = KVarNMode::OFF;
    ok &= parse_kvarn_mode("kvarn-k4v2", m) && m == KVarNMode::K4V2;
    ok &= parse_kvarn_mode("kvarn_k4v2_g128", m) && m == KVarNMode::K4V2;
    ok &= parse_kvarn_mode("kvarn-k4v4", m) && m == KVarNMode::K4V4;
    ok &= parse_kvarn_mode("int8", m) && m == KVarNMode::OFF;
    ok &= !parse_kvarn_mode("invalid", m);

    if (!ok) {
        std::fprintf(stderr, "FAIL: test_kvarn_kv\n");
        return 1;
    }
    std::printf("PASS: test_kvarn_kv\n");
    return 0;
}
