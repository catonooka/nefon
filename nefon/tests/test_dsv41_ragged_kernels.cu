#include "dsv41_kernels.cuh"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace hf::dsv41;

#define CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

#define CHECK_EQ(a, b, msg) do { \
    if ((a) != (b)) { \
        std::fprintf(stderr, "FAIL %s: got %lld expected %lld\n", msg, (long long)(a), (long long)(b)); \
        std::exit(1); \
    } \
} while (0)

static void test_ragged_ring_backup_restore(cudaStream_t s) {
    constexpr int B = 4;
    constexpr int nl = 4;
    constexpr int D = 512;
    constexpr int W = 128;
    const int pos0[B]   = {5, 126, 250, 1024};
    const int len[B]    = {5, 7, 4, 8};
    const int keep_n[B] = {2, 7, 1, 4};

    Dsv41RaggedMeta h_meta{};
    h_meta.B = B;
    int M = 0;
    for (int b = 0; b < B; ++b) {
        h_meta.slot_pos0[b] = pos0[b];
        h_meta.slot_len[b] = len[b];
        h_meta.slot_off[b] = M;
        for (int lt = 0; lt < len[b]; ++lt) {
            h_meta.row_slot[M] = b;
            h_meta.row_pos[M] = pos0[b] + lt;
            h_meta.row_local_t[M] = lt;
            ++M;
        }
    }
    h_meta.M = M;
    CHECK_EQ(M, 24, "M == 24");

    std::vector<float> h_orig[nl][B], h_new_kv(M * D);
    float* d_ring[nl][B] = {};
    float* d_bak[nl][B] = {};
    float* d_dspark[3][B] = {};
    for (int b = 0; b < B; ++b) {
        for (int li = 0; li < nl; ++li) {
            h_orig[li][b].resize(W * D);
            for (int i = 0; i < W * D; ++i) h_orig[li][b][i] = static_cast<float>(li * 10000 + b * 1000 + (i % 97)) * 0.01f;
            CHECK_CUDA(cudaMalloc(&d_ring[li][b], W * D * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_bak[li][b], 8 * D * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_ring[li][b], h_orig[li][b].data(), W * D * sizeof(float), cudaMemcpyHostToDevice));
            h_meta.slot_ring_kv[li][b] = d_ring[li][b];
            h_meta.slot_bak_ring[li][b] = d_bak[li][b];
        }
        for (int mb = 0; mb < 3; ++mb) {
            CHECK_CUDA(cudaMalloc(&d_dspark[mb][b], W * D * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_dspark[mb][b], 0, W * D * sizeof(float)));
            h_meta.slot_dspark_ring[mb][b] = d_dspark[mb][b];
        }
    }
    for (int m = 0; m < M; ++m) {
        for (int d = 0; d < D; ++d) h_new_kv[m * D + d] = -100.0f - static_cast<float>(m * 1000 + d);
    }

    Dsv41RaggedMeta* d_meta = nullptr;
    int32_t* d_keep = nullptr;
    float* d_kv = nullptr;
    CHECK_CUDA(cudaMalloc(&d_meta, sizeof(Dsv41RaggedMeta)));
    CHECK_CUDA(cudaMalloc(&d_keep, B * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_kv, M * D * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_meta, &h_meta, sizeof(Dsv41RaggedMeta), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_keep, keep_n, B * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kv, h_new_kv.data(), M * D * sizeof(float), cudaMemcpyHostToDevice));

    // Backup -> Write all M rows across all nl layers -> Restore rejected rows -> Write dspark ring
    launch_dsv41_ragged_ring_backup(d_meta, M, nl, s);
    for (int li = 0; li < nl; ++li) {
        launch_dsv41_ragged_write_ring(d_kv, d_meta, li, M, D, W, s);
    }
    launch_dsv41_ragged_ring_restore(d_meta, d_keep, M, nl, s);
    launch_dsv41_ragged_write_dspark_ring(d_kv, d_meta, d_keep, 0, M, D, W, s);
    CHECK_CUDA(cudaStreamSynchronize(s));

    // Verify ring state
    std::vector<float> got(W * D);
    for (int b = 0; b < B; ++b) {
        for (int li = 0; li < nl; ++li) {
            CHECK_CUDA(cudaMemcpy(got.data(), d_ring[li][b], W * D * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<float> ref = h_orig[li][b];
            for (int lt = 0; lt < keep_n[b]; ++lt) {
                const int m = h_meta.slot_off[b] + lt;
                const int slot = (pos0[b] + lt) & (W - 1);
                std::memcpy(ref.data() + slot * D, h_new_kv.data() + m * D, D * sizeof(float));
            }
            for (int i = 0; i < W * D; ++i) {
                if (got[i] != ref[i]) {
                    std::fprintf(stderr, "FAIL ring restore b=%d li=%d i=%d got=%f ref=%f\n", b, li, i, got[i], ref[i]);
                    std::exit(1);
                }
            }
        }
        // Verify dspark ring wrote ONLY [0..keep_n[b])
        CHECK_CUDA(cudaMemcpy(got.data(), d_dspark[0][b], W * D * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<float> dref(W * D, 0.0f);
        for (int lt = 0; lt < keep_n[b]; ++lt) {
            const int m = h_meta.slot_off[b] + lt;
            const int slot = (pos0[b] + lt) & (W - 1);
            std::memcpy(dref.data() + slot * D, h_new_kv.data() + m * D, D * sizeof(float));
        }
        for (int i = 0; i < W * D; ++i) {
            if (got[i] != dref[i]) {
                std::fprintf(stderr, "FAIL dspark ring b=%d i=%d got=%f ref=%f\n", b, i, got[i], dref[i]);
                std::exit(1);
            }
        }
    }

    for (int b = 0; b < B; ++b) {
        for (int li = 0; li < nl; ++li) { cudaFree(d_ring[li][b]); cudaFree(d_bak[li][b]); }
        for (int mb = 0; mb < 3; ++mb) cudaFree(d_dspark[mb][b]);
    }
    cudaFree(d_meta); cudaFree(d_keep); cudaFree(d_kv);
    std::printf("[PASS] test_ragged_ring_backup_restore (B=4, M=24, nl=4, bit-exact)\n");
}

static void test_ragged_sparse_attn_parity(cudaStream_t s) {
    constexpr int B = 4;
    constexpr int H = 16;
    constexpr int D = 512;
    constexpr int W = 128;
    constexpr int kTopkStride = 512;
    constexpr int kNumPoolPages = 20;
    constexpr int kPageSz = 256;

    const int pos0[B]   = {10, 64, 150, 320};
    const int len[B]    = {5, 7, 4, 8};
    const int tk_cnt[B] = {0, 32, 128, 256};
    const int h_pt[B][3] = {
        {11, 3, 14},
        {7,  1, 9},
        {2, 13, 5},
        {15, 0, 8}
    };

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u(-0.5f, 0.5f);
    std::uniform_int_distribution<int> ub(0, 255);

    int M = 0;
    Dsv41RaggedMeta h_meta{};
    h_meta.B = B;
    for (int b = 0; b < B; ++b) {
        h_meta.slot_pos0[b] = pos0[b];
        h_meta.slot_len[b] = len[b];
        h_meta.slot_off[b] = M;
        h_meta.slot_topk_cnt[0][b] = tk_cnt[b];
        for (int lt = 0; lt < len[b]; ++lt) {
            h_meta.row_slot[M] = b;
            h_meta.row_pos[M] = pos0[b] + lt;
            h_meta.row_local_t[M] = lt;
            ++M;
        }
    }
    h_meta.M = M;
    CHECK_EQ(M, 24, "M == 24");

    // Shared paged FP4 KV pool
    const size_t pool_rows = kNumPoolPages * kPageSz;
    std::vector<uint8_t> h_codes(pool_rows * kDsv41CkvCodeBytes);
    std::vector<uint8_t> h_scales(pool_rows * kDsv41CkvScaleBytes);
    for (auto& v : h_codes) v = static_cast<uint8_t>(ub(rng));
    for (auto& v : h_scales) v = static_cast<uint8_t>(0x38 + (ub(rng) & 0x07)); // valid small FP8 E4M3 scales
    uint8_t *d_codes = nullptr, *d_scales = nullptr;
    CHECK_CUDA(cudaMalloc(&d_codes, h_codes.size()));
    CHECK_CUDA(cudaMalloc(&d_scales, h_scales.size()));
    CHECK_CUDA(cudaMemcpy(d_codes, h_codes.data(), h_codes.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_scales, h_scales.data(), h_scales.size(), cudaMemcpyHostToDevice));

    float* d_ring[B] = {};
    int32_t* d_pt[B] = {};
    for (int b = 0; b < B; ++b) {
        std::vector<float> hr(W * D);
        for (auto& v : hr) v = u(rng);
        CHECK_CUDA(cudaMalloc(&d_ring[b], W * D * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_ring[b], hr.data(), W * D * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_pt[b], 3 * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_pt[b], h_pt[b], 3 * sizeof(int32_t), cudaMemcpyHostToDevice));
        h_meta.slot_ring_kv[0][b] = d_ring[b];
        h_meta.slot_page_table[0][b] = d_pt[b];
        h_meta.slot_ckv_codes[0][b] = d_codes;
        h_meta.slot_ckv_scales[0][b] = d_scales;
    }

    std::vector<float> h_q(M * H * D), h_kv(M * D), h_sink(H);
    for (auto& v : h_q) v = u(rng);
    for (auto& v : h_kv) v = u(rng);
    for (auto& v : h_sink) v = u(rng) * 0.2f;

    std::vector<int32_t> h_topk(M * kTopkStride, -1);
    for (int b = 0; b < B; ++b) {
        const int tk = tk_cnt[b];
        const int off = h_meta.slot_off[b];
        for (int lt = 0; lt < len[b]; ++lt) {
            int32_t* dst = h_topk.data() + static_cast<size_t>(off) * kTopkStride + static_cast<size_t>(lt) * tk;
            for (int k = 0; k < tk; ++k) {
                dst[k] = (k * 3 + b * 17 + lt * 5) % (3 * kPageSz); // spans all 3 scrambled pages
            }
        }
    }

    float *d_q = nullptr, *d_kv = nullptr, *d_sink = nullptr;
    float *d_out_rag = nullptr, *d_out_ref = nullptr, *d_scratch = nullptr;
    int32_t* d_topk = nullptr;
    Dsv41RaggedMeta* d_meta = nullptr;
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kv, h_kv.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sink, h_sink.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_rag, h_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_ref, h_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_scratch, 16ULL << 20));
    CHECK_CUDA(cudaMalloc(&d_topk, h_topk.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_meta, sizeof(Dsv41RaggedMeta)));

    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sink, h_sink.data(), h_sink.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_meta, &h_meta, sizeof(Dsv41RaggedMeta), cudaMemcpyHostToDevice));

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    // 1. Scalar reference bit-exact check
    setenv("NEFON_DSV41_NO_RAGGED_WMMA", "1", 1);
    launch_dsv41_ragged_sparse_attn_splitk(
        d_q, d_kv, d_sink, d_topk, kTopkStride, d_meta, 0, 0,
        M, H, D, W, scale, d_out_rag, d_scratch, s);
    unsetenv("NEFON_DSV41_NO_RAGGED_WMMA");

    // Reference: 4 independent single-slot launch_dsv41_sparse_attn_fast calls
    for (int b = 0; b < B; ++b) {
        const int off = h_meta.slot_off[b];
        launch_dsv41_sparse_attn_fast(
            d_q + static_cast<size_t>(off) * H * D,
            d_ring[b], nullptr, d_sink,
            (tk_cnt[b] > 0) ? (d_topk + static_cast<size_t>(off) * kTopkStride) : nullptr,
            tk_cnt[b], len[b], H, D, pos0[b], 0, W, scale,
            d_out_ref + static_cast<size_t>(off) * H * D,
            true, -1, d_scratch, nullptr, pos0[b], s,
            d_kv + static_cast<size_t>(off) * D, pos0[b],
            d_codes, d_scales, d_pt[b]);
    }
    CHECK_CUDA(cudaStreamSynchronize(s));

    std::vector<float> got(h_q.size()), ref(h_q.size());
    CHECK_CUDA(cudaMemcpy(got.data(), d_out_rag, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ref.data(), d_out_ref, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float max_diff = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(got[i] - ref[i]));
    }
    if (max_diff != 0.0f) {
        std::fprintf(stderr, "FAIL ragged_sparse_attn_parity (scalar): max_diff=%.9g\n", max_diff);
        std::exit(1);
    }

    // 2. DSA-04 FlashMLA-DSA WMMA TensorCore Split-K parity + latency speedup check!
    launch_dsv41_ragged_sparse_attn_splitk(
        d_q, d_kv, d_sink, d_topk, kTopkStride, d_meta, 0, 0,
        M, H, D, W, scale, d_out_rag, d_scratch, s);
    CHECK_CUDA(cudaStreamSynchronize(s));
    CHECK_CUDA(cudaMemcpy(got.data(), d_out_rag, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float max_diff_wmma = 0.0f, max_rel_wmma = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        const float df = std::fabs(got[i] - ref[i]);
        max_diff_wmma = std::max(max_diff_wmma, df);
        max_rel_wmma  = std::max(max_rel_wmma, df / std::max(1.0f, std::fabs(ref[i])));
    }
    if (max_rel_wmma > 2.5e-3f) {
        std::fprintf(stderr, "FAIL ragged_sparse_attn_parity (DSA-04 WMMA): max_diff=%.9g max_rel=%.9g\n", max_diff_wmma, max_rel_wmma);
        std::exit(1);
    }
    // Also test tree visibility mask (vmask != 0) parity between scalar and WMMA!
    h_meta.row_vis_mask[0] = 0b00001u;
    h_meta.row_vis_mask[1] = 0b00011u;
    h_meta.row_vis_mask[2] = 0b00101u;
    h_meta.row_vis_mask[3] = 0b01011u;
    h_meta.row_vis_mask[4] = 0b10101u;
    CHECK_CUDA(cudaMemcpy(d_meta, &h_meta, sizeof(Dsv41RaggedMeta), cudaMemcpyHostToDevice));
    setenv("NEFON_DSV41_NO_RAGGED_WMMA", "1", 1);
    launch_dsv41_ragged_sparse_attn_splitk(d_q, d_kv, d_sink, d_topk, kTopkStride, d_meta, 0, 0, M, H, D, W, scale, d_out_ref, d_scratch, s);
    unsetenv("NEFON_DSV41_NO_RAGGED_WMMA");
    launch_dsv41_ragged_sparse_attn_splitk(d_q, d_kv, d_sink, d_topk, kTopkStride, d_meta, 0, 0, M, H, D, W, scale, d_out_rag, d_scratch, s);
    CHECK_CUDA(cudaStreamSynchronize(s));
    CHECK_CUDA(cudaMemcpy(got.data(), d_out_rag, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ref.data(), d_out_ref, h_q.size() * sizeof(float), cudaMemcpyDeviceToHost));
    float md_tree = 0.0f, rel_tree = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        const float df = std::fabs(got[i] - ref[i]);
        md_tree  = std::max(md_tree, df);
        rel_tree = std::max(rel_tree, df / std::max(1.0f, std::fabs(ref[i])));
    }
    if (rel_tree > 2.5e-3f) {
        std::fprintf(stderr, "FAIL ragged_sparse_attn_parity (DSA-04 WMMA tree vmask): max_diff=%.9g max_rel=%.9g\n", md_tree, rel_tree);
        std::exit(1);
    }

    // Latency microbenchmark (M=24, H=16, scrambled pages)
    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0)); CHECK_CUDA(cudaEventCreate(&e1));
    setenv("NEFON_DSV41_NO_RAGGED_WMMA", "1", 1);
    CHECK_CUDA(cudaEventRecord(e0, s));
    for (int it = 0; it < 20; ++it)
        launch_dsv41_ragged_sparse_attn_splitk(d_q, d_kv, d_sink, d_topk, kTopkStride, d_meta, 0, 0, M, H, D, W, scale, d_out_ref, d_scratch, s);
    CHECK_CUDA(cudaEventRecord(e1, s)); CHECK_CUDA(cudaEventSynchronize(e1));
    float ms_sc = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms_sc, e0, e1));
    unsetenv("NEFON_DSV41_NO_RAGGED_WMMA");
    CHECK_CUDA(cudaEventRecord(e0, s));
    for (int it = 0; it < 20; ++it)
        launch_dsv41_ragged_sparse_attn_splitk(d_q, d_kv, d_sink, d_topk, kTopkStride, d_meta, 0, 0, M, H, D, W, scale, d_out_rag, d_scratch, s);
    CHECK_CUDA(cudaEventRecord(e1, s)); CHECK_CUDA(cudaEventSynchronize(e1));
    float ms_wm = 0.0f; CHECK_CUDA(cudaEventElapsedTime(&ms_wm, e0, e1));
    cudaEventDestroy(e0); cudaEventDestroy(e1);

    for (int b = 0; b < B; ++b) { cudaFree(d_ring[b]); cudaFree(d_pt[b]); }
    cudaFree(d_codes); cudaFree(d_scales);
    cudaFree(d_q); cudaFree(d_kv); cudaFree(d_sink);
    cudaFree(d_out_rag); cudaFree(d_out_ref); cudaFree(d_scratch);
    cudaFree(d_topk); cudaFree(d_meta);
    std::printf("[PASS] test_ragged_sparse_attn_parity (B=4, M=24, scalar=0.0, DSA-04 WMMA=%.2e, tree=%.2e | %.3fms -> %.3fms, %.2fx)\n",
                max_diff_wmma, md_tree, ms_sc / 20.0f, ms_wm / 20.0f, ms_sc / std::max(0.001f, ms_wm));
}

static void test_flat_moe_resolve_t32(cudaStream_t s) {
    Dsv41DeviceWorkspace ws;
    ws.init_engine(0, 32, 32);
    ws.init_dev_moe();

    Dsv41DenseLayerWeights lw;
    lw.layer_id = 0;
    lw.num_experts = 128;
    lw.expert_layout.in_features = 5120;
    lw.expert_layout.inter_features = 640;
    lw.expert_layout.bits_w1 = 4;
    lw.expert_layout.bits_w3 = 4;
    lw.expert_layout.bits_w2 = 4;
    lw.expert_layout.off_w1_tr = 0;
    lw.expert_layout.off_w1_suh = 64;
    lw.expert_layout.off_w1_svh = 128;
    lw.expert_layout.off_w3_tr = 256;
    lw.expert_layout.off_w3_suh = 320;
    lw.expert_layout.off_w3_svh = 384;
    lw.expert_layout.off_w2_tr = 512;
    lw.expert_layout.off_w2_suh = 576;
    lw.expert_layout.off_w2_svh = 640;
    lw.expert_vram_ptrs.assign(128, nullptr);

    // Mark experts 0..99 as resident (fake non-null pointers), 100..127 as cold (nullptr)
    std::vector<const uint8_t*> h_ptrs(Dsv41GpuExpertLru::kMaxExperts, nullptr);
    std::vector<uint8_t> h_stat(Dsv41GpuExpertLru::kMaxExperts, 1);
    for (int e = 0; e < 100; ++e) {
        h_ptrs[e] = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(0x10000 + e * 0x1000));
        lw.expert_vram_ptrs[e] = h_ptrs[e];
    }
    CHECK_CUDA(cudaMemcpy(ws.d_expert_ptrs, h_ptrs.data(), h_ptrs.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(ws.d_expert_is_static, h_stat.data(), h_stat.size(), cudaMemcpyHostToDevice));
    *ws.h_exact_prefix = 32;
    CHECK_CUDA(cudaMemcpy(ws.d_exact_prefix, ws.h_exact_prefix, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Build T=32, top_k=6 (192 routes):
    // Expert 0 hit by 19 tokens (chunks: 8 + 8 + 3)
    // Expert 1 hit by 16 tokens (chunks: 8 + 8)
    // Expert 105 (cold) hit by 10 tokens
    // Remaining routes spread across resident & cold experts
    constexpr int T = 32, K = 6;
    std::vector<int32_t> h_idx(T * K);
    std::vector<float> h_w(T * K);
    int expected_res_rows = 0, expected_miss_rows = 0;
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            int e = 0;
            if (k == 0 && t < 19) e = 0;
            else if (k == 1 && t < 16) e = 1;
            else if (k == 2 && t < 10) e = 105; // cold
            else if (k == 5 && t >= 28) e = 110 + (t - 28); // cold
            else e = 2 + ((t * 7 + k * 13) % 90);
            h_idx[t * K + k] = e;
            h_w[t * K + k] = 0.1f + 0.01f * static_cast<float>(t * K + k);
            if (e < 100) ++expected_res_rows;
            else ++expected_miss_rows;
        }
    }

    int32_t* d_idx = nullptr;
    float* d_w = nullptr;
    CHECK_CUDA(cudaMalloc(&d_idx, h_idx.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice));

    if (!dsv41_moe_dev_eligible(ws, lw, false, T, K)) {
        std::fprintf(stderr, "FAIL dsv41_moe_dev_eligible returned false for T=32, K=6\n");
        std::exit(1);
    }
    launch_dsv41_moe_dev_resolve(ws, lw, false, 0, nullptr, d_idx, d_w, T, 5120, 640, K, s);
    CHECK_CUDA(cudaStreamSynchronize(s));

    Dsv41DevMoePlan h_plan{};
    Dsv41DevMoeMiss h_miss{};
    CHECK_CUDA(cudaMemcpy(&h_plan, ws.d_moe_plan, sizeof(h_plan), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&h_miss, ws.d_moe_miss, sizeof(h_miss), cudaMemcpyDeviceToHost));

    CHECK_EQ(h_plan.flat_op.total_rows, expected_res_rows, "flat_op.total_rows");
    CHECK_EQ(h_miss.miss_off[h_miss.miss_cnt], expected_miss_rows, "miss total rows");
    CHECK_EQ(h_miss.miss_cnt, 5, "miss_cnt (exp 105 + 110..113)");

    int sum_mc = 0;
    int exp0_chunks = 0, exp0_rows = 0;
    const uint16_t* exp0_w1 = reinterpret_cast<const uint16_t*>(h_ptrs[0]);
    for (int fi = 0; fi < h_plan.flat_op.num_exp; ++fi) {
        const int mc = h_plan.flat_op.m_cnt[fi];
        if (mc <= 0 || mc > 8) {
            std::fprintf(stderr, "FAIL chunk %d has invalid m_cnt=%d (must be 1..8)\n", fi, mc);
            std::exit(1);
        }
        sum_mc += mc;
        if (h_plan.flat_op.w1_tr[fi] == exp0_w1) {
            ++exp0_chunks;
            exp0_rows += mc;
        }
    }
    CHECK_EQ(sum_mc, expected_res_rows, "sum(m_cnt) == total_rows");
    CHECK_EQ(exp0_chunks, 3, "expert 0 split into 3 chunks (8+8+3)");
    CHECK_EQ(exp0_rows, 19, "expert 0 total rows == 19");

    cudaFree(d_idx); cudaFree(d_w);
    ws.release();
    std::printf("[PASS] test_flat_moe_resolve_t32 (T=32, R=192, chunks<=8, exp0=8+8+3, miss=5)\n");
}


static void test_ptr_patch_coalesce_order(cudaStream_t s) {
    Dsv41DeviceWorkspace ws;
    ws.init_engine(0, 64, 64);
    ws.init_dev_moe();

    constexpr int kML = Dsv41GpuExpertLru::kMaxLayers;
    constexpr int kME = Dsv41GpuExpertLru::kMaxExperts;
    std::vector<const uint8_t*> expected(kML * kME, nullptr);

    auto apply = [&](int li, int e, const uint8_t* ptr) {
        ws.queue_ptr_patch(li, e, ptr, s);
        expected[li * kME + e] = ptr;
    };

    // Rapid insert -> evict -> re-insert -> evict on overlapping indices across multiple flush boundaries (> 128)
    for (int step = 0; step < 260; ++step) {
        const int li = (step * 7) % 40;
        const int e  = (step * 13) % 64;
        const uint8_t* p1 = reinterpret_cast<const uint8_t*>(0x100000ULL + static_cast<uintptr_t>(step) * 0x1000ULL);
        apply(li, e, p1);
        if ((step % 3) == 0) {
            apply(li, e, nullptr); // evict immediately in same batch
        } else if ((step % 5) == 0) {
            apply(li, e, nullptr);
            apply(li, e, p1 + 0x400); // evict then re-insert in same batch
        }
    }
    // Cross-order race case: insert early, evict late in same unflushed batch (exact warm_cache race!)
    for (int k = 0; k < 40; ++k) {
        apply(4, k, reinterpret_cast<const uint8_t*>(0x900000ULL + static_cast<uintptr_t>(k) * 0x1000ULL));
    }
    for (int k = 0; k < 40; k += 2) {
        apply(4, k, nullptr);
    }
    ws.flush_ptr_patches(s);
    CHECK_CUDA(cudaStreamSynchronize(s));

    std::vector<const uint8_t*> got(kML * kME, nullptr);
    CHECK_CUDA(cudaMemcpy(got.data(), ws.d_expert_ptrs, got.size() * sizeof(const uint8_t*), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < expected.size(); ++i) {
        if (got[i] != expected[i]) {
            std::fprintf(stderr, "FAIL ptr_patch idx=%zu (li=%zu e=%zu): got=%p expected=%p\n",
                         i, i / kME, i % kME, (const void*)got[i], (const void*)expected[i]);
            std::exit(1);
        }
    }
    ws.release();
    std::printf("[PASS] test_ptr_patch_coalesce_order (260 mixed ops + 40 cross-order insert/evict, 0 races)\n");
}

static void test_hc_mix_tiled_parity(cudaStream_t s) {
    constexpr int H = 5120, hc = 4, hcdim = H * hc;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<float> h_fn(24 * hcdim), h_scale = {0.5f, 0.7f, 0.6f}, h_base(24);
    for (float& v : h_fn) v = dist(rng);
    for (float& v : h_base) v = dist(rng) * 0.2f;

    float *d_fn = nullptr, *d_sc = nullptr, *d_bs = nullptr, *d_scr = nullptr;
    CHECK_CUDA(cudaMalloc(&d_fn, h_fn.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sc, h_scale.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_bs, h_base.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_scr, 16ULL << 20));
    CHECK_CUDA(cudaMemcpy(d_fn, h_fn.data(), h_fn.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sc, h_scale.data(), h_scale.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_bs, h_base.data(), h_base.size() * sizeof(float), cudaMemcpyHostToDevice));

    const int Ts[4] = {17, 69, 512, 4096};
    for (int ti = 0; ti < 4; ++ti) {
        const int T = Ts[ti];
        std::vector<float> hh(static_cast<size_t>(T) * hcdim);
        for (float& v : hh) v = dist(rng);
        float *d_h = nullptr, *d_p0 = nullptr, *d_o0 = nullptr, *d_c0 = nullptr;
        float *d_p1 = nullptr, *d_o1 = nullptr, *d_c1 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_h, hh.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_p0, T * hc * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_o0, T * hc * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_c0, T * hc * hc * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_p1, T * hc * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_o1, T * hc * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_c1, T * hc * hc * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_h, hh.data(), hh.size() * sizeof(float), cudaMemcpyHostToDevice));

        // Reference: d_mix_scratch=nullptr -> direct k_dsv41_hc_mix_split
        launch_dsv41_hc_mix_split(d_h, d_fn, d_sc, d_bs, 1e-6f, 1e-4f, 20, T, H, hc, d_p0, d_o0, d_c0, s, nullptr);
        // Fast T-tiled path: d_mix_scratch=d_scr
        launch_dsv41_hc_mix_split(d_h, d_fn, d_sc, d_bs, 1e-6f, 1e-4f, 20, T, H, hc, d_p1, d_o1, d_c1, s, d_scr);
        CHECK_CUDA(cudaStreamSynchronize(s));

        auto max_diff_buf = [&](const float* a, const float* b, size_t n) {
            std::vector<float> ha(n), hb(n);
            CHECK_CUDA(cudaMemcpy(ha.data(), a, n * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(hb.data(), b, n * sizeof(float), cudaMemcpyDeviceToHost));
            float md = 0.0f;
            for (size_t i = 0; i < n; ++i) md = std::max(md, std::fabs(ha[i] - hb[i]));
            return md;
        };
        const float dp = max_diff_buf(d_p0, d_p1, static_cast<size_t>(T) * hc);
        const float do_ = max_diff_buf(d_o0, d_o1, static_cast<size_t>(T) * hc);
        const float dc = max_diff_buf(d_c0, d_c1, static_cast<size_t>(T) * hc * hc);
        const float md = std::max(dp, std::max(do_, dc));
        if (md > 5e-5f) {
            std::fprintf(stderr, "FAIL hc_mix_tiled T=%d max_diff=%.3e\n", T, md);
            std::exit(1);
        }
        cudaEvent_t e0, e1, e2;
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
        const int reps = (T >= 4096) ? 5 : 20;
        cudaEventRecord(e0, s);
        for (int r = 0; r < reps; ++r)
            launch_dsv41_hc_mix_split(d_h, d_fn, d_sc, d_bs, 1e-6f, 1e-4f, 20, T, H, hc, d_p0, d_o0, d_c0, s, nullptr);
        cudaEventRecord(e1, s);
        for (int r = 0; r < reps; ++r)
            launch_dsv41_hc_mix_split(d_h, d_fn, d_sc, d_bs, 1e-6f, 1e-4f, 20, T, H, hc, d_p1, d_o1, d_c1, s, d_scr);
        cudaEventRecord(e2, s);
        cudaEventSynchronize(e2);
        float ms_ref = 0.0f, ms_fast = 0.0f;
        cudaEventElapsedTime(&ms_ref, e0, e1);
        cudaEventElapsedTime(&ms_fast, e1, e2);
        std::printf("[PASS] test_hc_mix_tiled T=%4d max_diff=%.2e | ref=%.3fms -> tiled=%.3fms (%.2fx)\n",
                    T, md, ms_ref / reps, ms_fast / reps, ms_ref / std::max(1e-4f, ms_fast));
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
        cudaFree(d_h); cudaFree(d_p0); cudaFree(d_o0); cudaFree(d_c0);
        cudaFree(d_p1); cudaFree(d_o1); cudaFree(d_c1);
    }
    cudaFree(d_fn); cudaFree(d_sc); cudaFree(d_bs); cudaFree(d_scr);
}

static void test_watermark_ephemeral_lru() {
    Dsv41GpuExpertLru lru;
    constexpr size_t kSlotB = 64 * 1024; // 64 KiB synthetic slot
    lru.init(0, 16 * kSlotB, kSlotB);    // 16 base slots
    CHECK_EQ(lru.base_capacity, 16, "base_capacity");

    // Simulate b.h tail [6 MiB .. 10 MiB) with 80 KiB/row
    uint8_t* d_ephem = nullptr;
    constexpr size_t kKeepB = 6ULL << 20;
    constexpr size_t kTailB = 4ULL << 20; // 64 ephemeral slots
    constexpr size_t kRowB  = 80 * 1024;
    CHECK_CUDA(cudaMalloc(&d_ephem, kTailB));
    const int n_add = lru.add_ephemeral_region(0, d_ephem, kTailB, kKeepB, kRowB, 64, 0);
    CHECK_EQ(n_add, 64, "added ephemeral slots");
    lru.finalize_ephemeral_order();
    // Sorted descending: slot 16 has highest safe_m (~127), slot 79 has lowest safe_m (76)
    bool ev = false;
    lru.restrict_ephemeral_for_m(64, &ev);
    CHECK_EQ(lru.capacity, 80, "full decode capacity @ M=64");
    CHECK_EQ(ev ? 1 : 0, 0, "no eviction on initial open");

    // Populate all 80 slots (layers 0..1)
    for (int i = 0; i < 80; ++i) {
        const int sl = lru.acquire_slot(i / 40, i % 40);
        if (sl < 0) { std::fprintf(stderr, "FAIL acquire_slot %d\n", i); std::exit(1); }
    }
    // Micro-prefill M=48 (<=64) -> MUST return false (0 evictions, full 80 capacity!)
    const bool ch48 = lru.restrict_ephemeral_for_m(48, &ev);
    CHECK_EQ(ch48 ? 1 : 0, 0, "M=48 zero-change fastpath");
    CHECK_EQ(lru.capacity, 80, "M=48 keeps all 80 slots");

    // Partial prefill M=100 -> slots with safe_m >= 100 survive; slots with safe_m < 100 evict!
    const bool ch100 = lru.restrict_ephemeral_for_m(100, &ev);
    CHECK_EQ(ch100 ? 1 : 0, 1, "M=100 shrinks watermark");
    CHECK_EQ(ev ? 1 : 0, 1, "M=100 evicts overlapping tail");
    const int cap100 = lru.capacity;
    if (!(cap100 > 16 && cap100 < 80)) {
        std::fprintf(stderr, "FAIL expected 16 < cap100(%d) < 80\n", cap100);
        std::exit(1);
    }
    int hits_surv = 0;
    for (int i = 0; i < 80; ++i) {
        if (lru.touch_slot(i / 40, i % 40) >= 0) ++hits_surv;
    }
    CHECK_EQ(hits_surv, cap100, "100% of slots < cap100 survived intact");

    // Re-expand back to decode M=16 -> 0 additional evictions, all cap100 experts still resident!
    const bool ch16 = lru.restrict_ephemeral_for_m(16, &ev);
    CHECK_EQ(ch16 ? 1 : 0, 1, "M=16 re-opens full capacity");
    CHECK_EQ(ev ? 1 : 0, 0, "M=16 evicts nothing on expand");
    CHECK_EQ(lru.capacity, 80, "M=16 capacity restored to 80");
    int hits_after = 0;
    for (int i = 0; i < 80; ++i) {
        if (lru.touch_slot(i / 40, i % 40) >= 0) ++hits_after;
    }
    CHECK_EQ(hits_after, cap100, "surviving experts preserved across prefill->decode expand");

    lru.release(0);
    cudaFree(d_ephem);
    std::printf("[PASS] test_watermark_ephemeral_lru (M<=64 0-evict, M=100 partial %d/80 kept, M=16 lossless expand)\n", cap100);
}

static void test_engram_rank1_and_fast_rope_bitexact(cudaStream_t s) {
    // 1. V9-05: 0-ULP bit-exactness of Rank-1 Engram (owner pack_delta + peer add_delta == full h broadcast)
    {
        cublasHandle_t cb = nullptr;
        cublasCreate(&cb);
        constexpr int T = 19, H = 5120, hc = 4;
        std::mt19937 rng(20270102u);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

        std::vector<uint8_t> h_codes(static_cast<size_t>(T) * 24 * 256);
        std::vector<uint8_t> h_scales(static_cast<size_t>(T) * 24 * 8);
        for (auto& c : h_codes)  c = static_cast<uint8_t>(rng() & 0x7Fu);
        for (auto& e : h_scales) e = static_cast<uint8_t>(124 + (rng() % 6));

        std::vector<half> h_wkv((hc + 1) * H * 6144);
        for (auto& w : h_wkv) w = __float2half(dist(rng) * 0.05f);
        std::vector<float> h_qk(hc * H);
        for (auto& q : h_qk) q = dist(rng);
        std::vector<float> h_init(static_cast<size_t>(T) * hc * H);
        for (auto& x : h_init) x = dist(rng);

        Dsv41EngramLayerWeights ew{};
        ew.present = true;
        CHECK_CUDA(cudaMalloc(const_cast<half**>(&ew.wkv), h_wkv.size() * sizeof(half)));
        CHECK_CUDA(cudaMalloc(const_cast<float**>(&ew.qk_prod), h_qk.size() * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(const_cast<half*>(ew.wkv), h_wkv.data(), h_wkv.size() * sizeof(half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(const_cast<float*>(ew.qk_prod), h_qk.data(), h_qk.size() * sizeof(float), cudaMemcpyHostToDevice));

        uint8_t *d_codes = nullptr, *d_scales = nullptr;
        half *d_e16 = nullptr;
        float *d_kv = nullptr, *d_href = nullptr, *d_hown = nullptr, *d_hpeer = nullptr, *d_delta = nullptr;
        CHECK_CUDA(cudaMalloc(&d_codes,  h_codes.size()));
        CHECK_CUDA(cudaMalloc(&d_scales, h_scales.size()));
        CHECK_CUDA(cudaMalloc(&d_e16,    static_cast<size_t>(T) * 6144 * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&d_kv,     static_cast<size_t>(T) * (hc + 1) * H * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_href,   h_init.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_hown,   h_init.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_hpeer,  h_init.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_delta,  static_cast<size_t>(T) * (H + hc) * sizeof(float)));

        CHECK_CUDA(cudaMemcpy(d_codes,  h_codes.data(),  h_codes.size(),  cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_scales, h_scales.data(), h_scales.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_href,   h_init.data(),   h_init.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_hown,   h_init.data(),   h_init.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_hpeer,  h_init.data(),   h_init.size() * sizeof(float), cudaMemcpyHostToDevice));

        launch_dsv41_engram_apply(cb, ew, d_codes, d_scales, d_e16, d_kv, d_href, 1e-6f, T, H, hc, s);
        launch_dsv41_engram_apply_pack_delta(
            cb, ew, d_codes, d_scales, d_e16, d_kv,
            d_hown, d_delta, d_delta + static_cast<size_t>(T) * H,
            1e-6f, T, H, hc, s);
        launch_dsv41_engram_add_delta(
            d_hpeer, d_delta, d_delta + static_cast<size_t>(T) * H,
            T, H, hc, s);
        CHECK_CUDA(cudaStreamSynchronize(s));

        std::vector<uint32_t> u_ref(h_init.size()), u_own(h_init.size()), u_peer(h_init.size());
        CHECK_CUDA(cudaMemcpy(u_ref.data(),  d_href,  h_init.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(u_own.data(),  d_hown,  h_init.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(u_peer.data(), d_hpeer, h_init.size() * 4, cudaMemcpyDeviceToHost));
        size_t mm_own = 0, mm_peer = 0;
        for (size_t i = 0; i < u_ref.size(); ++i) {
            if (u_own[i] != u_ref[i]) ++mm_own;
            if (u_peer[i] != u_ref[i]) ++mm_peer;
        }
        CHECK_EQ(static_cast<int>(mm_own),  0, "Engram owner pack_delta 0-ULP bit-exact");
        CHECK_EQ(static_cast<int>(mm_peer), 0, "Engram peer add_delta 0-ULP bit-exact");

        cudaFree(const_cast<half*>(ew.wkv)); cudaFree(const_cast<float*>(ew.qk_prod));
        cudaFree(d_codes); cudaFree(d_scales); cudaFree(d_e16); cudaFree(d_kv);
        cudaFree(d_href); cudaFree(d_hown); cudaFree(d_hpeer); cudaFree(d_delta);
        cublasDestroy(cb);
    }

    // 2. V9-07: 0-ULP bit-exactness of multi-head shared-sincos RoPE-64 + o_attn_finish_pos_f16 (both decode T=5 & prefill T=128, nh_r=24)
    {
        float2* d_rope = nullptr;
        CHECK_CUDA(cudaMalloc(&d_rope, 32 * sizeof(float2)));
        launch_dsv41_init_rope_table(d_rope, 65536, 64, 4096, 10000.0f, 40.0f, 32.0f, 1.0f, s);
        std::mt19937 rng(424242u);
        std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

        for (int T : {5, 128}) {
            constexpr int nh_r = 24, D = 512;
            const size_t n = static_cast<size_t>(T) * nh_r * D;
            std::vector<float> hx(n);
            for (float& v : hx) v = dist(rng);
            std::vector<int32_t> hpos(T);
            for (int t = 0; t < T; ++t) hpos[t] = 1337 + t * 3;

            float *d_q_ref = nullptr, *d_q_fast = nullptr, *d_o_in = nullptr, *d_o_ref_x = nullptr;
            half *d_of16_ref = nullptr, *d_of16_fast = nullptr;
            int32_t* d_pos = nullptr;
            CHECK_CUDA(cudaMalloc(&d_q_ref,     n * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_q_fast,    n * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_o_in,      n * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_o_ref_x,   n * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_of16_ref,  n * sizeof(half)));
            CHECK_CUDA(cudaMalloc(&d_of16_fast, n * sizeof(half)));
            CHECK_CUDA(cudaMalloc(&d_pos,       T * sizeof(int32_t)));

            CHECK_CUDA(cudaMemcpy(d_q_ref,   hx.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_q_fast,  hx.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_o_in,    hx.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_o_ref_x, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_pos,   hpos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

            // Reference q RoPE: call 1 token at a time with vpp=1? No: pass pos_step=2 then divide? Better: call per-head vpp=1 with explicit pos!
            for (int t = 0; t < T; ++t) {
                for (int h = 0; h < nh_r; ++h) {
                    launch_dsv41_finish_pos(
                        d_q_ref + static_cast<size_t>(t * nh_r + h) * D, nullptr, 0.0f,
                        1, D, 64, reinterpret_cast<const float*>(d_rope), nullptr, hpos[t], 1, 1, false,
                        Dsv41QuantMode::NONE, nullptr, s);
                    launch_dsv41_finish_pos(
                        d_o_ref_x + static_cast<size_t>(t * nh_r + h) * D, nullptr, 0.0f,
                        1, D, 64, reinterpret_cast<const float*>(d_rope), nullptr, hpos[t], 1, 1, true,
                        Dsv41QuantMode::FP8_E4M3, d_of16_ref + static_cast<size_t>(t * nh_r + h) * D, s);
                }
            }
            // Fast multi-head RoPE & fast o_attn_finish_pos_f16:
            launch_dsv41_finish_pos(
                d_q_fast, nullptr, 0.0f, T * nh_r, D, 64,
                reinterpret_cast<const float*>(d_rope), d_pos, 0, nh_r, 1, false,
                Dsv41QuantMode::NONE, nullptr, s);
            launch_dsv41_o_attn_finish_pos_f16(
                d_o_in, T, nh_r, D, 64,
                reinterpret_cast<const float*>(d_rope), d_pos, 0, d_of16_fast, s);
            CHECK_CUDA(cudaStreamSynchronize(s));

            std::vector<uint32_t> q_ref(n), q_fast(n);
            std::vector<uint16_t> o_ref(n), o_fast(n);
            CHECK_CUDA(cudaMemcpy(q_ref.data(),  d_q_ref,     n * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(q_fast.data(), d_q_fast,    n * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(o_ref.data(),  d_of16_ref,  n * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(o_fast.data(), d_of16_fast, n * 2, cudaMemcpyDeviceToHost));
            size_t mm_q = 0, mm_o = 0;
            for (size_t i = 0; i < n; ++i) {
                if (q_ref[i] != q_fast[i]) ++mm_q;
                if (o_ref[i] != o_fast[i]) ++mm_o;
            }
            CHECK_EQ(static_cast<int>(mm_q), 0, "multi-head shared-sincos q RoPE-64 0-ULP bit-exact");
            CHECK_EQ(static_cast<int>(mm_o), 0, "o_attn_finish_pos_f16 0-ULP bit-exact");

            // V9-09: Verify slice_major_8h=true + tail Row-0 duplication (t_stride = T + 3, og_r = nh_r / 8 = 3)
            const int t_stride = T + 3;
            const size_t n_pad = static_cast<size_t>(t_stride) * nh_r * D;
            half* d_of16_slice = nullptr;
            CHECK_CUDA(cudaMalloc(&d_of16_slice, n_pad * sizeof(half)));
            CHECK_CUDA(cudaMemsetAsync(d_of16_slice, 0x5A, n_pad * sizeof(half), s));
            launch_dsv41_o_attn_finish_pos_f16(
                d_o_in, T, nh_r, D, 64,
                reinterpret_cast<const float*>(d_rope), d_pos, 0, d_of16_slice, s,
                /*slice_major_8h=*/true, t_stride);
            CHECK_CUDA(cudaStreamSynchronize(s));
            std::vector<uint16_t> o_slice(n_pad);
            CHECK_CUDA(cudaMemcpy(o_slice.data(), d_of16_slice, n_pad * 2, cudaMemcpyDeviceToHost));
            size_t mm_sl = 0;
            for (int g = 0; g < (nh_r >> 3); ++g) {
                for (int t = 0; t < t_stride; ++t) {
                    const int t_eff = (t < T) ? t : 0;
                    for (int hl = 0; hl < 8; ++hl) {
                        const int h = g * 8 + hl;
                        for (int d = 0; d < D; ++d) {
                            const uint16_t got = o_slice[((static_cast<size_t>(g) * t_stride + t) * 8 + hl) * D + d];
                            const uint16_t exp = o_ref[static_cast<size_t>(t_eff * nh_r + h) * D + d];
                            if (got != exp) ++mm_sl;
                        }
                    }
                }
            }
            CHECK_EQ(static_cast<int>(mm_sl), 0, "o_attn_finish_pos_f16 slice_major_8h + row0-dup 0-ULP bit-exact");
            cudaFree(d_of16_slice);

            cudaFree(d_q_ref); cudaFree(d_q_fast); cudaFree(d_o_in); cudaFree(d_o_ref_x);
            cudaFree(d_of16_ref); cudaFree(d_of16_fast); cudaFree(d_pos);
        }
        cudaFree(d_rope);
    }
    std::printf("[PASS] test_engram_rank1_and_fast_rope_bitexact (Engram 4x Rank-1 + RoPE64/o_attn_f16 0-ULP exact)\n");
}

static void test_merge_2way_and_tp4_pairs_bitexact(cudaStream_t s) {
    constexpr int T = 6;
    constexpr int K = 512;
    auto i2f = [](int32_t v) -> float {
        float f = 0.0f;
        std::memcpy(&f, &v, sizeof(float));
        return f;
    };
    auto f2i = [](float f) -> int32_t {
        int32_t v = 0;
        std::memcpy(&v, &f, sizeof(int32_t));
        return v;
    };

    // 4 shards [4, T, 2*K] for shared prefix [0..12288) + 1 tail [T, 2*K] for [12288..12600) (partial < K!)
    std::vector<float> h_gath(4 * T * 2 * K);
    std::vector<float> h_tail(T * 2 * K);
    std::vector<std::vector<std::pair<float, int32_t>>> all_cands(T);
    uint64_t rng = 0xD54199AA5511ULL;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return static_cast<uint32_t>(rng);
    };

    for (int sr = 0; sr < 4; ++sr) {
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < K; ++j) {
                const int32_t gi = sr * 3072 + j * 3 + (t % 3);
                const float sc = static_cast<float>(static_cast<int>(next_u32() % 200000) - 100000) * 1e-3f + gi * 1e-7f;
                h_gath[((sr * T + t) * K + j) * 2 + 0] = sc;
                h_gath[((sr * T + t) * K + j) * 2 + 1] = i2f(gi);
                all_cands[t].push_back({sc, gi});
            }
        }
    }
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < K; ++j) {
            float* dst = &h_tail[(t * K + j) * 2];
            if (j < 180) {
                const int32_t gi = 12288 + j;
                const float sc = static_cast<float>(static_cast<int>(next_u32() % 220000) - 90000) * 1e-3f + gi * 1e-7f;
                dst[0] = sc;
                dst[1] = i2f(gi);
                all_cands[t].push_back({sc, gi});
            } else {
                dst[0] = -1e30f;
                dst[1] = i2f(-1);
            }
        }
    }

    float *d_gath = nullptr, *d_sh_pairs = nullptr, *d_tail = nullptr;
    int32_t *d_out_idx = nullptr, *d_out_sh_only = nullptr;
    CHECK_CUDA(cudaMalloc(&d_gath, h_gath.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sh_pairs, T * 2 * K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_tail, h_tail.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_idx, T * K * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out_sh_only, T * K * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpyAsync(d_gath, h_gath.data(), h_gath.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    CHECK_CUDA(cudaMemcpyAsync(d_tail, h_tail.data(), h_tail.size() * sizeof(float), cudaMemcpyHostToDevice, s));

    launch_dsv41_merge_tp4_topk(d_gath, T, K, nullptr, nullptr, 0, 0, s, d_sh_pairs);
    launch_dsv41_merge_2way_topk(d_sh_pairs, nullptr, T, K, d_out_sh_only, nullptr, 0, 0, s);
    launch_dsv41_merge_2way_topk(d_sh_pairs, d_tail, T, K, d_out_idx, nullptr, 0, 0, s);
    CHECK_CUDA(cudaStreamSynchronize(s));

    std::vector<float> h_sh_pairs(T * 2 * K);
    std::vector<int32_t> h_out(T * K), h_sh_only(T * K);
    CHECK_CUDA(cudaMemcpy(h_sh_pairs.data(), d_sh_pairs, h_sh_pairs.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out_idx, h_out.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sh_only.data(), d_out_sh_only, h_sh_only.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    for (int t = 0; t < T; ++t) {
        std::vector<int32_t> s1, s2;
        for (int j = 0; j < K; ++j) {
            s1.push_back(f2i(h_sh_pairs[(t * K + j) * 2 + 1]));
            s2.push_back(h_sh_only[t * K + j]);
        }
        std::sort(s1.begin(), s1.end());
        std::sort(s2.begin(), s2.end());
        CHECK_EQ(static_cast<int>(s1 == s2), 1, "2-way null-tail unpack 0-ULP exact");

        std::sort(all_cands[t].begin(), all_cands[t].end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        std::vector<int32_t> exp_ids(K), got_ids(K);
        for (int j = 0; j < K; ++j) {
            exp_ids[j] = all_cands[t][j].second;
            got_ids[j] = h_out[t * K + j];
        }
        std::sort(exp_ids.begin(), exp_ids.end());
        std::sort(got_ids.begin(), got_ids.end());
        CHECK_EQ(static_cast<int>(exp_ids == got_ids), 1, "Shared-Prefix Cascade 4-way + 2-way Top-512 0-ULP exact");
    }

    cudaFree(d_gath); cudaFree(d_sh_pairs); cudaFree(d_tail); cudaFree(d_out_idx); cudaFree(d_out_sh_only);
    std::printf("[PASS] test_merge_2way_and_tp4_pairs_bitexact (4-way + 2-way Cascade Top-512 0-ULP exact)\n");
}

static void test_dspark_bidir_ring_attn_bitexact(cudaStream_t s) {
    constexpr int T = 5, H = 24, D = 512, W = 128;
    constexpr int p0 = 317, ds_pos = 317; // wraps circularly around W=128!
    const int ring_start = std::max(0, p0 - W);
    const int n_ring = std::max(0, std::min(p0, ds_pos) - ring_start);
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    std::vector<float> h_q(T * H * D), h_kv(T * D), h_ring(W * D), h_sink(H);
    uint64_t rng = 0x5A17BEEF1234ULL;
    auto rf = [&]() -> float {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return static_cast<float>(static_cast<int>(rng % 2001) - 1000) * 1e-3f;
    };
    for (float& v : h_q) v = rf();
    for (float& v : h_kv) v = rf();
    for (float& v : h_ring) v = rf();
    for (float& v : h_sink) v = rf();

    float *d_q = nullptr, *d_kv = nullptr, *d_ring = nullptr, *d_allkv = nullptr, *d_sink = nullptr;
    float *d_out_ref = nullptr, *d_out_meta = nullptr, *d_out_direct = nullptr;
    Dsv41DsparkGraphMeta* d_meta = nullptr;
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kv, h_kv.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ring, h_ring.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_allkv, (W + T) * D * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sink, h_sink.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_ref, h_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_meta, h_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_direct, h_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_meta, sizeof(Dsv41DsparkGraphMeta)));

    CHECK_CUDA(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    CHECK_CUDA(cudaMemcpyAsync(d_kv, h_kv.data(), h_kv.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    CHECK_CUDA(cudaMemcpyAsync(d_ring, h_ring.data(), h_ring.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    CHECK_CUDA(cudaMemcpyAsync(d_sink, h_sink.data(), h_sink.size() * sizeof(float), cudaMemcpyHostToDevice, s));

    Dsv41DsparkGraphMeta hm{};
    hm.p0 = p0; hm.dspark_pos = ds_pos; hm.ring_kv[1] = d_ring;
    CHECK_CUDA(cudaMemcpyAsync(d_meta, &hm, sizeof(hm), cudaMemcpyHostToDevice, s));

    // Reference: gather_ring + memcpy + sparse_attn_ex
    launch_dsv41_gather_ring(d_ring, d_allkv, ring_start, n_ring, D, W, s);
    CHECK_CUDA(cudaMemcpyAsync(d_allkv + static_cast<size_t>(n_ring) * D, d_kv, T * D * sizeof(float), cudaMemcpyDeviceToDevice, s));
    launch_dsv41_sparse_attn_ex(d_q, d_allkv, nullptr, d_sink, nullptr, 0, T, H, D, 0, 0, n_ring + T, scale, d_out_ref, false, n_ring + T, s);

    // Direct-ring via d_meta (CUDA-Graph mode) and via direct pointer (batched mode)
    launch_dsv41_dspark_bidir_ring_attn(d_q, d_kv, d_sink, d_meta, 1, nullptr, 0, 0, T, H, D, W, scale, d_out_meta, s);
    launch_dsv41_dspark_bidir_ring_attn(d_q, d_kv, d_sink, nullptr, 1, d_ring, p0, ds_pos, T, H, D, W, scale, d_out_direct, s);
    CHECK_CUDA(cudaStreamSynchronize(s));

    std::vector<uint32_t> o_ref(h_q.size()), o_meta(h_q.size()), o_dir(h_q.size());
    CHECK_CUDA(cudaMemcpy(o_ref.data(), d_out_ref, h_q.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(o_meta.data(), d_out_meta, h_q.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(o_dir.data(), d_out_direct, h_q.size() * 4, cudaMemcpyDeviceToHost));
    size_t mm_m = 0, mm_d = 0;
    for (size_t i = 0; i < o_ref.size(); ++i) {
        if (o_ref[i] != o_meta[i]) ++mm_m;
        if (o_ref[i] != o_dir[i])  ++mm_d;
    }
    CHECK_EQ(static_cast<int>(mm_m), 0, "DSpark direct-ring MTP attn (d_meta) 0-ULP bit-exact");
    CHECK_EQ(static_cast<int>(mm_d), 0, "DSpark direct-ring MTP attn (direct) 0-ULP bit-exact");

    cudaFree(d_q); cudaFree(d_kv); cudaFree(d_ring); cudaFree(d_allkv); cudaFree(d_sink);
    cudaFree(d_out_ref); cudaFree(d_out_meta); cudaFree(d_out_direct); cudaFree(d_meta);
    std::printf("[PASS] test_dspark_bidir_ring_attn_bitexact (Direct-Ring MTP Attn 0-ULP exact)\n");
}

int main() {
    CHECK_CUDA(cudaSetDevice(0));
    cudaStream_t s = nullptr;
    CHECK_CUDA(cudaStreamCreate(&s));
    test_ragged_ring_backup_restore(s);
    test_ragged_sparse_attn_parity(s);
    test_flat_moe_resolve_t32(s);
    test_ptr_patch_coalesce_order(s);
    test_hc_mix_tiled_parity(s);
    test_watermark_ephemeral_lru();
    test_engram_rank1_and_fast_rope_bitexact(s);
    test_merge_2way_and_tp4_pairs_bitexact(s);
    test_dspark_bidir_ring_attn_bitexact(s);
    CHECK_CUDA(cudaStreamDestroy(s));
    std::printf("ALL C07 RAGGED KERNEL TESTS PASSED!\n");
    return 0;
}
