// GPU unit test for clean zero-sync MTP fast draft primitives:
//   1. GPU BF16 embedding gather from a device token chain (device + zero-copy mapped host table).
//   2. Zero-sync fast argmax token chain vs step-by-step synced scalar baseline (draft_k = 1..5).
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "kernel_contract.cuh"
#include "sampler_248k.cuh"

using namespace hf;

namespace {

constexpr int kHidden = ModelConfig::HIDDEN_SIZE; // 2048
constexpr int kEmbedVocab = 96;
constexpr int kMaxChain = 6;

uint32_t g_rng = 0x1234ABCDu;
uint32_t next_u32() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}

bool check_embed_gather_chain(
    const char* label,
    const __nv_bfloat16* table_dev,
    const std::vector<__nv_bfloat16>& h_table,
    const int32_t* h_chain,
    int draft_k,
    int vocab
) {
    int32_t* d_chain = nullptr;
    __nv_bfloat16* d_out = nullptr;
    HF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_chain), kMaxChain * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_out),
                             static_cast<size_t>(draft_k) * kHidden * sizeof(__nv_bfloat16)));
    HF_CUDA_CHECK(cudaMemcpy(d_chain, h_chain, kMaxChain * sizeof(int32_t), cudaMemcpyHostToDevice));

    for (int k = 0; k < draft_k; ++k) {
        launch_mtp_embed_gather_bf16(
            table_dev, d_chain + k,
            d_out + static_cast<size_t>(k) * kHidden, vocab, 0);
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(0));

    std::vector<__nv_bfloat16> h_out(static_cast<size_t>(draft_k) * kHidden);
    HF_CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToHost));

    bool ok = true;
    for (int k = 0; k < draft_k; ++k) {
        int32_t tok = h_chain[k];
        if (tok < 0) tok = 0;
        if (tok >= vocab) tok = vocab - 1;
        if (std::memcmp(h_out.data() + static_cast<size_t>(k) * kHidden,
                        h_table.data() + static_cast<size_t>(tok) * kHidden,
                        kHidden * sizeof(__nv_bfloat16)) != 0) {
            std::fprintf(stderr, "  %s draft_k=%d row=%d token=%d gather mismatch\n",
                         label, draft_k, k, tok);
            ok = false;
        }
    }
    HF_CUDA_CHECK(cudaFree(d_chain));
    HF_CUDA_CHECK(cudaFree(d_out));
    std::printf("  embed_gather[%s] draft_k=%d %s\n", label, draft_k, ok ? "ok" : "FAIL");
    return ok;
}

bool test_embed_gather() {
    std::printf("[Test 1] GPU BF16 embed gather from device token chain\n");
    std::vector<__nv_bfloat16> h_table(static_cast<size_t>(kEmbedVocab) * kHidden);
    for (auto& x : h_table) {
        x = __float2bfloat16(static_cast<float>(static_cast<int>(next_u32() & 0xFFFFu) - 32768) / 32768.0f);
    }
    // Includes clamped out-of-range token IDs (matching launch_mtp_single_step clamp).
    const int32_t h_chain[kMaxChain] = {3, -1, kEmbedVocab + 9, 17, kEmbedVocab - 1, 5};

    bool ok = true;
    const size_t table_bytes = h_table.size() * sizeof(__nv_bfloat16);
    __nv_bfloat16* d_table = nullptr;
    HF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_table), table_bytes));
    HF_CUDA_CHECK(cudaMemcpy(d_table, h_table.data(), table_bytes, cudaMemcpyHostToDevice));
    for (int draft_k = 1; draft_k <= 5; ++draft_k) {
        ok &= check_embed_gather_chain("device", d_table, h_table, h_chain, draft_k, kEmbedVocab);
    }
    HF_CUDA_CHECK(cudaFree(d_table));

    // Zero-copy mapped host table (same setup the engine uses for HugePage embed_tokens).
    __nv_bfloat16* h_mapped = nullptr;
    if (cudaHostAlloc(reinterpret_cast<void**>(&h_mapped), table_bytes, cudaHostAllocMapped) != cudaSuccess) {
        (void)cudaGetLastError();
        std::printf("  embed_gather[mapped-host] skipped (cudaHostAllocMapped unavailable)\n");
    } else {
        std::memcpy(h_mapped, h_table.data(), table_bytes);
        __nv_bfloat16* d_mapped = nullptr;
        if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_mapped), h_mapped, 0) != cudaSuccess) {
            (void)cudaGetLastError();
            std::printf("  embed_gather[mapped-host] skipped (cudaHostGetDevicePointer unavailable)\n");
        } else {
            for (int draft_k = 1; draft_k <= 5; ++draft_k) {
                ok &= check_embed_gather_chain("mapped-host", d_mapped, h_table, h_chain, draft_k, kEmbedVocab);
            }
        }
        HF_CUDA_CHECK(cudaFreeHost(h_mapped));
    }
    return ok;
}

// Synthetic per-step logits generator: unique max computed from the current token chain.
__global__ __launch_bounds__(256)
void test_synth_step_logits_kernel(
    const int32_t* __restrict__ d_tok,
    int32_t tok_scalar,
    float* __restrict__ logits,
    int V,
    int step
) {
    const int tok = d_tok ? *d_tok : tok_scalar;
    for (int i = threadIdx.x; i < V; i += 256) {
        logits[i] = -2.0f - 1e-4f * static_cast<float>((i + step) % 23);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int win = (tok * 131 + step * 17 + 7) % V;
        logits[win] = 5.0f + 0.01f * static_cast<float>((tok + step) % 97);
    }
}

bool test_argmax_chain() {
    std::printf("[Test 2] fast argmax token chain (no sync) vs per-step sync baseline\n");
    constexpr int V = 8192;
    int32_t* d_fast = nullptr;
    int32_t* d_tmp = nullptr;
    float* d_logits = nullptr;
    HF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_fast), kMaxChain * sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_tmp), sizeof(int32_t)));
    HF_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_logits), static_cast<size_t>(V) * sizeof(float)));

    bool ok = true;
    for (int draft_k = 1; draft_k <= 5; ++draft_k) {
        const int32_t init_tok = 123 + draft_k * 37;
        int32_t h_expected[kMaxChain] = {};
        h_expected[0] = init_tok;
        for (int k = 0; k < draft_k; ++k) {
            h_expected[k + 1] = (h_expected[k] * 131 + k * 17 + 7) % V;
        }

        // Fast path: token chain stays on GPU, zero intermediate host sync.
        HF_CUDA_CHECK(cudaMemcpy(d_fast, &init_tok, sizeof(int32_t), cudaMemcpyHostToDevice));
        for (int k = 0; k < draft_k; ++k) {
            test_synth_step_logits_kernel<<<1, 256>>>(d_fast + k, 0, d_logits, V, k);
            launch_argmax_i32_vocab(d_logits, d_fast + k + 1, 1, V, 0);
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(0));
        int32_t h_fast[kMaxChain] = {};
        HF_CUDA_CHECK(cudaMemcpy(h_fast, d_fast, (draft_k + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost));

        // Baseline: each step syncs, reads token to host, passes scalar token to next step.
        int32_t h_slow[kMaxChain] = {};
        h_slow[0] = init_tok;
        int32_t cur_tok = init_tok;
        for (int k = 0; k < draft_k; ++k) {
            test_synth_step_logits_kernel<<<1, 256>>>(nullptr, cur_tok, d_logits, V, k);
            launch_argmax_i32_vocab(d_logits, d_tmp, 1, V, 0);
            HF_CUDA_CHECK(cudaStreamSynchronize(0));
            HF_CUDA_CHECK(cudaMemcpy(&cur_tok, d_tmp, sizeof(int32_t), cudaMemcpyDeviceToHost));
            h_slow[k + 1] = cur_tok;
        }

        int diffs = 0;
        for (int k = 0; k <= draft_k; ++k) {
            if (h_fast[k] != h_slow[k] || h_fast[k] != h_expected[k]) ++diffs;
        }
        const bool case_ok = (diffs == 0);
        std::printf("  argmax_chain draft_k=%d diffs=%d %s\n", draft_k, diffs, case_ok ? "ok" : "FAIL");
        ok &= case_ok;
    }

    HF_CUDA_CHECK(cudaFree(d_fast));
    HF_CUDA_CHECK(cudaFree(d_tmp));
    HF_CUDA_CHECK(cudaFree(d_logits));
    return ok;
}

} // namespace

int main() {
    HF_CUDA_CHECK(cudaSetDevice(0));
    bool ok = true;
    ok &= test_embed_gather();
    ok &= test_argmax_chain();
    if (!ok) {
        std::fprintf(stderr, "FAIL: test_mtp_fast_draft\n");
        return 1;
    }
    std::printf("PASS: test_mtp_fast_draft\n");
    return 0;
}
