#include "dsv41_vision.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace hf::dsv41;

static int test_size(int N, bool bench) {
    constexpr int H = 16;
    constexpr int D = 64;
    const size_t qkv_n = static_cast<size_t>(H) * N * D;
    const size_t out_n = static_cast<size_t>(N) * H * D;

    std::mt19937 rng(42 + N);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<__nv_bfloat16> hQ(qkv_n), hK(qkv_n), hV(qkv_n);
    for (size_t i = 0; i < qkv_n; ++i) {
        hQ[i] = __float2bfloat16_rn(dist(rng));
        hK[i] = __float2bfloat16_rn(dist(rng));
        hV[i] = __float2bfloat16_rn(dist(rng));
    }

    __nv_bfloat16 *dQ = nullptr, *dK = nullptr, *dV = nullptr, *dO_ref = nullptr, *dO_wmma = nullptr;
    cudaMalloc(&dQ, qkv_n * sizeof(__nv_bfloat16));
    cudaMalloc(&dK, qkv_n * sizeof(__nv_bfloat16));
    cudaMalloc(&dV, qkv_n * sizeof(__nv_bfloat16));
    cudaMalloc(&dO_ref, out_n * sizeof(__nv_bfloat16));
    cudaMalloc(&dO_wmma, out_n * sizeof(__nv_bfloat16));
    cudaMemcpy(dQ, hQ.data(), qkv_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(dK, hK.data(), qkv_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(dV, hV.data(), qkv_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

    cudaStream_t s = nullptr;
    cudaStreamCreate(&s);

    // Warmup + correctness
    launch_dsv41_vit_flash_attn_hd64(dQ, dK, dV, dO_ref, N, s, true);
    launch_dsv41_vit_flash_attn_hd64(dQ, dK, dV, dO_wmma, N, s, false);
    cudaStreamSynchronize(s);

    std::vector<__nv_bfloat16> hO_ref(out_n), hO_wmma(out_n);
    cudaMemcpy(hO_ref.data(), dO_ref, out_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
    cudaMemcpy(hO_wmma.data(), dO_wmma, out_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);

    double max_diff = 0.0, sum_sq = 0.0;
    for (size_t i = 0; i < out_n; ++i) {
        const double a = __bfloat162float(hO_ref[i]);
        const double b = __bfloat162float(hO_wmma[i]);
        const double d = std::fabs(a - b);
        if (d > max_diff) max_diff = d;
        sum_sq += d * d;
    }
    const double rms = std::sqrt(sum_sq / static_cast<double>(out_n));
    const bool ok = (max_diff <= 0.015 && rms <= 0.002);

    float ms_ref = 0.0f, ms_wmma = 0.0f;
    if (bench) {
        cudaEvent_t e0, e1, e2;
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
        cudaEventRecord(e0, s);
        launch_dsv41_vit_flash_attn_hd64(dQ, dK, dV, dO_ref, N, s, true);
        cudaEventRecord(e1, s);
        launch_dsv41_vit_flash_attn_hd64(dQ, dK, dV, dO_wmma, N, s, false);
        cudaEventRecord(e2, s);
        cudaEventSynchronize(e2);
        cudaEventElapsedTime(&ms_ref, e0, e1);
        cudaEventElapsedTime(&ms_wmma, e1, e2);
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
        std::printf("  [%s] N=%5d | max_diff=%.5f rms=%.6f | scalar=%.2fms -> wmma=%.2fms (%.2fx, 32L=%.0fms)\n",
                    ok ? "PASS" : "FAIL", N, max_diff, rms, ms_ref, ms_wmma,
                    ms_wmma > 0 ? ms_ref / ms_wmma : 0.0f, ms_wmma * 32.0f);
    } else {
        std::printf("  [%s] N=%5d | max_diff=%.5f rms=%.6f\n", ok ? "PASS" : "FAIL", N, max_diff, rms);
    }

    cudaStreamDestroy(s);
    cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO_ref); cudaFree(dO_wmma);
    return ok ? 0 : 1;
}

int main() {
    std::printf("=== Dsv41 ViT WMMA BF16 Flash Attention Parity & Speedup ===\n");
    int fails = 0;
    fails += test_size(17, false);   // unaligned non-multiple of 16 & 32
    fails += test_size(63, false);   // unaligned < 64
    fails += test_size(3393, true);  // detail="low" (377 vision tokens)
    fails += test_size(5778, true);  // detail="medium" (642 vision tokens)
    fails += test_size(9216, true);  // detail="high" / Max-OCR (1024 vision tokens)
    std::printf("Summary: %s (fails=%d)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
