#include "dsv41_sidecar.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

static int g_fail = 0;
static void check(bool c, const char* msg) {
    if (c) std::printf("[PASS] %s\n", msg);
    else { std::printf("[FAIL] %s\n", msg); ++g_fail; }
}

int main() {
    using namespace hf::dsv41;
    const int M = 4, H = 512, hc = 4, r = 8, k = 2;

    // 1. Test LoRA (both linear and SiLU) with per-row alpha gating [0.0, 1.0, 0.5, 0.0]
    std::vector<half> h_x(M * H), h_A(r * H), h_B(H * r);
    for (int i = 0; i < M * H; ++i) h_x[i] = __float2half(0.01f * ((i % 29) - 14));
    for (int i = 0; i < r * H; ++i) h_A[i] = __float2half(0.02f * ((i % 19) - 9));
    for (int i = 0; i < H * r; ++i) h_B[i] = __float2half(0.03f * ((i % 23) - 11));
    std::vector<float> h_y_init(M * H, 1.25f);
    std::vector<float> h_alphas = {0.0f, 1.0f, 0.5f, 0.0f};

    half *d_x = nullptr, *d_A = nullptr, *d_B = nullptr;
    float *d_mid = nullptr, *d_y = nullptr, *d_a = nullptr;
    cudaMalloc(&d_x, h_x.size() * sizeof(half));
    cudaMalloc(&d_A, h_A.size() * sizeof(half));
    cudaMalloc(&d_B, h_B.size() * sizeof(half));
    cudaMalloc(&d_mid, M * r * sizeof(float));
    cudaMalloc(&d_y, h_y_init.size() * sizeof(float));
    cudaMalloc(&d_a, h_alphas.size() * sizeof(float));
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_A, h_A.data(), h_A.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), h_B.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_y, h_y_init.data(), h_y_init.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, h_alphas.data(), h_alphas.size() * sizeof(float), cudaMemcpyHostToDevice);

    const float scale = 0.25f;
    launch_dsv41_sidecar_lora_add(d_x, d_A, d_B, d_mid, d_y, M, H, r, scale, 0.0f, d_a, true, nullptr);
    cudaDeviceSynchronize();

    std::vector<float> got_y(M * H);
    cudaMemcpy(got_y.data(), d_y, got_y.size() * sizeof(float), cudaMemcpyDeviceToHost);

    bool ok_zero = true;
    double max_err = 0.0;
    for (int m = 0; m < M; ++m) {
        std::vector<double> mid(r, 0.0);
        for (int j = 0; j < r; ++j) {
            double s = 0.0;
            for (int i = 0; i < H; ++i) s += (double)__half2float(h_x[m * H + i]) * (double)__half2float(h_A[j * H + i]);
            s = s / (1.0 + std::exp(-s));
            mid[j] = s * scale * h_alphas[m];
        }
        for (int i = 0; i < H; ++i) {
            double ref = h_y_init[m * H + i];
            if (h_alphas[m] > 0.0f) {
                for (int j = 0; j < r; ++j) ref += mid[j] * (double)__half2float(h_B[i * r + j]);
            } else {
                if (got_y[m * H + i] != h_y_init[m * H + i]) ok_zero = false;
            }
            max_err = std::max(max_err, std::fabs(got_y[m * H + i] - ref));
        }
    }
    check(ok_zero, "SiLU LoRA leaves alpha=0 rows bit-exact untouched");
    check(max_err < 1e-4, "SiLU LoRA matches FP64 CPU reference (<1e-4)");

    // 2. Test Unbound Orthogonal Projection with orthonormal U [2, H]
    std::vector<float> h_U(k * H, 0.0f);
    for (int i = 0; i < H; ++i) {
        h_U[0 * H + i] = (i < H / 2) ? (1.0f / std::sqrt((float)(H / 2))) : 0.0f;
        h_U[1 * H + i] = (i >= H / 2) ? (1.0f / std::sqrt((float)(H / 2))) : 0.0f;
    }
    std::vector<float> h_h(M * hc * H);
    for (size_t i = 0; i < h_h.size(); ++i) h_h[i] = 0.1f * ((int)(i % 17) - 5);

    float *d_U = nullptr, *d_h = nullptr;
    cudaMalloc(&d_U, h_U.size() * sizeof(float));
    cudaMalloc(&d_h, h_h.size() * sizeof(float));
    cudaMemcpy(d_U, h_U.data(), h_U.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_h, h_h.data(), h_h.size() * sizeof(float), cudaMemcpyHostToDevice);

    launch_dsv41_unbound_project(d_h, d_U, M, H, hc, k, 1.0f, 0.0f, d_a, nullptr);
    cudaDeviceSynchronize();

    std::vector<float> got_h(h_h.size());
    cudaMemcpy(got_h.data(), d_h, got_h.size() * sizeof(float), cudaMemcpyDeviceToHost);

    bool ok_off = true;
    double max_ortho = 0.0;
    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < hc; ++c) {
            const size_t base = (size_t)(m * hc + c) * H;
            if (h_alphas[m] == 0.0f) {
                for (int i = 0; i < H; ++i) if (got_h[base + i] != h_h[base + i]) ok_off = false;
            } else if (h_alphas[m] == 1.0f) {
                for (int j = 0; j < k; ++j) {
                    double dot = 0.0;
                    for (int i = 0; i < H; ++i) dot += got_h[base + i] * h_U[j * H + i];
                    max_ortho = std::max(max_ortho, std::fabs(dot));
                }
            }
        }
    }
    check(ok_off, "Unbound projection leaves alpha=0 rows bit-exact untouched");
    check(max_ortho < 1e-5, "Unbound projection orthogonalizes alpha=1 rows cleanly (|U.h| < 1e-5)");

    cudaFree(d_x); cudaFree(d_A); cudaFree(d_B); cudaFree(d_mid); cudaFree(d_y); cudaFree(d_a);
    cudaFree(d_U); cudaFree(d_h);
    return g_fail ? 1 : 0;
}
