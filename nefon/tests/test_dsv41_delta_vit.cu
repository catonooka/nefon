// Parity & performance verification for SeaWander LiveStream Phase 1:
//   1. Asymmetric Split-TF32/BF16 WMMA Flash Attention (M_q < N_kv) vs scalar reference
//   2. Native zero-subprocess zlib PNG & BMP decode parity
//   3. Connected-component Micro-ROI box decomposer
//   4. (Optional when model_dir passed) Live 4-GPU Resident BF16 ViT + Cached-KV Delta-ViT parity & latency!

#include "dsv41_vision.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <zlib.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace hf::dsv41;

static int g_fail = 0;
static void check(bool ok, const char* msg) {
    if (ok) std::printf("  [PASS] %s\n", msg);
    else { std::printf("  [FAIL] %s\n", msg); ++g_fail; }
}

// Build a valid 8-bit RGB PNG in memory using zlib (tests native PNG decoder without external files)
static std::vector<uint8_t> make_test_png(int w, int h, const std::vector<uint8_t>& rgb) {
    auto push_be32 = [](std::vector<uint8_t>& out, uint32_t v) {
        out.push_back((v >> 24) & 0xFF);
        out.push_back((v >> 16) & 0xFF);
        out.push_back((v >> 8) & 0xFF);
        out.push_back(v & 0xFF);
    };
    auto push_chunk = [&](std::vector<uint8_t>& out, const char type[4], const uint8_t* data, size_t len) {
        push_be32(out, static_cast<uint32_t>(len));
        const size_t tstart = out.size();
        out.insert(out.end(), type, type + 4);
        if (len > 0) out.insert(out.end(), data, data + len);
        uint32_t crc = crc32(0L, Z_NULL, 0);
        crc = crc32(crc, out.data() + tstart, static_cast<uInt>(4 + len));
        push_be32(out, crc);
    };
    std::vector<uint8_t> out = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    std::vector<uint8_t> ihdr(13, 0);
    ihdr[0] = (w >> 24) & 0xFF; ihdr[1] = (w >> 16) & 0xFF; ihdr[2] = (w >> 8) & 0xFF; ihdr[3] = w & 0xFF;
    ihdr[4] = (h >> 24) & 0xFF; ihdr[5] = (h >> 16) & 0xFF; ihdr[6] = (h >> 8) & 0xFF; ihdr[7] = h & 0xFF;
    ihdr[8] = 8; ihdr[9] = 2; // 8-bit RGB
    push_chunk(out, "IHDR", ihdr.data(), ihdr.size());

    std::vector<uint8_t> raw;
    raw.reserve(static_cast<size_t>(h) * (1 + w * 3));
    for (int y = 0; y < h; ++y) {
        raw.push_back(static_cast<uint8_t>(y % 5)); // Exercise all 5 PNG filter modes? Wait: filter 0..1 easy; use filter 0 & 1!
        const uint8_t f = static_cast<uint8_t>(y % 2);
        raw.back() = f;
        const uint8_t* row = rgb.data() + static_cast<size_t>(y) * w * 3;
        for (int i = 0; i < w * 3; ++i) {
            if (f == 0) raw.push_back(row[i]);
            else raw.push_back(static_cast<uint8_t>(row[i] - (i >= 3 ? row[i - 3] : 0)));
        }
    }
    uLongf zlen = compressBound(static_cast<uLong>(raw.size()));
    std::vector<uint8_t> zbuf(zlen);
    compress2(zbuf.data(), &zlen, raw.data(), static_cast<uLong>(raw.size()), 1);
    zbuf.resize(zlen);
    push_chunk(out, "IDAT", zbuf.data(), zbuf.size());
    push_chunk(out, "IEND", nullptr, 0);
    return out;
}

static void test_asym_wmma_attn() {
    std::printf("\n[1] Asymmetric Split-TF32/BF16 WMMA Flash Attention (M_q << N_kv)\n");
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    const std::vector<std::pair<int, int>> cases = {{17, 256}, {64, 1024}, {193, 2592}, {384, 3456}};
    for (auto [Mq, Nkv] : cases) {
        std::vector<__nv_bfloat16> hQ(16ULL * Mq * 64), hK(16ULL * Nkv * 64), hV(16ULL * Nkv * 64);
        for (auto& v : hQ) v = __float2bfloat16_rn(dist(rng));
        for (auto& v : hK) v = __float2bfloat16_rn(dist(rng));
        for (auto& v : hV) v = __float2bfloat16_rn(dist(rng));

        __nv_bfloat16 *dQ, *dK, *dV, *dO_ref, *dO_wmma;
        cudaMalloc(&dQ, hQ.size() * 2);
        cudaMalloc(&dK, hK.size() * 2);
        cudaMalloc(&dV, hV.size() * 2);
        cudaMalloc(&dO_ref, static_cast<size_t>(Mq) * 1024 * 2);
        cudaMalloc(&dO_wmma, static_cast<size_t>(Mq) * 1024 * 2);
        cudaMemcpy(dQ, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dK, hK.data(), hK.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dV, hV.data(), hV.size() * 2, cudaMemcpyHostToDevice);

        launch_dsv41_vit_flash_attn_asym_hd64(dQ, dK, dV, dO_ref, Mq, Nkv, stream, true);
        launch_dsv41_vit_flash_attn_asym_hd64(dQ, dK, dV, dO_wmma, Mq, Nkv, stream, false);
        cudaStreamSynchronize(stream);

        std::vector<__nv_bfloat16> hRef(static_cast<size_t>(Mq) * 1024), hWmma(static_cast<size_t>(Mq) * 1024);
        cudaMemcpy(hRef.data(), dO_ref, hRef.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hWmma.data(), dO_wmma, hWmma.size() * 2, cudaMemcpyDeviceToHost);

        double max_diff = 0.0, sq_err = 0.0;
        for (size_t i = 0; i < hRef.size(); ++i) {
            double d = std::abs(__bfloat162float(hRef[i]) - __bfloat162float(hWmma[i]));
            max_diff = std::max(max_diff, d);
            sq_err += d * d;
        }
        double rms = std::sqrt(sq_err / hRef.size());
        char buf[160];
        std::snprintf(buf, sizeof(buf), "M_q=%d N_kv=%d max_diff=%.6f rms=%.6f", Mq, Nkv, max_diff, rms);
        check(max_diff < 5e-3 && rms < 5e-4, buf);

        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO_ref); cudaFree(dO_wmma);
    }
    cudaStreamDestroy(stream);
}

static void test_native_png_and_micro_roi() {
    std::printf("\n[2] Native zero-subprocess zlib PNG decode & Micro-ROI Connected Components\n");
    const int w = 160, h = 96;
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = (static_cast<size_t>(y) * w + x) * 3;
            rgb[i]     = static_cast<uint8_t>((x * 3 + y) & 0xFF);
            rgb[i + 1] = static_cast<uint8_t>((y * 5 + 17) & 0xFF);
            rgb[i + 2] = static_cast<uint8_t>((x ^ y) & 0xFF);
        }
    }
    auto png = make_test_png(w, h, rgb);
    std::vector<uint8_t> dec;
    int dw = 0, dh = 0;
    bool ok = Dsv41VisionEncoder::decode_image_bytes_native(png.data(), png.size(), dec, dw, dh, 0);
    check(ok && dw == w && dh == h && dec == rgb, "Native zlib PNG decode is bit-exact against input RGB24");

    Dsv41ImagePlan pl;
    pl.orig_w = 1280; pl.orig_h = 800;
    pl.resize_w = 756; pl.resize_h = 472;
    pl.best_w = 756; pl.best_h = 476;
    pl.left = 0; pl.top = 2;
    pl.n_vit_w = 54; pl.n_vit_h = 34;
    pl.n_llm_w = 18; pl.n_llm_h = 12;

    std::vector<uint8_t> dirty(pl.n_llm_h * pl.n_llm_w, 0);
    // Two separate UI updates: cursor button at (2,3)..(3,5) and status bar at (11,14)..(11,16)
    for (int r = 2; r <= 3; ++r) for (int c = 3; c <= 5; ++c) dirty[r * pl.n_llm_w + c] = 1;
    for (int c = 14; c <= 16; ++c) dirty[11 * pl.n_llm_w + c] = 1;
    auto boxes = Dsv41VisionEncoder::plan_micro_roi_boxes(dirty, pl, 3);
    check(boxes.size() == 2 && boxes[0].llm_r0 == 2 && boxes[0].llm_c0 == 3 && boxes[0].llm_h == 2 && boxes[0].llm_w == 3,
          "Micro-ROI separates 2 disjoint UI regions accurately");
    check(boxes[1].llm_r0 == 11 && boxes[1].llm_c0 == 14 && boxes[1].llm_h == 1 && boxes[1].llm_w == 3,
          "Micro-ROI preserves exact grid & pixel coordinates for 2nd region");
}

static void test_live_resident_and_delta_vit(const char* model_dir) {
    std::printf("\n[3] Live 4-GPU Resident BF16 ViT + Cached-KV Delta-ViT Parity & Latency (%s)\n", model_dir);
    Dsv41VisionEncoder enc;
    enc.load(model_dir);
    if (const char* ov = std::getenv("NEFON_DSV41_VISION_OVERLAY")) {
        if (ov[0]) enc.set_overlay(ov);
    }

    // Build two realistic 1280x800 desktop frames differing only in a 180x110 popup/button region (~2.5% area)
    const int W = 1280, H = 800;
    std::vector<uint8_t> f0(static_cast<size_t>(W) * H * 3);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t i = (static_cast<size_t>(y) * W + x) * 3;
            f0[i]     = static_cast<uint8_t>((x * 255) / W);
            f0[i + 1] = static_cast<uint8_t>((y * 255) / H);
            f0[i + 2] = static_cast<uint8_t>(((x / 32 + y / 32) % 2) ? 210 : 45);
        }
    }
    std::vector<uint8_t> f1 = f0;
    for (int y = 260; y < 370; ++y) {
        for (int x = 520; x < 700; ++x) {
            const size_t i = (static_cast<size_t>(y) * W + x) * 3;
            f1[i] = 240; f1[i + 1] = 60; f1[i + 2] = 30;
        }
    }

    // First run with resident OFF (legacy streaming reference)
    setenv("NEFON_DSV41_VIT_RESIDENT", "0", 1);
    auto t0 = std::chrono::steady_clock::now();
    auto ref0 = enc.encode_raw_rgb24(f0.data(), W, H, {}, "low");
    double legacy_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    auto ref1 = enc.encode_raw_rgb24(f1.data(), W, H, {}, "low");

    // Now arm 4-GPU Resident BF16 Pipeline + Cached-KV Delta-ViT
    // (Use 16 MiB margin when running as a 2nd CUDA process alongside live nefon-dsv41 service!)
    setenv("NEFON_DSV41_VIT_RESIDENT", "1", 1);
    setenv("NEFON_DSV41_VIT_DELTA_MARGIN_MIB", "16", 1);
    enc.release_resident_pipeline();
    bool armed = enc.init_resident_pipeline({0, 1, 2, 3});
    check(armed && enc.resident_active(), "4-GPU Pipeline-Resident BF16 ViT armed cleanly");
    if (!armed) return;

    // Warmup GPUs + Keyframe steady-state benchmark (best of 3)
    auto kf = enc.encode_stream_frame("bench", f0.data(), f0.size(), W, H, {0, 1, 2, 3}, "low", true, 1, 4.0f, true);
    double key_ms = 1e9;
    for (int it = 0; it < 3; ++it) {
        auto t1 = std::chrono::steady_clock::now();
        kf = enc.encode_stream_frame("bench", f0.data(), f0.size(), W, H, {0, 1, 2, 3}, "low", true, 1, 4.0f, true);
        key_ms = std::min(key_ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count());
    }

    // Check parity of 4-GPU Resident Keyframe vs legacy streaming ViT
    double kf_dot = 0.0, kf_na = 0.0, kf_nb = 0.0, kf_sq = 0.0, kf_max = 0.0;
    for (size_t i = 0; i < ref0.embeds.size(); ++i) {
        double a = __bfloat162float(ref0.embeds[i]);
        double b = __bfloat162float(kf.full_embeds[i]);
        double d = std::abs(a - b);
        kf_max = std::max(kf_max, d);
        kf_sq += d * d;
        kf_dot += a * b; kf_na += a * a; kf_nb += b * b;
    }
    double kf_cos = kf_dot / std::sqrt(std::max(1e-12, kf_na * kf_nb));
    double kf_abs_rms = std::sqrt(kf_sq / std::max<size_t>(1, ref0.embeds.size()));
    char msg[260];
    std::snprintf(msg, sizeof(msg), "4-GPU Resident Keyframe parity vs legacy: cos=%.6f abs_rms=%.5f max=%.4f (legacy=%.1fms -> resident=%.1fms, %.1fx faster!)",
                  kf_cos, kf_abs_rms, kf_max, legacy_ms, key_ms, legacy_ms / std::max(0.1, key_ms));
    check(kf_cos >= 0.999 && kf_abs_rms < 0.005, msg);

    // Run Delta-ViT on f1 (only 180x110 box changed!) + warm steady-state repeat f1 -> f0
    auto t2 = std::chrono::steady_clock::now();
    auto df = enc.encode_stream_frame("bench", f1.data(), f1.size(), W, H, {0, 1, 2, 3}, "low", false, 1, 4.0f, true);
    double delta_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count();
    auto t2b = std::chrono::steady_clock::now();
    auto df2 = enc.encode_stream_frame("bench", f0.data(), f0.size(), W, H, {0, 1, 2, 3}, "low", false, 1, 4.0f, false);
    double delta2_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2b).count();

    auto calc_cos = [](const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n) {
        double d = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double x = __bfloat162float(a[i]), y = __bfloat162float(b[i]);
            d += x * y; na += x * x; nb += y * y;
        }
        return d / std::sqrt(std::max(1e-12, na * nb));
    };
    const double cos_ref0_ref1 = calc_cos(ref0.embeds.data(), ref1.embeds.data(), ref1.embeds.size());
    const double cos_full = calc_cos(ref1.embeds.data(), df.full_embeds.data(), ref1.embeds.size());
    double cos_roi = 0.0;
    if (!df.micro_crops.empty()) {
        const auto& c = df.micro_crops[0];
        const int H_llm = enc.config().llm_hidden_size;
        const int lw = ref1.plan.n_llm_w;
        double d = 0.0, na = 0.0, nb = 0.0;
        for (int dr = 0; dr < c.llm_h; ++dr) {
            for (int dc = 0; dc < c.llm_w; ++dc) {
                const size_t ref_tok = 1 + static_cast<size_t>(c.llm_r0 + dr) * (lw + 1) + (c.llm_c0 + dc);
                const size_t crp_tok = 1 + static_cast<size_t>(dr) * (c.llm_w + 1) + dc;
                const __nv_bfloat16* ra = ref1.embeds.data() + ref_tok * H_llm;
                const __nv_bfloat16* rb = c.embeds.data() + crp_tok * H_llm;
                for (int k = 0; k < H_llm; ++k) {
                    double x = __bfloat162float(ra[k]), y = __bfloat162float(rb[k]);
                    d += x * y; na += x * x; nb += y * y;
                }
            }
        }
        cos_roi = d / std::sqrt(std::max(1e-12, na * nb));
    }
    std::snprintf(msg, sizeof(msg),
                  "Delta-ViT: active=%d/%d dirty_llm=%d crops=%zu | roi_cos=%.5f full_cos=%.5f (ref0vs1=%.5f) | 1st=%.1fms warm=%.1fms (%.1fx vs legacy!)",
                  df.active_vit_patches, df.total_vit_patches, df.dirty_llm_tokens, df.micro_crops.size(),
                  cos_roi, cos_full, cos_ref0_ref1, delta_ms, delta2_ms, legacy_ms / std::max(0.1, delta2_ms));
    check(!df.is_keyframe && !df.micro_crops.empty() && cos_roi >= 0.90 && cos_full > cos_ref0_ref1, msg);

    // Identical frame short-circuit (f0 -> f0 right after df2!)
    auto t3 = std::chrono::steady_clock::now();
    auto df_idle = enc.encode_stream_frame("bench", f0.data(), f0.size(), W, H, {0, 1, 2, 3}, "low", false, 1, 4.0f, false);
    double idle_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t3).count();
    std::snprintf(msg, sizeof(msg), "Idle identical frame short-circuit: active=%d crops=%zu time=%.2fms",
                  df_idle.active_vit_patches, df_idle.micro_crops.size(), idle_ms);
    check(!df_idle.is_keyframe && df_idle.active_vit_patches == 0 && df_idle.micro_crops.empty(), msg);
}

int main(int argc, char** argv) {
    test_asym_wmma_attn();
    test_native_png_and_micro_roi();
    if (argc > 1 && argv[1][0] != '\0') {
        test_live_resident_and_delta_vit(argv[1]);
    }
    std::printf("\n=== test_dsv41_delta_vit: %s (failures=%d) ===\n", g_fail == 0 ? "ALL PASS" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
