// tests/test_vision_tower_weights.cpp
//
// Loads the real Qwen4 vision tower weights (model.visual.*) from a
// safetensors model directory and verifies the CPU implementation against
// golden values recorded from the checkpoint's own reference implementation
// (transformers Qwen4MoeVisionModel, float32): shape, finiteness, and 8 pinned
// components of every merged token for a 1-frame and a 3-frame (two temporal
// segments) deterministic clip.
//
// Model directory: set NEFON_MODEL_DIR, else it defaults to the standard local
// export path. If the directory is absent the shape/config checks still run
// against a default-constructed tower so the test stays useful in CI.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "video_ingest.hpp"
#include "vision_tower.hpp"

namespace {

int g_failures = 0;

void check(bool cond, const std::string& name) {
    std::printf("  [%s] %s\n", cond ? "ok" : "FAIL", name.c_str());
    if (!cond) ++g_failures;
}

std::string model_dir() {
    const char* env = std::getenv("NEFON_MODEL_DIR");
    if (env && *env) return env;
    for (const char* cand : {
             "/home/aisever/models/qwen4-35b-a3b-ablit-exl3",
             "/home/hermes/models/nefon/qwen4-35b-a3b-exl3"}) {
        if (std::filesystem::exists(std::filesystem::path(cand) / "model.safetensors.index.json")) {
            return cand;
        }
    }
    return "";
}

// Build a small synthetic clip: `frames` RGB frames of w x h, deterministic.
hf::VideoClip make_synthetic_clip(int frames, int w, int h) {
    hf::VideoClip clip;
    clip.source = "synthetic";
    clip.kind = hf::VisualKind::Video;
    for (int i = 0; i < frames; ++i) {
        hf::VideoFrame f;
        f.width = w;
        f.height = h;
        f.pts_seconds = i * 0.5;
        f.rgb.resize(static_cast<size_t>(w) * h * 3);
        for (size_t p = 0; p < f.rgb.size(); ++p)
            f.rgb[p] = static_cast<uint8_t>((p * 7 + i * 13) % 256);
        clip.frames.push_back(std::move(f));
    }
    return clip;
}

// Deterministic 64x64 clip used for the reference-anchored golden values.
hf::VideoClip make_golden_clip(int frames) {
    hf::VideoClip clip;
    clip.source = "golden";
    clip.kind = hf::VisualKind::Video;
    clip.sample_fps = 1.0;
    clip.source_fps = 1.0;
    for (int f = 0; f < frames; ++f) {
        hf::VideoFrame fr;
        fr.width = fr.height = 64;
        fr.pts_seconds = f;
        fr.rgb.assign(64u * 64u * 3u, 0);
        for (int y = 0; y < 64; ++y)
            for (int x = 0; x < 64; ++x)
                for (int c = 0; c < 3; ++c)
                    fr.rgb[(static_cast<size_t>(y) * 64 + x) * 3 + c] =
                        static_cast<uint8_t>((x * 7 + y * 13 + c * 29 + f * 53) % 256);
        clip.frames.push_back(fr);
    }
    return clip;
}

} // namespace

int main() {
    std::printf("== test_vision_tower_weights ==\n");

    const std::string dir = model_dir();
    std::printf("Model dir: %s\n", dir.empty() ? "<absent — config-only mode>" : dir.c_str());

    hf::VisionTower tower;
    const auto& cfg = tower.config();
    check(cfg.depth == 27, "config depth == 27");
    check(cfg.hidden_size == 1152, "config hidden_size == 1152");
    check(cfg.num_heads == 16, "config num_heads == 16");
    check(cfg.intermediate_size == 4304, "config intermediate_size == 4304");
    check(cfg.out_hidden_size == 2048, "config out_hidden_size == 2048");
    check(cfg.patch_size == 16, "config patch_size == 16");
    check(cfg.temporal_patch_size == 2, "config temporal_patch_size == 2");
    check(cfg.spatial_merge_size == 2, "config spatial_merge_size == 2");

    // Preprocess a small synthetic clip (4 frames -> 2 temporal patches).
    auto clip = make_synthetic_clip(4, 64, 64);
    hf::VisualPreprocessConfig pcfg;
    auto pp = hf::preprocess_clip(clip, pcfg);

    check(pp.temporal_patches == 2, "preprocess: 2 temporal patches");
    check(pp.width == 64 && pp.height == 64, "preprocess: 64x64 frames");
    check(pp.patches_per_frame == 16, "preprocess: 16 patches per frame");
    check(pp.tokens_per_patch == 4, "preprocess: 4 tokens per patch (2x2 merge)");

    if (dir.empty() || !std::filesystem::exists(std::filesystem::path(dir) / "model.safetensors.index.json")) {
        std::printf("  [skip] model weights absent; skipping real VisionTower::embed check\n");
    } else {
        tower.load_from_model_dir(dir);
        check(tower.loaded(), "vision tower loaded from model dir");

        // Embed and verify shape + finiteness.
        auto emb = tower.embed(pp);

        const int merge = cfg.patch_size * cfg.spatial_merge_size; // 32
        const size_t expected_rows =
            static_cast<size_t>(pp.temporal_patches) *
            (pp.height / merge) * (pp.width / merge);
        check(emb.size() == expected_rows * static_cast<size_t>(cfg.out_hidden_size),
              "embed output size == rows * 2048");
        check(!emb.empty() && emb.size() % static_cast<size_t>(cfg.out_hidden_size) == 0,
              "embed size divisible by out_hidden_size");

        bool finite = true, nonzero = false;
        for (float v : emb) {
            if (!std::isfinite(v)) { finite = false; break; }
            if (v != 0.0f) nonzero = true;
        }
        check(finite, "all embeddings finite");
        check(nonzero, "embeddings are not all zero");
        check(cfg.rope_theta == 10000.0f, "config rope_theta == 10000 (axial RoPE base)");

        // --- Reference-anchored regression -------------------------------------
        // Golden values were recorded from transformers' Qwen4MoeVisionModel run on
        // the same deterministic pixels in float32; this CPU tower matched it with
        // |diff| <= 3.4e-6 when they were recorded (components 0,1,2,3,511,1024,
        // 1536,2047 of every merged token). Tolerance leaves room for float
        // accumulation-order differences between builds.
        using Row = std::array<float, 8>;
        struct Golden { int frames; std::vector<Row> rows; };
        static const int kComps[8] = {0, 1, 2, 3, 511, 1024, 1536, 2047};
        const Golden goldens[2] = {
            {1, {
                {0.169685513f, -0.10576921f, 0.163481072f, -0.0064154556f, -0.0362000354f, -0.114456117f, 0.264849752f, -0.0910573825f},  // signs +-+---+-
                {0.0944517627f, 0.0147687374f, 0.0928667635f, -0.0619718172f, -0.0198697373f, -0.0179229826f, -0.0220173895f, 0.00381822325f},
                {-0.0132646393f, -0.0270725414f, 0.0768860877f, -0.0386508666f, 0.0104215667f, -0.0636432171f, 0.0485091992f, -0.0279786848f},
                {0.0378260575f, -0.0104174931f, 0.0712729618f, -0.0397811905f, -0.0041148169f, -0.0223085135f, -0.0363663808f, 0.0284199473f},
            }},
            {3, {  // 3 frames -> 2 temporal patches -> two attention segments
                {-0.0461412854f, 0.00225377548f, 0.257312477f, 0.00141239446f, -0.0354205929f, -0.103185572f, 0.104987197f, -0.0121057872f},
                {0.017656276f, 0.0746243522f, 0.161855146f, -0.0472020991f, 0.0254585147f, -0.140562013f, 0.0474054627f, 0.0159655157f},
                {0.149416834f, -0.139627874f, 0.141359583f, 0.0319818929f, 0.0329344645f, -0.0130698122f, 0.188841835f, 0.00615019444f},
                {0.0570195653f, -0.0049360171f, 0.137471735f, -0.0252457615f, 0.0034915423f, -0.0472956747f, -0.0135008125f, 0.00720017496f},
                {0.00545034371f, 0.0402868204f, 0.0878262967f, -0.0387389101f, -0.0191301685f, -0.0488647595f, 0.0294476859f, -0.0250196438f},
                {0.230668992f, -0.076055266f, 0.111144736f, 0.0936299488f, 0.00877392851f, -0.0950486213f, 0.132693157f, 0.00685803918f},
                {0.0791205987f, 0.0145156831f, 0.150659963f, -0.0745877177f, -0.0849398747f, -0.046253439f, -0.00565977069f, 0.031206809f},
                {0.0144261597f, -0.0129477177f, 0.0901766941f, 0.000304977875f, 0.0342589468f, -0.0936297998f, 0.0212807078f, 0.00743214274f},
            }},
        };
        for (const Golden& g : goldens) {
            const auto e = tower.embed(hf::preprocess_clip(make_golden_clip(g.frames), pcfg));
            double max_err = 0.0;
            const bool sized = e.size() == g.rows.size() * 2048u;
            if (sized) {
                for (size_t r = 0; r < g.rows.size(); ++r)
                    for (int k = 0; k < 8; ++k)
                        max_err = std::max(max_err, std::fabs(static_cast<double>(e[r * 2048 + kComps[k]]) - g.rows[r][k]));
            }
            check(sized && max_err < 2e-5,
                  "reference golden (" + std::to_string(g.frames) + " frame(s)): max |err| = " + std::to_string(max_err));
        }
    }

    std::printf("\n%s (%d failure%s)\n",
                g_failures == 0 ? "PASSED" : "FAILED",
                g_failures, g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}