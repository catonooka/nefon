// tests/test_vision_tower_weights.cpp
//
// Loads the real Qwen4 vision tower weights (model.visual.*) from a
// safetensors model directory and verifies the CPU reference implementation
// produces correctly-shaped, finite embeddings.
//
// Model directory: set NEFON_MODEL_DIR, else it defaults to the standard local
// export path. If the directory is absent the shape/config checks still run
// against a default-constructed tower so the test stays useful in CI.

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
    }

    std::printf("\n%s (%d failure%s)\n",
                g_failures == 0 ? "PASSED" : "FAILED",
                g_failures, g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}