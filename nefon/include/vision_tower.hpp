#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "video_ingest.hpp"

namespace hf {

// CPU reference implementation of the Qwen4 vision tower (model.visual.*).
// Architecture (verified against the EXL3 export's safetensors index):
//   patch_embed : Conv3d 3 x temporal_patch(2) x 16 x 16 -> 1152 (+bias)
//   pos_embed   : [2304, 1152] (48x48 grid), bilinearly interpolated (align_corners)
//                 to each frame's (H/16 x W/16) patch grid and added per patch
//   blocks[27]  : pre-LayerNorm transformer; attention is bidirectional within each
//                 temporal patch (frame pair) and applies an axial 2D RoPE (h in the
//                 first half of each 72-dim head, w in the second) to q and k;
//                 GELU-tanh MLP 1152 -> 4304 -> 1152
//   merger      : LayerNorm(1152) -> 2x2 spatial concat (4608)
//                 -> fc1 4608->4608 -> GELU (erf) -> fc2 4608->2048
// Output: [T * (H/32) * (W/32), 2048] FP32 row-major — one row per
// <|video_pad|> / <|image_pad|> token produced by the chat encoder plan.
class VisionTower {
public:
    struct Config {
        int depth = 27;
        int hidden_size = 1152;
        int num_heads = 16;
        int intermediate_size = 4304;
        int out_hidden_size = 2048;
        int patch_size = 16;
        int spatial_merge_size = 2;
        int temporal_patch_size = 2;
        int in_channels = 3;
        int pos_grid = 48; // sqrt(num_position_embeddings=2304)
        float rope_theta = 10000.0f; // vision rope_parameters.rope_theta (axial 2D RoPE)
    };

    VisionTower() = default;

    // Load model.visual.* tensors from a safetensors model directory
    // (BF16 weights are converted to FP32 host copies). The architecture is read
    // from the directory's config.json (vision_config), so the compiled-in
    // defaults are only a fallback.
    void load_from_model_dir(const std::string& model_dir);

    bool loaded() const { return loaded_; }
    const Config& config() const { return cfg_; }

    // Embed preprocessed frames (preprocess_clip output, layout
    // [T, tp, H, W, 3]) into [T*(H/32)*(W/32), 2048] FP32 rows.
    std::vector<float> embed(const PreprocessedClip& pp) const;

private:
    struct BlockWeights {
        std::vector<float> qkv_w, qkv_b;    // [3*hidden, hidden], [3*hidden]
        std::vector<float> proj_w, proj_b;  // [hidden, hidden], [hidden]
        std::vector<float> norm1_w, norm1_b;
        std::vector<float> norm2_w, norm2_b;
        std::vector<float> fc1_w, fc1_b;    // [inter, hidden], [inter]
        std::vector<float> fc2_w, fc2_b;    // [hidden, inter], [hidden]
    };

    Config cfg_;
    bool loaded_ = false;
    std::vector<float> patch_embed_w_; // [hidden, in_ch*tp*P*P]
    std::vector<float> patch_embed_b_; // [hidden]
    std::vector<float> pos_embed_;     // [pos_grid*pos_grid, hidden]
    std::vector<BlockWeights> blocks_;
    // Merger: norm(1152) + fc1(4608->4608) + fc2(4608->2048)
    std::vector<float> merger_norm_w_, merger_norm_b_;
    std::vector<float> merger_fc1_w_, merger_fc1_b_;
    std::vector<float> merger_fc2_w_, merger_fc2_b_;
};

} // namespace hf