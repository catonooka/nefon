#pragma once
// Native BF16 DeepSeek-V4.1 Vision Tower (32-layer ViT + 3x3 unfold Aligner) with zero permanent VRAM footprint.
// Matches sglang/reference deepseek_v41_vit.py & deepseek_v41_image_processing.py exactly:
//   - Dynamic 14px patch resize (min_pixels=295936, max_image_tokens=1024, downsample_ratio=3), bicubic + pad(127,127,127)
//   - RMSNorm(eps=1e-6), wqkv [3072,1024]+bias, 2D NeoX RoPE(theta=10000), bidirectional full attention, SwiGLU MLP
//   - 3x3 channel-major unfold (zero-padded bottom/right), aligner.w1 [5120,9216]+bias -> erf GELU -> aligner.w2 [5120,5120]+bias
//   - Wrapped as: [image_start] + ([image] * n_llm_w + [image_newline]) * n_llm_h + [image_end]
// Weights stay mmap'd in host memory and stream layer-by-layer (~25 MiB/block) during encode_image() so zero
// permanent VRAM is stolen from TP=4 MoE experts (~130 MiB peak temporary workspace on the GPU with most free VRAM).

#include "dsv41_config.hpp"
#include "video_ingest.hpp"

#include <cuda_bf16.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hf {
namespace dsv41 {

struct Dsv41VisionConfig {
    int num_hidden_layers = 32;
    int hidden_size = 1024;
    int num_attention_heads = 16;
    int intermediate_size = 2816;
    int patch_size = 14;
    float rope_theta = 10000.0f;
    int downsample_ratio = 3;
    int max_image_tokens = 1024;
    int min_pixels = 295936;
    float max_wh_ratio = 0.0f; // <=0 means disabled (null)
    int llm_hidden_size = 5120;

    static Dsv41VisionConfig load_from_model_dir(const std::string& model_dir);
};

struct Dsv41ImagePlan {
    int orig_w = 0, orig_h = 0;
    int resize_w = 0, resize_h = 0;
    int best_w = 0, best_h = 0;
    int left = 0, top = 0;
    int n_vit_h = 0, n_vit_w = 0;
    int n_llm_h = 0, n_llm_w = 0;
    int num_tokens() const { return n_llm_h * (n_llm_w + 1) + 2; }
};

struct Dsv41EncodedImage {
    Dsv41ImagePlan plan;
    std::vector<__nv_bfloat16> embeds; // [num_tokens() * llm_hidden_size] BF16
};

// Tight 2D rectangular visual sub-grid extracted from changed regions in a streaming Delta-ViT frame.
// Wrapped in native [image_start] + ([row] + [image_newline]) * llm_h + [image_end] so DeepSeek-V4.1
// processes it 100% in-distribution with zero retraining!
struct Dsv41MicroRoiCrop {
    int llm_r0 = 0, llm_c0 = 0;   // top-left in n_llm_h x n_llm_w super-patch grid
    int llm_h = 0, llm_w = 0;     // sub-grid dimensions in LLM visual tokens
    int px_x = 0, px_y = 0, px_w = 0, px_h = 0; // original pixel-space bbox
    int num_tokens() const { return llm_h * (llm_w + 1) + 2; }
    std::vector<__nv_bfloat16> embeds; // [num_tokens() * llm_hidden_size] BF16
};

// Persistent tracked spatio-temporal object inside the 24 FPS Spatial Velocity Bank
// (SceneAnything Sec 3.3/3.5/3.6: persistent track ID, fitted velocity/accel, visibility/fit LoD L0/L1/L2).
struct Dsv41SpatialTrack {
    int track_id = 0;
    int age_frames = 0;
    int missed_frames = 0;
    float cx = 0.0f, cy = 0.0f;           // centroid in original image pixels
    float w = 0.0f, h = 0.0f;             // bbox size in original image pixels
    float vx = 0.0f, vy = 0.0f;           // EMA-smoothed velocity (px/s)
    float ax = 0.0f, ay = 0.0f;           // acceleration (px/s^2)
    float pred_x = 0.0f, pred_y = 0.0f;   // 0.2s lookahead predicted centroid (px)
    float fit_residual_px = 0.0f;         // predicted vs observed centroid residual (px)
    float frame_share = 0.0f;             // a_t(e) = area / (W*H)
    float median_share = 0.0f;            // EMA proxy for median share
    float mean_tar = 0.0f;                // InfiniPot-V Temporal-axis Redundancy (1 - cos)
    float mean_van = 0.0f;                // InfiniPot-V Value-Norm (||e||_2)
    int lod_level = 0;                    // 0=L0 bg/noise, 1=L1 fitted trajectory, 2=L2 high-salience detail
    std::string heading = "STATIC";       // STATIC | N | NE | E | SE | S | SW | W | NW
    std::string dominant_color = "gray";  // coarse RGB label for instant semantic grounding
};

// Bounded InfiniPot-V / StreamingVLM temporal memory slot (O(1) cap = 32 slots across infinite 24 FPS video).
struct Dsv41TemporalEventSlot {
    int frame_idx = 0;
    double timestamp_ms = 0.0;
    int shot_id = 0;
    bool is_shot_sink = false;
    float salience_score = 0.0f;
    float changed_ratio = 0.0f;
    float mean_tar = 0.0f;
    std::string summary;
};

// Snapshot of the 24 FPS Spatial Velocity Bank (0 MiB extra GPU VRAM, O(1) Host RAM).
struct Dsv41SpatialVelocitySnapshot {
    bool valid = false;
    int frame_idx = 0;
    int shot_id = 0;
    bool shot_cut = false;
    double timestamp_ms = 0.0;
    double dt_ms = 0.0;
    double inst_fps = 0.0;
    float mean_tar = 0.0f;
    float max_tar = 0.0f;
    float mean_van = 0.0f;
    double svb_ms = 0.0;
    int ring_occupancy = 0;
    int ring_capacity = 32;
    std::vector<Dsv41SpatialTrack> tracks;
    std::vector<Dsv41TemporalEventSlot> event_ring;
    std::string compact_telemetry;
    std::string event_timeline;
};

// Result of encoding a streaming video frame via Cached-KV Delta-ViT (or full Keyframe refresh).
struct Dsv41DeltaFrameResult {
    Dsv41ImagePlan plan;
    bool is_keyframe = true;
    int total_vit_patches = 0;    // N
    int active_vit_patches = 0;   // M_t (changed + Chebyshev halo)
    int dirty_llm_tokens = 0;     // M_llm changed 42x42 super-patches
    float changed_ratio = 1.0f;   // |D_t| / N
    float cumulative_drift = 0.0f;
    int frames_since_keyframe = 0;
    double decode_ms = 0.0;
    double vit_ms = 0.0;
    std::vector<__nv_bfloat16> full_embeds;       // populated on keyframes (or when return_full_embeds=true)
    std::vector<Dsv41MicroRoiCrop> micro_crops;   // 1..3 tight 2D sub-grids on delta frames
    Dsv41SpatialVelocitySnapshot svb;             // Level-2 24 FPS Spatial Velocity Bank snapshot
};

class Dsv41VisionEncoder {
public:
    Dsv41VisionEncoder();
    ~Dsv41VisionEncoder();

    Dsv41VisionEncoder(const Dsv41VisionEncoder&) = delete;
    Dsv41VisionEncoder& operator=(const Dsv41VisionEncoder&) = delete;

    // Check if model_dir contains vision tensors (without mapping/loading).
    static bool has_vision_weights(const std::string& model_dir);

    // Fast zero-subprocess header dimension parser for PNG, JPEG, WebP, BMP.
    // Returns true and sets out_w/out_h on success; returns false for unknown/exotic formats (caller falls back to ffprobe).
    static bool probe_image_dims_fast(const uint8_t* data, size_t size, int& out_w, int& out_h);
    static bool probe_image_file_dims_fast(const std::string& input_path, int& out_w, int& out_h);

    // Zero-subprocess in-memory image decoder (nvJPEG hardware GPU decode for JPEG + native zlib PNG + BMP).
    // Writes RGB24 [out_h * out_w * 3] into out_rgb. Returns false for exotic formats (caller falls back to ffmpeg).
    static bool decode_image_bytes_native(
        const uint8_t* data, size_t size,
        std::vector<uint8_t>& out_rgb, int& out_w, int& out_h,
        int gpu_dev = 0
    );

    // Decompose a boolean dirty mask [n_llm_h * n_llm_w] into <= max_crops tight 2D bounding rectangles.
    static std::vector<Dsv41MicroRoiCrop> plan_micro_roi_boxes(
        const std::vector<uint8_t>& dirty_llm,
        const Dsv41ImagePlan& pl,
        int max_crops = 3
    );

    // Normalize OpenAI image_url.detail ("low"|"medium"|"high"|"auto") into an effective vision config & OCR-upscale flag.
    static Dsv41VisionConfig effective_config_for_detail(
        const Dsv41VisionConfig& base_cfg,
        const std::string& detail,
        bool* out_allow_smart_ocr = nullptr
    );

    // Pure geometry planner matching deepseek_v41_image_processing.py _plan_image_resize().
    static Dsv41ImagePlan plan_resize(int orig_w, int orig_h, const Dsv41VisionConfig& cfg);

    // Probe a local image file and compute the exact smart-OCR resize plan (matching encode_image).
    static Dsv41ImagePlan plan_image_file(
        const std::string& input_path,
        const Dsv41VisionConfig& cfg,
        int timeout_ms = 30000,
        std::string* out_scale_flags = nullptr,
        const std::string& detail = "auto"
    );

    // Lazy mmap-only open of the shard(s) containing vision/aligner/image_* tensors (0 VRAM allocated).
    void load(const std::string& model_dir);
    void set_overlay(const std::string& safetensors_path);
    void clear_overlay();
    std::string overlay_path() const;
    void release();
    bool loaded() const { return loaded_; }
    const Dsv41VisionConfig& config() const { return cfg_; }

    // Opt-in / auto 4-GPU Pipeline-Resident BF16 Vision Tower + Cached-KV Delta-ViT workspace.
    // Eliminates ~924 MiB PCIe weight streaming per frame when >= 4 GPUs have sufficient free VRAM.
    // Safe no-op (falls back to streaming path) if VRAM is tight or NEFON_DSV41_VIT_RESIDENT=0.
    bool init_resident_pipeline(const std::vector<int>& candidate_gpus = {}) const;
    void release_resident_pipeline() const;
    bool resident_active() const;
    bool delta_cache_active() const;

    // Decode via native nvJPEG/zlib-PNG (or ffmpeg fallback) and encode into [num_tokens, 5120] BF16.
    // `candidate_gpus`: GPUs to inspect for maximum free VRAM (empty = all visible CUDA devices).
    // `detail`: OpenAI-standard "low" (<=384 tok) | "medium" (<=768 tok) | "high" (max + OCR) | "auto" (default).
    Dsv41EncodedImage encode_image(
        const std::string& source,
        const VisualSourcePolicy& policy,
        const std::vector<int>& candidate_gpus = {},
        int timeout_ms = 60000,
        const std::string& detail = "auto"
    ) const;

    // Zero-subprocess raw RGB24 encode with GPU bicubic/lanczos resize + gray-127 pad + patchify.
    Dsv41EncodedImage encode_raw_rgb24(
        const uint8_t* rgb24,
        int orig_w, int orig_h,
        const std::vector<int>& candidate_gpus = {},
        const std::string& detail = "low",
        bool use_lanczos = false
    ) const;

    // Encode an already-resized & (127,127,127)-padded RGB24 buffer [best_h * best_w * 3].
    Dsv41EncodedImage encode_rgb24_planned(
        const uint8_t* rgb24,
        const Dsv41ImagePlan& plan,
        const std::vector<int>& candidate_gpus = {}
    ) const;

    // Real-time streaming video frame encoder using Cached-KV Delta-ViT (6-14 ms/frame on 4x3090!).
    // Accepts JPEG/PNG/BMP bytes (raw_w==0) or raw RGB24 bytes (raw_w>0 && raw_h>0).
    Dsv41DeltaFrameResult encode_stream_frame(
        const std::string& session_id,
        const uint8_t* img_bytes, size_t img_len,
        int raw_w = 0, int raw_h = 0,
        const std::vector<int>& candidate_gpus = {},
        const std::string& detail = "low",
        bool force_keyframe = false,
        int halo_radius = 1,
        float patch_diff_thresh = 4.0f,
        bool return_full_embeds = false,
        int max_micro_crops = 3,
        double dt_ms = 0.0,
        bool update_svb = true
    ) const;

    // Zero-ViT-wait read of the already-encoded full-screen Spatial Velocity Bank embeds + tracks + event timeline.
    bool get_live_spatial_bank_embeds(
        const std::string& session_id,
        Dsv41EncodedImage& out_img,
        Dsv41SpatialVelocitySnapshot* out_svb = nullptr
    ) const;

    bool get_spatial_velocity_snapshot(
        const std::string& session_id,
        Dsv41SpatialVelocitySnapshot& out_svb
    ) const;

    void reset_stream_session(const std::string& session_id) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Dsv41VisionConfig cfg_;
    bool loaded_ = false;
};

// Launch bidirectional ViT Flash Attention (HD=64, H=16): WMMA BF16 Tensor Core on sm_80+ (or scalar fallback).
void launch_dsv41_vit_flash_attn_hd64(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    __nv_bfloat16* O, int N, cudaStream_t stream, bool force_scalar = false
);

// Generalized asymmetric ViT Flash Attention (Q: [16, M_q, 64], K/V: [16, N_kv, 64], O: [M_q, 1024]).
// Powers both full Keyframes (M_q == N_kv) and Cached-KV Delta-ViT frames (M_q << N_kv).
void launch_dsv41_vit_flash_attn_asym_hd64(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    __nv_bfloat16* O, int M_q, int N_kv, cudaStream_t stream, bool force_scalar = false
);

} // namespace dsv41
} // namespace hf
