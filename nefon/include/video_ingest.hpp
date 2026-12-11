#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "json.hpp"

namespace hf {

// ---------------------------------------------------------------------------
// Video / image ingestion for multimodal chat requests (C++20, CPU-only).
//
// Pipeline:
//   1. extract_visual_attachments()  — walk OpenAI/Anthropic message arrays,
//      collect image_url / video_url / image / video blocks with their source.
//   2. decode_video() / load_image() — ffmpeg CLI decode to raw RGB24 frames,
//      evenly sampled, scaled to a multiple of 32 px within the pixel budget.
//   3. preprocess_clip()             — normalize (x - mean) / std, pair frames
//      into temporal patches (temporal_patch_size), lay out [T, H, W, 3] float.
//   4. plan_visual_tokens()          — compute the <|image_pad|> / <|video_pad|>
//      token counts the chat encoder must emit (matches processing_qwen4.py).
// ---------------------------------------------------------------------------

enum class VisualKind { Image, Video };

struct VisualAttachment {
    VisualKind kind = VisualKind::Image;
    int message_index = -1;          // index into the messages array
    std::string source;              // data: URI, http(s) URL, or local path
    std::string media_type;          // e.g. "video/mp4", "image/png" (may be empty)
};

// One decoded RGB frame (row-major, 3 channels interleaved).
struct VideoFrame {
    int width = 0;
    int height = 0;
    double pts_seconds = 0.0;        // presentation timestamp
    std::vector<uint8_t> rgb;        // width * height * 3
    size_t bytes() const { return rgb.size(); }
};

// A decoded clip: evenly-sampled frames + source metadata.
struct VideoClip {
    std::string source;
    VisualKind kind = VisualKind::Video;
    double source_fps = 0.0;         // 0 when unknown
    double duration_seconds = 0.0;   // 0 when unknown
    std::vector<VideoFrame> frames;  // chronological, already scaled

    size_t frame_count() const { return frames.size(); }
    // Number of temporal patches (frame pairs) after preprocessing.
    size_t temporal_patches() const {
        return (frames.size() + 1) / 2; // odd tail frame gets a zero-padded pair
    }
};

// Preprocessing config mirroring video_preprocessor_config.json.
struct VisualPreprocessConfig {
    int patch_size = 16;
    int temporal_patch_size = 2;
    int merge_size = 2;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float std[3]  = {0.5f, 0.5f, 0.5f};
    // Pixel budget from size.longest_edge / shortest_edge.
    int64_t max_pixels = 25165824;
    int64_t min_pixels = 4096;

    // Side length every decoded frame is scaled to (multiple of patch*merge).
    int aligned_side(int want) const {
        int factor = patch_size * merge_size; // 32
        int a = (want + factor / 2) / factor * factor;
        return a < factor ? factor : a;
    }
};

// Options for ffmpeg frame extraction.
struct VideoDecodeOptions {
    int max_frames = 16;             // evenly-sampled frame cap
    int target_side = 448;           // requested output side (aligned internally)
    double sample_fps = 0.0;         // >0: sample at this fps instead of max_frames
};

// ---------------------------------------------------------------------------
// 1. Message parsing
// ---------------------------------------------------------------------------

// Collect every image/video block from OpenAI-style messages.
// Handles content arrays with blocks of type:
//   image_url / image  -> {"url": ...} or {"source": {"type":"base64","data":...}}
//   video_url / video  -> {"url": ...} or list of frame URLs or {"source": ...}
// Returns attachments in message order; `source` is resolved to a fetchable
// string (data URI kept as-is, http URL kept, local path kept).
std::vector<VisualAttachment> extract_visual_attachments(const nlohmann::json& messages);

// ---------------------------------------------------------------------------
// 2. Decoding (ffmpeg CLI)
// ---------------------------------------------------------------------------

// Decode a video into `opts.max_frames` evenly-sampled RGB frames scaled to
// a 32-aligned side. `source` may be a data: URI, http(s) URL, or local path.
// Throws std::runtime_error on decode failure.
VideoClip decode_video(const std::string& source,
                       const VideoDecodeOptions& opts = {},
                       const VisualPreprocessConfig& cfg = {});

// Decode a single image into one RGB frame (same scaling rules).
VideoFrame load_image(const std::string& source,
                      const VideoDecodeOptions& opts = {},
                      const VisualPreprocessConfig& cfg = {});

// ---------------------------------------------------------------------------
// 3. Preprocessing
// ---------------------------------------------------------------------------

// Normalized float tensor for the vision tower: [T, tp, H, W, 3] where T is
// the number of temporal patches and tp = temporal_patch_size frames are kept
// stacked per patch (the conv3d patch_embed consumes them separately).
// Pixel value v -> (v/255 - mean) / std.
// Frames are paired by temporal_patch_size (odd tail padded with the last
// frame). Returns the flat buffer plus the patch grid for token planning.
struct PreprocessedClip {
    std::vector<float> pixels;       // [T, H, W, 3] normalized
    int width = 0;                   // per-frame width  (32-aligned)
    int height = 0;                  // per-frame height (32-aligned)
    int temporal_patches = 0;        // T
    int patches_per_frame = 0;       // (H/patch) * (W/patch)
    int tokens_per_patch = 0;        // patches_per_frame / merge_size^2
};

PreprocessedClip preprocess_clip(const VideoClip& clip,
                                 const VisualPreprocessConfig& cfg = {});

// ---------------------------------------------------------------------------
// 4. Token planning (matches processing_qwen4.py replace_image/video_token)
// ---------------------------------------------------------------------------

struct VisualTokenPlan {
    int n_image_pads = 0;   // <|image_pad|> tokens for an image attachment
    int n_video_pads = 0;   // <|video_pad|> tokens for a video attachment
    int n_temporal_patches = 0;
    int tokens_per_patch = 0;
    // Per-temporal-patch timestamp strings ("<12.3 seconds>") for video.
    std::vector<std::string> timestamps;
};

// Compute the pad-token plan for one attachment given its decoded clip.
VisualTokenPlan plan_visual_tokens(const VideoClip& clip,
                                   const VisualPreprocessConfig& cfg = {});

// Build the full placeholder text for one attachment (vision_start ... vision_end
// wrappers included, timestamps for video), ready to splice into the prompt.
// `plan` comes from plan_visual_tokens().
std::string build_visual_placeholder(const VisualAttachment& att,
                                     const VisualTokenPlan& plan);

} // namespace hf