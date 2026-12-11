#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "json.hpp"
namespace hf {

// ---------------------------------------------------------------------------
// Video / image ingestion for multimodal chat requests (C++20, CPU-only).
//
// Pipeline:
//   1. resolve_visual_source()     — map one image/video content block (OpenAI or
//      Anthropic shape) to a fetchable source string; extract_visual_attachments()
//      walks a whole messages array and count_visual_blocks() sizes a request.
//   2. classify_source()           — enforce VisualSourcePolicy (data: URI vs
//      http(s) URL vs local path) BEFORE anything reaches ffmpeg.
//   3. decode_video() / load_image() — ffmpeg CLI decode to raw RGB24 frames,
//      evenly sampled, scaled to a multiple of 32 px within the pixel budget.
//   4. preprocess_clip()           — normalize (x - mean) / std, pair frames
//      into temporal patches (temporal_patch_size), lay out [T, tp, H, W, 3].
//   5. plan_visual_tokens()        — compute the <|image_pad|> / <|video_pad|>
//      counts the chat encoder must emit.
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
    double pts_seconds = 0.0;        // presentation timestamp on the video clock
    std::vector<uint8_t> rgb;        // width * height * 3
    size_t bytes() const { return rgb.size(); }
};

// A decoded clip: evenly-sampled frames + source metadata.
struct VideoClip {
    std::string source;
    VisualKind kind = VisualKind::Video;
    double source_fps = 0.0;         // 0 when unknown
    double duration_seconds = 0.0;   // 0 when unknown
    double sample_fps = 0.0;         // effective rate of `frames` as decoded (0 = unknown)
    std::vector<VideoFrame> frames;  // chronological, already scaled

    size_t frame_count() const { return frames.size(); }
    // Number of temporal patches (frame pairs) after preprocessing. An odd tail
    // frame is paired with a repeat of itself.
    size_t temporal_patches() const {
        return (frames.size() + 1) / 2;
    }
};

// Preprocessing config mirroring video_preprocessor_config.json.
struct VisualPreprocessConfig {
    int patch_size = 16;
    int temporal_patch_size = 2;
    int merge_size = 2;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float std[3]  = {0.5f, 0.5f, 0.5f};
};

// Where a visual block's `source` may point. A `data:` URI is decoded here and
// handed to ffmpeg through a private temp file. Everything else is passed to
// ffmpeg verbatim, so it is refused unless an operator opts in: a bare path lets
// a client read any image/video on the host, and an http(s) URL turns the server
// into an SSRF proxy (ffmpeg follows redirects and opens private ranges).
struct VisualSourcePolicy {
    bool allow_data_uri = true;
    bool allow_http = false;        // http:// https:// — ffmpeg performs the fetch
    bool allow_local_file = false;  // bare filesystem path (no URL scheme)
};

// Options for ffmpeg frame extraction.
struct VideoDecodeOptions {
    int max_frames = 16;             // frame cap per clip
    int video_target_side = 448;     // videos: longest side a frame is scaled to (aligned)
    int64_t max_pixels = 589824;     // images: pixel budget for smart_resize (~576 tokens)
    int64_t min_pixels = 65536;      // images: floor from the checkpoint preprocessor (256x256)
    // Sampling rate. >0: the rate Qwen's own examples and processors use for video
    // (2 fps), so a 1 s clip costs 2 frames instead of a spread-out 16; when the
    // clip is longer than max_frames / fps the cap is spread over its duration.
    // 0: legacy behaviour, spread max_frames evenly over the whole clip.
    double sample_fps = 2.0;
    VisualSourcePolicy sources;      // what `source` may reference
    int subprocess_timeout_ms = 60000; // wall-clock cap for each ffmpeg/ffprobe run
};

// Something wrong with the media a client sent (disallowed source, unsupported
// container, undecodable payload, decode timeout). `what()` goes to the server
// log; `client_message()` is safe to return in an HTTP error body.
class VisualSourceError : public std::runtime_error {
public:
    VisualSourceError(std::string client_message, std::string detail)
        : std::runtime_error(std::move(detail)), client_(std::move(client_message)) {}
    const std::string& client_message() const noexcept { return client_; }
private:
    std::string client_;
};

// ---------------------------------------------------------------------------
// 1. Message parsing
// ---------------------------------------------------------------------------

// Fetchable source string of one image/video content block ("" when the block
// carries no usable source). Handles the OpenAI shapes
//   {"type":"image_url","image_url":{"url":...}} / {"type":"video_url",...}
// the Anthropic shape
//   {"type":"image","source":{"type":"base64","media_type":...,"data":...}}
//   {"type":"image","source":{"type":"url","url":...}}
// and (for video) an Anthropic-style list of frames under "video", of which only
// the first frame is used.
std::string resolve_visual_source(const nlohmann::json& part, VisualKind kind);

// Collect every image/video block from OpenAI/Anthropic-style messages, in order.
std::vector<VisualAttachment> extract_visual_attachments(const nlohmann::json& messages);

// Number of image/video content blocks in a messages array (request-size check).
size_t count_visual_blocks(const nlohmann::json& messages);

// Merged token grid of one decoded visual attachment, i.e. what the language
// model sees for it.
struct VisualGrid {
    int groups = 1;  // temporal groups (image: 1; video: one per temporal patch)
    int height = 0;  // merged grid rows per group
    int width = 0;   // merged grid cols per group
};

// Interleaved-MRoPE positions for a rendered prompt. Text tokens advance a
// running position on all three axes; every pad of a visual group (read in
// row-major order) gets t = start, h = start + row, w = start + col, and the
// running position continues at start + max(height, width) afterwards, the
// layout of the reference processor's get_rope_index(). `grids` lists the
// attachments in prompt order. Returns false when the pads in `ids` do not
// match `grids` exactly.
bool build_mrope_positions(const std::vector<int64_t>& ids, int64_t image_pad, int64_t video_pad,
                           const std::vector<VisualGrid>& grids, std::vector<int32_t>& pos3);

// ---------------------------------------------------------------------------
// 2. Decoding (ffmpeg CLI)
// ---------------------------------------------------------------------------

// Qwen-VL smart_resize (transformers Qwen2VLImageProcessor.smart_resize): both
// sides become a multiple of `factor`, the pixel count stays within
// [min_pixels, max_pixels] and the aspect ratio is kept as closely as possible;
// unconstrained sides round half-to-even like Python's round(). Returns
// {width, height}. Throws VisualSourceError for degenerate dimensions or an
// aspect ratio above 200, exactly like the reference.
std::pair<int, int> smart_resize(int height, int width, int64_t min_pixels, int64_t max_pixels,
                                 int factor);

// Decode a video into `opts.max_frames` evenly-sampled RGB frames scaled to a
// longest side of `opts.video_target_side` (32-aligned). `source` may be a data: URI (default), an http(s) URL or a
// local path, subject to `opts.sources`. Throws VisualSourceError when the
// source is not allowed or cannot be decoded.
VideoClip decode_video(const std::string& source,
                       const VideoDecodeOptions& opts = {},
                       const VisualPreprocessConfig& cfg = {});

// Decode a single image into one RGB frame (same scaling and source rules).
VideoFrame load_image(const std::string& source,
                      const VideoDecodeOptions& opts = {},
                      const VisualPreprocessConfig& cfg = {});

// ---------------------------------------------------------------------------
// 3. Preprocessing
// ---------------------------------------------------------------------------

// Normalized float tensor for the vision tower: [T, H, W, 3] per temporal patch,
// with the tp = temporal_patch_size frames of a patch stacked consecutively
// (the conv3d patch_embed consumes them separately).
// Pixel value v -> (v/255 - mean) / std.
// Frames are paired by temporal_patch_size (an odd tail repeats the last frame).
struct PreprocessedClip {
    std::vector<float> pixels;       // [T * tp, H, W, 3] normalized
    int width = 0;                   // per-frame width  (32-aligned)
    int height = 0;                  // per-frame height (32-aligned)
    int temporal_patches = 0;        // T
    int patches_per_frame = 0;       // (H/patch) * (W/patch)
    int tokens_per_patch = 0;        // patches_per_frame / merge_size^2
};

PreprocessedClip preprocess_clip(const VideoClip& clip,
                                 const VisualPreprocessConfig& cfg = {});

// ---------------------------------------------------------------------------
// 4. Token planning
// ---------------------------------------------------------------------------

struct VisualTokenPlan {
    int n_image_pads = 0;   // <|image_pad|> tokens for an image attachment
    int n_video_pads = 0;   // <|video_pad|> tokens for a video attachment
    int n_temporal_patches = 0;
    int tokens_per_patch = 0;
    // Per-temporal-patch timestamp strings ("<12.3 seconds>") for video.
    std::vector<std::string> timestamps;
};

// Compute the pad-token plan for one attachment given its decoded clip. Video
// timestamps are the midpoint of each frame pair on the frame clock
// (VideoFrame::pts_seconds as resampled by decode_video), NOT the source fps.
VisualTokenPlan plan_visual_tokens(const VideoClip& clip,
                                   const VisualPreprocessConfig& cfg = {});

// Build the full placeholder text for one attachment (vision_start ... vision_end
// wrappers included, timestamps for video), ready to splice into the prompt.
std::string build_visual_placeholder(const VisualAttachment& att,
                                     const VisualTokenPlan& plan);

// ---------------------------------------------------------------------------
// Building blocks shared with unit tests (not part of the request API).
// ---------------------------------------------------------------------------
namespace detail {

// Run argv[0] directly (never through a shell; a bare name is resolved through PATH
// like execvp), capture stdout. Throws
// VisualSourceError when the process cannot be started, exits non-zero or runs
// longer than timeout_ms (it is then SIGKILLed). `stderr_tail` (optional) gets
// the last few KB of the child's stderr.
std::string run_capture_timed(const std::vector<std::string>& argv, int timeout_ms,
                              std::string* stderr_tail);

// Enforce `policy` on `source`. Returns "data", "http" or "file".
// Throws VisualSourceError when the source is not allowed.
std::string classify_source(const std::string& source, const VisualSourcePolicy& policy);

// Classify a media payload by its magic bytes: "png", "jpeg", "gif", "webp",
// "bmp", "tiff", "mp4", "mkv", "avi", "ts", "ogg", "flv" — or "" when it is not
// a recognised image/video container (in particular playlists such as M3U8 or
// ffmpeg concat scripts, which ffmpeg would follow to other files/URLs).
std::string sniff_media_format(const std::string& bytes);

} // namespace detail
} // namespace hf
