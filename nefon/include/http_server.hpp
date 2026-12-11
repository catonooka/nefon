#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "engine.hpp"
#include "tokenizer.hpp"
#include "chat_encoder.hpp"
#include "vision_tower.hpp"

namespace hf {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8902;
    std::string model_id = "qwen4-35b-a3b-heretic-exl3-4bpw";
    int default_max_tokens = 4096;
    int cap_max_tokens = 32768;
    int max_context_override = 0; // 0 = use engine_.total_context_capacity()
    std::string model_dir;        // model weights dir; enables the vision tower
    // --- Multimodal (image/video) requests ---
    // --no-vision: never load the vision tower; a request that carries an image
    // or video block then fails with HTTP 400 instead of silently running the
    // placeholder tokens through a text-only model.
    bool vision_enabled = true;
    bool ngram_draft = true;                // --no-ngram-draft: prompt-lookup drafting off (bit-reproducible greedy)
    int vision_max_attachments = 16;       // --vision-max-attachments (per request)
    bool vision_allow_http = false;        // --vision-allow-http: ffmpeg fetches http(s) URLs (SSRF risk)
    bool vision_allow_local_files = false; // --vision-allow-local-files: ffmpeg opens host paths
    int64_t vision_max_pixels = 589824;     // --vision-max-pixels: image budget (Qwen-VL smart_resize), ~576 tokens
    int64_t vision_min_pixels = 65536;      // --vision-min-pixels: floor for small images (256x256); raise it for small text
    int vision_video_side = 448;            // --vision-video-side: longest side for video frames
    double vision_video_fps = 2.0;          // --vision-video-fps: frame sampling rate (0 = spread the cap)
    // Cap on <think> tokens per request, so a turn still ends in an answer or tool call:
    // >0 fixed budget, 0 = half of the request's max_tokens, <0 off (the default: forcing
    // </think> changes what the model writes, so an operator has to ask for it).
    int think_budget = -1;
    int photon_threshold = 8192;
};

// 100% Standalone C++20 OpenAI-Compatible HTTP/1.1 + SSE Server (zero Python at runtime).
// Exposes:
//   GET  /health
//   GET  /v1/models
//   POST /v1/chat/completions  (streaming SSE & non-streaming, reasoning_content, tool_calls, timings)
class OpenAiHttpServer {
public:
    OpenAiHttpServer(HyperFoldEngine& engine,
                     const Qwen4Tokenizer& tokenizer,
                     const ServerConfig& cfg);

    // Blocking listen loop (handles SIGINT/SIGTERM cleanly).
    void run();
    void stop();

private:
    int64_t sample_token_from_logits(
        const std::vector<float>& logits,
        float temperature,
        float top_p,
        int top_k,
        uint64_t& rng_state) const;

    // Decode + embed every visual attachment found in `messages` (OpenAI
    // image_url / video_url blocks, Anthropic image / video blocks). Returns
    // `out_messages`: a copy of `messages` with each visual block replaced by
    // a text block holding the full vision placeholder
    // (<|vision_start|> + N pad tokens + <|vision_end|>), and `out_rows`: the
    // concatenated ViT embedding rows [N_total, 2048] FP32 in attachment
    // order, and `out_grids`: the merged token grid of each attachment (for the
    // MRoPE positions). Returns false when the request carries no visual attachments.
    bool prepare_visuals(const nlohmann::json& messages,
                         nlohmann::json& out_messages,
                         std::vector<float>& out_rows,
                         std::vector<VisualGrid>& out_grids) const;

    // Scan rendered prompt IDs for <|image_pad|>/<|video_pad|> and register the
    // ViT embedding rows at those absolute positions via the engine override,
    // and installs the Interleaved-MRoPE (t, h, w) positions of the visual tokens
    // (`grids`, attachment order) via the engine's position override.
    // Must be called under gen_mtx_, right before the prefill that consumes it.
    void apply_visual_override(const std::vector<int64_t>& prompt_ids,
                               const std::vector<float>& visual_rows,
                               const std::vector<VisualGrid>& grids) const;

    HyperFoldEngine& engine_;
    const Qwen4Tokenizer& tok_;
    Qwen4ChatEncoder chat_;
    ServerConfig cfg_;
    std::unique_ptr<VisionTower> vision_;
    std::mutex gen_mtx_;
    std::atomic<uint64_t> req_count_{0};
    std::atomic<uint64_t> err_count_{0};
    std::atomic<bool> busy_{false};
    float calibrated_m1_ms_[2] = {0.0f, 0.0f}; // [0]=dense (<2048), [1]=sparse (>=2048); guarded by gen_mtx_
    void* svr_ptr_ = nullptr;
};

} // namespace hf
