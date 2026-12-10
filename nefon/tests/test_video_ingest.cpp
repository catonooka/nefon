// Video/image ingestion (video_ingest): attachment extraction, preprocessing,
// token planning, placeholders. CPU only, no ffmpeg / no model weights.
//
// usage: test_video_ingest        Exit code: 0 = passed, 1 = failed.

#include "video_ingest.hpp"

#include <cmath>
#include <cstdio>
#include <string>

using namespace hf;

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    std::printf("  [%s] %s\n", cond ? "ok  " : "FAIL", what);
    if (!cond) ++g_fail;
}

VideoFrame make_frame(int w, int h, uint8_t fill) {
    VideoFrame f;
    f.width = w;
    f.height = h;
    f.rgb.assign(static_cast<size_t>(w) * h * 3, fill);
    return f;
}

} // namespace

int main() {
    VisualPreprocessConfig cfg; // patch 16, tp 2, merge 2

    // --- 1. Attachment extraction (OpenAI + Anthropic shapes) ---------------
    {
        nlohmann::json msgs = nlohmann::json::array();
        msgs.push_back({{"role", "user"}, {"content", "plain text only"}});
        msgs.push_back({{"role", "user"}, {"content", nlohmann::json::array({
            nlohmann::json({{"type", "text"}, {"text", "describe"}}),
            nlohmann::json({{"type", "image_url"},
                            {"image_url", {{"url", "data:image/png;base64,AAAA"}}}}),
            nlohmann::json({{"type", "video_url"},
                            {"video_url", {{"url", "https://x/v.mp4"}}}}),
        })}});
        msgs.push_back({{"role", "user"}, {"content", nlohmann::json::array({
            nlohmann::json({{"type", "image"},
                            {"source", {{"type", "base64"}, {"media_type", "image/jpeg"},
                                        {"data", "/9j/4AAQ"}}}}),
            nlohmann::json({{"type", "video"},
                            {"source", {{"type", "base64"}, {"media_type", "video/mp4"},
                                        {"data", "AAAA"}}}}),
        })}});
        auto atts = extract_visual_attachments(msgs);
        check(atts.size() == 4, "extract: 4 attachments from 3 messages");
        check(atts[0].kind == VisualKind::Image &&
                  atts[0].source == "data:image/png;base64,AAAA",
              "extract: OpenAI image_url passes through");
        check(atts[1].kind == VisualKind::Video &&
                  atts[1].source == "https://x/v.mp4",
              "extract: OpenAI video_url passes through");
        check(atts[2].kind == VisualKind::Image &&
                  atts[2].source == "data:image/jpeg;base64,/9j/4AAQ",
              "extract: Anthropic base64 image -> data URI");
        check(atts[3].kind == VisualKind::Video &&
                  atts[3].source == "data:video/mp4;base64,AAAA",
              "extract: Anthropic base64 video -> data URI");
        check(atts[2].message_index == 2, "extract: message_index tracked");
    }

    // --- 2. Preprocessing (4 frames 96x64 -> 2 temporal patches) ------------
    {
        VideoClip clip;
        clip.kind = VisualKind::Video;
        clip.source_fps = 1.0;
        for (int i = 0; i < 4; ++i) clip.frames.push_back(make_frame(96, 64, 255));
        clip.frames[1].rgb[0] = 0; // pixel (0,0) of frame 1 -> 0/255

        auto pp = preprocess_clip(clip, cfg);
        check(pp.temporal_patches == 2, "preprocess: T = ceil(4/2) = 2");
        check(pp.patches_per_frame == (64 / 16) * (96 / 16), "preprocess: patch grid 4x6");
        check(pp.tokens_per_patch == 6, "preprocess: 24 patches / merge^2 = 6 tokens");
        check(pp.pixels.size() == 2u * 2u * 64u * 96u * 3u, "preprocess: [T,tp,H,W,3] size");
        // frame 0 pixel (0,0) = 255 -> (255/255 - 0.5)/0.5 = 1.0
        check(std::abs(pp.pixels[0] - 1.0f) < 1e-5f, "preprocess: 255 -> +1.0 normalized");
        // frame 1 pixel (0,0) = 0 -> (0 - 0.5)/0.5 = -1.0; offset = tp*H*W*3... k=1
        size_t off = static_cast<size_t>(1) * 64 * 96 * 3;
        check(std::abs(pp.pixels[off] + 1.0f) < 1e-5f, "preprocess: 0 -> -1.0 normalized");
        // second temporal patch starts at T-offset 2*tp*H*W*3
        check(pp.pixels.size() > 2u * 2u * 64u * 96u * 3u - 1, "preprocess: buffer complete");
    }

    // --- 3. Odd frame count (5 frames -> 3 patches, tail padded) ------------
    {
        VideoClip clip;
        clip.kind = VisualKind::Video;
        for (int i = 0; i < 5; ++i) clip.frames.push_back(make_frame(32, 32, 128));
        auto pp = preprocess_clip(clip, cfg);
        check(pp.temporal_patches == 3, "preprocess: odd tail -> ceil(5/2) = 3 patches");
        check(pp.pixels.size() == 3u * 2u * 32u * 32u * 3u, "preprocess: padded buffer size");
    }

    // --- 4. Token planning ---------------------------------------------------
    {
        VideoClip img;
        img.kind = VisualKind::Image;
        img.frames.push_back(make_frame(96, 64, 200));
        auto ip = plan_visual_tokens(img, cfg);
        check(ip.n_image_pads == 6 && ip.n_video_pads == 0, "plan: image -> 6 image_pads");

        VideoClip vid;
        vid.kind = VisualKind::Video;
        vid.source_fps = 1.0;
        for (int i = 0; i < 4; ++i) vid.frames.push_back(make_frame(96, 64, 200));
        auto vp = plan_visual_tokens(vid, cfg);
        check(vp.n_video_pads == 12, "plan: video -> T*tokens_per_patch = 12 video_pads");
        check(vp.timestamps.size() == 2, "plan: one timestamp per temporal patch");
        check(vp.timestamps[0] == "<0.5 seconds>" && vp.timestamps[1] == "<2.5 seconds>",
              "plan: midpoint timestamps at 1 fps");
    }

    // --- 5. Placeholders ------------------------------------------------------
    {
        VisualAttachment ia; ia.kind = VisualKind::Image; ia.source = "data:image/png;base64,AA";
        VideoClip img; img.kind = VisualKind::Image;
        img.frames.push_back(make_frame(96, 64, 200));
        auto ip = plan_visual_tokens(img, cfg);
        auto ph = build_visual_placeholder(ia, ip);
        check(ph.find("<|vision_start|>") == 0, "placeholder: image starts with vision_start");
        int n = 0;
        for (size_t p = ph.find("<|image_pad|>"); p != std::string::npos;
             p = ph.find("<|image_pad|>", p + 1)) ++n;
        check(n == 6, "placeholder: 6 image_pad tokens");
        check(ph.substr(ph.size() - 14) == "<|vision_end|>", "placeholder: ends with vision_end");

        VisualAttachment va; va.kind = VisualKind::Video; va.source = "https://x/v.mp4";
        VideoClip vid; vid.kind = VisualKind::Video; vid.source_fps = 1.0;
        for (int i = 0; i < 4; ++i) vid.frames.push_back(make_frame(96, 64, 200));
        auto vp = plan_visual_tokens(vid, cfg);
        auto vph = build_visual_placeholder(va, vp);
        check(vph.find("<0.5 seconds>") != std::string::npos &&
                  vph.find("<2.5 seconds>") != std::string::npos,
              "placeholder: video carries per-patch timestamps");
        n = 0;
        for (size_t p = vph.find("<|video_pad|>"); p != std::string::npos;
             p = vph.find("<|video_pad|>", p + 1)) ++n;
        check(n == 12, "placeholder: 12 video_pad tokens");
        check(vph.find("<|image_pad|>") == std::string::npos,
              "placeholder: video uses video_pad, not image_pad");
    }

    std::printf(g_fail ? "FAILED: %d check(s)\n" : "PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}