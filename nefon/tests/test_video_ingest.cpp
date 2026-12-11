// Video/image ingestion (video_ingest): attachment extraction, source policy,
// container sniffing, preprocessing, token planning, placeholders, and the
// ffmpeg/ffprobe subprocess layer. CPU only; the real-decode section is skipped
// when ffmpeg is not installed.
//
// usage: test_video_ingest        Exit code: 0 = passed, 1 = failed.

#include "video_ingest.hpp"

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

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

std::string read_head(const std::string& path) {
    std::string out;
    if (FILE* fp = std::fopen(path.c_str(), "rb")) {
        char buf[64];
        out.assign(buf, std::fread(buf, 1, sizeof(buf), fp));
        std::fclose(fp);
    }
    return out;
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

    // --- 4b. Timestamps follow the FRAME clock, not the source fps -----------
    {
        // A 16 s / 30 fps video sampled to 16 frames sits at k seconds per frame.
        // With PR #3 the timestamps were computed from source_fps (30) instead,
        // i.e. 0.02 s, 0.08 s, ... for a 16 second clip.
        VideoClip vid;
        vid.kind = VisualKind::Video;
        vid.source_fps = 30.0;
        vid.duration_seconds = 16.0;
        vid.sample_fps = 1.0;
        for (int k = 0; k < 16; ++k) {
            auto f = make_frame(32, 32, 200);
            f.pts_seconds = static_cast<double>(k);
            vid.frames.push_back(f);
        }
        auto vp = plan_visual_tokens(vid, cfg);
        check(vp.timestamps.size() == 8, "plan: one timestamp per temporal patch (16 frames)");
        check(vp.timestamps[0] == "<0.5 seconds>" && vp.timestamps[1] == "<2.5 seconds>" &&
                  vp.timestamps[7] == "<14.5 seconds>",
              "plan: timestamps use the sampled frame clock, not source_fps");
        VisualAttachment va; va.kind = VisualKind::Video; va.source = "data:video/mp4;base64,AA";
        auto vph = build_visual_placeholder(va, vp);
        check(vph.rfind("<14.5 seconds><|vision_start|>", 0) == 0 || vph.find("<14.5 seconds><|vision_start|>") != std::string::npos,
              "placeholder: last video group carries its own timestamp");
    }

    // --- 4c. count_visual_blocks ---------------------------------------------
    {
        nlohmann::json msgs = nlohmann::json::parse(R"([
            {"role":"system","content":"sys"},
            {"role":"user","content":"text"},
            {"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA"}}]},
            {"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AA"}},
                                      {"type":"video","source":{"type":"base64","media_type":"video/mp4","data":"AA"}},
                                      {"type":"video_url","video_url":{"url":"data:video/mp4;base64,AA"}}]}])");
        check(count_visual_blocks(msgs) == 4, "count_visual_blocks: 4 blocks across 2 messages");
        check(count_visual_blocks(nlohmann::json::object()) == 0, "count_visual_blocks: non-array -> 0");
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

    // --- 6. Source policy: data: only unless the operator opts in ------------
    {
        VisualSourcePolicy def;
        check(detail::classify_source("data:image/png;base64,AAAA", def) == "data",
              "policy: data: URI accepted by default");
        auto refused = [](const std::string& src, const char* what) {
            try { detail::classify_source(src, VisualSourcePolicy{}); return false; }
            catch (const VisualSourceError& e) { std::printf("        -> %s\n", e.client_message().c_str()); return true; }
        };
        check(refused("/etc/hostname", "local"), "policy: bare local path refused by default");
        check(refused("/home/user/private/photo.jpg", "local"), "policy: local image path refused by default");
        check(refused("http://127.0.0.1:8080/health", "http"), "policy: http URL refused by default (SSRF)");
        check(refused("https://example.com/x.png", "https"), "policy: https URL refused by default (SSRF)");
        check(refused("file:///etc/hostname", "file"), "policy: file:// refused");
        check(refused("concat:/etc/hostname|/x", "concat"), "policy: concat: refused");
        check(refused("rtsp://10.0.0.1/stream", "rtsp"), "policy: rtsp:// refused");
        check(refused("", "empty"), "policy: empty source refused");
        check(refused(std::string("a\0b", 3), "nul"), "policy: NUL in source refused");

        VisualSourcePolicy local;
        local.allow_local_file = true;
        check(detail::classify_source("/srv/media/clip.mp4", local) == "file",
              "policy: --vision-allow-local-files accepts bare paths");
        bool still = false;
        try { detail::classify_source("http://x/y.png", local); } catch (const VisualSourceError&) { still = true; }
        check(still, "policy: allowing local files does not allow http");

        VisualSourcePolicy http;
        http.allow_http = true;
        check(detail::classify_source("http://127.0.0.1:9/a.png", http) == "http" &&
                  detail::classify_source("HTTPS://x/y.mp4", http) == "http",
              "policy: --vision-allow-http accepts http/https (case-insensitive scheme)");
        still = false;
        try { detail::classify_source("/etc/hostname", http); } catch (const VisualSourceError&) { still = true; }
        check(still, "policy: allowing http does not allow local paths");

        // decode entry points enforce it before any decoder runs.
        bool thrown = false;
        try { (void)load_image("/etc/hostname", VideoDecodeOptions{}); }
        catch (const VisualSourceError& e) { thrown = std::string(e.client_message()).find("/etc") == std::string::npos; }
        check(thrown, "load_image: local path refused, client message leaks no path");
        thrown = false;
        try { (void)decode_video("http://169.254.169.254/latest/meta-data", VideoDecodeOptions{}); }
        catch (const VisualSourceError&) { thrown = true; }
        check(thrown, "decode_video: metadata-service URL refused");
    }

    // --- 7. Container sniffing (playlists never reach the demuxer) -----------
    {
        const std::string png = std::string("\x89PNG\r\n\x1a\n", 8) + std::string(24, '\0');
        const std::string jpg = std::string("\xff\xd8\xff\xe0", 4) + std::string(24, '\0');
        const std::string webp = std::string("RIFF", 4) + std::string(4, '\0') + "WEBPVP8 " + std::string(16, '\0');
        const std::string avi = std::string("RIFF", 4) + std::string(4, '\0') + "AVI LIST" + std::string(16, '\0');
        std::string mp4(64, '\0');
        std::memcpy(mp4.data() + 4, "ftypisom", 8);
        check(detail::sniff_media_format(png) == "png", "sniff: PNG");
        check(detail::sniff_media_format(jpg) == "jpeg", "sniff: JPEG");
        check(detail::sniff_media_format(webp) == "webp", "sniff: WebP (not AVI: RIFF subtype)");
        check(detail::sniff_media_format(avi) == "avi", "sniff: AVI");
        check(detail::sniff_media_format(mp4) == "mp4", "sniff: MP4 (ftyp at offset 4)");
        check(detail::sniff_media_format("#EXTM3U\n#EXT-X-TARGETDURATION:10\nfile:///etc/hostname\n") == "",
              "sniff: M3U8 playlist is NOT a media container");
        check(detail::sniff_media_format("ffconcat version 1.0\nfile '/etc/hostname'\n") == "",
              "sniff: ffmpeg concat script is NOT a media container");
        check(detail::sniff_media_format("<html><body>") == "" && detail::sniff_media_format("") == "",
              "sniff: HTML / empty rejected");
    }

    // --- 8. Undecodable / non-media payloads fail with a clean error ---------
    {
        bool thrown = false;
        try { (void)load_image("data:image/png;base64,AAAA", VideoDecodeOptions{}); }
        catch (const VisualSourceError& e) {
            thrown = true;
            check(std::string(e.client_message()) == "unsupported image/video format",
                  "load_image: 3 junk bytes -> 'unsupported image/video format'");
        }
        check(thrown, "load_image: junk data: URI throws VisualSourceError");
        thrown = false;
        try { (void)load_image("data:image/png,%89PNG%0D%0A", VideoDecodeOptions{}); }
        catch (const VisualSourceError& e) { thrown = std::string(e.client_message()).find("base64") != std::string::npos; }
        check(thrown, "load_image: non-base64 data URI is rejected explicitly");
        // An M3U8 playlist with a valid media type label must not reach ffmpeg either.
        std::string m3u8 = "#EXTM3U\n#EXTINF:4.0,\nfile:///etc/hostname\n#EXT-X-ENDLIST\n";
        std::string b64;
        static const char* A = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (size_t i = 0; i < m3u8.size(); i += 3) {
            uint32_t v = static_cast<uint8_t>(m3u8[i]) << 16;
            if (i + 1 < m3u8.size()) v |= static_cast<uint8_t>(m3u8[i + 1]) << 8;
            if (i + 2 < m3u8.size()) v |= static_cast<uint8_t>(m3u8[i + 2]);
            b64 += A[(v >> 18) & 63]; b64 += A[(v >> 12) & 63];
            b64 += (i + 1 < m3u8.size()) ? A[(v >> 6) & 63] : '=';
            b64 += (i + 2 < m3u8.size()) ? A[v & 63] : '=';
        }
        thrown = false;
        try { (void)decode_video("data:video/mp4;base64," + b64, VideoDecodeOptions{}); }
        catch (const VisualSourceError& e) { thrown = std::string(e.client_message()) == "unsupported image/video format"; }
        check(thrown, "decode_video: labelled video/mp4 but an M3U8 playlist -> refused before ffmpeg");
    }

    // --- 9. Subprocess timeout + non-zero exit --------------------------------
    {
        auto t0 = std::chrono::steady_clock::now();
        bool timed_out = false;
        try { (void)detail::run_capture_timed({"/bin/sleep", "30"}, 400, nullptr); }
        catch (const VisualSourceError& e) { timed_out = std::string(e.client_message()).find("timed out") != std::string::npos; }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        check(timed_out && ms < 3000.0, "run_capture_timed: 'sleep 30' is killed at the 400 ms deadline");
        std::string tail;
        bool failed = false;
        try { (void)detail::run_capture_timed({"/bin/sh", "-c", "echo boom >&2; exit 3"}, 5000, &tail); }
        catch (const VisualSourceError&) { failed = true; }
        check(failed, "run_capture_timed: non-zero exit throws VisualSourceError");
        std::string out = detail::run_capture_timed({"/bin/echo", "-n", "ok"}, 5000, &tail);
        check(out == "ok", "run_capture_timed: stdout captured");
        failed = false;
        try { (void)detail::run_capture_timed({"/nonexistent/binary/xyz"}, 5000, &tail); }
        catch (const VisualSourceError&) { failed = true; }
        check(failed, "run_capture_timed: missing binary throws VisualSourceError (ENOENT)");
        // No shell: metacharacters are literal argv.
        out = detail::run_capture_timed({"/bin/echo", "-n", "a;touch /tmp/pwned $(id) `x`"}, 5000, &tail);
        check(out == "a;touch /tmp/pwned $(id) `x`", "run_capture_timed: argv is passed without a shell");
    }

    // --- 10. Real ffmpeg/ffprobe decode (skipped when not installed) ---------
    {
        std::string tail;
        // Detect ffmpeg/ffprobe on PATH by hand. A spawn failure further down is then
        // a real failure of this layer (e.g. a bare program name not resolved via
        // PATH), never mistaken for "ffmpeg is not installed".
        auto on_path = [](const char* prog) {
            const char* path = std::getenv("PATH");
            std::string p = path ? path : "/usr/bin:/bin";
            size_t start = 0;
            for (;;) {
                const size_t end = p.find(':', start);
                const std::string dir = p.substr(start, (end == std::string::npos ? p.size() : end) - start);
                if (!dir.empty() && ::access((dir + "/" + prog).c_str(), X_OK) == 0) return true;
                if (end == std::string::npos) return false;
                start = end + 1;
            }
        };
        const bool have_ffmpeg = on_path("ffmpeg") && on_path("ffprobe");
        // A bare program name must resolve through PATH (posix_spawnp), like a shell would.
        {
            bool ok = true;
            try { (void)detail::run_capture_timed({"true"}, 5000, &tail); }
            catch (const VisualSourceError& e) { ok = false; std::printf("        -> %s\n", e.what()); }
            check(ok, "run_capture_timed: bare program name is resolved via PATH");
        }
        if (!have_ffmpeg) {
            std::printf("  [skip] ffmpeg/ffprobe not found on PATH; skipping real decode checks\n");
        } else {
            auto make_tmp = [](const std::string& bytes) {
                std::string p = (std::filesystem::temp_directory_path() / "nefon_vi_test_XXXXXX").string();
                std::vector<char> buf(p.begin(), p.end()); buf.push_back('\0');
                int fd = ::mkstemp(buf.data());
                if (fd < 0) throw std::runtime_error("mkstemp failed");
                ssize_t left = static_cast<ssize_t>(bytes.size());
                const char* d = bytes.data();
                while (left > 0) { ssize_t w = ::write(fd, d, static_cast<size_t>(left)); if (w <= 0) break; d += w; left -= w; }
                ::close(fd);
                return std::string(buf.data());
            };
            struct Tmp { std::string p; ~Tmp() { if (!p.empty()) std::remove(p.c_str()); } };
            Tmp png{make_tmp(detail::run_capture_timed(
                {"ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=64x48", "-frames:v", "1",
                 "-c:v", "png", "-f", "image2pipe", "-"}, 30000, &tail))};
            Tmp mp4{make_tmp(detail::run_capture_timed(
                {"ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=green:s=64x48:r=30:d=16",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "frag_keyframe+empty_moov",
                 "-f", "mp4", "-"}, 120000, &tail))};
            Tmp jpg{make_tmp(detail::run_capture_timed(
                {"ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=64x48", "-frames:v", "1",
                 "-c:v", "mjpeg", "-f", "mjpeg", "-"}, 30000, &tail))};
            check(!png.p.empty() && detail::sniff_media_format(read_head(png.p)) == "png", "ffmpeg: generated PNG fixture");
            check(!mp4.p.empty() && detail::sniff_media_format(read_head(mp4.p)) == "mp4", "ffmpeg: generated MP4 fixture (16 s @ 30 fps)");

            VideoDecodeOptions o;  // default: 16 frames, images 65536..589824 px, video side 448
            o.sources.allow_local_file = true;
            VideoFrame f = load_image(png.p, o);
            // Images follow the checkpoint's smart_resize: a 64x48 image is below min_pixels
            // (65536) and is scaled up to 320x224, as transformers' own function returns.
            check(f.width == 320 && f.height == 224, "load_image: 64x48 -> 320x224 (smart_resize min_pixels, as the reference)");
            check(f.rgb.size() == 320u * 224u * 3u && f.rgb[0] > 235 && f.rgb[1] < 24 && f.rgb[2] < 24,
                  "load_image: pixels decoded as RGB24 (red stays red)");
            f = load_image(jpg.p, o);
            check(f.width == 320 && f.height == 224 && f.rgb.size() == 320u * 224u * 3u && f.rgb[2] > 200 && f.rgb[0] < 40,
                  "load_image: JPEG fixture decodes (blue)");
            {   // --vision-min-pixels: the floor can be raised so that small images get more tokens
                VideoDecodeOptions up = o;
                up.min_pixels = 230400;  // 480x480
                f = load_image(png.p, up);
                // transformers' own smart_resize(height=48, width=64, factor=32, min_pixels=230400) -> (416, 576)
                const std::string got = std::to_string(f.width) + "x" + std::to_string(f.height);
                check(f.width == 576 && f.height == 416,
                      ("load_image: --vision-min-pixels 230400 upscales 64x48 to 576x416 (smart_resize, as the reference), got " + got).c_str());
                const auto sr = smart_resize(448, 448, 230400, 589824, 32);
                check(sr.first == 480 && sr.second == 480,
                      "smart_resize: 448x448 with min_pixels 230400 -> 480x480 (265 tokens instead of 196)");
                const auto sr_default = smart_resize(448, 448, 65536, 589824, 32);
                check(sr_default.first == 448 && sr_default.second == 448,
                      "smart_resize: 448x448 keeps its size at the default floor (196 tokens)");
            }

            VideoClip clip = decode_video(mp4.p, o);
            check(clip.frames.size() == 16, "decode_video: 16 s clip sampled to 16 frames");
            check(std::abs(clip.sample_fps - 1.0) < 0.05 && std::abs(clip.source_fps - 30.0) < 0.1,
                  "decode_video: 16 s clip: the 2 fps default is capped to 16 frames (sample_fps=1.0), source_fps=30.0");
            bool pts_ok = true;
            for (size_t k = 0; k < clip.frames.size(); ++k) {
                if (std::abs(clip.frames[k].pts_seconds - static_cast<double>(k)) > 1e-6 || clip.frames[k].rgb.size() != 448u * 352u * 3u) pts_ok = false;
            }
            check(pts_ok, "decode_video: frame k sits at k seconds");
            // A 3 s clip at the default 2 fps costs 6 frames (was 16 spread over the clip).
            Tmp mp4_3s{make_tmp(detail::run_capture_timed(
                {"ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=64x48:r=30:d=3",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "frag_keyframe+empty_moov",
                 "-f", "mp4", "-"}, 120000, &tail))};
            {
                VideoDecodeOptions o3;  // default: 2 fps, at most 16 frames
                o3.sources.allow_local_file = true;
                VideoClip c3 = decode_video(mp4_3s.p, o3);
                bool ok3 = c3.frames.size() == 6 && std::abs(c3.sample_fps - 2.0) < 0.05 &&
                           std::abs(c3.frames[1].pts_seconds - 0.5) < 1e-6;
                VideoDecodeOptions o0 = o3;
                o0.sample_fps = 0.0;    // legacy: spread the cap over the clip
                VideoClip c0 = decode_video(mp4_3s.p, o0);
                ok3 = ok3 && c0.frames.size() == 16 && std::abs(c0.sample_fps - 16.0 / 3.0) < 0.05;
                VideoDecodeOptions o12 = o3;
                o12.sample_fps = 12.0;   // explicit rates are capped too
                VideoClip c12 = decode_video(mp4_3s.p, o12);
                ok3 = ok3 && c12.frames.size() == 16;
                check(ok3, "decode_video: 3 s clip -> 6 frames at the 2 fps default; fps 0 spreads 16; 12 fps is capped at 16");
            }
            auto plan = plan_visual_tokens(clip, cfg);
            check(plan.timestamps.size() == 8 && plan.timestamps[0] == "<0.5 seconds>" &&
                      plan.timestamps[7] == "<14.5 seconds>" && plan.n_video_pads == 8 * 14 * 11,
                  "decode_video: real clip -> timestamps 0.5..14.5 s, 8*(14*11) video pads");

            // A local path that is not media is refused before ffmpeg (opt-in mode).
            bool thrown = false;
            try { (void)load_image("/etc/hostname", o); } catch (const VisualSourceError&) { thrown = true; }
            check(thrown, "load_image: opt-in local path that is not media -> refused");
        }
    }

    // --- 11. Interleaved-MRoPE positions (hand-computed examples) --------------
    {
        const int64_t IMG = 248056, VID = 248057;
        std::vector<int32_t> p;
        std::vector<int64_t> ids = {7, IMG, IMG, IMG, IMG, 9};
        VisualGrid g{1, 2, 2};
        check(build_mrope_positions(ids, IMG, VID, {g}, p) &&
                  p == std::vector<int32_t>{0, 0, 0, 1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 2, 2, 3, 3, 3},
              "mrope: 2x2 image -> (t=start, h=start+row, w=start+col); text resumes at start+max(H,W)");
        ids = {7, VID, VID, VID, VID, 9, VID, VID, VID, VID, 11};
        VisualGrid v{2, 2, 2};
        check(build_mrope_positions(ids, IMG, VID, {v}, p) &&
                  p == std::vector<int32_t>{0, 0, 0, 1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 2, 2, 3, 3, 3,
                                           4, 4, 4, 4, 4, 5, 4, 5, 4, 4, 5, 5, 6, 6, 6},
              "mrope: video temporal groups each start at the running text position");
        ids = {IMG, IMG, IMG, 5};
        VisualGrid r{1, 1, 3};
        check(build_mrope_positions(ids, IMG, VID, {r}, p) &&
                  p == std::vector<int32_t>{0, 0, 0, 0, 0, 1, 0, 0, 2, 3, 3, 3},
              "mrope: 1x3 grid -> text resumes at start + max(H, W)");
        ids = {IMG, IMG, IMG, IMG, IMG, IMG, IMG, IMG, 5, 6};   // 2 images of 2x2, no text between
        std::vector<VisualGrid> two = {VisualGrid{1, 2, 2}, VisualGrid{1, 2, 2}};
        check(build_mrope_positions(ids, IMG, VID, two, p) &&
                  p == std::vector<int32_t>{0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1,
                                           2, 2, 2, 2, 2, 3, 2, 3, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5},
              "mrope: two back-to-back images start at each other's end position");
        check(!build_mrope_positions({IMG, IMG, IMG, IMG, IMG, IMG, 5, 6}, IMG, VID, two, p),
              "mrope: two grids but pads for only 1.5 -> false");
        check(!build_mrope_positions({IMG, IMG, IMG}, IMG, VID, {}, p), "mrope: pads without a grid -> false");
        check(!build_mrope_positions({IMG, IMG}, IMG, VID, {g}, p), "mrope: too few pads -> false");
        check(!build_mrope_positions({7, 8}, IMG, VID, {g}, p), "mrope: grid without pads -> false");
        check(!build_mrope_positions({IMG, IMG, 7, IMG, IMG}, IMG, VID, {g}, p), "mrope: text inside a group -> false");
        std::vector<int64_t> tids = {5, 6, 7, 8};
        check(build_mrope_positions(tids, IMG, VID, {}, p) &&
                  p == std::vector<int32_t>{0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3},
              "mrope: text-only prompt -> slot position on all three axes");
    }

    // --- smart_resize: golden values from transformers Qwen2VLImageProcessor.smart_resize
    // (factor 32, min 65536, max 589824): the checkpoint's own sizing rule.
    {
        struct Case { int h, w, hb, wb; };
        const Case cases[] = {
            {448, 448, 448, 448}, {1920, 1080, 1024, 576}, {1080, 1920, 576, 1024}, {100, 100, 256, 256},
            {32, 32, 256, 256}, {31, 31, 256, 256}, {1, 1, 256, 256}, {3000, 2000, 928, 608},
            {300, 250, 288, 256}, {56, 56, 256, 256}, {768, 768, 768, 768}, {1024, 1024, 768, 768},
            {501, 333, 512, 320}, {1000, 17, 1984, 64}, {16, 16, 256, 256}, {48, 48, 256, 256},
            {80, 48, 352, 224}, {112, 112, 256, 256}, {96, 160, 224, 352}, {33, 33, 256, 256},
            {47, 47, 256, 256}, {79, 79, 256, 256}, {820, 820, 768, 768}, {769, 769, 768, 768},
            {767, 767, 768, 768}, {1536, 1536, 768, 768}, {6000, 6000, 768, 768}, {199, 1, 3616, 32},
        };
        int bad = 0;
        for (const auto& c : cases) {
            const auto [w, h] = hf::smart_resize(c.h, c.w, 65536, 589824, 32);
            if (w != c.wb || h != c.hb) {
                ++bad;
                std::printf("    h=%d w=%d -> %dx%d, want %dx%d\n", c.h, c.w, w, h, c.wb, c.hb);
            }
        }
        check(bad == 0, "smart_resize: 28 sizes match the reference (half-to-even rounding, min/max budget)");
        int rejected = 0;
        for (const auto& [h, w] : std::vector<std::pair<int, int>>{
                 {17, 4000}, {100000, 2}, {2048, 1}, {65536, 1}, {0, 10}, {10, 0}})
            try {
                (void)hf::smart_resize(h, w, 65536, 589824, 32);
            } catch (const hf::VisualSourceError&) {
                ++rejected;
            }
        check(rejected == 6, "smart_resize: aspect ratio > 200 and degenerate sizes are rejected");
    }

    // --- LM position table against the checkpoint's reference implementation -------------
    // fixtures/vision/mrope_{spec,reference}.txt were produced with transformers'
    // Qwen4MoeModel.get_rope_index() for a prompt mixing text, one image and a
    // timestamped video. The fixtures live next to the test sources, so a build that
    // cannot see them skips this check visibly instead of failing.
    {
        const std::filesystem::path here = std::filesystem::path(__FILE__).parent_path();
        const auto spec_p = here / "fixtures" / "vision" / "mrope_spec.txt";
        const auto ref_p = here / "fixtures" / "vision" / "mrope_reference.txt";
        if (!std::filesystem::exists(spec_p) || !std::filesystem::exists(ref_p)) {
            std::printf("  [skip] mrope reference fixtures not found next to the test sources\n");
        } else {
            std::ifstream spec(spec_p), ref(ref_p);
            int n = 0, n_att = 0;
            spec >> n >> n_att;
            std::vector<VisualGrid> grids(n_att);
            for (auto& g : grids) spec >> g.groups >> g.height >> g.width;
            std::vector<int64_t> ids;
            ids.reserve(n);
            for (int i = 0; i < n; ++i) {
                std::string tok;
                spec >> tok;
                ids.push_back(std::stoll(tok.substr(0, tok.find(':'))));
            }
            std::string note;
            std::getline(ref, note);  // leading comment line
            int rn = 0, ref_delta = 0;
            ref >> rn >> ref_delta;
            std::vector<int32_t> want;  // axis-major: [axis * rn + token]
            want.reserve(static_cast<size_t>(3) * rn);
            for (int i = 0; i < 3 * rn; ++i) {
                int32_t v = 0;
                ref >> v;
                want.push_back(v);
            }
            std::vector<int32_t> pos3;  // token-major: [token * 3 + axis]
            bool same = rn == n && build_mrope_positions(ids, 248056, 248057, grids, pos3) &&
                        pos3.size() == want.size();
            int diff_at = -1;
            for (size_t i = 0; same && i < pos3.size(); ++i) {
                const size_t tok = i / 3, axis = i % 3;
                if (pos3[i] != want[static_cast<size_t>(axis) * rn + tok]) diff_at = static_cast<int>(i / 3);
            }
            check(same && diff_at < 0,
                  ("mrope: " + std::to_string(n) + "-token text+image+video prompt matches transformers get_rope_index() exactly" +
                   (diff_at >= 0 ? " (first difference at token " + std::to_string(diff_at) + ")" : "")).c_str());
            const int delta = pos3.empty() ? 0 : *std::max_element(pos3.begin(), pos3.end()) + 1 - n;
            check(delta == ref_delta,
                  ("mrope: decode delta equals the reference (" + std::to_string(ref_delta) + ")").c_str());
        }
    }

    std::printf(g_fail ? "FAILED: %d check(s)\n" : "PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}