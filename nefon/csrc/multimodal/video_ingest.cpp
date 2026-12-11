#include "video_ingest.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace hf {

namespace {

struct TempFileGuard {
    std::string path;
    ~TempFileGuard() {
        if (!path.empty()) std::remove(path.c_str());
    }
};

// Spawn an external binary directly via fork()+execvp() (NO shell invocation,
// eliminating shell command injection on untrusted URLs/paths).
class ExecStdoutPipe {
public:
    explicit ExecStdoutPipe(const std::vector<std::string>& argv) {
        if (argv.empty()) throw std::runtime_error("ExecStdoutPipe: empty argv");
        int pfd[2];
        if (::pipe(pfd) != 0) throw std::runtime_error("pipe() failed");

        pid_t pid = ::fork();
        if (pid < 0) {
            ::close(pfd[0]);
            ::close(pfd[1]);
            throw std::runtime_error("fork() failed");
        }
        if (pid == 0) {
            ::close(pfd[0]);
            ::dup2(pfd[1], STDOUT_FILENO);
            ::close(pfd[1]);
            int devnull = ::open("/dev/null", O_WRONLY);
            if (devnull >= 0) {
                ::dup2(devnull, STDERR_FILENO);
                ::close(devnull);
            }
            std::vector<char*> cargv;
            cargv.reserve(argv.size() + 1);
            for (const auto& s : argv) cargv.push_back(const_cast<char*>(s.c_str()));
            cargv.push_back(nullptr);
            ::execvp(cargv[0], cargv.data());
            ::_exit(127);
        }
        ::close(pfd[1]);
        pid_ = pid;
        fp_ = ::fdopen(pfd[0], "rb");
        if (!fp_) {
            ::close(pfd[0]);
            int st = 0;
            ::waitpid(pid_, &st, 0);
            pid_ = -1;
            throw std::runtime_error("fdopen() failed");
        }
    }

    ~ExecStdoutPipe() { close(); }
    ExecStdoutPipe(const ExecStdoutPipe&) = delete;
    ExecStdoutPipe& operator=(const ExecStdoutPipe&) = delete;

    FILE* file() const { return fp_; }

    int close() {
        int rc = 0;
        if (fp_) {
            std::fclose(fp_);
            fp_ = nullptr;
        }
        if (pid_ > 0) {
            int status = 0;
            while (::waitpid(pid_, &status, 0) < 0 && errno == EINTR) {}
            pid_ = -1;
            if (WIFEXITED(status)) rc = WEXITSTATUS(status);
            else rc = -1;
        }
        return rc;
    }

private:
    pid_t pid_ = -1;
    FILE* fp_ = nullptr;
};

// ---------------------------------------------------------------------------
// Minimal base64 decoder (standard alphabet, whitespace tolerant).
// ---------------------------------------------------------------------------
std::string base64_decode(const std::string& in) {
    static const std::array<int8_t, 256> T = [] {
        std::array<int8_t, 256> t{};
        for (int i = 0; i < 256; ++i) t[i] = -1;
        const char* A = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) t[static_cast<unsigned char>(A[i])] = static_cast<int8_t>(i);
        return t;
    }();
    std::string out;
    out.reserve(in.size() / 4 * 3 + 3);
    int acc = 0, bits = 0;
    for (char c : in) {
        if (c == '=' || c == '\n' || c == '\r' || c == ' ' || c == '\t') continue;
        int8_t v = T[static_cast<unsigned char>(c)];
        if (v < 0) continue; // skip non-alphabet chars defensively
        acc = (acc << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((acc >> bits) & 0xFF));
        }
    }
    return out;
}

// Split "data:<mediatype>[;base64],<payload>" -> (media_type, payload, is_b64).
// Non-data sources pass through with is_b64=false.
void parse_data_uri(const std::string& src, std::string& media_type,
                    std::string& payload, bool& is_b64) {
    is_b64 = false;
    media_type.clear();
    payload = src;
    if (src.rfind("data:", 0) != 0) return;
    size_t comma = src.find(',');
    if (comma == std::string::npos)
        throw std::runtime_error("malformed data: URI (no comma)");
    std::string header = src.substr(5, comma - 5);
    payload = src.substr(comma + 1);
    is_b64 = (header.find(";base64") != std::string::npos);
    std::string mt = header.substr(0, header.find(';'));
    if (!mt.empty()) media_type = mt;
}

// Write payload to a temp file and return its path (caller removes it).
// For data: URIs the decoded bytes land here; for URLs/paths the original
// source string is returned unchanged (ffmpeg reads them directly).
std::string materialize_source(const std::string& source,
                               const std::string& payload, bool is_b64,
                               std::string& tmp_path_out) {
    tmp_path_out.clear();
    if (!is_b64) return source; // http(s)/local path: ffmpeg handles directly
    const std::string bytes = base64_decode(payload);
    if (bytes.empty())
        throw std::runtime_error("data: URI decoded to zero bytes");
    const char* tmpl = "/tmp/nefon_video_ingest_XXXXXX";
    std::string path(tmpl);
    std::vector<char> buf(path.begin(), path.end());
    buf.push_back('\0');
    int fd = mkstemp(buf.data());
    if (fd < 0) throw std::runtime_error("mkstemp failed");
    tmp_path_out = buf.data();
    FILE* f = fdopen(fd, "wb");
    if (!f) { ::close(fd); throw std::runtime_error("fdopen failed"); }
    std::fwrite(bytes.data(), 1, bytes.size(), f);
    std::fclose(f);  // flush + release the descriptor before ffmpeg reads it
    return tmp_path_out;
}

// Run a command directly via execvp, capture stdout; throw on non-zero exit.
std::string run_capture(const std::vector<std::string>& argv) {
    ExecStdoutPipe proc(argv);
    std::string out;
    char buf[65536];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), proc.file())) > 0) out.append(buf, n);
    int rc = proc.close();
    if (rc != 0)
        throw std::runtime_error("command failed (rc=" + std::to_string(rc) + "): " + argv[0]);
    return out;
}

// ffprobe the first video stream: width, height, duration, fps.
struct ProbeInfo {
    int width = 0, height = 0;
    double duration = 0.0;
    double fps = 0.0;
};

ProbeInfo probe_video(const std::string& path) {
    ProbeInfo info;
    std::string json_txt;
    try {
        json_txt = run_capture({
            "ffprobe", "-v", "error", "-print_format", "json",
            "-show_streams", "-show_format", path
        });
    } catch (...) {
        return info; // best effort: caller falls back to defaults
    }
    try {
        auto j = nlohmann::json::parse(json_txt);
        if (j.contains("streams") && j["streams"].is_array()) {
            for (const auto& s : j["streams"]) {
                if (s.value("codec_type", "") == "video") {
                    info.width = s.value("width", 0);
                    info.height = s.value("height", 0);
                    if (s.contains("r_frame_rate") && s["r_frame_rate"].is_string()) {
                        auto r = s["r_frame_rate"].get<std::string>();
                        size_t slash = r.find('/');
                        if (slash != std::string::npos) {
                            double num = std::atof(r.substr(0, slash).c_str());
                            double den = std::atof(r.substr(slash + 1).c_str());
                            if (den > 0) info.fps = num / den;
                        }
                    }
                    if (s.contains("duration")) {
                        if (s["duration"].is_string()) info.duration = std::atof(s["duration"].get<std::string>().c_str());
                        else if (s["duration"].is_number()) info.duration = s["duration"].get<double>();
                    }
                    break;
                }
            }
        }
        if (info.duration <= 0.0 && j.contains("format") && j["format"].contains("duration")) {
            const auto& d = j["format"]["duration"];
            if (d.is_string()) info.duration = std::atof(d.get<std::string>().c_str());
            else if (d.is_number()) info.duration = d.get<double>();
        }
    } catch (...) {}
    return info;
}

// Qwen smart_resize: round to a multiple of `factor`, fit within pixel budget.
std::pair<int, int> smart_resize(int h, int w, int factor,
                                 int64_t min_pixels, int64_t max_pixels) {
    if (h <= 0 || w <= 0) return {factor, factor};
    int h_bar = std::max(factor, (h + factor / 2) / factor * factor);
    int w_bar = std::max(factor, (w + factor / 2) / factor * factor);
    if (static_cast<int64_t>(h_bar) * w_bar > max_pixels) {
        double beta = std::sqrt(static_cast<double>(h) * w / max_pixels);
        h_bar = std::max(factor, static_cast<int>(std::floor(h / beta)) / factor * factor);
        w_bar = std::max(factor, static_cast<int>(std::floor(w / beta)) / factor * factor);
    } else if (static_cast<int64_t>(h_bar) * w_bar < min_pixels) {
        double beta = std::sqrt(min_pixels / (static_cast<double>(h) * w));
        h_bar = std::max(factor, static_cast<int>(std::ceil(h * beta)) / factor * factor);
        w_bar = std::max(factor, static_cast<int>(std::ceil(w * beta)) / factor * factor);
    }
    return {h_bar, w_bar};
}

// Read exactly `bytes` from a FILE* (ffmpeg rawvideo stdout).
// Returns false on clean EOF before any bytes of the next frame are read.
// Throws if the stream ends midway through a frame.
bool read_frame_exact(FILE* f, size_t bytes, std::string& out) {
    out.resize(bytes);
    size_t got = 0;
    while (got < bytes) {
        size_t n = std::fread(out.data() + got, 1, bytes - got, f);
        if (n == 0) {
            if (got == 0) return false; // clean EOF
            throw std::runtime_error("ffmpeg output truncated: got " + std::to_string(got) +
                                     " of " + std::to_string(bytes) + " bytes");
        }
        got += n;
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. Message parsing
// ---------------------------------------------------------------------------
std::vector<VisualAttachment> extract_visual_attachments(const nlohmann::json& messages) {
    std::vector<VisualAttachment> out;
    if (!messages.is_array()) return out;
    int msg_idx = 0;
    for (const auto& m : messages) {
        if (!m.is_object()) { ++msg_idx; continue; }
        if (!m.contains("content")) { ++msg_idx; continue; }
        const auto& content = m["content"];
        auto add = [&](VisualKind kind, const std::string& src, const std::string& mt) {
            if (src.empty()) return;
            VisualAttachment a;
            a.kind = kind;
            a.message_index = msg_idx;
            a.source = src;
            a.media_type = mt;
            out.push_back(std::move(a));
        };
        if (content.is_string()) { ++msg_idx; continue; }
        if (!content.is_array()) { ++msg_idx; continue; }
        for (const auto& part : content) {
            if (!part.is_object()) continue;
            const std::string t = part.value("type", "");
            if (t == "image" || t == "image_url") {
                // OpenAI: {"type":"image_url","image_url":{"url":...}}
                // Anthropic: {"type":"image","source":{"type":"base64","media_type":...,"data":...}}
                if (part.contains("image_url") && part["image_url"].is_object()) {
                    const auto& iu = part["image_url"];
                    add(VisualKind::Image, iu.value("url", ""), iu.value("media_type", ""));
                } else if (part.contains("source") && part["source"].is_object()) {
                    const auto& src = part["source"];
                    std::string url;
                    if (src.value("type", "") == "base64" && src.contains("data")) {
                        const std::string mt = src.value("media_type", "image/png");
                        url = "data:" + mt + ";base64," + src["data"].get<std::string>();
                    } else if (src.contains("url")) {
                        url = src["url"].get<std::string>();
                    }
                    add(VisualKind::Image, url, part.value("media_type", ""));
                }
            } else if (t == "video" || t == "video_url") {
                if (part.contains("video_url") && part["video_url"].is_object()) {
                    const auto& vu = part["video_url"];
                    add(VisualKind::Video, vu.value("url", ""), vu.value("media_type", ""));
                } else if (part.contains("video") && part["video"].is_array()) {
                    // Anthropic-style list of frame images: treat as a video,
                    // take the first frame URL as the representative source.
                    for (const auto& fr : part["video"]) {
                        if (fr.is_object() && fr.contains("source") && fr["source"].is_object()) {
                            const auto& src = fr["source"];
                            if (src.value("type", "") == "base64" && src.contains("data")) {
                                const std::string mt = src.value("media_type", "image/png");
                                add(VisualKind::Video,
                                    "data:" + mt + ";base64," + src["data"].get<std::string>(), mt);
                                break;
                            }
                        }
                    }
                } else if (part.contains("source") && part["source"].is_object()) {
                    const auto& src = part["source"];
                    std::string url;
                    if (src.value("type", "") == "base64" && src.contains("data")) {
                        const std::string mt = src.value("media_type", "video/mp4");
                        url = "data:" + mt + ";base64," + src["data"].get<std::string>();
                    } else if (src.contains("url")) {
                        url = src["url"].get<std::string>();
                    }
                    add(VisualKind::Video, url, part.value("media_type", ""));
                }
            }
        }
        ++msg_idx;
    }
    return out;
}

// ---------------------------------------------------------------------------
// 2. Decoding (ffmpeg CLI)
// ---------------------------------------------------------------------------
VideoClip decode_video(const std::string& source,
                       const VideoDecodeOptions& opts,
                       const VisualPreprocessConfig& cfg) {
    TempFileGuard tmp_guard;
    std::string media_type;
    std::string payload;
    bool is_b64 = false;
    parse_data_uri(source, media_type, payload, is_b64);
    std::string path = materialize_source(source, payload, is_b64, tmp_guard.path);

    VideoClip clip;
    clip.source = source;
    clip.kind = VisualKind::Video;

    // Probe for dimensions / duration / fps (best effort).
    ProbeInfo info = probe_video(path);
    int factor = cfg.patch_size * cfg.merge_size; // 32
    int out_w = opts.target_side, out_h = opts.target_side;
    if (info.width > 0 && info.height > 0) {
        auto [h_bar, w_bar] = smart_resize(info.height, info.width, factor,
                                           cfg.min_pixels, cfg.max_pixels);
        // Keep aspect: scale so the longest side fits the budget, then align.
        if (info.width >= info.height) {
            out_w = std::max(factor, (opts.target_side + factor / 2) / factor * factor);
            out_h = std::max(factor, static_cast<int>(std::round(
                out_w * static_cast<double>(info.height) / info.width / factor)) * factor);
        } else {
            out_h = std::max(factor, (opts.target_side + factor / 2) / factor * factor);
            out_w = std::max(factor, static_cast<int>(std::round(
                out_h * static_cast<double>(info.width) / info.height / factor)) * factor);
        }
        (void)h_bar; (void)w_bar;
        clip.duration_seconds = info.duration;
        clip.source_fps = info.fps;
    }

    // Sampling rate: explicit fps wins; else spread max_frames over duration.
    double sample_fps = opts.sample_fps;
    if (sample_fps <= 0.0) {
        sample_fps = (clip.duration_seconds > 0.0)
            ? std::max(0.1, opts.max_frames / clip.duration_seconds)
            : 1.0;
    }

    char vf[256];
    std::snprintf(vf, sizeof(vf),
                  "fps=%.6f,scale=%d:%d", sample_fps, out_w, out_h);
    // Direct fork+execvp (no shell): path cannot inject shell commands.
    ExecStdoutPipe proc({
        "ffmpeg", "-v", "error", "-i", path,
        "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
    });
    const size_t frame_bytes = static_cast<size_t>(out_w) * out_h * 3;
    int frame_idx = 0;
    std::string raw;
    while (frame_idx < opts.max_frames) {
        if (!read_frame_exact(proc.file(), frame_bytes, raw)) {
            break; // clean EOF: no more frames in the video
        }
        VideoFrame f;
        f.width = out_w;
        f.height = out_h;
        f.pts_seconds = frame_idx / sample_fps;
        f.rgb.assign(raw.begin(), raw.end());
        clip.frames.push_back(std::move(f));
        ++frame_idx;
    }
    proc.close();
    if (clip.frames.empty())
        throw std::runtime_error("video decode produced zero frames: " + source);
    return clip;
}

VideoFrame load_image(const std::string& source,
                      const VideoDecodeOptions& opts,
                      const VisualPreprocessConfig& cfg) {
    TempFileGuard tmp_guard;
    std::string media_type;
    std::string payload;
    bool is_b64 = false;
    parse_data_uri(source, media_type, payload, is_b64);
    std::string path = materialize_source(source, payload, is_b64, tmp_guard.path);

    ProbeInfo info = probe_video(path); // works for images too
    int factor = cfg.patch_size * cfg.merge_size;
    int out_w = opts.target_side, out_h = opts.target_side;
    if (info.width > 0 && info.height > 0) {
        if (info.width >= info.height) {
            out_w = std::max(factor, (opts.target_side + factor / 2) / factor * factor);
            out_h = std::max(factor, static_cast<int>(std::round(
                out_w * static_cast<double>(info.height) / info.width / factor)) * factor);
        } else {
            out_h = std::max(factor, (opts.target_side + factor / 2) / factor * factor);
            out_w = std::max(factor, static_cast<int>(std::round(
                out_h * static_cast<double>(info.width) / info.height / factor)) * factor);
        }
    }

    char vf[256];
    std::snprintf(vf, sizeof(vf), "scale=%d:%d", out_w, out_h);
    // Direct fork+execvp (no shell): path cannot inject shell commands.
    ExecStdoutPipe proc({
        "ffmpeg", "-v", "error", "-i", path,
        "-vf", vf, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
    });
    const size_t frame_bytes = static_cast<size_t>(out_w) * out_h * 3;
    std::string raw;
    if (!read_frame_exact(proc.file(), frame_bytes, raw)) {
        proc.close();
        throw std::runtime_error("ffmpeg produced 0 bytes for image: " + source);
    }
    proc.close();

    VideoFrame f;
    f.width = out_w;
    f.height = out_h;
    f.pts_seconds = 0.0;
    f.rgb.assign(raw.begin(), raw.end());
    return f;
}

// ---------------------------------------------------------------------------
// 3. Preprocessing
// ---------------------------------------------------------------------------
PreprocessedClip preprocess_clip(const VideoClip& clip,
                                 const VisualPreprocessConfig& cfg) {
    if (clip.frames.empty())
        throw std::runtime_error("preprocess_clip: empty clip");
    const int W = clip.frames[0].width;
    const int H = clip.frames[0].height;
    const int tp = std::max(1, cfg.temporal_patch_size);
    const int T = static_cast<int>((clip.frames.size() + tp - 1) / tp);

    PreprocessedClip out;
    out.width = W;
    out.height = H;
    out.temporal_patches = T;
    out.patches_per_frame = (H / cfg.patch_size) * (W / cfg.patch_size);
    out.tokens_per_patch = out.patches_per_frame / (cfg.merge_size * cfg.merge_size);
    out.pixels.resize(static_cast<size_t>(T) * tp * H * W * 3);

    for (int t = 0; t < T; ++t) {
        // Keep the tp frames of this temporal patch STACKED (conv3d patch_embed
        // consumes them separately), normalized (v/255 - mean) / std per channel.
        // Layout: [T, tp, H, W, 3].
        const size_t patch_base = static_cast<size_t>(t) * tp * H * W * 3;
        for (int k = 0; k < tp; ++k) {
            size_t fi = static_cast<size_t>(t) * tp + k;
            if (fi >= clip.frames.size()) fi = clip.frames.size() - 1;
            const auto& f = clip.frames[fi];
            const size_t base = patch_base + static_cast<size_t>(k) * H * W * 3;
            for (size_t i = 0; i < f.rgb.size(); ++i) {
                float v = static_cast<float>(f.rgb[i]) / 255.0f;
                out.pixels[base + i] = (v - cfg.mean[i % 3]) / cfg.std[i % 3];
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// 4. Token planning (matches processing_qwen4.py replace_image/video_token)
// ---------------------------------------------------------------------------
VisualTokenPlan plan_visual_tokens(const VideoClip& clip,
                                   const VisualPreprocessConfig& cfg) {
    VisualTokenPlan plan;
    if (clip.frames.empty())
        throw std::runtime_error("plan_visual_tokens: empty clip");
    const int W = clip.frames[0].width;
    const int H = clip.frames[0].height;
    const int tp = std::max(1, cfg.temporal_patch_size);
    const int T = static_cast<int>((clip.frames.size() + tp - 1) / tp);
    const int patches_per_frame = (H / cfg.patch_size) * (W / cfg.patch_size);
    const int tokens_per_patch = patches_per_frame / (cfg.merge_size * cfg.merge_size);

    plan.n_temporal_patches = T;
    plan.tokens_per_patch = tokens_per_patch;

    if (clip.kind == VisualKind::Image) {
        // Single temporal patch: <|image_pad|> x tokens_per_patch.
        plan.n_image_pads = tokens_per_patch;
        return plan;
    }

    // Video: one <|vision_start|><|video_pad|>xN<|vision_end|> group per
    // temporal patch, prefixed by its midpoint timestamp string.
    plan.n_video_pads = T * tokens_per_patch;
    double fps = clip.source_fps;
    if (fps <= 0.0) {
        // Unknown source fps: assume the sampled rate spreads max_frames over
        // the duration; fall back to 24 fps like the reference processor.
        fps = (clip.duration_seconds > 0.0)
            ? clip.frames.size() / clip.duration_seconds
            : 24.0;
    }
    plan.timestamps.reserve(static_cast<size_t>(T));
    char buf[64];
    for (int t = 0; t < T; ++t) {
        // Midpoint of the tp frames in this temporal patch (reference:
        // _calculate_timestamps with anchor "midpoint").
        double first = (t * tp) / fps;
        double last = std::min(static_cast<double>(t * tp + tp - 1),
                               static_cast<double>(clip.frames.size() - 1)) / fps;
        double mid = (first + last) / 2.0;
        std::snprintf(buf, sizeof(buf), "<%.1f seconds>", mid);
        plan.timestamps.emplace_back(buf);
    }
    return plan;
}

std::string build_visual_placeholder(const VisualAttachment& att,
                                     const VisualTokenPlan& plan) {
    std::string out;
    const std::string VS = "<|vision_start|>";
    const std::string VE = "<|vision_end|>";
    if (att.kind == VisualKind::Image) {
        out += VS;
        for (int i = 0; i < plan.n_image_pads; ++i) out += "<|image_pad|>";
        out += VE;
        return out;
    }
    // Video: per-temporal-patch timestamp + vision group (reference format).
    for (int t = 0; t < plan.n_temporal_patches; ++t) {
        if (t < static_cast<int>(plan.timestamps.size()))
            out += plan.timestamps[t];
        out += VS;
        for (int i = 0; i < plan.tokens_per_patch; ++i) out += "<|video_pad|>";
        out += VE;
    }
    return out;
}

} // namespace hf