#include "video_ingest.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

extern char** environ;

namespace hf {

namespace {

constexpr size_t kMaxStderrTail = 4096;
constexpr int kDecoderThreads = 4;

struct TempFileGuard {
    std::string path;
    ~TempFileGuard() {
        if (!path.empty()) std::remove(path.c_str());
    }
};

std::string errno_string() { return std::strerror(errno); }

// Drop to the last `kMaxStderrTail` bytes so a chatty decoder cannot grow memory.
void append_tail(std::string& tail, const char* data, size_t n) {
    tail.append(data, n);
    if (tail.size() > kMaxStderrTail * 2) tail.erase(0, tail.size() - kMaxStderrTail);
}

// Runs argv[0] directly (never through a shell) with stdout and stderr piped
// and stdin connected to /dev/null.
//
// posix_spawnp() (CLONE_VM|CLONE_VFORK + PATH lookup) is used on purpose instead
// of fork(): nefon-serve maps ~30 GB of populated hugepages that are registered
// with the CUDA driver, and fork() in that process fails with ENOMEM, whereas a
// vfork-style spawn does not duplicate the address space. It has to be the *p*
// variant: plain posix_spawn() does not search PATH, so a bare "ffmpeg" resolves
// against the process cwd and fails with ENOENT.
class ExecPipe {
public:
    ExecPipe(const std::vector<std::string>& argv, int timeout_ms)
        : name_(argv.empty() ? "?" : argv[0]) {
        if (argv.empty() || argv[0].empty())
            throw VisualSourceError("media decoder could not be started", "ExecPipe: empty argv");
        deadline_ = std::chrono::steady_clock::now() +
                    std::chrono::milliseconds(std::max(100, timeout_ms));

        int po[2], pe[2];
        if (::pipe(po) != 0) throw VisualSourceError("media decoder could not be started", "pipe(): " + errno_string());
        if (::pipe(pe) != 0) {
            ::close(po[0]); ::close(po[1]);
            throw VisualSourceError("media decoder could not be started", "pipe(): " + errno_string());
        }
        set_nonblock(po[0]);
        set_nonblock(pe[0]);

        std::vector<char*> cargv;
        cargv.reserve(argv.size() + 1);
        for (const auto& s : argv) cargv.push_back(const_cast<char*>(s.c_str()));
        cargv.push_back(nullptr);

        posix_spawn_file_actions_t fa;
        posix_spawn_file_actions_init(&fa);
        posix_spawn_file_actions_adddup2(&fa, po[1], STDOUT_FILENO);
        posix_spawn_file_actions_adddup2(&fa, pe[1], STDERR_FILENO);
        posix_spawn_file_actions_addclose(&fa, po[0]);
        posix_spawn_file_actions_addclose(&fa, pe[1]);
        // ffmpeg reads interactive key commands from stdin; keep the server's stdin to ourselves.
        posix_spawn_file_actions_addopen(&fa, STDIN_FILENO, "/dev/null", O_RDONLY, 0);

        pid_t pid = 0;
        const int rc = ::posix_spawnp(&pid, argv[0].c_str(), &fa, nullptr, cargv.data(), environ);
        posix_spawn_file_actions_destroy(&fa);
        ::close(po[1]);
        ::close(pe[1]);
        if (rc != 0) {
            ::close(po[0]);
            ::close(pe[0]);
            throw VisualSourceError("media decoder could not be started",
                                    "posix_spawnp(" + argv[0] + ") failed: " + std::strerror(rc));
        }
        pid_ = pid;
        out_fd_ = po[0];
        err_fd_ = pe[0];
    }

    ExecPipe(const ExecPipe&) = delete;
    ExecPipe& operator=(const ExecPipe&) = delete;
    ~ExecPipe() { dispose(); }

    const std::string& name() const { return name_; }

    // Blocking read of up to n stdout bytes; returns 0 at EOF. Throws
    // VisualSourceError when the child outlives the deadline (it is SIGKILLed).
    size_t read(char* dst, size_t n) {
        for (;;) {
            drain_stderr();
            const ssize_t r = ::read(out_fd_, dst, n);
            if (r >= 0) return static_cast<size_t>(r);
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                wait_readable();
                continue;
            }
            throw VisualSourceError("media decoding failed", "read() from " + name_ + ": " + errno_string());
        }
    }

    // Everything the child wrote to stderr so far (tail-capped).
    std::string stderr_tail() {
        drain_stderr();
        return err_tail_;
    }

    // Closes the pipes and reaps the child. Returns its exit status code, a
    // negative signal number when it was killed, or -1 when it could not be reaped.
    int close() {
        // Drop the stdout read end first: a child we stopped reading early
        // (frame cap reached) is blocked in write() and exits on EPIPE/SIGPIPE.
        if (out_fd_ >= 0) { ::close(out_fd_); out_fd_ = -1; }
        int rc = 0;
        if (pid_ > 0) rc = reap(std::chrono::milliseconds(5000));
        drain_stderr(); // the child has exited: collect its final messages
        if (err_fd_ >= 0) { ::close(err_fd_); err_fd_ = -1; }
        return rc;
    }

private:
    static void set_nonblock(int fd) {
        int fl = ::fcntl(fd, F_GETFL, 0);
        if (fl >= 0) ::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    }

    void drain_stderr() {
        if (err_fd_ < 0) return;
        char buf[4096];
        for (;;) {
            const ssize_t r = ::read(err_fd_, buf, sizeof(buf));
            if (r > 0) { append_tail(err_tail_, buf, static_cast<size_t>(r)); continue; }
            if (r == 0) { ::close(err_fd_); err_fd_ = -1; return; }
            if (errno == EINTR) continue;
            return; // EAGAIN or pipe gone
        }
    }

    int remaining_ms() const {
        const auto now = std::chrono::steady_clock::now();
        return now >= deadline_ ? 0
                                : static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline_ - now).count());
    }

    void wait_readable() {
        struct pollfd fds[2];
        int n = 0;
        fds[n].fd = out_fd_; fds[n].events = POLLIN; ++n;
        if (err_fd_ >= 0) { fds[n].fd = err_fd_; fds[n].events = POLLIN; ++n; }
        const int t = remaining_ms();
        if (t <= 0) time_out();
        const int r = ::poll(fds, static_cast<nfds_t>(n), std::max(1, t));
        if (r < 0 && errno != EINTR)
            throw VisualSourceError("media decoding failed", "poll() on " + name_ + ": " + errno_string());
        if (r == 0 && remaining_ms() <= 0) time_out();
    }

    [[noreturn]] void time_out() {
        ::kill(pid_, SIGKILL);
        dispose();
        throw VisualSourceError("media decoding timed out",
                                name_ + " exceeded the decode timeout and was killed" +
                                    (err_tail_.empty() ? "" : "; stderr: " + err_tail_));
    }

    // Wait up to `grace` for a voluntary exit, then SIGKILL and wait again.
    int reap(std::chrono::milliseconds grace) {
        int status = 0;
        const auto until = std::chrono::steady_clock::now() + grace;
        for (;;) {
            const pid_t r = ::waitpid(pid_, &status, WNOHANG);
            if (r == pid_) break;
            if (r < 0 && errno != EINTR) { pid_ = -1; return -1; }
            if (std::chrono::steady_clock::now() >= until) {
                ::kill(pid_, SIGKILL);
                while (::waitpid(pid_, &status, 0) < 0 && errno == EINTR) {}
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        pid_ = -1;
        if (WIFEXITED(status)) return WEXITSTATUS(status);
        if (WIFSIGNALED(status)) return -WTERMSIG(status);
        return -1;
    }

    void dispose() {
        if (out_fd_ >= 0) { ::close(out_fd_); out_fd_ = -1; }
        if (err_fd_ >= 0) { ::close(err_fd_); err_fd_ = -1; }
        if (pid_ > 0) {
            ::kill(pid_, SIGKILL);
            reap(std::chrono::milliseconds(1000));
        }
    }

    std::string name_;
    std::chrono::steady_clock::time_point deadline_;
    pid_t pid_ = -1;
    int out_fd_ = -1;
    int err_fd_ = -1;
    std::string err_tail_;
};

// ---------------------------------------------------------------------------

std::string lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// URL scheme of `s` ("" when there is none). A scheme is 2..16 chars of
// [A-Za-z][A-Za-z0-9+.-]* followed by ':'.
std::string scheme_of(const std::string& s) {
    const size_t colon = s.find(':');
    if (colon == std::string::npos || colon < 2 || colon > 16) return "";
    for (size_t i = 0; i < colon; ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        const bool ok = (i == 0) ? std::isalpha(c)
                                 : (std::isalnum(c) || c == '+' || c == '-' || c == '.');
        if (!ok) return "";
    }
    return lower_ascii(s.substr(0, colon));
}

// ---------------------------------------------------------------------------

// Minimal base64 decoder (standard alphabet, whitespace tolerant).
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
void parse_data_uri(const std::string& src, std::string& media_type,
                    std::string& payload, bool& is_b64) {
    is_b64 = false;
    media_type.clear();
    payload.clear();
    const size_t comma = src.find(',');
    if (comma == std::string::npos)
        throw VisualSourceError("malformed image/video data URI", "data: URI without ','");
    const std::string header = src.substr(5, comma - 5);
    payload = src.substr(comma + 1);
    is_b64 = (header.find(";base64") != std::string::npos);
    const std::string mt = header.substr(0, header.find(';'));
    if (!mt.empty()) media_type = lower_ascii(mt);
}

enum class SourceKind { TempFile, LocalFile, Http };

struct Materialized {
    std::string path;      // what ffmpeg opens
    SourceKind kind = SourceKind::TempFile;
    std::string format;    // detail::sniff_media_format() result for file-backed sources ("" for http)
};

// Write `bytes` to a private temp file (0600) whose lifetime is bound to `guard`.
std::string write_temp_file(const std::string& bytes, TempFileGuard& guard) {
    std::filesystem::path dir = std::filesystem::temp_directory_path();
    std::string tmpl = (dir / "nefon_visual_XXXXXX").string();
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    const int fd = ::mkstemp(buf.data());
    if (fd < 0) throw VisualSourceError("could not buffer image/video data", "mkstemp failed: " + errno_string());
    guard.path = buf.data();
    const char* p = bytes.data();
    size_t left = bytes.size();
    while (left > 0) {
        const ssize_t w = ::write(fd, p, left);
        if (w < 0) {
            if (errno == EINTR) continue;
            const std::string e = errno_string();
            ::close(fd);
            throw VisualSourceError("could not buffer image/video data", "write(" + guard.path + ") failed: " + e);
        }
        p += w;
        left -= static_cast<size_t>(w);
    }
    ::close(fd);
    return guard.path;
}

std::string read_file_head(const std::string& path, size_t n) {
    std::string out;
    if (FILE* f = std::fopen(path.c_str(), "rb")) {
        char buf[64];
        const size_t got = std::fread(buf, 1, std::min(n, sizeof(buf)), f);
        out.assign(buf, got);
        std::fclose(f);
    }
    return out;
}

// Turn a request-supplied source into something ffmpeg may open, enforcing
// `opts.sources` and (for file-backed sources) the container whitelist.
Materialized materialize_source(const std::string& source, const VideoDecodeOptions& opts,
                                TempFileGuard& guard) {
    Materialized m;
    const std::string cls = detail::classify_source(source, opts.sources);
    if (cls == "data") {
        std::string media_type, payload;
        bool is_b64 = false;
        parse_data_uri(source, media_type, payload, is_b64);
        if (!is_b64)
            throw VisualSourceError("image/video data URIs must be base64 encoded",
                                    "data: URI with media_type '" + media_type + "' is not base64");
        const std::string bytes = base64_decode(payload);
        if (bytes.empty())
            throw VisualSourceError("image/video data URI is empty", "data: URI decoded to zero bytes");
        m.format = detail::sniff_media_format(bytes);
        if (m.format.empty())
            throw VisualSourceError("unsupported image/video format",
                                    "data: URI payload is not a recognised image/video container (media_type '" +
                                        media_type + "', " + std::to_string(bytes.size()) + " bytes)");
        m.kind = SourceKind::TempFile;
        m.path = write_temp_file(bytes, guard);
        return m;
    }
    if (cls == "http") {
        m.kind = SourceKind::Http;
        m.path = source;
        return m;
    }
    // Local file: operator opt-in. Still refuse anything that is not a
    // recognised container so a playlist cannot chain ffmpeg to other files.
    const std::string head = read_file_head(source, 64);
    m.format = detail::sniff_media_format(head);
    if (m.format.empty())
        throw VisualSourceError("unsupported image/video format",
                                "local source is missing or not a recognised image/video container");
    m.kind = SourceKind::LocalFile;
    m.path = source;
    return m;
}

// ffmpeg demuxer forced from the sniffed container, so content probing can
// never select a playlist demuxer (hls, concat, ...) for attacker-supplied data.
const char* demuxer_for_format(const std::string& fmt) {
    if (fmt == "png")   return "png_pipe";
    if (fmt == "jpeg")  return "jpeg_pipe";
    if (fmt == "gif")   return "gif";
    if (fmt == "webp")  return "webp_pipe";
    if (fmt == "bmp")   return "bmp_pipe";
    if (fmt == "tiff")  return "tiff_pipe";
    if (fmt == "mp4")   return "mov";
    if (fmt == "mkv")   return "matroska";
    if (fmt == "avi")   return "avi";
    if (fmt == "ts")    return "mpegts";
    if (fmt == "ogg")   return "ogg";
    if (fmt == "flv")   return "flv";
    return nullptr;
}

// Protocols ffmpeg may use. File-backed sources only ever need the file and
// the stdout pipe; http sources (opt-in) deliberately exclude `file` so a
// remote playlist cannot pull in host files.
const char* protocols_for_kind(SourceKind kind) {
    return kind == SourceKind::Http ? "http,https,tls,tcp,crypto,data,pipe" : "file,pipe";
}

// Formats ffmpeg may select when the container is not forced (http sources).
const char* kFormatWhitelist =
    "png_pipe,jpeg_pipe,jpegls_pipe,webp_pipe,gif,apng,bmp_pipe,tiff_pipe,image2,image2pipe,"
    "mov,matroska,avi,mpegts,mpeg,ogg,flv,asf";

// Leading arguments shared by ffmpeg and ffprobe for one materialized source.
std::vector<std::string> input_args(const Materialized& m, const char* prog) {
    std::vector<std::string> a{prog, "-v", "error", "-protocol_whitelist", protocols_for_kind(m.kind)};
    if (!m.format.empty()) {
        a.push_back("-f");
        a.push_back(demuxer_for_format(m.format));
    } else {
        a.push_back("-format_whitelist");
        a.push_back(kFormatWhitelist);
    }
    return a;
}

// ffprobe the first video stream: width, height, duration, fps.
struct ProbeInfo {
    int width = 0, height = 0;
    double duration = 0.0;
    double fps = 0.0;
};

ProbeInfo probe_video(const Materialized& m, const VideoDecodeOptions& opts) {
    ProbeInfo info;
    std::vector<std::string> argv = input_args(m, "ffprobe");
    argv.insert(argv.end(), {"-print_format", "json", "-show_streams", "-show_format", m.path});
    std::string json_txt;
    try {
        json_txt = detail::run_capture_timed(argv, opts.subprocess_timeout_ms, nullptr);
    } catch (const VisualSourceError&) {
        return info; // best effort: caller falls back to default dimensions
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
    } catch (...) {
    }
    return info;
}

} // namespace

std::pair<int, int> smart_resize(int height, int width, int64_t min_pixels, int64_t max_pixels,
                                 int factor) {
    if (height <= 0 || width <= 0 || factor <= 0)
        throw VisualSourceError("unsupported image dimensions",
                                "smart_resize: invalid dimensions " + std::to_string(width) + "x" +
                                    std::to_string(height));
    if (static_cast<double>(std::max(height, width)) / static_cast<double>(std::min(height, width)) > 200.0)
        throw VisualSourceError("image aspect ratio is not supported",
                                "smart_resize: aspect ratio of " + std::to_string(width) + "x" +
                                    std::to_string(height) + " exceeds 200");
    const double f = static_cast<double>(factor);
    int64_t h_bar = static_cast<int64_t>(std::nearbyint(height / f)) * factor;  // half-to-even
    int64_t w_bar = static_cast<int64_t>(std::nearbyint(width / f)) * factor;
    const double hw = static_cast<double>(height) * static_cast<double>(width);
    if (h_bar * w_bar > max_pixels) {
        const double beta = std::sqrt(hw / static_cast<double>(max_pixels));
        h_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(height / beta / f)) * factor);
        w_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(width / beta / f)) * factor);
    } else if (h_bar * w_bar < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / hw);
        h_bar = static_cast<int64_t>(std::ceil(height * beta / f)) * factor;
        w_bar = static_cast<int64_t>(std::ceil(width * beta / f)) * factor;
    }
    return {static_cast<int>(w_bar), static_cast<int>(h_bar)};
}

namespace {

// Videos: longest side -> target_side, other side rounded to a multiple of
// `factor`, preserving the aspect ratio.
std::pair<int, int> fit_side(int src_w, int src_h, int target_side, int factor) {
    const int long_side = std::max(factor, (target_side + factor / 2) / factor * factor);
    if (src_w <= 0 || src_h <= 0) return {long_side, long_side};
    if (src_w >= src_h) {
        const int w = long_side;
        const int h = std::max(factor, static_cast<int>(std::round(
                          w * static_cast<double>(src_h) / src_w / factor)) * factor);
        return {w, h};
    }
    const int h = long_side;
    const int w = std::max(factor, static_cast<int>(std::round(
                      h * static_cast<double>(src_w) / src_h / factor)) * factor);
    return {w, h};
}

// Read exactly `bytes` from the child's stdout. Returns false on clean EOF
// before any byte of the frame; throws when the stream ends midway.
bool read_frame_exact(ExecPipe& proc, size_t bytes, std::string& out) {
    out.resize(bytes);
    size_t got = 0;
    while (got < bytes) {
        const size_t n = proc.read(out.data() + got, bytes - got);
        if (n == 0) {
            if (got == 0) return false; // clean EOF
            throw VisualSourceError("could not decode video",
                                    std::string("ffmpeg output truncated: got ") + std::to_string(got) +
                                        " of " + std::to_string(bytes) + " bytes");
        }
        got += n;
    }
    return true;
}

[[noreturn]] void throw_decode_failure(ExecPipe& proc, int rc, const char* what) {
    const std::string tail = proc.stderr_tail();
    throw VisualSourceError(what, std::string(proc.name()) + " exited with status " +
                                       std::to_string(rc) + (tail.empty() ? "" : "; stderr: " + tail));
}

} // namespace

// ---------------------------------------------------------------------------
// detail: shared building blocks
// ---------------------------------------------------------------------------

namespace detail {

std::string run_capture_timed(const std::vector<std::string>& argv, int timeout_ms,
                              std::string* stderr_tail) {
    ExecPipe proc(argv, timeout_ms);
    std::string out;
    char buf[65536];
    size_t n;
    while ((n = proc.read(buf, sizeof(buf))) > 0) out.append(buf, n);
    const int rc = proc.close();
    if (stderr_tail) *stderr_tail = proc.stderr_tail();
    if (rc != 0)
        throw VisualSourceError("could not read image/video metadata",
                                argv[0] + " exited with status " + std::to_string(rc));
    return out;
}

std::string classify_source(const std::string& source, const VisualSourcePolicy& policy) {
    const std::string scheme = scheme_of(source);
    const std::string shown = source.substr(0, std::min<size_t>(source.size(), 96));
    if (scheme == "data") {
        if (!policy.allow_data_uri)
            throw VisualSourceError("inline image/video data is not allowed on this server",
                                    "data: URI refused by policy");
        return "data";
    }
    if (scheme == "http" || scheme == "https") {
        if (!policy.allow_http)
            throw VisualSourceError("http(s) image/video URLs are not allowed on this server",
                                    "network URL refused by policy: " + shown);
        return "http";
    }
    if (scheme.empty()) {
        if (source.empty())
            throw VisualSourceError("empty image/video source", "source string is empty");
        if (source.find('\0') != std::string::npos)
            throw VisualSourceError("invalid image/video source", "source contains NUL");
        if (!policy.allow_local_file)
            throw VisualSourceError("local file paths are not allowed as image/video sources",
                                    "local path refused by policy: " + shown);
        return "file";
    }
    // file:, concat:, rtsp:, ftp:, pipe:, ... and anything else ffmpeg could open.
    throw VisualSourceError("unsupported image/video URL scheme",
                            "scheme '" + scheme + "' is never accepted as a media source");
}

std::string sniff_media_format(const std::string& b) {
    auto at = [&](size_t off, const char* s) {
        const size_t n = std::strlen(s);
        return b.size() >= off + n && std::memcmp(b.data() + off, s, n) == 0;
    };
    if (at(0, "\x89PNG\r\n\x1a\n")) return "png";
    if (at(0, "\xff\xd8\xff")) return "jpeg";
    if (at(0, "GIF8")) return "gif";
    if (at(0, "BM") && b.size() > 14) return "bmp";
    if (at(0, "II*\0") || at(0, "MM\0*")) return "tiff";
    if (at(0, "RIFF") && at(8, "WEBP")) return "webp";
    if (at(0, "RIFF") && at(8, "AVI ")) return "avi";
    if (at(0, "\x1a\x45\xdf\xa3")) return "mkv";
    if (at(0, "OggS")) return "ogg";
    if (at(0, "FLV")) return "flv";
    if (b.size() > 188 && static_cast<unsigned char>(b[0]) == 0x47 &&
        static_cast<unsigned char>(b[188]) == 0x47) return "ts";
    static const char* kMp4Boxes[] = {"ftyp", "moov", "mdat", "free", "skip", "wide", "pnot", "styp", "sidx"};
    for (const char* box : kMp4Boxes) {
        if (at(4, box)) return "mp4";
    }
    return "";
}

} // namespace detail

// ---------------------------------------------------------------------------
// 1. Message parsing
// ---------------------------------------------------------------------------

std::string resolve_visual_source(const nlohmann::json& part, VisualKind kind) {
    const bool is_image = (kind == VisualKind::Image);
    const char* obj_key = is_image ? "image_url" : "video_url";
    if (part.contains(obj_key) && part[obj_key].is_object()) {
        return part[obj_key].value("url", "");
    }
    if (part.contains("source") && part["source"].is_object()) {
        const auto& src = part["source"];
        if (src.value("type", "") == "base64" && src.contains("data") && src["data"].is_string()) {
            const std::string mt = is_image ? src.value("media_type", "image/png")
                                            : src.value("media_type", "video/mp4");
            return "data:" + mt + ";base64," + src["data"].get<std::string>();
        }
        if (src.contains("url") && src["url"].is_string()) return src["url"].get<std::string>();
    }
    // Anthropic-style list of frame images under "video": only the first frame is used.
    if (!is_image && part.contains("video") && part["video"].is_array()) {
        for (const auto& fr : part["video"]) {
            if (fr.is_object() && fr.contains("source") && fr["source"].is_object()) {
                const auto& src = fr["source"];
                if (src.value("type", "") == "base64" && src.contains("data") && src["data"].is_string()) {
                    const std::string mt = src.value("media_type", "image/png");
                    return "data:" + mt + ";base64," + src["data"].get<std::string>();
                }
            }
        }
    }
    return "";
}

std::vector<VisualAttachment> extract_visual_attachments(const nlohmann::json& messages) {
    std::vector<VisualAttachment> out;
    if (!messages.is_array()) return out;
    int msg_idx = 0;
    for (const auto& m : messages) {
        if (!m.is_object() || !m.contains("content") || !m["content"].is_array()) {
            ++msg_idx;
            continue;
        }
        for (const auto& part : m["content"]) {
            if (!part.is_object()) continue;
            const std::string t = part.value("type", "");
            VisualKind kind;
            if (t == "image" || t == "image_url") kind = VisualKind::Image;
            else if (t == "video" || t == "video_url") kind = VisualKind::Video;
            else continue;
            const std::string src = resolve_visual_source(part, kind);
            if (src.empty()) continue;
            VisualAttachment a;
            a.kind = kind;
            a.message_index = msg_idx;
            a.source = src;
            a.media_type = part.value("media_type", "");
            out.push_back(std::move(a));
        }
        ++msg_idx;
    }
    return out;
}

size_t count_visual_blocks(const nlohmann::json& messages) {
    if (!messages.is_array()) return 0;
    size_t n = 0;
    for (const auto& m : messages) {
        if (!m.is_object() || !m.contains("content") || !m["content"].is_array()) continue;
        for (const auto& part : m["content"]) {
            if (!part.is_object()) continue;
            const std::string t = part.value("type", "");
            if (t == "image" || t == "image_url" || t == "video" || t == "video_url") ++n;
        }
    }
    return n;
}

bool build_mrope_positions(const std::vector<int64_t>& ids, int64_t image_pad, int64_t video_pad,
                           const std::vector<VisualGrid>& grids, std::vector<int32_t>& pos3) {
    pos3.clear();
    pos3.reserve(ids.size() * 3);
    int32_t cur = 0;        // running text position (all three axes)
    size_t att = 0;         // attachment providing the visual group being read
    int group_in_att = 0;   // temporal groups completed for that attachment
    int32_t start = 0;      // position at which the current group started
    int idx = 0;            // pads consumed in the current group
    int per_group = 0, gw = 1;
    bool in_group = false;
    auto put = [&](int32_t t, int32_t h, int32_t w) {
        pos3.push_back(t);
        pos3.push_back(h);
        pos3.push_back(w);
    };
    for (int64_t tok : ids) {
        if (tok == image_pad || tok == video_pad) {
            if (!in_group) {
                if (att >= grids.size()) return false;
                const VisualGrid& gr = grids[att];
                if (gr.height <= 0 || gr.width <= 0 || gr.groups <= 0) return false;
                start = cur;
                idx = 0;
                per_group = gr.height * gr.width;
                gw = gr.width;
                in_group = true;
            }
            const int row = idx / gw;
            const int col = idx % gw;
            put(start, start + row, start + col);
            if (++idx == per_group) {
                const VisualGrid& gr = grids[att];
                cur = start + std::max(gr.height, gr.width);
                in_group = false;
                if (++group_in_att == gr.groups) {
                    group_in_att = 0;
                    ++att;
                }
            }
            continue;
        }
        if (in_group) return false; // a visual group was cut short
        put(cur, cur, cur);
        ++cur;
    }
    return !in_group && att == grids.size();
}

// ---------------------------------------------------------------------------
// 2. Decoding (ffmpeg CLI)
// ---------------------------------------------------------------------------

VideoClip decode_video(const std::string& source,
                       const VideoDecodeOptions& opts,
                       const VisualPreprocessConfig& cfg) {
    TempFileGuard tmp_guard;
    const Materialized m = materialize_source(source, opts, tmp_guard);

    VideoClip clip;
    clip.source = source;
    clip.kind = VisualKind::Video;

    // Probe for dimensions / duration / fps (best effort).
    const ProbeInfo info = probe_video(m, opts);
    const int factor = cfg.patch_size * cfg.merge_size; // 32
    const auto [out_w, out_h] = fit_side(info.width, info.height, opts.video_target_side, factor);
    clip.duration_seconds = info.duration;
    clip.source_fps = info.fps;

    // Sampling rate: the configured fps, capped at max_frames over the clip's duration;
    // with fps 0 the cap is spread evenly over the whole clip (legacy behaviour).
    double sample_fps = opts.sample_fps;
    if (clip.duration_seconds > 0.0) {
        const double cap_rate = static_cast<double>(std::max(1, opts.max_frames)) / clip.duration_seconds;
        sample_fps = (sample_fps <= 0.0) ? cap_rate : std::min(sample_fps, cap_rate);
    } else {
        sample_fps = (sample_fps <= 0.0) ? 1.0 : sample_fps;
    }
    clip.sample_fps = sample_fps;

    char vf[128];
    std::snprintf(vf, sizeof(vf), "fps=%.6f,scale=%d:%d", sample_fps, out_w, out_h);
    std::vector<std::string> argv = input_args(m, "ffmpeg");
    argv.insert(argv.end(), {"-nostdin", "-threads", std::to_string(kDecoderThreads),
                             "-i", m.path, "-vf", vf,
                             "-frames:v", std::to_string(std::max(1, opts.max_frames)),
                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"});
    ExecPipe proc(argv, opts.subprocess_timeout_ms);
    const size_t frame_bytes = static_cast<size_t>(out_w) * out_h * 3;
    std::string raw;
    while (static_cast<int>(clip.frames.size()) < opts.max_frames) {
        if (!read_frame_exact(proc, frame_bytes, raw)) break; // clean EOF: no more frames
        VideoFrame f;
        f.width = out_w;
        f.height = out_h;
        f.pts_seconds = static_cast<double>(clip.frames.size()) / sample_fps;
        f.rgb.assign(raw.begin(), raw.end());
        clip.frames.push_back(std::move(f));
    }
    const int rc = proc.close();
    if (clip.frames.empty()) {
        if (rc != 0) throw_decode_failure(proc, rc, "could not decode video");
        throw VisualSourceError("could not decode video", "video decode produced zero frames");
    }
    return clip;
}

VideoFrame load_image(const std::string& source,
                      const VideoDecodeOptions& opts,
                      const VisualPreprocessConfig& cfg) {
    TempFileGuard tmp_guard;
    const Materialized m = materialize_source(source, opts, tmp_guard);

    const ProbeInfo info = probe_video(m, opts); // works for images too
    const int factor = cfg.patch_size * cfg.merge_size;
    // Images follow the checkpoint preprocessor's pixel budget instead of a fixed side.
    const auto [out_w, out_h] = smart_resize(info.height, info.width, opts.min_pixels, opts.max_pixels, factor);

    char vf[64];
    std::snprintf(vf, sizeof(vf), "scale=%d:%d", out_w, out_h);
    std::vector<std::string> argv = input_args(m, "ffmpeg");
    argv.insert(argv.end(), {"-nostdin", "-threads", std::to_string(kDecoderThreads),
                             "-i", m.path, "-vf", vf, "-frames:v", "1",
                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"});
    ExecPipe proc(argv, opts.subprocess_timeout_ms);
    const size_t frame_bytes = static_cast<size_t>(out_w) * out_h * 3;
    std::string raw;
    bool got = false;
    try {
        got = read_frame_exact(proc, frame_bytes, raw);
    } catch (const VisualSourceError&) {
        got = false; // truncated output: report as a decode failure below
    }
    const int rc = proc.close();
    if (!got) {
        if (rc != 0) throw_decode_failure(proc, rc, "could not decode image");
        throw VisualSourceError("could not decode image", "ffmpeg produced no frame for image");
    }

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
            if (fi >= clip.frames.size()) fi = clip.frames.size() - 1; // odd tail: repeat last frame
            const auto& f = clip.frames[fi];
            if (f.width != W || f.height != H)
                throw std::runtime_error("preprocess_clip: inconsistent frame size");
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
// 4. Token planning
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
    // temporal patch, prefixed by the pair's midpoint timestamp.
    plan.n_video_pads = T * tokens_per_patch;

    // Frame clock. decode_video() resamples the stream, so the source frame
    // rate does NOT describe `frames`; each frame's own pts does.
    bool have_pts = clip.sample_fps > 0.0;
    for (const auto& f : clip.frames) {
        if (f.pts_seconds > 0.0) { have_pts = true; break; }
    }
    plan.timestamps.reserve(static_cast<size_t>(T));
    char buf[64];
    for (int t = 0; t < T; ++t) {
        double mid;
        if (have_pts) {
            const size_t n = clip.frames.size();
            const size_t first = static_cast<size_t>(t) * tp;
            const size_t last = std::min(static_cast<size_t>(t) * tp + static_cast<size_t>(tp) - 1, n - 1);
            mid = (clip.frames[first].pts_seconds + clip.frames[last].pts_seconds) / 2.0;
        } else {
            // No timing information at all: assume frames were sampled at the
            // source rate, else spread over the duration, else 24 fps.
            double fps = clip.source_fps;
            if (fps <= 0.0) {
                fps = (clip.duration_seconds > 0.0)
                    ? static_cast<double>(clip.frames.size()) / clip.duration_seconds
                    : 24.0;
            }
            const double first = (static_cast<double>(t) * tp) / fps;
            const double last = std::min(static_cast<double>(static_cast<double>(t) * tp + tp - 1),
                                         static_cast<double>(clip.frames.size() - 1)) / fps;
            mid = (first + last) / 2.0;
        }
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
    // Video: per-temporal-patch timestamp + vision group.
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
