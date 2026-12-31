#include "dsv41_vision.cuh"
#include "dsv41_tokenizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace hf::dsv41;

static int g_pass = 0;
static int g_fail = 0;

static void check(bool ok, const char* name) {
    if (ok) {
        std::printf("  [ok]   %s\n", name);
        ++g_pass;
    } else {
        std::printf("  [FAIL] %s\n", name);
        ++g_fail;
    }
}

static std::vector<uint8_t> make_png_header(uint32_t w, uint32_t h) {
    std::vector<uint8_t> b(32, 0);
    const uint8_t sig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    std::memcpy(b.data(), sig, 8);
    b[11] = 13;
    b[12] = 'I'; b[13] = 'H'; b[14] = 'D'; b[15] = 'R';
    b[16] = static_cast<uint8_t>((w >> 24) & 0xFF);
    b[17] = static_cast<uint8_t>((w >> 16) & 0xFF);
    b[18] = static_cast<uint8_t>((w >> 8) & 0xFF);
    b[19] = static_cast<uint8_t>(w & 0xFF);
    b[20] = static_cast<uint8_t>((h >> 24) & 0xFF);
    b[21] = static_cast<uint8_t>((h >> 16) & 0xFF);
    b[22] = static_cast<uint8_t>((h >> 8) & 0xFF);
    b[23] = static_cast<uint8_t>(h & 0xFF);
    return b;
}

static std::vector<uint8_t> make_jpeg_header(uint16_t w, uint16_t h) {
    std::vector<uint8_t> b = {
        0xFF, 0xD8,                         // SOI
        0xFF, 0xE0, 0x00, 0x06, 'J','F','I','F', // dummy APP0 (len=6)
        0xFF, 0xC0, 0x00, 0x0B, 0x08,       // SOF0 (len=11, precision=8)
        static_cast<uint8_t>((h >> 8) & 0xFF), static_cast<uint8_t>(h & 0xFF),
        static_cast<uint8_t>((w >> 8) & 0xFF), static_cast<uint8_t>(w & 0xFF),
        0x03, 0x01, 0x11, 0x00,
        0xFF, 0xD9
    };
    return b;
}

static std::vector<uint8_t> make_webp_vp8x_header(uint32_t w, uint32_t h) {
    std::vector<uint8_t> b(32, 0);
    std::memcpy(b.data(), "RIFF", 4);
    std::memcpy(b.data() + 8, "WEBP", 4);
    std::memcpy(b.data() + 12, "VP8X", 4);
    const uint32_t wm = w - 1;
    const uint32_t hm = h - 1;
    b[24] = static_cast<uint8_t>(wm & 0xFF);
    b[25] = static_cast<uint8_t>((wm >> 8) & 0xFF);
    b[26] = static_cast<uint8_t>((wm >> 16) & 0xFF);
    b[27] = static_cast<uint8_t>(hm & 0xFF);
    b[28] = static_cast<uint8_t>((hm >> 8) & 0xFF);
    b[29] = static_cast<uint8_t>((hm >> 16) & 0xFF);
    return b;
}

static std::vector<uint8_t> make_bmp_header(int32_t w, int32_t h) {
    std::vector<uint8_t> b(54, 0);
    b[0] = 'B'; b[1] = 'M';
    b[14] = 40; // BITMAPINFOHEADER
    std::memcpy(b.data() + 18, &w, 4);
    std::memcpy(b.data() + 22, &h, 4);
    return b;
}

int main() {
    std::printf("=== Dsv41Vision SeaWander Fast-Path & Auto-CoT Unit Tests ===\n");

    // 1. Native header dimension sniffing (PNG / JPEG / WebP / BMP / invalid)
    int w = 0, h = 0;
    {
        auto png = make_png_header(1280, 800);
        check(Dsv41VisionEncoder::probe_image_dims_fast(png.data(), png.size(), w, h) && w == 1280 && h == 800,
              "PNG IHDR zero-ffprobe dimension probe (1280x800)");
    }
    {
        auto jpg = make_jpeg_header(1920, 1080);
        check(Dsv41VisionEncoder::probe_image_dims_fast(jpg.data(), jpg.size(), w, h) && w == 1920 && h == 1080,
              "JPEG SOF0 zero-ffprobe dimension probe (1920x1080)");
    }
    {
        auto webp = make_webp_vp8x_header(2560, 1440);
        check(Dsv41VisionEncoder::probe_image_dims_fast(webp.data(), webp.size(), w, h) && w == 2560 && h == 1440,
              "WebP VP8X zero-ffprobe dimension probe (2560x1440)");
    }
    {
        auto bmp = make_bmp_header(960, -440); // top-down negative height
        check(Dsv41VisionEncoder::probe_image_dims_fast(bmp.data(), bmp.size(), w, h) && w == 960 && h == 440,
              "BMP top-down zero-ffprobe dimension probe (960x440)");
    }
    {
        const uint8_t junk[32] = {0, 1, 2, 3, 4, 5};
        check(!Dsv41VisionEncoder::probe_image_dims_fast(junk, sizeof(junk), w, h),
              "Unknown bytes cleanly return false (triggers ffprobe fallback)");
    }
    {
        const std::string tmp = "/tmp/test_dsv41_vis_probe.png";
        auto png = make_png_header(1440, 900);
        std::ofstream ofs(tmp, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
        ofs.close();
        const bool ok = Dsv41VisionEncoder::probe_image_file_dims_fast(tmp, w, h) && w == 1440 && h == 900;
        std::filesystem::remove(tmp);
        check(ok, "File-backed PNG header probe (1440x900)");
    }

    // 2. OpenAI detail tiers ("low" / "medium" / "high" / "auto") token budget & OCR gating
    Dsv41VisionConfig base;
    base.max_image_tokens = 2048;
    base.min_pixels = 295936;
    {
        bool ocr_low = true, ocr_med = true, ocr_hi = false, ocr_auto = false;
        auto c_low  = Dsv41VisionEncoder::effective_config_for_detail(base, "low", &ocr_low);
        auto c_med  = Dsv41VisionEncoder::effective_config_for_detail(base, "MEDIUM", &ocr_med);
        auto c_hi   = Dsv41VisionEncoder::effective_config_for_detail(base, "high", &ocr_hi);
        auto c_auto = Dsv41VisionEncoder::effective_config_for_detail(base, "auto", &ocr_auto);

        check(c_low.max_image_tokens == 384 && !ocr_low, "detail='low' caps at 384 tokens & skips OCR upscale");
        check(c_med.max_image_tokens == 768 && !ocr_med, "detail='medium' caps at 768 tokens & skips OCR upscale");
        check(c_hi.max_image_tokens == 2048 && ocr_hi, "detail='high' preserves 2048 Max-OCR tokens");
        check(c_auto.max_image_tokens == 2048 && ocr_auto, "detail='auto' preserves default server config");

        auto p_low  = Dsv41VisionEncoder::plan_resize(1280, 800, c_low);
        auto p_med  = Dsv41VisionEncoder::plan_resize(1280, 800, c_med);
        auto p_hi   = Dsv41VisionEncoder::plan_resize(1920, 1080, c_hi);
        check(p_low.num_tokens() <= 384 && p_low.num_tokens() >= 200, "1280x800 detail='low' produces <=384 vision tokens");
        check(p_med.num_tokens() <= 768 && p_med.num_tokens() > p_low.num_tokens(), "1280x800 detail='medium' produces 385..768 vision tokens");
        check(p_hi.num_tokens() > p_med.num_tokens() && p_hi.num_tokens() <= 2048, "1920x1080 detail='high' preserves full sharp resolution");
        std::printf("  [info] 1280x800 tokens: low=%d, medium=%d | 1920x1080 high=%d\n",
                    p_low.num_tokens(), p_med.num_tokens(), p_hi.num_tokens());
    }

    // 3. Layer-1 Smart Auto-CoT fast-path (EN/VI greetings vs real tasks, effort gates, opt-out)
    {
        unsetenv("NEFON_DSV41_AUTO_COT");
        // Should skip CoT at effort <= 50 (low/minimal) on trivial EN/VI greetings, acks & pings
        const char* should_skip[] = {
            "hi", "Hi!", "Hello there!", "hey bro", "Chào bạn!", "Xin chào", "chào em",
            "ok", "Oke bro", "thanks!", "Cảm ơn nha", "cảm ơn bạn!", "ping", "test",
            "who are you?", "Bạn khỏe không?", "bạn là ai?", "bye", "tạm biệt!"
        };
        for (const char* s : should_skip) {
            check(Dsv41Tokenizer::should_auto_skip_cot(s, true, false, false, 50, false),
                  (std::string("Auto-CoT skips trivial low-effort turn: '") + s + "'").c_str());
        }
        check(Dsv41Tokenizer::should_auto_skip_cot("hi", true, false, false, 25, false),
              "Auto-CoT skips at minimal effort (25)");
        check(Dsv41Tokenizer::should_auto_skip_cot("<system-reminder>cwd=/tmp</system-reminder>\n\nhi", true, false, false, 50, false),
              "Auto-CoT strips <system-reminder> injected context before matching 'hi'");
        check(!Dsv41Tokenizer::should_auto_skip_cot("<system-reminder>cwd=/tmp</system-reminder>\n\nfix main.cpp", true, false, false, 50, false),
              "Auto-CoT preserves CoT when real task follows <system-reminder>");

        // MUST NOT skip on real tasks, math, code, paths, multi-clause greetings, or higher efforts!
        const char* must_keep_cot[] = {
            "Prove x^n + y^n = z^n",
            "2 + 2",
            "hi, fix bug in main.cpp",
            "ok, now run the tests",
            "open Calculator",
            "Viết một bài thơ lục bát về mùa thu",
            "giải phương trình bậc hai",
            "explain CUDA graphs",
            "chào bạn, giúp tôi tối ưu engine nefon",
            "https://github.com/catonooka/nefon",
            "ls /tmp"
        };
        for (const char* s : must_keep_cot) {
            check(!Dsv41Tokenizer::should_auto_skip_cot(s, true, false, false, 50, false),
                  (std::string("Auto-CoT preserves CoT on real task: '") + s + "'").c_str());
        }

        // Strict preconditions: effort > 50, images, response_format, tool continuation, explicit flag, env opt-out
        check(!Dsv41Tokenizer::should_auto_skip_cot("hi", true, false, false, 60, false),
              "Auto-CoT NEVER skips at medium effort (60)");
        check(!Dsv41Tokenizer::should_auto_skip_cot("hi", true, false, false, 75, false),
              "Auto-CoT NEVER skips at high effort (75)");
        check(!Dsv41Tokenizer::should_auto_skip_cot("hi", true, false, false, 100, false),
              "Auto-CoT NEVER skips at max effort (100)");
        check(!Dsv41Tokenizer::should_auto_skip_cot("hi", true, true, false, 50, false),
              "Auto-CoT NEVER skips when request has images");
        check(!Dsv41Tokenizer::should_auto_skip_cot("hi", true, false, true, 50, false),
              "Auto-CoT NEVER skips when response_format is set");
        check(!Dsv41Tokenizer::should_auto_skip_cot("hi", false, false, false, 50, false),
              "Auto-CoT NEVER skips on tool-result continuation turn (last_is_user=false)");
        check(!Dsv41Tokenizer::should_auto_skip_cot("hi", true, false, false, 50, true),
              "Auto-CoT NEVER overrides explicit enable_thinking/budget_tokens");

        setenv("NEFON_DSV41_AUTO_COT", "0", 1);
        check(!Dsv41Tokenizer::should_auto_skip_cot("hi", true, false, false, 50, false),
              "NEFON_DSV41_AUTO_COT=0 cleanly disables Auto-CoT");
        unsetenv("NEFON_DSV41_AUTO_COT");
    }

    std::printf("Summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
