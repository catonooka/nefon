#include "engine.hpp"
#include "tokenizer.hpp"
#include "http_server.hpp"
#include "serve_cli.hpp"
#include "inkling2_config.hpp"
#include "inkling2_chat.hpp"
#include "inkling2_dflash2.cuh"
#include "inkling2_dspark.cuh"
#include "inkling2_engine.hpp"
#include "inkling2_http_server.hpp"
#include "qwen4exp_draft.hpp"
#include "qwen4exp_engine.hpp"
#include "qwen4exp_http_server.hpp"
#include "nemochonk_chat.hpp"
#include "nemochonk_engine.hpp"
#include "nemochonk_http_server.hpp"
#if defined(NEFON_HAS_DSV41)
#include "dsv41_engine.hpp"
#include "dsv41_http_server.hpp"
#endif

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#if !defined(_WIN32)
#include <unistd.h>
#endif

using namespace hf;

static OpenAiHttpServer* g_server = nullptr;
static inkling2::Inkling2HttpServer* g_inkling2_server = nullptr;
static qwen4exp::Qwen4ExpHttpServer* g_qwen4exp_server = nullptr;
static NemoChonkHttpServer* g_nemochonk_server = nullptr;
#if defined(NEFON_HAS_DSV41)
static dsv41::Dsv41HttpServer* g_dsv41_server = nullptr;
#endif
static volatile sig_atomic_t g_signal_count = 0;
static void on_signal(int sig) {
    g_signal_count = g_signal_count + 1;
    if (g_signal_count >= 2) {
        _exit(128 + sig);
    }
    if (g_server) g_server->stop();
    if (g_inkling2_server) g_inkling2_server->stop();
    if (g_qwen4exp_server) g_qwen4exp_server->stop();
    if (g_nemochonk_server) g_nemochonk_server->stop();
#if defined(NEFON_HAS_DSV41)
    if (g_dsv41_server) g_dsv41_server->stop();
#endif
}

int main(int argc, char** argv) {
    ServeCliOptions opt;
    try {
        opt = parse_serve_cli(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }

    if (opt.show_version) {
        std::printf("nefon-serve %s\n", NEFON_VERSION);
        return 0;
    }
    if (opt.show_help) {
        print_serve_usage();
        return 0;
    }
    for (const auto& flag : opt.unknown_flags) {
        std::fprintf(stderr, "warning: unknown flag ignored: %s\n", flag.c_str());
    }

    if (opt.model_dir.empty()) {
        std::fprintf(stderr, "Error: --model <dir> is required. Run with --help for usage.\n");
        return 1;
    }

    apply_serve_cli_env(opt);

    try {
        const ModelArch arch = detect_model_arch(opt.model_dir);
        if (arch == ModelArch::NemoChonk) {
            NemoChonkEngine::Options nopt;
            nopt.model_path = opt.model_dir;
            nopt.device_id = opt.ecfg.device_id;
            if (opt.scfg.max_context_override > 0) {
                nopt.max_seq_len = opt.scfg.max_context_override;
            }
            if (opt.prefill_chunk > 0) {
                nopt.prefill_batch = std::min(opt.prefill_chunk, 4096);
            }
            nopt.moe_cache_fit = opt.ecfg.moe_cache_fit;
            nopt.moe_cache_mib = opt.ecfg.moe_cache_mib;
            nopt.moe_fill_ctas = opt.ecfg.moe_fill_ctas;
            nopt.moe_tail_skip = opt.moe_tail_skip;
            if (!opt.ecfg.kv_cache_mode.empty()) {
                nopt.kv_cache_mode = opt.ecfg.kv_cache_mode;
            }
            if (opt.ecfg.max_batch_slots > 0) {
                nopt.max_batch_slots = std::clamp(opt.ecfg.max_batch_slots, 1, 4);
            }
            nopt.draft_model_path = opt.draft_model_path;
            nopt.draft_k = opt.ecfg.dfly2_draft_k_explicit ? std::clamp(opt.ecfg.dfly2_draft_k, 1, 7) : 2;
            nopt.ngram_draft = opt.scfg.ngram_draft;
            if (opt.prefix_cache_slots > 0) {
                nopt.prefix_cache_slots = opt.prefix_cache_slots;
            } else if (opt.ecfg.alloc_prefix_ring) {
                nopt.prefix_cache_slots = 8;
            }
            if (!opt.ecfg.prefix_spill_dir.empty()) {
                nopt.prefix_spill_dir = opt.ecfg.prefix_spill_dir;
                nopt.prefix_spill_gb = opt.ecfg.prefix_spill_gib;
            }
            if (opt.ecfg.session_resume) {
                if (!opt.ecfg.prefix_ring_file.empty()) {
                    nopt.session_resume_dir = opt.ecfg.prefix_ring_file;
                } else {
                    const char* xdg = std::getenv("XDG_CACHE_HOME");
                    const char* home = std::getenv("HOME");
                    if (xdg && xdg[0] != '\0') {
                        nopt.session_resume_dir = std::string(xdg) + "/nefon/nemochonk_session";
                    } else if (home && home[0] != '\0') {
                        nopt.session_resume_dir = std::string(home) + "/.cache/nefon/nemochonk_session";
                    } else {
                        nopt.session_resume_dir = "/tmp/nefon_nemochonk_session";
                    }
                }
            }
            const bool want_photon = (opt.prefill_profile == "photon" ||
                                      opt.prefill_profile == "photon-dsa" ||
                                      opt.prefill_profile == "photon-dsa-fast" ||
                                      opt.ecfg.load_photon ||
                                      opt.photon_compress > 0);
            if (want_photon) {
                nopt.photon_c = opt.photon_compress > 0 ? opt.photon_compress : 4;
                nopt.photon_threshold = opt.photon_threshold_explicit ? opt.ecfg.photon_threshold : 8192;
                if (opt.ecfg.photon_front_exact > 0) {
                    nopt.photon_front_exact = opt.ecfg.photon_front_exact;
                }
            }

            NemoChonkEngine engine(nopt);
            Qwen4Tokenizer tok;
            tok.load_from_gguf(engine.gguf());

            if (!opt.cli_prompt.empty()) {
                hf::nemochonk::NemoChonkChatEncoder chat(tok);
                nlohmann::json messages = nlohmann::json::array({
                    nlohmann::json{{"role", "user"}, {"content", opt.cli_prompt}}
                });
                ChatEncodeOptions copts;
                auto [effort, think_enabled] = hf::nemochonk::NemoChonkChatEncoder::normalize_thinking_controls(
                    std::nullopt, opt.scfg.default_reasoning_effort);
                copts.add_generation_prompt = true;
                copts.enable_thinking = think_enabled;
                copts.reasoning_effort = effort;
                copts.preserve_thinking = opt.scfg.preserve_thinking;
                auto prompt_ids = chat.render_tokens(messages, nlohmann::json::array(), copts);

                std::atomic_bool cancel{false};
                if (engine.prefill(prompt_ids, cancel) != 0) {
                    std::fprintf(stderr, "[FATAL] NemoChonk --prompt prefill failed\n");
                    return 1;
                }
                const int max_out = opt.cli_max_tokens > 0 ? opt.cli_max_tokens : opt.scfg.default_max_tokens;
                std::string raw;
                for (int step = 0; step < max_out; ++step) {
                    const auto& logits = engine.logits_cpu();
                    if (logits.empty()) break;
                    const int64_t next_id = static_cast<int64_t>(
                        std::max_element(logits.begin(), logits.end()) - logits.begin());
                    if (tok.is_stop_token(next_id)) break;
                    raw += tok.decode_one(next_id, /*skip_special_tokens=*/false);
                    if (step + 1 < max_out && engine.decode_step(next_id, cancel) != 0) break;
                }
                const auto parsed = hf::nemochonk::parse_nemochonk_response(raw, think_enabled);
                if (!parsed.content.empty()) {
                    std::fwrite(parsed.content.data(), 1, parsed.content.size(), stdout);
                } else if (!parsed.reasoning_content.empty()) {
                    std::fwrite(parsed.reasoning_content.data(), 1, parsed.reasoning_content.size(), stdout);
                }
                std::fputc('\n', stdout);
                std::fflush(stdout);
                return 0;
            }

            if (opt.scfg.model_id == "qwen4-35b-a3b-heretic-exl3-4bpw") {
                opt.scfg.model_id = "nemochonk-nano-95b-a7b";
            }
            if (opt.scfg.model_dir.empty()) opt.scfg.model_dir = opt.model_dir;
            NemoChonkHttpServer server(engine, tok, opt.scfg);
            g_nemochonk_server = &server;
#if !defined(_WIN32)
            std::signal(SIGPIPE, SIG_IGN);
#endif
            std::signal(SIGINT, on_signal);
            std::signal(SIGTERM, on_signal);
            server.run();
            g_nemochonk_server = nullptr;
            return 0;
        }

        if (arch == ModelArch::DeepSeekV41) {
#if defined(NEFON_HAS_DSV41)
            dsv41::Dsv41Engine engine;
            dsv41::Dsv41EngineOptions dopt;
            if (opt.scfg.max_context_override > 0) {
                dopt.max_seq_len = opt.scfg.max_context_override;
            }
            if (opt.prefill_chunk > 0) {
                dopt.prefill_chunk = opt.prefill_chunk;
            }
            if (opt.ecfg.max_batch_slots > 0) {
                dopt.max_batch_slots = std::clamp(opt.ecfg.max_batch_slots, 1, 4);
            }
            dopt.enable_dspark = (std::getenv("NEFON_NO_DSPARK") == nullptr);
            dopt.enable_photon = (opt.prefill_profile != "default" &&
                                  opt.prefill_profile != "exact" &&
                                  opt.prefill_profile != "lossless");
            if (opt.photon_compress > 0) dopt.photon_compress = opt.photon_compress;
            if (opt.photon_threshold_explicit && opt.ecfg.photon_threshold >= 512) {
                dopt.photon_min_tokens = opt.ecfg.photon_threshold;
            }
            if (opt.ecfg.photon_front_exact > 0 && opt.ecfg.photon_front_exact != 512) {
                dopt.photon_tail_tokens = opt.ecfg.photon_front_exact;
            }
            dopt.prefix_cache_bytes = opt.ecfg.alloc_prefix_ring ? (opt.ecfg.prefix_ring_gib << 30) : 0;
            if (opt.ecfg.session_resume) {
                if (!opt.ecfg.prefix_ring_file.empty()) {
                    dopt.session_file = opt.ecfg.prefix_ring_file;
                } else {
                    const char* xdg = std::getenv("XDG_CACHE_HOME");
                    const char* home = std::getenv("HOME");
                    if (xdg && xdg[0]) dopt.session_file = std::string(xdg) + "/nefon/dsv41_session.bin";
                    else if (home && home[0]) dopt.session_file = std::string(home) + "/.cache/nefon/dsv41_session.bin";
                    else dopt.session_file = "/tmp/nefon_dsv41_session.bin";
                }
            }
            engine.init(opt.model_dir, dopt);

            if (opt.scfg.model_id == "qwen4-35b-a3b-heretic-exl3-4bpw") {
                opt.scfg.model_id = "deepseek-v4.1-flash-1214";
            }
            if (opt.scfg.model_dir.empty()) opt.scfg.model_dir = opt.model_dir;
            dsv41::Dsv41HttpServer server(engine, engine.tokenizer(), opt.scfg);
            g_dsv41_server = &server;
#if !defined(_WIN32)
            std::signal(SIGPIPE, SIG_IGN);
#endif
            std::signal(SIGINT, on_signal);
            std::signal(SIGTERM, on_signal);
            server.run();
            g_dsv41_server = nullptr;
            return 0;
#else
            std::fprintf(stderr, "Error: DeepSeek-V4.1 backend requires a CUDA build (reconfigure with -DNEFON_USE_HIP=OFF).\n");
            return 1;
#endif
        }

        if (arch == ModelArch::Qwen4Exp) {
            qwen4exp::Qwen4ExpDraftModel draft_model;
            qwen4exp::Qwen4ExpDraftModel* draft_ptr = nullptr;
            if (!opt.draft_model_path.empty()) {
                const int d_max_seq = (opt.scfg.max_context_override > 0) ? opt.scfg.max_context_override : 32768;
                draft_model.init(opt.draft_model_path, d_max_seq, opt.ecfg.device_id);
                draft_ptr = &draft_model;
            }

            qwen4exp::Qwen4ExpEngine engine;
            qwen4exp::Qwen4ExpInitOptions qopt;
            qopt.device_id = opt.ecfg.device_id;
            if (opt.scfg.max_context_override > 0) {
                qopt.max_seq_len = opt.scfg.max_context_override;
            }
            if (opt.prefill_chunk > 0) {
                qopt.prefill_chunk = std::min(opt.prefill_chunk, 4096);
            }
            if (opt.vram_arena_explicit && opt.ecfg.vram_arena_mib > 0) {
                qopt.vram_arena_mib = opt.ecfg.vram_arena_mib;
            }
            qopt.moe_ram_gib = opt.ecfg.moe_ram_gib;
            qopt.moe_tail_skip = opt.moe_tail_skip;
            qopt.enable_ingraph_moe_cache = opt.ecfg.moe_cache_fit || (opt.ecfg.moe_cache_mib > 0);
            qopt.moe_fill_ctas = opt.ecfg.moe_fill_ctas;
            qopt.hc_quant = opt.hc_quant;
            qopt.kv_cache_mode = opt.ecfg.kv_cache_mode;
            if (opt.ecfg.max_batch_slots > 0) {
                qopt.max_batch_slots = std::clamp(opt.ecfg.max_batch_slots, 1, 4);
            }
            qopt.enable_spec_verify = opt.scfg.ngram_draft || (draft_ptr != nullptr);
            qopt.enable_photon = (opt.prefill_profile == "photon" ||
                                  opt.prefill_profile == "photon-dsa" ||
                                  opt.prefill_profile == "photon-dsa-fast" ||
                                  opt.ecfg.load_photon ||
                                  opt.photon_compress > 0);
            if (opt.photon_compress > 0) {
                qopt.photon_compress = opt.photon_compress;
            }
            if (opt.photon_threshold_explicit && opt.ecfg.photon_threshold >= 512) {
                qopt.photon_min_tokens = opt.ecfg.photon_threshold;
            }
            if (opt.ecfg.photon_front_exact > 0 && opt.ecfg.photon_front_exact != 512) {
                qopt.photon_head_tokens = opt.ecfg.photon_front_exact;
            }
            engine.init(opt.model_dir, qopt);

            std::string qwen38_session_file;
            if (opt.ecfg.session_resume) {
                if (!opt.ecfg.prefix_ring_file.empty()) {
                    qwen38_session_file = opt.ecfg.prefix_ring_file;
                } else {
                    const char* xdg = std::getenv("XDG_CACHE_HOME");
                    const char* home = std::getenv("HOME");
                    if (xdg && xdg[0] != '\0') {
                        qwen38_session_file = std::string(xdg) + "/nefon/qwen38_session.bin";
                    } else if (home && home[0] != '\0') {
                        qwen38_session_file = std::string(home) + "/.cache/nefon/qwen38_session.bin";
                    } else {
                        qwen38_session_file = "/tmp/nefon_qwen38_session.bin";
                    }
                }
            }

            Qwen4Tokenizer tok;
            tok.load_from_gguf(engine.gguf());

            std::string mmproj_path = opt.mmproj_path;
            if (mmproj_path.empty() && opt.scfg.vision_enabled) {
                std::error_code mec;
                std::filesystem::path mpath(opt.model_dir);
                std::filesystem::path mdir = std::filesystem::is_directory(mpath, mec) ? mpath : mpath.parent_path();
                auto find_mmproj = [&](const std::filesystem::path& dir, bool prefer_swift) -> std::string {
                    std::string fallback;
                    if (!std::filesystem::is_directory(dir, mec)) return {};
                    for (const auto& e : std::filesystem::directory_iterator(dir, mec)) {
                        if (!e.is_regular_file(mec)) continue;
                        const std::string fn = e.path().filename().string();
                        if (fn.rfind("mmproj", 0) == 0 && fn.size() > 5 &&
                            fn.compare(fn.size() - 5, 5, ".gguf") == 0) {
                            const bool is_swift = (fn.find("Swift") != std::string::npos || fn.find("swift") != std::string::npos);
                            if (is_swift == prefer_swift) return e.path().string();
                            if (fallback.empty()) fallback = e.path().string();
                        }
                    }
                    return fallback;
                };
                const bool prefer_swift = (opt.model_dir.find("swift") != std::string::npos ||
                                           opt.model_dir.find("Swift") != std::string::npos);
                mmproj_path = find_mmproj(mdir, prefer_swift);
                if (mmproj_path.empty() && mdir.has_parent_path()) {
                    mmproj_path = find_mmproj(mdir.parent_path(), prefer_swift);
                }
            }

            if (opt.scfg.model_id == "qwen4-35b-a3b-heretic-exl3-4bpw") {
                opt.scfg.model_id = "qwen3.8-flash-next";
            }
            const int dk = opt.ecfg.dfly2_draft_k_explicit ? opt.ecfg.dfly2_draft_k : 5;
            qwen4exp::Qwen4ExpHttpServer server(engine, tok, opt.scfg, draft_ptr, dk,
                                                std::move(qwen38_session_file), std::move(mmproj_path));
            g_qwen4exp_server = &server;
#if !defined(_WIN32)
            std::signal(SIGPIPE, SIG_IGN);
#endif
            std::signal(SIGINT, on_signal);
            std::signal(SIGTERM, on_signal);
            server.run();
            return 0;
        }

        if (arch == ModelArch::Inkling2_Loop) {
            const std::string resolved_model = resolve_inkling2_model_path(opt.model_dir);
            std::string tok_dir = resolved_model;
            const bool is_gguf = (tok_dir.size() >= 5 && tok_dir.compare(tok_dir.size() - 5, 5, ".gguf") == 0);
            if (is_gguf) {
                auto slash = tok_dir.find_last_of('/');
                tok_dir = (slash == std::string::npos) ? "." : tok_dir.substr(0, slash);
            }
            inkling2::Inkling2Tokenizer tok;
            tok.load(tok_dir);

            const auto resolve_ink2_df2 = [&]() -> std::string {
                std::error_code df_ec;
                if (!opt.ecfg.dflash2_path.empty()) {
                    std::string p = opt.ecfg.dflash2_path;
                    if (std::filesystem::is_directory(p, df_ec)) p += "/dflash2.safetensors";
                    return p;
                }
                if (const char* env_df2 = std::getenv("NEFON_INK2_DFLASH2"); env_df2 && env_df2[0] != '\0') {
                    std::string p(env_df2);
                    if (std::filesystem::is_directory(p, df_ec)) p += "/dflash2.safetensors";
                    return p;
                }
                return tok_dir + "/dflash2.safetensors";
            };
            const std::string df2_path = resolve_ink2_df2();

            inkling2::Inkling2Engine engine;
            inkling2::Inkling2EngineOptions iopt;
            iopt.device_id = opt.ecfg.device_id;
            {
                kvarn::KVarNMode kv_mode = kvarn::KVarNMode::OFF;
                (void)kvarn::parse_kvarn_mode(opt.ecfg.kv_cache_mode, kv_mode);
                if (kv_mode == kvarn::KVarNMode::OFF) {
                    if (const char* env_kv = std::getenv("NEFON_KV_CACHE"); env_kv && env_kv[0]) {
                        (void)kvarn::parse_kvarn_mode(env_kv, kv_mode);
                    }
                }
                iopt.kvarn_mode = kv_mode;
            }
            if (opt.scfg.max_context_override > 0) {
                iopt.max_seq_len = opt.scfg.max_context_override;
            }
            if (opt.prefill_chunk > 0) {
                iopt.max_chunk_tokens = std::min(opt.prefill_chunk, 4096);
            }
            iopt.max_batch_slots = opt.ecfg.max_batch_slots;
            if (opt.vram_arena_explicit && opt.ecfg.vram_arena_mib > 0) {
                iopt.vram_budget_bytes = opt.ecfg.vram_arena_mib << 20;
            } else {
                // Auto-size static arena tightly so unified RAM is returned to the laptop OS.
                std::error_code ec;
                size_t weights_est = 18ULL << 30;
                if (is_gguf) {
                    const uintmax_t fsz = std::filesystem::file_size(resolved_model, ec);
                    if (!ec && fsz > 0) {
                        weights_est = std::max<size_t>(size_t(fsz * 82 / 100), 1ULL << 30);
                    }
                } else {
                    uintmax_t st_bytes = 0;
                    for (const auto& entry : std::filesystem::directory_iterator(resolved_model, ec)) {
                        if (!entry.is_regular_file(ec)) continue;
                        const std::string fn = entry.path().filename().string();
                        if (fn.size() >= 12 && fn.compare(fn.size() - 12, 12, ".safetensors") == 0 &&
                            fn != "dflash2.safetensors") {
                            st_bytes += entry.file_size(ec);
                        }
                    }
                    if (st_bytes > 0) {
                        // EXL3 checkpoints expand ~12% (8-bpw attn -> BF16 + Q4 decode shadows, ring embed -> BF16)
                        weights_est = std::max<size_t>(size_t(st_bytes * 112 / 100), 1ULL << 30);
                    }
                }
                const bool bf16_kv = (std::getenv("NEFON_INK2_BF16_KV") != nullptr &&
                                      std::getenv("NEFON_INK2_BF16_KV")[0] == '1');
                if (bf16_kv) iopt.kvarn_mode = kvarn::KVarNMode::OFF;
                const size_t bytes_per_tok = bf16_kv ? (18ULL * 1024)
                    : (iopt.kvarn_mode == kvarn::KVarNMode::K4V2) ? (18ULL * 224)
                    : (iopt.kvarn_mode == kvarn::KVarNMode::K4V4) ? (18ULL * 288)
                    : (18ULL * 544);
                const size_t kv_est = size_t(iopt.max_seq_len) * bytes_per_tok;
                int est_batch = iopt.max_batch_slots;
                if (est_batch == 0) {
                    if (const char* env_mb = std::getenv("NEFON_MAX_BATCH"); env_mb && env_mb[0]) {
                        est_batch = std::atoi(env_mb);
                    } else {
                        cudaDeviceProp p_est{};
                        (void)cudaGetDeviceProperties(&p_est, iopt.device_id);
                        est_batch = (p_est.integrated == 0 && !bf16_kv && iopt.kvarn_mode == kvarn::KVarNMode::OFF && iopt.max_seq_len >= 8192) ? 4 : 1;
                    }
                }
                const size_t batch_extra_est = (est_batch > 1) ? (size_t(est_batch - 1) * (48ULL << 20)) : 0;
                const size_t scratch_est = (2100ULL << 20) + batch_extra_est; // chunk scratch + SWA-512 rings + conv states + 2 snaps + batch slots
                const bool has_embedded_dspark =
                    (!is_gguf && inkling2::DSparkDrafter::has_embedded_safetensors(resolved_model));
                size_t drafter_est = 0;
                if (std::getenv("NEFON_NO_DFLASH2") == nullptr &&
                    std::filesystem::exists(df2_path, ec)) {
                    drafter_est = 640ULL << 20;
                } else if (std::getenv("NEFON_NO_DSPARK") == nullptr &&
                           (std::filesystem::exists(tok_dir + "/dspark-Inkling-2-Mini-Q8_0.gguf", ec) ||
                            has_embedded_dspark)) {
                    drafter_est = 1280ULL << 20;
                }
                const size_t headroom = 384ULL << 20;
                const size_t total = weights_est + kv_est + scratch_est + drafter_est + headroom;
                iopt.vram_budget_bytes = (total + ((256ULL << 20) - 1)) & ~((256ULL << 20) - 1);
            }
            engine.init(resolved_model, iopt);

            inkling2::DSparkDrafter dspark;
            inkling2::DFlash2Drafter dflash2;
            inkling2::DSparkDrafter* dspark_ptr = nullptr;
            inkling2::DFlash2Drafter* dflash2_ptr = nullptr;
            cudaDeviceProp prop{};
            (void)cudaGetDeviceProperties(&prop, iopt.device_id);
            const bool is_igpu = (prop.integrated != 0);
            {
                const bool want_df2 = (std::getenv("NEFON_NO_DFLASH2") == nullptr) &&
                                      (std::getenv("NEFON_DSPARK") == nullptr);
                if (want_df2 && std::filesystem::exists(df2_path)) {
                    dflash2.init(df2_path, engine);
                    engine.enable_tap_capture(true);
                    engine.set_tap_callback([&dflash2](float* const taps[4], int p0, int M) {
                        dflash2.ingest_taps(taps, p0, M);
                    });
                    dflash2_ptr = &dflash2;
                } else {
                    const bool force_on  = (std::getenv("NEFON_DSPARK") != nullptr);
                    const bool force_off = (std::getenv("NEFON_NO_DSPARK") != nullptr);
                    const bool want_dspark = force_on || (!force_off && !is_igpu);
                    const std::string dspark_gguf = tok_dir + "/dspark-Inkling-2-Mini-Q8_0.gguf";
                    const std::string dspark_path =
                        std::filesystem::exists(dspark_gguf)
                            ? dspark_gguf
                            : ((!is_gguf && inkling2::DSparkDrafter::has_embedded_safetensors(resolved_model))
                                   ? resolved_model
                                   : std::string());
                    if (want_dspark && !dspark_path.empty()) {
                        dspark.init(dspark_path, engine, iopt.max_seq_len);
                        engine.enable_tap_capture(true);
                        engine.set_tap_callback([&dspark](float* const taps[4], int p0, int M) {
                            dspark.ingest_taps(taps, p0, M);
                        });
                        dspark_ptr = &dspark;
                    }
                }
            }

            if (opt.scfg.model_id == "qwen4-35b-a3b-heretic-exl3-4bpw") {
                opt.scfg.model_id = "inkling-2-mini";
            }
            std::string session_file;
            if (opt.ecfg.session_resume) {
                if (!opt.ecfg.prefix_ring_file.empty()) {
                    session_file = opt.ecfg.prefix_ring_file;
                } else {
                    const char* xdg = std::getenv("XDG_CACHE_HOME");
                    const char* home = std::getenv("HOME");
                    if (xdg && xdg[0] != '\0') {
                        session_file = std::string(xdg) + "/nefon/inkling2_session.bin";
                    } else if (home && home[0] != '\0') {
                        session_file = std::string(home) + "/.cache/nefon/inkling2_session.bin";
                    } else {
                        session_file = "/tmp/nefon_inkling2_session.bin";
                    }
                }
            }
            const bool ink2_photon = (opt.prefill_profile == "photon" ||
                                      opt.prefill_profile == "photon-dsa" ||
                                      opt.prefill_profile == "photon-dsa-fast");
            inkling2::Inkling2HttpServer server(engine, tok, opt.scfg, dspark_ptr, dflash2_ptr, is_igpu, std::move(session_file), ink2_photon);
            g_inkling2_server = &server;
#if !defined(_WIN32)
            std::signal(SIGPIPE, SIG_IGN);
#endif
            std::signal(SIGINT, on_signal);
            std::signal(SIGTERM, on_signal);
            server.run();
            return 0;
        }

        Qwen4Tokenizer tok;
        tok.load(opt.model_dir);

        HyperFoldEngine engine;
        engine.init(opt.model_dir, opt.ecfg);

        opt.scfg.model_dir = opt.model_dir;  // enables the vision tower for multimodal requests
        OpenAiHttpServer server(engine, tok, opt.scfg);
        g_server = &server;
#if !defined(_WIN32)
        std::signal(SIGPIPE, SIG_IGN);
#endif
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        server.run();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FATAL] %s\n", e.what());
        return 1;
    }
    return 0;
}
