#pragma once

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "http_server.hpp"
#include "hyperfold_config.hpp"

namespace hf {

struct ServeCliOptions {
    std::string model_dir;
    EngineRuntimeConfig ecfg;
    ServerConfig scfg;
    bool show_help = false;
    bool show_version = false;
    std::vector<std::string> unknown_flags;
};

inline ServeCliOptions parse_serve_cli(int argc, const char* const* argv) {
    ServeCliOptions opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            return argv[++i];
        };
        if (a == "--version") {
            opt.show_version = true;
            return opt;
        }
        else if (a == "--model" || a == "-m") opt.model_dir = next();
        else if (a == "--host") opt.scfg.host = next();
        else if (a == "--port") opt.scfg.port = std::stoi(next());
        else if (a == "--model-id") opt.scfg.model_id = next();
        else if (a == "--device") opt.ecfg.device_id = std::stoi(next());
        else if (a == "--no-prefix-ring") opt.ecfg.alloc_prefix_ring = false;
        else if (a == "--prefix-ring-gib") opt.ecfg.prefix_ring_gib = static_cast<size_t>(std::stoull(next()));
        else if (a == "--tier2-kv") opt.ecfg.alloc_tier2_cold_kv = true;
        else if (a == "--mtp") opt.ecfg.load_mtp = true;
        else if (a == "--dfly2") { opt.ecfg.load_dfly2 = true; opt.ecfg.dfly2_path = next(); }
        else if (a == "--draft-k") { opt.ecfg.dfly2_draft_k = std::stoi(next()); opt.ecfg.dfly2_draft_k_explicit = true; }
        else if (a == "--photon") { opt.ecfg.load_photon = true; opt.ecfg.photon_path = next(); }
        else if (a == "--photon-threshold") {
            int thr = std::stoi(next());
            if (thr < 1) throw std::invalid_argument("--photon-threshold must be >= 1");
            opt.ecfg.photon_threshold = thr;
        }
        else if (a == "--photon-front-exact") opt.ecfg.photon_front_exact = std::stoi(next());
        else if (a == "--photon-lazy-bursts") {
            int lb = std::stoi(next());
            if (lb < 0) throw std::invalid_argument("--photon-lazy-bursts must be >= 0");
            opt.ecfg.photon_lazy_bursts = lb;
        }
        else if (a == "--photon-lazy-tiles") {
            int lt = std::stoi(next());
            if (lt < 1) throw std::invalid_argument("--photon-lazy-tiles must be >= 1");
            opt.ecfg.photon_lazy_tiles = lt;
        }
        else if (a == "--photon-mode-b") opt.ecfg.photon_mode_b = true;
        else if (a == "--vram-kv-cap") opt.ecfg.vram_kv_cap_override = std::stoi(next());
        else if (a == "--vram-arena-mib") opt.ecfg.vram_arena_mib = static_cast<size_t>(std::stoull(next()));
        else if (a == "--max-context") opt.scfg.max_context_override = std::stoi(next());
        else if (a == "--default-max-tokens") {
            int dmt = std::stoi(next());
            if (dmt < 1) throw std::invalid_argument("--default-max-tokens must be >= 1");
            opt.scfg.default_max_tokens = dmt;
            if (opt.scfg.cap_max_tokens < dmt) opt.scfg.cap_max_tokens = dmt;
        }
        else if (a == "--cap-max-tokens") {
            int cap = std::stoi(next());
            if (cap < 1) throw std::invalid_argument("--cap-max-tokens must be >= 1");
            opt.scfg.cap_max_tokens = cap;
        }
        else if (a == "--think-budget") opt.scfg.think_budget = std::stoi(next());
        else if (a == "--session-resume") opt.ecfg.session_resume = true;
        else if (a == "--help" || a == "-h") {
            opt.show_help = true;
            return opt;
        }
        else {
            opt.unknown_flags.push_back(a);
        }
    }
    opt.scfg.photon_threshold = opt.ecfg.photon_threshold;
    return opt;
}

inline void print_serve_usage() {
    std::printf("Usage: nefon-serve --model <dir> [--host 127.0.0.1] [--port 8902] "
                "[--model-id <name>] [--device 0] [--vram-arena-mib 24256] "
                "[--no-prefix-ring] [--prefix-ring-gib 24] [--tier2-kv] [--mtp] "
                "[--dfly2 <path.hfd>] [--draft-k 5] [--photon <path.hfp>] "
                "[--photon-threshold 8192] [--photon-front-exact 512] [--photon-lazy-bursts <N>] [--photon-lazy-tiles <N>] [--photon-mode-b] "
                "[--vram-kv-cap <tok>] [--max-context <tok>] [--default-max-tokens 4096] "
                "[--think-budget <tok>] [--session-resume]\n");
}

} // namespace hf
