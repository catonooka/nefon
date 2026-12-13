// Standalone Stage-0 LSA QSA Indexer Feature Extractor (`nefon-lsa-dump`)
//
// Reads a JSONL file where each line is:
//   {"id": "...", "kind": "session" | "query", "text": "..."}
// Runs Qwen4-35B-A3B through HyperFoldEngine and writes pre-RoPE QSA indexer
// pooled block keys (`[10, n_blks, 128]` FP16) for sessions and pre-RoPE
// indexer queries (`[10, n_tokens, 4, 128]` FP16) for queries into `<out_dir>`.

#include "engine.hpp"
#include "tokenizer.hpp"
#include "json.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace hf;
namespace fs = std::filesystem;

static void print_usage() {
    std::fprintf(stderr,
        "Usage: nefon-lsa-dump --model <dir> --input <jsonl> --output <dir>\n"
        "  [--photon <hfp>] [--photon-threshold <N>] [--mmap-ngram]\n"
        "  [--vram-arena-mib <N>] [--max-tokens <N>] [--use-photon]\n");
}

int main(int argc, char** argv) {
    std::string model_dir;
    std::string photon_path;
    std::string input_jsonl;
    std::string output_dir;
    bool mmap_ngram = false;
    bool use_photon = false;
    bool manifest_only = false;
    int photon_threshold = 4096;
    size_t vram_arena_mib = 23200;
    int max_tokens = 32768;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", name);
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--model") model_dir = need("--model");
        else if (a == "--photon") photon_path = need("--photon");
        else if (a == "--photon-threshold") photon_threshold = std::atoi(need("--photon-threshold").c_str());
        else if (a == "--mmap-ngram") mmap_ngram = true;
        else if (a == "--use-photon") use_photon = true;
        else if (a == "--manifest-only") manifest_only = true;
        else if (a == "--vram-arena-mib") vram_arena_mib = static_cast<size_t>(std::stoull(need("--vram-arena-mib")));
        else if (a == "--max-tokens") max_tokens = std::atoi(need("--max-tokens").c_str());
        else if (a == "--input") input_jsonl = need("--input");
        else if (a == "--output") output_dir = need("--output");
        else if (a == "-h" || a == "--help") { print_usage(); return 0; }
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); print_usage(); return 1; }
    }

    if (model_dir.empty() || input_jsonl.empty() || output_dir.empty()) {
        print_usage();
        return 1;
    }

    fs::create_directories(output_dir);

    Qwen4Tokenizer tok;
    tok.load(model_dir);

    EngineRuntimeConfig cfg{};
    cfg.vram_arena_mib = vram_arena_mib;
    cfg.mmap_ngram = mmap_ngram;
    cfg.ngram_draft = false;
    cfg.load_dfly2 = false;
    cfg.load_mtp = false;
    cfg.session_resume = false;
    cfg.prefix_ring_gib = 0;
    if (!photon_path.empty()) {
        cfg.load_photon = true;
        cfg.photon_path = photon_path;
        cfg.photon_threshold = photon_threshold;
    }

    HyperFoldEngine engine;
    if (!manifest_only) {
        engine.init(model_dir, cfg);
    }

    std::ifstream fin(input_jsonl);
    if (!fin) {
        std::fprintf(stderr, "Failed to open input: %s\n", input_jsonl.c_str());
        return 1;
    }

    std::ofstream f_keys;
    std::ofstream f_queries;
    if (!manifest_only) {
        f_keys.open(fs::path(output_dir) / "keys_f16.bin", std::ios::binary);
        f_queries.open(fs::path(output_dir) / "queries_f16.bin", std::ios::binary);
    }
    nlohmann::json manifest = nlohmann::json::array();

    size_t key_offset_elems = 0;
    size_t query_offset_elems = 0;
    size_t line_idx = 0;
    auto t0 = std::chrono::steady_clock::now();

    std::string line;
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        nlohmann::json rec = nlohmann::json::parse(line);
        const std::string id = rec.at("id").get<std::string>();
        const std::string ns = rec.value("namespace", "default");
        const std::string kind = rec.at("kind").get<std::string>();
        const std::string text = rec.at("text").get<std::string>();

        std::vector<int64_t> ids = tok.tokenize_segment(text, /*allow_special=*/true);
        if (static_cast<int>(ids.size()) > max_tokens) {
            ids.resize(static_cast<size_t>(max_tokens));
        }

        const int orig_tokens = static_cast<int>(ids.size());
        if (kind == "session") {
            // Pad to multiple of 4 tokens so trailing tokens also emit a pooled 4-tok block key
            while ((ids.size() & 3u) != 0u) {
                ids.push_back(tok.eot_token_id());
            }
            if (ids.empty()) continue;

            const int n_blks = static_cast<int>(ids.size()) / 4;
            const size_t k_count = static_cast<size_t>(ModelConfig::NUM_QSA_LAYERS) * n_blks * ModelConfig::QSA_IDX_HEAD_DIM;
            if (!manifest_only) {
                std::vector<uint16_t> k_f16, q_dummy;
                engine.extract_qsa_indexer_nope(
                    ids.data(), static_cast<int>(ids.size()),
                    /*extract_keys=*/true, /*extract_queries=*/false,
                    /*use_photon=*/use_photon, k_f16, q_dummy);
                f_keys.write(reinterpret_cast<const char*>(k_f16.data()),
                             static_cast<std::streamsize>(k_f16.size() * sizeof(uint16_t)));
            }

            // Decode each 4-token block text for span-level recall evaluation
            nlohmann::json blk_texts = nlohmann::json::array();
            for (int b = 0; b < n_blks; ++b) {
                std::vector<int64_t> slice(ids.begin() + b * 4, ids.begin() + (b + 1) * 4);
                blk_texts.push_back(tok.decode(slice, /*skip_special_tokens=*/true));
            }

            manifest.push_back({
                {"id", id},
                {"namespace", ns},
                {"kind", "session"},
                {"orig_tokens", orig_tokens},
                {"padded_tokens", static_cast<int>(ids.size())},
                {"n_blks", n_blks},
                {"offset_elems", key_offset_elems},
                {"count_elems", k_count},
                {"block_texts", blk_texts}
            });
            key_offset_elems += k_count;
        } else if (kind == "query") {
            if (ids.empty()) continue;
            const size_t q_count = static_cast<size_t>(ModelConfig::NUM_QSA_LAYERS) * ids.size() * ModelConfig::QSA_IDX_Q_HEADS * ModelConfig::QSA_IDX_HEAD_DIM;
            if (!manifest_only) {
                std::vector<uint16_t> k_dummy, q_f16;
                engine.extract_qsa_indexer_nope(
                    ids.data(), static_cast<int>(ids.size()),
                    /*extract_keys=*/false, /*extract_queries=*/true,
                    /*use_photon=*/false, k_dummy, q_f16);
                f_queries.write(reinterpret_cast<const char*>(q_f16.data()),
                                static_cast<std::streamsize>(q_f16.size() * sizeof(uint16_t)));
            }

            manifest.push_back({
                {"id", id},
                {"namespace", ns},
                {"kind", "query"},
                {"n_tokens", static_cast<int>(ids.size())},
                {"offset_elems", query_offset_elems},
                {"count_elems", q_count}
            });
            query_offset_elems += q_count;
        }

        ++line_idx;
        if ((line_idx % 25) == 0) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[lsa-dump] processed %zu items (%.1fs)\n", line_idx, sec);
        }
    }

    std::ofstream f_man(fs::path(output_dir) / "manifest.json");
    f_man << manifest.dump(2, ' ', false, nlohmann::json::error_handler_t::replace) << "\n";
    double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[lsa-dump] DONE: %zu items in %.1fs -> %s\n", line_idx, total_sec, output_dir.c_str());
    return 0;
}
