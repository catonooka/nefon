#include "engine.hpp"
#include "tokenizer.hpp"
#include "http_server.hpp"
#include "serve_cli.hpp"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace hf;

static OpenAiHttpServer* g_server = nullptr;
static void on_signal(int) {
    if (g_server) g_server->stop();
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
        Qwen4Tokenizer tok;
        tok.load(opt.model_dir);

        HyperFoldEngine engine;
        engine.init(opt.model_dir, opt.ecfg);

        opt.scfg.model_dir = opt.model_dir;  // enables the vision tower for multimodal requests
        OpenAiHttpServer server(engine, tok, opt.scfg);
        g_server = &server;
        std::signal(SIGPIPE, SIG_IGN);
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        server.run();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FATAL] %s\n", e.what());
        return 1;
    }
    return 0;
}
