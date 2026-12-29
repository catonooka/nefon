#pragma once

#include <memory>

#include "http_server.hpp"
#include "nemochonk_engine.hpp"
#include "tokenizer.hpp"

namespace hf {

// HTTP front end for the NemoChonk engine: OpenAI /v1/chat/completions,
// Anthropic /v1/messages & /v1/messages/count_tokens, /v1/models, /health,
// /metrics, /api/stats, Web UI (/ and /ui), and multi-tenant PHOTON-LSA
// /v1/memory/* endpoints with Bearer ACL + KVGov prefix-cache salting.
class NemoChonkHttpServer {
public:
    NemoChonkHttpServer(NemoChonkEngine& engine,
                        const hf::Qwen4Tokenizer& tokenizer,
                        const ServerConfig& config);
    ~NemoChonkHttpServer();

    NemoChonkHttpServer(const NemoChonkHttpServer&) = delete;
    NemoChonkHttpServer& operator=(const NemoChonkHttpServer&) = delete;

    // Bind to configured host:port (supports port == 0 for OS-assigned ephemeral port).
    int bind();
    // Run the accept loop after bind() (or call run() directly to bind + listen).
    void listen_after_bind();
    void run();
    void stop();

    int bound_port() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hf
