#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
#include <unordered_set>

#include "gguf_loader.hpp"
#include "httplib.h"
#include "json.hpp"
#include "nemochonk_chat.hpp"
#include "nemochonk_engine.hpp"
#include "nemochonk_http_server.hpp"
#include "nemochonk_synthetic_gguf.hpp"
#include "tokenizer.hpp"

namespace {

using json = nlohmann::json;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

int current_pid() {
#ifdef _WIN32
    return _getpid();
#else
    return static_cast<int>(::getpid());
#endif
}

std::filesystem::path scratch_root() {
    const char* tmp = std::getenv("TMPDIR");
    const std::filesystem::path base =
        (tmp && tmp[0] != '\0') ? std::filesystem::path(tmp) : std::filesystem::temp_directory_path();
    return base / ("nefon_nemochonk_http_contract_" + std::to_string(current_pid()));
}

void write_acl_file(const std::filesystem::path& path) {
    const json acl = {
        {"server_secret", "nemochonk-test-secret-key-01"},
        {"principals", {
            {"alice", {
                {"token", "tok_alice_secret"},
                {"write_scope", "private:alice"},
                {"read_scopes", {"private:alice", "shared:team"}},
                {"admin", false}
            }},
            {"bob", {
                {"token", "tok_bob_secret"},
                {"write_scope", "private:bob"},
                {"read_scopes", {"private:bob"}},
                {"admin", false}
            }},
            {"admin", {
                {"token", "tok_admin_secret"},
                {"write_scope", "private:admin"},
                {"read_scopes", {"private:admin", "shared:team"}},
                {"admin", true}
            }}
        }}
    };
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write ACL file: " + path.string());
    out << acl.dump(2);
}

} // namespace

int main() {
    const auto root = scratch_root();
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root / "memory");

    const auto model_path = root / "model.gguf";
    const auto draft_path = root / "draft.gguf";
    const auto acl_path = root / "acl.json";

    nemochonk_synthetic::write_model(model_path, /*draft=*/false, /*include_tokenizer=*/true);
    nemochonk_synthetic::write_model(draft_path, /*draft=*/true, /*include_tokenizer=*/false);
    write_acl_file(acl_path);

    try {
        hf::NemoChonkEngine::Options options;
        options.model_path = model_path.string();
        options.draft_model_path = draft_path.string();
        options.draft_k = 2;
        options.ngram_draft = true;
        options.prefix_cache_slots = 4;
        options.moe_cache_capacity = 32;
        options.kv_cache_mode = "int8";
        hf::NemoChonkEngine engine(options);

        // Gate: synthetic test VRAM must stay strictly under 48 MiB.
        const size_t total_vram = engine.stats().vram_bytes + engine.stats().draft_vram_bytes;
        std::cout << "[VRAM] trunk=" << engine.stats().vram_bytes
                  << " draft=" << engine.stats().draft_vram_bytes
                  << " total_mib=" << (double(total_vram) / (1024.0 * 1024.0)) << "\n";
        require(total_vram < 48ULL * 1024ULL * 1024ULL,
                "NemoChonk HTTP contract test exceeded 48 MiB VRAM budget");

        hf::Qwen4Tokenizer tokenizer;
        tokenizer.load_from_gguf(engine.gguf());

        // ---------------------------------------------------------------------
        // Part A: Full server with LSA Memory + Bearer ACL + strict chat auth
        // ---------------------------------------------------------------------
        hf::ServerConfig scfg;
        scfg.host = "127.0.0.1";
        scfg.port = 0; // OS-assigned ephemeral port
        scfg.model_id = "nemochonk-test";
        scfg.memory_dir = (root / "memory").string();
        scfg.memory_acl = acl_path.string();
        scfg.memory_acl_strict_chat = true;

        hf::NemoChonkHttpServer server(engine, tokenizer, scfg);
        const int port = server.bind();
        require(port > 0, "ephemeral port bind failed");
        std::thread server_thread([&] { server.listen_after_bind(); });

        struct ServerStopper {
            hf::NemoChonkHttpServer& srv;
            std::thread& th;
            ~ServerStopper() {
                srv.stop();
                if (th.joinable()) th.join();
            }
        } stopper{server, server_thread};

        httplib::Client client("127.0.0.1", port);
        client.set_connection_timeout(5, 0);
        client.set_read_timeout(30, 0);

        const httplib::Headers alice_hdr = {{"Authorization", "Bearer tok_alice_secret"}};
        const httplib::Headers bob_hdr = {{"Authorization", "Bearer tok_bob_secret"}};
        const httplib::Headers admin_hdr = {{"Authorization", "Bearer tok_admin_secret"}};
        const httplib::Headers bad_hdr = {{"Authorization", "Bearer invalid_token_xyz"}};

        // Test 12.1: health_metrics_models + web UI + /api/stats
        {
            bool healthy = false;
            for (int i = 0; i < 100; ++i) {
                auto r = client.Get("/health");
                if (r && r->status == 200) {
                    const auto j = json::parse(r->body);
                    require(j.at("ok") == true, "health.ok must be true");
                    require(j.at("status") == "ok", "health.status must be ok");
                    require(j.at("arch") == "nemochonk", "health.arch must be nemochonk");
                    require(j.contains("moe_cache") && j["moe_cache"].is_object(), "health.moe_cache missing");
                    require(j.contains("mtp_draft") && j["mtp_draft"].at("enabled") == true, "health.mtp_draft missing/disabled");
                    require(j.contains("prefix_cache") && j["prefix_cache"].is_object(), "health.prefix_cache missing");
                    require(j.contains("lsa_memory") && j["lsa_memory"].at("enabled") == true, "health.lsa_memory missing/disabled");
                    healthy = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            require(healthy, "GET /health did not become ready");

            auto models = client.Get("/v1/models");
            require(models && models->status == 200, "GET /v1/models failed");
            const auto mj = json::parse(models->body);
            require(mj.at("data").at(0).at("id") == "nemochonk-test", "GET /v1/models returned wrong model id");

            auto ui = client.Get("/");
            require(ui && ui->status == 200 && ui->body.find("<html") != std::string::npos, "GET / failed");
            auto ui2 = client.Get("/ui");
            require(ui2 && ui2->status == 200, "GET /ui failed");

            auto stats = client.Get("/api/stats");
            require(stats && stats->status == 200, "GET /api/stats failed");
            require(json::parse(stats->body).at("engine") == "nemochonk", "GET /api/stats engine mismatch");
            std::cout << "[12.1] health_metrics_models: PASS\n";
        }

        // Test 12.2: openai_nonstream_and_sse_stream (with role-alternation sanitizer + strict chat ACL)
        {
            const json chat_req = {
                {"model", "nemochonk-test"},
                {"messages", {
                    {{"role", "system"}, {"content", "Be brief."}},
                    {{"role", "user"}, {"content", "First user turn."}},
                    {{"role", "user"}, {"content", "Consecutive user turn!"}},
                    {{"role", "system"}, {"content", "Mid-conversation system note."}},
                    {{"role", "user"}, {"content", "Final user turn."}}
                }},
                {"temperature", 0.0},
                {"max_tokens", 6},
                {"stream", false}
            };

            // Strict chat ACL blocks unauthenticated request
            auto unauth = client.Post("/v1/chat/completions", chat_req.dump(), "application/json");
            require(unauth && unauth->status == 401, "strict chat ACL must return 401 without Bearer token");

            // Authenticated non-streaming request
            auto resp = client.Post("/v1/chat/completions", alice_hdr, chat_req.dump(), "application/json");
            require(resp && resp->status == 200, "OpenAI non-stream failed");
            const auto rj = json::parse(resp->body);
            require(rj.at("object") == "chat.completion", "OpenAI object mismatch");
            require(rj.at("choices").at(0).at("message").at("role") == "assistant", "assistant role missing");
            require(rj.at("usage").at("prompt_tokens").get<int>() > 0, "prompt_tokens must be > 0");
            require(rj.at("usage").at("completion_tokens").get<int>() > 0, "completion_tokens must be > 0");

            // Authenticated SSE streaming request with include_usage
            json sse_req = chat_req;
            sse_req["stream"] = true;
            sse_req["stream_options"] = {{"include_usage", true}};
            auto sresp = client.Post("/v1/chat/completions", alice_hdr, sse_req.dump(), "application/json");
            require(sresp && sresp->status == 200, "OpenAI SSE stream failed");
            require(sresp->body.find("chat.completion.chunk") != std::string::npos, "SSE missing chunk object");
            require(sresp->body.find("\"usage\"") != std::string::npos, "SSE missing include_usage chunk");
            require(sresp->body.find("data: [DONE]") != std::string::npos, "SSE missing data: [DONE]");

            // Stochastic Hermes-like sampling params (top_p=1.0, top_k=0, min_p=0.005, presence_penalty=0.2)
            json stoch_req = chat_req;
            stoch_req["temperature"] = 1.0;
            stoch_req["top_p"] = 1.0;
            stoch_req["top_k"] = 0;
            stoch_req["min_p"] = 0.005;
            stoch_req["presence_penalty"] = 0.2;
            auto st_resp = client.Post("/v1/chat/completions", alice_hdr, stoch_req.dump(), "application/json");
            require(st_resp && st_resp->status == 200, "OpenAI stochastic top_p=1 top_k=0 min_p request failed");

            // Check /metrics after chat generation
            auto metrics = client.Get("/metrics");
            require(metrics && metrics->status == 200, "GET /metrics failed");
            require(metrics->body.find("nemochonk_requests_total") != std::string::npos, "metrics missing requests_total");
            require(metrics->body.find("tok_per_sec") != std::string::npos, "metrics missing tok_per_sec");
            require(metrics->body.find("ttft_ms") != std::string::npos, "metrics missing ttft_ms");
            require(metrics->body.find("active_requests") != std::string::npos, "metrics missing active_requests");
            std::cout << "[12.2] openai_nonstream_and_sse_stream: PASS\n";
        }

        // Test 12.3: anthropic_messages_and_count_tokens (JSON + SSE)
        {
            const json count_req = {
                {"model", "nemochonk-test"},
                {"system", "You are helpful."},
                {"messages", {{{"role", "user"}, {"content", "Count these tokens please."}}}}
            };
            auto cresp = client.Post("/v1/messages/count_tokens", alice_hdr, count_req.dump(), "application/json");
            require(cresp && cresp->status == 200, "POST /v1/messages/count_tokens failed");
            const auto cj = json::parse(cresp->body);
            require(cj.at("input_tokens").get<int>() > 0, "count_tokens must return input_tokens > 0");

            const json msg_req = {
                {"model", "nemochonk-test"},
                {"system", "You are helpful."},
                {"messages", {{{"role", "user"}, {"content", "Hello Anthropic API."}}}},
                {"thinking", {{"type", "enabled"}, {"budget_tokens", 4}}},
                {"temperature", 0.0},
                {"max_tokens", 6},
                {"stream", false}
            };
            auto mresp = client.Post("/v1/messages", alice_hdr, msg_req.dump(), "application/json");
            require(mresp && mresp->status == 200, "POST /v1/messages non-stream failed");
            const auto mj = json::parse(mresp->body);
            require(mj.at("type") == "message", "Anthropic type must be message");
            require(mj.at("content").is_array() && !mj.at("content").empty(), "Anthropic content missing");
            require(mj.at("usage").at("input_tokens").get<int>() > 0, "Anthropic input_tokens must be > 0");
            require(mj.at("usage").at("output_tokens").get<int>() > 0, "Anthropic output_tokens must be > 0");

            json msg_sse_req = msg_req;
            msg_sse_req["stream"] = true;
            auto msse = client.Post("/v1/messages", alice_hdr, msg_sse_req.dump(), "application/json");
            require(msse && msse->status == 200, "POST /v1/messages SSE failed");
            require(msse->body.find("event: message_start") != std::string::npos, "Anthropic SSE missing message_start");
            require(msse->body.find("event: content_block_delta") != std::string::npos, "Anthropic SSE missing content_block_delta");
            require(msse->body.find("event: message_delta") != std::string::npos, "Anthropic SSE missing message_delta");
            require(msse->body.find("event: message_stop") != std::string::npos, "Anthropic SSE missing message_stop");
            std::cout << "[12.3] anthropic_messages_and_count_tokens: PASS\n";
        }

        // Test 12.4: lsa_memory_acl_and_endpoints
        {
            // Unauthenticated & bad token -> 401
            auto unauth_stats = client.Get("/v1/memory/stats");
            require(unauth_stats && unauth_stats->status == 401, "unauth /v1/memory/stats must return 401");
            auto bad_stats = client.Get("/v1/memory/stats", bad_hdr);
            require(bad_stats && bad_stats->status == 401, "invalid Bearer /v1/memory/stats must return 401");

            // Cross-tenant write forbidden -> 403
            const json forbidden_ingest = {
                {"episode_id", "ep_cross"},
                {"scope", "private:bob"},
                {"text", "Alice must not write to Bob scope."}
            };
            auto fin = client.Post("/v1/memory/ingest", alice_hdr, forbidden_ingest.dump(), "application/json");
            require(fin && fin->status == 403, "cross-tenant write must return 403");

            // Valid ingest by alice -> 200
            const json ingest_req = {
                {"episode_id", "ep_alice_1"},
                {"timestamp", "2026-12-29T12:00:00Z"},
                {"text", "Project Nebula uses cobalt alloy optical resonator calibration at 420nm."},
                {"metadata", {{"tag", "calibration"}}}
            };
            auto in_res = client.Post("/v1/memory/ingest", alice_hdr, ingest_req.dump(), "application/json");
            require(in_res && in_res->status == 200,
                    "alice /v1/memory/ingest failed: " + (in_res ? std::to_string(in_res->status) + " " + in_res->body : "null"));
            const auto inj = json::parse(in_res->body);
            require(inj.at("episode_id") == "ep_alice_1", "ingested episode_id mismatch");
            require(inj.at("scope") == "private:alice", "ingested scope mismatch");
            require(inj.at("n_blks").get<int>() > 0, "ingested n_blks must be > 0");

            // Recall by alice (hybrid + lsa) -> 200 and finds ep_alice_1
            const json recall_req = {
                {"query", "cobalt alloy optical resonator calibration"},
                {"top_k", 5},
                {"include_text", true},
                {"mode", "hybrid"}
            };
            auto rec_res = client.Post("/v1/memory/recall", alice_hdr, recall_req.dump(), "application/json");
            require(rec_res && rec_res->status == 200, "alice /v1/memory/recall failed");
            const auto recj = json::parse(rec_res->body);
            require(recj.at("results").is_array() && !recj.at("results").empty(), "alice recall returned empty results");
            require(recj.at("results").at(0).at("episode_id") == "ep_alice_1", "alice recall did not return ep_alice_1");

            // Recall by bob -> 200 with 0 results (structural tenant isolation)
            auto bob_rec = client.Post("/v1/memory/recall", bob_hdr, recall_req.dump(), "application/json");
            require(bob_rec && bob_rec->status == 200, "bob /v1/memory/recall failed");
            require(json::parse(bob_rec->body).at("results").empty(), "bob must not see alice episodes");

            // Direct GET episode by alice -> 200; by bob -> 404
            auto ep_alice = client.Get("/v1/memory/episode/ep_alice_1", alice_hdr);
            require(ep_alice && ep_alice->status == 200, "alice GET episode failed");
            require(json::parse(ep_alice->body).at("episode_id") == "ep_alice_1", "GET episode id mismatch");
            auto ep_bob = client.Get("/v1/memory/episode/ep_alice_1", bob_hdr);
            require(ep_bob && ep_bob->status == 404, "bob GET alice episode must return 404");

            // Stats by alice -> 200 with 1 live episode
            auto st_alice = client.Get("/v1/memory/stats", alice_hdr);
            require(st_alice && st_alice->status == 200, "alice /v1/memory/stats failed");
            const auto stj = json::parse(st_alice->body);
            require(stj.at("principal") == "alice", "stats principal mismatch");
            bool found_alice_scope = false;
            for (const auto& sc : stj.at("scopes")) {
                if (sc.at("scope") == "private:alice" && sc.at("episodes_live").get<int>() == 1) {
                    found_alice_scope = true;
                }
            }
            require(found_alice_scope, "alice stats missing live episode count");

            // Forget + compact by alice -> 200
            auto fg_res = client.Post("/v1/memory/forget/ep_alice_1", alice_hdr, "", "application/json");
            require(fg_res && fg_res->status == 200 && json::parse(fg_res->body).at("forgotten") == true,
                    "alice /v1/memory/forget failed");
            auto cp_res = client.Post("/v1/memory/compact", alice_hdr, "", "application/json");
            require(cp_res && cp_res->status == 200, "alice /v1/memory/compact failed");

            // Reload ACL: non-admin alice -> 403, admin -> 200
            auto rl_alice = client.Post("/v1/memory/reload_acl", alice_hdr, "", "application/json");
            require(rl_alice && rl_alice->status == 403, "non-admin reload_acl must return 403");
            auto rl_admin = client.Post("/v1/memory/reload_acl", admin_hdr, "", "application/json");
            require(rl_admin && rl_admin->status == 200 && json::parse(rl_admin->body).at("reloaded") == true,
                    "admin reload_acl failed");
            std::cout << "[12.4] lsa_memory_acl_and_endpoints: PASS\n";
        }

        // Stop Part A server cleanly before Part B
        server.stop();
        if (server_thread.joinable()) server_thread.join();

        // ---------------------------------------------------------------------
        // Part B: Verify disabled LSA memory returns 503 cleanly
        // ---------------------------------------------------------------------
        {
            hf::ServerConfig scfg_nolsa;
            scfg_nolsa.host = "127.0.0.1";
            scfg_nolsa.port = 0;
            scfg_nolsa.model_id = "nemochonk-nolsa";
            hf::NemoChonkHttpServer srv2(engine, tokenizer, scfg_nolsa);
            const int port2 = srv2.bind();
            std::thread th2([&] { srv2.listen_after_bind(); });
            struct Stopper2 {
                hf::NemoChonkHttpServer& s;
                std::thread& t;
                ~Stopper2() { s.stop(); if (t.joinable()) t.join(); }
            } stop2{srv2, th2};

            httplib::Client c2("127.0.0.1", port2);
            auto r503 = c2.Get("/v1/memory/stats");
            require(r503 && r503->status == 503, "disabled LSA memory must return 503");
            auto h2 = c2.Get("/health");
            require(h2 && h2->status == 200 && json::parse(h2->body).at("lsa_memory").at("enabled") == false,
                    "disabled LSA health must report lsa_memory.enabled=false");
        }

        // Test 12.6: sampling regression (top_p=1.0 + top_k=0 must never overshoot to vocab-1;
        // min_p, presence_penalty, and non-finite guards must hold)
        {
            std::vector<float> logits(4096, -30.0f);
            logits[10] = 0.0f;
            logits[11] = 0.0f;
            logits[12] = 0.0f;
            logits[13] = 0.0f;
            hf::NemoChonkSampleParams p;
            p.temperature = 1.0f;
            p.top_p = 1.0f;
            p.top_k = 0;
            std::mt19937_64 rng(42);
            for (int i = 0; i < 500; ++i) {
                const int64_t tok = hf::nemochonk_sample_token(logits, p, rng);
                require(tok >= 10 && tok <= 13,
                        "top_p=1.0 top_k=0 overshot CDF / selected tail token " + std::to_string(tok));
            }

            // min_p must prune low-probability tail tokens even when top_p=1.0, top_k=0
            std::vector<float> logits_minp(512, -4.0f);
            logits_minp[5] = 0.0f;
            hf::NemoChonkSampleParams pm;
            pm.temperature = 1.0f;
            pm.top_p = 1.0f;
            pm.top_k = 0;
            pm.min_p = 0.1f; // exp(-4) ~= 0.0183 < 0.1 -> only token 5 survives
            for (int i = 0; i < 200; ++i) {
                require(hf::nemochonk_sample_token(logits_minp, pm, rng) == 5,
                        "min_p failed to prune sub-threshold tokens");
            }

            // presence_penalty must penalize previously generated tokens
            std::vector<float> logits_pp(64, -20.0f);
            logits_pp[5] = 0.0f;
            logits_pp[7] = -1.0f;
            std::unordered_set<int64_t> seen{5};
            hf::NemoChonkSampleParams pp;
            pp.temperature = 1.0f;
            pp.top_p = 1.0f;
            pp.top_k = 0;
            pp.min_p = 0.05f;
            pp.presence_penalty = 10.0f;
            for (int i = 0; i < 100; ++i) {
                require(hf::nemochonk_sample_token(logits_pp, pp, rng, &seen) == 7,
                        "presence_penalty failed to penalize seen token");
            }

            // Non-finite logits must never fall through to vocab_size - 1
            std::vector<float> logits_nan(256, -10.0f);
            logits_nan[17] = 5.0f;
            logits_nan[18] = std::numeric_limits<float>::quiet_NaN();
            logits_nan[19] = std::numeric_limits<float>::infinity();
            for (int i = 0; i < 50; ++i) {
                const int64_t tok = hf::nemochonk_sample_token(logits_nan, p, rng);
                require(tok == 17, "non-finite logit guard failed, got " + std::to_string(tok));
            }
            std::cout << "[12.6] sampling_top_p_1_and_min_p_presence: PASS\n";
        }

        std::filesystem::remove_all(root);
        std::cout << "nemochonk_http_contract: ALL PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "nemochonk_http_contract: FAIL: " << e.what() << "\n";
        std::filesystem::remove_all(root);
        return 1;
    }
}
