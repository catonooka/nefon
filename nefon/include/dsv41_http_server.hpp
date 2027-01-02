#pragma once

#include "dsv41_engine.hpp"
#include "dsv41_tokenizer.hpp"
#include "dsv41_vision.cuh"
#include "dsv41_dsml_drafter.hpp"
#include "seawander_stream.hpp"
#include "constrained_grammar.hpp"
#include "http_common.hpp"
#include "http_server.hpp"
#include "prefix_telemetry.hpp"
#include "web_ui.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace httplib {
class Server;
}

namespace hf {
namespace dsv41 {

class Dsv41HttpServer {
public:
    Dsv41HttpServer(Dsv41Engine& engine,
                    const Dsv41Tokenizer& tokenizer,
                    const ServerConfig& cfg);
    ~Dsv41HttpServer();

    Dsv41HttpServer(const Dsv41HttpServer&) = delete;
    Dsv41HttpServer& operator=(const Dsv41HttpServer&) = delete;

    void run();
    void stop();

private:
    Dsv41Engine& engine_;
    const Dsv41Tokenizer& tok_;
    ServerConfig cfg_;
    std::unique_ptr<httplib::Server> svr_;
    std::unique_ptr<Dsv41VisionEncoder> vision_;
    bool vision_available_ = false;
    std::mutex gen_mtx_;
    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> busy_{false};
    std::atomic<uint64_t> total_requests_{0};
    std::atomic<uint64_t> total_completed_{0};
    std::atomic<uint64_t> total_errors_{0};
    std::atomic<uint64_t> total_prompt_tokens_{0};
    std::atomic<uint64_t> total_cached_tokens_{0};
    std::atomic<uint64_t> total_output_tokens_{0};
    std::atomic<uint64_t> total_decode_tokens_{0};
    std::atomic<uint64_t> total_spec_steps_{0};
    std::atomic<uint64_t> total_spec_accepted_{0};
    std::atomic<uint64_t> total_prefill_us_{0};
    std::atomic<uint64_t> total_decode_us_{0};
    std::atomic<uint64_t> queue_depth_{0};
    LiveTelemetry telemetry_;
    PrefixHitTelemetry prefix_telemetry_;
    http_common::LogRingBuffer log_ring_{128};
    std::mutex grammar_vocab_mtx_;
    std::shared_ptr<const GrammarVocabIndex> grammar_vocab_;
    std::shared_ptr<const GrammarVocabIndex> get_grammar_vocab();
    void record_completed_request(uint64_t req_id, const char* api, size_t prompt_toks,
                                  const Dsv41GenResult& r, const std::string& finish_reason, bool stream);
    struct VisionCacheKey {
        uint64_t hash = 0;
        std::string detail;
        std::string src;
        bool operator==(const VisionCacheKey& o) const noexcept {
            return hash == o.hash && detail == o.detail && src == o.src;
        }
    };
    struct VisionCacheKeyHash {
        size_t operator()(const VisionCacheKey& k) const noexcept {
            return static_cast<size_t>(k.hash);
        }
    };
    struct VisionCacheEntry {
        VisionCacheKey key;
        std::shared_ptr<const Dsv41EncodedImage> img;
        size_t bytes = 0;
    };
    std::mutex vision_init_mtx_;
    std::mutex vision_gpu_mtx_[4];
    std::atomic<uint64_t> vision_rr_{0};
    std::mutex vision_cache_mtx_;
    std::list<VisionCacheEntry> vision_lru_;
    std::unordered_map<VisionCacheKey, std::list<VisionCacheEntry>::iterator, VisionCacheKeyHash> vision_index_;
    size_t vision_cache_bytes_ = 0;
    size_t vision_cache_limit_bytes_ = 1024ULL << 20;
    std::atomic<uint64_t> vision_cache_hits_{0};
    std::atomic<uint64_t> vision_cache_misses_{0};

    struct PreparedVisuals {
        std::vector<int32_t> expanded_ids;
        std::vector<int> override_pos;
        std::vector<__nv_bfloat16> override_rows;
        double visual_ms = 0.0;
        int cache_hits = 0;
        int cache_misses = 0;
        size_t total_image_tokens = 0;
    };
    // Safe to call without holding gen_mtx_; acquires gen_mtx_ only when an image cache miss requires GPU encoding.
    PreparedVisuals prepare_visuals(const Dsv41EncodedPrompt& ep);

    // Continuous batching + prefix-locality scheduler (active when engine_.max_batch_slots() > 1).
    struct BatchJob;
    std::mutex batch_mtx_;
    std::condition_variable batch_cv_;
    std::condition_variable excl_cv_;
    std::deque<std::shared_ptr<BatchJob>> pending_;
    std::thread batch_thread_;
    bool batch_running_ = false;
    bool batch_stop_ = false;
    bool batch_parked_ = true;
    int exclusive_waiters_ = 0;
    std::atomic<bool> yield_flag_{false};
    std::atomic<int> active_batch_{0};
    std::atomic<bool> dspark_tree_enabled_{false};
    std::atomic<int> tree_max_nodes_{6};
    std::atomic<int> widecopy_max_k_{31};
    std::atomic<int> max_ragged_m_{48};
    void start_batch_loop();
    void stop_batch_loop();
    void batch_loop();
    void acquire_exclusive();
    void release_exclusive();
    std::mutex dsml_cache_mtx_;
    std::unordered_map<uint64_t, std::shared_ptr<const DsmlTrieDrafter>> dsml_trie_cache_;
    std::shared_ptr<const DsmlTrieDrafter> get_or_compile_dsml_trie(const std::string& tools_json);

    Dsv41GenResult execute_generation(
        const std::vector<int32_t>& prompt_ids,
        Dsv41GenParams params,
        std::vector<int> ov_pos,
        std::vector<__nv_bfloat16> ov_rows);

    // SeaWander LiveStream v1.0: Causal Video KV Tube sessions + RFC 6455 Binary WebSocket
    struct LiveTubeSession {
        std::string session_id;
        std::string goal;
        std::vector<int32_t> token_ids;
        std::vector<int> ov_pos;
        std::vector<__nv_bfloat16> ov_rows;
        int harness_prefix_tokens = 0;
        int delta_turns = 0;
        int stuck_streak = 0;
        bool last_had_action = false;
        std::vector<std::string> recent_actions;
        // v1.2 O(1) Episodic Reading Notebook (deduplicated posts/articles harvested during continuous browsing)
        struct NotebookItem {
            uint64_t hash = 0;
            std::string text;
            std::string source_url;
            int step_idx = 0;
        };
        std::vector<NotebookItem> notebook; // capped at 30 unique items
        int notebook_no_new_streak = 0;
        std::chrono::steady_clock::time_point last_used;
    };
    std::mutex live_sess_mtx_;
    std::unordered_map<std::string, LiveTubeSession> live_sessions_;
    struct PreEncodedSlot {
        int pre_seq = -1;
        Dsv41DeltaFrameResult dfr;
        std::string vis_boxes_text;
        std::chrono::steady_clock::time_point created;
    };
    std::mutex pre_enc_mtx_;
    std::unordered_map<std::string, PreEncodedSlot> pre_encoded_frames_;
    std::unique_ptr<SeaWanderWsServer> sw_ws_;
    std::atomic<uint64_t> sw_frames_total_{0};
    std::atomic<uint64_t> sw_delta_frames_{0};
    std::atomic<uint64_t> sw_s2_escalations_{0};
    std::atomic<uint64_t> sw_pre_encodes_{0};

    // SH-5 Built-in Direct Server Control Plane (zero middleware/dsh blocking!)
    struct SwDirectTask {
        std::string task_id;
        std::string client_id;
        std::string goal;
        std::string target_app;
        bool guidance_only = false;
        int max_steps = 20;
        std::string status = "queued"; // queued | running | done | stopped | error
        std::string final_answer;
        nlohmann::json last_report = nlohmann::json::object();
        std::chrono::steady_clock::time_point updated;
    };
    struct SwRelayClient {
        std::string client_id;
        std::string platform;
        std::string screen;
        std::string active_task_id;
        std::chrono::steady_clock::time_point last_seen;
    };
    std::mutex sw_ctrl_mtx_;
    std::unordered_map<std::string, SwRelayClient> sw_relays_;
    std::deque<SwDirectTask> sw_tasks_;
    std::atomic<bool> sw_global_stop_{false};

    std::string handle_seawander_pre_encode(
        const std::string& conn_id,
        const nlohmann::json& hdr,
        const uint8_t* img_bytes,
        size_t img_len
    );
    std::string handle_seawander_video_ingest(
        const std::string& conn_id,
        const nlohmann::json& hdr,
        const uint8_t* img_bytes,
        size_t img_len
    );
    std::string handle_seawander_video_query(const nlohmann::json& body);
    std::string handle_seawander_video_state(const std::string& session_id);
    std::string handle_seawander_notebook_ingest(const nlohmann::json& body);
    std::string handle_seawander_notebook_state(const std::string& session_id);
    std::string handle_seawander_notebook_synthesize(const nlohmann::json& body);
    std::string handle_seawander_stream_frame(
        const std::string& conn_id,
        const nlohmann::json& hdr,
        const uint8_t* img_bytes,
        size_t img_len,
        const std::atomic<bool>& cancel_flag
    );
    void reset_seawander_session(const std::string& session_id);
};

} // namespace dsv41
} // namespace hf
