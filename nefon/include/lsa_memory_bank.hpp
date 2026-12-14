#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "json.hpp"
#include "lsa_auth.hpp"

namespace hf {

// ============================================================================
// Per-Scope Isolated PHOTON-LSA 3-Tier Memory Bank (Phase 1)
//
// Structural isolation guarantee (LinkedIn HLTM arXiv:2604.26197 + KVGov arXiv:2608.09225):
//   - Every scope (e.g. "private:alice", "private:bob", "shared:team") owns its own
//     independent directory on L3 NVMe, its own Ward Tree + Rank-2 Shape index in L2 RAM,
//     and its own BM25 inverted index.
//   - Keys/centroids/buckets are NEVER merged or clustered across scopes.
//   - Uses Qwen4's pure position-invariant NoPE 64d QSA indexer subspace (dims 64..127)
//     across retrieval layers L0..L5 (qsa_ord 0..5) -> 768 bytes per 4-token block!
// ============================================================================

struct LsaEpisodeRecord {
    std::string episode_id;
    std::string scope;
    std::string timestamp;
    std::string text;
    nlohmann::json metadata;
    int n_tokens = 0;
    int n_blks = 0;
    int64_t key_offset_blk = 0; // block offset inside this scope's keys_nope64_f16.bin
    bool tombstone = false;
    std::vector<std::string> block_texts;
};

struct LsaRecallHit {
    std::string episode_id;
    std::string scope;
    std::string timestamp;
    float score = 0.0f;       // Hybrid RRF combined score
    float lsa_score = 0.0f;   // Neural LSA Ward Tree + Shape ReLU score
    float bm25_score = 0.0f;  // Lexical UTF-8 BM25 score
    std::string snippet;      // Best-matching local window (~256 tokens)
    std::string text;         // Full episode text (optional when include_text=true)
    nlohmann::json metadata;
};

struct LsaIngestResult {
    std::string episode_id;
    std::string scope;
    int n_tokens = 0;
    int n_blks = 0;
    int total_scope_episodes = 0;
    int total_scope_buckets = 0;
    double index_ms = 0.0;
};

struct LsaScopeStats {
    std::string scope;
    int episodes_live = 0;
    int episodes_tombstoned = 0;
    int total_blocks = 0;
    int total_tokens = 0;
    int buckets_per_layer = 0;
    int tree_nodes_per_layer = 0;
    double index_kib_fp32 = 0.0;
};

// Sanitize a scope name (e.g. "private:alice" -> "private__alice") into a safe directory name.
std::string sanitize_scope_dir(const std::string& scope);

// Extract pure NoPE 64d keys for retrieval layers L0..L5 from full `[10, n_blks, 128]` FP16 QSA pool.
// Output layout: `[n_blks, 6, 64]` FP16 (block-major for append-only L3 writes!).
std::vector<uint16_t> pack_qsa_keys_nope64_l05(const uint16_t* full_k_10xBx128, int n_blks);

// Extract pure NoPE 64d queries for retrieval layers L0..L5 from full `[10, M, 4, 128]` FP16 QSA queries,
// selecting the last `num_tail_tokens` tokens (default 2: content word + '?' before assistant marker).
// Output layout: `[6, T_sel * 4, 64]` FP32.
std::vector<float> pack_qsa_queries_nope64_l05(
    const uint16_t* full_q_10xMx4x128,
    int M,
    int trim_end_tokens = 0,
    int num_tail_tokens = 2
);

class LsaMemoryBank {
public:
    static constexpr int NUM_RET_LAYERS   = 6;   // QSA layers L0..L5 (qsa_ord 0..5)
    static constexpr int NOPE_DIM         = 64;  // Pure NoPE dims 64..127
    static constexpr int BUCKET_SIZE      = 16;  // 16 QSA blocks = 64 tokens per Ward bucket
    static constexpr int BUCKET_CAP       = 32;  // Max QSA blocks per Ward bucket
    static constexpr int POOL_SIZE        = 4;   // 4 QSA blocks = 16 tokens per Ward pre-pool
    static constexpr int CLUSTER_BLK_SIZE = 256; // 256 QSA blocks = 1,024 tokens per macro-block
    static constexpr int NODE_BUCKET_SIZE = 4;   // Level-1 hierarchy branching factor
    static constexpr int SHAPE_RANK       = 2;   // Rank-2 LSA Shape variance sketch

    explicit LsaMemoryBank(const std::string& root_dir);
    ~LsaMemoryBank();

    LsaMemoryBank(const LsaMemoryBank&) = delete;
    LsaMemoryBank& operator=(const LsaMemoryBank&) = delete;

    // Ingest an episode into `scope` (caller must already enforce ACL when auth is enabled).
    // `keys_nope64_f16`: `[n_blks, 6, 64]` FP16 (produced by `pack_qsa_keys_nope64_l05`).
    LsaIngestResult ingest(
        const std::string& scope,
        const std::string& episode_id,
        const std::string& timestamp,
        const std::string& text,
        int n_tokens,
        int n_blks,
        const uint16_t* keys_nope64_f16,
        const std::vector<std::string>& block_texts,
        const nlohmann::json& metadata = nlohmann::json::object()
    );

    // Hybrid recall (LSA Ward Tree + Rank-2 Shape + UTF-8 BM25 RRF) strictly across `scopes`.
    // `query_nope64_f32`: `[6, n_q_vecs, 64]` FP32 (e.g. n_q_vecs = 2 * 4 = 8). If nullptr/empty,
    // falls back to BM25-only (useful for CPU-only/cloud callers without GPU query extraction).
    std::vector<LsaRecallHit> recall(
        const std::vector<std::string>& scopes,
        const std::string& query_text,
        const float* query_nope64_f32,
        int n_q_vecs,
        int top_k = 5,
        int lsa_top_buckets = 96,
        bool include_full_text = false,
        const std::string& mode = "hybrid" // "hybrid" | "lsa" | "bm25"
    ) const;

    // Direct GET-by-ID strictly filtered by allowed `scopes` (closes MemClaw GET-by-id bypass!).
    bool get_episode(
        const std::vector<std::string>& allowed_scopes,
        const std::string& episode_id,
        LsaEpisodeRecord& out_rec
    ) const;

    // Tombstone (soft-delete) an episode strictly inside `write_scope`.
    bool forget_episode(const std::string& write_scope, const std::string& episode_id);

    // Force exact global re-centering & Ward Tree rebuild for `write_scope` (useful after bulk import).
    bool compact_scope(const std::string& write_scope);

    // Permanently drop an ephemeral scope from L2 RAM and L3 NVMe (caller must enforce can_drop_scope!).
    bool drop_scope(const std::string& scope);

    // Stats strictly for `allowed_scopes`.
    std::vector<LsaScopeStats> stats(const std::vector<std::string>& allowed_scopes) const;

private:
    struct LayerWardTree {
        // Level-0 Ward buckets
        int num_buckets = 0;
        std::vector<float> centroids;     // [num_buckets, 64] unit-normalized
        std::vector<float> shape_vecs;    // [num_buckets, SHAPE_RANK, 64] principal residual dirs
        std::vector<float> shape_scales;  // [num_buckets, SHAPE_RANK] sqrt(eigenvalues)
        std::vector<int32_t> members;     // [num_buckets, BUCKET_CAP] global block idx or -1
        // Level-1 hierarchy nodes (groups of NODE_BUCKET_SIZE Level-0 buckets)
        int num_nodes = 0;
        std::vector<float> node_centroids; // [num_nodes, 64]
        std::vector<int32_t> node_children; // [num_nodes, NODE_BUCKET_SIZE]
        int closed_blks = 0;              // how many blocks are already clustered into Ward buckets
        int64_t built_with_mean_blks = 0; // total_blks when tree was last centered (exponential doubling rebuild)
    };

    struct ScopeState {
        std::string scope;
        std::filesystem::path dir;
        mutable std::shared_mutex mtx;

        std::vector<LsaEpisodeRecord> episodes;
        std::unordered_map<std::string, size_t> ep_index; // episode_id -> index in episodes
        std::vector<int32_t> blk_to_ep;                   // global blk idx -> episode index
        std::vector<int32_t> blk_to_local;                // global blk idx -> local blk idx in episode

        // L2 RAM resident pure NoPE 64d keys: [total_blks, 6, 64] FP16
        std::vector<uint16_t> keys_f16;
        // Incremental per-layer running sum for sink-killing centering: [6, 64] FP64
        double key_sum[NUM_RET_LAYERS][NOPE_DIM] = {};
        int64_t total_blks = 0;

        // Per-layer Ward Tree + Rank-2 Shape
        LayerWardTree trees[NUM_RET_LAYERS];

        // Per-scope UTF-8 BM25 inverted index
        std::unordered_map<std::string, std::vector<std::pair<int32_t, int32_t>>> postings; // term -> [(ep_idx, tf)]
        std::vector<int32_t> ep_doc_len;
        int64_t total_doc_len = 0;
        int live_ep_count = 0;
    };

    ScopeState* get_or_create_scope_locked(const std::string& scope);
    ScopeState* find_scope_locked(const std::string& scope) const;
    void load_existing_scopes();
    void load_scope_from_disk(ScopeState& st);
    static void index_episode_bm25(ScopeState& st, int32_t ep_idx);
    static void update_ward_trees(ScopeState& st, bool force_rebuild = false);
    static void cluster_macro_block_ward(
        const float* norm_keys_256x64,
        int base_blk,
        LayerWardTree& tree
    );
    static void rebuild_level1_hierarchy(LayerWardTree& tree);

    std::filesystem::path root_dir_;
    mutable std::shared_mutex bank_mtx_;
    std::unordered_map<std::string, std::unique_ptr<ScopeState>> scopes_;
};

} // namespace hf
