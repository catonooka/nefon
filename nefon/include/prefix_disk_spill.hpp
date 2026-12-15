#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "prefix_hash.hpp"

namespace hf {

// L3 Cold Disk Spillover for PrefixRingCache (NVMe + OS Page Cache).
//
// Evicted protected KV chunks (22.5 MiB) and recurrent states (61.56 MiB) are written
// asynchronously by a single background thread using temp-file + atomic rename.
// On startup, init() scans existing files' headers to rebuild the in-memory index so
// cached multi-user sessions survive server restarts.
// Also stores per-prefix PHOTON-DSA FP16 GDN checkpoints on disk so 200K+ contexts do
// not bloat host heap RAM.
class PrefixDiskSpill {
public:
    static constexpr uint32_t KV_MAGIC      = 0x4E464B56u; // "NFKV"
    static constexpr uint32_t STATE_MAGIC   = 0x4E465354u; // "NFST"
    static constexpr uint32_t FORMAT_VER    = 1u;
    static constexpr uint32_t KV_LAYOUT_SHIFT = 1u;
    static constexpr uint32_t KV_LAYOUT_MASK  = 0x7u; // bits [3:1] of DiskKvHeader::flags (0=int8, 1=kvarn-k4v2, 2=kvarn-k4v4)
    static constexpr int      MAX_HDR_TILES = 256;

    struct KvDiskMeta {
        Hash128  parent_hash{};
        int      prefix_tokens = 0;
        uint64_t exact_mask[8] = {
            ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL, ~0ULL
        };
        uint64_t last_epoch = 0;
        uint64_t file_bytes = 0;
        bool     has_exact_mask = false;
    };

    struct StateDiskMeta {
        Hash128  parent_hash{};
        int      prefix_tokens = 0;
        int      comp_start = 0;
        int      comp_end = 0;
        int      n_tiles = 0;
        int      tiles[MAX_HDR_TILES] = {};
        int64_t  ple_last_ids[2] = {248044, 248044};
        bool     kv_has_exact_mask = false;
        uint64_t last_epoch = 0;
        uint64_t file_bytes = 0;
    };

    PrefixDiskSpill() = default;
    ~PrefixDiskSpill();

    PrefixDiskSpill(const PrefixDiskSpill&) = delete;
    PrefixDiskSpill& operator=(const PrefixDiskSpill&) = delete;

    // Initialize L3 directory and scan existing headers. Returns true if enabled.
    // `kv_layout_tag` identifies the KV byte layout (0=int8, 1=kvarn-k4v2, 2=kvarn-k4v4) so
    // files written under a different --kv-cache mode are never loaded into an incompatible layout.
    bool init(const std::string& dir, size_t max_bytes, size_t kv_payload_bytes, size_t state_payload_bytes,
              uint32_t kv_layout_tag = 0);
    void release();
    void flush();
    void clear();

    bool enabled() const { return enabled_; }
    const std::string& dir() const { return dir_; }

    // Non-blocking async spill of a KV chunk or recurrent state from L2 pinned RAM.
    void enqueue_kv(Hash128 hash, const KvDiskMeta& meta, const void* payload, size_t payload_bytes);
    void enqueue_state(Hash128 hash, const StateDiskMeta& meta, const void* payload, size_t payload_bytes);

    // Index queries (metadata only, no disk I/O).
    bool has_kv(Hash128 hash, KvDiskMeta* out_meta = nullptr) const;
    bool has_state(Hash128 hash, StateDiskMeta* out_meta = nullptr) const;

    // Synchronous read directly into a pinned L2 slot buffer (checks pending queue first).
    bool read_kv(Hash128 hash, void* dst_payload, size_t payload_bytes, KvDiskMeta* out_meta = nullptr);
    bool read_state(Hash128 hash, void* dst_payload, size_t payload_bytes, StateDiskMeta* out_meta = nullptr);

    // Per-prefix PHOTON-DSA FP16 GDN checkpoints on L3 disk (keeps 200K+ heap usage ~0).
    bool write_gdn_ckpt(Hash128 root_hash, int pos, const void* f16_data, size_t bytes);
    bool read_gdn_ckpt(Hash128 root_hash, int pos, void* dst_f16, size_t bytes);
    void prune_gdn_ckpts_for_prefix(Hash128 root_hash);

    // Telemetry
    size_t num_kv_entries() const;
    size_t num_state_entries() const;
    uint64_t total_bytes() const { return total_bytes_.load(std::memory_order_relaxed); }
    uint64_t l3_kv_hits() const { return l3_kv_hits_.load(std::memory_order_relaxed); }
    uint64_t l3_state_hits() const { return l3_state_hits_.load(std::memory_order_relaxed); }
    uint64_t l3_spills() const { return l3_spills_.load(std::memory_order_relaxed); }

private:
    struct DiskKvHeader {
        uint32_t magic;
        uint32_t version;
        uint64_t hash_hi;
        uint64_t hash_lo;
        uint64_t parent_hi;
        uint64_t parent_lo;
        int32_t  prefix_tokens;
        uint32_t flags;
        uint64_t exact_mask[8];
        uint64_t payload_bytes;
    };

    struct DiskStateHeader {
        uint32_t magic;
        uint32_t version;
        uint64_t hash_hi;
        uint64_t hash_lo;
        uint64_t parent_hi;
        uint64_t parent_lo;
        int32_t  prefix_tokens;
        int32_t  comp_start;
        int32_t  comp_end;
        int32_t  n_tiles;
        uint32_t flags;
        uint32_t reserved;
        int64_t  ple_last_ids[2];
        uint64_t payload_bytes;
        int32_t  tiles[MAX_HDR_TILES];
    };

    struct PendingWrite {
        bool is_state = false;
        Hash128 hash{};
        KvDiskMeta kv_meta{};
        StateDiskMeta st_meta{};
        std::vector<uint8_t> payload;
    };

    std::string kv_path(Hash128 h) const;
    std::string state_path(Hash128 h) const;
    std::string gdn_path(Hash128 root_h, int pos) const;
    void writer_loop();
    void write_one(const PendingWrite& pw);
    void enforce_disk_budget_locked();
    void scan_existing();

    bool enabled_ = false;
    std::string dir_;
    std::string kv_dir_;
    std::string st_dir_;
    std::string gdn_dir_;
    size_t max_bytes_ = 0;
    uint32_t kv_layout_tag_ = 0;
    size_t kv_payload_bytes_ = 0;
    size_t state_payload_bytes_ = 0;

    mutable std::mutex mtx_;
    std::condition_variable cv_;
    std::condition_variable cv_done_;
    std::condition_variable cv_space_;
    bool stop_ = false;
    bool writer_busy_ = false;
    std::thread writer_;

    static constexpr size_t MAX_PENDING_WRITES = 6;
    std::deque<PendingWrite> pending_;

    std::unordered_map<Hash128, KvDiskMeta, Hash128Hasher> kv_index_;
    std::unordered_map<Hash128, StateDiskMeta, Hash128Hasher> st_index_;
    std::unordered_map<std::string, uint64_t> gdn_files_; // path -> size

    uint64_t epoch_ = 0;
    std::atomic<uint64_t> total_bytes_{0};
    std::atomic<uint64_t> l3_kv_hits_{0};
    std::atomic<uint64_t> l3_state_hits_{0};
    std::atomic<uint64_t> l3_spills_{0};
};

} // namespace hf
