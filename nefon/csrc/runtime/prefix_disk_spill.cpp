#include "prefix_disk_spill.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>

namespace fs = std::filesystem;

namespace hf {

namespace {

std::string hex128(Hash128 h) {
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%016llx_%016llx",
                  static_cast<unsigned long long>(h.hi),
                  static_cast<unsigned long long>(h.lo));
    return std::string(buf);
}

bool write_all_fd(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < len) {
        ssize_t n = ::write(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

bool pread_all_fd(int fd, void* buf, size_t len, off_t off) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < len) {
        ssize_t n = ::pread(fd, p + done, len - done, off + static_cast<off_t>(done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

bool atomic_write_file(const std::string& final_path,
                       const void* hdr, size_t hdr_bytes,
                       const void* payload, size_t payload_bytes) {
    std::string tmp_path = final_path + ".tmp";
    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    bool ok = true;
    if (hdr && hdr_bytes > 0) ok = write_all_fd(fd, hdr, hdr_bytes);
    if (ok && payload && payload_bytes > 0) ok = write_all_fd(fd, payload, payload_bytes);
    if (::close(fd) != 0) ok = false;
    if (!ok) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    return true;
}

} // namespace

PrefixDiskSpill::~PrefixDiskSpill() {
    release();
}

std::string PrefixDiskSpill::kv_path(Hash128 h) const {
    return kv_dir_ + "/" + hex128(h) + ".kv";
}

std::string PrefixDiskSpill::state_path(Hash128 h) const {
    return st_dir_ + "/" + hex128(h) + ".st";
}

std::string PrefixDiskSpill::gdn_path(Hash128 root_h, int pos) const {
    return gdn_dir_ + "/" + hex128(root_h) + "_" + std::to_string(pos) + ".f16";
}

bool PrefixDiskSpill::init(const std::string& dir, size_t max_bytes,
                           size_t kv_payload_bytes, size_t state_payload_bytes,
                           uint32_t kv_layout_tag) {
    release();
    if (dir.empty() || max_bytes < (kv_payload_bytes + state_payload_bytes) * 2) {
        return false;
    }
    kv_layout_tag_ = kv_layout_tag & KV_LAYOUT_MASK;
    try {
        fs::create_directories(dir);
        kv_dir_  = dir + "/kv";
        st_dir_  = dir + "/st";
        gdn_dir_ = dir + "/gdn";
        fs::create_directories(kv_dir_);
        fs::create_directories(st_dir_);
        fs::create_directories(gdn_dir_);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[PrefixSpill] Failed to create dir %s: %s\n", dir.c_str(), e.what());
        return false;
    }

    dir_ = dir;
    max_bytes_ = max_bytes;
    kv_payload_bytes_ = kv_payload_bytes;
    state_payload_bytes_ = state_payload_bytes;
    stop_ = false;
    enabled_ = true;

    scan_existing();
    writer_ = std::thread(&PrefixDiskSpill::writer_loop, this);

    std::fprintf(stderr,
                 "[PrefixSpill] L3 NVMe spillover ready at %s (budget=%.1f GiB, loaded %zu KV + %zu state, %.2f GiB on disk)\n",
                 dir_.c_str(),
                 static_cast<double>(max_bytes_) / static_cast<double>(1ULL << 30),
                 kv_index_.size(), st_index_.size(),
                 static_cast<double>(total_bytes_.load()) / static_cast<double>(1ULL << 30));
    return true;
}

void PrefixDiskSpill::release() {
    if (!enabled_) return;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        stop_ = true;
    }
    cv_.notify_all();
    cv_space_.notify_all();
    if (writer_.joinable()) writer_.join();
    {
        std::lock_guard<std::mutex> lk(mtx_);
        pending_.clear();
        kv_index_.clear();
        st_index_.clear();
        gdn_files_.clear();
        total_bytes_.store(0);
    }
    enabled_ = false;
}

void PrefixDiskSpill::flush() {
    if (!enabled_) return;
    std::unique_lock<std::mutex> lk(mtx_);
    cv_done_.wait(lk, [&]() { return pending_.empty() && !writer_busy_; });
}

void PrefixDiskSpill::clear() {
    if (!enabled_) return;
    flush();
    std::lock_guard<std::mutex> lk(mtx_);
    for (const auto& kv : kv_index_) ::unlink(kv_path(kv.first).c_str());
    for (const auto& st : st_index_) ::unlink(state_path(st.first).c_str());
    for (const auto& gf : gdn_files_) ::unlink(gf.first.c_str());
    kv_index_.clear();
    st_index_.clear();
    gdn_files_.clear();
    total_bytes_.store(0);
}

void PrefixDiskSpill::scan_existing() {
    std::error_code ec;
    uint64_t bytes = 0;

    // Scan KV chunks
    for (const auto& ent : fs::directory_iterator(kv_dir_, ec)) {
        if (!ent.is_regular_file()) continue;
        const std::string p = ent.path().string();
        if (p.size() >= 4 && p.compare(p.size() - 4, 4, ".tmp") == 0) {
            ::unlink(p.c_str());
            continue;
        }
        int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) continue;
        DiskKvHeader hdr{};
        struct stat st{};
        bool ok = (::fstat(fd, &st) == 0) &&
                  pread_all_fd(fd, &hdr, sizeof(hdr), 0) &&
                  hdr.magic == KV_MAGIC &&
                  hdr.version == FORMAT_VER &&
                  hdr.payload_bytes == kv_payload_bytes_ &&
                  static_cast<uint64_t>(st.st_size) == sizeof(hdr) + kv_payload_bytes_;
        ::close(fd);
        if (!ok) {
            ::unlink(p.c_str());
            continue;
        }
        const uint32_t file_layout = (hdr.flags >> KV_LAYOUT_SHIFT) & KV_LAYOUT_MASK;
        if (file_layout != kv_layout_tag_) {
            // Written under a different --kv-cache mode; skip without indexing so we never
            // unpack mismatched KV bytes (and keep the file intact if the user switches back).
            continue;
        }
        Hash128 h{hdr.hash_hi, hdr.hash_lo};
        KvDiskMeta m{};
        m.parent_hash = Hash128{hdr.parent_hi, hdr.parent_lo};
        m.prefix_tokens = hdr.prefix_tokens;
        std::memcpy(m.exact_mask, hdr.exact_mask, sizeof(m.exact_mask));
        m.has_exact_mask = (hdr.flags & 1u) != 0;
        m.last_epoch = ++epoch_;
        m.file_bytes = static_cast<uint64_t>(st.st_size);
        kv_index_[h] = m;
        bytes += m.file_bytes;
    }

    // Scan State files
    for (const auto& ent : fs::directory_iterator(st_dir_, ec)) {
        if (!ent.is_regular_file()) continue;
        const std::string p = ent.path().string();
        if (p.size() >= 4 && p.compare(p.size() - 4, 4, ".tmp") == 0) {
            ::unlink(p.c_str());
            continue;
        }
        int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) continue;
        DiskStateHeader hdr{};
        struct stat st{};
        bool ok = (::fstat(fd, &st) == 0) &&
                  pread_all_fd(fd, &hdr, sizeof(hdr), 0) &&
                  hdr.magic == STATE_MAGIC &&
                  hdr.version == FORMAT_VER &&
                  hdr.payload_bytes == state_payload_bytes_ &&
                  static_cast<uint64_t>(st.st_size) == sizeof(hdr) + state_payload_bytes_;
        ::close(fd);
        if (!ok) {
            ::unlink(p.c_str());
            continue;
        }
        const uint32_t file_layout = (hdr.flags >> KV_LAYOUT_SHIFT) & KV_LAYOUT_MASK;
        if (file_layout != kv_layout_tag_) {
            // Written under a different --kv-cache mode; skip without indexing so we never
            // unpack mismatched KV bytes (and keep the file intact if the user switches back).
            continue;
        }
        Hash128 h{hdr.hash_hi, hdr.hash_lo};
        StateDiskMeta m{};
        m.parent_hash = Hash128{hdr.parent_hi, hdr.parent_lo};
        m.prefix_tokens = hdr.prefix_tokens;
        m.comp_start = hdr.comp_start;
        m.comp_end = hdr.comp_end;
        m.n_tiles = std::clamp(hdr.n_tiles, 0, MAX_HDR_TILES);
        std::memcpy(m.tiles, hdr.tiles, static_cast<size_t>(m.n_tiles) * sizeof(int));
        m.ple_last_ids[0] = hdr.ple_last_ids[0];
        m.ple_last_ids[1] = hdr.ple_last_ids[1];
        m.kv_has_exact_mask = (hdr.flags & 1u) != 0;
        m.last_epoch = ++epoch_;
        m.file_bytes = static_cast<uint64_t>(st.st_size);
        st_index_[h] = m;
        bytes += m.file_bytes;
    }

    // Prune stale pre-restart GDN checkpoints: engine bucket metadata starts empty on boot,
    // so orphaned .f16 files would otherwise permanently eat into the L3 KV/state disk budget.
    for (const auto& ent : fs::directory_iterator(gdn_dir_, ec)) {
        if (!ent.is_regular_file()) continue;
        ::unlink(ent.path().c_str());
    }

    total_bytes_.store(bytes);
    enforce_disk_budget_locked();
}

void PrefixDiskSpill::enqueue_kv(Hash128 hash, const KvDiskMeta& meta,
                                 const void* payload, size_t payload_bytes) {
    if (!enabled_ || !payload || payload_bytes != kv_payload_bytes_) return;
    std::unique_lock<std::mutex> lk(mtx_);
    // Update queued duplicate if not currently being written by writer_loop (index 0 when writer_busy_)
    const size_t start_idx = writer_busy_ ? 1 : 0;
    for (size_t i = start_idx; i < pending_.size(); ++i) {
        auto& pw = pending_[i];
        if (!pw.is_state && pw.hash == hash) {
            pw.kv_meta = meta;
            std::memcpy(pw.payload.data(), payload, payload_bytes);
            return;
        }
    }
    // Backpressure instead of dropping chunks during a burst eviction (e.g. 100 chunks from a 200K user),
    // so an evicted chain never loses a middle link while keeping staging RAM bounded to MAX_PENDING_WRITES.
    cv_space_.wait(lk, [&]() { return stop_ || pending_.size() < MAX_PENDING_WRITES; });
    if (stop_) return;
    PendingWrite pw;
    pw.is_state = false;
    pw.hash = hash;
    pw.kv_meta = meta;
    pw.kv_meta.last_epoch = ++epoch_;
    pw.kv_meta.file_bytes = sizeof(DiskKvHeader) + payload_bytes;
    pw.payload.resize(payload_bytes);
    std::memcpy(pw.payload.data(), payload, payload_bytes);
    pending_.push_back(std::move(pw));
    cv_.notify_one();
}

void PrefixDiskSpill::enqueue_state(Hash128 hash, const StateDiskMeta& meta,
                                    const void* payload, size_t payload_bytes) {
    if (!enabled_ || !payload || payload_bytes != state_payload_bytes_) return;
    std::unique_lock<std::mutex> lk(mtx_);
    const size_t start_idx = writer_busy_ ? 1 : 0;
    for (size_t i = start_idx; i < pending_.size(); ++i) {
        auto& pw = pending_[i];
        if (pw.is_state && pw.hash == hash) {
            pw.st_meta = meta;
            std::memcpy(pw.payload.data(), payload, payload_bytes);
            return;
        }
    }
    cv_space_.wait(lk, [&]() { return stop_ || pending_.size() < MAX_PENDING_WRITES; });
    if (stop_) return;
    PendingWrite pw;
    pw.is_state = true;
    pw.hash = hash;
    pw.st_meta = meta;
    pw.st_meta.last_epoch = ++epoch_;
    pw.st_meta.file_bytes = sizeof(DiskStateHeader) + payload_bytes;
    pw.payload.resize(payload_bytes);
    std::memcpy(pw.payload.data(), payload, payload_bytes);
    pending_.push_back(std::move(pw));
    cv_.notify_one();
}

void PrefixDiskSpill::writer_loop() {
    while (true) {
        const PendingWrite* pw_ptr = nullptr;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_.wait(lk, [&]() { return stop_ || !pending_.empty(); });
            if (stop_ && pending_.empty()) return;
            pw_ptr = &pending_.front();
            writer_busy_ = true;
        }
        // std::deque::push_back does not invalidate references to existing elements,
        // and only writer_loop calls pop_front(), so *pw_ptr stays alive and visible
        // to concurrent has_kv/read_kv lookups until write_one finishes and indexes it.
        write_one(*pw_ptr);
        {
            std::lock_guard<std::mutex> lk(mtx_);
            pending_.pop_front();
            writer_busy_ = false;
            cv_space_.notify_all();
            if (pending_.empty()) cv_done_.notify_all();
        }
    }
}

void PrefixDiskSpill::write_one(const PendingWrite& pw) {
    if (!pw.is_state) {
        DiskKvHeader hdr{};
        hdr.magic = KV_MAGIC;
        hdr.version = FORMAT_VER;
        hdr.hash_hi = pw.hash.hi;
        hdr.hash_lo = pw.hash.lo;
        hdr.parent_hi = pw.kv_meta.parent_hash.hi;
        hdr.parent_lo = pw.kv_meta.parent_hash.lo;
        hdr.prefix_tokens = pw.kv_meta.prefix_tokens;
        hdr.flags = (pw.kv_meta.has_exact_mask ? 1u : 0u) | (kv_layout_tag_ << KV_LAYOUT_SHIFT);
        std::memcpy(hdr.exact_mask, pw.kv_meta.exact_mask, sizeof(hdr.exact_mask));
        hdr.payload_bytes = pw.payload.size();

        if (atomic_write_file(kv_path(pw.hash), &hdr, sizeof(hdr), pw.payload.data(), pw.payload.size())) {
            std::lock_guard<std::mutex> lk(mtx_);
            auto it = kv_index_.find(pw.hash);
            uint64_t new_sz = sizeof(hdr) + pw.payload.size();
            if (it == kv_index_.end()) {
                total_bytes_.fetch_add(new_sz, std::memory_order_relaxed);
            }
            KvDiskMeta m = pw.kv_meta;
            m.file_bytes = new_sz;
            m.last_epoch = ++epoch_;
            kv_index_[pw.hash] = m;
            l3_spills_.fetch_add(1, std::memory_order_relaxed);
            enforce_disk_budget_locked();
        }
    } else {
        DiskStateHeader hdr{};
        hdr.magic = STATE_MAGIC;
        hdr.version = FORMAT_VER;
        hdr.hash_hi = pw.hash.hi;
        hdr.hash_lo = pw.hash.lo;
        hdr.parent_hi = pw.st_meta.parent_hash.hi;
        hdr.parent_lo = pw.st_meta.parent_hash.lo;
        hdr.prefix_tokens = pw.st_meta.prefix_tokens;
        hdr.comp_start = pw.st_meta.comp_start;
        hdr.comp_end = pw.st_meta.comp_end;
        hdr.n_tiles = std::clamp(pw.st_meta.n_tiles, 0, MAX_HDR_TILES);
        hdr.flags = (pw.st_meta.kv_has_exact_mask ? 1u : 0u) | (kv_layout_tag_ << KV_LAYOUT_SHIFT);
        hdr.ple_last_ids[0] = pw.st_meta.ple_last_ids[0];
        hdr.ple_last_ids[1] = pw.st_meta.ple_last_ids[1];
        hdr.payload_bytes = pw.payload.size();
        std::memcpy(hdr.tiles, pw.st_meta.tiles, static_cast<size_t>(hdr.n_tiles) * sizeof(int));

        if (atomic_write_file(state_path(pw.hash), &hdr, sizeof(hdr), pw.payload.data(), pw.payload.size())) {
            std::lock_guard<std::mutex> lk(mtx_);
            auto it = st_index_.find(pw.hash);
            uint64_t new_sz = sizeof(hdr) + pw.payload.size();
            if (it == st_index_.end()) {
                total_bytes_.fetch_add(new_sz, std::memory_order_relaxed);
            }
            StateDiskMeta m = pw.st_meta;
            m.file_bytes = new_sz;
            m.last_epoch = ++epoch_;
            st_index_[pw.hash] = m;
            l3_spills_.fetch_add(1, std::memory_order_relaxed);
            enforce_disk_budget_locked();
        }
    }
}

void PrefixDiskSpill::enforce_disk_budget_locked() {
    while (total_bytes_.load(std::memory_order_relaxed) > max_bytes_) {
        // Evict oldest LRU entry across KV and State files
        bool found_st = false;
        Hash128 best_h{};
        uint64_t best_ep = UINT64_MAX;
        for (const auto& kv : kv_index_) {
            if (kv.second.last_epoch < best_ep) {
                best_ep = kv.second.last_epoch;
                best_h = kv.first;
                found_st = false;
            }
        }
        for (const auto& st : st_index_) {
            if (st.second.last_epoch < best_ep) {
                best_ep = st.second.last_epoch;
                best_h = st.first;
                found_st = true;
            }
        }
        if (best_ep == UINT64_MAX) break;
        if (found_st) {
            auto it = st_index_.find(best_h);
            uint64_t sz = it->second.file_bytes;
            ::unlink(state_path(best_h).c_str());
            st_index_.erase(it);
            uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
            total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
        } else {
            auto it = kv_index_.find(best_h);
            uint64_t sz = it->second.file_bytes;
            ::unlink(kv_path(best_h).c_str());
            kv_index_.erase(it);
            uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
            total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
        }
    }
}

bool PrefixDiskSpill::has_kv(Hash128 hash, KvDiskMeta* out_meta) const {
    if (!enabled_) return false;
    std::lock_guard<std::mutex> lk(mtx_);
    for (const auto& pw : pending_) {
        if (!pw.is_state && pw.hash == hash) {
            if (out_meta) *out_meta = pw.kv_meta;
            return true;
        }
    }
    auto it = kv_index_.find(hash);
    if (it == kv_index_.end()) return false;
    if (out_meta) *out_meta = it->second;
    return true;
}

bool PrefixDiskSpill::has_state(Hash128 hash, StateDiskMeta* out_meta) const {
    if (!enabled_) return false;
    std::lock_guard<std::mutex> lk(mtx_);
    for (const auto& pw : pending_) {
        if (pw.is_state && pw.hash == hash) {
            if (out_meta) *out_meta = pw.st_meta;
            return true;
        }
    }
    auto it = st_index_.find(hash);
    if (it == st_index_.end()) return false;
    if (out_meta) *out_meta = it->second;
    return true;
}

bool PrefixDiskSpill::read_kv(Hash128 hash, void* dst_payload, size_t payload_bytes, KvDiskMeta* out_meta) {
    if (!enabled_ || !dst_payload || payload_bytes != kv_payload_bytes_) return false;
    KvDiskMeta meta{};
    {
        std::lock_guard<std::mutex> lk(mtx_);
        for (const auto& pw : pending_) {
            if (!pw.is_state && pw.hash == hash) {
                std::memcpy(dst_payload, pw.payload.data(), payload_bytes);
                if (out_meta) *out_meta = pw.kv_meta;
                l3_kv_hits_.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
        }
        auto it = kv_index_.find(hash);
        if (it == kv_index_.end()) return false;
        it->second.last_epoch = ++epoch_;
        meta = it->second;
    }

    int fd = ::open(kv_path(hash).c_str(), O_RDONLY);
    if (fd < 0) return false;
    DiskKvHeader hdr{};
    bool ok = pread_all_fd(fd, &hdr, sizeof(hdr), 0) &&
              hdr.magic == KV_MAGIC &&
              hdr.version == FORMAT_VER &&
              hdr.payload_bytes == payload_bytes &&
              (((hdr.flags >> KV_LAYOUT_SHIFT) & KV_LAYOUT_MASK) == kv_layout_tag_) &&
              pread_all_fd(fd, dst_payload, payload_bytes, static_cast<off_t>(sizeof(DiskKvHeader)));
    ::close(fd);
    if (!ok) return false;
    if (out_meta) *out_meta = meta;
    l3_kv_hits_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool PrefixDiskSpill::read_state(Hash128 hash, void* dst_payload, size_t payload_bytes, StateDiskMeta* out_meta) {
    if (!enabled_ || !dst_payload || payload_bytes != state_payload_bytes_) return false;
    StateDiskMeta meta{};
    {
        std::lock_guard<std::mutex> lk(mtx_);
        for (const auto& pw : pending_) {
            if (pw.is_state && pw.hash == hash) {
                std::memcpy(dst_payload, pw.payload.data(), payload_bytes);
                if (out_meta) *out_meta = pw.st_meta;
                l3_state_hits_.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
        }
        auto it = st_index_.find(hash);
        if (it == st_index_.end()) return false;
        it->second.last_epoch = ++epoch_;
        meta = it->second;
    }

    int fd = ::open(state_path(hash).c_str(), O_RDONLY);
    if (fd < 0) return false;
    bool ok = pread_all_fd(fd, dst_payload, payload_bytes, static_cast<off_t>(sizeof(DiskStateHeader)));
    ::close(fd);
    if (!ok) return false;
    if (out_meta) *out_meta = meta;
    l3_state_hits_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool PrefixDiskSpill::write_gdn_ckpt(Hash128 root_hash, int pos, const void* f16_data, size_t bytes) {
    if (!enabled_ || !f16_data || bytes == 0) return false;
    const std::string p = gdn_path(root_hash, pos);
    if (!atomic_write_file(p, nullptr, 0, f16_data, bytes)) return false;
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = gdn_files_.find(p);
    if (it == gdn_files_.end()) {
        gdn_files_[p] = bytes;
        total_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        enforce_disk_budget_locked();
    }
    return true;
}

bool PrefixDiskSpill::read_gdn_ckpt(Hash128 root_hash, int pos, void* dst_f16, size_t bytes) {
    if (!enabled_ || !dst_f16 || bytes == 0) return false;
    const std::string p = gdn_path(root_hash, pos);
    int fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) return false;
    bool ok = pread_all_fd(fd, dst_f16, bytes, 0);
    ::close(fd);
    return ok;
}

void PrefixDiskSpill::prune_gdn_ckpts_for_prefix(Hash128 root_hash) {
    if (!enabled_) return;
    const std::string prefix = gdn_dir_ + "/" + hex128(root_hash) + "_";
    std::lock_guard<std::mutex> lk(mtx_);
    for (auto it = gdn_files_.begin(); it != gdn_files_.end(); ) {
        if (it->first.compare(0, prefix.size(), prefix) == 0) {
            ::unlink(it->first.c_str());
            uint64_t sz = it->second;
            uint64_t cur = total_bytes_.load(std::memory_order_relaxed);
            total_bytes_.store(cur > sz ? cur - sz : 0, std::memory_order_relaxed);
            it = gdn_files_.erase(it);
        } else {
            ++it;
        }
    }
}

size_t PrefixDiskSpill::num_kv_entries() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return kv_index_.size();
}

size_t PrefixDiskSpill::num_state_entries() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return st_index_.size();
}

} // namespace hf
