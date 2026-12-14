#include "lsa_memory_bank.hpp"
#include "lsa_rope_utils.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>

namespace hf {
namespace fs = std::filesystem;

namespace {

inline float dot64(const float* a, const float* b) noexcept {
    float s = 0.0f;
    for (int d = 0; d < 64; ++d) s += a[d] * b[d];
    return s;
}

inline void normalize64(float* v) noexcept {
    float n2 = dot64(v, v);
    if (n2 > 1e-12f) {
        float inv = 1.0f / std::sqrt(n2);
        for (int d = 0; d < 64; ++d) v[d] *= inv;
    }
}

// Lightweight UTF-8 tokenizer with ASCII + Cyrillic (RU/UA) lowercasing for BM25.
const std::unordered_set<std::string>& bm25_stopwords() {
    static const std::unordered_set<std::string> kStop = {
        "what","did","the","my","is","in","on","at","to","of","a","an","for","from",
        "was","were","when","where","how","long","name","before","with","it","do","does",
        "and","or","but","not","this","that","are","be","have","has","had","you","your",
        "me","we","they","he","she","user","assistant","episode","query",
        "как","что","где","когда","это","для","или","при","его","она","они","был","была"
    };
    return kStop;
}

std::vector<std::string> tokenize_utf8_bm25(std::string_view text) {
    std::vector<std::string> out;
    std::string cur;
    cur.reserve(32);
    const auto& stop = bm25_stopwords();

    auto flush = [&]() {
        if (cur.size() >= 2 && stop.find(cur) == stop.end()) {
            out.push_back(cur);
        }
        cur.clear();
    };

    size_t i = 0;
    while (i < text.size()) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        if (c < 0x80u) {
            if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
                cur.push_back(static_cast<char>(c));
            } else if (c >= 'A' && c <= 'Z') {
                cur.push_back(static_cast<char>(c - 'A' + 'a'));
            } else {
                flush();
            }
            ++i;
        } else if ((c == 0xD0u || c == 0xD1u) && i + 1 < text.size()) {
            // 2-byte UTF-8 Cyrillic (U+0400..U+04FF)
            unsigned char c2 = static_cast<unsigned char>(text[i + 1]);
            uint32_t cp = ((static_cast<uint32_t>(c & 0x1Fu)) << 6) | (c2 & 0x3Fu);
            // Lowercase А-Я (0x0410..0x042F -> 0x0430..0x044F), Ё (0x0401 -> 0x0451),
            // Ukrainian Є/І/Ї (0x0404/0x0406/0x0407 -> +0x50)
            if (cp >= 0x0410u && cp <= 0x042Fu) cp += 0x20u;
            else if (cp >= 0x0401u && cp <= 0x040Fu) cp += 0x50u;
            if ((cp >= 0x0430u && cp <= 0x045Fu) || cp == 0x0491u || cp == 0x0490u) {
                if (cp == 0x0490u) cp = 0x0491u;
                cur.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                cur.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            } else {
                flush();
            }
            i += 2;
        } else {
            // Skip other multi-byte UTF-8 punctuation/emoji cleanly
            size_t step = 1;
            if ((c & 0xE0u) == 0xC0u) step = 2;
            else if ((c & 0xF0u) == 0xE0u) step = 3;
            else if ((c & 0xF8u) == 0xF0u) step = 4;
            flush();
            i += std::min(step, text.size() - i);
        }
    }
    flush();
    return out;
}

// Compute Rank-2 LSA Shape (top-2 residual principal directions + sqrt(eigenvalue) scales)
// via fast deflated power iteration on centered member residuals.
void compute_bucket_shape_rank2(
    const float* norm_keys_256x64,
    const int32_t* local_members,
    int count,
    const float* centroid_64,
    float* out_vecs_2x64,
    float* out_scales_2
) {
    std::memset(out_vecs_2x64, 0, 2 * 64 * sizeof(float));
    out_scales_2[0] = 0.0f;
    out_scales_2[1] = 0.0f;
    if (count < 2) return;

    // Centered residuals R[count, 64]
    std::vector<float> res(static_cast<size_t>(count) * 64);
    for (int i = 0; i < count; ++i) {
        const float* k = norm_keys_256x64 + static_cast<size_t>(local_members[i]) * 64;
        float* r = res.data() + static_cast<size_t>(i) * 64;
        for (int d = 0; d < 64; ++d) r[d] = k[d] - centroid_64[d];
    }

    const float inv_n = 1.0f / static_cast<float>(count);
    for (int rank = 0; rank < 2; ++rank) {
        float v[64];
        // Deterministic non-zero init from max-norm residual row
        int best_i = 0;
        float best_n2 = -1.0f;
        for (int i = 0; i < count; ++i) {
            float n2 = dot64(res.data() + static_cast<size_t>(i) * 64,
                             res.data() + static_cast<size_t>(i) * 64);
            if (n2 > best_n2) { best_n2 = n2; best_i = i; }
        }
        if (best_n2 <= 1e-10f) break;
        std::memcpy(v, res.data() + static_cast<size_t>(best_i) * 64, 64 * sizeof(float));
        normalize64(v);

        float eig = 0.0f;
        for (int it = 0; it < 6; ++it) {
            float w[64] = {};
            for (int i = 0; i < count; ++i) {
                const float* r = res.data() + static_cast<size_t>(i) * 64;
                const float proj = dot64(r, v);
                for (int d = 0; d < 64; ++d) w[d] += proj * r[d];
            }
            for (int d = 0; d < 64; ++d) w[d] *= inv_n;
            eig = std::sqrt(dot64(w, w));
            if (eig <= 1e-10f) break;
            const float inv = 1.0f / eig;
            for (int d = 0; d < 64; ++d) v[d] = w[d] * inv;
        }
        if (eig <= 1e-10f) break;

        std::memcpy(out_vecs_2x64 + rank * 64, v, 64 * sizeof(float));
        out_scales_2[rank] = std::sqrt(eig);

        // Deflate residuals along v for next rank
        if (rank == 0) {
            for (int i = 0; i < count; ++i) {
                float* r = res.data() + static_cast<size_t>(i) * 64;
                const float proj = dot64(r, v);
                for (int d = 0; d < 64; ++d) r[d] -= proj * v[d];
            }
        }
    }
}

} // namespace

std::string sanitize_scope_dir(const std::string& scope) {
    if (scope.empty()) throw std::invalid_argument("scope cannot be empty");
    std::string out;
    out.reserve(scope.size() + 4);
    for (unsigned char c : scope) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '_' || c == '-') {
            out.push_back(static_cast<char>(c));
        } else if (c == ':') {
            out.append("__");
        } else {
            out.push_back('_');
        }
    }
    if (out.empty() || out == "." || out == "..") {
        throw std::invalid_argument("invalid scope name: " + scope);
    }
    return out;
}

std::vector<uint16_t> pack_qsa_keys_nope64_l05(const uint16_t* full_k_10xBx128, int n_blks) {
    constexpr int L = LsaMemoryBank::NUM_RET_LAYERS; // 6
    constexpr int D = LsaMemoryBank::NOPE_DIM;       // 64
    std::vector<uint16_t> out(static_cast<size_t>(n_blks) * L * D);
    for (int b = 0; b < n_blks; ++b) {
        for (int l = 0; l < L; ++l) {
            const uint16_t* src = full_k_10xBx128 + (static_cast<size_t>(l) * n_blks + b) * 128 + 64;
            uint16_t* dst = out.data() + (static_cast<size_t>(b) * L + l) * D;
            std::memcpy(dst, src, D * sizeof(uint16_t));
        }
    }
    return out;
}

std::vector<float> pack_qsa_queries_nope64_l05(
    const uint16_t* full_q_10xMx4x128,
    int M,
    int trim_end_tokens,
    int num_tail_tokens
) {
    constexpr int L = LsaMemoryBank::NUM_RET_LAYERS; // 6
    constexpr int D = LsaMemoryBank::NOPE_DIM;       // 64
    if (M <= 0) return {};
    const int end_tok = std::max(1, M - std::max(0, trim_end_tokens));
    const int start_tok = std::max(0, end_tok - std::max(1, num_tail_tokens));
    const int t_cnt = end_tok - start_tok;
    const int n_vecs = t_cnt * 4;
    std::vector<float> out(static_cast<size_t>(L) * n_vecs * D);

    for (int l = 0; l < L; ++l) {
        const size_t layer_base = static_cast<size_t>(l) * M * 4 * 128;
        for (int ti = 0; ti < t_cnt; ++ti) {
            const int tok = start_tok + ti;
            for (int h = 0; h < 4; ++h) {
                const uint16_t* src = full_q_10xMx4x128 + layer_base + (static_cast<size_t>(tok) * 4 + h) * 128 + 64;
                float* dst = out.data() + (static_cast<size_t>(l) * n_vecs + ti * 4 + h) * D;
                for (int d = 0; d < D; ++d) {
                    dst[d] = lsa_f16_to_f32(src[d]);
                }
            }
        }
    }
    return out;
}

LsaMemoryBank::LsaMemoryBank(const std::string& root_dir)
    : root_dir_(root_dir) {
    fs::create_directories(root_dir_);
    load_existing_scopes();
}

LsaMemoryBank::~LsaMemoryBank() = default;

void LsaMemoryBank::load_existing_scopes() {
    std::unique_lock lk(bank_mtx_);
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(root_dir_, ec)) {
        if (!entry.is_directory()) continue;
        const fs::path meta_path = entry.path() / "scope.json";
        if (!fs::exists(meta_path)) continue;
        std::ifstream fm(meta_path);
        if (!fm) continue;
        nlohmann::json mj = nlohmann::json::parse(fm);
        const std::string scope = mj.at("scope").get<std::string>();
        auto st = std::make_unique<ScopeState>();
        st->scope = scope;
        st->dir   = entry.path();
        load_scope_from_disk(*st);
        scopes_[scope] = std::move(st);
    }
}

void LsaMemoryBank::load_scope_from_disk(ScopeState& st) {
    // 1. Load tombstones
    std::unordered_set<std::string> tombs;
    const fs::path tomb_path = st.dir / "tombstones.jsonl";
    if (fs::exists(tomb_path)) {
        std::ifstream ft(tomb_path);
        std::string line;
        while (std::getline(ft, line)) {
            if (line.empty()) continue;
            nlohmann::json j = nlohmann::json::parse(line);
            tombs.insert(j.at("episode_id").get<std::string>());
        }
    }

    // 2. Load keys_nope64_f16.bin
    const fs::path key_path = st.dir / "keys_nope64_f16.bin";
    if (fs::exists(key_path)) {
        const size_t bytes = fs::file_size(key_path);
        st.keys_f16.resize(bytes / sizeof(uint16_t));
        if (!st.keys_f16.empty()) {
            std::ifstream fk(key_path, std::ios::binary);
            fk.read(reinterpret_cast<char*>(st.keys_f16.data()), static_cast<std::streamsize>(bytes));
        }
        st.total_blks = static_cast<int64_t>(st.keys_f16.size() / (NUM_RET_LAYERS * NOPE_DIM));
        // Compute per-layer running sum for centering
        for (int64_t b = 0; b < st.total_blks; ++b) {
            for (int l = 0; l < NUM_RET_LAYERS; ++l) {
                const uint16_t* row = st.keys_f16.data() + (static_cast<size_t>(b) * NUM_RET_LAYERS + l) * NOPE_DIM;
                for (int d = 0; d < NOPE_DIM; ++d) {
                    st.key_sum[l][d] += static_cast<double>(lsa_f16_to_f32(row[d]));
                }
            }
        }
    }

    // 3. Load journal.jsonl
    const fs::path j_path = st.dir / "journal.jsonl";
    if (fs::exists(j_path)) {
        std::ifstream fj(j_path);
        std::string line;
        while (std::getline(fj, line)) {
            if (line.empty()) continue;
            nlohmann::json j = nlohmann::json::parse(line);
            LsaEpisodeRecord rec;
            rec.episode_id     = j.at("episode_id").get<std::string>();
            rec.scope          = st.scope;
            rec.timestamp      = j.value("timestamp", std::string());
            rec.text           = j.at("text").get<std::string>();
            rec.metadata       = j.value("metadata", nlohmann::json::object());
            rec.n_tokens       = j.value("n_tokens", 0);
            rec.n_blks         = j.value("n_blks", 0);
            rec.key_offset_blk = j.value("key_offset_blk", int64_t(0));
            rec.tombstone      = (tombs.find(rec.episode_id) != tombs.end());
            if (j.contains("block_texts") && j["block_texts"].is_array()) {
                rec.block_texts = j["block_texts"].get<std::vector<std::string>>();
            }
            const int32_t ep_idx = static_cast<int32_t>(st.episodes.size());
            st.ep_index[rec.episode_id] = static_cast<size_t>(ep_idx);
            st.episodes.push_back(std::move(rec));
            const auto& saved = st.episodes.back();
            for (int b = 0; b < saved.n_blks; ++b) {
                st.blk_to_ep.push_back(ep_idx);
                st.blk_to_local.push_back(b);
            }
            index_episode_bm25(st, ep_idx);
            if (!saved.tombstone) ++st.live_ep_count;
        }
    }

    // 4. Rebuild Ward trees from keys_f16
    update_ward_trees(st);
}

LsaMemoryBank::ScopeState* LsaMemoryBank::get_or_create_scope_locked(const std::string& scope) {
    auto it = scopes_.find(scope);
    if (it != scopes_.end()) return it->second.get();

    auto st = std::make_unique<ScopeState>();
    st->scope = scope;
    st->dir   = root_dir_ / sanitize_scope_dir(scope);
    fs::create_directories(st->dir);

    const fs::path meta_path = st->dir / "scope.json";
    if (!fs::exists(meta_path)) {
        std::ofstream fm(meta_path);
        fm << nlohmann::json({{"scope", scope}}).dump() << "\n";
    }
    ScopeState* ptr = st.get();
    scopes_[scope] = std::move(st);
    return ptr;
}

LsaMemoryBank::ScopeState* LsaMemoryBank::find_scope_locked(const std::string& scope) const {
    auto it = scopes_.find(scope);
    return (it == scopes_.end()) ? nullptr : it->second.get();
}

void LsaMemoryBank::index_episode_bm25(ScopeState& st, int32_t ep_idx) {
    const auto& ep = st.episodes[static_cast<size_t>(ep_idx)];
    auto toks = tokenize_utf8_bm25(ep.text);
    const int32_t dl = static_cast<int32_t>(toks.size());
    st.ep_doc_len.push_back(dl);
    st.total_doc_len += dl;

    std::unordered_map<std::string, int32_t> tf;
    tf.reserve(toks.size());
    for (const auto& t : toks) ++tf[t];
    for (const auto& [term, cnt] : tf) {
        st.postings[term].emplace_back(ep_idx, cnt);
    }
}

void LsaMemoryBank::cluster_macro_block_ward(
    const float* norm_keys_256x64,
    int base_blk,
    LayerWardTree& tree
) {
    // Exact yf/latent-sparse-attention Ward clustering on a 256-block macro-block:
    //   1. Pre-pool every POOL_SIZE (4) consecutive blocks -> 64 pools of size 4.
    //   2. Agglomerative Ward merge (minimum increase in SSE = (n_a*n_b)/(n_a+n_b) * ||mu_a - mu_b||^2)
    //      respecting bucket_cap (32 blocks) until target_buckets (256 / 16 = 16) reached.
    constexpr int M = CLUSTER_BLK_SIZE;      // 256
    constexpr int P = M / POOL_SIZE;         // 64 initial pools
    constexpr int TARGET = M / BUCKET_SIZE;  // 16 target buckets

    struct Cluster {
        bool alive = true;
        int size = 0;
        float sum[NOPE_DIM] = {};
        float mean[NOPE_DIM] = {};
        std::vector<int32_t> local_blks;
    };

    std::vector<Cluster> cs(P);
    for (int p = 0; p < P; ++p) {
        cs[p].size = POOL_SIZE;
        cs[p].local_blks.reserve(BUCKET_CAP);
        for (int j = 0; j < POOL_SIZE; ++j) {
            const int lb = p * POOL_SIZE + j;
            cs[p].local_blks.push_back(lb);
            const float* k = norm_keys_256x64 + static_cast<size_t>(lb) * NOPE_DIM;
            for (int d = 0; d < NOPE_DIM; ++d) cs[p].sum[d] += k[d];
        }
        const float inv = 1.0f / static_cast<float>(POOL_SIZE);
        for (int d = 0; d < NOPE_DIM; ++d) cs[p].mean[d] = cs[p].sum[d] * inv;
    }

    auto ward_cost = [&](int a, int b) -> float {
        const int sa = cs[a].size;
        const int sb = cs[b].size;
        if (sa + sb > BUCKET_CAP) return std::numeric_limits<float>::infinity();
        float dist2 = 0.0f;
        for (int d = 0; d < NOPE_DIM; ++d) {
            float diff = cs[a].mean[d] - cs[b].mean[d];
            dist2 += diff * diff;
        }
        return (static_cast<float>(sa * sb) / static_cast<float>(sa + sb)) * dist2;
    };

    // Pairwise cost table (64 x 64 = 4096 floats -> fits entirely in L1 CPU cache!)
    float costs[P][P];
    for (int i = 0; i < P; ++i) {
        costs[i][i] = std::numeric_limits<float>::infinity();
        for (int j = i + 1; j < P; ++j) {
            float c = ward_cost(i, j);
            costs[i][j] = c;
            costs[j][i] = c;
        }
    }

    int alive_cnt = P;
    while (alive_cnt > TARGET) {
        float best = std::numeric_limits<float>::infinity();
        int ba = -1, bb = -1;
        for (int i = 0; i < P; ++i) {
            if (!cs[i].alive) continue;
            for (int j = i + 1; j < P; ++j) {
                if (!cs[j].alive) continue;
                if (costs[i][j] < best) {
                    best = costs[i][j];
                    ba = i;
                    bb = j;
                }
            }
        }
        if (ba < 0 || !std::isfinite(best)) break;

        // Merge bb into ba
        cs[ba].size += cs[bb].size;
        const float inv = 1.0f / static_cast<float>(cs[ba].size);
        for (int d = 0; d < NOPE_DIM; ++d) {
            cs[ba].sum[d] += cs[bb].sum[d];
            cs[ba].mean[d] = cs[ba].sum[d] * inv;
        }
        cs[ba].local_blks.insert(cs[ba].local_blks.end(), cs[bb].local_blks.begin(), cs[bb].local_blks.end());
        cs[bb].alive = false;
        --alive_cnt;

        // Update row/col ba
        for (int k = 0; k < P; ++k) {
            if (k == ba || !cs[k].alive) {
                costs[ba][k] = costs[k][ba] = std::numeric_limits<float>::infinity();
            } else {
                float c = ward_cost(ba, k);
                costs[ba][k] = costs[k][ba] = c;
            }
        }
    }

    // Emit alive clusters as Level-0 buckets (unit-normalized centroid + Rank-2 Shape + member list)
    for (int i = 0; i < P; ++i) {
        if (!cs[i].alive) continue;
        float cent[NOPE_DIM];
        std::memcpy(cent, cs[i].mean, NOPE_DIM * sizeof(float));
        normalize64(cent);

        float s_vecs[SHAPE_RANK * NOPE_DIM];
        float s_scales[SHAPE_RANK];
        compute_bucket_shape_rank2(
            norm_keys_256x64,
            cs[i].local_blks.data(),
            static_cast<int>(cs[i].local_blks.size()),
            cent, s_vecs, s_scales);

        const size_t b_idx = static_cast<size_t>(tree.num_buckets++);
        tree.centroids.insert(tree.centroids.end(), cent, cent + NOPE_DIM);
        tree.shape_vecs.insert(tree.shape_vecs.end(), s_vecs, s_vecs + SHAPE_RANK * NOPE_DIM);
        tree.shape_scales.insert(tree.shape_scales.end(), s_scales, s_scales + SHAPE_RANK);

        tree.members.resize((b_idx + 1) * BUCKET_CAP, -1);
        for (size_t m = 0; m < cs[i].local_blks.size() && m < static_cast<size_t>(BUCKET_CAP); ++m) {
            tree.members[b_idx * BUCKET_CAP + m] = base_blk + cs[i].local_blks[m];
        }
    }
}

void LsaMemoryBank::rebuild_level1_hierarchy(LayerWardTree& tree) {
    // Group Level-0 bucket centroids in macro-windows of 16 buckets -> 4 Level-1 nodes (NODE_BUCKET_SIZE=4)
    // using greedy Ward/cosine grouping so beam descent is O(N / 4) -> O(log N) with deeper levels.
    constexpr int WIN = 16;
    constexpr int G   = NODE_BUCKET_SIZE; // 4
    const int n_b = tree.num_buckets;
    const int n_win = n_b / WIN;
    tree.num_nodes = 0;
    tree.node_centroids.clear();
    tree.node_children.clear();
    if (n_win == 0) return;

    tree.node_centroids.reserve(static_cast<size_t>(n_win) * (WIN / G) * NOPE_DIM);
    tree.node_children.reserve(static_cast<size_t>(n_win) * (WIN / G) * G);

    for (int w = 0; w < n_win; ++w) {
        const int base = w * WIN;
        bool used[WIN] = {};
        for (int g = 0; g < WIN / G; ++g) {
            // Seed with first unused bucket
            int seed = -1;
            for (int i = 0; i < WIN; ++i) {
                if (!used[i]) { seed = i; break; }
            }
            used[seed] = true;
            int grp[G];
            grp[0] = seed;
            float sum[NOPE_DIM];
            std::memcpy(sum, tree.centroids.data() + static_cast<size_t>(base + seed) * NOPE_DIM, NOPE_DIM * sizeof(float));

            // Pick closest G-1 unused buckets to running centroid
            for (int m = 1; m < G; ++m) {
                float cur[NOPE_DIM];
                std::memcpy(cur, sum, NOPE_DIM * sizeof(float));
                normalize64(cur);
                int best_j = -1;
                float best_sim = -1e9f;
                for (int j = 0; j < WIN; ++j) {
                    if (used[j]) continue;
                    float sim = dot64(cur, tree.centroids.data() + static_cast<size_t>(base + j) * NOPE_DIM);
                    if (sim > best_sim) { best_sim = sim; best_j = j; }
                }
                used[best_j] = true;
                grp[m] = best_j;
                const float* bj = tree.centroids.data() + static_cast<size_t>(base + best_j) * NOPE_DIM;
                for (int d = 0; d < NOPE_DIM; ++d) sum[d] += bj[d];
            }
            normalize64(sum);
            tree.node_centroids.insert(tree.node_centroids.end(), sum, sum + NOPE_DIM);
            for (int m = 0; m < G; ++m) tree.node_children.push_back(base + grp[m]);
            ++tree.num_nodes;
        }
    }
}

void LsaMemoryBank::update_ward_trees(ScopeState& st, bool force_rebuild) {
    const int n_blks = static_cast<int>(st.total_blks);
    const int target_closed = (n_blks / CLUSTER_BLK_SIZE) * CLUSTER_BLK_SIZE;
    if (target_closed <= 0) return;

    std::vector<float> buf(static_cast<size_t>(CLUSTER_BLK_SIZE) * NOPE_DIM);
    for (int l = 0; l < NUM_RET_LAYERS; ++l) {
        auto& tree = st.trees[l];
        // Amortized O(1) exponential-doubling re-centering: when total_blks doubles since
        // the tree was last centered, rebuild all closed macro-blocks with the true global mean
        // so early episodes don't suffer mean-key drift!
        const bool need_recenter = force_rebuild ||
            (tree.closed_blks > 0 && tree.built_with_mean_blks > 0 &&
             st.total_blks >= tree.built_with_mean_blks * 2);
        if (need_recenter) {
            tree.num_buckets = 0;
            tree.centroids.clear();
            tree.shape_vecs.clear();
            tree.shape_scales.clear();
            tree.members.clear();
            tree.num_nodes = 0;
            tree.node_centroids.clear();
            tree.node_children.clear();
            tree.closed_blks = 0;
        }
        if (tree.closed_blks >= target_closed) continue;

        float mean[NOPE_DIM];
        const double inv_n = 1.0 / static_cast<double>(std::max<int64_t>(1, st.total_blks));
        for (int d = 0; d < NOPE_DIM; ++d) {
            mean[d] = static_cast<float>(st.key_sum[l][d] * inv_n);
        }
        if (tree.closed_blks == 0) {
            tree.built_with_mean_blks = st.total_blks;
        }

        while (tree.closed_blks + CLUSTER_BLK_SIZE <= target_closed) {
            const int base = tree.closed_blks;
            for (int i = 0; i < CLUSTER_BLK_SIZE; ++i) {
                const uint16_t* src = st.keys_f16.data() + (static_cast<size_t>(base + i) * NUM_RET_LAYERS + l) * NOPE_DIM;
                float* dst = buf.data() + static_cast<size_t>(i) * NOPE_DIM;
                for (int d = 0; d < NOPE_DIM; ++d) dst[d] = lsa_f16_to_f32(src[d]) - mean[d];
                normalize64(dst);
            }
            cluster_macro_block_ward(buf.data(), base, tree);
            tree.closed_blks += CLUSTER_BLK_SIZE;
        }
        rebuild_level1_hierarchy(tree);
    }
}

LsaIngestResult LsaMemoryBank::ingest(
    const std::string& scope,
    const std::string& episode_id,
    const std::string& timestamp,
    const std::string& text,
    int n_tokens,
    int n_blks,
    const uint16_t* keys_nope64_f16,
    const std::vector<std::string>& block_texts,
    const nlohmann::json& metadata
) {
    auto t0 = std::chrono::steady_clock::now();

    ScopeState* st = nullptr;
    {
        std::unique_lock blk(bank_mtx_);
        st = get_or_create_scope_locked(scope);
    }

    std::unique_lock slk(st->mtx);

    const int64_t key_off = st->total_blks;
    const size_t key_elems = static_cast<size_t>(n_blks) * NUM_RET_LAYERS * NOPE_DIM;

    // 1. Append keys to L3 binary file + L2 RAM
    if (n_blks > 0 && keys_nope64_f16 != nullptr) {
        {
            std::ofstream fk(st->dir / "keys_nope64_f16.bin", std::ios::binary | std::ios::app);
            fk.write(reinterpret_cast<const char*>(keys_nope64_f16),
                     static_cast<std::streamsize>(key_elems * sizeof(uint16_t)));
        }
        st->keys_f16.insert(st->keys_f16.end(), keys_nope64_f16, keys_nope64_f16 + key_elems);
        for (int b = 0; b < n_blks; ++b) {
            for (int l = 0; l < NUM_RET_LAYERS; ++l) {
                const uint16_t* row = keys_nope64_f16 + (static_cast<size_t>(b) * NUM_RET_LAYERS + l) * NOPE_DIM;
                for (int d = 0; d < NOPE_DIM; ++d) {
                    st->key_sum[l][d] += static_cast<double>(lsa_f16_to_f32(row[d]));
                }
            }
        }
        st->total_blks += n_blks;
    }

    // 2. Append episode to L3 journal.jsonl
    LsaEpisodeRecord rec;
    rec.episode_id     = episode_id;
    rec.scope          = scope;
    rec.timestamp      = timestamp;
    rec.text           = text;
    rec.metadata       = metadata;
    rec.n_tokens       = n_tokens;
    rec.n_blks         = n_blks;
    rec.key_offset_blk = key_off;
    rec.tombstone      = false;
    rec.block_texts    = block_texts;

    {
        nlohmann::json j = {
            {"episode_id", rec.episode_id},
            {"scope", rec.scope},
            {"timestamp", rec.timestamp},
            {"text", rec.text},
            {"metadata", rec.metadata},
            {"n_tokens", rec.n_tokens},
            {"n_blks", rec.n_blks},
            {"key_offset_blk", rec.key_offset_blk},
            {"block_texts", rec.block_texts}
        };
        std::ofstream fj(st->dir / "journal.jsonl", std::ios::app);
        fj << j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) << "\n";
    }

    const int32_t ep_idx = static_cast<int32_t>(st->episodes.size());
    st->ep_index[rec.episode_id] = static_cast<size_t>(ep_idx);
    st->episodes.push_back(std::move(rec));
    for (int b = 0; b < n_blks; ++b) {
        st->blk_to_ep.push_back(ep_idx);
        st->blk_to_local.push_back(b);
    }
    ++st->live_ep_count;

    // 3. Update per-scope BM25 & Ward Tree
    index_episode_bm25(*st, ep_idx);
    update_ward_trees(*st);

    LsaIngestResult res;
    res.episode_id           = episode_id;
    res.scope                = scope;
    res.n_tokens             = n_tokens;
    res.n_blks               = n_blks;
    res.total_scope_episodes = st->live_ep_count;
    res.total_scope_buckets  = st->trees[0].num_buckets;
    res.index_ms             = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

std::vector<LsaRecallHit> LsaMemoryBank::recall(
    const std::vector<std::string>& scopes,
    const std::string& query_text,
    const float* query_nope64_f32,
    int n_q_vecs,
    int top_k,
    int lsa_top_buckets,
    bool include_full_text,
    const std::string& mode
) const {
    const bool use_lsa  = (mode != "bm25") && (query_nope64_f32 != nullptr) && (n_q_vecs > 0);
    const bool use_bm25 = (mode != "lsa") && !query_text.empty();
    const auto q_terms  = use_bm25 ? tokenize_utf8_bm25(query_text) : std::vector<std::string>{};
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(NOPE_DIM));

    std::vector<ScopeState*> targets;
    {
        std::shared_lock blk(bank_mtx_);
        for (const auto& sc : scopes) {
            if (auto* p = find_scope_locked(sc)) targets.push_back(p);
        }
    }

    std::vector<LsaRecallHit> all_hits;
    for (ScopeState* st : targets) {
        std::shared_lock slk(st->mtx);
        const int n_ep = static_cast<int>(st->episodes.size());
        if (n_ep == 0 || st->live_ep_count == 0) continue;

        std::vector<float> ep_lsa(static_cast<size_t>(n_ep), 0.0f);
        std::vector<int32_t> ep_best_local_blk(static_cast<size_t>(n_ep), 0);
        std::vector<float> ep_best_blk_sc(static_cast<size_t>(n_ep), -1.0f);

        // ---- 1. Neural LSA Ward Tree + Rank-2 Shape Search ----
        if (use_lsa && st->total_blks > 0) {
            const int n_blks = static_cast<int>(st->total_blks);
            std::vector<float> blk_scores(static_cast<size_t>(n_blks), 0.0f);

            for (int l = 0; l < NUM_RET_LAYERS; ++l) {
                const auto& tree = st->trees[l];
                const float* ql = query_nope64_f32 + static_cast<size_t>(l) * n_q_vecs * NOPE_DIM;

                // Unit-normalized query vectors for centroid + shape scoring
                std::vector<float> ql_norm(static_cast<size_t>(n_q_vecs) * NOPE_DIM);
                std::memcpy(ql_norm.data(), ql, ql_norm.size() * sizeof(float));
                for (int qv = 0; qv < n_q_vecs; ++qv) normalize64(ql_norm.data() + static_cast<size_t>(qv) * NOPE_DIM);

                float mean[NOPE_DIM];
                const double inv_n = 1.0 / static_cast<double>(st->total_blks);
                for (int d = 0; d < NOPE_DIM; ++d) mean[d] = static_cast<float>(st->key_sum[l][d] * inv_n);

                std::vector<int32_t> cand_blks;
                if (tree.num_buckets > 0) {
                    // Level-1 beam descent
                    std::vector<int32_t> cand_buckets;
                    if (tree.num_nodes > 0) {
                        std::vector<std::pair<float, int32_t>> n_sc;
                        n_sc.reserve(static_cast<size_t>(tree.num_nodes));
                        for (int ni = 0; ni < tree.num_nodes; ++ni) {
                            const float* nc = tree.node_centroids.data() + static_cast<size_t>(ni) * NOPE_DIM;
                            float s = 0.0f;
                            for (int qv = 0; qv < n_q_vecs; ++qv) {
                                float dp = dot64(ql_norm.data() + static_cast<size_t>(qv) * NOPE_DIM, nc);
                                if (dp > 0.0f) s += dp;
                            }
                            n_sc.emplace_back(s, ni);
                        }
                        const int beam = std::min(std::max(lsa_top_buckets / 2, 48), tree.num_nodes);
                        std::partial_sort(n_sc.begin(), n_sc.begin() + beam, n_sc.end(),
                                          [](const auto& a, const auto& b) { return a.first > b.first; });
                        for (int i = 0; i < beam; ++i) {
                            const int ni = n_sc[static_cast<size_t>(i)].second;
                            for (int c = 0; c < NODE_BUCKET_SIZE; ++c) {
                                cand_buckets.push_back(tree.node_children[static_cast<size_t>(ni) * NODE_BUCKET_SIZE + c]);
                            }
                        }
                        const int covered = tree.num_nodes * NODE_BUCKET_SIZE;
                        for (int b = covered; b < tree.num_buckets; ++b) cand_buckets.push_back(b);
                    } else {
                        cand_buckets.resize(static_cast<size_t>(tree.num_buckets));
                        std::iota(cand_buckets.begin(), cand_buckets.end(), 0);
                    }

                    // Level-0 bucket scoring with centroid + Rank-2 Shape spread!
                    std::vector<std::pair<float, int32_t>> b_sc;
                    b_sc.reserve(cand_buckets.size());
                    for (int32_t bi : cand_buckets) {
                        const float* cent = tree.centroids.data() + static_cast<size_t>(bi) * NOPE_DIM;
                        const float* sv0  = tree.shape_vecs.data() + static_cast<size_t>(bi) * SHAPE_RANK * NOPE_DIM;
                        const float* sv1  = sv0 + NOPE_DIM;
                        const float  sc0  = tree.shape_scales[static_cast<size_t>(bi) * SHAPE_RANK];
                        const float  sc1  = tree.shape_scales[static_cast<size_t>(bi) * SHAPE_RANK + 1];

                        float s = 0.0f;
                        for (int qv = 0; qv < n_q_vecs; ++qv) {
                            const float* qv_ptr = ql_norm.data() + static_cast<size_t>(qv) * NOPE_DIM;
                            const float base = dot64(qv_ptr, cent);
                            const float p0 = sc0 * dot64(qv_ptr, sv0);
                            const float p1 = sc1 * dot64(qv_ptr, sv1);
                            const float sp = std::sqrt(p0 * p0 + p1 * p1);
                            const float tot = base + sp;
                            if (tot > 0.0f) s += tot;
                        }
                        b_sc.emplace_back(s, bi);
                    }
                    const int k_pick = std::min(lsa_top_buckets, static_cast<int>(b_sc.size()));
                    std::partial_sort(b_sc.begin(), b_sc.begin() + k_pick, b_sc.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });

                    for (int i = 0; i < k_pick; ++i) {
                        const int32_t bi = b_sc[static_cast<size_t>(i)].second;
                        const int32_t* mem = tree.members.data() + static_cast<size_t>(bi) * BUCKET_CAP;
                        for (int m = 0; m < BUCKET_CAP; ++m) {
                            if (mem[m] >= 0) cand_blks.push_back(mem[m]);
                        }
                    }
                    // Include open trailing unclustered blocks
                    for (int b = tree.closed_blks; b < n_blks; ++b) cand_blks.push_back(b);
                } else {
                    cand_blks.resize(static_cast<size_t>(n_blks));
                    std::iota(cand_blks.begin(), cand_blks.end(), 0);
                }

                // Exact ReLU-sum scoring ONLY on selected candidate blocks
                const float inv_t = 1.0f / static_cast<float>(std::max(1, n_q_vecs / 4));
                for (int32_t bi : cand_blks) {
                    const uint16_t* krow = st->keys_f16.data() + (static_cast<size_t>(bi) * NUM_RET_LAYERS + l) * NOPE_DIM;
                    float kc[NOPE_DIM];
                    for (int d = 0; d < NOPE_DIM; ++d) kc[d] = lsa_f16_to_f32(krow[d]) - mean[d];
                    float s = 0.0f;
                    for (int qv = 0; qv < n_q_vecs; ++qv) {
                        float dp = dot64(ql + static_cast<size_t>(qv) * NOPE_DIM, kc);
                        if (dp > 0.0f) s += dp;
                    }
                    blk_scores[static_cast<size_t>(bi)] += s * inv_sqrt_d * inv_t;
                }
            }

            // Aggregate per-episode score: sum of top-4 block scores (matches Stage-0 ablation!)
            std::vector<std::array<float, 4>> top4(static_cast<size_t>(n_ep), {0.0f, 0.0f, 0.0f, 0.0f});
            for (int b = 0; b < n_blks; ++b) {
                const float sc = blk_scores[static_cast<size_t>(b)];
                if (sc <= 0.0f) continue;
                const int32_t ep_i = st->blk_to_ep[static_cast<size_t>(b)];
                if (st->episodes[static_cast<size_t>(ep_i)].tombstone) continue;
                if (sc > ep_best_blk_sc[static_cast<size_t>(ep_i)]) {
                    ep_best_blk_sc[static_cast<size_t>(ep_i)] = sc;
                    ep_best_local_blk[static_cast<size_t>(ep_i)] = st->blk_to_local[static_cast<size_t>(b)];
                }
                auto& arr = top4[static_cast<size_t>(ep_i)];
                if (sc > arr[3]) {
                    arr[3] = sc;
                    for (int j = 3; j > 0 && arr[j] > arr[j - 1]; --j) std::swap(arr[j], arr[j - 1]);
                }
            }
            for (int e = 0; e < n_ep; ++e) {
                const auto& a = top4[static_cast<size_t>(e)];
                ep_lsa[static_cast<size_t>(e)] = a[0] + a[1] + a[2] + a[3];
            }
        }

        // ---- 2. Per-Scope UTF-8 BM25 ----
        std::vector<float> ep_bm25(static_cast<size_t>(n_ep), 0.0f);
        if (use_bm25 && !q_terms.empty()) {
            const double N = static_cast<double>(std::max(1, st->live_ep_count));
            const double avgdl = static_cast<double>(st->total_doc_len) / static_cast<double>(std::max(1, n_ep));
            constexpr double k1 = 1.5;
            constexpr double b_param = 0.75;
            std::unordered_set<std::string> uniq_q(q_terms.begin(), q_terms.end());
            for (const auto& term : uniq_q) {
                auto it = st->postings.find(term);
                if (it == st->postings.end()) continue;
                int live_df = 0;
                for (const auto& [ep_i, _] : it->second) {
                    if (!st->episodes[static_cast<size_t>(ep_i)].tombstone) ++live_df;
                }
                if (live_df == 0) continue;
                const double idf = std::log((N - live_df + 0.5) / (live_df + 0.5) + 1.0);
                for (const auto& [ep_i, tf] : it->second) {
                    if (st->episodes[static_cast<size_t>(ep_i)].tombstone) continue;
                    const double dl = static_cast<double>(st->ep_doc_len[static_cast<size_t>(ep_i)]);
                    const double tf_d = static_cast<double>(tf);
                    const double denom = tf_d + k1 * (1.0 - b_param + b_param * dl / std::max(1.0, avgdl));
                    ep_bm25[static_cast<size_t>(ep_i)] += static_cast<float>(idf * (tf_d * (k1 + 1.0)) / denom);
                }
            }
        }

        // ---- 3. Combine (RRF for hybrid, direct score for lsa/bm25) ----
        std::vector<int32_t> live_ids;
        live_ids.reserve(static_cast<size_t>(st->live_ep_count));
        for (int e = 0; e < n_ep; ++e) {
            if (!st->episodes[static_cast<size_t>(e)].tombstone) live_ids.push_back(e);
        }

        std::vector<float> final_sc(static_cast<size_t>(n_ep), 0.0f);
        if (use_lsa && use_bm25) {
            auto lsa_ord = live_ids;
            std::sort(lsa_ord.begin(), lsa_ord.end(), [&](int32_t a, int32_t b) { return ep_lsa[a] > ep_lsa[b]; });
            auto bm_ord = live_ids;
            std::sort(bm_ord.begin(), bm_ord.end(), [&](int32_t a, int32_t b) { return ep_bm25[a] > ep_bm25[b]; });
            for (size_t r = 0; r < lsa_ord.size(); ++r) {
                if (ep_lsa[lsa_ord[r]] > 0.0f) final_sc[lsa_ord[r]] += 1.0f / (10.0f + static_cast<float>(r + 1));
            }
            for (size_t r = 0; r < bm_ord.size(); ++r) {
                if (ep_bm25[bm_ord[r]] > 0.0f) final_sc[bm_ord[r]] += 1.0f / (10.0f + static_cast<float>(r + 1));
            }
        } else if (use_lsa) {
            final_sc = ep_lsa;
        } else {
            final_sc = ep_bm25;
        }

        // Collect top hits from this scope
        std::sort(live_ids.begin(), live_ids.end(), [&](int32_t a, int32_t b) { return final_sc[a] > final_sc[b]; });
        const int take = std::min(top_k, static_cast<int>(live_ids.size()));
        for (int i = 0; i < take; ++i) {
            const int32_t e = live_ids[static_cast<size_t>(i)];
            if (final_sc[static_cast<size_t>(e)] <= 0.0f) continue;
            const auto& ep = st->episodes[static_cast<size_t>(e)];
            LsaRecallHit hit;
            hit.episode_id = ep.episode_id;
            hit.scope      = ep.scope;
            hit.timestamp  = ep.timestamp;
            hit.score      = final_sc[static_cast<size_t>(e)];
            hit.lsa_score  = ep_lsa[static_cast<size_t>(e)];
            hit.bm25_score = ep_bm25[static_cast<size_t>(e)];
            hit.metadata   = ep.metadata;

            // Build local snippet (~256 tokens around best LSA block, or prefix of episode text)
            if (!ep.block_texts.empty()) {
                const int center = ep_best_local_blk[static_cast<size_t>(e)];
                const int lo = std::max(0, center - 24);
                const int hi = std::min(static_cast<int>(ep.block_texts.size()), center + 40);
                for (int b = lo; b < hi; ++b) hit.snippet += ep.block_texts[static_cast<size_t>(b)];
            } else {
                hit.snippet = ep.text.substr(0, std::min<size_t>(1024, ep.text.size()));
            }
            if (include_full_text) hit.text = ep.text;
            all_hits.push_back(std::move(hit));
        }
    }

    std::sort(all_hits.begin(), all_hits.end(), [](const LsaRecallHit& a, const LsaRecallHit& b) {
        return a.score > b.score;
    });
    if (static_cast<int>(all_hits.size()) > top_k) {
        all_hits.resize(static_cast<size_t>(top_k));
    }
    return all_hits;
}

bool LsaMemoryBank::get_episode(
    const std::vector<std::string>& allowed_scopes,
    const std::string& episode_id,
    LsaEpisodeRecord& out_rec
) const {
    std::vector<ScopeState*> targets;
    {
        std::shared_lock blk(bank_mtx_);
        for (const auto& sc : allowed_scopes) {
            if (auto* p = find_scope_locked(sc)) targets.push_back(p);
        }
    }
    for (ScopeState* st : targets) {
        std::shared_lock slk(st->mtx);
        auto it = st->ep_index.find(episode_id);
        if (it != st->ep_index.end()) {
            const auto& rec = st->episodes[it->second];
            if (!rec.tombstone) {
                out_rec = rec;
                return true;
            }
        }
    }
    return false;
}

bool LsaMemoryBank::forget_episode(const std::string& write_scope, const std::string& episode_id) {
    ScopeState* st = nullptr;
    {
        std::shared_lock blk(bank_mtx_);
        st = find_scope_locked(write_scope);
    }
    if (!st) return false;

    std::unique_lock slk(st->mtx);
    auto it = st->ep_index.find(episode_id);
    if (it == st->ep_index.end()) return false;
    auto& rec = st->episodes[it->second];
    if (rec.tombstone) return true;
    rec.tombstone = true;
    --st->live_ep_count;

    std::ofstream ft(st->dir / "tombstones.jsonl", std::ios::app);
    ft << nlohmann::json({{"episode_id", episode_id}}).dump() << "\n";
    return true;
}

bool LsaMemoryBank::compact_scope(const std::string& write_scope) {
    ScopeState* st = nullptr;
    {
        std::shared_lock blk(bank_mtx_);
        st = find_scope_locked(write_scope);
    }
    if (!st) return false;
    std::unique_lock slk(st->mtx);
    update_ward_trees(*st, /*force_rebuild=*/true);
    return true;
}

bool LsaMemoryBank::drop_scope(const std::string& scope) {
    std::unique_ptr<ScopeState> removed;
    fs::path target_dir = root_dir_ / sanitize_scope_dir(scope);
    {
        std::unique_lock blk(bank_mtx_);
        auto it = scopes_.find(scope);
        if (it != scopes_.end()) {
            target_dir = it->second->dir;
            removed = std::move(it->second);
            scopes_.erase(it);
        }
    }
    bool had_mem = (removed != nullptr);
    if (removed) {
        std::unique_lock slk(removed->mtx);
        removed->episodes.clear();
        removed->keys_f16.clear();
    }
    std::error_code ec;
    const bool had_dir = fs::exists(target_dir, ec);
    if (had_dir) {
        fs::remove_all(target_dir, ec);
    }
    return had_mem || had_dir;
}

std::vector<LsaScopeStats> LsaMemoryBank::stats(const std::vector<std::string>& allowed_scopes) const {
    std::vector<LsaScopeStats> out;
    std::vector<ScopeState*> targets;
    {
        std::shared_lock blk(bank_mtx_);
        for (const auto& sc : allowed_scopes) {
            if (auto* p = find_scope_locked(sc)) targets.push_back(p);
        }
    }
    for (ScopeState* st : targets) {
        std::shared_lock slk(st->mtx);
        LsaScopeStats s;
        s.scope = st->scope;
        s.episodes_live = st->live_ep_count;
        s.episodes_tombstoned = static_cast<int>(st->episodes.size()) - st->live_ep_count;
        s.total_blocks = static_cast<int>(st->total_blks);
        s.total_tokens = static_cast<int>(st->total_blks) * 4;
        s.buckets_per_layer = st->trees[0].num_buckets;
        s.tree_nodes_per_layer = st->trees[0].num_nodes;
        // Centroids + Shape vecs + scales + node centroids across 6 layers
        size_t floats = 0;
        for (int l = 0; l < NUM_RET_LAYERS; ++l) {
            floats += st->trees[l].centroids.size() + st->trees[l].shape_vecs.size()
                    + st->trees[l].shape_scales.size() + st->trees[l].node_centroids.size();
        }
        s.index_kib_fp32 = static_cast<double>(floats * sizeof(float)) / 1024.0;
        out.push_back(std::move(s));
    }
    return out;
}

} // namespace hf
