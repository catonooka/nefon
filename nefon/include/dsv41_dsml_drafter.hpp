#pragma once
// DeepSeek-V4.1 zero-GPU-cost deterministic drafters for agentic DSML tool storms & workspace editing:
//   1. DsmlTrieDrafter: per-request Token-ID Trie compiled from tools JSON (<0.1 ms), proposing
//      exact DSML boilerplate, tool names, and ordered parameter headers (KL = 0, lossless verify).
//   2. WorkspaceSymbolMatcher: 131K-window session suffix matcher with 2-gram fast-path inside
//      DSML parameter values (paths, old_str/new_str, commands) and 3-gram matching elsewhere.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "json.hpp"

namespace hf {
namespace dsv41 {

struct DsmlDraftTracker {
    int active_tool_idx = -1;
    int next_param_idx = 0;
    bool in_calls = false;
    bool in_param_value = false;
    std::string tail_text;

    void reset() {
        active_tool_idx = -1;
        next_param_idx = 0;
        in_calls = false;
        in_param_value = false;
        tail_text.clear();
    }
};

class DsmlTrieDrafter {
public:
    struct ToolSpec {
        std::string name;
        struct ParamSpec {
            std::string name;
            bool is_string = true;
            std::vector<int32_t> open_seq;  // "\n<｜DSML｜ parameter name=\"P\" string=\"true|false\">"
        };
        std::vector<ParamSpec> params;
        std::vector<int32_t> invoke_open_tail; // "name=\"T\">" (or "">")
        std::vector<int32_t> invoke_close_seq; // "\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    };

    using EncodeFn = std::function<std::vector<int32_t>(const std::string&)>;

    void compile(const std::string& tools_json, const EncodeFn& encode_fn, int32_t dsml_tok_id = -1) {
        nodes_.clear();
        nodes_.push_back(TrieNode{});
        tools_.clear();
        tool_name_to_idx_.clear();
        dsml_tok_id_ = dsml_tok_id;
        enabled_ = false;
        if (const char* env = std::getenv("NEFON_DSV41_NO_DSML_TRIE"); env && env[0] == '1') return;

        // 1. Parse OpenAI/Anthropic tool schemas
        if (!tools_json.empty()) {
            try {
                auto arr = nlohmann::ordered_json::parse(tools_json);
                if (arr.is_array()) {
                    for (const auto& item : arr) {
                        const nlohmann::ordered_json* fn = nullptr;
                        if (item.is_object() && item.contains("function") && item["function"].is_object()) {
                            fn = &item["function"];
                        } else if (item.is_object() && item.contains("name") && item["name"].is_string()) {
                            fn = &item;
                        }
                        if (!fn || !fn->contains("name") || !(*fn)["name"].is_string()) continue;
                        ToolSpec ts;
                        ts.name = (*fn)["name"].get<std::string>();
                        const nlohmann::ordered_json* schema = nullptr;
                        if (fn->contains("parameters") && (*fn)["parameters"].is_object()) schema = &(*fn)["parameters"];
                        else if (fn->contains("input_schema") && (*fn)["input_schema"].is_object()) schema = &(*fn)["input_schema"];
                        if (schema && schema->contains("properties") && (*schema)["properties"].is_object()) {
                            // Required params first (most likely order), then optional params
                            std::vector<std::string> order;
                            if (schema->contains("required") && (*schema)["required"].is_array()) {
                                for (const auto& r : (*schema)["required"]) {
                                    if (r.is_string()) order.push_back(r.get<std::string>());
                                }
                            }
                            for (auto it = (*schema)["properties"].begin(); it != (*schema)["properties"].end(); ++it) {
                                if (std::find(order.begin(), order.end(), it.key()) == order.end()) {
                                    order.push_back(it.key());
                                }
                            }
                            for (const auto& pname : order) {
                                if (!(*schema)["properties"].contains(pname)) continue;
                                const auto& prop = (*schema)["properties"][pname];
                                bool is_str = true;
                                if (prop.is_object() && prop.contains("type") && prop["type"].is_string()) {
                                    is_str = (prop["type"].get<std::string>() == "string");
                                }
                                ToolSpec::ParamSpec ps;
                                ps.name = pname;
                                ps.is_string = is_str;
                                std::string tag = "\n<｜DSML｜ parameter name=\"" + pname + "\" string=\"" + (is_str ? "true" : "false") + "\">";
                                ps.open_seq = encode_fn(tag);
                                ts.params.push_back(std::move(ps));
                            }
                        }
                        ts.invoke_open_tail = encode_fn("name=\"" + ts.name + "\">");
                        ts.invoke_close_seq = encode_fn("\n</｜DSML｜ invoke>\n</｜DSML｜ calls>");
                        tool_name_to_idx_[ts.name] = static_cast<int>(tools_.size());
                        tools_.push_back(std::move(ts));
                    }
                }
            } catch (...) {}
        }

        // 2. Insert universal DSML boilerplate sequences into Token-ID Trie
        const std::vector<std::string> base_seqs = {
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"",
            "\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"",
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>",
            "</｜DSML｜ parameter>\n",
        };
        for (const auto& s : base_seqs) {
            auto ids = encode_fn(s);
            if (ids.size() >= 2) insert_seq(ids);
        }
        // Cache key close-tag token tails for fast tracker-assisted continuation
        param_close_toks_ = encode_fn("</｜DSML｜ parameter>");
        invoke_close_toks_ = encode_fn("</｜DSML｜ invoke>");

        // 3. Insert per-tool opening + first-parameter sequences into Trie
        for (const auto& ts : tools_) {
            if (!ts.params.empty()) {
                const auto& p0 = ts.params[0];
                std::string s = "<｜DSML｜ invoke name=\"" + ts.name + "\">\n<｜DSML｜ parameter name=\"" +
                                p0.name + "\" string=\"" + (p0.is_string ? "true" : "false") + "\">";
                auto ids = encode_fn(s);
                if (ids.size() >= 2) insert_seq(ids);
                // Also insert suffix starting from `name="T">` so it triggers right after tool name finishes!
                std::string s2 = "name=\"" + ts.name + "\">\n<｜DSML｜ parameter name=\"" +
                                 p0.name + "\" string=\"" + (p0.is_string ? "true" : "false") + "\">";
                auto ids2 = encode_fn(s2);
                if (ids2.size() >= 2) insert_seq(ids2);
            } else {
                std::string s = "<｜DSML｜ invoke name=\"" + ts.name + "\">\n</｜DSML｜ invoke>";
                auto ids = encode_fn(s);
                if (ids.size() >= 2) insert_seq(ids);
            }
        }
        enabled_ = (nodes_.size() > 1);
    }

    bool enabled() const { return enabled_; }
    size_t num_tools() const { return tools_.size(); }

    // Update lightweight state machine as accepted token text is observed.
    void observe_piece(DsmlDraftTracker& tr, const std::string& piece) const {
        if (piece.empty()) return;
        tr.tail_text.append(piece);
        while (true) {
            // Find earliest complete DSML tag in tr.tail_text
            size_t best_pos = std::string::npos;
            size_t best_end = 0;
            int kind = 0; // 1=calls_open, 2=calls_close, 3=inv_open, 4=inv_close, 5=par_open, 6=par_close
            auto consider = [&](size_t p, size_t end_p, int k) {
                if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
                    best_pos = p; best_end = end_p; kind = k;
                }
            };
            if (size_t p = tr.tail_text.find("<｜DSML｜ calls>"); p != std::string::npos)
                consider(p, p + std::strlen("<｜DSML｜ calls>"), 1);
            if (size_t p = tr.tail_text.find("</｜DSML｜ calls>"); p != std::string::npos)
                consider(p, p + std::strlen("</｜DSML｜ calls>"), 2);
            if (size_t p = tr.tail_text.find("<｜DSML｜ invoke"); p != std::string::npos) {
                size_t gt = tr.tail_text.find('>', p);
                if (gt != std::string::npos) consider(p, gt + 1, 3);
            }
            if (size_t p = tr.tail_text.find("</｜DSML｜ invoke>"); p != std::string::npos)
                consider(p, p + std::strlen("</｜DSML｜ invoke>"), 4);
            if (size_t p = tr.tail_text.find("<｜DSML｜ parameter"); p != std::string::npos) {
                size_t gt = tr.tail_text.find('>', p);
                if (gt != std::string::npos) consider(p, gt + 1, 5);
            }
            if (size_t p = tr.tail_text.find("</｜DSML｜ parameter>"); p != std::string::npos)
                consider(p, p + std::strlen("</｜DSML｜ parameter>"), 6);

            if (kind == 0) break;
            if (kind == 1) {
                tr.in_calls = true;
            } else if (kind == 2) {
                tr.active_tool_idx = -1;
                tr.next_param_idx = 0;
                tr.in_calls = false;
                tr.in_param_value = false;
            } else if (kind == 3) {
                const std::string tag = tr.tail_text.substr(best_pos, best_end - best_pos);
                const size_t np = tag.find("name=\"");
                const size_t nq = (np != std::string::npos) ? tag.find('"', np + 6) : std::string::npos;
                if (np != std::string::npos && nq != std::string::npos) {
                    const std::string tname = tag.substr(np + 6, nq - (np + 6));
                    auto it = tool_name_to_idx_.find(tname);
                    tr.active_tool_idx = (it != tool_name_to_idx_.end()) ? it->second : -1;
                    tr.next_param_idx = 0;
                    tr.in_calls = true;
                    tr.in_param_value = false;
                }
            } else if (kind == 4) {
                tr.active_tool_idx = -1;
                tr.next_param_idx = 0;
                tr.in_param_value = false;
            } else if (kind == 5) {
                tr.in_param_value = true;
            } else if (kind == 6) {
                tr.in_param_value = false;
                if (tr.active_tool_idx >= 0) ++tr.next_param_idx;
            }
            tr.tail_text.erase(0, best_end);
        }
        if (tr.tail_text.size() > 512) tr.tail_text.erase(0, tr.tail_text.size() - 256);
    }

    // Propose deterministic DSML continuation tokens (2..max_k); returns drafted count (0 if none).
    int draft(
        const std::vector<int32_t>& hist,
        int32_t cur_tok,
        const DsmlDraftTracker& tr,
        int32_t eos_id,
        int max_rem,
        int max_k,
        std::vector<int32_t>& out,
        std::vector<float>& out_c
    ) const {
        out.clear();
        out_c.clear();
        if (!enabled_ || max_rem < 2 || max_k < 2) return 0;
        const int cap = std::min(max_rem, max_k);

        // Fast-path A: inside a known tool right after `<｜DSML｜ invoke name="T">` or `</｜DSML｜ parameter>` -> propose next param or invoke close!
        if (tr.active_tool_idx >= 0 && tr.active_tool_idx < static_cast<int>(tools_.size()) && !tr.in_param_value) {
            const auto& ts = tools_[tr.active_tool_idx];
            const bool at_open = (tr.next_param_idx == 0 && !ts.invoke_open_tail.empty() && ends_with(hist, cur_tok, ts.invoke_open_tail));
            const bool at_pclose = (!param_close_toks_.empty() && ends_with(hist, cur_tok, param_close_toks_));
            if (at_open || at_pclose) {
                const std::vector<int32_t>* seq = nullptr;
                if (tr.next_param_idx >= 0 && tr.next_param_idx < static_cast<int>(ts.params.size())) {
                    seq = &ts.params[tr.next_param_idx].open_seq;
                } else if (!ts.invoke_close_seq.empty()) {
                    seq = &ts.invoke_close_seq;
                }
                if (seq && seq->size() >= 2) {
                    const int n = std::min<int>(cap, static_cast<int>(seq->size()));
                    for (int i = 0; i < n; ++i) {
                        const int32_t tk = (*seq)[i];
                        out.push_back(tk);
                        out_c.push_back(std::max(0.70f, 0.96f - 0.02f * i));
                        if (tk == eos_id) break;
                    }
                    if (out.size() >= 2) return static_cast<int>(out.size());
                    out.clear(); out_c.clear();
                }
            }
        }

        // Fast-path B: walk Token-ID Trie from longest matching suffix (len 6 down to 2, or 1 for dsml_tok_id_)
        const int hlen = static_cast<int>(hist.size());
        const int max_suf = std::min(16, hlen + 1);
        const int min_suf = (cur_tok == dsml_tok_id_ && dsml_tok_id_ >= 0) ? 1 : 2;
        for (int slen = max_suf; slen >= min_suf; --slen) {
            int node = 0;
            bool ok = true;
            for (int i = 0; i < slen; ++i) {
                const int32_t tk = (i == slen - 1) ? cur_tok : hist[hlen - (slen - 1) + i];
                const int nxt = find_child(node, tk);
                if (nxt < 0) { ok = false; break; }
                node = nxt;
            }
            if (!ok) continue;
            // Follow deterministic (single-child) chain from `node`!
            int cur = node;
            while (static_cast<int>(out.size()) < cap && nodes_[cur].children.size() == 1) {
                const auto& ch = nodes_[cur].children[0];
                out.push_back(ch.first);
                out_c.push_back(std::max(0.75f, 0.97f - 0.015f * static_cast<float>(out.size() - 1)));
                cur = ch.second;
                if (ch.first == eos_id) break;
            }
            if (out.size() >= 2) return static_cast<int>(out.size());
            out.clear();
            out_c.clear();
        }
        return 0;
    }

    // V9-16: Single-step Suffix -> DsmlTrie chaining!
    // When Suffix drafts the tail of a parameter value including `</｜DSML｜ parameter>` with room left (< cap),
    // immediately append the next schema parameter open header (or invoke close tag) in the SAME verify step!
    int chain_after_suffix(
        const DsmlDraftTracker& tr,
        int32_t eos_id,
        int max_rem,
        int max_k,
        std::vector<int32_t>& io_drafts,
        std::vector<float>& io_confs
    ) const {
        if (!enabled_ || io_drafts.empty() || param_close_toks_.empty()) return 0;
        const int cap = std::min(max_rem, max_k);
        if (static_cast<int>(io_drafts.size()) >= cap) return 0;
        if (tr.active_tool_idx < 0 || tr.active_tool_idx >= static_cast<int>(tools_.size()) || !tr.in_param_value) return 0;
        if (io_drafts.back() == eos_id) return 0;
        const size_t pc_n = param_close_toks_.size();
        if (io_drafts.size() < pc_n) return 0;
        for (size_t i = 0; i < pc_n; ++i) {
            if (io_drafts[io_drafts.size() - pc_n + i] != param_close_toks_[i]) return 0;
        }
        const auto& ts = tools_[tr.active_tool_idx];
        const int nxt_p = tr.next_param_idx + 1;
        const std::vector<int32_t>* seq = nullptr;
        if (nxt_p >= 0 && nxt_p < static_cast<int>(ts.params.size())) {
            seq = &ts.params[nxt_p].open_seq;
        } else if (!ts.invoke_close_seq.empty()) {
            seq = &ts.invoke_close_seq;
        }
        if (!seq || seq->empty()) return 0;
        int added = 0;
        const float base_c = io_confs.empty() ? 0.85f : std::min(0.92f, io_confs.back());
        for (size_t i = 0; i < seq->size() && static_cast<int>(io_drafts.size()) < cap; ++i) {
            const int32_t tk = (*seq)[i];
            io_drafts.push_back(tk);
            io_confs.push_back(std::max(0.65f, base_c - 0.02f * static_cast<float>(i)));
            ++added;
            if (tk == eos_id) break;
        }
        return added;
    }

private:
    struct TrieNode {
        std::vector<std::pair<int32_t, int>> children;
    };

    int find_child(int node, int32_t tok) const {
        for (const auto& kv : nodes_[node].children) {
            if (kv.first == tok) return kv.second;
        }
        return -1;
    }

    void insert_seq(const std::vector<int32_t>& seq) {
        int cur = 0;
        for (int32_t tk : seq) {
            int nxt = find_child(cur, tk);
            if (nxt < 0) {
                nxt = static_cast<int>(nodes_.size());
                nodes_.push_back(TrieNode{});
                nodes_[cur].children.push_back({tk, nxt});
            }
            cur = nxt;
        }
    }

    static bool ends_with(const std::vector<int32_t>& hist, int32_t cur_tok, const std::vector<int32_t>& pat) {
        if (pat.empty() || pat.back() != cur_tok) return false;
        const size_t need = pat.size() - 1;
        if (hist.size() < need) return false;
        for (size_t i = 0; i < need; ++i) {
            if (hist[hist.size() - need + i] != pat[i]) return false;
        }
        return true;
    }

    bool enabled_ = false;
    int32_t dsml_tok_id_ = -1;
    std::vector<TrieNode> nodes_;
    std::vector<ToolSpec> tools_;
    std::unordered_map<std::string, int> tool_name_to_idx_;
    std::vector<int32_t> param_close_toks_;
    std::vector<int32_t> invoke_close_toks_;
};

// ============================================================================
// V9-16a: SharedSessionSymbolCorpus — Thread-safe 64K-token cross-subagent
// ring corpus for zero-GPU-cost symbol / path / code drafting across swarm slots.
// Mode-salt isolated (normal vs Unbound) and requires >= 5-token exact match!
// ============================================================================
class SharedSessionSymbolCorpus {
public:
    static constexpr int kCap = 65536;
    static constexpr int kMask = 65535;
    static constexpr int kBuckets = 65536;

    static SharedSessionSymbolCorpus& global() {
        static SharedSessionSymbolCorpus inst;
        return inst;
    }

    SharedSessionSymbolCorpus() : ring_(kCap, -1), salt_(kCap, 0ULL), prev4_(kCap, -1), head4_(kBuckets, -1) {}

    void reset() {
        std::lock_guard<std::mutex> lk(mu_);
        std::fill(ring_.begin(), ring_.end(), -1);
        std::fill(salt_.begin(), salt_.end(), 0ULL);
        std::fill(prev4_.begin(), prev4_.end(), -1);
        std::fill(head4_.begin(), head4_.end(), -1);
        write_seq_ = 0;
    }

    void append_span(const int32_t* toks, size_t n, uint64_t mode_salt = 0ULL) {
        if (!toks || n == 0) return;
        static const bool off = (std::getenv("NEFON_DSV41_NO_SHARED_CORPUS") && std::getenv("NEFON_DSV41_NO_SHARED_CORPUS")[0] == '1');
        if (off) return;
        std::lock_guard<std::mutex> lk(mu_);
        const size_t start = (n > static_cast<size_t>(kCap / 2)) ? (n - static_cast<size_t>(kCap / 2)) : 0;
        for (size_t i = start; i < n; ++i) {
            const int64_t seq = write_seq_++;
            const int slot = static_cast<int>(seq & kMask);
            ring_[slot] = toks[i];
            salt_[slot] = mode_salt;
            prev4_[slot] = -1;
            if (seq >= 3) {
                const int s0 = static_cast<int>((seq - 3) & kMask);
                const int s1 = static_cast<int>((seq - 2) & kMask);
                const int s2 = static_cast<int>((seq - 1) & kMask);
                if (salt_[s0] == mode_salt && salt_[s1] == mode_salt && salt_[s2] == mode_salt) {
                    const uint32_t b = hash4(ring_[s0], ring_[s1], ring_[s2], toks[i]);
                    prev4_[slot] = head4_[b];
                    head4_[b] = static_cast<int>(seq);
                }
            }
        }
    }

    // Query >= min_match (default 5) exact token suffix ending at `cur_tok` for `mode_salt`.
    int draft(
        const std::vector<int32_t>& hist, int32_t cur_tok, int32_t eos_id,
        int want_k, uint64_t mode_salt,
        std::vector<int32_t>& out, std::vector<float>& out_c,
        int min_match = 5
    ) const {
        out.clear();
        out_c.clear();
        const int n = static_cast<int>(hist.size());
        if (n < std::max(4, min_match - 1) || want_k < 2) return 0;
        static const bool off = (std::getenv("NEFON_DSV41_NO_SHARED_CORPUS") && std::getenv("NEFON_DSV41_NO_SHARED_CORPUS")[0] == '1');
        if (off) return 0;

        std::lock_guard<std::mutex> lk(mu_);
        if (write_seq_ < 8) return 0;
        const int64_t min_valid_seq = std::max<int64_t>(0, write_seq_ - kCap + 32);
        const uint32_t b = hash4(hist[n - 3], hist[n - 2], hist[n - 1], cur_tok);
        int64_t best_seq = -1;
        int best_len = 0;
        int probes = 0;
        for (int p32 = head4_[b]; p32 >= 3 && probes < 24; ++probes) {
            // Reconstruct 64-bit sequence number from wrapped 32-bit low bits
            int64_t seq = (write_seq_ & ~int64_t(0x7FFFFFFFULL)) | static_cast<uint32_t>(p32);
            if (seq >= write_seq_) seq -= (int64_t(1) << 31);
            if (seq < min_valid_seq + 4 || seq >= write_seq_ - 2) break;
            const int slot = static_cast<int>(seq & kMask);
            const int nxt_p32 = prev4_[slot];
            p32 = nxt_p32;
            if (salt_[slot] != mode_salt || ring_[slot] != cur_tok) continue;
            if (ring_[(seq - 1) & kMask] != hist[n - 1] ||
                ring_[(seq - 2) & kMask] != hist[n - 2] ||
                ring_[(seq - 3) & kMask] != hist[n - 3]) continue;
            int ml = 4;
            const int lim = std::min<int>({32, n + 1, static_cast<int>(seq - min_valid_seq + 1)});
            while (ml < lim && salt_[(seq - ml) & kMask] == mode_salt &&
                   ring_[(seq - ml) & kMask] == hist[n - ml]) {
                ++ml;
            }
            if (ml >= min_match && ml > best_len && salt_[(seq + 1) & kMask] == mode_salt) {
                best_len = ml;
                best_seq = seq;
                if (best_len >= 12) break;
            }
        }
        if (best_seq < 0 || best_len < min_match) return 0;
        const int take_k = std::min({want_k, 6, static_cast<int>(write_seq_ - 1 - best_seq)});
        const float base_c = (best_len >= 8) ? 0.92f : 0.85f;
        for (int j = 1; j <= take_k; ++j) {
            if (salt_[(best_seq + j) & kMask] != mode_salt) break;
            const int32_t tk = ring_[(best_seq + j) & kMask];
            if (tk < 0) break;
            out.push_back(tk);
            out_c.push_back(std::max(0.55f, base_c - 0.02f * static_cast<float>(j - 1)));
            if (tk == eos_id) break;
        }
        if (static_cast<int>(out.size()) < 2) { out.clear(); out_c.clear(); return 0; }
        return best_len;
    }

private:
    static inline uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
        uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B185EBCA87ULL;
        x ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xC2B2AE3D27D4EB4FULL;
        x ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x165667B19E3779F9ULL;
        x ^= static_cast<uint64_t>(static_cast<uint32_t>(d)) * 0x85EBCA77C2B2AE63ULL;
        return static_cast<uint32_t>((x ^ (x >> 32)) & (kBuckets - 1));
    }

    mutable std::mutex mu_;
    int64_t write_seq_ = 0;
    std::vector<int32_t> ring_;
    std::vector<uint64_t> salt_;
    std::vector<int32_t> prev4_;
    std::vector<int32_t> head4_;
};

// ============================================================================
// V9-16b: TokenSuffixAutomaton — O(1) Online Token-ID Suffix Automaton (SAM)
// Zero-collision, zero-probe-cutoff exact longest-suffix matcher over trailing
// 32K tokens (O(1) open-addressed root table + 2-slot inline edges + flat arena).
// ============================================================================
class TokenSuffixAutomaton {
public:
    static constexpr int kMaxWindow = 32768;
    static constexpr int kRootCap = 16384; // power of 2 >= max unique tokens in 32K window
    static constexpr int kRootMask = kRootCap - 1;

    struct State {
        int32_t len = 0;
        int32_t link = -1;
        int32_t end1 = -1; // most recent occurrence index in hist
        int32_t end2 = -1; // previous occurrence index (< end1)
        int32_t tok0 = -1, nxt0 = -1;
        int32_t tok1 = -1, nxt1 = -1;
        int32_t edge_head = -1;
    };
    struct Edge {
        int32_t tok = -1;
        int32_t nxt = -1;
        int32_t prev = -1;
    };

    void clear() {
        states_.clear();
        edges_.clear();
        root_tok_.clear();
        root_nxt_.clear();
        last_ = 0;
        count_ = 0;
    }

    void init(size_t reserve_toks) {
        clear();
        const size_t cap = std::min<size_t>(kMaxWindow, std::max<size_t>(64, reserve_toks));
        states_.reserve(cap * 2 + 4);
        edges_.reserve(cap / 2 + 16);
        root_tok_.assign(kRootCap, -1);
        root_nxt_.assign(kRootCap, -1);
        states_.push_back(State{});
        last_ = 0;
        count_ = 0;
    }

    bool active() const noexcept { return !states_.empty(); }

    void extend(int32_t tok, int hist_pos) {
        if (tok < 0) return;
        if (states_.empty()) init(1024);
        if (count_ >= kMaxWindow) {
            // Sliding rebuild keeping trailing kMaxWindow / 2 tokens is handled by caller if needed;
            // cap gracefully only if caller didn't rebuild.
            return;
        }
        ++count_;
        const int cur = static_cast<int>(states_.size());
        State sc{};
        sc.len = states_[last_].len + 1;
        sc.end1 = hist_pos;
        states_.push_back(sc);

        int p = last_;
        while (p >= 0 && get_edge(p, tok) < 0) {
            set_edge(p, tok, cur);
            p = states_[p].link;
        }
        if (p < 0) {
            states_[cur].link = 0;
        } else {
            const int q = get_edge(p, tok);
            if (states_[p].len + 1 == states_[q].len) {
                states_[cur].link = q;
            } else {
                const int clone = static_cast<int>(states_.size());
                State cl = states_[q];
                cl.len = states_[p].len + 1;
                // Copy q's overflow arena chain so mutating clone never mutates q
                if (states_[q].edge_head >= 0) {
                    int new_head = -1;
                    for (int ei = states_[q].edge_head; ei >= 0; ei = edges_[ei].prev) {
                        const int nei = static_cast<int>(edges_.size());
                        edges_.push_back(Edge{edges_[ei].tok, edges_[ei].nxt, new_head});
                        new_head = nei;
                    }
                    cl.edge_head = new_head;
                }
                states_.push_back(cl);
                while (p >= 0 && get_edge(p, tok) == q) {
                    set_edge(p, tok, clone);
                    p = states_[p].link;
                }
                states_[q].link = clone;
                states_[cur].link = clone;
            }
        }
        // Refresh recent occurrence indices up 6 suffix-link hops so matched suffixes prefer fresh context
        for (int u = states_[cur].link, h = 0; u > 0 && h < 6; u = states_[u].link, ++h) {
            if (states_[u].end1 != hist_pos) {
                states_[u].end2 = states_[u].end1;
                states_[u].end1 = hist_pos;
            }
        }
        last_ = cur;
    }

    // Exact O(W) longest-suffix query over trailing W <= 48 tokens ending at `cur_tok`.
    // Guarantees out_pos < n - 1 so hist[out_pos + 1] is always a valid continuation token!
    bool query_longest(const std::vector<int32_t>& hist, int32_t cur_tok, int& out_pos, int& out_len) const noexcept {
        out_pos = -1;
        out_len = 0;
        const int n = static_cast<int>(hist.size());
        if (states_.size() <= 1 || n < 2 || cur_tok < 0) return false;
        const int tail_n = std::min(47, n);
        int u = 0;
        int l = 0;
        for (int i = n - tail_n; i < n; ++i) {
            const int32_t tk = hist[i];
            int nxt = get_edge(u, tk);
            while (u > 0 && nxt < 0) {
                u = states_[u].link;
                l = states_[u].len;
                nxt = get_edge(u, tk);
            }
            if (nxt >= 0) { u = nxt; ++l; }
            else { u = 0; l = 0; }
        }
        int nxt = get_edge(u, cur_tok);
        while (u > 0 && nxt < 0) {
            u = states_[u].link;
            l = states_[u].len;
            nxt = get_edge(u, cur_tok);
        }
        if (nxt < 0) return false;
        u = nxt;
        ++l;
        while (u > 0 && l >= 2) {
            int p = states_[u].end1;
            if (p >= n - 1) p = states_[u].end2;
            if (p >= l - 1 && p < n - 1 && hist[p] == cur_tok) {
                out_pos = p;
                out_len = l;
                return true;
            }
            u = states_[u].link;
            l = states_[u].len;
        }
        return false;
    }

    int size_tokens() const noexcept { return count_; }

private:
    static inline uint32_t hash_tok(int32_t tok) noexcept {
        uint32_t x = static_cast<uint32_t>(tok) * 0x9E3779B1u;
        return (x ^ (x >> 15)) & kRootMask;
    }

    int get_edge(int u, int32_t tok) const noexcept {
        if (u == 0) {
            uint32_t idx = hash_tok(tok);
            for (int pr = 0; pr < kRootCap; ++pr) {
                const int32_t kt = root_tok_[idx];
                if (kt == tok) return root_nxt_[idx];
                if (kt < 0) return -1;
                idx = (idx + 1) & kRootMask;
            }
            return -1;
        }
        const State& s = states_[u];
        if (s.tok0 == tok) return s.nxt0;
        if (s.tok1 == tok) return s.nxt1;
        for (int ei = s.edge_head; ei >= 0; ei = edges_[ei].prev) {
            if (edges_[ei].tok == tok) return edges_[ei].nxt;
        }
        return -1;
    }

    void set_edge(int u, int32_t tok, int nxt) {
        if (u == 0) {
            uint32_t idx = hash_tok(tok);
            for (int pr = 0; pr < kRootCap; ++pr) {
                const int32_t kt = root_tok_[idx];
                if (kt == tok || kt < 0) {
                    root_tok_[idx] = tok;
                    root_nxt_[idx] = nxt;
                    return;
                }
                idx = (idx + 1) & kRootMask;
            }
            return;
        }
        State& s = states_[u];
        if (s.tok0 == tok || s.tok0 < 0) { s.tok0 = tok; s.nxt0 = nxt; return; }
        if (s.tok1 == tok || s.tok1 < 0) { s.tok1 = tok; s.nxt1 = nxt; return; }
        for (int ei = s.edge_head; ei >= 0; ei = edges_[ei].prev) {
            if (edges_[ei].tok == tok) { edges_[ei].nxt = nxt; return; }
        }
        const int nei = static_cast<int>(edges_.size());
        edges_.push_back(Edge{tok, nxt, s.edge_head});
        states_[u].edge_head = nei;
    }

    int last_ = 0;
    int count_ = 0;
    std::vector<State> states_;
    std::vector<Edge> edges_;
    std::vector<int32_t> root_tok_;
    std::vector<int32_t> root_nxt_;
};

// ============================================================================
// WorkspaceSymbolMatcher: O(1) TokenSuffixAutomaton + 131K-window session
// suffix matcher + cross-subagent SharedSessionSymbolCorpus fallback.
// ============================================================================
struct WorkspaceSymbolMatcher {
    enum { kWin = 131072, kMask3 = 131071, kMask2 = 65535, kMask8 = 65535 };
    std::vector<int32_t> hist;
    std::vector<int32_t> head3;
    std::vector<int32_t> prev3;
    std::vector<int32_t> head2;
    std::vector<int32_t> prev2;
    std::vector<int32_t> head8;
    std::vector<int32_t> prev8;
    TokenSuffixAutomaton sam;
    bool sam_enabled = true;
    uint64_t mode_salt = 0ULL;
    bool enabled = false;
    int min_n = 4;
    int max_k = 7;
    int wide_max_k = 31;
    bool wide_enabled = true;
    int full_copy_streak = 0;
    int cooldown = 0;
    int last_hit = 0;

    static inline uint32_t h8(const int32_t* tail7, int32_t cur) noexcept {
        uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(cur)) * 0x9E3779B185EBCA87ULL;
        for (int i = 0; i < 7; ++i) {
            x ^= static_cast<uint64_t>(static_cast<uint32_t>(tail7[i])) + 0x9E3779B185EBCA87ULL + (x << 6) + (x >> 2);
            x *= 0xBF58476D1CE4E5B9ULL;
        }
        return static_cast<uint32_t>((x ^ (x >> 32)) & kMask8);
    }

    static inline uint32_t h3(int32_t a, int32_t b, int32_t c) noexcept {
        uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B185EBCA87ULL;
        x ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xC2B2AE3D27D4EB4FULL;
        x ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x165667B19E3779F9ULL;
        return static_cast<uint32_t>((x ^ (x >> 32)) & kMask3);
    }

    static inline uint32_t h2(int32_t a, int32_t b) noexcept {
        uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B185EBCA87ULL;
        x ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xC2B2AE3D27D4EB4FULL;
        return static_cast<uint32_t>((x ^ (x >> 32)) & kMask2);
    }

    void init(const std::vector<int32_t>& prompt, bool en, uint64_t salt = 0ULL) {
        enabled = en;
        mode_salt = salt;
        hist.clear(); prev3.clear(); prev2.clear(); prev8.clear();
        sam.clear();
        cooldown = 0; last_hit = 0; full_copy_streak = 0;
        if (!en) return;
        if (const char* ns = std::getenv("NEFON_DSV41_NO_SAM_DRAFT"); ns && ns[0] == '1') {
            sam_enabled = false;
        }
        if (const char* mn = std::getenv("NEFON_DSV41_SUFFIX_MIN_N"); mn && mn[0] != '\0') {
            min_n = std::atoi(mn);
            if (min_n <= 0) { enabled = false; return; }
            min_n = std::clamp(min_n, 2, 12);
        }
        if (const char* mk = std::getenv("NEFON_DSV41_SUFFIX_MAX_K"); mk && mk[0] >= '1' && mk[0] <= '9') {
            max_k = std::clamp(std::atoi(mk), 2, 31);
        }
        if (const char* wc = std::getenv("NEFON_DSV41_WIDECOPY"); wc && wc[0] == '0') {
            wide_enabled = false;
        }
        if (const char* wmk = std::getenv("NEFON_DSV41_WIDECOPY_MAX_K"); wmk && wmk[0] >= '1' && wmk[0] <= '9') {
            wide_max_k = std::clamp(std::atoi(wmk), max_k, 31);
        }
        head3.assign(kMask3 + 1, -1);
        head2.assign(kMask2 + 1, -1);
        head8.assign(kMask8 + 1, -1);
        const size_t start = (prompt.size() > static_cast<size_t>(kWin)) ? (prompt.size() - kWin) : 0;
        const size_t n_keep = prompt.size() - start;
        const size_t cap = n_keep + 1024;
        hist.reserve(cap);
        prev3.reserve(cap);
        prev2.reserve(cap);
        prev8.reserve(cap);
        const size_t sam_rel_start = (n_keep > static_cast<size_t>(TokenSuffixAutomaton::kMaxWindow - 2048))
            ? (n_keep - static_cast<size_t>(TokenSuffixAutomaton::kMaxWindow - 2048))
            : 0;
        if (sam_enabled) {
            sam.init((n_keep - sam_rel_start) + 1024);
        }
        for (size_t i = start; i < prompt.size(); ++i) {
            push_internal(prompt[i], (i - start) >= sam_rel_start);
        }
    }

    void push_internal(int32_t tok, bool feed_sam) {
        if (!enabled) return;
        const int idx = static_cast<int>(hist.size());
        hist.push_back(tok);
        prev3.push_back(-1);
        prev2.push_back(-1);
        prev8.push_back(-1);
        if (idx >= 1) {
            const uint32_t b2 = h2(hist[idx - 1], tok);
            prev2[idx] = head2[b2];
            head2[b2] = idx;
        }
        if (idx >= 2) {
            const uint32_t b3 = h3(hist[idx - 2], hist[idx - 1], tok);
            prev3[idx] = head3[b3];
            head3[b3] = idx;
        }
        if (idx >= 7) {
            const uint32_t b8 = h8(&hist[idx - 7], tok);
            prev8[idx] = head8[b8];
            head8[b8] = idx;
        }
        if (sam_enabled && feed_sam) {
            if (sam.size_tokens() >= TokenSuffixAutomaton::kMaxWindow) {
                // Rebuild SAM cleanly over trailing 16K tokens so active generation always stays in O(1) SAM window
                const int keep = TokenSuffixAutomaton::kMaxWindow / 2;
                const int s0 = std::max(0, static_cast<int>(hist.size()) - keep);
                sam.init(static_cast<size_t>(keep + 2048));
                for (int j = s0; j <= idx; ++j) sam.extend(hist[j], j);
            } else {
                sam.extend(tok, idx);
            }
        }
    }

    void push(int32_t tok) {
        push_internal(tok, true);
    }

    void record_outcome(int drafted_k, int accepted_k, bool allow_wide) {
        last_hit = (accepted_k > 0) ? (accepted_k + 1) : 0;
        if (!allow_wide || !wide_enabled || drafted_k <= 0) {
            full_copy_streak = 0;
            return;
        }
        if (drafted_k >= 5 && accepted_k == drafted_k) {
            full_copy_streak = std::min(full_copy_streak + 1, 6);
        } else if (drafted_k >= 11 && accepted_k * 4 >= drafted_k * 3) {
            // Preserve current wide tier across isolated 1-2 token edits inside a verbatim copy block
            full_copy_streak = std::max(full_copy_streak, 1);
        } else {
            full_copy_streak = 0;
        }
    }

    int effective_wide_k(bool allow_wide) const noexcept {
        if (!allow_wide || !wide_enabled || full_copy_streak <= 0) return max_k;
        // Aligned to exact tp4_graph_bucket M={8,12,16,24,32} -> K={7,11,15,23,31} (zero padding!)
        static constexpr int kLadder[5] = {7, 11, 15, 23, 31};
        const int idx = std::min(full_copy_streak, 4);
        return std::min(wide_max_k, std::max(max_k, kLadder[idx]));
    }

    int draft(
        int32_t cur_tok, int32_t eos_id, int max_rem,
        std::vector<int32_t>& out, std::vector<float>& out_c,
        bool in_param_value = false,
        bool allow_wide = false
    ) {
        out.clear(); out_c.clear();
        if (!enabled || cooldown > 0 || max_rem < 2) {
            if (cooldown > 0) --cooldown;
            return 0;
        }
        const int n = static_cast<int>(hist.size());
        if (n < 3) return 0;
        const int eff_cap_k = effective_wide_k(allow_wide);
        const int want_k = std::min(eff_cap_k, max_rem);

        // 0a. V9-16: O(1) Online TokenSuffixAutomaton exact longest-suffix query (0 probe limit, 0 hash collisions!)
        int best_p = -1, best_len = 0;
        if (sam_enabled && sam.active()) {
            int sp = -1, sl = 0;
            if (sam.query_longest(hist, cur_tok, sp, sl) && sp >= 0 && sp < n - 1) {
                best_p = sp;
                best_len = sl;
            }
        }

        // 0b. O(1) 8-gram index lookup over full 131K window (covers positions > 32K outside SAM window)
        if (best_len < 16 && n >= 8 && !head8.empty()) {
            const uint32_t b8 = h8(&hist[n - 7], cur_tok);
            int probes = 0;
            for (int p = head8[b8]; p >= 7 && probes < 16; p = prev8[p], ++probes) {
                if (p >= n - 1) continue;
                if (hist[p] != cur_tok) continue;
                bool eq = true;
                for (int j = 1; j < 8; ++j) {
                    if (hist[p - j] != hist[n - j]) { eq = false; break; }
                }
                if (!eq) continue;
                int ml = 8;
                const int lim = std::min({48, p, n - 1});
                while (ml < lim && hist[p - ml] == hist[n - ml]) ++ml;
                if (ml > best_len) {
                    best_len = ml;
                    best_p = p;
                    if (best_len >= 16) break;
                }
            }
        }

        // 1. Primary 3-gram lookup (skipped if 8-gram already found a >=12-token match)
        const int eff_min = in_param_value ? std::min(min_n, 3) : ((last_hit >= 3) ? std::max(3, min_n - 1) : min_n);
        if (best_len < 12 && n >= 4) {
            const uint32_t b = h3(hist[n - 2], hist[n - 1], cur_tok);
            int probes = 0;
            for (int p = head3[b]; p >= 2 && probes < 32; p = prev3[p], ++probes) {
                if (p >= n - 1) continue;
                if (hist[p] != cur_tok || hist[p - 1] != hist[n - 1] || hist[p - 2] != hist[n - 2]) continue;
                int ml = 3;
                const int lim = std::min({24, p, n - 1});
                while (ml < lim && hist[p - ml] == hist[n - ml]) ++ml;
                if (ml > best_len) {
                    best_len = ml;
                    best_p = p;
                    if (best_len >= 12) break;
                }
            }
        }
        // 2. Inside DSML parameter values (file paths / old_str / symbols), allow 2-gram fallback!
        if ((best_p < 0 || best_len < eff_min) && in_param_value && n >= 3) {
            const uint32_t b2 = h2(hist[n - 1], cur_tok);
            int probes = 0;
            for (int p = head2[b2]; p >= 1 && probes < 20; p = prev2[p], ++probes) {
                if (p >= n - 1) continue;
                if (hist[p] != cur_tok || hist[p - 1] != hist[n - 1]) continue;
                int ml = 2;
                const int lim = std::min({16, p, n - 1});
                while (ml < lim && hist[p - ml] == hist[n - ml]) ++ml;
                if (ml > best_len) {
                    best_len = ml;
                    best_p = p;
                    if (best_len >= 6) break;
                }
            }
            if (best_p < 0 || best_len < 2) return 0;
        } else if (best_p < 0 || best_len < eff_min) {
            // 3. MuseDraftEcho weighted consensus fallback for EN/VI prose (match_len^2 voting over 3-gram hits)
            static const bool prose_echo_on = !(std::getenv("NEFON_DSV41_PROSE_ECHO") && std::getenv("NEFON_DSV41_PROSE_ECHO")[0] == '0');
            if (!prose_echo_on || n < 4) return 0;
            const uint32_t b3 = h3(hist[n - 2], hist[n - 1], cur_tok);
            int32_t cand_tok[8] = {};
            float   cand_w[8]   = {};
            int     cand_cnt[8] = {};
            int     cand_pos[8] = {};
            int     cand_ml[8]  = {};
            int     n_cand = 0;
            float   tot_w = 0.0f;
            int     probes = 0;
            for (int p = head3[b3]; p >= 2 && probes < 24; p = prev3[p], ++probes) {
                if (p >= n - 1) continue;
                if (hist[p] != cur_tok || hist[p - 1] != hist[n - 1] || hist[p - 2] != hist[n - 2]) continue;
                int ml = 3;
                const int lim = std::min({24, p, n - 1});
                while (ml < lim && hist[p - ml] == hist[n - ml]) ++ml;
                const int32_t nxt = hist[p + 1];
                const float w = static_cast<float>(ml * ml);
                tot_w += w;
                int slot_i = -1;
                for (int ci = 0; ci < n_cand; ++ci) {
                    if (cand_tok[ci] == nxt) { slot_i = ci; break; }
                }
                if (slot_i < 0 && n_cand < 8) {
                    slot_i = n_cand++;
                    cand_tok[slot_i] = nxt;
                    cand_w[slot_i] = 0.0f;
                    cand_cnt[slot_i] = 0;
                    cand_pos[slot_i] = p;
                    cand_ml[slot_i] = ml;
                }
                if (slot_i >= 0) {
                    cand_w[slot_i] += w;
                    ++cand_cnt[slot_i];
                    if (ml > cand_ml[slot_i]) { cand_ml[slot_i] = ml; cand_pos[slot_i] = p; }
                }
            }
            int win = -1;
            for (int ci = 0; ci < n_cand; ++ci) {
                if (win < 0 || cand_w[ci] > cand_w[win]) win = ci;
            }
            if (win < 0 || tot_w <= 0.0f || cand_cnt[win] < 2 || (cand_w[win] / tot_w) < 0.78f) {
                // 4. V9-16: Cross-subagent SharedSessionSymbolCorpus fallback (>= 5-token exact match, mode_salt isolated!)
                return SharedSessionSymbolCorpus::global().draft(hist, cur_tok, eos_id, want_k, mode_salt, out, out_c, 5);
            }
            best_p = cand_pos[win];
            best_len = cand_ml[win];
        }

        // Only widen past max_k (7) on proven verbatim copy regions (best_len >= 8 && full_copy_streak >= 1)
        const int wide_allowed_k = (best_len >= 8 && full_copy_streak >= 1 && allow_wide && wide_enabled)
            ? eff_cap_k : max_k;
        const int take_k = std::min(want_k,
            (best_len >= 8 && full_copy_streak >= 1 && allow_wide && wide_enabled) ? wide_allowed_k
            : ((best_len >= 7 || last_hit >= 4) ? max_k
            : ((best_len >= 5) ? std::min(max_k, 6)
            : ((best_len >= 3) ? std::min(max_k, 5) : std::min(max_k, 4)))));
        const float base_conf = (best_len >= 8) ? 0.96f : ((best_len >= 5) ? 0.90f : ((best_len >= 3) ? 0.84f : 0.78f));
        for (int j = 1; j <= take_k && (best_p + j) < n; ++j) {
            const int32_t tk = hist[best_p + j];
            out.push_back(tk);
            out_c.push_back(std::max(0.55f, base_conf - 0.015f * (j - 1)));
            if (tk == eos_id) break;
        }
        if (static_cast<int>(out.size()) < 2) { out.clear(); out_c.clear(); return 0; }
        return best_len;
    }
};

} // namespace dsv41
} // namespace hf
