#pragma once

// Independent FP64 reference for the tiny synthetic checkpoint.  It consumes
// the dequantized values in nemochonk_synthetic_gguf.hpp, not nefon kernels.
#include "nemochonk_synthetic_gguf.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <limits>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace nemochonk_synthetic {

class Oracle {
    using D = double;
    struct GdpState { std::vector<D> conv, state; };
    struct MqaState { std::vector<D> k, v, ik; };
    const Model& m;
    int pos = 0;
    int dpos = 0;
    std::vector<GdpState> gs;
    std::vector<MqaState> ms;
    std::vector<D> mtp_hidden;

    static D sigmoid(D x) { return D(1) / (D(1) + std::exp(-x)); }
    static D silu(D x) { return x * sigmoid(x); }
    static D softplus(D x) { return std::max(x, D(0)) + std::log1p(std::exp(-std::fabs(x))); }
    static D act(D x) { const D c = std::max(D(16) * std::tanh(x / D(16)), D(0)); return c * c; }

    const Tensor& t(const std::string& n) const { return m.get(n); }
    const float* f(const std::string& n) const {
        const auto& z = t(n);
        if (z.type != kTypeF32) throw std::runtime_error("oracle expected F32 " + n);
        return z.values.data();
    }
    std::vector<D> linear(const std::string& n, const std::vector<D>& x) const {
        const auto& z = t(n);
        const int k = static_cast<int>(z.dims[0]);
        const int rows = z.dims.size() > 1 ? static_cast<int>(z.dims[1]) : 1;
        if (static_cast<int>(x.size()) != k) throw std::runtime_error("oracle linear mismatch " + n);
        std::vector<D> y(rows, D(0));
        for (int r = 0; r < rows; ++r) {
            D sum = 0;
            for (int j = 0; j < k; ++j) sum += D(z.values[static_cast<size_t>(r) * k + j]) * x[j];
            y[r] = sum;
        }
        return y;
    }
    std::vector<D> expert(const std::string& n, int e, const std::vector<D>& x) const {
        const auto& z = t(n);
        const int k = static_cast<int>(z.dims[0]);
        const int rows = static_cast<int>(z.dims[1]);
        D sum_y[1]; (void)sum_y;
        std::vector<D> y(rows, D(0));
        const size_t base = static_cast<size_t>(e) * rows * k;
        for (int r = 0; r < rows; ++r) {
            D sum = 0;
            for (int j = 0; j < k; ++j) sum += D(z.values[base + static_cast<size_t>(r) * k + j]) * x[j];
            y[r] = sum;
        }
        return y;
    }
    std::vector<D> rms(const std::vector<D>& x, const std::string& w, D eps) const {
        D mean = 0;
        for (D v : x) mean += v * v;
        mean /= x.size();
        const D scale = D(1) / std::sqrt(mean + eps);
        const float* ww = f(w);
        std::vector<D> y(x.size());
        for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * scale * ww[i];
        return y;
    }
    std::vector<D> ln(const std::vector<D>& x, const std::string& w,
                      const std::string& b, D eps) const {
        D mean = std::accumulate(x.begin(), x.end(), D(0)) / x.size();
        D var = 0;
        for (D v : x) { const D d = v - mean; var += d * d; }
        var /= x.size();
        const D scale = D(1) / std::sqrt(var + eps);
        const float* ww = f(w); const float* bb = f(b);
        std::vector<D> y(x.size());
        for (size_t i = 0; i < x.size(); ++i) y[i] = (x[i] - mean) * scale * ww[i] + bb[i];
        return y;
    }
    static void l2(std::vector<D>& x) {
        D sum = 0;
        for (D v : x) sum += v * v;
        const D scale = D(1) / std::sqrt(sum + D(1e-6));
        for (D& v : x) v *= scale;
    }
    std::vector<D> read(const std::string& p, const std::string& kind,
                        const std::string& norm, const std::vector<D>& streams) const {
        const float* rw = f(p + "hc_" + kind + "_read.weight");
        std::vector<D> sum(kHidden, D(0));
        for (int i = 0; i < kHidden; ++i)
            for (int s = 0; s < kStreams; ++s) sum[i] += rw[s] * streams[s * kHidden + i];
        return rms(sum, p + norm, D(1e-5));
    }
    void write(const std::string& p, const std::string& kind,
               const std::vector<D>& update, std::vector<D>& streams) {
        const float* mix = f(p + "hc_" + kind + "_mix.weight");
        const float* ww = f(p + "hc_" + kind + "_write.weight");
        const auto old = streams;
        for (int s = 0; s < kStreams; ++s)
            for (int i = 0; i < kHidden; ++i) {
                D v = ww[s] * update[i];
                for (int q = 0; q < kStreams; ++q) v += mix[s * kStreams + q] * old[q * kHidden + i];
                streams[s * kHidden + i] = v;
            }
    }

    std::vector<D> gdp(int l, const std::vector<D>& x) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const int groups = kGroups, d = kState, v = kValue, r = kHouseholder;
        auto q = linear(p + "attn_q.weight", x);
        auto k = linear(p + "attn_k.weight", x);
        auto val = linear(p + "attn_v.weight", x);
        auto gate = linear(p + "attn_gate.weight", x);
        auto alpha = linear(p + "ssm_alpha.weight", x);
        auto beta = linear(p + "ssm_beta.weight", x);
        std::vector<D> qkv = q;
        qkv.insert(qkv.end(), k.begin(), k.end());
        qkv.insert(qkv.end(), val.begin(), val.end());
        auto& st = gs[l];
        const int channels = kGDPChannels, history = kConv - 1;
        std::vector<D> window(static_cast<size_t>(kConv) * channels, D(0));
        for (int j = 0; j < history; ++j)
            std::copy(st.conv.begin() + j * channels, st.conv.begin() + (j + 1) * channels,
                      window.begin() + j * channels);
        std::copy(qkv.begin(), qkv.end(), window.begin() + history * channels);
        const float* cw = f(p + "ssm_conv1d.weight");
        std::vector<D> mixed(channels);
        for (int c = 0; c < channels; ++c) {
            D sum = 0;
            for (int j = 0; j < kConv; ++j) sum += cw[c * kConv + j] * window[j * channels + c];
            mixed[c] = silu(sum);
        }
        for (int j = 0; j < history; ++j)
            std::copy(window.begin() + (j + 1) * channels, window.begin() + (j + 2) * channels,
                      st.conv.begin() + j * channels);
        const float* a = f(p + "ssm_a.weight"); const float* dt = f(p + "ssm_dt.bias");
        const float* sn = f(p + "ssm_norm.weight");
        std::vector<D> out(groups * v, D(0));
        for (int g = 0; g < groups; ++g) {
            D gr = softplus(alpha[g] + dt[g]) * a[g];
            gr = std::max(D(-0.125), std::min(D(0), gr));
            D* s = st.state.data() + g * d * v;
            for (int i = 0; i < d * v; ++i) s[i] *= std::exp(gr);
            std::vector<D> qn(q.begin() + g * d, q.begin() + (g + 1) * d);
            // q is projected before convolution; use the convolved q part.
            for (int i = 0; i < d; ++i) qn[i] = mixed[g * d + i];
            l2(qn);
            for (int step = 0; step < r; ++step) {
                std::vector<D> kn(d);
                const size_t ko = groups * d + (step * groups + g) * d;
                for (int i = 0; i < d; ++i) kn[i] = mixed[ko + i];
                l2(kn);
                const D b = sigmoid(beta[step * groups + g]);
                const size_t vo = groups * d + groups * r * d + (step * groups + g) * v;
                for (int col = 0; col < v; ++col) {
                    D dot = 0;
                    for (int i = 0; i < d; ++i) dot += s[i * v + col] * kn[i];
                    const D e = b * (mixed[vo + col] - dot);
                    for (int i = 0; i < d; ++i) s[i * v + col] += kn[i] * e;
                }
            }
            for (int col = 0; col < v; ++col) {
                D sum = 0;
                for (int i = 0; i < d; ++i) sum += s[i * v + col] * qn[i];
                out[g * v + col] = sum / std::sqrt(D(d));
            }
        }
        for (size_t i = 0; i < out.size(); ++i) out[i] *= silu(gate[i]);
        for (int g = 0; g < groups; ++g) {
            D mean = 0;
            for (int j = 0; j < v; ++j) { D z = out[g * v + j]; mean += z * z; }
            mean /= v;
            const D scale = D(1) / std::sqrt(mean + D(1e-5));
            for (int j = 0; j < v; ++j) out[g * v + j] *= scale * sn[g * v + j];
        }
        return linear(p + "attn_output.weight", out);
    }

    std::vector<D> mqa(int l, const std::vector<D>& x) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const int nq = kQueryHeads, nkv = (l == 2 || l == 4 || l == kLayers) ? 1 : 0;
        const int dk = kKeyLength, dv = kKeyLength, di = kIndexerKeyLength, hi = kIndexerHeads;
        auto q = linear(p + "attn_q.weight", x);
        auto k = linear(p + "attn_k.weight", x);
        auto v = linear(p + "attn_v.weight", x);
        auto& st = ms[l];
        st.k.resize((pos + 1) * nkv * dk, D(0));
        st.v.resize((pos + 1) * nkv * dv, D(0));
        std::copy(k.begin(), k.end(), st.k.begin() + pos * nkv * dk);
        std::copy(v.begin(), v.end(), st.v.begin() + pos * nkv * dv);
        auto ik = linear(p + "indexer.attn_k.weight", x);
        ik = ln(ik, p + "indexer.k_norm.weight", p + "indexer.k_norm.bias", D(1e-6));
        st.ik.resize((pos + 1) * di, D(0));
        std::copy(ik.begin(), ik.end(), st.ik.begin() + pos * di);
        const int n = pos + 1;
        std::vector<int> chosen;
        if (n > kIndexerTopK) {
            auto qn = ln(x, p + "indexer.q_norm.weight", p + "indexer.q_norm.bias", D(1e-6));
            auto qi = linear(p + "indexer.attn_q_b.weight", qn);
            auto iw = linear(p + "indexer.proj.weight", x);
            for (D& z : iw) z /= std::sqrt(D(di * hi));
            std::vector<std::pair<D, int>> scores;
            for (int past = 0; past < n; ++past) {
                D score = 0;
                for (int h = 0; h < hi; ++h) {
                    D dot = 0;
                    for (int j = 0; j < di; ++j) dot += qi[h * di + j] * st.ik[past * di + j];
                    score += std::max(dot, D(0)) * iw[h];
                }
                scores.emplace_back(score, past);
            }
            std::sort(scores.begin(), scores.end(), [](const auto& a, const auto& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            for (int j = 0; j < kIndexerTopK; ++j) chosen.push_back(scores[j].second);
        }
        std::vector<D> att(nq * dv, D(0));
        for (int h = 0; h < nq; ++h) {
            std::vector<int> ids = chosen.empty() ? std::vector<int>(n) : chosen;
            if (chosen.empty()) std::iota(ids.begin(), ids.end(), 0);
            std::vector<D> pr(ids.size());
            D mx = -std::numeric_limits<D>::infinity();
            for (size_t j = 0; j < ids.size(); ++j) {
                D dot = 0;
                for (int d = 0; d < dk; ++d) dot += q[h * dk + d] * st.k[(ids[j] * nkv) * dk + d];
                pr[j] = dot / std::sqrt(D(dk)); mx = std::max(mx, pr[j]);
            }
            D sum = 0;
            for (D& z : pr) { z = std::exp(z - mx); sum += z; }
            for (size_t j = 0; j < pr.size(); ++j) {
                pr[j] /= sum;
                for (int d = 0; d < dv; ++d) att[h * dv + d] += pr[j] * st.v[ids[j] * dv + d];
            }
        }
        return linear(p + "attn_output.weight", att);
    }

    std::vector<D> moe(int l, const std::vector<D>& shared_input, const std::vector<D>& routed) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto router = linear(p + "ffn_gate_inp.weight", routed);
        auto latent = linear(p + "ffn_latent_down.weight", routed);
        const float* b = f(p + "exp_probs_b.bias");
        std::vector<D> probs(router.size());
        for (size_t i = 0; i < router.size(); ++i) probs[i] = sigmoid(router[i]);
        std::vector<int> order(router.size()); std::iota(order.begin(), order.end(), 0);
        // Synthetic checkpoint uses router_bias_space=logit.
        std::sort(order.begin(), order.end(), [&](int a, int c) {
            const D sa = router[a] + b[a], sc = router[c] + b[c];
            return sa != sc ? sa > sc : a < c;
        });
        std::vector<D> w(kTopK); D sum = 0;
        for (int j = 0; j < kTopK; ++j) { w[j] = probs[order[j]]; sum += w[j]; }
        sum = std::max(sum, D(6.103515625e-5));
        for (D& z : w) z = z / sum * D(3.16);
        std::vector<D> routed_out(latent.size(), D(0));
        for (int j = 0; j < kTopK; ++j) {
            auto up = expert(p + "ffn_up_exps.weight", order[j], latent);
            for (D& z : up) z = act(z);
            auto down = expert(p + "ffn_down_exps.weight", order[j], up);
            for (size_t i = 0; i < down.size(); ++i) routed_out[i] += w[j] * down[i];
        }
        routed_out = rms(routed_out, p + "ffn_routed_norm.weight", D(1e-5));
        auto projected = linear(p + "ffn_latent_up.weight", routed_out);
        auto su = linear(p + "ffn_up_shexp.weight", shared_input);
        for (D& z : su) z = act(z);
        auto shared = linear(p + "ffn_down_shexp.weight", su);
        for (size_t i = 0; i < shared.size(); ++i) shared[i] += projected[i];
        return shared;
    }

public:
    std::vector<D> logits, hidden;
    const std::vector<D>& mtp_hidden_state() const { return mtp_hidden; }
    explicit Oracle(const Model& model) : m(model), gs(kLayers), ms(kLayers + 1) {
        for (int l = 0; l < kLayers; ++l) {
            if (l == 2 || l == 4) continue;
            gs[l].conv.assign((kConv - 1) * kGDPChannels, D(0));
            gs[l].state.assign(kGroups * kState * kValue, D(0));
        }
    }
    void reset() {
        pos = 0; logits.clear(); hidden.clear();
        for (auto& s : gs) { s.conv.clear(); s.state.clear(); }
        for (auto& s : ms) { s.k.clear(); s.v.clear(); s.ik.clear(); }
        for (int l = 0; l < kLayers; ++l) if (l != 2 && l != 4) {
            gs[l].conv.assign((kConv - 1) * kGDPChannels, D(0));
            gs[l].state.assign(kGroups * kState * kValue, D(0));
        }
    }
    void forward(int64_t token) {
        const auto& emb_t = t("token_embd.weight");
        std::vector<D> emb(kHidden);
        for (int i = 0; i < kHidden; ++i) emb[i] = emb_t.values[token * kHidden + i];
        std::vector<D> streams(kStreams * kHidden);
        for (int s = 0; s < kStreams; ++s) std::copy(emb.begin(), emb.end(), streams.begin() + s * kHidden);
        for (int l = 0; l < kLayers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto cur = read(p, "attn", "attn_norm.weight", streams);
            std::vector<D> shortcut;
            const bool has_moe = (l == 2 || l == 3 || l == 4);
            if (has_moe) shortcut = read(p, "moe", "ffn_pre_exp_norm.weight", streams);
            auto mixed = (l == 2 || l == 4) ? mqa(l, cur) : gdp(l, cur);
            write(p, "attn", mixed, streams);
            if (l == 0 || l == 5 || has_moe) {
                auto fi = read(p, "ffn", "ffn_norm.weight", streams);
                std::vector<D> fo;
                if (has_moe) fo = moe(l, fi, shortcut);
                else {
                    auto up = linear(p + "ffn_up.weight", fi);
                    for (D& z : up) z = act(z);
                    fo = linear(p + "ffn_down.weight", up);
                }
                write(p, "ffn", fo, streams);
            }
        }
        hidden = read("", "head", "output_norm.weight", streams);
        logits = linear("output.weight", hidden);
        ++pos;
    }
    void reset_mtp() {
        dpos = 0;
        ms[kLayers] = MqaState{};
        mtp_hidden.clear();
    }

    std::vector<D> forward_mtp(int64_t token, const std::vector<D>& trunk_hidden) {
        const std::string p = "blk." + std::to_string(kLayers) + ".";
        const auto& emb_t = t("token_embd.weight");
        std::vector<D> emb(kHidden);
        for (int i = 0; i < kHidden; ++i) emb[i] = emb_t.values[token * kHidden + i];
        auto en = rms(emb, p + "nextn.enorm.weight", D(1e-5));
        auto hn = rms(trunk_hidden, p + "nextn.hnorm.weight", D(1e-5));
        std::vector<D> eh = en;
        eh.insert(eh.end(), hn.begin(), hn.end());
        std::vector<D> x = linear(p + "nextn.eh_proj.weight", eh);
        const auto base = x;
        auto cur = rms(base, p + "attn_norm.weight", D(1e-5));
        const int saved_pos = pos;
        pos = dpos;
        auto attended = mqa(kLayers, cur);
        dpos = pos + 1;
        pos = saved_pos;
        for (size_t i = 0; i < x.size(); ++i) x[i] += attended[i];
        // Spec §3.7: routing uses the pre-MQA projection, while the shared
        // expert consumes RMSNorm(residual, ffn_norm).
        auto cur_ffn = rms(x, p + "ffn_norm.weight", D(1e-5));
        auto routed = rms(base, p + "ffn_pre_exp_norm.weight", D(1e-5));
        auto fo = moe(kLayers, cur_ffn, routed);
        for (size_t i = 0; i < x.size(); ++i) x[i] += fo[i];
        mtp_hidden = rms(x, p + "nextn.shared_head_norm.weight", D(1e-5));
        auto out = linear("output.weight", mtp_hidden);
        return out;
    }

    void run(const std::vector<int64_t>& tokens) { for (int64_t t : tokens) forward(t); }
};

}  // namespace nemochonk_synthetic
