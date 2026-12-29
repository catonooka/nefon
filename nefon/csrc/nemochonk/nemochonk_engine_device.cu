#include "nemochonk_engine_device.cuh"

#include "arena_allocator.cuh"
#include "ggml_quants.cuh"
#include "nemochonk_kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace hf {
namespace {

// The synthetic model is intentionally small.  A single 128-thread block is
// enough to execute the complete dataflow and, unlike a CPU fallback, this
// kernel can be captured into a real CUDA graph.
constexpr int kDeviceBlock = 128;
constexpr int kSharedFloats = 8192;
constexpr size_t kDeviceBudget = 32ULL << 20;

struct DeviceTensorDesc {
    uint64_t hash = 0;
    int64_t offset = 0;
    int32_t dims[3] = {0, 0, 0};
    int32_t ndim = 0;
    uint32_t type = 0;
};

struct DeviceGdpState {
    float* conv = nullptr;
    float* state = nullptr;
};

struct DeviceMqaState {
    float* k = nullptr;
    float* v = nullptr;
    float* ik = nullptr;
};

struct DeviceLayerInfo {
    int32_t flags = 0; // bit 0 MQA, bit 1 GDP3, bit 2 dense FFN, bit 3 MoE
    int32_t ff_dim = 0;
    int32_t nkv = 0;
};

struct DeviceRuntime {
    float* streams = nullptr;
    float* hidden = nullptr;
    float* logits = nullptr;
    float* scores = nullptr;
    int* topk = nullptr;
    int* moe_ids = nullptr;
    float* moe_weights = nullptr;
    int* token = nullptr;
    int* seq = nullptr;
    DeviceGdpState* gdp = nullptr;
    DeviceMqaState* mqa = nullptr;
    DeviceLayerInfo* layer_info = nullptr;
    int layers = 0;
    int hidden_size = 0;
    int stream_count = 0;
    int vocab_size = 0;
    int max_seq = 0;
    int groups = 0;
    int d = 0;
    int v = 0;
    int r = 0;
    int channels = 0;
    int conv_kernel = 0;
    int nq = 0;
    int dk = 0;
    int dv = 0;
    int di = 0;
    int hi = 0;
    int top_k_indexer = 0;
    int num_experts = 0;
    int top_k = 0;
    int latent = 0;
    float rms_eps = 1e-5f;
    float indexer_eps = 1e-6f;
    float relu_clamp = 16.0f;
    float expert_scale = 3.16f;
    float decay_min = 0.0f;
    bool router_on_logits = false;
    bool weights_norm = true;
};

__host__ __device__ inline uint64_t nemo_name_hash(const char* s) {
    uint64_t h = 14695981039346656037ULL;
    while (*s) {
        h ^= static_cast<unsigned char>(*s++);
        h *= 1099511628211ULL;
    }
    return h;
}

__device__ inline float* shared_at(int offset) {
    extern __shared__ float shared[];
    return shared + offset;
}

// Shared-memory layout (all arrays are at least 704 floats for the synthetic
// GDP3 projection, while the block has ample shared memory).
enum SharedOffset {
    kQKV = 0,
    kConv = 768,
    kOut = 1536,
    kGate = 2304,
    kAlpha = 3072,
    kBeta = 3840,
    kTmp = 4608,
    kTmp2 = 5376,
    kCur = 6144,
    kShort = 6272,
    kFfn = 6400,
    kRouted = 6528,
    kProj = 6656,
    kOld = 6784,
};

__shared__ float g_reduce[4];

__device__ inline void layer_name(char* out, int layer, const char* middle,
                                  const char* suffix) {
    int p = 0;
    auto put = [&](char c) { out[p++] = c; };
    put('b'); put('l'); put('k'); put('.');
    if (layer >= 10) put(char('0' + (layer / 10) % 10));
    put(char('0' + layer % 10));
    put('.');
    while (*middle) put(*middle++);
    while (*suffix) put(*suffix++);
    out[p] = '\0';
}

__device__ inline const DeviceTensorDesc* find_tensor(
        const DeviceTensorDesc* descs, int count, const char* name) {
    const uint64_t h = nemo_name_hash(name);
    int lo = 0, hi = count - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) / 2;
        if (descs[mid].hash == h) return descs + mid;
        if (descs[mid].hash < h) lo = mid + 1;
        else hi = mid - 1;
    }
    return nullptr;
}

__device__ inline const float* tensor_ptr(
        const DeviceTensorDesc* descs, int count, const float* weights,
        const char* name) {
    const auto* d = find_tensor(descs, count, name);
    return d ? weights + d->offset : nullptr;
}

__device__ inline void linear_device(const DeviceTensorDesc* descs, int count,
        const float* weights, const char* name, const float* x, float* y) {
    const auto* d = find_tensor(descs, count, name);
    if (!d) return;
    const int k = d->dims[0];
    const int n = d->dims[1];
    const float* w = weights + d->offset;
    // F32 rows with a non-block width use the same scalar path as the host.
    // Other rows use a double accumulator to avoid MXFP4/SIMD accumulation
    // differences on the tiny parity model.
    if (d->type == 0 && (k & 31) != 0) {
        for (int row = threadIdx.x; row < n; row += blockDim.x) {
            float sum = 0.0f;
            for (int j = 0; j < k; ++j) sum += w[size_t(row) * k + j] * x[j];
            y[row] = sum;
        }
    } else {
        for (int row = threadIdx.x; row < n; row += blockDim.x) {
            double sum = 0.0;
            for (int j = 0; j < k; ++j)
                sum += double(w[size_t(row) * k + j]) * double(x[j]);
            y[row] = static_cast<float>(sum);
        }
    }
    __syncthreads();
}

__device__ inline void expert_linear_device(const DeviceTensorDesc* descs,
        int count, const float* weights, const char* name, int expert,
        const float* x, float* y) {
    const auto* d = find_tensor(descs, count, name);
    if (!d || d->ndim != 3) return;
    const int k = d->dims[0];
    const int n = d->dims[1];
    const float* w = weights + d->offset + size_t(expert) * n * k;
    for (int row = threadIdx.x; row < n; row += blockDim.x) {
        double sum = 0.0;
        for (int j = 0; j < k; ++j)
            sum += double(w[size_t(row) * k + j]) * double(x[j]);
        y[row] = static_cast<float>(sum);
    }
    __syncthreads();
}

__device__ inline float sigmoid_device(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    const float e = expf(x);
    return e / (1.0f + e);
}
__device__ inline float silu_device(float x) { return x * sigmoid_device(x); }
__device__ inline float softplus_device(float x) {
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}
__device__ inline float activation_device(float x, float clamp_value) {
    const float c = fmaxf(clamp_value * tanhf(x / clamp_value), 0.0f);
    return c * c;
}

__device__ void rms_device(const DeviceTensorDesc* descs, int count,
        const float* weights, const char* norm_name, const float* x, float* y,
        int n, float eps) {
    if (threadIdx.x == 0) {
        double mean = 0.0;
        for (int i = 0; i < n; ++i) mean += double(x[i]) * double(x[i]);
        mean /= n;
        g_reduce[0] = rsqrtf(static_cast<float>(mean) + eps);
    }
    __syncthreads();
    const float* w = tensor_ptr(descs, count, weights, norm_name);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        y[i] = x[i] * g_reduce[0] * w[i];
    __syncthreads();
}

__device__ void layer_norm_device(const DeviceTensorDesc* descs, int count,
        const float* weights, const char* weight_name, const char* bias_name,
        const float* x, float* y, int n, float eps) {
    if (threadIdx.x == 0) {
        double mean = 0.0;
        for (int i = 0; i < n; ++i) mean += x[i];
        mean /= n;
        double var = 0.0;
        for (int i = 0; i < n; ++i) {
            const double z = double(x[i]) - mean;
            var += z * z;
        }
        var /= n;
        g_reduce[0] = static_cast<float>(mean);
        g_reduce[1] = rsqrtf(static_cast<float>(var) + eps);
    }
    __syncthreads();
    const float* w = tensor_ptr(descs, count, weights, weight_name);
    const float* b = tensor_ptr(descs, count, weights, bias_name);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        y[i] = (x[i] - g_reduce[0]) * g_reduce[1] * w[i] + b[i];
    __syncthreads();
}

__device__ void hc_read_device(const DeviceTensorDesc* descs, int count,
        const float* weights, const char* read_name, const char* norm_name,
        const float* streams, float* y, int h, int s, float eps) {
    if (threadIdx.x == 0) {
        double mean = 0.0;
        // The weighted sum has h elements; compute it into y first, then RMS.
        const float* rw = tensor_ptr(descs, count, weights, read_name);
        for (int i = 0; i < h; ++i) {
            float v = 0.0f;
            for (int j = 0; j < s; ++j) v += rw[j] * streams[size_t(j) * h + i];
            y[i] = v;
            mean += double(v) * double(v);
        }
        mean /= h;
        g_reduce[0] = rsqrtf(static_cast<float>(mean) + eps);
    }
    __syncthreads();
    const float* w = tensor_ptr(descs, count, weights, norm_name);
    for (int i = threadIdx.x; i < h; i += blockDim.x) y[i] *= g_reduce[0] * w[i];
    __syncthreads();
}

__device__ void hc_write_device(const DeviceTensorDesc* descs, int count,
        const float* weights, const char* mix_name, const char* write_name,
        float* streams, const float* update, int h, int s) {
    float* old = shared_at(kOld);
    if (threadIdx.x == 0) {
        for (int i = 0; i < s * h; ++i) old[i] = streams[i];
        const float* mix = tensor_ptr(descs, count, weights, mix_name);
        const float* ww = tensor_ptr(descs, count, weights, write_name);
        for (int j = 0; j < s; ++j) {
            for (int i = 0; i < h; ++i) {
                float v = ww[j] * update[i];
                for (int q = 0; q < s; ++q)
                    v += mix[j * s + q] * old[size_t(q) * h + i];
                streams[size_t(j) * h + i] = v;
            }
        }
    }
    __syncthreads();
}

__device__ void embedding_device(const DeviceTensorDesc* descs, int count,
        const float* weights, float* streams, const int* token, int h, int s) {
    if (threadIdx.x == 0) {
        const auto* d = find_tensor(descs, count, "token_embd.weight");
        const float* w = weights + d->offset + size_t(*token) * h;
        for (int j = 0; j < s; ++j)
            for (int i = 0; i < h; ++i) streams[size_t(j) * h + i] = w[i];
    }
    __syncthreads();
}

__device__ void gdp3_device(const DeviceTensorDesc* descs, int count,
        const float* weights, DeviceRuntime* rt, int layer, const float* x) {
    char name[160];
    float* qkv = shared_at(kQKV);
    float* mixed = shared_at(kConv);
    float* out = shared_at(kOut);
    float* gate = shared_at(kGate);
    float* alpha = shared_at(kAlpha);
    float* beta = shared_at(kBeta);
    float* tmp = shared_at(kTmp);
    const int h = rt->hidden_size;
    const int groups = rt->groups;
    const int d = rt->d;
    const int v = rt->v;
    const int r = rt->r;
    const int channels = rt->channels;
    const int history = rt->conv_kernel - 1;
    const int ksize = groups * r * d;

    layer_name(name, layer, "attn_q", ".weight");
    linear_device(descs, count, weights, name, x, qkv);
    layer_name(name, layer, "attn_k", ".weight");
    linear_device(descs, count, weights, name, x, qkv + h);
    layer_name(name, layer, "attn_v", ".weight");
    linear_device(descs, count, weights, name, x, qkv + h + ksize);
    layer_name(name, layer, "attn_gate", ".weight");
    linear_device(descs, count, weights, name, x, gate);
    layer_name(name, layer, "ssm_alpha", ".weight");
    linear_device(descs, count, weights, name, x, alpha);
    layer_name(name, layer, "ssm_beta", ".weight");
    linear_device(descs, count, weights, name, x, beta);

    // Convolution window: old history followed by the current q/k/v vector.
    auto* gs = rt->gdp + layer;
    if (threadIdx.x == 0) {
        layer_name(name, layer, "ssm_conv1d", ".weight");
        const float* cw = tensor_ptr(descs, count, weights, name);
        for (int c = 0; c < channels; ++c) {
            float sum = 0.0f;
            for (int j = 0; j < rt->conv_kernel; ++j) {
                const float z = j < history
                    ? gs->conv[size_t(j) * channels + c]
                    : qkv[size_t(j - history) * channels + c];
                sum += cw[c * rt->conv_kernel + j] * z;
            }
            mixed[c] = silu_device(sum);
        }
        // Advance the persistent convolution history, retaining current qkv.
        for (int j = 0; j < history; ++j) {
            const int src = j + 1 < history ? j + 1 : history;
            for (int c = 0; c < channels; ++c) {
                gs->conv[size_t(j) * channels + c] = src < history
                    ? gs->conv[size_t(src) * channels + c]
                    : qkv[size_t(c)];
            }
        }
    }
    __syncthreads();

    // Decay each group's matrix before the Householder updates.
    if (threadIdx.x == 0) {
        layer_name(name, layer, "ssm_a", ".weight");
        const float* a = tensor_ptr(descs, count, weights, name);
        layer_name(name, layer, "ssm_dt", ".bias");
        const float* dt = tensor_ptr(descs, count, weights, name);
        for (int g = 0; g < groups; ++g) {
            float graw = softplus_device(alpha[g] + dt[g]) * a[g];
            if (rt->decay_min < 0.0f)
                graw = fmaxf(rt->decay_min, fminf(0.0f, graw));
            const float decay = expf(graw);
            float* s = gs->state + size_t(g) * d * v;
            for (int i = 0; i < d * v; ++i) s[i] *= decay;
        }
    }
    __syncthreads();

    // Normalize q and every projected k slice in the mixed vector.  One thread
    // owns this small normalization phase, avoiding overlapping group writes.
    if (threadIdx.x == 0) {
        for (int g = 0; g < groups; ++g) {
            float* q = mixed + g * d;
            double sum = 0.0;
            for (int i = 0; i < d; ++i) sum += double(q[i]) * double(q[i]);
            const float scale = rsqrtf(static_cast<float>(sum) + 1e-6f);
            for (int i = 0; i < d; ++i) q[i] *= scale;
            for (int step = 0; step < r; ++step) {
                float* k = mixed + groups * d + (step * groups + g) * d;
                sum = 0.0;
                for (int i = 0; i < d; ++i) sum += double(k[i]) * double(k[i]);
                const float kscale = rsqrtf(static_cast<float>(sum) + 1e-6f);
                for (int i = 0; i < d; ++i) k[i] *= kscale;
            }
        }
    }
    __syncthreads();

    // Each thread owns a (group,column) pair; state updates are disjoint.
    for (int g = 0; g < groups; ++g) {
        float* s = gs->state + size_t(g) * d * v;
        for (int step = 0; step < r; ++step) {
            const float* k = mixed + groups * d + (step * groups + g) * d;
            const float* val = mixed + groups * d + groups * r * d
                + (step * groups + g) * v;
            const float b = sigmoid_device(beta[step * groups + g]);
            for (int col = threadIdx.x; col < v; col += blockDim.x) {
                float dot = 0.0f;
                for (int i = 0; i < d; ++i) dot += s[size_t(i) * v + col] * k[i];
                const float e = b * (val[col] - dot);
                for (int i = 0; i < d; ++i) s[size_t(i) * v + col] += k[i] * e;
            }
        }
        __syncthreads();
    }
    __syncthreads();

    // Read q and write the recurrent output.  q normalization was done above.
    for (int g = 0; g < groups; ++g) {
        const float* q = mixed + g * d;
        float* s = gs->state + size_t(g) * d * v;
        for (int col = threadIdx.x; col < v; col += blockDim.x) {
            float sum = 0.0f;
            for (int i = 0; i < d; ++i) sum += s[size_t(i) * v + col] * q[i];
            out[g * v + col] = sum / sqrtf(static_cast<float>(d));
        }
    }
    __syncthreads();
    const int ov = groups * v;
    for (int i = threadIdx.x; i < ov; i += blockDim.x)
        out[i] *= silu_device(gate[i]);
    __syncthreads();
    if (threadIdx.x == 0) {
        layer_name(name, layer, "ssm_norm", ".weight");
        const float* sn = tensor_ptr(descs, count, weights, name);
        for (int g = 0; g < groups; ++g) {
            double mean = 0.0;
            for (int j = 0; j < v; ++j) {
                const float z = out[g * v + j];
                mean += double(z) * z;
            }
            mean /= v;
            const float scale = rsqrtf(static_cast<float>(mean) + rt->rms_eps);
            for (int j = 0; j < v; ++j) out[g * v + j] *= scale * sn[g * v + j];
        }
    }
    __syncthreads();
    layer_name(name, layer, "attn_output", ".weight");
    linear_device(descs, count, weights, name, out, tmp);
    // Copy the attention result to the first H slots of qkv for the caller.
    if (threadIdx.x < h) qkv[threadIdx.x] = tmp[threadIdx.x];
    __syncthreads();
}

__device__ void mqa_device(const DeviceTensorDesc* descs, int count,
        const float* weights, DeviceRuntime* rt, int layer, const float* x) {
    char name[192];
    char bias_name[192];
    float* q = shared_at(kQKV);
    float* k = shared_at(kTmp);
    float* v = shared_at(kTmp2);
    float* attended = shared_at(kOut);
    float* tmp = shared_at(kConv);
    const int nq = rt->nq;
    const int kv_heads = rt->layer_info[layer].nkv;
    const int dk = rt->dk, dv = rt->dv, di = rt->di, hi = rt->hi;

    layer_name(name, layer, "attn_k", ".weight");
    linear_device(descs, count, weights, name, x, k);
    layer_name(name, layer, "attn_q", ".weight");
    linear_device(descs, count, weights, name, x, q);
    layer_name(name, layer, "attn_v", ".weight");
    linear_device(descs, count, weights, name, x, v);

    auto* ms = rt->mqa + layer;
    const int pos = rt->seq[0];
    for (int i = threadIdx.x; i < kv_heads * dk; i += blockDim.x)
        ms->k[size_t(pos) * kv_heads * dk + i] = k[i];
    for (int i = threadIdx.x; i < kv_heads * dv; i += blockDim.x)
        ms->v[size_t(pos) * kv_heads * dv + i] = v[i];
    __syncthreads();

    // Indexer K is written unconditionally, including the dense path.
    layer_name(name, layer, "indexer.attn_k", ".weight");
    linear_device(descs, count, weights, name, x, tmp);
    layer_name(name, layer, "indexer.k_norm", ".weight");
    layer_name(bias_name, layer, "indexer.k_norm", ".bias");
    layer_norm_device(descs, count, weights, name, bias_name, tmp, tmp, di,
                      rt->indexer_eps);
    for (int i = threadIdx.x; i < di; i += blockDim.x)
        ms->ik[size_t(pos) * di + i] = tmp[i];
    __syncthreads();

    const int n_kv = pos + 1;
    if (n_kv > rt->top_k_indexer) {
        // q norm, q_b and projection are only needed for sparse indexer mode.
        layer_name(name, layer, "indexer.q_norm", ".weight");
        layer_name(bias_name, layer, "indexer.q_norm", ".bias");
        layer_norm_device(descs, count, weights, name, bias_name, x, tmp,
                          rt->hidden_size, rt->indexer_eps);
        layer_name(name, layer, "indexer.attn_q_b", ".weight");
        linear_device(descs, count, weights, name, tmp, k);
        layer_name(name, layer, "indexer.proj", ".weight");
        linear_device(descs, count, weights, name, x, v);
        if (threadIdx.x == 0) {
            const float iscale = rsqrtf(static_cast<float>(di * hi));
            for (int h = 0; h < hi; ++h) v[h] *= iscale;
            for (int past = 0; past < n_kv; ++past) {
                float score = 0.0f;
                for (int h = 0; h < hi; ++h) {
                    float dot = 0.0f;
                    for (int j = 0; j < di; ++j)
                        dot += k[h * di + j] * ms->ik[size_t(past) * di + j];
                    score += fmaxf(dot, 0.0f) * v[h];
                }
                rt->scores[past] = score;
            }
            const int take = min(rt->top_k_indexer, n_kv);
            for (int j = 0; j < take; ++j) {
                int best = -1;
                for (int past = 0; past < n_kv; ++past) {
                    bool used = false;
                    for (int qj = 0; qj < j; ++qj)
                        used = used || rt->topk[qj] == past;
                    if (used) continue;
                    if (best < 0 || rt->scores[past] > rt->scores[best] ||
                        (rt->scores[past] == rt->scores[best] && past < best))
                        best = past;
                }
                rt->topk[j] = best;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        for (int i = 0; i < nq * dv; ++i) attended[i] = 0.0f;
        const float scale = rsqrtf(static_cast<float>(dk));
        const bool sparse = n_kv > rt->top_k_indexer;
        const int count = sparse ? min(rt->top_k_indexer, n_kv) : n_kv;
        for (int h = 0; h < nq; ++h) {
            const int kh = kv_heads == 1 ? 0 : h * kv_heads / nq;
            float mx = -INFINITY;
            for (int j = 0; j < count; ++j) {
                const int past = sparse ? rt->topk[j] : j;
                float dot = 0.0f;
                for (int d = 0; d < dk; ++d)
                    dot += q[h * dk + d] * ms->k[(size_t(past) * kv_heads + kh) * dk + d];
                const float z = dot * scale;
                rt->scores[j] = z;
                mx = fmaxf(mx, z);
            }
            float sum = 0.0f;
            for (int j = 0; j < count; ++j) {
                rt->scores[j] = expf(rt->scores[j] - mx);
                sum += rt->scores[j];
            }
            for (int j = 0; j < count; ++j) {
                const int past = sparse ? rt->topk[j] : j;
                const float p = rt->scores[j] / sum;
                for (int d = 0; d < dv; ++d)
                    attended[h * dv + d] += p * ms->v[(size_t(past) * kv_heads + kh) * dv + d];
            }
        }
    }
    __syncthreads();
    layer_name(name, layer, "attn_output", ".weight");
    linear_device(descs, count, weights, name, attended, tmp);
    if (threadIdx.x < rt->hidden_size) q[threadIdx.x] = tmp[threadIdx.x];
    __syncthreads();
}

__device__ void moe_device(const DeviceTensorDesc* descs, int count,
        const float* weights, DeviceRuntime* rt, int layer,
        const float* shared_input, const float* routed_input) {
    char name[192];
    float* router = shared_at(kTmp);
    float* probs = shared_at(kAlpha);
    float* latent = shared_at(kFfn);
    float* routed = shared_at(kRouted);
    float* projected = shared_at(kProj);
    float* tmp2 = shared_at(kTmp2);
    float* gate = shared_at(kGate);
    const int ecount = rt->num_experts;
    const int take = min(rt->top_k, ecount);

    layer_name(name, layer, "ffn_gate_inp", ".weight");
    linear_device(descs, count, weights, name, routed_input, router);
    layer_name(name, layer, "ffn_latent_down", ".weight");
    linear_device(descs, count, weights, name, routed_input, latent);
    layer_name(name, layer, "exp_probs_b", ".bias");
    const float* bias = tensor_ptr(descs, count, weights, name);
    if (threadIdx.x == 0) {
        for (int i = 0; i < ecount; ++i) probs[i] = sigmoid_device(router[i]);
        for (int j = 0; j < take; ++j) {
            int best = -1;
            float best_score = 0.0f;
            for (int i = 0; i < ecount; ++i) {
                bool used = false;
                for (int q = 0; q < j; ++q) used = used || rt->moe_ids[q] == i;
                if (used) continue;
                const float score = (rt->router_on_logits ? router[i] : probs[i]) + bias[i];
                if (best < 0 || score > best_score ||
                    (score == best_score && i < best)) {
                    best = i;
                    best_score = score;
                }
            }
            rt->moe_ids[j] = best;
        }
        float sum = 0.0f;
        for (int j = 0; j < take; ++j) {
            const int id = rt->moe_ids[j];
            rt->moe_weights[j] = probs[id];
            sum += probs[id];
        }
        if (rt->weights_norm) sum = fmaxf(sum, 6.103515625e-5f);
        else sum = 1.0f;
        for (int j = 0; j < take; ++j)
            rt->moe_weights[j] = rt->moe_weights[j] / sum * rt->expert_scale;
        for (int i = 0; i < rt->latent; ++i) routed[i] = 0.0f;
    }
    __syncthreads();

    // Shared expert uses the post-attention HC read, while router/latent use
    // the pre-attention shortcut, matching the host dataflow.
    layer_name(name, layer, "ffn_up_shexp", ".weight");
    linear_device(descs, count, weights, name, shared_input, gate);
    for (int i = threadIdx.x; i < rt->hidden_size; i += blockDim.x)
        gate[i] = activation_device(gate[i], rt->relu_clamp);
    __syncthreads();
    layer_name(name, layer, "ffn_down_shexp", ".weight");
    linear_device(descs, count, weights, name, gate, tmp2);

    for (int j = 0; j < take; ++j) {
        const int expert = rt->moe_ids[j];
        layer_name(name, layer, "ffn_up_exps", ".weight");
        expert_linear_device(descs, count, weights, name, expert, latent, gate);
        const int ff = find_tensor(descs, count, name)->dims[1];
        for (int i = threadIdx.x; i < ff; i += blockDim.x)
            gate[i] = activation_device(gate[i], rt->relu_clamp);
        __syncthreads();
        layer_name(name, layer, "ffn_down_exps", ".weight");
        expert_linear_device(descs, count, weights, name, expert, gate, projected);
        for (int i = threadIdx.x; i < rt->latent; i += blockDim.x)
            routed[i] += rt->moe_weights[j] * projected[i];
        __syncthreads();
    }
    layer_name(name, layer, "ffn_routed_norm", ".weight");
    rms_device(descs, count, weights, name, routed, latent, rt->latent,
               rt->rms_eps);
    layer_name(name, layer, "ffn_latent_up", ".weight");
    linear_device(descs, count, weights, name, latent, projected);
    for (int i = threadIdx.x; i < rt->hidden_size; i += blockDim.x)
        projected[i] += tmp2[i];
    __syncthreads();
}

__global__ void nemo_small_forward_kernel(const DeviceTensorDesc* descs,
        int count, const float* weights, DeviceRuntime* rt) {
    float* streams = rt->streams;
    float* cur = shared_at(kCur);
    float* shortcut = shared_at(kShort);
    float* qkv = shared_at(kQKV);
    float* ffn = shared_at(kFfn);
    char name[192];
    char norm[192];
    char write_name[192];
    embedding_device(descs, count, weights, streams, rt->token,
                     rt->hidden_size, rt->stream_count);

    for (int layer = 0; layer < rt->layers; ++layer) {
        const DeviceLayerInfo& li = rt->layer_info[layer];
        layer_name(name, layer, "hc_attn_read", ".weight");
        layer_name(norm, layer, "attn_norm", ".weight");
        hc_read_device(descs, count, weights, name, norm, streams, cur,
                       rt->hidden_size, rt->stream_count, rt->rms_eps);
        if (li.flags & 8) {
            layer_name(name, layer, "hc_moe_read", ".weight");
            layer_name(norm, layer, "ffn_pre_exp_norm", ".weight");
            hc_read_device(descs, count, weights, name, norm, streams,
                           shortcut, rt->hidden_size, rt->stream_count,
                           rt->rms_eps);
        }
        if (li.flags & 2) gdp3_device(descs, count, weights, rt, layer, cur);
        else mqa_device(descs, count, weights, rt, layer, cur);
        layer_name(name, layer, "hc_attn_mix", ".weight");
        layer_name(write_name, layer, "hc_attn_write", ".weight");
        hc_write_device(descs, count, weights, name, write_name, streams, qkv,
                        rt->hidden_size, rt->stream_count);

        if (li.flags & (4 | 8)) {
            layer_name(name, layer, "hc_ffn_read", ".weight");
            layer_name(norm, layer, "ffn_norm", ".weight");
            hc_read_device(descs, count, weights, name, norm, streams, cur,
                           rt->hidden_size, rt->stream_count, rt->rms_eps);
            if (li.flags & 8) {
                moe_device(descs, count, weights, rt, layer, cur, shortcut);
                for (int i = threadIdx.x; i < rt->hidden_size; i += blockDim.x)
                    ffn[i] = shared_at(kProj)[i];
            } else {
                layer_name(name, layer, "ffn_up", ".weight");
                linear_device(descs, count, weights, name, cur, ffn);
                for (int i = threadIdx.x; i < li.ff_dim; i += blockDim.x)
                    ffn[i] = activation_device(ffn[i], rt->relu_clamp);
                __syncthreads();
                layer_name(name, layer, "ffn_down", ".weight");
                linear_device(descs, count, weights, name, ffn, shortcut);
                for (int i = threadIdx.x; i < rt->hidden_size; i += blockDim.x)
                    ffn[i] = shortcut[i];
            }
            __syncthreads();
            layer_name(name, layer, "hc_ffn_mix", ".weight");
            layer_name(write_name, layer, "hc_ffn_write", ".weight");
            hc_write_device(descs, count, weights, name, write_name, streams,
                            ffn, rt->hidden_size, rt->stream_count);
        }
        __syncthreads();
    }

    hc_read_device(descs, count, weights, "hc_head_read.weight",
                   "output_norm.weight", streams, rt->hidden,
                   rt->hidden_size, rt->stream_count, rt->rms_eps);
    linear_device(descs, count, weights, "output.weight", rt->hidden,
                  rt->logits);
    if (threadIdx.x == 0) rt->seq[0]++;
    __syncthreads();
}

} // namespace

struct NemoChonkSmallDevice::Impl {
    StaticGpuArena arena;
    cudaStream_t stream = nullptr;
    NemoChonkConfig cfg;
    bool unified = false;
    bool ready = false;
    bool graph_ready = false;
    uint64_t captures = 0;
    uint64_t replays = 0;
    int max_seq = 0;
    int tensor_count = 0;
    size_t state_bytes = 0;
    float* weights = nullptr;
    DeviceTensorDesc* descs = nullptr;
    DeviceRuntime* runtime = nullptr;
    DeviceRuntime host_runtime;
    std::vector<DeviceGdpState> host_gdp;
    std::vector<DeviceMqaState> host_mqa;
    float* state_blob = nullptr;
    cudaGraphExec_t graph_exec = nullptr;

    static constexpr int kMaxSpecDraft = 7;
    static constexpr int kSpecHistSlots = 1 + (1 + kMaxSpecDraft); // slot 0 = base, 1..8 = step 0..7
    int64_t token_embd_offset = -1;
    size_t gdp_conv_floats = 0;
    size_t gdp_state_floats = 0;
    std::vector<float*> gdp_conv_hist;
    std::vector<float*> gdp_state_hist;
    float* verify_hidden_hist = nullptr;
    float* verify_logits_hist = nullptr;

    ~Impl() {
        if (graph_exec) cudaGraphExecDestroy(graph_exec);
        if (stream) cudaStreamDestroy(stream);
        arena.release();
    }

    void snapshot_verify_slot(int slot) {
        for (int l = 0; l < cfg.num_layers; ++l) {
            if (!cfg.layers[l].has_gdp3) continue;
            if (gdp_conv_floats) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    gdp_conv_hist[l] + static_cast<size_t>(slot) * gdp_conv_floats,
                    host_gdp[l].conv, gdp_conv_floats * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream));
            }
            if (gdp_state_floats) {
                HF_CUDA_CHECK(cudaMemcpyAsync(
                    gdp_state_hist[l] + static_cast<size_t>(slot) * gdp_state_floats,
                    host_gdp[l].state, gdp_state_floats * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream));
            }
        }
        HF_CUDA_CHECK(cudaMemcpyAsync(
            verify_hidden_hist + static_cast<size_t>(slot) * static_cast<size_t>(cfg.hidden_size),
            host_runtime.hidden, static_cast<size_t>(cfg.hidden_size) * sizeof(float),
            cudaMemcpyDeviceToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            verify_logits_hist + static_cast<size_t>(slot) * static_cast<size_t>(cfg.vocab_size),
            host_runtime.logits, static_cast<size_t>(cfg.vocab_size) * sizeof(float),
            cudaMemcpyDeviceToDevice, stream));
    }

    void begin_verify() {
        if (!ready) throw std::runtime_error("small device engine is not initialized");
        snapshot_verify_slot(0);
    }

    void verify_step(int step_idx, int64_t token,
                     std::vector<float>& logits_out, std::vector<float>& hidden_out) {
        if (!ready) throw std::runtime_error("small device engine is not initialized");
        if (step_idx < 0 || step_idx > kMaxSpecDraft)
            throw std::invalid_argument("GPU verify_step out of range");
        if (token < 0 || token >= cfg.vocab_size)
            throw std::runtime_error("token outside vocabulary");
        const int token32 = static_cast<int>(token);
        HF_CUDA_CHECK(cudaMemcpyAsync(host_runtime.token, &token32, sizeof(token32),
                                      cudaMemcpyHostToDevice, stream));
        launch(false, false);
        snapshot_verify_slot(1 + step_idx);
        logits_out.resize(static_cast<size_t>(cfg.vocab_size));
        hidden_out.resize(static_cast<size_t>(cfg.hidden_size));
        HF_CUDA_CHECK(cudaMemcpyAsync(logits_out.data(), host_runtime.logits,
                                      logits_out.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(hidden_out.data(), host_runtime.hidden,
                                      hidden_out.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void commit_verify(int accept_idx, int new_seq) {
        if (!ready) throw std::runtime_error("small device engine is not initialized");
        if (accept_idx < -1 || accept_idx > kMaxSpecDraft)
            throw std::invalid_argument("GPU commit_verify accept_idx out of range");
        if (new_seq < 0 || new_seq > max_seq)
            throw std::invalid_argument("GPU commit_verify new_seq out of range");
        for (int l = 0; l < cfg.num_layers; ++l) {
            if (!cfg.layers[l].has_gdp3) continue;
            // History slot 0 is pre-verify (accept_idx = -1); slot 1 + i is post-step i.
            hf::nemochonk::launch_gdp3_rollback(
                host_gdp[l].state, gdp_state_hist[l] + gdp_state_floats,
                host_gdp[l].conv, gdp_conv_hist[l] + gdp_conv_floats,
                accept_idx, gdp_state_floats, gdp_conv_floats, stream);
        }
        const int slot = 1 + accept_idx;
        HF_CUDA_CHECK(cudaMemcpyAsync(
            host_runtime.hidden,
            verify_hidden_hist + static_cast<size_t>(slot) * static_cast<size_t>(cfg.hidden_size),
            static_cast<size_t>(cfg.hidden_size) * sizeof(float),
            cudaMemcpyDeviceToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(
            host_runtime.logits,
            verify_logits_hist + static_cast<size_t>(slot) * static_cast<size_t>(cfg.vocab_size),
            static_cast<size_t>(cfg.vocab_size) * sizeof(float),
            cudaMemcpyDeviceToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(host_runtime.seq, &new_seq, sizeof(new_seq),
                                      cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void launch(bool capture, bool replay) {
        if (replay) {
#if !defined(__HIP_PLATFORM_AMD__)
            HF_CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
#else
            throw std::runtime_error("CUDA graph is unavailable on this HIP build");
#endif
            return;
        }
        nemo_small_forward_kernel<<<1, kDeviceBlock, kSharedFloats * sizeof(float), stream>>>(
            descs, tensor_count, weights, runtime);
        HF_CUDA_CHECK(cudaGetLastError());
        (void)capture;
    }

    void forward(int64_t token, bool allow_graph,
                 std::vector<float>& logits_out, std::vector<float>& hidden_out) {
        if (!ready) throw std::runtime_error("small device engine is not initialized");
        if (token < 0 || token >= cfg.vocab_size)
            throw std::runtime_error("token outside vocabulary");
        // The kernel uses a stable device-side int token slot so graph replay
        // only needs an asynchronous token update before launch.
        const int token32 = static_cast<int>(token);
        HF_CUDA_CHECK(cudaMemcpyAsync(host_runtime.token, &token32, sizeof(token32),
                                      cudaMemcpyHostToDevice, stream));

        bool do_capture = false;
        bool do_replay = false;
#if !defined(__HIP_PLATFORM_AMD__)
        if (unified && allow_graph) {
            if (!graph_ready) do_capture = true;
            else do_replay = true;
        }
#endif
        if (do_capture) {
            HF_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            launch(true, false);
            cudaGraph_t graph = nullptr;
            HF_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            HF_CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
            HF_CUDA_CHECK(cudaGraphDestroy(graph));
            graph_ready = true;
            ++captures;
            // Capture does not execute the graph. Launch once immediately so
            // the first decoded token also returns forward outputs.
            HF_CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
            ++replays;
        } else {
            launch(false, do_replay);
            if (do_replay) ++replays;
        }
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
        logits_out.resize(static_cast<size_t>(cfg.vocab_size));
        hidden_out.resize(static_cast<size_t>(cfg.hidden_size));
        HF_CUDA_CHECK(cudaMemcpyAsync(logits_out.data(), host_runtime.logits,
                                      logits_out.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(hidden_out.data(), host_runtime.hidden,
                                      hidden_out.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void reset_state() {
        if (!ready) return;
        HF_CUDA_CHECK(cudaMemsetAsync(state_blob, 0, state_bytes, stream));
        HF_CUDA_CHECK(cudaMemsetAsync(host_runtime.streams, 0,
                                      size_t(cfg.hc_streams) * cfg.hidden_size * sizeof(float), stream));
        HF_CUDA_CHECK(cudaMemsetAsync(host_runtime.hidden, 0,
                                      size_t(cfg.hidden_size) * sizeof(float), stream));
        HF_CUDA_CHECK(cudaMemsetAsync(host_runtime.logits, 0,
                                      size_t(cfg.vocab_size) * sizeof(float), stream));
        int zero = 0;
        HF_CUDA_CHECK(cudaMemcpyAsync(host_runtime.seq, &zero, sizeof(zero),
                                      cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaMemcpyAsync(host_runtime.token, &zero, sizeof(zero),
                                      cudaMemcpyHostToDevice, stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
};

NemoChonkSmallDevice::NemoChonkSmallDevice() : impl_(std::make_unique<Impl>()) {}
NemoChonkSmallDevice::~NemoChonkSmallDevice() = default;

bool NemoChonkSmallDevice::init(const GgufLoader& loader,
                                const NemoChonkConfig& cfg, bool unified) {
    impl_->cfg = cfg;
    impl_->unified = unified;
    // Never dequantize a real checkpoint into this synthetic path.
    size_t total_floats = 0;
    for (const auto& item : loader.tensors()) {
        size_t n = 1;
        for (int64_t d : item.second.dims) n *= static_cast<size_t>(d);
        total_floats += n;
    }
    if (total_floats * sizeof(float) > kDeviceBudget / 2) return false;

    impl_->max_seq = std::min(cfg.context_length, 256);
    std::vector<float> flat;
    std::vector<DeviceTensorDesc> host_descs;
    flat.reserve(total_floats);
    host_descs.reserve(loader.tensors().size());
    for (const auto& item : loader.tensors()) {
        const auto& t = item.second;
        DeviceTensorDesc d;
        d.hash = nemo_name_hash(t.name.c_str());
        d.offset = static_cast<int64_t>(flat.size());
        if (t.name == "token_embd.weight") impl_->token_embd_offset = d.offset;
        d.ndim = static_cast<int>(t.dims.size());
        d.type = t.type;
        for (int i = 0; i < 3; ++i)
            d.dims[i] = i < static_cast<int>(t.dims.size()) ? static_cast<int>(t.dims[i]) : 0;
        const int k = static_cast<int>(t.dims[0]);
        size_t rows = 1;
        for (size_t i = 1; i < t.dims.size(); ++i) rows *= static_cast<size_t>(t.dims[i]);
        const size_t old_size = flat.size();
        flat.resize(old_size + rows * static_cast<size_t>(k));
        float* out = flat.data() + old_size;
        const uint8_t* base = static_cast<const uint8_t*>(loader.raw_ptr(t.name));
        if (t.type == uint32_t(GgmlType::F32)) {
            std::memcpy(out, base, rows * static_cast<size_t>(k) * sizeof(float));
        } else {
            const size_t rb = ggml_q::row_bytes(t.type, k);
            if (!rb) throw std::runtime_error("unsupported small-device tensor type: " + t.name);
            for (size_t r = 0; r < rows; ++r)
                ggml_q::dequant_row_cpu(t.type, base + r * rb,
                                        out + r * static_cast<size_t>(k), k);
        }
        host_descs.push_back(d);
    }
    std::sort(host_descs.begin(), host_descs.end(),
              [](const DeviceTensorDesc& a, const DeviceTensorDesc& b) {
                  return a.hash < b.hash;
              });
    impl_->tensor_count = static_cast<int>(host_descs.size());

    size_t state_floats = 0;
    size_t gdp_hist_floats = 0;
    const size_t gdp_conv_n = static_cast<size_t>(cfg.gdp3_conv_state_len()) * cfg.gdp3_conv_channels();
    const size_t gdp_state_n = static_cast<size_t>(cfg.ssm_groups) * cfg.gdp3_value_per_head() * cfg.ssm_key_size;
    impl_->gdp_conv_floats = gdp_conv_n;
    impl_->gdp_state_floats = gdp_state_n;
    std::vector<DeviceGdpState> host_gdp(cfg.num_layers);
    std::vector<DeviceMqaState> host_mqa(cfg.num_layers);
    std::vector<DeviceLayerInfo> host_layers(cfg.num_layers);
    for (int l = 0; l < cfg.num_layers; ++l) {
        const auto& spec = cfg.layers[l];
        host_layers[l].flags = (spec.has_mqa ? 1 : 0) | (spec.has_gdp3 ? 2 : 0)
            | (spec.has_dense_ffn ? 4 : 0) | (spec.has_moe ? 8 : 0);
        host_layers[l].ff_dim = spec.has_moe ? spec.ff_exp : spec.ff_dense;
        host_layers[l].nkv = spec.n_head_kv;
        if (cfg.layers[l].has_gdp3) {
            state_floats += gdp_conv_n;
            state_floats += gdp_state_n;
            gdp_hist_floats += static_cast<size_t>(Impl::kSpecHistSlots) * (gdp_conv_n + gdp_state_n);
        } else if (cfg.layers[l].has_mqa) {
            const int nkv = cfg.layers[l].n_head_kv;
            state_floats += static_cast<size_t>(impl_->max_seq) * nkv * cfg.attention_key_length;
            state_floats += static_cast<size_t>(impl_->max_seq) * nkv * cfg.attention_value_length;
            state_floats += static_cast<size_t>(impl_->max_seq) * cfg.indexer_key_length;
        }
    }
    const size_t verify_io_floats = static_cast<size_t>(Impl::kSpecHistSlots) *
        static_cast<size_t>(cfg.hidden_size + cfg.vocab_size);
    const size_t required = flat.size() * sizeof(float)
        + host_descs.size() * sizeof(DeviceTensorDesc)
        + (state_floats + gdp_hist_floats + verify_io_floats) * sizeof(float)
        + size_t(cfg.hc_streams) * cfg.hidden_size * sizeof(float)
        + size_t(cfg.hidden_size + cfg.vocab_size) * sizeof(float)
        + size_t(impl_->max_seq) * sizeof(float)
        + sizeof(DeviceRuntime) + sizeof(DeviceGdpState) * cfg.num_layers
        + sizeof(DeviceMqaState) * cfg.num_layers
        + sizeof(DeviceLayerInfo) * cfg.num_layers + 8192;
    if (required > kDeviceBudget) return false;
    const size_t target = ((required + (2ULL << 20)) / (1ULL << 20)) * (1ULL << 20);
    HF_CUDA_CHECK(cudaStreamCreate(&impl_->stream));
    impl_->arena.init(0, target);

    impl_->weights = impl_->arena.alloc_typed<float>(flat.size(), "nemo_small_weights");
    impl_->descs = impl_->arena.alloc_typed<DeviceTensorDesc>(host_descs.size(), "nemo_small_descs");
    impl_->state_blob = impl_->arena.alloc_typed<float>(state_floats, "nemo_small_state");
    impl_->state_bytes = state_floats * sizeof(float);
    float* gdp_hist_blob = gdp_hist_floats > 0
        ? impl_->arena.alloc_typed<float>(gdp_hist_floats, "nemo_small_gdp_hist")
        : nullptr;
    impl_->gdp_conv_hist.assign(cfg.num_layers, nullptr);
    impl_->gdp_state_hist.assign(cfg.num_layers, nullptr);
    float* hist_cursor = gdp_hist_blob;
    float* state_cursor = impl_->state_blob;
    for (int l = 0; l < cfg.num_layers; ++l) {
        if (cfg.layers[l].has_gdp3) {
            host_gdp[l].conv = state_cursor;
            host_gdp[l].state = state_cursor + gdp_conv_n;
            state_cursor += gdp_conv_n + gdp_state_n;
            impl_->gdp_conv_hist[l] = hist_cursor;
            hist_cursor += static_cast<size_t>(Impl::kSpecHistSlots) * gdp_conv_n;
            impl_->gdp_state_hist[l] = hist_cursor;
            hist_cursor += static_cast<size_t>(Impl::kSpecHistSlots) * gdp_state_n;
        } else if (cfg.layers[l].has_mqa) {
            const int nkv = cfg.layers[l].n_head_kv;
            const size_t kn = static_cast<size_t>(impl_->max_seq) * nkv * cfg.attention_key_length;
            const size_t vn = static_cast<size_t>(impl_->max_seq) * nkv * cfg.attention_value_length;
            const size_t in = static_cast<size_t>(impl_->max_seq) * cfg.indexer_key_length;
            host_mqa[l].k = state_cursor;
            host_mqa[l].v = host_mqa[l].k + kn;
            host_mqa[l].ik = host_mqa[l].v + vn;
            state_cursor += kn + vn + in;
        }
    }
    impl_->verify_hidden_hist = impl_->arena.alloc_typed<float>(
        static_cast<size_t>(Impl::kSpecHistSlots) * static_cast<size_t>(cfg.hidden_size),
        "nemo_small_verify_hidden");
    impl_->verify_logits_hist = impl_->arena.alloc_typed<float>(
        static_cast<size_t>(Impl::kSpecHistSlots) * static_cast<size_t>(cfg.vocab_size),
        "nemo_small_verify_logits");
    auto* host_runtime = &impl_->host_runtime;
    host_runtime->layers = cfg.num_layers;
    host_runtime->hidden_size = cfg.hidden_size;
    host_runtime->stream_count = cfg.hc_streams;
    host_runtime->vocab_size = cfg.vocab_size;
    host_runtime->max_seq = impl_->max_seq;
    host_runtime->groups = cfg.ssm_groups;
    host_runtime->d = cfg.ssm_key_size;
    host_runtime->v = cfg.gdp3_value_per_head();
    host_runtime->r = cfg.ssm_householder_count;
    host_runtime->channels = cfg.gdp3_conv_channels();
    host_runtime->conv_kernel = cfg.ssm_conv_kernel;
    host_runtime->nq = cfg.attention_query_heads;
    host_runtime->dk = cfg.attention_key_length;
    host_runtime->dv = cfg.attention_value_length;
    host_runtime->di = cfg.indexer_key_length;
    host_runtime->hi = cfg.indexer_heads;
    host_runtime->top_k_indexer = cfg.indexer_top_k;
    host_runtime->num_experts = cfg.num_experts;
    host_runtime->top_k = cfg.top_k;
    host_runtime->latent = cfg.moe_latent_size;
    host_runtime->rms_eps = cfg.rms_norm_eps;
    host_runtime->indexer_eps = cfg.indexer_norm_eps;
    host_runtime->relu_clamp = cfg.relu_clamp;
    host_runtime->expert_scale = cfg.expert_weights_scale;
    host_runtime->decay_min = cfg.ssm_decay_min;
    host_runtime->router_on_logits = cfg.router_bias_on_logits;
    host_runtime->weights_norm = cfg.expert_weights_norm;

    host_runtime->streams = impl_->arena.alloc_typed<float>(size_t(cfg.hc_streams) * cfg.hidden_size, "nemo_small_streams");
    host_runtime->hidden = impl_->arena.alloc_typed<float>(cfg.hidden_size, "nemo_small_hidden");
    host_runtime->logits = impl_->arena.alloc_typed<float>(cfg.vocab_size, "nemo_small_logits");
    host_runtime->scores = impl_->arena.alloc_typed<float>(impl_->max_seq, "nemo_small_scores");
    host_runtime->topk = impl_->arena.alloc_typed<int>(std::max(cfg.indexer_top_k, cfg.top_k), "nemo_small_topk");
    host_runtime->moe_ids = impl_->arena.alloc_typed<int>(cfg.top_k, "nemo_small_moe_ids");
    host_runtime->moe_weights = impl_->arena.alloc_typed<float>(cfg.top_k, "nemo_small_moe_weights");
    host_runtime->token = impl_->arena.alloc_typed<int>(1, "nemo_small_token");
    host_runtime->seq = impl_->arena.alloc_typed<int>(1, "nemo_small_seq");
    host_runtime->gdp = impl_->arena.alloc_typed<DeviceGdpState>(cfg.num_layers, "nemo_small_gdp_desc");
    host_runtime->mqa = impl_->arena.alloc_typed<DeviceMqaState>(cfg.num_layers, "nemo_small_mqa_desc");
    host_runtime->layer_info = impl_->arena.alloc_typed<DeviceLayerInfo>(cfg.num_layers, "nemo_small_layer_info");
    impl_->runtime = impl_->arena.alloc_typed<DeviceRuntime>(1, "nemo_small_runtime");

    HF_CUDA_CHECK(cudaMemcpyAsync(impl_->weights, flat.data(), flat.size() * sizeof(float),
                                  cudaMemcpyHostToDevice, impl_->stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(impl_->descs, host_descs.data(), host_descs.size() * sizeof(DeviceTensorDesc),
                                  cudaMemcpyHostToDevice, impl_->stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(host_runtime->gdp, host_gdp.data(), host_gdp.size() * sizeof(DeviceGdpState),
                                  cudaMemcpyHostToDevice, impl_->stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(host_runtime->mqa, host_mqa.data(), host_mqa.size() * sizeof(DeviceMqaState),
                                  cudaMemcpyHostToDevice, impl_->stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(host_runtime->layer_info, host_layers.data(), host_layers.size() * sizeof(DeviceLayerInfo),
                                  cudaMemcpyHostToDevice, impl_->stream));
    HF_CUDA_CHECK(cudaMemcpyAsync(impl_->runtime, host_runtime, sizeof(DeviceRuntime),
                                  cudaMemcpyHostToDevice, impl_->stream));
    impl_->host_gdp = std::move(host_gdp);
    impl_->host_mqa = std::move(host_mqa);
    impl_->ready = true;
    impl_->reset_state();
    impl_->arena.freeze();
    return true;
}

void NemoChonkSmallDevice::reset() { impl_->reset_state(); }

void NemoChonkSmallDevice::forward(int64_t token, bool allow_graph,
                                   std::vector<float>& logits,
                                   std::vector<float>& hidden) {
    impl_->forward(token, allow_graph, logits, hidden);
}

void NemoChonkSmallDevice::begin_verify() { impl_->begin_verify(); }

void NemoChonkSmallDevice::verify_step(int step_idx, int64_t token,
                                       std::vector<float>& logits,
                                       std::vector<float>& hidden) {
    impl_->verify_step(step_idx, token, logits, hidden);
}

void NemoChonkSmallDevice::commit_verify(int accept_idx, int new_seq) {
    impl_->commit_verify(accept_idx, new_seq);
}

const float* NemoChonkSmallDevice::token_embd_device() const {
    if (!impl_->ready || impl_->token_embd_offset < 0 || !impl_->weights) return nullptr;
    return impl_->weights + impl_->token_embd_offset;
}

const float* NemoChonkSmallDevice::hidden_device() const {
    if (!impl_->ready) return nullptr;
    return impl_->host_runtime.hidden;
}

bool NemoChonkSmallDevice::export_state(
        std::vector<std::vector<float>>& gdp_conv,
        std::vector<std::vector<float>>& gdp_state,
        std::vector<std::vector<float>>& mqa_k,
        std::vector<std::vector<float>>& mqa_v,
        std::vector<std::vector<float>>& mqa_ik,
        int64_t& out_kv_len) const {
    if (!impl_->ready) return false;
    int seq = 0;
    HF_CUDA_CHECK(cudaMemcpyAsync(&seq, impl_->host_runtime.seq, sizeof(seq),
                                  cudaMemcpyDeviceToHost, impl_->stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
    if (seq < 0 || seq > impl_->max_seq) return false;
    const auto& cfg = impl_->cfg;
    const size_t n_layers = static_cast<size_t>(cfg.num_layers);
    gdp_conv.assign(n_layers, {});
    gdp_state.assign(n_layers, {});
    mqa_k.assign(n_layers, {});
    mqa_v.assign(n_layers, {});
    mqa_ik.assign(n_layers, {});
    for (int l = 0; l < cfg.num_layers; ++l) {
        if (cfg.layers[l].has_gdp3) {
            const size_t conv_n = static_cast<size_t>(cfg.gdp3_conv_state_len()) *
                                  static_cast<size_t>(cfg.gdp3_conv_channels());
            const size_t state_n = static_cast<size_t>(cfg.ssm_groups) *
                                   static_cast<size_t>(cfg.gdp3_value_per_head()) *
                                   static_cast<size_t>(cfg.ssm_key_size);
            gdp_conv[l].resize(conv_n);
            gdp_state[l].resize(state_n);
            if (conv_n) {
                HF_CUDA_CHECK(cudaMemcpyAsync(gdp_conv[l].data(), impl_->host_gdp[l].conv,
                                              conv_n * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
            }
            if (state_n) {
                HF_CUDA_CHECK(cudaMemcpyAsync(gdp_state[l].data(), impl_->host_gdp[l].state,
                                              state_n * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
            }
        } else if (cfg.layers[l].has_mqa) {
            const size_t nkv = static_cast<size_t>(cfg.layers[l].n_head_kv);
            const size_t kn = static_cast<size_t>(seq) * nkv * static_cast<size_t>(cfg.attention_key_length);
            const size_t vn = static_cast<size_t>(seq) * nkv * static_cast<size_t>(cfg.attention_value_length);
            const size_t in = static_cast<size_t>(seq) * static_cast<size_t>(cfg.indexer_key_length);
            mqa_k[l].resize(kn);
            mqa_v[l].resize(vn);
            mqa_ik[l].resize(in);
            if (kn) {
                HF_CUDA_CHECK(cudaMemcpyAsync(mqa_k[l].data(), impl_->host_mqa[l].k,
                                              kn * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
            }
            if (vn) {
                HF_CUDA_CHECK(cudaMemcpyAsync(mqa_v[l].data(), impl_->host_mqa[l].v,
                                              vn * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
            }
            if (in) {
                HF_CUDA_CHECK(cudaMemcpyAsync(mqa_ik[l].data(), impl_->host_mqa[l].ik,
                                              in * sizeof(float), cudaMemcpyDeviceToHost, impl_->stream));
            }
        }
    }
    HF_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
    out_kv_len = seq;
    return true;
}

bool NemoChonkSmallDevice::import_state(
        const std::vector<std::vector<float>>& gdp_conv,
        const std::vector<std::vector<float>>& gdp_state,
        const std::vector<std::vector<float>>& mqa_k,
        const std::vector<std::vector<float>>& mqa_v,
        const std::vector<std::vector<float>>& mqa_ik,
        int64_t kv_len) {
    if (!impl_->ready || kv_len < 0 || kv_len > impl_->max_seq) return false;
    const auto& cfg = impl_->cfg;
    const size_t n_layers = static_cast<size_t>(cfg.num_layers);
    if (gdp_conv.size() != n_layers || gdp_state.size() != n_layers ||
        mqa_k.size() != n_layers || mqa_v.size() != n_layers || mqa_ik.size() != n_layers) {
        return false;
    }
    for (int l = 0; l < cfg.num_layers; ++l) {
        if (cfg.layers[l].has_gdp3) {
            const size_t conv_n = static_cast<size_t>(cfg.gdp3_conv_state_len()) *
                                  static_cast<size_t>(cfg.gdp3_conv_channels());
            const size_t state_n = static_cast<size_t>(cfg.ssm_groups) *
                                   static_cast<size_t>(cfg.gdp3_value_per_head()) *
                                   static_cast<size_t>(cfg.ssm_key_size);
            if (gdp_conv[l].size() != conv_n || gdp_state[l].size() != state_n) return false;
        } else if (cfg.layers[l].has_mqa) {
            const size_t nkv = static_cast<size_t>(cfg.layers[l].n_head_kv);
            const size_t kn = static_cast<size_t>(kv_len) * nkv * static_cast<size_t>(cfg.attention_key_length);
            const size_t vn = static_cast<size_t>(kv_len) * nkv * static_cast<size_t>(cfg.attention_value_length);
            const size_t in = static_cast<size_t>(kv_len) * static_cast<size_t>(cfg.indexer_key_length);
            if (mqa_k[l].size() != kn || mqa_v[l].size() != vn || mqa_ik[l].size() != in) return false;
        }
    }
    HF_CUDA_CHECK(cudaMemsetAsync(impl_->state_blob, 0, impl_->state_bytes, impl_->stream));
    for (int l = 0; l < cfg.num_layers; ++l) {
        if (cfg.layers[l].has_gdp3) {
            if (!gdp_conv[l].empty()) {
                HF_CUDA_CHECK(cudaMemcpyAsync(impl_->host_gdp[l].conv, gdp_conv[l].data(),
                                              gdp_conv[l].size() * sizeof(float),
                                              cudaMemcpyHostToDevice, impl_->stream));
            }
            if (!gdp_state[l].empty()) {
                HF_CUDA_CHECK(cudaMemcpyAsync(impl_->host_gdp[l].state, gdp_state[l].data(),
                                              gdp_state[l].size() * sizeof(float),
                                              cudaMemcpyHostToDevice, impl_->stream));
            }
        } else if (cfg.layers[l].has_mqa) {
            if (!mqa_k[l].empty()) {
                HF_CUDA_CHECK(cudaMemcpyAsync(impl_->host_mqa[l].k, mqa_k[l].data(),
                                              mqa_k[l].size() * sizeof(float),
                                              cudaMemcpyHostToDevice, impl_->stream));
            }
            if (!mqa_v[l].empty()) {
                HF_CUDA_CHECK(cudaMemcpyAsync(impl_->host_mqa[l].v, mqa_v[l].data(),
                                              mqa_v[l].size() * sizeof(float),
                                              cudaMemcpyHostToDevice, impl_->stream));
            }
            if (!mqa_ik[l].empty()) {
                HF_CUDA_CHECK(cudaMemcpyAsync(impl_->host_mqa[l].ik, mqa_ik[l].data(),
                                              mqa_ik[l].size() * sizeof(float),
                                              cudaMemcpyHostToDevice, impl_->stream));
            }
        }
    }
    const int seq32 = static_cast<int>(kv_len);
    HF_CUDA_CHECK(cudaMemcpyAsync(impl_->host_runtime.seq, &seq32, sizeof(seq32),
                                  cudaMemcpyHostToDevice, impl_->stream));
    HF_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
    return true;
}

int64_t NemoChonkSmallDevice::seq_len() const {
    int seq = 0;
    if (impl_->ready) {
        HF_CUDA_CHECK(cudaMemcpyAsync(&seq, impl_->host_runtime.seq, sizeof(seq),
                                      cudaMemcpyDeviceToHost, impl_->stream));
        HF_CUDA_CHECK(cudaStreamSynchronize(impl_->stream));
    }
    return seq;
}
size_t NemoChonkSmallDevice::vram_bytes() const { return impl_->arena.used(); }
uint64_t NemoChonkSmallDevice::graph_captures() const { return impl_->captures; }
uint64_t NemoChonkSmallDevice::graph_replays() const { return impl_->replays; }

} // namespace hf
