# NemoChonk-Nano-95B-A7B Technical Specification for `nefon`

**Target Branch:** `feat/nemochonk` (based on `feat/in-graph-moe-cache` / `v0.5.0`)  
**Ground-Truth Reference:** `chonk.cpp` (`llama_src/src/models/nemochonk.cpp`, `ggml/src/ggml-cuda/gated_delta_net.cu`, `ggml/src/ggml-cuda/lightning-indexer.cu`, `src/llama-graph.cpp`, `src/llama-vocab.cpp`)  
**Reference Checkpoints:**
- Trunk: `NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf` (`49.699 GiB`, `general.architecture = "nemochonk"`)
- MTP-2 Draft: `mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf` (`1.778 GiB`, `general.architecture = "nemochonk"`, `nemochonk.nextn_predict_layers = 1`)

---

## 1. Model Architecture & Hyperparameters (Verified Against GGUF)

| GGUF Key | Trunk Value | MTP-2 Draft Value | Notes |
|---|---:|---:|---|
| `general.architecture` | `"nemochonk"` | `"nemochonk"` | Auto-detected by `detect_model_arch()` -> `ModelArch::NemoChonk` |
| `nemochonk.block_count` | `40` | `41` | Draft has `n_layer = 40`, `n_layer_nextn = 1` (`blk.40.*`) |
| `nemochonk.nextn_predict_layers` | `0` (absent) | `1` | Distinguishes trunk vs MTP-2 draft GGUF |
| `nemochonk.context_length` | `1048576` | `1048576` | 1M context (NoPE MQA + GDP3 recurrence) |
| `nemochonk.vocab_size` | `262144` | `262144` | Tekken-num3 (`tokenizer.ggml.model = "gpt2"`, `pre = "tekken-num3"`) |
| `nemochonk.embedding_length` (`H`) | `3072` | `3072` | Hidden width |
| `nemochonk.hyper_connection.count` (`S`) | `3` | `3` | 3-stream Hyper-Connections in trunk (draft uses single residual stream) |
| `nemochonk.attention.head_count` (`N_q`) | `16` | `16` | Multi-Query Attention (MQA) query heads |
| `nemochonk.attention.head_count_kv` | per-layer array | per-layer array (`blk.40 = 1`) | `1` = MQA + Lightning Indexer; `0` = GDP3 recurrent mixer |
| `nemochonk.attention.key_length` (`D_k`) | `256` | `256` | `D_k == D_v == 256`; **NoPE** (zero RoPE applied in MQA!) |
| `nemochonk.attention.value_length` (`D_v`) | `256` | `256` | Attention scale = `1 / sqrt(256) = 0.0625f` |
| `nemochonk.attention.indexer.head_count` (`H_idx`) | `4` | `4` | 4-head Lightning Indexer |
| `nemochonk.attention.indexer.key_length` (`D_idx`) | `128` | `128` | Shared single indexer K head of dim 128 |
| `nemochonk.attention.indexer.top_k` (`K_idx`) | `2048` | `2048` | Dense MQA when `n_kv <= K_idx`; top-2048 sparse MQA when `n_kv > K_idx` |
| `nemochonk.ssm.conv_kernel` (`K_conv`) | `4` | `4` | Depthwise causal Conv1D (`state_len = K_conv - 1 = 3`) |
| `nemochonk.ssm.group_count` (`H_ssm`) | `24` | `24` | GDP3 heads (`ssm_dt_rank == ssm_n_group == 24`) |
| `nemochonk.ssm.state_size` (`S_k`) | `128` | `128` | Key dimension per GDP3 head |
| `nemochonk.ssm.inner_size` (`V_tot`) | `1536` | `1536` | `V_tot = 64 * H_ssm` -> value dim per head `S_v = 64` (rectangular `[128, 64]` state!) |
| `ssm_householder_count` (`R`) | `3` (fixed) | `3` | Order-3 Gated Delta Product (3 Householder updates per token) |
| `nemochonk.ssm.decay_min` | `0.0f` (optional) | `0.0f` | If `< 0.0f`, clamp log-decay `g` to `[decay_min, 0.0f]` |
| `nemochonk.attention.layer_norm_rms_epsilon` | `1e-5f` | `1e-5f` | Used by all RMSNorms (`attn_norm`, `ffn_norm`, `ssm_norm`, `routed_norm`, `output_norm`, `nextn.*norm`) |
| `nemochonk.attention.layer_norm_epsilon` | `1e-6f` | `1e-6f` | Used by Indexer LayerNorm (`indexer.q_norm`, `indexer.k_norm`) |
| `nemochonk.expert_count` (`E`) | `512` | `512` | Routed experts per MoE layer |
| `nemochonk.expert_used_count` (`K_moe`) | `10` | `10` | Active routed experts per token |
| `nemochonk.expert_shared_count` | `1` | `1` | 1 always-on shared expert (`ffn_up_shexp`, `ffn_down_shexp`) |
| `nemochonk.moe_latent_size` (`D_lat`) | `768` | `768` | Latent bottleneck width for routed experts |
| `nemochonk.expert_feed_forward_length` | per-layer (`4096` or `0`) | `blk.40 = 4096` | Both routed and shared expert intermediate width |
| `nemochonk.feed_forward_length` | per-layer (`12288` or `0`) | `0` | Dense FFN intermediate width on layers `{0, 1, 38, 39}` |
| `nemochonk.expert_gating_func` | `2` (`SIGMOID`) | `2` (`SIGMOID`) | `probs = sigmoid(logits)` |
| `nemochonk.expert_weights_norm` | `true` | `true` | Normalize top-K weights: `w / max(sum, 6.103515625e-5f)` |
| `nemochonk.expert_weights_scale` | `3.16f` | `3.16f` | Multiply normalized top-K weights by `3.16f` |
| `nemochonk.router_bias_space` | `"score"` | `"score"` | `"score"` -> `sel = probs + exp_probs_b`; `"logit"` -> `sel = logits + exp_probs_b` |
| `relu_clamp` | `16.0f` (fixed) | `16.0f` | `act(x) = max(16 * tanh(x / 16), 0)^2` on ALL FFNs (dense, shared, routed) |

### 1.1 Heterogeneous 40-Layer Topology

Every layer `l in [0..39]` belongs to one of four exact archetypes (data-driven from GGUF arrays, never hardcoded):

| Archetype | Count | Layer Indices in 95B-A7B | Mixer | FFN |
|---|---:|---|---|---|
| **GDP3 + Dense FFN** | 4 | `0, 1, 38, 39` | GDP3 (24 heads, `[128, 64]`) | Dense `ReluClamp(16)^2` (`ff = 12288`) |
| **GDP3 Only (No FFN)** | 8 | `2, 6, 11, 16, 21, 26, 31, 35` | GDP3 (24 heads, `[128, 64]`) | None (`n_ff == 0 && n_ff_exp == 0`) |
| **GDP3 + Latent MoE** | 20 | `4, 5, 8, 9, 10, 13, 14, 15, 18, 19, 20, 23, 24, 25, 28, 29, 30, 33, 34, 37` | GDP3 | Latent MoE (`512x4096`, `D_lat=768`, `K=10`) + Shared (`4096`) |
| **MQA+Indexer + Latent MoE** | 8 | `3, 7, 12, 17, 22, 27, 32, 36` | NoPE MQA (`16Q/1KV`, `D=256`) + 4-head Indexer | Latent MoE (`512x4096`, `D_lat=768`, `K=10`) + Shared (`4096`) |
| **MTP-2 Draft Layer** | 1 | `40` (in draft GGUF) | NoPE MQA + 4-head Indexer | Latent MoE (`512x4096`, `Q2_K`) + Shared (`Q4_K`/`Q6_K`) |

Notice: Every No-FFN GDP3 layer immediately precedes an MQA+Indexer layer.

---

## 2. Exact GGUF Tensor Manifest & Real-Checkpoint Memory Budget

GGUF dimensions are listed in GGUF order `[cols, rows, ...]` (`dims[0]` is contiguous inner dimension).

### 2.1 Global Tensors (Trunk)
- `token_embd.weight`: `[3072, 262144]` (`Q8_0` = `816.00 MiB`)
- `output.weight`: `[3072, 262144]` (`Q8_0` = `816.00 MiB`)
- `output_norm.weight`: `[3072]` (`F32`)
- `hc_head_read.weight`: `[3]` (`F32`)

### 2.2 Per-Layer Tensors (Trunk `blk.{i}.*`)
- **All 40 layers:**
  - `attn_norm.weight`: `[3072]` (`F32`)
  - `hc_attn_read.weight`: `[3]` (`F32`), `hc_attn_write.weight`: `[3]` (`F32`), `hc_attn_mix.weight`: `[3, 3]` (`F32`)
- **GDP3 layers (32 layers, `n_head_kv[i] == 0`):**
  - `attn_q.weight`: `[3072, 3072]` (`Q8_0`) — `d = 128 * 24 = 3072`
  - `attn_k.weight`: `[3072, 9216]` (`Q8_0`) — `d * 3 = 9216`
  - `attn_v.weight`: `[3072, 4608]` (`Q8_0`) — `v * 3 = 1536 * 3 = 4608`
  - `attn_gate.weight`: `[3072, 1536]` (`Q8_0`) — `v = 1536`
  - `attn_output.weight`: `[1536, 3072]` (`Q8_0`)
  - `ssm_conv1d.weight`: `[4, 16896]` (`F32`) — `channels = 3072 + 9216 + 4608 = 16896`
  - `ssm_alpha.weight`: `[3072, 24]` (`Q8_0`), `ssm_beta.weight`: `[3072, 72]` (`Q8_0`)
  - `ssm_a.weight`: `[24]` (`F32`), `ssm_dt.bias`: `[24]` (`F32`), `ssm_norm.weight`: `[1536]` (`F32`)
- **MQA + Indexer layers (8 layers, `n_head_kv[i] == 1`):**
  - `attn_q.weight`: `[3072, 4096]` (`Q8_0`), `attn_k.weight`: `[3072, 256]` (`Q8_0`), `attn_v.weight`: `[3072, 256]` (`Q8_0`), `attn_output.weight`: `[4096, 3072]` (`Q8_0`)
  - `indexer.q_norm.weight` / `.bias`: `[3072]` (`F32`)
  - `indexer.k_norm.weight` / `.bias`: `[128]` (`F32`)
  - `indexer.attn_q_b.weight`: `[3072, 512]` (`Q8_0`) — `H_idx * D_idx = 4 * 128 = 512`
  - `indexer.attn_k.weight`: `[3072, 128]` (`Q8_0`)
  - `indexer.proj.weight`: `[3072, 4]` (`F32`)
- **Layers with FFN (32 layers):**
  - `ffn_norm.weight`: `[3072]` (`F32`)
  - `hc_ffn_read.weight`: `[3]`, `hc_ffn_write.weight`: `[3]`, `hc_ffn_mix.weight`: `[3, 3]` (`F32`)
- **Dense FFN layers (4 layers `{0, 1, 38, 39}`):**
  - `ffn_up.weight`: `[3072, 12288]` (`Q8_0`), `ffn_down.weight`: `[12288, 3072]` (`Q8_0`)
- **Latent MoE layers (28 layers):**
  - `hc_moe_read.weight`: `[3]` (`F32`) — pre-mixer shortcut read!
  - `ffn_pre_exp_norm.weight`: `[3072]` (`F32`)
  - `ffn_gate_inp.weight`: `[3072, 512]` (`F32`) — router weight
  - `exp_probs_b.bias`: `[512]` (`F32`) — selection bias
  - `ffn_latent_down.weight`: `[3072, 768]` (`Q8_0`), `ffn_latent_up.weight`: `[768, 3072]` (`Q8_0`)
  - `ffn_routed_norm.weight`: `[768]` (`F32`)
  - `ffn_up_shexp.weight`: `[3072, 4096]` (`Q8_0`), `ffn_down_shexp.weight`: `[4096, 3072]` (`Q8_0`)
  - `ffn_up_exps.weight`: `[768, 4096, 512]` (`MXFP4`, type `39`) — `1,671,168 B` (`1.59375 MiB`) per expert
  - `ffn_down_exps.weight`: `[4096, 768, 512]` (`MXFP4`, type `39`) — `1,671,168 B` (`1.59375 MiB`) per expert
  - **NO `ffn_gate_exps`!** One routed expert (`up + down`) = `3,342,336 B = 3.1875 MiB`.

### 2.3 MTP-2 Draft Tensors (`mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf`, `blk.40.*`)
- `token_embd.weight`: `[3072, 262144]` (`Q4_K`, `432 MiB`) — optional sharing with trunk `token_embd.weight` saves `432 MiB` VRAM!
- `output.weight`: `[3072, 262144]` (`Q3_K`, `330 MiB`)
- `blk.40.nextn.enorm.weight`, `hnorm.weight`, `shared_head_norm.weight`: `[3072]` (`F32`)
- `blk.40.nextn.eh_proj.weight`: `[6144, 3072]` (`Q4_K`)
- `blk.40.attn_*`, `blk.40.indexer.*`: `Q4_K` / `Q6_K` / `F32` (`15.66 MiB`)
- `blk.40.ffn_up_exps.weight` (`[768, 4096, 512]`, `Q2_K`, `504 MiB`), `blk.40.ffn_down_exps.weight` (`[4096, 768, 512]`, `Q2_K`, `504 MiB`) — total `1008 MiB`, small enough to hold **100% resident in VRAM** (or optionally cached via `InGraphMoeCache`)!
- `blk.40.ffn_pre_exp_norm.weight`: optional (`TENSOR_NOT_REQUIRED` in `chonk.cpp`; present in current draft GGUF).

### 2.4 Verified RTX 3090 (24 GiB VRAM + 91 GiB RAM) Memory Budget

| Component | Bytes | Notes |
|---|---:|---|
| Trunk dense weights (all non-`*_exps`) | `5.074 GiB` | 100% VRAM resident (`5,195.46 MiB`) |
| MTP-2 draft weights (sharing trunk `token_embd`) | `1.356 GiB` | Optional (`1.778 GiB` standalone; `0` without `--draft-model`) |
| GDP3 compact state (`32 x 24 x 128 x 64 x 4B` + conv `6.2 MiB`) | `30.2 MiB` | Per sequence; spec-verify 7 snapshots = `+168 MiB` |
| MQA KV cache (`8L x 1KV x 256`, 64K tokens) | `272 MiB` (INT8) / `140 MiB` (K4V4) | `256K` = `1.06 GiB` INT8 / `0.55 GiB` K4V4 |
| Indexer K cache (`8L x 1 x 128`, 64K tokens) | `128 MiB` (FP16) / `68 MiB` (INT8) | `256K` = `512 MiB` FP16 / `272 MiB` INT8 |
| Scratch + activations + CUDA Graph headroom | `~1.30 GiB` | Including driver headroom |
| **Tier-0 `InGraphMoeCache` VRAM pool** | **`15.4–17.1 GiB`** | **`4,950–5,500` slots out of `14,336` experts (34.5%–38.4% in VRAM -> 85–92% Zipf hit rate!)** |
| **Tier-1 `MappedHostExpertStore` Host RAM** | **`44.63 GiB`** | Zero-copy pinned slab (`28L x 512E x 3.1875 MiB`), fits comfortably in 91 GiB RAM |

---

## 3. Bit-Exact Mathematical Specification

Every kernel MUST match these exact formulas (verified verbatim against `chonk.cpp`).

### 3.1 `MXFP4` (`GGML_TYPE_MXFP4 = 39`, 32 elements / 17 bytes)
```cpp
struct block_mxfp4 {
    uint8_t e;       // E8M0 shared exponent
    uint8_t qs[16];  // split-half packed 4-bit E2M1 indices
};
// Doubled E2M1 lookup table (matches ggml-common.h kvalues_fp4):
constexpr int8_t kvalues_mxfp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};
// Exact E8M0 -> FP32 (matches ggml-impl.h ggml_e8m0_to_fp32):
__host__ __device__ inline float e8m0_to_fp32(uint8_t x) {
    const uint32_t bits = (x == 0) ? 0x00400000u : (static_cast<uint32_t>(x) << 23);
    float f;
    memcpy(&f, &bits, sizeof(float)); // or __uint_as_float(bits) on device
    return f;
}
// Dequantize 32 elements of block b:
const float d = e8m0_to_fp32(b.e) * 0.5f;
for (int j = 0; j < 16; ++j) {
    out[j]      = d * static_cast<float>(kvalues_mxfp4[b.qs[j] & 0x0Fu]);
    out[j + 16] = d * static_cast<float>(kvalues_mxfp4[b.qs[j] >> 4]);
}
```

### 3.2 3-Stream Hyper-Connections (`S = 3`, `H = 3072`)
- Initial state after embedding lookup `x[t, H]`:
  `streams[t, s, h] = x[t, h]` for all `s in {0, 1, 2}`.
  Storage layout: `[M, S, H]` (or `[M, H, S]` — pick `[M, S, H]` contiguous per stream so `read` and `write` vectorize cleanly with `float4`!).
- **`read(weights[S], norm_w[H], eps=1e-5f) -> out[M, H]`:**
  1. `sum[t, h] = sum_{s=0}^{S-1} weights[s] * streams[t, s, h]`
  2. `out[t, :] = RMSNorm(sum[t, :], norm_w, eps=1e-5f)` where `RMSNorm(v, w, eps)[h] = v[h] * rsqrt(mean(v^2) + eps) * w[h]`.
- **`write(mix[S, S], write_w[S], update[M, H])` (in-place update of `streams`):**
  Note GGUF layout of `hc_*_mix.weight`: `dims = [3, 3]` -> `mix_out_row` = row `s_out` (length `S`), `build_lora_mm(mix, streams)` computes `new_streams[t, s_out, h] = sum_{s_in=0}^{S-1} mix[s_out * S + s_in] * streams[t, s_in, h] + write_w[s_out] * update[t, h]`.
  **CRITICAL CHECK**: Verify row-vs-column transpose of `hc_*_mix.weight` directly against `ggml_mul_mat(mix, streams)`: in GGML, `mul_mat(A[K, N], B[K, M])` computes `C[n, m] = sum_k A[k, n] * B[k, m]`, where `A` has `ne[0]=K=S` contiguous (so `A[s_in + s_out * S]` multiplies `streams[s_in]`)! Thus `mix[s_out * 3 + s_in]` is exact!
- **Final trunk output:**
  `h_final = read(hc_head_read, output_norm, eps=1e-5f)`, then `logits = output.weight @ h_final`.

### 3.3 `ReluClamp(16)^2` Activation (Dense FFN, Shared Expert, Routed MoE)
```cpp
// Matches llama-graph.cpp build_relu_clamp(x, 16.0f) + ggml_sqr:
__host__ __device__ inline float nemochonk_relu_clamp_sqr(float x) {
    float c = 16.0f * tanhf(x * (1.0f / 16.0f));
    float r = (c > 0.0f) ? c : 0.0f;
    return r * r;
}
```
- **Dense FFN (`blk.{0,1,38,39}`):** `y = ffn_down @ nemochonk_relu_clamp_sqr(ffn_up @ cur)` (NO gate tensor!).
- **Shared Expert (`28 MoE layers + MTP`):** `y_sh = ffn_down_shexp @ nemochonk_relu_clamp_sqr(ffn_up_shexp @ cur)` (NO gate tensor, NO sigmoid gate!).

### 3.4 Native Rectangular Gated Delta Product Order-3 (GDP3)
Per GDP3 layer (`H_ssm = 24`, `S_k = 128`, `S_v = 64`, `R = 3`, `K_conv = 4`, `C = 24 * (128 + 3 * (128 + 64)) = 16896`):
1. **QKV projections & concatenation:**
   - `q_raw = wq @ x` (`[M, 3072]`)
   - `k_raw = wk @ x` (`[M, 9216]`)
   - `v_raw = wv @ x` (`[M, 4608]`)
   - `qkv = concat(q_raw, k_raw, v_raw)` -> `[M, 16896]`
2. **Causal Depthwise Conv1D (`K_conv = 4`) + SiLU:**
   - Prepend `conv_state[3, 16896]` (previous 3 `qkv` inputs), compute `conv_out[t, c] = sum_{j=0}^{3} conv_w[c * 4 + j] * window[t + j, c]`, update `conv_state` with last 3 rows of `window`, apply `mixed = silu(conv_out)`.
3. **Partition `mixed[t, 16896]`:**
   - `q_part[t, h, 0..127]` at channel offset `0 + h * 128`
   - `k_part[t, r, h, 0..127]` at channel offset `3072 + (r * 24 + h) * 128` (`r in {0, 1, 2}`)
   - `v_part[t, r, h, 0..63]` at channel offset `12288 + (r * 24 + h) * 64` (`r in {0, 1, 2}`)
   *(Verify exact layout from `nemochonk.cpp` lines 418–424: `ggml_view_4d(mixed, width, h, steps, n_tokens, width*4, width*h*4, mixed->nb[1], offset*4)` -> inner-to-outer is `(width, h, r, t)`!)*
4. **L2 Normalization on `q` and `k` (`models.h` `build_gdn_l2_norm`, `eps = 1e-6f`):**
   - For each vector `u` of length `S_k = 128`:
     `norm_u[i] = u[i] * rsqrtf((sum_j u[j]^2) / 128.0f + (1e-6f / 128.0f)) * (1.0f / sqrtf(128.0f))`
     (Mathematically identical to `u / sqrt(sum(u^2) + 1e-6f)`!).
5. **Decay `g` and learning rate `beta`:**
   - `beta[t, r, h] = sigmoid((ssm_beta @ x)[t, r * 24 + h])` (`r in {0, 1, 2}`, layout `(h, r)` matching `ggml_reshape_4d(..., 1, h, r*t, s)` — WAIT: verify order of `(h, r)` vs `(r, h)` in `ssm_beta`: `l.ssm_beta` has shape `{n_embd, h*r}`, `ggml_reshape_4d(beta, 1, h, r*t, s)` -> contiguous axis is `h`, then `r`, then `t` -> `beta_raw[t, r * 24 + h]`! Exact!)
   - `g_raw[t, h] = softplus((ssm_alpha @ x)[t, h] + ssm_dt_b[h]) * ssm_a[h]` where `softplus(z) = (z > 20.0f) ? z : log1pf(expf(z))`.
   - If `ssm_decay_min < 0.0f`: `g_raw = clamp(g_raw, ssm_decay_min, 0.0f)`.
6. **Order-3 Rectangular Recurrence on `S[h, col=0..63, row=0..127]` (`FP32`, `24 MiB` across 32 layers):**
   For each token `t = 0..M-1`:
   - Step 6a (once per token): `decay = expf(g_raw[t, h])`; `S[h, :, :] *= decay`
   - Step 6b (Householder loop `r = 0, 1, 2`):
     - `dot_col = sum_{i=0}^{127} S[h, col, i] * k[t, r, h, i]`
     - `e_col = beta[t, r, h] * (v[t, r, h, col] - dot_col)`
     - `S[h, col, i] += k[t, r, h, i] * e_col`
   - Step 6c (once per token):
     - `out[t, h, col] = (sum_{i=0}^{127} S[h, col, i] * q[t, h, i]) * (1.0f / sqrtf(128.0f))`
   - Step 6d (optional rollback snapshot for speculative verify):
     - If `save_hist`: write `S` to snapshot ring slot `t` (plus `conv_state` after token `t`), enabling O(1) D2D rollback when `n_accepted < draft_k`.
7. **Output Gate + Per-Head RMSNorm + Projection:**
   - `gate = silu(wg @ x)` (`[M, 1536]`)
   - `y = out * gate`
   - Per-head RMSNorm over `S_v = 64` (24 heads) with `eps = 1e-5f`, then multiply elementwise by `ssm_norm[1536]`! (NOTE: `ssm_norm` has length `1536 = 24 * 64`, NOT `64`!)
   - `mixed = wo @ y` (`[M, 3072]`).

### 3.5 NoPE MQA + 4-Head Lightning Indexer
Per MQA layer (`N_q = 16`, `N_kv = 1`, `D = 256`, `H_idx = 4`, `D_idx = 128`, `K_idx = 2048`):
1. **Lightning Indexer K write (ALWAYS runs, even on dense path `n_kv <= K_idx`!):**
   - `k_idx = LayerNorm(indexer.attn_k @ x, indexer.k_norm.weight, indexer.k_norm.bias, eps = 1e-6f)` (`[M, 128]`)
   - Store `k_idx` into Indexer K cache at positions `[past_len .. past_len + M - 1]`.
2. **Sparse Top-K Selection (ONLY when `n_kv > K_idx`, where `n_kv = past_len + M`):**
   - `q_normed = LayerNorm(x, indexer.q_norm.weight, indexer.q_norm.bias, eps = 1e-6f)` (`[M, 3072]`)
   - `q_idx = reshape(indexer.attn_q_b @ q_normed, [M, 4, 128])`
   - `w_idx = (indexer.proj @ x) * (1.0f / sqrtf(128.0f * 4.0f))` (`[M, 4]`, scale = `1 / 22.627417f`)
   - For each query token `m` (position `pos_m = past_len + m`) and key position `p in [0..pos_m]`:
     `score[m, p] = sum_{h=0}^{3} max(dot(q_idx[m, h, :], k_idx_cache[p, :]), 0.0f) * w_idx[m, h]`
     (and `-inf` for `p > pos_m`).
   - Select top `K_idx = 2048` key positions `top_idx[m, 0..2047]` (unordered indices are valid for attention softmax!).
3. **NoPE MQA (`16Q / 1KV`, `D = 256`, NO RoPE!):**
   - `Q = reshape(wq @ x, [M, 16, 256])`
   - `K = wk @ x` (`[M, 256]`), `V = wv @ x` (`[M, 256]`) -> quantize & append to MQA KV cache (supports `INT8` default, `KVarN K4V4`, `KVarN K4V2`).
   - Attend over all `[0..pos_m]` if `n_kv <= K_idx`, else over `top_idx[m, 0..K_idx-1]` with softmax scale `1.0f / sqrtf(256.0f) = 0.0625f`.
   - `mixed = wo @ reshape(attn_out, [M, 4096])`.

### 3.6 Latent MoE + Shortcut MoE Overlap (Trunk & MTP)
In **Trunk** MoE layers (`28 layers`), `shortcut` is computed from **pre-mixer** `streams`:
1. `cur = read(hc_attn_read, attn_norm)`
2. `shortcut = read(hc_moe_read, ffn_pre_exp_norm)`  *(pre-mixer!)*
3. **EARLY ROUTING + ASYNC FILL (Shortcut MoE Overlap!):**
   - `logits = ffn_gate_inp @ shortcut` (`[M, 512]`, `F32`)
   - `probs = sigmoid(logits)`
   - `sel = (router_bias_space == "logit" ? logits : probs) + exp_probs_b`
   - Select top `K_moe = 10` expert indices `topk_ids[m, 0..9]` by descending `sel`
   - Gather `w[m, k] = probs[m, topk_ids[m, k]]`
   - Normalize: `w[m, k] = (w[m, k] / max(sum_j w[m, j], 6.103515625e-5f)) * 3.16f`
   - **Dispatch `InGraphMoeCache::launch_assign` + `launch_fill_async` (on `stream_fill_`) + `launch_book_async` (on `stream_book_`) NOW!**
4. **OVERLAPPED COMPUTE ON `compute_stream_` (while PCIe fills cold experts on `stream_fill_`!):**
   - Run mixer (`GDP3` or `MQA + Indexer`) on `cur`
   - `write(hc_attn_mix, hc_attn_write, mixed)`
   - `cur_ffn = read(hc_ffn_read, ffn_norm)`
   - Run **Shared Expert** on `cur_ffn`: `shared = ffn_down_shexp @ ReluClamp16_sqr(ffn_up_shexp @ cur_ffn)`
   - Compute `latent = ffn_latent_down @ shortcut` (`[M, 768]`)
5. **JOIN & ROUTED EXPERTS:**
   - Run **hit** experts immediately on `latent` (zero wait!), then `wait_gu_ready` (up bank ready) -> run **miss** `up + ReluClamp(16)^2` -> `wait_down_ready` -> run **miss** `down + weighted accum` into `routed_out[M, 768]`!
   - `routed_out = RMSNorm(routed_out, ffn_routed_norm, eps = 1e-5f)`
   - `ffn_out = shared + (ffn_latent_up @ routed_out)`
   - `write(hc_ffn_mix, hc_ffn_write, ffn_out)`
   - `wait_book_ready(compute_stream_)` before next layer's `launch_assign`.

### 3.7 MTP-2 Draft Head (`blk.40`, `build_mtp`)
Given input token `tok_t` (embedded via `e = tok_embd[tok_t]`) and previous trunk hidden state `h` (post-`hc_head_read` + `output_norm`!), for `M` tokens:
1. `e = RMSNorm(e, blk.40.nextn.enorm, 1e-5f)`
2. `h = RMSNorm(h, blk.40.nextn.hnorm, 1e-5f)`
3. `x = blk.40.nextn.eh_proj @ concat(e, h)` (`[M, 6144] -> [M, 3072]`)
4. `cur = RMSNorm(x, blk.40.attn_norm, 1e-5f)`
5. `residual = x + MQA_Indexer(cur, mtp_kv_cache, mtp_idx_cache)`
6. `cur_ffn = RMSNorm(residual, blk.40.ffn_norm, 1e-5f)`
7. `routed = has(ffn_pre_exp_norm) ? RMSNorm(x, blk.40.ffn_pre_exp_norm, 1e-5f) : cur_ffn` *(Note: `x` BEFORE MQA, matching `nemochonk.cpp:308`!)*
8. `h_mtp = residual + LatentMoE_and_Shared(cur_ffn, routed)`
9. `h_mtp_norm = RMSNorm(h_mtp, blk.40.nextn.shared_head_norm, 1e-5f)`
10. `draft_logits = mtp_output_weight @ h_mtp_norm` -> greedy argmax gives `draft_0`; feeding `(draft_0, h_mtp_norm)` back through steps 1–10 yields `draft_1` (MTP-2, or up to `draft_k` steps)!

Engine draft API (GPU-native):

- `NemoChonkMtpDraft` executes `blk.{L}` directly on GPU in a frozen `StaticGpuArena` using raw quantized GGML weights (`Q2_K`/`Q3_K`/`Q4_K`/`Q6_K`/`Q8_0`/`MXFP4`), `NemoChonkMoePool` (auto `Resident` or `InGraphCache`), and its own 1-layer FP16 MQA KV + FP16 Lightning Indexer K cache.
- `load_shared_device()` shares the trunk's GPU `token_embd.weight` pointer zero-copy (`0` extra embedding VRAM; ~453 MiB saved on 95B-A7B).
- `ingest_trunk_states()` / `ingest_trunk_states_device()` incrementally append committed trunk tokens (`O(1)` per decode/verify step, no full-history replay).
- `propose_draft_tokens()` uses prompt-lookup N-gram priority with native GPU MTP fallback; `propose_tokens_device()` reads the trunk's normalized hidden state directly in VRAM and rolls back draft KV in `O(1)` via `rewind_to` / lightweight `snapshot()`+`restore()`.
- `verify_draft_tokens()` runs on GPU and commits accepted tokens in `O(1)` without replay via `launch_gdp3_rollback` across all GDP3 layers plus `O(1)` MQA/Indexer sequence-length rewind.

### 3.8 Tekken-num3 Tokenizer & Mistral v15 Chat Template
- **BPE:** `tokenizer.ggml.model == "gpt2"`, `tokenizer.ggml.pre == "tekken-num3"`, `ignore_merges = true` (rank-by-token-ID BPE — IDENTICAL merge algorithm to `Qwen4Tokenizer`!).
- **Exact PCRE2 Pre-Tokenizer Regex (`llama-vocab.cpp:464`):**
  ```
  [^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
  ```
- **Control Token IDs (verified in GGUF):**
  - `0 = <unk>`, `1 = <s>` (BOS), `2 = </s>` (EOS), `3 = [INST]`, `4 = [/INST]`
  - `5 = [AVAILABLE_TOOLS]`, `6 = [/AVAILABLE_TOOLS]`, `7 = [TOOL_RESULTS]`, `8 = [/TOOL_RESULTS]`, `9 = [TOOL_CALLS]`
  - `10 = [IMG]`, `11 = <pad>`, `17 = [SYSTEM_PROMPT]`, `18 = [/SYSTEM_PROMPT]`
  - `32 = [ARGS]`, `33 = [CALL_ID]`, `34 = [THINK]`, `35 = [/THINK]`, `36 = [MODEL_SETTINGS]`, `37 = [/MODEL_SETTINGS]`
- **Wire Format:**
  `<s>` + `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]` (optional) + `[AVAILABLE_TOOLS]<json>[/AVAILABLE_TOOLS]` (if tools) + `[MODEL_SETTINGS]{"reasoning_effort": "<low|high|max>"}[/MODEL_SETTINGS]` + alternating `[INST]...[/INST]` / `[THINK]...[/THINK]<text>[TOOL_CALLS]<name>[ARGS]<json></s>` / `[TOOL_RESULTS]...[/TOOL_RESULTS]`.
- **Role-Alternation Sanitizer (beats `chonk.cpp` Jinja crash!):** Merge consecutive `user` messages (with `\n\n`), merge consecutive `system` messages at the start, fold mid-conversation `system`/`developer` messages cleanly into the next `user` turn, and drop empty trailing assistant messages so OpenAI/Anthropic agent clients NEVER get HTTP 500 alternation errors.

---

## 4. Complete Feature Parity Matrix (`qwen4-35b-a3b` + `qwen3.8-flash-next` -> `nemochonk`)

Every feature already built in `nefon` for `qwen4-35b-a3b` and `qwen3.8-flash-next` MUST be wired for `nemochonk`:

| # | Feature Area | Existing `nefon` Reference | NemoChonk Implementation | Task |
|---|---|---|---|---|
| 1 | **MXFP4 + GGML Quants** | `ggml_quants.{cuh,cu}` (`Q8_0`, `Q2_K..Q6_K`) | Add `MXFP4` (`39`) CPU/GPU dequant/GEMV/linear + 2-matrix `ReluClamp(16)^2` MoE kernels | Task 1 |
| 2 | **In-Graph Zero-Copy MoE Cache** | `MappedHostExpertStore` + `InGraphMoeCache` (PR #66, `--moe-cache-fit`, `--moe-cache-mib`, `--moe-fill-ctas`, 8-class Decayed-CRF LRU, 4-CTA `__ldcs`, prefill borrow) | Add `gate_bytes == 0` guard for 2-tensor MoE + `NemoChonkMoePool` + **Shortcut MoE Overlap** (overlap PCIe `__ldcs` fill behind GDP3/MQA + Shared Expert!) + unified M=1 CUDA Graph! | Tasks 2, 7, 8 |
| 3 | **3-Tier KV & Prefix Cache** | `PrefixRingCache` (L2 DRAM), `PrefixDiskSpill` (L3 NVMe `--prefix-spill-dir`/`--ssd-kv-dir`), `KVarN` (`--kv-cache int8\|kvarn-k4v4\|kvarn-k4v2`), `--session-resume` | Snapshot GDP3 (`30.2 MiB`) + MQA KV + Indexer K in host-RAM prefix ring + L3 NVMe disk spill + `--session-resume` + KVGov tenant salt isolation | Tasks 6, 9 |
| 4 | **PHOTON Long-Context Compression** | `Qwen4ExpEngine::forward_photon_middle` (`--prefill-profile photon`, `--photon-c 2\|4\|8`, `--photon-threshold`, `--photon-front-exact`) | Training-free Post-L2 RMS-preserving pool `C=2|4|8` across layers `0..1` (exact 1x Dense FFN) -> pool -> sweep `2..39` at `1/C` + exact head/tail preservation | Task 9 |
| 5 | **Speculative Decoding (3 Drafters)** | `Qwen4ExpDraftModel`, N-gram drafter, `GaaD-lite`, lossless `verify_draft_tokens` (`M <= 7`) | **Native MTP-2** (`--draft-model mtp-NemoChonk-Nano-*.gguf`, `--draft-k`) + **Prompt-Lookup N-gram** (`--no-ngram-draft`) + **Mistral `[TOOL_CALLS]` GaaD-lite** + O(1) GDP3/MQA/Indexer rollback | Tasks 3, 10 |
| 6 | **Continuous Batching** | `Qwen4ExpEngine::decode_batch` + `BatchJob` scheduler (`--max-batch 1..4`) | Multi-slot GDP3/MQA/Indexer state pools + batched dense & MoE decode sharing weights across `B` slots | Task 11 |
| 7 | **Multi-Tenant PHOTON-LSA Memory Bank** | `LsaMemoryBank` + `LsaAuthRegistry` + KVGov salting (`--memory-dir`, `--memory-acl`, `--memory-acl-strict-chat`, `/v1/memory/*`) | Wire full `/v1/memory/{ingest,recall,episode,drop_scope,forget,compact,stats,reload_acl}` + Bearer ACL + KVGov prefix cache salting into `NemoChonkHttpServer` | Tasks 9, 12 |
| 8 | **HTTP API, Tool Calling, Thinking, Telemetry** | `http_server.cpp` + `qwen4exp_http_server.cpp` + `server_helpers.hpp` + `web_ui.hpp` | OpenAI `/v1/chat/completions`, Anthropic `/v1/messages` & `/v1/messages/count_tokens`, `/v1/models`, `/health`, `/metrics`, `/api/stats`, Web UI (`/`, `/ui`), `reasoning_effort`, `think_budget`, `preserve_thinking`, `[TOOL_CALLS]` streaming & non-streaming, cancel, UTF-8 stream decoder, `moe_tail_skip` | Task 12 |
| 9 | **Repo Hygiene & HIP Compatibility** | `AGENTS.md`, `test_no_fork_or_shell.py`, `NEFON_USE_HIP` | Zero `popen`/`system`/`fork`, HIP `LANGUAGE HIP` entries in `CMakeLists.txt`, `#if !defined(__HIP_PLATFORM_AMD__)` guards, zero CPU sync inside CUDA Graph capture | Task 13 |
