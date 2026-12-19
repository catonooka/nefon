# NemoChonk-Nano-95B-A7B Support Implementation Plan (`nefon`)

> **For Local-Model Autonomous Execution:** Execute Tasks **1 through 13** sequentially in strict TDD order (Red -> Green -> Refactor -> Commit). **DO NOT** run Task 14 — Task 14 loads the 50 GiB full model and belongs strictly to the human operator after stopping the live `:8082` server.

**Goal:** Add first-class `ModelArch::NemoChonk` support to `nefon` with 100% mathematical parity to `chonk.cpp` (`NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf` + `mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf`) and 100% feature parity with `nefon`'s `qwen4-35b-a3b` and `qwen3.8-flash-next` engines (In-Graph Zero-Copy MoE Cache + Shortcut MoE Overlap, unified CUDA Graphs, 3-Tier KV & Prefix Ring + L3 NVMe spill, KVarN K4V4/K4V2, Post-L2 PHOTON, Native MTP-2 + N-gram + Mistral GaaD-lite speculative decoding, Continuous Batching, Multi-Tenant PHOTON-LSA `/v1/memory/*` + Bearer ACL + KVGov, OpenAI + Anthropic HTTP/SSE, Web UI, HIP build compatibility).

**Authoritative Spec:** `docs/specs/nemochonk-architecture-spec.md` (read before starting; every equation, tensor name, shape, quant type, epsilon, and clamp value is locked there).  
**Test Matrix & Progress Tracker:** `docs/specs/nemochonk-test-matrix.md`.

---

## 0. Execution Environment & Hard Invariants (READ FIRST)

### 0.1 Worktree & Pre-Configured Build Directory
- **Repo / Worktree:** `/home/hermes/llm/nefon-nemochonk` (branch `feat/nemochonk`, branched from `feat/in-graph-moe-cache`)
- **Build Directory (already configured with Ninja + gcc-13 + nvcc sm_86 + pcre2):** `/home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk`
- **Shell Setup (run once or prefix every `cmake` reconfigure):**
  ```bash
  export PKG_CONFIG_PATH="/home/hermes/local/pcre2/usr/lib/x86_64-linux-gnu/pkgconfig:${PKG_CONFIG_PATH:-}"
  ```
- **Incremental Build Command (fast: 2–10s per target):**
  ```bash
  cmake --build /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk --target <TARGET> -j $(nproc)
  ```
- **Full Reconfigure Command (only if `CMakeLists.txt` fails to auto-reconfigure):**
  ```bash
  export PKG_CONFIG_PATH="/home/hermes/local/pcre2/usr/lib/x86_64-linux-gnu/pkgconfig:${PKG_CONFIG_PATH:-}"
  cmake -S /home/hermes/llm/nefon-nemochonk/nefon \
        -B /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk \
        -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER=/usr/bin/gcc-13 \
        -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
        -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
        -DCMAKE_CUDA_ARCHITECTURES=86 \
        -DCMAKE_EXE_LINKER_FLAGS="-L/home/hermes/local/pcre2/usr/lib/x86_64-linux-gnu -Wl,-rpath,/home/hermes/local/pcre2/usr/lib/x86_64-linux-gnu"
  ```

### 0.2 Same-GPU VRAM Safety Ceiling (CRITICAL)
- A live LLM service (`chonk-8082-nemochonk.service`) runs on this same RTX 3090 GPU and leaves **`~3,104 MiB` free VRAM**.
- **HARD RULE:** Every unit/integration test in Tasks 1–13 MUST stay strictly under **`48 MiB` peak VRAM** (synthetic tiny dimensions only — NEVER open the real 50 GiB GGUF inside Tasks 1–13!).
- **NEVER** stop/restart `chonk-8082-nemochonk.service` or run `nefon-serve` on the real 95B checkpoint during Tasks 1–13.
- **NEVER** run `ctest` unfiltered without checking GPU tests first — `prefix_ring_cache` and `inkling2_engine` allocate large arenas (`> 2 GiB`) and will OOM alongside `:8082`. Always run targeted `-R` regexes as specified in each task!

### 0.3 Repository Invariants (`AGENTS.md`)
1. **No fork/shell:** Never introduce `system()`, `popen()`, `fork()`, `exec*()`, `posix_spawn()`, or `subprocess.*(shell=True)` in `nefon/include/` or `nefon/csrc/`. Verified by `ctest -R "^no_fork_or_shell$"`.
2. **HIP compatibility:**
   - Every new `.cu` file added to `nefon_core` or a test target in `nefon/CMakeLists.txt` MUST ALSO be added to the `if(NEFON_USE_HIP)` `set_source_files_properties(... PROPERTIES LANGUAGE HIP)` block in `nefon/CMakeLists.txt`.
   - Guard NVIDIA-only driver/runtime calls (`cudaPointerGetAttributes` on mapped host pointers, `cudaMemAdvise`, `__shfl_xor_sync` mask variants) with `#if !defined(__HIP_PLATFORM_AMD__)` following the pattern in `nefon/csrc/runtime/mapped_host_store.cu` and `nefon/csrc/runtime/in_graph_moe_cache.cu`.
3. **Zero CPU sync inside CUDA Graph capture:** During `cudaStreamBeginCapture` (M=1 unified graph), NEVER call `cudaStreamSynchronize`, `cudaDeviceSynchronize`, `cudaMemcpy` (synchronous), or `cudaMalloc`. Use only `cudaEventRecord` + `cudaStreamWaitEvent` and `cudaMemcpyAsync` on pinned host buffers!
4. **Commit Discipline:** Make one clean atomic git commit per completed task ONLY after its targeted CTest passes 100% and `no_fork_or_shell` passes.

---

## 0.4 Complete File Map (New vs Modified)

**Modified existing files:**
- `nefon/include/inkling2_config.hpp` — add `ModelArch::NemoChonk` + `"nemochonk"` in `detect_model_arch()`
- `nefon/include/ggml_quants.cuh` & `nefon/csrc/qwen4exp/ggml_quants.cu` — add `MXFP4` (`39`) dequant/dot/dispatch + 2-matrix `ReluClamp(16)^2` MoE kernels
- `nefon/csrc/runtime/mapped_host_store.cu` & `nefon/csrc/runtime/in_graph_moe_cache.cu` — guard `gate_bytes == 0` for 2-tensor (`up + down`) MoE architectures
- `nefon/include/tokenizer.hpp` & `nefon/csrc/tokenizer/qwen4_tokenizer.cpp` — add `tekken-num3` PCRE2 regex + Mistral v15 special tokens
- `nefon/include/serve_cli.hpp` & `nefon/csrc/server/main_serve.cpp` — wire `ModelArch::NemoChonk` dispatch & CLI flags (`--draft-model`, `--draft-k`, `--moe-cache-fit`, `--moe-cache-mib`, `--moe-fill-ctas`, `--kv-cache`, `--memory-dir`, `--memory-acl`, `--prefill-profile`, `--max-batch`, `--session-resume`)
- `nefon/CMakeLists.txt` — add all new `csrc/nemochonk/*.{cu,cpp}` sources, HIP language properties, and 12 new unit/integration test targets

**New files (`nefon/include/` and `nefon/csrc/nemochonk/`):**
- `nefon/include/nemochonk_config.hpp` — `NemoChonkConfig`, per-layer topology struct, GGUF metadata loader
- `nefon/include/nemochonk_chat.hpp` & `nefon/csrc/nemochonk/nemochonk_chat.cpp` — Mistral v15 chat encoder, role-alternation sanitizer, `[THINK]` / `[TOOL_CALLS]` parser, OpenAI/Anthropic converters, Mistral GaaD-lite jump-forward drafter
- `nefon/include/nemochonk_kernels.cuh` & `nefon/csrc/nemochonk/nemochonk_kernels.cu` — 3-stream HC read/write, `ReluClamp(16)^2`, LayerNorm(1e-6), RMSNorm(1e-5), L2Norm(1e-6), GDP3 Conv1D + rectangular `[128, 64]` recurrence (M=1, M>1, snapshot save/restore), 4-head Lightning Indexer + Top-K=2048 Sparse NoPE MQA (INT8 / KVarN K4V4 / KVarN K4V2)
- `nefon/include/nemochonk_moe.cuh` & `nefon/csrc/nemochonk/nemochonk_moe.cu` — `NemoChonkMoePool` (2-matrix MXFP4/Q2_K/Q8_0 Latent MoE + `InGraphMoeCache` + Shortcut MoE Overlap + unified CUDA Graph + prefill borrow + legacy fallback)
- `nefon/include/nemochonk_engine.hpp` & `nefon/csrc/nemochonk/nemochonk_engine.cu` — `NemoChonkEngine` (40-layer heterogeneous scheduler, unified M=1 CUDA Graph, Shortcut MoE Overlap, 3-Tier Prefix Ring + L3 NVMe spill + `--session-resume`, Post-L2 PHOTON, continuous batching, speculative verification)
- `nefon/include/nemochonk_draft.hpp` & `nefon/csrc/nemochonk/nemochonk_draft.cu` — `NemoChonkMtpDraft` (`blk.40` MTP-2 recursive drafter with optional `token_embd` sharing) + `NemoChonkNgramDrafter`
- `nefon/include/nemochonk_http_server.hpp` & `nefon/csrc/nemochonk/nemochonk_http_server.cpp` — Full HTTP server (OpenAI, Anthropic, `/health`, `/metrics`, `/api/stats`, Web UI, `/v1/memory/*` PHOTON-LSA + Bearer ACL + KVGov, `reasoning_effort`, `think_budget`, `preserve_thinking`, tool calls, cancel)

**New test files (`nefon/tests/`):**
1. `test_mxfp4_quants.cu` (Task 1)
2. `test_nemochonk_config_and_cache.cu` (Task 2)
3. `test_nemochonk_tokenizer_chat.cpp` (Task 3)
4. `test_nemochonk_hc_ffn.cu` (Task 4)
5. `test_nemochonk_gdp3.cu` (Task 5)
6. `test_nemochonk_mqa_indexer.cu` (Task 6)
7. `test_nemochonk_moe_pool.cu` (Task 7)
8. `test_nemochonk_engine_synthetic.cu` (Task 8)
9. `test_nemochonk_prefix_photon.cu` (Task 9)
10. `test_nemochonk_mtp_spec.cu` (Task 10)
11. `test_nemochonk_batch_decode.cu` (Task 11)
12. `test_nemochonk_http_contract.cu` (Task 12)

---

## Task 1: `MXFP4` (`GGML_TYPE_MXFP4 = 39`) Quants & 2-Matrix `ReluClamp(16)^2` MoE Kernels

**Spec Ref:** `docs/specs/nemochonk-architecture-spec.md` §3.1, §3.3  
**VRAM Budget:** `< 8 MiB`

### Files
- Modify: `nefon/include/ggml_quants.cuh`
- Modify: `nefon/csrc/qwen4exp/ggml_quants.cu`
- Modify: `nefon/CMakeLists.txt`
- Create: `nefon/tests/test_mxfp4_quants.cu`

### Implementation Details
1. In `nefon/csrc/qwen4exp/ggml_quants.cu`:
   - Add host & device lookup tables `h_kvalues_mxfp4[16]` / `__device__ __constant__ int8_t d_kvalues_mxfp4[16] = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12};`.
   - Add `__host__ __device__ __forceinline__ float e8m0_to_fp32_half(uint8_t e)`:
     - `uint32_t bits = (e == 0) ? 0x00400000u : (uint32_t(e) << 23);`
     - On device use `__uint_as_float(bits) * 0.5f`; on host use `std::memcpy` + `* 0.5f`.
   - Add `else if constexpr (TYPE == uint32_t(GgmlType::MXFP4))` branch to:
     - `dequant_group32<TYPE>(row, g32, out)` (17 bytes/block, `d = e8m0_to_fp32_half(b[0])`, split-half `b[1..16]`: low nibble -> `out[j]`, high nibble -> `out[j+16]`)
     - `dot_group32<TYPE>(row, g32, x)` (fast register accumulate of 16 low + 16 high nibbles, single multiply by `d`!)
   - Add `case uint32_t(GgmlType::MXFP4): FN<uint32_t(GgmlType::MXFP4)>(__VA_ARGS__); break;` to `DISPATCH_GGML_TYPE` (and any secondary type switch in `ggml_quants.cu` — grep `GgmlType::IQ2_S` inside `ggml_quants.cu` to catch 100% of switches!).
2. Add 2-matrix `ReluClamp(16)^2` MoE kernels declared in `nefon/include/ggml_quants.cuh` (for NemoChonk routed experts that have ONLY `up` and `down`, NO `gate`!):
   - `void launch_ggml_moe_up_relu2_m1(uint32_t up_type, const void* const* d_up_ptrs, const float* d_x, float* d_inter, int K_active, int FF, int D_in, cudaStream_t stream);`
     - Computes for each active expert `e in [0..K_active-1]` and row `r in [0..FF-1]`: `d_inter[e * FF + r] = nemochonk_relu_clamp_sqr(dot(up[e][r, :], d_x))` where `nemochonk_relu_clamp_sqr(z) = max(16.0f * tanhf(z * 0.0625f), 0.0f)^2`.
   - `void launch_ggml_moe_down_weighted_m1(uint32_t down_type, const void* const* d_down_ptrs, const float* d_inter, const float* d_weights, float* d_out, int K_active, int D_out, int FF, bool accum_into_out, cudaStream_t stream);`
     - Computes `d_out[d] = (accum_into_out ? d_out[d] : 0) + sum_{e=0}^{K_active-1} d_weights[e] * dot(down[e][d, :], d_inter[e, :])`.
   - `void launch_ggml_moe_expert_multi_m_relu2(uint32_t up_type, const void* d_up, uint32_t down_type, const void* d_down, const float* d_x_all, float* d_out_all, const int32_t* d_tok_indices, const float* d_tok_weights, int num_toks, int D, int FF, __nv_bfloat16* d_bf16_scratch, float* d_f32_scratch, cublasHandle_t cublas, cudaStream_t stream);`
     - Prefill M>1 path for a single expert: dequant `up` -> BF16 -> cuBLAS GEMM -> `ReluClamp(16)^2` -> dequant `down` -> cuBLAS GEMM -> scatter-add weighted by `d_tok_weights` into `d_out_all[d_tok_indices[i]]`.
3. Register `test_mxfp4_quants` in `nefon/CMakeLists.txt` (both standard + `NEFON_USE_HIP` block), label `gpu`.

### TDD Test Specification (`nefon/tests/test_mxfp4_quants.cu`)
Write test FIRST, verify fail, implement, verify pass:
- **Test 1.1 (`e8m0_edge_cases`):** Verify `e=0` (subnormal `0x00400000` -> `2^-127 * 0.5`), `e=127` (`1.0 * 0.5`), `e=128` (`2.0 * 0.5`), `e=134` (`128.0 * 0.5`), and all 16 nibble codes (`0..15`, including `-0` at code `8`) match `chonk.cpp` reference table bit-for-bit (`max_abs_err == 0.0f`).
- **Test 1.2 (`dequant_and_gemv_cpu_vs_gpu`):** Random MXFP4 matrix `[N=256, K=768]` (exact NemoChonk `D_lat=768` width!) and `[N=768, K=4096]` (`FF=4096`). Compare:
  - CPU `dequant_row_cpu` vs independent scalar reference (`max_abs_err == 0.0f`)
  - GPU `launch_ggml_dequant_bf16` vs CPU dequant (`max_abs_err <= 1e-2` BF16 rounding)
  - GPU `launch_ggml_gemv_f32` vs FP64 CPU golden dot product (`max_abs_err <= 1e-4`)
  - GPU `launch_ggml_linear` (`M=7`) vs FP64 CPU golden GEMM (`max_abs_err <= 2e-2` BF16 cuBLAS)
- **Test 1.3 (`moe_relu2_m1_and_multi_m`):** 10 synthetic MXFP4 experts (`D=768, FF=512`, `K_active=10`):
  - Verify `launch_ggml_moe_up_relu2_m1` + `launch_ggml_moe_down_weighted_m1` (`accum_into_out = false` and `true`, testing hit + miss split accumulation!) vs FP64 CPU oracle (`max_abs_err <= 5e-4`).
  - Verify `launch_ggml_moe_expert_multi_m_relu2` (`M=9`) vs FP64 CPU oracle (`max_abs_err <= 2e-2`).

### Verification & Commit
```bash
cmake --build /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk --target test_mxfp4_quants test_ggml_quants -j $(nproc)
ctest --test-dir /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk -R "^(mxfp4_quants|ggml_quants|no_fork_or_shell)$" --output-on-failure
```
Commit: `feat(nemochonk): add MXFP4 GGML quant support and 2-matrix ReluClamp^2 MoE kernels`

---

## Task 2: 2-Tensor (`gate_bytes == 0`) Support in `InGraphMoeCache` + `NemoChonkConfig` & Auto-Detection

**Spec Ref:** `docs/specs/nemochonk-architecture-spec.md` §1, §1.1, §2.4  
**VRAM Budget:** `< 16 MiB`

### Files
- Modify: `nefon/csrc/runtime/mapped_host_store.cu`
- Modify: `nefon/csrc/runtime/in_graph_moe_cache.cu`
- Modify: `nefon/include/inkling2_config.hpp`
- Create: `nefon/include/nemochonk_config.hpp`
- Modify: `nefon/CMakeLists.txt`
- Create: `nefon/tests/test_nemochonk_config_and_cache.cu`

### Implementation Details
1. **2-tensor (`gate_bytes == 0`) support in `MappedHostExpertStore` & `InGraphMoeCache`:**
   - In `nefon/csrc/runtime/mapped_host_store.cu`: audit `make_heterogeneous()`, `register_chunked()`, and `load_expert_slice()` to ensure `gate_bytes == 0` allocates `0` bytes for gate, skips zero-length `cudaHostRegister` chunks, and sets `d_gate_bases[l] = nullptr` cleanly.
   - In `nefon/csrc/runtime/in_graph_moe_cache.cu`:
     - In `InGraphMoeCache::init()`: when `max_gate_bytes_ == 0`, skip allocating `d_bank_gate_` (`nullptr`).
     - In `launch_moe_cache_fill_tensor()`: early-return if `copy_bytes == 0 || d_src_base == nullptr || d_bank == nullptr`.
     - In `launch_moe_cache_fill_split_join()`: skip Gate fill launch when `copy_g_bytes == 0`.
     - In `stream_prefill_layer()`: skip Gate copy when `copy_g_bytes == 0`.
2. **Model architecture detection (`nefon/include/inkling2_config.hpp`):**
   - Add `NemoChonk` to `enum class ModelArch`.
   - In `detect_model_arch(const std::string& model_path)`: for `.gguf` files, read `general.architecture`; if `"nemochonk"`, return `ModelArch::NemoChonk`.
3. **`nefon/include/nemochonk_config.hpp`:**
   - Define `struct NemoChonkLayerSpec { bool has_mqa; bool has_gdp3; bool has_dense_ffn; bool has_moe; int n_head_kv; int ff_dense; int ff_exp; int moe_layer_idx; int gdp3_layer_idx; int mqa_layer_idx; };`
   - Define `struct NemoChonkConfig` with every hyperparameter in Spec §1 + `std::vector<NemoChonkLayerSpec> layers` + counts `n_gdp3_layers`, `n_mqa_layers`, `n_moe_layers`, `n_dense_ffn_layers`, `n_nextn_layers`.
   - Implement `static NemoChonkConfig from_gguf(const GgufLoader& loader)` parsing all `nemochonk.*` keys (handling both scalar and per-layer array forms for `head_count_kv`, `feed_forward_length`, `expert_feed_forward_length`; defaulting `ssm_decay_min = 0.0f`, `router_bias_on_logits = (router_bias_space == "logit")`, `relu_clamp = 16.0f`, `ssm_householder_count = 3`, `expert_weights_scale = 3.16f`, `expert_weights_norm = true`).
   - Add helper `bool is_mtp_draft() const { return n_nextn_layers > 0; }`.

### TDD Test Specification (`nefon/tests/test_nemochonk_config_and_cache.cu`)
- **Test 2.1 (`heterogeneous_config_parsing`):** Build a minimal valid synthetic GGUF file in `$TMPDIR` with NemoChonk metadata (6 layers: L0 GDP3+DenseFFN, L1 GDP3-only, L2 MQA+MoE, L3 GDP3+MoE, L4 MQA+MoE, L5 GDP3+DenseFFN), verify `detect_model_arch(path) == ModelArch::NemoChonk` and `NemoChonkConfig::from_gguf()` extracts every count, index mapping (`moe_layer_idx`, `gdp3_layer_idx`, `mqa_layer_idx`), `router_bias_on_logits`, `ssm_decay_min`, and `is_mtp_draft() == false`. Repeat with `nextn_predict_layers = 1` -> `is_mtp_draft() == true`.
- **Test 2.2 (`in_graph_moe_cache_zero_gate_bytes`):** Instantiate `MappedHostExpertStore::make_heterogeneous()` with 2 layers × 16 experts, `gate_bytes = 0`, `up_bytes = 4096`, `down_bytes = 4096` (MXFP4-like 2-tensor layout, `< 4 MiB` total). Initialize `InGraphMoeCache` with `num_slots = 12` (`< 2 MiB` VRAM). Run:
  - Cold miss fill via `launch_moe_cache_assign` + `launch_moe_cache_fill_split_join` + `launch_moe_cache_book_update`, verify `d_bank_up` and `d_bank_down` contain byte-exact copies of host slab data and `d_bank_gate == nullptr`.
  - Repeat same experts -> verify `hits == K`, `misses == 0`.
  - Run inside `cudaStreamBeginCapture` / `cudaGraphInstantiate` / `cudaGraphLaunch` -> verify zero CUDA error and exact byte fidelity.
  - Run `stream_prefill_layer` with `gate_bytes == 0` -> verify zero CUDA error and exact byte fidelity.

### Verification & Commit
```bash
cmake --build /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk --target test_nemochonk_config_and_cache test_mapped_host_store test_qwen4exp_moe_cache_parity -j $(nproc)
ctest --test-dir /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk -R "^(nemochonk_config_and_cache|mapped_host_store|qwen4exp_moe_cache_parity|no_fork_or_shell)$" --output-on-failure
```
Commit: `feat(nemochonk): support 2-tensor MoE cache layouts and add NemoChonkConfig + arch detection`

---

## Task 3: `tekken-num3` Tokenizer, Mistral v15 `NemoChonkChatEncoder`, and Mistral GaaD-Lite

**Spec Ref:** `docs/specs/nemochonk-architecture-spec.md` §3.8  
**VRAM Budget:** `0 MiB` (CPU-only)

### Files
- Modify: `nefon/include/tokenizer.hpp`
- Modify: `nefon/csrc/tokenizer/qwen4_tokenizer.cpp`
- Create: `nefon/include/nemochonk_chat.hpp`
- Create: `nefon/csrc/nemochonk/nemochonk_chat.cpp`
- Modify: `nefon/CMakeLists.txt`
- Create: `nefon/tests/test_nemochonk_tokenizer_chat.cpp`

### Implementation Details
1. **Tekken-num3 pre-tokenizer in `Qwen4Tokenizer` (`tokenizer.hpp` / `qwen4_tokenizer.cpp`):**
   - Store `std::string pre_type_` read from GGUF `"tokenizer.ggml.pre"`.
   - When `pre_type_ == "tekken-num3"` (or `"tekken"`), compile the exact `TEKKEN_NUM3_PAT_STR` from Spec §3.8 with PCRE2 (`PCRE2_UTF | PCRE2_UCP`).
   - Load BOS/EOS/control token IDs from GGUF (`tokenizer.ggml.bos_token_id` -> `1`, `eos_token_id` -> `2`, `token_type == 3` control tokens `[INST]`, `[/INST]`, `[AVAILABLE_TOOLS]`, `[/AVAILABLE_TOOLS]`, `[TOOL_RESULTS]`, `[/TOOL_RESULTS]`, `[TOOL_CALLS]`, `[SYSTEM_PROMPT]`, `[/SYSTEM_PROMPT]`, `[ARGS]`, `[CALL_ID]`, `[THINK]`, `[/THINK]`, `[MODEL_SETTINGS]`, `[/MODEL_SETTINGS]`).
   - Verify GPT-2 byte-unicode decoding (`'Ā'` -> `0x00`, `'Ġ'` -> `0x20`) + rank-by-token-ID BPE (`ignore_merges = true`) matches `chonk.cpp`.
2. **`NemoChonkChatEncoder` (`nemochonk_chat.{hpp,cpp}`):**
   - Exact Mistral v15 formatting with:
     - `reasoning_effort` (`"low"`, `"high"`, `"max"`, `"none"`): emits `[MODEL_SETTINGS]{"reasoning_effort": "..."}[/MODEL_SETTINGS]`; when `"none"` or `enable_thinking == false`, pre-fills `[THINK][/THINK]` right after `[/INST]` so the model skips reasoning cleanly.
     - **Role-Alternation Sanitizer** (prevents `chonk.cpp` Jinja crash!):
       - Coalesce multiple leading `system` / `developer` messages into one `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`.
       - Fold any mid-conversation `system`/`developer` messages cleanly into the next `user` message (prefixed `[System note]: ...`).
       - Merge consecutive `user` messages with `\n\n`.
       - Merge consecutive `assistant` messages cleanly.
       - Never throw on non-alternating client transcripts!
     - Tool definitions serialized into `[AVAILABLE_TOOLS]<json>[/AVAILABLE_TOOLS]` (supporting both OpenAI `function` and Anthropic `input_schema` shapes).
     - Tool call parsing (both streaming state machine and complete-response parser):
       - Parses `[THINK]...[/THINK]` into `reasoning_content` (OpenAI) / `thinking` block (Anthropic).
       - Parses one or more `[TOOL_CALLS]<fn_name>[ARGS]<json_args>` (with optional `[CALL_ID]<id>`), emitting structured `ToolCall{id, name, arguments}`.
       - Handles `preserve_thinking` flag (controls whether prior-turn `[THINK]...[/THINK]` blocks are preserved in prompt history).
       - Handles `think_budget` force-close sequence: injects token ID `35` (`[/THINK]`) cleanly when thinking tokens hit budget.
   - **Mistral `[TOOL_CALLS]` GaaD-Lite Jump-Forward Drafter:**
     - Deterministic JSON grammar jump-forward after `[TOOL_CALLS]<name>[ARGS]` emitting structural keys (`{"`, `": `, `", "`, `}`) matching the declared tool schema (zero VRAM, boosts tool-call throughput by 1.3–1.8×!).

### TDD Test Specification (`nefon/tests/test_nemochonk_tokenizer_chat.cpp`)
- **Test 3.1 (`tekken_num3_digit_grouping`):** Verify right-aligned 3-digit chunking via PCRE2 on `"1234567"` -> `["1", "234", "567"]`, `"12345"` -> `["12", "345"]`, `"1234"` -> `["1", "234"]`, `"123"` -> `["123"]`, Unicode Cyrillic/emoji, and special control tokens (`[INST]`, `[THINK]`, `[TOOL_CALLS]`, `[ARGS]`) never split by BPE.
- **Test 3.2 (`mistral_v15_prompt_roundtrip`):** Verify exact wire string for system + tools + `reasoning_effort="high"` + multi-turn user/assistant/tool_call/tool_result matches Spec §3.8 character-for-character.
- **Test 3.3 (`role_alternation_sanitizer`):** Pass pathological transcripts (2 consecutive `user` messages, mid-chat `system` message, missing `user` before `tool`) -> verify zero crash and strictly valid alternating `[INST]...[/INST]` output!
- **Test 3.4 (`streaming_think_and_tool_parser`):** Feed chunked token streams (1 token at a time, including split UTF-8 and nested JSON braces in `[TOOL_CALLS]get_weather[ARGS]{"city":"Kyiv","opts":{"a":1}}`) -> verify exact `reasoning_delta`, `content_delta`, and parsed `ToolCall` structs.
- **Test 3.5 (`gaad_lite_tool_jump_forward`):** Feed schema `{"properties":{"path":{"type":"string"},"limit":{"type":"integer"}},"required":["path","limit"]}` after `[TOOL_CALLS]read_file[ARGS]` -> verify deterministic jump-forward tokens for `{"path":"` and `","limit":`.

### Verification & Commit
```bash
cmake --build /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk --target test_nemochonk_tokenizer_chat -j $(nproc)
ctest --test-dir /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk -R "^(nemochonk_tokenizer_chat|no_fork_or_shell)$" --output-on-failure
```
Commit: `feat(nemochonk): add tekken-num3 tokenizer, Mistral v15 chat encoder, and tool GaaD-lite`

---

## Task 4: 3-Stream Hyper-Connections, `ReluClamp(16)^2`, LayerNorm(1e-6), RMSNorm(1e-5), and L2Norm(1e-6) CUDA Kernels

**Spec Ref:** `docs/specs/nemochonk-architecture-spec.md` §3.2, §3.3, §3.4(4), §3.5(1)  
**VRAM Budget:** `< 12 MiB`

### Files
- Create: `nefon/include/nemochonk_kernels.cuh`
- Create: `nefon/csrc/nemochonk/nemochonk_kernels.cu`
- Modify: `nefon/CMakeLists.txt`
- Create: `nefon/tests/test_nemochonk_hc_ffn.cu`

### Implementation Details
Implement and expose in `namespace hf::nemochonk`:
1. `launch_hc_init_streams(const float* d_embed, float* d_streams, int M, int S, int H, cudaStream_t stream)` — broadcasts `d_embed[m, h]` to `d_streams[m, s, h]` for all `s in [0..S-1]`.
2. `launch_hc_read_rmsnorm(const float* d_streams, const float* d_read_w, const float* d_norm_w, float* d_out, int M, int S, int H, float eps, cudaStream_t stream)` — fused stream weighted sum (`sum_s read_w[s] * streams[m, s, h]`) + RMSNorm(`eps = 1e-5f`) × `norm_w[h]` in ONE kernel launch (one warp-reduced block per token!).
3. `launch_hc_write_mix(float* d_streams, const float* d_mix_w, const float* d_write_w, const float* d_update, int M, int S, int H, cudaStream_t stream)` — in-place update using registers:
   `new_s[s_out] = sum_{s_in} d_mix_w[s_out * S + s_in] * old_s[s_in] + d_write_w[s_out] * d_update[m, h]`.
4. `launch_relu_clamp_sqr_inplace(float* d_x, int64_t n, float limit, cudaStream_t stream)` — `x = max(limit * tanhf(x / limit), 0.0f)^2` (`limit = 16.0f`).
5. `launch_layernorm_f32(const float* d_x, const float* d_w, const float* d_b, float* d_out, int M, int D, float eps, cudaStream_t stream)` — exact mean + variance LayerNorm (`eps = 1e-6f`) with weight & bias (for Lightning Indexer `q_norm` `D=3072` and `k_norm` `D=128`).
6. `launch_rmsnorm_f32(const float* d_x, const float* d_w, float* d_out, int M, int D, float eps, cudaStream_t stream)` — supports `D=3072`, `D=768` (`ffn_routed_norm`), and `D=64` per-head.
7. `launch_vec_add_inplace(float* d_dst, const float* d_src, int64_t n, cudaStream_t stream)`.

### TDD Test Specification (`nefon/tests/test_nemochonk_hc_ffn.cu`)
- Compare every kernel (`M = 1` and `M = 17`, `S = 3`, `H = 3072`, `D_lat = 768`, `D_idx = 128`) against independent FP64 CPU reference:
  - `hc_init` + `hc_read_rmsnorm` + `hc_write_mix` (with non-symmetric `mix_w[3,3]` to catch transpose bugs!): `max_abs_err <= 2e-5`.
  - `relu_clamp_sqr` across edge inputs `{-100.0, -1.0, 0.0, 1e-4, 8.0, 16.0, 50.0, 1000.0}`: verify exact clamp ceiling `256.0f` and `max_abs_err <= 1e-5`.
  - `layernorm_f32` (`D=3072` and `D=128`, `eps=1e-6f`) and `rmsnorm_f32` (`D=768`, `eps=1e-5f`): `max_abs_err <= 1e-5`.
  - Verify all kernels capture & replay cleanly inside `cudaStreamBeginCapture` / `cudaGraphLaunch`.

### Verification & Commit
```bash
cmake --build /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk --target test_nemochonk_hc_ffn -j $(nproc)
ctest --test-dir /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk -R "^(nemochonk_hc_ffn|no_fork_or_shell)$" --output-on-failure
```
Commit: `feat(nemochonk): add 3-stream Hyper-Connections, ReluClamp^2, and norm CUDA kernels`

---

## Task 5: Native Rectangular GDP3 (Gated Delta Product Order-3) CUDA Kernels + Rollback Snapshots

**Spec Ref:** `docs/specs/nemochonk-architecture-spec.md` §3.4  
**VRAM Budget:** `< 24 MiB`

### Files
- Modify: `nefon/include/nemochonk_kernels.cuh`
- Modify: `nefon/csrc/nemochonk/nemochonk_kernels.cu`
- Modify: `nefon/CMakeLists.txt`
- Create: `nefon/tests/test_nemochonk_gdp3.cu`

### Implementation Details
Implement and expose in `namespace hf::nemochonk`:
1. `launch_gdp3_conv1d_silu(const float* d_q, const float* d_k, const float* d_v, const float* d_conv_w, float* d_conv_state, float* d_mixed, int M, int C_q, int C_k, int C_v, int K_conv, float* d_conv_hist, int max_hist_steps, cudaStream_t stream)`:
   - Concatenates `[d_q (3072), d_k (9216), d_v (4608)] -> C = 16896` on the fly (zero separate concat copy!).
   - Causal depthwise Conv1D (`K_conv = 4`, `state_len = 3`) updating `d_conv_state[3, C]` in place, writing `silu(conv)` to `d_mixed[M, C]`.
   - When `d_conv_hist != nullptr`, saves post-step `conv_state` after each token `t in [0..M-1]` into `d_conv_hist[t * 3 * C ..]` for O(1) speculative verify rollback!
2. `launch_gdp3_l2_norm_qk(float* d_mixed, int M, int H_ssm, int S_k, int R, float eps, cudaStream_t stream)`:
   - Applies exact `build_gdn_l2_norm` (`eps = 1e-6f`, `S_k = 128`) in place to `q` (`[M, H_ssm, 128]`) and `k` (`[M, R, H_ssm, 128]`) inside `d_mixed`.
3. `launch_gdp3_alpha_beta_prep(const float* d_alpha_raw, const float* d_dt_bias, const float* d_a, const float* d_beta_raw, float* d_g, float* d_beta, int M, int H_ssm, int R, float decay_min, cudaStream_t stream)`:
   - `g = softplus(alpha + dt_bias) * a`; if `decay_min < 0.0f`, `g = clamp(g, decay_min, 0.0f)`.
   - `beta = sigmoid(beta_raw)`.
4. `launch_gdp3_recurrence_rect(const float* d_mixed, const float* d_g, const float* d_beta, float* d_state, float* d_out, int M, int H_ssm, int S_k, int S_v, int R, float* d_state_hist, cudaStream_t stream)`:
   - **Native rectangular `[S_v=64, S_k=128]` per head** (matches `chonk.cpp` `COMPACT` mode: `24 MiB` total across 32 layers instead of `48 MiB`!).
   - One block per `(head, col_tile)` (`gridDim = (H_ssm, S_v / COLS_PER_BLOCK)` with `blockDim = 128` threads matching `S_k = 128`, keeping the entire 128-element state row in registers across all `M` tokens and all `R = 3` Householder updates!).
   - Exact update per token `t`:
     1. `s *= expf(g[t, h])`
     2. For `r = 0..2`: `dot = warp_block_reduce_sum(s * k[t, r, h, tid])`; `e = beta[t, r, h] * (v[t, r, h, col] - dot)`; `s += k[t, r, h, tid] * e`
     3. `out[t, h, col] = warp_block_reduce_sum(s * q[t, h, tid]) * (1.0f / sqrtf(float(S_k)))`
     4. If `d_state_hist != nullptr`: store `s` to `d_state_hist[((t * H_ssm + h) * S_v + col) * S_k + tid]`.
   - Store final `s` back to `d_state`.
5. `launch_gdp3_gate_rmsnorm(const float* d_out, const float* d_gate_raw, const float* d_ssm_norm, float* d_y, int M, int H_ssm, int S_v, float eps, cudaStream_t stream)`:
   - `tmp = d_out * silu(d_gate_raw)`, per-head RMSNorm over `S_v = 64` (`eps = 1e-5f`), multiply elementwise by `d_ssm_norm[h * S_v + col]` (`length = 1536`!).
6. `launch_gdp3_rollback(float* d_state, const float* d_state_hist, float* d_conv_state, const float* d_conv_hist, int accept_idx, size_t state_floats, size_t conv_floats, cudaStream_t stream)` — O(1) D2D restore from `hist[accept_idx]` (when `accept_idx >= 0`) or pre-verify snapshot!

### TDD Test Specification (`nefon/tests/test_nemochonk_gdp3.cu`)
- **Test 5.1 (`gdp3_single_and_multi_token_vs_fp64_oracle`):** Real head geometry (`H_ssm=24, S_k=128, S_v=64, R=3, K_conv=4`, 1 layer = `0.75 MiB` state!):
  - Run `M=1` step-by-step for 8 tokens vs independent FP64 CPU reference (including `decay_min = -4.0f` and `decay_min = 0.0f`): `max_abs_err <= 5e-5` on output AND final `[24, 64, 128]` state AND `conv_state`.
  - Run `M=8` chunked prefill in ONE call vs 8 sequential `M=1` calls: verify **bit-close equivalence** (`max_abs_err <= 2e-5`) on both output and state!
- **Test 5.2 (`gdp3_spec_verify_rollback_exact`):** Run `M=5` with `d_state_hist`/`d_conv_hist`, rollback to `accept_idx = 2`, then advance 2 new tokens -> verify output & final state match a clean run of `[tok0, tok1, tok2, new3, new4]` to `max_abs_err <= 1e-6`!
- **Test 5.3 (`gdp3_cuda_graph_capture`):** Capture full M=1 GDP3 step into a CUDA Graph, replay 4 steps with host-updated inputs -> verify exact match against eager execution.

### Verification & Commit
```bash
cmake --build /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk --target test_nemochonk_gdp3 -j $(nproc)
ctest --test-dir /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk -R "^(nemochonk_gdp3|no_fork_or_shell)$" --output-on-failure
```
Commit: `feat(nemochonk): add native rectangular GDP3 CUDA kernels with spec-verify rollback`

---

## Task 6: 4-Head Lightning Indexer + Causal Top-K=2048 Sparse NoPE MQA + INT8 / KVarN KV Cache

**Spec Ref:** `docs/specs/nemochonk-architecture-spec.md` §3.5  
**VRAM Budget:** `< 32 MiB`

### Files
- Modify: `nefon/include/nemochonk_kernels.cuh`
- Modify: `nefon/csrc/nemochonk/nemochonk_kernels.cu`
- Modify: `nefon/CMakeLists.txt`
- Create: `nefon/tests/test_nemochonk_mqa_indexer.cu`

### Implementation Details
1. **MQA KV Cache Formats (`enum class NemoChonkKvMode { INT8 = 0, KVARN_K4V4 = 1, KVARN_K4V2 = 2 }`)**:
   - `INT8` (default): per-token symmetric INT8 quantization for K (`[256]`) and V (`[256]`) with FP32 per-head scale (`1 KV head -> 520 B/tok/layer` -> 8 layers × 64K = `260 MiB`!).
   - `KVARN_K4V4` / `KVARN_K4V2`: reuse/adapt `nefon/include/kvarn_kv.cuh` packing for `head_dim = 256` (4-bit K + 4-bit or 2-bit V, halving KV footprint for 256K–1M contexts).
   - `Indexer K Cache`: FP16 `[max_seq, 128]` (`256 B/tok/layer`, 8 layers × 64K = `128 MiB`) with optional INT8 mode.
2. **4-Head Lightning Indexer kernels:**
   - `launch_indexer_write_k(const float* d_k_idx_f32, __half* d_k_cache, int M, int past_len, int D_idx, cudaStream_t stream)` (always runs on every MQA layer!).
   - `launch_indexer_score_and_topk(const float* d_q_idx, const float* d_w_idx, const __half* d_k_cache, int32_t* d_topk_idx, float* d_scores_scratch, int M, int past_len, int D_idx, int H_idx, int top_k, cudaStream_t stream)`:
     - Computes `score[m, p] = sum_{h=0}^{3} max(dot(q_idx[m, h, :], fp16_to_f32(k_cache[p, :])), 0.0f) * (w_idx[m, h] * (1.0f / sqrtf(float(D_idx * H_idx))))` for `p <= past_len + m`, `-inf` for `p > past_len + m`.
     - Selects exact top `top_k` (`2048` in prod; parameterizable in tests e.g. `top_k = 32`!) indices via fast block/radix threshold selection (reuse radix/histogram top-K technique from `dsv41_kernels.cu` — zero host sync, 100% CUDA-Graph capturable!).
     - Supports indirect device `const int32_t* d_past_len` overload so M=1 unified CUDA Graph advances `past_len` without recapturing!
3. **NoPE MQA Attention (`N_q = 16, N_kv = 1, D = 256`, scale = `1/16`, ZERO RoPE!):**
   - `launch_mqa_append_kv(...)` (supports `INT8`, `KVARN_K4V4`, `KVARN_K4V2`, device `d_past_len` for CUDA Graphs).
   - `launch_mqa_nope_attend_dense(...)` — Flash-style online-softmax MQA when `n_kv <= top_k` (M=1 split-K fast path + M>1 prefill path).
   - `launch_mqa_nope_attend_sparse(...)` — attends strictly over `d_topk_idx[m, 0..top_k-1]` when `n_kv > top_k`!
   - **Graph-safe dispatcher:** `launch_mqa_nope_attend(...)` takes device `d_past_len` and automatically branches dense (`n_kv <= top_k`) vs sparse (`n_kv > top_k`) inside the kernel OR selects top-K = `min(n_kv, top_k)` so a single CUDA Graph works seamlessly across the `n_kv = 2048` boundary!

### TDD Test Specification (`nefon/tests/test_nemochonk_mqa_indexer.cu`)
- **Test 6.1 (`dense_mqa_nope_parity`):** `N_q=16, N_kv=1, D=256, n_kv=64, M=1` and `M=7`. Verify `INT8`, `KVARN_K4V4`, and `KVARN_K4V2` vs FP64 CPU reference:
  - `INT8`: `max_abs_err <= 2e-2` (quantization noise), cosine similarity `>= 0.9995`.
  - `KVARN_K4V4`: cosine similarity `>= 0.995`; `KVARN_K4V2`: cosine similarity `>= 0.985`.
  - Explicitly verify **NO RoPE** is applied (swapping identical K vectors at positions 5 and 50 yields identical attention scores!).
- **Test 6.2 (`lightning_indexer_topk_exact`):** `n_kv = 256`, `top_k = 32`, `H_idx = 4`, `D_idx = 128`, `M = 5` (causal!). Compare selected top-32 index sets (sorted) and sparse attention outputs against FP64 CPU oracle:
  - `100%` top-K recall on distinct scores (causal mask verified: zero indices `> past_len + m`!).
  - Sparse MQA output `max_abs_err <= 2e-2` vs CPU FP64 sparse attention oracle.
- **Test 6.3 (`mqa_indexer_cuda_graph_boundary`):** Capture M=1 MQA+Indexer step with device `d_past_len` advancing from `30` -> `31` -> `32` -> `33` across `top_k = 32` boundary without recapturing graph; verify every step matches eager oracle!

### Verification & Commit
```bash
cmake --build /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk --target test_nemochonk_mqa_indexer -j $(nproc)
ctest --test-dir /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk -R "^(nemochonk_mqa_indexer|no_fork_or_shell)$" --output-on-failure
```
Commit: `feat(nemochonk): add 4-head Lightning Indexer and sparse/dense NoPE MQA with INT8/KVarN KV`

---

## Task 7: `NemoChonkMoePool` (2-Matrix Latent MoE + `InGraphMoeCache` + Shortcut MoE Overlap)

**Spec Ref:** `docs/specs/nemochonk-architecture-spec.md` §3.6, §4 (#2)  
**VRAM Budget:** `< 48 MiB`

### Files
- Create: `nefon/include/nemochonk_moe.cuh`
- Create: `nefon/csrc/nemochonk/nemochonk_moe.cu`
- Modify: `nefon/CMakeLists.txt`
- Create: `nefon/tests/test_nemochonk_moe_pool.cu`

### Implementation Details
Model directly on `Qwen4ExpMoePool` (`nefon/include/qwen4exp_moe.cuh` / `nefon/csrc/qwen4exp/qwen4exp_moe.cu`), adapted cleanly for NemoChonk's **2-matrix (`up + down`) Latent MoE** + **Shortcut MoE Overlap**:
1. **Router kernel (`launch_nemochonk_router`):**
   - Computes `logits = ffn_gate_inp @ shortcut` (`[M, E]`, `F32`, `E=512`), `probs = sigmoid(logits)`.
   - `sel = (router_bias_on_logits ? logits : probs) + exp_probs_b`.
   - Exact top-`K_moe` (`10`) selection -> `d_topk_ids[M, K_moe]`, `d_topk_weights[M, K_moe]`.
   - Normalize `w[k] = (probs[id[k]] / max(sum_j probs[id[j]], 6.103515625e-5f)) * expert_weights_scale` (`3.16f`).
2. **Split-Phase Shortcut MoE Overlap API (NemoChonk's superpower!):**
   - `void begin_layer_async(int moe_layer, const float* d_shortcut, int M, cudaStream_t compute_stream);`
     - Runs router on `d_shortcut` -> writes `d_topk_ids`, `d_topk_weights`.
     - If `in_graph_cache_` active & `M == 1`: calls `InGraphMoeCache::launch_assign` -> `record(ev_assign_done_)` -> launches `launch_moe_cache_fill_split_join` (`gate_bytes = 0`!) on `stream_fill_` + `launch_book_update` on `stream_book_`!
     - Returns IMMEDIATELY to `compute_stream` so the engine runs **GDP3/MQA + Shared Expert + `ffn_latent_down @ shortcut`** completely overlapped with PCIe `__ldcs` cold-expert fills!
   - `void finish_layer(int moe_layer, const float* d_latent, float* d_routed_out, int M, __nv_bfloat16* d_bf16_scratch, float* d_f32_scratch, cublasHandle_t cublas, cudaStream_t compute_stream);`
     - **Path A (`in_graph_cache_` + `M == 1`, zero CPU sync, 100% CUDA Graph capturable!):**
       1. Run **hit** experts immediately on `d_latent` using `launch_ggml_moe_up_relu2_m1` + `launch_ggml_moe_down_weighted_m1` (masked to hit entries!).
       2. `cudaStreamWaitEvent(compute_stream, ev_up_ready_)` -> run **miss** `up + ReluClamp(16)^2`!
       3. `cudaStreamWaitEvent(compute_stream, ev_down_ready_)` -> run **miss** `down + weighted accum` (`accum_into_out = true`) into `d_routed_out`!
       4. `cudaStreamWaitEvent(compute_stream, ev_book_done_)`.
     - **Path B (`in_graph_cache_` + `M > 1` prefill):** borrow Tier-0 VRAM bank via `InGraphMoeCache::stream_prefill_layer()` (`gate_bytes = 0`), run `launch_ggml_moe_expert_multi_m_relu2` grouped by active expert, then `reset_directory_after_prefill()`.
     - **Path C (100% resident VRAM mode — used for MTP-2 draft `blk.40` or small synthetic models):** zero host slab, direct VRAM pointers!
     - **Path D (legacy LRU fallback when `--moe-cache-mib 0`):** synchronous `cudaMemcpyAsync` staging pool (parity with `Qwen4ExpMoePool`).
3. **Telemetry:** expose `MoeCacheStats stats()` (`enabled`, `num_slots`, `vram_mib`, `hits`, `misses`, `hit_rate`, `bytes_fetched`, `fill_ctas`) for `/health` and `/metrics`.

### TDD Test Specification (`nefon/tests/test_nemochonk_moe_pool.cu`)
- **Test 7.1 (`router_score_vs_logit_bias_space`):** Verify `router_bias_on_logits = false` (`"score"`) and `true` (`"logit"`), normalization floor `6.103515625e-5f`, and `scale = 3.16f` against CPU FP64 oracle (`max_abs_err <= 1e-5`, 100% top-10 ID match).
- **Test 7.2 (`in_graph_cache_parity_and_cuda_graph`):** Synthetic 2-layer × 32-expert MXFP4 `NemoChonkMoePool` (`H=256, D_lat=128, FF=256, K_moe=4`, `< 12 MiB` VRAM). Compare:
  - Resident Path C vs CPU FP64 oracle (`max_abs_err <= 5e-4`).
  - `InGraphMoeCache` Path A (with `num_slots = 16`, forcing cold misses + evictions + warm hits, with simulated overlapped work between `begin_layer_async` and `finish_layer`!) vs Resident Path C (`max_abs_err <= 1e-5`!).
  - Capture `begin_layer_async` + dummy overlap kernel + `finish_layer` into ONE CUDA Graph and replay 10 steps -> verify exact match and monotonic `hits + misses == 10 * 2 * 4`!
  - `M = 9` Prefill Path B (`stream_prefill_layer` borrow + reset) vs CPU FP64 oracle (`max_abs_err <= 2e-2`), followed by M=1 decode verifying clean directory reset!

### Verification & Commit
```bash
cmake --build /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk --target test_nemochonk_moe_pool -j $(nproc)
ctest --test-dir /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk -R "^(nemochonk_moe_pool|no_fork_or_shell)$" --output-on-failure
```
Commit: `feat(nemochonk): add NemoChonkMoePool with InGraphMoeCache and Shortcut MoE Overlap`

---

## Task 8: `NemoChonkEngine` Core Forward, Heterogeneous 40-Layer Scheduler & Unified M=1 CUDA Graph

**Spec Ref:** `docs/specs/nemochonk-architecture-spec.md` §1.1, §2, §3.2–§3.6  
**VRAM Budget:** `< 48 MiB`

### Files
- Create: `nefon/include/nemochonk_engine.hpp`
- Create: `nefon/csrc/nemochonk/nemochonk_engine.cu`
- Modify: `nefon/CMakeLists.txt`
- Create: `nefon/tests/test_nemochonk_engine_synthetic.cu`

### Implementation Details
1. **`NemoChonkEngine::load(const std::string& gguf_path, const NemoChonkOptions& opts)`:**
   - Loads `NemoChonkConfig` via `GgufLoader`.
   - Uploads all dense weights (`token_embd`, `output`, `output_norm`, `hc_head_read`, per-layer norms, HC matrices, GDP3 weights, MQA+Indexer weights, Dense FFN weights, Latent projections, shared experts, routers) into `StaticGpuArena` (100% VRAM resident).
   - Routes all `28` (or `n_moe_layers`) `ffn_up_exps` + `ffn_down_exps` into `NemoChonkMoePool` (selecting resident VRAM when total experts fit budget, else `MappedHostExpertStore` + `InGraphMoeCache` sized via `compute_moe_cache_budget` when `--moe-cache-fit` or `--moe-cache-mib > 0`).
   - Allocates GDP3 compact states (`n_gdp3_layers × [H_ssm, S_v, S_k]` + conv states), MQA KV caches (`INT8` / `KVarN K4V4` / `KVarN K4V2`), and Indexer K caches.
   - Exposes `const float* last_hidden_normed_device() const` (post-`hc_head_read` + `output_norm` — needed by MTP-2 drafter in Task 10!).
2. **Heterogeneous per-layer execution (`run_layer_m1` / `run_layer_chunk`):**
   - For each layer `l in [0..n_layers-1]`:
     - `cur = hc_read_rmsnorm(streams, hc_attn_read, attn_norm)`
     - If `layer.has_moe`: compute `shortcut = hc_read_rmsnorm(streams, hc_moe_read, ffn_pre_exp_norm)` and call `moe_pool_.begin_layer_async(layer.moe_layer_idx, shortcut, M, compute_stream_)` **BEFORE** running the mixer!
     - Run mixer: `GDP3` if `layer.has_gdp3`, else `MQA + Lightning Indexer` if `layer.has_mqa`.
     - `hc_write_mix(streams, hc_attn_mix, hc_attn_write, mixed)`
     - If `!layer.has_dense_ffn && !layer.has_moe`: **done with layer `l`!** (GDP3-only layer!)
     - `cur_ffn = hc_read_rmsnorm(streams, hc_ffn_read, ffn_norm)`
     - If `layer.has_dense_ffn`: `ffn_out = ffn_down @ ReluClamp16_sqr(ffn_up @ cur_ffn)`.
     - If `layer.has_moe`:
       - `shared = ffn_down_shexp @ ReluClamp16_sqr(ffn_up_shexp @ cur_ffn)` (still overlapped with cold fills!)
       - `latent = ffn_latent_down @ shortcut`
       - `moe_pool_.finish_layer(layer.moe_layer_idx, latent, routed_out, M, ...)`
       - `routed_out = rmsnorm(routed_out, ffn_routed_norm, 1e-5f)`
       - `ffn_out = shared + ffn_latent_up @ routed_out`
     - `hc_write_mix(streams, hc_ffn_mix, hc_ffn_write, ffn_out)`
   - Final head: `h_final = hc_read_rmsnorm(streams, hc_head_read, output_norm, 1e-5f)` -> `logits = output.weight @ h_final` (with fused greedy argmax option for M=1!).
3. **Unified M=1 CUDA Graph:**
   - When `moe_pool_.in_graph_cache_active()` (or resident VRAM), capture the **entire 40-layer M=1 step + lm_head** into ONE `cudaGraphExec_t`! Advance device `d_past_len_` inside the graph so zero graph recapture is needed across decode steps!
4. **Public Inference API:** `reset()`, `prefill(tokens, cancel_flag, progress_cb)`, `decode_step(token_id, out_logits)`, `decode_greedy(token_id)`, `get_logits_cpu()`, `seq_len()`, `stats()`.

### TDD Test Specification (`nefon/tests/test_nemochonk_engine_synthetic.cu`)
- Write a reusable helper header `nefon/tests/nemochonk_synthetic_gguf.hpp` that programmatically generates a tiny valid NemoChonk GGUF in `$TMPDIR` with ALL 4 layer archetypes (`L0`: GDP3+DenseFFN, `L1`: GDP3-only, `L2`: MQA+MoE, `L3`: GDP3+MoE, `L4`: MQA+MoE, `L5`: GDP3+DenseFFN; `H=128, S=3, V=256, H_ssm=4, S_k=32, S_v=16, N_q=4, N_kv=1, D_k=32, H_idx=4, D_idx=32, K_idx=8, E=8, K_moe=2, D_lat=64, FF_exp=128, FF_dense=192`, Q8_0 dense + MXFP4 experts -> `< 4 MiB` disk & `< 24 MiB` VRAM!).
- **Test 8.1 (`engine_end_to_end_vs_fp64_cpu_oracle`):** Implement an independent ~150-line FP64 CPU reference of the 6-layer NemoChonk forward pass in the test file. Feed 12 tokens (crossing `K_idx=8` sparse boundary!) via `prefill(9)` + 3 × `decode_step`:
  - Verify logits at every step match FP64 CPU oracle (`max_abs_err <= 2e-2`, cosine similarity `>= 0.999`, identical top-5 token ranking!).
- **Test 8.2 (`unified_cuda_graph_vs_eager_and_in_graph_cache`):** Run identical 12-token rollout in:
  1. Resident VRAM eager
  2. Resident VRAM unified CUDA Graph
  3. `InGraphMoeCache` (`num_slots = 8` out of `3 × 8 = 24` experts -> forces misses + evictions!) + unified CUDA Graph
  - Verify all three produce **identical greedy tokens** and logits within `max_abs_err <= 5e-4`!
- **Test 8.3 (`prefill_cancel_mid_chunk`):** Trigger `cancel_flag = true` mid-prefill -> verify clean early exit with zero CUDA error and clean `reset()` recovery.

### Verification & Commit
```bash
cmake --build /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk --target test_nemochonk_engine_synthetic -j $(nproc)
ctest --test-dir /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk -R "^(nemochonk_engine_synthetic|no_fork_or_shell)$" --output-on-failure
```
Commit: `feat(nemochonk): add NemoChonkEngine heterogeneous 40-layer forward and unified M=1 CUDA Graph`

---

## Task 9: 3-Tier Prefix Cache (L2 DRAM + L3 NVMe Spill + `--session-resume` + KVGov Salt) & Post-L2 PHOTON

**Spec Ref:** `docs/specs/nemochonk-architecture-spec.md` §4 (#3, #4)  
**VRAM Budget:** `< 48 MiB`

### Files
- Modify: `nefon/include/nemochonk_engine.hpp`
- Modify: `nefon/csrc/nemochonk/nemochonk_engine.cu`
- Modify: `nefon/CMakeLists.txt`
- Create: `nefon/tests/test_nemochonk_prefix_photon.cu`

### Implementation Details
1. **3-Tier Prefix State Ring Cache (`NemoChonkPrefixCache`):**
   - Snapshot payload per cached prefix boundary (pinned host RAM):
     - All `n_gdp3_layers` rectangular states (`[H_ssm, S_v, S_k]`) + conv states (`[3, C]`) = `30.2 MiB` on 95B-A7B
     - All `n_mqa_layers` MQA KV cache slices `[0..prefix_len-1]` + scales
     - All `n_mqa_layers` Indexer K cache slices `[0..prefix_len-1]`
   - Keyed by `prefix_hash(tokens, tenant_salt)` (reusing `nefon/include/prefix_hash.hpp` — KVGov tenant boundary salting guarantees zero cross-tenant prefix cache hits!).
   - **Tier L2:** Bounded host-RAM LRU ring (`--prefix-cache-slots` / `--prefix-cache-mib`).
   - **Tier L3:** Reuse `nefon/include/prefix_disk_spill.hpp` (`--prefix-spill-dir` / `--ssd-kv-dir` + `--prefix-spill-gb`) to spill evicted L2 snapshots to NVMe and transparently reload on hit!
   - **`--session-resume <dir>`:** Persist & reload full live state snapshot across process restarts (versioned binary header + config fingerprint validation).
2. **Training-Free Post-L2 PHOTON Mode-B Compression (`--prefill-profile photon`, `--photon-c 2|4|8`, `--photon-threshold`, `--photon-front-exact`):**
   - When `prefill` token count `>= photon_threshold` and `photon_c > 1`:
     - Run exact 1x prefill on front exact window (`front_exact` tokens) through all layers.
     - For middle span: run layers `0..1` (exact 1x Dense FFN + GDP3!) on `streams[M_mid, S, H]`, apply RMS-preserving `C`-to-1 pooling (`C in {2, 4, 8}`) across every stream `s in {0, 1, 2}` (using `post_l2_chunker` RMS-preserving formula `pooled = mean(chunk) * (mean_rms / rms(mean(chunk)))`), sweep layers `2..n_layers-1` at `1/C` token count (updating MQA KV + Indexer K + GDP3 at `1/C` length!), then run exact 1x tail window!

### TDD Test Specification (`nefon/tests/test_nemochonk_prefix_photon.cu`)
- **Test 9.1 (`prefix_cache_l2_hit_bit_exact`):** On the 6-layer synthetic GGUF, prefill `[t0..t11]` (saves snapshot at len 12), `reset()`, then prefill `[t0..t11, t12, t13]`:
  - Verify `prefix_cache_hits == 1`, `reused_tokens == 12`, only 2 suffix tokens computed, and final logits match cold full prefill `[t0..t13]` to **`max_abs_err <= 1e-5`**!
- **Test 9.2 (`kvgov_tenant_salt_isolation`):** Save prefix under `tenant_salt = 0x1111`, query identical tokens under `tenant_salt = 0x2222` -> verify `prefix_cache_hits == 0` (zero cross-tenant leakage!).
- **Test 9.3 (`prefix_l3_nvme_spill_and_session_resume`):** Set L2 slots = `1` + L3 spill dir in `$TMPDIR`. Insert prefix A, then prefix B (evicts A to disk), then query prefix A -> verify L3 disk hit reloads A with `max_abs_err <= 1e-5`! Save session snapshot to disk, create fresh `NemoChonkEngine`, load snapshot -> verify next `decode_step` matches original engine to `max_abs_err <= 1e-5`!
- **Test 9.4 (`photon_post_l2_compression_sanity`):** Run `prefill` with 40 tokens, `photon_c = 2`, `photon_threshold = 16`, `front_exact = 4`, tail = 4 -> verify zero NaN/Inf, compressed MQA KV len `< 40` (`4 + 16 + 4 = 24`), and subsequent decode steps run cleanly.

### Verification & Commit
```bash
cmake --build /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk --target test_nemochonk_prefix_photon -j $(nproc)
ctest --test-dir /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk -R "^(nemochonk_prefix_photon|no_fork_or_shell)$" --output-on-failure
```
Commit: `feat(nemochonk): add 3-tier prefix cache with L3 NVMe spill, KVGov salt, session resume, and PHOTON`

---

## Task 10: Native MTP-2 Drafter (`blk.40`), Prompt-Lookup N-Gram Drafter & Lossless Speculative Verification (`M <= 7`)

**Spec Ref:** `docs/specs/nemochonk-architecture-spec.md` §2.3, §3.7, §4 (#5)  
**VRAM Budget:** `< 48 MiB`

### Files
- Create: `nefon/include/nemochonk_draft.hpp`
- Create: `nefon/csrc/nemochonk/nemochonk_draft.cu`
- Modify: `nefon/include/nemochonk_engine.hpp`
- Modify: `nefon/csrc/nemochonk/nemochonk_engine.cu`
- Modify: `nefon/CMakeLists.txt`
- Create: `nefon/tests/test_nemochonk_mtp_spec.cu`

### Implementation Details
1. **`NemoChonkMtpDraft` (`nemochonk_draft.{hpp,cu}`):**
   - Loads standalone draft GGUF (`mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf`, `blk.{n_layer}.*`, i.e., `blk.40.*`).
   - Supports **zero-overhead `token_embd` weight sharing** with trunk (`share_trunk_embed = true` saves `432 MiB` VRAM on 95B-A7B; uses draft's own `token_embd` only if standalone).
   - Holds `blk.40` MQA + 4-head Indexer + Latent MoE (`Q2_K` 100% VRAM resident by default, or optional `InGraphMoeCache`) + `output.weight` (`Q3_K`), plus its own 1-layer MQA KV & Indexer K cache (only `34 MiB` at 64K!).
   - Implements exact Spec §3.7 forward pass (`enorm(e) || hnorm(h) -> eh_proj -> attn_norm -> MQA+Idx -> ffn_norm/pre_exp_norm -> Latent-MoE+Shared -> shared_head_norm -> output.weight`):
     - `ingest_trunk_states(tokens, d_trunk_h_normed, M)` — syncs MTP KV/Indexer cache with accepted trunk tokens.
     - `propose_tokens(int last_tok, const float* d_last_h_normed, int draft_k, std::vector<int>& out_draft_tokens)` — recursive MTP-2 (or arbitrary `draft_k = 1..6`) drafting (saves MTP `past_len` before drafting and restores after verification!).
2. **Drafter Hierarchy in `NemoChonkEngine`:**
   - Priority 1: **Mistral `[TOOL_CALLS]` GaaD-lite** (when inside structured tool-call JSON — deterministic 100% acceptance!).
   - Priority 2: **Prompt-Lookup N-Gram Drafter** (unless `--no-ngram-draft`, when exact n-gram suffix match found in prompt/history).
   - Priority 3: **Native MTP-2 Drafter** (when `--draft-model` loaded — proposes `draft_k` tokens, default `2`).
3. **Lossless Speculative Verification (`verify_draft_tokens`, `M <= 7`):**
   - Saves pre-verify `past_len` and enables `d_state_hist` / `d_conv_hist` across all 32 GDP3 layers.
   - Runs ONE `M = 1 + draft_k` forward pass (`[last_tok, draft_0, ..., draft_{k-1}]`), computes logits for all `M` positions.
   - Exact lossless greedy OR temperature/top-p rejection sampling (`draft_0` vs target distribution at pos `0`, etc.) returning `n_accepted in [0..draft_k]` + bonus token.
   - **O(1) Rollback:** rolls back all 32 GDP3 layers via `launch_gdp3_rollback(..., accept_idx)` and resets MQA + Indexer + MTP `past_len = pre_past_len + n_accepted + 1`!

### TDD Test Specification (`nefon/tests/test_nemochonk_mtp_spec.cu`)
- Extend `nemochonk_synthetic_gguf.hpp` to also emit a matching tiny synthetic MTP draft GGUF (`blk.6.*` with `nextn.enorm`, `hnorm`, `eh_proj`, `shared_head_norm`, MQA+Indexer, Q2_K/MXFP4 Latent MoE, Q3_K `output.weight`, `< 4 MiB`!).
- **Test 10.1 (`mtp_forward_vs_fp64_cpu_oracle`):** Verify `NemoChonkMtpDraft` 2-step recursive draft logits match independent FP64 CPU reference of Spec §3.7 (`max_abs_err <= 2e-2`, identical greedy draft tokens).
- **Test 10.2 (`lossless_spec_verify_equivalence`):** Generate 24 tokens with:
  1. Pure M=1 greedy decode (baseline)
  2. Speculative decode with `NemoChonkMtpDraft` (`draft_k = 2`)
  3. Speculative decode with adversarial half-wrong / all-wrong / all-right forced drafts (`draft_k = 4`, exercising `n_accepted = 0`, `n_accepted = 2`, and `n_accepted = 4`!)
  - **ASSERT 100% BIT-IDENTICAL 24-TOKEN SEQUENCE** across all 3 runs AND identical final GDP3/MQA/Indexer state (`max_abs_err <= 1e-4`)!
- **Test 10.3 (`ngram_drafter_exact_match`):** Feed repeated prompt pattern -> verify N-gram drafter hits and produces 100% identical tokens with `spec_accepted > 0`.

### Verification & Commit
```bash
cmake --build /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk --target test_nemochonk_mtp_spec -j $(nproc)
ctest --test-dir /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk -R "^(nemochonk_mtp_spec|no_fork_or_shell)$" --output-on-failure
```
Commit: `feat(nemochonk): add native MTP-2 drafter, n-gram drafter, and lossless M<=7 spec verify`

---

## Task 11: Continuous Batching (`--max-batch 1..4`)

**Spec Ref:** `docs/specs/nemochonk-architecture-spec.md` §4 (#6)  
**VRAM Budget:** `< 48 MiB`

### Files
- Modify: `nefon/include/nemochonk_engine.hpp`
- Modify: `nefon/csrc/nemochonk/nemochonk_engine.cu`
- Modify: `nefon/CMakeLists.txt`
- Create: `nefon/tests/test_nemochonk_batch_decode.cu`

### Implementation Details
1. Generalize `NemoChonkEngine` state pools to `max_batch_slots` (`1..4`, default `1`):
   - Per-slot GDP3 compact state (`30.2 MiB/slot`), per-slot MQA KV cache & Indexer K cache, per-slot `past_len`.
2. Add `decode_batch(const std::vector<int>& slot_ids, const std::vector<int>& tokens, std::vector<float*>& out_logits)`:
   - Batches all dense GEMMs (`QKV`, `wo`, `Dense FFN`, `Shared Expert`, `Latent down/up`, `lm_head`) with `M = B` so weight reads are amortized across all active slots!
   - Loops per-slot for slot-local GDP3 state & MQA/Indexer KV caches (launching compact per-slot kernels on `compute_stream_`).
   - Uses `NemoChonkMoePool` `M = B` expert grouping so experts shared by multiple slots are loaded only ONCE!

### TDD Test Specification (`nefon/tests/test_nemochonk_batch_decode.cu`)
- **Test 11.1 (`batch_b3_parity_vs_single_slot`):** Prefill 3 distinct prompts of different lengths (`5`, `9`, `13`, crossing `K_idx = 8`!) into slots `0, 1, 2`. Advance 8 decode steps via `decode_batch({0, 1, 2}, ...)`.
  - Compare every slot's 8 generated tokens and final logits against 3 independent single-slot runs: **100% identical tokens** and logits within `max_abs_err <= 2e-2`!
- **Test 11.2 (`dynamic_slot_join_leave`):** Finish slot 1 mid-batch, continue with `{0, 2}`, recycle slot 1 with a new prompt -> verify zero cross-slot contamination!

### Verification & Commit
```bash
cmake --build /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk --target test_nemochonk_batch_decode -j $(nproc)
ctest --test-dir /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk -R "^(nemochonk_batch_decode|no_fork_or_shell)$" --output-on-failure
```
Commit: `feat(nemochonk): add multi-slot continuous batching (max_batch 1..4)`

---

## Task 12: `NemoChonkHttpServer`, Full LSA `/v1/memory/*` + Bearer ACL + OpenAI/Anthropic + `main_serve.cpp` Wiring

**Spec Ref:** `docs/specs/nemochonk-architecture-spec.md` §4 (#7, #8)  
**VRAM Budget:** `< 48 MiB`

### Files
- Create: `nefon/include/nemochonk_http_server.hpp`
- Create: `nefon/csrc/nemochonk/nemochonk_http_server.cpp`
- Modify: `nefon/include/serve_cli.hpp`
- Modify: `nefon/csrc/server/main_serve.cpp`
- Modify: `nefon/CMakeLists.txt`
- Create: `nefon/tests/test_nemochonk_http_contract.cu`

### Implementation Details
Follow `Qwen4ExpHttpServer` (`nefon/csrc/qwen4exp/qwen4exp_http_server.cpp`) + `http_server.cpp` (for PHOTON-LSA `/v1/memory/*`) cleanly:
1. **HTTP Endpoints (100% parity):**
   - `GET /health` — JSON with `"status":"ok"`, `"arch":"nemochonk"`, `"model"`, `"context_length"`, `"moe_cache":{enabled, num_slots, vram_mib, hits, misses, hit_rate, bytes_fetched, fill_ctas}`, `"mtp_draft":{enabled, draft_k, accepted, proposed, acceptance_rate}`, `"prefix_cache":{hits, misses, l2_slots, l3_spill}`, `"kv_mode"`, `"lsa_memory":{enabled, scopes}`.
   - `GET /metrics` — Prometheus text exposition of all counters above + `tok_per_sec`, `ttft_ms`, `active_requests`.
   - `GET /api/stats`, `GET /`, `GET /ui` — reuse `web_ui.hpp`.
   - `GET /v1/models` — OpenAI model list.
   - `POST /v1/chat/completions` — OpenAI SSE & non-streaming (`tools`, `tool_choice`, `reasoning_effort`, `enable_thinking`, `think_budget`, `preserve_thinking`, `max_tokens`, `temperature`, `top_p`, `top_k`, `stop`, `seed`, `stream_options.include_usage`, `response_format`, disconnect cancel, `Utf8StreamDecoder`).
   - `POST /v1/messages` & `POST /v1/messages/count_tokens` — Anthropic Messages API SSE & non-streaming (`thinking` blocks, `tool_use` / `tool_result` blocks, `budget_tokens` mapped to `think_budget`).
   - **Multi-Tenant PHOTON-LSA Endpoints** (reusing `LsaMemoryBank` + `LsaAuthRegistry` from `nefon/include/lsa_memory_bank.hpp` & `lsa_auth.hpp`!):
     - `POST /v1/memory/ingest`, `POST /v1/memory/recall`, `GET /v1/memory/episode`, `POST /v1/memory/drop_scope`, `POST /v1/memory/forget`, `POST /v1/memory/compact`, `GET /v1/memory/stats`, `POST /v1/memory/reload_acl`.
     - Enforce Bearer ACL (`--memory-acl`, `--memory-acl-strict-chat`) and pass tenant scope salt into `NemoChonkEngine` KVGov prefix cache!
2. **`serve_cli.hpp` & `main_serve.cpp` wiring:**
   - Dispatch `case ModelArch::NemoChonk:` in `main_serve.cpp` (both HTTP server mode and `--prompt` CLI single-shot mode!).
   - Wire all existing CLI flags (`--draft-model`, `--draft-k`, `--no-ngram-draft`, `--moe-cache-fit`, `--moe-cache-mib`, `--moe-fill-ctas`, `--kv-cache`, `--prefill-profile`, `--photon-c`, `--photon-threshold`, `--photon-front-exact`, `--prefix-cache-slots`, `--prefix-spill-dir`, `--prefix-spill-gb`, `--session-resume`, `--max-batch`, `--memory-dir`, `--memory-acl`, `--memory-acl-strict-chat`, `--preserve-thinking`, `--reasoning-effort`).

### TDD Test Specification (`nefon/tests/test_nemochonk_http_contract.cu`)
Start `NemoChonkHttpServer` on an ephemeral localhost port (`0` or high unused port e.g. `18942`) backed by the tiny 6-layer synthetic GGUF + synthetic MTP draft GGUF + temp LSA memory dir in `$TMPDIR` (`< 48 MiB` VRAM!), exercise via libcurl / raw POSIX TCP socket in C++:
- **Test 12.1 (`health_metrics_models`):** `GET /health` returns HTTP 200 with `"arch":"nemochonk"`, `"moe_cache"`, `"mtp_draft"`, `"prefix_cache"`, `"lsa_memory"`; `GET /metrics` returns HTTP 200 Prometheus text; `GET /v1/models` returns model ID.
- **Test 12.2 (`openai_nonstream_and_sse_stream`):** `POST /v1/chat/completions` (`stream=false` and `stream=true`, `max_tokens=6`, including consecutive `user` messages testing the role sanitizer!) -> valid JSON / SSE `data: [DONE]` with usage counts.
- **Test 12.3 (`anthropic_messages_and_count_tokens`):** `POST /v1/messages/count_tokens` returns integer `input_tokens > 0`; `POST /v1/messages` (`stream=false` and `stream=true`) returns valid `message_start` / `content_block_delta` / `message_stop`.
- **Test 12.4 (`lsa_memory_acl_and_endpoints`):** Test `/v1/memory/ingest` -> `/v1/memory/recall` -> `/v1/memory/stats` -> `/v1/memory/forget` with valid Bearer token (`200`) and invalid Bearer token (`401`/`403`)!

### Verification & Commit
```bash
cmake --build /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk --target nefon-serve test_nemochonk_http_contract -j $(nproc)
ctest --test-dir /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk -R "^(nemochonk_http_contract|no_fork_or_shell)$" --output-on-failure
```
Commit: `feat(nemochonk): add NemoChonkHttpServer with OpenAI/Anthropic/LSA APIs and wire main_serve`

---

## Task 13: HIP Build Compatibility Audit & Full Safe Regression Suite

**VRAM Budget:** `< 48 MiB`

### Checklist
1. Audit `nefon/CMakeLists.txt`: confirm EVERY new `.cu` file in `csrc/nemochonk/` and `tests/test_nemochonk_*.cu` and `tests/test_mxfp4_quants.cu` is listed inside the `if(NEFON_USE_HIP)` `set_source_files_properties(... PROPERTIES LANGUAGE HIP)` block.
2. Audit all new `.cu`/`.cuh` files for NVIDIA-only calls (`cudaPointerGetAttributes`, `cudaMemAdvise`, `__shfl_*_sync`) and ensure proper `#if !defined(__HIP_PLATFORM_AMD__)` guards exist.
3. Verify `nefon-serve --help` runs cleanly and lists all NemoChonk flags.
4. Run ALL 12 new NemoChonk tests + `no_fork_or_shell` + existing lightweight regression tests (skipping only multi-GB arena tests `prefix_ring_cache` and `inkling2_engine` while `:8082` is active!):
```bash
cmake --build /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk \
  --target nefon-serve \
           test_mxfp4_quants \
           test_nemochonk_config_and_cache \
           test_nemochonk_tokenizer_chat \
           test_nemochonk_hc_ffn \
           test_nemochonk_gdp3 \
           test_nemochonk_mqa_indexer \
           test_nemochonk_moe_pool \
           test_nemochonk_engine_synthetic \
           test_nemochonk_prefix_photon \
           test_nemochonk_mtp_spec \
           test_nemochonk_batch_decode \
           test_nemochonk_http_contract \
           test_ggml_quants \
           test_mapped_host_store \
           test_moe_cache_policy \
           test_qwen4exp_moe_cache_parity \
  -j $(nproc)

ctest --test-dir /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk \
  -R "^(mxfp4_quants|nemochonk_.*|ggml_quants|mapped_host_store|moe_cache_policy|qwen4exp_moe_cache_parity|no_fork_or_shell)$" \
  --output-on-failure
```
5. Update `docs/specs/nemochonk-test-matrix.md` marking Tasks 1–13 as `PASSED` with actual CTest timings.
6. Commit: `test(nemochonk): verify HIP guards and full NemoChonk regression suite`

**STOP HERE IF YOU ARE THE LOCAL MODEL.** Report completed commits, CTest output summary, and hand off Task 14 to the operator.

---

## Task 14: [OPERATOR ONLY — FULL-MODEL PARITY & BENCHMARK]

> **DO NOT RUN THIS TASK FROM A LOCAL MODEL HOSTED ON THE SAME GPU.** Requires stopping `chonk-8082-nemochonk.service` to free 21 GiB VRAM.

### 14.1 Record Reference Baseline From Live `chonk.cpp` (Before Stopping It)
```bash
python3 /home/hermes/llm/nefon-nemochonk/nefon/scripts/verify_nemochonk_parity.py \
  --mode record-reference \
  --base-url http://127.0.0.1:8082 \
  --out /home/hermes/.hermes/cache/scratch/chonk_ref_baseline.json
```

### 14.2 Stop `chonk.cpp` & Launch `nefon-serve` on Full 95B-A7B + MTP-2
```bash
systemctl --user stop chonk-8082-nemochonk.service
/home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk/nefon-serve \
  --model /home/hermes/models/nemochonk-95b/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf \
  --draft-model /home/hermes/models/nemochonk-95b/mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf \
  --draft-k 2 \
  --moe-cache-fit \
  --kv-cache int8 \
  --ctx-size 65536 \
  --host 127.0.0.1 --port 8082
```

### 14.3 Run Automated Parity, Feature & Benchmark Verification
```bash
python3 /home/hermes/llm/nefon-nemochonk/nefon/scripts/verify_nemochonk_parity.py \
  --mode verify-nefon \
  --base-url http://127.0.0.1:8082 \
  --reference /home/hermes/.hermes/cache/scratch/chonk_ref_baseline.json
```

### 14.4 Acceptance Gates
1. **Numerical Parity:** Greedy 64-token rollout exact prefix match `>= 32 tokens` (or KL divergence `<= 1e-4` on first 16 next-token distributions vs `chonk.cpp`).
2. **Startup & VRAM:** `nefon-serve --moe-cache-fit` starts in `< 60 s`, peak VRAM `<= 23.2 GiB` (`4,800+` Tier-0 expert slots in VRAM!).
3. **Throughput:** Steady-state M=1 decode with `--moe-cache-fit` + Shortcut MoE Overlap + MTP-2 meets or exceeds `chonk.cpp` baseline tok/s, with `moe_cache.hit_rate >= 0.80` and MTP-2 `acceptance_rate >= 0.55`.
4. **Feature E2E:** Prefix cache hit TTFT `< 0.5 s` on 8K repeated prompt; tool calling (`[TOOL_CALLS]`), `[THINK]` + `think_budget`, Anthropic `/v1/messages`, role-alternation sanitizer, and `/v1/memory/{ingest,recall}` all pass `200 OK`.
5. **Restore Service (if desired):** `systemctl --user start chonk-8082-nemochonk.service` (or swap unit to `nefon-serve` once verified!).
