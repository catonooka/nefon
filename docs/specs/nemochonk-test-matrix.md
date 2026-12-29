# NemoChonk Test Matrix & Local-LLM Execution Tracker

**Worktree:** `/home/hermes/llm/nefon-nemochonk` (`feat/nemochonk`)  
**Build Dir:** `/home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk`  
**Same-GPU VRAM Ceiling (Tasks 1–13):** `<= 48 MiB` per test (live `:8082` holds `~21.0 GiB`, leaving `~3.1 GiB` free).

| Task | Test Target / Binary | CTest Name | Type | Peak VRAM | Oracle / Verification | Tolerance / Pass Gate | Status |
|---:|---|---|---|---:|---|---|---|
| 1 | `test_mxfp4_quants` | `mxfp4_quants` | GPU | `< 8 MiB` | FP64 CPU reference + `chonk.cpp` E8M0/E2M1 bit table | Dequant `0.0`; GEMV `<= 1e-4`; BF16 GEMM `<= 2e-2`; MoE M=1 `<= 5e-4` | `[x] PASSED 2026-12-29 (0.41s)` |
| 2 | `test_nemochonk_config_and_cache` | `nemochonk_config_and_cache` | GPU | `< 16 MiB` | Synthetic 6L GGUF + `InGraphMoeCache` (`gate_bytes=0`) + CUDA Graph | Exact arch/counts; byte-exact host->VRAM fill; `hits==K` on warm step | `[x] PASSED 2026-12-29 (0.18s)` |
| 3 | `test_nemochonk_tokenizer_chat` | `nemochonk_tokenizer_chat` | CPU | `0 MiB` | `chonk.cpp` `tekken-num3` regex + Mistral v15 wire strings + GaaD-lite | Exact right-3 digit chunks; zero crash on non-alternating roles; exact streaming `[THINK]`/`[TOOL_CALLS]` | `[x] PASSED 2026-12-29 (0.00s)` |
| 4 | `test_nemochonk_hc_ffn` | `nemochonk_hc_ffn` | GPU | `< 12 MiB` | FP64 CPU reference (`S=3, H=3072`, non-symmetric `mix[3,3]`) + CUDA Graph | HC `<= 2e-5`; `ReluClamp(16)^2` `<= 1e-5` (ceiling `256.0`); LN/RMSNorm `<= 1e-5` | `[x] PASSED 2026-12-29 (0.17s)` |
| 5 | `test_nemochonk_gdp3` | `nemochonk_gdp3` | GPU | `< 24 MiB` | FP64 CPU reference (`H=24, S_k=128, S_v=64, R=3, K_conv=4`) | M=1 & M=8 vs FP64 `<= 5e-5`; rollback exact `<= 1e-6`; CUDA Graph exact | `[x] PASSED 2026-12-29 (0.24s)` |
| 6 | `test_nemochonk_mqa_indexer` | `nemochonk_mqa_indexer` | GPU | `< 32 MiB` | FP64 CPU dense/sparse NoPE MQA + 4-head causal Lightning Indexer | 100% top-K recall; INT8 `<= 2e-2` (cos `>= 0.9995`); K4V4 cos `>= 0.995`; K4V2 cos `>= 0.985`; zero RoPE; graph crosses `top_k` boundary | `[x] PASSED 2026-12-29 (0.27s)` |
| 7 | `test_nemochonk_moe_pool` | `nemochonk_moe_pool` | GPU | `< 48 MiB` | FP64 CPU router + 2-matrix MXFP4 MoE vs Resident vs `InGraphMoeCache` | Router `<= 1e-5` (`score` & `logit`); Cache vs Resident `<= 1e-5`; CUDA Graph + overlap exact; Prefill borrow + reset `<= 2e-2` | `[x] PASSED 2026-12-29 (0.28s)` |
| 8 | `test_nemochonk_engine_synthetic` | `nemochonk_engine_synthetic` | GPU | `< 48 MiB` | Independent FP64 CPU 6L heterogeneous NemoChonk oracle | Logits `<= 2e-2` (cos `>= 0.999`, identical top-5); Resident == Eager == Graph == `InGraphMoeCache` (`<= 5e-4`); cancel clean | `[x] PASSED 2026-12-29 (0.52s)` |
| 9 | `test_nemochonk_prefix_photon` | `nemochonk_prefix_photon` | GPU | `< 48 MiB` | Cold vs warm L2/L3 prefix hit + KVGov salt + session resume + PHOTON | L2/L3/resume logits `<= 1e-5`; cross-tenant hits `== 0`; PHOTON `C=2` finite & reduced KV len | `[x] PASSED 2026-12-29 (1.03s)` |
| 10 | `test_nemochonk_mtp_spec` | `nemochonk_mtp_spec` | GPU | `< 48 MiB` | FP64 CPU MTP-2 oracle + pure M=1 greedy 24-tok baseline | MTP logits `<= 2e-2`; **100% identical 24 tokens** across M=1 / MTP-2 / adversarial drafts (`n_acc=0,2,4`) / N-gram; engine draft matches native reference and rolls back KV | `[x] PASSED 2026-12-29 (1.66s)` |
| 11 | `test_nemochonk_batch_decode` | `nemochonk_batch_decode` | GPU | `< 48 MiB` | 3 independent single-slot rollouts vs `decode_batch(B=3)` | **100% identical tokens** across all 3 slots; logits `<= 2e-2`; zero cross-slot leak on slot recycle | `[x] PASSED 2026-12-29 (0.77s)` |
| 12 | `test_nemochonk_http_contract` | `nemochonk_http_contract` | GPU | `< 48 MiB` | Live `NemoChonkHttpServer` on ephemeral port + synthetic 6L GGUF + MTP + LSA (`6.96 MiB` VRAM) | 200 OK on `/health`, `/metrics`, `/api/stats`, `/`, `/ui`, `/v1/models`, `/v1/chat/completions` (SSE+JSON+sanitizer), `/v1/messages`, `/v1/messages/count_tokens`, `/v1/memory/*` (200 auth / 401 unauth / 403 cross-tenant & non-admin / 503 disabled) | `[x] PASSED 2026-12-29 (2.88s)` |
| 13 | Regression + Hygiene | `no_fork_or_shell` + all 12 + 4 existing | CPU+GPU | `< 48 MiB` | `test_no_fork_or_shell.py` + HIP `CMakeLists.txt` & `__shfl_down_sync` audit + 17-test CTest sweep | 17/17 CTest PASSED (11.25s total), zero `fork`/`popen`/`system`, every `.cu` registered for HIP, all NVIDIA warp intrinsics guarded | `[x] PASSED 2026-12-29 (11.25s)` |
| 14 | **OPERATOR ONLY** | `scripts/verify_nemochonk_parity.py` | Full 95B GPU | `22.63 GiB` | Live `chonk.cpp` baseline on real `NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf` + MTP-2 | Exact greedy prefix `>= 32 tok` (`144/144` chars exact on `math_deterministic`, `164/344` on `code_fib`); VRAM `22.63 <= 23.2 GiB`; warm MoE cache hit `82.8%`; MTP accept `68.4%` (`52.6%` warm long); tool call + Anthropic + prefix cache (`75.2s -> 3.16s`, `23.8x`) all 200 OK | `[x] PASSED 2026-12-29` |

## Quick Safe Regression Command (Tasks 1–13)
```bash
ctest --test-dir /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk \
  -R "^(mxfp4_quants|nemochonk_.*|ggml_quants|mapped_host_store|moe_cache_policy|qwen4exp_moe_cache_parity|no_fork_or_shell)$" \
  --output-on-failure
```

## Last Verification (2026-12-29)

- **HIP Audit:** PASS — all 6 `csrc/nemochonk/*.cu` files in `NEFON_GPU_SOURCES` (`LANGUAGE HIP`), all 11 GPU test `.cu` files (`test_nemochonk_*.cu` + `test_mxfp4_quants.cu`) registered in `NEFON_USE_HIP` block, all `__shfl_down_sync` sites in `nemochonk_draft.cu` and `nemochonk_moe.cu` guarded with `#if !defined(__HIP_PLATFORM_AMD__)`.
- **Full 17-Target Build:** PASS (`nefon-serve` + 12 NemoChonk tests + 4 existing regression tests).
- **17/17 CTest Sweep:** **100% PASS (11.25s real, 11.08s GPU across 14 GPU tests)** while `:8082` remained live:
  - `moe_cache_policy` (0.00s), `qwen4exp_moe_cache_parity` (0.72s), `nemochonk_config_and_cache` (0.18s), `nemochonk_engine_synthetic` (0.52s), `nemochonk_http_contract` (2.88s, `6.96 MiB` VRAM), `nemochonk_mtp_spec` (1.66s), `nemochonk_batch_decode` (0.77s), `nemochonk_prefix_photon` (1.03s), `nemochonk_moe_pool` (0.28s), `nemochonk_tokenizer_chat` (0.00s), `nemochonk_hc_ffn` (0.17s), `nemochonk_gdp3` (0.24s), `nemochonk_mqa_indexer` (0.27s), `no_fork_or_shell` (0.14s), `ggml_quants` (1.78s), `mxfp4_quants` (0.41s), `mapped_host_store` (0.17s).
- **`server_helpers` CTest:** PASS (0.00s) + `nefon-serve --help` lists all NemoChonk & PHOTON-LSA flags cleanly.
- **Task 14 Live 95B-A7B Parity & Benchmark (`RTX 3090 24GB`, `NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf` + `mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf`, `--draft-k 2 --moe-cache-fit --kv-cache int8 --ctx-size 65536 --prefix-cache-slots 8`):**
  - **Load time:** `29s` (16-thread MoE seeding + per-layer `MADV_DONTNEED`).
  - **Peak GPU VRAM:** `23,173 MiB` (`22.63 GiB <= 23.2 GiB` gate; dense+KV `5805 MiB`, MoE cache `15331 MiB` / `4809` hot expert slots, MTP-2 `1465 MiB` with zero-copy shared `token_embd`, `954 MiB` free headroom).
  - **Parity (`verify_nemochonk_parity.py` vs live `chonk.cpp`):** `ALL OPERATOR PARITY & E2E CHECKS PASSED` (exit 0) — `math_deterministic` `144/144` chars exact match (`content='432'`), `code_fib` `164/344` chars exact greedy prefix match, role-alternation sanitizer `200`, tool call `get_weather({"city": "Kyiv"})` `200`, Anthropic `/v1/messages` + `/v1/messages/count_tokens` `200`, prefix cache `75.20s -> 3.16s` (`23.8x` speedup).
  - **Warm Telemetry:** MoE cache hit rate `82.8%` (`168,472 / 203,560`), MTP-2 acceptance `68.4%` on parity suite (`52.6%` on 256-tok long explanation), warm decode `8.89–10.23 tok/s` (vs `chonk.cpp` `9.94–18.57 tok/s`; next optimization target: batched/deduplicated `M=3` verify + CUDA Graph for verify).
