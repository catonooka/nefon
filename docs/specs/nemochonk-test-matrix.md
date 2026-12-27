# NemoChonk Test Matrix & Local-LLM Execution Tracker

**Worktree:** `/home/hermes/llm/nefon-nemochonk` (`feat/nemochonk`)  
**Build Dir:** `/home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk`  
**Same-GPU VRAM Ceiling (Tasks 1–13):** `<= 48 MiB` per test (live `:8082` holds `~21.0 GiB`, leaving `~3.1 GiB` free).

| Task | Test Target / Binary | CTest Name | Type | Peak VRAM | Oracle / Verification | Tolerance / Pass Gate | Status |
|---:|---|---|---|---:|---|---|---|
| 1 | `test_mxfp4_quants` | `mxfp4_quants` | GPU | `< 8 MiB` | FP64 CPU reference + `chonk.cpp` E8M0/E2M1 bit table | Dequant `0.0`; GEMV `<= 1e-4`; BF16 GEMM `<= 2e-2`; MoE M=1 `<= 5e-4` | `[ ] PENDING` |
| 2 | `test_nemochonk_config_and_cache` | `nemochonk_config_and_cache` | GPU | `< 16 MiB` | Synthetic 6L GGUF + `InGraphMoeCache` (`gate_bytes=0`) + CUDA Graph | Exact arch/counts; byte-exact host->VRAM fill; `hits==K` on warm step | `[ ] PENDING` |
| 3 | `test_nemochonk_tokenizer_chat` | `nemochonk_tokenizer_chat` | CPU | `0 MiB` | `chonk.cpp` `tekken-num3` regex + Mistral v15 wire strings + GaaD-lite | Exact right-3 digit chunks; zero crash on non-alternating roles; exact streaming `[THINK]`/`[TOOL_CALLS]` | `[ ] PENDING` |
| 4 | `test_nemochonk_hc_ffn` | `nemochonk_hc_ffn` | GPU | `< 12 MiB` | FP64 CPU reference (`S=3, H=3072`, non-symmetric `mix[3,3]`) + CUDA Graph | HC `<= 2e-5`; `ReluClamp(16)^2` `<= 1e-5` (ceiling `256.0`); LN/RMSNorm `<= 1e-5` | `[ ] PENDING` |
| 5 | `test_nemochonk_gdp3` | `nemochonk_gdp3` | GPU | `< 24 MiB` | FP64 CPU reference (`H=24, S_k=128, S_v=64, R=3, K_conv=4`) | M=1 & M=8 vs FP64 `<= 5e-5`; rollback exact `<= 1e-6`; CUDA Graph exact | `[ ] PENDING` |
| 6 | `test_nemochonk_mqa_indexer` | `nemochonk_mqa_indexer` | GPU | `< 32 MiB` | FP64 CPU dense/sparse NoPE MQA + 4-head causal Lightning Indexer | 100% top-K recall; INT8 `<= 2e-2` (cos `>= 0.9995`); K4V4 cos `>= 0.995`; K4V2 cos `>= 0.985`; zero RoPE; graph crosses `top_k` boundary | `[ ] PENDING` |
| 7 | `test_nemochonk_moe_pool` | `nemochonk_moe_pool` | GPU | `< 48 MiB` | FP64 CPU router + 2-matrix MXFP4 MoE vs Resident vs `InGraphMoeCache` | Router `<= 1e-5` (`score` & `logit`); Cache vs Resident `<= 1e-5`; CUDA Graph + overlap exact; Prefill borrow + reset `<= 2e-2` | `[ ] PENDING` |
| 8 | `test_nemochonk_engine_synthetic` | `nemochonk_engine_synthetic` | GPU | `< 48 MiB` | Independent FP64 CPU 6L heterogeneous NemoChonk oracle | Logits `<= 2e-2` (cos `>= 0.999`, identical top-5); Resident == Eager == Graph == `InGraphMoeCache` (`<= 5e-4`); cancel clean | `[ ] PENDING` |
| 9 | `test_nemochonk_prefix_photon` | `nemochonk_prefix_photon` | GPU | `< 48 MiB` | Cold vs warm L2/L3 prefix hit + KVGov salt + session resume + PHOTON | L2/L3/resume logits `<= 1e-5`; cross-tenant hits `== 0`; PHOTON `C=2` finite & reduced KV len | `[ ] PENDING` |
| 10 | `test_nemochonk_mtp_spec` | `nemochonk_mtp_spec` | GPU | `< 48 MiB` | FP64 CPU MTP-2 oracle + pure M=1 greedy 24-tok baseline | MTP logits `<= 2e-2`; **100% identical 24 tokens** across M=1 / MTP-2 / adversarial drafts (`n_acc=0,2,4`) / N-gram; engine draft matches native reference and rolls back KV | `[x] PASSED 2026-12-27` |
| 11 | `test_nemochonk_batch_decode` | `nemochonk_batch_decode` | GPU | `< 48 MiB` | 3 independent single-slot rollouts vs `decode_batch(B=3)` | **100% identical tokens** across all 3 slots; logits `<= 2e-2`; zero cross-slot leak on slot recycle | `[ ] PENDING` |
| 12 | `test_nemochonk_http_contract` | `nemochonk_http_contract` | GPU | `< 48 MiB` | Live `NemoChonkHttpServer` on ephemeral port + synthetic 6L GGUF + MTP + LSA | 200 OK on `/health`, `/metrics`, `/v1/models`, `/v1/chat/completions` (SSE+JSON+sanitizer), `/v1/messages`, `/v1/messages/count_tokens`, `/v1/memory/*` (200 auth / 401 unauth) | `[ ] PENDING` |
| 13 | Regression + Hygiene | `no_fork_or_shell` + all 12 + 4 existing | CPU+GPU | `< 48 MiB` | `test_no_fork_or_shell.py` + HIP `CMakeLists.txt` audit + 17-test CTest sweep | 17/17 CTest PASSED, zero `fork`/`popen`/`system`, every `.cu` registered for HIP | `[ ] PENDING` |
| 14 | **OPERATOR ONLY** | `scripts/verify_nemochonk_parity.py` | Full 95B GPU | `~22.5 GiB` | Live `chonk.cpp` baseline on real `NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf` + MTP-2 | Exact greedy prefix `>= 32 tok` (or KL `<= 1e-4`); VRAM `<= 23.2 GiB`; hit rate `>= 80%`; MTP accept `>= 55%`; all APIs 200 OK | `[ ] OPERATOR` |

## Quick Safe Regression Command (Tasks 1–13)
```bash
ctest --test-dir /home/hermes/llm/nefon-nemochonk/nefon/build-nemochonk \
  -R "^(mxfp4_quants|nemochonk_.*|ggml_quants|mapped_host_store|moe_cache_policy|qwen4exp_moe_cache_parity|no_fork_or_shell)$" \
  --output-on-failure
```

## Last Verification (2026-12-27)

- Full build: PASS (`cmake --build nefon/build-nemochonk -j $(nproc)`).
- NemoChonk CTest sweep: **9/9 PASS** + `no_fork_or_shell` **PASS**, including GPU `nemochonk_mtp_spec` (quantized GPU MTP-2 `blk.{L}` with `NemoChonkMoePool`, zero-copy `token_embd` sharing, incremental `O(1)` draft sync, N-gram drafter with `spec_accepted > 0`, and GPU lossless 24-token speculative verification across `M=1` / `MTP-2` / adversarial `draft_k=4` `n_acc={0,2,4}` using `launch_gdp3_rollback`).
