# Nefon — Tri-Tier LSA Open-Science Repository

> **Paper (`v1.0-paper`):** *Tri-Tier LSA: A Software Architecture Unifying Three-Tier KV Caching and Inherent Latent Episodic Memory for Multi-Tenant Coding and DevOps Agents* — Yuriy Filatov (`yuriy.filatov@gmail.com`).  
> **PDF:** [`paper/Tri-Tier-LSA-2026.pdf`](paper/Tri-Tier-LSA-2026.pdf) | **Audit:** [`osaudit.toml`](osaudit.toml) (`osaudit --root .` exits `0`)

### Paper ↔ Artifact Traceability Map

| Paper Element | Reproduction / Extraction Command | Committed Data / Script File |
| :--- | :--- | :--- |
| **Core C++20/CUDA Engine** (Sec. 2–3) | `cmake --build nefon/build-dev && ctest` | `nefon/csrc/attention/qsa_paged_int8.cu`, `nefon/csrc/memory/lsa_memory_bank.cpp`, `nefon/include/lsa_memory_bank.hpp`, `nefon/csrc/server/http_server.cpp` |
| **Agent Context Plugin** (Sec. 3.3) | `python3 research/test_nefon_context_e2e.py` | `plugins/nefon_context/__init__.py` |
| **Table 2 & Fig. 2** (3-Tier KV Scaling, 1.23M tok) | `python3 scripts/export_tables_csv.py` | `results/table2_kv_scaling.csv`, `research/THREE_TIER_KV_REPORT.md` |
| **Table 3 & Fig. 3** (LongMemEval, 10 tenants, 1.095M tok) | `python3 research/run_lme_isolated.py --limit 10` | `results/table3_longmemeval.csv`, `data/raw/longmemeval/*.log` |
| **Table 4 & Fig. 4** (TB2.1, τ²-bench, BFCL v4, AgentDojo) | `python3 scripts/extract_evidence.py` | `results/table4_agentic_benchmarks.csv`, `data/raw/{tb21,tau2,bfcl,agentdojo}/*` |
| **Table 5** (Verification & Security Isolation Matrix) | `python3 scripts/export_tables_csv.py` | `results/table5_verification.csv`, `data/raw/reports/baseline_v045_lsa_20261215.md` |
| **All Figures (Figs. 1–4)** | `python3 paper/scripts/generate_figures.py` | `paper/figures/fig1..fig4.pdf` |
| **Mechanical Audit (Gate 5)** | `osaudit --root .` / `osaudit results --inputs --rerun` | `osaudit.toml`, `results/evidence.json`, `scripts/extract_evidence.py` |

---

## Upstream Nefon Base Engine

*(Formerly `Dspine-senorita`)*

By **catonooka**: [X / Twitter](https://x.com/catonooka) -
[GitHub](https://github.com/catonooka) -
[Hugging Face](https://huggingface.co/catonooka)

This repository contains two separate single-GPU EXL3 serving tracks:

1. **`nefon/`** — Standalone C++20 / CUDA serving engine (`nefon-serve`, zero Python at runtime) for **Qwen4-35B-A3B EXL3 4.0bpw** on a single 24 GB+ GPU (RTX 3090 / 4090 / 5090), with native OpenAI (`/v1/chat/completions`) and Anthropic Messages (`/v1/messages`) APIs, optional **PHOTON v3** 8× prefill compression (`112 MiB`), and optional **DFly2** speculative decoding (`116 MiB`). See [nefon/README.md](nefon/README.md) to build and serve.
2. **`engine/`, `serve/`, `benches/`** — The original Python / [exllamav3](https://github.com/turboderp/exllamav3) v1.6.6 DSpine speculative decoding campaign and server for **Qwen3.8-27B EXL3 4.0bpw-h8** on a single RTX 3090 (documented below).

## Where to Get the Models

### Track 1: Nefon (`nefon/` — Qwen4-35B-A3B EXL3 4.0bpw)

| Component | Required? | Size | Hugging Face Link |
| :--- | :---: | :---: | :--- |
| **Base Model** (Qwen4-35B-A3B EXL3 4.0bpw) | **Required** | ~30 GB | [catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw) |
| **PHOTON v3 + DFly2 Adapters** (`photon_qwen4_adapter_v3.hfp` + `dfly2_qwen4_130m.hfd`) | Optional | ~230 MiB | [catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold) |

```bash
# 1. Download base Qwen4-35B-A3B EXL3 4.0bpw weights
hf download catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw \
  --local-dir ./models/qwen4-35b-a3b-exl3

# 2. (Optional) Download PHOTON v3 (8x prefill) + DFly2 (speculative decode) adapters
hf download catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold \
  --local-dir ./models/nefon-adapters
```

### Track 2: Legacy DSpine (`engine/`, `serve/`, `benches/` — Qwen3.8-27B)

- **EXL3 4.0bpw-h8 target quant**: [catonooka/Qwen3.8-27B-Heretic-Abliterated-EXL3-4.0bpw-h8](https://huggingface.co/catonooka/Qwen3.8-27B-Heretic-Abliterated-EXL3-4.0bpw-h8)
- **BF16 source**: [catonooka/Qwen3.8-27B-Heretic-Abliterated](https://huggingface.co/catonooka/Qwen3.8-27B-Heretic-Abliterated)

---

Creative-prose and code decode speed for **Qwen3.8-27B EXL3 4.0bpw-h8 on a single
RTX 3090**, drafted with **DSpine** (Tencent's parallel 5-layer drafter) - a full
measured campaign: dynamic verification, n-gram hybrid drafting, drafter
re-quantization (EXL3 5.0/6.0bpw, fp16 heads), sparse draft heads, and a
verify-pass CUDA-graph attempt, on top of [exllamav3](https://github.com/turboderp/exllamav3) v1.6.6.

Every number in this repo is measured on the same rig, greedy, single stream,
GPU locked at 350 W / 1770 MHz. Run-to-run spread is stated wherever it matters.

## Results (400-token generations, DSpine drafter only)

| Lane | Config | Mean t/s (×3 reps) | Best single |
|---|---|---:|---:|
| Code | static15 or dyn c0.25 | 131-138 | 143.4 |
| Creative prose (thinking on) | static15 + n-gram hybrid 8 | 55-57 | 64.7 |
| Dense floor (no drafting) | - | 42.4 | - |

**Live server, 2026-11-13 (latest: verify graphs + K8V8 cache adopted).**
Thinking on, `--window 8`, 8-bit K/V cache with a 163,840-token context pool,
verify-pass CUDA graphs. All English prompts, greedy, 2-3 reps, warm server.

| Workload | Peak t/s (bias-tuned prompt) | Typical t/s (hard prompt) |
|---|---:|---:|
| Prose | **96.4** | 60+ |
| Code | **147.3** | 110 |
| Structure (strict JSON) | **234.6** | 110 |
| Math (step-by-step) | **224.7** | 125 |

Prefill: the server ingests prompts in 8192-token chunks (2048 before), which is
+10% on the first 4k tokens (1091 -> 1205 t/s) and neutral at long context.
Boot warmup walks every dynamic draft/verify shape with one synthetic
generation, so the first real requests after a restart are warm: fresh-server
English one-shot 60.7 -> 74.1 t/s (+22%) for +2.3s of startup.

Continuous multi-turn chat gains 5-13% over the same build without graphs, code
+11%. K8V8 replaced the fp16 cache at equal VRAM: context grew 90k -> 164k tokens
and every class got faster (+11-14%) because each verify pass reads half the KV
bytes. Correctness is covered by the upstream lossless suite (5/5 with graphs on
and off, including the 8-bit-cache decode consistency case).

Reference, same rig and harness (not the project default): DFlash2-EXL3-5.0bpw
drafter reaches ~75 t/s on prose. DSpine keeps the code lane and is the project's
default lane; both drafters ship as switchable lanes in the server.

**Noise band:** ±15-20% run-to-run at identical config. Kernel nondeterminism flips
near-tie argmaxes, which diverges the greedy trajectory, which changes speculative
acceptance (committed/round swings 5.2-6.7 on code, 2.3-3.0 on prose). Any single-run
number under ~150 t/s code / ~65 t/s prose is inside the band.

**Honest ceiling (campaign close-out):** committed-tokens-per-round is the wall -
6.2 (code) / 2.7 (prose) per 42-46 ms round. 200 t/s code needs 8.5 committed or
sub-30 ms rounds; 120 t/s prose needs 5+ committed, which no drafter we tested
reaches on high-entropy creative text. Details and the remaining levers are in
[REPORT.md](REPORT.md).

## Abliterated target build (2026-11-19)

The target pack is now the **Heretic-abliterated** build (98/100 stock refusals -> 3/100,
KL 1.70, benign quality verified; see the HF cards). Same quant recipe as the stock pack
(bits 4.0, h8, mul1, hessians_reg 0.025, cal 250x2048, mtp_bits 4); conversion 42 min
on 4x3090. Two measured consequences for the drafting lane:

1. **DSpine drafter needs NO retraining.** Acceptance with the stock-pretrained drafter
   did not drop; story_think rose 19.15 -> 26.01% @ndt7, code_think hit 73.0% @ndt7
   (121.6 t/s single-card, 155.2 t/s @ndt15). The retrain gate never triggered.
2. **Control thinking via the chat template only.** The abliterated build is
   thinking-addicted: hard-banning `<think>` in a raw prompt makes it emit `<|im_end|>`
   instantly. Template kwargs are clean at all four levels: xhigh 383 think-words,
   medium 79, low 57, off 0 (zero leakage).

Full matrix and campaign log in [REPORT.md](REPORT.md), Era 2.

## Measured and rejected

Half the value of a campaign is what didn't work:

| Lever | Verdict | Why |
|---|---|---|
| Sparse draft head (32k vocab subset) | ✗ rejected | −10% on code (subset drops good draft tokens), neutral on prose |
| fp16 draft head (5.0bpw-h16) | ✗ rejected | +0.9% code ≈ noise, worse prose acceptance; head precision isn't the bottleneck |
| 6.0bpw drafter body | ✗ rejected | +0-3% code, inside noise band; not worth +0.2 GB |
| Verify-pass CUDA graph (first attempt) | fixed later, now default | capture died with `AcceleratorError`; full root-cause chain in REPORT.md; re-landed and adopted in production |
| Hybrid n-gram + dynamic verify stacked | ✗ rejected | n-gram drafts disagree with confidence truncation → wasted verify width |
| Dynamic verify on code | = wash | matches static15 once repeated (earlier single-rep 163.8 was trajectory luck) |

Accepted levers: dynamic verification (DSpine c0.25 = best confidence, U-shaped sweep),
n-gram hybrid as **static + hyb8 on prose** (+5-8%), EXL3 5.0bpw-h8 drafter quant
(equal acceptance to BF16 at 40% the size), **K8V8 KV cache** (+11-14% and 1.8x context at the same VRAM), **verify-pass CUDA graphs** (chat +5-13%, code +11%).

## Repository layout

```
hyperfold/  Standalone C++20/CUDA server (hyperfold-serve) for Qwen4-35B-A3B EXL3 4.0bpw
            (OpenAI + Anthropic Messages APIs; see hyperfold/README.md)
engine/     exllamav3 v1.6.6 campaign diff (one patch) + dspine.py / tree_engine.py
benches/    every harness that produced a reported number, + raw result JSONs
serve/      serve_prose.py - OpenAI-compatible server (stdlib only, no deps)
REPORT.md   the deep report: paper vs rig, camp-by-camp ladder, laws, verdicts
RESEARCH.md sourced solutions to the four measured blockers (graphs, draft tail, SPS, trees)
```

## Quick start

```bash
# deps: exllamav3 (patched with engine/0001-*.patch), torch + CUDA, a GPU with 24 GB
# production launch used on the bench rig (graphs + K8V8):
#   systemd-run --user --unit=senorita --collect -p MemoryMax=infinity \
#     -E CUDA_VISIBLE_DEVICES=0 \
#     -E DSPINE_GRAPH=1 -E DSPINE_VERIFY_GRAPH=1 \
#     -E EXL3_GRAPHS=0 -E EXL3_GRAPH_SAFE=1 -E EXL3_BC_ATTN=0 \
#     -E DSPINE_DRAFT_GRAPH=1 -E DSPINE_DRAFT_SAMPLE_GRAPH=1 \
#     bash -c 'python serve/serve_prose.py --port 8900 --window 8 \
#       --kv8 --pool 163840 > server.log 2>&1'
# drop the five -E env vars and the --kv8 --pool flags for the no-graphs fp16 build
python serve/serve_prose.py --port 8900 --window 8 --kv8 --pool 163840

curl -s localhost:8900/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages":[{"role":"user","content":"Write a story about a lighthouse."}],
  "max_tokens": 400
}'
```

Server features (all measured, live):

- Lanes: `dspine` (default, window 15, dynamic verify c0.25), `dspine-bf16`, `dflash2`, `dflash2-bf16` - per-lane context pools sized for 24 GB
- `--kv8` quantizes the target KV cache to 8-bit (faster and 1.8x the context at the same
  VRAM); `--pool N` overrides the context pool; `/v1/models` reports the live pool size
- Vision: `image_url` parts (base64 or http); the vision tower loads on first image and auto-unloads
- Thinking: `reasoning_effort` (xhigh default / medium / low), `enable_thinking`, z.ai-style `thinking: {"type": "disabled"}` - invalid values return the chat template's own 400
- Streaming SSE, per-request draft stats, clean 400/503 on oversize prompts and OOM
- `--window N` sets the drafter window at launch (bw_reps: prose w8, code w15; runtime
  per-request switching is NOT supported - the generator sizes buffers at init)
- Corrupt/truncated images return `400 {"error": "invalid image data at messages[i]"}`
  instead of killing the connection; every lane-internal error surfaces as JSON
  (Bug 8 - this was the root cause of the ECONNRESET retry storms)

Reproduce the benches: each script under `benches/` is standalone (`python benches/spinecamp1.py`),
reads its prompts from the pipeline directory, and writes its result JSON next to
the copies in `benches/results/`.

## Best Recorded Speeds by GPU

Verified single-GPU measurements reported across releases, PRs, and [`reports/`](reports/). Want to add your card? Open a PR under `reports/<gpu-rig>/` with your exact launch command, benchmark script, and raw JSON outputs.

### Qwen4-35B-A3B EXL3 4.0bpw (`nefon-serve`)

| GPU | Backend | Config / Power Limit | Best Cold Prefill (PHOTON) | Best Lossless Prefill | Best Decode (Code / Tree Spec) | Best Decode (Prose / General / Batch) | Source |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **AMD Radeon RX 7900 XTX** (24 GB, `gfx1100`, 96 CUs) | ROCm / HIP | PHOTON + KVarN K4V4 + DFlash-2 tree (`v0.4.7`) | **19,845 tok/s** (142.6K, 6/6 Needle) | **6,206 tok/s** (142.6K, K4V4) | **220.0 tok/s** (131–220 tree) | **135.8 tok/s** M=1 / **555.2 tok/s** B=8 GPU (**403.9** SSE) | [PR #15](https://github.com/catonooka/nefon/pull/15) |
| **NVIDIA RTX 3090 Ti** (24 GB, `sm_86`) | CUDA | 350 W, PHOTON-DSA + DFly2 (`v0.4.1`) | **14,419 tok/s** (174K) | **~5,500–5,800 tok/s** (52K–137K) | **291.1 tok/s** (252–291) | **191.5 tok/s** (174–191) | [Report](reports/rtx3090ti-tr-pro-5975wx/README.md) ([PR #13](https://github.com/catonooka/nefon/pull/13)) |
| **NVIDIA RTX 3090 Ti** (24 GB, `sm_86`) | CUDA | 225 W, PHOTON-DSA + DFly2 (`v0.4.1`) | **8,606 tok/s** (174K) | — | **198.2 tok/s** (179–198) | **134.4 tok/s** (130–134) | [Report](reports/rtx3090ti-tr-pro-5975wx/README.md) ([PR #13](https://github.com/catonooka/nefon/pull/13)) |
| **NVIDIA RTX 3090** (24 GB, `sm_86`) | CUDA | PHOTON-DSA + DFly2 (`v0.2.5+`) | **11,750 tok/s** (205K) | **3,540 tok/s** (57.6K) | **256.3 tok/s** (mean 190.8) | **145.7 tok/s** (137K agent) | [PR #8](https://github.com/catonooka/nefon/pull/8), [PR #6](https://github.com/catonooka/nefon/pull/6), [PR #1](https://github.com/catonooka/nefon/pull/1) |
| **AMD Radeon 890M** (Ryzen AI 9 HX 370, `gfx1150`, UMA) | ROCm / HIP | PHOTON-DSA-Fast + DFlash-2 + KVarN K4V4 (`v0.4.7`) | **1,553.6 tok/s** (up to 46.2K, 1M KV cap) | **486.3 tok/s** (4K) | **23.8 tok/s** (DFlash-2 greedy) | **30.1 tok/s** (DFlash-2 thinking; 19.7–23.3 long ctx) | [PR #9](https://github.com/catonooka/nefon/pull/9), [#10](https://github.com/catonooka/nefon/pull/10), [#12](https://github.com/catonooka/nefon/pull/12), [#15](https://github.com/catonooka/nefon/pull/15) |

### Inkling-2-Mini (`nefon-serve`, 48-pass Looped MoE)

| GPU | Backend | Quant / Config | Best Cold Prefill (PHOTON C=4) | Best Lossless Prefill | Best Decode | Source |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **AMD Radeon RX 7900 XTX** (24 GB, `gfx1100`, 96 CUs) | ROCm / HIP | EXL3 4.0bpw + Quest / K4V4 + D-Spark tree (`v0.4.7`) | **12,390 tok/s** (158K, 12.8s) | **4,027 tok/s** (158K INT8 Quest) / **2,425 tok/s** (158K K4V4) | **191.5 tok/s** (116–191.5 D-Spark tree; **89.7–95.3** M=1; **374.2** B=8 GPU / **245.6** SSE; **68.2** at 128K K4V4) | [PR #15](https://github.com/catonooka/nefon/pull/15) |
| **NVIDIA RTX 3090** (24 GB, `sm_86`) | CUDA | EXL3 4.0bpw, 225 W, n-gram spec (`v0.4.1`) | **640.8 tok/s** (18.9K) | **254.0 tok/s** (1.5K) | **86.2 tok/s** code / **72.2 tok/s** prose | Maintainer baseline (`v0.4.1`) |
| **AMD Radeon 890M** (`gfx1150`, UMA) | ROCm / HIP | EXL3 / GGUF + PHOTON + KVarN K4V4 + DFlash-2 (`v0.4.7`) | **1,254.8 tok/s** (up to 50.1K, 3/3 Needle) | — | **31.48 tok/s** short / **20.8–22.9 tok/s** flat up to 50K | [PR #11](https://github.com/catonooka/nefon/pull/11), [#12](https://github.com/catonooka/nefon/pull/12), [#15](https://github.com/catonooka/nefon/pull/15) |

## Contributors

Thank you to everyone who has contributed code, kernels, tooling, and hardware reports to Nefon:

| Contributor | GitHub | Key Contributions |
| :--- | :--- | :--- |
| **Cato Nooka** | [@catonooka](https://github.com/catonooka) | Project creator & maintainer; native CUDA EXL3 engine (`nefon-serve`), Qwen4-35B-A3B & Qwen3.8-27B EXL3 4.0bpw quantizations, PHOTON v3 & DFly2 adapters, PHOTON-DSA v2, Hermes tool-calling parity |
| **Alexander Bokovoy** | [@abbra](https://github.com/abbra) | AMD ROCm/HIP backend (`gfx1100`/`gfx1150` RDNA3/3.5 zero-spill WMMA & Quest sparse kernels), native DFlash-2 & embedded EXL3 D-Spark drafters with multi-branch tree verify, native Inkling-2-Mini engine, KVarN KV cache (`kvarn-k4v2`/`kvarn-k4v4`), continuous batching (`--max-batch 1..8`), embedded Web UI & chat tools, SSD `mmap` memory savings, `/metrics` ([PR #2](https://github.com/catonooka/nefon/pull/2), [#9](https://github.com/catonooka/nefon/pull/9), [#10](https://github.com/catonooka/nefon/pull/10), [#11](https://github.com/catonooka/nefon/pull/11), [#12](https://github.com/catonooka/nefon/pull/12), [#15](https://github.com/catonooka/nefon/pull/15)) |
| **Yuriy Filatov** | [@yf](https://github.com/yf) | Configurable `--prefix-ring-gib` & `--photon-front-exact`, PHOTON PrefixRing caching, end-to-end multimodal vision/video pipeline, PHOTON eval harness & CUDA test guards, L2/L3 NVMe prefix disk spill & self-eviction fix ([PR #1](https://github.com/catonooka/nefon/pull/1), [#3](https://github.com/catonooka/nefon/pull/3), [#7](https://github.com/catonooka/nefon/pull/7), [#8](https://github.com/catonooka/nefon/pull/8)) |
| **Tai** | [@taiveo3au-netizen](https://github.com/taiveo3au-netizen) | 1× RTX 3090 Ti / Threadripper PRO 5975WX community hardware report (225 W vs 350 W power scaling, cold prefill up to 174K, multi-turn TTFT, multi-needle recall) ([PR #13](https://github.com/catonooka/nefon/pull/13)) |

## Credits

- **[turboderp](https://github.com/turboderp) and the [exllamav3](https://github.com/turboderp/exllamav3) contributors** - the
  EXL3 quantization format (`mul1` codebook, WHT-128 Hadamard transforms) and engine that the Qwen3.8-27B campaign runs on, and whose format specification and reference kernels `hyperfold/` implements natively in CUDA.
- **Qwen Team (Alibaba Cloud)** - Qwen3.8-27B and Qwen4-35B-A3B model architectures.
- **Tencent's DSpine & [AngelSlim](https://github.com/Tencent/AngelSlim) teams** - the DSpine drafter architecture ([paper (arXiv 2609.36173)](https://arxiv.org/abs/2609.36173), [GitHub](https://github.com/Tencent/DSpine), [HF drafter](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16)) and AngelSpec / DFly speculative decoding lineage.
- **[z-lab](https://github.com/z-lab/dflash)** - DFlash / DFlash2, used as the comparison lane and block-diffusion drafter inspiration.
- **Fujitsu / PHOTON authors** (Ichikawa et al.), **Flash Linear Attention** ([fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)), **Leviathan et al.** ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192)), **Xiao et al.** (StreamingLLM, [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)), **Fu et al.** (LazyLLM, [arXiv:2407.14057](https://arxiv.org/abs/2407.14057)), and third-party libraries ([cpp-httplib](https://github.com/yhirose/cpp-httplib), [nlohmann/json](https://github.com/nlohmann/json), [BLAKE3](https://github.com/BLAKE3-team/BLAKE3), [PCRE2](https://github.com/PCRE2Project/pcre2)) — see [hyperfold/README.md#credits--acknowledgments](hyperfold/README.md#credits--acknowledgments) for full attribution.
- Target EXL3 quants published at
  [catonooka/Qwen3.8-27B-EXL3-4.0bpw-h8](https://huggingface.co/catonooka/Qwen3.8-27B-EXL3-4.0bpw-h8) and
  [catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw](https://huggingface.co/catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw).

## License

MIT - see [LICENSE](LICENSE). The engine patch in `engine/` modifies exllamav3
(also MIT, © Turboderp); drafter architectures referenced are the property of
their authors. No model weights are included in this repository.
