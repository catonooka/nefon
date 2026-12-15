# Community report: 1× RTX 3090 Ti, Threadripper PRO 5975WX

Qwen4-35B-A3B Heretic EXL3 4.0bpw on **nefon 0.4.1** with PHOTON v3 + DFly2, single RTX 3090 Ti.
Measured 14 Dec 2026, at two power limits (225 W and 350 W). Raw data in [`results/`](results/), scripts in this folder.

## Rig

| | |
|---|---|
| GPU | 1× RTX 3090 Ti 24 GB (sm_86), PCIe 4.0 x16, driver 595.71.05, `gpu-unlock` loaded |
| Power limit | 225 W and 350 W (`nvidia-smi -pl`), default 450 W |
| CPU | AMD Threadripper PRO 5975WX (32 cores) |
| Board | ASUS Pro WS WRX80E-SAGE SE WIFI |
| RAM | 256 GB DDR4 (8 × 32 GB) at 3400 MT/s |
| OS | Ubuntu 24.04.4, kernel 7.0.0-28, CUDA 13.3 |
| nefon | 0.4.1 (`f3d7fd2`), CUDA build |

What the server actually uses: **23.8 GB VRAM** (17.6 GB weights in the static arena + ~400K tokens of QSA KV) and **~32 GB of system RAM** (9.8 GB n-gram shards + 16 GB prefix ring). The 256 GB / 32 cores are not needed for this model; a desktop with 64 GB RAM and one 24 GB card fits it.

## Server command

```bash
./build/nefon-serve --model qwen4-35b-a3b-exl3 --vram-arena-mib 23200 \
  --photon nefon-adapters/photon_qwen4_adapter_v3.hfp --photon-threshold 16384 \
  --photon-front-exact 8192 --photon-lazy-bursts 0 --prefill-profile photon-dsa \
  --session-resume --prefix-ring-gib 16 \
  --dfly2 nefon-adapters/dfly2_qwen4_130m.hfd --draft-k 5 \
  --default-max-tokens 8192 --host 0.0.0.0 --port 8902
```

The lossless rows below drop `--photon*` and use `--prefill-profile lossless`; everything else is the same.

## Results

### Cold prefill vs context length (photon-dsa, no cache hits)

Each prompt is a fresh slice of filler text (Python stdlib + Debian copyright files) with a unique tag at the front, so nothing comes from the prefix cache. TTFT is measured client-side (streaming).

| Prompt tokens | TTFT 350 W | 350 W | 225 W |
|---:|---:|---:|---:|
| 4,518 | 0.73 s | 6,149 tok/s | 3,502 tok/s |
| 9,145 | 1.50 s | 6,097 tok/s | 3,362 tok/s |
| 21,292 | 3.62 s | 5,874 tok/s | 3,257 tok/s |
| 31,288 | 4.65 s | 6,727 tok/s | 3,769 tok/s |
| 42,714 | 5.22 s | 8,178 tok/s | 4,601 tok/s |
| 62,924 | 5.68 s | 11,083 tok/s | 6,322 tok/s |
| 78,057 | 6.56 s | 11,893 tok/s | 6,823 tok/s |
| 104,024 | 8.21 s | 12,678 tok/s | 7,370 tok/s |
| 174,034 | 12.07 s | **14,419 tok/s** | 8,606 tok/s |

Lossless at 350 W, from the recall test below: 52K in 9.0 s, 100K in 17.5 s, 137K in 24.9 s (≈5.5–5.8K tok/s).

### Decode: code vs prose (single session, DFly2, max 1,500 tokens)

| Prompt | 350 W | 225 W | 225 W, thinking on |
|---|---:|---:|---:|
| CUDA tiled matmul + host code | 291.1 | 198.2 | 188.8 |
| Python LRU cache with TTL + pytest | 265.4 | 187.6 | 144.0 |
| Rust binary search tree | 264.1 | 181.4 | 165.8 |
| TypeScript Express REST API | 252.5 | 178.9 | 140.6 |
| Essay, ~800 words | 191.5 | 134.4 | 136.4 |
| Essay in Vietnamese | 188.9 | 129.5 | 133.3 |
| Short story, ~900 words | 174.1 | 131.8 | 133.0 |

tok/s, thinking off unless noted. At 350 W the GPU stayed at 54–62 °C.

**Power limit matters a lot on this card**: 225 W → 350 W gave about +40% decode and +70–80% prefill.

### Multi-turn TTFT (photon-dsa, `--session-resume`, prefix ring)

One long prompt, then three short follow-up questions in the same conversation.

| Context | Cold TTFT (350 W) | Follow-up TTFT (350 W) | Follow-up TTFT (225 W) |
|---:|---:|---:|---:|
| 10,435 | 1.71 s | 0.05 s | 0.05–0.06 s |
| 48,053 | 5.51 s | 0.49–0.71 s | 0.88–1.26 s |
| 99,644 | 7.89 s | 0.44–0.80 s | 0.07–1.38 s |

### Multi-needle recall: photon-dsa vs lossless (350 W)

Six codes (`project ALPHA..FOXTROT → 6-digit code`) inserted at 10/25/40/55/70/85% depth, then the model is asked to list all six. Single run per cell, so treat this as a spot check, not a benchmark.

| Profile | How it was asked | ~52K | ~100K | ~137K |
|---|---|:-:|:-:|:-:|
| lossless | same turn | **6/6** | **6/6** | **6/6** |
| photon-dsa | same turn (cold) | 4/6 | 1/6 | 1/6 |
| photon-dsa | turn 2 (context first, then the question) | 5/6 | 2/6 | 3/6 |

Missed codes were mostly answered as "not found", but at ~137K cold the model returned made-up codes for the five it missed, and it was not simply the front/tail ones that survived (at 137K the 25%-depth code was the only hit). So on this rig photon-dsa is fast and fine for chat/agent turns, but for exact lookup deep inside a long document `lossless` was the reliable path. Happy to rerun with other `--photon-dsa-*` budgets if that helps.

## Reproduce

```bash
export NEFON_URL=http://127.0.0.1:8902 NEFON_LOG=/path/to/serve.log   # NEFON_LOG optional
python3 bench_nefon.py q4-prefill-350w --prefill
python3 bench_nefon.py q4-decode-350w --decode --nothink
python3 warm_turns.py
python3 needle_recall.py            # same-turn
python3 needle_recall.py --turn2    # ask in the second turn
```

The filler corpus is built from files on Ubuntu 24.04 (`/usr/lib/python3*/**.py`, `/usr/share/doc/*/copyright`), so token counts will differ slightly on other systems. Python 3 standard library only.
