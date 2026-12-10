# Nefon 3-Tier Hierarchical KV Cache (VRAM -> DRAM -> NVMe SSD) — Research & Engineering Report

- **Branch (local-only):** `exp/ssd-kv-mflashkv`
- **Hardware:** SV41 — RTX 3090 24 GB (`sm_86`, PCIe Gen4 x16), 247 GiB DDR4 Host DRAM (2 MiB HugePages), ADATA LEGEND 900 PRO NVMe SSD (`7.14 GB/s` seq read / `5.70 GB/s` seq write).
- **Model:** `Qwen4-35B-A3B` EXL3 4bpw (`17.63 GiB` weights) + `DFly2-130M` drafter (`116 MiB`) + `PHOTON Post-L2 v3` (`112 MiB`).
- **Tests isolated exclusively on GPUs 2 & 3** (GPU 0 production `v0.2.0` `:8080` and GPU 1 untouched).

---

## 1. Architecture Summary (3 Tiers)

1. **Tier 1 — GDDR6X VRAM Hot Tier (`936 GB/s`):**
   - **Exact VRAM KV Pool:** Naturally holds `~291K–328K` exact tokens when uncapped (or configurable `--vram-kv-cap` for stress-testing).
   - **VRAM-Resident `idx_pool` (`0.625 KiB/tok` across 10 QSA layers):** Eliminates PCIe traffic during top-512 block scoring (100% on-GPU FP16 indexer GEMM).
   - **GPU-Native CLOCK-1 Hot Block Cache (`32K–64K tok/layer`, `401–742 MiB` VRAM):** CUDA-Graph-safe, zero host sync, `94.7–98.1%` hit rate on sparse top-512 attention blocks, preserving Static CUDA Graph decode beyond `vram_cap`.
   - **4,096-Token VRAM Local-Tail Ring Buffer (`42.5 MiB` VRAM):** Mirrors the latest 2,048–4,096 tokens so both `DFly2` (15 cross-attention layers per draft step) and QSA local-tail attention read 100% from VRAM without polluting CLOCK-1 or rolling back speculative cache lines.
   - **PHOTON + CLOCK-1 Coherency Invalidation:** `refresh_compressed_spans_exact()` invalidates CLOCK-1 after Stage 3b exact 1x replay so freshly refreshed Tier-2 DRAM blocks are never shadowed by stale coarse PHOTON blocks cached during the Stage 3a probe.

2. **Tier 2 — Pinned 2 MiB HugePage Host DRAM (`~25–50 GB/s`):**
   - **Tier-2 Cold KV Pool (`20 GiB` HugePages -> `+1,863,680` Mode-A cold tokens):** Seamless overflow past Tier-1 VRAM up to **2.18M+ total tokens** on a single 24 GB GPU.
   - **Multi-Session `PrefixRingCache` (`2–32 GiB` HugePages):** Deterministic BLAKE3-128 block-chain prefix cache (`22.50 MiB` per 2,048-token chunk + `61.56 MiB` recurrent imprint), extended to pack/unpack directly across both Tier-1 VRAM and Tier-2 Cold KV (mirroring the final 2 chunks into the 4K VRAM Local-Tail Ring on restore).

3. **Tier 3 — Cold NVMe SSD Archive (`--ssd-kv-dir`, `--ssd-kv-gib`):**
   - **Automatic Async Spillover (off the hot decode path):** When DRAM `PrefixRingCache` slots wrap around, evicted KV chunks and checkpoints spill asynchronously via 2 parallel writer threads with `POSIX_FADV_DONTNEED` (zero OS page-cache bloat).
   - **Smart Leaf + 16K Checkpoint State Spilling:** Only conversation leaves (`!has_child`) and 16K coarse boundaries spill the `61.56 MiB` recurrent state to SSD (all 2K KV chunks still spill), cutting SSD footprint and write traffic by **2.73x** (`11.57 GiB -> 4.24 GiB` for 288K tokens across 5 sessions; `~15.1 KiB/tok` -> **~8.9M archived tokens per 128 GiB NVMe**).
   - **Parallel 4-Thread NVMe `pread` Promotion + Persistent `index.bin`:** Restores evicted or post-reboot conversations at **3.5–5.7 GB/s end-to-end** (true cold NVMe NAND with OS page cache evicted).
   - **No lossless zstd on INT8 KV:** Measured INT8 KV Shannon entropy = `7.60 bits/byte` (only `1.06x` compression at `~420 MiB/s`, >15x slower than raw NVMe read), so raw 22.5 MiB chunks are stored directly.

---

## 2. Verified Benchmark Results (RTX 3090 24 GB — GPUs 2 & 3)

### A. Single-Request Stress Test (`vram_cap = 8,192`, NO PHOTON — Forces >93–98% of KV into Tier-2 DRAM)

| Variant | Context (actual tok) | TTFT | Decode (tok/s) | ITL p50 / p95 | Needle Recall |
|---|---:|---:|---:|---:|---|
| All-VRAM Baseline (`468K`) | 32,000 | 8.91s | 156.0 | 6.8 / — ms | True |
| All-VRAM Baseline (`468K`) | 100,000 | 29.81s | 146.9 | 7.3 / — ms | True |
| Baseline Tier-2 Zero-Copy (`v8k`) | 32,000 | 19.98s | 124.0 | — | True |
| Baseline Tier-2 Zero-Copy (`v8k`) | 100,000 | 89.53s | 107.4 | 10.5 / — ms | True |
| Proto 1 (`v8k`, VRAM idx + CLOCK-1 `64K/L`) | 100,000 | 36.86s | 125.1 | — | True |
| Proto 1 (`v8k`, VRAM idx + CLOCK-1 `64K/L`) | 200,000 | 82.64s | 106.8 | 9.6 / 17.0 ms | True |
| **Proto 2 (`v8k`, CLOCK-1 `32K/L` + 4K Ring)** | **41,398** | **13.94s** | **152.4** | **7.8 / 12.7 ms** | **True** |
| **Proto 2 (`v8k`, CLOCK-1 `64K/L` + 4K Ring)** | **82,752** | **27.58s** | **126.9** | **8.4 / 15.1 ms** | **True** |
| **Proto 2 (`v8k`, CLOCK-1 `64K/L` + 4K Ring)** | **129,253** | **48.09s** | **119.9** | **9.0 / 12.9 ms** | **True** |
| **Proto 2 (`v8k`, CLOCK-1 `64K/L` + 4K Ring)** | **258,399** | **128.27s** | **108.1** | **10.1 / 16.7 ms** | **True** |
| **Proto 2 (`v8k`, CLOCK-1 `64K/L` + 4K Ring)** | **516,753** | **357.09s** | **90.8** | **12.3 / 19.8 ms** | **True** |

### B. Multi-Session 3-Tier Spillover & Cold Reboot Resume (GPU 2, `PrefixRing = 2 GiB` + `NVMe SSD = 32 GiB`, `vram_cap = 8K`)

| Test Step | Tokens | TTFT | Speedup vs Cold | Decode (tok/s) | Recall | Restore Source |
|---|---:|---:|---:|---:|---|---|
| Session A Cold Prefill | 48,723 | 16.44s | 1.0x | 186.4 | True | Cold compute |
| Session A DRAM Hit | 48,720 | **0.69s** | **23.8x** | 154.1 | True | 23 DRAM (`43.4 ms` / `13.98 GB/s`) |
| Session A Evicted -> SSD Resume | 48,720 | **1.05s** | **15.7x** | 171.4 | True | 23 SSD chunks |
| Session E Cold Prefill | 101,207 | 49.50s | 1.0x | 118.1 | True | Cold compute |
| Session E Evicted -> SSD Resume | 101,204 | **0.79s** | **62.7x** | 163.3 | True | 14 DRAM + 35 SSD |
| **Post-Reboot Cold NVMe (OS Page Cache Evicted)** Session D | 48,721 | **1.05s** | **20.2x** | 156.6 | **True** | 23 Cold NVMe (`172.1 ms` / `3.53 GB/s`) |
| **Post-Reboot Cold NVMe (OS Page Cache Evicted)** Session E | 101,203 | **0.74s** | **66.9x** | 142.4 | **True** | 49 Cold NVMe (`306.4 ms` / `3.98 GB/s`) |

### C. Production 3-Tier Uncapped-VRAM + PHOTON Scaling to **1.23 MILLION TOKENS** (GPU 3, `total_cap = 2.15M–2.18M`, Needle at 60% Depth)

| Context Scale | Tokens | TTFT | Decode (tok/s) | ITL p50 / p95 | Recall (60% depth) | Notes |
|---|---:|---:|---:|---:|---|---|
| 100K Cold (Tier-1 VRAM) | 126,395 | **10.59s** | **152.3** | — / 19.5 ms | **True** | 100% Tier-1 VRAM |
| 256K Cold (Tier-1 -> Tier-2) | 323,459 | **24.83s** | **122.5** | 10.3 / 16.8 ms | **True** | Seamless spill past 315K VRAM |
| **512K Cold (Tier-1 + Tier-2)** | **646,813** | **64.61s** | **82.3** | **13.3 / 21.5 ms** | **True** | Needle @ ~388K (Tier-2 DRAM) |
| **512K Turn-2 Hybrid Resume** | **646,799** | **5.14s** | **99.1** | **8.9 / 21.8 ms** | **True** | 242 DRAM + 73 SSD (`1.32s` / `5.68 GB/s`) |
| **1M Cold (Tier-1 + Tier-2)** | **1,228,111** | **202.16s** | **61.4** | **18.7 / 29.9 ms** | **True** | Needle @ ~737K (Tier-2 DRAM) |
| **1M Turn-2 Hybrid Resume** | **1,228,097** | **11.09s** | **61.7** | **18.5 / 29.8 ms** | **True** | 242 DRAM + 357 SSD (`5.63s` / `2.52 GB/s`) |

---

## 3. Recommended Launch Recipe (3-Tier Mode, Single RTX 3090 24 GB)

```bash
NEFON_TIER2_VRAM_OPT=1 \
NEFON_T2_VRAM_IDX=1 \
NEFON_T2_CACHE_BLKS=8192 \
./nefon-serve \
  --model /home/aisever/models/qwen4-35b-a3b-ablit-exl3 \
  --model-id qwen4-35b-a3b-heretic-exl3-4bpw \
  --dfly2 /home/aisever/hyperfold-data/dfly2_qwen4_130m.hfd --draft-k 5 \
  --photon /home/aisever/hyperfold-data/photon_qwen4_adapter.hfp \
    --photon-threshold 16384 --photon-front-exact 8192 --photon-lazy-bursts 0 \
  --tier2-kv \
  --prefix-ring-gib 16 \
  --ssd-kv-dir /path/to/nefon-ssd-archive --ssd-kv-gib 128
```

- Always launch with `LimitMEMLOCK=infinity` (e.g., systemd unit or `systemd-run --user --property=LimitMEMLOCK=infinity`).
- Capacity: **~292K–315K Tier-1 VRAM exact** + **1.86M Tier-2 HugePage DRAM** = **2.15M+ live context**, backed by **128 GiB NVMe SSD (~8.9M archived tokens across sessions, persistent across restarts)**.
