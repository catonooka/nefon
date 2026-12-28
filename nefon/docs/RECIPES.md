# GPU Recipes & Presets for `nefon-serve`

This guide summarizes recommended `nefon-serve` presets and configuration files across common GPU VRAM tiers.

## Quick Start with `--preset` and `--doctor`

Run preflight diagnostics before launching a large model:

```bash
nefon-serve --doctor
```

Launch with automatic VRAM-based preset selection:

```bash
nefon-serve --model /path/to/model --preset auto
```

Or load a JSON configuration file (`--config`, where explicit CLI flags still override JSON keys), or generate a starter config:

```bash
nefon-serve --init-config --preset auto > nefon.json
nefon-serve --list-models
nefon-serve --model /path/to/model --preset auto --save-preset nefon-auto.json
nefon-serve --config nefon-auto.json --dry-run
nefon-serve --config nefon-auto.json
```

For `systemd --user` deployments (with `LimitMEMLOCK=infinity` for hugepage DMA), see [`nefon-serve.service`](nefon-serve.service).

Example `nefon.json`:

```json
{
  "model": "/path/to/model",
  "alias": "my-model",
  "port": 8902,
  "preset": "balanced",
  "think_budget": 4096
}
```

## VRAM Tier Recipes

### 16 GB VRAM (`--preset low-vram`, e.g., RTX 4080 / 5080 / RX 7800 XT)

`--preset low-vram` (selected automatically by `--preset auto` when `<= 17.5 GiB` VRAM is detected) sets:
- `--kv-cache kvarn-k4v4` (4-bit K/V quantization)
- `--prefill-profile photon-dsa`
- `--vision-dynamic` (dynamic tile budget for vision inputs)
- `--ple-io direct` (direct host/NVMe PLE streaming)
- `--max-context 131072`

```bash
nefon-serve --model /path/to/model --preset low-vram
```

### 24 GB VRAM (`--preset balanced`, e.g., RTX 3090 / 4090 / RX 7900 XTX)

`--preset balanced` prioritizes low-latency decode and high prefix-cache hit rates:
- `--kv-cache int8`
- `--prefill-profile photon-dsa`

```bash
nefon-serve --model /path/to/model --preset balanced
```

### 24–32+ GB VRAM Long-Context (`--preset long-context`)

`--preset long-context` maximizes context window up to 512K tokens using KVarN K4V4 KV compression:
- `--kv-cache kvarn-k4v4`
- `--prefill-profile photon-dsa`
- `--max-context 524288`

```bash
nefon-serve --model /path/to/model --preset long-context
```

## Prefix-Cache & Speculative Decoding Telemetry

HTTP responses from `/v1/chat/completions` and `/v1/messages` include diagnostic headers:
- `X-Nefon-Prefix-Hit`: number of prompt tokens reused from prefix cache
- `X-Nefon-Prefix-Miss-Reason`: `hit`, `hit_swa_clamped`, `cold_empty`, `swa_window_miss`, `photon_min_tokens`, or `mismatch_at_<pos>`
- `X-Nefon-Spec-Acc`: average speculative tokens accepted per step

Use the unified benchmark and needle recall script to verify a running server:

```bash
python3 nefon/scripts/nefon_bench.py --url http://127.0.0.1:8902 --model muse-glimmer-1.5-30b
```
