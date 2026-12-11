#!/usr/bin/env bash
# Full vision verification of one nefon-serve build:
#   1. ctest: the vision / multimodal unit tests of the build tree
#   2. E2E suite in three modes, each against a freshly started server:
#        secure (default policy) | optin (--vision-allow-http --vision-allow-local-files
#        --vision-min-pixels 230400)
#        | novision (--no-vision)
#   3. prefill / decode / vision latency benchmark
#   4. a markdown summary of all of it
#
# One test server at a time: a host whose production server pins hugetlb memory usually has
# room for exactly one more server. The script refuses GPUs that are in use and GPUs listed
# in --reserved-gpus.
#
# usage: run_vision_suite.sh --bin <nefon-serve> --gpu <id> [options]
#   --model <dir>          model directory
#   --build <dir>          build tree for ctest (default: the binary's directory)
#   --port <n>             default 8370
#   --out <dir>            reports (default ./vision-report)
#   --base-flags "..."     nefon-serve flags for every server (see DEFAULT_FLAGS below)
#   --adapters <dir>       directory of the PHOTON / DFly2 adapters
#   --reserved-gpus "0 1"  GPUs that are never touched
#   --skip-ctest | --skip-e2e | --skip-bench | --modes "secure optin novision"
set -uo pipefail

BIN=""; GPU=""; MODEL=/home/aisever/models/qwen4-35b-a3b-ablit-exl3; BUILD=""; PORT=8370; OUT=./vision-report
BASE_FLAGS=""; ADAPTERS=/home/aisever/hyperfold-data; RESERVED=""; MODES="secure optin novision"
SKIP_CTEST=0; SKIP_E2E=0; SKIP_BENCH=0
while [ $# -gt 0 ]; do
  case "$1" in
    --bin) BIN=$2; shift 2;;
    --gpu) GPU=$2; shift 2;;
    --model) MODEL=$2; shift 2;;
    --build) BUILD=$2; shift 2;;
    --port) PORT=$2; shift 2;;
    --out) OUT=$2; shift 2;;
    --base-flags) BASE_FLAGS=$2; shift 2;;
    --adapters) ADAPTERS=$2; shift 2;;
    --reserved-gpus) RESERVED=$2; shift 2;;
    --modes) MODES=$2; shift 2;;
    --skip-ctest) SKIP_CTEST=1; shift;;
    --skip-e2e) SKIP_E2E=1; shift;;
    --skip-bench) SKIP_BENCH=1; shift;;
    -h|--help) sed -n '2,24p' "$0"; exit 0;;
    *) echo "unknown argument: $1" >&2; exit 2;;
  esac
done
[ -x "$BIN" ] || { echo "--bin <nefon-serve> is required" >&2; exit 2; }
[ -n "$GPU" ] || { echo "--gpu <id> is required" >&2; exit 2; }
for r in $RESERVED; do [ "$r" = "$GPU" ] && { echo "REFUSED: GPU $GPU is reserved" >&2; exit 2; }; done
BIN=$(readlink -f "$BIN")
[ -n "$BUILD" ] || BUILD=$(dirname "$BIN")
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
SUMMARY="$OUT/SUMMARY.md"
: > "$SUMMARY"

# A production-like launch: PHOTON-DSA prefill, session resume, prefix ring, DFly2 drafting.
[ -n "$BASE_FLAGS" ] || BASE_FLAGS="--vram-arena-mib 23200 --photon $ADAPTERS/photon_qwen4_adapter.hfp --photon-threshold 16384 --photon-front-exact 8192 --photon-lazy-bursts 0 --prefill-profile photon-dsa --session-resume --prefix-ring-gib 16 --dfly2 $ADAPTERS/dfly2_qwen4_130m.hfd --draft-k 5 --default-max-tokens 8192 --think-budget 1024"

say() { echo "[$(date -u +%H:%M:%S)] $*"; }
line() { echo "$*" >> "$SUMMARY"; echo "$*"; }
line "# Vision verification - $(basename "$BIN") on GPU $GPU"
line ""
line "binary: \`$BIN\` (\`$("$BIN" --version 2>&1 | head -1)\`), model: \`$MODEL\`"
line ""

# cudaHostRegister of the hugetlb arenas needs an unlimited memlock limit.
if [ "$(ulimit -l)" != "unlimited" ]; then
  ulimit -l unlimited 2>/dev/null || { echo "memlock limit is $(ulimit -l) kB and cannot be raised; run from a shell with ulimit -l unlimited (or systemd-run -p LimitMEMLOCK=infinity)" >&2; exit 3; }
fi

SRV=""
serve() { # serve <logfile> [flags...]
  local log=$1; shift
  local used; used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU")
  if [ "$used" -gt 2000 ]; then say "REFUSED: GPU $GPU already has ${used} MiB in use"; return 3; fi
  : > "$log"
  CUDA_VISIBLE_DEVICES=$GPU "$BIN" --model "$MODEL" --model-id qwen4-35b-a3b-heretic-exl3-4bpw \
      --host 127.0.0.1 --port "$PORT" $BASE_FLAGS "$@" >> "$log" 2>&1 &
  SRV=$!
  for i in $(seq 1 140); do
    if curl -sf --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
      say "server ready pid=$SRV [$*]"
      return 0
    fi
    if ! kill -0 "$SRV" 2>/dev/null; then say "SERVER DIED; log tail:"; tail -5 "$log"; return 4; fi
    sleep 3
  done
  say "TIMEOUT waiting for /health"; kill "$SRV" 2>/dev/null; return 5
}
stop_srv() { if [ -n "$SRV" ]; then kill "$SRV" 2>/dev/null; wait "$SRV" 2>/dev/null; SRV=""; sleep 4; say "server stopped"; fi; }
trap 'stop_srv' EXIT
health() { curl -s --max-time 5 "http://127.0.0.1:$PORT/health"; }

FAIL=0

# ---- 1. unit tests -------------------------------------------------------------
if [ "$SKIP_CTEST" = 0 ]; then
  say "ctest (vision / multimodal targets)"
  line "## Unit tests (ctest - the whole build tree, GPU tests included)"
  line ""
  if CUDA_VISIBLE_DEVICES=$GPU ctest --test-dir "$BUILD" --output-on-failure \
        > "$OUT/ctest.log" 2>&1; then
    line "\`\`\`"; line "$(grep -E "tests passed" "$OUT/ctest.log")"; line "\`\`\`"
  else
    FAIL=1
    line '```'; while read -r l; do line "$l"; done < <(grep -E "Test +#|\*\*\*|tests passed|FAIL|Failed" "$OUT/ctest.log" | head -40); line '```'
  fi
  line ""
fi

# ---- 2. E2E in three modes -----------------------------------------------------
if [ "$SKIP_E2E" = 0 ]; then
  for mode in $MODES; do
    case "$mode" in
      secure) MODE_FLAGS="";;
      optin) MODE_FLAGS="--vision-allow-http --vision-allow-local-files --vision-min-pixels 230400";;
      novision) MODE_FLAGS="--no-vision";;
      *) say "unknown mode $mode"; FAIL=1; continue;;
    esac
    say "E2E mode=$mode"
    line "## E2E - mode \`$mode\`"
    line ""
    if serve "$OUT/server-$mode.log" $MODE_FLAGS; then
      H=$(health)
      line "server: \`$(echo "$H" | python3 -c 'import sys,json; h=json.load(sys.stdin); print({k:h.get(k) for k in ("version","vision_enabled","vision_max_pixels","vision_min_pixels","vision_video_side","vision_allow_http","vision_allow_local_files")})')\`"
      line ""
      python3 "$HERE/test_vision_e2e.py" --base-url "http://127.0.0.1:$PORT" --mode "$mode" \
          --media-dir "$OUT/media" --out "$OUT/e2e-$mode.json" --report-md "$OUT/e2e-$mode.md" \
          > "$OUT/e2e-$mode.log" 2>&1
      rc=$?
      [ $rc -eq 0 ] || FAIL=1
      while read -r l; do line "$l"; done < <(grep -E "^[0-9]+/[0-9]+ checks passed|^  [a-z_]+ +[0-9]+/[0-9]+" "$OUT/e2e-$mode.log")
      line ""
      line "<sub>per-check table: \`e2e-$mode.md\`, raw log: \`e2e-$mode.log\`</sub>"
      line ""
      stop_srv
    else
      FAIL=1; line "**server failed to start** (see \`server-$mode.log\`)"; line ""; stop_srv
    fi
  done
fi

# ---- 3. prefill / decode / vision latency -------------------------------------
if [ "$SKIP_BENCH" = 0 ]; then
  say "benchmark"
  line "## Latency and throughput (median of 3 unless noted)"
  line ""
  if serve "$OUT/server-bench.log"; then
    python3 "$HERE/bench_vision_perf.py" --url "http://127.0.0.1:$PORT" --label "$(basename "$BIN")" \
        --out "$OUT/bench.json" > "$OUT/bench.log" 2>&1
    line '```'; while read -r l; do line "$l"; done < "$OUT/bench.log"; line '```'
    stop_srv
  else
    FAIL=1; line "**server failed to start** (see \`server-bench.log\`)"; stop_srv
  fi
  line ""
fi

line "---"
if [ $FAIL -eq 0 ]; then line "**RESULT: all stages passed.**"; else line "**RESULT: FAILURES - see the sections above.**"; fi
say "done -> $SUMMARY"
exit $FAIL
