#!/usr/bin/env bash
# Run the full PHOTON test suite for nefon: C++ unit tests + Python e2e + adapter eval.
#
# Usage:
#   tests/run_photon_tests.sh [URL] [MODEL_DIR]
#     URL        running nefon-serve for the Python tests (default http://127.0.0.1:8082)
#     MODEL_DIR  model dir for the model-backed C++ tests
#                (default /home/hermes/models/nefon/qwen4-35b-a3b-exl3)
#
# Outputs land in $NEFON_TEST_OUT (default /tmp/nefon_photon_tests).
# Exit code: 0 = all passed, 1 = at least one failure.
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/build"
URL="${1:-http://127.0.0.1:8082}"
MODEL_DIR="${2:-/home/hermes/models/nefon/qwen4-35b-a3b-exl3}"
OUT="${NEFON_TEST_OUT:-/tmp/nefon_photon_tests}"
mkdir -p "$OUT"
fail=0

run_cpp() {
  local name="$1"; shift
  if [ -x "$BUILD/$name" ]; then
    printf '%-28s ' "$name"
    if "$BUILD/$name" "$@" >"$OUT/$name.log" 2>&1; then
      echo "PASS"
    else
      echo "FAIL (see $OUT/$name.log)"; fail=1
    fi
  else
    printf '%-28s ' "$name"; echo "SKIP (not built)"
  fi
}

# If a server is already occupying GPU 0, standalone CUDA tests that allocate
# their own full static VRAM arena will fail with VRAM exhaustion.
server_running=0
if curl -s --max-time 1 "$URL/health" >/dev/null 2>&1; then
  server_running=1
fi

echo "==== C++ unit tests ===="
run_cpp test_photon_prefix_layout

if [ "$server_running" -eq 1 ]; then
  echo "note: server is active on $URL holding GPU VRAM; skipping standalone GPU CUDA tests."
  echo "      (to run test_prefix_ring_cache / test_photon_prefix_capture, stop the server first)"
else
  run_cpp test_prefix_ring_cache
  run_cpp test_photon_prefix_capture "$MODEL_DIR"
fi

echo
echo "==== Python e2e (server: $URL) ===="
if python3 "$ROOT/tests/test_photon_prefix_e2e.py" --url "$URL" --out "$OUT/prefix_e2e.json"; then
  echo "prefix_e2e: PASS"
else
  echo "prefix_e2e: FAIL"; fail=1
fi

echo
echo "==== Adapter eval (server: $URL) ===="
if python3 "$ROOT/tests/test_photon_adapter_eval.py" --url "$URL" --out "$OUT/adapter_eval.json"; then
  echo "adapter_eval: PASS"
else
  echo "adapter_eval: FAIL"; fail=1
fi

echo
echo "==== summary ===="
if [ "$fail" -eq 0 ]; then echo "ALL OK"; else echo "SOME FAILED"; fi
echo "outputs: $OUT"
exit "$fail"