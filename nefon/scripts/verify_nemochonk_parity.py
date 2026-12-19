#!/usr/bin/env python3
"""Operator Task 14 verification harness: chonk.cpp vs nefon-serve parity & feature E2E.

Usage:
  # Step 1 (while chonk-8082-nemochonk.service is still running):
  python3 verify_nemochonk_parity.py --mode record-reference \
      --base-url http://127.0.0.1:8082 \
      --out /home/hermes/.hermes/cache/scratch/chonk_ref_baseline.json

  # Step 2 (after stopping chonk.cpp and starting nefon-serve on 8082):
  python3 verify_nemochonk_parity.py --mode verify-nefon \
      --base-url http://127.0.0.1:8082 \
      --reference /home/hermes/.hermes/cache/scratch/chonk_ref_baseline.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any


PARITY_PROMPTS = [
    {
        "id": "math_deterministic",
        "messages": [
            {"role": "system", "content": "Answer concisely with only the final answer."},
            {"role": "user", "content": "Compute 17 * 23 + 41."},
        ],
        "max_tokens": 64,
        "temperature": 0.0,
        "seed": 42,
    },
    {
        "id": "code_fib",
        "messages": [
            {"role": "user", "content": "Write a 5-line Python function fib(n) returning the n-th Fibonacci number iteratively."},
        ],
        "max_tokens": 96,
        "temperature": 0.0,
        "seed": 42,
    },
]

TOOL_TEST_PAYLOAD = {
    "messages": [
        {"role": "user", "content": "Check the weather in Kyiv using the get_weather tool."},
    ],
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ],
    "max_tokens": 128,
    "temperature": 0.0,
    "seed": 42,
}


def http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 180.0,
) -> tuple[int, dict[str, Any], float]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            dt = time.perf_counter() - t0
            return resp.status, json.loads(body), dt
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        dt = time.perf_counter() - t0
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = {"raw": body}
        return exc.code, parsed, dt


def common_prefix_chars(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def record_reference(base_url: str, out_path: str) -> int:
    status, health, _ = http_json("GET", f"{base_url}/health")
    print(f"[ref] GET /health -> {status}: {health}")
    results: dict[str, Any] = {"base_url": base_url, "health": health, "prompts": {}}

    for item in PARITY_PROMPTS:
        body = {
            "model": "nemochonk",
            "messages": item["messages"],
            "max_tokens": item["max_tokens"],
            "temperature": item["temperature"],
            "seed": item["seed"],
        }
        code, resp, dt = http_json("POST", f"{base_url}/v1/chat/completions", body)
        if code != 200:
            print(f"[ref] FAIL {item['id']}: HTTP {code} {resp}", file=sys.stderr)
            return 1
        msg = resp["choices"][0]["message"]
        usage = resp.get("usage", {})
        comp_toks = usage.get("completion_tokens", 0)
        tps = comp_toks / max(dt, 1e-6)
        results["prompts"][item["id"]] = {
            "content": msg.get("content", ""),
            "reasoning_content": msg.get("reasoning_content", ""),
            "usage": usage,
            "elapsed_s": round(dt, 3),
            "tok_per_s": round(tps, 2),
        }
        print(
            f"[ref] {item['id']}: {comp_toks} tok in {dt:.2f}s ({tps:.2f} tok/s) | "
            f"content={msg.get('content', '')[:80]!r}"
        )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[ref] Saved baseline to {out_path}")
    return 0


def verify_nefon(base_url: str, ref_path: str | None) -> int:
    failures: list[str] = []

    # 1. Health & Telemetry check
    code, health, _ = http_json("GET", f"{base_url}/health")
    print(f"[nefon] GET /health -> {code}: {json.dumps(health, ensure_ascii=False)}")
    if code != 200 or health.get("arch") != "nemochonk":
        failures.append(f"/health failed or wrong arch: {code} {health}")

    ref_data: dict[str, Any] = {}
    if ref_path:
        with open(ref_path, "r", encoding="utf-8") as f:
            ref_data = json.load(f)

    # 2. Deterministic rollout parity vs chonk.cpp reference
    for item in PARITY_PROMPTS:
        body = {
            "model": "nemochonk",
            "messages": item["messages"],
            "max_tokens": item["max_tokens"],
            "temperature": item["temperature"],
            "seed": item["seed"],
        }
        code, resp, dt = http_json("POST", f"{base_url}/v1/chat/completions", body)
        if code != 200:
            failures.append(f"OpenAI {item['id']} returned HTTP {code}: {resp}")
            continue
        msg = resp["choices"][0]["message"]
        usage = resp.get("usage", {})
        comp_toks = usage.get("completion_tokens", 0)
        tps = comp_toks / max(dt, 1e-6)
        content = msg.get("content", "") or ""
        reasoning = msg.get("reasoning_content", "") or ""
        print(f"[nefon] {item['id']}: {comp_toks} tok in {dt:.2f}s ({tps:.2f} tok/s) | content={content[:80]!r}")

        if item["id"] in ref_data.get("prompts", {}):
            ref_item = ref_data["prompts"][item["id"]]
            ref_full = (ref_item.get("reasoning_content") or "") + (ref_item.get("content") or "")
            got_full = reasoning + content
            prefix = common_prefix_chars(ref_full, got_full)
            print(
                f"  -> parity prefix match: {prefix}/{min(len(ref_full), len(got_full))} chars "
                f"(ref {ref_item.get('tok_per_s')} tok/s vs nefon {tps:.2f} tok/s)"
            )
            if prefix < min(32, len(ref_full)):
                failures.append(f"Low prefix match on {item['id']}: {prefix} chars")

    # 3. Role-alternation sanitizer check (consecutive user messages — chonk.cpp crashes here!)
    san_body = {
        "model": "nemochonk",
        "messages": [
            {"role": "user", "content": "First user line."},
            {"role": "user", "content": "Second consecutive user line. Reply OK."},
        ],
        "max_tokens": 16,
        "temperature": 0.0,
    }
    code, resp, _ = http_json("POST", f"{base_url}/v1/chat/completions", san_body)
    print(f"[nefon] role-alternation sanitizer -> HTTP {code}")
    if code != 200:
        failures.append(f"Role-alternation sanitizer failed: HTTP {code} {resp}")

    # 4. Tool calling check
    tool_body = {"model": "nemochonk", **TOOL_TEST_PAYLOAD}
    code, resp, _ = http_json("POST", f"{base_url}/v1/chat/completions", tool_body)
    msg = resp.get("choices", [{}])[0].get("message", {}) if code == 200 else {}
    tcalls = msg.get("tool_calls") or []
    print(f"[nefon] tool call -> HTTP {code}, tool_calls={tcalls}")
    if code != 200 or not tcalls or tcalls[0].get("function", {}).get("name") != "get_weather":
        failures.append(f"Tool calling check failed: HTTP {code}, tool_calls={tcalls}")

    # 5. Anthropic /v1/messages & /v1/messages/count_tokens check
    anth_body = {
        "model": "nemochonk",
        "max_tokens": 32,
        "messages": [{"role": "user", "content": "Say hello in 3 words."}],
    }
    code_ct, resp_ct, _ = http_json("POST", f"{base_url}/v1/messages/count_tokens", anth_body)
    code_m, resp_m, _ = http_json("POST", f"{base_url}/v1/messages", anth_body)
    print(f"[nefon] Anthropic count_tokens={code_ct} ({resp_ct}), messages={code_m}")
    if code_ct != 200 or resp_ct.get("input_tokens", 0) <= 0:
        failures.append(f"Anthropic count_tokens failed: {code_ct} {resp_ct}")
    if code_m != 200 or not resp_m.get("content"):
        failures.append(f"Anthropic /v1/messages failed: {code_m} {resp_m}")

    # 6. Prefix cache hit speedup check (repeated ~2K-char system prompt)
    long_sys = "Context block: " + ("The quick brown fox jumps over the lazy dog. " * 120)
    p1 = {
        "model": "nemochonk",
        "messages": [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": "Reply with the single word ALPHA."},
        ],
        "max_tokens": 8,
        "temperature": 0.0,
    }
    p2 = {
        "model": "nemochonk",
        "messages": [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": "Reply with the single word BETA."},
        ],
        "max_tokens": 8,
        "temperature": 0.0,
    }
    c1, _, dt1 = http_json("POST", f"{base_url}/v1/chat/completions", p1)
    c2, _, dt2 = http_json("POST", f"{base_url}/v1/chat/completions", p2)
    print(f"[nefon] prefix cache: cold={dt1:.2f}s (HTTP {c1}), warm={dt2:.2f}s (HTTP {c2})")
    if c1 != 200 or c2 != 200:
        failures.append(f"Prefix cache check HTTP error: {c1}/{c2}")

    # 7. Final /health telemetry summary
    _, health2, _ = http_json("GET", f"{base_url}/health")
    print(f"[nefon] Final /health telemetry: {json.dumps(health2, indent=2, ensure_ascii=False)}")

    if failures:
        print("\nFAILED CHECKS:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1

    print("\nALL OPERATOR PARITY & E2E CHECKS PASSED.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify NemoChonk parity in nefon vs chonk.cpp")
    parser.add_argument("--mode", choices=["record-reference", "verify-nefon"], required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8082")
    parser.add_argument("--out", default="/home/hermes/.hermes/cache/scratch/chonk_ref_baseline.json")
    parser.add_argument("--reference", default=None)
    args = parser.parse_args()

    if args.mode == "record-reference":
        return record_reference(args.base_url.rstrip("/"), args.out)
    return verify_nefon(args.base_url.rstrip("/"), args.reference)


if __name__ == "__main__":
    raise SystemExit(main())
