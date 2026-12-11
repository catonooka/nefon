#!/usr/bin/env python3
"""
E2E multi-user PHOTON + PrefixRing + L3 NVMe saturation & tool-calling test.

Exercises a live `nefon-serve` endpoint with:
  1. A large ~7-8K-token tool schema block (`terminal`, `read_file`, `patch`, `tool_call`, ...)
     to confirm `pinned_prefix` stays exact under PHOTON and never blurs tool schemas.
  2. Interleaved multi-user sessions (User A, User B, plus one-shot cron noise) over
     long contexts (>16K-40K tokens) to verify cache reuse, zero cross-user GDN contamination,
     and L2/L3 `/health` telemetry.
  3. Strict validation that tool calls return clean, valid JSON arguments matching schema
     (zero `</parameter>` leakage).

Usage:
  python3 tests/test_photon_saturation_e2e.py --url http://127.0.0.1:8082 --ctx-tokens 20000
"""

import argparse
import json
import sys
import time
import urllib.request


def http_json(url: str, payload=None, timeout: int = 300):
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_large_tools(num_dummy: int = 24):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "terminal",
                "description": "Execute a shell command directly on the host. Call this tool directly; never wrap it inside tool_call.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Shell command to run"},
                        "timeout": {"type": "integer", "description": "Timeout in seconds"},
                    },
                    "required": ["command"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "tool_call",
                "description": "Invoke ONLY deferred MCP tools (never directly-listed tools like terminal).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "calls": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string"},
                                    "arguments": {"type": "object"},
                                },
                                "required": ["name", "arguments"],
                            },
                        }
                    },
                    "required": ["calls"],
                },
            },
        },
    ]
    filler_desc = (
        "Auxiliary enterprise diagnostic tool for inspecting structured telemetry records, "
        "verifying distributed configuration parameters, reconciling state snapshots across "
        "multiple storage tiers, and generating structured audit digests. "
    ) * 4
    for i in range(num_dummy):
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": f"diag_helper_{i:02d}",
                    "description": f"[{i:02d}] {filler_desc}",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "target": {"type": "string", "description": "Target resource identifier"},
                            "depth": {"type": "integer", "description": "Traversal depth limit"},
                            "verbose": {"type": "boolean", "description": "Emit extended fields"},
                            "filters": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Optional inclusion glob patterns",
                            },
                        },
                        "required": ["target"],
                    },
                },
            }
        )
    return tools


def make_haystack(tag: str, approx_tokens: int, secret_key: str, secret_val: str) -> str:
    # ~10 tokens per sentence
    sentences = []
    n_lines = max(40, approx_tokens // 14)
    mid = n_lines // 3
    for i in range(n_lines):
        if i == mid:
            sentences.append(f"RECORD {tag}-{i:05d}: {secret_key}={secret_val} (authoritative value).")
        else:
            sentences.append(
                f"LOG {tag}-{i:05d}: subsystem={tag}_node_{i % 17} status=nominal latency_ms={(i * 13) % 97} checksum={(i * 2654435761) & 0xFFFF:04x}."
            )
    return "\n".join(sentences)


def chat_turn(url: str, model: str, messages, tools, max_tokens: int = 256):
    t0 = time.monotonic()
    resp = http_json(
        f"{url}/v1/chat/completions",
        {
            "model": model,
            "messages": messages,
            "tools": tools,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "enable_thinking": False,
        },
    )
    dt = time.monotonic() - t0
    msg = resp["choices"][0]["message"]
    usage = resp.get("usage", {})
    cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
    return msg, usage.get("prompt_tokens", 0), cached, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8082")
    ap.add_argument("--ctx-tokens", type=int, default=20000)
    args = ap.parse_args()

    health0 = http_json(f"{args.url}/health")
    model = health0["model_id"]
    print(
        f"Server: {model} | photon={health0.get('photon_enabled')} dsa={health0.get('photon_dsa_enabled')} "
        f"| kv_slots={health0.get('prefix_ring_kv_slots')} st_slots={health0.get('prefix_ring_state_slots')} "
        f"| l3_spill={health0.get('prefix_spill_enabled')}"
    )

    tools = build_large_tools(24)
    sys_msg = {
        "role": "system",
        "content": (
            "You are a precise systems assistant. When asked to run a shell command, "
            "ALWAYS call the `terminal` tool directly with a JSON object containing `command`."
        ),
    }

    user_a_msgs = [
        sys_msg,
        {
            "role": "user",
            "content": make_haystack("ALPHA", args.ctx_tokens, "ALPHA_TOKEN", "774192")
            + "\n\nRun `echo ALPHA_OK` using the terminal tool.",
        },
    ]
    user_b_msgs = [
        sys_msg,
        {
            "role": "user",
            "content": make_haystack("BRAVO", args.ctx_tokens, "BRAVO_TOKEN", "338510")
            + "\n\nRun `echo BRAVO_OK` using the terminal tool.",
        },
    ]
    cron_msgs = [
        sys_msg,
        {
            "role": "user",
            "content": make_haystack("CRON", max(8000, args.ctx_tokens // 2), "CRON_ID", "999001")
            + "\n\nReply with one word: DONE",
        },
    ]

    failures = 0

    def check_tool_call(label: str, msg, expected_cmd: str):
        nonlocal failures
        tcs = msg.get("tool_calls") or []
        ok = False
        detail = f"content={msg.get('content', '')[:80]!r} tool_calls={tcs!r}"
        if len(tcs) >= 1 and tcs[0]["function"]["name"] == "terminal":
            try:
                parsed = json.loads(tcs[0]["function"]["arguments"])
                cmd = parsed.get("command", "")
                if expected_cmd in cmd and "</parameter>" not in cmd:
                    ok = True
                    detail = f"terminal(command={cmd!r})"
            except Exception as exc:
                detail = f"INVALID JSON: {exc}"
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {label}: {detail}")
        if not ok:
            failures += 1
        return tcs

    # Turn 1: User A cold
    m_a1, pt, ct, dt = chat_turn(args.url, model, user_a_msgs, tools)
    print(f"[Turn A1 cold] prompt={pt} cached={ct} time={dt:.2f}s")
    tcs_a1 = check_tool_call("A1 terminal tool_call", m_a1, "ALPHA_OK")

    # Turn 1: User B cold (should share pinned system/tools prefix!)
    m_b1, pt, ct, dt = chat_turn(args.url, model, user_b_msgs, tools)
    print(f"[Turn B1 cold] prompt={pt} cached={ct} time={dt:.2f}s")
    tcs_b1 = check_tool_call("B1 terminal tool_call", m_b1, "BRAVO_OK")

    # One-shot cron noise in between
    _, pt, ct, dt = chat_turn(args.url, model, cron_msgs, tools, max_tokens=32)
    print(f"[Cron noise  ] prompt={pt} cached={ct} time={dt:.2f}s")

    # Turn 2: User A warm (recall secret + tool call)
    if tcs_a1:
        user_a_msgs.append({"role": "assistant", "content": m_a1.get("content") or "", "tool_calls": tcs_a1})
        user_a_msgs.append({"role": "tool", "tool_call_id": tcs_a1[0]["id"], "content": "ALPHA_OK"})
    else:
        user_a_msgs.append({"role": "assistant", "content": m_a1.get("content") or "ALPHA_OK"})
    user_a_msgs.append(
        {
            "role": "user",
            "content": "Now call `terminal` with command `echo <ALPHA_TOKEN>` replacing <ALPHA_TOKEN> with the exact numeric value of ALPHA_TOKEN from the log above.",
        }
    )
    m_a2, pt, ct, dt = chat_turn(args.url, model, user_a_msgs, tools)
    print(f"[Turn A2 warm] prompt={pt} cached={ct} time={dt:.2f}s")
    if ct == 0:
        print("  [FAIL] A2 warm expected cached_tokens > 0!")
        failures += 1
    check_tool_call("A2 recall+terminal", m_a2, "774192")

    # Turn 2: User B warm (recall secret + tool call, zero contamination from User A)
    if tcs_b1:
        user_b_msgs.append({"role": "assistant", "content": m_b1.get("content") or "", "tool_calls": tcs_b1})
        user_b_msgs.append({"role": "tool", "tool_call_id": tcs_b1[0]["id"], "content": "BRAVO_OK"})
    else:
        user_b_msgs.append({"role": "assistant", "content": m_b1.get("content") or "BRAVO_OK"})
    user_b_msgs.append(
        {
            "role": "user",
            "content": "Now call `terminal` with command `echo <BRAVO_TOKEN>` replacing <BRAVO_TOKEN> with the exact numeric value of BRAVO_TOKEN from the log above.",
        }
    )
    m_b2, pt, ct, dt = chat_turn(args.url, model, user_b_msgs, tools)
    print(f"[Turn B2 warm] prompt={pt} cached={ct} time={dt:.2f}s")
    if ct == 0:
        print("  [FAIL] B2 warm expected cached_tokens > 0!")
        failures += 1
    check_tool_call("B2 recall+terminal", m_b2, "338510")

    health1 = http_json(f"{args.url}/health")
    print(
        f"Health after: kv_live={health1.get('prefix_ring_kv_live')}/{health1.get('prefix_ring_kv_slots')} "
        f"st_live={health1.get('prefix_ring_state_live')}/{health1.get('prefix_ring_state_slots')} "
        f"pinned_kv={health1.get('prefix_ring_kv_pinned')} "
        f"l3_spills={health1.get('prefix_l3_spills')} l3_kv_hits={health1.get('prefix_l3_kv_hits')}"
    )
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
