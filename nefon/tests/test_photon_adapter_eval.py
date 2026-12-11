#!/usr/bin/env python3
"""Memory + speed aware greedy fact-recall eval for the nefon PHOTON adapter.

Extends the quality-side eval with host-RSS / VRAM tracking and server timings
(prompt_ms, decode tok/s, prefix cache hits) so we can see how prefill
compression trades memory and latency against fact retention, then recommends a
setting (a recipe). Quality companion to test_photon_prefix_e2e.py.

Client only: needs a running nefon-serve with PHOTON + DFly2 loaded.

    python3 tests/test_photon_adapter_eval.py --url http://127.0.0.1:8082 --out eval.json

Metric: isolated greedy fact recall (temperature 0, seeded), plus a memory +
timing snapshot captured around each request.
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.request

DEFAULT_URL = "http://127.0.0.1:8082"
MODEL_ID = "qwen4-35b-a3b"


def http_json(url, method="GET", payload=None, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"},
                                 method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def find_server_pid():
    try:
        out = subprocess.check_output(["pgrep", "-f", "nefon-serve"], text=True).strip()
        pids = [int(p) for p in out.split() if p.strip()]
        return pids[0] if pids else None
    except Exception:
        return None


def host_rss_mib(pid):
    if not pid:
        return None
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return None


def vram_mib(base_url):
    try:
        h = http_json(base_url.rstrip("/") + "/health", timeout=5)
        if "vram_arena_mib" in h:
            return float(h["vram_arena_mib"])
        if "vram_used_gib" in h:
            return float(h["vram_used_gib"]) * 1024.0
    except Exception:
        pass
    return None


def memory_snapshot(base_url, pid):
    return {"host_rss_mib": host_rss_mib(pid), "vram_mib": vram_mib(base_url),
            "ts": time.time()}


def chat(url, messages, max_tokens=200, seed=1234):
    r = http_json(url.rstrip("/") + "/v1/chat/completions", method="POST",
                  payload={"model": MODEL_ID, "messages": messages,
                           "temperature": 0.0, "top_p": 1.0, "max_tokens": max_tokens,
                           "enable_thinking": False, "seed": seed, "stream": False},
                  timeout=300)
    msg = r["choices"][0]["message"]
    return {"content": msg.get("content") or "",
            "finish": r["choices"][0]["finish_reason"],
            "usage": r["usage"], "timings": r.get("timings", {})}


FACTS = [
    ("ALPHA", "COBALT-48143"),
    ("BETA", "EMBER-94720"),
    ("GAMMA", "QUARTZ-31577"),
    ("DELTA", "ZEPHYR-60284"),
]


def build_doc(facts, injection_len):
    filler = (" ".join(["the quick brown fox jumps over the lazy dog"] *
                       max(1, injection_len // 9))).strip()
    records = "\n".join(f"[RECORD {name}] The verified calibration code is {value}."
                         for name, value in facts)
    return (f"{filler}\n\nArchive records:\n{records}\n\n"
            f"Q: State the exact code recorded for each record name, one line per "
            f"name as NAME=VALUE.\nA:")


def _answer_line(answer, name):
    for line in answer.splitlines():
        if name.lower() in line.lower():
            return line
    return answer


def recall(url, facts, injection_len, samples=3, pid=None):
    rows = []
    for s in range(samples):
        doc = build_doc(facts, injection_len)
        before = memory_snapshot(url, pid)
        reply = chat(url, [{"role": "user", "content": doc}], max_tokens=200)
        after = memory_snapshot(url, pid)
        answer = reply["content"]
        hits = sum(1 for name, value in facts
                   if value.lower() in _answer_line(answer, name).lower())
        rows.append({
            "sample": s, "hits": hits, "facts": len(facts),
            "recall_rate": hits / len(facts) if facts else 0.0,
            "prompt_tokens": reply["usage"]["prompt_tokens"],
            "prefix_cached_tokens": reply["timings"].get("prefix_cached_tokens", 0),
            "prompt_ms": round(reply["timings"].get("prompt_ms", 0), 1),
            "decode_tok_s": round(reply["timings"].get("predicted_per_second", 0), 1),
            "mem_delta_rss_mib": round((after["host_rss_mib"] or 0) -
                                       (before["host_rss_mib"] or 0), 1),
            "rss_after_mib": after["host_rss_mib"],
            "vram_after_mib": after["vram_mib"],
        })
    total_facts = sum(r["facts"] for r in rows)
    total_hits = sum(r["hits"] for r in rows)
    return {"target_tokens": injection_len, "samples": samples,
            "facts": total_facts, "hits": total_hits,
            "recall_rate": round(total_hits / total_facts, 3) if total_facts else 0.0,
            "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows) / len(rows), 1),
            "mean_prefix_cached_tokens": round(sum(r["prefix_cached_tokens"] for r in rows) / len(rows), 1),
            "mean_prompt_ms": round(sum(r["prompt_ms"] for r in rows) / len(rows), 1),
            "mean_decode_tok_s": round(sum(r["decode_tok_s"] for r in rows) / len(rows), 1),
            "mean_mem_delta_rss_mib": round(sum(r["mem_delta_rss_mib"] for r in rows) / len(rows), 1),
            "rows": rows}


def recommend(results):
    if not results:
        return {"best_target_tokens": None, "best_recall_rate": 0.0, "ranking": []}
    best = max(results, key=lambda r: (r["recall_rate"], -r["mean_prompt_tokens"]))
    return {"best_target_tokens": best["target_tokens"],
            "best_recall_rate": best["recall_rate"],
            "ranking": sorted(results, key=lambda r: -r["recall_rate"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--out", default="")
    ap.add_argument("--label", default="photon-adapter-eval")
    ap.add_argument("--samples", type=int, default=3)
    args = ap.parse_args()

    pid = find_server_pid()
    health = http_json(args.url.rstrip("/") + "/health", timeout=10)
    print(f"server: {health.get('model_id')}  photon={health.get('photon_enabled')}  "
          f"prefix_ring={health.get('prefix_ring_enabled')}  pid={pid}")

    facts = FACTS
    lengths = [512, 1024, 2048, 4096]

    results = []
    for target in lengths:
        print(f"\n[injection length ~{target} tokens]")
        rec = recall(args.url, facts, target, samples=args.samples, pid=pid)
        results.append(rec)
        print(f"    recall {rec['hits']}/{rec['facts']} ({rec['recall_rate']:.0%})  "
              f"prompt {rec['mean_prompt_ms']}ms  decode {rec['mean_decode_tok_s']} tok/s  "
              f"RSS delta {rec['mean_mem_delta_rss_mib']} MiB")

    recipe = recommend(results)
    print("\n==== recipe ====")
    for row in recipe["ranking"]:
        print(f"  ~{row['target_tokens']:>6} tok -> recall {row['recall_rate']:.0%}  "
              f"prompt {row['mean_prompt_ms']}ms  decode {row['mean_decode_tok_s']} tok/s")
    print(f"recommend: injection length ~{recipe['best_target_tokens']} tokens "
          f"(recall {recipe['best_recall_rate']:.0%})")

    out = {"label": args.label, "url": args.url, "health": health,
           "results": results, "recipe": recipe}
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
        print(f"full results: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
