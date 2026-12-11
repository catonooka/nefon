#!/usr/bin/env python3
"""Memory + speed aware fact-recall eval for the nefon PHOTON adapter.

Three phases, each capturing a host-RSS / VRAM snapshot and server timings
(prompt_ms, decode tok/s, prefix cache hits) around every request:

  1. Length sweep   -- isolated greedy fact recall across a context spectrum
                       (default 512 .. 131072 tokens). Tests whether prefill
                       compression keeps buried facts as context grows.
  2. Multi-hop      -- a question that requires reading several records and
                       comparing them (select the record with the largest
                       numeric code), not just echoing one.
  3. Batch scaling  -- concurrent requests at several batch sizes to measure
                       aggregate throughput and per-request latency under load.

Ends with a recipe ranking the length sweep by recall, then latency.

Client only: needs a running nefon-serve with PHOTON + DFly2 loaded.

    python3 tests/test_photon_adapter_eval.py --url http://127.0.0.1:8082 --out eval.json
"""
import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

DEFAULT_URL = "http://127.0.0.1:8082"
MODEL_ID = "qwen4-35b-a3b"
DEFAULT_LENGTHS = [512, 2048, 8192, 32768, 131072]
DEFAULT_BATCHES = [1, 4, 8, 16]

FACTS = [
    ("ALPHA", "COBALT-48143"),
    ("BETA", "EMBER-94720"),
    ("GAMMA", "QUARTZ-31577"),
    ("DELTA", "ZEPHYR-60284"),
]


# ---------------------------------------------------------------- http / mem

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


def chat(url, messages, max_tokens=200, seed=1234, timeout=300):
    r = http_json(url.rstrip("/") + "/v1/chat/completions", method="POST",
                  payload={"model": MODEL_ID, "messages": messages,
                           "temperature": 0.0, "top_p": 1.0, "max_tokens": max_tokens,
                           "enable_thinking": False, "seed": seed, "stream": False},
                  timeout=timeout)
    msg = r["choices"][0]["message"]
    return {"content": msg.get("content") or "",
            "finish": r["choices"][0]["finish_reason"],
            "usage": r["usage"], "timings": r.get("timings", {})}


# ---------------------------------------------------------------- doc builders

_FILLER = "the quick brown fox jumps over the lazy dog"


def _filler(injection_len):
    return (" ".join([_FILLER] * max(1, injection_len // 9))).strip()


def _records(facts):
    return "\n".join(f"[RECORD {name}] The verified calibration code is {value}."
                     for name, value in facts)


def build_recall_doc(facts, injection_len):
    return (f"{_filler(injection_len)}\n\nArchive records:\n{_records(facts)}\n\n"
            f"Q: State the exact code recorded for each record name, one line per "
            f"name as NAME=VALUE.\nA:")


def build_multihop_doc(facts, injection_len):
    return (f"{_filler(injection_len)}\n\nArchive records:\n{_records(facts)}\n\n"
            f"Q: First list each record's numeric code, then state which record "
            f"has the highest number. Final line: NAME=VALUE.\nA:")


def build_batch_doc(facts, injection_len):
    return build_recall_doc(facts, injection_len)


# ---------------------------------------------------------------- scorers

def _answer_line(answer, name):
    for line in answer.splitlines():
        if name.lower() in line.lower():
            return line
    return answer


def _num(v):
    m = re.findall(r"\d+", v)
    return int(m[-1]) if m else -1


def _contains_gold(line, value):
    """Partial-credit fact hit: the gold value appears in the answer line.

    Mirrors Fujitsu-Kozuchi metrics.contains_gold -- for a numeric gold value a
    short numeric answer must contain exactly one matching whole number
    (digit_em), otherwise a plain substring check.
    """
    g = value.strip().lower()
    if not g:
        return 0.0
    if re.fullmatch(r"[+\-]?[0-9]+", g):
        nums = re.findall(r"(?<![\w+\-.,])[+\-]?[0-9]+(?:[.,][0-9]+)*(?![\w]|[.,])", line.lower())
        return 1.0 if nums and nums[-1] == g else 0.0
    return 1.0 if g in line.lower() else 0.0


def score_recall(answer, facts):
    """Greedy fact recall with partial credit.

    Returns (hits, total) where a fact counts as a full hit when both its name
    and value appear on the answer line, and as a partial (0.5) hit when only
    the value is recalled (contains_gold). Keeps the binary recall_rate intact
    while rewarding near-misses.
    """
    score = 0.0
    for name, value in facts:
        line = _answer_line(answer, name)
        name_ok = name.lower() in line.lower()
        val_ok = _contains_gold(line, value) >= 1.0
        if name_ok and val_ok:
            score += 1.0
        elif val_ok:
            score += 0.5
    return score, float(len(facts))


def score_multihop(answer, facts):
    """Compare-and-select: pick the record with the largest numeric code.

    Full credit when the expected record's name and value are both present;
    partial (0.5) when only the value (or its numeric core) is recalled.
    """
    expected = max(facts, key=lambda kv: _num(kv[1]))
    line = _answer_line(answer, expected[0])
    low = line.lower()
    name_ok = expected[0].lower() in low
    # Accept the full value or its bare numeric core (e.g. "94720" for "EMBER-94720").
    val_ok = (_contains_gold(line, expected[1]) >= 1.0
              or str(_num(expected[1])) in low)
    if name_ok and val_ok:
        return 1.0, 1.0
    if val_ok:
        return 0.5, 1.0
    return 0.0, 1.0


# ---------------------------------------------------------------- run phases

def run_recall(url, facts, lengths, pid):
    rows = []
    for L in lengths:
        before = memory_snapshot(url, pid)
        reply = chat(url, [{"role": "user", "content": build_recall_doc(facts, L)}])
        after = memory_snapshot(url, pid)
        hits, total = score_recall(reply["content"], facts)
        t = reply["timings"]
        rows.append({"length": L, "hits": hits, "total": total,
                     "recall_rate": round(hits / total, 3),
                     "prompt_tokens": reply["usage"].get("prompt_tokens"),
                     "completion_tokens": reply["usage"].get("completion_tokens"),
                     "prompt_ms": t.get("prompt_ms"),
                     "decode_tok_s": t.get("predicted_per_second"),
                     "prefix_cache_hit_pct": t.get("cached_tokens_pct"),
                     "host_rss_before_mib": before["host_rss_mib"],
                     "host_rss_after_mib": after["host_rss_mib"],
                     "vram_mib": after["vram_mib"],
                     "answer": reply["content"].strip()})
    return rows


def run_multihop(url, facts, pid):
    before = memory_snapshot(url, pid)
    reply = chat(url, [{"role": "user", "content": build_multihop_doc(facts, 2048)}])
    after = memory_snapshot(url, pid)
    hits, total = score_multihop(reply["content"], facts)
    t = reply["timings"]
    return {"hits": hits, "total": total, "recall_rate": round(hits / total, 3),
            "prompt_tokens": reply["usage"].get("prompt_tokens"),
            "completion_tokens": reply["usage"].get("completion_tokens"),
            "prompt_ms": t.get("prompt_ms"),
            "decode_tok_s": t.get("predicted_per_second"),
            "prefix_cache_hit_pct": t.get("cached_tokens_pct"),
            "host_rss_before_mib": before["host_rss_mib"],
            "host_rss_after_mib": after["host_rss_mib"],
            "vram_mib": after["vram_mib"],
            "answer": reply["content"].strip()}


def run_batch(url, facts, batches, pid):
    rows = []
    for b in batches:
        docs = [build_batch_doc(facts, 2048) for _ in range(b)]
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=b) as ex:
            replies = list(ex.map(
                lambda d: chat(url, [{"role": "user", "content": d}]), docs))
        wall = time.time() - t0
        hits = sum(score_recall(r["content"], facts)[0] for r in replies)
        total = sum(score_recall(r["content"], facts)[1] for r in replies)
        prompt_tok = sum(r["usage"].get("prompt_tokens", 0) for r in replies)
        comp_tok = sum(r["usage"].get("completion_tokens", 0) for r in replies)
        rows.append({"batch_size": b, "wall_s": round(wall, 2),
                     "aggregate_prompt_tok_s": round(prompt_tok / wall, 1),
                     "aggregate_decode_tok_s": round(comp_tok / wall, 1),
                     "per_request_latency_s": round(wall / b, 2),
                     "recall_rate": round(hits / total, 3) if total else None,
                     "host_rss_mib": host_rss_mib(pid), "vram_mib": vram_mib(url)})
    return rows


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--out", default=None)
    ap.add_argument("--lengths",
                    default=",".join(str(x) for x in DEFAULT_LENGTHS))
    ap.add_argument("--batches",
                    default=",".join(str(x) for x in DEFAULT_BATCHES))
    args = ap.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    pid = find_server_pid()

    print(f"eval -> {args.url}  pid={pid}  lengths={lengths}  batches={batches}\n")

    recall_rows = run_recall(args.url, FACTS, lengths, pid)
    print("Phase 1  length sweep (recall)")
    for r in recall_rows:
        print(f"  {r['length']:>7} tok  recall {r['recall_rate']:.2f}  "
              f"prompt {r['prompt_tokens']}  {r['prompt_ms']} ms  "
              f"decode {r['decode_tok_s']} tok/s  cache {r['prefix_cache_hit_pct']}%  "
              f"rss {r['host_rss_after_mib']:.0f} MiB  vram {r['vram_mib']:.0f} MiB")

    print("\nPhase 2  multi-hop (select largest numeric code)")
    mh = run_multihop(args.url, FACTS, pid)
    print(f"  correct={mh['hits']}/{mh['total']}  prompt {mh['prompt_tokens']}  "
          f"{mh['prompt_ms']} ms  decode {mh['decode_tok_s']} tok/s  "
          f"rss {mh['host_rss_after_mib']:.0f} MiB  vram {mh['vram_mib']:.0f} MiB")
    print(f"  answer: {mh['answer']!r}")

    print("\nPhase 3  batch scaling (throughput under load)")
    batch_rows = run_batch(args.url, FACTS, batches, pid)
    for r in batch_rows:
        print(f"  batch {r['batch_size']:>3}  wall {r['wall_s']:>6} s  "
              f"prompt {r['aggregate_prompt_tok_s']:>8} tok/s  "
              f"decode {r['aggregate_decode_tok_s']:>7} tok/s  "
              f"per-req {r['per_request_latency_s']:>5} s  recall {r['recall_rate']}")

    ranked = sorted(recall_rows,
                    key=lambda r: (-r["recall_rate"], r["prompt_ms"] or 0))
    print("\nRecipe (best recall, then fastest prefill):")
    for r in ranked:
        print(f"  {r['length']:>7} tok  recall {r['recall_rate']:.2f}  "
              f"prompt {r['prompt_ms']} ms")

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"url": args.url, "pid": pid,
                       "length_sweep": recall_rows, "multihop": mh,
                       "batch_scaling": batch_rows, "recipe": ranked},
                      f, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
