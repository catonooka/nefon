#!/usr/bin/env python3
"""Prefill / decode speed probe for interleaved A/B runs of two nefon-serve builds.

    python3 ab_speed.py --url http://127.0.0.1:8370 --label pr3 --round 1 --out ab-pr3-1.json
    python3 ab_speed.py --compare ab-*.json

Cases (each a cold prompt: a unique salt defeats the prefix cache; numbers come from the
server's `timings` object):
    d2k    ~3K-token prompt, 256 output tokens   -> decode speed on a short context
    p16k   ~25K-token prompt, 16 output tokens   -> prefill speed
    p60k   ~92K-token prompt, 16 output tokens   -> prefill speed at long context
    d60k   ~92K-token prompt, 256 output tokens  -> decode speed at long context
Run the same server several rounds (start / stop between rounds) so drift (clocks,
temperature, page cache) hits both builds alike, then --compare.
"""
import argparse
import glob
import json
import random
import statistics
import sys
import time
import urllib.error
import urllib.request


def post(url, body, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read()), time.time() - t0
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), time.time() - t0


def long_document(approx_tokens, salt):
    rng = random.Random(20261209)
    subjects = ["harbor", "observatory", "glacier", "canyon", "archive", "reactor", "orchard", "lighthouse"]
    verbs = ["records", "measures", "archives", "calibrates", "maps", "inspects", "indexes", "compares"]
    objects = ["pressure", "sediment cores", "optical fringes", "tidal drift", "thermal gradients", "rainfall"]
    lines = [f"Report {salt}: the following entries are sensor readings."]
    size, i = 0, 0
    while size < approx_tokens * 4:
        s = (f"Entry {i}: the {rng.choice(subjects)} {rng.choice(verbs)} {rng.choice(objects)} "
             f"at {rng.uniform(0, 90):.3f} degrees, reading {rng.uniform(0, 500):.2f} units.")
        lines.append(s)
        size += len(s)
        i += 1
    return "\n".join(lines)


CASES = {  # name: (approx prompt tokens, max_tokens, repeats per round)
    "d2k": (2048, 256, 2),
    "p16k": (16384, 16, 3),
    "p60k": (60000, 16, 2),
    "d60k": (60000, 256, 2),
}


def run(url, label, rnd):
    out = {"label": label, "round": rnd, "cases": {}}
    for name, (ntok, max_tokens, reps) in CASES.items():
        rows = []
        for i in range(reps):
            salt = f"{label}-r{rnd}-{name}-{i}-{time.time_ns()}"
            body = {"model": "nefon", "temperature": 0.0, "seed": 1, "enable_thinking": False, "max_tokens": max_tokens,
                    "messages": [{"role": "user", "content": long_document(ntok, salt) +
                                  "\n\nIn one short sentence, what do these entries describe? Answer with a full sentence and then stop."}]}
            code, j, _ = post(url, body)
            t = j.get("timings") or {}
            u = j.get("usage") or {}
            rows.append({"http": code, "prompt_tokens": u.get("prompt_tokens"), "cached": t.get("prefix_cached_tokens"),
                         "prefill_tps": t.get("prompt_per_second"), "prompt_ms": t.get("prompt_ms"),
                         "dec_tps": t.get("predicted_per_second"), "out_tokens": u.get("completion_tokens")})
        out["cases"][name] = rows
        pf = [r["prefill_tps"] for r in rows if r.get("prefill_tps")]
        dc = [r["dec_tps"] for r in rows if r.get("dec_tps")]
        print(f"  {label} r{rnd} {name:5s} in={rows[0]['prompt_tokens']} cached={rows[0]['cached']} | prefill "
              f"{statistics.median(pf):.0f} tok/s | decode {statistics.median(dc):.1f} tok/s over {rows[0]['out_tokens']} tok", flush=True)
    return out


def compare(pattern):
    files = sorted(glob.glob(pattern))
    data = {}  # label -> case -> list of values across all rounds
    for f in files:
        d = json.load(open(f))
        c = data.setdefault(d["label"], {})
        for name, rows in d["cases"].items():
            for r in rows:
                c.setdefault(name, {"prefill_tps": [], "dec_tps": []})
                for k in ("prefill_tps", "dec_tps"):
                    if r.get(k):
                        c[name][k].append(r[k])
    labels = sorted(data)
    if len(labels) != 2:
        print(f"need exactly two labels in {pattern}, found {labels}")
        return 2
    a, b = labels
    print(f"{'case':6s} {'metric':11s} {a[:22]:>26s} {'':2s} {b[:22]:>26s}   delta (median)   overlap of ranges")
    rc = 0
    for name in CASES:
        for k in ("prefill_tps", "dec_tps"):
            va, vb = data[a].get(name, {}).get(k, []), data[b].get(name, {}).get(k, [])
            if not va or not vb:
                continue
            ma, mb = statistics.median(va), statistics.median(vb)
            ra, rb = f"{min(va):.0f}..{max(va):.0f} (n={len(va)})", f"{min(vb):.0f}..{max(vb):.0f} (n={len(vb)})"
            unit = "" if k == "prefill_tps" else " "
            overlap = min(max(va), max(vb)) - max(min(va), min(vb))
            verdict = "ranges overlap" if overlap > 0 else "DISJOINT"
            print(f"{name:6s} {k:11s} {ra:>26s} {unit:2s} {rb:>26s}   {(mb - ma) / ma * 100:+6.1f}%      {verdict}")
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--label", default="run")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--compare", metavar="GLOB")
    a = ap.parse_args()
    if a.compare:
        return compare(a.compare)
    out = run(a.url.rstrip("/") + "/v1/chat/completions", a.label, a.round)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
