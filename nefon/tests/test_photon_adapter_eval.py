#!/usr/bin/env python3
"""Greedy fact-recall eval harness for the nefon PHOTON adapter.

Measures how well PHOTON prefill compression preserves facts, sweeps injection
length and fact depth, and recommends the best setting (a recipe). Quality-side
companion to test_photon_prefix_e2e.py (prefix capture / cache behaviour).

Client only: needs a running nefon-serve, ideally with PHOTON + DFly2 loaded:

    nefon-serve --model <dir> --host 127.0.0.1 --port 8931         --photon photon_qwen4_adapter_v3.hfp --dfly2 dfly2_qwen4_130m.hfd         [--photon-front-exact 2048] [--photon-mode-b] [--tier2-kv]
    python3 tests/test_photon_adapter_eval.py --url http://127.0.0.1:8931 --out eval.json

Metric: isolated greedy fact recall (temperature 0, seeded).
  - EM (exact match): a string fact counts when its exact code appears in the
    normalised answer.
  - digit-EM: a numeric fact counts when the expected number is recovered.
  - recall rate: EM hits / total facts asked.

Sweep axes (per request): injection length (--lengths) and fact depth (--depths).
Compression-ratio knobs are server launch flags (--photon-front-exact,
--photon-threshold, --photon-mode-b); the adapter chunker factor C (2/4/8) lives
in the .hfp header. Run the harness once per server config to compare them.

Exit code: 0 = ran clean, 2 = server unreachable.
"""

import argparse
import json
import random
import re
import sys
import urllib.error
import urllib.request

MODEL_ID = "qwen4-35b-a3b"

TOPICS = ["oceanography", "metallurgy", "botany", "cartography", "seismology",
          "optics", "hydrology", "acoustics", "astronomy", "geodesy",
          "glaciology", "thermodynamics"]
CITIES = ["Reykjavik", "Valparaiso", "Nagasaki", "Bergen", "Dunedin", "Genoa",
          "Halifax", "Tromso", "Ushuaia", "Hobart", "Aarhus", "Ljubljana",
          "Coimbra", "Bordeaux", "Sapporo", "Innsbruck"]
METRICS = ["salinity", "barometric pressure", "thermal conductivity",
           "acoustic attenuation", "sediment density", "surface albedo",
           "tidal amplitude", "wind shear", "corrosion rate", "refractive index"]
UNITS = ["ppt", "hPa", "W/mK", "dB/km", "g/cm3", "0-1", "m", "m/s", "mm/yr", "RIU"]
WORDS = ["COBALT", "EMBER", "ORION", "HELIOS", "FROST", "ZEPHYR", "QUARTZ",
         "NOVA", "LARSEN", "VESPER"]

SYSTEM_RECALL = (
    "You are a precise assistant embedded in a tool harness. Recall questions are "
    "fact-recall tests: answer them directly from the archive text, in the requested "
    "format only. Never call a tool for them. No preamble, no explanation.\n\n"
    + "".join(f"Rule {i+1}: archive record {i+1} is read-only. When quoting it keep "
              f"the identifier, the city and the metric exactly as written.\n"
              for i in range(24))
)

QUESTION = ("\n\nQuestion: state the exact code or value recorded in the archive for "
            "each item below. Reply with one line per item, NAME=VALUE, and nothing "
            "else. Do not call any tool.\n")


# --------------------------------------------------------------------------- http

def post(url, path, payload, timeout=900):
    req = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


def get(url, path, timeout=60):
    try:
        with urllib.request.urlopen(url.rstrip("/") + path, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, {}


def chat(url, messages, max_tokens=200, seed=1):
    st, d = post(url, "/v1/chat/completions", {
        "model": MODEL_ID, "messages": messages, "temperature": 0.0, "top_p": 1.0,
        "max_tokens": max_tokens, "enable_thinking": False, "seed": seed, "stream": False})
    if st != 200:
        raise RuntimeError(f"HTTP {st}: {json.dumps(d)[:300]}")
    msg = d["choices"][0]["message"]
    return {"content": msg.get("content") or "", "finish": d["choices"][0]["finish_reason"],
            "usage": d["usage"], "timings": d.get("timings", {})}


def count_tokens(url, system, user_text):
    st, d = post(url, "/v1/messages/count_tokens", {
        "model": MODEL_ID, "system": system,
        "messages": [{"role": "user", "content": user_text}]})
    if st != 200:
        raise RuntimeError(f"count_tokens HTTP {st}: {json.dumps(d)[:300]}")
    return d["input_tokens"]


# --------------------------------------------------------------------------- facts

def make_string_fact(rng, name, used):
    while True:
        code = f"{rng.choice(WORDS)}-{10000 + rng.randrange(89999)}"
        if code not in used:
            used.add(code)
            break
    return code, (f"[RECORD {name}] The verified calibration code for {rng.choice(TOPICS)} "
                  f"in {rng.choice(CITIES)} is {code}.\n")


def make_numeric_fact(rng, name):
    value = round(rng.uniform(10, 999), 2)
    metric, unit = rng.choice(METRICS), rng.choice(UNITS)
    return value, (f"[RECORD {name}] The measured {metric} for {rng.choice(CITIES)} "
                   f"is {value} {unit}.\n")


def make_filler(rng, n):
    return [f"Entry #{i} ({1950 + rng.randrange(76)}, {rng.choice(CITIES)}): field unit "
            f"{1000 + rng.randrange(8999)} recorded in {rng.choice(TOPICS)} at "
            f"{rng.uniform(10, 99.99):.2f} units with nominal variance.\n" for i in range(n)]


class FactBuilder:
    """Builds documents of a target token length with facts at given depths."""

    def __init__(self, url, system, seed=20261211):
        self.url, self.system = url, system
        self.rng = random.Random(seed)
        self.lines = make_filler(self.rng, 24000)
        self.cursor = 0
        self.used_codes = set()
        self.base = count_tokens(url, system, "")
        probe = "".join(self.lines[:600])
        self.tok_per_line = max(1.0, (count_tokens(url, system, probe) - self.base) / 600.0)
        self.fact_cost = count_tokens(url, system,
            "[RECORD ALPHA] The verified calibration code for optics in Genoa is COBALT-12345.\n") - self.base

    def build(self, target, depths, names):
        n_facts = len(depths)
        n = max(20, int((target - self.base - n_facts * self.fact_cost) / self.tok_per_line))
        chunk = [self.lines[(self.cursor + i) % len(self.lines)] for i in range(n)]
        self.cursor = (self.cursor + n) % len(self.lines)
        facts = []
        for i, nm in enumerate(names):
            if i % 2 == 0:
                code, text = make_string_fact(self.rng, nm, self.used_codes)
                facts.append({"name": nm, "kind": "string", "expected": code, "text": text})
            else:
                value, text = make_numeric_fact(self.rng, nm)
                facts.append({"name": nm, "kind": "numeric", "expected": value, "text": text})
        parts, prev = [], 0
        for f, frac in zip(facts, depths):
            cut = max(prev, min(n, int(n * frac)))
            parts.append("".join(chunk[prev:cut]))
            parts.append(f["text"])
            prev = cut
        parts.append("".join(chunk[prev:]))
        return "".join(parts), facts


# --------------------------------------------------------------------------- scoring

def normalize(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.\-]+", " ", s.lower())).strip()


def extract_number(s):
    m = re.search(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return float(m.group()) if m else None


def fact_line(answer, name):
    """The answer line that mentions this fact's name, or the whole answer."""
    for line in answer.splitlines():
        if name.lower() in line.lower():
            return line
    return answer


def score_fact(fact, answer):
    """EM for string facts, digit-EM for numeric facts. Returns (hit, detail).

    Scoring is scoped to the answer line that names the fact, so a numeric fact
    is not matched against a number that belongs to a different fact's line.
    """
    line = fact_line(answer, fact["name"])
    if fact["kind"] == "string":
        hit = normalize(fact["expected"]) in normalize(line)
        return hit, ("EM" if hit else "miss")
    num = extract_number(line)
    if num is None:
        return False, "no number"
    tol = max(0.01, abs(fact["expected"]) * 0.005)
    hit = abs(num - fact["expected"]) <= tol
    return hit, (f"digit-EM {num}~{fact['expected']}" if hit else f"got {num}, want {fact['expected']}")


# --------------------------------------------------------------------------- sweep

def eval_config(url, builder, target, depths, names, samples):
    rows = []
    for i in range(samples):
        doc, facts = builder.build(target, depths, names)
        reply = chat(url, [{"role": "system", "content": SYSTEM_RECALL},
                           {"role": "user", "content": doc + QUESTION}], max_tokens=200)
        hits, details = 0, []
        for f in facts:
            hit, detail = score_fact(f, reply["content"])
            hits += int(hit)
            details.append({"name": f["name"], "kind": f["kind"], "hit": hit, "detail": detail})
        rows.append({"sample": i, "prompt_tokens": reply["usage"]["prompt_tokens"],
                     "facts": len(facts), "hits": hits,
                     "recall_rate": round(hits / max(1, len(facts)), 3),
                     "tool_call": reply["finish"] == "tool_calls",
                     "details": details, "answer_head": reply["content"][:160]})
    total_facts = sum(r["facts"] for r in rows)
    total_hits = sum(r["hits"] for r in rows)
    return {"target_tokens": target, "depths": depths, "samples": samples,
            "facts": total_facts, "hits": total_hits,
            "recall_rate": round(total_hits / max(1, total_facts), 3),
            "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows) / len(rows), 1),
            "tool_call_replies": sum(r["tool_call"] for r in rows), "rows": rows}


def recommend(results):
    """Best config = highest recall rate, tie-break on shorter document (efficiency)."""
    ranked = sorted(results, key=lambda r: (-r["recall_rate"], r["target_tokens"]))
    best = ranked[0]
    return {"best_target_tokens": best["target_tokens"], "best_recall_rate": best["recall_rate"],
            "ranking": [{"target_tokens": r["target_tokens"], "recall_rate": r["recall_rate"],
                         "mean_prompt_tokens": r["mean_prompt_tokens"]} for r in ranked]}


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--label", default="server")
    ap.add_argument("--out", default="", help="write the full result as JSON to this path")
    ap.add_argument("--lengths", default="8192,16384,32768,65536",
                    help="comma-separated injection lengths (tokens) to sweep")
    ap.add_argument("--depths", default="0.15,0.50,0.85",
                    help="comma-separated fact-depth fractions (one fact per depth)")
    ap.add_argument("--samples", type=int, default=4, help="conversations per length")
    args = ap.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    depths = [float(x) for x in args.depths.split(",") if x.strip()]
    names = [f"ITEM{chr(65 + i)}" for i in range(len(depths))]

    try:
        st, health = get(args.url, "/health")
        if st != 200:
            print(f"server unreachable: /health HTTP {st}")
            return 2
    except Exception as e:
        print(f"server unreachable: {e}")
        return 2

    print(f"label={args.label}  photon={health.get('photon_enabled')}  "
          f"dfly2={health.get('dfly2_enabled')}  threshold={health.get('photon_threshold')}")
    if not health.get("photon_enabled"):
        print("note: PHOTON is OFF on this server; results are a no-compression baseline. "
              "Start with --photon <adapter.hfp> for a real adapter eval.")

    builder = FactBuilder(args.url, SYSTEM_RECALL)
    results = []
    for target in lengths:
        print(f"\n[injection length ~{target} tokens] depths={depths}")
        rec = eval_config(args.url, builder, target, depths, names, args.samples)
        results.append(rec)
        print(f"    recall {rec['hits']}/{rec['facts']} ({rec['recall_rate']:.0%})  "
              f"mean prompt {rec['mean_prompt_tokens']} tok  tool-call replies {rec['tool_call_replies']}/{rec['samples']}")
        for r in rec["rows"]:
            misses = [d["name"] for d in r["details"] if not d["hit"]]
            print(f"      sample {r['sample']}: {r['hits']}/{r['facts']} facts"
                  + (f"  misses: {', '.join(misses)}" if misses else "  all recalled"))

    recipe = recommend(results)
    print("\n==== recipe ====")
    for row in recipe["ranking"]:
        print(f"  ~{row['target_tokens']:>6} tok -> recall {row['recall_rate']:.0%}  "
              f"(mean prompt {row['mean_prompt_tokens']} tok)")
    print(f"recommend: injection length ~{recipe['best_target_tokens']} tokens "
          f"(recall {recipe['best_recall_rate']:.0%})")

    out = {"label": args.label, "url": args.url, "health": health,
           "depths": depths, "results": results, "recipe": recipe}
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
        print(f"full results: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
