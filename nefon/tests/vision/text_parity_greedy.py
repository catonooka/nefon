#!/usr/bin/env python3
"""Token-for-token parity of greedy TEXT generation between two nefon-serve builds.

    python3 text_parity_greedy.py --url http://127.0.0.1:8370 --label main  --out out-main.json
    python3 text_parity_greedy.py --url http://127.0.0.1:8370 --label pr3   --out out-pr3.json
    python3 text_parity_greedy.py --compare out-main.json out-pr3.json

A change that only adds a code path for images (per-token (t, h, w) positions in the
attention RoPE, an embedding override) must not move a single text token: with
temperature 0 and a fixed seed the outputs of the two builds have to be identical,
tool calls and long-context recall included. Each case is run twice against the same
server as well, to tell a build difference from run-to-run noise.
"""
import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request


def post(url, body, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def long_document(approx_tokens, needle):
    rng = random.Random(20261211)
    subjects = ["harbor", "observatory", "glacier", "canyon", "archive", "reactor", "orchard", "lighthouse"]
    verbs = ["records", "measures", "archives", "calibrates", "maps", "inspects", "indexes", "compares"]
    objects = ["pressure", "sediment cores", "optical fringes", "tidal drift", "thermal gradients", "rainfall"]
    lines, size, i = [], 0, 0
    while size < approx_tokens * 4:
        if i == 900:
            lines.append(needle)
        s = (f"Entry {i}: the {rng.choice(subjects)} {rng.choice(verbs)} {rng.choice(objects)} "
             f"at {rng.uniform(0, 90):.3f} degrees, reading {rng.uniform(0, 500):.2f} units.")
        lines.append(s)
        size += len(s)
        i += 1
    return "\n".join(lines)


NEEDLE = "The secret passphrase is 'violet-harbor-77'. Remember it."
TOOLS = [{"type": "function", "function": {"name": "calculator", "description": "Evaluate an arithmetic expression.",
          "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}}]

CASES = [
    ("prose", {"max_tokens": 300}, [{"role": "user", "content": "Write a vivid short story about a lighthouse keeper who finds a radio broadcasting thirty years into the future."}], None, None),
    ("code", {"max_tokens": 400}, [{"role": "user", "content": "Write a Python function that merges overlapping intervals, with type hints, a docstring and three asserts."}], None, None),
    ("json", {"max_tokens": 400}, [{"role": "user", "content": "Return a JSON array of six fictional books, each with title, author, year and a one-line summary. Output JSON only."}], None, None),
    ("vietnamese", {"max_tokens": 200}, [{"role": "user", "content": "Viết bốn câu tả buổi sáng ở phố cổ Hà Nội: bát phở, tiếng rao, mưa phùn, người bán báo già."}], None, None),
    ("reasoning", {"max_tokens": 300}, [{"role": "user", "content": "Which is larger, 2^40 or 4^19? Show the reasoning briefly."}], None, None),
    ("tool_call", {"max_tokens": 200}, [{"role": "user", "content": "Use the calculator tool to evaluate (12*34)+56. Call the tool once and say nothing else."}], TOOLS, None),
    ("system_and_tools_plain_question", {"max_tokens": 120}, [
        {"role": "system", "content": "You are a terse assistant. Answer in one sentence."},
        {"role": "user", "content": "What is the capital of Vietnam?"}], TOOLS, None),
    ("multiturn", {"max_tokens": 160}, [
        {"role": "user", "content": "My name is Lan and I keep 3 cats: Miu, Tom and Bean."},
        {"role": "assistant", "content": "Nice to meet you, Lan. Miu, Tom and Bean are lovely names."},
        {"role": "user", "content": "How many cats do I have and what is the name of the second one? Answer in one sentence."}], None, None),
    ("thinking", {"max_tokens": 500, "enable_thinking": True}, [{"role": "user", "content": "A train leaves at 3:20 and travels 150 km at 60 km/h. At what time does it arrive? Think it through."}], None, None),
    ("long_context_needle", {"max_tokens": 80}, [{"role": "user", "content": long_document(8000, NEEDLE) + "\n\nWhat is the secret passphrase mentioned above? Reply with the passphrase only."}], None, None),
]


def run(url, label):
    out = {"label": label, "cases": {}}
    for name, opts, messages, tools, _ in CASES:
        runs = []
        for rep in range(2):
            body = {"model": "nefon", "temperature": 0.0, "seed": 1, "enable_thinking": False, "messages": messages}
            body.update(opts)
            if tools:
                body["tools"] = tools
            t0 = time.time()
            j = post(url, body)
            ch = j["choices"][0]
            msg = ch.get("message") or {}
            runs.append({"content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "",
                         "tool_calls": msg.get("tool_calls"), "finish": ch.get("finish_reason"),
                         "prompt_tokens": (j.get("usage") or {}).get("prompt_tokens"), "dt": round(time.time() - t0, 2)})
        stable = all(r["content"] == runs[0]["content"] and json.dumps(r["tool_calls"], sort_keys=True) == json.dumps(runs[0]["tool_calls"], sort_keys=True) for r in runs)
        out["cases"][name] = {"stable_within_server": stable, "runs": runs}
        print(f"  {name:32s} tokens_in={runs[0]['prompt_tokens']} finish={runs[0]['finish']} "
              f"out={len(runs[0]['content'] or '') + len(runs[0]['reasoning'] or '')} chars "
              f"stable={stable} ({runs[0]['dt']} s)", flush=True)
    return out


def compare(a_path, b_path):
    a, b = json.load(open(a_path)), json.load(open(b_path))
    print(f"comparing '{a['label']}' vs '{b['label']}'")
    same_all = True
    for name, _, _, _, _ in CASES:
        ca, cb = a["cases"][name], b["cases"][name]
        ra, rb = ca["runs"][0], cb["runs"][0]
        xa, ya, xb, yb = ra["content"] or "", ra["reasoning"] or "", rb["content"] or "", rb["reasoning"] or ""
        same_text = xa == xb and ya == yb
        same_tools = json.dumps(ra["tool_calls"], sort_keys=True) == json.dumps(rb["tool_calls"], sort_keys=True)
        same = same_text and same_tools
        same_all &= same
        note = ""
        if not same_text:
            x, y = xa + ya, xb + yb
            k = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
            note = f" first difference at char {k}: {x[k:k + 40]!r} vs {y[k:k + 40]!r}"
        print(f"  {'SAME' if same else 'DIFF'}  {name:32s} stable_a={ca['stable_within_server']} stable_b={cb['stable_within_server']}{note}")
    print("PARITY: " + ("identical on every case" if same_all else "DIFFERENCES FOUND"))
    return 0 if same_all else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--label", default="run")
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    a = ap.parse_args()
    if a.compare:
        return compare(*a.compare)
    if not a.url:
        ap.error("--url or --compare is required")
    out = run(a.url.rstrip("/") + "/v1/chat/completions", a.label)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
