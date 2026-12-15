#!/usr/bin/env python3
# Multi-turn TTFT: one long prompt (~10K/48K/100K tokens), then 3 short follow-up questions on the same conversation.
# Usage: warm_turns.py
import os, json, sys, time, subprocess
sys.argv = ["x", "warm"]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_nefon.py")).read().split("res = {")[0]
exec(src)
def log(): return lastlog()
for n in (12000, 60000, 120000):
    off = {12000: 2_000_000, 60000: 2_100_000, 120000: 2_400_000}[n]
    ctx = f"[warm-{n}-{time.time()}]\n" + corpus[off:off + int(n * 3.3)]
    msgs = [{"role": "user", "content": ctx + "\n\nWhat kinds of documents are above? One sentence."}]
    r1 = ask(msgs, 60); print(f"{n} cold : in={r1['in']} ttft={r1['ttft']}s | {log()}", flush=True)
    msgs += [{"role": "assistant", "content": r1["text"]}]
    for i, q in enumerate(["Name one license mentioned above.", "Name one Python module that appears above.", "Summarize the first document in 2 sentences."]):
        msgs.append({"role": "user", "content": q})
        r = ask(msgs, 60)
        print(f"{n} turn{i+2}: in={r['in']} ttft={r['ttft']}s eff={round(r['in']/r['ttft'])} t/s | {log()}", flush=True)
        msgs.append({"role": "assistant", "content": r["text"]})
