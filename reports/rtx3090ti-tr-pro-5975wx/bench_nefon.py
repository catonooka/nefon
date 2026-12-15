#!/usr/bin/env python3
# Benchmark a running nefon-serve: cold prefill vs context length, and decode speed on code vs prose.
# Usage: bench_nefon.py <label> [--prefill] [--decode] [--nothink]   -> results/<label>.json
# Env: NEFON_URL (default http://127.0.0.1:8902), NEFON_LOG (server log to copy the [Req] line from, optional)
import json, os, sys, time, glob, random, urllib.request, subprocess
URL = os.environ.get("NEFON_URL", "http://127.0.0.1:8902") + "/v1/chat/completions"
LABEL = sys.argv[1]
def ask(msgs, max_tokens, thinking=False):
    body = json.dumps({"model": "qwen4-35b-a3b-heretic-exl3-4bpw", "max_tokens": max_tokens, "stream": True,
        "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": thinking},
        "messages": msgs}).encode()
    req = urllib.request.Request(URL, body, {"content-type": "application/json"})
    t0 = time.time(); first = None; usage = None; out = []
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            d = json.loads(line[5:])
            if d.get("usage"): usage = d["usage"]
            for c in d.get("choices", []):
                dl = c.get("delta", {})
                piece = dl.get("content") or dl.get("reasoning_content")
                if piece:
                    if first is None: first = time.time()
                    out.append(piece)
    end = time.time()
    return {"in": usage["prompt_tokens"], "out": usage["completion_tokens"], "ttft": round(first - t0, 2),
            "decode": round((usage["completion_tokens"] - 1) / (end - first), 1),
            "prefill": round(usage["prompt_tokens"] / (first - t0)), "text": "".join(out)}
def lastlog():
    log = os.environ.get("NEFON_LOG")
    if not log: return ""
    return subprocess.run(f"grep '\\[Req' {log} | grep -v visual | tail -1", shell=True, capture_output=True, text=True).stdout.strip()

# Filler corpus: Python stdlib sources + Debian copyright files (Ubuntu 24.04), shuffled with a fixed seed.
# Every prompt takes a fresh slice and starts with a unique tag, so no prefix cache hits.
random.seed(1)
files = glob.glob("/usr/lib/python3*/*.py") + glob.glob("/usr/lib/python3*/*/*.py") + glob.glob("/usr/share/doc/*/copyright")
random.shuffle(files)
corpus = []
for f in files:
    if sum(map(len, corpus)) > 9_000_000: break
    try:
        if os.path.getsize(f) < 400_000: corpus.append(open(f, errors="ignore").read())
    except Exception: pass
corpus = "\n\n".join(corpus)
res = {"label": LABEL, "time": time.strftime("%F %T"), "prefill": [], "decode": []}
os.makedirs("results", exist_ok=True)
out = f"results/{LABEL}.json"
save = lambda: json.dump(res, open(out, "w"), ensure_ascii=False, indent=1)
if "--prefill" in sys.argv:
    off = 0
    for n in [4000, 8000, 16000, 24000, 32000, 48000, 64000, 96000, 128000, 192000]:
        chars = int(n * 3.3)
        txt = corpus[off:off + chars]; off += chars
        if off > len(corpus) - 1_000_000: off = 0
        r = ask([{"role": "user", "content": f"[{LABEL}-{n}-{time.time()}]\n" + txt + "\n\nIn one sentence, what kinds of documents are above?"}], 40)
        r.pop("text"); r["log"] = lastlog(); res["prefill"].append(r); save()
        print(f"prefill in={r['in']:7d} ttft={r['ttft']:6.2f}s  {r['prefill']:6d} t/s | {r['log']}", flush=True)
if "--decode" in sys.argv:
    P = {
     "code_lru": "Write a complete, production-quality Python implementation of an LRU cache with TTL expiry, thread safety, and full type hints, followed by pytest unit tests covering all edge cases.",
     "code_rust": "Implement in Rust a generic binary search tree with insert, delete, in-order iterator, and height balance check. Include doc comments and a main() demo.",
     "code_refactor": "Write a TypeScript Express REST API for a todo app with CRUD endpoints, zod validation, error middleware, and an in-memory repository class. Full code only.",
     "code_cuda": "Write a CUDA C++ kernel for tiled matrix multiplication using shared memory, with host code that allocates, launches, times it with cudaEvent, and verifies against a CPU reference.",
     "prose_story": "Write a 900-word short story about a lighthouse keeper who discovers the light has been signaling to someone across the sea.",
     "prose_essay": "Write a detailed essay (about 800 words) on why mixture-of-experts architectures changed local LLM inference economics.",
     "prose_vi": "Viết một bài văn khoảng 700 chữ tiếng Việt kể về một buổi chợ quê ngày Tết.",
    }
    for think in ((False,) if "--nothink" in sys.argv else (False, True)):
        for k, p in P.items():
            r = ask([{"role": "user", "content": p}], 1500, think)
            r["log"] = lastlog(); r["k"] = k; r["think"] = think; r["text"] = r["text"][:300]
            res["decode"].append(r); save()
            print(f"{'T' if think else '-'} {k:14s} {r['decode']:6.1f} t/s  out={r['out']:5d} | {r['log']}", flush=True)
