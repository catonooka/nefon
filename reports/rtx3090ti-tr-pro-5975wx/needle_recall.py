#!/usr/bin/env python3
# Multi-needle recall: 6 codes at 10/25/40/55/70/85% depth of a ~52K/100K/137K-token prompt.
# Usage: needle_recall.py [--turn2]   (--turn2: send the context first with a neutral question, ask for the codes in turn 2)
import os, sys, random, re, time
sys.argv0 = " ".join(sys.argv); sys.argv = ["x", "needle"]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_nefon.py")).read().split("res = {")[0])
random.seed(7)
for n, off in ((60000, 3_000_000), (120000, 3_300_000), (170000, 3_800_000)):
    txt = corpus[off:off + int(n * 3.3)]
    keys = {}
    pos = [0.1, 0.25, 0.4, 0.55, 0.7, 0.85]
    parts = []; last = 0
    for i, p in enumerate(pos):
        cut = txt.find("\n", int(len(txt) * p))
        code = str(random.randint(100000, 999999)); name = ["ALPHA","BRAVO","CHARLIE","DELTA","ECHO","FOXTROT"][i]
        keys[name] = code
        parts.append(txt[last:cut]); parts.append(f"\nIMPORTANT NOTE: the secret code for project {name} is {code}.\n"); last = cut
    parts.append(txt[last:])
    q = "\n\nList the secret code for each project (ALPHA, BRAVO, CHARLIE, DELTA, ECHO, FOXTROT) mentioned in the text above. Answer as NAME: CODE lines only."
    if "--turn2" in sys.argv0:
        m=[{"role": "user", "content": f"[needle-{n}-{time.time()}]\n" + "".join(parts) + "\n\nWhat kinds of documents are above? One sentence."}]
        r0=ask(m,60); m+=[{"role":"assistant","content":r0["text"]},{"role":"user","content":q.strip()}]
        r=ask(m,120)
    else:
        r = ask([{"role": "user", "content": f"[needle-{n}-{time.time()}]\n" + "".join(parts) + q}], 120)
    hit = sum(1 for k, v in keys.items() if re.search(k + r"\W+" + v, r["text"]))
    print(f"{r['in']} tok ttft={r['ttft']}s  {hit}/6 | {r['text'].strip()[:200]!r}", flush=True)
