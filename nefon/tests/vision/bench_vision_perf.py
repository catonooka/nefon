#!/usr/bin/env python3
"""Prefill / decode / vision latency of one running nefon-serve.

    python3 bench_vision_perf.py --url http://127.0.0.1:8370 --label pr3 --out bench_pr3.json

Sections
  text    cold prefill at ~2K / ~16K / ~60K prompt tokens and decode speed on each of them.
          Numbers come from the server's own `timings` object; every case is the median of
          --repeats runs, and each run carries a unique salt so the prefix cache cannot
          serve the prompt (the cached-token count is reported alongside).
  visual  one image per pixel size (256^2 .. 1600x900) and three clips: pad count, visual_ms
          (decode + vision tower), prefill, decode speed, end-to-end latency, and the streamed
          time to first token. Skipped automatically on a server without the vision tower.
  after   decode speed of the same prompt with and without an image.

A server built before the vision work answers the text section only, which is what a
before/after comparison needs: same GPU, same model, same launch flags, same prompts.
"""
import argparse
import base64
import io
import json
import os
import random
import statistics
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image, ImageDraw  # noqa: E402

SIZES = [(256, 256), (448, 448), (640, 640), (768, 768), (1024, 576), (1280, 768), (1600, 900)]
VIDEO_CASES = [("clip_1s", "v_green1"), ("clip_4s", "v_switch"), ("clip_30s", "v_green30")]


def post(url, body, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read()), time.time() - t0
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), time.time() - t0


def stream_ttft(url, body, timeout=1800):
    """Time to the first content delta of an SSE chat completion, plus the final usage."""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    ttft, usage = None, None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            ev = json.loads(payload)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                if (ch.get("delta") or {}).get("content") and ttft is None:
                    ttft = time.time() - t0
    return ttft, usage, time.time() - t0


def long_document(approx_tokens, salt):
    rng = random.Random(20261209)
    subjects = ["harbor", "observatory", "glacier", "canyon", "archive", "reactor", "orchard", "lighthouse"]
    verbs = ["records", "measures", "archives", "calibrates", "maps", "inspects", "indexes", "compares"]
    objects = ["pressure", "sediment cores", "optical fringes", "tidal drift", "thermal gradients", "rainfall", "star positions"]
    lines = [f"Report {salt}: the following entries are sensor readings."]
    size, i = 0, 0
    while size < approx_tokens * 4:
        s = (f"Entry {i}: the {rng.choice(subjects)} {rng.choice(verbs)} {rng.choice(objects)} "
             f"at {rng.uniform(0, 90):.3f} degrees, reading {rng.uniform(0, 500):.2f} units.")
        lines.append(s)
        size += len(s)
        i += 1
    return "\n".join(lines)


def chat_body(content, max_tokens, salt="0"):
    return {"model": "nefon", "temperature": 0.0, "seed": 1, "enable_thinking": False,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content}]}


def med(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return statistics.median(vals) if vals else None


def smart_resize_tokens(h, w, min_pixels=65536, max_pixels=589824, factor=32):
    """Pad count after the checkpoint's smart_resize (see the server's --vision-max-pixels)."""
    def rnd(x):  # round half to even, like Python's round()
        f = float(x)
        return int(f + 0.5) if (f - int(f)) > 0.5 or ((f - int(f)) == 0.5 and int(f) % 2 == 1) else int(f)
    hb, wb = rnd(h / factor) * factor, rnd(w / factor) * factor
    if hb * wb > max_pixels:
        import math
        beta = math.sqrt(h * w / max_pixels)
        hb, wb = max(factor, int(h / beta / factor) * factor), max(factor, int(w / beta / factor) * factor)
    elif hb * wb < min_pixels:
        import math
        beta = math.sqrt(min_pixels / (h * w))
        hb, wb = math.ceil(h * beta / factor) * factor, math.ceil(w * beta / factor) * factor
    return (hb // factor) * (wb // factor) // 4, (wb, hb)


def solid_png_b64(w, h):
    im = Image.new("RGB", (w, h), (30, 110, 210))
    side = max(24, min(w, h) // 6)
    x0, y0 = (w - side) // 2, (h - side) // 2
    ImageDraw.Draw(im).rectangle((x0, y0, x0 + side, y0 + side), fill=(220, 20, 20))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode(), len(buf.getvalue())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8370")
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", default=None)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--skip-visual", action="store_true")
    ap.add_argument("--skip-long", action="store_true", help="skip the ~60K-token prefill case")
    a = ap.parse_args()
    url = a.url.rstrip("/") + "/v1/chat/completions"
    report = {"label": a.label, "url": a.url, "text": {}, "visual": {}, "after": {}}
    try:
        with urllib.request.urlopen(a.url.rstrip("/") + "/health", timeout=10) as r:
            report["health"] = {k: v for k, v in json.loads(r.read()).items()
                                if k in ("version", "vision_enabled", "vision_max_pixels", "vision_video_side",
                                         "prefill_chunk", "photon_dsa_enabled", "dfly2_enabled", "context_length")}
    except Exception as e:  # noqa: BLE001
        report["health"] = {"error": str(e)}
    h = report["health"]
    print(f"== {a.label}: {json.dumps(h)}")

    # ---- text: cold prefill + decode ------------------------------------------------
    text_cases = [("text_2k", 2048, 256), ("text_16k", 16384, 128)]
    if not a.skip_long:
        text_cases.append(("text_60k", 60000, 64))
    for name, ntok, max_tokens in text_cases:
        rows = []
        for i in range(a.repeats):
            salt = f"{a.label}-{name}-{i}-{time.time_ns()}"
            doc = long_document(ntok, salt) + "\n\nIn one short sentence, what do these entries describe?"
            code, j, dt = post(url, chat_body(doc, max_tokens, salt))
            t = j.get("timings") or {}
            u = j.get("usage") or {}
            rows.append({"http": code, "prompt_tokens": u.get("prompt_tokens"), "cached": t.get("prefix_cached_tokens"),
                         "prompt_ms": t.get("prompt_ms"), "prefill_tps": t.get("prompt_per_second"),
                         "dec_tps": t.get("predicted_per_second"), "dec_ms": t.get("predicted_ms"),
                         "out_tokens": u.get("completion_tokens"), "wall": dt})
        m = {k: med(rows, k) for k in ("prompt_tokens", "cached", "prompt_ms", "prefill_tps", "dec_tps", "dec_ms", "out_tokens", "wall")}
        m["runs"] = rows
        report["text"][name] = m
        print(f"  {name:9s} in={m['prompt_tokens']:.0f} cached={m['cached']:.0f} | prefill {m['prompt_ms']:.0f} ms "
              f"= {m['prefill_tps']:.0f} tok/s | decode {m['dec_tps']:.1f} tok/s over {m['out_tokens']:.0f} tok "
              f"| wall {m['wall']:.2f} s", flush=True)

    if a.skip_visual or not h.get("vision_enabled"):
        print("  visual: skipped (no vision tower on this server)" if not h.get("vision_enabled") else "  visual: skipped")
    else:
        # ---- visual: one image per pixel size -----------------------------------------
        budget = int(h.get("vision_max_pixels") or 589824)
        for (w, hgt) in SIZES:
            b64, nbytes = solid_png_b64(w, hgt)
            pads, (rw, rh) = smart_resize_tokens(hgt, w, max_pixels=budget)
            rows = []
            for i in range(a.repeats):
                content = [{"type": "text", "text": f"Run {i}: What shapes and colors do you see? One short sentence."},
                           {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]
                code, j, dt = post(url, chat_body(content, 48, f"img{i}"))
                t = j.get("timings") or {}
                u = j.get("usage") or {}
                rows.append({"http": code, "prompt_tokens": u.get("prompt_tokens"), "visual_ms": t.get("visual_ms"),
                             "prompt_ms": t.get("prompt_ms"), "prefill_tps": t.get("prompt_per_second"),
                             "dec_tps": t.get("predicted_per_second"), "wall": dt})
            m = {k: med(rows, k) for k in ("prompt_tokens", "visual_ms", "prompt_ms", "prefill_tps", "dec_tps", "wall")}
            ttft, _, _ = stream_ttft(url, chat_body(content, 48, "ttft"))
            m["ttft_s"] = ttft
            m["resized"] = [rw, rh]
            m["png_bytes"] = nbytes
            m["runs"] = rows
            report["visual"][f"image_{w}x{hgt}"] = m
            print(f"  {w}x{hgt:<5d} -> {rw}x{rh:<5d} {m['prompt_tokens']:.0f} tok | visual {m['visual_ms']:.0f} ms "
                  f"| prefill {m['prompt_ms']:.0f} ms = {m['prefill_tps']:.0f} tok/s | decode {m['dec_tps']:.1f} tok/s "
                  f"| TTFT {ttft:.2f} s | wall {m['wall']:.2f} s", flush=True)
        import test_vision_e2e as suite  # media generators live with the test suite
        media = suite.make_media(os.path.join(os.path.dirname(os.path.abspath(__file__)), "media"))
        for name, key in VIDEO_CASES:
            url_data = suite.data_url(media[key])
            rows = []
            for i in range(a.repeats):
                content = [{"type": "text", "text": f"Run {i}: What is the main color of this video? One word."},
                           {"type": "video_url", "video_url": {"url": url_data}}]
                code, j, dt = post(url, chat_body(content, 32, f"vid{i}"))
                t = j.get("timings") or {}
                u = j.get("usage") or {}
                rows.append({"http": code, "prompt_tokens": u.get("prompt_tokens"), "visual_ms": t.get("visual_ms"),
                             "prompt_ms": t.get("prompt_ms"), "prefill_tps": t.get("prompt_per_second"),
                             "dec_tps": t.get("predicted_per_second"), "wall": dt})
            m = {k: med(rows, k) for k in ("prompt_tokens", "visual_ms", "prompt_ms", "prefill_tps", "dec_tps", "wall")}
            m["runs"] = rows
            report["visual"][f"video_{name}"] = m
            print(f"  {name:9s} {m['prompt_tokens']:.0f} tok | visual {m['visual_ms']:.0f} ms | prefill {m['prompt_ms']:.0f} ms "
                  f"= {m['prefill_tps']:.0f} tok/s | decode {m['dec_tps']:.1f} tok/s | wall {m['wall']:.2f} s", flush=True)

        # ---- decode speed with and without an image in the same prompt ---------------
        doc = long_document(2048, f"{a.label}-after-{time.time_ns()}") + "\n\nSummarize the entries in two sentences."
        _, j0, _ = post(url, chat_body(doc, 256, "after0"))
        b64, _ = solid_png_b64(448, 448)
        content = [{"type": "text", "text": doc + "\n\nSummarize the entries in two sentences."},
                   {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]
        _, j1, _ = post(url, chat_body(content, 256, "after1"))
        t0 = (j0.get("timings") or {}).get("predicted_per_second")
        t1 = (j1.get("timings") or {}).get("predicted_per_second")
        report["after"] = {"decode_tps_text_only": t0, "decode_tps_with_image": t1,
                           "ratio": (t1 / t0) if t0 and t1 else None}
        print(f"  decode on a ~2K prompt: text only {t0:.1f} tok/s, with a 448x448 image {t1:.1f} tok/s "
              f"(x{report['after']['ratio']:.3f})", flush=True)

    if a.out:
        with open(a.out, "w") as f:
            json.dump(report, f, indent=1)
        print(f"report: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
