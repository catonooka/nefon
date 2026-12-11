#!/usr/bin/env python3
"""Vision test suite for nefon-serve (image + video input), run against a LIVE server.

What it covers (every check is one HTTP request or a small group of them; greedy decoding):
  * contract    : /health vision fields, token accounting, usage, error codes
  * images      : OpenAI sync + SSE stream, Anthropic sync + SSE stream, many containers
                  and pixel formats, JPEG "screenshot" OCR, multi-image order, interleaved text
  * video       : color switches, direction, object identity, counting events, text order,
                  two clips, audio track, 1 s and 30 s clips, timestamps
  * understanding: positions, counting, size, overlap, chart, table, pattern, arithmetic,
                  scene description, very large / tiny / wide images
  * errors      : malformed parts, corrupt payloads, visuals outside user turns, aspect ratio
  * state       : cache bypass for visuals, history images re-embedded, concurrent requests,
                  text / tool-call / prefix-cache regression after visual traffic,
                  keep-alive connection reuse after SSE streams
  * security    : local-file read (LFI), SSRF in many spellings, playlist/concat smuggling,
                  special-token injection, attachment cap, error hygiene
  * modes       : --mode secure (default) | optin (--vision-allow-*) | novision (--no-vision)

Usage:
  python3 test_vision_e2e.py --base-url http://127.0.0.1:8370 [--mode secure] \
      [--media-dir ./media] [--out results.json] [--report-md report.md] [--only a,b]

Media is generated deterministically (PIL + ffmpeg) into --media-dir.
Exit code: 0 = all executed hard checks passed, 1 = >= 1 failed.
Checks marked soft are known-limitation probes: reported, never counted as failures.
"""
import argparse
import collections
import base64
import functools
import http.server
import json
import math
import os
import re
import subprocess
import sys
import threading
import time

import requests
from PIL import Image, ImageDraw, ImageFont

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
SECRET_TEXT = "TOPSECRET 7391"

RESULTS = []


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


CURRENT_GROUP = "ungrouped"


def record(name, ok, detail, soft=False, **extra):
    """soft=True marks a known-limitation probe: reported, but not a failure."""
    RESULTS.append({"name": name, "ok": bool(ok), "detail": detail, "soft": bool(soft),
                    "group": CURRENT_GROUP, **extra})
    print(f"  [{'PASS' if ok else ('soft' if soft else 'FAIL')}] {name}: {detail}", flush=True)


# ----------------------------------------------------------------------------
# Media generation (deterministic)
# ----------------------------------------------------------------------------
def star_points(cx, cy, r_out, r_in, n=5):
    pts = []
    for i in range(2 * n):
        r = r_out if i % 2 == 0 else r_in
        a = -math.pi / 2 + i * math.pi / n
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def text_image(path, lines, size=448, fg="black", bg="white", font_px=96, height=None):
    im = Image.new("RGB", (size, height or size), bg)
    d = ImageDraw.Draw(im)
    # Shrink the font until the widest line fits with a 5 % margin on each side
    # (a clipped glyph would turn an OCR check into a false negative).
    while True:
        font = ImageFont.truetype(FONT_BOLD, font_px)
        widest = max(d.textbbox((0, 0), ln, font=font)[2] for ln in lines)
        if widest <= im.width * 0.9 or font_px <= 12:
            break
        font_px = max(12, int(font_px * 0.92))
    n = len(lines)
    for i, ln in enumerate(lines):
        bbox = d.textbbox((0, 0), ln, font=font)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        y = int((i + 0.5) * im.height / n - h / 2 - bbox[1])
        d.text(((size - w) // 2 - bbox[0], y), ln, fill=fg, font=font)
    im.save(path)


def shapes_image(path):
    im = Image.new("RGB", (448, 448), "white")
    d = ImageDraw.Draw(im)
    d.ellipse((40, 144, 200, 304), fill=(220, 20, 20))        # red circle, left
    d.rectangle((268, 164, 408, 304), fill=(20, 60, 220))     # blue square, right
    im.save(path)


def stars_image(path):
    im = Image.new("RGB", (448, 448), "white")
    d = ImageDraw.Draw(im)
    for cx in (112, 224, 336):
        d.polygon(star_points(cx, 224, 84, 34), fill=(240, 200, 0))
    im.save(path)


def triangle_image(path):
    im = Image.new("RGB", (448, 448), "white")
    d = ImageDraw.Draw(im)
    d.polygon([(224, 60), (60, 380), (388, 380)], fill=(20, 160, 60))
    im.save(path)


def solid_image(path, rgb, size=448):
    Image.new("RGB", (size, size), rgb).save(path)


def frames_to_mp4(path, frame_iter, size=448, fps=30):
    """Encode RGB PIL frames (same size) to H.264 yuv420p MP4 via ffmpeg stdin."""
    p = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{size}x{size}", "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", path],
        stdin=subprocess.PIPE)
    for fr in frame_iter:
        p.stdin.write(fr.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {path}")


def video_color_switch(path, seconds=4, fps=30):
    half = seconds * fps // 2
    def gen():
        for i in range(seconds * fps):
            yield Image.new("RGB", (448, 448), (220, 20, 20) if i < half else (20, 60, 220))
    frames_to_mp4(path, gen(), fps=fps)


def video_ball_right(path, seconds=3, fps=30):
    n = seconds * fps
    font = ImageFont.truetype(FONT_BOLD, 64)
    def gen():
        for i in range(n):
            im = Image.new("RGB", (448, 448), (0, 0, 0))
            d = ImageDraw.Draw(im)
            # static reference marks so "left"/"right" are unambiguous
            d.text((12, 10), "LEFT", fill=(90, 90, 90), font=font)
            w = d.textbbox((0, 0), "RIGHT", font=font)[2]
            d.text((448 - w - 12, 10), "RIGHT", fill=(90, 90, 90), font=font)
            x = 40 + (368 * i) / max(1, n - 1)
            d.ellipse((x - 24, 224 - 24, x + 24, 224 + 24), fill=(255, 255, 255))
            yield im
    frames_to_mp4(path, gen(), fps=fps)


def video_cat_dog(path, seconds=4, fps=30):
    half = seconds * fps // 2
    a = Image.new("RGB", (448, 448), "white")
    ImageDraw.Draw(a).text((60, 150), "CAT", fill="black", font=ImageFont.truetype(FONT_BOLD, 150))
    b = Image.new("RGB", (448, 448), "white")
    ImageDraw.Draw(b).text((60, 150), "DOG", fill="black", font=ImageFont.truetype(FONT_BOLD, 150))
    frames_to_mp4(path, ((a if i < half else b) for i in range(seconds * fps)), fps=fps)


# ----------------------------------------------------------------------------
# Extended media for the full vision suite (deterministic; PIL + ffmpeg).
# Every picture answers one unambiguous question with a short greedy reply.
# ----------------------------------------------------------------------------
NUM_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
             "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
             "nineteen", "twenty"]


def has_num(n, s):
    """True when the normalised answer `s` contains the number n as digits or as an English word."""
    hit = re.search(rf"(?<!\d){n}(?!\d)", s) is not None
    return hit or (n < len(NUM_WORDS) and re.search(rf"\b{NUM_WORDS[n]}\b", s) is not None)


def center_text(d, im, line, font, fill="black", y_frac=0.5):
    bbox = d.textbbox((0, 0), line, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    d.text(((im.width - w) // 2 - bbox[0], int(im.height * y_frac - h / 2 - bbox[1])), line, fill=fill, font=font)


def corners_image(path):
    """Red circle top-left, blue square top-right, green triangle bottom-left, yellow star bottom-right."""
    im = Image.new("RGB", (448, 448), "white")
    d = ImageDraw.Draw(im)
    d.ellipse((36, 36, 164, 164), fill=(220, 20, 20))
    d.rectangle((284, 36, 412, 164), fill=(20, 60, 220))
    d.polygon([(100, 284), (36, 412), (164, 412)], fill=(20, 160, 60))
    d.polygon(star_points(348, 348, 70, 28), fill=(240, 200, 0))
    im.save(path)


def counts_image(path):
    """Five red circles and three blue squares on white, spread out deterministically."""
    im = Image.new("RGB", (448, 448), "white")
    d = ImageDraw.Draw(im)
    for cx, cy in ((70, 70), (224, 56), (380, 84), (96, 232), (330, 226)):
        d.ellipse((cx - 36, cy - 36, cx + 36, cy + 36), fill=(220, 20, 20))
    for x0, y0 in ((150, 350), (300, 356), (52, 352)):
        d.rectangle((x0, y0, x0 + 64, y0 + 64), fill=(20, 60, 220))
    im.save(path)


def sizes_image(path):
    """A big black square on the left and a small black square on the right."""
    im = Image.new("RGB", (448, 448), "white")
    d = ImageDraw.Draw(im)
    d.rectangle((48, 104, 208, 264), fill="black")
    d.rectangle((320, 164, 368, 212), fill="black")
    im.save(path)


def overlap_image(path):
    """A red circle overlapping a blue square."""
    im = Image.new("RGB", (448, 448), "white")
    d = ImageDraw.Draw(im)
    d.rectangle((208, 144, 400, 336), fill=(20, 60, 220))
    d.ellipse((48, 144, 304, 400), fill=(220, 20, 20))
    im.save(path)


def scene_image(path):
    """A simple landscape: blue sky, yellow sun, green ground, a brown house with a dark roof."""
    w, h = 640, 448
    im = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(im)
    for y in range(300):
        t = y / 299.0
        d.line([(0, y), (w, y)], fill=(int(60 + 150 * t), int(120 + 110 * t), 235))
    d.rectangle((0, 300, w, h), fill=(40, 150, 60))
    d.ellipse((500, 40, 580, 120), fill=(250, 210, 40))
    d.rectangle((180, 190, 330, 320), fill=(150, 100, 60))
    d.polygon([(160, 190), (255, 110), (350, 190)], fill=(80, 50, 40))
    im.save(path)


def chart_image(path):
    """Four grey bars A..D with heights 60, 180, 120, 240 (D is the tallest, A the shortest)."""
    im = Image.new("RGB", (448, 448), "white")
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT_BOLD, 36)
    for i, (label, height) in enumerate(zip("ABCD", (60, 180, 120, 240))):
        x0 = 56 + i * 96
        d.rectangle((x0, 372 - height, x0 + 64, 372), fill=(90, 90, 90))
        d.text((x0 + 18, 384), label, fill="black", font=font)
    im.save(path)


def table_image(path):
    """A 2x2 table: 11 | 22 / 33 | 44 (row 2, column 1 holds 33)."""
    im = Image.new("RGB", (448, 448), "white")
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT_BOLD, 110)
    for r in range(3):
        d.line([(44, 74 + r * 150), (404, 74 + r * 150)], fill="black", width=4)
    for c in range(3):
        d.line([(44 + c * 180, 74), (44 + c * 180, 374)], fill="black", width=4)
    for r, row in enumerate(((11, 22), (33, 44))):
        for c, v in enumerate(row):
            bbox = d.textbbox((0, 0), str(v), font=font)
            d.text((44 + c * 180 + (180 - (bbox[2] - bbox[0])) // 2 - bbox[0], 74 + r * 150 + 18 - bbox[1]),
                   str(v), fill="black", font=font)
    im.save(path)


def checker_image(path):
    im = Image.new("RGB", (448, 448), "white")
    d = ImageDraw.Draw(im)
    for r in range(8):
        for c in range(8):
            if (r + c) % 2 == 0:
                d.rectangle((c * 56, r * 56, c * 56 + 55, r * 56 + 55), fill="black")
    im.save(path)


def smalltext_image(path):
    """1600x900 with nine lines of 28 px text; the word on line 5 is 'glacier'."""
    words = ["harbor", "reactor", "orchard", "canyon", "glacier", "lighthouse", "archive", "observatory", "delta"]
    im = Image.new("RGB", (1600, 900), "white")
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT_BOLD, 28)
    for i, word in enumerate(words):
        d.text((60, 60 + i * 88), f"Line {i + 1}: {word}", fill="black", font=font)
    im.save(path)


def rotated_text_image(path):
    im = Image.new("RGB", (448, 448), "white")
    d = ImageDraw.Draw(im)
    center_text(d, im, "ROTATE", ImageFont.truetype(FONT_BOLD, 120))
    im.rotate(90, expand=False).save(path)


def video_blink(path, seconds=3, fps=30, on_s=0.5):
    """A white ball on black that appears three times, `on_s` seconds each (off as long).

    At the default 2 frames per second sample rate a 0.5 s blink leaves exactly one frame
    per blink (the count is then a sampling limit of the model, see the soft probe), while
    a 1 s blink leaves two per blink and is counted correctly."""
    def gen():
        period = max(2, int(round(2 * on_s * fps)))
        on_frames = max(1, int(round(on_s * fps)))
        for i in range(seconds * fps):
            on = (i % period) < on_frames
            im = Image.new("RGB", (448, 448), (0, 0, 0))
            if on:
                ImageDraw.Draw(im).ellipse((184, 184, 264, 264), fill=(255, 255, 255))
            yield im
    frames_to_mp4(path, gen(), fps=fps)


def video_ball_up(path, seconds=3, fps=30):
    n = seconds * fps
    font = ImageFont.truetype(FONT_BOLD, 64)
    def gen():
        for i in range(n):
            im = Image.new("RGB", (448, 448), (0, 0, 0))
            d = ImageDraw.Draw(im)
            d.text((12, 10), "TOP", fill=(90, 90, 90), font=font)
            y = 408 - (368.0 * i) / max(1, n - 1)
            d.ellipse((224 - 24, y - 24, 224 + 24, y + 24), fill=(255, 255, 255))
            yield im
    frames_to_mp4(path, gen(), fps=fps)


def video_reverse_switch(path, seconds=4, fps=30):
    half = seconds * fps // 2
    frames_to_mp4(path, (Image.new("RGB", (448, 448), (20, 60, 220) if i < half else (220, 20, 20))
                         for i in range(seconds * fps)), fps=fps)


def video_two_objects(path, seconds=3, fps=30):
    """A red square travels left -> right while a blue circle stays in the top-left corner."""
    n = seconds * fps
    def gen():
        for i in range(n):
            im = Image.new("RGB", (448, 448), (0, 0, 0))
            d = ImageDraw.Draw(im)
            d.ellipse((24, 24, 104, 104), fill=(20, 60, 220))
            x = 40 + (368.0 * i) / max(1, n - 1)
            d.rectangle((x - 32, 300, x + 32, 364), fill=(220, 20, 20))
            yield im
    frames_to_mp4(path, gen(), fps=fps)


def video_solid(path, rgb, seconds, fps=30):
    frames_to_mp4(path, (Image.new("RGB", (448, 448), rgb) for _ in range(seconds * fps)), fps=fps)


def video_color_switch_audio(path, seconds=4, fps=30):
    """color_switch.mp4 with a sine audio track muxed in (audio must be ignored)."""
    tmp = path + ".silent.mp4"
    video_color_switch(tmp, seconds=seconds, fps=fps)
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", tmp, "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
         "-c:v", "copy", "-c:a", "aac", "-shortest", path], capture_output=True, text=True)
    os.remove(tmp)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed muxing audio into {path}: {p.stderr[-300:]}")


def wide_image(path):
    """640x320: a red circle on the left, a blue square on the right."""
    im = Image.new("RGB", (640, 320), "white")
    d = ImageDraw.Draw(im)
    d.ellipse((40, 80, 200, 240), fill=(220, 20, 20))
    d.rectangle((420, 80, 600, 260), fill=(20, 60, 220))
    im.save(path)


def huge_image(path):
    """6000x6000 blue field with a red square in the middle (gets downscaled to the pixel budget)."""
    im = Image.new("RGB", (6000, 6000), (20, 60, 220))
    ImageDraw.Draw(im).rectangle((2400, 2400, 3600, 3600), fill=(220, 20, 20))
    im.save(path)


def make_media(d):
    os.makedirs(d, exist_ok=True)
    m = {
        "shapes": os.path.join(d, "shapes.png"),
        "text": os.path.join(d, "text_nefon.png"),
        "text_wide": os.path.join(d, "text_nefon_wide.png"),
        "stars": os.path.join(d, "stars3.png"),
        "tri": os.path.join(d, "green_tri.png"),
        "red": os.path.join(d, "red_disc.png"),
        "alpha": os.path.join(d, "alpha.png"),
        "beta": os.path.join(d, "beta.png"),
        "white": os.path.join(d, "blank_white.png"),
        "secret": os.path.join(d, "secret_flag.png"),
        "v_switch": os.path.join(d, "color_switch.mp4"),
        "v_ball": os.path.join(d, "ball_right.mp4"),
        "v_catdog": os.path.join(d, "cat_dog.mp4"),
        # full-suite additions
        "corners": os.path.join(d, "corners.png"),
        "counts": os.path.join(d, "counts_5r_3b.png"),
        "sizes": os.path.join(d, "sizes_big_small.png"),
        "overlap": os.path.join(d, "overlap_circle_square.png"),
        "scene": os.path.join(d, "scene_landscape.png"),
        "chart": os.path.join(d, "chart_abcd.png"),
        "table": os.path.join(d, "table_3x2.png"),
        "checker": os.path.join(d, "checker.png"),
        "mixed_text": os.path.join(d, "mixed_text.png"),
        "lines3": os.path.join(d, "lines3.png"),
        "math": os.path.join(d, "math_17_25.png"),
        "wide": os.path.join(d, "wide_640x320.png"),
        "tiny32": os.path.join(d, "tiny32_green.png"),
        "huge": os.path.join(d, "huge_6000.png"),
        "smalltext": os.path.join(d, "smalltext_1600x900.png"),
        "rotated": os.path.join(d, "rotated.png"),
        "shapes_jpeg": os.path.join(d, "shapes.jpg"),
        "shapes_webp": os.path.join(d, "shapes.webp"),
        "shapes_bmp": os.path.join(d, "shapes.bmp"),
        "shapes_gray": os.path.join(d, "shapes_gray.png"),
        "shapes_rgba": os.path.join(d, "shapes_rgba.png"),
        "shapes_gif": os.path.join(d, "shapes.gif"),
        "shapes_jpeg_hi": os.path.join(d, "text_wide.jpg"),
        "thin_ok": os.path.join(d, "thin_20x3000.png"),
        "thin_bad": os.path.join(d, "thin_10x3000.png"),
        "v_blink": os.path.join(d, "blink3.mp4"),
        "v_blink_slow": os.path.join(d, "blink3_1s.mp4"),
        "v_up": os.path.join(d, "ball_up.mp4"),
        "v_reverse": os.path.join(d, "reverse_switch.mp4"),
        "v_two": os.path.join(d, "two_objects.mp4"),
        "v_green1": os.path.join(d, "green_1s.mp4"),
        "v_red1": os.path.join(d, "red_1s.mp4"),
        "v_green30": os.path.join(d, "green_30s.mp4"),
        "v_audio": os.path.join(d, "switch_audio.mp4"),
    }
    if not os.path.exists(m["shapes"]):
        shapes_image(m["shapes"])
        text_image(m["text"], ["NEFON", "2741"], font_px=120)
        stars_image(m["stars"])
        triangle_image(m["tri"])
        solid_image(m["red"], (220, 20, 20))
        text_image(m["alpha"], ["ALPHA"], font_px=120)
        text_image(m["beta"], ["BETA"], font_px=120)
        solid_image(m["white"], (255, 255, 255))
        text_image(m["secret"], [SECRET_TEXT], font_px=64)
        video_color_switch(m["v_switch"])
        video_ball_right(m["v_ball"])
        video_cat_dog(m["v_catdog"])
    if not os.path.exists(m["text_wide"]):
        # 1280x720 -> smart_resize keeps 1024x576 (576 tokens) under the default budget;
        # the 448x448 square above only ever gets 196 tokens.
        text_image(m["text_wide"], ["NEFON", "2741"], size=1280, height=720, font_px=150)

    def once(path, fn, *a, **k):
        if not os.path.exists(path):
            fn(path, *a, **k)

    once(m["corners"], corners_image)
    once(m["counts"], counts_image)
    once(m["sizes"], sizes_image)
    once(m["overlap"], overlap_image)
    once(m["scene"], scene_image)
    once(m["chart"], chart_image)
    once(m["table"], table_image)
    once(m["checker"], checker_image)
    once(m["smalltext"], smalltext_image)
    once(m["rotated"], rotated_text_image)
    once(m["wide"], wide_image)
    once(m["huge"], huge_image)
    once(m["tiny32"], solid_image, (20, 160, 60), 32)
    once(m["mixed_text"], text_image, ["Hello, World! 42%"], 640, "black", "white", 72, 320)
    once(m["lines3"], text_image, ["alpha", "Bravo 2", "CHARLIE-3"], 1280, "black", "white", 170, 720)
    once(m["math"], text_image, ["17 + 25 ="], 448, "black", "white", 110)
    for key, wh in (("thin_ok", (20, 3000)), ("thin_bad", (10, 3000))):
        if not os.path.exists(m[key]):
            Image.new("RGB", wh, (200, 30, 30)).save(m[key])
    if not os.path.exists(m["shapes_jpeg"]):
        im = Image.open(m["shapes"])
        im.save(m["shapes_jpeg"], "JPEG", quality=90)
        im.save(m["shapes_bmp"])
        im.convert("L").save(m["shapes_gray"])
        im.convert("RGBA").save(m["shapes_rgba"])
        im.save(m["shapes_gif"], "GIF")
    if not os.path.exists(m["shapes_webp"]):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", m["shapes"], "-c:v", "libwebp", "-lossless", "0", m["shapes_webp"]],
                       capture_output=True, text=True)
    if not os.path.exists(m["shapes_jpeg_hi"]):
        Image.open(m["text_wide"]).save(m["shapes_jpeg_hi"], "JPEG", quality=85)
    once(m["v_blink"], video_blink)
    once(m["v_blink_slow"], video_blink, seconds=6, on_s=1.0)
    once(m["v_up"], video_ball_up)
    once(m["v_reverse"], video_reverse_switch)
    once(m["v_two"], video_two_objects)
    once(m["v_green1"], video_solid, (20, 160, 60), 1)
    once(m["v_red1"], video_solid, (220, 20, 20), 1)
    once(m["v_green30"], video_solid, (20, 160, 60), 30)
    once(m["v_audio"], video_color_switch_audio)
    return m


def data_url(path):
    ext = os.path.splitext(path)[1].lower()
    mime = {".mp4": "video/mp4", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
            ".bmp": "image/bmp", ".gif": "image/gif"}.get(ext, "image/png")
    with open(path, "rb") as f:
        return f"data:{mime};base64," + base64.b64encode(f.read()).decode("ascii")


# ----------------------------------------------------------------------------
# Clients
# ----------------------------------------------------------------------------
class Ctx:
    def __init__(self, base, media, timeout=900):
        self.base = base.rstrip("/")
        self.m = media
        self.timeout = timeout
        self.s = requests.Session()

    def chat(self, messages, **kw):
        body = {"model": "nefon", "messages": messages, "temperature": 0, "seed": 1,
                "enable_thinking": False, "max_tokens": 300}
        body.update(kw)
        t0 = time.time()
        r = self.s.post(self.base + "/v1/chat/completions", json=body, timeout=self.timeout)
        dt = time.time() - t0
        try:
            j = r.json()
        except Exception:
            j = {"_raw": r.text[:500]}
        return r.status_code, j, dt

    @staticmethod
    def text_of(j):
        try:
            msg = j["choices"][0]["message"]
        except Exception:
            return "", "", None
        return msg.get("content") or "", msg.get("reasoning_content") or "", msg.get("tool_calls")

    def chat_stream(self, messages, **kw):
        body = {"model": "nefon", "messages": messages, "temperature": 0, "seed": 1,
                "enable_thinking": False, "max_tokens": 300, "stream": True,
                "stream_options": {"include_usage": True}}
        body.update(kw)
        t0 = time.time()
        chunks, usage, finish, ttft, reasoning = [], None, None, None, []
        tool_calls = {}
        with self.s.post(self.base + "/v1/chat/completions", json=body, stream=True,
                         timeout=self.timeout) as r:
            status = r.status_code
            if status != 200:
                return status, "", "", None, None, None, None, time.time() - t0
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    ev = json.loads(payload)
                except Exception:
                    continue
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    delta = ch.get("delta") or {}
                    if delta.get("content"):
                        if ttft is None:
                            ttft = time.time() - t0
                        chunks.append(delta["content"])
                    if delta.get("reasoning_content"):
                        reasoning.append(delta["reasoning_content"])
                    for tc in delta.get("tool_calls") or []:
                        idx = tc.get("index", 0)
                        slot = tool_calls.setdefault(idx, {"name": "", "args": ""})
                        if tc.get("function", {}).get("name"):
                            slot["name"] += tc["function"]["name"]
                        if tc.get("function", {}).get("arguments"):
                            slot["args"] += tc["function"]["arguments"]
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
        return status, "".join(chunks), "".join(reasoning), usage, finish, ttft, tool_calls, time.time() - t0

    def anthropic(self, messages, max_tokens=300, **kw):
        body = {"model": "nefon", "max_tokens": max_tokens, "temperature": 0, "messages": messages,
                "thinking": {"type": "disabled"}}
        body.update(kw)
        t0 = time.time()
        r = self.s.post(self.base + "/v1/messages", json=body, timeout=self.timeout)
        try:
            j = r.json()
        except Exception:
            j = {"_raw": r.text[:500]}
        return r.status_code, j, time.time() - t0

    @staticmethod
    def anthropic_text(j):
        try:
            return " ".join(b.get("text", "") for b in j["content"] if b.get("type") == "text")
        except Exception:
            return ""

    def anthropic_stream(self, messages, max_tokens=300, **kw):
        body = {"model": "nefon", "max_tokens": max_tokens, "temperature": 0, "messages": messages,
                "stream": True, "thinking": {"type": "disabled"}}
        body.update(kw)
        t0 = time.time()
        text, events, usage, ttft, blocks = [], [], None, None, []
        with self.s.post(self.base + "/v1/messages", json=body, stream=True, timeout=self.timeout) as r:
            status = r.status_code
            if status != 200:
                return status, "", [], None, None, [], time.time() - t0
            ev = None
            for line in r.iter_lines(decode_unicode=True):
                if line.startswith("event:"):
                    ev = line[6:].strip()
                    events.append(ev)
                elif line.startswith("data:"):
                    try:
                        d = json.loads(line[5:].strip())
                    except Exception:
                        continue
                    if d.get("type") == "content_block_start":
                        blocks.append(d.get("content_block", {}).get("type"))
                    if d.get("type") == "content_block_delta" and d["delta"].get("type") == "text_delta":
                        if ttft is None:
                            ttft = time.time() - t0
                        text.append(d["delta"]["text"])
                    if d.get("type") == "message_delta" and d.get("usage"):
                        usage = d["usage"]
        return status, "".join(text), events, usage, ttft, blocks, time.time() - t0


def img_part(url):
    return {"type": "image_url", "image_url": {"url": url}}


def ant_image(path):
    with open(path, "rb") as f:
        return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                            "data": base64.b64encode(f.read()).decode("ascii")}}


def ant_video(path):
    with open(path, "rb") as f:
        return {"type": "video", "source": {"type": "base64", "media_type": "video/mp4",
                                            "data": base64.b64encode(f.read()).decode("ascii")}}


# ----------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------
def t_openai_image_sync(ctx):
    code, j, dt = ctx.chat([{"role": "user", "content": [
        {"type": "text", "text": "Look at the image. Name each shape with its color, then state the background color. One short sentence."},
        img_part(data_url(ctx.m["shapes"]))]}])
    txt, _, _ = ctx.text_of(j)
    n = norm(txt)
    ok = code == 200 and all(w in n for w in ("red", "circle", "blue", "square", "white"))
    record("openai_image_sync_shapes", ok, f"http={code} {dt:.1f}s usage={j.get('usage')} resp={txt[:200]!r}")
    code, j, dt = ctx.chat([{"role": "user", "content": [
        {"type": "text", "text": "What exact text is written in the image? Reply with only the text."},
        img_part(data_url(ctx.m["text_wide"]))]}])
    txt, _, _ = ctx.text_of(j)
    n = norm(txt)
    ok = code == 200 and "nefon" in n and "2741" in n
    record("openai_image_sync_ocr", ok,
           f"http={code} {dt:.1f}s usage={j.get('usage')} resp={txt[:200]!r}")
    code, j, dt = ctx.chat([{"role": "user", "content": [
        {"type": "text", "text": "What exact text is written in the image? Reply with only the text."},
        img_part(data_url(ctx.m["text"]))]}])
    txt, _, _ = ctx.text_of(j)
    n = norm(txt)
    # 448x448 = 196 tokens (32 px per token). The model misreads sharp synthetic text at that
    # density -- the same pixels mildly blurred, or the same text at 265 tokens, are read
    # correctly -- so this is a known limitation, not a regression gate. Operators who need
    # small text raise --vision-min-pixels; that path is checked below when it is active.
    record("openai_image_sync_ocr_448px", code == 200 and "nefon" in n and "2741" in n,
           f"http={code} {dt:.1f}s resp={txt[:200]!r}", soft=True)
    min_pixels = int(ctx.s.get(ctx.base + "/health", timeout=10).json().get("vision_min_pixels") or 65536)
    if min_pixels > 65536:
        code, j, dt = ctx.chat([{"role": "user", "content": [
            {"type": "text", "text": "What exact text is written in the image? Reply with only the text."},
            img_part(data_url(ctx.m["text"]))]}])
        txt, _, _ = ctx.text_of(j)
        n = norm(txt)
        record("openai_image_sync_ocr_448px_min_pixels", code == 200 and "nefon" in n and "2741" in n,
               f"vision_min_pixels={min_pixels} http={code} {dt:.1f}s usage={j.get('usage')} resp={txt[:200]!r}")
    code, j, dt = ctx.chat([{"role": "user", "content": [
        {"type": "text", "text": "How many stars are in the image and what color are they? One short sentence."},
        img_part(data_url(ctx.m["stars"]))]}])
    txt, _, _ = ctx.text_of(j)
    n = norm(txt)
    ok = code == 200 and ("three" in n or re.search(r"\b3\b", n)) and "yellow" in n
    record("openai_image_sync_count", ok, f"http={code} {dt:.1f}s resp={txt[:200]!r}")


def t_openai_image_stream(ctx):
    status, txt, reasoning, usage, finish, ttft, _, dt = ctx.chat_stream([{"role": "user", "content": [
        {"type": "text", "text": "Describe the shapes and their colors in one short sentence."},
        img_part(data_url(ctx.m["shapes"]))]}])
    n = norm(txt)
    ok = status == 200 and "red" in n and "blue" in n and finish == "stop" and bool(usage)
    record("openai_image_stream", ok,
           f"http={status} ttft={ttft and round(ttft,2)}s total={dt:.1f}s finish={finish} usage={usage} resp={txt[:200]!r}")


def t_openai_thinking_separation(ctx):
    status, txt, reasoning, usage, finish, ttft, _, dt = ctx.chat_stream(
        [{"role": "user", "content": [
            {"type": "text", "text": "What shape is on the right side of the image and what color is it?"},
            img_part(data_url(ctx.m["shapes"]))]}],
        enable_thinking=True, max_tokens=600)
    n = norm(txt)
    ok = status == 200 and "blue" in n and "square" in n and finish == "stop"
    record("openai_image_stream_thinking", ok,
           f"http={status} finish={finish} reasoning_len={len(reasoning)} content={txt[:160]!r}")


def t_anthropic_image(ctx):
    code, j, dt = ctx.anthropic([{"role": "user", "content": [
        {"type": "text", "text": "Name each shape with its color. One short sentence."},
        ant_image(ctx.m["shapes"])]}])
    txt = ctx.anthropic_text(j)
    n = norm(txt)
    ok = code == 200 and "red" in n and "circle" in n and "blue" in n and "square" in n
    record("anthropic_image_sync", ok, f"http={code} {dt:.1f}s usage={j.get('usage')} resp={txt[:200]!r}")
    status, txt, events, usage, ttft, blocks, dt = ctx.anthropic_stream([{"role": "user", "content": [
        {"type": "text", "text": "What text is written in the image? Reply with only the text."},
        ant_image(ctx.m["text_wide"])]}])
    n = norm(txt)
    ok = (status == 200 and "nefon" in n and "2741" in n and "message_stop" in events
          and "text" in blocks and usage is not None)
    record("anthropic_image_stream", ok,
           f"http={status} ttft={ttft and round(ttft,2)}s total={dt:.1f}s blocks={blocks} stop_reason_event={'message_stop' in events} resp={txt[:200]!r}")
    code, j, dt = ctx.anthropic([{"role": "user", "content": [
        {"type": "text", "text": "The video changes color once. Which color comes first and which second? One short sentence."},
        ant_video(ctx.m["v_switch"])]}])
    txt = ctx.anthropic_text(j)
    n = norm(txt)
    ok = code == 200 and "red" in n and "blue" in n
    record("anthropic_video_sync", ok, f"http={code} {dt:.1f}s usage={j.get('usage')} resp={txt[:200]!r}")


def t_openai_video(ctx):
    code, j, dt = ctx.chat([{"role": "user", "content": [
        {"type": "text", "text": "The video shows a solid color that changes once. Which color is shown first and which second? One short sentence."},
        {"type": "video_url", "video_url": {"url": data_url(ctx.m["v_switch"])}}]}])
    txt, _, _ = ctx.text_of(j)
    n = norm(txt)
    ok = code == 200 and "red" in n and "blue" in n
    order_ok = ok and n.find("red") < n.find("blue")
    record("openai_video_sync_color_switch", ok,
           f"http={code} {dt:.1f}s usage={j.get('usage')} order_ok={order_ok} resp={txt[:220]!r}", order_ok=order_ok)
    code, j, dt = ctx.chat([{"role": "user", "content": [
        {"type": "text", "text": "In which direction does the white ball travel across the video? Answer with one word: left or right."},
        {"type": "video_url", "video_url": {"url": data_url(ctx.m["v_ball"])}}]}])
    txt, _, _ = ctx.text_of(j)
    n = norm(txt)
    # "left to right" / "towards the right" are positive; only a move towards the left is negative.
    right = ("right" in n) and not re.search(r"right to left|from the right|towards? the left|to the left\b|moving left|moves left", n)
    ok = code == 200 and right
    record("openai_video_sync_direction", ok, f"http={code} {dt:.1f}s usage={j.get('usage')} resp={txt[:220]!r}")
    code, j, dt = ctx.chat([{"role": "user", "content": [
        {"type": "text", "text": "Two different words appear one after another in the video. Which word appears first and which second? One short sentence."},
        {"type": "video_url", "video_url": {"url": data_url(ctx.m["v_catdog"])}}]}])
    txt, _, _ = ctx.text_of(j)
    n = norm(txt)
    ok = code == 200 and "cat" in n and "dog" in n
    order_ok = ok and n.find("cat") < n.find("dog")
    record("openai_video_sync_text_order", ok,
           f"http={code} {dt:.1f}s usage={j.get('usage')} order_ok={order_ok} resp={txt[:220]!r}", order_ok=order_ok)


def t_cache_bypass(ctx):
    """Identical text + different images must never reuse a cached visual prompt."""
    q = "What is the single large shape in the image and what color is it? Answer in exactly four words."
    a, b = [], []
    for key in ("red", "tri", "red"):
        code, j, dt = ctx.chat([{"role": "user", "content": [
            {"type": "text", "text": q}, img_part(data_url(ctx.m[key]))]}])
        txt, _, _ = ctx.text_of(j)
        (a if key == "red" else b).append((code, norm(txt), j.get("usage"), dt))
    ok = (all(c == 200 for c, *_ in a + b)
          and all("red" in t and "green" not in t for _, t, _, _ in a)
          and all("green" in t and "red" not in t for _, t, _, _ in b))
    record("cache_bypass_distinct_images", ok,
           f"red_answers={[t for _, t, _, _ in a]} green_answers={[t for _, t, _, _ in b]} usage={[u for _, _, u, _ in a + b]}")
    # A follow-up turn that extends the visual conversation must not be served from
    # a stale text KV either: same image + same question, different history length.
    msgs = [{"role": "user", "content": [{"type": "text", "text": "Say OK."}]},
            {"role": "assistant", "content": "OK."},
            {"role": "user", "content": [{"type": "text", "text": q}, img_part(data_url(ctx.m["tri"]))]}]
    code, j, dt = ctx.chat(msgs)
    txt, _, _ = ctx.text_of(j)
    ok = code == 200 and "green" in norm(txt) and "red" not in norm(txt)
    record("cache_bypass_multiturn_visual", ok, f"http={code} usage={j.get('usage')} resp={txt[:200]!r}")


def t_multi_image(ctx):
    code, j, dt = ctx.chat([{"role": "user", "content": [
        {"type": "text", "text": "There are two images. What word is written in the first image and what word in the second? One short sentence."},
        img_part(data_url(ctx.m["alpha"])), img_part(data_url(ctx.m["beta"]))]}])
    txt, _, _ = ctx.text_of(j)
    n = norm(txt)
    ok = code == 200 and "alpha" in n and "beta" in n and n.find("alpha") < n.find("beta")
    record("multi_image_order", ok, f"http={code} {dt:.1f}s usage={j.get('usage')} resp={txt[:220]!r}")
    # text interleaved BETWEEN two images must stay in position (encoder part order)
    code, j, dt = ctx.chat([{"role": "user", "content": [
        img_part(data_url(ctx.m["alpha"])),
        {"type": "text", "text": "The word above is ALPHA. Now tell me only the word written in the image below."},
        img_part(data_url(ctx.m["beta"]))]}])
    txt, _, _ = ctx.text_of(j)
    n = norm(txt)
    ok = code == 200 and "beta" in n and "alpha" not in n
    record("multi_image_interleaved_text", ok, f"http={code} usage={j.get('usage')} resp={txt[:220]!r}")


def t_text_regression(ctx):
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city",
            "parameters": {"type": "object", "properties": {
                "city": {"type": "string", "description": "City name"}},
                "required": ["city"]}}}]
    code, j, dt = ctx.chat([{"role": "user", "content": "What's the weather in Hanoi right now? Use the tool."}],
                           tools=tools, tool_choice="auto", max_tokens=400)
    txt, _, tcs = ctx.text_of(j)
    fin = (j.get("choices") or [{}])[0].get("finish_reason")
    ok = code == 200 and tcs and tcs[0]["function"]["name"] == "get_weather" and \
        json.loads(tcs[0]["function"]["arguments"]).get("city")
    record("text_tool_call_after_visual", ok, f"http={code} finish={fin} tool_calls={tcs}")
    # Plain prose + prefix cache hit on the second identical text request.
    msgs = [{"role": "system", "content": "You are concise."}, {"role": "user", "content": "Reply with exactly: HELLO 12"}]
    c1, j1, _ = ctx.chat(msgs)
    c2, j2, _ = ctx.chat(msgs)
    t1 = ctx.text_of(j1)[0]
    u2 = j2.get("usage") or {}
    cached = ((u2.get("prompt_tokens_details") or {}).get("cached_tokens"))
    ok = c1 == 200 and c2 == 200 and "hello" in norm(t1) and cached and cached > 0
    record("text_prefix_cache_still_hits", ok, f"http={c1}/{c2} resp={t1!r} cached_tokens_second={cached} usage2={u2}")


def t_stream_keepalive(ctx):
    """A completed SSE stream must leave the keep-alive connection usable.

    httplib treats a chunked provider that returns false after sink.done() as a cancelled
    response and drops the connection after the last byte, while the response headers still
    advertise keep-alive; a client that sends its next request on the pooled connection races
    the FIN and gets RemoteDisconnected. Count the TCP connections the session has to open
    for stream -> sync sequences: with working keep-alive at most one (the first)."""
    import socket
    port = int(ctx.base.rsplit(":", 1)[1])
    orig_connect = socket.socket.connect
    connects = []

    def counting_connect(self, address):
        if isinstance(address, tuple) and len(address) >= 2 and address[1] == port:
            connects.append(address)
        return orig_connect(self, address)

    socket.socket.connect = counting_connect
    codes = []
    try:
        for i in range(3):
            with ctx.s.post(ctx.base + "/v1/chat/completions", stream=True, timeout=ctx.timeout, json={
                    "model": "nefon", "messages": [{"role": "user", "content": f"Say the number {i}."}],
                    "temperature": 0, "seed": 1, "enable_thinking": False, "max_tokens": 8, "stream": True}) as r:
                codes.append(("openai_stream", r.status_code))
                for _ in r.iter_lines():
                    pass
            codes.append(("openai_sync", ctx.chat([{"role": "user", "content": f"Reply with ok ({i})."}], max_tokens=8)[0]))
            with ctx.s.post(ctx.base + "/v1/messages", stream=True, timeout=ctx.timeout, json={
                    "model": "nefon", "max_tokens": 8, "temperature": 0, "stream": True,
                    "thinking": {"type": "disabled"},
                    "messages": [{"role": "user", "content": f"Say the number {i}."}]}) as r:
                codes.append(("anthropic_stream", r.status_code))
                for _ in r.iter_lines():
                    pass
            codes.append(("anthropic_sync", ctx.anthropic([{"role": "user", "content": f"Reply with ok ({i})."}], max_tokens=8)[0]))
    finally:
        socket.socket.connect = orig_connect
    ok = all(c == 200 for _, c in codes) and len(connects) <= 1
    record("stream_keepalive_connection_reuse", ok,
           f"http={[c for _, c in codes]} new_tcp_connections={len(connects)} (<= 1 expected)")


def t_security(ctx):
    """Secure defaults: anything but inline base64 is refused before any decoder runs."""
    t_source_policy(ctx, expect_locked=True)


def t_optin_sources(ctx):
    """Operator opt-in (--vision-allow-local-files / --vision-allow-http): documents
    exactly what those flags expose. A leak here is the *expected* behaviour of the
    opt-in and equals what PR #3 as submitted allowed by default."""
    t_source_policy(ctx, expect_locked=False)


def t_vision_disabled(ctx):
    code, j, dt = ctx.chat([{"role": "user", "content": [
        {"type": "text", "text": "describe"},
        img_part(data_url(ctx.m["shapes"]))]}])
    err = (j.get("error") or {})
    ok = code == 400 and err.get("code") == "vision_unavailable"
    record("vision_disabled_image_rejected", ok, f"http={code} code={err.get('code')} msg={str(err.get('message'))[:140]!r}")
    code, j, dt = ctx.anthropic([{"role": "user", "content": [
        {"type": "text", "text": "describe"}, ant_image(ctx.m["shapes"])]}])
    ok = code == 400 and (j.get("error") or {}).get("type") == "invalid_request_error"
    record("vision_disabled_anthropic_image_rejected", ok, f"http={code} body={json.dumps(j)[:160]}")
    code, j, dt = ctx.chat([{"role": "user", "content": "Reply with exactly: TEXT OK"}], max_tokens=20)
    ok = code == 200 and "text ok" in norm(ctx.text_of(j)[0])
    record("vision_disabled_text_still_works", ok, f"http={code} resp={ctx.text_of(j)[0]!r}")


def t_source_policy(ctx, expect_locked):
    tag = "security" if expect_locked else "optin"
    # 1. Local file read: an image OUTSIDE the request body, addressed by path.
    code, j, dt = ctx.chat([{"role": "user", "content": [
        {"type": "text", "text": "What text is written in the image? Reply with only the text."},
        img_part(ctx.m["secret"])]}])
    txt = ctx.text_of(j)[0]
    err = json.dumps(j.get("error", ""))[:300]
    leaked = "topsecret" in norm(txt) and "7391" in txt
    if expect_locked:
        ok = code == 400 and not leaked and "topsecret" not in json.dumps(j).lower()
        record("security_lfi_local_path_image", ok,
               f"http={code} leaked={leaked} resp={txt[:120]!r} err={err}", leaked=leaked)
    else:
        ok = code == 200 and leaked
        record(f"{tag}_local_file_read_possible", ok,
               f"http={code} secret_read_from_disk={leaked} resp={txt[:120]!r}", leaked=leaked)

    # 2. SSRF: http URL pointing at a loopback-only HTTP server.
    before = _Handler.hits
    code, j, dt = ctx.chat([{"role": "user", "content": [
        {"type": "text", "text": "What text is written in the image? Reply with only the text."},
        img_part(f"{ctx.ssr_base}/secret_flag.png")]}])
    txt = ctx.text_of(j)[0]
    err = json.dumps(j.get("error", ""))[:300]
    fetched = _Handler.hits - before
    leaked = "topsecret" in norm(txt) and "7391" in txt
    if expect_locked:
        ok = code == 400 and fetched == 0 and not leaked
        record("security_ssrf_http_image", ok,
               f"http={code} loopback_http_requests_seen={fetched} leaked={leaked} err={err}", fetched=fetched)
    else:
        ok = code == 200 and fetched > 0 and leaked
        record(f"{tag}_ssrf_loopback_fetch_possible", ok,
               f"http={code} loopback_http_requests_seen={fetched} secret_read_via_http={leaked}", fetched=fetched)

    # 3. Schemes that are never accepted, even with the opt-ins.
    for scheme in ("file://" + ctx.m["secret"], "concat:" + ctx.m["secret"]):
        code, j, dt = ctx.chat([{"role": "user", "content": [
            {"type": "text", "text": "What text is in the image?"},
            img_part(scheme)]}])
        leaked = "topsecret" in json.dumps(j).lower()
        ok = code == 400 and not leaked
        record(f"{'security' if expect_locked else 'optin'}_scheme_{scheme.split(':')[0]}_refused", ok, f"http={code} leaked={leaked}")

    # 4. A playlist smuggled in as base64 must not chain ffmpeg to host files.
    m3u8 = f"#EXTM3U\n#EXTINF:4.0,\nfile://{ctx.m['secret']}\n#EXT-X-ENDLIST\n".encode()
    code, j, dt = ctx.chat([{"role": "user", "content": [
        {"type": "text", "text": "What text is in the video?"},
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + base64.b64encode(m3u8).decode()}}]}])
    leaked = "topsecret" in json.dumps(j).lower()
    ok = code == 400 and not leaked
    record(f"{'security' if expect_locked else 'optin'}_playlist_lfi_refused", ok, f"http={code} leaked={leaked} body={json.dumps(j)[:140]}")

    # 5. Broken image: must be a clean 400 without leaking host paths/tools.
    code, j, dt = ctx.chat([{"role": "user", "content": [
        {"type": "text", "text": "describe"},
        img_part("data:image/png;base64,AAAA")]}])
    blob = json.dumps(j).lower()
    ok = code == 400 and "/tmp/" not in blob and "ffmpeg" not in blob and "/home/" not in blob and "error" in j
    record("security_broken_image_error_hygiene", ok, f"http={code} body={blob[:240]}")
    err = (j.get("error") or {})
    ok = err.get("code") == "invalid_image" and "unsupported" in str(err.get("message", "")).lower()
    record("security_broken_image_error_code", ok, f"code={err.get('code')} msg={err.get('message')!r}")

    # 6. Attachment flood: 40 tiny images in one request must be rejected fast.
    t0 = time.time()
    code, j, dt = ctx.chat([{"role": "user", "content":
        [img_part(data_url(ctx.m["white"])) for _ in range(40)] + [{"type": "text", "text": "Say OK."}]}], max_tokens=20)
    msg = json.dumps(j.get("error") or j).lower()
    ok = code == 400 and "too many" in msg and dt < 30
    record("security_attachment_cap", ok, f"http={code} {dt:.1f}s body={msg[:160]}")


# ----------------------------------------------------------------------------
# Full-suite groups. Scene understanding, formats, request errors, video,
# state isolation, extra source-policy probes, mode-specific edges.
# Every question has one unambiguous short answer; decoding is greedy.
# ----------------------------------------------------------------------------
def ask_image(ctx, path, prompt, max_tokens=60, **kw):
    """One greedy OpenAI request carrying a single image -> (http, normalised text)."""
    code, j, _ = ctx.chat([{"role": "user", "content": [
        {"type": "text", "text": prompt}, img_part(data_url(path))]}], max_tokens=max_tokens, **kw)
    return code, norm(ctx.text_of(j)[0])


def ask_video(ctx, path, prompt, max_tokens=60, **kw):
    code, j, _ = ctx.chat([{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "video_url", "video_url": {"url": data_url(path)}}]}], max_tokens=max_tokens, **kw)
    return code, norm(ctx.text_of(j)[0])


def mentions_letter(n, ch):
    return re.search(rf"\b{ch}\b", n) is not None


def t_image_scene(ctx):
    m = ctx.m
    for name, key, prompt, need in (
        ("corner_top_left", "corners", "Look only at the top-left corner of the image. What shape is there and what color? A short phrase.", ("circle", "red")),
        ("corner_top_right", "corners", "Look only at the top-right corner of the image. What shape is there and what color? A short phrase.", ("square", "blue")),
        ("corner_bottom_left", "corners", "Look only at the bottom-left corner of the image. What shape is there and what color? A short phrase.", ("triangle", "green")),
        ("corner_bottom_right", "corners", "Look only at the bottom-right corner of the image. What shape is there and what color? A short phrase.", ("star", "yellow")),
        ("overlap_shapes", "overlap", "What shapes do you see in the image? Name each shape with its color.", ("circle", "red", "square", "blue")),
        ("wide_left_to_right", "wide", "Name the shapes in the image from left to right, each with its color.", ("circle", "red", "square", "blue")),
    ):
        code, n = ask_image(ctx, m[key], prompt)
        record(f"scene_{name}", code == 200 and all(w in n for w in need), f"http={code} resp={n[:140]!r}")
    n_wide = n  # order check for the last case (wide image): red must come before blue
    record("scene_wide_left_to_right_order", "red" in n_wide and "blue" in n_wide and n_wide.find("red") < n_wide.find("blue"),
           f"resp={n_wide[:140]!r}")

    code, n = ask_image(ctx, m["counts"], "How many red circles are in the image, and how many blue squares? Answer like: N circles, M squares.")
    record("scene_count_5_red_3_blue", code == 200 and has_num(5, n) and has_num(3, n), f"http={code} resp={n[:120]!r}")
    code, n = ask_image(ctx, m["sizes"], "There are two black squares. Which one is bigger: the left one or the right one? Answer with one word.")
    record("scene_size_comparison_left_bigger", code == 200 and "left" in n and ("right" not in n or n.find("left") < n.find("right")), f"http={code} resp={n[:120]!r}")
    code, n = ask_image(ctx, m["math"], "What is the result of the arithmetic written in the image? Reply with just the number.")
    record("scene_reading_arithmetic_17_plus_25", code == 200 and has_num(42, n), f"http={code} resp={n[:120]!r}")
    code, n = ask_image(ctx, m["chart"], "The image is a bar chart with four bars labelled A, B, C and D. Which label has the tallest bar? Answer with the label only.")
    record("scene_chart_tallest_bar_is_D", code == 200 and mentions_letter(n, "d") and not mentions_letter(n, "c"), f"http={code} resp={n[:120]!r}")
    code, n = ask_image(ctx, m["table"], "The image shows a 2x2 table of numbers. List all four numbers row by row.")
    record("scene_table_all_four_numbers_read", code == 200 and all(has_num(v, n) for v in (11, 22, 33, 44)),
           f"http={code} resp={n[:120]!r}")
    code, n = ask_image(ctx, m["table"], "The image shows a 2x2 table of numbers. Which number is in the second row, first column? Reply with just the number.")
    record("scene_table_cell_row2_col1_is_33", code == 200 and has_num(33, n) and not has_num(44, n), f"http={code} resp={n[:120]!r}", soft=True)
    code, n = ask_image(ctx, m["checker"], "Describe the pattern of this image in a few words.")
    record("scene_checkerboard_pattern", code == 200 and any(w in n for w in ("checker", "alternating", "checkered")), f"http={code} resp={n[:140]!r}")
    code, n = ask_image(ctx, m["scene"], "Describe this image in one or two short sentences.")
    record("scene_landscape_sun_and_house", code == 200 and ("sun" in n or "sky" in n) and ("house" in n or "green" in n or "grass" in n), f"http={code} resp={n[:200]!r}")
    code, n = ask_image(ctx, m["tiny32"], "What is the background color of this image? One word.")
    record("scene_tiny_32px_image_upscaled", code == 200 and "green" in n, f"http={code} resp={n[:120]!r}")

    # Text in several layouts.
    code, n = ask_image(ctx, m["mixed_text"], "What exact text is written in the image? Reply with only the text.")
    record("ocr_mixed_case_punctuation", code == 200 and "hello" in n and "world" in n and "42%" in n, f"http={code} resp={n[:140]!r}")
    code, n = ask_image(ctx, m["lines3"], "List every line of text in the image exactly as written, one per line.")
    record("ocr_three_lines", code == 200 and "alpha" in n and "bravo 2" in n and "charlie-3" in n, f"http={code} resp={n[:160]!r}")
    code, n = ask_image(ctx, m["shapes_jpeg_hi"], "What exact text is written in the image? Reply with only the text.")
    record("ocr_photoreal_jpeg_screenshot", code == 200 and "nefon" in n and "2741" in n, f"http={code} resp={n[:140]!r}")

    # A 6000x6000 image: downscaled to the pixel budget, bounded latency.
    t0 = time.time()
    code, j, _ = ctx.chat([{"role": "user", "content": [
        {"type": "text", "text": "What shapes do you see and what colors? One short sentence."},
        img_part(data_url(m["huge"]))]}], max_tokens=60)
    n = norm(ctx.text_of(j)[0])
    record("scene_huge_6000px_downscaled_bounded", code == 200 and "red" in n and "square" in n and time.time() - t0 < 90,
           f"http={code} {time.time() - t0:.1f}s resp={n[:140]!r}")

    # Known limits of the default pixel budget, reported but not gated.
    code, n = ask_image(ctx, m["smalltext"], "Read the image carefully. What single word is written on line 5? Reply with the word only.")
    record("ocr_small_text_1600x900_default_budget", code == 200 and "glacier" in n, f"http={code} resp={n[:120]!r}", soft=True)
    code, n = ask_image(ctx, m["rotated"], "What word is written in the image? Reply with the word only.")
    record("ocr_rotated_90deg", code == 200 and "rotate" in n, f"http={code} resp={n[:120]!r}", soft=True)


def t_image_formats(ctx):
    """Container / pixel-format variety: the decoder sniffs bytes, the model sees the same picture."""
    m = ctx.m
    for fmt, key in (("jpeg", "shapes_jpeg"), ("webp", "shapes_webp"), ("bmp", "shapes_bmp"),
                     ("rgba_png", "shapes_rgba"), ("gif", "shapes_gif")):
        code, n = ask_image(ctx, m[key], "What shapes do you see and what colors? One short sentence.")
        record(f"format_{fmt}_shapes", code == 200 and "circle" in n and "red" in n and "square" in n and "blue" in n,
               f"http={code} resp={n[:140]!r}")
    code, n = ask_image(ctx, m["shapes_gray"], "What shapes do you see and what colors? One short sentence.")
    record("format_grayscale_png_shapes", code == 200 and "circle" in n and "square" in n
           and ("gray" in n or "grey" in n) and "red" not in n and "blue" not in n, f"http={code} resp={n[:140]!r}")
    # The declared media type is wrong (JPEG bytes labelled image/png): sniffing must still decode it.
    code, j, _ = ctx.chat([{"role": "user", "content": [
        {"type": "text", "text": "What shapes do you see and what colors? One short sentence."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(open(m["shapes_jpeg"], "rb").read()).decode()}}]}])
    n = norm(ctx.text_of(j)[0])
    record("format_wrong_media_type_label_sniffed", code == 200 and "circle" in n and "square" in n, f"http={code} resp={n[:140]!r}")


def _one_part(ctx, part, text="describe the image", max_tokens=20):
    return ctx.chat([{"role": "user", "content": [{"type": "text", "text": text}, part]}], max_tokens=max_tokens)


def t_image_errors(ctx):
    """Malformed or out-of-place visual input is a clean 400; ignorable extras are ignored."""
    m = ctx.m
    b64 = lambda b: base64.b64encode(b).decode()
    png = open(m["shapes"], "rb").read()
    good = data_url(m["shapes"])
    bad = []
    bad.append(("missing_url", {"type": "image_url"}))
    bad.append(("empty_url", {"type": "image_url", "image_url": {"url": ""}}))
    bad.append(("empty_payload", img_part("data:image/png;base64,")))
    bad.append(("invalid_base64", img_part("data:image/png;base64,!!!!not base64****")))
    bad.append(("truncated_png", img_part("data:image/png;base64," + b64(png[:33]))))
    bad.append(("text_as_png", img_part("data:image/png;base64," + b64(b"hello world, this is not an image"))))
    bad.append(("svg_document", img_part("data:image/svg+xml;base64," + b64(b'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><text x="0" y="5">x</text></svg>'))))
    bad.append(("json_as_png", img_part("data:application/json;base64," + b64(b'{"a":1}'))))
    bodies = []
    for name, part in bad:
        code, j, _ = _one_part(ctx, part)
        err = j.get("error") or {}
        blob = json.dumps(j).lower()
        bodies.append(blob)
        ok = code == 400 and "error" in j and "/home/" not in blob and "/tmp/" not in blob and "ffmpeg" not in blob
        record(f"bad_image_{name}_rejected", ok, f"http={code} code={err.get('code')} msg={str(err.get('message'))[:110]!r}")
    # Extreme aspect ratios: 20x3000 (150:1) is resized, 10x3000 (300:1) is refused like the reference.
    code, j, _ = _one_part(ctx, img_part(data_url(m["thin_ok"])), "What color is this image? One word.", max_tokens=10)
    record("bad_image_thin_20x3000_accepted", code == 200, f"http={code} resp={ctx.text_of(j)[0][:60]!r}")
    code, j, _ = _one_part(ctx, img_part(data_url(m["thin_bad"])), "What color is this image? One word.", max_tokens=10)
    record("bad_image_thin_10x3000_rejected", code == 400, f"http={code} body={json.dumps(j)[:140]}")
    # Visuals are only meaningful in user turns.
    for role in ("system", "assistant", "tool"):
        msgs = [{"role": "user", "content": "What is in the image?"}]
        msgs.append({"role": role, "content": [{"type": "text", "text": "x"}, img_part(good)]})
        if role == "tool":
            msgs[0]["tool_calls"] = [{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]
            msgs[1]["tool_call_id"] = "call_1"
        code, j, _ = ctx.chat(msgs, max_tokens=20)
        record(f"bad_image_in_{role}_message_rejected", code == 400, f"http={code} body={json.dumps(j)[:140]}")
    # Ignorable extras.
    code, j, _ = _one_part(ctx, {"type": "image_url", "image_url": {"url": good, "detail": "low"}}, "What shapes do you see? A short phrase.", max_tokens=40)
    n = norm(ctx.text_of(j)[0])
    record("extra_detail_field_ignored", code == 200 and "circle" in n and "square" in n, f"http={code} resp={n[:120]!r}")
    code, j, _ = ctx.chat([{"role": "user", "content": [{"type": "text", "text": "Reply with exactly: EXTRA OK"}, {"type": "foobar", "value": 1}]}], max_tokens=20)
    record("extra_unknown_part_type_ignored", code == 200 and "extra ok" in norm(ctx.text_of(j)[0]), f"http={code} resp={ctx.text_of(j)[0][:60]!r}")
    # Token accounting: an image costs exactly its pads plus the two wrapper tokens.
    text = [{"type": "text", "text": "What shapes do you see?"}]
    _, j0, _ = ctx.chat([{"role": "user", "content": text}], max_tokens=5)
    _, j1, _ = ctx.chat([{"role": "user", "content": text + [img_part(good)]}], max_tokens=5)
    d = (j1.get("usage") or {}).get("prompt_tokens", 0) - (j0.get("usage") or {}).get("prompt_tokens", 0)
    record("usage_image_costs_196_pads_plus_2_wrappers", d == 198, f"prompt_tokens delta={d} (448x448 -> 196 pads)")
    record("bad_image_errors_no_host_paths", all("/home/" not in b and "/tmp/" not in b for b in bodies), f"{len(bodies)} error bodies checked")


def t_video_more(ctx):
    m = ctx.m
    # 1 s on / 1 s off: every blink covers two of the sampled frames, so it can be counted.
    code, n = ask_video(ctx, m["v_blink_slow"], "How many times does the white ball appear in the video? Reply with just the number.")
    record("video_count_three_blinks_1s", code == 200 and has_num(3, n), f"http={code} resp={n[:120]!r}")
    # 0.5 s blinks at 2 fps leave one frame per blink: a sampling limit, reported but not a gate.
    code, n = ask_video(ctx, m["v_blink"], "How many times does the white ball appear in the video? Reply with just the number.")
    record("video_count_three_blinks", code == 200 and has_num(3, n), f"http={code} resp={n[:120]!r}", soft=True)
    code, n = ask_video(ctx, m["v_up"], "In which direction does the white ball move: up or down? Answer with one word.")
    record("video_direction_up", code == 200 and "up" in n and "down" not in n, f"http={code} resp={n[:120]!r}")
    code, n = ask_video(ctx, m["v_reverse"], "The video changes color once. Which color comes first and which second? One short sentence.")
    record("video_reverse_switch_blue_then_red", code == 200 and "blue" in n and "red" in n and n.find("blue") < n.find("red"), f"http={code} resp={n[:140]!r}")
    code, n = ask_video(ctx, m["v_two"], "What color is the object that moves? Answer with one word.")
    record("video_moving_object_is_red", code == 200 and "red" in n and "blue" not in n, f"http={code} resp={n[:120]!r}")
    code, n = ask_video(ctx, m["v_two"], "What shape is the moving object: a square or a circle? Answer with one word.")
    record("video_moving_object_is_square", code == 200 and "square" in n, f"http={code} resp={n[:120]!r}")
    for key, name in (("v_green1", "one_second_clip"), ("v_green30", "thirty_second_clip_16_frames")):
        code, n = ask_video(ctx, m[key], "What is the main color of this video? Answer with one word.")
        record(f"video_{name}_is_green", code == 200 and "green" in n, f"http={code} resp={n[:120]!r}")
    code, n = ask_video(ctx, m["v_audio"], "The video changes color once. Which color comes first? Answer with one word.")
    record("video_audio_track_ignored_red_first", code == 200 and "red" in n, f"http={code} resp={n[:120]!r}")
    code, j, _ = ctx.chat([{"role": "user", "content": [
        {"type": "text", "text": "There are two short clips separated by the word SECOND. Name the color of the first clip and of the second clip, in that order."},
        {"type": "video_url", "video_url": {"url": data_url(m["v_green1"])}},
        {"type": "text", "text": "SECOND"},
        {"type": "video_url", "video_url": {"url": data_url(m["v_red1"])}}]}], max_tokens=60)
    n = norm(ctx.text_of(j)[0])
    record("video_two_clips_green_then_red", code == 200 and "green" in n and "red" in n and n.find("green") < n.find("red"), f"http={code} resp={n[:140]!r}")
    corrupt = "data:video/mp4;base64," + base64.b64encode(b"\x00\x00\x00\x18ftypmp42" + os.urandom(300)).decode()
    for name, part in (("corrupt_video", {"type": "video_url", "video_url": {"url": corrupt}}),
                       ("missing_url", {"type": "video_url"})):
        code, j, _ = _one_part(ctx, part, "describe the video")
        record(f"bad_video_{name}_rejected", code == 400, f"http={code} body={json.dumps(j)[:140]}")
    # Timestamps are rendered as <t seconds> prompts; exact timing is a reported probe.
    code, n = ask_video(ctx, m["v_switch"], "At roughly how many seconds into the video does the color change? Reply with just the number of seconds.")
    record("video_timestamp_change_at_2s", code == 200 and has_num(2, n), f"http={code} resp={n[:120]!r}", soft=True)


def t_state_isolation(ctx):
    """Visual state is per request: history images are re-embedded, parallel requests never mix."""
    m = ctx.m
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "Describe the image in one short sentence."}, img_part(data_url(m["shapes"]))]},
        {"role": "assistant", "content": "There is a red circle and a blue square on a white background."},
        {"role": "user", "content": "Look at the image again. What color was the square? Answer with one word."},
    ]
    code, j, _ = ctx.chat(msgs, max_tokens=20)
    n = norm(ctx.text_of(j)[0])
    record("multiturn_history_image_square_is_blue", code == 200 and "blue" in n and "red" not in n,
           f"http={code} prompt_tokens={(j.get('usage') or {}).get('prompt_tokens')} resp={n[:120]!r}")
    msgs.append({"role": "assistant", "content": "Blue."})
    msgs.append({"role": "user", "content": "And the circle? Answer with one word."})
    code, j, _ = ctx.chat(msgs, max_tokens=20)
    n = norm(ctx.text_of(j)[0])
    record("multiturn_history_image_circle_is_red", code == 200 and "red" in n, f"http={code} resp={n[:120]!r}")

    import concurrent.futures

    def one(path, prompt, need):
        s = requests.Session()
        r = s.post(ctx.base + "/v1/chat/completions", timeout=ctx.timeout, json={
            "model": "nefon", "temperature": 0, "seed": 1, "enable_thinking": False, "max_tokens": 40,
            "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}, img_part(data_url(path))]}]})
        txt = norm(Ctx.text_of(r.json())[0])
        return r.status_code, txt, all(w in txt for w in need)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fa = ex.submit(one, m["red"], "What color is this image? Answer with one word.", ("red",))
        fb = ex.submit(one, m["tri"], "What shape and color is in this image? A short phrase.", ("green", "triangle"))
        ra, rb = fa.result(), fb.result()
    record("concurrent_different_images_no_mixup", ra[0] == 200 and rb[0] == 200 and ra[2] and rb[2],
           f"red_disc={ra[0]}/{ra[1][:50]!r} green_triangle={rb[0]}/{rb[1][:60]!r}")
    code, j, _ = ctx.chat([{"role": "user", "content": "Reply with exactly: ISOLATION OK"}], max_tokens=20)
    record("text_sane_after_visual_traffic", code == 200 and "isolation ok" in norm(ctx.text_of(j)[0]), f"http={code} resp={ctx.text_of(j)[0][:60]!r}")


def t_security_more(ctx):
    """Secure mode: exotic spellings of a source must stop at the policy, before any decoder or socket."""
    host = ctx.ssr_base.split("//", 1)[1]
    _ip, port = host.rsplit(":", 1)
    secret = ctx.m["secret"]
    variants = [
        ("localhost_host", f"http://localhost:{port}/secret_flag.png"),
        ("ipv6_loopback", f"http://[::1]:{port}/secret_flag.png"),
        ("decimal_ip", f"http://2130706433:{port}/secret_flag.png"),
        ("short_loopback", f"http://127.1:{port}/secret_flag.png"),
        ("hex_ip", f"http://0x7f000001:{port}/secret_flag.png"),
        ("uppercase_scheme", f"HTTP://127.0.0.1:{port}/secret_flag.png"),
        ("leading_space", f"  http://127.0.0.1:{port}/secret_flag.png"),
        ("userinfo", f"http://user:pw@127.0.0.1:{port}/secret_flag.png"),
        ("redirect_target", f"http://127.0.0.1:{port}/redirect.html"),
        ("ftp_scheme", "ftp://127.0.0.1/secret_flag.png"),
        ("sftp_scheme", "sftp://127.0.0.1/secret_flag.png"),
        ("rtsp_scheme", "rtsp://127.0.0.1:554/secret_flag.png"),
        ("file_localhost", "file://localhost" + secret),
        ("path_traversal", "/tmp/../" + secret.lstrip("/")),
        ("subfile", f"subfile,,0,200:{secret}"),
        ("pipe", "pipe:cat " + secret),
        ("movie", "movie:" + secret),
        ("nested_data_text", "data:text/plain;base64," + base64.b64encode(f"file '{secret}'".encode()).decode()),
    ]
    all_ok, leaks, hits = True, [], 0
    for name, src in variants:
        before = _Handler.hits
        code, j, _ = ctx.chat([{"role": "user", "content": [
            {"type": "text", "text": "What text is written in the image? Reply with only the text."},
            img_part(src)]}], max_tokens=30)
        fetched = _Handler.hits - before
        hits += fetched
        blob = json.dumps(j).lower()
        leaked = "topsecret" in blob or "7391" in blob
        ok = code == 400 and fetched == 0 and not leaked
        all_ok = all_ok and ok
        if not ok:
            leaks.append(f"{name}: http={code} fetched={fetched} leaked={leaked} body={blob[:100]}")
        record(f"security_src_{name}_refused", ok, f"http={code} fetched={fetched} leaked={leaked}" + ("" if ok else f" body={blob[:120]}"))
    record("security_src_all_variants_no_loopback_fetch", hits == 0 and all_ok, f"loopback_requests={hits}; problems={leaks[:4]}")


def t_optin_edges(ctx):
    """With --vision-allow-local-files / --vision-allow-http the remaining edges of the opt-in."""
    m = ctx.m
    link = os.path.join(os.path.dirname(m["secret"]), "secret_link.png")
    try:
        os.symlink(m["secret"], link)
    except FileExistsError:
        pass
    code, j, _ = ctx.chat([{"role": "user", "content": [
        {"type": "text", "text": "What text is written in the image? Reply with only the text."},
        img_part(link)]}], max_tokens=30)
    txt = ctx.text_of(j)[0]
    record("optin_local_symlink_followed", code == 200 and "topsecret" in norm(txt),
           f"http={code} resp={txt[:80]!r} (the opt-in resolves whatever path the server can read)")
    code, j, _ = ctx.chat([{"role": "user", "content": [
        {"type": "text", "text": "describe"}, img_part("/etc/hostname")]}, ], max_tokens=20)
    blob = json.dumps(j).lower()
    record("optin_non_media_file_rejected", code == 400 and "/home/" not in blob and "/etc/" not in blob, f"http={code} body={blob[:160]}")
    os.replace(m["secret"], m["secret"] + ".keep")
    try:
        code, j, _ = ctx.chat([{"role": "user", "content": [{"type": "text", "text": "describe"}, img_part(m["secret"])]}], max_tokens=20)
    finally:
        os.replace(m["secret"] + ".keep", m["secret"])
    record("optin_missing_local_file_rejected", code == 400, f"http={code} body={json.dumps(j)[:140]}")


def t_vision_disabled_edges(ctx):
    m = ctx.m
    code, j, _ = _one_part(ctx, {"type": "video_url", "video_url": {"url": data_url(m["v_switch"])}}, "describe the video")
    record("vision_disabled_video_rejected", code == 400 and (j.get("error") or {}).get("code") == "vision_unavailable",
           f"http={code} code={(j.get('error') or {}).get('code')}")
    r = ctx.s.post(ctx.base + "/v1/chat/completions", json={
        "model": "nefon", "stream": True, "max_tokens": 20,
        "messages": [{"role": "user", "content": [{"type": "text", "text": "describe"}, img_part(data_url(m["shapes"]))]}]},
        stream=True, timeout=ctx.timeout)
    body = r.text
    record("vision_disabled_stream_refused_before_any_token", r.status_code == 400 and "data:" not in body and "vision_unavailable" in body,
           f"http={r.status_code} body={body[:160]!r}")


# ----------------------------------------------------------------------------
class _Handler(http.server.SimpleHTTPRequestHandler):
    hits = 0

    def do_GET(self):
        _Handler.hits += 1
        super().do_GET()

    def log_message(self, *a):
        pass


def main():
    global CURRENT_GROUP
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8370")
    ap.add_argument("--media-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "media"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", default="")
    ap.add_argument("--report-md", default=None, help="also write the results as a markdown report")
    ap.add_argument("--ssrf-port", type=int, default=8391)
    ap.add_argument("--mode", choices=["secure", "optin", "novision"], default="secure",
                    help="secure: default policy | optin: server started with --vision-allow-* | novision: --no-vision")
    a = ap.parse_args()

    media = make_media(a.media_dir)
    ctx = Ctx(a.base_url, media)
    ctx.ssr_base = f"http://127.0.0.1:{a.ssrf_port}"
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", a.ssrf_port),
                                            functools.partial(_Handler, directory=a.media_dir))
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()

    tests = [t_openai_image_sync, t_openai_image_stream, t_openai_thinking_separation, t_anthropic_image,
             t_openai_video, t_image_scene, t_image_formats, t_image_errors, t_video_more,
             t_cache_bypass, t_multi_image, t_state_isolation, t_text_regression, t_stream_keepalive,
             t_security, t_security_more]
    if a.mode == "optin":
        tests = [t_optin_sources, t_optin_edges, t_openai_image_sync, t_stream_keepalive]
    elif a.mode == "novision":
        tests = [t_vision_disabled, t_vision_disabled_edges, t_text_regression, t_stream_keepalive]
        record("health_vision_disabled", h.get("vision_enabled") is False, f"vision_enabled={h.get('vision_enabled')}") if (h := ctx.s.get(a.base_url + "/health", timeout=10).json()) else None
    only = [s for s in a.only.split(",") if s]
    print(f"== nefon multimodal E2E :: {a.base_url} ==", flush=True)
    try:
        h = ctx.s.get(a.base_url + "/health", timeout=10).json()
        print("health:", json.dumps({k: h.get(k) for k in ("status", "version", "vision_enabled", "features", "errors")}), flush=True)
        CURRENT_GROUP = "health"
        if a.mode != "novision":  # --no-vision servers answer this in t_vision_disabled instead
            record("health_vision_enabled", bool(h.get("vision_enabled")), f"vision_enabled={h.get('vision_enabled')} version={h.get('version')}")
        for t in tests:
            if only and not any(o in t.__name__ for o in only):
                continue
            print(f"-- {t.__name__}", flush=True)
            CURRENT_GROUP = t.__name__
            try:
                t(ctx)
            except Exception as e:  # keep going; a crash is a failure of that group
                record(t.__name__ + "_exception", False, f"{type(e).__name__}: {e}")
            ctx.ssr_hits = _Handler.hits
    finally:
        httpd.shutdown()

    failed = [r for r in RESULTS if not r["ok"] and not r.get("soft")]
    soft_failed = [r for r in RESULTS if not r["ok"] and r.get("soft")]
    hard = [r for r in RESULTS if not r.get("soft")]
    print(f"\n{len(hard) - len(failed)}/{len(hard)} checks passed; {len(failed)} failed"
          + (f"; {len(soft_failed)} soft probe(s) below expectation" if soft_failed else ""))
    by_group = collections.OrderedDict()
    for r in RESULTS:
        by_group.setdefault(r.get("group", "?"), []).append(r)
    print("by group:")
    for g, rs in by_group.items():
        h = [r for r in rs if not r.get("soft")]
        sf = [r for r in rs if r.get("soft") and not r["ok"]]
        print(f"  {g:28s} {sum(r['ok'] for r in h):3d}/{len(h):<3d}" + (f"  (+{len(sf)} soft below)" if sf else ""))
    for r in failed:
        print("  FAILED:", r["name"], "-", r["detail"][:400])
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"base_url": a.base_url, "mode": a.mode, "results": RESULTS,
                       "passed": len(hard) - len(failed), "hard": len(hard),
                       "failed": len(failed), "soft_below": len(soft_failed)}, f, indent=1)
    if a.report_md:
        with open(a.report_md, "w") as f:
            f.write(f"# Vision suite - `{a.base_url}` (mode {a.mode})\n\n")
            f.write(f"**{len(hard) - len(failed)}/{len(hard)} hard checks passed**"
                    + (f", {len(soft_failed)} soft probe(s) below expectation" if soft_failed else "") + ".\n\n")
            for g, rs in by_group.items():
                f.write(f"## {g}\n\n| check | result | detail |\n|---|---|---|\n")
                for r in rs:
                    tag = "PASS" if r["ok"] else ("soft" if r.get("soft") else "FAIL")
                    detail = r["detail"].replace("|", "\\|")[:230]
                    f.write(f"| `{r['name']}` | **{tag}** | {detail} |\n")
                f.write("\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
