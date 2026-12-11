# Vision test suite

Everything needed to verify image and video input of `nefon-serve`, from the CPU vision tower
up to the HTTP API. It complements the engine-level suites (PHOTON-DSA, prefill profiles,
agent stress); it does not replace them.

## Run the whole thing

```bash
# from a shell with `ulimit -l unlimited` (cudaHostRegister of the hugetlb arenas needs it)
nefon/tests/vision/run_vision_suite.sh --bin <build>/nefon-serve --gpu 2 --reserved-gpus "0 1"
```

The script runs, in order, with one test server at a time:

| stage | what | typical time |
|---|---|---|
| `ctest` | `test_vision_tower_weights`, `test_video_ingest`, `test_multimodal_encoder`, `test_server_helpers`, `test_no_fork_or_shell` | < 1 min |
| E2E `secure` | the full suite against the default source policy | ~12 min |
| E2E `optin` | server started with `--vision-allow-http --vision-allow-local-files` | ~2 min |
| E2E `novision` | server started with `--no-vision` | ~1 min |
| benchmark | cold prefill at 2K / 16K / 60K tokens, decode speed, one image per pixel size, three clips | ~10 min |

Reports land in `--out` (default `./vision-report`): `SUMMARY.md`, `ctest.log`,
`e2e-<mode>.{log,json,md}`, `bench.{log,json}`, and the server logs.

To run only the E2E suite against a server that is already up:

```bash
python3 nefon/tests/vision/test_vision_e2e.py --base-url http://127.0.0.1:8370 --mode secure \
    --out results.json --report-md results.md            # --only t_image_scene,t_video_more to pick groups
```

## What is checked

`test_vision_e2e.py` (one HTTP request or a small group per check, greedy decoding):

| group | covers |
|---|---|
| `t_openai_image_sync`, `t_openai_image_stream`, `t_openai_thinking_separation` | OpenAI image requests, SSE deltas, usage, `reasoning_content` vs `content` |
| `t_anthropic_image` | Anthropic Messages API, sync and SSE, base64 source blocks |
| `t_openai_video`, `t_video_more` | colour switches, direction, object identity, counting events, text order, two clips, audio track ignored, 1 s and 30 s clips, timestamps |
| `t_image_scene` | corners and positions, counting, size, overlap, arithmetic read from an image, bar chart, table, pattern, scene description, 6000 px and 32 px images, OCR of several layouts |
| `t_image_formats` | JPEG, WebP, BMP, grayscale PNG, RGBA PNG, GIF, wrong media-type label |
| `t_image_errors` | malformed parts, corrupt payloads, visuals outside user turns, aspect ratio limits, token accounting of an image (196 pads + 2 wrappers at 448x448) |
| `t_multi_image`, `t_cache_bypass`, `t_state_isolation` | order of several images, no cache reuse across different images, history images re-embedded on later turns, concurrent requests never mix, text / tool calls / prefix cache unaffected |
| `t_stream_keepalive` | a completed SSE stream leaves the keep-alive connection usable (httplib drops it if the chunked provider returns `false` after `sink.done()`) |
| `t_security`, `t_security_more` | local-file read, SSRF in many spellings, `file:` / `concat:` / `pipe:` / `subfile:` / playlist smuggling, special-token injection, attachment cap, error hygiene |
| `t_optin_sources`, `t_optin_edges` | what `--vision-allow-http` and `--vision-allow-local-files` expose, including symlinks |
| `t_vision_disabled`, `t_vision_disabled_edges` | `--no-vision`: HTTP 400 `vision_unavailable` before any token, text unaffected |

Videos are sampled at 2 fps (`--vision-video-fps`), at most 16 frames per clip; the vision
tower's cost grows with the frame count, so a 1 s clip costs 2 frames and a 30 s clip 16.

Checks marked `soft` are known-limitation probes: they are reported, never counted as
failures. The ones in this suite, with the evidence behind them:

| probe | what happens | why | what to do |
|---|---|---|---|
| `openai_image_sync_ocr_448px` | a 448x448 page of sharp text (196 tokens) is misread | the model, not the pipeline: the same pixels mildly blurred, or the same text at 265 tokens, are read correctly | start with `--vision-min-pixels 230400` (480x480 floor); that path is checked by `openai_image_sync_ocr_448px_min_pixels` in the `optin` run |
| `ocr_rotated_90deg` | text rotated by 90 degrees is not read | the model | crop / rotate client-side |
| `scene_table_cell_row2_col1_is_33` | which cell of a small table a number sits in is answered unreliably | the model at 196 tokens | larger budget: reliable at 1024x576 |
| `video_count_three_blinks` | 0.5 s blinks are not counted | sampling: one frame per blink at 2 fps; 1 s blinks are counted (`video_count_three_blinks_1s`, a hard check) | raise `--vision-video-fps` for fast events |

### Unit tests (ctest)

- `test_vision_tower_weights`: the CPU vision tower against golden values recorded from the
  checkpoint's own reference implementation (`transformers` `Qwen4MoeVisionModel`, float32),
  for a 1-frame and a 3-frame clip (two attention segments). Tolerance 2e-5.
- `test_video_ingest`: `smart_resize` pinned to 28 outputs of the reference function, the
  MRoPE position table, source policy, real ffmpeg decode (PNG, JPEG, MP4), timestamps.
- `test_multimodal_encoder`: prompt encoding contracts, placeholder emission, text-only
  prompts token-identical.
- `test_no_fork_or_shell`: source guard: no `fork` / `popen` / `system` in the decoder path.

### Benchmark

`bench_vision_perf.py` reads the server's own `timings` object (`prompt_ms`, `visual_ms`,
`prompt_per_second`, `predicted_per_second`, `prefix_cached_tokens`). Every case is the median
of `--repeats` runs with a per-run salt so the prefix cache cannot serve the prompt. Run it
against a pre-vision build as well (`--skip-visual` is implicit there) to compare text prefill
and decode before / after.

## Adding a check

1. Generate the media deterministically in `make_media()` (PIL or ffmpeg stdin); make the
   correct answer short and unambiguous.
2. Add the request and a `record("<group>_<name>", ok, detail)` in the matching `t_*` function,
   or start a new `t_<group>` and list it in `main()`.
3. Use `soft=True` for probes of known limits, never to hide a regression.

## Environment notes

- One test server at a time: a host whose production server pins hugetlb memory usually has
  room for exactly one more server; a second concurrent one dies at `cudaHostRegister`.
- Media needs Pillow and ffmpeg/ffprobe on `PATH`.
