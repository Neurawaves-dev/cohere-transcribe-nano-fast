# Nano Studio

[Home](../README.md) · [Build and weights](getting-started.md) · [Understanding RTFx](benchmarks.md) · [Reviewer map](README.md)

Nano Studio is a local terminal front end to the native engine. It opens a file, shows real chunk progress and text, and lets you review timestamps, take notes or export the result. No PyTorch, web service or microphone capture is involved.

## Launch

Build and stage a [CPU or GPU backend](getting-started.md) first. From the checkout root, with Python ≥3.11:

```bash
python3 -m venv .venv/tui
.venv/tui/bin/python -m pip install 'textual>=8.2,<9'
./scripts/nano-studio --audio meeting.wav
```

Replace `meeting.wav` with your recording. Pick a palette at launch with `--theme tokyo-night` (default), `--theme matrix` or `--theme chatgpt-dark`, or press **Ctrl+T** at any time to cycle them. Or run `./scripts/nano-studio --demo` to select the [optional public English fixture](getting-started.md#before-you-build); the demo neither downloads audio nor simulates transcription. Press **Ctrl+R** to start. The editable-install alternative is `python -m pip install -e '.[tui]'` then `cohere-nano-tui --root /path/to/checkout`.

## A first session

![Nano Studio in the Tokyo Night palette](assets/nano-studio.png)

*Synthetic UI demonstration; not a measured benchmark.*

1. Choose **CPU**, **CUDA · packed Q8**, **CUDA · checkpoint**, or **Vulkan**, then select the language, verbatim/clean mode and timing. Packed CUDA is selected automatically if its standard binary and pack exist. Open **Advanced / local paths** for a custom executable, model or pack.
2. Run a file. **Stage** shows what the engine is doing; **audio progress** counts the audio actually decoded. The transcript appears **one completed segment at a time**. On a short file the first text may already be the final text.
3. Wait for the final response before reviewing word intervals or exporting TXT, SRT, JSON or Markdown (transcript + optional notes). SRT needs timed words and never invents missing times. Exports use numbered names rather than overwrite an existing file. Review content and paths before sharing any export.
4. Run another file to reuse the same loaded engine. Changing the executable, backend, model, pack or thread count reloads it on the next request; changing language or timing does not. **Stop** or **Unload** releases the owned process; interrupted partials cannot be exported as final.

| Shortcut | Action | Shortcut | Action |
|---|---|---|---|
| Ctrl+O | Browse audio | Ctrl+R | Run |
| Ctrl+X | Stop | Ctrl+U | Unload model |
| Ctrl+E | Export final result | Ctrl+F | Focus transcript / restore settings |
| Ctrl+T | Cycle theme | Tab | Move focus |
| Ctrl+Q | Quit | | |

Use a terminal around 110×40 or larger for a side-by-side view. At 80×24 the dashboard stays above the scrollable transcript. The tachometer uses different filled and empty glyphs as well as color.

## What the dashboard measures

| Display | Meaning |
|---|---|
| Audio bar | Decoded audio seconds / total file duration. Advances on completed chunks, not estimated progress between UI redraws. Unknown duration stays indeterminate. |
| Tachometer | The dial fills from measured engine RTFx. Wall speed is labeled separately; both stay blank until data arrives. The 343× tick is a visual reference, not a target achieved, a physical speed or a forecast. |
| Engine RTFx | During the job, a rolling rate at chunk boundaries. The final value is `audio_seconds / inference_s`, including alignment if requested. |
| Wall RTFx | Audio processed / request wall time at the last boundary; the final value uses total audio / time from Run to final response. Includes cold load on the first request. |
| ETA | After at least two completed segments, an estimate for the **remaining audio decode only**. Alignment and final output can continue after the bar reaches 100%. |
| Partial / final | The final JSON response replaces provisional text and supplies authoritative word timings. This is progressive file transcription, not per-token or real-time microphone streaming. |

## Native progress protocol

Studio probes the selected binary's `--help` for the versioned capability. Older binaries remain usable with indeterminate progress and a final result. To add progress to an existing build, rebuild its `nano` target, for example `cmake --build build/nano-q8 --target nano -j1`.

```bash
./build/nano-q8/nano --device cuda --threads 1 --cuda-q8 build/nano-q8/nano-q8.safetensors \
  --jsonl --progress
```

Send a request on stdin:

```json
{"audio":"meeting.wav","language":"en","mode":"verbatim","timing":"boundary","progress_id":"demo-01"}
```

- **stdout:** one final JSONL response per request, unchanged by `--progress`.
- **stderr:** optional lines beginning `NANO_PROGRESS `, followed by JSON with `protocol: "nano-progress-v1"`. Process-level `load` and `ready` events precede requests. Request events use `request_id` (from `progress_id`) and report `phase`, elapsed native seconds, cumulative decoded seconds, chunk index/count and bounds; duration appears once known.
- The normal file path reports `read` → `audio_ready` → frontend/encoder → `decoder` → `chunk_ready` for each segment, then optional `alignment` and `output`. The resident GPU frontend and encoder can share one `features_encoder` phase to avoid extra synchronization. `chunk_ready.text` is decoded speech, not a placeholder. **Do not send stderr to a shared log when processing private audio.** The TUI keeps partial speech out of its diagnostics pane.

## Verification

No GPU, checkpoint or real audio is required for the fast UI tests:

```bash
PYTHONPATH=src .venv/tui/bin/python -m unittest discover -s tests -p test_tui.py -v
```

The [tests](../tests/test_tui.py) use a synthetic resident process to check old-engine fallback, real progress framing, stale events, ETA, cancellation, final-text reconciliation and exports. The UI-only instrument/interaction update on 2026-12-30 passed ten tests, without GPU or model weights. Progress is coalesced for display at up to 12 updates per second; the final response does not wait for the next redraw. Separate native smoke tests were recorded on 2026-12-30:

| Packed Q8, pinned public 25.68 s English clip | Request wall | Engine | Tachometer | The dial fills from measured engine RTFx. Wall speed is labeled separately; both stay blank until data arrives. The 343× tick is a visual reference, not a target achieved, a physical speed or a forecast. |
| Engine RTFx |
|---|---:|---:|---:|
| Cold | 1.352 s | 0.278 s | 92.4× |
| Warm, same process | 0.185 s | 0.141 s | 182.6× |

Both returned the pinned CPU sample's exact transcript and all 41 word intervals. All four export formats and process unload passed. Unflagged native execution produced one final stdout object and no progress events on stderr. These are example requests, not a statement about sustained performance or all languages; [packed Q8's official transcript gate is 26/28](packed-q8-b1-followup.md).

A second smoke test concatenated the same public fixture four times (102.72 s). Actual chunk ends were 32.2, 65.5, 97.3 and 102.72 s. Each emitted partial text; the final response supplied 164 timed words. One warm result took 0.568 s wall and 0.531 s engine. This tests the multi-chunk path, not four independent recordings. Local smoke screenshots and exports, if present, are ignored under `outputs/tui-progress-demo/` and `outputs/tui-demo/`; they are not release assets.

Search, audio seeking, a playlist, opt-in session history and translation are ideas, not current features. See [review priorities](repository-audit.md).
