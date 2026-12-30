# Nano Studio

[Setup](getting-started.md) · [Benchmarks](benchmarks.md) · [Source map](README.md)

## Launch

Build and stage a [native backend](getting-started.md). Python ≥3.11:

```bash
python3 -m venv .venv/tui
.venv/tui/bin/python -m pip install 'textual>=8.2,<9'
./scripts/nano-studio --audio input.wav --theme tokyo-night
```

- `--profile cpu|cuda_q8|cuda|vulkan`; auto-selects packed CUDA if binary and pack exist.
- `--theme tokyo-night|matrix|chatgpt-dark`; Tokyo Night default.
- `--demo` selects the [public fixture](getting-started.md#before-you-build); Ctrl+R starts actual inference.
- Custom binary/model/pack: Advanced / local paths. Editable install: `pip install -e '.[tui]'`; `cohere-nano-tui --root /path/to/checkout`.

## Controls

| Key | Action | Key | Action |
|---|---|---|---|
| Ctrl+O | Browse | Ctrl+R | Run |
| Ctrl+X | Stop | Ctrl+U | Unload |
| Ctrl+E | Export | Ctrl+F | Focus/restore settings |
| Ctrl+T | Theme | Ctrl+Q | Quit |

110×40 recommended; 80×24 compact. Language/mode/timing changes reuse the resident process; binary/model/pack/backend/thread changes reload it. Stop unloads and prevents final export of partial text. TXT, SRT (timed result required), JSON and Markdown (transcript + notes); no overwrite.

## Dashboard

- Audio bar: completed decoded audio / total, at chunk boundaries.
- Engine RTFx: recent completed chunk intervals; final `audio_seconds / inference_s`.
- Wall RTFx: Run-to-response, including cold load. Final value independent of redraw.
- ETA: after ≥2 completed chunks; excludes final alignment/output.
- 343× gauge tick: visual reference, not measured or expected speed.

Progress rendering coalesces at up to 12 Hz. File-chunk previews, not token or microphone streaming. Final response reconciles text and word intervals; bar can reach 100% before alignment finishes.

## Native progress protocol

Older native binaries get an indeterminate bar and final result. Rebuild the chosen binary for `--progress`.

```bash
./build/nano-q8/nano --device cuda --threads 1 --cuda-q8 build/nano-q8/nano-q8.safetensors \
  --jsonl --progress
```

```json
{"audio":"input.wav","language":"en","mode":"verbatim","timing":"boundary","progress_id":"demo-01"}
```

stdout: one final JSON object per request. stderr: `NANO_PROGRESS ` + JSON, protocol `nano-progress-v1`.

- Process events: `load`, `ready`.
- Request events: `request_id`, `phase`, `native_elapsed_s`, `audio_total_s` when known, `audio_processed_s`, `chunk_index`, `chunk_count`, `chunk_start_s`, `chunk_end_s`.
- Phases: `read`, `audio_ready`, `features`, `encoder` (or combined `features_encoder`), `decoder`, `chunk_ready`, optional `alignment`, `output`. The combined phase can be emitted by a CUDA-enabled build even on CPU ([#7](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/issues/7)).
- `chunk_ready.text` contains private speech if the input is private. Do not publish raw stderr.

## Verification

2026-12-30, 10 no-weight [UI tests](../tests/test_tui.py) passed: progress, cancellation, themes, resize, fallback, exports and final-text reconciliation.

```bash
PYTHONPATH=src .venv/tui/bin/python -m unittest discover -s tests -p test_tui.py -v
```

Earlier native smoke, packed Q8, 25.68 s pinned English fixture:

| Request | Wall | Engine | Engine RTFx |
|---|---:|---:|---:|
| Cold | 1.352 s | 0.278 s | 92.4× |
| Warm | 0.185 s | 0.141 s | 182.6× |

Both matched saved text and 41 word intervals. Four exports and unload passed; unflagged stdout remained unchanged.

Multi-chunk smoke: fixture repeated 4× (102.72 s); ends 32.2, 65.5, 97.3, 102.72 s; 164 timed words; warm 0.568 s wall / 0.531 s engine. Not four independent recordings. [Corpus quality](packed-q8-b1-followup.md) remains 26/28 official text matches.

[Studio screenshot](assets/nano-studio.png) is a synthetic demonstration, not one of these smoke runs.
