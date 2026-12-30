# Cohere Transcribe 2 Nano Fast

**Transcribe a recording locally, one file at a time.** A C++20 runtime for Cohere Transcribe 2 Nano, with a terminal studio for watching speech turn into text. Run on an AVX2 laptop CPU or a GeForce GTX 1650 Ti. Native inference needs neither PyTorch nor GGML.

[Get started](docs/getting-started.md) · [Nano Studio](docs/tui.md) · [Performance & evidence](docs/benchmarks.md) · [Code & documentation map](docs/README.md) · [Contribute](CONTRIBUTING.md)

![Nano Studio in the Tokyo Night palette, with local file settings, a two-rate tachometer and transcript pane](docs/assets/nano-studio.png)

*Interface preview with a synthetic demo. No inference was timed for this image.*

## Choose a path

| I want to… | Start here |
|---|---|
| Transcribe a file without a GPU | [Build the CPU CLI](docs/getting-started.md#cpu) with the official checkpoint. Request plain text or word timestamps. |
| Use the GTX 1650 Ti's CUDA cores | [Build the packed Q8 backend](docs/getting-started.md#packed-cuda-q8). It was designed for a 4 GB SM75 laptop GPU without Tensor Cores. |
| Watch a file transcribe and export subtitles | [Open Nano Studio](docs/tui.md). Inspect partial text, word times and speed, write session notes, then export locally. |
| Integrate or review the engine | [Send a JSONL request](docs/getting-started.md#resident-requests) or [follow one request through the source](docs/README.md#follow-one-request). |

## Native runtime build and run

From the checkout root on Linux, install the [build dependencies and model assets](docs/getting-started.md#before-you-build). A clone includes the model *configuration and tokenizers*, not weights or recordings. For the CPU example, put the official `model.safetensors` next to the tracked config in `models/cohere-transcribe-2.0-nano/`, then run:

```bash
cmake -S native/nano -B build/nano -G Ninja -DNANO_CUDA=OFF
cmake --build build/nano --target nano -j1
./build/nano/nano --device cpu --threads 6 --language en --timing boundary meeting.wav
```

Replace `meeting.wav` with your file. The result is JSON: `text` is the transcript, and `chunks` contains **word intervals** in seconds when timing is enabled. To see the same inference interactively:

```bash
python3 -m venv .venv/tui
.venv/tui/bin/python -m pip install 'textual>=8.2,<9'
./scripts/nano-studio --profile cpu --audio meeting.wav
```

Press **Ctrl+R** to start and **Ctrl+T** to cycle Tokyo Night, Matrix and ChatGPT Dark. The tachometer shows measured engine and wall speeds; the progress bar advances with decoded audio. Partial segment text appears before the final word times. Run another file without unloading to reuse the engine. Use `--demo` instead of `--audio meeting.wav` if the [public demo recording](docs/getting-started.md#before-you-build) is installed. This is progressive **file** transcription, not live microphone input.

## What the measurements show

| Weight path and workload | Observed result | What was checked |
|---|---|---|
| Checkpoint-based CUDA, E50 · 28 clips, text only | **112.35×** aggregate warm wall RTFx | 28/28 verbatim transcripts matched the pinned official outputs. [Raw run](benchmarks/runs/native/native-pinned-cuda-ptrcache.jsonl) |
| Checkpoint-based CPU, E27 · same corpus, text only | **12.535×** aggregate warm wall RTFx | 28/28 text matches with the optional panel path; this is not a timing for the default strict CPU configuration. [Raw run](benchmarks/runs/native/native-pinned-cpu-gateup-samesession.jsonl) |
| Packed CUDA Q8 · 28 clips, boundary timing | **26/28** exact official transcripts | French and Mandarin each had one mismatch. Not a throughput result or a word-error rate. [Validation record](docs/packed-q8-b1-followup.md) |

Hardware: Intel i7-10750H and GTX 1650 Ti Mobile. The [historical report](docs/final-report.md) documents a roughly 49 W sustained GPU ceiling on that laptop. **RTFx = audio duration ÷ elapsed time**; 100× means ten seconds of audio per 0.1 seconds of processing. A warm packed-Q8 screen reached 200.71× on **one** 25.68 s English clip. It is not a corpus average, a cold-start figure, or a sustained guarantee. [How to reproduce and compare measurements](docs/benchmarks.md).

## Under the hood

```text
file → 16 kHz mono → chunks of ≤35 s → log-Mel → 24-block encoder
                                                        │
                                         4-layer greedy decoder
                                                        │
                                     partial text per decoded chunk
                                                        │
                             final text + optional CTC/boundary word times
```

The CPU path uses OpenBLAS for matrix products and AVX2/FMA where available. Packed CUDA reuses device weights and decoder workspaces; encoder projections use packed integer dot products on CUDA cores. Bounded per-chunk device state does **not** imply constant host memory for a long file. [Runtime and memory map](docs/README.md#follow-one-request) · [Optional Vulkan backend](docs/vulkan-runtime.md) · [Animated pipeline](assets/readme/diagram.gif)

## Project and licensing

Cohere provides the [model, reference transcripts and tokenizers](models/cohere-transcribe-2.0-nano/README.md). CrispASR supplies an independent comparison runtime; the native engine does not link to it. The original visual tour uses Omni by Neurawaves; its [performance animation](assets/readme/evolution.gif) illustrates the historical checkpoint results, not packed Q8.

This is an independent runtime project. [License and attribution](docs/licensing.md) identifies the exact project-owned portions covered by the source-available MITNC-1.0 terms, earlier MIT grants, and third-party exclusions. Model materials, data and media retain their own terms.
