# Cohere Transcribe 2 Nano Fast

![Nano Fast: native C++20 ASR for Linux x86-64, OpenBLAS/AVX2, GTX 1650 Ti CUDA Q8_0 INT8, resident JSONL, chunk progress and word timestamps](docs/assets/nano-fast-header.svg)

[Setup](docs/getting-started.md) · [Nano Studio](docs/tui.md) · [Benchmarks](docs/benchmarks.md) · [Architecture & source map](docs/README.md) · [Issues](docs/repository-audit.md) · [License](docs/licensing.md)

## Native runtime build and run

Install [dependencies and weights](docs/getting-started.md#before-you-build) first. CPU example:

```bash
cmake -S native/nano -B build/nano -G Ninja -DNANO_CUDA=OFF
cmake --build build/nano --target nano -j1
./build/nano/nano --device cpu --threads 6 --timing boundary input.wav
```

[Packed CUDA build and Q8 conversion](docs/getting-started.md#packed-cuda-q8) · [Resident JSONL API](docs/getting-started.md#resident-requests) · [Vulkan](docs/vulkan-runtime.md)

## Studio

![Nano Studio synthetic terminal demo: decoded chunks, audio progress, RTFx and three palettes](docs/assets/nano-studio-demo.gif)

*Synthetic UI demo, not a benchmark.* [Static preview](docs/assets/nano-studio-demo.png) · [Render script](scripts/render-studio-demo.py).

```bash
python3 -m venv .venv/tui
.venv/tui/bin/python -m pip install 'textual>=8.2,<9'
./scripts/nano-studio --profile cpu --audio input.wav
```

Ctrl+R run · Ctrl+T theme · Ctrl+F focus · Ctrl+E export. Chunk-level partial transcription, measured engine/wall RTFx, final word timestamps, TXT/SRT/JSON/Markdown. [Controls and protocol](docs/tui.md).

## Published results

| Engine / record | Workload | Warm wall RTFx |
|---|---|---:|
| CPU E27, opt-in panel tier (representative) | 28 clips, text only, 6 threads | 12.535× |
| CPU E28, later opt-in panels + attention | same corpus, two sessions | 10.742–12.399× |
| CUDA E50, checkpoint path | 28 clips, text only, 6 host threads | 112.35× |
| CUDA packed Q8 E151 | One 25.68 s English clip, boundary, 1 host thread | **200.71×** |

E27/E28/E50: 28/28 exact transcripts. E151: saved transcript + 41 word intervals; separate packed corpus screen 26/28 official transcripts. CPU default strict-parity corpus timing remains unmeasured.

[**CPU/CUDA optimization graphs and measured contributions**](docs/optimization-results.md) · [Benchmark protocol](docs/benchmarks.md).

## Scope

Nonoverlapping ≤35 s chunks; 24-layer encoder, four-layer greedy decoder; optional CTC/boundary alignment. Packed decoder workspace is bounded per chunk; whole-file host memory is not. [Implementation](docs/README.md#follow-one-request) · [Open correctness gates](docs/repository-audit.md)

Weights and audio fixtures are obtained separately. [Cohere model card](models/cohere-transcribe-2.0-nano/README.md) · [License and third-party attribution](docs/licensing.md).
