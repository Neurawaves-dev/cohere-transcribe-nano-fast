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

## Published measurements

Target: i7-10750H, GTX 1650 Ti Mobile (4 GB, no Tensor Cores). B=1.

![Historical checkpoint-path warm wall RTFx: initial CPU 2.109×, E27 CPU 12.535×, E50 CUDA 112.35×; 28 text-only clips, all 28 exact](docs/assets/checkpoint-throughput.svg)

[CPU baseline](benchmarks/runs/native/native-pinned-cpu.jsonl) · [E27](benchmarks/runs/native/native-pinned-cpu-gateup-samesession.jsonl) · [E50](benchmarks/runs/native/native-pinned-cuda-ptrcache.jsonl)

Packed Q8 [E151](benchmarks/runs/native/cuda-q8-151.jsonl): **200.71×** warm wall median (127.944 ms), one 25.68 s English clip, boundary mode, six warm requests, one host thread; text + 41 intervals matched. Separate packed-Q8 corpus screen: **26/28** exact official transcripts. [Benchmark conditions and reproduction](docs/benchmarks.md).

## Scope

Nonoverlapping ≤35 s chunks; 24-layer encoder, four-layer greedy decoder; optional CTC/boundary alignment. Packed decoder workspace is bounded per chunk; whole-file host memory is not. [Implementation](docs/README.md#follow-one-request) · [Open correctness gates](docs/repository-audit.md)

Weights and audio fixtures are obtained separately. [Cohere model card](models/cohere-transcribe-2.0-nano/README.md) · [License and third-party attribution](docs/licensing.md).
