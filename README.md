# Cohere Transcribe 2 Nano Fast

![Cohere Nano Fast — native speech recognition on consumer hardware](docs/assets/nano-fast-header.svg)

A standalone C++20 inference engine for Cohere Transcribe 2 Nano, optimized for batch-one multilingual transcription on Linux x86-64. Native CPU inference with AVX2/FMA acceleration and packed NVIDIA CUDA Q8_0 paths run without a Python inference runtime. Nano Studio supplies an interactive terminal front end, resident requests, audio-chunk progress and optional word timestamps.

[Quick start](#quick-start) · [Benchmarks](#measured-performance) · [Nano Studio](#nano-studio) · [Architecture](docs/README.md) · [Branch audit](docs/branch-audit.md) · [License](docs/licensing.md)

## Measured performance

![Matched SM75 CUDA comparison: 149.87× to 179.52× across 28 clips, and 225.31× to 239.14× on three clips versus the preceding optimized build](docs/assets/matched-throughput.svg)

The combined SM75 CUDA-core path achieved **+19.78%** warm wall throughput on GTX 1650 Ti Mobile (4 GiB) and **+7.50%** on Tesla T4 (15 GiB), each relative to its own matched stock packed-Q8 control on the 28-clip multilingual corpus. The controls and candidates in each run share weights, boundary mode, one host thread and the resident JSONL entry point. [T4 execution evidence](docs/t4-qualification.md).

| Measurement | Workload | Control → candidate | Status |
|---|---|---:|---|
| Packed CUDA, cumulative SM75 | 28 multilingual clips · 488.4 s | 149.87× → **179.52×** | 28/28 stock output identical |
| Packed CUDA, Tesla T4 | 28 multilingual clips · 488.4 s | 129.40× → **139.11×** | 28/28 stock output identical |
| Eight-row register blocking | 3 clips · 60.84 s | 225.31× → **239.14×** | Matched incremental screen |
| Historical CUDA E50, checkpoint | 28 clips · text only | 112.35× | 28/28 official text |
| Historical CPU E27, opt-in panels | 28 clips · text only | 12.535× | 28/28 official text; not strict stage parity |

A separate [same-pack T4 Tensor Core experiment](docs/t4-qualification.md#tensor-core-experiment-executed-but-slower) verified executed INT8 Tensor Core instructions, but was **13.92% slower in a one-clip screen**. It was not promoted or tested across the full corpus.

These are **different benchmark scopes**, not interchangeable headline numbers. Historical ~210× packed results were from a single 25.68 s English clip. The latest 28-clip result is a wider workload; the matched cumulative speedup, not an isolated absolute figure, is the performance claim. See the [benchmark guide](docs/benchmarks.md) for raw sample provenance, separate timing metrics and thermal controls.

**Correctness:** the SM75 path preserves stock text in text-only, boundary and CTC gates, and exact stock intervals in boundary, CTC and supplied-transcript alignment. Both packed paths still match only 26/28 official transcripts and 1/28 complete official boundary lists; stock parity is not independent accuracy. The combined path is the automatic default for the qualified GTX 1650 Ti and T4 products; other eligible NVIDIA GPUs use stock by default until independently qualified.

[**Reproduce the SM75 results**](docs/cuda-attention96-experiment.md#reproduction) · [Full optimization history](docs/optimization-results.md) · [Branch and release-readiness audit](docs/branch-audit.md)

## How it works

![Native pipeline from PCM and log-Mel features through a 24-block encoder and four-layer decoder; optional alignment returns words and timestamps](docs/assets/native-pipeline.svg)

Audio is normalized to mono 16 kHz and split into nonoverlapping segments of at most 35 seconds. The engine runs a 24-block encoder, four-layer greedy decoder and optional CTC or boundary alignment. Packed CUDA retains weights and decoder state on the GPU per request, including graph reuse. Chunking limits the device decoder workspace, but host memory still scales with recordings.

[Source map and data flow](docs/README.md#follow-one-request) · [Native runtime and compatibility](docs/getting-started.md)

## Quick start

Install the [native dependencies and compatible weight assets](docs/getting-started.md#before-you-build). The repository does not distribute the full weights or audio corpus.

### CPU, native x86-64

```bash
cmake -S native/nano -B build/nano -G Ninja -DCMAKE_BUILD_TYPE=Release -DNANO_CUDA=OFF
cmake --build build/nano --target nano -j1
./build/nano/nano --device cpu --threads 6 --timing boundary input.wav
```

### CUDA, portable packed Q8

Use an existing compatible pack from [the setup guide](docs/getting-started.md#packed-cuda-q8). The default build contains SM75 native code and forward-compatible compute75 PTX. Runtime dispatch automatically selects the qualified optimized path or the stock baseline.

```bash
cmake -S native/nano -B build/nano-portable -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DNANO_CUDA=ON -DNANO_CUDA_FP32=ON -DNANO_VULKAN=OFF \
  -DNANO_CPU_GROUPED_Q8=OFF
cmake --build build/nano-portable --target nano -j1
OPENBLAS_NUM_THREADS=1 ./build/nano-portable/nano \
  --device cuda --threads 1 --cuda-q8 build/nano-q8/nano-q8.safetensors \
  --language en --mode verbatim --timing boundary input.wav
```

Stock CPU/CUDA and experimental Vulkan are described in [setup](docs/getting-started.md); native [resident JSONL API](docs/getting-started.md#resident-requests) is available for integrations. See [NVIDIA CUDA portability](docs/cuda-portability.md) for capability eligibility, explicit device selection, architecture targets and stock/experimental mode controls. Runtime speed and correctness remain hardware-qualified, not universal.

## Nano Studio

![Nano Studio terminal demo: decoded audio chunks, audio progress, RTFx and three palettes](docs/assets/nano-studio-demo.gif)

*Illustrative UI animation, not a measured benchmark.* [Static preview](docs/assets/nano-studio-demo.png) · [Render source](scripts/render-studio-demo.py)

```bash
python3 -m venv .venv/tui
.venv/tui/bin/python -m pip install 'textual>=8.2,<9'
./scripts/nano-studio --profile cpu --audio input.wav
```

- **Ctrl+R** Run · **Ctrl+T** Theme · **Ctrl+F** Focus · **Ctrl+E** Export
- Resident engine, decoded chunk previews, engine/wall RTFx, final word intervals.
- TXT, SRT, JSON and Markdown export. [Controls, profiles and progress protocol](docs/tui.md).

## Research & implementation

| Guide | Purpose |
|---|---|
| [Architecture & source map](docs/README.md) | Follow frontend, model, encoder, decoder and alignment implementation. |
| [T4 qualification](docs/t4-qualification.md) | Matched evidence, actual kernel dispatch and outstanding boundary portability. |
| [CUDA portability](docs/cuda-portability.md) | Device/architecture selection, optimized default policy and qualification gates. |
| [SM75 experiment](docs/cuda-attention96-experiment.md) | Matched measurements, exactness gates, hardware evidence and rejected directions. |
| [Branch audit](docs/branch-audit.md) | Local branch states, integration dependencies, independent alternatives and release gates. |
| [Benchmark methodology](docs/benchmarks.md) | Timing definitions, pinned workloads, artifact verification and reproduction. |
| [Optimization archive](docs/optimization-results.md) | Historical CPU and CUDA changes with measured contributions. |
| [Repository audit](docs/repository-audit.md) | Issue status, coverage and outstanding limits. |

[Cohere model card](models/cohere-transcribe-2.0-nano/README.md) · [Contributing](CONTRIBUTING.md) · [License and third-party attribution](docs/licensing.md)

This is an independently developed inference engine; see the linked model and code licenses for their respective terms.
