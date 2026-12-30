# Cohere Transcribe 2 Nano Fast

Native C++20 ASR for Linux/x86-64. OpenBLAS/AVX2 CPU, GTX 1650 Ti (SM75) CUDA and packed Q8_0, experimental Vulkan. No PyTorch or GGML in native inference.

[Setup](docs/getting-started.md) · [Nano Studio](docs/tui.md) · [Benchmarks](docs/benchmarks.md) · [Architecture & source map](docs/README.md) · [Issues](docs/repository-audit.md) · [License](docs/licensing.md)

![Nano Studio, Tokyo Night theme](docs/assets/nano-studio.png)

*Synthetic UI preview, not benchmark data.*

## Native runtime build and run

Install [dependencies and weights](docs/getting-started.md#before-you-build) first. CPU example:

```bash
cmake -S native/nano -B build/nano -G Ninja -DNANO_CUDA=OFF
cmake --build build/nano --target nano -j1
./build/nano/nano --device cpu --threads 6 --timing boundary input.wav
```

[Packed CUDA build and Q8 conversion](docs/getting-started.md#packed-cuda-q8) · [Resident JSONL API](docs/getting-started.md#resident-requests) · [Vulkan](docs/vulkan-runtime.md)

## Studio

```bash
python3 -m venv .venv/tui
.venv/tui/bin/python -m pip install 'textual>=8.2,<9'
./scripts/nano-studio --profile cpu --audio input.wav
```

Ctrl+R run · Ctrl+T theme · Ctrl+F focus · Ctrl+E export. Chunk-level partial transcription, measured engine/wall RTFx, final word timestamps, TXT/SRT/JSON/Markdown. [Controls and protocol](docs/tui.md).

## Published measurements

Target: i7-10750H, GTX 1650 Ti Mobile (4 GB, no Tensor Cores). B=1.

| Path / run | Workload | Warm wall RTFx | Exactness |
|---|---|---:|---|
| Packed CUDA Q8, [E151](benchmarks/runs/native/cuda-q8-151.jsonl) | One 25.68 s English clip, boundary | **200.71×** | Text + 41 intervals |
| Checkpoint CUDA, [E50](benchmarks/runs/native/native-pinned-cuda-ptrcache.jsonl) | 28 clips, text only | 112.35× | 28/28 transcripts |
| Checkpoint CPU, [E27](benchmarks/runs/native/native-pinned-cpu-gateup-samesession.jsonl) | 28 clips, text only; optional panel | 12.535× | 28/28 transcripts |

Latest recorded packed-Q8 corpus screen: **26/28** exact official transcripts (boundary mode). E151 is a single-clip median, not corpus throughput. E27/E50 are historical checkpoint-path records, not current packed-Q8 results. [Conditions, raw records and reproduction](docs/benchmarks.md).

## Scope

Nonoverlapping ≤35 s chunks; 24-layer encoder, four-layer greedy decoder; optional CTC/boundary alignment. Packed decoder workspace is bounded per chunk; whole-file host memory is not. [Implementation](docs/README.md#follow-one-request) · [Open correctness gates](docs/repository-audit.md)

Weights and audio fixtures are obtained separately. [Cohere model card](models/cohere-transcribe-2.0-nano/README.md) · [License and third-party attribution](docs/licensing.md).
