# Cohere Transcribe 2 Nano Fast

Standalone local runtime experiments for **Cohere Transcribe 2 Nano**. The
first target is a six-core Intel i7-10750H laptop with AVX2 and a GTX 1650 Ti
Mobile (Turing, 4 GB VRAM). CPU inference is the primary path, with Vulkan and
native CUDA C++ as optional GPU lanes. A CUDA 13.4 compiler and device probe
both succeeded locally; CUDA-enabled PyTorch is unnecessary for custom kernels.
The included Transformers path is the correctness/reference path. CrispASR's
Q8_0 CPU and Vulkan paths provide executable baselines; the optimization target
is a compact architecture-specific runtime that does not require GGML. That
runtime now exists under [`native/nano/`](native/nano/); see Results below and
[`docs/final-report.md`](docs/final-report.md) for the full measured record.

![Sound becomes signal becomes speed — ignition sequence from the from-scratch JavaScript video sample](assets/readme/ignition.gif)

## The story in 30 seconds

1. **Exactness is the gate.** 28/28 corpus transcripts verbatim-exact, word
   timestamps preserved — a speedup that changes a word does not count.
2. **Profile first, ceiling second, hypothesis third.** Every experiment ran
   interleaved A/B measurements against a measured hardware ceiling.
3. **The library usually wins; physics always wins.** Custom kernels that
   lost were rejected with evidence, not kept on hope (see Entries 123–128 in
   [`progress.md`](progress.md)).
4. **Result:** 2.1× realtime → **112.35× realtime** on a 4 GB laptop GPU with
   no tensor cores, at a sustained 49 W power cap.

<details>
<summary><b>Contents</b></summary>

- [At a glance](#at-a-glance)
- [Results](#results-pinned-28-clip-corpus-aggregate-rtfx-all-exact)
- [How it works (visual tour)](#how-it-works-visual-tour)
- [Build & run (native runtime)](#native-runtime-build-and-run)
- [Documentation map](#documentation-map)
- [Acknowledgements](#acknowledgements) · [License](#license)

</details>

## At a glance

| | |
|---|---|
| Target machine | Intel i7-10750H (6 cores, AVX2) · GTX 1650 Ti Mobile, 4 GB |
| Model | Cohere Transcribe 2 Nano (weights not vendored — see Build) |
| Quality gate | 28/28 transcripts exact · word timestamps preserved |
| Best result | **112.35 RTFx** (CUDA) · 12.535 RTFx (CPU, same-session bracket) |
| Power ceiling | 49 W sustained (~1500–1620 MHz) — part of every number below |
| Reference | CrispASR Q8_0 Vulkan ≈ 25.68 RTFx on the same corpus |

## Current implementation

- Keeps the official Cohere Transformers model and processor as the accuracy
  reference.
- Runs the standalone native runtime in [`native/nano/`](native/nano/), which
  loads Safetensors directly (no GGML, no PyTorch): OpenBLAS SGEMM on CPU with
  int8×int8 AVX2 matvecs for single-token decoding (panel-packed GEMM opt-in
  via `NANO_PANEL=1`; strict FP32 parity is the default), and an optional
  custom CUDA lane (cuBLASLt GEMMs, device-resident encoder, int8 warp GEMV).
  Every speed claim is gated on exact transcripts: the pinned 28-clip corpus
  is 28/28 verbatim-exact in all three timestamp modes.
- Runs a single model process for all inputs, uses `eval()` and
  `torch.inference_mode()`, and pins CPU intra-op threads instead of repeatedly
  starting a model process for each audio chunk.
- CPU `--int8` dynamically quantizes eligible Linear layers, leaving the
  FastConformer convolution stack in FP32. This is only a comparison path;
  it may lose speed on AVX2 CPUs and does not replace a native quantized kernel.
- The Transformers reference CLI selects FP16 on Turing and BF16 on supported
  newer GPUs. `--compile` is optional and aimed at repeated, similarly sized
  clips.
- Reports steady-state RTFx after loading the model. Model download and startup
  are not included in inference timing.
- Existing word-level timestamps are required functionality and must be
  preserved by optimized runtimes. Cohere also provides an 80 ms CTC timing
  path and standalone forced alignment; evaluate each mode separately.

## Results (pinned 28-clip corpus, aggregate RTFx, all exact)

| Runtime | RTFx |
|---|---|
| Native CPU, first build | 2.109 |
| Native CPU, optimized (E27 same-session bracket) | 12.535 |
| CrispASR Q8_0 Vulkan (reference) | ~25.68 |
| Native CUDA, final (E50) | **112.35** |

![Throughput evolution chart: corpus RTFx climbing from 2.109 through GPU milestones 23.9, 40.6, 56.5, 70.2, 98.2 to 112.35](assets/readme/evolution.gif)

*The climb, step by step — every kept milestone landed only after winning its
in-session A/B (session aggregates; in-session ratios decided every keep).*

Full experiment-by-experiment record (kept E1–E50, rejected candidates with
evidence, sustained-power ceiling analysis): [`docs/final-report.md`](docs/final-report.md).
Per-run ledger: [`benchmarks/run-ledger.csv`](benchmarks/run-ledger.csv).

## How it works (visual tour)

```text
audio ─► log-Mel ─► encoder ×24 blocks ─► decoder token loop ─► words + timestamps
                      │                        │
        CUDA: stays resident on device         └─ int8 weights streamed once per token
```

![JavaScript-generated diagram: audio waveform flows into a log-Mel spectrogram, a 24-layer encoder stack, then exact words with timestamps; followed by animated RTFx speed bars](assets/readme/diagram.gif)

*Animated diagram generated with JavaScript ([`assets/readme-src/make_diagram.mjs`](assets/readme-src/make_diagram.mjs)) —
pipeline flow first, then the speed bars. No video frames were reused.*

- **CPU lane** — OpenBLAS SGEMM for batched shapes, int8×int8 AVX2 matvec for
  single-token decoding, flash-style online-softmax attention.
- **CUDA lane** — cuBLASLt GEMMs on pre-transposed weights with stabilized
  per-shape algo selection, a device-resident encoder (no host round-trips
  per block), norm-folded int8 warp GEMVs, and fused decoder attention.
- **The ceiling is physical** — sustained clocks cap at ~49 W on the target
  laptop; the final report measures exactly where the remaining gap lives.

## Native runtime build and run

For the GTX 1650 Ti and the local Q8_0 GGUF, see the
[packed CUDA engine and one-time packing command](docs/cuda-q8-150.md).
Use `--device cuda --cuda-q8 build/nano-q8/nano-q8.safetensors` with the new
build. This opt-in path has separate correctness evidence. The throughput
records above belong to the earlier runtime.

Current packed-Q8 validation: **26/28** exact official reference transcripts
on the pinned fixtures; see the [batch-one follow-up](docs/packed-q8-b1-followup.md)
for the latest single-clip timing, accuracy caveats and scratch-only experiments.

Dependencies: CMake/Ninja, OpenBLAS, libsndfile, libsamplerate, FFTW3f, ICU,
nlohmann-json (via pkg-config). Optional: CUDA 12.8+ for the GPU lane.

```bash
# CPU build (default lane; int8 matvec on)
cmake -S native/nano -B build/nano -G Ninja
cmake --build build/nano -j

# CUDA build (sm_75 target laptop GPU; add -DNANO_CUDA=OFF for CPU-only)
cmake -S native/nano -B build/nano-cuda -G Ninja -DNANO_CUDA=ON
cmake --build build/nano-cuda -j

./build/nano/nano --device cpu --threads 6 meeting.wav
./build/nano-cuda/nano --device cuda --threads 6 meeting.wav
./build/nano/nano --device cpu --threads 6 --timestamps boundary meeting.wav
./build/nano/nano --device cpu --threads 6 --jsonl   # resident server mode
```

Model weights are not vendored in this repo; place the official Cohere
Transcribe 2 Nano Safetensors checkpoint under `models/` (see
`pyproject.toml` / model card for download) or point `--model` at it.

<details>
<summary><b>Reference path (Python / Transformers) — install &amp; run</b></summary>

## Install

These packages are for the Transformers reference path. A future custom CUDA
kernel path can use CUDA C++ without installing CUDA-enabled PyTorch.

Use a clean environment and install a Transformers build that includes
`cohere_asr_v2` (the model card currently points to the Transformers main
branch). Choose a PyTorch wheel that matches the local CUDA driver if using GPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[torch]'
python -m pip install 'transformers @ git+https://github.com/huggingface/transformers'
```

## Run

```bash
cohere-nano-fast --hardware
cohere-nano-fast meeting.wav --device cpu --threads 6
cohere-nano-fast meeting.wav --device cpu --threads 6 --int8
cohere-nano-fast meeting.wav --device cpu --threads 6 --timestamps
cohere-nano-fast meeting.wav --device cuda --benchmark 5
```

The first run downloads the model from Hugging Face. For offline use, prefetch
the model once, then use `--local-files-only`.

To check local transcripts against the official checkpoint with the available
independent PyTorch reference (system Python on this machine; this does not
check timestamps):

```bash
env -u LD_LIBRARY_PATH python benchmarks/reference_corpus_check.py --threads 4
```

</details>

<details>
<summary><b>Research notes — next stages &amp; known limitations (historical record)</b></summary>

## Next optimization stages

1. Use the recorded same-machine CrispASR Q8_0 CPU/Vulkan baselines on the
   pinned corpus and continue the minimal standalone CPU runtime in
   [`native/nano/`](native/nano/) toward explicit AVX2/FMA dispatch and
   quantized kernels. Compare official F16 and quantized formats without
   making GGML a runtime dependency; the native runtime currently has no
   recorded corpus benchmark or parity record.
2. Profile the actual FastConformer encoder and autoregressive decoder. Build
   kernels for measured hotspots such as subsampling/convolution, attention
   projections, gated MLP, normalization, decoder steps, and memory movement.
   Keep a scalar reference and apply quantization only within declared quality
   gates.
3. Evaluate optional compact Vulkan and native CUDA C++ paths on the GTX 1650
   Ti. The packaged CrispASR Vulkan path already ran about 3.7x faster than its
   CPU path on one 9.96-second clip; extend that result across the corpus
   before claiming a general speedup. Include transfers, dispatch, compilation,
   and pipeline-cache costs. Keep the CPU binary independent of GPU libraries.
   FP8 Tensor Core execution is unavailable on this Turing GPU.
4. For batches of files, measure duration buckets and persistent batching. Batch
   throughput and single-clip latency are different targets.

## Known limitations

The checked environment has CPU-only PyTorch 2.14.0 and Transformers 5.5.4;
that Transformers install does not recognize `cohere_asr_v2` when loading the
local checkpoint. CrispASR's independent checkpoint-based PyTorch reference
does run against the official Safetensors and exactly matched the verbatim
transcripts on all 28 pinned clips in [`benchmarks/runs/`](benchmarks/runs/).
Python 3.12.13 is available for an isolated runtime
environment. The NVIDIA driver is loaded and Vulkan enumerates the GTX 1650 Ti
and Intel UHD GPU. CrispASR 0.8.57+vulkan is installed in the project `.venv`,
with the CLI and C++ development files under `third_party/`. One local Q8_0
transcription passed on the CPU and GTX 1650 Ti Vulkan paths, including a C++
session-ABI caller; these are smoke checks, not benchmarks. Separate
pinned-corpus text-only CrispASR CPU and Vulkan runs are recorded under
[`benchmarks/runs/`](benchmarks/runs/) (aggregate RTFx approximately 11.0 on
CPU and approximately 25.7 on Vulkan). PyTorch CUDA is unavailable.
The official Safetensors, CSTR Q8_0 GGUF, and 28 bundled reference audio clips
are present. Their hashes match the bundled manifest at
`benchmarks/manifests/cohere-nano-local-28.json`; this corpus differs from
CrispASR's pinned set. The available 8 GB is sufficient for the current benchmark and the planned
targeted standalone CPU/Vulkan/CUDA builds on this machine; preserve build and
compiler caches and monitor free space. CrispASR's 12 GB handoff figure is
conservative guidance, not a blocker. The 28-clip pinned reference corpus has
recorded CrispASR CPU/Vulkan text-only runs and the recorded torch-reference
transcript check described above; the native runtime's own pinned-corpus
records (28/28 exact, CPU and CUDA lanes) are under
[`benchmarks/runs/native/`](benchmarks/runs/native/) and summarized in
[`docs/final-report.md`](docs/final-report.md). A quick three-clip Vulkan batch checked word-boundary and
CTC timing against an external timestamped-ASR reference; human-annotated timing
accuracy and forced-alignment quality remain unverified. On one
9.96-second Q8_0 clip, a warmed same-process comparison measured 0.23 s on
Vulkan versus 0.84 s on CPU after discarding the first call; both outputs
matched the bundled verbatim reference.

</details>

## Documentation map

| Document | Contents |
|---|---|
| [`docs/final-report.md`](docs/final-report.md) | Full measured record: experiments E1–E50, corpus tables, ceilings |
| [`docs/vulkan-runtime.md`](docs/vulkan-runtime.md) | Vulkan lane: architecture, kernels, toggles, measured results, iteration protocol |
| [`docs/profile-analysis.md`](docs/profile-analysis.md) | Stage/operation profiling behind the kept optimizations |
| [`docs/architecture.md`](docs/architecture.md) | Model structure and local-hardware plan |
| [`docs/research-review.md`](docs/research-review.md) | Repository findings, timestamp modes, recommendations |
| [`docs/optimization-preflight.md`](docs/optimization-preflight.md) | Checked assets, runtime gates, staged research plan |
| [`benchmarks/run-ledger.csv`](benchmarks/run-ledger.csv) | Per-run experiment ledger (every timed run) |
| [`progress.md`](progress.md) | Entry-by-entry experiment log, 1–128+ |

## Acknowledgements

- **Cohere** — the Transcribe 2 Nano model, its processor/tokenizer, and the
  official Transformers `cohere_asr_v2` reference implementation used here as
  the correctness baseline. Model weights are not redistributed by this
  repository; obtain them from the official model card under Cohere's terms.
- **CrispASR** — the independent Q8_0 CPU/Vulkan runtime used as an executable
  baseline for the same-session comparisons.
- **Libraries** — OpenBLAS (SGEMM/SGEMV), FFTW3 (log-Mel frontend),
  libsndfile and libsamplerate (audio I/O and resampling), ICU (Unicode text
  handling), and nlohmann/json.
- **Omni by Neurawaves** — the programmatic motion/video engine used to render
  the explainer videos and create the video poster.
- **Evaluation corpora** — the pinned 28-clip corpus and its manifests under
  `benchmarks/manifests/`; corpus audio itself is not vendored in this repo.
- Measurement hardware: Intel i7-10750H + NVIDIA GTX 1650 Ti Mobile laptop,
  on which every number in `docs/final-report.md` was recorded.

## License

[MITNC-1.0](LICENSES/LicenseRef-MITNC-1.0.txt) applies only to the
project-owned contributions listed in the [license scope](docs/licensing.md).
Those portions are source-available, not OSI open source. Earlier
[MIT permissions](LICENSES/MIT.txt) remain in effect. Other project-owned
code previously under MIT and outside that scope stays under MIT.
Third-party code and model materials, benchmarks, and media are not
relicensed by this change; see the [attributions](docs/licensing.md#third-party-material-and-other-exclusions).
