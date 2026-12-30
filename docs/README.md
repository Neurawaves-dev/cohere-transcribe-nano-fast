# Documentation and source map

[Project home](../README.md) · [Setup](getting-started.md) · [Nano Studio](tui.md) · [Benchmarks](benchmarks.md) · [Contributing](../CONTRIBUTING.md)

## Find the right guide

| Question | Read this |
|---|---|
| What do I install, and which weights do I need? | [Getting started](getting-started.md): CPU, standard CUDA, packed CUDA Q8, optional reference runner. |
| How do I see progress or save timed subtitles? | [Nano Studio](tui.md): launch, controls, progress protocol, export and smoke evidence. |
| What does “112×” mean? How accurate is packed Q8? | [Measuring batch-one transcription](benchmarks.md): timing boundaries, parity definitions, raw data and reproduction. |
| How is the packed path implemented? | [Native Q8 design](cuda-q8-150.md), then the [batch-one validation and rejected candidates](packed-q8-b1-followup.md). |
| Where should the next engineering effort go? | [Repository audit and work queue](repository-audit.md), then the [contribution gates](../CONTRIBUTING.md). |
| What can I redistribute? | [Licensing and attribution](licensing.md) explains per-file scope and upstream exclusions. |

## Follow one request

1. **Enter.** [`main.cpp`](../native/nano/main.cpp) parses CLI or newline-delimited JSON, configures the backend and loads a model once. Studio [`tui.py`](../src/cohere_nano_fast/tui.py) is a client of this same interface, not a second inference implementation.
2. **Load.** [`model.cpp`](../native/nano/model.cpp) checks the model/processor contracts and either reads the standard checkpoint or validates the native Q8 pack. [`CMakeLists.txt`](../native/nano/CMakeLists.txt), [`cuda.cmake`](../native/nano/cuda.cmake) and [`tensors.jsonl`](../native/nano/tensors.jsonl) define the build switches, SM target and tensor schema. The [packer](../benchmarks/pack_cuda_q8.py) is a one-time conversion.
3. **Read and split.** [`audio.cpp`](../native/nano/audio.cpp) reads the local recording, mixes channels to mono and resamples to 16 kHz. The [chunker](../native/nano/main.cpp) chooses a low-energy 100 ms window within the last five seconds of each full 35 s window. No overlapping decode, whole-file attention or cross-chunk decoder cache.
4. **Encode.** The frontend and [24-block encoder](../native/nano/encoder.cpp) turn each segment into frame states. On supported CUDA paths, [device frontend/encoder routines](../native/nano/cuda.cu) keep these states resident; the [packed projections](../native/nano/cuda_q8.cuh) preserve the source GGUF codes/scales and change the arithmetic. Separate [Vulkan dispatch](../native/nano/vulkan_gemm.cpp) uses its own kernels.
5. **Decode.** [`decoder.cpp`](../native/nano/decoder.cpp) handles prompt and greedy text generation. The [packed CUDA decoder](../native/nano/cuda_q8_decoder.cuh) uses four decoder layers, per-layer cross-attention state and a fixed arena. Its 512 source-frame and 512 total token-position bounds are per segment, **not** file-duration limits.
6. **Align and return.** [`alignment.cpp`](../native/nano/alignment.cpp) scores selected CTC classes and optionally refines word boundaries. The request loop combines segment text, performs requested alignment and emits final JSON. Optional progress on stderr exposes chunk text earlier without making it final.

**What about a one-hour file?** Decoder KV storage in packed CUDA doesn't grow with the entire hour: the model handles one bounded segment at a time. Host memory is different. The reader materializes PCM for the whole recording; just the final 16 kHz mono float waveform takes about **220 MiB per hour**, before decoding buffers. In timestamp modes the current code also retains per-chunk alignment inputs and builds selected-class logits. Memory can therefore grow with duration and transcript content. No one-hour peak-RAM or time guarantee has been established.

## Where tests and evidence live

| Area | Entry points |
|---|---|
| Native tensor contracts and stage checks | [Schema](../native/nano/schema.hpp.in) · [stage parity helper](../benchmarks/native_parity.py) · [packed-Q8 checks](../benchmarks/check_cuda_q8.py) · [tooling unit tests](../tests/test_tooling.py) |
| Studio CLI and behavior | [Launcher](../scripts/nano-studio) · [tachometer and palettes](../src/cohere_nano_fast/studio_instruments.py) · [package metadata](../pyproject.toml) · [no-weights tests](../tests/test_tui.py) |
| Correctness fixtures | [Pinned identities and hashes](../benchmarks/manifests/cohere-nano-local-28.json) · [upstream transcripts and timestamps](../models/cohere-transcribe-2.0-nano/tests/samples.json) |
| Benchmark provenance | [Measurement guide](benchmarks.md) · [run ledger](../benchmarks/run-ledger.csv) · [native raw runs](../benchmarks/runs/native/) |
| Python reference | [CLI](../src/cohere_nano_fast/cli.py) · [runtime](../src/cohere_nano_fast/runtime.py) · [upstream model card](../models/cohere-transcribe-2.0-nano/README.md) |

## Engineering archive

Treat the documents below as dated records of **their** builds and experiments. Earlier plans and historical machine paths are not current setup requirements.

- **Checkpoint-derived runtime:** [optimization report, E1–E50](final-report.md), [stage profiles](profile-analysis.md), [historical architecture plan](architecture.md), [CPU packing](cpu-weight-packing.md), [grouped CPU experiments](cpu-grouped-q8.md).
- **GPU backends:** [Vulkan implementation](vulkan-runtime.md), [Vulkan queue](vulkan-optimization-queue.md), [SASS planning notes](cuda-sass-plan.md), [boundary patch expansion](gpu-screen-145.md), [boundary chain](cuda-boundary-146.md), [cross-V](cuda-cross-v-147.md), [boundary overlap](cuda-boundary-overlap-148.md), [decoder cache writes](cuda-decoder-cache-write-149.md), [packed Q8](cuda-q8-150.md).
- **Research and decisions:** [preflight and asset inventory](optimization-preflight.md), [research review](research-review.md) **with its** [reverification notes](reverification-discrepancies.md), [experiment log](../progress.md), [findings](../findings.md) and [historical plan](../task_plan.md).
- **Original visual tour:** [pipeline animation](../assets/readme/diagram.gif), [throughput history](../assets/readme/evolution.gif), [opening animation](../assets/readme/ignition.gif) and [diagram renderer](../assets/readme-src/make_diagram.mjs).
