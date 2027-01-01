# Nano Fast — engineering guide

[Setup](getting-started.md) · [Studio](tui.md) · [Benchmarks](benchmarks.md) · [Optimization graphs](optimization-results.md) · [Branch audit](branch-audit.md) · [Issue audit](repository-audit.md) · [Contributing](../CONTRIBUTING.md) · [License](licensing.md)

## Engineering overview

Nano Fast is a native C++20 batch-one ASR runtime with selectable CPU and CUDA backends. Nano Studio is a separate terminal client of the resident native JSONL API; the Python model implementation serves as a reference, not the optimized inference path.

| Read next | What it explains |
|---|---|
| [Linux setup](getting-started.md) | Build paths, compatible weights, selectors and CLI/API |
| [Benchmark method](benchmarks.md) | Matched measurements, scope and raw receipts |
| [CUDA portability](cuda-portability.md) | GPU selection, native and PTX targets, qualified kernel dispatch |
| [T4 qualification](t4-qualification.md) | Native dispatch counts, parity, matched throughput and boundary compatibility |
| [SM75 experiment](cuda-attention96-experiment.md) | Current CUDA-core optimization, experiments and parity |
| [Branch readiness](branch-audit.md) | Local branches, evidence status, integration plan |
| [Nano Studio](tui.md) | Resident progress, controls, exports, engine and wall RTFx |

## Follow one request

![Native request pipeline from audio through frontend, encoder, greedy decoder and alignment](assets/native-pipeline.svg)

[Reproducible diagram and chart generator](../scripts/render-doc-charts.py).

The frontend produces log-Mel features after decoding/resampling 16 kHz mono audio and selecting nonoverlapping ≤35 s segments. The decoder runs greedily per segment; optional alignment contributes the word intervals after transcription. The resident API keeps model assets loaded while accepting more requests.

| Layer | Source |
|---|---|
| Request/lifecycle | [main.cpp](../native/nano/main.cpp), [tui.py](../src/cohere_nano_fast/tui.py) |
| Model schema/load/CPU linear | [CMakeLists.txt](../native/nano/CMakeLists.txt), [tensors.jsonl](../native/nano/tensors.jsonl), [model.cpp](../native/nano/model.cpp), [Q8 packer](../benchmarks/pack_cuda_q8.py) |
| Frontend and segmentation | [audio.cpp](../native/nano/audio.cpp), [main.cpp](../native/nano/main.cpp) (nonoverlapping cuts at minimum-energy 100 ms windows in final 5 s) |
| Encoder and CUDA | [encoder.cpp](../native/nano/encoder.cpp), [cuda.cu](../native/nano/cuda.cu), [cuda_q8.cuh](../native/nano/cuda_q8.cuh), [SM75 projection tiles](../native/nano/cuda_q8_r4.cuh) |
| Decoder | [decoder.cpp](../native/nano/decoder.cpp), [cuda_q8_decoder.cuh](../native/nano/cuda_q8_decoder.cuh), [grouped prompt](../native/nano/cuda_sm75_prompt.cuh) |
| Alignment | [alignment.cpp](../native/nano/alignment.cpp) |
| Vulkan | [vulkan_gemm.cpp](../native/nano/vulkan_gemm.cpp), [shader sources](../native/nano/shaders/) |
| Studio instruments | [studio_instruments.py](../src/cohere_nano_fast/studio_instruments.py) |
| Python reference | [cli.py](../src/cohere_nano_fast/cli.py), [runtime.py](../src/cohere_nano_fast/runtime.py) |

Packed CUDA: per-segment 512-frame/512-token decoder bounds; per-layer cross-attention state, device-resident weights and graph reuse. No cross-chunk context. Whole-file PCM requires ~220 MiB/hour (16 kHz mono float32), plus read/resample buffers, retained alignment features and logits in timed modes. A controlled one-hour peak RAM result is not included in the current SM75 evidence.

## Backend boundaries

- **CPU:** native checkpoint weights and AVX2/FMA INT8 weight-only matrix-vector kernels for eligible single-row linears. OpenBLAS provides FP32 multi-row GEMM, ineligible single-row GEMV and thread control. The panel-packed multi-row kernels remain opt-in and distinct from the strict default.
- **Packed CUDA:** uses the source Q8_0 pack, 335 packed matrices, one device weight allocation and bounded per-chunk decoder buffers. CUDA is not the Python INT8 path.
- **SM75 experiment:** a cumulative fork of the packed CUDA path; a build flag and device qualification gate the default packed CUDA bundle; explicit process modes permit stock controls and unqualified experiments. See [the active branch record](cuda-attention96-experiment.md).
- **Vulkan:** experimental backend with independent state/fallback correctness gates. CPU direct-source Q8 is also a separate local experiment, not a shipped backend in this source tree.

## Verification and evidence

| Area | Entry point |
|---|---|
| Tensor / stage parity | [schema](../native/nano/schema.hpp.in), [native_parity.py](../benchmarks/native_parity.py), [check_cuda_q8.py](../benchmarks/check_cuda_q8.py) |
| UI / tooling | [test_tui.py](../tests/test_tui.py), [test_tooling.py](../tests/test_tooling.py) |
| Fixtures | [pinned audio manifest](../benchmarks/manifests/cohere-nano-local-28.json), [upstream sample outputs](../models/cohere-transcribe-2.0-nano/tests/samples.json) |
| Measurements | [raw runs](../benchmarks/runs/native/), [run ledger](../benchmarks/run-ledger.csv), [experiment log](../progress.md) |

## Engineering archive

Current branch: [SM75 throughput and correctness](cuda-attention96-experiment.md). The following historical records preserve different weight paths and benchmark scopes. Do not add their percentages to the current cumulative gain.

Dated, backend-specific records:

- [Checkpoint optimization report E1–E50](final-report.md), [initial architecture plan](architecture.md), [stage profiles](profile-analysis.md), [CPU packing](cpu-weight-packing.md), [grouped CPU Q8](cpu-grouped-q8.md).
- [Vulkan runtime](vulkan-runtime.md), [Vulkan queue](vulkan-optimization-queue.md), [SASS plan](cuda-sass-plan.md).
- CUDA entries [145](gpu-screen-145.md), [146](cuda-boundary-146.md), [147](cuda-cross-v-147.md), [148](cuda-boundary-overlap-148.md), [149](cuda-decoder-cache-write-149.md), [150](cuda-q8-150.md), [151–152 and ablations](packed-q8-b1-followup.md).
- [Asset preflight](optimization-preflight.md), [research review](research-review.md), [reverification](reverification-discrepancies.md), [findings](../findings.md), [historical plan](../task_plan.md).
- Generated historical media: [pipeline](../assets/readme/diagram.gif), [throughput](../assets/readme/evolution.gif), [intro](../assets/readme/ignition.gif), [renderer](../assets/readme-src/make_diagram.mjs).
