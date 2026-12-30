# Architecture and source map

[Setup](getting-started.md) · [Studio](tui.md) · [Benchmarks](benchmarks.md) · [Optimization graphs](optimization-results.md) · [Audit](repository-audit.md) · [Contributing](../CONTRIBUTING.md) · [License](licensing.md)

## Follow one request

```text
CLI / JSONL / Studio
        |
16 kHz mono PCM → ≤35 s slices → log-Mel → encoder (24 blocks)
                                               |
                                greedy decoder (4 layers)
                                               |
                          chunk text → final CTC/boundary alignment
```

| Layer | Source |
|---|---|
| Request/lifecycle | [main.cpp](../native/nano/main.cpp), [tui.py](../src/cohere_nano_fast/tui.py) |
| Model schema/load/CPU linear | [CMakeLists.txt](../native/nano/CMakeLists.txt), [tensors.jsonl](../native/nano/tensors.jsonl), [model.cpp](../native/nano/model.cpp), [Q8 packer](../benchmarks/pack_cuda_q8.py) |
| Frontend and segmentation | [audio.cpp](../native/nano/audio.cpp), [main.cpp](../native/nano/main.cpp) (nonoverlapping cuts at minimum-energy 100 ms windows in final 5 s) |
| Encoder and CUDA | [encoder.cpp](../native/nano/encoder.cpp), [cuda.cu](../native/nano/cuda.cu), [cuda_q8.cuh](../native/nano/cuda_q8.cuh) |
| Decoder | [decoder.cpp](../native/nano/decoder.cpp), [cuda_q8_decoder.cuh](../native/nano/cuda_q8_decoder.cuh) |
| Alignment | [alignment.cpp](../native/nano/alignment.cpp) |
| Vulkan | [vulkan_gemm.cpp](../native/nano/vulkan_gemm.cpp), [shader sources](../native/nano/shaders/) |
| Studio instruments | [studio_instruments.py](../src/cohere_nano_fast/studio_instruments.py) |
| Python reference | [cli.py](../src/cohere_nano_fast/cli.py), [runtime.py](../src/cohere_nano_fast/runtime.py) |

Packed CUDA: per-segment 512-frame/512-token decoder bounds; per-layer cross-attention state, device-resident weights and graph reuse. No cross-chunk context. Whole-file PCM requires ~220 MiB/hour (16 kHz mono float32), plus read/resample buffers, retained alignment features and logits in timed modes. One-hour peak RAM unmeasured.

## Verification and evidence

| Area | Entry point |
|---|---|
| Tensor / stage parity | [schema](../native/nano/schema.hpp.in), [native_parity.py](../benchmarks/native_parity.py), [check_cuda_q8.py](../benchmarks/check_cuda_q8.py) |
| UI / tooling | [test_tui.py](../tests/test_tui.py), [test_tooling.py](../tests/test_tooling.py) |
| Fixtures | [pinned audio manifest](../benchmarks/manifests/cohere-nano-local-28.json), [upstream sample outputs](../models/cohere-transcribe-2.0-nano/tests/samples.json) |
| Measurements | [raw runs](../benchmarks/runs/native/), [run ledger](../benchmarks/run-ledger.csv), [experiment log](../progress.md) |

## Engineering archive

Dated, backend-specific records:

- [Checkpoint optimization report E1–E50](final-report.md), [initial architecture plan](architecture.md), [stage profiles](profile-analysis.md), [CPU packing](cpu-weight-packing.md), [grouped CPU Q8](cpu-grouped-q8.md).
- [Vulkan runtime](vulkan-runtime.md), [Vulkan queue](vulkan-optimization-queue.md), [SASS plan](cuda-sass-plan.md).
- CUDA entries [145](gpu-screen-145.md), [146](cuda-boundary-146.md), [147](cuda-cross-v-147.md), [148](cuda-boundary-overlap-148.md), [149](cuda-decoder-cache-write-149.md), [150](cuda-q8-150.md), [151–152 and ablations](packed-q8-b1-followup.md).
- [Asset preflight](optimization-preflight.md), [research review](research-review.md), [reverification](reverification-discrepancies.md), [findings](../findings.md), [historical plan](../task_plan.md).
- Generated historical media: [pipeline](../assets/readme/diagram.gif), [throughput](../assets/readme/evolution.gif), [intro](../assets/readme/ignition.gif), [renderer](../assets/readme-src/make_diagram.mjs).
