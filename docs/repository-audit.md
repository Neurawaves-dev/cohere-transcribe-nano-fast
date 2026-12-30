# Repository audit and work queue

[Home](../README.md) · [Code map](README.md) · [Review gates](../CONTRIBUTING.md) · [Benchmark rules](benchmarks.md) · [GitHub issues](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/issues)

**Review baseline:** `a151ca1` and the local Studio/progress changes, 2026-12-30. This is a repository review and traceability record. It is not a fresh hardware certification. Findings identified by source inspection are risks, not observed runtime failures; patches without a recorded check remain open.

## Priority and issue traceability

For discussions, individual acceptance criteria and subsequent activity, use the linked issue. Correctness and repeatable single-file measurements come before further optimization.

| Issue | Priority | Status at this review |
|---|---|---|
| [#1 · CPU weight-cache identity and shape safety](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/issues/1) | P1 | Open; guarded CPU packing patch not yet build-validated |
| [#2 · Vulkan decoder state and fallback reporting](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/issues/2) | P1 | Open; static correctness and reporting risks |
| [#3 · Packed CUDA Q8 corpus validation](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/issues/3) | P1 | Open; packed harness helpers tested, full 28-clip run pending |
| [#4 · Long-recording host memory](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/issues/4) | P2 | Open; no measured one-hour ceiling |
| [#5 · Tooling and benchmark reproducibility](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/issues/5) | P2 | Packer, timing and harness helper changes passed owner’s unit-test pass; native execution checks open |
| [#6 · Build and CI coverage](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/issues/6) | P2 | Open; local build/CI proposals unvalidated |
| [#7 · Nano Studio cancellation and progress](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/issues/7) | P2 | UI cancellation fix checked; native phase reporting remains open |

### P1: correctness gates

- **#1:** [CPU caches](../native/nano/model.cpp) use tensor addresses; [CTC projection](../native/nano/alignment.cpp) passes temporary selected-class weights. Address reuse can select stale packing. The opt-in CPU panel path can also confuse a flattened 3-D boundary kernel's width with its second dimension. Verify immutable model-owned cache identity, changing class sets across resident requests and correct flattened dimensions against BLAS. No crash or incorrect corpus result was attributed to these findings during the review.
- **#2:** [Vulkan decoder calls](../native/nano/decoder.cpp) can upload K/V even with device attention off and ignore upload status. [Backend buffers](../native/nano/vulkan_gemm.cpp) may retain stale validity; initialization fallback can be logged on stderr while final JSON reports the requested device. Gate uploads and consumption consistently, reset per-request validity, verify host fallback after failure and report requested/effective backend.
- **#3:** The [packed Q8 record](packed-q8-b1-followup.md) identifies the two official-reference mismatches. Agreement with the stock packed binary is a different gate. The [native harness](../benchmarks/native_benchmark.py) now accepts separate pack identities per arm and records stock and official-reference comparisons. That tooling passed its helper tests, not a new inference corpus gate. The [Q8 screen](../benchmarks/screen_cuda_q8.py) covers one clip. Run the packed corpus and investigate the French/Mandarin differences before stronger accuracy claims.

### P2: measurement, tools and usability

- **#4:** [Audio I/O](../native/nano/audio.cpp) reads a whole file; [the request loop](../native/nano/main.cpp) and [alignment](../native/nano/alignment.cpp) retain chunk state and selected-class logits in timing modes. Compare fresh-process RSS and VRAM by duration and timing mode before changing storage. Bounded decoder KV is not bounded total memory.
- **#5:** The baseline [Python reference CLI](../src/cohere_nano_fast/cli.py) mixes first and warm inference in its steady-state figure and uses the upper middle for even repeats. [Its runtime](../src/cohere_nano_fast/runtime.py) starts timing after preprocessing. The original [packer](../benchmarks/pack_cuda_q8.py) replaces regular destinations, and the [Q8 screen](../benchmarks/screen_cuda_q8.py) appends to tracked evidence by default. The updated packer defaults to no clobber (`--force` for intentional replacement), the reference CLI separates model setup/first/warm metrics, and the native corpus harness supports ignored output and redacted paths. Seven owner-run tooling unit tests passed; no fresh weighted harness result or full pack/inference run is claimed. The dedicated single-clip screen still needs separate local-output handling. End-to-end wall time remains authoritative because host stage timers can misattribute asynchronous GPU work.
- **#6:** The [CUDA build](../native/nano/cuda.cmake) hardcodes SM75 and [device selection](../native/nano/cuda.cu) also requires the GTX 1650 Ti name. CPU code includes x86 intrinsics, and the screen assumes Linux Intel thermal sysfs/NVML. Add no-weight CPU/CLI/UI/packer/documentation checks and retain separate opt-in, hardware-specific correctness and thermal gates. No broader device support is implied.
- **#7:** The Studio update separates measured tachometer rates, batches progress rendering and prevents Stop from publishing a buffered final response. The UI worker ran ten tests without a GPU or model weights. Keep native stdout compatible and label actual stages: the combined CUDA frontend/encoder event may otherwise appear for a CPU request on a CUDA-enabled build. Measure progress independently of UI redraw time.

## Next optimization sequence

1. Profile the current packed build using fixed public inputs, one host thread and separate timing modes. Capture startup, first chunk, final wall/engine and stage times. Compare cold and warm sessions and thermal conditions.
2. Remove the largest **measured** cost first: dispatch and transfers, or an actual projection/attention bottleneck. Compare one switchable candidate with the stock control and all applicable correctness gates.
3. Keep the CPU lane independently usable. Only after establishing batch-one results evaluate batching, with queue/concurrency and one-file latency reported separately.

Do not promote naive last-layer/pairwise cross-cache sharing (failed representative checks); independent INT8 cross-cache packing (less cache memory, neutral speed); V-load skipping or alternate vocabulary top-1 reduction (no measured end-to-end win). See the [ablation record](packed-q8-b1-followup.md).

## Publication and completion

Use the [measurement rules](benchmarks.md) and [license scope](licensing.md). Model files, private audio, progress transcripts, exports and personal paths do not belong in public evidence. A fix closes an item only when its regression acceptance checks and evidence are recorded; this page lists decisions at the review, while the issue carries its current status.
