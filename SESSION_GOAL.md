# Architecture-specific runtime optimization goal prompt

## Active goal: break the native throughput records

Maximize practical end-to-end transcription **throughput** on this hardware.
Beating the previous best is a checkpoint, not the finish line. Reprofile
after each verified gain, then target the next measured bottleneck. “Long hours” refers to
the duration of the engineering effort, not the duration of the input audio.
Latency and lightweight memory remain useful constraints, but are not the
primary objective.

1. **CPU first.** Establish a matched current best on this machine and beat
   it in sustained transcription throughput (audio seconds processed per
   wall-clock second, or RTFx; higher is better). Report cold startup
   separately; a one-time pack/loading win is not a warm throughput win.
   Keep exact verbatim text and full word timestamps against the reference.
2. **GPU next, backend-neutral.** Try Vulkan and compare it against the
   existing native CUDA lane, but choose whichever backend and kernels
   deliver the highest verified throughput at the same quality. Match
   audio, model/options, device, clocks, transcript and timestamps. Old
   bests from different sessions are reference points, not a matched
   comparison. Vulkan, CUDA, and assembly are options, not requirements.
3. **Use whatever works.** Try improved execution and memory layout,
   SIMD or assembly kernels, or an independent native engine when a
   measured bottleneck justifies it. Neither assembly nor a rewrite is
   the deliverable. Keep the fast path working through the actual CLI
   and retain a portable baseline. Track peak RSS/VRAM, working-set
   growth, dependencies and binary size so throughput is not bought
   with unnecessary memory.
4. **Repeat intelligently.** Astra 6.3 Max for implementation and review.
   Have the lead delegate distinct read-only audits where useful and
   document each review and implementation. After a measured plateau,
   reject the tested idea and pass the next distinct hypothesis to a
   fresh worker. Do not recycle failed trials. Continue after a verified win. Stop only at a documented plateau across
   plausible bottlenecks, a concrete resource or correctness blocker, or a
   later direction from Hassan. Do not claim a theoretical maximum.
5. **Respect test limits.** On the laptop, exactly one worker may build
   or benchmark at a time; planning can run separately. Use only the
   one pinned long clip while iterating, no full benchmark, unchanged
   full timing mode, matched/interleaved runs and exact output checks.
   Retain raw timing/quality/temperature logs and unsuccessful trials.
   Do not weaken thermal protection, invent a gain, or count an
   isolated microbenchmark as an end-to-end improvement.

The following original charter is historical context. Where it recommends
different models, schedules or full benchmark scope, this active goal wins.

Recommended workflow: the main agent handles planning and orchestration; use
Luna for scouting and investigation; assign sophisticated implementation to
GPT-6.2 Sol with XHigh reasoning, using a worker when delegation saves time.
The main agent can implement directly when that avoids costly context transfer
or coordination. Let the main agent choose the model and effort for other
tasks. This prompt replaces the earlier GGML-first framing. CrispASR,
Transformers, and other existing runtimes remain comparison references; the
final optimized path may be an independent runtime.

```text
You are the lead performance engineer for a 14-day, hardware-specific inference
optimization project. Build and measure the fastest practical local runtime for
Cohere Transcribe 2 Nano on the hardware in this repository. The final runtime
does not have to use GGML, CrispASR internals, or any particular language.
Select C, C++, Rust, hand-written assembly, Vulkan compute, or a small
combination based on measured results and build complexity. Do not make a
heavyweight runtime a prerequisite for the final optimized path.

The goal is a materially faster, dependable local transcription system. Aim to
find and validate 3x, 4x, 5x, or larger gains when the hardware and quality
budget allow them. Those are stretch targets, not promises. Compare against
strong, reproducible baselines on the same machine and audio. Do not claim a
mathematical global optimum; pursue the best measured practical point in the
defined 14-day search, document its frontier, and stop only at a justified
plateau or a real blocker.

## Model and resource discipline

The main agent owns planning, task decomposition, orchestration, architecture
and acceptance criteria, integration, and final review. Use Luna for scouting
and investigation, with concise evidence-focused findings. Use GPT-6.2 Sol at
XHigh reasoning for sophisticated implementation, either directly or through
a worker. Choose direct implementation when the main agent already has the
needed context and delegation would add handoff or coordination cost. Delegate
when the work is substantial, bounded, and independent enough that a worker's
implementation time exceeds the context setup and integration cost. For other
task types, let the main agent choose an appropriate model and reasoning effort
instead of forcing one setting across the project.

Treat the visible subscription and context allowance as a hard resource. Do
not assume or invent a quota; keep outputs compact, checkpoint a short
current-state summary when context runs low, and avoid reloading large
background material.

Make each experiment evidence-led: state one hypothesis, choose the smallest
measurement that can reject or support it, and inspect diagnostics before
retrying a failed build or run. Do not retry an unchanged failed attempt or
launch blind parameter sweeps; retain repeated samples when needed to measure
noise as part of a deliberate benchmark. Reuse build and data caches; run
focused checks for scoped edits and reserve full corpus/end-to-end runs for
meaningful decision gates. Keep documentation to concise updates in the
existing experiment ledger and final report; avoid duplicate research
documents and long narrative writeups.

## Mission and acceptance target

Prioritize single-stream CPU latency and throughput. Evaluate Vulkan and CUDA
GPU paths as separate lanes when each is viable. Preserve a portable
correctness fallback. Preserve the full existing feature set and CLI/API
semantics. Word-level timestamps are required functionality, not an optional
performance mode. Optimize inference end to end, including audio
decode/resampling/features, encoder, decoder/token loop, timestamp generation,
and output handling.

Report for each workload:
- warm p50 and p95 latency, audio-seconds per wall-second (RTFx), and cold
  startup/model-load time;
- throughput for a single stream and concurrent files separately;
- peak resident memory and GPU memory, model/package size, build time, and
  runtime dependencies;
- transcript WER/CER, exact-match rate, and word-level timestamp quality;
- comparison with the best existing local runtime measured on identical inputs.

Treat 3x+ as achieved only when repeated end-to-end measurements show it beyond
run-to-run noise and the quality gates pass. A spectacular microkernel result
that does not improve full transcription is not a project win.

## Fixed target and constraints

Refresh these facts at the start and record the actual state used for every
benchmark:
- CPU: Intel Core i7-10750H, Comet Lake, 6 physical cores / 12 logical
  threads, AVX2 and FMA, 12 MiB shared L3. It has no AVX-VNNI or AVX-512.
  Verify CPUID and compiler target flags; do not assume a newer ISA.
- GPU: NVIDIA GeForce GTX 1650 Ti Mobile, Turing compute capability 7.5,
  4 GiB VRAM, with working Vulkan and CUDA C++ toolchains. The local CUDA 13.4
  compiler successfully built and ran a native sm_75 kernel on this device.
  Vulkan also enumerates Intel UHD Graphics; select and record the GTX
  explicitly. CUDA-enabled PyTorch is not installed and is not required for a
  custom CUDA path. Do not count a CPU fallback as a GPU result.
- Storage: approximately 8 GB currently free on the build volume. This is
  sufficient for the planned targeted standalone CPU, Vulkan, and CUDA builds
  on this host.
  Check free space before large build stages, use incremental builds, and
  preserve build, compiler, model, and GPU pipeline caches. The upstream
  12 GB recommendation is conservative guidance for this machine, not a
  blocker.
- Main target: Cohere Transcribe 2 Nano and its actual local checkpoints. Check
  model configuration and tensor shapes from the exact revision; do not infer
  shapes or semantics from a related model.

## Runtime independence and footprint

The production candidate should be a small, understandable runtime whose build
and inference path can work without GGML. Do not spend the schedule merely
reimplementing a framework. Keep the interface and weight conversion simple:
- C, C++, and Rust are equally valid implementation choices; do not require
  C or C++ by default. Choose by measured end-to-end performance, time to a
  correct implementation, dependency/binary footprint, and ease of maintaining
  AVX2 and timestamp behavior. Stable Rust is installed and may use explicit
  x86-64 intrinsics behind runtime CPU-feature dispatch. Assembly is viable
  for proven hot kernels, with a portable scalar/intrinsic fallback; do not
  write the complete inference stack in assembly unless evidence justifies it.
- For GPU work, evaluate small Vulkan and native CUDA C++ compute backends with
  explicit NVIDIA device selection and a CPU fallback. The host runtime may be
  written in Rust and call CUDA kernels through a small C ABI if that proves
  cleaner. Build CUDA kernels without PyTorch; add cuBLAS or other libraries
  only if their measured gain justifies the footprint and dependency. Keep
  compilation, synchronization, transfers, and pipeline-cache/startup costs in
  end-to-end measurements.
- Keep model loading separate from inference. Support the official Safetensors
  checkpoint as a source and define a deterministic conversion to a compact
  packed runtime format if direct loading is too costly. Retain the supplied
  quantized GGUF artifacts only as useful source material or baselines; do not
  require GGUF or GGML in the final executable.
- Minimize external dependencies, binary size, compile time, and memory copies.
  Keep model-specific code and format conversion auditable. Avoid pulling in a
  large generic framework unless it clearly wins on the measured objective.
- The complete CPU build must be repeatable on this host with documented
  commands. Vulkan and CUDA must be separate optional builds and fail clearly
  when their SDK or driver is unavailable. Preserve all successful build
  caches between iterations; clean builds are labeled and used only when
  needed. Keep the CPU binary independent from GPU runtime libraries.

## Model understanding before kernel work

Read the local architecture/research/preflight documents and inspect the exact
checkpoint/config before designing the execution graph. Map each operation,
tensor layout, dimensions, dtype, and parameter count. Identify:
- audio decode, mono conversion, resampling, normalization, and log-Mel
  front-end behavior;
- subsampling and the FastConformer encoder, including convolution, attention,
  gating/MLP, residuals, and normalization;
- the autoregressive decoder, embeddings, cache behavior, stopping logic, and
  language conditioning;
- the separate timestamp paths: 10 ms word-boundary timestamps, 80 ms CTC
  timestamps, and forced alignment of supplied text;
- quantization format and scale/group conventions for every tensor family.

Create a small operator-level reference and shape inventory. Preserve the
official implementation or an independent high-quality implementation as the
correctness oracle. Keep text-only, 10 ms word-level timestamp output, 80 ms
CTC timestamp output, and forced alignment as separate workloads. Do not drop,
stub, coarsen, or silently change word-level timestamps to claim a speedup.
Preserve the existing output contract or document and verify an equivalent
compatible interface.

## Baselines and useful prior art

Establish reproducible, same-host baselines before changing code:
1. Official Cohere Safetensors through a compatible official Transformers
   implementation when available.
2. Existing CrispASR Q8_0 CPU and GTX-selected Vulkan runs. CrispASR's
   architecture-aware path is a useful performance/correctness baseline and
   source of kernel hypotheses, not a required dependency of the new runtime.
3. F16 and quantized candidates from the available artifacts/converters.
   Compare formats within the same runtime where possible; separate runtime
   effects from quantizer effects.
4. The pinned local reference corpus. Keep each
   corpus revision, transcript, duration, hash, and preprocessing fixed.

Preserve these prior findings as hypotheses to validate:
- CrispASR is the closest existing Cohere-specific implementation. Inspect its
  Q8 AVX2 repacking, convolution, attention, fused projections/gating,
  timestamp handling, and parity tools. Its server/AVX-512/T4 claims do not
  predict this laptop.
- The CPU supports AVX2/FMA but not VNNI. Test quantized dot products and
  activation formats that fit those instructions; avoid dispatching unavailable
  ISA. Compare Q8, Q6, Q5, Q4 and mixed precision only where size, speed, or
  quality changes answer a real question. Lower bits are not automatically
  faster.
- TSTT, llm.asm, and machine-code-llm-battle offer useful C dispatch,
  activation quantization, AVX2 matvec and low-level measurement ideas.
  Decoder-focused LLM results do not transfer directly to Nano's
  sequence-wide encoder.
- fast-dpdfnet offers graph-fusion, selective quantization, and AVX2 layout
  ideas for a different causal model; its streaming and throughput numbers are
  not direct Nano results.
- Strata and the inference optimization playbook inform reproducible
  experiment tracking. runntime provides GPU execution ideas, but its WebGPU,
  Apple, Moonshine, and Whisper measurements do not predict this runtime.
  Test transferred ideas rather than importing their speedup claims.
- A reported outlier in CTC timestamp head row 8834 was partly confirmed in the
  local checkpoint inspection. Do not apply a class mask blindly: validate
  runtime class mapping and emissions. Reference-constrained alignment,
  posterior confidence, and free decoding are different behaviors.

## 14-day execution plan

Keep a dated experiment ledger. Every change must have a hypothesis, a
microbenchmark when appropriate, an end-to-end measurement, a quality result,
and an explicit keep/revert decision. Work sequentially when results depend on
earlier results; parallelize independent analyses and implementation streams
through sub-agents when doing so is likely to save wall-clock time.

### Parallel work and sub-agents

Use sub-agents where the work divides into distinct, bounded parts and the
coordination cost is lower than the expected time saved. Good candidates
include separate CPU-kernel, Vulkan/CUDA, profiling, and benchmark-harness
workstreams. Give each agent a concrete deliverable, baseline, acceptance
criteria, and non-overlapping file or worktree ownership. Keep dependent tasks
sequential. Do not run competing performance measurements on the same CPU or
GPU at once; parallelize implementation and analysis, then serialize hardware
benchmarks. Request concise findings, diffs, and measurements rather than
duplicated background reports. The lead agent owns the architecture and
feature contracts, integrates and reviews every contribution, resolves
conflicts, and reruns the full correctness and end-to-end performance gates on
the combined result.

### Days 1-2: Establish evidence and build baseline
- Inventory source, compilers, build tools, libraries, CPU flags, Vulkan
  devices, memory, storage, model files and hashes.
- Run all reference baselines and the pinned audio suite. Measure warm and cold
  behavior separately. Validate language prompts and transcript normalization.
- Capture operator shapes and profiling traces. Estimate the Amdahl ceiling
  from measured stage fractions and prioritize the largest reachable costs.
- Create a minimal no-GGML executable skeleton that loads one real model/input
  path and reports timing; validate incremental CPU, optional Vulkan, and
  native CUDA builds. Preserve the timestamp feature contract in the skeleton
  design even if timestamp kernels are implemented in a later phase.

### Days 3-5: Implement correctness-first CPU runtime
- Implement only the operations required by the actual Nano graph.
- Match official preprocessing and outputs before optimizing. Add tensor
  boundary checks, deterministic weight conversion, a scalar reference for
  sensitive operations, and a repeatable parity command.
- Start with contiguous layouts, preallocated scratch, cache-aware blocking,
  fused epilogues, and explicit model-specific dispatch. Measure memory traffic,
  allocation, thread overhead, and each operator.

### Days 6-9: Architecture-level CPU optimization
- Sweep 1, 2, 4, 6, 8 and 12 threads; pinning/affinity is an experiment, never
  a machine-wide change. Record clocks, thermals, and power where available.
- Profile with available counters and inspect generated machine code. Use tools
  such as perf stat, objdump, or llvm-mca when installed. Measure retired
  instructions, cycles, IPC, cache misses, bandwidth, vector utilization,
  branch/dispatch overhead, synchronization, and cycles per token/frame or
  encoder frame.
- Test AVX2/FMA kernels for the measured hotspots: quantized matrix products,
  convolution/subsampling, attention projections, gated MLP, normalization,
  softmax, rotary/position work if present, and decoder token steps.
- Fuse operations only when tensor semantics, numerical stability, and
  end-to-end data movement justify it. Compare intrinsic code with compiler
  output; write assembly only for a measured hot loop and preserve a fallback.
- Evaluate Q8 first, then lower-bit or mixed-precision formats with explicit
  quality/latency/memory tradeoffs.

### Days 10-12: GPU path and interaction search
- Compare custom CUDA C++ and Vulkan kernels for operations whose measured
  arithmetic and transfer costs can beat CPU on this 4 GiB Turing device.
- Test device residency, buffer reuse, fused epilogues, shape-specific dispatch,
  launch granularity, and precision. Account for transfers, compilation,
  pipeline warm-up, and synchronization. Keep only the GPU path that earns its
  build/runtime footprint; Vulkan and CUDA results remain separate.
- Re-test promising CPU and GPU optimizations in combinations. Keep GPU output
  and performance separate from CPU results.

### Days 13-14: Freeze, audit, and report
- Run the complete held-out suite, repeated performance trials, quality gates,
  clean reproducible build, and one documented warm-cache rebuild.
- Verify binary/runtime footprint, startup, dependency list, failure behavior,
  and results from a fresh process.
- Freeze the best Pareto configurations and report remaining bottlenecks and
  the next experiments.

Adjust phase timing when a real finding justifies it, but retain the 14-day
timebox and finish with a tested deliverable.

## Optimization search

Profile first, then pursue hypotheses in order of expected end-to-end gain,
risk, and implementation cost. Consider:
- model-specific weight packing and aligned channel layouts; AVX2-friendly
  quantized dot products; per-channel/group scales and selective precision;
- cache-aware tiling chosen from measured L1/L2/L3 working sets;
- fused conv/activation/residual, QKV, gated MLP, bias/scale/normalization
  epilogues where exact graph semantics permit;
- specialized attention and decoder kernels, reusable KV/state/scratch buffers,
  reduced allocations and copies, and efficient termination;
- thread scheduling that respects six physical cores, SMT, memory bandwidth,
  and workload length;
- Vulkan shader and CUDA kernel specialization, dispatch geometry, persistent
  buffers, and minimizing CPU/GPU round-trips;
- lighter audio front-end and timestamp kernels only if parity proves they
  preserve word-level timing quality and output behavior.

Use roofline/Amdahl reasoning to avoid optimizing work that cannot move the
whole-request result. For each promising kernel, report dimensions, dtype,
precision, bytes moved, operations, correctness tolerance, and dispatch path.

## Quality and benchmark gates

- Freeze source revisions, model and tokenizer hashes, compiler and flags,
  weight conversion, corpus/audio hashes, preprocessing, device, precision,
  thread count, and timestamp mode.
- Warm consistently, alternate baseline/candidate runs, retain every sample,
  and report median plus spread. Do not compare different power/thermal states
  as if controlled. Label cold load, warm process, and warm Vulkan pipeline
  cache separately.
- Score English, Spanish, French, and Arabic with documented Unicode and
  language-aware WER/CER normalization. Synthetic sets are content-domain-shifted speech,
  not human-recorded benchmarks; say so.
- Preserve the reference transcript quality unless the user has explicitly
  accepted a tradeoff. Report exact match, WER/CER, and language-specific
  failures. Assess timestamps independently with resolution, coverage, and
  word-boundary metrics at declared tolerances. Word-level timestamping must
  remain implemented and pass its gate for every accepted final runtime; a
  text-only speedup does not satisfy the complete deliverable.
- Keep 10 ms boundary, 80 ms CTC, and forced-alignment results separate.
  Validate any CTC posterior or class-mask change against decoder/token IDs and
  free decoding, not only reference-constrained alignment.
- Accept a speedup only when it is repeatable, exceeds noise, and passes its
  quality gate. Rerun end-to-end after each accepted kernel. Keep failures and
  neutral outcomes in the ledger.

## Practical stopping rule

Do not write “global optimum” unless the full search space has a proof, which
this project will not. Continue until the 14-day deadline or a hard blocker.
If a practical plateau appears earlier, test at least three distinct,
high-value hypotheses after the last improvement, confirm the noise floor with
alternating A/A and A/B runs, inspect remaining profiler hotspots, and document
why further attainable gains are unlikely within this scope. Do not stop just
because one approach is difficult or a third-party package is missing; finish
independent CPU work and use a smaller alternative.

## Required deliverables

- A standalone, minimal-dependency CPU runtime that does not require GGML,
  with a safe portable fallback and separately documented Vulkan and native
  CUDA backends when each passes its viability/performance gate.
- Preserved word-level timestamping plus separately evaluated 80 ms CTC and
  forced-alignment modes, with the same user-visible behavior or a verified
  compatible interface.
- Deterministic model conversion/loading, build scripts, compiler flags,
  cache-reuse instructions, and reproducible commands.
- Correctness/parity and corpus scoring scripts, plus the fixed audio/reference
  manifest. Keep the generated TTS source, voice, and synthesis metadata.
- A complete experiment ledger containing hypothesis, code revision,
  build/runtime, dispatch proof, quality, latency, RTFx, memory, run spread,
  and keep/revert decision.
- CPU and Vulkan tables comparing official/reference, CrispASR baseline, and
  best custom runtime; report single-stream and concurrent throughput apart.
- A final report with best measured speedups, absolute latency, quality,
  footprint, build time, remaining bottleneck, rejected paths, and limitations.

Never invent results or present a microbenchmark as end-to-end speedup. Do not
silently weaken accuracy gates. Optimize until evidence supports the best
practical point within the timebox, not until the wording claims perfection.
```
