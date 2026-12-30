# Entry 144 · Cohere Transcribe 2 Nano: fewer decoder launches

**2026-12-13 · Bitwise fixture passed after a compiler fix; no CPU throughput
claim.** Grouped projections remain off at build and runtime by default.
Both real CPU control attempts hit a package temperature reading of 100 °C
before delivering output. The [Entry 143 cold-pack result](cpu-weight-packing.md)
is unchanged. GPU measurements have a [separate record](gpu-screen-145.md).

## Question and prior evidence

Can the four-layer decoder do the same work with fewer serial activation
passes, allocator calls and OpenMP team entries? In the historical Entry
45 short-clip profile, FFN linears accounted for ~41% and the self block
~28% of that decoder. These percentages do **not** apply automatically to
the approved 25.68 s clip. Entry 143 showed that its warm encoder still
dominates. Measure the whole request, not just the changed code.

- Entry 45's blocked 8-row decoder was slower after integration. Moreover,
  its [standalone fixture](../benchmarks/prototypes/matvec_blk8_prototype.cpp)
  rounds sinusoidal weights of magnitude ≤0.08 to zero. Do not infer
  production accuracy from that fixture. Entries 46–47 found no stable win
  from another layout, two accumulators, or a lower-bit weight path.
- Entry 51 found value in parallelism inside an already active pipeline.
  The new route targets **fewer launches**, not more threads.
- [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-graph.cpp)
  and [vLLM](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/linear.py)
  have combined QKV projection paths. This implementation does not import
  either dependency or concatenate model weights. Dispatch follows the
  [actual Nano contracts](../native/nano/tensors.jsonl).
- [ggml x86 quantization](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/arch/x86/quants.c)
  illustrates SIMD packing. It is not a drop-in replacement for these
  64-element groups with [half-away-from-zero rounding](https://www.man7.org/linux/man-pages/man3/lround.3.html).
  Do not use a nearest-even conversion or add 0.5 before truncation:
  the predecessor of 0.5 is a regression case.

## Mechanism, scope and falsifiable prediction

| Site, per layer | Input width | Output row ranges | Old → candidate activations / launches |
|---|---:|---|---:|
| Self-attention Q/K/V | 1024 | [0,1024), [1024,1536), [1536,2048) | 3 → 1 |
| FFN gate/up | 1024 | [0,3072), [3072,6144) | 2 → 1 |

One continuation step previously used four × nine single-row projections
plus the final logits projection. With both sites routed it uses four ×
six calls plus logits: **37 → 25 activation packs and matvec regions**.
That is a source-level count for eligible tokens, **not** a measured speedup.
It excludes prefill, cold weight packing and cache formation. It does not
reduce the number of projected rows or the size of the model. The changed
sites still read 8,388,608 int8 weights plus 524,288 bytes of FP32 group
scales per layer, and perform 8,388,608 integer dot products' worth of
multiply-accumulates per layer. Weight bandwidth may still dominate.

[Decoder](../native/nano/decoder.cpp) reuses each existing normalized input.
[Kernel](../native/nano/model.cpp) pins prior packed entries, builds one
1024-byte activation on the stack with 16 FP32 scales, and distributes
logical rows over a single static OpenMP region per site when OpenMP is
present. Each 64-wide group has two 32-byte AVX2 loads per operand, no
remainder branch. Per-row reduction order and FP expression are retained.
Signed bytes are limited to ±127; the sign-transform pair sum is at most
32,258 (<32,767), so the saturating pair operation cannot clip valid inputs.
The two sites have no bias. This does **not** fold norms, change weights,
modify the MSE search, change activation rounding or combine postprocessing.

CPU-only, Q8 on, AVX2+FMA, one token, exact shapes, resident tensors and
non-aliased destinations only. Check all operands before modifying an output.
Any miss leaves the caller's original linear path in place. Prompt, cross
attention, output projections, logits, encoder, timestamps, GPU routes and
[parallel packing](cpu-weight-packing.md) stay separate. Enabling this build
option with CUDA/Vulkan or with Q8 disabled is a configure-time error.

## Original preflight and stop conditions

[Raw guarded preflight](../benchmarks/runs/native/cpu-grouped-144-preflight.log.txt)
on i7-10750H (GCC 16.2.1, CMake Release/Ninja, OpenBLAS 0.3.34):

| Stage | Start → peak °C | Elapsed s | Decision |
|---|---:|---:|---|
| Preliminary input-only CMake configuration | 60 → 69 | 0.654 | Configured, not compiled |
| Preliminary serial compile, nice 10 | 42 → 90 | 0.956 | Stopped |
| New low-duty serial compile, nice 12, process-only clamp 160/1024, 15 ms run / 50 ms pause | 42 → 91 | 0.659 | Stopped, no more workloads |

The second reading exceeded the 90 °C guard between samples. Sampling is
not a hardware guarantee. No machine-wide limit changed. Initial free disk
2,796,793,856 bytes (~2.60 GiB) was below the original 3 GiB inference
reserve. Both tiny build probes had a separate 2 GiB floor and no model.
The tracked guards still require **3 GiB for every stage**.
Use those guards for reproduction; address cooling and storage first. A cool idle reading alone was insufficient. No caches were
cleared. The local model and recordings stayed on the laptop.

The earlier, mis-scoped streaming experiment was isolated as
[an unapplied patch](../benchmarks/prototypes/audio-input-144.patch).
It contains a new input reader, an opt-in switch and tests, **not** a
bounded-alignment solution. Full timed state would still grow by roughly
439 MiB/hour (128 mel bins at 100 Hz and two 768-wide snapshots at 12.5 Hz
in FP32, before logits). Original audio.cpp and main.cpp are restored.
Do not apply this patch for the throughput comparison. Its boundary oracle
tracks the existing C++ cut, not an assertion of upstream Torch bit parity.
Design references: [Cohere feature extractor](https://github.com/huggingface/transformers/blob/main/src/transformers/models/cohere_asr/feature_extraction_cohere_asr.py)
and [libsamplerate streaming API](https://libsndfile.github.io/libsamplerate/api_full.html).

## Resumed laptop trial: fixing a rounding regression

[Raw commands, telemetry, stdout and disassembly](../benchmarks/runs/native/cpu-grouped-144.jsonl).
A temporary local harness, **not** a change to any tracked guard, admitted
these small runs with 2 GiB free at start, 1.75 GiB abort floor and 3 GiB
available RAM at start. Session files were limited to 112 MiB in total,
64 MiB per child-created file, with 256 KiB compiler output. No firmware,
system power or fan policy changed. The CMake/Ninja build wrapper stopped
at 97 °C after its cooling check failed; Ninja's separate compiler group
had produced the two test objects. Subsequent builds invoked individual
compiler/linker processes directly, serially. No package was installed.

| Phase | Evidence | Decision |
|---|---|---|
| Initial fixture, switch off | fallback only, exit 0 | control valid |
| Initial fixture, switch on | zero case passed; first nonzero extreme failed bitwise agreement | reject this build |
| Fixed fixture, switch off / on | fallback / six × 8,192 exact FP32 outputs; four × 8,187 independent scalar checks | kernel correctness screen passed |
| Full CPU A, two threads | 100 °C reading, no reply | stop; B not run |
| Full CPU A, one thread, 20 ms on / 60 ms off | 100 °C reading, no reply | stop CPU workloads; no A/B result |

GCC 16.2.1 emitted `vmulss; vfmadd231ss` in the fixed-width OpenMP
candidate although the prior runtime-width loop used two `vmulss` and
one `vaddss`. Contracting the final multiply and add changes rounding.
Setting the grouped function alone to `target("avx2,no-fma")` restored
the legacy operation sequence in this build. No blanket fast-math or
global contraction change. The on-test peaked at 98 °C; the package
throttling counter advanced during it (50348 → 50355). Test durations
are **not** throughput measurements. Other compilers need the same check.

Production screen SHA-256
`8e73dfc303c49d5416ac139bd57534d5eed473ae102627818c3bd8d14077e329`:
new model and decoder objects linked against the same Release CPU build's
unchanged main/audio/encoder/alignment objects, with the same generated
schema. A separate straight-through [CUDA trial](gpu-screen-145.md) followed
the user's request to stop pacing runs. CPU transcript, timestamp and
warm-performance gates **remain unpassed**; no default or promotion.

## Review and reproduction

The Max implementation lead owned source edits, safety stops and logging.
A separate Max reviewer audited the historical trial, then reviewed the
actual grouping, shape/feature/GPU guards, scalar oracle and A/B script.
Changes after review: the disabled arm now avoids 20 eager model lookups
per continuation token; the last row of each test tensor has per-group
nonuniform weight scales; the gate pins the prior output digest and logs
relative sample names. Static review cannot establish compiler-level
floating-point identity. File-only checks: tracked diffs clean of whitespace
errors; archived input patch passes git apply --check. Compiled kernel
results and the failed full-CPU gate are recorded above.

**Future reproduction, not a request to retry on a hot laptop.** At the
repository root, only after the cooling and storage issues are resolved,
invoke one explicit [guarded stage](../benchmarks/cpu_grouped_stage.py)
at a time and review each outcome. No automatic retry. Stop on any abort.

```bash
python3 -B benchmarks/cpu_grouped_stage.py configure
python3 -B benchmarks/cpu_grouped_stage.py build-test
python3 -B benchmarks/cpu_grouped_stage.py check-off
python3 -B benchmarks/cpu_grouped_stage.py check-on
python3 -B benchmarks/cpu_grouped_stage.py build-nano
```

[Self-test](../benchmarks/prototypes/cpu_grouped_q8_test.cpp) compares
8,192 intermediate outputs bitwise per case to linear() and 8,187 to an
independent scalar oracle on unit-scale cases. Extrema, all-zero groups,
ties, float below half, mixed scales, cache reuse, wrong sizes, aliased
outputs and non-resident inputs are included. Exit 77 is **not a pass**:
the required ISA is absent. Verify active QKV and gate/up lines with the
option on. Compilation and self-test are distinct from transcription.

[Single-clip screen](../benchmarks/cpu_grouped_gate.py) requires the
unchanged [Entry 143 data](../benchmarks/runs/native/cpu-pack-143.jsonl),
native binary, official BF16 checkpoint and en_us-1852__row_000300.
Run AB first. Review its log before considering a BA reversal.

```bash
OPENBLAS_NUM_THREADS=1 python3 -B benchmarks/cpu_grouped_gate.py \
  build/nano-cpu-grouped-144/nano --order AB --threads 1 \
  --output build/nano-cpu-grouped-144/ab.jsonl
```

For BA, change order and output file, not the binary. Both arms use the
same hashed CPU executable; A sets the grouping variable to 0, B to 1.
Both set tracing. No panel opt-in. One process at a time, one cold and
one resident warm request per arm. JSONL, verbatim, boundary timing.
Require both B trace markers, neither in A, the pinned transcript and
all 41 words/timestamps equal to Entry 143; valid monotonic times, no
alignment error. A missing finish row invalidates the comparison. Trace
proves each site executed at least once, not a dynamic launch count.

One thread is a **serial correctness screen**, not evidence of OpenMP
benefit. Two warm timings per arm after AB/BA cannot justify promotion.
Only after stable thermal/space qualification, collect independent matched
A/A and A/B orders with identical thread counts and the same clip. Report
wall/decoder deltas, paired spread, first-use cost, thermal traces and
timing parity. Keep off if overall gain does not beat run noise, or any
quality or dispatch check fails. Follow warm encoder evidence if decoder
savings are hidden by bandwidth or encoder cost. The later GPU choice is
backend-neutral: compare exact-output CUDA/Vulkan candidates on identical
requests, not the historical text-only corpus or failed Vulkan fixture.
