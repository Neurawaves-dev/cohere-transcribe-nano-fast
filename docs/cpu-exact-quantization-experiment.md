# CPU experiment: exact SIMD quantization and the next throughput gates

**2026-12-30 · Standalone CPU kernel passes; runtime integration and native
ASR performance are not validated.** This is an experimental branch, not a
new default, a new corpus record, or a comparison to GPU throughput.

[Recorded CPU contributions](optimization-results.md#cpu-contributions) ·
[Cold weight packing](cpu-weight-packing.md) · [Grouped projections](cpu-grouped-q8.md) ·
[Benchmark protocol](benchmarks.md)

## Why this is worth testing

The existing decoder uses group-of-64 int8 quantized weights and activations.
On first use each weight group searches five candidate scales; the scalar
path calls `lround` for every value and repacks the winning scale. The warm
decoder also quantizes each token's projection inputs. Entry 143 improved
**first-use** cache construction by parallelizing it, but did not establish
a warm speedup. Entry 144 grouped projections reduced source-level packing
and launch counts (37 → 25 per eligible continuation step) and passed its
numeric fixture, but no native performance gate completed.

The new [standalone helper](../native/nano/q8_quantize.hpp) preserves the
legacy quantizer's signed half-away-from-zero rounding, saturation to
[-127,127], **current winning scale** search sequence, and ordered FP64
sum of squared errors. It uses AVX2 for eight rounding operations at once,
four FP64 squared errors at once (their sum remains left-to-right), and
keeps the winning bytes instead of rounding them again. It does not use
nearest-even, change quantization group size, reassociate the error sum,
compress the cache, change the model, or require VNNI, AVX-512, AMX or a GPU.
Odd tails use the scalar path. The explicit non-FMA target protects the
ordered arithmetic. The prototype is not wired into the default executable.

## Standalone evidence

Single worker; no checkpoint, audio, OpenBLAS, external package or GPU used.
Environment: isolated cloud x86-64 Intel Xeon Platinum 8370C, AVX2,
GCC 14.2.0 (Debian 14.2.0-19), Linux, single-thread kernel loop. This is
**not** the i7-10750H laptop used for older corpus measurements.

From checkout root:

```sh
c++ -std=c++20 -O3 -Wall -Wextra -Wpedantic -Werror \
  -I native/nano benchmarks/prototypes/q8_exact_quantize_test.cpp \
  -o /tmp/nano-q8-exact-test
/tmp/nano-q8-exact-test
/tmp/nano-q8-exact-test --screen
```

Result: `PASS exact codes, scale bits, tails, signed tie predecessors`.
The fixture checks signed tie-adjacent inputs from -255.5 to 255.5,
subgroup tails, zero groups and 4,096 deterministic randomized groups
at a range of nonunit scales. It compares **all code bytes and winning
FP32 scale bits** to an independent scalar rendition of the current
algorithm. The micro-screen also compares every output of both arms.
This is narrower than an actual model/kernel dispatch and transcript gate.

The final screen is 2,048 × 64 group-weight values (512 KiB of input) with
one unreported warmup of each arm; A/B/B/A and B/A/A/B thereafter.
No model load, inference or RTFx is included. All recorded timings:

| Order | Path | Elapsed ms |
|---:|---|---:|
| 1 | scalar | 5.05944 |
| 2 | AVX2 | 1.37885 |
| 3 | AVX2 | 1.15589 |
| 4 | scalar | 6.05671 |
| 5 | AVX2 | 1.28084 |
| 6 | scalar | 7.17997 |
| 7 | scalar | 11.30710 |
| 8 | AVX2 | 3.80327 |
| | Scalar median | 6.61834 |
| | AVX2 median | 1.329845 |

Approximately **4.98× for this isolated quantizer micro-screen**. Timing
spread on the shared cloud CPU is significant; do not extrapolate to
decoder latency, wall-clock ASR, another host, or a cold model request.
The earlier prototype screen was superseded after eliminating a compiler
warning on the zero-length tail; final source built with `-Werror`.

Final validated SHA-256:
- Helper: `5e14828551bc97f7e159ae06fabaaa646258dca1e6a0ec00718211b0d50210dd`.
- Test: `ddaffdb2f55a47e242eab968f55916908a54dcd6d277730f373cf3f3ca23377f`.

## Blockers and promotion gates

CPU-native inference needs the compatible BF16 model, which was not available
in the checked-out working copy at the time of this experiment. The existing
CUDA-packed Q8 asset is a different format, not a replacement for the BF16
checkpoint. The laptop's CPU package repeatedly rose above 80°C before the
guarded compiler launch, so no native build or CPU inference was started.
The cloud test had standard C++ dependencies only, not native OpenBLAS/JSON
development dependencies. Neither the full native executable nor Studio's
CPU path was executed for this candidate.

Recover the **authorized, pinned** official checkpoint following
[Linux setup](getting-started.md) (CohereLabs/cohere-transcribe-2.0-nano,
revision `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8`). The historically
recorded official file is 912,147,414 bytes, SHA-256
`4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14`;
verify the actual source instead of assuming that name implies identity.
Use a fresh model directory with the pinned processor/tokenizer assets;
do not overwrite an existing checkpoint, symlink or CUDA pack. Check disk
and memory capacity before downloading; this experiment downloads nothing.

1. Resolve and test the CPU cache-shape and lifetime safeguards
   ([issue #1](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/issues/1)).
2. Build one CPU-only runtime, with the candidate quantizer as an explicit
   environment opt-in, retaining the original scalar default. Validate
   standalone and native linear/grouped tests on that binary. Exercise
   Studio/resident JSONL with opt-in off/on; confirm final text and intervals
   and progress protocol.
3. On a cool, quiet host, hash model, binary, corpus and flags. Run AB/BA
   on the same binary with independent per-process environments, changing
   **only** the quantizer flag. Separate model load, first request/cache-fill,
   warm stage latency, and process peak RSS; do not count first requests as
   warm. Record CPU clock, temperature, thermal-throttle deltas, worker/thread
   count and affinity. Do not run a large comparison on a thermally pressured
   laptop; preflight and abort guards must cover process startup as well.
4. Require all 28 pinned official verbatim transcripts to match, stock
   versus candidate full CTC and boundary word intervals (including forced
   alignment) to agree, no alignment errors, and strict default stage parity.
   Test requests with alternating transcript class sets, tiny/tail inputs,
   long files and any thread-count changes. Only promote on consistent
   matched end-to-end gains beyond run variance; first-use and warm gains
   must be reported separately. Revert candidate dispatch if not met.

## Where substantial warm CPU speed can still come from

Published E27's **opt-in panels**, not today's strict-default profile,
measured 12.535× corpus throughput, 28/28 exact, with about 69% of wall in the
encoder and 30.5% in the decoder. Prior encoder substage profiles attributed
roughly half of encoder time to FFNs. That makes encoder projections the
largest warm target; even eliminating the entire decoder cannot double
that historical wall throughput (Amdahl's law).

| Next stage | Change to test | Gate / reason |
|---|---|---|
| Refresh current FP32 baseline | Current strict CPU, E27-equivalent panel opt-in separately; short/medium/long clips, text and boundary timing, physical-core thread sweep with thermal guards | Preserve official parity; current default has no recent corpus record. Use `NANO_PROFILE_SUBSTAGE=1` in separate profiling runs. |
| Low-risk encoder memory work | Measure scratch initialization, bias/SwiGLU activation and residual traffic in the large FP32 FFN and frontend. Reuse buffers with explicit full-write/zero-padding invariants; fuse bias/SwiGLU only with the exact elementwise operation order. | Measure at real [M,768] × [768,2304] and [M,2304] × [2304,768] (encoder schema) and subsampling shapes. No alignment/partial-write hazards. Require stage equality, then corpus timing. Prior parallel frontend and pre-transpose experiments were rejected. |
| Encoder GEMM backend gate | Screen real shapes with platform-appropriate library kernels beyond default OpenBLAS only if present. Preserve FP32 path on AVX2; optional BF16/INT8 ISA-specialized paths on capable systems require separate accuracy re-gates. | Keep candidate only after material shape-level wins and whole-request AB/BA. Earlier 8×8 panels accepted only opt-in; numerous blocked INT8 GEMMs, fused QKV and NR16 down-projection variants lost or were neutral. Do not repeat their shapes without a new mechanism. |
| Direct packed-weight CPU experiment | Read the existing `nano.cuda.q8_0.v1` artifact with a shared strict schema/layout validator and CPU-specific host storage; pin source identity. Start by using a separately identified dequantized Q8 control for encoder FP32 BLAS, not by asserting official BF16 recovery. Use original row-major decoder group-32 codes/scales directly; evaluate exact signed int8 dot products using AVX2 sign extension and 16-bit multiply-add, with scalar oracle including -128 and overflow cases. | No huge duplicate checkpoint or hidden CUDA dependency. Use row/group/tile inverse-layout tests for both source layouts; reject malformed/short/nonfinite data; compare against an independent dequantized control before text/CTC/boundary corpus gates. Separate weight-format accuracy from kernel parity. Tensor-core/VNNI-only assumptions do not fit the i7-10750H. |
| Dispatch and packed cold-start | After direct packed path works, compare source-Q8 GEMV vs the legacy group-64 recache, including tied embedding gather/head, grouped projections and activation rounding; avoid recurring dequantization of large weights. | Profile actual cold bytes, warm decoder streaming bandwidth and first-use cache construction. No fixed warm-gain target before measurement. Current micro-screen applies only to the group-64 legacy path. |

Direct Q8 execution cannot recreate the original official BF16 weights or
guarantee its results. Label it as a separate weight-format candidate.
Keep the CPU-only portable baseline available; no change to CUDA default,
public accuracy table or Studio presets is warranted by this prototype.
