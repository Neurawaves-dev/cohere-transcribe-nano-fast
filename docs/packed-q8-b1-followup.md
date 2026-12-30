# Packed Q8 validation and batch-one follow-up

2026-12-30 — local GTX 1650 Ti (SM75, no tensor cores), packed Q8_0 CUDA
path from Entries 150–152. This note separates current packed-weight model
results from earlier native FP32-derived records. No experimental ablation
described here changes the shipped runtime.

## Current state

- The latest local packed-Q8 binary SHA-256 was
  `855f4228584b28360e24c3f71b3668b3d19e452ffe26e21f7f4348ae3816520b`.
  It uses one resident GPU weight allocation of 447.58 MiB and operates on
  nonoverlapping ≤35-second chunks, with fixed 512-frame and 512-token
  decoder arenas.
- The current binary's 28 public hash-pinned fixtures were screened in
  verbatim mode with boundary timestamps. **26/28** transcriptions
  matched the exact official output; French fixture
  `fr_fr-1735__row_000425` and Mandarin fixture
  `cmn_hans_cn-1759__row_000709` differed. This is not a 28/28 official
  reference-parity claim. All following scratch controls are measured
  against this same stock binary.
- Entry 152 raw [single-clip screens](../benchmarks/runs/native/cuda-q8-152.jsonl)
  include variants with warm medians around 115–123 ms on the 25.68-second
  English fixture, full transcript and 41 boundary records matched.
  Separate sessions and different weight paths are not matched speedup
  comparisons; the exact newer corpus accuracy remains as above.
- Absolute home-path prefixes in the published benchmark evidence were
  replaced with checkout-relative paths; the local original records were
  preserved. No audio samples, model weights, binaries, or private material
  are included.

## Cache experiments (scratch only)

These tests are naive frozen-model cross-attention sharing, not the
trained chunk-history architecture described by LastKV. No layer-sharing
change has been promoted.

| Cross-attention cache mode | Physical cross cache incl. scales | Stock text and full boundary chunk-list agreement |
|---|---:|---:|
| FP16 per layer | 8.000 MiB | 28/28 control |
| Share last layer across all four | 2.000 MiB | 0/4 representative clips |
| Share in adjacent pairs | 4.000 MiB | 0/4 representative clips |
| Independent INT8 per head/frame plus FP32 scales | 4.125 MiB | 28/28 |

INT8 reduced the complete fixed decoder arena from 22.362 to 18.487 MiB.
This is not a whole-model VRAM reduction. In AB/BA on the pinned English
clip (12 warm requests per arm), median wall 115.321→114.440 ms and
decoder 57.402→57.359 ms were neutral within variation. INT8 did not add
an official-reference mismatch; it requires further independent validation
before consideration as a shipping opt-in.

## Batch-size-one tests (scratch only)

An attention V-load threshold preserves the complete softmax denominator
and skips values only for exponential scores below exp(-18) relative to
the current 128-frame local maximum. Over 28 fixtures, 330,127 of
17,548,072 executed keys (1.8813%) were eligible; mean per-block omitted
normalized mass was 4.33e-9, maximum 3.402e-7. The threshold was too
selective to demonstrate a throughput benefit. An independent exact
tied-vocabulary top-1 prototype computed every original projection dot,
retained each four-row CTA's winner and used a final greedy reduction.

Both variants reproduced all stock transcripts and complete boundary
timestamp lists (28/28, official reference still 26/28). Timing:
one pinned 25.68-second clip, two arms per order, 12 warmed requests
per mode, same binary per comparison, model load excluded from medians.

| Experiment | Control wall | Candidate wall | Control→candidate decoder |
|---|---:|---:|---:|
| V-load skip | 116.436 ms | 116.515 ms | 58.328→57.858 ms |
| Exact per-CTA head top-1 | 115.820 ms | 116.965 ms | 58.164→58.259 ms |

No package thermal throttle deltas in timed runs. Both changes are
speed-neutral or slightly worse; do not promote either. The active
batch-one bottleneck needs a fresh packed-Q8 segment profile, rather than
recycling rejected variants or using measurements from older weight paths.
Long-input host memory and incremental alignment are a separate topic.
