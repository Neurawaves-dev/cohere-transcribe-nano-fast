# Entry 143 · CPU first-request throughput: parallel Q8 packing

**2026-12-13 · KEEP for first use, not a demonstrated warm speedup.**
On one 25.68 s English clip with boundary timestamps, the first request took
**4.327 → 3.541 s** including model load (18.2% less wall time, 5.93 → 7.25 RTFx).
The measured decoder stage fell from **2.128 to 0.788 s**. The first measurement
is one fresh process per build, *not* an estimate of a population median.
All 41 timed words and the entire transcript matched across all eight paired-arm
requests. This is a CPU-only follow-up, not a replacement for the historical
28-clip tables or a comparison with CUDA/Vulkan.

## Theory → trial → verdict

1. **Locate the fixed cost.** The discovery run on the same clip showed decoder
   time of 2.231 s on first use versus 0.424 / 0.702 / 0.441 s warm.
   In `quantized()` the first lookup for each decoder tensor serially tries
   five candidate scale factors per group of 64 weights and then packs int8
   values. E26 already parallelized *using* this cache, not building it.
   Hypothesis: independent rows can share the same OpenMP team with no
   change to rounding, group boundaries or the MSE search.
2. **Change one thing.** Statically divide rows only for tensors with at least
   262,144 elements, matching the existing matvec threshold. Each worker writes
   disjoint data and scale slices. Allocation, tensor cache lookup and publication
   stay under the existing mutex, with an implicit loop barrier before publication.
   Per-group accumulation order, including the current in-loop scale updates, is
   untouched. Without OpenMP the original serial loop remains. No CLI, timestamp,
   model, precision, encoder or GPU path changes were made.
3. **Keep the first-use improvement.** First inference excluding model load fell
   **3.318 → 2.041 s (−38.5%)**; decoder time fell 63.0%. Encoder and alignment
   were slightly *slower* on that request and loading took **1.006 → 1.497 s**.
   The decoder timer includes both packing and decoding, not packing alone.
   The gain is consistent with removing the one-time bottleneck, not a faster
   model loader or a faster attention kernel.
4. **What did not work as evidence.** The initial back-to-back diagnostic
   reached 100 °C and varied from 1.458 to 2.037 s warm. It was not used as
   the comparison control. Cooling before each request helped limit sustained
   load but did not remove thermal variation. Warm latency ranges still overlap;
   the new loop is bypassed on cache hits. Reject **any causal claim of a warm
   throughput gain** from these timings. No second kernel variant was measured.
   The machine was allowed to cool rather than pursuing another sweep.

## Matched measurements

- [Paired raw data](../benchmarks/runs/native/cpu-pack-143.jsonl) and
  [discovery-only data](../benchmarks/runs/native/cpu-pack-143-discovery.jsonl).
  Paths are repository-relative; numeric values and actual outputs retained.
- One pinned clip: `en_us-1852__row_000300` (25.68 s, English mono 16 kHz),
  SHA-256 `f9dbd1282c3e26246abb4b1e90c617fbfb2505561081b5acc872a2d698aa2039`.
  Request: native resident JSONL, CPU, six threads, verbatim, `timing=boundary`.
  The runner verifies the clip and source manifest, hashes the model once, then
  runs **A completely before B**, never both resident together. It uses a fresh
  process but **not** a cold filesystem-cache flush. It times request write to
  response read, excluding parsing, scoring and cooldown. Rep 0 includes the
  remaining process startup, model load and lazy packing; reps 1–3 reuse the
  process. Stage and load times are the native timers in the response.
- Linux, Core i7-10750H (6C/12T, AVX2/FMA), GNU C++ 16.2.1, Release
  `-O3 -DNDEBUG -std=gnu++20`, OpenMP/libgomp, OpenBLAS 0.3.34 (Haswell
  dispatch observed at bring-up). CPU build: Q8 on, compiled panel support
  but **no** opt-in `NANO_PANEL`, CUDA/Vulkan off. Default FP32 encoder.
  The two processes reported device CPU and six threads on every request.
- Cohere Transcribe 2 Nano, official BF16 Safetensors loaded as FP32;
  24-layer 768-wide encoder, 4-layer 1024-wide decoder.
  Model SHA-256 `4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14`;
  config `257e3681520efc671c34dc065cb04efdb93cb0688ace7654ea2662e5ee506d95`.
- A: `c55032d8c1af2ef70b57ea210373882d49647497` (714,536 bytes).
  B: same tree plus the diff below (714,616 bytes); model.cpp SHA-256
  `ccd2e71b7a22ff8d6e5aac8f06691dfc53c5824b772a938abdedaaadba83566c`.
  Exact binary hashes are in the setup rows. Ninja serial build elapsed
  ~30.15 s from its log; incremental model.cpp + relink ~7.99 s.
  Build directory ~4.4 MiB; volume ~6.2 GiB free after testing.

| Build | Pass | Wall s | RTFx | Encoder s | Decoder s | Align s | Peak RSS MiB | Package °C start/peak/end |
|---|---|---:|---:|---:|---:|---:|---:|---|
| A | first | 4.32735 | 5.934 | 1.05089 | 2.12838 | 0.12825 | 1894.1 | 50/99/92 |
| A | warm 1 | 1.87524 | 13.694 | 1.41434 | 0.37571 | 0.07762 | 1979.1 | 51/100/97 |
| A | warm 2 | 1.47845 | 17.370 | 1.04074 | 0.35134 | 0.07913 | 1979.1 | 51/100/96 |
| A | warm 3 | 2.20625 | 11.640 | 1.42286 | 0.66637 | 0.10511 | 1979.3 | 61/100/99 |
| B | first | 3.54139 | 7.251 | 1.10554 | 0.78790 | 0.13646 | 1894.1 | 52/100/94 |
| B | warm 1 | 1.65577 | 15.509 | 1.21201 | 0.36150 | 0.07427 | 1979.1 | 50/100/97 |
| B | warm 2 | 1.42933 | 17.966 | 0.98768 | 0.36059 | 0.07304 | 1979.2 | 51/98/96 |
| B | warm 3 | 1.74659 | 14.703 | 1.28591 | 0.37644 | 0.07329 | 1979.5 | 51/100/98 |

Warm median wall A/B: **1.875 / 1.656 s**. Nearest-rank p95 equals the maximum
with only three samples (**2.206 / 1.747 s**); not a robust tail estimate.
Pooled warm RTFx (sum audio / sum wall): **13.856 / 15.945**. Thermal spikes,
order and scheduler effects remain confounders; there was no BA reversal.
The separate short French CLI bring-up smoke predates the one-clip comparison
and is not included in these results.

## Quality gate

All eight measurements matched the pinned model transcript exactly. Full
`(text, chunks)` equality against A0 passed every time, with 41 timed words,
no alignment error and valid monotonic timestamps. This is **not** zero WER
against human/reference text: both builds have 5/42 word errors (11.90% WER)
and 18/279 character errors (6.45% CER) by the repository scorer. Relative to
the pinned *model* word timings, both had 41/41 matched words and mean absolute
boundary error ~0.488 ms. The diagnostic used the same long clip. No corpus,
concurrency, CTC-only, forced-alignment, non-OpenMP or GPU requalification.

## Exact A → B change

```diff
diff --git a/native/nano/model.cpp b/native/nano/model.cpp
index ec09e5b..e48590f 100644
--- a/native/nano/model.cpp
+++ b/native/nano/model.cpp
@@ -128,6 +128,12 @@ std::shared_ptr<const Q8Weights> quantized(const Tensor& w) {
     const int groups = (q->cols + 63) / 64;
     q->data.resize(w.data.size());
     q->scales.assign(static_cast<std::size_t>(q->rows) * groups, 1.0f);
+    // The first decoder step packs tens of millions of weights. Rows write
+    // disjoint spans; keep each group's scale search and MSE order intact.
+    // Publish the shared entry only after the implicit loop barrier.
+#ifdef _OPENMP
+#pragma omp parallel for schedule(static) num_threads(openblas_get_num_threads()) if (w.data.size() >= 262144)
+#endif
     for (int r = 0; r < q->rows; ++r) {
         const float* row = w.data.data() + static_cast<std::size_t>(r) * q->cols;
         int8_t* out = q->data.data() + static_cast<std::size_t>(r) * q->cols;
```

## Reproduce only this comparison

From the repository root with the local checkpoint already staged. The original
trial saved the control before editing and rebuilt one file. The commands below
recreate A under an isolated directory from Git, without resetting the working
tree. Use only when the laptop is cool and idle. This Linux/Intel-specific
[runner](../benchmarks/cpu_paced.py) waits at least 3 s and until the package
reads ≤72 °C before each request. The recorded experiment sampled about
every 100 ms and used a ≥102 °C instantaneous or ≥99 °C sustained cutoff.
**Do not rerun with those historical cutoffs.** After the observed spikes,
the runner now aborts at the first sampled temperature ≥95 °C, including the
sample after a response. It keeps the 20 s request timeout and resource
checks. A replay may stop before completing the table. This stricter cutoff
was syntax-checked only, not exercised on the laptop; sampling is **not** a
hardware safety guarantee.

```bash
set -e
mkdir -p build
D=$(mktemp -d "$PWD/build/pack143.XXXXXX")
git archive c55032d native/nano | tar -x -C "$D"
ln -s "$PWD/models" "$D/models"
for arm in A B; do
  src=native/nano
  if [ "$arm" = A ]; then src="$D/native/nano"; fi
  cmake -S "$src" -B "$D/$arm" -G Ninja -DCMAKE_MAKE_PROGRAM=/usr/bin/ninja \
    -DCMAKE_BUILD_TYPE=Release -DNANO_Q8=ON -DNANO_PANEL_GEMM=ON \
    -DNANO_CUDA=OFF -DNANO_VULKAN=OFF
  nice -n 8 cmake --build "$D/$arm" -j1
done
nice -n 8 env OPENBLAS_NUM_THREADS=1 python3 -B benchmarks/cpu_paced.py \
  --threads 6 --output "$D/ab.jsonl" "$D/A/nano" "$D/B/nano"
```

The Python parent uses one BLAS thread; the runner resets the child environment
and passes six to the CPU binary and OpenBLAS. Do **not** substitute the
unpaced discovery run for the controlled comparison.

## Next theory, untested

Most warm time here is in the encoder. A future single-clip trial could
avoid zero-filling one large frontend scratch matrix that is then fully
overwritten by SGEMM (`beta=0`). First audit every output for partial writes
and padding, keep scalar/zero-initialized fallbacks where needed, then verify
stage hashes and timed words before accepting any warm claim. This is a
proposal only: no scratch initialization changed in this trial.
