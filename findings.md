# Findings — evidence base for the session plan

## Baselines in place

- Independent torch reference matches verbatim transcripts on all 28
  pinned clips (recorded run). Text-only; no timestamp coverage.
- Official Transformers path: single-clip smoke across text, CTC timing,
  boundary timing, and forced alignment. Corpus-level official run and
  timestamp-quality scoring against a pinned reference remain open.
- CrispASR Q8_0 pinned-corpus runs recorded for CPU and Vulkan backends
  (28 clips, repeated measured reps, warm-up excluded): aggregate RTFx
  approximately 11.0 (CPU) and 25.7 (Vulkan); exact-flag agreement 27/28
  clips on both. Word-error counting on unspaced scripts distorts pooled
  WER for this corpus; exact-flag is the reliable comparator.
- Synthetic-data 12-clip corpus (EN/ES/FR/AR) recorded for CrispASR
  CPU/Vulkan text-only, plus a cross-system timestamp agreement check on
  three English clips. Synthetic speech; explicitly not human-annotated
  timing truth.

## Custom runtime (`native/nano/`)

- Direct Safetensors load under a strict generated tensor/config contract;
  audio decode, resample, log-Mel; FastConformer encoder; greedy
  autoregressive decoder; CTC Viterbi alignment; boundary-head refinement;
  upstream-style long-audio chunking; resident JSONL mode; benchmark mode;
  stage timings in JSON output; parity matrix dump mode.
- Weights expand BF16 to FP32 resident tensors; linears run through
  OpenBLAS SGEMM; no quantized kernels and no model-specific AVX2 dispatch
  in the CPU path. Optional CUDA linear backend (cuBLAS) sits behind an
  off-by-default CMake option; `--device cuda` refuses in CPU builds.
  No native Vulkan backend. Decoder is greedy-only (no beam/sampling).
- Build verified from the configured tree; binary links system libraries
  (OpenBLAS, sndfile, samplerate, FFTW, ICU) — standalone from GGML, not
  minimal-dependency, and without a no-BLAS fallback.
- Smoke verification on the pinned French fixture: transcript equals the
  verbatim reference exactly; CTC timing, boundary timing, and forced
  alignment each returned aligned word chunks. Stage split on that fixture
  is decoder-heavy (decoder roughly 55% of inference stages, encoder
  roughly 44%). Same-fixture comparison places the FP32 native path
  roughly 4.5x slower than CrispASR Q8_0 CPU — the expected starting point
  for a profile-first search, not a result.
- No native rows exist in `benchmarks/run-ledger.csv` and no native run
  records exist under `benchmarks/runs/`; `native_parity.py` and
  `native_benchmark.py` are written but have no recorded output.

## Ledger state

- 107 rows, all CrispASR Q8_0; thread counts present are 6 (majority) and
  4 (minority, early single-clip observations).
- Schema carries sample/model/runtime/backend/thread/mode/latency/RTFx/
  transcript-check fields; it lacks hypothesis, verdict, dispatch-proof,
  and roofline fields required by the goal prompt's ledger specification.

## Documentation state

- `README.md` still describes the pinned corpus as unbenchmarked and the
  standalone runtime as a future stage; neither matches run records or
  `native/nano/` existence.
- `docs/optimization-preflight.md` predates the native runtime;
  `docs/architecture.md` statements about wrapper timestamp exposure
  describe the Python wrapper, not the native CLI.
- `docs/reverification-discrepancies.md` records documentation-versus-project
  discrepancies found across all reviewed repositories, including
  CrispASR entry-point and precision corrections that affect how native
  session measurements should be interpreted.

## CUDA SASS optimization findings (`sm_75`)

- The official BF16 `models/cohere-transcribe-2.0-nano/model.safetensors`
  target is absent (dangling symlink to the sibling checkout). The supplied
  Q8_0 GGUF has 915 tensors: 579 F32, 335 Q8_0, one F16 `ctc.weight`.
- `native/nano/tensors.jsonl` expands to 939 tensors: 915 BF16 payloads
  plus 24 scalar I64 `encoder.layers.{i}.conv.batch_norm.num_batches_tracked`.
  `native/nano/model.cpp` requires exact config/processor bytes, exact
  dtype/shape per contract entry, contiguous ascending offsets from zero,
  no extra/trailing bytes, and expands BF16 to FP32 resident tensors while
  skipping I64 entries.
- Complete mapping from GGUF names to native names was verified for all
  915 sources with zero shape mismatches after reversing GGUF dimensions
  and restoring singleton dimensions:
  - 573 F32 and 287 Q8_0 tensors map to exact reversed shapes.
  - 48 Q8_0 and 5 F32 tensors map to reversed shape plus a trailing `1`
    (pointwise convolutions, boundary pointwise weights, `ctc.weight`).
  - `fe.mel_fb` maps to `preprocessor.featurizer.fb` with a leading `1`.
  - The single F16 tensor `ctc.weight` maps to
    `aux_ctc.heads.8.net.1.weight [14965,768,1]` (shape adds trailing `1`).
- `benchmarks/convert_gguf_native.py` performs deterministic streaming
  conversion (915 BF16 tensors, 24 zero I64 counters, 912,037,838 payload
  bytes, source SHA-256 in metadata) to the existing symlink target so the
  symlink layout is preserved. Native CUDA build is
  `build/nano-cuda/nano`; embedded `sm_75` cubin is at ELF offset 769920
  (383,520 bytes, 48 kernels).
- Entry 148 established the fastest prior validated exact configuration
  on the pinned English clip (`en_us-1852__row_000300`, 25.68 s):
  `OPENBLAS_NUM_THREADS=1 NANO_LT_SELECT=0 NANO_CUDA_BOUNDARY_PATCHES=1 NANO_CUDA_BOUNDARY_CHAIN=1`,
  `--device cuda --threads 1`, overlap off, warm AB/BA median
  231.888 → 225.692 ms (110.743 → 113.783 RTFx), all 41 word records
  exact. Raw run: `benchmarks/runs/native/cuda-boundary-overlap-148.jsonl`.
- CUDA Explorer `sm_75` schedule-edit suspension is lifted in
  `cudaparsers` (Rust/FFI), `core/rsi_core/edit_suspension.py`, and
  `sass-isa/sched_rs`; Python `Scheduler("sm_75", ..., python=True)` on
  real `attn_fused2_kernel<2>` produced valid 1,288-instruction scheduled
  words with no refusal. `cuda-edit patch-words` validates original words
  before rewriting same-size cubin words.

## Starting hypotheses for the search (to be ranked by profile data)

1. Decoder projection path (OpenBLAS SGEMM per token step plus per-step
   allocation behaviour) — largest stage share in smoke evidence.
2. Encoder convolution and attention blocks (naive loops vs fused/tiled
   forms) — second stage share, sequence-wide shapes.
3. Thread scaling of the resident process (OpenBLAS threading vs harness
   thread flag interaction needs measurement, not assumption).
4. Alignment head cost in timing modes (separate workload; must not be
   charged against text-only comparisons).
