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

## Starting hypotheses for the search (to be ranked by profile data)

1. Decoder projection path (OpenBLAS SGEMM per token step plus per-step
   allocation behaviour) — largest stage share in smoke evidence.
2. Encoder convolution and attention blocks (naive loops vs fused/tiled
   forms) — second stage share, sequence-wide shapes.
3. Thread scaling of the resident process (OpenBLAS threading vs harness
   thread flag interaction needs measurement, not assumption).
4. Alignment head cost in timing modes (separate workload; must not be
   charged against text-only comparisons).
