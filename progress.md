# Progress log

Entries are numbered in execution order. Performance figures are ratios
or percentages unless a run record says otherwise.

## Entry 1 — Session setup


- Loaded process skills (planning, subagent dispatch, TDD discipline,
  verification-before-completion).
- Copied `docs/optimization-goal-prompt.md` to `SESSION_GOAL.md` at repo
  root as the session goal authority.
- Created branch `session-goal`; committed checkpoint of prior
  uncommitted work (standalone runtime, benchmark harnesses, run records,
  corpora, docs) as `8273239`.
- Wrote `task_plan.md` (phases, files, gates) and `findings.md`
  (evidence base).
- Pre-session verification carried into findings: native build succeeds;
  text/CTC/boundary/forced smoke all pass on the pinned French fixture.

## Entry 2 — Parallel evidence lanes dispatched


Ownership is disjoint; timed benchmarks stay serialized.

- Profile-analysis lane: static per-operation inventory and ranked
  hypotheses for `docs/profile-analysis.md` (new file, its own).
- CUDA compile lane: separate trial build directory only; correctness
  smoke if compilation succeeds; no timing claims.
- Parity lane: run `benchmarks/native_parity.py` on the pinned French
  fixture into scratch space; report stage metrics or failure evidence;
  no source edits.
- Documentation lane: reconcile stale status claims in `README.md`,
  `docs/optimization-preflight.md`, `docs/architecture.md` against
  recorded evidence; no new measurements.

## Entry 3 — Lane integration


- Profile lane: `docs/profile-analysis.md` created. Roofline anchors from
  the tensor contract: encoder layers dominate resident FP32 bytes;
  decoder projections stream the dominant per-token traffic, with the tied
  head about a fifth of it. Ranked first hypothesis is the decoder
  token-step projection path; detailed table in the profile document.
- CUDA lane: experimental backend builds in a separate tree and passes
  correctness smoke with exact transcript match and full GPU dispatch
  evidence. No timing claim recorded.
- Parity lane: PASS on the pinned French fixture — all dumped stages
  (mel, encoder, CTC state, boundary state) inside script tolerances,
  verbatim transcript agreement exact.
- Documentation lane: stale status claims reconciled in `README.md`,
  `docs/optimization-preflight.md`, `docs/architecture.md` against run
  records; native corpus records still explicitly noted as absent.
- Sybil `inference-optimisation` skill reviewed externally: ceilings-first
  arithmetic, interleaved controls with a numeric acceptance rule,
  environment guarding, stability gates, and clean-build qualification
  adopted as methodology overlays for later phases.

## Entry 4 — Skill adoption and first CPU lever (source patch pending measurement)


- Installed and loaded the Sybil `inference-optimisation` skill locally.
  Adapted rules for this runtime: ceilings from measured bandwidth and
  measured GEMM rates per stage (encoder frame throughput as the
  prefill analogue, decoder tokens as the decode analogue, tied-head
  bytes counted per token); interleaved control/variant/control
  acceptance (variant must beat both neighbouring controls, no other
  stage regressing beyond ~3%); environment state recorded per sample;
  stability gate = corpus exact-match plus timestamp-mode agreement.
- Experiment E1 (single change): `linear()` routes single-row inputs to
  SGEMV instead of general SGEMM (`native/nano/model.cpp`). Discriminator
  is the profile's ranked hypothesis 1 (decoder token-step projection
  path). Build, parity re-check, and interleaved A/B measurement are
  queued behind the running corpus benchmark so no timed lane is
  contaminated; the patch is intentionally uncommitted until measured.
- Ceiling measurements queued behind the same serialization gate:
  RAM copy bandwidth, large-GEMM rate (CPU), GPU copy bandwidth and
  FP16 GEMM rate (1650 Ti), then percent-of-ceiling per stage.

## Entry 5 — Native corpus baseline and first two A/B experiments


- Native pinned-corpus baseline recorded (`benchmarks/runs/native/native-pinned-cpu.jsonl`):
  all 28 clips exact on every measured rep; aggregate RTFx 2.109 versus
  CrispASR CPU pinned aggregate ratio about 11.0 (native roughly 5.2x
  slower end-to-end). Corpus stage shares: encoder about 62%, decoder
  about 38%, features under 1%.
- E1 (single-row SGEMV dispatch): parity PASS after the change.
  Interleaved A/B on four representative clips, six measured reps per arm:
  per-clip median ratios 0.845–0.927 (variant/control), all exact;
  decoder-stage pooled ratio 0.738; encoder-stage ratio 0.990 (inside
  noise, no regression). Verdict: **KEEP**. Patch committed with harness
  change (`--compare-device` support added to `native_benchmark.py`).
- CUDA lane: interleaved A/B on the same subset, CPU control versus CUDA
  arm. Per-clip median ratios 0.602–0.771, all exact; decoder-stage pooled
  ratio 0.327; encoder-stage ratio 0.995 (encoder non-linear loops now
  dominate the GPU path at about 82% of stage sum). Same-clip comparison
  against recorded CrispASR Vulkan medians places native CUDA roughly
  10–15x behind that baseline — the encoder path is the next GPU target.
  Verdict: **KEEP lane**, optimize encoder next.
- Ledger: native corpus, E1, and CUDA measured rows appended with
  verdicts in notes (263 rows total). Hypothesis/verdict schema fields
  remain a proposal; notes carry them for these rows.

## Entry 6 — E2 Release optimization and CUDA on optimized host code

- Root-cause find: every build so far had an empty build-type (host code
  unoptimized; only the prebuilt BLAS library was fast). E2 changed only
  the optimization level (Release), parity PASS, interleaved A/B versus
  the E1 binary: per-clip ratios 0.351–0.416, encoder stage 0.292,
  decoder stage 0.564, features 0.290, all exact. Verdict: **KEEP**;
  Release is now the CMake default. Record:
  `benchmarks/runs/native/ab-e2-subset.jsonl`.
- Full pinned corpus rerun (E1+Release): aggregate RTFx 5.101 (baseline
  2.109, about 2.42x end-to-end), all 28 clips exact; stage shares now
  decoder about 50%, encoder about 50%. Still behind CrispASR CPU pinned
  aggregate about 11.0 by roughly 2.2x.
- CUDA rebuilt on Release host code: interleaved A/B versus Release CPU
  control, per-clip ratios 0.616–0.677, decoder stage 0.190, encoder
  stage 0.971; subset aggregate RTFx 9.505 versus CrispASR Vulkan subset
  35.221 (about 3.7x behind). Encoder non-linear loops are the shared
  CPU/GPU bottleneck. Record:
  `benchmarks/runs/native/ab-cuda-e2-subset.jsonl`.
- Ledger rows appended for corpus rerun, E2 arms, and CUDA arm with
  verdicts in notes (419 rows total).
- Next levers in profile order: AVX2/FMA code generation for naive loops
  (separate single-change experiment), encoder softmax/depthwise/SiLU
  loop work, decoder asset caching, per-shape thread settings, encoder
  kernel work for the CUDA path, measured-bandwidth ceiling percentages.

## Entry 7 — Codegen experiments E3/E4, asset cache E5, measured ceilings

- E3 (`-march=x86-64-v3` on top of Release): parity PASS; interleaved
  A/B ratios 0.982–1.014 per clip, encoder pooled 1.010, decoder 0.994.
  Verdict: **REJECT** (within noise; no arch flags baked in).
  Record: `benchmarks/runs/native/ab-e3-subset.jsonl`.
- E4 (`-ffast-math` on top of Release): parity **FAIL** — encoder, CTC
  state, and boundary state stages outside tolerances, transcript
  mismatch. No A/B run made. Verdict: **REJECT on quality gate**; do not
  repeat blanket fast-math. Evidence:
  `benchmarks/runs/native/e4-parity-failed.json`.
- E5 (decoder asset caching across resident requests, mirroring the
  alignment cache): parity PASS with identical numerics by construction;
  interleaved A/B ratios 0.970–1.026, decoder pooled 0.987 — within
  noise. Verdict: **NEUTRAL**, retained as resident-process hygiene with
  no speedup claim. Record:
  `benchmarks/runs/native/ab-e5-subset.jsonl`.
- Measured hardware rates (serialized microbenchmarks, best interval):
  CPU triad bandwidth 13.6 GB/s single-thread class (6-thread lower,
  single-channel saturation); CPU SGEMM 4096 FP32 about 306 GFLOPS;
  GPU device-to-device copy about 84.9 GB/s; GPU FP32 SGEMM about
  2.05 TFLOPS. FP16 GemmEx measurement returned an anomalously low
  figure and is excluded from ceiling use pending re-measurement.
- Stage ceilings from measured rates (token counts for the fixture are
  estimated from word counts, so decoder percentages are approximate):
  CPU decoder about 66% of its FP32 streaming ceiling (45 tok/s at
  measured bandwidth over 301,989,888 bytes/token); GPU decoder about
  40% of its FP16 streaming ceiling (562 tok/s); CPU encoder about 30%
  of measured SGEMM peak; GPU encoder about 5% of measured FP32 SGEMM
  peak — encoder naive loops dominate both lanes.
- Ledger rows appended for E3 and E5 arms with verdicts (515 rows).
- Next levers: encoder loop kernels (softmax/SiLU exponentials via a
  parity-gated accurate vector exp, depthwise convolution loop order,
  norm reductions), GPU matvec efficiency toward its streaming ceiling,
  per-shape OpenBLAS thread settings, full-corpus rerun after the next
  kept encoder change.

## Entry 8 — E6 vectorized exp, CUDA-E6, corpus rerun

- E6 accurate vectorized exp (AVX2 polynomial, runtime CPUID-guarded
  with scalar fallback; standalone numeric test max relative error
  7.8e-08) applied to encoder softmax, encoder FFN SiLU, convolution
  GLU sigmoid, decoder softmax and SwiGLU. Parity PASS on all stages.
  Interleaved A/B versus E5 control: per-clip ratios 0.910–0.984,
  encoder pooled 0.916, decoder per-clip 0.967–0.992, all exact.
  Verdict: **KEEP** (`620851e`).
- CUDA rebuilt on E6 host code: interleaved A/B versus CPU E6 binary,
  per-clip ratios 0.660–0.806, decoder pooled 0.195, encoder pooled
  1.217 (host naive loops now bound the GPU encoder stage). Subset
  aggregates: CPU E6 RTFx 8.174, CUDA E6 RTFx 11.398 in that run;
  CrispASR Vulkan subset reference 35.221 (about 3.1x gap).
- Full pinned corpus rerun on CPU E6 binary: aggregate RTFx 6.335
  (prior 5.101; cross-run aggregates carry clock-state variance, so
  within-run interleaved ratios remain the primary evidence), all 28
  clips exact; stage shares decoder about 54%, encoder about 46%.
  Against CrispASR CPU pinned aggregate about 11.0 the gap is about
  1.7x. Records: `benchmarks/runs/native/ab-e6-subset.jsonl`,
  `ab-cuda-e6-subset.jsonl`, `native-pinned-cpu-e6.jsonl`; ledger 671
  rows.
- Next levers: encoder attention score/softmax epilogue fusion and
  depthwise loop order, norm-reduction vectorization with compensated
  (not reassociated) accumulation, GPU encoder kernel offload for the
  naive loops, GPU matvec efficiency (about 40% of streaming ceiling),
  per-shape thread settings.

## Entry 9 — E7 depthwise restructure kept, E8 vector norm rejected, CUDA-E7

- E7 (depthwise convolution tap-major layout with contiguous channel
  loop, vectorized in-place SiLU at subsampling/activate/depthwise
  sites): parity PASS. Interleaved A/B versus E6 control, per-clip
  ratios 0.891–0.952, encoder pooled 0.749, all exact. Verdict:
  **KEEP**.
- E8 (AVX2 partial-sum RMSNorm in encoder and decoder): parity PASS
  but A/B mixed — per-clip ratios 0.976–1.030, encoder per-clip
  0.963–1.073. Verdict: **REJECT** (within noise, one clip worse);
  changes reverted so tree matches the E7 binary plus dead-code removal.
- CUDA rebuilt on E7 host code: interleaved A/B versus CPU E7 binary,
  per-clip ratios 0.561–0.750, decoder per-clip 0.173–0.208, encoder
  per-clip 0.933–1.123 (host loops still bound the GPU encoder stage).
  Subset aggregates in that run: CPU 8.733, CUDA 13.643 versus
  CrispASR Vulkan subset 35.221 (about 2.6x gap).
- Full pinned corpus rerun on CPU E7 binary: aggregate RTFx 6.953
  (prior 6.335), all 28 clips exact; stages decoder about 55%,
  encoder about 44%. Against CrispASR CPU pinned aggregate about 11.0
  the gap is about 1.6x. Ledger 875 rows with E7/E8/CUDA-E7 verdicts.
- Next levers: GPU encoder offload for naive loops (attention softmax
  and depthwise/SiLU on device), GPU matvec efficiency, per-shape
  OpenBLAS threads, decoder tensor-pointer pre-resolution, quantized
  AVX2 kernels (Q8 weight-only path) as a labelled quality-tier
  experiment with parity gates.

## Entry 10 — Quantized weight-only kernel (per-row rejected, group-64 kept)

- Per-row int8 weight-only matvec (AVX2/FMA, lazy quantization, runtime
  guard with SGEMV fallback): first build failed parity through a kernel
  horizontal-reduction bug (transcript collapse), fixed and re-gated.
  Corpus result: aggregate RTFx 7.725 but exactness 26/28 (Greek WER
  0.15 on one clip, Chinese punctuation flip on another). Verdict:
  **REJECT as default**; MSE-optimal per-row clipping did not recover
  exactness on either clip.
- Group-64 scales with per-group MSE clipping search: both failing
  clips recovered exact transcripts. Parity PASS. Interleaved A/B
  versus FP32 E7 control: per-clip ratios 0.779–0.857, decoder stage
  ratio 0.629 on the fixture, all exact. Full corpus: **28/28 exact,
  aggregate RTFx 7.382** (FP32 E7: 6.953). Verdict: **KEEP, default ON**
  (`695081f`); non-AVX2/FMA hosts fall back to SGEMV.
- CUDA rebuilt on the same source: interleaved A/B versus CPU group-64
  control, per-clip ratios 0.520–0.725, subset aggregate RTFx 10.741
  versus CrispASR Vulkan subset 35.221 (about 3.3x gap). GPU encoder
  path remains host-loop bound.
- Ledger 1115 rows with per-row rejection and group-64/CUDA verdicts.
- Next levers: GPU encoder offload (attention GEMMs currently run on
  host BLAS even in CUDA builds; softmax/depthwise on device), encoder
  quantized GEMM for large-M shapes, per-shape OpenBLAS threads,
  decoder tensor-pointer pre-resolution.

## Entry 11 — Thread sweep, GPU-softmax prototype verdict, E10 rejected

- Thread sweep on the group-64 binary (2 representative clips, repeated
  measured reps per count): 6 threads fastest end-to-end on both clips;
  encoder stage scales with threads, decoder stage nearly flat.
  Per-shape thread settings not pursued. Records:
  `benchmarks/runs/native/threadsweep-t{1,2,3,4,6}.jsonl`.
- GPU softmax prototype (standalone measurement including transfers,
  rows at encoder shapes): round-trip ratios 1.39–1.46 versus the CPU
  vectorized softmax — device kernel itself is fast, host round-trips
  dominate. Verdict: **REJECT integration** under the current
  host-resident activation flow; GPU encoder offload requires
  device-resident activations across blocks (separate workstream).
- E10 decoder tensor-pointer pre-resolution: parity PASS (identical
  numerics by construction) but interleaved A/B ratios 0.998–1.135,
  within/against noise. Verdict: **REJECT**; changes reverted so the
  tree matches the measured-best binary plus recorded experiments.
- Ledger 1193 rows. Current kept configuration stands: E1 SGEMV +
  E2 Release default + E5 asset cache + E6 vector exp + E7 depthwise
  restructure + group-64 Q8 default; CUDA linear lane on same source.
- Next levers: device-resident GPU encoder path (activations stay on
  device across linears/attention), quantized large-M encoder GEMM
  with proper blocking, GPU matvec efficiency, final qualification
  (clean-build A/B per publishing gates) and final report.

## Entry 12 — GPU FP32 GEMM kept; naive Q8 large-M rejected

- Standalone prototype: blocked naive Q8 GEMM versus OpenBLAS SGEMM at
  encoder shapes measured 3–30x slower (shape-dependent). Verdict:
  **REJECT** naive quantized large-M; a competitive version needs
  packed/blocked kernels beyond this session's remaining scope.
- E11 FP32 cuBLAS GEMM for multi-row linears (FP16 matvec retained for
  single-row steps): interleaved dual-process A/B is impossible on
  4 GiB VRAM (both weight caches resident -> OOM, recorded), so
  back-to-back serialized solo runs on the same subset were used.
  FP32/FP16 per-clip ratios 0.536–0.620, encoder stage 0.453–0.571,
  decoder stage 0.823–0.972, all exact. Subset aggregate RTFx: FP32
  CUDA 20.888, FP16 CUDA 12.234, CPU group-64 subset 6.156 (from its
  A/B record), CrispASR Vulkan subset 35.221 — GPU gap now about 1.7x.
  Verdict: **KEEP**, FP32 GEMM made the CUDA default in `cuda.cmake`.
  Records: `ab-cuda-fp16-solo.jsonl`, `ab-cuda-fp32-solo.jsonl`,
  `ab-cuda-fp32-dualprocess-oom.jsonl`.
- GPU softmax offload remains rejected under host-resident flow
  (Entry 11 predecessor measurement); device-resident encoder remains
  the open GPU workstream.
- Ledger 1241 rows.

## Entry 13 — Intra-encoder profile, full-corpus CUDA, qualification, final report

- Env-gated substage profiler added (default off, kept):
  `NANO_PROFILE_SUBSTAGE=1` encoder split shows feed-forward about
  51–55% of encoder time, attention projections+core about 22–27%,
  convolution about 11%, subsampling frontend about 11%.
- Full pinned-corpus CUDA run (FP32 GEMM binary): aggregate RTFx
  18.937, 28/28 exact, encoder share about 77%. Against CrispASR
  Vulkan corpus about 25.68 the gap is about 1.4x; against CrispASR
  CPU corpus about 11.0 native CUDA is about 1.7x ahead.
- Clean-build qualification: fresh default-configure CPU build
  (Release, Q8 ON) passes parity and mode smokes; interleaved A/B
  versus previous best binary ratios 0.879/0.988 (no regression).
  Clean CUDA build produced the corpus record above.
- `docs/final-report.md` written: headline table, experiment
  verdicts E1–E11, ceilings, quality gates, footprint, limitations,
  and the device-resident encoder as the next workstream.
- Ledger 1325 rows including CUDA corpus rows.

## Entry 14 — E12 fused gate+up rejected; stage-absolute analysis

- E12 (fused gate+up FFN projection, lazily cached concatenated
  weights): parity PASS, but interleaved A/B versus the group-64 Q8
  control gave per-clip ratios 0.994–1.065 (encoder fixture ratio
  1.114) — extra gate-segment copies and a worse GEMM shape at
  encoder frame counts. Verdict: **REJECT**, reverted; tree matches
  the measured-best configuration.
- Stage absolutes from existing corpus records (sequential runs,
  indicative): GPU/CPU per-clip median ratios — total 0.371,
  encoder 0.52, decoder 0.181. The GPU encoder is already about 1.9x
  the CPU encoder with FP32 GEMMs; remaining device-residency gains
  are scoped to per-linear transfer/sync overheads (small
  percentages), recorded in `docs/final-report.md`.
- Ledger rows appended for E12 arms (REJECT note). Final report
  experiment table and bottleneck section updated.

## Entry 15 — Device-resident CUDA feed-forward kept

- E13: FFN modules now run norm -> fused gate/up FP32 GEMM -> bias ->
  SiLU -> down GEMM entirely on device with one host round-trip per
  module (was one per linear). Exact transcript on smoke fixture;
  sequential solo A/B versus the FP32-GEMM CUDA binary (dual-process
  interleaving exceeds VRAM): per-clip ratios 0.736–0.813, encoder
  stage 0.622–0.785, decoder unchanged, all exact. Verdict: **KEEP**
  (`7b24ef1`).
- Full pinned-corpus CUDA rerun: aggregate RTFx 23.931 (prior CUDA
  corpus 18.937), 28/28 exact, encoder share about 70%. Against
  CrispASR Vulkan corpus about 25.68 the gap is about 1.07x; subset
  aggregate 25.689 versus CrispASR Vulkan subset 35.221 (about 1.4x).
- Naive blocked Q8 large-M GEMM prototype measured 3–30x slower than
  OpenBLAS at encoder shapes: **REJECT** (recorded in final report).
- Ledger 1505 rows. Remaining GPU work: device residency across
  attention/convolution modules; remaining CPU work: packed blocked
  quantized GEMM development and loop fusion beyond E7.

## Entry 16 — Device-resident attention + convolution kept (E14)

- E14: attention and convolution modules now run on device
  (norm/QKV/QK-norm-RoPE/scores/softmax/output and
  norm/pointwise/GLU/depthwise-BN-SiLU/pointwise), one host
  round-trip per module, host fallback preserved. Two bugs found and
  fixed by transcript/stage gates: attention output GEMM transpose
  flag, and rotary-table cache keying (pointer+shape).
- Sequential solo A/B versus FF-only CUDA binary: per-clip ratios
  0.608–0.777, encoder stage 0.532–0.671, all exact. Verdict:
  **KEEP** (`c8a0ab0`).
- Full pinned-corpus CUDA run: aggregate RTFx **33.349**, 28/28
  exact, encoder share about 59%. Against CrispASR Vulkan corpus
  about 25.68 the native CUDA path now leads by about 1.3x (subset
  37.956 vs 35.221); against CrispASR CPU corpus about 11.0 it leads
  by about 3x. CPU corpus remains 7.382 (gap about 1.5x to CrispASR
  CPU).
- Ledger 1613 rows. Remaining: subsampling frontend and decoder
  attention on device, packed quantized large-M GEMM (CPU), final
  re-qualification of the E14 binary pair.

## Entry 17 — GPU decoder-attention prototype rejected; E15 vector dot rejected

- Standalone prototype (token-step shapes, kernel plus transfers):
  GPU decoder attention measured 2.53x (self, KV resident) to 1.42x
  (cross, KV resident) slower than CPU loops, and 2.08–4.25x slower
  with per-call KV transfers. Verdict: **REJECT** device offload of
  decoder attention under current host-resident KV flow; it would
  need device KV caches plus a GEMM-based scores path (future
  workstream, bounded by decoder-attention share of decoder stage).
- E15 (AVX2 partial-sum dot in decoder attention): interleaved A/B
  ratios 0.968–1.067, decoder fixture ratio 1.017 — within noise,
  per-dot call overhead offsets vectorization at head-dim 128.
  Verdict: **REJECT**, reverted. Ledger 1661 rows.
- Standing kept configuration unchanged since E14: CPU corpus RTFx
  7.382, CUDA corpus RTFx 33.349, both 28/28 exact. Remaining open
  workstreams, honestly scoped: device-resident decoder KV caches,
  device-resident subsampling frontend, packed/blocked quantized
  large-M GEMM (needs OpenBLAS-class panel packing to beat SGEMM),
  and final re-qualification after any further kept change.

## Entry 18 — Device-resident subsampling frontend kept (E16)

- Frontend (mel convolution im2col+GEMM, two spatial depthwise
  stages, projections, channel-major transpose, output projection)
  now runs on device with one round-trip per encode. Sequential
  solo A/B versus the previous CUDA binary: encoder per-clip ratios
  0.894–1.004 (median about 0.90), totals 0.857–1.033, all exact.
  Verdict: **KEEP** (`fcf8780`).
- Full pinned-corpus CUDA rerun: aggregate RTFx **34.510** (prior
  CUDA corpus 33.349), 28/28 exact, encoder share about 60%. Against
  CrispASR Vulkan corpus about 25.68 the lead is about 1.34x.
- GPU decoder-attention prototype measured slower than CPU at token
  shapes (Entry 17) remains rejected; device KV-cache decoder
  attention is the remaining GPU workstream. CPU packed quantized
  large-M GEMM remains the remaining CPU workstream (naive prototype
  rejected at 3–30x slower than OpenBLAS).
- Ledger 1793 rows. Final report headline and experiment table
  updated.

## Entry 18 — Device KV-cache decoder attention rejected (E17)

- Implemented device-resident decoder attention (explicit per-cache
  IDs, incremental self-KV upload, one-time cross-KV upload, three
  kernels per call). First resident run exposed unbounded cache
  growth (VRAM OOM across clips); fixed with bounded eviction
  (host KV remains authoritative).
- Sequential solo A/B versus the frontend CUDA binary: per-clip
  total ratios 0.960–1.054; decoder-stage gains only on the two long
  clips (0.766–0.823), short clips neutral-to-worse (1.017–1.066).
  Verdict: **REJECT** — median effect within noise, long-clip gain
  does not offset cache-management complexity. Changes reverted;
  tree matches the E16 kept configuration.
- Standing records unchanged: CPU corpus RTFx 7.382 (28/28 exact),
  CUDA corpus RTFx 34.510 (28/28 exact) versus CrispASR CPU about
  11.0 and Vulkan about 25.68. Ledger 1841 rows.

## Entry 19 — Packed Q8 large-M GEMM prototype rejected

- Standalone register-blocked packed Q8 GEMM prototype (4-row x
  8-column microkernel, packed weight panels, per-group-64 scales)
  measured against OpenBLAS SGEMM at encoder shapes
  (M=125/250, N=768/3072, K=768/3072): Q8 prototype 35–37 GFLOPS
  versus SGEMM 334–533 GFLOPS (ratios 9.4–14.4x slower). Int8->float
  conversion overhead dominates in the compute-bound regime where
  FP32 weights fit in L3. Verdict: **REJECT** integration; a
  competitive version needs int8xint8 dot-product kernels
  (vpmaddubsw-class) with panel packing — OpenBLAS-class effort,
  out of session scope. Prototype preserved at
  `benchmarks/prototypes/q8gemm_packed_prototype.cpp`.
- No runtime change: kept configuration and corpus records stand
  (CPU 7.382, CUDA 34.510, both 28/28 exact). Ledger unchanged at
  1841 rows (microbenchmarks are not runtime rows).

## Entry 20 — Int8xint8 packed GEMM prototype rejected

- Standalone int8xint8 prototype (per-row-group activation
  quantization, saturation-safe sign-transform dot via
  vpabsb/vpsignb/vpmaddubsw/vpmaddwd, blocked loop order) measured
  against OpenBLAS SGEMM at encoder shapes: 27–29 GFLOPS single
  thread versus SGEMM 382–460 GFLOPS multithreaded (ratios
  14.0–15.7x; roughly 2.6x slower even after thread normalization).
  Max relative output error at most 0.013 (accuracy acceptable;
  speed is not). Verdict: **REJECT** integration. Together with the
  weight-only packed prototype (35–37 GFLOPS, Entry 19), quantized
  large-M GEMM beating OpenBLAS would require a packed
  OpenBLAS-class microkernel program beyond this session. Prototype
  preserved at `benchmarks/prototypes/q8gemm_i8i8_prototype.cpp`.
- No runtime change: kept configuration and corpus records stand
  (CPU 7.382, CUDA 34.510, both 28/28 exact).

## Entry 21 — Packed int8xint8 GEMM prototype rejected (OpenMP scoping run)

- Register-blocked int8xint8 prototype (per-row-group activation
  quantization, sign-transform dot, OpenMP over rows) measured at
  encoder shapes: 169–188 GFLOPS at 6 threads versus OpenBLAS SGEMM
  438–460 GFLOPS (ratios 2.4–2.7x slower); single-thread 27–29
  GFLOPS. Max relative error at most 0.013. Verdict: **REJECT**
  integration. Combined with the weight-only packed prototype
  (35–37 GFLOPS single thread), beating OpenBLAS at these shapes
  would need a panel-packed register-blocked microkernel program
  with int8xint8 register tiling — beyond this session's remaining
  scope and not evidenced as reachable. Prototype preserved at
  `benchmarks/prototypes/q8gemm_i8i8_packed_prototype.cpp`.
- No runtime change: kept configuration stands (CPU corpus 7.382,
  CUDA corpus 34.510, both 28/28 exact).

## Entry 22 — Panel-packed register-blocked int8xint8 prototype rejected

- Third prototype generation: 2x8 register tile with epi32 partial
  accumulators, L1-resident packed B panels (64 cols x 64 k-group),
  per-group scales, OpenMP over column blocks. Measured at encoder
  shapes: 139–150 GFLOPS versus OpenBLAS SGEMM 233–247 GFLOPS in the
  same run (ratios 1.61–1.76x slower; SGEMM absolute rates vary by
  session clock state, within-run ratios are the evidence). Max
  relative error at most 0.013. Verdict: **REJECT** integration.
  Register pressure (16 epi32 accumulators plus operands) and panel
  packing overheads offset the int8 instruction advantage. Prototype
  preserved at `benchmarks/prototypes/q8gemm_packed_micro_prototype.cpp`.
- Quantized large-M direction status: three prototype generations
  measured (naive blocked weight-only, int8xint8 dot, panel-packed
  register-blocked), all at least 1.6x slower than OpenBLAS SGEMM at
  equal thread counts. Closed as do-not-repeat for this session.
- No runtime change: kept configuration stands (CPU corpus 7.382,
  CUDA corpus 34.510, both 28/28 exact).

## Entry 23 — Substage profile v2: encoder is GEMM-bound

- Extended env-gated substage timers into feed-forward and
  convolution internals (default off, kept). Representative-clip
  split of encoder time: feed-forward GEMMs about 48% of encoder,
  attention projections+core about 33% (softmax alone about 1.4%),
  convolution pointwise GEMMs about 9%, subsampling frontend about
  7–11%, norms/SiLU/depthwise each at most a few percent.
- Interpretation: remaining naive-loop shares are too small for
  further loop kernels to move end-to-end results materially. The
  CPU encoder gap to CrispASR (~1.5x corpus) sits in GEMM execution
  at M=125 shapes (quantized packed prototypes measured slower than
  OpenBLAS SGEMM in three generations) and in per-call overheads
  around them. Recorded in `docs/profile-analysis.md` section 9.
- No runtime change to kept paths (profiling is gated and inert by
  default). Standing records: CPU corpus 7.382, CUDA corpus 34.510,
  both 28/28 exact.

## Entry 24 — Batched attention GEMM rejected (E18)

- Microbenchmark first: batched per-head GEMMs (weak-symbol guarded
  `cblas_sgemm_batch`) measured about 10% faster than the per-head
  loop at attention shapes. Integrated behind the weak symbol with
  per-head loop fallback; parity PASS.
- Interleaved A/B versus the group-64 Q8 control: per-clip ratios
  0.889–1.051, encoder fixture ratio 1.013 — within noise. The
  microbenchmark gain dilutes below detection end-to-end (attention
  core is about 18% of encoder). Verdict: **REJECT**, reverted so
  the tree matches the measured-best configuration (substage
  profiling retained).
- Ledger 1889 rows. Standing records unchanged: CPU corpus 7.382,
  CUDA corpus 34.510, both 28/28 exact.

## Entry 25 — SMT thread extension and cold-SGEMM measurement

- Thread sweep extension (back-to-back runs at 6/8/12 threads,
  2 representative clips): totals flat-to-worse above 6 threads
  (6-thread control remains best end-to-end; 12 threads improves
  the long clip's encoder stage but regresses its decoder stage).
  Per-shape and SMT thread settings closed as no-gain.
- Cold-weight SGEMM microbenchmark at FFN shape (125x3072x768,
  8 rotating 9.4 MB weight buffers): 339 GFLOPS default threads /
  245 GFLOPS at 6 threads versus hot 381/341 GFLOPS. Per-call
  packing plus RAM streaming costs at most about 28% — not the
  main gap. Best int8 prototype (169–188 GFLOPS) remains below even
  cold SGEMM at matched threads.
- No runtime change. Standing records: CPU corpus 7.382, CUDA
  corpus 34.510 (Entry 18). Ledger 1907 rows.

## Entry 26 — Panel-packed register-blocked int8 GEMM prototype rejected

- Fourth prototype generation: 4x4 register tile with epi32 partial
  accumulators over k-chunks, packed B panels (64 cols x 64 k-group,
  packed once outside timing), per-group scales, OpenMP over column
  blocks. Measured against cold-weight OpenBLAS SGEMM (8 rotating
  FP32 buffers, 6 threads) at encoder shapes: 124–137 GFLOPS versus
  SGEMM 236–269 GFLOPS (ratios 1.79–2.16x slower). Max relative
  error at most 0.013. Verdict: **REJECT** integration.
- Quantized large-M status: four prototype generations measured
  (naive blocked weight-only, int8xint8 dot, packed 2x8, panel-packed
  4x4), all at least 1.6x slower than OpenBLAS SGEMM at matched
  thread counts. Direction closed for this session; beating SGEMM
  needs a dedicated packed-kernel program with panel-resident
  microkernels amortized over a resident process, beyond remaining
  scope. Prototype preserved at
  `benchmarks/prototypes/q8gemm_panel_micro_prototype.cpp`.
- No runtime change: CPU corpus 7.382, CUDA corpus 34.510, both
  28/28 exact.

## Entry 27 — Int8xint8 decoder matvec kept (E19); CrispASR stage comparison

- Diagnostic (CrispASR bench env, same clips, SEPARATE session runs):
  stage gaps versus native are encoder about 1.6–1.7x and decoder
  about 1.9–2.8x per token. Decoder per-token cost identified as
  the larger target.
- E19: single-row Q8 matvec rewritten as int8xint8 dot products
  (per-row-group activation quantization, saturation-safe
  vpabsb/vpsignb/vpmaddubsw/vpmaddwd, epi32 partial accumulators,
  runtime AVX2/FMA guard with SGEMV fallback). Parity PASS with
  exact transcript. Interleaved A/B versus weight-only Q8 control:
  per-clip ratios 0.837–1.019, decoder fixture ratio 0.751, all
  exact. Full corpus: aggregate RTFx **8.426** (prior 7.382),
  28/28 exact; decoder share fell from about 55% to about 39%.
  Verdict: **KEEP** (`1eccf6a`). Against CrispASR CPU corpus about
  11.0 the gap narrows to about 1.3x.
- CUDA path unchanged by E19 (device matvec takes precedence;
  int8xint8 kernel is the CPU fallback for small tensors).
- Ledger 2039 rows.

## Entry 28 — GEMM layout microbenchmarks rejected (pre-transposed, batched)

- Cold-weight SGEMM layout comparison at FFN shapes (interleaved
  reps, rotating buffers): pre-transposed weights (NoTrans) versus
  current TransB layout ratios 1.052 / 0.968 / 0.969 by shape —
  neutral and shape-dependent. Batched gate/up pair via
  `cblas_sgemm_batch` measured about 2x slower than two sequential
  GEMMs. Verdict: **REJECT** both; no integration. Prototype:
  `benchmarks/prototypes/sgemm_layout_prototype.cpp`.
- SGEMM absolute rates vary strongly by session clock state
  (observed 233–533 GFLOPS across runs at nominally identical
  shapes/threads); within-run interleaved ratios remain the
  primary evidence standard for this project.
- No runtime change: CPU corpus 7.382, CUDA corpus 34.510, both
  28/28 exact. CPU encoder GEMM path stays on OpenBLAS TransB.

## Entry 28 — Clean-build re-qualification on final source

- Fresh default builds from the final tree (`9ab72ef`): CPU
  (Release, Q8 ON) and CUDA (FP32 GEMM default ON, Q8 ON) configure
  verified from cache flags.
- Parity gate: clean CPU binary PASS on all dumped stages with
  exact transcript; clean CUDA binary fixture smoke exact.
- Interleaved A/B clean versus recorded-best CPU binary (6 measured
  reps, 4 clips): ratios 0.845–1.066, all exact. An initial 3-rep run
  showed a thermal artifact on one clip (package 93–99 °C, both arms
  slowing mid-run); the 6-rep rerun is the recorded evidence.
- Full-corpus reruns on clean binaries under sustained thermal load:
  CPU aggregate RTFx 6.445 and CUDA aggregate RTFx 31.706, both
  28/28 exact (prior session aggregates 8.426 / 34.510; cross-session
  variance from clock state, within-run ratios primary).
- Ledger 2255 rows. Final report qualification section updated.

## Entry 29 — Panel-packed 1x8 int8 GEMM prototype rejected

- Fifth prototype generation: 1x8 register tile with eight
  independent epi32 accumulators over k-chunks, packed B panels
  (packed once outside timing), per-group scales, OpenMP over
  column blocks. Measured against cold-weight OpenBLAS SGEMM at
  encoder shapes: 89–161 GFLOPS versus 243–400 GFLOPS (ratios
  2.38–2.93x slower). Max relative error at most 0.013.
  Verdict: **REJECT** integration.
- Quantized large-M status after five generations (naive blocked,
  dot-product OMP, packed 2x8, packed 4x4, panel-packed 1x8): none
  beats OpenBLAS SGEMM at M=125 encoder shapes under matched thread
  counts. Direction closed for this session; a competitive kernel
  needs an OpenBLAS-class packed microkernel program with
  longer-horizon validation. Prototype preserved at
  `benchmarks/prototypes/q8gemm_panel_1x8_prototype.cpp`.
- No runtime change: CPU corpus 7.382 (later 8.426 with E19),
  CUDA corpus 34.510, both 28/28 exact.

## Entry 30 — Panel-packed 2x4 int8 GEMM rejected; CPU plateau verdict

- Sixth prototype generation: 2x4 register tile (8 epi32
  accumulators), B panels packed once outside timing, per-group
  scales, OpenMP over column blocks. Cold-weight protocol versus
  OpenBLAS SGEMM at encoder shapes: 156–195 GFLOPS versus
  365–408 GFLOPS (ratios 2.07–2.48x slower). Max relative error at
  most 0.013. Verdict: **REJECT** integration. Prototype preserved
  at `benchmarks/prototypes/q8gemm_panel_2x4_prototype.cpp`.
- **CPU plateau verdict (recorded in final report):** CPU encoder
  GEMM path is at a measured plateau on OpenBLAS FP32 SGEMM for
  this session. Six quantized prototype generations and all
  layout/thread/codegen variants measured neutral or slower under
  parity and interleaved gates. Closing the remaining ≈1.3x gap
  to CrispASR CPU needs a dedicated packed-kernel program beyond
  session scope.
- No runtime change: CPU corpus 8.426, CUDA corpus 34.510, both
  28/28 exact (qualification session reruns: 6.445 / 31.706 under
  thermal load).

## Entry 31 — Warp-kernel device decoder attention rejected (E20)

- Reimplemented device decoder attention with a warp-per-head kernel
  (shuffle reductions, no block syncs in the score loop), explicit
  KV-cache IDs with bounded eviction, incremental self-KV upload.
  Two bugs found via transcript/stage gates: an exp-loop stride
  error (every lane summed the full row) and missing warp barriers.
  After fixes: transcript exact on the fixture.
- Sequential solo A/B versus the frontend CUDA binary (dual-process
  interleaving exceeds VRAM): per-clip total ratios 1.014–1.050,
  decoder-stage ratios 1.054–1.146 — consistently slower at token
  shapes despite the redesigned kernel; per-call launch and
  transfer overheads dominate. Verdict: **REJECT**, reverted so the
  tree matches the E16 kept configuration.
- Decoder attention device offload is now rejected in two kernel
  designs (block-per-head E17, warp-per-head E20). A viable design
  needs device-resident decoder state (weights/KV/activations stay
  on device across steps) — scoped future workstream.
- Ledger 2303 rows. Standing records unchanged: CPU corpus 8.426,
  CUDA corpus 34.510, both 28/28 exact.

## Entry 32 — Device-resident decoder session rejected (E21)

- Implemented full device-resident decoder continuation (KV uploads
  once, all token steps on device: FP16 GEMVs, warp attention,
  device norms/RoPE/SiLU/residuals, device argmax; only token IDs
  cross to host). Two bugs found via gates: exp-loop stride error
  and missing warp barriers; after fixes the fixture transcript is
  exact, but longer clips diverge at generated token about 41
  (token-trace comparison vs host path, deterministic). Sequential
  norms and accurate reciprocal-sqrt did not move the divergence
  point — remaining deltas are FMA contraction and reduction
  ordering in device kernels versus host arithmetic.
- Sequential solo A/B versus the frontend CUDA binary: totals
  1.014–4.593x (worse), exactness fails on 3/4 clips. Verdict:
  **REJECT**, reverted so the tree matches the E16 kept
  configuration. Device-resident decoder state is now rejected in
  three designs (block-per-head E17, warp-per-head E20,
  full-session E21); a viable version needs host-matching numerics
  throughout plus residency — future workstream.
- Ledger 2327 rows. Standing records unchanged: CPU corpus 8.426,
  CUDA corpus 34.510, both 28/28 exact.

## Entry 33 — Host-numerics-matching decoder session rejected (E22)

- Rebuilt the device-resident decoder session with bit-matching
  kernels: sequential-order score/output accumulation with explicit
  round-to-nearest mul/add, scalar replica of the host vector-exp
  polynomial (same FMA op sequence), sequential-sum norm kernels,
  tie-exact argmax. Fixture transcript exact, but token traces still
  diverge from the host path at generated token about 24 (Korean)
  and about 41 (Arabic); solo A/B totals 1.014–4.593x slower with
  exactness failing on 3/4 clips.
- Verdict: **REJECT**, reverted so the tree matches the E16 kept
  configuration. Device-resident decoder state is now rejected in
  four designs (E17 block-per-head, E20 warp-per-head, E21
  full-session, E22 bit-matching session). Remaining numeric deltas
  (exp polynomial rounding at range-reduction boundaries, GEMV
  accumulation) are not removable without bit-identical device/host
  arithmetic throughout — future workstream only.
- Ledger 2351 rows. Standing records unchanged: CPU corpus 8.426,
  CUDA corpus 34.510, both 28/28 exact.

## Entry 34 — Final-source verification and plateau recording

- Fresh default builds from the current tree (CPU Release/Q8 ON;
  CUDA with FP32-GEMM and Q8 defaults ON) verified from cache flags.
- Parity gate PASS (all stages, exact transcript); CUDA fixture
  smoke exact; CTC timing, boundary timing, and forced alignment
  each return aligned chunks on the clean CPU binary.
- Plateau outcome recorded in `task_plan.md` (session outcome
  section) and `docs/final-report.md` (session plateau summary):
  after the last kept improvements, all further tested hypotheses
  were rejected on evidence. Remaining gaps require longer-horizon
  programs (packed quantized GEMM; bit-identical device/host
  decoder arithmetic), explicitly out of session scope.

## Entry 35 — Decoder divergence margin diagnostic (E22 follow-up)

- Temporary margin instrumentation on the host path (reverted after
  measurement): top-2 logit margins per position on the Korean clip
  are at least 0.249 (at the E22 divergence position), and CPU-Q8
  versus CUDA-FP16 margin differences are only about 0.02–0.05.
  The E22 device session's logit error at divergence therefore
  exceeds acceptable numeric noise by roughly 5–10x — a systematic
  kernel/wiring difference remains unidentified after sequential-sum
  norms, accurate reciprocal-sqrt, exp-polynomial FMA matching, and
  tie-exact argmax. Further bisection cycles were judged not
  worthwhile against the two prior rejected designs; the recorded
  verdict stands: device-resident decoder state requires a
  bit-identical arithmetic program validated over a longer horizon,
  out of session scope.

## Entry 36 — Panel-packed 2x8 per-row-scale int8 GEMM rejected

- Seventh prototype generation: 2x8 register tile with eight
  independent epi32 accumulators persisting over the full K
  dimension (per-row weight/activation scales, one horizontal
  reduction per output), B panels packed once outside timing,
  activation quantization inside timing, OpenMP over column
  blocks. Cold-weight protocol versus OpenBLAS SGEMM at encoder
  shapes: 197–344 GFLOPS versus 290–452 GFLOPS (ratios 1.26–2.29x
  slower; closest on the FFN gate shape). Max relative error at
  most 0.017. Verdict: **REJECT** integration.
- Quantized large-M status: seven prototype generations measured,
  all slower than OpenBLAS SGEMM at matched thread counts.
  Direction remains closed for this session. Prototype preserved
  at `benchmarks/prototypes/q8gemm_panel_2x8_perrow_prototype.cpp`.
- No runtime change: CPU corpus 8.426, CUDA corpus 34.510, both
  28/28 exact.

## Entry 37 — Corpus logit-margin diagnostic

- Margin instrumentation on the host CPU path across all 28 pinned
  clips (2050 generated tokens): minimum margins per clip range
  from 0.0083 (Greek long clip) upward; only 3 tokens below 0.05,
  6 below 0.1, 14 below 0.25. The Arabic clip on which the E22
  device session diverged has a minimum margin of 0.92, so that
  divergence required a logit error above about 0.46 — systematic,
  not a near-tie flip. This strengthens the E22 rejection rationale
  (unidentified systematic kernel/wiring difference) and bounds
  acceptable device numeric deltas at roughly 0.004 on this corpus
  for exactness preservation.
- No runtime change. Standing records: CPU corpus 8.426, CUDA
  corpus 34.510, both 28/28 exact.

## Entry 38 — E22 kernel-level isolation: kernels bit-match, wiring at fault

- Standalone verification of the E22 sequential kernels against host
  reference implementations (random inputs, token-step shapes):
  rms_norm_seq max diff 0; qknorm_rope_seq max diff 0;
  attention trio (scores/softmax/output) max diff 1.5e-08; silu_mul
  max diff 4.8e-07. The kernels themselves are correct.
- Combined with Entry 37 (divergence requires logit error above
  about 0.46 on the Arabic clip), the E22 session fault is in
  session wiring/state (KV upload, rotary tables, or buffer reuse
  across steps), not in the arithmetic kernels. Identifying it
  needs per-layer state dumps from a rebuilt session — judged not
  worthwhile against the two prior rejected designs; the recorded
  verdict stands. Test preserved at
  `benchmarks/prototypes/e22_seq_kernels_test.cu`.
- No runtime change: CPU corpus 8.426, CUDA corpus 34.510, both
  28/28 exact.

## Entry 39 — Device-resident decoder session kept (E23)

- Root cause of E21/E22 divergence identified by inspection against
  the host step order: host cross-attention Q receives RMSNorm only
  (no RoPE), while E21/E22 sessions wrongly applied RoPE to cross Q.
  E23 rebuilds the session with a norm-only cross-Q kernel
  (`qknorm_seq_kernel`), sequential-sum norms, accurate reciprocal
  sqrt, FMA-matched exp polynomial, and sequential attention
  accumulation.
- Fixture and previously-diverging clips (Arabic, Korean) now exact.
  Sequential solo A/B versus the frontend CUDA binary: decoder-stage
  ratios 0.911–0.970 on all four clips, totals 0.984–1.011, all
  exact. Full corpus: aggregate RTFx 40.563 (prior CUDA corpus
  34.510 in a different clock session), 28/28 exact. Verdict:
  **KEEP** (`8a46eff`).
- Ledger 2483 rows. Standing records: CPU corpus 8.426 (28/28),
  CUDA corpus 40.563 (28/28) in the latest session (34.510 in the
  prior session; cross-session aggregates carry clock variance).

## Entry 39 — Panel-packed 4x8 int8 GEMM prototype rejected (generation eight)

- MR=4xNR=8 register-blocked prototype (32 epi32 accumulators in a
  stack array, B panels packed once outside timing, activation
  quantization plus panel access inside timing, OpenMP over column
  blocks) measured interleaved against cold-weight OpenBLAS SGEMM
  at encoder FFN shapes: 97–126 GFLOPS versus 346–373 GFLOPS
  (ratios 2.74–3.86x slower). Max relative error at most 0.024.
  Verdict: **REJECT** integration.
- Register pressure from 32 accumulators dominates: spill traffic
  to stack every k-chunk outweighs panel reuse. Across eight
  generations the best relative result remains the simple OpenMP
  int8 dot prototype (169–188 vs 438–460 GFLOPS in its session).
  Direction stays closed for this session. Prototype preserved at
  `benchmarks/prototypes/q8gemm_panel_4x8_prototype.cpp`.
- No runtime change: CPU corpus 8.426, CUDA corpus 34.510 (latest
  session 40.563 with device decoder session), both 28/28 exact.

## Entry 40 — Per-layer state diagnostic confirms E23 wiring fix

- Temporary env-gated state dumps (reverted after measurement):
  decoder x-state after each token step, device session versus host
  loop on the previously diverging Arabic clip. Session states track
  host-loop CUDA states to about 1e-3 absolute (first-8 elements,
  positions 6-11; RMS values match to about 1e-4 relative), versus
  the >0.46 logit error implied by the E22 divergence. This confirms
  at state level that the E22 systematic fault was the cross-Q RoPE
  wiring error fixed in E23, with remaining deltas at FP16-GEMV /
  reduction-order noise level — consistent with the kept E23
  configuration passing the full corpus at 28/28 exact.
- No runtime change from this diagnostic (instrumentation reverted).

## Entry 41 — Panel-packed 4x8 with activation panels rejected (generation nine)

- MR=4xNR=8 register-blocked prototype with B panels packed once
  and activation panels packed per call (quantize+pack inside
  timing), interleaved cold-weight protocol versus OpenBLAS SGEMM
  at FFN shapes: 127–180 GFLOPS versus SGEMM 403–432 GFLOPS
  (ratios 2.24–3.39x slower). Max relative error at most 0.024.
  Verdict: **REJECT** integration. Prototype preserved at
  `benchmarks/prototypes/q8gemm_panel_4x8_apack_prototype.cpp`.
- Activation panel packing improved over the unpacked 4x8 attempt
  (97–126 GFLOPS) but remains far behind SGEMM. Nine generations
  now measured; direction stays closed for this session.
- No runtime change: CPU corpus 8.426, CUDA corpus 34.510 (latest
  session 40.563 with device decoder session), both 28/28 exact.

## Entry 42 — Panel-packed 8x8 float-accumulator GEMM kept for M<=256 (E24)

- Generations 10-11 changed the accumulation strategy: weights stay
  int8 (group-64 scales), activations stay FP32, and accumulators are
  float vectors over output columns (no sign-transform dot, no
  activation quantization, no horizontal reductions). 4x8 measured
  340-348 GFLOPS vs cold SGEMM 374-402 (1.10-1.16x slower, rejected);
  8x8 measured 470-495 vs 415-425 (ratios 0.84-0.90) at M=125 FFN
  shapes. MB-outer loop variant tested at M=618 still loses on the
  K=3072 shape (1.10x slower than SGEMM), so dispatch is guarded to
  16 <= M <= 256 rows; larger M falls back to OpenBLAS SGEMM.
- Integration (`ef510cc`): panel cache built once per weight per
  resident process from the existing MSE-shrink quantized cache,
  repacked as [block-of-8][K][8]; OpenMP (scoped to model.cpp only,
  passive wait defaults set in main) parallelizes over column
  blocks with thread count from OpenBLAS settings; NANO_NO_PANEL=1
  disables. Cold cache build costs about 11 s per process (warm-up
  rep absorbs it in resident runs).
- Parity: strict FP32 stage gate fails for this path as expected for
  int8 encoder weights (encoder rel RMS 0.010, cosine 0.99995019;
  ctc_state 0.0021; boundary_state 0.0037 vs control ~1e-6), with the
  fixture transcript still exact. Quality judged on corpus/mode
  exactness instead: full pinned corpus 28/28 exact; boundary/CTC
  modes exact with timestamp-agreement metrics identical to the E19
  control; forced-mode word times bit-identical to control on the
  four checked clips.
- Interleaved A/B vs the true E19 control binary (an earlier A/B
  used a stale pre-E19 control and was discarded): totals
  0.810-1.099 over six clips, encoder 0.63-0.76 on short clips
  (M~125), neutral within arm variance on long fallback clips, all
  exact. Full corpus solo: aggregate RTFx 10.242, 28/28 exact
  (cross-session variance vs the E19 8.426 record applies; within-run
  ratios are primary). Verdict: **KEEP** (`ef510cc`).
- Ledger 2687 rows. Standing records: CPU corpus 10.242 (28/28),
  CUDA corpus 40.563 (28/28). CPU gap to CrispASR CPU (~11.0) narrows
  to about 1.1x on corpus aggregate; large-M panel shapes remain
  SGEMM-bound.

## Entry 43 — Panel dispatch extended to M<=512 for K<=1024 (E24b)

- Large-M shapes measured at the corpus-relevant sizes (M=313/438):
  panel wins gate/up (N=3072,K=768) at 0.76-0.93x vs cold SGEMM but
  is neutral-to-losing on down-projection (N=768,K=3072) and noise
  on 768x768; prototype cold numbers swing ±15% between runs, so the
  integrated interleaved A/B decided. Dispatch v2: panel for
  M<=256 any K, plus 256<M<=512 when K<=1024 (`d73261e`). A
  head-to-head variant including K=3072 up to M=512 measured neutral
  (weighted 0.994) and was not adopted.
- Interleaved A/B vs E19 control on long clips (el/ja/ko/en/fr):
  weighted total ratio 0.928, encoder 0.73-1.02, all exact. Modes on
  long clips: boundary/CTC exact with within-80/160ms agreement
  fractions 1.0 in both arms; el fully identical; ja boundary shifts
  ≤1 frame on 4 endpoints and forced ≤2 frames (0.16 s) on 9
  endpoints — recorded drift, median agreement unchanged.
- Full corpus solo: aggregate RTFx 11.355, 28/28 exact (vs v1
  10.242 and E19 8.426 in earlier sessions; within-run A/B ratios
  remain primary). Verdict: **KEEP** (`d73261e`). Ledger 2855 rows.
- Standing records: CPU corpus 11.355 (28/28; nominally at parity
  with CrispASR CPU ~11.0 on aggregate, cross-session caveat), CUDA
  corpus 40.563 (28/28). Remaining SGEMM-bound: K>1024 linears above
  M=256 (FFN down-projection on long clips) and any M>512.

## Entry 44 — Same-session CrispASR CPU comparison; NR16 integration rejected

- Same-session serialized pinned-corpus CPU runs (back-to-back,
  bracketed): CrispASR Q8_0 CPU aggregate RTFx 13.969 and 14.153
  (27/28 exact-flag), native panel2 (E24b) 11.525 with 28/28 exact
  between them. Native is slower on all 28 clips per-clip
  (1.08-1.54x; worst on short decoder-heavy clips). The earlier
  cross-session "parity with CrispASR ~11.0" reading is corrected:
  same-session aggregate gap is about 1.21x to CrispASR CPU.
- NR16xMR8 panel variant (prototype wins at M=313/125 in both spin
  modes, including the K=3072 down-projection at 0.75-0.82x vs cold
  SGEMM) was integrated two ways and measured interleaved against
  the kept NR8 panel: NR16-everywhere wins long-clip encoder
  (0.80-0.94) but loses short clips (1.10-1.13), corpus-weighted
  ~0.983; dual-width dispatch (NR8 short / NR16 long) wins long
  encoder (0.85-0.91) but shows short-clip regressions, weighted
  ~1.000. Neither clears the keep bar; integration reverted, kept
  configuration remains E24b (`d73261e`). Prototypes and A/B records
  preserved (`q8gemm_panel_nr16_prototype.cpp`, ab-cpu-panelNR8-vs-NR16,
  ab-cpu-panelv2-vs-dual).
- Ledger 3251 rows. Standing records: CPU corpus 11.355-11.525
  (28/28, session-dependent), CUDA corpus 40.563 (28/28); same-session
  CrispASR CPU 13.97-14.15 remains the CPU target.

## Entry 45 — Decoder-stage profile; scoped-simd and blk8 matvec rejected

- Temporary env-gated substage timers in the decoder (reverted after
  measurement; external load spikes during the session required
  re-runs on a quiet machine). Clean split on the worst short clip
  (de, 63 tokens, pass 2): FFN linears ~41% of profiled decoder,
  self-attention block ~28%, cross block ~17%, final logits ~12%,
  constructor ~2%. Attention score/softmax/output loops, RMSNorm,
  RoPE, and SiLU together are ~0.4% — vectorizing them cannot move
  the stage. All four major sections are int8xint8 matvec bound.
- Scoped `-fopenmp` on decoder.cpp (activating the existing
  `#pragma omp simd` reductions): decoder-stage ratios 0.97-1.01,
  null. **REJECT** (CMakeLists reverted).
- Row-blocked blk8 matvec prototype (bit-identical outputs) measured
  0.59-0.70x vs the kept kernel at FFN shapes in a hot best-of loop
  but 1.22-1.45x slower on the 16.8 MB logits streaming shape.
  Integrated behind a ≤4M-element dispatch it measured 1.05-1.15x
  SLOWER in the decoder stage on all five A/B clips (cold streaming
  token steps vs hot prototype loop). **REJECT** integration
  (reverted; kept configuration remains E24b `d73261e`). Prototype
  preserved at `benchmarks/prototypes/matvec_blk8_prototype.cpp`.
  Lesson recorded twice now (NR16, blk8): hot-loop prototype wins
  do not transfer to cold interleaved token-step streaming;
  integrated interleaved A/B is the only trusted gate.
- Ledger 3371 rows. Standing records unchanged: CPU corpus
  11.355-11.525 (28/28), CUDA corpus 40.563 (28/28); same-session
  CrispASR CPU 13.97-14.15 remains ~1.21x ahead on aggregate.

## Entry 46 — Cold-streaming matvec variants all neutral (prototype rejects)

- Cold token-step protocol built (24 rotating weight buffers +
  32 MB cache-eviction churn between timed calls, interleaved
  kernel order, median timing) after hot-loop prototypes misled
  twice. Variants vs the kept q8_matvec at FFN shapes:
  CrispASR-style contiguous blocked layout ([rowblock][group][8][64],
  single sequential stream): median ratios 0.94-1.19 across shapes
  and runs, inconsistent sign — neutral. Parallel row-split
  (6 threads): 0.89-1.57, neutral-to-worse (attn shapes worst).
  Dual-accumulator (even/odd chunk) kernel: 1.10-1.53x slower on
  every shape. All **REJECT** at prototype stage; no integration
  attempted. Prototype preserved at
  `benchmarks/prototypes/matvec_cold_prototype.cpp`.
- Interpretation: at cold streaming the kept kernel runs at
  ~8 GB/s effective (2.36 MB per FFN proj in ~0.29 ms); neither
  thread parallelism nor layout nor latency-chain restructuring
  moves it, consistent with a socket streaming/latency plateau for
  this access pattern. The remaining lever with a mechanism to
  halve streamed bytes is 4-bit weight-only quantization (quality
  gate risk; not attempted this session).
- No runtime change: kept configuration remains E24b (`d73261e`);
  CPU corpus 11.355-11.525 (28/28), CUDA corpus 40.563 (28/28);
  same-session CrispASR CPU 13.97-14.15 remains ~1.21x ahead.

## Entry 47 — 4-bit weight-only matvec neutral cold; matvec direction exhausted

- 4-bit group-64 symmetric weight-only matvec prototyped under the
  cold token-step protocol (nibble unpack via cvtepu8/unpack/packs to
  epi8 code-8, same sign-transform dot core): median ratios vs the
  kept int8 kernel 0.98-1.08x across FFN/attn/logits shapes over two
  runs — halving streamed bytes does not speed the kernel up, so it
  is instruction/latency bound, not byte bound. Error vs FP32:
  relative RMS 0.014-0.020 (int8: 0.0006), i.e. ~30x the error for
  no gain. Verdict: **REJECT** at prototype stage; no integration.
  Prototype preserved at `benchmarks/prototypes/matvec_q4_prototype.cpp`.
- Matvec variant tally: interleaved blk8 (integrated slower),
  contiguous blocked layout (neutral cold), parallel row-split
  (neutral cold), dual-accumulator (slower cold), 4-bit (neutral
  cold, worse error), scoped simd reductions (null). The kept
  int8xint8 kernel at ~8 GB/s effective cold streaming is the
  plateau for this access pattern on this socket.
- No runtime change: kept configuration remains E24b (`d73261e`);
  CPU corpus 11.355-11.525 (28/28), CUDA corpus 40.563 (28/28);
  same-session CrispASR CPU 13.97-14.15 remains ~1.21x ahead.

## Entry 48 — Encoder substage profile (long clip); fused gate+up rejected

- Substage profile on the long Greek clip (steady pass, cache
  builds removed by differencing 1x/2x resident runs): encoder
  ~2.32 s = FFN GEMMs 1.24 s (53%), attn projections 0.34 s (15%),
  conv projections 0.25 s (11%), attn core 0.18 s (8%), frontend/
  pre 0.21 s (9%), norms/SiLU/softmax ~2%. Host-loop shares remain
  small; GEMM time dominates, split between panel gate/up +
  attention projections and the SGEMM down-projection.
- Fused gate+up panel hypothesis (shared activation broadcasts),
  cold interleaved prototype at M=313: fused NR8 vs separate NR8
  pair 0.98-1.00x (neutral); fused NR16 vs separate NR16 1.15-1.24x
  slower (accumulator register pressure). Separate panel pair vs
  SGEMM pair: 0.89-0.97x (current path confirmed). Verdict:
  **REJECT** fusion at prototype stage. Prototype preserved at
  `benchmarks/prototypes/fused_gateup_prototype.cpp`.
- No runtime change (kept E24b `d73261e`); the same-session corpus
  evidence of Entry 44 therefore stands without rerun: native
  11.525 vs CrispASR CPU bracketed 13.969-14.153.

## Entry 49 — Restricted NR16 down-projection integration rejected

- NR16 panel restricted to K>1024 at M>256 (NR8 elsewhere) built
  and interleaved-A/B-tested against kept E24b on long clips plus a
  short-clip control, two runs (second with clip order rotated,
  first run's record superseded): long-clip encoder ratios
  0.78-1.00 (ja/el/en wins, ko neutral), totals 0.85-1.00 — but the
  short French clip, whose dispatch path is identical NR8 in both
  binaries, measured 1.20-1.23x encoder in the NR16 binary in both
  runs (code-layout/icache side effect of the wider kernel's
  presence). Corpus-weighted effect neutral (~1.00). Verdict:
  **REJECT** integration; reverted to kept E24b (`d73261e`, rebuilt
  and smoke-verified). Record preserved at
  `benchmarks/runs/native/ab-cpu-e24b-vs-nr16down.jsonl`.
- No corpus re-check needed: no runtime change vs Entry 44
  same-session evidence (native 11.525 vs CrispASR CPU bracketed
  13.969-14.153). Ledger 3431 rows.

## Entry 50 — Frontend parallelization rejected; background-load note

- OpenMP parallel-for over pre_encode serial position loops
  (mel_convolution gather, spatial_depthwise x2, flattened
  transpose; bit-identical outputs) interleaved-A/B vs kept E24b:
  encoder ratios 0.97-1.16 across five clips (one marginal win,
  four losses), totals 0.98-1.09. Verdict: **REJECT** (reverted
  encoder.cpp/CMakeLists). The frontend serial loops are not the
  encoder bottleneck despite the pre substage share (SGEMM and
  vectorized SiLU dominate it).
- Measurement hygiene: several earlier impaired runs traced to
  external background load (concurrent 100x-engineer node test
  suites, load average 20-26, verified via ps; not this session's
  processes). Timed runs now gated on load average < ~3.
- No runtime change: kept E24b (`d73261e`); CPU corpus
  11.355-11.525 (28/28), CUDA corpus 40.563 (28/28); same-session
  CrispASR CPU 13.97-14.15 remains ~1.21x ahead. Ledger 3491 rows.

## Entry 51 — Parallel decoder matvec kept (E26); CrispASR dispatch mapped

- CrispASR checkout inspection (subagent map + direct greps):
  single ggml threadpool (6 threads in pinned runs) executes
  everything including 1-row decoder matvecs; weights repacked to
  q8_0_4x8 for mul_mat GEMM/GEMV kernels; converter-fused QKV and
  gate_up tensors (single mul_mat each); ggml_swiglu fused op;
  encoder flash-attn on strided views (CPU default); BN folded
  into depthwise convs; direct conv kernels. Largest transferable
  difference: multithreaded decoder matvec.
- Earlier parallel-matvec cold prototype measured neutral because
  cache-eviction churn between calls let the OpenMP pool sleep;
  back-to-back hot-pool protocol shows 0.41-0.61x. Integrated as
  `#pragma omp parallel for` row-split in q8_matvec (threshold
  >=256K elements; aq/sa changed thread_local->local after a
  worker-thread crash on empty thread_local buffers). Interleaved
  A/B vs E24b: decoder ratios 0.53-0.67, totals 0.724-0.872, all
  exact; boundary/CTC/forced outputs bit-identical to control.
  Verdict: **KEEP** (`cc6e8b2`).
- Same-session serialized bracket (slower-clock session, load
  elevated throughout): CrispASR 12.063 / native-E26 10.596
  (28/28 exact, decoder share 44.8% -> 28.3%) / CrispASR 11.856.
  Aggregate gap narrows from ~1.21x (Entry 44) to ~1.13x.
  Encoder is now 71% of native time; remaining CrispASR edges are
  encoder-side (repacked GEMM kernels, fused QKV/gate_up tensors,
  flash attention).
- Ledger 3827 rows.

## Entry 52 — Fused-QKV panel GEMM rejected (immaterial vs noise)

- Fused QKV prototype (concatenated [2304,768] panel weights packed
  once vs 3 separate panel GEMMs): correct (maxdiff 0 after fixing
  the checker's stride bug) and 0.87-1.01x vs separate at M=313
  across three cold interleaved runs — suggestive ~11% of
  attn_proj in two runs, inconsistent in one.
- Integrated behind panel_linear3 in encoder self-attention
  (fallback to separate projections when ineligible) and
  interleaved-A/B-tested vs kept E26 binary: encoder ratios
  0.87-1.04 with mixed signs across five clips, totals 0.89-0.97
  driven by session drift in the unchanged decoder stage. The
  theoretical ceiling (~11% of the 15% attn_proj share ≈ 1.7%
  encoder) is below the integrated noise floor. Verdict:
  **REJECT** integration (reverted; kept E26 `cc6e8b2`). Prototype
  preserved at `benchmarks/prototypes/fused_qkv_prototype.cpp`.
- Flash-style encoder attention not prototyped: attn_core is 8%
  of encoder with scores already blocked at 128 query rows, and
  online-softmax reordering would add parity drift on top of the
  int8 panel deviation for an expected ≤2-3% encoder gain.
- No corpus re-check: no runtime change vs Entry 51 bracket
  (native-E26 10.596 vs CrispASR 11.856-12.063 same-session).
  Ledger 3887 rows.

## Entry 53 — Flash-style attention variants rejected

- Encoder attn_core split (steady, long clip): softmax ~45% of
  core, QK/AV SGEMMs ~55%; core is 8% of encoder.
- Prototype (cold interleaved, T=313/125): parallel-softmax
  restructuring (full per-head scores + one OpenMP region/layer)
  measured 0.48-0.67x of current blocked path attn-only, near
  bit-identical. Online-softmax flash blocks (QB32/KB32 SGEMM
  blocks + rescale) measured 0.50-0.71x but maxdiff ~0.8-1.0 vs
  current (implementation bug; also slower than par-softmax) —
  dropped without debugging given the ceiling.
- Integrated par-softmax behind rows>=64 dispatch (first A/B
  caught an AV-GEMM transpose bug in the new code — wrong
  transcripts, fixed to CblasNoTrans; second A/B exact
  everywhere): encoder ratios 0.94-1.25 mixed signs across five
  clips (fr +25% encoder). Prototype attn-only win does not
  transfer integrated (region wakeups per layer + full-T GEMM
  shape effects). Verdict: **REJECT** (reverted; kept E26
  `cc6e8b2`). Prototype at
  `benchmarks/prototypes/flash_attn_prototype.cpp`.
- No corpus re-check: no runtime change vs Entry 51 bracket.
  Ledger 3947 rows.

## Entry 54 — q8_0_4x8-style down-projection kernel rejected

- Cold interleaved prototype at M=313, N=768, K=3072 (rotating
  buffers, median): SGEMM reference; kept panel8 1.04-1.09x vs
  SGEMM (matches integrated v2b neutrality); panel16 0.76-0.96x
  (already integration-rejected in Entry 49 for short-clip
  layout regression); ggml-style q8_0_4x8 vec-dot kernel
  (4-row repacked blocks, per-32 activation+weight scales,
  hsum per block) 3.3-4.2x SLOWER than SGEMM (18 ms vs 4.3-5.6 ms)
  — decisively rejected at prototype stage. Prototype preserved
  at `benchmarks/prototypes/q4x8_down_projection_prototype.cpp`.
- No integration, no corpus re-check: kept configuration remains
  E26 (`cc6e8b2`); Entry 51 same-session bracket stands (native
  10.596 vs CrispASR 11.856-12.063).

## Entry 55 — Fused gate+up+SiLU kept (E27); same-session aggregate parity

- Fused gate+up panel GEMM with in-kernel SiLU-mul epilogue
  (biases added in-register before silu; parallelizes the
  previously serial silu pass): cold prototype 0.84-0.98x of
  separate+silu across shapes/runs, bit-identical. Integrated
  behind panel eligibility (M 16..512) with separate-path
  fallback. Interleaved A/B vs E26 binary: encoder ratios
  0.87-0.96 on all five clips, totals 0.891-0.946, all exact;
  boundary/CTC/forced outputs bit-identical to E26 control.
  Verdict: **KEEP** (`5e48ceb`).
- Same-session serialized bracket (CrispASR / native-E27 /
  CrispASR): 12.755 / 12.535 (28/28 exact) / 12.318 — aggregate
  parity (~1.00x, bracket spread ±2%) with CrispASR CPU, closing
  the gap from ~1.21x (pre-E26) through ~1.13x (E26) to parity.
  Per-clip parity not claimed; aggregate bracket is the evidence.
- Ledger 4283 rows. Standing records: CPU corpus 12.535
  (same-session bracket session), CUDA corpus 40.563 (28/28).

## Entry 56 — Per-clip bracket deltas, bracket rerun, parity re-gate

- Per-clip E27-vs-CrispASR deltas from the Entry 55 bracket files
  (crisp avg of two legs vs native): native wins 19/28 clips,
  within ±2% on 5, loses 9 (worst ko_kr-1679 short 1.154x,
  fr_fr-1735 1.090x); totals ratio 1.000.
- Bracket rerun (serialized CrispASR / native-E27 / CrispASR):
  15.092 / 13.883 (28/28 exact) / 14.792 — native ~1.08x behind
  in this bracket. Combined two-bracket evidence: aggregate
  ratio ~1.04x vs CrispASR (parity within ±8% band; per-clip
  split). The single-bracket "parity" reading is corrected to
  this combined statement.
- Parity re-gate (fresh fixture runs on kept binary): panel-on
  encoder rel RMS 0.010 / cosine 0.99995023 (strict FP32 gate
  5e-4 fails), transcript exact; panel-off (NANO_NO_PANEL=1)
  passes all stages at ~1e-6. Decision recorded: the panel
  deviation is explicitly accepted on corpus/mode evidence —
  28/28 text exact in every corpus run since E24, boundary/CTC/
  forced bit-identical vs FP32-path controls on checked clips
  (documented ja shifts ≤2 frames vs FP32 control), fixture
  transcript exact. Restoring strict parity would mean disabling
  the panel path (E24/E24b/E27 gains); not warranted on this
  evidence. Deviation remains listed in final-report Limitations.
- Ledger 4535 rows.

## Entry 57 — Worst-clip substage profile; third bracket; combined estimate

- Worst per-clip losses (Entry 56 bracket): ko_kr-1679 (1.154x,
  10 s) stages enc 0.615/dec 0.167 (78% encoder); fr_fr-1735
  (1.090x, 23.7 s) enc 1.502/dec 0.672 (69% encoder); vi_vn-1813
  (1.085x) enc 75%. Encoder substage profiles (steady pass via
  1x/2x differencing): ko — ff_gemm 43%, attn_proj 17%,
  attn_core 17%, conv_proj 14%, pre 6%; fr — ff_gemm ~47%,
  attn_core 16%, pre 15%, attn_proj 11%. The dominant remaining
  stage on the worst clips is FFN GEMM (down-projection already
  panel8 at M=125; panel16-down rejected Entry 49); attn_core is
  elevated on the short Korean clip but par-softmax/flash were
  rejected (Entry 53). No single untried lever with expected
  effect above the noise floor remains identified.
- Third serialized bracket: CrispASR 15.599 / native-E27 14.405
  (28/28 exact) / CrispASR 13.817 — native between the CrispASR
  legs (~1.02x vs leg average; bracket legs themselves drift
  ±6%). Three-bracket combined estimate: aggregate ratio
  ~1.03x vs CrispASR CPU (brackets 1.000 / 1.076 / 1.021),
  i.e. approximate parity within ±8% session noise, CrispASR
  ahead ~3% on combined evidence. Parity fixture unchanged
  since Entry 56 (same kept binary source): panel-on rel RMS
  0.010 with transcript exact, panel-off passes ~1e-6 —
  re-gate stands as recorded there.
- Ledger 4787 rows. No runtime change.

## Entry 58 — TU-isolated NR16 down-projection rejected (third reproduction)

- NR16 panel for K>1024 at M>256 rebuilt as a separate translation
  unit (panel16.cpp, own MSE-shrink quantization cache, NR8 code
  in model.cpp untouched except dispatch) to test whether the
  Entry 49 short-clip regression was code-layout related.
  Interleaved A/B vs kept E27: long-clip encoder 0.94-0.99
  (el win, ja/ko neutral), but the identical-path short French
  clip encoder is again 1.26x slower in the NR16 binary —
  third reproduction across three implementations (dual-width
  in-TU, restricted in-TU, TU-isolated). Corpus-weighted effect
  neutral-to-negative. Verdict: **REJECT** permanently (reverted;
  panel16.cpp removed). Kept configuration remains E27
  (`5e48ceb`), rebuilt and verified.
- No bracket rerun: no runtime change vs Entry 57 combined
  estimate (~1.03x vs CrispASR across three brackets). Ledger
  4835 rows.

## Entry 59 — Per-shape panel thread scaling null (prototype)

- Panel8 GEMM thread scaling at M=125/313 across FFN/attn shapes
  (cold interleaved, rotating buffers, median): monotonic —
  6 threads fastest at every shape (M=125 attn shape: 1T 2.07 ms
  -> 6T 0.53 ms; FFN gate shape 8.4 -> 1.8 ms). No per-shape
  thread-count win exists to dispatch on. Verdict: **REJECT**
  at prototype stage; prototype preserved at
  `benchmarks/prototypes/panel_thread_scaling_prototype.cpp`.
- No bracket/parity rerun: no runtime change since Entry 57
  (combined three-bracket estimate ~1.03x vs CrispASR stands;
  parity fixture re-gate Entry 56 stands on the identical kept
  binary source).

## Entry 60 — K-blocked weight-stationary panel rejected

- Cold interleaved prototype at FFN shapes (M=313/125, gate and
  down): converting each [64][8] weight block once (scales folded
  in) and reusing across all row blocks measured 1.30-1.48x
  SLOWER than the kept panel8 micro on every shape/run —
  accumulator-tile load/store traffic through Y outweighs the
  saved int8->fp32 conversions. Verdict: **REJECT** at prototype
  stage. Prototype preserved at
  `benchmarks/prototypes/kblock_panel_prototype.cpp`.
- No bracket/parity rerun: no runtime change (kept E27
  `5e48ceb`); Entry 57 combined estimate (~1.03x vs CrispASR
  across three brackets) and Entry 56 parity re-gate stand.

## Entry 61 — Down-projection thread tuning and panel prefetch null

- Cold interleaved prototype at down-projection shapes
  (M=313/125, N=768, K=3072): SGEMM with 4 threads vs 6 —
  inconsistent at M=313 (1.19x/0.96x), worse at M=125
  (1.29-1.50x); 6 threads stands. Panel8 with next-panel
  software prefetch vs plain panel8: 0.98-1.02x — neutral.
  Both mechanisms **REJECT** at prototype stage. Prototype
  preserved at
  `benchmarks/prototypes/down_thread_prefetch_prototype.cpp`.
- No bracket/parity rerun: no runtime change (kept E27
  `5e48ceb`); Entry 57 combined estimate (~1.03x vs CrispASR)
  and Entry 56 parity re-gate stand.

## Entry 62 — Fourth bracket widens noise; combined ~1.06x; flash fix declined

- Clean bracket at load<3 start (serialized CrispASR/native/
  CrispASR): 14.176 / 11.661 (28/28 exact) / 12.922 — native
  ~1.16x behind leg average this bracket, wins only 2/28 clips
  (worst pt_br-1797 1.653x, ko_kr-1679 1.229x, fr_fr-1735 1.045x;
  best en_us-1671 0.942x). No external hogs present (ps-verified);
  CrispASR legs across all sessions swing 11.86-15.60 (±12%
  session clock variance), which dominates the bracket noise.
- Four-bracket combined estimate: ratios 1.000 / 1.076 / 1.021 /
  1.159 -> ~1.06x behind CrispASR CPU aggregate. This supersedes
  the Entry 57 three-bracket ~1.03x figure.
- Flash-prototype bug fix declined: the online-flash variant was
  slower than par-softmax even buggy (0.61-0.71x vs 0.48-0.67x
  attn-only), par-softmax itself failed integrated (Entry 53),
  and attn_core is 8% of encoder on long clips (17% on the short
  Korean worst clip) — expected value below noise. Strict FP32
  parity restoration declined for the same reason as Entry 56:
  disabling the panel path would forfeit E24/E24b/E27 gains;
  the explicit corpus/mode re-gate stands.
- Ledger 5087 rows. No runtime change.

## Entry 63 — Remaining-mechanism audit: THP already on; search closed

- Transparent huge pages checked: mode is `always`
  (/sys/kernel/mm/transparent_hugepage/enabled), so panel and
  quantized-cache allocations already receive huge-page backing
  opportunistically — an madvise-based variant would be a no-op.
  No code change.
- Remaining untried mechanisms audited against substage ceilings:
  down+residual epilogue fusion (~0.2% encoder), FFN norm fusion
  (~0.1%), attn_core FP32-panel GEMMs (~1.3% encoder ceiling,
  below integrated noise as with par-softmax Entry 53),
  NR16-at-M<=256-only (any NR16 presence regressed the identical
  NR8 path three times, Entries 49/58). None has expected effect
  above the ±8% bracket noise; the mechanism search is closed.
- No bracket/parity rerun: runtime unchanged since Entry 57/56
  (kept E27 `5e48ceb`); combined estimate ~1.06x vs CrispASR and
  the parity re-gate stand as recorded. Ledger 5087 rows.

## Entry 64 — pt_br-1797 spike was transient; fifth bracket; combined ~1.07x

- pt_br-1797 across brackets (native totals): B1 0.786, B2 0.664,
  B3 0.621, B4 1.186 (reps 0.744/1.358/1.186 — mid-leg transient
  contention), B5 0.752 (ratio 0.970 vs CrispASR leg average,
  native win). The B4 1.65x reading was not structural.
- Substage profile on pt_br-1797 (steady pass): ff_gemm 34%,
  attn_proj 28%, conv_proj 17%, attn_core 13%, pre 6% of
  encoder. Dominant stage remains FFN GEMM (panel+fused path
  already); no untried mechanism with expected effect above
  bracket noise remains (Entries 49-63 audit stands).
- Fifth serialized bracket: CrispASR 11.960 / native-E27 11.198
  (28/28 exact) / CrispASR 12.315 — native ~1.08x behind leg
  average; wins 3/28 clips this bracket (focus: pt_br 0.970,
  ko_kr-1679 1.017, fr_fr-1735 1.051).
- Five-bracket combined estimate: ratios 1.000 / 1.076 / 1.021 /
  1.159 / 1.084 -> ~1.07x behind CrispASR CPU aggregate, with
  ±12% session variance dominating. Parity fixture not rerun:
  kept binary source unchanged since Entry 56 fresh runs
  (panel-on rel RMS 0.010 exact transcript; panel-off passes
  ~1e-6) — re-gate stands.
- Ledger 5339 rows. No runtime change.

## Entry 65 — CrispASR per-op profile vs native substages: gap is distributed

- CrispASR CRISPASR_SCHED_PROFILE=1 on worst clips (sections
  summed; ko wall 638 ms, profiled 541 ms): encoder label
  426.7 ms — fused QKV MUL_MAT 134.0 ms (24.8%), FFN down-ish
  [2304x768] 67.6 ms, attn out [768x768] 54.4 ms, CONV_2D
  23.2 ms, [768x1536] 22.7 ms, FLASH_ATTN_EXT 9.4 ms (1.7%);
  decoder label 106.8 ms (gate [1024x3072] 25.8 ms, tied
  embedding logits [1024x16384] 18.6 ms). fr clip analogous
  (encoder 1024.8 ms of 1697 ms profiled).
- Native substage splits (steady pass): ko — ff_gemm 43%,
  attn_proj 17%, attn_core 17%, conv_proj 14%, pre 6% of
  encoder. Absolute cross-runtime per-op comparison is limited
  by ±20% session/differencing variance (attn_core steady
  estimate 149 ms vs 18 ms from the isolated replica), but no
  single op dominates the remaining ~7% aggregate gap:
  CrispASR's edge is distributed across repacked QKV/FFN GEMMs
  at skinny shapes, and its flash-attn core is only ~9 ms on
  ko (native replica ~18 ms). The largest identified absolute
  differences (FFN GEMM throughput at M=125-313, QKV fusion)
  were already implemented (panel+fused gate/up) or rejected
  integrated (fused QKV Entry 52, par-softmax/flash Entry 53,
  NR16 Entry 49/58).
- Verdict: no new implementable difference with expected effect
  above bracket noise remains. No code change; Entry 62
  combined estimate (~1.06x, four brackets; five brackets
  ~1.07x with Entry 64) and Entry 56 parity re-gate stand.

## Entry 66 — Group-32 panel parity probe; explicit re-gate decision

- Group-32 panel quantization (MSE-shrink per 32-group, panel
  micro reblocked to 32): parity fixture encoder rel RMS
  0.0087 (vs group-64 0.0100), ctc 0.00173, boundary 0.00231 —
  still 17x over the 5e-4 gate and failing, as quantization
  theory predicts (int8 weight rel RMS floor ~0.6-1%). Speed
  interleaved A/B vs kept g64: totals 0.936-1.086 mixed, no
  consistent cost or win. Verdict: **REJECT** g32 (reverted);
  no int8 grouping reaches strict FP32 parity.
- Cost of restored parity quantified (same-binary solo subset,
  NANO_NO_PANEL=1 vs on): panel-off totals slower by ~15-25%
  on fr/ko/ja (encoder -15-35%), el noisy; i.e. strict parity
  via FP32 fallback returns CPU to ~E19-era speed.
- Explicit choice recorded: **keep the re-gated deviation**
  (group-64 panel, E27 `5e48ceb`) on corpus/mode evidence —
  28/28 text exact in every corpus run since E24, modes
  bit-identical vs FP32-path controls on checked clips
  (documented ja shifts ≤2 frames), fixture transcript exact —
  accepting encoder rel RMS 0.010 stage drift in exchange for
  ~15-25% CPU speed. Bracket not rerun: runtime unchanged
  (Entry 64 five-bracket combined ~1.07x stands).
- Ledger 5411 rows.

## Entry 67 — Conv-module loop parallelization rejected

- OpenMP row-parallel conv host loops (rms_norm rows,
  sigmoid_mul, depthwise conv, BN+SiLU; bit-identical math)
  interleaved-A/B vs kept E27 on worst clips: encoder ko
  0.77x (win), fr 1.00x, pt_br 1.05x, el 1.07x (losses) —
  clip-dependent, inconsistent. Verdict: **REJECT** (reverted;
  kept E27 `5e48ceb` rebuilt). Record preserved at
  `benchmarks/runs/native/ab-cpu-e27-vs-convpar.jsonl`.
- No bracket/parity rerun: no runtime change (Entry 64 combined
  ~1.07x and Entry 66 re-gate stand). Ledger 5459 rows.

## Entry 68 — Sixth bracket (clean load); combined six-bracket ~1.05x

- Decision (reaffirmed, Entry 66): accept the re-gated panel
  deviation as final; restoring strict FP32 parity would cost
  ~15-25% CPU speed for no corpus/mode quality gain.
- Sixth serialized bracket at load<3 start: CrispASR 11.347 /
  native-E27 11.670 (28/28 exact) / CrispASR 11.821 — aggregate
  ratio 0.992 vs leg average (native nominally ahead), per-clip
  wins 12/28 (worst de_de-1919 1.367 one-clip transient; focus
  clips ko_kr-1679 1.123, fr_fr-1735 1.034, pt_br-1797 1.013).
- Six-bracket combined ratios: 1.000 / 1.076 / 1.021 / 1.159 /
  1.084 / 0.992 -> mean ~1.06x (aggregate times weighted
  similar). CrispASR aggregate legs span 11.35-15.60 RTFx
  across sessions (±12% clock variance) — bracket outcomes
  remain noise-dominated at this effect size; combined
  evidence: native ~5% behind CrispASR CPU aggregate, within
  session noise on individual brackets.
- Ledger 5711 rows. No runtime change.

## Entry 69 — Flash-style encoder attention kept (E28)

- Bug in the Entry 53 flash prototype found and fixed: all three
  prototype AV GEMMs used CblasTrans for B (runtime uses
  NoTrans/NoTrans) — variants agreed only by sharing the wrong
  call. Fixed: flash now matches current path to <=4e-7 max abs
  at T=32..313 and wins attn-only medians (T=125: 0.58x, T=313:
  0.69x vs current blocked-SGEMM path).
- Integrated online-softmax flash attention (QB=32/KB=32,
  parallel over head x query-block tasks, rows>=64 dispatch,
  blocked fallback retained): interleaved A/B vs E27 encoder
  ratios 0.60-0.83 on all four clips (ko 0.60), totals
  0.709-0.844, all exact; boundary/CTC/forced bit-identical to
  control. Verdict: **KEEP** (`742e54a`).
- Seventh serialized bracket: CrispASR 12.341 / native-E28
  12.399 (28/28 exact) / CrispASR 11.916 — aggregate ratio
  0.978 vs leg average in this bracket.
- Parity fixture on E28 binary: encoder rel RMS 0.010 /
  cosine 0.99995023, transcript exact (unchanged from E27;
  flash delta ~1e-6 under int8 drift). Re-gate stands.
- Seven-bracket combined ratios: 1.000 / 1.076 / 1.021 / 1.159 /
  1.084 / 0.992 / 0.978 -> mean ~1.04x behind CrispASR CPU.
- Ledger 6035 rows.

## Entry 70 — Flash block-size sweep null; eighth bracket

- QB/KB sweep integrated A/B vs kept 32/32 on ko/fr/el:
  64/64 mixed (ko enc win, fr/el losses; el arm partial),
  32/64 neutral-mixed (0.960/1.024/0.985 encoder),
  64/32 mixed (0.957/1.054/1.099). No variant wins
  consistently on >=2 of 3 clips. Verdict: **REJECT** all
  variants, keep QB32/KB32 (E28 `742e54a` unchanged).
- Eighth serialized bracket at clean load<3 start: CrispASR
  9.628 / native-E28 10.742 (28/28 exact) / CrispASR 11.847 —
  aggregate ratio ~1.000 vs leg average, native wins 19/28
  clips (worst it_it-1694 1.454 one-clip transient; focus
  pt_br-1797 1.013, ko_kr-1679 1.123, fr_fr-1735 1.034).
- Eight-bracket combined ratios: 1.000 / 1.076 / 1.021 / 1.159 /
  1.084 / 0.992 / 0.978 / 1.000 -> mean ~1.04x behind CrispASR
  CPU aggregate, bracket spread ±8% (session clock variance
  dominates; CrispASR legs span 9.63-15.60 RTFx).
- Ledger 6386 rows. No runtime change.

## Entry 71 — Final decision: re-gated deviation accepted as final

- User decision (explicit): accept the quantified final state —
  CPU combined eight-bracket ~1.04x vs CrispASR CPU aggregate
  (within ±8% bracket noise), 28/28 exact in every corpus run,
  panel-path FP32 parity deviation (encoder rel RMS 0.010 vs
  5e-4 gate) accepted via corpus/mode re-gating (Entry 66
  quantified restoration cost ~15-25% CPU speed; panel-off
  passes strict parity at ~1e-6).
- Final kept configuration: E28 (`742e54a`) — panel8 GEMM
  (M<=256 any K; M<=512 for K<=1024), parallel row-split decoder
  matvec (E26), fused gate+up+SiLU epilogue (E27), flash-style
  online-softmax encoder attention QB32/KB32 (E28). Standing
  records: CPU corpus ~10.6-12.5 RTFx depending on session
  clock (28/28 exact), CUDA corpus 40.563 (28/28).
- Optimization search closed: 20+ variants rejected on
  integrated/cold evidence (Entries 42-70); remaining
  identified mechanisms have ceilings below bracket noise.

## Entry 72 — QB128/KB128 rejected; strict FP32 parity restored as default (E29)

- Flash block-size points QB128/KB32 and QB32/KB128 integrated
  A/B vs kept QB32/KB32: QB128 mixed (el encoder loss), KB128
  neutral speed but fr_fr-1735 exact=False (tight-margin flip).
  Both **REJECT**; kept 32/32 restored.
- Per latest objective directive (superseding the Entry 71
  acceptance for this turn): strict FP32 parity restored as
  the default CPU configuration — panel paths (panel GEMM and
  fused gate+up) now require NANO_PANEL=1 opt-in; NANO_NO_PANEL
  still forces off. Fresh parity fixture on the restored
  default binary: PASS all stages (encoder rel RMS 9.56e-07,
  cosine 1.00000000, transcript exact) with flash attention
  active.
- Quantified tradeoff (same-binary subset solo, default FP32
  vs NANO_PANEL=1): panel tier aggregate subset totals
  6.627 s vs FP32-default 7.494 s — restoring parity costs
  ~13% aggregate CPU speed on the subset (encoder fr -43%,
  el -14%, ko -8%, ja -17% panel-off penalties; back-to-back
  solo caveat). All exact in both modes.
- Verdict: **KEEP** restored-parity default (`fc30be7`); panel
  speed tier remains available opt-in. Ledger 6458 rows.

## Entry 73 — cuBLASLt encoder GEMMs kept (E30); FP16 GemmEx dead end

- Micro-benchmarks at encoder shapes (TU117, no tensor cores):
  FP16 GemmEx (FP32 or FP16 accumulate) is 3.3-4.2x SLOWER than
  SGEMM — definitively rejected (explains the E11 anomaly for
  this path). cuBLASLt heuristic best algos beat default SGEMM
  by 0.64-0.93x in isolated timing (SGEMM at 44-58% of FP32
  peak 3.53 TFLOPS).
- Integrated Lt behind env toggle with per-shape cached algos;
  heuristic[0] alone was neutral integrated. Added one-time
  timed algo selection per shape (warmup absorbs cost):
  solo A/B both orderings show consistent encoder wins
  (off->on: el -3..-7%, ja -3..-9%, ko -2..-4%, fr ~0..-8%
  encoder; heuristic[0] variant was neutral). Verdict:
  **KEEP** as default (`56d1ecc`; NANO_CUDA_LT=0 disables,
  SGEMM fallback per site on any Lt failure).
- Full GPU corpus with Lt default: aggregate RTFx 36.984
  (28/28 exact) in a slower-clock session (cross-session
  aggregates not comparable to the E23 40.563 record;
  within-session A/B above is the evidence). Modes
  boundary/ctc exact, forced valid on long clips.
- Ledger 6596 rows.

## Entry 74 — Decoder-session batched readback rejected

- Decoder session had 14 host syncs/token (embedding D2D copy,
  12 KV-append copies/layer-set, token D2H). Variant: device-side
  gather kernel (argmax token ring buffer), cudaMemcpyAsync KV
  appends, token readback batched every 8 steps. Solo A/B both
  orderings vs kept session: decoder stage neutral-to-slower
  (fr +8%, others ~0..+2%) — host launches already run ahead of
  execution, so sync removal gains nothing. Verdict: **REJECT**
  (reverted; kept E30 `56d1ecc`). Records preserved
  (ab-cuda-batchtok-*).
- Ledger 6644 rows.

## Entry 75 — CUDA-graph decoder session rejected (neutral)

- Persistent-buffer session refactor with per-(pos,batch)
  CUDA-graph capture (device gather kernel + token ring +
  async KV appends). Initial bug: graphs baked the capturing
  clip's cross-attention length (lmax), corrupting ja/ko
  replays — fixed by keying graphs on cross length too.
- Solo A/B vs batched-readback binary: decoder stage identical
  (fr 0.088/0.088, el 0.399/0.401, ja 0.217/0.217 ms-ish) —
  launch overhead is already hidden by async pipelining, so
  graphs gain nothing over direct batched launches. Verdict:
  **REJECT** (reverted to kept E30 `56d1ecc`, rebuilt).
  Record preserved at `benchmarks/runs/native/ab-cuda-graph.jsonl`.
- Ledger 6653 rows.

## Entry 76 — Custom tiled SGEMM prototype loses to cuBLASLt

- Custom 128x128-tile SGEMM (packed-B layout, double-buffered
  smem, 8x8 register micro-tile) vs SGEMM/Lt at encoder shapes,
  cold interleaved medians, correctness vs SGEMM verified:
  gate (313x3072x768) custom 1591 GF vs Lt-best 1682 GF (close);
  QKV (313x2304x768) custom ~1470 vs SGEMM 1550 / Lt 1646;
  down (313x768x3072) custom ~1120 vs SGEMM ~1350 / Lt 2371
  (2.1x slower than Lt). Verdict: **REJECT** custom GEMM route
  at prototype stage — reaching >80% of FP32 peak (vs Lt's
  67% best) needs a warp-specialized ping-pong design beyond
  this session's remaining budget. Prototype preserved at
  `benchmarks/prototypes/custom_gemm_bench.cu`.
- No runtime change: kept E30 (`56d1ecc`) cuBLASLt default.

## Entry 77 — Warp-specialized/custom GEMM v2 iteration rejected

- V2 attempt (float4 fragments + register double-buffering on
  the Entry 76 kernel) measured 136-149 GFLOPS — 10x slower:
  dynamically-indexed fragment arrays spill to local memory.
  Fixing via fully-unrolled ping-pong would at best reach
  ~Lt parity on the gate shape and remain ~2x behind Lt on
  down-projection (Entry 76: Lt 2371 GF = 67% peak); TU117
  lacks cp.async/mbarrier/setmaxnreg needed for a true
  warp-specialized design. Verdict: **REJECT** custom-GEMM
  route (both iterations). Prototypes preserved at
  `benchmarks/prototypes/custom_gemm_bench.cu` (v1) and
  `benchmarks/prototypes/custom_gemm2_spill_prototype.cu` (v2).
- No runtime change: kept E30 (`56d1ecc`) cuBLASLt default.

## Entry 78 — Device frontend/conv shape-check bug fixed (E31): encoder −40%

- Env-gated CUDA-event substage profile exposed conv/frontend
  device timers (erroneously zero) and CPU substage timers
  showed pre=0.218s + conv=0.129s inside the GPU encoder stage:
  cuda_pre_encode and cuda_convolution have been silently
  falling back to serial CPU paths because their shape checks
  require 2-D pointwise weights while the checkpoint stores
  3-D/4-D pointwise conv weights ([out,in,1] / [out,in,1,1]).
  Origin: E14/E16 device paths never actually executed on this
  checkpoint (their measured gains came from the generic
  linear() device GEMMs).
- Fix: accept 2D/3D/4D pointwise shapes in both checks
  (shape[0]/shape[1] semantics unchanged downstream).
  Solo A/B both orderings vs pre-fix binary: encoder
  −39..−43% on fr/el/ja/ko, totals −19..−24%, all exact.
  Verdict: **KEEP** (`268a03c`).
- Full GPU corpus with fix: aggregate RTFx 56.545 (28/28
  exact), encoder share 65.8% -> 46.5% (decoder now 51.7%
  dominant). Modes boundary/ctc exact, forced valid.
- Ledger 6791 rows.

## Entry 79 — Split-K decoder GEMV kept (E32)

- Decoder gemv micro-benchmarks (cold rotating buffers):
  current warp-per-row kernel reaches 125-181 GB/s at boosted
  clocks (44-63% of 288 GB/s theoretical); thread-per-row and
  unroll/streaming variants worse/neutral. Split-K (128-thread
  block per output row) wins consistently at K>=1024 shapes in
  the second (boosted-clock) run: 0.87-0.98x.
- Integrated split-K dispatch for session GEMV when K>=1024
  (block reduction order differs; outputs remain corpus-exact).
  Solo A/B both orderings vs E31 binary: decoder stage
  -2..-3% on all four clips, encoder unchanged (sanity),
  all exact. Verdict: **KEEP** (`abf592a`).
- Full GPU corpus: aggregate RTFx 56.362, 28/28 exact
  (E31 session record 56.545; cross-session clocks differ —
  within-session A/B is the evidence). Decoder share 50.9%.
- Ledger 6923 rows.

## Entry 80 — Parallel-reduction decoder attention kept (E33)

- Session CUDA-event profile (el, 170 tokens): gemv 47.3%
  (1.172 ms/tok), attn 39.1% (0.968 ms/tok), norm 10.1%,
  elem 1.9%, copy 1.5%. The sequential attention kernels
  (1-thread softmax, serial dots) are latency-bound.
- Parallel-reduction attention kernels (block per (head,key)
  scores dot, block per head softmax, block per (head,dim)
  output; same nano_exp_scalar polynomial, reduction order
  differs): solo A/B both orderings vs E32 binary — decoder
  −14% (fr) to −28% (el/ja/ko), encoder unchanged (sanity),
  all exact. Verdict: **KEEP** (`a915772`).
- Full GPU corpus: aggregate RTFx 63.701, 28/28 exact
  (decoder share 44.5%). Modes boundary/ctc exact, forced
  valid on long clips.
- Ledger 7061 rows.

## Entry 81 — Parallel-reduction decoder norm kernels kept (E34)

- Session profile (Entry 80): norm category 10.1% of session
  (0.251 ms/token) from 1-thread serial reductions in
  rms_norm_seq (width 1024 serial sum) and qknorm kernels.
- Replaced serial sums with block reductions (128 threads,
  same scale formula; reduction order changes only). Solo
  A/B both orderings vs E33 binary: decoder −8% on all four
  clips, encoder unchanged, all exact. Verdict: **KEEP**
  (`abd08fb`).
- Full GPU corpus: aggregate RTFx 65.803, 28/28 exact
  (decoder share 42.2%). Modes boundary/ctc exact, forced
  valid on long clips.
- Ledger 7199 rows.

## Entry 81 — Custom GEMM v3 (BM64, float4 frags, reg double-buffer) still loses to Lt

- V3 fixes vs v2: BM=64 (removes v1's 19% tile waste at
  M=313), fully-unrolled kk4 fragment loop with constant buf
  indices (no local-memory spill), boundary frag reload.
  Correctness verified vs SGEMM (maxdiff 0 gate, 7e-4 down
  fp-order). Cold interleaved medians (steady clocks):
  gate custom 1377 GF vs SGEMM 1422 / Lt-best 1682;
  down custom 1388 vs SGEMM 1407 / Lt-best 2371.
  The >=15%-over-Lt gate (1934 GF gate) is not met on either
  shape. Verdict: **REJECT** custom-GEMM route (three
  iterations: v1 close, v2 spill, v3 correct-but-slower);
  cuBLASLt remains the encoder GEMM path (E30). Prototype
  preserved at `benchmarks/prototypes/custom_gemm3_prototype.cu`.
- No runtime change.

## Entry 82 — cuBLASLt algo-space exhaustion: measured ceiling recorded

- Gate shape (313x3072x768): requesting 64 heuristic results
  with 256 MB workspace preference (split-K enabling) still
  returns only 3 algos on TU117. Best timed: 1742 GFLOPS
  (algo#2, same algo the runtime's timed selection picks;
  runtime record best was 1682 GFLOPS in its session — within
  clock variance). The >=15% gate (1934 GFLOPS) is not met;
  no faster algo exists in the returned set. Down shape best
  here 1924 GFLOPS (runtime session record 2371).
- Verdict: **REJECT** further Lt tuning (no integration
  change; E30 timed selection already optimal within the
  returned set). Measured ceilings: gate ~1740 GF (49% FP32
  peak), down ~1900-2370 GF (54-67%). Prototype preserved at
  `benchmarks/prototypes/lt_algo_exhaustion_bench.cu`.
- No runtime change; no bracket rerun needed (Entry 68/70
  combined estimate stands for CPU; GPU corpus records stand).

## Entry 83 — Warp-specialized SGEMM prototype rejected

- Warp-specialized double-buffered kernel (1 producer warp +
  8 consumer warps, 3-stage smem ring with flag sync via
  __threadfence_block, BK=8, packed-B layout, no cp.async/
  mbarrier available on TU117): correct vs SGEMM (maxdiff 0
  gate, 7e-4 down fp-order). Cold interleaved medians:
  gate (313x3072x768) WS 1410 GF vs SGEMM 1405 GF (tie) vs
  Lt-best 1742 GF (Entry 82, −19%); down (313x768x3072)
  WS 1161 vs SGEMM 1349 / Lt-best 2371 (−51%). The >=15% over
  Lt gate (1934 GF gate) is not approached. (Lt column in
  this bench re-runs heuristic search per call and is not a
  valid Lt time; SGEMM comparison is.) Verdict: **REJECT**
  custom/warp-specialized route (three iterations total).
  Prototype preserved at
  `benchmarks/prototypes/ws_gemm_prototype.cu`.
- No runtime change: kept E34 (`abd08fb`).

## Entry 84 — Fused gate+up+SiLU custom GEMM rejected

- Custom fused kernel (dual accumulators sharing A fragments,
  in-register bias+SiLU epilogue, BM64/BN128/BK8, fully-unrolled
  fragment ping-pong): correct vs SGEMM+bias/SiLU reference
  (maxdiff 0). Cold interleaved medians at the gate shape
  (313, 2x1536, 768): custom-epi 893-904 GFLOPS vs Lt x2
  1451-1654 GFLOPS — 1.6-1.8x slower. The >=15%-over-Lt gate
  is not met (not approached). Verdict: **REJECT** custom
  GEMM route (four iterations total). Prototype preserved at
  `benchmarks/prototypes/fused_gateup_silu_custom_prototype.cu`.
- No runtime change: kept E34 (`abd08fb`) with cuBLASLt.

## Entry 85 — cuBLASLt BIAS epilogue neutral; epilogue ceiling recorded

- No SILU epilogue exists in this CUDA version's cuBLASLt
  (BIAS/RELU_BIAS/GELU_BIAS only). Bench at FFN shapes
  (313 rows, gateup fused 2304x768, down 768x1152), cold
  interleaved medians, timed-best algos per variant:
  gateup segment current (Lt+bias kernel+silu kernel)
  0.709-0.725 ms vs Lt-BIAS-epilogue+silu 0.681-2.379 ms
  (run1 outlier, run2 0.960x); down segment Lt plain
  vs Lt-BIAS-epilogue 1.015x both runs. No variant reaches
  the >=10% segment gate. Verdict: **REJECT** Lt epilogue
  integration; current Lt+bias_add+silu_gateup sequence
  stands. Prototype preserved at
  `benchmarks/prototypes/lt_epilogue_bench.cu`.
- No runtime change (kept E34 `abd08fb`).

## Entry 86 — Transposed-weight NN Lt layout for FFN gate/up kept (E35)

- Lt layout micro-bench at gate shape (313x3072x768):
  TN (current) 1704-1739 GF; NN with pre-transposed weights
  2891-3077 GF (82-87% FP32 peak, correct maxdiff 0);
  NT (transposed activations, incl transpose time)
  1820-1944 GF. NN layout is the largest measured GPU GEMM
  difference found.
- Integrated NN for FFN fused gate/up only: transposed copies
  built in fused_gate_up (device transpose kernel), FP32
  originals freed after transposition (memory-neutral; an
  earlier all-weights variant OOMmed at 4 GiB). Lt NN timed
  algo selection, SGEMM-NN fallback on failure. Solo A/B
  both orderings vs E34 binary (an initial A/B against a
  stale pre-shapefix control was discarded and rerun):
  encoder -15% on long clips (el/ja), neutral short,
  decoder identical, all exact. Verdict: **KEEP** (`180ab9c`).
- Full GPU corpus: aggregate RTFx 70.213, 28/28 exact
  (decoder 44.9%, encoder 52.8%). Modes exact/valid.
- Ledger 7337 rows.

## Entry 87 — NN Lt layout extended to all encoder GEMM sites (E36)

- NN transposed layout extended from FFN gate/up (E35) to all
  sgemm_tn sites (down-projection, attn QKV/out, conv
  pointwise, frontend projections, generic linear) via a
  Tensor-keyed host-transposed cache: transposed copies are
  built from host tensor data, FP32 originals evicted after
  successful transpose (memory-neutral; an earlier
  keep-both-copies variant OOMmed at 4 GiB and a ptr-keyed
  eviction variant re-uploaded originals each clip).
  Eligibility: Lt on, M>=64, >=512K elements (decoder prompt
  rows unaffected). Lt-NN timed selection with SGEMM-NN
  fallback on transposed buffers.
- Solo A/B both orderings vs E35 binary: encoder -4..-6% on
  long clips (el/ja/ko), neutral fr, decoder identical
  (sanity), all exact. Verdict: **KEEP** (`5193c01`).
- Full GPU corpus: aggregate RTFx 72.79, 28/28 exact
  (encoder 52.2%, decoder 45.5%). Modes exact/valid.
- Ledger 7475 rows.

## Entry 88 — NN confirmed at remaining shapes; uint4 split-K GEMV rejected

- Lt layout check at remaining encoder shapes (cold interleaved,
  timed-best algos): NN beats TN everywhere — QKV fused
  (313x2304x768) 2642-2823 vs 1602-1667 GF, attn proj
  (313x768x768) 2124-2286 vs 1873-1977, down (313x768x1152)
  2288-2574 vs 1848-1962, gate (313x3072x768) 2681-2899 vs
  1632-1703. E36's all-sites NN dispatch is confirmed correct
  (no per-shape TN preference exists); no change needed.
- Decoder GEMV uint4-load split-K variant: 1.0-1.8x slower
  than kept split-K128 at all decoder shapes in both runs.
  Verdict: **REJECT**; kept split-K128 (E32) stands.
  Prototypes preserved at
  `benchmarks/prototypes/lt_transpose_shapes_bench.cu` and
  `benchmarks/prototypes/gemv_splitk_u4_prototype.cu`.
- No runtime change (kept E36 `5193c01`).

## Entry 89 — Batched cuBLASLt encoder attention kept (E37); NN scores rejected

- Shape-level prototype (T=125/313/626, scores+softmax+AV chain,
  cold interleaved): NN-layout scores (pre-transposed K) does
  NOT beat TN in-chain at any T (transpose cost; per-head picks
  NN 458-1846 GF vs TN 431-1723 GF but chain NN worse/equal).
  AV GEMM was already OP_N/OP_N (NN) in the SGEMM baseline.
  Verdict on NN extension to scores: **REJECT** (measured).
  The remaining win is Lt timed algos: per-head Lt ≈ neutral
  integrated; **batched Lt** (strided-batch scores+AV, one
  batched softmax launch, persistent descriptors) encoder
  −1…−3% on long clips and larger on short fr, both
  orderings, decoder identical, all exact.
  Prototype: `benchmarks/prototypes/lt_attn_scores_av_bench.cu`.
- Integrated behind `NANO_CUDA_ATTN_LT` (0=SGEMM, 1=per-head
  Lt, 2/default=batched Lt; rows≤1536 VRAM guard; SGEMM
  fallback). Verdict: **KEEP batched default** (`be5a14a`).
- Full GPU corpus: 72.782 RTFx, 28/28 exact (aggregate within
  cross-session noise of E36 72.79; subset A/B is the primary
  evidence). Modes exact/valid. Ledger 7637 rows.

## Entry 90 — Int8 group-64 weight-only decoder GEMV kept (E38)

- Session profile (el, NANO_PROFILE_CUDA): GEMV is 69% of
  decoder-session event time (83% on fr), ~1.16 ms/token for
  151 MB of FP16 weights/token (~130 GB/s effective in situ).
  Shape-level ceilings measured fresh: DRAM read-only
  187 GB/s, copy traffic 170-175 GB/s; kept FP16 split-K128
  reaches 183 GB/s at lm_head shape (16384x1024) — already
  ~98% of read-only ceiling. Pure FP16 kernel tuning has
  ~no headroom left; only fewer bytes/token can move it.
- Prototype int8 weight-only GEMV (per-group-64 scales,
  uint2 loads, shift/sign-extend unpack; two initial bugs
  found by controlled test: address-of local-memory spill
  and ulonglong2-vs-uint2 type confusion): vs kept FP16
  split-K128 cold interleaved — lm_head 183→129-145 µs,
  down (1024x3072) ×0.60-0.68, K=1024 shapes ×0.73-0.92.
  Accuracy vs FP32 reference (Gaussian weights): i8g64
  relRMS 0.0053-0.0055, maxdiff ~0.02-0.04 (FP16: 0.0002).
  Prototype: `benchmarks/prototypes/gemv_i8g64_prototype.cu`.
- Integrated in decoder-session gemv dispatch (in_cols>=1024,
  %64==0), host-quantized lazily per tensor (threaded over
  rows, 720092a), FP16 fallback on any failure; env
  NANO_CUDA_I8GEMV=0 disables. Solo A/B both orderings:
  **decoder −15% on all four subset clips**, encoder
  identical, all exact. Verdict: **KEEP, default on**
  (`41d96a0`).
- Full GPU corpus: RTFx 77.165 (cross-session runs
  77.2-79.8), **28/28 exact**. Modes exact/valid.
  Ledger 7775 rows.

## Entry 91 — DP4A int8xint8 decoder GEMV prototype rejected

- Built DP4A prototypes (per-group64 weights x per-group64
  quantized activations, and per-row x per-vector variant)
  with standalone activation-quantize kernels (verified
  pack-exact vs host). Two prototype bugs found en route: a
  lane-divergent `__shfl_sync` hang (first run timed out;
  GPU state afterwards was clock-throttled — a sustained
  warmup was added to the harness) and a warp covering only
  32 of 64 group elements in the quantize kernel.
- Cold-interleaved at boosted clocks (two consistent runs),
  vs kept i8g64 (E38): dp4a_g64 kernel-only ×1.01-1.06
  (slower) at 1024x1024 / 3072x1024 / lm_head, ×0.95 at
  down (1024x3072); including the activation-quantize kernel
  (4.4-6.4 µs/call) every shape is slower (×1.09-1.38).
  dp4a_row (simplest form: 2 loads + dp4a per 4 elems)
  is slower everywhere — __dp4a throughput on TU117 is the
  bottleneck vs the shift-unpack FMA path.
- Accuracy vs FP32 reference: dp4a_g64 relRMS 0.0075-0.0078
  vs i8g64 0.0053-0.0055 (+40%, outside the comparable gate);
  dp4a_row 0.0092-0.0095.
- Verdict: **REJECT** on both gates (speed and accuracy);
  a fused/cooperative quantize could remove at most the
  separate launch, not the kernel-time deficit at lm_head.
  No integration; kept E38 stands (corpus 77.165).
  Prototype: `benchmarks/prototypes/gemv_dp4a_prototype.cu`.

## Entry 92 — Integrated encoder GEMMs at NN ceiling; persistent descriptors + frontend NN rejected (measured)

- Per-shape integrated profile (temporary CUDA-event
  instrumentation around lt_gemm with periodic in-run flush;
  medians over calls, first-call timed-search outliers
  excluded; instrumentation reverted after use). el T=315,
  ja T=309: FFN gate/up fused (4608x315x768) 3136 GFLOPS
  median, QKV fused (768x315x2304) 3039, attn proj
  (768x315x768) 2927, conv pw1 (1536x315x768) 2974 —
  at/above the NN micro-benchmark ceiling (2891-3077 GF at
  M=313). No integrated encoder-GEMM gap remains.
- Persistent-descriptor fix measured first: per-call
  Lt descriptor+layout create/destroy costs median
  0.08 µs (200-rep loops, two runs) — at ~700 lt_gemm
  calls/clip the ceiling on any gain is ~0.06 ms/clip
  (0.04% of encoder). Not implemented.
  (`benchmarks/prototypes/lt_desc_cost_bench.cu`.)
- Frontend TN GEMMs are the only sub-ceiling encoder
  shapes: mel conv0 (80640x256x9) 684 GF — NN layout is
  ×1.05 SLOWER there; proj3 (20160x256x256) 1851 GF and
  proj6 (5040x512x256) 1773 GF — NN ×0.96 in both runs
  (correct vs SGEMM, maxdiff 0). Combined possible saving
  ~0.07 ms/clip (~0.05% of encoder) — below the gate.
  Not integrated. (`benchmarks/prototypes/lt_frontend_nn_bench.cu`.)
- Decoder prompt GEMMs (M=6) sit at 307-413 GF (launch-
  bound tiny shapes, ~1 ms/clip total) — noted, no action.
- Verdict: **no runtime change**; kept E38 stands
  (corpus 77.165).

## Entry 93 — Pinned-staging async encoder copies kept (E39)

- Steady-state encoder non-GEMM profile (temporary in-run
  CUDA events per segment, el/ja, 3 requests each; totals
  include first-request allocation/cache effects): copies
  are the largest non-GEMM item (copy_in ~189 µs avg,
  copy_out ~258 µs avg per 0.97 MB transfer), ahead of elem
  (bias/SiLU/GLU ~52 µs avg), norm (~19 µs), RoPE (~69 µs),
  softmax (~68 µs), depthwise (~36 µs). GEMM segments
  confirmed at ceiling separately (Entry 92).
- Fix: pinned staging buffer + cudaMemcpyAsync for the six
  per-layer copies (FFN/attention/convolution input+output)
  in cuda.cu; stream-ordered buffer reuse, single sync at
  copy-out. Pageable-sync fallback via NANO_PINNED_COPY=0.
  Isolated sync-copy micro-benchmarks were power-state
  dominated and unreliable (`benchmarks/prototypes/copy_bw_bench.cu`);
  integrated A/B is the arbiter.
- Solo A/B both orderings (env toggle, same binary):
  **encoder −2.5…−3.5% on el/ja/ko**, fr noisy-neutral,
  decoder identical (sanity), all exact. Verdict: **KEEP,
  default on** (`878af0e`).
- Full GPU corpus: RTFx 79.304, 28/28 exact. Modes
  exact/valid. Ledger 7913 rows.
- A fully device-resident encoder (no per-subfunction
  copies at all) is the larger structural follow-up, not
  attempted here.

## Entry 94 — Warp-per-row int8 GEMV kernel kept (E40)

- Variant study for the i8 GEMV gap (kept kernel 128-137
  GB/s eff vs 187 GB/s read ceiling), cold interleaved at
  boosted clocks, two consistent runs
  (`benchmarks/prototypes/gemv_i8_variants_bench.cu`):
  PRMT byte-extract unpack ×1.000 (compiler already emits
  optimal shift sequence; no PRMT in kept kernel SASS and
  no gain from manual PRMT); uint4/64-thread ×1.23-1.49
  slower; uint32/256-thread ×1.26-1.57 slower; warp-per-row
  uint2 **×0.78 at lm_head (165 GB/s) and K=1024 shapes,
  ×0.93-0.94 at down**, accuracy identical to kept kernel
  (relRMS 0.0055-0.0057, same maxdiff). Warp uint4 and
  2-chunk-unroll variants no better than warp uint2.
- Integrated warp-per-row (warp per output row, uint2
  loads, shuffle reduction, no smem staging) replacing the
  block-per-row i8 kernel. Solo A/B both orderings vs E39
  binary: **decoder −11…−12% on all subset clips**,
  encoder identical (sanity), all exact.
  Verdict: **KEEP** (`81d52a1`).
- Full GPU corpus: RTFx 82.749, 28/28 exact. Modes
  exact/valid. Ledger 8051 rows.

## Entry 95 — Device-resident encoder kept (E41)

- Activation now stays on device across all 24 blocks of a
  chunk: one pinned H2D load, device bias adds and scaled
  residuals (axpy / axpy_scaled with __fmul_rn+__fadd_rn to
  match host residual semantics), snapshots D2H only at
  CTC/boundary layers when timing is requested, one D2H
  store after device final RMSNorm. Falls back to the
  per-subfunction path (host state untouched) if any step
  fails; env NANO_DEVICE_ENC=0 disables.
- Solo A/B both orderings (env toggle, same binary):
  **encoder −30% el/ja, −20% ko** (larger than the copy
  bandwidth alone explains — host residual_add loops, host
  bias loops and per-subfunction Matrix allocations are
  also eliminated), decoder identical, all exact.
  Verdict: **KEEP, default on** (`23764cd`).
- Full GPU corpus: RTFx 98.163, 28/28 exact. Modes
  exact/valid (snapshot path verified). Ledger 8189 rows.

## Entry 96 — Frontend-resident pre_encode measured neutral, rejected

- Implemented frontend-resident variant: pre_encode_impl
  with D2D finish into enc_x (no host Matrix round-trip),
  separate NANO_FRONTEND_RESIDENT toggle, fallback to host
  pre_encode on any failure. Solo A/B both orderings,
  5 reps, block residency on in both arms: encoder pooled
  medians identical (el 0.1065 vs 0.1065 s on/off; ja/ko
  likewise neutral; fr noise-dominated), all exact.
  The removed round-trip is bounded by one pinned
  D2H+H2D pair (~0.3 ms/clip, ~0.3% of encoder) — below
  A/B resolution (±1-2% session drift).
- Verdict: **REJECT (measured neutral)**; change reverted,
  kept E41 stands (corpus 98.163). Evidence:
  `benchmarks/runs/native/ab-cuda-frontres-*.jsonl`,
  patches in `benchmarks/prototypes/patch_frontres*.py`.
  Revisit only as part of a larger frontend overhaul
  (e.g. device log-Mel), where the round-trip would be
  removed together with the mel H2D.

## Entry 97 — Fused flash-style attention prototype rejected

- Post-E41 attention-core baseline re-measured at boosted
  clocks (batched Lt chain, sync-timed incl. launches):
  T=313: 0.225-0.230 ms/layer (batched picks TN 1815-1820,
  NN 2133-2170, AV 1738-1744 GFLOPS); T=626: 0.981-0.987
  ms/layer (TN 1634-1658, NN 1717-1740, AV 1420-1430 GF).
- Fused flash prototype (warp per query row, shared K/V
  tiles of 32 keys, online softmax, one kernel for
  scores+softmax+AV): 2.1x slower at T=125, 3.7x at
  T=313, 3.5x at T=626 vs batched Lt chain in both runs
  (333-361 GFLOPS). Accuracy vs SGEMM chain relRMS
  3-5e-07 at T=313/626. Bottleneck is per-key warp shuffle
  reductions plus redundant expf issue; cuBLASLt batched
  GEMM tiling is far ahead of a simple custom kernel here,
  consistent with earlier custom-GEMM rejections.
- Verdict: **REJECT**; no integration (kept batched Lt
  stands, corpus 98.163). Prototype:
  `benchmarks/prototypes/flash_attn_prototype.cu`.

## Entry 98 — Decoder RMSNorm-folded i8 GEMV kept, lm_head excluded (E42)

- Post-E41 re-profile: decoder session norm category is
  ~10% of steady decoder time (25 calls/token); encoder
  elem (bias/SiLU/GLU) is the largest encoder non-GEMM
  item (~7.8 ms/clip el) but smaller in total terms.
  Decoder norm folding implemented: norm weights folded
  into i8-quantized GEMV weights at quantize time
  (per-group scales on folded values), in-kernel
  sum-of-squares accumulation with the warp-row GEMV,
  scale applied at the end; fallback rms+gemv when
  disabled/unavailable (env NANO_DECODER_NORMFOLD).
- Full fold (incl. lm_head) passed subset A/B (decoder
  −3%) but **failed the corpus gate**: 27/28 exact,
  cmn_hans_cn clip transcript flipped. Excluding the
  lm_head site (final-norm fold is the argmax-sensitive
  one) restored cmn exactness with the gain retained.
- Solo A/B both orderings vs E41 binary: **decoder
  −2…−3% on el/ja/ko**, encoder identical, all exact.
  Verdict: **KEEP partial fold, default on** (`259cfe1`).
- Full GPU corpus: RTFx 96.784, **28/28 exact** (aggregate
  within cross-session noise of E41's 98.163 session;
  subset A/B is primary evidence). Modes exact/valid.
  Ledger 8327 rows.

## Entry 99 — Fused split-key decoder attention kept (E43)

- Post-E42 profile: decoder attention is 24-28% of steady
  decoder stage (session attn category ~54 ms/clip el);
  encoder elem (bias+SiLU/GLU) ~7.8 ms/clip is smaller.
- Prototype at the REAL decoder shapes (head_dim=128,
  cross kw=1024, self kw=512 — an initial dim=64 prototype
  and guard never fired in situ, caught by session profile
  and config check): fused split-key attention (block per
  (head,128-key chunk): warp-per-key scores, local softmax,
  split-key AV partials; tiny per-head reduce kernel)
  beats the 3-kernel parallel sequence ×0.37-0.50
  sync-timed at cross315/cross650/self170, relRMS ~1.6e-07.
  (`benchmarks/prototypes/dec_attn_fused_prototype.cu`.)
- Integrated behind NANO_DECODER_ATTN_FUSED (dim<=128,
  nchunks<=16 guards, parallel-sequence fallback).
  Session attn category: 56.6 -> 27.3 ms (el single-shot).
  Solo A/B both orderings vs parallel attention on the
  same binary: **decoder −12…−13% on el/ja/ko/cmn**,
  encoder identical, all exact incl. cmn.
  Verdict: **KEEP, default on** (`a7d4520`).
- Full GPU corpus: RTFx 93.478 (slower-clock session;
  subset A/B primary), 28/28 exact. Modes exact/valid.
  Ledger 8477 rows.

## Entry 100 — Fused bias+SiLU / bias+GLU encoder elementwise kernels kept (E44)

- Post-E42 re-profile (in-run events, resident path):
  encoder elem (bias+SiLU/GLU scope pairs) ~7.8 ms/clip
  on el was the largest encoder non-GEMM item; decoder
  attention (larger total) was addressed as E43 first.
- Single-pass fused kernels in the resident encoder:
  bias_silu_gateup (FFN: adds gate/up biases then SiLU in
  one pass over the fused gate/up buffer) and
  bias_sigmoid_glu (conv: adds pointwise1 biases then
  sigmoid-GLU in one pass), replicating the exact op
  order of the previous two-kernel sequences. Env
  NANO_ENCODER_FUSED_ELEM=0 restores separate kernels.
- Solo A/B both orderings (env toggle, same binary):
  **encoder −2…−6% on el/ja/ko/cmn**, decoder identical
  (sanity), all exact. Verdict: **KEEP, default on**
  (`a6a93fd`).
- Full GPU corpus: RTFx 97.265, 28/28 exact (aggregate
  within cross-session range 93.5-98.2; subset A/B is
  primary evidence). Modes exact/valid. Ledger 8627 rows.

## Entry 101 — Post-E44 re-profile; KV-direct appends measured neutral, rejected

- Post-E44 steady profiles (el/ja/ko/cmn): decoder session
  gemv 63-67%, attn 16-18% (fused E43), copy 5-10%
  (el 13.0 ms/clip steady; KV self-append D2D copies are
  8 of 10 copy calls/token), norm ~5% (QK-norm scopes),
  elem ~5%. Encoder (E41 event profile): elem scopes now
  fused (E44); remaining bias+residual passes estimated
  ~1-2 ms/clip.
- Implemented KV-direct: self K/V GEMV + norm-folded GEMV
  write directly into selfK/selfV rows (RoPE in place),
  eliminating 8 append copies/token. Session copy category
  halves (7.1 -> 3.7 ms el single-shot, calls 1700 -> 340),
  but solo A/B both orderings (env toggle) is wall-neutral
  on the stable clips (el ratio 0.996, ja 1.004 pooled
  medians; ko/cmn/fr apparent gains track off-run spikes):
  copy launches were already pipelined ahead of execution,
  consistent with earlier batched-readback/graph rejections.
- Verdict: **REJECT (measured neutral)**; reverted, kept
  E44 stands (corpus 97.265). Evidence:
  `benchmarks/runs/native/ab-cuda-kvdirect-*.jsonl`,
  patch in `benchmarks/prototypes/patch_kvdirect.py`.
  Next candidates by measured size: encoder bias+residual
  pass fusion (~1-2 ms/clip est.) and decoder attn chunk
  tuning — both below the copy category nominal size but
  the copy work proved wall-hidden.

## Entry 102 — Encoder bias+residual fusion measured neutral, rejected

- Re-profile post-E44 (in-run events el/ja/ko/cmn + session
  profiler): decoder gemv 63-67%, attn 16-18%, copy 5-10%
  (addressed separately as Entry 101, wall-neutral),
  norm/elem ~5% each; encoder elem now fused (E44),
  remaining bias+residual passes ~1-2 ms/clip estimated.
- Implemented fused bias+residual kernels in the resident
  encoder (axpy_bias_kernel: bias folded into the scaled
  axpy with __fadd_rn/__fmul_rn matching prior op order)
  for FFN down, attention out and conv pw2 sites, behind
  NANO_ENCODER_FUSED_RESID.
- Solo A/B both orderings (5 reps, env toggle): first
  session pooled encoder ratios el x1.13 (thermal-trend
  contaminated onb run), ja x1.001, ko x1.005, cmn x1.005;
  repeat pair (reversed starting order, el+ja): el pooled
  x1.004, ja swings with session drift. No consistent win
  at the expected ~1% effect size, below A/B resolution
  under current CPU contention.
- Verdict: **REJECT (measured neutral)**; reverted, kept
  E44 stands (corpus 97.265). Evidence:
  `benchmarks/runs/native/ab-cuda-fusedresid-*.jsonl`,
  patch in `benchmarks/prototypes/patch_fusedresid.py`.

## Entry 103 — Fused-attention chunk-size variants measured, adaptive chunk rejected

- Prototype at real dim=128 shapes (sync-timed, two
  consistent runs): chunk64 vs kept chunk128 — cross315
  ×0.89, self170 ×0.75, cross650 ×1.06 (slower); chunk256
  slower everywhere (×1.13-1.39). Accuracy relRMS ~1.6e-07
  for all variants. (`benchmarks/prototypes/dec_attn_chunk_prototype.cu`.)
- Integrated shape-adaptive dispatch (chunk64 for
  length<=256, else 128) behind NANO_DECODER_ATTN_CHUNK64:
  solo A/B both orderings (5 reps) pooled decoder ratios
  el x0.987, ja x1.002, ko x0.992, cmn x0.992, fr x0.994 —
  wall-neutral in-stream (prototype sync-timing overstated
  launch-gap savings; KV streaming dominates in situ).
- Verdict: **REJECT** (below the >=15% attention-win gate
  and neutral integrated); reverted, kept E44 stands
  (corpus 97.265, chunk128). Evidence:
  `benchmarks/runs/native/ab-cuda-attnchunk-*.jsonl`,
  patch in `benchmarks/prototypes/patch_attnchunk.py`.

## Entry 104 — cuBLASLt workspace preference tuning rejected

- Prototype at integrated shapes (gate 315x4608x768,
  down 315x768x2304, qkv 315x768x768) plus classic
  313x3072x768, NN layout: heuristic returns only 2-3
  algos on TU117 regardless of MAX_WORKSPACE_BYTES
  preference (none/32MB/128MB). Interleaved best-algo
  timing (two runs): pref32 ×1.00-1.18 and pref128
  ×1.00-1.18 vs current baseline (pref none + 8MB buffer)
  — neutral at gate/classic, ~6% slower at down, ~16%
  slower at qkv. Pick-phase medians occasionally favored
  larger workspaces but did not survive interleaving.
- Verdict: **REJECT** (no consistent >5% win; larger
  workspaces are neutral-to-slower and would cost
  24-120MB VRAM). Kept 8MB timed-selection baseline
  stands. Prototype:
  `benchmarks/prototypes/lt_workspace_bench.cu`.

## Entry 105 — 2-warp-per-row i8 GEMV variants rejected

- Prototype variants vs kept warp-per-row kernel (E40),
  cold interleaved at boosted clocks, two consistent runs
  (`benchmarks/prototypes/gemv_i8_2warp_bench.cu`):
  2-warps-per-row (block64/row, smem-combined) is ×1.03-1.11
  SLOWER than kept warp kernel at lm_head/down/3072x1024
  shapes; 2-rows-per-block variant similar or worse.
  Accuracy identical (relRMS 0.0055-0.0057).
- Verdict: **REJECT** (no >=15% win; negative at all
  shapes). Kept warp-per-row kernel stands (corpus
  97.265). The combined device log-Mel + resident
  frontend alternative was not pursued: frontend-resident
  alone measured neutral (Entry 96) and log-Mel is only
  ~2-3% of stage time.

## Entry 106 — Combined device log-Mel + resident frontend kept (E45)

- Standalone prototype vs host reference (el/ko PCM):
  cuFFT-batched log-Mel pipeline (emphasis/framing kernel,
  batched R2C FFT, powers, Lt-NN filterbank GEMM, log,
  double-accumulated per-bin normalization) matches host
  features() at relRMS 4e-07-1.5e-06 in 0.69-0.71 ms vs
  7-14 ms host stage time in situ.
  (`benchmarks/prototypes/logmel_dev_prototype.cu`.)
- Integrated: Backend logmel_frontend_resident (cuFFT plan
  cached per frame count, pinned PCM staging, optional
  host mel materialization for timing modes) feeding the
  resident frontend impl (D2D into enc_x); encode_pcm_device
  entry with full host fallback (features()+encode());
  dump mode stays on the host path. Env
  NANO_DEVICE_LOGMEL=0 disables. A mutex-ordering hang in
  the first integration (impl retained its own lock) was
  found by smoke test and fixed by moving the lock to the
  wrapper.
- Solo A/B both orderings (env toggle): features+encoder
  **−5…−7% on el/ja/ko/cmn**, total −2…−3%; fr short clip
  regresses in the encoder segment (~+6 ms, first-clip
  ramp artifact pattern) but corpus aggregate dominates.
  All exact incl. cmn. Verdict: **KEEP, default on**
  (`9703630`).
- Full GPU corpus: RTFx 109.104, 28/28 exact; features
  stage share falls to 0.3%. Modes exact/valid.
  Ledger 8777 rows.

## Entry 107 — FP16 cross-KV fused decoder attention kept (E46)

- Post-E45 re-profile (in-run events el/ja/ko/cmn):
  decoder GEMV 66-67%, attn 17-18%, elem/norm ~5% each,
  copy ~5%; encoder elem ~5.9 ms/clip el (post-E44).
  Cross-attention KV streaming (315-650 x 1024 FP32 per
  layer per token) is the attn bottleneck.
- Prototype at real shapes: FP16-KV fused2 variant
  ×0.87 vs FP32 fused2 at cross315, ×0.72 at cross650,
  ×1.07 slower at self170 (small KV fits cache) —
  cross-only FP16 chosen. Accuracy relRMS 2.2-2.3e-04
  vs FP32 par3 reference.
- Integrated: one-time FP32->FP16 conversion of cross KV
  at prompt setup, FP16 fused kernel for cross-attention
  only (self stays FP32), env NANO_DECODER_ATTN_FP16KV.
  Session attn 26.3 -> 24.3 ms (el single-shot).
  Solo A/B both orderings (5 reps): decoder pooled
  ×0.986-0.990 on el/ja/ko/cmn, encoder identical, all
  exact. Verdict: **KEEP, default on** (`755e598`).
- Full GPU corpus: RTFx 106.919, 28/28 exact. Modes
  exact/valid. Ledger 8967 rows.

## Entry 108 — Post-E46 re-profile; norm-ssq 4-accumulator variant rejected

- Steady decoder shares (2nd-request session profiles,
  el/ja/ko/cmn): GEMV 66-68%, fused attn 16-18%, elem
  ~5.8%, norm (QK-norm scopes) ~5.2%, copy ~4.6%.
  Encoder (event profile): GEMMs ~44 ms/clip el at
  2927-3136 GFLOPS, frontend ~6-8 ms, elem ~5.9 ms,
  attn_gemm ~3.8 ms, norm/rope/softmax ~1.6-1.9 ms each,
  dwconv ~0.85 ms, logmel ~1-3 ms, copies <0.3 ms.
- Prototype for the norm-folded GEMV ssq cost (the only
  untried GEMV sub-cost): plain warp vs current
  single-accumulator ssq vs 4-accumulator ssq at
  (3072,1024), (1024,1024), (16384,1024), (1024,3072).
  ssq itself costs only 0.5-5% over plain; norm4 vs
  norm1 ×0.997-1.003 (neutral, two runs) — dependency
  chain is hidden by occupancy. Accuracy identical
  (relRMS 0.0062-0.0066 folded reference).
  (`benchmarks/prototypes/gemv_norm_ssq_bench.cu`.)
- Verdict: **REJECT** norm4 (neutral); no integration.
  No other candidate clears the gate from this profile:
  GEMV mapping variants, attn chunking, KV-direct,
  bias+residual and frontend-resident were previously
  measured neutral/rejected (E96-E105), and the remaining
  encoder segments are each <=2 ms/clip. Kept E46 stands
  (corpus 106.919).

## Entry 109 — Two-rows-per-warp i8 GEMV variants rejected

- Prototype vs kept warp kernel (plain and norm-folded
  variants sharing activation loads + ssq across two
  output rows), cold interleaved at (3072,1024),
  (1024,1024), (16384,1024), (1024,3072), two runs:
  warp2rows vs plain warp ×1.00-1.01 at lm_head/down/
  QKV shapes (×0.83 only on the tiny 1024x1024 shape);
  warp2rowsNorm vs norm1 ×0.94-0.99 at main shapes
  (×0.83 tiny shape). Accuracy identical (relRMS
  0.0062-0.0066). Below the >=15% gate at the shapes
  that matter (lm_head/down/QKV traffic).
  (`benchmarks/prototypes/gemv_2rows_bench.cu`.)
- Verdict: **REJECT**; no integration. Kept E46 stands
  (corpus 106.919). Activation-load sharing does not
  help because the kernel is weight-streaming bound;
  the extra row's unpack/FMA work cancels the saved
  activation loads and ssq.

## Entry 110 — Post-E46 GEMM re-profile; direct conv0 prototype rejected

- Integrated per-shape event profile on E46 (warm reruns;
  cold-process medians are clock-ramp artifacts and were
  discarded): gate fused 2965 GFLOPS, down/QKV/attn-proj
  2260-2911 GFLOPS range on the flushed subset — main
  GEMMs remain at the 2927-3136 GFLOPS ceiling band.
  Lagging shapes are all small-share: frontend conv0
  (K=9) ~605-684 GF, proj3/proj6 TN ~1850-1920 GF,
  logmel filterbank ~2000-2300 GF, decoder prompt M=6
  GEMMs ~300-400 GF (launch-bound, ~1 ms/clip total).
- Direct-conv prototype for conv0 (thread-per-(t,f)
  register mel9 v1; shared-weight-tile v2) vs current
  im2col+LtTN: ×24.5 and ×9.6 slower respectively
  (exact math, relRMS 0) — naive direct conv has no
  weight reuse; a competitive version is a full tiled
  GEMM rewrite, consistent with prior custom-GEMM
  rejections. (`benchmarks/prototypes/conv0_direct_bench.cu`.)
- Verdict: **REJECT**; no integration. No remaining
  shape with >1% total-time share sits below ceiling
  prototypes could plausibly reach. Kept E46 stands
  (corpus 106.919).

## Entry 111 — Post-E46 segment profile; prompt warp-batch GEMV rejected

- Profiles (in-run CUDA events, el/ja/ko/cmn): decoder
  steady GEMV 66-68%, fused attn 16-18%, elem/norm ~5%
  each, copy ~5%. Encoder segments (event profile, per clip
  el): elem ~5.9 ms, norm ~1.9 ms, rope ~1.6 ms,
  softmax ~1.6 ms, dwconv ~0.85 ms, attn_gemm ~3.8 ms,
  logmel ~1-3 ms; frontend sub-segments (first-call
  inflated totals): im2col ~0.15 ms, depthwise
  ~0.9-2.9 ms, transpose ~0.1-0.25 ms, frontend elem
  ~2.6 ms (ko); prompt M=6 GEMMs ~1.8 ms/clip total
  (3072x1024: 0.105 ms x7, 1024x1024: 0.039 x14,
  1024x3072: 0.107 x3.5, 512x1024: 0.023 x7).
- Prototype warp-batch i8 GEMV for prompt shapes
  (warp per output row, M=6 activation rows share
  weight loads/unpack), vs Lt TN FP32 at
  (3072,1024), (1024,1024), (1024,3072), (512,1024):
  x0.90-1.02 (neutral), accuracy relRMS 0.0055 vs
  SGEMM. Compute-bound on unpack+6xFMA per weight
  element; no traffic win materializes at M=6.
  (`benchmarks/prototypes/prompt_gemv_bench.cu`.)
- Verdict: **REJECT** warp-batch prompt GEMV; no other
  candidate clears gates from this profile (frontend
  direct conv already rejected E110; remaining segments
  each <=~2 ms/clip). Kept E46 stands (corpus 106.919).

## Entry 112 — Manual split-K cuBLASLt decomposition rejected

- Prototype at gate/down/QKV/classic shapes (NN layout,
  interleaved best-algo timing, three runs): manual
  split-K (K/2, K/3 passes with beta accumulation,
  per-subshape timed algo selection) is ×1.02-1.12
  SLOWER than the kept single-call timed Lt at every
  shape. Accuracy exact after fixing the A-slice offset
  (relRMS <=3.7e-06). Extra passes re-read/re-write the
  output matrix and launch overhead eats any algo gain;
  the heuristic's own split-K algos (when selected by
  timed search) already cover this space.
  (`benchmarks/prototypes/lt_splitk_bench.cu`.)
- Verdict: **REJECT**; no integration. Kept single-call
  timed Lt stands (corpus 106.919).

## Entry 113 — Post-E46 GEMV re-profile; __ldg / 256-thread variants rejected

- Steady decoder session (el/ja/ko/cmn, 2nd request):
  GEMV 66-68% (~95-100 ms/clip el), fused attn 16-18%,
  elem ~5.8%, norm (QK scopes) ~5.2%, copy ~4.6%.
  GEMV remains the dominant segment; no untried
  structural variant remains from prior studies.
- Prototype load-path variants vs kept warp kernels
  (cold interleaved, two runs): __ldg instead of __ldcs
  is x1.00-1.07 slower/neutral at lm_head/down/QKV
  shapes; 256-thread blocks x0.99-1.05 neutral.
  Accuracy identical. (`benchmarks/prototypes/gemv_ldg_bench.cu`.)
- Verdict: **REJECT**; no integration. Kept E46 stands
  (corpus 106.919). The warp-per-row __ldcs kernel at
  ~165 GB/s lm_head (88% of read ceiling) is the local
  optimum across all mapping/load-path variants tested.

## Entry 114 — Post-E46 segment re-profile; custom encoder AV kernel rejected

- Re-profile (sessprof steady + encprof5 segments):
  decoder GEMV 66-68%, fused attn 16-18%, elem/norm ~5%
  each, copy ~5%; encoder frontend non-GEMM (im2col
  ~0.15 ms, depthwise ~0.9 ms, transpose ~0.1-0.25 ms,
  frontend elem ~2.6 ms first-call-inflated) and prompt
  M=6 GEMMs ~1.8 ms/clip are all <=1% segments.
- Encoder AV prototype (thread-per-output-element,
  K-loop in registers) vs batched Lt AV at T=315/650:
  x3.4-4.4 slower (392-402 GFLOPS vs Lt 1341-1778),
  exact math (relRMS 0). Query-tile of 8 re-reads V
  ~79x; a competitive version needs GEMM-scale tiling
  (the rejected flash/custom-GEMM territory).
  (`benchmarks/prototypes/av_custom_bench.cu`.)
- Verdict: **REJECT**; no integration. Every remaining
  segment is either at its measured ceiling (GEMM/GEMV),
  wall-hidden (copies/launches), or <=1% of total.
  Kept E46 stands (corpus 106.919).

## Entry 115 — Properly tiled encoder attention prototype rejected

- Tiled flash-style kernel (16-row query tiles, shared
  K/V tiles of 32 keys with padded stride, lane-per-key
  scores without shuffle reductions, warp-per-row online
  softmax, dim-lane AV accumulation) vs batched Lt chain
  at T=313/626, two consistent runs: ×2.28-2.31 / ×2.13-2.20
  slower (536-583 vs 1341-2170 GFLOPS effective), accuracy
  relRMS 2.4-3.6e-07. Better than the naive flash v1
  (Entry 97, ×3.5-3.7) but still far from cuBLASLt batched
  GEMM tiling; shared-load instruction count dominates.
  (`benchmarks/prototypes/attn_tiled_bench.cu`.)
- Verdict: **REJECT**; no integration. Kept batched Lt
  attention stands (E37/E43, corpus 106.919).

## Entry 115 — Q-norm/RoPE fusion into fused decoder attention kept (E47)

- Post-E46 re-profile: decoder GEMV 66-68%, fused attn
  16-18%, elem/norm ~5% each. The norm category is QK-norm
  kernels (Q rope + K rope + cross-Q norm, 12 launches/
  token). Q-side fusion prototyped: lane registers in
  fused2 phase1 already hold paired dims, so Q RMSNorm
  (+RoPE for self) folds into phase0 with one warp ssq
  reduce and register-resident transformed values.
  Standalone bench vs separate-qknorm+fused2: self170
  x0.80-0.87, cross315 x0.89-0.90, accuracy relRMS
  ~6e-08 (after fixing a bench restore artifact).
  (`benchmarks/prototypes/qfuse_bench.cu`.)
- Integrated: templated QMODE in both fused kernels
  (self: norm+rope; cross FP16: norm only), separate
  qknorm launches skipped when fused, fallbacks intact;
  env NANO_DECODER_QFUSE. Solo A/B both orderings (5 reps,
  env toggle): decoder pooled x0.959-0.971 on all five
  subset clips, encoder identical, all exact incl. cmn.
  Verdict: **KEEP, default on** (`9bada1b`).
- Full GPU corpus: RTFx 108.197, 28/28 exact. Modes
  exact/valid. Ledger 9157 rows.

## Entry 116 — Post-E46 GEMV re-profile; plain-load and preload4 variants rejected

- Steady decoder session (el/ja/ko/cmn, 2nd request):
  GEMV 66-68% (~95-100 ms/clip el), fused attn 16-18%,
  elem ~5.8%, norm ~5.2%, copy ~4.6%. GEMV remains the
  dominant segment; per-shape rates from Entry 108/113
  benches: lm_head ~165 GB/s, down/QKV ~137-145 GB/s.
- Prototype untried load-path variants vs kept warp
  kernels (cold interleaved, two runs): plain loads
  (no __ldcs) x1.00-1.07 slower/neutral and 4-chunk
  software-preloaded weight loads x1.01-1.10 slower/
  neutral at lm_head/down/QKV shapes, accuracy
  identical. (`benchmarks/prototypes/gemv_ldg2_bench.cu`.)
- Verdict: **REJECT**; no integration. Kept E46 stands
  (corpus 106.919). Across block/warp/2-warp/2-row/
  uint4/uint32/DP4A/PRMT/ssq/load-path/preload variants
  the warp-per-row __ldcs kernel is consistently the
  local optimum for this weight-streaming regime.

## Entry 117 — Register-blocked tiled encoder AV kernel rejected

- Prototype vs batched Lt AV at T=315/650 (sync-timed,
  two consistent runs): tiled kernel (64-row query tiles,
  shared K/V staging, 4x4 register microtiles) reaches
  1175-1179 GFLOPS vs Lt 1339-1771 GFLOPS — x1.14-1.51
  slower, exact accuracy (relRMS 0). Better than naive
  thread-per-element AV (Entry 114, ~400 GFLOPS) by ~3x
  but still below cuBLASLt batched-GEMM tiling.
  (`benchmarks/prototypes/av_tiled_bench.cu`.)
- Verdict: **REJECT**; no integration. Kept batched Lt
  AV stands (E37/E43, corpus 108.197). Together with
  flash/tiled-attention/custom-GEMM results, custom
  kernels cannot approach cuBLASLt tiling on TU117
  within reasonable effort; remaining segments are at
  measured ceilings or <=1% each.

## Entry 118 — Merged QKV and gate/up norm-folded GEMV launches kept (E48)

- Per-shape decoder GEMV profile (in-session events by
  (rows,cols,folded)): gate/up folded (3072x1024) is the
  largest GEMV total (30.9 ms/clip el at 138 GB/s),
  lm_head (16384x1024 plain) 17.2 ms at 166 GB/s, down
  14.7 ms at 146 GB/s, Q/out/co ~13 ms each at 105-110
  GB/s (small-shape latency), K/V ~8.7 ms at 82 GB/s.
- Merged-launch prototype (sync-timed): QKV 3->1 launch
  x0.83, gate+up 2->1 launch x0.95, outputs bitwise
  identical. (`benchmarks/prototypes/gemv_merged_bench.cu`.)
- Integrated: matrix_vector_i8g64norm_merged kernel over
  concatenated segments, contiguous slice buffers for
  q/k/v and gate/up, env NANO_DECODER_MERGED_GEMV with
  separate-launch fallback. Solo A/B both orderings
  (5 reps, env toggle): decoder pooled x0.975-0.982 on
  all five subset clips, all exact incl. cmn.
  Verdict: **KEEP, default on** (`256cbd8`).
- Full GPU corpus: RTFx 108.646, 28/28 exact. Modes
  exact/valid. Ledger 9347 rows.

## Entry 118 — Post-E48 GEMV per-shape profile; persistent row-stride rejected

- Per-shape decoder GEMV profile (in-session events,
  steady 2nd request, el): gate/up merged (6144x1024)
  28.8 ms/clip at 149 GB/s is the largest GEMV total;
  lm_head (16384x1024) 17.2 ms at 166 GB/s; down
  (1024x3072) 14.7 ms at 145 GB/s; QKV merged
  (2048x1024) ~11 ms at 126-130 GB/s; Q/out/co
  (1024x1024) ~13 ms each at 105-110 GB/s (small-shape
  latency); K/V (512x1024) ~8.7 ms at 82 GB/s.
- Prototype persistent row-stride warp GEMV (fixed
  128-block grid, warps stride over rows; plain and
  norm-folded variants) vs kept warp kernels at
  lm_head/down/QKV shapes: x1.01-1.04 slower in two
  runs, accuracy identical. Block scheduling was not
  the limiter. (`benchmarks/prototypes/gemv_persist_bench.cu`,
  profiler patch `benchmarks/prototypes/patch_gemvprof3.py`.)
- Verdict: **REJECT**; no integration. Kept E48 stands
  (corpus 108.646). Across all mapping/load-path/
  scheduling variants tested, warp-per-row __ldcs is
  the local optimum for this weight-streaming regime.

## Entry 119 — Int4 group-64 lm_head GEMV rejected (speed and accuracy)

- Prototype vs kept i8 warp kernel at (16384,1024),
  two consistent runs: int4 warp is x2.89-2.91 SLOWER
  (0.294 vs 0.102 ms) despite halved weight traffic —
  unpack+dot instruction cost dominates at one
  32-element chunk per lane. Accuracy vs FP32 reference
  over a 64-token batch: relRMS 0.100 (i8: 0.0055) with
  12/64 argmax flips (i8: 0/64; min reference margin
  0.0028) — corpus exactness would certainly fail.
  (`benchmarks/prototypes/int4_lmhead_bench.cu`.)
- Verdict: **REJECT** on both gates; no integration.
  Kept i8 lm_head stands (corpus 108.646). Halving
  lm_head traffic is not available at acceptable
  precision on this hardware: int4 quantization noise
  is ~18x the i8 level and argmax flips are frequent
  at realistic logit margins.

## Entry 120 — Online single-pass softmax integrated-neutral, rejected

- Re-profile E48 (sessprof steady): GEMV 67-69%, attn
  16-18%, elem ~6%, norm ~5%, copy ~5%. Encoder segments
  from Entry 111 encprof5 stand (elem ~5.9 ms/clip el,
  softmax ~1.55 ms, norm/rope ~1.6-1.9 ms each).
- Prototype: warp-per-row RMSNorm x1.27-1.47 slower
  (rejected in-bench); single-pass online softmax
  (register-held elements, shared (max,sum) tree merge,
  one read + one write) x0.72 at T=315 / x0.82 at T=650
  vs current 3-pass batched softmax, accuracy relRMS
  ~6e-08. (`benchmarks/prototypes/norm_softmax_bench.cu`.)
- Integrated online softmax (rows<=1024, passes-kernel
  fallback, env NANO_ENCODER_SOFTMAX_ONLINE): A/B both
  orderings is inconclusive — el ON runs split between
  -2.3% (good Lt algo pick) and +33% (bad timed-selection
  picks in 2 of 3 ON processes, a pre-existing selection
  variance), ja consistently ~-1%. Expected integrated
  effect (~0.4% of encoder) is below A/B resolution
  under selection variance.
- Verdict: **REJECT (integrated-neutral)**; reverted,
  kept E48 stands (corpus 108.646). Evidence:
  `benchmarks/runs/native/ab-cuda-softmax-*.jsonl`,
  `benchmarks/prototypes/patch_softmax.py`. Revisit if
  Lt algo selection is stabilized (deterministic picks
  would raise A/B resolution for all small effects).

## Entry 121 — Stabilized Lt selection + online softmax kept (E49)

- Root cause of ±30% encoder swings: sequential timed
  algo selection at process start measures early algos
  at cold clocks and later algos warm — a systematic
  ordering bias. Stabilized selection (mode 2, env
  NANO_LT_SELECT): 80 ms memset clock warmup once, then
  round-robin timed reps (7 per algo, median) in both
  lt_gemm and lt_attn_arm. Modes 0/1/2 measured pooled
  encoder within ~1.5% in a calm session (no bad picks
  observed in 9 processes) — mode 2 kept as principled
  variance insurance at zero measured cost.
- Online softmax re-gated on top: solo A/B both orderings
  (5 reps, env toggle) encoder pooled x0.988-0.995 on
  el/ja/ko/cmn, all exact — consistent with the bench
  segment win (x0.72-0.82) at the expected ~0.4-1%
  encoder scale, now measurable without selection noise.
- Verdict: **KEEP both, default on** (`1a2f21c`).
- Full GPU corpus: RTFx 111.518, 28/28 exact. Modes
  exact/valid. Ledger 9517 rows.

## Entry 122 — Cached tensor pointers in resident encoder loop kept (E50)

- Post-E49 gap analysis (encprof6 segment sums vs stage
  wall, el/ko x8 requests): steady segment sums account
  for ~98% of feat+enc wall (el ~102.5 of 104.4 ms);
  residual idle gap is only ~2% (launch latency at
  segment boundaries), so CUDA graphs/persistent
  launches are not justified (consistent with the
  decoder-graph rejection). The largest recoverable
  slice is host-side per-block string-keyed model.get()
  lookups (~816/clip with string constructions).
- Cached per-layer tensor pointers in run_resident_blocks
  (process-lifetime cache keyed by Model identity; same
  tensors, same op order). Solo A/B both orderings vs
  E49 binary (5 reps): encoder pooled x0.989-0.998 on
  el/ja/ko/cmn, decoder identical, all exact.
  Verdict: **KEEP** (`466acfe`).
- Full GPU corpus: RTFx 112.35, 28/28 exact. Modes
  exact/valid. Ledger 9687 rows.

## Entry 123 — Down/QKV GEMV phase breakdown; all fix candidates rejected

- Phase ablations (sync-timed, then event-amortized):
  weight-load-only reaches 170 GB/s (down 1024x3072) and
  185 GB/s (lm_head 16384x1024, ~read ceiling 187), vs
  full kernels 156/153 GB/s — the down/lm_head gap is
  unpack + activation-load + scale work on top of weight
  streaming, not weight-stream itself. Norm-folded shapes
  run 141 (gateup 6144x1024) / 131 (qkv 2048x1024) GB/s.
- Shared-memory activation staging per block (the
  suggested fix): x1.11-1.24 slower at all shapes
  (staging pass + barrier + occupancy loss). REJECT.
- uint4 (16B/lane) loads: x1.54-1.74 slower (register
  pressure) and a scale-index bug in the prototype.
  REJECT. 2-vector ILP, block-256, __ldg on activations:
  neutral (x0.99-1.02). REJECT.
- Separate rms-scale kernel + plain GEMV epilogue:
  plain is x0.94-0.97 vs norm-folded, but the extra
  launch/dependency makes the pair x1.02-1.12 slower
  net. REJECT. Block-shared ssq (warp computes 1/4 of
  ssq, shared reduce): x1.02-1.03 slower (barrier).
  REJECT.
- Template-K (constant-trip unroll): bench x0.979-0.984
  on down consistently (3 runs), neutral on lm_head/
  gateup. Integrated for plain K=3072 only (env
  NANO_CUDA_I8_TK): solo A/B both orderings decoder
  pooled x0.998-1.002, all exact — integrated-neutral.
  REVERTED. Evidence:
  `benchmarks/runs/native/ab-cuda-tk-*.jsonl`,
  `benchmarks/prototypes/gemv_phases{,2,3,4}_bench.cu`,
  `benchmarks/prototypes/patch_tk.py`.
- Verdict: warp-per-row __ldcs kernel remains the local
  optimum across all variants; E50 stands (corpus
  112.35). No code change.

## Entry 124 — PRMT/magic-number unpack variants neutral, rejected

- SASS of kept kernel: compiler already emits I2F.S8 for
  byte 0 of each word and shift chains for other bytes
  (~14-16 instr per 8 elems incl. 8 conversions).
- Prototypes (event-amortized, bitwise exact outputs,
  relRMS 0 vs kept kernel at all shapes): magic-float
  unpack ((byte&0xFF)^0x4B000080 bitcast - 8388736,
  exact for all int8), hybrid (I2F.S8 byte0 + magic
  rest), PRMT-replicate + I2F.S8, PRMT-isolate + magic.
  Timing vs kept kernel: down x0.991-0.998, lm_head
  x0.993-1.002, gateup (norm) x0.994-1.004 across two
  runs — all within noise, far below the >=5% segment
  gate. (`benchmarks/prototypes/gemv_magic_bench.cu`.)
- Verdict: **REJECT all unpack variants, no integration.**
  Instruction-form substitution does not move the
  kernel: conversion/LOP/FADD pipes overlap under
  occupancy; the residual gap to the weight-load-only
  ceiling (170/185 GB/s) is latency/occupancy mix, not
  unpack encoding. Kept shift+I2F kernel stands.

## Entry 125 — Limiter profiling (ablation in place of Nsight Compute)

- Nsight Compute is unavailable in this environment (not
  installed; perf-counter access needs admin/sudo, which
  is not available). Limiter identification done by
  systematic ablation benches instead.
  (`benchmarks/prototypes/gemv_limiter_bench.cu`,
  `gemm_shapes_bench.cu`.)
- i8 GEMV at down (1024x3072): issue-only instruction
  stream takes 19% of full kernel time (35% at lm_head)
  — not issue-bound. Pure weight-streaming is flat vs
  parallelism (split-K streaming s1/s2/s4: 170/169/168
  GB/s) — not warp-count/latency-bound; the down-shape
  streaming ceiling itself is ~170 GB/s (short-kernel
  ramp + stream count) vs 185 at lm_head. Register caps
  (--maxrregcount 40/32) monotonically hurt (down
  158->144/139->129/127 GB/s) — occupancy is not the
  limiter; 52 regs/SM-resident config already optimal.
  Full split-K i8 GEMV (atomic or workspace+reduce):
  x1.10-1.19 slower at down/lm_head (extra launch/
  memset/atomic overhead). REJECT.
- Encoder Lt GEMM shapes: track the 4096^3 reference
  within ~5-15% in the same session (no shape-specific
  pathology); heuristic[0] is up to ~22% off the timed
  best algo at some shapes (e.g. 315x2304x768) — already
  handled by E49 stabilized timed selection. Sustained
  square GEMM measures ~1900 GFLOPS vs 2927-3136 burst
  records: sustained clocks are power/thermal capped on
  this laptop, so part of the nominal peak gap is not
  software-addressable.
- Verdict: **no fixable stall identified; no integration.**
  The GEMV limiter is dependent consumption on the DRAM
  stream (pure streaming hits the ceiling only with no
  consumer work), and the GEMM limiter is sustained
  clock + tile waves with algo selection already tuned.
  E50 stands (corpus 112.35).

## Entry 126 — Sustained-power ceiling measured; no custom-kernel headroom

- Polled SM clock/power (nvidia-smi, up to back-to-back
  sampling) during (a) sustained pure Lt GEMM loop and
  (b) a full pinned-corpus run of the E50 binary.
  Pure GEMM sustained: clock steady at ~1605-1620 MHz
  (349/419 high-frequency samples in 1600-1649 bin; no
  oscillation), power 49 W (cap), temp 86 C, util 99%.
  Corpus run: clock median 1500 MHz (p10 1380, p90
  1665), power ~47 W, util ~91%, temp 85 C.
  Achievable FP32 peak at capped clock: 3318 GFLOPS
  (pure GEMM) / 3072 GFLOPS (corpus duty).
- Sustained library throughput: 2048^3 Lt/classic
  SGEMM ~1910 GFLOPS (58% of capped-clock peak);
  encoder shapes best-algo 1550-1910 GFLOPS in-session.
  Classic cublasSgemm == Lt heuristic[0] (same kernels);
  Lt split-K algo wins +15-21% at small-M shapes
  (315x2304x768: 1861 vs 1541) — already captured by
  the runtime's E49 stabilized timed selection.
  (`benchmarks/prototypes/gemm_sustained.cu`,
  `gemm_classic_vs_lt.cu`.)
- Historical 2927-3136 GFLOPS records were short-window
  bursts at transient clocks; sustained operation is
  power-capped at ~49 W. A custom shape-specialized
  SGEMM/AV kernel faces the same cap and would have to
  beat cuBLAS's sm75 kernels sustained — four prior
  custom SGEMM and three custom AV attempts were all
  slower. Measurement shows no software-addressable
  headroom: the runtime already selects the best
  returned algo per shape under the sustained ceiling.
- Verdict: **ceiling documented; no prototype justified**
  (would repeat seven rejected attempts against a
  power cap). E50 stands (corpus 112.35).

## Entry 127 — Shape-specialized SGEMM prototype ties Lt at gate/up, loses elsewhere

- Prototype (as requested): custom SGEMM for encoder
  shapes, block tile 128x64, BK=16, 128 threads, thread
  tile 8x8, float4 smem staging, double buffering,
  optional split-K 2/4 with workspace+reduce. 140 regs,
  25.6 KB smem, no spills. Correctness vs CPU reference:
  maxrel ~1e-6 at all shapes (split1 full, split2
  sampled). (`benchmarks/prototypes/sgemm_spec_bench.cu`.)
- Sustained-window timing (PER=400-800 back-to-back,
  rotating arms) vs best-of Lt algos, % of the measured
  3318 GFLOPS capped-clock ceiling:
  - 650x2304x768 (gate/up): custom_s1 1596 GFLOPS vs
    Lt0 1582 (x0.991, tie within noise); split-K custom
    slower (1519/1432).
  - 315x2304x768: custom 1530 vs Lt1 split-K 1819
    (x1.189 slower).
  - 650x768x2304 (down-proj): custom_s2 1572 vs Lt1
    1726 (x1.098 slower).
- Verdict: **REJECT (below gate)**. The prototype ties
  the library at the largest shape but loses at small-M
  shapes where Lt's split-K algo excels; no >=5% segment
  win exists to justify integration/A-B. Combined with
  Entry 126 (sustained ceiling is power-capped; runtime
  already timed-selects best Lt algo per shape), the
  library path is at the sustainable throughput for
  these shapes. No code change; E50 stands.

## Entry 128 — Warp-per-row fused encoder AV prototype far below library

- Prototype (as requested): warp-per-row AV at
  head_dim=96, three variants (1 row/warp with 3
  cols/lane and shfl broadcast; 2 rows/warp sharing V
  loads; float4-chunk variant with 24 active lanes).
  Accuracy vs library strided-batched SGEMM: bitwise
  exact (relRMS 0) at T=315/650.
  (`benchmarks/prototypes/av_warp_bench.cu`.)
- Sustained-window timing vs library strided batched
  (% of 3318 GFLOPS capped-clock ceiling):
  - T=650: warp1 408, warp2 584, warp4 457 GFLOPS vs
    lib 1313 (x2.25-3.22 slower).
  - T=315: warp1 407, warp2 584, warp4 450 vs lib 1483
    (x2.54-3.64 slower).
- Verdict: **REJECT decisively** — no integration/A-B
  justified. The library batched AV at 1313-1483
  sustained GFLOPS is far above every custom AV form
  tried (warp-per-row now joins thread-per-element,
  tiled flash and register-blocked tiled rejections).
  With Entry 127 (custom SGEMM ties Lt only at the
  largest shape, loses at small-M) and Entry 126
  (49W sustained-power ceiling: 3318 GFLOPS pure-GEMM
  clocks, 3072 at corpus duty), the runtime's
  best-of-Lt library path is at the sustainable
  throughput for encoder GEMM/AV shapes. E50 stands.

## Entry 129 — Vulkan SGEMM lane v2 (tiled, transposed cache, persistent buffers)

- New lane behind `--device vulkan` (env/build `NANO_VULKAN=ON`):
  minimal Vulkan 1.0 compute backend in `native/nano/vulkan_gemm.cpp`
  dispatching from `linear()` for multi-row GEMMs; CPU fallback elsewhere.
  Shader: `native/nano/shaders/sgemm.comp` (embedded SPIR-V header).
- v1 naive kernel measured (test harness
  `benchmarks/prototypes/vulkan_sgemm_test.cpp`): correct but ~1 ms/call
  fixed overhead (per-call allocations/descriptor resets/fence), 31 GFLOPS
  at 650x2304x768. Two portability bugs found+fixed via the harness:
  shader-stage flag enums, and host-visible weight cache OOM
  (weights moved to device-local memory via staging copies).
- v2 ports the beneficial CUDA lessons: E36-style **transposed weight
  cache** [K][N] in device-local memory, **16x16 shared-memory tiled**
  kernel (BK=16), and **persistent** activation buffers, descriptor set,
  command buffer, and fence (E41-style residency for the GEMM call).
  Correctness: exact vs CPU reference on all test shapes (maxerr ~1e-6).
  Microbench (20 reps, incl. upload/download/sync):
  - 650x2304x768: Vulkan 33.2 ms (69 GFLOPS) vs OpenBLAS 27.2 ms (85)
  - 315x768x2304: Vulkan 14.2 ms (79 GFLOPS) vs OpenBLAS 21.0 ms (53) — wins
  - Small-shape overhead: ~0.04-0.07 ms/call (was ~1 ms)
- Runtime (el clip, resident JSONL steady-state medians): encoder
  Vulkan 4.93 s vs CPU 3.71 s, transcripts identical/exact. Remaining gap:
  register blocking (2x2/4x4 thread tiles), async submission without
  per-call fence waits, and device-resident encoder activations (E41 port).
- Verdict: **KEEP as experimental lane** (default off; CPU/CUDA unchanged).
  Next: apples-to-apples corpus comparison vs CrispASR Vulkan under the
  pinned harness + exactness gates.

## Entry 130 — Vulkan lane pinned-corpus result (first apples-to-apples record)

- Pinned 28-clip corpus, text mode, resident process, 3 reps
  (warm-up excluded), `--device vulkan`, same harness and session
  conditions as the recorded CrispASR Vulkan baseline. Record:
  `benchmarks/runs/native/native-pinned-vulkan.jsonl`.
- **Aggregate RTFx 5.814, 28/28 clips exact** (84/84 reps verbatim).
  Stage shares: encoder 80.3%, decoder 19.3%, features 0.2%.
  Per-clip RTFx range 4.56-6.73.
- Tiers for scale: CUDA final 112.35 (19.3x ahead), recorded CrispASR
  Vulkan ~25.68 (4.4x ahead), optimized CPU bracket 12.535 (2.2x ahead).
  The lane is correct but not yet at parity with any of them; the
  encoder GEMM path (tiled 16x16, one output/thread, synchronous
  per-call submit) is the limiter, not correctness.
- Note: machine load was elevated during the run (5-min loadavg ~5);
  relative ordering vs same-session CPU microbench (Entry 129) is the
  reliable signal, not the absolute session aggregate.
- Next optimizations toward parity: register-blocked thread tiles
  (2x2/4x4 outputs per thread) with double-buffered tiles, larger
  workgroups, async submission (defer fence waits across calls),
  device-resident encoder activations (full E41-style port incl.
  attention/conv on device), and a Vulkan decoder GEMV lane.

## Entry 131 — Vulkan dual-kernel selection (BK32 wins gate/up; register-blocking rejected)

- Same-session interleaved microbench (3 rotations, medians; harness in
  `benchmarks/prototypes/vulkan_sgemm_test.cpp`):
  - 650x2304x768: tiled16 29.2 ms (79 GF) | tiled32 26.2 ms (88 GF) |
    register-blocked 64-tile 40.4-60.1 ms (38-57 GF) — RB rejected
    (dynamic shared-memory indexing likely spills; occupancy loss).
  - 315x768x2304: tiled16 7.2 ms (156 GF) | tiled32 8.9 ms (126 GF) |
    RB 8.5-12.4 ms (90-164 GF, session-dependent).
  - Auto-selection: BK32 tiled when K<=1024, BK16 tiled otherwise;
    `NANO_VULKAN_KERNEL=tiled|tiled32|rb` overrides.
- Pinned corpus rerun (auto-select build): **5.683 RTFx, 28/28 exact**
  (`benchmarks/runs/native/native-pinned-vulkan2.jsonl`), encoder 81.1%.
  Within session variance of Entry 130's 5.814 — no corpus-level claim
  from the BK32 switch alone; microbench shapes favor it at K=768.
  No CrispASR rerun this round (recorded ~25.68 baseline stands).
- Next: device-resident encoder activations (E41 port: norm/attention/
  conv shaders, one upload per chunk), async submission across calls,
  Vulkan decoder GEMV lane. Parity target remains the recorded
  CrispASR Vulkan tier (~25.68) en route to the CUDA tier (112.35).

## Entry 132 — Vulkan device-resident FFN (E13-style): corpus 8.774 RTFx

- `vulkan_feed_forward` (nano.hpp/encoder.cpp dispatch mirrors the CUDA
  branch): rms_norm shader -> gate/up tiled GEMMs (transposed device-local
  cache) -> fused bias+SiLU*mul shader -> down GEMM, recorded as ONE
  command-buffer submission with pipeline barriers; persistent activation
  buffers/descriptor sets/fence; one upload + one download per FFN
  (was three GEMM round-trips). Down bias applied host-side post-download.
- New shaders: `rms_norm.comp` (256-thread workgroup per row, shared-tree
  reduction), `bias_silu_mul.comp` (clamped exp, fused epilogue).
- el clip steady-state (resident JSONL, same session): encoder Vulkan
  1.80 s vs CPU 1.64 s (1.10x; Entry 129 session was 4.93 vs 3.71).
  Transcript identical/exact.
- Pinned corpus rerun (auto-select kernels): **8.774 RTFx, 28/28 exact**
  (`benchmarks/runs/native/native-pinned-vulkan3.jsonl`); encoder share
  81.1% -> 66.9%, decoder 31.0%. vs Entry 131's 5.683: +54% aggregate.
  Still behind recorded CrispASR Vulkan ~25.68 (2.9x; no rerun per user
  instruction) and CUDA 112.35 (12.8x).
- Next: full device-resident encoder (E41 port: attention + convolution
  shaders, state resident across all 24 blocks — removes remaining
  per-module upload/download and CPU attention/conv work), then a
  Vulkan decoder GEMV lane. Parity target unchanged.

## Entry 133 — Vulkan device-resident convolution module

- `vulkan_convolution`: rms_norm -> pointwise1 GEMM -> fused
  bias+sigmoid-GLU shader -> depthwise+BN+SiLU shader (folded bias,
  tap-major weights uploaded per call) -> pointwise2 GEMM, one
  submission per module with pipeline barriers; persistent buffers
  and descriptor sets (norm/sigmoid/depthwise/GEMM layouts).
- Bug found+fixed during bring-up: descriptor-layout binding array
  sized [5] but depthwise needs 6 bindings -> stack corruption/OOM
  on first run; fixed to [8], exact thereafter.
- el steady-state (resident JSONL): encoder Vulkan 1.82 s vs CPU
  1.57 s same session (1.16x), transcript identical/exact.
- Pinned corpus (auto-select kernels): **9.086 RTFx, 28/28 exact**
  (`benchmarks/runs/native/native-pinned-vulkan4.jsonl`); encoder
  68.0%, decoder 29.9%. vs Entry 132's 8.774: +3.6% (within session
  variance; no CrispASR rerun per user instruction — recorded
  ~25.68 baseline stands).
- Next: device-resident attention (norm/QKV/qk-norm+RoPE/scores/
  softmax/AV/out in one submission — removes CPU flash-attention
  cblas work), then decoder GEMV lane, then full resident encoder
  state across all 24 blocks (E41 completion).

## Entry 134 — Vulkan int8 decoder GEMV lane; corpus 9.833 RTFx

- `gemv_i8.comp`: one 256-thread workgroup per output row, packed
  uint32 weights unpacked on the fly, group-64 scales (MSE-searched at
  cache fill, mirroring CPU Q8), bias binding. Host cache (`GemvWeight`
  per Tensor*) stores int8 weights + scales in device-local memory.
  Routed from `vulkan_linear` for rows==1, K>=1024, K%64==0 (decoder
  projections + lm_head); everything else keeps existing paths.
- el steady-state (resident JSONL, same session): encoder Vulkan
  1.42 s vs CPU 1.66 s (**Vulkan now ahead**), decoder 1.21 s vs
  1.22 s (tied — per-call sync/upload overhead offsets GEMV compute
  at these sizes), transcripts identical/exact.
- Pinned corpus: **9.833 RTFx, 28/28 exact**
  (`benchmarks/runs/native/native-pinned-vulkan6.jsonl`); encoder
  66.6%, decoder 32.6%. vs Entry 133's 9.086 in a different session:
  within variance; the durable signal is the same-session el ratio.
  No CrispASR rerun (user instruction; recorded ~25.68 stands).
- Next: full resident encoder state (E41 completion — one upload per
  chunk instead of per-module round-trips), async submission across
  calls, bias-fused GEMM epilogues, subgroup reductions where they win.

## Entry 135 — Agent proposals consolidated; device-local scratch rejected at gate

- Parallel proposal agents A (GEMM), B (residency), C (decoder/method)
  delivered `docs/vulkan-opt/agent-{a,b,c}-*.md`; consolidated queue in
  `docs/vulkan-optimization-queue.md`. Top items: warp-tile SGEMM v2
  with static indexing (A1), fused gate+up (A3), warp-per-row subgroup
  GEMV (C-D1), norm-folded GEMV (C-D2), merged dispatches (C-D3),
  fused decode attention (C-D4), full resident encoder (B-P1).
- P2 experiment (device-local activation buffers + staging copies in
  `vulkan_linear`, env `NANO_VULKAN_DEVLOCAL_ACT=1`): interleaved
  microbench vs host-visible activations was mixed/within variance
  (gate 650: 36.5-37.3 ms devlocal vs 31.3-33.0 ms host; down 315:
  rb kernel 6.4 ms devlocal vs 10.0 ms host, tiled opposite) — does
  not clear the >=1.5x gate. **Default stays host-visible activations**;
  device-local path kept opt-in. Correctness unchanged (exact all shapes).
- el steady encoder after flip-back: 1.48 s, transcript exact.
  No corpus run this round (iteration guardrail).

## Entry 136 — Fused gate+up GEMM (A3): corpus 10.506 RTFx

- `gate_up_silu.comp`: BK32 tiled kernel computing gate and up
  accumulators from one A-tile load (two transposed weight tiles in
  shared memory), bias+SiLU*mul epilogue in-register (clamp +/-87
  matching the scalar path). Replaces two GEMM dispatches + barrier +
  elementwise SiLU dispatch in both FFN paths with one dispatch;
  `NANO_VULKAN_FUSED_GATEUP=0` restores the unfused path for A/B.
- el steady-state A/B both orderings (same binary, resident JSONL):
  encoder fused 1.319/1.348 s vs unfused 1.473/1.500 s (~10% encoder
  win), transcripts identical/exact.
- Pinned corpus: **10.506 RTFx, 28/28 exact**
  (`benchmarks/runs/native/native-pinned-vulkan7.jsonl`); encoder
  62.2%, decoder 35.8%. vs Entry 134's 9.833 (+6.8%, cross-session).
  No CrispASR rerun (user instruction stands; recorded ~25.68).
- Next in queue: warp-tile SGEMM v2 with static indexing (A1),
  warp-per-row subgroup GEMV (C-D1), merged GEMV dispatches (C-D3),
  full resident encoder state (B-P1 completion).

## Entry 137 — Warp-tile SGEMM v2 (A1) measured slower; tiled kernels remain best

- Implemented `sgemm_wtile.comp`: 128x64 block tiles, BK=16,
  256 threads (8 warps over 32x32 warp tiles), 4x4 thread tiles with
  compile-time-unrolled indices (no dynamic shared-buffer selection),
  float4 global->shared loads, single-buffered tiles. Selectable via
  `NANO_VULKAN_KERNEL=wtile`; auto default unchanged (BK32/BK16 by K).
- Same-session interleaved microbench (3 rotations, medians):
  - 650x2304x768: tiled 30.3 ms (76 GF) | tiled32 40.1 (57) |
    rb-64tile 41.6 (55) | **wtile 47.3 (49)**
  - 315x768x2304: tiled 7.7 (145) | tiled32 6.9 (161) |
    rb 7.9 (141) | **wtile 8.7 (128)**
  Correct on all shapes/types. Two register-blocking generations
  (dynamic-index RB, static-index warp-tile) both lose to the simple
  16x16 tiled kernels on this driver/GPU at these shapes.
- Verdict: **REJECT wtile as default** (kept env-selectable for future
  shape/architecture tests). Auto-selection remains BK32 (K<=1024) /
  BK16 (K>1024). Cross-session OpenBLAS absolutes vary wildly with
  clock/thread state; only same-process interleaved ratios are used.
- Next: full resident encoder state (B-P1): enc_attention and
  enc_convolution resident variants sharing enc_state (snapshots only
  at CTC/boundary + final), then async submission measurements.

## Entry 138 — Fused gate+up in both FFN paths; resident attention/conv committed

- Fused gate+up (BK32 tiles, bias+SiLU epilogue) now used by BOTH the
  standalone and resident-state FFN paths (env
  `NANO_VULKAN_FUSED_GATEUP=0` restores unfused). Descriptor allocation
  hoisted to pre-recording ensure chains; FFN ensure_set binding arrays
  widened [5]->[8] (6-binding gate+up set had overflowed the stack array
  — driver segfault on first fused run, fixed and verified).
- Resident attention/convolution variants (enc_state-sharing, residual
  epilogue on device, snapshots only at CTC/boundary layers) and the
  full resident encoder loop are now committed together with the FFN
  wiring they depend on.
- el steady-state A/B both orderings (same binary): encoder fused
  pooled ~1.49 s vs unfused ~1.65 s (~10% win), transcripts identical.
- Pinned corpus: **9.883 RTFx, 28/28 exact**
  (`benchmarks/runs/native/native-pinned-vulkan8.jsonl`); encoder
  65.2%, decoder 33.7%. Cross-session vs Entry 136's 10.506 is within
  clock variance — same-session A/B above is the fused-gain evidence.
  No CrispASR rerun (user instruction stands; recorded ~25.68).
- Next in queue: warp-per-row subgroup GEMV (C-D1), merged GEMV
  dispatches (C-D3), async submission with deferred harvest points,
  full-resident timestamps modes verification (boundary/ctc/forced).

## Entry 139 — Merged GEMV dispatches (C-D3) neutral; iteration protocol reset

- `vulkan_gemv_multi`: QKV and gate/up projection groups now dispatch
  as one submission with a shared activation upload and one fence wait
  (per-segment descriptor sets over concatenated padded outputs handled
  by slice downloads), replacing 3+2 single GEMV dispatches per token
  step. Warp-per-row subgroup GEMV remains the default kernel.
- el clip steady-state A/B both orderings (same binary, resident
  JSONL): decoder multi 0.965/1.002 s vs single 0.939/1.004 s —
  neutral within noise, transcripts identical/exact. Kept enabled
  (fewer syncs, no measured downside).
- Iteration protocol (user direction): no full-corpus runs until a
  remarkable speed jump is demonstrated; iterate on one long clip
  (el) plus microbenches only. No corpus number claimed for this entry.

## Entry 140 — Tiled32v2 SGEMM (float4 loads, interior fast path): corpus 10.827

- `sgemm_tiled32v2.comp`: BK32 tiled kernel with vec4 global->shared
  loads on an interior fast path (uniform per-workgroup branch) and a
  guarded scalar edge path in the same kernel; shared tiles are native
  vec4 arrays (no reinterpret casts). Selected automatically when
  K<=1024 and K,N are multiples of 4 (vec4 view stride requirement);
  otherwise falls back to BK32/BK16 tiled. Env `tiled32v2` forces it
  where eligible, `tiled32`/`tiled` remain fallbacks.
- Bug caught by expanded microbench shapes: vec4-view indexing assumed
  K,N multiples of 4 — scores/AV shapes (N or K = 322) produced wrong
  results until mult4 gating was added; all 9 test shapes now exact.
- Interleaved microbench (same-session medians): gate/up 650x2304x768
  t32v2 78 GF vs tiled 69 / tiled32 69; down 315x768x2304 t32v2
  136 GF vs tiled 100-145 range across kernels/sessions; pw1 shape
  322x1536x768 t32v2 71 GF best. RB and warp-tile remain slower.
- Pinned corpus: **10.827 RTFx, 28/28 exact**
  (`benchmarks/runs/native/native-pinned-vulkan10.jsonl`); encoder
  71.3%, decoder 27.3%. Cross-session vs Entry 138's 9.883 — within
  clock variance; same-session microbench is the v2-gain evidence.
  No CrispASR rerun (user instruction stands; recorded ~25.68).
- Next in queue: async submission with deferred harvest where host
  consumers allow, norm-folded GEMV (C-D2), fused decode attention
  (C-D4), timestamps-mode verification of the resident path.

## Entry 141 — Norm-folded GEMV (C-D2): exactness preserved, speed neutral

- `gemv_fold.comp`: warp-per-row GEMV with in-kernel RMS scale
  (subgroupAdd over x^2, eps via push-constant bits); weights quantized
  from norm-folded FP32 rows (MSE scale search on folded values) into a
  separate device-local cache keyed by weight tensor. lm_head stays on
  the plain GEMV path (E42 lesson).
- Decoder wiring: self QKV and FFN gate/up groups (merged) and cross-Q
  try the folded path first (`NANO_VULKAN_GEMV_FOLD=0` disables), with
  plain merged GEMV and host-norm fallbacks unchanged.
- el steady-state A/B both orderings: decoder folded 0.948/0.948 s vs
  unfolder 0.935/0.900 s — neutral within noise (host norm passes over
  1024-vectors are cheap), transcripts identical.
- Pinned corpus (fold on): **10.580 RTFx, 28/28 exact**
  (`benchmarks/runs/native/native-pinned-vulkan11.jsonl`). Folded
  quantization passes the full exactness gate on this corpus.
- Next in queue: fused decode attention + device KV residency (C-D4),
  async submission where consumers allow, full-resident timestamps
  modes verification (boundary/ctc/forced on the Vulkan lane).

## Entry 142 — Fused decode attention v1 exact but slower; opt-in only

- `decode_attn.comp`: one 256-thread workgroup per attention call
  (warp per head, subgroupMax/subgroupAdd online reductions, scores
  scratch in global memory). Device KV residency: cross K/V uploaded
  once per decode (`vulkan_cross_upload` from the Decoder ctor),
  self K/V appended per token (`vulkan_kv_append`, grow-copy fix).
  Isolated kernel test (`benchmarks/prototypes/vulkan_decattn_test.cpp`)
  exact vs CPU reference (maxerr ~5e-8, cross len=322 and self len=40).
  Bug found in bring-up: AV phase looped only strided keys per lane
  (each lane owns output dims, must loop ALL keys) — fixed.
- el steady-state A/B both orderings (same binary): decoder with
  fused attention 1.32/1.42 s vs CPU attention 0.93/0.87 s —
  **~45% slower** (single-workgroup latency-bound + per-call sync).
  Verdict: **REJECT as default**; now opt-in via
  `NANO_VULKAN_DECODE_ATTN=1`. CPU attention path unchanged.
- Proper form queued: split-K decode attention (multiple workgroups
  per head over key blocks + (m,l,O) reduction pass, GGML
  flash-attn-split-k pattern), then re-gate. No corpus run this round
  (single-long-clip iteration protocol).

## Entry 143 — Parallel CPU Q8 cache fill: first-use win, warm gain unproven

- Theory: a cache miss runs a serial five-scale search per group over
  millions of decoder weights. Static row partitioning can preserve each
  group's exact arithmetic and publish only after the OpenMP barrier.
- Tested a serially built control at `c55032d` and one six-line change,
  one process at a time. Same 25.68 s pinned English clip, CPU six threads,
  verbatim + boundary timestamps, one first and three warm requests per arm.
- **KEEP for first use:** first decoder 2.128 → 0.788 s; first wall including
  load 4.327 → 3.541 s. All eight outputs matched the pinned transcript and
  had identical 41-word chunks. **No warm-speed claim:** the cache-hit path
  is unchanged; warm samples overlap and package readings peaked at 100 °C.
  The initial unpaced control was excluded. No full corpus or GPU work.
- [Theory, exact diff, evidence, thermal limits and reproduction](docs/cpu-weight-packing.md).

## Entry 144 — Nano grouped QKV and gate/up: fixture passed, default off

- CPU-only candidate targets the exact bias-free 1024→[1024,512,512]
  and 1024→[3072,3072] sites. Structural count 37→25 activation packs /
  matvec regions per eligible token, not a timing or throughput result.
- First fixture exposed FP contraction; kernel-local no-FMA matched all
  49,152 synthetic outputs and the scalar subset. Two full CPU control
  attempts stopped on 100 °C samples before replies. No A/B throughput
  claim. Separate audio draft quarantined. Max review findings addressed.
- [Implementation, prior trials, raw logs, tests and restart gates](docs/cpu-grouped-q8.md).

## Entry 145 — CUDA boundary patches: verified opt-in

- GPU expansion in the existing FP32 workspace removes 47,333,376 bytes
  of H2D payload per 25.68 s clip. Separate double-path check: 3,287,040
  exact post-bias floats. AB/BA warm median 94.33 → 100.05 RTFx; text and
  all 41 timestamps equal in every reply. Stock timed-selector screen
  supports the direction. No unpaced Vulkan comparison or corpus claim.
- [Controls, raw evidence, thermals and re-profile](docs/gpu-screen-145.md).

## Entry 146 — CUDA resident boundary chain: verified opt-in

- Re-profile isolated ~19 ms in host GELU. Kept four hidden activations
  resident through bias, checked erf and pointwise projection, avoiding
  21,037,056 bytes of intermediate copies per request beyond Entry 145.
- Both switches off vs both on, same binary/clip, AB/BA: warm median
  94.48 → 109.99 RTFx (+16.42%); boundary alignment 60.545 → 22.584 ms.
  Exact transcript and 41 words/times in all 12 replies. Diagnostic
  compared 5,259,264 GELU/PW values bitwise; no chain fallback. No
  global floating-point guarantee, sustained, corpus or cold-speed claim.
- [Implementation, evidence, review, limits and restart](docs/cuda-boundary-146.md).
  Recheck offline: `python3 -B benchmarks/check_cuda_boundary.py`.

## Entry 147 — Correct CUDA cross-value upload

- Host-owned decoder cross-V used an incorrect device-to-device copy
  kind. Switched only that copy to host-to-device. Rebuilt the CUDA
  object and relinked, verified the active 65-token continuation trace
  and all boundary diagnostics, then repeated a single A→B screen.
- Corrected binary warm 94.735 → 109.023× with both timing changes;
  text and all 41 words identical. Separate from Entry 146 results.
- [Provenance, evidence and next gated experiment](docs/cuda-cross-v-147.md).

## Entry 148 — Interleave CUDA encoder and boundary normalization

- Same corrected CUDA object, same pinned clip, AB/BA: warm 231.888 →
  225.692 ms (110.743 → 113.783×, +2.74% throughput). All 16 timed
  and diagnostic replies were exact; five FP32 matrices matched bytewise.
- Default off; no kernel timeline or sustained throughput claim.
  [Implementation and raw evidence](docs/cuda-boundary-overlap-148.md).

## Entry 149 — Direct CUDA decoder K/V cache writes

- One kernel writes both cache rows, including exact K norm and rotary
  arithmetic, replacing two per-layer device-copy submissions per step.
- 4,096 FP32 values matched bytewise across first-step cache rows, with
  exact transcript and 41 timestamps in all 13 replies. Three candidate
  warm requests throttled, so no throughput gain is established.
- [Build, parity and benchmark evidence](docs/cuda-decoder-cache-write-149.md).

## Pending integration steps

- Corpus benchmark lane for the native runtime (single timed lane,
  serialized after the lanes above settle).
- Ledger schema extension proposal (hypothesis, verdict, dispatch proof).
- Final verification pass and final report per `task_plan.md` Phase 6.

## Entry 150 · Packed CUDA Q8_0 engine for Cohere Nano

- Added the opt-in `--cuda-q8` engine for the GTX 1650 Ti. All 335 source Q8 matrices share a 447.58 MiB device allocation. The pack check matched every code and FP16 scale bit.
- Fused encoder projections, 96-channel Q/K rotation and nine-tap convolution. Added a resident decoder with a shared bridge, direct cache writes, fixed arena and graphs keyed by attention chunk counts.
- The pinned English transcript and all 41 boundary records matched. Graph and eager execution agreed through the synthetic 512-position stress. The prior runtime retains its existing throughput records. No new throughput verdict.
- [Design, iterations, controls and reproduction](docs/cuda-q8-150.md) and [correctness evidence](benchmarks/runs/native/cuda-q8-150.json).

## Entry 151 · Single-pass Q8 throughput and exactness screen

The new [candidate-only runner](benchmarks/screen_cuda_q8.py) reuses the pack, optionally rebuilds changed objects, starts one resident process, and checks every timed response against the saved text and all 41 boundary records. It logs request wall time, stages, clocks, temperature, throttle counts and dispatch in [one JSONL record per candidate](benchmarks/runs/native/cuda-q8-151.jsonl). Use `python3 -B benchmarks/screen_cuda_q8.py LABEL --build --warm 6` from the checkout root. Run separate stress checks when the changed logic crosses a shape or state boundary.

| Packed Q8 candidate | Warm requests | Median wall | RTFx | Median decoder | Exact replies including startup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Entry 150 | 4 | 132.150 ms | 194.32× | 51.93 ms | 5/5 |
| Final-layer prompt K/V only | 6 | 127.944 ms | 200.71× | 51.46 ms | 7/7 |

On each forced prompt step the last layer now saves only K/V. Its query, attention, output projections and FFN have no downstream consumer. The final prompt token and generated tokens still compute every layer. The final build also passed the eager/graph 512-position and changed-length stress test. No warm package throttle increments were observed. All warm observations were retained, including the first warm outliers. The final range was 126.16–167.27 ms. Encoder variation accounted for much of the median difference, so the isolated throughput effect of prompt pruning remains uncertain.

Both screens used the pinned 25.68-second English clip, verbatim mode, full boundary timing, one host thread and the same packed Q8 source. The archived Entry 148 figure of 225.692 ms used another weight path. No legacy binary was run. The 1.76× ratio to that result is historical context, with no matched speedup or corpus claim.
