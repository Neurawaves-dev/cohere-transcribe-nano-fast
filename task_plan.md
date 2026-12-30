# Nano Optimization — Session Plan

**Goal:** Fastest practical local Cohere Transcribe 2 Nano runtime on the
target laptop (i7-10750H AVX2, GTX 1650 Ti), standalone CPU-first, with
word-level timestamping preserved. Full authority text: `SESSION_GOAL.md`
(copy of `docs/optimization-goal-prompt.md`).

**Architecture:** Existing assets stay as baselines (official Transformers
reference, independent torch reference, CrispASR Q8_0 CPU/Vulkan). The
custom lane is `native/nano/` (C++20, direct Safetensors load, OpenBLAS
linears, optional CUDA linear backend). Optimization proceeds
profile-first: record native parity and corpus performance, profile hot
stages, then run single-hypothesis A/B experiments through the ledger.

**Tech stack:** C++20/CMake/Ninja, OpenBLAS, FFTW, sndfile/samplerate,
ICU, optional CUDA 13.4 (`sm_75`), Python benchmark harnesses under
`benchmarks/`, CrispASR 0.8.57+vulkan as baseline runtime.

## Phase 1 — Evidence freeze and checkpoint

- [x] Copy goal file to `SESSION_GOAL.md`
- [x] Branch `session-goal`; checkpoint commit of prior uncommitted work
- [x] Verify native build from configured tree
- [x] Smoke-verify native text/CTC/boundary/forced modes on pinned fixture
- [x] Native parity PASS on pinned French fixture (all dumped stages)
- [x] CUDA experimental backend builds; correctness smoke exact-match with GPU dispatch evidence

## Phase 2 — Record native parity and corpus performance

**Files:**
- Run: `benchmarks/native_parity.py` (stage-dump comparison vs torch reference)
- Run: `benchmarks/native_benchmark.py` (resident-process corpus runs)
- Record: `benchmarks/runs/` (new run directory), `benchmarks/run-ledger.csv`

**Steps:**
1. Run parity check on the pinned French fixture; record stage metrics or failure evidence.
2. Run native text-only corpus benchmark on the pinned 28-clip set at 6 threads, warm-up excluded from summaries, identical requests to the CrispASR pinned runs. (Done: `benchmarks/runs/native/native-pinned-cpu.jsonl`, all clips exact, aggregate RTFx 2.109.)
3. Extend ledger rows for native runs; propose schema additions (hypothesis, verdict, dispatch proof) without breaking existing rows.
4. Gate: native transcript agreement reported per clip; no speed claim without quality result alongside.

## Phase 3 — Profile and roofline

**Files:**
- Create: `docs/profile-analysis.md`
- Input: `native/nano/encoder.cpp`, `decoder.cpp`, `alignment.cpp`, `audio.cpp`, existing run records

**Steps:**
1. Per-stage share from native JSON stage timings across representative clips (short/long, multiple languages).
2. Per-operation inventory: shapes, dtypes, byte traffic estimates for encoder blocks, decoder steps, alignment heads.
3. Ranked hypothesis list tied to measured shares (expected end-to-end gain, risk, cost).

## Phase 4 — CPU optimization search

**Files:**
- Modify only per-hypothesis: `native/nano/*.cpp`, `native/nano/CMakeLists.txt`
- Record: `benchmarks/run-ledger.csv`, `docs/profile-analysis.md` updates

**Steps:**
1. Thread sweep for native runtime (1, 2, 4, 6, 12) on identical requests.
2. Single-hypothesis experiments in ranked order (candidates: decoder projection path, encoder convolution path, allocation/copy elimination, fused epilogues). One change per experiment; alternating control/variant runs; retain every sample.
3. Keep/revert verdict per experiment in the ledger; quality gate (exact-match rate, WER/CER) must pass for any kept change.
4. Stop at plateau per goal-prompt rule: repeated within-noise variants plus profiler confirmation.

## Phase 5 — GPU lanes

**Files:**
- Trial build: `build/nano-cuda/` (from `native/nano/cuda.cmake`, `NANO_CUDA=ON`)
- Record: run directory + ledger rows, CPU and GPU tables kept separate

**Steps:**
1. Compile CUDA variant; smoke-verity correctness (`--device cuda`), no timing claim from smoke.
2. Measure CUDA lane on pinned subset only if smoke parity passes. (Done: interleaved A/B vs CPU control, ratios 0.602–0.771, all exact; encoder stage is the next GPU target.)
3. Vulkan: no native implementation planned this session; CrispASR Vulkan baseline table stands as the GPU comparator.

## Phase 6 — Documentation reconciliation, freeze, report

**Files:**
- Modify: `README.md`, `docs/optimization-preflight.md`, `docs/architecture.md` (stale status claims)
- Create: `docs/final-report.md`

**Steps:**
1. Reconcile status text with recorded evidence (native runtime existence, pinned-corpus baselines, mode coverage). (Done in docs lane; see `docs/final-report.md`.)
2. Final verification: clean configure+build, parity command, corpus commands, all from documented instructions. (Done: clean CPU/CUDA builds, parity PASS, A/B ratios 0.879/0.988.)
3. Final report: best measured configurations per lane, quality results, footprint, remaining bottleneck, rejected paths, limitations. (Done: `docs/final-report.md`.)
4. Commit in logical units per phase.

## Session outcome (plateau)

Reached the goal prompt's plateau condition: after the last kept
improvement (E19 int8xint8 decoder matvec; E13/E14/E16 GPU residency),
three-plus distinct high-value hypotheses were tested and rejected on
evidence (E3 codegen, E4 fast-math, E8 vector norms, E10 pointer
pre-resolution, E12 fused projections, E17/E20/E21/E22 device decoder
variants, E18 batched attention, six quantized large-M GEMM prototype
generations, pre-transposed/batched GEMM layouts, SMT threads). Final
verified state: fresh default builds from the current tree pass
parity, all timing modes smoke-verified, corpus records CPU 8.426 /
CUDA 34.510 RTFx with 28/28 exact. Remaining gaps require longer-horizon
programs (packed quantized GEMM kernel program; bit-identical
device/host decoder arithmetic) documented in `docs/final-report.md`.

## Addendum — E23/E24 continuations

- E23 device-resident decoder session kept (cross-Q RoPE wiring fix);
  CUDA corpus 40.563, 28/28 exact.
- E24 panel-packed 8x8 float-accumulator GEMM kept for CPU linears
  (M<=256 any K; E24b extends to M<=512 for K<=1024); CPU corpus
  11.355, 28/28 exact; strict FP32 parity gate deviation recorded in
  `docs/final-report.md` Limitations. Phase 4 step 3 gate satisfied
  via corpus/mode exactness (see progress Entries 42-43).

- E28 flash-style encoder attention kept; E26 parallel matvec
  and E27 fused gate+up already recorded above. Final decision
  (user-accepted): re-gated panel parity deviation accepted as
  final state at ~1.04x combined vs CrispASR CPU (Entry 71).

## Execution rules

- Subagents own disjoint files; benchmark measurements are serialized
  (no competing timed runs on the same CPU/GPU).
- Every claimed result cites the run record that proves it.
- No speed claim without the accompanying quality result.
- Deviations from worktree isolation: single shared tree on branch
  `session-goal` because models and build caches are gitignored assets
  of this checkout; integration is by the main agent after each lane.

## Current addendum — CUDA SASS optimization (Turing sm_75)

**Goal:** optimize the native CUDA lane through SASS-level schedule and
instruction edits on the GTX 1650 Ti, with exact transcript and all word
timestamps preserved on the target fixture before corpus checks.

**Plan document:** `docs/cuda-sass-plan.md`.

- [x] Lift the CUDA Explorer `sm_75` schedule-edit suspension consistently
  across Rust, FFI, Python and `sass_rs`; leave the fail-closed map/hook for
  future architectures.
- [x] Rebuild scheduling/patching tools and verify Python scheduling on a
  real `sm_75` cubin (`attn_fused2_kernel<2>`, 1,288 instructions).
- [ ] Clean stale suspension messages/docs and run affected tool tests.
- [ ] Use the available quantized Q8_0 checkpoint for the runtime model
  input after the full BF16 checkpoint is no longer present locally.
- [ ] Record a working baseline request from the native CUDA binary on the
  pinned English fixture.
- [ ] Validate one real same-size `sm_75` schedule patch end-to-end on the
  GTX 1650 Ti, checking exact text and all 41 word/timestamp records.
- [ ] Iterate SASS edits on hot `cuda.cu` kernels, keeping only exact and
  measured improvements; update ledger/docs and commit each kept variant.
