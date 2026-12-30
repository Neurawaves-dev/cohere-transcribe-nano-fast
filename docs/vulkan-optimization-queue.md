# Vulkan optimization queue (shared planning file)

Status: living queue. Agents append proposals in their own files under
`docs/vulkan-opt/`; the main session consolidates accepted items here and
implements them one at a time.

## Current state (measured)

- Lane: `--device vulkan` in `native/nano/` (C++20 + SPIR-V shaders in
  `native/nano/shaders/`). Encoder: tiled SGEMM (BK16/BK32 auto by K,
  transposed device-local weight cache), device-resident FFN and
  convolution and attention modules (one submission each, persistent
  buffers/descriptor sets/fence).
- Decoder: int8 group-64 GEMV (workgroup/row) for rows==1 K>=1024;
  CPU Q8 fallback otherwise. Norms/attention in decoder still host CPU.
- Corpus (pinned 28, text): 9.833 RTFx, 28/28 exact. Recorded
  baselines: CrispASR Vulkan ~25.68, CUDA lane 112.35, CPU 12.535 bracket.
- el steady-state (resident JSONL): encoder Vulkan 1.42 s vs CPU 1.66 s;
  decoder tied ~1.21 s. Encoder share of corpus time ~67%, decoder ~33%.
- Microbench (`benchmarks/prototypes/vulkan_sgemm_test.cpp`):
  gate/up 650x2304x768 tiled32 88 GFLOPS, down 315x768x2304 tiled16
  156 GFLOPS; register-blocked 64-tile variant was slower (rejected).
- Bottlenecks (known): per-module upload/download round-trips in encoder
  (state not resident across blocks), synchronous fence wait per
  FFN/conv/attention/GEMM call, CPU-side decoder attention/norms,
  GEMM kernel at ~80-160 GFLOPS vs ~1900 GFLOPS sustained library peak.

## Iteration rules (resource guardrails)

- NO full-corpus runs during iteration. Verify with: microbench shapes,
  el/ko resident steady-state medians, and only then a corpus milestone run.
- ONE GPU/benchmark process at a time (4 GB VRAM, RAM pressure / swap-full
  history — no parallel benchmark agents, no background builds while
  another build runs).
- Exactness gate always: transcripts must stay verbatim-exact on test clips.
- CUDA-lane lessons in `docs/final-report.md` (E30-E50) are the reference
  menu: norm folding, fused epilogues, async/pinned staging analogs,
  subgroup reductions, FP16 KV/storage where exactness allows.

## Queue (accepted items get appended here by main session)

- [ ] Full resident encoder state (E41 completion): state resident across
      all 24 blocks; snapshots only at CTC/boundary layers.
- [ ] Async submission across calls (defer fence waits / double-buffered
      activation slots where consumer allows).
- [ ] Bias-fused GEMM epilogues in SGEMM shaders (remove host bias passes).
- [ ] Subgroup-shuffle reductions in rms_norm / softmax_rows.
- [ ] Decoder: norm-folded GEMV (E42 analog) + fused decode attention.

## Consolidated priority (main session, after agent reports A/B/C)

Done since seeding: resident FFN, resident convolution, resident
attention, int8 GEMV lane (Entries 132-134). Device-local activation
scratch measured neutral at the P2 gate (Entry 135) — opt-in only.

Next queue (microbench/stready-state verification only; no corpus
runs until a milestone):
1. Warp-tile SGEMM v2 with static indexing (A1) — largest GEMM lever.
2. Fused gate+up GEMM with bias+SiLU epilogue (A3) in resident FFN.
3. Warp-per-row subgroup i8 GEMV (C-D1) + norm-folded variant (C-D2).
4. Merged QKV/gate-up GEMV dispatches (C-D3).
5. Fused decode attention + device KV residency (C-D4), FP16 cross-KV
   toggle after (C-D5).
6. Full resident encoder state across modules (B-P1 completion:
   enc_attention/enc_convolution resident variants + snapshots).
7. Async submission (B-P4) only with timestamp evidence of bubbles.

## Progress updates (main session)

- C-D1 warp-per-row subgroup GEMV: implemented, exact, tied with
  block-per-row at decoder shapes in interleaved microbench
  (lm_head 14 GB/s both) — kept as default (no shared/barrier cost).
- C-D3 merged GEMV dispatches (QKV + gate/up groups, one submission):
  el decoder steady neutral within noise (multi 0.965/1.002 vs single
  0.939/1.004) — kept enabled (fewer syncs, no downside measured).
- A3 fused gate+up: done (Entry 136/138). A1 warp-tile: measured
  slower, env-only (Entry 137). B-P2 device-local scratch: neutral,
  opt-in (Entry 135).
- Next candidates: full resident encoder state across modules
  (B-P1 completion: enc_attention/enc_convolution sharing enc_state
  already landed in Entries 132-134 era — verify snapshot-only
  transfers), async submission with deferred harvest (only where
  host consumers allow), norm-folded GEMV (C-D2), fused decode
  attention + KV residency (C-D4).
- C-D2 norm-folded GEMV: implemented (Entry 141 in progress.md when committed); el decoder neutral within noise, corpus 28/28 exact with fold on. Kept default on, lm_head excluded.
- C-D4 v1 fused decode attention (warp-per-head, single workgroup):
  exact in isolation (maxerr ~5e-8) but el decoder steady-state
  1.32-1.42 s vs 0.87-0.93 s CPU attention — REJECTED as default
  (opt-in via NANO_VULKAN_DECODE_ATTN=1). Proper form is split-K:
  multiple workgroups per head over key blocks + (m,l,O) reduce pass.

### Next single-clip trial — vector loads in fused gate/up (not run)

- **Hypothesis:** Entry 140's tiled32v2 vec4 fast path improves standalone
  SGEMM, but the resident encoder's fused gate/up uses a separate
  `gate_up_silu.comp` shader with scalar tile loads. Vec4 loads on complete
  interior tiles could reduce bounds checks and load instructions without
  changing the dot-product accumulation, bias, SiLU or multiply order.
- **Trial:** Add an opt-in candidate, leaving the current fused shader as
  the control. Use a workgroup-uniform interior/alignment/stride guard,
  with the original scalar path for tails and incompatible inputs. Check
  both fused dispatch sites in `native/nano/vulkan_gemm.cpp`. Cover
  representative production M=315/322/650, K=768, N=2304 and an
  unaligned-stride or edge case in the targeted kernel correctness check.
  Turning fused gate/up off is not the control: that unfuses the operation.
- **Gate:** Once thermal headroom permits, run one GPU process at a time
  and alternate control/candidate on the same single long clip, using
  the GTX 1650 Ti explicitly. Log backend confirmation, temperature,
  encoder and total wall times, and exact transcript plus word-timestamp
  parity. Keep the candidate opt-in unless a meaningful gain clears
  measurement noise and parity passes. No corpus run for this iteration.
- **Baseline caveat:** Do not use the untracked Vulkan9 run for a speed
  comparison: its result file marks only 3/84 measured samples as exact.
  Cause is not established. Do not change or delete that file.
- **Current status:** Plan only. CPU testing briefly hit the laptop's
  thermal limit; no Vulkan compile, kernel run, or throughput test was
  performed in this pass. Leave split-K decode attention and fence-wait
  changes for later, evidence-led trials.
