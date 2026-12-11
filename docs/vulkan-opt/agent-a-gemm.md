# Agent A — Vulkan SGEMM/GEMV kernel proposals

Scope: the GEMM/GEMV kernels themselves (`native/nano/shaders/sgemm*.comp`,
`gemv_i8.comp`, and their dispatch in `native/nano/vulkan_gemm.cpp`).
Read-only analysis; nothing here was built or benchmarked. All gains are
estimates to be proven/rejected by the microbench gates below (no corpus
runs during iteration, per `docs/vulkan-optimization-queue.md`).

## 0. Baseline facts this file builds on

Device/code facts read from the tree:

- Current kernels (`vulkan_gemm.cpp:51-53,633-644,798-811,1006-1019,1227-1240`):
  `sgemm_tiled.comp` (16×16 tile, BK=16, 1 output/thread, 256 thr/WG),
  `sgemm_tiled32.comp` (16×16, BK=32, 1 output/thread), `sgemm.comp`
  (register-blocked 64×64, 4×4/thread, double-buffered — rejected E131).
  Auto-select: BK32 when K≤1024, BK16 otherwise; env `NANO_VULKAN_KERNEL`.
  The selection logic is duplicated at **four** dispatch sites — any new
  kernel must touch all four or (preferred) first factor them into one
  helper. Weights use the E36-style transposed device-local cache
  `w[k*N+n]` (`vulkan_gemm.cpp:565-576`); that part is already ported.
- Microbench (`benchmarks/prototypes/vulkan_sgemm_test.cpp`, E131):
  gate/up 650×2304×768: tiled32 26.2 ms / **88 GFLOPS**; down
  315×768×2304: tiled16 7.2 ms / **156 GFLOPS**. Queue records sustained
  library peak ≈1900 GFLOPS, so the SGEMM mainloop runs at ~5–8% of peak.
- Why 1-output/thread is capped (instruction accounting, tiled32):
  per BK=32 step each thread issues 32 shared loads of A + 32 of B for
  32 FMAs, plus 2 barriers per step. That is **2 LDS instructions per FMA**
  through the LSU/shared pipe. A 4×4 thread tile needs 8 shared loads per
  16 FMAs (0.5 LDS/FMA, 4× fewer); an 8×4 tile needs 12 per 32 FMAs
  (0.375/FMA). This LDS:FMA ratio, not DRAM bandwidth, is the mainloop
  ceiling at these shapes (ideal traffic for gate/up: A 2.0 MB + W 7.1 MB
  per call vs 26 ms runtime — DRAM would need <4 ms).
- Why the E131 register-blocked kernel lost (hypothesis, from reading
  `sgemm.comp`): `acc[i][j]` and `As[cur][...]`/`Wt[cur][...]` are indexed
  by the runtime variable `cur` (lines 7–8,35–41). Dynamically-indexed
  register arrays cannot be promoted to registers by glslang/NV drivers —
  they spill to local memory, and the "prefetch" `load_tile(cur^1, …)`
  (line 37) is issued *before* the compute block and its shared stores
  stall warp issue on the global-load scoreboard. E131 blamed "dynamic
  shared-memory indexing likely spills; occupancy loss" — consistent.
  A1 below is the same idea with the indexing made compile-time-static.
- Shapes that matter (from the four dispatch sites in `vulkan_gemm.cpp`):
  FFN gate/up `[M,768]×[768,2304]` (×2), FFN down `[M,2304]×[2304,768]`,
  conv pw1 `[M,768]×[768,1536]`, conv pw2 `[M,1536]×[1536,768]`,
  attn QKV/out `[M,768]×[768,768]` (×4), attn scores/head `[M,96]×[M,M]`
  (×8 dispatches), attn AV/head `[M,M]×[M,96]` (×8). M = frame count:
  ~650 long clips, ~315 mid, ~125/37 short clips.
- Decoder GEMV today: `gemv_i8.comp` = one 256-thread workgroup per row
  with an 8-barrier shared reduction (pre-E40 design). CUDA E40 measured
  warp-per-row ×0.78 vs block-per-row at lm_head — directly analogous.
  Routing threshold: `rows==1 && K>=1024 && K%64==0` (`vulkan_gemm.cpp:561`),
  so K=768 projections (QKV/out/gate/up) still take the CPU Q8 path.
- No device features are enabled today: `apiVersion = VK_API_VERSION_1_0`
  (`vulkan_gemm.cpp:224`), no subgroup/fp16 feature probing. Any
  subgroup/fp16 proposal below must budget capability probing + a
  fallback to the current kernel.
- No coopmat/tensor-core path is proposed: TU117 (GTX 1650 Ti) has no
  tensor cores, and CUDA E30 already measured FP16 GemmEx 3.3–4.2×
  *slower* there. GGML's `COOPMAT` branch of `mul_mm.comp` is therefore
  out; its non-coopmat warp-tile branch is the model (see Sources).

Microbench protocol used by all gates below (extends the existing harness,
no corpus): shapes from the table above at M ∈ {37,125,315,650};
`NANO_VULKAN_KERNEL` env modes added per proposal; 3 warm-up reps excluded;
timing blocks interleaved forward **and reverse** order (E49 lesson:
sequential-at-cold-clocks selection biased ±30%), median of ≥3 blocks per
ordering, pooled median reported; correctness vs the harness's double
reference (bad-count >1e-3, plus relRMS = RMS(err)/RMS(ref) printed);
report GFLOPS (SGEMM) or GB/s (GEMV). One GPU process at a time.

External patterns cited: GGML `mul_mm.comp` (non-coopmat branch:
`BLOCK_SIZE=64/128`, `BM=BN=64`, `BK=32` for F32/F16, `WM=WN=32`,
`WMITER=2`, `TM=4`, `TN=2`, `SHMEM_STRIDE=BK/2+1`, `LOAD_VEC` vec2/vec4
loaders, `k_split`/`stream_k` push constants, workgroup remap
`ir = gl_WorkGroupID.x % blocks_m; ik = … / blocks_m`; host side
`ggml-vulkan.cpp` warp-tile tables `{128,128,128,…}`, `{128,64,64,…}`,
`{32,32,32,…}` selected by problem size) —
https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp ;
Vulkan docs specialization-constants sample (spec constants fold at
pipeline creation, enabling unroll/dead-code elimination; push constants
cannot) — https://docs.vulkan.org/samples/latest/samples/performance/specialization_constants/README.html ;
Vulkan docs optimization notes (register blocking to raise
compute/shared-traffic ratio; `+1` shared stride padding against bank
conflicts — already used as `[16][17]`/`[16][33]` here) —
https://docs.vulkan.org/tutorial/latest/ML_Inference/Debugging_and_Performance/05_optimization_techniques.html

---

## A1. Warp-tile SGEMM v2 — register blocking with compile-time-static indexing

**Mechanism.** New shader `native/nano/shaders/sgemm_wt.comp` (+ regenerated
`sgemm_wt_spv.h`, new `VkPipeline pipeline_wt` in `VkCtx`, env mode `wt`,
selection via the factored helper). Design follows GGML's non-coopmat
`mul_mm` shape, sized for TU117 (subgroup=32, no tensor cores):
1-D workgroup `local_size_x = 128` (4 warps) for the first instance;
block tile BM=64 × BN=64, BK=32; warp grid 2×2 of WM=32 × WN=32 warp
tiles; per-lane thread tile TM=8 × TN=4 (32 accumulators/lane).
Accumulators are a fixed-size array indexed only by loop indices with
constant bounds inside `[[unroll]]` loops (or fully unrolled-by-2 tile
step so the two shared buffers are selected by *literal* 0/1, never a
runtime `cur`). Shared tiles stored as vec2 with stride `BK/2+1`
(padding per GGML `SHMEM_STRIDE`). Global→shared loads are vec2 first
(vec4 behind the A9 `ALIGNED` spec constant, A2). Two further instances
in the same sweep: BK=16 double-buffered, and a 256-thread
BM=128 × BN=64 / BM=64 × BN=128 variant. Start from GGML's `m_warptile`
parameters, not the `l_warptile` (128 acc/lane) — TU117 register file
(256 KB/SM) punishes >64 acc/lane at 128 threads/WG.

**Expected gain.** LDS:FMA drops from 2.0 (tiled32) to 0.375 — the
mainloop stops being LSU-bound. If the kernel reaches even 25–35% of
the ~1900 GFLOPS sustained peak (GGML F32 mul_mm class performance on
comparable discrete GPUs), gate/up goes 88 → 475–665 GFLOPS (2.3 GFLOP
call: 26 ms → 3.5–4.8 ms) and down 156 → ~500 GFLOPS. Realistic queue
expectation after one tuning round: **1.8–3× on gate/up/down at
M≥315**, less at M=125, possibly slower at M=37 (tile quantization:
BN=64/BM=64 vs M=37 wastes a tile row — keep tiled32 auto-selected
there by the shape heuristic). Encoder is 66.6% of corpus time and
GEMM is its bulk, so even 1.8× here is the largest single lever in
this file.

**Exactness risk: none beyond reorder.** Each output is still one
accumulator summing k in ascending order; identical FMA sequence per
output as today (modulo compiler contraction, already present).
Gate: harness bad-count 0, relRMS < 1e-5.

**Cost: medium-high** (2–4 days incl. tuning sweep; hardest part is
shared-memory layout/bank conflicts and the tail handling for
M/N not divisible by 64 — all encoder dims are divisible, generic
`vulkan_linear` shapes are not; keep tiled fallback for ragged shapes).

**Microbench gate.** Shapes {650×2304×768, 315×768×2304, 650×768×1536,
125×2304×768, 125×768×768}; modes `tiled|tiled32|rb|wt` interleaved
fwd+rev, 20 reps (100 at M=125). **Keep if** pooled median ≥1.4×
best-of(tiled16,tiled32) at gate/up **and** ≥1.25× at down, no shape
regresses >10% vs its current auto-selected kernel. If <1.4×, one
parameter iteration (BK16 vs 32, 256-thr variant) is allowed; a second
failure drops it (the E131 verdict then stands as "register blocking
does not pay on this driver/GPU").

## A2. Vectorized float4 global→shared loads in the existing tiled kernels

**Mechanism.** In `sgemm_tiled32.comp` (and symmetrically `sgemm_tiled.comp`):
`vec4` = `float4` loads along K for A (`As` row segments of 4) and along
N for W, guarded by a new push-constant-free compile-time condition —
all production strides (K,N ∈ {768,1536,2304,96}) are multiples of 4, but
the generic path is not, so ship a separate `sgemm_tiled32v.comp` used
only when `K%4==0 && N%4==0` (host check in the selection helper), scalar
kernel stays for ragged shapes. Load mapping changes: A tile 16×32 =
128 vec4s loaded by the first 128 threads (replaces 2 scalar loads × 256
threads); W tile 32×16 = 128 vec4s likewise; components scattered into
`As[r][4j..]` / `Wt[k][4j..]`. Optionally float4 stores of C when
N%4==0 (1-output/thread writes stay scalar in tiled kernels — the store
side is per-thread single elements; skip unless A1's thread tiles make
contiguous TN stores possible).

**Expected gain.** Load *instruction* count per tile drops ~2–4×, but
loads are issue-concentrated in half the warps and still funnel through
the same LSU; expected **1.05–1.25×** on tiled32 at gate/up (K=768) and
down. On the current 1-output/thread kernels this is a minor lever; its
real value is as the load path of A1 (where each thread loads 8–16
elements/tile). Gains of A1+A2 are **not additive** — measure A2 alone
here so the queue can attribute them.

**Exactness risk: none** (same values, same order). **Cost: low**
(half day; one shader + selection check).

**Microbench gate.** {650×2304×768, 315×768×2304}; keep the vec4 variant
for its shape class if ≥1.10× pooled median vs tiled32/tiled16 resp.;
below that, drop standalone A2 and fold vec2 loads into A1 anyway.

## A3. Fused gate+up GEMM sharing the A tile (optional in-register SiLU epilogue)

**Mechanism.** New `sgemm_gateup.comp`: bindings A, W_gate, W_up
(+ optional bias bindings for variant ii), computed with dual
accumulators per thread using the *same* tile/load structure as the
selected base kernel. Variant (i): A shared tile loaded once, both B
tiles loaded; per k-step the thread reads A-fragment once and applies
it to both accumulators — shared A loads halve for the pair
(tiled32: 3 LDS/k instead of 4; WT 8×4: 20 instead of 24). Variant (ii)
adds the `bias_silu_mul.comp:13-16` epilogue in-register (clamp ±87,
`gv/(1+exp(-gv))*uv`) writing only the activation buffer — removes the
standalone SiLU dispatch and the gate+up buffer traffic entirely.
Host side: `vulkan_feed_forward` records one dispatch instead of two
GEMMs + silu (removes 2 barriers and one pipeline bind in the FFN
command buffer); `ff_gate/ff_up` buffers become unused in variant ii.
CUDA precedent: E27 (fused gate+up panel GEMM, KEEP, encoder ratios
0.87–0.96) and E44 (fused bias+SiLU epilogue, KEEP).

**Expected gain.** Pair-level: (i) ≈ up to 1.15–1.3× on the gate+up
pair if LDS-bound (25% fewer shared loads in tiled32 form); (ii) adds
removal of ~18 MB of gate/up write+read traffic per FFN at M=650
(6 MB/tensor) — small in bytes but removes a full dispatch+barrier and
the exp() pass. FFN is 3 of the encoder's GEMMs; expected **encoder
−3…−6%** in tiled32 form. On a future WT kernel (A1) the accumulator
doubles (32→64/lane at TM8×TN4) — variant (ii) may spill there; the
microbench decides per base kernel.

**Exactness risk: low.** Variant (i) is bitwise-identical math (same
k-order per output). Variant (ii) replicates `bias_silu_mul.comp`
exactly including the ±87 clamp (the load-bearing detail — E44 kept
gains by replicating op order); gate: harness/FFN-path comparison vs
current two-kernel output, max abs diff = 0 expected, ≤1e-6 accepted.

**Cost: low on tiled32** (half day — dual-accumulator is a small edit),
**medium on WT kernel** (register-pressure re-tune).

**Microbench gate.** Prototype-level timing (not corpus): time current
`vulkan_feed_forward` vs fused variant at M ∈ {650,315,125} shapes
(interleaved, 20 reps, outputs compared elementwise). Keep variant ii
if ≥1.08× the FFN module time pooled; keep variant i if ii fails but
i ≥1.05× pair time measured via two `vulkan_linear` calls vs one fused
call in a test-only harness entry.

## A4. Workgroup swizzling / raster order for L2 reuse

**Mechanism.** Host-side remap only: dispatch 1-D (`ceil(M/BM)*ceil(N/BN)`
workgroups in x) and compute (tile_m, tile_n) in-shader from
`gl_WorkGroupID.x` with a GROUP_M swizzle (classic grouped ordering:
divide blocks into groups of GROUP_M tile-rows × all tile-cols, column-major
within a group). GROUP_M rides in the currently-unused 4th push-constant
word (`pc.pad` is 0 in every shader today). Two raster variants behind
env: (a) swap dispatch axes only (m-fastest instead of n-fastest — zero
shader math beyond reading WGID.y/x swapped), (b) full group swizzle
with GROUP_M ∈ {4,8,16} swept. GGML does the analogous remap in-shader
(`ir = gl_WorkGroupID.x % blocks_m`, `ik = …/blocks_m`).

**Expected gain.** Current n-fastest raster streams the 7.1 MB gate
weight through ~2 MB L2 once per M-tile row-wave; grouping keeps a
GROUP_M×BN slice of A *and* W hot across concurrent SMs. Literature
typical: 5–15% at shapes where total weight traffic ≫ L2 (gate/up,
down); near-zero when one operand already fits. Cheap enough that
≥5% pooled is worth keeping permanently. Applies unchanged to
whatever kernel wins A1 (remap is in the prologue).

**Exactness risk: none** (per-output math untouched). **Cost: very
low** (1–2 hours; ~15 lines of shader + dispatch-size change at the
four sites — another reason to factor the dispatch helper first).

**Microbench gate.** {650×2304×768, 315×768×2304, 650×768×1536}:
keep best GROUP_M if pooled fwd+rev median ≥1.07× unswizzled at gate
**and** ≥1.03× at down; a <3% pooled effect is noise — drop and do
not re-litigate.

## A5. Specialization-constant tile factory (one shader, many pipelines)

**Mechanism.** Refactor `make_pipeline` (`vulkan_gemm.cpp:199-217`) with
an overload accepting `VkSpecializationInfo`; new WT shader declares
`constant_id`s mirroring GGML's (`BLOCK_SIZE, BM, BN, BK, WM, WN,
WMITER, TM, TN, ALIGNED`) and `layout(local_size_x_id=0)`. Pipelines
cached in a `VkCtx` map keyed by packed parameter tuple, created lazily
on first use for a shape class (pipeline creation is ms-scale; happens
before warm-up exclusion in benchmarks). M/N/K stay push constants
(runtime shapes); tile geometry, loop bounds, shared sizes, and
aligned-load branches become spec constants. This replaces the current
one-file-per-variant pattern (`sgemm`/`sgemm_tiled`/`sgemm_tiled32`)
and makes the A1 sweep a parameter table instead of glslc runs.
(Vulkan docs: spec-constant values are known at pipeline creation, so
the driver can unroll loops and delete dead branches; push constants
cannot — the sample measures +4.4% even on a trivial shader.)

**Expected gain.** Direct: ~0–3% on identical parameters vs the
literal-compiled file (sanity-checkable). Indirect: it is the enabling
infrastructure for sweeping A1/A2/A8 parameters and for the
`HAS_BIAS`/`ALIGNED` kernel variants without shader proliferation.
Without it, each A1 tuning iteration costs a glslc+header regen cycle.

**Exactness risk: none. Cost: medium** (half day: pipeline factory +
cache + first WT shader written against it; risk is mainly
descriptor/pipeline lifetime bugs — keep the cache process-lifetime,
never destroy).

**Microbench gate.** Infrastructure gate: same parameters via spec
constants vs literal shader must agree bitwise and time within ±3%
interleaved; then the deliverable is the sweep table itself
(BM/BN/BK/threads × 5 shapes). If pipeline-cache complexity looks
like >1 day, fall back to 2–3 literal shader variants — A1 does not
strictly depend on A5.

## A6. Warp-per-row int8 GEMV with subgroup-shuffle reduction

**Mechanism.** Replace `gemv_i8.comp`'s 256-thread block-per-row +
8-barrier shared tree: workgroup of 128 threads = 4 warps, **one warp per
output row**; lane strides over packed uint32 words
(`idx = lane; idx < words_per_row; idx += 32`, ~18 words/lane at
K=2304), uint2 loads (two consecutive words = 8 int8) per CUDA E38/E40;
per-group scale applied per word as today; final reduction by subgroup
shuffle (`GL_KHR_shader_subgroup_arithmetic` `subgroupAdd`, 5 shuffles,
zero barriers/shared). Requires: query subgroup size (expect 32 on
TU117; kernel must dispatch with subgroup-multiple WG size and fall
back to current kernel if subgroup arithmetic unavailable — device is
created with no features today, §0). Optionally then re-test lowering
the routing threshold from K≥1024 to K≥256 so K=768 decoder shapes use
the GPU path (separate microbench decision; per-call sync overhead,
E134, may still dominate there).

**Expected gain.** CUDA E40: warp-per-row ×0.78 vs block-per-row at
lm_head, ×0.93–0.94 at down shapes (memory-streaming regime → gains
cap at bandwidth). Vulkan today: block-per-row at K=2304 does 2–3
words/thread then pays an 8-barrier tree — reduction latency is a
larger fraction than on CUDA. Expected kernel-only **1.2–1.5× at
K=2304 (down/lm_head class)**, ~1.1× at K=1024. Decoder is 32.6% of
corpus time but E134 showed decoder tied with CPU due to per-call
upload/sync — this proposal fixes the kernel; end-to-end translation
depends on the async-submission queue item (other lane), so the gate
below is kernel-level.

**Exactness risk: low.** Partial sums are regrouped before scaling →
FP32 addition order differs from current kernel; magnitude ~1e-6
relative against the int8-quantized reference (vs FP32 ref both sit at
relRMS ≈0.005, E38). Transcript-exactness is the real gate (later,
el/ko clips — corpus only at milestone). Note E42's lesson: keep
lm_head *unfolded* semantics unchanged; this proposal does not touch
norm folding.

**Cost: medium** (1 day incl. feature probing/fallback).
**Microbench gate.** New/extended prototype calling the rows==1 path:
shapes (rows,K) ∈ {(768,2304), (2304,768), (768,1024)} — note
(2304,768) only routes today if called directly, so gate it as
"threshold-lowering candidate"; 200 reps (kernel is µs-scale),
interleaved. Keep if ≥1.25× at K=2304 and ≥1.10× at K=1024 pooled,
relRMS vs *current kernel output* < 1e-4. Also record effective GB/s
against the ~190 GB/s TU117 read ceiling to show headroom honestly.

## A7. Register-prefetched double buffering for the tiled kernels

**Mechanism.** Restructure `sgemm_tiled32.comp`'s loop: issue next
tile's global loads into a constant-indexed register array
(prefetch[4] floats/thread for BK32: 2 A + 2 W) *before* the compute
phase reads current shared tile; store registers to the next shared
buffer after the compute barrier. Same barrier count (2/step), but
global latency now overlaps compute instead of serializing after the
barrier. This is the correct form of what `sgemm.comp:37` attempted
(there the loads went straight to shared stores, stalling issue).
If A1 wins, port the pattern there with BK=16 (prefetch registers =
tile elems/threads = 16/thread at 64×64×BK16/128thr — regression risk
via register pressure; measure, don't assume).

**Expected gain.** 1.1–1.4× if the kernel is latency-bound at current
occupancy (256-thr WG, ~2 KB shared → many WGs/SM should already hide
latency; hence the wide range). **Cost: low** (half day on tiled32).

**Microbench gate.** {650×2304×768, 315×768×2304} vs same kernel
without prefetch, interleaved. Keep if ≥1.12× pooled on either shape
with no >5% loss on the other; else drop (occupancy was already
hiding it — a useful negative result that stops A1 from adding
prefetch registers blindly).

## A8. Split-K for low-tile-count shapes (+ barrier-free small-K variant)

**Mechanism.** Variant A (deterministic split-K): when
`ceil(M/BM)*ceil(N/BN) < 64` (≈4 tiles/SM) and K≥256, dispatch z =
split = min(ceil(64/tiles), K/128) (each split ≥128-deep); shader
restricts its k-range to `[z*Ksplit, min(K,(z+1)*Ksplit))` and writes a
partial buffer `[split][M][N]` (new grow-only DevBuf + 4th binding on a
split-specific pipeline layout); a small elementwise reduce kernel sums
splits in fixed order 0..s−1. **No atomics** (float atomicAdd order is
nondeterministic → breaks reproducibility/exactness discipline).
Host heuristic must disable split-K at large M (650) where it only
adds traffic. CUDA precedent: E32 split-K decoder GEMV KEEP.
Variant B (barrier-free, small-K only): for K≤128 shapes (attention
scores/AV, K=96), one warp per (row, 32-wide n-chunk): lane owns n,
loads `W[k*N+n]` coalesced, loads `A[m*K+k]` uniformly (hardware
broadcast, no shuffle/shared/barrier), TN=2–4 strided outputs/lane.
Kill criterion stated upfront: this reloads the B strip per row, so
it only wins if it beats tiled on the scores shapes in spite of
1 FMA/load — probe only if variant A's microbench shows scores-shape
tiling is barrier-dominated.

**Expected gain.** Only where parallelism is starved: short-clip
shapes, e.g. QKV at M=125: 24 tiles (64-tile) → 72 WGs with split=3;
gate at M=37: 36 → 72. Expected **1.3–2× on those specific shapes**,
~0 on long clips (aggregate corpus effect small — short clips carry
little audio time; rank accordingly). Scores variant B expected
≤1.0× honestly; included as a bounded probe.

**Exactness risk: low** (fixed-order partial sum; error vs non-split
~1e-6 rel). **Cost: medium** (1–2 days: partial buffer management in
the resident modules is the fiddly part — keep split-K to the generic
`vulkan_linear` path first, measure, then consider wiring into
`vulkan_attention`'s per-head dispatches).

**Microbench gate.** Shapes {125×768×768, 37×2304×768, 125×2304×768}
must gain ≥1.3× pooled; {650×…} must regress ≤5% (heuristic off →
expect ~0). Scores shapes {650×650×96, 125×125×96} for variant B:
keep only if ≥1.2× vs tiled16, else drop B permanently.

## A9. In-kernel bias epilogue for SGEMM (kernel spec for the queued item)

**Mechanism.** The shared queue already lists "bias-fused GEMM
epilogues"; this is the kernel-side spec. Add optional binding 3
(bias vector, length N) to a GEMM pipeline variant selected by spec
constant `HAS_BIAS` (A5) — or a dummy zero buffer bound always (simpler:
no new descriptor layout, one pipeline, bias load predicated on a
push-constant flag — but a predicated load still costs the instruction;
prefer spec-constant variant). Epilogue: `acc + bias[n]` per output
once, before the C store (for A1 thread tiles, bias loads are
TN-contiguous vec loads, amortized over TM×TN FMAs). Removes the
host loops at `vulkan_gemm.cpp:663-666` (generic), `:849-850` (FFN
down), `:1060-1061` (conv pw2), `:1312-1313` (attn out) — note gate/up
biases are *already* fused via `bias_silu_mul`, so scope is
down/pw2/out/generic only. Do **not** also fuse residual-add here
(CUDA lane measured that neutral-to-negative twice in final-report —
keep epilogues single-purpose).

**Expected gain.** Host loop is M×N scalar adds on the download path
(~0.5M adds at 650×768 ≈ 0.2–0.5 ms vs ~8 ms GEMM) → **1.03–1.08× on
bias-carrying GEMM calls**, near-zero risk. Larger if it lets a future
resident-encoder path skip a D2H→H2D round trip (other agent's lane).

**Exactness risk: none** (same adds, same order — host loop adds bias
after full accumulation; kernel adds to completed acc). **Cost: low**
(half day once A5 or a second pipeline layout exists).

**Microbench gate.** `vulkan_linear` with bias vs without at
{650×768×2304-shaped down, 650×768×768 QKV}: keep if ≥1.05× end-to-end
in-harness (which includes the current host loop in the baseline);
below that it's still worth keeping for the resident path only if the
implementer confirms zero cost in the no-bias spec variant (±2%).

## A10. FP16 weight storage (weights-only, FP32 accumulate) — probe expecting rejection at large M

**Mechanism.** Store the transposed weight cache as float16
(`GL_EXT_shader_16bit_storage` + `float16_t` arithmetic types; feature
probe `shaderFloat16`/`storageBuffer16Bit` — not enabled today, §0):
half the weight bytes (gate 7.1→3.5 MB), global loads convert
half→float, all FMA accumulation stays FP32. Activations stay FP32
(weights-only is the minimal-risk variant). Would need a second
transposed-cache keyed per Tensor* (VRAM: both caches resident during
transition = +50% weight memory — check against 4 GB before enabling).

**Assessment (why this is a probe, not a plan).** (1) Compute: TU117
has no FP16 tensor cores; E30 measured FP16 GemmEx 3.3–4.2× slower on
this GPU class. Storage-only FP16 keeps FP32 FMA throughput, so the
only win is bandwidth — but §0 shows the large-M shapes are not
DRAM-bound (ideal traffic ≈9 MB vs 26 ms at 192 GB/s ≈ 0.05 ms), so
expected large-M gain ≈ 0–5%, possibly negative from conversion
instructions in the load path. (2) Where it could win: small-M /
bandwidth-bound shapes (M≤37 projections, GEMV-class) — but decoder
already has int8 (4× smaller than FP16). (3) Accuracy: FP16 weights
carry ~2^-11 relative error each; accumulated over K=768/2304 expect
relRMS vs FP32 ≈ 2–6e-4 (cf. E46 FP16 KV relRMS 2.3e-4, transcript-
safe there because attention is robust; encoder GEMM errors feed 24
layers). (4) Exactness discipline: relRMS probe is necessary but not
sufficient — E42 showed a fold with good aggregate accuracy flipping
one corpus clip (cmn argmax). Any keeper would need el/ko exactness +
a milestone corpus run, which the iteration rules defer.

**Exactness risk: HIGH. Cost: medium** (feature plumbing + second
cache + conversion in two kernels). **Microbench gate (probe budget:
half day).** Shapes {650×2304×768, 37×2304×768, 125×768×768}:
continue only if ≥1.25× at M=37 **and** relRMS < 1e-3 vs FP32 double
reference at all shapes. On current evidence the expected outcome is
REJECT for encoder GEMM; record the probe numbers and close. (FP16
*activations* are not proposed at all: conversion cost on both
operands + strictly worse accuracy for no additional traffic win.)

### Considered and deferred (not queued)

- **Cooperative-matrix / tensor-core path** (GGML `COOPMAT`): TU117
  lacks tensor cores (E30); `VK_KHR_cooperative_matrix` needs Vulkan
  1.3 + support this device won't expose usefully. Dead end here.
- **Int8 activation×weight SGEMM** (DP4A-style): wins only in the
  weight-streaming GEMV regime (E38); encoder GEMM is compute-bound,
  activation quantization adds a scale pass per tile plus the largest
  accuracy risk of any option. Deferred unless A1 plateaus and a
  per-row-scale prototype shows relRMS < 1e-3 — transcript-exactness
  would still be doubtful.
- **Subgroup-through-shared GEMM** (warp shuffles feeding FMA tiles
  instead of shared): on NVIDIA, shared broadcast is already cheap;
  shuffles help reductions (A6), not the FMA mainloop. No queue item.

---

## Priority ranking (top 3)

1. **A1 — Warp-tile SGEMM v2.** Largest lever by an order of magnitude:
   it removes the diagnosed LDS-bound ceiling (2.0 → 0.375 LDS/FMA) on
   the kernels that dominate encoder time (66.6% of corpus), with a
   proven parameter template (GGML non-coopmat `mul_mm`) and a clear
   explanation of why the E131 attempt failed that is fixable
   (static indexing). Even halving the hoped-for gain (1.5–2× on
   gate/up/down) beats everything else in this file combined.
2. **A6 — Warp-per-row GEMV.** The only decoder-kernel lever here, and
   decoder is 32.6% of corpus time with the kernel currently tied
   (E134) largely on its own inefficiency. Direct CUDA precedent
   (E40 ×0.78) measured on the same GPU class; bounded scope (one
   shader), fast to falsify in the harness.
3. **A3 — Fused gate+up with SiLU epilogue — sequenced first, ranked
   third.** On the *current* tiled32 kernel it is a half-day change
   with a near-certain small win (E27/E44 precedent, bitwise epilogue
   replication), so it should be implemented and banked immediately
   while A1 is being built. It ranks below A1 only because its
   ceiling is ~3–6% of encoder time vs A1's 30–60% of GEMM time; if
   A1 fails its gate, A3 becomes #2 by default and A4 (swizzle,
   near-zero cost, applies to any kernel) takes #3.

Sequencing note: A4 (2 h swizzle probe) and A3-on-tiled32 are
independent quick probes whose results remain valid after A1 lands
(A4's remap ports verbatim; A3 may need re-tuning on the WT kernel).
A5 spec-constant factory should be built *with* A1 rather than before
it, to avoid infrastructure ahead of a proven kernel. A2/A7 gains must
be measured against the then-current base kernel and never stacked
arithmetically with A1 estimates. A8/A9/A10 are opportunistic;
A10 is a budgeted probe with an expected REJECT.
