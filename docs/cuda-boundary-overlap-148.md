# Entry 148 design check: overlap exact host normalization with CUDA

**Disposition: implemented, benchmarked and retained opt-in.** The original
December 13 design and acceptance rationale is below, followed by the
December 14 runtime evidence. No CUDA kernel compilation was needed.

## A legal scheduling cut

- `encode_pcm_device` obtains host mel before `run_resident_blocks`
  (`encoder.cpp`); the loop copies host CTC state at layer 8 and
  boundary state at zero-based layer 18. The snapshot is an owned
  `Matrix`, not an alias of `enc_x`; `enc_store`/ `copy_d2h` finish
  the transfer before returning. The loop solves 24 layers.
- `boundary_logits` (`alignment.cpp`) reads host mel, the layer-18
  snapshot and immutable weights. Its only CTC use is an equal-row
  shape check; labels, CTC scores and word placement are downstream.
  After the initial projections and merge, each of its four blocks
  begins with an ordered FP64 host group-normalization reduction.
- Split just the **warm single-chunk resident CUDA boundary-timing**
  route at that first host normalization. Complete block input
  readiness, enqueue encoder layer 19 on stream 0, then run norm 0
  on the host. Encoder kernels touch `enc_x`/resident scratch;
  normalization reads and writes only its owned host matrices.
  The following boundary upload, convolution, GELU and pointwise
  work retain stream-0 order, and the existing synchronous copy
  gives the host residual before the next norm. Repeat for pairs
  (20,1), (21,2), (22,3), then run layer 23 and final encoder norm.
  Encoder per-layer order and all boundary arithmetic stay intact.
- Confirm there are two distinct intervals in each pair: the host
  norm and GPU work submitted **before** it. Calling the synchronous
  boundary head early, or submitting the layer after the norm, gives
  no overlap. No extra host thread, second CUDA stream, or change
  to arithmetic is needed to test this scheduling hypothesis.

## Exactness and implementation hazards

1. Keep the original route default and exclude multi-chunk,
   CTC-only, CPU, Vulkan, dumps, and unsupported shape/precision
   from the first candidate. Pass timing mode explicitly: the current
   encoder Boolean means any timing, not specifically boundary.
   Stash only host FP32 logits, not pointers to generic CUDA scratch.
   Post-decode alignment still uses original CTC and word placement.
2. Keep `group_norm` untouched byte-for-byte: same source matrix,
   FP64 summation order, casts and per-channel affine. In particular,
   do not substitute a GPU reduction or reduce its precision as part
   of this experiment.
3. Do not create a staged head using a borrowed pinned-buffer view.
   The backend reuses one `pinned_buf`; the host snapshot and
   residual copies must finish before host consumption. During the
   overlap window group norm must not invoke any CUDA backend call.
   Keep allocator/workspace lifetimes and weight cache entries valid
   until their queued consumers finish. Keep GEMM mode and selector
   fixed; cache misses, allocator growth and algorithm search can
   serialize host enqueue, especially on a cold request.
4. Re-entrant frontend/encoder fallback must clear any partial logits
   and use the original alignment path or restart from clean state.
   The current `encode_pcm_device` catches exceptions and returns
   false; a failing diagnostic cannot count as a pass if it silently
   fell back. Verification must log the candidate route and block
   count and propagate errors outside that catch.
5. This is a dependency argument, not proof that a compiler/library
   or every candidate shape generates identical bits. Verify both
   routes in the same binary and reject any mismatch.

## Acceptance and practical ceiling

On the corrected Entry 147 binary's workload, first require byte
identity of mel (if rerouted), layer-8 and layer-18 snapshots, final
encoder output and raw two-column boundary logits, plus all 41 timed
words and identical transcript. Require 4/4 scheduled overlap pairs,
real CUDA continuation, no silent CPU/fallback route in the intended
comparison, and evidence of concurrent CPU/GPU intervals (separate
trace-only pass; do not time the accounting itself).

Then counterbalance stock and candidate, keeping the same two Entry
146 switches, selector (`NANO_LT_SELECT=0` initially), affinity,
GPU and one pinned clip. Compare warm end-to-end wall/RTFx with
raw samples, not an alignment stage whose work moved into encoder.
Check peak GPU/host memory and record cold/device throttling
separately. No pauses in timed requests. Use the smallest one-clip
comparison, never the full corpus in this pass.

Entry 145's instrumented norms were 5.88–6.22 ms across all four
blocks, before Entry 146 changed the surrounding traffic; this is
a **rough upper bound hypothesis** for work hidden by this schedule,
not a measurement of Entry 147. Even if 6 ms were fully hidden,
235.55 ms would become roughly 229.55 ms (~2.6% higher RTFx).
If it does not repeat in both orders, or the gain falls within
spread, keep the current exact route. Do not promote based on a
trace or on one direction alone.

## Executed on December 14: opt-in host/encoder interleave

The [raw run log](../benchmarks/runs/native/cuda-boundary-overlap-148.jsonl)
contains the compiler/link commands, aborted preflights, diagnostic
matrix hashes, per-request timings, dispatch, thermal and memory data.
`python3 -B benchmarks/check_cuda_overlap.py` independently recomputes
the wall/RTFx result and checks all archived outputs against the pinned
reference, without using a GPU.

### Setup and exactness

The opt-in `NANO_CUDA_BOUNDARY_OVERLAP=1` enables the schedule described
above in the resident CUDA path after a successful qualifying request
in the same process. It is disabled by default. The first request,
explicit alignment, normal CLI parity dumps, multi-chunk audio and
non-boundary modes do not use it. The candidate saves the computed
logits for the existing alignment step; it doesn't run the head twice.
The test rebuilt encoder, alignment and main with the original optimized
flags, then linked with the corrected Entry 147 CUDA object and unchanged
model, audio and decoder objects; no new NVCC build. Binary SHA-256:
`568ba50343b09b9bb47b3a43c002553d85befbefdb9fb6225cb996809185a257`.

A separate A→B diagnostic checked byte-for-byte identical host mel,
CTC snapshot, boundary snapshot, final encoder output and raw two-column
boundary logits using `cmp`. B reported four scheduled pairs, A zero.
The untimed diagnosis computed an extra copy of the original boundary
head in A to capture raw logits. The timed run used no dumps and both arms
reported 12 accelerated chain calls with zero fallbacks per process.
All four diagnostic replies and twelve timed replies matched exactly
the same transcript and all 41 word/timestamp records. Scheduling and
output are verified; no kernel timeline was acquired, so we do not claim
direct measurement of concurrent CPU and GPU intervals.

### Matched warm requests

Same 25.68-second English clip, same GTX 1650 Ti, one host core/thread,
child utilization clamp 128, both Entry 146 CUDA switches enabled and
`NANO_LT_SELECT=0` in both arms. Only the overlap switch differs. One fresh
process per arm, one first request followed by two warm requests.
RTFx is audio seconds divided by request wall time. The aggregate is the
RTFx corresponding to each arm's median wall time.

| Order | A: overlap off, warm ms | B: overlap on, warm ms |
|---|---:|---:|
| A → B | 231.576, 231.521 | 225.307, 226.681 |
| B → A | 236.299, 232.199 | 226.077, 224.590 |
| Pooled median | **231.888** | **225.692** |
| RTFx at the median | **110.743×** | **113.783×** |

Warm throughput increased **2.74%**, with the same direction in both
orders and no warm thermal-counter increments. This is not additive
to earlier percentages from different binaries and controls. Alignment
work moves into encoder timing: compare end-to-end wall, not the stage
drop in isolation. Sampled warm CPU/GPU peaks were 88/59 °C; GPU memory
peaked at 2,846 MiB for both arms and maximum warm RSS was 2,308,584 KiB
(A) vs 2,309,544 KiB (B). No pauses during requests. Two preflights
returned without inference; the final harness required a pre-request
temperature below 80 °C, outside request timing. The first B request
in reverse order sampled 100 °C once and increased the package throttle
counter by four; its result is preserved, but excluded from warm
throughput. No cold or sustained-speed, corpus-quality, or universally
applicable bit-parity claim. Keep the feature opt-in.

### Repeat locally

Use the [Entry 145 CUDA build and JSONL request](gpu-screen-145.md#controls-failures-and-reproduction).
Set `NANO_LT_SELECT=0 NANO_CUDA_BOUNDARY_PATCHES=1 NANO_CUDA_BOUNDARY_CHAIN=1`
for both arms and set `NANO_CUDA_BOUNDARY_OVERLAP=0` or `1`. Send the
same request three times per process, waiting for each reply and
timing send-to-reply, then repeat in the reverse order. Expect
`experimental_overlap_pairs` to be zero for the first reply and four for
warm B. For an untimed parity check, set
`NANO_CUDA_BOUNDARY_OVERLAP_DUMP` to a different writable output directory
per arm and compare the five `.f32` files; leave it unset when timing.
