# Entry 147 · Correct the CUDA cross-attention value upload

**Correctness fix, not a new speed optimization.** An independent source
review spotted a mismatched CUDA copy direction. The implementation lead
confirmed the host origin, corrected only the cross-V copy enum and
rechecked the pinned clip. The observed text and every timestamp matched
before and after. [Entry 146](cuda-boundary-146.md) remains the matched
two-order record for its original binary, not a result for the fixed one.

## Provenance and fix

- [Decoder](../native/nano/decoder.cpp): the constructor stores the result
  of `linear(memory, v_proj.weight)` in `LayerCache::cross_values`.
  `cross_kv_refs()` supplies a pointer to that host [Matrix](../native/nano/nano.hpp),
  whose data is a `std::vector<float>`. Even a CUDA linear copies its
  result back to that host matrix before returning.
- [CUDA decoder](../native/nano/cuda.cu): `Backend::decode_continue`
  allocates device buffers and uploads all four layers' cross-attention
  keys and values before optionally converting to FP16. The V copy
  specified `cudaMemcpyDeviceToDevice`; it now uses
  `cudaMemcpyHostToDevice` like K. The genuine on-device embedding
  gather and self-K/V appends are unchanged. Git blame traces the
  mismatched argument to 5e93dd7, before the timing changes.
- The [NVIDIA runtime contract](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__MEMORY.html)
  and installed CUDA runtime header treat a mismatch between pointers and
  copy direction as undefined behavior. Successful output on the old
  binary was not evidence that the API usage was portable. Conversely
  the mismatch alone does not establish a transcript error in old logs.

## Rebuild and live-path evidence

[Raw hashes, compiler commands, verification and timing](../benchmarks/runs/native/cuda-cross-v-147.jsonl).
The updated CUDA unit was compiled from scratch to a new target directory
and linked into a fresh binary. Six identical host objects from the tested
build were reused and their SHA-256 digests confirmed unchanged; this
was **not** a full clean rebuild of every translation unit. No driver,
dependency, thread-policy or machine-wide change. Fixed executable:
`build/entry-144-session/crossv/nano`, SHA-256
`c01d30f964168d387dc13508e924441d6d21985f1842bb4237523c95123ba11d`.

The separate verification process set `NANO_PROFILE_CUDA=1` and both
boundary switches to `verify` using [the same fixture and settings](gpu-screen-145.md#controls-failures-and-reproduction).
It printed `SESSPROF tokens=65` after the decoder continuation loop,
so the copy sites were reached; this is a dispatch proof, not an
independent byte dump of every K/V buffer. The four boundary chains, zero
chain fallbacks and nine verification-mode patch calls were also observed.
All post-convolution, GELU and pointwise comparisons passed on this clip.
The profiler's first-use event totals are **not** a steady-state profile.

## Same-binary sanity check after the fix

One A→B order only, `NANO_LT_SELECT=0`, profiler unset. A: both switches
0. B: both 1. One process per arm, one initial request, two warm, no
throttling-counter increments during any request, no artificial pauses.

| Arm | First s | Warm wall ms | Warm RTFx | Warm alignment ms |
|---|---:|---|---|---|
| A, original timing path | 2.681 | 271.605, 270.541 | 94.549, 94.921 | 61.244, 60.904 |
| B, both timing optimizations | 2.388 | 236.134, 234.961 | 108.752, 109.295 | 23.652, 22.794 |

Median warm 271.073 → 235.547 ms; median throughput 94.735 → 109.023×.
All six replies plus the diagnostic matched the pinned text and 41 timed
words. This is a directional check only. No reverse pair, full suite,
cold-speed claim or new estimate of the effect of the copy fix alone.
Warm peak sampled CPU 87 °C, GPU 60 °C; B startup peaked at 96 °C CPU.
NVCC briefly reached 100 °C, with two such samples and longest ≥98 °C
episode ~43 ms. No further builds this round. Recheck these logs without
inference: `python3 -B benchmarks/check_cuda_boundary.py`.

## Next queued experiment, not implemented

[Encoder](../native/nano/encoder.cpp) snapshots the boundary state at
zero-based layer 18. The later text-independent boundary head can in
principle start earlier. One bounded experiment is to schedule host
normalization after a completed boundary subpass while queuing some of
the final five resident encoder layers on the same CUDA stream. Merely
moving all synchronous head calls earlier would not create overlap.
Preserve the existing ordered double reductions and avoid reusing any
live buffers. Keep CTC and final word placement dependent on decoded text.

Only proceed on a cooled machine. Require identical encoder snapshots
and final encoder bytes, raw boundary logits, text and all 41 word
records; instrument true overlap and compare full wall time in both
orders on the same binary. Reject any dispatch, byte or output drift
and any gain smaller than run spread. Neither a new speed claim nor an
assertion that the rest of the engine is at a theoretical ceiling.
