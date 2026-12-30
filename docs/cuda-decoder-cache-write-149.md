# Entry 149 · Direct K/V cache writes for the CUDA decoder

**Status: compiled and exact on the pinned clip; throughput inconclusive
under thermal throttling.** Remains off by default.

## Method and scope

This is a first replaceable decoder stage, not a full engine rewrite.
Keep Entry 148 as the reference. In autoregressive CUDA continuation,
each of the four layers currently normalizes and rotates K in temporary
storage, then separately copies K and V to the persistent self-attention
cache. The new path assigns one 128-thread block per K/V head. It loads
raw K, performs the same FP32 reduction and operation ordering, applies
the same RoPE coefficients, writes directly to the final K cache row,
and copies unchanged V to its final row from the same block. No extra
persistent device memory, precision change or intermediate host copy.

The expected trade removes two device-to-device API submissions per
layer per continuation step and avoids the intermediate K store and
subsequent K copy. It might improve launch-bound decode; the change
does not reduce weight traffic or improve the encoder. Across 65
continuation steps and four layers there are 520 eliminated copy
submissions if all steps take the new path. This is an operation
count, **not a measured throughput gain**. See NVIDIA's
[CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
for the general rationale, not for project speed estimates.

`NANO_DECODER_CACHE_WRITE=1` opts in for positive even head dimensions
up to 128, otherwise uses the original path. `NANO_DECODER_CACHE_WRITE=verify`
requires a supported shape, launches the original K normalization on
the unmodified scratch after the candidate for each first-step layer,
and compares both stored K and V against reference bytes. The check
uses synchronization and is deliberately not a performance run.
Prefill, cross-attention, tensor precision, and tokenizer are unchanged.

## Gates and experiment order

1. Build the changed CUDA translation unit for SM75 and use the same
   unchanged host objects for all arms. On a supported single-clip run,
   `verify` must report nonzero checked floats for each first-step
   layer and the exact pinned transcript and 41 matching word records.
2. Keep Entry 148 overlap on in both arms as well as the two existing
   boundary switches; use `NANO_LT_SELECT=0`, one host core/thread and
   identical weights. Compare only `NANO_DECODER_CACHE_WRITE=0` against
   `1` with the same executable in AB/BA order, one initial and two warm
   requests per arm, no pauses in timed requests. Confirm positive
   cache-write counts in B and their absence in A, then check exact
   outputs and warm RTFx, resource and throttle counters. See the
   [Entry 148 manual reproduction](cuda-boundary-overlap-148.md#repeat-locally).
3. Keep the new path off by default. If both orders show no meaningful
   gain, retain the result in the ledger without enabling it. The next
   independent candidate is a contiguous request-owned decoder arena
   (allocation count and cold latency), or a GPU graph for repeatable
   launch-bound work. A resident cross-attention path is separate: it
   must retain the exact prefill K reduction or prove parity.

## Executed result · December 14

The serial SM75 compile and link succeeded, reusing the six existing
host objects from Entry 148. Output binary SHA-256:
`cdf42c86e32adb33f6730b5c714f87c5663851a7d8c2bca89974e1763d9fe3b1`.
The initial thermal refusal and a refusal to link immediately after
compilation preceded the successful build. Both compile and link
sampled 100 °C; there were no more builds after that. No mid-request
pauses or system setting changes.

The diagnostic ran 260 direct writes (65 continuation steps × four
layers). The first step matched **4,096 FP32 values byte for byte**
across all K/V cache rows. The diagnostic and all 12 timing requests
matched the pinned text and 41 word/timestamp records. Both arms used
the same executable, with the earlier boundary/overlap options on.

| Order | Warm reference wall, ms | Warm candidate wall, ms |
|---|---:|---:|
| A→B | 231.632, 235.446 | 231.944†, 232.060 |
| B→A | 234.921, 239.715 | 248.500†, 248.508† |

† Package throttle counter increased during this timed request.
Several other samples started hot. The three marked candidate samples
are ineligible; removing them leaves no reverse-order comparison.
The one unflagged B sample **does not establish a gain**. Peak sampled
GPU temperature was 65 °C in the timed tests, with maximum observed
GPU allocation 3,064 MiB across processes; this is not controlled
evidence of a memory difference. Preserve the opt-in only. Entry 148
remains the fastest validated configuration.

[Raw build and request records](../benchmarks/runs/native/cuda-decoder-cache-write-149.jsonl).
The next method should remove a different class of cost, not revisit the
same fusion as a speed claim. Candidate: precompute the encoder bridge
and K/V projections against one resident buffer before splitting into
the host prefill and device continuation consumers. Initially preserve
the host K norm and existing GEMM selection; compare raw cache bytes
then test end-to-end. No such rewrite has been implemented here.
