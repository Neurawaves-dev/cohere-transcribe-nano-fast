# NVIDIA T4 CUDA-core qualification

[Benchmarks](benchmarks.md) · [CUDA portability](cuda-portability.md) · [Paired harness](cuda-ab-harness.md)

**31 December 2026 · public main `19e06eff09df9eb0418ffcd0e6588ea95aaace72`.** The T4 result qualifies the combined packed-Q8 CUDA-core optimizer for this exact GPU class. It is not a Tensor Core result.

## Matched native result

| Workload | Stock | Combined optimized | Improvement |
|---|---:|---:|---:|
| Warm wall RTFx, 28 multilingual clips / 488.4 s | 129.40× | **139.11×** | **+7.50%** |
| Warm engine RTFx | 129.66× | 139.47× | +7.57% |
| Warm wall latency | — | — | −6.98% |

One Tesla T4 (SM75, 15,360 MiB reported total, driver 580.82.07), CUDA 13.0.88 / GCC 13.3.0, one resident process at a time, boundary timestamps, verbatim, one host thread. Two paired blocks (A/B, B/A): one warmup and two measured requests per clip per arm per block, 224 measured + 112 warmups + 4 cold = 340 responses. The same binary and source Q8_0 pack were used, only `NANO_CUDA_SM75=0` versus `1`.

All 28 per-clip wall medians improved (3.60–12.97% lower latency). **All 340 responses matched stock**. Both arms match 26/28 official transcripts and 1/28 full official interval lists; exact stock agreement is not an independent word-timing accuracy claim.

## Actual device dispatch, not the requested flag alone

Both candidate process exits reported the following; each process handled 85 requests. The stock process exits reported `requested=stock mode=stock` and no SM75 optimized diagnostic line.

| Candidate observation (per process) | Count | Meaning |
|---|---:|---|
| Four/eight-row projection route, R4 shape histogram | 10,200 | Optimized route selected on 125–323 encoder frames |
| R4 short tails | 720 | **Alternate optimized tile**, not stock fallback |
| R4 outside 1–512 | 0 | No outside-range shape fallback |
| Warp softmax calls | 2,040 | Optimized attention route |
| Warp long/disabled/no-cuBLASLt fallbacks | 0 / 0 / 0 | None observed |
| Decoder normalization submissions | 39 | Optimized route |
| Decoder self-attention submissions | 12 | Optimized route |
| Grouped prompt groups | 85 | Optimized prompt route |
| Decoder projection submissions | 36 | Optimized route |
| Guarded boundary GELU calls | **0** | Not exercised on this route |
| CPU fallback calls, both stock and optimized | 85 | Existing shared baseline route, no candidate increase |
| GPU boundary patch calls, both | 425 | Existing legacy CUDA alignment work |
| Resident GPU boundary chunks, all responses | 0 | Neither arm used the resident boundary chain |

These diagnostics count host dispatches or graph submissions/captures; they are not hardware instruction counts or equivalent to every graph replay. Positive applicable counters, complete output and no process errors demonstrate that substantial optimized work actually ran. The complete path was not all-optimized: both arms used the legacy alignment chain.

In current source, `cuda_q8_boundary_enabled()` is deliberately compiled only for supported x86-64 glibc ≥2.42 with the relevant CUDA/FP32 flags, no fast math, round-to-nearest and no FTZ/DAZ; older libc builds use the legacy alignment route. The T4 archive records CUDA, compiler and GPU driver but not its libc version or FP-control state. The zero resident chunks/GELU count is consistent with this guard; the exact gating cause was not independently recorded. Do not remove that gate solely to obtain a higher RTFx.

## Tensor Core experiment: executed, but slower

A **separate T4 session** tested a same-Q8-pack hybrid INT8 WMMA implementation at [experimental revision `ce420464`](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/tree/ce42046462c1c23725189acfa6258521eff1ce47), derived from `19e06ef`. This experiment is not part of main or the automatic policy. The ordinary CUDA-core SM75 bundle was disabled in both arms; only the experimental Tensor Core selector changed. Linear/QKV/residual projections used the signed INT8 WMMA route; pair/KV/GEMV retained stock kernels.

| One English clip (25.68 s), native warm wall | Stock Q8 | Hybrid INT8 WMMA |
|---|---:|---:|
| RTFx | 141.60× | 121.88× |
| Relative throughput | reference | **−13.92%** |
| Median wall time | 181.36 ms | 210.69 ms |

Two paired A/B and B/A blocks, two measured requests per arm/block, one warmup per arm/block, and four cold requests: all 16 responses matched stock. Scalar/DP4A/WMMA synthetic exactness passed, including row tails, bias and QKV. Both arms matched official text, neither matched the complete official interval list. The candidate reported 488 Tensor Core projection submissions per process; the other 304 projection submissions used stock kernels. Static disassembly showed IMMA in all three integrated kernel specializations; an Nsight Compute capture of `q8_tensor_tile<0>` measured **1,032,192 executed tensor-pipe instructions** (`sm__inst_executed_pipe_tensor.sum`). This is a genuine Tensor Core execution result, not a claim that every projection used Tensor Cores.

The candidate exceeded the predeclared 5% slowdown cutoff, so the 28-clip benchmark was not run. **Do not merge or enable this experiment for speed.** The single-clip result and separate full-corpus CUDA-core result cannot be ranked by absolute RTFx.

The second session reported glibc 2.39, below the guarded resident-boundary route's glibc 2.42 minimum; this confirms older libc exists on the tested T4 service, not the libc version of the first session. Evidence archive SHA-256: `6c71a7c321777f30329f11bc55142e376c2450ec7f098d7974bf91d440a382a4`; paired screen JSONL SHA-256: `611c4f65449c92132a33a59bd972ec14842d4a2ef41d325d0803adb1926cb6d3`. The same verified source Q8 pack as above was used.

## Boundary path: next compatibility qualification

The host boundary GELU uses float `std::erf` while the optimized device path approximates double erf, checks binary32 rounding midpoints and falls back for ambiguous/invalid values. Different libc `erff` rounding can change hidden activations, scores, and ultimately word boundaries. A portable implementation must prove the host/reference agreement, not merely execute the same kernels.

1. Capture libc version, compiler flags, runtime rounding and MXCSR, and exact model/fixture digests on the target, with explicit legacy/checked route and guard-reason diagnostics.
2. On that target, use an **experimental verification-only** build to compare the existing host float-erf reference with the checked device route on actual activation arguments, including extrema, signed zero, subnormals, midpoint-near values and nonfinite handling. The exhaustive device-erf sweep is prior evidence, not proof of another libc's float-erf semantics.
3. Require bitwise boundary hidden/output agreement on the fixed representative corpus and exact native text/interval parity across short, long and multi-chunk/forced-alignment requests, with old/new toolchain fingerprints. A deterministic portable erf reference shared between host/device is a separate candidate only after verifying legacy output compatibility.
4. Enable by default only on the validated libc/FP-policy combinations. Keep an explicit stock/reference control and fail the strict benchmark on unexpected coverage loss.

This is the remaining high-value boundary portability work, not a new blanket compatibility claim. No additional T4 or cross-libc GPU qualification run has been used for this audit.

## Shape and lifetime hardening

The CLI constructs one immutable `Model` before the JSONL request loop; the existing native cache fix excludes request-local CTC tensors and flattened five-tap weights from address-keyed CPU caches. The no-weight regression covers same-address CTC replacements, differing class counts, flattened GEMV/GEMM and temporary fused gate fallback. The audit found no evidenced ordinary resident cache-reload defect.

The follow-up rejects invalid dimensions, truncated or oversized Matrix backing storage, corrupted flattened weight metadata, and fused panel input/output aliasing before dispatch/cache mutation. Valid empty batches return without a BLAS/GPU launch; legitimate flattened shapes retain the existing path. The targeted CPU test passed. A native GTX 1650 Ti smoke compared the previous optimized binary, new optimized binary and new explicit stock on **six valid requests** (two boundary lengths, two differing CTC utterances, forced alignment and repeated boundary after an invalid JSONL request). All text, intervals and chunk/route fields were identical; the invalid request was rejected and the resident engine recovered. Optimized dispatch counters were unchanged. No additional full performance run was used.

The stricter benchmark also records the host libc identifier in new receipts; capture actual compiled-host ABI and numerical-control flags during the next boundary qualification.

## Provenance and reproducibility

Evidence retained locally from the completed one-shot, not a claim that a raw archive is hosted in this repository:

- Main revision: `19e06eff09df9eb0418ffcd0e6588ea95aaace72`.
- Native binary SHA-256: `bd56876fe84bfcc34cd0e044962b647b157644c535dc02f6652d9417c19ae197`.
- Source GGUF SHA-256: `190d17c4cc5eb57cea55d4b8dae41ec1c033c6f7e8a7bd1efcd526d0cc4e9037`.
- Q8 pack SHA-256: `0a39d7f4e14a09cceef2f210729dce565c4c9af5a35e02314d5f33f362ddd165`.
- Paired JSONL SHA-256: `cb592d8555d1237110359d65755cfccbebe2fb09dc72b3ecf81b5dd427ab885e`; configuration SHA-256: `77d154bf0dccfe01008bf657fc6161a6a972d5b763d64127d0e95642ccc585c1`.
- Evidence ZIP SHA-256: `8c70f3c302dbcdf51ab037d85607dd6d2b7aa722d4f7df20e7a1c033d30f731a`.

The hardened paired harness can parse the preserved T4 dispatch logs, requires positive applicable optimized counters (not just a mode header), rejects different effective GPUs and increased CPU fallback or reduced resident boundary coverage on a same-binary explicit-mode pair. Valid shape-specific alternate or non-applicable kernels remain reportable; a zero submission count cannot be counted as an optimization.

The T4 automatic CUDA-core policy follows this explicit-selector qualification. Host policy tests verify automatic selection and stock override for the exact T4 product identities; the new automatic entry has not itself been rerun on T4. The separate INT8 Tensor Core experiment executed on T4 but was slower in the matched screen; it remains unqualified, off-by-default and outside main.
