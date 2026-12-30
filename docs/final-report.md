# Final report — standalone Nano runtime optimization

> **Archived checkpoint-path results.** This report preserves the earlier CPU and CUDA measurements, controls and rejected experiments. It does not describe packed Q8 throughput or its current reference matches. See the [current evidence guide](benchmarks.md) and [packed Q8 follow-up](packed-q8-b1-followup.md).

## Summary

A standalone C++ runtime for Cohere Transcribe 2 Nano (`native/nano/`)
was built from the official Safetensors checkpoint and iteratively
optimized through fourteen recorded experiments (E1–E14) plus supporting
measurements. It runs without GGML, preserves text, CTC timing,
boundary timing, and supplied-text forced alignment as separate modes,
and sits within ~4% of the strong CrispASR CPU baseline on
same-session aggregate after E28 (eight serialized brackets:
native-vs-CrispASR aggregate ratios 1.000 / 1.076 / 1.021 /
1.159 / 1.084 / 0.992 / 0.978 / 1.000, combined ~1.04x for the
panel tier; the default strict-parity configuration (Entry 72)
measured ~13% slower on a corpus subset;
per-clip native wins 19/28 in the first and eighth brackets,
2-12/28 in others — session clock variance ±12% on CrispASR
legs dominates bracket noise; the gap was about 1.21x before
E26 and about 1.13x after E26)
while
leading the
CrispASR Vulkan corpus aggregate on GPU
(112.35 in the E50 session, 111.518 in the E49 session,
109.104 in the E45 session, 93.478-98.163 in earlier
sessions, vs about 25.68 for
CrispASR Vulkan after the E31
shape fix, E33 parallel decoder attention, E34 parallel
norm kernels, E35/E36 transposed-weight NN Lt GEMMs, E37
batched Lt encoder attention, E38 int8 decoder GEMV, E39
pinned-staging copies, E40 warp-per-row GEMV, E41
device-resident encoder, E42 decoder norm folding, E43
fused decoder attention, E44 fused encoder elementwise
kernels, E45 device log-Mel, E49 stabilized selection +
online softmax and E50 pointer caching), down from
about 5.2x behind at the first
corpus measurement. All speed claims below come from interleaved
or back-to-back serialized runs on identical requests with warm-up
excluded from summaries; quality gates are exact transcript agreement
on the pinned corpus plus stage-parity checks against the independent
torch reference. One exception is recorded explicitly: the E24 panel
GEMM quantizes encoder weights to int8, so it fails the strict FP32
stage-parity gate (encoder relative RMS 0.010 vs gate 5e-4) while
keeping corpus and timestamp-mode outputs exact; see Limitations.

## Headline numbers (pinned 28-clip corpus, text-only, 6 threads)

| Runtime | Aggregate RTFx | Exact clips | Source record |
|---|---:|---:|---|
| Native FP32 baseline (first corpus run) | 2.109 | 28/28 | `benchmarks/runs/native/native-pinned-cpu.jsonl` |
| Native CPU final (E1+E2+E5+E6+E7+group64 int8xint8 matvec) | 8.426 | 28/28 | `benchmarks/runs/native/native-pinned-cpu-e19.jsonl` |
| Native CPU + E24 panel GEMM (M<=256 linears) | 10.242 | 28/28 | `benchmarks/runs/native/native-pinned-cpu-panel.jsonl` |
| Native CPU + E24b extended dispatch (M<=512, K<=1024) | 11.355 | 28/28 | `benchmarks/runs/native/native-pinned-cpu-panel2.jsonl` |
| Native CPU + E26 parallel matvec (same-session bracket session) | 10.596 | 28/28 | `benchmarks/runs/native/native-pinned-cpu-parmv-samesession.jsonl` |
| Native CPU + E27 fused gate+up+SiLU (same-session bracket session) | 12.535 | 28/28 | `benchmarks/runs/native/native-pinned-cpu-gateup-samesession.jsonl` |
| Native CUDA final (FP32 GEMM + FP16 matvec + device-resident FFN/attention/convolution/frontend/decoder session) | 40.563 | 28/28 | `benchmarks/runs/native/native-pinned-cuda-dec5.jsonl` |
| Native CUDA + E30 cuBLASLt (slower-clock session; within-session A/B is primary) | 36.984 | 28/28 | `benchmarks/runs/native/native-pinned-cuda-lt.jsonl` |
| Native CUDA + E31 device frontend/conv shape-fix | 56.545 | 28/28 | `benchmarks/runs/native/native-pinned-cuda-shapefix.jsonl` |
| Native CUDA + E33 parallel decoder attention | 63.701 | 28/28 | `benchmarks/runs/native/native-pinned-cuda-attnpar.jsonl` |
| Native CUDA + E34 parallel norm kernels | 65.803 | 28/28 | `benchmarks/runs/native/native-pinned-cuda-normpar.jsonl` |
| Native CUDA + E35 transposed-weight NN Lt FFN | 70.213 | 28/28 | `benchmarks/runs/native/native-pinned-cuda-nn.jsonl` |
| Native CUDA + E36 NN layout at all GEMM sites | 72.79 | 28/28 | `benchmarks/runs/native/native-pinned-cuda-nnall.jsonl` |
| Native CUDA + E37 batched Lt encoder attention | 72.782 | 28/28 | `benchmarks/runs/native/native-pinned-cuda-attnlt.jsonl` |
| Native CUDA + E38 int8 group-64 decoder GEMV | 77.165 | 28/28 | `benchmarks/runs/native/native-pinned-cuda-i8gemv.jsonl` |
| Native CUDA + E39 pinned-staging encoder copies | 79.304 | 28/28 | `benchmarks/runs/native/native-pinned-cuda-pinned.jsonl` |
| Native CUDA + E40 warp-per-row int8 GEMV | 82.749 | 28/28 | `benchmarks/runs/native/native-pinned-cuda-i8warp.jsonl` |
| Native CUDA + E41 device-resident encoder | 98.163 | 28/28 | `benchmarks/runs/native/native-pinned-cuda-devenc.jsonl` |
| Native CUDA + E42 partial decoder norm folding | 96.784 | 28/28 | `benchmarks/runs/native/native-pinned-cuda-normfold.jsonl` |
| Native CUDA + E43 fused split-key decoder attention | 93.478 | 28/28 | `benchmarks/runs/native/native-pinned-cuda-attnfused.jsonl` |
| Native CUDA + E44 fused encoder bias+SiLU/GLU | 97.265 | 28/28 | `benchmarks/runs/native/native-pinned-cuda-fusedelem.jsonl` |
| Native CUDA + E45 device log-Mel + resident frontend | 109.104 | 28/28 | `benchmarks/runs/native/native-pinned-cuda-logmel.jsonl` |
| Native CUDA + E46 FP16 cross-KV fused attention | 106.919 | 28/28 | `benchmarks/runs/native/native-pinned-cuda-attnfp16.jsonl` |
| Native CUDA + E47 Q-norm/RoPE fused decoder attention | 108.197 | 28/28 | `benchmarks/runs/native/native-pinned-cuda-qfuse.jsonl` |
| Native CUDA + E48 merged QKV/gate-up GEMV launches | 108.646 | 28/28 | `benchmarks/runs/native/native-pinned-cuda-mergedgemv.jsonl` |
| Native CUDA + E49 stabilized Lt selection + online softmax | 111.518 | 28/28 | `benchmarks/runs/native/native-pinned-cuda-ltsel.jsonl` |
| Native CUDA + E50 cached tensor pointers (resident loop) | 112.35 | 28/28 | `benchmarks/runs/native/native-pinned-cuda-ptrcache.jsonl` |
| CrispASR Q8_0 CPU (baseline) | about 11.0 (earlier sessions); 13.969-14.153 same-session | 27/28 exact-flag | `benchmarks/runs/native/pinned-crisp-cpu-samesession.jsonl`, `...-samesession2.jsonl` |
| CrispASR Q8_0 Vulkan (baseline) | about 25.68 | 27/28 exact-flag | pinned records in `benchmarks/runs/` |

Subset aggregates (4 representative clips) for cross-checks: CrispASR
Vulkan subset 35.221, CrispASR CPU subset 11.036, native CUDA
device-resident subset 37.956, native CPU group-64 subset about
6.2–8.2 depending on run (split-session variance; within-run
interleaved ratios are the primary evidence).

## Experiment ledger (kept / rejected)

**CUDA cache writer (Entry 149):** [Direct decoder K/V stores](cuda-decoder-cache-write-149.md).
First-step cache rows and all pinned outputs matched. Thermal throttling
invalidated the matched speed comparison, so the path remains opt-in.

**CUDA overlap experiment (Entry 148):** [Warm encoder/boundary interleave](cuda-boundary-overlap-148.md).
Same-binary matched comparison reached 110.743 → 113.783× (+2.74%)
on the one pinned clip. All outputs and five raw diagnostic matrices
matched; default off.

**CUDA correctness fix (Entry 147):** [Host-to-device cross-V upload](cuda-cross-v-147.md).
Separate corrected-binary sanity screen: 94.735 → 109.023× warm with
both timing changes; six replies and a decoder diagnostic matched the
pinned output. One A→B order, not an estimate of the fix's own speed.

**CUDA follow-up (Entry 146):** [Resident boundary chain](cuda-boundary-146.md).
Both optimizations vs both disabled on a single build with deterministic
Lt selection: warm median 271.817 → 233.475 ms, 94.48 → 109.99 RTFx;
all 12 replies identical to the pinned text and 41 timed words. Diagnostic
hidden and pointwise outputs matched byte-for-byte on this clip. Both
experiments stay opt-in. This gain includes rather than adds to Entry 145.

**CUDA follow-up (Entry 145):** [On-device five-tap expansion](gpu-screen-145.md).
One pinned boundary-timed request shape, two orders, four warm observations per
arm. Median wall 272.240 → 256.667 ms, median RTFx 94.33 → 100.05.
All outputs matched the pinned text and all 41 word records. Default off.

**CPU candidate (Entry 144):** [Grouped Nano decoder projections](cpu-grouped-q8.md).
Default off. Kernel-local no-FMA restored all 49,152 synthetic FP32 outputs
bitwise. Two pinned control attempts stopped at 100 °C before a reply;
CPU transcript and throughput remain unverified for this candidate.

**CPU follow-up (Entry 143, separate from corpus results):**
[Parallel Q8 first-use packing](cpu-weight-packing.md). One pinned 25.68 s
English clip with boundary timestamps; first wall 4.327 → 3.541 s; no
attributable steady-state gain. See the linked record for thermal and
sample-size limitations.

| ID | Change | Verdict | Evidence |
|---|---|---|---|
| E1 | Single-row SGEMV dispatch | KEEP | ratios 0.845–0.927, decoder stage 0.738 |
| E2 | Release optimization default (host code was unoptimized) | KEEP | ratios 0.351–0.416, encoder 0.292 |
| E3 | `-march=x86-64-v3` codegen | REJECT | ratios 0.982–1.014 (noise) |
| E4 | Blanket fast-math | REJECT | parity FAIL (encoder/CTC/boundary stages, transcript) |
| E5 | Decoder asset caching | NEUTRAL kept | ratios 0.970–1.026 (noise), parity PASS |
| E6 | Accurate vectorized exp (softmax/SiLU) | KEEP | ratios 0.910–0.984, encoder 0.916, max rel err 7.8e-08 |
| E7 | Depthwise restructure + vector SiLU sites | KEEP | ratios 0.891–0.952, encoder pooled 0.749 |
| E8 | Vectorized RMSNorm partial sums | REJECT | ratios 0.976–1.030 mixed, reverted |
| E9 | Group-64 int8 weight-only matvec (default ON) | KEEP | corpus 28/28 exact, RTFx 7.382; per-row variant rejected at 26/28 |
| E10 | Decoder tensor-pointer pre-resolution | REJECT | ratios 0.998–1.135 (noise), reverted |
| E11 | FP32 cuBLAS GEMM (replacing FP16 GemmEx path) | KEEP | solo ratios 0.536–0.620 vs FP16, encoder 0.453–0.571 |
| E12 | Fused gate+up FFN projection | REJECT | ratios 0.994–1.065 (extra copies, worse GEMM shape), reverted |
| E13 | Device-resident CUDA feed-forward (norm/GEMM/SiLU/GEMM on device) | KEEP | solo ratios 0.736–0.813 vs FP32-GEMM CUDA, encoder 0.622–0.785; corpus RTFx 23.931 |
| E14 | Device-resident CUDA attention + convolution modules | KEEP | solo ratios 0.608–0.777 vs FF-only CUDA, encoder 0.532–0.671; corpus RTFx 33.349 |
| E15 | AVX2 partial-sum decoder dot | REJECT | ratios 0.968–1.067 (noise), reverted |
| E16 | Device-resident CUDA subsampling frontend | KEEP | encoder per-clip 0.894–1.004 (median ~0.90); corpus RTFx 34.510 |
| E23 | Device-resident decoder session (norm-only cross Q, sequential kernels) | KEEP | solo totals 0.984–1.011, decoder 0.911–0.970, corpus RTFx 40.563, 28/28 exact |
| E19 | Int8xint8 decoder matvec (activation quantization, sign-transform dot) | KEEP | A/B ratios 0.837–1.019, decoder fixture 0.751; corpus RTFx 8.426, 28/28 exact |
| E24 | Panel-packed 8x8 float-accumulator int8 GEMM for multi-row linears (weights packed once per process, OpenMP over column blocks) | KEEP | prototype 470–495 vs cold SGEMM 415–425 GFLOPS at M=125; interleaved A/B vs E19 totals 0.810–1.099 (short-clip encoder 0.63–0.76); corpus RTFx 10.242, 28/28 exact; boundary/CTC/forced outputs identical to control. E24b extended dispatch to M≤512 for K≤1024 (weighted long-clip A/B total 0.928; corpus RTFx 11.355, 28/28). Strict FP32 stage parity fails (encoder rel RMS 0.010) — accepted on corpus/mode exactness, recorded in Limitations |
| — | Panel-packed NR16xMR8 variant (prototype + two integrated dispatch variants) | REJECT | prototype wins at M=313/125 incl. K=3072 down-projection (0.70–0.90x vs SGEMM), but integrated interleaved A/B: NR16-everywhere long-clip encoder 0.80–0.94 yet short-clip 1.10–1.13 (corpus-weighted ~0.983); dual-width dispatch ~1.000 with short-clip regressions. Neither clears the keep bar; reverted |
| — | Scoped OpenMP simd pragmas in decoder.cpp | REJECT | decoder-stage ratios 0.97–1.01 (null); substage profile shows attention/RMS/RoPE/SiLU ≈0.4% of decoder stage |
| — | Row-blocked blk8 int8 matvec (shared activation loads) | REJECT | hot-loop prototype 0.59–0.70x at FFN shapes but 1.22–1.45x slower on logits streaming shape; integrated interleaved A/B decoder stage 1.05–1.15x slower on all clips; reverted |
| — | Contiguous blocked-layout / parallel row-split / dual-accumulator matvec variants | REJECT (prototype) | under cold token-step protocol (rotating buffers + cache eviction, median): contiguous layout 0.94–1.19x inconsistent; 6-thread row-split 0.89–1.57x; dual-accumulator 1.10–1.53x slower. Kept kernel ~8 GB/s effective streaming is the plateau for these access patterns |
| — | 4-bit group-64 weight-only matvec | REJECT (prototype) | cold protocol median 0.98–1.08x vs int8 kernel (halved bytes do not help; instruction/latency bound) with relative RMS error 0.014–0.020 vs int8 0.0006 |
| — | Fused gate+up panel GEMM (shared activation broadcasts) | REJECT (prototype) | cold interleaved at M=313: fused NR8 neutral vs separate pair (0.98–1.00x); fused NR16 1.15–1.24x slower (register pressure); separate panel pair confirmed 0.89–0.97x vs SGEMM pair |
| — | NR16 panel restricted to K>1024 down-projections at M>256 | REJECT | integrated interleaved A/B x2: long-clip encoder 0.78–1.00 but identical-path short clip encoder 1.20–1.23x slower in NR16 binary (code-layout side effect); corpus-weighted neutral; reverted to E24b. TU-isolated rebuild reproduced the identical-path short-clip encoder regression (1.26x) a third time — rejected permanently |
| — | Per-shape panel thread counts (M=125 shapes) | REJECT (prototype) | cold interleaved scaling monotonic: 6 threads fastest at every shape incl. M=125 (e.g. attn shape 2.07 ms @1T → 0.53 ms @6T); no dispatch win available |
| — | K-blocked weight-stationary panel (convert once per [64][8] block) | REJECT (prototype) | cold interleaved 1.30–1.48x slower than kept panel8 on gate/down shapes at M=313/125 — accumulator-tile traffic outweighs saved conversions |
| — | SGEMM thread tuning (4T) / panel next-block prefetch for down-projection | REJECT (prototype) | cold interleaved: 4-thread SGEMM inconsistent-to-worse vs 6T (M=125: 1.29–1.50x slower); panel prefetch neutral (0.98–1.02x) |
| — | Transparent-huge-page backing for weight/panel caches | N/A (already on) | THP mode is `always` on this host; madvise would be a no-op |
| — | OpenMP-parallel encoder frontend loops (mel gather / spatial depthwise / flatten transpose) | REJECT | interleaved A/B encoder ratios 0.97–1.16 (bit-identical math); frontend serial loops are not the bottleneck (SGEMM/SiLU dominate the pre substage) |
| — | OpenMP-parallel conv-module host loops (rms_norm rows / sigmoid-mul / depthwise / BN-SiLU) | REJECT | interleaved A/B encoder: ko 0.77x win but el 1.07x / pt_br 1.05x losses — clip-dependent, inconsistent; reverted |
| E26 | Parallel row-split int8xint8 decoder matvec (OpenMP, ≥256K elements) | KEEP | interleaved A/B decoder ratios 0.53–0.67, totals 0.724–0.872, all exact; modes bit-identical; same-session bracket gap vs CrispASR narrows ~1.21x→~1.13x; decoder corpus share 44.8%→28.3% |
| E27 | Fused gate+up panel GEMM with in-kernel SiLU-mul epilogue | KEEP | interleaved A/B encoder ratios 0.87–0.96 on all clips, totals 0.891–0.946, all exact; modes bit-identical; same-session bracket reaches aggregate parity with CrispASR CPU (12.535 vs 12.318–12.755) |
| E28 | Flash-style online-softmax encoder attention (QB32/KB32, parallel over head×qblock) | KEEP | attn-only prototype 0.58–0.69x after fixing AV-transpose bug; integrated encoder ratios 0.60–0.83, totals 0.709–0.844, all exact; modes bit-identical; seventh bracket ratio 0.978; parity fixture unchanged (rel RMS 0.010) |
| E30 | cuBLASLt encoder GEMMs (timed per-shape algo selection, SGEMM fallback) | KEEP | micro-bench Lt best 0.64–0.93x vs SGEMM at encoder shapes (SGEMM 44–58% of 3.53 TF peak); FP16 GemmEx 3.3–4.2x slower (no tensor cores on TU117) rejected; integrated solo A/B both orderings encoder −3–9%; corpus 28/28 exact. Algo-space exhaustion (64 requested + 256 MB workspace): heuristic returns only 3 algos on TU117; best gate 1742 GF = runtime's existing pick — ceiling recorded, no further Lt headroom |
| E31 | Fix device frontend/conv shape checks (accept 3D/4D pointwise weights) | KEEP | CUDA-event profile exposed silent CPU fallback (pre 0.218s + conv 0.129s inside GPU encoder): checks required 2-D pointwise weights, checkpoint stores 3-D/4-D. Solo A/B both orderings encoder −39–43%, totals −19–24%, all exact; corpus RTFx 56.545 (28/28), encoder share 65.8%→46.5% |
| E32 | Split-K decoder GEMV (128-thread block/row for K≥1024) | KEEP | micro-bench cur kernel 125–181 GB/s; split-K128 wins K≥1024 shapes; integrated solo A/B both orderings decoder −2–3% on all clips, all exact; corpus 28/28 |
| E33 | Parallel-reduction decoder attention kernels (scores/softmax/output) | KEEP | CUDA-event session profile: attn 39% of decoder (seq kernels latency-bound); parallel kernels solo A/B both orderings decoder −14…−28%, encoder unchanged, all exact; corpus RTFx 63.701 (28/28) |
| E34 | Parallel-reduction decoder norm kernels (rms/qknorm block reductions) | KEEP | session profile norm 10.1% (1-thread serial sums); block reductions solo A/B both orderings decoder −8% all clips, all exact; corpus RTFx 65.803 (28/28) |
| E35 | Transposed-weight NN cuBLASLt layout for FFN gate/up (timed algos, originals freed) | KEEP | micro-bench NN 2891–3077 GF (82–87% peak) vs TN 1704–1739 at gate shape, correct; integrated solo A/B both orderings encoder −15% long clips, decoder identical, all exact; corpus RTFx 70.213 (28/28) |
| E36 | NN transposed layout at all sgemm_tn sites (down/QKV/out/conv/frontend/generic; host-transposed Tensor-keyed cache, originals evicted) | KEEP | solo A/B both orderings encoder −4…−6% long clips, decoder identical, all exact; corpus RTFx 72.79 (28/28) |
| E37 | Batched cuBLASLt encoder attention scores/AV (strided batch, persistent timed descriptors, one batched softmax; env `NANO_CUDA_ATTN_LT`) | KEEP | shape prototype: NN-layout scores rejected (transpose cost, no in-chain win at any T; AV already OP_N/OP_N); integrated solo A/B both orderings encoder −1…−3% long clips, decoder identical, all exact; corpus RTFx 72.782 (28/28, within cross-session noise) |
| E38 | Int8 group-64 weight-only decoder GEMV (uint2 loads, shift/sign-extend unpack, per-group scales; FP16 fallback; env `NANO_CUDA_I8GEMV`) | KEEP | session GEMV was 69–83% of decoder time; FP16 split-K already 183 GB/s (~98% of measured 187 GB/s read ceiling) at lm_head, so bytes/token had to fall: prototype lm_head 183→129–145 µs, relRMS 0.0054 vs FP32; integrated solo A/B both orderings decoder −15% all subset clips, all exact; corpus RTFx 77.165 (28/28) |
| E39 | Pinned-staging async copies for encoder FFN/attention/convolution in/out (stream-ordered reuse, sync at copy-out; env `NANO_PINNED_COPY`) | KEEP | in-run event profile: per-layer pageable copies were the largest non-GEMM encoder item (~189 µs in / ~258 µs out per 0.97 MB avg incl. first-request effects), ahead of elem/norm/RoPE/softmax segments; integrated solo A/B both orderings encoder −2.5…−3.5% on long clips, decoder identical, all exact; corpus RTFx 79.304 (28/28) |
| E40 | Warp-per-row int8 GEMV kernel (warp per output row, uint2 loads, shuffle reduction; replaces block-per-row i8 kernel) | KEEP | variant study: PRMT unpack ×1.00 (no gain), uint4/uint32 block variants ×1.23–1.57 slower, warp-per-row ×0.78 at lm_head (165 GB/s eff) and K=1024 shapes, ×0.93–0.94 at down, accuracy identical (relRMS 0.0055); integrated solo A/B both orderings decoder −11…−12% all subset clips, all exact; corpus RTFx 82.749 (28/28) |
| E41 | Device-resident encoder (activation resident across all 24 blocks per chunk; device bias/residual; snapshots only at CTC/boundary layers; env `NANO_DEVICE_ENC`) | KEEP | eliminates per-subfunction H2D/D2H round-trips plus host residual/bias loops and Matrix allocations; integrated solo A/B both orderings encoder −30% (el/ja) / −20% (ko), decoder identical, all exact; corpus RTFx 98.163 (28/28), modes exact/valid via snapshot path |
| E42 | Decoder RMSNorm-folded i8 GEMV (norm weights folded into quantized weights, in-kernel sum-of-squares scale; lm_head excluded; env `NANO_DECODER_NORMFOLD`) | KEEP (partial) | norm was ~10% of steady decoder time (25 calls/token); full fold passed subset but failed corpus gate (27/28, cmn flip) — excluding the argmax-sensitive lm_head fold restored 28/28 with gain retained; solo A/B both orderings decoder −2…−3% long clips, all exact; corpus RTFx 96.784 (28/28, cross-session aggregate within noise of E41) |
| E43 | Fused split-key decoder attention (block per (head,128-key chunk): warp-per-key scores, local softmax, split-key AV partials + tiny reduce kernel; env `NANO_DECODER_ATTN_FUSED`) | KEEP | decoder attention was 24–28% of steady decoder stage; prototype at real shapes (head_dim=128) ×0.37–0.50 vs 3-kernel parallel sequence, relRMS ~1.6e-07 (an initial dim=64 guard never fired in situ — caught by session profile, generalized to dim≤128); integrated session attn 56.6→27.3 ms, solo A/B both orderings decoder −12…−13% long clips incl. cmn, all exact; corpus RTFx 93.478 (28/28, slower-clock session) |
| E44 | Fused single-pass bias+SiLU (FFN) and bias+sigmoid-GLU (conv) kernels in resident encoder (env `NANO_ENCODER_FUSED_ELEM`) | KEEP | encoder elem scope pairs were the largest remaining encoder non-GEMM item (~7.8 ms/clip el); fused kernels replicate the exact two-kernel op order in one pass; solo A/B both orderings encoder −2…−6% long clips, decoder identical, all exact; corpus RTFx 97.265 (28/28) |
| E45 | Combined device log-Mel + resident frontend (cuFFT batched FFT, Lt filterbank GEMM, device log/normalize, D2D into resident encoder; env `NANO_DEVICE_LOGMEL`) | KEEP | prototype vs host reference relRMS 4e-07–1.5e-06 at 0.69–0.71 ms vs 7–14 ms host stage; integrated solo A/B both orderings features+encoder −5…−7% long clips, total −2…−3%, all exact incl. cmn (fr short clip regresses ~6 ms in encoder segment); corpus RTFx 109.104 (28/28), features share 0.3% |
| E46 | FP16 cross-KV fused decoder attention (one-time prompt conversion to FP16 KV; self-attention stays FP32; env `NANO_DECODER_ATTN_FP16KV`) | KEEP | cross KV streaming dominates fused-attention traffic at T≥315; prototype FP16-KV ×0.87 (cross315) / ×0.72 (cross650) vs FP32 fused2, relRMS 2.3e-04 (self170 slower — cross-only dispatch); integrated session attn 26.3→24.3 ms, solo A/B both orderings decoder pooled ×0.986–0.990 long clips, all exact; corpus RTFx 106.919 (28/28) |
| E47 | Q-norm/RoPE fusion into fused decoder attention phase-0 (lane-register transform for self rope + cross norm; env `NANO_DECODER_QFUSE`) | KEEP | eliminates Q-side qknorm launches (8/token); prototype vs separate-qknorm+fused2: self170 ×0.80–0.87, cross315 ×0.89–0.90, accuracy relRMS ~6e-08; integrated solo A/B both orderings decoder pooled ×0.959–0.971 all subset clips, all exact; corpus RTFx 108.197 (28/28) |
| E48 | Merged QKV + gate/up norm-folded GEMV launches (single warp kernel over concatenated segments; env `NANO_DECODER_MERGED_GEMV`) | KEEP | per-shape GEMV profile: gate/up folded is the largest GEMV total (~31 ms/clip el at 138 GB/s); prototype merged QKV ×0.83 / gate+up ×0.95 sync-timed with bitwise-identical outputs; integrated solo A/B both orderings decoder pooled ×0.975–0.982 all subset clips, all exact; corpus RTFx 108.646 (28/28) |
| E49 | Stabilized cuBLASLt timed-algo selection (warm-clock ramp + round-robin median-of-7 reps; env `NANO_LT_SELECT`) + online single-pass batched softmax (register-held elements, shared (max,sum) merge; env `NANO_ENCODER_SOFTMAX_ONLINE`) | KEEP | sequential timed selection at cold clocks systematically biases toward later algos (observed ±30% encoder swings across processes); modes 0/1/2 pooled within ~1.5% in a calm 9-process session — mode 2 kept as variance insurance at zero measured cost; online softmax re-gated on stabilized selection: solo A/B both orderings encoder pooled ×0.988–0.995, all exact; corpus RTFx 111.518 (28/28) |
| E50 | Cached per-layer tensor pointers in resident encoder loop (process-lifetime cache keyed by Model identity) | KEEP | post-E49 gap analysis: segment-event sums ≈98% of stage wall (idle gap ~2%, so graphs/persistent launches not justified); remaining host overhead was ~816 string-keyed model.get() lookups/clip — cached pointers give solo A/B both orderings encoder pooled ×0.989–0.998, all exact; corpus RTFx 112.35 (28/28) |
| — | KV-direct decoder appends (self K/V GEMV writes straight into cache rows, RoPE in place) | REJECT (measured neutral) | session copy category halves (7.1→3.7 ms el, calls 1700→340) but solo A/B both orderings pooled decoder medians neutral on stable clips (el ×0.996, ja ×1.004); append launches were already pipelined ahead — reverted, E44 stands |
| — | Encoder bias+residual fusion (down/out/pw2 bias folded into axpy residual kernels) | REJECT (measured neutral) | implemented in resident path with matched op order; solo A/B both orderings (5 reps, two sessions) pooled encoder ratios el ×1.004–1.13 (thermal-trend contaminated), ja/ko/cmn ×1.00–1.005 — expected ~1 ms/clip saving below A/B resolution; reverted, E44 stands |
| — | Fused-attention chunk-size variants (64/256 vs kept 128; adaptive dispatch) | REJECT (prototype + integrated neutral) | prototype at real dim=128 shapes: chunk64 ×0.89 cross315 / ×0.75 self170 / ×1.06 cross650, chunk256 slower everywhere; integrated adaptive (64 for len≤256) solo A/B both orderings pooled decoder ×0.987–1.002 — sync-timed prototype gains do not survive in-stream pipelining; reverted, kept chunk128 stands |
| — | cuBLASLt workspace preference tuning (32/128MB vs kept 8MB timed selection) | REJECT (prototype) | at gate/down/QKV shapes heuristic returns only 2–3 algos on TU117 regardless of workspace preference; interleaved best-algo timing pref32/pref128 ×1.00–1.18 vs baseline (neutral gate/classic, slower down/qkv) in two runs — no consistent >5% win, larger workspaces only cost VRAM; kept 8MB baseline stands |
| — | 2-warp-per-row i8 GEMV variants (block64/row smem-combined; 2-rows-per-block) | REJECT (prototype) | vs kept warp-per-row kernel at lm_head/down/3072×1024: ×1.03–1.11 slower at all shapes in two consistent runs, accuracy identical — warp-per-row's MLP/latency profile is already the local optimum among tested mappings; kept kernel stands |
| — | Norm-folded GEMV 4-accumulator sum-of-squares variant | REJECT (prototype) | ssq accumulation itself costs only 0.5–5% over the plain warp kernel; 4-accumulator ssq ×0.997–1.003 vs current single-accumulator at all shapes (two runs) — dependency chain hidden by occupancy; accuracy identical; kept kernel stands |
| — | Two-rows-per-warp i8 GEMV (plain + norm-folded, shared activation loads/ssq) | REJECT (prototype) | vs kept warp kernel at lm_head/down/QKV shapes: ×0.94–1.01 in two runs (only the tiny 1024×1024 shape gains ×0.83) — below the ≥15% gate; activation-load sharing is canceled by the second row's unpack/FMA work in the weight-streaming regime; accuracy identical; kept kernel stands |
| — | __ldg load path and 256-thread blocks for warp i8 GEMV | REJECT (prototype) | vs kept __ldcs warp kernel at lm_head/down/QKV shapes: __ldg ×1.00–1.07 and 256-thread blocks ×0.99–1.05 in two runs, accuracy identical — load path/block shape do not move the weight-streaming bound; kept kernel stands (post-E46 GEMV re-profile: 66–68% of steady decoder session) |
| — | Plain loads (no __ldcs) and 4-chunk software-preloaded weight loads for warp i8 GEMV | REJECT (prototype) | vs kept __ldcs warp kernel at lm_head/down/QKV shapes: plain loads ×1.00–1.07 and preload4 ×1.01–1.10 slower/neutral in two runs, accuracy identical — MLP is already sufficient at full occupancy; kept kernel stands |
| — | Persistent row-stride warp GEMV (fixed 128-block grid, warps loop over rows; plain + norm-folded) | REJECT (prototype) | vs kept warp kernels at lm_head/down/QKV shapes: ×1.01–1.04 slower in two runs, accuracy identical — block scheduling was not the limiter. Post-E48 per-shape GEMV profile: gate/up merged largest total (28.8 ms/clip el at 149 GB/s), lm_head 166 GB/s; warp-per-row __ldcs remains the local optimum across all variants tested |
| — | Online single-pass batched softmax (register-held elements, shared (max,sum) tree merge) | REJECT (integrated neutral) | kernel-level ×0.72 (T=315) / ×0.82 (T=650) vs 3-pass softmax, accuracy relRMS ~6e-08; integrated A/B inconclusive — Lt timed-selection variance (±30% encoder swings on el across processes) swamps the expected ~0.4% encoder effect; reverted, kept passes kernel stands. Superseded by E49 below after selection stabilization |
| — | Shared-memory activation staging in i8 GEMV (per-block staged x) | REJECT (prototype) | ×1.11–1.24 slower at down/lm_head/qkv shapes (staging pass + barrier + occupancy loss) |
| — | uint4 (16 B/lane) weight loads in i8 GEMV | REJECT (prototype) | ×1.54–1.74 slower at all shapes (register pressure from 16-wide activation vectors) |
| — | Separate rms-scale kernel + plain GEMV epilogue (replacing norm-folded ssq) | REJECT (prototype) | plain kernel alone ×0.94–0.97 vs norm-folded, but scale+plain pair ×1.02–1.12 slower net — extra launch/dependency gap exceeds ssq saving; block-shared ssq variant also ×1.02–1.03 slower (barrier cost) |
| — | Template-K constant-trip unroll of plain i8 GEMV (K=3072) | REJECT (integrated neutral) | bench ×0.979–0.984 on down (3 runs), neutral lm_head/gateup; integrated solo A/B both orderings decoder pooled ×0.998–1.002, all exact — reverted. Phase breakdown (event-amortized): weight-load-only ceiling 170 GB/s (down) / 185 GB/s (lm_head) vs full 156/153 — residual gap is unpack+activation work; warp-per-row __ldcs remains the local optimum across all variants tested |
| — | PRMT / magic-number int8→float unpack (magic-float, hybrid I2F.S8+magic, PRMT+I2F.S8, PRMT+magic) | REJECT (prototype) | bitwise-exact outputs at down/lm_head/gateup; timing ×0.991–1.004 vs kept kernel across two runs (within noise, below the 5% segment gate) — kept shift+I2F.S8 sequence already emits efficient SASS; unpack encoding is not the limiter |
| — | Split-K i8 GEMV (atomic / workspace+reduce) and register-capped occupancy variants | REJECT (prototype) | limiter ablations: issue-only stream is 19% (down) / 35% (lm_head) of kernel time; pure weight-streaming flat vs warp count (170/169/168 GB/s for split 1/2/4); --maxrregcount 40/32 monotonically slower (158→139→127 GB/s); split-K full kernels ×1.10–1.19 slower. Limiter is dependent consumption on the DRAM stream. Encoder GEMM shapes track the square reference in-session; sustained clocks are power-capped (~1900 GFLOPS sustained square vs 2927–3136 burst), so part of the nominal peak gap is not software-addressable |
| — | Shape-specialized custom SGEMM for encoder shapes (128×64 tiles, float4 staging, split-K variants) | REJECT (prototype, below gate) | sustained ceiling measured by polling: ~1605–1620 MHz at the 49 W cap (3318 GFLOPS capped-clock peak; corpus median 1500 MHz / 3072 peak). Prototype (correct vs CPU, maxrel ~1e-6) ties best Lt at 650×2304×768 gate/up (1596 vs 1582 GFLOPS, ×0.991) but loses at 315×2304×768 (×1.19 vs Lt split-K 1819) and 650×768×2304 (×1.10 vs 1726); no ≥5% segment win. Runtime's E49 timed selection already picks the best Lt algo per shape; sustained throughput is power-capped |
| — | Warp-per-row fused encoder AV (head_dim=96; 1-row, 2-row and float4-chunk variants) | REJECT (prototype) | bitwise-exact vs library; sustained timing ×2.25–3.64 slower than library strided-batched AV at T=650 (best variant 584 vs 1313 GFLOPS) and T=315 (584 vs 1483) — far above every custom AV form tried combined with the library's 1313–1483 sustained GFLOPS; no integration justified |
| — | Int4 group-64 lm_head warp GEMV (packed nibbles, half i8 traffic) | REJECT (prototype) | ×2.89–2.91 slower than kept i8 warp at (16384,1024) despite halved traffic (unpack-bound), and accuracy fails: relRMS 0.100 vs FP32 reference with 12/64 argmax flips (i8: 0.0055, 0 flips) — corpus exactness would fail; kept i8 lm_head stands |
| — | Direct conv0 kernel (thread-per-(t,f) register-mel v1; shared-weight-tile v2) replacing im2col+LtGEMM | REJECT (prototype) | exact math (relRMS 0) but ×24.5 (v1) / ×9.6 (v2) slower than im2col+LtTN at the conv0 shape in two runs — no weight reuse; a competitive version is a full tiled-GEMM rewrite (see custom SGEMM rejections). Post-E46 integrated profile confirms main GEMMs at the 2927–3136 GF ceiling band; remaining sub-ceiling shapes (conv0 K=9, proj3/6, filterbank, prompt M=6) are each <1% of total time |
| — | Warp-batch i8 GEMV for M=6 prompt projections (warp per output row, 6 activation rows share weight loads/unpack) | REJECT (prototype) | vs Lt TN FP32 at prompt shapes (3072×1024, 1024×1024, 1024×3072, 512×1024): ×0.90–1.02 neutral in two runs, accuracy relRMS 0.0055 vs SGEMM — compute-bound on unpack+6×FMA per weight element, no traffic win materializes at M=6; kept Lt GEMM prompt path stands |
| — | Manual split-K cuBLASLt decomposition (K/2, K/3 with beta accumulation) | REJECT (prototype) | interleaved best-algo timing at gate/down/QKV/classic shapes: split2 ×1.02–1.06 and split3 ×1.04–1.12 slower than single-call timed Lt in three runs, accuracy exact (relRMS ≤3.7e-06) — extra passes re-read/write the output matrix; heuristic split-K algos already covered by timed selection; kept single-call stands |
| — | Custom batched AV kernel for encoder attention (thread-per-output-element, K-loop in registers) | REJECT (prototype) | vs batched Lt AV at T=315/650: ×4.4/×3.4 slower (392–402 vs 1341–1778 GFLOPS) in two runs, exact math — 8-row query tiles re-read V ~79×; competitive tiling converges to the already-rejected flash/custom-GEMM designs; kept batched Lt stands. Post-E46 re-profile: remaining segments are at ceilings or ≤1% each |
| — | Register-blocked tiled encoder AV kernel (64-row tiles, shared K/V staging, 4×4 microtiles) | REJECT (prototype) | vs batched Lt AV at T=315/650: ×1.51/×1.14 slower (1175–1179 vs 1339–1771 GFLOPS) in two runs, exact math — tiling closes most of the naive-AV gap but shared-load instruction count still loses to Lt register tiling; kept batched Lt stands |
| — | Frontend-resident `pre_encode` (D2D into `enc_x`, no host round-trip) | REJECT (measured neutral) | implemented with separate env toggle and fallback; solo A/B both orderings (5 reps, block residency on in both arms) pooled encoder medians identical (el 0.1065 vs 0.1065 s); removed round-trip bounded at ~0.3 ms/clip (~0.3% of encoder), below A/B resolution — reverted, E41 stands |
| — | Fused flash-style single-kernel attention (warp-per-query-row, shared K/V tiles, online softmax) | REJECT (prototype) | vs batched Lt chain at boosted clocks: 2.1× slower at T=125, 3.7× at T=313, 3.5× at T=626 (333–361 GFLOPS vs batched picks 1420–2170 GFLOPS), two consistent runs; accuracy relRMS 3–5e-07 at T=313/626; per-key warp shuffle reductions + redundant expf dominate — custom kernel cannot approach cuBLASLt batched-GEMM tiling on TU117; kept batched Lt stands |
| — | Properly tiled flash attention (16-row query tiles, shared K/V staging, lane-per-key scores, online softmax) | REJECT (prototype) | vs batched Lt chain at T=313/626: ×2.28–2.31 / ×2.13–2.20 slower (536–583 GFLOPS) in two runs, accuracy relRMS 2.4–3.6e-07 — improves naive flash ~1.6× but shared-load instruction count still dominates vs Lt register tiling; kept batched Lt stands |
| — | DP4A int8×int8 decoder GEMV (per-group/per-vector activation quantization, standalone quantize kernels) | REJECT (prototype) | cold interleaved at boosted clocks (two consistent runs): kernel-only ×1.01–1.06 slower than kept i8g64 at K=1024 shapes incl. lm_head, ×0.95 at down shape — erased by +4.4–6.4 µs quantize per call (×1.09–1.38 all shapes); __dp4a throughput on TU117 is the bottleneck vs shift-unpack FMAs; accuracy relRMS 0.0075–0.0078 (g64) / 0.0092–0.0095 (row) vs i8g64 0.0054 — fails both speed and accuracy gates; kept i8g64 stands |
| — | Persistent cuBLASLt descriptors for `sgemm_tn` sites; NN layout for small frontend GEMMs | REJECT (measured) | integrated per-shape event profile (medians): gate/up 3136 GF, QKV 3039, attn proj 2927, conv pw1 2974 GFLOPS — already at/above the NN micro-benchmark ceiling, no gap to close; per-call descriptor+layout create/destroy measures 0.08 µs (ceiling ~0.06 ms/clip); frontend NN slower at mel conv0 (×1.05) and only ×0.96 at proj3/proj6 (~0.07 ms/clip total) — all below gate; no runtime change |
| — | Decoder-session batched token readback (device gather + async KV appends) | REJECT | solo A/B both orderings decoder stage neutral-to-slower (fr +8%, others ~0–2%); host launches already run ahead of execution, sync removal gains nothing |
| — | CUDA-graph decoder session (persistent buffers, per-pos graphs) | REJECT | after fixing cross-length graph-key bug, decoder times identical to batched/direct session — launch overhead already hidden by async pipelining; complexity/risk not justified |
| — | Custom tiled SGEMM (128×128 tiles, packed-B, double-buffered smem) | REJECT (prototype) | gate shape close to Lt (1591 vs 1682 GF) but QKV 5% behind SGEMM and down-projection 2.1x behind Lt-best (2371 GF); v2 float4/register-double-buffer iteration spilled to local memory (149 GF); v3 (BM64, fully-unrolled frags, boundary reload) correct but gate 1377 / down 1388 GF still behind Lt — custom route closed |
| — | Warp-specialized SGEMM (producer/consumer warps, 3-stage smem ring) | REJECT (prototype) | correct vs SGEMM; gate 1410 GF (ties SGEMM, −19% vs Lt-best 1742), down 1161 GF (−51% vs Lt-best 2371); TU117 lacks cp.async/mbarrier for true async specialization |
| — | Custom fused gate+up+SiLU GEMM (shared A frags, in-register epilogue) | REJECT (prototype) | correct vs SGEMM+bias/SiLU reference; 893–904 GF vs Lt×2 1451–1654 GF at gate shape — 1.6–1.8x slower despite saved epilogue passes |
| — | cuBLASLt BIAS epilogue for FFN gate/up + down | REJECT (prototype) | no SILU epilogue exists on this CUDA/cuBLASLt; BIAS epilogue gateup segment 0.96x best-run (inconsistent), down 1.015x — below 10% segment gate; current Lt+bias+silu sequence stands |
| — | Split-K UINT4-load decoder GEMV variant | REJECT (prototype) | cold interleaved 1.0–1.8x slower than kept split-K128 at all decoder shapes; kept split-K128 (E32) stands. NN layout separately confirmed best at QKV/attn/down shapes (2124–2823 GF vs TN 1602–1977) |
| — | Fused-QKV panel GEMM (concatenated packed weights) | REJECT | prototype 0.87–1.01x vs separate at M=313 (inconsistent); integrated interleaved A/B encoder ratios 0.87–1.04 mixed signs — theoretical ceiling ~1.7% encoder, below noise floor; reverted |
| — | Parallel-softmax encoder attention (full-T scores + one region/layer) | REJECT | attn-only prototype 0.48–0.67x but integrated interleaved A/B encoder ratios 0.94–1.25 mixed — prototype win does not transfer (region overheads, full-T GEMM shapes); reverted. (Correct online-flash variant later kept as E28) |
| — | q8_0_4x8-style repacked vec-dot GEMM (K=3072 down-projection) | REJECT (prototype) | cold interleaved at M=313: 3.3–4.2x slower than SGEMM (18 ms vs 4.3–5.6 ms; hsum-per-block overhead); panel8 neutral (1.04–1.09x), panel16 (0.76–0.96x) already integration-rejected for short-clip layout regression |
| E17 | Device KV-cache decoder attention | REJECT | totals 0.960–1.054 mixed; long clips only, reverted |
| E20–E22 | Warp/full-session/bit-matching device decoder variants | REJECT | slower at token shapes; exactness diverges from host path by token ~24–41, reverted |
| — | Packed blocked Q8 large-M GEMM prototype | REJECT (prototype) | 35–37 GFLOPS vs SGEMM 334–533 at encoder shapes (9–14x slower) |
| — | Int8xint8 packed GEMM prototype (sign-transform dot) | REJECT (prototype) | 27–29 GFLOPS single-thread, 169–188 GFLOPS at 6 threads vs SGEMM 438–460 at encoder shapes (2.4–15.7x slower depending on normalization) |
| — | Panel-packed register-blocked int8xint8 prototype (2x8 tile) | REJECT (prototype) | 139–150 GFLOPS vs SGEMM 233–247 in same run at encoder shapes (1.6–1.8x slower) |
| — | Panel-packed 4x4 microkernel prototype (packed B panels, cold-weight protocol) | REJECT (prototype) | 124–137 GFLOPS vs cold SGEMM 236–269 at 6 threads (1.8–2.2x slower) |
| — | Panel-packed 4x8 prototype with activation panels | REJECT (prototype) | 127–180 GFLOPS vs cold SGEMM 403–432 at encoder shapes (2.2–3.4x slower) |
| — | Panel-packed 2x8 per-row-scale prototype (packed once, cold protocol) | REJECT (prototype) | 197–344 GFLOPS vs cold SGEMM 290–452 at encoder shapes (1.3–2.3x slower) |
| — | Panel-packed 4x8 register-blocked prototype (packed B panels, cold protocol) | REJECT (prototype) | 97–126 GFLOPS vs cold SGEMM 346–373 at encoder shapes (2.7–3.9x slower) |
| — | Panel-packed 1x8 int8 prototype (packed B panels, cold protocol) | REJECT (prototype) | 89–161 GFLOPS vs cold SGEMM 243–400 at encoder shapes (2.4–2.9x slower) |
| — | Pre-transposed SGEMM weights / batched gate-up GEMM | REJECT (prototype) | layout ratios 0.97–1.05 neutral; batched pair about 2x slower |

Supporting measurements: thread sweep (6 threads best; per-shape
threading not pursued), GPU softmax prototype (1.39–1.46x slower than
CPU including transfers — rejected under host-resident flow), naive
blocked Q8 large-M GEMM prototype (3–30x slower than OpenBLAS —
rejected).

## Ceilings (measured hardware rates)

- CPU triad bandwidth 13.6 GB/s (single-channel-class), CPU SGEMM
  4096³ FP32 about 306 GFLOPS.
- GPU device-to-device copy about 84.9 GB/s, GPU FP32 SGEMM about
  2.05 TFLOPS. An FP16 GemmEx microbenchmark returned an anomalously
  low figure and is excluded from ceiling use; the runtime bypasses
  that path for multi-row GEMMs (E11).
- Decoder streaming ceiling: about 45 tok/s at FP32 weights (CPU),
  about 562 tok/s at FP16 weights (GPU). Achieved on the parity
  fixture: CPU about 66% of ceiling, GPU about 40% (token counts
  estimated from word counts; approximate).
- Encoder compute: about 30% of measured CPU SGEMM peak and about 5%
  of measured GPU FP32 SGEMM peak at fixture shapes — host naive loops
  and small-matrix overheads dominate the gap.

## Substages (env-gated profiler, `NANO_PROFILE_SUBSTAGE=1`)

Encoder split on representative clips: feed-forward about 51–55%,
attention about 22–27% (projections about 16%, scores/softmax/output
core about 4% short-clip rising with frame count), convolution module
about 11%, subsampling frontend about 11%. Corpus stage shares for
the final CPU binary: decoder about 55%, encoder about 44%. For the
CUDA binary: encoder about 77%, decoder about 22%.

## Quality gates

- Stage parity vs independent torch reference: PASS (mel, encoder,
  CTC state, boundary state) for the FP32-SGEMM configuration; the
  kept E24 panel path deviates by design (see Limitations).
- Corpus exact-match: 28/28 clips on every measured rep for final CPU
  (group-64 Q8 + E24 panel) and final CUDA binaries.
- Timestamp modes: smoke-verified on the pinned fixture (CTC timing,
  boundary timing, and forced alignment all return aligned chunks).
  Human-annotated timing accuracy remains unverified; cross-system
  agreement exists only for the CrispASR baseline.

## Footprint and dependencies

- CPU binary 677,456 bytes; CUDA binary 717,112 bytes.
- CPU runtime links system OpenBLAS, libsndfile, samplerate, FFTW3f,
  ICU, and nlohmann-json (header). No GGML. No no-BLAS fallback.
- Resident host weights after FP32 expansion: about 1.74 GiB.
  Group-64 Q8 decoder cache adds about 75 MB on first use; E24 panel
  caches add int8 panel copies of multi-row weights (built lazily,
  several hundred MB resident over a corpus run).
  CUDA device weights: FP32 GEMM cache for multi-row tensors plus
  FP16 matvec cache for single-row tensors (about 151 MB measured
  for the matvec subset); dual-process interleaved GPU runs exceed
  4 GiB VRAM and are not supported.

## Qualification

Clean-tree builds from recorded pins, re-run on the final source
(commit `9ab72ef`): CPU default configure (Release, Q8 ON) and
CUDA default configure (`NANO_CUDA=ON`, FP32 GEMM default ON, Q8 ON).
Clean CPU binary passes parity (all stages) and interleaved A/B
against the previous best binary at 6 measured reps with ratios
0.845–1.066 across clips (equality within noise under sustained
thermal load, package temperatures 91–100 °C recorded per sample).
Clean CUDA binary passes fixture smoke and produced a full-corpus
record (28/28 exact; aggregate RTFx 31.706 in the throttled
qualification session versus 34.510 in the earlier session —
cross-session aggregates carry clock-state variance, within-run
interleaved ratios are the primary evidence).

## Remaining bottleneck and next workstream

The encoder. Feed-forward GEMMs (OpenBLAS FP32 at small M on CPU;
cuBLAS FP32 inside device-resident modules on GPU) plus host loops
(norms, RoPE, residuals, depthwise, softmax) bound both lanes.
Stage absolutes from the corpus records put the GPU encoder at a
per-clip median ratio of about 0.52 versus the CPU encoder and the
GPU decoder at about 0.18 before device residency. E13 removed
per-linear host round-trips inside every FFN module, and E14
extended device residency across attention (norm, QKV, QK-norm/RoPE,
scores, softmax, output) and convolution (norm, pointwise, sigmoid
GLU, depthwise+BN+SiLU, pointwise) modules, and E16 extended device
residency across the subsampling frontend. Remaining host-side
costs are inter-module residual copies on host, the host prompt
prefill step, and the decoder's host fallback path; the CPU counterpart gaps are a packed
blocked quantized GEMM for large-M shapes (eleven prototype generations
measured — nine sign-transform/activation-quantized variants all at
least 1.3x slower than OpenBLAS SGEMM at matched thread counts, then a
4x8 float-accumulator variant at 1.10–1.16x slower and the kept 8x8
float-accumulator variant of E24 winning at M=125) and further loop
fusion in feed-forward/attention epilogues. At M=618 the panel
variants still lose to SGEMM on the K=3072 shape (MB-outer ordering
1.10x slower), so large-M linears remain SGEMM-bound. Both gaps are
scoped in `docs/profile-analysis.md`.

Decoder-stage substage profile (worst short clip): FFN matvecs
~41%, self-attention block ~28%, cross block ~17%, logits matvec
~12%; attention/RMS/RoPE/SiLU loops together ~0.4%. The CPU decoder
is therefore int8-matvec-throughput bound, not host-loop bound, and
two kernel variants aimed at it (scoped simd reductions, row-blocked
matvec) measured null-to-slower under interleaved A/B despite
favorable hot-loop prototypes. CrispASR per-op profiling
(CRISPASR_SCHED_PROFILE=1) on the worst clips shows its remaining
edge distributed across repacked QKV/FFN GEMMs at skinny shapes
(flash-attn itself is only ~2% of its total); no single op
dominates the residual ~6% aggregate gap.

**CPU plateau verdict (recorded, partially lifted by E24):** the CPU
encoder GEMM path was at a measured plateau on OpenBLAS FP32 SGEMM;
eleven quantized generations were prototyped, nine
sign-transform variants and every layout/thread variant
(pre-transposed weights, batched GEMM, SMT threads, AVX2 codegen,
fast-math) measured neutral or slower, and the float-accumulator
panel program (E24) finally beat cold SGEMM at M=125 shapes and is
kept under corpus/mode exactness gates (strict FP32 parity recorded
as failing, see Limitations); E24b extends its dispatch to M≤512 for
K≤1024 linears (gate/up and attention projections on long clips).
Remaining SGEMM-bound shapes are FFN down-projection (K=3072) above
M=256 and any M>512, where panel variants measured neutral-to-slower
than SGEMM; prototypes and measurements preserved under
`benchmarks/prototypes/`.

## Session plateau summary

The session reached the goal prompt's plateau condition: after the
last kept improvements (E19 on CPU; E13/E14/E16 on GPU), every
further distinct hypothesis tested was rejected on evidence —
codegen/threads/layouts neutral, fast-math parity-failed, four
device-decoder designs exactness- or speed-rejected, and nine
quantized large-M GEMM prototype generations slower than OpenBLAS.
The plateau was then partially lifted by two later keeps: E23
(device decoder session, CUDA corpus 40.563) and E24/E24b (panel
GEMM CPU linears, dispatch extended to M≤512 for K≤1024; CPU corpus
11.355; E26/E27 then narrowed the same-session gap to ~1.13x and
finally aggregate parity, 12.535). Final verified configuration:
fresh default builds pass mode smokes; corpus records CPU RTFx
12.535 (latest bracket session) and CUDA RTFx 40.563,
both 28/28 exact. Remaining CPU headroom is the K=3072 down-projection
at large M and any M>512 shapes, scoped in the bottleneck section
above.

## Limitations

- Single machine, single pinned corpus for native exactness claims;
  synthetic-data corpus native runs are not recorded.
- Cross-run aggregate comparisons carry clock-state variance;
  within-run interleaved ratios are primary evidence.
- Timestamp quality against human labels is unverified.
- GPU measurements are single-process serialized (VRAM constraint).
- FP16 GemmEx anomaly unresolved (bypassed, not understood).
- E24 panel GEMM deviates from strict FP32 stage parity by design
  (int8 encoder weights): encoder relative RMS 0.010, cosine
  0.99995023 vs the torch reference on the parity fixture (gate
  5e-4 / 0.999999; re-measured on the E27 binary, panel-off passes
  all stages at ~1e-6). This deviation is explicitly re-gated on
  corpus/mode evidence rather than strict stage parity: 28/28
  text exact in every corpus run since E24; boundary/CTC/forced
  outputs bit-identical vs FP32-path controls on checked clips
  except the long Japanese clip's boundary shifts ≤1 frame on 4
  endpoints and forced shifts ≤2 frames (0.16 s) on 9 endpoints,
  with within-80/160 ms agreement fractions unchanged at 1.0;
  fixture transcript exact on both paths. Tighter-margin held-out
  audio could in principle flip tokens. The panel cache build
  also costs about 11 s per fresh process (amortized by resident
  warm-up). Quantified tradeoff (measured): group-32 panel
  quantization only improves encoder rel RMS to 0.0087 (still
  17x over gate, no speed change) — int8 weight quantization
  cannot reach 5e-4; restoring strict parity via the FP32
  fallback costs ~15-25% CPU speed on a corpus subset. The
  kept configuration therefore explicitly retains the re-gated
  deviation. Final decision (user-accepted): this deviation is
  accepted as the final state — restoring strict parity would
  cost ~15-25% CPU speed (quantified, Entry 66) with no
  corpus/mode quality gain measured. Superseded by later
  directive (Entry 72): strict FP32 parity is now the default
  CPU configuration (panel tiers opt-in via NANO_PANEL=1);
  fresh fixture passes all stages at ~1e-6 rel RMS, and the
  measured restoration cost on a corpus subset is ~13%
  aggregate CPU speed.

## Current packed Q8 release qualification

The opt-in packed CUDA Q8 path and the newer individual-clip screens
are documented separately in [Entry 150](cuda-q8-150.md) and
[the batch-one validation follow-up](packed-q8-b1-followup.md). Current
stock packed-Q8 verbatim output matches 26/28 official reference transcripts
on the pinned fixtures. Scratch cache-sharing, cache-quantization and
batch-one ablations did not alter the shipped implementation.
