# Optimization results and attribution

[README](../README.md) · [Benchmark protocol](benchmarks.md) · [Full experiment ledger](final-report.md) · [Packed Q8 design](cuda-q8-150.md)

## Current cumulative CUDA-core optimization

![SM75 packed Q8 paired results](assets/matched-throughput.svg)

The current SM75 opt-in chain combines exact warp softmax, four/eight-row tiled encoder projections, decoder normalization and cache/attention changes, guarded GELU, grouped prompt and shape dispatch. The latest matched full 28-clip wall throughput is **149.87× → 179.52× (+19.78%)**; the last eight-row step **225.31× → 239.14× (+6.14%)** on a three-clip screen. All stock outputs matched. See [current measurements and limits](cuda-attention96-experiment.md), [raw protocol](benchmarks.md) and [branch audit](branch-audit.md).

The records below are historical and preserve their own configurations. Percentages use different baselines, so they are not additive with these measurements.

## Recorded historical headline values

| Path | Benchmark | RTFx | Exactness |
|---|---|---:|---|
| CPU E27, opt-in panel tier (representative bracket) | 28 clips, text only, 6 threads | 12.535× | 28/28 |
| CUDA E50 checkpoint path | same 28 clips and mode, 6 host threads | 112.35× | 28/28 |
| Packed CUDA Q8 E151 | one 25.68 s English clip, boundary, 1 host thread | 200.71× | text + 41 saved intervals |

![Historical checkpoint throughput and separate 200.71× packed Q8 result](assets/checkpoint-throughput.svg)

CPU E27's other serialized brackets ranged from 11.198× to 14.405×; later E28 opt-in corpus brackets measured [12.399×](../benchmarks/runs/native/native-pinned-cpu-flash-samesession.jsonl) and [10.742×](../benchmarks/runs/native/native-pinned-cpu-flash-samesession2.jsonl), both 28/28. E29 restored strict FP32-stage parity as the default (panel off); its matched subset total was 7.494 s versus 6.627 s with panels enabled, not a new full-corpus record. See [Entry 72](../progress.md#entry-72--qb128kb128-rejected-strict-fp32-parity-restored-as-default-e29). E27 is not the current default CPU timing.

## Wall-time accounting

Each row uses the actual median-wall sample per corpus clip (3 warm repeats), or averages the two middle wall samples for E151 (6 warm repeats). Residual is measured wall minus recorded stage sums. CPU/CUDA corpus rows aggregate 488.4 s of audio; E151 uses 25.68 s.

![Encoder, decoder, frontend and alignment shares of measured wall time](assets/runtime-latency-accounting.svg)

| Run (unit for timings) | Audio (s) | Wall | Read | Features | Encoder | Decoder | Alignment | Residual | RTFx |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E27 CPU (s) | 488.400 | 38.963 | 0.019 | 0.177 | 26.892 | 11.870 | 0.000 | 0.005 | 12.535 |
| E50 CUDA (s) | 488.400 | 4.347 | 0.015 | 0.016 | 2.335 | 1.977 | 0.000 | 0.005 | 112.350 |
| E151 packed (ms) | 25.680 | 127.944 | 0.940 | 0.768 | 73.602 | 51.458 | 1.026 | 0.151 | 200.713 |

Raw [E27](../benchmarks/runs/native/native-pinned-cpu-gateup-samesession.jsonl), [E50](../benchmarks/runs/native/native-pinned-cuda-ptrcache.jsonl), [E151](../benchmarks/runs/native/cuda-q8-151.jsonl). Host stage clocks can include preceding asynchronous GPU work; this is wall accounting, not kernel profiling.

## CPU contributions

Interleaved A/B on matched public text-only subsets, 6 threads. Each reduction = 100 × (1 − Σ candidate per-clip median wall / Σ control per-clip median wall). Per-clip range shows variability. All included timed texts exact. Effects have different baselines and subsets; **not additive**. E5 asset caching was neutral and retained; no measurable wall contribution assigned.

![Measured CPU optimization contributions](assets/cpu-optimization-contributions.svg)

| Entry | Change | Clips | Control → candidate wall (s) | Reduction | Per-clip range | Raw A/B |
|---|---|---:|---:|---:|---:|---|
| E1 | Single-row SGEMV | 4 | 40.1960 → 35.6330 | +11.35% | +7.27%…+15.48% | [ab-e1-subset](../benchmarks/runs/native/ab-e1-subset.jsonl) |
| E2 | Release build | 4 | 31.5837 → 11.6247 | +63.19% | +58.40%…+64.92% | [ab-e2-subset](../benchmarks/runs/native/ab-e2-subset.jsonl) |
| E6 | Vectorized exp | 4 | 9.9308 → 9.2837 | +6.52% | +1.57%…+9.05% | [ab-e6-subset](../benchmarks/runs/native/ab-e6-subset.jsonl) |
| E7 | Depthwise + vector SiLU | 4 | 8.6526 → 8.0088 | +7.44% | +4.80%…+10.92% | [ab-e7-subset](../benchmarks/runs/native/ab-e7-subset.jsonl) |
| E9 | Group-64 int8 matvec | 4 | 11.6086 → 9.5388 | +17.83% | +14.33%…+22.05% | [ab-q8g-subset](../benchmarks/runs/native/ab-q8g-subset.jsonl) |
| E19 | Int8 × int8 decoder matvec | 4 | 8.7975 → 8.0324 | +8.70% | -1.86%…+16.30% | [ab-e19-subset](../benchmarks/runs/native/ab-e19-subset.jsonl) |
| E24 | 8×8 panel GEMM (opt-in tier) | 6 | 12.6953 → 12.6428 | +0.41% | -9.86%…+19.03% | [ab-cpu-e19-vs-panel](../benchmarks/runs/native/ab-cpu-e19-vs-panel.jsonl) |
| E24b | Extended panels vs E19 | 5 | 10.7674 → 9.9889 | +7.23% | -1.75%…+19.47% | [ab-cpu-e19-vs-panel2](../benchmarks/runs/native/ab-cpu-e19-vs-panel2.jsonl) |
| E26 | Parallel row-split decoder matvec | 5 | 9.7216 → 7.7560 | +20.22% | +12.75%…+27.65% | [ab-cpu-parmv](../benchmarks/runs/native/ab-cpu-parmv.jsonl) |
| E27 | Fused gate/up + SiLU | 5 | 8.9816 → 8.3388 | +7.16% | +5.42%…+10.87% | [ab-cpu-e26-vs-gateup](../benchmarks/runs/native/ab-cpu-e26-vs-gateup.jsonl) |
| E28 | Online-softmax encoder attention | 4 | 8.0504 → 6.4637 | +19.71% | +15.63%…+29.10% | [ab-cpu-e27-vs-flash](../benchmarks/runs/native/ab-cpu-e27-vs-flash.jsonl) |

Observed **28-clip checkpoint session aggregates** (not causal increments): initial 2.109× → E2 Release 5.101× → E6 vector exp 6.335× → E7 depthwise 6.953× → E9 group-64 7.382× → E19 int8×int8 8.426× → E24 panels 10.242× / E24b extended 11.355× → E26 parallel matvec 10.596× → E27 representative 12.535× → E28 10.742/12.399×. Clock variation explains nonmonotonic session results; E24b A/B includes panels relative to E19, not another E24 gain. [Full raw record list](final-report.md#headline-numbers-pinned-28-clip-corpus-text-only-6-threads).

Later [Entry 143](cpu-weight-packing.md) parallelized first-use Q8 packing: one boundary-timed clip first wall 4.327 → 3.541 s; no demonstrated warm gain. [Entry 144](cpu-grouped-q8.md) grouped projections did not complete the required native performance comparison. No speed assigned.

## CUDA contributions (checkpoint path)

GTX 1650 Ti, 6 host threads, matched text-only subsets. Amber: back-to-back solo comparisons (dual process exceeds 4 GB VRAM). Teal: both orders, pool warm samples per clip then apply identical formula. Positive reduction means lower wall latency; all included texts match official reference. E49 measures softmax only with stabilized selection, not independent selection uplift. The tiny E50 wall difference is neutral. E37 batched Lt attention and E42 partial RMSNorm folding showed stage-local effects (encoder −1–3% and decoder −2–3%, respectively, on long clips); E42 excluded the accuracy-sensitive logits projection. No additional wall-time increment is assigned here.

![Measured CUDA optimization contributions](assets/cuda-optimization-contributions.svg)

| Entry | Change | Clips | Control → candidate wall (s) | Reduction | Per-clip range | Raw A/B |
|---|---|---:|---:|---:|---:|---|
| E11 | FP32 GEMM vs FP16 GemmEx | 4 | 5.8410 → 3.4211 | +41.43% | +38.03%…+46.36% | [A1](../benchmarks/runs/native/ab-cuda-fp16-solo.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-fp32-solo.jsonl) |
| E13 | Device-resident FFN | 4 | 3.6232 → 2.7817 | +23.22% | +18.69%…+26.38% | [A1](../benchmarks/runs/native/ab-cuda-fp32-solo2.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-ff-solo.jsonl) |
| E14 | Device attention + convolution | 4 | 2.7817 → 1.8827 | +32.32% | +22.31%…+39.22% | [A1](../benchmarks/runs/native/ab-cuda-ff-solo.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-enc-solo.jsonl) |
| E16 | Device subsampling frontend | 4 | 1.9077 → 1.7824 | +6.57% | -3.27%…+14.27% | [A1](../benchmarks/runs/native/ab-cuda-front-ctrl.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-front-solo.jsonl) |
| E23 | Resident decoder session | 4 | 1.6561 → 1.6428 | +0.80% | -1.07%…+1.61% | [A1](../benchmarks/runs/native/ab-cuda-front-solo4.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-dec5-solo.jsonl) |
| E30 | Timed cuBLASLt selection | 4 | 2.4661 → 2.3892 | +3.12% | +1.44%…+5.08% | [A1](../benchmarks/runs/native/ab-cuda-lt-off.jsonl) [A2](../benchmarks/runs/native/ab-cuda-lt-off2.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-lt-on.jsonl) [B2](../benchmarks/runs/native/ab-cuda-lt-on2.jsonl) |
| E31 | Frontend/conv shape fix | 4 | 2.0956 → 1.6257 | +22.42% | +18.95%…+24.38% | [A1](../benchmarks/runs/native/ab-cuda-shapefix-ctrl.jsonl) [A2](../benchmarks/runs/native/ab-cuda-shapefix-ctrl2.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-shapefix-fix.jsonl) [B2](../benchmarks/runs/native/ab-cuda-shapefix-fix2.jsonl) |
| E32 | Split-K decoder GEMV | 4 | 1.6456 → 1.6215 | +1.46% | -0.72%…+1.75% | [A1](../benchmarks/runs/native/ab-cuda-splitk-ctrl1.jsonl) [A2](../benchmarks/runs/native/ab-cuda-splitk-ctrl2.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-splitk1.jsonl) [B2](../benchmarks/runs/native/ab-cuda-splitk2.jsonl) |
| E33 | Parallel decoder attention | 4 | 1.6071 → 1.3846 | +13.85% | +4.96%…+18.47% | [A1](../benchmarks/runs/native/ab-cuda-attnpar-ctrl1.jsonl) [A2](../benchmarks/runs/native/ab-cuda-attnpar-ctrl2.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-attnpar1.jsonl) [B2](../benchmarks/runs/native/ab-cuda-attnpar2.jsonl) |
| E34 | Parallel decoder norms | 4 | 1.4016 → 1.3434 | +4.15% | +1.60%…+5.71% | [A1](../benchmarks/runs/native/ab-cuda-normpar-ctrl1.jsonl) [A2](../benchmarks/runs/native/ab-cuda-normpar-ctrl2.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-normpar1.jsonl) [B2](../benchmarks/runs/native/ab-cuda-normpar2.jsonl) |
| E35 | NN layout / FFN gate-up | 4 | 1.3446 → 1.2755 | +5.14% | +0.38%…+8.64% | [A1](../benchmarks/runs/native/ab-cuda-nn-ctrl1.jsonl) [A2](../benchmarks/runs/native/ab-cuda-nn-ctrl2.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-nn1.jsonl) [B2](../benchmarks/runs/native/ab-cuda-nn2.jsonl) |
| E36 | NN layout / remaining sites | 4 | 1.2738 → 1.2317 | +3.31% | -4.90%…+5.80% | [A1](../benchmarks/runs/native/ab-cuda-nnall-ctrl1.jsonl) [A2](../benchmarks/runs/native/ab-cuda-nnall-ctrl2.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-nnall1.jsonl) [B2](../benchmarks/runs/native/ab-cuda-nnall2.jsonl) |
| E38 | Group-64 int8 decoder GEMV | 4 | 1.2057 → 1.1149 | +7.53% | +6.11%…+9.62% | [A1](../benchmarks/runs/native/ab-cuda-i8-offa.jsonl) [A2](../benchmarks/runs/native/ab-cuda-i8-offb.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-i8-ona.jsonl) [B2](../benchmarks/runs/native/ab-cuda-i8-onb.jsonl) |
| E39 | Pinned copy staging | 4 | 1.1141 → 1.1079 | +0.55% | -9.25%…+1.97% | [A1](../benchmarks/runs/native/ab-cuda-pinned-offa.jsonl) [A2](../benchmarks/runs/native/ab-cuda-pinned-offb.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-pinned-ona.jsonl) [B2](../benchmarks/runs/native/ab-cuda-pinned-onb.jsonl) |
| E40 | Warp-per-row int8 GEMV | 4 | 1.1085 → 1.0607 | +4.32% | -5.40%…+7.11% | [A1](../benchmarks/runs/native/ab-cuda-i8warp-pina.jsonl) [A2](../benchmarks/runs/native/ab-cuda-i8warp-pinb.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-i8warp-a.jsonl) [B2](../benchmarks/runs/native/ab-cuda-i8warp-b.jsonl) |
| E41 | Resident 24-block encoder | 4 | 1.0280 → 0.9007 | +12.39% | +4.72%…+15.28% | [A1](../benchmarks/runs/native/ab-cuda-devenc-offa.jsonl) [A2](../benchmarks/runs/native/ab-cuda-devenc-offb.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-devenc-ona.jsonl) [B2](../benchmarks/runs/native/ab-cuda-devenc-onb.jsonl) |
| E43 | Fused split-key decoder attention | 5 | 1.2179 → 1.1411 | +6.31% | -1.53%…+10.13% | [A1](../benchmarks/runs/native/ab-cuda-attnfused-offa.jsonl) [A2](../benchmarks/runs/native/ab-cuda-attnfused-offb.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-attnfused-ona.jsonl) [B2](../benchmarks/runs/native/ab-cuda-attnfused-onb.jsonl) |
| E44 | Fused encoder bias/activation | 5 | 1.1260 → 1.1202 | +0.51% | -5.00%…+4.02% | [A1](../benchmarks/runs/native/ab-cuda-fusedelem-offa.jsonl) [A2](../benchmarks/runs/native/ab-cuda-fusedelem-offb.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-fusedelem-ona.jsonl) [B2](../benchmarks/runs/native/ab-cuda-fusedelem-onb.jsonl) |
| E45 | Device log-Mel + frontend | 5 | 1.0310 → 1.0130 | +1.74% | -4.67%…+3.05% | [A1](../benchmarks/runs/native/ab-cuda-logmel-offa.jsonl) [A2](../benchmarks/runs/native/ab-cuda-logmel-offb.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-logmel-ona.jsonl) [B2](../benchmarks/runs/native/ab-cuda-logmel-onb.jsonl) |
| E46 | FP16 cross-KV attention | 5 | 1.0234 → 1.0196 | +0.37% | -5.73%…+1.40% | [A1](../benchmarks/runs/native/ab-cuda-attnfp16-offa.jsonl) [A2](../benchmarks/runs/native/ab-cuda-attnfp16-offb.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-attnfp16-ona.jsonl) [B2](../benchmarks/runs/native/ab-cuda-attnfp16-onb.jsonl) |
| E47 | Fuse Q norm / RoPE | 5 | 1.0196 → 1.0019 | +1.74% | +0.58%…+2.44% | [A1](../benchmarks/runs/native/ab-cuda-qfuse-offa.jsonl) [A2](../benchmarks/runs/native/ab-cuda-qfuse-offb.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-qfuse-ona.jsonl) [B2](../benchmarks/runs/native/ab-cuda-qfuse-onb.jsonl) |
| E48 | Merge decoder GEMV launches | 5 | 1.0120 → 0.9996 | +1.22% | -0.03%…+3.84% | [A1](../benchmarks/runs/native/ab-cuda-mergedgemv-offa.jsonl) [A2](../benchmarks/runs/native/ab-cuda-mergedgemv-offb.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-mergedgemv-ona.jsonl) [B2](../benchmarks/runs/native/ab-cuda-mergedgemv-onb.jsonl) |
| E49 | Online softmax (stabilized Lt) | 4 | 0.9199 → 0.9157 | +0.45% | -0.67%…+1.28% | [A1](../benchmarks/runs/native/ab-cuda-softmax2-offa.jsonl) [A2](../benchmarks/runs/native/ab-cuda-softmax2-offb.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-softmax2-ona.jsonl) [B2](../benchmarks/runs/native/ab-cuda-softmax2-onb.jsonl) |
| E50 | Cache encoder tensor pointers | 4 | 0.9007 → 0.9009 | -0.02% | -1.35%…+0.44% | [A1](../benchmarks/runs/native/ab-cuda-ptrcache-lta.jsonl) [A2](../benchmarks/runs/native/ab-cuda-ptrcache-ltb.jsonl) → [B1](../benchmarks/runs/native/ab-cuda-ptrcache-pta.jsonl) [B2](../benchmarks/runs/native/ab-cuda-ptrcache-ptb.jsonl) |

Observed **28-clip checkpoint session aggregates**: E11 FP32 GEMM 18.937×; E13 FFN 23.931×; E14 attention/convolution 33.349×; E16 frontend 34.510×; E23 decoder residency 40.563×; E31 shape fix 56.545×; E35 NN layout 70.213×; E38 int8 GEMV 77.165×; E41 resident encoder 98.163×; E45 log-Mel 109.104×; E49 selection/softmax 111.518×; E50 pointers 112.35×. [All historical runs and stage-specific results](final-report.md).

### Boundary-timing work (later checkpoint path; single clip)

| Entry | Matched experiment | Warm wall median | RTFx |
|---|---|---:|---:|
| [145](gpu-screen-145.md) | Device five-tap expansion | 272.240 → 256.667 ms | 94.33 → 100.05× |
| [146](cuda-boundary-146.md) | Both expansion and resident chain vs both disabled | 271.817 → 233.475 ms | 94.48 → 109.99× |
| [148](cuda-boundary-overlap-148.md) | Warm CPU/GPU overlap, enabled vs disabled | see linked record | 110.743 → 113.783× |

Entry 146 includes Entry 145; do not add them. Entry 147 correction and Entry 149 cache-write work lack isolated valid speed measurements.

## Packed CUDA Q8: reaching 200.71×

![E150 versus E151 sequential candidate screens, separate from checkpoint corpus data](assets/packed-q8-candidate-screens.svg)

| Screen (same 25.68 s English boundary fixture, 1 host thread) | Warm n | Median wall | RTFx |
|---|---:|---:|---:|
| E150 packed engine | 4 | 132.150 ms | 194.32× |
| E151 final-layer prompt K/V-only | 6 | 127.944 ms | 200.71× |

[Raw E150/E151 candidate screens](../benchmarks/runs/native/cuda-q8-151.jsonl). These were sequential candidate-only screens; encoder variation prevents a causal 194.32→200.71× claim for prompt pruning.

| Packed-engine mechanism | Measured or structural account |
|---|---|
| Preserve source Q8 codes/scales; one packed GPU allocation | 335 Q8 matrices; 447.58 MiB packed allocation vs 1,685 MiB FP32 expansion of those matrices. Not total VRAM. |
| Fused gate/up and SiLU + packing | 284,000,256 logical bytes of gate/up writes removed over 48 FFNs on 321-frame fixture. |
| Depthwise output + quantization fused | 47,333,376 logical FP32 bytes of writes/reads removed. |
| Device encoder → decoder handoff | 1,972,224 logical host round-trip bytes removed. |
| Resident decoder prompt/cross-KV, graph replay, token bursts | Generic matrix calls 55→10 in pinned diagnostic; dispatch counts, not latency or executed graph kernel counts. |
| E151 final-layer prompt pruning | Skip unused last-layer query/downstream work for forced prompt positions. Candidate screen above; isolated latency gain unproven. |

Source: [Entry 150 design and counters](cuda-q8-150.md), [raw diagnostic](../benchmarks/runs/native/cuda-q8-150.json), [Entry 151](../progress.md#entry-151--single-pass-q8-throughput-and-exactness-screen). Logical byte savings are not observed bus traffic and cannot be converted into an additive RTFx breakdown.

Separate [packed corpus screen](packed-q8-b1-followup.md): 26/28 official transcript matches. E152 scratch-only KV sharing, independent INT8 KV compression, V-load skipping and vocabulary reduction did not establish a promoted latency win. The later [SM75 paired packed-Q8 corpus](cuda-attention96-experiment.md) establishes full-corpus throughput for the experimental branch, not these historical single-clip variants. A fresh strict-default CPU corpus result remains separate.
