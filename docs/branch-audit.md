# Branch audit & integration readiness

[Home](../README.md) · [Benchmarks](benchmarks.md) · [Latest SM75 experiment](cuda-attention96-experiment.md) · [Known issues](repository-audit.md)

**Snapshot: 31 December 2026.** The later [CUDA portability branch](cuda-portability.md) supersedes this snapshot only for its device-selection and qualified-default changes. This audit distinguishes committed runtime changes, evidence-only commits, experimental alternatives and open release gates. It describes the local graph, not a merged or released build.

> **Recommendation:** preserve the tested CUDA chain as one opt-in improvement, integrate the safety fixes exactly once, and qualify the CPU alternatives independently. Do not sum incompatible benchmark results.

## At a glance

![Current local integration readiness: tested CUDA opt-in, pending CPU gates, safety and benchmark tooling, rejected alternatives](assets/branch-readiness.svg)

| Workstream | Evidence | Readiness |
|---|---|---|
| SM75 CUDA cumulative optimization | **+19.78%** warm wall throughput on a matched 28-clip run; exact stock output | Tested, opt-in; awaiting integration |
| CPU cache lifetime and shape guards | Local native no-weight regression and safety CI branches | Safety integration candidate; preserve dirty changes |
| Paired benchmark harness | Fail-closed, used for matched CUDA runs | Tooling integration candidate |
| CPU direct source-Q8 | Up to **65.9% lower** peak RSS in the corpus check; 28/28 official text, but boundary differences | Experimental, not a default |
| Exact CPU SIMD quantizer | Standalone exactness and **4.98×** isolated cloud micro-screen; incomplete native gate | Experimental; finish local qualification |
| Independent INT8 cross-attention cache | Exact stock corpus output, smaller cache, neutral latency | Memory-only candidate, not a speed win |
| Long-file memory, official transcript and timestamp quality | Outstanding gates | Open |

## Branch map

The common integration reference is `main` at `4766317`, which contains the committed packed-Q8 runtime and historical benchmark documentation. Local `main` and its cached `origin/main` reference agreed at the time of the audit; this does not establish live remote state.

| Local branch and tip | Relationship and decision |
|---|---|
| `wip/cuda-attention96-online` · `4173c8b` | Cumulative CUDA chain; runtime tip `ce69e04`, followed by evidence/documentation. Selected for this documentation snapshot. |
| `tooling/cuda-batch1-harness` · `d7ef317` | Independent branch from `4766317`; matched benchmark tooling. |
| `fix/cpu-cache-safety-local` · `08c23ea` | Local CPU weight-cache lifetime and shape guards with native regression test. |
| `audit/native-safety-ci` · `6c7990a` | Includes `08c23ea` and a no-weight CI workflow. |
| `audit/native-safety` · `5dec5bf` | Earlier safety WIP from `9e8f41a`; superseded as an integration candidate by the later safety/CI chain. Do not apply both. |
| `wip/cpu-packed-q8-native` · `34d6fca` | Direct CPU source-Q8 experiment on top of `08c23ea`; distinct backend. |
| `wip/cpu-packed-u7-encoder` · `b268c0e` | Descends from `34d6fca`; biased U7 variant failed transcript quality. Keep the evidence, not the variant. |
| `wip/cpu-q8-exact-validation` · `04108f7` | Native validation of exact SIMD on legacy quantization; includes an equivalent cache-safety patch (`0ce29ed`). |
| `wip/cpu-q8-exact-runtime` · `82c6a54` | Intermediate runtime opt-in; already in `04108f7`. |
| `experiment/cpu-q8-exact-quantize` · `96c1216` | Standalone SIMD test/prototype; already in `04108f7`. |
| `wip/cpu-encoder-ffn-validation` · `e94f94a` | Local FP32 FFN/GEMM alternatives: no material native throughput gain. |
| `wip/cpu-encoder-ffn-joined` · `204cd48` | Earlier joined-FFN branch; already in `e94f94a`. Not another independent speed gain. |

Historical `backup/*` and original publication branches are preservation references, not integration candidates.

## CUDA: one cumulative result

The following commits are already in the selected branch's ancestry:

| Commit | Purpose |
|---|---|
| `3aa3dcc` | Opt-in warp softmax, four-row Q8 projection packing and decoder normalization |
| `5d95a6d` | Operator checks, first matched 28-clip packed measurements |
| `5684e1a` | Short-context cache writes, self-attention and checked boundary GELU |
| `6d7b614` | Reuse projections across the forced prompt prefix; occupancy tuning |
| `7bf29bb` | Select 32-row projection tiles for partial blocks and check grouped prompt graph |
| `ce69e04` | Four-warp tile reuses weights across two activation quads, preserving packed codes and accumulation order |
| `4173c8b` | Records measurements, correctness checks, hardware controls and rejected designs |

| Matched run | Control | Candidate | Relative warm wall throughput |
|---|---:|---:|---:|
| Three clips: `7bf29bb` vs `ce69e04` | 225.31× | 239.14× | +6.14% |
| Full 28: `4766317` vs `7bf29bb` | 164.79× | 183.15× | +11.14% |
| Full 28: `4766317` vs `ce69e04` | 149.87× | **179.52×** | **+19.78%** |

All full-corpus timed outputs matched stock. The final build passed stock text and interval comparisons across text-only, boundary, CTC and supplied-transcript modes. Both stock and candidate produced **26/28** exact official texts and only **1/28** exact complete official boundary lists; stock parity is not independent timestamp accuracy.

The final full-corpus session ran at a median 1,350 MHz GPU SM clock versus 1,560 MHz in the previous full-corpus session. Hence a lower absolute result of 179.52× vs 183.15× does not establish a regression; compare matched arms within each session. Historical results near 210× used the single English clip; neither those nor three-clip screens establish full-corpus performance.

Build with `-DNANO_CUDA_SM75_EXPERIMENT=ON` and select `NANO_CUDA_SM75=1` for the **already combined** path. Individual selectors (`r4`, `warp`, `norm`, `self`, `gelu`, `prompt`, `proj`) are ablations, not switches whose savings can be added. Stock remains the default.

Evidence: [latest experiment and reproducibility instructions](cuda-attention96-experiment.md), [paired three-clip record](../benchmarks/runs/native/attention96/followup/wide-screen.jsonl), [full 28-clip record](../benchmarks/runs/native/attention96/followup/wide28.jsonl), [full output parity](../benchmarks/runs/native/attention96/followup/parity-wide28.jsonl).

## CPU: independently selectable paths

These alternatives change different weight/data paths. Their performance percentages neither add to the CUDA result nor necessarily add to each other.

| Local experimental path | Recorded results | Promotion gate |
|---|---|---|
| Direct source-Q8, `34d6fca` | Four-clip warm boundary RTFx: 15.46× stock → 17.30× full. Text: 16.42× → 18.23×. | Thermal variation limits causal speed claims; boundary preservation differs on the full corpus. |
| Hybrid source-Q8, same commit | 28/28 official text; complete stock word lists 26/28, max boundary difference 90 ms. | Full CTC, forced-alignment and long-file gates absent. |
| Full source-Q8, same commit | 28/28 official text; complete stock word lists 20/28, max boundary difference 240 ms. Peak RSS 2,001 → 682 MiB. | Approximate quantized encoder activations; quality and all-mode gates incomplete. |
| Exact SIMD legacy quantization, `04108f7` | 4.98× isolated quantizer screen on cloud AVX2; full-checkpoint cloud boundary gate 28/28, CTC only 3/28. | No local matched ASR speed result; finish CTC, text-only and forced gates; separate cold/warm timing. |
| FP32 FFN/GEMM variants, `e94f94a` | Exact scratch-reuse variant's small speed changes fell within drift; joined alternative showed intermediate numeric drift. | No measured material benefit; do not promote. |
| U7 encoder activation, `b268c0e` | Small timing gain but failed text quality. | Rejected. |

The direct backend uses its own group-32 source codes and scales and bypasses the legacy group-64 quantizer on direct weights. Its option `NANO_CPU_PACKED_Q8` is compiled only in CPU-only builds (neither CUDA nor Vulkan). Runtime `--cpu-q8 PACK --cpu-q8-mode reference|hybrid|full` is mutually exclusive with `--cuda-q8 PACK`. The legacy SIMD flag `NANO_CPU_Q8_SIMD_QUANTIZE=1` is not an acceleration switch for the direct path.

The CPU experimental evidence is preserved on its own local branches. To read it without switching the active checkout:

```bash
git show 34d6fca:docs/cpu-packed-q8-native-experiment.md
git show 04108f7:docs/cpu-exact-native-validation-partial.md
git show e94f94a:docs/cpu-encoder-ffn-results-local.md
git show b268c0e:docs/cpu-packed-u7-encoder-experiment.md
```

These commit references are local evidence, not links to published releases.

## Integration constraints and sequence

The selected CUDA chain and CPU branches share an ancestor but use different runtime paths. They are not a proven combined build. The working main checkout also contained local edits to `native/nano/CMakeLists.txt`, `native/nano/model.cpp`, and `native/nano/cuda.cmake`, plus untracked CI, test and implementation-spec files.

| Overlap | Required handling |
|---|---|
| Main's CPU cache guards in CMake/model code | Equivalent to the `08c23ea` patch; retain once, not twice. Preserve the existing untracked regression test. |
| Main's CUDA required-library check and CUDA branch's build selector | Both touch `native/nano/cuda.cmake`; explicitly reconcile the two changes in an integration branch. |
| Source-Q8 and exact SIMD CPU branches | Both touch CMake, model code and the native safety test; consolidate the safeguards and keep dispatch paths distinct. |
| Harness and CUDA chain | Independent tooling; overlapping benchmark documentation needs one consistent methodology. |
| INT8 cross-cache and latest CUDA runtime | Would touch cache layout, allocation and decoder graph assumptions; no current combined implementation or test. |

A staged integration plan:

1. Leave dirty main and other worktrees intact. Start a clean integration branch and preserve the recorded tested ancestry.
2. Reconcile cache lifetime/shape and CUDA dependency safety fixes; add the no-weight test/CI gate once.
3. Integrate the entire validated CUDA chain, and the paired harness, keeping stock behavior as default. Compile-check both experiment-off and experiment-on; confirm effective selector, matched native output on the pinned 28 clips, and same-session timing. Recheck representative graph reuse, boundary/CTC/forced requests, and memory/error behavior where the integration changes them.
4. Keep CPU SIMD and source-Q8 alternatives in a separate qualification lane. Test local exactness, cold versus warm timings, full corpus across modes and long input. Never silently promote a timestamp-changing variant.
5. Publish only measured claims after these gates. No merger, default flip or remote publication is implied by this audit.

## Remaining optimization queue

**Decoder throughput:** on the final packed CUDA run the decoder accounts for about 60% of wall time. Generated-token projections logically read 80.2 MB per step. The independent streaming control measured 179.2 GB/s, versus roughly 531.5 µs summed projection medians (150.9 GB/s equivalent). These are logical bytes and kernel durations, not measured physical DRAM throughput or a guaranteed speed ceiling. Gated projection and vocabulary head are already near the control bandwidth. A materially different reuse mechanism, or a genuinely cheap draft verified by exact greedy decoding, is more promising than another small launch tweak.

**Rejected or memory-only work:** independent INT8 cross-cache reduced 8.000 → 4.125 MiB (complete decoder arena 22.362 → 18.487 MiB); 28/28 stock parity, neutral latency. Only revisit for memory pressure. Naive layer-shared cache failed all four representative text/interval comparisons; V-load threshold and exact vocabulary top-1 were neutral/worse. Custom AV/online attention, taller 128-row tiles and cross-attention V-prefetch were slower on relevant shapes. The CTC draft saw **0/667** correct next-token proposals; reject that predictor rather than integrating speculative execution. See [packed-Q8 follow-up](packed-q8-b1-followup.md) and [SM75 experiment](cuda-attention96-experiment.md#remaining-bottleneck).

**Correctness and memory:** official French and Mandarin text mismatches remain, as does official boundary-accuracy qualification. Whole-file PCM retains about 220 MiB per hour before other buffers and alignment features. The latest branch has 35-second and 51.36-second cases, not a measured one-hour memory gate. Long-input bounded host memory and incremental alignment are still separate engineering opportunities.

---

All runtime and benchmark results above are historical verified records from the branch evidence. The documentation audit itself did not rerun model inference or promote experimental code.
