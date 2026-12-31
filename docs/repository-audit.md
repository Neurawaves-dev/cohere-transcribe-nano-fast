# Repository audit — historical issue inventory

[Current branch audit](branch-audit.md) · [Source map](README.md) · [Benchmark procedure](benchmarks.md) · [GitHub issues](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/issues)

**Issue snapshot: 2026-12-30.** This is the historical issue inventory, not a live remote status check. The isolated local SM75 branch has newer performance, parity, CPU-safety and tooling evidence; see the [current branch audit](branch-audit.md) for what is still waiting and what has been verified. No changes have been published by the documentation audit.

Reviewed 2026-12-30. Baseline `a151ca1`; UI/tooling update published in [`9e8f41a`](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/commit/9e8f41a457cd991bf4dce4aa6818273274194fd1).

| Issue | Priority | Status / remaining gate |
|---|---|---|
| [#1 · CPU weight cache](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/issues/1#issuecomment-8222777318) | P1 | Local guard + regression draft; unbuilt. Transient tensor reuse and flattened panel-width correctness. |
| [#2 · Vulkan state/fallback](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/issues/2) | P1 | Gate KV uploads/reads; invalidate failed or stale uploads; report effective backend. Static review, not a reproduced failure. |
| [#3 · Packed Q8 parity](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/issues/3) | P1 | 26/28 official text matches. Packed harness helpers tested; full corpus rerun pending. |
| [#4 · Long-file RAM](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/issues/4) | P2 | Whole-file PCM and retained alignment state. Profile RSS/VRAM by duration and timing mode. |
| [#5 · Benchmark tooling](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/issues/5#issuecomment-8222777915) | P2 | No-clobber packer, first/warm timing and packed harness published; 7 unit tests passed. Weighted native run and dedicated screen output handling pending. |
| [#6 · Build/CI](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/issues/6#issuecomment-8222778516) | P2 | Local CTest/CI draft; GitHub workflow push blocked by missing OAuth `workflow` scope. No native build/test. CUDA build changes unvalidated. |
| [#7 · Studio](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/issues/7#issuecomment-8222779230) | P2 | Theme/tachometer/progress/cancellation update published; 10 UI tests passed. Native phase reporting and UI modularity pending. |

Issues were open at the recorded snapshot. Acceptance criteria and subsequent remote status are in the linked issues.

## Earlier optimization queue

1. Close P1 correctness gates.
2. Profile current packed B=1 (per-stage and wall, cold/warm, controlled clocks).
3. Target measured launch, transfer, arithmetic or bandwidth bottlenecks; same-session A/B with output parity.
4. Validate CPU separately; only then assess concurrent throughput.

Rejected or scratch-only: direct last-layer/pairwise KV sharing, independent INT8 cache (neutral latency), V-load threshold, alternate vocabulary top-1. [Evidence](packed-q8-b1-followup.md).
