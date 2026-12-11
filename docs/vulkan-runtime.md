# Vulkan runtime

Experimental Vulkan compute lane for the native Nano runtime
(`--device vulkan`). It is an alternative backend next to the CPU and
CUDA lanes, selected at build time with `-DNANO_VULKAN=ON`. The goal is
a Vulkan engine whose speed is comparable to the CUDA lane; parity is
**not yet demonstrated** — see Measured results.

## Build and run

```bash
cmake -S native/nano -B build/nano-vulkan -G Ninja -DNANO_VULKAN=ON
cmake --build build/nano-vulkan -j

./build/nano-vulkan/nano --device vulkan --threads 6 meeting.wav
./build/nano-vulkan/nano --device vulkan --threads 6 --timestamps boundary meeting.wav
./build/nano-vulkan/nano --device vulkan --threads 6 --jsonl   # resident server mode
```

The lane is inert unless `--device vulkan` selects it. Weights used by
Vulkan linears are transposed once and cached in device-local memory;
activations use persistent grow-only buffers. Drivers without a
suitable compute device fall back to the CPU path.

## Runtime toggles

| Variable | Effect |
|---|---|
| `NANO_VULKAN_KERNEL=tiled\|tiled32\|rb\|wtile` | SGEMM kernel override (default: auto by K) |
| `NANO_VULKAN_GEMV_WARP=0` | Use block-per-row GEMV instead of warp-per-row |
| `NANO_VULKAN_GEMV_MULTI=0` | Disable merged QKV/gate-up GEMV groups in the decoder |
| `NANO_VULKAN_FUSED_GATEUP=0` | Disable fused gate+up GEMM in FFNs |
| `NANO_VULKAN_DEVLOCAL_ACT=1` | Device-local activations in standalone GEMM (default off; measured neutral) |
| `NANO_VULKAN_RESIDENT=0` | Disable the resident encoder loop |

## Dispatch architecture

`linear()` routes by shape when the Vulkan device is selected:

| Case | Path |
|---|---|
| rows == 1, K ≥ 1024, K % 64 == 0 | int8 GEMV (warp-per-row default) |
| rows ≥ 8 | Tiled SGEMM on transposed device-local weights |
| everything else | CPU (SGEMM/SGEMV/Q8 matvec) |

Encoder modules have device-resident variants that keep the activation
state in one device buffer across all 24 blocks:

```text
pre_encode (host) ─► enc_load ─┬─ FFN (norm → fused gate+up → down → residual+bias)
                               ├─ attention (norm → QKV → qk-norm+RoPE →
                               │            scores → softmax → AV → out → residual)
                               ├─ convolution (norm → pointwise1 → sigmoid-GLU →
                               │               depthwise+BN+SiLU → pointwise2 → residual)
                               └─ FFN ─► … ×24 ─► snapshot / final norm
snapshots only at CTC (layer 8) and boundary (layer 18) layers, plus final
```

The decoder still runs its token loop on the host (norms, attention,
residuals); its projections and lm_head use the int8 GEMV lane, with
QKV and gate/up groups merged into single submissions.

## Kernels

| Shader | Role |
|---|---|
| `sgemm_tiled.comp` (BK16) / `sgemm_tiled32.comp` (BK32) | Default SGEMMs (auto by K) |
| `sgemm.comp` (register-blocked 64-tile) | Env-selectable; measured slower, not default |
| `sgemm_wtile.comp` | Env-selectable warp-tile; measured slower, not default |
| `gate_up_silu.comp` | Fused gate+up GEMM with bias+SiLU epilogue |
| `rms_norm.comp` | One workgroup per row, shared-tree reduction |
| `bias_silu_mul.comp` / `sigmoid_mul.comp` | Fused elementwise epilogues |
| `depthwise_bn.comp` | Depthwise conv + folded BN + SiLU |
| `qk_norm_rope.comp` | Q/K norm + RoPE; K written transposed, Q pre-scaled by 1/√96 |
| `softmax_rows.comp` | Row softmax (max/sum reductions in shared memory) |
| `copy_strided.comp` | Head-major ↔ natural layout transposes |
| `residual_add.comp` | `state += scale * (upd + bias)` in place |
| `gemv_i8.comp` / `gemv_warp.comp` | int8 group-64 GEMV (block-per-row / warp-per-row) |

All SPIR-V is precompiled and embedded (`*_spv.h` next to each `.comp`);
regenerate with `glslc` as noted in each header.

## Measured results

Microbench (interleaved same-session medians; see
`benchmarks/prototypes/vulkan_sgemm_test.cpp`):

| Shape | tiled16 | tiled32 | rb-64 | warp-tile |
|---|---|---|---|---|
| 650×2304×768 (gate/up) | 79 GFLOPS | **88 GFLOPS** | 55 GFLOPS | 49 GFLOPS |
| 315×768×2304 (down-proj) | **145–156 GFLOPS** | 126–161 GFLOPS | 90–141 GFLOPS | 128 GFLOPS |

Pinned 28-clip corpus aggregates (text mode; cross-session values vary
with clocks/load — same-session ratios are the reliable signal):

| Milestone | RTFx | Exact |
|---|---|---|
| Tiled SGEMM lane (Entry 130) | 5.814 | 28/28 |
| + resident FFN (Entry 132) | 8.774 | 28/28 |
| + resident convolution (Entry 133) | 9.086 | 28/28 |
| + int8 decoder GEMV (Entry 134) | 9.833 | 28/28 |
| + fused gate+up (Entry 136) | 10.506 | 28/28 |

Reference tiers on the same corpus: CPU optimized ≈ 12.535 (same-session
bracket), recorded CrispASR Vulkan ≈ 25.68, CUDA lane 112.35. Exactness
has held at every milestone; speed parity has not.

## Iteration protocol

- Iterate on **one long clip** (el, resident JSONL steady-state medians)
  plus the GEMM/GEMV microbenchmarks. No full-corpus runs until a
  remarkable speed jump is demonstrated; corpus is a milestone check.
- One GPU process at a time; check load/RAM before timed runs. This
  machine has shown OOM kills under memory pressure — keep resident
  buffers grow-only and bounded.
- Proposal queue and agent findings: [`vulkan-optimization-queue.md`](vulkan-optimization-queue.md),
  [`vulkan-opt/`](vulkan-opt/). Experiment log: [`../progress.md`](../progress.md)
  Entries 129+.

## Known limitations

- Decoder attention, norms, and residuals still run on the host; only
  projections/lm_head use the Vulkan GEMV lane.
- Module submissions are synchronous (one fence wait per module/GEMM
  group); async submission is queued behind resident-state completion.
- Activation buffers in module paths are host-visible (device-local is
  opt-in and measured neutral so far); weights are device-local.
- FP16 storage is not used in the default path (exactness-first).
