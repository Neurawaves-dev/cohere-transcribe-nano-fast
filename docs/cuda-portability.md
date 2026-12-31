# NVIDIA CUDA portability and default selection

[Setup](getting-started.md) · [Architecture](README.md) · [Benchmarks](benchmarks.md) · [SM75 optimization record](cuda-attention96-experiment.md)

Nano's native packed Q8_0 backend is no longer locked to one NVIDIA product name. Device eligibility, executable code availability and optimization qualification are separate checks.

## Compatibility and qualification

| Device | Baseline capability policy | Automatic packed kernel selection |
|---|---|---|
| GTX 1650 Ti (SM75) | Compatible and locally exercised | **Optimized** combined CUDA bundle |
| Tesla T4 (SM75) | [Native 28-clip explicit optimizer qualification](t4-qualification.md) | **Optimized** combined CUDA-core bundle (host policy verified) |
| Other SM75, including RTX 20 | Eligible; requires native qualification | Stock; explicitly opt into the experiment |
| SM80/86/87/89 (Ampere/Ada family) | Eligible; requires native qualification | Stock; explicitly opt into the experiment |
| SM90 and newer, including SM120 | Eligible if toolchain and driver support the code | Stock; explicitly opt into the experiment |
| Below SM75, prohibited compute mode or inadequate launch resources | Rejected | None |

The conservative capability floor is compute capability 7.5, a 32-thread warp, 1,024 maximum threads/block, at least 16 KiB shared memory/block and a usable compute mode. This floor is a tested host-policy rule, **not** proof that every eligible GPU, driver and available-memory configuration executes the model.

The optimized default qualification list is intentionally narrow: the previously measured GTX 1650 Ti and T4 combined CUDA-core kernels. The exact device name is used only for that qualification, **not** to exclude other NVIDIA devices. Extend the list after native exact-output checks and matched performance evidence on the new device. The stock packed baseline preserves the existing CUDA-core DP4A kernels and FP32 cuBLAS/cuBLASLt arithmetic choices; no new Tensor Core or reduced-precision route is enabled. The vendor library retains its own internal algorithm selection. These are not universal TF32 or Tensor Core performance claims.

## Build: native code and PTX

A compact default emits a native SM75 cubin and compute75 PTX. The latter is forward-compatible with devices of equal or greater compute capability if the installed driver can JIT the PTX and the CUDA libraries support the device. This avoids compiling every architecture. See the official [NVIDIA CUDA platform compatibility description](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html) and [CMake CUDA_ARCHITECTURES property](https://cmake.org/cmake/help/latest/prop_tgt/CUDA_ARCHITECTURES.html).

```bash
cmake -S native/nano -B build/nano-portable -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DNANO_CUDA=ON -DNANO_CUDA_FP32=ON -DNANO_VULKAN=OFF \
  -DNANO_CPU_GROUPED_Q8=OFF
cmake --build build/nano-portable --target nano -j1
```

Use a separate build directory to override targets: `-DCMAKE_CUDA_ARCHITECTURES=86` emits SM86 native code plus compute86 PTX, whereas `86-real;86-virtual` requests the same forms explicitly. `CUDAARCHS=89` on initial configure is also respected; an explicit/cache `CMAKE_CUDA_ARCHITECTURES` takes precedence. A binary built only for a newer real architecture cannot run on Turing. Use explicit numeric targets ≥75 supported by your installed toolchain; CUDA 13.4 was used here. See [setup](getting-started.md#packed-cuda-q8) for dependencies and pack provenance.

To build stock-only, add `-DNANO_CUDA_SM75_EXPERIMENT=OFF`. The default build includes the experimental kernels, but qualification and the runtime selector govern dispatch.

## Choose the device and policy

Use CUDA's device-visibility mechanism, then select a **visible ordinal**, not a physical GPU index:

```bash
PACK=build/nano-q8/nano-q8.safetensors

# Auto: optimized on qualified GTX 1650 Ti/T4, stock on other eligible devices.
OPENBLAS_NUM_THREADS=1 ./build/nano-portable/nano \
  --device cuda --threads 1 --cuda-q8 "$PACK" \
  --language en --mode verbatim --timing boundary input.wav

# Explicit visible device selection, stock control.
CUDA_VISIBLE_DEVICES=2,0 NANO_CUDA_DEVICE=0 NANO_CUDA_SM75=0 \
  ./build/nano-portable/nano --device cuda --threads 1 --cuda-q8 "$PACK" \
  --language en --mode verbatim --timing boundary input.wav

# Explicit experimental bundle on the chosen compatible but unqualified GPU.
NANO_CUDA_DEVICE=0 NANO_CUDA_SM75=1 \
  ./build/nano-portable/nano --device cuda --threads 1 --cuda-q8 "$PACK" \
  --language en --mode verbatim --timing boundary input.wav
```

The middle example deliberately demonstrates remapping: physical device 2 becomes visible ordinal 0. Adapt the visibility list to the hardware. With no explicit ordinal, a single compatible visible device is selected; multiple compatible devices are ambiguous and fail with instructions to select one. Invalid, invisible and incompatible requested devices produce errors. The runtime probes a native kernel image and reports build/driver incompatibility before loading weights.

| `NANO_CUDA_SM75` | Behavior |
|---|---|
| unset / `auto` | Combined optimized on the qualified GTX 1650 Ti or T4; stock otherwise |
| `0` / `stock` | Explicit stock control |
| `1` / `all` / `full` | Explicit combined experimental path; unqualified hardware is identified |
| `r4`, `warp`, `norm`, `self`, `gelu`, `prompt`, `proj` | Individual diagnostic modes, not additive |
| unknown | Explicit error; no silent request substitution |

If the optimized kernels were not compiled, a requested experimental mode resolves to stock with an explanation. The model/weights and graph configuration stay fixed for the life of the resident process. The stderr `CUDA selected device=` line reports actual name, visible ordinal, compute capability, free/total VRAM, compiled bundle, requested/effective policy and reason; subsequent `CUDA SM75 requested=` counters confirm whether packed experimental kernels actually ran. There is no implicit cross-device migration.

## Validation and limits

Run the deterministic host selector tests (no CUDA installation needed for these tests):

```bash
g++ -std=c++17 -Wall -Wextra -Werror benchmarks/prototypes/cuda_policy_test.cpp \
  -o /tmp/nano-cuda-policy-test && /tmp/nano-cuda-policy-test
```

For the qualified GTX 1650 Ti, reuse the public pinned corpus and existing compatible pack in the native gate:

```bash
python3 -B benchmarks/prototypes/check_sm75.py --auto-gate \
  --asset-root /path/to/staged-checkout --pack /path/to/nano-q8.safetensors \
  --binary "$PWD/build/nano-portable/nano" --output outputs/auto-gate.jsonl
```

The gate compares automatic versus explicit stock output through native resident JSONL and progress, including all 28 boundary clips plus focused text, CTC, forced alignment and resident shape/error checks. The host tests simulate representative SM75/80/86/89/90/120, unsupported and multi-device cases; they do not establish real hardware performance.

| Qualification check (31 Dec 2026) | Observed result |
|---|---|
| Host-only device and mode policy tests | PASS, C++17 with warnings as errors |
| CMake default and architecture overrides | PASS: 75 native + PTX; explicit 86-real/virtual and environment 89 honored |
| CUDA 13.4/GCC 15 native build | PASS; `cuobjdump` confirmed SM75 cubin plus PTX |
| Second architecture source build | PASS: full CUDA translation unit compiled to SM86 cubin; not linked or executed on SM86 |
| Actual GTX 1650 Ti automatic vs explicit stock on pinned assets | **38/38 identical** native responses; **28/28** boundary stock parity, 26/28 official decoded texts (unchanged) |
| Actual invisible CUDA ordinal | Rejected before model output |

No new throughput claim is inferred from this correctness gate. The two packed workloads used the same verified pack and public fixture hashes. A separate [real T4 qualification](t4-qualification.md) now verifies the explicit combined CUDA-core route: 340 responses exact stock and +7.50% matched warm wall throughput. The product-qualified automatic selection is host-tested, not a new actual T4 auto-mode measurement. No Ampere/Ada/Hopper/Blackwell runtime or Tensor Core path is qualified for automatic optimized selection. A [separate T4 Tensor Core experiment](t4-qualification.md#tensor-core-experiment-executed-but-slower) verified actual executed INT8 instructions but regressed the same-pack one-clip screen by 13.92%; the experiment is outside main and was not promoted.

Pack allocations and bounded per-chunk decoder buffers are unchanged. Device memory is reported, not assumed; actual allocation failures remain explicit. CUDA graph failures retain existing error behavior, not silent retries. Independent stock/experiment parity and matched performance on every new GPU are still required; the paired results of **+19.78%** on 1650 Ti and **+7.50%** on T4 are hardware-specific evidence, not general cross-device performance promises.

The previously audited safety branch is included once: required cuBLASLt/cuFFT targets, CPU cache-lifetime/shape guards and no-weight CI. After integrating the guard, the CUDA native 38-case auto gate passed again and the CPU-only `nano_linear_test` passed. The original local dirty checkout was not modified. The dedicated [paired A/B harness](cuda-ab-harness.md) is also integrated, with explicit same-binary SM75 control.
