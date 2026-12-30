# Entry 146 · Keep the Nano word-boundary hidden state on CUDA

**2026-12-13 · Experimental, both switches off by default.** The combined
candidate cut median warm wall time from **271.817 to 233.475 ms** and
raised median speed from **94.48× to 109.99×** (+16.42%) on one 25.68 s
clip with boundary timestamps. It passed a byte-level intermediate check
and a reversed-order comparison. This is the combined improvement over
the original layout and host activation on a single binary. **Do not add**
the earlier [patch-only gain](gpu-screen-145.md) to it. Not a claim of a
new record on a corpus, cold loads, other machines or other timing modes.

**Follow-up:** [Entry 147](cuda-cross-v-147.md) corrected the pre-existing
CUDA cross-V upload direction and rechecked the same output on a fresh
binary. The two-order numbers below belong to the original build.

- [Raw commands, temperatures, preflight refusals, output and counters](../benchmarks/runs/native/cuda-boundary-146.jsonl)
- [Independent offline evidence checker](../benchmarks/check_cuda_boundary.py):
  run `python3 -B benchmarks/check_cuda_boundary.py` from the repository
  root. It rereads the pinned baseline and JSONL, rejects incomplete or
  mismatched runs and computes both trials without loading the checkpoint.
- Sources: [host dispatch and comparison](../native/nano/alignment.cpp),
  [CUDA implementation](../native/nano/cuda.cu), [interface](../native/nano/nano.hpp).

## The measured bottleneck

The [nine-stage profile](gpu-screen-145.md#re-profile-before-another-change)
isolated ~19 ms of scalar host GELU after patch expansion was optimized.
Four blocks each copied a [2568,256] post-convolution array to the host
and immediately sent its GELU result back for a 256×256 projection.
The new route does not swap in an approximate tanh activation or alter
the actual weights, decoder, group-normalization reductions or timestamp
search. It moves the operation and removes the intermediate round trips.

1. Upload the normalized input and expand the five taps as in Entry 145.
   Preserve the FP32 cuBLAS call, transposition, dimensions and algorithm policy.
2. Keep its result in the 256-wide device output buffer. One block per
   frame, one thread per channel: add the checkpoint bias; multiply by the
   existing FP32 inverse square-root-of-two literal. Evaluate the error
   function in **double on that already rounded argument**, explicitly
   round back to FP32, then add 1 and multiply in the original order. Use
   CUDA round-to-nearest intrinsics, not a global fast-math change.
3. Check a device ambiguity flag before accepting the result. Run the
   existing FP32 pointwise projection on the resident activation, using
   the no-longer-needed patch workspace as output. Copy only the final
   result back and retain the original CPU pointwise bias and residual add.
   Workspace, GEMM and copies are ordered on stream 0 under the backend
   mutex. The additional cache entries are four 256-element FP32 biases
   (~4 KiB of payload); no extra activation buffer in the timed path.
4. Each request avoids 2 × 4 × 2568 × 256 × 4 = **21,037,056 bytes**
   of hidden activation traffic beyond the original patch layout savings.
   Gross payload reduction: 68,370,432 bytes per clip including the patch
   change. This is not net PCIe accounting: four 4-byte flag reads and
   cold bias uploads remain. Diagnostic copies are excluded from timing.

### Rounding guard and its limits

The [NVIDIA programming guide, table 58](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html)
lists 2 ULP for both float and double erf. A double ULP is much smaller;
the table **does not establish host/device bit identity**. The local host
uses glibc 2.44. [CORE-MATH](https://core-math.gitlabpages.inria.fr/)
identifies its binary32 erff in glibc starting with 2.42; see the
[glibc implementation](https://github.com/bminor/glibc/blob/master/sysdeps/ieee754/flt-32/s_erff.c).
No libm implementation or external code is embedded in this change.

The experimental route is built for x86-64 glibc headers ≥2.42 plus
CUDA FP32, with host fast math disabled. It checks FE_TONEAREST,
MXCSR rounding bits, FTZ and DAZ, residency and exact checkpoint shapes.
For normal-range results narrowing 53 to 24 significand bits drops 29
bits. If those bits lie within eight binary64 units of the halfway pattern
2²⁸, or the argument/result is non-finite or tiny, the device flags the
whole block. It falls back to the host activation path from the original
normalized input. This guard is a **screen, not a universal proof**.
Compiler flags, runtime libm interposition, floating-point contracts and
near-midpoint cases outside this fixture need further testing. A disabled
or unsupported route does not count as a successful diagnostic. Do not
enable this by default; if cross-platform bit identity is mandatory, keep
the chain off and test just the layout change.

## Verification and controls

The implementation lead built serially, then tested the isolated source
under `build/entry-144-session/pair/` before moving the identical source
bytes into the working tree. No libraries, driver, power settings or
machine-wide thermal settings changed. The separate Max reviewer called
out operation order, signed zero, FTZ/DAZ, atomic flag clearing, CPU
fallback outside the mutex and the need for proof before fallback. The
implementation gates each of these; the independent checker requires the
device trace and zero chain fallbacks. The project lead reviewed the
method and required the reversal. No parallel benchmark workers.

**Verification is a separate process, never timed as a candidate.**
Set both flags to `verify`. For each of the four blocks, calculate the
resident result and independently use the original host activation path.
The two post-GELU arrays and the two post-pointwise-bias arrays are
compared with `memcmp` per block before accepting the reference. This
checks **2,629,632 hidden and 2,629,632 pointwise FP32 values**, plus the
3,287,040 convolution outputs checked by the patch verifier. All matched;
four chain calls and zero fallbacks. Nine patch dispatches in this special
mode are expected: one mel plus two passes through each of four blocks.
Fallback in supported chain verification or an intermediate mismatch raises
an error. A completed JSON line alone is not enough: check no alignment
error and both counters.

### Warm and cold observations

[Entry 145 controls](gpu-screen-145.md#controls-failures-and-reproduction)
apply: official local checkpoint, GTX 1650 Ti, JSONL verbatim, boundary
timing, one host core, one BLAS thread, child utilization hint 128/1024,
nice 10, `NANO_LT_SELECT=0` in all arms, no artificial rests. No GPU
clock lock. Each process handles the same clip three times, one at a
time. Run order A→B, B→A. The reverse pair used one monitor invocation
but two fresh child processes with the same preflight and command controls.

| Trial | Patches / chain | First s | Warm wall ms | Warm alignment ms |
|---|---|---:|---|---|
| pair-a1 | 0 / 0 | 2.768 | 272.770, 270.863 | 60.170, 60.387 |
| pair-b1-run | 1 / 1 | 2.616 | 234.368, 232.119 | 22.381, 22.180 |
| pair-b2-final | 1 / 1 | 2.705 | 236.245, 232.582 | 22.990, 22.786 |
| pair-a2-final | 0 / 0 | 2.457 | 273.337, 270.172 | 62.170, 60.703 |

| Metric, warm | A median | B median | Change |
|---|---:|---:|---:|
| Audio seconds / wall second | 94.4766 | 109.9920 | +16.42% |
| Wall ms | 271.8167 | 233.4750 | −14.11% |
| Alignment ms | 60.5449 | 22.5836 | −62.70% |
| Encoder ms | 139.8115 | 139.8371 | +0.02% |
| Decoder ms | 69.0418 | 69.5154 | +0.69% |

Mean wall for the first pair: 271.817 → 233.244 ms. Reversed pair:
271.754 → 234.414 ms. Warm range A 270.172–273.337 ms, B 232.119–236.245
ms. Sign agrees by order; cold results do not. There are four warm samples
per arm but just two independent process launches per arm. No sustained or
population-level claim. The earlier paired patch trial uses a different
binary; comparing its 100.05× to this 109.99× is only descriptive, not an
isolated chain-only estimate. Production Lt timed selection was screened
separately for Entry 145 and is not the controlled selector in this table.

**All 12 replies** reproduced the pinned transcript and all 41 word
records exactly; valid monotonic times, one audio chunk, no alignment
errors. This is output parity with the approved baseline, not zero WER
against a human transcript. Each accelerated process logged 15 patch and
12 chain calls, no chain fallbacks; both controls logged neither. Ordinary
CPU work including the tiny final projection still exists. The paired
binary is 1,378,200 bytes, SHA-256
`daec7073b1a2d7e0e9476fe59a10c932be664813e222826f6134fe28a1bdcbef`.

Peak observed warm CPU 90 °C, GPU 58 °C, device-wide used memory
2,846 MiB. Highest RSS 2,308,700 KiB. No package throttling counter
increments within these 12 requests. Distinguish build and runtime:
both compilation units briefly sampled 100 °C; package-wide throttle
counters rose during compilation. The link and several benchmark
preflights refused hot starts (85–86 °C); no loaded-model work on these
refusals. The monitor-only clamp and lazy NumPy attempts also refused;
neither affected measured runs. No automated retries or timed cooling holds.

## Reproduce or safely decline

Build using the [Entry 145 instructions](gpu-screen-145.md#controls-failures-and-reproduction)
on a suitably cooled system with sufficient free space. Set both
`NANO_CUDA_BOUNDARY_PATCHES` and `NANO_CUDA_BOUNDARY_CHAIN` to
`verify` for the diagnostic, then to `0` and `1` per the table.
Keep the same executable, device, thread count, affinity and selector
within the whole comparison. Enable both together for this screen;
the chain internally needs device expansion for its four blocks even if
the standalone patch switch is off. No flags means existing behavior.
The layout switch alone is the lower-risk choice. Never compare a missing
dispatch, diagnostic invocation or failed run with a timed candidate.

### Why stop this hardware pass

The remaining median request is ~140 ms encoder, ~70 ms decoder, ~23 ms
alignment. Earlier E49/E50 already screened many CUDA SGEMM, decoder
bandwidth and launch variants. The current selector check did not uncover
another clear warm win on this clip. The prior host normalization profile
was ~6 ms, under 3% of the new wall time even if removed entirely, and a
parallel reduction would reorder the existing double accumulations. A
different build/toolchain also needs fresh rounding checks. CPU control
aborts and repeated 100 °C compiler peaks make another speculative build
a poor trade here. This is a **scoped pause**, not a claim of theoretical
optimality. Next independent tasks after cooling: (1) synthetic edge-case
tests for midpoint flagging and fallback, (2) same-binary patch-only vs
chain and production Lt reversal, (3) if authorized later, multi-language
and long-session validation before any default change. No full suite ran.
