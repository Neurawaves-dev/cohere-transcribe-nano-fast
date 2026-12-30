# Entry 145 · Nano GTX 1650 Ti: remove host-side patch expansion

**2026-12-13 · KEEP as opt-in only.** Four warm observations per arm
on **one** 25.68 s English fixture. Moving patch expansion from CPU to
CUDA reduced median wall time from **272.240 to 256.667 ms** (−5.72%).
Median speed rose from **94.33× to 100.05×** (+6.07%). This is an
increment over the existing native CUDA pipeline, not a comparison with
other devices, engines, a text-only run or a full corpus.
[Raw build, run and abort records](../benchmarks/runs/native/gpu-backends-145.jsonl).

See also [Entry 146: combined resident chain](cuda-boundary-146.md).

## Why this change

[Entry 144](cpu-grouped-q8.md) could not establish a full CPU baseline.
The existing CUDA path already implements decoder group merging, quantized
GEMV, device encoder state, device features and multiple rounds of cuBLASLt
selection. The E49/E50 ledger in the [existing report](final-report.md)
also records failures of alternate GEMV, global fast-math, custom SGEMM and
CUDA graphs; repeating them would not target the timestamp cost. The first
uninterrupted CUDA window spent 139.54 ms in the encoder, 68.47 ms in the
decoder and **66.61 ms in alignment**. A read-only Max review identified
the five CPU-expanded boundary matrices. The implementation lead wrote
the kernel and measured it; the reviewer and project lead checked shape,
default-stream ordering, zero padding, counter semantics and verification.
The old reference comparison runs outside the CUDA mutex to avoid reentry.

[Host](../native/nano/alignment.cpp) formerly expanded row t, channel c, tap j
into column 5c+j with source row t+d(j−2), using +0 beyond the edges.
[CUDA](../native/nano/cuda.cu) now optionally uploads just the input into
the existing output buffer, expands to the existing FP32 workspace, then
uses the same GEMM with K=ldX=5C and the same host bias addition. The
256-column output has enough space for the 128- or 256-column source.
All these operations use stream 0. No added device activation allocation.
The CTA layout is 256 threads, one row per grid-y, 3 or 5 blocks per row.
Only resident [256,128,5] mel (d=1) and [256,256,5] blocks (d=1/2/4/8),
256 biases and 2–3500 rows qualify. Other shapes, GEMV, CPU, Vulkan and
non-FP32 CUDA builds keep the old path. All switches are unset by default.

On the pinned clip 2,568 rows × (128+4×256) × 4 bytes = 11,833,344 B
rather than 59,166,720 B of H2D activation payload, **47,333,376 B saved
per request** (45.14 MiB). These are instrumented payload counts, not a
bus-counter reading. This excludes weights, output copies, and other
projections. The separate verification run executed five fast calls and
their five original counterparts; 3,287,040 post-bias FP32 values were
bitwise identical. The verify-mode byte counter is hypothetical, not
actual savings, because verification executes both routes.

## Paired screen

| Trial | Flags | First request, s | Warm wall, ms | Warm alignment, ms |
|---|---|---:|---|---|
| boundary-a1 | A | 2.715 | 272.319, 276.833 | 61.617, 66.321 |
| boundary-b1-run | B | 2.700 | 266.190, 256.593 | 48.175, 44.445 |
| boundary-b2 | B | 2.652 | 256.451, 256.742 | 44.317, 44.517 |
| boundary-a2 | A | 2.723 | 270.560, 272.160 | 60.077, 60.854 |

A = `NANO_CUDA_BOUNDARY_PATCHES=0`, B = `1`. Deterministic
`NANO_LT_SELECT=0` in both. One process per arm, cold then two resident
warm requests in each. No SIGSTOP, no paced waits. Both AB and BA favor
B (mean wall 274.576→261.391 ms, 271.360→256.596 ms). B's slowest warm
response was faster than A's fastest. Minimum wall 270.560→256.451 ms;
median alignment 61.236→44.481 ms (−27.36%); encoder 139.894→139.751 ms,
decoder 69.138→69.029 ms. The independent statistic is the process, not
every resident request. Small sample, no significance or sustained-speed
claim. All twelve replies matched the pinned text and all 41 word records
exactly. B reported 15 optimized calls per process, A none. Both showed
165 GEMMs, 3 matvecs and 3 CPU fallbacks; this is not a GPU-only pipeline.

Peak warm sampled CPU 90 °C, GPU 58 °C. None of the eight warm package
throttling counters advanced. B's startup peaks reached 100/99 °C with +2
throttle counts in each. Cold requests are excluded from the warm claim.
Whole-device memory peak 2,846 MiB; process RSS at most 2,308,692 KiB.
No clock or power lock. CUDA binary bytes: original 1,359,424, patch
1,368,808. The test binary SHA-256 is
`71a964b728ecf06bcf9d065628bcce59feaeec445ee327c95f817c1609046803`.

### Existing production algorithm selection, not a new technique

The shipping E49 search, `NANO_LT_SELECT=2`, warms clocks then times
up to 16 algorithms over seven rounds. Repeating B→A on the same binary
gave B 3.101 s first / 257.123, 256.403 ms warm vs A 3.109 s first /
266.799, 269.144 ms warm, all exact. Good directional support, not part
of the deterministic comparison. Extra startup time and no clear warm
gain from changing the selector for this clip; leave its default alone.

### Re-profile before another change

A separate [instrumentation patch](../benchmarks/prototypes/cuda_boundary_profile.patch)
was applied only to a private copy of this stage's host source. In the
two warm samples the boundaries cost 43.57 and 46.58 ms including other
alignment work. Nine section totals are in the `profile-run` dispatch
trace. Host GELU alone took 18.68 / 19.58 ms, four 5-tap calls 9.07 /
9.70 ms, normalizations 5.88 / 6.22 ms, pointwise 5.79 / 5.94 ms.
These include relevant transfers and CPU work; not pure device-time
figures. The next distinct test is retaining the hidden activation through
GELU and the pointwise projection, **not** approximating GELU with tanh.

## Controls, failures and reproduction

- Machine: i7-10750H, GTX 1650 Ti 4 GiB SM75, GCC 16.2.1, installed
  CUDA toolkit. No drivers, packages, firmware, clock or fan settings changed.
  Serial local CUDA compilation used the project's Release defines and flags
  with a 75-real target, reusing the unchanged CPU build's audio object
  (also alignment only for the first pre-change baseline). The raw log
  stores each command. Direct builds kept compiler descendants in one
  process group. A first link preflight refused a hot start; later link
  completed. No inference overlaps any other inference or build.
- Exact local official model, one verbatim English pinned sample
  `en_us-1852__row_000300`, boundary timing, single audio chunk, no
  full suite. Digests for model, waveform, manifest, executable and
  [reference](../benchmarks/runs/native/cpu-pack-143.jsonl) in each setup.
  Model SHA was computed once, then reused only while target and link
  ctimes predated that successful digest record. All tests remained local.
- JSONL wall time is measured immediately before writing/flushing the
  request until a complete line returns. The first observation includes
  remaining initialization and cache construction; a new process is not
  a guarantee of cold OS file cache. RTFx = 25.68 / wall seconds. Reject
  device mismatch, missing dispatch, errors, missing finish or any mismatch
  in text, all 41 chunks or timestamp validity/monotonicity.
- Initial historical binary Vulkan check had exact output but was **paced**:
  16.016 s first, 3.668 s warm (7.00×), including ~1.575 s warm pauses.
  A subsequent uninterrupted Vulkan check aborted on a single 100 °C
  package sample before output. No comparable unpaced Vulkan result;
  no CUDA/Vulkan speed ratio. The old Vulkan9 file is not a baseline.
  Initial CUDA digest-only launch preflight refused 90 °C; first candidate
  B also had a preflight refusal at 87 °C. Both kept in the raw log.
- Temporary uninterrupted trial guards only: no process sleeps, 20 s per
  request; continuous abort at ≥98 °C for 150 ms or >100 °C CPU package,
  GPU >83 °C or <250 MiB free, RAM below 1.25 GiB or disk below 1.75 GiB.
  Start required <85 °C, ≥2 GiB free disk and ≥3 GiB available RAM. Command
  output, file sizes and scratch use capped. NVML sampled at start, ~250 ms
  intervals and finish; CPU polled while waiting for stdout. Samples can
  miss transients; throttle counts are machine-wide. Compiler stages also
  produced transient 100 °C samples and rising throttle counters. The
  original tracked safety thresholds remain unchanged. Use adequate
  cooling and the stricter storage reserve for future runs.
- After the verified build only, for manual reproduction on suitable
  hardware: use the same model, no unrelated NANO/OMP overrides, set
  `OPENBLAS_NUM_THREADS=1 NANO_LT_SELECT=0`, and the desired A, B or
  `verify` flag above. Start the one binary per arm as below, using the
  local eligible CPU (0 here). The child-only utilization hint is not a
  machine power limit. Send the JSON one time for verify, otherwise three
  times serially, waiting for each response. Replace the audio path with
  its absolute equivalent. For current builds explicitly keep the chain off
  to reproduce this stage. Compare all outputs, counters and device traces
  before timing; do not promote based on a single clip.

```bash
cmake -S native/nano -B build/nano-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DNANO_CUDA=ON -DNANO_CUDA_FP32=ON -DNANO_CPU_GROUPED_Q8=OFF
cmake --build build/nano-cuda --target nano -j1
OPENBLAS_NUM_THREADS=1 NANO_LT_SELECT=0 NANO_CUDA_BOUNDARY_PATCHES=verify \
  NANO_CUDA_BOUNDARY_CHAIN=0 uclampset -M 128 taskset -c 0 nice -n 10 \
  build/nano-cuda/nano --device cuda --threads 1 \
  --model models/cohere-transcribe-2.0-nano --jsonl
```

```json
{"audio":"models/cohere-transcribe-2.0-nano/tests/audio/en_us-1852__row_000300.wav","language":"en","timing":"boundary","mode":"verbatim"}
```
