# Packed Q8_0 on GTX 1650 Ti, batch one

> Historical measurement record: the later [CUDA portability integration](cuda-portability.md) changes build and automatic dispatch policy, not these measured configurations. Reproduce these historical comparisons using explicit selectors.

Measured locally on 2026-12-30 and 2026-12-31. The selected native source
is `ce69e04` on `wip/cuda-attention96-online`. Both the build option and
the runtime selector default to stock. This is an experimental branch.

## Native result

**Warm wall throughput rose 19.78% with exact stock output.** All 28
per-clip medians improved, by 15.14% to 19.13%. The four paired blocks
reduced aggregate wall time by 12.25%, 16.59%, 16.24% and 16.41%.
All 904 responses matched stock, including 672 measurements, 224
warmups and eight cold starts.

| Metric | Stock | SM75 opt-in | Change |
|---|---:|---:|---:|
| Warm wall throughput | 149.87× | 179.52× | +19.78% |
| Sum of warm wall medians | 3.2588 s | 2.7206 s | −16.52% |
| Warm engine throughput | 150.10× | 179.85× | +19.82% |
| Sum of encoder medians | 1.2847 s | 1.0204 s | −20.57% |
| Sum of decoder medians | 1.9066 s | 1.6322 s | −14.39% |
| Cold wall median, four starts per arm | 609.2 ms | 614.0 ms | +0.79% |

Stage medians are independent. The small cold sample shows no startup gain.
[Paired measurements](../benchmarks/runs/native/attention96/followup/wide28.jsonl)
and [output checks](../benchmarks/runs/native/attention96/followup/parity-wide28.jsonl)
identify the tested binaries and preserve the individual results.

The 28 pinned multilingual fixtures contain 488.4 s of audio. The stock
binary is an independent Release build from `4766317`. Both processes
used one host thread, the same public Q8_0 pack, CUDA device, verbatim
mode and boundary timestamps. The local harness at `d7ef317` alternated
AB, BA, AB, BA with a single resident model at a time. Each arm had one
warmup and three measured requests per clip per block, with 12 measured
requests per clip per arm. No outliers were dropped. Divide total audio
duration by the sum of per-clip median wall times for aggregate RTFx.
Only boundary mode was timed across the full corpus.

[Telemetry](../benchmarks/runs/native/attention96/followup/wide28.csv)
showed GPU temperatures of 78.72–88.66 °C, a median SM clock of 1,350 MHz
and median utilization of 97%. The CPU package throttle counter rose
from 787,686 to 792,420. Clocks were not locked. A cooler session at a
median 1,560 MHz gave the earlier build 183.15× against 164.79× stock.
Use paired changes within each run for comparisons.

## What changed

The [initial English profile](../benchmarks/runs/native/attention96/warm-kernels.txt)
showed why the work moved beyond attention. The four main encoder
projection families used about 45 ms per request. The two attention
matrix multiplies and softmax together used about 7 ms. These are sums
of GPU durations across three requests divided by three.

| Experiment | Decision and measurement |
|---|---|
| Encoder attention, eight heads of width 96 | Retain cuBLASLt for QK and AV. Reproduce the 128-leaf FP32 softmax tree within a warp through 384 frames. The full chain at T126 went from 62.93 to 50.23 µs and at T313 from 238.62 to 225.65 µs. |
| Custom AV and online softmax plus AV | Keep as prototypes. At T321 they took 327.42 and 359.13 µs against 314.89 µs stock and 304.01 µs with warp softmax. At T438 online AV alone took 373.41 µs. A 15% reduction from 420.77 µs requires the full chain to finish within 357.66 µs. |
| Four-row activation layout and decoder RMSNorm, `3aa3dcc` | Pack four interleaved frames while normalizing, pipeline DP4A groups, and split the gated epilogue. Retain the decoder reduction order with one fewer barrier. The first full comparison reduced warm wall time by 5.61%. |
| Self-attention and checked GELU, `5684e1a` | Prefetch V, derive the newest K/V from the projection, and have only the even query head publish that row. Use different register limits for one and multiple chunks. Keep stock cross-attention, since T321 rose from 11.13 to 12.17 µs with value prefetch. The native three-clip screen improved by 2.35%. |
| Grouped prompt and decoder projection, `6d7b614` | Stream each weight row once for the first five forced inputs. Reuse idle encoder bridge memory. Keep cache writes causal, use a separate graph bucket and leave the final prompt input in normal greedy decoding. Other prompt lengths use the original route. Three-clip wall time improved by 2.47%. |
| Shape dispatch, `7bf29bb` | For 1–32 live rows in a final 64-row tile, use 32-row tiles throughout short inputs or split after at least four complete tiles. Cumulative full run against stock improved warm wall time by 10.03%, reaching 183.15×. |
| Eight-row register blocking, `ce69e04` | Four warps now compute 64×64 outputs. Each lane reuses its four weights across two four-frame groups, keeping the same group scales and accumulation order. The native full tile uses 127–128 registers, 8,704 shared bytes and zero stack or local bytes. Three-clip wall time fell a further 5.78% against `7bf29bb`. |
| Double the tile height again | Reject. Even the best 128×64 schedule took 604 vs 568 µs at T126 and 1,549 vs 1,276 µs at T313. Only T512, outside normal 35 s chunks, showed a small win. |

The three-clip screens used Arabic, German and English with four paired
blocks, two warmups and five measured repetitions. Percentages from
successive screens are not additive. The final comparison uses the
original stock executable. [NVIDIA's SIMT GEMM discussion](https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/)
informed the register reuse experiment. All timings here are local.

## Correctness and limits

* All 28 clips matched the stock build in text-only, boundary, CTC and
  supplied-transcript alignment modes. Each of the three alignment modes
  had 953 complete intervals. Additional cases covered silence, 33/65/129-frame
  prefixes, 35 s, 51.36 s across chunks, a malformed request followed by
  reuse, eager execution, each selector in isolation and Lt disabled.
* Both builds reproduce 26/28 official decoded texts. The existing French
  `fr_fr-1735__row_000425` and Mandarin `cmn_hans_cn-1759__row_000709`
  differences remain. Both matched exactly one full official boundary
  list out of 28. Stock parity does not establish timestamp accuracy.
* Inverting 335 packed matrices matched every code and scale. Graph and
  eager results matched the stock control through position 512. Grouped
  prefill produced nine captures and 539 replays in the shape test.
  A late-truncated pack was rejected. Four English diagnostic tensors
  matched byte-for-byte. Diagnostic dumps take a separate host route.
* The guarded GELU uses a 129-row FP64 coefficient table, rechecking
  ambiguous rounding cases with the original double erf. The sweep
  compared every signed binary32 argument in [−4,4], including both
  zeros, against device erf. All 2,164,260,866 rounded results and
  midpoint flags matched. For larger finite magnitudes erf rounds to
  the signed unit value. Repeat this sweep after changing libm or CUDA.
* Operator checks covered 57 attention cases, two real post-RoPE
  captures, 31 packed projection shapes, 128 normalization inputs,
  23 self-attention lengths and the full prompt projection mix.
  Targeted Compute Sanitizer memchecks passed for attention, projection,
  cache and prompt tests. Those checks do not cover every native path.

## Remaining bottleneck

The decoder accounts for about 60% of warm wall time. For a generated
token, the four layers and output head consume 80,216,064 packed weight
bytes if each is read once. The count is
`(4 × (6144 + 3072 + 2 × 1024 + 2048 + 1024) + 16384) × 1024 × 34/32`.
A [128 MiB streaming read control](../benchmarks/runs/native/attention96/followup/limit-limits.txt)
measured 179.20 GB/s. Reading that payload at this rate would take 448 µs.

The [English kernel trace](../benchmarks/runs/native/attention96/followup/wide-trace-summary.txt)
gives 531.5 µs when summing the projection medians for one such step,
equivalent to 150.9 GB/s. This is
`4 × (38.387 + 25.208 + 2 × 10.748 + 14.491 + 8.317) + 99.903` µs.
The gated projection alone reached 174.1 GB/s and the vocabulary head
178.4 GB/s, both close to the streaming control. These estimates count
logical weight bytes. Cache reuse, other traffic and clock differences
limit the comparison. The trace supplies elapsed times. No DRAM counters were collected.

I tested whether a draft could share weights across two generated steps.
The [CTC draft study](https://arxiv.org/abs/2603.11243) uses relaxed
acceptance. This experiment required the original greedy token
for every prediction, following the verification principle of
[Leviathan et al.](https://proceedings.mlr.press/v202/leviathan23a.html).
Offline replay used actual native decoder IDs and the full 14,965-class
CTC projection on eight fixtures. Collapse repeats and blanks, decode
with the alignment tokenizer, then tokenize for the decoder and reanchor
on the accepted prefix. The direct proposal matched **0/667** next IDs.
English selected class 8834 on every frame. Masking the one row over
twice the median weight norm in the draft alone still gave 0/667.
The alignment path was never changed. No speculative result was emitted.
A further large decoder gain needs a useful inexpensive predictor or a
change to the single-stream workload. The current probe rules out this draft for greedy decoding.

## Reproduction

Run these blocks in one Bash session from this branch. Set `ROOT` to
the checkout containing the public assets. The measured build used CUDA 13.4 and GCC 15.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
export PATH=/opt/cuda/bin:"$PATH"
ROOT=$HOME/cohere-transcribe-nano-fast-work
MODEL="$ROOT/models/cohere-transcribe-2.0-nano"
PACK="$ROOT/build/nano-q8/nano-q8.safetensors"
GGUF="$ROOT/models/cohere-transcribe-2-nano-crispasr-q8_0/cohere-transcribe-2-nano-q8_0.gguf"
export CUDACXX=/opt/cuda/bin/nvcc CUDAHOSTCXX=/usr/bin/g++-15
opts=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75-real
      -DNANO_CUDA=ON -DNANO_CUDA_FP32=ON -DNANO_VULKAN=OFF -DNANO_CPU_GROUPED_Q8=OFF)
cmake -S native/nano -B build/final "${opts[@]}" -DNANO_CUDA_SM75_EXPERIMENT=ON
cmake --build build/final --target nano -j1
NANO_CUDA_SM75=1 build/final/nano --model "$MODEL" --cuda-q8 "$PACK" \
  --device cuda --threads 1 --language en --mode verbatim --timing boundary \
  "$MODEL/tests/audio/en_us-1852__row_000300.wav"
```

For a stock comparison, explicitly set `NANO_CUDA_SM75=0` (historical builds also defaulted to stock). For isolated runs use
`r4`, `warp`, `norm`, `self`, `gelu`, `prompt` or `proj`. The `r4` name
refers to the packed activation layout. Full tiles consume two quads.
The stderr line starting with `CUDA SM75` reports effective dispatch.
Graph submission counts reflect captures and eager submissions.

```bash
cmake -S native/nano -B build/off "${opts[@]}" -DNANO_CUDA_SM75_EXPERIMENT=OFF
cmake --build build/off --target nano -j1
run=$(mktemp -d "$PWD/build/repro.XXXXXX")
python3 -B benchmarks/check_cuda_q8.py --asset-root "$ROOT" --gguf "$GGUF" \
  --binary "$PWD/build/final/nano" --pack "$PACK" --sm75 --shapes
python3 -B benchmarks/prototypes/check_sm75.py --asset-root "$ROOT" --pack "$PACK" \
  --binary "$PWD/build/final/nano" --compiled-off "$PWD/build/off/nano" --output "$run/parity.jsonl"
python3 -B benchmarks/prototypes/sm75/compile.py --out "$run"
"$run/gelu" 25
"$run/fuse" 88
"$run/prompt-test" 48
nv=(nvcc -O3 -std=c++17 -arch=sm_75 -ccbin /usr/bin/g++-15 -lineinfo -Xptxas=-v)
"${nv[@]}" benchmarks/prototypes/attn96_bench.cu -lcublasLt -lcublas -o "$run/attention"
"$run/attention" 0 1
"$run/attention" 8 25 64 125 126 129 192 256 313 315 321 384 438 512 626
"${nv[@]}" -Xcompiler=-ffp-contract=off benchmarks/prototypes/sm75_q8_bench.cu -o "$run/packed"
"$run/packed" 0 1
compute-sanitizer --tool memcheck --error-exitcode 9 "$run/packed" 0 1 1 33 65 125 129 257 321 438
"${nv[@]}" -Ibenchmarks/prototypes benchmarks/prototypes/sm75/limits.cu -o "$run/device-limits"
"$run/device-limits"
```

The historical paired run located the separate `tooling/cuda-batch1-harness` worktree at `d7ef317`. The harness now ships in this source tree; the historical instructions below preserve the original control. The baseline comes from an independent source archive.

```bash
HARNESS=$(git worktree list --porcelain | awk '
  /^worktree / { path=substr($0,10) }
  $2=="refs/heads/tooling/cuda-batch1-harness" { print path }')
test -f "$HARNESS/benchmarks/cuda_ab.py"
test "$(git -C "$HARNESS" rev-parse HEAD)" = "$(git rev-parse d7ef317)"
git archive 4766317 native/nano models/cohere-transcribe-2.0-nano/{config.json,processor_config.json} | tar x -C "$run"
cmake -S "$run/native/nano" -B "$run/base" "${opts[@]}"
cmake --build "$run/base" --target nano -j1
GIT_CEILING_DIRECTORIES="$PWD/build" PYTHONPATH="$HARNESS/src" python3 -B "$HARNESS/benchmarks/cuda_ab.py" engine \
  --baseline "$run/base/nano" --baseline-source "$run/native/nano" \
  --candidate "$PWD/build/final/nano" --candidate-source "$PWD/native/nano" \
  --baseline-build-info "$run/base/CMakeCache.txt" --candidate-build-info "$PWD/build/final/CMakeCache.txt" \
  --asset-root "$ROOT" --model "$MODEL" --pack "$PACK" --threads 1 --env NANO_CUDA_SM75=1 \
  --timeout 60 --telemetry nvidia-smi --timing boundary --blocks 4 --warmup 1 --repeats 3 \
  --output "$run/matched.jsonl"
```

[First measurements](../benchmarks/runs/native/attention96/) and
[follow-up evidence](../benchmarks/runs/native/attention96/followup/)
include per-block samples, compiler resources, telemetry, checks and
rejected alternatives. The committed records share identical response
fields once per case. Every timing and quality decision is retained.
The raw JSONL hashes identify the originals in the ignored `outputs/`
directory. CUPTI summaries total the last three of six resident English
requests. They measure kernel activity, which can overlap.
