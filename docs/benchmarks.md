# Measuring batch-one transcription

[Home](../README.md) · [Run the engine](getting-started.md) · [Review guide](../CONTRIBUTING.md)

A number is useful only with its **weights, timing mode, corpus and clock**. The native CLI, Nano Studio, a batch-throughput server and the Python reference runner do not all measure the same interval. The first goal here is time to a *correct final result for one file*, not simultaneous requests per GPU.

## Read a result

| Quantity | Definition and boundary |
|---|---|
| Engine RTFx | `audio_seconds / inference_s`. Native time includes reading and splitting the file, features, encoding, decoding and any requested alignment. Excludes process startup, model loading, response serialization and delivery. |
| Wall RTFx | Audio seconds / client-observed request seconds. Studio starts the timer on Run, so a cold request also pays for starting/loading the engine. A warm request reuses the process. |
| RTF | The reciprocal: elapsed seconds / audio seconds. Lower RTF is better; **higher RTFx is better**. |
| Corpus aggregate | For the historical results here: sum of clip durations / sum of the clips' **median warm wall latencies**. Each clip counts once. This is not a mean of clip RTFx values. |
| Time to first text | Time from submission to first actual decoded segment or final text. A chunk-level file stream does not establish microphone latency or token throughput. |
| Exact transcript | Literal comparison with the specified model reference. WER/CER against human/reference text and alignment accuracy are separate questions. Exact text alone does not validate timestamps. |

Report cold startup, first request, warmed median and (with enough repeats) tail latency separately. Do not pool different power profiles, languages, weights, timestamp modes, machines or batch sizes. For multiple simultaneous requests report concurrency explicitly; do not treat aggregate throughput as one-file latency. The Python reference CLI separates setup and first request from subsequent inference and wall measurements; its internal inference clock begins after request preprocessing/device transfer. With one request, warm metrics are null. Even sample counts use the statistical median. Compare the same clock scope and include the first request separately.

## Evidence by weight path

### Historical checkpoint-based runs

On the [hash-pinned 28 clips](../benchmarks/manifests/cohere-nano-local-28.json), at six CPU threads and in **text-only** mode, the first native CPU corpus run measured 2.109×; E27's opt-in panel/fused CPU path measured 12.535×; CUDA E50 measured 112.35×. All matched the 28 expected verbatim transcripts. The E27 CPU throughput tier is **not** strict FP32 stage parity: quantized panel GEMM fails a stricter intermediate-stage tolerance despite matching final text. The separate CrispASR Vulkan reference measured about 25.68×; its pinned record is not 28/28 exact. See [per-run source and caveats](final-report.md).

Recompute the headline CUDA result without a GPU, a checkpoint or audio:

```bash
python3 - <<'PY'
import json, statistics
from collections import defaultdict
from pathlib import Path

rows = defaultdict(list)
path = Path("benchmarks/runs/native/native-pinned-cuda-ptrcache.jsonl")
for line in path.read_text().splitlines():
    r = json.loads(line)
    if r.get("type") == "sample" and not r["warmup"] and r["mode"] == "text":
        rows[r["id"]].append(r)
seconds = sum(statistics.median(r["seconds"] for r in clip) for clip in rows.values())
audio = sum(clip[0]["audio_seconds"] for clip in rows.values())
exact = sum(all(r["exact"] for r in clip) for clip in rows.values())
print(f"{audio/seconds:.2f}x; {exact}/{len(rows)} exact")
PY
```

Expected: `112.35x; 28/28 exact`. Swap the filename for [the CPU E27 run](../benchmarks/runs/native/native-pinned-cpu-gateup-samesession.jsonl) to obtain 12.535× before rounding to two decimals.

### Packed Q8 CUDA

- **Official comparison:** 26/28 exact verbatim transcripts in boundary mode on the same pinned corpus. The French and Mandarin mismatch IDs, controls and weight-path distinction are recorded in [the batch-one follow-up](packed-q8-b1-followup.md). Matching the *stock packed engine* on 28/28 clips does not erase those two mismatches. Neither count measures real-world accuracy.
- **Single-clip screen:** Entry 151 records 127.944 ms median warm **wall** latency (200.71×) for a 25.68 s English clip, boundary timing, one native host thread and six warm requests. The screen compared candidates to saved text **and all 41 word intervals**. Different sessions and weight paths cannot establish a matched speedup. [Raw screen](../benchmarks/runs/native/cuda-q8-151.jsonl) · [Later variant screens](../benchmarks/runs/native/cuda-q8-152.jsonl)
- **Interactive example:** a Studio smoke run on that same clip measured 1.352 s cold wall time versus 0.185 s wall on a warm request. The latter had 0.141 s engine time; those clocks answer different questions. [Full smoke record](tui.md#verification)
- **Memory:** 447.58 MiB is one packed GPU **weight allocation**, not peak VRAM. Device weights, fixed decoder arena, backend workspace, graphs, context and alignment storage are different quantities. [Allocation breakdown](cuda-q8-150.md)

## Reproduce a comparison on your machine

1. Start with one backend and weight path. Record source revision, binary and weight/pack digests, compiler flags, driver/toolkit, CPU/GPU, native thread count and environment overrides. Keep modes, prompts, language, input hashes and batch size identical.
2. Use one public fixture first. Capture returned text, the full ordered word/timestamp list when applicable, `alignment_error` and startup separately. Compare to both the stock executable and the pinned upstream output; report the denominator and mismatches. Include rare language/shape cases before promoting a change. No human word-timing evaluation is implied.
3. Reuse a resident process per arm. Interleave A/B and B/A, discard only predeclared warm-ups, keep every timed sample, and retain stage and wall measurements. Compare same-session medians and spread, not the two fastest observations. Test text, CTC, boundary and supplied-text alignment separately if the change can affect them.
4. Record sustained clocks, temperature, power mode, available VRAM and throttle counters. A 49 W historical ceiling or a high-performance power setting does not guarantee a particular speed. Respect hardware-specific guardrails and stop on thermal, VRAM, timeout or correctness failures. Do not disable safeguards to get a number.
5. Record peak RSS in fresh processes when comparing modes: native `peak_rss_kib` is the process-lifetime high-water mark, not a per-request delta. Host stage timers on GPU may charge asynchronous work to a later stage; final wall time remains the user-facing comparison.
6. Keep unreviewed captures in ignored `outputs/`. Raw commands, full input paths, stderr progress and transcripts can identify a speaker or file. Strip private data before publishing agreed public evidence, and retain explicit input IDs, hashes and timing units.

**Native corpus harness:** [native_benchmark.py](../benchmarks/native_benchmark.py) verifies the pinned audio hashes, records the configured checkpoint or pack for each arm, supports separate models and weight paths, and can run two builds in alternating order. Outputs default to ignored `outputs/native-benchmark.jsonl` and are never overwritten. It records text/timestamp agreement between two arms separately from each arm’s official-reference exactness. With the checkpoint and the public fixture present, here is a one-clip CPU example:

```bash
mkdir -p outputs
python3 -B benchmarks/native_benchmark.py --binary build/nano/nano --device cpu --threads 6 \
  --mode text --sample-id en_us-1852__row_000300 --repetitions 3 --output outputs/cpu-example.jsonl
```

For the packed CUDA corpus path, use the same harness with the appropriate assets and one thread:

```bash
python3 -B benchmarks/native_benchmark.py --binary build/nano-q8/nano --device cuda --threads 1 \
  --cuda-q8 build/nano-q8/nano-q8.safetensors --mode boundary \
  --sample-id en_us-1852__row_000300 --repetitions 3 --output outputs/q8-example.jsonl
```

To compare another packed executable, add `--compare PATH --compare-cuda-q8 PACK`; use `--model DIR` and `--compare-model DIR` for compatible metadata in custom directories. Optional `--source-gguf` and `--compare-source-gguf` record caller-supplied source identities; they do not prove a pack came from that file. Omit `--sample-id` for the complete pinned corpus. The harness's new configuration and comparison helpers passed unit tests, but a fresh full native packed corpus run has not yet been recorded. Legacy binaries without an effective-backend field can still mislabel fallback; see [issue #2](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/issues/2).

**Packed-Q8 screen:** the [dedicated runner](../benchmarks/screen_cuda_q8.py) assumes the specific Linux laptop setup: Intel thermal sysfs, NVML, taskset/uclampset, the reference clip & response, and `build/nano-q8/`. It refuses hot/low-memory preflight, monitors the run, and appends to its output. On a compatible, idle host, deliberately override the default tracked output; do not run a benchmark during another transcription:

```bash
mkdir -p outputs
python3 -B benchmarks/screen_cuda_q8.py local-screen --warm 6 --output outputs/q8-local-screen.jsonl
```

A single-clip pass is a screen, not a release gate. The [run ledger](../benchmarks/run-ledger.csv), [stage-check tool](../benchmarks/native_parity.py) and [experiment log](../progress.md) are the detailed engineering record. Historical paths and checkpoints in that record are evidence, not universal install instructions.
