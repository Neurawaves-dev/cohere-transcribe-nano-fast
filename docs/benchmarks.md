# Benchmarks — compare like with like

[Home](../README.md) · [Setup](getting-started.md) · [Branch audit](branch-audit.md) · [Issue audit](repository-audit.md) · [Optimization contributions and latency accounting](optimization-results.md)

[Experimental SM75 packed Q8 results and reproduction](cuda-attention96-experiment.md) cover the opt-in GTX 1650 Ti kernels and their stock controls.

## Current measured results

[**Tesla T4 native qualification**](t4-qualification.md): 129.40× → **139.11×**, +7.50% warm wall throughput on the full 28-clip corpus with all 340 responses exact stock. The 1650 Ti plots below remain historical, separate hardware evidence.

![Matched native CUDA performance across fixed workloads](assets/matched-throughput.svg)

| Paired experiment | Audio | Warm wall RTFx | Warm wall latency |
|---|---:|---:|---:|
| Eight-row SM75 vs prior optimized branch | 60.84 s · 3 clips | 225.31× → 239.14× | −5.78% |
| Combined SM75 vs original stock | 488.4 s · 28 clips | 164.79× → 183.15× | −10.03% |
| Latest SM75 vs original stock (1650 Ti) | 488.4 s · 28 clips | 149.87× → 179.52× | −16.52% |
| T4 same-binary stock vs explicit optimized | 488.4 s · 28 clips | 129.40× → 139.11× | −6.98% |

All four experiments used resident native JSONL, one host thread, same source Q8_0 pack within each comparison, verbatim mode and boundary timestamps. The latest 1650 Ti experiment gives **+19.78% warm wall throughput**; 672 warm observations (12 per clip per arm), 224 warmups, eight cold requests. All 904 responses matched stock. Both arms matched 26/28 official texts and 1/28 complete official boundary lists. The implementation still needs independent reference accuracy validation.

The two full-corpus runs are separate sessions: median GPU SM clock 1,560 MHz in the earlier run vs 1,350 MHz in the latest. Do not call 183.15× → 179.52× a code regression or add the two gains. The latest stock baseline was also substantially slower; compare the paired arms.

The T4 run uses separate hardware, toolkit and boundary residency. Its own evidence and exact counters are in [T4 qualification](t4-qualification.md). A [separate T4 Tensor Core screen](t4-qualification.md#tensor-core-experiment-executed-but-slower) measured 141.60× → 121.88× (−13.92% throughput, one English clip, same Q8 pack and explicit stock control). Actual executed tensor instructions and exact stock responses were verified, but the full-corpus gate was not run because of the slowdown. This experimental route is not merged or selected by default.

Raw evidence (1650 Ti): [latest 28-clip run](../benchmarks/runs/native/attention96/followup/wide28.jsonl), [earlier 28-clip run](../benchmarks/runs/native/attention96/followup/combined28.jsonl), [incremental three-clip run](../benchmarks/runs/native/attention96/followup/wide-screen.jsonl), [parity](../benchmarks/runs/native/attention96/followup/parity-wide28.jsonl), [measurement notes](cuda-attention96-experiment.md).

### Why a ~210× result can be real and still differ from the corpus

![Benchmark scope: a single English clip, representative subsets and the pinned multilingual corpus are different workloads](assets/benchmark-scope.svg)

Historical E152 resident-boundary: 25.68-second English clip / 122.705 ms median = 209.28× (seven warm requests). Final E152 stream-load: 119.932 ms median = 214.12× (15 warm requests). In the earlier December 31 full-corpus run, the candidate achieved 216.17× on that same clip, while its aggregate across 28 was 183.15×. These individual results are real but not substitutes for a multilingual aggregate.

### Recompute the latest result from receipts

Read-only, no weights, model execution or audio files required. Run from the repository root:

```bash
python3 -B - <<'VERIFY'
from collections import defaultdict
from pathlib import Path
from statistics import median
import json

path = Path("benchmarks/runs/native/attention96/followup/wide28.jsonl")
rows = [json.loads(line) for line in path.open()]
assert rows[-1]["status"] == "pass"
dur = {case["id"]: case["audio_s"] for case in rows[0]["cases"]}
samples = defaultdict(list)
for row in rows:
    if row["type"] == "sample":
        assert row["stock_exact"]
        if row["phase"] == "warm":
            samples[row["arm"], row["case"]].append(row["wall_s"])

for arm in ("baseline", "candidate"):
    assert all(len(samples[arm, c]) == 12 for c in dur)
    seconds = sum(median(samples[arm, c]) for c in dur)
    print(f"{arm}: {sum(dur.values()) / seconds:.2f}x")
VERIFY
```

Expected: baseline `149.87x`, candidate `179.52x`. To regenerate the four documentation visuals, run `python3 -B scripts/render-doc-charts.py` ([source](../scripts/render-doc-charts.py)). It reads versioned benchmark receipts and needs no runtime assets. The [SM75 reproduction](cuda-attention96-experiment.md#reproduction) describes executable build and paired benchmark commands, source hashes and required asset staging. The [fail-closed paired harness](cuda-ab-harness.md) from `d7ef317` is now integrated; use `--baseline-sm75 0 --candidate-sm75 1` with the same binary to compare only the runtime selector.

## Read a result

Native engine RTFx: `audio_seconds / inference_s`, including read/split/frontend/encoder/decoder/requested alignment, excluding load and response delivery. Wall RTFx: client-observed request interval, including cold load when applicable. Corpus aggregate: Σ duration / Σ per-clip median warm wall latency.

Python reference inference timing starts after preprocessing/device transfer. CLI reports setup, first request and subsequent samples separately (warm null for one request). GPU host-side stage timers may misattribute asynchronous work; `peak_rss_kib` is process high-water mark.

## Evidence by weight path

Target: i7-10750H / GTX 1650 Ti Mobile (4 GB, SM75, no Tensor Cores); historical sustained power ceiling ~49 W. [Pinned 28-clip manifest](../benchmarks/manifests/cohere-nano-local-28.json).

| Checkpoint-path historical run; 6 threads, text only | Aggregate wall RTFx | Official exact |
|---|---:|---:|
| First native CPU | 2.109× | 28/28 |
| E27 CPU, optional panel/fusion | 12.535× | 28/28 |
| E50 CUDA | 112.35× | 28/28 |
| CrispASR Q8_0 Vulkan reference | ~25.68× | 27/28 |

E27 panel GEMM does not pass strict FP32 intermediate parity. [Historical report](final-report.md).

### Verify historical aggregates from JSONL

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

Expected: `112.35x; 28/28 exact`. CPU E27: [corresponding JSONL](../benchmarks/runs/native/native-pinned-cpu-gateup-samesession.jsonl).

### Historical packed CUDA Q8 screens

- Corpus: 26/28 exact official verbatim transcripts, boundary mode. French and Mandarin mismatch IDs in [follow-up](packed-q8-b1-followup.md). Stock-to-candidate parity ≠ official-reference parity.
- [E151](../benchmarks/runs/native/cuda-q8-151.jsonl): one English 25.68 s fixture, 1 host thread, boundary, 6 warm repeats, median wall 127.944 ms / 200.71×, text + 41 word intervals matched saved reference.
- [E152](../benchmarks/runs/native/cuda-q8-152.jsonl): later scratch screens with different variants, no promoted gain. Do not combine sessions or weight paths into matched speedups.
- [Studio smoke](tui.md#verification): cold wall 1.352 s; warm wall 0.185 s, engine 0.141 s. Separate example.
- Packed matrix allocation: 447.58 MiB, not total VRAM. [Memory breakdown](cuda-q8-150.md).

## Reproduce a comparison on your machine

For iterative batch-one CUDA development, use the [paired A/B harness](cuda-ab-harness.md). It runs a single resident engine at a time, checks complete stock and optional official outputs, fingerprints its controls, and supports generic CUDA-event operator adapters without requiring another runtime implementation.

Fix input/manifest, binary and weight digests, toolchain, backend, thread count, language/mode/timing, env flags. A/B and B/A in one session with predeclared warm-ups; retain every timed sample, medians/spread, full text/word intervals and alignment errors. Record clock, power, temperature, throttle/VRAM data; stop on hardware or correctness limits. Report reference vs stock parity separately; no human timing accuracy inferred.

[Native corpus harness](../benchmarks/native_benchmark.py):

```bash
python3 -B benchmarks/native_benchmark.py --binary build/nano/nano --device cpu --threads 6 \
  --mode text --sample-id en_us-1852__row_000300 --repetitions 3 --output outputs/cpu-example.jsonl

python3 -B benchmarks/native_benchmark.py --binary build/nano-q8/nano --device cuda --threads 1 \
  --cuda-q8 build/nano-q8/nano-q8.safetensors --mode boundary \
  --sample-id en_us-1852__row_000300 --repetitions 3 --output outputs/q8-example.jsonl
```

Omit `--sample-id` for full pinned corpus. Add `--compare BINARY` with independent `--compare-cuda-q8 PACK` as needed. Each arm accepts `--model` / `--compare-model`; optional source GGUF digests `--source-gguf` / `--compare-source-gguf` are caller-reported provenance, not pack identity verification. Default `outputs/native-benchmark.jsonl` (no overwrite). Configuration helpers tested historically. The later paired SM75 corpus execution used the dedicated fail-closed harness documented above. Legacy Vulkan effective-device reporting can be incorrect ([#2](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/issues/2)).

[Laptop-specific Q8 screen](../benchmarks/screen_cuda_q8.py) requires Intel thermal sysfs, NVML, taskset/uclampset, saved fixture and `build/nano-q8/`. On compatible idle host, override its tracked default output:

```bash
mkdir -p outputs
python3 -B benchmarks/screen_cuda_q8.py local-screen --warm 6 --output outputs/q8-local-screen.jsonl
```

Keep private inputs/captures out of source control. Do not infer human timing accuracy from stock parity. For long audio, record input duration, segment count, RSS and VRAM separately. [Run ledger](../benchmarks/run-ledger.csv) · [Stage checks](../benchmarks/native_parity.py) · [Experiment log](../progress.md).
