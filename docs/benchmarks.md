# B=1 benchmark reference

[Home](../README.md) · [Setup](getting-started.md) · [Audit](repository-audit.md) · [Optimization contributions and latency accounting](optimization-results.md)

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

### Packed CUDA Q8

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

Omit `--sample-id` for full pinned corpus. Add `--compare BINARY` with independent `--compare-cuda-q8 PACK` as needed. Each arm accepts `--model` / `--compare-model`; optional source GGUF digests `--source-gguf` / `--compare-source-gguf` are caller-reported provenance, not pack identity verification. Default `outputs/native-benchmark.jsonl` (no overwrite). Configuration helpers tested; fresh packed corpus execution pending. Legacy Vulkan effective-device reporting can be incorrect ([#2](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/issues/2)).

[Laptop-specific Q8 screen](../benchmarks/screen_cuda_q8.py) requires Intel thermal sysfs, NVML, taskset/uclampset, saved fixture and `build/nano-q8/`. On compatible idle host, override its tracked default output:

```bash
mkdir -p outputs
python3 -B benchmarks/screen_cuda_q8.py local-screen --warm 6 --output outputs/q8-local-screen.jsonl
```

Keep private inputs/captures out of source control. [Run ledger](../benchmarks/run-ledger.csv) · [Stage checks](../benchmarks/native_parity.py) · [Experiment log](../progress.md).
