# Batch-one CUDA A/B harness

[Home](../README.md) · [Benchmark reference](benchmarks.md) · [Packed Q8 design](cuda-q8-150.md)

Use `benchmarks/cuda_ab.py` when iterating on a CUDA implementation. It runs only prebuilt executables; it never builds, installs, tunes clocks or modifies a kernel. Keep both control and candidate builds immutable for the duration of a run.

## Native engine: screen, then expand

From the harness checkout, point to the staged public assets and two independently built binaries. Supply their actual source subtrees (not whole checkouts), and optionally their CMake cache/build manifest files. The harness uses the **same** packed weight file, model metadata, input hashes, timing, prompt, thread count, device and dispatch environment in both arms. If your candidate still uses the original engine's CLI, nothing else has to be implemented.

```bash
ROOT=/path/to/checkout-with-public-assets
BASE=/path/to/baseline-checkout
CAND=/path/to/candidate-checkout
python3 -B benchmarks/cuda_ab.py engine \
  --baseline "$BASE/build/nano-q8/nano" --baseline-source "$BASE/native/nano" \
  --candidate "$CAND/build/nano-q8/nano" --candidate-source "$CAND/native/nano" \
  --baseline-build-info "$BASE/build/nano-q8/CMakeCache.txt" \
  --candidate-build-info "$CAND/build/nano-q8/CMakeCache.txt" \
  --asset-root "$ROOT" --model "$ROOT/models/cohere-transcribe-2.0-nano" \
  --pack "$ROOT/build/nano-q8/nano-q8.safetensors" \
  --sample-id en_us-1852__row_000300 --timing boundary --threads 1 \
  --blocks 2 --warmup 1 --repeats 3 --timeout 60 \
  --telemetry nvidia-smi --output outputs/attention96-screen.jsonl
```

- Start with one clip, then add representative short/long clips via repeated `--sample-id`, then omit it for all 28. Keep timing modes (`none`, `ctc`, `boundary`) and transcript modes separate runs.
- `--gate stock` (default) requires **every** output, including warm-ups and cold requests, to preserve the first baseline's exact transcript, complete interval list and chunk count. Both arms must report CUDA, packed Q8 and the same host thread count; malformed timestamps or alignment errors fail. It separately reports exact official text and official intervals for each case. `--gate official` additionally demands exact equality to the pinned official text and all requested intervals; it is intentionally stricter (stock packed Q8 historically matches 26/28 official texts). Human timestamp accuracy is not measured.
- No unrelated environment differences: inherited NANO/OMP/BLAS/CUDA tuning flags are cleared, explicit CUDA device selection retained. Repeat `--env NAME=VALUE` for shared controls, e.g. `--env NANO_CUDA_Q8_GRAPH=1`. Use two distinct prebuilt binaries to isolate candidate code, or supply both `--baseline-sm75 0 --candidate-sm75 1` for a matched same-binary stock versus combined SM75 experiment. In the latter case both modes, per-arm environment hashes and native effective-dispatch diagnostics are recorded. Every optimized process must show positive applicable kernel dispatch/capture counts; mode headers, shape-fallback tags and zero-only counters cannot pass. The same effective GPU must be used across arms; increased CPU fallback or loss of stock resident boundary coverage fails the run. Valid shape-selected tail alternatives and non-applicable kernels are separately reported. See [actual T4 dispatch evidence](t4-qualification.md). Device, host threads, input and pack remain shared. Stage/environment/asset changes during a run invalidate its result.
- Optional `--source-gguf` records a caller-supplied GGUF digest; run the existing pack checker separately if you need conversion/inversion validation.

## What a pair measures

`--blocks` is an **even** count, at least two. Each pair is A/B, then B/A, repeated. In each arm block only one resident child exists, important on a 4 GB GPU. Each child receives one separate cold request of the first case, then the requested case warmups and measured repeats in the same order. It exits before the other arm starts. Process spawn plus first request is recorded as cold wall time, engine model-load time separately. OS cache state is not forced cold. All warm latency figures exclude cold requests and warmups, without discarding outliers.

The raw exclusive-create JSONL includes the control/asset/source/binary digests (rechecked at the end), host libc identifier, request case shapes and order, every measured result, block/arm IDs, stage and wall intervals, quality checks, local stderr tails, and final status. The success summary reports each case's warm medians, paired-block latency changes, and aggregate RTFx = sum of clip durations / sum of per-clip medians, separately for wall and engine. Negative latency change means quicker; positive RTFx change means greater throughput. Compare only within one completed run with its recorded configuration, not pooled runs on incompatible power, weights or modes. Host GPU stage times may include deferred asynchronous work; they are not CUDA events.

An invalid reply, timeout (including partial lines), nonzero exit, changed artifact, alignment warning or quality mismatch fails the run and leaves the raw diagnostic record with no success summary. No hidden temperature cap or clock change is applied. Optional `nvidia-smi` telemetry captures temperature, power, clocks, memory and available CPU package/throttle counters **between blocks**, outside measured intervals. It is a coarse snapshot, not continuous monitoring. If requested telemetry is unavailable the run fails rather than pretending it exists. Respect the device's own protections and avoid concurrent inference/builds; stop manually if conditions are unsafe or unrepresentative. An optional `--settle` pause follows each arm block.

## Isolate a CUDA operator

Write a tiny persistent JSONL adapter around a prebuilt operator or kernel benchmark. The harness launches argv directly, no shell. Identical case requests go to both arms. An adapter must create deterministic input from the case, reuse its intended CUDA context/buffers, check output against its own declared reference, record synchronized CUDA-event elapsed time, and produce **one** response line per case; stderr is available for logs. Do not include host setup or unsynchronized kernel enqueue time in the reported event interval.

Example local synthetic case file (one JSON object per line; include any additional necessary shape/control fields):

```json
{"id":"attention96-321","shape":{"head_dim":96,"frames":321,"heads":8},"dtype":"f32","seed":7,"iterations":100}
```

Adapter response contract (replace digest placeholders with 64 lowercase hex characters):

```json
{"id":"attention96-321","device":"cuda","valid":true,"iterations":100,"input_sha256":"<sha256>","output_sha256":"<sha256>","cuda_event_ms":0.125}
```

`cuda_event_ms` is **elapsed CUDA-event milliseconds divided by iteration count**, not total. The harness treats this as adapter-reported evidence and cannot verify that an adapter used actual CUDA events; that implementation belongs in the operator adapter. `valid` must be a real computed correctness gate, never hard-coded in production. Inputs and outputs must have exact digest equality against the baseline; an optional `expected_output_sha256` in the case file adds a known-reference digest gate (not forwarded to the adapter). This doesn't permit a tolerance-based result to masquerade as exactness.

```bash
python3 -B benchmarks/cuda_ab.py operator \
  --cases outputs/attention96-cases.jsonl \
  --baseline-command '["/absolute/path/baseline-adapter"]' \
  --candidate-command '["/absolute/path/candidate-adapter"]' \
  --baseline-source /absolute/path/baseline-sources \
  --candidate-source /absolute/path/candidate-sources \
  --blocks 4 --warmup 2 --repeats 5 --output outputs/attention96-operator.jsonl
```

The operator summary identifies per-case adapter-reported event medians and paired wall+event changes, not engine RTFx. The executable/regular file argv digests and supplied source identity are recorded; if an adapter dynamically loads another artifact, include its exact digest in the supplied build manifest. No operator implementation or CUDA benchmark result is included here.

**No-weight test:** `PYTHONPATH=src python3 -B -m unittest discover -s tests -p test_cuda_ab.py -v`. Synthetic fake children test the actual CLI/wrapper, A/B and B/A order, strict quality failures, truncated/partial response timeout, nonzero shutdown, exclusive evidence, and the synthetic native engine protocol. No real model or GPU is required. Keep captures in ignored `outputs/`; raw transcript/stderr may be sensitive and should not be published without review.
