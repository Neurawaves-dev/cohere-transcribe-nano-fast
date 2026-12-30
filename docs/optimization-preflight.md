# Optimization research preflight

> **Historical preflight, 2026-12-08.** The asset hashes are still useful as provenance, but the local environment and test status below describe that session. Follow [the current build guide](getting-started.md) and [measured record](benchmarks.md) for runtime use.

**Checked:** 2026-12-08
**Target:** local Cohere Transcribe 2 Nano inference, CPU first; GPU as a
separate comparison path.

This preflight was updated after installing the staged CrispASR artifacts into
the project workspace and running ABI/runtime checks. The 28-clip pinned
reference corpus now has recorded text-only CrispASR CPU/Vulkan runs and a
recorded torch-reference transcript check matching all 28 clips exactly, under
[`benchmarks/runs/`](../benchmarks/runs/). The standalone no-GGML runtime in
[`native/nano/`](../native/nano/) has been smoke-verified on one pinned fixture
across text, CTC timing, boundary timing, and supplied-text forced alignment,
but no native corpus parity or benchmark record exists yet under
`benchmarks/runs/` or in
[`benchmarks/run-ledger.csv`](../benchmarks/run-ledger.csv). The 12-clip
synthetic-data corpus has text-only CPU/Vulkan measurements, plus a
three-clip Vulkan timing and word-time comparison for 10 ms boundary and 80 ms
CTC modes. The comparison uses an external independent timestamped ASR output;
human-annotated timestamp accuracy and forced alignment remain untested.
CrispASR stays the installed performance baseline and optional source-level
reference. A native CUDA 13.4 sm_75 compile-and-run probe also succeeded, so
CUDA C++ is a viable optional kernel lane without PyTorch.

## Host and runtime status

| Item | Observed state | What it means for the study |
|---|---|---|
| CPU | Intel Core i7-10750H, 6 cores / 12 threads, AVX2, no AVX-VNNI | Use AVX2-specific paths; test 1, 2, 4, 6, and 12 threads rather than assuming the maximum wins. |
| Memory | 11 GiB RAM; about 7.5 GiB available at check time; 4 GiB swap | Watch peak RSS and avoid loading multiple full model copies together. |
| GPU | GeForce GTX 1650 Ti, compute capability 7.5, 4 GiB VRAM; NVIDIA driver 620.70.06 loaded | CUDA 13.4 at `/opt/cuda` compiled and ran a native `sm_75` probe. CUDA PyTorch is absent but not required for custom CUDA C++ kernels. |
| Vulkan | Loader 1.4.363; CrispASR CLI and C++ ABI both transcribed with the GTX 1650 Ti explicitly selected | On the 12-clip synthetic set, Python Session Q8_0 measured 30.51x aggregate RTFx versus 13.13x CPU. CLI returned all word/CTC timestamps for three English lengths. Against external timestamped ASR, both predicted boundaries were within 80 ms for 98–100% of matched boundary-mode words and 92–98% of matched CTC-mode words. This is not a human-annotated accuracy score. |
| Python 3.14 | PyTorch 2.14.0 CPU-only; Transformers 5.5.4; local `AutoConfig` probe does not recognize `cohere_asr_v2`. CrispASR's independent checkpoint-based PyTorch reference is available in the source checkout. | One French fixture matched its pinned transcript exactly with explicit `fr` prompt and 4 threads. This is not the upstream Transformers implementation; the recorded corpus text check covers all 28 pinned clips, while human-labeled timestamp checks remain. CUDA PyTorch is unavailable. |
| Python 3.12 | Python 3.12.13; project `.venv` has CrispASR 0.8.57+vulkan, NumPy 2.5.5, and pip 25.0.1. The default Python 3.14 environment remains CPU-only PyTorch / Transformers 5.5.4 without `cohere_asr_v2`. | Keep native smoke/runtime work in the project venv; the official Transformers reference still needs a compatible environment. |
| Native toolchains | GCC 16.2, Clang 23.1, stable Rust 1.100.1, Cargo 1.100.1, NASM 3.02, CUDA 13.4 | C, C++, Rust, and assembly are all available. Choose by measured speed, correctness, build cost, and footprint; a native CUDA probe runs on the GTX 1650 Ti. |
| Disk | About 8.0 GB free after installing and extracting the staged runtime | Sufficient for this benchmark and targeted standalone CPU/Vulkan/CUDA builds on this machine. Reuse build/compiler caches and monitor free space. The upstream 12 GB figure is conservative guidance, not a hard gate here. |

One clip from the pinned 28-sample reference set has run through the native CPU
CLI, Vulkan CLI, and C++ session ABI; those remain smoke checks. The separate
synthetic corpus supplies a 12-sample text-only comparison and a three-clip
English timestamp timing and cross-system agreement check. The reference times
come from an external timestamped ASR, not human labels; they expose large
offsets and regressions but do not establish absolute timing accuracy.

## Rebuild readiness and source provenance

The readiness recheck on 2026-12-08 confirmed CMake 4.5.0, GCC 16.2.1, Vulkan
loader and headers 1.4.363, and the CrispASR CLI plus C++ ABI smoke executable.
The packaged CLI reports CrispASR 0.8.57, release commit `328e046a`, with CPU
and Vulkan backends. Diagnostics explicitly enumerate the Intel iGPU and GTX
1650 Ti, and the C++ ABI smoke caller loads the matching shared library.

Keep runtime and source revisions separate in all results. The local source
checkout at `../cohere-transcribe-2-optimization/CrispASR` is at `17ea92225`,
newer than the packaged release, and currently has pre-existing uncommitted
plan/document edits. Preserve that checkout. Before changing CrispASR code,
create a clean worktree at the intended baseline commit and follow its local
`AGENTS.md` instructions. For a direct comparison with the installed bundle,
start from `328e046a`; benchmark a newer source revision as a separate runtime.

The current root volume has about 8.0 GB free, and no separate fast data volume
is mounted. This is sufficient for the benchmark and the planned targeted
standalone CPU/Vulkan/CUDA compilation on this machine. Preserve the configured
build tree and caches, and check free space before large build stages.
CrispASR's upstream 12 GB recommendation is conservative guidance rather than
a blocker here. The current shell's `LD_LIBRARY_PATH` also contains a path
under the unmounted data volume. CrispASR's packaged binaries resolve their
bundled libraries, but clear that stale variable for future A/B commands with
`env -u LD_LIBRARY_PATH` and record any environment overrides.

## Model, weights, and corpus on disk

| Asset | Local file | Size | SHA-256 |
|---|---|---:|---|
| Official Cohere Nano Safetensors | `models/cohere-transcribe-2.0-nano/model.safetensors` | 912,147,414 bytes | `4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14` |
| CSTR CrispASR Q8_0 GGUF | `models/cohere-transcribe-2-nano-crispasr-q8_0/cohere-transcribe-2-nano-q8_0.gguf` | 504,498,240 bytes | `190d17c4cc5eb57cea55d4b8dae41ec1c033c6f7e8a7bd1efcd526d0cc4e9037` |
| Bundled sample manifest | `models/cohere-transcribe-2.0-nano/tests/samples.json` | 427,175 bytes | `d579d56fb44f8d6e8a2c2b7c4d7dc9f3908aaa51dc1a13ae18473ca28396a193` |
| Bundled sample audio | `models/cohere-transcribe-2.0-nano/tests/audio/` | 28 WAV files; 16 MB total | All hashes match the source manifest. |
| Generated corpus manifest | `benchmarks/manifests/cohere-nano-local-28.json` | 28 sample IDs and audio hashes | `2b6f4fa6ec03eb240d8294fa2e085451f64602e8ff9aa11eb9e13ae2578d96f7` |

All 28 WAV hashes were checked against the `audio_sha256` values in the source
`samples.json` and matched. The generated manifest records sample IDs,
languages, durations, paths, byte sizes, and audio hashes; reference transcripts
remain in the source file.

The bundled `samples.json` hash differs from the Nano sample-set hash pinned in
the local CrispASR parity manifest
(`6f1b22ca469c5e16bd7f2651bdc3c2006c35b58e41278cdd7000efec37c46449`). Treat
the bundled corpus and CrispASR's parity corpus as separate until their sample
IDs, audio, and reference text have been compared. Do not report a result on
one as reproducing the other's published 56/58 parity result.

## Generated synthetic corpus

The separate synthetic speech set contains 12 clips: short, medium, and long
English, Spanish, French, and Arabic speech, generated with external TTS voices. Source files, reference prompts,
receipts, converted 16 kHz PCM WAVs, and hashes are retained outside this
repository.
These are content-domain-shifted synthetic clips, not human-recorded test
speech and not a replacement for the pinned 28-clip reference corpus.

The Q8_0 CrispASR text-only run used six threads, one excluded warm-up per clip,
and three measured repetitions. CPU processed 327.24 audio seconds in 24.91
seconds of summed sample medians (13.13x aggregate RTFx); NVIDIA Vulkan took
10.72 seconds (30.51x), a 2.32x lower summed latency. Both produced identical
transcripts with pooled WER 0.336% and CER 0.079%; 9 of 12 normalized references
matched exactly. Word timestamps were not requested in this run. Full per-clip
metrics and transcripts are retained outside this repository.

## CTC head report to keep in scope

A local review of the reported Nano CTC outlier confirmed that
`aux_ctc.heads.8.net.1.weight` row 8834 has an unusually large norm and bias.
The reported near-total per-frame probability collapse was not reproduced in
the review. The CrispASR converter's CTC class mapping also differs from the
decoder tokenizer mapping, so decoder token ID 8834 must not be assumed to be
CTC class 8834. Existing reference-constrained Viterbi alignment is expected to
cancel a per-frame normalizer when that class is not in the supplied target;
free decoding, absolute confidence, or paths containing the affected class
need separate checks. Do not mask the row by default. Verify logits and class
mapping against the exact checkpoint/runtime before making any change. See the detailed CTC head review at
`CrispASR/docs/cohere-transcribe-2-nano-ctc-head-review.md` in the historical
comparison checkout; it is not bundled here.

The optimization source folder contains a CrispASR wheel plus standalone Vulkan
application and library archives. These are not Vulkan-only: the wheel bundles
`libcrispasr.so`, `libggml-cpu.so`, and `libggml-vulkan.so`; the library archive
contains the native shared libraries and public `crispasr.h` and
`crispasr_session.h` headers; the application archive contains `crispasr` and
`crispasr-quantize` executables. The public header declares a C ABI with
`extern "C"`, so C++ applications can call it. The archives contain compiled
libraries and headers, not the `.cpp` implementation sources. The full CrispASR
source checkout is available at
`../cohere-transcribe-2-optimization/CrispASR`; use the extracted release
libraries as a frozen baseline and make kernel changes in the source checkout.
Only the official Safetensors and CSTR Q8_0 GGUF are staged in the target
project's model directory; F16, Q6_K, Q5_K, and Q4_K GGUF test files are not yet
present.

The installed wheel is in `.venv` (Python 3.12). The standalone CLI and
development headers/libraries are extracted under
`third_party/crispasr-0.8.57-vulkan/{app,lib}`. A small C++ caller lives in
[`native/crispasr-abi-smoke`](../native/crispasr-abi-smoke/README.md): it links
`libcrispasr.so`, includes `crispasr.h` and `crispasr_session.h`, and calls the
exported `extern "C"` ABI. This machine's source archives are in the sibling
`../cohere-transcribe-2-optimization` directory. To recreate the local staging
from that directory:

```bash
python3.12 -m venv .venv
.venv/bin/python -m ensurepip --default-pip
.venv/bin/python -m pip install \
  ../cohere-transcribe-2-optimization/crispasr-0.8.57+vulkan-py3-none-manylinux_2_35_x86_64.whl
mkdir -p third_party/crispasr-0.8.57-vulkan/{app,lib}
tar --strip-components=1 -xzf \
  ../cohere-transcribe-2-optimization/crispasr-linux-x86_64-vulkan.tar.gz \
  -C third_party/crispasr-0.8.57-vulkan/app
tar --strip-components=1 -xzf \
  ../cohere-transcribe-2-optimization/libcrispasr-linux-x86_64-vulkan.tar.gz \
  -C third_party/crispasr-0.8.57-vulkan/lib
```

The local model weights, audio fixtures, Python environment, build products,
and extracted native bundle are excluded from Git; the manifests, source, and
setup commands remain in the project.

## Quick runtime and ABI smoke checks

| Check | Result |
|---|---|
| Python wheel import | Passed: `crispasr==0.8.57+vulkan` imports from `.venv`; its shared libraries resolve, including `libggml-cpu.so` and `libggml-vulkan.so`. |
| Native CLI | Passed: version 0.8.57, build `328e046a`, reports `cpu,vulkan`; `cohere_v2` is registered. Diagnostics see the GTX 1650 Ti and CPU. |
| C++ ABI link/load | Passed: `crispasr_abi_smoke` compiled and printed `version=0.8.57 progress=-1`. |
| Safetensors text reference | Passed on one fixture: CrispASR's independent PyTorch reference loaded the official checkpoint and exactly matched `fr_fr-1765__row_000184` in verbatim French mode with 4 threads. This reference path does not implement the complete upstream processor/timestamp workflow. |
| CPU transcription | Passed: Q8_0 GGUF, 9.96-second French fixture, `--gpu-backend cpu`, 4 threads. Runtime reported CPU backend and repacked 334 tensors into a 430 MiB `q8_0_4x8` buffer; every output exactly matches `outputs.verbatim`. With `CRISPASR_COHERE_V2_BENCH=1`, four same-process reps were 0.87, 0.79, 0.84, 0.90 s; after discarding the first, median 0.84 s / 11.9x RTFx. |
| Vulkan transcription | Passed: same model/audio with explicit `-dev 1`; diagnostics restricted Vulkan to the GTX 1650 Ti, reported as `Vulkan0`. Every output exactly matches the same reference. Four same-process reps with the pipeline-cache debug flag off were 0.28, 0.22, 0.23, 0.24 s; after discarding the first, median 0.23 s / 43.3x RTFx. |
| C++ session ABI transcription | Passed: `crispasr_abi_transcribe` opened the same Q8_0 model through `crispasr_session_open_explicit`, reported backend `cohere_v2`, and returned the same transcript with `GGML_VK_VISIBLE_DEVICES=1`. |

The earlier isolated Vulkan run reported 4.81 s / 2.1x on its first invocation;
that number was cold and ran while `GGML_VK_PIPELINE_CACHE_DEBUG=1`. CrispASR's
benchmark guide says to discard the first cold run because first use warms
JIT/pipeline caches. In the repeated in-process run, warm Vulkan reached a
0.23-second median versus 0.84 seconds on CPU (about 3.7x faster) on this one
clip. The CPU run had direct convolution, encoder flash, fused GLU, and AVX2
Q8_0 repacking enabled; the Vulkan run had batch 1 and those Cohere switches
off. These results establish a useful initial lead, not a general performance
claim: only one 10-second clip and three measured reps per arm were used. The
Vulkan release does not silently fall back when Vulkan is unavailable, while
explicit `--gpu-backend cpu` selection did work. No inference was run through
Transformers and no timestamp output was requested in those smoke checks.

The repeatable smoke invocations are:

```bash
APP=third_party/crispasr-0.8.57-vulkan/app/crispasr
MODEL=models/cohere-transcribe-2-nano-crispasr-q8_0/cohere-transcribe-2-nano-q8_0.gguf
AUDIO=models/cohere-transcribe-2.0-nano/tests/audio/fr_fr-1765__row_000184.wav

"$APP" --backend cohere_v2 --gpu-backend cpu -m "$MODEL" -f "$AUDIO" -l fr -t 4 -nt
"$APP" --backend cohere_v2 --gpu-backend vulkan -dev 1 -m "$MODEL" -f "$AUDIO" -l fr -t 4 -nt
GGML_VK_VISIBLE_DEVICES=1 build/crispasr-abi-smoke/crispasr_abi_transcribe "$MODEL" "$AUDIO" fr
```

For the native C++ comparison, use GGUF for CrispASR and the official
Safetensors for the quality reference. The installed Transformers loader still
does not recognize `cohere_asr_v2`, but CrispASR's independent PyTorch helper
ran against the official Safetensors and matched one local French fixture in
that smoke check, with the later recorded corpus check matching all 28 pinned
clips exactly. It is a text-only reference path, not the upstream Transformers
implementation; timestamp-API coverage remains to be checked. A direct Safetensors
runtime path is not part of the staged CrispASR setup. Keep conversion and
quantization provenance explicit when creating additional native test weights.

The reusable text-reference check is
[`benchmarks/reference_corpus_check.py`](../benchmarks/reference_corpus_check.py).
On this machine run it with the existing system Python 3.14 environment, which
has CPU-only PyTorch, safetensors, and soundfile installed. It verifies audio
hashes against both manifests and reports exact transcript matches; it does
not report model performance or evaluate timestamps:

```bash
env -u LD_LIBRARY_PATH python benchmarks/reference_corpus_check.py \
  --sample-id fr_fr-1765__row_000184 --threads 4
env -u LD_LIBRARY_PATH python benchmarks/reference_corpus_check.py --threads 4
```

## Readiness gates

| Work lane | Ready now? | Gate before measuring |
|---|---|---|
| Text-only model reference | Recorded on pinned corpus | The independent checkpoint-based PyTorch reference matched all 28 pinned clips exactly in the record under [`benchmarks/runs/`](../benchmarks/runs/). The upstream Transformers loader remains incompatible with the installed version. |
| Timestamp reference | Cross-system check on 3 English clips | CrispASR boundary/CTC word times were compared with external ASR word segments over three runs. Every transcript matched; timing differences were small, but the reference grid is 80 ms and some reference words have zero duration. Human-annotated timestamp accuracy and forced alignment remain unverified. |
| CrispASR CPU baseline | Pinned-corpus run recorded | Text-only pinned-corpus runs are recorded under [`benchmarks/runs/`](../benchmarks/runs/) at 6 threads with warm-up excluded; a thread-count sweep and Q8_0 repack dispatch evidence remain open. Current free space is adequate for this lane. |
| CrispASR Vulkan GPU | Pinned-corpus run recorded | Text-only throughput covers the pinned 28 clips and the 12-clip synthetic set; timestamp timing and external-ASR comparison cover short/medium/long English. Cross-system timing for the other languages and any absolute timestamp-accuracy claim remain open; keep device selection explicit and GPU results separate. |
| PyTorch CUDA baseline | No | Current PyTorch is CPU-only. A separate CUDA-enabled environment would be needed; do not conflate it with the Vulkan path. |
| Local quality corpus | Partly | The 28 audio hashes are pinned, the torch-reference transcript check is recorded for all 28 clips, and CrispASR pinned-corpus text-only runs are recorded under [`benchmarks/runs/`](../benchmarks/runs/); reconcile the bundled set with CrispASR's distinct parity set before claiming parity. |
| Standalone CPU/Vulkan/CUDA runtime build | CPU runtime smoke-verified | The CPU runtime in [`native/nano/`](../native/nano/) exists and was smoke-verified on one pinned fixture across text, CTC timing, boundary timing, and supplied-text forced alignment; recorded native corpus parity and benchmark results are still pending, and no native rows exist in [`benchmarks/run-ledger.csv`](../benchmarks/run-ledger.csv). The current 8 GB free is sufficient for targeted builds on this machine, CUDA 13.4 successfully ran an sm_75 probe, and the upstream 12 GB recommendation is conservative, not a hard gate. Reuse configured build/cache artifacts and monitor space. |

## Recommended research sequence

1. **Freeze provenance.** Record repository revisions, model and GGUF hashes,
   converter flags, sample IDs, per-file audio hashes, and reference transcript
   source. Keep the bundled 28-clip suite separate from CrispASR's pinned suite
   until reconciled.
2. **Expand the text reference.** The independent checkpoint-based PyTorch
   reference has been run over the 28 pinned fixtures and matched their
   verbatim transcripts on all 28 clips in the record under
   [`benchmarks/runs/`](../benchmarks/runs/). Keep the result distinct from
   upstream Transformers. Prepare a
   compatible Transformers environment when evaluating the model-card
   timestamp APIs; the failed `AutoConfig` probe is not a model result.
3. **Establish the CPU baseline.** The packaged CrispASR CPU route is installed
   and passed a one-clip Q8_0 smoke with AVX2 `q8_0_4x8` repacking.
   Pinned-corpus text-only CPU/Vulkan runs are now recorded under
   [`benchmarks/runs/`](../benchmarks/runs/) at 6 threads; a thread-count sweep
   remains open. Compare the official Safetensors and the existing Q8_0
   artifact as matched references. The independent no-GGML runtime in
   [`native/nano/`](../native/nano/) is the main optimization target, with
   recorded corpus parity and benchmark results still pending; keep CrispASR
   source changes optional. Reuse cached build artifacts
   and monitor free space during compilation. Add lower-bit formats only when
   quality and storage support the comparison.
4. **Profile before specializing.** Separate audio preprocessing, encoder,
   decoder, and timestamp-head costs. Within the encoder, profile convolution,
   projections, attention, SwiGLU, normalization, and memory movement. Change
   one dispatch or kernel hypothesis at a time.
5. **Evaluate timestamps as separate workloads.** Measure text-only, 80 ms CTC,
   10 ms boundary timing, and forced alignment independently. Confirm whether
   CTC-only execution computes the unused boundary head before optimizing it.
6. **Measure GPU lanes separately.** CrispASR Vulkan passed a one-clip smoke
   with explicit NVIDIA device selection. CUDA 13.4 compiled and ran a native
   sm_75 probe, so compare a custom CUDA C++ implementation with Vulkan without
   installing CUDA-enabled PyTorch. Gather controlled batch-1 results after
   the CPU baseline. Keep CPU, Vulkan, and CUDA throughput, quality, and memory
   results in separate tables.
7. **Use a controlled search.** Separate cold load from warm inference; retain
   every sample; alternate baseline and candidate runs; report medians and
   spread, RTFx, latency, stage timings, peak memory, and quality. Compare
   single-stream latency separately from multi-file throughput. Accept a
   change only if its gain exceeds measured noise and passes the declared
   transcript/timestamp quality gate.

The optimization target is the best measured Pareto point on this machine, not
an asserted mathematical global optimum. Use a practical plateau rule and keep
the run ledger so later kernel work starts from reproducible evidence.

## Immediate next steps

- Use the generated hash-pinned corpus manifest at
  `benchmarks/manifests/cohere-nano-local-28.json`; reconcile its source corpus
  with CrispASR's pinned sample set before comparing those results.
- Prepare an isolated Transformers environment for the official BF16 reference.
- The 28-clip text reference is recorded; next for the native runtime is a
  recorded corpus parity and timing/quality baseline under `benchmarks/runs/`
  and in `benchmarks/run-ledger.csv` (none exists yet for `native/nano/`);
  evaluate timestamp modes separately.
- Extend the recorded pinned-corpus CPU/Vulkan text-only comparison with a
  thread-count sweep and separate timestamp workloads; retain warm-up samples
  and report the run spread in
  [`benchmarks/run-ledger.csv`](../benchmarks/run-ledger.csv).
- Reproduce the quick three-length batch and cross-system score with
  the external-corpus benchmark scripts (retained outside this repository); extend it to the
  other languages and obtain human or pinned official word-time references
  before claiming absolute timestamp accuracy.
- Recheck available space before large build stages, while reusing the local
  build cache; the upstream 12 GB recommendation is not a blocker on this host.
- Treat CrispASR and GGUF as comparison paths. The primary implementation is
  the minimal, model-specific runtime in [`native/nano/`](../native/nano/),
  which builds without GGML with FP32/OpenBLAS linears and an optional CUDA
  linear backend behind an off-by-default option; AVX2/FMA dispatch, quantized
  kernels, and recorded corpus results remain open. Preserve word-level
  timestamp functionality as an acceptance requirement.

See [architecture.md](architecture.md), [research-review.md](research-review.md),
and [optimization-goal-prompt.md](optimization-goal-prompt.md) for model
structure, source findings, and the iterative implementation brief.
