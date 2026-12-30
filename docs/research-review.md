# Research review: optimizing Cohere Transcribe 2 Nano locally

> **Historical source review, 2026-12-08.** Read its conclusions with the [reverification corrections](reverification-discrepancies.md). For current implementation and priorities see [the source map](README.md) and [audit](repository-audit.md).

**Reviewed:** 2026-12-08
**Scope:** local inference, CPU first; target laptop is an Intel Core i7-10750H
(6 physical cores / 12 threads, AVX2, no AVX-VNNI) with an NVIDIA GTX 1650 Ti
Mobile (Turing). The current PyTorch is CPU-only. The NVIDIA driver is loaded
and Vulkan enumerates the GTX 1650 Ti. A repeated, same-process warm
CPU/Vulkan comparison shows a local Vulkan lead on one short clip; a
full-corpus GPU performance profile remains outstanding.

This document records direct reads of the model cards and repository source
documents listed at the end. Repository benchmark numbers are evidence about
their reported machine and configuration. They are candidate hypotheses for
this laptop, not expected speedups.

A line-by-line reverification of the claims below against the projects
themselves, with corrections and clarifications, is recorded in
[reverification-discrepancies.md](reverification-discrepancies.md). Where the
two documents differ, the reverification document should be read as the
correction.

## Executive summary

1. **CrispASR is the closest implementation reference.** Its `cohere_v2`
   runtime targets Cohere Transcribe 2 and Nano and documents architecture-aware
   CPU options, AVX2 Q8 repacking, optional timestamp heads, parity tooling, and
   backend-specific benchmark results.
2. **The most directly relevant CPU lead is repacked Q8_0 on AVX2.** CrispASR
   reports an AVX2-specific layout improving single-thread encoder and decoder
   times. Measure it against the current baseline on the i7 before selecting it.
3. **Transcribe 2 Nano has two timing resolutions, plus standalone forced
   alignment.** The 80 ms CTC route and the 10 ms word-boundary route should be
   benchmarked separately. First-generation Cohere Transcribe had no native
   timestamps.
4. **TSTT contributes strong kernel and dispatch patterns, not a drop-in model
   runtime.** Its optimized model is a different FastConformer with CTC/TDT
   decoding; its top benchmark uses AVX-VNNI, which this CPU does not have.
5. **The machine-code projects show the value of custom kernels and exactness
   gates.** Their numbers are Qwen text-generation results on a 48-core EPYC,
   and do not predict speech throughput on a six-core laptop.
6. **Use a measured search with a quality gate and plateau rule.** These sources
   support finding the best reproducible configuration tested under a stated
   budget. They cannot establish a mathematical global optimum over all
   implementations and configurations.
7. **ruNNtime is a useful GPU scheduling reference, not a CPU backend or a
   Cohere implementation.** Its WebGPU-only design has relevant decode batching,
   dispatch fusion, and shape-specific quantized matmul ideas. Its ASR results
   are Moonshine measurements on an Apple M2 Pro.

## Cohere Transcribe 2 Nano architecture and timestamp behavior

Nano is a 450M-parameter Conformer encoder-decoder. It converts audio to
log-Mel features, runs a FastConformer encoder, and autoregressively decodes
text with a Transformer decoder using grouped-query attention. CrispASR's
architecture notes distinguish Nano's 24 encoder blocks at width 768 and 4
decoder layers from the larger model's 48 blocks at width 1280 and 8 decoder
layers. Nano's decoder width is 1024, with 8 query heads and 4 KV heads. The
encoder uses convolution subsampling, SwiGLU feed-forwards, RoPE attention,
QK normalization, and a convolution module; the decoder uses GQA, cross
attention, SwiGLU, and a tied output head. [Cohere model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano),
[CrispASR Cohere V2 architecture](https://github.com/CrispStrobe/CrispASR/blob/main/docs/architecture.md#cohere_v2)

### Two timing heads and two resolutions

The Nano model card describes two small timing heads and the Cohere docs state
that Transcribe 2 is trained with Bayes Risk CTC for timestamp prediction. The
runtime-facing paths are:

| Path | Resolution | Use |
|---|---:|---|
| CTC timestamps | 80 ms | Lower-resolution timing; the model card says the vLLM integration uses this path. |
| Word-boundary timestamps | 10 ms | Refines word boundaries around CTC anchors; use the Transformers path when full 10 ms precision is required. |
| Forced alignment | 80 ms or 10 ms | Align a supplied transcript to audio without autoregressive transcript generation; choose CTC-only or boundary-refined output. |

The model card's 10 ms example requests `return_alignment_logits=True` and calls
`processor.align_word_timestamps`. Its 80 ms route requests
`return_word_timestamp_logits=True`. For forced alignment, it runs the encoder,
computes alignment logits, then aligns the provided transcript. The card says
Chinese and Japanese are timed token by token; other listed languages are timed
word by word. Timing evaluation is reported for English, French, and Dutch.
[Nano timestamp and forced-alignment examples](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)

The first-generation `cohere-transcribe-03-2026` card explicitly says it has no
timestamps or speaker diarization; the second generation adds native word-level
timing. [First-generation card](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026)

### Consequences for this runtime

- Keep four workload labels distinct in the API and benchmark output: text
  only, text plus 80 ms CTC timing, text plus 10 ms boundary timing, and forced
  alignment of supplied text.
- The current `--timestamps` implementation requests alignment logits and
  exposes the 10 ms Transformers path. The 80 ms CTC route and standalone
  forced-alignment command are not yet exposed by this wrapper.
- Omit timestamp heads on text-only calls when the backend supports that path.
  Measure the actual saving: the encoder is shared work, while the timing heads
  add their own work and may tap intermediate encoder states.
- Score 80 ms and 10 ms results against their own timing-quality thresholds.
  They are distinct accuracy/latency points rather than interchangeable output
  modes.
- Forced alignment avoids text-generation decode when a transcript is already
  available, but still requires the audio encoder and alignment computation.

### Reported CTC head outlier

A report on the Nano checkpoint identified an unusually large row 8834 in
`aux_ctc.heads.8.net.1.weight`, with a bias above the row median. The row norm
and bias outlier were confirmed in the local review, but the reported
near-total per-frame probability collapse was not reproduced. The local
CrispASR conversion mapping shows that CTC class 8834 is not decoder tokenizer
ID 8834; the two vocabularies cannot be equated by numeric ID. The supplied
reference-constrained Viterbi path cancels a per-frame normalizer when the
affected class is outside the target path, while free decoding, absolute
confidence, and alignments whose target includes that class merit independent
validation. Do not mask the class unless the behavior is reproduced and the
quality effect is measured. See the detailed local review,
`CrispASR/docs/cohere-transcribe-2-nano-ctc-head-review.md`, from the historical
comparison checkout (not bundled here).

## Repository findings

### CrispASR: architecture-specific Cohere implementation

CrispASR documents a C++/ggml `cohere_v2` runtime, GGUF conversion, stage-level
parity tools, and Cohere-specific performance switches. Its most relevant
published CPU observations are:

- Matmul-only weights are repacked for CPU kernels; its docs report Q4_K
  repacking about 24% faster per transcription in the stated setup.
- On x86 AVX2, the `q8_0_4x8` layout is reported to improve single-thread encoder
  time by 13–15% and decoder time by 10%. The same note reports parity on 56/58
  cases and a 0.019% CER result. This is the best initial CPU hypothesis for
  this AVX2 laptop; reproduce timing and quality locally.
- Direct convolution, encoder flash, and fused GLU together are reported to cut
  Nano encoder time about 25–30% on an AVX-512 VPS. Those figures are not AVX2
  results. Test each option and combination locally.
- An F32 GGUF was not faster on CPU in its report. OpenBLAS results on a
  Skylake VPS also varied by weight format and thread count, so generic BLAS
  enablement is not a safe default.
- Timestamp heads can be skipped for text-only requests. Its architecture
  notes distinguish the CTC alignment head from the higher-resolution boundary
  head.
- On a T4, batch-8 decode and batched beam search improved long-audio runtime
  in the report; direct convolution and K-step decoding were slower there.
  Backend-specific results reinforce per-device testing.

These reports use hardware and precision settings that differ from the target
i7-10750H. Use their options as experiment candidates. CrispASR's parity tools
and stage timings are particularly useful patterns for a custom implementation.
[CrispASR architecture and measurements](https://github.com/CrispStrobe/CrispASR/blob/main/docs/architecture.md#cohere_v2),
[Cohere V2 runtime source](https://github.com/CrispStrobe/CrispASR/blob/main/src/cohere_v2.cpp),
[Cohere V2 public header](https://github.com/CrispStrobe/CrispASR/blob/main/src/cohere_v2.h)

#### Source-level findings from the local CrispASR clone

The local checkout implements several useful details directly in
`src/cohere_v2.cpp`:

- CPU loading repacks selected 2-D matmul weights into ggml's CPU repack
  buffer. Embeddings, norms, convolution weights, and timestamp-head weights
  remain in the regular buffer. `CRISPASR_GGUF_REPACK=0` disables this path.
- CPU defaults turn on direct subsampling convolution, encoder flash attention,
  fused GLU, and batch size 8. The documented x86 CPU measurement for the first
  three was on an AVX-512 VPS, so the i7 should A/B each setting. Batch size 8
  applies to multiple 35-second chunks from long recordings, with greedy decode
  in lockstep; it has no effect on a single-chunk short clip.
- The `build_encoder` function can emit CTC and word-boundary logits in the
  encoder graph. Text-only calls skip both heads. A timestamped call currently
  requests both heads: the `ctc` timing mode later ignores the boundary logits,
  but the graph has already built and computed the boundary head. This is a
  concrete optimization candidate: thread independent `need_ctc` and
  `need_boundary` choices into the graph builder, then verify CTC output parity
  and benchmark the 80 ms route. The head weights remain at source precision.
- `CRISPASR_COHERE_V2_BENCH=1` prints separate mel, encoder, decoder, and
  timestamp times. `tools/cohere_v2_bench.py` also records peak RSS, but chooses
  the best run of N because its shared test system varies by 2–4x. For this
  laptop, run on an idle machine and retain all samples; use alternating
  control/candidate runs and median/spread for decisions.
- `tools/cohere_v2_parity.py` supports `none`, `boundary`, `ctc`, and `both`
  timestamp checks. The manifest keys contracts by GGUF hash, pinned sample
  set, backend, transcript hashes, exact-match counts, CER, and timestamp
  results. The current contracts include x86 AVX-512 CPU measurements and
  `cuda-sm75` measurements on a T4; neither is an i7 or GTX 1650 Ti performance
  result. `sm75` is a useful compatibility signal for the Turing generation.
  Locally, Vulkan enumerates the GTX 1650 Ti. CrispASR's Vulkan path has passed
  one 10-second Nano Q8_0 clip with the discrete GPU explicitly selected. A
  same-process repeat produced a 0.23 s warm Vulkan median versus 0.84 s on
  CPU after dropping the first run; this is a one-clip preliminary comparison,
  not a broad performance result. Per-repetition observations are recorded in
  `benchmarks/run-ledger.csv`.
- `--fuse` converter layouts feed fused QKV and gate-up projections in the
  runtime. The runtime has paths for both layouts; test whether fewer matmul
  launches help CPU inference, because GPU results do not decide this for AVX2.
- `tools/reference_backends/cohere_v2_torch.py` is a separate PyTorch
  implementation built from checkpoint tensors, rather than the upstream
  Transformers loader. On this machine it ran against the official Safetensors
  and exactly matched the pinned French fixture in verbatim mode. This makes a
  text-only reference available while the Transformers config remains
  unsupported; one sample is not a corpus validation, and this helper does not
  replace the full processor/timestamp workflow.

The strongest immediate source-level idea is to make CTC-only timing avoid the
unused 10 ms boundary head. The other priorities are to measure the CPU defaults
on AVX2, then profile the actual encoder/decoder split before adding kernels.

#### Nano weight repositories and the first test matrix

These four repositories do not offer interchangeable “8-bit weights.” They
use different quantizers, file formats, and inference runtimes:

| Repository | Weight format | Best use in this project |
|---|---|---|
| [Official Cohere Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | BF16 Safetensors, about 912 MB | Accuracy/reference baseline in Transformers. Cast to FP16 for a Turing CUDA run if supported by the selected loader. |
| [Nativ 8-bit](https://huggingface.co/nativ-community/cohere-transcribe-2.0-nano-8bit) | MLX 8-bit affine, group size 64, about 565 MB; eligible linear/embedding weights are quantized, most other weights remain BF16, alignment heads stay FP32 | Apple-silicon/MLX comparison only. It is not a usable x86 AVX2 or NVIDIA checkpoint. Its README reports functional smoke checks, not a full accuracy benchmark. |
| [CrispASR/CSTR GGUF](https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF) | CrispASR-specific F16, Q8_0, Q6_K, Q5_K, and Q4_K GGUF | Primary native CPU candidate. Start with Q8_0 for its model-specific parity and AVX2 repacked kernel; add Q4_K as an aggressive speed candidate and Q6_K as an intermediate point. Use the CrispASR runtime. |
| [Handy transcribe.cpp GGUF](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf) | transcribe.cpp-specific BF16/F16, Q8_0, Q6_K, Q5_K_M, and Q4_K_M GGUF | Independent runtime comparison. Its full LibriSpeech and FLEURS checks provide a useful second validation set; use the transcribe.cpp runtime. |

The CSTR card reports 55/58 exact transcripts for Q8_0 and 31/58 for Q4_K
against its small Cohere parity set; it keeps timestamp-head weights in full
precision. Its x86 speed table says Q4_K was fastest on a four-thread AVX-512
VPS, while the newer AVX2 repack improves Q8_0 encoder time by a reported
13–15%. Neither is an i7-10750H measurement. Handy reports 1.59% WER for Q8_0,
Q6_K, Q5_K_M, and Q4_K_M versus 1.60% for BF16 on 2,620 LibriSpeech clips,
measured on CUDA at batch 8; its Q8_0 FLEURS results are within 0.13 percentage
points of the reference in each language. Handy cautions that word times are
more quantization-sensitive and recommends Q8_0 or higher for timing-critical
use. These results support candidate selection, not guaranteed local accuracy
or speed.

Recommended first comparison on this i7:

1. Run official BF16 Safetensors through the Transformers reference to pin
   transcript and timestamp behavior.
2. Run CrispASR F16, then CrispASR Q8_0, with the same runtime build, audio,
   language, timestamp mode, and thread sweep. This separates backend and
   conversion differences from Q8_0 quantization as much as practical.
3. Add CrispASR Q4_K to find the faster, lower-precision point; include Q6_K if
   memory or quality makes it a useful middle point. Retain Q8_0 if Q4_K fails
   the quality gate, even if it is faster.
4. Run Handy Q8_0 and optionally Q4_K_M only as a separate transcribe.cpp
   runtime comparison. Do not compare its latency directly with CrispASR as a
   quantizer-only test.

Q8_0 in the MLX repository is not the same format as Q8_0 GGUF. Likewise,
CrispASR Q4_K and Handy Q4_K_M use different quantization policies. Compare
each model file with its intended runtime, and measure transcript quality,
10 ms timestamps, 80 ms CTC timing, memory, and warm CPU latency locally before
choosing a winner.

### fast-dpdfnet: shape-aware graph optimization patterns

The local `fast-dpdfnet` README and `MODIFICATIONS.md` (see the
[upstream sources](#direct-source-documents-reviewed))
describe an ONNX rewrite/runtime for Ceva's causal DPDFNet denoiser. The source
is useful because it shows concrete graph changes, not because it is a
drop-in Cohere runtime. Its starting graph is specialized for embedded
single-frame inference (`B=1`, `T=1`); the project rewrites it for CPU
throughput:

- `src/fast_dpdfnet/graph_opt.py`
  composes adjacent linear convolutions, replaces repeated `Split -> Gemm ->
  Concat` branches with grouped matrix/convolution operations, fuses unrolled
  GRUCell nodes to ONNX `GRU`, and prunes unused graph nodes and initializers.
- `src/fast_dpdfnet/batched_export.py`
  rebuilds a dynamic `[B,T]` streaming graph. Processing several frames per
  inference reduces per-frame state-copy and dispatch work and turns groups of
  small GEMVs into larger GEMMs. It also pads a 5-channel-per-group operation
  to 8 lanes to reach ONNX Runtime MLAS's AVX2 NCHWc path.
- Quantization is selective: per-channel QInt8 is applied to recurrent
  matrices while filterbanks, normalization state, and complex spectral
  filtering remain FP32. The runtime keeps independent state per stream and
  uses ONNX Runtime's CPU provider.

The README reports, on one AMD EPYC Rome CPU thread, 3.1x for a single stream,
5.6x for batch 8 FP32, and 6.4x for batch 8 with QInt8. Those are DPDFNet
results, not Cohere estimates. Batch-8 benchmark inputs in the local CLI are
eight copies of the same waveform, and elapsed time is divided by batch size;
that represents per-stream throughput under concurrency, not the latency of
one transcription. The CLI's default input is synthetic; the README's separate
evaluation-set figures are not reproduced by the default benchmark command.
The repository has parity/streaming tests with numerical tolerances, but its
README phrase “100% identical” should not be read as bitwise identity: the
QInt8 test accepts a finite SNR threshold. The local clone does not include the
upstream ONNX weights or evaluation audio, and these tests were not run as part
of this review.

Transfer to Cohere Nano is selective:

| Pattern | Cohere Nano relevance | How to use it here |
|---|---|---|
| Fuse repeated projections and remove graph overhead | High in principle, but CrispASR already supports fused QKV and gate-up layouts through its converter/runtime. | Compare the fused and unfused GGUF layouts and verify actual dispatch before writing another fusion. |
| Per-channel, selective quantization | Useful for exploring mixed precision where whole-model GGUF quantization causes quality loss. | Identify sensitive layers with stage/parity measurements; preserve timing heads or other sensitive tensors when evidence supports it. Do not assume ONNX Runtime QInt8 maps to GGUF kernels. |
| Pad channels for SIMD | The lesson is to match tensor shapes to the selected kernel's vector width. | Nano's 768-wide encoder is already divisible by common AVX2 lane groupings, so broad padding is low priority; investigate only measured awkward intermediate dimensions and account for added work. |
| Batch frames / streams | Can improve throughput when multiple independent recordings are available. | Keep this separate from single-recording latency. Nano's full-context Conformer and autoregressive decoder do not inherit DPDFNet's causal recurrent `[B,T]` streaming semantics. |

The strongest contribution is the method: inspect the exported graph, rewrite a
specific repeated bottleneck, and pair the rewrite with parity tests. For Nano,
first inspect the existing ggml graph and AVX2 dispatch; use graph surgery only
where profiling shows avoidable operators or memory movement.

### TSTT: CPU kernel and runtime design

TSTT is a compact C99 runtime for NVIDIA NeMo Conformer CTC/TDT models. It is
useful for its decomposition and kernels, though its model and decoder differ
from Cohere Nano. Its architecture separates the log-Mel front end, model
execution, hot kernels, dispatch, and threading. It compiles separate baseline,
AVX2+FMA, and AVX-VNNI kernel tables and selects by CPU features at runtime.

The documented int8 approach uses per-output-channel weight scales and
per-row activation quantization immediately before each GEMM. Its AVX2 kernel
uses the sign transform with `vpmaddubsw` and clamps operands to ±127 so pair
sums do not saturate. AVX-VNNI uses `vpdpbusd` and stored row sums; this path is
not available on the target i7. The docs note that exact integer GEMMs do not
guarantee identical transcripts across CPUs because surrounding floating-point
operations can differ.

TSTT reports 0.0068 RTF on one CPU core for the Parakeet 110M model, but that
measurement used an Intel Core Ultra 7 265K with AVX-VNNI. It is neither the
same model nor the same processor. Reuse the practices of runtime dispatch,
operator-level microbenchmarks, model-load validation, and determinism checks;
do not use the headline RTF as a Nano target.
[TSTT architecture](https://github.com/spelabs-ai/tstt/blob/main/docs/ARCHITECTURE.md),
[TSTT benchmark methodology and caveats](https://github.com/spelabs-ai/tstt/blob/main/docs/BENCHMARKS.md),
[TSTT README](https://github.com/spelabs-ai/tstt)

### Machine-code battle and llm.asm: custom CPU kernels

The `llm.asm` repository contains several projects. Its closest match to this
CPU task is `01-qwen3-inference`: a Linux Qwen3-0.6B CPU engine written in NASM.
Its `FAST_Q8=1` path quantizes activations to Q8_0 once per matmul and uses an
AVX2 INT8xINT8 kernel built around `vpabsb`, `vpsignb`, `vpmaddubsw`, and
`vpmaddwd`. It processes one row at a time in 128-byte groups, uses a
monotonic next-row prefetch, reads FP16 block scales with F16C, and has a
thread pool for GQA attention over a contiguous head-major KV cache. It also
provides a `FAST_Q8=0` Q8_0-by-FP32 path as a comparison/reference mode.

This is an important shape distinction for Cohere Nano: Qwen token decode is
dominated by one-row matvecs, while Nano's FastConformer encoder processes a
sequence of audio frames and includes convolution, attention, and feed-forward
matrix operations. The AVX2 integer arithmetic and quantization ideas are
relevant, but the exact one-row kernel schedule and KV-cache layout should not
be copied into encoder code. Nano's autoregressive decoder does perform
one-token-at-a-time projections, so that decoder portion is a closer candidate
for a single-row quantized matvec experiment. The layer dimensions, GQA layout,
weight packing, and total decoder share of end-to-end time still differ; profile
before prioritizing it. The encoder needs kernels tiled for its actual M/N/K
shapes, as well as separate convolution kernels.

The `llm.asm` README reports Qwen3-0.6B Q8_0 decode against `llama.cpp` on an
AMD EPYC 7642. In that report, `FAST_Q8=1` ranges from 20.70 tok/s at one thread
to 125.86 tok/s at 40 threads, reported 18–36% ahead of the comparison. The
protocol uses a 34-token prompt, 64 generated tokens, and a three-run mean;
the README reports exact 64/64 greedy tokens and thread-count determinism for
the shown case. It also explains that its prefill uses token-by-token GEMV,
while `llama-bench pp34` uses batched GEMM. Treat its decode figures as a
machine- and workload-specific result, not a like-for-like end-to-end ASR
comparison or an expected i7 speedup.

The project describes a huge-page experiment on a Xeon Gold 5418Y that gained
about 6–9% at 4–16 threads on a single-DIMM, memory-bandwidth-bound setup, with
identical output. This is a conditional result. For Nano, investigate large
pages only after profiling points to TLB or memory behavior; compare ordinary
file-backed weights first, then retest on the laptop and confirm output parity.

The separate machine-code battle also reports handwritten x86-64/AVX2 Qwen3
engines on an AMD EPYC 7642, with greedy output checks on four prompts and
thread sweeps. Its two contestants reached different precision choices:
one kept FP32 activations; the other first saw an int8 activation path miss a
greedy token at a 0.00052 top-two logit margin, then used per-32-element Q15
activations with int16 dot products and recovered exact tokens on its four
prompts. `llm.asm`'s Q8 activation path passes its own Qwen cases. This is a
useful warning for Nano quantization: activation precision can alter a
near-tied decoder choice even when average numerical error is small. Test each
activation quantization by layer against transcript and timestamp gates.

Together, the projects motivate operator-level profiling, quantized layouts,
controlled prefetch/threading experiments, and a strict parity harness.
Handwritten assembly should follow AVX2 intrinsics prototypes and profiling,
with a maintainable baseline fallback. These LLM engines do not perform audio
feature extraction, FastConformer convolution, or word alignment.
[llm.asm CPU engine README](https://github.com/alesha-pro/llm.asm/blob/main/01-qwen3-inference/README.md),
[llm.asm top-level README](https://github.com/alesha-pro/llm.asm),
[machine-code battle README and reports](https://github.com/alesha-pro/machine-code-llm-battle),
[Neon report](https://github.com/alesha-pro/machine-code-llm-battle/blob/main/neon/REPORT.md),
[Opus report](https://github.com/alesha-pro/machine-code-llm-battle/blob/main/opus/REPORT.md)

### Inference optimization playbook: experiment method

The playbook's strongest contribution is a conditional evidence ledger, not a
universal sequence of optimizations. Each idea carries a verdict, measurements,
hardware/model conditions, and reasons to revisit it. Its experiment rules
recommend measuring A/A variation, freezing the control, changing one item per
run, using control/candidate/control order, confirming the fast path ran, and
deciding on realistic workload rather than a short synthetic benchmark. It
defines a plateau after three consecutive changes fall within noise, followed
by a report of best result, measured ceiling, remaining bottleneck, and ranked
ideas.

Adapt this for ASR by treating clips and timestamps as the workload: use a
fixed, versioned audio set; include short and long speech, target languages and
noise conditions; warm the model consistently; measure cold start separately;
alternate baseline and candidate; report medians and spread; validate WER/CER,
transcript equality where appropriate, and timestamp F1 at fixed tolerances.
[Playbook experiment rules](https://github.com/alesha-pro/inference-optimization-playbook/blob/main/protocol/experiment-rules.md),
[situation card](https://github.com/alesha-pro/inference-optimization-playbook/blob/main/protocol/situation-card.md),
[hypothesis ledger](https://github.com/alesha-pro/inference-optimization-playbook/blob/main/ledger/hypotheses.md)

### Strata: memory tiering and benchmark reporting

Strata focuses on serving very large Mixture-of-Experts language models by
placing hot experts on GPU and other experts in RAM, with CPU/GPU overlap and
SSD-backed lookup data. Nano is a dense 450M speech model, so expert caching
does not map to its architecture. The useful parts here are the explicit
hardware/version/settings records and per-request benchmark artifacts. CPU/GPU
overlap is only a candidate if profiling later identifies independent work and
a local GPU inference path has first been installed and verified.
[Strata design](https://github.com/Niko1221/Strata/blob/main/docs/HOW_IT_WORKS.md),
[Strata benchmark guide](https://github.com/Niko1221/Strata/blob/main/docs/COMMUNITY_BENCHMARKS.md)

### Adjacent GPU reference: fast-gpu-asr

The Nano model card points to a batch-oriented GPU runtime using continuous
batching, FP8 encoder GEMMs, CUDA graphs, and a custom decode-attention kernel.
Those are useful examples of encoder/decoder specialization and launch
overhead reduction. The reported server-GPU path is not directly suitable for
the GTX 1650 Ti: prioritize FP16 and small batches if/when CUDA is available;
measure graph capture and kernel-launch effects on Turing.
[Model card serving section](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)

### ruNNtime: WebGPU scheduling and shape-specific kernels

The local `runntime/` clone is Software Mansion's TypeScript/TypeGPU inference
framework. Its engine targets WebGPU and runs models on a local GPU. The speech
task factory supports Moonshine classic, Moonshine streaming, and Whisper; it
does not implement Cohere Transcribe 2 Nano. The speech runner selects those
three architectures explicitly and exposes `f32` or `f16` execution. Whisper
also has hosted int8 weight files, but the quantized path is a weight-only
matmul for compatible layer shapes: activations remain f16 or f32, group scales
are f32, and accumulation is f32. Unsupported quantized layouts are loaded as
floating-point weights. This is a GPU kernel design reference, not evidence of
an AVX2 CPU path or a speedup from int8 on Nano.

The most transferable runtime patterns are:

- **Batch dependent work before synchronizing.** The executor queues model
  operators into one compute pass and submits them together. During Moonshine
  decoding, each predicted token stays on the GPU and feeds the next token's
  embedding; the runtime reads token IDs back once per burst of up to eight
  steps. For a custom Nano GPU path, profile a similar burst against one-token
  synchronization. On CPU, the corresponding goal is fewer operator calls and
  fused kernels rather than a GPU command submission.
- **Reuse decode state.** Moonshine preallocates self-attention K/V buffers,
  computes cross-attention K/V once for each encoded utterance, and reuses those
  K/V values across decode steps. Nano also has autoregressive decoder work,
  so this is a candidate for its decoder implementation after checking its GQA
  cache layout and profiling the end-to-end split.
- **Dispatch by matrix shape.** The executor has distinct GEMV routes for one
  input row, tiled routes for larger matrices, and separate small-row and
  tiled kernels for int4/int8 weights. The quantized path packs weights and
  fuses bias, activation, and residual operations into the matmul epilogue.
  This supports maintaining separate encoder GEMM, decoder matvec, and
  quantized-weight kernels for Nano rather than expecting one generic matmul to
  cover them efficiently. The runntime thresholds were measured on Apple GPUs;
  retune them for the GTX 1650 Ti if used as a GPU reference.
- **Keep shape variability out of pipeline compilation.** Runtime dimensions
  travel as uniforms while operator, dtype, and load-time choices key the
  compiled pipeline. Reusing one executor and cached buffers across calls
  avoids repeated setup; variable-length input buffers need explicit trimming
  to keep the pool bounded.

Its published speech benchmark reports 137× realtime and 1.8 ms per token for
Moonshine tiny in f16, measured on an Apple M2 Pro with WebGPU on Metal over 500
LibriSpeech test-clean clips. This is a reference point for that model and
backend, not a Cohere Nano performance estimate. The comparison uses f16 in
ruNNtime and fp32/q4 in the other engine, so it does not isolate the effect of
its dispatch and decode optimizations. It is not a comparison with the
i7-10750H or GTX 1650 Ti, and the ASR numbers do not measure the hosted Whisper
int8 weights.
[ruNNtime README](https://github.com/software-mansion/runntime),
[speech benchmark and methodology](https://github.com/software-mansion/runntime/blob/main/apps/docs/src/content/docs/zoo/benchmarks.mdx),
[speech task implementation](https://github.com/software-mansion/runntime/blob/main/packages/runntime/src/zoo/tasks/audio/speechToText.ts),
[Moonshine decode implementation](https://github.com/software-mansion/runntime/blob/main/packages/runntime/src/zoo/moonshine/transcriber.ts),
[quantized matmul kernel](https://github.com/software-mansion/runntime/blob/main/packages/runntime/src/core/kernels/matmul/matmulQuantW.ts)

## Recommended experiment sequence

### 1. Freeze a reproducible baseline

- Pin model revision, runtime revision, model file hash, audio preprocessing,
  transcript mode, language, thread count, and requested timestamp path.
- Use identical WAV files for every A/B comparison. Keep a small smoke set and
  a larger quality set with reference transcripts.
- Record CPU frequency/temperature, active threads, RAM use, cold/warm state,
  and whether the selected optimized kernel actually ran.
- Measure processor/audio load separately from inference. Report cold load,
  warm latency, RTFx (audio seconds per inference second), and batch throughput.

### 2. Compare known runtimes and quant formats

- Use Transformers as a quality/reference path and CrispASR's Cohere V2 GGUF
  path as the first native CPU comparator.
- Compare F16, Q8_0, Q5_K, and Q4_K where available. Record speed, memory,
  WER/CER, exact transcript agreement, and timestamp quality for each format.
- On this AVX2 CPU, prioritize verifying the Q8_0 AVX2 repack path. Treat
  quantization as both a memory and speed/quality variable; lower bit width does
  not ensure higher throughput.
- Sweep CPU threads across 1, 2, 4, 6, and 12. The 12-thread point measures SMT
  behavior; do not assume it beats six physical cores under sustained load.

### 3. Profile before writing custom kernels

Capture stage timings for audio load/resampling/log-Mel, subsampling
convolutions, FastConformer blocks, decoder prefill/steps, and each timing head.
Within hot encoder blocks, separate convolution, QKV projections, attention,
SwiGLU, normalization, and memory movement. Build a per-op workload estimate
from this profile.

For the CPU path, compare the existing repacked quantized GEMMs first. Then
prototype the measured hot spots with AVX2 intrinsics and runtime dispatch.
Potential candidates include direct convolution instead of im2col, fused GLU,
weight repacking, cache-friendly projection tiling, and reusable scratch
buffers. Retain a portable baseline kernel and numerical parity tests.

### 4. Validate the timestamp modes independently

Benchmark text-only generation, 80 ms CTC timing, 10 ms boundary timing, and
forced alignment. Keep latency and quality separate for every route. Use
word-boundary F1 at explicit 20 ms and 50 ms tolerances where comparable to
published evaluation, plus alignment coverage and missing-word counts. Confirm
whether the backend can omit each auxiliary head on text-only requests.

### 5. Validate Vulkan and CUDA as separate GPU paths

The staged CrispASR wheel and library archives include both `libggml-cpu.so`
and `libggml-vulkan.so`; their public headers expose a C ABI usable from C++.
Both CPU and Vulkan paths pass on the same Nano Q8_0 French clip, and the C++
ABI example opens the model and transcribes through `crispasr_session_*`. The
CPU run confirmed AVX2 `q8_0_4x8` repacking. In a same-process four-repetition
comparison, after dropping the first call, CPU median was 0.84 s and explicit
GTX 1650 Ti Vulkan median was 0.23 s. CrispASR's benchmark guide requires
discarding cold runs because first use warms GPU pipeline caches. Treat this as
a preliminary one-clip result; expand it across the pinned corpus, longer
audio, and timestamp modes before drawing a general performance conclusion.
PyTorch is CPU-only; benchmark CUDA FP16 only in a separate CUDA-enabled
environment. Add batching only for multi-file throughput goals. FP8 methods in
server-oriented implementations are not an option for this Turing target. Keep
CPU and GPU results in separate tables.

## Benchmark and correctness contract

For every candidate, record:

- Model/revision/hash, runtime revision, build flags, quant format, kernel
  dispatch, device, thread count, language and transcript mode.
- Audio IDs/hashes, duration, cold or warm state, inference latency, RTFx,
  per-stage timing, peak RSS/VRAM, temperature and power state when available.
- WER/CER, exact transcript agreement on a parity set, timing resolution,
  timestamp F1/tolerance, alignment coverage, and failure count.
- A/A noise estimate, control/candidate/control results, and whether the
  measured difference exceeds that noise.

Accept a speedup only when it clears the predeclared noise threshold and the
chosen quality gate. Keep failed and neutral experiments in the ledger. After
three successive candidates remain within the noise band, report the best
measured configuration, an evidence-based ceiling or bottleneck, and the next
highest-value hypotheses. Describe the result as the best measured Pareto
point in the tested search; the available evidence cannot prove a global
optimum.

## Direct source documents reviewed

The local clone folder `cohere-transcribe-2-optimization/` contains four clean
Git checkouts, inspected on 2026-12-08: CrispASR `17ea92225`, TSTT `db11cbe`,
llm.asm `4329d9d`, and machine-code-llm-battle `2d53727`. The nested `runntime/`
checkout was inspected at `4310db7247304bcacc9c52f28c9360f000d857c8` (v0.5.0).
The separate `fast-dpdfnet/` checkout was inspected at `04a2b38`.
The clone set does not include Strata or the inference-optimization-playbook;
those findings above come from their directly fetched upstream documents.

- [Cohere Transcribe 2 Nano model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
- [Nativ MLX 8-bit affine checkpoint](https://huggingface.co/nativ-community/cohere-transcribe-2.0-nano-8bit), [CrispASR/CSTR GGUF variants](https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF), [Handy transcribe.cpp GGUF variants](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf)
- [Cohere first-generation model card](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026)
- [Cohere Transcribe documentation](https://docs.cohere.com/v2/docs/transcribe)
- [CrispASR architecture](https://github.com/CrispStrobe/CrispASR/blob/main/docs/architecture.md#cohere_v2), [runtime source](https://github.com/CrispStrobe/CrispASR/blob/main/src/cohere_v2.cpp)
- [fast-dpdfnet README](https://github.com/suyash-singh101/fast-dpdfnet/blob/main/README.md), [modifications](https://github.com/suyash-singh101/fast-dpdfnet/blob/main/MODIFICATIONS.md), [graph optimizer](https://github.com/suyash-singh101/fast-dpdfnet/blob/main/src/fast_dpdfnet/graph_opt.py), [batched exporter](https://github.com/suyash-singh101/fast-dpdfnet/blob/main/src/fast_dpdfnet/batched_export.py)
- [TSTT architecture](https://github.com/spelabs-ai/tstt/blob/main/docs/ARCHITECTURE.md), [benchmarks](https://github.com/spelabs-ai/tstt/blob/main/docs/BENCHMARKS.md)
- [Strata how it works](https://github.com/Niko1221/Strata/blob/main/docs/HOW_IT_WORKS.md), [community benchmark guide](https://github.com/Niko1221/Strata/blob/main/docs/COMMUNITY_BENCHMARKS.md)
- [Machine-code LLM battle](https://github.com/alesha-pro/machine-code-llm-battle), [Neon report](https://github.com/alesha-pro/machine-code-llm-battle/blob/main/neon/REPORT.md), [Opus report](https://github.com/alesha-pro/machine-code-llm-battle/blob/main/opus/REPORT.md)
- [llm.asm CPU engine README](https://github.com/alesha-pro/llm.asm/blob/main/01-qwen3-inference/README.md), [llm.asm AVX2 matmul source](https://github.com/alesha-pro/llm.asm/blob/main/shared/matmul.asm), [llm.asm top-level README](https://github.com/alesha-pro/llm.asm)
- [Inference optimization playbook](https://github.com/alesha-pro/inference-optimization-playbook), [experiment rules](https://github.com/alesha-pro/inference-optimization-playbook/blob/main/protocol/experiment-rules.md), [ledger](https://github.com/alesha-pro/inference-optimization-playbook/blob/main/ledger/hypotheses.md)
