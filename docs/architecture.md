# Local optimization plan

> **Historical design plan.** For the implemented runtime, see the [current source map](README.md#follow-one-request). For measured results and open work, start with [the benchmark guide](benchmarks.md) and [the audit](repository-audit.md).

## Target machine

- Intel Core i7-10750H, 6 physical cores / 12 threads, AVX2, no AVX-VNNI flag
- NVIDIA GeForce GTX 1650 Ti Mobile, Turing architecture
- Current PyTorch is CPU-only. The NVIDIA driver is loaded, and Vulkan
  enumerates both Intel UHD Graphics and the GTX 1650 Ti. CrispASR 0.8.57+vulkan
  is installed in the project venv; a same-clip warm comparison measured a
  0.84 s CPU median and a 0.23 s GTX 1650 Ti Vulkan median on Nano Q8_0 after
  discarding the first call. This is a one-clip lead, not a corpus benchmark.
  PyTorch CUDA remains unavailable.
- The official Safetensors and CSTR Q8_0 GGUF are staged locally. The
  Transformers environment currently cannot load `cohere_asr_v2`. See
  [optimization-preflight.md](optimization-preflight.md) for hashes, smoke
  results, and the remaining gates.

## Model-specific bottlenecks

Cohere Transcribe 2 Nano is a 450M-parameter FastConformer encoder with a
light Transformer decoder using grouped-query attention. The encoder performs
the audio-heavy work once; the decoder emits transcript tokens autoregressively.
The CPU plan therefore gives priority to the encoder's convolution, projection,
and attention kernels. KV-cache tricks used for long text-generating LLMs are
secondary for this workload.

### Word timestamps and forced alignment

Transcribe 2 adds native timing to the transcript model. The first-generation
`cohere-transcribe-03-2026` model card says it has no timestamps. Nano has two
trained timing heads and exposes two timing resolutions:

- **80 ms CTC timing:** coarse alignment from the CTC head. The model card says
  this is the timing path used by vLLM.
- **10 ms word-boundary timing:** a boundary head refines word boundaries around
  the CTC anchors. The Transformers path uses `return_alignment_logits=True`
  followed by `processor.align_word_timestamps(...)`.

For a transcript that already exists, the model can align it without running
autoregressive text generation. The documented Transformers path runs the
encoder, computes alignment logits, and calls `align_word_timestamps`; a CTC-only
variant is also available. Thus the runtime should treat transcript generation,
80 ms timing, 10 ms timing, and forced alignment as distinct workloads. The
Python wrapper in [`src/cohere_nano_fast/`](../src/cohere_nano_fast/) exposes
boundary timing through its `--timestamps` option and does not expose CTC
timing or standalone forced alignment. The native CLI in
[`native/nano/main.cpp`](../native/nano/main.cpp) separately exposes timing
selection among none, boundary, and ctc, plus supplied-text alignment through
`--align`.
The model card notes that Chinese and Japanese timestamps are token-level,
while the other supported languages use word-level timestamps, and that timing
evaluation has covered English, French, and Dutch.

The high-impact whole-runtime optimizations to compare are:

1. **Native CPU GGUF runtime.** Run the quantized Nano checkpoint through
   CrispASR/ggml. This provides AVX2 kernels and a C++ execution path without
   Python or PyTorch overhead. Compare Q4_K and Q5_K for speed/quality; do not
   assume the lowest-bit file wins, since unsupported integer dot-product
   hardware can make some quantized kernels slower.
2. **Architecture-aware CPU kernels.** Profile FastConformer layers, then
   specialize and fuse the work that dominates on this CPU: depthwise and
   pointwise convolution, attention projections, SwiGLU, and normalization.
   Use per-layer mixed precision if quantizing sensitive pointwise convolution
   layers causes recognition drift.
3. **GPU execution.** The GTX 1650 Ti supports FP16 but not FP8 Tensor Core
   kernels. CrispASR's Vulkan runtime and explicit NVIDIA selection passed a
   one-clip smoke and warm comparison. Expand that native GPU baseline across
   the corpus. Compare a CUDA GGUF path with
   Transformers FP16 only in a separate CUDA-enabled environment. Turing's
   limited VRAM favors batch 1 or very small batches; large H100-oriented batch
   sizes and CUDA-graph capture schedules are not suitable defaults.
4. **Audio path.** Keep the model resident, decode/resample once to 16 kHz mono,
   and avoid a new Python process for every chunk. Merge very short VAD chunks
   where accuracy is maintained to reduce repeated encoder startup.
5. **Optional timing work.** Benchmark text-only, 80 ms CTC timing, 10 ms
   boundary timing, and forced alignment independently. Skip timestamp heads
   for text-only requests where the backend permits it. Report timing quality
   and latency alongside transcript WER/CER so a faster coarse path is not
   mistaken for a drop-in replacement for 10 ms boundaries.

## CPU quantization caveat

Dynamic PyTorch INT8 only covers `Linear` layers and is provided as an
experimental comparator. It leaves convolutional layers floating point. On
this AVX2-only processor, an INT8 path without VNNI can spend time unpacking
and converting weights, so it may use less RAM while running slower. Native
block quantization has CPU-specific SIMD kernels and is the first path to
benchmark for speed.

## GPU quantization caveat

FP8 is not the correct optimization for this GTX 1650 Ti. Test FP16 against
FP32, then profile before adding custom kernels. The model-card serving text
cited for the upstream fast-gpu-asr Cohere implementation lists continuous
batching, FP8 encoder GEMMs, CUDA graphs, and a custom decode-attention kernel,
with no TensorRT mention; treat a TensorRT attribution as unverified from that
card (see [reverification-discrepancies.md](reverification-discrepancies.md)).
Its reported optimization profile is for server GPUs; this local Turing card
needs its own measurements.

## Measurement contract

Report cold start and warm inference separately. For each run record device,
thread count, weight format, audio duration, wall time, RTFx, peak RAM/VRAM,
transcript hash, and WER/CER against a reference transcript. Measure one
representative short clip, one long recording, and a small multi-file batch.
Never keep a faster setting unless quality remains within the chosen tolerance.
For timestamp runs, also record requested resolution, word-boundary F1 at a
stated tolerance, alignment failures, and whether text was generated or supplied
to forced alignment. Keep model and timing-head parity checks separate from
performance measurements.

For detailed repository findings, source links, and the staged experiment plan,
see [research-review.md](research-review.md).
