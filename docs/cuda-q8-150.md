# Entry 150 · Native Q8_0 on GTX 1650 Ti

> **Entry-specific design record.** For a fresh build, use [the maintained packed CUDA setup](getting-started.md#packed-cuda-q8); for subsequent performance and accuracy screens, see [the batch-one follow-up](packed-q8-b1-followup.md).

The opt-in `--cuda-q8` path runs Cohere Transcribe 2 Nano on the SM75 CUDA cores. It preserves the GGUF codes and per-32 half scales and uses new activation arithmetic. The previous throughput records belong to different binaries and weight paths. This entry covers design and correctness only.

## Build and run

From the checkout root, use the existing CUDA build dependencies and Python with NumPy for the one-time pack. The local build used CUDA 13.4 and G++ 15 as the CUDA host compiler. The model directory supplies configuration, tokenizers and processor assets. The pack supplies all weights, so the missing BF16 checkpoint symlink can stay untouched.

```bash
CUDACXX=/opt/cuda/bin/nvcc CUDAHOSTCXX=/usr/bin/g++-15 \
  cmake -S native/nano -B build/nano-q8 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DNANO_CUDA=ON -DNANO_CUDA_FP32=ON -DNANO_CPU_GROUPED_Q8=OFF
cmake --build build/nano-q8 --target nano -j1
python3 -B benchmarks/pack_cuda_q8.py --output build/nano-q8/nano-q8.safetensors
build/nano-q8/nano --device cuda --threads 1 \
  --cuda-q8 build/nano-q8/nano-q8.safetensors --mode verbatim --language en \
  --timing boundary models/cohere-transcribe-2.0-nano/tests/audio/en_us-1852__row_000300.wav
```

For repeated requests use `--jsonl` in place of the WAV argument. The process keeps the weights, scratch, rotary tables, decoder state storage and compiled graphs. Each request resets its prompt, positions and active source length. The model remains fixed for the process lifetime. Omitting `--cuda-q8` preserves the prior checkpoint and backend selection.

## Design decisions and iterations

| Iteration | What changed | Reason and check |
| --- | --- | --- |
| 150a | [Pack](../benchmarks/pack_cuda_q8.py) original GGUF Q8_0 codes into two layouts, keep F32 and expand the single F16 head to F32 | The old converter rounded to BF16 before the runtime expanded to FP32 or requantized decoder weights. The inverse pack check compares all original codes and scale bits. |
| 150b | [Encoder](../native/nano/cuda_q8.cuh) uses 32×64 projection tiles, 4×4 outputs per lane, two shared buffers and one barrier per 32 inputs | Register blocking reduces shared-memory traffic. Nano needs fresh integer sums at every group of 32. Decoder trials in Entry 91 ruled out copying that activation quantizer into the token loop. |
| 150c | Pair gate/up across lanes, fuse SiLU multiplication and packing, and apply output bias and residual in the projection | All 48 encoder FFNs avoid writing the two dense gate/up planes. Convolution pairs its own two halves with sigmoid GLU. Attention projects Q/K/V from one normalized input. |
| 150d | [Decoder](../native/nano/cuda_q8_decoder.cuh) streams the original row weights into FP32 warp reductions, fuses QKV, gate/up and residuals, and gathers embeddings from the tied output matrix | First version used the old host prompt. Its pinned transcript and 41 timestamps matched. Generic CUDA matrix calls fell from 55 to 10 when prompt and cross KV moved to the device. These are dispatch counts. |
| 150e | One fixed decoder arena, one shared encoder bridge, paired cross K/V per layer, device cursor and graph replay | The six prompt IDs bypass five vocabulary projections. The first 128 self positions write the attention result directly. Subsequent positions use split-key reduction. Up to four greedy steps run per host read. |
| 150f | Pass normalized packed encoder rows through a single-use handle. Key graphs by 128-frame cross and self chunk counts | Varying exact lengths within a bucket reuse a graph. The live frame count and cursor are device inputs. A burst ends at every bucket or output limit. A burst may execute up to three unused steps after EOS. The returned text stops at the first EOS. |
| 150g | Fit the six projection variants into 64 registers per thread. Pair Q and K normalization with RoPE in one launch. Slide a four-frame register window over the nine depthwise taps | Each 96-wide head uses three 32-element bands and 16-lane swaps for 48-channel RoPE partners. Depthwise loads 12 samples per four outputs instead of 36 and writes packed activations directly. |
| 150h | Stage all 335 Q8 matrices in schema order, then upload a single contiguous device buffer | Direct byte offsets replace hot weight-cache lookups. The host staging allocation is released after upload. The optional host-prompt diagnostic keeps a dense CPU embedding. |

## What the hardware executes

The [loader](../native/nano/model.cpp) validates a versioned safetensors layout against the compiled Nano schema. Encoder, bridge and cross K/V codes use `[K/4,N,4]` with scales `[K/32,N]`. Decoder row streams use `[N,K]` and `[N,K/32]`. The native pack contains 441,712,640 signed codes and 13,803,520 FP16 scales. It occupies 526,692,644 bytes including the other tensors and header for this source file.

The device Q8 allocation is **469,319,680 bytes (447.58 MiB)**. Expanding just those same matrices to FP32 would require 1,685 MiB. Neither figure includes CUDA context, alignment, other weights, graph or activation storage. The decoder arena is 23,447,816 bytes. The encoder still uses the existing cuBLASLt batched score and value products, FP32 softmax, and cuFFT frontend. The guarded alignment path and language/tokenizer logic remain in place.

On this build `cuobjdump --dump-sass` shows signed `IDP.4A.S8.S8` and 128-bit shared loads in the projection loop. `--dump-resource-usage` reports 6,656 shared bytes, 64 registers and zero local or stack bytes for all six tile variants. The earlier unconstrained variants used 71–79 registers. The resource counts describe compiled code, not observed occupancy.

For the 321-frame pinned input, the removed gate/up writes alone represent 284,000,256 logical bytes across 48 FFNs. Fusing depthwise output and quantization removes another 47,333,376 logical bytes of FP32 writes and reads. The encoder handoff removes 1,972,224 bytes of host round trips. Caches and the packed replacement traffic affect actual memory bandwidth.

## Controls and limits

- The packed FP32 build defaults to Entry 148's `NANO_LT_SELECT=0`, `NANO_CUDA_BOUNDARY_PATCHES=1`, `NANO_CUDA_BOUNDARY_CHAIN=1` and `NANO_CUDA_BOUNDARY_OVERLAP=1`. Explicit environment overrides win. Overlap applies only to eligible warm single-chunk boundary requests.
- `NANO_CUDA_Q8_GRAPH=0` submits the same decoder operations eagerly. `NANO_CUDA_Q8_HOST_PROMPT=1` retains the intermediate host-prompt design for comparison. Diagnostic dumps keep a materialized encoder output. The new decoder has a fixed FP16 cross cache, FP32 self cache, and direct K/V writes. Legacy decoder tuning flags apply to the older backend.
- The pack matches this exact 24-layer encoder and four-layer tied decoder. The CLI splits long recordings into the model's existing chunks of up to 35 seconds. The decoder accepts up to 512 source frames and 512 total token positions including the prompt. No cross-chunk context, beam search or new audio segmentation is introduced.
- Encoder activations are quantized per row and 32-channel group. FP32 decoder activations avoid repeated quantization in autoregressive steps. One-clip agreement does not prove corpus accuracy, universal bit identity or a throughput increase.

## Reproduce the correctness checks

```bash
OPENBLAS_NUM_THREADS=1 python3 -B benchmarks/check_cuda_q8.py --shapes
```

The [checker](../benchmarks/check_cuda_q8.py) inverts the pack layouts, verifies the full source payload and runs the pinned English sample through graph and eager execution. It tests the first and fifth generated-token limits, reuse after EOS, and warm boundary overlap. The optional shape test uses prefixes of that same recording. It disables EOS only in a temporary test fixture to force every self-attention bucket. Its output tests control flow, with no accuracy claim.

The [local evidence](../benchmarks/runs/native/cuda-q8-150.json) includes the binary and pack digests, control paths, resources and checks. The final graph path matched the saved transcript and all 41 word/timestamp records for `en_us-1852__row_000300`. The separate forced-boundary check matched those records too. CTC returned 41 valid records with the same transcript. The generation stress reached all 512 positions, and changing source lengths through 32, 33, 129, 321 and 33 frames preserved eager/graph agreement. A truncated pack was rejected. CUDA Compute Sanitizer reported zero errors on a filtered sample of the first 20 matching Q8 launches. The CPU-only target also compiled and linked.

For the final pinned run, two captures supplied 73 graph replays and 17 token-group reads. The trace's `gemv_submissions` counts kernel submissions during capture or eager execution. CUDA replays execute those kernels again without incrementing the host counter. The generic linear counters cover a different path and include one small CPU fallback. No new interleaved throughput comparison or full corpus run was performed.

## Follow-up

[Entry 151](../progress.md#entry-151--single-pass-q8-throughput-and-exactness-screen) records the first Q8-only throughput screens and final-layer prompt pruning. The current build omits the unused final-layer query and all work after its K/V cache write for forced prompt positions. The original Entry 150 evidence above refers to the pre-pruning binary.
