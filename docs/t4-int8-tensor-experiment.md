# T4 same-pack INT8 Tensor Core projection experiment

**Unqualified, disabled by default.** This branch derives from verified main at `19e06eff09df9eb0418ffcd0e6588ea95aaace72`. It is not the validated CUDA-core default or a Tensor Core performance claim.

## Mechanism

The experiment leaves the public Q8_0 model pack, activation quantization, per-group scales, greedy decoder, boundary logic and graph behavior unchanged. Eligible **Linear, QKV and Residual** matrix projections use signed INT8 WMMA instead of the stock DP4A tile. Each warp processes a 16×16 output tile. Two K16 matrix instructions form the original 32-code integer dot; for each group, scalar FP32 multiplication of activation and weight scales and ordered FMA preserve the stock accumulation formula. Pair/gated projections, KV projections, decoder GEMV and all unsupported shapes stay on stock CUDA cores.

The one-warp implementation is a correctness-first comparator, not tuned to saturate T4 throughput. It may be slower. A faster operator is not assumed to imply faster whole-engine inference.

## Exact qualification recipe on NVIDIA T4

1. Stage the same public pinned audio, model metadata and source GGUF/pack as [the main benchmark guide](benchmarks.md). The pack must hash to `0a39d7f4e14a09cceef2f210729dce565c4c9af5a35e02314d5f33f362ddd165`.
2. Build this branch for SM75 and compile the independent scalar/DP4A/WMMA oracle. Run only on actual NVIDIA T4; this device is not assumed to be locally available.

```bash
cmake -S native/nano -B build/t4-int8 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75-real -DNANO_CUDA=ON -DNANO_CUDA_FP32=ON \
  -DNANO_CPU_GROUPED_Q8=OFF -DNANO_VULKAN=OFF \
  -DNANO_CUDA_Q8_TENSOR_EXPERIMENT=ON
cmake --build build/t4-int8 --target nano -j1
nvcc -O3 -std=c++17 -arch=sm_75 benchmarks/prototypes/t4_q8_tensor_test.cu \
  -o build/t4-int8/t4-q8-tensor-test
build/t4-int8/t4-q8-tensor-test
```

3. Confirm the actual integrated kernel's SASS contains signed IMMA instructions. The source and binary alone do **not** establish execution; require native inference to complete with nonzero experimental projection submissions and exact output parity. If available, collect executed Tensor-pipe instruction counters in a separate one-request profile; do not time profiled runs.

```bash
cuobjdump --dump-sass build/t4-int8/nano > build/t4-int8/nano.sass
# Inspect IMMA.8816.S8.S8 in q8_tensor_tile functions, not unrelated library code.
grep -E 'Function : .*q8_tensor_tile|IMMA\.8816\.S8\.S8' build/t4-int8/nano.sass | head -30
```

4. Compare stock versus the integrated Tensor Core projection path on the **same** exact binary and packed assets. Both SM75 selectors must be explicit stock (`0`) so that the only experimental route change is the tensor projection switch. Use one short/long clip for the first screen, then the full 28 if the result warrants promotion.

```bash
ROOT=/path/to/staged-main-checkout
PACK=/path/to/nano-q8.safetensors
mkdir -p outputs
python3 -B benchmarks/cuda_ab.py engine \
  --baseline build/t4-int8/nano --candidate build/t4-int8/nano \
  --baseline-source native/nano --candidate-source native/nano \
  --baseline-build-info build/t4-int8/CMakeCache.txt \
  --candidate-build-info build/t4-int8/CMakeCache.txt \
  --asset-root "$ROOT" --model "$ROOT/models/cohere-transcribe-2.0-nano" --pack "$PACK" \
  --baseline-sm75 0 --candidate-sm75 0 --baseline-tensor 0 --candidate-tensor 1 \
  --threads 1 --timing boundary --sample-id en_us-1852__row_000300 \
  --blocks 2 --warmup 1 --repeats 2 --telemetry nvidia-smi --output outputs/t4-imma-screen.jsonl
```

The paired harness requires observed `tensor_projection_submissions` >0 in the tensor arm and rejects experimental activity in the stock control. The oracle includes row tails, signed integer values, varying scales, bias/residual and QKV handling. No accuracy or speed outcome on T4 is established until these run on the real device. The separate FP16 checkpoint GemmEx route is a distinct precision/weight comparison and is not evidence of this Q8 path.

## Local verification

- CUDA 13.4/GCC 15: standalone T4 oracle compiled for SM75 (not executed).
- The integrated native CUDA translation unit and CLI object compiled successfully for SM75 with the experimental build flag enabled.
- `cuobjdump` confirmed eight static `IMMA.8816.S8.S8` instructions in each of the three compiled `q8_tensor_tile` specializations (Linear, Residual, QKV). This confirms code generation, not executed instruction counts.
- All nine deterministic no-weight harness tests passed, including the new mode and submission gate.

No T4 runtime validation has been performed here; the local GTX 1650 Ti has no Tensor Cores and is deliberately excluded by the runtime guard.
