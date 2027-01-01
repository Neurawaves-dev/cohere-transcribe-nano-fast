# Linux setup

[Home](../README.md) · [Studio](tui.md) · [Benchmarks](benchmarks.md) · [Branch audit](branch-audit.md)

## Before you build

Requirements: x86-64, C++20, CMake ≥3.20, Ninja, pkg-config, OpenBLAS, libsndfile, libsamplerate, FFTW3f, ICU, nlohmann-json. OpenMP enables optional CPU panels. OpenBLAS remains a required build dependency for FP32 matrix products and thread control; the default CPU path also uses native AVX2/FMA INT8 weight-only matrix-vector kernels for eligible single-row linears.

Debian/Ubuntu:

```bash
sudo apt-get install build-essential cmake ninja-build pkg-config libopenblas-dev \
  libsndfile1-dev libsamplerate0-dev libfftw3-dev libicu-dev nlohmann-json3-dev
```

Model defaults to `models/cohere-transcribe-2.0-nano/`. Configs and tokenizers are tracked. CMake reads the tracked `config.json` and `processor_config.json`; runtime `--model DIR` must match those contracts. CPU/checkpoint CUDA/Vulkan require official BF16 `model.safetensors`. Packed CUDA requires its pack instead.

Official checkpoint and optional demo clip (Hugging Face CLI):

```bash
MODEL=models/cohere-transcribe-2.0-nano
REV=5c711e69110b7a9759876fe2e1ad4d831ab7bdc8
hf download CohereLabs/cohere-transcribe-2.0-nano model.safetensors --revision "$REV" --local-dir "$MODEL"
hf download CohereLabs/cohere-transcribe-2.0-nano tests/audio/en_us-1852__row_000300.wav --revision "$REV" --local-dir "$MODEL"
```

Skip checkpoint download for packed CUDA. Preserve compatible metadata. [Asset digests](optimization-preflight.md#model-weights-and-corpus-on-disk) · [28-clip audio manifest](../benchmarks/manifests/cohere-nano-local-28.json).

## CPU

```bash
cmake -S native/nano -B build/nano -G Ninja -DCMAKE_BUILD_TYPE=Release -DNANO_CUDA=OFF
cmake --build build/nano --target nano -j1
./build/nano/nano --device cpu --threads 6 --language en --timing boundary input.wav
```

`--timing none|ctc|boundary`; `--timestamps` alias for boundary; `--align 'known transcript'` for forced alignment. Keep `NANO_PANEL` unset for the default CPU path; E27 uses opt-in panels ([#1](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/issues/1)). No Python needed for native CPU.

## Packed CUDA Q8

The native CUDA capability policy accepts eligible NVIDIA GPUs with compute capability 7.5 or newer. CUDA toolkit with SM75 or selected architecture compilation, cuBLAS/cuBLASLt/cuFFT, compatible driver and host compiler. Recorded toolkit: CUDA 13.4. Python + NumPy only for one-time packing. See [CUDA portability](cuda-portability.md) for hardware qualification, multi-GPU selection and architecture overrides.

Obtain `cohere-transcribe-2-nano-q8_0.gguf` from [CSTR](https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF); verify [digest](optimization-preflight.md#model-weights-and-corpus-on-disk).

```bash
cmake -S native/nano -B build/nano-q8 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DNANO_CUDA=ON -DNANO_CUDA_FP32=ON -DNANO_CPU_GROUPED_Q8=OFF
cmake --build build/nano-q8 --target nano -j1
python3 -B benchmarks/pack_cuda_q8.py --gguf /path/to/cohere-transcribe-2-nano-q8_0.gguf \
  --output build/nano-q8/nano-q8.safetensors
./build/nano-q8/nano --device cuda --threads 1 --cuda-q8 build/nano-q8/nano-q8.safetensors \
  --language en --mode verbatim --timing boundary input.wav
```

Set `CUDACXX`/`CUDAHOSTCXX` before initial configure if needed. Packer refuses existing output unless `--force`; reuse a compatible pack instead of repacking.

Standard CUDA: same build flags, separate build directory, official checkpoint and no `--cuda-q8`. [Experimental Vulkan](vulkan-runtime.md) uses `-DNANO_VULKAN=ON`.

## CUDA device selection and optimized default

The packed CUDA build defaults to SM75 cubin plus compute75 PTX; use `-DCMAKE_CUDA_ARCHITECTURES=86`, for example, to target another supported architecture. The optimized bundle is built by default, with qualification-based runtime dispatch: GTX 1650 Ti and T4 use the validated combined CUDA-core path automatically; other compatible NVIDIA devices use stock unless explicitly opting in.

Set `NANO_CUDA_SM75=0` for stock; `1` for the combined experiment; `NANO_CUDA_DEVICE` selects an explicit CUDA-visible ordinal. Compile `-DNANO_CUDA_SM75_EXPERIMENT=OFF` for stock-only. Other locally proposed CPU source-Q8/SIMD paths are documented in the branch audit and are not available through this build.

[**Full build, runtime and qualification guide**](cuda-portability.md)

## Resident requests

```bash
./build/nano/nano --device cpu --threads 6 --jsonl
```

stdin JSONL:

```json
{"audio":"input.wav","language":"en","mode":"verbatim","timing":"boundary"}
```

stdout JSONL: `text`, word-level `chunks`, `audio_seconds`, input segment count `audio_chunks`, `inference_s`, `load_s`, `stages_s`. Check `error` and `alignment_error`. EOF exits. [Progress protocol](tui.md#native-progress-protocol).

## Other entry points

- [Nano Studio](tui.md): Python ≥3.11 + Textual; uses resident JSONL.
- [Python reference](../src/cohere_nano_fast/cli.py): `pip install -e '.[torch]'` + a compatible [Transformers build](../models/cohere-transcribe-2.0-nano/README.md#usage). Run `cohere-nano-fast input.wav --device cpu --threads 6 --benchmark 5`. Setup/first/4 subsequent requests separate. `--local-files-only` with staged weights; `--int8` is PyTorch CPU quantization, not packed CUDA.

## Troubleshooting

- Missing config: restore tracked model metadata.
- Missing weights: verify actual readable model/pack, not dangling symlink.
- Device unavailable: check built backend and device compatibility.
- No live progress: rebuild selected binary; short files can finish between UI updates.
