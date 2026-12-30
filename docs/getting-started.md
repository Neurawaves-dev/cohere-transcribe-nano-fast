# Run Nano on Linux

[Home](../README.md) · [Code map](README.md) · [Terminal studio](tui.md) · [Benchmark guide](benchmarks.md)

All native examples run from the checkout root. The minimal route is a CPU build, the official checkpoint and a local WAV. The fastest measured route on the target laptop uses a **different weight path**, a packed Q8 file on SM75. Build only the lane you want.

## Before you build

- **Toolchain:** CMake ≥3.20, Ninja, a C++20 compiler, pkg-config, and development headers/libraries for OpenBLAS, libsndfile, libsamplerate, single-precision FFTW3, ICU and nlohmann-json. On Debian/Ubuntu the corresponding packages include `build-essential cmake ninja-build pkg-config libopenblas-dev libsndfile1-dev libsamplerate0-dev libfftw3-dev libicu-dev nlohmann-json3-dev`. OpenMP enables optional CPU panel kernels. Native CPU inference does not require Python, a GPU or a CUDA toolkit.
- **Compile-time metadata:** keep the tracked `config.json` and `processor_config.json` in [the model directory](../models/cohere-transcribe-2.0-nano/). CMake embeds their contracts; a runtime `--model` argument cannot replace them at configure time.
- **Runtime model:** the default directory is `models/cohere-transcribe-2.0-nano/`. Keep its compatible configs and tokenizer assets, including `alignment_tokenizer/`. CPU, standard CUDA and Vulkan also need the official **BF16** `model.safetensors` in that directory. Packed CUDA needs the metadata and a native pack **instead** of that checkpoint.
- **Audio:** use a readable, local libsndfile-supported recording (WAV is a good first test). No audio is bundled. For the optional demo, obtain `tests/audio/en_us-1852__row_000300.wav` from the [pinned model publication](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/tree/5c711e69110b7a9759876fe2e1ad4d831ab7bdc8) and preserve the same path inside the model directory. For the complete suite, see the [28-file manifest](../benchmarks/manifests/cohere-nano-local-28.json).
- **Asset identity:** retrieve the checkpoint from that same pinned model publication. The [asset inventory](optimization-preflight.md#model-weights-and-corpus-on-disk) gives expected sizes and SHA-256 values for the checkpoint and Q8_0 source. A filename alone is not proof of the weight format. Do not overwrite an unrelated file or a dangling symlink; alternatively use `--model /path/to/complete-model-dir` with compatible metadata and weights.

If you already use the Hugging Face CLI, the following obtains **only** the official checkpoint and optional public demo recording into a clean checkout. Skip the checkpoint if you use only packed CUDA.

```bash
MODEL=models/cohere-transcribe-2.0-nano
REV=5c711e69110b7a9759876fe2e1ad4d831ab7bdc8
hf download CohereLabs/cohere-transcribe-2.0-nano model.safetensors --revision "$REV" --local-dir "$MODEL"
hf download CohereLabs/cohere-transcribe-2.0-nano tests/audio/en_us-1852__row_000300.wav --revision "$REV" --local-dir "$MODEL"
```

## CPU

```bash
cmake -S native/nano -B build/nano -G Ninja -DCMAKE_BUILD_TYPE=Release -DNANO_CUDA=OFF
cmake --build build/nano --target nano -j1
./build/nano/nano --device cpu --threads 6 --language en --timing boundary meeting.wav
```

Six threads is an example for the six-core target, not a universal optimum. Text-only is `--timing none`; use `--timing ctc` for coarser alignment. `--timestamps` alone is shorthand for `--timing boundary`. For alignment to **known** words, supply `--align 'the known transcript'` and `--timing boundary` with your audio. Keep `NANO_PANEL` unset for the default lane; the corpus speed from E27 used a different configuration.

## Packed CUDA Q8

The build targets **SM75 real machine code**. The runtime also checks for a visible device named **GeForce GTX 1650 Ti** with compute capability 7.5; matching SM75 alone is not sufficient. This is not a portable all-GPU binary. Use a compatible NVIDIA driver, CUDA toolkit with SM75 compilation, cuBLAS/cuBLASLt, cuFFT and an nvcc-supported host compiler. The [recorded setup](cuda-q8-150.md) used CUDA 13.4. No CUDA-enabled PyTorch is required. Python 3 and NumPy are needed once for packing, not for native inference.

1. Obtain the `cohere-transcribe-2-nano-q8_0.gguf` variant from [CSTR's Nano GGUF publication](https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF). Check the digest against the asset inventory. Other quantization layouts and arbitrary files with a `.gguf` suffix are not interchangeable.
2. Configure the CUDA build and pack the weights below, substituting your GGUF path. If compilers are not on your path, set `CUDACXX` and `CUDAHOSTCXX` to **your** compatible executables on the first configure. Skip repacking if you already have the matching native pack. The packer refuses an existing destination by default; use a separate path for comparisons. Use `--force` only to intentionally replace an existing regular pack, never the input GGUF.
3. Run one input; add `--jsonl` instead of the WAV for a resident process.

```bash
cmake -S native/nano -B build/nano-q8 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DNANO_CUDA=ON -DNANO_CUDA_FP32=ON -DNANO_CPU_GROUPED_Q8=OFF
cmake --build build/nano-q8 --target nano -j1
python3 -B benchmarks/pack_cuda_q8.py --gguf /path/to/cohere-transcribe-2-nano-q8_0.gguf \
  --output build/nano-q8/nano-q8.safetensors
./build/nano-q8/nano --device cuda --threads 1 --cuda-q8 build/nano-q8/nano-q8.safetensors \
  --language en --mode verbatim --timing boundary meeting.wav
```

**Standard CUDA** uses the same CMake flags with a separate directory such as `build/nano-cuda`; run its `nano` with `--device cuda` and the official checkpoint, **without** `--cuda-q8`. For Vulkan, use [the separate Vulkan build and runtime guide](vulkan-runtime.md).

## Resident requests

Start a process once and send one JSON object per line on stdin (close stdin to exit):

```bash
./build/nano/nano --device cpu --threads 6 --jsonl
```

```json
{"audio":"meeting.wav","language":"en","mode":"verbatim","timing":"boundary"}
```

On success stdout returns one JSON object containing `text`, word-level `chunks`, `audio_seconds`, `audio_chunks`, `inference_s`, `load_s` and stage timings. `audio_chunks` is the count of input segments; the `chunks` array is **word timings**, not those segments. Check `error` for a failed request and `alignment_error` before relying on timing. With `timing: "none"`, do not expect word intervals. For live file progress without changing the stdout response contract, see the [opt-in stderr protocol](tui.md#native-progress-protocol).

## Other entry points

- [Nano Studio](tui.md) wraps the resident protocol and shows progress, partial text, engine and wall RTFx, final word timestamps and local exports. Python ≥3.11 and the optional Textual dependency are separate from native build requirements.
- [Python reference runner](../src/cohere_nano_fast/cli.py): in a separate Python ≥3.11 environment, install the editable project with `python -m pip install -e '.[torch]'`. Use a Transformers build that recognizes `cohere_asr_v2` and its audio dependencies as described in the [upstream model card](../models/cohere-transcribe-2.0-nano/README.md#usage). Then use `cohere-nano-fast --hardware` or `cohere-nano-fast meeting.wav --device cpu --threads 6`. Use `--local-files-only` with a staged checkpoint for offline work. `--int8` here is PyTorch dynamic CPU quantization, **not** the native CUDA pack. For `--benchmark 5`, the CLI reports model setup, the first request and four subsequent requests separately. The reference inference timer has a different boundary than native request wall time; see [benchmark definitions](benchmarks.md#read-a-result).

## If the first run fails

| Symptom | Check |
|---|---|
| CMake cannot read a config file | Restore the tracked metadata paths above; configure from the checkout root. |
| Cannot open model weights | Verify that the file is readable, not just a symlink. Standard paths require `model.safetensors`; the Q8 backend takes `--cuda-q8 PACK` **and** `--device cuda`. |
| Device unavailable or unsupported architecture | Confirm the executable was built with that backend and its architecture matches the GPU. Try the CPU build to separate input/model errors from device errors. |
| TUI opens but cannot transcribe | Set executable, model and pack in **Advanced / local paths**. Select your own file if the optional demo recording is absent. |
| Result arrives with no moving bar | Short files can finish between UI redraws. Older binaries send a final response but no progress; rebuild the selected engine for the opt-in protocol. |
