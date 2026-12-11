# CrispASR C ABI smoke caller

These minimal C++ programs include CrispASR's shipped C headers and link the
prebuilt shared library. `crispasr_abi_smoke` checks the ABI without loading a
model; `crispasr_abi_transcribe` demonstrates the session ABI on a PCM16, mono,
16 kHz WAV fixture.

The installed bundle is under `third_party/crispasr-0.8.57-vulkan/lib`. To
rebuild the caller:

```bash
cmake -S native/crispasr-abi-smoke -B build/crispasr-abi-smoke
cmake --build build/crispasr-abi-smoke -j2
./build/crispasr-abi-smoke/crispasr_abi_smoke
GGML_VK_VISIBLE_DEVICES=1 ./build/crispasr-abi-smoke/crispasr_abi_transcribe \
  models/cohere-transcribe-2-nano-crispasr-q8_0/cohere-transcribe-2-nano-q8_0.gguf \
  models/cohere-transcribe-2.0-nano/tests/audio/fr_fr-1765__row_000184.wav fr
```

The transcription example selects the NVIDIA Vulkan device through
`GGML_VK_VISIBLE_DEVICES=1` on this machine. It expects a working Vulkan loader
and a PCM16, mono, 16 kHz WAV. On machines without Vulkan, use the CLI's
explicit `--gpu-backend cpu` path for CPU transcription; the version-only ABI
smoke does not need a GPU or model.

The public API uses `extern "C"` linkage, so it can be called from C++ without
linking CrispASR's internal C++ symbols. The package ships compiled libraries
and public headers, not the implementation source files.
