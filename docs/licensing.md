# Licensing and attribution

## Scope of MITNC-1.0

[MITNC-1.0](../LICENSES/LicenseRef-MITNC-1.0.txt) applies to the
project-owned contributions of Hassen Hamdi in the exact paths below
when distributed with this notice. It does not apply to any third-party
or upstream portion of those paths. The license is source-available,
not OSI open source. Its custom SPDX identifier is
`LicenseRef-MITNC-1.0`. The license text is from the
[pinned upstream template](https://github.com/the-shop/mitnc/blob/c60939f0d38bcd3368c16680de33d2cf96adb87a/LICENSE),
with only the copyright line replaced.

### Runtime source

- `native/nano/cuda.cmake`
- `native/nano/cuda.cu`
- `native/nano/vulkan_gemm.cpp`
- `native/nano/vulkan_gemm.hpp`
- `native/nano/shaders/bias_silu_mul.comp`
- `native/nano/shaders/copy_strided.comp`
- `native/nano/shaders/decode_attn.comp`
- `native/nano/shaders/depthwise_bn.comp`
- `native/nano/shaders/gate_up_silu.comp`
- `native/nano/shaders/gemv_fold.comp`
- `native/nano/shaders/gemv_i8.comp`
- `native/nano/shaders/gemv_warp.comp`
- `native/nano/shaders/qk_norm_rope.comp`
- `native/nano/shaders/residual_add.comp`
- `native/nano/shaders/rms_norm.comp`
- `native/nano/shaders/sgemm.comp`
- `native/nano/shaders/sgemm_tiled.comp`
- `native/nano/shaders/sgemm_tiled32.comp`
- `native/nano/shaders/sgemm_tiled32v2.comp`
- `native/nano/shaders/sgemm_wtile.comp`
- `native/nano/shaders/sigmoid_mul.comp`
- `native/nano/shaders/softmax_rows.comp`
- `src/cohere_nano_fast/__init__.py`
- `src/cohere_nano_fast/cli.py`
- `src/cohere_nano_fast/runtime.py`

### Original engineering documentation

The scope covers project-authored text in these documents, not quoted
or otherwise third-party material, external datasets, or the underlying
benchmark data.

- `docs/architecture.md`
- `docs/final-report.md`
- `docs/profile-analysis.md`
- `docs/vulkan-optimization-queue.md`
- `docs/vulkan-runtime.md`

## Prior MIT grants and other first-party code

The [prior public revision](https://github.com/Neurawaves-dev/cohere-transcribe-nano-fast/tree/c55032d8c1af2ef70b57ea210373882d49647497)
distributed project code under the [MIT License](../LICENSES/MIT.txt).
Those grants and notices remain in effect. New licensing does not
withdraw any rights already granted. Project-owned code previously
licensed under MIT outside the list above remains under MIT.

## Third-party material and other exclusions

- `models/cohere-transcribe-2.0-nano/` contains materials from
  [Cohere Labs](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/tree/d99838e261282b5198596c33d7a106ca66230ff0),
  including tokenizers, model metadata, figures, and reference samples.
  Keep the model card and its existing attribution. The upstream model
  publication specifies [Apache-2.0](../LICENSES/Apache-2.0.txt); its
  materials are not relicensed here. The model weights are not bundled
  in this repository.
- `native/nano/alignment_tokenizer.hpp` follows the precompiled normalizer
  from [Hugging Face's spm_precompiled](https://github.com/huggingface/spm_precompiled/tree/c00612e48dda9b8b31a5d2d09530f5caa666d5c0).
  It is excluded from the MITNC grant. Any upstream-derived portions
  remain subject to [Apache-2.0](../LICENSES/Apache-2.0.txt) and their
  existing attribution; this notice does not assign a new license to
  the file.
- Benchmark manifests/results, corpus references and transcript
  materials, generated assets and media, embedded or generated shader
  bytecode, and independently obtained dependencies are outside this
  MITNC scope. Keep their prior or applicable upstream terms and
  notices. No new permission is asserted for those materials.
