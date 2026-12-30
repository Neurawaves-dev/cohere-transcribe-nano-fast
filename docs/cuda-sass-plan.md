# CUDA SASS optimization plan — GTX 1650 Ti (`sm_75`)

**Goal:** reduce warm end-to-end latency of the native CUDA lane through
same-size CUDA SASS schedule/instruction edits in `native/nano/cuda.cu`
kernels, preserving exact verbatim transcript and all word/timestamp
records. GPU kernels from cuBLASLt are library code and outside this edit
surface; only kernels embedded in the native binary's cubin can be edited.

## Evidence base

- Available model asset: `models/cohere-transcribe-2-nano-crispasr-q8_0/cohere-transcribe-2-nano-q8_0.gguf`
  (Q8_0/F32/F16, 915 tensors). The official BF16 `model.safetensors` is
  absent locally.
- Native contract: `native/nano/tensors.jsonl` expands to 939 tensors
  (915 BF16 payload tensors plus 24 scalar I64
  `encoder.layers.{i}.conv.batch_norm.num_batches_tracked` counters),
  contiguous payload, strict dtype/shape/order checks in
  `native/nano/model.cpp`.
- Deterministic converter: `benchmarks/convert_gguf_native.py` maps every
  GGUF tensor name (including dimension reversal and singleton restoration)
  to the native contract, dequantizes Q8_0/F16 in FP32, rounds F32/Q8_0/F16
  values to BF16 with round-to-nearest-even, writes 24 zero I64 counters,
  and records the source GGUF SHA-256 in the Safetensors metadata.
- Conversion is an input-staging step only. The runtime executable keeps
  its Safetensors-only interface and does not link GGUF/GGML.
- Existing CUDA baseline and flags: `docs/gpu-screen-145.md`,
  `docs/cuda-boundary-146.md`, `docs/cuda-boundary-overlap-148.md`,
  `docs/cuda-decoder-cache-write-149.md`. Entry 148 is the fastest
  validated exact configuration before SASS edits:
  `OPENBLAS_NUM_THREADS=1 NANO_LT_SELECT=0 NANO_CUDA_BOUNDARY_PATCHES=1 NANO_CUDA_BOUNDARY_CHAIN=1`,
  `--device cuda --threads 1`, pinned English clip, warm AB/BA median
  231.888 → 225.692 ms (110.743 → 113.783 RTFx), all 41 timestamp
  records exact.

## CUDA Explorer suspension lift

- Suspension maps live in `core/rsi_core/edit_suspension.py`,
  `cudaparsers/src/suspended.rs`, `cudaparsers/ffi/src/cubin_ops.rs`,
  and `sass-isa/sched_rs/crates/sass-ir/src/lib.rs`; all are lifted for
  `sm_75` while retaining the fail-closed hook/map for future arch entries.
- Rebuilt tools: `cudaparsers/target/release/cuda-edit`,
  `cudaparsers/ffi/target/release/libcudaparsers_ffi.so`, and
  `sass-isa/sched_rs/target/release/libsass_sched_rs.so`.
- Python scheduler smoke on real `sm_75` cubin: `Scheduler("sm_75",
  mode="conservative", python=True)` followed by `schedule_kernel` on
  `attn_fused2_kernel<2>` (1,288 instructions) produced 1,288 high words
  through `packed_his` with no refusal/hazard/infeasibility.
- Raw cubin extracted from the native binary at ELF offset 769920:
  `/tmp/opencode/sm75test/orig.cubin` (383,520 bytes, 48 kernels).
- Same-size edit path: `cuda-edit patch-words` validates every original
  word, then writes a patched cubin; embed the cubin in a binary copy at
  the same offset for end-to-end execution.

## Gates and acceptance

1. Conversion/load gate: native runtime accepts the converted
   `model.safetensors`; host model hash recorded; no loader errors.
2. Pinned-clip gate: exact transcript and all 41 word/timestamp records
   equal the pinned reference on `en_us-1852__row_000300` with the
   Entry 148 flags; stall/error/timeout guards active.
3. Same-size patch gate: generated SASS schedule patch applies with
   original-word validation, `nvdisasm` confirms expected control codes,
   and runtime output remains exact with GPU dispatch evidence.
4. Timing gate: single process at a time, interleaved AB/BA arms on the
   same binary/device/flags; warm median wall/RTFx reported with raw
   samples and thermal/throttle readings. Keep only exact, repeatable
   improvements; rejected variants remain in records.
5. Corpus gate: after a kept single-clip improvement, run the pinned
   28-clip corpus with exactness and timestamp preservation reported
   before any throughput claim.

## Constraints

- One GPU/build/timed process at a time; no competing timed work.
- Root disk has limited free space; avoid duplicate model copies. The
  converted 912 MB file lives at the existing model symlink target.
- GPU thermal peaks observed near 100 °C; keep preflight temperature
  guards, use one pinned clip, preserve raw logs, never weaken thermal
  protection.
- Do not touch uncommitted Entries 143–149 or unrelated untracked files
  in the work repository. Commit/push only our kept changes when gated.
- CrispASR Vulkan benchmark is forbidden for this task; prior Vulkan
  numbers are context only.
