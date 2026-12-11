# Reverification discrepancies and clarifications

## Purpose and method

This document records a line-by-line reverification of `research-review.md`
against the projects it describes. Each claim was checked against the local
checkout at the revision recorded in the research doc's provenance section,
plus the remote sources the doc cites for projects with no local clone
(playbook, Strata, fast-gpu-asr via the model card, and the three weight
repositories). Where project prose and project code disagree, code was
treated as authoritative, following the rule stated in CrispASR's own
`AGENTS.md`. Performance comparisons are expressed as ratios or percentages.

Categories used below:

| Category | Meaning |
|---|---|
| Contradicted | Project evidence reverses or falsifies the doc statement |
| Overstated | Statement is true only under conditions the doc does not state |
| Omission | Material feature, caveat, or condition present in the project is missing from the doc |
| Internal inconsistency | Sources within a project, or within the Nano doc set, disagree with each other |
| Unverifiable locally | Evidence needed to settle the claim is absent from the checkout |

## Load-bearing corrections

Read these as overrides to `research-review.md`.

1. **CrispASR checkout cleanliness (Contradicted).** The research doc
   describes the clone set as clean checkouts. HEAD revisions match the
   recorded values, and the other checkouts show no local changes, but the
   CrispASR working tree has modified `PLAN.md`, `docs/architecture.md`,
   and `hf_readmes/cohere-transcribe-2-nano-GGUF.md`, plus an untracked CTC
   review document. Two modified files carry corrected head-precision and
   CTC-mapping text. `optimization-preflight.md` lines 46–52 state the dirty
   state correctly; the research doc should be aligned with it.
2. **Timestamp-head skipping is entry-point dependent (Contradicted as an
   unconditional statement).** Core, CLI, and server paths can skip both
   timestamp heads for text-only requests. The C ABI session instead forces
   timestamp mode on at open with no suppression switch
   (`src/crispasr_c_api.cpp:3184,7721-7722`; `src/cohere_v2.cpp:2507-2509`).
   Consequence: measurements through the project's C++ session caller do
   not benefit from head skipping, even where CLI measurements do.
3. **CTC head weight precision (Contradicted for `ctc.weight`).** The
   default converter sends `ctc.weight` through the output-type path;
   `ctc.bias` and all boundary-head tensors are emitted as F32
   (`models/convert-cohere-asr-v2-to-gguf.py:460-475`). The quantizer
   excludes `ctc.`/`wb.` prefixes from low-bit conversion, preserving
   converter precision rather than source precision
   (`examples/crispasr-quantize/main.cpp:1029`). The research doc's
   "source precision" and "full precision" wording (lines 165, 211–212)
   needs this correction.
4. **llm.asm prefill default (Contradicted).** The doc repeats the project
   benchmark note describing token-by-token GEMV prefill (lines 346–347).
   Checked-out source defaults to batched prefill in chunks; per-token
   operation remains as fallback for specified modes
   (`01-qwen3-inference/main.asm:718-726`, `shared/transformer.asm:2452-2462`).
   Whether quoted benchmark prefill figures were produced under the
   fallback is not stated in the project note. The transferable lesson
   changes accordingly: batched prefill is the pattern the project
   converged on; token-by-token operation is the opt-out.
5. **AVX2 repack evidence host class (Overstated).** The cited percentages
   and parity/CER values match the manifest, but the producing entry ran
   on an AVX-512 Skylake VPS exercising AVX2-layout kernels, with the CPU
   trio defaults enabled. The research doc presents the result in
   host-class-free terms (lines 22–25, 122–125). The repack remains the
   leading local hypothesis, but its supporting measurement is not
   AVX2-machine evidence.
6. **Parity counts need backend attribution (Internal inconsistency).**
   Three count sets circulate without reconciliation in the doc: the HF
   card (Q8_0 55, Q4_K 31), CrispASR architecture prose (Q8_0 56, Q4_K 33),
   and the parity manifest, where counts vary by backend (Q8_0: Metal 56,
   generic CPU 53, CUDA-sm75 54, cpu-x86 56; Q4_K: Metal 32, CUDA-sm75 31,
   cpu-x86 33). Any count quoted for planning should name backend and set.

## Cross-document issues within the Nano doc set

- **Packaged vs source revisions.** `optimization-preflight.md` distinguishes
  the packaged CrispASR build from the source checkout; `research-review.md`
  reports local CPU/Vulkan comparisons without naming the packaged revision
  for those measurements. Checked defaults for the relevant switches agree
  across revisions, so conclusions stand, but provenance should be stated
  where measurements are reported.
- **Boundary-head computation framing.** Preflight leaves CTC-mode boundary
  computation as a confirmation step; research-review asserts the source
  answer. Code confirms the assertion for core/CLI paths (item 2 above
  records the session exception).
- **TensorRT attribution.** `architecture.md` attributes TensorRT export to
  the upstream GPU runtime. The model-card serving text cited by
  `research-review.md` lists continuous batching, FP8 encoder GEMMs, CUDA
  graphs, and a custom decode-attention kernel, with no TensorRT mention.
  Treat the TensorRT attribution as unverified from the cited card.

## CrispASR

- **Q4_K repack gain (Overstated).** The ~24% figure is accurately copied
  from `docs/architecture.md:465-466`, which states no thread count, ISA,
  model size, clip, or revision. Source comments scope repacking to 2-D
  matmul weights, and loader acceptance depends on a host kernel existing
  for the type/shape (`src/cohere_v2.cpp:347-350`,
  `src/core/gguf_loader.cpp:1367-1439`).
- **Direct-conv/flash/fused-GLU range (Overstated for one example).**
  Backend and AVX-512 attribution confirm. The two worked examples in the
  source correspond to roughly 25% (F16) and roughly 19% (Q4_K) encoder
  reduction, so the single 25–30% range does not fit the Q4_K example.
- **CPU defaults (Overstated wording, core holds).** Defaults are
  backend-conditional, not ISA-conditional (`src/cohere_v2.cpp:2336-2342`):
  direct conv, encoder flash, fused GLU, and batching default on for the
  CPU backend, including AVX2 Linux builds. Omitted conditions: environment
  overrides; batching additionally requires greedy single-beam operation,
  decoder flash off, and multiple chunks (`src/cohere_v2.cpp:2539-2540`);
  encoder flash is suppressed when decoder flash is enabled.
- **OpenBLAS (Omission).** The source splits by format at single thread
  (F16 worse, Q8_0 better), judges multi-thread runs too noisy, and makes
  BLAS the default only on Apple CPUs. The doc's "varied" summary omits
  the sign split and the Apple-default condition.
- **Fused-layout CPU result (Omission).** Converter help already records a
  CPU measurement for `--fuse` (about 5% slower single-thread for Nano
  F16, GPU untested). The doc frames CPU benefit as untested.
- **Options present but undocumented in the research doc:** GQA broadcast
  (Metal default, decoder gain reported), decoder graph cache, decoder
  flash (reported slower on Metal), cross-KV F16, K-step and batched
  K-step (Metal defaults with reported gains), step cache (reported x86
  gain with identity unverified), matmul-F32 (no CPU effect; reported
  higher median transcription result on Metal), section-level scheduler
  profiling, session autochunk exemption for this backend, and server-side
  timestamp gating.
- **Reference backend (Confirmed, minor omission).** The torch reference
  is text-only as described. Its wrapper additionally emits a CTC-logits
  stage from final encoder output, with no boundary stage or word-time
  alignment (`tools/reference_backends/cohere_v2.py:107-111`).
- **Unverifiable locally:** the ggml submodule tree is empty and a results
  folder referenced by architecture code is absent, so exact host kernel
  acceptance for AVX2 dispatch cannot be audited from this checkout. The
  routing mechanism (matmul-only tensors toward repack, per-shape host
  kernel query) confirms in wrapper/loader code. No verdict on the
  sibling development guide is possible: the file named in CrispASR's
  `AGENTS.md` is absent on this machine, which that file defines as an
  ordinary clone. Bench tooling, parity modes, manifest keying, T4
  directions, F32 report, and both-heads computation in CTC mode all
  confirm as described.

## fast-dpdfnet

- **Drop-in results omitted (Omission).** The same README table reports
  drop-in ONNX ratios of 1.3× (FP32) and 1.6× (INT8) beside the streaming
  ratios the doc cites. Derived increments attribute most of the gain to
  the streaming runtime and batching, with quantization adding a smaller
  increment. Transfer estimates should use the increments, not the
  combined streaming ratios, for graph-rewrite expectations.
- **Evaluation provenance (Unverifiable from clone).** No ONNX artifact is
  present (weights resolve by download; outputs are gitignored), the named
  evaluation corpus is external, and no code computes the printed
  PESQ/STOI table values. The doc correctly warns that default CLI
  benchmarks differ; it should also state the headline table itself
  cannot be reproduced from the checkout alone.
- **Transform descriptions (Overstated).** Adjacent-convolution composition
  is name-hardcoded for specific tensors. A comment describes grouped
  convolution where the implemented replacement chain builds MatMul
  operations. The dynamic-shape rebuild applies fully to the FP32
  artifact; the QInt8 artifact is fixed-length, and the batched path is
  baseline-profile-only.
- **Quantization scope (Overstated guarantee).** In the batched path the
  scope confirms (recurrent split matrices quantized; filterbank,
  normalization state, and complex spectral arithmetic remain FP32). In
  the T=1 path the converter quantizes every remaining Gemm with an
  initializer, relying on preceding fusions to have removed non-recurrent
  Gemms; no guard enforces that. GRU fusion and QInt8 are branch-exclusive
  paths.
- **Parity caveat rationale (Incomplete).** The doc's not-bitwise caveat is
  correct. FP32 streaming tests compare optimized-model variants against
  each other; upstream comparison exists only for the drop-in path. QInt8
  acceptance uses a finite SNR bound.
- **"No evaluation audio" (Overstated).** Demo WAV samples are present in
  the clone. The named nine-scene evaluation corpus is absent; samples are
  two demo scenarios with multiple processing variants.
- **Internal inconsistencies in the project:** blanket identical-quality
  headline versus lower printed INT8 quality values; a claimed
  static-shape removal pass with no corresponding code; headline/table
  rounding mismatches; a CLI metric label that matches neither its
  computation nor the README definition.
- **Confirmed:** headline streaming ratios and hardware/thread conditions,
  batch-construction method in the CLI benchmark (copies of one waveform,
  interval divided by batch size — with tail-rescale ratio and
  stream-0-only parity check omitted from the doc), synthetic default
  benchmark input, channel-padding construction (actual kernel selection
  benefit unverifiable — no profiling assertion in repo), isolated stream
  state, production dependency scope.

## TSTT

- **Row-sum storage (Overstated).** AVX-VNNI row sums are computed at load
  by default and optionally stored; a signed VNNI tile without row sums
  also exists. The offset-subtraction mechanism itself confirms.
- **Scale scope (Confirmed with qualification).** Per-output-channel
  scales and quantize-before-GEMM confirm for the recommended int8 path.
  The general format permits grouped scales per row/group, which the doc
  does not mention.
- **Kernel table inventory (Omission).** For x86-64 the doc's three-table
  list is exact, selected via direct CPUID checks at model init. ARM
  NEON/dotprod/FP16 tables and WASM SIMD variants also exist. Project
  architecture prose misstates the probe mechanism relative to code.
- **Model scope (Overstated singular).** The headline Accurate model is
  FastConformer with TDT plus auxiliary CTC. The Tiny model is a Conformer
  with CTC only. Format support extends beyond int8: f32, f16 (widened on
  x86), and int4/GPTQ-grouped (unpacked to per-channel int8 at load unless
  a grouped flag is kept), with conversion options including LN folding.
- **Benchmark caveats (Omission).** Comparison-engine rows and the memory
  column derive from a different pass than the final build; the tabulated
  memory value precedes the final build's figure, with a documented
  position-cache tradeoff. Timing uses a fixed subset while WER uses full
  test sets; checkpoint branding and parameter-table counts differ. No
  AVX2-only-machine measurement exists — the only quantified AVX2 evidence
  is a forced-kernel slowdown ratio on the headline machine.
- **Determinism (Confirmed with omission).** Cross-CPU transcript caveat
  and its attribution confirm, including quantified cross-CPU utterance
  divergence with equal WER. Thread-count identity holds for the default
  path; an off-by-default fast mode is the documented exception.
- **Operating limits (Omission).** Whole-utterance full-context operation,
  greedy CTC/TDT heads with no beam search, language model, or timestamps,
  no resampler in the core engine, English-only supported models, and an
  input-length cap all affect Nano transfer and are unstated in the doc.
- **Chunking (Internal inconsistency in the project).** Project prose says
  no built-in chunking and lists it as planned; code and CLI implement
  chunked transcription over full-context windows. Neither the doc's
  silence nor the project prose accurately describes the checkout.
- **Whole-checkout scope (Overstated).** Beyond the compact C99 core: WASM
  builds, browser application, native loopback server, live demo, library
  API, memory-mapped loading with load-time exceptions, and a broader test
  scope than summaries state. Line-count claims in project docs conflict
  with checkout counts, and architecture layout omits server files.
- **Confirmed:** AVX2 sign-transform/clamp design, x86 runtime dispatch,
  microbenchmark/loader-validation/fuzz practices, headline RTF figure
  under its stated machine/thread conditions.

## llm.asm

- **Prefill default (Contradicted):** see load-bearing correction 4.
- **Core-count caption (Contradicted, minor).** Exec summary says 48-core;
  the benchmark caption states a lower online-core count. Values,
  protocol, and percentage range otherwise confirm, with omissions:
  comparison configuration flags, spread values, intermediate
  thread-count rows, mean-versus-peak distinction at the top thread count,
  and differing scale-file formats between compared modes.
- **Parity scope (Overstated by omission).** Greedy parity evidence covers
  a single prompt. Fast-path logit divergence against FP32 and quantized
  references is large in magnitude while greedy tokens matched — material
  context given the battle section's near-tie example, and omitted from
  the doc.
- **Huge-page method (Omission).** Percentages, hardware conditions, and
  output identity confirm. The method is a huge-page tmpfs mount plus
  thread pinning with no code change, sourced as a reported tip rather
  than a tabulated controlled experiment.
- **Scope omissions:** flagship bare-metal GPU engine plus six sibling
  modules (bare-metal OS, trainer, hypervisor, eBPF guard, zero-app OS,
  GPU engine) and ecosystem ports; Q4_0/Q4_K kernel support with build
  restrictions and prefill fallback consequences; an AVX1 fallback build
  whose numerics can diverge from the AVX2 build; a VNNI batched-prefill
  variant; paged/block KV abstraction behind the simplified layout
  wording.
- **Internal inconsistency:** binary sizes for identical builds differ
  across project README and Makefile statements. The doc neither repeats
  nor resolves them.
- **Source-list gap:** defaults that settle the prefill question live in
  files the doc does not cite (`main.asm`, `transformer.asm`,
  `constants.inc`, `Makefile`).
- **Confirmed:** FAST_Q8 kernel instruction set/grouping/prefetch/scale
  conversion, head-major layout in substance, FAST_Q8=0 as a shipped
  4-row reference kernel, tokenizer scope (noted as beyond kernel-review
  materiality).

## Machine-code battle

- **Attribution omitted:** contestant identities, harness/effort labels,
  engine sizes, cost/effort figures, and the hex-only build constraint are
  anonymized away in the doc's paragraph.
- **Performance gap understated:** percentage ranges per contestant are
  absent from the doc. The gap is thread-count-dependent and large at high
  thread counts (derived mean gap exceeding 50% at the top counts), not
  only a precision-choice story.
- **Accuracy scope:** four prompts across four checked thread counts
  confirm for both engines, with generated-token totals and the exclusion
  of the highest thread counts from the accuracy grid omitted.
- **Precision narrative (Overstated simplification):** the int8 failure
  spanned two cases; a global-scale intermediate remedy still failed;
  per-block scaling was required; a kernel-variant reduction-order change
  also flipped a result. Reports differ on token numbering and margin
  rounding, and benchmark labelling conflicts with the golden-reference
  prompt list length (counting convention unverifiable from files alone).
- **Techniques omitted:** hugepage mapping in both engines, L3-resident
  layer pinning with differentiated prefetch (including one contestant's
  negative L3 experiment), topology-aware pinning with documented failure
  handling. These are central to the reported speeds and to transfer
  caveats.
- **Verifier scope:** the script rebuilds from hex and checks tokens
  independently, but headline percentages compare engine-reported decode
  figures against a hardcoded recorded baseline, not a live rerun.
- **Provenance (Overstated as settled evidence):** the checkout contains a
  single commit with reports, engines, verifier, and golden references
  arriving together. One report admits concurrent benchmarking on the
  shared rig, a past bogus-speed defect caught by the verifier, deleted
  scratch reference material, and output text the current verifier loop
  does not emit.

## runntime

- **Branch explicitness (Overstated).** Streaming Moonshine is the
  else-branch of the architecture ternary, not a named branch. The
  architecture list and Nano absence confirm (zero Cohere matches in src).
- **Pass scope (Overstated if read broadly).** One compute pass holds per
  executor batch: encoding forms one submission, and each decode burst
  forms another with a readback wait. Burst size eight is a
  caller-adjustable default, not a cap.
- **Dispatch inventory (Simplified).** Plain dispatch has six routes
  including small-row and plain fallback routes. Quantized dispatch uses
  two bit-parameterized kernels (few-rows and tiled), not separate int4
  and int8 kernels. Epilogue fusion and load-time packing confirm.
- **Threshold measurement basis (Overstated).** Only one dispatch threshold
  carries a measurement attribution in code; others record rationale only.
  The benchmark machine named in the doc is the evaluation machine, not a
  threshold-tuning record.
- **Pipeline keying (Overstated).** Matrix dimensions and derived route
  buckets participate in the compiled-pipeline key; only intra-bucket row
  counts behave as pure uniforms. Executor reuse confirms.
- **Buffer trimming (Omission).** The pool implements trimming, but the
  Moonshine speech transcribers never invoke it; trimming as documented
  ("need explicit trimming") describes an available mechanism, not speech
  path behaviour.
- **Scope omissions:** an opt-in, off-by-default ONNX fallback at plugin
  level qualifies "WebGPU-only" (core engine unaffected); a translation
  task reads logits back per token (the inverse of the burst pattern);
  quantized MoE and TTS weight paths exist outside the speech framing.
- **Unverifiable:** the tensor-by-tensor split inside hosted Whisper files
  (weights absent from checkout); loading code and registry entries
  confirm the mechanism.
- **Confirmed:** WebGPU core, dtype exposure, weight-only quantized
  mechanism with FP fallback, burst readback default, KV preallocation and
  single cross-KV computation per utterance, benchmark setup (engine,
  precisions, dataset size, machine/backend) and ratio figures.

## Remote-only sources

### Inference optimization playbook

Paraphrases confirm substantively. Omissions: condition tags extend well
beyond hardware/model (placement, routing, phase, subsystem, workload,
change kind, scope); bundled changes are permitted when recorded and
labelled; the alternating-order rule includes an ABAB form with
neighbour-only comparison; the plateau report drops cost ranking, the
baseline comparator, the evidence requirement, and the profiling step.

### Strata

The RAM tier is simplified: all experts reside in RAM, with the CPU
computing misses in place concurrently with GPU work on cached experts;
a low-RAM mode is the exception. The SSD tier is a model-specific
n-gram lookup table read in a few rows per token, not a generic
cold-expert tier. Benchmark artifacts carry draft/non-standard status
and speed-check-only scope, omitted from the doc. The same docs centre
speculative drafting, prompt lookup, and prefix reuse, which strengthens
the doc's applicability caution beyond its stated reasoning.
Hardware/version/settings recording and per-request artifacts confirm.

### fast-gpu-asr (model card only)

The four named techniques match the cited serving text verbatim, and the
batched-offline framing confirms. The GTX suitability guidance
(FP16/small-batch prioritization) appears nowhere in that text and
should be labelled as doc judgment rather than card-sourced fact. The
card links the implementation through a pull-request path; that maturity
signal is omitted. A scales-file dependency named in the card is also
omitted (minor).

### Weight repositories

Headline figures confirm for all three rows: Nativ format/grouping/size,
FP32 alignment heads, smoke-check scope; CSTR exact-match counts,
full-precision timestamp heads, VPS speed table, and AVX2 repack range;
Handy WER figures, FLEURS deltas, and the timing-quantization caution.
Discrepancies are omissions and one quantifier:

- CSTR format list is incomplete (an additional format and a
  fast-decoder variant exist).
- Handy headline WER conditions include timestamps disabled, explicit
  language hinting, greedy verbatim decoding, and a specific text
  normalizer — relevant to a timing-focused project and unstated.
- Handy FLEURS scope (own FP32 reference, full split size) and
  normalization non-equivalence across cards are omitted.
- Nativ port limitations (unimplemented batched decoding, beam search,
  standalone forced alignment) are omitted; "most other weights" exceeds
  the card's unquantified wording.

## What the research doc gets right

To bound the corrections: CrispASR mechanism descriptions (repack routing,
both-heads CTC-mode computation, bench/parity tooling), fast-dpdfnet
transform inventory and CLI benchmark construction, TSTT kernel designs
and cross-CPU caveat, llm.asm kernel core and benchmark table values,
battle precision narratives in outline, runntime speech/KV/burst
mechanisms and benchmark setup, playbook rules in substance, Strata
record-keeping, the fast-gpu-asr technique list, and all weight-repo
headline numbers survive verification. The required changes are
qualifications, attributions, and additions — plus the load-bearing
corrections listed near the top.

## Suggested amendments to the research doc

- Correct items 1–6 under Load-bearing corrections, in place.
- Qualify every unconditional performance statement with backend, host
  class, and thread setting where the source provides them.
- Name backends wherever parity counts are quoted; reconcile the three
  CrispASR count sets in one note.
- Add the omitted operating limits for TSTT and llm.asm fallback builds,
  the entry-point dependence of CrispASR head skipping, and the
  fast-dpdfnet drop-in/streaming attribution split.
- Add provenance caveats: packaged-vs-source revisions, battle
  single-commit history and recorded-baseline percentages, TSTT
  mixed-pass benchmark rows, fast-gpu-asr pull-request maturity.
- Extend the source list with the files that settle contradicted claims
  (llm.asm `main.asm`/`transformer.asm`/`constants.inc`/`Makefile`;
  CrispASR converter and session sources; runntime dispatch files).
