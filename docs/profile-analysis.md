# Native runtime profile analysis (static inventory)

## Scope and limits

This document is a static, code-and-record analysis of `native/nano/`. It
introduces no new measurements. Stage shares quoted from earlier records are
leads until Phase 2 records native corpus stage shares: the only native
stage split in evidence is one pinned fixture, reported in `findings.md`
as decoder roughly 55% and encoder roughly 44% of inference-stage share.
No native rows exist in `benchmarks/run-ledger.csv` and no native run
records exist under `benchmarks/runs/`, so no native per-clip stage trend
(short/long, language, timing mode) is established yet.

Notation used below:

- `Tm`: mel frames entering the encoder. Frames are `pcm_size / 160`
  (`native/nano/audio.cpp:52`), with 128 mel columns.
- `Te`: encoder frames after subsampling. The subsampling path halves the
  time axis three times by ceiling (`native/nano/encoder.cpp:44-45`,
  `:85-86`, `:118-126`), giving a factor of 8 in the time axis for typical
  lengths. CTC and boundary encoder states have `Te` rows.
- `P`: decoder past length (prompt plus generated tokens so far).
- `Ksel`: number of distinct CTC classes selected for the supplied text,
  blank included (`native/nano/alignment.cpp:71-106`).
- GEMM shapes are written `M x N x K` for `Y[M,N] = X[M,K] * W[N,K]^T`,
  matching the row-major, transposed-weight `cblas_sgemm` call in
  `linear()` (`native/nano/model.cpp:113-114`).

All activations are FP32 (`Matrix.data` is `std::vector<float>`,
`native/nano/nano.hpp:7-13`). Checkpoint weights are BF16 on disk and are
expanded to resident FP32 at load by the `<<16` bit shift
(`native/nano/model.cpp:87-93`); there is no quantized CPU kernel and no
model-specific AVX2 dispatch in the CPU path. The optional CUDA backend
is a separate lane (`native/nano/cuda.cu`), summarized in section 6.

## 1. Verified configuration

Encoder width 768, 24 blocks, 8 attention heads, head width 96,
intermediate 2304, convolution kernel 9, subsampling factor 8
(`models/cohere-transcribe-2.0-nano/config.json`, encoder_config;
hard-coded counts at `native/nano/encoder.cpp:12-16`).

Decoder width 1024, 4 layers, 8 query heads, 4 KV heads, head dimension
128, intermediate 3072, vocabulary 16384, tied word embeddings
(`config.json`, decoder_config and `tie_word_embeddings`;
`DecoderConfig` validation at `native/nano/decoder.cpp:40-50`).

Alignment: CTC head over a 14965-class vocabulary at encoder layer index
8; boundary head at layer index 18, hidden width 256, kernel 5,
dilations 1, 2, 4, 8 (`config.json`, alignment_head_config;
`native/nano/encoder.cpp:15-16`, `native/nano/alignment.cpp:20-25`).

## 2. Per-operation inventory

### 2.1 Audio decode and log-Mel features (`audio.cpp`, `main.cpp`)

| Operation | Shape / work | Executed by |
|---|---|---|
| Decode and mono mix-down | per input sample, channel mean | libsndfile + naive loop (`audio.cpp:20-30`) |
| Resample to the mel sample rate when needed | whole signal | libsamplerate, best-quality sinc mode (`audio.cpp:33-45`) |
| Long-audio cut search | windowed energy scan over the tail region of each chunk | naive double loop (`main.cpp:34-49`) |
| Pre-emphasis | `Tm`-proportional element pass | naive loop (`audio.cpp:62-64`) |
| Window + FFT per frame | 400-tap window into a 512-point real FFT, `Tm` executions of one plan; plan created per `features()` call | FFTW float plan, `FFTW_ESTIMATE` (`audio.cpp:56-73`) |
| Power spectrum | `Tm x 257` values | naive squaring loop (`audio.cpp:72-73`) |
| Mel projection | GEMM `Tm x 128 x 257`, filter resident `[128,257]` | direct `cblas_sgemm` (`audio.cpp:75-76`) |
| Log | `Tm x 128` elements | naive `std::log` loop (`audio.cpp:77`) |
| Per-bin normalization | 3 column passes over `Tm x 128` (sum, sum of squares, scale), column access strided by 128 floats in row-major storage | naive loops (`audio.cpp:78-88`) |

Chunking note: for multi-chunk inputs the PCM slice is copied into a new
vector per chunk (`main.cpp:88-89`); the single-chunk path passes the
buffer by reference.

### 2.2 Subsampling (`encoder.cpp:40-142`, `pre_encode`)

| Step | Shape | Executed by |
|---|---|---|
| 3x3 stride-2 mel convolution + SiLU + bias | patches `((Tm+1)/2 * 64) x 9`, GEMM `M x 256 x 9`, filter `[256,1,3,3]`; patch matrix is materialized first | patch gather loop (`:48-65`), direct `cblas_sgemm` (`:68-70`), naive bias+SiLU pass (`:71-76`) |
| Depthwise 3x3 stride-2 | output `(T1 x 32) x 256`, 9 taps per output element | naive loops (`:80-115`) |
| Pointwise projection | GEMM `M x 256 x 256`, weight `[256,256,1,1]` | `linear()` (`:123`) |
| SiLU | `M x 256` elements | naive loop (`:33-37`, `:124`) |
| Depthwise 3x3 stride-2 | output `(Te x 16) x 256` | naive loops (`:125-126`) |
| Pointwise projection + SiLU | GEMM `M x 256 x 256` | `linear()` + naive loop (`:127-128`) |
| Flatten (channel-major transpose) | `Te x 4096` copy, `4096 = 256 channels x 16 freq` | naive copy loops (`:131-140`) |
| Output projection | GEMM `Te x 768 x 4096`, weight `[768,4096]` | `linear()` (`:141`) |

### 2.3 Encoder block, repeated 24 times (`encoder.cpp:314-326`)

Order per block: feed-forward 1 (residual scale 0.5), self-attention,
convolution module, feed-forward 2 (scale 0.5). Residual adds are naive
element passes (`:163-167`). Weight-matrix multiply-accumulate (MAC)
shares per frame per block, counted from tensor shapes: the two
feed-forward modules contribute 10,616,832 MACs per frame (72.0%), the
attention projections 2,359,296 (16.0%), the convolution pointwise pair
1,769,472 (12.0%), and the depthwise kernel 6,912 (0.05%).

| Component | Principal operations and shapes | Executed by |
|---|---|---|
| RMS norm (per sub-block) | row-wise over `Te x 768`, or `Te x 96` per head for Q/K norms | allocates a new `Matrix`, naive loop (`:144-161`) |
| SwiGLU feed-forward, x2 per block | norm; gate GEMM `Te x 2304 x 768`; up GEMM `Te x 2304 x 768`; `silu(gate) * up` pass over `Te x 2304`; down GEMM `Te x 768 x 2304` | 3 `linear()` calls per module (`:169-178`), bias added by naive loop inside `linear()` (`model.cpp:115-117`) |
| QKV projections | three GEMMs `Te x 768 x 768`, no bias | `linear()` (`:232-234`) |
| Q/K RMS norm + rotary | per head, width 96; cosine/sine tables `Te x 48` built once per encode with double-precision `pow/cos/sin` | naive loops (`:180-214`) |
| Attention scores | per head: GEMM `min(128,Te) x Te x 96` in query blocks of 128, then row softmax (`exp` over `Te` per row), then GEMM `count x 96 x Te`; reuses one score workspace across heads and blocks | `cblas_sgemm` (`:248-256`), naive softmax (`:216-227`) |
| Attention out projection | GEMM `Te x 768 x 768` with bias | `linear()` (`:259`) |
| Convolution module: pointwise 1 + gating | GEMM `Te x 1536 x 768`; first 768 channels multiplied by sigmoid of the next 768, per frame | `linear()` (`:265`), naive gating loop (`:266-271`) |
| Convolution module: depthwise + batch norm + SiLU | kernel 9 over time, 768 channels; per-channel scale recomputed from running statistics on every call (`:281-284`); bias/mean/batch-norm/SiLU fused in the same loop | naive loops (`:287-300`) |
| Convolution module: pointwise 2 | GEMM `Te x 768 x 768` | `linear()` (`:301`) |
| Layer snapshots (timing mode only) | full `Te x 768` copies after block 8 (CTC state) and block 18 (boundary state) | copy assignment (`:320-325`) |
| Final norm | RMS norm `Te x 768` | allocating `rms_norm` (`:327`) |

### 2.4 Decoder (`decoder.cpp`)

Once per chunk, in the `Decoder` constructor (`:309-329`):

| Operation | Shape | Executed by |
|---|---|---|
| Encoder bridge | GEMM `Te x 1024 x 768`, weight `[1024,768]` | `linear()` (`:320`) |
| Cross-attention K projection per layer | GEMM `Te x 1024 x 1024`, then in-place per-head RMS norm (head width 128) | `linear()` + naive norm (`:324-325`) |
| Cross-attention V projection per layer | GEMM `Te x 1024 x 1024` | `linear()` (`:327`) |
| Self KV cache allocation | `capacity x 512` per matrix (4 KV heads x 128), 4 layers | `Matrix` construction (`:326`) |

Per `step()` call — prompt batch of `Lp` rows once, then single-token
rows for each generated token (`:331-395`):

| Component | Per layer | Executed by |
|---|---|---|
| Embedding lookup | copy of one 1024-float row per token | `std::copy_n` (`:337`) |
| Rotary tables | `rows x 64` cosine/sine recomputed per step | naive `cos/sin` loop (`:338-342`) |
| Self-attention projections | Q GEMM `rows x 1024 x 1024`; K, V GEMMs `rows x 512 x 1024` (4 KV heads) | `linear()` (`:352-354`), no biases in decoder |
| Q/K RMS norm + rotary | head width 128, in place | naive loops (`:355-358`) |
| Self-attention | per query head (8), dot products over past length `P`, softmax, weighted value sum; score vector allocated per call | naive loops (`:242-289`), OpenMP SIMD pragmas present but inert in the current build (no OpenMP flag in `CMakeLists.txt`) |
| Cross-attention | Q GEMM `rows x 1024 x 1024`; attention over cached cross KV of length `Te` (no causal mask); each KV head is read by 2 query heads (group size 8/4) | `linear()` (`:371`), naive loops (`:373`) |
| Output projections | self and cross, each GEMM `rows x 1024 x 1024` | `linear()` (`:367`, `:374`) |
| SwiGLU FFN | per layer: norm, gate GEMM `rows x 3072 x 1024`, up GEMM `rows x 3072 x 1024`, `silu(gate) * up` pass over `rows x 3072`, down GEMM `rows x 1024 x 3072` | `linear()` (`:378-387`), naive activation (`:383-386`) |
| Tied lm_head | GEMM `1 x 16384 x 1024` on the last row only, weight is the embedding tensor; result reduced by argmax | `linear()` + `max_element` (`:390-394`) |

Decoder construction also sits inside the measured decoder stage: each
`decode()` call re-reads `config.json`, `generation_config.json`,
`processor_config.json`, and `tokenizer.json`, rebuilds the 16384-entry
token table, and finds each prompt token by linear search over the
vocabulary (`decoder.cpp:408-421`, `:95-101`). Nothing caches these
across requests in resident mode.

### 2.5 Alignment heads (`alignment.cpp`)

CTC path (used in CTC timing mode and as the anchor stage of boundary
timing mode):

| Operation | Shape / work | Executed by |
|---|---|---|
| Selected-class projection | weight rows for the `Ksel` classes present in the text (blank included) are gathered into a new `[Ksel,768]` tensor per alignment call; then GEMM `Te x Ksel x 768` per chunk | row gather copy (`:117-122`), `linear()` (`:128`) |
| Viterbi | blank-interleaved states `2*labels+1`, dynamic program over `frames x states` with a `uint8` backpointer matrix | naive double loops (`:140-190`) |
| Multi-chunk alignment | look-ahead windows re-run the Viterbi per cut until a blank falls at the edge | repeated `ctc_spans` calls (`:194-220`) |

Boundary path (boundary timing mode only; adds to the CTC anchors):

| Operation | Shape / work | Executed by |
|---|---|---|
| Encoder projection | GEMM `Te x 256 x 768` | `linear()` (`:265`) |
| Mel projection | kernel-5 convolution over `Tm x 128` via a materialized patch matrix `Tm x 640`, GEMM `Tm x 256 x 640` | patch copy + `linear()` (`:267`, `:222-239`) |
| Subframe merge | encoder state replicated across 8 subframes plus a per-subframe `[8,256]` offset, pass over `Tm x 256` | naive loop (`:270-275`) |
| 4 dilated blocks (dilations 1, 2, 4, 8) | global group norm (whole-matrix mean/variance, 3 passes over `Tm x 256`, allocating a normalized copy); kernel-5 convolution via patch matrix `Tm x 1280` + GEMM `Tm x 256 x 1280`; `erf`-based GELU pass; kernel-1 pointwise GEMM `Tm x 256 x 256`; residual add | naive loops + `linear()` (`:241-284`) |
| Output | GEMM `Tm x 2 x 256` | `linear()` via kernel-1 path (`:285`) |
| Boundary placement | per word boundary, a windowed running-maximum pass with a fresh backpointer vector per boundary | naive loops (`:293-337`) |

## 3. Call-site map, allocations, and copies

### 3.1 `linear()` and SGEMM counts

| Site | Calls | Shape pattern |
|---|---|---|
| Encoder block | 12 `linear()` (2 feed-forward modules x 3, attention x 4, convolution x 2) | `M = Te` GEMMs |
| Whole encode | 24 x 12 = 288 block calls + 3 subsampling projections = 291 `linear()` calls, plus 1 direct SGEMM (mel convolution) and per-head attention score GEMMs: 8 heads x ceil(Te/128) x 2 per block | — |
| Decoder constructor | 9 `linear()` per chunk (bridge + 4 layers x cross K/V) | `M = Te` GEMMs |
| Decoder step | 37 `linear()` per step: 4 layers x 9 (self Q/K/V/O, cross Q/O, FFN gate/up/down) + tied lm_head | prompt step: `M = Lp` (lm_head still `M = 1`); token steps: all `M = 1`, i.e. GEMV-shaped SGEMM |
| CTC projection | 1 `linear()` per chunk | `M = Te`, `N = Ksel` |
| Boundary head | 11 `linear()` per chunk (encoder proj, mel proj, 4 blocks x (conv + pointwise), out) | `M = Tm`, mostly `N = 256`, `K = 1280` for dilated convs after patching |

### 3.2 Allocation behaviour

`Matrix` owns a `std::vector<float>` (`nano.hpp:9`). The constructor
resizes it (`model.cpp:99-103`), which zero-initializes every element.
`linear()` therefore allocates a zeroed output matrix and then has SGEMM
overwrite it completely (`model.cpp:109-114`): every projection pays an
extra zero-fill pass over its output before the GEMM proper.

Returns by value from `linear()` move the vector (no element copy on
return), but allocation churn is high:

- Encoder: roughly 19 matrix allocations per block (feed-forward modules
  allocate norm/gate/up/down matrices; attention allocates norm, Q/K/V,
  output, and out-projection matrices plus one `128 x Te` score
  workspace reused across heads; the convolution module allocates norm,
  gates, and output matrices). At 24 blocks that is on the order of 450
  matrix allocations per chunk, each scaling with `Te`, plus 8
  subsampling matrices and the final norm.
- Decoder step: 3 prologue matrices (activations, cosine, sine), about
  14 matrices per layer (3 norm-input copies, 9 projection outputs,
  2 attention outputs), plus 2 score vectors per layer allocated inside
  `attention()`, plus last-row and logits matrices: roughly 60 matrix
  allocations and 8 score-vector allocations per token step.
- Each `linear()` bias epilogue is a separate naive pass over the whole
  output (`model.cpp:115-117`), so biased encoder projections pay a
  read-modify-write pass over `M x N` after the GEMM.

### 3.3 Where copies occur

- Decoder: `h = x` copies the activation matrix 3 times per layer per
  step (`decoder.cpp:350`, `:369`, `:376`) before each in-place
  normalization; K/V rows are copied into the self cache (`:363-364`);
  the embedding row is copied out (`:337`).
- Encoder: CTC and boundary snapshots copy the full `Te x 768` state
  (`encoder.cpp:321`, `:324`, timing mode only); the flatten step copies
  `Te x 4096` values into channel-major order (`:131-140`); the mel
  convolution and depthwise steps materialize patch/neighborhood copies
  (`:48-65`, `:80-115`).
- Alignment: selected CTC weight rows are gathered into a fresh tensor
  per call (`alignment.cpp:119-122`); boundary convolutions materialize
  patch matrices of `Tm x 640` (mel proj) and `Tm x 1280` (each dilated
  block) before the GEMM (`:228-238`); group norm allocates a full
  normalized copy (`:248`).
- Bookkeeping: encoder sub-blocks rebuild tensor-name strings and do
  `unordered_map` lookups per projection (`encoder.cpp:170-173`,
  `:231-234`); the decoder does the same per layer per step
  (`decoder.cpp:346-379`). These are small next to GEMM traffic but are
  pure overhead per token step.
- Repeated setup work inside measured stages: FFTW plan per `features()`
  call (`audio.cpp:59-61`); decoder JSON/tokenizer reload and linear
  prompt search per chunk (`decoder.cpp:410-421`); rotary tables per
  encode (`encoder.cpp:184-193`, once per chunk, and per decoder step
  for the current rows, `decoder.cpp:338-342`); batch-norm scales
  recomputed per convolution call (`encoder.cpp:281-284`).

## 4. Evidence table: what is measured today

Native binary JSON output fields, defined at `main.cpp:131-135` and
`:185-190`: transcript text, word chunks, alignment error, input path,
audio duration amount, chunk count, a stage-durations object with
subfields `read_and_split`, `features`, `encoder`, `decoder`,
`alignment`; total elapsed for the request; peak resident set size; and
in the wrapper, model-load duration, OpenBLAS thread count, and device
string. Exact key spellings are at those lines.

| Source | Measured | Not measured |
|---|---|---|
| Native JSON stage fields | `read_and_split` = decode + mono + optional resample + cut search (`main.cpp:78-80`); `features` = FFT/mel/log/normalize per chunk (`audio.cpp:48-90`); `encoder` = subsampling + 24 blocks + final norm (+ snapshots when timing or dump is on) (`main.cpp:91-93`); `decoder` = whole `decode()` call: config/tokenizer reload, prompt build, bridge + cross-KV precompute, token steps, detokenize (`decoder.cpp:408-443`); `alignment` = target building + CTC projection/Viterbi (+ boundary head and placement in boundary mode), zero-initialized when timing mode is off, so a zero there means "not run" | any split inside encoder (attention vs FFN vs conv.), inside decoder (prologue vs cross-KV vs per-token steps), or inside alignment (CTC vs boundary); token count and `Te`/`Tm` are not emitted, so per-token and per-frame normalization needs the harness to count them |
| Native single-fixture smoke (`findings.md`) | decoder roughly 55%, encoder roughly 44% of inference-stage share on the pinned French fixture | whether that split holds across clips of differing frame counts (`Tm`/`Te`), languages, or timing modes; no native corpus stage records exist yet |
| CrispASR bench env (`CRISPASR_COHERE_V2_BENCH=1`; described in `docs/research-review.md`, parsed by the external corpus benchmark script) | CrispASR-internal stage values for mel, encoder, decode, and timestamp work, plus generated-token count and a per-token ratio; the Vulkan timestamp record's medians put encoder and decode each at roughly 40-50% of stage share on its three clips, with mel at roughly 3-10% and the timestamp stage at 0% (text-only) to roughly 11-18% (timing modes) | sub-operation splits; stage-scope equivalence with the native binary (different frontend boundaries, quantized weights, different kernels). Note also the recorded caveat that CrispASR timestamped calls build both timestamp heads even in CTC mode (`docs/research-review.md`), whereas the native CTC mode skips the boundary head entirely, so CrispASR CTC-mode timestamp share is not a model for native alignment share |

Bottom line: the only measured stage evidence for the native runtime is
the single-fixture split. Corpus stage shares per clip shape and mode
remain unmeasured and are the Phase 2 deliverable; until then, rankings
below lean on that one split plus shape-based traffic arithmetic.

## 5. Roofline inputs

Resident FP32 weight bytes, computed from `native/nano/tensors.jsonl`
(456,018,847 contract elements; the 24 int64 batch-norm counters are not
resident). Total resident FP32: 1,824,075,292 bytes (1,739.57 MiB).

| Component | Elements | FP32 bytes | Share of resident |
|---|---|---|---|
| Encoder layers (24 blocks) | 354,562,584 | 1,418,250,240 | 77.8% |
| Decoder layers (4) | 67,123,200 | 268,492,800 | 14.7% |
| Decoder embedding (also tied lm_head) | 16,777,216 | 67,108,864 | 3.7% |
| CTC head (full 14965 x 768) | 11,508,085 | 46,032,340 | 2.5% |
| Subsampling frontend | 3,285,760 | 13,143,040 | 0.7% |
| Boundary head | 1,940,482 | 7,761,928 | 0.4% |
| Encoder bridge | 786,432 | 3,145,728 | 0.2% |
| Featurizer tables | 33,296 | 133,184 | 0.01% |
| Norms (encoder final, decoder final) | 1,792 | 7,168 | negligible |

Per-token decoder traffic (single-token step, weights streamed once):
72.0% of the MAC count is in the four FFN triples; per layer the nine
projections touch 14,680,064 weight elements (58,720,256 bytes), the
four layers touch 58,720,256 elements (234,881,024 bytes), and the tied
lm_head touches 16,777,216 elements (67,108,864 bytes) — 22.2% of the
per-token total. Total per generated token: 75,497,472 weight elements,
301,989,888 bytes (288 MiB), about 150,994,944 FLOPs at 2 FLOPs per MAC.
Weight-only arithmetic intensity is therefore 0.5 FLOPs per byte — the
classic GEMV streaming regime, and 288 MiB per token is 24x the 12 MiB
shared L3 noted in the goal document, so weights cannot be cache-resident
across token steps. Activation traffic per token (a few hundred KiB of
`1024`-wide matrices) is under 0.5% of the weight traffic. KV traffic per
token adds `16384 bytes x (Te + P)` for cross plus self attention reads
(4 layers x 2 matrices x 512 floats x 4 bytes), times a factor of 2 for
query-head sharing of each KV head in the naive loops; cross-KV reads
repeat for every token against the same `Te` rows.

Per-frame encoder traffic: one block touches 14,773,440 resident
elements (59,093,760 bytes; 56.34 MiB) and performs 14,752,512 weight
MACs per frame. If each weight matrix is streamed once per chunk (the
large-`M` GEMM regime), encoder weight traffic is 1,418,250,240 bytes
per chunk independent of `Te`, i.e. `1,418,250,240 / Te` bytes per frame,
while MACs per frame stay constant at about 354.6 million across the 24
blocks — weight-traffic intensity grows proportionally to `Te`
(roughly `0.5 x Te` FLOPs per weight byte, before attention-score work:
per block the score/value GEMMs add `1536 x Te` MACs per frame plus
`8 x Te x Te` exponentials in softmax). For short inputs the encoder is
therefore in the same streaming regime as the decoder; for long inputs
it trends compute-bound. Activation traffic per block is on the order of
15,000 element writes per frame across norm/gate/residual passes, times
24 blocks.

Alignment traffic: the CTC projection streams only the selected rows,
`Ksel x 768` elements, once per chunk (versus 46,032,340 bytes for the
full head). The boundary head streams about 1.74 million weight elements
per chunk but at mel-frame rate `Tm` (roughly `8 x Te`), and its patch
matrices add `Tm x 1280` floats of copy traffic per dilated block.

Still-needed measured numbers (none exist in current records): the
achieved streaming rate for GEMV-shaped FP32 weight traversal at the
decoder shapes (`[16384,1024]`, `[3072,1024]`, `[1024,1024]`), the
achieved compute rate for large-`M` SGEMM at encoder shapes, and the
effective rate of the naive attention loops. With those three rates,
per-token weight bytes (301,989,888) and per-frame encoder MACs convert
directly into stage-time ceilings.

## 6. Optional CUDA linear lane (noted, not ranked for Phase 4)

`linear()` dispatches to `cuda_linear` only when the weight is resident
and large enough, otherwise falls back to OpenBLAS SGEMM
(`model.cpp:110-112`, `cuda.cu:142-149`). Weights are cached on device
converted to FP16 (`cuda.cu:203-220`), halving streamed weight bytes for
the custom warp-per-row matrix-vector kernel used when `M = 1`
(`cuda.cu:79-102`, `:164-169`); larger `M` uses cuBLAS FP16-input /
FP32-accumulate GEMM with per-call activation conversion (`:170-182`).
Bias is added on the host after the device-to-host copy (`:186-193`).
This lane is evaluated separately in Phase 5 of the plan.

## 7. Ranked hypotheses for Phase 4

Amdahl ceilings from the single-fixture split (decoder 55%, encoder
44%, remainder about 1%): eliminating the decoder stage entirely caps
end-to-end gain at 1 / (1 - 0.55) = 2.22x; eliminating the encoder caps
at 1 / (1 - 0.44) = 1.79x. Halving the decoder stage gives
1 / (0.44 + 0.275 + 0.01) = 1.38x; halving the encoder gives
1 / (0.55 + 0.22 + 0.01) = 1.28x. All rankings inherit the caveat that
these shares come from one fixture.

| Rank | Hypothesis | Gain basis | Risk | Cost | Smallest discriminating measurement |
|---|---|---|---|---|---|
| 1 | Decoder token-step projection path is weight-streaming-bound: 37 `M = 1` SGEMM calls per token stream 288 MiB of FP32 weights per token at 0.5 FLOPs/byte, with the tied lm_head alone at 22.2% of that traffic. A GEMV-shaped kernel, pre-packed layout, or narrower weight storage for the projection set attacks the dominant term directly | Decoder is the larger stage share (55%); ceiling 2.22x, and a 2x decoder-stage gain alone yields 1.38x end-to-end | Medium-high if weight storage narrows (argmax/transcript quality gate); medium for a pure kernel swap at FP32 | Medium | Isolated-shape comparison at `[16384,1024]` (lm_head) and `[3072,1024]` between current SGEMM and the candidate at equal output tolerance, then a single-fixture stage check token-normalized by generated-token count. Reject if the isolated gain does not move the decoder stage |
| 2 | One global OpenBLAS thread count cannot suit both regimes: large-`M` encoder GEMMs want threads, `M = 1` decoder GEMVs pay synchronization per call across 37 calls per token. The binary already exposes the count (`main.cpp:180-181`) | Both stages are large (55% / 44%); thread-sensitive fraction is exactly what a sweep reveals, bounded by the same ceilings | Low (configuration only) | Low | Sweep the exposed thread setting over the count set {1, 2, 4, 6, 12} on one fixture and compare the encoder and decoder stage fields separately. If the per-stage optima differ, a per-shape setting is justified; if they coincide, reject |
| 3 | Encoder elementwise epilogues and transcendentals cost disproportionate to their element counts: per block per frame, SiLU gates over 2304-wide matrices, sigmoid gating over 768, bias passes over every projection output, and softmax `exp` over `Te` entries per row per head (`8 x Te x Te` exponentials per block, `192 x Te x Te` per chunk) all run as scalar loops, while the FFN modules are 72.0% of encoder weight MACs | Encoder share 44% (ceiling 1.79x); the `Te`-squared exponential count grows faster than any GEMM term, so this hypothesis strengthens with clip length in frames | Low for exact vectorized transcendentals; medium-high for approximations (quality gate) | Medium | Microbenchmark the `silu(gate) * up` loop at `Te x 2304` and the softmax loop at two distinct `Te` values, exact vs candidate; confirm with the encoder stage on two fixtures of differing frame count. A flat `Te` scaling of the softmax loop time rejects the transcendental part |
| 4 | Repeated setup inside the measured decoder stage: every `decode()` call reloads four JSON files, rebuilds the 16384-entry token table, and linear-searches the vocabulary per prompt token (`decoder.cpp:95-101`, `:410-421`), unlike the alignment assets which are cached (`alignment.cpp:53-64`) | Included in the 55% decoder stage; weighs most when generated-token count is small, amortizes toward zero per token as output grows — the token count per stage interval decides | Low | Low | Cache the tables behind the same pattern as the alignment assets and compare the decoder stage on the same fixture, normalized by generated-token count. No movement rejects it for that shape |
| 5 | Allocation and copy elimination: roughly 60 matrix allocations per token step, `h = x` copies 3x per layer, zero-filled outputs before every SGEMM, and on the order of 450 allocations per encoder chunk | Decoder activation traffic is under 0.5% of its 288 MiB per-token weight traffic, so the byte-based ceiling is small; the case rests on allocator and zero-fill overhead, which the byte count does not capture | Low | Medium (refactor breadth) | Single-change variant reusing step scratch (one persistent `h` buffer, output buffers for `linear()`) measured on the decoder stage, token-normalized. Within-noise movement means allocator overhead is not the binding term and ranks below hypothesis 1 permanently |
| 6 | Decoder attention loops are naive and GQA-unaware: cross-attention re-reads every KV row for 2 query heads, at `8192 x Te` MACs per token across layers versus 75.5 million projection MACs per token (1.1% at `Te = 100`, 10.9% at `Te = 1000`, illustrative frame counts) | Share of the 55% decoder stage grows linearly with `Te` (cross) and with past length `P` (self); negligible for short frame counts, material for long ones | Medium (indexing/grouping correctness) | Medium | Compare decoder stage per token across fixtures with differing `Te` at similar token counts: a clear `Te` slope indicts the loops; flatness rejects priority |
| 7 | Encoder depthwise convolution loop (kernel 9, strided tap access, batch-norm scale recompute per call) is inefficient per MAC | MAC share is only 0.05% depthwise (+12.0% pointwise SGEMM) inside a 44% stage, so the ceiling is small unless per-MAC cost is an order of magnitude worse than SGEMM | Low | Low-medium | Isolated loop comparison at `Te x 768 x 9` against a tiled or im2col form; proceed only if the isolated ratio is large |
| 8 | Audio front-end (per-call FFTW plan, column-strided normalization passes, best-quality sinc resampling) | On the native fixture the non-encoder/decoder remainder is about 1% (ceiling about 1.01x); the CrispASR record's mel share of 3-10% uses a different scope and backend, so it does not transfer | Low | Low | Phase 2 corpus stage shares: if `features` plus `read_and_split` stays near 1% across clips, reject priority regardless of local loop quality |
| 9 | Boundary-head patch copies and group-norm passes, and repeated Viterbi windows in multi-chunk alignment (timing modes only) | No native timing-mode stage share is recorded yet; CrispASR timestamp shares (11-18%) cover different head scope and cannot be charged to this runtime. Ceiling unknown until Phase 2 measures the alignment stage in CTC timing mode vs boundary timing mode | Low (scratch reuse); medium (Viterbi windowing) | Medium | Same-fixture alignment-stage comparison between CTC timing mode and boundary timing mode isolates the boundary head plus placement; a multi-chunk fixture exposes repeated-window cost |

## 8. Code-level surprises worth carrying into Phase 4

1. `linear()` zero-initializes its output matrix before SGEMM overwrites
   it (`model.cpp:109-114`) — a full extra pass over every projection
   output, and the output is freshly allocated on every call (hundreds
   per chunk, plus 37 per token step).
2. The bias epilogue in `linear()` is a separate naive `M x N` pass
   (`model.cpp:115-117`), applied even where the caller immediately
   overwrites regions (convolution gating in `encoder.cpp:266-271`).
3. Decoder M=1 steps go through the general SGEMM entry point 37 times
   per token (`decoder.cpp:352-393`); whether OpenBLAS packs the weight
   panel per call is a dispatch question the Phase 4 microbenchmark in
   hypothesis 1 must answer with counters, not assumption.
4. `decode()` reloads tokenizer/config JSON and rebuilds the token table
   on every call, per chunk (`decoder.cpp:410-421`), inside the timed
   decoder stage; alignment assets, by contrast, are cached
   (`alignment.cpp:53-64`).
5. Prompt tokens are located by linear search over the vocabulary with
   string compares (`decoder.cpp:95-101`), per chunk.
6. Encoder softmax exponentials scale with the square of the frame
   count per block (`encoder.cpp:251-253` calls the naive softmax over
   the full row for every query row and head).
7. The mel normalization in `features()` makes three column passes over
   a row-major matrix (`audio.cpp:78-88`) — stride-128 access throughout.
8. Boundary convolutions materialize patch matrices (`alignment.cpp:228-238`)
   and group norm allocates a full copy with three whole-matrix passes
   (`:241-256`), at mel-frame rate.
9. Multi-chunk CTC alignment re-runs the Viterbi over look-ahead windows
   (`alignment.cpp:194-220`), so cost per chunk can exceed a single pass.
10. OpenMP SIMD pragmas in the decoder attention and norm loops are
    inert in the current build: no OpenMP flag is set in
    `native/nano/CMakeLists.txt` (`decoder.cpp:214`, `:264`).
11. Tensor-name string building and hash-map lookups precede every
    projection in both encoder and decoder (`encoder.cpp:170-173`,
    `decoder.cpp:346-379`).
12. The retained-chunk path frees the encoder output before alignment
    (`main.cpp:108`) — a rare copy avoided; snapshots for timing modes
    are the exception noted in section 2.3.

## 9. Substage measurements on the kept binary (2026 session runs)

Env-gated substage timers (`NANO_PROFILE_SUBSTAGE=1`, encoder.cpp) on
representative clips. Encoder split: feed-forward 51-55% (of which
GEMM projections 94%, SiLU about 4%, norm about 2%), attention
22-27% (projections about 15% of encoder, scores/softmax/output core
about 18%, softmax alone about 1.4%), convolution module about 11%
(pointwise GEMMs dominate; depthwise segment is the remainder),
subsampling frontend about 11%. Conclusion: after E2/E6/E7 the
encoder is GEMM-dominated; remaining naive-loop shares (norms,
softmax, SiLU, depthwise) are each at most a few percent. Further
encoder gains require faster GEMMs at M=125 shapes (quantized packed
kernels measured slower than OpenBLAS in three prototype generations)
or fewer GEMM calls (fusion measured slower, E12).
