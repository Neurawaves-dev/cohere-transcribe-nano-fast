# Agent C — Decoder-path + iteration-methodology proposals (Vulkan lane)

Status: READ-ONLY analysis proposal. No code changed, no build/GPU run made
for this document. All gains below are estimates anchored to (a) the CUDA-lane
ledger in `docs/final-report.md` (E23/E38/E40/E42/E43/E46/E47/E48), (b) the
current Vulkan code, and (c) recomputation from the pinned Vulkan run.

## 0. Ground truth used (measured / read, not assumed)

- Corpus state (`docs/vulkan-optimization-queue.md:14-19`): pinned-28 Vulkan
  9.833 RTFx, 28/28 exact; decoder tied CPU~Vulkan at ~1.21 s on el resident
  steady-state; encoder is ~67% of corpus time, decoder ~33%.
- Recomputed from `benchmarks/runs/native/native-pinned-vulkan6.jsonl`
  (84 non-warmup samples): decoder 49.58 s of 150.04 s inference = **33.0%**,
  encoder 66.5%, features+read 0.4%. Same-clip decoder reps vary widely
  (el_gr-1716__row_000235: 1.44 / 1.36 / 1.19 s across sequential reps) —
  this variance drives the methodology in §M below.
- Decoder shapes (`models/cohere-transcribe-2.0-nano/config.json:33-52`):
  width 1024, layers 4, heads 8, kv_heads 4, head_dim 128, intermediate
  3072, vocab 16384 (tied embedding), no attention/MLP bias.
  `generation_config.json`: max_length 512, prompt 6 tokens
  (`processor_config.json` prompt_template) ⇒ KV capacity = 6+506−1 = **511**.
- Host step loop (`native/nano/decoder.cpp:381-442`), per generated token:
  - **37 GEMV dispatches**: per layer q/k/v (1024/512/512×1024), self-o,
    cross-q, cross-o (1024×1024), gate/up (3072×1024), down (1024×3072)
    = 9 × 4 layers = 36, + lm_head (16384×1024) = 37. All have K≥1024,
    K%64==0, rows==1 ⇒ all take `gemv_i8`
    (`vulkan_gemm.cpp:561`). Prompt step (rows=6) and the one-time
    encoder-bridge/cross-KV projections (rows=T_enc) do **not** (rows<8
    fallthrough at `vulkan_gemm.cpp:562` → CPU Q8/SGEMV in `model.cpp:397+`).
  - **25 host RMSNorm calls/token** (6/layer: self, q, k, cross, cross-q,
    ffn; + final) — same count E42 cites for CUDA.
  - Attention fully on CPU (`decoder.cpp:277-323`): self over growing
    length (past=position_), cross over fixed T_enc every token, GQA
    group 2 for self (`heads/kv_heads`), 1 for cross.
  - Int8 weight traffic/token ≈ **73 MB** (per layer 1+0.5+0.5+1+1+1+3+3+3
    MB = 14 MB ×4 = 56 MB, + lm_head 16.8 MB). Gate/up alone = 33% of it.
  - Cross-KV host traffic/token: 4 layers × 2 × T_enc×512×4 B
    (T_enc=650 ⇒ 10.6 MB read from RAM per token).
- Current `gemv_i8` (`vulkan_gemm.cpp:400-540`, `shaders/gemv_i8.comp:1-34`):
  one **256-thread workgroup per output row**, shared-memory reduction tree
  (8 barrier steps), packed-uint32 weights with the CUDA-style per-group-64
  MSE scale search (factors 1.0/0.9/0.8/0.7/0.6) at cache fill, device-local
  weight/scale buffers (`make_buf_local`, :143). Per call it additionally:
  maps+memcpys x into `actA`, **maps+memcpys/memsets the bias buffer every
  call** (`gemv_bias`, :466-476 — decoder has no biases, so this is a 4–64 KB
  zero-fill + 2 map/unmap per GEMV for nothing), rewrites 5 descriptors
  (:486-502), resets the one command buffer, submits, and **waits on the
  fence** (:512-528), then maps+memcpys y out. 37×/token.
- Device creation is Vulkan 1.0 with no extensions/features
  (`vulkan_gemm.cpp:224,256-265`); no existing shader uses subgroup ops.
  Subgroup work (C-D1, C-D4) therefore needs an init change (see C-D4).
- Descriptor pool: 64 sets / 256 pool sizes (`vulkan_gemm.cpp:338-343`) —
  relevant to C-D6 per-weight descriptor sets (pool must grow).
- Working precedents to mirror: CUDA warp-per-row i8 GEMV + norm-folded
  variant (`cuda.cu:152-192`), merged norm-folded GEMV (`cuda.cu:194-241`,
  session lambdas :2089-2140), fused split-key attention dispatch
  (`cuda.cu:2147-2173`), device decoder session handoff pattern
  (`decoder.cpp:365-379,481-502` → `cuda_decode_continue`).

External reference (ggml Vulkan, fetched during this analysis):
`ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_base.glsl` uses a
32-thread **subgroup block** (`BLOCK_SIZE` specialization = 32),
`subgroupAdd` reduction (with a shared-memory fallback variant), vec4
weight/activation loads and multiple rows per subgroup;
`flash_attn_decode_phase_1.comp` / `_phase_2.comp` implement split-K
decode attention in f16 storage (`float16_t`/`f16vec4` KV loads,
`GL_KHR_shader_subgroup_arithmetic`, online-softmax phase merge in
phase_2). Sources:
https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_base.glsl
https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_decode_phase_1.comp
https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_decode_phase_2.comp

---

## C-D1. Warp-per-row subgroup i8 GEMV (E40 analog) — replace block-per-row

**Mechanism.** New `native/nano/shaders/gemv_i8_warp.comp`, new pipeline
`pipe_gemv_warp` (+ dsl/layout cloned from `dsl_gemv`), selected inside
`gemv_i8()` (`vulkan_gemm.cpp:400`) by an env/flag once validated:

- `local_size_x = 128` = 4 subgroups; subgroup `s` owns output row
  `gl_WorkGroupID.x*4 + s` (guard `row < rows`).
- Lane `l = gl_SubgroupInvocationID`; loop `idx = l; idx < words_per_row;
  idx += 32` (subgroup size read at runtime, see C-D4 init note; require 32
  on this device, else keep block kernel). Each lane loads consecutive
  uint32 words (coalesced across the subgroup), unpacks 4×i8 exactly as
  `gemv_i8.comp:18-24`, accumulates `part * scales[row*groups + (idx>>4)]`.
- One `subgroupAdd(acc)` (GL_KHR_shader_subgroup_arithmetic); lane 0 writes
  `y[row] = sum + bias[row]`. No shared array, no 8-step barrier tree.
- Cache fill, quantization, buffers, descriptor set (5 bindings) unchanged.
- Optional fold variant in the same study: second accumulator
  `ssq += x[k]*x[k]` in the same loop + second `subgroupAdd`, lane 0 applies
  `rsqrt(ssq/K+eps)` — i.e. C-D2 becomes a kernel variant, not a second
  project. CUDA measured ssq at +0.5–5% kernel cost and the 4-accumulator
  ssq variant as neutral (final-report REJECT rows), so single-accumulator
  ssq is the right starting point.

**Expected gain.** CUDA E40 (warp-per-row vs block-per-row): lm_head/K=1024
shapes ×0.78 kernel time, down ×0.93–0.94, integrated decoder −11…−12%
(E40 row). The Vulkan block kernel additionally pays 8 shared barriers per
row-workgroup, so plausibly at least as much headroom. Estimate:
K=1024 shapes (q/k/v/o/cross-q/gate/up/lm_head = 60 of 73 MB/token)
−10…−25% kernel time; K=3072 down −5…−10%; decoder −6…−15% standalone
(GEMV+sync is ≥60% of decoder today; see C-D6 measurement). Corpus
RTFx +2…+5% (9.83 → ~10.0–10.3) if it holds end-to-end. Confidence: medium —
must pass the microbench gate below; the barrier-heavy current kernel is
the reason to expect ≥CUDA's gain, not a guarantee.

**Exactness risk: LOW.** Same quantized weights/scales; only the reduction
association changes (subgroup tree vs shared tree) ⇒ not bitwise vs the old
kernel, but vs FP32 reference the error band is the existing i8 band.
Gate: relRMS ≤ 6e-3 vs FP32 CPU reference at every shape (E38/E40 band
0.0054–0.0055), transcript exact on proxy clips.

**Cost: S–M.** 1 shader + pipeline registration in `init()` (~:388 block),
dispatch-shape change in `gemv_i8()`, subgroup-extensions init prerequisite
shared with C-D4. Env toggle `NANO_VK_GEMV_WARP=0/1` for same-binary A/B.

**Microbench verification (no corpus).** Extend the
`benchmarks/prototypes/vulkan_sgemm_test.cpp:20-30` rotation pattern into
`benchmarks/prototypes/vulkan_gemv_test.cpp`: shapes (rows,K) =
(512,1024),(1024,1024),(3072,1024),(1024,3072),(16384,1024); 3 warmup,
20 reps, 3 rotations alternating kernels; report median µs/call and
effective GB/s = rows·K/time; relRMS vs double-precision CPU dot.
Accept: warp ≤0.90× block at (1024,1024) and (16384,1024), ≤1.0× at
(1024,3072), relRMS gates pass. Reject and keep block kernel otherwise
(CUDA precedent: several GEMV variants were ×1.0–1.1 and were rejected).

---

## C-D2. Norm-folded i8 GEMV (E42 analog), lm_head excluded

**Mechanism.** Fold RMSNorm gain into the quantized weights at cache fill
and apply the RMS scale inside the GEMV epilogue (CUDA: `cuda.cu:152-192`):

- Foldable sites only (norm immediately precedes the linear in
  `decoder.cpp:400-404,420-421,427-429`): self_norm→q/k/v, cross_norm→
  cross-q, ffn_norm→gate/up. **Never** o_proj/down (their inputs are
  attention/SwiGLU outputs, not normed) and **never lm_head**:
  final_norm→embedding stays host `rms_normalize` + plain GEMV.
  E42 lesson is mandatory here: full fold incl. lm_head passed the subset
  but flipped a cmn clip on corpus (27/28); excluding lm_head restored
  28/28 with the gain retained.
- New cache `gemv_fold_weights` keyed by (weight Tensor*, norm Tensor*)
  (pair key; do not mutate the host Tensor — it is shared). Fill: effective
  row value `W[r,i]*norm_w[i]`, then the existing group-64 MSE scale search
  (:418-446) on folded values. Scales must be recomputed on folded weights,
  not reused.
- New shader `shaders/gemv_i8_norm.comp` (or the C-D1 warp shader with a
  specialization flag): accumulate `ssq` over the same x elements loaded
  for the dot, reduce alongside acc (shared `red2[256]` second tree in the
  block kernel; second `subgroupAdd` in the warp kernel), lane 0:
  `y = acc * inversesqrt(ssq/K + eps) + bias[row]` — bias added **after**
  the scale, matching `linear(rms(x))+bias` semantics (decoder biases are
  absent anyway). Repurpose the unused `pc.pad` push word
  (`gemv_i8.comp:8`) to carry eps bits.
- API: `vulkan_linear_normfold(x,w,norm_w,bias,y)` in `vulkan_gemm.hpp`,
  called from `decoder.cpp` at the sites above behind
  `NANO_VK_NORMFOLD`. q/k_norm and cross q_norm are post-projection/head
  norms — they cannot fold into GEMV input weights; they belong to C-D4
  phase-0 (E47 analog), not here.

**Expected gain.** CUDA E42 standalone: decoder −2…−3% on long clips
(norm was ~10% of steady decoder pre-E34 there; on Vulkan the norm is a
1024-element host loop + one `h=x` copy per site, so expect the same order,
not more): decoder −1…−3%, corpus RTFx +0.3…+1%. The larger value is
synergy: folded is a prerequisite for merged-folded dispatches (C-D3) and
removes the separate norm pass inside the future session (C-D7). Do not
book C-D2 and C-D3 gains additively.

**Exactness risk: MEDIUM — the highest of the GEMV items.** Folding changes
per-group weight ranges before quantization (norm gains rescale columns),
so quantization error redistributes; E42's cmn flip came from exactly the
lm_head instance of this. Mitigations: lm_head exclusion (above), MSE
scale search already present, relRMS gate ≤6e-3 per shape **and** cmn
sentinel clips in the resident proxy (§M2) before any corpus run.

**Cost: S.** One shader variant, one cache map, one API entry, decoder.cpp
branching at 3 sites/layer.

**Microbench verification.** In `vulkan_gemv_test.cpp`: folded vs
(host-rms + plain GEMV) at (1024,1024),(512,1024),(3072,1024); relRMS vs
FP32 reference for both paths (folded ≤1.2× plain relRMS); folded kernel
time ≤1.05× plain kernel time (ssq cost check, cf. CUDA 0.5–5%) — the win
must come from removed host norm + removed upload of the normed vector,
measured as host-thread wall time around the call pair. Reject if kernel
regression eats the host saving.

---

## C-D3. Merged QKV + gate/up GEMV dispatches (E48 analog)

**Mechanism.** One dispatch over concatenated row ranges sharing one input:

- Self-attention: rows 1024(q)+512(k)+512(v)=2048, K=1024.
  FFN: rows 3072(gate)+3072(up)=6144, K=1024.
- Implementation reuses `gemv_i8`/`gemv_i8_warp` unchanged (rows is just the
  dispatch dimension): cache fill loops the 2–3 source Tensors row-by-row
  into one packed/scales/device buffer pair (per-row group-64 quantization
  is independent ⇒ **bitwise identical** to separate calls when plain; with
  C-D2 the fill folds the shared norm per segment, bitwise identical to
  separate folded calls). Extract the fill loop (:415-447) into a
  `quantize_rows_into(Tensor&, norm?, packed, scales, row_base)` helper —
  no materialized FP32 concatenation (peak extra host memory = the packed
  array, same as today).
- Host side: one `y(1,2048)`/`y(1,6144)`, decoder.cpp slices q/k/v and
  gate/up by memcpy (1–12 KB). Bias: merged bias buffer = concatenation
  (decoder: none — see C-D6, bias becomes a cached zero buffer).
- CUDA shape: `gemv_norm_qkv` / `gemv_norm_pair` lambdas (`cuda.cu:2104-2140`)
  behind `NANO_DECODER_MERGED_GEMV`; mirror as
  `NANO_VK_MERGED_GEMV` with two wrappers in `vulkan_gemm.hpp`.
- Dispatch count/token: 37 → 25 (saves 2×4 QKV + 1×4 gate/up = 12
  submit+wait+map cycles). Cross-q stays single (its norm differs).

**Expected gain.** CUDA E48 prototype: merged QKV ×0.83, gate+up ×0.95
(sync-timed), integrated decoder pooled ×0.975–0.982 — small there because
CUDA launches are cheap async. On Vulkan each eliminated dispatch removes
a full submit+fence-wait+2 maps, so expect decoder −2…−5% standalone
(upper end iff C-D6 finds fixed cost ≥5 µs/call), corpus +0.7…+1.7%.
Confidence: medium-high for direction, width set by C-D6's intercept
measurement.

**Exactness risk: LOW.** Bitwise-identical outputs are a hard microbench
gate (maxdiff == 0 vs separate calls at all shapes, plain and folded).

**Cost: S–M.** Cache-fill refactor + 2 wrappers + decoder.cpp call-site
changes. No new shader strictly required (works with today's block kernel;
stacks on C-D1/C-D2 variants when they land).

**Microbench verification.** `vulkan_gemv_test.cpp` merged section:
separate-sum vs merged wall time for QKV-2048 and gateup-6144, bitwise
check, same rotation protocol as C-D1. Accept: merged ≤0.95× separate-sum
at both merges; then resident proxy (§M2) pooled decoder ≤0.99.

---

## C-D4. Fused single-query decode attention + device-resident KV (E43 analog; enables E46/E47)

This is two coupled pieces: a fused attention kernel is worthless if KV
must be uploaded per token (cross KV is ~10 MB/token at T_enc=650), and KV
residency is worthless while attention runs on the host reading RAM.
Ship as one milestone, FP32 first.

**Mechanism.**

1. *KV residency* (`native/nano/vulkan_gemm.cpp` new session state in
   `VkCtx`, `native/nano/decoder.cpp`):
   - Per layer: selfK/selfV device-local buffers
     `511×512` floats (capacity from ctor, `decoder.cpp:360`) = 1.05 MB
     each, 8.4 MB total; crossK/crossV uploaded once per clip from the
     ctor-computed host matrices (`decoder.cpp:358-361`,
     `make_buf_local`) = 2×T_enc×512×4 B ×4 layers (T_enc=650 ⇒ 10.6 MB).
   - Session created at end of `Decoder` ctor (after `caches_` stabilizes),
     mirroring the CUDA `DevKvRef`/`self_kv_refs()` pattern
     (`decoder.cpp:365-379`). Key buffers by layer index in a
     `VulkanDecodeSession` owned by `Decoder` (guarded `#ifdef NANO_VULKAN`
     like the CUDA members), not by Matrix-object address.
   - Self-KV append per token: the fused-attention phase-1 reads the
     current position's K/V from a small staging buffer (host uploads the
     just-normed/roped k row + v row, 2×2 KB, mapped `actA`-style buffer)
     when `t == position_`; the phase-2 kernel additionally copies
     staging→cache row (see below) so future tokens read the cache.
     This avoids a separate append dispatch and a GEMV scatter variant.
     (GPU-side k-norm/rope into the cache row is a later refinement; host
     k norm+rope is 512 elements.)
2. *Fused attention kernels* — new `shaders/decode_attn.comp` (phase 1) and
   `shaders/decode_attn_reduce.comp` (phase 2), registered in `init()`
   beside `pipe_gemv` (:388-390). Design follows CUDA E43
   (`attn_fused2`, chunk=128 kept after chunk 64/256 variants were rejected,
   final-report) and ggml's split-K decode phases:
   - Phase 1: one 32-thread subgroup per workgroup; grid =
     `heads × nchunks`, chunk = 128 keys, `kv_head = head / group`.
     Lane owns a `vec4` slice of head_dim (`lane*4..lane*4+3`, buffers
     declared as `vec4[]` views: Q slice `head*32+lane`, K slice
     `t*(kv_width/4) + kv_head*32 + lane`). Registers: `q4`, `acc4`, `m`,
     `l`. Per key: `score = subgroupAdd(dot(q4,k4)) * scale` (uniform
     across lanes, no broadcast needed), online-softmax rescale of acc4
     when max updates, `acc4 += p * v4`. At chunk end lane writes
     partial `acc4` to `partials[chunk][head][lane]` (vec4) and lane 0
     writes `chunk_m/chunk_l[chunk][head]`.
   - Phase 2: one subgroup per head; two passes over ≤16 chunks (cross
     T=650 ⇒ 6, self ⇒ ≤4): global max/sum from `chunk_m/l`, then
     `out4 = Σ partial_c * exp(m_c−M) / S`, write `attn_out[head*32+lane]`.
     Same phase-2 workgroup also performs the staging→cache append copy
     (128 vec4 per matrix; global thread id < 128 copies K and V) —
     ordered after phase 1 by the in-command-buffer pipeline barrier
     (pattern already used in `vulkan_feed_forward`, :791-797).
   - Push constants: heads, kv_heads, group, kv_width/4, length, position_,
     nchunks, mode (0=self incl. staging read, 1=cross). FP32 `scale =
     1/sqrt(128)` applied to the dot exactly as host (`decoder.cpp:286,305`).
   - API: `vulkan_decode_attention(q, layer, is_cross)` in
     `vulkan_gemm.hpp/cpp`, one submission (phase1+barrier+phase2) per
     attention, replacing `decoder.cpp:415-416,423` CPU calls. Q is one
     host row (4 KB upload) in v1.
3. *Phase-0 Q fusion (E47 analog, optional sub-step, gate separately):*
   mode flag + `q_norm_w[128]` and cos/sin device buffers; each subgroup
   computes per-head ssq via a second `subgroupAdd` over its q4 slice,
   applies norm weights, and for self-attention applies RoPE using
   `subgroupBroadcast(partner)` with partner lane `lane^16` (the +64 half
   lives in lanes 16–31 under the vec4 mapping). Cross Q gets norm only
   (host code applies no RoPE to cross-q, `decoder.cpp:421-423` — preserve
   that asymmetry). CUDA E47 was worth decoder pooled ×0.959–0.971 after
   E43; here v1 keeps host q-norm/rope (1024 elements) to isolate risk.

*Init prerequisite (shared with C-D1):* request subgroup support —
apiVersion 1.1 (or `VK_KHR_shader_subgroup_basic` +
`VK_KHR_shader_subgroup_arithmetic` in `ppEnabledExtensionNames`,
`vulkan_gemm.cpp:261-264`), query subgroup size via
`VkPhysicalDeviceSubgroupProperties`, fail-soft to current paths if
unavailable (ggml keeps a shared-memory fallback for the same reason).

**Expected gain.** CUDA E43: attention was 24–28% of steady decoder,
fused kernel ×0.37–0.50 vs the 3-kernel sequence, integrated decoder
−12…−13% on long clips. On Vulkan the replaced baseline is a serial CPU
loop with exp() per key per head, so the share is at least that on long
clips: estimate decoder −8…−15% overall (−12…−18% at T_enc=650/cross,
less at short T), corpus RTFx +3…+5% (9.83 → ~10.1–10.3). Confidence:
medium (kernel design is proven; TU117 subgroup throughput at these tiny
grids — 32–48 workgroups of 32 threads — is the uncertainty, hence the
microbench gate).

**Exactness risk: LOW–MEDIUM.** Online softmax reassociates the
normalization vs the host two-pass (`decoder.cpp:295-319`): expect
relRMS ~1e-6–1e-5 (CUDA E43 measured 1.6e-07). Gate: relRMS < 1e-5 vs host
`attention()` at all proxy shapes + exact transcripts incl. cmn sentinels.

**Cost: L.** 2 shaders, session/KV plumbing in decoder.cpp, init changes.
The largest single item; schedule after C-D1/C-D3 microbenches exist.

**Microbench verification (no corpus).** New
`benchmarks/prototypes/vulkan_decode_attn_test.cpp` (modeled on
`dec_attn_fused_prototype.cu` shapes and `vulkan_sgemm_test.cpp` timing):
KV uploaded once, attention-only loop; shapes (heads,kv,T):
self (8,4,{32,170,511}), cross (8,8,{125,315,650}), head_dim 128;
reference = host algorithm copied from `decoder.cpp:277-323`; relRMS gate
above; timing 20 warmup + 200 reps, median. Accept: ≥2× faster than host
attention at (8,8,650) and ≥1.5× at (8,8,315) (CUDA prototype band was
×0.37–0.50 vs its GPU baseline; a CPU baseline should be easier to beat —
if it is not, the subgroup mapping is wrong for TU117 and we stop here).

---

## C-D5. FP16 cross-KV storage (E46 analog) — toggle after C-D4 FP32

**Mechanism.** Cross K/V converted once per clip to float16 storage
(10.6 MB → 5.3 MB at T_enc=650); self-KV stays FP32 (E46 lesson: FP16 self
was slower at T=170 and conversion recurs per token). New
`shaders/decode_attn16.comp` variant of phase 1 (phase 2 unchanged except
partial dtype stays FP32): KV buffers declared via
`GL_EXT_shader_16bit_storage` + `GL_EXT_shader_explicit_arithmetic_types_float16`
as `f16vec4[]` (ggml `flash_attn_decode_phase_1.comp` does exactly this),
converting to FP32 on load. Conversion at session init on host (2.6M
elements/clip, trivial) or a one-time device convert kernel — host first.
Env `NANO_VK_KVFP16` default off.

**Expected gain.** CUDA E46 prototype: ×0.87 at cross315, ×0.72 at
cross650 vs FP32 fused; integrated decoder pooled only ×0.986–0.990
(GEMV-dominated then). Here, post-C-D4, cross KV streaming is a larger
share of the attention kernel: estimate attention −15…−25% at T=650,
−8…−13% at 315, decoder −2…−4% on long clips, corpus +~1%. Confidence:
medium-low; only worth it if C-D4 shows bandwidth-bound phases.

**Exactness risk: MEDIUM.** CUDA E46 relRMS 2.3e-04, kept after exact
corpus. This is a lossy storage change on the argmax path → cmn sentinel
exactness is a hard gate, microbench relRMS report required, and the
toggle must remain off by default until §M2 pooled win ≥2% decoder with
all-exact transcripts. Reject criteria are explicit because E46's
integrated gain was near the noise floor.

**Cost: S** (on top of C-D4). **Microbench:** same harness/shapes as C-D4,
FP16 vs FP32 phase-1 time + relRMS vs host FP32 reference; accept only
cross650 ≤0.85× FP32 time with relRMS ≤5e-4.

---

## C-D6. Per-call sync/upload overhead — cheapest ordering first

Current fixed cost per `gemv_i8` call (37×/token): mutex, 2× map+memcpy
(x and bias), `vkUpdateDescriptorSets`×5, command-buffer reset/record,
submit, infinite fence wait, map+memcpy out. The queue's "async submission
across calls" item must **not** jump the queue for the decoder: today every
next op needs the host output (CPU norms/attention between GEMVs), so
deferred fences cannot overlap anything — async only pays after C-D4/C-D7
put the consumers on device. Order the work by (cost, risk):

1. **Measure the intercept first (gate for everything below).** In
   `vulkan_gemv_test.cpp`, sweep rows ∈ {16,64,512,1024,3072,16384} at
   K=1024 and fit time/call ≈ a + b·rows. `a` is the fixed submit/sync/map
   cost. If a < 2 µs, items 2–3 are worth <0.1% and should be skipped in
   favour of C-D3/C-D7 structural cuts.
2. **Cache the bias buffer per weight** (at `gemv_i8` cache fill, :448-454):
   allocate the bias DevBuf once (`make_buf_local` zeros or the bias copy)
   inside `GemvWeight`, keyed by (Tensor*, bias Tensor*). Deletes per-call
   `ensure(c.gemv_bias)` + map/memset (:465-476) — including the pointless
   64 KB zero-fill per token for lm_head. Risk: none (no math change).
3. **Per-weight descriptor sets + per-weight act buffers.** Store
   `ds` and dedicated `actA/actC` (sized exactly at fill: K and rows
   floats) in `GemvWeight`; write descriptors once. This also removes the
   shared-buffer grow/realloc invalidation problem. Raise the descriptor
   pool (:338-343) to ≥256 sets/1024 sizes (37 GEMV sets + existing ~20).
   Risk: none (no math change); one-time allocation count rises.
4. **Structural dispatch elimination** = C-D3 (37→25) now, C-D7 (25→1
   submission/token) later. These dominate items 2–3 if `a` is large.

**Expected gain.** Items 2–3: if a ≈ 5–10 µs (to be measured, not assumed),
saving ~2–6 µs/call ⇒ 74–220 µs/token ≈ decoder −1…−4% at ~5 ms/token
(el decoder 1.2 s over an estimated ~200-250 tokens). Corpus +0.3…+1.3%.
Confidence: low until measured — that is precisely why measurement is
item 1. CUDA's analog (E39 pinned staging) was worth encoder −2.5…−3.5%
with cheaper launches; Vulkan submit+wait is expected to cost more.

**Exactness risk: NONE** (identical kernels/buffers contents).
**Cost: S** (items 2–3 are localized to `gemv_i8` + `GemvWeight`).
**Microbench verification:** intercept fit before/after in
`vulkan_gemv_test.cpp`; accept items 2–3 iff intercept drops ≥2 µs/call
with identical outputs (maxdiff==0 vs pre-change kernel). Also add a
dispatch counter (env-gated stderr at exit) asserting 37 dispatches/token
pre-C-D3, 25 after, so ledger claims are auditable.

---

## C-D7. Device-resident decoder session, one submission per token (E23 analog) — endgame

**Mechanism.** Mirror `cuda_decode_continue` (`decoder.cpp:481-502`,
`cuda.cu:1861+`): host runs the 6-row prompt step (CPU, as today — a
warp-batch prompt GEMV was already measured neutral on CUDA,
final-report REJECT row, do not revisit), uploads prompt self-KV +
cross-KV to the C-D4 session, then `vulkan_decode_continue(...)` generates
all remaining tokens. Per token the host function records **one** command
buffer and waits **once**:

embedding gather (new `shaders/gather_row.comp`: 256 threads × vec4 from
FP32 embedding buffer — note lm_head uses the separate i8 cache; the FP32
embedding upload is 64 MB device-local once per process, budget-checked)
→ per layer: folded merged QKV GEMV (C-D2+C-D3, device x) → fused self
attention incl. q-phase0 + KV append copy (C-D4) → o-proj GEMV → residual
add (new `shaders/add_inplace.comp`, vec4 axpy pattern) → rms_norm via
existing `pipe_norm` (rows=1) → cross-q GEMV → fused cross attention →
o-proj → add → folded merged gate/up GEMV → existing `pipe_silu`
(`bias_silu_mul.comp`, zero-bias buffers bound once at session init) →
down GEMV → add → final rms_norm → plain i8 lm_head GEMV →
`shaders/argmax.comp` (256 threads over 16384 logits, lexicographic
(val,idx) combine = first-max tie-break matching `max_element` at
`decoder.cpp:441`; writes one int, host downloads 4 B and checks EOS).

All inter-dispatch barriers use the existing `barrier()` global-barrier
pattern (`vulkan_gemm.cpp:791-797`). Session owns all scratch DevBufs and
descriptor sets (the `ensure_set` pattern from `vulkan_attention`).
Host per-token work drops to: 1 submit + 1 wait + 4 B download.

**Expected gain.** CUDA E23 (session, pre-E33/E34/E38): decoder
×0.911–0.970. Here the session additionally removes 36 submit/wait/map
cycles/token and *all* host decoder elementwise/attention work (25 norm
calls, attention, SiLU, residuals, `h=x` copies, per-token Matrix
allocations in `step()`). Estimate beyond C-D1…C-D6 (not additive with
them): decoder −10…−25% vs today's host loop, corpus RTFx 9.83 →
~10.5–11.0 if decoder lands at −20%. Confidence: low-medium — this is
where Vulkan launch latency either dominates (big win) or doesn't
(session ≈ sum of kernels, small win, as in E23/E50's regime).

**Exactness risk: MEDIUM.** Same kernel math where kernels are reused;
new risk points are argmax tie-breaking (specified above), embedding
gather precision (exact copy), and prompt→session KV handoff (must copy
the host prompt-step KV bit-exactly). Gate on §M2 proxy exactness.

**Cost: XL.** Several days-equivalent; do last, reusing C-D1–C-D5 pieces.
**Microbench verification:** no standalone kernel to bench — verify by
§M2 resident proxy directly (pooled decoder ratio ≤0.90 to justify keeping
vs the C-D1+C-D3+C-D4 stack, all-exact), plus a per-token dispatch-counter
assertion of exactly 1 submission/token.

---

## M. Iteration methodology — replace full-corpus runs during development

### M1. Tier-0 kernel microbench set (the fast gate)

One harness, `benchmarks/prototypes/vulkan_decode_test.cpp` (new; built
like `vulkan_sgemm_test.cpp`, links the nano Vulkan TU), sections:

| Section | Shapes (exact) | vs reference | Report |
|---|---|---|---|
| GEMV block/warp/folded/merged | (512,1024) k/v, (1024,1024) q/o, (3072,1024) gate/up, (1024,3072) down, (16384,1024) lm_head | FP32 double dot | median µs, GB/s eff, relRMS; merged: maxdiff vs separate |
| GEMV intercept | K=1024, rows {16,64,512,1024,3072,16384} | — | fit a + b·rows ⇒ fixed µs/call |
| Decode attention | self (8,4,T∈{32,170,511}), cross (8,8,T∈{125,315,650}), hd=128 | host `attention()` alg. | median µs, relRMS |
| Host norms (baseline cost) | rms 1024, qknorm 8×128 | — | µs/call ×25/token audit |

Protocol (from `vulkan_sgemm_test.cpp:25-33`): 3 warmup reps discarded,
20 timed reps, **3 rotations alternating old/new**, report median of
rotation medians (never a single sequential mean — E49 showed sequential
timing bias ±30% from clock ramp). All weights/KV pre-uploaded once;
attention/GEMV loops are kernel-only (no H2D in the timed loop) so Tier-0
measures kernel+dispatch, and a separate "call wall" mode measures
through the public `vulkan_linear` API including maps (that gap *is*
C-D6's target).

Tier-0 acceptance (per proposal): kernel-segment win ≥10% for
math-changing items (C-D1 warp, C-D2 fold*+host-norm pair, C-D4 attn ≥2×
host at cross650, C-D5 ≤0.85×), ≥5% for bitwise items (C-D3 merged,
C-D6 trims ≥2 µs intercept drop); relRMS gates as stated per proposal.
*Fold exception: kernel-only may be ~1.0× (ssq cost) — its gate is the
host-pair wall time including removed norm.

### M2. Tier-1 resident steady-state proxy (the corpus predictor)

- Clips (resident JSONL, warmup request excluded, `--device vulkan`):
  `el_gr-1716__row_000235` (25.2 s, decoder-heaviest),
  `ko_kr-1670__row_000138` (25.8 s), `ko_kr-1679__row_000071` (10 s,
  short T_enc), `el_gr-1752__row_000511` (10 s) — the queue's el/ko
  steady-state pair extended to 4 — **plus exactness sentinels**
  `cmn_hans_cn-1759__row_000709`, `cmn_hans_cn-1972__row_000562`
  (the E42 flip family; transcript-string equality vs the control
  `text` recorded in `native-pinned-vulkan6.jsonl`).
- Protocol: **interleaved arms ABBA/BABA across separate processes**
  (env toggles `NANO_VK_*`), ≥7 reps/arm/clip after 2 warmups, median
  per clip of `stages_s.decoder` and total. Report pooled decoder ratio
  = Σ median(new) / Σ median(ctrl) over the 4 timed clips.
- Predictor (from §0 recomputation): corpus_time_ratio ≈
  0.665 + 0.3305·decoder_ratio + 0.0044 (encoder assumed unchanged);
  predicted RTFx = 9.833 / that ratio. E.g. decoder ×0.85 ⇒ RTFx ≈10.34.
- Acceptance to spend a corpus run: pooled decoder ≤0.97 for
  math-changing items (≤0.99 + Tier-0 pass for bitwise items), **every**
  clip transcript exactly equal to control, **no clip** decoder ratio
  >1.02 (short-clip regression guard — the NR16 lesson: prototype wins
  that regress short clips were reverted twice). Corpus milestone then
  runs once via `native_benchmark.py` (28 clips, existing protocol) and
  the ledger row records hypothesis/verdict/dispatch-proof alongside
  RTFx — schema additions already queued in `vulkan-optimization-queue.md`.

### M3. OOM/resource guardrails + early regression detection

- **One GPU process, enforced mechanically:** wrapper
  `benchmarks/run_vulkan_one.sh` taking `flock -n /tmp/opencode/nano-vk.lock`
  (abort if held), preflight `nvidia-smi --query-compute-apps` (abort if
  any compute pid that is not ours), `nvidia-smi` free VRAM ≥1.5 GB
  required. No parallel agents, no background build while a bench runs
  (queue rule, now checkable). Post-run: verify lock released/process gone.
- **VRAM budget (4 GB card):** encoder device-local weights dominate
  (~1 GB class, existing lane already lives within it); decoder additions
  are small and must stay capped: i8 GEMV weights+scales ≈78 MB, KV FP32
  ≈19 MB total (self 8.4 + cross ≤10.6), FP16 cross ≈5 MB, session
  scratch <10 MB, FP32 embedding for C-D7 = 64 MB. Cap: new decoder-side
  allocations ≤256 MB asserted in code (allocation failure already fails
  soft to CPU via `make_buf_local` returning empty — keep that contract;
  never abort the process on OOM).
- **Host RAM:** preflight `MemAvailable` ≥4 GB (swap-full history in the
  queue). Cache-fill refactors (C-D3) must stream per-row (no FP32
  concatenation copies). Tier-0 harness allocates one weight at a time.
- **Timeouts:** `timeout -k 10s 180s` Tier-0, 900 s Tier-1 wrapper;
  killpg on expiry, then re-check GPU is clear before next run.
- **Early regression detection:** Tier-0 runs before *every* Tier-1
  (≤2 min). Kernel >2% slower than recorded baseline in 2 rotations ⇒
  stop, do not burn Tier-1/GPU time. Tier-0 win but Tier-1 pooled ≥1.0
  ⇒ the classic prototype-vs-integration trap (CUDA chunk-variant and
  softmax precedents): reject or fix the host path, never "corpus will
  tell". Baseline numbers are pinned in the ledger row per experiment
  (hypothesis, Tier-0 µs/GB/s + relRMS, Tier-1 pooled ratio + exactness,
  verdict) — a regression is any later Tier-0/Tier-1 movement beyond
  ±2% without a ledger entry.

---

## Priority (top-3) and implementation order

Ranked by expected decoder gain × probability ÷ cost; implementation
order differs slightly (measurement piggybacks first):

1. **C-D1 + C-D2 as one kernel study** — warp-per-row subgroup GEMV with
   the norm-folded variant measured in the same harness. Proven CUDA
   analogs (E40 decoder −11…−12%, E42 −2…−3%), attacks the largest
   decoder segment (GEMV, 73 MB/token streamed), no residency
   dependencies, and C-D6's bias/descriptor caching rides along in the
   same cache refactor. lm_head fold exclusion is non-negotiable.
2. **C-D3 merged QKV/gate-up dispatches** — bitwise-safe, cuts 12 of 37
   submit/wait cycles per token immediately, and is the structural
   prerequisite that makes C-D2's fold pay twice (shared ssq input).
   Cheapest structural win on the board.
3. **C-D4 fused decode attention + FP32 KV residency** (then C-D5 FP16
   cross as a gated toggle) — removes the entire CPU attention path
   (24–28% of decoder on CUDA evidence, more here), and is the
   prerequisite for C-D7's one-submission session.

Sequencing: M1 harness + C-D6 intercept measurement first (half a day,
gates C-D1 expectations and C-D3/C-D6 sizing) → C-D1/C-D2 microbench →
C-D3 → §M2 proxy gate → C-D4 → C-D5 toggle → C-D7 session only if §M2
shows dispatch/sync still ≥10% of decoder after the above. Gains of
C-D1/C-D2/C-D3 overlap (all GEMV-path) and must not be summed; plan on
combined GEMV-segment −20…−35%, not the arithmetic sum of the rows above.
