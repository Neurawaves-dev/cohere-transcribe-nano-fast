# Agent B — Vulkan architecture / residency proposals

Scope: path from today's per-module resident calls (one upload + one
download + one fence wait per FFN / convolution / attention module) to a
fully device-resident encoder (state resident across all 24 blocks,
snapshots only at CTC/boundary layers), plus an async-submission scheme.
Read-only analysis; no code was changed for this document.

References read: `docs/vulkan-optimization-queue.md`,
`native/nano/vulkan_gemm.cpp`, `native/nano/encoder.cpp` (host loop and
CUDA `run_resident_blocks` at lines 559–634, the E41 reference),
`native/nano/nano.hpp` (CUDA `cuda_enc_*` declarations, lines 104–116),
`native/nano/cuda.cu` `Backend::enc_*` (lines 2594–2952),
`native/nano/shaders/*.comp`, and `docs/final-report.md` rows
E13/E14/E41/E42/E44/E39/E50.

---

## 0. Measured state and today's per-chunk accounting

Queue numbers (`docs/vulkan-optimization-queue.md`): corpus 9.833 RTFx
(28/28 exact), encoder ≈67% of corpus time, decoder ≈33%. Resident
steady-state `el`: encoder Vulkan 1.42 s vs CPU 1.66 s, decoder tied
≈1.21 s. SGEMM microbench (`benchmarks/prototypes/vulkan_sgemm_test.cpp`):
gate/up 650×2304×768 tiled32 88 GFLOPS, down 315×768×2304 tiled16
156 GFLOPS, vs ~1900 GFLOPS sustained library peak on this GPU.

Per encoder layer the host loop (`encoder.cpp:660–684`) is

```
residual_add(state, feed_forward1(state), 0.5)
residual_add(state, self_attention(state), 1.0)
residual_add(state, convolution(state),    1.0)
residual_add(state, feed_forward2(state), 0.5)
snapshot at layer==8 (ctc) / layer==18 (boundary)   [only if timing]
final: encoded.output = rms_norm(state, final_norm.weight)   [host]
```

Today each `feed_forward` / `convolution` / `self_attention` host call
tries `vulkan_*` first (`encoder.cpp:232–245`, `325–341`, `456–474`).
Each successful Vulkan module call in `vulkan_gemm.cpp` does exactly:

1. `vkMapMemory` + `memcpy` upload of the full state (`M×768` floats)
   into `ff_in`, plus small per-call uploads (FFN gate/up biases;
   conv tap weights, folded BN params, biases — see Proposal 3).
2. `vkUpdateDescriptorSets` rewrites for **every** role set, every call
   (`ensure_set` always writes, even when buffers are unchanged).
3. One command-buffer recording, one `vkQueueSubmit`, one
   `vkWaitForFences(..., UINT64_MAX)`.
4. `vkMapMemory` + `memcpy` download of the full module output.
5. A **host** bias loop over the output (`vulkan_gemm.cpp:663–666`
   generic, `849–850` FFN down-bias, `1060–1061` conv pw2-bias,
   `1312–1313` attention out-bias).
6. Back in `encoder.cpp`, a **host** `residual_add` (`177–181`) over the
   full state, then the next module re-uploads that state.

Dispatch/barrier counts in the current recordings (verified in source):

| Module | Dispatches | Global barriers | Submits |
|---|---|---:|---:|
| FFN (`rms_norm`, gate GEMM, up GEMM, `bias_silu_mul`, down GEMM) | 5 | 3 | 1 |
| Convolution (`rms_norm`, pw1 GEMM, `sigmoid_mul`, `depthwise_bn`, pw2 GEMM) | 5 | 4 | 1 |
| Attention (`rms_norm`, QKV×3, rope×2, V-copy, scores×8, softmax, AV×8, out-copy, out GEMM) | 26 | 7 | 1 |
| **Per layer (FFN+attn+conv+FFN)** | **41** | **17** | **4** |
| **Per chunk (×24 layers)** | **984** | **408** | **96** |

So today per chunk: **96 state uploads + 96 state downloads + 96 fence
waits + 96 host bias loops + 96 host residual-add passes**, plus final
host `rms_norm`. State size: `M×768×4 B` = 0.97 MB at M=315, 2.00 MB at
M=650 (the two microbench shapes; M = rows of the post-`pre_encode`
state, varies per clip/chunk).

Estimated serial (GPU-idle) cost per inter-module boundary today —
*estimates from shapes, to be replaced by the substage/timestamp
measurements in §7 before any keep decision; the CUDA E39 row is the
only measured copy cost, used as an order-of-magnitude proxy*:

- D2H + H2D of 0.97–2.00 MB through host-visible mapped memory:
  CUDA E39 (pageable copies, 0.97 MB avg) measured ~189 µs in /
  ~258 µs out per layer. Vulkan host-visible copies are the same
  transfer class; budget **0.3–0.9 ms per boundary** at M=315,
  roughly doubling at M=650.
- Host bias loop + host `residual_add`: two extra full-state passes
  in RAM (~13.6 GB/s triad ceiling, `final-report.md` Ceilings):
  ~0.1–0.3 ms per boundary.
- Fence wake + submit + descriptor rewrites + `getenv("NANO_VULKAN_KERNEL")`
  per GEMM recording (`vulkan_gemm.cpp:633, 799, 1007, 1228`, allocates
  a `std::string` per dispatch) + `unordered_map<const Tensor*,…>`
  lookups (7+ per module): ~0.02–0.05 ms per boundary, but fully serial.

Total: roughly **40–120 ms of host-serial time per chunk** sitting
between module submissions (GPU idle), i.e. **~3–8% of the 1.42 s `el`
encoder stage**, with the fraction rising for short clips (fixed
overheads shrink slower than GEMM time). Cross-check against CUDA:
E41 (the same structural change on the CUDA lane: resident state,
device bias/residual, snapshots only at CTC/boundary) measured
encoder −20% (ko) to −30% (el/ja) solo A/B. The Vulkan lane should
expect **less** than that — its modules are already single-submission
(E13/E14-analogous), so what remains is only the inter-module
round-trip + fence bubble quantified above. **Planning estimate for
Proposal 1: encoder −5…−13%, corpus total −3…−9% at unchanged decoder.**
Anything beyond that must come from Proposal 2 (kernel traffic), not
from residency accounting.

Structural fact that shapes everything below: the **only host consumers
of encoder results are (a) the residual adds, (b) the two snapshots
(layers 8 and 18, only when `timing` is set — text mode passes
`timing=false`, `encoder.cpp:678–683`), and (c) the final output.**
Once (a) moves on-device (Proposal 1), (b) and (c) are the only forced
synchronization points, and they are rare (≤3 per chunk). That is what
makes both residency and deferred-wait submission safe.

---

## Proposal 1 — Fully resident encoder state (E41 completion for Vulkan)

**Title:** `vulkan_enc_*` resident lane: device-resident state across
all 24 blocks, device bias+residual epilogues, snapshots only at
CTC/boundary layers.

### Mechanism (exact files / functions / shaders)

Mirror the CUDA E41 API 1:1 (`nano.hpp:104–116`, `cuda.cu:2594–2952`,
`encoder.cpp:559–633`) under `NANO_VULKAN` in `vulkan_gemm.cpp` /
`nano.hpp`:

```cpp
bool vulkan_enc_load(const Matrix& input);            // once per chunk
bool vulkan_enc_feed_forward(norm, gate, up, gate_b, up_b, down, down_b, float residual_scale);
bool vulkan_enc_attention(norm, q, k, v, qn, kn, out, out_b, cos, sin);
bool vulkan_enc_convolution(norm, pw1, pw1_b, dw, dw_b, bnm, bnv, bnw, bnb, pw2, pw2_b);
bool vulkan_enc_snapshot(Matrix& output);              // layers 8 / 18, timing only
bool vulkan_enc_final_norm(Matrix& output, const Tensor& norm_w);
```

Buffer roles in `VkCtx` (today's `ff_*`/`att_*`/`cv_*` become *scratch*
roles; the state stops round-tripping through them):

| Role | Buffer | Size (capacity) | Notes |
|---|---|---|---|
| **State (new)** | `enc_state` | `M_cap×768×4` | The resident activation. Read by every `rms_norm`, written only by epilogues. Device-local (Proposal 2) or host-visible in step 1a; either way never touched by host between load and snapshot/final. |
| Normed | `ff_normed` (reuse) | `M_cap×768×4` | Output of every sub-block `rms_norm`. |
| FFN gate/up/act | `ff_gate`, `ff_up`, `ff_act` (reuse) | `M_cap×2304×4` | `bias_silu_mul` in = gate/up+biases, out = `ff_act`. |
| **Update (unified)** | `ff_down` (reuse) | `M_cap×768×4` | Final GEMM output of *every* sub-block kind (FFN down, attn out, conv pw2). Today attention writes `ff_down`, FFN writes `ff_down`, conv pw2 writes `ff_in` (`vulkan_gemm.cpp:979`) — unify conv onto `ff_down` so one epilogue shape serves all. |
| Conv | `cv_wide` (`M×1536`), `cv_sig` (`M×768`) | reuse | `ff_in` is freed from resident duty. |
| Attention | `att_q/k/v/qh/kt/vh/av/out768` (`M×768` each), `att_scores` (`8×M_cap²×4`) | reuse | See capacity-stride note below. |
| Staging (host-visible) | `enc_stage` | `M_cap×768×4` | Load source + snapshot/final destination. One buffer suffices while submissions are fence-waited (step 1a); double-buffered only in Proposal 4. |
| Epilogue bias | `plain_weights` cache (existing) | 768 floats each | `down_b` / `out_b` / `pw2_b` become cached plain weights (device-local, like norms), never re-uploaded and never touched by a host loop in the resident path. |

Recording refactor (the enabling change): the three module functions
today each inline their own `ensure` / `get_weight_t` / `get_plain` /
`ensure_set` / `barrier` / `record_gemm` lambdas (duplicated 3×, plus a
4th copy in `vulkan_linear`). Hoist these to file-scope helpers taking
`VkCtx&`, and restructure each module into a *record* function:

```cpp
bool record_ffn(VkCtx& c, const DevBuf* state_in, /*…weights…*/,
                const DevBuf* update_out, float residual_scale /*<0 = no residual*/);
```

with two thin wrappers: today's `vulkan_feed_forward(Matrix…)` =
upload → `record_ffn(ff_in → ff_down, no residual)` → download + host
bias (unchanged behavior, kept as fallback), and
`vulkan_enc_feed_forward(…)` = `record_ffn(enc_state → ff_down)` +
epilogue dispatch. **The dispatch chains are byte-identical**; only the
first binding (state vs `ff_in`) and the tail change. This is what
keeps Proposal 1 from becoming a second implementation to validate.

Tail change — new epilogue shader `shaders/residual_bias.comp`
(generalizes the host `residual_add` + host bias loops; modeled on
`bias_silu_mul.comp`'s binding style):

```glsl
layout(binding=0) buffer State  { float s[]; };          // read-write (enc_state)
layout(binding=1) readonly buffer Upd { float u[]; };    // ff_down
layout(binding=2) readonly buffer Bias { float b[]; };   // cached plain weight
layout(push_constant) uniform PC { uint total; uint cols; uint scale_bits; uint pad; } pc;
// float scale = uintBitsToFloat(pc.scale_bits);
void main() {
    uint idx = gl_GlobalInvocationID.x; if (idx >= pc.total) return;
    uint col = idx % pc.cols;
    s[idx] += scale * (u[idx] + b[col]);
}
```

Dispatch `(total+255)/256` workgroups of 256, one global barrier after
the preceding GEMM (already the pattern), one barrier before the next
sub-block's `rms_norm` reads `enc_state`. FFN passes scale=0.5f,
attention/conv scale=1.0f — matching `encoder.cpp:664–676` exactly
(CUDA `enc_feed_forward` takes the same `residual_scale` parameter,
`cuda.cu:2706–2710`). One dispatch replaces: host download + host bias
loop + host `residual_add` + next host upload, per boundary.

Ops that move device-side (complete list): FFN down-bias, attention
out-bias, conv pw2-bias, all four residual adds (0.5×/1.0×), final
`rms_norm` (dispatch `pipe_norm` with bindings
`{enc_state, final_norm_plain, ff_normed}`, then copy out — mirroring
`cuda_enc_final_norm`, `cuda.cu:2621–2637`). Ops that stay host-side:
`pre_encode` (frontend is a separate queue item; the load seam is
exactly where a future resident frontend would attach, cf. CUDA E45),
log-mel/features, decoder, alignment, snapshot *consumption*.

Snapshot semantics: `vulkan_enc_snapshot` copies `enc_state` →
`enc_stage` (one `vkCmdCopyBuffer` in a tiny recording, or a map-read
if `enc_state` is host-visible in step 1a — see Proposal 2 for the
device-local variant), fence-waits, `memcpy`s into the output `Matrix`.
It must not disturb `enc_state`. Taken after layer 8's ff2 sub-block
and layer 18's ff2, only when `timing` — identical points to
`encoder.cpp:678–683` and `run_resident_blocks:623–624`.

Host loop: add `run_resident_blocks_vulkan()` in `encoder.cpp`
mirroring the CUDA branch (`559–634`), including its per-layer
tensor-pointer cache (move `EncLayerTensors` out of the
`#ifdef NANO_CUDA` function into the anonymous namespace so both lanes
share it; CUDA E50 valued this at encoder ×0.989–0.998 — on Vulkan it
also removes 96×~7 `model.get()` string lookups per chunk from the
serial path). `encode()` gains, after `pre_encode` and before the host
loop:

```cpp
#ifdef NANO_VULKAN
static const bool vulkan_enc = env NANO_DEVICE_ENC_VULKAN != "0";  // mirror NANO_DEVICE_ENC
if (vulkan_enc && vulkan_enc_load(state) && run_resident_blocks_vulkan(model, rotary, timing, encoded))
    return encoded;
// fall through: host loop over the untouched host `state`
#endif
```

### Expected gain

Removes per chunk: 95 of 96 state uploads and 95 of 96 downloads
(only the load upload and the final/snapshot downloads remain),
96 host bias loops, 96 host residual passes, and 95 fence-wait bubbles
(all replaced by in-queue barriers). Substitutions are 1:1 in the
dispatch stream (+96 epilogue dispatches, +96 barriers, negligible
GPU time: each epilogue streams ~3×0.97–2 MB ≈ 3–6 MB at device-local
rates, ~30–60 µs… at host-visible rates ~0.3 ms — see Proposal 2; even
the pessimistic case is inside the removed host time).

Planning estimate (from §0 accounting): **encoder −5…−13%**
(M=650 end), **corpus total −3…−9%**, RTFx 9.833 → ~10.2–10.8 with the
decoder unchanged. This is below CUDA E41's −20…−30% encoder figure
for the structural reason given in §0 (Vulkan modules are already
single-submission).

### Risks

- **Correctness (low):** arithmetic per element is unchanged except
  the epilogue may contract `scale*(u+b)` into an FMA where the host
  loop (`state[i] += scale*update[i]`, after a separate bias add)
  could differ by <1 ulp. CUDA E41 kept corpus/mode exactness with the
  same restructure. Gate: fixture stage parity + el/ko exactness (§7).
- **Failure atomicity (the main design hazard):** resident sub-blocks
  *mutate* `enc_state`; a mid-loop failure (alloc, submit, fence)
  cannot resume from the host path mid-chunk. Mitigation, mirroring
  CUDA: the host `state` Matrix in `encode()` is only read by
  `vulkan_enc_load` (a copy), never mutated by the resident lane
  (`enc_valid` is device-side only). Any failure → discard resident
  progress (clear `encoded.*` exactly as `encoder.cpp:629–631`),
  return false, rerun the full host loop from the intact host state.
  Cost of failure is wasted partial GPU work only. Also required:
  preflight *all* shape checks for all 24 layers at load time (the
  per-module guards in today's functions become load-time asserts), so
  the common failure mode (shape mismatch) is caught before any
  submission, not at layer 17.
- **Memory (low):** `enc_state` + `enc_stage` ≈ 2× state (~4 MB at
  M=650 capacity). Scratch totals at M_cap=650: gate/up/act 3×6.0 MB,
  `cv_wide` 4.0 MB, scores 13.5 MB, ~10×2.0 MB attention/state-sized
  buffers ≈ **55 MB** plus existing weight caches — comfortable in
  4 GB VRAM / system RAM (see Proposal 2 for which side of that split
  each buffer lives on).
- **Complexity (medium-low):** mostly refactor (hoist triplicated
  lambdas) + one new shader + one new host-loop branch. The legacy
  per-module path remains as the fallback, so the diff is additive.

### Phased steps

1. **1a — Resident correctness skeleton.** Hoist `ensure`/`get_weight_t`/
   `get_plain`/`barrier`/`record_gemm` helpers; add `enc_state`/
   `enc_stage` (host-visible via existing `make_buf`); implement
   `vulkan_enc_load/feed_forward/attention/convolution` with per-call
   fence wait (identical submission discipline to today — one submit
   per sub-block, `vkWaitForFences` before returning). Add
   `residual_bias.comp` + epilogue wiring; snapshot/final-norm export.
   Keep `enc_state` host-visible in this step to isolate variables.
2. **1b — Host loop.** `run_resident_blocks_vulkan` + shared
   `EncLayerTensors` cache + `encode()` branch + env toggle
   `NANO_VULKAN_RESIDENT` (default on, `0` disables, mirroring
   `NANO_DEVICE_ENC` at `encoder.cpp:651–654`). Preflight-all-layers
   check at load.
3. **1c — Verify** per §7 (parity fixture, timing-mode snapshot smoke,
   el/ko resident A/B both orderings). Keep-bar: pooled el+ko encoder
   median ≤0.97× baseline with all-exact transcripts; below 0.99×
   improvement → reject and keep 1a's refactor only if neutral.

---

## Proposal 2 — Device-local activation scratch (kill host-visible round-trips inside kernels)

**Title:** Move `enc_state` and all activation scratch from
host-visible (`make_buf`) to device-local (`make_buf_local`)
memory; host-visible memory only for load/snapshot staging.

### Mechanism

Today *weights* are device-local (transposed cache via
`make_buf_local`, `vulkan_gemm.cpp:141–191`, with the comment "cached
weights live in VRAM, not host-visible memory — avoids RAM pressure"),
but **every activation buffer is host-visible**:
`actA/actC` (`vulkan_linear`), `ff_in/ff_normed/ff_gate/ff_up/ff_act/
ff_down` (FFN), `cv_*` (conv), `att_*` (attention) — all allocated by
`make_buf` (`105–136`, `HOST_VISIBLE|HOST_COHERENT`) because the code
needs `vkMapMemory` to fill/drain them.

On a discrete GPU, host-visible/coherent memory is system RAM reached
over PCIe (BAR). Every SGEMM shared-tile load of A and every C store
then traverses PCIe — and the tiled kernels re-load A once per
N-tile column-block (`sgemm_tiled32.comp`: A traffic =
`M·K·(N/16)` elements per GEMM, e.g. gate at M=650: 650·768·144 ≈
72M floats ≈ 288 MB of A-loads per GEMM, most of which should be L2
hits if A were device-local). This is a plausible explanation for the
recorded 88 GFLOPS (gate) / 156 GFLOPS (down) vs ~1900 GFLOPS library
ceiling — the queue attributes it to "GEMM kernel", but no measurement
in the queue separates kernel-tiling limits from memory-placement
limits. **This is a hypothesis, stated as such; the microbench gate
below exists to kill or confirm it cheaply before integration.**

Changes (`vulkan_gemm.cpp`):

- `make_buf_local` gains `VK_BUFFER_USAGE_TRANSFER_SRC_BIT` (needed
  for snapshot/final copies *out* of `enc_state`).
- New `ensure_local(b, bytes)` beside `ensure`; `enc_state`,
  `ff_normed`, `ff_gate`, `ff_up`, `ff_act`, `ff_down` (→ update),
  `att_q/k/v/qh/kt/vh/av/out768/scores`, `cv_wide`, `cv_sig` switch to
  device-local. `plain_weights`/`weights` already are.
- Host-visible memory remains only for: `enc_stage` (load/snapshot/
  final staging, `M_cap×768×4`), and the legacy per-module path's
  `ff_in`/download buffers (kept until Proposal 1 retires them; the
  legacy path can keep using mapped copies — it is the fallback, not
  the hot path).
- Load/snapshot become in-command-buffer transfers:
  `vkCmdCopyBuffer(enc_stage → enc_state)` at the head of the load
  recording, `vkCmdCopyBuffer(enc_state → enc_stage)` +
  `vkCmdCopyBuffer(ff_normed → enc_stage)` (final-norm) at snapshot/
  export recordings, each bracketed by a compute↔transfer
  `VkBufferMemoryBarrier` (or the existing global-barrier pattern with
  `VK_PIPELINE_STAGE_TRANSFER_BIT`). Host then does one `memcpy`
  to/from `enc_stage` while the queue is fenced — same host-visible
  traffic volume as today (one state per chunk boundary) but *zero*
  host-visible traffic inside the 984 dispatches.

Interaction with Proposal 1: `enc_state` must be device-local from
1b onward regardless (it is the buffer every `rms_norm` reads 96
times per chunk; leaving it host-visible would keep the largest
repeated A-side traffic on PCIe). Scratch (`ff_gate` etc.) can flip in
1a or as this proposal's own step — but measure them separately:
1a/1b with host-visible scratch isolates the residency win; this
proposal then A/Bs locality alone.

### Expected gain

Unknown until measured — deliberately. Bounds: if A/C PCIe traffic is
the limiter at gate shape, device-local A (0.97–2.0 MB, L2-resident
across the 144 N-tile re-reads) could plausibly give **2–5× on the
gate/up GEMMs** (88 GFLOPS → several hundred GFLOPS, still below
library-class tiling), worth **tens of percent of encoder time** since
FFN GEMMs dominate the encoder (CPU substage shares: FF ≈51–55% of
encoder compute, `final-report.md` Substages; on the Vulkan lane the
GEMM share is higher still because the norm/epilogue kernels are
cheap). If the limit is actually tile arithmetic/occupancy, gain is
~0% and the change is rejected at the microbench gate having cost
hours, not days. Microbench-first gating is mandatory.

### Risks

- **Correctness (low):** pure placement change; copies are explicit.
  Barrier mistakes (missing transfer→compute visibility) are the
  failure mode — mitigated by following today's global-barrier-everywhere
  discipline around copies (performance of extra barriers is
  second-order at these dispatch times; refine later only if profiled).
- **Memory (low-medium):** activations move from pinned sysmem to
  VRAM. Scratch ≈55 MB at M_cap=650 (§Proposal 1) on top of the
  existing device weight cache; must confirm headroom against the
  4 GB VRAM constraint (queue guardrails) — sizes scale as
  `8·M_cap²·4 B` for scores (13.5 MB @650, 33 MB @1024, 134 MB @2048):
  add a hard capacity gate (Proposal 3, load preflight): if
  `scores_bytes` exceeds a budget (suggest 256 MB), refuse residency
  for that chunk and use the per-module/host path.
- **Complexity (medium):** copy plumbing in three recordings
  (load/snapshot/final) + usage-flag change. No shader changes.

### Verification gate (before integration)

`benchmarks/prototypes/vulkan_sgemm_test.cpp` shapes (gate
650×2304×768, down 315×768×2304): same kernels, A/C in device-local
vs host-visible buffers, copies excluded (fence-timed dispatch only).
Proceed to integration only if device-local wins ≥1.5× on gate shape;
then integrate behind `NANO_VULKAN_LOCAL=0/1` and confirm with the
§7 el/ko A/B (keep-bar ≥3% pooled encoder). Rejecting this hypothesis
is a valuable recorded result either way — it would prove the
88 GFLOPS figure is kernel-bound and redirect effort to tiling.

---

## Proposal 3 — Host-overhead removal: param caching, KV-cos capacity key, descriptor stability, kernel-mode caching

**Title:** Cache everything the host currently rebuilds per module
call; make descriptor sets and buffers stable across calls below a
capacity watermark.

This is the "free" proposal: no numeric changes at all, but it removes
most of the remaining serial host work *and* is a prerequisite for
Proposal 4 (deferred waits are only safe once nothing per-call
mutates shared device-visible state).

### Mechanism (all in `vulkan_gemm.cpp` / `encoder.cpp`)

1. **Kernel-mode caching.** `VkCtx` gains `int kernel_mode` read once
   in `init()` from `NANO_VULKAN_KERNEL` (rb / tiled / tiled32-auto).
   Deletes the `getenv` + `std::string` allocation per `record_gemm`
   (4 call sites). Behavior identical.
2. **1D-param device caching.** Today FFN re-uploads gate/up biases
   every call (`738–740`, into grow-only `ff_bg/ff_bu`); conv
   re-uploads tap weights + folded BN params + biases every call and
   *recomputes* them on host per call (`911–920`: allocates three
   vectors, transposes taps, computes `bnscale` with 768 `sqrt`s,
   ×24 calls/chunk). Fix: all 1D params go through the existing
   `plain_weights` device-local cache keyed by `const Tensor*`:
   `gate_bias`, `up_bias`, `pw1_b` halves, `bn_shift`, `down_b`,
   `out_b`, `pw2_b`. Conv folded params get a sibling cache
   `conv_params[dw_w] = {tapw, foldbias, bnscale}` built once
   (assert the five source `Tensor*`s match on re-lookup; they are
   process-lifetime checkpoint tensors). Deletes 2 uploads/FFN,
   6 uploads + ~6 host allocations/conv, and `ff_bg/ff_bu/cv_*` scratch
   churn.
3. **Cos/sin capacity key.** Today caching is keyed only on row count
   (`1143–1147: if (c.cos_cached_rows != M) re-upload`) and silently
   assumes fixed `hd`. The content is a deterministic function of
   (rows, cols, θ=10000) so the key is *safe today*, but it re-uploads
   ~M·48·4·2 B (≈120 KB @M=315) whenever clips alternate lengths, and
   it interacts badly with capacity growth (`ensure` may have just
   reallocated a zeroed buffer). Resident design: upload cos/sin
   **once at `vulkan_enc_load`** into capacity-sized `att_cos/att_sin`
   (grow-only by doubling, keyed by `(cols, M_cap)`), and record
   `enc_cos_rows` = rows actually uploaded; load re-uploads only if
   `M > enc_cos_rows` (prefix-extend). CUDA's `upload_rotary`
   (`cuda.cu:2939–2952`) keys by (source ptr, rows, cols) — adopt the
   same triple for the legacy path.
4. **Capacity-stride buffers + stable descriptor sets.** Allocate all
   grow-only buffers to `M_cap` (max rows seen; grow = doubling).
   Descriptor *offsets* must then be `M_cap`-based, not M-based, for
   sets to stay valid across chunk sizes. One exception, caught in
   source: attention score/AV sets use per-head offsets
   `h·M·hd`, `h·M·M` (`1196–1203`) and `qk_norm_rope.comp` writes
   Kt with stride = actual `pc.rows` — so those 16 sets
   (`ds_scores[h]`, `ds_av[h]`) are inherently M-keyed. Design: rebuild
   those 16 sets only when M changes (cache key = last M), keep every
   other set M-independent. Everything else (SGEMM `pc.K/pc.N` leading
   dimensions, `rms_norm` indexing, `copy_strided`, `depthwise_bn`)
   already indexes by actual M/N/K push constants into capacity
   buffers correctly.
   With stable buffers, `ensure_set` becomes write-once (still rewrite
   when the *weight* binding changes, i.e. per layer — see Proposal 4
   slot design; in Proposal 1's per-sub-block submissions a rewrite
   per module is required but now touches only the 3–5 sets whose
   weight changed, and only on first use per layer).
5. **Preflight-all at load** (shared with Proposal 1): shape/budget
   checks for all 24 layers + all buffer ensures happen in
   `vulkan_enc_load`, so the steady-state loop performs zero
   allocation, zero map lookups beyond the per-layer pointer cache,
   and zero `ensure` calls. Reallocation after that is only possible
   at a load boundary *after* quiescing (fence-wait all slots, §4) —
   never while a submission may be in flight. This rule is what makes
   deferred waits safe; state it in a comment at `ensure()`.

### Expected gain

Removes, per chunk: 48 FFN bias uploads + 144 conv param uploads +
24 conv host recomputations + ~984 `getenv`+string allocs + ~190
redundant cos/sin upload checks (the uploads themselves are small;
the win is host serial time and branch/cache behavior). Direct
encoder gain estimate **1–3%** (host time between submissions;
larger fraction on short clips). Its real value is enabling
Proposal 4 and de-noising measurements: after this proposal the only
host work per sub-block is recording (~41 dispatches/layer).

### Risks

- **Correctness (low):** cache-key mistakes are the hazard (conv
  folded params keyed by `dw_w` alone would be wrong if two layers
  shared a tensor pointer — they don't, but assert the sibling
  pointers). Cos/sin key must include cols. All covered by the same
  parity/exactness gates; the conv cache is additionally unit-checkable
  against today's per-call computation on the fixture.
- **Memory (negligible):** +tens of KB params; capacity rounding
  (doubling) wastes ≤2× scratch worst-case (~55 MB → ≤110 MB at the
  650 watermark) — acceptable, and the scores budget gate from
  Proposal 2 bounds the tail.
- **Complexity (low):** localized to `vulkan_gemm.cpp`; no shader or
  host-loop changes beyond load.

### Phased steps

1. Kernel-mode caching + 1D-param caches (standalone, land first —
   zero-risk, measurable on current per-module path).
2. Cos/sin capacity key in `vulkan_attention` (standalone).
3. Capacity-stride allocation + M-keyed score/av set cache, as part of
   Proposal 1's load preflight (the M_cap concept needs load to exist).

---

## Proposal 4 — Async submission: per-layer command buffers, ring of 2 slots, wait only at reuse / snapshot / final

**Title:** Chain each layer's 4 sub-blocks in one submission; record
ahead into a 2-slot ring; fence-wait a slot only before rewriting it
or reading its snapshot/final results.

### Why this is last among the structural items (honest sizing)

After Proposal 1, the host between submissions does only recording:
~41 dispatches + ~17 barriers + descriptor writes per layer (after
Proposal 3, maybe 30–80 µs of host time) against ~50–90 ms of GPU time
per layer (FFN GEMMs alone are ~25–35 ms at the recorded GFLOPS rates).
Fence-wake + submit latency is ~10–30 µs. Recording overlap therefore
buys **<0.5–1% of encoder time**, and deferred waits remove 23 of 24
remaining fence waits per chunk (worth <1 ms/chunk). The CUDA lane
recorded the analogous verdicts three times: graph/session async
pipelining neutral (`final-report.md` rejected rows: CUDA-graph
decoder session, KV-direct appends, frontend-resident round-trip
removal all measured neutral because "host launches already run ahead
of execution"). **Proposal 4 is therefore framed as conditional**: it
is the correct *shape* for the submission discipline (and the task
asks for the scheme), but it should be implemented only if
timestamp measurements (§7) show inter-layer gaps ≥2% of encoder
time after Proposals 1–3; otherwise record the scheme and reject on
evidence, per queue rules. The one place it may matter more is
timing mode, where snapshot waits pause the pipeline twice per chunk
— still only ~2×(record+copy) ≈ negligible.

### Mechanism (if triggered)

Submission unit = **one layer** (4 sub-blocks chained in one command
buffer: dispatch/barrier stream of the 4 `record_*` calls back-to-back,
which is legal because queue order + the existing global barriers
already serialize every producer→consumer pair; the residual epilogue
of sub-block *i* and the `rms_norm` of sub-block *i+1* are separated by
a barrier in the recorded stream exactly as today). Two such units
in flight max:

```cpp
struct EncSlot {
    VkCommandBuffer cmd; VkFence fence;
    // per-role descriptor sets (see below)
    VkDescriptorSet ds_norm, ds_gate, ds_up, ds_down, ds_silu,
                    ds_sig, ds_dw, ds_rope_q, ds_rope_k, ds_cp_v, ds_cp_out,
                    ds_soft, ds_att_q, ds_att_k, ds_att_v, ds_att_out;
    VkDescriptorSet ds_scores[8], ds_av[8];   // M-keyed; rebuilt per slot when M changes
};
EncSlot enc_slots[2]; int enc_slot_next = 0;
```

Rules that make deferred waits safe (each corresponds to a concrete
current hazard):

1. **Never rewrite a descriptor set that a pending submission uses.**
   Today `ensure_set` rewrites sets every call — safe only because the
   fence is waited before return. With slots, each slot owns its set
   bundle; a slot's sets are rewritten only after `vkWaitForFences`
   on that slot's fence (wait-before-reuse). Weight bindings for layer
   L+1 go into the *other* slot's sets while layer L executes.
2. **Never reset/free/reallocate under a pending submission.**
   `vkResetCommandBuffer` only on the waited slot; `ensure` growth
   only at load after waiting both slots (Proposal 3 stats this).
   Buffers themselves (`enc_state`, scratch) are *shared* between
   slots — safe because same-queue submissions execute in submission
   order, so layer L+1's dispatches cannot execute ahead of layer L's
   on the same queue; recording ahead touches no buffer contents.
3. **Host consumers wait explicitly, and only they wait:** snapshot at
   layers 8/18 → wait current slot, copy `enc_state→enc_stage`,
   memcpy out, continue (the other slot may already hold layer 9/19
   recorded — recording continues after the wait; the snapshot stalls
   recording, not correctness). Final norm+download → wait the slot
   holding layer 23. `vulkan_linear`/decoder paths keep their own
   command buffer/fence (`c.cmd`/`c.fence` legacy pair) so encoder
   ring state never aliases them; encoder and decoder are sequential
   per chunk in `main.cpp` anyway.
4. **Barriers:** unchanged global memory barriers between dependent
   dispatches (today's `barrier()` helper, hoisted to a file-scope
   `record_barrier(cmd)`). Buffer barriers (`VkBufferMemoryBarrier`
   per producer/consumer pair) are a possible later refinement to let
   the GPU overlap independent dispatches (e.g. gate‖up GEMMs, which
   today have no barrier between them and already may overlap), but
   they are *not* needed for correctness of the ring and are deferred
   until a profile shows barrier stalls — global barriers at
   compute→compute on this driver cost little relative to 5–30 ms
   GEMM dispatches.
5. **Failure handling:** any submit/wait failure → wait/drain ring,
   mark `enc_valid=false`, return false; host reruns the chunk
   (Proposal 1 atomicity). A failed slot is never reused until drained.

Descriptor pool sizing: slot bundles ≈ 2×(16 + 16) ≈ 64 sets plus
legacy sets; today's pool is `maxSets=64`, 256 storage descriptors
(`vulkan_gemm.cpp:338–343`) — raise to `maxSets=256`, poolSize 1024.
(Contrast the mega-command-buffer alternative in Proposal 6, which
needs ~984 sets.)

### Expected gain

**0–2% encoder** (removes 23 fence wakes + inter-layer recording gaps
per chunk). Corpus impact ≤1.3%. Keep-bar accordingly strict:
pooled el+ko encoder median improvement ≥2% sustained over ≥5 reps
both orderings, else reject (recorded-neutral is an acceptable
outcome, matching three CUDA precedents).

### Risks

- **Correctness (medium):** the hazards are descriptor/cmd lifetimes
  (above), all driver-dependent UB if violated (may appear to work
  and corrupt silently). Mitigation: wait-before-rewrite is
  structurally enforced (single `acquire_slot()` helper), and the
  exactness gate runs with the ring forced (env `NANO_VULKAN_RING=2`)
  on fixture + el/ko.
- **Memory:** +1 cmd buffer, +1 fence, +~32 descriptor sets per extra
  slot — negligible. Scratch buffers are *not* duplicated.
- **Complexity (medium):** slot management + restructured submit/wait
  points in the resident loop (`run_resident_blocks_vulkan` becomes
  record/submit-ahead loop with snapshot waits at layers 8/18).

### Phased steps

1. Instrumentation decision point: add optional per-layer
   `vkCmdWriteTimestamp` (env `NANO_VULKAN_TIMESTAMPS=1`) or
   host-side submit-gap timing in the Proposal-1 loop; measure gaps
   on el/ko. If <2% of encoder stage, stop here and record rejection.
2. Per-layer chaining only (1 slot, fence-wait per layer = 24 waits):
   validates chained recording + slot set bundles with no async.
3. Ring=2 recording-ahead behind `NANO_VULKAN_RING` env; A/B per §7.

---

## Proposal 5 — Cross-boundary fusions (deferred, evidence-gated)

Two candidate fusions across module boundaries, both analyzed against
CUDA precedents that measured the analogous changes neutral. Included
because the task asks for them; recommended **deferred unless
substage/timestamp evidence promotes them**, with the numbers shown.

### 5a. Bias+residual folded into the final-GEMM epilogue

**Mechanism:** new SGEMM variants `sgemm_tiled32_bias_res.comp` /
`sgemm_tiled.comp` variant for the three *terminal* GEMMs only
(FFN down, attention out, conv pw2): bindings `{A, W, State(rw),
Bias}`, push constants already allocate a 4th word (`pad`, currently
0 in every recording — reuse it for `scale_bits`, zero layout change
for the 16-byte push range). Epilogue:
`state[m·N+n] += scale·(acc + bias[n])`. Removes the Proposal-1
epilogue dispatch + its barrier + one read/write pass over update
(`M×768`) per sub-block: 96 dispatches/chunk.

**Expected gain:** ~96 × (dispatch+barrier+~2–4 MB traffic) ≈
**2–4 ms/chunk, <0.3% of encoder**. CUDA measured the identical fusion
(bias folded into axpy epilogues in the resident encoder) **neutral**
and reverted it: "expected ~1 ms/clip saving below A/B resolution"
(`final-report.md` rejected row, Encoder bias+residual fusion). Same
order here. **Recommendation: do not implement unless** the
substage profile after Proposal 1 shows epilogue+barrier ≥2% of
encoder on the *short* el clip (where fixed overheads weigh most).

**Risks if done:** SGEMM variants multiply (tiled32 + tiled × epilogue
× residual) maintenance; in-place state read-modify-write inside a
tiled kernel needs the Acc→state dependency only at epilogue (safe:
each invocation owns its `(m,n)` element), but the A operand for the
*same* GEMM is `ff_normed`/`ff_act`/`ff_down`, never state — no
aliasing hazard. Correctness gate as usual.

### 5b. Residual+norm fused kernel (epilogue of sub-block *i* merged with `rms_norm` of sub-block *i+1*)

**Mechanism:** new `residual_rms_norm.comp`: bindings `{State(rw),
Update(ro), BiasIn(ro, prev sub-block's down/out/pw2 bias), NormW(ro),
NormedOut(wo)}`, push `{rows, cols, scale_bits, pad}`. Per row
(workgroup 256, H=768 → 3 elements/thread): form
`v = state + scale·(update+bias)` in registers, partial ssq →
shared reduction (same pattern as `rms_norm.comp`), then write both
`state = v` and `normed = v·ssq_scale·norm_w`. Saves per boundary:
one full read of state (norm's) + one write≈read pass of the separate
epilogue sequence → traffic from ~(`state` R + `update` R + `state`
W + `state` R + `normed` W) to (`state` R + `update` R + `state` W +
`normed` W). Also removes one dispatch + one barrier per boundary
(96/chunk), and for the *first* sub-block of a layer the "previous
bias" is the previous sub-block's terminal bias — the fusion crosses
module boundaries by construction (FFN→attn, attn→conv, conv→FFN2,
FFN2→next-layer FFN1 with a *different* norm weight each time, which
is just a binding change).

**Expected gain:** ~96 × (one `M×768` read saved ≈ 1–2 MB at device
rates ≈ 10–20 µs + dispatch/barrier ≈ 5 µs) ≈ **1–3 ms/chunk,
≤0.2–0.3% of encoder** — same below-resolution class as 5a and as the
rejected CUDA bias+residual fusion. Additional wrinkle: the fused
kernel must also serve as the *final* norm source (`enc_final_norm`
becomes norm-only, no update) and snapshot points sit between ff2's
epilogue and the next norm — snapshots read `enc_state`, unaffected.

**Recommendation:** defer with 5a; revisit only as a bundle if
timestamp data after Proposal 4 shows dispatch/barrier gaps are
material on short clips. Norm-weight *folding into GEMM weights*
(CUDA E42 analog) is explicitly **not** proposed for the encoder:
E42's win was decoder-side (norm ≈10% of a token step at M=1,
launch-bound). At encoder M=315–650 the `rms_norm` kernel streams
~2 MB in ~20 µs against 5–30 ms GEMMs; folding the ssq scale into
SGEMM A-loads (`A[m][k]·row_scale[m]`, norm weights folded into the
transposed weight cache keyed by (W, norm_w)) would save that ~20 µs
per sub-block (~2 ms/chunk, 0.14%) at the cost of invalidating the
weight-cache key design and patching both tiled kernels' A-tile
loads. Below the queue's own "no speed claim without measurement"
bar; recorded here as considered-and-deferred.

### Also considered and rejected here (with precedent)

- **Fused gate+up GEMM** (one dispatch, shared A tile): CUDA E12
  rejected (extra copies, worse shape); custom fused gate+up+SiLU
  prototype 1.6× slower than the pair. The two GEMMs already share
  `ff_normed` through L2 once device-local (Proposal 2).
- **Flash-style fused attention:** repeatedly rejected on CUDA
  (2–3.7× slower than batched-Lt chain at T=313/626). The current
  Vulkan attention's two `copy_strided` passes (`att_v→att_vh`,
  `att_av→att_out768`, ~1–2 MB each ×24 layers ≈ 50–100 MB/chunk
  traffic ≈ 1 ms) are the only removable copies; eliminating them
  needs strided-A SGEMM variants (scores already read Kt transposed
  via the rope shader). Shelve with 5a/5b unless profiling promotes
  attention-core time; scores/AV GEMMs at hd=96, M≤650 are small
  (8·2·M²·96 ≈ 130 MFLOP at M=650) next to projections.

---

## Proposal 6 — Whole-encoder single submission (mega command buffer) — deferred alternative endpoint

**Mechanism:** record all 24 layers (984 dispatches, 408 barriers)
into one cached command buffer per `(M, timing)` shape; inline
`vkCmdCopyBuffer(enc_state→stage_ctc)` / `(→stage_bdy)` at layers
8/18; final-norm dispatch + copy-out at the tail; one submit, one
fence wait per chunk. Host reads snapshot staging buffers after the
single wait.

**Why deferred:** incremental gain over Proposal 4 is <23 fence wakes
+ recording-cache hits ≈ **<0.5% encoder**, while costs are real:
descriptor sets must be distinct per layer inside one recording
(24 layers × ~41 sets ≈ **984 sets**, pool → maxSets≥1024 and
~3300 storage descriptors, vs 64 sets in Proposal 4's slot design);
the cached recording is invalidated by any of (M, timing, weight-cache
identity, kernel mode) — a 4-key cache with silent-staleness risk;
mid-recording failures are safe (discard, host rerun) but a *wrongly
keyed* hit is a silent-corruption class bug. Snapshot copies inline
are the one genuine elegance (no snapshot stalls in timing mode).
Revisit only if Proposal 4's timestamps contradict the §4 sizing
(e.g. submit/wait latency far above the assumed 10–30 µs on this
driver — measurable in an afternoon, see §7 note).

---

## 7. Common verification protocol (all proposals; no corpus runs)

Per queue guardrails: **no full-corpus runs during iteration, one GPU
process at a time, transcripts verbatim-exact always.**

1. **Parity fixture first** (before any speed number): the existing
   stage-parity harness (`benchmarks/native_parity.py` vs the torch
   reference, French fixture) with the Vulkan resident lane on —
   mel/encoder/CTC/boundary stages must PASS at the same tolerance
   the per-module Vulkan path passes today. Snapshot correctness is
   covered here (timing/dump mode exercises layers 8/18) plus a
   timing-mode smoke on one el and one ko clip (aligned-chunks
   returned, endpoints identical to the host path modulo 5a's ulp
   note — require exact transcript text at minimum).
2. **Resident steady-state medians (primary evidence):** the resident
   JSONL protocol that produced the queue's el/ko numbers
   (el encoder 1.42 s, ko reported alongside; warm-up excluded).
   Per proposal: ≥5 reps per clip, both orderings (toggle off/on in
   separate processes, alternating), report **median encoder stage**
   and median total per clip, pooled el+ko encoder ratio, and
   `exact=true` on every rep. Toggles: `NANO_VULKAN_RESIDENT=0/1`
   (P1), `NANO_VULKAN_LOCAL=0/1` (P2), `NANO_VULKAN_RING=0/1/2` (P4).
   P2 additionally gates on the standalone
   `vulkan_sgemm_test.cpp` microbench (device-local vs host-visible,
   copy-excluded timing) before any integration A/B.
3. **Substage attribution:** `NANO_PROFILE_SUBSTAGE=1` runs before/
   after to confirm host time actually left the timed sections
   (note: substage timers wrap the *host* module calls,
   `encoder.cpp:662–677`; the resident branch needs equivalent timers
   around `vulkan_enc_*` calls or the ff/attn/conv substage slots will
   read ~0 — add them in Proposal 1b, env-gated identically).
   Optional (P4 decision point): per-layer `vkCmdWriteTimestamp`
   query readback at snapshot/final points to measure inter-layer
   gaps directly; also record submit+fence-wait latency in isolation
   (empty command buffers) to test the §4/§6 sizing assumption.
4. **Keep bars (pooled el+ko encoder median, both orderings):**
   P1 ≥3% and exact; P2 ≥3% (after ≥1.5× microbench gate); P3 ≥1%
   *or* neutral-with-host-time-removed (it is a prerequisite, judged
   on substage host time, not stage medians); P4 ≥2% else reject;
   P5/P6 only on promoted evidence. Cross-session aggregates are not
   evidence (clock variance, queue rule) — within-session ratios only.
5. **Failure-path drill (P1/P4):** force a mid-loop failure in a test
   build (env-injected allocation failure at layer >8) and confirm
   the host loop reruns the chunk and produces the exact transcript —
   the atomicity invariant of §1 must be demonstrated, not asserted.

---

## Top-3 priority

1. **Proposal 1 — Fully resident encoder state + device bias/residual
   epilogues** (E41 completion). Removes 190 state transfers, 96 host
   bias loops, 96 host residual passes and 95 fence bubbles per chunk;
   estimated encoder −5…−13% (bounded by the §0 boundary accounting,
   deliberately below CUDA E41's −20…−30% because Vulkan modules are
   already single-submission). Highest certainty-to-effort ratio;
   failure-atomic by construction (host state never mutated).
2. **Proposal 2 — Device-local activation scratch.** Unproven but
   potentially the largest single win available: every activation
   buffer currently lives in PCIe-reachable host memory while weights
   were already moved to VRAM, and the tiled SGEMM re-reads A ~144×
   per GEMM. Cheap to falsify at the microbench gate (≥1.5× on gate
   shape or reject); if confirmed, it compounds with Proposal 1
   (`enc_state` must be local anyway).
3. **Proposal 3 — Host-overhead removal** (kernel-mode caching,
   1D-param device cache incl. conv folded-param cache, cos/sin
   capacity key, capacity-stride descriptor stability). Small direct
   gain (1–3%) but near-zero risk, lands independently on today's
   path, and is a hard prerequisite for safe deferred waits.

Deferred with reasons recorded: Proposal 4 (async ring — correct
shape, expected ≤2%, gated on timestamp evidence; three neutral CUDA
precedents), Proposal 5 (epilogue/residual-norm fusions — each
~1–4 ms/chunk, below A/B resolution per the rejected CUDA
bias+residual fusion; norm folding is a decoder-regime optimization,
E42, misapplied at encoder M), Proposal 6 (mega command buffer —
<0.5% over Proposal 4 at ~984 descriptor sets and a 4-key recording
cache).

*Expected end state if 1–3 land at their planning estimates:
encoder stage −8…−20% combined (P1+P2 interaction is multiplicative
on GEMM time, not additive — measure, don't sum), corpus RTFx
9.833 → ~10.5–12 with decoder untouched; the remaining encoder bound
is then SGEMM kernel quality at 88–156 GFLOPS, which is agent
territory outside this residency brief.*
