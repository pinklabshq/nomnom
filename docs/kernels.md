# Metal kernels

Every Metal kernel nomnom has, grouped by role, with what it computes, its numerics contract and the design choices behind it. The host-side contract for each kernel (argument struct, buffer indices, grid, limits) is the block comment above it in `src/gpu/abi.h`; that file is the reference, and this document points into it.

Performance numbers are deliberately absent. They change with every kernel revision and every chip. Measure with `nomnom bench` (`docs/benchmarking.md`) or a test's `--bench` flag.

## 1. Conventions

### 1.1 Numerics contract

The parity target is the HF reference in bf16 (`docs/inkling2.md` §6). The engine reproduces every bf16 rounding point of that reference and does everything else in f32.

- **Activations are f32 in device memory.** Where the reference rounds a value to bf16, the kernel stores `bf16_round(v)` (round to nearest, ties to even; `src/gpu/kernels/common.h`) in that f32. Where the reference keeps f32 (the residual `r = h + a'`, AttnRes outputs, message-gate outputs, router logits), the kernel keeps f32.
- **Weights are decoded exactly.** bf16 widens to f32 exactly. An NVFP4 weight `e2m1 * e4m3` has at most 6 significant bits and an MXFP8 weight `e4m3 * 2^e` at most 4, so both are exact in f32 (and in bfloat, which the prefill matmuls rely on). The simdgroup-matrix kernels form an NVFP4 weight in half, as `(e2m1 * 2^-14) * e4m3` (`q_e2m1h8`, `q_e4m3h` in `quant.h`): every such product is a multiple of 2^-24 below 0.17 with at most 6 significant bits, so half holds it exactly, and the accumulators are scaled back by 2^14 after the K loop.
- **Reductions accumulate in f32.** The tests compare against references that accumulate in f64 (`tests/ref/`). The only difference left is f32 summation order, which occasionally moves a bf16 rounding by one step.
- **The NVFP4 factor is applied per output row**, after the f32 dot product: `y = bf16(f * sum(e4m3(scale) * sum(e2m1 * x)))`. HF rounds every dequantized weight `e2m1 * scale * f` to bf16 at load instead. Applying the exact product is the deliberate deviation of `docs/inkling2.md` §5.2: it costs nothing in the kernel and keeps tiny products out of the subnormal range. Parity fixtures for the engine come from `tools/ref` in `--exact-dequant` mode.
- **The reference's rounding order is kept even where it costs work.** Two examples: attention logits are rounded three times (after `q.k`, after the scale, after the bias), and attention probabilities are rounded to bf16 after normalization (section 3.4).

### 1.2 ABI

`src/gpu/abi.h` is included by the host (C and Objective-C), the tests, and every kernel.

- **Argument structs** hold only 32-bit integers and floats, with explicit padding. Each is followed by `NN_ABI_SIZE(T, n)`, a static assert of its size that runs in both the C and the MSL compiler, so host and kernel cannot disagree about a layout silently.
- **Buffer indices** are named enums (`NN_GEMV_BUF_W`, ...). Host code never uses a bare index.
- **Binding offsets are 16-byte aligned.** Kernels load 16-byte vectors. `.nnq` tensor parts are 256-byte aligned (`docs/nnq-format.md` §3) and arena offsets are 256-byte aligned (`src/model/ctx.m`).
- **Function constants** specialize one kernel into variants: bf16 rounding on or off, softcap, weight format, fused epilogues, model dimensions the loops depend on, and the test-only mutation switch. `nn_gpu_pipeline_fc` (`src/gpu/device.m`) builds and caches one pipeline per (kernel, constant values) and refuses a kernel whose required constant was not given.
- **Function-constant indices are global.** Each block of `abi.h` owns a range:

  | Range | Block |
  |---|---|
  | 0-6 | dense GEMV, RMSNorm, AttnRes, message gates |
  | 32-40 | decode attention, short conv |
  | 64-68 | quantized weights: router, experts, quantized GEMV |
  | 96-98 | embedding, quantized message gates |
  | 128-133 | prefill |
  | 160-165 | fused decode |
  | 192-197 | multi-row decode |

  A new constant takes the next free index in its block's range.
- **One translation unit.** `tools/gen_kernels_src.py` concatenates every `src/gpu/kernels/*.metal` file, with local `#include`s expanded once, into a single source. The offline metallib and the runtime-compile fallback both compile that same text. Consequences:
  - Two kernels may not declare the same function-constant index, and helper names must be unique across files. Files give their helpers file-specific prefixes.
  - **No file-scope `#define`s** in `src/gpu/kernels/`. A macro would leak into every file concatenated after it. Use `constant constexpr` values; the include guards of the shared headers in that directory are its only `#define`s.
- **Fast math.** The runtime compile sets `MTLMathModeFast`; the offline `metal` compile uses the compiler default, which is also fast math. Kernels therefore:
  - never rely on infinities: max and sum-exp reductions start from `-1.0e30f`, which is safe because attention logits are bounded by the clip (`docs/inkling2.md` §3.3 notes);
  - call `precise::exp`, `precise::tanh`, `precise::divide`, `precise::sqrt`, `precise::rsqrt` and `precise::log` wherever the result feeds a bf16 rounding point or a comparison;
  - pin evaluation order where reassociation would change a rounding, as `embed_gather` does with an `fma(ws, factor, -0.0f)`.
- **Mutation constants.** Every kernel except `argmax` has a `*_MUTATE` function constant (or shares its block's, such as `NN_FC_Q_MUTATE`, `NN_FC_PF_MUTATE` and `NN_FC_ROWS_MUTATE`, which `argmax_rows` reads too) that plants a known bug: a swapped nibble order, a wrong window, a dropped sink. Tests run with `--mutate` must fail (`docs/testing.md`).

Naming: a `_T` suffix marks the T-token (prefill) form of a decode kernel or decode MoE stage; prefill kernels with no decode counterpart have plain names (`src/gpu/abi.h`).

### 1.3 Shared headers

| File | Contents |
|---|---|
| `src/gpu/kernels/common.h` | `bf16_round`, 8-wide bf16 unpack |
| `src/gpu/kernels/gemv.h` | bf16 row-dot core shared by `gemv_bf16` and `gemv_seg_bf16` |
| `src/gpu/kernels/quant.h` | e4m3, ue8m0 and e2m1 decoders (f32 and half), the e2m1 table, the embedding element decode and the quantized row-dot core `q_rows_dot` |
| `src/gpu/kernels/sconv.h` | the static (P7) and dynamic (P8) short convs |
| `src/gpu/kernels/attn.h` | attention helpers shared by decode, fused and prefill attention: clip (P3), tau (P5), first key, cache row, gated output, the finite softmax seed |
| `src/gpu/kernels/attn_res.h` | the shared AttnRes body (P6) |
| `src/gpu/kernels/moe.h` | top-k selection shared by `router` and `route_T`, the routing denominator, the softcapped SwiGLU activation |
| `src/gpu/kernels/msg.h` | the RMS helper of the message gates |
| `src/gpu/kernels/gemm.h` | the tiled simdgroup-matrix core of the prefill matmuls |
| `src/gpu/kernels/prefill.h` | the prefill mutation switch |
| `src/gpu/kernels/attn_fused.h` | `attn_fused`'s attention phases after q, r and the new K and V rows, shared with `attn_rows` |
| `src/gpu/kernels/mmr.h` | the simdgroup-matrix core of the multi-row matmuls |
| `src/gpu/kernels/rows.h` | the multi-row function constants and per-row conv history helpers |
| `src/gpu/kv_layout.h` | KV cache layout and attention split sizes (host side, shared with tests) |

## 2. Catalogue

"Decode graph" marks kernels that `nn_pipes_init` in `src/model/graph.m` builds for the per-token graph. Prefill kernels run a chunk of `T` tokens per launch; `src/model/prefill.m` drives them (`docs/architecture.md` §4). The test for each kernel is listed in `tests/kernels.txt`.

### 2.1 Dense matmuls

| Kernel | File | Decode graph | Computes |
|---|---|---|---|
| `gemv_bf16` | `gemv_bf16.metal` | yes | `y = W x`, W bf16 `[N, K]` |
| `gemv_nvfp4`, `gemv_mxfp8` | `gemv_q.metal` | yes | `y = W x`, W NVFP4 or MXFP8 |
| `gemv_seg_bf16`, `gemv_seg_nvfp4` | `gemv_seg.metal` | yes | up to 5 GEMVs with the same K and format in one launch |
| `gemm_bf16`, `gemm_nvfp4`, `gemm_mxfp8` | `gemm.metal` | no (prefill) | the GEMV of the same format over `T` tokens; grid z batches up to 4 equal-shape problems |

Numerics: `y = epilogue(dot)`, where the epilogue is, in order, times the NVFP4 factor, `bf16_round` (function constant `*_ROUND`), and `softcap * tanh(y / softcap)` (`*_SOFTCAP`). The unembedding uses round then softcap: the reference's logits are a bf16 matmul output softcapped in f32 (`docs/inkling2.md` §3.5).

Design:
- `gemv_bf16` splits K over 4 simdgroups per row group. That shortens each simdgroup's chain of dependent loads, which bounds latency for the small matrices.
- `gemv_q` gives a row 8 lanes and each lane 4 rows, so one load of `x` serves 4 rows.
- `gemv_seg_*` exists because at batch 1 the per-visit projections (`uq_fused`, `wk`, `wv` and on global layers the two `weight_proj`) are each too small to fill the GPU. One launch over all of them does. Each segment keeps the per-row summation order (lanes per row, split of K) of the single-matrix kernel, so its output is bit-identical to running that kernel on it alone; the tile shape may differ. With `NN_FC_SEG_SCONV`, a one-segment launch also applies the attention short conv and the residual add (`r = [h +] SConv(a)`, unrounded) as an epilogue, which is how the output projection `wo` runs.
- `gemm_*` stage X (bf16 values) and decoded W as bfloat in threadgroup memory and multiply on simdgroup matrices. Products are exact and sums f32, so a GEMM row equals the GEMV's result up to summation order. `half` would not work as the MMA operand: small bf16 activations and MXFP8 weights fall into its subnormal range (`src/gpu/kernels/gemm.h`). It does serve to form an NVFP4 weight before the bfloat conversion (section 1.1).
- **Split K.** A launch with too few tiles to fill the GPU (the router, `wk` and `wv`, the message-gate down projections; `ksplit` in `src/model/prefill.m`) splits K over up to 8 threadgroups per tile. Each writes its partial tile in f32; the last of a tile's threadgroups, found with a device-scope counter as in the router, adds the partials in split order and applies the epilogue. The order is fixed, so results are deterministic; they differ from the unsplit GEMM only in f32 summation order.

### 2.2 Router and MoE (`docs/inkling2.md` §3.4)

| Kernel | File | Decode graph | Computes |
|---|---|---|---|
| `router` | `router.metal` | yes | M1-M3: `z = W y` (bf16 W, f32 z), `s = sigmoid(z)`, top-8 of `s + bias`, `w = 8 s / (sum s + 1e-20)` |
| `moe_w13_act` | `moe.metal` | yes | for each of the 8 experts: `g = bf16(W13[2i] . y)`, `u = bf16(W13[2i+1] . y)`, `act = bf16(softcap(g, 4) sigmoid(g) softcap(u, 25))` |
| `moe_w2_acc` | `moe.metal` | yes | `out = bf16(sum_j w_j bf16(W2_j . act_j))`; with `NN_FC_MOE_SCONV` also the MLP short conv and `h = bf16(r + SConv(out))` |
| `route_T` | `moe_prefill.metal` | no (prefill) | the router's selection for each of T tokens, from logits a GEMM computed |
| `moe_group` | `moe_prefill.metal` | no (prefill) | per expert, the list of (token, slot) entries routed to it, in token order, cut into tiles; writes indirect dispatch sizes |
| `moe_w13_T`, `moe_w2_T` | `moe_prefill.metal` | no (prefill) | the two expert matmuls over each expert's tile of tokens |
| `moe_sum` | `moe_prefill.metal` | no (prefill) | `out[t] = bf16(sum_j w[t, j] dout[t, j])` per token |

Design:
- **Routing stays on the GPU.** The router writes ids, weights and logits into an `nn_route` struct; the expert kernels read the ids from it. One launch per visit: every threadgroup computes some expert logits, and the threadgroup that finishes last (found with a device-scope counter) sees all of them and selects.
- **Ascending expert order.** The router emits the 8 selected ids in ascending order, ties going to the lower id. `moe_w2_acc` and `moe_sum` sum the weighted expert outputs in that slot order. The f32 sum is order-dependent at the bf16 level, and HF's `eager` path sums in ascending expert id (`docs/inkling2.md` §3.4); the default `grouped_mm` path does not, and differs by up to 0.07 in decode logits.
- **The bias only selects.** Top-k uses `s + bias`; the weights use the unbiased `s` (ambiguity 21).
- Expert weights are read as four part arrays. A kernel launch binds the codes and scales of the matrix it reads as separate `(buffer, byte offset)` pairs, and part `p` of expert `e` is at `binding_p + e * stride_p`; the `.nnq` loader passes the block stride for all four and each part's in-block offset (`docs/nnq-format.md` §4.3). `w13` keeps the checkpoint's gate/up row interleave, so one lane holds a gate row and its matching up row.
- **Tiles.** Each lane holds 2 rows: NVFP4 decode costs about as much ALU time as its bytes take to arrive from memory, and few live registers per lane leave room for the simdgroups that overlap the two. `moe_w13_act` gives a row 8 lanes and covers 32 rows per threadgroup. `moe_w2_acc` runs 8 simdgroups, one per route slot, over 8 output rows, so its narrow output (`D` rows) still spreads over 288 threadgroups at real dims. Its rows load with 8 lanes but sum as with 4 (`q_rows_dot` with `P = 2`: lane `s + 4` decodes every other chunk of lane `s` and hands it over), so its output is bit-identical to the 4-lane kernel the decode fixtures were checked against.
- The NVFP4 factor of each expert comes from the layer's `[2, E]` factor tensor: row 0 for `w13`, row 1 for `w2`.

### 2.3 Attention, decode (`docs/inkling2.md` §3.3)

| Kernel | File | Decode graph | Computes |
|---|---|---|---|
| `qr_post` | `qkv_post.metal` | yes, long context | A1, A5: per head, `q = bf16(clip(q * qscale))`, `r = bf16(clip(r * rscale))`, on global visits times `tau(t)` and rounded again; the bias table `lrel[h, x] = bf16(r_h . proj[:, x])` |
| `kv_post` | `qkv_post.metal` | yes, long context | A2-A4: the static (local) or dynamic (global) short conv on the raw k and v, `k = bf16(clip(k))`, `v = bf16(rms(v))`, written to the visit's cache row; shifts the conv states |
| `attn_dec_qk` | `attn_dec.metal` | yes, long context | logits `l = bf16(bf16(bf16(q . k) * scale) + bias)` for a chunk of keys, plus the chunk's (max, sum exp) |
| `attn_dec_pv` | `attn_dec.metal` | yes, long context | merges all chunk stats and the sink into the global max and denominator, then `p = bf16(exp(l - M) / Z)` and the chunk's partial `sum p v` |
| `attn_dec_out` | `attn_dec.metal` | yes, long context | sums the partials: `out = bf16(bf16(o) * sigmoid(gate))`, the `wo` input |
| `attn_fused` | `attn_fused.metal` | yes, up to 1024 keys | all five of the above in one launch, one threadgroup per KV head |
| `attn_coop_qk` | `attn_coop.metal` | with `ATTN_COOP`, local visits of 512+ keys | `attn_fused`'s q and bias preparation, KV append (last slice) and logits for one slice of the window, plus the slice's (max, sum exp) |
| `attn_coop_pv` | `attn_coop.metal` | with `ATTN_COOP`, local visits of 512+ keys | merges the slices' stats, `p = bf16(exp(l - M) / Z)` and the slice's partial `sum p v`; the last threadgroup of a head sums the partials and applies the gate |

Design:
- **Two passes, because probabilities are rounded after normalization.** The reference computes the softmax (with the sink) in f32 and casts the normalized probabilities to bf16 before multiplying by V (`docs/inkling2.md` §6). That rounding needs the final max and denominator before any `p` exists, so an online (single-pass, rescaling) softmax cannot reproduce it. `attn_dec_qk` writes the bf16 logits and per-chunk stats; `attn_dec_pv` first merges every chunk's stats, so its probabilities are final and the partial sums need no rescaling.
- **Split over keys.** The keys of a long context are split into up to 128 chunks of at least 64 keys (`nn_attn_split` in `src/gpu/kv_layout.h`), so long contexts still fill the GPU. Each threadgroup reads a key row once for its 3 query heads (GQA, `NN_ATTN_GROUP`).
- **`attn_fused` at short context.** With 1024 or fewer keys, which covers every local visit and global visits up to position 1023, the five launches are each only a few threadgroups deep, so their cost is launch latency. `attn_fused` does the whole visit per KV head: appends its head's K and V row, then attends with all logits in threadgroup memory. It keeps the same two-pass rounding. The newest key is read from the threadgroup's own copy, so the cache write needs no device-memory barrier. Beyond 1024 keys the graph uses the split path.
- **Head dim and relative rank are compile-time.** The decode attention kernels take `d` and `R` as function constants (`NN_FC_HEAD_D`, `NN_FC_REL_R`), so the loops over a cache row's lanes and over the relative bias unroll; with `R` at run time the bias was a chain of dependent `proj` loads per key. `attn_fused` runs about a quarter faster at every key count.
- **The sink is an extra logit with a zero value vector.** It joins the max and the denominator and is dropped from the weighted sum.
- **The relative bias is tabulated once per head** by `qr_post` (`X * R` MACs) rather than per key and head. `attn_fused` computes it per key instead, and `lrel_T` tabulates it per token of a prefill chunk; both give the same bf16 values.
- **KV layout.** Each visit has a K half and a V half, bf16 `[G][rows][d]`. Local visits are rings of `min(W, ctx)` rows (`s mod W`, `nn_kv_rows` in `src/gpu/kv_layout.h`), global visits linear (`docs/architecture.md` §3).

### 2.4 Attention, prefill

| Kernel | File | Computes |
|---|---|---|
| `qr_post_T` | `attn_prefill.metal` | `qr_post` per token, without the bias table, with `tau(t0 + t)` |
| `lrel_T` | `attn_prefill.metal` | `qr_post`'s bias table for each token of the chunk, bf16 `[T][H][X]`, distances below `min(X, t0 + T)` |
| `kv_post_T` | `attn_prefill.metal` | `kv_post` over a chunk, writing to a chunk buffer; the conv state seeds the first three tokens and ends holding the last three inputs |
| `attn_prefill` | `attn_prefill.metal` | causal, windowed attention for T queries; keys before the chunk from the cache, the rest from the chunk buffer |
| `kv_commit` | `attn_prefill.metal` | copies the chunk's rows into the visit's cache (a local ring keeps only the last W) |

Design: the chunk's own K and V go to a separate buffer first, because a local ring of W rows cannot take T new rows while the chunk's earlier queries still need the rows they would replace. `attn_prefill` runs `S = Q K^T` and `O += P V` on simdgroup matrices with bf16 inputs (exact products, f32 sums). It keeps the post-normalization rounding with two passes over the keys: pass 1 computes each row's final max and denominator on the rounded logits, pass 2 recomputes the logits and accumulates `bf16(exp(l - M) / Z) V`. Each logit's relative bias is one bf16 load from `lrel_T`'s table: computing `r_h . proj[:, t - s]` per key in both passes took about 16% of `attn_prefill`'s time on a full local window. The table (25 MB at 512 tokens) shares the prefill scratch of the message gates' norm, which is dead during attention. On local visits (`NN_FC_APF_STORE`) pass 1 also stores each lane's rounded logits, at most 1,056 keys per query, and pass 2 reads them back instead of staging K and recomputing them; global visits would need the logits of every key, 252 MB per visit at 10k positions, and recompute.

### 2.5 Short convolutions and AttnRes

| Kernel | File | Decode graph | Computes |
|---|---|---|---|
| `sconv_res` | `sconv.metal` | no (runs as an epilogue) | P7: `x1 = bf16((sum_j w[c, j] x[t-3+j] + x_t) / sqrt(5))`, shifts the state; `out = [base +] x1`, rounded when asked (`r` unrounded, `h_out` rounded) |
| `sconv_res_T` | `prefill_misc.metal` | no (prefill) | `sconv_res` over T tokens |
| `attn_res` | `attn_res.metal` | yes | P6: `out_j = sum_i softmax_i(Q_j . rms(s_i) / sqrt(D)) rms(s_i)` over up to 5 sources; with `NN_FC_ATTN_RES_NORM`, also `bf16(gamma_j * rms(out_j))` |
| `attn_res_T` | `prefill_misc.metal` | no (prefill) | `attn_res` for each of T tokens |

Numerics: AttnRes is all f32, and the normalized sources are not rounded before the dot product (`docs/inkling2.md` §6). It uses eps 1e-6, the class default, not `rms_norm_eps` (ambiguity 25; equal for this checkpoint). The norm variant uses `rmsnorm_w`'s threadgroup size and summation order, so it is bit-identical to running the two kernels in sequence. `Q . rms(s_i)` is computed as `(Q . s_i) * inv_rms_i`, so one pass over the sources gives both norms and logits.

The static conv's tap 3 multiplies the current token; the dynamic conv (inside `kv_post`) has the opposite orientation, `static_w[0]` for the current token, and divides by 3 instead of `sqrt(5)` (ambiguities 7 and 8).

The decode graph does not dispatch `sconv_res`: the attention-side conv runs as the `gemv_seg` epilogue and the MLP-side conv as the `moe_w2_acc` epilogue. `sconv_res` is the implementation those epilogues are tested against.

### 2.6 Loop message gates (`docs/inkling2.md` P9)

| Kernel | File | Decode graph | Computes |
|---|---|---|---|
| `msg_gate_down` | `msg_gate.metal` | yes (bf16 controllers) | `z = f32(bf16(Down . bf16([rms(x); rms(m)])))`, Down bf16 `[64, 4608]` |
| `msg_gate_out` | `msg_gate.metal` | yes (bf16 controllers) | `out = (1 - tanh(F z)) x + tanh(Gn z) m`, f32 |
| `msg_gate_down_q`, `msg_gate_out_q` | `msg_gate_q.metal` | yes (q4 controllers) | the same with NVFP4 `Down`, `F`, `Gn`, each with its own factor |
| `msg_norm` | `prefill_misc.metal` | no (prefill) | the norm-and-round input over T tokens; the down projection runs as a batched GEMM |
| `msg_gate_out_T`, `msg_gate_out_q_T` | `prefill_misc.metal` | no (prefill) | `msg_gate_out` over T tokens: the F and Gn projections as one GEMM with their rows interleaved, the mix as its epilogue |

One launch handles up to 4 gates (q, k, v, or mlp) of a layer: gate `g` is threadgroup row `g`, and its matrices sit at a fixed byte stride from gate 0's. `src/model/weights.m` checks at load that the converter laid the controllers out that way. Every threadgroup of `msg_gate_down` recomputes both RMS norms (cached reads of `2 D` values) so the 64 rows of `Down` can spread over several threadgroups. A threadgroup takes `NN_MSG_DOWN_ROWS_PER_TG` rows and splits K over its simdgroups, whose partial sums meet in threadgroup memory: `Down` is read once per visit, so what sets the launch's time is the length of each lane's chain of dependent loads, and one simdgroup per row over all of K made that chain long.

### 2.7 Norms, embedding, argmax

| Kernel | File | Decode graph | Computes |
|---|---|---|---|
| `rmsnorm_w` | `rmsnorm_w.metal` | yes | P2: `bf16(gamma * x / sqrt(mean(x^2) + eps))` for n vectors |
| `embed_gather` | `embed.metal` | yes | T1: one embedding row as f32; bf16 widened exactly, or NVFP4 `e2m1 * scale * factor` with one rounding. With `NN_FC_EMBED_ID` the row id is read from a buffer, so a token picked on the GPU can feed the next step |
| `embed_gather_T` | `prefill_misc.metal` | no (prefill) | `embed_gather` for T ids |
| `argmax` | `argmax.metal` | yes | index of the largest logit, ties to the lower index, written into a ring slot |

`e2m1 * e4m3` is exact in f32, so the NVFP4 embedding rounds once, when the factor is applied; the `fma` keeps fast math from reassociating that into `scale * factor` first.

`argmax` splits the logits into `NN_ARGMAX_TGS` contiguous slices, one threadgroup each; the threadgroup that finishes last, found with a device-scope counter as in the router, reduces the slices' results. A single threadgroup reading the whole vocabulary took longer than that handoff. The result does not depend on the reduction order: (larger value, then lower index) is a total order.

### 2.8 Experimental unembedding proxy

These kernels run only for a greedy single-row decode pick with `NOMNOM_EXP_UNEMBED_PROXY` and a model file containing `unembed.proxy_u2h` (`docs/nnq-format.md` §5.1). Full-logit paths use `gemv_nvfp4` and `argmax` instead.

| Kernel | File | Decode graph | Computes |
|---|---|---|---|
| `unembed_proxy_x` | `unembed_proxy.metal` | experimental | the final normed f32 state converted exactly to half |
| `unembed_proxy` | `unembed_proxy.metal` | experimental | proxy logits `U x`, `U` u2h; 2-bit products and 16-element block sums in half, scaled chunk sums in f32 |
| `unembed_topk` | `unembed_proxy.metal` | experimental | the best K proxy logits of one vocabulary slice, ties to the lower id |
| `unembed_topk_merge` | `unembed_proxy.metal` | experimental | pairwise merges of the sorted slice lists into the final K candidate ids |
| `unembed_rerank` | `unembed_proxy.metal` | experimental | exact NVFP4 logits of the K candidates, softcap, the argmax of the K candidates, and a snapshot of the exact f32 state |

`unembed_rerank` uses the same `q_rows_dot` instantiation as `gemv_nvfp4`, applies the factor, bf16 rounding and softcap in the same order, and uses the same lowest-id tie rule, so a candidate's exact logit is bit-identical to that row of the full unembedding. The proxy decides only which rows are candidates.

### 2.9 Multi-row decode (`docs/multirow.md`)

One step over R <= 16 rows, each a token of a context at its next position. The step also runs `embed_gather_T`, `rmsnorm_w`, `attn_res_T` (with `NN_FC_ATTN_RES_NORM`, the fused norm of `attn_res`), `msg_gate_down_q` and `msg_gate_out_q` (with `NN_FC_MSG_ROWS`, one row per grid z), `route_T`, and the decode split attention for global-visit rows past 1024 keys.

| Kernel | File | Computes |
|---|---|---|
| `rows_pack` | `gemv_rows.metal` | `[R, K]` f32 operands as bf16 row pairs, `gemv_rows`' input |
| `gemv_rows` | `gemv_rows.metal` | up to 5 NVFP4, MXFP8 or BF16 GEMVs of one K over R rows on simdgroup matrices; the attention conv epilogue per run, or the softcap |
| `msg_gate_down_rows`, `msg_gate_out_rows` | `msg_gate_rows.metal` | the BF16 message gates over R rows, each weight loaded once for all rows; not selected by `nn_rows_encode` |
| `router_rows` | `moe_rows.metal` | the router's logits for every row from one pass over W, in the router's order |
| `moe_group_rows` | `moe_rows.metal` | each selected expert's (row, slot) entries in row order, one tile per expert in the size class of its entry count, the classes' indirect grids |
| `moe_w13_rows`, `moe_w2_rows` | `moe_rows.metal` | the expert matmuls of one size class: the decode kernels' lanes per entry up to 4 entries, simdgroup matrices beyond |
| `moe_sum_rows` | `moe_rows.metal` | the weighted expert sum in slot order, the MLP conv per run, `h = bf16(r + SConv(m))` |
| `kv_rows` | `attn_rows.metal` | `attn_fused`'s K and V rows for each run's rows in order, into the cache (global) or staging rows (local) |
| `attn_rows` | `attn_rows.metal` | `attn_fused`'s attention for one row against its context's cache and its run's staged rows |
| `kv_commit_rows` | `attn_rows.metal` | the staged rows into each context's ring |
| `argmax_rows` | `argmax.metal` | `argmax` for each row's logits, one grid row per row; the greedy picks of `nn_step_batch` |

Design:
- **Per-row state through GPU addresses.** Each context keeps its own KV and conv buffers. The rows reach them through an `nn_row` table of `gpuAddress` values bound with `setBytes`; the encoder declares the buffers with `useResource`.
- **Runs.** A context's rows are consecutive. A thread that owns a conv channel walks a run's rows in order, so the history passes from row to row in registers and the state is read once and written once.
- **Staged local rows.** A local ring cannot take a run's rows before attention (the later rows would overwrite keys the earlier ones read), so `kv_rows` stages them and `kv_commit_rows` writes them back after `attn_rows`.
- **Matmuls on simdgroup matrices.** At R rows the decode GEMV form costs about 0.6 of a decode step's weight-streaming time per row, growing linearly in R. `gemv_rows` and large expert tiles run 8 x 8 bfloat MMAs whose weight fragment each lane decodes straight into registers, K permuted within 128-element blocks so a lane's weights are one load. Their cost is that of 8 (or 16) rows whatever R is. Small expert tiles keep the decode lanes, where the cost grows with the entries but starts at decode's efficiency.
- **Inputs as bf16 row pairs.** A lane's x fragment holds the same elements of two inputs. Read from f32 rows it took twice the loads and registers of the weights it multiplies and two conversions per MMA, which cost more than the NVFP4 decode. `gemv_rows` reads `rows_pack`'s bf16 pairs, one 4-byte word per element pair, and large expert tiles of `moe_w13_rows` write their activations in that layout for `moe_w2_rows`.
- **Numerics.** Attention, AttnRes, message gates, the router and small expert tiles keep the decode kernels' summation orders; the simdgroup-matrix sums differ from decode in f32 order only.

## 3. Adding or changing a kernel

1. Write the contract in `src/gpu/abi.h`: argument struct with `NN_ABI_SIZE`, buffer enum, grid, limits, rounding points with their `docs/inkling2.md` citations, and function constants in the right index range, including a `*_MUTATE` constant.
2. Write a scalar reference in `tests/ref/` that accumulates in f64 and rounds where the spec rounds.
3. Write the test in `tests/gpu/`: random inputs at real and edge dimensions, comparison against the reference with a bf16-step tolerance, sentinels around outputs, and a `--mutate` mode in which the test must fail.
4. Add a row to `tests/kernels.txt` and the test to `tests/mutate.txt`.
5. `make check`.

`docs/testing.md` explains the tolerances and the coverage gate.
