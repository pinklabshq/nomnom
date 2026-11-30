# Multi-row decode

A decode step that runs R rows (2 to 16) through the 48 visits in one command buffer, reading each dense weight once for all rows and each selected expert once for the rows that chose it. A row is a token of a context at that context's next position. Two uses share it:

- **Independent sequences** (a server batch): R contexts, one row each, at unrelated positions.
- **Consecutive tokens of one sequence** (speculative verify): one context, R rows at positions p .. p + R - 1, causal among themselves.

A step may mix the two: each context contributes a run of consecutive rows. The entry point is internal: `nn_exec_step_rows` in `src/model/exec.h`, encoded by `nn_rows_encode` in `src/model/rows.m`. One row runs the decode graph unchanged. The public `nn_step_batch` (`include/nomnom/nomnom.h`) runs the first use, one row per context, and can have `argmax_rows` pick every row's greedy token on the GPU.

## 1. Why: the prefill path at small R

`build/profile <q4> --pos 64 --rows 1,2,4,8,16` runs R tokens of one sequence through the batched prefill path (`nn_pf_encode` plus `nn_pf_encode_rows`, every row's logits) against one decode step at the same position. GPU time as shipped, M4 Pro, AC power, 2026-11-24, synthetic token ids:

| R | prefill path ms | R decode steps ms | ratio | tok/s | distinct experts / visit |
|---:|---:|---:|---:|---:|---:|
| 1 | 84.2 | 15.1 | 5.56x | 11.9 | 8.00 |
| 2 | 87.4 | 30.3 | 2.89x | 22.9 | 10.25 |
| 4 | 92.7 | 60.6 | 1.53x | 43.1 | 13.98 |
| 8 | 101.0 | 121.1 | 0.83x | 79.2 | 18.77 |
| 16 | 116.4 | 242.2 | 0.48x | 137.5 | 24.65 |

The prefill kernels are tuned for 512-row chunks. At R = 8 the q/k/v GEMMs take 28.7 ms for 536 MB (19 GB/s, against 201 GB/s for the decode GEMV), `wo` 9.8 ms, the message gates 11.4 ms, the router 5.1 ms, the unembedding 8.5 ms for 259 MB, and the expert tiles stream at 120-130 GB/s. Each GEMM threadgroup stages every 32-wide K step through threadgroup memory between two barriers, which at a few rows leaves it latency-bound. Every weight-reading kernel needs a small-R form.

Distinct experts per visit decide the expert bytes. On the 3,419 generated tokens of the eight engine trajectories of `docs/inkling2-mtp.md` §9 (consecutive: every window of R tokens of one trajectory; independent: R rows drawn from different trajectories at random positions, 3,000 draws):

| R | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| consecutive | 8.00 | 12.46 | 18.95 | 27.78 | 38.71 |
| independent | 8.00 | 14.81 | 26.36 | 43.36 | 61.38 |
| uniform random choice | 8.0 | 15.5 | 29.1 | 51.6 | 82.4 |

## 2. Kernels

| Stage | Kernel | Form |
|---|---|---|
| embedding, norms | `embed_gather_T`, `rmsnorm_w` | unchanged, R rows |
| AttnRes (+ norm) | `attn_res_T` | gains `NN_FC_ATTN_RES_NORM`, the fused norm `attn_res` has |
| message gates | `msg_gate_down_q`, `msg_gate_out_q` | `NN_FC_MSG_ROWS`: one row per grid z |
| q/k/v, `wo`, unembedding | `rows_pack`, `gemv_rows` | the input as bf16 row pairs, then simdgroup matrices; `wo` with the attention conv epilogue per run |
| K, V rows | `kv_rows` | per run, rows in order: conv, clip, RMS |
| attention | `attn_rows` | per (kv head, row): `attn_fused`'s phases (shared code, `attn_fused.h`) |
| ring update | `kv_commit_rows` | staged rows into each context's ring |
| router | `router_rows`, `route_T` | logits for all rows from one pass over W; selection unchanged |
| grouping | `moe_group_rows` | each selected expert's rows, one tile per expert, split into size classes |
| experts | `moe_w13_rows`, `moe_w2_rows` | per class: decode-kernel lanes up to 4 rows a tile, simdgroup matrices beyond |
| weighted sum | `moe_sum_rows` | slot order, MLP conv per run, residual |
| global visits past 1024 keys | `qr_rows`, `attn_dec_*_rows` | the decode split path, batched over rows |

**Dense matmuls (`gemv_rows`, `mmr.h`).** The decode GEMVs give each row 8 lanes that sum 32-element chunks. With R inputs that form costs about 0.6 of a decode step's weight-streaming time per input: every lane reloads each input's x chunk for every pair of weight rows and runs one FMA per weight per input, so its time grows linearly in R (measured: 1.9 ms per input at R = 2, 1.4 at R = 8, for the 536 MB of q/k/v projections that decode reads in 2.4 ms). `gemv_rows` runs the dot on 8 x 8 simdgroup matrices instead. A simdgroup owns 8 weight rows; each lane decodes exactly the two weights it holds in the weight fragment, so the weights are read and decoded once for all inputs, with no threadgroup memory and no barriers. Within a 128-element K block the MMA's K index is permuted so that a lane's 32 weights are one 16-byte load with their two NVFP4 block scales, 32 MXFP8 bytes with one scale, or 64 BF16 bytes in four 16-byte loads. Blocks of 64 and 32 finish a K that is not a multiple of 128. A lane's x fragment is the same 16 elements of two inputs, so `rows_pack` first writes the input as bf16 row pairs (rows 2p and 2p + 1 of element k in one 4-byte word): the fragment is then four 16-byte loads that need no conversion, where the f32 rows took eight loads and two conversions per MMA. That and the half-precision weight scaling (section 3) take the q/k/v projections from 7.0 to 5.3 ms at R = 16 and the unembedding from 3.2 to 2.1 ms (`bench/perf-ledger.md`, 2026-11-24, NVFP4 decode).

**Experts.** `route_T` writes each row's ids; `moe_group_rows` lists every selected expert's (row, slot) entries in row order and puts the expert in a size class by its entry count n: n <= 4, <= 8, <= 16. Each class gets its own indirect grid and its own pipeline; the grids put weight rows on x and tiles on y, as the decode expert grids do. Up to 4 entries the decode expert kernels' lanes run per entry (`q_rows_dot_n` in `quant.h`, decoding half a chunk at a time for registers, as `q_rows_dot` does): its cost grows with n but starts at decode's efficiency. Beyond 4 entries the tile runs on the simdgroup-matrix core, whose cost is that of 8 or 16 entries whatever n is. Each w13 threadgroup reads 32 rows of one expert once for all entries of its tile. A small tile's w2 threadgroup is one simdgroup over 8 rows, decode's row split per expert; large tiles keep 32 rows over four simdgroups. `act` is indexed by list position, so a tile's activations are contiguous: a large tile's `moe_w13_rows` writes them as bf16 row pairs, the layout its `moe_w2_rows` reads as its x fragments.

**Attention.** `kv_rows` computes each row's K and V in one threadgroup per (kv head, k|v, run) walking the run's rows in order: rows up to 1024 keys use `attn_fused`'s reduction, rows past it `kv_post`'s. `attn_rows` prepares q and r per row with that row's tau and runs `attn_fused`'s attention phases, which now live in `attn_fused.h` and serve both kernels. A row whose global visit has more than 1024 keys runs the decode split path in its row of the batched `qr_rows` and `attn_dec_*_rows` grids.

## 3. Numerics

Attention, AttnRes, the message gates, the router logits and selection, and expert tiles of up to 4 rows keep the decode kernels' per-row summation order and give their bits. `gemv_rows` and expert tiles of 5 or more rows sum on simdgroup matrices: BF16 weights are already bfloat and quantized weights decode exactly to bfloat, inputs hold bf16 values, products are exact and sums f32 (as in the prefill GEMMs, `gemm.h`), so a row equals decode up to f32 summation order. An NVFP4 weight is formed in half as `(e2m1 * 2^-14) * e4m3`: the product has at most 6 significant bits on a grid of 2^-24 below 0.17, so it is exact, and the accumulators are scaled back by 2^14 after the K loop; outputs are bit-identical to forming `e2m1 * e4m3` in f32. Rounding points are the decode graph's.

Measured (`tests/gpu/t_exec_tiny.m`, `tests/gpu/t_exec_real.m`):

- Tiny q4 model, against the token-by-token decode logits: R = 2..16 independent contexts over three steps (138 rows), consecutive tokens (R = 2, 4, 7, 16) and mixed runs: worst 24 bf16 steps of the logits against the noise bound of 28 (twice the noise run's worst); no top-1 miss where the fixture's lead is decided. Most rows (152 of 176) come out bit-identical to decode. Batched prefill on the same fixture: 23 steps.
- Real q4 model, 19-token chat fixture: the prompt as steps of 8, 8 and 3 consecutive rows misses no top-1 token (batched prefill misses 2, at leads of 0.15 and 0.61), max |dlogit| 4.1 against decode's 3.6; three contexts at different positions over three steps: no miss, max 2.2; 8 consecutive rows from position 1020, across the 1024 keys after which global visits take the split path, against 8 decode steps from the same state: same top-1 at every row, max |dlogit| 0.27.

Bit-identity with decode is possible: the first version of this step kept every decode summation order and matched decode bit for bit at every R on the tiny model. It ran at 96-101 tok/s at R = 8-16 (84 and 158 ms per step), because the decode GEMV form's per-input cost (above) made the dense and expert matmuls 3-5 times slower than the simdgroup-matrix form.

## 4. Data layout

One scratch buffer, owned by the model and sized for 16 rows (about 23 MB, mostly logits), holds the step's activations, token-major within each slot (`nn_rows_layout` in `src/model/rows.h`):

| Slot | Shape | Contents |
|---|---|---|
| `S` | f32 [5][R][D] | the block list B ++ [h] per row: source i of row r at `S + (i R + r) D` |
| `msgs` | f32 [48][R][D] | the loop messages of the current pass |
| `xa`, `xg`, `u` | f32 [3][R][D] | AttnRes outputs, gated inputs, normed projection inputs |
| `up`, `op`, `yfp` | bf16 pairs [3][R/2][D], [R/2][H d], [R/2][D] | `rows_pack`'s copies of `u`, `o` and `yf` for `gemv_rows` |
| `qg`, `k0`, `v0`, `dk`, `dv` | f32 [R][n] | projection outputs |
| `kst` | bf16 [2][R][G][d] | the step's new K and V rows of a local visit |
| `o` | f32 [R][H d] | attention output |
| `x2`, `x2g`, `y` | f32 [R][D] | MLP side |
| `z` | f32 [R][4][rank] | message-gate down projections |
| `zr`, `rids`, `rw` | [R][E], [R][k], [R][k] | router logits, ids, weights |
| `hdr`, `list`, `tiles` | | the grouping: indirect grids per class, entry lists, tiles per class |
| `act`, `dout` | [R k][I], f32 [R k][D] | expert activations by list position (f32, or bf16 row pairs in large tiles); down outputs per (row, slot) |
| `yf`, `logits` | f32 [R][D], [R][Vu] | final norm, logits |
| `pick`, `amax` | int32 [R], [16] slices | each row's argmax (`argmax_rows`) and its slices; `amax` sits first, at the same offset for every R, because its counters must stay zero between steps |

## 5. Per-sequence state

Each row reads and writes its own context's KV cache and conv states, which live in separate `MTLBuffer`s per context. A step passes a row table (`nn_row` in `src/gpu/abi.h`, through `setBytes`): the context's KV and conv buffers as GPU addresses (`MTLBuffer.gpuAddress`, Metal 3 pointers in a buffer), the row's position, and the index of the first row of its run. Every context of a model has the same capacity, so the per-visit offsets (`kv_off[v]`, `conv_off[v][s]`) are launch arguments. The encoder declares each context's two buffers with `useResource:usage:`.

Rows of one context form a run, consecutive in the row list and in position:

- **Conv states.** Row i's history `x_{t-3..t-1}` is the inputs of rows i-3 .. i-1 of its run where they exist, the context's state before the step otherwise. One thread owns a channel for every row of a run, so it reads the old state first and writes the run's last three inputs at the end. The attention conv runs in `gemv_rows`'s epilogue, after the simdgroup stages its 8 x R block in threadgroup memory; the MLP conv in `moe_sum_rows`; the k and v convs in `kv_rows`.
- **KV, global visits.** The cache is linear: `kv_rows` writes each row's K and V at its position. With `KV_FP8` those rows hold one e4m3 byte per element, with decode's rounding and dequantization; local rings and the staging rows stay bf16. A row reads keys up to its own position, which the later rows of its run do not touch.
- **KV, local visits.** A ring of W rows cannot take a run's rows before attention: position p + i overwrites p + i - W, which row 0 still reads (`docs/inkling2-mtp.md` §6.1). `kv_rows` writes them to `kst`; `attn_rows` reads keys at positions from the run's first on from there and older keys from the ring; `kv_commit_rows` then copies them into the ring, only the last W when a run is longer than the ring.
- **Long global attention.** `kv_rows` writes every global row straight into the linear cache. A global-visit row with more than 1024 keys then runs `qr_rows`, `attn_dec_qk_rows`, `_pv_rows` and `_out_rows` in grid z, with per-row q, lrel, logits, stats and partial slices in the step scratch. Each row keeps the decode kernels' position, split and reduction order; x threadgroups past its split count return.

After the step each context's position has advanced by its rows, and its last row's logits are in its arena logits slot, where a decode step leaves them.

## 6. One visit

```
attn_res_T (+norm) | attn_res_T, msg gates (rows), rmsnorm_w        -> u
gemv_rows  uq, wk, wv (+ k_dyn, v_dyn)                              -> qg, k0, v0 (dk, dv)
kv_rows                                                            -> K, V rows (staged or cached), conv states
attn_rows (keys <= 1024) | qr_rows, attn_dec_*_rows (rows)       -> o
kv_commit_rows (local visits)
gemv_rows  wo + attention conv epilogue                            -> r in S[nb]
attn_res_T (+norm) | attn_res_T, msg gate (rows), rmsnorm_w        -> y
router_rows, route_T                                               -> ids, weights per row
moe_group_rows                                                     -> tiles per size class
moe_w13_rows, moe_w2_rows per class (indirect grids)               -> act, dout
moe_sum_rows + MLP conv                                            -> h in S[nb]
```

At the end: `attn_res_T` with the final norm, `gemv_rows` for the unembedding with the softcap. About 20 launches per visit, against 9-13 for decode.

## 7. Cost

Bytes per step, q4 model (NVFP4 unembedding): 1,071 MB of dense weights (everything but the experts, as the decode profile counts them) plus 215 MB per distinct expert per visit (48 visits x 4.48 MB). Floor at 260 GB/s, with the distinct-expert counts of section 1:

| R | consecutive MB | floor ms | floor tok/s | independent MB | floor ms | floor tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,791 | 10.7 | 93 | 2,791 | 10.7 | 93 |
| 2 | 3,750 | 14.4 | 139 | 4,255 | 16.4 | 122 |
| 4 | 5,145 | 19.8 | 202 | 6,738 | 25.9 | 154 |
| 8 | 7,044 | 27.1 | 295 | 10,393 | 40.0 | 200 |
| 16 | 9,394 | 36.1 | 443 | 14,268 | 54.9 | 291 |

Arithmetic sets a second floor. Decoding an NVFP4 weight takes about 5 ALU operations, and each row adds at least one FMA per weight it uses (8 per block of 8 rows on simdgroup matrices); the M4 Pro runs about 2.7 T of either per second. At R = 16 that is about 30 ms of FMAs plus 25-30 ms of decoding, close to the bytes. Measured results are in `bench/perf-ledger.md` (2026-11-24, multi-row decode).

## 8. Limits

- q4 files only (NVFP4 dense weights and message gates; NVFP4 or MXFP8 experts and unembedding): BF16 is only a `gemv_rows` weight format here. `nn_exec_step_rows` is unchanged and refuses native files with `NN_E_UNSUPPORTED`.
- Every context of a step belongs to the model and has room for its rows; a context's rows are consecutive in the row list. All contexts of a model share one capacity.
- On the GPU, only the greedy pick per row (`argmax_rows`); sampling reads the logits on the CPU. Rollback covers the consecutive runs of the latest step made with `nn_exec_step_rows_capture` (section 9); plain `nn_exec_step_rows` steps capture nothing.

## 9. Rollback

`nn_exec_ctx_rollback(c, pos)` undoes the rejected tail of one consecutive run. After a captured step runs rows `p .. p + k - 1` of `c`, any `pos = p + j` with `0 <= j <= k` is valid. With speculation on, a captured step may hold several independent runs; each keeps its own pre-step conv state and logits snapshot. Rolling back to `j` restores the position and current logits slot, the conv input histories, and the local KV ring rows the rejected rows overwrote. The accepted rows' conv inputs and KV rows are the values the original k-row step computed. Global KV is not physically truncated; the position bounds attention to rows before `pos`.

This is not unconditionally the state of an independent j-row step. Expert matmuls choose a reduction by each expert's entry count (up to 4, 5-8, and 9 or more entries), so rows after `j` can change the bits of earlier rows. Rollback is bit-identical to an independent j-row step only when removing rows `j .. k - 1` crosses none of those class boundaries at any visit.

Capture is opt-in through `nn_exec_step_rows_capture`. The step keeps what rollback needs in one model buffer: a GPU blit at the head of the command buffer copies each captured run's whole conv-state buffer (3,833,856 bytes on Inkling-2-Mini) and current logits slot (800,232 bytes); `kv_rows`, `gemv_rows`'s attention-conv epilogue and `moe_sum_rows` write each row's bf16 conv inputs; and before `kv_commit_rows` the `kv_ring_rows` kernel copies the captured runs' overwritten ring rows. Rollback copies the overwritten rows of positions `p + j .. p + k - 1` back with `kv_ring_rows`, then rebuilds each conv history on the CPU. For `j >= 3` the history is the captured inputs of rows `j - 3 .. j - 1` directly; only `j < 3` replays captured inputs over the pre-step conv state.

For the local ring this saves the overwritten rows instead of deferring the commit. A deferred commit would be smaller on a rejection, but the step returns a committed context and the row staging scratch is reused by the next step; deferring it would need a separate accept/finalize call or another copy of the staged rows. The snapshot keeps the step's contract unchanged.

On Inkling-2-Mini the capture writes 638,976 bytes of conv inputs per step row and 163,840 bytes of ring rows per captured-run row, in addition to each run's 4,634,088-byte conv/logits snapshot. A pure k-row run therefore copies or writes 4,634,088 + 802,816 k bytes (about 11.06 MB at k = 8 and 17.48 MB at k = 16) and adds 40 `kv_ring_rows` launches, one per local visit. The fixed capture buffer holds the row data plus one run snapshot, or up to eight when NOMNOM_EXP_SPEC is on (about 18 MB versus 50 MB on Inkling-2-Mini), and is reserved in the executor's working-set accounting before its first use. Plain `nn_exec_step_rows` steps add none of these captures or launches. A rollback copies back 163,840 bytes per rejected row in one command buffer of up to 40 launches.

Every captured run of two or more rows can roll back until another multi-row step or any use of its context. Rolling back again to an earlier position of the same run is valid. A run longer than the context's local ring cannot roll back, since two rows of it can overwrite the same ring row.

## 10. Speculative decoding

`NOMNOM_EXP_SPEC=1` uses the consecutive-row form for prompt-lookup speculative decoding (`src/api/nomnom.c`, shared with `nomnom serve`). A suffix automaton of the prompt and emitted tokens finds the longest suffix of the token history that also ends at an earlier position, then drafts what followed the most recent earlier occurrence. There is no fixed n-gram length cap. When that occurrence ends too close to the tail to yield enough drafts, the previous occurrence is used if it leaves more continuation. A step with n drafts runs the rows `[last, d0 .. d(n-1)]` at positions `p .. p + n`. A greedy stream takes every row's pick on the GPU. If the first a drafts match the previous row's pick, the step emits those a drafts plus `pick[a]`, the target model's own next token; with a = 0 that is only `pick[0]`, and with a = n it is every draft plus the bonus token of the last row.

A sampled stream verifies the same rows in order with its ordinary generation state: row i draws `t` once with `nn_gen_pick` from that row's full logits, then `nn_gen_push` commits it to the penalty window, detokenizer and callback before row i + 1 is drawn. The stream accepts draft i exactly when `t == drafts[i]`; it stops at generation end, the first mismatch, or the bonus row after the last draft. This is the exact speculative-sampling rule for a deterministic drafter: the draft distribution is a point mass, so accepting when the ordinary sample equals the draft and emitting that sample otherwise has the same distribution as the residual correction distribution. Because accepted drafts enter the penalty window before the next row is sampled and every emitted token consumes exactly one sampler draw, identical logits and seed give token-for-token plain sampled output, penalties included.

Only emitted tokens enter the suffix automaton's history. Truncation rebuilds the automaton from the remaining prefix, since the online construction cannot delete tokens. The step is rolled back to `p + emitted`, so the terminal emitted token is not committed as an input and the verify-row logits that produced it remain current, in the same position state as after a plain decode step. This also trims the tail when a stop string, the callback or `max_tokens` ends generation inside an accepted run. `KV_FP8` applies in the verify rows as in decode, and TOPK pruning applies as in decode. `SPEC_W` caps the rows, further capped by the context room, `NN_ROWS_MAX` and the rollback limit of section 9. The gate uses the position-2000 step costs of the ledger entry "2026-11-26, multi-row step costs after the expert row kernels" (`bench/perf-ledger.md`): 1.44x decode at 2 rows, 1.69x at 3, 1.89x at 4, 2.39x at 6, 2.70x at 8, 3.88x at 12 and 4.49x at 16. It verifies the number of drafts that maximises expected emitted tokens per interpolated cost, with each draft accepted with the decayed chance p given the drafts before it (expected accepted drafts p (1 - p^n) / (1 - p), which must reach `SPEC_MIN`), and none when no count beats a plain step. p is kept per match-length bucket (each length up to 8, then 9-11, 12-16 and 17 and up, starting from 0.5, 0.5, 0.8 and 0.9). The gate learns only from drafts it verifies, so a declined draft relaxes its bucket toward that prior by one record's decay: without it, one early miss at a long match (a copy that departs from its source for a few tokens) drops the 17+ bucket below the bar and copy-heavy text never speculates again. Each push also refreshes the latest occurrence of up to 8 suffix-link ancestors of the matched state, so a shorter match later drafts from where a longer one last matched.

With `SPEC` on, `nn_generate` and a benchmark's tg generation are a chain of synchronous speculative or fallback steps, not the ordinary pipelined greedy loop. In `nomnom serve`, a scheduler group with any speculative request verifies together, whether its streams are greedy or sampled: each stream contributes its last token plus its drafts, and one captured step verifies every stream before each is emitted, trimmed and rolled back independently. A request without a spec object takes part as a one-row stream with no drafts. How many drafts each stream verifies is decided for the step as a whole (`nn_spec_pick_batch`, `src/sample/spec.c`): over every split of at most `NN_ROWS_MAX` rows in which each stream verifies no drafts or enough to expect `SPEC_MIN` accepted ones, a small dynamic program finds the one with the most expected emitted tokens per interpolated cost of the step's total rows, and none when no split beats the plain step's n / cost(n). With one stream this is the single-stream gate above. The server builds the request's suffix automaton lazily at the first speculative step and logs its verify steps and accepted/drafted tokens in the per-request line.

The greedy speculative output equals plain greedy output wherever every verify row's greedy pick equals token-by-token decode, and the sampled rule is exact wherever every verify row's logits equal token-by-token decode. That equality is not guaranteed: section 3's dense simdgroup matrices sum in another order, and an expert tile's reduction form depends on how many rows selected it (`moe_group_rows` size classes). A near-tie can therefore pick another token even though every accepted token is verified against the multi-row target model. The tiny-model test requires exact end-to-end greedy tokens for `SPEC_W` 2, 3 and 4 at short positions; the local-ring wrap test uses width 4. Its zero-unembedding checkpoint has identical zero logits on every path, so sampled output is required to match exactly there. Widths 5 to 8 remain measurement probes: the test runs `SPEC_W=8` and prints whether its output diverged rather than calling the result lossless.
