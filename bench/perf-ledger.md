# Performance ledger

Baselines and results of the optimization phase, newest last. Each entry states the machine, the power state and the commit, and carries both a speed and a quality number. Protocol: `docs/benchmarking.md` §2 (conditions), §7 (`nomnom ppl`) and §8 (`make profile`). A speed change that moves the quality numbers below is reported together with that move.

## 2026-11-23: baseline

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, macOS 27.2 |
| Power | AC Power, `powermode 2` (high power), no thermal or performance warning (`pmset -g therm`) |
| Commit | `0c49270`, plus the uncommitted measurement tooling; `src/model/graph.o` and `prefill.o` of the library are byte-identical with and without it |
| Model | `~/models/inkling-2-mini-q4.nnq` (q4, 14.93 GB) |
| GPU read bandwidth | 257-263 GB/s (`make probes`, `gpuprobe` grid-strided 1 GiB stream); the floors below use 260 GB/s |
| End to end | `nomnom bench --reps 3`: pp512 545.6 tok/s, tg128 56.80 tok/s, TTFT 938.4 ms |

### Quality

`nomnom ppl <model> <text>` with the defaults (`--ctx 2048 --chunk 512`). Deterministic: a second run gave the same mean NLL to all printed digits.

| Text | Tokens | Predicted | Mean NLL (nats) | Perplexity | Top-1 | Time |
|---|---:|---:|---:|---:|---:|---:|
| `bench/data/origin-of-species.txt` (English) | 33,258 | 33,241 | 1.972492 | 7.1886 | 53.04% | 73.0 s |
| `bench/data/tour-du-monde-fr.txt` (French) | 5,178 | 5,175 | 1.899595 | 6.6832 | 56.60% | 11.5 s* |
| `bench/data/sampler-c.txt` (C) | 7,913 | 7,909 | 0.528622 | 1.6966 | 87.71% | 17.5 s* |

\* Measured on battery power before AC was connected; the NLL and accuracy do not depend on the power state.

Reference agreement, `nomnom ppl <model> --ref-fixtures ~/models/fixtures/q4_chat19` (19-token chat prompt, `tools/ref` logits with the engine's dequantization): top-1 agreement 17/19, mean |Δlogit| 0.3117, max |Δlogit| 5.0869.

### Decode, GPU time per kernel group

`build/profile ~/models/inkling-2-mini-q4.nnq --bw 260`: medians of 32 greedy tokens after 8 warm-up steps, each token timed with one compute encoder per group run. "Floor" is the group's unique bytes read at 260 GB/s; "floor / ms" is the fraction of that bandwidth the group achieves.

Positions 72-135:

| Group | ms/token | % | MB read | GB/s | Floor ms | Floor / ms |
|---|---:|---:|---:|---:|---:|---:|
| moe w13 + act | 4.955 | 27.7 | 1146.6 | 231 | 4.410 | 89% |
| moe w2 + acc | 3.077 | 17.2 | 573.5 | 186 | 2.206 | 72% |
| q/k/v projections (gemv_seg) | 2.709 | 15.1 | 535.7 | 198 | 2.060 | 76% |
| unembed + softcap | 1.886 | 10.5 | 475.3 | 252 | 1.828 | 97% |
| attention (attn_fused) | 1.352 | 7.6 | 22.8 | 17 | 0.088 | 6% |
| wo + conv | 1.218 | 6.8 | 191.3 | 157 | 0.736 | 60% |
| attn_res (+norm) | 1.191 | 6.7 | 4.6 | 4 | 0.018 | 1% |
| message gates | 0.956 | 5.3 | 31.9 | 33 | 0.123 | 13% |
| router | 0.454 | 2.5 | 28.3 | 62 | 0.109 | 24% |
| argmax | 0.059 | 0.3 | 0.8 | 14 | 0.003 | 5% |
| embed + norm | 0.006 | 0.0 | 0.0 | 1 | 0.000 | 0% |
| **Sum of groups** | **17.906** | 100 | 3010.9 | 168 | 11.580 | 65% |

GPU time per token: 17.674 ms as shipped (one encoder), 20.783 ms split into group encoders. CPU encode: 0.118 ms per token.

Positions 2008-2071:

| Group | ms/token | % | MB read | GB/s | Floor ms | Floor / ms |
|---|---:|---:|---:|---:|---:|---:|
| moe w13 + act | 4.943 | 24.6 | 1146.6 | 232 | 4.410 | 89% |
| moe w2 + acc | 3.083 | 15.3 | 573.5 | 186 | 2.206 | 72% |
| attention (attn_fused, the 40 local visits) | 2.772 | 13.8 | 169.5 | 61 | 0.652 | 24% |
| q/k/v projections (gemv_seg) | 2.706 | 13.5 | 535.7 | 198 | 2.060 | 76% |
| unembed + softcap | 1.888 | 9.4 | 475.3 | 252 | 1.828 | 97% |
| attn_res (+norm) | 1.229 | 6.1 | 4.6 | 4 | 0.018 | 1% |
| wo + conv | 1.205 | 6.0 | 191.3 | 159 | 0.736 | 61% |
| message gates | 0.960 | 4.8 | 31.9 | 33 | 0.123 | 13% |
| attention (split-K, the 8 global visits) | 0.751 | 3.7 | 67.3 | 90 | 0.259 | 34% |
| router | 0.456 | 2.3 | 28.3 | 62 | 0.109 | 24% |
| argmax | 0.059 | 0.3 | 0.8 | 13 | 0.003 | 5% |
| embed + norm | 0.006 | 0.0 | 0.0 | 1 | 0.000 | 0% |
| **Sum of groups** | **20.090** | 100 | 3224.9 | 161 | 12.403 | 62% |

GPU time per token: 20.010 ms as shipped, 22.986 ms split. CPU encode: 0.127 ms per token.

### Prefill, one 512-token chunk at position 0

Same run: medians of 8 chunks with the last row's logits. Bytes count every expert once per visit; FLOPs count the matmuls and the attention dot products.

| Group | ms/chunk | % | TFLOP/s |
|---|---:|---:|---:|
| moe w13 + act | 402.160 | 43.0 | 5.19 |
| moe w2 + acc (+ moe_sum, MLP conv) | 200.874 | 21.5 | 5.20 |
| q/k/v projections (GEMM) | 160.851 | 17.2 | 6.06 |
| wo + conv | 59.540 | 6.4 | 5.84 |
| attention (qr/kv post, attn_prefill, kv_commit) | 41.911 | 4.5 | 1.85 |
| message gates | 38.397 | 4.1 | 1.51 |
| attn_res (+norm) | 19.421 | 2.1 | |
| router (GEMM + route_T) | 5.928 | 0.6 | 2.45 |
| moe_group | 4.703 | 0.5 | |
| unembed + softcap (last row) | 1.899 | 0.2 | 0.49 |
| embed + norm | 0.117 | 0.0 | |
| **Sum of groups** | **935.918** | 100 | |

GPU time per chunk: 935.188 ms as shipped (547.5 tok/s), 938.921 ms split. CPU encode: 0.239 ms.

### Reading the baseline

- Decode at short context sits at 17.7 ms of GPU time against an 11.6 ms byte floor. The 6.1 ms gap: about 2.6 ms in groups that read almost nothing (attn_res, message gates, router, argmax: small launches on every visit), 1.3 ms in attention, and about 2.0 ms of bandwidth the w2, projection and wo GEMVs leave unused (72%, 76%, 60% of 260 GB/s against 89% for w13 and 97% for the unembedding).
- At position 2000, local attention reads 170 MB of KV at 61 GB/s and costs 2.8 ms, the largest growth with context.
- Prefill is compute-bound: the expert GEMMs take 64.5% of a chunk at about 5.2 TFLOP/s.

## 2026-11-23: decode GEMV tiles

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, macOS 27.2 |
| Power | AC Power, `powermode 2`, no thermal or performance warning (`pmset -g therm`) |
| Commits | before `9bbb126`, after `caf1f65` (`7de1070` shared NVFP4 row-dot core, `caf1f65` expert tiles) |
| Model | `~/models/inkling-2-mini-q4.nnq` (q4, 14.93 GB) |
| End to end | `nomnom bench --reps 3`, two runs each, interleaved: tg128 57.38 / 57.25 -> 60.03 / 60.12 tok/s (+4.8%); pp512 547.6 / 547.4 -> 547.9 / 547.3 tok/s, TTFT 935.0 / 935.4 -> 934.5 / 935.5 ms (prefill is untouched) |

### Quality

Every decode output is bit-identical to `9bbb126`: the quantized GEMVs keep their per-row summation order, checked on random inputs against the old kernels (`gemv_nvfp4` and `gemv_mxfp8` f32 outputs, 1.3M each; `gemv_seg_nvfp4`, `moe_w13_act`, `moe_w2_acc` with and without the conv epilogue, NVFP4 and MXFP8, 0.5-2M outputs each; a reordered `moe_w2_acc` shows up as about 5 differing outputs per 100k on the same inputs). `t_exec_real` reports the same numbers as before (decode max |dlogit| 3.763, mean of per-position max 1.620, 32 of 32 greedy tokens equal).

| Text | Mean NLL (nats) | Perplexity | Top-1 | Time |
|---|---:|---:|---:|---:|
| `bench/data/origin-of-species.txt` | 1.972492 (baseline 1.972492) | 7.1886 | 53.04% | 72.9 s |

### Decode, GPU time per kernel group

`build/profile ~/models/inkling-2-mini-q4.nnq --bw 260`. Positions 72-135: medians of 6 runs per build, the builds interleaved (`--reps 1`); the other groups do not change. Positions 2008-2071: one run each.

| Group | Before ms | After ms | MB read | After GB/s | Floor ms | Floor / ms before | Floor / ms after |
|---|---:|---:|---:|---:|---:|---:|---:|
| moe w13 + act | 4.918 | 4.746 | 1146.6 | 242 | 4.410 | 90% | 93% |
| moe w2 + acc | 3.033 | 2.654 | 573.5 | 216 | 2.206 | 73% | 83% |
| q/k/v projections (gemv_seg) | 2.695 | 2.487 | 535.7 | 215 | 2.060 | 76% | 83% |
| wo + conv | 1.213 | 1.169 | 191.3 | 164 | 0.736 | 61% | 63% |
| **the four groups** | **11.859** | **11.056** | 2447.1 | 221 | 9.412 | 79% | 85% |
| GPU time per token, as shipped | 17.648 | 16.822 | | | | | |

Positions 2008-2071: w13 4.923 -> 4.746, w2 3.031 -> 2.655, projections 2.698 -> 2.486, wo 1.196 -> 1.154; as shipped 19.878 -> 19.024 ms.

By commit, positions 72-135 (2 interleaved runs): `7de1070` alone gives 17.30 ms as shipped (projections 2.48, wo 1.17, w13 4.88, w2 3.03); `caf1f65` the rest.

About one run in six (usually the first after an idle GPU) reports a shipped time 0.5-0.8 ms below the others, with slower groups in the split encoding and 0.33 ms of CPU encode instead of 0.12; those runs are left out of both columns.

### What changed

- `q_rows_dot` (NVFP4) takes the form `moe_rows_nv` had: half of `x` live at a time, both scales decoded through half. The projections and `wo` gain the occupancy the expert kernels already had.
- `moe_w13_act`: 2 rows per lane, 32 rows per threadgroup (was 4 and 64).
- `moe_w2_acc`: 8 simdgroups of 256 threads, one per route slot, over 8 output rows: 288 threadgroups instead of 72. Rows load with 8 lanes and sum as with 4 (`q_rows_dot` with `P = 2`).

### What did not help

- Measured on synthetic weights of the real shapes, 48 dispatches per command buffer: a plain streaming kernel reaches 219 GB/s on 4 MB (`wo`), 249 GB/s on 11 MB (projections), 257 GB/s on 24 MB (`w13`). The GEMVs now run at 88-96% of that stream at the same size. With the decode replaced by an XOR of the loaded words they reach about 93%; with the weights resident in the system-level cache they run at 215-250 GB/s, so decode ALU time is about two thirds of the DRAM time and the two overlap imperfectly.
- 16 lanes per row in `gemv_seg_nvfp4` (or 8 summing lanes paired as in w2): projections -0.06 ms, `wo` +0.05 ms.
- Split-K for `wo` (2 or 4 parts of K across simdgroups): no gain, `wo` is at the streaming kernel's time for 4 MB.
- An 8-lane `moe_w2_acc` with its own summation order: as fast as the paired one, but `t_exec_real`'s decode steps flip position 5, where the fixture leads by 0.76.
- `moe_w2_acc` with 4 simdgroups covering 2 slots each: 0.04 ms slower than 8. Without the pairing, 4 lanes per row stayed at the old kernel's speed or below for every tile tried (16 or 32 rows, 4 or 8 simdgroups, 2 or 3 chunks per lane in flight).
- 1 or 4 rows per lane: 1 doubles the `x` loads per weight byte, 4 costs occupancy; both slower everywhere.
- A 256-entry e2m1 pair table in threadgroup memory instead of the half-bits decode: 1.4-1.5x slower.
- Each simdgroup reading 512 contiguous bytes per load (rows flattened across lanes): no gain in the XOR variant, slower with the decode.

### Reading the result

- The four GEMV groups went from 79% to 85% of the byte floor; decode is 16.8 ms of GPU time against 11.6 ms. What is left in these groups is mostly the ramp of each dispatch (a 4 MB stream loses 16% to it, 11 MB 4%) and the decode ALU time that does not overlap the loads. `wo` cannot reach 90% as one 4 MB dispatch.
- The next lever on the same groups is to start reading weights before the dispatch that needs them: the latency-bound stages before the projections and `wo` (attn_res, message gates, attention: about 3.5 ms per token) leave DRAM idle, and the projections and `wo` run 10-15% faster from the system-level cache. That needs concurrent dispatch around those stages.

## 2026-11-23: decode, the small launches

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, macOS 27.2 |
| Power | AC Power, no thermal or performance warning (`pmset -g therm`) |
| Commits | before `9bbb126`; after `ceae0ea` (message gates) and `1d73d36` (argmax) |
| Method | `build/profile <model> --bw 260` and `nomnom bench --reps 3`, before and after alternating twice in one session; the tables are the second round, the totals both |

### Decode, GPU time per kernel group

Positions 72-135:

| Group | Before ms/token | After ms/token | Change |
|---|---:|---:|---:|
| moe w13 + act | 4.917 | 4.919 | |
| moe w2 + acc | 3.033 | 3.008 | |
| q/k/v projections (gemv_seg) | 2.694 | 2.800 | |
| unembed + softcap | 1.878 | 1.878 | |
| attention (attn_fused) | 1.358 | 1.341 | |
| wo + conv | 1.217 | 1.182 | |
| attn_res (+norm) | 1.203 | 1.117 | |
| message gates | 0.947 | 0.675 | -0.272 |
| router | 0.454 | 0.456 | |
| argmax | 0.056 | 0.011 | -0.045 |
| embed + norm | 0.006 | 0.010 | |
| **Sum of groups** | **17.784** | **17.403** | |
| **GPU time as shipped** | **17.670, 17.646** | **17.206, 17.184** | **-0.46** |

Only the message gates and argmax changed; the other rows move by run-to-run noise of the split encoders.

Positions 2008-2071: message gates 0.953 to 0.696 ms, argmax 0.058 to 0.013 ms; GPU time as shipped 19.868, 19.853 to 19.419, 19.438 ms (-0.43).

End to end, `nomnom bench --reps 3`: tg128 57.09, 57.04 to 58.27, 58.41 tok/s (+2.2%); pp512 548.1, 548.0 to 547.8, 547.7 tok/s and TTFT 934 ms unchanged (prefill runs neither kernel).

### Quality

`nomnom ppl <model> bench/data/origin-of-species.txt`: mean NLL 1.972492, perplexity 7.188569, top-1 53.04%, identical to the baseline. The batched prefill it measures runs neither changed kernel. The decode path, `--chunk 1` on `bench/data/tour-du-monde-fr.txt` (5,175 predictions): mean NLL 1.90040 before, 1.89956 after (-0.04%), top-1 56.60% and 56.58%. `t_exec_real` passes: decode steps miss 0 of 19 top-1 tokens, max |dlogit| 3.638.

### What changed

- **`msg_gate_down(_q)`**: two rows of `Down` per threadgroup of 256 threads, with K split over the eight simdgroups and the partial sums added in threadgroup memory; it was eight rows per threadgroup of 128, one simdgroup per row over all of K. 96 threadgroups instead of 24 per q/k/v launch, and each lane's chain of 18 dependent code loads drops to 2-3. The f32 summation order of `z` changes.
- **`argmax`**: 256 threadgroups each reduce a contiguous slice of the 200,058 logits and the last to finish reduces the slices, instead of one threadgroup of 1024 threads reading everything.

### What did not help

Measured with a paired harness (alternate tokens of one decode run encoded two ways, median of 200 paired differences, about ±0.02 ms resolution) and, to price a group without changing which experts later visits read, with routing replaced by a fixed pseudo-random choice. That pricing at positions 64-364 gave: attention 1.40 ms, message gates 0.95, attn_res 0.73, router 0.41, rmsnorm_w 0.16, argmax 0.045. An empty dependent dispatch costs about 0.4 us in the decode stream, so fusing launches only saves what the fused kernel does faster, not the launch.

- `attn_fused` with the bias folded into the clip phase, the cache rows, bias columns, sinks and gates loaded before the first barrier, and the max of the softmax taken while writing the logits: same time (bit-identical output).
- `attn_fused` without the per-key integer modulo of the ring index, with the bias table loaded once per key for all three heads, or with the p.V loop unrolled four ways: no change.
- Forcing the split-K attention path at short context: +1.1 ms.
- One query head per threadgroup (24 threadgroups): 13-14 us to 9-13 us per launch in isolation up to 128 keys, no gain from 256 keys up, and it needs the k and v conv-state shift moved out of the kernel; not pursued.
- `attn_res` + norm with one float4 per thread (576 threads), values kept in registers and gamma loaded first: no change.
- `msg_gate_down_q` with the loop unrolled six ways (loads first): +0.45 ms; with one 16-byte code load per lane per row: +0.09 ms (32 cache lines per input load); K split with 1, 2 or 4 rows and 128, 256 or 512 threads: 2 rows and 256 threads was best.
- `msg_gate_out_q` with 16 rows per threadgroup (one pass): no change.
- Router: all nine loads of a lane in one round (+0.1 ms), two simdgroups per row (no change), the top-8 selection in one simdgroup without threadgroup barriers (no gain in `t_router --bench` between GEMVs, 7.9-8.4 us against 7.2-7.9).

## 2026-11-23: both decode changes together

`perf` at `fb22610` (the GEMV tiles and the small-launch changes merged), AC power. `nomnom bench --reps 3`: pp512 548.4 tok/s, tg128 61.72 tok/s, TTFT 933.7 ms, against 57.8 tok/s for `c932f33` in `bench/results`. `build/profile --bw 260`: sum of decode groups 16.63 ms/token at positions 72-135 and 18.80 ms at 2008-2071. `nomnom ppl --chunk 1` on the French text: mean NLL 1.89956, the same as with the small-launch changes alone.

## 2026-11-23: decode attention, and overlap

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, macOS 27.2 |
| Power | AC Power, no thermal or performance warning (`pmset -g therm`) |
| Commits | before `04b71d1` (`perf`); after `a008b6d` |
| Method | `build/profile <model> --pos 64,512,1000,2000 --reps 1 --chunk 64 --bw 260` and `nomnom bench --reps 3`, the two builds alternating twice in one session; the tables are means of the two runs |

### What changed

The head dim `d` and the relative-state rank `R` of the decode attention kernels (`attn_fused`, `qr_post`, `kv_post`, `attn_dec_*`) are function constants (`NN_FC_HEAD_D`, `NN_FC_REL_R`) instead of arguments. With `R` known, `attn_fused`'s per-key bias `r_h . proj[:, t - s]` unrolls and its 16 `proj` loads issue together instead of as a chain; with `d` known, the shuffle reductions over a cache row's lanes and the lane and row arithmetic unroll. Summation orders do not change, so every output is bit-identical.

Standalone (`attn_fused` on one local visit, KV rotated over 64 copies so it comes from DRAM): 64-128 keys 22.2 -> 16.2 us, 512 keys 36.7 -> 27.7 us, 1024 keys 59.7 -> 43.9 us. `d` alone gave 59.7 -> 52.3 us at 1024 keys; `R` the rest. On `attn_dec_qk/pv/out` alone the constant `d` is worth 3-5%; most of the split-K group's gain is `qr_post`'s bias table.

### Decode, GPU time per kernel group

Positions 72-135:

| Group | Before ms | After ms | Change |
|---|---:|---:|---:|
| attention (attn_fused) | 1.344 | 0.893 | -0.451 |
| wo + conv | 1.142 | 1.093 | -0.049 |
| other groups | 14.067 | 14.111 | +0.044 |
| **Sum of groups** | **16.553** | **16.097** | **-0.456** |
| **GPU time as shipped** | **16.154** | **15.779** | **-0.374** |

Positions 520-583:

| Group | Before ms | After ms | Change |
|---|---:|---:|---:|
| attention (attn_fused) | 2.470 | 1.655 | -0.815 |
| other groups | 15.268 | 15.319 | +0.051 |
| **Sum of groups** | **17.738** | **16.974** | **-0.764** |
| **GPU time as shipped** | **17.442** | **16.680** | **-0.762** |

Positions 1008-1071 (global visits cross 1024 keys here):

| Group | Before ms | After ms | Change |
|---|---:|---:|---:|
| attention (attn_fused) | 2.732 | 2.006 | -0.726 |
| attention (split-K) | 0.603 | 0.429 | -0.174 |
| other groups | 15.316 | 15.312 | -0.004 |
| **Sum of groups** | **18.651** | **17.747** | **-0.904** |
| **GPU time as shipped** | **18.349** | **17.460** | **-0.889** |

Positions 2008-2071:

| Group | Before ms | After ms | Change |
|---|---:|---:|---:|
| attention (attn_fused, the 40 local visits) | 2.736 | 2.007 | -0.728 |
| attention (split-K, the 8 global visits) | 0.758 | 0.573 | -0.186 |
| other groups | 15.341 | 15.315 | -0.026 |
| **Sum of groups** | **18.835** | **17.895** | **-0.941** |
| **GPU time as shipped** | **18.532** | **17.618** | **-0.914** |

The other groups move by run-to-run noise. Local attention at position 2000 now reads its 170 MB of KV at 84 GB/s (was 62).

End to end, `nomnom bench --reps 3`: tg128 61.25, 61.42 -> 63.00, 63.18 tok/s (+2.8%); pp512 547.6, 547.8 -> 547.6, 547.5 tok/s and TTFT 935 ms unchanged (prefill uses `attn_prefill`).

### Quality

`nomnom ppl <model> bench/data/tour-du-monde-fr.txt --chunk 1` (the decode path, 5,175 predictions): mean NLL 1.89956, perplexity 6.6829, top-1 56.58%, identical to the previous entry. `t_exec_real` passes.

### What did not help

**Split-K for the local visits.** Two kernels, `attn_split_qk` (q and r prepared per threadgroup, the threadgroup holding the newest key appending it) and `attn_split_pv` (stats merged per threadgroup, the last threadgroup of a head adding the parts through a device counter), 16 threadgroups of 128 threads per kv head at 1024 keys. Tested against the references and the mutants, then dropped. Standalone at 1024 keys, cold KV, medians of 20 command buffers:

| Variant | qk us | pv us | Both us | `attn_fused` us |
|---|---:|---:|---:|---:|
| q, r and the bias table in threadgroup memory, 3 barriers | 28.6 | 29.5 | 56.7 | 59.7 (runtime d, R) |
| everything per simdgroup, bias summed by the owner lane per key | 40.0 | 38.4 | 76.4 | 43.9 |
| per simdgroup q and r, a bias table per simdgroup, d and R constant | 31.3 | 25.9 | 54.7 | 44.2 |

With `d` constant, the old `attn_dec_qk + pv + out`, which get q and the bias table from `qr_post`, take 35.8 us for the same keys, but `qr_post` and `kv_post` add two dependent launches. What sets the time of a short threadgroup on this GPU is its chain of dependent phases, not its bytes: each phase with a device load or a barrier costs a few microseconds, so preparing q, r and the bias in each of 128 threadgroups costs more than it saves, and more threadgroups per head made it slower (qk alone 29 us at 8 chunks per head, 34 at 16, 41 at 32, 54 at 64). The kernels reach about 110 GB/s at 8000 keys, where the old split-K kernels reach 200. Also no change in these kernels: 256 threads per threadgroup, 4 rows per lane in flight instead of 8, logits staged in threadgroup memory and written coalesced, dynamic threadgroup memory padding to spread threadgroups over cores. Crossover against the specialized `attn_fused`: none up to 1024 keys (split 33.8 us at 128 keys against 15.5).

**`attn_fused` shape.** 1024 threads per threadgroup: attention 0.89 -> 1.41 ms at 72-135, 2.01 -> 2.09 at 2008. 256 threads: 1.12 and 2.87. 8 cache rows per lane in flight instead of 4: 1.03 and 2.08. 512 threads and 4 rows stay.

**Prefetch into the system-level cache.** Upper bound, measured by touching the weights in a serial kernel right before their GEMV (positions 72-135): projections 2.475 -> 2.252 ms (-9%), `wo` 1.083 -> 0.935 ms (-14%), at most 0.37 ms per token if the prefetch were free. It was not:

- A concurrent compute encoder (`MTLDispatchTypeConcurrent`) with `memoryBarrierWithScope:MTLBarrierScopeBuffers` before every dependent dispatch, nothing else changed: shipped GPU time 15.85, 15.93 -> 16.19, 16.21 ms at 72-135 and 17.56, 17.61 -> 17.89 ms at 2008. About 0.6 us per barrier, over 500 dispatches. A barrier waits for every earlier dispatch, so a prefetch can only overlap the dispatches up to the next barrier, which is one latency-bound kernel.
- In that encoder, a touch of `wo` (4 MB) dispatched with no barrier next to attention: 16.42, 16.44 ms. 4 MB of the next projections next to `attn_res`: 17.05 ms. The latency-bound kernels last 15-25 us, the projections take 45 us to stream, and the touch slows the kernel it runs beside.
- Serial encoder, the touch as 12 extra threadgroups of `attn_fused` (no barrier needed): attention +0.23-0.30 ms, `wo` -0.12-0.20 ms, shipped time unchanged within noise (15.24, 16.00 against 15.98, 15.92 ms at 72-135; 17.57, 17.63 against 17.60, 17.65 at 2008).

**`D` as a function constant for `attn_res`:** attn_res group 1.07, 1.18 -> 1.04, 1.07 ms, within the noise of the split encoders. Its loops were already short; its time is the dependency chain.

### Reading the result

- Decode is 15.8 ms of GPU time at short context and 17.6 ms at position 2000, against 11.6 and 12.4 ms of byte floor. Attention is 0.9 ms at short context and 2.6 ms at 2000.
- Function constants for loop bounds were the lever here, not restructuring: the previous entry's `attn_fused` experiments kept `d` and `R` at run time. Any kernel whose inner loops run over a model dimension passed in its arguments is worth checking the same way; `attn_res` was not one.
- Local attention at 2000 is 50 us per visit for 4 MB. A split over keys needs its per-threadgroup preparation out of the threadgroup: one launch that computes q, r, the bias table and the new K and V rows for all heads, then lean qk and pv kernels as `attn_dec_*` are. That is three dependent launches against one; at about 5 us of fixed cost each it could reach 35-40 us per visit, a gain of at most 0.4 ms per token at long context.
- Overlap needs independent work, and the decode graph has none between a latency-bound kernel and the GEMV after it. A barrier-free way to make weights resident ahead of use (another queue paced by events) would pay the event and encoder cost per visit instead.

## 2026-11-23: NVFP4 unembedding

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, macOS 27.2 |
| Power | AC Power, no thermal or performance warning (`pmset -g therm`) |
| Commit | `0d41e04` (`perf` at `04b71d1` plus `nomnom convert --unembed nvfp4`; the runtime is unchanged) |
| Models | q4: `~/models/inkling-2-mini-q4.nnq` (14,925,852,419 B, unembedding MXFP8). q4u: `~/models/inkling-2-mini-q4u.nnq` (14,709,796,611 B), `nomnom convert ~/models/inkling-2-mini --unembed nvfp4` from the bf16 checkpoint |
| Method | Quality runs one after another, then `nomnom bench --reps 3` as q4, q4u, q4, q4u, then `build/profile <model> --bw 260` in the same order |

The two files differ only in `unembed.weight` (checked tensor by tensor: every other dense tensor and every expert region is byte-identical). The q4u unembedding is NVFP4 with one factor for the whole matrix, `amax / 2688` = 0.000235, encoded like every other dense NVFP4 matrix (`docs/nnq-format.md` §5). On the tiny checkpoint its relative rms weight error is 8.9%, against 2.7% for MXFP8.

### Quality

`nomnom ppl <model> <text>` with the defaults (`--ctx 2048 --chunk 512`); the `--chunk 1` row runs every token through the decode graph.

| Text | q4 mean NLL | q4u mean NLL | Change | q4 ppl | q4u ppl | q4 top-1 | q4u top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `origin-of-species.txt` (English) | 1.97249 | 1.97601 | +0.18% | 7.1886 | 7.2139 | 53.04% | 52.98% |
| `tour-du-monde-fr.txt` (French) | 1.89960 | 1.90346 | +0.20% | 6.6832 | 6.7091 | 56.60% | 56.60% |
| `sampler-c.txt` (C) | 0.52862 | 0.53035 | +0.33% | 1.6966 | 1.6995 | 87.71% | 87.66% |
| `tour-du-monde-fr.txt`, `--chunk 1` | 1.89956 | 1.90365 | +0.22% | 6.6829 | 6.7103 | 56.58% | 56.44% |

Reference agreement, `nomnom ppl <model> --ref-fixtures ~/models/fixtures/q4_chat19` (the `tools/ref` logits of the q4 file): q4 17/19, mean |Δlogit| 0.3117, max 5.0869; q4u 16/19, mean |Δlogit| 0.4363, max 5.5072.

Greedy agreement: q4 decoded 160 tokens greedily (effort `low`, EOS ignored) for each of four chat prompts (a refrigerator, a C linked-list reversal, French history in French, primes above 100). Both models then ran those 640 tokens teacher-forced token by token, and the argmax of each row was compared. q4 reproduces its own greedy output at 640 of 640 rows; q4u picks the same token at 632 of 640 (98.75%), 2 misses per prompt. At the 8 misses, q4's top-1 led its runner-up by 0, 0, 0.038, 0.061, 0.061, 0.096, 0.114 and 0.154.

### Speed

`nomnom bench --reps 3`, medians of 3:

| Model | pp512 (tok/s) | tg128 (tok/s) | TTFT (ms) |
|---|---:|---:|---:|
| q4 | 548.1, 548.1 | 61.92, 61.33 | 934.1, 934.2 |
| q4u | 548.2, 548.2 | 64.95, 64.86 | 934.0, 934.0 |

tg128 +5.3% (61.63 to 64.91 averaged over the two runs); prefill and TTFT do not change, because a prompt runs the unembedding once.

`build/profile --bw 260`, two runs each:

| | q4 | q4u |
|---|---:|---:|
| unembed + softcap, positions 72-135 | 1.887, 1.885 ms (475.3 MB, 252 GB/s, 97% of floor) | 1.027, 1.028 ms (259.3 MB, 253 GB/s, 97% of floor) |
| unembed + softcap, positions 2008-2071 | 1.888, 1.886 ms | 1.026, 1.028 ms |
| GPU time per token as shipped, positions 72-135 | 16.178, 16.427 ms | 15.540, 15.564 ms |
| GPU time per token as shipped, positions 2008-2071 | 18.321, 18.575 ms | 17.632, 17.743 ms |
| prefill chunk of 512, as shipped | 931.9, 931.9 ms | 931.0, 931.2 ms |

The unembedding group drops by 0.86 ms per token and stays at 97% of the byte floor; the GPU time per decoded token drops by 0.64-0.89 ms.

### Verdict

Budget: mean NLL up at most 0.5% on every text, and fixture top-1 agreement at least q4's 17/19. NLL passes on every text (+0.18% to +0.33%), but fixture agreement is 16/19, so **q4u fails the budget**: +5.3% tg128 for +0.2-0.3% NLL and one more fixture position lost. MXFP8 stays the default; `--unembed nvfp4` remains available as an option.

## 2026-11-23: attention and the NVFP4 option together

`perf` with the attention specialization and `--unembed nvfp4` merged, AC power, `nomnom bench --reps 3`. q4 (MXFP8 unembedding, the default): pp512 547.9 tok/s, tg128 63.45 tok/s, TTFT 934.5 ms. q4u (NVFP4 unembedding): pp512 548.6 tok/s, tg128 66.96 tok/s, TTFT 933.4 ms.

## 2026-11-24: multi-row decode

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, macOS 27.2 |
| Power | AC Power, no thermal or performance warning (`pmset -g therm`) |
| Commit | `perf-multirow` at `aaa8171` (`docs/multirow.md`) |
| Model | `~/models/inkling-2-mini-q4.nnq` (q4, NVFP4 unembedding) |
| Method | `build/profile <model> --pos 64 --tokens 16 --warmup 4 --reps 8 --bw 260 --rows 1,2,4,8,16 --text bench/data/origin-of-species.txt,bench/data/tour-du-monde-fr.txt,bench/data/sampler-c.txt`. Consecutive: R tokens of one English sequence at positions 64 .. 63 + R. Independent: R contexts, context i at position 64 + 61 i mod 256 of text i mod 3 (English, French, C) from its own offset. Each step runs 8 times from the same saved state; medians. |

### Throughput

GPU time per step as shipped (one command buffer); wall time adds encode, commit and wait (0.3-0.5 ms). R = 1 is the decode graph.

| R | consecutive ms | tok/s | x decode | independent ms | tok/s | x decode | prefill path ms (consecutive) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14.63 | 68.3 | 1.00 | 14.63 | 68.3 | 1.00 | 84.79 |
| 2 | 22.95 | 87.1 | 1.28 | 25.41 | 78.7 | 1.15 | 90.53 |
| 4 | 34.93 | 114.5 | 1.68 | 39.07 | 102.4 | 1.50 | 99.36 |
| 8 | 50.95 | 157.0 | 2.30 | 60.35 | 132.6 | 1.94 | 115.26 |
| 16 | 82.57 | 193.8 | 2.84 | 104.68 | 152.9 | 2.24 | 135.52 |

Distinct experts per visit and bytes per step (weights, KV rows, AttnRes sources):

| R | consecutive experts | MB | floor ms @ 260 GB/s | of floor | independent experts | MB | floor ms | of floor |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8.00 | 2,791 | 10.73 | 73% | 8.00 | 2,791 | 10.73 | 73% |
| 2 | 12.50 | 3,770 | 14.50 | 63% | 15.33 | 4,391 | 16.89 | 66% |
| 4 | 18.38 | 5,066 | 19.48 | 56% | 28.17 | 7,241 | 27.85 | 71% |
| 8 | 29.00 | 7,418 | 28.53 | 56% | 43.85 | 10,791 | 41.50 | 69% |
| 16 | 40.27 | 9,986 | 38.41 | 47% | 66.31 | 15,943 | 61.32 | 59% |

The text's expert counts match those of the engine's generated trajectories (`docs/multirow.md` §1: 27.8 and 38.7 consecutive, 43.4 and 61.4 independent at R = 8 and 16).

### Where the time goes

Split into group encoders; ms per step, MB read per step.

| Group | R 8 cons ms | MB | GB/s | R 8 ind ms | MB | GB/s | R 16 cons ms | MB | GB/s | R 16 ind ms | MB | GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| attn_res (+norm) | 1.18 | 26 | 22 | 1.35 | 26 | 20 | 1.27 | 51 | 40 | 1.36 | 51 | 38 |
| message gates | 2.11 | 32 | 15 | 2.15 | 32 | 15 | 3.75 | 32 | 9 | 3.80 | 32 | 8 |
| q/k/v projections | 3.80 | 536 | 141 | 3.83 | 536 | 140 | 6.99 | 536 | 77 | 6.99 | 536 | 77 |
| attention | 1.92 | 110 | 57 | 2.93 | 289 | 99 | 2.91 | 230 | 79 | 5.13 | 589 | 115 |
| wo + conv | 1.90 | 191 | 101 | 2.01 | 191 | 95 | 3.14 | 191 | 61 | 3.45 | 191 | 55 |
| router | 0.77 | 28 | 37 | 0.78 | 28 | 36 | 1.50 | 28 | 19 | 1.55 | 28 | 18 |
| moe_group | 0.46 | 0 | | 0.47 | 0 | | 0.79 | 0 | | 0.79 | 0 | |
| moe w13 + act | 24.04 | 4,157 | 173 | 29.42 | 6,286 | 214 | 37.66 | 5,772 | 153 | 49.99 | 9,504 | 190 |
| moe w2 + acc | 14.41 | 2,079 | 144 | 17.07 | 3,143 | 184 | 22.19 | 2,886 | 130 | 29.23 | 4,752 | 163 |
| unembed + softcap | 1.53 | 259 | 170 | 1.53 | 259 | 170 | 3.18 | 259 | 82 | 3.17 | 259 | 82 |
| **sum of groups** | **52.25** | 7,418 | 142 | **61.43** | 10,791 | 176 | **83.41** | 9,986 | 120 | **105.17** | 15,943 | 152 |
| GPU as shipped | 50.95 | | | 60.35 | | | 82.57 | | | 104.68 | | |

At R = 2 the experts stream at 200-236 GB/s (77-91% of the floor), at R = 4 at 144-232 GB/s.

### Quality

Rows equal decode up to f32 summation order (`docs/multirow.md` §3). `t_exec_real` on the 19-token chat fixture: the prompt as rows of 8, 8 and 3 misses no top-1 token (batched prefill misses 2, decode steps 0), max |dlogit| 4.15 against decode's 3.63; three contexts over three steps miss none, max 2.25; 8 consecutive rows from position 1020 (global visits cross to the split path at 1024) against 8 decode steps from the same state: same top-1 everywhere, max |dlogit| 0.27. `t_exec_tiny`: 152 of 176 rows bit-identical to the decode steps, the rest within the noise bounds. Decode itself is unchanged: its logits are bit-identical to `af4dc9a` on the three tiny files, and the decode step above (14.63 ms) matches the 2026-11-23 entries.

### What did not help

- **The batched prefill path.** 84.8-135.5 ms for 1-16 rows (table above): its GEMMs stage every 32-wide K step through threadgroup memory between two barriers and stream at 19-24 GB/s at a few rows.
- **Keeping decode's summation order everywhere.** The first version of the step reproduced decode bit for bit at every R on the tiny model. Its matmuls used the decode GEMV lanes with R inputs per weight load; each input still costs about 0.6 of a decode step's weight-streaming time (every lane reloads each input's x chunk for every pair of weight rows), so the step ran 84 ms at R = 8 and 158 ms at R = 16 (synthetic ids, 96-101 tok/s). Arrays sized for 16 inputs and bounded by a function constant spilled until each input count got its own template instance and the loops were fully unrolled.
- **Two 8-row blocks per simdgroup** in `gemv_rows` (x fragments shared): no change. **Half-precision MMA**: no change. The simdgroup matrix runs at the plain FMA rate.
- **Simdgroup matrices for every expert tile.** At 1-4 entries a tile the decode lanes are faster (they start at decode's 220 GB/s; the matrix always pays for 8 entries), hence the size classes.

### Reading the result

- Throughput is 2.3x decode at R = 8 and 2.8x at R = 16 for consecutive tokens, 1.9x and 2.2x for independent sequences, which select 1.5-1.65x as many distinct experts. Against the 25-27 tok/s of llama.cpp and MLX (`README.md`), 8 independent sequences give about 5x, 16 about 6x.
- The experts are 74% of the step. Tiles of up to 4 rows run at 170-236 GB/s; larger tiles on simdgroup matrices pay for 8 or 16 rows, which is why consecutive rows (more rows per expert) stream slower than independent ones.
- The GPU is near its arithmetic limit, not its bandwidth: decoding an NVFP4 weight takes about 5 operations and every row one FMA per weight it uses (8 per block of 8 rows on simdgroup matrices), at about 2.7 T operations per second. At R = 16 that is roughly 30 ms of FMAs and 25-30 ms of decoding for independent rows. A cheaper NVFP4 decode is the main lever left.
- Smaller groups: message gates (3.8 ms at R = 16; the row variant rereads the gate weights per row), the router (1.5 ms, the same), attention at mixed positions (5.1 ms).

## 2026-11-24: prefill GEMMs

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | AC Power for every timing, no thermal or performance warning (`pmset -g therm`); the perplexity runs were on battery, which does not change them |
| Commits | before `af4dc9a` (`perf`); after `da50bdb` (`perf-prefill-gemm`) |
| Model | `~/models/inkling-2-mini-q4.nnq`, now with the NVFP4 unembedding (14.71 GB) |
| Method | `make probes` for the ceiling; `build/profile <model> --pos 64 --tokens 8 --warmup 2 --reps 6 --bw 260` for the chunk, both builds in one session; `nomnom bench --reps 3`, the builds alternating twice; expert kernels alone on 12 visits of routes captured from a 2048-token prefill of `origin-of-species.txt` |

### The ceiling

`bench/probes/mmaprobe.m` (`docs/benchmarking.md` §4):

| Kernel | TFLOP/s |
|---|---:|
| MMA from registers, half or bfloat inputs, f32 accumulators | 7.66 |
| MMA from registers, half accumulators | 1.5-1.7 |
| MMA from registers, float inputs | 1.4-1.5 |
| MMA fed from threadgroup memory, per simdgroup 1 x 4 / 2 x 4 / 4 x 4 fragments | 6.51 / 6.74 / 7.27 |
| the same with 4 x 8 or 8 x 4 fragments (32 accumulators spill) | 0.35-0.38 |
| tiled GEMM 512 x 6592 x 2304, 64 x 64 tiles, bfloat or half weights | 6.78 |
| the same, loads served from cache | 6.91 |
| the same, NVFP4 weights decoded to half / bfloat on staging | 6.70 / 6.63 |
| the same, double-buffered threadgroup tiles | 6.34 (bfloat), 6.41 (NVFP4) |

A 512-token chunk at position 0 is 4.60 TFLOP of matmuls (experts 3.13, attention matrices 1.32, attention 0.08, controllers 0.06, router 0.01): 601 ms at 7.66 TFLOP/s, a ceiling of 852 tok/s. NVFP4 decode costs the tiled GEMM 2% when 64 tokens share each decoded weight; the decode and staging alone (no MMA, cached loads) take 11% of the GEMM's time, so they overlap the math only partly. bf16 and f16 inputs run at the same rate, and an f16 accumulator, which the numerics contract rules out anyway, is five times slower.

### Prefill, one 512-token chunk at position 0

| Group | Before ms | TFLOP/s | After ms | TFLOP/s | % of 7.66 after |
|---|---:|---:|---:|---:|---:|
| moe w13 + act | 401.85 | 5.19 | 363.51 | 5.74 | 75% |
| moe w2 + acc (+ moe_sum, MLP conv) | 200.60 | 5.20 | 181.78 | 5.74 | 75% |
| q/k/v projections | 160.73 | 6.07 | 159.10 | 6.13 | 80% |
| wo + conv | 59.29 | 5.87 | 60.06 | 5.79 | 76% |
| attention | 41.94 | 1.85 | 41.93 | 1.85 | 24% |
| message gates | 37.65 | 1.54 | 24.80 | 2.34 | 31% |
| attn_res (+norm) | 18.37 | | 18.15 | | |
| router (GEMM + route_T) | 5.96 | 2.43 | 4.85 | 2.99 | |
| moe_group | 4.75 | | 0.67 | | |
| unembed + softcap, embed | 1.09 | | 1.09 | | |
| **Sum of groups** | **932.24** | | **856.02** | | |
| **GPU time as shipped** | **931.22** | | **855.64** | | |

The chunk is 70% of the way to the ceiling's 601 ms (it was 65%).

Experts alone on the captured routes, ms per visit (w13 + w2): 12.80 before; 11.68 with 32-entry tiles. Where the w13 time goes with 32-entry tiles: 7.95 as is, 7.39 with the NVFP4 decode stubbed out, 7.90 with the weights served from cache, 6.64 with only the MMAs (staged once, barriers kept). The expert GEMMs are bound by the MMA; staging adds 19%, of which the decode is 7% and memory nothing. The real routes are skewed: 23% of the experts get no token of a chunk, the median gets 9, the largest 512, and the experts with 64 or more tokens hold 67% of the entries.

### What changed

- **Expert tiles of up to 32 entries** (`NN_MOET_BM` 16 -> 32), with MI from the tile's fill (1 to 4 blocks of 8). An expert's weights are decoded once per tile, so fuller tiles stage less per MMA: 311 -> 190 tiles per visit. Experts -11%.
- **`gm_mma_step` honours MI.** It always ran four A fragments, so tiles with MI 1 or 2 read past their staged rows and wrote accumulators past the array. The compiler had dropped the dead work, so this fix alone changes no time.
- **Split K** for GEMM launches with too few tiles for 20 cores (the router, `wk` and `wv`, the message-gate down projections): up to 8 splits; the last threadgroup of a tile, found with a device-scope counter, adds the partials in split order. Router GEMM 116 -> 86 us, message-gate down 234 -> 104 us, `wk`/`wv` 445 -> 415 us each.
- **`moe_group`** takes one part of the entries per simdgroup and ranks entries by shuffle instead of having each thread scan its part for one expert: 94 -> 9 us per visit.
- **Message gates**: `msg_gate_out_T` / `msg_gate_out_q_T` run the F and Gn projections as one GEMM with interleaved rows and the mix as its epilogue, so `fz` and `gz` never go through memory. Outputs are bit-identical to the GEMMs plus `msg_mix`.

### Quality

`nomnom ppl <model> bench/data/origin-of-species.txt` (the prefill path, `--ctx 2048 --chunk 512`), both on the NVFP4-unembedding file: mean NLL 1.976006 before, 1.975394 after (-0.031%, within the ±0.05% budget); perplexity 7.2139 -> 7.2095; top-1 52.98% -> 52.96%. The change comes from f32 summation order (split K in the router moves near-tied expert choices). `make check` passes, with `t_exec_tiny` and `t_exec_real`.

### Speed

`nomnom bench --reps 3`, medians of 3, builds alternating:

| Build | pp512 (tok/s) | TTFT (ms) | tg128 (tok/s) |
|---|---:|---:|---:|
| before (`af4dc9a`) | 544.8, 545.4 | 939.8, 938.7 | 66.66, 66.83 |
| after (`da50bdb`) | 592.7, 591.6 | 863.9, 865.4 | 66.64, 65.71 |

pp512 +8.6% (545.1 -> 592.2 averaged over the two runs), TTFT -8.0% (939.3 -> 864.7 ms); decode does not use these kernels and moves by noise. nomnom now prefills 1.35x as fast as MLX (438.5) and 2.27x as fast as llama.cpp (261.2) on the README's numbers.

### What did not help

Standalone, on the captured routes unless noted; ms per visit for w13 + w2 against 11.68 for the kept 32-entry tiles.

- **Double-buffered threadgroup tiles** (one barrier per K step, the next tile staged during the MMAs): 13.31, and 6.34 against 6.78 TFLOP/s in the probe GEMM. Not occupancy: with 64-row tiles of 64 threads, which use as much threadgroup memory per simdgroup as the kept kernel, it was 14.40 against 11.65 single-buffered.
- **K steps of 64:** 14.28; dense GEMMs 3-5% slower too.
- **Larger tiles for the heavy experts**, 256 threads: 64 entries x 128 rows ran as fast as two 32-entry tiles (10.14 against 10.19 at full fill), 128 x 64 slower. Halving the decoded weights per token gains nothing, which agrees with the decode being 7%.
- **Weights in registers**: each simdgroup decodes its own 32 rows straight into A fragments (W as the A operand, K permuted within a 64-wide step so a lane's elements are contiguous), only X through threadgroup memory. 11.65, the same: staging overhead fell (1.3 against 1.8 ms) but fragments built from registers cost more than `simdgroup_load` (MMA-only floor 10.36 against 9.91). Prefetching the weights two steps ahead: 12.25.
- **256-thread tiles over 256 weight rows:** 12.38. 64-row tiles of 64 threads: 11.65.
- **bf16 activations instead of f32** for the expert and dense GEMM inputs: -1.4% on w13, nothing on the dense GEMMs; not worth the ABI change.
- **Bit-packed bfloat conversion** of the decoded weights instead of `bfloat4(float4)`: 3% slower; the conversion is native.
- **Dense GEMM tiles** 64 x 128, 128 x 64 (256 threads) and 32 x 128: all slower than 64 x 64 on every projection shape.
- **Row padding** of the staged tiles (32, 36, 48 bfloat instead of 40): no change. Threadgroup memory is not the limit at 12.8 KB; 20.8 KB starts to cost occupancy.

### Reading the result

- The expert GEMMs reach 75% of the register rate and about 85% of their own MMA-only floor (padding tiles to blocks of 8 entries and the small tiles' 1 x 4 shape cost the rest). What is left is the staging between the two barriers of each K step, which this GPU does not overlap with the MMAs of the same threadgroup; double buffering, the usual cure, is slower here.
- The next targets by size are attention (42 ms at 24% of the rate) and the message gates' norm, whose `[T, 2D]` f32 output could be folded into the down GEMM's staging.

## 2026-11-24: batched serving

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | AC Power, `powermode 2` (high power), no thermal or performance warning (`pmset -g therm`) before or after each session |
| Commits | before `a829290` (`perf`); after `perf-serve-batch` |
| Model | `~/models/inkling-2-mini-q4.nnq` (q4, NVFP4 unembedding, 14.71 GB) |
| Method | Library API: `nomnom bench <model> --streams 1,2,4,8,16 --reps 3 --text bench/data/origin-of-species.txt --text bench/data/tour-du-monde-fr.txt --text bench/data/sampler-c.txt` (`docs/benchmarking.md` §1.1): N 32-token text prompts prefilled one after another, then 128 `nn_step_batch` steps of all N with the GPU's greedy pick; median of 3 after a warm-up. Server: `nomnom serve <model> --ctx 2048` and N concurrent streaming chat requests from a Python client (`reasoning_effort: none`, `max_tokens: 128`, distinct 22-26-token prompts). |

### Concurrent streams, library API

| N | aggregate tok/s | per-stream tok/s | step ms | TTFT mean ms | TTFT max ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 64.3 | 64.35 | 15.5 | 149 | 149 |
| 2 | 78.6 | 39.29 | 25.4 | 222 | 294 |
| 4 | 103.5 | 25.88 | 38.6 | 368 | 587 |
| 8 | 132.5 | 16.56 | 60.4 | 680 | 1195 |
| 16 | 153.8 | 9.61 | 104.1 | 1247 | 2339 |

N = 8 and 16 come from a run started after 90 s idle. In the first run, 4 minutes into the sweep, N = 16 fell from 152.0 tok/s (warm-up) to 145.8, 138.6 and 135.3 over its three reps while its TTFT rose 1.24 -> 1.47 s: the GPU slows under minutes of full load with no `pmset` warning. N = 8 measured 131.4 there, the same as from cold.

The step times match the GPU times of the multi-row profile (2026-11-24, multi-row decode: 60.35 and 104.68 ms for 8 and 16 independent rows); the per-row argmax and the encode and wait of a synchronous step are lost in the difference that other routes make. N = 1 runs one synchronous decode step per call (15.5 ms against the pipelined loop's 14.9 ms), so it sits 3-4% under `tg128`. TTFT is the prefill queue: a 32-token prompt takes about 150 ms on its own (the prefill kernels are built for 512-token chunks), and stream i waits for the i prompts ahead of it.

### Concurrent streams, through the server

| N | wall s | aggregate tok/s | TTFT mean s | TTFT max s |
|---:|---:|---:|---:|---:|
| 1 | 2.09 | 61.2 | 0.18 | 0.18 |
| 2 | 3.47 | 73.8 | 0.40 | 0.41 |
| 4 | 5.38 | 95.2 | 0.79 | 0.80 |
| 8 | 7.86 | 130.3 | 1.52 | 1.53 |
| 16 | 15.00 | 136.5 | 3.06 | 3.17 |

The requests arrive together, so the scheduler prefills all of them before the first step and their first tokens come out together. Aggregate counts 128 tokens per request (every request ran to `max_tokens`) over the wall time from sending the first request to the last response, prefill included; TTFT is to the first streamed text, which comes a few tokens after the first token (the model opens its reply with special tokens the server does not stream).

### Contexts that fit

`nn_ctx_new` until it fails, with the q4 model resident (19.07 GB working set, of which 14.71 GB weights, 213 MB prefill scratch, 25 MB multi-row scratch):

| Positions per context | GB per context | Contexts |
|---:|---:|---:|
| 512 | 0.109 | 38 |
| 1,024 | 0.209 | 19 |
| 2,048 | 0.243 | 17 |
| 4,096 | 0.310 | 13 |
| 8,192 | 0.444 | 9 |
| 16,384 | 0.713 | 5 |
| 32,768 | 1.251 | 3 |

`nomnom serve` defaults to 16,384 positions (5 contexts); a full batch of 16 needs `--ctx 2048` or less.

### Prompt cache

Two chat turns over a 37.8 KB system prompt (8,686 tokens; `reasoning_effort: none`), default `nomnom serve`. The second turn repeats the first turn's prompt, adds an assistant answer and a new question (8,713 tokens).

| Second turn | cached tokens | TTFT | total |
|---|---:|---:|---:|
| after the first turn | 8,686 | 0.52 s | 3.30 s |
| on a fresh server | 0 | 18.96 s | 22.65 s |

The first turn's TTFT was 18.69 s (8,686 tokens at 465 tok/s). With the cache the second turn prefills its 27 new tokens after a 0.7 GB context copy. The two second turns answered differently: the copy continues from a prefix prefilled in other chunks than the cold run's, so logits differ in f32 summation order and greedy decoding went another way after a near tie. On the tiny model, where prefill runs token by token in `t_generate`, the cached and uncached paths give the same tokens.

### Single-context decode

`nomnom bench --reps 3`, the builds alternating; tg128 tok/s:

| Session | before (`a829290`) | after |
|---|---|---|
| 1, before first | 68.64, 67.71 | 67.00, 66.16 |
| 2, after first | 66.83, 66.71, 67.04 | 66.99, 66.33, 67.55 |
| 3, ABBA twice | 67.84, 68.17, 61.30, 64.57 | 67.39, 67.91, 64.44, 62.55 |

Means of the 9 runs each: 66.53 before, 66.26 after (-0.4%); within each ABBA block the order effect is larger than the difference (block one -0.5%, block two +0.9%). The decode graph is unchanged apart from `argmax`, now sharing its slice and reduction code with `argmax_rows`; pp512 moves with the same drift (550-595 tok/s in both builds). No regression is measurable.

### Quality

`t_exec_tiny`: 24 greedy streams through `nn_step_batch`, admitted and retired at different steps into 16 contexts, against each stream alone: 210 rows, 150 bit-identical to the decode steps, worst 16.25 logit steps against the bound of 27.83, no decided top-1 missed, 207 of 210 batched tokens follow the alone run (the other 3 at undecided positions); the GPU picks equal the CPU argmax of the logits at every row. `t_exec_real` passes unchanged; its one top-1 miss among three-context multi-row steps (fixture lead 0.81) also appears at `a829290`.

### Limits

- Prefill runs one prompt at a time; concurrent arrivals queue for TTFT (2.3 s for the 16th 32-token prompt). Batching short prompts of several contexts into one prefill pass would cut it.
- Steps are synchronous: the CPU encodes the next step while the GPU idles (about 0.5 ms), and N = 1 gives up decode's two-step pipelining.
- At the server's default 16,384 positions only 5 requests decode together; throughput serving wants `--ctx 2048` (16 contexts).
- The prompt cache reuses a whole earlier prompt only, never a shorter part of one, and costs a context per cached prompt.

## 2026-11-24: NVFP4 decode

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | AC Power, `powermode 2`, no thermal or performance warning (`pmset -g therm`) |
| Commits | before `a829290` (`perf`); after `3c2f160` (`perf-nvfp4-decode`) |
| Model | `~/models/inkling-2-mini-q4.nnq` (q4, NVFP4 unembedding) |
| Method | `build/profile <model> --bw 260`, `build/profile <model> --pos 64 --tokens 16 --warmup 4 --reps 8 --bw 260 --rows 1,4,8,16 --text bench/data/origin-of-species.txt,bench/data/tour-du-monde-fr.txt,bench/data/sampler-c.txt` and `nomnom bench --reps 3`, the two builds alternating three times; each run waited until no other GPU test was running. The GPU was shared with a desktop session and another agent's tests: single runs varied by up to 25%, so the tables give the best of the three rounds. Variants were priced first on synthetic weights at the real shapes (a scratch harness compiling the kernels' own headers), weights streamed from DRAM (512 MB of rotating copies) or served from cache. |

### Where the NVFP4 decode costs time

- **Decode GEMVs: it does not.** With the e2m1 and scale decode of `q_rows_dot` replaced by a one-operation stub (inexact), the real decode step at positions 72-135 drops by 0.2-0.3 ms of 15.0 (projections 2.53 -> 2.44, `wo` 1.12 -> 1.05, w13 4.85 -> 4.77, w2 2.68 -> 2.61, unembedding unchanged). That is the ceiling for any cheaper exact decode there, and no exact variant came near it (below).
- **Prefill GEMMs: 4%.** The same stub takes a 512-token chunk from 858 to 823 ms.
- **Multi-row matmuls: the activations, not the weights.** On `gemv_rows`' core at R = 16, the stubbed decode saves 1%; reading x as bf16 row pairs instead of f32 rows saves 21%. A lane's x fragment holds the same 16 elements of two inputs, which from f32 rows is twice the loads and registers of the weights it multiplies plus two f32 -> bfloat conversions per MMA.

### What changed

- **NVFP4 weights formed in half** (`q_e2m1h8`, `q_e4m3h` in `quant.h`; `mmr.h`, `gemm.h`): `(e2m1 * 2^-14) * e4m3` in one half multiply, then bfloat. Every such product is a multiple of 2^-24 below 0.17 with at most 6 significant bits, so half holds it exactly (also tested exhaustively, all 16 x 256 pairs, through `gemv_rows` and `gemm_nvfp4`); the accumulators are scaled back by 2^14 after the K loop. It replaces an f32 multiply per weight by a half one and drops the f32 scale.
- **`rows_pack`** writes `gemv_rows`' inputs (`u`, `o`, `yf`) as bf16 row pairs, one 4-byte word per element pair, and `gemv_rows` loads its x fragments from them with no conversion. One extra launch before each `gemv_rows`.
- **Expert tiles of more than 4 entries**: `act` is indexed by list position, so a tile's rows are contiguous, and `moe_w13_rows` writes them as bf16 row pairs, which `moe_w2_rows` reads as `gemv_rows` does.

### Bit identity

Every output is bit-identical to `a829290`: each GPU test's checked outputs hashed under both builds, same seeds (`t_gemv_q`, `t_gemv_seg`, `t_moe`, `t_msg_gate_q`, `t_gemm`, `t_moe_prefill`, `t_prefill_misc`, `t_rows`: 0 of 1,498 differ). The decode GEMVs (`gemv_nvfp4`, `gemv_seg_nvfp4`, `moe_w13_act`, `moe_w2_acc`, `msg_gate_*_q`) run the same instructions; `gemm_nvfp4`, `moe_w13_T`, `moe_w2_T`, `msg_gate_out_q_T` (half-formed weights) and `gemv_rows`, `moe_w13_rows`, `moe_w2_rows` (half-formed weights, bf16 pairs) form the same bfloat operands and the same f32 sums.

### Quality

`nomnom ppl <model> bench/data/tour-du-monde-fr.txt --chunk 1`: mean NLL 1.90365 before and after, perplexity 6.7103, top-1 56.44%. `t_exec_real`: decode steps 0 of 19 misses, max |dlogit| 3.630; multi-row consecutive rows 0 of 19, max 4.145; three contexts max 2.645; across 1024 keys max 0.283, as before. `t_exec_tiny` passes.

### Multi-row decode

GPU time per step as shipped, best of 3:

| R | consecutive before ms | after ms | tok/s before -> after | independent before ms | after ms | tok/s before -> after |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 35.73 | 34.11 | 112.0 -> 117.3 | 39.13 | 37.13 | 102.2 -> 107.7 |
| 8 | 51.22 | 50.03 | 156.2 -> 159.9 | 59.91 | 58.83 | 133.5 -> 136.0 |
| 16 | 82.03 | 78.61 | 195.1 -> 203.5 | 103.90 | 100.61 | 154.0 -> 159.0 |

By group, one round (split encoders, ms per step):

| Group | R 4 cons | R 8 cons | R 8 ind | R 16 cons | R 16 ind |
|---|---:|---:|---:|---:|---:|
| q/k/v projections | 4.27 -> 3.29 | 3.79 -> 3.35 | 3.83 -> 3.40 | 6.97 -> 5.31 | 7.00 -> 5.33 |
| wo + conv | 1.92 -> 1.75 | 1.95 -> 1.84 | 2.05 -> 1.94 | 3.15 -> 2.85 | 3.43 -> 3.14 |
| unembed + softcap | 1.71 -> 1.23 | 1.53 -> 1.24 | 1.53 -> 1.24 | 3.15 -> 2.15 | 3.15 -> 2.15 |
| moe w13 + act | 14.74 -> 14.46 | 23.68 -> 23.63 | 28.93 -> 28.90 | 37.52 -> 37.22 | 48.83 -> 49.07 |
| moe w2 + acc | 9.05 -> 8.98 | 14.47 -> 14.20 | 16.88 -> 16.83 | 22.21 -> 21.34 | 28.62 -> 28.42 |

The `gemv_rows` groups include `rows_pack`. The experts gain only in their simdgroup-matrix tiles: with those tiles timed apart (a profiling build), they are 3.8 (w13) and 2.9 ms (w2) of the step at R = 8 consecutive, 11.2 and 7.3 ms at R = 16 consecutive, 4.9 and 4.1 ms at R = 16 independent; the rest of the expert time is tiles of up to 4 entries on the decode lanes.

### Decode, prefill, end to end

Decode at positions 72-135: 15.14 -> 15.11 ms as shipped (groups equal within 0.01 ms); 2008-2071: 16.77 -> 16.77 ms. Prefill chunk of 512: 858.6 -> 853.8 ms (w13 363.9 -> 361.2, w2 182.2 -> 181.0). Standalone (`t_moe_prefill --bench`, 3 alternating runs, T = 512) the NVFP4 expert GEMMs go from 8.29-8.56 to 8.03-8.09 ms (w13) and 3.93-3.99 to 3.86-3.89 ms (w2, one outlier at 4.47) per visit; the dense GEMMs move by 0.3%.

`nomnom bench --reps 3`, best of 3: pp512 594.9 -> 597.8 tok/s, TTFT 860.7 -> 856.5 ms, tg128 66.43 -> 66.53 tok/s (decode is unchanged; within noise).

### What did not help

On synthetic weights, `gemv_q`'s tile (4 rows per lane) and the expert tile (2 rows per lane), us per dispatch, DRAM / cached:

| `q_rows_dot` variant | projections 6552 x 2304 | w13 2304 x 2304 | w2 2304 x 1152 | unembedding 200058 x 2304 |
|---|---:|---:|---:|---:|
| as is | 38.2 / 23.6 | 13.8-14.9 / 11.2 | 8.2 / 7.1 | 1010-1014 / 1010-1012 |
| e2m1 from a 16-entry `constant` table | 42.7 / 39.3 | 16.7 / 14.5 | 9.7 / 8.4 | 1036 / 1031 |
| byte -> half2 from a 256-entry device table | 41.5 / 35.1 | 15.6 / 13.2 | 9.5 / 8.0 | 1012 / 999 |
| sign and magnitude in one bit select | 39.3 / 23.8 | 13.8 / 11.3 | 8.2 / 7.2 | 1013 / 1010 |
| codes pre-masked into magnitudes and signs | 38.0 / 23.7 | 13.8 / 11.2 | 8.2 / 7.1 | 1013 / 1011 |
| scale NaN test as one branch per chunk | 38.4 / 24.2 | 14.9 / 13.7 | 8.4 / 7.4 | 1019 / 1014 |
| x as bf16 (one shift per element) | 38.5 / 23.7 | 13.8 / 9.5 | 8.3 / 6.2 | 1032 / 1040 |
| one-operation stub (inexact) | 37.6 / 24.2 | 13.5 / 11.0 | 7.9 / 7.0 | 1031 / 1066 |

- **Cheaper e2m1 decode in the GEMVs.** Nothing beats the shift-and-mask half trick: the tables cost 10-70%, the integer reformulations are equal, and even the stub is within 2% from DRAM. The decode overlaps the loads; scale folding was already there (`q_rows_dot` applies the e4m3 scale to each 16-term partial sum).
- **bf16 activations for the decode lanes.** Up to 15% from cache at 2 rows per lane, nothing from DRAM; with 2 or 4 inputs per weight load (small expert tiles) +-10% in single-expert runs that underfill the GPU, not separable from noise. Not pursued: it needs a bf16 copy of `y` and `act` from their producers.
- **f32 -> bfloat by bit truncation** for the MMA x fragments (exact, the values are bf16): -4% at R = 8, +15% at R = 16. For the weights: +2%. The conversion is native; what costs is the f32 registers.
- **bf16 rows instead of row pairs** (two 2-byte loads combined per element pair, which a gather of arbitrary rows needs, as for `moe_w13_rows`' input): half the gain of pairs (R = 16 projections 108.8 -> 93.8 us against 84.3). The large w13 tiles keep f32 `y`; a per-tile pack launch would save at most about 1.5 ms at R = 16 consecutive.

### Reading the result

- Multi-row steps are 2-5% faster, almost all of it the dense matmuls (`gemv_rows` 26-30% faster at R = 16) and the large w2 tiles. Their weight decode was never the cost: the simdgroup-matrix kernels were bound by their f32 activation fragments. Decode itself is about 6% of `gemv_rows` at R = 8 and 1% at R = 16.
- At R = 16 independent rows, 70% of the step is expert tiles of 1-4 entries on the decode lanes, at 195-213 GB/s; that and the w13 tiles' f32 inputs are what is left in the experts.
- Single-stream decode stays at 15.1 ms: a free NVFP4 decode would save at most 0.3 ms there.

## 2026-11-24: long contexts

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | AC Power, `powermode 2`, no thermal or performance warning (`pmset -g therm`) for every timing below; the machine ran on battery (`powermode 1`) for hours in between, and timings taken then are left out |
| Commits | before `76e9ee7` (`perf`); after `ec3bae0` (`perf-longctx`) |
| Model | `~/models/inkling-2-mini-q4.nnq` (q4, NVFP4 unembedding) |
| Method | `build/profile <model> --pos 64,4000,8000,12000 --pf-pos 0,9728 --tokens 16 --warmup 4 --reps 3 --bw 260` and `nomnom bench <model> --prompt-tokens 10000 --decode 8 --reps 1`, the two builds alternating three times, each run under the GPU lock; best of 3 with the three values. Kernels alone with each test's `--bench`. |

Agent clients send a system prompt of about 10k tokens, so real use decodes at 10-12k positions and every new session first prefills 10k tokens. `--pf-pos` (new) profiles a prefill chunk at any position.

### Where long contexts cost

Decode at 12k positions, before (positions 12004-12035, ms per token):

| Group | ms | MB read | GB/s | floor ms |
|---|---:|---:|---:|---:|
| attention, 40 local visits (`attn_fused`) | 2.041 | 169.5 | 83 | 0.652 |
| attention, 8 global visits (split-K) | 1.841 | 394.4 | 214 | 1.517 |
| everything else (split encoders) | 14.548 | 2,772 | | 10.661 |
| GPU as shipped | 18.054 | | | |

From position 64 to 12000 decode grows by 3.0 ms: 1.2 ms of it is the local visits, which reach their 1,024-key window at position 1023 and cost the same from there on, and 1.8 ms the global visits' split-K attention, which grows with the keys. The split-K kernels already stream at 214 GB/s (82% of the 260 GB/s floor, 1.52 ms of KV at 12k); alone, on KV rotated out of the cache, `attn_dec_qk + pv + out` reach 210, 227 and 230 GB/s at 8000, 12000 and 16000 keys. The local visits are not memory-bound: `attn_fused` takes the same time on cold and cached KV (`t_attn_fused --bench` on 64 rotating copies against one), because 8 threadgroups, one per kv head, run a chain of dependent phases on 8 of the 20 cores.

A prefill chunk at position 9728, before: local attention 104.5 ms and global attention 167.3 ms of 1,077 ms, against 41.9 ms of attention at position 0. Everything else in the chunk costs the same at every position. `attn_prefill` ran at 3.0 TFLOP/s (4 H d FLOPs per query and key) on a full local window and 3.2 at 8k keys, about 60% of the 7.66 TFLOP/s register rate after its 1.5x redundant work (pass 2 recomputes the logits, below).

### What changed

- **`lrel_T`**: the relative bias `bf16(r_h . proj[:, t - s])` per token, head and distance, once per visit into a bf16 `[T][H][X]` table (25 MB at 512 tokens, in scratch the message gates' norm leaves free during attention; distances below `min(X, t0 + T)` only). `attn_prefill` loads one bf16 per logit instead of staging `proj` and running 16 FMAs and 16 threadgroup loads per logit in both passes. Bit-identical outputs.
- **Local visits keep their logits between the passes** (`NN_FC_APF_STORE`): a query of a local visit attends at most 1,024 keys, so pass 1 stores its rounded logits (26 MB at 512 tokens, in the expert scratch that is free during attention) and pass 2 reads them back instead of staging K and recomputing `Q K^T`. Bit-identical outputs. Global visits keep recomputing: their logits would take 252 MB per visit at 10k positions.

Kernels alone (`t_attn_prefill --bench`, T = 512, us per visit, AC):

| Case | before | bias table | + stored logits |
|---|---:|---:|---:|
| local, t0 = 1024 (attention) | 2,442 | 2,040 | 1,617 * |
| global, t0 = 8192 (attention) | 17,494 | 16,358 | 16,358 |
| global, t0 = 32256 (attention) | 66,429 | 62,859 | 62,859 |
| `lrel_T` (full window) | | 134 | 134 |

\* measured on battery against 2,079 for the bias table alone in the same run; the AC chunk profile below agrees (local attention -30%).

### Prefill

Chunk of 512 at position 9728 (best of 3, ms):

| Group | before | after | change |
|---|---:|---:|---:|
| attention, local visits | 104.5 [104.5, 105.8, 104.9] | 72.9 [78.2, 72.9, 79.5] | -30% |
| attention, global visits | 167.3 [167.3, 168.7, 168.5] | 162.2 [175.4, 162.2, 180.2] | -3% |
| sum of groups | 1,077.1 [1,077.1, 1,085.9, 1,087.2] | 1,057.2 [1,142.1, 1,057.2, 1,165.5] | -1.8% |

The after runs' unchanged groups ran slower (expert GEMMs 362.7-402.6 ms against 354.7-358.5 before), so the chunk totals carry more noise than the attention change. At position 0: attention 41.9 -> 35.0 ms, chunk 855.1 -> 856.1 ms as shipped (the table costs about 3.5 ms there).

A 10,000-token prompt (`nomnom bench --prompt-tokens 10000`, one rep after a warm-up, 3 runs each):

| | before | after |
|---|---|---|
| time to first token, s | 19.78, 19.99, 19.38 | 20.44, 18.98, 20.89 |
| tok/s | 505.6, 500.3, 515.9 | 489.3, 527.0, 478.6 |

Best 19.38 -> 18.98 s; the spread of the after runs (1.9 s) is larger than the change. From the chunk profiles the saving is about 31 ms per chunk past position 1024 plus a few ms of global attention, about 0.6 s of the 20 chunks, 3%.

### Decode

GPU time per token as shipped, best of 3 (the three values):

| Position | before ms | tok/s | after ms | tok/s |
|---|---:|---:|---:|---:|
| 64 | 15.03 [15.03, 15.06, 15.18] | 66.5 | 14.86 [16.44, 15.11, 14.86] | 67.3 |
| 4000 | 17.05 [17.05, 17.22, 17.18] | 58.6 | 16.92 [17.09, 17.22, 16.92] | 59.1 |
| 8000 | 17.69 [17.69, 17.89, 17.73] | 56.5 | 17.56 [17.63, 18.36, 17.56] | 56.9 |
| 12000 | 18.05 [18.05, 18.34, 18.36] | 55.4 | 17.98 [18.84, 18.02, 17.98] | 55.6 |

The decode kernels did not change: the differences are noise, and the attention groups agree to 0.01 ms (local 2.041 / 2.043, global 1.841 / 1.838 at 12k).

### Quality

- `nomnom ppl <model> bench/data/origin-of-species.txt --ctx 8192` (5 windows of 8,192, the long-context prefill path): mean NLL 1.89696 before and after, perplexity 6.6656, top-1 54.46%. Identical, as the kernels' outputs are bit-identical.
- `nomnom ppl <model> bench/data/tour-du-monde-fr.txt --chunk 1` (decode path): mean NLL 1.90365 before and after, perplexity 6.7103, top-1 56.44%.
- New test cases: `t_attn_prefill` at full local windows from position 4000 and global chunks ending at 3,072 and 9,216 keys (past several split sizes, with log scaling); `t_attn_dec` global at 3,000 and 16,383 keys. 512-query chunks at those positions trip the existing tolerances on probability rounding flips and on cancelling dynamic-conv sums in both the old and the new build (identical outputs), so the long cases run 100 queries; they sit at the end of the suite so earlier cases keep their random inputs. `make check` passes.

### What did not help

- **`attn_prefill` shapes.** 32 queries per threadgroup (12 simdgroups): local 2,040 -> 2,189 us, global 8k 16,358 -> 17,441. 8 queries (3 simdgroups): 2,930 and 25,002. Two 8-row query fragments per simdgroup, so each K and V fragment feeds two MMAs (32 queries, 6 simdgroups): 2,435 and 19,116; the extra accumulators cost more than the shared loads save.
- **Storing global visits' logits.** Pass 2's recompute is about 28% of `attn_prefill` (pass 2 without it: local 2,040 -> 1,462 us, global 16,362 -> 11,820), but the store would grow with the context (252 MB per visit at 10k, 403 MB at 16k) and cost server contexts.
- **Split-K chunk size for decode.** `NN_ATTN_MIN_CHUNK` 64, 128, 256, 512: within 3% of each other from 4k to 32k keys (12000 keys: 211, 211, 217, 211 us batched).
- **Coalesced `p . V` in `attn_fused`** (lanes across a value row, 16-byte loads that cover whole rows, sums meeting in threadgroup memory): 34 -> 35 us at 1,024 cached keys; on battery in the real decode within noise. Phase timings by early return (battery): launch and prep 5 us, bias 3, `q . k` 22, softmax 7, `p . v` 3-7 of 46.
- **The split-K path for full local windows** (`attention_split` from 768 keys instead of `attn_fused`): total attention within noise on battery (5.1-6.7 against 5.1-6.8 ms at 12k).
- **Prefetching local KV ahead of `attn_fused`**: ruled out by the cold/cached measurement above; the kernel is latency-bound, not waiting on DRAM.

### Reading the result

- Decode at 10-12k positions is unchanged at 55.5 tok/s. Of its 3.0 ms over short context, 1.5 ms is the global KV bytes and 0.3 ms what the split-K kernels leave of the floor; the other 1.2 ms is `attn_fused` on full local windows, a latency chain on 8 cores. Spreading a local visit over more threadgroups needs the two-pass softmax's global max and denominator before any probability is rounded, so either a second launch (the split path, measured even) or a cross-threadgroup wait. The next attempt there is `q . k` on simdgroup matrices inside `attn_fused`, its largest phase.
- Long-prompt prefill: local-window attention costs 30% less and the global part 3% less. Late chunks still pay about 235 ms of attention against 35 ms at position 0; the global visits are two thirds of it and run at the kernel's two-pass ceiling (`Q K^T` twice).

## 2026-11-25: experimental knobs

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | not timed |
| Commits | before `99b0ca2` (`perf`); after `34875ce` (`perf-exp-knobs`) |
| Method | object checksums of `make all profile` before and after; `make check` |

Lossy experiments need a way to run without forking the code. `NOMNOM_EXP_<NAME>=<value>` environment variables are read once in `nn_exec_model_open` (`src/model/exp.h`) into the model, and `build/profile` reads them the same way. The knob table is empty: each experiment adds its own entry. An unknown name, a malformed or out-of-range value, or a repeated name fails the open, so a typo cannot measure the baseline under the experiment's name. `nomnom bench`, `ppl` and `run` print the active knobs on stderr and their `--json` lines carry a `"knobs"` field; the profiler prints them under its header.

### Byte identity

With no knob set, the decode and prefill code is unchanged: of the 77 objects `make all profile` builds, `graph.o`, `prefill.o`, `rows.o` (library and profiling builds), `device.o`, `weights.o`, `ctx.o` and `kernels_src.o` are byte-identical. The objects that host the parser or print the knobs changed (`exec.o`, `nomnom.o`, `profile.o`, `cli.o`, `cmd_bench.o`, `cmd_ppl.o`, `cmd_run.o`), and `exp.o` is new. There is no offline metallib on this machine (`xcrun metal` is absent); the kernels compile at runtime from the unchanged `kernels_src.o` text.

### Quality

`make check` passes: 66 tests, none skipped (`t_exec_tiny` and `t_exec_real` included), 20 of 20 mutants killed, the ASan suite clean. `t_exp` covers the parser.

## 2026-11-25: KL divergence in `nomnom ppl`

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | AC Power, `powermode 2` (quality runs; nothing timed) |
| Commits | before `5ee006f` (`perf`); after `733fc39` (`perf-ppl-kl`) |
| Models | reference `~/models/inkling-2-mini-q4.nnq` (q4, NVFP4 unembedding, 14,709,796,611 B); test `~/models/inkling-2-mini-q4-unembed-mxfp8.nnq` (14,925,852,419 B, new: `nomnom convert ~/models/inkling-2-mini -o ... --unembed mxfp8`, 31 s) |
| Method | `nomnom ppl <model> bench/data/tour-du-monde-fr.txt --save-ref DIR --topk K` with the reference model, then `--kl DIR` with each model; prefill path (`--ctx 2048 --chunk 512`) |

Every lossy change needs a quality number finer than mean NLL. `nomnom ppl --save-ref DIR` stores the text's token ids and, per scored row, the log-sum-exp, the NLL and the top-K logits; `--kl DIR` runs the same windows and reports KL(ref ‖ new) over the stored top-K plus one tail bin (a lower bound on the full KL), its quantiles, top-1 agreement, and both runs' NLL, perplexity and top-1 accuracy.

### Checks

| Comparison | K | mean KL | median | p99 | max | same top-1 | mean tail mass | ΔNLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| q4 against itself | 64 | 0 | 0 | 0 | 0 | 100% | 0.0379 | 0 |
| MXFP8 unembedding against q4 | 64 | 0.00311 | 0.00217 | 0.0165 | 0.0714 | 97.57% | 0.0379 | -0.230% |
| same | 256 | 0.00368 | 0.00244 | 0.0187 | 0.0778 | 97.57% | 0.0117 | -0.230% |
| same | 1024 | 0.00396 | 0.00254 | 0.0203 | 0.0805 | 97.57% | 0.0024 | -0.230% |

The self-comparison is exactly zero (the log-probabilities are taken directly and the log-sum-exp is stored in f64). The MXFP8-unembedding file scores 1.89954 against q4's 1.90393 nats (-0.23%), matching the +0.18% to +0.33% the NVFP4 unembedding cost against MXFP8 on 2026-11-23; its KL against q4 is about 0.004 nats. With K = 64 the bound misses 21% of the K = 1024 value, with K = 256 7%; references for judging small changes use K = 1024 (41 MB for 5,175 rows; a save takes 18 s against 10.5 s for plain `ppl` on this text).

Plain `ppl` output is unchanged: `sampler-c.txt` gives mean NLL 0.530564, top-1 87.62% with both `99b0ca2` and this build.

### Quality

`make check` passes: 68 tests, none skipped, 20 of 20 mutants killed, ASan clean. `t_kl` checks the log-sum-exp and the KL bound with its tail term against numpy values, top-K ties against brute force, and the exact zero of a row against itself.

## 2026-11-25: evaluation corpus and q4 references

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | AC Power, `powermode 2` (quality runs; wall times below are for planning, not speed claims) |
| Commits | `36f2aa2` (`perf-eval-corpus`), engine numerics as at `99b0ca2` |
| Model | `~/models/inkling-2-mini-q4.nnq` (q4, NVFP4 unembedding) |
| Method | `tools/eval/make_chat_corpus.py` against `nomnom serve <model> --ctx 8192 --parallel 2`; `tools/eval/kl.sh save <model> prefill decode long` |

Every lossy change from here on is judged by KL against q4 on a fixed corpus (`docs/benchmarking.md` §7.1), kept outside git in `~/models/evals/`.

### Corpus

| Part | Source | Bytes |
|---|---|---:|
| English | first 18 KB of `origin-of-species.txt` | 17,872 |
| French | `tour-du-monde-fr.txt` | 18,253 |
| C | `sampler-c.txt` | 16,199 |
| Our code | first 8 KB of `src/model/graph.m` and of `apps/nomnom/serve.c` at `99b0ca2` | 15,194 |
| Chat | 20 conversations, 42 assistant turns sampled from q4 at temperature 1, seeds `1000 (i + 1) + t`, `max_tokens` 300, `reasoning_effort` none (36 of 42 turns stopped at the limit) | 21,312 |
| `short.txt` | the five joined | 88,838 B, 27,918 tokens |
| `long-origin.txt` | all of `origin-of-species.txt` | 145,357 B, 33,258 tokens |

### References (`~/models/evals/ref-q4-99b0ca2/`, top 1024 logits per row)

| Path | Command | Mean NLL | ppl | top-1 | wall s | size |
|---|---|---:|---:|---:|---:|---:|
| decode | `short.txt --ctx 2048 --chunk 1` | 1.39137 | 4.0203 | 71.42% | 499.6 | 219 MB |
| prefill | `short.txt --ctx 2048 --chunk 512` | 1.39143 | 4.0206 | 71.40% | 71.0 | 219 MB |
| long | `long-origin.txt --ctx 16384 --chunk 512` | 1.86487 | 6.4551 | 54.91% | 79.2 | 260 MB |

A decode-path KL pass over the corpus takes 8.3 minutes, a prefill-path pass 1.2 minutes.

### Noise between two correct paths

The prefill path scored against the decode reference: the same model and the same arithmetic up to f32 summation order.

| | mean KL | median | p90 | p99 | p99.9 | max | same top-1 | ΔNLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| prefill vs decode reference | 0.0112 | 0.00073 | 0.0137 | 0.122 | 1.62 | 9.44 | 97.41% | +0.005% |

The mean NLL agrees to 0.005%, but the KL is heavy-tailed: a reordered sum flips a bf16 rounding now and then, a router with near-tied 8th and 9th experts then picks another expert, and the KV and conv states carry the difference through the rest of the window (`docs/testing.md` §2.5). A KL bound of 0.002 for an "exact" change would be below what two correct implementations show; the tiers have to be set against this floor.

### Not done

The `toolcall` eval suite is blocked: `nomnom serve` refuses requests that define tools (`--ignore-tools` only drops them), so there is no tool-call output to score. Adding tool calling is server work, out of scope until after the demo.

## 2026-11-25: baseline and dispatch census

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | AC Power, `powermode 2`, no thermal or performance warning (`pmset -g therm`) before or after |
| Commits | `7912d22` (`perf`; decode and prefill code as at `99b0ca2`), profiler census `5248acf` (`perf-census`); `make check` passes (68 tests, 20 of 20 mutants killed) |
| Model | `~/models/inkling-2-mini-q4.nnq` (q4, NVFP4 unembedding) |
| Method | `nomnom bench <model> --reps 3` twice; `build/profile <model> --bw 260 --pos 64,4000,12000 --tokens 16 --warmup 4 --reps 3`; `nomnom bench <model> --prompt-tokens 10000 --decode 8 --reps 1` twice; all under the GPU lock, 05:19-05:22 |

The reference every later task compares to. `build/profile` now counts the dispatches of one split decode step per position, by group and by pipeline (kernel name and function constants).

### Scoreboard

| ID | Metric | Value |
|---|---|---|
| SB1 | tg128 | 64.67, 64.62 tok/s (medians of 3) |
| SB2 | decode at 12k positions, GPU as shipped | 18.71 ms, 53.5 tok/s |
| SB3 | pp512 | 576.4, 575.2 tok/s |
| SB4 | 10k-prompt TTFT | 19.52, 19.52 s (512.3 tok/s) |
| SB5 | byte floor / shipped GPU time at position 64 | 10.73 / 15.60 ms = 68.8% |

Shipped GPU time at positions 68-99 is 15.60 ms, against a best of 14.86 ms on 2026-11-24 (`99b0ca2`, same code, best of three rounds). A `powermetrics` sample during `nomnom bench --decode 512` (100 ms interval, 120 samples) shows 109 samples at 1,578 MHz, the top GPU state, and the rest idle at 338 MHz: decode runs at full clock, and the difference is run-to-run spread, which later comparisons handle by alternating builds.

### Dispatches per token

543 at position 64, 575 past 1,024 positions (the 8 global visits switch from `attn_fused` to five split-K kernels).

| Group | dispatches | ms/token at 64 | us per dispatch | floor / ms |
|---|---:|---:|---:|---:|
| attn_res (+norm): `attn_res` 98, `rmsnorm_w` 57 | 155 | 1.283 | 8.3 | 1% |
| message gates: `msg_gate_down_q`, `msg_gate_out_q` | 96 | 0.707 | 7.4 | 17% |
| q/k/v projections: `gemv_seg_nvfp4` | 48 | 2.497 | 52.0 | 83% |
| attention: `attn_fused` | 48 | 0.919 | 19.1 | 8% |
| wo + conv: `gemv_seg_nvfp4` | 48 | 1.092 | 22.8 | 67% |
| router | 48 | 0.461 | 9.6 | 24% |
| moe w13 + act | 48 | 4.785 | 99.7 | 92% |
| moe w2 + acc | 48 | 2.655 | 55.3 | 83% |
| unembed + softcap | 1 | 1.021 | 1021 | 98% |
| embed + norm, argmax | 3 | 0.018 | | |

At 12k positions local attention costs 2.068 ms (40 dispatches, 51.7 us each) and the split-K global attention 1.858 ms (40 dispatches).

### Reading the result

- The latency-bound groups (AttnRes and its norms, message gates, router, local attention) take 3.37 ms per token at position 64 and 4.5 ms at 12k for 23 MB of reads. AttnRes alone is 155 dispatches at about 8 us each, the largest single target (K1).
- The streaming groups run at 83-98% of the 260 GB/s floor except `wo` (67%, a 4 MB matrix per visit) and the message gates and router (small matrices).
- The prefill chunk at position 0 is 887.8 ms (576.7 tok/s), with the expert GEMMs at 5.4-5.6 TFLOP/s.

## 2026-11-25: hardware probes (cache, access pattern, weight decoders)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | AC Power, `powermode 2`, no thermal or performance warning before or after |
| Commits | `be846c1` (`perf-hw-probes`) |
| Method | `build/cacheprobe`, `build/gatherprobe`, `build/aluprobe --check` then `build/aluprobe`, each alone under the GPU lock; `powermetrics --samplers gpu_power -i 100` during `nomnom bench` |

Before more kernel work, what the memory system and the ALUs allow at batch 1. Full tables and the published facts they test are in `docs/apple-silicon.md` (§10 measured, §1-8 published with citations).

### Results

- **Caches.** A first level of about 180 KB per core (58 ns), far beyond the published 8 KB L1, consistent with Dynamic Caching; a GPU L2 of about 6-8 MB (110-180 ns, 1.4-2.2 TB/s); the SLC between 8 and about 24 MB (731 GB/s at 8 MB down to 284 at 22.6 MB); DRAM at 254-266 GB/s and 340 ns, 453 ns at 512 MB.
- **Scattered expert-sized chunks cost nothing.** 16 x 4.48 MB chunks at random 16 KB-aligned offsets across 12.9 GB: 0.97x the time of the same bytes back to back; 2.99 MB chunks 1.00x; chunk start alignment (16 KB, +4 KB, +256 B) no effect. One 1 GiB stream: 266.9 GB/s.
- **Dispatch ramp.** Ten dispatches on distinct regions in one command buffer: 92 GB/s at 0.26 MB each, 221 at 1 MB, 214-215 at 2-4 MB, 247 at 16.8 MB, 260 from 32 MB. A 4 MB dispatch loses about 3.4 us to the ramp.
- **Clock.** Decode runs at 1,578 MHz, the top state.
- **Weight decode.** In a GEMV of K = 2304 (2 rows per simdgroup), NVFP4 streams at 269.6 GB/s from DRAM (479 Gweights/s) and reaches only 506 Gweights/s from the L2: at 4.5 bits it is at the bandwidth and the instruction limit together. Every lower-bit decoder tried is instruction-bound below that: 3-bit uniform 395, 3-bit table 440, 2-bit uniform 393, 4-d vector codebook at 2.5 bits 469, bitshift trellis (QTIP 1MAD) 194 Gweights/s.

### Decisions

- **K9 (expert layout): dropped.** Scattered chunks lose under 3% against sequential reads, the plan's bar.
- **K5 (persistent-threads GEMV)** has a target: dispatches of 2-8 MB stream at 214-234 GB/s against 260-267 for long ones; `wo` (4 MB per visit, 67% of floor in the profile) is one.
- **Phase L formats need a cheaper inner loop, not just fewer bits.** At batch 1 a format is bandwidth-bound only if it decodes and multiplies at 260 GB/s x 8 / bits: 594 Gweights/s at 3.5 bits, 832 at 2.5. None of the decoders here reach NVFP4's 479, so a 2.5-bit uniform code with this loop would decode no faster than NVFP4. L5 and L6 should start from the 4-d vector codebook (four weights per lookup) and 3-bit tables, with half-precision products (e2m1 or small codes times bf16 activations fit exactly in half) to cut the instructions per weight. The trellis code is out.

### What did not help

- The first `aluprobe` measured ALU pipe throughput and co-issue with FMA chains; it reported 25.8 T FP32 FMA/s, six times the 4.04 T lane-operations/s of 20 cores x 128 lanes x 1,578 MHz, so the compiler folded the loop-invariant chains. That part was removed; the decoder table answers the question it was for.
- The gather probe's single-dispatch column re-reads the same region across repetitions and hits the L2 and SLC below about 16 MB; only the ten-distinct-regions column is used.

Not done in this round: H4 (CPU, SLC and GPU interaction), H5 (Metal 4 barriers), H6 beyond the clock sample, H7 (counters), H8-H12; they follow in the plan's order.

## 2026-11-25: quality of the MLX and llama.cpp 4-bit builds, and the quality tiers

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | AC Power, `powermode 2` (quality runs, nothing timed) |
| Commits | `1ed1ef0` (`perf-evals`): `tools/eval/mlx_ppl.py`, `tools/eval/llama_kl.py`; tiers in `f116952` |
| Models | q4 reference `~/models/inkling-2-mini-q4.nnq`; MLX `mlx-community/Inkling-2-Mini-4bit` (`~/models/inkling-2-mini-mlx-4bit`, 4 shards, 16 GB, mlx-lm 0.32.3.dev28 from PR 2086); llama.cpp `ggml-org/Inkling-2-Mini-GGUF` IQ4_NL (`~/models/inkling-2-mini-gguf/Inkling-2-Mini-IQ4_NL.gguf`, 17,627,940,768 B), llama.cpp `1f8baae` |
| Method | Against the q4 prefill reference (`~/models/evals/ref-q4-99b0ca2/prefill`, `short.txt`, windows of 2048, top 1024 per row). MLX: `~/src/mlx-pr2086/bin/python tools/eval/mlx_ppl.py --model ~/models/inkling-2-mini-mlx-4bit --ref .../prefill`, one forward pass per window on the reference's own token ids. llama.cpp: `llama-perplexity -m <gguf> -f short.txt -c 2048 -b 512 -ub 512 -ngl 99 --kl-divergence-base FILE` with `iogpu.wired_limit_mb=21504` (`sudo -n`, restored to 0 by a trap; at the default limit the 1.6 GB all-logits buffer does not fit beside the 17.6 GB model), then `python3 tools/eval/llama_kl.py --logits FILE --ref .../prefill` |

Before setting quality budgets we need to know how far the 4-bit builds we compare against sit from q4.

### Results

| Build | rows | mean KL | median | p99 | p99.9 | max | same top-1 | NLL | ΔNLL vs q4 | top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| q4, decode path vs the prefill reference | 27,904 | 0.0112 | 0.00073 | 0.122 | 1.62 | 9.44 | 97.41% | 1.39143 | +0.005% | 71.40% |
| MLX 4-bit | 27,904 | 0.0521 | 0.00875 | 0.602 | 3.44 | 10.11 | 93.24% | 1.39350 | +0.149% | 71.48% |
| llama.cpp IQ4_NL (second half of each window; chat windows excluded) | 11,253 | 0.0241 | 0.00306 | 0.240 | 0.789 | 4.51 | 95.08% | 1.01679 | -0.688% | 75.79% |

- MLX's tokenizer gives the reference's ids for the whole corpus; it scores the same 27,904 rows. It is 0.15% worse than q4 by NLL and about five times the reorder-noise KL away.
- llama.cpp tokenizes the special-token strings of the chat conversations as plain text (14 chunks against our 13 windows), so its last two corpus windows and the partial one do not line up and are skipped; and `llama-perplexity` only writes the second half of each window. On the 11,253 rows that match, IQ4_NL (5.3 bits per parameter against q4's 4.5) is 0.69% better than q4 by NLL; its reference NLL on those rows is 1.02384, lower than the corpus mean because the chat windows are out.
- So q4 sits between the two: better than MLX's 4-bit build by 0.15% NLL, worse than llama.cpp's IQ4_NL by 0.7%. A "faster at equal quality" claim against MLX holds for q4 and for anything within MLX's +0.15%.

### Tiers (`docs/benchmarking.md` §7.3)

| Tier | mean KL | p99 KL | same top-1 | ΔNLL | evals |
|---|---:|---:|---:|---:|---|
| exact | 0, or ≤ 0.015 for a change that only reorders f32 sums | ≤ 0.15 | ≥ 97% | within ±0.05% | unchanged |
| balanced | ≤ 0.03 | ≤ 0.35 | ≥ 95% | ≤ +0.15% | within run-to-run noise or 1 point per suite |
| turbo | ≤ 0.08 | ≤ 1.0 | ≥ 92% | ≤ +1.0% | at most 2 points down per suite |

The plan's proposal had an exact bound of 0.002 (below what two correct paths show between themselves), and NLL budgets of +1% and +3% (looser than the gap to MLX). The exact tier is set on the measured reorder noise, balanced keeps the NLL within MLX 4-bit's own gap, and turbo allows about MLX's KL distance from q4.

### Not done

- Q3's evals through `mlx_lm.server`: at MLX's 25 tok/s a full battery takes about four hours; not run. Turbo's "never below MLX's eval scores" rule is replaced by "at most 2 points down per suite" until it is.
- KL of llama.cpp on the chat windows: needs llama.cpp to parse special tokens in the scored text, which `llama-perplexity` does not.

## 2026-11-25: task evals, q4 baseline

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | AC Power, `powermode 2` (not a speed measurement) |
| Commits | engine `614e70c` (`perf`); harness `2478d0c` (`perf-evals`) |
| Model | `~/models/inkling-2-mini-q4.nnq` |
| Method | `build/nomnom serve <model> --port 8091 --ctx 32768 --parallel 1`, then `.venv/bin/python tools/eval/run_evals.py --url http://127.0.0.1:8091 --suites gsm8k,humaneval,mmlu,ifeval,needle --label q4-614e70c-run1`; a second run with `--limit 60` to check determinism |

The battery that catches reasoning and code damage KL can understate (`docs/benchmarking.md` §7.2). Greedy decoding, one request at a time, `reasoning_effort` none.

### Baseline

| Suite | items | accuracy | replies cut at `max_tokens` (all scored wrong) | wall s |
|---|---:|---:|---:|---:|
| GSM8K (first 200) | 200 | 96.0% | 4 of 1536 | 1141 |
| HumanEval | 164 | 87.8% | 9 of 2048 | 1900 |
| MMLU (500, seed 1234) | 500 | 73.4% | 113 of 512 | 2255 |
| IFEval (100) | 100 | 88.0% | 11 of 2048 | 1513 |
| needle (4k/12k/30k x 10/50/90%) | 9 | 8 / 9 | 1 of 512 (12k, depth 10) | 336 |

About two hours per full run. Even at `reasoning_effort` none the model opens most replies with reasoning; MMLU's 512-token limit cuts 23% of its replies, so its score understates the model's MMLU accuracy. The battery compares builds under the same limits, which is its purpose; raising MMLU to 2048 would add about 40 minutes per run.

### Determinism

The second run (first 60 items of each suite, all 9 needles) reproduced every reply of the first run character for character: 249 of 249 identical texts and scores. Run-to-run noise is zero; differences between builds come only from their numerics, and a single reordered sum can flip a greedy continuation, so a comparison reports the items that flipped in each direction (`run_evals.py --compare`) as well as the scores.

### Limits found while building it

- An earlier run with lower limits (16 tokens for MMLU, 32 for needle, 768 for GSM8K and HumanEval, 1024 for IFEval) scored MMLU and needle 0%: the reasoning section used up every reply. The limits above replace them.
- The tool-call suite is not in the battery: `nomnom serve` refuses requests that define tools.

## 2026-11-25: routing statistics

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | AC Power, `powermode 2` (a trace run; nothing timed) |
| Commits | `295e536` (`perf-routes`): `build/routes_dump`, `tools/eval/routes.py` |
| Model | `~/models/inkling-2-mini-q4.nnq` |
| Method | `build/routes_dump <model> ~/models/evals/routes/short --text ~/models/evals/corpus/short.txt --tokens 28000 --window 2048` (every corpus token through the decode graph with the trace on, windows from an empty context; 18.1 ms per token), then `python3 tools/eval/routes.py ~/models/evals/routes/short --json ...` |

Before pruning experts we need to know how the router spreads its weight. 27,918 tokens, 1,340,064 visits.

### Weight profile

Mean normalized weight of the k-th largest selected expert:

| group | w1 | w2 | w3 | w4 | w5 | w6 | w7 | w8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 0.238 | 0.174 | 0.139 | 0.116 | 0.100 | 0.088 | 0.078 | 0.067 |
| layers 0-5 | 0.299 | 0.192 | 0.134 | 0.103 | 0.084 | 0.072 | 0.063 | 0.055 |
| loop pass 1 | 0.214 | 0.168 | 0.140 | 0.121 | 0.106 | 0.095 | 0.084 | 0.073 |
| loop pass 2 | 0.213 | 0.168 | 0.140 | 0.121 | 0.106 | 0.095 | 0.084 | 0.074 |
| loop pass 3 | 0.227 | 0.172 | 0.140 | 0.119 | 0.103 | 0.091 | 0.080 | 0.069 |
| layers 18-23 | 0.294 | 0.187 | 0.136 | 0.107 | 0.087 | 0.074 | 0.063 | 0.053 |

The top 6 hold 85.5% of the mass on average (10th percentile 80.9%), the top 7 93.3%. The loop layers spread their weight most evenly (w8 / w1 between 0.28 and 0.41 per layer); layers 0-5 and 18-23 are more peaked (0.18-0.27).

### Pruning policies (counting only)

| policy | experts kept per visit | mean dropped mass | p99 dropped | visits that drop |
|---|---:|---:|---:|---:|
| relative, w < 0.05 w1 | 7.97 | 0.05% | 1.7% | 1.3% |
| relative, w < 0.1 w1 | 7.86 | 0.45% | 13.0% | 5.8% |
| absolute, w < 0.05 | 7.63 | 1.4% | 15.3% | 18.9% |
| relative, w < 0.2 w1 | 7.35 | 3.2% | 34.6% | 22.6% |
| fixed top 7 | 7.00 | 6.7% | 10.4% | 100% |
| mass ≥ 0.9 | 6.87 | 7.1% | 9.9% | 97.4% |
| relative, w < 0.3 w1 | 6.54 | 9.1% | 50.5% | 46.8% |
| absolute, w < 0.08 | 6.28 | 10.5% | 32.7% | 71.7% |
| fixed top 6 | 6.00 | 14.5% | 21.4% | 100% |
| mass ≥ 0.8 | 5.73 | 15.9% | 19.9% | 100% |

One expert fewer per visit is 48 x 4.48 MB = 215 MB per token, about 0.83 ms at 260 GB/s.

### Other findings

- **The 8th choice is often a coin flip.** The sigmoid scores of the 8th and 9th ranked experts are within 0.01 in 41% of visits (63% in layers 0-5); mean gap 0.018 (ranked by s alone; the engine ranks by s + bias).
- **Loop passes reuse experts.** For the same token and loop layer, pass 2 selects 4.84 of pass 1's 8 experts on average (Jaccard 0.46; passes 2-3 0.44, 1-3 0.34); layer 16 reuses most (5.9), layer 17 least (3.8). A prefetch of the next pass's experts would be right about 60% of the time.
- **Co-selection is spread out.** Per layer, the most frequent 1% of expert pairs account for 10-18% of pair occurrences: an expert layout by co-selection (K9, already dropped) would not have found strong clusters.

### Reading the result

Weight-threshold policies prune little at small loss (relative 0.1 drops 0.14 experts per visit); the larger savings need fixed counts or mass prefixes that drop 7-16% of the routing weight. Their quality is the question for L2: the candidates to sweep are absolute 0.05, relative 0.2 and 0.3, top 7, mass 0.9, absolute 0.08, top 6 and mass 0.8, with and without renormalization.

## 2026-11-25: AttnRes folding and batched message gates, upper bounds (K1, K2 killed)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | AC Power, `powermode 2`, no thermal or performance warning before or after (09:37-09:48) |
| Commits | `614e70c` (`perf`) with throwaway changes in a scratch worktree (not committed): `K1_SKIP_A` / `K1_SKIP_B` skip the AttnRes (+ norm) dispatch of the attention input / MLP input of the 24 visits that have no message gates; `K2_SKIP_M` builds `msg_gate_down_q` to sum only the x half of K |
| Method | `build/profile <model> --bw 260 --pos 64,2000 --tokens 16 --warmup 4 --reps 3` per setting, two rounds, each round base, A+B, K2, A, B, base |

Folding AttnRes into its consumers (K1) and computing the message half of the gates once per pass (K2) were each estimated to save 0.15-1.0 ms per token. Before writing the kernels, these runs measure the most either could save: the skipped work gives wrong logits but the same dispatch pattern otherwise, and no fold or batching can beat not doing the work at all.

### Results (GPU ms per token as shipped)

| Setting | positions 68-99 | positions 2004-2035 |
|---|---|---|
| base (4 runs) | 15.513, 15.681, 15.321, 15.624 | 17.330, 17.452, 17.414, 17.472 |
| skip AttnRes at both sites (47 dispatches) | 15.211, 15.130 | 16.982, 17.071 |
| skip the attention-input site (23) | 15.436, 15.392 | 17.173, 17.329 |
| skip the MLP-input site (24) | 15.480, 15.356 | 17.534, 17.287 |
| down projection over the x half only (24 visits) | 15.751, 15.639 | 17.435, 17.275 |

### Reading the result

- **K1 killed.** Removing the 47 AttnRes dispatches of the first two sites saves 0.40 ms. A fold does not remove that work: each consumer threadgroup must still run AttnRes's chain of dependent phases (two passes over up to five sources, two reductions, a norm) before its first dot product. What a fold saves is the launch, about 0.4 us each in the decode stream (2026-11-24), and whatever of the prologue overlaps the consumer's weight loads. The router's GEMV is itself latency-bound, so the MLP site has nothing to overlap with (its whole dispatch is worth 0.02-0.15 ms here); the q/k/v site is worth 0.15-0.18 ms at most, of which a prologue that still sits in front of the dots keeps a fraction. The bar after the first two sites was 0.15 ms; the fold cannot reach it.
- **K2 killed.** With the message half of `Down` skipped entirely, the message-gates group does not get faster: `msg_gate_down_q` is bound by its norm reduction, its K loop of about two iterations per thread and its final reduction, not by the half of K it would no longer read. A batched launch per pass would add work on top. The bar was 0.1 ms.
- The skip-both setting is the nearest thing to an AttnRes cost in the shipped graph: 8.4 us per dispatch, close to the census's 8.3 us average for the group.

## 2026-11-25: local attention at full windows (K3 killed)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | AC Power, `powermode 2`, no thermal or performance warning before or after (12:07-12:15) |
| Commits | base `99b0ca2`-equivalent decode (`../nomnom-base`, `build/profile`); variant on `perf-attn-local` (not merged): `attn_fused`'s logits with `NN_FC_AF_QL` lanes per key row below 16, chosen per visit when it attends at least 512 keys |
| Method | `build/profile <model> --bw 260 --pos 64,4000,12000 --tokens 16 --warmup 4 --reps 3`, two rounds of base, L=2, L=4, L=8, control (variant build, never switching), base |

`attn_fused` costs 2.26 ms per token past 1,024 positions: 40 local visits at about 56 us each, one threadgroup per kv head on 8 of the 20 cores. Its logit phase gives each key row to 16 lanes and adds their parts with four rounds of shuffles per head; with fewer lanes per row each lane sums more dimensions and fewer shuffles are needed.

### Kernel alone (`t_attn_fused --bench`, us per visit, two rounds)

| keys | L=16 (shipped) | L=8 | L=4 | L=2 | L=1 |
|---|---:|---:|---:|---:|---:|
| 64 | 25.5, 10.2 | 22.5, 10.4 | 26.2, 11.4 | 25.3, 14.8 | 28.4, 14.2 |
| 1024 local | 62.9, 38.3 | 50.1, 34.0 | 48.0, 33.4 | 43.3, 33.7 | 43.1, 31.6 |

### In the decode (local attention group, ms per token at 12k positions)

| build | runs |
|---|---|
| base | 2.264, 2.269, 2.241, 2.262 |
| L=2 from 512 keys | 2.163, 2.208 |
| L=4 | 2.303, 2.301 |
| L=8 | 2.301, 2.322 |
| control | 2.326, 2.259 |

The best variant saves about 0.07 ms per token at 12k positions. The bar was 0.3 ms. Outputs stayed within the attention tests (`t_attn_fused` runs every case with both layouts; `t_rows` keeps `attn_rows` bit-identical to `attn_fused`; `t_exec_tiny` passes).

### What did not help

- **Fewer lanes per key row.** 5-7 us per visit alone at 1,024 cold keys, 1.5-2.5 us in the decode, and slower at short windows (hence the switch at 512 keys).
- **The relative bias computed by the lane that writes the key's logits**, removing the bias phase and its barrier: slower everywhere, attention 0.96 -> 1.37 ms per token at position 64. One lane per key then runs 16 strided `proj` loads and 48 FMAs per key serially, where the separate phase spreads them over 512 threads.
- The kernel-alone numbers overstate the gain: the decode's local keys are mostly cache-resident and the phases' chain, not the logits' arithmetic, sets the time.

### Not tried

Spreading one visit over 2-3 threadgroups (the plan's variant B) needs threadgroups that wait for each other, which is safe only if they are co-resident; K6 step 1 measures that first. The simdgroup-matrix logits (variant A) were not built: a layout change of the same phase gave 3% of the attention time.

## 2026-11-25: CPU-SLC-GPU interaction and dispatch costs (H4, H5; K7 and K8 dropped)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | AC Power, `powermode 2`, no thermal or performance warning |
| Commits | `9a4b884` (`perf-hw-probes2`) |
| Method | `build/dispatchprobe` and `build/slcprobe`, each alone under the GPU lock; tables in `docs/apple-silicon.md` §10.5-10.6 |

These two probes decide whether a CPU thread prefetching weights into the SLC (K7) and a Metal 4 encoder overlapping weight streaming with latency-bound kernels (K8) are worth building.

### Results

- **Barriers.** A chain of dependent dispatches costs 1.22 us per tiny dispatch and 27.59 us per latency-bound one in Metal 3's serial encoder, and exactly the same with a Metal 4 `MTL4ComputeCommandEncoder` and intra-pass barriers. The concurrent Metal 3 encoder with buffer barriers is slower (1.39, 28.75 us).
- **Overlap.** An 8 MB stream and a latency-bound kernel dispatched together with no barrier take 76.7 us per pair (Metal 3 concurrent) and 80.1 us (Metal 4) against 66.0 and 64.7 us one after the other: 16-24% slower than the sum.
- **CPU-warmed lines.** After a P-core reads a buffer, the GPU reads it at 155-186 GB/s for 2-8 MB, slower than after eviction (182-234), and faster only at 16-32 MB (279-305 against 249-251).
- **Progress visibility.** A spinning CPU sees 1-2 of 64 per-dispatch progress stores before the command buffer completes; `MTLSharedEvent` wakes a waiting CPU 47 us after the GPU ends.
- **Interference.** CPU threads streaming memory take bandwidth from the GPU: 239 GB/s alone, 162 GB/s beside 10 P-cores reading 101 GB/s.

### Decisions

- **K8 (Metal 4 encoder for decode): dropped.** Its premise was a barrier at most 0.2 us and real overlap of streaming with latency-bound work; the barrier costs what the serial encoder already does and the overlap is negative.
- **K7 (CPU prefetch into the SLC): dropped.** It needed a GPU speedup from CPU-warmed lines and progress visibility under 10 us. The speedup exists only for 16-32 MB regions and is negative for the 4-11 MB per-visit regions a prefetch would target, the CPU cannot see the GPU's progress, and its own traffic slows the GPU's.

## 2026-11-25: a cheaper unembedding with exact rerank, recall analysis (L4 blocked)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | AC Power, `powermode 2` for the dump; the analysis runs on the CPU |
| Commits | `routes_dump --y` and `tools/eval/unembed_proxy.py` (`perf-unembed-proxy`) |
| Method | `build/routes_dump <model> ~/models/evals/routes/ytok --text ~/models/evals/corpus/short.txt --tokens 4096 --window 2048 --y`, then `.venv/bin/python tools/eval/unembed_proxy.py --y ..._y.npy --nnq <model> --n 2048` (exact logits from the dequantized NVFP4 unembedding; proxies built from the same matrix) |

The unembedding reads 259 MB per token and takes 1.02 ms at 98% of its byte floor. If a cheap proxy finds the true top tokens, the exact rows are needed only for a few candidates.

### Recall on 2,048 real final states

| proxy | MB | proxy top-1 = true top-1 | true top-1 within the proxy's top 16 / 64 / 1024 | true top-64 within the proxy's top 256 / 1024 |
|---|---:|---:|---:|---:|
| 2-bit, scale per 16 | 144 | 89.9% | 100 / 100 / 100% | 99.8 / 100% |
| 3-bit | 202 | 95.8% | 100 / 100 / 100% | 100 / 100% |
| 4-bit uniform | 259 | 97.4% | 100 / 100 / 100% | 100 / 100% |
| rank 128 | 52 | 7.0% | 30.5 / 49.5 / 86.9% | 50.2 / 73.8% |
| rank 512 | 207 | 18.4% | 66.1 / 83.2 / 96.6% | 71.6 / 90.7% |

A 2-bit proxy with exact NVFP4 scoring of its top 16-64 rows would always pick the true top token (the bar was 99.9% at K = 1024). Low-rank proxies fail: the unembedding is close to full rank (a rank-1024 approximation still has a relative Frobenius error of 0.66).

### Why blocked

The saving needs the proxy GEMV to run near its own byte floor: 144 MB in 0.55 ms instead of 259 MB in 1.02 ms. The decoder probe (2026-11-25, hardware probes) found every low-bit decoder in a GEMV instruction-bound at or below NVFP4's rate: 2-bit codes at 393 Gweights/s, which is 1.17 ms for the unembedding's 461 M weights, slower than NVFP4 today. L4, like the low-bit expert formats of L6-L7, waits on a cheaper decode-and-dot inner loop (products in half, several weights per instruction). With such a loop the projected saving is 0.4-0.5 ms per token, close to the plan's 0.5 ms bar.

## 2026-11-25: dynamic expert count (L2)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | quality runs: AC Power, `powermode 2`; speed runs: AC Power, `powermode 2`, no thermal or performance warning at the start; the last speed round lost AC power at 13:43 and its runs after the switch are discarded (below) |
| Commits | `perf-topk`: router pruning `NN_FC_ROUTE_PRUNE` and the `NOMNOM_EXP_TOPK*` knobs; speed rounds at `172bee3` (both pruned tiles plain), `fa02270` (w13 and w2 tiles shrunk), `0bfd7dc` (w13 tiles shrunk, as committed) |
| Model | `~/models/inkling-2-mini-q4.nnq` |
| Method | Quality: `NOMNOM_EXP_... tools/eval/kl.sh cmp <model> decode` against the q4 decode references (27,904 rows). Speed: `nomnom bench <model> --reps 3` and `build/profile <model> --bw 260 --pos 64,12000 --tokens 16 --warmup 4 --reps 3`, each policy alternating with plain q4, two rounds |

The routing statistics (same day) show the router's weight is flat: one expert fewer per visit is 215 MB per token. The router can now drop selected experts by a fixed count, a weight relative to the visit's largest, an absolute weight, or a mass prefix; dropped slots get id -1 and weight 0 and the expert kernels skip them before loading anything (decode and prefill; multi-row steps refuse the knobs).

### Quality, decode path

| policy | experts per visit (text) | mean KL | p99 KL | same top-1 | ΔNLL | tier |
|---|---:|---:|---:|---:|---:|---|
| `TOPK_MIN_ABS=0.05` | 7.63 | 0.0172 | 0.180 | 96.79% | -0.083% | balanced |
| `TOPK_MIN_W=0.2` | 7.35 | 0.0229 | 0.277 | 95.95% | -0.320% | balanced |
| `TOPK=7` | 7.00 | 0.0262 | 0.287 | 95.37% | +0.542% | turbo |
| `TOPK_MASS=0.9` | 6.87 | 0.0283 | 0.340 | 95.39% | +0.364% | turbo |
| `TOPK_MIN_W=0.3` | 6.54 | 0.0441 | 0.514 | 94.18% | +0.358% | turbo |
| `TOPK_MIN_ABS=0.08` | 6.28 | 0.0426 | 0.539 | 94.21% | +0.804% | turbo |
| `TOPK=6` | 6.00 | 0.0462 | 0.635 | 93.74% | +1.214% | none |
| `TOPK_MASS=0.8` | 5.73 | 0.0507 | 0.687 | 93.06% | +1.758% | none |
| `TOPK=6 TOPK_RENORM=1` | 6.00 | 0.0590 | 0.806 | 92.98% | +2.377% | none |
| `TOPK_MASS=0.9 TOPK_RENORM=1` | 6.87 | 0.0333 | 0.432 | 94.84% | +0.957% | turbo |

Weight thresholds beat fixed counts and mass prefixes at the same expert count, and the two mildest lower the NLL: the low-weight tail experts add more noise than signal on this corpus. Renormalizing the kept weights always hurts.

### Speed

`nomnom bench` and `build/profile` feed synthetic token ids, on which the router is more peaked than on text: the same policies keep 6.42 (`MIN_W=0.2`), 5.08 (`MIN_W=0.3`) and 5.19 (`MIN_ABS=0.08`) experts per visit there, against 7.35, 6.54 and 6.28 on the corpus.

tg128 tok/s, best rounds as committed (`0bfd7dc`, AC, 13:33-13:42):

| policy | tg128 | GPU ms at 64 | GPU ms at 12k | w13 + w2 ms at 64 |
|---|---|---|---|---|
| q4 | 64.02, 63.31, 62.76, 65.26, 65.66 | 14.82-15.87 | 18.20-18.98 | 4.80-5.29 + 2.62-2.88 |
| `TOPK_MIN_W=0.2` | 66.55, 66.19 | 14.92, 15.27 | 17.96, 18.21 | 4.66 + 2.59 |
| `TOPK_MIN_W=0.3` | 70.64, 71.89 | 14.39, 14.19 | 17.46, 17.07 | 4.10 + 2.28 |
| `TOPK_MIN_ABS=0.08` | 71.6 | 13.80 | 17.62 | 3.99 + 2.21 |

The second round's last two runs (q4 45.62, `MIN_ABS=0.08` 48.4 tok/s) ran after the switch to battery and are left out.

### What did not help, and why the gain is smaller than the bytes

- Dropping three experts per visit saves 0.75 ms (first round, `172bee3`), not the 2.5 ms their bytes take at 260 GB/s. The expert kernels lose bandwidth as their work shrinks: w13 went from 1,147 MB in 4.92 ms (233 GB/s) to 729 MB in 4.26 ms (171 GB/s) at 5 experts. With fewer experts all of a dispatch's threadgroups fit in one wave, and its time approaches one threadgroup's latency rather than its bytes.
- Smaller w2 tiles (4 rows per threadgroup instead of 8): w2 slower, 2.32 -> 3.00 ms at 5 experts; each 256-thread threadgroup carries a barrier and a slot sum, and twice as many cost more than the parallelism gives. Reverted.
- Smaller w13 tiles (64-thread threadgroups of 16 rows under pruning, kept): w13 4.26 -> 4.08 ms at 5 experts.
- `TOPK_MIN_ABS=0.05` (7.31 experts on synthetic ids) is no faster than q4: one pruned slot per visit on average saves less than the variance of its dispatch.

### Reading the result

Balanced pruning (`TOPK_MIN_W=0.2`) is 2-3% faster, turbo (`TOPK_MIN_W=0.3`, `TOPK_MIN_ABS=0.08`) 9-12%, on synthetic tokens. The quality is better than the byte savings suggest; the speed is worse, held back by the expert kernels' fixed cost once fewer than 8 experts run. The task evals of the finalists did not finish on battery and are still to run; until then the knobs stay off by default, as every lossy setting does.

## 2026-11-25: fewer loop passes (L9, measurement only)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | AC Power, `powermode 2` (quality runs, nothing timed) |
| Commits | `c8c7718` (`perf-passes`, not merged): knob `NOMNOM_EXP_PASSES=1\|2\|3`, Python reference `--passes`, GPU test `t_exp_passes` |
| Model | `~/models/inkling-2-mini-q4.nnq` |
| Method | `NOMNOM_EXP_PASSES=<p> tools/eval/kl.sh cmp <model> decode` against the q4 decode references (27,904 rows) |

Layers 6-17 run three times per token. With 2 passes the third pass (visits 30-41) is skipped and the suffix reads pass 2's state; with 1 pass the second and third are skipped. The GPU test matches the Python reference with the same option within the existing noise bound, and `PASSES=3` is bit-identical to the default.

| passes | visits | mean KL | p99 KL | same top-1 | ΔNLL |
|---:|---:|---:|---:|---:|---:|
| 3 (q4) | 48 | 0 | 0 | 100% | 0 |
| 2 | 36 | 0.766 | 5.93 | 69.99% | +40.19% |
| 1 | 24 | 0.980 | 5.50 | 64.29% | +54.96% |

### Reading the result

- Far outside every tier (turbo allows ΔNLL +1%): the checkpoint was trained with a fixed three-pass loop, and dropping a pass is not a quality knob.
- As a self-drafter (S5) a 2-pass model costs about 36/48 of a step and agrees with the full model's top-1 on 70% of tokens, so its expected accepted length per draft step is too short to pay for the drafts. S5 stays open only for the fewer-experts variant.
- The knob stays on `perf-passes` and is not merged: nothing ships with it, and its traces leave the skipped visits' rows stale (`bench/routes`, `bench/mtp/dump`, the profile census), which a merged knob would have to handle.

## 2026-11-25: persistent-threads GEMV for q/k/v and wo (K5, killed)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | AC Power, `powermode 2`, no thermal or performance warning; every run started after 60 s without a test process and was repeated if one appeared |
| Commits | `perf-gemv-persist` (not merged): `NN_FC_SEG_PERSIST`, knobs `NOMNOM_EXP_GEMV_PERSIST=1\|2\|3`, `NOMNOM_EXP_GEMV_TGS=n` |
| Model | `~/models/inkling-2-mini-q4.nnq` |
| Method | `build/profile <model> --bw 260 --pos 64,12000 --tokens 16 --warmup 4 --reps 3`, q4 and the three variants alternating, two rounds; then `--pos 64` with variant 2 at 80, 40 and 20 threadgroups between two q4 runs |

The census put `wo` (4 MB per visit) at 67% of its byte floor, and a probe showed 2-8 MB dispatches ramp up slowly. The variants launch a fixed number of threadgroups (cores x 8 = 160 by default, capped at the tile count) that loop over the row tiles: (1) round-robin, (2) contiguous chunks, (3) an atomic work counter. Outputs are bit-identical to the current kernel (`t_gemv_seg`, 216 bitwise comparisons; `t_exec_tiny` passes with each variant).

| setting | GPU ms at 64 | GPU ms at 12k | wo ms at 64 | q/k/v ms at 64 |
|---|---|---|---|---|
| q4 | 14.24, 14.42, 14.92, 14.35, 14.38, 14.40 | 17.49, 17.60, 17.63, 17.55 | 1.08-1.15 | 2.48-2.68 |
| 1, 160 groups | 14.99, 14.60 | 17.57, 18.45 | 1.14-1.16 | 2.54-2.63 |
| 2, 160 groups | 14.50, 14.85 | 17.60, 17.72 | 1.15-1.19 | 2.57-2.63 |
| 3, 160 groups | 15.28, 14.80 | 17.66, 17.81 | 1.19 | 2.68 |
| 2, 80 groups | 14.53 | | 1.17 | 2.53 |
| 2, 40 groups | 14.88 | | 1.31 | 2.78 |
| 2, 20 groups | 17.08 | | 1.94 | 4.33 |

### Reading the result

- No variant is faster; `wo` stays at about 65% of its floor (0.736 ms) and fewer threadgroups only lengthen it. The time it loses is at the dispatch boundary (the previous dispatch draining and the next ramping), which balancing the work inside one dispatch does not touch. Removing the boundary needs work that overlaps it: K6 (the device barrier costs 1.1-1.5 us, same day) is the route.
- Not merged. The review also found that an aborted dispatch would leave variant 3's counter non-zero, which context reset would have to clear.

## 2026-11-25: multi-row step costs and shared message-gate weights (S1)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | AC Power, `powermode 2`, no thermal or performance warning; runs started after 60 s without a test process and repeated if one appeared |
| Commits | `26ba9e2` (`perf`, A), `dd39213` (`perf-rows`, not merged, B) |
| Model | `~/models/inkling-2-mini-q4.nnq` |
| Method | `build/profile <model> --bw 260 --pos 2000 --rows 2,4,8 --text ~/models/evals/corpus/short.txt --tokens 16 --warmup 4 --reps 3`, A B B A twice |

### Step cost against decode (A, consecutive rows of one sequence)

Decode at position 2000: 16.67 ms (15.91 in a B run).

| R | GPU ms per step | x decode | message gates ms |
|---:|---|---:|---|
| 2 | 22.42, 22.55, 22.60, 22.92 | 1.35 | 0.844-0.865 |
| 4 | 36.52, 36.54, 37.10, 38.06 | 2.2 | 1.249-1.285 |
| 8 | 48.65, 49.04, 50.11, 50.72 | 2.95 | 2.070-2.091 |

A verify step of R rows pays for itself when it accepts at least that many tokens: about 1.4 of 2, 2.2 of 4, 3 of 8. This is the `T(R)` table speculative decoding (S3) uses. R = 4 is at 36.5 ms against the plan's target of 26 ms (75% of its floor).

### Shared message-gate weights (B)

The row variants of `msg_gate_down_q` and `msg_gate_out_q` now loop over the rows inside one threadgroup and read each weight word once per step (R = 4: 127 MB of gate weights per step down to 32 MB), bit-identical to the single-row kernel.

| R | message gates A | message gates B | step A | step B |
|---:|---|---|---|---|
| 2 | 0.844-0.865 | 0.998-1.020 | 22.42-22.92 | 22.52-23.37 |
| 4 | 1.249-1.285 | 1.619-1.638 | 36.52-38.06 | 36.77-38.08 |
| 8 | 2.070-2.091 | 2.811-2.924 | 48.65-50.72 | 49.72-50.76 |

### What did not help, and why

- Reading the gate weights once is slower: the gates run at 10-17% of their byte floor, so they are latency-bound, not bandwidth-bound. The old variant spread the rows over grid z, R times as many threadgroups working in parallel; the new one runs the rows one after another inside each threadgroup. Fewer bytes, longer critical path. Not merged; the code stays on `perf-rows`.
- The gap to the 26 ms target at R = 4 is spread across the step (experts and attention grow with distinct experts: 15.2 per visit at R = 4 against 8 at R = 1); no single group explains it.

## 2026-11-25: fp8 KV cache (L3)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | quality: AC Power, `powermode 2`; speed: AC Power, `powermode 2`, no thermal or performance warning, runs started after 60 s without a test process and repeated if one appeared |
| Commits | `perf-kv8`: first all-visit version `d14e340`; global visits only `093d513` (timed), rebased as `90ce9fb`; `make check` passes (34 tests, no surviving mutants) |
| Model | `~/models/inkling-2-mini-q4.nnq` |
| Method | Quality: `NOMNOM_EXP_KV_FP8=1 tools/eval/kl.sh cmp <model> decode long` against the q4 references. Speed: `build/profile <model> --bw 260 --pos 64,12000,30000 --tokens 16 --warmup 4 --reps 3`, q4 and the knob alternating A B B A, two rounds |

K is clip-normalized and V RMS-normalized per head, so their ranges are bounded and e4m3 without per-row scales holds them. With `NOMNOM_EXP_KV_FP8=1` the writers (`attn_fused`, `kv_post`, `kv_commit`, prefill) store K and V rows as e4m3 bytes and the readers widen them through half2 bit operations; the cache bytes match the converter's e4m3 encoder (`t_qkv_post`). Only the 8 global visits use it: the local visits' window is 1024 keys, too short for the bytes saved to pay for the widening.

### Quality

| path | mean KL | p99 KL | same top-1 | ΔNLL | tier |
|---|---:|---:|---:|---:|---|
| decode, 27,904 rows, ctx 2048 (global visits) | 0.0118 | 0.138 | 97.47% | -0.024% | exact |
| long, 33,255 rows, ctx 16384 (global visits) | 0.0041 | 0.032 | 97.19% | -0.021% | exact |
| decode, all visits (`d14e340`) | 0.0156 | | | +0.26% | turbo |

### Speed, global visits only

| | GPU ms at 64 | at 12k | at 30k |
|---|---|---|---|
| q4 | 14.98, 15.41, 14.35, 14.34 | 18.05, 17.89, 17.35, 17.25 | 20.39, 19.64, 20.13, 19.89 |
| `KV_FP8=1` | 15.07, 14.81, 14.76, 14.37 | 17.95, 18.39, 17.24, 17.23 | 20.78, 19.86, 19.37, 19.33 |

At 30k positions the medians are 20.01 and 19.62 ms, and the cleaner second round 20.01 against 19.35 ms (about 50.0 to 51.7 tok/s); at 64 and 12k positions the difference is below the run-to-run spread.

### What did not help

- All visits in fp8 (`d14e340`): local attention got 0.43 ms slower at 12k from the widening, against 0.13 ms saved in the global split-K kernels, and its KL falls to the turbo tier by ΔNLL.
- Widening one byte at a time: slower than the half2 bit trick (`(w & 0x80) << 8 | (w & 0x7f) << 7` per half, times 256).

### Reading the result

Exact tier and 2-3% faster past 30k positions, neutral below. It stays an opt-in knob, as every lossy setting does; long-context runs should turn it on.

## 2026-11-25: greedy speculative decoding with prompt-lookup drafts (S3)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | AC Power, `powermode 2`, no thermal or performance warning, 21:22-21:49; every run started with no test process and would have repeated on a power change or a test process (none happened) |
| Commits | `e653f6a` (speculative loop on top of rollback `da441fd` and the drafter `fd9b530`) |
| Model | `~/models/inkling-2-mini-q4.nnq` |
| Method | Workloads: `nomnom serve <model>` per label, `tools/eval/spec_workloads.py --reps 2` (decode tok/s from the first streamed token), plain spec spec plain. Bench: `nomnom bench <model> --reps 3`, plain spec spec plain. Speculation: `NOMNOM_EXP_SPEC=1 NOMNOM_EXP_SPEC_W=4` |

A CPU prompt-lookup drafter proposes up to w-1 tokens from the latest earlier occurrence of the current suffix (2-8 tokens); one consecutive multi-row step verifies `[last, drafts]`; the longest prefix matching the per-row greedy picks is accepted plus the bonus pick, and the context rolls back past the rejected rows (capture opt-in, snapshots on the GPU). A gate drafts only when 1 + expected accepted drafts exceeds the step cost (1.35x / 2.2x / 2.95x decode at 2 / 4 / 8 rows, entry "multi-row step costs").

### Speed

| workload | plain, decode tok/s | speculative | change |
|---|---|---|---|
| copy (rewrite a 289-line C file) | 56.9, 56.9 | 83.0, 83.0 | +46% |
| edit | 59.0, 59.1 | 58.9, 58.6 | -0.5% |
| chat | 61.4, 61.6 | 60.6, 59.7 | -2.3% |
| prose1 | 64.0, 64.1 | 63.6, 62.6 | -1.6% |
| prose2 | 64.9, 65.3 | 64.6, 63.7 | -1.6% |
| `nomnom bench` tg128 | 66.56, 66.76 | 86.94, 86.02 | +30% |

### Quality

Plain against plain and speculative against speculative produce identical text on every workload. Plain against speculative differs on every workload, from 0-40% of the way in: multi-row logits are not bit-identical to single-row decode (expert reductions depend on how many rows chose an expert, entry "multi-row step costs"), so greedy picks flip on near-ties. Same quality tier, different token stream; the plan's token-for-token done-when is not met. A GSM8K/HumanEval check with speculation off and on is pending.

### What did not help, or not yet

- The gate still drafts at a small loss on prose and chat (-1.6 to -2.3%): the accept-rate prior (0.5) and `SPEC_MIN` 0.5 let low-yield drafts through.
- Copy reaches +46%, not 2x: with w = 4 a fully accepted step emits 4 tokens for 2.2x the cost, at most 1.8x even at full acceptance; wider steps (w = 8) are the next thing to try.

### Reading the result

The first change that moves tg128 substantially: 66.7 to 86.5 tok/s on the bench (3.4x MLX's 25.2, 3.2x llama.cpp's 27.1), +46% on copy-heavy work. Opt-in behind `NOMNOM_EXP_SPEC`.

## 2026-11-25: MLP-half megakernel (K6 step 2, killed)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | Battery Power, `powermode 1` (allowed by the user for A/B; A and B back to back in one power state, so only the ratios are compared) |
| Commits | `perf-mega-mlp` (not merged): `mega_mlp` kernel, `NOMNOM_EXP_MEGA_MLP=1` |
| Model | `~/models/inkling-2-mini-q4.nnq` |
| Method | `nomnom bench <model> --reps 3`, knob off then on, two pairs |

Step 1 (same day, AC) measured a device barrier at 1.1-1.5 us. Step 2 fused the latency-bound stages of the MLP half of every local loop visit (MLP AttnRes, both message-gate projections, rmsnorm, router and top-k) into one persistent kernel of about 52 co-resident threadgroups separated by device barriers, bit-identical to the current dispatches (decode logits memcmp-equal on the tiny models).

| pair | off, tg128 | on, tg128 |
|---|---|---|
| 1 | 45.37 | 45.17 |
| 2 | 45.29 | 40.94 (prefill 7% slower in the same run, so partly noise) |

### Reading the result

No gain. Five dispatch boundaries per visit are replaced by five device barriers and a stage schedule on ~52 groups instead of the full GPU; together with the persistent-threads GEMV result (K5) this says the dispatch boundaries cost less than assumed on this GPU, and the small stages do not get faster by sharing a kernel. The plan's step 3 needed one visit to save at least 25% of its non-streaming time; it saves nothing, so the megakernel line stops here. The review's open items (occupancy probe using the real kernel's register footprint, a barrier after the gate-down tile loop, clearing the control slots on context copy) are noted on the branch for anyone who revisits it.

## 2026-11-25: 2-bit proxy unembedding with exact rerank (L4)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | Battery Power, `powermode 1` (allowed by the user for A/B; A and B back to back in one power state, ratios only) |
| Commits | `be65359` |
| Models | `~/models/inkling-2-mini-q4.nnq` (A); `~/models/inkling-2-mini-q4-proxy.nnq` (B, 14.85 GB: the q4 file plus `unembed.proxy_u2h`, made with `nomnom convert --add-proxy`) |
| Method | `nomnom bench <model> --reps 3`, A then `NOMNOM_EXP_UNEMBED_PROXY=16` B, two pairs |

The unembedding (vocab 200,058 x 2304, NVFP4, 259 MB) is the largest single GEMV, about 1.0 ms per token. The proxy is a 2-bit copy of the dequantized NVFP4 head (2.5 bpw with e4m3 scales per 16, 144 MB). For greedy single-row decode steps a half-precision proxy GEMV, a two-stage top-K and an exact NVFP4 rerank of the K candidates (bit-identical to the full unembedding for those ids) give the pick; every path that needs logits uses the full unembedding, and `nn_logits()` stays exact through a snapshot of the final state. Offline the proxy finds the true top-1 among its top 16 for every token of the evaluation text (entry "unembedding-proxy recall").

| pair | A, tg128 | B, tg128 |
|---|---|---|
| 1 | 44.78 | 45.99 (+2.7%) |
| 2 | 45.07 | 45.76 (+1.5%) |

### Reading the result

About +2%, the proxy's bytes saved minus the top-K and rerank. Greedy output is exact when the true top-1 is in the proxy's top K; equality with the full head over long generations on the real model is still to be checked. Opt-in behind `NOMNOM_EXP_UNEMBED_PROXY` and a model file with the proxy tensor. With `NOMNOM_EXP_SPEC=1` the proxy is unused: verify steps and the speculative loop's plain steps need full logits.

## 2026-11-25: entropy of the weight bytes (H10)

| | |
|---|---|
| Method | `python3 tools/quant/entropy.py` over `~/models/inkling-2-mini-q4.nnq` (read-only), 512 rows per dense tensor, 4 experts per layer x 384 rows per matrix, all routers; 5 s on the CPU. Cross-checked with zstd -19 and xz -9e on raw byte ranges |

| part | entropy | best case |
|---|---|---|
| NVFP4 codes, every class | 3.95-3.97 of 4 bits (order-1 and per-block tables add nothing; 93% of zero runs have length 1) | zstd/xz: 100.0% of the bytes |
| e4m3 scale bytes | 3.5-4.0 of 8 bits (deltas worse: 4.0-4.5) | zstd/xz: 46-48% |
| bf16 router | 10.7 of 16 bits | 9 MB per token |
| total streamed per token | 2.78 GB, 4.91 Gweights | a perfect lossless coder: 4.14-4.18 bits per weight instead of 4.50, 211 MB (7.6%) less |

### Reading the result

Not worth a GPU decoder. The saving is 0.8 ms of the 10.7 ms the bytes take at 260 GB/s, but 4.91 Gweights at the measured 475-507 Gweights/s already need 9.7-10.3 ms of instruction issue, so even a free decoder could cut at most ~6%, and any per-weight decode work costs more than that. Only cheap packing tweaks (5-6-bit scale tables, coding the bf16 router) remain, both inside the instruction-limit noise.

## 2026-11-25: fused message-gate norm (#76), fast decode attention (#77), short-prompt prefill (P2)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | AC Power, `powermode 2`; subagent test processes paused (SIGSTOP) during every measurement |
| Commits | branches `perf-msg-norm`, `perf-attn-fast`, `perf-short-prefill` (not merged), on `5c442e5` |
| Method | `nomnom bench <model> --reps 3`, knob off / on alternating; P2 with `--prompt-tokens n --decode 8 --reps 5`; #77 quality with `NOMNOM_EXP_ATTN_FAST=v tools/eval/kl.sh cmp <model> decode` |

| change | off, tg128 | on, tg128 | quality |
|---|---|---|---|
| #76 `MSG_NORM=1` (56 fewer dispatches, bit-identical) | 67.14, 66.03 | 66.55, 67.83 | bit-identical |
| #77 `ATTN_FAST=1` (fast exp/reciprocal, one bf16 round of the logit) | 67.54, 64.39 | 65.57, 66.28 | KL 0.0117, p99 0.123, top-1 97.31%, ΔNLL -0.187% |
| #77 `ATTN_FAST=2` (plus one-pass online softmax, 4 fewer barriers) | | 66.61, 66.39 | KL 0.0123, p99 0.118, top-1 97.44%, ΔNLL -0.085% |

P2, time to first token (ms), `SHORT_PREFILL` 0 / 64:

| prompt | off | on |
|---|---|---|
| 16 | 106.8, 107.4 | 72.2, 71.6 |
| 32 | 132.2, 133.5 | 138.8, 138.0 |
| 64 | 170.4, 171.8 | 268.5, 265.3 |

### Reading the result

- #76: within noise (+0.9%). With K5 and K6 this is the third measurement saying dispatch boundaries are cheap on this GPU; removing 56 of them buys nothing measurable. Not merged.
- #77: no speedup for either variant, and both move ΔNLL outside the exact tier's ±0.05%. Killed. Its fast-path test tolerance (8%) also could not catch a dropped attention sink, noted on the branch.
- P2: helps only up to ~16 tokens (-35 ms); at 32 and 64 tokens 16-row steps lose to the batched prefill. The plan's target (32 tokens in 60 ms) is not met. Not merged.

## 2026-11-25: NVFP4 scale validation at open instead of in the inner loop (#75)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2 |
| Power | AC Power, `powermode 2`; subagent test processes paused during the runs |
| Commits | `d4ba3ff` (merged as `28331bb`) against `6530618` |
| Model | `~/models/inkling-2-mini-q4.nnq` |
| Method | `nomnom bench <model> --reps 3`, A B B A, two sessions |

The NVFP4 scale decoders tested each e4m3 scale byte for the NaN codes 0x7F/0xFF on every 32 weights (6 ALU ops per chunk in `q_nv_scales`, plus the half and message-gate decoders). The loader now scans every NVFP4 and u2h scale byte once at open (8 bytes at a time, on worker threads, ~10-15 ms for 1.6 GB) and refuses a file with a NaN scale code; the in-kernel tests stay behind `NN_FC_Q_CHECK_NAN` for the unit tests that feed reserved codes. MXFP8 element codes keep their in-kernel test, since the loader does not scan element bytes. Outputs are bit-identical for every valid file.

| session | A (`6530618`), tg128 | B (#75), tg128 |
|---|---|---|
| 1 | 58.40 (first run, warm-up), 64.59 | 65.47, 67.08 |
| 2 | 65.21, 65.83 | 66.27, 67.07 |

### Reading the result

About +2% tg128, exact. pp512 drifted down within each session (605 to 490 tok/s) for both builds, the machine slowing under a load average of 7-8 from parallel builds, so the absolute numbers are a little low; the A B B A order keeps the comparison fair.

## 2026-11-25: task accuracy with speculative decoding on

| | |
|---|---|
| Commits | `6530618` (speculation as merged in `00f9293`) |
| Method | `nomnom serve <model> --ctx 32768 --parallel 1` with `NOMNOM_EXP_SPEC=0` and then `NOMNOM_EXP_SPEC=1 NOMNOM_EXP_SPEC_W=4`; `tools/eval/run_evals.py --suites gsm8k,humaneval --limit 100` (greedy) |

| suite | speculation off | speculation on |
|---|---:|---:|
| GSM8K (100) | 97.0% | 98.0% |
| HumanEval (100) | 84.0% | 82.0% |

Both differences are one or two items, inside the sampling error at n = 100 (about ±3.7 points for HumanEval). Speculative output differs from plain greedy (multi-row numerics, entry "greedy speculative decoding"), but task accuracy does not move beyond noise. `NOMNOM_EXP_ROWS_EXACT=1` makes the rows bit-identical on the tiny models but not yet on the real model (3 of 5 workloads still differ) and costs most of the speculative gain (copy 83 → 57.7 tok/s against 56.3 plain), so it stays off.

## 2026-11-26: single-pass global prefill attention (#86, killed)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; subagent tests paused |
| Commits | `perf-prefill-1pass` (not merged), on `5c442e5` |
| Method | `nomnom bench <model> --reps 3` and `--prompt-tokens 10000 --decode 4 --reps 1`, knob off/on A B B A; `NOMNOM_EXP_PREFILL_1PASS=1 tools/eval/kl.sh cmp <model> long` |

| | off | on |
|---|---|---|
| pp512 tok/s | 604.8, 604.9 | 557.7, 605.9 |
| 10k-prompt TTFT s | 19.05, 21.07 | 21.08, 20.94 |
| long-text KL (ctx 16384) | | mean 0.0033, p99 0.026, same top-1 97.43%, ΔNLL +0.020% |

Computing Q·K^T once per tile instead of twice removes a third of the global attention FLOPs and half its K reads, inside the exact tier, but prefill gets no faster: global attention in prefill is not limited by that work. Killed; branch kept.

## 2026-11-26: speculative loop overhead and pipelined plain steps

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; subagent tests paused |
| Commits | `perf-spec-overhead` `a7ea70c` (per-phase timers, rollback deferred into the next command buffer, conv rebuild and ring restore on the GPU), `perf-spec-pipeline` (plain steps through the pipelined greedy path), both not merged; against `6530618` |
| Method | `NOMNOM_EXP_SPEC=1 NOMNOM_EXP_SPEC_W=4 nomnom bench <model> --reps 3`, A B B A; workloads `tools/eval/spec_workloads.py --reps 1` per server |

An end-to-end estimate had put ~34 ms per verify step outside the GPU kernels. The timers say otherwise: over 23 verify steps the wall time was 889.6 ms against 880.8 ms of GPU time (0.4 ms per step CPU-side) and rollbacks took 0.17 ms in total. The verify steps cost what their kernels cost, about 2.5x a decode step at R = 4 (entry "multi-row step costs"; the breakdown below the next heading).

| | speculation on `6530618` | timers + deferred rollback | plus pipelined plain steps |
|---|---|---|---|
| bench tg128 | 85.75, 82.89; 86.37, 85.86 | 83.90, 82.85 | 82.70, 82.41 |
| copy | 80.4 | 75.4 | 80.6 |
| chat | 62.4 | | 52.3 |
| prose1 / prose2 | 63.9 / 64.8 | 56.8 / | 57.2 / 60.4 |

Pipelining the plain steps is slower (bench -4%, chat -16%, prose -7 to -11%) with identical output: when a draft appears, the decode step already queued behind it has run on the GPU and is thrown away. Neither change is merged; the deferred rollback and the timers stay on the branch for the next speculative work.

### Where a 4-row verify step goes (`274bf95`, `build/profile <model> --bw 260 --pos 2000 --rows 4 --text short.txt`)

| group | decode ms (% of floor) | 4-row step ms (% of floor) |
|---|---|---|
| experts w13 + act | 4.99 (88%) | 15.97 (53%) |
| experts w2 + acc | 2.78 (79%) | 10.32 (41%) |
| q/k/v projections | 2.51 (82%) | 3.66 (56%) |
| attention (<= 1024 keys) | 2.08 (31%) | 3.95 (66%) |
| step | 16.98 (66%) | 38.43 (48%) |

The expert row kernels are 62% of a 4-row step at ~2 rows per expert, streaming at 106-137 GB/s against 207-230 GB/s in decode. That is where verify steps can get cheaper.

## 2026-11-26: decode-shaped expert row kernels for small tiles

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; subagent tests paused |
| Commits | `edff160` (merged as `6d3b499`) against `main` `274bf95` |
| Method | `build/profile <model> --bw 260 --pos 2000 --rows 2,4,8 --text ~/models/evals/corpus/short.txt --tokens 16 --warmup 4 --reps 3`; `NOMNOM_EXP_SPEC=1 NOMNOM_EXP_SPEC_W=4 nomnom bench <model> --reps 3`, A B B A |

At R = 2..8 most expert tiles hold one to four rows (~2 rows per expert at R = 4), and the row kernels streamed them far below decode's rate. The grids are now weight-row-block-major as decode's, small `w2` tiles use decode's split (8 output rows per 32-thread group, 288 groups per expert instead of 72), the size classes merge to <=4 / 5-8 / 9-16 (one dispatch per kernel at R <= 4 instead of two), and `moe_group_rows` builds per-entry bitsets instead of rescanning the entry list twice per expert. Lane-to-row assignment and per-entry accumulation are unchanged, so outputs equal the previous row kernels.

| rows | step ms before | step ms after | w13 % of floor | w2 % of floor |
|---:|---:|---:|---|---|
| 2 | 23.11 | 22.66 | 85 → 84 | 70 → 66 |
| 4 | 37.75 | 34.20 | 60 → 68 | 48 → 51 |
| 8 | 50.21 | 46.31 | 62 → 69 | 53 → 58 |

| | before | after |
|---|---|---|
| `SPEC=1` bench tg128 | 89.29, 89.30 | 92.54, 92.85 |

### Reading the result

A 4-row verify step is 9% cheaper and the speculative bench 3.8% faster (92.7 tok/s, 3.7x MLX's 25.2). `w2` is still at about half its floor in rows and 79% in decode; that is the next target.

## 2026-11-26: expert row kernels, round two (not merged)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; subagent tests paused |
| Commits | `perf-expert-rows-2` against `main` `1714930` |
| Method | `build/profile <model> --bw 260 --pos 2000 --rows 2,4,8 --text short.txt --tokens 16 --warmup 4 --reps 3`; `NOMNOM_EXP_SPEC=1 NOMNOM_EXP_SPEC_W=4 nomnom bench <model> --reps 3`, A B B A |

Three changes on top of round one: small `w13` tiles in 8-row single-simdgroup threadgroups (288 per expert instead of 72), small `w2` tiles with one output row per group of 4 lanes and no loading partner, and for R <= 4 a fused `w2` kernel doing the weighted slot sum, MLP conv and residual itself (no `dout` round trip, no `moe_sum_rows`). Bit-identical to round one in the tests.

| rows | step ms, `main` / round two | w13 ms | w2 ms (% of floor) |
|---:|---|---|---|
| 2 | 23.04 / 24.07 | 7.22 / 7.06 | 4.55 (65%) / 5.86 (50%) |
| 4 | 34.54 / 36.25 | 12.41 / 12.35 | 8.33 (50%) / 10.44 (40%) |
| 8 | 46.79 / 49.83 | 17.54 / 18.05 | 10.76 (56%) / 12.90 (46%) |

`SPEC=1` bench tg128: `main` 90.60, 90.33; round two 88.38, 88.41.

### What did not help

- The paired loader that round two removed was worth more than its shuffles: without it each lane waits on its own loads and `w2` slows by 20-29%.
- The fused weighted sum serializes all tiles of a channel block inside one threadgroup; at R <= 4 that costs more than the `dout` traffic it saves (~0.6 MB per visit).
- The finer `w13` split is neutral.
Not merged; `main` keeps round one (speculative bench 90.5 tok/s in this session).

## 2026-11-26: MTP drafter in the speculative loop (not merged)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; subagent tests paused |
| Commits | `perf-mtp-drafter` (`f3204a1` plus the integration, committed as `b9f0a19`) |
| Model | `inkling-2-mini-q4-mtp.nnq` (q4 converted with `--mtp`, which also carries the proxy unembedding) |
| Method | `NOMNOM_EXP_SPEC=<k> NOMNOM_EXP_SPEC_W=<w> nomnom bench <model> --reps 3`; `tools/eval/spec_workloads.py --reps 1` against `nomnom serve`; draft GPU time from `GPUEndTime - GPUStartTime` of the draft command buffer |

`NOMNOM_EXP_SPEC=2` runs the MTP drafter every step, feeds it the committed tap rows only (decode taps, the emitted rows of a verify, the prefill tail) and verifies whichever of the n-gram and MTP windows has the larger expected accepted count.

| | tg128 tok/s |
|---|---:|
| `SPEC=0` | 64.94 |
| `SPEC=1 W=4` | 86.42 |
| `SPEC=2 W=4` | 25.66 |
| `SPEC=2 W=8` | 22.93 |

Workloads, `SPEC=1` / `SPEC=2` (tok/s): copy 84.1 / 44.5, edit 57.1 / 23.1, chat 58.9 / 23.6, prose 61.7 / 25.8 and 62.5 / 25.8.

A draft took 22.9 ms of GPU time (a decode step is about 15 ms):

| phase | ms |
|---|---:|
| backbone, 3 layers | 13.5 |
| of which bf16 `down_proj` (2304 x 9216, K above `NN_QROW_MAX`, so not quantized) | 3 x 3.9 |
| candidates: proxy scan of 7 rows over 200k rows | 3.5-4.0 |
| candidates: top-K and merge, 7 rows one after another | 7 x (0.20 + 0.12) |

The bf16 GEMV indexed its accumulators with the runtime row count, so nothing unrolled; unrolled with vector loads it takes 0.52 ms (backbone 13.5 -> 4.5 ms, same summation order, `t_mtp` unchanged). A draft is then about 10 ms.

### Why it stops here

With the current verify cost `T(R)` = 1.35 / 2.2 / 2.95 decode steps at 2 / 4 / 8 rows and a draft cut to about 3.5 ms (0.23 steps; batched top-K, a faster proxy scan), the measured drafter acceptance (`docs/inkling2-mtp.md` section 9: alpha 0.67 pooled, 0.75-0.84 code, 0.5-0.6 prose) projects to:

| alpha | w = 2 | w = 4 | w = 8 |
|---|---:|---:|---:|
| 0.55 (prose) | 0.98 | 0.83 | 0.69 |
| 0.67 (pooled) | 1.06 | 1.00 | 0.79 (measured N(8) = 2.52) |
| 0.80 (code) | 1.14 | 1.21 | 1.31 |

That is below the 1.3x pooled the plan asks for, and copy-heavy text already gets +46% from the n-gram drafter. The drafter pays only once a 4-row verify costs about 1.6 decode steps or less.

### Also found, to fix if this comes back

- The decayed MTP acceptance starts at 0.5; one miss puts it below the width gate, and since it only updates when MTP drafts are verified, MTP stays off for the rest of the generation while the drafter keeps running every step.
- The drafter runs before the n-gram decision and even when the step cannot verify.
- The prefill tap buffer is per model while its position is per context, so interleaved serve jobs can seed one context's drafter with another's prompt tail.
- `nn_spec_free` leaves decode tap capture on for the context.

## 2026-11-26: simdgroup-matrix w2 for small expert tiles

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; subagent tests paused |
| Commits | `perf-rows-mma` against `main` `e0849eb` |
| Method | `build/profile <model> --bw 260 --pos 2000 --rows 2,4,8 --text short.txt --tokens 16 --warmup 4 --reps 3`; `NOMNOM_EXP_SPEC=1 NOMNOM_EXP_SPEC_W=4 nomnom bench <model> --reps 3`, A B B A |

Expert tiles of up to 4 entries summed every entry on the lanes, 2-4 FMAs per decoded weight. Two variants:

| rows | step GPU ms, `main` / all small tiles on MMA / only w2 on MMA | w13 ms | w2 ms (% of floor) |
|---:|---|---|---|
| 2 | 24.68 / 27.03 / 24.54 | 7.16 / 9.66 / 7.15 | 4.89 (60%) / 4.82 (61%) / 4.94 (60%) |
| 4 | 36.88 / 35.88 / 34.60 | 12.83 / 13.84 / 12.37 | 8.48 (50%) / 6.36 (66%) / 6.24 (67%) |
| 8 | 50.11 / 50.96 / 49.15 | 18.11 / 21.56 / 18.22 | 10.76 (56%) / 9.41 (64%) / 9.77 (61%) |

`SPEC=1` bench tg128: all on MMA 82.05, 82.01 against `main` 86.11, 86.32; only w2 on MMA 86.75, 86.82 against `main` 85.96, 86.15 (+0.9%).

Merged the w2-only variant: small w13 tiles stay on the lanes (matrix w13 costs 8 entries of work and loses at every R) and write the bf16 row pairs the matrix w2 reads. The scalar small-w2 path is gone. Multi-row logits change by summation order only; `t_rows` checks every kernel against the reference, the real-model multi-row pick check has 0 mismatches, and on the tiny random model one of two repeated-continuation probes now flips a near tie, so the probe search in `t_spec` widens to 48 prompts.

This session's numbers run about 4% under the earlier ones on unchanged code (`main` 86.1 against 90.6 at 01:58), so compare only within a pair.

## 2026-11-26: TOPK pruning in multi-row steps (tiers with speculative decoding)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; subagent tests paused |
| Commits | `perf-rows-prune` on `main` `876f78e` |
| Method | `build/profile <model> --bw 260 --pos 2000 --rows 4 ...`; `nomnom bench <model> --reps 3`; `tools/eval/spec_workloads.py --reps 1` against `nomnom serve`, copy alone A B B A |

Multi-row steps refused the `TOPK*` knobs, so the balanced and turbo tiers ran without speculative decoding. The rows route now gets the prune parameters and `moe_sum_rows` skips pruned slots (id -1), as prefill does.

4-row step at position 2000: 34.79 ms unpruned, 32.74 ms with `TOPK_MIN_W=0.2` (13.52 distinct experts per visit against 15.23; w13 12.37 -> 11.43 ms, w2 6.38 -> 5.60 ms).

| `SPEC=1 W=4` plus | bench tg128 | copy | edit | chat | prose1 | prose2 |
|---|---:|---:|---:|---:|---:|---:|
| nothing (exact) | 86.70, 87.01 | 85.0 | 57.2 | 58.5 | 60.7 | 60.0 |
| `TOPK_MIN_W=0.2` (balanced) | 77.84 | 75.1 | 55.7 | 62.4 | 60.0 | 61.8 |
| `TOPK_MIN_W=0.3` (turbo) | 83.70 | 56.9 | 58.0 | 60.6 | 64.5 | 65.0 |
| `TOPK_MIN_W=0.2` without `SPEC` | 65.69 | | | | | |

Copy alone, alternated: exact 85.2, 84.5; balanced 86.4, 86.6 (+2%). The balanced copy figure in the table (75.1) did not repeat.

### Reading the result

- Pruning makes a verify step about 6% cheaper, and balanced with speculative decoding beats balanced without it by 18% on the bench.
- On the synthetic bench the pruned model generates different text with fewer n-gram matches (16 verify steps and 73 plain against 23 and 45), so its bench figure is lower than exact's; on the text workloads balanced is within a few percent of exact, ahead on chat and copy.
- Turbo collapses on copy: 17 verify steps, 15 of 51 drafts accepted, against 1,120 steps for exact. The turbo model stops reproducing the source text, so the drafts stop matching; that is turbo's quality, not a verify defect.
- The tiers stay opt-in. Balanced has no task evals yet (L2 left them unfinished), so it is not a default.

## 2026-11-26: DVFS, sustained thermals, texture compression and the wired limit (H6, H8, H9, H11)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; subagent tests paused |
| Commits | `main` `876f78e` (decode), `bench/probes/texprobe` (H8) |
| Method | H6/H11: `nomnom bench <model> --reps 1 --prompt-tokens 64 --decode 512` in a loop for 600 s under `sudo -n powermetrics --samplers gpu_power,cpu_power,thermal -i 1000`; H8: `build/texprobe --mb 1024 --reps 10` on 1 GiB of expert bytes at offset 4 GiB; H9: `recommendedMaxWorkingSetSize` and `nomnom bench <model> --reps 3` at `iogpu.wired_limit_mb` 0 and 21504 |

**H6, H11.** Decode holds the top GPU state: 1578 MHz at 100% residency in every sample taken during generation (mean active frequency 1466 MHz over the run, which includes prefill and the gaps between runs), 16.4 W GPU power, against 338 MHz and 0.55 W idle. Over 10 minutes tg512 stayed at 62.95-63.75 tok/s, thermal pressure "Nominal" throughout, no thermal warning. The sustained number is the peak number; there is no frequency headroom to win back in the latency-bound phases.

**H8.** Lossless texture compression works on this GPU but not on weights:

| source | buffer GB/s | `allowGPUOptimizedContents` texture GB/s |
|---|---:|---:|
| NVFP4 expert bytes | 249.9 | 132.2 |
| zeros | 238.7 | 555.0 |

Real weights read at half speed through the texture path. Dropped.

**H9.** `recommendedMaxWorkingSetSize` 19.07 GB by default, 22.55 GB at `iogpu.wired_limit_mb=21504` (restored to 0 after). tg128 64.70, 64.46 at the raised limit against 64.11 at the default: no speed effect; it buys 3.5 GB of headroom for a resident drafter or longer KV.

**S5 (projection only).** A top-2-expert self-draft costs about 0.65 decode steps (experts are 7.4 of 15.9 ms), so 3 drafts and a 4-row verify (2.2 steps) cost 4.15 steps for at most 4 tokens; one- and two-pass drafts have KL 0.98 and 0.77 to the full model. Killed by the same verify cost that parks S4.

## 2026-11-26: bf16 expert input for small w13 tiles

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; subagent tests paused |
| Commits | `perf-rows-ybf` against `main` `6eda638` |
| Method | `build/profile <model> --bw 260 --pos 2000 --rows 2,4,8 --text short.txt --tokens 16 --warmup 4 --reps 3`; `NOMNOM_EXP_SPEC=1 NOMNOM_EXP_SPEC_W=4 nomnom bench <model> --reps 3`; copy and chat from `tools/eval/spec_workloads.py --reps 1` against `nomnom serve`, A B B A then B A A B |

The lane w13 kernel for tiles of up to 4 entries reloads 128 bytes of f32 input per entry for every 16-byte code chunk it decodes, 4n bytes of input per weight byte. The MLP norm already rounds `y` to bf16, so a packing pass (`moe_ybf_rows`, R x D x 6 bytes) and a bf16 loader halve that traffic with every value unchanged; greedy outputs are identical.

| rows | step GPU ms, `main` / bf16 input | w13 ms (% of floor) |
|---:|---|---|
| 2 | 24.65 / 25.31 | 7.56 (78%) / 7.18 (82%) |
| 4 | 35.08 / 33.30 | 12.41 (68%) / 10.74 (78%) |
| 8 | 49.33 / 47.96 | 17.80 (67%) / 16.51 (73%) |

`SPEC=1` bench tg128: `main` 87.26, bf16 input 87.69. Workloads, `main` against bf16 input (tok/s): copy 84.9, 81.3, 83.6, 83.7 against 77.0, 76.3, 82.9, 85.7; chat 58.8, 57.5, 58.4, 58.5 against 50.6, 58.3, 58.6, 58.5. The first round's bf16-input runs were slow in prefill too (TTFT 7.97 and 8.63 s), which this change does not touch; the second round is level. The expected copy gain (about 1.8 ms on ~1,000 verify steps, 3.5%) is inside the workloads' run-to-run spread, so the kernel figures are the evidence.

## 2026-11-26: persistent prefix cache on disk (P1) and balanced-tier evals (L10)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2` |
| Commits | `on-disk-prefix-cache` on `main` `9c92d26`; evals on `main` `9c92d26` |
| Method | P1: `nomnom serve <model> --port 8102 [--prefix-cache DIR --prefix-cache-gb 4]`, `tools/eval/spec_workloads.py --reps 1 --only copy` (3,988-token prompt), the server restarted between the cold and warm run; decode `nomnom bench <model> --reps 3`, A B B A. Evals: `tools/eval/run_evals.py --suites gsm8k,humaneval --limit 100` against `nomnom serve --ctx 32768 --parallel 1` |

`nn_ctx_save` / `nn_ctx_load` / `nn_ctx_load_prefix` write and read a context's KV, conv states, both logit slots, position and token ids behind a 128-byte header (model header hash and size, knob hash, context and buffer sizes); loads reject any mismatch and reset the context on a partial read. `serve --prefix-cache DIR` snapshots each prompt at its last 512-token boundary and at its system message's, keyed by SHA-256 of the configuration and the ids, loads the longest matching boundary, and evicts by access time over the budget.

| copy prompt, 3,988 tokens | TTFT s |
|---|---:|
| no cache | 7.95 |
| cold cache (one snapshot written) | 8.17 |
| after a server restart (3,584 tokens from disk) | 1.08 |

The first version saved a snapshot at every 512-token boundary, 7 context-sized files (~0.57 GB each at the default 16,384 positions) for this prompt, and the cold TTFT rose to 14.2 s; saving only the last boundary and the system message's keeps the multi-turn case (each turn extends the previous prompt) and costs 0.2 s.

Decode unchanged: tg128 `main` 64.58, 64.14; prefix-cache build 64.45, 64.41.

### Balanced tier task evals

| | GSM8K | HumanEval |
|---|---:|---:|
| q4 baseline (Q3) | 96.0 | 87.8 |
| `SPEC=1` | 98 | 82 |
| `SPEC=1 W=4 TOPK_MIN_W=0.2` (balanced) | 97.0 | 86.0 |

The first balanced HumanEval run lost 26 of 100 problems to GPU out-of-memory errors while another process ran the test suite against the real model; the rerun alone had none. Balanced holds the task scores within the run-to-run spread, on top of its corpus figures (mean KL 0.0229, ΔNLL -0.32%). It stays opt-in, as every lossy setting does.

## 2026-11-26: multi-row step costs after the expert row kernels, and SPEC_W=8 by default

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; subagent tests paused |
| Commits | `main` `fbc635b`; `perf-spec-cost` |
| Method | `build/profile <model> --bw 260 --pos 2000 --rows 2,3,4,6,8 --text short.txt --tokens 16 --warmup 4 --reps 3`; `NOMNOM_EXP_SPEC=1 NOMNOM_EXP_SPEC_W=<w> nomnom bench <model> --reps 3`; `tools/eval/spec_workloads.py --reps 1` against `nomnom serve` |

Consecutive multi-row steps at position 2000 against a 17.25 ms decode step (GPU ms as shipped):

| rows | ms | x decode | 2026-11-25 table |
|---:|---:|---:|---:|
| 2 | 24.87 | 1.44 | 1.35 |
| 3 | 29.18 | 1.69 | |
| 4 | 32.63 | 1.89 | 2.2 |
| 6 | 41.24 | 2.39 | |
| 8 | 46.65 | 2.70 | 2.95 |

With the expert row kernels of this session a 4-row step is 32.6 ms (S1's target was 26 ms) and an 8-row step costs 2.7 decode steps.

| | W=4 tg128 | W=8 tg128 |
|---|---|---|
| gate with the old table (`main`) | 86.92, 86.97 | 93.25 |
| gate with the new table | 86.00, 86.09 | 93.94 |

Workloads (tok/s), old table at W=4 (two runs) / new table at W=4 / new table at W=8: copy 72.6, 77.3 / 74.1 / 89.2; edit 47.5, 56.7 / 55.9 / 55.6; chat 51.6, 58.3 / 56.5 / 59.4; prose1 56.1, 61.5 / 58.7 / 59.7; prose2 57.9, 62.1 / 59.0 / 60.5. The first old-table server run was slow across the board, the second is the comparable one.

### Reading the result

- The new cost table is neutral (-1% at W=4, +0.7% at W=8 on the bench); not merged. The gate's acceptance model, not the cost table, decides most steps.
- The window width is the lever: W=8 is 8% faster than W=4 on the bench and 15-20% faster on copy, level elsewhere. `SPEC_W` now defaults to 8.

Quality at the new default, `SPEC=1` (W=8), 100 problems each: GSM8K 96.0, HumanEval 85.0 (q4 baseline 96.0 / 87.8; `SPEC=1 W=4` 98 / 82).

## 2026-11-26: shared-KV multi-row fused attention (killed)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; subagent tests paused |
| Commits | `perf-attn-rows-shared` against `main` `356a21d` |
| Method | `build/profile <model> --bw 260 --pos 2000 --rows 2,4,8 --text short.txt --tokens 16 --warmup 4 --reps 3`; `NOMNOM_EXP_SPEC=1 nomnom bench <model> --reps 3`, A B B A |

`attn_rows` runs one threadgroup per (kv group, row) and each reads its row's keys, so an 8-row step "reads" 1,344 MB of KV against 169.5 MB in decode. `attn_rows_shared` takes blocks of up to 4 rows of one run per threadgroup, loads each key and value row once for the block and keeps bf16 probabilities per row (bit-identical outputs to `attn_rows` in `t_rows` across local and global visits, R 2-8, two-run batches and ring crossings).

| rows | fused attention ms, `attn_rows` / shared | step GPU ms |
|---:|---|---|
| 2 | 2.55 / 6.45 | 23.00 / 27.49 |
| 4 | 3.67 / 11.94 | 31.65 / 39.55 |
| 8 | 6.01 / 12.10 | 45.29 / 50.17 |

`SPEC=1` bench tg128: `main` 97.74, 97.87; shared 95.67, 95.31.

### Why it lost

The per-row rereads hit the cache: `attn_rows` at 8 rows already moves its nominal 1,344 MB at 224 GB/s (86% of the DRAM floor), so most of those bytes never reach DRAM. Sharing cuts the grid from G x R to G x ceil(R / 4) threadgroups (8 at R <= 4 on a 20-core GPU) and serializes the rows' softmax and PV work inside each, which costs more than the reads it saves. Not merged; the multi-row attention is latency- and parallelism-bound, not bandwidth-bound.

## 2026-11-26: the gate's cost table with SPEC_W=8 (correction)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; subagent tests paused |
| Commits | `main` `c1ad3fe` (old table, W=8 default) against `perf-spec-cost2` (re-measured table) |
| Method | `NOMNOM_EXP_SPEC=1 nomnom serve <model>`, `tools/eval/spec_workloads.py --reps 1`, A B B A |

The entry "multi-row step costs after the expert row kernels" called the re-measured cost table neutral and left it out; that was measured on the bench, where both tables work. With `SPEC_W=8` as the default, the old table breaks the copy workload:

| tok/s | copy | edit | chat | prose1 | prose2 |
|---|---:|---:|---:|---:|---:|
| old table | 55.0, 56.9 | 57.1, 60.1 | 61.2, 65.1 | 61.4, 64.0 | 62.5, 64.8 |
| re-measured table | 103.2, 105.0 | 58.5, 60.5 | 61.8, 63.5 | 63.5, 63.8 | 65.4, 65.0 |

Copy with the old table: 15 verify steps, 19 of 105 drafts accepted; with the new one 619 steps, 3,394 of 4,333 accepted, the same in both runs. The first windows on copy miss (the model's opening differs from the source text), the decayed acceptance for those match lengths drops to about 0.18, and the gate only learns from steps it verifies: at 2.95 decode steps for 8 rows it refuses every window from then on. At 2.70 the same early misses leave the gate open. The table is merged; a gate that cannot recover after a bad start is still fragile, which a decay toward the prior on refusals would fix.

Copy-heavy text now runs at 104 tok/s with `SPEC=1`, against 57 tok/s plain (+82%).

## 2026-11-26: gate recovery on refused drafts (not merged)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; subagent tests paused |
| Commits | `perf-spec-recover` against `main` `2a5b2e7` |
| Method | `NOMNOM_EXP_SPEC=1 nomnom bench <model> --reps 3` and `tools/eval/spec_workloads.py --reps 1` against `nomnom serve`, A B B A |

Every draft the gate declines relaxes that match length's decayed acceptance toward the 0.5 prior by one record's decay, so a bad start wears off after about 25 declined drafts instead of never.

| tok/s | bench tg128 | copy | edit | chat | prose1 | prose2 |
|---|---|---:|---:|---:|---:|---:|
| `main` | 96.87, 97.24 | 103.3, 99.1 | 58.9, 56.9 | 64.7, 62.6 | 64.4, 62.6 | 65.4, 62.6 |
| recovery | 97.60, 97.18 | 91.0, 98.0 | 55.9, 57.1 | 61.6, 58.1 | 62.4, 60.8 | 63.7, 62.4 |

Copy with recovery: 629 verify steps, 3,414 of 4,403 drafts accepted, against 619 and 3,394 of 4,333: the extra probes are mostly rejected. With the re-measured cost table the gate no longer sticks on these workloads, so the probes only cost. Kept on the branch for a gate that does stick.

## 2026-11-26: verify windows of 12 and 16 rows

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; subagent tests paused |
| Commits | `perf-spec-w16` against `main` `2a5b2e7` |
| Method | `build/profile <model> --bw 260 --pos 2000 --rows 8,12,16 ...`; `NOMNOM_EXP_SPEC=1 NOMNOM_EXP_SPEC_W=<w> nomnom bench <model> --reps 3`; `tools/eval/spec_workloads.py --reps 1` against `nomnom serve` |

Consecutive steps against a 16.67 ms decode step: 8 rows 45.44 ms (2.73x), 12 rows 64.63 ms (3.88x), 16 rows 74.78 ms (4.49x). The gate's table gains the 12 and 16 points; `SPEC_W` accepts up to 16 (`NN_ROWS_MAX`).

| `SPEC_W` | bench tg128 | copy | edit | chat | prose1 | prose2 |
|---|---|---:|---:|---:|---:|---:|
| 8 (`main`) | 97.61, 97.42 | | | | | |
| 8 | 97.57 | 104.2, 103.8 | 59.0, 57.9 | 63.6, 63.5 | 63.5, 63.7 | 64.4, 64.5 |
| 12 | 89.88 | 109.5 | 58.5 | 60.9 | 62.9 | 63.5 |
| 16 | 90.09 | 118.0 | 58.6 | 60.4 | 63.2 | 63.6 |

Copy at 16 rows: 328 verify steps, 3,656 of 4,917 drafts accepted (619 steps and 3,394 of 4,333 at 8). Wider windows pay on long exact copies and cost on everything else, so the default stays 8; `SPEC_W=16` is the setting for edit-and-copy workloads such as code agents rewriting files.

## 2026-11-26: geometric draft-count gate, SPEC_W=16 by default

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; subagent tests paused |
| Commits | `perf-spec-geo` against `main` `865e41a` |
| Method | `NOMNOM_EXP_SPEC=1 NOMNOM_EXP_SPEC_W=<w> nomnom bench <model> --reps 3`, A B B A twice; `tools/eval/spec_workloads.py --reps 1` against `nomnom serve`; `tools/eval/run_evals.py --suites gsm8k,humaneval --limit 100` |

The gate verified all of a match's drafts or none, judged by a linear model (`1 + rate x n` expected tokens against `cost(n + 1)`), which overrates long windows: at `SPEC_W=16` it verified 15 drafts whenever the rate cleared the bar. It now tracks, per match length, the decayed chance p that a draft is accepted given the drafts before it (accepted drafts over accepted drafts plus verifies that rejected one) and verifies the n maximising `(1 + E(n)) / cost(n + 1)` with `E(n) = p (1 - p^n) / (1 - p)`.

| tok/s | bench tg128 | copy | edit | chat | prose1 | prose2 |
|---|---|---:|---:|---:|---:|---:|
| `main`, W=8 | 97.43, 97.52, 97.49, 97.23 | 104.0, 94.0 | 58.7, 57.7 | 63.4, 62.7 | 63.0, 62.5 | 62.2, 64.3 |
| `main`, W=16 | 90.70 | | | | | |
| geometric, W=8 | 96.81, 99.13 | 85.0 | 56.5 | 59.9 | 62.4 | 63.1 |
| geometric, W=16 | 102.04, 101.76, 101.96 | 108.0 | 58.8 | 59.9 | 60.3 | 63.0 |

Expected +3-8 tok/s over the old gate at W=16 on mixed text; measured bench 90.7 -> 102.0 at W=16, and 97.4 -> 101.9 against the old default (W=8). Copy at W=16: 406 verify steps, 3,653 of 4,806 drafts accepted. Chat produced different text under the two gates (1,536 against 742 tokens; verify windows change which near ties flip), so its 60 against 63 compares different outputs.

Quality at the new default (`SPEC=1`, W=16): GSM8K 98.0, HumanEval 83.0 (baseline 96.0 / 87.8; W=4 98 / 82; W=8 96 / 85).

At the 0.5 prior the gate starts with a single draft and widens as matches prove out, so `t_spec`'s zero-model cases now expect one verified draft on a fresh match and at most `SPEC_W - 1` drafts per step.

## 2026-11-26: lane w13 for tiles of 5-8 entries (killed)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; subagent tests paused |
| Commits | `perf-rows-lane8` (not pushed) against `main` `d878414` |
| Method | `build/profile <model> --bw 260 --pos 2000 --rows 8,16 ...`; `NOMNOM_EXP_SPEC=1 nomnom bench <model> --reps 3`, A B B A |

With the bf16 input the lane w13 beats the simdgroup-matrix core for tiles of up to 4 entries; at 5-8 entries it does not. Expected +1-3 tok/s; measured 102.84, 102.74 (`main`) against 101.02, 100.92. w13: 16.07 -> 20.35 ms at 8 rows, 26.91 -> 31.55 ms at 16 rows. The lanes' FMAs grow with the entries while the matrix core's cost is that of 8 entries regardless, and the crossover is between 4 and 5.

A 16-row step at position 2000 (`main`): 74.5 ms, of which w13 26.9 (66% of floor), w2 15.1 (59%), fused attention 9.9, split attention (> 1024 keys, one row at a time) 6.7, message gates 3.8, q/k/v 5.3.

## 2026-11-26: batched serving throughput (measurement)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; subagent tests paused |
| Commit | `main` `d878414` |
| Method | `nomnom serve <model> --ctx 2048 --parallel 16`; N concurrent greedy chat requests (distinct essay prompts), 256 completion tokens each; aggregate = all completion tokens / wall time, including each request's prefill |

| concurrent streams | aggregate tok/s | per stream tok/s |
|---:|---:|---:|
| 1 | 65.8 | 65.8 |
| 2 | 73.0 | 36.5 |
| 4 | 107.2 | 26.8 |
| 8 | 136.4 | 17.0 |
| 12 | 154.6 | 12.9 |
| 16 | 178.7 | 11.2 |

A batch step runs the multi-row kernels over unrelated sequences: their experts barely overlap (14.8 distinct experts per visit for 2 sequences against 10.7 for 2 consecutive tokens) and each reads its own KV, so two streams cost nearly two decode steps (26.1 ms against 15.9 ms, entry "multi-row step costs"). Aggregate throughput at 16 streams is 2.7x one stream. Expected 300-500 tok/s at 16 streams; the expert union is the limit, as for verify steps.

## 2026-11-26: 32 streams and 32-row steps (not merged)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; agent builds and tests paused |
| Commits | `perf-rows-32` against `main` `601cbe2` |
| Method | `nomnom serve <model> --ctx 512 --parallel 32`; N concurrent greedy chat requests, 256 completion tokens each, aggregate = all completion tokens / wall time |

`NN_BATCH_MAX` and `NN_ROWS_MAX` go from 16 to 32, with a fourth expert tile class (17-32 entries, simdgroup-matrix TB=4). A first measurement showed 257 tok/s at 32 streams; review found `moe_group_rows` scanned only the first 128 entries (its 128 threads one per entry), so rows past 16 at k = 8 never reached the expert kernels. Fixed (entries strided over the threads, k = 8 tests at R = 24 and 32), then:

| concurrent streams | aggregate tok/s | per stream |
|---:|---:|---:|
| 16 | 172.9 | 10.8 |
| 32 | 175.0 | 5.5 |

Expected about 200 tok/s at 32 streams; 32 unrelated sequences route to nearly every expert of each visit, so a 32-row batch step costs about twice a 16-row one and the aggregate stays flat. Not merged (no gain, one more tile class to maintain); the branch keeps it. Only 19 contexts of 1,024 positions fit the 19.07 GB working set next to the model, so more streams also need smaller contexts or the raised wired limit.

## 2026-11-26: MTP drafter with a cheaper draft (still not merged)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; agent builds and tests paused |
| Commits | `perf-mtp-fast` (perf-mtp-drafter merged with main, plus the changes below) |
| Model | `inkling-2-mini-q4-mtp.nnq` |
| Method | `NOMNOM_EXP_SPEC=<1|2> nomnom bench <model> --reps 3`, A B B A; `tools/eval/spec_workloads.py --reps 1`, one warm-up server, then 1 2 2 1 |

Changes: the 7 draft rows' top-K in one dispatch, a proxy scan with one row per simdgroup and less register pressure, a dedicated bf16 GEMV for `down_proj`, and the review's gate fixes (MTP acceptance tracked with the geometric model, the drafter run only when a verify can follow, the draft's cost in the gate, probes every 32 steps, per-context tap capture, capture released on free).

| tok/s | bench | copy | edit | chat | prose1 | prose2 |
|---|---|---:|---:|---:|---:|---:|
| `SPEC=1` | 102.23, 102.28 | 115.5, 117.3 | 60.2, 60.1 | 61.4, 61.4 | 63.6, 61.7 | 64.3, 62.9 |
| `SPEC=2` (MTP) | 96.56, 96.06 | 111.6, 112.6 | 52.7, 53.3 | 54.5, 55.5 | 59.0, 59.8 | 59.9, 60.6 |

Expected chat and prose at 70-80 tok/s; MTP is slower on every workload. On chat it verified 162 windows with 196 of 459 drafts accepted (43% per draft, about 1.2 tokens per step) against 80 windows and 120 of 268 for the n-gram drafter alone; the draft plus an extra verify row costs more than 1.2 tokens buy at 1.44-1.89 decode steps per small window. Parked; the DFlash 2 drafter (issue #100, model-card acceptance length 3.9 on chat against MTP's 2.95) is the remaining candidate for chat and prose.

## 2026-11-26: batched long-context verify attention; gate recovery on the geometric gate (not merged)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; agent builds and tests paused |
| Commits | `perf-rows-split-batch` (merged as `a4abdc5`); `perf-spec-recover2` against `a4abdc5` |
| Method | `build/profile <model> --bw 260 --pos 2000 --rows 16 ...`; `NOMNOM_EXP_SPEC=1 nomnom bench <model> --reps 3`; `tools/eval/spec_workloads.py --reps 1` against `nomnom serve`, a warm-up server first |

**Batched split attention.** Rows past 1024 keys in global visits ran the decode attention one row at a time; one batched set of dispatches with per-row scratch now covers them, bit-identical. 16-row step at position 2000: that attention 6.25 -> 3.88 ms (104% of its read floor), step 74.4 -> 72.7 ms. Expected about 2 ms for the attention; it is now bandwidth-bound. On the workloads (main `a4abdc5`, second and third server runs) copy runs at 121.9 and 122.4 tok/s, against 104-108 before: the copy prompt's 4k tokens keep every verify step past 1024 keys.

**Gate recovery on the geometric gate.** Declined drafts relax the next-draft rate toward the 0.5 prior, so one early miss cannot shut a match length for good. Expected chat and edit +2-5 tok/s; measured level:

| tok/s | bench | copy | edit | chat | prose1 | prose2 |
|---|---|---:|---:|---:|---:|---:|
| `main` | 102.57, 102.48 | 100.6, 121.9 | 58.8, 59.6 | 59.7, 61.0 | 60.7, 64.0 | 64.1, 63.2 |
| recovery | 101.89, 102.17 | 122.4, 115.8 | 59.5, 58.3 | 60.8, 60.9 | 63.6, 63.2 | 61.9, 62.7 |

Not merged; kept on the branch for a gate that does stick.

## 2026-11-26: expert-aware draft truncation (killed)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; agent builds and tests paused |
| Commits | `perf-spec-route` (merged with `main` `a4abdc5`) against `a4abdc5` |
| Method | `NOMNOM_EXP_SPEC=1 nomnom bench <model> --reps 3`, A B B A; `tools/eval/spec_workloads.py --reps 1`, warm-up server, then A B B A |

Every committed position's router ids are recorded (48 visits x 8 ids), and for prompt-lookup drafts the gate estimates each draft's experts from the copied source positions and picks the window by expected tokens per T(R, D) = 5.0 + 1.74 R + 1.31 D ms (D distinct experts per visit, fitted to the row costs; issue #91).

| tok/s | bench | copy | edit | chat | prose1 | prose2 |
|---|---|---:|---:|---:|---:|---:|
| `main` | 104.09, 103.75 | 108.4, 119.4 | 60.1, 59.8 | 60.6, 61.7 | 63.1, 63.7 | 62.4, 64.2 |
| truncation | 103.35, 103.20 | 108.1, 112.6 | 54.4, 56.3 | 59.2, 59.7 | 61.1, 62.2 | 58.7, 62.5 |

Expected copy +3-8 tok/s; copy did not move and edit lost 8%: on edit the gate verified 134 windows against 245. The copied source positions' experts are a poor estimate of the experts the same tokens take in the new context, and the fitted per-expert price makes the gate decline windows that pay. Killed; the branch keeps the router-id recording, which a better predictor could use.

## 2026-11-26: FP8 global KV in multi-row steps (merged, opt-in)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; agent builds and tests paused |
| Commits | `perf-rows-kvfp8` (merged as `b39d9b8`) |
| Method | `NOMNOM_EXP_SPEC=1 NOMNOM_EXP_KV_FP8=<0|1> nomnom bench <model> --reps 3`; workloads copy, edit, chat against `nomnom serve`, A B B A |

Multi-row steps refused `KV_FP8`, so turning it on turned speculative decoding off. kv_rows, attn_rows, the batched long-context row kernels and kv_commit_rows now read and write the e4m3 global cache exactly as decode does (bit-identical caches and outputs against decode in `t_rows`; local rings and staging stay bf16).

| tok/s | bench | copy | edit | chat |
|---|---|---:|---:|---:|
| `KV_FP8=0` | 103.73 | 107.4 | 57.6 | 58.9 |
| `KV_FP8=1` | 102.88, 102.85 | 109.3, 104.0 | 57.0, 56.7 | 61.4, 58.1 |

Expected copy and edit +2-4 tok/s; level at these lengths (prompts to about 8k positions; the FP8 cache measured +3.4% at 30k in the L3 entry). Merged so long contexts can combine the FP8 cache with speculative decoding; it stays opt-in.

## 2026-11-26: batched speculative decoding for concurrent requests

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; agent builds and tests paused |
| Commits | `perf-serve-spec-batch` (merged as `77f4f96`) against `main` `e3c3c04` |
| Method | `NOMNOM_EXP_SPEC=1 nomnom serve <model> --ctx 2048 --parallel 16`; N concurrent greedy requests, 700 completion tokens each, `reasoning_effort: none`, the copy workload's rename task on the first 80 lines of its C file; aggregate = completion tokens / wall time including prefill; A B B A |

`nomnom serve` speculated only while one request ran. Now one multi-row step verifies every active greedy stream's drafts, each stream gated on its own acceptance, with the rows shared under `NN_ROWS_MAX` and each stream rolled back on its own.

| copy requests at once | aggregate `main` | aggregate batched speculation |
|---:|---|---|
| 4 | 76.7, 76.9 | 87.8, 88.1 |
| 8 | 93.4, 93.3 | 92.9, 93.5 |
| 16 | 103.9, 102.5 | 101.4, 104.4 |

Essays at 16 streams: 166.3, 173.2 against 164.7, 169.4 (level). Expected +20-40% at 4 streams; measured +15%. At 8 and 16 streams the current tokens alone fill most of the 16 rows a step can verify, so few drafts fit. Output per stream is identical to running it alone (`t_spec`, `t_generate`).

## 2026-11-26: MTP drafter with the whole prompt as context (parked)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; agent builds and tests paused |
| Commits | `perf-mtp-fast` |
| Method | `NOMNOM_EXP_SPEC=<1|2> nomnom bench inkling-2-mini-q4-mtp.nnq --reps 3`, A B B A; `tools/eval/spec_workloads.py --reps 1`, warm-up server, 1 2 2 1 |

A review found the drafter had only ever seen the last 8 prompt positions and attended zero keys for the rest. Now every prefill chunk's taps feed the drafter context (+14 ms of GPU time per 1k prompt tokens) and never-ingested positions are masked.

| tok/s | bench | copy | edit | chat | prose1 | prose2 |
|---|---|---:|---:|---:|---:|---:|
| `SPEC=1` | 102.51, 102.73 | 117.5, 115.6 | 60.3, 59.8 | 61.5, 60.9 | 63.7, 63.4 | 64.9, 64.1 |
| `SPEC=2` | 96.11, 95.81 | 113.4, 112.9 | 48.4, 53.2 | 54.7, 53.7 | 59.4, 59.2 | 60.3, 60.0 |

Expected chat at 65-75 tok/s; it stays at 54. Chat acceptance is unchanged at 43% per draft (193 of 451 over 146 windows), well under the 0.5-0.6 the offline study in docs/inkling2-mtp.md section 9 measured on engine trajectories, so either a drafter numerics gap remains between the GPU drafter and the offline reference, or the offline estimate does not carry over to live generation. pp512 drops 601 -> 582 tok/s with the prompt ingestion. Parked.

## 2026-11-26: DFlash 2 drafter with the whole prompt as context (parked)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; agent builds and tests paused |
| Commits | `dflash2` |
| Method | `NOMNOM_EXP_SPEC=<1|3> nomnom bench inkling-2-mini-q4-dflash.nnq --reps 3`, A B B A; `tools/eval/spec_workloads.py --reps 1`, warm-up server, 1 3 3 1 |

The first run fed the drafter only the positions decoded after the prompt and ran blocks narrower than the 8 rows the drafter was trained on. Now prefill captures the four target taps per chunk and ingests every prompt position, never-ingested positions are masked, prefix-cache hits and batched steps invalidate the drafter context, and every draft runs the full 8-row block.

| tok/s | bench | copy | edit | chat | prose1 | prose2 |
|---|---|---:|---:|---:|---:|---:|
| `SPEC=1` | 98.78, 98.37 | 108.2, 110.9 | 56.3, 58.3 | 57.8, 59.6 | 60.8, 61.7 | 61.4, 61.9 |
| `SPEC=3` | 93.62, 93.86 | 103.5, 107.1 | 54.8, 55.0 | 57.0, 57.4 | 59.5, 59.3 | 59.9, 60.2 |

Expected chat and prose at 65-70 tok/s; DFlash 2 is 1-5% slower on every workload. On chat it verified 71 windows with 86 of 199 drafts accepted (43% per draft) against 80 windows and 120 of 268 for the n-gram drafter alone, so the gate keeps most steps plain while each step still pays the drafter's context ingestion. The model card reports an acceptance length of 3.9 on chat; both learned drafters land at 43% per draft on this target, which points at the NVFP4 target's hidden states drifting from the bf16 states the drafters were trained on rather than at a bug in either drafter. Greedy output under `SPEC=3` also differs from `SPEC=1` on all five workloads (each mode is identical across its own two runs), so the drafter's verify widths hit a numerics difference in the multi-row path that n-gram widths do not. Parked.

## 2026-11-26: INT4 global KV (#87, not merged)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; agent builds and tests paused |
| Commits | `perf-kv-int4` `3249dcc` |
| Method | Quality: `NOMNOM_EXP_KV_<INT4|FP8>=1 tools/eval/kl.sh cmp <model> decode long` against the q4 references. Speed: `build/profile <model> --bw 260 --pos 64,12000,30000 --tokens 16 --warmup 4 --reps 3`, bf16, FP8, INT4, INT4, FP8, bf16 |

Groups of 32 values per row and kv head with an fp16 scale and zero point, 0.625 bytes per value, on the 8 global visits: a 32k context's global KV is 0.31 GiB against 1.0 GiB in bf16 and 0.5 GiB in FP8, and the context cap rises to 131072 with the knob.

### Quality

| path | KV | mean KL | p99 KL | same top-1 | ΔNLL | tier |
|---|---|---:|---:|---:|---:|---|
| decode, ctx 2048 | INT4 | 0.0180 | 0.199 | 96.57% | +0.334% | turbo |
| long, ctx 16384 | INT4 | 0.0062 | 0.046 | 96.31% | +0.077% | |
| decode, ctx 2048 | FP8 | 0.0118 | 0.138 | 97.47% | -0.024% | exact |
| long, ctx 16384 | FP8 | 0.0041 | 0.032 | 97.19% | -0.021% | |

### Speed, GPU ms per token

| | at 64 | at 12k | at 30k |
|---|---|---|---|
| bf16 | 14.82, 15.06 | 17.95, 18.02 | 20.35, 20.05 |
| `KV_FP8=1` | 14.58, 15.02 | 17.93, 17.96 | 19.94, 19.67 |
| `KV_INT4=1` | 15.05, 15.06 | 18.10, 18.10 | 20.37, 20.37 |

Expected 0.3-0.5 ms per token back at 30k from the 0.4 GB fewer KV bytes; INT4 is no faster than bf16 at any position and 0.4-0.6 ms slower than FP8 at 30k. The split-K kernels' added dequantization (scale, zero point and nibble unpacking per group) costs what the bytes save at these lengths. It is turbo by ΔNLL on the decode path. What it buys is room: contexts past 32k fit in 24 GB with it. Not merged; kept on the branch for long-context capacity work.

## 2026-11-26: cooperative local attention for single-row decode (#79, merged, opt-in)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; agent builds and tests paused |
| Commits | `perf-attn-coop` `69c27f4` |
| Method | Speed: `NOMNOM_EXP_ATTN_COOP=<0|2|3> build/profile <model> --bw 260 --pos 64,4000,12000 --tokens 16 --warmup 4 --reps 3`, 0 2 3 3 2 0; `nomnom bench <model> --reps 3`, 0 2 3 3 2 0. Quality: `NOMNOM_EXP_ATTN_COOP=2 tools/eval/kl.sh cmp <model> decode` |

`attn_fused` runs a local visit as one threadgroup per KV head, 8 threadgroups on 20 cores, a chain of dependent phases that costs the same on cold and cached KV. With the knob, local visits of 512 or more keys split each head's window into 2 or 3 contiguous slices over two launches: `attn_coop_qk` (q and bias preparation, the newest K/V row appended by the last slice, the slice's bf16 logits and its max and sum of exponentials) and `attn_coop_pv` (the slices' statistics merged into the final softmax, bf16 probabilities, partial P.V; the last threadgroup of a head sums the partials through the router's counter handoff). A second launch instead of a device barrier needs no co-residency.

| GPU ms per token | at 64 | at 4000 | at 12000 |
|---|---|---|---|
| off | 14.74, 14.95 | 16.81, 16.87 | 17.75, 17.93 |
| `ATTN_COOP=2` | 14.64, 14.75 | 16.23, 16.53 | 17.37, 17.54 |
| `ATTN_COOP=3` | 14.80, 14.91 | 16.32, 16.70 | 18.33, 17.65 |

| bench tg128 tok/s | off | `ATTN_COOP=2` | `ATTN_COOP=3` |
|---|---|---|---|
| | 67.47, 66.77 | 67.66, 67.72 | 67.57, 67.56 |

Expected 0.5-1 ms per token back from position 1024 on (local attention is 2.07 ms there); S = 2 gives 0.38-0.46 ms at 4000 and 12000 positions (2.2-2.7%) and +0.9% on bench tg128, where the windows hold 512-640 keys. S = 3 is no better than S = 2 and slower at 12000: the extra slice adds a third of the preparation work per head (each slice recomputes q, r and the bias table) for less key work per slice.

| path | mean KL | p99 KL | same top-1 | ΔNLL | tier |
|---|---:|---:|---:|---:|---|
| decode, `ATTN_COOP=2` | 0.0086 | 0.083 | 98.28% | -0.103% | balanced (ΔNLL outside the exact tier's ±0.05%) |

The merged denominator is a different f32 summation order from `attn_fused`'s, so a few probabilities per 1024-key token round to the neighbouring bf16 value; KL and top-1 sit inside the exact tier, ΔNLL just outside it. Merged opt-in. Tests: `t_attn_fused` runs S = 2 and 3 at 512, 1000 and 1024 keys across the ring wrap; `t_exec_tiny` and `t_exec_real` pass with the knob at 0, 2 and 3.

## 2026-11-26: tool-call eval baseline (Q3 unblocked)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, macOS 27.2; AC Power |
| Commits | `serve-tools` `86faa49` |
| Method | `nomnom serve inkling-2-mini-q4.nnq --port 8100`; `tools/eval/run_evals.py --suites toolcall` (30 items, `reasoning_effort` none, 512 tokens) |

`nomnom serve` now accepts function tools and returns OpenAI `tool_calls`, so the toolcall suite runs. q4, greedy: 21 of 30 correct (70.0%), 0 errors, every reply parsed as a tool call with `finish_reason` `tool_calls`, 60.9 s. The 9 misses are valid calls of another tool that a multi-step agent would also make: `read_file` before `edit_file` (4), `list_dir` instead of `search` (3), `list_dir` and `run_command` for writing a file (2). This is the q4 baseline the tool-call suite of later quality checks compares against.

## 2026-11-26: where multi-row verify steps lose time; native-target drafter test blocked

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; agent builds and tests paused |
| Commits | main `4f41942` |
| Method | `build/profile <model> --bw 260 --pos 2000 --tokens 16 --warmup 4 --reps 3 --rows 1,4,8,16 --text README.md` |

GPU ms of one multi-row step of consecutive tokens at position 2000, and the share of each group's 260 GB/s floor:

| group | 1 row (decode) | 4 rows | 8 rows | 16 rows |
|---|---|---|---|---|
| distinct experts per visit | 8 | 19.7 | 34.6 | 49.7 |
| q/k/v projections | 2.49 (83%) | 3.33 (62%) | 3.38 (61%) | 5.25 (39%) |
| attention, ≤1024 / >1024 keys | 2.02 / 0.55 | 3.72 / 1.73 | 6.10 / 3.55 | 9.86 / 6.18 |
| moe w13 + act | 4.74 (93%) | 12.23 (89%) | 21.45 (89%) | 34.00 (80%) |
| moe w2 + acc | 2.64 (84%) | 7.70 (71%) | 13.56 (70%) | 20.31 (67%) |
| unembed + softcap | 1.03 (97%) | 1.23 (81%) | 1.25 (80%) | 2.14 (47%) |
| step total | 16.70 | 34.55 | 55.31 | 86.77 |
| share of the step's floor | 68% | 69% | 72% | 68% |

A verify step costs what it does mostly because its tokens touch more experts: 8 tokens read 34.6 distinct experts per visit against 8 for one token, and the MoE floor alone is 28.6 of the 8-row step's 39.9 ms floor. What is left to recover: w2 in multi-row steps sits at 67-71% of its floor where w13 on the same experts reaches 80-89% (4-7 ms per step), and at 16 rows the dense GEMVs fall off (q/k/v 39%, unembedding 47%: +2.8 ms from 8 to 16 rows). Both are being reworked behind knobs.

Native target for the DFlash drafter: a `--quant native` file with the NVFP4 unembedding, its proxy and the drafter (18.85 GB, built with a local converter change) loads and decodes (chat 41.5 tok/s plain), but neither `SPEC=1` nor `SPEC=3` speculates on it: the multi-row path takes only NVFP4 dense matrices and turns speculation off for bf16 ones. Measuring the drafter's acceptance against the native target needs a draft-only shadow mode on plain decode instead.

## 2026-11-27: wider w2 tiles in multi-row steps (killed)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; agent builds and tests paused |
| Commits | worktree on main `4f41942` (not committed) |
| Method | `NOMNOM_EXP_W2_ROWS=<0|1> build/profile <model> --bw 260 --pos 2000 --tokens 8 --warmup 2 --reps 3 --rows 4,8,16`, 0 1 1 0; `NOMNOM_EXP_SPEC=1 nomnom bench --reps 3`, 0 1 1 0; `tools/eval/spec_workloads.py --reps 1`, warm-up, 0 1 1 0 |

`moe_w2_rows` launches as many threadgroups per expert as `moe_w13_rows` (72, 32 output rows each) but streams half the bytes per threadgroup (K = 1152 against 2304). A fit of the step times to threadgroups x (fixed cost + bytes / bandwidth) gave about 1 us of fixed cost per threadgroup, so the variant ran two 8-row blocks per simdgroup, 64 output rows per threadgroup, 36 threadgroups per expert, bit-identical output (same K order per row).

| moe w2 + acc, ms per step | 4 rows | 8 rows | 16 rows |
|---|---|---|---|
| `W2_ROWS=0` | 7.67, 7.56 | 13.35, 13.41 | 20.50, 21.01 |
| `W2_ROWS=1` | 7.69, 7.80 | 13.97, 13.65 | 21.13, 21.43 |

Expected 8 rows 13.5 -> 10.8 ms; it is 0.3-0.6 ms slower at 8 and 16 rows. Bench `SPEC=1` tg128 102.31, 102.30 against 101.41, 101.86; the workloads are level and token-identical (copy 123.0 / 122.4, chat 61.8 / 61.8). Halving the threadgroups halves the loads in flight per core; the per-threadgroup cost the fit attributes is latency the extra threadgroups were hiding, not overhead. The w2 gap to w13 stays at 70% against 89% of the floor.

## 2026-11-27: 16-row dense GEMV with smaller live state (killed)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; agent builds and tests paused |
| Commits | worktree on main `4f41942` (not committed) |
| Method | `NOMNOM_EXP_GEMV_ROWS16=<0|1> build/profile <model> --bw 260 --pos 2000 --tokens 8 --warmup 2 --reps 3 --rows 8,16`, 0 1 1 0; `NOMNOM_EXP_SPEC=1 nomnom bench --reps 3`, 0 1 1 0; `tools/eval/spec_workloads.py --reps 1`, warm-up, 0 1 1 0 |

At 16 rows `gemv_rows` holds the x fragments of a whole 128-deep block (about 32 registers per lane) and 16 decoded weight registers while issuing twice the MMAs of 8 rows. `gemv_rows16` keeps the same grid, fragments and summation order but decodes and loads per eight-MMA chunk (about 8 + 8 registers of matrix state), used for R > 8 only.

| 16-row step, GPU ms | q/k/v projections | unembed + softcap | step |
|---|---|---|---|
| `GEMV_ROWS16=0` | 5.27, 5.28 | 2.14, 2.14 | 84.47, 85.39 |
| `GEMV_ROWS16=1` | 5.32, 5.33 | 2.14, 2.14 | 84.69, 85.30 |

Expected q/k/v toward its 8-row 3.4 ms and the unembedding toward 1.25 ms; neither moved. Bench `SPEC=1` 101.95, 102.30 against 101.74, 102.61; workloads level and token-identical (copy 123.4 / 122.0). Register pressure was not what limits the 16-row dense GEMVs; the extra 1.9 ms over 8 rows is the doubled MMA issue itself.

## 2026-11-27: narrower w2 tiles in multi-row steps (killed)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; agent builds and tests paused |
| Commits | worktree on main `4f41942` (not committed) |
| Method | `NOMNOM_EXP_W2_ROWS=<0|2> build/profile <model> --bw 260 --pos 2000 --tokens 8 --warmup 2 --reps 3 --rows 4,8,16`, 0 2 2 0; `NOMNOM_EXP_SPEC=1 nomnom bench --reps 3`, 0 2 2 0 |

After the wider tiles (64 output rows per threadgroup) came out slower, the opposite: 16 output rows per threadgroup in 2 simdgroups, 144 threadgroups per expert instead of 72, bit-identical output.

| moe w2 + acc, ms per step | 4 rows | 8 rows | 16 rows |
|---|---|---|---|
| `W2_ROWS=0` | 7.67, 7.57 | 13.42, 13.33 | 20.69, 20.57 |
| `W2_ROWS=2` | 7.67, 7.66 | 13.31, 13.42 | 20.36, 20.70 |

Level at every row count; bench `SPEC=1` 102.31, 102.46 against 102.41, 101.95. With 36, 72 and 144 threadgroups per expert all within noise or worse, the threadgroup count is not what holds w2 at 70% of its floor while w13 reaches 89%. The remaining difference between the two kernels is the shape of each row (K = 1152 against 2304, so half the bytes per output row behind each accumulator's reduction and store) and the bf16 input conversion `moe_ybf_rows` feeding w2; neither was isolated here.

## 2026-11-27: DFlash 2 diagnosis: the missing embed_norm, native vs q4 acceptance, live code A/B (not merged)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; agent builds and tests paused |
| Commits | `dflash2` `3faabd0` (drafter projections on the multi-row MMA GEMV, `embed_norm` applied); `dflash2-diag` `a1cdfb6` (`NOMNOM_DUMP_TAPS`, `tools/ref/dflash2_eval.py`) |
| Method | Offline: `NOMNOM_DUMP_TAPS=<dir> nomnom serve` on `inkling-2-mini-{q4,native}-dflash.nnq` (plain greedy, 5 HumanEval, 5 GSM8K, chat, prose1, prose2), then `dflash2_eval.py --device cpu --embed-norm none,both --cand proxy16,exact16 --max-anchors 32` with the q4 file's drafter for both targets. Live: `NOMNOM_EXP_SPEC=<1|3> nomnom serve`, `spec_workloads.py`, warm-up, 1 3 3 1; `run_evals.py --suites humaneval,gsm8k --limit 10`, 1 3 3 1, tok/s from the server log |

A parity audit against Inco AI's SGLang path found one real bug: SGLang embeds the draft block through the target's `get_input_embeddings()`, which for Inkling-2 is `embed_norm(embed_tokens(ids))`, and both the reference and `dflash_embed` skipped `embed_norm` (55-73% relative displacement of the block input on the real checkpoint). Tap indices and order, the two-tap convs, RoPE (theta 10000, NeoX, absolute positions), the 2048 window, softcap after correction at 30, K = 16 and the greedy path walk all match.

Offline tokens per verify step (simulated speculative walk; mean over 32 anchors per file in brackets):

| target | HumanEval x5 | GSM8K x5 | chat | prose1, prose2 | pooled |
|---|---|---|---|---|---|
| q4, `embed_norm` | 4.00-4.91 | 3.78-4.62 | 3.01 (3.28) | 2.26, 2.50 | 3.53 (4.38) |
| native, `embed_norm` | 4.18-5.47 | 3.61-4.11 | 3.21 (3.84) | 2.05, 2.36 | 3.65 (4.35) |
| either, without `embed_norm` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Without `embed_norm` the drafter accepted nothing; the 43% per draft measured live before was the n-gram drafts the hybrid gate mixes in. With it, the q4 target is within noise of the native one (3.53 against 3.65 pooled), so the NVFP4 requantization is not what limited acceptance, and code reaches the model card's 4.8-5.0. Exact top-16 candidates and the 2-bit proxy top-16 give the same numbers (3.531 against 3.533 pooled). The MMA projections cut the draft from 12.2-12.9 ms to 5.2-5.3 ms of GPU time.

Live, `SPEC=3` against `SPEC=1`:

| tok/s | copy | edit | chat | prose1 | prose2 | HumanEval + GSM8K x10 |
|---|---:|---:|---:|---:|---:|---:|
| `SPEC=1` | 117.1, 117.0 | 60.7, 60.8 | 61.9, 62.0 | 64.3, 64.2 | 64.5, 64.9 | 64.0, 63.8 |
| `SPEC=3` | 115.8, 115.8 | 58.3, 58.0 | 60.5, 60.3 | 63.8, 63.9 | 63.8, 63.8 | 69.7, 69.6 |

On fresh code and math DFlash 2 wins: +9% end to end including prefill, HumanEval 62.8 -> 52.3 s, GSM8K 50.6 -> 48.9 s, 3408 of 5564 drafts accepted over 1148 verify steps against 1712 of 2996 over 725. It loses 1-4% on copy, edit, chat and prose. Break-even on this GPU is about 3.6-4 tokens per step (an 8-row verify of 53-55 ms plus a 5 ms draft against a 15-17 ms plain step), so chat at 3.0 and prose at 2.3-2.5 cannot pay, and the gate uses the drafter on only 54 of 1019 chat tokens' steps. The keep gate (code/math >= 3.8 and chat >= 3.3 tokens per step, and an end-to-end win on non-copy code and chat without a copy regression) is met on code and missed on chat, so `SPEC=3` stays on its branch, not merged. What would change that: a cheaper 8-row verify, or a gate that sends only code-like contexts to the drafter.

## 2026-11-27: scoreboard at the end of the speed run

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; agent builds paused, but the desktop was in use (T3 renderer about 45% CPU, WindowServer 15%), which put this run 3-4% below the session's quiet runs on every row |
| Commits | main `e3d85e4` |
| Method | `nomnom bench <model> --reps 5` (tiers `--reps 3`); `build/profile <model> --bw 260 --pos 64,4000,12000,30000 --tokens 16 --warmup 4 --reps 3`; `nomnom bench <model> --streams 1,4,8,16 --reps 3`; `tools/eval/spec_workloads.py --reps 1` after a warm-up server |

| setting | pp512 tok/s | tg128 tok/s | TTFT 512 |
|---|---:|---:|---:|
| plain | 579.5 | 64.38 | 0.88 s |
| plain, `ATTN_COOP=2` | 576.6 | 64.67 | 0.89 s |
| `SPEC=1` | 576.1 | 98.45 | 0.89 s |
| `SPEC=1 ATTN_COOP=2` | 576.1 | 98.60 | 0.89 s |
| `SPEC=1 TOPK_MIN_W=0.2` (balanced) | 597.6 | 83.06 | 0.86 s |
| `TOPK_MIN_W=0.3` (turbo) | 644.7 | 69.09 | 0.79 s |
| plain, 2048-token prompt | 560.3 (pp2048) | 64.11 | 3.66 s |

Plain decode GPU ms by position: 15.61 / 17.69 / 18.77 / 21.13 at 64 / 4000 / 12000 / 30000, and 15.67 / 17.28 / 18.52 / 20.85 with `ATTN_COOP=2`. Concurrent greedy streams: 8 streams 140.5-143.4 tok/s aggregate (17.6-17.9 per stream), 16 streams 178.6-179.8 (11.2 per stream).

| workload tok/s | copy | edit | chat | prose1 | prose2 |
|---|---:|---:|---:|---:|---:|
| `SPEC=1` | 117.3 | 58.5 | 59.3 | 61.4 | 62.0 |
| plain | 54.9 | 57.1 | 59.6 | 61.9 | 62.9 |

The session's quiet runs at the same code (2026-11-26/27 entries above): plain tg128 66.8-67.7, `SPEC=1` 102.3-102.7, copy 117-123, chat 61.8-62.0. Against MLX's 25.2 and llama.cpp's 27.1 tok/s (2026-11-23): plain 2.6-2.7x and 2.4-2.5x, `SPEC=1` 3.9-4.1x and 3.6-3.8x, copy-heavy text 4.7-4.9x, 16 concurrent streams 7.1x MLX in aggregate.

## 2026-11-27: core fixes: copied logits, handoff counters, finite sentinels, one draft plan per shared step (#102)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; agent builds and tests paused |
| Commits | `13ecda6` against main `fc5c7b0` |
| Method | `nomnom bench <model> --reps 3` and `NOMNOM_EXP_SPEC=1 nomnom bench <model> --reps 3`, A B B A; `NOMNOM_EXP_SPEC=1 nomnom serve <model> --parallel 8` with `loadgen_mix.py` (greedy, 768 tokens, even streams rewrite a C file, odd streams write an essay, aggregate including prefill), A B B A |

| | `fc5c7b0` | `13ecda6` |
|---|---|---|
| tg128 plain | 69.03, 67.06 | 67.46, 66.97 |
| tg128 `SPEC=1` | 102.71, 102.67 | 102.71, 102.92 |
| 4 mixed speculative streams, aggregate | 86.1, 85.5 | 88.3, 88.7 |
| 8 mixed speculative streams, aggregate | 96.9, 96.8 | 95.2, 95.9 |

Correctness fixes, level on single-stream decode as expected. `nn_ctx_copy` now carries the source's logits (materializing lazy proxy logits first); a context reset zeroes the router's, argmax's and cooperative attention's handoff counters, and a failed multi-row step zeroes `argmax_rows`'; `t_exec_tiny` fails without the reset when the counters are left past every grid (a counter left at 3 passed by luck: the early "last" threadgroup usually still sees every logit). The argmax and proxy kernels use `-1e30` instead of `-INFINITY`.

The batch draft plan is now exact under the cost table: a dynamic program over streams maximises the step's expected tokens per row cost, each stream verifying none or enough drafts to reach `SPEC_MIN` (checked against brute force on 400 cases; one stream reproduces the single-stream gate). On the mixed load it is +3% at 4 streams and level at 8; the token totals differ because batch composition changes multi-row summation order.

Not a bug: the reported out-of-bounds read in `unembed_topk_merge` (and the same pattern in `dflash_topk_merge`) cannot happen. In the merge loop `ap + bp == o < K`, so `bp < K` at every load; Metal shader validation on the K = 64 case reports nothing. No guard was added.

## 2026-11-27: half2 NVFP4 decode upper bound (#107, killed)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; agent builds and tests paused |
| Commits | main `fc5c7b0` and two timing-only variants of `src/gpu/kernels/quant.h` (not committed) |
| Method | `build/profile <model> --bw 260 --pos 64,4000 --tokens 32 --warmup 8 --reps 3` and `nomnom bench <model> --reps 3`, base v1 v2 base |

The issue predicted +3-8% on single-row decode from exact half2 NVFP4 inner products, from `aluprobe2`'s 674 Gweights/s for half math against 506 for float math. Those rates were measured on cache-resident weights; from DRAM the same probe read 465-468 against 471-478. To bound what any cheaper NVFP4 math can buy in the real decode graph, two wrong-output variants replaced the decoder: v1 decodes each half2 pair with one shift and one mask instead of `q_e2m1h8`'s two shifts, two masks and an or (about 80% less decode ALU), v2 additionally halves the dot products.

| | GPU ms per token at 64 / 4000 | tg128 | prefill, one 512 chunk |
|---|---|---|---|
| base | 14.86, 15.01 / 16.93, 17.01 | 67.14, 67.29 | 607.9, 607.8 |
| v1, near-free decode | 14.74 / 16.68 | 68.66 | 634.0 |
| v2, v1 and half the dots | 14.75 / 16.68 | 68.72 | 633.2 |

Removing almost all of the decode ALU buys decode +2.2%; halving the multiplies buys nothing more. An exact half2 scheme keeps today's decode and changes only the products, so it is bounded well below that 2.2%, under the prediction. Killed. The 16-row half of the issue was killed earlier (2026-11-27, 16-row dense GEMV).

Prefill is the stage that is ALU-sensitive: the same near-free decode in the MMA staging gives +4.3%. No code layout can make the decode one rotate and one mask (a half needs the code's sign at bit 15 and its magnitude at bits 11-9; translates of that bit pattern cannot tile a 32-bit word), so a re-laid-out format saves at most one or two of the five operations per pair; that is a bound for the NNQ v4 work (#81), not a plan.

## 2026-11-27: suffix automaton drafter and decline recovery (#104, part 1)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; agent builds and tests paused |
| Commits | `sam-104` against main `13ecda6` (engine of `96d4668`) |
| Method | `NOMNOM_EXP_SPEC=1 nomnom bench <model> --reps 3`, A B B A; `NOMNOM_EXP_SPEC=1 nomnom serve <model>` with `tools/eval/spec_workloads.py --reps 1`, A B B A, then B twice more; `build/spec_replay` on the recorded outputs |

| tok/s | bench tg128 | copy | edit | chat | prose1 | prose2 |
|---|---|---:|---:|---:|---:|---:|
| `13ecda6` | 102.79, 102.20, 102.62 | 121.8, 123.7 (123.5, 123.9 earlier) | 60.8, 60.9 | 61.8, 60.7 | 64.2, 62.2 | 64.3, 64.9 |
| automaton alone | 100.87, 100.91 | 57.9, 57.8 | 60.1, 60.1 | 63.5, 63.4 | 64.1, 63.9 | 64.5, 64.4 |
| automaton, refresh, recovery | 100.88, 100.85, 101.62 | 142.3, 149.4, 149.4 (134.0 in a disturbed run) | 61.1, 61.0, 61.0 | 62.8, 63.2, 63.0 | 63.4, 63.7, 63.6 | 65.1, 64.5, 64.8 |

The automaton alone broke copy: 64 verify steps and 138 of 256 drafts accepted over 4,291 tokens, against 406 steps and 3,653 of 4,806. Replaying the recorded copy output offline reproduced both counts exactly. A long match (19 tokens) missed all 7 drafts at position 274, the 17+ bucket fell from its 0.9 prior to 0.43, and the gate, which learns only from what it verifies, never drafted a long match again. Relaxing a bucket toward its prior on every declined draft fixes it: copy +21% (123 -> 149 tok/s), 312 verify steps and 3,728 accepted. Offline the automaton drafts better than the n-gram index on copy (8.57 against 7.74 tokens per step with every draft verified) and finds more but less precise matches on edit (40% against 43% per draft). Refreshing the matched state's suffix-link ancestors recovered part of edit offline (modeled 1.033 -> 1.039 against the index's 1.047); live, edit is level. Chat produced different text (1,275 against 1,536 tokens), so its +2% compares different outputs. Bench: 19 verify steps, 88 of 98 drafts accepted, 36 plain steps, against 17, 85 of 97, 38: more verified tokens in the same 55 steps, 1% slower.

What did not help: other bucket priors (0.5 everywhere, 0.7/0.8) and the old length buckets (capped at 8) all gave the same offline copy speedup once recovery was in; the bucket split matters little next to recovery.

## 2026-11-27: active-range context state, background prefix-cache writer, incremental chat (#109)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; agent builds and tests paused |
| Commits | `cache-109` against main `caf6fe7` |
| Method | a harness timing `nn_ctx_copy`, `nn_ctx_save`, `nn_ctx_load` and `nn_ctx_snapshot` at ctx 16384 (median of 7/5/5/5), A B B A; `nomnom chat --stats -n 128` over six scripted turns, A B B A (the old binary's own TTFT; the new one's from the turn's start of context work to its first token); `nomnom serve --prefix-cache` with a 700-token greedy stream and, 4 s in, a 3,964-token prompt whose last 512-token boundary is saved, A B B A |

| | `caf6fe7` | `cache-109` |
|---|---|---|
| copy at 512 / 4096 / 12000 positions | 6.74, 6.94 / 6.47, 6.52 / 6.55, 6.58 ms | 1.42, 1.47 / 3.25, 2.93 / 5.75, 5.03 ms |
| save | 230.7, 209.3 / 188.8, 184.7 / 191.3, 207.0 ms | 25.3, 23.7 / 120.1, 87.2 / 407.8, 177.9 ms |
| load | 65.1, 61.2 / 70.3, 63.5 / 64.5, 70.2 ms | 12.5, 12.5 / 29.8, 31.1 / 52.8, 48.3 ms |
| capture only (`nn_ctx_snapshot`) | | 3.8, 4.1 / 15.8, 15.3 / 31.2, 29.5 ms |
| snapshot file | 710.1 MB at every position | 106.1 / 307.4 / 566.5 MB |
| chat TTFT, turns 1-6 | 171-180, 184, 239, 268, 292, 335 ms | 177-213, 135, 136, 145, 144, 128 ms |
| serve: longest stream gap while the long prompt prefills and saves | 721, 703 ms | 577, 575 ms |

At 512 positions copy is 4.7x faster, save 9x, load 5x and the file 6.7x smaller; past 12,000 positions most of the KV is in use and the gains shrink (load 1.3x). The 12,000-position save varies with the SSD (178-408 ms); the capture that the server now runs on its scheduler thread takes 30 ms there. Chat TTFT no longer grows with the conversation: turn 6 drops 335 -> 128 ms; the remaining ~130 ms is the latency of a short prefill call, not the history. In serve the save had added 130-145 ms to the longest gap of a concurrent stream; the remaining 575 ms is the 256-token prefill slice the scheduler interleaves, which this change does not touch.

## 2026-11-27: sampled speculative decoding and mixed greedy/sampled batches (#103)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; agent builds and tests paused |
| Commits | `spec-103` (`29a0297`) against main `caf6fe7` |
| Method | `NOMNOM_EXP_SPEC=1 nomnom serve <model>` with `tools/eval/spec_workloads.py --reps 1 --temperature T --seed 7`, A B B A per temperature, greedy again B A B A; `nomnom bench --reps 3` with `SPEC=1`, A B B A; `nomnom serve --parallel 8` with `loadgen_mix.py ... 0.7 mixed` (even streams greedy copy, odd streams essays at temperature 0.7, aggregate including prefill), A B B A |

| tok/s | copy | edit | chat | prose1 | prose2 |
|---|---:|---:|---:|---:|---:|
| temperature 0.6, `caf6fe7` (no speculation when sampled) | 55.7, 55.9 | 58.0, 57.8 | 59.7, 59.3 | 63.8, 63.7 | 64.4, 64.6 |
| temperature 0.6, `spec-103` | 143.9, 144.1 | 58.4, 57.8 | 62.5, 61.9 | 63.0, 61.8 | 64.0, 61.3 |
| temperature 1.0, `caf6fe7` | 55.2, 56.3 | 57.7, 58.4 | 61.2, 61.3 | 62.4, 62.6 | 64.1, 64.0 |
| temperature 1.0, `spec-103` | 137.8, 138.0 | 58.5, 58.6 | 60.6, 60.8 | 61.7, 62.1 | 63.2, 63.3 |
| greedy, `caf6fe7` | 149.1, 149.3, 149.0, 148.2 | 60.9, 61.0, 60.8, 60.8 | 62.8, 62.9, 62.7, 62.7 | 63.5, 63.4, 63.5, 63.2 | 64.4, 64.5, 64.7, 64.2 |
| greedy, `spec-103` | 149.2, 135.0, 149.0, 149.1 | 60.9, 59.8, 60.8, 60.9 | 60.1, 62.9, 62.8, 62.8 | 60.7, 63.8, 63.4, 63.6 | 61.2, 64.6, 64.4, 64.3 |

Sampled copy-heavy text speculates as greedy does: at temperature 0.6, 3,742 of 3,885 drafts accepted over 307 verify steps, +158%; at 1.0 +150%. Sampled edit, chat and prose produce different text under the two builds (multi-row logits differ from decode in f32 summation order, so the same seed diverges), so those columns compare different outputs; they are level within that. Greedy is unchanged: the first A B B A pass had one slow workload in each B run (copy 135.0, chat 60.1), the B A B A recheck is level everywhere, and the token streams were identical in every run. The single-stream greedy plain step now takes the GPU's pick instead of a CPU argmax over the full logits; expected 0.5-0.8 ms per plain step, measured level (bench `SPEC=1` 101.35, 100.53 against 101.16, 100.87). Mixed batches: a group with a sampled request used to drop speculation for every stream in it; now the greedy copy streams keep verifying. 4 streams 82.7, 82.7 -> 86.6, 87.4; 8 streams 84.3, 94.2 -> 94.0, 97.1 (aggregate including the 1,500-token copy prompts' prefill).

Exactness: on the zero-unembedding checkpoint, sampled generation with and without speculation is token-identical over every seed tried, at temperature 1 with top-k 2, with top-k/top-p/min-p, and with negative frequency and presence penalties that make acceptance depend on the penalty window's exact contents (t_spec).

## 2026-11-27: shared-KV and row-ordered global split attention in multi-row steps (#106, both killed)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2`; agent builds and tests paused |
| Commits | `attn-106` (shared kernels) and `attn-106b` (row-fastest grid) against main `d39ed15`, each also built with sharing off as the baseline |
| Method | `build/profile <model> --bw 260 --pos P --tokens 4 --warmup 2 --reps 3 --rows 4,8,16 --rows-consecutive --text README.md`, off on on off at P = 4000, 12000, 30000 |

Global visits past 1024 keys run the decode split kernels once per verify row, so an R-row step of one sequence names R times the context's global KV. Two ways to read it once:

- **Shared threadgroups** (`attn_dec_qk_rows_shared`, `attn_dec_pv_rows_shared`): one threadgroup per (chunk, kv head, group of up to 4 consecutive rows with the same chunk size) loads each K and V row once and runs every row's arithmetic in the per-row kernels' order; bit-identical outputs (t_rows, 248 comparisons).
- **Row-fastest grid**: the per-row kernels unchanged, the grid reordered to (row, kv head, chunk) so the rows reading one chunk run back to back.

Long-context attention group, ms per step (two runs each):

| | 4 rows | 8 rows | 16 rows |
|---|---|---|---|
| per-row, 4000 positions | 1.94, 1.95 | 3.78, 3.82 | 7.45, 7.48 |
| shared, 4000 | 3.31, 3.34 | 6.12, 6.12 | 11.70, 11.71 |
| row-fastest, 4000 | 2.34, 1.99 | 3.87, 3.87 | 7.53, 7.58 |
| per-row, 12000 | 4.46, 4.69 | 8.76, 8.76 | 18.04, 17.21 |
| shared, 12000 | 6.89, 6.55 | 12.56, 12.39 | 24.79, 24.29 |
| per-row, 30000 | 10.17, 10.08 | 19.95, 19.80 | 39.15, 39.46 |
| shared, 30000 | 14.31, 14.35 | 27.46, 27.45 | 53.96, 53.96 |
| row-fastest, 30000 | 10.35, 10.29 | 20.65, 20.67 | 40.60, 40.43 |

Both lose or tie. The per-row kernels already get the rows' rereads from the cache: at 30,000 positions one row's attention is DRAM-bound (4.27 ms for 0.98 GB, 89% of the floor) and every further row costs about 2.4 ms, the same gigabyte at about 400 GB/s from the cache, so the step reads 150-155% of the DRAM floor's bytes per unit time. Reordering cannot improve on reuse the cache already provides. The shared kernels remove the rereads but run their rows one after another inside each threadgroup, with every row's q re-read from threadgroup memory per key and a quarter of the threadgroups; they become latency- and ALU-bound. What would actually cut the 39 ms of a 16-row step at 30,000 (a third of its 118 ms) is doing the group's math on simdgroup matrices, the rows times heads as the query side of one MMA per K tile, as `attn_prefill` does for prefill chunks, split over key chunks for parallelism. That is the next attempt; at 4,000 positions every layout is within noise of the per-row kernels.

Kept from this work: `build/profile --rows-consecutive` measures the one-sequence steps without the R independent contexts and the prefill-path trace, which ran out of GPU memory past about 12,000 positions; and `tests/gpu/gpu_test.h` releases each suite run's buffers before the next, so `t_rows --mutate` peaks at 4.9 GB instead of 48.7 GB (the macOS memory limit killed it once the suite grew).

## 2026-11-27: continuous depth batching of the loop core (#95, killed by measurement)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2` |
| Commits | main `66516c7` |
| Method | `build/routes_dump <model> <out> --text bench/data/{origin-of-species,sampler-c}.txt --tokens 2000 --window 2048`, then `tools/eval/loop_depth_union.py <out> 300` |

The proposal: stagger streams across the three passes of the looped core (layers 6-17 run three times per token) so that one read of a loop layer serves cohorts at passes 1, 2 and 3 together, for "2-3x weight reuse". Counting reads shows there is none to gain: a batched step already reads each loop layer once per pass for all its streams, three reads per 3n tokens; depth batching also needs three reads (one per tick) for the same 3n tokens. The only possible difference is how many distinct experts each read covers, which the router traces measure: 3n tokens at random, widely spaced positions stand in for independent streams; per loop layer, a batched read is the union of their experts at one pass, a depth-batched read the union of three cohorts of n at passes 1, 2 and 3.

| distinct experts per loop-layer read | 3 streams | 6 | 9 | 12 | 15 |
|---|---|---|---|---|---|
| prose, batched | 19.13 | 30.18 | 37.76 | 43.70 | 47.90 |
| prose, depth-batched | 20.06 | 31.63 | 39.67 | 45.91 | 50.43 |
| code, batched | 18.89 | 30.22 | 38.24 | 44.30 | 49.37 |
| code, depth-batched | 19.45 | 31.14 | 39.50 | 45.88 | 51.20 |

Depth batching reads 3-5% more expert bytes (tokens at the same pass agree on experts slightly more than tokens at different passes), and each token would take three ticks instead of one step. Killed; no kernel work.

## 2026-11-27: blocked issues (#70, #65)

- #70, private vulnerability reporting: GitHub only offers it on public repositories (`PUT /repos/pinklabshq/nomnom/private-vulnerability-reporting` returns 404 while the repository is private). Blocked until the repository goes public; nothing to change in the code.
- #65, the test suite on M1, M2 and M3: the only machine available to this run is the M4 Pro. Blocked on hardware; the kernel tests need no checkpoint, so whoever has those Macs can run `make check` there.

## 2026-11-27: verify-time singleton tail-expert pruning (#110, killed)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC Power, `powermode 2` for the timings; the acceptance sweep after 01:37 ran on battery, marked below |
| Commits | branch `verify-prune` `c8d1652` against main `3b60236`, not merged |
| Method | `build/profile ~/models/inkling-2-mini-q4.nnq --bw 260 --pos 2000 --rows 4,8,16 --rows-consecutive --text ~/models/evals/corpus/short.txt --tokens 16 --warmup 4 --reps 3`, A B B A (prune 0 / 0.30, renorm 1), under `~/.cache/nomnom/gpu.lock`; `NOMNOM_EXP_SPEC=1 [NOMNOM_EXP_VERIFY_PRUNE=t NOMNOM_EXP_VERIFY_RENORM=1] nomnom bench ~/models/inkling-2-mini-q4.nnq --reps 3`, A B B A, AC; the finer threshold sweep used `--reps 2 --json` on battery, so its tok/s are not quoted |

`moe_group_rows` now reads the router weights beside the ids. A singleton expert outside its row's top four and below `t` times that row's largest weight loses its entry: no tile reads it, and its slot becomes id -1 with weight 0. A second row's expert is never touched. `VERIFY_RENORM` restores each row's pre-prune total.

| consecutive rows at position 2000 | pruned ms | unpruned ms | gain | experts/visit, pruned | unpruned |
|---|---:|---:|---:|---:|---:|
| 4 | 28.69, 29.36 | 30.94, 31.26 | -6.8% | 12.71 | 15.21 |
| 8 | 41.19, 41.78 | 43.91, 45.00 | -6.8% | 18.62 | 21.75 |
| 16 | 69.55, 69.83 | 73.57, 74.33 | -5.8% | 28.29 | 31.85 |

Decode at R = 1 (16.66-17.06 ms), prefill (578-588 tok/s), and the 0.30 threshold's threshold at 0.25/0.35/0.50 all stayed in the same band; 0.50 at R = 4 reached 28.10 ms but cost more at R = 8 (43.58). The expert count falls only 11-16%, not the predicted 30-42%: preserving every top-four and every shared expert leaves few singleton tails at R = 4-16.

End to end it loses. With `NOMNOM_EXP_SPEC=1` on `nomnom bench --reps 3` (AC, A B B A; the second A of that order was invalidated by the machine switching to battery and is not used): tg128 102.81 tok/s unpruned against 87.49 and 87.83 pruned (-15%). The verify step is faster, but the pruned logits change the target's picks: on the synthetic tg128 prompt 88 of 98 drafts are accepted unpruned and 64 of 81 pruned, and the number of plain fallback steps rises 36 -> 52. The loss is a cliff, not a slope. On the same bench on battery (counters only, no speeds): thresholds 0.10, 0.12, 0.15 and 0.18 leave the acceptance counters exactly at 88/98 and 19 verify steps, because no expert is dropped; 0.20 drops the same set as 0.30 and the counters fall to 64/81 with 21 steps and 52 plain steps. There is no threshold between them that drops a useful number of experts without losing drafts.

Quality at 0.30 was inside the balanced tier, which is not the blocker: GSM8K 96/100 against the SPEC=1 run's 98/100, HumanEval 83/100 against 83/100, IFEval 90/100 against 88/100, needle 7/9 at 32k against 8/9, and toolcall 21/30 (no baseline). A renormalization to 1 initially collapsed GSM8K to 17/100 because the router's weights sum to `route_scale` (8); the final code preserves each row's pre-prune total and the 96/100 above is with that fix.

Killed: the verify step gains 6-7% but speculative decoding loses 15%, and a threshold low enough to leave acceptance untouched prunes almost nothing. The branch is kept for the record, not merged. The R = 4 target of #84 (25 ms) remains; this route does not reach it.

## 2026-11-28: DFlash 2 hybrid behind SPEC=3 on the speculative workloads (parked)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; battery power for the workload A/B (marked), AC for the static bench numbers quoted elsewhere |
| Commits | branch `spec-dflash3` `43981be` (feature `70f10c9`) against main `3b60236`, not merged |
| Method | `NOMNOM_EXP_SPEC={1,3} build/nomnom serve ~/models/inkling-2-mini-q4-dflash.nnq --port 8096 --ctx 32768 --parallel 1`, `tools/eval/spec_workloads.py --url http://127.0.0.1:8096 --label {s1a,s3a,s3b,s1b} --reps 1 --only copy,edit,chat,prose1,prose2`, A B B A; the 8.8K prefill check used `nomnom bench --prompt-tokens 8800 --decode 1` |

| decode tok/s | copy | edit | chat | prose1 | prose2 |
|---|---:|---:|---:|---:|---:|
| SPEC=1, A (`s1a`) | 145.4 | 60.5 | 62.2 | 61.7 | 64.5 |
| SPEC=3, B (`s3a`) | 141.5 | 59.5 | 62.3 | 62.6 | 63.6 |
| SPEC=3, B (`s3b`) | 141.6 | 59.9 | 62.1 | 63.5 | 64.9 |
| SPEC=1, A (`s1b`) | 147.9 | 60.5 | 62.4 | 62.9 | 63.9 |

SPEC=3 is level on chat (62.1-62.3 against 62.2-62.4), +1-2% on the prose prompts, -1% on edit and -2 to -4% on copy. It does not meet the issue's done-when (chat/prose above plain, copy no worse than SPEC=1).

The drafter was barely used: on copy 39 calls and 34 verify steps, 44 of 141 drafts accepted (31%); on edit 9 calls, on chat 6, on prose 2 and 1, with **0** verify steps on the last four. The gate correctly declined after its probes: 31% acceptance on 8-row verify costs 2.7 decode steps, so it needs about 3.7 accepted tokens per step, and a short copy burst does not reach that. The probes themselves cost the copy workload its 2-4%: the first step bets one draft, and every failed probe backs off to at most one per 192 speculative steps. Errors: none.

The exactness layer is sound. `t_dflash` compares the converted drafter with the torch reference and covers asynchronous ingestion, overwritten captures, truncation, copy and windowed prefill; `t_specdflash` runs SPEC=3 through the public API, requires greedy tokens identical to SPEC=0 on three tiny prompts, and checks the mirror across copy, appended prompt, batched row and reset; `make check` is 46/46 with every kernel covered. A raw completion prompt with a strong DFlash acceptance earlier ran 30.7 -> 49.4 tok/s on battery, but the chat-template and spec workloads do not reproduce it, so it is not a result.

Parked, not merged. The next attempt at DFlash should wait for the verify step itself to get cheaper (#84); at 8 rows it is 44.5 ms against a 16.8 ms decode, and no scheduling can make 31% acceptance pay for that. What did not help: lowering the calibration prior or trusting the selector confidence directly (overconfident, 0-of-6 first steps); the logistic + per-position calibration and the single-draft probe are what keep it from being worse than SPEC=1, but they do not create a gain on these workloads.

## 2026-11-28: lane-dot w2 tiles for small expert tiles (#84 attempt, killed)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; battery power (AC unavailable; the user allowed battery runs) |
| Commits | branch `perf-w2lane` `41b29e9` against main `8b8f195`, not merged |
| Method | `build/profile ~/models/inkling-2-mini-q4.nnq --bw 260 --pos 2000 --rows 4,8,16 --rows-consecutive --text ~/models/evals/corpus/short.txt --tokens 16 --warmup 4 --reps 3`, A B B A (main, lane, lane, main) |

A tile of at most four entries cannot fill the MMA's eight input rows, so half its multiply work is discarded. The lane path gives one warp an output row, walks K once and decodes each weight byte for all four entries, which `act` packs two per word. Each weight row is read once per tile instead of once per half-empty fragment.

| consecutive rows at position 2000 | lane ms | main ms | change |
|---|---:|---:|---:|
| 4 | 35.61, 35.68 | 30.63, 29.79 | +18% slower |
| 8 | 48.93, 48.95 | 43.87, 43.72 | +12% slower |
| 16 | 79.22, 79.47 | 72.26, 73.48 | +9% slower |

Decode at R = 1 (16.58-16.75 ms) and prefill (587 tok/s) were unchanged. `t_rows` passes on both expert formats, including the new kernel's class-0 tiles.

The tensor units win even at half occupancy: the lane path replaces one 8x8 MMA with up to four scalar dots per weight, and the ALU cannot keep up with the B fragment's wasted half. The class-0 tiles are not the reason R = 4 is at 30 ms. What remains is w13 at 79% of its byte floor, w2 at 67% (the half-empty MMA), q/k/v at 61% and the launch-bound message gates and attn_res at 5-10%; no single kernel rewrite in this direction closes the gap to 25 ms. The R = 4 target stays open.

What did not help: giving each warp eight rows sequentially (the measured variant) or one row (prototype, worse cache locality); both lose to the MMA.

## 2026-11-28: local attention split and ATTN_COOP on the verify headroom (#84)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; battery power (AC unavailable; the user allowed battery runs) |
| Commits | main `8dc1b7d`; the split prototype is in worktree `perf-attn-split`, not committed/merged |
| Method | `build/profile ~/models/inkling-2-mini-q4.nnq --bw 260 --pos 2000 --rows 4,8,16 --rows-consecutive --text ~/models/evals/corpus/short.txt --tokens 16 --warmup 4 --reps 3`, A B B A, under `~/.cache/nomnom/gpu.lock` |

Plain decode at position 2004 has the local visits at 32% of their byte floor (2.01 ms against 0.65) because `attn_fused` runs one threadgroup per KV head. `ATTN_COOP=2` splits each local visit over two threadgroups per head and was measured against the default:

| e00 | ATTN_COOP=0 | ATTN_COOP=2 |
|---|---:|---:|
| attention group, ms/token | 2.011, 2.021 | 1.606, 1.620 |
| decode GPU, ms/token | 16.60, 16.22 | 15.89, 15.89 |
| R = 4 attention | 3.57, 3.62 | 3.58, 3.63 |
| R = 8 attention | 5.83, 6.03 | 5.92, 5.90 |
| prefill, tok/s | 587.1 | 586.6 |

The knob buys about 0.4-0.5 ms per decode token at this context (2.5-3%), no change at R = 4-16 and no prefill change. It is a lossy tier already documented as balanced (KL 0.0086, dNLL -0.10%); it stays opt-in and is not made the exact default.

Forcing the split-K path for local visits at >= 512 keys (both the single-row graph path and the multi-row rows path) was worse or wrong. Single-row: attention 2.09/1.99 ms against 1.61/1.62 for coop, total decode 16.84/16.67 against 16.32/16.36. Multi-row: R4 30.54/30.85, R8 43.50/43.94, no gain. The rows split path also failed `t_exec_real` (4 of 9 top-1 misses across 1024 keys, max |dlogit| 11.4), so it is not usable without a ring/position fix; the worktree is not merged.

What remains for R = 4: w13 at 79% of its floor, w2 at 67% (the half-empty MMA), q/k/v at 61%, and the launch-bound message gates/attn_res. The 25 ms target is still open.

## 2026-11-28: two greedy steps in flight for a lone serve request (#89 part 1)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; battery power (AC unavailable; the user allowed battery runs) |
| Commits | `cf99b99` on main `91ff441` |
| Method | `build/nomnom serve ~/models/inkling-2-mini-q4.nnq --port 8091 --ctx 16384 --parallel 1`, then `tools/eval/spec_workloads.py --url ... --reps 2 --only prose1,chat`, A B B A (main, pipeline, pipeline, main) |

`nn_step_batch` ran one synchronous greedy step at a time from `serve`, while `nn_generate` keeps two in flight. The new `nn_step_submit`/`nn_step_wait`/`nn_step_cancel` API exposes the executor pipeline; a lone greedy request submits the known token and then a -1 step that consumes the GPU's pick, waits the oldest and queues another while the newer runs. The in-flight steps are drained before the request joins a multi-request step and cancelled when generation ends.

| decode tok/s | prose1 | chat |
|---|---:|---:|
| main, A | 64.2, 64.3 | 61.9, 61.8 |
| pipeline, B | 65.6, 65.5 | 62.9, 63.0 |
| | +2.0% | +1.8% |

TTFT is unchanged (prose1 0.204 s, chat 0.516 s), and the generated bytes are identical in all four runs (SHA-256 of each workload's content matches across labels). `make check` is 44/44. Three concurrent 64-token requests, max_tokens 1/2/3, and a greedy plus a sampled request together all completed with the expected token counts; no errors. Multi-request steps still run `nn_step_batch` and are unchanged, so multi-stream serve decode is untouched.

Part 2 of #89 (packed/chunked prefill for concurrent prompts) remains open.

## 2026-11-28: fusing the y bf16 pack into the MLP norm (#84 attempt, killed)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; battery power |
| Commits | branch `perf-fuse-yb` `3538035` against main `81c6270`, not merged |
| Method | `build/profile ~/models/inkling-2-mini-q4.nnq --bw 260 --pos 2000 --rows 4,8,16 --rows-consecutive --text ~/models/evals/corpus/short.txt --tokens 16 --warmup 4 --reps 3`, A B B A |

Loop-core MLP layers produced `y` f32 with `rmsnorm_w`, then launched `moe_ybf_rows` to write its bf16 pair layout for the w13 lane tiles. `rmsnorm_w_pack` writes both in one kernel, removing 48 launches per step. `t_rows` checks the f32 rows bit for bit against `rmsnorm_w` and the packed pairs against the old pack's formula; `t_exec_real` and `t_exec_tiny` pass.

| consecutive rows at 2000 | fused ms | main ms |
|---|---:|---:|
| 4 | 29.85, 30.79 | 30.67, 30.54 |
| 8 | 42.72, 43.87 | 42.40, 43.98 |
| 16 | 73.51, 73.15 | 72.87, 71.90 |

Decode at R = 1 (16.27-16.98 vs 16.52-16.75) and prefill (589.1-589.3 vs 589.1-589.3 tok/s) are unchanged. The 48 launches and the y pack read/write are inside run-to-run spread; the step is dominated by expert weights and the MMA input waste, not dispatch count. Not merged.

## 2026-11-28: sharing prefill slices between waiting prompts (#89 part 2 attempt, killed)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; battery power |
| Commits | branch `prefill-fair` `0071eed` against main `ae7d558`, not merged |
| Method | `serve ~/models/inkling-2-mini-q4.nnq --ctx 4096 --parallel 8`, one 1,234-token prompt sent first and seven 25-token prompts 20 ms later, streaming client times the first delta; A B B A; also one 1,234-token prompt alone, three repetitions |

`prefill` gave the whole budget to the earliest prompt; a short prompt behind a long one waited for the whole long prefill. The experiment shares the per-turn budget equally among waiting prompts.

| first token, s | one long alone | 7 shorts behind it | long in that run |
|---|---:|---:|---:|
| main | 2.29 (2.34, 2.29, 2.28) | 3.38-3.47 | 3.37-3.47 |
| 256-token slice | 2.50 (2.54, 2.50, 2.50) | 2.33-2.36 | 3.85-3.87 |
| 512-token slice | 2.32 (2.32, 2.28, 2.29) | 3.47 | 3.53 |

A 256-token share gives the queued shorts 30% lower TTFT but costs the lone long prompt 9%; a 512-token slice removes both the cost and the gain. The shorts still wait about 2.3 s, far from the issue's 300 ms target, because they are admitted while the long prompt is already inside a blocking prefill call; real packing of several prompts into one prefill batch, not slice sharing, is what part 2 needs. Not merged.

## 2026-11-28: fair serving comparison, 24 GB M4 Pro (Splash, MTPLX, MLX-Serve)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC power, 100%, `powermode 2` |
| Commits | `b7a691f` |
| Method | Real prose from `~/models/evals/corpus/short.txt`, four disjoint 3,000-character windows per repetition, 256 greedy output tokens, raw `/v1/completions`, context 2,048. Single = four requests sequentially, decode after the first token. Four streams = the same four at once, completion tokens / wall (includes prefill and queueing). Warmup discarded, prompts never reused. Client: `bench/serving_bench.py`. Engines: `NOMNOM_EXP_SPEC=1 build/nomnom serve ... --parallel 4`; `splash serve --draft-model ... --max-memory 18G --max-concurrent-requests 4`; `mtplx serve --generation-mode mtp`. |

| Engine | Weights | Single tok/s | Four streams tok/s |
|---|---:|---:|---:|
| nomnom, prompt lookup | q4, 14.71 GB | 68.0 (57.0-87.6, n=12) | 60.8 (44.7-65.0, n=3) |
| Splash 1.7.3, DFlash2 | IQ4_NL, 17.63 GB; 36% of expert slots streamed at 18G | 40.7 (27.8-47.0, n=8) | 38.6 (37.0-40.1, n=2) |
| MTPLX 2.13.3, MTP | FP16, 18.84 GB | 37.1 (32.6-52.9, n=3; one prompt refused 507) | refused (507) / truncated |
| MLX-Serve 26.11.4, drafter | 8-bit, 18.1 GB | did not load: needs 20.5 GB free, 17.7 available | - |
| MLX 4-bit / llama.cpp IQ4_NL | 17.31 / 17.63 GB | 25.2 / 27.1 (2026-11-23 plain, not rerun) | - |

A cooled pair, five-minute idle before each, gave nomnom 84.7 single / 63.8 four against Splash 35.3 / 38.4; a later hot pair gave 57.3 / 50.0 against 40.7 / 38.6. The honest range is 1.4-2.4x single and 1.3-1.7x four. The public claim is "about 1.5-1.7x on real prose", not 4x. The 4x figure was 102.5 synthetic `tg128` with SPEC divided by 25.2 plain MLX `tg128`, a speculative synthetic workload against a non-speculative one. Full protocol, per-run spread and commands: `bench/results/2026-11-28-serving-24gb.md`. Raw records: `bench/results/2026-11-28-*.json`.

## 2026-11-28: matched 4-bit serving comparison (supersedes the mixed-format pass)

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC power, 100%, `powermode 2` |
| Commits | `b7a691f` (nomnom); Splash 1.7.3; MTPLX 2.13.3; MLX-Serve 26.11.4; oMLX 0.8.4; llama.cpp `1f8baae`; MLX-LM 0.32.3.dev28 |
| Method | Every engine on a 4-bit-class build, four disjoint 3,000-character prose windows, 256 greedy tokens, 2K context, raw `/v1/completions`, each engine's own speculative path. Single = four sequential requests; four streams = the same four at once. Warmup discarded, prompts never reused. Client `bench/serving_bench.py`; oMLX `bench/omlx_nonstream.py` because it buffers SSE. |

| Engine | 4-bit build | Spec | Single tok/s | Four streams tok/s |
|---|---|---:|---:|---:|
| nomnom | NVFP4 14.71 GB | prompt lookup | 76.7 (58.6-91.6, n=8) | 64.1 (64.1-64.2, n=2) |
| MLX-Serve | oQ4e 16.21 GB | DSpark block 8 | 48.4 (48.1-48.9, n=8) | 37.0 (36.4-37.7, n=2) |
| oMLX | oQ4e 16.21 GB | MTP | 46.2 (40.6-59.0, n=4) | 45.2 (non-stream) |
| MTPLX | NVFP4 16.02 GB | MTP | 41.6 (36.7-46.6, n=2; third 96 tokens, fourth 507) | refused 507 |
| Splash | IQ4_NL 17.63 GB | DFlash2 | 39.8 (28.4-63.4, n=8) | 37.5 (36.2-38.8, n=2) |
| llama.cpp | IQ4_NL 17.63 GB | n-gram lookup | 25.5 (22.2-28.2, n=8) | 46.6 (40.2-53.1, n=2) |
| MLX-LM | affine 4-bit 17.33 GB | none | 24.4 (24.1-24.5, n=8) | 19.5 (19.3-19.8, n=2) |

Against the strongest 4-bit competitor on each metric, nomnom is 1.58x single (MLX-Serve 48.4) and 1.38x four-stream end-to-end (llama.cpp 46.6); against Splash 1.93x and 1.71x. Counting only the decode window, the four-stream aggregate is nomnom 70.7, MLX-Serve 48.5, llama.cpp 47.3, oMLX 45.1, Splash 40.0, MLX-LM 24.3: nomnom 1.46x and 1.49x against the two strongest. The 4x figure was synthetic SPEC `tg128` 102.5 against plain MLX `tg128` 25.2. nomnom and Splash were rerun last, under the same conditions as the other five; an earlier nomnom run measured 68.0/60.8. The earlier mixed-format table in this ledger (MTPLX FP16, MLX-Serve 8-bit) is superseded.

Memory flags that were required: MLX-Serve `--skip-mem-preflight --os-reserve-gib 0 --prefill-chunk 256` (18.0 GB preflight vs 17.7 GB free); oMLX `--memory-guard-gb 20` (default guard ceiling 15.8 GB for a 17.16 GB model); llama.cpp `--cache-type-k q4_0 --cache-type-v q4_0` for four 2K slots; MLX-LM `--kv-bits 8 --prefill-step-size 128 --prompt-cache-size 1` to avoid a Metal OOM. MTPLX's 4-bit pack still refuses a second concurrent request. Full protocol and per-engine caveats: `bench/results/2026-11-28-serving-24gb.md`. Raw records: `bench/results/2026-11-28-4bit-*.json` and `2026-11-28-fair-24gb-*.json`.

## 2026-12-01: official precision from the checkpoint directory

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC power, `powermode 2`, `iogpu.wired_limit_mb=21504`; other user applications open, swap 3.4-4.2 GB in use |
| Commit | `6c889e8` |
| Model | `~/models/inkling-2-mini` (official safetensors: BF16 dense and unembedding, NVFP4 and MXFP8 experts), 18,886 MB resident |
| End to end | `nomnom bench --reps 3`, two runs: pp512 579.2 / 558.0 tok/s, tg128 40.95 / 39.59 tok/s, TTFT 884 / 918 ms. Speculation is always on; on the synthetic ids it accepts 17 of 40 drafts in 19 verify steps. |
| Generation | `nomnom run -n 256 --stats`: a copy-a-passage prompt decodes at 58.8 tok/s (90.4% of drafts accepted); a short story prompt at 37.6 tok/s (26.9%). |
| Streams | `nomnom bench --streams 1,2,4,8 --text bench/data/short.txt`, 32-token prompts, median of 3: 38.9, 54.9, 78.4, 86.2 tok/s aggregate (step 25.7, 36.5, 51.0, 92.9 ms). |
| Serving | `bench/serving_bench.py`, protocol of 2026-11-28, `serve --ctx 2048 --parallel 4`: single 47.7 tok/s median (42.4-65.5, n=12), four streams 33.3 tok/s wall-clock aggregate (26.6, 44.4, 33.3). Four-stream TTFT reached 26 s: the prefill of four 700-900-token prompts under memory pressure dominates the wall time. |

### Quality

`nomnom ppl bench/data/short.txt --ctx 2048 --chunk 512 --kl ~/models/evals/ref-native-809382e/prefill` against the container build of the same official weights at `809382e`: 27,904 rows, KL 0 at every percentile, same top-1 100%, NLL 1.38066 on both (ppl 3.9775, top-1 71.69%). Removing the dense NVFP4/MXFP8 kernels and loading from the directory changed no logit.

### Against the earlier builds

| Build | pp512 | tg128 | Serve single | Serve four streams |
|---|---:|---:|---:|---:|
| 4-bit container, `b7a691f` | 548.4 | 57.8 | 76.7 | 64.1 |
| Official precision in the container, `809382e` | 557 | 38.1 | - | - |
| Official precision from the directory, `6c889e8` | 579.2 / 558.0 | 41.0 / 39.6 | 47.7 | 33.3 |

The dense weights are BF16 instead of NVFP4: a decode step reads about 3.7 GB of them (`docs/multirow.md`) instead of about 1 GB, which accounts for the drop from 57.8 to about 40 tok/s. Raw records: `bench/results/2026-12-01-m4pro-24gb-nomnom-official.json` and `2026-12-01-official-24gb-nomnom.json`.

## 2026-12-02: memory settings, expert cache from the SSD

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC power, `powermode 2`, `iogpu.wired_limit_mb` at the default; other user applications open |
| Commit | `7efdf01` (whole resident expert layers, the spinning hop thread, the plan bounded by the RAM the running apps leave) |
| Model | `~/models/inkling-2-mini` (official safetensors) |
| Protocol | `nomnom bench --memory <setting> --reps 2`, one process per setting, started once wired memory was back under 4 GB. Before each setting the checkpoint's pages are dropped from the page cache, so expert misses read the SSD. |

| memory | pool GB | pp512 | tg128 | TTFT ms | misses/token | SSD MB/s | predicted tg128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | 4.00 | 218.1 | 8.29 | 2357 | 83.5 | 6741 (part from memory) | |
| 6 | 6.00 | 216.4 | 11.12 | 2366 | 45.9 | 5270 | |
| 8 | 8.00 | 194.9 | 14.23 | 2627 | 23.2 | 3561 | 21-35 |
| lite (7.05) | 7.05 | 171.5 | 12.21 | 2989 | 32.6 | 4278 | |
| 10 | 5.98 | 220.4 | 19.57 | 2323 | 16.5 | 3762 | 28-35 |
| balanced (10.19) | 5.59 | 220.9 | 17.23 | 2319 | 16.0 | 3648 | |
| 12 | 3.97 | 237.7 | 23.37 | 2155 | 8.0 | 2935 | |
| auto (about 14.2) | 1.61 | 393.1 | 29.22 | 1303 | 1.6 | 3520 | about 35 |
| Full, same day at limit 21504 on a quieter Mac | - | 565 | 39.3-39.8 | | 0 | | |

At 10 GB and above the setting is split into whole resident layers and a smaller streamed pool; the pool column is the streamed part. `auto` sized itself to the RAM the apps left at that moment, about 14.2 GB of expert memory. Earlier the same day, with fewer apps holding memory, `auto` took 15.5 GB and decoded at 36.5 tok/s. Through the sweep the memory compressor grew from 0.9 to 4.1 GB as runs pushed app memory into it, and the plan counts compressed pages in full.

`auto` with other workloads (separate processes, same commit): a 4096-token prompt prefills at 530 tok/s, with tg128 23.3 tok/s after it. `--streams 1,4 --text bench/data/short.txt` gives 31.7 tok/s for one stream and 40.3 tok/s aggregate for four.

### Against the predictions

`auto` lands within 20% of the prediction (29.2 here, 36.5 with more room, against about 35). 8 GB and 10 GB miss by more than 20%, for two reasons:

- **More misses than simulated.** The cache simulation over route traces predicted 65 MB of expert reads per token at 8 GB; the engine reads 23.2 misses × 4.48 MB ≈ 104 MB. Speculative verification steps route several rows per visit and touch more distinct experts than the traces.
- **Reads do not overlap compute.** The GPU waits at each hop while the CPU reads that visit's misses at 3.5-3.8 GB/s. At 8 GB that is about 29 ms of reads on top of about 25 ms of compute per token, plus the hops: about 17 tok/s at best, 14.2 measured. The prediction assumed most reads would hide behind compute. Cross-pass prefetch, which reads a later pass's likely experts during the current one, is the planned fix.

### Quality

Cache mode reads the checkpoint's expert bytes unchanged, so logits are bit-identical to Full at every setting. `t_exec_real` checks this against Full on the real model, and `t_exec_tiny` checks every executor path with no layer resident, with one, and with all of them.

### Against other engines

The 4-bit references on this Mac decode at 25.2 tok/s (MLX) and 27.1 tok/s (llama.cpp). The official-precision `auto` at 29.2-36.5 tok/s is 1.16-1.45x MLX and 1.08-1.35x llama.cpp, without raising the GPU limit.

## 2026-12-02: compact precision and the expert-cache add-ons

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, 20-core GPU, macOS 27.2; AC power, `powermode 2`, `iogpu.wired_limit_mb` at the default; other user applications open |
| Commit | `b599948` (compact precision on top of the 2048-token cache-mode chunks) |
| Model | `~/models/inkling-2-mini` (official safetensors) |
| Protocol | `nomnom bench --precision <p> --memory <setting> --reps 3`, one process per setting, started once wired memory was back under 4 GB, the checkpoint's pages dropped from the page cache before each cache-mode setting. The decode table uses a build with `NN_SPEC_MIN_ACCEPTED` raised to 1e9, so no step speculates. |

### Decode and prefill by setting, speculation off

| memory | official pool GB | official pp512 | official tg128 | official misses/token | compact pool GB | compact pp512 | compact tg128 | compact misses/token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 4.00 | 170.6 | 8.24 | 70.9 | 4.00 | 245.1 | 12.90 | 41.4 |
| 6 | 6.00 | 173.5 | 11.28 | 36.8 | 6.00 | 282.9 | 28.06 | 12.3 |
| 8 | 8.00 | 174.2 | 14.50 | 19.9 | 3.99 | 298.3 | 38.42 | 6.6 |
| 10 | 5.98 | 208.3 | 19.26 | 14.1 | 1.97 | 336.9 | 50.68 | 2.8 |
| lite | 7.05 | 170.1 | 12.80 | 26.6 | 5.16 | 211.7 | 19.71 | 20.7 |
| balanced | 5.59 | 195.2 | 13.50 | 13.7 | 4.01 | 244.6 | 28.12 | 9.5 |
| auto | 4.20 | 216.4 | 22.42 | 8.7 | Full | 586.8 | 64.72 | 0 |

The pool column is the streamed part; the rest of a setting holds whole resident layers. At the same setting compact streams less. Its non-expert weights are about 0.9 GB in NVFP4, embedding included, against 2.29 GB of bf16 plus the 0.92 GB embedding official pages from the checkpoint, and its four requantized expert layers (2.3 GB, 45% smaller than their MXFP8) are always resident and counted with the dense bytes. `lite` and `balanced`, which are shares of the streamed experts, come out smaller. Compact `auto` fit every expert at the default wired limit; official `auto` got a 4.2 GB cache with the apps open at that moment.

### The same sweep with speculation on

`nomnom bench` decodes from a one-token synthetic prompt. At compact precision that greedy output falls into a loop that prompt lookup predicts, accepting 88 of 98 drafts against 17 of 40 at official precision, so compact's speculative tg128 (13.8 at 4 GB, 27.4 at 6, 45.8 at 8, 73.2 at 10, 24.8 at `lite`, 44.2 at `balanced`, 98-100 Full) measures the drafter more than the engine. Use the table above to compare precisions.

### Quality

`nomnom ppl ~/models/inkling-2-mini ~/models/evals/corpus/short.txt --precision compact --ctx 2048 --chunk 512 --kl <ref>`, 27,904 predicted tokens:

| reference | KL mean | p99 | max | same top-1 | NLL ref | NLL compact |
|---|---:|---:|---:|---:|---:|---:|
| q4 build of `99b0ca2` | 0 | 0 | 0 | 100.00% | 1.39143 | 1.39143 |
| official precision (`ref-native-809382e`) | 0.0371 | 0.4266 | 7.6393 | 94.37% | 1.38066 | 1.39143 (+0.78%) |

Compact is bit-identical to the earlier q4 build, and its NLL is within the 1.5% gate. Quantizing at open takes 4.1-4.4 s once the sources are read in 8 MB pieces ahead of the encoder (8.7-12 s before); the first open right after a Full run took 9 s while that run's memory was still being released.

### The add-ons

Each was kept only if it won an on/off A/B beyond run-to-run noise.

| change | measure | off | on | kept |
|---|---|---:|---:|---|
| Cross-pass prefetch: at loop passes 0 and 1, read each row's top-24 router experts for the next pass, at most 32 per hop | tg128 at 6 / 8 GB / `lite` | 9.30 / 13.42 / 11.09 | 7.65 / 11.19 / 10.20 | no |
| The same, top 8 and at most 16 per hop | `run -n 200` at 8 GB, tok/s | 11.6, 12.0 | 12.9, 11.2 | no |
| Hot-expert preload: grant a pool's worth of the corpus's most-used experts at open | wall time to 64 tokens, cold, `lite` / 6 GB | 10.9, 10.6 / 12.0, 11.3 s | 15.4, 12.0 / 12.5, 12.6 s | no |
| 2048-token prefill chunks in cache mode (512 before) | pp4096 at `lite` | 148.8, 148.9 | 325.8, 335.1 | yes (#173) |
| Speculation at `lite`: does it lose to plain decode under misses? | copy / chat workloads, decode tok/s | 10.6 / 10.4-10.8 (off) | 18.6 / 11.2 (on) | no back-off needed |

Prefetch issued 6,727 reads per 200 tokens at 8 GB, of which 2,859 were used and 3,552 evicted unused; misses per token rose from 45.9 to 48.2 at 6 GB and SSD traffic about doubled. The SSD is the bottleneck in cache mode, so speculative reads compete with the reads the GPU is waiting for instead of filling idle time. The preload read 1,359 experts in 1.6 s at `lite` and saved about 350 misses in the first 64 tokens. The 6 and 8 GB prefetch rows were measured on battery and the `lite` row on AC; the on and off runs alternated, so the comparison holds. The prefetch and preload code stays unmerged.
