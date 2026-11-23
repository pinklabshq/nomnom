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
