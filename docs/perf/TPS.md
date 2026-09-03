# TPS.md — tokens/s per change (the one-table ledger)

One row per change that could move throughput, measured on THIS machine
(MacBook Pro, Apple M4 Pro 14-core, 24 GB, macOS 26.4). Decode = `NN_RESIDENT=1
NN_TILED=1 NN_Q8=1 NN_MB_PASSES=n ./build/nomnom modelbench <dir> 128` (median of
passes). Prefill = `NN_RESIDENT=1 [env] ./build/nomnom prefill <dir> 512` (tok/s,
T=512 GEMM batch). RSS = `/usr/bin/time -l` maximum resident set size. Ranges are
min-max over the runs of that measurement; a single number is a median. Machine
state matters (thermal, swap) - the "notes" column says what else was true.
Add a row for every change, before it merges. Anchors (llama.cpp / MLX) get rows
too, tagged in the change column.

**Live dashboard:** `make tps` serves http://127.0.0.1:8787 — per model, per
metric graphs of tok/s per change with the most optimized llama.cpp
configuration (and the best of all engines) as the line to beat, plus the
harness run in flight. `make tpsbench CHANGE="what changed"` (or
`python3 tools/tps/run.py --change ...`) measures, appends every record to
`tools/tps/runs.jsonl` (the data behind the graphs) and adds the row(s) below.

| date | commit / branch | change | model | config | decode t/s | prefill t/s | peak RSS | notes |
|---|---|---|---|---|---|---|---|---|
| 2026-08-29 | ff07b8a | perf program baseline (goal.md §3) | q15 | TILED+Q8 | 69.7 | 413 (T=256) | — | quiet machine |
| 2026-08-31 | 97af99d | W0-W7 perf stream (scoreboard v5) | q15 | TILED+Q8 | ~111-118 | 390 (T=256) | — | interleaved vs llama CPU 0.96x |
| 2026-09-03 | c46d2ef (main, PR #43) | read-state after PR #42/#43 | q15 | TILED+Q8 | 114.6 (118 cool) | 230-280; 598-602 in cblas "fast state" | 11.5-12.5 GB (prefill, TILED) | swap 3-5 GB in use all day |
| 2026-09-03 | c46d2ef | same | q15 | TILED (bf16) | 65.4 | — | — | |
| 2026-09-03 | c46d2ef | same | q05 | TILED+Q8 | 329 | — | — | |
| 2026-09-03 | c46d2ef | same | smol | TILED+Q8 | 756 | 2591-2612 | — | |
| 2026-09-03 | c46d2ef | same, long context d1800 tg32 | q15 | TILED+Q8 | 56.9 (56-89) | — | — | page-cache churn spread |
| 2026-09-03 | anchor | llama.cpp b10450 METAL -ngl 99 | q15 | Q8_0 | 129.0 (tg128) | 2390 (pp512) | — | Q4_K_M 180.4 / 2281; F16 75.9 / 2519 |
| 2026-09-03 | anchor | llama.cpp b10450 CPU -t 8 | q15 | Q8_0 | 120.7 | 550 | — | Q4_K_M 118.0 / 232 |
| 2026-09-03 | anchor | llama.cpp METAL | smol / q05 | Q8_0 | 460.6 / 298.9 | 20562 / 7874 | — | |
| 2026-09-03 | anchor | MLX 0.32.2 (context only) | q15-Instruct | 4-bit / 8-bit | 213.6 / 132.9 (gen) | — | — | 256-token gen, 48-token prompt |
| 2026-09-03 | 8c2e677 (PR #44) | `NN_METAL_MM=mps` knob; defaults untouched | q15 | NN_BACKEND=metal | unchanged (no-op, bit-exact) | shader 94.5-105.6 → MPS 237-354 | — | old f32 shader: no on-chip reuse |
| 2026-09-03 | perf/metal-gemm step 1 | tiled bf16 GEMM (`nn_gemm_bf16_T`) + hetero GPU/CPU column split 0.5 | q15 | metal | — | 553-575 | — | qkv/o still on the slow GPU f32 shader |
| 2026-09-03 | perf/metal-gemm step 2 | metal f32 GEMM/GEMV → Accelerate by default | q15 | metal split 0.5 / 0.6 / 1.0 | — | 634-663 / 636-653 / 612-623 | — | interleaved x3; CPU no-tiled 250/610/627 (bimodal), CPU TILED 239-264 |
| 2026-09-03 | perf/metal-gemm step 2 | same | smol | metal / cpu | — | 2584-2615 / 2496-2723 | — | smol regression gone |
| 2026-09-03 | perf/metal-gemm step 2 | diagnostic: serial vs concurrent split 0.5 | q15 | metal | — | serial 460-508, concurrent 324-480 | — | GPU busy 0.28s serial → 0.49-0.60s concurrent: both engines ~1.7-2x slower together |
| 2026-09-03 | perf/metal-gemm step 3 | **single-copy GPU prefill** (no f32 expert cache under metal; default split 1.0; w1/w3 queued together) | q15 | **metal + TILED+Q8** | unchanged (gate bit-exact) | **614-615** | **8.9 GB** | vs CPU TILED 242-261 @ 11.5-12.5 GB: **2.4x, -3 GB** |
| 2026-09-03 | perf/metal-gemm step 3 | same | q15 | metal (no tiled) / split 0.35 widen-on-the-fly | — | 636-637 / 626-631 | 11.3 / 9.6 GB | CPU no-tiled 641-650 (fast state) |
| 2026-09-03 | tools/gemm_bench | GEMM engine rates, q15 w1 shape T=512 | q15 | — | — | GPU split 3.22 TF/s · GPU single-pass 5.44 · cblas 3.31 | — | lm_head: 3.44 / 6.01 / 3.56 TF/s |
| 2026-09-03 | c60f62a+ | main c60f62a after PR #45 (harness live check) | q15 | cpu_tiled_q8 | 119.2 | 220.4 | 12.3 GB | harness run (tools/tps/run.py) |
| 2026-09-03 | c60f62a+ | main c60f62a after PR #45 (harness live check) | q15 | metal_tiled_q8 | 118.7 | 608.2 | 7.7 GB | harness run (tools/tps/run.py) |
| 2026-09-03 | 8f3cd2f+ | iteration 48a: flash attention for chunked prefill + partial-tile score-stride fix | q15 | cpu_tiled_q8 | 108.0 | 227.2 | 12.3 GB | harness run (tools/tps/run.py) |
| 2026-09-03 | 8f3cd2f+ | iteration 48a: flash attention for chunked prefill + partial-tile score-stride fix | q15 | metal_tiled_q8 | 116.6 | 620.5 | 7.7 GB | harness run (tools/tps/run.py) |
| 2026-09-03 | 8f3cd2f+ | iteration 48a: flash attention for chunked prefill + partial-tile score-stride fix | smol | cpu_tiled_q8 | 783.2 | 2772.5 | 1.2 GB | harness run (tools/tps/run.py) |
| 2026-09-03 | 8f3cd2f+ | iteration 48a: flash attention for chunked prefill + partial-tile score-stride fix | smol | metal_tiled_q8 | 753.3 | 2174.3 | 0.8 GB | harness run (tools/tps/run.py) |
| 2026-09-03 | 318b646+ | bench v2 full matrix, main 318b646 (PR #48) + e2e | q05 | cpu_tiled_q8 | — | 1290.4 | 4.3 GB | harness: prefill_pp1800 869.3 · decode_d1800 209.8 · e2e_512_128 813.1 |
| 2026-09-03 | 318b646+ | bench v2 full matrix, main 318b646 (PR #48) + e2e | q05 | metal_tiled_q8 | 326.5 | 1352.8 | 2.6 GB | harness: prefill_pp1800 793.8 · decode_d1800 209.1 · e2e_512_128 792.6 |
| 2026-09-03 | 318b646+ | bench v2 full matrix, main 318b646 (PR #48) + e2e | q15 | cpu_tiled_q8 | 114.6 | 236.4 | 12.0 GB | harness: prefill_pp1800 345.8 · decode_d1800 88.5 · e2e_512_128 320.5 |
| 2026-09-03 | 318b646+ | bench v2 full matrix, main 318b646 (PR #48) + e2e | q15 | metal_tiled_q8 | 118.4 | 618.9 | 7.7 GB | harness: prefill_pp1800 454.1 · decode_d1800 88.6 · e2e_512_128 315.7 |
| 2026-09-03 | 318b646+ | bench v2 full matrix, main 318b646 (PR #48) + e2e | smol | cpu_tiled_q8 | 774.0 | 2885.0 | 1.2 GB | harness: prefill_pp1800 1335.2 · decode_d1800 198.2 · e2e_512_128 1341.0 |
| 2026-09-03 | 318b646+ | bench v2 full matrix, main 318b646 (PR #48) + e2e | smol | metal_tiled_q8 | 787.6 | 2153.6 | 0.8 GB | harness: prefill_pp1800 1075.3 · decode_d1800 185.4 · e2e_512_128 1264.5 |
| 2026-09-03 | d8d0204+ | B1: staged bf16 activations once per GEMM + 64x128 tiles + single-buffer scheduler default (occupancy win, bit-identical math); single-pass mode gate-evaluated = FAILS pinned refs, stays opt-in | q15 | metal_tiled_q8 | 119.6 | 595.4 | 7.7 GB | harness: prefill_pp1800 447.3 |
| 2026-09-03 | ee4515d+ | B2 whole layer on GPU: seq addbias bias-index fix (metal prefill fnv parity) | q05 | cpu_tiled_q8 | 334.7 | 1421.7 | 4.2 GB | harness: decode/prefill |
| 2026-09-03 | ee4515d+ | B2 whole layer on GPU: seq addbias bias-index fix (metal prefill fnv parity) | q05 | metal_tiled_bf16 | 194.5 | 1267.1 | 2.9 GB | harness: decode/prefill |
| 2026-09-03 | ee4515d+ | B2 whole layer on GPU: seq addbias bias-index fix (metal prefill fnv parity) | q05 | metal_tiled_q8 | 334.9 | 1269.2 | 2.5 GB | harness: decode/prefill |
| 2026-09-03 | ee4515d+ | B2 whole layer on GPU: seq addbias bias-index fix (metal prefill fnv parity) | q15 | cpu_tiled_q8 | 121.1 | 397.4 | 12.9 GB | harness: decode/prefill |
| 2026-09-03 | ee4515d+ | B2 whole layer on GPU: seq addbias bias-index fix (metal prefill fnv parity) | q15 | metal_tiled_bf16 | 65.5 | 643.2 | 8.9 GB | harness: decode/prefill |
| 2026-09-03 | ee4515d+ | B2 whole layer on GPU: seq addbias bias-index fix (metal prefill fnv parity) | q15 | metal_tiled_q8 | 120.6 | 646.6 | 7.6 GB | harness: decode/prefill |
| 2026-09-03 | ee4515d+ | B2 whole layer on GPU: seq addbias bias-index fix (metal prefill fnv parity) | smol | cpu_tiled_q8 | 811.4 | 2715.7 | 1.2 GB | harness: decode/prefill |
| 2026-09-03 | ee4515d+ | B2 whole layer on GPU: seq addbias bias-index fix (metal prefill fnv parity) | smol | metal_tiled_bf16 | 518.6 | 2518.3 | 1.2 GB | harness: decode/prefill |
| 2026-09-03 | ee4515d+ | B2 whole layer on GPU: seq addbias bias-index fix (metal prefill fnv parity) | smol | metal_tiled_q8 | 807.0 | 2551.4 | 1.1 GB | harness: decode/prefill |
| 2026-09-03 | cff3441+ | B3 GPU flash attention (Metal kernel in the layer sequence; q15/y05 prefill; fnv-exact gates) | q05 | cpu_tiled_q8 | 335.3 | 1427.1 | 4.3 GB | harness: prefill_pp1800 872.4 |
| 2026-09-03 | cff3441+ | B3 GPU flash attention (Metal kernel in the layer sequence; q15/y05 prefill; fnv-exact gates) | q05 | metal_tiled_bf16 | 190.9 | 1685.7 | 2.9 GB | harness: prefill_pp1800 1188.6 |
| 2026-09-03 | cff3441+ | B3 GPU flash attention (Metal kernel in the layer sequence; q15/y05 prefill; fnv-exact gates) | q05 | metal_tiled_q8 | 335.8 | 1667.9 | 2.5 GB | harness: prefill_pp1800 1187.7 |
| 2026-09-03 | cff3441+ | B3 GPU flash attention (Metal kernel in the layer sequence; q15/y05 prefill; fnv-exact gates) | q15 | cpu_tiled_q8 | 120.5 | 223.6 | 12.5 GB | harness: prefill_pp1800 318.3 |
| 2026-09-03 | cff3441+ | B3 GPU flash attention (Metal kernel in the layer sequence; q15/y05 prefill; fnv-exact gates) | q15 | metal_tiled_bf16 | 65.6 | 729.8 | 8.9 GB | harness: prefill_pp1800 559.5 |
| 2026-09-03 | cff3441+ | B3 GPU flash attention (Metal kernel in the layer sequence; q15/y05 prefill; fnv-exact gates) | q15 | metal_tiled_q8 | 119.4 | 733.3 | 7.6 GB | harness: prefill_pp1800 562.1 |
| 2026-09-03 | cff3441+ | B3 GPU flash attention (Metal kernel in the layer sequence; q15/y05 prefill; fnv-exact gates) | smol | cpu_tiled_q8 | 796.6 | 2705.7 | 1.2 GB | harness: prefill_pp1800 1350.6 |
| 2026-09-03 | cff3441+ | B3 GPU flash attention (Metal kernel in the layer sequence; q15/y05 prefill; fnv-exact gates) | smol | metal_tiled_bf16 | 512.4 | 2542.7 | 1.2 GB | harness: prefill_pp1800 1279.0 |
| 2026-09-03 | cff3441+ | B3 GPU flash attention (Metal kernel in the layer sequence; q15/y05 prefill; fnv-exact gates) | smol | metal_tiled_q8 | 800.0 | 2537.3 | 1.1 GB | harness: prefill_pp1800 1282.6 |
