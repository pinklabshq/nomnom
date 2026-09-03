# tools/tps — the benchmark setup (harness + live dashboard)

One command measures, records, reports; one page shows it live and over time.

```
make tps                                   # dashboard -> http://127.0.0.1:8787
make tpsbench-all CHANGE="what changed"    # full matrix: 3 models x 2 nomnom configs x 5 metrics
                                           #   + llama.cpp (Metal per GGUF, CPU q8_0) + MLX, gate first
make tpsbench CHANGE="..." MODELS=q15 CONFIGS=metal_tiled_q8 METRICS=decode,prefill REPS=5 LLAMA=1
python3 tools/tps/run.py --report-only "substring of a change"   # re-print a past run's report
```

## What a record is
One JSON line in `runs.jsonl` per (engine, model, config, metric): `value` (median),
`min`, `max`, `n`, `spread_pct` = (max-min)/median, `samples`, `rss_gb` (peak RSS,
prefill runs), `phases` (nomnom NN_PROFILE ms/step: qkv, attention scores, attention
mix, ffn/moe, final), `hetero` (GPU wall / GPU busy / CPU wall of the split GEMMs),
`fnv` (argmax stream hash for decode - must match across builds for a given path),
`machine` (load average, memory free %, swap used, foreign CPU hogs at the time),
`gate` (perf-correctness summary when `--gate`), `commit`, `branch`, `change`, `ts`.

## Metrics (what is timed, exactly)
| metric | nomnom | llama.cpp | MLX |
|---|---|---|---|
| `decode_tg128` | `modelbench <dir> 128`, NN_MB_PASSES=reps+1, pass 0 discarded; 4-token warm prompt | `llama-bench -p 0 -n 128 -r 3` | `mlx_lm.generate --max-tokens 128` generation tok/s |
| `prefill_pp512` | `prefill <dir> 512`, reps separate processes (cold), `/usr/bin/time -l` for RSS | `-p 512 -n 0` | prompt tok/s on a ~512-token prompt |
| `prefill_pp1800` | `prefill <dir> 1800` (chunks of 512, chunked attention) | `-p 1800 -n 0` | — |
| `decode_d1800` | NN_MB_DEPTH=1800, 32 tokens; context prefilled ONCE, KV position rewound per pass | `-p 0 -n 128 -d 1800` | — |
| `e2e_512_128` | NN_MB_DEPTH=512 NN_MB_E2E=1: every pass re-prefills 512 and the clock covers prefill + 128 decode steps | `-pg 512,128` | (P+G)/(P/pp + G/tg) from one generate run |

Configs (`models.json`): `cpu_tiled_q8` = NN_RESIDENT NN_TILED NN_Q8 (the CPU int8
spearhead), `metal_tiled_q8` = the same + NN_BACKEND=metal (GPU prefill GEMMs from the
single bf16 copy, CPU int8 decode), `cpu_default`, `cpu_tiled_bf16`, `metal_default`.

## Protocol
1. **Preflight** prints and records the machine state; `--strict` refuses a busy box
   (load > 4, foreign process > 30% CPU, memory free < 15%). A number taken under
   pressure is still recorded - with its state - so it can be discounted later.
2. **Gate first** (`--gate`, on by `tpsbench-all`): `make perfgate` on the default path
   and under `NN_BACKEND=metal` when a metal config is measured. Fast and wrong is not a
   result; the summary rides on every record.
3. **Interleaving**: per model x metric the engines run back to back (nomnom configs,
   llama.cpp configs, MLX) so they share the thermal state. Thermal drift on this laptop
   is 5-13% over a long session (measured); never compare across sessions without the
   anchor rows from the same session.
4. **Repetitions**: reps in one process for decode/e2e (pass 0 = warm-up, dropped), reps
   separate processes for prefill; `spread_pct` is published with every value. Ship
   rule for a change: gain > 2x the spread, or a phase moves > 2x its own variance.
5. **Depth**: the dashboard shows `phases` so a change is judged on the bucket it
   touched, not only on the end-to-end number.

## Fairness (same weights in, same work measured)
* **One source checkpoint per model** (`models.json: models.<k>.source`, the HF
  safetensors dir). nomnom converts it with `tools/real_to_oracle.py`; llama.cpp gets
  `convert_hf_to_gguf` + `llama-quantize` (F16 / Q8_0 / Q4_K_M); MLX gets
  `mlx_lm convert -q --q-bits 4|8` into `~/models/mlx/`. No engine runs a different
  fine-tune (the earlier `mlx-community/*-Instruct` rows were a different checkpoint;
  they were replaced).
* **Same token counts**: prompts are exactly 512 (or 1800) tokens under the model's
  own tokenizer; generation is 128 (32 at depth 1800). Throughput depends on counts,
  not on which tokens - but the counts are pinned.
* **Same decoding**: greedy everywhere (nomnom argmax; llama-bench and mlx_lm.generate
  default sampling off for timing).
* **Correctness travels with the number**: nomnom records carry the argmax stream
  hash (`fnv`) and the gate summary; a new format gets its own pinned case and a
  KL-vs-bf16 trail before its numbers count.
* Quantization classes differ by design (that is the point of the "best config"
  baseline); rows are labeled by class so like-for-like (Q8_0 vs int8) is one filter
  away.

## Baselines
llama.cpp rows are the line to beat: the dashboard draws the **most optimized
llama.cpp configuration** for each model x metric (e.g. Q4_K_M Metal for 1.5B decode,
F16 Metal for 1.5B prefill) and the best of all engines (MLX). Refresh them whenever the
anchor build changes (`brew upgrade llama.cpp`, then a `--llama` run).

## Adding a model or config
Edit `models.json`: `models.<key>` = converted nomnom dir (+ `gguf` paths per quant,
optional `mlx` repos); `configs.<key>` = env set. Everything else is generic.
