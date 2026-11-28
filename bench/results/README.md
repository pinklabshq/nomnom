# Benchmark results

Recorded benchmark runs, one JSON file per engine per run. The protocol that produces them is [docs/benchmarking.md](../../docs/benchmarking.md); a number that is not recorded here is not published.

Serving runs (real prompts, one and four concurrent requests, each engine's
speculative path) are recorded in
[2026-11-28-serving-24gb.md](2026-11-28-serving-24gb.md). They use the client
[../serving_bench.py](../serving_bench.py) and the `2026-11-28-*.json` files in
this directory, and are not the `pp512`/`tg128` protocol below.

## File name

`<YYYY-MM-DD>-<chip>-<RAM>-<engine>.json`, for example `2026-11-23-m4pro-24gb-nomnom.json`.

## Record format

One JSON object per file.

| Field | Type | Meaning |
|---|---|---|
| `date` | string | Day of the run, `YYYY-MM-DD` |
| `engine` | string | `nomnom`, `llama.cpp`, `mlx-lm` or `ollama` |
| `version` | string | nomnom or llama.cpp commit; for mlx-lm, the pull request head commit |
| `weights` | object | `file` (name), `format` (for example `nnq q4`, `GGUF IQ4_NL`, `MLX 4bit`), `bytes` (file size) |
| `machine` | object | `chip` (`sysctl -n machdep.cpu.brand_string`), `mem_gb` (`hw.memsize` in GiB) |
| `macos` | string | `sw_vers -productVersion` |
| `power` | string | `AC Power` or `Battery Power`, from `pmset -g batt` |
| `lowpowermode` | integer | `0` or `1`, from `pmset -g` |
| `pp512` | number | Prefill throughput on a 512-token prompt, tokens per second |
| `tg128` | number | Decode throughput over 128 generated tokens, tokens per second |
| `ttft_ms` | number | Time to first token for the 512-token prompt, milliseconds; `null` if the engine does not report it |
| `command` | string | The exact command line |
| `raw` | string | The engine's full output as printed |

`pp512`, `tg128` and `ttft_ms` are `null` when the engine could not run the model; `raw` then holds the error.

Optional fields: `pmset_therm` (`pmset -g therm` before and after the run), `gpu_bw_gbs` (GPU read bandwidth from `make probes` on the same machine) and `notes` (anything unusual, such as a cold page cache or background load).

For nomnom, `nomnom bench --json` prints most of these fields; rename `prefill_tps`, `decode_tps` to `pp512`, `tg128` and add the rest. A record without `command`, `version` and `power` is incomplete and should not be added.
