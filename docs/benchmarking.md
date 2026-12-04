# Benchmarking

nomnom's goal is to be the fastest way to run Inkling-2-Mini on a Mac. A claim like that is only worth something if anyone can reproduce the measurement. This document is the protocol: what `nomnom bench` measures, how to run it, how to run llama.cpp and MLX the same way, and how to record a result.

Published numbers go into `bench/results/` (section 6) or `bench/perf-ledger.md` when they come from a recorded run on a stated machine; the README's memory-tier table is the ledger entry "2026-12-02: compact precision and the expert-cache add-ons".

## 1. What `nomnom bench` measures

```
nomnom bench <model> [--prompt-tokens N (512)] [--decode N (128)] [--reps R (3, at most 50)] [--json]
             [--memory SETTING[,SETTING...] (full)] [--precision official|compact]
             [--synthetic] [--text FILE]...
```

The implementation is `apps/nomnom/cmd_bench.c`. It opens the model with a context of `max(N_prompt, N_decode) + 16` positions and one context, then runs `R + 1` repetitions; with `--memory` it does that once per setting (§1.4). Repetition 0 is a warm-up and is reported but excluded. The results are the **median** of repetitions 1..R. `--precision` picks the checkpoint's own encodings (`official`, the default) or the NVFP4 quantization done at open (`compact`, `docs/architecture.md` §2.1); every row reports the precision it measured.

Each repetition does two runs, each from an empty context (`nn_ctx_reset`):

| Metric | Run | Definition |
|---|---|---|
| prefill tok/s (`pp`) | `nn_generate` on an N-token prompt, `max_tokens = 1` | N / time spent in `nn_prefill` |
| TTFT | same run | time from the start of `nn_generate` to the first token: prefill plus one argmax over the logits |
| decode tok/s (`tg`) | `nn_generate` on a 1-token prompt, `max_tokens = N + 1`, `ignore_eos` | decode tokens / wall time of the decode loop (`decode_ms`) |

Details that affect comparisons:

- **Prompts default to a built-in prose/code fixture.** By default `nomnom bench` tokenizes an embedded English prose and C code fixture (repeating to `--prompt-tokens`, or falling back to synthetic IDs when a checkpoint has no tokenizer). Pass `--text FILE` to benchmark a custom file, or `--synthetic` for the fixed linear congruential sequence over ids 1000..50999 (used for historical micro-tests and synthetic baseline comparisons).
- **Greedy decoding.** No sampler runs. `nn_generate` runs prompt-lookup speculative steps (section 1.2): the GPU picks every row's token and each step is synchronous.
- **Decode time is end to end.** For each `nn_generate`, `decode_ms` runs from its first decode step to its return, so it includes encoding, the GPU work, waiting, and the detokenization and callback of every token. Greedy and sampled generation measure it the same way. It is the rate a streaming client sees after the first token. A direct `nn_decode_step` adds only its own duration.
- **Decode runs at short context.** Positions 1..N. Long-context decode is slower because global attention reads all earlier keys (section 4).
- **Prefill runs in chunks** of up to 512 tokens (2048 in cache mode), one command buffer per chunk (`docs/architecture.md` §4).
- **Load time** (`load_ms`, from `nn_model_open`) is reported once. On a cold page cache it is dominated by reading the shards; run once to warm it, or record which case you measured.

Output, text form:

```
<path> | <chip> | <RAM> GB | macOS <version> | <power source>
rep 0 (warm-up): pp512 ... tok/s | tg128 ... tok/s | ttft ... ms
rep 1: ...
median of 3: pp512 ... tok/s | tg128 ... tok/s | ttft ... ms | load ... s
memory summary:
memory | tier | pool GB | pp tok/s | tg tok/s | ttft ms | miss/tok | SSD MB/s | cache? | resident
full   | full |    0.00 |      ... |      ... |     ... |        - |        - |      - |        -
```

With `--json`, one line per setting with the fields listed in section 6.

### 1.1 Concurrent streams (`--streams`)

```
nomnom bench <model> --streams 1,2,4,8,16 [--prompt-tokens N (32)] [--decode N (128)] [--reps R] [--text FILE]...
```

For each count N, through the library API (no HTTP): N contexts are reset, their N prompts are prefilled one after another, and then `--decode` steps of `nn_step_batch` run all N together, each stream taking the GPU's greedy pick. One warm-up repetition, then the median of R.

| Metric | Definition |
|---|---|
| aggregate tok/s | N x decode steps / wall time of the batched steps |
| per-stream tok/s | decode steps / that time: the rate each client sees |
| step ms | wall time per batched step |
| TTFT mean, max | from the start of the repetition to each stream's first token; stream i waits for the i prompts before it, as requests arriving together do |

Prompts are windows of the `--text` files, stream i from file `i mod count` at its own offset; without `--text` they use the built-in prose/code fixture, or synthetic ids with `--synthetic`. Text prompts lead to realistic continuations; synthetic ones select fewer distinct experts per step and overstate throughput (`docs/multirow.md` §1). The model opens with contexts of `prompt + decode + 16` positions. N = 1 runs synchronous single-row decode steps, one per call, so it is slower than the `tg` number.

### 1.2 Speculative decoding and split attention

Greedy and sampled generation use prompt-lookup speculative decoding. A verify step is at most 16 rows; the adaptive gate picks how many drafts to verify and requires at least 0.5 expected accepted drafts. Local single-token attention of 512 or more keys splits each KV head over two threadgroups (`attn_coop_qk`, `attn_coop_pv`) instead of one `attn_fused` threadgroup.

A tg run is a chain of synchronous steps; sampled streams verify rows through the ordinary temperature, top-k/top-p/min-p and penalty pipeline. The adaptive gate verifies the number of drafts n that maximises `(1 + E(n)) / cost(n + 1)`, the expected emitted tokens per row cost, among the n whose expected accepted drafts `E(n) = p (1 - p^n) / (1 - p)` reach 0.5, and none when that ratio is not above 1; `p` is the decayed chance that a draft is accepted given the drafts before it were, per matched suffix length (accepted drafts over accepted drafts plus verifies that rejected one). The relative cost is the position-2000 table of the ledger entry "2026-11-26, multi-row step costs after the expert row kernels": 1.44 at 2 rows, 1.69 at 3, 1.89 at 4, 2.39 at 6, 2.70 at 8, 3.88 at 12 and 4.49 at 16 against a 17.25 ms decode step, linearly interpolated between those points. Verify steps, drafted and accepted tokens, and plain fallback steps are in `nn_stats_t`; text stats print their acceptance and bench JSON carries per-measured-rep arrays as `spec_steps`, `spec_drafted`, `spec_accepted` and `spec_plain_steps`. See `docs/multirow.md` §10.

### 1.3 The scoreboard

`bench/scoreboard.sh` runs the numbers this document describes in one pass and prints one table plus one JSON line: SB1 `tg128` and SB3 `pp512` from `nomnom bench`, SB2 the decoded step time and tok/s at position 12000 and SB5 the fraction of the byte floor at position 64 from `build/profile --bw 260`, SB4 TTFT on a 10000-token prompt, and the `tools/eval/kl.sh cmp` summary (mean KL, p99, same top-1, ΔNLL). It refuses to run off AC power or outside `powermode 2`, refuses a thermal or performance warning in `pmset -g therm` before the run and marks the run invalid on one after it (§2), and holds the GPU lock `~/.cache/nomnom/gpu.lock` (a directory with an `owner` file, as the other tools take it) so two runs cannot overlap. It exits non-zero when any measurement failed. `--quick` drops SB4 and the KL comparison; `--dry-run` prints the commands without running them.

```bash
bench/scoreboard.sh [<checkpoint-dir>] [--quick] [--dry-run]
```

### 1.4 Memory settings: `--memory`

```
nomnom bench <model> --memory full,balanced,lite,8
```

`--memory` runs the measurement once per setting, in order: it opens the model with that `--memory` value (the setting `README.md` lists for `run`, `chat`, `serve` and `ppl`: `auto`, `full`, `balanced`, `lite` or an expert-cache GB), measures exactly what section 1 (or 1.1 with `--streams`) describes, closes the model, and reports one row per setting. The default is `full` alone, which measures and prints as a plain run plus the one-row table.

Before every setting but `full`, the checkpoint's shard pages are dropped from the page cache: each shard is mapped read-only, `msync(MS_INVALIDATE)` invalidates its pages, and `mincore` counts how many are still resident. Pages an earlier run left behind — Full mode's resident experts above all — are otherwise served from memory, and a cache row's SSD numbers would look better than they are. The `resident` column is the fraction still in the cache after the eviction and before the model opens; only a `full` setting is not evicted and shows `-`.

The table's columns:

| Column | Meaning |
|---|---|
| `memory` | the setting, as given |
| `tier` | the plan it opened with: `full`, `auto`, `balanced`, `lite` or `custom` (a GB number) |
| `pool GB` | the streamed expert pool after the resident-layer split; 0 in Full mode |
| `pp tok/s`, `tg tok/s`, `ttft ms` | the medians of section 1 |
| `miss/tok` | expert-pool misses during the decode run, per generated token |
| `SSD MB/s` | expert bytes read during the decode run divided by the time spent reading them |
| `cache?` | `yes` when `SSD MB/s` exceeds 6000, meaning those reads were served from memory |
| `resident` | the fraction of shard pages still in the page cache after the eviction |

With `--streams` there is one row per setting and stream count: the same `memory`, `tier`, `pool GB`, `miss/tok`, `SSD MB/s`, `cache?` and `resident` columns around the table of section 1.1. A cache figure covers the runs of that setting; with `--json`, each setting is one object per line with the fields of section 6.

A sweep simulates a smaller Mac on this one only in part. An explicit GB, `balanced` or `lite` setting gives the pool such a Mac would have, and its expert reads are real SSD reads; `auto` still sizes the pool by this Mac's room. Memory bandwidth, the GPU, the page cache and the SSD are this Mac's. Compare settings on one machine with it; do not read another Mac's absolute numbers out of the rows.

## 2. Conditions

Apple Silicon throughput depends on power state and temperature. Control these, and record them:

1. **Power.** Run on AC power. `nomnom bench` reads the first line of `pmset -g batt` and prints the source (`AC Power` or `Battery Power`). Save the full output of `pmset -g batt` with the result. Turn Low Power Mode off (`pmset -g | grep lowpowermode` should show 0).
2. **Thermals.** A laptop under sustained load reduces clocks. Start from an idle, cool machine. Save `pmset -g therm` before and after; a nonzero speed limit or a thermal warning invalidates the run. For long sweeps, pause between engines.
3. **An idle GPU.** Quit apps that use the GPU (browsers with video, other inference engines, screen recorders). The model uses most of the GPU's working set; another process can also force paging. Check Activity Monitor's GPU History, or `sudo powermetrics --samplers gpu_power -n 1`, before starting.
4. **Warm page cache.** Run the benchmark once and discard it, or reboot and record a cold run explicitly. Do the same for every engine. A cache-mode `--memory` row evicts the shards first (§1.4), so it does not depend on the warm-up run; Full rows and plain runs do.
5. **Same machine, same session.** Compare engines back to back on one machine. Numbers from different machines or different days are not comparable.

## 3. Comparing with llama.cpp and MLX

Run all three engines on the same machine, in the same session, with the same prompt and decode lengths: 512 prompt tokens, 128 generated tokens, 3 repetitions.

### 3.1 nomnom

```bash
make
build/nomnom bench ~/models/inkling-2-mini --prompt-tokens 512 --decode 128 --reps 3 --json
```

Record `git rev-parse HEAD` with the result.

### 3.2 llama.cpp

Pinned build: llama.cpp commit `1f8baae`, model `ggml-org/Inkling-2-Mini-GGUF`, quantization IQ4_NL.

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 1f8baae
cmake -B build && cmake --build build --config Release -j --target llama-bench
build/bin/llama-bench -m <path>/Inkling-2-Mini-IQ4_NL.gguf -p 512 -n 128 -r 3 -ngl 99
```

`-ngl 99` puts every layer on the GPU. `llama-bench` reports `pp512` and `tg128` as mean and standard deviation over the repetitions, not the median; record its output as printed.

### 3.3 MLX

Model `mlx-community/Inkling-2-Mini-4bit`, with mlx-lm from ml-explore/mlx-lm pull request 2086 (Inkling-2 support at the time of writing):

```bash
python3 -m venv mlx-venv
mlx-venv/bin/pip install "git+https://github.com/ml-explore/mlx-lm@refs/pull/2086/head"
mlx-venv/bin/mlx_lm.benchmark --model mlx-community/Inkling-2-Mini-4bit -p 512 -g 128 -n 3
```

Record the PR's head commit (`pip show mlx-lm` and `pip freeze` for mlx and mlx-lm).

### 3.4 The models are not the same bytes

Each engine runs its own weight format, so "4-bit" means different things and nomnom does not run at 4 bits:

| Engine | File | Size |
|---|---|---|
| nomnom | official checkpoint, bf16 dense | pending re-measurement |
| llama.cpp | GGUF IQ4_NL | 17,627,940,768 B (16.42 GiB) |
| MLX | mlx-community 4bit | 17.33 GB |

The averages include everything in each file, and the files do not hold the same tensors: nomnom reads only the tensors its graph uses, so the vision tower and the MTP drafter never become resident.

What differs:

- **nomnom** runs the official checkpoint unchanged: dense tensors and the unembedding in bf16, the experts in the checkpoint's own NVFP4 or MXFP8 encodings, the AttnRes queries in f32 (`docs/inkling2.md` §2, §5). It is therefore not a 4-bit build; compare bytes per token, not the label.
- **IQ4_NL** is a non-linear 4-bit format with a scale per block of 32 weights. llama.cpp's quantizer keeps some tensors at higher precision; the GGUF's tensor list shows which.
- **MLX 4bit** is affine 4-bit with a scale and bias per group of weights. The model's `config.json` lists the group size and any tensors left unquantized.

Decode at batch 1 reads the weights once per token, so the bytes per token largely set decode speed. When you compare engines, compare the size of what each one reads per token, not the label. A smaller file is faster for the same kernel quality and can be less accurate; a speed comparison should say so.

## 4. The bandwidth ceiling

Decode at batch 1 is bound by memory bandwidth: every token reads the weights it uses once. The per-token budget at the checkpoint's own precision is the table in `docs/inkling2.md` §8: 5.50 GB of weights, of which the dense bf16 attention matrices are 2.58 GB, the experts 1.84 GB and the unembedding 0.92 GB.

KV reads add `8 x 4096 x n` bytes for the global visits and `40 x 4096 x min(n, 1024)` for the local ones at context length `n`: 0.20 GB at n = 1024, 0.30 GB at n = 4096, 1.24 GB at n = 32,768.

The ceiling is

```
decode tok/s <= BW / (5.50 GB + KV bytes at n)
```

where BW is the GPU's sustained read bandwidth. Measure it with `make probes` (`bench/probes/gpuprobe.m`) rather than taking the spec sheet number. For example, a sustained 200 GB/s gives at most 36 tok/s at short context and 30 tok/s at 32k.

The ceiling ignores everything except bytes: launch latency, command-buffer round trips, the CPU work between steps, and imperfect bandwidth use on small matrices. Report decode results as a fraction of this ceiling on the same machine; that number says how much is left.

The loop is why the dense weights matter: layers 6-17 run three times per token, so their attention weights and the experts they select are read three times. The experts are the largest share of the budget, then the attention matrices, then the unembedding.

### Prefill

A prompt chunk is bound by compute instead: every token is multiplied through the weights it uses. A 512-token chunk at position 0 is 4.60 TFLOP of matmuls: 3.13 in the experts, 1.32 in the attention matrices, 0.08 in attention itself, 0.06 in the loop controllers and 0.01 in the router. `make probes` (`bench/probes/mmaprobe.m`) measures the rate the prefill kernels multiply at. On the M4 Pro (20 GPU cores):

| | TFLOP/s |
|---|---:|
| simdgroup MMA, half or bfloat inputs, f32 accumulators, from registers | 7.66 |
| the same fed from threadgroup memory, 4 x 4 accumulators per simdgroup | 7.27 |
| tiled GEMM, 64 x 64 tiles staged from device memory, bfloat weights | 6.78 |
| the same with NVFP4 weights decoded on staging | 6.63 |

half accumulators are not allowed (§1.1 of `docs/kernels.md`) and run at a fifth of that rate anyway. The chunk ceiling is its FLOPs at the register rate: 601 ms, 852 tok/s. Report prefill results as a fraction of it.

## 5. Microbenchmarks

GPU kernel tests accept `--bench` (`tests/gpu/gpu_test.h`) and print kernel times alongside the checks. Use them to compare kernel variants. They are not the end-to-end numbers above and should not be quoted as such.

## 6. Recording a result

Store one JSON file per engine per run in `bench/results/`. `bench/results/README.md` defines the file name and the record fields: engine, version, weights, machine, macOS version, power source, Low Power Mode, `pp512`, `tg128`, `ttft_ms`, date, and the exact command and raw output.

For nomnom, start from a `--json` line of `nomnom bench` (one per setting with `--memory`):

| Field | Meaning |
|---|---|
| `model` | model family, `inkling-2-mini` |
| `chip` | `machdep.cpu.brand_string`, e.g. `Apple M4 Pro` |
| `mem_gb` | `hw.memsize` in GiB |
| `macos` | `kern.osproductversion` |
| `power` | `AC Power` or `Battery Power`, from `pmset -g batt` |
| `prompt_tokens`, `decode_tokens`, `reps` | the run's settings |
| `prefill_tps`, `decode_tps` | medians, tokens per second |
| `ttft_ms` | median time to first token |
| `load_ms` | `nn_model_open` time |
| `memory` | the `--memory` setting the row measured |
| `tier` | the plan that setting chose |
| `precision` | `official` or `compact`, the model's precision |
| `pool_gb` | expert-pool bytes the plan allocated, 0 in Full mode |
| `miss_per_token` | pool misses during the decode run per generated token; `null` in Full mode |
| `ssd_mbps` | expert bytes read during the decode run per second of reading; `null` in Full mode |
| `cache_reads` | `true` when `ssd_mbps` exceeds 6000: those reads came from memory |
| `resident_frac` | shard pages still in the page cache after the eviction, measured before the open; `null` for a row that was not evicted |
| `spec_steps` | speculative verify steps of each measured rep, as an array |
| `spec_drafted` | drafted tokens of each measured rep, as an array |
| `spec_accepted` | accepted draft tokens of each measured rep, as an array |
| `spec_plain_steps` | plain decode steps of each measured rep, as an array |

A result without the command, the revision and the power state is not a result.

## 7. Quality: `nomnom ppl`

Speed changes that alter numerics (a lower precision, a different accumulation order, a fused kernel) need a quality number next to the speed number. `nomnom ppl` gives one.

```
nomnom ppl <model> [<text-file>] [--ctx N (2048)] [--chunk N (512, at most 2048)] [--ref-fixtures DIR]
           [--save-ref DIR [--topk K (64)] | --kl DIR] [--json]
```

The implementation is `apps/nomnom/cmd_ppl.c`.

- **Perplexity.** The text is tokenized (no BOS) and cut into non-overlapping windows of `--ctx` tokens. Each window starts from an empty context and runs through `nn_prefill` with every row's logits, `--chunk` tokens per call. Row `i` predicts token `i + 1` of its window, so a window of `n` tokens scores `n - 1` predictions. The command reports the mean negative log-likelihood in nats (log-softmax over the softcapped logits, in double), `ppl = exp(mean NLL)`, top-1 next-token accuracy and the wall time.
- **Reference agreement.** `--ref-fixtures DIR` reads a fixture written by `tools/ref/dump_fixtures.py` (`ids.i32`, `logits.f32 [T, Vu]`, `meta.txt`), runs its ids as one prefill and reports how many positions have the fixture's top-1 token, and the mean and max `|dlogit|` over every logit. Batched prefill sums in a different order from the reference, so near-tied positions can disagree (`docs/testing.md` §2.6).

- **Reference distributions.** `--save-ref DIR` writes the text's token ids (`ids.i32`, so another engine can score exactly the same tokens), and for each scored row its log-sum-exp and NLL (`lse.f64`, `nll.f64`) and its top-K ids and logits in descending order (`topk_ids.i32`, `topk_logits.f32`, `[rows][K]`), plus `meta.json` (model, text, tokens, rows, ctx, chunk, topk). `--kl DIR` runs the same text in the same windows (the token ids and `--ctx` must match; `--chunk` may differ, so the prefill and decode paths can be compared with each other) and reports KL(ref ‖ new) per row: mean, median, p90, p99, p99.9 and max; how often the top-1 tokens agree; the reference's and this run's mean NLL, perplexity and top-1 accuracy; and the ten rows with the largest KL. With `p_i` the reference's probabilities over its stored top-K, `q_i` this run's over the same ids, and `p_tail`, `q_tail` the mass left over (`q_tail` clamped at 1e-12), the KL is `sum p_i log(p_i / q_i) + p_tail log(p_tail / q_tail)`: a lower bound on the full KL by the log-sum inequality, tight when the top-K holds nearly all the mass. The mean `p_tail` is printed so the bound can be judged. Use `--topk 1024` for references that judge small changes. A run compared against its own reference gives exactly 0. A change to the decode kernels is measured with `--chunk 1`.

The evaluation text is in `bench/data/` (`bench/data/README.md` lists sources and licenses). The baseline uses `origin-of-species.txt` with the defaults; `tour-du-monde-fr.txt` (French) and `sampler-c.txt` (C) cover other domains. Compare runs only with the same file, `--ctx` and `--chunk`; the numbers are not comparable across tokenizers or models.

### 7.1 The evaluation corpus and `tools/eval/kl.sh`

Lossy changes are judged by KL against references saved from the checkpoint at its own precision, on a fixed corpus: [bench/data/short.txt](../bench/data/short.txt) is the first 18 KB of `origin-of-species.txt`, `tour-du-monde-fr.txt`, `sampler-c.txt`, the first 8 KB of `src/model/graph.m` and of `apps/nomnom/serve.c` (all from commit `99b0ca2`), and 20 chat conversations whose assistant turns were sampled once from q4 at temperature 1 with fixed seeds (`tools/eval/make_chat_corpus.py`), joined with blank lines. `bench/data/README.md` lists the sources, and `long` runs the whole of `bench/data/origin-of-species.txt`. A change to the corpus gets a new file name.

`tools/eval/make_corpus.sh` copies the tracked `short.txt` and the long-context text into `~/models/evals/corpus/`, the directory `kl.sh` reads (`EVAL_DIR` overrides it).

```bash
tools/eval/kl.sh save ~/models/inkling-2-mini decode prefill long   # once, writes ~/models/evals/ref-native-809382e/
tools/eval/kl.sh cmp [<checkpoint-dir>] [decode] [prefill] [long]   # default: decode
```

`decode` runs `short.txt` at `--ctx 2048 --chunk 1`, one decode step per token; `prefill` the same text in 512-token chunks; `long` `long-origin.txt` at `--ctx 16384` in 512-token chunks. References store the top 1024 logits per row. `cmp` prints the `ppl --json` line with a `"path"` field and a one-line summary.

### 7.2 Task evals: `tools/eval/run_evals.py`

KL catches distribution changes; a small fixed battery of tasks catches reasoning and code damage that KL can understate. `run_evals.py` drives `nomnom serve` through its OpenAI-compatible API with greedy decoding, one request at a time, and writes one JSON per run to `~/models/evals/results/`. Datasets download once to `~/models/evals/data/`.

| Suite | Items | Metric | `max_tokens` | Source, license |
|---|---:|---|---:|---|
| `gsm8k` | first 200 of the test set | exact final number (`#### n`) | 1536 | openai/grade-school-math, MIT |
| `humaneval` | 164 | pass@1, the model's function run with the tests in a subprocess (10 s, 1 GB, no network) | 2048 | openai/human-eval, MIT |
| `mmlu` | 500, fixed seed, across subjects | letter answer | 512 | hendrycks/test, MIT |
| `ifeval` | first 100 whose instructions all have checkers | strict prompt-level | 2048 | google-research IFEval, Apache-2.0 |
| `needle` | 9: 4k, 12k, 30k tokens x depth 10/50/90% | passphrase retrieved | 512 | generated |

Every request uses `reasoning_effort: none`. The model still opens most replies with a short reasoning section, which counts against `max_tokens`, so the limits are set well above the answers' length; a reply that hits the limit is scored as it stands. `humaneval` executes model-written code, contained only by the subprocess limits.

```bash
build/nomnom serve <model> --port 8091 --ctx 32768 --parallel 1 &
.venv/bin/python tools/eval/run_evals.py --url http://127.0.0.1:8091 --label <label>
.venv/bin/python tools/eval/run_evals.py --compare A.json B.json   # per suite: both scores, items that flipped
```

`needle` needs a context of 32,768 positions. A full run takes about an hour; run it on finalists, not on every point of a sweep.

### 7.3 Replaying the draft gate offline: `make spec-replay`

`build/spec_replay` (`bench/spec_replay/replay.c`) replays recorded generations through the prompt-lookup drafter and the gate without the GPU: it seeds the drafter with a prompt's ids, and at each step drafts, lets the gate pick how many drafts to verify, accepts those equal to the recorded continuation and emits the next recorded token, as a greedy speculative step would. It prints verify steps, drafted and accepted tokens, and the speedup over plain decoding under the gate's row-cost table. `tools/eval/spec_replay_ids.py` writes the ids from a `tools/eval/spec_workloads.py` result directory. On the 2026-11-27 copy workload the replay reproduced the server's verify steps and accepted drafts exactly, so drafter and gate changes can be compared in seconds before a GPU A/B; the cost table, not a timing, sets its speedup, so a GPU run still decides.

```bash
make spec-replay
.venv/bin/python tools/eval/spec_replay_ids.py <results-dir> <ids-dir>
build/spec_replay <ids-dir>/<label>_copy <ids-dir>/<label>_chat ...
```

## 8. Where the time goes: `make profile`

`make profile` builds `build/profile` (`bench/profile/profile.m`). It is not part of the CLI or the library: it links `src/model/graph.m` and `src/model/prefill.m` compiled with `NN_PROFILE`, which turns the group marks of `src/model/prof.h` into encoder boundaries. Without `NN_PROFILE` the marks expand to nothing; the library's objects are byte-identical with or without them.

```
build/profile <checkpoint-dir> [--pos P[,P...] (64,2000)] [--tokens N (32)] [--warmup N (8)] [--chunk T (512)] [--reps R (8)] [--bw GB/s (242)] [--rows R[,R...]] [--text F[,F...]] [--pf-pos P[,P...] (0)]
```

For each position `P` it prefills `P` synthetic tokens, then runs greedy decode steps. After `--warmup` steps it alternates two encodings of a step:

- **As shipped.** One command buffer, one serial encoder, as `nn_graph_encode` builds it. The tool records the command buffer's GPU time and the CPU time of the encode.
- **Split.** A new compute encoder at each change of kernel group, with GPU timestamps at the start and end of every encoder (`MTLCounterSamplingPointAtStageBoundary`; Apple GPUs do not sample at dispatch boundaries). The groups are those of `prof.h`: embed, attn_res (+norm), message gates, q/k/v projections, fused or split attention, wo + conv, router, moe_group, expert w13 + activation, expert w2 + accumulate, unembed + softcap, argmax.

Each table reports the median over `N` tokens of each group's time, its share of the sum, the unique bytes the group reads (weights, KV rows, AttnRes sources), the achieved bandwidth, and the time those bytes take at `--bw` GB/s (use the figure `make probes` measures on the same machine). It then runs a `T`-token prefill chunk with the last row's logits at each `--pf-pos` position the same two ways and reports time, bytes and TFLOP/s per group; a chunk counts every expert as read once per visit. A chunk at position P first prefills P synthetic tokens; each run then restores the conv states and the position, so every run attends the same number of keys. Decode steps past 1024 keys and the global visits of a prefill chunk past 1024 keys report their attention as `attention (> 1024)`.

With `--rows`, for each R it also times, at the first `P`: R tokens of one sequence through the batched prefill path with every row's logits; the same R tokens as one multi-row step (`nn_rows_encode`, `docs/multirow.md`); and one multi-row step of R independent sequences, context i at position `P + 61 i mod 256`. Each runs from the same saved state every time, and a summary table gives GPU and wall time per step and tokens per second. Bytes count each distinct expert the step's rows select (found by tracing each row's decode step and undoing it) and each row's own KV rows. Sequences are synthetic token ids unless `--text` names files: sequence i is then file `i mod n` from its own offset. `--rows-consecutive` measures only the steps of one sequence; the R independent contexts no longer fit the GPU's working set past about 12,000 positions. Synthetic ids select fewer distinct experts than text; use text for throughput numbers.

Splitting adds an encoder start of a few microseconds per group change (about 500 per token), so the split GPU time exceeds the shipped one; the tool prints both. Use the shares and the per-group times to choose a target, and the shipped GPU time and `nomnom bench` to measure the result.
