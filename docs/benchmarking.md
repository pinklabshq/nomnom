# Benchmarking

nomnom's goal is to be the fastest way to run Inkling-2-Mini on a Mac. A claim like that is only worth something if anyone can reproduce the measurement. This document is the protocol: what `nomnom bench` measures, how to run it, how to run llama.cpp and MLX the same way, and how to record a result.

No results are published yet. Numbers go into `bench/results/` (section 6) when they come from a recorded run on a stated machine.

## 1. What `nomnom bench` measures

```
nomnom bench <model.nnq> [--prompt-tokens N (512)] [--decode N (128)] [--reps R (3, at most 50)] [--json]
```

The implementation is `apps/nomnom/cmd_bench.c`. It opens the model with a context of `max(N_prompt, N_decode) + 16` positions and one context, then runs `R + 1` repetitions. Repetition 0 is a warm-up and is reported but excluded. The results are the **median** of repetitions 1..R.

Each repetition does two runs, each from an empty context (`nn_ctx_reset`):

| Metric | Run | Definition |
|---|---|---|
| prefill tok/s (`pp`) | `nn_generate` on an N-token prompt, `max_tokens = 1` | N / time spent in `nn_prefill` |
| TTFT | same run | time from the start of `nn_generate` to the first token: prefill plus one argmax over the logits |
| decode tok/s (`tg`) | `nn_generate` on a 1-token prompt, `max_tokens = N + 1`, `ignore_eos` | decode tokens / wall time of the pipelined greedy loop (`decode_ms`) |

Details that affect comparisons:

- **Token ids are synthetic.** A fixed linear congruential sequence over ids 1000..50999, the ordinary-text range. They are not a real prompt. Routing depends on the tokens, so a real prompt may route differently; the expert bytes read per token are the same (8 per visit), but cache locality may differ.
- **Greedy decoding.** No sampler runs. `nn_generate` takes the pipelined greedy path (`docs/architecture.md` §4, §5): the GPU picks each next token, and up to two steps are in flight.
- **Decode time is end to end.** For each `nn_generate`, `decode_ms` runs from its first decode step to its return, so it includes encoding, the GPU work, waiting, and the detokenization and callback of every token. Greedy and sampled generation measure it the same way. It is the rate a streaming client sees after the first token. A direct `nn_decode_step` adds only its own duration.
- **Decode runs at short context.** Positions 1..N. Long-context decode is slower because global attention reads all earlier keys (section 4).
- **Prefill runs in chunks** of up to 512 tokens, one command buffer per chunk (`docs/architecture.md` §4).
- **Load time** (`load_ms`, from `nn_model_open`) is reported once. On a cold page cache it is dominated by reading the file; run once to warm it, or record which case you measured.

Output, text form:

```
<path> | <chip> | <RAM> GB | macOS <version> | <power source>
rep 0 (warm-up): pp512 ... tok/s | tg128 ... tok/s | ttft ... ms
rep 1: ...
median of 3: pp512 ... tok/s | tg128 ... tok/s | ttft ... ms | load ... s
```

With `--json`, one line with the fields listed in section 6.

### 1.1 Concurrent streams (`--streams`)

```
nomnom bench <model.nnq> --streams 1,2,4,8,16 [--prompt-tokens N (32)] [--decode N (128)] [--reps R] [--text FILE]...
```

For each count N, through the library API (no HTTP): N contexts are reset, their N prompts are prefilled one after another, and then `--decode` steps of `nn_step_batch` run all N together, each stream taking the GPU's greedy pick. One warm-up repetition, then the median of R.

| Metric | Definition |
|---|---|
| aggregate tok/s | N x decode steps / wall time of the batched steps |
| per-stream tok/s | decode steps / that time: the rate each client sees |
| step ms | wall time per batched step |
| TTFT mean, max | from the start of the repetition to each stream's first token; stream i waits for the i prompts before it, as requests arriving together do |

Prompts are windows of the `--text` files, stream i from file `i mod count` at its own offset; without `--text` they are synthetic ids. Text prompts lead to realistic continuations; synthetic ones select fewer distinct experts per step and overstate throughput (`docs/multirow.md` §1). The model opens with contexts of `prompt + decode + 16` positions. N = 1 runs the decode graph synchronously, one step per call, so it is a little slower than the pipelined `tg` number.

### 1.2 Experimental knobs

Lossy or unproven variants run as runtime switches, environment variables `NOMNOM_EXP_<NAME>=<value>` read once when the model opens (`src/model/exp.h`). Every knob is off by default, and with none set the engine runs as built. An unknown name or a malformed or out-of-range value fails the open, so a typo cannot silently measure the baseline. `nomnom bench`, `ppl` and `run` print the active knobs on stderr, `--json` records them as `"knobs"`, and `build/profile` prints them under its header. A knob that wins becomes a real option and its variable goes away.

| Knob | Values | Effect |
|---|---|---|
| `TOPK` | 1-8 | keep at most this many of the router's 8 experts per visit |
| `TOPK_MIN_W` | 0-1 | drop an expert whose weight is below this fraction of the visit's largest |
| `TOPK_MIN_ABS` | 0-1 | drop an expert whose weight is below this fraction of the selected total |
| `TOPK_MASS` | 0-1 | keep the fewest largest experts whose weights reach this fraction of the total |
| `TOPK_RENORM` | 0, 1 | scale the kept weights back to the selected total |
| `KV_FP8` | 0, 1 | store the global visits' K and V elements as their nearest e4m3 values, one byte instead of two (local rings stay bf16) |
| `SPEC` | 0, 1 | greedy and sampled prompt-lookup speculative decoding (default 0) |
| `SPEC_W` | 2-16 | maximum rows in one verify step (default 16); the gate picks how many of the drafts to verify |
| `SPEC_MIN` | 0-16 | minimum expected accepted drafts for a verify step (default 0.5) |
| `ATTN_COOP` | 0, 2, 3 | single-row decode splits each local visit of at least 512 keys over this many threadgroups per KV head (`attn_coop_qk`, `attn_coop_pv`) instead of one `attn_fused` threadgroup |
| `UNEMBED_PROXY` | 0-64 | greedy single-row decode scores the u2h proxy unembedding, exact-reranks this many candidate rows with NVFP4, and picks the argmax of the K candidates |

The `TOPK*` knobs act in the router of the decode graph and of prefill (`gpu/abi.h`, router); the dropped experts' weights are never read. `KV_FP8` acts in every kernel that writes or reads a global visit's cache row, so decode, prefill, multi-row steps and speculative decoding attend the same values. Multi-row steps apply TOPK pruning (pruned slots are skipped in the expert grouping and the weighted sum). With `SPEC=1`, greedy and sampled tg generation are chains of synchronous steps rather than the pipelined greedy loop; sampled streams verify rows through the ordinary temperature, top-k/top-p/min-p and penalty pipeline. The adaptive gate verifies the number of drafts n that maximises `(1 + E(n)) / cost(n + 1)`, the expected emitted tokens per row cost, among the n whose expected accepted drafts `E(n) = p (1 - p^n) / (1 - p)` reach `SPEC_MIN`, and none when that ratio is not above 1; `p` is the decayed chance that a draft is accepted given the drafts before it were, per matched suffix length (accepted drafts over accepted drafts plus verifies that rejected one). The default relative cost is the position-2000 table of the ledger entry "2026-11-26, multi-row step costs after the expert row kernels": 1.44 at 2 rows, 1.69 at 3, 1.89 at 4, 2.39 at 6, 2.70 at 8, 3.88 at 12 and 4.49 at 16 against a 17.25 ms decode step, linearly interpolated between those points. Verify steps, drafted and accepted tokens, and plain fallback steps are in `nn_stats_t`; text stats print their acceptance and bench JSON carries per-measured-rep arrays as `spec_steps`, `spec_drafted`, `spec_accepted` and `spec_plain_steps`. See `docs/multirow.md` §10. `UNEMBED_PROXY` acts only where the decode graph needs the greedy pick and not the full logit row; sampling, perplexity, multi-row steps and the logits APIs use the exact full unembedding. It needs `unembed.proxy_u2h` in the model file (`docs/nnq-format.md` §5.1) and an NVFP4 unembedding, otherwise the open fails.

### 1.3 The scoreboard

`bench/scoreboard.sh` runs the numbers this document describes in one pass and prints one table plus one JSON line: SB1 `tg128` and SB3 `pp512` from `nomnom bench`, SB2 the decoded step time and tok/s at position 12000 and SB5 the fraction of the byte floor at position 64 from `build/profile --bw 260`, SB4 TTFT on a 10000-token prompt, and the `tools/eval/kl.sh cmp` summary (mean KL, p99, same top-1, ΔNLL). It refuses to run off AC power or outside `powermode 2`, refuses a thermal or performance warning in `pmset -g therm` before the run and marks the run invalid on one after it (§2), and holds the GPU lock `~/.cache/nomnom/gpu.lock` (a directory with an `owner` file, as the other tools take it) so two runs cannot overlap. It exits non-zero when any measurement failed. `--quick` drops SB4 and the KL comparison; `--dry-run` prints the commands without running them. `NOMNOM_EXP_*` variables pass through and label the header.

```bash
bench/scoreboard.sh <model.nnq> [--quick] [--dry-run]
```

## 2. Conditions

Apple Silicon throughput depends on power state and temperature. Control these, and record them:

1. **Power.** Run on AC power. `nomnom bench` reads the first line of `pmset -g batt` and prints the source (`AC Power` or `Battery Power`). Save the full output of `pmset -g batt` with the result. Turn Low Power Mode off (`pmset -g | grep lowpowermode` should show 0).
2. **Thermals.** A laptop under sustained load reduces clocks. Start from an idle, cool machine. Save `pmset -g therm` before and after; a nonzero speed limit or a thermal warning invalidates the run. For long sweeps, pause between engines.
3. **An idle GPU.** Quit apps that use the GPU (browsers with video, other inference engines, screen recorders). The model uses most of the GPU's working set; another process can also force paging. Check Activity Monitor's GPU History, or `sudo powermetrics --samplers gpu_power -n 1`, before starting.
4. **Warm page cache.** Run the benchmark once and discard it, or reboot and record a cold run explicitly. Do the same for every engine.
5. **Same machine, same session.** Compare engines back to back on one machine. Numbers from different machines or different days are not comparable.

## 3. Comparing with llama.cpp and MLX

Run all three engines on the same machine, in the same session, with the same prompt and decode lengths: 512 prompt tokens, 128 generated tokens, 3 repetitions.

### 3.1 nomnom

```bash
make
build/nomnom convert ~/models/inkling-2-mini -o ~/models/inkling-2-mini-q4.nnq   # q4 is the default
build/nomnom bench ~/models/inkling-2-mini-q4.nnq --prompt-tokens 512 --decode 128 --reps 3 --json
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

Each engine runs its own 4-bit format, so "4-bit" means different things:

| Engine | File | Size |
|---|---|---|
| nomnom | `.nnq`, `--quant q4` | 14,925,852,419 B (14.93 GB) |
| llama.cpp | GGUF IQ4_NL | 17,627,940,768 B (16.42 GiB) |
| MLX | mlx-community 4bit | 17.33 GB |

Averaged over 26.4B parameters, that is about 4.5, 5.3 and 5.3 bits per parameter. These averages include everything in each file, and the files do not hold the same tensors: nomnom drops the vision tower and the padded unembedding rows.

What differs:

- **nomnom q4** stores the experts and every large dense matrix as NVFP4: e2m1 values with an e4m3 scale per 16 weights and one f32 factor per matrix, 4.5 bits per weight. The NVFP4 experts of layers 0-19 are the checkpoint's own bytes; the MXFP8 experts of layers 20-23 are requantized to NVFP4. The unembedding is MXFP8 (8.25 bits), and the router, norms and small tensors stay bf16 or f32 (`docs/nnq-format.md` §5).
- **IQ4_NL** is a non-linear 4-bit format with a scale per block of 32 weights. llama.cpp's quantizer keeps some tensors at higher precision; the GGUF's tensor list shows which.
- **MLX 4bit** is affine 4-bit with a scale and bias per group of weights. The model's `config.json` lists the group size and any tensors left unquantized.

Decode at batch 1 reads the weights once per token, so the bytes per token largely set decode speed. When you compare engines, compare the size of what each one reads per token, not the label. A smaller file is faster for the same kernel quality and can be less accurate; a speed comparison should say so.

## 4. The bandwidth ceiling

Decode at batch 1 is bound by memory bandwidth: every token reads the weights it uses once. `docs/inkling2.md` §8 counts those bytes for bf16 dense weights. For the q4 file, with NVFP4 at 9/16 bytes per weight and MXFP8 at 33/32:

| Component | q4 format | Bytes per token |
|---|---|---|
| Attention matrices (uq_fused, wk, wv, wo), 26,892,288 params x 48 visits | NVFP4 | 726.1 MB |
| Router, 128 x 2304 x 48 visits | bf16 | 28.3 MB |
| Loop controllers, 2,359,296 params x 24 visits | NVFP4 | 31.9 MB |
| Dynamic-conv `weight_proj`, 147,456 params x 8 visits | NVFP4 | 0.7 MB |
| Experts, 8 x 4,478,976 B x 48 visits | NVFP4 | 1,719.9 MB |
| Norms, conv taps, AttnRes queries, relative-bias bank | bf16 / f32 | 8.3 MB |
| Unembedding, 200,058 x 2304 | MXFP8 | 475.3 MB |
| **Weights total** | | **2,990.5 MB, about 2.99 GB** |

KV reads add `8 x 4096 x n` bytes for the global visits and `40 x 4096 x min(n, 1024)` for the local ones at context length `n`: 0.20 GB at n = 1024, 0.30 GB at n = 4096, 1.24 GB at n = 32,768.

The ceiling is

```
decode tok/s <= BW / (2.99 GB + KV bytes at n)
```

where BW is the GPU's sustained read bandwidth. Measure it with `make probes` (`bench/probes/gpuprobe.m`) rather than taking the spec sheet number. For example, a sustained 200 GB/s gives at most 67 tok/s at short context and 47 tok/s at 32k.

The ceiling ignores everything except bytes: launch latency, command-buffer round trips, the CPU work between steps, and imperfect bandwidth use on small matrices. Report decode results as a fraction of this ceiling on the same machine; that number says how much is left.

The loop is why the dense weights matter: layers 6-17 run three times per token, so their attention weights and the experts they select are read three times. The experts are the largest share of the q4 budget, then the attention matrices, then the unembedding.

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

For nomnom, start from the `--json` line of `nomnom bench`:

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
| `spec_steps` | speculative verify steps of each measured rep, as an array |
| `spec_drafted` | drafted tokens of each measured rep, as an array |
| `spec_accepted` | accepted draft tokens of each measured rep, as an array |
| `spec_plain_steps` | plain decode steps of each measured rep, as an array |

A result without the command, the revision and the power state is not a result.

## 7. Quality: `nomnom ppl`

Speed changes that alter numerics (a lower precision, a different accumulation order, a fused kernel) need a quality number next to the speed number. `nomnom ppl` gives one.

```
nomnom ppl <model.nnq> [<text-file>] [--ctx N (2048)] [--chunk N (512)] [--ref-fixtures DIR]
           [--save-ref DIR [--topk K (64)] | --kl DIR] [--json]
```

The implementation is `apps/nomnom/cmd_ppl.c`.

- **Perplexity.** The text is tokenized (no BOS) and cut into non-overlapping windows of `--ctx` tokens. Each window starts from an empty context and runs through `nn_prefill` with every row's logits, `--chunk` tokens per call. Row `i` predicts token `i + 1` of its window, so a window of `n` tokens scores `n - 1` predictions. The command reports the mean negative log-likelihood in nats (log-softmax over the softcapped logits, in double), `ppl = exp(mean NLL)`, top-1 next-token accuracy and the wall time.
- **Reference agreement.** `--ref-fixtures DIR` reads a fixture written by `tools/ref/dump_fixtures.py` (`ids.i32`, `logits.f32 [T, Vu]`, `meta.txt`), runs its ids as one prefill and reports how many positions have the fixture's top-1 token, and the mean and max `|dlogit|` over every logit. Batched prefill sums in a different order from the reference, so near-tied positions can disagree (`docs/testing.md` §2.6).

- **Reference distributions.** `--save-ref DIR` writes the text's token ids (`ids.i32`, so another engine can score exactly the same tokens), and for each scored row its log-sum-exp and NLL (`lse.f64`, `nll.f64`) and its top-K ids and logits in descending order (`topk_ids.i32`, `topk_logits.f32`, `[rows][K]`), plus `meta.json` (model, text, knobs, tokens, rows, ctx, chunk, topk). `--kl DIR` runs the same text in the same windows (the token ids and `--ctx` must match; `--chunk` may differ, so the prefill and decode paths can be compared with each other) and reports KL(ref ‖ new) per row: mean, median, p90, p99, p99.9 and max; how often the top-1 tokens agree; the reference's and this run's mean NLL, perplexity and top-1 accuracy; and the ten rows with the largest KL. With `p_i` the reference's probabilities over its stored top-K, `q_i` this run's over the same ids, and `p_tail`, `q_tail` the mass left over (`q_tail` clamped at 1e-12), the KL is `sum p_i log(p_i / q_i) + p_tail log(p_tail / q_tail)`: a lower bound on the full KL by the log-sum inequality, tight when the top-K holds nearly all the mass. The mean `p_tail` is printed so the bound can be judged: on `tour-du-monde-fr.txt` the q4 rows leave 3.8% of their mass outside the top 64, 1.2% outside the top 256 and 0.24% outside the top 1024, and the MXFP8-unembedding file's mean KL against q4 reads 0.0031, 0.0037 and 0.0040 at those K. Use `--topk 1024` for references that judge small changes. A run compared against its own reference gives exactly 0. A change to the decode kernels is measured with `--chunk 1`.

The evaluation text is in `bench/data/` (`bench/data/README.md` lists sources and licenses). The baseline uses `origin-of-species.txt` with the defaults; `tour-du-monde-fr.txt` (French) and `sampler-c.txt` (C) cover other domains. Compare runs only with the same file, `--ctx` and `--chunk`; the numbers are not comparable across tokenizers or models.

### 7.1 The evaluation corpus and `tools/eval/kl.sh`

Lossy changes are judged by KL against references saved from the q4 build, on a fixed corpus: [bench/data/short.txt](../bench/data/short.txt) is the first 18 KB of `origin-of-species.txt`, `tour-du-monde-fr.txt`, `sampler-c.txt`, the first 8 KB of `src/model/graph.m` and of `apps/nomnom/serve.c` (all from commit `99b0ca2`), and 20 chat conversations whose assistant turns were sampled once from q4 at temperature 1 with fixed seeds (`tools/eval/make_chat_corpus.py`), joined with blank lines. `bench/data/README.md` lists the sources, and `long` runs the whole of `bench/data/origin-of-species.txt`. A change to the corpus gets a new file name.

`tools/eval/make_corpus.sh` copies the tracked `short.txt` and the long-context text into `~/models/evals/corpus/`, the directory `kl.sh` reads (`EVAL_DIR` overrides it).

```bash
tools/eval/kl.sh save ~/models/inkling-2-mini-q4.nnq decode prefill long   # once, writes ~/models/evals/ref-q4-99b0ca2/
tools/eval/kl.sh cmp <model.nnq> [decode] [prefill] [long]                 # default: decode
```

`decode` runs `short.txt` at `--ctx 2048 --chunk 1`, one decode step per token; `prefill` the same text in 512-token chunks; `long` `long-origin.txt` at `--ctx 16384` in 512-token chunks. References store the top 1024 logits per row. `NOMNOM_EXP_*` variables pass through, so a knob is measured with `NOMNOM_EXP_X=v tools/eval/kl.sh cmp <model>`. `cmp` prints the `ppl --json` line with a `"path"` field and a one-line summary.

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
build/nomnom serve <model.nnq> --port 8091 --ctx 32768 --parallel 1 &
.venv/bin/python tools/eval/run_evals.py --url http://127.0.0.1:8091 --label <label>
.venv/bin/python tools/eval/run_evals.py --compare A.json B.json   # per suite: both scores, items that flipped
```

`needle` needs a context of 32,768 positions. A full run takes about an hour; run it on finalists, not on every point of a sweep.

### 7.3 Quality tiers

Every lossy setting ships with a tier. The tier is decided by `tools/eval/kl.sh cmp <model> decode` against the q4 references (decode path, `short.txt`, top 1024 per row) and, for a setting proposed as a tier's default, a `run_evals.py` run against the q4 baseline. Where the measured anchors sit, all against the q4 reference:

| Anchor | path | mean KL | p99 KL | same top-1 | ΔNLL |
|---|---|---:|---:|---:|---:|
| q4 against itself | decode | 0 | 0 | 100% | 0 |
| q4, prefill path against the decode reference (f32 summation order only) | prefill | 0.0112 | 0.122 | 97.41% | +0.005% |
| llama.cpp IQ4_NL (5.3 bits per parameter), second half of each window, chat excluded | prefill | 0.0241 | 0.240 | 95.08% | -0.69% |
| MLX 4-bit (mlx-community, 5.3 bits per parameter) | prefill | 0.0521 | 0.602 | 93.24% | +0.15% |

| Tier | mean KL | p99 KL | same top-1 | ΔNLL | evals |
|---|---:|---:|---:|---:|---|
| exact | 0, or at most 0.015 for a change that only reorders f32 sums | ≤ 0.15 | ≥ 97% | within ±0.05% | unchanged |
| balanced | ≤ 0.03 | ≤ 0.35 | ≥ 95% | ≤ +0.15% (MLX 4-bit's own gap) | every suite within its run-to-run noise or 1 point |
| turbo | ≤ 0.08 | ≤ 1.0 | ≥ 92% | ≤ +1.0% | at most 2 points down per suite |

- The exact tier's bound is the noise between two correct implementations: a change that only reorders sums cannot be held below what the prefill and decode paths already show between themselves.
- Balanced keeps the distribution closer to q4 than either competitor is, and the NLL within MLX 4-bit's: a balanced build is as accurate as MLX's 4-bit build by NLL.
- Turbo allows about MLX's distance from q4 in KL with more headroom in the tail. A turbo build is reported with its numbers, never as equal in quality to the 4-bit builds.
- The q4 baseline of the evals is recorded in `bench/perf-ledger.md` (2026-11-25, task evals).

A precision or numerics change is judged against the recorded baseline in `bench/perf-ledger.md`: report the change in mean NLL and top-1 accuracy with the speedup.

### 7.4 Replaying the draft gate offline: `make spec-replay`

`build/spec_replay` (`bench/spec_replay/replay.c`) replays recorded generations through the prompt-lookup drafter and the gate without the GPU: it seeds the drafter with a prompt's ids, and at each step drafts, lets the gate pick how many drafts to verify, accepts those equal to the recorded continuation and emits the next recorded token, as a greedy speculative step would. It prints verify steps, drafted and accepted tokens, and the speedup over plain decoding under the gate's row-cost table. `tools/eval/spec_replay_ids.py` writes the ids from a `tools/eval/spec_workloads.py` result directory. On the 2026-11-27 copy workload the replay reproduced the server's verify steps and accepted drafts exactly, so drafter and gate changes can be compared in seconds before a GPU A/B; the cost table, not a timing, sets its speedup, so a GPU run still decides.

```bash
make spec-replay
.venv/bin/python tools/eval/spec_replay_ids.py <results-dir> <ids-dir>
build/spec_replay <ids-dir>/<label>_copy <ids-dir>/<label>_chat ...
```

## 8. Where the time goes: `make profile`

`make profile` builds `build/profile` (`bench/profile/profile.m`). It is not part of the CLI or the library: it links `src/model/graph.m` and `src/model/prefill.m` compiled with `NN_PROFILE`, which turns the group marks of `src/model/prof.h` into encoder boundaries. Without `NN_PROFILE` the marks expand to nothing; the library's objects are byte-identical with or without them.

```
build/profile <model.nnq> [--pos P[,P...] (64,2000)] [--tokens N (32)] [--warmup N (8)] [--chunk T (512)] [--reps R (8)] [--bw GB/s (242)] [--rows R[,R...]] [--text F[,F...]] [--pf-pos P[,P...] (0)]
```

For each position `P` it prefills `P` synthetic tokens, then runs greedy decode steps. After `--warmup` steps it alternates two encodings of a step:

- **As shipped.** One command buffer, one serial encoder, as `nn_graph_encode` builds it. The tool records the command buffer's GPU time and the CPU time of the encode.
- **Split.** A new compute encoder at each change of kernel group, with GPU timestamps at the start and end of every encoder (`MTLCounterSamplingPointAtStageBoundary`; Apple GPUs do not sample at dispatch boundaries). The groups are those of `prof.h`: embed, attn_res (+norm), message gates, q/k/v projections, fused or split attention, wo + conv, router, moe_group, expert w13 + activation, expert w2 + accumulate, unembed + softcap, argmax.

Each table reports the median over `N` tokens of each group's time, its share of the sum, the unique bytes the group reads (weights, KV rows, AttnRes sources), the achieved bandwidth, and the time those bytes take at `--bw` GB/s (use the figure `make probes` measures on the same machine). It then runs a `T`-token prefill chunk with the last row's logits at each `--pf-pos` position the same two ways and reports time, bytes and TFLOP/s per group; a chunk counts every expert as read once per visit. A chunk at position P first prefills P synthetic tokens; each run then restores the conv states and the position, so every run attends the same number of keys. Decode steps past 1024 keys and the global visits of a prefill chunk past 1024 keys report their attention as `attention (> 1024)`.

With `--rows`, for each R it also times, at the first `P`: R tokens of one sequence through the batched prefill path with every row's logits; the same R tokens as one multi-row step (`nn_rows_encode`, `docs/multirow.md`); and one multi-row step of R independent sequences, context i at position `P + 61 i mod 256`. Each runs from the same saved state every time, and a summary table gives GPU and wall time per step and tokens per second. Bytes count each distinct expert the step's rows select (found by tracing each row's decode step and undoing it) and each row's own KV rows. Sequences are synthetic token ids unless `--text` names files: sequence i is then file `i mod n` from its own offset. `--rows-consecutive` measures only the steps of one sequence; the R independent contexts no longer fit the GPU's working set past about 12,000 positions. Synthetic ids select fewer distinct experts than text; use text for throughput numbers.

Splitting adds an encoder start of a few microseconds per group change (about 500 per token), so the split GPU time exceeds the shipped one; the tool prints both. Use the shares and the per-group times to choose a target, and the shipped GPU time and `nomnom bench` to measure the result.
