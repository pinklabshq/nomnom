# Benchmarking

nomnom's goal is to be the fastest way to run Inkling-2-Mini on a Mac. A claim like that is only worth something if anyone can reproduce the measurement. This document is the protocol: what `nomnom bench` measures, how to run it, how to run llama.cpp and MLX the same way, and how to record a result.

No results are published yet. Numbers go into `bench/results/` (section 6) when they come from a recorded run on a stated machine.

## 1. What `nomnom bench` measures

```
nomnom bench <model.nnq> [--prompt-tokens N (512)] [--decode N (128)] [--reps R (3)] [--json]
```

The implementation is `apps/nomnom/cmd_bench.c`. It opens the model with a context of `max(N_prompt, N_decode) + 16` positions and one context, then runs `R + 1` repetitions. Repetition 0 is a warm-up and is reported but excluded. The results are the **median** of repetitions 1..R.

Each repetition does two runs, each from an empty context (`nn_ctx_reset`):

| Metric | Run | Definition |
|---|---|---|
| prefill tok/s (`pp`) | `nn_generate` on an N-token prompt, `max_tokens = 1` | N / time spent in `nn_prefill` |
| TTFT | same run | time from the start of `nn_generate` to the first sampled token: prefill plus one argmax over the logits |
| decode tok/s (`tg`) | `nn_generate` on a 1-token prompt, `max_tokens = N + 1`, `ignore_eos` | decode steps / time spent in `nn_decode_step` |

Details that affect comparisons:

- **Token ids are synthetic.** A fixed linear congruential sequence over ids 1000..50999, the ordinary-text range. They are not a real prompt. Routing depends on the tokens, so a real prompt may route differently; the expert bytes read per token are the same (8 per visit), but cache locality may differ.
- **Greedy decoding.** No sampler runs; each token is an argmax on the CPU.
- **Decode time excludes the CPU between steps.** `decode_ms` sums the wall time of each `nn_decode_step` call (encode, commit, wait for the GPU). The argmax and detokenization between steps are outside it. A 128-token decode run therefore measures the GPU step rate, not end-to-end streaming.
- **Decode runs at short context.** Positions 1..N. Long-context decode is slower because global attention reads all earlier keys (section 4).
- **Prefill runs one token per command buffer**, up to 8 in flight (`docs/architecture.md` §4). Prefill numbers will change when batched prefill is wired in.
- **Load time** (`load_ms`, from `nn_model_open`) is reported once. On a cold page cache it is dominated by reading the file; run once to warm it, or record which case you measured.

Output, text form:

```
<path> | <chip> | <RAM> GB | macOS <version> | <power source>
rep 0 (warm-up): pp512 ... tok/s | tg128 ... tok/s | ttft ... ms
rep 1: ...
median of 3: pp512 ... tok/s | tg128 ... tok/s | ttft ... ms | load ... s
```

With `--json`, one line with the fields listed in section 6.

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

## 5. Microbenchmarks

GPU kernel tests accept `--bench` (`tests/gpu/gpu_test.h`) and print kernel times alongside the checks. Use them to compare kernel variants. They are not the end-to-end numbers above and should not be quoted as such.

## 6. Recording a result

`bench/results/` does not exist yet; the first recorded run creates it. Store one JSON file per engine per run, named `<YYYY-MM-DD>-<chip>-<engine>.json`, for example `2026-11-23-m4pro-24gb-nomnom.json`.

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

and add:

| Field | Meaning |
|---|---|
| `engine` | `nomnom`, `llama.cpp` or `mlx-lm` |
| `revision` | nomnom or llama.cpp commit, mlx-lm PR head commit |
| `artifact` | file name, size in bytes, and for `.nnq` the `quant` mode |
| `command` | the exact command line |
| `raw` | the engine's full output as printed |
| `pmset_batt`, `pmset_therm` | the full `pmset -g batt` output and `pmset -g therm` before and after |
| `gpu_bw_gbs` | the GPU read bandwidth from `make probes` on that machine, if measured |
| `notes` | anything unusual: cold cache, background load, a different prompt |

A result without the command, the revision and the power state is not a result.
