# nomnom

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An inference engine for Apple Silicon that runs Inkling-2-Mini on a 24 GB Mac.

nomnom runs [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), a 26.4B-parameter mixture-of-experts model (128 experts, 8 active per token) with a looped core: 12 of its 24 layers run three times per token, so each token makes 48 layer visits. nomnom implements that forward pass directly on the GPU instead of through a general graph framework. It is written in C11, Objective-C and Metal, links only the Metal and Foundation frameworks, and needs no Python at runtime.

## Highlights

- **Single-file model format.** `nomnom convert` packs the Hugging Face checkpoint and its tokenizer into one `.nnq` file with a SHA-256 hash for the header and for every data region; `nomnom verify` checks them ([format spec](docs/nnq-format.md)).
- **Fits a 24 GB Mac.** The default 4-bit build stores the experts and large dense matrices as NVFP4 (14.71 GB on disk). Weights plus a full 32k-token context need about 16.2 GB, inside Metal's 19.07 GB recommended working set on a 24 GB M4 Pro, so the whole model stays resident on the GPU.
- **Batched prefill.** Prompts run in chunks of up to 512 tokens, one command buffer per chunk, with batched GEMM and attention kernels.
- **Pipelined greedy decode.** The GPU picks each next token itself, so the next step is queued while the CPU detokenizes and streams the current one.
- **OpenAI-compatible server with continuous batching.** `POST /v1/chat/completions` and `/v1/completions`, streaming or not, with the model's reasoning returned separately as `reasoning_content` and function tools called as OpenAI `tool_calls`. Up to 16 requests decode together in one pass over the weights; new requests join between steps.
- **Reference-checked.** A Python reference implementation is bit-exact with HF transformers in bf16; the engine is checked against it at every one of the 48 layer visits, and every Metal kernel against a scalar C reference ([testing](docs/testing.md)).

## Benchmarks

Inkling-2-Mini on an Apple M4 Pro with 24 GB, macOS 27.2, AC power, high-power mode, other applications closed. Every engine ran in the same session with a warmup and 5 trials; higher is better.

| Engine | Version | Weights (format, size) | Prefill pp512 (tok/s) | Decode tg128 (tok/s) | Time to first token, 512-token prompt |
|---|---|---|---|---|---|
| **nomnom** | `c932f33` | `.nnq` q4 (NVFP4), 14.93 GB | **548.4** | **57.8** | **0.93 s** |
| MLX (mlx-lm) | PR [#2086](https://github.com/ml-explore/mlx-lm/pull/2086) (`e2b5bbd`), mlx 0.32.4 | MLX 4-bit ([mlx-community/Inkling-2-Mini-4bit](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit)), 17.31 GB | 438.5 | 25.2 | not reported |
| llama.cpp | `1f8baae` | GGUF IQ4_NL ([ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF)), 17.63 GB | 261.2 | 27.1 | not reported |
| Ollama | 0.40.17 | nvfp4 (Ollama library, the only published variant), 20.2 GB | does not load | does not load | — |

On the plain synthetic `tg128` protocol, nomnom decodes 2.1x faster than llama.cpp and 2.3x faster than MLX, and prefills 2.1x and 1.25x faster. These are microbenchmark ratios, not chat rates; see the serving run below. Notes from the runs:

- **Memory.** On a 24 GB Mac the GPU may use 19.07 GB. MLX peaked at 18.7 GB and warns that the model is close to that limit. llama.cpp ran its benchmark, but `llama-cli` failed with a GPU out-of-memory error at a 4096-token context and worked at 1024. Ollama refuses to load the model: "model requires 18.8 GiB but only 17.3 GiB are available". nomnom runs contexts up to 32,768 tokens at 16.2 GB.
- **Formats differ.** Each engine runs its own 4-bit build of the same checkpoint, so the weights are not bit-identical across engines. The sizes above are the files each engine loads.
- **Time to first token.** `llama-bench` and `mlx_lm.benchmark` do not report it. Their prefill rates imply about 1.96 s and 1.17 s for 512 tokens, before the first decode step.
- **Output checked.** Every engine that ran answered a short factual prompt correctly before its numbers were recorded.

Protocol: [docs/benchmarking.md](docs/benchmarking.md). Raw records, with commands and full output: [bench/results/](bench/results/).

### Speculative decoding, quality tiers and throughput

The same machine, `nomnom bench <model>` (median of 5, tiers of 3) at `main` `e3d85e4`, AC power, high-power mode. This run had the desktop in use and reads 3-4% below quiet runs of the same build, which measured 66.8-67.7 tok/s plain and 102.3-102.7 with `NOMNOM_EXP_SPEC=1` ([bench/perf-ledger.md](bench/perf-ledger.md), 2026-11-27). Quality is measured against the q4 model's own greedy decode on the evaluation corpus (mean KL, ΔNLL) and on 100 problems each of GSM8K and HumanEval; tiers and protocol in [docs/benchmarking.md](docs/benchmarking.md) section 7.3.

| Setting | Decode tg128 (tok/s) | Mean KL | ΔNLL | GSM8K | HumanEval |
|---|---|---|---|---|---|
| default | 64.4 | reference | reference | 96.0 | 87.8 |
| `NOMNOM_EXP_ATTN_COOP=2` (balanced tier) | 64.7 | 0.0086 | -0.10% | | |
| `NOMNOM_EXP_SPEC=1` (exact tier) | 98.5 | multi-row summation order only | | 98.0 | 83.0 |
| `NOMNOM_EXP_SPEC=1 NOMNOM_EXP_TOPK_MIN_W=0.2` (balanced tier) | 83.1 | 0.0229 | -0.32% | 97.0 | 86.0 |
| `NOMNOM_EXP_TOPK_MIN_W=0.3` (turbo tier) | 69.1 | 0.044 | +0.36% | | |

With `NOMNOM_EXP_SPEC=1` the decoder drafts continuations by prompt lookup and verifies up to 16 tokens in one step, choosing how many from the measured acceptance. The gain depends on the text: on the speculative workloads copy-heavy output runs about twice as fast as plain decoding (117 against 55 tok/s), chat and prose about the same (59-62). `NOMNOM_EXP_ATTN_COOP=2` spreads each sliding-window attention visit over twice the threadgroups and saves about 0.3-0.4 ms per token past a few thousand tokens of context. All `NOMNOM_EXP_*` settings are opt-in. MLX's 25.2 and llama.cpp's 27.1 tok/s above are from their 2026-11-23 runs.

| Decode by context length (plain, GPU time per token) | 64 | 4,000 | 12,000 | 30,000 |
|---|---|---|---|---|
| default | 15.6 ms | 17.7 ms | 18.8 ms | 21.1 ms |
| `NOMNOM_EXP_ATTN_COOP=2` | 15.7 ms | 17.3 ms | 18.5 ms | 20.8 ms |

| Concurrent greedy streams (`nomnom bench --streams`) | aggregate tok/s | per stream |
|---|---|---|
| 8 | 140.5-143.4 | 17.6-17.9 |
| 16 | 178.6-179.8 | 11.2 |

### Serving on a 24 GB Mac (4-bit, real prompts, one and four streams)

The tables above are microbenchmarks. A separate serving run on the same machine
measured real French prose, 2K context, 256 greedy output tokens and a
4-bit-class build of every engine, each with its own speculative path: nomnom
prompt lookup, Splash DFlash2, MTPLX MTP, MLX-Serve DSpark, oMLX MTP, llama.cpp
n-gram lookup. MLX-LM has no draft model for this checkpoint and ran plain. The
table is the median of repeated runs; per-run spread, memory flags and failed
loads are in the full record.

| Engine | 4-bit build | Spec path | Single (tok/s) | Four streams (tok/s) |
|---|---|---|---:|---:|
| **nomnom** | NVFP4, 14.71 GB | prompt lookup | **76.7** | **64.1** |
| MLX-Serve 26.11.4 | oQ4e, 16.21 GB | DSpark | 48.4 | 37.0 |
| oMLX 0.8.4 | oQ4e, 16.21 GB | MTP | 46.2 | 45.2 |
| MTPLX 2.13.3 | NVFP4, 16.02 GB | MTP | 41.6 | refused (507) |
| Splash 1.7.3 | IQ4_NL, 17.63 GB | DFlash2 | 39.8 | 37.5 |
| llama.cpp `1f8baae` | IQ4_NL, 17.63 GB | n-gram lookup | 25.5 | 46.6 |
| MLX-LM 0.32.3 | affine 4-bit, 17.33 GB | none | 24.4 | 19.5 |

Against the strongest 4-bit competitor on each metric, nomnom is 1.6x
single-stream (MLX-Serve, 48.4) and 1.4x four-stream end-to-end (llama.cpp,
46.6). Counting only the decode window, nomnom's four-stream aggregate is 70.7
against MLX-Serve's 48.5 and llama.cpp's 47.3, about 1.5x. Against Splash it is
1.9x and 1.7x. It is not 4x. The 4x figure compared a speculative
synthetic `tg128` run (102.5 tok/s) with a plain MLX run (25.2 tok/s). Protocol,
per-prompt spread, thermal repeats and the per-engine memory flags:
[bench/results/2026-11-28-serving-24gb.md](bench/results/2026-11-28-serving-24gb.md).

### nomnom by milestone

The same machine and protocol, 3 trials each, run back to back in one session. Each row is the engine built from that commit.

| Milestone | Commit | Prefill pp512 (tok/s) | Decode tg128 (tok/s) | Time to first token |
|---|---|---|---|---|
| First end-to-end generation (prompts token by token) | `863ba79` | 55.0 | 47.8 | 9.30 s |
| Fused launches, pipelined greedy decode | `10bfc98` | 63.3 | 55.7 | 8.10 s |
| Batched prefill | `dc093f5` | 540.2 | 56.0 | 0.95 s |
| Cheaper NVFP4 expert decode | `f6161c2` | 541.6 | 57.2 | 0.95 s |
| Code-quality pass (no performance changes) | `c932f33` | 525.3 | 55.9 | 0.97 s |

The last row and the headline nomnom row are the same build; the headline numbers come from the 5-trial run in the comparison session.

## Requirements

| | |
|---|---|
| Hardware | Apple Silicon Mac with at least 24 GB of unified memory for the 4-bit build |
| OS | macOS 15 or later (the kernels target Metal 3.2) |
| Toolchain | Xcode Command Line Tools (`xcode-select --install`). With full Xcode, the kernels are also compiled ahead of time into an embedded metallib; without it, they compile from source when a model is opened. |
| Python | `python3` with its standard library, for two code generators the build runs. No packages, and none at runtime. |
| Disk | About 20 GB for the checkpoint download and 15 GB for the `.nnq` file |

## Quick start

```bash
# Build build/nomnom and build/libnomnom.a
make

# Download the checkpoint (the hf command comes with: pip install -U huggingface_hub).
# mtp.safetensors holds the speculative-decoding drafter, which nomnom does not use.
hf download thinkingmachines/Inkling-2-Mini --exclude mtp.safetensors --local-dir ~/models/inkling-2-mini

# Convert to a 4-bit .nnq file and check it
build/nomnom convert ~/models/inkling-2-mini -o ~/models/inkling-2-mini-q4.nnq
build/nomnom verify ~/models/inkling-2-mini-q4.nnq

# Generate
build/nomnom run ~/models/inkling-2-mini-q4.nnq --chat --prompt "Explain mixture-of-experts in two sentences."
build/nomnom chat ~/models/inkling-2-mini-q4.nnq --effort low

# Serve
build/nomnom serve ~/models/inkling-2-mini-q4.nnq --port 8080

# Benchmark
build/nomnom bench ~/models/inkling-2-mini-q4.nnq
```

With the server running:

```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Hello"}],
  "max_tokens": 256,
  "reasoning_effort": "low"
}'
```

The reply's `choices[0].message` holds the answer in `content` and the model's reasoning in `reasoning_content`.

## Usage

| Command | Does | Key options |
|---|---|---|
| `nomnom convert <hf_dir> -o <out.nnq>` | Converts a Hugging Face checkpoint to `.nnq` | `--quant q4\|native` (default `q4`), `--unembed nvfp4\|mxfp8` (q4 only, default `nvfp4`), `--threads N` |
| `nomnom verify <file.nnq>` | Checks the file's structure and every SHA-256 hash | |
| `nomnom run <model.nnq> --prompt <text>` | Generates text for one prompt | `--chat`, `--system`, `--effort`, `-n N` (default 256), `--temp`, `--top-k`, `--top-p`, `--min-p`, `--seed`, `--stop` (repeatable), `--ctx`, `--stats` |
| `nomnom chat <model.nnq>` | Interactive chat, one user turn per input line; `/quit` leaves | `--system`, `--effort`, sampling options as for `run` |
| `nomnom bench <model.nnq>` | Prefill throughput, time to first token and decode throughput; with `--streams`, aggregate throughput of concurrent greedy streams | `--prompt-tokens N` (512, or 32 with `--streams`), `--decode N` (128), `--reps R` (3, at most 50), `--json`, `--streams 1,2,4,8,16`, `--text FILE` (prompts for `--streams`) |
| `nomnom ppl <model.nnq> [<text-file>]` | Perplexity, mean NLL and top-1 next-token accuracy over a text; with `--ref-fixtures DIR`, top-1 agreement and logit error against `tools/ref` fixtures | `--ctx N` (window, 2048), `--chunk N` (512), `--ref-fixtures DIR`, `--json` |
| `nomnom serve <model.nnq>` | OpenAI-compatible HTTP server: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health` | `--host` (127.0.0.1), `--port` (8080), `--ctx` (16384), `--parallel` (16: contexts for requests decoded together and cached prompts, fewer if they do not fit), `--ignore-tools` (answer requests that define tools as plain chat, without calling them), `--prefix-cache DIR` (persistent prompt-prefix cache, off by default), `--prefix-cache-gb N` (8) |

Each command prints its options when run without arguments; `nomnom --help` lists the commands. `serve` keeps a pool of contexts, one per request it decodes at once, the rest caching recent prompts so a request that extends one (the next turn of a chat) prefills only its new tokens: on a 24 GB Mac 5 fit at the default 16384 positions, 13 at `--ctx 4096`, 16 at `--ctx 2048`. With `--prefix-cache DIR`, `serve` also writes a context snapshot at the last 512-token boundary of each prompt and of its system message. Each file is named by the lowercase hex SHA-256 of the prefix's token ids together with the model header hash, context size and experimental knobs. A later request, including one in another server process with the same configuration, starts from the longest matching boundary after the snapshot's stored token ids are verified. The scheduler captures a snapshot with one GPU blit and hands it to a writer thread, so the atomic file write and its fsyncs do not pause decode steps. The writer deduplicates pending writes by path, keeps at most one write in flight with at most 1 GiB of snapshots queued behind it, skips a save over that cap, and drains its queue during a clean shutdown. Loads skip a path whose write is still queued or in flight. When the cache grows past `--prefix-cache-gb` (8 GiB by default), the least recently used snapshots are evicted by file access time. Disk hits count as cached prompt tokens in responses and request logs. A failed disk probe falls back to an in-memory hit whenever it leaves that hit's context intact, copying the hit when the probe used a spare context; the context is reset only when neither source is usable. Generation is greedy unless `--temp` is set. The context defaults to 4096 tokens and can be raised to 32768 with `--ctx`.

**Reasoning.** Inkling-2-Mini's chat template carries a thinking-effort level, and the model usually answers with a reasoning part followed by the answer. `--effort` (and `reasoning_effort` in the server) sets the level: `none`, `minimal`, `low`, `medium`, `high` (the default), `xhigh`, `max`, or a number in [0, 0.99]. `run --chat` and `chat` print only the answer to a pipe; on a terminal the reasoning is shown dimmed before it. The server returns the two parts separately as `reasoning_content` and `content`.

## C API

The CLI is built on `build/libnomnom.a`, whose API is declared in [`include/nomnom/nomnom.h`](include/nomnom/nomnom.h). The API is pre-1.0 and may change.

```c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nomnom/nomnom.h"

static int on_token(void *user, int32_t id, const char *text, size_t len) {
    (void)user, (void)id;
    fwrite(text, 1, len, stdout);
    fflush(stdout);
    return 0; /* nonzero stops generation */
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <model.nnq>\n", argv[0]);
        return 2;
    }
    nn_model_t *m = NULL;
    if (nn_model_open(argv[1], NULL, &m) != NN_OK) { /* NULL: 4096-token context */
        fprintf(stderr, "open: %s\n", nn_last_error());
        return 1;
    }
    nn_ctx_t *c = nn_ctx_new(m);
    const nn_chat_msg_t msgs[] = {{"user", "Explain mixture-of-experts in two sentences."}};
    char *prompt = c ? nn_chat_render(m, msgs, 1, "low") : NULL;
    int32_t *ids = NULL;
    size_t n = 0;
    int rc = prompt ? nn_tokenize(m, prompt, strlen(prompt), &ids, &n) : NN_E_ARG;
    if (rc == NN_OK) {
        const nn_gen_params_t p = {.max_tokens = 512}; /* zero fields: greedy, no penalties */
        rc = nn_generate(c, ids, n, &p, on_token, NULL);
        printf("\n");
    }
    if (rc != NN_OK && rc != NN_E_CTX) fprintf(stderr, "error: %s\n", nn_last_error());
    free(ids);
    free(prompt);
    nn_ctx_free(c);
    nn_model_close(m);
    return rc == NN_OK ? 0 : 1;
}
```

```bash
clang -std=c11 -Iinclude example.c build/libnomnom.a -framework Metal -framework Foundation -o example
```

This prints the reasoning and the answer as one stream. To tell them apart, track the `<|content_thinking|>` and `<|content_text|>` token ids in the callback, as `apps/nomnom/cli.c` does.

To generate for several sequences at once, give each its own context, prefill each prompt, and advance them together with `nn_step_batch`, which runs up to 16 contexts in one pass over the weights and can pick each greedy token on the GPU; `apps/nomnom/serve.c` and `bench --streams` do this.

## How it works

1. `nn_model_open` maps the `.nnq` file and wraps it in no-copy Metal buffers; nothing is copied, and a residency set keeps every weight on the GPU.
2. Each layer visit has its own KV cache and short-convolution state. Local-attention visits keep a 1024-row ring; global visits keep every position.
3. A prompt runs in chunks of up to 512 tokens. Each chunk is one command buffer that runs all 48 visits over every token of the chunk with batched kernels.
4. A decode step is one command buffer with one serial compute encoder. Routing stays on the GPU, so a token's 48 visits need no CPU round trip.
5. Greedy decoding keeps up to two steps in flight; a step queued past the end of generation is rolled back.

[docs/architecture.md](docs/architecture.md) covers the request path, memory and limits; [docs/kernels.md](docs/kernels.md) covers the kernels.

**Correctness.** The forward pass is specified in [docs/inkling2.md](docs/inkling2.md), with citations into the HF transformers implementation (5.24.0). Three tiers of tests tie the engine to it: every Metal kernel against a scalar C reference, with tolerances in bf16 steps and planted bugs the tests must catch; the whole engine against the Python reference on a tiny checkpoint with the real layer pattern, comparing the hidden state and expert choices after each of the 48 visits and the logits; and the Python reference against HF transformers itself. [docs/testing.md](docs/testing.md) describes each tier.

## Status and limitations

- Text only. The converter skips the vision tower, and the server rejects image and audio inputs.
- Contexts of up to 32,768 tokens.
- Up to 16 sequences per decode step. The server decodes up to 16 requests together and queues the rest; a prompt reuses a cached context only when a whole earlier prompt is its prefix.
- A context cannot drop positions, so `chat` starts each turn from whichever of the live context and a snapshot of the previous prompt holds the longer prefix of the new prompt, and re-runs the whole conversation only when neither does.
- No speculative decoding with the MTP drafter.
- Apple Silicon and macOS 15 or later only.

[docs/architecture.md](docs/architecture.md) §8 lists where each limit is enforced.

## Roadmap

- **Now:** Inkling-2-Mini text generation, the 4-bit build, a single sequence, contexts up to 32k tokens.
- **Next:** speculative decoding with the model's bundled MTP drafter; longer contexts; vision input.
- **Later:** more open-weight model families on the same engine, which means generalizing the model layer, the converter and the kernels; tuning across Apple Silicon generations from M1 to M4.

## Project layout

```
include/nomnom/   public C API
src/              libnomnom.a
  api/            model, context, generation loop
  format/         .nnq and safetensors readers, SHA-256
  model/          weights, per-sequence state, decode graph, batched prefill, executor
  gpu/            Metal device layer, kernel ABI; kernels/ holds the .metal sources
  tok/            tokenizer and chat template
  sample/         sampler
  util/           JSON scanner
apps/nomnom/      the CLI: convert, verify, run, chat, bench, ppl, serve
tests/            unit/ and gpu/ tests; ref/ holds C references and Python fixture generators
tools/            build-time generators; ref/ holds the Python reference model
bench/            hardware probes, the kernel-group profiler, evaluation text, recorded results and the perf ledger
docs/             specifications and design notes
```

## Documentation

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | How the engine is organized: opening a model, context state, prefill and decode, generation, memory, limits |
| [docs/inkling2.md](docs/inkling2.md) | The Inkling-2-Mini text forward pass, checked against HF transformers |
| [docs/nnq-format.md](docs/nnq-format.md) | The `.nnq` file format |
| [docs/kernels.md](docs/kernels.md) | The Metal kernels, their numerics and ABI conventions |
| [docs/multirow.md](docs/multirow.md) | The multi-row decode step: several sequences or consecutive tokens in one pass over the weights |
| [docs/testing.md](docs/testing.md) | Test tiers, tolerances, mutation testing, fixtures |
| [docs/benchmarking.md](docs/benchmarking.md) | Benchmark protocol and the comparison with llama.cpp and MLX |

## Development

```bash
make          # build/nomnom and build/libnomnom.a
make test     # kernel coverage gate, then every test program
make check    # test, mutation pass, then the suite under ASan and UBSan: the gate before a PR
make fmt      # clang-format (brew install clang-format)
make debug    # -O0 -g build in build/debug
make probes   # hardware probes: CPU and GPU read bandwidth, GPU dispatch latency, simdgroup-matrix rate
make profile  # build/profile: GPU time per kernel group of decode and prefill on a real model
```

Tests that need the Python reference tooling or the real model exit as skipped when it is missing. To run them, set up the pinned tooling:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

`t_sample` uses the system `python3` with numpy instead. See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request. This project follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## Security

Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE)
