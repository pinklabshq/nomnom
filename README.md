# nomnom

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An inference engine for Apple Silicon that runs Inkling-2-Mini on a 24 GB Mac.

nomnom runs [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), a 26.4B-parameter mixture-of-experts model (128 experts, 8 active per token) with a looped core: 12 of its 24 layers run three times per token, so each token makes 48 layer visits. nomnom implements that forward pass directly on the GPU instead of through a general graph framework. It is written in C11, Objective-C and Metal, links only the Metal and Foundation frameworks, and needs no Python at runtime.

## Highlights

- **Single-file model format.** `nomnom convert` packs the Hugging Face checkpoint and its tokenizer into one `.nnq` file with a SHA-256 hash for the header and for every data region; `nomnom verify` checks them ([format spec](docs/nnq-format.md)).
- **Fits a 24 GB Mac.** The default 4-bit build stores the experts and large dense matrices as NVFP4 (14.93 GB on disk). Weights plus a full 32k-token context need about 16.2 GB, inside Metal's 19.07 GB recommended working set on a 24 GB M4 Pro, so the whole model stays resident on the GPU.
- **Batched prefill.** Prompts run in chunks of up to 512 tokens, one command buffer per chunk, with batched GEMM and attention kernels.
- **Pipelined greedy decode.** The GPU picks each next token itself, so the next step is queued while the CPU detokenizes and streams the current one.
- **OpenAI-compatible server.** `POST /v1/chat/completions` and `/v1/completions`, streaming or not, with the model's reasoning returned separately as `reasoning_content`.
- **Reference-checked.** A Python reference implementation is bit-exact with HF transformers in bf16; the engine is checked against it at every one of the 48 layer visits, and every Metal kernel against a scalar C reference ([testing](docs/testing.md)).

## Benchmarks

Same machine, same model, back to back:

| Engine | Version | Weights (format, size) | Prefill pp512 (tok/s) | Decode tg128 (tok/s) | TTFT, 512 tokens |
|---|---|---|---|---|---|
| nomnom | latest | `.nnq` q4 (NVFP4), 14.93 GB | — | — | — |
| llama.cpp | `1f8baae` | GGUF IQ4_NL ([ggml-org/Inkling-2-Mini-GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF)), 16.42 GiB | — | — | — |
| MLX (mlx-lm) | PR [#2086](https://github.com/ml-explore/mlx-lm/pull/2086) | MLX 4-bit ([mlx-community/Inkling-2-Mini-4bit](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit)), 17.33 GB | — | — | — |

Conditions: one Mac (chip, memory and macOS version recorded with each run), AC power, Low Power Mode off; protocol in [docs/benchmarking.md](docs/benchmarking.md), raw records in [bench/results/](bench/results/).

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
| `nomnom convert <hf_dir> -o <out.nnq>` | Converts a Hugging Face checkpoint to `.nnq` | `--quant q4\|native` (default `q4`), `--threads N` |
| `nomnom verify <file.nnq>` | Checks the file's structure and every SHA-256 hash | |
| `nomnom run <model.nnq> --prompt <text>` | Generates text for one prompt | `--chat`, `--system`, `--effort`, `-n N` (default 256), `--temp`, `--top-k`, `--top-p`, `--min-p`, `--seed`, `--stop` (repeatable), `--ctx`, `--stats` |
| `nomnom chat <model.nnq>` | Interactive chat, one user turn per input line; `/quit` leaves | `--system`, `--effort`, sampling options as for `run` |
| `nomnom bench <model.nnq>` | Prefill throughput, time to first token and decode throughput | `--prompt-tokens N` (512), `--decode N` (128), `--reps R` (3, at most 50), `--json` |
| `nomnom serve <model.nnq>` | OpenAI-compatible HTTP server: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health` | `--host` (127.0.0.1), `--port` (8080), `--ctx` (4096) |

Each command prints its options when run without arguments; `nomnom --help` lists the commands. Generation is greedy unless `--temp` is set. The context defaults to 4096 tokens and can be raised to 32768 with `--ctx`.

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
    nn_ctx_t *c = nn_ctx_new(m, 0);
    const nn_chat_msg_t msgs[] = {{"user", "Explain mixture-of-experts in two sentences."}};
    char *prompt = c ? nn_chat_render(m, msgs, 1, "low") : NULL;
    int32_t *ids = NULL;
    size_t n = 0;
    int rc = prompt ? nn_tokenize(m, prompt, strlen(prompt), 0, &ids, &n) : NN_E_ARG;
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

## How it works

1. `nn_model_open` maps the `.nnq` file and wraps it in no-copy Metal buffers; nothing is copied, and a residency set keeps every weight on the GPU.
2. Each layer visit has its own KV cache and short-convolution state. Local-attention visits keep a 1024-row ring; global visits keep every position.
3. A prompt runs in chunks of up to 512 tokens. Each chunk is one command buffer that runs all 48 visits over every token of the chunk with batched kernels.
4. A decode step is one command buffer with one serial compute encoder. Routing stays on the GPU, so a token's 48 visits need no CPU round trip.
5. Greedy decoding keeps up to two steps in flight; a step queued past the end of generation is rolled back.

[docs/architecture.md](docs/architecture.md) covers the request path, memory and limits; [docs/kernels.md](docs/kernels.md) covers the kernels.

**Correctness.** The forward pass is specified in [docs/inkling2.md](docs/inkling2.md), with citations into the HF transformers implementation (5.24.0). Three tiers of tests tie the engine to it: every Metal kernel against a scalar C reference, with tolerances in bf16 steps and planted bugs the tests must catch; the whole engine against the Python reference on a tiny checkpoint with the real layer pattern, comparing the hidden state and expert choices after each of the 48 visits and the logits; and the Python reference against HF transformers itself. [docs/testing.md](docs/testing.md) describes each tier.

## Status and limitations

- Text only. The converter skips the vision tower, and the server rejects image and audio inputs and tool calls.
- Contexts of up to 32,768 tokens.
- One sequence at a time. The server handles one request at a time, each from an empty context.
- A context cannot drop positions, so `chat` re-runs the whole conversation as a prompt on every turn.
- No speculative decoding with the MTP drafter.
- Apple Silicon and macOS 15 or later only.

[docs/architecture.md](docs/architecture.md) §8 lists where each limit is enforced.

## Roadmap

- **Now:** Inkling-2-Mini text generation, the 4-bit build, a single sequence, contexts up to 32k tokens.
- **Next:** speculative decoding with the model's bundled MTP drafter; multiple concurrent sequences in the server; longer contexts; vision input.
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
apps/nomnom/      the CLI: convert, verify, run, chat, bench, serve
tests/            unit/ and gpu/ tests; ref/ holds C references and Python fixture generators
tools/            build-time generators; ref/ holds the Python reference model
bench/            hardware probes and recorded benchmark results
docs/             specifications and design notes
```

## Documentation

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | How the engine is organized: opening a model, context state, prefill and decode, generation, memory, limits |
| [docs/inkling2.md](docs/inkling2.md) | The Inkling-2-Mini text forward pass, checked against HF transformers |
| [docs/nnq-format.md](docs/nnq-format.md) | The `.nnq` file format |
| [docs/kernels.md](docs/kernels.md) | The Metal kernels, their numerics and ABI conventions |
| [docs/testing.md](docs/testing.md) | Test tiers, tolerances, mutation testing, fixtures |
| [docs/benchmarking.md](docs/benchmarking.md) | Benchmark protocol and the comparison with llama.cpp and MLX |

## Development

```bash
make          # build/nomnom and build/libnomnom.a
make test     # kernel coverage gate, then every test program
make check    # test, mutation pass, then the suite under ASan and UBSan: the gate before a PR
make fmt      # clang-format (brew install clang-format)
make debug    # -O0 -g build in build/debug
make probes   # hardware probes: CPU and GPU read bandwidth, GPU dispatch latency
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
