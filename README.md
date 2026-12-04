# nomnom

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![ci](https://github.com/pinklabshq/nomnom/actions/workflows/ci.yml/badge.svg)](https://github.com/pinklabshq/nomnom/actions/workflows/ci.yml)

nomnom is a native Apple Silicon inference engine written in C11, Objective-C, and Metal. It runs transformers directly on the GPU in a single process with no Python at runtime.

Currently supports [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26.4B MoE with a looped core) directly from Hugging Face safetensors, via CLI, an OpenAI-compatible HTTP server, or `libnomnom.a`.

**Requirements:** Apple Silicon, macOS 15+, 16 GB+ memory.

![nomnom running Inkling-2-Mini](docs/demo.gif)

([MP4 video](docs/demo.mp4))

## Install

**Homebrew** (prebuilt arm64 binary):

```bash
brew trust pinklabshq/nomnom
brew install pinklabshq/nomnom/nomnom
```

Upgrade with `brew upgrade nomnom`.

**Release binary:** download [`nomnom-darwin-arm64.tar.gz`](https://github.com/pinklabshq/nomnom/releases/latest/download/nomnom-darwin-arm64.tar.gz), unpack it, and place `nomnom` on your `PATH`.

**From source** (requires Xcode Command Line Tools):

```bash
make          # builds build/nomnom and build/libnomnom.a
make install  # optional; PREFIX=$HOME/.local keeps it local
make test     # kernel coverage gate and test suite
```

## Quick Start

```bash
nomnom pull inkling-2-mini
nomnom serve --model inkling-2-mini
```

`pull` downloads the 19.5 GB checkpoint into your Hugging Face cache (~20 GB free required). You can also run a single prompt or interactive chat directly:

```bash
nomnom run --model inkling-2-mini --prompt "Explain mixture-of-experts in two sentences." --chat
nomnom chat --model inkling-2-mini
```

### OpenAI-Compatible Server

`nomnom serve` listens on `http://127.0.0.1:8080/v1` and exposes `/v1/chat/completions`, `/v1/completions`, `/v1/models`, and `/health`. By default no API key is required; pass `--api-key <key>` (or set `NOMNOM_API_KEY`) to require `Authorization: Bearer <key>`.

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Explain mixture-of-experts in two sentences."}],"max_tokens":256,"reasoning_effort":"low"}'
```

Responses return text in `choices[0].message.content`, reasoning separately in `reasoning_content`, and function tools as OpenAI `tool_calls`. Use `--host 0.0.0.0` (with `--api-key`) to expose the server on your network, and `--cors` to enable CORS preflight and browser access.

### Commands

| Command | Description |
|---|---|
| `nomnom pull <model>` | Download a checkpoint to the HF cache and print its path |
| `nomnom list` | List cached models, sizes, and snapshot paths |
| `nomnom serve --model <model>` | Start the OpenAI-compatible HTTP server |
| `nomnom run --model <model> --prompt <text>` | Generate text for one prompt |
| `nomnom chat --model <model>` | Interactive chat (one turn per line) |
| `nomnom bench --model <model>` | Measure prefill, TTFT, and decode throughput |
| `nomnom ppl --model <model> [<text-file>]` | Measure perplexity or logit agreement (`--ref-fixtures`, `--kl`) |

Run any command without arguments to print its full usage.

## Configurations

### Model Resolution (`--model`)

`--model` accepts `inkling-2-mini`, a Hugging Face `org/repo` ID, or a local checkpoint directory path. Cached models resolve from `$HF_HUB_CACHE`, then `$HF_HOME/hub`, then `~/.cache/huggingface/hub` (using `HF_TOKEN` for gated repos).

### Memory Tiers (`--memory`)

Available on `serve`, `run`, `chat`, `ppl`, and `bench`. When all experts do not fit in GPU memory, nomnom keeps a bounded GPU expert cache and streams missing experts from the SSD with bit-identical logits and no `sudo` required.

| Value | Behavior |
|---|---|
| `auto` (default) | All experts resident (`full`) if memory allows; otherwise the largest expert cache available RAM leaves |
| `full` | Force all experts resident; if memory is too tight, prints the `sudo sysctl iogpu.wired_limit_mb=<N>` value or app memory needed |
| `balanced` | Keep ~65% of expert bytes in the GPU cache |
| `lite` | Keep ~45% of expert bytes in the GPU cache |
| `<GB>` | Explicit expert cache size in GB (`>= 4`, e.g. `--memory 7.5`) |

### Precision (`--precision`)

Available on `serve`, `run`, `chat`, `ppl`, and `bench`.

| Value | Behavior |
|---|---|
| `official` (default) | Runs the checkpoint's native encodings: BF16 dense tensors and unembedding, NVFP4 and MXFP8 experts |
| `compact` | Quantizes dense GEMV weights, embedding, unembedding, and MXFP8 expert layers to NVFP4 on CPU at load (~4 s on M4 Pro, nothing written to disk). Cuts ~4.2 GB so more experts stay resident (+0.78% NLL vs `official`) |

Examples:

```bash
nomnom serve --model inkling-2-mini --memory balanced
nomnom run --model inkling-2-mini --memory lite --precision compact --prompt "Hello"
```

### Command Options

**`serve`:**
- `--host <host|ip>` (`127.0.0.1`; supports `localhost`, IPv4, and IPv6), `--port <port>` (`8080`)
- `--ctx <tokens>` (`16384`, max `32768`)
- `--parallel <N>` (up to `4` by default on <= 24 GB Macs, up to `16` on larger Macs; fewer if working set exceeds GPU memory)
- `--api-key <key>` (require bearer auth on `/v1/*`; falls back to `NOMNOM_API_KEY`)
- `--cors` (add `Access-Control-Allow-*` headers and answer `OPTIONS` preflight)
- `--ignore-tools` (answer requests that pass tool definitions as plain chat)
- `--prefix-cache <dir>`, `--prefix-cache-gb <N>` (`8` GiB LRU cache of 512-token prompt prefix snapshots across restarts)

**`run` and `chat`:**
- `--chat` (`run` only: format `--prompt` as a chat turn and print only the reply)
- `--system <text>`, `--effort <level>`
- `-n` / `--max-tokens <N>` (`256` in `run`, `0` = until EOS in `chat`)
- `--temp <T>`, `--top-k <K>`, `--top-p <P>`, `--min-p <M>`, `--seed <S>`, `--stop <text>` (up to 8)
- `--ctx <tokens>`, `--stats` (print prefill, decode, TTFT, memory, and speculative acceptance stats)

**`bench`:**
- `--prompt-tokens <N>` (`512`, or `32` with `--streams`), `--decode <N>` (`128`), `--reps <R>` (`3`, max `50`)
- `--memory <setting[,setting...]>` (default `full`; evicts checkpoint pages from the OS page cache before each non-`full` setting)
- `--streams <N[,N...]>` (`1..16` concurrent batched streams), `--text <file>` (prompt tokens from file), `--synthetic` (uniform random token IDs instead of the built-in prose/code fixture)
- `--json`

**`ppl`:**
- `--ctx <N>` (`2048`), `--chunk <N>` (`512`, up to `2048`)
- `--ref-fixtures <dir>`, `--save-ref <dir> [--topk <K>]`, `--kl <dir>`, `--json`

## Benchmarks

### Memory Tiers & Precision

Measured on an Apple M4 Pro (24 GB, AC power, other apps open, default GPU wired limit) using `nomnom bench --memory <setting>`, `tg128` in tok/s with speculative decoding off and OS page cache evicted before each setting:

| `--memory` | `official` (tok/s) | `compact` (tok/s) |
|---|---:|---:|
| `4` | 8.2 | 12.9 |
| `6` | 11.3 | 28.1 |
| `8` | 14.5 | 38.4 |
| `10` | 19.3 | 50.7 |
| `lite` | 12.8 | 19.7 |
| `balanced` | 13.5 | 28.1 |
| `auto` | 22.4 *(4.2 GB cache)* | 64.7 *(all experts resident)* |

- `auto` scales with free RAM: on a quieter 24 GB Mac, `official` `auto` reached 29–37 tok/s with speculation on, and `official` `full` (with `iogpu.wired_limit_mb` raised) decodes at ~40 tok/s.
- Prompt-lookup speculation boosts repetitive outputs (copying text at `lite`: 18.6 vs 10.6 tok/s).
- Cache-mode prefill runs in 2048-token chunks (4096-token prompt at `lite`: ~330 tok/s).

**`compact` quality vs `official`** (27,904-token mix of English, French, C code, and chat):

| Metric | `official` | `compact` |
|---|---:|---:|
| Mean NLL (nats) | 1.3807 | 1.3914 (+0.78%) |
| Perplexity | 3.978 | 4.021 |
| Top-1 accuracy | 71.69% | 71.40% |
| Top-1 agreement with `official` | — | 94.4% |
| Mean KL from `official` | — | 0.037 |

### Engine Comparison

Inkling-2-Mini on Apple M4 Pro 24 GB (macOS 27.2, AC power, 2K context, 256 greedy output tokens, real prose prompts, speculative decoding enabled). `nomnom` runs the official checkpoint in `full` mode (18.9 GB resident, measured 2026-12-01); the other engines run 4-bit builds from the 2026-11-28 comparison. Higher is better:

| Engine | Weights | Single stream (tok/s) | Four streams (tok/s) |
|---|---|---:|---:|
| **nomnom** | official BF16 + NVFP4/MXFP8 experts, 18.9 GB | 47.7 (42.4–65.5) | 33.3 (26.6–44.4) |
| MLX-Serve 26.11.4 | oQ4e, 16.21 GB | 48.4 | 37.0 |
| oMLX 0.8.4 | oQ4e, 16.21 GB | 46.2 | 45.2 |
| llama.cpp `1f8baae` | IQ4_NL, 17.63 GB | 25.5 | 46.6 |
| MLX-LM 0.32.3 | affine 4-bit, 17.33 GB | 24.4 | 19.5 |

- The four-stream column is wall-clock throughput including prefill. Without prefill, `nomnom bench --streams 4` decodes at 78.4 tok/s aggregate.
- On synthetic `nomnom bench`: `pp512` 579.2 / 558.0 tok/s and `tg128` 41.0 / 39.6 tok/s (`official` `full`).
- Raw results and methodology: [bench/results/](bench/results/) and [docs/benchmarking.md](docs/benchmarking.md).

## Limits

- **Text only:** vision tower is not loaded; image and audio inputs are rejected.
- **Context length:** up to 32,768 tokens.
- **Batching:** up to 16 concurrent decode sequences per step (additional requests queue).
- **Speculative decoding:** prompt-lookup drafting is always on; the bundled MTP drafter is not yet wired in.

## C API & Docs

Link against `build/libnomnom.a` (`include/nomnom/nomnom.h`) with `-framework Metal -framework Foundation -framework IOKit`. The C API is pre-1.0.

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Model loading, KV/conv state, prefill and decode, memory tiers |
| [docs/inkling2.md](docs/inkling2.md) | Inkling-2-Mini text forward pass |
| [docs/kernels.md](docs/kernels.md) | Metal kernels, numerics, and ABI conventions |
| [docs/multirow.md](docs/multirow.md) | Multi-row decode and speculative verification |
| [docs/testing.md](docs/testing.md) | Test tiers, tolerances, mutation testing, fixtures |
| [docs/benchmarking.md](docs/benchmarking.md) | Benchmark protocol and competitor comparisons |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Contribution guidelines and `.venv` reference setup |
| [SECURITY.md](SECURITY.md) | Private vulnerability reporting |

[MIT License](LICENSE).
