# nomnom

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![ci](https://github.com/pinklabshq/nomnom/actions/workflows/ci.yml/badge.svg)](https://github.com/pinklabshq/nomnom/actions/workflows/ci.yml)

nomnom is an inference engine for Apple Silicon, written in C11, Objective-C and Metal. It runs transformer models directly on the GPU instead of through a general graph framework: one process, no Python at runtime.

Today the engine supports one model family, [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini): a 26.4B-parameter mixture-of-experts model with a looped core. It runs the official checkpoint at its own precision: bf16 dense tensors and the unembedding, and the checkpoint's NVFP4 and MXFP8 experts. The model layer and kernels are built around its forward pass; support for more families is the next step.

One command gives you an OpenAI-compatible endpoint for local agents:

```bash
nomnom serve --model inkling-2-mini
```

The first run downloads and caches the model. Later runs open the cache and start in seconds.

## Install

Homebrew:

```bash
brew trust pinklabshq/nomnom
brew install pinklabshq/nomnom/nomnom
```

Homebrew installs a prebuilt macOS arm64 binary; no compiler is needed. To install without a package manager, download [`nomnom-darwin-arm64.tar.gz`](https://github.com/pinklabshq/nomnom/releases/latest/download/nomnom-darwin-arm64.tar.gz) from the latest release, unpack it, and put `nomnom` on your `PATH`.

Upgrade with `brew upgrade nomnom`.

Requirements: Apple Silicon, macOS 15 or later, and at least 24 GB of memory.

## Run

```bash
nomnom serve --model inkling-2-mini
```

On a fresh machine the first run downloads the 19.5 GB checkpoint into the Hugging Face hub cache. The first run needs about 20 GB free.

`nomnom pull inkling-2-mini` does the download without starting the server. `nomnom list` shows what is cached.

`--model` accepts:

- `inkling-2-mini`
- an `org/repo` Hugging Face id
- a local checkpoint directory

The cache is the Hugging Face hub cache: `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else `~/.cache/huggingface/hub`. `HF_TOKEN` is used for gated repos.

Command options are listed when a command runs without arguments.

## Point an agent at it

The server speaks the OpenAI API on `http://127.0.0.1:8080/v1`.

| Setting | Value |
|---|---|
| Base URL | `http://127.0.0.1:8080/v1` |
| API key | any non-empty string; the server does not check it |
| Model | `inkling-2-mini` |

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Explain mixture-of-experts in two sentences."}],"max_tokens":256,"reasoning_effort":"low"}'
```

The answer is in `choices[0].message.content`; the model's reasoning is returned separately in `reasoning_content`, and function tools are returned as OpenAI `tool_calls`. `/v1/completions`, `/v1/models` and `/health` are also available.

The default bind is localhost. `--host 0.0.0.0` exposes the server to your network; it has no authentication, so only do that on a trusted network.

## Commands

| Command | What it does |
|---|---|
| `nomnom serve --model <model>` | OpenAI-compatible server on `127.0.0.1:8080` |
| `nomnom run --model <model> --prompt <text>` | Generate for one prompt |
| `nomnom chat --model <model>` | Interactive chat, one turn per line |
| `nomnom pull <model>` | Download now; prints the snapshot path |
| `nomnom list` | Cached models, sizes and snapshot paths |
| `nomnom bench --model <model>` | Prefill, time to first token and decode throughput |
| `nomnom ppl --model <model> <text>` | Perplexity over a text file |

## Why it is fast

- **The checkpoint's own precision.** Dense tensors and the unembedding stay bf16, the experts keep their NVFP4 and MXFP8 encodings, and only the tensors the graph reads are made resident. The weights stay on the GPU; size and fit on a 24 GB Mac are pending re-measurement.
- **Batched prefill.** Prompt chunks of up to 512 tokens run as one command buffer with batched GEMM and attention kernels.
- **Pipelined greedy decode.** The GPU picks the next token, so the next step is queued while the CPU detokenizes and streams the current one. Prompt-lookup speculative decoding (`NOMNOM_EXP_SPEC=1`) is opt-in and needs a checkpoint whose dense tensors are NVFP4.
- **Continuous batching.** Up to 16 requests decode in one pass over the weights; new requests join between steps.
- **Reference-checked.** A Python reference is bit-exact with HF transformers; the engine is compared at every one of the 48 layer visits, and every Metal kernel against a scalar C reference.

## Benchmarks

**Pending re-measurement.** The table below was measured on the former 4-bit container build, which no longer exists; it does not describe the engine that opens the checkpoint. It stays here until the same runs are repeated at the checkpoint's own precision. Inkling-2-Mini, Apple M4 Pro 24 GB, macOS 27.2, 2K context, 256 greedy output tokens, real prose prompts, each engine's speculative path enabled. Higher is better.

| Engine | 4-bit build | Single stream (tok/s) | Four streams (tok/s) |
|---|---|---:|---:|
| **nomnom** | NVFP4, 14.71 GB | **76.7** | **64.1** |
| MLX-Serve 26.11.4 | oQ4e, 16.21 GB | 48.4 | 37.0 |
| oMLX 0.8.4 | oQ4e, 16.21 GB | 46.2 | 45.2 |
| llama.cpp `1f8baae` | IQ4_NL, 17.63 GB | 25.5 | 46.6 |
| MLX-LM 0.32.3 | affine 4-bit, 17.33 GB | 24.4 | 19.5 |

On the synthetic `pp512`/`tg128` protocol (plain decoding, no speculation), nomnom measures 548.4 and 57.8 tok/s. Those are microbenchmark ratios, not chat rates; the serving table above is the end-to-end number.

Protocol, per-run spread, memory flags, failed loads and raw records: [bench/results/](bench/results/) and [docs/benchmarking.md](docs/benchmarking.md).

## How it works

1. `nn_model_open` maps the checkpoint's shards and wraps the tensors the graph reads in no-copy Metal buffers; a residency set keeps them on the GPU.
2. A token makes 48 layer visits. Local-attention visits keep a 1024-row ring; global visits keep every position.
3. A prompt runs in chunks of up to 512 tokens, one command buffer per chunk. A decode step is one command buffer with one serial compute encoder, and routing stays on the GPU.
4. Greedy decoding keeps up to two steps in flight; a step queued past the end of generation is rolled back.

[docs/architecture.md](docs/architecture.md) covers the request path, memory and limits; [docs/kernels.md](docs/kernels.md) covers the kernels.

## Limits

- Text only. The engine never makes the vision tower resident, and the server rejects image and audio inputs.
- Contexts up to 32,768 tokens.
- Up to 16 sequences per decode step; the server decodes 16 requests together and queues the rest.
- Apple Silicon and macOS 15 or later only.
- No speculative decoding with the model's bundled MTP drafter yet; prompt lookup is the opt-in path on checkpoints with NVFP4 dense tensors.
- The C API is pre-1.0 and may change.

## C API

The CLI is built on `build/libnomnom.a`, whose API is declared in [`include/nomnom/nomnom.h`](include/nomnom/nomnom.h). `nn_model_open` opens a checkpoint directory, `nn_ctx_new` creates a sequence, and `nn_generate` streams tokens through a callback. Link with `-framework Metal -framework Foundation`.

## Development

From a checkout, for contributors:

```bash
make          # build/nomnom and build/libnomnom.a
make install  # optional; PREFIX=$HOME/.local keeps it local
make test     # kernel coverage gate, then every test program
make check    # test, mutation pass, then the suite under ASan and UBSan
make fmt      # clang-format (brew install clang-format)
```

The build needs Xcode Command Line Tools; they are only needed for building from source, not for the Homebrew install.

The Python reference tooling is only for tests and fixture generation:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Tests skip when the tooling or the real model is missing. See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## Documentation

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Opening a model, context state, prefill and decode, memory, limits |
| [docs/inkling2.md](docs/inkling2.md) | The Inkling-2-Mini text forward pass, checked against HF transformers |
| [docs/kernels.md](docs/kernels.md) | The Metal kernels, their numerics and ABI conventions |
| [docs/multirow.md](docs/multirow.md) | Multi-row decode: several sequences or consecutive tokens in one pass |
| [docs/testing.md](docs/testing.md) | Test tiers, tolerances, mutation testing, fixtures |
| [docs/benchmarking.md](docs/benchmarking.md) | Benchmark protocol and the comparison with other engines |

## Security

Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE).
