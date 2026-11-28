# nomnom

[![License: Elastic 2.0](https://img.shields.io/badge/License-Elastic_2.0-blue.svg)](LICENSE)
[![ci](https://github.com/pinklabshq/nomnom/actions/workflows/ci.yml/badge.svg)](https://github.com/pinklabshq/nomnom/actions/workflows/ci.yml)

nomnom is an inference engine for Apple Silicon, written in C11, Objective-C and Metal. It runs transformer models directly on the GPU instead of through a general graph framework: one model format, one process, no Python at runtime.

Today the engine supports one model family, [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini): a 26.4B-parameter mixture-of-experts model with a looped core, packed to 4 bits so it stays resident on a 24 GB Mac. The model layer, converter and kernels are built around its forward pass; support for more families is the next step.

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

npm:

```bash
npm install -g @pinklabshq/nomnom
```

Both install a prebuilt macOS arm64 binary; no compiler is needed. To install without a package manager, download [`nomnom-darwin-arm64.tar.gz`](https://github.com/pinklabshq/nomnom/releases/latest/download/nomnom-darwin-arm64.tar.gz) from the latest release, unpack it, and put `nomnom` on your `PATH`.

Upgrade with `brew upgrade nomnom` or `npm update -g @pinklabshq/nomnom`.

Requirements: Apple Silicon, macOS 15 or later, and at least 24 GB of memory.

## Run

```bash
nomnom serve --model inkling-2-mini
```

On a fresh machine the first run checks `~/.cache/nomnom/models`, prefers a prebuilt `.nnq` if one is published, and otherwise downloads the 19.5 GB checkpoint and converts it once to a 14.7 GB 4-bit `.nnq`. The checkpoint is removed after a successful conversion; the first run needs about 35 GB free while both files exist.

`nomnom pull inkling-2-mini` does the download and conversion without starting the server. `nomnom list` shows what is cached.

`--model` accepts:

- `inkling-2-mini`
- an `org/repo` Hugging Face id
- an existing `.nnq` path

The cache lives in `~/.cache/nomnom/models`; `NOMNOM_HOME` moves it and `--models-dir DIR` overrides it for one invocation (`nomnom --models-dir DIR serve ...`). `HF_TOKEN` is used for gated repos. Set `NOMNOM_KEEP_CHECKPOINT=1` to keep the downloaded checkpoint after conversion.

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
| `nomnom pull <model>` | Download and convert now; prints the cached path |
| `nomnom list` | Cached models, sizes and paths |
| `nomnom bench --model <model>` | Prefill, time to first token and decode throughput |
| `nomnom ppl --model <model> <text>` | Perplexity over a text file |
| `nomnom convert <hf_dir> -o <out.nnq>` | Convert a local Hugging Face checkpoint |
| `nomnom verify <file.nnq>` | Check the file's structure and SHA-256 hashes |

Existing scripts that pass a `.nnq` path positionally keep working.

## Why it is fast

- **Fits a 24 GB Mac.** The q4 build stores the experts and large dense matrices as NVFP4: 14.71 GB on disk and about 16.2 GB with a full 32k-token context, inside Metal's 19.07 GB working set. The weights stay resident on the GPU.
- **Batched prefill.** Prompt chunks of up to 512 tokens run as one command buffer with batched GEMM and attention kernels.
- **Pipelined greedy decode.** The GPU picks the next token, so the next step is queued while the CPU detokenizes and streams the current one. Prompt-lookup speculative decoding (`NOMNOM_EXP_SPEC=1`) is opt-in and about twice as fast on copy-heavy text.
- **Continuous batching.** Up to 16 requests decode in one pass over the weights; new requests join between steps.
- **Reference-checked.** A Python reference is bit-exact with HF transformers; the engine is compared at every one of the 48 layer visits, and every Metal kernel against a scalar C reference.

## Benchmarks

Inkling-2-Mini, 4-bit, Apple M4 Pro 24 GB, macOS 27.2, 2K context, 256 greedy output tokens, real prose prompts, each engine's speculative path enabled. Higher is better.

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

1. `nn_model_open` maps the `.nnq` file and wraps it in no-copy Metal buffers; a residency set keeps every weight on the GPU.
2. A token makes 48 layer visits. Local-attention visits keep a 1024-row ring; global visits keep every position.
3. A prompt runs in chunks of up to 512 tokens, one command buffer per chunk. A decode step is one command buffer with one serial compute encoder, and routing stays on the GPU.
4. Greedy decoding keeps up to two steps in flight; a step queued past the end of generation is rolled back.

[docs/architecture.md](docs/architecture.md) covers the request path, memory and limits; [docs/kernels.md](docs/kernels.md) covers the kernels.

## Limits

- Text only. The converter skips the vision tower, and the server rejects image and audio inputs.
- Contexts up to 32,768 tokens.
- Up to 16 sequences per decode step; the server decodes 16 requests together and queues the rest.
- Apple Silicon and macOS 15 or later only.
- No speculative decoding with the model's bundled MTP drafter yet; prompt lookup is the opt-in path.
- The C API is pre-1.0 and may change.

## C API

The CLI is built on `build/libnomnom.a`, whose API is declared in [`include/nomnom/nomnom.h`](include/nomnom/nomnom.h). `nn_model_open` opens a `.nnq`, `nn_ctx_new` creates a sequence, and `nn_generate` streams tokens through a callback. Link with `-framework Metal -framework Foundation`.

## Development

From a checkout, for contributors:

```bash
make          # build/nomnom and build/libnomnom.a
make install  # optional; PREFIX=$HOME/.local keeps it local
make test     # kernel coverage gate, then every test program
make check    # test, mutation pass, then the suite under ASan and UBSan
make fmt      # clang-format (brew install clang-format)
```

The build needs Xcode Command Line Tools; they are only needed for building from source, not for the Homebrew or npm install.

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
| [docs/nnq-format.md](docs/nnq-format.md) | The `.nnq` file format |
| [docs/kernels.md](docs/kernels.md) | The Metal kernels, their numerics and ABI conventions |
| [docs/multirow.md](docs/multirow.md) | Multi-row decode: several sequences or consecutive tokens in one pass |
| [docs/testing.md](docs/testing.md) | Test tiers, tolerances, mutation testing, fixtures |
| [docs/benchmarking.md](docs/benchmarking.md) | Benchmark protocol and the comparison with other engines |

## Security

Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

## License

[Elastic License 2.0](LICENSE). You can use, copy, modify and distribute nomnom for any purpose, including commercial use. You may not provide it to third parties as a hosted or managed service that gives them access to a substantial part of its functionality. This is a source-available license, not an OSI-approved open source license.
