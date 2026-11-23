# nomnom

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

nomnom is an inference engine for one model on one kind of machine: [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on Apple Silicon. It is written in C11, Objective-C and Metal, with no runtime dependencies beyond macOS.

Inkling-2-Mini is a 26.4B-parameter mixture-of-experts model (128 experts, 8 active per token) with a looped core: 12 of its 24 layers run three times per token, so each token makes 48 layer visits. nomnom implements that forward pass directly (`docs/inkling2.md`) instead of through a general graph framework. The goal is the fastest Inkling-2-Mini inference on a Mac, measured against llama.cpp and MLX on the same machine.

## Status

Working end to end on the real model:

- `nomnom convert`: Hugging Face checkpoint to a `.nnq` file, 4-bit (`q4`, 14.93 GB) by default
- `nomnom verify`: checks a `.nnq` file's structure and SHA-256 hashes
- `nomnom run`, `nomnom chat`: text generation from the command line
- `nomnom bench`: prefill, time-to-first-token and decode throughput
- `nomnom serve`: an OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/completions`)

Text only, contexts up to 32k tokens, one sequence at a time. Vision, the MTP drafter and batched prefill are not implemented; `docs/architecture.md` §8 lists the limits.

There are no performance numbers here yet. They will be added once `bench/results/` holds recorded runs made with the protocol in `docs/benchmarking.md`.

## Requirements

- An Apple Silicon Mac with at least 24 GB of unified memory. The q4 weights stay resident on the GPU and must fit, with the context, in Metal's recommended working set (19.07 GB on a 24 GB M4 Pro).
- macOS 15 or later. The kernels target Metal 3.2.
- Xcode Command Line Tools (`xcode-select --install`). With full Xcode installed, the build also compiles the kernels ahead of time into an embedded metallib; without it, they compile from source when a model is opened.
- About 35 GB of free disk for conversion: the 19.5 GB checkpoint and the 14.9 GB `.nnq`.
- Python 3 only for the tests and reference tools, not for the engine.

## Quick start

```bash
# 1. Download the checkpoint (pip install huggingface_hub for the hf command)
hf download thinkingmachines/Inkling-2-Mini --local-dir ~/models/inkling-2-mini

# 2. Build
make

# 3. Convert
build/nomnom convert ~/models/inkling-2-mini -o ~/models/inkling-2-mini-q4.nnq
build/nomnom verify ~/models/inkling-2-mini-q4.nnq

# 4. Generate
build/nomnom run ~/models/inkling-2-mini-q4.nnq --chat --prompt "Explain mixture-of-experts in two sentences."
build/nomnom chat ~/models/inkling-2-mini-q4.nnq --effort low
build/nomnom serve ~/models/inkling-2-mini-q4.nnq --port 8080
```

```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":256}'
```

`--chat` prints only the answer; on a terminal the model's reasoning is shown dimmed first. `--effort` sets the chat template's reasoning effort (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or a number in [0, 0.99]); the default is `high`. Each command prints its options when run without arguments.

The library behind the CLI is `build/libnomnom.a` with the C API in `include/nomnom/nomnom.h`.

## Build and test

```bash
make          # build/nomnom and build/libnomnom.a
make test     # kernel coverage gate, then every test program
make check    # test + mutation pass + ASan/UBSan run: the gate before a PR
make debug    # -O0 -g build in build/debug
make probes   # memory and GPU bandwidth probes
make fmt      # clang-format (brew install clang-format)
```

Tests that need the Python reference or the real model print `SKIP` when those are missing. To run them:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

`docs/testing.md` describes every test tier and what it proves.

## Layout

```
include/nomnom/   public C API
src/              libnomnom.a
  api/            the public API: model, context, generation loop
  format/         .nnq and safetensors readers, sha256
  model/          weights, per-sequence state, per-token graph, executor
  gpu/            Metal device layer, kernel ABI; kernels/ holds the .metal sources
  tok/            tokenizer and chat template
  sample/         sampler
  util/           JSON scanner
apps/nomnom/      the CLI: convert, verify, run, chat, bench, serve
tests/            unit/ and gpu/ tests, ref/ C references, fixtures/
tools/            build-time generators; ref/ holds the Python reference model
bench/probes/     memory and GPU bandwidth probes
docs/             specifications and design notes
```

## Documentation

| Document | Contents |
|---|---|
| [docs/inkling2.md](docs/inkling2.md) | The Inkling-2-Mini text forward pass, verified against HF transformers |
| [docs/architecture.md](docs/architecture.md) | How the engine is organized, the request path, memory, limits |
| [docs/nnq-format.md](docs/nnq-format.md) | The `.nnq` v3 file format |
| [docs/kernels.md](docs/kernels.md) | The Metal kernels, their numerics and ABI conventions |
| [docs/testing.md](docs/testing.md) | Test tiers, tolerances, mutation testing, fixtures |
| [docs/benchmarking.md](docs/benchmarking.md) | Benchmark protocol and comparison with llama.cpp and MLX |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Report security issues as described in [SECURITY.md](SECURITY.md). This project follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

[MIT](LICENSE)
