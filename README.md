# nomnom

[![ci](https://github.com/pinklabshq/nomnom/actions/workflows/ci.yml/badge.svg)](https://github.com/pinklabshq/nomnom/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

LLM inference engine for Apple Silicon, written in C.

nomnom runs dense decoder-only transformer checkpoints on the M-series CPU (NEON, int8 weight tiles) and GPU (Metal). It supports the Llama, Qwen, Mistral, Gemma, and Phi-3 families, stores models in its own packed `.nnq` artifact format, and ships a benchmark harness that measures the engine against llama.cpp and MLX on the same machine.

Build with `make`. Run the gate suite with `make test`.

## Requirements

- Apple Silicon Mac, macOS 13+. Development and the numbers below are on an
  M4 Pro. M1 and M2 currently have a prefill bug: prompts longer than 32
  tokens produce incorrect output (issue #60). Decode is not affected.
- Xcode Command Line Tools — `xcode-select --install` (clang + Metal)
- Python 3 only for the reference-generation tools (`pip install tokenizers transformers`)

Linux/Windows are not supported: the engine depends on Metal and NEON.

## Getting a model

nomnom packs Hugging Face (bf16) or MLX checkpoints into its own `.nnq` format:

```bash
# example, using an ungated checkpoint
huggingface-cli download Qwen/Qwen2.5-1.5B --local-dir models/qwen15
build/nomnom pack models/qwen15 --bits 4 -o model.nnq
```

Supported architectures: Llama, Mistral, Qwen2, Qwen3, Gemma 2, Gemma 3, and
Phi-3. All are dense decoders; MoE models are out of scope. The test suite is
validated against Qwen2.5 checkpoints. The other families go through the same
architecture layer but have had less testing.

Tests that compare against real checkpoints look for them in `models/` (or set
`NOMNUM_HF_DIR` and `NOMNUM_MLX_DIR`); they SKIP when absent.

## Measured performance (M4 Pro 24 GB, Qwen2.5-1.5B Q4)

```
decode            198 tok/s   (MLX 4-bit 207.6, llama.cpp Metal Q4_0 184.5)
decode @ d1800    175 tok/s
prefill pp512    1958 tok/s   (llama.cpp 2369.8, MLX 2265.3)
prefill pp1800   1829 tok/s   (MLX 2339.0)
TTFT              260 ms
RSS                31 MB
GPU idle          6-7 µs/token
dispatches/token  171
```

## Quick start

```bash
make
make test                          # 16 fixture tests
make ubench                        # per-kernel micro-benchmarks
build/nomnom pack ~/models/qwen15 --bits 4 -o model.nnq
build/nomnom run model.nnq --prompt "Hello" -n 64
build/nomnom chat model.nnq
build/nomnom bench model.nnq --json
build/nomnom serve model.nnq --port 8080   # OpenAI-compatible HTTP
build/nomnom bench model.nnq --json --timeline  # per-kernel GPU µs
```

The performance log is in `tools/tps/perf_log.md`.

> **Serving tip:** `serve` listens on `127.0.0.1` by default and has no
> authentication. Only pass `--host 0.0.0.0` on a network you trust — anyone
> who can reach the port can run generations on your machine.

## Contributing

Bug reports, kernel work, and docs are all welcome — see [CONTRIBUTING.md](CONTRIBUTING.md). Security issues: [SECURITY.md](SECURITY.md). This project follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

[MIT](LICENSE)
