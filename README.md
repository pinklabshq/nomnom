# nomnom

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

nomnom is an LLM inference engine for Apple Silicon Macs, written in C11, Objective-C and Metal. It targets one model, Inkling-2-Mini (`thinkingmachines/Inkling-2-Mini`): a 26.4B-parameter mixture-of-experts model with 128 experts (8 active per token) and NVFP4/MXFP8 expert weights, about 20 GB on disk. The first version is text-only with a 32k context and streams experts from SSD, so the model runs on a 24 GB Mac. The goal is the fastest Inkling-2-Mini inference on Apple Silicon, measured against MLX and llama.cpp on the same machine.

## Status

The engine is being rebuilt and does not run a model end to end yet. Opening a model returns `NN_E_UNSUPPORTED`.

What exists today:

- Metal device layer: device and queue setup, pipeline creation with function constants, residency set
- RMSNorm and argmax kernels, each tested against a CPU reference
- Reader for the `.nnq` artifact format
- Byte-level BPE tokenizer and chat template rendering
- Sampler (temperature, top-k, top-p, min-p, repetition penalties)
- HTTP server scaffold

Inkling-2-Mini support is in progress. No performance numbers will be published until they come from a recorded, reproducible run.

## Requirements

- Apple Silicon Mac
- macOS 15 or later (the GPU layer uses `MTLResidencySet`)
- Xcode Command Line Tools: `xcode-select --install`
- Full Xcode, if you want the kernels compiled offline into an embedded metallib. With only the Command Line Tools, the `metal` compiler is missing and kernels compile from source at runtime.
- Python 3 for the reference tooling only. `make` uses the standard library; `make test` needs numpy. For the rest:

  ```bash
  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
  ```

## Build and test

```bash
make         # build/nomnom and build/libnomnom.a
make test    # kernel coverage gate, then every tests/t_*.c and tests/t_*.m
```

`make test` first checks that every Metal kernel has a row in `tests/kernels.txt`. It then runs each test binary and prints `PASS <name>` or `FAIL <name>`, followed by the failing test's log. A test fails if any of its checks fail. The run ends with a count and exits non-zero if anything failed. No test needs a model checkpoint yet, so there is no SKIP state.

## Layout

```
include/nomnom/   public C API
src/api/          API implementation
src/cli/          nomnom command-line tool
src/gpu/          Metal device layer; kernels/ holds the .metal sources
src/nnq/          .nnq artifact reader
src/tok/          tokenizer and chat templates
src/sample/       sampler
src/ref/          CPU reference implementations used by the tests
src/server/       HTTP server
src/util/         JSON parser
tests/            test programs and fixtures
tools/            build-time code generators, reference generators, hardware probes
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Report security issues as described in [SECURITY.md](SECURITY.md). This project follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

[MIT](LICENSE)
