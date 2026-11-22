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
make test    # kernel coverage gate, then every test under tests/unit and tests/gpu
make check   # test + mutate + the suite again under ASan/UBSan (the local gate)
make debug   # -O0 -g build in build/debug
make fmt     # clang-format (brew install clang-format)
```

`make test` first checks that every Metal kernel has a row in `tests/kernels.txt` and that the named test references it. It then runs each test binary and prints `PASS`, `SKIP` (the test exited 77 because an optional input such as reference fixtures is missing) or `FAIL` followed by the test's log. It exits non-zero only on a failure.

## Layout

```
include/nomnom/   public C API
src/              libnomnom.a, the runtime only
  api/            public API implementation
  format/         .nnq reader, sha256
  gpu/            Metal device layer; kernels/ holds the .metal sources
  tok/            tokenizer and chat templates
  sample/         sampler
  util/           JSON parser
apps/nomnom/      the nomnom CLI and its HTTP server
tests/            unit/ and gpu/ tests, ref/ CPU references, fixtures/
bench/probes/     memory-bandwidth and GPU probes (make probes)
tools/            build-time generators; ref/ holds the Python reference model
docs/             design and format documentation
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Report security issues as described in [SECURITY.md](SECURITY.md). This project follows the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

[MIT](LICENSE)
