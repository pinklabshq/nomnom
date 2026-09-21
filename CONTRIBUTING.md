# Contributing to nomnom

Thanks for your interest! nomnom is a compact codebase — C11 + Objective-C + Metal — and contributions of all sizes are welcome: bug fixes, kernel optimizations, docs, tests.

## Platform

nomnom targets **Apple Silicon Macs only** (NEON + Metal). Development requires:

- macOS 13+ on an M-series machine
- Xcode Command Line Tools (`xcode-select --install`)
- Python 3 (for reference-generation tools; `pip install tokenizers transformers` for those scripts)

## Building and testing

```bash
make            # build/nomnom + build/libnomnom.a
make test       # fixture tests (model-dependent tests SKIP when no checkpoint is present)
make ubench     # per-kernel micro-benchmarks
```

Some tests compare against real Qwen2.5-1.5B checkpoints. Point them at local copies when you have them:

```bash
export NOMNUM_HF_DIR=/path/to/qwen2.5-1.5b          # HF/MLX source checkpoint
export NOMNUM_MLX_DIR=/path/to/qwen2.5-1.5b-4bit    # MLX 4-bit export
```

## Before you open a PR

1. `make test` passes (skips are fine; failures are not).
2. Code compiles with `-Wall -Wextra -Werror` — keep it that way.
3. Performance-relevant changes: include before/after numbers from `make ubench` or `build/nomnom bench` on your machine.
4. Keep the style of the surrounding code (the codebase favors plain C, few abstractions, comments that explain *why*).

## Reporting bugs

Open a [bug report](https://github.com/pinklabshq/nomnom/issues/new?template=bug_report.md) with your machine model, macOS version, and the command that failed plus its output.

## License

By contributing, you agree that your contributions are licensed under the MIT License that covers the project.
