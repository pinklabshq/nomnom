# Contributing to nomnom

nomnom is C11, Objective-C and Metal. Bug fixes, kernels, tests and docs are welcome. For a large change, open an issue first so we can agree on the approach.

Read `docs/architecture.md` before changing the engine, and `docs/inkling2.md` before changing anything that computes model math.

## Setup

nomnom builds and runs only on Apple Silicon Macs with macOS 15 or later. You need:

- Xcode Command Line Tools (`xcode-select --install`); full Xcode to compile the kernels ahead of time into an embedded metallib
- `python3` with its standard library, which the build uses to generate the kernel source and embed the metallib
- Python 3 with numpy for `make test`, and the pinned reference tooling for the tests that use it:

  ```bash
  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
  ```

- For the real-model tests, the checkpoint in `~/models/inkling-2-mini` and a q4 `.nnq` at `~/models/inkling-2-mini-q4.nnq` (`docs/testing.md` §1.1)

## The gate

```bash
make check
```

runs the test suite, the mutation pass and the suite again under ASan and UBSan. It must pass before you open a PR. Skipped tests are fine when you lack the model files, but if your change touches the converter, the executor or the tokenizer, run the tests that exercise them (`t_convert`, `t_exec_tiny`, `t_exec_real`, `t_generate`, `t_tok_model`) and say so in the PR.

The code must compile without warnings under `-Wall -Wextra -Werror -Wshadow -Wstrict-prototypes -Wmissing-prototypes`. Run `make fmt` before committing.

## Kernels

A Metal kernel is not done until all of these exist (`docs/kernels.md` §3):

1. **A contract in `src/gpu/abi.h`**: argument struct with an `NN_ABI_SIZE` assert, named buffer indices, the grid, the limits, and the rounding points with their `docs/inkling2.md` citations. Function constants go in the index range of the kernel's block, including a `*_MUTATE` constant that plants a realistic bug.
2. **A scalar reference in `tests/ref/`** that accumulates in f64 and rounds to bf16 exactly where the spec does.
3. **A test in `tests/gpu/`** that compares the kernel with the reference at real and edge dimensions, with tolerances in bf16 steps (`docs/testing.md` §2.2), and fails under `--mutate`.
4. **A row in `tests/kernels.txt`** naming the kernel, its reference and its test, and the test's name in `tests/mutate.txt`. `make test` refuses a kernel without a row.

Kernel sources are concatenated into one translation unit: no file-scope `#define`s, unique helper names, and function-constant indices that no other kernel uses.

A change to the numerics of the whole model (rounding points, summation order, dequantization) must keep `t_exec_tiny` passing. If it changes what the engine computes on purpose, document the deviation in `docs/inkling2.md` the way §5.2 documents the NVFP4 factor.

## Performance changes

Include before and after numbers from `nomnom bench` on the same machine, with the exact command, the commit, and the power state, following `docs/benchmarking.md`. A speedup that changes outputs must still pass the parity tests.

## Style

- Plain C, few abstractions. Follow the style of the surrounding code.
- Comments explain why, not what: a constraint, a citation into `docs/inkling2.md`, a reason a simpler version would be wrong. Do not narrate the code.
- No references to plans, task lists or tickets in code, comments or commit messages. A commit message says what changed and why.
- Keep the docs true. If you change behavior that a document in `docs/` or the README describes, update the document in the same PR.

## Releasing

Maintainers cut releases from `main`:

1. Commit the version bump: set `NOMNOM_VERSION` in `include/nomnom/nomnom.h` to the release version (for example `0.2.0`, no `-dev` suffix).
2. Run `scripts/release.sh --dry-run 0.2.0`. It checks that `main` is clean and identical to `origin/main`, that the tag is new and that the header version matches, runs `make check`, and prints the release notes. The notes are the README's Benchmarks section plus the commit subjects since the previous tag.
3. Run `scripts/release.sh 0.2.0` to create and push the annotated tag `v0.2.0` and publish the GitHub release.

## Reporting bugs

Open a [bug report](https://github.com/pinklabshq/nomnom/issues/new?template=bug_report.md) with your machine model, memory size, macOS version, the command that failed and its output. For a wrong-output bug, include the `.nnq` header's `quant` value and whether `nomnom verify` passes.

## License

By contributing, you agree that your contributions are licensed under the PolyForm Noncommercial License 1.0.0 that covers the project. The project is source-available, not an OSI-approved open source project; do not contribute code you cannot license on those terms.
