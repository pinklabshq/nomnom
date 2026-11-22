# Contributing to nomnom

nomnom is C11, Objective-C and Metal. Bug fixes, kernels, tests and docs are welcome. The engine is being rebuilt around Inkling-2-Mini (see the Status section of the [README](README.md)), so check open issues or ask before starting a large change.

## Platform

nomnom builds and runs only on Apple Silicon Macs. You need:

- macOS 15 or later
- Xcode Command Line Tools (`xcode-select --install`); full Xcode to compile kernels offline into an embedded metallib
- Python 3 with numpy for `make test`. The full reference tooling is pinned in `requirements.txt`:

  ```bash
  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
  ```

## Building and testing

```bash
make         # build/nomnom and build/libnomnom.a
make test    # kernel coverage gate and every test program
```

Every new Metal kernel needs a row in `tests/kernels.txt` and a test that compares it against a CPU reference in `tests/ref/`.

## Before you open a PR

1. `make check` passes (tests, mutation pass, ASan/UBSan run).
2. The code compiles cleanly with `-Wall -Wextra -Werror`.
3. Performance changes include before/after numbers from a recorded run: the machine, the exact command, and its output.
4. Comments explain why, not what. Follow the style of the surrounding code: plain C, few abstractions.

## Reporting bugs

Open a [bug report](https://github.com/pinklabshq/nomnom/issues/new?template=bug_report.md) with your machine model, macOS version, the command that failed, and its output.

## License

By contributing, you agree that your contributions are licensed under the MIT License that covers the project.
