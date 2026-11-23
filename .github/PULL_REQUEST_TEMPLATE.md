## What

<!-- one or two sentences -->

## Why

<!-- link the issue, or explain the motivation -->

## Testing

- [ ] `make check` passes (test suite, mutation pass, ASan/UBSan run; skips are fine when model files are missing)
- [ ] Converter, executor or tokenizer change: the tests that exercise it ran (`t_convert`, `t_exec_tiny`, `t_exec_real`, `t_generate`, `t_tok_model`)
- [ ] Performance-relevant change: before/after numbers included below

Before/after (`nomnom bench` on the same machine, with the command, commit and power state; see `docs/benchmarking.md`):
