# nomnom

LLM inference engine for Apple Silicon, written in C.

nomnom runs dense transformer checkpoints (Qwen2 / Llama style) on the M-series CPU (NEON, int8 weight tiles) and GPU (Metal), stores models in its own packed `.nnq` artifact format, and ships a benchmark harness that measures it against llama.cpp and MLX on the same machine.

Build with `make`. Run the gate suite with `make test`.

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
