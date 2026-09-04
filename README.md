# nomnom

LLM inference engine for Apple Silicon, written in C.

nomnom runs dense transformer checkpoints (Qwen2 / Llama style) on the M-series CPU (NEON, int8 weight tiles) and GPU (Metal), stores models in its own packed `.nnq` artifact format, and ships a benchmark harness that measures it against llama.cpp and MLX on the same machine.

Build with `make`. Run the gate suite with `make test`.
