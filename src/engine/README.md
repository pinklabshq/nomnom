# src/engine — the rebuilt base (Phase F, strangler)

New engine, built beside `src/core/model.c` (strangler, phase_c_plan.md
§2): the old engine keeps running the pinned gate cases while this one is
constructed; when every case reproduces on this engine and the harness
rows match or beat the old ones, `model.c`'s forward/load are deleted
(F4). Reusable kernels (`mac_accel.c`, `metal_backend.m` shaders,
`bpe.c`, `gguf.c`, `st.c`, `quant.c`, `flashattn.c`, `pagedattn.c`,
`pipeline.c`) are kept and moved, not rewritten.

**Status — F0 (interface freeze).** The headers below are the frozen
design; bodies in `engine_stub.c` print a one-line refusal and return
-1. F1 fills `nnq.c`, F2 `ops.c`/`kernels.c`/`exec_cpu.c`/`arena.c`/
`kv.c`/`engine.c`, F3 `exec_gpu.m`, C1/C2 the Q4 class.

## Module map

| file | owns | filled in |
|---|---|---|
| `tensor.h` | `nn_tensor_t`, class table (bytes/weight, tile geometry, in/out divisibility) | F0 (table is real) |
| `nnq.h` | artifact reader/writer: `nnq_open` → mmap + validate; `nnq_tensor`; `nnq_verify`; packer API | F1 (`nnq.c`) |
| `ops.h` | `nn_op_t` (kind, inputs, output, tensor, fusion attrs, deps, placement), `nn_oplist_build` | F2 (`ops.c`) |
| `kernels.h` | per-(class, backend) kernel tables: gemv/gemv3/gate/gemm, rms/rope/attn/act/argmax | F2 (`kernels.c`), C1/C2 (q4) |
| `arena.h` | scratch plan + one-arena allocator | F2 (`arena.c`) |
| `kv.h` | KV cache v2: f16 default, page slabs, trim = offset decrement | F2 (`kv.c`) |
| `exec_cpu.h` | pool v2 + chunk-claim executor over the oplist | F2 (`exec_cpu.c`) |
| `exec_gpu.h` | one-CB executor (one concurrent encoder, barrier per dependency epoch, pipelined commit) | F3 (`exec_gpu.m`) |
| `engine.h` | `nn_engine_open/step/prefill/logits/argmax/close` | F2+`engine.c` |

Design invariants (details and source citations in `docs/perf/phase_c_plan.md`):
one weight artifact, one copy (.nnq v1, mmap, receipts); kernels picked
once at load — zero `getenv` in the forward; one op-list, two executors;
memory plan printed; every fast kernel tolerance-class with a fixture that
kills a plausible bug; portable subset warning-clean on Linux (stubs
refuse loudly).

## Effective-config banner (frozen format)

One block at load, exactly this shape; contradictions refuse instead of
printing:

    [nnq] engine: artifact=qwen15.nnq (NNQ1, sha256=<16 hex>)
    [nnq] arch: qwen2.5 dense layers=28 hidden=1536 heads=12 kv_heads=2 ffn=8960 vocab=151936
    [nnq] ctx: requested=2048 allowed=2048 (refuse-to-guess, no clamping)
    [nnq] classes: embed=BF16_RAW q|k|v|o=I8_G32_T4x64 w1|w3|w2=I8_G32_T4x64
    [nnq]           lm_head=I8_G32_T4x64 norm|bias=BF16_RAW kv=F16
    [nnq] kernels: I8_G32+cpu=sdot-tiles BF16_T4x64+cpu=neon-tiles (table at load)
    [nnq] executor: cpu pool=8 qos=USER_INTERACTIVE park=50us
    [nnq] memory: arena=112 MiB kv=114 MiB plan printed (peak quoted at exit)
    [nnq] residency: on (mapping+KV+arena in MTLResidencySet)
    [nnq] receipts: I8_G32 mean_rel=0.9e-2 worst_rel=3.1e-1 worst_row=1024
                    Q4A_G64 mean_rel=... worst_rel=... (from the artifact)

A GPU executor prints the same block with `executor: gpu` plus the
pipeline cache note; `NN_NO_RESIDENCY=1` / `NN_GPU_SERIAL=1` appear in
the block when set, so every published number carries its config.

## Fixture plan — which gate cases prove which module

The pinned refs are the parity bridge between the old and new engines
(`tests/perf/correctness.md`; they do NOT move for the rebuild — a flip
is a bug until proven a near-tie). `ENGINE=new` mode (F2) runs the same
cases against `.nnq` artifacts packed from the same oracle dirs.

| module under test | proves parity via |
|---|---|
| `nnq.c` reader/packer | `tests/test_nnq.c` (F1): roundtrip; corrupt header/offset/alignment refused naming the field; missing tensor refused listing ALL missing; receipt reproduces `nn_quant_profile`; pack byte-deterministic (sha256 of two packs equal) |
| tensor classes/geometry | `tests/test_engine.c` (now) + packer refusals naming dims |
| CPU executor + kernels (int8 class) | `q15_q8`, `q15_q8_kv16` (tokens exact + probes); `oracle_default` (CI-safe) |
| CPU executor (bf16 tile class) | `smol_tiled`, `smol_tiled_long` (long ctx, P=1800) |
| prefill GEMM path + logits_rows | `q15_prefill256`, `smol_prefill256` (argmax fnv over all rows — the gate asks for all rows, the harness for the last only) |
| chunked/flash prefill parity | `{oracle,smol,q15}_xprefill*` self-checks (batch vs chunked vs stepwise) |
| KV v2 (f16 slabs, trim) | `q15_q8_kv16`, `smol_tiled_long` + a trim-rewind unit fixture (F2) |
| GPU executor (F3) | the same cases under `NN_BACKEND=metal`: fnv exact at depth 32/64, probes within thresholds |
| Q4 class (C1/C2) | OWN pinned cases captured once: `q15_q4`, `smol_q4`, `q15_q4_long` — a new format never re-pins existing refs |
| op-list builder | MoE oracle case `oracle_default` (router + expert ops with runtime indices) |

Every new kernel lands with a fixture that kills a plausible bug
(AGENTS.md §8.2): odd tails, non-conforming dims refused, fused ≡
separate bit-identity where the contract demands it, worker-count
invariance.

## Mechanism sources (ported, not pasted)

Citations live at the top of each ported kernel; the survey table with
file:line references is `docs/perf/phase_c_plan.md` §2b (MLX b636898,
mlx-lm 4343e96, llama.cpp 8f83678 — llama.cpp HEAD moved to 163a407 at
F0 clone time; cited lines re-located: `FC_MUL_MM` constants now
`ggml-metal-device.cpp:794`, `ggml_metal_op_encode` now
`ggml-metal-ops.cpp:522`).
