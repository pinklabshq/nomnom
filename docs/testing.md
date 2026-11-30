# Testing

nomnom's tests answer one question at several scales: does the engine compute what the HF reference computes? A kernel is checked against a scalar C reference, the whole executor against a Python reference model, and the Python reference against HF transformers itself. This document describes each tier, what it proves, and how to run it.

## 1. Commands

```bash
make test     # kernel coverage gate, then every test binary
make mutate   # every test in tests/mutate.txt must FAIL when run with --mutate
make asan     # the test suite again under AddressSanitizer + UBSan (build/asan)
make check    # test, then mutate, then asan: the gate before a PR
```

`make test` builds `build/nomnom` and every program under `tests/unit/` and `tests/gpu/`, runs `tests/check_kernels.sh`, then runs each binary through `tests/run.sh` from the repository root. Each test prints `PASS`, `SKIP` or `FAIL`; a failing test's log is printed in full. The run exits non-zero only if a test failed. Logs stay next to the binaries as `build/tests/<name>.log`.

You can run one test directly from the repository root (fixture paths are relative to it):

```bash
build/tests/t_moe              # one kernel test
build/tests/t_moe --mutate     # must fail
build/tests/t_gemv_q --bench   # GPU tests: also time the kernel
```

### 1.1 SKIP

A test that exits with status 77 is skipped, the automake convention. Tests skip when an optional input is missing, never to hide a failure:

| Test | Needs |
|---|---|
| `t_convert`, `t_exec_tiny`, `t_ctx_save` | `.venv/bin/python` with `requirements.txt` installed, and `tools/ref` |
| `t_generate` | the `.venv`, and the real tokenizer files in `$NOMNOM_INKLING_DIR` (default `~/models/inkling-2-mini`) |
| `t_tok_model` | the same |
| `t_sample` | `python3` with numpy, to generate `build/fixtures/sample` when it does not exist |
| `t_exec_real` | the q4 model at `$NOMNOM_INKLING_Q4` (default `~/models/inkling-2-mini-q4.nnq`) and its fixtures at `$NOMNOM_Q4_FIXTURES` (default `~/models/fixtures/q4_chat19`) |

Set up the `.venv` with:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

`requirements.txt` pins numpy, safetensors, tokenizers, torch and transformers 5.24.0. `t_sample` is the exception: it generates its fixtures with the system `python3` and needs only numpy.

A clean checkout without the `.venv` or `~/models` runs every kernel test and every unit test that needs no model; the executor and model tests skip. That is what CI runs (`.github/workflows/ci.yml`, manual dispatch only).

## 2. Tiers

### 2.1 Unit tests (`tests/unit/`)

Plain C, no GPU.

| Test | Proves |
|---|---|
| `t_nnq` | The `.nnq` reader opens a hand-built file, exposes its tensors and expert blocks, and refuses each malformed layout (`docs/nnq-format.md` §7). |
| `t_safetensors` | The safetensors reader accepts a well-formed file and refuses malformed ones without reading outside the map. |
| `t_hf` | The checkpoint-directory reader opens a single file and an indexed shard set, exposes tensors and shard maps, computes the identity over config.json and every shard header, and refuses malformed configs and layouts (bad index, missing shard or tensor, overlap, traversal, duplicates). |
| `t_quant_nvfp4` | The q4 encoders against slow nearest-value searches: e4m3 and e2m1 over every bf16 input and both sides of every rounding boundary, NVFP4 4-over-6 blocks, MXFP8 blocks, u2h blocks and bit layout, whole matrices. |
| `t_convert` | `nomnom convert` on the tiny checkpoint: native output is byte-identical to the source where it should be; q4 output is within the encoders' error bounds; failures leave no partial file; sharded and single-file checkpoints give the same bytes; the tokenizer region is the blob `nn_tok_build` makes from the same directory. |
| `t_sample` | The CPU sampler reproduces `tests/ref/ref_sample.py` id for id, plus determinism, penalties and edge cases. |
| `t_tok` | Pre-tokenizer splits, BPE order, special tokens, the streaming detokenizer, malformed blobs, the blob built from `tests/fixtures/tok`, and chat rendering against `tests/fixtures/chat`. |
| `t_tok_model` | The tokenizer `nn_tok_build` builds from the real model files: the `docs/inkling2.md` §7 chat example encodes to its 19 ids, and a large corpus encodes, pre-tokenizes and round-trips exactly as HF `tokenizers` does. |
| `t_exp` | The `NOMNOM_EXP_*` knob parser reads typed values in table order and refuses unknown names, malformed and out-of-range values, repeats and a description that does not fit. |
| `t_kl` | The arithmetic behind `nomnom ppl --kl`: log-sum-exp and the top-K KL bound with its tail term against numpy values, top-K selection with ties against brute force, an exact zero for a row against itself, and the quantile rule. |
| `t_http` | The server's request framing, size caps, deadlines and JSON parsing (including `stream_options.include_usage` and an empty `tools` list), and the stream's usage event, over a socketpair, without a model. |
| `t_spec_plan` | Greedy and sampled speculative verify token accounting: rejection emits the target model's correction or bonus token, full acceptance emits every draft plus the bonus, done ends an accepted sampled run, and sampled rows are requested in order without crossing the first mismatch. |
| `t_chat_start` | `nomnom chat`'s choice of what a turn's prompt starts from: whichever of the live context and the snapshot holds the longer prefix of the prompt (the live one on a tie), else a reset; empty histories, whole-prompt prefixes and divergent middles included. |

### 2.2 Kernel tests (`tests/gpu/t_*.m` against `tests/ref/`)

Each Metal kernel has a test that runs it on random inputs and compares against a scalar C reference in `tests/ref/` (`ref_kernels.c`, `ref_attn.c`, `ref_quant.c`, `ref_msgq.c`, `ref_embed.c`, `ref_prefill.c`). The references accumulate in f64 and round to bf16 exactly where `docs/inkling2.md` §6 rounds.

Inputs are built to exercise the edges: real model dimensions and small odd ones, activations rounded to bf16 as at a real rounding point, heads that clip next to heads that do not, NVFP4 scales spread over 8 binades so weights land at the checkpoint's magnitudes, positions on both sides of the window and the relative-bias cutoff, sentinel values around every output to catch out-of-bounds writes, and NaN-poisoned cache rows that nothing may read.

**Tolerances are in bf16 steps, not arbitrary epsilons.** The kernel and the reference compute the same rounded quantities; they differ only in f32 versus f64 accumulation order, which can move a rounding by one step. The checks in `tests/gpu/gpu_test.h`:

- `gt_check_bf16`: every output must be bf16-representable, within 1 bf16 step of the reference, and at most a given fraction may differ at all.
- `gt_check_dot`: for a dot product with an epilogue, the output must equal the epilogue (factor, rounding, softcap) of some value within `tol * sum|w x|` of the exact dot product. `sum|w x|` is the scale of f32 accumulation error, so the bound is tight for every row whatever its cancellation. Rounding flips are counted and reported.
- `gt_check`: a relative bound, for f32 outputs.

Where the math allows it, checks are bit for bit: `embed_gather` against its reference, the fused `attn_res` norm mode against `attn_res` followed by `rmsnorm_w`, the `moe_w2_acc` conv epilogue against the unfused kernels, and the conv states that `gemv_seg` and `attn_fused` leave behind.

`t_rows` covers the multi-row decode kernels (`docs/multirow.md`) with rows in runs over several contexts, each with its own buffers: the matmuls against the references with the GEMM tolerance, the conv epilogues over each run, the grouping against lists computed in C, and `kv_rows`, `attn_rows` and `kv_commit_rows` bit for bit against `attn_fused` run on each row in order (outputs, caches, conv states) as well as against the attention references. `t_argmax` checks `argmax_rows` against `nn_ref_argmax` row by row, with ties and rows whose winners sit at different indices; its mutant reads the rows at the wrong stride. `t_msg_gate_q` and `t_prefill_misc` check the row variant of the quantized message gates and the fused norm of `attn_res_T` against the one-row kernels, bit for bit. `t_unembed_proxy` checks the u2h proxy GEMV against a scalar decoder, top-K against a CPU sort at real vocabulary size, rerank logits bit for bit against `gemv_nvfp4` (including the real hidden size), the exact-state snapshot, and the lowest-id tie rule.

### 2.3 Mutation (`--mutate`, `make mutate`)

A passing test proves little unless it can fail. Every kernel except `argmax` has a function constant that plants a specific bug (`docs/kernels.md` §1.2): the NVFP4 nibble order swapped, the window one key too wide, the sink dropped from the softmax denominator, gate and up swapped. With `--mutate`, a test builds the mutated pipeline and runs the same checks. `make mutate` runs every test in `tests/mutate.txt` that way and fails if any of them **passes**: that would mean its checks cannot see the bug.

### 2.4 Coverage gate (`tests/kernels.txt`, `tests/check_kernels.sh`)

`make test` starts with `tests/check_kernels.sh`. It collects every `kernel void NAME` in `src/gpu/kernels/*.metal`, plus every entry point the compiled library exposes (printed by `t_kernel_list`, so macro-generated kernels count too). Each must have a row in `tests/kernels.txt`:

```
kernel | reference (tests/ref) | test file (under tests/)
```

and the named test file must exist and mention the kernel by name. A kernel without a test fails the build.

### 2.5 Executor parity on the tiny model (`t_exec_tiny`)

This test runs the whole engine, through the public API, against the Python reference on a tiny random checkpoint with the real layer pattern and loop schedule (`tools/ref/make_tiny.py`: 24 layers, 48 visits, window 8, NVFP4 and MXFP8 experts in the original layout, log scaling forced on from position 1).

For each of `native` and `q4` it converts the checkpoint with this build's `nomnom convert`, teacher-forces 32 seeded token ids with tracing on, and compares at every position: the experts each of the 48 visits selected, the hidden state `h` after each visit, and the logits. Multi-row steps (`nn_exec_step_rows`) on the q4 files are held to the same noise bounds against the decode steps' logits: R = 2..16 independent contexts at mixed positions over three steps, consecutive tokens of one context followed by a decode step from the state they leave, and runs of several contexts in one step, plus the rejected calls; the native file must be refused. `nn_step_batch` is checked against each sequence generating alone: 24 greedy streams with prompts of 1 to 12 tokens, admitted at different steps into a pool of 16 contexts and retired after 4 to 16 tokens, so steps run 1 to 16 contexts at mixed positions and contexts are reused. Alone, each stream's decode steps with the argmax must equal greedy `nn_generate`; batched, its logits must stay within the same noise bounds, the GPU picks must equal the argmax of the logits, and wherever the alone run's top-1 is decided the batched token must be the same. The rejected calls (bad counts, NULL or repeated contexts, another model's context, out-of-range ids, a full context) must leave every position unchanged. The native file also checks the API paths (prefill with all rows versus decode steps bit for bit, a second live context, reset, stats, rejected ids and overflow, `nn_step_batch` of one context bit for bit with a decode step and refused for two, and a reset after a command buffer failed mid-kernel, emulated by `nn_exec_ctx_fault` leaving the router's and argmax's handoff counters past every grid: decode must match the fixture and greedy picks a clean context's), one-buffer-per-region weight wrapping, and a context shorter than the window.

**Why not bit-exact.** The engine keeps every bf16 rounding point of the reference, and with `--exact-dequant` fixtures its dequantization too, so most visits come out bit-identical. What is left is f32 summation order and Metal's transcendentals versus libm: now and then a bf16 rounding lands one step the other way. The 48-visit stack amplifies such a flip. AttnRes mixes it into every element of later layers, the KV and conv states carry it to later positions, and a router whose 8th and 9th expert scores are nearly tied then picks a different expert, which changes that visit's output entirely. On the tiny model a single flip grows to several bf16 steps of the logits. A fixed bound in bf16 steps would measure this chaos, not correctness.

**Noise-relative bounds.** `tests/ref/gen_exec_noise.py` reruns the reference with every projection's f32 reduction split into four interleaved slices summed separately, as a GPU kernel splits it, keeping every rounding point. For q4 it also multiplies each NVFP4 factor into the finished dot product, as the engine's kernels do. That run is an independent correct implementation; its distance from the fixture is how far a correct implementation lands. The engine must stay within `NOISE_X = 2` times that distance, on the mean and worst bf16-step error of `h` and of the logits and on the number of routing mismatches (plus 4). It must also agree on the top-1 token at every position where the fixture's lead over the runner-up exceeds twice the largest logit change the noise run shows, and at position 0 it must route identically.

**Clean first divergence.** Before the chaos starts, the error must be small. At the first visit where the engine departs from the fixture at some position, when no earlier position departed at that visit or before, every input to that visit is bit-identical, so `h` may differ by at most `FIRST_STEPS = 2` bf16 steps. This catches a real bug that the noise-relative bounds would let through on a lucky seed.

`t_spec` runs greedy and sampled speculative decoding on tiny checkpoints with a 1024-row local window. On the q4 checkpoint, greedy prompts must give identical token ids and final positions with the knob off and on, including seeded drafts at `SPEC_W` 2, 3 and 4 at short positions, a repeated greedy continuation with accepted drafts at widths 2, 3 and 4, and a width-4 generation across the ring wrap; sampled speculative generation must run verify steps and emit valid ids, without requiring exact equality because multi-row logits can differ in f32 summation order. A zero-unembedding checkpoint makes acceptance and rejection deterministic: full acceptance, one accepted draft of three, `max_tokens` before the bonus or inside that partial run, a callback stop inside a verify run, and a high `SPEC_MIN` suppressing every draft. Its exactly zero logits also make sampled speculative output token-identical to plain sampling at temp 1.0, with top-k/top-p/min-p, and with repetition/frequency/presence penalties over three seeds each, and make a mixed batch of two greedy and two sampled streams match each stream generating alone. The native checkpoint asserts that speculation stays off and plain decode steps run. The test compares consecutive multi-row logits and picks against token-by-token decode at positions before and across the ring wrap. At width 8 it reports logit-bit and any token divergence instead of treating exact equality as guaranteed.

**Reference-side mutants.** The noise script also writes four mutant runs, each the noise run with one deliberate model bug: `alpha0` (no log scaling), `msg_p1p2` (loop messages read the wrong pass blocks), `window_plus1` (local attention one key too wide), `query_offset0` (the AttnRes query index off by one). Each mutant must fail at least one of the checks the engine passes. That shows the checks can see each class of bug on this checkpoint, the same idea as `--mutate` one level up.

Fixtures are cached under `build/fixtures/exec_tiny/<hash>`, keyed by a hash of `tools/ref/*.py` and `tests/ref/gen_exec_noise.py`; editing either regenerates them. The q4 fixtures are also keyed by the converted file's hash, so a converter change regenerates them.

### 2.6 Real model (`t_exec_real`)

Runs the real q4 model on the 19-token chat prompt of `docs/inkling2.md` §7 and compares against reference logits computed by `tools/ref` on the same q4 file. It teacher-forces the prompt both as one prefill with every row's logits and as single decode steps, and requires the fixture's top-1 token at every position and a logit error of at most `MAX_ABS`. Multi-row steps run the prompt as consecutive rows and as rows of three contexts, and 8 consecutive rows across the 1024 keys after which global visits take the split path, against decode steps from the same state. The header of `tests/gpu/t_exec_real.m` lists its exact checks.

To create its fixtures (the reference runs on the CPU, with the engine's dequantization):

```bash
.venv/bin/python tools/ref/dump_fixtures.py ~/models/inkling-2-mini-q4.nnq ~/models/fixtures/q4_chat19 \
    --exact-dequant \
    --ids 200002,200004,34182,279,154554,150628,25,220,15,13,24,200010,200000,200004,32269,11,150770,0,200010
```

`meta.txt` in the fixture directory records the settings, including `exact_dequant 1`.

### 2.7 Tokenizer and generation

`t_tok_model` (section 2.1) checks tokenizer parity with HF on a deterministic corpus that `tests/ref/gen_tok_ref.py` builds. `t_generate` runs the public generation API on the tiny model converted with the real tokenizer: greedy `nn_generate` equals prefill plus argmax decode steps, `max_tokens`, callback stop, stop strings (including one split across tokens), the context end, sampling determinism, and that no callback text ends inside a UTF-8 sequence. `nn_ctx_tokens` reports the prompt after prefill and the prompt plus every token run after greedy and sampled generation, and a reset context has none. It also runs `nomnom ppl` on a digit text the tiny vocabulary covers and requires the perplexity and top-1 accuracy of the same windows scored through the public API. `nn_ctx_copy`: the copy holds the source's logits, generation continues from them without a prompt as a fresh prefill of the same tokens does, a prompt prefilled in one context and continued in a copy gives the whole prompt's logits bit for bit and the same greedy tokens, the copy carries the token history, and the source is unchanged. Last it starts `nomnom serve` on the tiny model and sends a prompt B, then A, a prefix of B, then B again: the second B must reuse A's cached context (`cached_tokens` equal to A's prompt tokens) and answer with the same text as the first. A must instead hit the disk cache at its longest 512-token boundary, and a prompt exactly 512 tokens long must start generation without prefill. After the server exits cleanly, a fresh server process must hit the same disk snapshot. While every other context is busy, a corrupt longer disk snapshot probed in an in-memory hit's own context must still leave the memory hit usable (`cached_tokens` equal to its length) and the answer unchanged. A stream with `stream_options.include_usage` must end with the usage chunk before `[DONE]`.

`t_ctx_save` checks persistent context snapshots on the tiny checkpoint, built with the reference default window 8: version 2 snapshots hold only the active KV rows (`[0, min(pos, rows))` per head and half, concatenated in visit, half and head order), so the file size is checked as header + ids + compact KV + conv + logits. Contexts below the window, across the wrapped ring and empty round-trip position, ids, state and logits bit for bit, as does a run with `NOMNOM_EXP_KV_FP8=1`; greedy continuations match, and `nn_ctx_copy` into a context with stale rows beyond `pos` continues bit-identically. `nn_ctx_snapshot` plus `nn_snap_write` on a second pthread writes the same bytes as `nn_ctx_save`. A snapshot or a copy taken after proxy generation materializes the lazy logits first; malformed versions, compact sizes, headers, ids, lengths and context widths are rejected, and version and size rejections leave the target's position and logits unchanged.

### 2.8 Server

`t_http` tests request framing, parsing and the usage chunk without a model. `t_generate` runs `nomnom serve` end to end for the prompt cache and the usage chunk (section 2.7). Concurrency, streaming of reasoning and shutdown are still checked by hand with `curl` after changing `apps/nomnom/serve.c`.

## 3. Fixtures

| Fixture | Location | How to regenerate |
|---|---|---|
| Sampler | `build/fixtures/sample` | Delete the directory; `t_sample` regenerates it with `tests/ref/ref_sample.py`, which needs `python3` with numpy (without it, `t_sample` skips). |
| Tiny executor | `build/fixtures/exec_tiny/<hash>` | Automatic when `tools/ref/*.py` or `tests/ref/gen_exec_noise.py` change; delete the directory to force it. |
| Tokenizer corpus | `build/fixtures/tok` | Automatic when `tests/ref/gen_tok_ref.py`, `tokenizer.json` or the `tokenizers` version changes. |
| Tokenizer directory | `tests/fixtures/tok` (committed) | `python3 tests/ref/gen_tok_fixture.py tests/fixtures/tok`, then commit the output. |
| Chat template | `tests/fixtures/chat` (committed) | `.venv/bin/python tests/ref/gen_chat_ref.py [model_dir]`, then commit the output. |
| Real model | `~/models/fixtures/q4_chat19` | `tools/ref/dump_fixtures.py`, section 2.6. |

Fixtures live under `build/fixtures` for every build directory, so `make asan` reuses those `make test` generated.

## 4. The Python reference (`tools/ref/`)

| File | Purpose |
|---|---|
| `inkling_ref.py` | Token-by-token implementation of `docs/inkling2.md`, reading either an HF checkpoint (lazily, only the experts each visit selects) or a `.nnq`. Modes: float32 with HF's bf16 rounding points (default), float64 exact math, and `--exact-dequant` (the engine's weight numerics, `docs/inkling2.md` §5.2). |
| `selfcheck.py` | Checks `inkling_ref.py` against HF transformers' `Inkling2Loop` on a checkpoint: logits, `h` after every visit and router selections. In bf16 mode it is bit-exact against HF bf16 decode on CPU, with a `1e-2` limit only to absorb a BLAS change; in fp32 mode the limit is `1e-4`. This is what anchors every other tier to transformers 5.24.0. |
| `make_tiny.py` | Writes the deterministic tiny checkpoint in the original layout. |
| `dump_fixtures.py` | Writes golden fixtures (ids, logits, router ids and weights, `h` per visit) as raw little-endian arrays with a `meta.txt` that records the settings (dtype, rounding modes, `exact_dequant`). |
| `nnq.py` | Independent `.nnq` reader; `NnqCheckpoint` feeds a `.nnq` to the reference. |
| `nnq_check.py` | Converts a checkpoint with `build/nomnom` in both modes and checks that the reference reads back identical tensors and identical logits from the native file. |

Run the self-check on the tiny model:

```bash
.venv/bin/python tools/ref/make_tiny.py --out build/tiny
.venv/bin/python tools/ref/selfcheck.py build/tiny
.venv/bin/python tools/ref/nnq_check.py build/tiny
```

## 5. Hardware probes

`make probes` builds and runs `bench/probes/membw.c` (CPU memory read bandwidth across thread counts), `bench/probes/gpuprobe.m` (GPU read bandwidth, dispatch floor, command-buffer round trip) and `bench/probes/mmaprobe.m` (simdgroup-matrix throughput and a tiled GEMM with and without NVFP4 decode). `bench/probes/cacheprobe.m` sweeps GPU read bandwidth and load latency over working sets from 16 KB to 512 MB (the cache knees), and `bench/probes/gatherprobe.m` compares scattered expert-sized chunks with sequential reads, times dispatches of 0.25 to 64 MB and tests chunk alignment, on 12 GB of buffers. `bench/probes/aluprobe.m` times candidate weight decoders (NVFP4, uniform 3- and 2-bit, tables, a trellis code, a vector codebook) in a GEMV shape, from DRAM and from cache, after checking each against a CPU decoder (`--check`). `bench/probes/slcprobe.m` measures how a CPU read of a buffer changes the GPU's next read of it, whether GPU progress writes reach a spinning CPU, and GPU bandwidth under CPU memory traffic; `bench/probes/dispatchprobe.m` times chains of dependent dispatches in Metal 3 and Metal 4 encoders and tests whether a stream overlaps a latency-bound kernel. `docs/apple-silicon.md` §10 records their results. They measure the machine, not nomnom; `docs/benchmarking.md` uses the GPU bandwidth for the decode ceiling and the matrix rate for the prefill ceiling.
