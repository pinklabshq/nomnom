# Perf correctness gate (Phase 0) — what it pins and why

**Rule: nothing perf-related ships unless `make perfgate` (== `sh
tests/perf/correctness.sh check`) is green. A speedup that fails this gate
is not a speedup — revert it.**

## What is pinned

One committed reference per **case** = (model × engine path × workload),
captured at `ff07b8a` + gate harness (2026-08-29, M4 Pro), BEFORE any
optimization of this perf program:

| case | model | path (env) | workload |
|---|---|---|---|
| oracle_default | synthetic m5 fixture | default (cblas cached) | decode P=8 N=64 — CI-safe, no real model needed |
| smol_default | SmolLM2-135M | default | decode P=8 N=64 |
| smol_tiled | SmolLM2-135M | NN_TILED | decode P=8 N=64 |
| smol_streamed | SmolLM2-135M | streamed (>RAM moat) | decode P=8 N=64 |
| smol_tiled_long | SmolLM2-135M | NN_TILED | **long context**: P=1800 stepwise + N=32 at ctx≈1840 |
| smol_prefill256 | SmolLM2-135M | default | **batched** GEMM prefill T=256 (argmax fnv over all 256 rows + 3 probe rows) |
| q15_tiled | Qwen2.5-1.5B | NN_TILED | decode P=8 N=32 |
| q15_q8 | Qwen2.5-1.5B | NN_TILED+NN_Q8 | decode P=8 N=32 |
| q15_prefill256 | Qwen2.5-1.5B | default | batched GEMM prefill T=256 |

Per decode case: **all generated token IDs (exact match)** + full-vocab logits
at 3 probe steps. Per prefill case: FNV over all per-row argmaxes (exact) +
3 probe rows of logits. Prompts are fixed deterministic ids (LCG 0xC0FFEE mod
vocab); greedy decode has no sampling seed. Long-context (1800+32) and
batch>1 (T=256 GEMM prefill; that is this engine's batch axis today — see D1
for why 2-sequence DUAL is excluded) are both pinned, not just short
single-stream.

## Checks and thresholds (justified by measurement, 2026-08-29)

1. **Token IDs: exact.** Argmax has no tolerance concept. Any flip fails the
   gate. If an optimization flips a token while logits stay within the
   numeric thresholds, that is a *near-tie flip*: investigate, and only
   re-pin the reference with explicit human sign-off recorded in
   `docs/perf/log.md`.
2. **max |Δlogit| ≤ 5e-2** per probe (full vocab, f64 compare).
3. **KL(ref ‖ cur) ≤ 1e-4** per probe (softmax in f64).

Why these numbers (all measured on this machine, commands in git history):

* Same-build re-run drift: **0.0** for every case (all paths are
  deterministic; row-partitioned kernels give per-row results independent of
  worker count).
* Legitimate same-math backend reorder — `smol_default` (Accelerate cblas
  f32) vs `smol_tiled` (NEON bf16 tiles), same model+prompt:
  **max_abs = 2.9e-05, KL = 6.5e-12**. The thresholds sit ~1,700× above this
  reorder scale: any reduction-order / tiling / threading change passes.
* Weight-format change — `q15_tiled` (bf16) vs `q15_q8` (int8 Q8_0-class):
  **max_abs = 3.0, KL = 0.23**. Format changes overshoot the thresholds by
  ≥60×: a precision downgrade can never silently pass as an "optimization".
  New formats require a NEW pinned case + sign-off.
* Logit scale for context: smol probe s0 spans [10.8, 32.0], q15 [-11.8, 12.4],
  so 5e-2 is ~0.2% of the logit range — far below anything that shifts
  sampling behaviour, far above reorder noise.

## How to run

```sh
make perfgate                     # check mode — the gate
sh tests/perf/correctness.sh check q15   # subset
sh tests/perf/correctness.sh capture     # RE-PIN references (sign-off only!)
NN_BACKEND=metal make perfgate           # the GPU paths against the SAME pinned refs
NN_BACKEND=metal NN_TILED=1 make perfgate  # ... in single-copy mode (no f32 expert cache)
```

The gate inherits the environment: running it under `NN_BACKEND=metal` checks
that the GPU GEMM paths reproduce the CPU reference class (argmax exact,
probes at reorder scale) — required green for any Metal change (iteration 47:
15/15 under both variants).

Real-model cases need `/tmp/smol_out` and `/tmp/qwen15_out` (from
`tools/real_to_oracle.py`); missing dirs are SKIPPED loudly, the synthetic
oracle case always runs (CI-safe). References live in `tests/perf/ref/`
(~9 MB, committed — they ARE the contract).

## Cross-path invariant cases (added 2026-08-30 after D3)

`xprefill` cases (oracle, smol, q15) assert |GEMM-batch logits − stepwise
logits| ≤ 2e-2 at the same position — a SELF-check, no pinned reference.
Measured agreement on the fixed code: 4.1e-05 … 2.4e-04 max-abs (threshold
has ~100× headroom over GEMM-vs-gemv accumulation drift). Rationale: defect
D3 was invisible to per-path pinning because each path was deterministic
and self-consistent; only mutual agreement exposes such bugs.

## Pre-existing defects found while building this gate (2026-08-29)

* **D1 — NN_DUAL violates its documented contract.** BENCHMARKS.md claims the
  dual A-stream is byte-identical to single-stream decode. Measured:
  single `fnv=de35d7f609d02906` vs dual `fnv=9426ecea1588986d` (smol, 64
  steps, NN_TILED). Cause (by inspection of `oracle_step_dual`): both
  "sequences" share ONE `k_cache`/`v_cache` and write the same rows
  (`posa == posb`; kernel writes y0 then y1, so B wins), i.e. the B stream
  corrupts A's KV. B is additionally seeded from an uninitialized (zero-page)
  `logits2`. **DUAL is therefore excluded from the gate and from honest
  throughput claims until it keeps per-stream KV.** Repro:
  `NN_RESIDENT=1 NN_TILED=1 [NN_DUAL=1] ./build/nomnom modelbench /tmp/smol_out 64`.
* **D2 — modelbench inflated NN_DUAL tok/s by 1.5×** (counted 3·tokens steps
  for 2·tokens of work). Fixed in this commit (`src/cli/main.c`); every
  earlier "DUAL/system" number in BENCHMARKS.md carries the 1.5× inflation:
  measured honest smol dual = 128 steps / 0.356 s ≈ **360 t/s ≈ single (366)**,
  not the published ~540-650.

* **D3 — GQA batch prefill read K at the q-head offset** (h·hd, not the
  group's g·hd) in both prefill attention paths → wrong context for every
  GQA model. Found + fixed 2026-08-30 (see docs/perf/log.md); prefill refs
  re-pinned; `xprefill` cases added. M13's tolerance gate never used a GQA
  fixture — the classic "test a plausible bug survives".

Consequences for existing claims are recorded in `docs/perf/goal.md`.
