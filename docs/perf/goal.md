# docs/perf/goal.md — what "fastest" means for nomnom, and the target

Status: **PROPOSED — awaiting user confirm/redirect** (Phase 1 of the perf
program). Baselines measured 2026-08-29 on branch `perf/gate-and-goal`
(= `tiled-q8` @ ff07b8a + Phase 0 gate @ 18222bc).

## 1. Hardware and models this goal is defined on

* **Machine:** MacBook Pro, Apple M4 Pro, 14 cores (10P+4E), 24 GB unified
  memory, macOS 26.4. All numbers are THIS-machine numbers.
* **Measured DRAM read ceiling** (`make membw`, NEON stream-sum, best of 3):
  **244 GB/s** aggregate at 12 threads (241.7 @ 8t, 93.9 @ 1t). Spec sheet
  says 273 GB/s; we use the measured 244 as the roofline denominator.
* **Models:** real converted checkpoints in `/tmp`: SmolLM2-135M,
  Qwen2.5-0.5B, **Qwen2.5-1.5B (primary)**, Qwen2.5-3B (present; currently
  exceeds sane resident memory with the load-path's duplicate copies —
  gap for Phase 2).

## 2. The workload decision

**Primary: single-stream (batch=1) interactive greedy decode, Qwen2.5-1.5B,
resident weights, int8 weight class (`NN_TILED=1 NN_Q8=1`), tok/s.**

Why this one and not the others:

* *Why decode, not prefill:* the product goal (AGENT_LOOP §0) is highest
  interactive throughput on Apple Silicon; decode is the experience of using
  a local model. Prefill/TTFT is a named constraint below, not the primary.
* *Why batch=1:* the DUAL 2-sequence mode is currently semantically broken
  (defect D1, see `tests/perf/correctness.md`: both streams share one KV
  cache) and its published throughput carried a 1.5× accounting bug (D2,
  fixed). Multi-stream returns as a feature only after D1 is fixed.
* *Why 1.5B:* the largest model of the set that fits comfortably resident on
  24 GB today; the scale where nomnom's gap vs the state of the art is
  largest (0.61×); small-model decode (135M) is overhead-dominated and not
  bandwidth-limited — tuning it optimizes fixed costs, not the engine.
* *Why int8 class:* at bf16 the 1.5B roofline is 79 t/s and we are already at
  67-71% of it; the int8 path has both the higher ceiling (140 t/s) and the
  larger measured gap to close (58% → target 82%). Weight FORMAT is held
  fixed while tuning (format changes fail the Phase 0 gate by design; a
  lower-bit format like MXFP4 is a separate, quality-changing decision).

**Constraints (tracked, must not regress beyond noise):** bf16-tiled decode
(all models), prefill T=256, streamed >RAM mode, load time / peak RSS,
Phase 0 gate green on every change.

## 3. Baselines (measured 2026-08-29, quiet machine)

nomnom: `NN_RESIDENT=1 [path env] NN_MB_PASSES=6 ./build/nomnom modelbench
<dir> 128`, median of 6 in-process passes, spread = (max−min)/median.
llama.cpp `90c26fc` (CPU/BLAS, Accelerate, `-t 8`): `llama-bench -p 0/-n 128
-r 4` (tg128) and `-p 256 -n 0 -r 3` (pp256), mean ± σ.

### Decode (tok/s, single stream)

| model | nomnom path | nomnom | spread | llama.cpp same class | ratio |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | **TILED+Q8 (primary)** | **69.7** | 9.0% (5.9% excl. warm pass) | Q8_0 **113.7 ± 2.5** | **0.61×** |
| Qwen2.5-1.5B | TILED (bf16) | 52.9 | 1.7% | F16 64.1 ± 0.8 | 0.83× |
| Qwen2.5-0.5B | TILED+Q8 | 182.6 | 1.0% | (not run) | — |
| Qwen2.5-0.5B | TILED (bf16) | 144.4 | 12.7% | (not run) | — |
| SmolLM2-135M | TILED (bf16) | 312.2 | 5.7% | F16 500.7 ± 5.2 | 0.62× |
| Qwen2.5-1.5B | streamed >RAM (default) | 7.5 | 1.3% | n/a (llama has no >RAM stream mode) | — |
| Qwen2.5-1.5B | TILED+Q8+DUAL (2 seq, post-D2) | 129 system | 12.6% | — | broken semantics (D1) |

### Prefill (tok/s, T=256 GEMM batch, 3 process-level reps)

| model | nomnom | llama.cpp pp256 | ratio |
|---|---|---|---|
| SmolLM2-135M | 2,040 (±0.4%) | F16 3,875 ± 26 | 0.53× |
| Qwen2.5-1.5B | 413 (±5.1%) | F16 677 ± 5 / Q8_0 808 ± 18 | 0.61× / 0.51× |

vLLM: N/A on macOS (no wheels — unchanged). MLX: **not installed** on this
machine today — open question below.

## 4. Roofline (weight-bytes-per-token ÷ measured 244 GB/s)

Traffic per token is computed from model dims (weights only; KV/activations
add ~1-2% at short ctx). "As-built" reflects what each path actually reads
today: the Q8 path still reads q/k/v as widened **f32** (4 B/w) and o-proj as
bf16 tiles; scales add 4 B per 32 weights.

| path (Qwen2.5-1.5B) | GB/token | roofline | measured | % of roofline |
|---|---|---|---|---|
| TILED+Q8 as built today | 2.048 | 119 t/s | 69.7 | 58% |
| **all-weights Q8 (achievable without format change)** | **1.737** | **140.5 t/s** | — | target basis |
| TILED bf16 as built | 3.263 | 74.8 t/s | 52.9 | 71% |
| pure bf16 (qkv tiled too) | 3.087 | 79.1 t/s | — | — |
| llama.cpp Q8_0 (anchor) | 1.636 | 149 t/s | 113.7 | **76%** |

llama.cpp demonstrates 76% of the measured ceiling is reachable on this
machine at int8 gemv. nomnom's Q8 path wastes bytes (f32 qkv = 4× the
traffic it needs) and cycles (x is block-quantized twice per layer for w1
and w3; one spin-pool barrier per matrix; serial f32 attention).

## 5. The target

> **Primary: Qwen2.5-1.5B single-stream int8-class decode ≥ 115 tok/s by
> 2026-09-05, measured as the median of ≥5 passes of
> `NN_RESIDENT=1 NN_TILED=1 NN_Q8=1 NN_MB_PASSES=6 ./build/nomnom modelbench /tmp/qwen15_out 128`
> on this machine, with the Phase 0 gate green.**

That is +65% over today's 69.7, exactly llama.cpp-Q8_0-beating (113.7), and
82% of the 140.5 t/s all-Q8 roofline — inside what llama.cpp proves the
hardware does (76%) plus the overhead nomnom can uniquely shed. Per the
program's stop rule, work on the primary stops at **≥ 119 t/s (85% of
roofline)** — beyond that is architecture (lower-bit formats, GPU/ANE), not
tuning.

Secondary numeric marks (constraints, not the optimization target):
* bf16-tiled 1.5B ≥ 64 t/s (llama F16 parity) — likely falls out of shared fixes.
* No regression beyond each baseline's spread anywhere in §3's table.

## 6. Open questions for the user (answer redirects the goal)

1. **Scope check:** primary = 1.5B int8 single-stream decode as defined — OK?
   (Alternative: bf16-tiled as primary = "run the checkpoint at its shipped
   precision"; its ceiling is 79 t/s and we are already at 71% of it.)
2. **MLX comparison:** installing `mlx_lm` (GPU engine, same DRAM) as a
   second anchor costs a few GB + setup time. Do it in Phase 2, or skip and
   keep llama.cpp as the only external anchor?
3. **DUAL fix (D1):** fixing per-stream KV makes 2-sequence serving a real
   feature (~1.85× system throughput measured even with today's broken
   sharing). In scope after the primary target, or park it?

## 7. Defects already found and their standing (details in tests/perf/correctness.md)

* **D1** NN_DUAL shares one KV cache between streams — excluded from claims/gate until fixed.
* **D2** modelbench inflated DUAL tok/s 1.5× — **fixed** (18222bc); all previously
  published "DUAL/system" rows in BENCHMARKS.md are retracted pending re-measurement.
* Q8 quality note: KL(bf16‖Q8) ≈ 0.23 on 1.5B logits is ~100× llama.cpp's
  typical Q8_0 drift — investigate the Q8 rounding path in Phase 2 before
  building further on it.
