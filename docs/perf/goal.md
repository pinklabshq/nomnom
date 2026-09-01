# docs/perf/goal.md — what "fastest" means for nomnom, and the target

Status: **CONFIRMED 2026-08-29 by user: "beat llama.cpp on mac in all
directions."** The mission is therefore a SCOREBOARD (§5b): nomnom ≥
llama.cpp at matched weight class on every workload row, this machine.
The 1.5B int8 single-stream target below stays the spearhead (deepest gap,
most shared infrastructure); the other rows are ranked next.
Decisions delegated to the agent and taken: MLX anchor SKIPPED (the user's
benchmark is llama.cpp; revisit only after the scoreboard is won); DUAL
(D1) PARKED until the scoreboard is won, then fixed as a differentiator
(llama-bench has no matching single-process 2-stream row).
Baselines measured 2026-08-29 on branch `perf/gate-and-goal`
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

## 5c. SCOREBOARD v2 — after optimization round 1 (2026-08-30, INTERLEAVED
## fair session: llama and nomnom back-to-back per cell, same machine state)

nomnom = median of 5 passes; llama = llama-bench r=3 mean ± σ (rebuilt
90c26fc, CPU/BLAS, -t 8; GGUFs regenerated from the same HF checkpoints at
~/models/gguf). Engine at commit acbe722.

### Decode tg128 — int8 class: TWO CELLS WON, one at 0.92×

| model | class | nomnom | llama.cpp | ratio | was (v1) |
|---|---|---|---|---|---|
| SmolLM2-135M | int8 | **680.2** | 651.3 ± 6.1 | **1.04× ✅** | 0.56× |
| Qwen2.5-1.5B | int8 | **111.6** | 105.6 ± 7.0 | **1.06× ✅** | 0.59× |
| Qwen2.5-0.5B | int8 | 306.4 | 331.6 ± 3.5 | 0.92× | 0.57× |
| SmolLM2-135M | f16/bf16 | 386.0 | 564.2 ± 7.7 | 0.68× | 0.56× |
| Qwen2.5-0.5B | f16/bf16 | 173.9 | 196.0 ± 3.9 | 0.89× | 0.73× |
| Qwen2.5-1.5B | f16/bf16 | 59.5 | 68.7 ± 1.4 | 0.87× | 0.80× |

(Spearhead cell measured 118.1 t/s on a cool platform earlier the same day —
115-t/s target MET; thermal drift over a long bench session is 5-10%, which
is exactly why this table interleaves the engines.)

### Long-context tg32 @ d1800

| model | class | nomnom | llama.cpp | ratio | was |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | int8 | 79.3–80.2 (one 18.1 outlier: page-cache churn) | 106.7 ± 1.3 | 0.75× | 0.19× |
| Qwen2.5-1.5B | f16/bf16 | 30.1 | 63.9 ± 0.6 | 0.47× | 0.28× |
| SmolLM2-135M | f16/bf16 | 114.0 | 332 ± 34 | 0.34× | 0.14× |

### Prefill pp256 (unchanged this round — G5 pending)

| model | nomnom | llama F16 / Q8_0 | worst ratio |
|---|---|---|---|
| SmolLM2-135M | 1926 | 3829 ± 91 / 5826 ± 209 | 0.33× |
| Qwen2.5-0.5B | 940 | 2073 ± 7 / 2285 ± 309 | 0.41× |
| Qwen2.5-1.5B | 390 (wide: 195–390, cold pages) | 723 ± 2 / 759 ± 3 | 0.51× |

### Remaining direction ranking (speedup ÷ effort)
1. f16-class decode: NN_F16MAC path exists (fp16 FMA, llama's own class) —
   measure + pin gate cases.
2. Long-ctx: f16/bf16 KV (halves the dominant traffic; llama ships f16 KV
   by default) + attention job granularity.
3. q05 int8 0.92×: small-phase overhead at H=896 — pool/phase tuning.
4. Prefill: int8 (i8mm) GEMM — the one remaining BIG kernel build (G5).

## 5b. THE SCOREBOARD (v1, 2026-08-30 pre-optimization — kept for history)

Measured 2026-08-30 (post-/tmp-wipe rebuild: fresh HF downloads, re-converted,
gate 9/9 green vs committed refs — conversion chain is bit-reproducible).
nomnom = median of ≥3 passes/reps; llama.cpp 90c26fc CPU/BLAS -t 8 (rebuilt
at ~/llama.cpp-bench, same commit), mean ± σ from llama-bench.

### Decode tg128 (tok/s, single stream)

| model | class | nomnom | llama.cpp | ratio | target |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | int8 | **69.7** | 118.4 ± 5.1 | **0.59×** | ≥ 119 (spearhead) |
| Qwen2.5-1.5B | f16/bf16 | 52.9 | 66.0 ± 0.4 | 0.80× | ≥ 67 |
| Qwen2.5-0.5B | int8 | 182.6 | 322.8 ± 4.1 | 0.57× | ≥ 323 |
| Qwen2.5-0.5B | f16/bf16 | 144.4 | 197.7 ± 0.6 | 0.73× | ≥ 198 |
| SmolLM2-135M | int8 | 374.2 | 665.9 ± 4.4 | 0.56× | ≥ 666 |
| SmolLM2-135M | f16/bf16 | 312.2 | 552.7 ± 6.0 | 0.56× | ≥ 553 |

### Prefill pp256 (tok/s)

| model | nomnom (f32 GEMM) | llama f16 / Q8_0 | worst ratio | target |
|---|---|---|---|---|
| Qwen2.5-1.5B | 413 | 718 ± 17 / 812 ± 10 | 0.51× | ≥ 812 |
| Qwen2.5-0.5B | 977 | 1993 ± 25 / 2564 ± 111 | 0.38× | ≥ 2564 |
| SmolLM2-135M | 2040 | 3750 ± 106 / 6180 ± 31 | 0.33× | ≥ 6180 |

### Long-context decode tg32 @ depth 1800 (tok/s)

| model | class | nomnom | llama.cpp | ratio | target |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | int8 | 18.7 | 98.3 ± 2.2 | **0.19×** | ≥ 99 |
| Qwen2.5-1.5B | f16/bf16 | 16.5 | 59.2 ± 0.1 | 0.28× | ≥ 60 |
| SmolLM2-135M | f16/bf16 | 53.3 | 372.8 ± 2.9 | **0.14×** | ≥ 373 |

nomnom-only row (llama.cpp has no entry): streamed >RAM decode 7.5 t/s @1.5B.

**Dates: spearhead cell by 2026-09-05; full scoreboard ≥1.0× by 2026-09-12.**
Class notes: "int8" for llama = Q8_0 on ALL weights incl. q/k/v/o; nomnom's
NN_Q8 today is a hybrid (q/k/v f32, o bf16) — closing that IS part of the
int8-class work and will re-pin the q15_q8/smol gate references (recorded in
docs/perf/log.md when it happens, per the gate's format-change policy).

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

## 5d. SCOREBOARD v3 (2026-08-31, INTERLEAVED, A6-CORRECTED MODELS)

**IMPORTANT:** the A6 fix (attention biases now carried) RETIRED all v1/v2

qwen15/qwen05 numbers - the old oracles were a DIFFERENT model (missing

q/k/v biases llama applies). v3 is the first honest table (details +

full table in docs/perf/log.md). Headline: smol int8 WON 1.09x; smol f16

0.68->0.93x, q15 d1800 f16 0.47->0.71x (W1 kv16), q05 int8 0.92->0.96x.

Still red: q15 int8 decode (0.93x), d1800 int8 (0.73x), all pp256

(0.33-0.40x - W4 i8mm correct but needs the 4x8-interleaved tile repack

to beat Accelerate's AMX).

## Session status (2026-08-31, HEAD 09b9ad1)
Ships this session: A6 bias-carry fix; W1 f16-KV + kv16 as the
perf-class LONG-CONTEXT default (NN_TILED + ctx>1024; NN_KV16=0 = f32-KV
authority); W6 condvar park (idle CPU 799%->0); q8 + bf16-tiled FUSED
q|k|v defaults (bit-identical; q15 +1.6%); W7 A7 RNE; W3-lite prefill
f32 dot; W5b NN_PW; W4 + W4-real 4x8 (CPU i8mm hard-null vs AMX,
SME2 building blocks). Perfgate 15/15 + make test green at every commit.

Corrected key cells (interleaved): smol i8 d128 1.06x WON; q05 i8 0.96x;
q15 i8 0.95x; f16 decode 0.90-0.96x; d1800: smol f16 0.44x (was 0.31x
mis-measured without kv16; auto-kv16 170 vs 385), q15 i8 0.72x, q15 f16
0.76x; pp256 0.25-0.40x.

Blockers (documented in log.md): decode GEMMs at bandwidth roofline
(incremental llama stream efficiency); d1800 + pp256 dominated by full
score-tensor attention -> W3 full tiled-flash (M/L) next; pp256 needs
W10 SME2 (research-gated) for a CPU-only close.
EOF

## Session status (2026-08-31, HEAD 97af99d) - W2 CLOSED, all tractable W0-W7 done
W2 now complete: rope table SHIP (b897e3f) + vector-softmax assessed
expf-bound (97af99d) - same NULL mechanism as the act-gate (libm expf,
bit-identity contract blocks fast-math) - kept scalar.
Tractable workstreams W0..W7 all SHIPPED or evidence-closed this and
prior sessions: A6 bias root cause, W1 kv16-short + long-ctx default
(smol d1800 f16 +43%), fused qkv defaults (q15 i8 0.95x), W6 park+QoS
(idle 799%->0), W7 A7 RNE, W4-real i8mm hard-null (SME2 blocks kept).

Scoreboard (v5, interleaved): smol i8 1.12x WON, q05 i8 1.00x parity,
q15 i8 0.96x, f16 decode 0.86-0.95x, d1800 smol f16 0.47x / q15 0.71-0.73x,
pp256 0.31-0.40x (PROPOSAL).

Remaining (goal armed): pp256 cache-residency proposal (3 NULLs proved
instruction fixes exhausted - W3 streaming/act/vmix); W3 full tiled-flash
for d1800 (L); W6 part 2 chunk-claim (L); W8/W9 memory; W10 SME2
(research-gated). Entry: docs/perf/log.md session entries.
EOF
