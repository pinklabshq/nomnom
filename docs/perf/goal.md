# docs/perf/goal.md — what "fastest" means for nomnom, and the target

## 0. MISSION (restated by the user 2026-09-03 — supersedes the narrower 08-29 scope)

**Beat any and all inference engines on this Mac** — llama.cpp in its MOST
OPTIMIZED configuration (any quant, Metal), MLX, anything else — at the highest
tok/s achievable: decode, prefill, end-to-end (prompt + generation), long
context, cache behaviour. **Use the machine to its full potential**: CPU, GPU,
ANE where reachable, unified memory as ONE copy of the weights. **No holding
back at any cost**: weight formats (4-bit and below), memory layouts, kernels
and pipelines are all in scope. The correctness bar stays: tolerance-class vs
the reference and argmax-exact gates for a given format; a format change gets
its own pinned case and a quality trail (KL vs bf16), never a silent pass.

**Baseline in every graph = the best llama.cpp configuration for that model ×
metric** (dashed), plus the best of all engines. Tracking: `docs/perf/TPS.md`
(one row per change) and the live dashboard — `make tps` → http://127.0.0.1:8787,
fed by `make tpsbench CHANGE="..."` (tools/tps/run.py; every record in
tools/tps/runs.jsonl, the run in flight visible live). The 08-29 "MLX anchor
skipped" decision is void: all engines count.

Implications for the 1.5B scoreboard today (2026-09-03 anchors):
* Decode must beat **180.4** (llama.cpp Q4_K_M Metal) and **213.6** (MLX 4-bit).
  At int8 bytes/token the roofline is 140-150 t/s (≈1.64 GB/token ÷ ~250 GB/s):
  unbeatable by tuning. **A 4-bit weight path** (Q4_K-class or MXFP4, in-kernel
  dequant on CPU SDOT and on Metal) is now the top decode lever — a format
  decision with its own pinned case + quality trail.
* Prefill must beat **2519** (llama.cpp F16 Metal pp512): the GPU GEMM path
  needs ~8 TFLOP/s effective (iteration 48+: X staged once, bigger tiles, one
  command buffer per layer, GPU attention).
* End-to-end (512-prompt + 128-gen, derived) and long-context rows are on the
  dashboard with the same baselines.

### Architecture decision (2026-09-03, after the owner's review of the engine map)

**nomnom becomes a GPU-first engine.** The whole forward - prefill and decode -
runs on the GPU as ONE command buffer per chunk/token (weights read in place
from a single pre-packed, mmap'd quantized file with in-kernel dequant; fused
norm/rope/attention/activation kernels), with the CPU as the bit-exact
authority path, the correctness oracle, and a co-processor for work that is
independent of the GPU's (draft models, a second stream's attention). Why:

* Decode is bandwidth-bound and CPU and GPU share one ~250 GB/s pool, so the
  CPU int8 path reached parity with llama.cpp's same class (118 vs 118-123) -
  that work was not wasted. But the numbers to beat (171 Q4_K_M Metal, 219
  MLX 4-bit) need HALF the bytes per token, and 4-bit dequant is nearly free
  on the GPU while it is ALU-heavy on the CPU (llama.cpp CPU Q4_K_M: 118).
* Prefill is compute-bound: the GPU has ~2.5x the CPU's matmul rate here
  (7-8 vs 3.3 TFLOP/s), and llama.cpp/MLX keep the entire forward on it with
  no CPU round trips. Our per-GEMM command buffers and CPU-side attention,
  norms and activations cost ~30% of the prefill wall on top of a young kernel.
* Small models are dominated by per-op overhead: only a fused GPU graph
  removes ~200 sync points per forward.

The CPU work stays as the authority and as the >RAM streaming path; every GPU
kernel is gated against it. The plan: docs/perf/EXPLAINER.md §5.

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

## 5e. ANCHOR REFRESH v6 (2026-09-03, post PR #42/#43 = main c46d2ef) — Metal-era anchors

Read-state pass after the Mac TPS foundation merged. Same machine (M4 Pro 24 GB,
macOS 26.4). New this round: llama.cpp **Metal** rows (`-ngl 99`) and one MLX
row, because the product goal is "fastest on Apple Silicon" and the GPU path
now exists in-tree. llama.cpp = Homebrew build b10450 / ggml 0.20.1 (NOT the
90c26fc CPU build used by v1-v5; CPU rows below were re-run on b10450 in the
same window, `-ngl 0 -t 8`). MLX = mlx 0.32.2 / mlx_lm 0.31.3, measured once
as context only (the user's benchmark remains llama.cpp; §0 decision stands).
nomnom = `NN_RESIDENT=1 NN_TILED=1 [NN_Q8=1] NN_MB_PASSES=n ./build/nomnom
modelbench <dir> 128`, median of passes; prefill = `prefill <dir> 512`.

### Decode tg128 (tok/s) — CPU nomnom vs llama.cpp CPU / Metal / MLX

| model | class | nomnom (CPU) | llama CPU -t8 | llama Metal | MLX | vs CPU | vs Metal |
|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | int8 | **114.6** (6-pass median; 117-119 on a cool window) | Q8_0 120.7 | Q8_0 **129.0** | 8-bit 132.9 | 0.95× | **0.89×** |
| Qwen2.5-1.5B | 4-bit | — (no 4-bit path) | Q4_K_M 118.0 | Q4_K_M 180.4 | 4-bit 213.6 | — | — |
| Qwen2.5-1.5B | f16/bf16 | 65.4 | (v5: 68.7) | F16 75.9 | — | 0.95× | 0.86× |
| Qwen2.5-0.5B | int8 | **329** | (v5: 331.6) | Q8_0 298.9 | — | 0.99× | **1.10× ✅** |
| SmolLM2-135M | int8 | **756** | (v5: 651-666) | Q8_0 460.6 | — | **1.14× ✅** | **1.64× ✅** |
| SmolLM2-135M | f16/bf16 | (v5: 386) | (v5: 564) | F16 394.6 | — | — | ~0.98× |

Long context, 1.5B int8: nomnom tg32 @d1800 = 56.9 median (56.0 / 56.9 /
88.7 — the page-cache-churn spread seen in v2) vs llama Metal tg128 @d1800
125.0 → **0.46×**. llama Metal loses only 3% from d0 to d1800 (129→125); we
lose 50%: the long-context attention path is still the weak cell.

### Prefill pp512 (tok/s)

| model | nomnom (CPU cblas f32 GEMM) | llama CPU Q8_0 | llama Metal Q8_0 / F16 | vs CPU | vs Metal |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | **230-280 typical** (6 runs: 279/236/188/252/230/233); **598-602 in a "fast state"** (see below) | 550 | **2390** / 2519 | 0.42-0.51× (1.09× fast) | **0.10-0.12×** (0.25× fast) |
| SmolLM2-135M | 2591-2612 | (v5: ~5.9k Q8) | 20562 / 21454 | ~0.44× | **0.13×** |

**Reading:** every decode cell is within ~10% of llama.cpp *including its
Metal build* at 1.5B, and nomnom's CPU path beats llama's GPU outright on
the two small models (GPU dispatch/sync overhead dominates there). Decode is
DRAM-bound on both engines — llama Metal gains only +7% over llama CPU at
1.5B Q8_0 (129 vs 120.7) because the GPU's stream bandwidth is *lower* than
the CPU's here (§ceilings). **Prefill is the gap that matters now: 8-10×
behind llama Metal at 1.5B, 7.5× on smol.** That is a compute gap (GEMM
FLOP/s), and it is the GPU's job: the CPU AMX path peaks at ~2.5 TFLOP/s
(fast state) vs the ~7.4 TFLOP/s effective llama Metal demonstrates.

### Measured ceilings this session (roofline denominators)

| quantity | value | tool |
|---|---|---|
| CPU DRAM read, 12 threads, cool machine | **247.8 GB/s** (234.9 @6t) | `make membw` |
| CPU DRAM read, same, after 30 min of benching | 204-215 GB/s | `make membw` (thermal: quote both) |
| GPU DRAM read, 1 GiB stream-sum, float4, Metal | **225-230 GB/s** avg (best 230.2) | scratch `gpubw2.m` |
| CPU while GPU streams concurrently (8 s overlap) | 105-107 @12t / 91-94 @6t (**43%** of solo) | membw ×6 back-to-back under gpubw2 |
| GPU while CPU streams concurrently | avg 190 (min 146) @12t / 205 @6t (**~83%** of solo) | same run |
| Sum under contention | ≈296 GB/s (spec 273; sum is at/near the pool, within the ±8% of this two-tool method) | — |
| Metal dispatch, inside ONE command buffer | 4.1-4.4 µs/dispatch (N=300), 7.1-7.6 (N=28) | scratch `gpudispatch.m` |
| Metal command buffer commit+wait round trip | **90-99 µs** each | same |
| simdgroup 8×8 mma: float / half / bfloat inputs, float8x8 acc | all **exact** on a 16×32×16 integer probe, incl. transposed simdgroup_load from natural [N×K] layout | scratch `mixprobe.m` |

Consequences (design facts, not opinions):
1. **CPU+GPU do not add bandwidth.** They share one ~250-270 GB/s pool and
   the fabric arbitrates ~65/35 toward the GPU under full contention. A
   heterogeneous split of decode weight streaming is worth ≤ ~1.15× over
   the best single-engine roofline — not a 2× lever. Decode stays on CPU
   until in-shader quantized GEMV exists (the GPU int8 roofline, 1.64
   GB/tok ÷ 230 GB/s = 140 t/s, is *below* the CPU's 150 t/s).
2. **GPU decode needs one command buffer per token, not per matmul.** ~200
   matmuls/token as separate command buffers = ~19 ms/token of sync alone
   (≈50 t/s cap); batched into one buffer ≈1 ms.
3. **bf16 weights can be consumed zero-copy on the GPU**: `simdgroup_bfloat8x8`
   inputs with `simdgroup_float8x8` accumulators are exact on M4 Pro, so the
   GEMM needs neither the f32 widen cache nor a transpose pass.

### State of `NN_BACKEND=metal` at HEAD (measured, gate-checked)

* **Decode: no effect.** The Q8/bf16-tiled decode paths never call the
  backend f32 matmul (q8 tiles, fused qkv, bf16 lm_head are CPU kernels), so
  `NN_BACKEND=metal` leaves tok/s, the phase profile and the token stream
  bit-identical (gate q15_q8 / q15_tiled PASS, probes 0.0). "GPU decode
  offload" in pr41_next.md is unbuilt, and per (1) above is not the next
  lever anyway.
* **Prefill: routed to the GPU, and slower.** q15 T=512: custom shader
  94.5-105.6 tok/s (moe bucket 6.0-7.05 ms/step vs cblas 0.92-3.0); MPS
  fallback via the new `NN_METAL_MM=mps` knob 237-354 tok/s (moe 1.8-1.95).
  Gate `q15_prefill256` PASSES under both (argmax fnv exact, probes
  ≤3.0e-5 / KL 1.4e-11). Diagnosis of the shader (metal_backend.m
  `nn_mm_f32`): one 8×8 output tile per simdgroup streamed over the full K
  with zero on-chip reuse → DRAM traffic per GEMM = T·in·out bytes = 7.05 GB
  for 512×1536×8960 → 35-40 ms per moe GEMM, memory-bound at ~170-200
  GB/s; plus the single-slot Wᵀ cache re-transposes the whole f32 weight
  (110 MB of traffic + a command-buffer round trip) on EVERY call because 84
  distinct weights rotate through it per forward; plus one commit+wait per
  GEMM. MPS f32 reaches ~1.2 TFLOP/s at these shapes (per-call sync,
  MPSMatrix churn) vs cblas 2.5 TFLOP/s in its fast state.

### Open lead: the cblas "fast state" (2.5× free prefill, not understood)

Accelerate sgemm at the 1.5B prefill shapes is bimodal per phase: moe
0.92-0.98 ms/step (final 0.24, qkv 0.10) in the fast state vs 2.4-4.2 (0.4-1.7,
0.23-0.37) typical — a 2.5-3.5× swing inside one process, flipping between
runs and even between phases of one run (one run had moe fast + final slow).
Seen 3 times in ~25 runs today. NOT controlled by `VECLIB_MAXIMUM_THREADS`
(1/2/4/6/8/10 swept: 178-288 tok/s, all in the slow band) and not caused by a
preceding Metal run. Same phenomenon as the 2026-08-31 P2 note ("14-52
ms/call oscillation"). Whatever selects the fast state (AMX unit placement,
BLAS worker QoS/core affinity, SLC residency) is worth one dedicated round:
it is a 2.5× prefill lever with zero kernel work if it can be pinned.

### Direction ranking after v6 (speedup ÷ effort)

1. **GPU prefill GEMM done right** (iteration 47): threadgroup-tiled bf16
   simdgroup GEMM — 64×64 (or 32×64) output tile per threadgroup, 4
   simdgroups of 8×8 f32 accumulators, K-step 32 through threadgroup memory,
   X converted f32→bf16 on load, W read in its natural bf16 [out×in] layout
   with transposed simdgroup_load (no transpose pass, no f32 widen cache),
   one command buffer per w1/w3/w2 group or per layer, MPS fallback kept.
   Target ≥4-5 TFLOP/s effective → 1.5B pp512 ≥1500 tok/s (llama Metal
   2390). Ships behind `NN_BACKEND=metal`; tolerance-class, pinned by the
   existing prefill gate cases + test_metal shapes.
2. The cblas fast-state investigation (above) — CPU prefill 2.5× for free.
3. Long-context decode @d1800 (0.46× vs llama Metal): the attention path.
4. Small-phase overhead on the 1.5B int8 decode cell (0.89× vs Metal,
   0.95× vs CPU): the remaining ~10%.

## 5f. ITERATION 47 (2026-09-03, branch perf/metal-gemm) — single-copy GPU prefill: 2.4× in the spearhead config, −3 GB

Per-change numbers live in **docs/perf/TPS.md** (the one-table ledger, added
this iteration at the user's request). Summary:

**Shipped (behind `NN_BACKEND=metal`; the default path and its pinned refs are
untouched — `make perfgate` 15/15, and 15/15 again under `NN_BACKEND=metal`
and under `NN_BACKEND=metal NN_TILED=1`):**
1. `nn_gemm_bf16_T` — a threadgroup-tiled Metal GEMM on the NATURAL bf16
   weight layout: 64×64 output tile per 128-thread threadgroup (4 simdgroups ×
   4×4 `simdgroup_float8x8` accumulators), K-step 32 through 12 KB of
   threadgroup memory, vectorized (float4/ushort4) tile loads, transposed
   `simdgroup_load` of W (no transpose pass, no f32 widen), partial-T tiles
   via a staged copy-out. Activations are split into bf16 hi+lo (two MMAs) →
   **reference-class** numerics (2.5e-6 relative vs the f64 reference; gate
   probes ≤1.0e-3 max|Δlogit|, KL ≤5e-9 vs the pinned f32 refs; argmax exact
   on all 256 rows). `NN_METAL_GEMM=bf16` = single-pass activations (5.4 vs
   3.2 TFLOP/s standalone) — tolerance-class, not yet gate-evaluated end-to-end.
2. Zero-copy regions (`nn_metal_register_region`): the resident weight blob
   and the prefill scratch block are page-aligned allocations wrapped ONCE as
   Metal buffers; every tensor/matrix inside is (buffer, offset) — unified
   memory used as unified memory, no copies, no per-call buffer objects.
3. Async strided GEMM API (`gemm_bf16_T_begin/end`, `ldy`) + `gemm_hetero2`:
   GPU columns [0,ng) and an optional CPU (Accelerate) share [ng,out) written
   concurrently into one Y; w1 and w3 are queued back-to-back before any wait.
   `NN_METAL_SPLIT=<0..1>` (default **1.0**), `NN_AUTOTUNE=1` re-balances per
   shape, `NN_HET_SERIAL=1` diagnostic. A CPU share widens ITS rows on the fly
   (parallel on the condvar pool) — no resident f32 copy needed.
4. **Single-copy mode:** under the metal backend `ensure_f32` no longer builds
   the f32 expert/lm_head caches (6 GB at 1.5B). Every f32 entry point of the
   metal backend runs Accelerate (the GPU f32 shader/MPS lose at every shape:
   0.42× / 0.93× of cblas; `NN_METAL_MM=shader|mps` keeps them for A/B).
5. `tools/gemm_bench.c` (`make gemmbench`): engine rates on the real shapes.

**Measured (q15, T=512, interleaved, `/usr/bin/time -l` RSS):**

| config | prefill tok/s | peak RSS |
|---|---|---|
| CPU, NN_TILED+Q8 (spearhead, before) | 242-261 (bimodal: 598-663 when not swapping) | 11.5-12.5 GB |
| **metal, NN_TILED+Q8 (spearhead, now)** | **614-615** | **8.9 GB** |
| metal, no tiles (eager f32 still built at load) | 636-637 | 11.3 GB |
| metal, NN_TILED, split 0.35 (CPU slice widened on the fly) | 626-631 | 9.6 GB |
| CPU, no tiles (fast state) | 641-650 | 11.3 GB |
| smol: CPU / metal | 2496-2723 / 2584-2615 | — |
| llama.cpp Metal Q8_0 pp512 (anchor) | 2390 | — |

Decode: unchanged and bit-exact under `NN_BACKEND=metal` (118.0 vs 118.4 t/s,
same fnv) — the GPU is only used where it pays.

**The concurrency result (answering "use CPU and GPU together"):** with the
split at 0.5, the GPU half of each GEMM takes 0.28 s of GPU-busy time when
run serially (exactly half of the 0.50 s full GEMM) but 0.49-0.60 s when the
CPU's Accelerate half runs at the same time, and the CPU half slows from
0.34-0.39 s to 0.59-0.99 s. Both engines lose ~1.7-2× together → the split
nets 0-5% (0.35 share: 626-638 vs GPU-only 613-637). Compute-bound GEMMs on
this SoC share a budget (memory fabric and/or package power — which one is an
open question; `powermetrics` needs root). So heterogeneous = *partition the
work by kind* (GPU: GEMMs; CPU: attention, activations, norms, decode) rather
than *split one GEMM*. Concurrency that CAN pay: CPU attention/act phases
overlapped with GPU GEMMs of independent work — none exists inside one
dense layer today; it would need a second sequence (D1 fix) or chunked-T
pipelining across layers.

**The cblas "fast state" (§5e open lead) is explained:** memory pressure.
NN_TILED at 1.5B held blob 3 GB + bf16 tiles 3 GB + f32 expert cache 6 GB and
the box was 3-5.6 GB into swap all day; cblas then reads compressed/swapped
pages. q05 (fits) shows only ~10% NN_TILED penalty; the no-tiles 1.5B run
flips fast/slow with swap state. Single-copy mode removes the 6 GB and the
bimodality for the metal path; CPU-only NN_TILED prefill still carries it.

**Where the 0.83 s (615 tok/s) goes now:** GPU GEMM busy 0.50 s (kernel at
~3.2 TFLOP/s reference-class), GPU queue/sync gaps ~0.08 s (141 command
buffers), CPU attention + act + norms ~0.25 s.

**Iteration 48 ranking (speedup ÷ effort):**
1. Kernel: stage X→bf16 hi/lo ONCE per GEMM (today every one of the N/64
   threadgroups re-reads and re-converts the f32 X tile: 140× for w1), then
   64×128 tiles / 256 threads for arithmetic intensity; target ≥5 TFLOP/s
   reference-class (the single-pass mode already shows 5.4).
2. One command buffer per layer: act (silu·mul) and residual on the GPU
   between the GEMMs → removes 0.08 s of sync gaps and ~0.1 s of CPU phases.
3. Flash attention on the GPU (the 0.1-0.15 s scores bucket at T=512).
4. Evaluate `NN_METAL_GEMM=bf16` end-to-end against the gate (argmax exactness
   on 256 rows is the risk); if it passes, it is a free 1.7× on the GEMM.
5. Drop the q/k/v/o f32 caches too (−1 GB) once attention is GPU-side.
