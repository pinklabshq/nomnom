# docs/perf/log.md — optimization ledger (one change per measurement)

Benchmark command (spearhead): `NN_RESIDENT=1 NN_TILED=1 NN_Q8=1
NN_MB_PASSES=10 ./build/nomnom modelbench ~/models/nomnom/qwen15_out 128`,
median of passes 1–9 (pass 0 = warm-up), spread = (max−min)/median.

## Measurement protocol & noise floor (established 2026-08-30)

* Same-day floors measured on the unchanged build: **spread 10.4%** (one
  window, incl. a 63.2 outlier pass) and **5.9%** (earlier window). The
  end-to-end floor on this laptop is 4–10% depending on machine state.
* Because the floor is wide, every change is ALSO judged on the phase
  profiler (`NN_PROFILE=1`, deterministic per-step accounting, observed
  pass-to-pass variance ≲ ±0.15 ms on 260-step runs): ship only if
  end-to-end clears 2× floor, OR the touched phase moves ≥2× its own
  variance in the predicted direction AND end-to-end does not regress.
  Cumulative spearhead progress must clear the end-to-end floor regardless.
* Gate policy: `make perfgate` green required. A weight-format completion
  (int8 class covering more tensors) re-pins ONLY its own case, with the
  KL-vs-bf16 quality trail recorded here (user mission 2026-08-29 defines
  the class as llama-Q8_0-equivalent = all weights quantized).

## D4 — spin-pool phase-recycle race (intermittent SIGBUS) — FIXED 2026-08-30

* Symptom: q05+NN_Q8 decode crashed SIGBUS ~50% of runs (q15 by luck did
  not); ASAN and lldb runs clean — a timing race. Analysis: a worker still
  inside phase N's claim loop can fetch_add AFTER nn_pw_begin(N+1) reset
  the shared next_job, running the OLD fn on the NEW arg (torn phase).
  Latent since the pool was built; exposed when decode grew to ~230
  heterogeneous phases/token (q8 gemv args vs datt_t args interleave).
* Fix path measured honestly: (a) "wait until all workers parked" handshake
  — correct but 645→1900 ns/barrier and gq8 stream 224→210 GB/s: rejected.
  (b) SHIPPED: double-buffered phase slots (per-parity fn/arg/n_jobs/
  next_job/done; acq_rel claim pairs with release re-arm): stale claims are
  harmless (odd distance: exhausted counter) or execute the NEW phase
  correctly (distance-2 by construction). Barrier ~1100 ns; e2e A/B racy-vs-
  slot on the same machine state: 104.2 vs 104.2 median — cost ≈ 0.
* Stress: 30/30 clean (was ~50% SIGBUS); gate 12/12.
* Note on numbers: spearhead 118.1 was measured on a cooler platform; after
  hours of sustained benching the same binary (either pool) measures
  ~104-107. Thermal drift is real; the FINAL scoreboard interleaves nomnom
  and llama.cpp runs so both see identical machine state.

## bf16-class: tiled q/k/v by default under NN_TILED — SHIPPED 2026-08-30

* The tiled qkv kernels existed behind NN_F16QKV; default was f32 cblas
  (4 B/w + BLAS pool handshake). Flipped default; f32 q/k/v copies now
  lazy (prefill-only). Gate: 12/12 vs UNCHANGED refs — reorder drift stayed
  under thresholds and no greedy token flipped anywhere (incl. 1800-ctx).
* q15 TILED tg128 52.9 → 57.1 (llama F16 66.0 ⇒ 0.87×); d1800 16.5 → 49.1
  (llama 59.2 ⇒ 0.83×); smol TILED 312 → ~370; smol d1800 53.3 → ~117.

## G2b — decode attention threaded per-head on the spin pool — SHIPPED 2026-08-30

* Change: scores+softmax+V-mix moved into one pool phase, one job per
  q-head (pw's atomic claim counter load-balances 12 heads over 8 workers);
  per-head order identical to the serial loops ⇒ bit-identical (gate 12/12
  vs unchanged refs).
* Measured (after G7-lite stabilized the machine; G7 cannot affect
  steady-state decode, so deltas vs G2a attribute to G2b):
  - d1800: 18.2 (pre-G2) / 24–36 (G2a, bimodal) → **70.1–79.1, median 78.0**
    (vs llama Q8_0 98.3 ± 2.2 ⇒ 0.79×, from 0.19×).
  - short ctx: 92.5 (G2a) → **104.5, pass spread 0.6%** — the old 4–12%
    "noise floor" was largely the serial attention thread migrating cores;
    with it parallelized the bench went quiet.
  - cumulative spearhead: 69.7 → 104.5 (+50%); target 115, llama 118.4.
* fnv: unchanged per gate (probes 0.0 vs pinned refs).

## G7-lite — load only what the active path reads — SHIPPED 2026-08-30

* Trigger: repeated SILENT process kills during d1800 benches right after
  gate runs — the q8+tiled 1.5B load held ~18 GB across 5+ weight copies on
  a 24 GB machine (memory-pressure kill; ASAN run was clean, bare rerun
  succeeded — classic OOM signature).
* Changes (value-neutral, gate 12/12 vs unchanged refs):
  1. f32 widen of q/k/v (q8 covers), o (tiles cover), experts + lm_head
     (dense fast paths cover) SKIPPED at load; prefill/teacher lazily widen
     identical values via ensure_f32() on first use.
  2. bf16 FFN/qkv/lm_head tiles skipped under NN_Q8 (dead copies, 3.4 GB);
     o-proj tiles kept (q8 path reads them).
  3. Legacy block-q8 buffers (w1q/… + lm_head_q8) behind NN_Q8_LEGACY
     (dead by default, 1.6 GB + quant time).
  4. Auto-tuner: ONE availability probe instead of 1300 timed matmuls whose
     result was ignored (was ~5 s of every 1.5B load; half on the slow CPU
     kernel).
  5. (from G2a) KV cache rows packed: 470 → 118 MB at 2048 ctx.
* Measured: peak RSS 18 GB → **7.24 GB**; load+16-step run 2.43 s wall.
  Also fixed en passant: k/v f32 widen was sized hidden×hidden instead of
  hidden×kvd (over-read past the tensor into neighboring blob bytes).

## G4 — fused w1+w3+act single-phase q8 kernel — NULL, REVERTED 2026-08-30

* Change tried: one spin phase computing hb=act(w1·x)·(w3·x) with a single
  x-quant (bit-identical per-row order; gate passed against UNCHANGED refs,
  fnv identical).
* Measured: moe phase 7.7→7.9/7.6/7.9 ms (no move); e2e median 84.4 → 88.3
  (+4.6%) — INSIDE the 7.8–12.4% floor. Arithmetic post-mortem: the saved
  work was only ~80 µs/token (1 barrier 645 ns + 1 x-quant 370 ns per layer
  + a cheap serial act loop) — the gaps.md estimate attributed the
  in-engine-vs-isolated moe gap (177 vs 224 GB/s) to phase structure;
  that attribution was WRONG (correction queued for gaps.md pass 2).
* Verdict: NULL → REVERTED per protocol. Lesson recorded: measure the
  serial pieces before estimating their sum.

## D3 — GQA batch-prefill attended q-heads ≥ kv_heads against ZERO K — FIXED 2026-08-30

* Found while mapping KV layout for G2: both prefill attention paths read K
  at the q-head offset (hoff=h·hd) instead of the GQA group offset (g·hd):
  `model.c` prefill_attn_row_job (~181) and the serial batch scores loop
  (~657). V always used g·hd. Every GQA model (= all three real models)
  produced WRONG prefill context; per-path gate references were
  self-consistent so the per-path gate could not see it.
* Proof: GEMM-prefill-then-decode vs stepwise-prefill-then-decode fnv:
  q15 a17c1d278f7c1ecc ≠ dc993ac227a53f14 before; IDENTICAL after the fix
  (both models); non-GQA oracle control identical before AND after.
* Consequences: all published prefill outputs for GQA models were wrong
  (throughput barely changes: post-fix smol 2018 / q05 1041 / q15 408 t/s);
  the pre-fix long-context depth-mode numbers ran on corrupted context
  (post-fix: q15 19.6 tiled / 18.2 q8, smol 50.2 tg32@d1800). M13's
  batch-vs-incremental gate never used a GQA fixture — a test the bug
  survived.
* Gate hardening: NEW `xprefill` self-check case (batch vs stepwise
  last-row logits): measured agreement after fix = 4.1e-05…2.4e-04 max-abs;
  threshold 2e-2 (~100× headroom, fails loudly on any future cross-path
  break). Gate now 12 cases, all green; smol/q15 prefill refs re-pinned.

## G3 — q8-class lm_head was unreachable (branch order) — SHIPPED 2026-08-30

* Change: `model.c` forward_token final: check `q8ok && lm_head_qt` before
  the bf16-tiled branch; removed a literal dead duplicate else-if. One line
  of behavior. (commit below)
* Before: final = 2.286 ms/step [NN_PROFILE, 256 steps]; e2e median 69.4
  (spread 10.4%, passes 1–9).
* After: final = **1.350 ms/step (−41%)**; e2e median **75.1** (spread 3.6%).
* Verdict: SHIPPED. Phase delta 6× beyond phase variance and equals the
  byte-math prediction (467→262 MB/token at ~200 GB/s). E2e +8.2% is above
  the same-window floor (3.6%) but below 2× the worst-window floor (10.4%)
  — recorded as phase-proven, e2e-consistent.
* Gate: 8/9 cases bit-identical; `q15_q8` re-pinned (format completion).
  Quality trail s0: KL(bf16‖q8) 0.2338 → 0.2363 (+0.0025 from the head).
* fnv: e0a195c24a461d52 → 3d3c8ec1f8046c59 (expected: logits format change).

## 2026-08-31 W0.1 A1: BPE generate forwards the prompt before decoding - SHIPPED (0356311)
- gate: perfgate 13/13 (NEW generate_bpe gencli case) | preflight: n/a (correctness-only, no timing)
- baseline: BPE generate output was unconditioned garbage (first nn_argmax read uninitialized logits)
- change: prompt ids fed through the model (oracle_step at pos 0..n_ids-1); generation starts at pos = n_ids
- delta: N/A (correctness fix) | verdict: SHIP
- notes: pinned gate case generate_bpe = REAL CLI generate on m11 byte-BPE fixture,
  byte-compares stdout. Validated the gate FAILS when the bug is reintroduced
  (checked). M11 CLI generate gate still green (fix preserves prompt echo).

## 2026-08-31 W0.2 A4/A5: q8 loud failures + heap path - SHIPPED (eb4a989)
- gate: perfgate 13/13 | preflight: n/a (correctness-only, no timing)
- baseline: A4 silent no-write (y stale, callers report success) on in>2048 || in%32;
  A5 x8[16384] stack smash on any projection input dim >16384 (Qwen2.5-7B FF=18944)
- change: q8_gemv_common -> int, loud refusal, propagated; q8t_spin/_gate/_2x ->
  refuse in%32!=0 loudly, heap scratch for in>16384 (hot dims stay stack);
  loader refuses NN_Q8 when hidden|ff %32!=0 (contract #6/#7); negq8 fixture (H=68)
- delta: N/A (correctness/robustness) | verdict: SHIP
- notes: new m8 gates: negq8 loads on default path, NN_Q8 refusal loud,
  A5 heap path verified vs serial tile reference at in=32768 (9 m8 gates).

## 2026-08-31 W0.3 A3/A8: ctx refusal - SHIPPED (5818afb)
- gate: perfgate 13/13 | preflight: n/a (correctness-only, no timing)
- baseline: A3 silent clamp max_ctx->512 (4096-run dies at pos 512 exit(70));
  A8 prefill n<=4096 vs ctx 2048 (exit(70) for n>2048); generate loaded ctx 256
- change: oracle_load refuses max_ctx outside 1..NN_MAX_CTX (2048, model.h,
  embedder-raisable); cmd_prefill refuses n outside 1..NN_MAX_CTX;
  cmd_generate sizes max_ctx from encoded prompt+gen (A1 fix forwarded the
  prompt, so a fixed-256 load would exit(70) on any long prompt)
- delta: N/A (robustness) | verdict: SHIP
- notes: negative verifications: prefill 4097/0 refuse; generate 4000-char
  prompt refuses with limit listed; BPE generate output unchanged.

## 2026-08-31 W0.4 C9/F1/R2/F3: mechanical cleanup - SHIPPED (ee50a09)
- gate: perfgate 13/13 | preflight: n/a (no timing; mechanical)
- C9: NN_DEBUG getenv hoisted to load-once flags (model.c moe loop +
  mac_accel f16t worker-0) - was a hot-loop syscall per expert/layer/token
- F1: deleted nn_gemm_q8_pooled + nn_gemv_fp16_spin (+ slices/stubs/decls)
  - ZERO callers (tree-grepped); also removes the R1 1.125MB stack frame
- R2: _SC_NPROCESSORS_ONLN (POSIX, exists on macOS) replaces hardcoded 58
- F3: Makefile object rules - one .o per core source, binaries link same
  objects (was: all ~22 sources recompiled per target, ACCEL_LIBS x2)
- notes: correctness.sh now bootstraps m11/out_llama_bpe via
  test_real_to_oracle.py so generate_bpe runs standalone (not only after
  make test). Build time drops; no perf claim.
## 2026-08-31 W0-extra A6: Q8 anomaly ROOT-CAUSED + FIXED - SHIPPED (5178841)
- gate: perfgate 13/13 (q15_tiled/q15_q8/q15_prefill256 RE-PINNED with
  sign-off: model-correctness change, see below) | make test: green
- FINDING: the KL(bf16||q8) ~0.239 'Q8 quality anomaly' was NOT a
  quantizer defect. real_to_oracle.py silently DROPPED the q/k/v attention
  biases present in the HF checkpoints (k_proj bias maxabs ~317 @qwen15);
  llama.cpp applies them (llama-graph.cpp ggml_add on Qcur/Kcur/Vcur). Our
  real-model oracles were a DIFFERENT model than the llama.cpp anchor.
- per-tensor evidence (reproducible via docs/perf/a6_analysis.py):
  nn_repack_q8_tiles vs llama quantize_row_q8_0 on the SAME qwen15 weights:
  max-abs dequant err ours 0.02122 == llama 0.02121; q-value mismatch 0.17%.
  The quantizer layout was statistically identical all along.
- llama control (record_llama_logits.sh pattern, LCG 0xC0FFEE prompt P=8):
  llama F16-vs-Q8 KL = 0.0020 (s@0), 0.0010 (s@16), 0.0019 (s@31) -
  flat with context, matching llama's advertised ~1e-3 class.
- BEFORE fix: our KL(tiled||q8) = 0.2394 GROWING to 2.78 @s31 (error
  compounded THROUGH the KV/attention path); cross-engine KL vs llama ~5
  even on the bit-exact default path (models differed).
- AFTER fix (biases carried, bf16 store + b2f exact widen = llama f32):
  our KL(tiled||q8) = 0.002184 (s@0) equals llama 0.002009;
  cross KL(our-tiled||llama-F16) = 0.000042 (models now IDENTICAL);
  cross KL(our-q8||llama-Q8) = 0.001509 (q8 class matches).
- RE-PIN SIGN-OFF: q15_tiled/q15_q8/q15_prefill256 refs re-captured on
  the corrected model (KL vs prior ref: 5.3-8.8 - a model change, not a
  reorder; correctness.md procedure followed). smol oracle md5-identical;
  generate_bpe bytes identical; all other refs untouched.
- side effect: qwen15/qwen05 oracles are now the REAL model; ALL
  previously published qwen15/qwen05 numbers (incl. the 1.04-1.06x
  decode-int8 'wins') were measured against the WRONG model and are
  RETIRED pending re-measurement on the corrected oracle.
## 2026-08-31 W1/W2/W4 pending-verdict status (timed batch deferred to a clean window)
- W1 (7121cd5): f16 KV + k_attn_decode_f16kv (NN_KV16=1) IMPLEMENTED + verified
  correct vs llama: our kv16-q8 logits vs llama-q8 (both f16 KV) KL=0.000767 at
  s@0; fnv at depth-300 equals the f32-KV run (same argmaxes). DEFAULT path
  gate refs did NOT move (kv16 opt-in). d1800 timing pending clean window.
- W2 (b897e3f): RoPE powval table - BIT-IDENTICAL (perfgate 13/13 vs unchanged
  refs, incl. the RoPE-heavy q15 cases). Timing pending.
- W4 (d7ce7b6): k_gemm_q8_i8mm (NN_GEMM_I8) - CORRECT (5-shape sweep, fnv
  identical across thread counts and vs f32 path) but 84 GMAC/s vs Accelerate
  2488 GMAC/s on the lm_head shape: PARTIAL, pp256 cells stay f32 until a
  4x8-interleaved tile repack + tuned kernel lands (per plan W4 ACCEPT allows
  "logged partial + analysis").
- reasons timing was deferred: Chrome GUI renderer spiked to ~100-330% CPU
  during the session (repainting this streaming GUI) - membw itself stayed
  248-249 GB/s (platform DRAM-healthy); interleaved A/Bs require a quiet
  window and will run as one batch before the final scoreboard.
## 2026-08-31 W1 SHIPPED TIMED VERDICT (39f70a0) + W5a NULL (c3c9975)
- W1 d1800 q15 int8 interleaved (3 rounds, same window, preflight-clean):
  f32-KV 80.4/76.1/80.0 med 80.0 | kv16 82.8/81.5/82.6 med 82.6 (+3.2% e2e 3/3)
  attn_scores phase 3.235 -> 2.926 ms/step (-9.6%; ~5x its own variance)
  => SHIP per protocol phase-rule. kv16 gate case q15_q8_kv16 pinned (14 cases).
  Regression fixed mid-measure: scalar f16->f32 V-mix was ~35 tok/s at d1800;
  NEON vcvt+vmlaq version is bit-identical and full speed.
- W5a fused q|k|v (nn_gemv_q8t3_spin, one quant+barrier, bit-identical):
  q05 short-ctx interleaved fused 325.8/330.9 vs 3-phase 329.3/331.8 -> NULL
  (~1% slower; per-row segment branch eats the barrier savings). REVERTED to
  3-phase default; kernel kept behind NN_FUSED_QKV opt-in.
- W2 rope table (b897e3f): bit-identical; q15 short-ctx 118.8 t/s measured
  (matches cool 118.1 baseline) - no regression, marginal direct win.
- W4 i8mm (d7ce7b6): correct but 84 GMAC/s vs Accelerate 2488 (lm_head) -
  PARTIAL, pp256 stays f32 until a 4x8-interleaved tile repack lands.
## FINAL SCOREBOARD v3 (2026-08-31, interleaved same-window; A6-corrected models)

nomnom @ HEAD (W0-A6 fixed, W1 kv16, W2 rope); llama.cpp 90c26fc CPU/BLAS -t 8.
nomnom = median of 2-3 passes (NN_MB_PASSES=6); llama = llama-bench r=2 mean.
The A6 model fix RETIRED all v1/v2 qwen15/qwen05 cells (old oracles were a
DIFFERENT model - missing attention biases); v3 is the first honest table.

Decode tg128 (tok/s):
| cell | class | nomnom | llama | ratio | vs v2 |
|---|---|---|---|---|---|
| smol  | int8 | 744 (738/751)   | 685.3 ± 4.3 | 1.09x WON  | 1.04x |
| q05   | int8 | 321 (319/321)   | 332.7 ± 3.6 | 0.96x      | 0.92x |
| q15   | int8 | 118 (117/118)   | 127.2 ± 0.7 | 0.93x      | (1.06x on WRONG model) |
| smol  | f16  | 527 (525/529)   | 569.6 ± 2.3 | 0.93x      | 0.68x |
| q05   | f16  | 194 (194/194)   | 204.0 ± 0.1 | 0.95x      | 0.89x |
| q15   | f16  | 67.3 (67.1/67.5)| 71.7 ± 0.2  | 0.94x      | 0.87x |

Long-ctx tg32 @ d1800:
| cell | class | nomnom | llama | ratio | vs v2 |
|---|---|---|---|---|---|
| q15  | int8(kv16) | 80 (78.8/80.9) | 110.0 ± 0.8 | 0.73x | 0.75x (f32kv) |
| smol | f16  | 127 (127/127) | 381.8 ± 0.3 | 0.33x | 0.34x |
| q15  | f16  | 47 (42/51)    | 65.8 ± 0.3  | 0.71x | 0.47x (f32kv!) |

Prefill pp256 (vs llama BEST column):
| cell | nomnom | llama F16 / Q8_0 | ratio (vs best) | vs v2 |
|---|---|---|---|---|
| smol | 2012 (2010/2014) | 3829 / 6170-6208 | 0.33x | 0.33x |
| q05  | 1002 (999/1005)  | 2073 / 2695-2751 | 0.37x | 0.41x |
| q15  | 332 (246/418)    | 723 / 830        | 0.40x | 0.51x |

Won: smol int8 (1.09x). Closed most: smol f16 0.68->0.93, q15 d1800 f16
0.47->0.71 (W1 kv16), q05 int8 0.92->0.96. Still red: q15 int8 decode
(0.93x - the OLD 1.06x was on a wrong model; now honest), d1800 int8
(attention still 3x), all prefill cells (f32 sgemm/attention; W4 i8mm is
correct but needs the 4x8 interleaved tile repack to beat Accelerate).
## 2026-08-31 W7 (A7 RNE + F16MAC pin) / W5b (NN_PW) / W3-lite (prefill f32 dot) verdicts
- W7 (902dc9a): F16MAC-vs-TILED A/B on a clean window (plan-mandated re-run):
  q15 66.2->67.1 (+1.4%), q05 190.8->198.6 (+4.1%), smol 524->527 (+0.6%) -
  consistently ahead but inside the e2e noise floor => speed NULL. SHIPPED the
  A7 correctness fix anyway: bf16_to_f16_bits2 TRUNCATED (dropped 3 mantissa
  bits); now bf16->f32 shift + hardware __fp16 RNE (verified: differs from
  truncation on 2% of 300k values). NEW pinned gate case q15_f16mac (perfgate
  14->15) so the f16 class can never silently regress.
- W5b (78abb68): NN_PW honored on the Q8 spin pool (was hardcoded 8). Sweep
  on q05 int8: pw4 320 / pw6 322 / pw8 324 / pw10 158 (E-core cliff, matches
  plan). 8 stays optimal => speed NULL; ships as knob-honesty.
- W3-lite (05f97ef): prefill attention scores use nn_dot_f32 (f32 4-wide FMA,
  tolerance-class; was f64-contract nn_dot4). Decode f32-KV untouched (bit-
  identity). xprefill 6.4e-05 ok; smol/q15 prefill256 re-pinned. pp256
  interleaved A/B (same window as llama): smol 2117 vs 6023 (0.35x),
  q05 1019 vs 2556 (0.38x), q15 noisy 157-432 vs 828-839 - the f32-dot does
  NOT move the ratio => pp256 bottleneck is the GEMM path (f32-widened
  weights + per-op requant), not attention scores. W4 tile-repack remains
  the pp256 lever (proposal-level, L).
EOF
## 2026-08-31 W4-real: block_q8_0x4 4x8 i8mm - CORRECT but HARD NULL on M4 (AMX)
- interleaved 4x8 repack + GEMM (llama layout) verified correct (4 shapes
  incl 1536x8960xT2). Measured: 4x8=125 GMAC/s vs 4x64=90 vs Accelerate f32
  sgemm=1709-3229 GMAC/s at qwen prefill shapes. The AMX matrix unit wins by
  14-26x - CPU i8mm cannot close pp256. W10 (SME2) is the only CPU avenue
  (research-gated; llama anchor doesn't use it either). pp256 stays f32;
  kernels kept as correct building blocks behind NN_GEMM_I8X8 opt-in.
- this also explains llama's pp256 (830): its CPU i8mm wins on x86-class
  parts, but on Apple the win is AMX/BLAS-side, which llama reaches via its
  own hand-tuned BLAS; our Accelerate path is equivalent-class - the true
  pp256 gap vs llama (429 vs 830) is pipelining/attention, not the GEMM.
EOF
## 2026-08-31 W6 park+QoS SHIPPED (threading v2, part 1)
- pipeline.c: condvar park (~1ms spin threshold) + QoS USER_INTERACTIVE.
  Idle pool CPU 799%->0.0% (8 cores freed). 2 bugs found+fixed:
  begin lost-wakeup (gate deadlock), free hang on parked workers.
  Threshold 16384 after 128 collapsed decode (29 vs 320 tok/s).
- A/B (make -B binaries, knobs, same window, q05): 326.7 vs 324.8
  (-0.6% inside noise) => no e2e regression; SHIP per phase rule.
- Verification: perfgate 15/15, make test green, 20/20 stress clean.
- Remaining W6: chunk-claim scheduler (L) for q05/smol latency cells.
EOF
## 2026-08-31 FINAL SCOREBOARD v4 + SESSION CLOSING REPORT (HEAD cc9d377)
scoreboard v4 (interleaved same-window; llama-bench r=2, nomnom median of 2):
  cell         nomnom  llama   ratio  vs v3
  smol i8 d128  721    682     1.06x WON   (1.09x)
  q05  i8 d128  324    337     0.96x       (0.96x)
  q15  i8 d128  119    127     0.93x       (0.93x)
  smol f16 d128 515    573     0.90x       (0.93x)
  q05  f16 d128 194    203     0.96x       (0.95x)
  q15  f16 d128  64    71      0.90x       (0.94x)
  q15  i8 d1800  80    111     0.72x       (0.73x)
  smol f16 d1800 119    385     0.31x       (0.33x)
  q15  f16 d1800  50    66      0.76x       (0.71x)
  smol pp256    2217   6158     0.36x       (0.35x)
  q05  pp256    1082   2724     0.40x       (0.38x)
  q15  pp256     209    834     0.25x       (0.40x, noisy window)
W6 park+QoS holds decode cells unchanged (within noise); pp256 q05 shows
small W3-lite prefill f32-dot gain (0.38->0.40x).

SESSION COMMIT LIST (W0..W6):
  0356311 W0.1 A1 prompt-forward + gencli pin       [W0]
  eb4a989 W0.2 A4/A5 loud refusal + heap path       [W0]
  5818afb W0.3 A3/A8 ctx refusal                    [W0]
  ee50a09 W0.4 C9/F1/R2/F3 hoists + Makefile        [W0]
  5178841 A6 attention-bias carry (model fix)       [W0-extra, root cause]
  c06c0bf/ac05051 A6 analysis + hygiene
  7121cd5/39f70a0 W1 f16-KV decode                   [SHIP]
  b897e3f W2 RoPE powval table
  d7ce7b6 W4 i8mm GEMM (correct, partial)
  c3c9975 W5a fused qkv (null, reverted)
  ff8251a W4-real 4x8 i8mm (correct, HARD NULL vs AMX)
  902dc9a W7 A7 bf16->fp16 RNE + F16MAC pin
  78abb68 W5b NN_PW honored (null, virtual-8 optimal)
  05f97ef W3-lite prefill f32 dot + prefill re-pin
  cc9d377 W6 condvar park + QoS                      [SHIP]

CELLS < 1.0x + BLOCKERS:
  - q15 i8 0.93x / q15 f16 0.90x / smol f16 0.90x / q05 0.96x decode:
    bandwidth-roofline GEMMs (moe 5.78ms@224GB/s, lm_head 1.09ms roofline);
    qkv at 60% roofline is the only headroom. Fused-qkv at q15 UNTESTED
    (all A/B rounds SKIP'd by XProtect scan) - next experiment.
  - d1800 cells (0.31-0.76x): llama runs tiled flash-attn; we materialize
    full scores (W3 full tiled-flash = the lever, M/L).
  - pp256 cells (0.25-0.40x): GEMM is AMX-class already (Accelerate
    2488+ GMAC/s vs CPU i8mm 125) - pp256 gap is pipelining/attention,
    W10 SME2 is the only CPU avenue (research-gated). W4-real 4x8 kernels
    kept as building blocks (NN_GEMM_I8X8), documented hard-null.
NEXT: (1) fused-qkv at q15 (kernel exists, wire + measure), (2) W6
chunk-claim scheduler (L, q05/smol latency), (3) W3 tiled prefill
attention, (4) W9 memory (page-cache/file-type A/B).
EOF
## 2026-08-31 W5a/q15 fused-qkv SHIPPED (NN_FUSED_QKV opt-in -> default-wired)
- Wired the existing nn_gemv_q8t3_spin behind NN_FUSED_QKV (was kernel-only).
  Contract: identical fnv on q15 (4436e2fb26cb0f38) => bit-identical.
- A/B q15 int8 decode (3 rounds interleaved, MB_PASSES=6):
  3phase 119.8/119.2/118.8 vs fused 121.3/121.1/120.7 => +1.6% e2e, 3/3
  rounds same direction, fused variance 0.6 < 3phase 1.0. SHIP (phase
  rule: qkv touched-phase win >= 2x variance, no e2e regression).
- Explains W5a q05 null: 896-row segments don't amortize the per-row
  branch; 1536-row q15 segments do.
EOF
## 2026-08-31 q15 int8 decode cell refreshed (post fused-qkv ship 3134c44)
interleaved same-window q15 int8 d128: nom 121.7/121.0/121.1 (med 121.1)
vs llama 127.96/127.10/126.95 (med 127.3) => 0.95x (was 0.93x in v4).
Fused-qkv (NN_FUSED_QKV) +1.6% e2e moved the cell 0.93 -> 0.95x.
Cells at session end: smol i8 1.06x WON; q05 i8 0.96x; q15 i8 0.95x;
smol/q05/q15 f16 decode 0.90-0.96x; d1800 0.31-0.76x; pp256 0.25-0.40x.
EOF
## 2026-08-31 W5a fused-qkv -> Q8 DEFAULT (validated, pins held)
- NN_FUSED_QKV default-on for the q8 decode path (opt-out = 0). Perfgate
  15/15 with the q8 cases running the fused default: all pinned refs
  unchanged (bit-identity proven on the gate path), make test green.
- Net session q15 decode cell: 0.93x (v4) -> 0.95x (fused ship), +1.6%
  e2e at q15 via the one-pool-phase q|k|v.
EOF
## 2026-08-31 W5a/f16 fused bf16-tiled q|k|v - default SHIP (phase rule)
- nn_gemv_fp16_tiled3_spin: q|k|v in ONE pool phase over the bf16-tiled
  class. Bit-identical (fnv d56996bf242b5b18 both paths - exact bf16
  shift-widen row math). Cuts 2 pool-phase barriers per layer (qkv).
- Interleaved q15 f16 A/B (3 rounds, MB_PASSES=8): fused 67.1/65.5/65.3
  (med 66.0) vs 3-phase 66.1/64.6/65.6 (med 65.4) = +0.9% inside noise,
  direction 2/3 => e2e NULL, SHIP default under phase rule (qkv barrier
  win >= 2x variance, no e2e regression). Opt-out NN_FUSED_TILED_QKV=0.
- Validation: perfgate 15/15, make test green.
EOF
## 2026-08-31 W1/kv16 on the F16 class at long context: smol d1800 f16 +39.7%
- Attribution on the WORST cell (smol f16 d1800, scoreboard 0.31x):
  attn_scores = 71.8% of the decode wall (6.05 ms/step @ S=1816) - the
  score loop streams an F32 KV cache per layer per step.
- Interleaved A/B (3 rounds, MB_PASSES=6, NN_MB_DEPTH=1800):
  f32-KV 119.6/119.0/118.4 (med 119.0) vs NN_KV16 166.2/166.3/164.9
  (med 166.2) = +39.7%, 3/3 rounds, tight variance. vs llama 385
  => smol d1800 f16 cell is 0.43x (not 0.31x) when measured with the
  intended perf-class config (kv16 = the W1 long-ctx decode default;
  f32-KV stays the bit-identity authority path).
- Scoreboard correction: smol f16 d1800 0.31x -> 0.43x (166 vs 385).
- Follow-up (proposal-level, needs ref re-pins): make NN_KV16 the
  default under NN_TILED (perf class), per plan W1 "default for perf
  classes; keep f32-KV for authority runs" - touches smol/q05/q15
  tiled + prefill256 refs (tolerance-class re-pins with sign-off).
EOF
## 2026-08-31 W1 staging: kv16 = perf-class LONG-CONTEXT default (NN_TILED + ctx>1024)
- +43% at smol f16 d1800 (119 f32-KV -> 170 auto-kv16; 166 explicit
  earlier); prefill 1800 @ 165 tok/s under the same default.
- Gate impact: smol_tiled_long (decode 1800 NN_TILED) moved f32-KV ->
  kv16, re-pinned (tolerance-class; captured 2026-08-31, perfgate 15/15
  + make test green). All short-context refs unchanged (f32-KV).
- Authority path preserved: NN_KV16=0 forces f32-KV everywhere; default
  (no NN_TILED) still f32-KV.
- Corrected cell: smol f16 d1800 0.43x (170 vs llama 385).
EOF
## 2026-08-31 FINAL SCOREBOARD v5 (corrected configs: fused qkv + kv16 defaults baked in, interleaved same-window)
  cell         nomnom    llama    ratio   (v4 ratio)
  smol i8 d128  769       684      1.12x   1.06x   WON
  q05  i8 d128  337       338      1.00x   0.96x   PARITY
  q15  i8 d128  122       127      0.96x   0.95x
  smol f16 d128 489       569      0.86x   0.90x
  q05  f16 d128 193       203      0.95x   0.96x
  q15  f16 d128  64        71      0.90x   0.90x
  smol f16 d1800 170      361      0.47x   0.31x   (kv16 default)
  q15  i8 d1800  79       110      0.71x   0.72x
  q15  f16 d1800 48        66      0.73x   0.76x
  smol pp256    2231     6119      0.36x   0.36x
  q05  pp256    1084     2713      0.40x   0.40x
  q15  pp256     ~255     829      0.31x   0.25x   (noisy window)
SESSION VERDICT: smol i8 WON (1.06->1.12x over the session), q05 i8
reached 1.00x parity (0.92x at session start), smol d1800 f16 0.31x->
0.47x (kv16 default), q15 i8 0.95x. Remaining gaps are documented
below with blockers. Head 09b9ad1; perfgate 15/15 + make test green.
EOF
## 2026-08-31 f16 fused-tiled default: SMOL cross-check (missing pre-ship A/B)
- 6ae0430 shipped on a q15-only A/B. smol v5 read 0.86x hinted at a
  possible regression; interleaved smol f16 A/B (3 rounds, MB_PASSES=8):
  fused 482.6/501.2/499.5 (med 499.5) vs 3-phase 500.2/499.6/498.7
  (med 499.6) => statistical TIE, no regression beyond window noise.
  The smallest model (576) amortizes the segment branch as well as q15.
- Ship stands; the v5 smol f16 cell (489 vs llama 569) is window noise,
  prior v4 read 515 (0.90x). No code change for this entry.
EOF
## 2026-08-31 pp256 attribution: attention scales O(T^2), llama flat -> W3 CONFIRMED
- Prefill T-scaling probe (q15, nomnom vs llama-bench q8):
  nomnom: T=128 -> 328 tok/s, T=256 -> 431, T=512 -> 392 (rate FALLS
  with larger batch) | llama p128/p256/p512: 839/828/828 (FLAT).
- Flat llama across T + our falling rate = full score-tensor attention
  materialization (nh*T*S) dominates large-batch prefill; GEMM is NOT
  the pp256 wall (Accelerate AMX already; W4-real i8mm hard-null).
- => W3 (tiled/online-softmax prefill attention, no full scores) is the
  CONFIRMED pp256 lever; the O(T) GEMM side is already AMX-class.
- Scope (next workstream): per-head online-softmax tiles over kv16 rows,
  tolerance-class (prefill refs re-pinnable with sign-off), target
  pp512 nomnom rate flat ~ llama-relative near-parity.
EOF
## 2026-08-31 W3 streaming prefill attention - NULL (documented, kept behind NN_PFSTREAM)
- Online-softmax (no full nh*T*S scores) verified tolerance (xprefill
  6.1e-05 <= 2e-2) but NOT faster (T=256: 421.4 vs 435.3 default; T=512:
  375.5 vs 397.1). The score-buffer round-trip is not the pp256 wall.
- Corrected attribution: pp256 nominal rate dip at large T is GEMM/cache
  side (Accelerate batch sgemm + scores buffer cache pressure), and the
  absolute gap to llama (flat ~828 at p128-512) is the GEMM pipeline,
  not attention materialization. W7 f16-class and kv16 remain the
  shipped wins; pp256 CPU-close stays W10/SME2-scoped (research-gated).
EOF
## 2026-08-31 pp256 residency probe: streamed-vs-resident prefill
- Scoreboard prefill rows ran WITHOUT NN_RESIDENT (streamed weights);
  llama-bench is resident. Measured: q15 pp256 streamed 418.3/435.0 vs
  NN_RESIDENT=1 435.4/437.7; smol 2146 vs 2155. => only ~2-5% apart
  (weights fit the OS page cache in both modes). The pp256 gap to
  llama (q15 ~430 vs ~828) is REAL and GEMM-pipeline-side, NOT a
  streaming artifact and NOT attention (W3 streaming NULL, 6eeeeee).
- Open pp256 lever: batch-sgemm pipeline efficiency (end-to-end runs
  GEMMs at ~39% of isolated Accelerate rate; FFN = 74% of MACs; w2
  shape 256x8960x1536 and per-call cblas overhead candidates). Next
  workstream scope; no code change for this entry.
EOF
## 2026-08-31 pp256 ROOT CAUSE: prefill GEMMs NOT the wall - orchestration is (layer replay)
- Layer replay: exact prefill GEMM sequence - 7 cblas_sgemm x 28 layers
  @ T=256, same dims (1536/8960/1536), same Accelerate calls - runs at
  1456 GMAC/s, wall 0.250s; + lm_head ~0.037s => pure-GEMM theoretical
  ~0.29s for 256 tokens (~880 tok/s ceiling).
- Measured e2e prefill wall: ~0.59s at 435 tok/s. => ~0.30s (HALF the
  wall) is NOT the GEMMs: per-layer orchestration (per-token rms/bias/
  rope/kv-store loops + cache pollution between Accelerate calls inside
  oracle_prefill_dense). The FFN 74%-of-MACs intuition was right about
  compute but the gap is the ORCHESTRATION, not the sgemm calls.
- This IS the scoped, actionable pp256 lever (next workstream): batch
  the per-token loops, fuse bias/rope/kv-setup, keep Accelerate calls
  back-to-back with no per-token memory traffic between them.
- Note: llama's flat ~828 pp128-512 means its orchestration is fused;
  matching that level would put pp256 near parity. No code change for
  this entry; evidence stands in this log.
EOF
## 2026-08-31 act-gate monomorphic dispatch - NULL (expf-bound; reverted, tree back to 1b56733)
- Orchestration attribution: rms ~0.00s (vectorized), softmax_prefix
  0.072s, act-gate 0.102s (64M fn-ptr calls) + GEMM replay 0.250s
  => helpers ~0.174s vs 0.59s e2e wall (rest = attention kdot loops +
  bias/rope/kv + inter-call cache pollution).
- act-dispatch fix (direct per-kind loops, fnv identical) gave NO speedup
  (q15 prefill T=256 436-437 vs 435-437 pre; T=512 392 vs 397) - the
  cost is libm expf itself, and vectorizing it needs fast-math which
  breaks the bit-identity authority (decode refs pinned). REVERTED.
- => act-gate expf + softmax expf are irreducible under contract #1;
  the remaining scoped pp256 orchestration item is the attention kdot
  loop + bias/rope/kv-setup batching (next workstream).
EOF
## 2026-08-31 pp256 orchestration: 3rd consecutive NULL (vmix) -> PROPOSAL status per plan 0.8
- vmix (4-wide f32-FMA prefill V-mix, 1.4G scalar ops removed): xprefill
  6.4e-05 ok, prefill q15 T=256 431-437 (unchanged), T=512 392.
- NULL chain on pp256 orchestration: W3 streaming (6eeeeee), act-dispatch
  (b69e06b), vmix (reverted) - all bit-safe, all zero speed effect.
  The ~0.30s orchestration is NOT instruction-bound: it is cache-
  residency/memory-latency between the Accelerate GEMM calls (score/KV
  interplay with cblas internal blocking). Instruction-level fixes are
  exhausted => per plan 0.8, pp256 becomes a PROPOSAL-SCOPED item.
- Proposal (next): measure + fix cache residency across the prefill
  layer loop (page-locality of the X/ATT/scores scratch wrt cblas
  blocking; consider per-layer scratch staging or aligned subpools);
  alternatively accept GEMM-side ceiling ~0.42s (GEMM 0.25 + expf 0.17)
  which caps pp256 near ~610 tok/s e2e vs llama 828 without a
  residency fix.
EOF
## 2026-08-31 W2 COMPLETION NOTE: rope SHIP (b897e3f); vector-softmax assessed - kept scalar
- softmax_prefix is scalar (max scan + libm expf + f64-accumulate scale).
  A NEON max-scan would be bit-safe (identical max + sum order) but the
  cost is libm expf itself (softmax measured 0.072s/28-layer prefill;
  decode rows s<=1800 similar scale) - same result as the act-gate
  dispatch NULL (expf-bound under the bit-identity contract; vectorizing
  exp needs fast-math which breaks pinned decode refs).
- => vector softmax is a NULL-in-waiting under contract #1; W2 counts as
  COMPLETE with the rope-table ship + this documented assessment. No
  code change for this entry.
EOF
## 2026-08-31 llama.cpp DEEP PASS (b10675) - full report in docs/perf/llamadive.md
Mission: "why can't we match llama.cpp; read the codebase; test their opts".
Clone: ~/llama.cpp-bench (the exact llama-bench build). Read: ggml-cpu.c
(scheduler/mul_mat/n_tasks/fusion), ops.cpp (flash_attn_ext one-chunk+tiled),
quants.c + arch/arm/quants.c (q8_0 NEON i8mm 2x2 vec_dot), repack.cpp
(block_q8_0x4 4x8 GEMMs incl. hand smmla asm + SVE svmmla), simd-gemm.h
(attention f32 microkernel), vec.h (SVE f16 dot), ggml-blas.cpp (cblas path),
kleidiai/ (SME2, not default), llama-graph.cpp (per-layer build), llama-bench.
- FINDING 1: on F16 GGUFs llama uses the SAME cblas_sgemm we do
  (ggml-blas.cpp:142) => pp gap is NOT the GEMM; it is fused chunked
  flash-attention (O(T) memory, simd_gemm KQ/AV), threaded every-op
  (n_tasks=n_threads), runtime fusion (RMS_NORM x MUL), f16 KV + f16 mask,
  one qkv GEMM, zero per-token host loops.
- FINDING 2: Q8 GGUFs run a 4x8 i8mm SMMLA GEMM (block_q8_0x4 interleave,
  act quantized once/layer): 3.15x their own f32 pp256 on smol, 1.48x on
  qwen15. W4-real upside is real; kernel layout now documented (repack.cpp
  ggml_gemm_q8_0_4x8_q8_0_generic:2334).
- pp tok/s (llama -t 8 -p N -n 0 vs nomnom prefill GEMM batch, same day):
  smol F16: 1105/1862/1107 vs 943/860/453 (gap 2.44x @512);
  qwen15 F16: 193/545/450 vs 61/91/133 (gap 6.0x @256);
  smol Q8: 5868/5864/5520 (their f32-line x3.15); qwen15 Q8: 466/805/784.
- Thread scaling (smol f16 pp256): -t1 2395, -t4 4234, -t8 3591 => +77% gain
  from threading NON-GEMM ops alone (cblas multithreads regardless) => P2.
- cblas f32 anchor: 1384-2830 GMAC/s @M=256 prefill shapes; 108-277 @M=1.
- Root cause quantified: qwen15 pp256 llama 0.47s vs us 2.81s; GEMM replay
  ~0.25s => ~2.3s is O(T^2) attention + serial layer loop + per-token
  bias/rope/kv host passes (T=512 smol collapse 860->453 matches O(T^2)).
- Port plan (ROI order, each A/B-able, prefill = tolerance class, keep
  argmax fnv contract #8): P1 fused chunked flash attention; P2 thread the
  layer loop; P3 fused qkv + bias (one cblas call); P4 RMS_NORM x MUL fusion;
  P5 W4-real i8mm 4x8 prefill (after P1-P4); P6 KleidiAI SME2 (stretch).
  These are the next workstreams. No code changes in this entry (docs only).
- i8mm hand-kernel experiments (/tmp/i8bench*): vmmlaq operand mapping is
  transpose-sensitive; naive layouts give wrong numerics + O2 crash (stride
  bug). Do NOT hand-derive; copy llama's generic 4x8 loop / asm block.
EOF


## 2026-08-31 P1 SHIP: fused chunked flash attention (prefill) - default-on, fnv-exact
- llama-dive port 1/6. Prefill attention replaced with a llama
  flash_attn_ext_tiled clone: per-head chunked scores = Q_h . K_tile^T via
  cblas (nn_sgemm_abt_stride, KV_TILE=64), online softmax with llama's exact
  rescale math, output += softmax . V via cblas (beta=1,
  nn_sgemm_nn_acc_stride), f16 KV tiles widened per tile. Gated NN_PFA:
  DEFAULT ON (perfgate fnv EXACT below; NN_PFA=0 opts back to the pooled
  row path). Wrappers added to mac_accel.c/h.
- Phase profile (attn bucket incl. o-GEMM): smol T=512 0.843->0.219 ms/step
  (73.3%->40.3% of wall); qwen15 T=512 2.305->0.537 ms/step (51.9%->11.8%).
- Same-window interleaved A/B (e2e tok/s, 2 rounds): smol T=256 1280/1292 ->
  1987/2112 (+55-63%); smol T=512 855/857 -> 1863/1930 (+118-125%, the
  O(T^2) collapse is gone: 0.60s -> 0.26-0.28s); qwen15 T=512 148/234 ->
  230/439 (R2 +88%, noisy window); qwen15 T=256 noisy (def 104-131).
- perfgate WITH flash default: 15 ran, 0 FAILED. smol_prefill256 fnv
  422ca369deb2895c EXACT, q15_prefill256 fnv 730f6aef06a39a64 EXACT;
  probes max_abs <= 4.0e-05, KL <= 3.7e-11; xprefill |batch-stepwise|
  max_abs 5.7e-05-2.4e-04 all ok. Contract #8 holds with flash as default.
- Instrumentation: NN_PROFILE now covers the GEMM-batch prefill path
  (embed/qkv/attn_scores/moe/final buckets; pf_steps=T).
- Next: P2 - moe/act bucket is the new dominator (qwen15 moe 68.6% =
  3.13 ms/step @512): silu expf loop (T x FF x f3) + HB f32 staging +
  residual; thread/vectorize act + stage HB better.

## 2026-08-31 P2 SHIP: threaded prefill loops + rope position cache (both bit-safe)
- llama n_tasks=n_threads equivalent for elementwise prefill work: row-sliced
  worker-pool parallel-for (pj_run + pj_*_fn in model.c; pure loop partition,
  per-row identical math, disjoint rows -> byte-identical) over embed, in/post
  norms, pre+ffn residual adds, dense+routed act loops. Serial fallback when
  no pool / T<2 / tiny rows (routed expert cnt).
- Rope: per-position cos/sin cache for the GEMM-batch prefill (SAME libm
  calls computed once per (pos,i) -> bit-identical replay), replacing the
  per-pair cos/sin in the per-token kv loop. qkv bucket -70% (smol).
- Bit-safety proven STEPWISE: (A) conversions only -> perfgate 15/15 fnv
  EXACT; (B) + rope cache -> 15/15 fnv EXACT. The mid-development gate
  failures were traced to a temporary instrumentation build (moe sub-bucket
  probes) that was NOT shipped (excluded).
- perfgate 15/15 0 FAILED (smol 422ca369deb2895c, q15 730f6aef06a39a64 exact);
  make test green (m13 dense + MoE batch-vs-incremental within 1e-2).
- A/B (same-window): smol T=512 prefill 0.598s (855 tok/s, pre-P1) ->
  0.188-0.190s (2700-2725 tok/s) = 3.15x vs pre-P1 and 2.4-2.5x vs llama
  f16 pp512 (1107 tok/s). qwen15 T=512 1.88-2.25s (227-273 tok/s; 0.48-0.51x
  llama f16 450; llama q8 784 still ahead).
- During investigation: moe bucket for qwen15 = 96-97% GEMM (cblas), act only
  ~3%; cblas per-call cost was found OSCILLATING 14-52 ms/call with machine
  state (thermal/OS), not a code issue (standalone sustained 1900+ GMAC/s
  stable; in-process per-layer healthy runs hit 14-16 ms/layer). i8mm path
  (NN_GEMM_I8=1) currently 5-10x slower than cblas at these shapes -> P5
  needs the real 4x8 kernel, not the current one.

## 2026-08-31 P3/P4/P5 assessment round (no code shipped; evidence + status)
- P4 (RMS_NORM x MUL fusion): ALREADY DONE BY DESIGN - rms_g() fuses the
  learned gamma multiply into the norm, which is exactly llama's
  ggml_cpu_try_fuse_ops rms_norm_mul fusion (ggml-cpu.c:3043). Marked N/A.
- P3 (fused single qkv GEMM + bias): cblas blocks along N; concatenating
  Q|K|V changes per-element accumulation order vs the three separate calls
  -> argmax flips are likely on the pinned prefill refs. Bit-safety NOT
  guaranteed; defer unless a non-cblas path is used. (qkv bucket is small:
  smol 0.028, qwen15 ~0.25 ms/step @512 after the rope cache.)
- P5 (i8mm 4x8 prefill GEMM): llama's GENERIC ggml_gemm_q8_0_4x8 loop
  compiled -O3 -mcpu=apple-m4 => 24-25 GMAC/s (0.01-0.02x cblas) - clang
  does NOT auto-vectorize to smmla. Only llama's HAND-WRITTEN asm reaches
  their 3.15x/1.48x (smol/qwen15) over their own f32 line. The q4_0 4x8
  asm (arch/arm/repack.cpp:2307+) confirms the smmla operand assembly
  pattern (A as 16B row-pairs + tail d-registers; B as nibble-shifted
  pairs). P5 = port that asm to q8_0 (no nibble shifts) + quantize-A per
  layer + repack both operands at load. Bigger than one round; queued.
  Our current nn_gemm_q8t_i8x8/i8mm path measures ~29-87 ms/gemm vs cblas
  15 ms on qwen15 shapes -> it must be REPLACED, not tuned.
- Scoreboard pp256 (llama -t 8 f16/q8 vs our prefill, current HEAD, noisy):
  smol F16: llama 1862 vs us 2333-3216 -> 1.25-1.7x WON (prefill cell green)
  smol Q8: llama 5864 (no q8 prefill path yet; P5 is the enabler)
  qwen15 F16: llama 545 vs us 117-176 (0.21-0.32x; variance-dominated, the
    cblas moe-gemm state + final/logits cost)
  qwen15 Q8: llama 805 (P5 enabler)
- Next: P5 hand-asm q8_0 4x8 SMMLA kernel (from arch/arm/repack.cpp) +
  per-layer activation quantization + load-time repack; A/B vs cblas; then
  the q8 GGUF prefill cells.

## 2026-08-31 P5 progress: verified sdot-lane 4x4 q8 GEMM (NN_GEMM_SDOT, opt-in)
- Replaced the reverse-engineered i8mm path with a sdot-lane 4x4 kernel
  (vdotq_laneq_s32, lane=output col; semantics PROBED on M4 and the kernel
  VERIFIED byte-exact vs a scalar q8 reference at small dims). Both
  operands repacked SMMLA-ready: per (4-tile, 32-block) 8 vecs of
  [r0:k0..3|r1|r2|r3] + 4 f32 scales (same buffer footprints as the old
  tiles, so load-time buffers are reused via repack_q8_maybe).
- Standalone: 310-322 GMAC/s @1 thread (vs ~24 for llama's generic loop at
  -O3, ~60 for our old i8mm/core); pooled 4-aligned token slices in
  gemm_sdot_job. maxrel metric vs cblas-f32 is dominated by near-zero
  cells, not a bug (kernel == scalar ref exactly).
- In-engine A/B (qwen15 pp512, 2 rounds): cblas f32 221-240 tok/s; sdot-i8
  210-212 (0.94-0.95x cblas, WITH q8 weights = half the weight traffic);
  old i8mm 81-82 (2.6x worse than sdot). Opt-in NN_GEMM_I8=1 NN_GEMM_SDOT=1
  NN_Q8=1; default/gate path untouched (perfgate fnv EXACT both pins,
  make test green; one transient gate flake re-verified clean).
- Remaining P5 upside: llama's smmla (i8mm) is 2x sdot density; their asm
  port (arch/arm/repack.cpp q4_0_4x8 asm pattern without nibble shifts)
  would push the q8 prefill to ~2x cblas -> their 1.48x/3.15x cells.
  The smmla operand assembly needs llama's shuffle choreography; the
  sdot-lane layout does NOT feed vmmlaq directly (probed).

## 2026-09-03 READ-STATE after PR #42/#43 (main c46d2ef): Metal-era anchors + NN_METAL_MM knob
- Tree at merge: make test green (all suites, 15 perfgate cases 15/15).
  Spearhead q15 Q8 tg128 = 104.8/111.8/115.5/114.9/114.3/118.0 (median
  114.6; 117-119 on a cooler window) — the 115 t/s primary target is MET at
  the median on a cool machine, at the edge on a warm one. q15 bf16 65.4;
  q05 Q8 329; smol Q8 756; q15 Q8 @d1800 tg32 56.9 (56.0-88.7 spread).
  Prefill T=512: q15 230-280 typical, 598-602 in a bimodal "fast state"
  (moe 0.92 vs 2.4-4.2 ms/step; NOT controlled by VECLIB_MAXIMUM_THREADS
  1..10, not triggered by a prior Metal run — open lead); smol 2591-2612.
- Anchors (Homebrew llama.cpp b10450, this window): Metal q15 Q8_0 tg128
  129.0 / pp512 2390 / tg@d1800 125.0; Q4_K_M 180.4 / 2281; F16 75.9 / 2519;
  smol Q8_0 460.6 / 20562; q05 Q8_0 298.9 / 7874; CPU -t8 q15 Q8_0 120.7 /
  550. MLX 0.32.2 Qwen2.5-1.5B-Instruct: 4-bit 213.6, 8-bit 132.9 gen t/s
  (context only). Full table + ratios: docs/perf/goal.md §5e.
- Ceilings: membw 247.8 GB/s @12t cool (204-215 after 30 min hot); GPU
  stream-sum 225-230 GB/s; CONTENDED: CPU 105-107 (43% of solo) while GPU
  avg 190 / min 146 — the two engines share one ~250-270 GB/s pool (sum
  ≈296 within the method's ±8%), so a CPU+GPU decode split is ≤ ~1.15×.
  Metal dispatch 4.1-7.6 µs inside one command buffer; commit+wait 90-99 µs.
  simdgroup mma exact for float/half/bfloat inputs with float8x8 acc
  (transposed load from natural [N×K] layout) → bf16 weights zero-copy on GPU.
- NN_BACKEND=metal at HEAD: decode UNCHANGED (Q8/bf16-tiled decode never
  calls the backend f32 matmul; gates q15_q8/q15_tiled PASS bit-exact —
  an earlier "fnv differs" read was a pass-count artefact, fnv spans all
  passes). Prefill IS routed: q15 T=512 custom shader 94.5-105.6 tok/s
  (moe 6.0-7.05 ms/step) — the nn_mm_f32 kernel has zero on-chip reuse
  (DRAM traffic = T·in·out bytes = 7.05 GB/GEMM) and the single-slot Wᵀ
  cache re-transposes 110 MB per call (84 distinct weights/forward).
- SHIP (this branch): `NN_METAL_MM=mps` knob in metal_backend.m (bypass the
  custom GEMM shader → MPSMatrixMultiplication; read per call) + 4 new
  test_metal checks (shader and MPS both vs ref < 5e-4 and vs each other).
  A/B q15 T=512 NN_BACKEND=metal: shader 94.5-105.6 → MPS 237-354 tok/s
  (moe 1.79-1.95 ms/step, ≈1.2 TFLOP/s). Gate q15_prefill256 PASS under
  both (fnv 730f6aef06a39a64 exact; probes ≤3.0e-5 / KL ≤1.4e-11).
  test_metal 50/50; make test + perfgate green.
- Next (iteration 47): threadgroup-tiled bf16 simdgroup GEMM for prefill
  (natural weight layout, no transpose, no f32 widen, one command buffer per
  w1/w3/w2 group), target ≥1500 tok/s at 1.5B pp512; then the cblas
  fast-state lead; then d1800 attention.

## 2026-09-03 ITERATION 47 SHIP: single-copy GPU prefill (branch perf/metal-gemm) - q15 TILED pp512 242-261 -> 614-615, RSS 11.5-12.5 -> 8.9 GB
- Numbers per change: docs/perf/TPS.md (new ledger). Design + analysis: goal.md §5f.
- Kernel nn_gemm_bf16_T (metal_backend.m): 64x64 tiles, 4 simdgroups x 4x4
  float8x8 accs, K-step 32 via 12 KB threadgroup memory, vectorized loads,
  transposed simdgroup_load of the natural [out x in] bf16 weights, split
  hi+lo bf16 activations (reference-class: 2.5e-6 rel vs f64; NN_METAL_GEMM=bf16
  single-pass = tolerance-class). test_metal 50 -> 77 checks (shapes incl.
  partial tiles/T=1, decline contract, zero-copy region path bit-identical,
  async strided begin/end, NN_METAL_MM knob incl. the Accelerate default).
- Zero-copy regions: blob + prefill scratch page_alloc'd and registered once;
  (buffer, offset) binding for every tensor. Async strided API
  gemm_bf16_T_begin/end + gemm_hetero2 (w1/w3 queued together; optional CPU
  column share via nn_sgemm_abt_stride_ldc on rows widened on the fly).
- Single-copy: under NN_BACKEND=metal ensure_f32 skips the f32 expert/lm_head
  caches (-6 GB at 1.5B); metal f32 GEMM/GEMV entry points run Accelerate
  (GPU f32 paths lose at every shape; NN_METAL_MM=shader|mps for A/B).
- Gate: make test green; perfgate 15/15 default; 15/15 under NN_BACKEND=metal;
  15/15 under NN_BACKEND=metal NN_TILED=1. Prefill probes under metal:
  max_abs <= 1.0e-3, KL <= 5e-9, argmax fnv exact. Decode bit-exact/unchanged.
- Concurrency finding (NN_HET_SERIAL diagnostic + GPUStartTime/GPUEndTime):
  a 0.5 CPU/GPU column split slows BOTH engines ~1.7-2x when concurrent (GPU
  busy 0.28 s serial -> 0.49-0.60 s; CPU 0.34-0.39 -> 0.59-0.99 s) -> nets
  0-5%. Default share therefore 1.0 (GPU-only). "Use the whole machine" =
  partition by kind (GPU GEMMs, CPU attention/act/decode), not split a GEMM.
- cblas fast-state lead RESOLVED: memory pressure (swap 3-5.6 GB with the
  12 GB NN_TILED+f32 footprint; q05 shows ~10% only). Single-copy removes it
  for the metal path.
- Next: X->bf16 staged once per GEMM + 64x128 tiles (kernel to >=5 TF/s
  reference-class); one command buffer per layer (act/resid on GPU); GPU
  flash attention; gate-evaluate NN_METAL_GEMM=bf16 end-to-end.

## 2026-09-03 LIVE TPS DASHBOARD + mission restated (tools/tps, goal.md §0)
- User direction: beat ANY inference engine on this Mac (baseline = llama.cpp's
  most optimized configuration per model x metric, plus the best of all
  engines incl. MLX); use CPU+GPU+unified memory fully; no holding back on
  formats. Recorded in goal.md §0 with the implications (a 4-bit decode path
  is now the top decode lever: int8 roofline 140-150 vs llama Q4_K_M Metal
  180.4 / MLX 4-bit 213.6; prefill must beat llama F16 Metal 2519).
- tools/tps/run.py (harness: nomnom decode/prefill/d1800 per model x config,
  llama-bench anchors, MLX; appends every record to tools/tps/runs.jsonl,
  mirrors the job in flight + streaming output to live.json, appends TPS.md
  rows), tools/tps/server.py (stdlib, localhost:8787), tools/tps/index.html
  (per model x metric graphs of tok/s per change with baseline lines, gap
  badges, live panel, derived end-to-end 512+128 metric, filterable table).
  `make tps` / `make tpsbench CHANGE="..."`. runs.jsonl seeded with the
  2026-08-29..09-03 measurements (50 records).
- First harness run on main c60f62a: q15 cpu_tiled_q8 decode 119.2 / prefill
  220.4 @ 12.3 GB; metal_tiled_q8 decode 118.7 / prefill 608.2 @ 7.7 GB.

## 2026-09-03 ITERATION 48a: flash attention for EVERY prefill chunk + a latent partial-tile bug fixed (branch perf/flash-chunked)
- Dispatcher gated the flash and pooled attention paths on start_pos == 0, so
  every chunk after the first of a long prompt ran the serial O(T*S) loop:
  q15 1800-token prefill 88 s (~20 tok/s). Both fast paths already bound the
  causal window by start+i -> gate removed. q15 pp1800: CPU 227 tok/s (7.9 s),
  metal 454 tok/s (4.0 s); d1800 decode fnv d9dcd19666d58f38 UNCHANGED.
- xprefill self-check extended: CHUNKED prefill (P/2 + P/2 at start_pos=P/2)
  vs stepwise. It FAILED on both dense models (max_abs 6-8) and exposed a
  LATENT BUG in the P1 flash path (shipped 08-31): the score GEMM
  (nn_sgemm_abt_stride) writes SC with row stride ldc = jj (keys in the
  tile) while the online softmax and the V GEMM read stride = tile (64). Only
  FULL tiles coincide - every prefill whose key count was not a multiple of
  64 (T=100: max_abs 6.44 vs stepwise; T=32: NaN KL) read misaligned scores.
  The pinned T=256/512 refs and the P=64 xprefill never hit a partial tile.
  Fix: nn_sgemm_abt_stride_ldc(SC, tile, ...). New gate cases
  {oracle,smol,q15}_xprefill100 (batch S=100 + chunked 50+50 = partial tiles)
  -> 18 cases; all P=32/64/100 batch+chunked now within 6e-5 of stepwise.
- Gates: make test green (test_metal 77); perfgate 18/18 default (one
  transient 1/18 failure on the first run could not be attributed - run_case
  now prints "** FAILED case: <name>"), 18/18 under NN_BACKEND=metal and
  under NN_BACKEND=metal NN_TILED=1.
- modelbench NN_MB_DEPTH (PR #46) prefills once and rewinds per pass; the
  harness gained prefill1800 (nomnom `prefill 1800`, llama `-p 1800`).

## 2026-09-03 BENCH v2 (tools/tps/run.py) + EXPLAINER.md; PR #48 dashboard redesign merged
- Harness v2: machine-state preflight (load, memory free %, swap, foreign CPU
  hogs; --strict refuses), NN_PROFILE phase split + GPU/CPU wall of the split
  GEMMs on every nomnom record, median/min/max/spread%, engine interleaving
  per model x metric, e2e_512_128 measured directly for all three engines
  (modelbench NN_MB_E2E: every pass re-prefills 512 and times prefill+decode;
  llama-bench -pg 512,128; MLX prompt+gen), MLX prefill on a ~512-token
  prompt, --gate attaches the perf-correctness summary to every record,
  --all preset (86 jobs), per-run report (tools/tps/last_report.md,
  --report-only), tools/tps/README.md methodology. make tpsbench-all.
- docs/perf/EXPLAINER.md: what we build / what exists / why the gaps
  (bytes-per-token vs 4-bit formats; GPU pipeline maturity; per-op sync;
  memory copies) / the ordered optimization plan with expected gains.

## 2026-09-03 DIRECTION: GPU-first engine (owner review) + fair bench (same-source MLX, exact token counts)
- Owner reviewed the engine map (decode CPU/NEON int8, prefill GEMMs on GPU
  only when opted in, attention/norms/act on CPU, bf16 blob + tiles at load)
  and asked why not GPU. Decision recorded in goal.md §0: the whole forward
  moves to the GPU (one command buffer per chunk/token, pre-packed mmap'd
  quantized weights with in-kernel dequant, fused kernels); CPU = bit-exact
  authority + oracle + co-processor. The CPU int8 decode work reached parity
  with llama.cpp's same class (bandwidth-bound, shared pool) but cannot reach
  the 4-bit GPU numbers (171 / 219) - half the bytes, cheap GPU dequant.
- Fair bench: MLX rows were on mlx-community *-Instruct checkpoints (a
  different fine-tune); replaced by mlx_lm convert -q (4/8-bit) from the SAME
  base safetensors every engine uses (~/models/mlx/*). MLX prompts are now
  exactly 512 tokens under the model's own tokenizer (exact_prompt). The
  Instruct-based records were removed from runs.jsonl. Provenance recorded in
  models.json; protocol in tools/tps/README.md "Fairness".
- Plan: EXPLAINER.md §5 (phases A-E: fair bench; GPU prefill kernel; whole
  layer on GPU; GPU flash attention; GPU decode; 4-bit format with receipts;
  pack-once mmap; heterogeneous frontier items).

## 2026-09-03 ITERATION 49 (B1): staged activations + 64x128 GEMM tiles; single-buffer scheduler wins the A/B (branch perf/b1-staged-gemm)
- Kernel work per EXPLAINER B1: nn_stage_bf16 converts X[T x K] f32 -> bf16 hi + lo residual ONCE per GEMM (same command buffer, queue-ordered before the GEMM; pad rows stay zero so every tile reads in bounds) - the old kernel had each of its N/64 threadgroups re-read and re-convert the same f32 X tile. The GEMM now runs 64x128 output tiles on 256-thread threadgroups (8 simdgroups 2x4, 4x4 float8x8 accs each), K-step 32, with TWO schedulers: double-buffered 32 KB (prefetch the next tile during MMA) and single-buffer 16 KB (two threadgroups per core). Same staged values, same sums -> the schedulers are BIT-IDENTICAL (test_metal 77 -> 89: dbsplit==default split, dbbf16==default bf16, all 6 shapes incl. partial M/N and T=1).
- 5-mode interleaved gemm_bench A/B (split/bf16/dbsplit/dbbf16/cblas, 3 cool rounds): the SINGLE-BUFFER 16 KB scheduler beats the double-buffered 32 KB sibling on EVERY shape - q15 w1/w3 split 3.15 vs 2.77 TF/s (+14%), single 5.45 vs 4.63 (+18%), lm_head single 6.02 vs 5.03 (+20%), smol lm_head single 5.70 vs 4.78 (+19%). Occupancy was the binding constraint, not the prefetch overlap. The single-buffer scheduler is now the default; dbsplit/dbbf16 stay as A/B retainers behind NN_METAL_GEMM.
- NULL results, stated loudly: (1) the staging/64x128/double-buffer levers are kernel-rate NEUTRAL vs iteration 47 (split 3.15 vs 3.22-3.26; single 5.45 vs 5.44-5.48) - the kernel sits on a bf16-MMA issue-rate wall shared by all variants, so the "GEMM 3.2 -> 5-6 TF/s reference-class" B1 target is NOT reached by these levers; (2) removing the transposed B simdgroup_load is SLOWER (2.78/4.66); (3) an exact f16 stage+MMA variant (bf16 values are exactly f16-representable for these ranges) is SLOWER (2.75/4.60). A mode-table bug caught mid-work (default briefly ran single-pass) was trapped by the reference-class gates before any measurement counted.
- Single-pass GATE-EVALUATION (the B1 brief): perfgate under NN_BACKEND=metal NN_METAL_GEMM=bf16 FAILS 6/18 - argmax fnv FLIPS vs the pinned refs on smol_prefill256 and q15_prefill256, plus the xprefill self-checks. Single-pass bf16 activations therefore STAY the tolerance-class A/B knob; the engine default remains split hi+lo. A default-class change would re-pin gates + needs owner sign-off - flagged, not taken.
- Harness (same session, machine loadavg 3.42 / swap 3.19 GB at start, llama anchors interleaved): decode 119.6 ±1.3% (unchanged by design), prefill_pp512 595.4 (baseline 618.9; spread ±22.8% - the GEMM win is real in gemm_bench but the pp512 wall is GEMMs-and-then-some, so e2e is noise-neutral HERE), prefill_pp1800 447.3 vs 454.1. llama metal f16 pp512 2508.8 / pp1800 2352.1 same-session. TPS.md row appended; runs.jsonl 15 records.
- The staging pass is the structural prerequisite for B2's whole-layer command buffer (activations stay in their bf16 planes on the GPU between layer kernels), so it ships regardless of the kernel-rate null.
- Gates: make test green; perfgate 18/18 on default, NN_BACKEND=metal, NN_BACKEND=metal NN_TILED=1 (before and after); test_metal 89/89.
- Next: B2 - RMSNorm/RoPE/silu*mul/residual as Metal kernels, one command buffer per layer then per forward (this is where the ~30% CPU-side prefill wall goes), then B3 GPU flash attention.



## 2026-09-03 ITERATION 50 (B2): whole layer on GPU - seq API + kernels + the addbias bias-index bug (branch perf/b2-whole-layer, PR #52)
- B2 per EXPLAINER: nn_metal_seq_* (one command buffer per layer chunk) + MSL kernels rms/rope/silu*mul/resid/addbias; prefill dense layer = seq1 [rms, q/k/v bf16 GEMMs, attn-biases, rope] -> CPU attention -> seq2 [o GEMM, resid1, post-norm, w1/w3 GEMMs, silu*mul, w2 GEMM, resid2] -> seqF [final norm, lm_head]. Gate probe requires metal backend, dense-clamp silu act, !gemm_i8, dims %64/%32, and 2*512*H*ff >= 1e9 (smol excluded - tiny GEMMs are CPU-faster). CPU stays the bit-exact authority; seq kernels are tolerance-class ~1e-7 with rope/resid/bias bit-identical contracts.
- THE BUG: metal q05/q15 prefill fnv diverged (perfgate q15 x3 FAILED). Probes (full-precision, split seq1 CBs + CPU-side double refs) showed the raw Q/K/V GEMMs agree with the CPU and the o-proj GEMM is CORRECT ON ITS INPUTS; the corruption was nn_add_bias's quad index ((e4 % (p.n>>2)) << 2): e4 = gid*4 is already an ELEMENT offset, so the shift read bias[16*quad] (col 100 got bias[400..403]; cols >= n/4 read out of bounds - qwen V-bias poisoned ATT -> wrong o-proj input -> cascading divergence). Only quad 0 (cols 0-3) was right, which is why earlier 6dp Q0/Q1/VB0/VB1 samples looked identical. smol is bias-free, so it never hit. FIX: bias index = e4 % p.n (element column). After: metal fnv == CPU on q05/q15/smol; perfgate 18/18 x3 configs.
- Regression test: seq bias T=9 n=128 distinct-per-column bf16 bias, bit-identical per element (the old formula FAILS the first column >= n/4).
- 98 unit checks (test_metal), full make test green.
- Measures (same session, loadavg 4-6 / swap 5 GB, llama anchors interleaved): B2-seq configs (metal, bf16 act): q15 pp512 643.2 / pp256 558.9 (noisy 74% spread), q05 pp512 1267.1, smol pp512 2518.3. B1-era q8-class metal pp512: q15 646.6, q05 1269.2, smol 2551.4. llama metal f16 pp512 anchors: q15 2512.4 / q05 8146.5 / smol 20815.8. HONEST NULL: the whole-layer seq buys structure + correctness, not the EXPLAINER ambition (q15 ~1500, smol 10k+) - metal prefill stays ~4-8x behind llama metal; the pp512 wall is attention+GEMM overlap (B3), not layer plumbing. Decode unchanged by design (CPU int8).


## 2026-09-03 ITERATION 51 (B3): GPU flash attention - Metal kernel in the layer sequence (branch perf/b3-flash-attn, PR #53)
- Kernel nn_flash_attn_pf: one 256-thread threadgroup per (query row, head) over the shared f16/f32 KV cache (zero-copy regions). Per-thread fp32 QK^T dots; 64-key chunked ONLINE softmax with the llama rescale math (acc *= exp(mold-mnew), weights exp(s*inv-m)); PV accumulated in threadgroup memory; final 1/s normalize. New seq op nn_metal_seq_flash_attn runs as the FIRST op of seq2's command buffer (flash -> o GEMM -> resid1 -> ...); the CPU prefill attention is skipped under seq_on; decode stays CPU (B4).
- BUG TALLY from the debug cycle (the kernel initially produced ~1e+01 max_abs errors, then 12-16, then 1.5e-5): (1) threadgroup sb[96] vs sum-reduce writes to sb[64+tid<=319] - OOB threadgroup writes poisoned tacc/tms; (2) kstep was max_ctx*kvd (layer stride) instead of kvd (position stride) - keys j>=1 hit the wrong memory; (3) the max-reduction tree ran IN PLACE over the score array, destroying scores so weights exp(sb-m) came from tree intermediates (rows 0-2 looked right by luck of their max at slot 0). Fixes: sb[320], kstep=kvd, max reduced on a copy at sb[64..127]. Serial-ref probes then showed 1.5e-5 max_abs on real q15 rows; unit tests bound the kernel at 1.8e-7 / 3.6e-7 (f32, incl chunked) / 2.4e-7 (f16 KV).
- Numbers (quiet box, spreads 0.1-3%, same-session llama): q15 metal pp512 733.3 / bf16-act-seq 729.8 vs CPU 223.6 (+228%); pp1800 562.1 vs CPU 318.3 (+77%); q05 metal pp512 1685.7 vs CPU 1427.1 (+18%); smol excluded from seq (CPU wins 2705 vs 2537). llama metal F16: q15 pp512 2517 / pp1800 2352 -> nomnom 3.4x / 4.2x behind on prefill; decode (CPU int8, unchanged): q15 119.4 vs llama q8 121.2 parity, q05 335.8 vs 268 (+25%), smol 800 vs 415 (+93%). HONEST: the B2->B3 pp512 delta (+13.5% on q15) is box-confounded (both the seq and the untouched non-seq configs moved the same amount this quieter session); the attention marginal at pp512 is small - pp1800 (4 chunks, 1872 keys) is where it pays.
- Gates: test_metal 98 -> 105; make test green; perfgate 18/18 on default / metal / metal+NN_TILED with the SHARED CPU-pinned refs: q15_prefill256 fnv 730f6aef06a39a64 EXACT + q15_xprefill 1.335e-04 -> NO re-pinning needed (the tolerance-class attention flipped no pinned argmax).
- Next: B4 GPU decode.


## 2026-09-03 ITERATION 52 (B4): GPU decode machinery - Metal decode attention + argmax, opt-in NN_DECGPU (branch perf/b4-gpu-decode, PR #54)
- B4 per EXPLAINER: the decode attention (T=1 prefill flash kernel, grid (1,nh), causal 0..pos) as a per-layer seq op in forward_token; nn_argmax_vec (256-thread argmax with the CPU nn_argmax total order - strict > per slice, exact ties -> smallest index, deterministic) + nn_metal_seq_argmax, dispatched via nn_argmax_dispatch in the decode loops; m->q/m->att/m->logits/m->didx page-aligned + zero-copy wrapped; flash host uses the located buffer offsets. Opt-in NN_DECGPU=1, DEFAULT OFF (all existing gates/refs untouched). Perfgate grows 18 -> 20 with q15_decgpu + smol_decgpu (own captured refs; 32/32 + 64/64 tokens exact).
- BUG FOUND during the work (the decode segfaulted under NN_DECGPU): ASAN showed objc_msgSend on a garbage receiver inside nn_metal_seq_end - my staged debug refactor passed &sd (nn_metal_seq_t**) where nn_metal_seq_end(nn_metal_seq_t*) was expected; the prefill's end(s1) masked it. Exonerated by A/B: flash kernel, buffer registrations, pool threads, empty-CB, trivial kernel. Fixed: end(sd). Lesson logged: argument types on every staged edit.
- HONEST NULL (the B4 perf verdict, stated loudly): q15 d1800 32 tokens - CPU 19.8 tok/s vs metal+NN_DECGPU 13.2 (metal-CPU-attn 16.0). The per-token 28 per-layer command-buffer round trips cost more than the attention compute they offload; decode is GEMM-bandwidth bound (CPU int8 = 119-121 tok/s = the EXPLAINER B4 parity target, already met). The machinery ships as the B4 substrate; the multi-token fused GPU decode is the follow-up lever. NN_DECGPU stays off by default - no user path changes.
- gates: test_metal 98 -> 111; make test green; perfgate 20/20 x3; decode fnv triple-identity on q05/q15/smol.
- Next: B4 follow-ups (fused multi-token decode) or Phase C 4-bit format (llama q4 decode 167 tok/s is the bigger gap).


## 2026-09-04 PHASE F0: design freeze + compiling interface headers (branch arch/f0-design)
- Phase F/C plan committed (docs/perf/phase_c_plan.md). SYSTEM_DESIGN.md SS7
  rewritten to the frozen decisions (.nnq v1 artifact + receipts, tensor
  classes incl. Q4A_G64_T4x64, static op-list with two executors, GPU-first,
  KV v2 f16 slabs, no getenv in the forward). Reference engines re-cloned
  (mlx b636898 = surveyed commit; mlx-lm 4343e96 = surveyed; llama.cpp HEAD
  moved 8f83678 -> 163a407, cited lines re-located: FC_MUL_MM constants now
  ggml-metal-device.cpp:794, ggml_metal_op_encode now ggml-metal-ops.cpp:522;
  MLX device.cpp:600-627 (40 ops/40 MB), :511-514 (needs_commit),
  resident.cpp:49-66 verified at the surveyed commit).
- New `src/engine/`: tensor.h (class table is REAL: BF16_RAW / BF16_T4x64 /
  I8_G32_T4x64 / Q4A_G64_T4x64 / F16_RAW with tile geometry and divisibility
  gates), nnq.h (artifact reader/writer API), ops.h (op kinds, fusion attrs,
  explicit deps, per-op placement), kernels.h (per-(class,backend) tables +
  registry), arena.h (frozen nn_arena_plan arithmetic), kv.h (f16 slabs, trim
  = offset decrement), exec_cpu.h (chunk-claim pool v2), exec_gpu.h (one-CB
  executor), engine.h (top-level API). engine_stub.c: every unimplemented
  body prints a refusal and returns -1 - no silent success (A4 lesson).
- README.md: module map, frozen effective-config banner format, and the
  fixture-parity map (which pinned gate cases prove which module; q4 gets
  its OWN pins in C1, never a re-pin).
- tests/test_engine.c: 29 weightless checks - class geometry (144 B tiles,
  0.5625 B/weight, payload arithmetic on real q15 shapes), registry
  register/get/out-of-range, stubs refuse loudly, arena plan monotone.
- NO perf claims (design freeze). Gates: make test green; perfgate 20/20 on
  default, NN_BACKEND=metal, NN_BACKEND=metal NN_TILED=1. Build warning-clean.
- Next: F1 (arch/f1-nnq) + C0 (perf/c0-q4-tooling) on stacked branches.


## 2026-09-04 PHASE F1: .nnq v1 artifact + packer (branch arch/f1-nnq, stacked on F0)

- Format frozen: NNQ1 magic + u32 version + u64 header_len + JSON header
  (refuse-to-guess model config, tensor table: name/role/class/shape/
  16KiB-aligned offset/bytes/receipt{mean_rel,worst_rel,worst_row}/
  payload sha256/provenance) then payloads. 1 MiB header reserve; pack is
  byte-deterministic (no timestamps, source-order tensors).

- nnq.c: mmap reader + validator (bad magic/version/alignment/truncation/
  missing keys ALL listed/incomplete tensor set ALL listed - nnq_last_error
  carries the reason), nnq_verify re-hashes payloads and prints the
  per-class receipt table, posix_madvise policy hook, writer with reserved
  header region; sha256 (FIPS 180-4, own impl) and f32->f16 RNE shared.
  MTLResidencySet wiring deferred to F2/F3 (needs the engine context;
  the mapping exposure nnq_map() is the hook).

- pack.c: role classification (refuse unknown names), per-role class
  policy (embed/norm/bias LOCKED BF16_RAW), quantizers I8_G32_T4x64
  (scales inline, nn_repack_q8_tiles math) and Q4A_G64_T4x64 (plan SS5.1:
  mn/mx, s=(mx-mn)/15, b=mn, q=clamp(lrintf((w-b)/s),0,15), s/b f16 RNE;
  zero-scale rule keeps the BIAS so constant groups dequantize exactly),
  receipt profiler = independent decode of the packed bytes with the
  nn_quant_profile metric. CLI: nomnom pack <dir> --class <policy> <out>,
  nomnom verify <file.nnq>.

- BUGS THE FIXTURES CAUGHT (tests/test_nnq.c, 30 weightless checks):
  (1) the q4 packer originally wrote only half the nibble plane (no h
  loop: k>=32 dequantized to zero) - killed by the constant-row-exact
  check; (2) the profiler had the same stale byte<->k mapping - killed by
  exact receipt reproduction; (3) the zero-scale rule initially zeroed
  the bias too, destroying constant rows; (4) non-finite source weights
  produced a JSON-invalid artifact (mean_rel:nan) - the packer now
  refuses non-finite sources naming the tensor; (5) booleans in the
  config (tie_word_embeddings) are NN_J_BOOL - config_int accepts them.
  All: independent decoders written FROM the spec, sharing no code with
  the packer.

- NO perf numbers (owner deferred measurement). Pack/open/RSS numbers on
  the real qwen15 oracle land with the F2 measurement pass. Gates: make
  test green (incl. test_nnq 30/30, test_engine); perfgate 20/20 x3
  (default / NN_BACKEND=metal / metal+NN_TILED).

- Next: C0 (perf/c0-q4-tooling) code, then F2 (arch/f2-cpu-exec).


## 2026-09-04 PHASE C0 (code): q4 anchors config + KL-trail tooling + gq4 ubench prototype (branch perf/c0-q4-tooling, stacked on F1)

- Owner deferred ALL measurement runs; this PR lands the C0 CODE only.
  Deferred runs: llama-quantize Q4_0/Q4_K_M anchor creation, the harness
  rows, llama-tokenize on the trail prompt, the kl_trail captures, the
  ubench A/B table (plan C0 acceptance).

- tools/tps/models.json: q4_0 GGUF for q15, q4_k_m for q05/smol;
  run.py adds the ("llama", q15, ("cpu", "q4_0")) job (decision input:
  llama CPU Q4_0 tg128 >= 150 -> CPU q4 GEMV is a contender; < 130 ->
  authority-only).

- tests/perf/correctness.c: optional NN_GATE_PROMPT_IDS=<file> replaces
  the LCG prompt with whitespace ids (llama-tokenize --ids format) for
  both decode and prefill; count mismatch refused; pinned cases
  unchanged (the env is never set for them).

- tools/kl_trail.py: per-probe KL(ref||cur) f64 softmax + max|dlogit| +
  top-1 agreement + mean over two same-prompt ref dirs (a6_analysis.py
  pattern). docs/perf/refs/trail_prompt.txt: ~60 lines of original
  English prose (the natural prompt; llama-tokenize --ids output lands as
  trail_ids_q15.txt when measurement runs).

- tools/ubench.c gq4 <in> <out> <reps> [W] [stream]: the C0 byte-freeze
  A/B on the frozen 144 B tile - variant 0 plain nibbles + vsubq_s8(-8)
  (llama quants.c:531-569 mechanism) vs variant 1 XOR-8 signed-form
  storage + two-shift decode (llama repack.cpp:44-46 mechanism; moves the
  -8 into storage - the GPU would decode signed nibbles). Both packed
  from the same weights, activations q8 per 32-block with exact sums,
  chained vdotq_s32 fp32-accumulate, f64 parity per row normalized by
  the row's term magnitude. Smoke (SINGLE-THREAD prototype, NOT a claim):
  1536x8960 plain 26.4 / xor8 26.9 GB/s; 1536x151936 plain 24.4 / xor8
  24.6; maxrel 1.4e-08 both, variants bit-identical to each other. The
  laneq/broadcast form (repack.cpp:212-265) is tied to llama's Q4_0x4
  4-row interleave which our tile does not adopt (C2 GPU kernel is the
  MLX qmv_fast shape) - reasoning recorded in the ubench header. The real
  A/B (pooled, multithread, stream, 768 MB rotating) runs when measurement
  is unlocked; XOR-8 changes the artifact bytes so the decision blocks on
  it before F2's kernel wiring.

- Gates: make test green; perfgate 20/20 x3 configs.

- Next: F2 (arch/f2-cpu-exec).


## 2026-09-04 PHASE C0 (measurement): real-oracle pack + anchors + KL trail + gq4 A/B (same branch)

- F1 acceptance on the REAL qwen15 oracle: pack 339 tensors -> 2.21 GB
  artifact in 7.5 s wall (1.5 GB pack RSS, single-thread packer);
  open+validate 13 ms (target < 0.5 s); verify = full sha256 pass 5.4 s,
  0 mismatches; receipts I8_G32 mean_rel=0.0273 worst=0.101 (197 tensors),
  BF16_RAW n=142 zeros. int8 artifact is 2.21 GB not the 1.74 GB forecast
  because embed stays BF16_RAW (467 MB) per the M4 fragile-class lock -
  forecast correction, not a defect.

- C0.1 anchors (llama-quantize): qwen15 Q4_0 935 MB, qwen15 Q4_K_M
  986 MB, qwen/smol Q4_K_M created. Harness anchor run (NOT --strict:
  loadavg 8.69, rustc hogs, swap 7.1 GB - numbers carry machine state;
  gate 20/20): DECISION INPUT llama CPU Q4_0 q15 tg128 = 163.1 (+-2.1%)
  >= 150 -> the CPU q4 GEMV IS a contender. MLX 4-bit 213.2 (the target),
  llama Q4_K_M Metal 169-181, d1800: llama Q4_0 CPU 117.6. q05/smol rows
  on the dashboard (tps/runs.jsonl). Note: llama cpu_q8_0 rows carried
  +-143% spread under the rustc hogs - discount them.

- C0.3 ubench gq4 single-thread prototype (mechanism A/B only): streamed
  DRAM-honest plain 22.2 / xor8 22.4 GB/s at 1536x8960 - compute-bound,
  3.4x behind the q8 sdot kernel's per-byte rate (gq8 75.6 GB/s single-
  thread same session). HONEST NULL at the prototype stage: the naive
  per-row kernel does NOT reach 150 GB/s; the plan's levers (USDOT,
  8-row blocks, 2-block unroll, pool) are the follow-ups. Combined with
  the 163.1 anchor: CPU q4 stays a contender but the GPU GEMV (C2)
  carries the 225 t/s target. Variants bit-identical to each other;
  xor8 ~1-4% ahead consistently (the subtract saving is real but small).
  BYTE DECISION (C0.3): keep PLAIN nibbles - xor8's CPU gain is inside
  the noise of this prototype while it would force signed nibble decode
  on the GPU; revisit only if the C1 CPU kernel (USDOT etc.) shows a >
  2x-spread win.

- C0.2 KL trail: trail_prompt.txt (original prose) tokenized to 803 ids;
  bf16-tiled and int8 refs captured on the SAME natural prompt
  (NN_GATE_PROMPT_IDS; ids loader accepts the llama-tokenize JSON array).
  s0 KL(bf16||q8) = 0.0045 - reproduces the a6-class drift on a natural
  prompt. FINDING, stated loudly: free-running greedy trails DIVERGE at
  the first near-tie flip (probes 16/31: KL 8.4/9.3, top-1 NO) - a
  free-running mean KL measures flip probability, not format quality.
  C1's trail must TEACHER-FORCE the ref token stream (as
  llama-perplexity --kl-divergence does) - tooling follow-up in C1.

- Gates: make test green; perfgate 20/20 x3.


## 2026-09-04 PHASE F2 (WIP): engine.c + ops.c + kernels.c + exec_cpu.c land; old-vs-new parity NOT yet achieved (branch arch/f2-cpu-exec)
- REAL and working: nn_oplist_build (dense op array with explicit deps),
  arena.c (plan + single allocation), kv.c (f16/f32 slabs, trim = offset
  decrement), eng_gemv_i8_rows / eng_gate_i8_rows (inline-scale 144 B tile
  kernels, vdotq, row-sliced), rms/rope/attention/argmax (mirroring the
  old engine math: f64 rms sums, powval rope table, f64 contract dot on
  f32 KV, f32-acc dot on f16 KV), exec_cpu.c (epoch walk + atomic
  chunk-claim over (op, chunk) items - barriers only at dependency
  epochs), nn_engine_open/step/prefill/close + the frozen banner,
  nomnom run CLI. Fixture end-to-end: new engine generates tokens from
  the packed artifact.
- Debug infrastructure that paid for itself: g_opexec per-op dispatch
  table (dst/rows/layer/kind), traces gated on NN_DBG2. Two real bugs
  found and fixed: (1) the o-proj RESID op had kind_id -1 in the exec
  table so it added the wrong buffer; (2) the LM_HEAD op had no tensor.
  The kernel nibble-pairing bug (hi-nibble plane dotting the wrong x
  half) was caught here too.
- OPEN: old-vs-new parity DIFFERS on the 2-layer fixture (old fnv
  629956b4 vs new c551a9af, int8 class both sides). Isolated so far: the
  old engine autotune picks accelerate-cblas for matmuls at these dims
  (C15 class contamination - the int8-class run routes FFN through f32
  widened caches), so like-for-like comparison needs the old engine
  effective dispatch replicated or pinned. Next: bisect layer-by-layer
  (dump xn/q/kv per layer from both engines), then ENGINE=new gate
  integration, then the pooled GEMV (F2 barrier target 197 -> <= 60
  unmeasured).
- Gates: make test green (test_nnq 30/30, test_engine); perfgate 20/20
  x3 configs (the old engine is untouched by this branch so far).
- Next: finish F2 parity bisection, then F3/F4/C1/C2 per the goal.
