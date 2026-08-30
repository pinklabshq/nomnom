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
