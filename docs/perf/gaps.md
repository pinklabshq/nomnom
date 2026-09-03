# docs/perf/gaps.md — measured bottlenecks, ranked (research loop output)

Pass 1: 2026-08-30. Machine: M4 Pro 24 GB. Spearhead config = Qwen2.5-1.5B
`NN_RESIDENT=1 NN_TILED=1 NN_Q8=1` (69.7 t/s short / 18.7 t/s @d1800).
Tools used per number: [P] = phase profiler (`NN_PROFILE=1 ./build/nomnom
modelbench ...`), [S] = `sample(1)` 8 s attach, [U] = `./build/ubench`
(streaming mode rotates ≥768 MB of weight copies to defeat the SLC),
[B] = `make membw`, [L] = llama-bench / llama.cpp source at
`~/llama.cpp-bench` @90c26fc, [F] = firecrawl literature search.
Instruments/xctrace: not used this pass — sample(1) + the deterministic
phase profiler answered the attribution questions; revisit if a gap's
attribution is ever ambiguous.

## Phase budget, spearhead (q15 Q8) [P]

| phase | short ctx ms/step (of 15.4) | @d1800 ms/step (of 48.7) | eff. GB/s |
|---|---|---|---|
| qkv (cblas f32) | 3.92 (23%) | 3.18 | 90–115 |
| attn scores+mix (serial f32) | 3.53 (21%) | **33.2 (68%)** | ~19 |
| moe w1/w3/w2 (q8 tiles) | 7.33 (43%) | 9.9 | 177 |
| final = lm_head (bf16 tiles!) | 2.15 (13%) | 2.5 | 217 |

Context: membw ceiling 244 GB/s @12t [B]; isolated kernel streaming [U]:
tiled-q8 224 GB/s, tiled-bf16 221, cblas-f32 138–201 (shape-dependent);
**workers=10/12 collapse to 110–116 GB/s** (E-cores gate the static split).
sample(1) [S]: BLAS pool condvar wait dominates thread samples (66k); our
spin workers spin 2.4× more than they work (31.2k pw_main vs 12.8k kernels).

## The gaps (rank = speedup ÷ effort, spearhead first)

### G3 — lm_head takes the bf16 branch under NN_Q8 (branch-order bug)
* Where: `src/core/model.c` forward_token final section (~457–481):
  `else if (m->fp16_on ...)` is checked before `m->lm_head_qt`.
* Measured: final = 2.15 ms/step = 467 MB bf16 @217 GB/s [P]. q8 lm_head
  streams 236 GB/s [U] → 262 MB ≈ 1.15 ms.
* Class: bandwidth-bound (1.78× the bytes the class needs).
* Ceiling if fixed: −1.0 ms/step ⇒ ~+5 t/s. Effort: TRIVIAL (reorder
  branch). Format completion of int8 class ⇒ re-pin q15_q8 ref (policy §gate).

### G1 — q/k/v projections: widened f32 + Accelerate per-call pool handshake
* Where: `model.c` forward_token (~382–399) → `lin_bf16` → cblas path
  `mac_accel.c:46`; f32 copies made at load (`widen_w`, model.c ~1301).
* Measured: 3.92 ms/step [P]; 84 BLAS calls/token; __psynch_cvwait top of
  sample [S]; cblas streams only 138 GB/s at q-proj shape vs tiled-q8 200 [U].
* Class: bandwidth-bound (4 B/w vs 1.125) + dispatch-overhead (pool wake per
  call) + oversubscription (BLAS threads + 8 spinners > 10 P cores).
* Ceiling if fixed: 99 MB/token @~200 GB/s ≈ 0.55 ms ⇒ −3.4 ms/step ⇒
  69.7 → ~81 t/s alone. Effort: LOW-MED (repack q/k/v to q8 tiles at load
  under NN_Q8; spin-pool gemv; kv-shape out=256 is small — verify with [U]
  1536×256 = 161 GB/s isolated, still ≫ in-engine cblas). Re-pin refs.

### G4 — q8 FFN: separate w1/w3 phases, x quantized twice, scales in a 2nd stream
* Where: `model.c` moe_block q8 branch (~270–280): three separate
  `nn_gemv_q8t_spin` calls; x-quant inside each call (`mac_accel.c:712`);
  scale array `S` separate from int8 tiles (`nn_repack_q8_tiles`).
* Measured: in-engine 177 GB/s vs 224 isolated [U] ⇒ ~1.1–1.5 ms/step lost;
  x-quant hoist alone is only ~78 µs/token (xq8: 0.37/2.04 µs per call [U]);
  barrier itself 645 ns × 113/token ≈ 73 µs [U] — the loss is the serial
  gaps BETWEEN phases (quant→begin→wait→activation loop→next), not the
  barrier primitive.
* Class: dispatch/sync-bound.
* Ceiling: moe 7.33 → ~5.9–6.2 ms. Effort: LOW-MED (port spin2 fusion to
  q8: w1+w3 one phase + single x-quant; later inline scales as 34 B blocks
  like GGML block_q8_0 [L, ggml/src/ggml-cpu/repack.h block_q8_0x4]).
  Bit-exact per row ⇒ gate-safe (no re-pin expected; verify).

### G2 — decode attention: serial, f32 KV, H-strided rows, GQA re-reads ×6
* Where: `model.c` forward_token scores/mix (~405–434); KV alloc
  `model.c:1328` ([L][ctx][H] f32, row stride H=1536 floats, only
  kvh·hd=256 used); every q-head re-walks its group's K/V (12 walks over
  data that exists twice).
* Measured: 33.2 ms/step @d1800 (68% of wall) [P]; ~19 GB/s effective;
  8 spin workers idle-spin meanwhile [S]. Scoreboard cells 0.14–0.28×.
* Class: bandwidth-bound *by layout waste* + sync-bound (single-threaded).
* Comparison [L]: llama.cpp KV is F16 by default (`common/common.h:341`),
  K rows are n_embd_k_gqa contiguous (`llama-kv-cache.cpp:234`), attention
  matmuls threaded by the same chunked matmul scheduler; llama-bench used
  fa=0 (regular attention) for the anchor numbers.
* Literature [F]: FlashAttention-2 (arXiv 2307.08691) — online-softmax
  blocking; llama.cpp discussion #20969 — q8_0 KV ≈ f16 quality (−0.38%
  ppl on their test), f16 KV is the shipping default.
* Ceiling if fixed: unique KV @d1800 = 103 MB f32 (52 MB f16)/token ⇒
  threaded @200 GB/s ≈ 0.5–1.1 ms vs 33.2 today ⇒ d1800 step 48.7 → ~15 ms
  ≈ 65 t/s (q8, with G1/G3/G4 → ~10.5 ms ≈ 95–100 t/s ≥ llama 98.3 ± 2.2).
  Short-ctx also −2 to −3 ms.
* Fix stages (each gate-checked): (a) contiguous kv-packed rows (values
  bit-identical, pure layout), (b) kv-group-outer loop order (bit-identical),
  (c) thread scores+mix parcels on the spin pool (reorder-class), (d) bf16
  KV (tolerance-class; expect within gate thresholds — verify, else re-pin
  with sign-off). Effort: MED.

### G6 — pool robustness: static splits + oversubscription
* Where: `mac_accel.c` all *_rowblock kernels (static `sz = ceil(n/nth)`
  slices); `pipeline.c` nn_pw.
* Measured: W=10/12 → 110–116 GB/s vs 224 @W=8 [U] (E-core stragglers gate
  every phase); NN_PW default is 8 — correct today but brittle; during G1's
  cblas phase the BLAS pool + spinners oversubscribe P-cores [S].
* Class: sync-bound. Ceiling: robustness (protects every other win), small
  direct gain. Effort: MED (chunk-claim like llama's current_chunk atomic
  [L, ggml-cpu.c:1424–1450]). After G1 removes BLAS threads, direct impact
  shrinks — re-rank in pass 2.

### G5 — prefill: f32 sgemm + pooled-rows attention vs llama int8-mmla GEMM
* Where: `oracle_prefill_dense` (model.c 544+) — all GEMMs cblas f32 on
  widened copies; llama pp256 = 6180 t/s (smol Q8_0) via i8mm repack GEMM
  [L, ggml-cpu/arch/arm64/repack.cpp gemm_q8_0_4x8; llama-bench].
* Measured: scoreboard pp cells 0.33–0.58×.
* Class: compute-bound (GEMM regime).
* Ceiling: ≥1.0× cells need an int8 (smmla) GEMM path or BNNS; effort HIGH.
  Schedule after decode cells; profile prefill phase split first (pass 2).

### G7 — load path: ~5 weight copies, ~17 GB transient for a 3 GB model (TTFT/RSS)
* Where: `model.c` load_impl: blob malloc+full read (~1173), expert memcpy
  (~1280), f32 `widen_w` of EVERYTHING incl. w1f/w2f/w3f even when q8/tiles
  are active (~1311), bf16 tiles (~1374), q8 block quant AND q8 tiles (both!
  ~1440–1501), auto-tuner runs 1300 matmuls incl. ~650 slow-kernel calls
  (~1575).
* Measured: q15 q8 load ≈ 35–45 s wall (observed across runs; exact timing
  + peak RSS in pass 2). Not a scoreboard cell; constraint (24 GB machine
  pages during load).
* Class: TTFT + RSS. Effort: MED (mmap blob; widen/copy only what the
  active path needs; drop legacy w1q when w1qt exists; cap auto-tuner).

### G8 — small-model fixed overhead (smol cells 0.56×)
* Budget at 135M: token = 2.7–3.2 ms vs llama 1.5–1.8 ms; barriers ≈ 78 µs
  (121 × 645 ns [U]), argmax 49k f32, serial norms/rope/attention, per-call
  latencies. Attack after G1–G4 land everywhere; re-profile then.

## Corrections to prior beliefs (recorded per program rules)
* "Decode wall is f32-DRAM at ~51 GB/s" (BENCHMARKS.md era) — OUTDATED:
  tiled kernels now stream 177–229 GB/s in-engine [P], 221–224 isolated [U].
* "1–2 workers beat 10" (model.c comment) — at streaming shapes 8 ≈ 6 > 4 ≫
  10/12 [U]; the regression above 8 is E-cores, not DRAM streams.
* Q8 quality flag stands: KL(bf16‖q8-path) = 0.23 @1.5B (gate capture) —
  llama Q8_0-class typically ~100× lower; investigate rounding in pass 2
  (llama compares per-block scales from f16 `d`; we store f32 — should be
  BETTER... suspect: our kv f32 identical, so drift is real quant error
  accumulation. Measure per-tensor error vs llama's quant of same tensor.)

## Verdict / Phase 3 order
G3 (trivial) → G1 (biggest single short-ctx) → G4 → G2 (a-d, biggest
long-ctx + scoreboard-critical) → re-profile = pass 2 of this loop →
G6/G5/G7/G8 re-ranked with fresh numbers.
Expected spearhead after G1–G4 + G2a-c: ≈ 8.7 ms/step ≈ **115 t/s** (the
target), long-ctx ≈ 10.5 ms ≈ 95–100 t/s (vs llama 98.3).
