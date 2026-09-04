# nomnom — Complete System Design, Issue Register & Execution Plan
**Audience:** an executing engineer/model that will implement this plan step by step.
**Scope:** the entire inference engine at `~/Desktop/in-c/nomnom`, mission
"beat llama.cpp on this Mac in all directions" (user-confirmed), and the
engineering path to the physical limits of this machine.
**Date:** 2026-08-31. Engine at commit `5f3199f` (branch `perf/gate-and-goal`).
**Provenance rule:** every number below is either (a) measured this program
(source: `docs/perf/log.md`, `docs/perf/goal.md`, shown commands), (b) verified
in local source (file:line given), or (c) labeled **estimate** / **UNVERIFIED**.

---

## 0. How to execute this document (rules for the executing model)

1. **One change at a time.** Never batch two optimizations into one measurement.
2. **Gate before and after every change:** `make perfgate` (12 cases) must be
   green. Full `make test` (97 gates) before every commit.
3. **Measurement protocol** (from `docs/perf/log.md`, do not improvise):
   - Decode: `NN_RESIDENT=1 NN_TILED=1 NN_Q8=1 NN_MB_PASSES=10 ./build/nomnom modelbench ~/models/nomnom/qwen15_out 128` → median of passes 1–9 (pass 0 = warm).
   - Long-ctx: add `NN_MB_DEPTH=1800`, tokens 32.
   - Prefill: `./build/nomnom prefill <dir> 256` (NN_RESIDENT=1 + class knobs).
   - A/B against llama.cpp must be **interleaved in the same window**
     (`/tmp/scoreboard.sh` pattern): thermal drift is 5–13% over a session (measured).
4. **Machine-health preflight before ANY timed run** (this bit us twice):
   - `ps aux | sort -k3 -rn | head -5` → no foreign process >20% CPU
     (incident: two stray `.venv-kronos/bin/python` at 100% CPU made a control
     run 3× slow and the whole window uninterpretable).
   - `make membw && ./build/membw` → DRAM read ≥ ~235 GB/s (cool baseline
     244.2 measured; a reading ≤ 230 means the platform is degraded — wait or reboot).
5. **Ship rule:** e2e win > 2× noise floor, OR a touched-phase win ≥ 2× its own
   variance with no e2e regression. Anything inside the floor → **revert and
   log the null** (G4 was null once, shipped on retry after the floor collapsed —
   both recorded).
6. **Format/precision changes are tolerance-class:** they re-pin ONLY their own
   gate case (fresh `capture`), with max_abs + KL vs the bf16 authority recorded
   in `docs/perf/log.md` (procedure in `tests/perf/correctness.md`). The
   default (no-env-knob) path must stay **bit-identical** — contract #1–#8 in
   `AGENTS.md` are non-negotiable there.
7. **Commit identity:** `pavanmanishd` + noreply email ONLY. Branch + local
   commits per change; PR at milestone boundaries.
8. **Stop conditions** (unchanged): a cell at ≥85% of its roofline stops tuning
   for that cell; 3 consecutive null results on a cell → move on; anything
   needing a core rewrite → write a proposal section instead of code.

---

## 1. Mission & current standings

Mission: **every scoreboard cell ≥ 1.0× vs llama.cpp** (commit `90c26fc`,
CPU/BLAS build, `-t 8`, `~/llama.cpp-bench`) at matched weight class, on
3 models × {int8, f16/bf16} × {decode tg128, prefill pp256, long-ctx tg32@d1800}.

### Scoreboard v2 (2026-08-30, interleaved; nomnom @ `acbe722`; from goal.md §5c)

| cell | class | nomnom | llama.cpp | ratio | status |
|---|---|---|---|---|---|
| smol decode | int8 | **680.2** | 651.3 ± 6.1 | **1.04×** | ✅ WON |
| q15 decode | int8 | **111.6** (118.1 cool) | 105.6 ± 7.0 | **1.06×** | ✅ WON |
| q05 decode | int8 | 306.4 | 331.6 ± 3.5 | 0.92× | gap: phase overhead |
| smol decode | f16 | 386.0 | 564.2 ± 7.7 | 0.68× | gap: overhead+class |
| q05 decode | f16 | 173.9 | 196.0 ± 3.9 | 0.89× | |
| q15 decode | f16 | 59.5 | 68.7 ± 1.4 | 0.87× | |
| q15 d1800 | int8 | 79.3–80.2 | 106.7 ± 1.3 | 0.75× | gap: attention math |
| q15 d1800 | f16 | 30.1 | 63.9 ± 0.6 | 0.47× | gap: attention math |
| smol d1800 | f16 | 114.0 | 332 ± 34 | 0.34× | gap: attention math |
| q15 pp256 | any | 390 (195–390 cold) | 723 / **759** | 0.51× | gap: no int8 GEMM |
| q05 pp256 | any | 940 | 2073 / **2285** | 0.41× | |
| smol pp256 | any | 1926 | 3829 / **5826** | 0.33× | |

Diagnosis in one sentence: **decode-int8 is won (kernel/traffic work landed);
everything still red is either attention math (long-ctx), prefill GEMM class
(no int8/f16 GEMM), or small-model per-phase overhead — all design issues,
enumerated in §5 and attacked in §8.**

---

## 2. Hardware envelope (this machine, measured)

| fact | value | source |
|---|---|---|
| Chip | Apple M4 Pro, 10 P-cores + 4 E-cores, 24 GB LPDDR5x | sysctl |
| DRAM read ceiling | **244.2 GB/s** @ 12 threads, cool; drifts to ~229 after hours | `make membw`, logged |
| Page size | **16384 B** (never 4096) | contract #5 |
| Best in-engine stream | 224 GB/s isolated q8 kernel; ~185 GB/s during decode | ubench gq8, log.md |
| Worker cliff | >8 static-split workers collapse to ~110 GB/s (E-cores gate the split) | log.md |
| Spin-pool barrier | ~1.1 µs per phase (double-buffered slots, D4 fix) | ubench pw |
| SSD | ~6 GB/s class; irrelevant while resident | iobench |
| NEON | 128-bit; fp32 FMA 4-lane; fp16 FMA 8-lane; **sdot** (4×i8 dot); **i8mm/smmla available on M4** (llama.cpp uses `vmmlaq_s32` on this machine: `arch/arm/repack.cpp:4185`) | local source, compiles+runs |
| AMX / SME2 | M4 = SME+SME2, 512-bit SVL, ~2–2.3 TFLOPS FP32 per P-cluster unit (shared, not per-core); Accelerate rides the same unit; direct use via arm_sme.h | §6.4 [S1-S5] |

### Rooflines (decode = bytes/token ÷ 244 GB/s; all-Q8 traffic incl. lm_head)

| model | dims | int8 bytes/token | int8 roofline | now | % |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | H1536 L28 FF8960 V151936 kvd256 | 1.737 GB | **140.5 t/s** | 118.1 | 84% (≥85% = stop line 119) |
| Qwen2.5-0.5B | H896 L24 FF4864 V151936 kvd128 | ~0.62 GB (est) | ~394 t/s (est) | 306 | 78% — overhead-bound, not BW |
| SmolLM2-135M | H576 L30 FF1536 V49152 kvd192 | ~0.15 GB (est) | ~1600 t/s (est) | 680 | 42% — **pure per-phase overhead** |

Small models are nowhere near BW: they are **barrier/latency-bound**
(~230 pool phases per token at ~1.1 µs + ramp). That is why llama's
chunk-claiming single-pass scheduler wins there (§6.1).

Long-ctx adds KV traffic (q15 d1800 f32 KV: 28·1800·256·2·4 B ≈ 103 MB/token —
only ~0.4 ms at ceiling) — the d1800 losses are **not traffic**, they are
attention arithmetic run on a double-precision contract kernel (§5 C1).

---

## 3. System as it is (architecture map)

### 3.1 Modules

| module | file | role | state |
|---|---|---|---|
| CLI | `src/cli/main.c` | selftest/bench/index/iobench/generate/prefill/modelbench | works; harness knobs via env |
| Model runtime | `src/core/model.c` (1900 ln) | load (safetensors→RAM, widen/quant/repack), decode step, dual step, GEMM prefill, teacher | the monolith; §5 |
| Kernels | `src/core/mac_accel.c` (883 ln) | Accelerate sgemm wrappers; NEON tiled bf16/f16/q8 gemv (spin-pool split); q8 repack/quant | Apple-only (`#if __APPLE__`) |
| Contract kernels | `scalar.c`/`neon.c` | nn_dot4 (4×f64 acc), nn_rmsnorm, nn_matmul_bf16 | bit-identity authority |
| Spin pool | `src/core/pipeline.c` | epoch-triggered, double-buffered phase slots, atomic claim | D4-fixed, never parks |
| Condvar pool | `src/core/threadpool.c` | prefill attention rows, legacy q8 | redundant with spin pool |
| Loader plumbing | `st.c`, `config.c`, `jsonlite.c`, `bpe.c` | safetensors index, refuse-to-guess config, BPE | gated (M1) |
| Streaming | `ring.c`, `io_*.c`, `trunk.c`, `ecache.c` | pinned-prefix + ring expert streaming | gated (M2/M3), but see B1 |
| Quant tooling | `quant.c`, `tools/pack_model.py` | M4 receipts (int8/int4/mxfp4 offline) | disconnected from the perf path |
| Perf gate | `tests/perf/correctness.{c,sh,md}` | pinned tokens + logit tolerances per engine path, 12 cases | green |

### 3.2 Decode data flow (per token; resident + NN_TILED + NN_Q8, the shipped int8 config)

```
embed row (bf16→f32 scalar)                                  model.c:419-426
per layer L (×28):
  rmsnorm (contract, f64 acc)                                model.c:432
  q-proj  int8 tiles  — pool phase 1                         model.c:433-438
  rope(q) (double pow per head×i!)                           model.c:439, 126-139
  k-proj  int8 tiles  — pool phase 2 → KV row (f32)          model.c:444-449
  rope(k), v-proj — pool phase 3 → KV row (f32)              model.c:450-456
  attention: 1 job/q-head {scores nn_dot4(f64) → scalar
    softmax → V-mix} — pool phase 4                          model.c:217-244,460-479
  o-proj  int8 tiles  — pool phase 5                         model.c:483-488
  residual add (scalar)                                      model.c:489
  rmsnorm; FFN: fused w1+w3+silu int8 — phase 6;
    w2 int8 — phase 7; weighted add                          model.c:246-402
final rmsnorm; lm_head int8 tiles — phase 8                  model.c:500-537
argmax (greedy only)                                         model.c:1141-1147
```
≈ 7 phases × 28 layers + lm_head ≈ **197 pool phases/token** (+ attention),
each with a ~1.1 µs barrier + seq_cst fence (`pipeline.c:146`).

### 3.3 Prefill data flow (chunked ≤512; dense-clamp models)

GEMM path on **f32 widened copies** via Accelerate `cblas_sgemm`
(`nn_matmul_bf16_mac_cached_T`, mac_accel.c:64-69) for qkv/o/FFN/lm_head;
attention is per-head, **fully materialized scores** (nh·T·S f32) computed
with `nn_dot4` per element + scalar softmax (model.c:717-761). While this
runs, the 8 spin workers busy-yield (§5 C6) and Accelerate's own pool
competes for the same P-cores.

### 3.4 Memory map at 1.5B int8+tiled (measured 7.24 GB peak RSS decode-only)

| copy | bytes @1.5B | when | file:line |
|---|---|---|---|
| `m->blob` whole safetensors (bf16) | 3.09 GB | ALWAYS (even streamed!) | model.c:1264-1291 |
| expert bf16 copies w1/w2/w3 | 2.31 GB | resident | model.c:1371-1381 |
| int8 tiles+scales (FFN+qkvo+lm_head) | 1.74 GB | NN_Q8 | model.c:1589-1671 |
| KV cache f32 | 0.115 GB @2048 | always | model.c:1444-1447 |
| f32 widened (prefill lazy) | +6.2 GB | first prefill | model.c:603-628 |
| bf16 4×64 tiles | (skipped under Q8; +2.9 GB under TILED-only) | NN_TILED | model.c:1496-1571 |

llama.cpp equivalent: **one** mmap'd pre-quantized GGUF (1.6 GB) + f16 KV.
This table is the single largest architectural debt (§5 B*, §7.1, W8/W9).

### 3.5 Env-knob matrix (current, with traps)

| knob | effect | trap |
|---|---|---|
| NN_RESIDENT | resident load (generate/modelbench) | default is STREAMED — forgetting it silently benchmarks the ring |
| NN_TILED | bf16 4×64 tile decode + pool | silently ignored when streamed; H%64 must be 0 |
| NN_Q8 | int8 tiles decode + pool | under Q8, `NN_PW` is IGNORED (pool fixed at 8, model.c:1684) |
| NN_F16MAC | convert tiles to true f16, f16-accumulate FMA | does nothing without NN_TILED; silently reorders lm_head class (§5 C14) |
| NN_DUAL | 2-stream decode | **D1: shared KV = wrong results** — parked |
| NN_PW / NN_THREADS | pool sizes | see trap above; THREADS caps 12 |
| NN_MB_PASSES / NN_MB_DEPTH | bench passes / decode-at-depth | — |
| NN_PROFILE | per-phase ms/step profiler | — |
| NN_Q8_LEGACY / NN_STREAM / NN_DEBUG | legacy block-q8 / streamed prefill / debug | NN_DEBUG calls getenv in hot loops |

---

## 4. What llama.cpp does that we don't (verified in the local anchor checkout)

| technique | where (`~/llama.cpp-bench`) | our status |
|---|---|---|
| **F16 KV cache by default** | `common/common.h:341-342` | f32 KV (2× traffic/footprint) |
| **CPU FlashAttention (tiled, partial-reduce)** | `ggml/src/ggml-cpu/ops.cpp:8475,8713,9003`; llama-bench `-fa` default **AUTO** (`tools/llama-bench/llama-bench.cpp:390`) | none; full score materialization |
| **int8×int8 GEMM/GEMV with i8mm SMMLA** on 4×8-repacked Q8_0 | `ggml/src/ggml-cpu/repack.cpp:1321,2334` (generic), `arch/arm/repack.cpp:4185,4393` (`vmmlaq_s32`) | decode gemv sdot ✅ (parity won); **prefill GEMM missing** |
| repacked block layout w/ inline f16 scales (`block_q8_0x4`) | `ggml/src/ggml-common.h` | separate f32 scale arrays (extra stream; fine) |
| **quantize activations once per matmul src** | `ggml-cpu.c:272` (`from_float = quantize_row_q8_0`) | per-gemv-call re-quant (mitigated by G4 fusion; prefill unfixed) |
| **chunk-claiming dynamic scheduler** (one atomic counter, no per-op barriers) | `ggml-cpu.c:491,614,1424` | per-phase barrier pool (~197 barriers/token) |
| KleidiAI microkernels vendored (SME/i8mm paths) | `ggml/src/ggml-cpu/kleidiai/` | n/a — see §6.4 |
| mmap weights, zero load-time conversion | GGUF loader | malloc+read+quantize every start (2.4 s @1.5B) |
| threads = P-cores (`-t 8`) w/o E-core fight | bench flag | fixed 8 under Q8 (accidentally right; not principled) |

Quality note (open): our Q8 KL(bf16‖q8) ≈ 0.239 @1.5B is ~100× the drift
llama's Q8_0 typically shows — **investigate before building more on int8**
(§5 A6; task in W0).

---

## 5. THE ISSUE REGISTER (everything wrong or sub-standard, by severity)

Severity: **P0** = correctness/user-visible wrong results; **P1** = blocks the
scoreboard; **P2** = robustness/footgun; **P3** = hygiene/debt.
Every item names file:line in the current tree (`5f3199f`).

### A. Correctness (P0)

* **A1 — `generate` (BPE path) never runs the prompt through the model.**
  `src/cli/main.c:249-273`: prompt ids are appended to `seq` but never fed to
  `oracle_step`; the FIRST `nn_argmax(m.logits,…)` reads **uninitialized
  malloc'd logits** (model.c:1462), and generated tokens start at pos 0 —
  output is unconditioned garbage that *looks* fluent. The byte path
  (main.c:303-310) is correct. **No gate covers BPE generate** (test_m13 never
  calls it — verified by grep). Fix: feed prompt tokens (prefill path), start
  gen at pos = n_ids; add a pinned gate case.
* **A2 — D1: NN_DUAL streams share one KV cache.** model.c:999-1002 — with
  posa==posb (modelbench dual), stream B's K/V row **overwrites** A's before
  A's attention reads it. Parked by decision; excluded from all claims. Fix
  design in §7.6 (per-stream KV lanes).
* **A3 — max_ctx silently clamped**: request >2048 (or ≤0) becomes **512**
  (model.c:1441) — a 4096-token run dies later with `exit(70)` at pos 512.
  Violates refuse-to-guess (contract #6). Make out-of-range a load error;
  make the 2048 arch cap explicit + configurable.
* **A4 — silent no-write kernels**: `q8_gemv_common` returns silently leaving
  `y` stale when `in > 2048 || in % 32` (mac_accel.c:132) and callers report
  success. Reachable via the `lm_head_q8` fallback (model.c:526-531) on any
  H>2048 model. Contract #7 violation — must fail loudly.
* **A5 — unchecked stack buffers in the shipped q8 path**:
  `x8[16384]/xsc[512]` in `nn_gemv_q8t_spin`/`_gate`/`_2x`
  (mac_accel.c:694-695,765-766,785-786) — any model with a projection input
  dim >16384 (e.g. Qwen2.5-7B FF=18944 feeding w2) **smashes the stack**.
  Add explicit refusal + heap path for big dims.
* **A6 — Q8 quality anomaly**: KL(bf16‖q8) ≈ 0.239 @1.5B (measured) vs
  llama Q8_0's typical ~1e-3-class drift. Suspects: `lrintf` round-half-even
  vs llama `roundf`; no −128 clamp asymmetry check in `nn_repack_q8_tiles`
  (mac_accel.c:623-651); or a real layout bug that the argmax-token gate is
  too coarse to catch. Task: per-tensor max-err comparison vs
  `quantize_row_q8_0` reference + KL of llama-Q8_0-vs-F16 as control
  (`tools/record_llama_logits.sh`).
* **A7 — `bf16_to_f16_bits2` truncates instead of rounding** (model.c:58-66,
  drops 13 mantissa bits with no round-to-nearest) — free precision loss in
  the entire NN_F16MAC class.
* **A8 — `cmd_prefill` accepts n up to 4096 but loads ctx 2048**
  (main.c:328,336) → guaranteed `exit(70)` for 2048<n≤4096.

### B. Memory architecture (P1 — the biggest structural debt)

* **B1 — the whole checkpoint is malloc+read into RAM in EVERY mode**, incl.
  streamed (model.c:1264-1291). The "stream models bigger than RAM" founding
  feature is currently impossible: RSS floor = file size. Streamed mode then
  *re-reads* expert bytes through the ring that are already in RAM.
* **B2 — resident experts are memcpy'd out of the blob** (model.c:1371-1381):
  a second full copy of expert bytes (2.3 GB @1.5B) while q/k/v/o correctly
  point into the blob.
* **B3 — up to 4 concurrent representations** (blob bf16 + expert bf16 copies
  + int8 tiles + lazy f32 prefill copies + f32 lm_head) → 7.24 GB RSS
  decode-only, ~13 GB with prefill, on a 3.09 GB checkpoint. G7-lite trimmed
  this; the architecture still multiplies copies.
* **B4 — quantize/repack at every load** (2.4 s @1.5B): no pre-quantized
  artifact. llama loads pre-quantized GGUF via mmap with zero conversion.
  (nomnom even HAS an offline packer with receipts — `tools/pack_model.py`,
  M4 — that the perf runtime never consumes!)
* **B5 — `logits_batch` grows to T·V (311 MB @q15/512) and is never
  released** (model.c:905-911).
* **B6 — prefill scratch (~600 MB @q15) malloc'd+freed per 512-chunk**, incl.
  a 248 MB streamed-expert region allocated **even when resident**
  (model.c:652-679); zero-fill page faults every chunk.
* **B7 — no mmap for resident weights**: dirty malloc pages can only swap,
  never drop; no cross-process page sharing; cold start reads 100% of bytes.
* **B8 — KV cache f32** (model.c:1444-1447): 2× llama's default class (F16),
  caps ctx at 2048 (with A3's silent clamp).

### C. Performance design (P1)

* **C1 — attention runs on the double-precision contract kernel in the PERF
  paths.** `nn_dot4` = 4 f64 accumulators (scalar.c:21-32; NEON = 2-lane f64)
  used for every decode score (model.c:231) and every prefill score
  (model.c:188,739). Correct for the bit-exact authority; catastrophic as the
  only option: f64 NEON does 4 FLOPs/cycle vs 16 (f32 FMA) / 32 (f16 FMA).
  **This is the whole d1800 story** (0.34–0.75×). Fix: tolerance-class
  attention kernel — f16 KV rows, f32-accumulate 4×unrolled NEON dot, one
  gate re-pin (W1).
* **C2 — prefill attention materializes nh·T·S scores** and computes them
  per-element with nn_dot4 + scalar softmax (model.c:717-761): no QK^T GEMM,
  no tiling/online-softmax. llama runs tiled CPU flash-attn by default (§4).
* **C3 — prefill mats run on f32 widened weights (4 B/w) via sgemm**; no
  int8 GEMM (i8mm/SMMLA) though the int8 tiles are ALREADY resident for
  decode; activations are re-block-quantized per call in decode-fallback
  paths rather than once per op. G5 = build `nn_gemm_q8t_i8mm`
  (4-row × 8-col micro-tiles, `vmmlaq_s32`), pp256 target ≥ llama Q8_0 column.
* **C4 — RoPE recomputes `pow` per (head, i) in double, every token, every
  layer** (model.c:126-139): angles are head-invariant and shared by q/k —
  ~26k redundant `pow`+`sincos` per q15 token (est ≥0.5 ms/token ≈ 6% at
  118 t/s). Fix: per-model `powval[i]` table at load (bit-identical: same
  `pow` results, same divide), sincos once per i per position.
* **C5 — scalar `expf` softmax/silu everywhere** (model.c:115-120,145-151).
  d1800 decode: ~605k expf/token (est). Vectorized exp (poly, à la
  `ggml_v_expf`) in the tolerance class only.
* **C6 — spin workers NEVER park** (pipeline.c:47-79): 8 threads yield-spin
  between phases, between tokens, and **through entire Accelerate prefill
  GEMMs**, fighting the BLAS pool and pre-heating the package (self-inflicted
  share of the measured 244→229 GB/s session drift). Fix: bounded spin
  (~30–100 µs) then `os_sync_wait_on_address`/ulock park; explicit
  `nn_pw_quiesce()` around prefill.
* **C7 — no QoS / core policy**: workers created with default attrs; count
  fixed 8 under Q8 ignoring NN_PW (model.c:1684 — `tp_n` is 0 at that point);
  tp caps at 12 incl. E-cores (measured E-core cliff). Fix: QOS_CLASS_
  USER_INTERACTIVE, default = `hw.perflevel0.logicalcpu`, honor NN_PW
  everywhere, document.
* **C8 — decode attention = 12 head-jobs over 8 workers** (model.c:468-474):
  wave-2 tail leaves ~4 workers idle; no KV-range chunking with partial
  reduce (llama has it: ops.cpp:9003). Matters exactly at long ctx.
* **C9 — `getenv` in hot loops**: per-expert-per-layer-per-token
  (model.c:317) and per-phase on worker 0 (mac_accel.c:295-296). Hoist to
  load-time flags (also removes fprintf-pointer leaks).
* **C10 — 3 separate pool phases for q/k/v projections** (model.c:433-456)
  where one fused phase would do (q|k|v outputs are disjoint); ~2 extra
  barriers × 28 layers/token. Dominant term for smol/q05 decode (§2 note).
* **C11 — per-phase seq_cst fence + epoch bump** (pipeline.c:146-147) ×
  ~197 phases/token ≈ 0.22 ms/token (est) at q15 — acceptable there, but the
  smol cell (680 vs 651 barely-won; 1600 roofline) is ~60% overhead. The
  chunk-claim design (§7.4) removes the per-op barrier entirely.
* **C12 — build flags**: single `-O2 -ffp-contract=off` for everything
  (Makefile:4); tolerance-class kernels are entitled to `-O3
  -ffp-contract=fast` (they re-pin gates); every binary recompiles all ~20
  sources (Makefile:23-66) — no .o rules, no incremental builds, kernels
  can't get per-file flags.
* **C13 — Accelerate sgemm with N=1** in fallback/router paths (mac_accel.c:38-51):
  each call takes a BLAS-pool condvar handshake (measured; avoid at decode).
* **C14 — class contamination under combined knobs**: with NN_F16MAC+NN_Q8,
  lm_head silently runs f16 (model.c:507-511 checked before the q8 branch) —
  an "int8-class" benchmark quietly mixes classes. Order the dispatch by the
  *declared* class, and print the effective per-tensor class table at load.
* **C15 — `nn_matmul_bf16_mac` re-widens the whole weight per call** into a
  global cache (mac_accel.c:24-41) — the "cold" fallback everyone hits when
  `g_use_cached` is off; plus `g_wf` grows to ~1 GB unbounded (cap 2^28 elems).

### R. Robustness / portability (P2)
(Category letter R avoids collision with the historical defect ids D1–D4.)

* **R1 — 1.125 MB stack frame** in `nn_gemm_q8_pooled` (mac_accel.c:213-214):
  instant overflow on any non-main thread (macOS default pthread stack
  512 KiB). Currently dead code (no callers — verified) — delete or heap-fix.
* **R2 — `NN_SC_NPROC 58` hardcodes a sysconf selector** (model.c:17-23);
  `_SC_NPROCESSORS_ONLN` exists on macOS — use it.
* **R3 — `exit(70)` inside library code** (model.c:414,621,626,659,908,1128…):
  embedding hosts die instead of receiving errors. Keep loud, return status.
* **R4 — process-global mutable state**: `g_model_matmul`/`g_use_cached`
  (model.c:73-78), `g_wf` (mac_accel.c:15-16), static probe buffers
  (model.c:1752-1783). Two models in one process interfere; not thread-safe.
* **R5 — NEON kernels gated on `__APPLE__` not `__aarch64__`**
  (mac_accel.c:4): Linux-aarch64 builds silently run the slow stubs.
* **R6 — knob sprawl + silent no-op combinations** (§3.5 traps). Fix: print
  one effective-config banner at load; refuse contradictory sets.
* **R7 — pool sizes silently shrink** if pthread_create fails mid-loop
  (pipeline.c:110-113, threadpool.c:70-73) — at least log the actual count.
* **R8 — modelbench fnv accumulates across passes** (main.c:414,464,476):
  comparing fnv across different pass counts is invalid; document or reset.

### E. Bench/protocol integrity (P2)

* **E1 — no machine-health preflight** in harness/scoreboard (the
  .venv-kronos incident and thermal drift are both real, both bit us).
  Add `preflight` mode: hog scan + membw + governor note. (§0.4)
* **E2 — iobench prints its "trustworthy above" threshold wrong**
  (main.c:169-170): formula yields a delta, labeled as a level.
* **E3 — no JSON/machine output** from modelbench/prefill; scoreboard scrapes
  text. Add `NN_JSON=1` line output.
* **E4 — depth-mode re-prefills every pass untimed** (main.c:419-447):
  heats the machine mid-measurement; prefill once, snapshot KV, reuse.
* **E5 — prefill cold-page spread** (195–390 t/s @q15) unhandled: harness
  should do one untimed warm pass over weights (it now warms f32 copies via
  `oracle_prefill_warm` — extend to full-weight touch) and report spread.

### F. Dead code / debt (P3)

* **F1 — dead kernels**: `nn_gemm_q8_pooled`, `nn_gemv_fp16_spin` (+ its
  slice fn) have zero callers (verified); `NN_Q8_LEGACY` block-q8 arrays +
  `lm_head_q8/ws` are legacy opt-in. Quarantine or delete (they also carry A4/R1 risks).
* **F2 — `oracle_t.use_cached` never written** (model.h:89) — mirrors a
  global that actually decides (R4). Remove or make it the real switch.
* **F3 — Makefile**: duplicated `$(ACCEL_LIBS)`; no incremental objects; test
  binaries each rebuild the world; `-O3` only for membw/ubench.
* **F4 — stale comments**: model.h:119 (`scores [max_ctx]` — actually
  [n_heads][max_ctx]); mac_accel.h AMX note unverified-by-measurement.
* **F5 — dual-stream buffers allocated always** (~1–2 MB + 600 KB logits2,
  model.c:1463-1471) even when DUAL is never used.
* **F6 — `m->blob_len` int-chunked read loop** is correct but reinvents
  `iofile.c`; loader ignores the project's own IO vtable.

---

## 6. Industry-standard methods usable here (with evidence)

### 6.1 CPU inference (llama.cpp-proven, all verified locally — §4 table)
F16 KV; tiled CPU flash-attention with per-chunk partial reduce; Q8_0
activations quantized once per op; 4×8 repacked int8 GEMM on i8mm
(`vmmlaq_s32`); one atomic chunk counter instead of per-op barriers; mmap +
pre-quantized artifact. **Every one of these has a direct nomnom analogue in
§7/§8** — this is the "boring, proven" 80% of the win.

### 6.2 Attention algorithms
FlashAttention-2 (Dao, arXiv:2307.08691) — tiling + online softmax; the CPU
version is what ops.cpp:8713 implements. For decode specifically: split-KV
("flash-decoding") with per-chunk running max/denominator and a final merge —
maps 1:1 onto our pool jobs (W1/W3).

### 6.3 Quantization
Q8_0 (block-32, scale = amax/127) is what we ship; llama's KV-quant discussion
(#20969) reports q8_0 KV ≈ −0.38% ppl vs f16 — evidence f16 KV (not q8 KV) is
the right first step for quality-neutral long-ctx (W1). Lower-bit weight
formats (Q4_K/IQ4, AWQ/GPTQ) are the *next* weight-class after the scoreboard
(they change the class definition — llama Q4 rows would be the new anchor).

### 6.4 Apple platform specifics (researched 2026-08-31; citations §11.3)
* **M4 has SME + SME2** (512-bit streaming vector length; NO plain SVE). One
  SME coprocessor block per cluster — the P-cluster unit is SHARED by the
  P-cores and sustains **~2–2.3 TFLOPS FP32** via ZA outer products; custom
  SME kernels have beaten Accelerate itself in published work (§11.3 [S1-S3]).
  Access: `#include <arm_sme.h>`, `__arm_locally_streaming`,
  `clang -march=armv8-a+sme` — works in stock Apple Clang 17 [S4].
* **Our llama.cpp anchor does NOT use SME/KleidiAI**: `GGML_CPU_KLEIDIAI` is
  **OFF by default** [K1]; KleidiAI (when on) picks SME2 → i8mm → dotprod for
  Q4_0/Q8_0, and on Apple silicon its SME2 path silently falls back to NEON
  at ≥4 threads anyway [K2,K3]. ⇒ llama's pp wins come from i8mm repack +
  CPU flash-attn + scheduling — all matchable with NEON (W3/W4); **SME2 is
  an untapped edge that llama.cpp default builds leave on the table (W10).**
* **llama-bench flash-attn defaults AUTO** since Aug 2025 (PR #15434) with a
  real CPU FLASH_ATTN_EXT implementation [F1,F2] — assume our anchor's d1800
  numbers already include it.
* **Accelerate BLAS/vDSP dispatches to the matrix unit (AMX/SME)** — Apple
  never names it; measured behavior on M4 Pro is consistent with coprocessor
  execution [S5]. Public BLAS is s/d only — **no cblas_hgemm**; f16/bf16
  dense math goes through BNNS (`BNNSDataTypeBFloat16` exists) [S6].
* **os_sync_wait_on_address** (macOS 14.4+) for futex-class parking (C6 fix).
* **QoS classes + `hw.perflevel0.logicalcpu`** for P-core-only pools (C7 fix).
* **16 KiB pages**, `mmap + MADV_SEQUENTIAL/WILLNEED` for the loader (B7 fix).

### 6.5 Techniques deliberately out of scope for the scoreboard
(recorded so nobody "helpfully" adds them mid-fight)
* **Speculative decoding** (M7 already proved byte-identical spec-decode
  harness; EAGLE-class drafts are SOTA elsewhere) — changes the benchmark
  semantics; llama-bench doesn't use it. Post-scoreboard differentiator.
* **Metal GPU / ANE / MLX-class backend** — different compute class entirely;
  see §7.7 proposal stub. Beating *llama.cpp CPU* is the confirmed mission;
  beating *every engine incl. GPU* on this Mac requires this phase later.
* **Continuous batching / servers** — product surface, not single-stream perf.

---

## 7. Target architecture (rewritten at the Phase F0 design freeze)

> **2026-09-04:** this §7 was rewritten to the decisions in
> `docs/perf/phase_c_plan.md` (§2–§3, §5). The 2026-08-31 CPU-first §7
> (W0–W10 workstreams) is superseded: iterations 47–52 (B1–B4) shipped on
> the old base and their measured null results (per-op command buffers,
> per-op scheduling, convert-at-load) are the root causes the rebuild
> removes. Owner veto window: before F1 merges (plan §7.1).

### 7.1 Weight pipeline — `.nnq` v1: pack once, mmap forever
Magic `NNQ1`; JSON header (refuse-to-guess: every required config key, or
`nnq_open` fails naming ALL missing keys); tensor table per tensor: name,
role, class id, shape, offset (16 KiB aligned), byte length, receipt
{mean_rel, worst_rel, worst_row}, payload sha256, provenance {source file,
tensor, dtype}; then payloads exactly in kernel layout. Classes in v1:
`BF16_RAW` (embed, norms, biases), `BF16_T4x64`, `I8_G32_T4x64` (today's
int8 tiles with scales inline, 144 B), `Q4A_G64_T4x64` (§5.1 of the plan —
Q4 affine group 64, f16 scale+bias, MLX's exact format). Written by
`nomnom pack <oracle-dir> --class policy.json out.nnq` (deterministic,
byte-reproducible), verified by `nomnom verify`. Load = open + mmap
(PROT_READ) + validate (< 0.5 s at 1.5B); zero conversion, zero second
copies, ever. The mapping, KV slabs and the arena go into an
`MTLResidencySet` with a standing request (MLX `resident.cpp:49-66`; llama
`ggml-metal-device.m:2006-2025` + 5 ms keep-alive); `NN_NO_RESIDENCY=1`
is a load-time A/B knob — this swap-loaded box has never been measured
with/without.

### 7.2 Memory law — one weight artifact, one copy
RSS = touched mmap pages + KV + ONE scratch arena (sized by a printed plan
from (T_max, ctx, vocab, hidden, ffn, logits_rows), allocated once, reused
across chunks — no per-chunk malloc). The single-copy law stands; the
">RAM" founding feature is the mmap itself plus the madvise policy, not a
separate code path. Target q15 int8 ≤ 2.5 GB (from 7.6), q4 ~1.5 GB.

### 7.3 Tensor classes, not knobs
Every weight tensor carries a class fixed in the artifact; the runtime
picks kernels ONCE at load into a per-(class, backend) dispatch table
(`src/engine/kernels.h`). Zero `getenv` inside the forward (C9); one
banner prints the effective configuration (format in
`src/engine/README.md`); contradictory configurations refuse loudly (R6).

### 7.4 One op-list, two executors
The model config compiles ONCE at load into a flat op array (`ops.h`):
`rms, gemv{q,k,v}, bias, rope, kv_store, attn, gemv{o}+resid, rms,
gemv{w1,w3}+act, gemv{w2}+resid, … × L, final_rms, lm_head, argmax` with
explicit dependencies and fusion attributes. Executors:
* **CPU** (`exec_cpu.c`, F2): one persistent pool, N = P-cores, chunk-claim
  scheduling — (op, chunk) work items behind one atomic cursor; barriers
  only at true dependencies; park after ~50 µs
  (`os_sync_wait_on_address`, condvar fallback). Measured target: barriers
  per token 197 → ≤ 60 at q15.
* **GPU** (`exec_gpu.m`, F3): the whole op-list encodes into ONE command
  buffer per token (decode) / chunk (prefill) with ONE concurrent compute
  encoder; `memoryBarrierWithScope` exactly once per dependency epoch,
  none between independent ops (q|k|v, w1|w3) — MLX
  `device.cpp:391-418`/`:511-514` (40 ops / 40 MB per CB on 'g' class),
  llama `ggml-metal-ops.cpp` encode loop. Pipelined: token t+1 commits
  before t completes; the host waits only when ids are needed
  (`embed_gather` reads `didx` on the GPU — the token never leaves).
Heterogeneous placement is a per-op attribute, not a code fork. The GPU
executor is the primary path for prefill and decode (2026-09-03 decision
stands); the CPU executor is the authority, the Linux path and the
streaming/oracle path. Speed comparisons are measured, not assumed.

### 7.5 KV cache v2
f16 by default (f32 by explicit class request), page-aligned per-layer
slabs, kvd-wide rows; `max_ctx` from the artifact config with explicit
refusal — never silently clamped (A3/A8 lessons); trim = offset decrement
(mlx-lm `cache.py`), which makes speculative rewind free later.

### 7.6 Kernel tiers (unchanged doctrine, new inventory)
* **T0 authority** — scalar/NEON contract kernels; no perf work, ever.
* **T1 tolerance class** — every fast kernel is gate-pinned and lands with
  a fixture that kills a plausible bug. Decode GEMVs take the MLX
  `qmv_fast` shape (2 simdgroups × 4 rows per threadgroup, x in registers
  only, nibbles pre-scaled 1 / 1/16 / 1/256 / 1/4096 so the inner loop has
  zero shifts, affine `s·acc + b·Σx` — no −8 on the GPU); prefill GEMM
  A/Bs our 64×128/16 KB tile against the llama-shaped 64×32/128-thread
  8×8-pre-swizzled tile; decode attention splits keys across ≥ 32
  threadgroups + online-softmax reduce (B4's one-threadgroup-per-head
  under-fill is the measured lesson).
* Dispatch table per (class, backend) built at load (§7.3).

### 7.7 Config/UX
One banner at load (format frozen in `src/engine/README.md`); no
environment reads inside the forward; load-time knobs only
(`NN_PW`, `NN_NO_RESIDENCY`, `NN_GPU_SERIAL` debug retained).

### 7.8 Portability
Linux builds the CPU executor with scalar kernels, warning-clean under
the contract flags; Apple-only kernels sit behind stubs that refuse
loudly; CI green on both. Strangler sequence: the new engine lives in
`src/engine/` beside `src/core/model.c` and must reproduce the SAME
pinned gate cases per class before `model.c`'s forward/load are deleted
(F4).

---

## 8. Execution plan (ordered; each step = branch commit + gate + measurement)

Effort: S <½day, M ~1day, L multi-day. Every step ends with:
`make perfgate` green → measure per §0.3 → log in `docs/perf/log.md` →
commit. Revert on null per §0.5.

### W0 — Safety & truth first (S each; no perf claims)
1. **A1 fix + gate**: forward prompt in BPE generate; new correctness case
   `generate_bpe` pinning tokens for a fixed prompt on smol. ACCEPT: new gate
   green; old 12 stay green.
2. **A4/A5 loud failures**: bounds-check + `exit`/error on the silent paths;
   negative fixture (H%32≠0 tensor) proves refusal. ACCEPT: fixture refused loudly.
3. **A3/A8 ctx refusal**: out-of-range max_ctx/n → load/CLI error listing the
   limit. ACCEPT: negative invocation exits with message, not mid-run exit(70).
4. **C9 getenv hoist + F1 dead-code quarantine + R2 sysconf + F3 Makefile
   object rules** (mechanical). ACCEPT: gates green; build time drops; no
   perf claim (measure anyway to confirm no regression beyond floor).
5. **A6 Q8-quality investigation** (M): reproduce KL 0.239; compare
   `nn_repack_q8_tiles` vs llama `quantize_row_q8_0` per-tensor max-err on
   q15 layer 0; measure llama's own Q8_0-vs-F16 KL as control
   (`tools/record_llama_logits.sh`). OUTCOME: either a fixed quantizer
   (re-pin q8 gates, KL should drop ~100×) or a documented "our KL metric
   overstates" finding. **Do not start W4 before this lands.**

### W1 — f16 KV + tolerance-class decode attention (L; the long-ctx cells)
Implement `k_attn_decode_f16kv` + f16 KV store (§7.3/7.5) behind
`NN_KV16=1` first. Baselines (same window, cool platform): q15 int8 d1800
median; smol f16 d1800. Predicted (estimate): d1800 q15 int8 80 → 105–125
(llama 106.7); smol d1800 114 → 250+. Re-pin: decode gate cases for the
tolerance path (max_abs/KL trail per correctness.md). ACCEPT: interleaved
≥1.0× vs llama on q15-int8-d1800 OR documented null with profile. Then make
it the default for perf classes; keep f32-KV contract path for authority runs.

### W2 — RoPE table + vector softmax/silu (S/M; broad small win)
`k_rope_cached` (bit-identical: same pow values, same divide — gates must
NOT move; if they move, STOP, the table is wrong). Vector exp is
tolerance-class → re-pin its cases. Measure decode 256-ctx AND d1800 (with
W1 in) separately. ACCEPT: either ≥2× floor e2e or clean null log.

### W3 — Prefill attention → tiled/flash (M/L; prefill + deep-prefill)
`k_attn_prefill_tiled` replacing model.c:717-761 (keep the old path under
`NN_PREFILL_LEGACY` until parity). Gate: `xprefill` self-check (batch-vs-
stepwise ≤ 2e-2) already exists — extend to d1800 window. ACCEPT: pp256 gap
narrows measurably (this alone won't beat llama Q8_0 pp — W4 does) and
d1800 *prefill phase* time drops ≥2× (NN_PROFILE evidence).

### W4 — int8 prefill GEMM on i8mm (L; the pp256 cells) — after A6 verdict
`k_gemm_q8_i8mm`: per-op activation quant (once per chunk), 4×8 SMMLA
micro-tiles on existing q8 tiles; wire into prefill dispatch for FFN/qkv/o/
lm_head; spin workers quiesced (C6 interim: quiesce API lands here at latest).
Compare BOTH: vs our sgemm path and vs llama F16+Q8_0 pp columns,
interleaved. Predicted (estimate): q15 pp256 390 → 700–900. ACCEPT: all three
pp cells ≥1.0× vs llama's BEST column, or logged partial + analysis.

### W5 — Small-model overhead (M; q05 int8 0.92×, smol f16 0.68×)
(a) Fuse q|k|v into ONE phase (C10) — bit-identical outputs (disjoint
writes, same per-row order): gates must not move. (b) honor NN_PW under Q8 +
sweep 4/6/8 on q05/smol. (c) profile remaining phase count; if still short,
this cell waits for the W6 scheduler. ACCEPT: q05 int8 ≥1.0×; smol f16
improves ≥2× floor (full smol f16 win likely needs W6+W7).

### W6 — Threading v2: chunk-claim + park + QoS (L)
§7.4. Land park+QoS first (S, measurable as variance reduction + thermal
slope), then the chunk-claim scheduler (L, phase-count → barrier-count
evidence via NN_PROFILE). ACCEPT: smol int8 ≥1.15× (headroom over the 1.04×
squeaker), smol f16 ≥1.0×, decode variance visibly tighter, no q15 regression.

### W7 — f16-class strategy (M)
Re-run the F16MAC vs TILED A/B **on a healthy platform** (§0.4 preflight;
last attempt was invalidated by a degraded window — logged). If F16MAC wins:
fix A7 rounding first, add pinned gate cases, ship as the f16-class entry.
Else: bf16-tiled + W1/W2/W6 wins may already close 0.87×/0.89×. ACCEPT: all
three f16 decode cells ≥1.0× interleaved.

### W8 — Memory: mmap + single-copy (M/L; RSS + load + cold-start)
mmap the blob read-only (B7), point resident experts into it (B2), free-list
the widen copies (only prefill's f32 remains until W4 removes the need),
scratch arena reuse (B6), release logits_batch (B5). ACCEPT: RSS @1.5B int8
decode < 3.5 GB (from 7.24), load < 1.5 s (from 2.4), zero gate movement
(bytes identical ⇒ bits identical).

### W9 — `model.nnq` pack-once artifact (L; §7.1)
Extend pack_model.py (receipts incl. per-tensor max quant err), loader,
`--dev` legacy path, conversion parity gate (nnq output ≡ convert-at-load
output BIT-identical per class). ACCEPT: load <300 ms @1.5B, RSS <2.2 GB,
scoreboard unchanged-or-better, receipts printed.

### W10 — STRETCH: SME2 outer-product prefill GEMM (L; research-gated)
Only after W4 ships and only if a pp cell is still <1.0× or we want decisive
headroom: hand-written SME2 f32 (or widened-int8) GEMM for the prefill mats
(`arm_sme.h`, streaming mode, ZA tiles). Facts to respect: ONE shared unit
per P-cluster (do NOT fan it out across 8 workers — 1–2 SME threads max,
NEON keeps the rest [K3]); Accelerate already uses the unit, so the win to
beat is our own sgemm path, measured; published SME kernels have beaten
Accelerate [S3], and llama.cpp default builds don't touch SME at all [K1] —
this is nomnom-only headroom. ACCEPT: ≥1.2× vs our W4 i8mm path on q15 pp256
or documented null.

### Sequencing note
W0 → W1 → W2 are strictly ordered. W3/W4 can proceed in parallel with W5.
W6 before W7's final smol-f16 verdict. W8/W9 any time after W4 (they change
where bytes live, not what kernels do). D1-dual (§7.6) and §7.7 Metal are
POST-scoreboard, explicitly.

### Cell → workstream map (what closes what)
| red cell | closed by |
|---|---|
| q15/smol d1800 (0.34–0.75×) | W1 (+W2, W3-deep-prefill) |
| pp256 all (0.33–0.51×) | W4 (+W3, C6 quiesce) |
| q05 int8 0.92× | W5 (+W6) |
| smol/q05/q15 f16 decode (0.68–0.89×) | W7 (+W2, W6) |
| smol int8 headroom (1.04× thin) | W6 |

---

## 9. Verification doctrine (unchanged, restated for the executor)
* Default path = bit-identity authority (contract #1–#8). Perf classes are
  tolerance-pinned per path in `tests/perf/correctness.sh`; format changes
  re-pin ONLY their own case with a sign-off line in log.md.
* Every new kernel lands WITH a fixture that kills a plausible bug (odd tails,
  H%64≠0, GQA group mapping — D3-class bugs are the cautionary tale).
* Numbers: median-of-≥5, interleaved A/B, preflight (§0.4), noise floor
  printed, nulls logged prominently. Forecasts labeled as forecasts.

## 10. Risk register
| risk | mitigation |
|---|---|
| A6 turns out to be a real quant bug invalidating won int8 cells | W0.5 gate before more int8 work; re-measure won cells after fix |
| f16 KV quality drift on long ctx | KL trail vs bf16 authority at d1800 in the W1 re-pin; llama ships f16 KV so class-fair |
| chunk-claim rewrite destabilizes the pool (D4 history) | keep double-buffer design as fallback; 30× stress gate (the D4 test) |
| thermal drift poisons any multi-hour session | §0.4 preflight + interleaved-only claims |
| Accelerate behavior changes across macOS | availability probe already handles absence; pin macOS version in logs (26.4) |
| stack-buffer limits (A5) hit by next model class | W0.2 refusal + heap path first |

## 11. Appendices
### 11.1 Commands
```sh
make -j && make perfgate            # build + 12-case gate
make test                           # full 97-gate suite
make membw && ./build/membw         # DRAM ceiling (preflight)
NN_RESIDENT=1 NN_TILED=1 NN_Q8=1 NN_MB_PASSES=10 ./build/nomnom modelbench ~/models/nomnom/qwen15_out 128
NN_RESIDENT=1 NN_TILED=1 NN_Q8=1 NN_MB_DEPTH=1800 ./build/nomnom modelbench ~/models/nomnom/qwen15_out 32
( cd ~/llama.cpp-bench/build && bin/llama-bench -m ~/models/gguf/qwen15_q8.gguf -t 8 -p 256 -n 128 -d 1800 -r 3 )
sh tests/perf/correctness.sh capture <case>   # re-pin ONE case after a format change
```
### 11.2 Model roots (durable; /tmp gets wiped — never store there)
`~/models/nomnom/{smol_out,qwen_out,qwen15_out}` (+ `src/` HF checkpoints),
`~/models/gguf/{smol,qwen,qwen15}{,_q8}.gguf`, llama.cpp at `~/llama.cpp-bench` @ `90c26fc`.
### 11.3 External research citations (verified 2026-08-31 via firecrawl)
- FlashAttention-2: arXiv:2307.08691.
- llama.cpp KV-quant quality: github.com/ggml-org/llama.cpp/discussions/20969 (q8_0 KV ≈ −0.38% ppl).
- [S1] M4 SME topology/feature flags: github.com/ggml-org/llama.cpp/issues/26547 (FEAT_SME+SME2, svl 64 B, no SVE).
- [S2] M4 SME microbench (~2 TFLOPS FP32 outer product; per-cluster unit): github.com/tzakharko/m4-sme-exploration.
- [S3] "Hello SME!" >2.3 FP32 TFLOPS on M4; JIT SME GEMM beats Accelerate: arXiv:2409.18779.
- [S4] SME intrinsics with stock Apple Clang: dev.to/aratamizuki/trying-out-arms-scalable-matrix-extension-with-apple-m4-or-qemu-1cgh.
- [S5] Accelerate/vDSP consistent with AMX/SME coprocessor on M4: eclecticlight.co/2024/11/27/inside-m4-chips-matrix-processing-and-power-modes/.
- [S6] BNNS bf16 type (public f16/bf16 surface; no public hgemm): developer.apple.com/documentation/accelerate/bnnsdatatype/bnnsdatatypebfloat16; developer.apple.com/accelerate/. AMX ISA reverse-engineering: github.com/corsix/amx.
- [K1] KleidiAI OFF by default: ggml/CMakeLists.txt option GGML_CPU_KLEIDIAI (github.com/ggml-org/llama.cpp).
- [K2] KleidiAI kernel priority SME2→I8MM→DotProd, Q4_0/Q8_0, RHS repack at load: learn.arm.com/learning-paths/mobile-graphics-and-gaming/performance_llama_cpp_sme2/kleidiai_integration/; integration PR #11390.
- [K3] Apple SME2 path silently falls back to NEON at ≥4 threads: github.com/ggml-org/llama.cpp/issues/26547.
- [F1] CPU FLASH_ATTN_EXT: ggml/src/ggml-cpu/ops.h + ops.cpp:8475/8713/9003 (local checkout).
- [F2] FA default flip Aug 2025: github.com/ggml-org/llama.cpp/pull/15434; llama-bench README (-fa default auto).
- [E1] EAGLE-3 spec-decode: arXiv:2503.01840 (up to 6.5× claimed); practical ~2–2.5×: developers.redhat.com/articles/2025/07/01/fly-eagle3-fly-faster-inference-vllm-speculative-decoding.
- [M1] MLX-class 1.5B-4bit ≈308 t/s on M4 Max: github.com/waybarrios/vllm-mlx/docs/benchmarks/llm.md.