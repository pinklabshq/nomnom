# PR41 next steps — Mac TPS foundation pipeline

Status as of the perf/pr41-merged integration (commit c184d1d, Apple M4 Pro,
macOS 26.4). The matrix below is the "what next" list from PR41's own body,
the perf/gate-and-goal gap register (docs/perf/gaps.md), and AGENTS.md §5.
Items are ranked by speedup-per-effort on THIS machine; the spearhead config
stays Qwen2.5-1.5B resident, NN_TILED=1 NN_Q8=1.

Legend: ✅ done & gated · 🟡 scaffolded/partial · ⬜ open.

## From PR41 (Mac TPS foundation)

| Item | Status | Where | Notes |
|---|---|---|---|
| Backend registry nn_backend_t (cpu/accelerate/metal) + dispatch | ✅ | backend.c/h | matmul traffic routed through nn_backend_matmul_*; cpu default = perf kernels (bit-identity kept) |
| Metal MPS bootstrap (matmul_f32 / _T, zero-copy page-aligned) | ✅ | metal_backend.m | fixed swapped operands in _T (framework abort); test_metal 27/27 incl. zero-copy |
| Runtime backend autotune | ✅ (opt-in) | model.c NN_AUTOTUNE=1 | timed cpu/accelerate/metal microbench; deterministic availability pick remains the pinned default |
| Page-aligned allocators | 🟡 | model.c page_alloc/page_realloc | used for f32 widen caches (Metal zero-copy); KV cache + rest of resident blobs still malloc (apply next) |
| GGUF loader + dequant F32/F16/Q4_0/Q5_0/Q8_0/Q2_K..Q8_K | ✅ | gguf.c/h + test_gguf | layouts now llama-exact (fixed Q8_K half-d, Q2_K/Q3_K offsets); 29/29 incl. exact K-quant refs |
| IQ-quant dequant (IQ1_S, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ4_NL, IQ4_XS) | ✅ | gguf.c + iq_tables.h + test_gguf | classic gguf ids 20..27; grid codebooks verbatim from llama.cpp into shared header; exact replay/codebook checks 37/37 |
| Custom .metal matmul simdgroup_float8x8 cooperative matrices | ✅ (correctness) | metal_backend.m | runtime-compiled nn_mm_f32 + transpose kernels, GPU-resident Wf^T cache, zero-copy X/Y; wired into matmul_f32_T with MPS fallback; test_metal 36/36 incl. 896x4864. PERF NOT YET: smol T=256 prefill 0.50s vs 0.19s default (per-call command buffer; needs one batched encode per forward + persistent transposes) |
| In-shader quantized weight dequant (weights stay compressed) | ⬜ | .metal | the biggest bandwidth win for decode; needs the q8/q4 grid + dequant in-shader |
| Flash Attention Metal port + PagedAttention integration | ⬜ | .metal + model.c | CPU skeleton + gates done; wiring into model.c behind NN_FLASH_ATTN was left off (perf fused attention is default-on) |
| Safetensors/MLX metadata normalization + MLX index loader | ⬜ | st.c/gguf.c | name-normalization pass so one CLI path loads GGUF/ST/MLX |
| AMX/SME and I8MM/SDOT/SVE2 kernels | 🟡 | mac_accel.c | i8mm/sdot GEMMs exist (W4/P5); AMX evidence logged NULL; hand-asm sdot port is the open P5 tail |
| ANE co-execution, mps-flash-attention, speculative decoding | ⬜ | — | M7 spec-decode exists for the streamed trunk; batching/ANE later |

## From perf/gate-and-goal gap register (gaps.md, ranked)

| Item | Status | Notes |
|---|---|---|
| G3: lm_head takes the bf16 branch under NN_Q8 (branch-order bug) | ✅ (perf commit 3203241) | q8 lm_head reachable under NN_Q8; q15_q8 ref re-pinned at that commit |
| G1: q/k/v projections widened f32 + Accelerate per-call pool handshake | 🟡 | fused qkv (W5a) shipped; cblas pool handshake still noisy at short ctx |
| G2/G7 etc. (packed KV rows, threaded per-head decode) | ✅ | shipped in perf branch |
| P2 rope position cache / threaded elementwise | ✅ | shipped |

## Currently OPEN (work-in-progress, updated in session)

1. ~~G3 branch-order fix~~ ✅ done (perf 3203241); re-pinned.
2. Page-aligned KV cache → ✅ done (page_calloc, merge branch); remaining
   resident blobs (q8 tiles etc.) still malloc - Metal zero-copy finish.
3. ~~.metal shader GEMM perf~~ ✅ **iteration 47 (perf/metal-gemm)**: new
   `nn_gemm_bf16_T` tiled bf16 GEMM on the natural weight layout (no transpose,
   no f32 widen), zero-copy regions, async strided begin/end, single-copy
   mode. q15 pp512 in the NN_TILED+Q8 config: 242-261 → **614-615 tok/s at
   8.9 GB** (was 11.5-12.5 GB); gate 15/15 under `NN_BACKEND=metal`. The old
   f32 shader/MPS paths stay behind `NN_METAL_MM=shader|mps`.
   → **iteration 49 (perf/b1-staged-gemm)**: EXPLAINER B1 done - X staged to
   bf16 hi/lo ONCE per GEMM (nn_stage_bf16, same command buffer), 64×128
   tiles / 256 threads, double-buffered 32 KB + single-buffer 16 KB scheduler
   variants; the single-buffer two-tg-per-core scheduler WON the 5-mode
   interleaved A/B (+12-20% on every shape, bit-identical math) and is the
   default. NULL, stated loud: staging/tiles/double-buffering are kernel-rate
   neutral vs iteration 47 (3.15 vs 3.26 TF/s split; 5.45 vs 5.48 single-pass)
   - the kernel sits on a bf16-MMA issue wall; also null: f16-exact MMA
   variant, untransposed B load. Single-pass mode gate-evaluated e2e: FAILS
   the pinned refs (argmax flips on q15/smol prefill) → stays the tolerance-
   class A/B knob, default stays split. Remaining vs llama Metal (2390): one
   command buffer per layer (B2), GPU flash attention (B3).
4. ~~IQ-quant dequant~~ ✅ 6 types (IQ1_S, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ4_NL,
   IQ4_XS) + iq_tables.h reference header.
5. Metal bf16-widening GEMV shader ✅ (exact bits<<16 widen on GPU,
   per-row f32 acc, tiny-row CPU fallback; test_metal 50/50). **GPU decode
   offload is NOT the next use** (measured 2026-09-03): `NN_BACKEND=metal`
   does not touch the Q8/bf16-tiled decode paths today (bit-exact no-op),
   and by bandwidth it cannot win here — GPU stream 228 GB/s < CPU 248, the
   two share one pool (contended: CPU 43% / GPU 83% of solo), and per-matmul
   command buffers alone would cap GPU decode at ~50 t/s. Decode stays on
   CPU; revisit only with in-shader quantized GEMV + one command buffer per
   token.
6. `NN_METAL_MM` knob ✅: under the metal backend the f32 GEMM/GEMV run
   Accelerate by default (iteration 47); `=shader` / `=mps` re-route them to
   the GPU for A/B; all three gate-checked and cross-checked in test_metal.
7. Heterogeneous CPU+GPU GEMM split ✅ built (`gemm_hetero2`, `NN_METAL_SPLIT`,
   `NN_AUTOTUNE=1`) and **measured a null**: concurrent halves slow both
   engines ~1.7-2× (goal.md §5f) → default 1.0 (GPU-only). Keep for
   re-testing when the kernel is less bandwidth-heavy.
8. Per-change tok/s ledger: docs/perf/TPS.md (add a row with every change);
   live dashboard `make tps` + harness `make tpsbench` (PR #46).
9. ✅ iteration 48a: flash/pooled attention for every prefill chunk
   (start_pos > 0) - q15 pp1800 20 → 227 (CPU) / 454 (metal) tok/s - and the
   latent flash partial-tile score-stride bug fixed (any T%64 != 0 prefill was
   wrong); gate cases *_xprefill100 added (18 cases).

^ This file is the living pipeline; update it as items ship.
