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
3. .metal shader GEMM perf — **measured 2026-09-03 (goal.md §5e)**: q15
   pp512 under NN_BACKEND=metal = 94.5-105.6 tok/s vs cblas 230-280 (598 in
   its fast state) vs llama Metal 2390. Root causes: `nn_mm_f32` streams one
   8×8 tile per simdgroup over the whole K with no threadgroup reuse (DRAM
   traffic = T·in·out bytes = 7 GB per moe GEMM), the single-slot Wᵀ cache
   re-transposes the full f32 weight on every call (84 weights rotate per
   forward), and each GEMM is its own commit+wait (90-99 µs). The MPS
   fallback (new knob `NN_METAL_MM=mps`) is 3× faster than the shader
   (237-354 tok/s) but still below cblas. **Plan = iteration 47:**
   threadgroup-tiled bf16 GEMM (simdgroup_bfloat8x8 inputs, float8x8 acc —
   verified exact on M4 Pro), weights read in natural bf16 [out×in] layout
   with transposed simdgroup_load (no transpose pass, no f32 widen cache),
   X→bf16 on load, K-step 32, one command buffer per w1/w3/w2 group.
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
6. `NN_METAL_MM=mps` A/B knob ✅ (2026-09-03, branch perf/metal-anchors):
   forces the MPS GEMM path; both GPU paths gate-checked (q15_prefill256
   PASS, probes ≤3e-5) and cross-checked in test_metal.

^ This file is the living pipeline; update it as items ship.
