# docs/perf/llamadive.md — llama.cpp deep pass (b10675 @ 90c26fcd4)

Date: 2026-08-31. Local clone: ~/llama.cpp-bench (the exact build llama-bench is
measured with). Method: file-by-file read of ggml CPU backend + llama graph +
llama-bench semantics, then fresh interleaved measurements on the same M4.

## 0. THE ONE-LINE ANSWER

On **F16 GGUFs llama.cpp calls the same Accelerate cblas_sgemm we do**
(ggml/src/ggml-blas/ggml-blas.cpp:142 — CblasRowMajor, NoTrans, Trans, beta=0;
F16 weights are converted to f32 into wdata up front). The 2-6x pp gaps are not
the GEMM: they are (a) fused, chunked flash-attention instead of O(T^2) scalar
per-query loops, (b) every op threaded (n_tasks == n_threads incl. norms, rope,
softmax, attention, KV writes), (c) RUNTIME op fusion (RMS_NORM x MUL), (d) one
qkv GEMM + f16 KV cache with no per-token host loops, (e) a wave scheduler with
barrier-less work stealing inside each op.
On **Q8 GGUFs** they additionally run a 4x8 i8mm SMMLA GEMM (block_q8_0x4
interleave, both operands repacked, activation quantized once per layer) which is
**3.15x faster than their own f32/BLAS pp256 line on smol, 1.48x on qwen15** —
that is the same upside W4-real was chasing (we measured our early port at 125
GMAC/s; the layout subtleties are documented in 3.4 so a correct kernel is
copy-pasteable).

## 1. File-by-file read map (what is where)

| File | Role | Key content |
|---|---|---|
| ggml/src/ggml-cpu/ggml-cpu.c | dispatcher + scheduler | type_traits table (L216+), mul_mat chunk loop (L1164-1451), n_tasks per op (L2220-2458), graph plan (L2781+), fused ops (L3031-3063), thread loop (L3065-3138) |
| ggml/src/ggml-cpu/ggml-cpu.cpp | CPU backend glue | buffer types incl. REPACK/KLEIDIAI extras (L42-66) |
| ggml/src/ggml-cpu/ops.cpp | per-op compute | unary/binary/rope/norm + flash_attn_ext (one-chunk L8475, tiled L8713, reduce L9003) |
| ggml/src/ggml-cpu/quants.c + arch/arm/quants.c | q8_0 vec_dot | scalar fallbacks (quants.c:451), NEON i8mm 2x2 (arch/arm/quants.c:1150, vzip + 4x vmmlaq), SVE svdot 128/256 |
| ggml/src/ggml-cpu/repack.cpp | Q8/K-class 4x8 GEMMs | quantize interleave (L52-316, in particular q8_0_4x8 at L173: qs[(c*32)+(r*8)+i], d[4]), gemv/gemm 4x4/4x8 kernels (L799-2330) incl. the generic q8_0 4x8 loop (L2334) and hand smmla asm (L2380+), SVE svmmla q4xq8 (L3900+), repack buffer API (L4556-4836) |
| ggml/src/ggml-cpu/simd-gemm.h | tiny f32 GEMM microkernel | 4x4 RM/RN FMA ukernel used by tiled flash attn for QK^T and AV |
| ggml/src/ggml-cpu/vec.h | f16/f32 vector ops | SVE f16 dot with fma-widened (L142-207) — the decode-KV kernel |
| ggml/src/ggml-cpu/kleidiai/ | Arm KleidiAI (SME2) | M4 SMCU detection via hw.nperflevels (kleidiai.cpp:222-270), SME2 f32/i8/bf16 matmul kernels (kernels.cpp) — OPTIONAL alt backend, NOT the default llama-bench path |
| ggml/src/ggml-blas/ggml-blas.cpp | Accelerate backend | cblas_sgemm L142 + F16-to-F32 conversion in wdata (L90-117) |
| src/llama-graph.cpp | per-layer graph builder | flash_attn_ext node (L2564-2605), f16 mask (L38), rope (L1470) |
| src/llama-context.cpp | auto-FA | flash_attn AUTO resolves ON for CPU (L3660+); f16 KV |
| tools/llama-bench/llama-bench.cpp | bench | pp = prompt-only with -n 0 |

## 2. Optimization inventory -> nomnom gap

1. **Fused flash attention (tiled)**: Q/K/V tiles, KQ via f32 simd_gemm, online
   softmax over KV_TILE chunks, AV via simd_gemm, f16 KV, mask f16.
   -> nomnom prefill: per-query scalar loop over KV (prefill_attn_row_job,
   model.c:351) -> O(T^2) scalar dots + full scores tensor + scalar softmax.
   GAP IS THE pp256 COLLAPSE at T=512 (smol 860 -> 453 tok/s).
2. **Threaded every-op**: n_tasks=n_threads for MUL_MAT, RMS_NORM, ROPE,
   SOFT_MAX, FLASH_ATTN, CPY (ggml-cpu.c:2330-2362) with work-stealing chunks.
   -> nomnom prefill: only the attn-row pool is threaded; norms/rope/kv-setup/
   residual are serial per layer.
3. **Runtime fusion**: RMS_NORM x MUL fused (ggml-cpu.c:3043). -> nomnom: norm
   then separate mul passes.
4. **Activation quantization once per layer** (thread-partitioned from_float,
   ggml-cpu.c:1344-1355). -> nomnom prefill stays f32 (cblas), losing the Q8
   path entirely; W4-real port measured only 125 GMAC/s (layout bugs, see 3.4).
5. **Repack-at-load**: block_q8_0x4 layout stored in tensor buffers
   (repack.cpp:4726-4760), GEMM reads interleaved directly. -> nomnom repacks
   tiles on the fly per call (nn_repack_q8_tiles_4x8) — same idea, must match
   llama's exact layout for the kernel to hit smmla rate.
6. **2-row mmla vec_dot for decode** (arch/arm/quants.c:1168-1226, nrc=2): 2 q
   rows x 2 KV cols per call, 4 smmla per 32-block. -> nomnom decode gemv uses
   its own q8t_i8x8 / f16 tiled kernels — comparable idea, ours shipped.
7. **KV cache f16 + f16 mask + f16 vec_dot** (vec.h SVE fma-widened) for
   attention; KV written per-head contiguous. -> nomnom kv16 default; scalar
   kdot loop (kdot_pref) per q row.
8. **Single qkv projection**: llama graph builds q,k,v via one MUL_MAT per
   tensor but fuses the three weight side-by-side when arch allows; llama-bench
   F16 smol shows the BLAS path can do 1862 tok/s at pp256 even with 3 calls —
   the win is not the GEMM count, it is everything around it (see 6x qwen15).
9. **Scheduler**: one graph_plan allocates wsize once; threads advance node-by-
   node with barriers; inside MUL_MAT an atomic-chunk loop (L1426-1451) gives
   load balancing. -> nomnom: sequential per-layer C code; no graph; no waves.
10. **KleidiAI SME2 (M4)**: 2x2xVL i8/f32 GEMMs, SMCU-aware thread cap — the
    hardware ceiling; llama-bench does not enable it by default.

## 3. Fresh measurements (2026-08-31, same M4, same GGUFs)

### 3.1 pp tok/s: llama-bench -t 8 -p N -n 0 -r 2 vs nomnom 'prefill' (GEMM batch)
| model | llama pp128 | pp256 | pp512 | nom T128 | T256 | T512 | max gap |
|---|---|---|---|---|---|---|---|
| smol F16 | 1104.6 +-130 | 1862.4 +-164 | 1107.2 +-625 | 942.6 | 860.4 | 452.9 | 2.44x @512 |
| smol Q8  | 5867.7 +-36 | 5863.7 +-17 | 5520.2 +-65 | (f32-only) | | | Q8 3.15x their f32 |
| qwen15 F16 | 192.6 +-37 | 544.8 +-32 | 450.1 +-363 | 61.0 | 91.1 | 133.2 | 6.0x @256 |
| qwen15 Q8 | 465.7 +-4 | 804.7 +-2 | 784.0 +-4 | (f32-only) | | | Q8 1.48x their f32 |

Notes: llama f16 smol pp256 = 1862 tok/s means 0.137 s for 256 tokens;
nomnom = 0.298 s on the SAME cblas_sgemm. qwen15 pp256: llama 0.47 s vs
nomnom 2.81 s — 2.34 s of our wall is NOT GEMM (GEMM replay ~0.25 s).

### 3.2 cblas f32 anchor (microbench, Accelerate, threaded internally)
M=256: 2424/2329/2708/2689 GMAC/s at (576,1728),(1536,576),(576,1536),(4096,4096);
M=1: 277 GMAC/s (576,1728), 108 GMAC/s (1536,8960).

### 3.3 our prefill phase profile
NN_PROFILE does not currently cover the GEMM-batch path (only decode steps);
per-phase numbers for prefill are derived from the code path + 3.1. Profile
breakdown of DECODE shows qkv/moe dominate; prefill's O(T^2) attention is the
T=512 collapse driver (smol: 860 -> 453 tok/s at 2x tokens; qwen15: rate
*rises* with T = GEMM-bound until attention catches up).

### 3.4 W4-real i8mm kernel experiment (this session, /tmp/i8bench*)
- Layout per llama's own scalar loop (repack.cpp:2334): both operands block_q8_0x4
  qs[(k*32)+(out*8)+i], per-32-block d[4]. Hand smmla 4x4 version needs the
  operand vectors laid out exactly as the asm kernel (L2380+); naive attempts
  produced wrong numerics (vmmlaq lane mapping is transpose-sensitive) — do NOT
  hand-derive: copy llama's generic loop and let -O2 emit smmla, or copy the
  .inst asm block.
- Conclusion: llama's own Q8 vs F16 A/B (3.15x smol, 1.48x qwen15 at pp256)
  is the honest bound for a correct port — port the 4x8 kernel + repack into
  the W4-real prefill path (tolerance class only; re-pin fnv argmax).

## 4. Recommended ports (ROI order, each independently A/B-able)

P1. **Prefill flash attention clone (biggest)**: chunked KQ/V via small
    simd_gemm or 2 cblas calls per head-group + online softmax + f16 KV direct.
    Kills the O(T^2) scalar loops and the T=512 collapse. Tolerance-class
    (prefill already is); keep argmax fnv byte-identical (contract #8).
P2. **Thread the prefill layer loop** (norms, rope, kv store, residual) over
    m->tp like llama's n_tasks=n_threads.
P3. **Fuse qkv into one GEMM + fused bias** (concatenated weight, one cblas
    call) — fewer launches + better cache residency between GEMMs.
P4. **RMS_NORM x MUL fusion** (llama ggml-cpu.c:3031 equivalent).
P5. **W4-real prefill i8mm 4x8** (repack at load + per-layer quantize-A once) —
    only after P1-P4 so GEMM speed is not masked by the 2.3 s orchestration.
P6. KleidiAI/SME2 on M4 (stretch; SME2 adds ~2x over i8mm).

## 5. Answers to "why can't we match"

- F16: same GEMM, different ENGINE around it. llama = fused chunked attention +
  threaded ops + runtime fusion + zero per-token host loops; nomnom = serial
  layer loop + O(T^2) per-query attention + per-token bias/rope/kv host passes
  between cblas calls (cold caches compound it).
- Q8: llama additionally owns the i8mm 4x8 GEMM (3.15x over its own f32 line).
- Our decode already wins or ties (int8 1.12x, q8-class parity) — the gap is
  prefill-orchestration, and P1+P2 target exactly that.
