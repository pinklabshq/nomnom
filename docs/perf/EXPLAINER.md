# nomnom — what we are building, what exists, why the gaps, what to do

*Written 2026-09-03 after PRs #44–#48. Numbers are from this machine (MacBook Pro,
M4 Pro 14-core, 24 GB); the live, always-current versions are on the dashboard
(`make tps`) and in `docs/perf/TPS.md`. Depth on every item: `SYSTEM_DESIGN.md`
(issue register + target architecture), `goal.md` (scoreboards), `log.md` (ledger).*

## 1. What we are building

**nomnom is a from-scratch LLM inference engine in C for Apple Silicon**, no
framework, no dependencies beyond libm/pthreads and the OS's own Accelerate and
Metal. The mission (restated by the owner on 2026-09-03, `goal.md §0`):

> Beat any and all inference engines on this Mac — llama.cpp in its most
> optimized configuration, MLX, anything — at the highest tokens/s achievable:
> decode, prefill, end-to-end, long context. Use the whole machine (CPU, GPU,
> unified memory). No holding back on formats or kernels. Correctness bar:
> tolerance-class vs a reference, argmax-exact gates per format, receipts for
> every format change.

What makes it *nomnom* rather than "llama.cpp again":

* **One copy of the weights, in unified memory, read by whichever engine is
  fastest for the op** — CPU cores for the bandwidth-bound decode, the GPU for
  the compute-bound prefill — with no conversions or copies at load. (The
  founding idea also covers streaming models larger than RAM from disk.)
* **Compression with receipts**: every quantized tensor carries its measured
  error; formats change only with a pinned correctness case and a quality trail.
* **Honest measurement as a product feature**: a perf-correctness gate with
  pinned token streams, noise floors on every number, a public ledger and a
  live dashboard, null results logged.

## 2. What exists today (plain words)

| layer | state |
|---|---|
| **Weights** | HuggingFace safetensors → one bf16 blob (page-aligned, registered once as a zero-copy Metal buffer). Int8 (Q8_0-class) tiles and f16 tiles are built at load for the CPU decode paths. GGUF reader (all K-quants + 6 IQ-quants) exists but is not yet the runtime's input. |
| **Decode (CPU)** | Resident int8 decode: NEON `sdot` 4×64 tile GEMVs on a spin pool, fused q/k/v, f16 KV cache, RoPE tables, bf16 lm_head. This is the "spearhead" config (`NN_TILED=1 NN_Q8=1`). |
| **Prefill** | Chunked (512) GEMM batch. Linear layers run on the **GPU**: a threadgroup-tiled bf16 Metal GEMM reading the blob directly (`NN_BACKEND=metal`), or Accelerate `sgemm` on CPU. Attention: CPU flash-style tiled kernel with online softmax (now for every chunk). Activations, norms, residuals: CPU thread pool. |
| **Correctness** | 18 pinned gate cases (token streams exact + logit probes), batch-vs-stepwise self-checks incl. chunked and partial tiles, 77-check Metal test, 234-line unit suite. Gate passes on the default path and under Metal. |
| **Tooling** | `tools/tps`: harness (records, phases, machine state, gate) + live dashboard with per-model graphs against the best llama.cpp configuration and MLX; `tools/gemm_bench`; `make membw`. |

## 3. What the numbers say (Qwen2.5-1.5B unless noted; tok/s; 2026-09-03)

| metric | nomnom best | llama.cpp best (config) | MLX | ratio to best |
|---|---|---|---|---|
| decode tg128 | 118 (CPU int8) | **180** (Q4_K_M Metal) · 123 (Q8_0 Metal) · 122 (Q8_0 CPU) | **214** (4-bit) · 133 (8-bit) | 0.55× |
| prefill pp512 | 620 (GPU) | **2507** (F16 Metal) · 2375 (Q8_0 Metal) · 527 (Q8_0 CPU) | — | 0.25× |
| prefill pp1800 | 444 (GPU) | **2355** (F16 Metal) · 313 (CPU) | — | 0.19× |
| decode @ depth 1800 | 88 | **163** (Q4_K_M Metal) · 118 (Q8_0 Metal) · 95 (CPU) | — | 0.54× |
| peak RSS (prefill) | 7.7 GB | ~1.7 GB (mmap'd Q8_0 GGUF) | ~1.8 GB (8-bit) | 4.5× more |
| SmolLM2-135M decode | **783** | 608 (CPU) · 438 (Metal) | — | **1.29× ✓** |
| Qwen2.5-0.5B decode | **329** | 332 (CPU) · 299 (Metal) | — | 0.99× |

Where we are ahead: small-model decode (the GPU's per-op overhead hurts
llama.cpp there; our CPU path has none) and CPU-class prefill (620 vs 527).
Where we are behind: everything that needs 4-bit weights or a fast GPU pipeline.

## 4. Why the gaps — root causes, not excuses

### 4.1 Decode at 1.5B: it is bytes per token, and we carry twice as many
Decode is bound by how many weight bytes must stream from DRAM per token,
divided by the bandwidth. Measured ceilings here: CPU ~248 GB/s, GPU ~228 GB/s,
and they **share one pool** (concurrently the CPU keeps 43% and the GPU 83% of
their solo rates). Our int8 path moves ~1.64 GB/token → a physical ceiling of
~150 tok/s; we run at 118 (79% of it), llama.cpp Q8_0 at 122–129 (same class,
same wall). **llama.cpp Q4_K_M and MLX 4-bit move ~0.9 GB/token** → their
180–214 tok/s is simply unreachable at int8. Beating them is a *format*
decision: a 4-bit weight path with in-kernel dequant. The remaining int8 gap
(118 → ~140) is scheduling overhead: ~200 barrier phases per token on the spin
pool, q/k/v still read as f32 in some paths, bf16 lm_head.

### 4.2 Prefill at 1.5B: compute-bound, and our GPU pipeline is young
Prefill is a GEMM problem: 2 × params × tokens FLOPs. llama.cpp Metal at 2500
tok/s is ~7.5 TFLOP/s effective. Our GPU kernel (iteration 47, 3 days old) does
3.2 TFLOP/s in its reference-class mode and 5.4 single-pass; Accelerate on the
CPU peaks at 3.3. On top of the kernel, ~30% of our prefill wall is spent
*between* GEMMs: attention, activations, norms and residuals run on the CPU
with one GPU command buffer per GEMM (each round trip ~0.1 ms plus a GPU
clock ramp). llama.cpp and MLX execute the **whole forward as one graph on the
GPU** — one command buffer, fused elementwise ops, no CPU round trips, and the
weights are dequantized in-shader from the compact quantized layout.

### 4.3 Small-model prefill (SmolLM2: 2.7k vs 20k)
Same cause, amplified: per-op overhead dominates tiny GEMMs. ~200 dispatch/sync
round trips per forward are ~20 ms of pure overhead in a 25 ms forward.

### 4.4 Long context (decode @1800: 88 vs 118–163)
Attention over 1800 keys runs on CPU per head with f16 KV and f32 dots, 12
head-jobs over 8 workers; llama.cpp chunks the KV range with partial reduces
(and the 4-bit configs again win on bytes).

### 4.5 Memory (7.7 GB vs ~1.7 GB)
We hold the bf16 blob (3 GB) *and* int8 tiles (1.6 GB) *and* f32 q/k/v/o
copies (1 GB) plus KV and scratch; llama.cpp mmaps one pre-quantized file.
Until 2026-09-03 we also built a 6 GB f32 expert cache for CPU prefill — that
pushed this 24 GB box into swap and made CPU prefill bimodal (2.5× swings).
The "single-copy law" (`SYSTEM_DESIGN.md §7.2`) is the fix; the Metal path
already lives by it.

### 4.6 Structural: what llama.cpp/MLX have that we don't (yet)
A compute graph executed by one backend scheduler; pre-quantized, mmap'd weight
files with zero load-time conversion; in-shader dequant for every quant type;
fused Metal kernels for attention/norm/activation; a decade (llama.cpp) or
Apple's own team (MLX) of kernel tuning. nomnom is ~6 weeks old and schedules
each op by hand. The gaps above are the *predictable* consequences of that,
which is good news: each has a known fix.

## 5. What we have to do — the GPU-first plan (decided 2026-09-03)

**Decision:** the whole forward moves to the GPU, one command buffer per
chunk/token, weights read in place from a single pre-packed quantized file.
The CPU stays the bit-exact authority, the oracle every kernel is gated
against, and a co-processor for independent work. Reasoning in `goal.md §0`.
Each phase is measured through `make tpsbench-all` and lands only gate-green.

| phase | work | metric moved | target (1.5B) |
|---|---|---|---|
| **A. Fair bench** (done in this PR) | same base checkpoint for every engine (MLX converted from it), exact token counts, provenance recorded, MLX rows replaced | all | apples to apples |
| **B1. GPU prefill kernel** (done, iteration 49) | stage activations to bf16 once per GEMM (today every threadgroup re-converts them), 64×128 tiles, double-buffered loads; single-pass mode gate-evaluated | pp512, pp1800 | GEMM 3.2 → 5-6 TFLOP/s ✗: levers null at kernel level (bf16-MMA wall), single-buffer scheduler won +12-20%; single-pass FAILS pinned refs (argmax flips) → stays opt-in. Details: log.md iter 49. |
| **B2. Whole layer on GPU** (done, iteration 50) | RMSNorm, RoPE, silu·mul, residual kernels; one command buffer per layer, then per forward; no CPU round trips | pp512, pp1800, small models | pp512 619 → ~1500 ✗; smol 2.6k → 10k+ ✗. Measured: q15 pp512 643.2 (metal bf16-act seq; ~4× behind llama F16 2512), fnv parity + gates green; ships as the B3/B4 substrate. Details: log.md iter 50. |
| **B3. GPU flash attention** (done, iteration 51) | Q·Kᵀ + online softmax + P·V in one kernel over f16/f32 KV (prefill; decode is B4) | pp1800, d1800 | pp512 → > 2500 ✗ (llama F16 Metal 2517 vs nomnom 733, 3.4× behind). Measured: q15 pp512 733 (+228% vs CPU), pp1800 562 (+77% vs CPU), fnv-exact gates (no re-pin). Details: log.md iter 51. |
| **B4. GPU decode** (done, iteration 52) | KV attention kernel (T=1 flash) + argmax on GPU, opt-in NN_DECGPU (GEMVs stay CPU: bandwidth wall) | decode | parity with llama Q8_0 Metal (123) ✓ already met by the CPU int8 decode (119-121). NULL: GPU decode attention d1800 13.2 vs CPU 19.8 tok/s (per-token CB round trips > attention compute); machinery ships as the B4 substrate. Details: log.md iter 52. |
| **F. Base rebuild** (started 2026-09-04, `phase_c_plan.md` §3; strangler `src/engine/`) | F0 design freeze (interfaces + §7 of SYSTEM_DESIGN rewritten); F1 `.nnq` v1 artifact + packer (mmap, receipts, residency set); F2 class-table kernels + CPU chunk-claim executor + arena/KV v2 + logits_rows; F3 one-CB GPU executor + new shaders (kv_store, embed_gather, split-key decode attn); F4 cutover + delete model.c forward/load | RSS, load time, all prefill rows, small-model decode, d1800 | forecasts, to be measured: RSS 7.6 → ≤ 2.5 GB (int8) / ~1.5 GB (q4); load 35 s → < 0.5 s; pp512 > 1000; smol prefill ≥ 8k; d1800 up from attention inside one CB |
| **C. 4-bit format with receipts** (lands ON the new base: C0 anchors/tooling in parallel with F0; C1 CPU q4 + receipts + own gate pins; C2 GPU q4 GEMV — plan §4) | Q4 affine g64 f16 scale+bias (MLX's exact format, plan §5.1), in-kernel dequant GEMV/GEMM, its own pinned gate case + KL trail; CPU sdot nibble kernels for the authority/fallback | decode, d1800, e2e | q15 decode ≥ 225 t/s (floor 185, labelled); d1800 ≥ 163; e2e > MLX 745 |
| **D. Pack once, mmap forever** | `.nnq` artifact: pre-quantized, page-aligned, mmap'd, zero conversion at load; drop the bf16 blob and every derived copy | RSS, cold start | 7.7 GB → ~1 GB (4-bit) |
| **E. Beyond llama/MLX (heterogeneous)** | speculative decoding with the draft on CPU while the target runs on GPU; second-stream attention on CPU; expert streaming for > RAM MoE models; KV compression | e2e, serving, > RAM | the frontier items - measured, never assumed |

Rules that stay: one change per measurement; gate green before and after;
every run through the harness so the dashboard and ledger tell the story;
null results stated as loudly as wins.
