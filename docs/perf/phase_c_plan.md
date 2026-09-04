# Next plan — rebuild the base (Phase F), then the 4-bit decode class (Phase C) on it

*Written 2026-09-04 after PRs #50–#54 (B1–B4 shipped). Handoff for the implementing
agent. Read `AGENTS.md`, `docs/perf/EXPLAINER.md §5`, `goal.md §0`,
`docs/perf/SYSTEM_DESIGN.md §5–§7`, `tests/perf/correctness.md` and
`tools/tps/README.md` first; every rule there still applies. Numbers are this
machine's (M4 Pro 14-core, 24 GB).*

**Owner direction (2026-09-04):** the codebase is small enough that architectural
decisions and a redesign of the whole system are welcome. Build a very strong base
before moving on; gains from the base itself are expected. No self-imposed limits:
like llama.cpp / vLLM, use every resource on the machine for the best inference speed.
The only fixed bars: honest measurement, and a pinned correctness case per weight
format.

## 0. Where we are (state at `main` 776e29f)

| metric (Qwen2.5-1.5B) | nomnom best | best external engine | ratio |
|---|---|---|---|
| decode tg128 | **120.5** (CPU int8, `cpu_tiled_q8`) | **213.6–220.2** MLX 4-bit · 167–180 llama Q4_K_M Metal · 121–129 llama Q8_0 | 0.55–0.72× |
| decode @ depth 1800 | 88 | 163 llama Q4_K_M Metal | 0.54× |
| prefill pp512 | 733 (GPU, `metal_tiled_q8`) | 2517 llama F16 Metal | 0.29× |
| SmolLM2 prefill pp512 | 2706 | 20580 llama F16 Metal | 0.13× |
| peak RSS (q15) | 7.6 GB | ~1 GB (MLX 4-bit), 1.7 GB (llama mmap) | 4–7× |
| load time (q15, int8) | ~35–45 s (quantize + repack at every load) | < 1 s (mmap) | — |

Small models are already won on decode (smol 800 vs 626, q05 336 vs 313).

**Root causes, from the measured record (EXPLAINER §4, SYSTEM_DESIGN §5):**
1. *Decode at 1.5B is bytes per token.* The int8 class streams 1.737 GB/token → roofline
   140 t/s; we sit at 84%. llama Q4_K_M / MLX 4-bit stream ~0.87–0.95 GB/token. **No
   tuning of the int8 path reaches 180, let alone 214.** A 4-bit format is required.
2. *Structure, not kernels, caps prefill and small models.* Each op is scheduled by
   hand with per-GEMM (prefill) or per-layer (decode, B4) command buffers; ~200 pool
   barrier phases per decode token; norms/activations/attention hop between CPU and
   GPU. llama.cpp and MLX execute the whole forward as one graph on one backend.
   B4's GPU decode lost for exactly this reason (28 CBs/token: 13.2 vs 19.8 t/s).
3. *Memory architecture.* The whole checkpoint is read into RAM, experts are copied
   out of it, int8 tiles + f32 widen copies + bf16 tiles coexist, prefill scratch is
   malloc'd per chunk, everything is quantized again at every load. llama/MLX mmap
   one pre-quantized file.
4. *Knob pile.* `NN_TILED NN_Q8 NN_KV16 NN_F16MAC NN_FUSED_QKV NN_GEMM_I8 NN_DECGPU
   NN_METAL_GEMM NN_BACKEND …` read via `getenv` inside the forward; the dispatch is
   an `if/else if` chain repeated at every op site in `model.c` (3,126 lines).

Causes 2–4 are the base. Cause 1 is the format. The plan fixes the base first
(Phase F) and lands the format as the first tensor class of the new base (Phase C),
so the 4-bit work is written once, on the architecture we keep.

## 1. What "a very strong base" means here (definition, checkable)

A build of nomnom is on the new base when ALL of these hold:

1. **One weight artifact, one copy.** A pre-packed, page-aligned, mmap'd file
   (`model.nnq`) holds every tensor exactly in kernel layout, with per-tensor dtype,
   layout id, offset and measured error receipt. Load = open + mmap + validate
   (< 0.5 s at 1.5B). No conversion, no second copy, ever; CPU and GPU read the same
   bytes (Metal `newBufferWithBytesNoCopy` on the mapping). RSS = touched pages +
   KV + one scratch arena. The ">RAM" founding feature is the mmap itself plus
   `madvise` policy — not a separate code path.
2. **Tensor classes, not knobs.** Every weight tensor has a *class* (bf16 tiles,
   int8 g32 tiles, q4 affine g64 tiles, f16 KV…) fixed in the artifact; the runtime
   picks kernels **once at load** into a per-tensor dispatch table (function
   pointers per op per backend). Zero `getenv` in the forward; one banner prints the
   effective configuration; contradictions refuse loudly.
3. **One op-list, two executors.** The model config compiles at load into a static
   per-layer op list (`rms, gemv{q,k,v}, bias, rope, kv_store, attn, gemv{o}+resid,
   rms, gemv{w1,w3}+act, gemv{w2}+resid`, then `final_rms, lm_head, argmax`) with
   explicit dependencies and fusion hints. A **CPU executor** runs it on one
   persistent pool with chunk-claim scheduling and barriers only at true
   dependencies; a **GPU executor** encodes the whole list into ONE command buffer
   per token (decode) or per chunk (prefill) with one serial compute encoder.
   Heterogeneous placement is a per-op attribute, not a code fork.
4. **Memory plan printed, not discovered.** One scratch arena sized from the config
   (T_max, ctx, vocab) and allocated once; KV cache f16 by default (f32 by class
   request), page-aligned per-layer slabs, ctx from config with explicit refusal.
5. **Correctness architecture unchanged in spirit, stronger in tooling.** The CPU
   reference kernels stay the authority; every fast kernel is a tolerance-class T1
   kernel with a fixture that kills a plausible bug; the perf gate's pinned token
   streams are the parity bridge between the old engine and the new; a KL trail vs
   bf16 with class-fair external controls is part of the harness; receipts are
   printed from the artifact.
6. **Portable.** Linux builds the CPU executor with scalar kernels; Apple-only
   kernels are behind stubs that refuse loudly; CI green on both.

## 2. Architecture decisions taken here (owner may veto before F1 merges)

* **Strangler, not in-place surgery.** The new engine lives in `src/engine/` next to
  the old `src/core/model.c`. The old engine keeps running the pinned gate cases;
  the new one must reproduce them (token streams exact per class, probes within
  thresholds). When every case passes on the new engine and the harness rows match
  or beat the old ones, `model.c`'s forward/load are deleted. The reusable kernels
  (`mac_accel.c`, `metal_backend.m` shaders, `bpe.c`, `gguf.c`, `st.c`, `quant.c`,
  `flashattn.c`, `pagedattn.c`, `pipeline.c`) are kept and moved, not rewritten.
* **Static op-list, not a graph compiler.** nomnom targets dense + MoE decoder
  transformers; a per-architecture builder producing a flat op array is simpler than
  ggml's dynamic graph and sufficient. MoE routing is one op with runtime indices.
* **Artifact format `.nnq` v1** (extends SYSTEM_DESIGN §7.1): magic `NNQ1`, JSON
  header (refuse-to-guess model config, tensor table: name, role, class id, shape,
  offset (16 KiB aligned), byte length, receipt {mean_rel, worst_rel, worst_row},
  sha256 of payload, provenance {source file, tensor, dtype}), then payloads.
  Classes in v1: `BF16_RAW` (embed, norms, biases), `BF16_T4x64`, `I8_G32_T4x64`
  (today's int8 tile layout, scales inline), `Q4A_G64_T4x64` (§5.1). Written by
  `nomnom pack <hf-or-oracle-dir> --class <policy.json> out.nnq` in C (same quantizer
  code the runtime would use; deterministic), verified by `nomnom verify out.nnq`.
* **GPU executor is the primary path for both prefill and decode** (the 2026-09-03
  GPU-first decision stands); the CPU executor is the authority, the Linux path, and
  the streaming/oracle path. Speed comparisons between the two are measured, not
  assumed (unified memory means the loser is never far behind on bandwidth-bound
  work).
* **Format for the 4-bit class: Q4 affine, group 64, f16 scale + f16 bias** — MLX's
  exact format (`~/models/mlx/qwen15-4bit/config.json`). Rationale in §5.1.

## 2b. What MLX and llama.cpp do that we don't — mechanisms adopted, with references

Read on 2026-09-04 from shallow clones at these commits: **mlx b636898**, **mlx-lm
4343e96**, **llama.cpp 8f83678** (all MIT). The implementer re-clones them (§10) and
reads the cited lines before writing the corresponding step. Port the *mechanism*,
cite the source file in a comment; never paste code.

The single most important finding: MLX's 214 t/s is **186 GB/s effective** (214 ×
0.868 GB) — 76% of this machine's DRAM ceiling. Our CPU int8 path already sustains 205
GB/s effective. Neither engine has a magic kernel; they have (a) half the bytes,
(b) no per-op sync, (c) no CPU on the critical path. The target of 225 t/s needs
195 GB/s effective at 4-bit bytes.

### Execution model (lands in F3; this is where B4's null came from)

| mechanism | MLX | llama.cpp | ours today → plan |
|---|---|---|---|
| Ops per command buffer | 40 ops or 40 MB on M4 Pro ('g' class), then commit and re-arm immediately — `mlx/backend/metal/device.cpp:600-627`, `:511-514`, `:558-562` | whole graph in `n_cb=1` (+1 main) command buffers; main thread encodes the first `max(64, 0.1·n_nodes)` nodes and commits so the GPU starts while the rest is encoded — `ggml-metal-context.m:465-486`, `:531-543`; `n_cb>2` warned against `:687-689` | 1 CB per GEMM (prefill) / per layer (decode) → **one CB per token/chunk (F3)**; decode may split into 2 CBs (head start) only if measured better |
| Encoder | ONE `computeCommandEncoder(DispatchTypeConcurrent)` shared by all kernels, created lazily — `device.cpp:576-584` | `computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent` — `ggml-metal-device.m:819-828` | encoder per op → **one concurrent encoder per CB** |
| Dependencies inside the encoder | RAW/WAR hazard sets; `memoryBarrier(BarrierScopeBuffers)` only when an input was a previous output — `device.cpp:345-378`, `:391-418`; buffers allocated `HazardTrackingModeUntracked` so the driver adds nothing — `allocator.cpp:15-16` | memory-range tracker, barrier only on overlap with a dst — `ggml-metal-ops.cpp:148-158`, `:221-226`, `ggml-metal-common.cpp:141-167`; plus a graph reorder within a 64-node window to widen concurrent sets — `ggml-metal-common.cpp:343-377` | implicit serial → **op-list carries explicit deps; executor emits one barrier per dependency epoch; independent ops (q|k|v, w1|w3) run concurrently** |
| CPU never waits | up to 10 CBs in flight (`transforms.cpp:25`, `:271-284`); completion handlers own buffer lifetimes (`eval.cpp:59-67`) | `graph_compute` returns after enqueue; the only wait is `synchronize` (`ggml-metal-context.m:253-256`, `:570-576`) | 7 `waitUntilCompleted` sites → **commit token t+1 before t completes; wait only when ids are needed** |
| Token never leaves the GPU | sampled `y` is a device array fed back into the next step; one `.item()` per token — `mlx-lm generate.py:454-470` | `ggml_set_rows` with device-side indices keeps the graph topology token-independent — `llama-kv-cache.cpp:1335-1350` | CPU reads argmax then gathers embedding → **`embed_gather` reads `didx` on the GPU (F3)** |
| Graph build cost | lazy graph, `mx.compile(shapeless=True)` for SwiGLU so one kernel serves L=2048 and L=1 — `models/activations.py:9-11` | graph reuse: skips build + alloc when the ubatch shape matches — `llama-context.cpp:1341-1382`, `llama-graph.cpp:1403-1433` | rebuilt by hand every token → **static op-list built once at load (F2); per-token work = parameter pokes** |
| Resource references | `commandBufferWithUnretainedReferences` — `device.cpp:323`, `:559` | same — `ggml-metal-context.m:532`, `:551` | default retained → **unretained** |
| Kernel params | `setBytes` into `constant` address space, no buffer — `device.h:63-81` | same pattern (`args` structs) | mixed → **`setBytes` for all scalars/strides** |
| Function constants | `has_mask`, `do_causal`, `blocks`, `align_M/N/K`, `has_w` baked per variant, cached by specialized name — `sdpa_vector.h:7-13`, `quantized.h:6-8`, `device.cpp:692-733` | `FC_MUL_MM+0..5`, `FC_FLASH_ATTN_EXT_*`, `FC_BIN` — `ggml-metal-device.cpp:786-800`, `:1727-1746`; pipelines cached per specialization `:744-757` | runtime branches in kernels → **function constants for bounds/fusion flags; pipeline cache keyed by name+constants** |

### Memory (lands in F1/F2)

| mechanism | source | plan |
|---|---|---|
| Weights wired: `MTLResidencySet` with a standing `requestResidency`, attached to the queue at commit | `mlx/backend/metal/resident.cpp:49-66`, `:222-238`, `device.cpp:516-519`; mlx-lm sets `set_wired_limit(max_recommended_working_set_size)` for the whole generation — `generate.py:223-260` | llama: one set per buffer + a **5 ms heartbeat re-requesting residency** (`ggml-metal-device.m:981-999`, `:2006-2025`), refreshed per graph (`ggml-metal-context.m:471`) | **F1: the mmap'd `.nnq` mapping and the KV/arena buffers go into a residency set; keep-alive on every token.** This box runs with 3–5 GB swap in use — page faults on 0.87 GB of weights re-read every token are a real jitter source we have never measured |
| Shared no-copy buffers over page-aligned host memory | `allocator.cpp:207-218` | `newBufferWithBytesNoCopy … StorageModeShared` over `vm_allocate`d memory — `ggml-metal-device.m:2050-2067`, `:2107-2113` | we already do this for the blob; **F1 extends it to the whole artifact + arena** |
| Zero allocation in steady state | size-bucketed buffer cache, page-aligned sizes, 1 MiB heap for <256 B — `buffer_cache.h:30-45`, `allocator.cpp:124-176`, `allocator.h:51-52` | ggml allocator plans the graph's buffers once | per-chunk malloc → **arena (F2)** |
| KV cache | `[B, kv_heads, seq, head_dim]`, preallocated in 256-slot steps, `offset` is the only state, attention walks keys by a runtime `k_seq_stride` so no copy/contiguity in seq — `models/cache.py:325-355`, `scaled_dot_product_attention.cpp:388-391` | one 3-D tensor per layer, row = whole GQA-flattened K vector per slot, F16 default, 4-D view re-splits heads without copy — `llama-kv-cache.cpp:233-234`, `:1278-1283`; `common.h:341` | ours is close (kvd-wide rows, f16 opt-in) → **F2: f16 default, page slabs, ctx from config; trim = offset decrement (this is what makes speculative rewind free later)** |
| Prefill never computes prompt logits | prefill evals only `[c.state for c in cache]`; the lm_head over 2048 rows is dead code — `generate.py:424-450` | `llama_batch_get_one` requests logits for the last token only; llama-bench `-p` times that | we compute a T×V `logits_batch` (311 MB at q15/512) and argmax every row → **F2: `logits_rows` option; harness prefill = last row only; the gate keeps all-row argmax pins via the test binary** — ~11% of pp512 wall (2·512·1536·151936 FLOP at 3.15 TF/s ≈ 76 ms of 700) plus 311 MB RSS, for free |

### Decode GEMV (lands in C1/C2) — the 4-bit kernel design, both engines agree

| mechanism | MLX `qmv_fast` (`mlx/backend/metal/kernels/quantized.h`) | llama `mul_vec_q_n_f32_impl` (`ggml/src/ggml-metal/kernels/mul_mv.metal`) | our C2 kernel |
|---|---|---|---|
| Work mapping | 2 simdgroups × **4 rows per simdgroup**, 32 lanes stride K, 16 nibbles (2 uint32) per lane per step, K-block 512 — `:769-796`; grid = N/8 threadgroups of 64 threads — `quantized.cpp:490-492` | `N_R0_Q4_0=4` rows per simdgroup, `N_SG=2`, 2 threads per 32-block, 16 blocks in flight per simdgroup — `mul_mv.metal:230-271`, `ggml-metal-impl.h:30-31` | **same: 2 SG × 4 rows (= one of our 4-row tiles per simdgroup), lanes stride the 64-k tiles; 64-thread threadgroups; grid N/8** |
| x placement | **registers only** (`thread U x_thread[16]`), reused across the 4 rows; **no threadgroup memory, no barriers** — `:782`, `:797-814` | `yl[16]` register cache — `:274-282` | **registers, not threadgroup memory** (the C2 draft said threadgroup — change it) |
| Nibble decode | **no shifts**: x pre-scaled by 1, 1/16, 1/256, 1/4096 in `load_vector`, then `x·(word & 0x000f/0x00f0/0x0f00/0xf000)` on uint16 words — `:62-70`, `:235-244` | identical trick — `:85-100`, `:274-282` | **same; the pre-scale follows our byte↔k mapping (byte j = k j low, k j+16 high)** |
| Affine / offset | `scale·accum + bias·Σx`, one FMA per row per block; Σx computed during the x load — `:289`, `:62-70` | `-8` folded as `sumy·(-8)` per block — `:100` | **`s·acc + b·Σx`; no −8 on the GPU at all (unsigned q, affine bias)** |
| Accumulate / reduce | fp32; `simd_sum` per row, lane 0 stores — `:780`, `:816-821` | fp32; `simd_sum` — `:296-302` | same |
| Alignment fast path | `qmv_fast` needs K%512==0 and N%8==0, else `qmv` (8 values/lane, K-block 256); tail handled by sliding the last tile back instead of predication — `quantized.cpp:145-149`, `quantized.h:858` | grid rounds up | q15 w1/q/k/v/o: K=1536 ✓; w2: K=8960 (=17.5×512) → the 256-block variant; **implement K-block 256 (8 nibbles per lane) as the general kernel, 512 as the fast variant, pick at load** |
| lm_head | tied `QuantizedEmbedding.as_linear`, and every mixed recipe keeps lm_head at 6 bits — `qwen2.py:174-177`, `convert.py:72-73` | Q4_K_M keeps `output.weight` at Q6_K | **policy knob exists (`lm_head: I8_G32`); measure both, ledger both** |
| CPU sdot path | — | Q4_0×Q8_0: `and`/`shr` unpack + `vsubq_s8(…,8)` then two chained `vdotq_s32` per 32-block — `ggml-cpu/arch/arm/quants.c:531-569`; repack variant stores nibbles **XOR 0x88** ("bias offset form to pure sign form … saves subtract operations") and uses `vdotq_laneq_s32` on `b<<4` / `b&0xf0` with `vcvtq_n_f32_s32(ret,4)` — `repack.cpp:2742-2781`, `arch/arm/repack.cpp:212-271` | **C0 ubench A/B: plain nibbles + `vsubq_s8` vs XOR-8 storage + `laneq` dots. XOR-8 changes the artifact bytes (GPU would need signed decode), so this A/B must finish before F1 freezes the class** |

### Small-batch middle rung (lands with speculative decoding, Phase E — recorded now so the class table has a slot)
llama: `mul_mv_ext` for 2–8 tokens — weight chunk loaded once, dotted against up to 5
token rows, `simd_shuffle_down` reduce — `mul_mv.metal:601-701`, selection
`ggml-metal-ops.cpp:2383-2451`; MLX: `qmv_wide` for M≥2 (up to 5 vectors per
threadgroup) and `qmv` vs `qmm` switch at M=13–15 on this chip class —
`quantized.cpp:85-143`, `:558-578`, `quantized.h:1029-1071`. Ours: GEMV (T=1) and
GEMM (T≥64) only → the cliff at 2–8 tokens is exactly where speculative decoding lives.

### Prefill GEMM (lands in F3 A/B; the class decision is the owner's §7.4)

| item | MLX | llama.cpp | ours |
|---|---|---|---|
| Operand precision | half/bfloat operands in threadgroup memory, **fp32 accumulate** in `simdgroup_multiply_accumulate` — `steel/gemm/mma.h:451-483`, `quantized.h:636-647` (quantized weights dequantized to T=half into `Ws`) | quantized 4×4 tiles dequantized to **half** into `sa`, `simdgroup_half8x8`, fp32 `mc[8]` accumulators — `mul_mm.metal:231-251`, `:290-314`, `:746-754` | bf16 hi+lo **two MMA passes** (reference class) at 3.15 TF/s vs single pass 5.45; both external engines are single-pass tolerance-class. This is the sign-off item |
| Tile | quantized `qmm_t`: BM=BN=BK=32, WM=WN=2, 128 threads, `BK_padded=40` to break bank conflicts — `quantized.h:1197-1222`, `:1926-1929`; bf16 steel on 'g' class: 64×32×32, wm=2 wn=2 — `matmul.cpp:90-110` | 64×32 output, K-step 32, 128 threads (4 SG each 32×16), 6 KB smem, tiles **pre-swizzled into 8×8 blocks** so `simdgroup_load` is a straight read, direct `simdgroup_store` epilogue on the aligned path — `mul_mm.metal:163-168`, `:245-264`, `:317-325`, `ggml-metal-device.cpp:813-816` | 64×128, 256 threads, 16 KB (B1 found occupancy binding) → **F3 A/B: 64×32/128-thread tile with 8×8 pre-swizzle, both classes, via `gemm_bench`** |
| Skinny shapes | split-K targeting ~512 threadgroups, partials reduced — `quantized.cpp:1134-1151` | — | our q/k/v (N=256) GEMMs under-fill the GPU → **split-K or fused q|k|v GEMM** |
| Batch routing | M<13–15 → vector kernels — `quantized.cpp:1804-1813` | ne11==1 mv; 2–8 ext; >8 mm — `ggml-metal-common.cpp:9-16` | **op-list picks kernel by T at encode time** |

### Attention (lands in F3)

| item | MLX | llama.cpp | ours |
|---|---|---|---|
| Decode | `sdpa_vector`: 1 query row per 1024-thread threadgroup = 32 simdgroups striding keys, online fp32 softmax in registers, 32×32 transpose through threadgroup memory then `simd_sum` — `sdpa_vector.h:43-176`; 2-pass split (`blocks`=32/64 as a function constant) only for GQA ≥ 4096 on 'g' class — `scaled_dot_product_attention.cpp:489-527`, `:877-884` | `flash_attn_ext_vec`: KV split across **32 workgroups × nsg simdgroups** (nsg doubles per 2048 keys), then a reduce kernel doing the online-softmax merge — `ggml-metal-ops.cpp:3601-3607`, `fa.metal:1340`, `:2256-2296`; GQA head→kv-head by arithmetic, no broadcast — `fa.metal:1261-1265` | B4 reused the prefill kernel with T=1: one threadgroup per (row, head) = **12 threadgroups on a 20-core GPU**. This under-fill, not the round trips alone, is why d1800 lost → **F3: split keys across ≥32 threadgroups + reduce, like both engines** |
| Prefill | full kernel `bq=32, bk=16/32, wm=4` — `scaled_dot_product_attention.cpp:236-241` | `Q=8 rows × C=64 keys` per pass, nsg=4/8 by head dim, plus a **mask-block prescan that skips fully-masked (causal lower-triangle) blocks** — `ggml-metal-impl.h:112-113`, `fa.metal:124-181`, `ggml-metal-ops.cpp:3406` | ours: 1 threadgroup per (query row, head), 64-key chunks → **F3 A/B: 8 query rows per threadgroup; causal block skip** |
| Norm / RoPE / act | `rms_norm` fused (x cached in registers, weight multiply folded, **in-place** via buffer donation) — `rms_norm.metal:33-72`, `normalization.cpp:31-41`; RoPE `inv_freq = exp2(-d·base)` computed in-kernel, offset read from a device array, 4 heads per thread, in place — `rope.metal:97-168` | `rms_norm`+mul(+add) fused by name (`F=1..3`), float4 variant when ne00%4==0 — `norm.metal:104-174`, `ggml-metal-ops.cpp:4119-4174`; ADD chains up to 8 fused — `:3829-3878`; `swiglu` one pass — `unary.metal:260-281` | we have rms/rope/act/resid as separate kernels → **F3: fuse rms+gamma (have), resid into GEMV epilogue, act into the gate GEMV, rope reading `pos` from a device buffer** |

### Host loop (lands in F3/F4)
mlx-lm: one thread-local stream for generation (`generate.py:219-220`); prefill in
2048-token chunks leaving one token for the first decode step (`:424-450`);
`mx.clear_cache()` every 256 steps (`:467-468`); `set_wired_limit` for the whole run.
llama-bench: `tg` = `n_gen` × (`llama_decode` of one token + `llama_synchronize`),
one warm-up token before the reps (`llama-bench.cpp:2202-2221`, `:2426-2431`) — our
harness's "pass 0 discarded" is the same convention.

## 3. Phase F — the base (ordered; each step = branch `arch/f<N>-…`, PR, gate green, harness rows, log.md entry)

Effort is agent-days on this machine; nothing here waits on a human except the
sign-offs in §7.

### F0 — Design freeze and scaffolding (1 day; `arch/f0-design`)
* Update `SYSTEM_DESIGN.md §7` to this document's decisions (GPU-first executor,
  `.nnq` v1, op-list, tensor classes incl. Q4A_G64). Write `src/engine/README.md`
  with the module map below and the interfaces as C headers (compiling, unimplemented
  bodies return -1):
  ```
  src/engine/nnq.h        artifact reader/writer: nnq_open(path) -> mmap + table; nnq_tensor(name); nnq_verify()
  src/engine/tensor.h     nn_tensor { class, shape, ptr (into mmap), receipt }; class table with bytes/weight, tile geometry
  src/engine/ops.h        nn_op { kind, inputs[], output, tensor*, attrs (fusion: bias/resid/act), deps }, nn_oplist_build(cfg)
  src/engine/kernels.h    per-class kernel table: gemv/gemm/gemv3/gate per backend; rms/rope/attn/act/argmax
  src/engine/exec_cpu.h   pool v2 + chunk-claim executor over an oplist
  src/engine/exec_gpu.h   one-CB executor over an oplist (generalises nn_metal_seq_*)
  src/engine/arena.h      scratch plan + allocator; kv.h: KV cache v2 (f16 slabs)
  src/engine/engine.h     nn_engine_open(path, opts) / step(token, pos) / prefill(ids, n) / logits / close
  ```
* Fixture plan: which existing gate cases prove parity for which module (table in the
  README). Decide the effective-config banner format. No perf claims.

### F1 — Artifact and packer (2–3 days; `arch/f1-nnq`)
* `nomnom pack`: reads the oracle dir (today's `tools/real_to_oracle.py` output; the
  HF safetensors reader `st.c` can be wired later) and a policy JSON (`{"default":
  "I8_G32", "lm_head": "I8_G32", "embed": "BF16_RAW", …}`), quantizes with the pool,
  writes `.nnq` with receipts and sha256s. Classes: BF16_RAW, BF16_T4x64, I8_G32_T4x64
  (reuse `nn_repack_q8_tiles` math; scales inline, 4×32 int8 + 4 f32 = 144 B tiles),
  Q4A_G64_T4x64 (§5.1). `nomnom verify` re-hashes and re-profiles a sample.
* `nnq.c` reader: `open`, `mmap(PROT_READ)`, header validate (refuse-to-guess: every
  required config key, tensor set complete for the architecture, alignment, sizes),
  `madvise(WILLNEED)` policy flag, Metal region registration of the whole mapping
  **plus an `MTLResidencySet` holding the mapping, KV slabs and arena** (§2b Memory:
  MLX `resident.cpp:49-66`; llama `ggml-metal-device.m:2006-2025` with its 5 ms
  keep-alive `:981-999`). `NN_NO_RESIDENCY=1` knob for the A/B; measure decode
  spread with and without it on this swap-loaded box — that number has never been
  taken.
* Tests `tests/test_nnq.c`: roundtrip; corrupt header/offset/alignment refused with the
  field named; tensor missing refused listing all missing; receipt reproduces
  `nn_quant_profile` on the source; pack is byte-deterministic (sha256 of two packs
  equal).
* Measure and log: pack time, file sizes per class (q15 int8 ≈ 1.74 GB, q4 ≈ 0.87 GB),
  open time (< 0.5 s), RSS after open (≈ 0).

### F2 — Kernels behind a class table; CPU executor (3–4 days; `arch/f2-cpu-exec`)
* `kernels.c`: register today's CPU kernels per class (bf16 tiles, int8 tiles; q4 slot
  empty until C1) — `gemv`, `gemv3` (fused q|k|v), `gate` (w1+w3+act), `gemm` (prefill:
  Accelerate sgemm on the fly-widened tiles or the i8mm path where it wins), plus
  rms, rope (table), decode attention (f16/f32 KV), prefill flash attention, silu,
  argmax. Reference (scalar) variants for every op on Linux.
* `ops.c`: op-list builder for the dense-clamped Llama/Qwen family and the MoE oracle
  (router + expert ops with runtime indices).
* `exec_cpu.c`: ONE persistent pool (`pipeline.c` spin pool is the seed), N = P-core
  count (8 here; `NN_PW` override honoured), work items = (op, chunk) behind one
  atomic cursor, barrier only where the op-list marks a dependency (attention needs
  q/k/v; FFN needs o). Park after ~50 µs idle (`os_sync_wait_on_address`; condvar
  fallback). Measured target: barriers per token 197 → ≤ 60 at q15; smol decode
  800 → ≥ 950 (the per-phase overhead is the smol wall — SYSTEM_DESIGN §2).
* `arena.c` + `kv.c`: printed plan; f16 KV default; A3 fixed (ctx refusal); trim =
  offset decrement (mlx-lm `cache.py:378-381`).
* **Prefill computes logits only for requested rows** (`logits_rows`: last row for the
  harness and `generate`, all rows for the gate binary) — both external engines do
  this (§2b Memory); ~11% of pp512 and the 311 MB `logits_batch` go away. Record the
  before/after in the same session; the pinned prefill refs are unaffected because
  the gate asks for all rows.
* `engine.c` + CLI: `nomnom run <file.nnq> …` subcommands mirroring `generate`,
  `modelbench`, `prefill` so `tools/tps/run.py` can drive the new engine with a
  `--engine new` switch (configs in `models.json` get an `"artifact"` path).
* **Parity gate:** `tests/perf/correctness.sh` gains an `ENGINE=new` mode running the
  same cases against `.nnq` artifacts packed from the same oracle dirs, compared to
  the SAME pinned refs. Required: `q15_q8`, `q15_q8_kv16`, `smol_tiled`,
  `smol_tiled_long`, `q15_prefill256`, `smol_prefill256`, `oracle_default`,
  `oracle_xprefill*` all pass (bf16-tile class ↔ `NN_TILED`, int8 class ↔ `NN_Q8`).
  A flip is a bug in the new engine until proven a near-tie.
* Measure: `cpu_tiled_q8` vs new-engine int8 rows same session — decode must be ≥ old
  (target +5–10% from barrier removal), prefill ≥ old, RSS ≤ 2.5 GB at q15 (int8),
  load < 0.5 s.

### F3 — GPU executor: one command buffer per token / per chunk (3–4 days; `arch/f3-gpu-exec`)
* `exec_gpu.m`: walks the op-list and encodes every op into ONE `MTLCommandBuffer`
  (`commandBufferWithUnretainedReferences`) with ONE
  `computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent`; the op-list's
  explicit deps drive `memoryBarrierWithScope:MTLBarrierScopeBuffers` — **one
  barrier per dependency epoch, none between independent ops** (q|k|v GEMVs, w1|w3)
  — exactly MLX `device.cpp:391-418` / llama `ggml-metal-ops.cpp:221-226`. Start
  with a serial encoder as the correctness baseline (`NN_GPU_SERIAL=1` retained),
  then switch to concurrent and prove bit-equal streams. All scalars via
  `setBytes`. Existing shaders are reused: stage + GEMM (prefill), rms, rope, act,
  resid, addbias, flash attention (prefill), argmax. New shaders: `kv_store` (roped
  k/v rows into the f16/f32 cache at pos), `embed_gather` (x = b2f(embed[didx])),
  **`attn_decode_split`** (keys split across ≥32 threadgroups × simdgroups with an
  online-softmax reduce kernel — llama `ggml-metal-ops.cpp:3601-3607`,
  `fa.metal:2256-2296`; MLX `sdpa_vector.h:43-176`; B4's one-threadgroup-per-head
  kernel under-filled the GPU), and per-class **GEMV** kernels for decode: bf16
  tiles and int8 tiles first (q4 in C2), all in the MLX `qmv_fast` shape (§2b Decode
  GEMV). Epilogue fusion flags on the GEMV/GEMM kernels: `+bias`, `dest += y`, gate
  `act(y1)*y3`, multi-matrix (q|k|v) by threadgroup range — so a q15 decode token is
  ≈ 283 dispatches. RoPE reads `pos` from a device buffer (MLX `rope.metal:100`) so
  nothing per token is host-patched except the CB submit.
* **Prefill GEMM A/B through `gemm_bench`** (kernel-level, same session): our
  64×128/256-thread/16 KB tile vs a llama-shaped 64×32/128-thread/6 KB tile with
  8×8 pre-swizzled threadgroup layout and direct `simdgroup_store` epilogue
  (`mul_mm.metal:163-168`, `:245-264`, `:317-325`) vs MLX steel 64×32×32 wm=2 wn=2
  (`matmul.cpp:90-110`). Both classes (split hi+lo, single-pass). Ship the winner per
  class; log the table. Fused q|k|v GEMM (one dispatch, N=2048) for the under-filled
  N=256 shapes. Prefill flash A/B: 8 query rows per threadgroup + causal block skip
  (llama `fa.metal:124-181`).
* Pipelining: token t+1's CB is encoded and committed before token t completes (its
  `embed_gather` reads `didx` written by t; queue order guarantees); the host waits
  only when it needs ids. `--sync` mode retained for debugging.
* Prefill: chunk = one CB (rms → q/k/v GEMM → bias → rope → kv_store → flash → o GEMM
  + resid → rms → w1/w3 GEMM + act → w2 GEMM + resid) × layers → final → lm_head. No
  CPU round trip inside a chunk. Small models included (the smol exclusion goes away
  once there is no per-op overhead to exclude for; measure).
* Tests: every new shader vs its CPU op (bit-identical where the contract says so:
  kv_store, embed; tolerance-class for GEMVs); non-zero buffer offsets; decode-shape
  regressions; pipelined vs sync streams identical.
* Gate: `ENGINE=new NN_BACKEND=metal` on the same pinned refs (prefill and decode
  cases; the GPU stream's fnv must equal the CPU class refs at depth 32/64, probes
  within thresholds — B3/B4 precedent: the tolerance-class GPU ops flipped no pinned
  argmax so far).
* Measure (same session, llama + MLX interleaved): q15 decode int8 on GPU vs CPU
  executor (bandwidth-equal; the one-CB design is what B4 lacked — expect parity to
  +10%), q15 prefill pp512 (target > 1000 from removing the CPU-side ~30% and the
  per-chunk sync; the GEMM kernel itself is unchanged), smol prefill (target ≥ 8k: the
  per-op overhead was the whole wall), d1800 with GPU attention in the CB.

### F4 — Cut over and delete (1–2 days; `arch/f4-cutover`)
* All gate cases green on the new engine for both executors; harness matrix
  (3 models × int8/bf16 classes × 5 metrics) ≥ old within spread. Then: delete
  `model.c` forward/load and the env-knob pile, move the surviving kernels, make
  `nomnom pack` + `nomnom run` the CLI, `tools/real_to_oracle.py` feeds `pack`.
  Update README, AGENTS.md §4, EXPLAINER §2/§5, `models.json` configs (class names
  replace env sets), TPS.md note. Legacy oracle fixtures (m5/m8/m11) are packed to
  `.nnq` in `make fixtures`.
* Acceptance: `make test` green on macOS and Linux CI; perfgate all cases on the new
  engine ×2 executors; line count of `src/engine/` + kernels < today's `src/core/`;
  RSS q15 int8 decode ≤ 2.5 GB; load < 0.5 s; no decode/prefill row regressed.

Gains expected from the base alone (to be measured, not claimed): RSS 7.6 → ~2.5 GB
(int8) / ~1.5 GB (q4), load 35 s → < 0.5 s, small-model decode and every prefill row
up from the removed per-op overhead, d1800 up from GPU attention inside one CB,
zero per-load quantization, one CLI.

## 4. Phase C on the new base — the 4-bit decode class

Format (§5.1) is decided now so F1's packer and F2's class table include the
`Q4A_G64_T4x64` class from the start; only its kernels come later.

### C0 — Evidence and tooling (half a day; can run in parallel with F0/F1; `perf/c0-q4-tooling`)
1. Class-matched anchors:
   ```bash
   llama-quantize ~/models/gguf/qwen15.gguf ~/models/gguf/qwen15_q4_0.gguf Q4_0
   llama-quantize ~/models/gguf/qwen.gguf   ~/models/gguf/qwen_q4km.gguf   Q4_K_M
   llama-quantize ~/models/gguf/smol.gguf   ~/models/gguf/smol_q4km.gguf   Q4_K_M
   ```
   Add to `tools/tps/models.json` gguf maps; extend `run.py`'s CPU job to also run
   `("cpu","q4_0")` for q15. Run `python3 tools/tps/run.py --change "C0 anchors: llama Q4_0/Q4_K_M" --models q15,q05,smol --configs none --metrics decode,d1800 --llama --mlx`.
   **Decision input:** llama CPU Q4_0 tg128 on q15 ≥ 150 → CPU q4 GEMV is a contender;
   < 130 → the CPU q4 kernel is authority-only and tuning effort goes to the GPU GEMV.
2. `tools/kl_trail.py` (pattern: `docs/perf/a6_analysis.py`): two ref dirs captured
   with the same prompt → per-probe KL(ref‖cur), max|Δlogit|, top-1 agreement, mean.
   `tests/perf/correctness.c` gains optional `NN_GATE_PROMPT_IDS=<file>` (whitespace
   ids) replacing the LCG prompt; default and pinned cases unchanged. Natural prompt:
   ```bash
   llama-tokenize -m ~/models/gguf/qwen15.gguf -f docs/perf/refs/trail_prompt.txt --ids > docs/perf/refs/trail_ids_q15.txt
   ```
   (`trail_prompt.txt` = a few pages of ordinary English prose you write; committed.)
   Class controls, same text, logged beside ours:
   ```bash
   llama-perplexity -m ~/models/gguf/qwen15.gguf      -f docs/perf/refs/trail_prompt.txt --kl-divergence-base /tmp/q15_f16.kld
   llama-perplexity -m ~/models/gguf/qwen15_q4km.gguf -f docs/perf/refs/trail_prompt.txt --kl-divergence /tmp/q15_f16.kld
   llama-perplexity -m ~/models/gguf/qwen15_q8.gguf   -f docs/perf/refs/trail_prompt.txt --kl-divergence /tmp/q15_f16.kld
   ```
3. Prototype the CPU q4 GEMV in `tools/ubench.c` (`gq4 <in> <out> <reps> [W] [stream]`,
   bytes counted at 0.5625 B/weight) BEFORE F2 lands — it de-risks the format
   independently of the architecture. Record GB/s vs `gq8` on 1536×8960 and
   1536×151936. **Go/no-go for the CPU perf claim:** ≥ 190 GB/s projects ≥ 210 t/s;
   < 150 → try USDOT (`vusdotq_s32`), 8-row blocks, 2-block unroll; log nulls.
   **Also A/B the llama repack trick here, before F1 freezes the class bytes:** plain
   nibbles + `vsubq_s8(…,8)` (llama `quants.c:531-569`) vs nibbles stored XOR 0x88
   with `vdotq_laneq_s32` on `b<<4` / `b&0xf0` and `vcvtq_n_f32_s32(ret,4)`
   (`repack.cpp:2742-2781`, `arch/arm/repack.cpp:212-271`). XOR-8 storage makes the
   GPU decode a signed nibble (breaks the mask trick's unsigned fields), so it is
   adopted only if the CPU gain is > 2× spread AND the GPU path is not the shipping
   decode engine; otherwise the tile stays plain unsigned.

Acceptance C0: anchors on the dashboard; `kl_trail.py` reproduces A6 (KL ≈ 2.2e-3 on
`q15_tiled` vs `q15_q8` s0); ubench numbers in log.md; perfgate 20/20 unchanged.

### C1 — Q4 class: quantizer, CPU kernels, receipts, gate, KL trail (1–2 days after F2; `perf/c1-q4-cpu`)
1. Quantizer in `pack` (§5.1); **MLX cross-check receipt**: `docs/perf/refs/q4_vs_mlx.py`
   compares our (q, scale, bias) for `layers.0.w1` with
   `~/models/mlx/qwen15-4bit/model.safetensors` (`model.layers.0.mlp.gate_proj.
   {weight,scales,biases}`: weight uint32 [out, in/8], 8 nibbles per word
   little-endian; scales/biases f16 [out, in/64]). Read `mx.quantize`'s current source
   rather than assume its rounding; replicate exactly or log the mismatch rate and
   both dequant max-abs errors. Never silently pick one.
2. CPU kernels in `mac_accel.c` registered in the class table: `gemv_q4t`, `gemv3_q4t`,
   `gate_q4t` (mirrors of the int8 ones; `q4t_prep` adds an int32 Σx per activation
   block; float32x4 accumulator per row across k, reduced once; refuse `in%64`).
   Linux stubs refuse. `tests/test_q4.c`: quant→dequant error ≤ scale/2 incl. a
   constant row and an outlier row; GEMV vs float64 reference ≤ 1e-4 rel on
   1536×8960, 8960×1536, 1536×256, 576×1536; fused ≡ separate bit-identical; worker
   counts 1/4/8 bit-identical; an `in` that is a multiple of 64 but not 128; an `out`
   with `%4==0`, `%8!=0`.
3. Policy: all-Q4 including lm_head (MLX-fair); `"lm_head": "I8_G32"` policy variant
   packed as a second artifact for the ledger (+0.14 GB/token ≈ −14% t/s).
4. Receipts printed from the artifact at open (`nomnom verify` and the banner):
   per class/tensor role mean and worst-row relative L1 error. Paste q15's table in
   log.md.
5. Gate cases (own captured refs — a new format never re-pins existing refs):
   `q15_q4` (decode 8/32, probes 0,16,31), `smol_q4` (8/64), `q15_q4_long`
   (1800/32). Capture once, document as the format's pin.
6. KL trail on the natural prompt: ours bf16‖q4, ours bf16‖q8 (control), llama
   F16‖Q4_K_M and F16‖Q8_0 (controls, same text). **Bar:** ours bf16‖q4 mean KL ≤
   1.5× llama F16‖Q4_K_M. If it fails: receipts → lm_head int8 policy → MLX-exact
   quantizer → report. Never widen thresholds.
7. Measure through the harness (configs `cpu_q4`, `gpu_q4` referencing the q4
   artifact; `LLAMA=1 --mlx`, REPS=5): decode, d1800, e2e, RSS, phase split. Report
   ratio chips vs llama Q4_K_M Metal and MLX 4-bit from the same session.

### C2 — GPU Q4 GEMV in the one-CB executor (2–3 days after F3; `perf/c2-q4-gpu`)
1. `nn_gemv_q4t` Metal kernel (own library string), **the MLX `qmv_fast` design
   (§2b Decode GEMV; read `quantized.h:62-70`, `:235-244`, `:289`, `:769-821` first)**:
   64-thread threadgroups = 2 simdgroups × 4 rows (one of our 4-row tiles per
   simdgroup); lanes stride the 64-k tiles so consecutive lanes read consecutive
   144-byte tiles; each lane reads its tile bytes as `uint16` words and holds the
   matching 64 x values **in registers, pre-scaled by 1, 1/16, 1/256, 1/4096
   according to our byte↔k mapping** (byte j = k j low nibble, k j+16 high), so the
   inner loop is `x'·(word & mask)` with **zero shifts**; Σx accumulated during the x
   load; per row per tile `acc = s·acc_q + b·Σx` (no −8 anywhere on the GPU); fp32
   accumulate; `simd_sum` per row, lane 0 stores; **no threadgroup memory, no
   barriers**. K-block-512 fast variant when `in % 512 == 0` (q15 K=1536), general
   256-block variant otherwise (q15 w2 K=8960), chosen at load. Epilogue flags shared
   with the other GEMVs (bias / resid / gate / multi-matrix). Microbench
   (`tools/gemv_bench.c`): GB/s at 0.5625 B/w on w1, w2, lm_head with ≥ 768 MB
   rotating copies, GPU busy time from `GPUEndTime − GPUStartTime`. **Target ≥ 190
   GB/s** (MLX measures 186 effective end-to-end); log every variant tried.
2. Register in the GPU class table; tests in `test_metal.c`: vs CPU q4 GEMV on the
   same tiles (≤ 1e-4 rel), epilogues vs CPU compositions, determinism, non-zero
   buffer offsets.
3. Gate: `q15_q4` / `smol_q4` / `q15_q4_long` under the GPU executor vs the C1 CPU
   refs (fnv exact at depth 32/64, probes within thresholds); flips are investigated,
   never waved off.
4. Measure: q4 on GPU vs q4 on CPU vs int8 rows, same session, llama + MLX
   interleaved; the faster q4 executor becomes the recommended config. Targets:
   **q15 decode ≥ 225 t/s** (floor 185, labelled), d1800 ≥ 163, e2e above MLX's
   745 (512+128).

## 5. Format and kernel specifications

### 5.1 `Q4A_G64_T4x64` — Q4 affine, group 64, f16 scale + f16 bias
Why: 4.5 bits/weight (0.5625 B), same class as MLX 4-bit (847 MB) and llama Q4_K_M
(940 MB, ~4.9 bpw); affine beats symmetric Q4_0 on quality at zero kernel cost (the
extra term is `bias × Σx`, computed once per GEMV); K-quants are ALU-heavy on CPU
(llama's own CPU Q4_K_M runs 118 t/s here, no faster than Q8_0); byte-comparable to
MLX gives a free correctness receipt; group 64 = two of the existing 32-wide
activation blocks. Bytes/token at q15: 1.544 G weights × 0.5625 = **0.868 GB →
roofline 281 t/s at 244 GB/s**; the CPU int8 path already sustains 205 GB/s effective
(→ 236 t/s at these bytes); MLX reaches 214 on the GPU at ~76% of the ceiling.

Dims: `in % 64 == 0`, `out % 4 == 0` (q15 1536/8960/256, q05 896/4864/128, smol
576/1536/192 all qualify). Refuse otherwise, naming the dims.

Tile = 4 rows × 64 k = **144 bytes**, `[row_block][k_block64][tile]` contiguous,
buffer 16 KiB-aligned (CPU and GPU read the same bytes):
```
bytes [0,128)   nibbles: row r (0..3), half h (k 0..31 | 32..63): 16 bytes at r*32 + h*16;
                byte j: low nibble = k (h*32 + j), high nibble = k (h*32 + 16 + j)
                -> one 16-byte load: (v & 0xF) pairs with x8[h*32 + 0..15], (v >> 4) with x8[h*32 + 16..31]
bytes [128,144) 4 × { f16 scale, f16 bias } for rows 0..3 (inline, GGML-style)
```
Quantizer per group: `mn=min, mx=max, scale=(mx−mn)/15` (if 0 → q=0, scale=0),
`bias=mn`, `q=clamp(lrintf((w−bias)/scale),0,15)`, scale/bias stored f16 RNE.
Kernel math per row, per 64-block b (activation blocks b0,b1 of 32, `q' = q − 8`):
```
acc += s_w·( sx0·dot(q'_0..31, x8_0..31) + sx1·dot(q'_32..63, x8_32..63) + 8·cx_b ) + b_w·cx_b
cx_b = sx0·Σx8[b0] + sx1·Σx8[b1]   (Σ exact int32, precomputed once per GEMV)
```
A/B after baseline: `vusdotq_s32` (unsigned q × signed x) removes the −8 subtract.

### 5.2 `I8_G32_T4x64`
Today's `nn_repack_q8_tiles` values (d = amax/127, lrintf), tiles 4 rows × 32 k with
the 4 f32 scales inline (144 B) instead of the separate scale array.

### 5.3 `BF16_T4x64`, `BF16_RAW`
Today's `nn_repack_fp16_tiles` layout; raw row-major for embed/norm/bias.

## 6. Measurement protocol (restated)
* Every number via `tools/tps/run.py`, llama + MLX anchors interleaved in the same
  session (thermal drift 5–13% per session); gate first; spread published; a claim
  needs gain > 2× spread; `NN_PROFILE`-equivalent phase split on every decode row.
* This laptop runs with 3–5 GB swap in use; prefer `--strict`; otherwise the record
  carries the machine state — say so in the PR.
* Nulls in log.md as loudly as wins (B1 kernel-rate null, B4 decode null are the
  models to copy).

## 7. Decisions for the owner (not the implementer)
1. Approve the strangler rebuild scope (§2–§3) and the `.nnq` v1 layout before F1.
2. GPU executor as default for decode and prefill once F3/F4 parity holds.
3. Flip the harness spearhead and the README headline to the q4 config once C1's KL
   bar and gate are met.
4. Prefill single-pass bf16-activation GEMM (5.45 vs 3.15 TF/s) fails today's pinned
   argmax refs (B1). Accepting it is a quality-class decision (re-pin + KL trail) and
   the biggest remaining prefill lever after F3 — needs sign-off.

## 8. Risks and pre-decided responses
| risk | response |
|---|---|
| rebuild stalls without measured gains | every F step lands with harness rows vs the old engine; no step may regress a row beyond spread; F1 alone must show load/RSS gains |
| new engine flips a pinned token | bug until proven a near-tie; the pinned refs are the parity contract, they do not move for the rebuild |
| CPU q4 GEMV ALU-bound (< 150 GB/s) | USDOT / 8-row blocks / unroll; else authority-only and the GPU GEMV carries the target |
| GPU GEMV below 150 GB/s | lane↔k mapping, 8 rows per simdgroup, x placement; one variant per measurement |
| encode overhead ≥ 2 ms/token | epilogue fusion, one encoder per CB, pipelined commit |
| Q4 KL fails the 1.5× bar | receipts → lm_head int8 → MLX-exact quantizer → report; mixed policy is the product, an unexplained gap is not |
| swap during e2e runs | record state; arena reuse (no per-chunk malloc) is part of F2 |

## 9. Reading protocol for the implementer (reference engines)

1. Clone the references once, outside the repo, at the surveyed commits so the
   file:line citations in §2b resolve:
   ```bash
   mkdir -p ~/ref && cd ~/ref
   git clone --depth 1 https://github.com/ml-explore/mlx.git      && (cd mlx      && git log -1 --format=%h)   # surveyed at b636898
   git clone --depth 1 https://github.com/ggml-org/llama.cpp.git && (cd llama.cpp && git log -1 --format=%h)   # surveyed at 8f83678
   git clone --depth 1 https://github.com/ml-explore/mlx-lm.git   && (cd mlx-lm   && git log -1 --format=%h)   # surveyed at 4343e96
   ```
   If HEAD moved and a cited line no longer matches, `git log -S'<snippet>'` or grep
   for the identifier named in §2b; record the new line in the PR.
2. Before each step, read the cited files for that step end to end (not just the
   lines): F3 → `mlx/backend/metal/device.cpp`, `mlx/backend/metal/kernels/sdpa_vector.h`,
   `llama.cpp/ggml/src/ggml-metal/ggml-metal-ops.cpp` (the `ggml_metal_op_encode`
   loop and `concurrency_*`), `ggml-metal-context.m`; C2 → `mlx/backend/metal/kernels/quantized.h`
   (`load_vector`, `qdot`, `qmv_fast_impl`), `mlx/backend/metal/quantized.cpp`
   (`qmv` dispatch), `llama.cpp/ggml/src/ggml-metal/kernels/mul_mv.metal`
   (`mul_vec_q_n_f32_impl`); F3 prefill GEMM → `kernels/mul_mm.metal`,
   `mlx/backend/metal/kernels/steel/gemm/mma.h`; C0/C1 CPU → `ggml/src/ggml-cpu/arch/arm/quants.c`,
   `arch/arm/repack.cpp`, `ggml-cpu.c` (`ggml_compute_forward_mul_mat` chunking,
   `ggml_barrier`).
3. Port mechanisms, not code: write our kernel from the description, then diff its
   *behaviour* against theirs where cheap (e.g. `mlx.core.quantized_matmul` on the
   same tensors in a python check, or `llama-bench` on the same GGUF class). Cite the
   source file in a comment at the top of each ported kernel. Both projects are MIT;
   nomnom is MIT; still no pasting.
4. Measure the mechanism in isolation first (`gemm_bench`, `gemv_bench`, `ubench`),
   then in the engine through the harness, same session, external anchors
   interleaved. If the isolated win does not show up end to end, the executor is the
   bottleneck — that is the F3 signal, not a kernel signal.
5. When our number and theirs disagree by more than 2× spread on the same bytes and
   the same class, the difference is a mechanism we have not copied yet: go back to
   §2b before inventing one.

## 10. Environment (verified 2026-09-04)
Models `~/models/nomnom/{qwen15_out,qwen_out,smol_out}`; GGUFs `~/models/gguf/` (F16,
Q8_0 ×3; Q4_K_M for q15 until C0); MLX 4/8-bit `~/models/mlx/`; `llama-bench`,
`llama-quantize`, `llama-perplexity`, `llama-tokenize` in `/opt/homebrew/bin`
(ggml 0.20.1); `mlx_lm` 0.31.3 / `mlx` 0.32.2. Git identity: personal account only
(AGENTS.md §1); branch + PR, never push `main`.
