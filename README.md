# nomnom 🍪

> om nom nom — your laptop eating a model too big for its RAM.

**nomnom** is a disk-first LLM inference engine: weights live on NVMe, and each
token streams only what it needs. Built at **PinkLabs HQ**, inspired by Fareed
Khan's *"Building Kimi K3 in C"* engineering writeup.

## Status: M7 — all roadmap milestones shipped

- [x] Bit-exact kernel core (rmsnorm, dot4, bf16 matmul): scalar + NEON paths
- [x] Weightless gate suite (runs in milliseconds, no model required)
- [x] CI on Linux x86_64 + macOS arm64
- [x] M1 safetensors index + refuse-to-guess config reader
  - Header-only safetensors indexer: hand-rolled JSON scan, FNV-1a lookup,
    500k tensors indexed in ~90 ms having read **zero** weight bytes
    (proved by a byte-count gate, not claimed).
  - Aligned window reads: page size from `sysconf` (16 KiB on Apple Silicon),
    last-window-past-EOF tolerated, guard paths exercised by fixtures.
  - Refuse-to-guess config reader: missing keys list **all** offenders in one
    pass; ranges validated; negative fixtures shipped.
  - Byte-level BPE tokenizer (merge keys are BYTES): BPE merge core verified
    **bit-exact vs real tiktoken cl100k_base** on 41 cases through files,
    incl. CJK / emoji ZWJ / combining marks; plus a deterministic synthetic
    vocab suite (44 cases) that runs anywhere. The per-model regex
    pre-tokenizer is fixture-supplied data for now — not yet implemented in C.
  - Caveat: green gates prove the ingestion code sound, nothing about any
    real checkpoint until one is indexed.
- [x] M2 packed-trunk layout + streaming ring
  - `tools/pack_trunk.py`: per-shard sha256 receipts (one total hash can hide
    compensating errors across shards), refuses any layer not contiguous in a
    single shard, head+tail page-aligned runs, binary offset table plus JSON
    receipts sidecar.
  - IO vtable behind ifdefs: macOS `F_NOCACHE` pread and mmap+`posix_madvise`
    WILLNEED, Linux `O_DIRECT` with aligned-window fixups, buffered baseline.
  - Streaming ring: pinned prefix + rotating slots, prefetch(L+1) worker,
    blocked-on-I/O tracked explicitly (20.5 ms -> 18.0 ms on the 95 MiB A/B).
    Matmul through the ring is BIT-IDENTICAL to resident weights — the
    contract survives streaming.
  - Planner refuses impossible budgets loudly; measured peak RSS printed as
    the quotable number (forecast vs truth, contract #10).
  - Honest null result: with a warm page cache the overlap speedup is inside
    the noise floor, so the gate publishes numbers instead of claiming wins.
- [x] M3 expert LRU cache + trace-replay simulator
  - 3-state arena (EMPTY/INFLIGHT/RESIDENT); batch loads sorted by disk
    offset and coalesced into synthetic big reads; fork-join parallel fetch.
  - LRU/Belady/pin+LRU replay across capacities; C engine and python
    reproduce identical hit/miss/eviction triples THROUGH FILES.
  - Findings reproduced in-repo: cyclic scans give LRU exactly 0% retention
    (Belady ceiling 22.4%, pin+LRU 12.6%); flattened usage stays at zero,
    stated plainly.
- [x] M4 mixed-precision packer
  - Quantizers in C (int8 / int4 per-row symmetric; MXFP4 with E8M0 shared
    power-of-two scales + e2m1 codes) and a profiler reporting MEAN and
    WORST sampled-row relative error - receipts that justify per-tensor
    policies instead of blanket decisions.
  - tools/pack_model.py: policy-driven packing with fragile classes
    (norm/embed/lm_head/bias) LOCKED at verbatim bf16; .pack binary layout
    + manifest.json carrying dtype, offsets, payload sha256, provenance
    and measured errors.
  - Gates prove receipts REPRODUCE independently: C recomputes every
    error from packed payloads vs original weights and must match the
    manifest to 1e-9; tampered payloads fail sha256. ("compression with receipts")
- [x] M5 end-to-end decode (synthetic oracle)
  - 13-layer MoE oracle (hidden 128, vocab 256, top-2 of 8 experts) with
    every dimension read from config - no defaults.
  - The trio holds BIT-EXACTLY: teacher-forcing argmax == greedy decode
    == incremental KV path; logits memcmp identical between paths.
  - Budget ladder: ring-streamed experts vs resident experts produce
    byte-identical tokens.
    Plain-text generation via byte vocabulary: nomnom generate.
    Real checkpoints (Qwen3-30B-A3B class) remain future work.
- [x] M6 heterogeneous backends (flagged, never silent)
  - Runtime probe classifies every accelerator EXACT or LOSSY vs the CPU
    authority (vDSP measured LOSSY on macOS; AVX2 mirror exact-by-
    construction on x86). Production dispatch never silently substitutes.
- [x] Mac TPS foundation (PR #42): backend registry (cpu/accelerate/metal),
  Metal MPS bootstrap with page-aligned zero-copy, GGUF reader (K-quants
  exact llama layouts, plus IQ1_S/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ4_NL/IQ4_XS
  dequant), custom simdgroup_float8x8 .metal GEMM + bf16-widening GEMV
  shader, page-aligned KV caches.
  - On Linux x86_64 the default-path kernels are portable scalar ports
    (f16 dot bit-identical, f32 dot tolerance-class); the Apple-M4
    sdot/i8mm fast paths refuse loudly there instead of substituting.
- [x] Perf stream (gate-and-goal): fused chunked flash attention
  (default-on), sdot/i8mm Q8 GEMMs, fused q/k/v, f16 KV cache, f16mac
  kernels + spin pools, RoPE caches; 15-case perf-correctness gate.
  - Measured vs previous main: decode int8-class ~80-96 vs ~22 t/s (~3.6x),
    prefill ~660-690 vs ~230 (~2.9x). vs llama.cpp Q8_0 -t 8 CPU: decode
    ~95 vs 103-115 (llama ~1.1x ahead), prefill parity/ahead (single-
    machine runs; caveats in the PR verification section).
  - GPU prefill (2026-09-03, iteration 47): `NN_BACKEND=metal` runs the
    linear layers' prefill GEMMs on a tiled bf16 Metal kernel straight from
    the single bf16 weight copy (zero-copy unified memory, no f32 expert
    cache). Qwen2.5-1.5B pp512 in the NN_TILED+NN_Q8 config: 242-261 ->
    614-615 tok/s at 8.9 GB peak RSS (was 11.5-12.5 GB); gate-exact against
    the pinned CPU refs; decode untouched. Per-change tok/s ledger:
    docs/perf/TPS.md; live dashboard `make tps` (per model x metric graphs
    of tok/s per change against the best llama.cpp configuration and the
    best of all engines), fed by `make tpsbench CHANGE="what changed"` /
    `make tpsbench-all` (full matrix + anchors + gate; tools/tps/README.md).
  - **Read docs/perf/EXPLAINER.md** for what nomnom is, what exists, why the
    gaps to llama.cpp/MLX are what they are, and the ordered optimization plan.
- [x] M7 speculative decoding
  - 3-layer draft proposes k tokens; target verifies in ONE sweep;
    appended tokens come only from target argmax - outputs BYTE-IDENTICAL
    to plain greedy decode (proven by gate).
    Throughput published honestly: ~0.85x on the resident micro-oracle
    (compute-bound null result); wins need stream-bound real trunks.
    Continuous batching across concurrent prompts remains future work.
- [x] Real-model runtime (2026 run: REAL checkpoints end-to-end)
  - tools/real_to_oracle.py: converts a REAL HuggingFace checkpoint into
    the runtime layout (Mixtral MoE w1/w2/w3 + Llama dense clamp, F32/F16 ->
    bf16 rne, tied lm_head offsets-alias, byte-level-BPE tokenizer dump
    gated on a CLEAN byte vocab - never guesses; llama.cpp-verified).
  - Runtime generalization: per-head attention (heads/head_dim/kv_heads),
    RoPE (HF half-split, arch-aware rope_theta), learned RMS gammas, silu
    SWiGLU ffn_matrices 2|3, GQA group-shared KV.
  - Verified against llama.cpp on the same checkpoint: argmax preserved and
    logits match to ~1e-6 (synthetic) / ~1e-3 (real). CLI: nomnom generate
    (tokenized or byte), modelbench (NN_RESIDENT=1), prefill <dir> <n>.
  - T1 pre-widened f32 caches (tuner-gated): SmolLM2-135M decode 66 -> ~103
    tok/s (+55%). GEMM-batch prefill (dense + routed MoE, thread-pooled
    attention rows): ~1.4-1.7k tok/s on SmolLM2-135M (threaded 2.3x vs
    serial at T=512), STREAMED experts batch too (fetch-once; oracle 31.7k
    tok/s, fnv identical to resident), chunked long prompts (nomnom prefill
    handles thousands of tokens in 512-token GEMM passes; oracle 1.3k
    tokens at 18.3k tok/s). Pooled attention rows: ~1.7k tok/s at T=256 on
    SmolLM2-135M (1.77x vs serial); chunked >512 keeps serial attention
    (honest O(T^2): 1024 ~440, 2048 ~201 tok/s). Kernel review (measured nulls, logged): T2
    bf16mla, Q8_0 gemv/gemm/spin all lose to AMX-cblas at these dims - the
    decode wall is f32 DRAM bandwidth (477MB/token ~51GB/s). llama.cpp f16:
    1094 prefill / ~92 decode. RSS: nomnom 434 vs llama.cpp 474 MB. vLLM:
    no macOS wheels - 2-way documented.

## The contract

Every compute path (scalar, NEON, later AVX2/Metal) produces **byte-identical**
outputs for identical inputs. `-ffp-contract=off`, fixed i%4 accumulator
partitioning, explicit `(a0+a1)+(a2+a3)` reductions, and a cross-backend
bit-identity gate enforce this in CI. A performance change may never become an
accuracy change.

## The throughput path (direction change, 2026)

Bit-identity is DROPPED for the accelerated path: the auto-tuned Accelerate
backend (and prefill GEMM batches) are **correctness-within-tolerance** and
fail loudly on gross error; the CPU kernels remain the bit-exact authority and
the fallback is always selectable.

## Quickstart

```bash
make          # builds build/nomnom and build/gates
make test     # weightless gates + selftest
make bench    # bf16 matmul bandwidth + deterministic checksum
./scripts/doctor.sh
```

## License

MIT — see [LICENSE](LICENSE).
 
