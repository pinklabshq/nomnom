# Architecture

nomnom runs one model, Inkling-2-Mini (`docs/inkling2.md`), on the GPU of an Apple Silicon Mac. This document describes how the code is organized and what happens between opening a checkpoint directory and printing a token. It stays at the level that changes slowly. For the exact kernel sequence of a token, read `src/model/graph.h` and `src/model/graph.m`; they change as kernels are fused.

## 1. Components

```
 apps/nomnom (CLI)                                         your program
 run chat bench ppl serve pull list                              |
      |        \__________________ include/nomnom/nomnom.h ______/
      |                                     |
      |                              build/libnomnom.a
      |        src/api      model, context, generation loop, stop strings, stats
      |        src/tok      tokenizer, pre-tokenizer, chat template
      |        src/sample   CPU sampler
      |        src/model    weights -> ctx -> graph -> exec
      |        src/gpu      Metal device, abi.h, kv_layout.h, kernels/*.metal
      +------> src/format   checkpoint directory reader, safetensors, sha256, mmap
               src/util     JSON scanner

 tests/unit, tests/gpu      test programs, link libnomnom.a + tests/ref (C references)
 tools/ref                  Python reference model and fixture tools (not linked)
```

**`libnomnom.a`** is the runtime. It is built from every `.c` and `.m` under `src/` plus two generated objects: the kernel source as a C string, and, when the `metal` compiler is installed, the precompiled metallib (`Makefile`, `tools/gen_kernels_src.py`, `tools/embed_metallib.py`).

| Directory | Contents |
|---|---|
| `src/api` | `src/api/nomnom.c`: the public API in `include/nomnom/nomnom.h`. Opens the model, owns contexts, runs `nn_generate` and `nn_step_batch`, keeps `nn_stats_t`. `gen.h` is the token side of a generation (picking, penalties, UTF-8 withholding, stop strings, the callback), which `nn_generate` and the server share. `test_hooks.h` exposes the executor context behind a public one to the tests. |
| `src/format` | `hf.c` (the Hugging Face checkpoint directory reader), `nn_config.c` (the model config fields and their limits), `safetensors.c` (one safetensors file), `sha256.c` (multithreaded region hashing), `map.c` (mmap), `json_walk.c`, `fail.c` (the readers' error helper). |
| `src/model` | `weights.m` (checkpoint to Metal buffers), `quant.c` (the NVFP4 encoder compact precision runs at open), `xcache.m` (the expert slot pool), `xhop.m` (its GPU event service), `ctx.m` (per-sequence GPU state), `graph.m` (encodes one token), `prefill.m` (encodes a chunk of prompt tokens with the batched kernels), `rows.m` (encodes a multi-row decode step, `docs/multirow.md`), `exec.m` (runs tokens, owns command buffers), `budget.c` (the expert-cache memory plan, pure C), `enc.h` (encoder helpers shared by the graph, the prefill and the context layout), `prof.h` (kernel-group marks for `make profile`; empty unless compiled with `NN_PROFILE`). |
| `src/gpu` | `device.m` (device, queue, library, pipeline cache, no-copy wrapping, residency sets), `abi.h` (the host/kernel contract, `docs/kernels.md`), `kv_layout.h`, `kernels/` (Metal sources). |
| `src/tok` | `tok_build.c` (the tokenizer blob, built from a checkpoint directory), `tokenizer.c` (byte-level BPE over that blob), `pretok.c` (the o200k split regex, hand-written over the tables in `unicode_tables.h`), `chat_template.c`. |
| `src/sample` | `sampler.c`: penalties, temperature, top-k, top-p, min-p, categorical draw; `nn_argmax` for greedy. |
| `src/util` | `json.c`: streaming JSON primitives shared by the readers and the HTTP server. |

**`apps/nomnom`** is the CLI (`apps/nomnom/main.c`). Each subcommand prints its usage on bad arguments:

| Command | File | What it does |
|---|---|---|
| `nomnom pull <model>` | `cmd_models.c`, `model.c` | Downloads the checkpoint's files into the Hugging Face hub cache and prints the snapshot path. |
| `nomnom list` | `cmd_models.c` | Cached models with their sizes and snapshot paths. |
| `nomnom run <model> --prompt <text> [...]` | `cmd_run.c` | One generation. `--chat` renders the prompt as a user turn and prints only the answer. |
| `nomnom chat <model> [...]` | `cmd_chat.c` | Interactive chat, one user turn per input line. |
| `nomnom bench <model> [...]` | `cmd_bench.c`, `evict.c` | Prefill, TTFT and decode throughput, and the `--memory` sweep with its page-cache eviction (`docs/benchmarking.md`). |
| `nomnom ppl <model> [<text-file>] [...]` | `cmd_ppl.c` | Perplexity and top-1 accuracy over a text, and logit agreement with `tools/ref` fixtures (`docs/benchmarking.md` §7). |
| `nomnom serve <model> [--host] [--port] [--ctx] [--parallel]` | `cmd_serve.c`, `serve.c`, `http.c` | OpenAI-compatible HTTP server: `POST /v1/chat/completions`, `POST /v1/completions` (streaming or not), `GET /v1/models`, `GET /health`. Requests run together in batched decode steps (section 5). |

`model` is an alias (`inkling-2-mini`), an `org/repo` id, or a checkpoint directory; `model.c` resolves it against the Hugging Face hub cache (`$HF_HUB_CACHE`, else `$HF_HOME/hub`, else `~/.cache/huggingface/hub`) and downloads the checkpoint's needed files when they are missing. `HF_TOKEN` is used for gated repos.

The runtime reads the checkpoint's safetensors itself, so `apps/` only resolves a model name to a directory.

**`tests/`** holds C and Objective-C test programs, scalar C references in `tests/ref/`, and the kernel coverage files. **`tools/ref/`** is a Python implementation of the model, used to produce fixtures and check the engine. `docs/testing.md` covers both.

## 2. Opening a model

`nn_model_open(path, opts, &m)` in `src/api/nomnom.c` checks the options (context 1 to 32768 positions, default 4096; prefill chunk 1 to 512 tokens (2048 when expert layers stream), default the model's maximum; memory `auto`, `full`, `balanced`, `lite` or a decimal cache size in GB; precision `official` or `compact`), then plans memory before opening the model. `nn_exec_model_plan` reads the checkpoint's tensor layout without creating GPU buffers, splits it into non-expert bytes without the input embedding, the embedding and the experts, and passes those with Metal's `recommendedMaxWorkingSetSize`, the GPU memory other processes hold, the physical memory, the RAM wired or compressed now and the apps' anonymous memory (from the VM statistics), one context, the prefill scratch of each mode's chunk and the cache mode's embedding stage to `nn_budget_plan` (`src/model/budget.c`). The plan is either Full or an expert-memory byte size; it never drops below the 4 GB floor. The cache size is split into whole resident expert layers and the smaller streamed pool by `nn_budget_resident_layers`: loop layers 6-17 first, then the other NVFP4 layers, then MXFP8, stopping before a layer that would leave the pool under half of the remaining streamed expert bytes or under the floor of `E` slots per streamed format (`NN_STREAM_SHARE`, currently 0.5). `nn_exec_model_open` then reads the metadata again and opens with `xcache = 0` for Full or the planned expert-memory size:

1. **GPU init** (`src/gpu/device.m`). Creates the device and one command queue, and loads the kernel library: the embedded metallib if the build has one, otherwise the generated MSL source compiled at runtime.
2. **Weights, planned** (`nn_weights_open`, `src/model/weights.m`):
   - `hf_open` maps `config.json` and the safetensors file, or every shard the index lists, and computes the directory's identity over the config and shard headers (`src/format/hf.h`).
   - `check_dims` rejects any configuration the graph does not implement: 24 layers, blocks of 6, loop core 6..17 with 3 passes, conv width 4, 3 query heads per KV head, the MoE activation softcaps 4 and 25 that the expert kernels hardcode, and the dimension limits the kernels assume. A checkpoint for another model fails here with `NN_E_UNSUPPORTED`.
   - `walk` resolves every tensor the graph reads and records the byte spans of the tensors bound in place; every NVFP4 scale tensor is also scanned for NaN codes. Only those spans and the copied tensors are read: the vision tower and the MTP drafter never become resident. The same pass counts the bytes that must be copied instead of bound in place. With `nn_exec_model_open`'s `xcache` argument at zero (Full mode) that includes every expert. With a nonzero expert-memory size (cache mode) the resident layers chosen by the split are planned like Full; the other layers' expert spans and the input embedding are not planned or counted. The pass records every expert part's shard, file offset and raw length in `xsrc`, and the embedding's shard, file offset and row length in `embed_src`.
   - The planned weight total is those spans plus the owned buffer, the expert address table and the message-query buffer. In cache mode streamed expert and input-embedding bytes are absent from it; resident expert layers are present.
3. **Working-set check** (`fits`). Before any Metal buffer wraps the weights, the planned weights, the expert pool's bytes in cache mode, one context, the rollback capture and a full prefill chunk's scratch (the longer cache-mode chunk in that mode) must fit in the device's `recommendedMaxWorkingSetSize`; otherwise open fails with `NN_E_UNSUPPORTED`. The public open already chose the mode and pool with stricter accounting (it also subtracts the GPU memory other processes hold and a 512 MB margin), so this is the guard for callers of the internal executor API. The error prints the `sudo sysctl iogpu.wired_limit_mb=<N>` command that would make room, or says the machine cannot give the GPU that much.
4. **Weights, mapped** (`nn_weights_load`):
   - `wrap_spans` merges overlapping spans and wraps each run in **no-copy `MTLBuffer`s** (`newBufferWithBytesNoCopy`, shared storage, untracked hazards). A buffer starts on the page below its first span and takes the following spans of the same shard while they are close (within `NN_WT_GAP`) and the buffer stays within the device's `maxBufferLength`, so no tensor straddles two buffers. In cache mode the filler stops at the input embedding, so a small checkpoint cannot wrap it as gap bytes.
   - The second `walk` binds every tensor to `(buffer, offset, format, factor)`. A dense tensor whose offset is not 16-byte aligned is copied into the owned buffer. The fused attention input projection (four separate tensors) and the twelve controller matrices of each loop layer are copied there too, the latter down, forget and gain per controller so the message-gate kernels reach them at a fixed stride (`docs/inkling2.md` §2.4). The message queries are reordered into their own buffer (`docs/inkling2.md` §2.1, ambiguity 11). An NVFP4 expert part whose per-expert span is misaligned is copied with every expert on a 16-byte boundary, and each NVFP4 layer's factor vectors `f_e` are computed into the owned buffer (`docs/inkling2.md` §5.2). Everything else stays in place. The same pass fills `xtab`, the shared table of every layer's expert part GPU addresses. A resident cache-mode layer's entries are filled here exactly as in Full; a streamed layer's entries start at zero because no expert has a slot yet. The graph never looks a tensor up by name.
   - In Full mode all weight buffers and the expert address table go into one **residency set** committed on the queue (`nn_gpu_residency_new`, macOS 15 and later), so the whole model stays resident instead of being paged in by the first command buffer that touches it. In cache mode the dense and resident-expert weight buffers and the table are in that set; the streamed expert pool has its own set. The expert kernels can then read through the table's device pointers without per-launch `useResource` declarations.
5. **Pipelines** (`nn_pipes_init`, `src/model/graph.m`). Builds every pipeline the graph uses, specialized by function constants (bf16 rounding, softcap, weight format, fused epilogues). `nn_gpu_pipeline_fc` caches them by name and constant values.
6. **Tokenizer.** `nn_tok_build` reads `tiktoken/tokenizer.model`, `tokenizer_config.json` and `generation_config.json` from the directory into one blob, and `nn_tok_open` validates it. A checkpoint without a tokenizer opens without one; the text functions then return `NN_E_UNSUPPORTED`.

The shards stay mapped until `nn_model_close`. Tensors bound in place are read from the page cache; the copied tensors live in the owned buffer.

### 2.1 Compact precision

`nn_open_opts_t.precision` selects what the engine keeps. `NN_PRECISION_OFFICIAL` (the default) uses the checkpoint's own encodings, as described above. `NN_PRECISION_COMPACT` quantizes part of the checkpoint to NVFP4 on the CPU while `nn_weights_load` binds the weights, into the same owned buffer, and runs the model from that: the input embedding, the unembedding (only the unpadded rows, ambiguity 22), the fused attention input projection, `wk_dv`, `wv_dv`, `wo_ud`, the global layers' k/v conv `weight_proj`, all twelve message-gate controller matrices of every loop layer when the gate rank is a multiple of 16, and the MXFP8 expert layers 20-23. Everything else stays as the checkpoint stores it. This is exactly the set the retired q4 converter quantized (`docs/inkling2.md` §6), with one factor per matrix, two per expert for the expert layers, and codes then scales laid out row-major as the converter wrote them, so compact runs bit-identically to the q4 `.nnq` build of commit `99b0ca2`.

The encoder is `src/model/quant.c` (`nn_nvfp4_quantize`): an amax pass over every row sets the matrix's factor, then each 1x16 block picks its e4m3 scale and e2m1 codes. `nn_weights_load` splits the matrices into about 1M-weight row ranges and runs the two passes on every CPU, so the bytes do not depend on the thread count; `nn_exec_info_t.quant_s` reports the wall time and the startup line appends `, quantized in X.X s`. A source value that is not finite fails the open with `NN_E_FORMAT` naming the tensor.

The four MXFP8 expert layers are requantized per expert and matrix into owned buffers that become their `xtab` entries, so they are always resident, in Full and cache mode alike: `xresident` is set, there is no hop, and their bytes count as dense. The budget plan sees them as fixed resident layers (`nn_budget_layer_t.fixed`), never streams them, and plans only layers 0-19's NVFP4 experts. Compact's input embedding is resident too (NVFP4, 9 bytes per 16 weights against bf16's 32), so cache mode has no embedding stage and no embedding hop. `nn_budget_t.compact_saving` is the checkpoint bytes compact does not keep; the startup line prints it, as `--precision compact`, when an official open leaves a cache smaller than Lite.

A snapshot records the precision in its header (section 3), so a snapshot written at one precision fails to load at the other with the identity-mismatch error. The server's prefix-cache key includes it too.

## 3. Context state

`nn_ctx_new(m)` allocates the state of one sequence (`src/model/ctx.m`). A model holds as many contexts as fit in the GPU's working set, all of the capacity set at open (section 7). It follows `docs/inkling2.md` §4.1: every one of the 48 visits has its own caches, even though loop passes share weights.

| Buffer | Storage | Contents |
|---|---|---|
| `kv` | private | Per visit, a K half and a V half, each bf16 `[G][rows][d]` (`src/gpu/kv_layout.h`). A **global** visit (8 of 48) is linear: `rows = ctx`, position `s` in row `s`. A **local** visit (40 of 48) is a ring: `rows = min(W, ctx)` with `W = 1024`, position `s` in row `s mod W`. |
| `conv` | shared f32 | Per visit, four short-conv input histories (k, v, attention output, MoE output), each `[3][C]`: the last three inputs. Zeroed by `nn_ctx_reset`. |
| `arena` | shared f32 | One token's activations: the block list `B` and running `h` as consecutive vectors (the layout `attn_res` reads), projections, attention scratch, the router output, two logits slots and two token-id slots. |

The cached K is post-clip and V post-RMS, both bf16, so storing them in bf16 loses nothing (`docs/inkling2.md` §4.1). The conv histories hold bf16-valued inputs in f32.

A local ring has 1024 rows, not the 1023 that HF's cache keeps, because the engine writes the current token's K and V into the ring before attending, and the window includes the current token.

Contexts cannot drop positions. The short-conv states hold only the latest three inputs, so there is nothing to rewind to; `nn_ctx_reset` starts over.

**Copies and snapshots move only live KV rows.** At position `pos` a visit uses rows `[0, min(pos, rows))` of each head's K and V half: all rows of a local ring once it has wrapped, and the first `pos` rows of a global visit. `nn_ctx_copy` blits only those row runs, plus the conv states and logits slots; rows past `pos` may be stale in the destination because attention and the next writes never read them before overwriting them.

A persistent snapshot is version 3: a 128-byte header, the token ids as int32, the active KV row runs of every visit concatenated in visit, half and head order with no padding, the conv states, and the two logits slots. The header carries the checkpoint identity, the total size of its shards (`src/format/hf.h`) and the precision (`NN_PRECISION_*`) of the model that saved it, so a snapshot written for another checkpoint, or for the other precision, is rejected at load with the same identity error; a version 2 snapshot has no precision field and loads only at official precision. Its KV size is the compact byte count, not the reserved size of the KV buffer; the loader recomputes it from `pos` and the bf16 row size and rejects any mismatch. `nn_ctx_snapshot` captures this exact file layout into one shared-storage buffer with one GPU blit command buffer and no file I/O. `nn_snap_write` writes that buffer atomically (temporary file, fsync, rename, directory fsync) and touches neither the GPU nor the context, so a server can write it on a background thread while inference continues. `nn_ctx_save` is capture, write and free. Loading validates the header, identity, sizes, file length and ids before touching the context, then reads the compact KV through a staging buffer of at most 64 MB and scatters it into the active rows. A failure before overwriting starts leaves the context unchanged; after overwriting starts it resets the context to position 0.

## 4. One token on the GPU

`nn_exec_run(c, ids, n, rows)` (`src/model/exec.m`) runs `n` tokens at the next positions. For each token it creates **one command buffer**, has `nn_graph_encode` fill it with **one serial compute encoder** (in cache mode, one per stretch between expert hops, section 4.1), and commits it. Dispatches in a serial encoder see each other's writes in order, so the graph needs no explicit barriers.

The graph (`src/model/graph.m`) follows `docs/inkling2.md` §3.1:

```
embed + embed_norm                                            T1
for v in 0..47:                                               T2-T6
  at v = 18 and v = 30: AttnRes over [P2, P3] of the previous pass
                        -> the 48 message vectors of the pass  T5
  AttnRes over B ++ [h] + input norm  -> u_q, u_k, u_v        L1-L3
      (loop passes 2-3: message gates between AttnRes and the norm)
  q/k/v/gate/rel/sink projections                             A1-A3, A5-A6
  attention over the visit's KV cache, appending this token   A4, A7-A8
  output projection + attention short conv  -> r              L4-L6
  AttnRes + MLP norm  -> y  (loop passes 2-3: message gate)   L7-L9
  router -> top-8 ids and weights, kept in GPU memory         M1-M3
  8 experts: w13 + activation, w2 + weighted sum + MLP conv -> h   M4-M5, L10-L11
final AttnRes + norm, unembedding, softcap -> logits          T7-T8
```

Design points:

- **Routing stays on the GPU in Full mode.** The router writes expert ids and weights into the arena (`nn_route`, `src/gpu/abi.h`), and the expert kernels read them from there. Cache mode adds one bounded CPU service point for each visit (section 4.1); routing itself still runs on the GPU.
- **48 visits, one command buffer.** The loop layers 6-17 run three times with the same weights and separate caches. The graph tracks the block list `B` as a count of vectors in the arena; at the start of passes 2 and 3 it rewinds to `(h_pre, B_pre)`, which are still in place.
- **Fusion by function constant.** Short launches dominate decode at batch 1, so the graph fuses where the numerics allow: several projections in one launch, the short convs as epilogues of the matmul that feeds them, AttnRes with the RMSNorm that follows it, and a single attention kernel per visit while the keys fit in threadgroup memory. `docs/kernels.md` lists the kernels.
- **Logits only when needed.** During a prompt, only the last token runs the final AttnRes, norm and unembedding, unless the caller asked for every row's logits. The logits land in one of two arena slots (`pos % 2`), so the next step can start while the CPU still reads the previous one.

**Prompts** run in chunks of `nn_open_opts_t.chunk` tokens (0 means the model's maximum; `src/model/prefill.m`). Each chunk is one command buffer that runs all 48 visits over every token of the chunk, visit by visit, using the batched kernels (`gemm_*`, `*_T`, `attn_prefill`). That order is exact because a visit depends only on earlier visits and earlier positions (`docs/inkling2.md` §3.6). Two chunks are in flight at once. Only the last token runs the vocabulary head unless every row's logits are requested; then the unembedding runs 64 rows at a time. Prefill scratch (189 MB at 512 tokens; 744 MB at the cache mode's 2048) is allocated on first use, and the chunk is halved until weights, contexts and scratch fit the Metal working set. `chunk = 1` runs prompts token by token through the decode graph.

The chunk is 512 tokens in Full mode and 2048 when expert layers stream from the cache, where a chunk reads each streamed layer's missing experts once: a 512-token chunk routes to almost every expert of every layer, so a longer prompt streams those layers about once per chunk, and 2048 tokens cuts that to about twice for a 4096-token prompt. The scratch that the longer chunk needs, and the embedding stage that sizes with it, come out of the cache's expert memory instead of the pool. The plan reserves them for every cache budget, even one whose split ends up holding every layer resident and so keeps 512. Full mode keeps 512 because `embed_gather_T` takes its ids through `setBytes`, which is limited to 4 KB; cache mode reads them from a buffer instead.

### 4.1 Expert-cache hops

`nn_exec_model_open(..., xcache, ...)` selects the weight mode. `xcache = 0` is Full mode: every expert is wrapped with the rest of the weights and the command buffers contain exactly the same kernels as before. A nonzero `xcache` is cache mode and is the whole expert-memory budget, not the pool alone. The split's resident layers are wrapped no-copy with the weights and their `xtab` entries are final at load; the rest stream through `nn_xcache` (`src/model/xcache.m`): shared-memory segments of 256 MB, divided independently for the NVFP4 and MXFP8 formats into fixed-size expert slots. Only formats that still have streamed layers are sized. Every slot holds one layer's complete expert, with its parts at their checkpoint-relative offsets padded to 16 bytes. A grant loads missing parts with parallel `pread` through `F_NOCACHE` file descriptors, rewrites that layer's rows of `xtab` to the slot addresses and returns hits, misses, loaded bytes and time. Eviction is LRU among unpinned slots; the pool must hold at least `E` slots of every streamed format so one visit can select every expert. When the split makes every layer resident the pool is empty and no expert hop is encoded.

The GPU cannot know which experts a router chose before it runs, so cache mode inserts one hop after each streamed visit's routing kernel; a visit of a resident layer needs no hop because its addresses are already final. The hop uses one `MTLSharedEvent` per model and a monotonically increasing hop counter `n`: the encoder ends the compute encoder, appends request `n` to a fixed ring, encodes signal `2n-1`, encodes a wait for `2n`, and opens a fresh encoder. One dedicated service thread per model waits on a condition variable while no hop is outstanding. With one outstanding it spins on the event's `signaledValue` (an ARM `yield` hint in the loop), serves request `n` when it sees `2n-1`, and sets the event to `2n`. Serving reads that visit's ids from the shared routing buffer, unions duplicate expert ids, validates them and grants them in the pool. Decode reads `nn_route.ids` with stride `k`; prefill and multi-row read their `rids` matrix as `R` rows of `k` contiguous ids. The pool is only touched by that service thread, so grants need no lock.

The ring has `NN_XHOP_RING = (NN_INFLIGHT + 1) * (NN_VISITS + 1) = 9 * 49 = 441` entries. The largest encoder-side backlog comes from token-by-token prompts: eight decode command buffers are kept in `fly`, and the ninth is encoded and committed before the oldest is waited on; each decode command buffer can have 48 expert hops plus its embedding hop. Greedy pipelining needs only 2 x 49, prefill at most two chunk buffers x 48 (the embedding-stage slot is only overwritten after its previous chunk completes), and a multi-row step 48. Overflow means the executor's ordering assumption or this derivation was violated; it records an `NN_E_UNSUPPORTED` service error and releases the wait rather than overwriting an unserved request.

A grant failure still releases the wait, records one `NN_E_IO` error on the hop service and poisons every later step. A GPU command-buffer failure sets the event to the highest assigned even value, releasing every later encoded wait, then waits until the service thread has drained every already-encoded hop. This is required because Metal may already have command buffers with larger hop numbers queued behind the failed one. Command buffers remain ordered on the model's one queue: each step encodes and commits its buffers before the next step encodes, and prefill's separate logits/head buffer follows the chunk whose output it reads. The grant therefore always finishes before any later command buffer can overwrite the ids the service thread reads or overwrite the expert addresses for the next layer; eviction of a slot can happen only after the GPU work that used it, since the next grant is itself ordered behind a later signal in the same queue.

The input embedding is paged through the same shard map in cache mode. `nn_xhop` owns a shared staging buffer with two large slots of one chunk's rows (512, or 2048 in cache mode), a matching buffer of the sequential row ids that `embed_gather_T` reads, and a 16-row decode ring. Prefill and multi-row ids are known on the CPU: encoding copies their bf16 rows there bit for bit and the unchanged gather kernels read the slot as a compact table with row indices `0..n-1`. Prefill alternates the two large slots and waits for a slot's previous chunk before copying over it; synchronous multi-row steps reuse a large slot. A single-row step encodes an embedding hop before the gather whether its id is known or only the previous pipelined greedy step's GPU pick. The service thread copies that row, reading the id from the shared arena in the picked case. Because contexts share the decode ring and their positions need not differ, even a known id uses the hop: the copy is then ordered behind the earlier command buffer, which has finished before the signal in the model's ordered queue. Because the copied bytes are exactly the checkpoint rows, cache-mode logits are bit-identical with Full.

**A single-row step** has two paths.

- **Greedy** (`nn_exec_greedy_submit`, `nn_exec_greedy_wait`, `nn_exec_greedy_cancel` in `src/model/exec.m`). The decode graph also runs `argmax` over the logits on the GPU (ties go to the lowest id) and writes the chosen id into the arena. A step submitted without a token reads its input from there, so the next step can be queued before the CPU has seen the current token. At most two steps are in flight. `nn_exec_greedy_wait` waits for the oldest and returns the token it picked. `nn_exec_greedy_cancel` rolls back a step that was queued behind another: it restores the conv states from a snapshot taken when the step was queued and moves the position back; the KV rows it wrote lie past the position, where the next step overwrites them.
- **Sampled** (`nn_decode_step`). One `nn_exec_run` with `n = 1`, which waits for the command buffer; the CPU then reads the logits.

**Multi-row steps** (`nn_exec_step_rows`, internal) run up to 16 rows, each a token of some context at its next position, in one command buffer: independent contexts, consecutive tokens of one context (causal among themselves), or both. The dense weights are read once for all rows and each selected expert once for the rows that chose it. `docs/multirow.md` describes the layout, the per-context state and the kernels. `nn_step_batch` is its public form: one row per context, and with `next` an `argmax_rows` launch after the unembedding picks every row's greedy token, so the CPU reads only the logits of rows it samples. Prompt-lookup speculative decoding uses the consecutive form for greedy and sampled streams (`docs/multirow.md` §10).

## 5. Generation

`nn_generate` (`src/api/nomnom.c`) is the generation loop; the CLI uses it, and the server runs the same token side through `src/api/gen.h`:

1. `nn_prefill` runs the prompt; only the last row's logits are kept.
2. The CPU picks the first token from the prompt's f32 logits in the shared arena: `nn_argmax` for greedy (ties go to the lowest id), or the sampler (`src/sample/sampler.c`) when temperature or a penalty is set. With the sampler, every later token is picked the same way. Greedy and sampled generation then run synchronous prompt-lookup speculative steps (`docs/multirow.md` §10): the CPU drafts from the token history and one multi-row step verifies the drafts and the target's own next token. The official checkpoint always supports those steps; on a checkpoint that does not, greedy generation is pipelined instead: the loop submits the first token and the step after it, then each iteration waits for the oldest step's token (picked on the GPU, section 4) and queues one more step, so the GPU computes the next token while the CPU detokenizes and delivers the current one.
3. The streaming detokenizer withholds bytes until they form complete UTF-8. Text that could be the start of a stop string is held back too. The callback gets final text only.
4. Generation ends at EOS (unless `ignore_eos`), `max_tokens`, a stop string, the callback's request, or the context end (`NN_E_CTX`). The token that ends generation is not run through the model: a speculative run is trimmed back to the last emitted token, and in the pipelined fallback a step already queued for it is rolled back with `nn_exec_greedy_cancel`.
5. Otherwise the loop repeats. With the sampler on the fallback path, `nn_decode_step` first runs the token. In the pipelined greedy fallback the step is already in flight, and the loop queues the one after it unless that step would pass `max_tokens` or the end of the context.

**Several sequences.** A caller with several contexts runs each prompt with `nn_prefill`, then steps all of them together with `nn_step_batch` (up to `NN_BATCH_MAX` = 16 contexts a call). Steps are synchronous: the call waits for the GPU, so a context can join or leave between any two steps. `src/api/gen.h` gives such a caller what `nn_generate` does per token.

**Serving** (`apps/nomnom/serve.c`). A thread per connection reads and parses its request, queues it and writes the response. One scheduler thread owns the model and a pool of contexts (`--parallel`, default 16; fewer when they do not fit at `--ctx` positions, default 16,384). It loops:

1. Admit queued requests while a context has no request, in arrival order; render and tokenize their prompts and place each in a context (the prompt cache, below).
2. Prefill prompt tokens, earliest admitted prompts first: all of them while no request is generating, otherwise up to 256, so a long prompt takes several rounds. A prompt's last slice gives its first token.
3. Step every request that is generating. Every request on a checkpoint with multi-row support has a speculative object, so one `nn_spec_gen_step_batch` verifies the group; a request without one takes part as a one-row stream, and a checkpoint that cannot run multi-row steps falls back to `nn_step_batch` or the pipelined single-request path. Greedy requests take the GPU's pick; sampled ones read their own row logits.
4. Retire the requests whose generation ended (EOS, `max_tokens`, a stop string, the context end, a client that stopped reading) and free their contexts.

The 256-token budget bounds how long new prompts hold up the running requests between two steps.

**Prompt cache.** A context without a request may hold a copy of a recent prompt as it stood after prefill, before generation. When a prompt is fully prefilled, the scheduler copies its context (`nn_ctx_copy`: the KV rows in use, conv states and position, one GPU blit) into a context without a request, an empty one first, else the least recently used cached one. A new request whose token sequence starts with a cached prompt, strictly shorter than its own, starts from a copy of that context (or takes the context over when no other is free) and prefills only the rest; the longest such prompt wins. Requests always take precedence: a cached prompt is evicted, least recently used first, when a request needs its context.

Snapshot paths are keyed by the checkpoint identity plus every `*.safetensors` file's name, size and modification time, so a fine-tune with the same layout does not reuse another checkpoint's snapshots.

With `--prefix-cache`, prefill also stops at the last 512-token boundary of the prompt and of a long system message. At each such position the scheduler calls `nn_ctx_snapshot` (the only GPU work: one blit of the live state into host memory) and queues the snapshot with its path. A writer thread owned by the server writes it with `nn_snap_write`, then evicts least-recently-used snapshots over `--prefix-cache-gb`. Writes to one path are deduplicated while queued or in flight; at most one snapshot is being written, with at most 1 GiB of further snapshots queued. A save over that cap is skipped. The queue has its own lock, and when the server shuts down the scheduler stops first and the writer is then closed and joined after writing every queued snapshot. A lookup skips a path whose write is queued or in flight, so it never reads a snapshot that the atomic rename has not yet published.

A disk probe runs in the context chosen for the new request, which can be the context holding the in-memory hit. A failed `nn_ctx_load_prefix` leaves that context unchanged when it fails before overwriting, but resets it to position 0 once overwriting has started. The probe therefore compares positions, and the fallback uses the in-memory hit whenever it is still there: directly when the probe ran in its context, or through `nn_ctx_copy` when the probe ran in a spare. The request resets its context only when neither the disk nor the memory hit is usable. Corrupt snapshots (`NN_E_FORMAT`, `NN_E_ARG`) are unlinked as before.

Only whole cached prompts are reused, never a shorter part of one. A context cannot go back to an earlier position: the short-conv states keep only the last three inputs, and the local visits' 1024-row rings have overwritten older keys. Snapshotting at the end of the prompt, rather than reusing the context after generation, is what makes multi-turn chat hit: the next turn's prompt repeats the conversation, but the template renders the previous answer without the reasoning the model generated, so the finished context's tokens are not a prefix of it, while the previous prompt is. Responses report the reused tokens as `usage.prompt_tokens_details.cached_tokens`. The token side runs through `src/api/gen.h`, so a request gets what `nn_generate` would give it with the same parameters, up to the multi-row step's f32 summation order. Output goes to the connection thread through a buffer, so a slow client never stalls the batch. A stream that asks for `stream_options.include_usage` gets a final chunk with no choices and the token counts before `[DONE]`, as OpenAI-compatible clients such as the AI SDK expect. On SIGINT or SIGTERM, queued requests get 503 and running ones end at their next token.

`nn_stats` accumulates prompt and generated token counts, prefill and decode time, TTFT of the last call, load time, resident weight bytes and reserved KV bytes. In cache mode it also exposes the pool's actual bytes, the number of resident expert layers, the share of expert bytes the pool holds, hit and miss counts, bytes and wall time spent reading experts, and wall time spent in the hop service thread. A speculative chain measures its wall time from the first step to the end, including detokenization and the callback. On the fallback path with the sampler, decode time sums the `nn_decode_step` calls; in the pipelined greedy fallback it is the wall time from the first submitted step to the end of the loop.

## 6. Tokenizer and chat

The tokenizer (`src/tok/tokenizer.c`) splits raw text on special tokens first (leftmost, longest), then pre-tokenizes each plain segment with the o200k regex and applies byte-level BPE. The merge order comes from token ids, so the tokenizer files carry no merge table. There is no BOS token.

`nn_chat_render` (`src/tok/chat_template.c`) renders the text-only subset of the model's `chat_template.jinja`: roles system, user, assistant and tool, plus the "Thinking effort level" system line (levels `none` 0, `minimal` 0.1, `low` 0.2, `medium` 0.7, `high` 0.9 (default), `xhigh` and `max` 0.99, or a number in [0, 0.99]). The template has no generation prompt: the model writes `<|message_model|>` itself, usually followed by a `<|content_thinking|>` part and a `<|content_text|>` part, then EOS. The CLI and server tell reasoning from answer by those two special tokens (`apps/nomnom/cli.c`); the server returns the reasoning as `reasoning_content`.

`nomnom chat` keeps the conversation as messages and renders and tokenizes the whole conversation every turn. Of the live context and a snapshot context taken after the previous turn's prompt, it starts from the one whose tokens are the longer prefix of the prompt (the live one on a tie, which needs no copy) and prefills only the rest; it resets and prefills the whole prompt only when neither is a prefix. A copy carries the source's logits, so a context that already holds the whole prompt generates without a prefill. The snapshot is refreshed after each prompt and before generation because the template can render the previous answer without the reasoning the model generated, so the finished context's tokens are not always a prefix of the next prompt. `--stats` reports how many prompt tokens a turn reused.

## 7. Memory

The checkpoint's dense tensors stay bf16 and its experts keep their NVFP4 or MXFP8 encodings. In Full mode the resident weights are the checkpoint's own bytes for the tensors the graph reads: 18.9 GB for the official checkpoint. In cache mode the input embedding and the streamed layers' experts are not resident; the memory is the other weights, the resident expert layers, the expert pool and the embedding stage. `nn_stats_t.weights_bytes` reports the resident weight total the open counted, not the pool or the stage.

With `--precision compact` (section 2.1) the dense GEMV weights and the embedding are NVFP4 (9 bytes per 16 weights: 8 of codes and an e4m3 scale, against 32 in bf16), the unembedding likewise, and the four MXFP8 expert layers are NVFP4 rather than MXFP8: 18 bytes per 32 weights against 33, about 45% less per expert, kept resident. The budget plan counts all of it as dense, so cache mode streams a smaller set of expert bytes and Full needs less overall.

| Item | Size | Source |
|---|---|---|
| Weights | 18.9 GB | bf16 dense tensors, the checkpoint's NVFP4/MXFP8 experts, f32 queries (`docs/inkling2.md` §2, §5) |
| KV, global visits | 32,768 B per context position | 8 visits x 2 (K, V) x 8 heads x 128 x 2 B (`docs/inkling2.md` §4.2) |
| KV, local visits | 4096 B x 40 x min(ctx, 1024) | 167.8 MB once the context reaches 1024 |
| Conv states | 3.83 MB | 48 visits x 3 x (1024 + 1024 + 2304 + 2304) x 4 B (f32) |
| Arena | about 4-6 MB | mostly the two logits slots (2 x 200,058 x 4 B) and attention scratch that grows with ctx |

`nn_ctx_bytes` in `src/model/ctx.m` computes the context total. At the default 4096 positions a context takes about 0.31 GB; at the 32,768 maximum, about 1.25 GB, of which the global KV is exactly 1 GiB.

At model open the public API first plans memory. Full must fit in Metal's `recommendedMaxWorkingSetSize`, less the GPU memory other processes hold (IOKit's `In use system memory`, which counts against the same wired limit) and a 512 MB margin, together with one context, the rollback capture and a full prefill chunk's scratch. A cache plan also pays the longer chunk's prefill scratch and the embedding stage before sizing the expert memory. The model must also fit in the RAM the running apps leave: physical memory less the memory wired now (the kernel's and other processes' GPU buffers) and the memory compressor's pages, half of the apps' anonymous memory (what macOS can compress away) and a 1.5 GB reserve. Wiring past that starves macOS, which then kills the model or restarts the Mac. When Full does not fit, `auto` uses the room left for an expert cache; `balanced`, `lite` and a numeric GB request fail rather than silently shrinking when their cache does not fit the room. The smallest cache is 4 GB. When raising the working-set limit would run Full, still leave the system 3 GB and fit beside the apps running, the startup line prints the `iogpu.wired_limit_mb` value that does it. Each further `nn_ctx_new` must fit beside the weights and the other contexts together with the prefill scratch and the multi-row scratch, which all contexts share; otherwise it fails and `nn_last_error` says how many contexts fit. The context bytes are independent of the weights:

| Positions per context | Bytes per context |
|---:|---:|
| 512 | 0.109 GB |
| 1,024 | 0.209 GB |
| 2,048 | 0.243 GB |
| 4,096 | 0.310 GB |
| 8,192 | 0.444 GB |
| 16,384 | 0.713 GB |
| 32,768 | 1.251 GB |

Up to 1,024 positions the local rings grow with the context; past it only the global visits' 32 KB per position does. When a forced Full mode or an internal executor open does not fit, the error names the sysctl that raises the limit (`iogpu.wired_limit_mb`), or, when the apps running leave too little RAM, how much app memory to close.

## 8. Not supported

Each of these is a deliberate limit of the current code, not a bug:

| Feature | Where it stops |
|---|---|
| Vision and audio | The engine binds only the tensors the graph reads, so `model.visual.*` never becomes resident; the chat template is text only; the server rejects image and audio parts, tool messages and non-empty tool lists (`apps/nomnom/http.c`). |
| MTP drafter (speculative decoding) | The drafter ships in a separate `mtp.safetensors` that the engine does not open (`docs/inkling2.md` §2.5), and there is no code for it. |
| Context above 32k | `NN_CTX_MAX` is 32768 in `src/api/nomnom.c`. |
| More than 16 sequences per step | `NN_BATCH_MAX`; the server queues requests beyond its pool. |
| Contexts of different capacities | Every context of a model has `nn_open_opts_t.ctx` positions: the multi-row step passes per-visit offsets once for all rows. |
| Dropping positions | The API has only `nn_ctx_reset` (section 3). |
| Other precisions | The engine reads the checkpoint's own BF16 dense tensors and unembedding and its NVFP4 or MXFP8 experts; there is no quantizer or 4-bit build. |
| Other models | `hf_open` requires Inkling-2's tensor names and `check_dims` its layer layout. |
| Weights larger than memory in forced Full mode | `memory = full` requires every expert to fit; `auto`, `balanced`, `lite` and numeric cache sizes hold whole layers resident and stream the rest through a bounded pool. |
