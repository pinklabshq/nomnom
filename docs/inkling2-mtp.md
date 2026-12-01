# Inkling-2-Mini DSpark drafter (`mtp.safetensors`): implementation spec

This spec covers the speculative-decoding drafter that ships with Inkling-2-Mini. Thinking Machines calls it "DSpark" in the blog and "MTP" in `config.json` (`mtp_config`). The goal is greedy speculative decoding in nomnom whose output is **identical** to plain greedy decoding of the main model. Read it together with `docs/inkling2.md`, which defines visits, `h`, `B` and the main-model numerics.

## 0. Sources

There is **no drafter code in transformers 5.24.0**. A grep of `transformers/models/inkling2_loop/` for `mtp|draft|markov|dspark|spark` finds nothing, and `generation/` has no Inkling candidate generator. No other installed package implements it either (the venv has no sglang or vllm, and mlx-lm has no Inkling model). The only implementation is in SGLang, which this spec cites:

| Short name | Location |
|---|---|
| `MTP:` | sglang `python/sglang/srt/models/inkling2_mtp.py` (main @ `6a4e10a`, 2026-11-23) |
| `MTPK:` | sglang `python/sglang/kernels/ops/speculative/inkling2_mtp.py` (Triton: `mix_rmsnorm`, `rnn_inputs`, `rnn_gates`) |
| `DF:` | sglang `python/sglang/srt/models/dflash.py` (the DFlash backbone `Inkling2ForConditionalGenerationMTP` inherits) |
| `DS:` | sglang `python/sglang/srt/models/dspark.py` (Markov-head base classes, LM-head projection) |
| `DD:` | sglang `python/sglang/srt/speculative/dspark_components/dspark_draft.py` (draft forward, Markov loop) |
| `DW:` | `.../dspark_components/dspark_worker_v2.py`; `DV:` `dspark_verify.py`; `DKV:` `dspark_kv_inject.py`; `DC:` `dspark_config.py` |
| `IW:` | sglang `python/sglang/srt/speculative/inkling2_mtp_worker.py` |
| `FA:` | sglang `python/sglang/srt/layers/attention/flashattention_backend.py` |
| `DU:` | sglang `python/sglang/srt/speculative/dflash_utils.py` |
| `MS:` | sglang `python/sglang/kernels/ops/speculative/dspark/markov_sample.py` |
| `CFG:` | sglang `python/sglang/srt/configs/inkling2.py` (main) |
| `PRM:` / `PRC:` | `models/inkling2.py` / `configs/inkling2.py` at the head of sgl-project/sglang#51926 ("Support Inkling-2-Mini", open, head `b6eb465`). Main does not yet run the looped Mini target, so the capture code comes from the PR. `inkling2_mtp.py` is identical on main and the PR. |
| checkpoint | `~/models/inkling-2-mini/{config.json (mtp_config), hf_quant_config.json (mtp group), mtp.safetensors}` |
| blog | https://huggingface.co/blog/inkling2mini: "a three-layer DSpark draft"; "The draft reads the inputs to decoder visits 5, 23, and 41, plus the final normalized state at index 48." |
| cookbook | https://docs.sglang.io/cookbook/autoregressive/ThinkingMachines/Inkling-2-Mini: "The DSpark recipes verify 8 draft tokens per step." |

**Verification status.** SGLang needs CUDA, so its code was read but not run. `tools/ref/mtp_drafter.py` reimplements the drafter in torch, following this spec, and it runs on the real `mtp.safetensors`. It has **not** been validated against SGLang. Section 9 measures its acceptance on engine trajectories and checks it by ablation.

## 1. What the drafter is

DSpark is a DFlash-style **block drafter** with a sequential correction head:

1. **Backbone.** 3 dense decoder layers (Qwen3-style: pre-RMSNorm, GQA attention with per-head q/k RMSNorm and RoPE, SiLU MLP). They run **once per step**, non-causally, over a block of 8 rows: `[anchor token, mask, mask, …, mask]`. Each layer attends to the block itself **and** to per-layer context K/V. The context K/V is projected from the main model's hidden states at every committed position ("target-feature KV injection").
2. **Fusion.** The main model contributes 4 feature vectors per token (visit inputs 5, 23, 41 and the final normalized state). There is no `fc` projection. Each consumer (3 layers + the Markov head) mixes the 4 taps with its own softmax weights (`fuse_weight`) and RMS-normalizes the mix (`dflare_norm`). This is the "DFlare backbone: layer-wise target fusion".
3. **Markov head (`rnn_hidden`).** A GRU-like recurrent cell with rank 256 that runs over the 7 draft positions **sequentially**. At step *i* it reads the token drafted at step *i−1*. Its output is a hidden-space correction that is added through the LM head. This makes the 7 drafts semi-autoregressive, where plain DFlash drafts are independent.

The embedding (`embed` + `embed_norm`) and the LM head (`unembed`, final softcap 30) are **shared with the main model**. The drafter has no embedding or LM head of its own.

## 2. Tensors (`mtp.safetensors`, 56 tensors, all BF16, 635,795,744 data bytes)

The header was read directly. `hf_quant_config.json` → `mtp` puts all 56 tensors in one BF16 `cast` group, so nothing is quantized. SGLang refuses a quantized drafter or a quantized target LM head (`MTP:112-113`, `MTP:168-169`).

Per layer `i ∈ {0, 1, 2}` (prefix `layers.{i}.`):

| Name | Shape | Bytes | Role |
|---|---|---|---|
| `dflare_norm.weight` | [2304] | 4,608 | RMSNorm gain for this layer's fused target context (`MTP:161`, `MTP:306`) |
| `input_layernorm.weight` | [2304] | 4,608 | pre-attention RMSNorm (`DF:1061`) |
| `post_attention_layernorm.weight` | [2304] | 4,608 | pre-MLP RMSNorm (`DF:1069`) |
| `self_attn.q_proj.weight` | [3072, 2304] | 14,155,776 | Q, 24 heads × 128 |
| `self_attn.k_proj.weight` | [1024, 2304] | 4,718,592 | K of block rows, 8 heads × 128 |
| `self_attn.v_proj.weight` | [1024, 2304] | 4,718,592 | V of block rows |
| `self_attn.o_proj.weight` | [2304, 3072] | 14,155,776 | output projection, no bias |
| `self_attn.q_norm.weight` | [128] | 256 | per-head RMSNorm on q, before RoPE |
| `self_attn.k_norm.weight` | [128] | 256 | per-head RMSNorm on block k, before RoPE |
| `self_attn.k_proj_ctx.weight` | [1024, 2304] | 4,718,592 | K of **context** rows, from the fused target features (`MTP:153-159`, `MTP:357`) |
| `self_attn.v_proj_ctx.weight` | [1024, 2304] | 4,718,592 | V of context rows |
| `self_attn.k_norm_ctx.weight` | [128] | 256 | per-head RMSNorm on context k, before RoPE (`MTP:160`) |
| `mlp.gate_proj.weight` | [9216, 2304] | 42,467,328 | SiLU gate |
| `mlp.up_proj.weight` | [9216, 2304] | 42,467,328 | up |
| `mlp.down_proj.weight` | [2304, 9216] | 42,467,328 | down |

That is 174,602,240 bytes per layer and 523,806,720 for 3 layers. The MLP is **dense**, not MoE: `intermediate_size` 9216 = 4 × 2304 (`DF:839-897`, `hidden_act="silu"` set at `CFG:191`).

Global tensors:

| Name | Shape | Bytes | Role |
|---|---|---|---|
| `fuse_weight` | [4, 4] | 32 | rows = consumers (layer 0, 1, 2, Markov head), cols = taps (visit-input 5, 23, 41, final norm). Used as `softmax(row)` (`MTP:136-139`, `MTP:411-417`) |
| `mask_embed` | [2304] | 4,608 | input vector of rows 1..7 of the block (`MTP:140`, `MTP:209-218`) |
| `norm.weight` | [2304] | 4,608 | final RMSNorm of the backbone (`DF:1237`) |
| `markov_head.markov_w1.weight` | [201024, 256] | 102,924,288 | low-rank embedding of the previous drafted token (`MTP:37`, `MTP:69-70`) |
| `markov_head.rnn_proj.weight` / `.bias` | [768, 5120] / [768] | 7,864,320 / 1,536 | cell projection. Input width `2·256 + 2·2304`, output `3·256` = (gate, candidate, output) (`MTP:38`) |
| `markov_head.hidden_out.weight` / `.bias` | [2304, 256] / [2304] | 1,179,648 / 4,608 | rank-256 latent → hidden-space correction (`MTP:39`) |
| `markov_head.dflare_norm.weight` | [2304] | 4,608 | RMSNorm gain of the Markov head's fused target feature `f_rnn` (`MTP:40`, `MTP:235-241`) |

The checkpoint's softmaxed `fuse_weight`, rows = consumer, cols = taps (visit 5, 23, 41, final):

```
layer 0      0.093 0.113 0.688 0.106
layer 1      0.330 0.223 0.348 0.100
layer 2      0.181 0.060 0.288 0.472
markov head  0.202 0.015 0.748 0.035
```

Every tap carries weight somewhere, so all 4 must be captured.

## 3. `mtp_config` fields

| Key | Value | Meaning |
|---|---|---|
| hidden_size | 2304 | same as the target (`CFG:157-158` enforces it). Context features enter without projection |
| num_hidden_layers | 3 | drafter decoder layers |
| num_attention_heads / num_key_value_heads / head_dim | 24 / 8 / 128 | GQA, 3 query heads per KV head, as in the main model |
| intermediate_size | 9216 | **dense** SiLU MLP per layer |
| q_bias / o_bias | false / false | no projection biases (`MTP:114-117`) |
| rms_norm_eps | 1e-6 | every drafter RMSNorm |
| rope_theta | 1e6 | **The drafter uses RoPE; the main model has none.** Full-width (rotary_dim 128), NeoX half-split, standard `inv_freq = θ^(−2j/128)` (`DF:422-449`, no `rope_scaling`, `is_neox_style` defaults to true). It is applied to q and block k (`DF:596`) and to context k (`MTP:310`), at **absolute token positions** |
| max_position_embeddings | 1048576 | RoPE table size only |
| local_layer_ids | [0, 2] | layers 0 and 2 are sliding (`layer_types`, `CFG:197-200`), layer 1 is full. Unlike the main model, `local_layer_ids` **is** read here |
| sliding_window_size | 1024 | local drafter layers see the **last 1024 context positions plus the whole block** (block-anchored, see 5.3) |
| block_size | 8 | draft block = 1 anchor + **7 drafted tokens** (`gamma = block_size − 1`, `MTP:122-123`, `CFG:202`). Verify window = 8 tokens (`DW:272-274`). SGLang refuses any other block size (`MTP:163-165`) |
| markov_rank | 256 | width of the recurrent state, the token embedding `markov_w1` and the latent |
| markov_head_type | rnn_hidden | the Inkling-specific GRU-like cell whose output is a **hidden-space** correction through the LM head (`CFG:159-160`). It is neither the generic `rnn` head of `DS:345-388`, which uses a different `joint_proj` without `f_rnn`, nor the `vanilla` logit-bias head |
| target_layer_ids | [5, 23, 41, 48] | **visit indices** in execution order (48 = the post-final-norm sentinel, `PRC:318-327`) |

Derived settings that SGLang adds (`CFG:184-210`): `is_causal=False`, `sample_from_anchor=False`, `tie_word_embeddings=False` (shared from the target instead), `final_logit_softcapping=30` copied from the target, `mask_token_id=0`. The mask token id never matters, because `forward_embed` overwrites rows 1..7 with `mask_embed` (`MTP:209-218`).

## 4. Main-model state the drafter consumes

### 4.1 Target features (4 × 2304 per token)

For each token position `s`, the main model exports `F[s] = [F5, F23, F41, F48]`, each a BF16 2304-vector:

| Tap | Definition in `docs/inkling2.md` terms | Source |
|---|---|---|
| `F5` | `h` entering visit 5 (layer 5): the partial block sum of layers 0–4 = output `h` of visit 4 | `PRM:384-386` capture `state.partial` **before** the visit |
| `F23` | `h` entering visit 23 (pass 2, layer 11): partial sum of pass-2 layers 6–10 = output of visit 22 | `PRM:407-410` |
| `F41` | `h` entering visit 41 (pass 3, layer 17): partial sum of pass-3 layers 12–16 = output of visit 40 | same |
| `F48` | the final normalized state `y` (T7, `rmsw(AttnRes(...), norm)`, BF16), i.e. the vector the main LM head reads | `PRM:362-364` |

These are **not normalized** (except `F48`) and are taken in BF16 (`.to(lm_head.weight.dtype)`, `PRM:386`). The engine needs a tap after visits 4, 22 and 40 and after T7. `docs/inkling2.md` §9 item 27 warns that HF `output_hidden_states[48]` is replaced by the final normed state. That matches tap 48 here. Entries 5, 23 and 41 of that tuple are the inputs of those visits.

Which positions:
- **Prefill:** every prompt position. SGLang injects context K/V for all of them (`DW:862-900`, `DKV:127-145`).
- **Each verify step:** the first `n_commit` rows of the verify window (the anchor plus the accepted drafts). Their features come from **the verify forward itself**, so no extra main-model pass is needed (`DV:387-433`, `DKV:` `store_prefix` with `commit_lens`).
- `f_rnn` uses `F` of the **last committed position** (`p − 1`, where `p` is the new anchor position): the last prompt row after prefill (`IW:80-89`), or verify row `n_commit − 1` after a verify step (`MTP:250-259`).

### 4.2 KV caches

The drafter does **not** read the main model's KV caches. It keeps **its own** per-layer K/V caches, 3 layers × 8 KV heads × 128, holding **context** K/V derived from `F` (section 5.2). Per position per layer that is 2·8·128·2 B = 4 KiB BF16. Layer 1 (full) grows with context: 4 KiB × n, so 128 MiB at 32k. Layers 0 and 2 need only the last 1024 positions: 2 × 4 MiB.

## 5. Forward pass

Notation: `rms(x, g) = g ⊙ x / sqrt(mean(x²) + 1e-6)` in fp32, output rounded to BF16 as in SGLang's RMSNorm. `p` = position of the anchor = the number of committed tokens. Shapes are for batch 1.

### 5.1 Per-consumer fusion (`mix_rmsnorm`, `MTPK:7-57`, `MTP:230-241`)

```
α = bf16(softmax(fuse_weight.float(), dim=-1))          # [4,4], computed once at load (MTP:411-417)
mix_c(F[s]) = rms( Σ_{j=0..3} α[c,j] · F[s,j]  (fp32 accumulate),  gain_c ) → bf16
   c = 0,1,2 : gain = layers.{c}.dflare_norm.weight
   c = 3     : gain = markov_head.dflare_norm.weight     (f_rnn)
```

### 5.2 Context K/V for a committed position `s` (`MTP:284-345`)

For each layer `i`:
```
ctx  = mix_i(F[s])                                       [2304] bf16
k    = k_proj_ctx_i · ctx  → [8,128];  v = v_proj_ctx_i · ctx → [8,128]   (bf16 GEMMs, no bias)
k    = rms_perhead(k, k_norm_ctx_i)                      (eps 1e-6)
k    = RoPE(k, pos = s)                                  (θ = 1e6, NeoX)
store (k, v) in drafter cache layer i at position s      (v: no norm, no scale)
```
This runs for all prompt positions after prefill, and for the `n_commit` committed rows after every verify. Cost per position: 3 × 2 × 2304 × 1024 = 14.2 M MACs.

### 5.3 Draft block (`MTP:261-277`, `DF:1408-1463`, `DD:599-716`)

Inputs: anchor token `a` (the token at position `p`, the bonus token of the last verify or the prefill's first output), `p`, and the context caches for positions `< p`.

```
D0  x[0]   = rms(embed[a], embed_norm)      # the TARGET's normed embedding (IW:57-58, PRM get_input_embeddings)
    x[1:8] = mask_embed                     # [8, 2304] bf16
    positions = p .. p+7                    # DKV:420, DD:614-620
D1  res = x;  hin = rms(x, input_layernorm_0)
    for i in 0..2:
      if i > 0: res = res + mlp_out;  hin = rms(res, input_layernorm_i)      # fused add+norm (DF:1103-1112)
      q = q_proj_i·hin → [8,24,128];  k = k_proj_i·hin → [8,8,128];  v = v_proj_i·hin → [8,8,128]
      q = RoPE(rms_perhead(q, q_norm_i), pos);  k = RoPE(rms_perhead(k, k_norm_i), pos)     (DF:587-596)
      keys/values:  layer 1 (full):     context positions [0, p)        ++ block rows p..p+7
                    layers 0, 2 (local): context positions [max(0,p-1024), p) ++ block rows p..p+7
      attention: NON-causal (every block row sees all 8 block rows), GQA (q head h → kv head ⌊h/3⌋),
                 scale 1/√128, plain softmax: no sink, no bias, no clip, no logit softcap
      o = o_proj_i · concat_heads(attn)                                      (DF:602-609)
      res = res + o;  h2 = rms(res, post_attention_layernorm_i)
      mlp_out = down_i · (silu(gate_i·h2) ⊙ (up_i·h2))                       (DF:890-897)
D2  Hn = rms(res + mlp_out, norm)            # [8, 2304] bf16, the backbone output (DF:1449-1463)
```

**The local-layer window** is "block-anchored" (`MTP:146` sets `window_anchor_at_start`). `FA:1884-1924` computes `start = (cache_len − query_len) − (window_left + 1)`, where `window_left = sliding_window − 1 = 1023` (`DU:354-355`). Every one of the 8 queries therefore sees the **same** key set: the 1024 context positions before `p`, plus all 8 block rows. There is no per-query sliding.

**The block's own K/V** are written into the drafter cache at slots `p..p+7` (`save_kv_cache=True`, draft cache loc = the verify-window slots, `DD:620-621`). The verify commit then overwrites the committed slots with context K/V (5.2). Uncommitted slots are never read again. Positions `≥ p'` are rewritten by the next block before they are attended. An engine can keep the block K/V in scratch and never write it to the context cache. The result is the same.

### 5.4 Base logits (`DS:589-619`, `MTP:200-207`)

```
base[j] = U · Hn[j+1]     j = 0..6        # rows 1..7 only; row 0 (the anchor) is dropped (DD:83-101)
```
`U` is the **target's** LM head (`unembed`), unquantized in SGLang. `logits_mup_width_multiplier` is `None` for Inkling (`DW:261-265`; the config has no such key), so there is no division. The output is BF16. Rows ≥ 200058 are masked later.

### 5.5 Markov head, sequential over the 7 drafts (`DD:257-302`, `MTP:72-97`, `MTPK:65-160`, `MS:60-80`)

```
f_rnn = mix_3(F[p-1])                                   # [2304] bf16, staged per request (MTP:235-259)
state = 0  (bf16, [256]);  prev = a
for j in 0..6:
   inp    = concat(state, markov_w1[prev], Hn[j+1], f_rnn)        # [5120] = 256+256+2304+2304 (MTPK:105-135)
   z      = rnn_proj · inp + b                                    # [768] bf16
   g      = sigmoid(z[0:256]); c = tanh(z[256:512]); lat = tanh(z[512:768])
   state' = g ⊙ state + (1 − g) ⊙ c                               # each op rounded to bf16 (MTPK:76-80)
   corr   = hidden_out · lat + b_ho                               # [2304] hidden-space correction
   logit  = softcap(bf16(base[j] + U·corr), 30), masked to −inf for ids ≥ 200058   (MS:68-76)
   d_j    = argmax(logit);  prev = d_j;  state = state'
```
`lat` comes from the **pre-update** input (the same `z`). The state only feeds the next step. SGLang folds `hidden_out` into the LM head at load: `bias = Wfold · lat + bfold`, with `Wfold = U·W_ho` `[201024, 256]` and `bfold = U·b_ho`, computed in fp64 and stored in BF16 (`MTP:46-67`, `MTP:87-97`). So the correction costs one `[V × 256]` GEMV per step, not a full `U·corr`. Softcap is monotone, so for greedy drafting `argmax(base + bias)` is equivalent up to BF16 tie effects.

Output: draft tokens `d_0..d_6` for positions `p+1..p+7`.

**Drafter numerics do not affect correctness.** Verification decides what is emitted, so any drafter approximation changes only the acceptance rate. That frees the engine to quantize the drafter, reuse the MXFP8 `unembed`, or compute the Markov bias over the top-K candidates of `base[j]` only (section 7.2).

## 6. Draft → verify algorithm (greedy)

SGLang's loop (`DW:` decode path, `DD:453-560`, `DV:387-433`):

```
prefill(prompt[0..T-1]):
    main forward over T tokens with feature capture
    a  = argmax(logits[T-1])                         # first generated token = first anchor
    ctx K/V for positions 0..T-1 (5.2);  f_rnn source = F[T-1]
    p  = T
loop:
    d[0..6] = draft(a, p)                            # sections 5.3-5.5
    verify window (w = 8 tokens) = [a, d0, …, d6] at positions p..p+7
    main forward over the window: causal attention over the committed context plus the
        earlier window rows; per-row logits; features F for every row
    t_i = argmax(logits row i),  i = 0..7            # the target's greedy token for position p+i+1
    acc = largest m ≤ 7 with d_j == t_j for all j < m
    emit d0..d_{acc-1}, then the bonus t_acc         # n_commit = acc + 1 tokens, all equal to greedy output
    commit: main-model state for rows 0..acc (positions p..p+acc); discard rows acc+1..7
            drafter ctx K/V for positions p..p+acc from F[row 0..acc]; f_rnn source = F[row acc]
    a = t_acc;  p = p + acc + 1
    stop if an emitted token is EOS (200006) or the length limit is reached; truncate after EOS
```

Why the output is identical: row `i` of the verify forward sees exactly the tokens `[…, a, d0..d_{i−1}]`. For `i ≤ acc` those equal the greedy prefix, so `t_i` is the greedy token at `p+i+1`. **This holds only if the batched verify path computes each row bit-identically to the single-token decode path** (section 8, R1).

Rows per step: up to 8 tokens emitted (7 drafts + bonus), minimum 1 (the bonus alone, which is no worse than plain decode in tokens). SGLang can also verify a shorter window ("ragged verify" with an online acceptance estimator, `DW:562-581`). Inkling has no confidence head (`MTP:130`). Any prefix `w ≤ 8` of `[a, d0..d6]` is valid. The Markov loop can stop after `w−1` steps.

### 6.1 Main-model rollback in nomnom

What the verify forward mutates in the main model (`docs/inkling2.md` §4.1), and how to undo it for rows `acc+1..7`:

| State | Action |
|---|---|
| Global KV (8 visits) | append 8 rows, then set length to `p + acc + 1` (truncate) |
| Local KV rings (40 visits) | The multi-row step stages its new K and V rows in scratch and commits them to the ring after attention, and rollback restores the ring rows a rejected run overwrote (`docs/multirow.md` §5, §9). A 1024-row ring is therefore enough. Without staging, the ring would have to hold `W + w − 1` = 1031 rows: a 1024-row ring overwrites rows `p−1024 .. p−1024+7`, and after a rejection with `w − n_commit ≥ 2`, the next query at `p' = p + n_commit` still needs keys from `p' − 1023` on, some of them overwritten. SGLang sizes the target SWA pool at `W` instead of `W − 1` under DSPARK (`PRM:540-542`) and checks the draft window against it (`IW:72-76`) for the same reason |
| Conv input histories (4 per visit, last 3 inputs) | keep the per-row conv inputs of the window (the batched path computes them anyway). New history = last 3 of `old ++ inputs[0..acc]`. SGLang's verify mode keeps the intermediate conv windows (`PR inkling2_sconv.py`, `_intermediate_window`) |
| Position counter | `p ← p + acc + 1` |
| `h`, `B`, messages | per token, nothing to roll back |

The drafter itself needs only its context caches and `f_rnn`, both written **after** verify for committed rows, so a rejection leaves nothing to undo. The Markov `state` resets to 0 every block.

## 7. Cost model (M4 Pro 24 GB, the former 4-bit nomnom build)

### 7.1 Main model

Measured decode on the former 4-bit build: 57.2 tok/s = **17.5 ms/token**. Bytes per decoded token in that build (NVFP4 everywhere, MXFP8 `unembed`):

| Part | Bytes/token |
|---|---|
| Attention matrices, 48 visits × 26.89 M params × 0.5625 B | ~726 MB |
| Controllers + routers + small tensors | ~141 MB |
| `unembed` MXFP8, 200058 × 2304 × 33/32 | ~475 MB |
| **Dense subtotal** (read once per forward, whatever the row count) | **~1,342 MB** |
| Experts, 48 visits × 8 × 4,478,976 B | **~1,720 MB** (scales with distinct experts) |
| Total | ~3.06 GB, i.e. ~175 GB/s effective at 17.5 ms |

### 7.2 Drafter per step (one 8-row block)

| Part | Bytes | MACs |
|---|---|---|
| 3 backbone layers (q, k, v, o, MLP), read once for 8 rows | 495.5 MB (BF16), ~139 MB if NVFP4 | 8 × 247.7 M = 1.98 G |
| Context K/V for `n_commit` rows | 28.3 MB | 14.2 M per row |
| Base logits, 7 rows through the shared MXFP8 `unembed` | 475 MB | 7 × 461 M = 3.23 G |
| Markov `rnn_proj`, 7 sequential GEMVs | 7 × 7.9 MB (cache-resident in practice) | 7 × 3.9 M |
| Markov bias, folded `[200058 × 256]` BF16, 7 sequential GEMVs | 7 × 102.4 = 717 MB | 7 × 51.2 M |
| …or bias over the top-K (e.g. 256) candidates of `base[j]` only | ~0 | ~0 |
| Attention over context | – | 6,144 MACs per key per row per layer (1032 keys local, `p+8` global) |

Per drafted token that is about 1.6 GFLOP. Per step: **1.77 GB** with the full BF16 fold (≈10.1 ms at 175 GB/s), **1.05 GB** with the top-K bias (≈6.0 ms), and **~0.70 GB** with an NVFP4 backbone plus top-K bias (≈4.0 ms). There are also 7 serial Markov dispatches, each small. Resident memory: +636 MB BF16 (or ~180 MB at NVFP4), plus drafter KV of 4 KiB × 3 layers per position.

### 7.3 Verifying `w` tokens in one batched pass

The dense weights are read once per pass. Each visit's experts are the **union** of the `w` tokens' top-8 sets. Measured on `~/models/fixtures/q4_chat19/router.i32` ([19 tokens, 48 visits, 8], the 19-token chat prompt), mean distinct experts per visit over all windows of `w` consecutive tokens:

| w | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| distinct experts / visit | 8.00 | 11.78 | 14.93 | 17.73 | 20.31 | 22.71 | 24.89 | **26.96** | 28.91 |
| ÷ 8w (sharing) | 1.00 | 0.74 | 0.62 | 0.55 | 0.51 | 0.47 | 0.44 | 0.42 | 0.40 |
| verify bytes, MB | 3,062 | 3,875 | 4,552 | 5,154 | 5,709 | 6,225 | 6,693 | 7,138 | – |
| `T_verify` at decode efficiency, ms | 17.5 | 22.1 | 26.0 | 29.5 | 32.6 | 35.6 | 38.3 | **40.8** | – |

The range for `w = 8` is 15–44 distinct experts per visit. NVFP4 visits alone average 26.76, MXFP8 visits 29.21. These are prompt tokens (system/user text with special tokens).

So verifying 8 tokens costs about **2.33×** a decode step, and the experts are 81% of that pass.

Re-measured on the 3,419 generated tokens of section 9 (windows of `w` consecutive generated tokens, all 48 visits), generated text shares experts slightly less:

| w | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| distinct experts / visit, generated | 8.00 | 12.46 | 15.98 | 18.95 | 21.54 | 23.83 | 25.90 | **27.78** | 29.50 |
| verify bytes, MB | 3,062 | 4,021 | 4,778 | 5,416 | 5,973 | 6,465 | 6,910 | 7,315 | – |

The range for `w = 8` is 20.7–35.7. On generated text, verifying 8 tokens costs **2.39×** a decode step.


### 7.4 Speedup

With per-draft conditional acceptance `α` (assumed i.i.d.), a window of `w` tokens emits on average `N(w) = (1 − α^w)/(1 − α)` tokens per step:

```
speedup(w) = N(w) · T_dec / (T_draft + T_verify(w)),     T_dec = 17.5 ms
```

Best `w` per row, from the tables above:

| α | T_draft 10.1 ms (BF16 fold) | T_draft 6.0 ms (top-K bias) | T_draft 4.0 ms (NVFP4 drafter + top-K) |
|---|---|---|---|
| 0.6 | 0.96× (w=4) | 1.07× (w=4), 61 tok/s | 1.14× (w=3), 65 tok/s |
| 0.7 | 1.14× (w=5) | 1.26× (w=5), 72 tok/s | 1.32× (w=5), 76 tok/s |
| 0.8 | 1.43× (w=8) | 1.56× (w=7), 89 tok/s | 1.64× (w=7), 94 tok/s |
| 0.9 | 1.96× (w=8) | 2.13× (w=8), 122 tok/s | 2.22× (w=8), 127 tok/s |

`N(8)` at `α` = 0.6 / 0.7 / 0.8 / 0.9 is 2.46 / 3.14 / 4.16 / 5.70. The one public anchor is SGLang's Inkling-2-**Small** DSPARK e2e test, which asserts an average accept length **> 3.0** tokens per step ("set below the measured accept length", `test/registered/e2e/models/test_inkling2_small_gb300.py:70-72`). With `w = 8` that is `α > 0.68`. **Expected range for nomnom: 1.1–1.6×, so about 65–95 tok/s, with ~1.3× (≈75 tok/s) the central estimate.** The expert union is the limiter. The speedup only clears 1.5× when `α ≳ 0.8`. Reducing verify-pass expert traffic (expert-grouped GEMMs that stream each distinct expert once, which the table already assumes) and making the draft cheap matter more than drafting more tokens.

**Projection from the measured acceptance (section 9).** Assumptions:

- `T_dec` = **15.8 ms**: the former 4-bit model with the MXFP8 `unembed` decodes at 63.45 tok/s (`bench/perf-ledger.md`, 2026-11-23, attention and the NVFP4 option together). Its 3,062 MB per token then stream at an effective 194 GB/s.
- `T_verify(w)` = `T_dec` × verify bytes / 3,062 MB, from the generated-token row of 7.3: 15.8 / 20.7 / 24.7 / 27.9 / 30.8 / 33.4 / 35.7 / 37.7 ms for `w` = 1..8. This assumes a batched verify pass that streams each distinct expert once at decode bandwidth.
- `T_draft` from 7.2 at 194 GB/s: 9.1 ms (BF16 fold), 5.4 ms (top-K bias), 3.6 ms (NVFP4 backbone + top-K bias), and 0 as an upper bound. The top-K and NVFP4 variants are assumed to keep the BF16 drafter's acceptance. That was not measured.
- `N(w)`: the measured trajectory tokens per step, not the i.i.d. formula. Best `w` per cell.

| Trajectory | `N(8)` | BF16 fold | top-K bias | NVFP4 + top-K | free draft |
|---|---|---|---|---|---|
| chat | 1.92 | 0.81× (w=3) | 0.91× (w=3) | 0.97× (w=2), 61 tok/s | 1.14× (w=2) |
| code | 2.64 | 1.04× (w=4) | 1.16× (w=4) | 1.22× (w=4), 77 tok/s | 1.38× (w=4) |
| reason | 3.54 | 1.22× (w=6) | 1.34× (w=6) | 1.40× (w=6), 89 tok/s | 1.57× (w=4) |
| explain | 1.96 | 0.81× (w=3) | 0.91× (w=3) | 0.98× (w=2), 62 tok/s | 1.15× (w=2) |
| chat, effort none | 1.93 | 0.81× (w=3) | 0.91× (w=2) | 0.98× (w=2), 62 tok/s | 1.15× (w=2) |
| code, effort none | 3.57 | 1.24× (w=7) | 1.35× (w=7) | 1.42× (w=5), 90 tok/s | 1.60× (w=4) |
| reason, effort none | 3.73 | 1.31× (w=6) | 1.44× (w=6) | 1.51× (w=6), 95 tok/s | 1.67× (w=6) |
| explain, effort none | 2.29 | 0.90× (w=3) | 1.01× (w=3) | 1.07× (w=3), 68 tok/s | 1.23× (w=3) |
| **pooled** | **2.52** | **0.96× (w=4)** | **1.06× (w=4)** | **1.13× (w=3), 72 tok/s** | **1.30× (w=3)** |

**Measured outcome: about 1.1× (≈72 tok/s) pooled with the cheapest drafter, at the bottom of the 1.1–1.6× expected above.** Code and step-by-step arithmetic reach 1.2–1.5× (77–95 tok/s). Chat and explanatory prose gain nothing (0.97–1.07× at best) with any drafter variant, because their acceptance (`α` ≈ 0.5–0.6) cannot pay for a verify pass that costs 1.3× a decode step already at `w = 2`. Even a free drafter stays at 1.3× pooled. The verify pass's expert traffic is the limit, as predicted.

## 8. Risks and open questions

- **R1. Bit-identical verify (the hardest one).** Exactness requires every verify row to reproduce the single-token decode path bit for bit: the same GEMM reduction order and split-K, BF16 roundings (`docs/inkling2.md` §6), router fp32 top-k ties, ascending-id expert summation per token, attention softmax and sink, and conv taps. nomnom's batched prefill kernels (`docs/architecture.md`) are a different code path from the decode GEMVs, and near-tie argmaxes will flip. Two fixes: make the batched kernels row-deterministic and equal to decode, **or** define greedy output as what the batched kernel produces and decode through that same kernel even at `w = 1`. Test: generate N tokens with and without speculation and require identical token streams across many prompts.
- **R2. Local-ring overwrite on rejection.** Multi-row steps stage their new rows and commit after attention, and rollback restores the ring rows a rejected run overwrote (`docs/multirow.md` §5, §9); an MTP verify window can use the same machinery.
- **R3. Conv-state rollback** for 48 visits × 4 slots. Pick the history from the window's per-row inputs.
- **R4. Feature taps.** `F5`, `F23` and `F41` are `h` **entering** visits 5, 23 and 41: the partial block sums, unnormalized, BF16 (`PRM:384-386`). It is easy to take a visit *output* by mistake (off by one) or to normalize. Visits 23 and 41 lie in loop passes 2 and 3, so the tap index must use execution-order visit numbering, not the layer id.
- **R5. Block-anchored local window.** Local drafter layers see context `[p−1024, p)` for **all** block rows (`FA:1884-1924`), not a per-query window. Getting this wrong only lowers acceptance, but it is silent.
- **R6. Drafter not validated.** There is no runnable reference (SGLang needs CUDA, transformers has no drafter). Section 9.4 varies each detail (RoPE style, the anchor-row normalization, the row shift, causality, the Markov latent): the specified version accepts the most, but that does not prove it equals SGLang's. A wrong detail (RoPE style, the anchor-row embedding normalization, tap order, fold) would show up as low acceptance, never as wrong output.
- **Q1.** Do the `rms` outputs inside the drafter round to BF16 before the GEMMs? SGLang does this. It only affects acceptance.
- **Q2.** Is `F48` the BF16 `y` or the pre-rounding fp32 value? SGLang casts `self.norm(...)` (output dtype BF16) to BF16 (`PRM:362-364`).
- **Q3.** The anchor row uses the target's **normed** embedding, `embed_norm(embed(a))` (`IW:57-58` → `PRM` `get_input_embeddings`). The blog does not say.
- **Q4.** `markov_w1` and the fold have 201024 rows (padded vocab). Only ids < 200058 are ever produced, because sampling masks `≥ 200058` (`MTP:135`, `MS:76`).
- **Q5.** Expert sharing on generated tokens: measured, 27.78 distinct experts per visit at `w = 8` against 26.96 on prompt tokens (section 7.3).

## 9. Measuring acceptance

**Status: measured** on 8 greedy trajectories of the former 4-bit engine, 3,363 anchors. Pooled: **0.67 conditional acceptance per draft, 1.95 accepted drafts per anchor, 2.52 tokens per verify step at `w = 8`**. Acceptance depends strongly on the content: code and step-by-step arithmetic reach `α` ≈ 0.75–0.84, chat and explanatory prose only 0.5–0.6.

The first attempt used `tools/ref/inkling_ref.py` with a capture subclass (`tools/ref/mtp_capture.py`). It ran at 20–220 s/token on the CPU, too slow for trajectories of hundreds of tokens, so the features now come from the engine.

### 9.1 Capture

`make mtp-dump` builds `build/mtp_dump` (`bench/mtp/dump.m`), which is not part of the library or the CLI:

```bash
build/mtp_dump ~/models/inkling-2-mini out/code --gen 512 --chat "Write a Python function that ..."
```

It renders the prompt as a user turn, then runs every token, prompt included, through the decode graph with the per-visit trace on (`nn_exec_ctx_trace`) and greedy-generates up to `--gen` tokens or EOS. Per position it records `h` after visits 4, 22 and 40 (`nn_exec_trace_h`, the inputs of visits 5, 23 and 41) and the final normed state `y` of T7 (`nn_exec_trace_y`, the arena row the unembedding reads), plus each visit's expert ids. It writes `out_feats.npy` (f16 `[N, 4, 2304]`), `out_rids.npy` (int32 `[N, 48, 8]`) and `out_meta.json` (`prompt_len`, `seq`), the format `tools/ref/mtp_drafter.py` reads. With the trace on, decode runs at 17.3 ms/token. Without it the graph is unchanged.

The capture was checked two ways (R4):

- **Tap indices, tiny model.** `build/mtp_dump` on the tiny checkpoint against `mtp_capture.py`'s reference with `exact_dequant` on the same checkpoint, 16 positions (10 teacher-forced, 6 greedy). At every position, each engine tap is closest to reference visit output 4, 22 and 40 respectively: relative L2 error at most 0.10 (the tiny model's usual chaos, `docs/testing.md` §2.5), against at least 0.33 for the neighbouring visits. The reference's argmax of `unembed(y_engine)` equals the engine's greedy token at all 7 generated positions.
- **Real model.** The former 4-bit engine against the BF16 reference (`mtp_capture.py` on the HF checkpoint), 20 teacher-forced positions of two chat prompts. Cosine similarity is 0.995–0.9999 for F5, F23 and F41 (relative error 0.02–0.20), and 0.97–0.99 for F48 (relative error 0.11–0.24). Across taps the cosine is at most 0.42. The error grows with depth, as quantization error does, and F48 is the most affected.

### 9.2 Trajectories

One user turn each, rendered with the chat template. Default effort (`high`, which thinks first) generated up to 512 tokens. Effort `none` generated up to 384 tokens, mostly the answer after a short thinking part. "chat" and "chat, effort none" stopped at EOS.

| Trajectory | Prompt | Prompt tokens | Generated |
|---|---|---|---|
| chat | making friends as an adult after moving to a new city | 46 | 423 |
| code | Python: total spent per category from a CSV of transactions, type hints, malformed rows, usage example | 71 | 512 |
| reason | two trains, timetable arithmetic, "solve it step by step" | 101 | 512 |
| explain | how mRNA vaccines train the immune system, B and T cells, boosters | 51 | 512 |
| … effort none | the same four | 44 / 69 / 99 / 49 | 308 / 384 / 384 / 384 |

### 9.3 Acceptance

`.venv/bin/python tools/ref/mtp_drafter.py out/chat out/code …` teacher-forces the BF16 drafter (section 5, unquantized, the BF16 `unembed`) at every anchor of the generated part that has 7 checkable successors, and walks each trajectory as the engine would (start at `p = T`, jump by `acc + 1`) for every window `w`. It takes about 20 s per trajectory on the CPU.

| Trajectory | Anchors | Mean accepted | `α_0` | `N(w)` for w = 2 / 4 / 8 |
|---|---|---|---|---|
| chat | 416 | 0.93 | 0.51 | 1.50 / 1.83 / 1.92 |
| code | 505 | 2.01 | 0.73 | 1.72 / 2.44 / 2.64 |
| reason | 505 | 2.91 | 0.80 | 1.78 / 2.77 / 3.54 |
| explain | 505 | 1.18 | 0.55 | 1.51 / 1.85 / 1.96 |
| chat, effort none | 301 | 0.94 | 0.51 | 1.51 / 1.84 / 1.93 |
| code, effort none | 377 | 2.94 | 0.79 | 1.80 / 2.83 / 3.57 |
| reason, effort none | 377 | 3.29 | 0.84 | 1.82 / 2.95 / 3.73 |
| explain, effort none | 377 | 1.26 | 0.60 | 1.58 / 2.09 / 2.29 |
| **pooled** | **3,363** | **1.95** | **0.67** | **1.65 / 2.25 / 2.52** |

Pooled histogram of accepted drafts per anchor (0..7): 1104, 777, 478, 314, 192, 132, 95, 271, i.e. 32.8%, 23.1%, 14.2%, 9.3%, 5.7%, 3.9%, 2.8%, 8.1%.

Pooled conditional acceptance `α_j` = P(draft `j` accepted | drafts `0..j−1` accepted), j = 0..6: 0.672, 0.656, 0.677, 0.687, 0.722, 0.735, 0.740. It rises slightly with depth: a run of accepted drafts tends to be in predictable text.

Pooled `N(w)`, w = 1..8: 1.000, 1.645, 2.021, 2.249, 2.366, 2.446, 2.494, 2.519. That is below the i.i.d. value at `α` = 0.67 (`N(8)` = 2.92): rejections cluster in hard text, and the trajectory spends more steps there.

Effort `none` accepts as much or more for every prompt. The gap is small for chat, explain and reason (+0.01 to +0.38 accepted drafts) and large for code (2.01 to 2.94): the default-effort code trajectory spends most of its 512 tokens planning in prose, the effort-`none` one writes the code.

### 9.4 Checks on the drafter

**Ablations (R6).** A trained drafter should do best with the right implementation, so each detail of sections 4-5 was varied on "explain, effort none" (200 anchors). The spec's version wins or ties every time:

| Variant | Mean accepted | `α_0` |
|---|---|---|
| as specified | **1.23** | **0.60** |
| causal attention inside the block | 1.18 | 0.60 |
| F48 tap zeroed | 1.06 | 0.56 |
| anchor row without `embed_norm` | 0.98 | 0.53 |
| state-updated latent (`lat = tanh(state')`) | 0.74 | 0.52 |
| no Markov correction (base logits only) | 0.68 | 0.52 |
| GPT-J (interleaved) RoPE | 0.51 | 0.34 |
| no RoPE | 0.18 | 0.16 |
| no context K/V | 0.11 | 0.10 |
| base logits from rows 0..6 instead of 1..7 | 0.05 | 0.04 |

The large drops from removing RoPE, the context or the row shift show that the drafter reads the context features as specified. The Markov head nearly doubles the accepted length. This does not prove the reimplementation equals SGLang's, but no single detail tried improves it.

**Feature noise.** Gaussian noise added to every tap at 1× and 2× the 4-bit-vs-BF16 relative error measured in 9.1 (0.05, 0.06, 0.11 and 0.21 for F5..F48) left acceptance unchanged (1.235 and 1.24, against 1.225). So the 4-bit features probably cost little acceptance. A BF16 trajectory was not measured: the reference ran at 20 s/token, over an hour for one 200-token trajectory.

### 9.5 Not measured

- Acceptance with a BF16 main model, and with the cheaper drafter variants of 7.2 (NVFP4 backbone, top-K Markov bias). The projection in 7.4 assumes they keep the BF16 drafter's acceptance.
- Acceptance on contexts beyond 600 positions, where the local drafter layers' 1024 window starts to cut.
- Sampling (temperature > 0). Everything here is greedy.
