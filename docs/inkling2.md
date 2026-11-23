# Inkling-2-Mini text forward pass: implementation spec

This is the contract the nomnom C/Metal engine implements for the Inkling-2-Mini text model (prefill and incremental decode). Vision, audio and the MTP drafter are out of scope.

## 0. Sources and verification status

| Short name | Path |
|---|---|
| `M:` | `.venv/lib/python3.13/site-packages/transformers/models/inkling2_loop/modeling_inkling2_loop.py` (transformers 5.24.0) |
| `CFG:` | `.../models/inkling2_loop/configuration_inkling2_loop.py` |
| `CM:` | `.../transformers/conversion_mapping.py` (checkpoint name to module name mapping) |
| `CML:` | `.../transformers/core_model_loading.py` (expert dequantization, interleave, query merge) |
| `CU:` | `.../transformers/cache_utils.py` |
| `MU:` | `.../transformers/masking_utils.py` |
| checkpoint | `~/models/inkling-2-mini/{config.json, hf_quant_config.json, model.safetensors.index.json, tokenizer*.json, chat_template.jinja, tiktoken/tokenizer.model}` |

Every formula below cites `M:line`. Unless a citation says otherwise, it points into `modeling_inkling2_loop.py`.

**Weights file.** `model-00001-of-00001.safetensors` is not downloaded. Only a 138,710-byte partial copy exists in `.cache/huggingface/download/`, and the header needs 148,408 bytes. I parsed the 1,167 complete header entries out of the partial header. In the tensor tables, `H` means the dtype and shape came from that header. `D` means they were derived from code plus arithmetic: the summed sizes of all derived tensors equal `metadata.total_size = 19,525,870,752` from the index exactly, as section 5.3 shows.

**Executable check.** I wrote an independent, token-by-token implementation of this spec, `appendix A`. It reads tensors by their original checkpoint names (`model.llm.*`). I ran it against the HF reference on a tiny random model: 24 layers, same layer pattern and loop schedule, `D=64`, window 8, `rel_extent` 8, `log_scaling_n_floor` 4, 21 tokens. That covers the sliding window, the relative-bias cutoff and log scaling. I saved the tiny checkpoint with HF's own reverse conversion, so its names, the row interleaving of `w13` and the split message queries all use the original layout.

- Spec implementation vs HF full forward, fp32: max |Δlogit| = 5.8e-5. For comparison, HF's own prefill vs token-by-token decode differs by 6.9e-5, so the two agree to fp32 noise.
- Mutation tests: reversing the static conv tap order, reversing the dynamic conv lag order, changing which previous-pass blocks feed the messages, or widening the sliding window by one each push the error to 4–5 logits. The test catches all of these mistakes.
- I also built a synthetic NVFP4 + MXFP8 checkpoint and loaded it through HF. The loader reproduces the dequantization formula in section 5 exactly (fp32 load), including the nibble order and the gate/up interleave.

## 1. Configuration

### 1.1 Values that matter (`config.json` → `text_config`, defaults in `CFG:99-142`)

| Symbol | Key | Value |
|---|---|---|
| `D` | hidden_size | 2304 |
| `L` | num_hidden_layers | 24 |
| `H` | num_attention_heads (= swa_num_attention_heads) | 24 |
| `G` | num_key_value_heads (= swa_num_key_value_heads) | 8 (GQA, 3 query heads per KV head) |
| `d` | head_dim (= swa_head_dim) | 128 |
| `Dq` | H·d | 3072 |
| `Dkv` | G·d | 1024 |
| `R` | d_rel | 16 |
| `X` | rel_extent | 1024 |
| `W` | sliding_window_size | 1024 |
| `n0` | log_scaling_n_floor | 8192 |
| `α` | log_scaling_alpha | 0.1 |
| `ε` | rms_norm_eps | 1e-6 |
| `θqk` | qk_l2_clip_threshold | 22.627416997969522 (= 16·√2 = √512) |
| `θrel` | rel_l2_clip_threshold | 8.0 |
| `Kc` | sconv_kernel_size → conv_kernel_size | 4 |
| `Bsz` | n_layers_per_attn_res_block | 6 |
| | attn_res_normalize_values | true (the values are the RMS-normalized sources; hard-coded in `M:839-851`, the flag is not read) |
| `NE` | n_routed_experts | 128 |
| `k` | num_experts_per_tok | 8 |
| | n_shared_experts | 0 |
| `I` | intermediate_size → moe_intermediate_size | 1152 |
| `cg` | mlp_gate_softcap | 4.0 |
| `cu` | mlp_up_softcap | 25.0 |
| `ρs` | route_scale | 8.0 |
| | scoring_func | `sigmoid` (default, `CFG:136`) |
| | use_gate_bias | true (the bias only takes part in selection, see 3.6) |
| `V` | vocab_size | 201024 (embedding and unembedding rows in the checkpoint) |
| `Vu` | unpadded_vocab_size | 200058 (logit count) |
| `cf` | final_logit_softcapping | 30.0 |
| | loop_config | core_start 6, core_end 18, num_passes 3, gate_rank 64, is_varloop false |
| | eos_token_id | 200006 |
| | rope | none: the text model has no RoPE (`rope_theta` exists only in `mtp_config`) |

`config.json.text_config.local_layer_ids` is **not read**. Layer types come from `CFG:150-153`: `"hybrid"` (global, full attention) when `(l+1) % 6 == 0`, otherwise `"hybrid_sliding"` (local, window 1024). That gives global layers **5, 11, 17, 23** and local layers everywhere else, which happens to match `local_layer_ids`.

### 1.2 Layer classes and visits

Layers 6..17 are the core loop, `CFG:139-142` and `M:1296`. Layer classes are assigned at `M:1287-1298`:

| Layer | Type | Loop | Class |
|---|---|---|---|
| 0–4, 18–22 | local | no | `SlidingDecoderLayer` |
| 5, 23 | global | no | `FullDecoderLayer` |
| 6–10, 12–16 | local | yes | `SlidingLoopDecoderLayer` |
| 11, 17 | global | yes | `FullLoopDecoderLayer` |

Block boundaries are layers 0, 6, 12, 18 (`l % 6 == 0`, `M:861`). Each token makes **48 layer visits** (`CFG:172-176`): layers 0–5, then layers 6–17 three times, then layers 18–23. Every visit has its own KV cache and conv states. The weights are shared across passes, the caches are not (`M:1354-1357`, `M:1404-1405`).

Visit numbering in execution order, which this spec uses, next to the HF cache index (`cache_offset = 24 + (p-2)·12 - 6`, `M:1405`):

| Visit `v` | Layer | Pass | HF cache index |
|---|---|---|---|
| 0–5 | 0–5 | – | 0–5 |
| 6–17 | 6–17 | 1 | 6–17 |
| 18–29 | 6–17 | 2 | 24–35 |
| 30–41 | 6–17 | 3 | 36–47 |
| 42–47 | 18–23 | – | 18–23 |

Global visits: 5, 11, 17, 23, 29, 35, 41, 47 (**8**). The other **40** visits are local. Expert format per visit: layers 0–19 are NVFP4 (44 visits), layers 20–23 are MXFP8 (4 visits).

## 2. Tensors in the text model

The checkpoint names are the originals. The "HF name" column gives the module path inside `M:`, from the renames in `CM:353-416` and `CM:2654-2708`. `H` = read from the partial header, `D` = derived (section 0).

### 2.1 Global tensors (prefix `model.llm.`)

| Name | dtype | Shape | Src | HF name / role |
|---|---|---|---|---|
| `embed.weight` | BF16 | [201024, 2304] | H | `embed_tokens.weight`. All rows kept; rows ≥ 200058 are never indexed by text |
| `embed_norm.weight` | BF16 | [2304] | H | `embed_tokens.embed_norm.weight` (`M:1240-1246`) |
| `norm.weight` | BF16 | [2304] | H | final RMSNorm, `M:1284` |
| `unembed.weight` | BF16 | [201024, 2304] | H | `lm_head.weight`. **Only rows 0..200057 are used**; the loader slices them (`CML:856-877`, `CM:356-359`) |
| `attn_res.attn_queries.{N}`, N=0..22 | F32 | [2304], or **[3, 2304] for N ∈ {4,10,16,22}** | H | `layers.{N+1}.attention_input.query`. **Index offset +1** (`CM:407-411`): layer 0 has no attention-input query |
| `attn_res.mlp_queries.{N}`, N=0..23 | F32 | [2304] | H | `layers.{N}.mlp_input.query` (`CM:412-414`) |
| `attn_res.output_query` | F32 | [2304] | H | `final_input.query` (`CM:415`) |
| `middle_cycle_cross_pass_queries` | F32 | [24, 2304] | H | rows `2j, 2j+1` = (query-message, mlp-message) queries of loop layer `j` = l−6 (`CML:823-849`) |
| `middle_cycle_cross_pass_kv_queries` | F32 | [24, 2304] | H | rows `2j, 2j+1` = (key-message, value-message) queries of loop layer `j` |

HF merges the two message-query tensors into `message_input.query[j] = [q_j, k_j, v_j, mlp_j]` (`CML:848-849`). In checkpoint terms: `Qmsg[j] = [cpq[2j], cpkv[2j], cpkv[2j+1], cpq[2j+1]]`.

### 2.2 Per-layer attention (prefix `model.llm.layers.{l}.`)

| Name | dtype | Shape | Layers | Src | Meaning |
|---|---|---|---|---|---|
| `attn.wq_du.weight` | BF16 | [3072, 2304] | all 24 | H | Q projection (`q_proj.linear`) |
| `attn.wk_dv.weight` | BF16 | [1024, 2304] | all | H | K projection (`k_proj.linear`) |
| `attn.wv_dv.weight` | BF16 | [1024, 2304] | all | H | V projection (`v_proj.linear`) |
| `attn.wo_ud.weight` | BF16 | [2304, 3072] | all | H | output projection (`o_proj.linear`) |
| `attn.gate_attn.weight` | BF16 | [3072, 2304] | all | H | output gate (`o_proj.gate_proj`) |
| `attn.wr_du.weight` | BF16 | [384, 2304] | all | H | relative states, 24 heads × 16 (`relative_position_bias.linear`) |
| `attn.rel_logits_proj.proj` | BF16 | [16, 1024] | all | H | bias-vs-distance bank (`relative_position_bias.proj`) |
| `attn.rel_l2_clip.scale` | BF16 | [24, 16] | all | H | per-head, per-dim scale before the rel clip |
| `attn.q_l2_clip.scale` | BF16 | [24, 128] | all | H | per-head, per-dim scale before the q clip |
| `attn.attn_sink_proj.weight` | BF16 | [24, 2304] | all | H | per-token sink logit per head (`sink_proj`) |
| `attn.k_sconv.weight` | BF16 | [1024, 1, 4] | local (20) | H | depthwise conv on K (`k_proj.sconv.conv1d.weight`) |
| `attn.v_sconv.weight` | BF16 | [1024, 1, 4] | local | H | depthwise conv on V |
| `attn.k_sconv.static_w` | BF16 | [4, 1024] | global (5,11,17,23) | H | static taps, **lag-indexed** (`k_proj.sconv.static_weight`) |
| `attn.k_sconv.weight_proj` | BF16 | [32, 2304] | global | H | dynamic taps, 8 heads × 4 lags (`k_proj.sconv.weight_proj.weight`) |
| `attn.v_sconv.static_w` | BF16 | [4, 1024] | global | H | as for K |
| `attn.v_sconv.weight_proj` | BF16 | [32, 2304] | global | H | as for K |
| `attn_norm.weight` | BF16 | [2304] | local | H | `input_layernorm` (shared by the q, k and v inputs) |
| `q_input_norm.weight`, `k_input_norm.weight`, `v_input_norm.weight` | BF16 | [2304] | global | H | `{q,k,v}_input_layernorm` |
| `attn_sconv.weight` | BF16 | [2304, 1, 4] | all | H | `post_attention_convolution.conv1d.weight` |

Naming: `_du` means d_model→up (heads), `_dv` means d_model→kv, `_ud` means up→d_model. The conversion map renames them as listed (`CM:383-396`).

### 2.3 Per-layer MLP block (prefix `model.llm.layers.{l}.`)

| Name | dtype | Shape | Layers | Src | Meaning |
|---|---|---|---|---|---|
| `mlp_norm.weight` | BF16 | [2304] | all | H | `post_attention_layernorm` |
| `mlp_sconv.weight` | BF16 | [2304, 1, 4] | all | H | `post_mlp_convolution.conv1d.weight` |
| `mlp.gate.weight` | BF16 | [128, 2304] | all | H | router (upcast to fp32 at load, `M:1192-1204`) |
| `mlp.gate.bias` | F32 | [128] | all | H | selection bias (`e_score_correction_bias`, `CM:377`) |
| `mlp.experts.w13_weight` | U8 | [128, 2304, 1152] | 0–19 | D | NVFP4 codes, gate/up **row-interleaved**, 2 codes/byte |
| `mlp.experts.w13_weight_scale` | F8_E4M3 | [128, 2304, 144] | 0–19 | H | one scale per 16 input columns |
| `mlp.experts.w13_weight_amax` | F32 | [128] | 0–19 | H | per-expert amax |
| `mlp.experts.w13_weight_outer_scale_denominator` | F32 | [1] | 0–19 | H | per-tensor denominator |
| `mlp.experts.w2_weight` | U8 | [128, 2304, 576] | 0–19 | D | NVFP4 codes |
| `mlp.experts.w2_weight_scale` | F8_E4M3 | [128, 2304, 72] | 0–19 | H | |
| `mlp.experts.w2_weight_amax` | F32 | [128] | 0–19 | H | |
| `mlp.experts.w2_weight_outer_scale_denominator` | F32 | [1] | 0–19 | H | |
| `mlp.experts.w13_weight` | F8_E4M3 | [128, 2304, 2304] | 20–23 | D | MXFP8 values, gate/up row-interleaved |
| `mlp.experts.w13_weight_scale` | U8 (ue8m0) | [128, 2304, 72] | 20–23 | D | one exponent per 32 input columns |
| `mlp.experts.w2_weight` | F8_E4M3 | [128, 2304, 1152] | 20–23 | D | |
| `mlp.experts.w2_weight_scale` | U8 (ue8m0) | [128, 2304, 36] | 20–23 | D | |

There are no `amax` or `outer_scale_denominator` tensors for layers 20–23. Their presence is what tells the reference which format a layer uses (`CML:798-811`).

### 2.4 Loop controllers (prefix `model.llm.layers.{l}.`, l = 6..17 only)

| Name | dtype | Shape | HF name |
|---|---|---|---|
| `controllers.{c}.down_weight` | BF16 | [64, 4608] | `{g}_message_gate.down_proj.weight` |
| `controllers.{c}.forget_weight` | BF16 | [2304, 64] | `{g}_message_gate.forget_gate_proj.weight` (upcast to fp32) |
| `controllers.{c}.gain_weight` | BF16 | [2304, 64] | `{g}_message_gate.message_gate_proj.weight` (upcast to fp32) |

Here `c ∈ {attn, k, v, mlp}` maps to `g ∈ {q, k, v, mlp}` (`CM:2685-2697`). **`controllers.attn` is the query gate.**

### 2.5 Counts and tensors to skip

- Text tensors: 822 (`model.llm.*`) = 54 global + 18 × 20 local + 22 × 4 global-layer + 176 expert + 144 controller.
- Skip all 422 `model.visual.*` tensors.
- The MTP drafter tensors (`hf_quant_config.json → mtp`: `fuse_weight`, `layers.{0..2}.*`, `markov_head.*`, `mask_embed`, `norm.weight`) are **not in this safetensors index**. Nothing to skip, but for later: `mtp_config.target_layer_ids = [5, 23, 41, 48]` indexes visit outputs.
- Unembedding rows 200058..201023 must not reach the softmax: slice them off or mask them to −∞. If the padded rows are zero they would score logit 0, not −∞.

## 3. Forward pass

### 3.0 Primitives

All of these are computed in fp32. Section 4 covers the rounding points.

- **P1** `rms(x) = x / sqrt(mean(x²) + 1e-6)`, over the last dim. `M:67-76` (`UnweightedRMSNorm`). The attn-res norms use the class default eps 1e-6 (`M:153`, `M:833`). The value norm and the message-gate norm use `config.rms_norm_eps`, also 1e-6 (`M:84`, `M:512`).
- **P2** `rmsw(x, γ) = γ ⊙ rms(x)`. The product is taken in fp32, then cast to the input dtype. `M:740-745`.
- **P3** `clip(x, θ) = x · min(1, θ / (‖x‖₂ + 1e-6))`, per head vector. `M:183-187`.
- **P4** `softcap(x, c) = c · tanh(x / c)`. `M:756-757`.
- **P5** `τ(p) = 1 + 0.1 · ln(max((p + 1) / 8192, 1))`, where `p` is the 0-based position of the **query** token. `M:215-220`. τ = 1 for p ≤ 8191, τ(32767) = 1.1386, τ(2²⁰−1) = 1.4852.
- **P6 AttnRes** `AttnRes(S, Q)`: `S = [s_0..s_{n-1}]` are D-vectors, `Q` is `nq` query vectors.
  `ŝ_i = rms(s_i)`; `α_{j,i} = softmax_i(Q_j · ŝ_i / √D)`; `out_j = Σ_i α_{j,i} ŝ_i`.
  Keys and values are both the normalized sources (`attn_res_normalize_values`). There is no learned key or value projection, no sink and no mask. The softmax runs over the `n` sources, not over time: AttnRes is per token. `M:838-853` with `M:123-139` (eager attention where "heads" = token positions and "keys" = sources).
- **P7 static short conv** `SConv(x_t; w ∈ [C,1,4]) = (Σ_{j=0..3} w[c,0,j] · x_{t−3+j} + x_t) / √5`, depthwise, causal, with `x_{<0} = 0`. **Tap `j = 3` multiplies the current token** (PyTorch conv1d cross-correlation with left padding 3). `M:305-325`, `M:285-302`, residual and scale at `M:392`.
- **P8 dynamic short conv** (global-layer K and V): inputs are the raw projection `x_t ∈ R^1024`, the conditioning input `u_t ∈ R^2304` (the normed k-input or v-input of the same token), `S = static_w ∈ [4, 1024]` and `P = weight_proj ∈ [32, 2304]`.
  `δ_t = P u_t`, reshaped to `[8 heads, 4 lags]`, so `δ_t[h, λ] = (P u_t)[4h + λ]`;
  `w_t[λ, c] = S[λ, c] + δ_t[c div 128, λ]`;
  `y_t = (Σ_{λ=0..3} w_t[λ, c] · x_{t−λ, c} + x_t) / 3`, where `/3 = /√(2·4+1)`.
  **Here `λ = 0` is the current token**, the opposite orientation from P7. The dynamic taps come from the current token only. `M:428-455` (weights `M:430-432`, windows `M:444-447`, output `M:453-454`).
- **P9 MessageGate** `MG(x, m; Down, F, Gn)`: `z = Down · [rms(x); rms(m)] ∈ R^64` (Down is [64, 4608]); `out = (1 − tanh(F z)) ⊙ x + tanh(Gn z) ⊙ m`. `M:89-96`.

### 3.1 Per-token schedule (decode of one token at position t)

Two pieces of per-token state flow through the stack. `h ∈ R^D` is the running sum inside the current block (the "partial block"). `B` is the ordered list of completed block vectors. Both are bf16 between layers. Neither persists across tokens.

```
T1  h ← rmsw(embed[tok], embed_norm)            ; B ← []                     M:1321-1322, M:1245-1246, M:1359-1360
T2  for l in 0..5:   (h, B) ← Layer(l, v=l, h, B)                            M:1362-1376
T3  (h_pre, B_pre) ← (h, B)                     ; B_pre = [e] (one block)     M:1378-1379
T4  for l in 6..17:  (h, B) ← Layer(l, v=l, h, B)        # pass 1, no messages  M:1381-1395
                     # afterwards B = [e, P1, P2^(1)], h = P3^(1)
T5  for p in 2..3:                                                           M:1397-1424
      S_prev ← B[2:] ++ [h]        # = [P2^(p-1), P3^(p-1)]                   M:1400-1401
      (h, B) ← (h_pre, B_pre)                                                M:1402
      for j in 0..11, l = 6 + j:
        (m_q, m_k, m_v, m_mlp) ← AttnRes(S_prev, Qmsg[j])   # 4 queries, 2 sources   M:1407, M:158-173
        (h, B) ← Layer(l, v = 18 + 12(p-2) + j, h, B, msgs = (m_q, m_k, m_v, m_mlp))
                     # afterwards B = [e, P1, P2^(p)], h = P3^(p)
T6  for l in 18..23: (h, B) ← Layer(l, v = 24 + l, h, B)                     M:1426-1440
                     # afterwards B = [e, P1, P2^(3), P3^(3)], h = P4
T7  y ← rmsw(AttnRes(B ++ [h], output_query), norm)  → bf16                  M:1442-1443
T8  logits ← softcap(unembed[0:200058] · y, 30)  (fp32 out)                  M:1533-1535 / M:1814-1816
```

Block contents: `e` is the normed embedding. `P1` is the sum of the attention and MLP outputs of layers 0–5, `P2` of layers 6–11, `P3` of layers 12–17, `P4` of layers 18–23. Superscripts mark the pass. Each `Layer` call appends its *input* `h` to `B` when `l % 6 == 0` (`M:1374-1375`, mirrored inside the layer at `M:902-903`). **The previous-pass message sources exclude `e` and `P1`** (`M:1400`, `+1` skips the block that pass 1 appended at layer 6).

The 48 message vectors of a pass depend only on `S_prev`. They can all be computed at the start of each pass as one `[48, D] × [D, 2]` problem.

### 3.2 `Layer(l, v, h, B, msgs=None)`

Let `g(l) = ((l+1) % 6 == 0)` (global) and `bd(l) = (l % 6 == 0)` (block boundary). Source lines: local non-loop `M:885-910`, local loop `M:957-997`, global non-loop `M:1032-1062`, global loop `M:1111-1149`.

```
L1  attention inputs (fp32):
      l == 0:          x_q = x_k = x_v = h                                   M:862, M:888
      local, l > 0:    x = AttnRes(B ++ [h], [attn_queries.{l-1}])[0]; x_q = x_k = x_v = x   M:889 / M:959
      global:          (x_q, x_k, x_v) = AttnRes(B ++ [h], attn_queries.{l-1} rows 0,1,2)    M:1037-1039 / M:1113
L2  if msgs (loop layer, pass >= 2):                                          M:964-967 / M:1115-1119
      x_q ← MG(x_q, m_q; controllers.attn), x_k ← MG(x_k, m_k; controllers.k), x_v ← MG(x_v, m_v; controllers.v)
L3  attention-input norms (result cast to bf16):                             M:892, M:962-967, M:1042-1044, M:1122-1124
      local:  u_q = rmsw(x_q, attn_norm), u_k = rmsw(x_k, attn_norm), u_v = rmsw(x_v, attn_norm)
      global: u_q = rmsw(x_q, q_input_norm), u_k = rmsw(x_k, k_input_norm), u_v = rmsw(x_v, v_input_norm)
L4  a  ← Attention_l,v(u_q, u_k, u_v, t)                     (section 3.3)
L5  a' ← SConv(a; attn_sconv.weight)  [state: visit v, slot "attn"]          M:899 / M:980 / M:1051 / M:1132
L6  if bd(l): B ← B ++ [h]; r ← a'                                           M:901-905
    else:     r ← h + a'          (fp32)
L7  x2 ← AttnRes(B ++ [r], [mlp_queries.l])[0]                               M:907 / M:990
L8  if msgs: x2 ← MG(x2, m_mlp; controllers.mlp)                             M:991-992 / M:1143-1144
L9  m  ← MoE_l(rmsw(x2, mlp_norm) → bf16)                     (section 3.4)  M:908 / M:993
L10 m' ← SConv(m; mlp_sconv.weight)  [state: visit v, slot "mlp"]            M:909 / M:994-996
L11 return h_out = bf16(r + m'), B                                           M:910 / M:997
```

Consequences:
- At a block boundary the residual stream **restarts**: `r = a'` and the old `h` is not added (L6). The embedding never enters any residual sum directly; it reaches deeper layers only as AttnRes source `e`.
- For layer 0, `B = []` in L1 and `x = h = e`. Its MLP input attends over `[e, a'_0]`.
- In pass 1 of loop layers, and in all non-loop layers, the local q, k and v inputs are identical. In passes 2 and 3 they differ, because each goes through its own gate before the shared `attn_norm`.

### 3.3 Attention (visit `v`, layer `l`, query position `t`)

`M:546-636` (local) and `M:639-727` (global). The two classes are identical except for: the log scale on q and on the relative states (`log_scaling=True` for global, `M:561` vs `M:654`, `M:570-572` vs `M:663-665`); dynamic vs static K/V conv (`M:656-660`); and the window (`M:556`, `M:649`).

```
A1  q = (wq_du · u_q) → [24,128]; q ← clip(q ⊙ q_l2_clip.scale, θqk) per head; global: q ← τ(t)·q
                                                                  M:472-475, M:198-202, M:233-236
A2  k0 = wk_dv · u_k  (R^1024)
    local:  k1 = SConv(k0; k_sconv.weight)                     [state slot "k"]   M:523-526, M:505-507
    global: k1 = DynSConv(k0; u_k, k_sconv.static_w, k_sconv.weight_proj) [slot "k"]  M:496-503
    k = clip(view(k1, [8,128]), θqk) per head  (no learned scale, no log scale)    M:509-511, M:527-528
A3  v0 = wv_dv · u_v ; v1 = SConv / DynSConv as for K with v_sconv.* and u_v [slot "v"]
    v = rms(view(v1, [8,128])) per head  (no gamma)                                M:512, M:527-528
A4  append (k, v) to the visit-v KV cache                                          M:611-612 / M:702-703
A5  relative bias:                                                                 M:260-270
    r = (wr_du · u_q) → [24,16]; r ← clip(r ⊙ rel_l2_clip.scale, θrel); global: r ← τ(t)·r
    Lrel = r · rel_logits_proj.proj       → [24, 1024]
    bias_h(t, s) = Lrel[h, t − s]  if 0 ≤ t − s < 1024, else 0
A6  sink: σ = attn_sink_proj · u_q → [24]                                          M:619 / M:710
A7  for each query head h, with kv head g = ⌊h / 3⌋:                               M:123-139
      key set:  local: s ∈ [max(0, t−1023), t] (1024 keys incl. current);  global: s ∈ [0, t]
      ℓ_s = (q_h · k_{g,s}) / √128 + bias_h(t, s)
      p = softmax([ℓ_s for s in key set] ++ [σ_h]); drop the sink entry      M:132-135
      o_h = Σ_s p_s · v_{g,s}
A8  o = concat_h(o_h) (3072, head-major); gate = sigmoid(gate_attn · u_q)
    a = wo_ud · (o ⊙ gate)                                                         M:540-543, M:634-635
```

Notes:
- The softmax scale is `1/√128` (`M:558`, `M:651`), applied after the clip. `|ℓ − bias| ≤ θqk²·τ/√128 = 45.25·τ`.
- The sink is an extra logit with value vector 0. It is not scaled, not masked and not biased. It absorbs probability mass.
- The window mask is `kv_idx > q_idx − 1024` (`MU:96-97`). The cache holds the last 1023 keys (`CU:244-247`), so local attention covers 1024 tokens including the current one.
- Local layers use `rel_extent = sliding_window_size = 1024` (`M:557`), so every key in the window gets a bias. Global layers get the bias only for distances < 1024; beyond that the bias is 0, not −∞.
- The q, sink, output-gate and relative-bias inputs all use `u_q`. K comes from `u_k`, V from `u_v`.

### 3.4 MoE (`M:814-825`, router `M:1163-1172`, experts `M:787-811`, act `M:760-771`)

Input `y ∈ R^D` (bf16) is the output of `rmsw(x2, mlp_norm)`.

```
M1  z = mlp.gate.weight · y      (fp32 weights, fp32 math)          M:1165-1167
    s = sigmoid(z)  ∈ R^128                                          M:1168
M2  S = top-8 indices of (s + mlp.gate.bias)                         M:1169
M3  w_e = 8 · s_e / (Σ_{e'∈S} s_e' + 1e-20),  e ∈ S                  M:1170-1172
    (weights use the unbiased s; the bias only affects selection)
M4  for e in S:
      gu = W13_e · y   (W13_e dequantized, [2304, 2304])            M:802
      gate_i = gu[2i], up_i = gu[2i+1]   (checkpoint row order, i = 0..1151)
      act = softcap(gate, 4) ⊙ sigmoid(gate) ⊙ softcap(up, 25)       M:768-771
      out += w_e · (W2_e · act)        (W2_e: [2304, 1152])          M:803-805
M5  return bf16(out)    (sum over experts in fp32)                    M:791, M:805-807
```

Row layout of `w13`: the checkpoint interleaves gate and up rows. HF applies `Interleave(dim=1)` (`CM:2666`, `CML:232-251`), which maps checkpoint row `2i+j` to HF row `j·1152 + i`. HF then splits with `chunk(2)` (`M:810`). An engine reading the checkpoint directly takes even rows as gate and odd rows as up. The softcapped SwiGLU is "silu with the linear factor softcapped": `silu(g) = g·σ(g)` becomes `softcap(g,4)·σ(g)`. The sigmoid sees the raw gate.

Expert outputs are weighted by the fp32 routing weight and summed in fp32, then cast to bf16. The summation order changes the result at the bf16 level: the `eager` path sums in ascending expert id, while the default `grouped_mm` (`integrations/moe.py:424-537`) sums in selection order. Against grouped_mm, decode logits differ by up to 0.07. nomnom and `tools/ref` follow `eager`: they sort the selected ids ascending before summing.

### 3.5 Final norm, unembedding, softcap

`y = rmsw(AttnRes(B ++ [P4], [output_query])[0], norm.weight)`, cast to bf16 (`M:1442-1443`). Then `logits = 30·tanh((U·y)/30)`, where `U = unembed.weight[0:200058]` (`M:1477`, `M:1533-1535`). In the reference, `U·y` is a bf16 matmul whose output is upcast to fp32 before the softcap. There is no other logit masking. `generation_config.json`: `do_sample=true, temperature=1.0`, no top-k or top-p.

### 3.6 Generalizing to prefill of T tokens

Everything except attention (A4–A7) and the four short convs is position-wise: AttnRes, messages, gates, norms, MoE, router and head. For a prefill chunk of positions `t0..t0+T−1`:

- Run the 48 visits in execution order, each over all T tokens. Pass `p` of the loop needs only pass `p−1` outputs of the *same* positions plus its own visit's KV for earlier positions. Whole-chunk pass-by-pass execution is therefore exact. Within a chunk, visit `v` must finish for every token before visit `v+1` starts, because attention is causal across tokens.
- Attention: causal plus the window, with the same per-query τ(t), bias and sink. Use `position_ids = t0 + arange(T)` (`M:1327-1330`). Positions start at 0 for the first prompt token.
- Short convs: a causal depthwise conv over the chunk, seeded with the 3 previous inputs from the cache, or zeros at sequence start (`CU:1244-1282`, `M:377-388`).
- Only the last position needs T7–T8 for generation (`logits_to_keep`).

## 4. Caches and persistent state

### 4.1 State per sequence

| State | Per visit | Shape | Lifetime |
|---|---|---|---|
| K cache | 48 visits | local: last 1023 tokens × [8,128]; global: all tokens × [8,128] | across tokens |
| V cache | 48 visits | same as K | across tokens |
| conv "k" input history | 48 | last 3 × 1024 (raw `wk_dv` outputs, pre-conv) | across tokens |
| conv "v" input history | 48 | last 3 × 1024 | across tokens |
| conv "attn" input history | 48 | last 3 × 2304 (`a`, the `wo_ud` output) | across tokens |
| conv "mlp" input history | 48 | last 3 × 2304 (`m`, the MoE output) | across tokens |
| position counter | 1 | int | across tokens |
| `h`, `B` (≤ 4 blocks), `h_pre`, `B_pre`, `S_prev`, 48 messages | – | D-vectors | **within one token only** |

The conv histories store the **inputs** to each conv, not its outputs. HF keeps 4 taps per state (`CU:1244-1282`, 4 states per visit via `CFG:138`), but only the last 3 are ever read. AttnRes and the cross-pass messages attend over depth, not time, so they carry **no cross-token state**. There is no "attn_res history" cache.

The cached K is post-clip and the cached V is post-RMS, both bf16. The conv inputs are bf16 values in the reference (fp32 tensors holding bf16-representable numbers), so bf16 storage is lossless for all cached state.

### 4.2 Memory

KV per token per visit = 2 · 8 · 128 · 2 B = **4096 B** (bf16 or f16).

| Item | Formula | Bytes |
|---|---|---|
| Global KV per context token | 8 visits × 4096 | **32,768 B/token** |
| Local KV, fixed once full | 40 × 1023 × 4096 | 167,608,320 (≈160 MiB) |
| Conv states (3 taps, bf16) | 48 × 3 × (1024+1024+2304+2304) × 2 | 1,916,928 (fp32: 3.83 MB) |
| **Total at 32k context** (32,768 tokens) | 32,768 × 32,768 + 167.6 MB + 1.9 MB | **1,243,267,072 B ≈ 1.16 GiB** (global part exactly 1 GiB) |

At context `n` the total is `32,768·n + 4,096·40·min(n,1023) + 1.9 MB`. 128k context needs ≈ 4.16 GiB. 1M context needs ≈ 32.2 GiB.

## 5. Quantized experts

### 5.1 How the reference handles them

`config.json` declares `quantization_config = {quant_method: "modelopt", quant_algo: "NVFP4"}`. That method is unknown to transformers, so it logs a warning and **skips quantization** (`quantizers/auto.py:296-302`, `338-370`). The conversion op `Inkling2LoopDequantizeExperts` (`CML:772-820`, wired at `CM:2657-2677`) then **dequantizes every expert to the model dtype (bf16) at load**. The forward pass multiplies bf16 activations by bf16 dense expert weights (`M:802-803`). **No activation quantization happens anywhere in the reference.**

`hf_quant_config.json` (`quant_method: "inkling2"`) declares `required_activation_quantization` for the two expert groups:

- NVFP4 group: `format nvfp4_e2m1, block_size 16, scale_dtype float8_e4m3fn, amax_type per_token, scale_selection_rule fouroversix_mae, rounding nearest`.
- MXFP8 group: `format mxfp8_e4m3, block_size 32, scale_dtype ue8m0, rounding nearest`.

This describes the original serving or training numerics: the inputs to `w13` and `w2` were quantized to NVFP4 or MXFP8. The `fouroversix` package that implements the 4/6 MAE scale selection is not installed, and the HF code never calls it.

**Conclusion for parity:** bf16 (or f16) activations against dequantized weights is what the reference computes. It is the parity target for this spec. Matching the original activation-quantized numerics would need a separate, unverified path. Section 8, item 4 has the details.

### 5.2 NVFP4 (layers 0–19): element reconstruction

For expert `e`, output row `r`, input column `c`, with `K = 2304` for w13 and `K = 1152` for w2:

```
byte  = W[e, r, c >> 1]                         (U8; W shape [128, rows, K/2])
code  = (c even) ? (byte & 0x0F) : (byte >> 4)  (even element in the LOW nibble)     CML:777, 802-803, 812
e2m1  = LUT[code], LUT = {0, .5, 1, 1.5, 2, 3, 4, 6, -0, -.5, -1, -1.5, -2, -3, -4, -6}  CML:783
                (bit 3 = sign, bits 0-2 = magnitude index)
bs    = fp8_e4m3fn(Scale[e, r, c >> 4])         (16 consecutive input columns per scale, along K)   CML:806, 813
f_e   = amax[e] / denominator[0]                (f32 [128] / f32 [1])                   CML:804, 814
w[e, r, c] = e2m1 · bs · f_e
```

- Blocks run along the **input (reduction) dimension**, the last axis, in 1×16 blocks. Each row has its own scales.
- `rows` = 2304 for w13 (interleaved gate/up, section 3.4) and 2304 for w2 (hidden).
- e4m3fn decoding: bias 7, subnormals when exponent bits = 0, no infinities, 0x7F/0xFF = NaN.
- Read `denominator` from the file; do not hard-code it. Standard NVFP4 uses 6·448 = 2688 here, but the value was not observable because the data bytes are not downloaded.
- Engine form: `Σ_c w·x = f_e · Σ_blocks bs · Σ_{c∈block} e2m1·x_c`. Applying `f_e` once per expert-row output keeps tiny products out of the f16 subnormal range.
- **Deliberate deviation.** HF rounds every dequantized weight `e2m1·bs·f_e` to bf16 at load (§5.1). nomnom applies the exact product instead, which costs nothing extra in the kernels. Engine parity fixtures therefore come from `tools/ref` in exact-dequant mode. The default mode stays bit-exact with HF.

### 5.3 MXFP8 (layers 20–23): element reconstruction

```
w[e, r, c] = fp8_e4m3fn(W[e, r, c]) · 2^(Scale[e, r, c >> 5] − 127)       CML:779, 808-811
```

`Scale` is a raw unsigned byte (ue8m0 stored as bytes; `quantizer_finegrained_fp8.py:142` comments that Inkling2 MXFP8 checkpoints do this). It is applied as an exponent with bias 127. Blocks are 1×32 contiguous along the input dim.

The metadata says `weight_block_shape [32, 32]`, but the stored scale shape is `[128, rows, K/32]`. I verified this from the index `total_size`: after subtracting every known or derived tensor, the remaining 127,401,984 B equals exactly 4 layers × (128·2304·72 + 128·2304·36) = 31,850,496 B per layer, the 1×32 layout. The 32×32 layout would need 995,328 B per layer. Scales may be replicated across 32-row groups; the per-element formula above holds either way.

### 5.4 Weight sizes

| Format | w13 per expert | w2 per expert | Per expert | Per layer (128) |
|---|---|---|---|---|
| NVFP4 | 2,654,208 + 331,776 scale | 1,327,104 + 165,888 | 4,478,976 B | 573.3 MB |
| MXFP8 | 5,308,416 + 165,888 | 2,654,208 + 82,944 | 8,211,456 B | 1,051.1 MB |

## 6. Numerics

dtypes in the HF reference when loaded with `dtype=bfloat16`, the documented usage. I checked the runtime parameter dtypes on the tiny model. `_keep_in_fp32_modules_strict` is at `M:1192-1204`.

| Quantity | Reference dtype | Where |
|---|---|---|
| hidden `h`, block states `B`, layer outputs | **bf16** (rounded at every layer return) | `M:910`, `M:997`, `M:1062`, `M:1149` |
| embedding output | bf16 (norm in fp32) | `M:740-745` |
| AttnRes (queries, norm, softmax, sum) | fp32, queries stored fp32 | `M:839-853` |
| message gates | fp32, except `down_proj`: input cast to bf16, bf16 matmul, then fp32 | `M:90-96` |
| attention-input RMSNorm output | bf16 (computed in fp32) | `M:892`, `M:1042` |
| q/k/v/r/gate/sink/o projections | bf16 weights, bf16 output | |
| clip and log scale | fp32 math, bf16 result (two roundings for global q and r: after the clip, after τ) | `M:233-236` |
| short convs (all four kinds) | fp32 math, fp32 weights (static); dynamic taps from a bf16 matmul then fp32; output bf16 | `M:363-393`, `M:428-455` |
| cached K, V | bf16 | `M:611-612` |
| relative-bias bank `Lrel = r·proj` | **bf16** (bf16 matmul) | `M:260-270` |
| attention logits `q·kᵀ·scale + bias` | **bf16**, rounded three times: after `q·kᵀ`, after `×1/√d`, after `+bias` | `M:126-130` |
| softmax incl. sink | fp32, probabilities cast to **bf16** before `·V` | `M:134-135` |
| attention output and gate product | o rounded to bf16 (bf16 matmul), gate fp32 sigmoid, product rounded to bf16 | `M:541-542` |
| `r = h + a'` and `r + m'` | fp32, then bf16 at layer end | `M:901-905`, `M:910` |
| router logits, sigmoid, top-k, weights | fp32 (weight upcast from bf16, bias f32) | `M:1163-1172` |
| expert GEMMs | bf16 in, bf16 out; act fp32 → bf16; routing weight multiply and sum fp32 | `M:791-807`, `M:770-771` |
| final norm output | bf16 | `M:1443` |
| logits | bf16 matmul output, then fp32 softcap | `M:1534-1535` |

Epsilons: RMSNorm and unweighted RMS 1e-6 everywhere. L2-clip denominator +1e-6. Router normalization +1e-20.

Where precision matters:
- **Router selection** is discontinuous. Keep fp32 logits and add the f32 bias before top-k. Ties or near-ties between experts are where fp16 and bf16 implementations diverge first.
- **AttnRes and message softmaxes** use fp32 queries with no clip. Compute them in fp32 and do not round the normalized sources before the dot product.
- **The attention-logit range** is bounded by the clip (about ±45·τ + bias), so fp16 logits do not overflow. f16 accumulation is still not advisable; the reference rounds logits to bf16 only after an fp32-accumulated GEMM.
- **Hidden states** stay in bf16 between layers. An engine that keeps the residual in fp32 will drift slightly from the reference. For parity, round `h` to bf16 at each layer output (L11) and when storing blocks.
- **f16 vs bf16**: the residual partial sums (`h`, `r`) and the MoE output are unnormalized. bf16 storage is the safe default. f16 risks overflow; I have not measured magnitudes on real weights.

## 7. Tokenizer and chat template

- **Model**: byte-level BPE (`tokenizer.json`: `type BPE`, `ignore_merges: true`, `byte_fallback: false`, no normalizer). 199,998 regular tokens (ids 0..199997) plus 60 added special tokens (ids 199998..200057), 200,058 in total = `unpadded_vocab_size`. The vocabulary is **not o200k**: "Hello" is id 32269.
- `tiktoken/tokenizer.model` has the same vocabulary in tiktoken format (`base64(bytes) rank` per line, 200,058 lines). I checked all 199,998 regular tokens: the rank equals the HF id with 0 mismatches. An engine can implement tiktoken-style BPE where the merge priority is the rank of the merged byte string. `ignore_merges: true` gives the same whole-piece lookup tiktoken does.
- **Pre-tokenizer**: the regex is identical to o200k's, `Split` with `Isolated` behavior, followed by ByteLevel (`use_regex: false`):
  ```
  [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
  ```
  Special tokens are matched in the raw text before pre-tokenization.
- **No BOS** is added: `bos_token_id = None`, and the template never emits `<|begin_of_text|>` (200028).
- **Special ids**: 199998 `<|unused|>`, 199999 `<|endoftext|>` (pad), 200000 `<|message_user|>`, 200001 `<|message_model|>`, 200002 `<|message_system|>`, 200003 `<|message_tool|>`, 200004 `<|content_text|>`, 200005 `<|content_image|>`, **200006 `<|content_model_end_sampling|>` (EOS, stop token)**, 200008 `<|content_thinking|>`, 200010 `<|end_message|>`, 200022 `<|content_tool_error|>`, 200024 `<|content_xml|>`, 200028 `<|begin_of_text|>`, 200049 `<|content_invoke_tool_json|>`, 200054 `<|unused_200054|>` (image placeholder), 200057 `<|content_invoke_tool_text|>`. The other ids in 200007..200056 are `<|unused_N|>`.
- **Template** (`chat_template.jinja`). It emits a system message `Thinking effort level: X` before the first non-system message. The default effort is 0.9 (`none`=0 renders "0", minimal 0.1, low 0.2, medium 0.7, high 0.9, xhigh/max 0.99). Each message is rendered as `role_token <|content_text|> text <|end_message|>`. The template **ignores `add_generation_prompt`**: it appends no assistant prefix, and the model generates `<|message_model|>` itself.

  A single user turn "Hello, world!" at default effort renders as:
  ```
  <|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hello, world!<|end_message|>
  ```
  ids: `[200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010, 200000, 200004, 32269, 11, 150770, 0, 200010]` (19 tokens).

  A finished assistant turn in history renders as `<|message_model|><|content_thinking|>…<|end_message|><|message_model|><|content_text|>…<|end_message|><|content_model_end_sampling|>`. Expect the model to generate that pattern and stop on 200006.

## 8. Per-token budget (decode, batch 1)

Weight bytes touched per decoded token. Each of the 48 visits re-reads its weights: the passes are sequential and each selects its own experts.

| Component | Per visit | Visits | Bytes/token |
|---|---|---|---|
| Attention matrices (wq, wk, wv, wo, gate_attn, wr, sink), bf16 | 26,892,288 params = 53.78 MB | 48 | 2,581.7 MB |
| Router (bf16 storage) | 0.59 MB | 48 | 28.3 MB |
| Controllers (4 gates) | 2,359,296 params = 4.72 MB | 24 (passes 2, 3) | 113.2 MB |
| Dynamic-conv `weight_proj` ×2 | 0.29 MB | 8 | 2.4 MB |
| Experts NVFP4, 8 × 4,478,976 B | 35.83 MB | 44 | 1,576.6 MB |
| Experts MXFP8, 8 × 8,211,456 B | 65.69 MB | 4 | 262.8 MB |
| Norms, conv taps, AttnRes queries, rel bank | ≈0.17 MB | 48 | 8.3 MB |
| Unembedding (200058 × 2304 bf16) | – | 1 | 921.9 MB |
| **Weights total** | | | **5,495 MB ≈ 5.50 GB** |
| KV reads at context n | global 8 × 4096·n, local 40 × 4096·min(n, 1024) | | n = 32k: 1.07 GB + 0.17 GB |

The bandwidth ceiling is `tok/s ≤ BW / (5.50 GB + KV)`. Examples: 120 GB/s → 21.8 tok/s at short context. 400 GB/s → 72.8 tok/s at short context, 59.4 tok/s at 32k. 800 GB/s → 145.6 tok/s at short context.

Dense bf16 attention weights are 47% of the bytes. The 3 loop passes triple their cost for 12 of the 24 layers.

FLOPs per token, excluding attention over the context: 4.88 G MACs = **9.76 GFLOP**. Per visit that is 26.9 M attention + 0.29 M router + 8 × 7.96 M expert MACs; the controllers add 2.36 M MACs in passes 2 and 3, and the unembedding adds 461 M. Attention over the context costs `4·24·128 = 12,288` FLOP per visit per attended key: 8 global visits × n, plus 40 local visits × min(n, 1024). Prefill costs the same per token plus the causal attention.

## 9. Ambiguities and surprises

1. **`local_layer_ids` in config.json is ignored.** Layer types come from `(l+1) % 6` (`CFG:150-153`). They agree for this checkpoint, but an engine must not read `local_layer_ids`.
2. **The declared quantization is dropped.** `quant_method: "modelopt"` is unknown to transformers, which skips quantization (`quantizers/auto.py:296-302`). The experts are dequantized at load by a "temporary" op (`CM:2655-2656`, `CML:772-820`).
3. **amax and the denominator are rounded to bf16 in the reference.** Without a quantizer, the loader casts all four source tensors to the param dtype before conversion (`CML:792` comment, `CML:1909-1927`). With `dtype=bfloat16`, `amax` (f32) and `outer_scale_denominator` (f32) are rounded to bf16 before `amax/denom`. I confirmed this with the synthetic checkpoint: bf16 load error vs the f32-amax formula is 5.4e-3, and vs the bf16-amax formula it is 3.6e-3, which is just output rounding. Under fp32 load it matches the f32 formula to 9e-8. Bit-exact HF parity needs `f_e = f32(bf16(amax)) / f32(bf16(denom))`. The intended semantics are f32.
4. **Activation quantization is declared but not performed.** `required_activation_quantization` (NVFP4 per-token, 1×16, e4m3 scales, `fouroversix_mae`; MXFP8 1×32 ue8m0) is in `hf_quant_config.json`. The reference runs bf16 activations (`M:802-803`). The exact 4/6 selection rule is not available locally.
5. **MXFP8 block shape.** The metadata says `[32, 32]`, but the scales are stored per 1×32 along K, shape `[E, rows, K/32]`. This was verified via `total_size`. Dequant: `CML:808-811`.
6. **`w13` rows are interleaved gate/up** (row 2i = gate_i, 2i+1 = up_i). HF de-interleaves on load (`CM:2666`, `CML:232-251`) and then uses `chunk(2)` (`M:810`).
7. **Opposite tap orientations.** Static conv: `weight[..., 3]` is the current token (`M:316-322`). Dynamic conv: `static_w[0]` is the current token (`M:410-411`, `M:444-446`).
8. **Different conv output scales.** Static `(conv + x)/√5` (`M:392`). Dynamic `(conv + x)/√9` (`M:454`). The comment at `M:391` notes the scale differs from Inkling 1.
9. **Conv cache holds 4 taps** (`CU:1244-1282`, `CFG:138`). Only 3 past inputs are needed.
10. **The `attn_queries` index is offset by one** (`CM:407-411`): `attn_res.attn_queries.N` belongs to layer N+1, and layer 0 has none (`M:862`).
11. **Message queries are split and reordered.** They are stored as `[q, mlp]` and `[k, v]` row pairs in two tensors (`CML:823-849`). The order inside the layer is q, k, v, mlp (`M:964`, `M:1116`).
12. **`controllers.attn` is the query gate and `gain_weight` is the message gate** (`CM:2685-2697`).
13. **Messages see only `[P2, P3]` of the previous pass**, not the embedding or `P1` (`M:1400`). The class docstring "from the block states of the previous block" (`M:146`) is imprecise.
14. **The residual restarts at block boundaries** (`M:902-905`). The embedding is never added to the residual stream.
15. **Pass 1 of the loop has no message gating.** The controllers are unused in pass 1 (`M:961-962`, `M:1115`).
16. **Local loop layers apply the same `attn_norm` weight** to three differently gated inputs in passes 2 and 3 (`M:965-967`).
17. **Sinks are per token.** The sink logit is a projection of the query input, not a learned constant (`M:619`, `M:710`). That is why HF disables SDPA and flash attention (`M:1186-1191`).
18. **Global layers have no relative bias beyond 1024 tokens.** The bias is 0, not masked, for `t − s ≥ 1024` (`M:268-270`). The log scale applies to q and r but not k, and only when the query position satisfies `t ≥ 8192` (`M:217-219`).
19. **Attention logits and probabilities are bf16 in the reference** (`M:126-135`, eager path). A more precise engine will differ at the bf16-rounding level.
20. **Hidden states are rounded to bf16 at every layer exit** (`M:910` etc.), while `r` and the AttnRes outputs are fp32 inside the layer.
21. **The router ranks with the bias but weighs without it.** `routing weights = 8·s/(Σs + 1e-20)` uses the unbiased scores (`M:1169-1172`). `topk(..., sorted=False)` means order carries no meaning.
22. **Logit padding.** `unembed` is padded to 201024 rows and HF drops the padding at load (`CML:856-877`). Keep only 200058 rows or mask the rest.
23. **The chat template ignores `add_generation_prompt`.** The model emits `<|message_model|>` itself, and the default effort line "Thinking effort level: 0.9" is always present.
24. **The tokenizer vocabulary is custom**, despite the o200k-identical regex. Do not reuse o200k ranks.
25. **AttnRes uses the class-default eps** (`Inkling2LoopUnweightedRMSNorm()` at `M:153`, `M:833`) rather than `config.rms_norm_eps`. Both are 1e-6 for this checkpoint.
26. **`get_relative_distance` borrows the first full or sliding cache layer's sizes** for every visit (`M:1249-1268`). That is valid because every visit has seen the same tokens. An engine with per-visit eviction must keep the visits in lockstep.

## Appendix A. Verified streaming reference (Python)

The maintained version of this reference is `tools/ref/inkling_ref.py`. It reads quantized experts lazily and is bit-exact with HF in bf16 mode (`tools/ref/selfcheck.py`). The code below is the original derivation, kept as a readable statement of the math.

This is the token-by-token implementation of sections 3.1–3.5 used for the check in section 0. It reads original checkpoint names. Because the tiny verification checkpoint stores experts as dense floats, `w13_weight` and `w2_weight` here are dense matrices with the original row interleave. For the real checkpoint, substitute the dequantization from section 5. Positions start at 0, and the per-visit state is the cache from section 4.

```python
import torch, math, json
from safetensors.torch import load_file
torch.set_default_dtype(torch.float64)
W = {k: v.double() for k, v in load_file('ckpt/model.safetensors').items()}
C = json.load(open('ckpt/config.json'))           # flat text config
D=C['hidden_size']; H=C['num_attention_heads']; KVH=C['num_key_value_heads']; HD=C['head_dim']; DREL=C['d_rel']
WIN=C['sliding_window_size']; REL=C['rel_extent']; EPS=C['rms_norm_eps']; NL=C['num_hidden_layers']
NFLOOR=C['log_scaling_n_floor']; ALPHA=C['log_scaling_alpha']; QKCLIP=C['qk_l2_clip_threshold']; RELCLIP=C['rel_l2_clip_threshold']
TOPK=C['num_experts_per_tok']; RS=C['route_scale']
LS, LE, NP = C['loop_layer_index_start'], C['loop_layer_index_end'], C['loop_num_passes']
VU=C['unpadded_vocab_size']; K=4
is_global = lambda l: (l+1) % 6 == 0
P = lambda l, s: W[f'model.llm.layers.{l}.{s}']
def rms(x): return x / torch.sqrt((x*x).mean(-1, keepdim=True) + EPS)
def rmsw(x, w): return rms(x) * w
def attnres(sources, q):                       # sources: list of [D]; q: [nq, D]
    S = rms(torch.stack(sources))
    a = torch.softmax((q @ S.T) / math.sqrt(D), dim=-1)
    return a @ S
def l2clip(x, thr): n = x.norm(dim=-1, keepdim=True); return x * torch.clamp(thr / (n + 1e-6), max=1.0)
def tau(pos): return 1.0 + ALPHA * math.log(max((pos + 1) / NFLOOR, 1.0))
def softcap(x, c): return c * torch.tanh(x / c)
class Visit:
    def __init__(s): s.K=[]; s.V=[]; s.hist={}
def sconv_static(st, name, x, w):              # w [C,1,4]; w[...,3] multiplies the current token
    h = st.hist.setdefault(name, [torch.zeros_like(x)]*3)
    win = h[-3:] + [x]
    y = sum(w[:, 0, j] * win[j] for j in range(4))
    st.hist[name] = win[1:]
    return (y + x) / math.sqrt(5)
def sconv_dynamic(st, name, x, xin, static_w, weight_proj):   # static_w [4, KVH*HD], lag 0 = current
    h = st.hist.setdefault(name, [torch.zeros_like(x)]*3)
    lagged = [x, h[-1], h[-2], h[-3]]
    dyn = (weight_proj @ xin).view(KVH, K)
    y = torch.zeros_like(x)
    for lag in range(4):
        y = y + (static_w[lag] + dyn[:, lag].repeat_interleave(HD)) * lagged[lag]
    st.hist[name] = (h + [x])[-3:]
    return (y + x) / 3.0
def attention(l, st, pos, xq, xk, xv):
    g = is_global(l)
    q = l2clip((P(l,'attn.wq_du.weight') @ xq).view(H, HD) * P(l,'attn.q_l2_clip.scale'), QKCLIP)
    if g: q = q * tau(pos)
    k = P(l,'attn.wk_dv.weight') @ xk
    v = P(l,'attn.wv_dv.weight') @ xv
    if g:
        k = sconv_dynamic(st, 'k', k, xk, P(l,'attn.k_sconv.static_w'), P(l,'attn.k_sconv.weight_proj'))
        v = sconv_dynamic(st, 'v', v, xv, P(l,'attn.v_sconv.static_w'), P(l,'attn.v_sconv.weight_proj'))
    else:
        k = sconv_static(st, 'k', k, P(l,'attn.k_sconv.weight'))
        v = sconv_static(st, 'v', v, P(l,'attn.v_sconv.weight'))
    st.K.append(l2clip(k.view(KVH, HD), QKCLIP)); st.V.append(rms(v.view(KVH, HD)))
    if not g: st.K, st.V = st.K[-WIN:], st.V[-WIN:]
    Ks = torch.stack(st.K); Vs = torch.stack(st.V); n = Ks.shape[0]
    dist = torch.arange(n-1, -1, -1)
    r = l2clip((P(l,'attn.wr_du.weight') @ xq).view(H, DREL) * P(l,'attn.rel_l2_clip.scale'), RELCLIP)
    if g: r = r * tau(pos)
    rel = r @ P(l,'attn.rel_logits_proj.proj')
    bias = torch.where(dist < REL, rel[:, dist.clamp(max=REL-1)], torch.zeros(()))
    sink = P(l,'attn.attn_sink_proj.weight') @ xq
    out = []
    for hh in range(H):
        kv = hh // (H // KVH)
        logits = (Ks[:, kv] @ q[hh]) / math.sqrt(HD) + bias[hh]
        pr = torch.softmax(torch.cat([logits, sink[hh:hh+1]]), 0)[:-1]
        out.append(pr @ Vs[:, kv])
    o = torch.cat(out) * torch.sigmoid(P(l,'attn.gate_attn.weight') @ xq)
    return P(l,'attn.wo_ud.weight') @ o
def message_gate(l, which, x, msg):
    z = P(l, f'controllers.{which}.down_weight') @ torch.cat([rms(x), rms(msg)])
    return (1 - torch.tanh(P(l, f'controllers.{which}.forget_weight') @ z)) * x + torch.tanh(P(l, f'controllers.{which}.gain_weight') @ z) * msg
def moe(l, x):
    s = torch.sigmoid(P(l,'mlp.gate.weight') @ x)
    idx = torch.topk(s + P(l,'mlp.gate.bias'), TOPK).indices
    w = s[idx] / (s[idx].sum() + 1e-20) * RS
    w13 = P(l,'mlp.experts.w13_weight'); w2 = P(l,'mlp.experts.w2_weight')
    y = torch.zeros(D)
    for e, we in zip(idx.tolist(), w):
        gu = w13[e] @ x; gt, up = gu[0::2], gu[1::2]          # checkpoint rows interleaved
        a = softcap(gt, C['mlp_gate_softcap']) * torch.sigmoid(gt) * softcap(up, C['mlp_up_softcap'])
        y = y + we * (w2[e] @ a)
    return y
def layer(l, st, pos, h, blocks, msgs):
    g = is_global(l); boundary = l % 6 == 0
    if l == 0: xs = [h, h, h]
    elif g: xs = list(attnres(blocks + [h], W[f'model.llm.attn_res.attn_queries.{l-1}']))
    else: xs = [attnres(blocks + [h], W[f'model.llm.attn_res.attn_queries.{l-1}'][None])[0]]*3
    if msgs is not None:
        xs = [message_gate(l, 'attn', xs[0], msgs[0]), message_gate(l, 'k', xs[1], msgs[1]), message_gate(l, 'v', xs[2], msgs[2])]
    if g: xq, xk, xv = [rmsw(x, P(l, f'{n}_input_norm.weight')) for x, n in zip(xs, 'qkv')]
    else: xq, xk, xv = [rmsw(x, P(l, 'attn_norm.weight')) for x in xs]
    a = sconv_static(st, 'attn', attention(l, st, pos, xq, xk, xv), P(l,'attn_sconv.weight'))
    if boundary: blocks = blocks + [h]; r = a
    else: r = h + a
    x2 = attnres(blocks + [r], W[f'model.llm.attn_res.mlp_queries.{l}'][None])[0]
    if msgs is not None: x2 = message_gate(l, 'mlp', x2, msgs[3])
    return r + sconv_static(st, 'mlp', moe(l, rmsw(x2, P(l,'mlp_norm.weight'))), P(l,'mlp_sconv.weight'))
NLOOP = LE - LS
mq = W['model.llm.middle_cycle_cross_pass_queries'].view(NLOOP, 2, D)
mkv = W['model.llm.middle_cycle_cross_pass_kv_queries'].view(NLOOP, 2, D)
MSGQ = torch.stack([mq[:,0], mkv[:,0], mkv[:,1], mq[:,1]], 1)     # [NLOOP, (q,k,v,mlp), D]
visits = [Visit() for _ in range(NL + (NP-1)*NLOOP)]
def step(tok, pos):
    h = rmsw(W['model.llm.embed.weight'][tok], W['model.llm.embed_norm.weight']); blocks = []
    def run(l, vi, h, blocks, msgs=None):
        return layer(l, visits[vi], pos, h, blocks, msgs), (blocks + [h] if l % 6 == 0 else blocks)
    for l in range(0, LS): h, blocks = run(l, l, h, blocks)
    pre_h, pre_b = h, blocks
    for l in range(LS, LE): h, blocks = run(l, l, h, blocks)
    for p in range(1, NP):
        prev = blocks[len(pre_b) + 1:] + [h]
        h, blocks = pre_h, pre_b
        for j, l in enumerate(range(LS, LE)):
            h, blocks = run(l, NL + (p-1)*NLOOP + j, h, blocks, attnres(prev, MSGQ[j]))
    for l in range(LE, NL): h, blocks = run(l, l, h, blocks)
    x = rmsw(attnres(blocks + [h], W['model.llm.attn_res.output_query'][None])[0], W['model.llm.norm.weight'])
    return softcap(W['model.llm.unembed.weight'][:VU] @ x, C['final_logit_softcapping'])
```

The visit indices in `run` use the HF cache layout from section 1.2. Each visit's state is independent, so the numbering is only a label.

27. **HF `output_hidden_states` has 49 entries, and the last one is not visit 47's output.** Entry 48 is replaced by the final normalized state. Map `mtp_config.target_layer_ids` and per-visit dumps from decoder-layer hooks, not from that tuple.
28. **The real checkpoint's NVFP4 `outer_scale_denominator` is 2688 in every layer**, which bf16 represents exactly, so ambiguity 3 only rounds `amax`. Engines must still read it from the file.
