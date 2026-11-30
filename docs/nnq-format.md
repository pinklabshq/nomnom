# The .nnq v3 container

`.nnq` is the file `nomnom convert` writes and `nn_model_open` reads. It holds one Inkling-2-Mini text model: the weights the engine needs, already in the layout its kernels read, plus the tokenizer. The file is memory-mapped and wrapped in Metal buffers without a copy, so every offset in it is chosen for that.

This document describes v3 as implemented by the reader in `src/format/nnq.c` and `src/format/nnq.h` and the writer in `apps/nomnom/convert.c`. `tools/ref/nnq.py` is an independent Python reader of the same format. Tensor semantics (what each weight means) are in `docs/inkling2.md`; this document covers bytes.

All integers are little-endian. Offsets are absolute file offsets unless stated otherwise.

## 1. File layout

```
offset 0             "NNQ3"                    4 bytes, magic
offset 4             version                   u32, = 3
offset 8             header_len                u64, length of the JSON header in bytes
offset 16            header JSON               header_len bytes, UTF-8
offset 16+header_len header sha256             32 bytes
...                  zero padding
data_start           data regions              each 16 KiB aligned
```

`data_start = round_up(16 + header_len + 32, 16384)`. No region may start before it.

**Header sha256.** The 32 bytes right after the JSON are the SHA-256 digest of bytes `[0, 16 + header_len)`: the preamble and the JSON. They are not part of `header_len`.

**Regions.** The data area is a set of disjoint regions, each starting at a multiple of 16 KiB (`NNQ_REGION_ALIGN`). Each region has its own SHA-256 in the header. The converter writes:

1. one dense region holding every entry of `tensors`,
2. one region per expert layer, in layer order,
3. one tokenizer region, when the checkpoint has a tokenizer.

Gaps inside a region (alignment padding) are zero and are covered by that region's hash. Gaps between regions are zero and not hashed. The reader requires the 16 KiB alignment and disjointness but not this order.

Why 16 KiB: it is the Apple Silicon page size. `src/model/weights.m` wraps runs of whole regions in no-copy `MTLBuffer`s, which need a page-aligned start.

## 2. Header JSON

One JSON object. The converter writes the keys in this order, but the reader accepts any order:

```json
{"model":"inkling-2-mini","quant":"q4",
"config":{...},
"tensors":[{...}, ...],
"experts":{"layers":[{...}, ...]},
"tokenizer":{"offset":...,"nbytes":...},
"sha256":[{"offset":...,"nbytes":...,"hex":"..."}, ...]}
```

| Key | Required | Value |
|---|---|---|
| `model` | yes | the string `"inkling-2-mini"` |
| `quant` | yes | `"native"` or `"q4"` (section 5) |
| `config` | yes | object, section 2.1 |
| `tensors` | yes | array of dense tensors, section 2.2 |
| `experts` | yes | object with a `layers` array, section 2.3 |
| `sha256` | yes | array of hashed regions, section 2.4 |
| `tokenizer` | no | `{"offset": u64, "nbytes": u64}`, section 6 |

Unknown keys are skipped at the top level and inside `config`, tensor entries, expert entries, `tokenizer` and `sha256` entries. Inside a tensor's `parts` object, an unknown key is an error. A key that appears twice in the same object is an error everywhere.

### 2.1 `config`

29 fields, all required. They come from the checkpoint's `config.json` (`text_config`, `text_config.loop_config` with a `loop_` prefix, and the top-level `eos_token_id`). The list and order are `nn_config_fields` in `src/format/nn_config.c`.

Integers: `hidden_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `d_rel`, `rel_extent`, `sliding_window_size`, `log_scaling_n_floor`, `sconv_kernel_size`, `n_layers_per_attn_res_block`, `n_routed_experts`, `num_experts_per_tok`, `intermediate_size`, `vocab_size`, `unpadded_vocab_size`, `eos_token_id`, `loop_core_start`, `loop_core_end`, `loop_num_passes`, `loop_gate_rank`.

Numbers (written with `%.17g`, so they round-trip as f64): `log_scaling_alpha`, `rms_norm_eps`, `qk_l2_clip_threshold`, `rel_l2_clip_threshold`, `mlp_gate_softcap`, `mlp_up_softcap`, `route_scale`, `final_logit_softcapping`.

For the real model the values are those of `docs/inkling2.md` §1.1.

### 2.2 `tensors`

Each entry is one dense tensor:

```json
{"name":"layers.0.attn.wk_dv.weight","format":"nvfp4","shape":[1024,2304],
 "parts":{"data":[OFFSET,NBYTES],"scales":[OFFSET,NBYTES]},"factor":0.000123456789}
```

| Key | Required | Value |
|---|---|---|
| `name` | yes | string, unique in the file |
| `format` | yes | `"bf16"`, `"f32"`, `"nvfp4"`, `"mxfp8"` or `"u2h"` |
| `shape` | yes | array of up to `ST_MAX_DIMS` positive integers, row-major |
| `parts` | yes | `{"data": [off, nbytes]}`, plus `"scales": [off, nbytes]` for `nvfp4`, `mxfp8` and `u2h` |
| `factor` | `nvfp4` only | positive number, finite as f32 |

A `scales` part on `bf16`/`f32`, or a missing one on `nvfp4`/`mxfp8`/`u2h`, is an error. So is a `factor` on anything but `nvfp4`, or a missing one on `nvfp4`. The writer prints `factor` with `%.9g`, which round-trips an f32.

Names are the checkpoint names without the `model.llm.` prefix (`docs/inkling2.md` §2), with three changes made by the converter:

- `layers.{l}.attn.uq_fused` replaces `wq_du.weight`, `gate_attn.weight`, `wr_du.weight` and `attn_sink_proj.weight` of layer `l` (section 4.2).
- `unembed.weight` keeps only its first `unpadded_vocab_size` rows: shape `[200058, 2304]`, not `[201024, 2304]` (`docs/inkling2.md` ambiguity 22).
- `layers.{l}.mlp.experts.factor` is added for every NVFP4 expert layer (section 4.3). The checkpoint's `amax` and `outer_scale_denominator` tensors are not stored.
- `unembed.proxy_u2h` is added only when asked (section 5.1).

`model.visual.*` tensors are not converted.

### 2.3 `experts`

`experts.layers` has exactly one entry per layer (`num_hidden_layers` entries), in any order:

```json
{"layer":0,"format":"nvfp4","offset":1132920832,"stride":4489216,
 "w13_codes":[0,2654208],"w13_scales":[2654208,331776],
 "w2_codes":[2985984,1327104],"w2_scales":[4313088,165888],
 "factors":"layers.0.mlp.experts.factor"}
```

| Key | Value |
|---|---|
| `layer` | layer index, `0 <= layer < num_hidden_layers` |
| `format` | `"nvfp4"` or `"mxfp8"` |
| `offset` | absolute offset of expert 0's block, a multiple of 16 KiB |
| `stride` | bytes from one expert's block to the next, a multiple of 16 KiB |
| `w13_codes`, `w13_scales`, `w2_codes`, `w2_scales` | `[off, nbytes]`, **relative to the start of an expert block** |
| `factors` | NVFP4 only: name of an F32 `[2, n_routed_experts]` entry of `tensors`. MXFP8 layers must not have it |

Expert `e` of the layer starts at `offset + e * stride`. Section 4.3 has the block layout.

### 2.4 `sha256`

Each entry is `{"offset": u64, "nbytes": u64, "hex": "<64 lowercase hex digits>"}`, the SHA-256 of `nbytes` bytes at `offset`. There must be at least one. `nomnom verify` (`apps/nomnom/cmd_verify.c`) recomputes the header digest and every region digest; `nnq_open` does not.

## 3. Alignment rules

| What | Alignment |
|---|---|
| Every region start (`sha256[].offset`, the tokenizer offset, expert `offset`) | 16384 |
| Expert `stride` | 16384 |
| Every dense tensor part (`data`, `scales`) | 256 |
| Every expert span, relative to its block | 256 |

The 256-byte rule exists because kernels load 16-byte vectors and bind buffers at tensor offsets (`src/gpu/abi.h` requires 16-byte-aligned binding offsets). 256 leaves room for wider loads.

## 4. Byte layouts

### 4.1 Formats

All matrices are row-major `[N, K]`: `N` output rows, `K` the reduction (input) dimension.

**bf16.** `N * K * 2` bytes, each element the upper 16 bits of an IEEE f32.

**f32.** `N * K * 4` bytes, IEEE binary32. Any number of dimensions.

**nvfp4** (`docs/inkling2.md` §5.2). Shape must be 2-D with `K % 16 == 0`.

- `data`: `N * K / 2` bytes. Element `(r, c)` is in byte `r * K/2 + c/2`; **even `c` in the low nibble**, odd `c` in the high nibble. A 4-bit code is e2m1: bit 3 is the sign, bits 0-2 index `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`.
- `scales`: `N * K / 16` bytes. Byte `r * K/16 + c/16` is the e4m3fn scale of the 16-element block holding `(r, c)`. e4m3fn: sign bit, 4 exponent bits with bias 7, 3 mantissa bits, subnormals at exponent 0, no infinities, `0x7F`/`0xFF` are NaN.
- `factor`: one f32 for the whole tensor (dense tensors) or one per expert and matrix (section 4.3).

`w[r, c] = e2m1(code) * e4m3(scale) * factor`

The engine computes `factor * sum_blocks(e4m3(scale) * sum_block(e2m1 * x))`: the factor is applied once per output row, after the f32 sum. HF instead rounds each dequantized weight to bf16 at load. The difference is the deliberate deviation in `docs/inkling2.md` §5.2.

**mxfp8** (`docs/inkling2.md` §5.3). Shape must be 2-D with `K % 32 == 0`.

- `data`: `N * K` bytes, each an e4m3fn value.
- `scales`: `N * K / 32` bytes. Byte `r * K/32 + c/32` is a ue8m0 exponent: `scale = 2^(s - 127)`. `s = 255` is NaN. The kernels decode `s >= 247` (scales of `2^120` and up) to infinity: the converter never writes such a byte, and the loader rejects one in a dense tensor.

`w[r, c] = e4m3(value) * 2^(s - 127)`

**u2h.** Shape must be 2-D with `K % 32 == 0`; the converter uses it only for `unembed.proxy_u2h`.

- `data`: `N * K / 4` bytes, 2 bits per element. The 32 elements of a chunk are two 16-element blocks, four code bytes per block. In block `k` of the chunk, element pair `j` (`j = 0..7`) uses bits `2j` and `16+2j` of the block's little-endian u32 word for elements `2j` and `2j+1`: the even element's two code bits start at bit `2j`, the odd element's at bit `16+2j`. Codes 0, 1, 2 and 3 mean `-1.5`, `-0.5`, `0.5` and `1.5`.
- `scales`: `N * K / 16` bytes. Byte `r * K/16 + c/16` is the e4m3fn scale of the 16-element block holding `(r, c)`.

`w[r, c] = level(code) * e4m3(scale)`

The payload is 8 code bytes plus 2 scale bytes per 32 elements, 2.5 bits per element. The layout and half-precision evaluation order are those of `bench/probes/aluprobe.metal` (`ap_chunk_h`, `AP_U2H`). u2h is an auxiliary approximation, not a weight format the model's matrix kernels read; `src/model/weights.m` binds it only for the experimental unembedding proxy.

The reader checks `nbytes` of every part against these formulas and the shape.

### 4.2 Fused attention input projection

`layers.{l}.attn.uq_fused` has shape `[2*H*d + H*R + H, D]` = `[6552, 2304]` for the real model. Its rows are, in order:

| Rows | Source tensor | Count |
|---|---|---|
| 0 .. 3071 | `attn.wq_du.weight` | `H*d` = 3072 |
| 3072 .. 6143 | `attn.gate_attn.weight` | `H*d` = 3072 |
| 6144 .. 6527 | `attn.wr_du.weight` | `H*R` = 384 |
| 6528 .. 6551 | `attn.attn_sink_proj.weight` | `H` = 24 |

All four read the same input `u_q` (`docs/inkling2.md` §3.3 notes), so one GEMV produces q, the output gate, the relative states and the sink logits. In a native file the rows are the source bf16 bytes concatenated. In a q4 file the fused matrix is quantized as one NVFP4 tensor with one factor. `tools/ref/nnq.py` (`NnqCheckpoint.UQ`) splits it back by these row ranges.

### 4.3 Expert blocks

An expert block is the four matrices of one expert, each part starting at a 256-byte-aligned offset inside the block:

```
block + w13_codes.off    w13 codes    [2I, D]  (NVFP4: 2I*D/2 bytes,  MXFP8: 2I*D bytes)
block + w13_scales.off   w13 scales            (NVFP4: 2I*D/16,       MXFP8: 2I*D/32)
block + w2_codes.off     w2 codes     [D, I]   (NVFP4: D*I/2,         MXFP8: D*I)
block + w2_scales.off    w2 scales             (NVFP4: D*I/16,        MXFP8: D*I/32)
```

`w13` rows interleave gate and up as in the checkpoint: row `2i` is gate row `i`, row `2i+1` is up row `i` (`docs/inkling2.md` §3.4, ambiguity 6). The four spans must appear in this order, must not overlap, must have exactly the sizes above and must end within `stride`.

For the real model (`D = 2304`, `I = 1152`):

| Format | w13 codes | w13 scales | w2 codes | w2 scales | block end | stride |
|---|---|---|---|---|---|---|
| NVFP4 | 0, 2,654,208 | 2,654,208, 331,776 | 2,985,984, 1,327,104 | 4,313,088, 165,888 | 4,478,976 | 4,489,216 |
| MXFP8 | 0, 5,308,416 | 5,308,416, 165,888 | 5,474,304, 2,654,208 | 8,128,512, 82,944 | 8,211,456 | 8,224,768 |

The bytes of each part are the checkpoint's own bytes for that expert, copied verbatim, unless q4 requantizes the layer (section 5).

**Factor tensor.** Each NVFP4 expert layer names a dense F32 tensor of shape `[2, n_routed_experts]`, written as `layers.{l}.mlp.experts.factor`. Row 0 holds the w13 factor `f_e` of each expert, row 1 the w2 factor. Every entry must be positive and finite.

- Layers copied from the checkpoint: `f_e = bf16(amax[e]) / bf16(denominator)`, with both operands rounded to bf16 before the f32 division, as the reference does on a bf16 load (`docs/inkling2.md` ambiguity 3).
- MXFP8 layers requantized by q4: `f_e = max|W_e| / (6 * 448)` per expert and matrix (section 5).

## 5. `quant`: native and q4

`--quant native` keeps the checkpoint's encodings. `--quant q4` (the default) requantizes the large dense matrices and the MXFP8 experts. The tensors q4 changes:

| Tensor | native | q4 |
|---|---|---|
| `embed.weight` | bf16 | nvfp4 |
| `layers.{l}.attn.uq_fused` | bf16 | nvfp4 |
| `attn.wk_dv`, `attn.wv_dv`, `attn.wo_ud` | bf16 | nvfp4 |
| `attn.{k,v}_sconv.weight_proj` (global layers) | bf16 | nvfp4 |
| `controllers.{attn,k,v,mlp}.{down,forget,gain}_weight` (loop layers) | bf16 | nvfp4 |
| `unembed.weight` | bf16 | nvfp4, or mxfp8 with `--unembed mxfp8` |
| NVFP4 expert layers (0-19 in the real checkpoint) | nvfp4, copied | nvfp4, copied |
| MXFP8 expert layers (20-23) | mxfp8, copied | nvfp4, requantized |

The unembedding is quantized from the checkpoint's bf16 rows with the same NVFP4 encoder and per-matrix factor as the other dense matrices. The header records the format per tensor, so the file stays `"quant":"q4"` and the engine reads either. NVFP4 reads 259 MB per token instead of MXFP8's 475 MB, for +5.3% decode speed at +0.2-0.3% mean NLL; `bench/perf-ledger.md` ("2026-11-23: NVFP4 unembedding") has the numbers. `--unembed mxfp8` keeps the 8-bit unembedding.

Everything else is copied unchanged in both modes: the router weight (bf16) and bias (f32), every norm weight, the conv taps and `static_w`, the clip scales, the relative-bias bank and the AttnRes and message queries (f32). The router stays exact because its top-k selection is discontinuous; the rest is too small to matter for size (`apps/nomnom/convert.c`, `q4_nvfp4`).

A matrix is quantized only if it is 2-D, `K` is a multiple of the block size (16 for NVFP4, 32 for MXFP8) and `K <= 8192` (`NN_QROW_MAX`). Every candidate in the real model qualifies.

### 5.1 Optional unembedding proxy

`--unembed-proxy` adds the dense tensor `unembed.proxy_u2h` to a q4 conversion whose unembedding is NVFP4:

```bash
nomnom convert <hf_dir> -o <out.nnq> --unembed-proxy
```

`--add-proxy` adds the same tensor to an existing q4 `.nnq` and writes a new file; the input is never modified:

```bash
nomnom convert --add-proxy <in.nnq> -o <out.nnq>
```

An MXFP8 unembedding cannot be proxied in place: re-convert the checkpoint with `--unembed nvfp4` first, then use `--add-proxy` (or pass `--unembed-proxy` during that conversion). At the real `[200058, 2304]` shape the proxy adds 144,041,760 bytes, about 144 MB.

The proxy is computed from the dequantized NVFP4 `unembed.weight`, including its per-matrix factor, so its source values are exactly those the full NVFP4 unembedding multiplies. Each 16-element block takes the e4m3 scale with the lowest squared dequantization error among the representable scales considered from the block's critical values and their immediate e4m3 neighbours; each weight goes to the nearer of `±0.5s` and `±1.5s` by magnitude and sign. Ties in scale error take the lower scale byte. The tensor is u2h (section 4.1), shape equal to `unembed.weight`, 2.5 bits per element. It is auxiliary data: readers and engines that do not use the experimental proxy can ignore it, and files without it remain valid.

`--unembed-proxy` is rejected with `--quant native` or `--unembed mxfp8`; `--add-proxy` rejects an input that is not q4, has no NVFP4 `unembed.weight`, or already has `unembed.proxy_u2h`. Input and output of `--add-proxy` must be different files.

The q4 encoders are in `apps/nomnom/quant.c`:

- **NVFP4.** Per matrix, `f = amax / (6 * 448)` (1 when amax is 0, at least `2^-126`). Each 16-element block tries two e4m3 scales, `bmax / (6f)` and `bmax / (4f)`, each rounded to nearest e4m3 and raised to the smallest subnormal if it rounds to 0. Every element goes to the nearest e2m1 value. The block keeps the candidate with the lower sum of absolute errors in the dequantized domain; a tie keeps the 6 candidate. This is the checkpoint's `fouroversix_mae` rule. An all-zero block gets scale 0 and codes 0.
- **MXFP8.** Each 32-element block takes the smallest power of two `2^k` (`k >= -127`) with `bmax / 2^k <= 448`, stores `k + 127`, and encodes `w / 2^k` as e4m3.
- Both encoders round to nearest with ties to the even code, saturate at the largest finite value (448 for e4m3, 6 for e2m1) and keep the sign of negative inputs.

## 6. Tokenizer region

`tokenizer.offset` must be 16 KiB aligned, `nbytes` nonzero, and the range must lie inside a hashed region. The converter builds it from the checkpoint's `tiktoken/tokenizer.model`, `tokenizer_config.json` and `generation_config.json` (`nn_tok_build`, `src/tok/tok_build.c`). A checkpoint without `tiktoken/tokenizer.model` gives a file with no tokenizer; the text functions of the public API then return `NN_E_UNSUPPORTED`.

The blob format is defined in `src/tok/tokenizer.h`. All integers are u32 little-endian:

```
0    magic "NNTK"
4    version            1
8    n_tokens           ids 0 .. n_tokens-1
12   n_special
16   n_eos
20   arena_len
24   offsets[n_tokens + 1]   token i is arena[offsets[i], offsets[i+1]);
                             offsets[0] = 0, nondecreasing, last = arena_len
     special[n_special]      strictly ascending ids, matched as literal text, never merged
     eos[n_eos]              ids that end generation
     arena[arena_len]        token bytes
```

The blob is exactly that long. `nn_tok_open` also requires every regular token to be non-empty and unique, all 256 single bytes to be regular tokens, and special tokens to be non-empty. There is no merge table: the merge order follows from the token ids (the header comment in `src/tok/tokenizer.h` explains why that reproduces `tokenizer.json`).

## 7. What the reader guarantees

`nnq_open` maps the file and fails with `NN_E_FORMAT` and a message unless all of the following hold. After it succeeds, every pointer the accessors return is inside the map.

**Preamble.** The file is at least 16 bytes, starts with `NNQ3`, has version 3, and `header_len <= 64 MiB` with `16 + header_len + 32 <= file size`.

**JSON.** The header is one object with nothing after it but whitespace. No object has a repeated key. All required keys are present.

**Config.** All 29 fields are present. Integer fields are integers in `[1, 2^24]`, except `eos_token_id` and `loop_core_start`, which may be 0. Number fields are finite. Also: `loop_core_start < loop_core_end <= num_hidden_layers`, `unpadded_vocab_size <= vocab_size`, `num_attention_heads` is a multiple of `num_key_value_heads`, `num_experts_per_tok <= n_routed_experts`, and `hidden_size` and `intermediate_size` are multiples of 32.

**Regions.** There is at least one. Each is non-empty, 16 KiB aligned, starts at or after `data_start`, ends inside the file, and overlaps no other.

**Dense tensors.** Each has a name, format, shape and data part. Scales and factor are present exactly when the format needs them. Part sizes match the format and shape. Each part is 256-byte aligned and lies wholly inside one hashed region. Names are unique.

**Experts.** There is exactly one entry per layer. Formats are `nvfp4` or `mxfp8`. Spans have the exact sizes for the format, are 256-byte aligned, in order, non-overlapping and inside `stride`. `offset` and `stride` are 16 KiB multiples, and all `n_routed_experts` blocks lie inside one hashed region. An NVFP4 layer's `factors` names an F32 `[2, n_routed_experts]` tensor whose entries are all positive and finite; an MXFP8 layer has no `factors`.

**Tokenizer.** If present: 16 KiB aligned, non-empty, inside one hashed region.

The reader does **not**:

- check hashes (call `nnq_verify_sha256`, or run `nomnom verify`),
- check that the tensors the model needs exist, or their shapes and formats (`src/model/weights.m` does this at model load, and rejects any layout other than Inkling-2's),
- check that dense tensor parts do not overlap each other,
- validate the tokenizer blob (`nn_tok_open` does that at model load).

## 8. Example: the real q4 file

`nomnom convert` on `thinkingmachines/Inkling-2-Mini` with the default `--quant q4` gives a file of 14,925,852,419 bytes (14.93 GB):

| Region | Offset | Bytes |
|---|---|---|
| header (88,441-byte JSON) + digest + padding | 0 | 98,304 |
| dense tensors (598 entries) | 98,304 | 1,132,819,712 |
| 24 expert layers, all NVFP4, 128 blocks of 4,489,216 bytes each | from 1,132,920,832 | 574,619,648 each |
| tokenizer | 14,923,792,384 | 2,060,035 |

That is 26 hashed regions. These numbers come from one conversion and change if the converter's layout changes; read the header of your own file for exact values.

## 9. Writing an independent reader

`tools/ref/nnq.py` is a complete reader in about 150 lines. Its `Nnq` class parses the preamble and header and returns dense tensors (bf16 and f32 as stored, NVFP4, MXFP8 and u2h dequantized) and expert matrices. `NnqCheckpoint` serves a `.nnq` to the Python reference model under the original checkpoint names. It skips the validation in section 7.

The minimum a reader needs:

1. Check `NNQ3` and version 3; read `header_len`; parse `[16, 16 + header_len)` as JSON.
2. For a dense tensor, read `parts.data` (and `parts.scales`) at their absolute offsets and decode per section 4.1.
3. For expert `e` of layer `l`, add `offset + e * stride` to each span's relative offset; take the factor from row 0 (w13) or row 1 (w2), column `e`, of the tensor named by `factors`.
4. To verify, hash `[0, 16 + header_len)` and compare with the 32 bytes that follow, then hash each `sha256` region.
