/* nnq - .nnq v3 reader for Inkling-2-Mini.
 *
 * Layout: "NNQ3" | u32 LE version 3 | u64 LE header_len | header JSON |
 * header sha256 | zero padding to 16 KiB | data regions. The header sha256 is
 * the 32-byte digest of everything before it (preamble and JSON). Each region
 * (the dense tensors, one per expert layer, the tokenizer) starts 16 KiB
 * aligned and has a sha256 in the header. "quant" names how the converter
 * treated the weights ("native" keeps the checkpoint's own encodings; "q4"
 * requantizes them, see apps/nomnom/convert.c).
 *
 * A dense tensor has a format and parts, each part 256-byte aligned:
 *   bf16, f32   any shape, one "data" part
 *   nvfp4       [N, K]: "data" e2m1 codes (N*K/2, even element in the low
 *               nibble), "scales" F8_E4M3 per 16 along K (N*K/16), "factor"
 *   mxfp8       [N, K]: "data" F8_E4M3 (N*K), "scales" ue8m0 per 32 along K (N*K/32)
 *   u2h         [N, K]: "data" 2-bit codes (N*K/4, 32-element chunks in the
 *               half-decode layout), "scales" F8_E4M3 per 16 along K (N*K/16)
 *
 * Expert layer l holds n_routed_experts blocks of `stride` bytes (a 16 KiB
 * multiple), block e at offset + e * stride. A block is w13 codes | w13 scales
 * | w2 codes | w2 scales, each part 256-byte aligned (docs/inkling2.md §5),
 * copied verbatim from the checkpoint except where q4 requantizes an MXFP8
 * layer to NVFP4. NVFP4 layers carry a dense F32 tensor
 * [2, n_routed_experts]: row 0 is the w13 factor f_e, row 1 the w2 factor.
 *
 * nnq_open maps the file and validates every offset against it; accessors
 * return pointers into the map. Hashing is separate (nnq_verify_sha256). */
#ifndef NN_NNQ_H
#define NN_NNQ_H

#include <stddef.h>
#include <stdint.h>

#include "format/safetensors.h"

#define NNQ_VERSION 3
#define NNQ_PREAMBLE 16
#define NNQ_HEADER_SHA 32
#define NNQ_REGION_ALIGN 16384ull
#define NNQ_TENSOR_ALIGN 256ull
#define NNQ_MODEL "inkling-2-mini"

typedef struct {
    int64_t hidden_size, num_hidden_layers, num_attention_heads, num_key_value_heads, head_dim, d_rel, rel_extent,
        sliding_window_size, log_scaling_n_floor, sconv_kernel_size, n_layers_per_attn_res_block, n_routed_experts,
        num_experts_per_tok, intermediate_size, vocab_size, unpadded_vocab_size, eos_token_id, loop_core_start,
        loop_core_end, loop_num_passes, loop_gate_rank;
    double log_scaling_alpha, rms_norm_eps, qk_l2_clip_threshold, rel_l2_clip_threshold, mlp_gate_softcap,
        mlp_up_softcap, route_scale, final_logit_softcapping;
} nnq_config_t;

typedef struct {
    const char *key;
    size_t off;
    int is_f64;
} nnq_config_field_t;

extern const nnq_config_field_t nnq_config_fields[];
extern const int nnq_n_config_fields;

/* Range checks shared by the reader and the converter. 0, or -1 with err set. */
int nnq_config_check(const nnq_config_t *c, char *err, size_t errlen);

enum { NNQ_BF16 = 1, NNQ_F32, NNQ_NVFP4, NNQ_MXFP8, NNQ_U2H };
enum { NNQ_QUANT_NATIVE = 1, NNQ_QUANT_Q4 };

const char *nnq_format_name(int format);

typedef struct {
    uint64_t off, nbytes;
} nnq_span_t;

typedef struct {
    char *name;
    int format;
    int ndim;
    int64_t shape[ST_MAX_DIMS];
    nnq_span_t data, scales; /* absolute file offsets; scales.nbytes is 0 for bf16 and f32 */
    float factor;            /* nvfp4 only */
} nnq_tensor_t;

typedef struct {
    int format; /* NNQ_NVFP4 or NNQ_MXFP8 */
    uint64_t offset, stride;
    nnq_span_t w13_codes, w13_scales, w2_codes, w2_scales; /* relative to the expert block */
    const nnq_tensor_t *factors;                           /* NVFP4 only */
} nnq_experts_t;

typedef struct {
    uint64_t offset, nbytes;
    uint8_t sha256[32];
} nnq_region_t;

typedef struct {
    nnq_config_t cfg;
    int quant;
    nnq_tensor_t *tensors; /* sorted by name */
    int n_tensors;
    nnq_experts_t *experts; /* indexed by layer, cfg.num_hidden_layers entries */
    nnq_region_t *regions;  /* sorted by offset */
    int n_regions;
    uint64_t tok_offset, tok_nbytes; /* tok_nbytes 0 when the file has no tokenizer */
    uint64_t header_len;
    const uint8_t *map;
    size_t size;
} nnq_file_t;

/* NN_OK, or NN_E_IO / NN_E_FORMAT with a message in err. */
int nnq_open(nnq_file_t **out, const char *path, char *err, size_t errlen);
void nnq_close(nnq_file_t *f);

const nnq_tensor_t *nnq_find(const nnq_file_t *f, const char *name);
const void *nnq_data(const nnq_file_t *f, const nnq_tensor_t *t);
const void *nnq_scales(const nnq_file_t *f, const nnq_tensor_t *t);
const nnq_experts_t *nnq_experts(const nnq_file_t *f, int layer);
const uint8_t *nnq_expert_block(const nnq_file_t *f, const nnq_experts_t *x, int expert);

/* Hashes the header and every region on n_threads threads (<= 0: one per
 * CPU). NN_OK, or NN_E_FORMAT naming each mismatch. */
int nnq_verify_sha256(const nnq_file_t *f, int n_threads, char *err, size_t errlen);

#endif
