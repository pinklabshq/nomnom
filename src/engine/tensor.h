/* nn_tensor — tensor classes for the rebuilt engine (Phase F0 design freeze).
 *
 * One class per weight tensor, fixed in the .nnq artifact (phase_c_plan.md
 * §2): the runtime picks kernels ONCE at load into a per-tensor dispatch
 * table (kernels.h) — zero getenv in the forward, no if/else knob chains.
 *
 * Class inventory (plan §2, §5):
 *   BF16_RAW        raw row-major bf16 — embed, norms, biases
 *   BF16_T4x64      bf16 4-row x 64-k tiles (today's nn_repack_fp16_tiles)
 *   I8_G32_T4x64    int8 group-32 tiles, f32 scales inline (144 B tiles —
 *                   plan §5.2; today's nn_repack_q8_tiles values)
 *   Q4A_G64_T4x64   q4 affine, group 64, f16 scale + f16 bias, 144 B tiles
 *                   (plan §5.1 — MLX's exact 4-bit format)
 *   F16_RAW         raw row-major f16 — KV cache rows, staging buffers
 *
 * Tile geometry is 4 rows x 64 k (or 32 k for int8 g32), [row_block]
 * [k_block][tile] contiguous, payloads 16 KiB aligned so CPU and GPU read
 * the same bytes (Metal newBufferWithBytesNoCopy on the mapping).
 */
#ifndef NN_ENGINE_TENSOR_H
#define NN_ENGINE_TENSOR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* f16/bf16 storage is uint16_t everywhere (bf16 widening is a shift,
 * contract #4). */
#ifndef NN_F16_T_DEFINED
#define NN_F16_T_DEFINED
typedef uint16_t nn_f16_t;
#endif

typedef enum {
    NN_CLS_BF16_RAW = 0,   /* raw row-major bf16: embed, norms, biases  */
    NN_CLS_BF16_T4x64,     /* bf16 tiles, 4 rows x 64 k                  */
    NN_CLS_I8_G32_T4x64,   /* int8 g32 tiles, f32 scales inline (144 B)  */
    NN_CLS_Q4A_G64_T4x64,  /* q4 affine g64, f16 scale+bias (144 B)      */
    NN_CLS_F16_RAW,        /* raw row-major f16: KV rows, staging        */
    NN_CLS_COUNT
} nn_cls_t;

/* Static class table: bytes/weight, tile geometry, divisibility gates.
 * Indexed by nn_cls_t. Kernels and the packer read this; the packer
 * refuses to emit a tensor whose dims violate in_mul/out_mul (naming the
 * dims — refuse-to-guess, contract #6). */
typedef struct {
    const char *name;
    double   bytes_per_weight;  /* packed payload bytes / weight          */
    int      tile_rows;         /* 0 for raw classes                      */
    int      tile_k;            /* k extent per tile (0 for raw)          */
    size_t   tile_bytes;        /* full tile bytes incl. inline scales    */
    int      group;             /* quant group size (0 = none)            */
    int      in_mul;            /* weight "in" must be a multiple of
                                     this (0 = unrestricted); the packer
                                     refuses and names the dims            */
    int      out_mul;           /* weight "out" multiple (0 = none)       */
} nn_cls_info_t;

extern const nn_cls_info_t nn_cls_table[NN_CLS_COUNT];

/* A tensor from the artifact (nnq.h) or a runtime-built staging buffer.
 * Artifact tensors point into the mmap; staging tensors point into the
 * scratch arena (arena.h). Never copied, never converted. */
typedef struct {
    const char   *name;        /* checkpoint name, e.g. layers.0.w1      */
    const char   *role;        /* engine role: q,k,v,o,w1,w3,w2,embed,
                                    lm_head,norm,bias,kv                   */
    nn_cls_t      cls;
    int32_t       shape[4];    /* shape[0]=out rows, shape[1]=in cols    */
    int           n_dims;
    size_t        nelems;
    const uint8_t *ptr;        /* into the mmap (artifact) or arena      */
    size_t        nbytes;      /* payload length (aligned pitch included)*/

    /* Receipts (the product): measured quantization error at pack time,
     * reproduced by nnq_verify(). Raw classes carry zeros. */
    float   mean_rel;
    float   worst_rel;
    int32_t worst_row;
    uint8_t sha256[32];        /* of the payload                         */

    /* Provenance (F1): where the payload came from. Owned by the packer
     * / the header DOM; may be NULL for runtime staging tensors. */
    const char *src_file;
    const char *src_tensor;
    const char *src_dtype;
} nn_tensor_t;

/* Total weight bytes a tensor of this class needs (payload, aligned pitch
 * excluded). Used by the packer and by the printed memory plan. */
size_t nn_cls_payload_bytes(const nn_cls_info_t *info, int64_t out, int64_t in);

#ifdef __cplusplus
}
#endif
#endif /* NN_ENGINE_TENSOR_H */
