/* nnq - .nnq v2 artifact reader.
 *
 * One file, one mmap, one copy of the weights shared by CPU and GPU.
 * Layout: magic "NNQ2" | u64 header_len (LE) | header JSON | zero padding
 * to the next 16384 boundary | payload region. Every payload starts at a
 * 16384-aligned file offset; the whole mapping can be wrapped once as a
 * Metal buffer (newBufferWithBytesNoCopy) so CPU and GPU read the same bytes.
 *
 * nnq_open validates EVERYTHING in one pass and refuses with all problems
 * listed (never one per attempt).
 */
#ifndef NN_NNQ_H
#define NN_NNQ_H

#include <stddef.h>
#include <stdint.h>

#define NNQ_MAGIC0 'N'
#define NNQ_MAGIC1 'N'
#define NNQ_MAGIC2 'Q'
#define NNQ_MAGIC3 '2'
#define NNQ_ALIGN 16384ull

enum {
    NNQ_CLASS_UNKNOWN = 0,
    NNQ_CLASS_Q4A_G64,
    NNQ_CLASS_Q8A_G64,
    NNQ_CLASS_BF16,
    NNQ_CLASS_F16,
    NNQ_CLASS_F32
};

typedef struct {
    const char *name;        /* points into the file's string arena      */
    const char *role;        /* "emb", "lm_head", "qkv", "o", "gate_up", "down", "norm", ... */
    int         cls;         /* NNQ_CLASS_*                              */
    int64_t     shape[4];    /* row-major [N][K] for quantized classes   */
    int         ndim;
    uint64_t    offset;      /* absolute file offset of payload          */
    uint64_t    nbytes;
    uint8_t     sha256[32];
    double      receipt_mean_rel;
    double      receipt_worst_rel;
    int64_t     receipt_worst_row;
    /* fused-tensor metadata (0 when absent) */
    int64_t     q_rows, kv_rows;   /* role == "qkv"                     */
    int64_t     block;             /* role == "gate_up" (64)            */
} nnq_tensor_t;

typedef struct {
    /* tokenizer blob (points into the mapping) */
    uint64_t    tok_offset, tok_nbytes;
    const char *tok_kind;            /* "bpe_byte", "spm", ...           */
    const char *tok_pre_tokenizer;   /* "QWEN2", "GPT2_BYTELEVEL", ...   */
    const char *tok_chat_template;   /* "chatml", "llama3", ...          */
    int64_t     tok_bos_id;
    int64_t     tok_eos_ids[8];
    int         tok_n_eos;

    /* model flags (refuse-to-guess: nnq_open fails if a required one is missing) */
    char        family[16];
    int64_t     hidden, layers, ffn, heads, kv_heads, head_dim, vocab;
    double      eps, rope_theta;
    char        rope_mode[8];        /* "neox" | "gptj"                  */
    int64_t     max_ctx;
    char        act[16];             /* "silu" | "gelu_tanh"             */
    int         tie_embeddings;

    /* provenance */
    const char *created_utc;
    uint64_t    tok_strlen_arena_off; /* reserved for the loader        */

    int              format_version;
    char             packer[64];
    int              fd;
    void            *map;         /* whole-file mapping                */
    size_t           map_size;
    char            *json;        /* NUL-terminated copy of the header */
    size_t           json_len;
    nnq_tensor_t    *tensors;
    int              n_tensors;
    char            *arena;       /* string arena the name/role/enum pointers point into */
    /* mmap-derived convenience pointers */
    const uint8_t   *payload_base; /* first 16 KiB boundary             */
} nnq_file_t;

/* Opens, validates and maps an artifact. Returns 0; on failure -1 with every
 * problem described in err (NUL-terminated, truncated to errsz). */
int  nnq_open(nnq_file_t **out, const char *path, char *err, size_t errsz);
void nnq_close(nnq_file_t *f);

/* Tensor lookup by exact name. */
const nnq_tensor_t *nnq_find(const nnq_file_t *f, const char *name);

/* Pointer to a tensor's payload inside the mapping (no copy). */
const void *nnq_payload(const nnq_file_t *f, const nnq_tensor_t *t);

/* Tokenizer blob pointer + size. */
const void *nnq_tokenizer(const nnq_file_t *f, uint64_t *nbytes);

/* Recompute every payload's sha256 against the header. 0 ok, -1 mismatch
 * or malformed (err names every mismatching tensor). Explicit, not open-time:
 * open stays a mmap + validate, verify is what hashes. */
int  nnq_verify_sha256(const nnq_file_t *f, char *err, size_t errsz);

/* Class name <-> id. */
const char *nnq_class_name(int cls);
int         nnq_class_from_str(const char *s, size_t n);

#endif /* NN_NNQ_H */