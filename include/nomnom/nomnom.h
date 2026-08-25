#ifndef NOMNOM_H
#define NOMNOM_H
/* nomnom - disk-first LLM inference engine (PinkLabs HQ)
 *
 * THE CONTRACT: every compute path (scalar, NEON, later AVX2/Metal) must
 * produce byte-identical outputs for identical inputs. A performance change
 * may never quietly become an accuracy change. Enforced by tests/gates.
 */
#include <stddef.h>
#include <stdint.h>

#define NOMNOM_VERSION "0.1.0"

/* ---- kernels -------------------------------------------------------- */
void  nn_rmsnorm(float *out, const float *x, const float *w, int n, float eps);
float nn_dot4(const float *x, const float *w, int n);
float nn_dot4_scalar(const float *x, const float *w, int n);

/* y[out] = W[out x in] . x, weights stored as bfloat16 bit patterns */
void nn_matmul_bf16(float *y, const float *x, const uint16_t *W, int in, int out);
void nn_matmul_bf16_scalar(float *y, const float *x, const uint16_t *W, int in, int out);
#if defined(__aarch64__) || defined(_M_ARM64)
void nn_matmul_bf16_neon(float *y, const float *x, const uint16_t *W, int in, int out);
#endif

/* ---- backend info ---------------------------------------------------- */
int         nn_has_neon(void);   /* 1 when the NEON path is compiled in   */
const char *nn_backend(void);    /* "neon-aarch64" | "scalar"             */

/* ---- weightless gate suite ------------------------------------------- */
typedef struct { int passed; int failed; } nn_gates_t;
int nn_run_gates(nn_gates_t *g); /* returns 0 iff every gate passed */

/* ====================================================================== */
/* M1 - checkpoint ingestion                                              */
/* ====================================================================== */

/* ---- safetensors indexing --------------------------------------------- */
#define NN_ST_MAX_DIM 8

typedef enum {
    NN_DTYPE_U8 = 0,
    NN_DTYPE_I8,
    NN_DTYPE_F16,
    NN_DTYPE_BF16,
    NN_DTYPE_F32,
    NN_DTYPE_F64,
    NN_DTYPE_I32,
    NN_DTYPE_I64,
    NN_DTYPE_UNKNOWN
} nn_dtype_t;

size_t      nn_dtype_size(nn_dtype_t d);
const char *nn_dtype_name(nn_dtype_t d);
int         nn_dtype_from_str(const char *s, size_t n, nn_dtype_t *out);

typedef struct {
    const char *name;            /* points into the index's name arena   */
    uint32_t    name_len;
    nn_dtype_t  dtype;
    uint8_t     ndim;
    int64_t     shape[NN_ST_MAX_DIM];
    uint64_t    abs_off;         /* absolute byte offset of tensor data  */
    uint64_t    nbytes;
} nn_tensor_info_t;

typedef struct {
    int               fd;
    uint64_t          data_start;   /* 8 + header_len                    */
    uint64_t          file_size;
    nn_tensor_info_t *info;
    size_t            n_tensors;
    char             *names;        /* name arena                        */
    size_t            names_cap;
    uint32_t         *slots;        /* open-addressed idx+1 table        */
    size_t            slot_mask;
    uint64_t          bytes_read;   /* header-only proof: total pread'ed */
} nn_st_index_t;

/* Opens and indexes ONLY the header. On failure returns -1 with err filled;
 * err accumulates ALL problems found in one pass. */
int  nn_st_open(nn_st_index_t *ix, const char *path, char *err, size_t errsz);
void nn_st_close(nn_st_index_t *ix);
const nn_tensor_info_t *nn_st_find(const nn_st_index_t *ix, const char *name, size_t len);
uint64_t nn_st_bytes_read(const nn_st_index_t *ix);

/* ---- aligned window reads --------------------------------------------- */
int nn_page_size(void);              /* sysconf(_SC_PAGESIZE), never 4096 hardcoded */

typedef struct {
    int            fd;
    size_t         page;
    unsigned char *buf;
    size_t         bufsz;
    uint64_t       win_off;
    size_t         win_valid;
} nn_winreader_t;

int  nn_wr_init(nn_winreader_t *wr, int fd, size_t window_bytes, char *err, size_t errsz);
void nn_wr_free(nn_winreader_t *wr);
/* NULL return with empty err = clean EOF tolerance (*got==0). */
const void *nn_wr_get(nn_winreader_t *wr, uint64_t off, size_t len, size_t *got,
                      char *err, size_t errsz);

/* ---- JSON DOM + refuse-to-guess config --------------------------------- */
#define NN_CFG_KEY_MAX 256

typedef enum { NN_J_NULL, NN_J_BOOL, NN_J_INT, NN_J_DBL, NN_J_STR, NN_J_ARR, NN_J_OBJ } nn_jtype_t;

typedef struct nn_jval nn_jval_t;
struct nn_jval {
    nn_jtype_t t;
    union {
        int64_t i;
        double  d;
        struct { char *ptr; uint32_t len; } s;
        struct { nn_jval_t **items; uint32_t n; } a;
        struct { char **keys; nn_jval_t **vals; uint32_t n; } o;
    } u;
};

int  nn_json_parse(const char *buf, size_t len, nn_jval_t **out, char *err, size_t errsz);
void nn_jval_free(nn_jval_t *v);
const nn_jval_t *nn_json_get(const nn_jval_t *obj, const char *key);
const nn_jval_t *nn_json_at(const nn_jval_t *arr, uint32_t i);

typedef struct { nn_jval_t *root; } nn_cfg_t;

int  nn_cfg_load(nn_cfg_t **out, const char *path, char *err, size_t errsz);
void nn_cfg_free(nn_cfg_t *c);
const nn_jval_t *nn_cfg_path(const nn_cfg_t *c, const char *dotted);

typedef struct {
    const char *path;   /* dotted path, e.g. "model.moe.top_k"       */
    char        type;   /* i f s b a o                                */
    int64_t     lo, hi; /* inclusive range for 'i'/'f'                */
} nn_cfg_req_t;

/* Validates every requirement; on failure lists ALL missing/invalid keys. */
int nn_cfg_validate(const nn_cfg_t *c, const nn_cfg_req_t *reqs, size_t n,
                    char *err, size_t errsz);
int nn_cfg_int(const nn_cfg_t *c, const char *dotted, int64_t lo, int64_t hi,
               int64_t *out, char *err, size_t errsz);

/* ---- byte-level BPE tokenizer (tiktoken .model format) ------------------ */
typedef struct nn_tok nn_tok_t;

/* Loads ranks from a .tiktoken file: lines of "<base64> <rank>". */
int  nn_tok_load(nn_tok_t **out, const char *ranks_path, char *err, size_t errsz);
/* Registers an added token with an explicit id; ids must sit AFTER all
 * merge ranks (appended-after-ranks policy) but need not be contiguous. */
int  nn_tok_add_special(nn_tok_t *t, const unsigned char *bytes, size_t len, int32_t id);
size_t nn_tok_n_ranks(const nn_tok_t *t);
size_t nn_tok_n_special(const nn_tok_t *t);
/* Encodes raw bytes; allocates *out_ids (caller frees). Added tokens are
 * matched greedily-longest first; remaining spans go through BPE merges. */
int  nn_tok_encode(const nn_tok_t *t, const unsigned char *bytes, size_t len,
                   int32_t **out_ids, size_t *out_n, char *err, size_t errsz);
/* Decodes ids to freshly allocated bytes (caller frees). Unknown id = error. */
int  nn_tok_decode(const nn_tok_t *t, const int32_t *ids, size_t n,
                   unsigned char **out_bytes, size_t *out_len, char *err, size_t errsz);
void nn_tok_free(nn_tok_t *t);

/* Strict standard base64 decode (used by tokenizer fixtures and manifests).
 * Returns decoded byte count, or -1 on malformed input. */
long nn_b64_decode(const char *in, size_t n, unsigned char *out);

#endif /* NOMNOM_H */
