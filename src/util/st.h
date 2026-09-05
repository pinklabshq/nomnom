/* st - safetensors header-only indexer (packer input).
 *
 * Reads the 8-byte little-endian header length and the header JSON ONLY.
 * Weight bytes are never touched: nn_st_bytes_read() proves it (gate).
 * The header scan is hand-rolled (json.h) and extracts exactly
 * dtype / shape / data_offsets per tensor; everything else is skipped or,
 * for required fields, accumulated as a hard error listing ALL problems.
 *
 * Tensor lookup is an open-addressing table keyed on FNV-1a over EVERY byte
 * of the name - real checkpoints share long name prefixes ("layers.12.mlp."),
 * so a hash that stops early would collide pathologically.
 */
#ifndef NN_ST_H
#define NN_ST_H

#include <stddef.h>
#include <stdint.h>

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
    NN_DTYPE_U32,       /* MLX packed nibble words */
    NN_DTYPE_UNKNOWN
} nn_dtype_t;

size_t nn_dtype_size(nn_dtype_t d);   /* bytes per element */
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

#endif /* NN_ST_H */