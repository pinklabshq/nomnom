/* safetensors - read-only mmap reader for one .safetensors file.
 *
 * Layout: u64 LE header_len | header JSON | data. Every tensor is checked
 * against the map at open time, so st_data never points outside it. */
#ifndef NN_SAFETENSORS_H
#define NN_SAFETENSORS_H

#include <stddef.h>
#include <stdint.h>

typedef enum { ST_BF16, ST_F16, ST_F32, ST_F8_E4M3, ST_U8, ST_I32, ST_I64 } st_dtype_t;

#define ST_MAX_DIMS 4

typedef struct {
    char *name;
    st_dtype_t dtype;
    int ndim;
    int64_t shape[ST_MAX_DIMS];
    uint64_t offset; /* absolute file offset */
    uint64_t nbytes;
} st_tensor_t;

typedef struct {
    st_tensor_t *tensors; /* sorted by name */
    int n_tensors;
    const uint8_t *map;
    size_t size;
} st_file_t;

/* NN_OK, or NN_E_IO / NN_E_FORMAT with a message in err. */
int st_open(st_file_t **out, const char *path, char *err, size_t errlen);
void st_close(st_file_t *f);
const st_tensor_t *st_find(const st_file_t *f, const char *name);
const void *st_data(const st_file_t *f, const st_tensor_t *t);

const char *st_dtype_name(st_dtype_t dt);
size_t st_dtype_size(st_dtype_t dt);
/* 0 and *out set, or -1 for an unknown name. */
int st_dtype_parse(const char *name, st_dtype_t *out);
/* Element count times dtype size; -1 on overflow. */
int st_shape_nbytes(st_dtype_t dt, const int64_t *shape, int ndim, uint64_t *out);

#endif
