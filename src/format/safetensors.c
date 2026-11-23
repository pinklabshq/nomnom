#include "format/safetensors.h"

#include <stdlib.h>
#include <string.h>

#include "format/fail.h"
#include "format/json_walk.h"
#include "format/map.h"
#include "nomnom/nomnom.h"

#define ST_HEADER_MAX (100ull << 20)

static const struct {
    const char *name;
    st_dtype_t dt;
    size_t size;
} DTYPES[] = {
    {"BF16", ST_BF16, 2}, {"F16", ST_F16, 2}, {"F32", ST_F32, 4}, {"F8_E4M3", ST_F8_E4M3, 1},
    {"U8", ST_U8, 1},     {"I32", ST_I32, 4}, {"I64", ST_I64, 8},
};
#define N_DTYPES (sizeof DTYPES / sizeof DTYPES[0])

const char *st_dtype_name(st_dtype_t dt) {
    for (size_t i = 0; i < N_DTYPES; i++)
        if (DTYPES[i].dt == dt) return DTYPES[i].name;
    return "?";
}

static size_t dtype_size(st_dtype_t dt) {
    for (size_t i = 0; i < N_DTYPES; i++)
        if (DTYPES[i].dt == dt) return DTYPES[i].size;
    return 0;
}

static int dtype_parse(const char *name, st_dtype_t *out) {
    for (size_t i = 0; i < N_DTYPES; i++)
        if (strcmp(DTYPES[i].name, name) == 0) {
            *out = DTYPES[i].dt;
            return 0;
        }
    return -1;
}

int st_shape_nbytes(st_dtype_t dt, const int64_t *shape, int ndim, uint64_t *out) {
    uint64_t n = dtype_size(dt);
    for (int i = 0; i < ndim; i++)
        if (shape[i] < 0 || __builtin_mul_overflow(n, (uint64_t)shape[i], &n)) return -1;
    *out = n;
    return 0;
}

typedef struct {
    st_file_t *f;
    int cap;
    uint64_t data_start, data_size;
    st_tensor_t *cur;
    unsigned seen;
    uint64_t begin, end;
} parse_t;

static int tensor_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    parse_t *p = ctx;
    st_tensor_t *t = p->cur;
    static const char *const keys[] = {"dtype", "shape", "data_offsets"};
    int k = 0;
    while (k < 3 && strcmp(keys[k], key) != 0) k++;
    if (k == 3)
        return jl_skip_value(c) == 0 ? 0 : nn_fmt_fail(err, errlen, "%s: malformed value for \"%s\"", t->name, key);
    if (p->seen & (1u << k)) return nn_fmt_fail(err, errlen, "%s: duplicate key \"%s\"", t->name, key);
    p->seen |= 1u << k;
    if (k == 0) {
        char s[32];
        if (jw_string(c, s, sizeof s) != 0) return nn_fmt_fail(err, errlen, "%s: malformed dtype", t->name);
        if (dtype_parse(s, &t->dtype) != 0) return nn_fmt_fail(err, errlen, "%s: unsupported dtype \"%s\"", t->name, s);
    } else if (k == 1) {
        uint64_t dims[ST_MAX_DIMS];
        if (jw_u64_array(c, dims, ST_MAX_DIMS, &t->ndim) != 0)
            return nn_fmt_fail(err, errlen, "%s: shape must be at most %d non-negative integers", t->name, ST_MAX_DIMS);
        for (int i = 0; i < t->ndim; i++) t->shape[i] = (int64_t)dims[i];
    } else {
        uint64_t v[2];
        int n;
        if (jw_u64_array(c, v, 2, &n) != 0 || n != 2)
            return nn_fmt_fail(err, errlen, "%s: data_offsets must be two non-negative integers", t->name);
        p->begin = v[0];
        p->end = v[1];
    }
    return 0;
}

static int top_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    parse_t *p = ctx;
    st_file_t *f = p->f;
    if (strcmp(key, "__metadata__") == 0) {
        if (jl_skip_value(c) != 0) return nn_fmt_fail(err, errlen, "malformed __metadata__");
        return 0;
    }
    if (f->n_tensors == p->cap) {
        const int cap = p->cap ? p->cap * 2 : 256;
        st_tensor_t *nt = realloc(f->tensors, (size_t)cap * sizeof *nt);
        if (!nt) return nn_fmt_fail(err, errlen, "out of memory");
        f->tensors = nt;
        p->cap = cap;
    }
    st_tensor_t *t = &f->tensors[f->n_tensors];
    memset(t, 0, sizeof *t);
    if (!(t->name = strdup(key))) return nn_fmt_fail(err, errlen, "out of memory");
    f->n_tensors++;
    p->cur = t;
    p->seen = 0;
    if (jw_object(c, tensor_member, p, err, errlen) != 0) return -1;
    if (p->seen != 7) return nn_fmt_fail(err, errlen, "%s: needs dtype, shape and data_offsets", t->name);
    if (p->begin > p->end || p->end > p->data_size)
        return nn_fmt_fail(err, errlen, "%s: data_offsets [%llu, %llu] outside the %llu data bytes", t->name,
                           (unsigned long long)p->begin, (unsigned long long)p->end, (unsigned long long)p->data_size);
    uint64_t want;
    if (st_shape_nbytes(t->dtype, t->shape, t->ndim, &want) != 0 || want != p->end - p->begin)
        return nn_fmt_fail(err, errlen, "%s: %llu data bytes do not match its %s shape", t->name,
                           (unsigned long long)(p->end - p->begin), st_dtype_name(t->dtype));
    t->offset = p->data_start + p->begin;
    t->nbytes = want;
    return 0;
}

static int by_name(const void *a, const void *b) {
    return strcmp(((const st_tensor_t *)a)->name, ((const st_tensor_t *)b)->name);
}

void st_close(st_file_t *f) {
    if (!f) return;
    for (int i = 0; i < f->n_tensors; i++) free(f->tensors[i].name);
    free(f->tensors);
    nn_unmap_file(f->map, f->size);
    free(f);
}

static int parse_header(st_file_t *f, char *err, size_t errlen) {
    if (f->size < 8) return nn_fmt_fail(err, errlen, "file is %zu bytes, shorter than the 8-byte preamble", f->size);
    uint64_t hlen = 0;
    for (int i = 0; i < 8; i++) hlen |= (uint64_t)f->map[i] << (8 * i);
    if (hlen > ST_HEADER_MAX || hlen > f->size - 8)
        return nn_fmt_fail(err, errlen, "header length %llu exceeds the file or the %llu-byte limit",
                           (unsigned long long)hlen, ST_HEADER_MAX);
    parse_t p = {.f = f, .data_start = 8 + hlen, .data_size = f->size - 8 - hlen};
    jl_cursor c = {(const char *)f->map + 8, (const char *)f->map + 8 + hlen};
    if (jw_object(&c, top_member, &p, err, errlen) != 0) return -1;
    if (jl_peek(&c) != -1) return nn_fmt_fail(err, errlen, "trailing bytes after the header object");
    if (f->n_tensors) qsort(f->tensors, (size_t)f->n_tensors, sizeof *f->tensors, by_name);
    for (int i = 1; i < f->n_tensors; i++)
        if (strcmp(f->tensors[i - 1].name, f->tensors[i].name) == 0)
            return nn_fmt_fail(err, errlen, "duplicate tensor name %s", f->tensors[i].name);
    return 0;
}

int st_open(st_file_t **out, const char *path, char *err, size_t errlen) {
    *out = NULL;
    st_file_t *f = calloc(1, sizeof *f);
    if (!f) return nn_fmt_fail(err, errlen, "out of memory"), NN_E_IO;
    const int rc = nn_map_file(path, &f->map, &f->size, err, errlen);
    if (rc != NN_OK) {
        free(f);
        return rc;
    }
    char msg[512];
    if (parse_header(f, msg, sizeof msg) != 0) {
        nn_fmt_fail(err, errlen, "%s: %s", path, msg);
        st_close(f);
        return NN_E_FORMAT;
    }
    *out = f;
    return NN_OK;
}

const st_tensor_t *st_find(const st_file_t *f, const char *name) {
    if (f->n_tensors == 0) return NULL;
    const st_tensor_t key = {.name = (char *)name};
    return bsearch(&key, f->tensors, (size_t)f->n_tensors, sizeof key, by_name);
}

const void *st_data(const st_file_t *f, const st_tensor_t *t) { return f->map + t->offset; }
