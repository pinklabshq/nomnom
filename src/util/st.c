/* safetensors indexer - M1.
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
#include <stdio.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

#include "st.h"
#include "json.h"

#define NN_ST_MAX_HEADER_BYTES (2ull * 1024ull * 1024ull * 1024ull) /* 2 GiB cap */
#define NN_ST_NAME_MAX 4096u

size_t nn_dtype_size(nn_dtype_t d) {
    switch (d) {
    case NN_DTYPE_U8: case NN_DTYPE_I8: return 1;
    case NN_DTYPE_F16: case NN_DTYPE_BF16: return 2;
    case NN_DTYPE_F32: case NN_DTYPE_I32: case NN_DTYPE_U32: return 4;
    case NN_DTYPE_F64: case NN_DTYPE_I64: return 8;
    default: return 0;
    }
}

const char *nn_dtype_name(nn_dtype_t d) {
    switch (d) {
    case NN_DTYPE_U8:   return "U8";
    case NN_DTYPE_I8:   return "I8";
    case NN_DTYPE_F16:  return "F16";
    case NN_DTYPE_BF16: return "BF16";
    case NN_DTYPE_F32:  return "F32";
    case NN_DTYPE_F64:  return "F64";
    case NN_DTYPE_I32:  return "I32";
    case NN_DTYPE_U32:  return "U32";
    case NN_DTYPE_I64:  return "I64";
    default:            return "UNKNOWN";
    }
}

int nn_dtype_from_str(const char *s, size_t n, nn_dtype_t *out) {
    static const struct { const char *nm; size_t len; nn_dtype_t t; } tab[] = {
        { "BOOL", 4, NN_DTYPE_U8   }, /* mapped to raw byte storage */
        { "U8",   2, NN_DTYPE_U8   },
        { "I8",   2, NN_DTYPE_I8   },
        { "F16",  3, NN_DTYPE_F16  },
        { "BF16", 4, NN_DTYPE_BF16 },
        { "F32",  3, NN_DTYPE_F32  },
        { "F64",  3, NN_DTYPE_F64  },
        { "I32",  3, NN_DTYPE_I32  },
        { "U32",  3, NN_DTYPE_U32  },
        { "I64",  3, NN_DTYPE_I64  },
    };
    size_t i;
    for (i = 0; i < sizeof tab / sizeof tab[0]; i++) {
        if (tab[i].len == n && memcmp(tab[i].nm, s, n) == 0) { *out = tab[i].t; return 0; }
    }
    return -1;
}

/* ---- FNV-1a 64 over every byte ---------------------------------------- */
static uint64_t fnv1a(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ull;
    size_t i;
    for (i = 0; i < n; i++) {
        h ^= (uint64_t)(unsigned char)s[i];
        h *= 1099511628211ull;
    }
    return h;
}

static void err_append(char *err, size_t errsz, const char *fmt, ...) {
    va_list ap;
    size_t n = strlen(err);
    if (n + 1 >= errsz) return;
    va_start(ap, fmt);
    vsnprintf(err + n, errsz - n, fmt, ap);
    va_end(ap);
}

/* ---- internal pread that counts every byte ----------------------------- */
static ssize_t ix_pread(nn_st_index_t *ix, void *dst, size_t len, uint64_t off) {
    ssize_t r = pread(ix->fd, dst, len, (off_t)off);
    if (r > 0) ix->bytes_read += (uint64_t)r;
    return r;
}

uint64_t nn_st_bytes_read(const nn_st_index_t *ix) { return ix->bytes_read; }

void nn_st_close(nn_st_index_t *ix) {
    if (ix->fd >= 0) close(ix->fd);
    free(ix->info);
    free(ix->names);
    free(ix->slots);
    memset(ix, 0, sizeof *ix);
    ix->fd = -1;
}

const nn_tensor_info_t *nn_st_find(const nn_st_index_t *ix, const char *name, size_t len) {
    uint64_t h;
    size_t mask;
    if (!ix->slots || len > NN_ST_NAME_MAX) return NULL;
    mask = ix->slot_mask;
    h = fnv1a(name, len);
    for (;;) {
        uint32_t slot = (uint32_t)(h & mask);
        uint32_t ent = ix->slots[slot];
        if (ent == 0) return NULL;
        {
            const nn_tensor_info_t *ti = &ix->info[ent - 1];
            if (ti->name_len == len && memcmp(ti->name, name, len) == 0) return ti;
        }
        h++; /* linear probe */
    }
}

/* Insert idx+1 into the table; returns -1 on duplicate name (fills dup_idx),
 * 0 otherwise. Table must be sized before this pass. */
static int slot_insert(nn_st_index_t *ix, uint32_t idx, uint32_t *dup_idx) {
    const nn_tensor_info_t *ti = &ix->info[idx];
    uint64_t h = fnv1a(ti->name, ti->name_len);
    for (;;) {
        uint32_t slot = (uint32_t)(h & ix->slot_mask);
        uint32_t ent = ix->slots[slot];
        if (ent == 0) { ix->slots[slot] = idx + 1; return 0; }
        {
            const nn_tensor_info_t *oi = &ix->info[ent - 1];
            if (oi->name_len == ti->name_len && memcmp(oi->name, ti->name, ti->name_len) == 0) {
                *dup_idx = ent - 1;
                return -1;
            }
        }
        h++;
    }
}

int nn_st_open(nn_st_index_t *ix, const char *path, char *err, size_t errsz) {
    unsigned char lenbuf[8];
    uint64_t header_len;
    unsigned char *hdr = NULL;
    jl_cursor c;
    int failed = 0;
    size_t cap = 0;

    memset(ix, 0, sizeof *ix);
    ix->fd = -1;
    if (errsz) err[0] = '\0';

    ix->fd = open(path, O_RDONLY);
    if (ix->fd < 0) {
        err_append(err, errsz, "cannot open '%s': %s", path, strerror(errno));
        return -1;
    }
    {
        struct stat sb;
        if (fstat(ix->fd, &sb) != 0) {
            err_append(err, errsz, "fstat '%s': %s", path, strerror(errno));
            nn_st_close(ix);
            return -1;
        }
        ix->file_size = (uint64_t)sb.st_size;
    }

    /* 8-byte little-endian header length */
    if (ix_pread(ix, lenbuf, 8, 0) != 8) {
        err_append(err, errsz, "'%s': too small for safetensors (need 8-byte header length)",
                   path);
        nn_st_close(ix);
        return -1;
    }
    header_len = (uint64_t)lenbuf[0]
               | ((uint64_t)lenbuf[1] << 8)
               | ((uint64_t)lenbuf[2] << 16)
               | ((uint64_t)lenbuf[3] << 24)
               | ((uint64_t)lenbuf[4] << 32)
               | ((uint64_t)lenbuf[5] << 40)
               | ((uint64_t)lenbuf[6] << 48)
               | ((uint64_t)lenbuf[7] << 56);
    ix->data_start = 8u + header_len;
    if (header_len == 0 || header_len > NN_ST_MAX_HEADER_BYTES || ix->data_start > ix->file_size) {
        err_append(err, errsz, "'%s': implausible header length %llu (file has %llu bytes)",
                   path, (unsigned long long)header_len, (unsigned long long)ix->file_size);
        nn_st_close(ix);
        return -1;
    }
    hdr = malloc((size_t)header_len + 1);
    if (!hdr) {
        err_append(err, errsz, "out of memory reading %llu-byte header",
                   (unsigned long long)header_len);
        nn_st_close(ix);
        return -1;
    }
    /* name arena grows with realloc; store OFFSETS during parse and only
     * materialize pointers afterwards, or earlier entries dangle. */
    uint32_t *name_offs = NULL;
    if (ix_pread(ix, hdr, (size_t)header_len, 8) != (ssize_t)header_len) {
        err_append(err, errsz, "'%s': short header read (%llu claimed, file truncated?)",
                   path, (unsigned long long)header_len);
        free(hdr);
        nn_st_close(ix);
        return -1;
    }
    hdr[header_len] = 0; /* sentinel for defensive scanning */

    c.p = (const char *)hdr;
    c.end = (const char *)hdr + header_len;

    if (jl_expect(&c, '{') != 0) {
        err_append(err, errsz, "'%s': header does not start with '{'", path);
        free(hdr);
        nn_st_close(ix);
        return -1;
    }

    /* single parse pass: infos grow in an array, names append to an arena */
    for (;;) {
        char namebuf[NN_ST_NAME_MAX + 1];
        size_t name_len = 0;
        int ch = jl_peek(&c);

        if (ch == '}') { c.p++; break; }
        if (ch < 0) { err_append(err, errsz, "unterminated header object"); failed = 1; break; }
        if (!ix->info || ix->n_tensors == cap) { /* placeholder to keep loop shape */ }

        if (jl_parse_string(&c, namebuf, sizeof namebuf, &name_len) != 0) {
            err_append(err, errsz, "bad tensor name token at offset %ld", (long)(c.p - (const char *)hdr));
            failed = 1;
            break;
        }
        if (strcmp(namebuf, "__metadata__") == 0) {
            if (jl_expect(&c, ':') != 0 || jl_skip_value(&c) != 0) {
                err_append(err, errsz, "malformed __metadata__ value");
                failed = 1;
                break;
            }
        } else {
            /* tensor entry: {"dtype": "...", "shape": [...], "data_offsets": [b,e]} */
            int have_dtype = 0, have_shape = 0, have_off = 0;
            nn_dtype_t dtype = NN_DTYPE_UNKNOWN;
            int64_t shape[NN_ST_MAX_DIM];
            uint8_t ndim = 0;
            int64_t b = -1, e = -1;
            int entry_bad = 0;

            if (jl_expect(&c, ':') != 0 || jl_expect(&c, '{') != 0) {
                err_append(err, errsz, "'%s': tensor '%s' is not an object", path, namebuf);
                failed = 1;
                break;
            }
            for (;;) {
                int fch = jl_peek(&c);
                if (fch == '}') { c.p++; break; }
                if (fch < 0) { err_append(err, errsz, "tensor '%s': unterminated object", namebuf); entry_bad = 1; break; }
                {
                    char field[128];
                    size_t flen = 0;
                    if (jl_parse_string(&c, field, sizeof field, &flen) != 0) {
                        err_append(err, errsz, "tensor '%s': bad field name", namebuf);
                        entry_bad = 1;
                        break;
                    }
                    if (jl_expect(&c, ':') != 0) { err_append(err, errsz, "tensor '%s': expected ':' after '%s'", namebuf, field); entry_bad = 1; break; }
                    if (strcmp(field, "dtype") == 0) {
                        char dbuf[32];
                        size_t dlen = 0;
                        if (have_dtype) { err_append(err, errsz, "tensor '%s': duplicate dtype", namebuf); entry_bad = 1; break; }
                        if (jl_parse_string(&c, dbuf, sizeof dbuf, &dlen) != 0) {
                            err_append(err, errsz, "tensor '%s': bad dtype string", namebuf);
                            entry_bad = 1;
                            break;
                        }
                        if (nn_dtype_from_str(dbuf, dlen, &dtype) != 0) {
                            err_append(err, errsz, "tensor '%s': unknown dtype '%.*s'", namebuf, (int)dlen, dbuf);
                            entry_bad = 1;
                            /* still need to consume nothing; string was consumed */
                        } else {
                            have_dtype = 1;
                        }
                    } else if (strcmp(field, "shape") == 0) {
                        int ac;
                        if (have_shape) { err_append(err, errsz, "tensor '%s': duplicate shape", namebuf); entry_bad = 1; break; }
                        if (jl_expect(&c, '[') != 0) { err_append(err, errsz, "tensor '%s': shape not an array", namebuf); entry_bad = 1; break; }
                        ac = 0;
                        for (;;) {
                            int sc = jl_peek(&c);
                            if (sc == ']') { c.p++; break; }
                            if (sc < 0) { err_append(err, errsz, "tensor '%s': unterminated shape", namebuf); entry_bad = 1; break; }
                            if (ac > 0 && jl_expect(&c, ',') != 0) { err_append(err, errsz, "tensor '%s': missing ',' in shape", namebuf); entry_bad = 1; break; }
                            {
                                int64_t dim;
                                if (jl_parse_i64(&c, &dim) != 0 || dim < 0) {
                                    err_append(err, errsz, "tensor '%s': shape dims must be non-negative integers", namebuf);
                                    entry_bad = 1;
                                    break;
                                }
                                if (ac >= NN_ST_MAX_DIM) {
                                    err_append(err, errsz, "tensor '%s': rank %d exceeds supported %d",
                                               namebuf, ac + 1, NN_ST_MAX_DIM);
                                    entry_bad = 1;
                                    break;
                                }
                                shape[ac++] = dim;
                            }
                        }
                        if (entry_bad) break;
                        ndim = (uint8_t)ac;
                        have_shape = 1;
                    } else if (strcmp(field, "data_offsets") == 0) {
                        int64_t v0, v1;
                        if (have_off) { err_append(err, errsz, "tensor '%s': duplicate data_offsets", namebuf); entry_bad = 1; break; }
                        if (jl_expect(&c, '[') != 0 || jl_parse_i64(&c, &v0) != 0 ||
                            jl_expect(&c, ',') != 0 || jl_parse_i64(&c, &v1) != 0 ||
                            jl_expect(&c, ']') != 0) {
                            err_append(err, errsz, "tensor '%s': data_offsets must be [begin,end] integers", namebuf);
                            entry_bad = 1;
                            break;
                        }
                        b = v0; e = v1;
                        have_off = 1;
                    } else {
                        /* tolerate-and-skip unknown per-tensor fields */
                        if (jl_skip_value(&c) != 0) { err_append(err, errsz, "tensor '%s': malformed field '%s'", namebuf, field); entry_bad = 1; break; }
                    }
                }
                {
                    int sep = jl_peek(&c);
                    if (sep == ',') { c.p++; continue; }
                    if (sep == '}') { c.p++; break; }
                    err_append(err, errsz, "tensor '%s': expected ',' or '}' in object", namebuf);
                    entry_bad = 1;
                    break;
                }
            }
            if (failed) break;
            if (entry_bad) {
                failed = 1;
                continue; /* keep scanning so ONE run lists every problem */
            }
            /* refuse-to-guess: all three fields REQUIRED */
            if (!have_dtype || !have_shape || !have_off) {
                err_append(err, errsz, "tensor '%s' missing:", namebuf);
                if (!have_dtype) err_append(err, errsz, " dtype");
                if (!have_shape) err_append(err, errsz, " shape");
                if (!have_off)   err_append(err, errsz, " data_offsets");
                err_append(err, errsz, ";");
                failed = 1;
                continue;
            }
            {
                const uint64_t itemsize = nn_dtype_size(dtype);
                uint64_t prod = 1;
                int di;
                int over = 0;
                for (di = 0; di < ndim; di++) {
                    if (shape[di] != 0 && prod > (uint64_t)INT64_MAX / (uint64_t)shape[di]) { over = 1; break; }
                    prod *= (uint64_t)shape[di];
                }
                if (!over && prod > UINT64_MAX / (itemsize ? itemsize : 1)) over = 1;
                if (over) {
                    err_append(err, errsz, "tensor '%s': byte size overflows", namebuf);
                    failed = 1;
                    continue;
                }
                {
                    const uint64_t nbytes = prod * (itemsize ? itemsize : 1);
                    if ((uint64_t)e < (uint64_t)b) {
                        err_append(err, errsz, "tensor '%s': data_offsets reversed [%lld,%lld]", namebuf, (long long)b, (long long)e);
                        failed = 1;
                        continue;
                    }
                    if ((uint64_t)(e - b) != nbytes) {
                        err_append(err, errsz, "tensor '%s': offsets span %lld bytes but shape needs %llu",
                                   namebuf, (long long)(e - b), (unsigned long long)nbytes);
                        failed = 1;
                        continue;
                    }
                    if (ix->data_start + (uint64_t)e > ix->file_size) {
                        err_append(err, errsz, "tensor '%s': data end (%lld) beyond file (%llu)",
                                   namebuf, (long long)(ix->data_start + (uint64_t)e),
                                   (unsigned long long)ix->file_size);
                        failed = 1;
                        continue;
                    }
                }
            }
            /* store */
            if (ix->n_tensors == cap) {
                size_t ncap = cap ? cap * 2 : 256;
                nn_tensor_info_t *ni = realloc(ix->info, ncap * sizeof *ni);
                uint32_t *no = realloc(name_offs, ncap * sizeof *no);
                if (!ni || !no) {
                    free(ni); free(no);
                    err_append(err, errsz, "out of memory indexing tensors");
                    failed = 1;
                    break;
                }
                ix->info = ni;
                name_offs = no;
                cap = ncap;
            }
            {
                nn_tensor_info_t *ti = &ix->info[ix->n_tensors];
                char *nd = realloc(ix->names, ix->names_cap + name_len + 1);
                if (!nd) { err_append(err, errsz, "out of memory storing names"); failed = 1; break; }
                ix->names = nd;
                memcpy(ix->names + ix->names_cap, namebuf, name_len);
                name_offs[ix->n_tensors] = (uint32_t)ix->names_cap;  /* fix up later */
                ix->names_cap += name_len + 1;
                ix->names[ix->names_cap - 1] = '\0';
                ti->name = NULL;  /* materialized after all reallocation */
                ti->name_len = (uint32_t)name_len;
                ti->dtype = dtype;
                ti->ndim = ndim;
                memcpy(ti->shape, shape, sizeof shape);
                ti->abs_off = ix->data_start + (uint64_t)b;
                ti->nbytes = (uint64_t)((e - b) < 0 ? 0 : (e - b));
                ix->n_tensors++;
            }
        }

        if (failed) break;
        {
            int sep = jl_peek(&c);
            if (sep == ',') { c.p++; continue; }
            if (sep == '}') { c.p++; break; }
            if (sep < 0)
                err_append(err, errsz, "unterminated header object");
            else
                err_append(err, errsz, "expected ',' or '}' at header offset %ld",
                           (long)(c.p - (const char *)hdr));
            failed = 1;
            break;
        }
    }

    if (!failed) {
        /* optional whitespace padding after the closing brace (spec allows) */
        while (c.p < c.end) {
            const char pc = *c.p;
            if (pc == ' ' || pc == '\t' || pc == '\n' || pc == '\r') c.p++;
            else { err_append(err, errsz, "trailing garbage after header object"); failed = 1; break; }
        }
    }

    /* names arena is final now: materialize stable pointers */
    if (!failed) {
        size_t k;
        for (k = 0; k < ix->n_tensors; k++)
            ix->info[k].name = ix->names + name_offs[k];
    }
    free(name_offs);

    if (!failed && ix->n_tensors > 0) {
        /* build lookup table: capacity = pow2 >= 2*n for load factor <= 0.5 */
        size_t nslots = 16;
        while (nslots < ix->n_tensors * 2) nslots <<= 1;
        ix->slots = calloc(nslots, sizeof *ix->slots);
        if (!ix->slots) {
            err_append(err, errsz, "out of memory building lookup table");
            failed = 1;
        } else {
            uint32_t k;
            ix->slot_mask = (uint32_t)(nslots - 1);
            for (k = 0; k < ix->n_tensors && !failed; k++) {
                uint32_t dup;
                if (slot_insert(ix, k, &dup) != 0) {
                    err_append(err, errsz, "duplicate tensor name '%s' (also at index %u)",
                               ix->info[k].name, dup);
                    failed = 1;
                }
            }
        }
    }

    free(hdr);
    if (failed) {
        nn_st_close(ix);
        return -1;
    }
    return 0;
}