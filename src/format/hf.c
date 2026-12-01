#include "format/hf.h"

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "format/fail.h"
#include "format/json_walk.h"
#include "format/sha256.h"
#include "nomnom/nomnom.h"

#define HF_READ_MAX (64ul << 20)

static char *path_join(const char *dir, const char *file) {
    const size_t nd = strlen(dir), nf = strlen(file);
    if (nd > SIZE_MAX - nf - 2) return NULL;
    char *path = malloc(nd + nf + 2);
    if (path) snprintf(path, nd + nf + 2, "%s/%s", dir, file);
    return path;
}

static char *read_small(const char *path, size_t *len, int *missing, int *rc, char *err, size_t errlen) {
    *missing = 0;
    *rc = NN_E_IO;
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        *missing = errno == ENOENT || errno == ENOTDIR;
        nn_fmt_fail(err, errlen, "%s: %s", path, strerror(errno));
        return NULL;
    }
    char *buf = NULL;
    long n = -1;
    if (fseek(fp, 0, SEEK_END) != 0 || (n = ftell(fp)) < 0 || fseek(fp, 0, SEEK_SET) != 0) {
        nn_fmt_fail(err, errlen, "%s: cannot determine the file size", path);
    } else if ((unsigned long)n >= HF_READ_MAX) {
        *rc = NN_E_FORMAT;
        nn_fmt_fail(err, errlen, "%s: larger than the %lu-byte limit", path, HF_READ_MAX);
    } else if (!(buf = malloc((size_t)n + 1))) {
        nn_fmt_fail(err, errlen, "out of memory");
    } else if (fread(buf, 1, (size_t)n, fp) != (size_t)n) {
        nn_fmt_fail(err, errlen, "%s: cannot read the file", path);
        free(buf);
        buf = NULL;
    } else {
        buf[n] = 0;
        *len = (size_t)n;
    }
    fclose(fp);
    return buf;
}

typedef struct {
    nn_config_t *cfg;
    uint64_t seen;
    unsigned sections;
} cfgp_t;

static int set_field(cfgp_t *p, jl_cursor *c, const char *key, int *handled, char *err, size_t errlen) {
    *handled = 0;
    for (int i = 0; i < nn_n_config_fields; i++) {
        const nn_config_field_t *fd = &nn_config_fields[i];
        if (strcmp(fd->key, key) != 0) continue;
        *handled = 1;
        if (p->seen & (1ull << i)) return nn_fmt_fail(err, errlen, "%s given twice", key);
        p->seen |= 1ull << i;
        char *dst = (char *)p->cfg + fd->off;
        if (fd->is_f64) {
            double v;
            if (jw_f64(c, &v) != 0) return nn_fmt_fail(err, errlen, "%s is not a number", key);
            memcpy(dst, &v, sizeof v);
        } else {
            int64_t v;
            if (jl_parse_i64(c, &v) != 0) return nn_fmt_fail(err, errlen, "%s is not an integer", key);
            memcpy(dst, &v, sizeof v);
        }
        return 0;
    }
    return 0;
}

static int skip_unhandled(jl_cursor *c, int handled, const char *key, char *err, size_t errlen) {
    if (handled || jl_skip_value(c) == 0) return 0;
    return nn_fmt_fail(err, errlen, "malformed value for %s", key);
}

static int loop_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    char name[JW_KEY_MAX + 8];
    int handled;
    snprintf(name, sizeof name, "loop_%s", key);
    if (set_field(ctx, c, name, &handled, err, errlen) != 0) return -1;
    return skip_unhandled(c, handled, key, err, errlen);
}

static int text_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    cfgp_t *p = ctx;
    if (strcmp(key, "loop_config") == 0) {
        if (p->sections & 2) return nn_fmt_fail(err, errlen, "loop_config given twice");
        p->sections |= 2;
        return jw_object(c, loop_member, ctx, err, errlen);
    }
    int handled;
    if (set_field(ctx, c, key, &handled, err, errlen) != 0) return -1;
    return skip_unhandled(c, handled, key, err, errlen);
}

static int config_top_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    cfgp_t *p = ctx;
    if (strcmp(key, "text_config") == 0) {
        if (p->sections & 1) return nn_fmt_fail(err, errlen, "text_config given twice");
        p->sections |= 1;
        return jw_object(c, text_member, ctx, err, errlen);
    }
    int handled = 0;
    if (strcmp(key, "eos_token_id") == 0 && set_field(ctx, c, key, &handled, err, errlen) != 0) return -1;
    return skip_unhandled(c, handled, key, err, errlen);
}

static int parse_config(nn_config_t *cfg, const char *buf, size_t len, char *err, size_t errlen) {
    memset(cfg, 0, sizeof *cfg);
    cfgp_t p = {.cfg = cfg};
    jl_cursor c = {buf, buf + len};
    int rc = jw_object(&c, config_top_member, &p, err, errlen);
    if (rc == 0 && jl_peek(&c) != -1) rc = nn_fmt_fail(err, errlen, "trailing bytes after the object");
    for (int i = 0; rc == 0 && i < nn_n_config_fields; i++)
        if (!(p.seen & (1ull << i))) rc = nn_fmt_fail(err, errlen, "lacks %s", nn_config_fields[i].key);
    if (rc == 0) rc = nn_config_check(cfg, err, errlen);
    return rc;
}

static char *config_read(nn_config_t *cfg, const char *dir, size_t *len, int *rc, char *err, size_t errlen) {
    char *path = path_join(dir, "config.json");
    if (!path) {
        *rc = NN_E_IO;
        nn_fmt_fail(err, errlen, "out of memory");
        return NULL;
    }
    int missing;
    char *buf = read_small(path, len, &missing, rc, err, errlen);
    free(path);
    if (!buf) return NULL;
    char msg[512];
    if (parse_config(cfg, buf, *len, msg, sizeof msg) != 0) {
        nn_fmt_fail(err, errlen, "%s/config.json: %s", dir, msg);
        free(buf);
        *rc = NN_E_FORMAT;
        return NULL;
    }
    return buf;
}

int hf_config_load(nn_config_t *cfg, const char *dir, char *err, size_t errlen) {
    size_t len;
    int rc = NN_OK;
    char *buf = config_read(cfg, dir, &len, &rc, err, errlen);
    free(buf);
    return buf ? NN_OK : rc;
}

typedef struct {
    char *tensor;
    int shard;
} idx_entry_t;

typedef struct {
    char names[HF_MAX_SHARDS][256];
    int n_shards;
    idx_entry_t *entries;
    int n_entries, cap_entries;
    int weight_map_seen;
} idx_t;

static void idx_clear(idx_t *idx) {
    for (int i = 0; i < idx->n_entries; i++) free(idx->entries[i].tensor);
    free(idx->entries);
    memset(idx, 0, sizeof *idx);
}

static int shard_name_ok(const char *file) { return file[0] && !strchr(file, '/') && !strstr(file, ".."); }

static int shard_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    idx_t *idx = ctx;
    char file[256];
    if (jw_string(c, file, sizeof file) != 0 || !shard_name_ok(file))
        return nn_fmt_fail(err, errlen, "weight_map[%s] is not a plain file name", key);
    int shard = -1;
    for (int i = 0; i < idx->n_shards; i++)
        if (strcmp(idx->names[i], file) == 0) shard = i;
    if (shard < 0) {
        if (idx->n_shards == HF_MAX_SHARDS) return nn_fmt_fail(err, errlen, "more than %d shards", HF_MAX_SHARDS);
        shard = idx->n_shards++;
        snprintf(idx->names[shard], sizeof idx->names[shard], "%s", file);
    }
    if (idx->n_entries == idx->cap_entries) {
        const int cap = idx->cap_entries ? idx->cap_entries * 2 : 256;
        idx_entry_t *ne = realloc(idx->entries, (size_t)cap * sizeof *ne);
        if (!ne) return nn_fmt_fail(err, errlen, "out of memory");
        idx->entries = ne;
        idx->cap_entries = cap;
    }
    idx_entry_t *e = &idx->entries[idx->n_entries];
    e->tensor = strdup(key);
    e->shard = shard;
    if (!e->tensor) return nn_fmt_fail(err, errlen, "out of memory");
    idx->n_entries++;
    return 0;
}

static int index_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    idx_t *idx = ctx;
    if (strcmp(key, "weight_map") == 0) {
        if (idx->weight_map_seen) return nn_fmt_fail(err, errlen, "weight_map given twice");
        idx->weight_map_seen = 1;
        return jw_object(c, shard_member, ctx, err, errlen);
    }
    return jl_skip_value(c) == 0 ? 0 : nn_fmt_fail(err, errlen, "malformed value for %s", key);
}

static int by_index_tensor(const void *a, const void *b) {
    return strcmp(((const idx_entry_t *)a)->tensor, ((const idx_entry_t *)b)->tensor);
}

static int parse_index(idx_t *idx, const char *buf, size_t len, char *err, size_t errlen) {
    jl_cursor c = {buf, buf + len};
    int rc = jw_object(&c, index_member, idx, err, errlen);
    if (rc == 0 && jl_peek(&c) != -1) rc = nn_fmt_fail(err, errlen, "trailing bytes after the index object");
    if (rc == 0 && (!idx->weight_map_seen || idx->n_entries == 0))
        rc = nn_fmt_fail(err, errlen, "empty or missing weight_map");
    if (rc == 0) {
        qsort(idx->entries, (size_t)idx->n_entries, sizeof *idx->entries, by_index_tensor);
        for (int i = 1; i < idx->n_entries; i++)
            if (strcmp(idx->entries[i - 1].tensor, idx->entries[i].tensor) == 0) {
                rc = nn_fmt_fail(err, errlen, "weight_map names %s twice", idx->entries[i].tensor);
                break;
            }
    }
    return rc;
}

typedef struct {
    uint64_t off, end, nbytes;
    const char *name;
} span_t;

static int by_span_offset(const void *a, const void *b) {
    const uint64_t x = ((const span_t *)a)->off, y = ((const span_t *)b)->off;
    return (x > y) - (x < y);
}

static int check_disjoint(const st_file_t *st, const char *shard, char *err, size_t errlen) {
    span_t *spans = calloc((size_t)st->n_tensors + 1, sizeof *spans);
    if (!spans) return nn_fmt_fail(err, errlen, "out of memory");
    for (int i = 0; i < st->n_tensors; i++) {
        spans[i].off = st->tensors[i].offset;
        spans[i].nbytes = st->tensors[i].nbytes;
        spans[i].end = st->tensors[i].offset + st->tensors[i].nbytes;
        spans[i].name = st->tensors[i].name;
    }
    qsort(spans, (size_t)st->n_tensors, sizeof *spans, by_span_offset);
    uint64_t end = 0;
    const char *end_name = NULL;
    int rc = 0;
    for (int i = 0; rc == 0 && i < st->n_tensors; i++) {
        if (!spans[i].nbytes) continue;
        if (end_name && spans[i].off < end)
            rc = nn_fmt_fail(err, errlen, "%s: tensors %s and %s overlap", shard, end_name, spans[i].name);
        if (spans[i].end > end) {
            end = spans[i].end;
            end_name = spans[i].name;
        }
    }
    free(spans);
    return rc;
}

static int by_tensor_name(const void *a, const void *b) {
    return strcmp(((const hf_tensor_t *)a)->name, ((const hf_tensor_t *)b)->name);
}

static uint64_t le64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= (uint64_t)p[i] << (8 * i);
    return v;
}

static int collect_tensors(hf_model_t *m, const idx_t *idx, char *err, size_t errlen) {
    int total = 0;
    for (int i = 0; i < m->n_shards; i++) {
        if (m->shards[i].st->n_tensors > INT_MAX - total) return nn_fmt_fail(err, errlen, "too many tensors");
        total += m->shards[i].st->n_tensors;
    }
    m->tensors = calloc((size_t)total + 1, sizeof *m->tensors);
    if (!m->tensors) return nn_fmt_fail(err, errlen, "out of memory");
    int n = 0;
    for (int i = 0; i < m->n_shards; i++) {
        st_file_t *st = m->shards[i].st;
        for (int j = 0; j < st->n_tensors; j++) {
            const st_tensor_t *s = &st->tensors[j];
            if (s->offset > (uint64_t)st->size || s->nbytes > (uint64_t)st->size - s->offset)
                return nn_fmt_fail(err, errlen, "%s: %s lies outside its shard", idx->names[i], s->name);
            hf_tensor_t *t = &m->tensors[n++];
            t->name = s->name;
            t->dtype = s->dtype;
            t->ndim = s->ndim;
            memcpy(t->shape, s->shape, sizeof t->shape);
            t->shard_index = i;
            t->offset = s->offset;
            t->nbytes = s->nbytes;
            t->data = st->map + (size_t)s->offset;
        }
    }
    m->n_tensors = n;
    if (n) qsort(m->tensors, (size_t)n, sizeof *m->tensors, by_tensor_name);
    for (int i = 1; i < n; i++)
        if (strcmp(m->tensors[i - 1].name, m->tensors[i].name) == 0)
            return nn_fmt_fail(err, errlen, "duplicate tensor name %s across shards", m->tensors[i].name);
    return 0;
}

void hf_close(hf_model_t *m) {
    if (!m) return;
    for (int i = 0; i < m->n_shards; i++) {
        st_close(m->shards[i].st);
        free(m->shards[i].path);
    }
    free(m->shards);
    free(m->tensors);
    free(m);
}

int hf_open(hf_model_t **out, const char *dir, char *err, size_t errlen) {
    *out = NULL;
    hf_model_t *m = calloc(1, sizeof *m);
    if (!m) return nn_fmt_fail(err, errlen, "out of memory"), NN_E_IO;
    idx_t idx = {0};
    char *cfgbuf = NULL, *idxbuf = NULL;
    int rc = NN_E_FORMAT;

    size_t cfglen = 0;
    if (!(cfgbuf = config_read(&m->cfg, dir, &cfglen, &rc, err, errlen))) goto done;

    char *path = path_join(dir, "model.safetensors.index.json");
    if (!path) {
        nn_fmt_fail(err, errlen, "out of memory");
        rc = NN_E_IO;
        goto done;
    }
    size_t idxlen = 0;
    int missing, read_rc;
    char msg[512];
    idxbuf = read_small(path, &idxlen, &missing, &read_rc, msg, sizeof msg);
    free(path);
    if (idxbuf) {
        if (parse_index(&idx, idxbuf, idxlen, msg, sizeof msg) != 0) {
            nn_fmt_fail(err, errlen, "%s/model.safetensors.index.json: %s", dir, msg);
            goto done;
        }
    } else if (!missing) {
        nn_fmt_fail(err, errlen, "%s", msg);
        rc = read_rc;
        goto done;
    } else {
        idx.n_shards = 1;
        snprintf(idx.names[0], sizeof idx.names[0], "model.safetensors");
    }

    m->shards = calloc((size_t)idx.n_shards, sizeof *m->shards);
    if (!m->shards) {
        nn_fmt_fail(err, errlen, "out of memory");
        rc = NN_E_IO;
        goto done;
    }
    m->n_shards = idx.n_shards;
    for (int i = 0; i < idx.n_shards; i++) {
        path = path_join(dir, idx.names[i]);
        if (!path) {
            nn_fmt_fail(err, errlen, "out of memory");
            rc = NN_E_IO;
            goto done;
        }
        rc = st_open(&m->shards[i].st, path, err, errlen);
        if (rc != NN_OK) {
            free(path);
            goto done;
        }
        m->shards[i].path = path;
        m->shards[i].map = m->shards[i].st->map;
        m->shards[i].size = m->shards[i].st->size;
    }

    for (int i = 0; i < idx.n_entries; i++) {
        const idx_entry_t *e = &idx.entries[i];
        if (!st_find(m->shards[e->shard].st, e->tensor)) {
            nn_fmt_fail(err, errlen, "%s: weight_map tensor %s is absent from %s", dir, e->tensor, idx.names[e->shard]);
            rc = NN_E_FORMAT;
            goto done;
        }
    }
    for (int i = 0; i < m->n_shards; i++)
        if (check_disjoint(m->shards[i].st, idx.names[i], msg, sizeof msg) != 0) {
            nn_fmt_fail(err, errlen, "%s", msg);
            rc = NN_E_FORMAT;
            goto done;
        }
    if (collect_tensors(m, &idx, msg, sizeof msg) != 0) {
        nn_fmt_fail(err, errlen, "%s", msg);
        rc = NN_E_FORMAT;
        goto done;
    }

    nn_sha256_t sha;
    nn_sha256_init(&sha);
    nn_sha256_update(&sha, cfgbuf, cfglen);
    m->total_bytes = 0;
    for (int i = 0; i < m->n_shards; i++) {
        const hf_shard_t *s = &m->shards[i];
        if ((uint64_t)s->size > UINT64_MAX - m->total_bytes) {
            nn_fmt_fail(err, errlen, "%s: shard sizes overflow", dir);
            rc = NN_E_FORMAT;
            goto done;
        }
        m->total_bytes += (uint64_t)s->size;
        const uint64_t hlen = s->size >= 8 ? le64(s->map) : 0;
        if (s->size < 8 || hlen > (uint64_t)s->size - 8 || hlen > SIZE_MAX - 8) {
            nn_fmt_fail(err, errlen, "%s: bad safetensors header length", idx.names[i]);
            rc = NN_E_FORMAT;
            goto done;
        }
        nn_sha256_update(&sha, s->map, 8 + (size_t)hlen);
    }
    nn_sha256_final(&sha, m->identity);
    *out = m;
    rc = NN_OK;

done:
    free(cfgbuf);
    free(idxbuf);
    idx_clear(&idx);
    if (rc != NN_OK) hf_close(m);
    return rc;
}

const hf_tensor_t *hf_find(const hf_model_t *m, const char *name) {
    if (m->n_tensors == 0) return NULL;
    const hf_tensor_t key = {.name = name};
    return bsearch(&key, m->tensors, (size_t)m->n_tensors, sizeof key, by_tensor_name);
}
