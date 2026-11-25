#include "format/nnq.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "format/fail.h"
#include "format/json_walk.h"
#include "format/map.h"
#include "format/sha256.h"
#include "nomnom/nomnom.h"

#define NNQ_HEADER_MAX (64ull << 20)
#define CFG_INT_MAX (1ll << 24)

#define FIELD(name, is_f64) {#name, offsetof(nnq_config_t, name), is_f64}
const nnq_config_field_t nnq_config_fields[] = {
    FIELD(hidden_size, 0),
    FIELD(num_hidden_layers, 0),
    FIELD(num_attention_heads, 0),
    FIELD(num_key_value_heads, 0),
    FIELD(head_dim, 0),
    FIELD(d_rel, 0),
    FIELD(rel_extent, 0),
    FIELD(sliding_window_size, 0),
    FIELD(log_scaling_n_floor, 0),
    FIELD(log_scaling_alpha, 1),
    FIELD(rms_norm_eps, 1),
    FIELD(qk_l2_clip_threshold, 1),
    FIELD(rel_l2_clip_threshold, 1),
    FIELD(sconv_kernel_size, 0),
    FIELD(n_layers_per_attn_res_block, 0),
    FIELD(n_routed_experts, 0),
    FIELD(num_experts_per_tok, 0),
    FIELD(intermediate_size, 0),
    FIELD(mlp_gate_softcap, 1),
    FIELD(mlp_up_softcap, 1),
    FIELD(route_scale, 1),
    FIELD(vocab_size, 0),
    FIELD(unpadded_vocab_size, 0),
    FIELD(final_logit_softcapping, 1),
    FIELD(eos_token_id, 0),
    FIELD(loop_core_start, 0),
    FIELD(loop_core_end, 0),
    FIELD(loop_num_passes, 0),
    FIELD(loop_gate_rank, 0),
};
#undef FIELD
const int nnq_n_config_fields = (int)(sizeof nnq_config_fields / sizeof nnq_config_fields[0]);

int nnq_config_check(const nnq_config_t *c, char *err, size_t errlen) {
    for (int i = 0; i < nnq_n_config_fields; i++) {
        const nnq_config_field_t *fd = &nnq_config_fields[i];
        const char *p = (const char *)c + fd->off;
        if (fd->is_f64) {
            double v;
            memcpy(&v, p, sizeof v);
            if (!isfinite(v)) return nn_fmt_fail(err, errlen, "config %s is not finite", fd->key);
            continue;
        }
        int64_t v;
        memcpy(&v, p, sizeof v);
        const int64_t lo =
            fd->off == offsetof(nnq_config_t, loop_core_start) || fd->off == offsetof(nnq_config_t, eos_token_id) ? 0
                                                                                                                  : 1;
        if (v < lo || v > CFG_INT_MAX)
            return nn_fmt_fail(err, errlen, "config %s = %lld out of range [%lld, %lld]", fd->key, (long long)v,
                               (long long)lo, (long long)CFG_INT_MAX);
    }
    if (c->loop_core_end <= c->loop_core_start || c->loop_core_end > c->num_hidden_layers)
        return nn_fmt_fail(err, errlen, "loop core [%lld, %lld) does not fit in %lld layers",
                           (long long)c->loop_core_start, (long long)c->loop_core_end, (long long)c->num_hidden_layers);
    if (c->unpadded_vocab_size > c->vocab_size)
        return nn_fmt_fail(err, errlen, "unpadded_vocab_size exceeds vocab_size");
    if (c->num_attention_heads % c->num_key_value_heads)
        return nn_fmt_fail(err, errlen, "num_attention_heads is not a multiple of num_key_value_heads");
    if (c->num_experts_per_tok > c->n_routed_experts)
        return nn_fmt_fail(err, errlen, "num_experts_per_tok exceeds n_routed_experts");
    if (c->hidden_size % 32 || c->intermediate_size % 32)
        return nn_fmt_fail(err, errlen,
                           "hidden_size and intermediate_size must be multiples of the 32-wide scale blocks");
    return 0;
}

typedef struct {
    int64_t layer;
    char format[16];
    char factors[JW_KEY_MAX];
    nnq_experts_t x;
} xparse_t;

typedef struct {
    nnq_file_t *f;
    unsigned top_seen, seen, part_seen, experts_seen;
    uint64_t cfg_seen;
    int cap_t, cap_r, cap_x, n_x;
    xparse_t *xs;
    nnq_tensor_t *cur_t;
    nnq_region_t *cur_r;
    xparse_t *cur_x;
} hdr_t;

/* Marks bit in *seen; fails on a repeated key so no member can be parsed twice. */
static int take(unsigned *seen, unsigned bit, const char *key, char *err, size_t errlen) {
    if (*seen & bit) return nn_fmt_fail(err, errlen, "duplicate key \"%s\"", key);
    *seen |= bit;
    return 0;
}

static void *grow(void *p, int *cap, int n, size_t elem) {
    if (n < *cap) return p;
    const int nc = *cap ? *cap * 2 : 64;
    void *np = realloc(p, (size_t)nc * elem);
    if (np) *cap = nc;
    return np;
}

static int span2(jl_cursor *c, nnq_span_t *s) {
    uint64_t v[2];
    int n;
    if (jw_u64_array(c, v, 2, &n) != 0 || n != 2) return -1;
    s->off = v[0];
    s->nbytes = v[1];
    return 0;
}

static int config_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    hdr_t *h = ctx;
    for (int i = 0; i < nnq_n_config_fields; i++) {
        const nnq_config_field_t *fd = &nnq_config_fields[i];
        if (strcmp(fd->key, key) != 0) continue;
        if (h->cfg_seen & (1ull << i)) return nn_fmt_fail(err, errlen, "config: duplicate key \"%s\"", key);
        h->cfg_seen |= 1ull << i;
        char *p = (char *)&h->f->cfg + fd->off;
        if (fd->is_f64) {
            double v;
            if (jw_f64(c, &v) != 0) return nn_fmt_fail(err, errlen, "config %s: expected a number", key);
            memcpy(p, &v, sizeof v);
        } else {
            int64_t v;
            if (jl_parse_i64(c, &v) != 0) return nn_fmt_fail(err, errlen, "config %s: expected an integer", key);
            memcpy(p, &v, sizeof v);
        }
        return 0;
    }
    return jl_skip_value(c) == 0 ? 0 : nn_fmt_fail(err, errlen, "config: malformed value for \"%s\"", key);
}

static const char *const FORMATS[] = {NULL, "bf16", "f32", "nvfp4", "mxfp8", "u2h"};

static int format_parse(const char *name) {
    for (int i = NNQ_BF16; i <= NNQ_U2H; i++)
        if (strcmp(FORMATS[i], name) == 0) return i;
    return 0;
}

const char *nnq_format_name(int format) { return format >= NNQ_BF16 && format <= NNQ_U2H ? FORMATS[format] : "?"; }

/* Byte sizes of a tensor's data and scales parts for its format and shape; -1 if the shape does not fit the format. */
static int tensor_sizes(const nnq_tensor_t *t, uint64_t *data, uint64_t *scales) {
    *scales = 0;
    if (t->format == NNQ_BF16 || t->format == NNQ_F32)
        return st_shape_nbytes(t->format == NNQ_BF16 ? ST_BF16 : ST_F32, t->shape, t->ndim, data);
    const uint64_t blk = t->format == NNQ_MXFP8 ? 32 : 16;
    uint64_t n;
    if (t->ndim != 2 || (uint64_t)t->shape[1] % blk ||
        __builtin_mul_overflow((uint64_t)t->shape[0], (uint64_t)t->shape[1], &n))
        return -1;
    *data = t->format == NNQ_NVFP4 ? n / 2 : t->format == NNQ_MXFP8 ? n : n / 4;
    *scales = n / blk;
    return 0;
}

static int parts_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    hdr_t *h = ctx;
    const int k = strcmp(key, "data") == 0 ? 0 : strcmp(key, "scales") == 0 ? 1 : -1;
    if (k < 0)
        return nn_fmt_fail(err, errlen, "%s: unknown part \"%s\"", h->cur_t->name ? h->cur_t->name : "tensor", key);
    if (take(&h->part_seen, 1u << k, key, err, errlen) || span2(c, k ? &h->cur_t->scales : &h->cur_t->data))
        return nn_fmt_fail(err, errlen, "tensor part \"%s\" malformed or repeated", key);
    return 0;
}

static int tensor_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    hdr_t *h = ctx;
    nnq_tensor_t *t = h->cur_t;
    if (strcmp(key, "name") == 0) {
        char buf[JW_KEY_MAX];
        if (take(&h->seen, 1, key, err, errlen) || jw_string(c, buf, sizeof buf) != 0)
            return nn_fmt_fail(err, errlen, "tensor name malformed or repeated");
        if (!(t->name = strdup(buf))) return nn_fmt_fail(err, errlen, "out of memory");
    } else if (strcmp(key, "format") == 0) {
        char buf[32];
        if (take(&h->seen, 2, key, err, errlen) || jw_string(c, buf, sizeof buf) != 0 ||
            !(t->format = format_parse(buf)))
            return nn_fmt_fail(err, errlen, "tensor format malformed, repeated or unknown");
    } else if (strcmp(key, "shape") == 0) {
        uint64_t dims[ST_MAX_DIMS];
        if (take(&h->seen, 4, key, err, errlen) || jw_u64_array(c, dims, ST_MAX_DIMS, &t->ndim) != 0)
            return nn_fmt_fail(err, errlen, "tensor shape malformed or repeated");
        for (int i = 0; i < t->ndim; i++) {
            if (dims[i] == 0) return nn_fmt_fail(err, errlen, "tensor shape has a zero dimension");
            t->shape[i] = (int64_t)dims[i];
        }
    } else if (strcmp(key, "parts") == 0) {
        if (take(&h->seen, 8, key, err, errlen)) return -1;
        h->part_seen = 0;
        return jw_object(c, parts_member, h, err, errlen);
    } else if (strcmp(key, "factor") == 0) {
        double v;
        if (take(&h->seen, 16, key, err, errlen) || jw_f64(c, &v) != 0 || !isfinite((float)v) || !(v > 0))
            return nn_fmt_fail(err, errlen, "tensor factor malformed, repeated, not positive or out of f32 range");
        t->factor = (float)v;
    } else if (jl_skip_value(c) != 0) {
        return nn_fmt_fail(err, errlen, "tensor: malformed value for \"%s\"", key);
    }
    return 0;
}

static int tensor_item(jl_cursor *c, size_t idx, void *ctx, char *err, size_t errlen) {
    hdr_t *h = ctx;
    nnq_file_t *f = h->f;
    nnq_tensor_t *nt = grow(f->tensors, &h->cap_t, f->n_tensors, sizeof *nt);
    if (!nt) return nn_fmt_fail(err, errlen, "out of memory");
    f->tensors = nt;
    nnq_tensor_t *t = h->cur_t = &f->tensors[f->n_tensors++];
    memset(t, 0, sizeof *t);
    h->seen = h->part_seen = 0;
    if (jw_object(c, tensor_member, h, err, errlen) != 0) return -1;
    if ((h->seen & 15) != 15 || !(h->part_seen & 1))
        return nn_fmt_fail(err, errlen, "tensors[%zu] needs name, format, shape and a data part", idx);
    const int quantized = t->format == NNQ_NVFP4 || t->format == NNQ_MXFP8 || t->format == NNQ_U2H;
    if (!!(h->part_seen & 2) != quantized || !!(h->seen & 16) != (t->format == NNQ_NVFP4))
        return nn_fmt_fail(err, errlen, "%s: %s takes %s scales part and %s factor", t->name,
                           nnq_format_name(t->format), quantized ? "a" : "no", t->format == NNQ_NVFP4 ? "a" : "no");
    if (t->format == NNQ_U2H && (t->ndim != 2 || t->shape[1] % 32))
        return nn_fmt_fail(err, errlen, "%s: u2h shape must be 2-D with K %% 32 == 0", t->name);
    uint64_t data, scales;
    if (tensor_sizes(t, &data, &scales) != 0 || data != t->data.nbytes || scales != t->scales.nbytes)
        return nn_fmt_fail(err, errlen, "%s: part sizes do not match its %s shape", t->name,
                           nnq_format_name(t->format));
    return 0;
}

static int expert_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    hdr_t *h = ctx;
    xparse_t *xp = h->cur_x;
    static const char *const keys[] = {"layer",      "format",   "offset",    "stride", "w13_codes",
                                       "w13_scales", "w2_codes", "w2_scales", "factors"};
    int k = 0;
    while (k < 9 && strcmp(keys[k], key) != 0) k++;
    if (k == 9) return jl_skip_value(c) == 0 ? 0 : nn_fmt_fail(err, errlen, "experts: malformed value for \"%s\"", key);
    if (take(&h->seen, 1u << k, key, err, errlen)) return -1;
    nnq_span_t *spans[] = {&xp->x.w13_codes, &xp->x.w13_scales, &xp->x.w2_codes, &xp->x.w2_scales};
    uint64_t u = 0;
    int bad;
    switch (k) {
    case 0:
        bad = jw_u64(c, &u) || u > INT32_MAX;
        xp->layer = (int64_t)u;
        break;
    case 1: bad = jw_string(c, xp->format, sizeof xp->format); break;
    case 2: bad = jw_u64(c, &xp->x.offset); break;
    case 3: bad = jw_u64(c, &xp->x.stride); break;
    case 8: bad = jw_string(c, xp->factors, sizeof xp->factors); break;
    default: bad = span2(c, spans[k - 4]); break;
    }
    return bad ? nn_fmt_fail(err, errlen, "experts: malformed \"%s\"", key) : 0;
}

static int expert_item(jl_cursor *c, size_t idx, void *ctx, char *err, size_t errlen) {
    hdr_t *h = ctx;
    xparse_t *nx = grow(h->xs, &h->cap_x, h->n_x, sizeof *nx);
    if (!nx) return nn_fmt_fail(err, errlen, "out of memory");
    h->xs = nx;
    h->cur_x = &h->xs[h->n_x++];
    memset(h->cur_x, 0, sizeof *h->cur_x);
    h->seen = 0;
    if (jw_object(c, expert_member, h, err, errlen) != 0) return -1;
    if ((h->seen & 0xff) != 0xff)
        return nn_fmt_fail(err, errlen, "experts.layers[%zu] needs layer, format, offset, stride and the four spans",
                           idx);
    return 0;
}

static int experts_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    hdr_t *h = ctx;
    if (strcmp(key, "layers") == 0) {
        if (take(&h->experts_seen, 1, "experts.layers", err, errlen)) return -1;
        return jw_array(c, expert_item, ctx, err, errlen);
    }
    return jl_skip_value(c) == 0 ? 0 : nn_fmt_fail(err, errlen, "experts: malformed value for \"%s\"", key);
}

static int hex32(const char *s, uint8_t out[32]) {
    if (strlen(s) != 64) return -1;
    for (int i = 0; i < 64; i++) {
        const char ch = s[i];
        const int v = ch >= '0' && ch <= '9' ? ch - '0' : ch >= 'a' && ch <= 'f' ? ch - 'a' + 10 : -1;
        if (v < 0) return -1;
        out[i / 2] = (uint8_t)(i % 2 ? out[i / 2] | v : v << 4);
    }
    return 0;
}

static int region_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    hdr_t *h = ctx;
    nnq_region_t *r = h->cur_r;
    if (strcmp(key, "offset") == 0) {
        if (take(&h->seen, 1, key, err, errlen) || jw_u64(c, &r->offset))
            return nn_fmt_fail(err, errlen, "sha256: bad offset");
    } else if (strcmp(key, "nbytes") == 0) {
        if (take(&h->seen, 2, key, err, errlen) || jw_u64(c, &r->nbytes))
            return nn_fmt_fail(err, errlen, "sha256: bad nbytes");
    } else if (strcmp(key, "hex") == 0) {
        char buf[72];
        if (take(&h->seen, 4, key, err, errlen) || jw_string(c, buf, sizeof buf) || hex32(buf, r->sha256))
            return nn_fmt_fail(err, errlen, "sha256: hex must be 64 lowercase hex digits");
    } else if (jl_skip_value(c) != 0) {
        return nn_fmt_fail(err, errlen, "sha256: malformed value for \"%s\"", key);
    }
    return 0;
}

static int region_item(jl_cursor *c, size_t idx, void *ctx, char *err, size_t errlen) {
    hdr_t *h = ctx;
    nnq_file_t *f = h->f;
    nnq_region_t *nr = grow(f->regions, &h->cap_r, f->n_regions, sizeof *nr);
    if (!nr) return nn_fmt_fail(err, errlen, "out of memory");
    f->regions = nr;
    h->cur_r = &f->regions[f->n_regions++];
    memset(h->cur_r, 0, sizeof *h->cur_r);
    h->seen = 0;
    if (jw_object(c, region_member, h, err, errlen) != 0) return -1;
    if (h->seen != 7) return nn_fmt_fail(err, errlen, "sha256[%zu] needs offset, nbytes and hex", idx);
    return 0;
}

static int tok_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    hdr_t *h = ctx;
    if (strcmp(key, "offset") == 0) {
        if (take(&h->seen, 1, key, err, errlen) || jw_u64(c, &h->f->tok_offset))
            return nn_fmt_fail(err, errlen, "tokenizer: bad offset");
    } else if (strcmp(key, "nbytes") == 0) {
        if (take(&h->seen, 2, key, err, errlen) || jw_u64(c, &h->f->tok_nbytes))
            return nn_fmt_fail(err, errlen, "tokenizer: bad nbytes");
    } else if (jl_skip_value(c) != 0) {
        return nn_fmt_fail(err, errlen, "tokenizer: malformed value for \"%s\"", key);
    }
    return 0;
}

static int top_member(jl_cursor *c, const char *key, void *ctx, char *err, size_t errlen) {
    hdr_t *h = ctx;
    static const char *const keys[] = {"model", "config", "tensors", "experts", "sha256", "quant", "tokenizer"};
    int k = 0;
    while (k < 7 && strcmp(keys[k], key) != 0) k++;
    if (k == 7) return jl_skip_value(c) == 0 ? 0 : nn_fmt_fail(err, errlen, "malformed value for \"%s\"", key);
    if (take(&h->top_seen, 1u << k, key, err, errlen)) return -1;
    switch (k) {
    case 0: {
        char buf[64];
        if (jw_string(c, buf, sizeof buf) != 0 || strcmp(buf, NNQ_MODEL) != 0)
            return nn_fmt_fail(err, errlen, "model is not \"%s\"", NNQ_MODEL);
        return 0;
    }
    case 1: return jw_object(c, config_member, h, err, errlen);
    case 2: return jw_array(c, tensor_item, h, err, errlen);
    case 3: return jw_object(c, experts_member, h, err, errlen);
    case 4: return jw_array(c, region_item, h, err, errlen);
    case 5: {
        char buf[32];
        if (jw_string(c, buf, sizeof buf) != 0) return nn_fmt_fail(err, errlen, "quant is not a string");
        h->f->quant = strcmp(buf, "native") == 0 ? NNQ_QUANT_NATIVE : strcmp(buf, "q4") == 0 ? NNQ_QUANT_Q4 : 0;
        return h->f->quant ? 0 : nn_fmt_fail(err, errlen, "quant is not \"native\" or \"q4\"");
    }
    default:
        h->seen = 0;
        if (jw_object(c, tok_member, h, err, errlen) != 0) return -1;
        return h->seen == 3 ? 0 : nn_fmt_fail(err, errlen, "tokenizer needs offset and nbytes");
    }
}

/* Regions are sorted by offset and disjoint, so only the last one starting at or before off can hold it. */
static int covered(const nnq_file_t *f, uint64_t off, uint64_t n) {
    int lo = 0, hi = f->n_regions;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (f->regions[mid].offset <= off) lo = mid + 1;
        else hi = mid;
    }
    if (lo == 0) return 0;
    const nnq_region_t *r = &f->regions[lo - 1];
    return off - r->offset <= r->nbytes && n <= r->nbytes - (off - r->offset);
}

static int by_name(const void *a, const void *b) {
    return strcmp(((const nnq_tensor_t *)a)->name, ((const nnq_tensor_t *)b)->name);
}

static int by_offset(const void *a, const void *b) {
    const uint64_t x = ((const nnq_region_t *)a)->offset, y = ((const nnq_region_t *)b)->offset;
    return (x > y) - (x < y);
}

static int check_regions(nnq_file_t *f, uint64_t data_start, char *err, size_t errlen) {
    if (f->n_regions == 0) return nn_fmt_fail(err, errlen, "no sha256 regions");
    qsort(f->regions, (size_t)f->n_regions, sizeof *f->regions, by_offset);
    for (int i = 0; i < f->n_regions; i++) {
        const nnq_region_t *r = &f->regions[i];
        if (r->offset % NNQ_REGION_ALIGN || r->offset < data_start || r->nbytes == 0 || r->offset > f->size ||
            r->nbytes > f->size - r->offset)
            return nn_fmt_fail(err, errlen, "region [%llu, +%llu) is misaligned, empty, or outside the %zu-byte file",
                               (unsigned long long)r->offset, (unsigned long long)r->nbytes, f->size);
        if (i && f->regions[i - 1].offset + f->regions[i - 1].nbytes > r->offset)
            return nn_fmt_fail(err, errlen, "regions at %llu and %llu overlap",
                               (unsigned long long)f->regions[i - 1].offset, (unsigned long long)r->offset);
    }
    return 0;
}

static int check_tensors(nnq_file_t *f, char *err, size_t errlen) {
    if (f->n_tensors) qsort(f->tensors, (size_t)f->n_tensors, sizeof *f->tensors, by_name);
    for (int i = 0; i < f->n_tensors; i++) {
        const nnq_tensor_t *t = &f->tensors[i];
        if (i && strcmp(f->tensors[i - 1].name, t->name) == 0)
            return nn_fmt_fail(err, errlen, "duplicate tensor %s", t->name);
        const nnq_span_t *parts[2] = {&t->data, &t->scales};
        for (int k = 0; k < (t->scales.nbytes ? 2 : 1); k++) {
            if (parts[k]->off % NNQ_TENSOR_ALIGN)
                return nn_fmt_fail(err, errlen, "%s: part %d is not 256-byte aligned", t->name, k);
            if (!covered(f, parts[k]->off, parts[k]->nbytes))
                return nn_fmt_fail(err, errlen, "%s: part [%llu, +%llu) lies outside every hashed region", t->name,
                                   (unsigned long long)parts[k]->off, (unsigned long long)parts[k]->nbytes);
        }
    }
    return 0;
}

static int check_expert(nnq_file_t *f, const xparse_t *xp, char *err, size_t errlen) {
    const nnq_config_t *cfg = &f->cfg;
    const nnq_experts_t *x = &xp->x;
    const int l = (int)xp->layer;
    const uint64_t D = (uint64_t)cfg->hidden_size, I = (uint64_t)cfg->intermediate_size;
    const uint64_t E = (uint64_t)cfg->n_routed_experts;
    uint64_t want[4];
    if (x->format == NNQ_NVFP4) {
        want[0] = 2 * I * D / 2, want[1] = 2 * I * D / 16, want[2] = D * I / 2, want[3] = D * I / 16;
    } else {
        want[0] = 2 * I * D, want[1] = 2 * I * D / 32, want[2] = D * I, want[3] = D * I / 32;
    }
    const nnq_span_t *s[4] = {&x->w13_codes, &x->w13_scales, &x->w2_codes, &x->w2_scales};
    uint64_t prev_end = 0;
    for (int i = 0; i < 4; i++) {
        uint64_t end;
        if (s[i]->nbytes != want[i] || s[i]->off % NNQ_TENSOR_ALIGN || s[i]->off < prev_end ||
            __builtin_add_overflow(s[i]->off, s[i]->nbytes, &end) || end > x->stride)
            return nn_fmt_fail(err, errlen,
                               "layer %d experts: part %d at [%llu, +%llu) is misplaced, misaligned or not %llu bytes "
                               "within the %llu-byte stride",
                               l, i, (unsigned long long)s[i]->off, (unsigned long long)s[i]->nbytes,
                               (unsigned long long)want[i], (unsigned long long)x->stride);
        prev_end = end;
    }
    uint64_t total;
    if (x->stride % NNQ_REGION_ALIGN || x->offset % NNQ_REGION_ALIGN || __builtin_mul_overflow(E, x->stride, &total) ||
        !covered(f, x->offset, total))
        return nn_fmt_fail(err, errlen,
                           "layer %d experts: offset %llu / stride %llu misaligned or outside every hashed region", l,
                           (unsigned long long)x->offset, (unsigned long long)x->stride);
    if (x->format == NNQ_MXFP8) {
        if (xp->factors[0]) return nn_fmt_fail(err, errlen, "layer %d experts: mxfp8 takes no factors", l);
        return 0;
    }
    const nnq_tensor_t *t = nnq_find(f, xp->factors);
    if (!t || t->format != NNQ_F32 || t->ndim != 2 || t->shape[0] != 2 || (uint64_t)t->shape[1] != E)
        return nn_fmt_fail(err, errlen, "layer %d experts: factors \"%s\" is not an F32 [2, %llu] tensor", l,
                           xp->factors, (unsigned long long)E);
    for (uint64_t i = 0; i < 2 * E; i++) {
        float v;
        memcpy(&v, f->map + t->data.off + 4 * i, sizeof v);
        if (!isfinite(v) || !(v > 0))
            return nn_fmt_fail(err, errlen, "layer %d experts: factor %llu in \"%s\" is not a positive finite number",
                               l, (unsigned long long)i, xp->factors);
    }
    f->experts[l].factors = t;
    return 0;
}

static int check_experts(nnq_file_t *f, hdr_t *h, char *err, size_t errlen) {
    const int64_t L = f->cfg.num_hidden_layers;
    if (h->n_x != L) return nn_fmt_fail(err, errlen, "%d expert layers for %lld layers", h->n_x, (long long)L);
    if (!(f->experts = calloc((size_t)L, sizeof *f->experts))) return nn_fmt_fail(err, errlen, "out of memory");
    for (int i = 0; i < h->n_x; i++) {
        xparse_t *xp = &h->xs[i];
        if (strcmp(xp->format, "nvfp4") == 0) xp->x.format = NNQ_NVFP4;
        else if (strcmp(xp->format, "mxfp8") == 0) xp->x.format = NNQ_MXFP8;
        else
            return nn_fmt_fail(err, errlen, "expert layer %lld: unknown format \"%s\"", (long long)xp->layer,
                               xp->format);
        if (xp->layer >= L || f->experts[xp->layer].format)
            return nn_fmt_fail(err, errlen, "expert layer %lld out of range or repeated", (long long)xp->layer);
        f->experts[xp->layer] = xp->x;
        if (check_expert(f, xp, err, errlen) != 0) return -1;
    }
    return 0;
}

static int parse(nnq_file_t *f, char *err, size_t errlen) {
    if (f->size < NNQ_PREAMBLE)
        return nn_fmt_fail(err, errlen, "file is %zu bytes, shorter than the preamble", f->size);
    if (memcmp(f->map, "NNQ3", 4) != 0) return nn_fmt_fail(err, errlen, "bad magic (not an .nnq v3 file)");
    uint32_t version = 0;
    uint64_t hlen = 0;
    for (int i = 0; i < 4; i++) version |= (uint32_t)f->map[4 + i] << (8 * i);
    for (int i = 0; i < 8; i++) hlen |= (uint64_t)f->map[8 + i] << (8 * i);
    if (version != NNQ_VERSION) return nn_fmt_fail(err, errlen, "version %u, expected %d", version, NNQ_VERSION);
    if (hlen > NNQ_HEADER_MAX || hlen + NNQ_HEADER_SHA > f->size - NNQ_PREAMBLE)
        return nn_fmt_fail(err, errlen, "header length %llu exceeds the file or the limit", (unsigned long long)hlen);
    f->header_len = hlen;
    hdr_t h = {.f = f};
    const uint64_t data_start =
        (NNQ_PREAMBLE + hlen + NNQ_HEADER_SHA + NNQ_REGION_ALIGN - 1) / NNQ_REGION_ALIGN * NNQ_REGION_ALIGN;
    jl_cursor c = {(const char *)f->map + NNQ_PREAMBLE, (const char *)f->map + NNQ_PREAMBLE + hlen};
    int rc = jw_object(&c, top_member, &h, err, errlen);
    if (rc == 0 && jl_peek(&c) != -1) rc = nn_fmt_fail(err, errlen, "trailing bytes after the header object");
    if (rc == 0 && (h.top_seen & 0x3f) != 0x3f)
        rc = nn_fmt_fail(err, errlen, "header needs model, config, tensors, experts, sha256 and quant");
    for (int i = 0; rc == 0 && i < nnq_n_config_fields; i++)
        if (!(h.cfg_seen & (1ull << i)))
            rc = nn_fmt_fail(err, errlen, "config is missing %s", nnq_config_fields[i].key);
    if (rc == 0) rc = nnq_config_check(&f->cfg, err, errlen);
    if (rc == 0) rc = check_regions(f, data_start, err, errlen);
    if (rc == 0) rc = check_tensors(f, err, errlen);
    if (rc == 0) rc = check_experts(f, &h, err, errlen);
    if (rc == 0 && (h.top_seen & 0x40) &&
        (f->tok_offset % NNQ_REGION_ALIGN || f->tok_nbytes == 0 || !covered(f, f->tok_offset, f->tok_nbytes)))
        rc = nn_fmt_fail(err, errlen, "tokenizer is misaligned, empty, or outside every hashed region");
    free(h.xs);
    return rc;
}

void nnq_close(nnq_file_t *f) {
    if (!f) return;
    for (int i = 0; i < f->n_tensors; i++) free(f->tensors[i].name);
    free(f->tensors);
    free(f->experts);
    free(f->regions);
    nn_unmap_file(f->map, f->size);
    free(f);
}

int nnq_open(nnq_file_t **out, const char *path, char *err, size_t errlen) {
    *out = NULL;
    nnq_file_t *f = calloc(1, sizeof *f);
    if (!f) return nn_fmt_fail(err, errlen, "out of memory"), NN_E_IO;
    const int rc = nn_map_file(path, &f->map, &f->size, err, errlen);
    if (rc != NN_OK) {
        free(f);
        return rc;
    }
    char msg[512];
    if (parse(f, msg, sizeof msg) != 0) {
        nn_fmt_fail(err, errlen, "%s: %s", path, msg);
        nnq_close(f);
        return NN_E_FORMAT;
    }
    *out = f;
    return NN_OK;
}

const nnq_tensor_t *nnq_find(const nnq_file_t *f, const char *name) {
    if (f->n_tensors == 0) return NULL;
    const nnq_tensor_t key = {.name = (char *)name};
    return bsearch(&key, f->tensors, (size_t)f->n_tensors, sizeof key, by_name);
}

const void *nnq_data(const nnq_file_t *f, const nnq_tensor_t *t) { return f->map + t->data.off; }

const void *nnq_scales(const nnq_file_t *f, const nnq_tensor_t *t) {
    return t->scales.nbytes ? f->map + t->scales.off : NULL;
}

const nnq_experts_t *nnq_experts(const nnq_file_t *f, int layer) {
    if (layer < 0 || layer >= f->cfg.num_hidden_layers) return NULL;
    return &f->experts[layer];
}

const uint8_t *nnq_expert_block(const nnq_file_t *f, const nnq_experts_t *x, int expert) {
    if (expert < 0 || expert >= f->cfg.n_routed_experts) return NULL;
    return f->map + x->offset + (uint64_t)expert * x->stride;
}

int nnq_verify_sha256(const nnq_file_t *f, int n_threads, char *err, size_t errlen) {
    const int n_jobs = f->n_regions + 1;
    nn_sha256_job_t *jobs = calloc((size_t)n_jobs, sizeof *jobs);
    if (!jobs) return nn_fmt_fail(err, errlen, "out of memory"), NN_E_IO;
    for (int i = 0; i < f->n_regions; i++) {
        jobs[i].data = f->map + f->regions[i].offset;
        jobs[i].len = f->regions[i].nbytes;
    }
    jobs[f->n_regions].data = f->map;
    jobs[f->n_regions].len = NNQ_PREAMBLE + f->header_len;
    nn_sha256_jobs(jobs, n_jobs, n_threads);
    int bad = 0;
    size_t used = 0;
    for (int i = 0; i < n_jobs; i++) {
        const int hdr = i == f->n_regions;
        if (memcmp(jobs[i].digest, hdr ? f->map + jobs[i].len : f->regions[i].sha256, 32) == 0) continue;
        if (used < errlen) {
            const int n =
                hdr ? snprintf(err + used, errlen - used, "%sheader sha256 mismatch", bad ? "; " : "")
                    : snprintf(err + used, errlen - used, "%sregion [%llu, +%llu) sha256 mismatch", bad ? "; " : "",
                               (unsigned long long)f->regions[i].offset, (unsigned long long)f->regions[i].nbytes);
            if (n > 0) used += (size_t)n;
        }
        bad++;
    }
    free(jobs);
    return bad ? NN_E_FORMAT : NN_OK;
}
