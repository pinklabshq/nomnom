/* Refuse-to-guess config reader - M1.
 *
 * Every model dimension must be READ from the checkpoint sidecar config.
 * A missing field is a hard error that lists ALL missing keys in one pass -
 * a defaulted field silently yields "a fluent model of the wrong
 * architecture" (AGENTS.md #6). Nested shapes are addressed with dotted
 * paths and [i] array indexing, e.g. "model.moe.experts[3].hidden".
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

#include "nomnom/nomnom.h"
#include "jsonlite.h"

/* ---- minimal JSON DOM --------------------------------------------------- */

static nn_jval_t *jval_new(nn_jtype_t t) {
    nn_jval_t *v = calloc(1, sizeof *v);
    if (v) v->t = t;
    return v;
}

void nn_jval_free(nn_jval_t *v) {
    uint32_t i;
    if (!v) return;
    switch (v->t) {
    case NN_J_STR: free(v->u.s.ptr); break;
    case NN_J_ARR:
        for (i = 0; i < v->u.a.n; i++) nn_jval_free(v->u.a.items[i]);
        free(v->u.a.items);
        break;
    case NN_J_OBJ:
        for (i = 0; i < v->u.o.n; i++) { free(v->u.o.keys[i]); nn_jval_free(v->u.o.vals[i]); }
        free(v->u.o.keys);
        free(v->u.o.vals);
        break;
    default: break;
    }
    free(v);
}

const nn_jval_t *nn_json_get(const nn_jval_t *obj, const char *key) {
    uint32_t i;
    if (!obj || obj->t != NN_J_OBJ) return NULL;
    for (i = 0; i < obj->u.o.n; i++)
        if (strcmp(obj->u.o.keys[i], key) == 0) return obj->u.o.vals[i];
    return NULL;
}

const nn_jval_t *nn_json_at(const nn_jval_t *arr, uint32_t i) {
    if (!arr || arr->t != NN_J_ARR || i >= arr->u.a.n) return NULL;
    return arr->u.a.items[i];
}

static char *dupz(const char *s, size_t n) {
    char *d = malloc(n + 1);
    if (d) { memcpy(d, s, n); d[n] = '\0'; }
    return d;
}

static int jparse_value(jl_cursor *c, nn_jval_t **out, char *err, size_t errsz, int depth);

static int jparse_object(jl_cursor *c, nn_jval_t **out, char *err, size_t errsz, int depth) {
    nn_jval_t *v = jval_new(NN_J_OBJ);
    size_t kcap = 0;
    int failed = 0;
    if (!v) { snprintf(err, errsz, "out of memory"); return -1; }
    if (jl_expect(c, '{') != 0) { nn_jval_free(v); return -1; }
    for (;;) {
        const int ch = jl_peek(c);
        char keybuf[NN_CFG_KEY_MAX];
        size_t klen = 0;
        nn_jval_t *val = NULL;
        if (ch == '}') { c->p++; break; }
        if (ch < 0) { snprintf(err, errsz, "unterminated object"); failed = 1; break; }
        if (jl_parse_string(c, keybuf, sizeof keybuf, &klen) != 0) {
            snprintf(err, errsz, "bad object key");
            failed = 1;
            break;
        }
        if (jl_expect(c, ':') != 0) { snprintf(err, errsz, "expected ':' after key"); failed = 1; break; }
        if (jparse_value(c, &val, err, errsz, depth) != 0) { failed = 1; break; }
        if (v->u.o.n == kcap) {
            size_t ncap = kcap ? kcap * 2 : 8;
            char **nk = realloc(v->u.o.keys, ncap * sizeof *nk);
            nn_jval_t **nv = realloc(v->u.o.vals, ncap * sizeof *nv);
            if (!nk || !nv) { free(nk); free(nv); nn_jval_free(val); snprintf(err, errsz, "out of memory"); failed = 1; break; }
            v->u.o.keys = nk;
            v->u.o.vals = nv;
            kcap = ncap;
        }
        {
            char *kd = dupz(keybuf, klen);
            if (!kd) { nn_jval_free(val); snprintf(err, errsz, "out of memory"); failed = 1; break; }
            v->u.o.keys[v->u.o.n] = kd;
            v->u.o.vals[v->u.o.n] = val;
            v->u.o.n++;
        }
        {
            const int sep = jl_peek(c);
            if (sep == ',') { c->p++; continue; }
            if (sep == '}') { c->p++; break; }
            snprintf(err, errsz, "expected ',' or '}' in object");
            failed = 1;
            break;
        }
    }
    if (failed) { nn_jval_free(v); return -1; }
    *out = v;
    return 0;
}

static int jparse_array(jl_cursor *c, nn_jval_t **out, char *err, size_t errsz, int depth) {
    nn_jval_t *v = jval_new(NN_J_ARR);
    size_t acap = 0;
    int failed = 0;
    if (!v) { snprintf(err, errsz, "out of memory"); return -1; }
    if (jl_expect(c, '[') != 0) { nn_jval_free(v); return -1; }
    for (;;) {
        const int ch = jl_peek(c);
        nn_jval_t *val = NULL;
        if (ch == ']') { c->p++; break; }
        if (ch < 0) { snprintf(err, errsz, "unterminated array"); failed = 1; break; }
        if (jparse_value(c, &val, err, errsz, depth) != 0) { failed = 1; break; }
        if (v->u.a.n == acap) {
            size_t ncap = acap ? acap * 2 : 8;
            nn_jval_t **ni = realloc(v->u.a.items, ncap * sizeof *ni);
            if (!ni) { nn_jval_free(val); snprintf(err, errsz, "out of memory"); failed = 1; break; }
            v->u.a.items = ni;
            acap = ncap;
        }
        v->u.a.items[v->u.a.n++] = val;
        {
            const int sep = jl_peek(c);
            if (sep == ',') { c->p++; continue; }
            if (sep == ']') { c->p++; break; }
            snprintf(err, errsz, "expected ',' or ']' in array");
            failed = 1;
            break;
        }
    }
    if (failed) { nn_jval_free(v); return -1; }
    *out = v;
    return 0;
}

static int jparse_value(jl_cursor *c, nn_jval_t **out, char *err, size_t errsz, int depth) {
    const int ch = jl_peek(c);
    if (depth > 64) { snprintf(err, errsz, "nesting deeper than 64"); return -1; }
    switch (ch) {
    case '{': return jparse_object(c, out, err, errsz, depth + 1);
    case '[': return jparse_array(c, out, err, errsz, depth + 1);
    case '"': {
        /* three passes over one cursor: validate, measure, materialize */
        jl_cursor save = *c;
        size_t need = 0;
        nn_jval_t *v;
        int rc;
        if (jl_skip_string(c) != 0) { snprintf(err, errsz, "malformed string"); return -1; }
        *c = save;
        rc = jl_parse_string(c, NULL, 0, &need); /* measures; -2 expected (no buf) */
        if (rc != 0 && rc != -2) { snprintf(err, errsz, "malformed string"); return -1; }
        *c = save;
        v = jval_new(NN_J_STR);
        if (!v) { snprintf(err, errsz, "out of memory"); return -1; }
        v->u.s.ptr = malloc(need + 1);
        if (!v->u.s.ptr) { nn_jval_free(v); snprintf(err, errsz, "out of memory"); return -1; }
        rc = jl_parse_string(c, v->u.s.ptr, need + 1, &need);
        if (rc != 0) {
            nn_jval_free(v);
            snprintf(err, errsz, "malformed string");
            return -1;
        }
        v->u.s.len = (uint32_t)need;
        *out = v;
        return 0;
    }
    case 't':
        if (c->end - c->p >= 4 && strncmp(c->p, "true", 4) == 0) {
            nn_jval_t *v = jval_new(NN_J_BOOL);
            c->p += 4;
            if (!v) { snprintf(err, errsz, "out of memory"); return -1; }
            v->u.i = 1;
            *out = v;
            return 0;
        }
        snprintf(err, errsz, "bad token");
        return -1;
    case 'f':
        if (c->end - c->p >= 5 && strncmp(c->p, "false", 5) == 0) {
            nn_jval_t *v = jval_new(NN_J_BOOL);
            c->p += 5;
            if (!v) { snprintf(err, errsz, "out of memory"); return -1; }
            v->u.i = 0;
            *out = v;
            return 0;
        }
        snprintf(err, errsz, "bad token");
        return -1;
    case 'n':
        if (c->end - c->p >= 4 && strncmp(c->p, "null", 4) == 0) {
            nn_jval_t *v = jval_new(NN_J_NULL);
            c->p += 4;
            if (!v) { snprintf(err, errsz, "out of memory"); return -1; }
            *out = v;
            return 0;
        }
        snprintf(err, errsz, "bad token");
        return -1;
    default: {
        int64_t iv = 0;
        double dv = 0;
        int is_int = 0;
        nn_jval_t *v;
        if (jl_parse_num(c, &iv, &dv, &is_int) != 0) { snprintf(err, errsz, "bad number"); return -1; }
        v = jval_new(is_int ? NN_J_INT : NN_J_DBL);
        if (!v) { snprintf(err, errsz, "out of memory"); return -1; }
        if (is_int) v->u.i = iv; else v->u.d = dv;
        *out = v;
        return 0;
    }
    }
}

int nn_json_parse(const char *buf, size_t len, nn_jval_t **out, char *err, size_t errsz) {
    jl_cursor c;
    nn_jval_t *root = NULL;
    if (errsz) err[0] = '\0';
    c.p = buf;
    c.end = buf + len;
    if (jparse_value(&c, &root, err, errsz, 0) != 0) return -1;
    {
        jl_cursor t = c;
        if (jl_peek(&t) >= 0) { snprintf(err, errsz, "trailing content after JSON value"); nn_jval_free(root); return -1; }
    }
    *out = root;
    return 0;
}

/* ---- typed config wrapper ---------------------------------------------- */

int nn_cfg_load(nn_cfg_t **out, const char *path, char *err, size_t errsz) {
    int fd;
    struct stat sb;
    char *buf;
    nn_cfg_t *cfg;

    if (errsz) err[0] = '\0';
    *out = NULL;
    fd = open(path, O_RDONLY);
    if (fd < 0) { snprintf(err, errsz, "cannot open config '%s': %s", path, strerror(errno)); return -1; }
    if (fstat(fd, &sb) != 0) { snprintf(err, errsz, "fstat '%s': %s", path, strerror(errno)); close(fd); return -1; }
    if (sb.st_size > (off_t)(64u << 20)) { snprintf(err, errsz, "config '%s' implausibly large", path); close(fd); return -1; }
    buf = malloc((size_t)sb.st_size + 1);
    if (!buf) { close(fd); snprintf(err, errsz, "out of memory"); return -1; }
    if (read(fd, buf, (size_t)sb.st_size) != sb.st_size) {
        snprintf(err, errsz, "short read on '%s'", path);
        free(buf);
        close(fd);
        return -1;
    }
    close(fd);
    buf[sb.st_size] = '\0';

    cfg = calloc(1, sizeof *cfg);
    if (!cfg) { free(buf); snprintf(err, errsz, "out of memory"); return -1; }
    if (nn_json_parse(buf, (size_t)sb.st_size, &cfg->root, err, errsz) != 0) {
        free(buf);
        nn_cfg_free(cfg);
        return -1;
    }
    free(buf);
    *out = cfg;
    return 0;
}

void nn_cfg_free(nn_cfg_t *c) {
    if (!c) return;
    nn_jval_free(c->root);
    free(c);
}

/* dotted path walk: "model.moe.experts[3].hidden" */
const nn_jval_t *nn_cfg_path(const nn_cfg_t *c, const char *dotted) {
    const nn_jval_t *cur = c ? c->root : NULL;
    const char *p = dotted;
    while (cur && *p) {
        char seg[128];
        size_t sn = 0;
        while (*p && *p != '.' && *p != '[' && sn + 1 < sizeof seg) seg[sn++] = *p++;
        seg[sn] = '\0';
        if (sn > 0) cur = nn_json_get(cur, seg);
        if (!cur) return NULL;
        while (*p == '[') {
            uint32_t idx = 0;
            int got_digit = 0;
            p++;
            while (*p >= '0' && *p <= '9') { idx = idx * 10u + (uint32_t)(*p - '0'); p++; got_digit = 1; }
            if (!got_digit || *p != ']') return NULL;
            p++;
            cur = nn_json_at(cur, idx);
            if (!cur) return NULL;
        }
        if (*p == '.') p++;
    }
    return cur;
}

int nn_cfg_validate(const nn_cfg_t *c, const nn_cfg_req_t *reqs, size_t n, char *err, size_t errsz) {
    size_t i;
    int missing_any = 0, bad_any = 0;
    if (errsz) err[0] = '\0';
    for (i = 0; i < n; i++) {
        const nn_jval_t *v = nn_cfg_path(c, reqs[i].path);
        if (!v) {
            missing_any = 1;
            continue;
        }
        switch (reqs[i].type) {
        case 'i':
            if (v->t != NN_J_INT) bad_any = 1;
            else if ((v->u.i < reqs[i].lo) || (v->u.i > reqs[i].hi)) bad_any = 1;
            break;
        case 'f':
            if (v->t != NN_J_INT && v->t != NN_J_DBL) bad_any = 1;
            else {
                const double dv = v->t == NN_J_INT ? (double)v->u.i : v->u.d;
                if (!(dv >= (double)reqs[i].lo && dv <= (double)reqs[i].hi)) bad_any = 1;
            }
            break;
        case 's': if (v->t != NN_J_STR) bad_any = 1; break;
        case 'b': if (v->t != NN_J_BOOL) bad_any = 1; break;
        case 'a': if (v->t != NN_J_ARR) bad_any = 1; break;
        case 'o': if (v->t != NN_J_OBJ) bad_any = 1; break;
        default: bad_any = 1; break;
        }
    }
    /* list ALL problems in one pass - the operator fixes one round, not N. */
    if (missing_any || bad_any) {
        size_t off = 0;
        off += (size_t)snprintf(err + off, errsz - off, "config invalid:");
        for (i = 0; i < n && off + 2 < errsz; i++) {
            const nn_jval_t *v = nn_cfg_path(c, reqs[i].path);
            if (!v)
                off += (size_t)snprintf(err + off, errsz - off, "\n  missing required key '%s'", reqs[i].path);
        }
        for (i = 0; i < n && off + 2 < errsz; i++) {
            const nn_jval_t *v = nn_cfg_path(c, reqs[i].path);
            if (!v) continue;
            switch (reqs[i].type) {
            case 'i':
                if (v && v->t != NN_J_INT)
                    off += (size_t)snprintf(err + off, errsz - off, "\n  '%s' must be an integer", reqs[i].path);
                else if (v)
                    off += (size_t)snprintf(err + off, errsz - off,
                        "\n  '%s' = %lld outside [%lld,%lld]", reqs[i].path,
                        (long long)v->u.i, (long long)reqs[i].lo, (long long)reqs[i].hi);
                break;
            case 'f':
                if (v && v->t != NN_J_INT && v->t != NN_J_DBL)
                    off += (size_t)snprintf(err + off, errsz - off, "\n  '%s' must be a number", reqs[i].path);
                else if (v) {
                    const double dv = v->t == NN_J_INT ? (double)v->u.i : v->u.d;
                    off += (size_t)snprintf(err + off, errsz - off,
                        "\n  '%s' = %g outside [%g,%g]", reqs[i].path, dv,
                        (double)reqs[i].lo, (double)reqs[i].hi);
                }
                break;
            case 's': if (v && v->t != NN_J_STR) off += (size_t)snprintf(err + off, errsz - off, "\n  '%s' must be a string", reqs[i].path); break;
            case 'b': if (v && v->t != NN_J_BOOL) off += (size_t)snprintf(err + off, errsz - off, "\n  '%s' must be a boolean", reqs[i].path); break;
            case 'a': if (v && v->t != NN_J_ARR) off += (size_t)snprintf(err + off, errsz - off, "\n  '%s' must be an array", reqs[i].path); break;
            case 'o': if (v && v->t != NN_J_OBJ) off += (size_t)snprintf(err + off, errsz - off, "\n  '%s' must be an object", reqs[i].path); break;
            default: break;
            }
        }
        return -1;
    }
    return 0;
}

int nn_cfg_int(const nn_cfg_t *c, const char *dotted, int64_t lo, int64_t hi,
               int64_t *out, char *err, size_t errsz) {
    const nn_jval_t *v = nn_cfg_path(c, dotted);
    if (errsz) err[0] = '\0';
    if (!v || v->t != NN_J_INT) {
        snprintf(err, errsz, "'%s' must be an integer (present and read from checkpoint)", dotted);
        return -1;
    }
    if (v->u.i < lo || v->u.i > hi) {
        snprintf(err, errsz, "'%s' = %lld outside [%lld,%lld]", dotted,
                 (long long)v->u.i, (long long)lo, (long long)hi);
        return -1;
    }
    *out = v->u.i;
    return 0;
}
