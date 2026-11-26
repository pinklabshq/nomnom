#include "util/json_dom.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/json.h"

static int fail(char *err, size_t errsz, const char *fmt, ...) {
    if (err && errsz) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, errsz, fmt, ap);
        va_end(ap);
    }
    return -1;
}

static char *span_dup(const char *s, size_t n) {
    char *p = malloc(n + 1);
    if (!p) return NULL;
    memcpy(p, s, n);
    p[n] = 0;
    return p;
}

static int grow(void ***items, size_t *cap, size_t n) {
    if (n < *cap) return 0;
    const size_t nc = *cap ? *cap * 2 : 8;
    void **p = realloc(*items, nc * sizeof *p);
    if (!p) return -1;
    *items = p;
    *cap = nc;
    return 0;
}

static int parse_string_node(jl_cursor *c, nn_jdom_t *v, char *err, size_t errsz) {
    const jl_cursor save = *c;
    size_t n = 0;
    if (jl_parse_string(c, NULL, 0, &n) != -2) return fail(err, errsz, "malformed JSON string");
    *c = save;
    char *s = malloc(n + 1);
    if (!s) return fail(err, errsz, "out of memory");
    if (jl_parse_string(c, s, n + 1, &n) != 0) {
        free(s);
        return fail(err, errsz, "malformed JSON string");
    }
    v->type = NN_JDOM_STR;
    v->text = s;
    v->text_len = n;
    return 0;
}

static int parse_object(jl_cursor *c, nn_jdom_t *v, int depth, char *err, size_t errsz);
static int parse_array(jl_cursor *c, nn_jdom_t *v, int depth, char *err, size_t errsz);

static int parse_value(jl_cursor *c, nn_jdom_t **out, int depth, char *err, size_t errsz) {
    *out = NULL;
    if (depth > NN_JDOM_MAX_DEPTH) return fail(err, errsz, "JSON nests more than %d levels deep", NN_JDOM_MAX_DEPTH);
    const int ch = jl_peek(c);
    if (ch < 0) return fail(err, errsz, "missing JSON value");
    nn_jdom_t *v = calloc(1, sizeof *v);
    if (!v) return fail(err, errsz, "out of memory");
    int rc = 0;
    if (ch == '{') rc = parse_object(c, v, depth, err, errsz);
    else if (ch == '[') rc = parse_array(c, v, depth, err, errsz);
    else if (ch == '"') rc = parse_string_node(c, v, err, errsz);
    else if (ch == 't') {
        if (c->end - c->p < 4 || memcmp(c->p, "true", 4) != 0) rc = fail(err, errsz, "malformed JSON literal");
        else {
            c->p += 4;
            v->type = NN_JDOM_BOOL;
            v->boolean = 1;
        }
    } else if (ch == 'f') {
        if (c->end - c->p < 5 || memcmp(c->p, "false", 5) != 0) rc = fail(err, errsz, "malformed JSON literal");
        else {
            c->p += 5;
            v->type = NN_JDOM_BOOL;
        }
    } else if (ch == 'n') {
        if (c->end - c->p < 4 || memcmp(c->p, "null", 4) != 0) rc = fail(err, errsz, "malformed JSON literal");
        else {
            c->p += 4;
            v->type = NN_JDOM_NULL;
        }
    } else {
        int64_t iv;
        double dv;
        int is_int;
        jl_skip_ws(c);
        const char *start = c->p;
        if (jl_parse_num(c, &iv, &dv, &is_int) != 0) rc = fail(err, errsz, "malformed JSON number");
        else if (!(v->text = span_dup(start, (size_t)(c->p - start)))) rc = fail(err, errsz, "out of memory");
        else {
            v->text_len = (size_t)(c->p - start);
            v->type = NN_JDOM_NUM;
        }
    }
    if (rc != 0) {
        nn_jdom_free(v);
        return -1;
    }
    *out = v;
    return 0;
}

static int parse_object(jl_cursor *c, nn_jdom_t *v, int depth, char *err, size_t errsz) {
    v->type = NN_JDOM_OBJ;
    if (jl_expect(c, '{') != 0) return fail(err, errsz, "expected a JSON object");
    if (jl_peek(c) == '}') {
        c->p++;
        return 0;
    }
    for (;;) {
        nn_jdom_t key = {0};
        if (parse_string_node(c, &key, err, errsz) != 0) return -1;
        if (jl_expect(c, ':') != 0) {
            free(key.text);
            return fail(err, errsz, "expected ':' after \"%s\"", key.text);
        }
        nn_jdom_t *item = NULL;
        if (parse_value(c, &item, depth + 1, err, errsz) != 0) {
            free(key.text);
            return -1;
        }
        size_t at = v->n;
        for (size_t i = 0; i < v->n; i++)
            if (v->keylens[i] == key.text_len && memcmp(v->keys[i], key.text, key.text_len) == 0) {
                at = i;
                break;
            }
        if (at < v->n) {
            nn_jdom_free(v->items[at]);
            v->items[at] = item;
            free(key.text);
        } else {
            if (grow((void ***)&v->items, &v->cap, v->n) != 0) {
                free(key.text);
                nn_jdom_free(item);
                return fail(err, errsz, "out of memory");
            }
            char **keys = realloc(v->keys, (v->n + 1) * sizeof *keys);
            size_t *lens = realloc(v->keylens, (v->n + 1) * sizeof *lens);
            if (!keys || !lens) {
                free(key.text);
                nn_jdom_free(item);
                return fail(err, errsz, "out of memory");
            }
            v->keys = keys;
            v->keylens = lens;
            v->keys[v->n] = key.text;
            v->keylens[v->n] = key.text_len;
            v->items[v->n++] = item;
        }
        const int ch = jl_peek(c);
        if (ch == '}') {
            c->p++;
            return 0;
        }
        if (ch != ',' || jl_expect(c, ',') != 0) return fail(err, errsz, "expected ',' or '}'");
    }
}

static int parse_array(jl_cursor *c, nn_jdom_t *v, int depth, char *err, size_t errsz) {
    v->type = NN_JDOM_ARR;
    if (jl_expect(c, '[') != 0) return fail(err, errsz, "expected a JSON array");
    if (jl_peek(c) == ']') {
        c->p++;
        return 0;
    }
    for (;;) {
        nn_jdom_t *item = NULL;
        if (parse_value(c, &item, depth + 1, err, errsz) != 0) return -1;
        if (grow((void ***)&v->items, &v->cap, v->n) != 0) {
            nn_jdom_free(item);
            return fail(err, errsz, "out of memory");
        }
        v->items[v->n++] = item;
        const int ch = jl_peek(c);
        if (ch == ']') {
            c->p++;
            return 0;
        }
        if (ch != ',' || jl_expect(c, ',') != 0) return fail(err, errsz, "expected ',' or ']'");
    }
}

int nn_jdom_parse(const char *s, size_t len, nn_jdom_t **out, char *err, size_t errsz) {
    if (!out) return fail(err, errsz, "json: out is NULL");
    *out = NULL;
    if (!s && len) return fail(err, errsz, "json: NULL input");
    jl_cursor c = {s ? s : "", s ? s + len : ""};
    if (parse_value(&c, out, 0, err, errsz) != 0) return -1;
    if (jl_skip_ws(&c)) {
        nn_jdom_free(*out);
        *out = NULL;
        return fail(err, errsz, "trailing data after the JSON value");
    }
    return 0;
}

void nn_jdom_free(nn_jdom_t *v) {
    if (!v) return;
    for (size_t i = 0; i < v->n; i++) {
        nn_jdom_free(v->items[i]);
        if (v->keys) free(v->keys[i]);
    }
    free(v->items);
    free(v->keys);
    free(v->keylens);
    free(v->text);
    free(v);
}

const nn_jdom_t *nn_jdom_get(const nn_jdom_t *obj, const char *key) {
    if (!obj || obj->type != NN_JDOM_OBJ) return NULL;
    const size_t n = strlen(key);
    for (size_t i = 0; i < obj->n; i++)
        if (obj->keylens[i] == n && memcmp(obj->keys[i], key, n) == 0) return obj->items[i];
    return NULL;
}

int nn_jdom_truthy(const nn_jdom_t *v) {
    if (!v) return 0;
    switch (v->type) {
    case NN_JDOM_NULL: return 0;
    case NN_JDOM_BOOL: return v->boolean;
    case NN_JDOM_NUM: return strtod(v->text, NULL) != 0;
    case NN_JDOM_STR: return v->text_len != 0;
    case NN_JDOM_ARR:
    case NN_JDOM_OBJ: return v->n != 0;
    }
    return 0;
}

typedef struct {
    char *p;
    size_t len, cap;
    int oom;
} jb_t;

static void jb_put(jb_t *b, const char *s, size_t n) {
    if (b->oom) return;
    if (b->len + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 256;
        while (b->len + n + 1 > cap) cap *= 2;
        char *p = realloc(b->p, cap);
        if (!p) {
            b->oom = 1;
            return;
        }
        b->p = p;
        b->cap = cap;
    }
    memcpy(b->p + b->len, s, n);
    b->len += n;
    b->p[b->len] = 0;
}

static void dump_string(jb_t *b, const char *s, size_t n) {
    jb_put(b, "\"", 1);
    for (size_t i = 0; i < n; i++) {
        const unsigned char c = (unsigned char)s[i];
        if (c == '"') jb_put(b, "\\\"", 2);
        else if (c == '\\') jb_put(b, "\\\\", 2);
        else if (c == '\b') jb_put(b, "\\b", 2);
        else if (c == '\f') jb_put(b, "\\f", 2);
        else if (c == '\n') jb_put(b, "\\n", 2);
        else if (c == '\r') jb_put(b, "\\r", 2);
        else if (c == '\t') jb_put(b, "\\t", 2);
        else if (c < 0x20) {
            char esc[7];
            snprintf(esc, sizeof esc, "\\u%04x", c);
            jb_put(b, esc, 6);
        } else {
            jb_put(b, s + i, 1);
        }
    }
    jb_put(b, "\"", 1);
}

/* Python's repr of a float: the shortest round-trip digits, fixed notation for
 * exponents in [-4, 16) and scientific with a signed two-digit exponent
 * outside it. */
static void put_float(jb_t *b, double d) {
    if (!isfinite(d)) {
        const char *s = isnan(d) ? "NaN" : d < 0 ? "-Infinity" : "Infinity";
        jb_put(b, s, strlen(s));
        return;
    }
    char sci[64];
    for (int p = 1; p <= 17; p++) {
        snprintf(sci, sizeof sci, "%.*e", p - 1, d);
        if (strtod(sci, NULL) == d) break;
    }
    char digits[24];
    size_t nd = 0;
    const char *p = sci;
    const int neg = *p == '-';
    if (neg) p++;
    digits[nd++] = *p++;
    if (*p == '.')
        for (p++; *p != 'e'; p++) digits[nd++] = *p;
    const int exp = (int)strtol(p + 1, NULL, 10);
    char out[400];
    size_t o = 0;
    if (neg) out[o++] = '-';
    if (exp >= -4 && exp < 16) {
        if (exp >= 0) {
            for (int i = 0; i <= exp; i++) out[o++] = (size_t)i < nd ? digits[i] : '0';
            out[o++] = '.';
            if (nd <= (size_t)exp + 1) {
                out[o++] = '0';
            } else {
                for (size_t i = (size_t)exp + 1; i < nd; i++) out[o++] = digits[i];
            }
        } else {
            out[o++] = '0';
            out[o++] = '.';
            for (int i = 0; i < -exp - 1; i++) out[o++] = '0';
            for (size_t i = 0; i < nd; i++) out[o++] = digits[i];
        }
    } else {
        out[o++] = digits[0];
        if (nd > 1) {
            out[o++] = '.';
            for (size_t i = 1; i < nd; i++) out[o++] = digits[i];
        }
        o += (size_t)snprintf(out + o, sizeof out - o, "e%+03d", exp);
    }
    jb_put(b, out, o);
}

static void dump_number(jb_t *b, const nn_jdom_t *v) {
    const char *s = v->text;
    const size_t n = v->text_len;
    if (memchr(s, '.', n) || memchr(s, 'e', n) || memchr(s, 'E', n)) {
        put_float(b, strtod(s, NULL));
    } else if (n == 2 && s[0] == '-' && s[1] == '0') {
        jb_put(b, "0", 1);
    } else {
        jb_put(b, s, n);
    }
}

static int key_cmp(const char *a, size_t an, const char *b, size_t bn) {
    const size_t n = an < bn ? an : bn;
    const int c = memcmp(a, b, n);
    if (c) return c;
    return an < bn ? -1 : an > bn;
}

static int dump_value(jb_t *b, const nn_jdom_t *v, int sort_keys, int depth, char *err, size_t errsz) {
    if (b->oom) return fail(err, errsz, "out of memory");
    if (depth > NN_JDOM_MAX_DEPTH) return fail(err, errsz, "JSON nests more than %d levels deep", NN_JDOM_MAX_DEPTH);
    switch (v->type) {
    case NN_JDOM_NULL: jb_put(b, "null", 4); break;
    case NN_JDOM_BOOL: jb_put(b, v->boolean ? "true" : "false", v->boolean ? 4 : 5); break;
    case NN_JDOM_NUM: dump_number(b, v); break;
    case NN_JDOM_STR: dump_string(b, v->text, v->text_len); break;
    case NN_JDOM_ARR:
        jb_put(b, "[", 1);
        for (size_t i = 0; i < v->n; i++) {
            if (i) jb_put(b, ",", 1);
            if (dump_value(b, v->items[i], sort_keys, depth + 1, err, errsz) != 0) return -1;
        }
        jb_put(b, "]", 1);
        break;
    case NN_JDOM_OBJ: {
        jb_put(b, "{", 1);
        size_t *order = NULL;
        if (sort_keys && v->n) {
            order = malloc(v->n * sizeof *order);
            if (!order) return fail(err, errsz, "out of memory");
            for (size_t i = 0; i < v->n; i++) order[i] = i;
            for (size_t i = 1; i < v->n; i++) {
                const size_t x = order[i];
                size_t j = i;
                while (j && key_cmp(v->keys[order[j - 1]], v->keylens[order[j - 1]], v->keys[x], v->keylens[x]) > 0) {
                    order[j] = order[j - 1];
                    j--;
                }
                order[j] = x;
            }
        }
        for (size_t k = 0; k < v->n; k++) {
            const size_t i = order ? order[k] : k;
            if (k) jb_put(b, ",", 1);
            dump_string(b, v->keys[i], v->keylens[i]);
            jb_put(b, ":", 1);
            if (dump_value(b, v->items[i], sort_keys, depth + 1, err, errsz) != 0) {
                free(order);
                return -1;
            }
        }
        free(order);
        jb_put(b, "}", 1);
        break;
    }
    }
    if (b->oom) return fail(err, errsz, "out of memory");
    return 0;
}

char *nn_jdom_dump(const nn_jdom_t *v, int sort_keys, size_t *len, char *err, size_t errsz) {
    if (!v) return fail(err, errsz, "json: value is NULL"), NULL;
    jb_t b = {0};
    if (dump_value(&b, v, sort_keys != 0, 0, err, errsz) != 0) {
        free(b.p);
        return NULL;
    }
    if (len) *len = b.len;
    return b.p;
}
