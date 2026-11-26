#include "model/exp.h"

#include <errno.h>
#include <stddef.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern char **environ;

#define EXP_PREFIX "NOMNOM_EXP_"
#define EXP_PREFIX_LEN (sizeof EXP_PREFIX - 1)

static const nn_exp_knob_t engine_knobs[] = {
    {"TOPK", NN_EXP_INT, offsetof(nn_exp_t, topk), 1, 8},
    {"TOPK_MIN_W", NN_EXP_FLOAT, offsetof(nn_exp_t, topk_min_w), 0, 1},
    {"TOPK_MIN_ABS", NN_EXP_FLOAT, offsetof(nn_exp_t, topk_min_abs), 0, 1},
    {"TOPK_MASS", NN_EXP_FLOAT, offsetof(nn_exp_t, topk_mass), 0, 1},
    {"TOPK_RENORM", NN_EXP_INT, offsetof(nn_exp_t, topk_renorm), 0, 1},
    {"KV_FP8", NN_EXP_INT, offsetof(nn_exp_t, kv_fp8), 0, 1},
    {"SPEC", NN_EXP_INT, offsetof(nn_exp_t, spec), 0, 1},
    {"SPEC_W", NN_EXP_INT, offsetof(nn_exp_t, spec_w), 2, 16},
    {"SPEC_MIN", NN_EXP_FLOAT, offsetof(nn_exp_t, spec_min), 0, 16},
    {"UNEMBED_PROXY", NN_EXP_INT, offsetof(nn_exp_t, unembed_proxy), 0, 64},
    {"ATTN_COOP", NN_EXP_INT, offsetof(nn_exp_t, attn_coop), 0, 3},
    {0},
};

static int is_exp_var(const char *s) { return strncmp(s, EXP_PREFIX, EXP_PREFIX_LEN) == 0; }

static const nn_exp_knob_t *knob_find(const nn_exp_knob_t *table, const char *name, size_t len) {
    for (const nn_exp_knob_t *k = table; k->name; k++)
        if (strlen(k->name) == len && memcmp(k->name, name, len) == 0) return k;
    return NULL;
}

int nn_exp_parse(const char *const *envp,
                 const nn_exp_knob_t *knobs,
                 void *dst,
                 char *desc,
                 size_t desclen,
                 char *err,
                 size_t errlen) {
    if (desclen) desc[0] = '\0';
    if (errlen) err[0] = '\0';

    for (const char *const *e = envp; e && *e; e++) {
        const char *s = *e;
        if (!is_exp_var(s)) continue;
        const char *eq = strchr(s + EXP_PREFIX_LEN, '=');
        if (!eq) {
            snprintf(err, errlen, "%s: missing '='", s);
            return -1;
        }
        const size_t varlen = (size_t)(eq - s);
        const char *name = s + EXP_PREFIX_LEN;
        const size_t namelen = (size_t)(eq - name);
        if (namelen == 0) {
            snprintf(err, errlen, "%.*s: empty experimental knob name", (int)varlen, s);
            return -1;
        }
        if (!knob_find(knobs, name, namelen)) {
            snprintf(err, errlen, "%.*s: unknown experimental knob", (int)varlen, s);
            return -1;
        }
        for (const char *const *p = envp; p < e; p++) {
            const char *t = *p;
            if (!is_exp_var(t)) continue;
            const char *teq = strchr(t + EXP_PREFIX_LEN, '=');
            const size_t tlen = teq ? (size_t)(teq - (t + EXP_PREFIX_LEN)) : strlen(t + EXP_PREFIX_LEN);
            if (tlen == namelen && memcmp(t + EXP_PREFIX_LEN, name, namelen) == 0) {
                snprintf(err, errlen, "%.*s: set more than once", (int)varlen, s);
                return -1;
            }
        }
    }

    int count = 0;
    size_t used = 0;
    for (const nn_exp_knob_t *k = knobs; k->name; k++) {
        for (const char *const *e = envp; e && *e; e++) {
            const char *s = *e;
            if (!is_exp_var(s)) continue;
            const char *eq = strchr(s + EXP_PREFIX_LEN, '=');
            const char *name = s + EXP_PREFIX_LEN;
            const size_t namelen = (size_t)(eq - name);
            if (strlen(k->name) != namelen || memcmp(k->name, name, namelen) != 0) continue;

            const char *value = eq + 1;
            if (!*value) {
                snprintf(err, errlen, "%s: empty value", s);
                return -1;
            }
            if (k->kind == NN_EXP_INT) {
                char *end = NULL;
                errno = 0;
                const long v = strtol(value, &end, 10);
                if (end == value || *end || errno == ERANGE) {
                    snprintf(err, errlen, "%s: not an integer", s);
                    return -1;
                }
                if ((double)v < k->min || (double)v > k->max) {
                    snprintf(err, errlen, "%s: outside [%g, %g]", s, k->min, k->max);
                    return -1;
                }
                *(int *)((char *)dst + k->offset) = (int)v;
            } else {
                char *end = NULL;
                errno = 0;
                const double v = strtod(value, &end);
                if (end == value || *end || !isfinite(v)) {
                    snprintf(err, errlen, "%s: not a finite number", s);
                    return -1;
                }
                if (v < k->min || v > k->max) {
                    snprintf(err, errlen, "%s: outside [%g, %g]", s, k->min, k->max);
                    return -1;
                }
                *(float *)((char *)dst + k->offset) = (float)v;
            }

            const size_t need = namelen + 1 + strlen(value) + (count ? 1u : 0u);
            if (used + need >= desclen) {
                snprintf(err, errlen, "%s: desc too small", s);
                return -1;
            }
            if (count) desc[used++] = ' ';
            memcpy(desc + used, k->name, namelen);
            used += namelen;
            desc[used++] = '=';
            memcpy(desc + used, value, strlen(value));
            used += strlen(value);
            desc[used] = '\0';
            count++;
        }
    }
    return count;
}

int nn_exp_prunes(const nn_exp_t *x) {
    return x && ((x->topk > 0 && x->topk < 8) || x->topk_min_w > 0 || x->topk_min_abs > 0 || x->topk_mass > 0);
}

int nn_exp_load(nn_exp_t *out, char *err, size_t errlen) {
    memset(out, 0, sizeof *out);
    out->spec_w = 16;
    out->spec_min = 0.5f;
    if (nn_exp_parse((const char *const *)environ, engine_knobs, out, out->desc, sizeof out->desc, err, errlen) < 0)
        return -1;
    if (out->attn_coop == 1) {
        snprintf(err, errlen, "NOMNOM_EXP_ATTN_COOP: must be 0, 2 or 3");
        return -1;
    }
    return 0;
}
