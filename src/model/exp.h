/* exp - experimental runtime knobs: NOMNOM_EXP_<NAME>=<value> environment variables, read once at
 * model open. Every knob is off by default; with none set the engine runs as built. */
#ifndef NN_EXP_H
#define NN_EXP_H

#include <stddef.h>

typedef enum { NN_EXP_INT, NN_EXP_FLOAT } nn_exp_kind_t;

typedef struct {
    const char *name; /* the part after NOMNOM_EXP_; NULL ends a table */
    nn_exp_kind_t kind;
    size_t offset;   /* of the int or float field it sets in the destination struct */
    double min, max; /* accepted values, inclusive */
} nn_exp_knob_t;

/* Parses every "NOMNOM_EXP_<NAME>=<value>" string of envp (NULL-terminated; other strings are
 * ignored) against knobs, writing each value into dst at its knob's offset. desc receives the knobs
 * that were set as "NAME=value" pairs separated by one space, in table order, with each value as
 * written in the environment ("" when none). An unknown name, an empty value, a value that does not
 * parse completely (strtol base 10 for NN_EXP_INT, strtod for NN_EXP_FLOAT, which must also be
 * finite), a value outside [min, max], or a desc that would not fit desclen fails with err set to a
 * message naming the variable. Returns the number of knobs set, or -1. dst fields of knobs not set
 * are left untouched. */
int nn_exp_parse(const char *const *envp,
                 const nn_exp_knob_t *knobs,
                 void *dst,
                 char *desc,
                 size_t desclen,
                 char *err,
                 size_t errlen);

/* The engine's knobs; desc lists the ones set. TOPK*: the router keeps fewer experts per visit
 * (gpu/abi.h, router: TOPK is keep_k, TOPK_MIN_W min_rel, TOPK_MIN_ABS min_abs, TOPK_MASS mass,
 * TOPK_RENORM renorm). KV_FP8: new K and V elements take e4m3 values (gpu/abi.h NN_FC_KV_FP8).
 * SPEC: greedy prompt-lookup speculative decoding, SPEC_W rows per verify step, SPEC_MIN the adaptive
 * gate's minimum expected accepted drafts. */
typedef struct {
    int topk, topk_renorm, kv_fp8, unembed_proxy;
    float topk_min_w, topk_min_abs, topk_mass;
    int spec, spec_w;
    float spec_min;
    char desc[256];
} nn_exp_t;

/* nonzero when any TOPK* knob changes the routing */
int nn_exp_prunes(const nn_exp_t *x);
/* nonzero when a knob changes what the multi-row kernels would have to compute */
int nn_exp_rows_unsupported(const nn_exp_t *x);

/* nn_exp_parse over the process environment (extern char **environ) and the engine's knob table,
 * into *out after zeroing it and applying the engine defaults. 0, or -1 with err set. */
int nn_exp_load(nn_exp_t *out, char *err, size_t errlen);

#endif /* NN_EXP_H */
