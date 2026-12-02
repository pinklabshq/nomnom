/* budget - how many expert bytes to keep in memory: the always-resident dense weights, one context
 * and the fixed scratch have to fit the GPU's working set beside what other processes hold on the GPU
 * and a small margin, and what is left decides between every
 * expert resident and an expert cache streamed from the file. The system RAM other apps hold is not
 * counted: macOS compresses or swaps it to make room, as it does for Full. Pure C. */
#ifndef NN_BUDGET_H
#define NN_BUDGET_H

#include <stddef.h>
#include <stdint.h>

#include "nomnom/nomnom.h"

/* smallest expert cache worth streaming around: a smaller cache reads so much per token that the
 * expert reads dominate the step */
#define NN_BUDGET_FLOOR 4000000000ull
/* kept free beside the model on the GPU's wired limit */
#define NN_WS_HEADROOM_MB 512
/* a raised wired limit must leave the system at least this much RAM */
#define NN_OS_RESERVE_MB 3072

typedef enum {
    NN_BUDGET_AUTO = 0, /* full when it fits, otherwise the whole room */
    NN_BUDGET_FULL,
    NN_BUDGET_BALANCED,
    NN_BUDGET_LITE,
    NN_BUDGET_GB
} nn_budget_tier_t;

typedef struct {
    nn_budget_tier_t tier;
    uint64_t bytes; /* cache bytes when tier is NN_BUDGET_GB */
} nn_budget_req_t;

typedef struct {
    uint64_t ws;          /* the GPU working set (Metal's recommendedMaxWorkingSetSize) */
    uint64_t ram;         /* physical memory, which bounds how far the wired limit can be raised */
    uint64_t gpu_used;    /* GPU memory other processes hold now; it counts against the same wired limit */
    uint64_t dense;       /* resident non-expert weights, the input embedding excluded */
    uint64_t embed;       /* every input embedding byte in the checkpoint */
    uint64_t experts;     /* every expert byte in the checkpoint */
    uint64_t ctx;         /* one context */
    uint64_t scratch;     /* prefill scratch plus the rollback capture */
    uint64_t embed_stage; /* cache mode's embedding staging; only a cache plan pays it */
} nn_budget_in_t;

typedef struct {
    int full;              /* 1 = every expert resident */
    uint64_t cache;        /* expert bytes in memory; == the input's experts when full */
    nn_budget_tier_t tier; /* the tier the request named */
    double share;          /* cache / experts */
    uint64_t dense;        /* resident non-expert bytes */
    uint64_t weight_bytes; /* dense + embed + experts: the weights Full keeps resident */
    uint64_t full_bytes;   /* weight_bytes + one context and the fixed scratch */
    uint64_t raise_mb;     /* the wired limit that would run Full when the working set kept it from Full and
                              this Mac can give the GPU that much; 0 otherwise */
} nn_budget_t;

/* Parses auto, full, balanced, lite, or a positive decimal number of GB (bytes = value * 1e9).
 * Anything else, including zero, negative numbers and trailing characters, returns -1. */
int nn_budget_parse(const char *s, nn_budget_req_t *out);

/* Decides whether the model runs with every expert resident or with an expert cache, and how large
 * that cache is; the tier named by req. NN_OK, or NN_E_UNSUPPORTED with err naming the GB the
 * setting needs and the GB the GPU may use. */
int nn_budget_plan(const nn_budget_in_t *in, const nn_budget_req_t *req, nn_budget_t *out, char *err, size_t errlen);

/* Writes the startup description of a successful plan. With raise_mb, a second line names the wired
 * limit that runs every expert resident. 0, or -1 when out is too small. */
int nn_budget_describe(const nn_budget_t *b, char *out, size_t n);
/* "full" for a Full plan, else the requested tier: "auto", "balanced", "lite" or "custom"; static */
const char *nn_budget_tier_name(const nn_budget_t *b);

#endif
