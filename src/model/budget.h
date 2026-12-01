/* budget - how many expert bytes to keep in memory: the always-resident dense weights, one context
 * and the prefill scratch have to fit the GPU's working set beside today's free memory, and what is
 * left decides between every expert resident and an expert cache streamed from the file. Pure C. */
#ifndef NN_BUDGET_H
#define NN_BUDGET_H

#include <stddef.h>
#include <stdint.h>

#include "nomnom/nomnom.h"

/* smallest expert cache worth streaming around: a smaller cache reads so much per token that the
 * expert reads dominate the step */
#define NN_BUDGET_FLOOR 4000000000ull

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
    uint64_t ws;      /* the GPU working set (Metal's recommendedMaxWorkingSetSize) */
    uint64_t avail;   /* memory available to the process now */
    uint64_t reserve; /* kept free beside avail, which already leaves out what the OS and apps use */
    uint64_t dense;   /* resident non-expert weights, the input embedding excluded */
    uint64_t embed;   /* the input embedding, resident only in Full */
    uint64_t experts; /* every expert byte in the checkpoint */
    uint64_t ctx;     /* one context */
    uint64_t scratch; /* the prefill scratch */
} nn_budget_in_t;

typedef struct {
    int full;              /* 1 = every expert resident */
    uint64_t cache;        /* expert bytes in memory; == the input's experts when full */
    nn_budget_tier_t tier; /* the tier the request named */
    double share;          /* cache / experts */
} nn_budget_t;

/* Parses auto, full, balanced, lite, or a positive decimal number of GB (bytes = value * 1e9).
 * Anything else, including zero, negative numbers and trailing characters, returns -1. */
int nn_budget_parse(const char *s, nn_budget_req_t *out);

/* Decides whether the model runs with every expert resident or with an expert cache, and how large
 * that cache is; the tier named by req. NN_OK, or NN_E_UNSUPPORTED with err naming the GB the
 * setting needs and the GB available. */
int nn_budget_plan(const nn_budget_in_t *in, const nn_budget_req_t *req, nn_budget_t *out, char *err, size_t errlen);

/* free + inactive + purgeable + speculative pages, in bytes; 0 when the host will not say */
uint64_t nn_mem_available(void);

#endif
