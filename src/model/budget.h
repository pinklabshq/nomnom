/* budget - how many expert bytes to keep in memory: the always-resident dense weights, one context
 * and the fixed scratch have to fit the GPU's working set beside what other processes hold on the GPU
 * and a small margin, and the RAM the running apps leave; what is left decides between every expert
 * resident and an expert cache streamed from the file. Pure C. */
#ifndef NN_BUDGET_H
#define NN_BUDGET_H

#include <stddef.h>
#include <stdint.h>

#include "gpu/abi.h"
#include "nomnom/nomnom.h"

/* smallest expert cache worth streaming around: a smaller cache reads so much per token that the
 * expert reads dominate the step */
#define NN_BUDGET_FLOOR 4000000000ull
/* kept free beside the model on the GPU's wired limit */
#define NN_WS_HEADROOM_MB 512
/* a raised wired limit must leave the system at least this much RAM */
#define NN_OS_RESERVE_MB 3072
/* RAM the plan leaves free beside the memory held and the half of other apps' memory left after compression */
#define NN_APP_RESERVE_MB 1536
/* resident expert layers leave the streamed pool at least this share of the streamed bytes; measured
 * as the point where fewer hops stop paying for the extra reads */
#define NN_STREAM_SHARE 0.5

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

/* one expert layer's memory shape: every expert byte in the checkpoint, and one expert's aligned slot */
typedef struct {
    int xfmt; /* NN_QFMT_NVFP4 or NN_QFMT_MXFP8 */
    uint64_t bytes;
    uint64_t slot_bytes;
    int fixed; /* resident by construction at compact precision: never streamed, its bytes are in dense */
} nn_budget_layer_t;

typedef struct {
    int nresident;
    uint64_t resident_bytes;
    uint64_t pool_bytes;
    uint64_t streamed_bytes;
    uint64_t floor_bytes;
} nn_budget_split_t;

typedef struct {
    uint64_t ws;                      /* the GPU working set (Metal's recommendedMaxWorkingSetSize) */
    uint64_t ram;                     /* physical memory, which bounds how far the wired limit can be raised */
    uint64_t gpu_used;                /* GPU memory other processes hold now; it counts against the same wired limit */
    uint64_t held;                    /* RAM wired now (kernel, other processes, GPU memory) plus what the
                                         compressor occupies; none of it can make room */
    uint64_t apps;                    /* anonymous memory apps hold now; macOS can compress about half of it away */
    uint64_t dense;                   /* resident non-expert weights, the input embedding excluded */
    uint64_t embed;                   /* every input embedding byte in the checkpoint */
    uint64_t experts;                 /* every expert byte in the checkpoint */
    uint64_t ctx;                     /* one context */
    uint64_t scratch;                 /* prefill scratch plus the rollback capture in Full mode */
    uint64_t scratch_cached;          /* the same in cache mode, where the chunk is longer */
    uint64_t embed_stage;             /* cache mode's embedding staging; only a cache plan pays it */
    const nn_budget_layer_t *xlayers; /* NULL: no resident-layer split */
    int n_xlayers, loop_start, loop_end;
    uint64_t xE;
    uint64_t compact_saving; /* checkpoint bytes a compact open does not keep; 0 at official precision */
} nn_budget_in_t;

typedef struct {
    int full;              /* 1 = every expert resident */
    uint64_t cache;        /* expert bytes in memory; == the input's experts when full */
    nn_budget_tier_t tier; /* the tier the request named */
    double share;          /* cache / experts */
    uint64_t dense;        /* resident non-expert bytes */
    uint64_t weight_bytes; /* dense + embed + experts: the weights Full keeps resident */
    uint64_t full_bytes;   /* weight_bytes + one context and the fixed scratch */
    uint64_t experts;      /* every streamable expert byte the request plans over */
    uint64_t compact_saving; /* checkpoint bytes compact precision would not keep */
    uint64_t raise_mb;     /* the wired limit that would run Full when the working set kept it from Full and
                              this Mac can give the GPU that much; 0 otherwise */
    int xsplit;            /* x is a resident/streamed split of cache */
    nn_budget_split_t x;
} nn_budget_t;

/* Parses auto, full, balanced, lite, or a positive decimal number of GB (bytes = value * 1e9).
 * Anything else, including zero, negative numbers and trailing characters, returns -1. */
int nn_budget_parse(const char *s, nn_budget_req_t *out);

/* Decides whether the model runs with every expert resident or with an expert cache, and how large
 * that cache is; the tier named by req. NN_OK, or NN_E_UNSUPPORTED with err naming the GB the
 * setting needs and the GB left for it: by the GPU, or by the apps running, with how much to close. */
int nn_budget_plan(const nn_budget_in_t *in, const nn_budget_req_t *req, nn_budget_t *out, char *err, size_t errlen);

/* Splits expert-memory bytes into whole resident layers and the streamed pool. Layers are added in
 * layer order: the loop range first, then the other NVFP4 layers, then MXFP8. A fixed layer is
 * resident by construction, is never taken from bytes, and counts in resident_bytes. resident has n
 * entries. Pure C, no allocation. */
void nn_budget_resident_layers(const nn_budget_layer_t *layers,
                               int n,
                               int loop_start,
                               int loop_end,
                               uint64_t E,
                               uint64_t bytes,
                               uint8_t *resident,
                               nn_budget_split_t *out);

/* Writes the startup description of a successful plan. With raise_mb, a second line names the wired
 * limit that runs every expert resident. 0, or -1 when out is too small. */
int nn_budget_describe(const nn_budget_t *b, char *out, size_t n);
/* "full" for a Full plan, else the requested tier: "auto", "balanced", "lite" or "custom"; static */
const char *nn_budget_tier_name(const nn_budget_t *b);

#endif
