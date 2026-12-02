/* xcache - a fixed pool of expert slots in shared Metal memory. Slots hold one expert's four parts
 * read straight from the checkpoint shards, per format, with one LRU list per format. ObjC (ARC).
 * Not thread-safe: one service thread owns every call except nn_xcache_stats, which copies the
 * counters under their lock. */
#ifndef NN_XCACHE_H
#define NN_XCACHE_H

#import <Metal/Metal.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>

#include "model/weights.h"

typedef struct {
    uint64_t grants, hits, misses, bytes_read;
    double read_s;
    uint64_t pool_bytes;
    int slots[2]; /* by NN_QFMT_NVFP4 / NN_QFMT_MXFP8 */
} nn_xcache_stats_t;

typedef struct {
    int present;
    uint64_t raw[NN_XPARTS], part_off[NN_XPARTS];
    uint64_t payload, slot_bytes;
    int slots, nseg;
    id<MTLBuffer> __strong *seg;
    int32_t *slot_seg;
    uint64_t *slot_off;
    int32_t *free_next, free_head;
    int32_t *lru_prev, *lru_next, lru_head, lru_tail;
    int16_t *owner_layer, *owner_expert;
    uint8_t *pinned;
} nn_xcache_fmt_t;

typedef struct nn_xcache {
    nn_weights_t *w;
    int E;
    int fd[HF_MAX_SHARDS];
    int16_t *slot_of; /* [NN_LAYERS][E], per layer; -1 when absent */
    nn_xcache_fmt_t fmt[2];
    id residency;
    pthread_mutex_t st_lock; /* counters only; the service thread still owns the pool itself */
    nn_xcache_stats_t st;
} nn_xcache_t;

/* Creates a pool of bytes shared between the streamed layers' expert formats in proportion to their
 * checkpoint bytes. Every streamed format gets at least E slots or the open fails with NN_E_UNSUPPORTED.
 * Nothing is preloaded. NN_OK, or NN_E_* with err set. */
int nn_xcache_new(nn_xcache_t **out, nn_weights_t *w, nn_gpu_t *g, uint64_t bytes, char *err, size_t errlen);
/* the smallest pool that holds E slots of every streamed format w has */
uint64_t nn_xcache_floor_bytes(const nn_weights_t *w);
void nn_xcache_free(nn_xcache_t *c, nn_gpu_t *g);

/* Makes experts ids[0..n) of layer present and writes their four addresses into w->xtab. ids may
 * repeat; unique hits and misses are counted once. Misses read the checkpoint in parallel and evict
 * free slots first, then the least recently used expert of the same format that the grant itself does
 * not need. NN_OK, or NN_E_* with err set. */
int nn_xcache_grant(nn_xcache_t *c, int layer, const int32_t *ids, int n, char *err, size_t errlen);
void nn_xcache_stats(nn_xcache_t *c, nn_xcache_stats_t *out);

#endif /* NN_XCACHE_H */
