/* Expert cache - M3.
 *
 * Arena of fixed slots with THREE states (EMPTY / INFLIGHT / RESIDENT).
 * Batch path per token step:
 *   1. reserve serially        (state -> INFLIGHT, dup requests collapse)
 *   2. collect misses, SORT by disk offset
 *   3. COALESCE back-to-back tensors into one synthetic big read
 *   4. parallel loads (worker pool)
 *   5. publish                 (state -> RESIDENT)
 *
 * Eviction is LRU among RESIDENT entries not requested by the current
 * batch. Policy EXPLORATION lives in tools/trace_replay.py (LRU / Belady /
 * pin+LRU across capacities); the engine ships the measured winner, not a
 * guess. Stats counters exist so retention math can be checked to the
 * decimal against byte-derived numbers (acceptance).
 */
#ifndef NN_ECACHE_H
#define NN_ECACHE_H

#include <stddef.h>
#include <stdint.h>
#include <pthread.h>

#include "io.h"

typedef enum { EC_EMPTY = 0, EC_INFLIGHT, EC_RESIDENT } ec_state_t;

typedef struct {
    uint64_t off;    /* disk offset of expert weights */
    size_t   len;    /* payload bytes */
} ec_desc_t;

typedef struct {
    uint64_t off;
    size_t   len;
} ec_span_t;         /* one (possibly coalesced) read job */

typedef struct {
    nn_io_t       *io;
    ec_desc_t     *descs;
    size_t         n_entries;

    unsigned char *arena;        /* n_slots * slot_size, single block */
    size_t         slot_size;
    int            n_slots;
    int           *slot_entry;   /* slot -> entry id or -1 */
    int           *entry_slot;   /* entry -> slot or -1 */
    ec_state_t    *entry_state;
    uint64_t      *last_use;     /* LRU stamp per entry */
    uint64_t       clk;

    pthread_mutex_t mu;
    pthread_cond_t  cv_progress;

    /* stats (guarded by mu where mutated on workers) */
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint64_t reads_issued;       /* post-coalescing syscalls */
    uint64_t bytes_read;
    uint64_t hit_bytes;         /* bytes served already-resident */
    uint64_t coalesced_savings;  /* reads that WOULD have been issued */
} nn_ecache_t;

int  nn_ecache_init(nn_ecache_t *c, nn_io_t *io, const ec_desc_t *descs,
                    size_t n_entries, int n_slots, char *err, size_t errsz);
void nn_ecache_free(nn_ecache_t *c);

/* Batch prefetch for one token step's routed experts. Returns 0 when every
 * requested entry is RESIDENT. Loud failure on IO errors or oversize. */
int  nn_ecache_prefetch_batch(nn_ecache_t *c, const uint32_t *ids, size_t n,
                              char *err, size_t errsz);

/* Pointer into the arena for a RESIDENT entry (NULL + err if not resident). */
const void *nn_ecache_get(nn_ecache_t *c, uint32_t id, char *err, size_t errsz);

#endif /* NN_ECACHE_H */
