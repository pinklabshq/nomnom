/* Streaming ring - M2 (the heart).
 *
 * Pinned prefix + rotating slots: cyclic scans defeat LRU completely
 * (it evicts exactly what is needed next), so residency is DETERMINISTIC.
 * Layers [0, pinned_layers) are loaded once and never evicted; everything
 * above streams through n_slots rotating buffers, prefetched one layer
 * ahead while compute runs, with the fraction of wall-clock spent waiting
 * on I/O tracked explicitly - a plan that waits is a plan that lies.
 */
#ifndef NN_RING_H
#define NN_RING_H

#include <stddef.h>
#include <stdint.h>
#include <pthread.h>

#include "io.h"

typedef enum { SLOT_EMPTY = 0, SLOT_INFLIGHT, SLOT_READY } slot_state_t;

typedef struct {
    uint64_t off;
    uint64_t len;
} ring_job_t;

typedef struct {
    nn_io_t       *io;
    unsigned char **bufs;        /* n_slots page-aligned buffers */
    size_t         slot_size;
    int            n_slots;
    uint64_t      *slot_off;     /* file offset held per slot */
    size_t        *slot_len;
    slot_state_t  *slot_state;

    /* single-slot synchronous path state */
    uint64_t last_off;
    size_t   last_len;

    /* prefetch worker */
    pthread_t        worker;
    pthread_mutex_t  mu;
    pthread_cond_t   cv_submit;
    pthread_cond_t   cv_done;
    ring_job_t       job;        /* the one queued job */
    int              job_pending;
    int              job_err;    /* 0 ok, -1 failed (err text in job_errbuf) */
    char             job_errbuf[256];
    int              shutdown;

    double wait_s;               /* wall-clock blocked on slot readiness */
    double io_s;                 /* time the mover itself spent in read()  */
} nn_ring_t;

int  nn_ring_init(nn_ring_t *r, nn_io_t *io, int n_slots, size_t slot_size,
                  char *err, size_t errsz);
void nn_ring_free(nn_ring_t *r);

/* Synchronous fetch: returns pointer into a ring slot holding [off,len).
 * Invalidated by the next call. Fails loudly on IO error or oversized len. */
const void *nn_ring_get(nn_ring_t *r, uint64_t off, size_t len,
                        char *err, size_t errsz);

/* Async prefetch of the NEXT span while compute consumes the current one.
 * Overlaps with a previous get(); nn_ring_get on the prefetched span then
 * only pays the wait if the disk lost the race. */
int  nn_ring_prefetch(nn_ring_t *r, uint64_t off, size_t len, char *err, size_t errsz);

/* Fixed-point planner: choose pinned prefix bytes and slot size such that
 * pinned_bytes + n_slots*slot_size <= budget AND slot_size >= max unpinned
 * run. Iterates pinned-count <-> slot-size to a fixed point as the plan doc
 * demands. Returns 0 with outputs set; refuses loudly when impossible. */
int  nn_ring_plan(uint64_t budget, uint64_t max_unpinned_run,
                  uint64_t min_slot, int n_slots,
                  size_t *out_slot_size, uint64_t *out_max_pinned_bytes,
                  char *err, size_t errsz);

#endif /* NN_RING_H */
