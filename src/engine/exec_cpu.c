/* exec_cpu.c - pool v2 chunk-claim scheduler over the op list (Phase F2;
 * exec_cpu.h).
 *
 * The op list arrives in dependency-epoch order (builder guarantee: every
 * op's deps live in strictly earlier epochs). Execution walks epochs;
 * within an epoch, workers CLAIM (op, chunk) items from one atomic cursor
 * - a barrier only at epoch boundaries, which are exactly the true
 * dependencies (plan SS3 F2; SYSTEM_DESIGN SS7.4).
 *
 * The per-chunk work function (eng_exec_chunk) and the chunk counts
 * (eng_op_chunks) live in engine.c - they need the resolved weights and
 * buffer layout. This file is the scheduler + barrier counter.
 */
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdatomic.h>

#include "pipeline.h"

#include "exec_cpu.h"
#include "ctx.h"
#include "eng_kern.h"

/* provided by engine.c */
int eng_op_chunks(nn_ctx_t *cx, int op_idx);
void eng_exec_chunk(nn_ctx_t *cx, int op_idx, int chunk);

struct nn_exec_cpu {
    nn_ctx_t *cx;
    nn_pw_t  *pw;
    int       nth;          /* exposed: banner + engine */
    long      barriers;
    int       start, end;        /* current epoch op range */
    atomic_int next_item;        /* claim cursor */
    int       total_items;
};

static void epoch_job(size_t p, void *arg) {
    nn_exec_cpu_t *e = arg;
    (void)p;
    for (;;) {
        const int item = atomic_fetch_add(&e->next_item, 1);
        if (item >= e->total_items) return;
        /* items are op-major, chunk-minor: op = start + item / chunks */
        extern int eng_op_chunks_at(nn_ctx_t *cx, int op_idx);
        int op_idx = e->start;
        int remaining = item;
        for (; op_idx < e->end; op_idx++) {
            const int c = eng_op_chunks_at(e->cx, op_idx);
            if (remaining < c) break;
            remaining -= c;
        }
        if (op_idx >= e->end) return;
        eng_exec_chunk(e->cx, op_idx, remaining);
    }
}

int nn_exec_cpu_create(nn_exec_cpu_t **out, const nn_oplist_t *l,
                       nn_ctx_t *cx, const nn_exec_cpu_opts *opts) {
    if (!out || !l || !cx) return -1;
    *out = NULL;
    nn_exec_cpu_t *e = calloc(1, sizeof *e);
    if (!e) return -1;
    e->cx = cx;
    e->nth = opts && opts->n_threads > 0 ? opts->n_threads : cx->n_threads;
    if (e->nth <= 0) e->nth = 1;
    if (nn_pw_init(&e->pw, e->nth) != 0) { free(e); return -1; }
    *out = e;
    return 0;
}

int nn_exec_cpu_run(nn_exec_cpu_t *e, int from_op, int to_op) {
    if (!e || from_op < 0 || to_op > nn_oplist_op_count(e->cx->opl))
        return -1;
    int from = from_op;
    while (from < to_op) {
        /* one dependency epoch: ops until one that depends on an op at
         * or after `from` (the builder keeps epochs contiguous) */
        int end = from + 1;
        while (end < to_op) {
            const nn_op_t *op = nn_oplist_op(e->cx->opl, end);
            int in_epoch = 1;
            for (int d = 0; d < op->ndeps; d++)
                if (op->deps[d] >= from) { in_epoch = 0; break; }
            if (!in_epoch) break;
            end++;
        }
        e->start = from;
        e->end = end;
        int total = 0;
        for (int i = from; i < end; i++) total += eng_op_chunks_at(e->cx, i);
        e->total_items = total;
        atomic_store(&e->next_item, 0);
        if (e->nth > 1 && total > 1) {
            nn_pw_begin(e->pw, (size_t)e->nth, epoch_job, e);
            nn_pw_wait(e->pw);
        } else {
            epoch_job(0, e);
        }
        e->barriers++;
        from = end;
    }
    return 0;
}

int nn_exec_cpu_barrier_count(nn_exec_cpu_t *e) { return e ? e->barriers : 0; }

void nn_exec_cpu_free(nn_exec_cpu_t *e) {
    if (!e) return;
    if (e->pw) nn_pw_free(e->pw);
    free(e);
}

int nn_exec_cpu_threads(nn_exec_cpu_t *e) { return e ? e->nth : 0; }
