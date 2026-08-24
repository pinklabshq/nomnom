/* Packed trunk - M2.
 *
 * Layout (all little-endian):
 *   magic  "NNOMTRNK"
 *   u32    version = 1
 *   u32    page_size
 *   u32    n_runs
 *   u32    reserved
 *   u64    data_start (page-aligned)
 *   n_runs x { i32 layer (-1 = ungrouped), u32 pad, u64 off, u64 len }
 *   ... pad to page boundary ...
 *   runs, each page-aligned head and tail
 *
 * The offset table is BINARY at runtime on purpose: a real trunk's table is
 * read every process start and JSON parsing has no business there. The
 * receipts (tensor names, shard provenance) live in offsets.json beside it.
 */
#ifndef NN_TRUNK_H
#define NN_TRUNK_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int32_t  layer;      /* -1 = ungrouped (embeddings, norms, lm_head) */
    uint32_t pad;
    uint64_t off;        /* absolute file offset, page-aligned */
    uint64_t len;        /* payload length */
} nn_run_t;

typedef struct {
    int        fd;
    uint32_t   page;
    uint32_t   n_runs;
    uint64_t   data_start;
    uint64_t   file_size;
    nn_run_t  *runs;
} nn_trunk_t;

int  nn_trunk_open(nn_trunk_t *t, const char *path, char *err, size_t errsz);
void nn_trunk_close(nn_trunk_t *t);
/* Largest run that is NOT in [0, pinned_layers) - drives ring sizing. */
uint64_t nn_trunk_max_unpinned(const nn_trunk_t *t, int32_t max_pinned_layer);
/* Total bytes of runs whose layer < max_pinned_layer (the pin prefix). */
uint64_t nn_trunk_pinned_bytes(const nn_trunk_t *t, int32_t max_pinned_layer);

#endif /* NN_TRUNK_H */
