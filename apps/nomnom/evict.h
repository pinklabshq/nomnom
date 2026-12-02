/* evict - drop a checkpoint's pages from the page cache so a cache-mode benchmark reads its experts
 * from the SSD. CPU only: no model, no GPU, no Metal. */
#ifndef NN_EVICT_H
#define NN_EVICT_H

#include <stddef.h>

typedef struct {
    int shards;      /* shard files mapped and evicted */
    size_t pages;    /* their pages, 16 KB on Apple Silicon */
    size_t resident; /* pages still in the page cache afterwards */
} cli_evict_t;

/* Counts into *resident the pages of [map, map + size), a shared file mapping, that are in the page
 * cache. 0, or -1 with errno set when mincore or the allocation fails. */
int cli_resident_pages(const void *map, size_t size, size_t *resident);

/* Drops those pages from the page cache and counts the pages still resident: 0 when the eviction
 * worked. 0, or -1 with errno set when msync or the count fails. */
int cli_evict_pages(void *map, size_t size, size_t *resident);

/* Maps every shard of the checkpoint at dir and evicts its pages; counts *out over all of them. 0, or
 * -1 with err set when the checkpoint cannot be read or a shard cannot be evicted or counted. */
int cli_evict_checkpoint(const char *dir, cli_evict_t *out, char *err, size_t errlen);

#endif
