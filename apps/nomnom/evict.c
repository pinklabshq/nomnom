#include "evict.h"

#include <errno.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "format/hf.h"
#include "nomnom/nomnom.h"

static size_t page_bytes(void) {
    const long p = sysconf(_SC_PAGESIZE);
    return p > 0 ? (size_t)p : 16384;
}

static size_t page_count(size_t size) {
    const size_t p = page_bytes();
    return (size + p - 1) / p;
}

int cli_resident_pages(const void *map, size_t size, size_t *resident) {
    *resident = 0;
    if (!map || !size) return 0;
    const size_t n = page_count(size);
    char *vec = malloc(n);
    if (!vec) return -1;
    if (mincore((void *)map, size, vec) != 0) {
        free(vec);
        return -1;
    }
    for (size_t i = 0; i < n; i++) *resident += (vec[i] & 1) != 0;
    free(vec);
    return 0;
}

int cli_evict_pages(void *map, size_t size, size_t *resident) {
    *resident = 0;
    if (!map || !size) return 0;
    /* MS_INVALIDATE drops the clean file pages of the shared mapping from the unified buffer cache;
     * msync without it would only write back. */
    if (msync(map, size, MS_INVALIDATE) != 0) return -1;
    return cli_resident_pages(map, size, resident);
}

int cli_evict_checkpoint(const char *dir, cli_evict_t *out, char *err, size_t errlen) {
    memset(out, 0, sizeof *out);
    hf_model_t *hf = NULL;
    const int rc = hf_open(&hf, dir, err, errlen);
    if (rc != NN_OK) return -1;
    for (int i = 0; i < hf->n_shards; i++) {
        if (!hf->shards[i].map || !hf->shards[i].size) continue;
        out->shards++;
        out->pages += page_count(hf->shards[i].size);
        size_t left = 0;
        if (cli_evict_pages((void *)hf->shards[i].map, hf->shards[i].size, &left) != 0) {
            snprintf(err, errlen, "shard %d: %s", i, strerror(errno));
            hf_close(hf);
            return -1;
        }
        out->resident += left;
    }
    hf_close(hf);
    return 0;
}
