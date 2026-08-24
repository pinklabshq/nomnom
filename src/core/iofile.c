/* Aligned window reader - M1.
 *
 * Contract #5: page size comes from the OS via sysconf(_SC_PAGESIZE)
 * (Apple Silicon = 16384; never hardcode 4096). A read request is widened
 * OUTWARD to the enclosing aligned window; the caller receives a pointer to
 * the payload inside the window buffer. The final window of a file may
 * extend past EOF - short windows are tolerated, reported via *got.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>

#include "nomnom/nomnom.h"

int nn_page_size(void) {
    const long pg = sysconf(_SC_PAGESIZE);
    return pg > 0 ? (int)pg : 4096;
}

int nn_wr_init(nn_winreader_t *wr, int fd, size_t window_bytes, char *err, size_t errsz) {
    memset(wr, 0, sizeof *wr);
    wr->fd = fd;
    if (errsz) err[0] = '\0';
    if (fd < 0) { snprintf(err, errsz, "nn_wr_init: bad fd"); return -1; }
    wr->page = (size_t)nn_page_size();
    if ((wr->page & (wr->page - 1)) != 0) {
        snprintf(err, errsz, "nn_wr_init: page size %zu is not a power of two", wr->page);
        return -1;
    }
    if (window_bytes == 0 || window_bytes > (size_t)1 << 34) {
        snprintf(err, errsz, "nn_wr_init: implausible window %zu bytes", window_bytes);
        return -1;
    }
    /* window buffer spans whole pages so every aligned window fits exactly */
    wr->bufsz = ((window_bytes + wr->page - 1) / wr->page) * wr->page;
    wr->buf = malloc(wr->bufsz);
    if (!wr->buf) {
        snprintf(err, errsz, "nn_wr_init: out of memory for %zu-byte window", wr->bufsz);
        return -1;
    }
    return 0;
}

void nn_wr_free(nn_winreader_t *wr) {
    free(wr->buf);
    memset(wr, 0, sizeof *wr);
    wr->fd = -1;
}

/* Returns pointer to payload of len bytes starting at off; *got may be less
 * than len only when EOF truncates the final window.
 *   ok        -> non-NULL pointer
 *   clean EOF -> NULL, err empty, *got == 0      (off at/after end of file)
 *   error     -> NULL, err filled                (caller must treat as fatal)
 */
const void *nn_wr_get(nn_winreader_t *wr, uint64_t off, size_t len, size_t *got,
                      char *err, size_t errsz) {
    uint64_t wstart;
    size_t want;
    ssize_t r;

    if (errsz) err[0] = '\0';
    if (got) *got = 0;
    if (wr->fd < 0 || !wr->buf) { snprintf(err, errsz, "nn_wr_get: reader not initialized"); return NULL; }

    /* stat-free EOF check would cost another syscall per call; instead rely on
     * pread returning 0 at/after EOF (below) - that IS the tolerance path. */

    if (len == 0) {
        static unsigned char empty; /* harmless single byte for a valid ptr */
        return &empty;
    }
    if (len > wr->bufsz) {
        snprintf(err, errsz, "nn_wr_get: request %zu exceeds window %zu (raise nn_wr_init window)",
                 len, wr->bufsz);
        return NULL;
    }

    wstart = off & ~(uint64_t)(wr->page - 1);          /* widen DOWN to page */
    {
        const uint64_t wend_raw = off + (uint64_t)len;
        const uint64_t wend = (wend_raw + wr->page - 1) & ~(uint64_t)(wr->page - 1); /* widen UP */
        want = (size_t)(wend - wstart);
        if (want > wr->bufsz) want = wr->bufsz;         /* clamp to capacity */
    }

    r = pread(wr->fd, wr->buf, want, (off_t)wstart);
    if (r < 0) {
        snprintf(err, errsz, "nn_wr_get: pread at %llu failed: %s",
                 (unsigned long long)wstart, strerror(errno));
        return NULL;
    }
    if (r == 0) {
        /* at or past EOF: clean tolerance path */
        wr->win_off = wstart;
        wr->win_valid = 0;
        return NULL;
    }
    wr->win_off = wstart;
    wr->win_valid = (size_t)r;

    {
        const size_t within = (size_t)(off - wstart);
        if (within >= wr->win_valid) return NULL;       /* window starts beyond EOF */
        {
            const size_t avail = wr->win_valid - within;
            if (got) *got = avail < len ? avail : len;
            return wr->buf + within;
        }
    }
}
