/* IO backend registry + portable buffered baseline - M2.
 *
 * The buffered pread backend is the contract's reference mover: byte-exact
 * semantics, no cache games. Every exotic backend must beat it by more
 * than twice the measured noise floor or it does not ship as default.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <fcntl.h>

#include "io.h"

static int io_buffered_pread(nn_io_t *io, void *dst, uint64_t off, size_t len,
                             char *err, size_t errsz) {
    size_t done = 0;
    if (errsz) err[0] = '\0';
    while (done < len) {
        const ssize_t r = pread(io->ctx ? *(int *)io->ctx : -1,
                                (char *)dst + done, len - done,
                                (off_t)(off + done));
        if (r <= 0) {
            snprintf(err, errsz, "buffered: pread at %llu (%zu/%zu): %s",
                     (unsigned long long)(off + done), done, len,
                     r == 0 ? "unexpected EOF" : strerror(errno));
            return -1;
        }
        done += (size_t)r;
    }
    return 0;
}

static void io_noop_advise(nn_io_t *io, uint64_t off, size_t len) {
    (void)io; (void)off; (void)len;
}

static void io_fd_close(nn_io_t *io) {
    if (io->ctx) {
        close(*(int *)io->ctx);
        free(io->ctx);
    }
    free(io);
}

nn_io_t *nn_io_buffered_open(const char *path, char *err, size_t errsz) {
    int *fdp = malloc(sizeof *fdp);
    nn_io_t *io;
    if (errsz) err[0] = '\0';
    if (!fdp) { snprintf(err, errsz, "oom"); return NULL; }
    *fdp = open(path, O_RDONLY);
    if (*fdp < 0) {
        snprintf(err, errsz, "buffered: open '%s': %s", path, strerror(errno));
        free(fdp);
        return NULL;
    }
    io = calloc(1, sizeof *io);
    if (!io) { close(*fdp); free(fdp); snprintf(err, errsz, "oom"); return NULL; }
    io->name   = "buffered";
    io->pread  = io_buffered_pread;
    io->advise = io_noop_advise;
    io->close  = io_fd_close;
    io->ctx    = fdp;
    return io;
}

nn_io_t **nn_io_candidates(const char *path) {
    /* Caller frees each entry with ->close and the array itself.
     * Order is the platform best guess; measurement decides for real. */
    nn_io_t **list = calloc(8, sizeof *list);
    char err[256];
    size_t n = 0;
    if (!list) return NULL;
#if defined(__APPLE__)
    if ((list[n] = nn_io_nocache_open(path, err, sizeof err)) != NULL) n++;
#endif
#if defined(__linux__)
    if ((list[n] = nn_io_direct_open(path, err, sizeof err)) != NULL) n++;
#endif
    {
        /* mmap variant exists on every POSIX platform */
        nn_io_t *m = nn_io_mmap_open(path, err, sizeof err);
        int dup = 0;
        size_t i;
        for (i = 0; i < n; i++)
            if (m && strcmp(list[i]->name, m->name) == 0) dup = 1;
        if (m && !dup) list[n++] = m;
        else if (m) m->close(m);
    }
    if ((list[n] = nn_io_buffered_open(path, err, sizeof err)) != NULL) n++;
    return list;
}
