/* macOS IO backends - M2. F_NOCACHE pread + mmap/posix_madvise.
 * Both exist ONLY under __APPLE__; the portable subset never sees them
 * (operating rule 8.5). */
#if defined(__APPLE__)

#define _DARWIN_C_SOURCE 1
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include "io.h"

/* ---- F_NOCACHE pread ---------------------------------------------------- */

static void mac_noop_advise(nn_io_t *io, uint64_t off, size_t len) {
    (void)io; (void)off; (void)len;
}

static void nocache_close(nn_io_t *io) {
    if (io->ctx) {
        close(*(int *)io->ctx);
        free(io->ctx);
    }
    free(io);
}

static int nocache_pread(nn_io_t *io, void *dst, uint64_t off, size_t len,
                         char *err, size_t errsz) {
    size_t done = 0;
    if (errsz) err[0] = '\0';
    while (done < len) {
        const ssize_t r = pread(*(int *)io->ctx, (char *)dst + done,
                                len - done, (off_t)(off + done));
        if (r <= 0) {
            snprintf(err, errsz, "nocache: pread at %llu: %s",
                     (unsigned long long)(off + done),
                     r == 0 ? "unexpected EOF" : strerror(errno));
            return -1;
        }
        done += (size_t)r;
    }
    return 0;
}

nn_io_t *nn_io_nocache_open(const char *path, char *err, size_t errsz) {
    int *fdp = malloc(sizeof *fdp);
    nn_io_t *io;
    if (errsz) err[0] = '\0';
    if (!fdp) { snprintf(err, errsz, "oom"); return NULL; }
    *fdp = open(path, O_RDONLY);
    if (*fdp < 0) {
        snprintf(err, errsz, "nocache: open '%s': %s", path, strerror(errno));
        free(fdp);
        return NULL;
    }
    if (fcntl(*fdp, F_NOCACHE, 1) != 0) {
        snprintf(err, errsz, "nocache: F_NOCACHE '%s': %s", path, strerror(errno));
        close(*fdp);
        free(fdp);
        return NULL;
    }
    io = calloc(1, sizeof *io);
    if (!io) { close(*fdp); free(fdp); snprintf(err, errsz, "oom"); return NULL; }
    io->name   = "nocache";
    io->pread  = nocache_pread;
    io->advise = mac_noop_advise;
    io->close  = nocache_close;
    io->ctx    = fdp;
    return io;
}

#else
/* ISO C forbids empty translation units. */
typedef int nn_io_mac_unused_;
#endif /* __APPLE__ */
