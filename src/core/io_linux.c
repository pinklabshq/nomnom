/* Linux O_DIRECT backend - M2.
 *
 * O_DIRECT demands sector-aligned buffers, offsets and lengths. The engine
 * hands us arbitrary spans, so this backend reads the enclosing aligned
 * window and copies the payload out ("aligned-window fixups"). Cost is one
 * memcpy - measured against nocache/mmap before claiming any win.
 */
#if defined(__linux__)

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>

#include "io.h"

typedef struct {
    int fd;
    long block;              /* fs block size for alignment */
    unsigned char *buf;      /* aligned scratch window */
    size_t bufsz;
} direct_ctx_t;

static void direct_noop_advise(nn_io_t *io, uint64_t off, size_t len) {
    (void)io; (void)off; (void)len;
}

static void direct_close(nn_io_t *io) {
    direct_ctx_t *d = io->ctx;
    if (d) {
        if (d->buf) free(d->buf);
        if (d->fd >= 0) close(d->fd);
        free(d);
    }
    free(io);
}

static int direct_pread(nn_io_t *io, void *dst, uint64_t off, size_t len,
                        char *err, size_t errsz) {
    direct_ctx_t *d = io->ctx;
    const uint64_t aoff = off & ~((uint64_t)d->block - 1u);
    const size_t span = len + (size_t)(off - aoff);
    const size_t aspan = (span + (size_t)d->block - 1u) & ~((size_t)d->block - 1u);
    size_t done = 0;

    if (errsz) err[0] = '\0';
    if (aspan > d->bufsz) {
        snprintf(err, errsz, "direct: %zu-byte span exceeds scratch %zu", aspan, d->bufsz);
        return -1;
    }
    while (done < aspan) {
        const ssize_t r = pread(d->fd, d->buf + done, aspan - done,
                                (off_t)(aoff + done));
        if (r <= 0) {
            snprintf(err, errsz, "direct: pread at %llu: %s",
                     (unsigned long long)(aoff + done),
                     r == 0 ? "unexpected EOF" : strerror(errno));
            return -1;
        }
        done += (size_t)r;
    }
    /* last window may extend past EOF; short read tolerated there only */
    {
        const size_t have = done > (size_t)(off - aoff)
                          ? done - (size_t)(off - aoff) : 0;
        if (have < len) {
            snprintf(err, errsz, "direct: short window at %llu (%zu of %zu)",
                     (unsigned long long)off, have, len);
            return -1;
        }
    }
    memcpy(dst, d->buf + (size_t)(off - aoff), len);
    return 0;
}

nn_io_t *nn_io_direct_open(const char *path, char *err, size_t errsz) {
    direct_ctx_t *d;
    nn_io_t *io;
    struct stat sb;
    long blk;

    if (errsz) err[0] = '\0';
    d = calloc(1, sizeof *d);
    io = calloc(1, sizeof *io);
    if (!d || !io) { free(d); free(io); snprintf(err, errsz, "oom"); return NULL; }

    d->fd = open(path, O_RDONLY | O_DIRECT);
    if (d->fd < 0) {
        snprintf(err, errsz, "direct: open '%s': %s", path, strerror(errno));
        free(d); free(io);
        return NULL;
    }
    blk = fpathconf(d->fd, _PC_REC_XFER_ALIGN);
    if (blk <= 0) blk = 4096;
    d->block = blk;
    d->bufsz = 4u << 20;   /* 4 MiB scratch: covers realistic run slices */
    if (posix_memalign((void **)&d->buf, (size_t)d->block, d->bufsz) != 0) {
        snprintf(err, errsz, "direct: aligned alloc failed");
        close(d->fd);
        free(d); free(io);
        return NULL;
    }
    if (fstat(d->fd, &sb) == 0 && sb.st_size < (off_t)d->bufsz) {
        free(d->buf);
        d->bufsz = ((size_t)sb.st_size + (size_t)d->block - 1u) & ~((size_t)d->block - 1u);
        if (d->bufsz == 0) d->bufsz = (size_t)d->block;
        if (posix_memalign((void **)&d->buf, (size_t)d->block, d->bufsz) != 0) {
            snprintf(err, errsz, "direct: aligned realloc failed");
            close(d->fd);
            free(d); free(io);
            return NULL;
        }
    }
    io->name   = "direct";
    io->pread  = direct_pread;
    io->advise = direct_noop_advise;
    io->close  = direct_close;
    io->ctx    = d;
    return io;
}

#else
/* ISO C forbids empty translation units. */
typedef int nn_io_linux_unused_;
#endif /* __linux__ */
