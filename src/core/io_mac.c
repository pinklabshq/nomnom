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

/* ---- mmap + posix_madvise(MADV_WILLNEED) -------------------------------- */

typedef struct {
    int fd;
    unsigned char *map;
    uint64_t size;
} mmap_ctx_t;

static int mmap_pread(nn_io_t *io, void *dst, uint64_t off, size_t len,
                      char *err, size_t errsz) {
    mmap_ctx_t *m = io->ctx;
    if (errsz) err[0] = '\0';
    if (off > m->size || (uint64_t)len > m->size - off) {
        snprintf(err, errsz, "mmap-willneed: [%llu,%zu] beyond %llu-byte map",
                 (unsigned long long)off, len, (unsigned long long)m->size);
        return -1;
    }
    memcpy(dst, m->map + off, len);
    return 0;
}

static void mmap_advise(nn_io_t *io, uint64_t off, size_t len) {
    mmap_ctx_t *m = io->ctx;
    const long pg = sysconf(_SC_PAGESIZE);
    const uint64_t aoff = (pg > 0) ? off & ~((uint64_t)pg - 1u) : off;
    const size_t alen = len + (size_t)(off - aoff);
    if (aoff >= m->size) return;
    posix_madvise(m->map + aoff,
                  alen > m->size - aoff ? (size_t)(m->size - aoff) : alen,
                  POSIX_MADV_WILLNEED);
}

static void mmap_close(nn_io_t *io) {
    mmap_ctx_t *m = io->ctx;
    if (m) {
        if (m->map && m->map != MAP_FAILED) munmap(m->map, (size_t)m->size);
        if (m->fd >= 0) close(m->fd);
        free(m);
    }
    free(io);
}

nn_io_t *nn_io_mmap_open(const char *path, char *err, size_t errsz) {
    int fd;
    struct stat sb;
    mmap_ctx_t *m;
    nn_io_t *io;
    void *map;
    if (errsz) err[0] = '\0';
    fd = open(path, O_RDONLY);
    if (fd < 0) {
        snprintf(err, errsz, "mmap-willneed: open '%s': %s", path, strerror(errno));
        return NULL;
    }
    if (fstat(fd, &sb) != 0 || sb.st_size == 0) {
        snprintf(err, errsz, "mmap-willneed: fstat/empty '%s'", path);
        close(fd);
        return NULL;
    }
    map = mmap(NULL, (size_t)sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        snprintf(err, errsz, "mmap-willneed: mmap '%s': %s", path, strerror(errno));
        close(fd);
        return NULL;
    }
    m = calloc(1, sizeof *m);
    io = calloc(1, sizeof *io);
    if (!m || !io) {
        munmap(map, (size_t)sb.st_size);
        close(fd);
        free(m); free(io);
        snprintf(err, errsz, "oom");
        return NULL;
    }
    m->fd = fd;
    m->map = map;
    m->size = (uint64_t)sb.st_size;
    io->name   = "mmap-willneed";
    io->pread  = mmap_pread;
    io->advise = mmap_advise;
    io->close  = mmap_close;
    io->ctx    = m;
    return io;
}

#else
/* ISO C forbids empty translation units. */
typedef int nn_io_mac_unused_;
#endif /* __APPLE__ */
