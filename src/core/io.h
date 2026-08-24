/* IO backend vtable - M2.
 *
 * Measure, don't assume: every backend that can move bytes wins or loses
 * per device, decided by nn_iobench A/B runs - never by folklore.
 * Backends:
 *   buffered      plain pread (portable baseline, always available)
 *   nocache       pread with F_NOCACHE (macOS: bypass file cache)
 *   mmap          mapping + posix_madvise(MADV_WILLNEED) ahead of reads
 *   direct        O_DIRECT pread (Linux; sector-aligned window fixups)
 */
#ifndef NN_IO_H
#define NN_IO_H

#include <stddef.h>
#include <stdint.h>

typedef struct nn_io nn_io_t;

struct nn_io {
    const char *name;
    /* Full read of [off, off+len) into dst, or -1 with err filled.
     * Short reads at EOF are errors here - callers own EOF policy. */
    int  (*pread)(nn_io_t *io, void *dst, uint64_t off, size_t len,
                  char *err, size_t errsz);
    /* Hint that [off, off+len) will be read soon; may be a no-op. */
    void (*advise)(nn_io_t *io, uint64_t off, size_t len);
    void (*close)(nn_io_t *io);
    void *ctx;
};

/* Constructors return NULL with err filled on failure. */
nn_io_t *nn_io_buffered_open(const char *path, char *err, size_t errsz);
nn_io_t *nn_io_nocache_open(const char *path, char *err, size_t errsz);  /* __APPLE__ */
nn_io_t *nn_io_mmap_open(const char *path, char *err, size_t errsz);     /* POSIX */
nn_io_t *nn_io_direct_open(const char *path, char *err, size_t errsz);   /* __linux__ */

/* Platform candidates for A/B measurement, best-guess order.
 * Terminated by a NULL name pointer. */
nn_io_t **nn_io_candidates(const char *path);

#endif /* NN_IO_H */
