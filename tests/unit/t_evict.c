/* t_evict - the page-cache eviction a cache-mode bench runs first (apps/nomnom/evict.c): a file whose
 * pages were all just faulted in is fully resident, and msync(MS_INVALIDATE) over its mapping drops
 * every one of them. */
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

#include "../apps/nomnom/evict.h"

#include "check.h"

#define FILE_BYTES (8u << 20)

static size_t page_bytes(void) {
    const long p = sysconf(_SC_PAGESIZE);
    return (size_t)(p > 0 ? p : 16384);
}

static size_t pages_of(size_t size) {
    const size_t p = page_bytes();
    return (size + p - 1) / p;
}

int main(void) {
    const char *tmp = getenv("TMPDIR");
    char path[1024];
    snprintf(path, sizeof path, "%s/t_evict.XXXXXX", tmp && *tmp ? tmp : "/tmp");
    const int fd = mkstemp(path);
    if (fd < 0) return 1;

    static unsigned char buf[1u << 16];
    for (size_t i = 0; i < sizeof buf; i++) buf[i] = (unsigned char)(i * 31 + 7);
    int ok = 1;
    for (size_t off = 0; off < FILE_BYTES && ok; off += sizeof buf)
        ok = write(fd, buf, sizeof buf) == (ssize_t)sizeof buf;
    ok = ok && fsync(fd) == 0;

    void *map = MAP_FAILED;
    if (ok) map = mmap(NULL, FILE_BYTES, PROT_READ, MAP_SHARED, fd, 0);
    CHECK(ok && map != MAP_FAILED, "a %u MB temporary file maps read-only", FILE_BYTES >> 20);

    if (ok && map != MAP_FAILED) {
        volatile unsigned char sum = 0;
        const size_t page = page_bytes();
        for (size_t off = 0; off < FILE_BYTES; off += page) sum ^= *((volatile unsigned char *)map + off);
        (void)sum;
        size_t n = 0;
        CHECK(cli_resident_pages(map, FILE_BYTES, &n) == 0 && n == pages_of(FILE_BYTES),
              "every touched page is in the page cache");
        CHECK(cli_evict_pages(map, FILE_BYTES, &n) == 0 && n == 0, "msync(MS_INVALIDATE) drops every page");
        CHECK(cli_resident_pages(map, FILE_BYTES, &n) == 0 && n == 0, "no page comes back without a new fault");
        munmap(map, FILE_BYTES);
    }

    close(fd);
    unlink(path);
    printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
