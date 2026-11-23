#include "format/map.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "nomnom/nomnom.h"

int nn_map_file(const char *path, const uint8_t **map, size_t *size, char *err, size_t errlen) {
    *map = NULL;
    *size = 0;
    const int fd = open(path, O_RDONLY);
    if (fd < 0) {
        snprintf(err, errlen, "%s: %s", path, strerror(errno));
        return NN_E_IO;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        snprintf(err, errlen, "%s: fstat: %s", path, strerror(errno));
        close(fd);
        return NN_E_IO;
    }
    if (!S_ISREG(st.st_mode)) {
        snprintf(err, errlen, "%s: not a regular file", path);
        close(fd);
        return NN_E_IO;
    }
    if (st.st_size == 0) {
        close(fd);
        return NN_OK;
    }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    const int e = errno;
    close(fd);
    if (p == MAP_FAILED) {
        snprintf(err, errlen, "%s: mmap: %s", path, strerror(e));
        return NN_E_IO;
    }
    *map = p;
    *size = (size_t)st.st_size;
    return NN_OK;
}

void nn_unmap_file(const uint8_t *map, size_t size) {
    if (map) munmap((void *)map, size);
}
