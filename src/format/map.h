#ifndef NN_MAP_H
#define NN_MAP_H

#include <stddef.h>
#include <stdint.h>

/* Maps a whole file read-only. NN_OK, or NN_E_IO with a message in err. */
int nn_map_file(const char *path, const uint8_t **map, size_t *size, char *err, size_t errlen);
void nn_unmap_file(const uint8_t *map, size_t size);

#endif
