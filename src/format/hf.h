/* hf - a Hugging Face checkpoint directory: config.json plus model.safetensors, or the shards
 * model.safetensors.index.json lists, each mapped read-only in full. Every tensor pointer aliases a
 * shard map and lives until hf_close. identity is SHA-256 over config.json's bytes, then per shard
 * in index order its 8-byte little-endian header length and header JSON, so it changes with any
 * config or tensor-table edit without hashing the weights. */
#ifndef NN_HF_H
#define NN_HF_H

#include <stddef.h>
#include <stdint.h>

#include "format/nn_config.h"
#include "format/safetensors.h"

#define HF_MAX_SHARDS 64

typedef struct {
    const char *name;
    st_dtype_t dtype;
    int ndim;
    int64_t shape[ST_MAX_DIMS];
    int shard_index;
    uint64_t offset;
    uint64_t nbytes;
    const uint8_t *data;
} hf_tensor_t;

typedef struct {
    const uint8_t *map;
    size_t size;
    st_file_t *st;
    char *path;
} hf_shard_t;

typedef struct {
    nn_config_t cfg;
    hf_shard_t *shards;
    int n_shards;
    hf_tensor_t *tensors;
    int n_tensors;
    uint64_t total_bytes;
    uint8_t identity[32];
} hf_model_t;

int hf_config_load(nn_config_t *cfg, const char *dir, char *err, size_t errlen);
int hf_open(hf_model_t **out, const char *dir, char *err, size_t errlen);
void hf_close(hf_model_t *m);
const hf_tensor_t *hf_find(const hf_model_t *m, const char *name);

#endif
