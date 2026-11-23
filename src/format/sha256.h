#ifndef NN_SHA256_H
#define NN_SHA256_H
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t h[8];
    uint64_t nbits;
    uint8_t buf[64];
    size_t buflen;
} nn_sha256_t;

void nn_sha256_init(nn_sha256_t *c);
void nn_sha256_update(nn_sha256_t *c, const void *data, size_t len);
void nn_sha256_final(nn_sha256_t *c, uint8_t out[32]);
void nn_sha256(const void *data, size_t len, uint8_t out[32]);

typedef struct {
    const void *data;
    size_t len;
    uint8_t digest[32];
} nn_sha256_job_t;

/* Hashes each job into its digest, jobs spread over n_threads threads
 * (<= 0: one per online CPU). */
void nn_sha256_jobs(nn_sha256_job_t *jobs, int n, int n_threads);

#endif /* NN_SHA256_H */
