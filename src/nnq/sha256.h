#ifndef NN_SHA256_H
#define NN_SHA256_H
#include <stddef.h>
#include <stdint.h>

/* Standard FIPS 180-4 SHA-256. ctx must be 112 bytes or more. */
typedef struct { uint32_t h[8]; uint64_t nbits; uint8_t buf[64]; size_t buflen; } nn_sha256_t;

void nn_sha256_init(nn_sha256_t *c);
void nn_sha256_update(nn_sha256_t *c, const void *data, size_t len);
void nn_sha256_final(nn_sha256_t *c, uint8_t out[32]);
/* one-shot */
void nn_sha256(const void *data, size_t len, uint8_t out[32]);

#endif /* NN_SHA256_H */
