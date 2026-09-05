/* device - Metal device/queue/library wrappers (task 1.8).
 *
 * - library from the embedded default.metallib (source fallback in dev builds)
 * - one MTLBuffer over the artifact mmap via newBufferWithBytesNoCopy
 * - page-aligned Shared arena and KV buffers in the residency set
 * - MTLSharedEvent for the token-ring gate, GPU timestamp stats
 */
#ifndef NN_DEVICE_H
#define NN_DEVICE_H

#import <Metal/Metal.h>
#include <stddef.h>
#include <stdint.h>

typedef struct nn_gpu nn_gpu_t;

typedef struct {
    id<MTLBuffer> buf;
    size_t size;
} nn_gpu_buf_t;

struct nn_gpu {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    id<MTLResidencySet> residency;
    id<MTLSharedEvent> event;
    uint64_t event_value;
    /* function pipeline cache */
    __unsafe_unretained id<MTLComputePipelineState> *pipes;
    char **pipe_names;
    int n_pipes, pipe_cap;
    /* stats */
    uint64_t dispatches;
};

/* loads the embedded metallib (falls back to compiling the metal sources
 * compile when NN_DEV_SRC=1) */
int  nn_gpu_init(nn_gpu_t **out, char *err, size_t errsz);
void nn_gpu_free(nn_gpu_t *g);

/* pipeline state for a kernel function (cached by name) */
id<MTLComputePipelineState> nn_gpu_pipeline(nn_gpu_t *g, const char *fn);

/* wrap read-only file bytes as one MTLBuffer (zero copy) */
int  nn_gpu_buffer_from_mmap(nn_gpu_t *g, nn_gpu_buf_t *out, void *bytes, size_t size);
/* allocate a page-aligned Shared buffer (arena, KV) and add to residency */
int  nn_gpu_buffer_alloc(nn_gpu_t *g, nn_gpu_buf_t *out, size_t size, const char *label);
void nn_gpu_residency_add(nn_gpu_t *g, id<MTLResource> res);

/* the artifact bytes must be page aligned for newBufferWithBytesNoCopy */
uint32_t nn_gpu_page_size(void);

#endif /* NN_DEVICE_H */
