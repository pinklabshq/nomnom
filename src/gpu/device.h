/* device - Metal device/queue/library, specialized pipelines, buffers over
 * the artifact mmap, page-aligned shared buffers, one residency set. */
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

/* a function constant: index + 32-bit value (bool constants use 0/1) */
typedef struct {
    int index;
    int is_bool;
    int32_t value;
} nn_fc_t;

struct nn_gpu {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    NSMutableArray<id<MTLLibrary>> *libs;
    id<MTLResidencySet> residency;
    id<MTLSharedEvent> event;
    NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipes;
    int lib_from_source;
    double init_ms;
};

int  nn_gpu_init(nn_gpu_t **out, char *err, size_t errsz);
void nn_gpu_free(nn_gpu_t *g);

id<MTLComputePipelineState> nn_gpu_pipeline(nn_gpu_t *g, const char *fn);
id<MTLComputePipelineState> nn_gpu_pipeline_fc(nn_gpu_t *g, const char *fn, const nn_fc_t *fcs, int n);

/* wrap read-only mmap'd bytes (page aligned) as one shared MTLBuffer, zero copy */
int  nn_gpu_buffer_from_mmap(nn_gpu_t *g, nn_gpu_buf_t *out, void *bytes, size_t size);
/* page-aligned shared buffer, zeroed */
int  nn_gpu_buffer_alloc(nn_gpu_t *g, nn_gpu_buf_t *out, size_t size, const char *label);

/* residency: add buffers, then commit once at the end of open */
void nn_gpu_residency_add(nn_gpu_t *g, id<MTLBuffer> buf);
void nn_gpu_residency_commit(nn_gpu_t *g);

uint32_t nn_gpu_page_size(void);

#endif /* NN_DEVICE_H */
