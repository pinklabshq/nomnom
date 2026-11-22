/* device - Metal device, queue, kernel libraries and a cache of pipelines
 * specialized by function constants. */
#ifndef NN_DEVICE_H
#define NN_DEVICE_H

#import <Metal/Metal.h>
#include <stddef.h>
#include <stdint.h>

typedef struct nn_gpu nn_gpu_t;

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
    NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipes;
};

int  nn_gpu_init(nn_gpu_t **out, char *err, size_t errsz);
void nn_gpu_free(nn_gpu_t *g);

/* cached per (fn, constants); NULL when the kernel is missing or fails to build */
id<MTLComputePipelineState> nn_gpu_pipeline_fc(nn_gpu_t *g, const char *fn, const nn_fc_t *fcs, int n);

#endif /* NN_DEVICE_H */
