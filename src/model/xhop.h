/* xhop - the expert-cache hop inside a command buffer: after a router has written a visit's ids,
 * the GPU signals one value of the model's shared event and waits for the next. The listener's serial
 * queue reads the ids from shared memory, grants them in the pool and signals the wait value.
 * ObjC (ARC). */
#ifndef NN_XHOP_H
#define NN_XHOP_H

#import <Metal/Metal.h>
#include <stddef.h>
#include <stdint.h>

#include "model/xcache.h"

typedef struct nn_xhop nn_xhop_t;

/* One service of xc on g's device. NN_OK, or NN_E_* with err set. */
int nn_xhop_new(nn_xhop_t **out, nn_xcache_t *xc, nn_gpu_t *g, char *err, size_t errlen);
void nn_xhop_free(nn_xhop_t *h);

/* Ends e, encodes signal 2n-1 and wait 2n in cb, registers the grant of layer's ids on the service
 * queue and returns a new compute encoder. ids is row-major rows x cols, read from shared memory after
 * the signal. */
id<MTLComputeCommandEncoder> nn_xhop_encode(nn_xhop_t *h,
                                            id<MTLCommandBuffer> cb,
                                            id<MTLComputeCommandEncoder> e,
                                            int layer,
                                            const int32_t *ids,
                                            int rows,
                                            int cols);

/* The first service or GPU failure recorded on the model, NN_OK while there is none. */
int nn_xhop_error(nn_xhop_t *h, char *err, size_t errlen);
/* wall time spent in listener blocks granting experts, nanoseconds */
uint64_t nn_xhop_service_ns(const nn_xhop_t *h);
/* Marks the service failed after a GPU command-buffer failure and releases every later wait. */
void nn_xhop_gpu_failed(nn_xhop_t *h, const char *why);

#endif /* NN_XHOP_H */
