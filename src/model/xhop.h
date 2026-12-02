/* xhop - the expert-cache hop inside a command buffer: after a router has written a visit's ids,
 * the GPU signals one value of the model's shared event and waits for the next. One service thread
 * reads the ids from shared memory, grants them in the pool and signals the wait value. ObjC (ARC). */
#ifndef NN_XHOP_H
#define NN_XHOP_H

#import <Metal/Metal.h>
#include <stddef.h>
#include <stdint.h>

#include "model/exec.h"
#include "model/xcache.h"

/* Most hops encoded and not yet served. A token-by-token prompt keeps NN_INFLIGHT decode command
 * buffers going and encodes one more before waiting for the oldest; each has NN_VISITS expert hops
 * and its embedding hop. Greedy decoding (2 x 49), a multi-row step (48) and prefill (2 x 48) stay
 * below this; arbitrary interleaving across contexts can exceed it and is reported as a service error. */
#define NN_XHOP_RING ((NN_INFLIGHT + 1) * (NN_VISITS + 1))

typedef struct nn_xhop nn_xhop_t;

/* One service of xc on g's device, with embeddings staged for chunks of at most chunk_max rows.
 * NN_OK, or NN_E_* with err set. */
int nn_xhop_new(nn_xhop_t **out, nn_xcache_t *xc, nn_gpu_t *g, int chunk_max, char *err, size_t errlen);
void nn_xhop_free(nn_xhop_t *h);

/* Ends e, encodes signal 2n-1 and wait 2n in cb, appends the grant of layer's ids to the service
 * ring and returns a new compute encoder. ids is row-major rows x cols, read from shared memory after
 * the signal. */
id<MTLComputeCommandEncoder> nn_xhop_encode(nn_xhop_t *h,
                                            id<MTLCommandBuffer> cb,
                                            id<MTLComputeCommandEncoder> e,
                                            int layer,
                                            const int32_t *ids,
                                            int rows,
                                            int cols);

/* decode positions modulo the small embedding-staging ring; its size is slack: each row is written
 * inside its own step's hop, after every earlier command buffer finished */
#define NN_XHOP_EMBED_SMALL 16

/* bytes of the cache mode embedding stage: two large slots of chunk_max rows, then the small ring */
uint64_t nn_xhop_embed_stage_bytes(const nn_dims_t *dm, int chunk_max);
/* a large slot (slot modulo 2) for prefill or multi-row ids, and one small-slot offset by decode position */
size_t nn_xhop_embed_large_off(const nn_xhop_t *h, int slot);
size_t nn_xhop_embed_decode_off(const nn_xhop_t *h, int64_t pos);
/* the rows of the stage at off as the compact embedding table the gather kernels bind */
nn_wt_t nn_xhop_embed_wt(const nn_xhop_t *h, size_t off, int rows);
/* int32 0..NN_CHUNK_MAX_CACHED-1: the row ids embed_gather_T reads when ids were copied into the stage */
const int32_t *nn_xhop_embed_seq(const nn_xhop_t *h);
/* those ids as a buffer, for a prefill chunk too long for setBytes; without a stage (compact precision)
 * it holds two large slots of token ids instead */
id<MTLBuffer> nn_xhop_embed_ids(const nn_xhop_t *h);
/* without a stage: copies a chunk's token ids into large slot (slot modulo 2) of the ids buffer and
 * returns its byte offset */
size_t nn_xhop_embed_ids_copy(nn_xhop_t *h, int slot, const int32_t *ids, int n);
/* copies rows ids[0..n) bit for bit from the checkpoint map into the stage at off; the ids must already
 * have been validated */
void nn_xhop_embed_copy(nn_xhop_t *h, const int32_t *ids, int n, size_t off);
/* nn_xhop_encode for an input token: after the signal the service thread copies that embedding row into
 * the stage at off, reading *picked when the GPU picked it and using known otherwise. The previous step
 * must have finished before this signal. */
id<MTLComputeCommandEncoder> nn_xhop_embed_encode(nn_xhop_t *h,
                                                  id<MTLCommandBuffer> cb,
                                                  id<MTLComputeCommandEncoder> e,
                                                  const int32_t *picked,
                                                  int32_t known,
                                                  size_t off);

/* The first service or GPU failure recorded on the model, NN_OK while there is none. */
int nn_xhop_error(nn_xhop_t *h, char *err, size_t errlen);
/* wall time the service thread spent granting experts and copying embeddings, nanoseconds */
uint64_t nn_xhop_service_ns(const nn_xhop_t *h);
/* Marks the service failed after a GPU command-buffer failure, releases every later wait and returns
 * after the thread has drained what was already encoded. */
void nn_xhop_gpu_failed(nn_xhop_t *h, const char *why);

#endif /* NN_XHOP_H */
