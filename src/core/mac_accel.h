/* macOS Accelerate-backed fast matmul - throughput path.
 *
 * Apple's BLAS uses the AMX coprocessor and threads internally on M-series.
 * We feed it bf16 weights widened to f32 once per call (cached buffer) and
 * let cblas drive the math. NOT bit-identical to the fixed-order CPU kernels
 * and explicitly not required to be - the throughput path trades reproducibility
 * for speed (see project direction).
 */
#ifndef NN_MAC_ACCEL_H
#define NN_MAC_ACCEL_H

#include <stddef.h>
#include <stdint.h>

/* y[out] = W[out x in] . x via Accelerate (available only under __APPLE__).
 * Returns 0 if it ran, -1 if this build lacks the Accelerate path. */
int nn_matmul_bf16_mac(float *y, const float *x, const uint16_t *W,
                       int in, int out);

#endif /* NN_MAC_ACCEL_H */
