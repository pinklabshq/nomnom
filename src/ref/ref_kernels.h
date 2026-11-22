/* ref_kernels - scalar f64-accumulating references the Metal kernel tests
 * compare against. */
#ifndef NN_REF_KERNELS_H
#define NN_REF_KERNELS_H

#include <stddef.h>
#include <stdint.h>

/* x[H] += y[H] (unless skip_resid); xn = x / rms(x) * gamma, or * (1 + gamma)
 * with gamma_plus_one */
void nn_ref_resid_rms(const float *y, float *x, const float *gamma, int64_t H,
                      float eps, int gamma_plus_one, int skip_resid, float *xn);

/* total order: strict >, ties -> smallest index */
int64_t nn_ref_argmax(const float *x, int64_t n);

#endif /* NN_REF_KERNELS_H */
