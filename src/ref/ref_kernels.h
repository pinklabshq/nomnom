/* ref_kernels - scalar f64-accumulating references for every GPU kernel.
 *
 * These are the ground truth the Metal kernel tests compare against
 * (metal-kernels spec). All hot loops accumulate in f64 unless the contract
 * rounds (f16 outputs).
 */
#ifndef NN_REF_KERNELS_H
#define NN_REF_KERNELS_H

#include <stddef.h>
#include <stdint.h>

/* ---- resid_rms: x[H] += y[H]; xn = rms(x)·γ (f16-rounded output) ---- */
/* flags: gamma_plus_one (Gemma (1+γ)), skip_resid (no x += y) */
void nn_ref_resid_rms(const float *y, float *x, const float *gamma, int64_t H,
                      float eps, int gamma_plus_one, int skip_resid, float *xn);

/* total order: strict >, ties -> smallest index */
int64_t nn_ref_argmax(const float *x, int64_t n);

#endif /* NN_REF_KERNELS_H */
