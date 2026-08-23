#ifndef NOMNOM_H
#define NOMNOM_H
/* nomnom - disk-first LLM inference engine (PinkLabs HQ)
 *
 * THE CONTRACT: every compute path (scalar, NEON, later AVX2/Metal) must
 * produce byte-identical outputs for identical inputs. A performance change
 * may never quietly become an accuracy change. Enforced by tests/gates.
 */
#include <stddef.h>
#include <stdint.h>

#define NOMNOM_VERSION "0.0.1"

/* ---- kernels -------------------------------------------------------- */
void  nn_rmsnorm(float *out, const float *x, const float *w, int n, float eps);
float nn_dot4(const float *x, const float *w, int n);

/* y[out] = W[out x in] . x, weights stored as bfloat16 bit patterns */
void nn_matmul_bf16(float *y, const float *x, const uint16_t *W, int in, int out);
void nn_matmul_bf16_scalar(float *y, const float *x, const uint16_t *W, int in, int out);
#if defined(__aarch64__) || defined(_M_ARM64)
void nn_matmul_bf16_neon(float *y, const float *x, const uint16_t *W, int in, int out);
#endif

/* ---- backend info ---------------------------------------------------- */
int         nn_has_neon(void);   /* 1 when the NEON path is compiled in   */
const char *nn_backend(void);    /* "neon-aarch64" | "scalar"             */

/* ---- weightless gate suite ------------------------------------------- */
typedef struct { int passed; int failed; } nn_gates_t;
int nn_run_gates(nn_gates_t *g); /* returns 0 iff every gate passed */

#endif /* NOMNOM_H */
