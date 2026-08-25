/* Heterogeneous backend registry - M6.
 *
 * THE RULES (AGENTS.md M6):
 *  - CPU (scalar/NEON) stays the BIT-EXACT AUTHORITY.
 *  - Any accelerated result is either byte-equal to CPU or FLAGGED LOSSY in
 *    output metadata - never silently substituted.
 *  - Backends that cannot prove byte-equality at runtime are marked lossy
 *    and stay OFF by default; they exist to be measured, not trusted.
 */
#ifndef NN_BACKEND_HET_H
#define NN_BACKEND_HET_H

#include <stddef.h>
#include <stdint.h>

typedef enum { NN_ACC_NONE = 0, NN_ACC_EXACT, NN_ACC_LOSSY } nn_acc_status_t;

typedef struct {
    const char *name;
    nn_acc_status_t status;   /* proven by runtime comparison at enable time */
} nn_accel_info_t;

/* Try to enable the platform's accelerated bf16 matmul. Runs a runtime
 * equivalence probe against the scalar authority on deterministic inputs;
 * returns NN_ACC_EXACT only if byte-equal, NN_ACC_LOSSY if it works but
 * diverges, NN_ACC_NONE if unavailable. When status == LOSSY the caller
 * must NOT route production math through it without flagging output. */
nn_accel_info_t nn_accel_try_enable(void);

/* Accelerated matmul (valid only after try_enable returned != NONE).
 * Same signature as nn_matmul_bf16. */
void nn_matmul_bf16_accel(float *y, const float *x, const uint16_t *W,
                          int in, int out);

int nn_accel_available(void);
const char *nn_accel_name(void);

#endif /* NN_BACKEND_HET_H */
