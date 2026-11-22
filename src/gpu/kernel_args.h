/* kernel_args - argument structs and function-constant indices shared by the
 * host (tests) and the Metal kernels. Plain C types only. */
#ifndef NN_KERNEL_ARGS_H
#define NN_KERNEL_ARGS_H

#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

/* function-constant indices are GLOBAL: the Makefile compiles all kernels as
 * one translation unit (kernels_all.metal), so every index below must be
 * unique or the Metal compiler rejects the concatenation. */

/* ---- ring / sync ------------------------------------------------------- */
#define NN_RING_SLOTS 8

/* ---- resid_rms -----------------------------------------------------------
 * buffers: 0 y (float [T][H]; ignored with FC skip_resid), 1 x (float [T][H],
 * updated in place), 2 gamma (float [H]), 3 xn out ([T][H], type per FC),
 * 4 args. Grid: T threadgroups of NN_RMS_TG threads. */
typedef struct {
    int32_t H, T, ldx;
    float eps;
} nn_rms_args;

#define NN_RMS_TG 256
#define NN_FC_RMS_SKIP_RESID 11    /* bool */
#define NN_FC_RMS_GAMMA_PLUS_ONE 12 /* bool */
#define NN_FC_RMS_OUT 13            /* NN_RMS_OUT_* */
#define NN_RMS_OUT_F16 0
#define NN_RMS_OUT_BF16 1
#define NN_RMS_OUT_F32 2
#define NN_FC_RMS_MUTATE 14

/* ---- argmax --------------------------------------------------------------
 * buffers: 0 logits (float [V]), 1 token ring (int32), 2 seq (uint32),
 * 3 args. One threadgroup of NN_ARGMAX_TG threads. Writes ring[ring_slot]
 * then seq = seq_value as its last store. */
typedef struct {
    int32_t V, ring_slot;
    uint32_t seq_value;
} nn_argmax_args;

#define NN_ARGMAX_TG 1024
#define NN_FC_ARGMAX_MUTATE 19

#endif /* NN_KERNEL_ARGS_H */
