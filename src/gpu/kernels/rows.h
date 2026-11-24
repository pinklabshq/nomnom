/* Function constants and per-row state helpers of the multi-row decode kernels (abi.h nn_row,
 * docs/multirow.md). */
#ifndef NN_KERNELS_ROWS_H
#define NN_KERNELS_ROWS_H

#include "gpu/kernels/common.h"

constant int fc_rows [[function_constant(NN_FC_ROWS)]];
constant bool fc_rows_mutate [[function_constant(NN_FC_ROWS_MUTATE)]];
constant int fc_rows_fmt [[function_constant(NN_FC_ROWS_FMT)]];
constant int rows_n = is_function_constant_defined(fc_rows) ? fc_rows : 1;
constant bool rows_mutate = is_function_constant_defined(fc_rows_mutate) && fc_rows_mutate;

/* row r is the last row of its run */
static inline bool rows_run_end(constant nn_row *rows, int r, int R) {
    return r + 1 == R || rows[r + 1].run != rows[r].run;
}

static inline device float *rows_state(constant nn_row *rows, int r, uint off) {
    return (device float *)(rows[r].conv + off);
}

/* A short conv's input history (P7, P8) for one channel over the rows of a step: begin() at a run's
 * first row loads the context's state, push() adds a row's input, end() at a run's last row stores
 * the last three inputs back. */
struct rows_hist {
    float m3, m2, m1;
    void begin(device const float *st, uint C, uint c) {
        m3 = st[c];
        m2 = st[C + c];
        m1 = st[2 * C + c];
    }
    void push(float x) {
        m3 = m2;
        m2 = m1;
        m1 = x;
    }
    void end(device float *st, uint C, uint c) const {
        st[c] = m3;
        st[C + c] = m2;
        st[2 * C + c] = m1;
    }
};

#endif
