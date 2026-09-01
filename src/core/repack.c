#include "repack.h"

void nn_repack_f32(float *out, const float *W,
                   int rows, int cols,
                   int row_tile, int col_tile)
{
    int bi, bj, i, j;
    for (bi = 0; bi < rows; bi += row_tile) {
        int bi_end = bi + row_tile; if (bi_end > rows) bi_end = rows;
        for (bj = 0; bj < cols; bj += col_tile) {
            int bj_end = bj + col_tile; if (bj_end > cols) bj_end = cols;
            for (i = bi; i < bi_end; i++) {
                for (j = bj; j < bj_end; j++) {
                    *out++ = W[(size_t)i * cols + j];
                }
            }
        }
    }
}

void nn_matmul_f32_tiled(float *y, const float *x,
                         const float *W_tiled,
                         int rows, int cols,
                         int row_tile, int col_tile)
{
    int r;
    for (r = 0; r < rows; r++) y[r] = 0.0f;

    const float *p = W_tiled;
    int bi, bj, i, j;
    for (bi = 0; bi < rows; bi += row_tile) {
        int bi_end = bi + row_tile; if (bi_end > rows) bi_end = rows;
        for (bj = 0; bj < cols; bj += col_tile) {
            int bj_end = bj + col_tile; if (bj_end > cols) bj_end = cols;
            for (i = bi; i < bi_end; i++) {
                float sum = y[i];
                for (j = bj; j < bj_end; j++) {
                    sum += *p++ * x[j];
                }
                y[i] = sum;
            }
        }
    }
}
