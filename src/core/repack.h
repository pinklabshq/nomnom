/* Weight repack / tiling for cache-friendly matmul.
 *
 * The default layout is row-major [out][in]. For GEMV (y = W x) the inner
 * loop walks a contiguous row, which is good, but large rows exceed cache
 * lines and TLB entries before reuse. Tiling breaks each row into small
 * column tiles so the same x slice stays in cache while multiple output
 * rows are produced.
 */
#ifndef NN_REPACK_H
#define NN_REPACK_H

#include <stddef.h>

/* Tile a row-major f32 matrix W [rows x cols] into blocks of
 *   rows: ROW_TILE (consecutive output rows)
 *   cols: COL_TILE (consecutive input columns)
 * Layout order: block_row, block_col, sub_row, sub_col.
 * out must hold rows*cols floats. */
void nn_repack_f32(float *out, const float *W,
                   int rows, int cols,
                   int row_tile, int col_tile);

/* GEMV y = W_tiled x using the layout produced by nn_repack_f32.
 * rows and cols are the original (un-tiled) dimensions. */
void nn_matmul_f32_tiled(float *y, const float *x,
                         const float *W_tiled,
                         int rows, int cols,
                         int row_tile, int col_tile);

#endif /* NN_REPACK_H */
