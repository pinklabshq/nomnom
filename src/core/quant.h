/* Quantization kernels + error profiler - M4 "compression with receipts".
 *
 * Schemes (all per-row symmetric unless noted):
 *   I8     int8, scale = maxabs/127, levels -127..127
 *   I4     4-bit nibbles (low first), scale = maxabs/7, levels -7..7
 *   MXFP4  blocks of 32: shared E8M0 power-of-two scale + e2m1 nibble codes
 *          {0, .5, 1, 1.5, 2, 3, 4, 6} x sign
 *
 * The profiler reports MEAN and WORST sampled-row relative L1 error - the
 * receipts that justify per-tensor policies (never blanket, never silent).
 * Rounding is half-away-from-zero in BOTH C and the python packer so
 * manifest numbers reproduce bit-consistently across implementations.
 */
#ifndef NN_QUANT_H
#define NN_QUANT_H

#include <stddef.h>
#include <stdint.h>

typedef enum { NN_Q_I8 = 0, NN_Q_I4, NN_Q_MXFP4 } nn_qscheme_t;

#define NN_MXFP_BLOCK 32

/* ---- int8 --------------------------------------------------------------- */
int  nn_quant_i8_row(const float *w, size_t n, int8_t *q, float *scale);
void nn_dequant_i8_row(const int8_t *q, size_t n, float scale, float *out);

/* ---- int4 (two nibbles per byte, low nibble first) ----------------------- */
int  nn_quant_i4_row(const float *w, size_t n, uint8_t *packed, float *scale);
void nn_dequant_i4_row(const uint8_t *packed, size_t n, float scale, float *out);

/* ---- mxfp4 ---------------------------------------------------------------
 * scales: n/32 bytes, each = biased exponent (byte-127 = power-of-two exp)
 * packed: n/2 bytes of e2m1 nibbles (sign<<3 | code), low nibble first     */
int  nn_quant_mxfp4_block(const float *w, size_t n,
                          uint8_t *scales, uint8_t *packed);
void nn_dequant_mxfp4_block(const uint8_t *scales, const uint8_t *packed,
                            size_t n, float *out);

/* ---- profiler -------------------------------------------------------------
 * Samples up to 64 evenly-spaced rows. Per sampled row:
 *   rel = sum(|w-dq|) / sum(|w|)
 * Reports the mean over sampled rows and the worst sampled row.            */
typedef struct {
    double mean_rel;
    double worst_rel;
    size_t worst_row;
    size_t rows_sampled;
} nn_quant_report_t;

int nn_quant_profile(const float *w, size_t rows, size_t cols,
                     nn_qscheme_t scheme, nn_quant_report_t *rep);

#endif /* NN_QUANT_H */
