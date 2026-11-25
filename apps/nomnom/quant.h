/* quant - the converter's q4 encoders (docs/inkling2.md §5 layouts).
 *
 * e4m3fn and e2m1 encoders round to nearest, ties to the even code (the one whose
 * lowest mantissa bit is 0), saturate at the largest finite value (448, 6), and keep
 * the sign of negative inputs, so -0.1 encodes as -0. NaN encodes as e4m3 0x7F.
 *
 * NVFP4 (two-level): f = amax(|W|) / (6 * 448) per matrix (1 when amax is 0). Each
 * 1x16 block tries two e4m3 scales, bmax / (6 f) and bmax / (4 f), each rounded to
 * e4m3 and raised to the smallest subnormal when it rounds to 0; every element goes
 * to the nearest e2m1 value of w / (s f), and the block keeps the candidate with the
 * lower absolute error sum in the dequantized domain, 6 on a tie. This is the
 * checkpoint's "fouroversix_mae" rule (§5.1). An all-zero block gets scale 0, codes 0.
 *
 * MXFP8: each 1x32 block takes the smallest power of two 2^k (k >= -127) with
 * bmax / 2^k <= 448, stored as ue8m0 k + 127, and values e4m3(w / 2^k). */
#ifndef NN_QUANT_H
#define NN_QUANT_H

#include <stdint.h>

uint8_t nn_e4m3_encode(double x);
double nn_e4m3_decode(uint8_t b);
uint8_t nn_e2m1_encode(double x);
double nn_e2m1_decode(uint8_t code);

/* Scale byte for one 16-element block; codes get 8 bytes, even element in the low nibble. */
uint8_t nn_nvfp4_block(const double *w, float f, uint8_t *codes);
/* ue8m0 byte for one 32-element block; vals gets 32 e4m3 bytes. */
uint8_t nn_mxfp8_block(const double *w, uint8_t *vals);

enum { NN_QSRC_BF16 = 1, NN_QSRC_F32, NN_QSRC_MXFP8 };

/* Row-stacked [rows, K] source pieces of one [N, K] matrix. */
typedef struct {
    int fmt;
    const void *data;
    const uint8_t *scales; /* MXFP8: ue8m0 [rows, K/32] */
    int64_t rows;
} nn_qsrc_t;

typedef struct {
    nn_qsrc_t piece[4];
    int n_pieces;
    int64_t N, K;
} nn_qmat_t;

/* Widest K the row functions take; they keep one row on the stack. */
#define NN_QROW_MAX 8192

/* Row r as doubles (exact for every source format). */
void nn_qmat_row(const nn_qmat_t *m, int64_t r, double *out);
/* max |w| over rows [r0, r1); -1 when a value is not finite. */
double nn_qmat_amax(const nn_qmat_t *m, int64_t r0, int64_t r1);
float nn_nvfp4_factor(double amax);
/* Rows [r0, r1) into codes [N, K/2] and scales [N, K/16] (or MXFP8 vals [N, K], scales [N, K/32]). */
void nn_nvfp4_rows(const nn_qmat_t *m, float f, int64_t r0, int64_t r1, uint8_t *codes, uint8_t *scales);
void nn_mxfp8_rows(const nn_qmat_t *m, int64_t r0, int64_t r1, uint8_t *vals, uint8_t *scales);

/* Rows [r0, r1) of an NVFP4 matrix as u2h: 2-bit codes in the probe layout (8 bytes per 32
 * elements) and one e4m3 scale per 16. Each block takes the e4m3 scale with the lowest squared
 * dequantization error. */
void nn_u2h_from_nvfp4_rows(const uint8_t *codes,
                            const uint8_t *scales,
                            float factor,
                            int64_t K,
                            int64_t r0,
                            int64_t r1,
                            uint8_t *ucodes,
                            uint8_t *uscales);

#endif
