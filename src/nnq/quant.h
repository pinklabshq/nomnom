/* quant - MLX-exact affine group-64 quantizer (specs/nnq-artifact, design D2).
 *
 * Reproduces MLX affine_quantize (quantized.h) bit-for-bit in f32 math with
 * binary16 RNE, so 'nomnom pack' of an MLX-quantized checkpoint is a pure
 * re-layout and packing a bf16 checkpoint matches MLX's own quantizer.
 *
 * Per group of 64 values (f32):
 *   scale = max((w_max - w_min) / ((1<<bits)-1), 1e-7)
 *   side  = |w_min| > |w_max|            (anchor the dominant edge)
 *   scale = side ? scale : -scale
 *   edge  = side ? w_min : w_max
 *   q0    = round(edge/scale)            (round-to-nearest-even)
 *   if q0 != 0: scale = edge/q0, bias = edge; else bias = 0
 *   q     = min(round((w - bias)/scale), (1<<bits)-1)
 *
 * Layout for a [N][K] matrix (K % 64 == 0):
 *   region A (bits=4): N*K/8 little-endian uint32 words; value k of row n at
 *                      bits 4*(k mod 8) of word n*K/8 + k/8, unsigned 0..15.
 *   region A (bits=8): N*K uint8, unsigned 0..255.
 *   region B:          N*K/64 uint32 = (f16 bias << 16) | f16 scale,
 *                      group k/64; dequant w = f32(scale)*q + f32(bias).
 */
#ifndef NN_QUANT_H
#define NN_QUANT_H

#include <stddef.h>
#include <stdint.h>

/* quantize w (row-major f32 [N][K]) into caller-allocated regions */
int  nn_quant_affine(const float *w, int64_t N, int64_t K, int bits,
                     void *regionA, void *regionB);

/* region sizes in bytes */
uint64_t nn_quant_region_a_bytes(int bits, int64_t N, int64_t K);
uint64_t nn_quant_region_b_bytes(int64_t N, int64_t K);

/* IEEE binary16 conversion, round-to-nearest-even (hardware fcvt) */
uint16_t nn_f32_to_f16(float f);
float    nn_f16_to_f32(uint16_t h);

#endif /* NN_QUANT_H */
