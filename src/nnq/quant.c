/* quant - MLX-exact affine group-64 quantizer. See quant.h for the contract.
 * Every operation is float32 with round-to-nearest-even, matching
 * numpy/MLX element-for-element. */
#include "quant.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

uint16_t nn_f32_to_f16(float f) {
    _Float16 h = (_Float16)f;   /* fcvt f32->f16, RNE, denormal-preserving */
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

float nn_f16_to_f32(uint16_t u) {
    _Float16 h;
    memcpy(&h, &u, 2);
    return (float)h;
}

uint64_t nn_quant_region_a_bytes(int bits, int64_t N, int64_t K) {
    if (bits == 4) return (uint64_t)N * (uint64_t)(K / 8) * 4;
    if (bits == 8) return (uint64_t)N * (uint64_t)K;
    return 0;
}

uint64_t nn_quant_region_b_bytes(int64_t N, int64_t K) {
    return (uint64_t)N * (uint64_t)(K / 64) * 4;
}

int nn_quant_affine(const float *w, int64_t N, int64_t K, int bits,
                    void *regionA, void *regionB) {
    if (!w || !regionA || !regionB) return -1;
    if (bits != 4 && bits != 8) return -1;
    if (K % 64 != 0 || N < 0 || K <= 0) return -1;

    const int64_t ng = K / 64;
    const float qmax = (float)((1 << bits) - 1);
    const float floor_scale = 1e-7f;

    memset(regionA, 0, nn_quant_region_a_bytes(bits, N, K));

    for (int64_t n = 0; n < N; n++) {
        const float *row = w + n * K;
        for (int64_t g = 0; g < ng; g++) {
            const float *x = row + g * 64;

            float wmax = x[0], wmin = x[0];
            for (int i = 1; i < 64; i++) {
                if (x[i] > wmax) wmax = x[i];
                if (x[i] < wmin) wmin = x[i];
            }

            float scale = (wmax - wmin) / qmax;
            if (scale < floor_scale) scale = floor_scale;
            const int side = fabsf(wmin) > fabsf(wmax);
            if (!side) scale = -scale;
            const float edge = side ? wmin : wmax;

            const float q0 = roundf(edge / scale);   /* stays f32, like numpy/MLX */
            float bias = 0.0f;
            if (q0 != 0.0f) { scale = edge / q0; bias = edge; }

            if (bits == 4) {
                uint32_t *Arow = (uint32_t *)regionA + n * (K / 8) + g * 8;
                for (int i = 0; i < 64; i++) {
                    float q = roundf((x[i] - bias) / scale);
                    if (q > 15.0f) q = 15.0f;
                    if (q < 0.0f) q = 0.0f;
                    Arow[i >> 3] |= (uint32_t)(int)q << (4 * (i & 7));
                }
            } else {
                uint8_t *Arow = (uint8_t *)regionA + n * K + g * 64;
                for (int i = 0; i < 64; i++) {
                    float q = roundf((x[i] - bias) / scale);
                    if (q > 255.0f) q = 255.0f;
                    if (q < 0.0f) q = 0.0f;
                    Arow[i] = (uint8_t)(int)q;
                }
            }

            const uint16_t s16 = nn_f32_to_f16(scale);
            const uint16_t b16 = nn_f32_to_f16(bias);
            ((uint32_t *)regionB)[n * ng + g] = ((uint32_t)b16 << 16) | (uint32_t)s16;
        }
    }
    return 0;
}