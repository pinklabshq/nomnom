#include "ref_attn.h"
#include "nnq/quant.h"

#include <math.h>
#include <stdlib.h>

void nn_ref_rope(float *x, int64_t n_heads, int64_t D, int64_t pos, int mode, int64_t rot,
                 const float *table) {
    const float *cs = table + pos * D;
    for (int64_t h = 0; h < n_heads; h++) {
        float *v = x + h * D;
        for (int64_t p = 0; p < rot / 2; p++) {
            const float c = cs[p], s = cs[D / 2 + p];
            const int64_t i0 = mode == 1 ? 2 * p : p;
            const int64_t i1 = mode == 1 ? 2 * p + 1 : p + rot / 2;
            const float a = v[i0], b = v[i1];
            v[i0] = fmaf(a, c, -(b * s));
            v[i1] = fmaf(a, s, b * c);
        }
    }
}

void nn_ref_attn(const float *q, int64_t T, int64_t pos0, const uint16_t *kcache,
                 const uint16_t *vcache, int64_t n_heads, int64_t n_kv, int64_t D, int64_t ctx,
                 int64_t window, float scale, float softcap, float *out) {
    const int64_t G = n_heads / n_kv;
    double *sc = malloc((size_t)ctx * sizeof *sc);
    for (int64_t t = 0; t < T; t++) {
        const int64_t pos = pos0 + t;
        const int64_t lo = window > 0 && pos - window + 1 > 0 ? pos - window + 1 : 0;
        for (int64_t h = 0; h < n_heads; h++) {
            const int64_t kvh = h / G;
            const float *qh = q + (t * n_heads + h) * D;
            const uint16_t *kb = kcache + kvh * ctx * D, *vb = vcache + kvh * ctx * D;
            double mx = -1e300;
            for (int64_t p = lo; p <= pos; p++) {
                double dot = 0;
                for (int64_t d = 0; d < D; d++) dot += (double)qh[d] * (double)nn_f16_to_f32(kb[p * D + d]);
                double s = dot * (double)scale;
                if (softcap > 0) s = (double)softcap * tanh(s / (double)softcap);
                sc[p] = s;
                if (s > mx) mx = s;
            }
            double sum = 0;
            for (int64_t p = lo; p <= pos; p++) { sc[p] = exp(sc[p] - mx); sum += sc[p]; }
            float *oh = out + (t * n_heads + h) * D;
            for (int64_t d = 0; d < D; d++) {
                double acc = 0;
                for (int64_t p = lo; p <= pos; p++) acc += sc[p] * (double)nn_f16_to_f32(vb[p * D + d]);
                oh[d] = (float)(acc / sum);
            }
        }
    }
    free(sc);
}
