#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "quant.h"

/* half-away-from-zero rounding - matches tools/pack_model.py exactly */
static int qround(float x) {
    return x >= 0.0f ? (int)(x + 0.5f) : -(int)(-x + 0.5f);
}

/* ---- int8 ---------------------------------------------------------------- */
int nn_quant_i8_row(const float *w, size_t n, int8_t *q, float *scale) {
    float maxabs = 0.0f;
    for (size_t i = 0; i < n; i++) {
        const float a = w[i] < 0 ? -w[i] : w[i];
        if (a > maxabs) maxabs = a;
    }
    const float s = maxabs / 127.0f;
    if (s <= 0.0f) { memset(q, 0, n); *scale = 1.0f; return 0; }
    for (size_t i = 0; i < n; i++)
        q[i] = (int8_t)qround(w[i] / s);
    *scale = s;
    return 0;
}

void nn_dequant_i8_row(const int8_t *q, size_t n, float scale, float *out) {
    for (size_t i = 0; i < n; i++) out[i] = (float)q[i] * scale;
}

/* ---- int4 ---------------------------------------------------------------- */
int nn_quant_i4_row(const float *w, size_t n, uint8_t *packed, float *scale) {
    float maxabs = 0.0f;
    for (size_t i = 0; i < n; i++) {
        const float a = w[i] < 0 ? -w[i] : w[i];
        if (a > maxabs) maxabs = a;
    }
    const float s = maxabs / 7.0f;
    if (s <= 0.0f) { memset(packed, 0, (n + 1) / 2); *scale = 1.0f; return 0; }
    memset(packed, 0, (n + 1) / 2);
    for (size_t i = 0; i < n; i++) {
        int v = qround(w[i] / s);
        if (v > 7) v = 7;
        if (v < -7) v = -7;
        const uint8_t nib = (uint8_t)(v & 0xF);
        if ((i & 1u) == 0) packed[i >> 1] |= nib;
        else               packed[i >> 1] |= (uint8_t)(nib << 4);
    }
    *scale = s;
    return 0;
}

void nn_dequant_i4_row(const uint8_t *packed, size_t n, float scale, float *out) {
    static const float LO[16] = { 0,-1,1,-2,2,-3,3,-4, 4,-5,5,-6,6,-7,7,0 };
    /* two's-complement decode: low nibbles hold signed values */
    for (size_t i = 0; i < n; i++) {
        const uint8_t byte = packed[i >> 1];
        const int v = (i & 1u) == 0
                    ? (int8_t)(byte << 4) >> 4      /* sign-extend low */
                    : (int8_t)(byte & 0xF0) >> 4;   /* sign-extend high */
        out[i] = (float)v * scale;
        (void)LO;
    }
}

/* ---- mxfp4 ---------------------------------------------------------------
 * e2m1 code -> value (before shared scale):
 *   0:0  1:0.5  2:1  3:1.5  4:2  5:3  6:4  7:6                       */
static const float MX_VAL[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };

int nn_quant_mxfp4_block(const float *w, size_t n,
                         uint8_t *scales, uint8_t *packed) {
    if (n % NN_MXFP_BLOCK != 0) return -1;
    const size_t nblk = n / NN_MXFP_BLOCK;
    memset(packed, 0, n / 2);
    for (size_t b = 0; b < nblk; b++) {
        const float *blk = w + b * NN_MXFP_BLOCK;
        float maxabs = 0.0f;
        for (int i = 0; i < NN_MXFP_BLOCK; i++) {
            const float a = blk[i] < 0 ? -blk[i] : blk[i];
            if (a > maxabs) maxabs = a;
        }
        /* smallest power of two S with maxabs/6 <= S. frexpf gives
         * maxabs/6 = m*2^e with m in [0.5,1); an EXACT power of two has
         * m == 0.5, which would overshoot by 2x - correct it. */
        int exp2 = 0;
        if (maxabs > 0.0f) {
            float mfrac = frexpf(maxabs / 6.0f, &exp2);
            if (mfrac == 0.5f) exp2 -= 1;
        }
        const float scale = exp2 >= 0 ? (float)(1 << exp2)
                                      : 1.0f / (float)(1 << (-exp2));
        scales[b] = (uint8_t)(exp2 + 127);
        for (int i = 0; i < NN_MXFP_BLOCK; i++) {
            const float v = blk[i] / scale;
            const float av = v < 0 ? -v : v;
            uint8_t code = 0;
            for (int c = 7; c >= 1; c--) {
                if (av >= MX_VAL[c] - 1e-9f) { code = (uint8_t)c; break; }
                /* nearest: compare midpoints instead? nearest-value matching
                 * with midpoints (v+next)/2 keeps error bounded by half-step */
            }
            /* refine to NEAREST representable value using midpoints */
            code = 0;
            float best = 0.0f;
            for (int cc = 0; cc < 8; cc++) {
                const float cand = MX_VAL[cc];
                const float d = av > cand ? av - cand : cand - av;
                if (cc == 0 || d < best - 1e-9f) { best = d; code = (uint8_t)cc; }
            }
            const uint8_t nib = (uint8_t)((blk[i] < 0 ? 0x8 : 0x0) | code);
            const size_t gi = (size_t)b * NN_MXFP_BLOCK + (size_t)i;
            if ((gi & 1u) == 0) packed[gi >> 1] |= nib;
            else                packed[gi >> 1] |= (uint8_t)(nib << 4);
        }
    }
    return 0;
}

void nn_dequant_mxfp4_block(const uint8_t *scales, const uint8_t *packed,
                            size_t n, float *out) {
    const size_t nblk = n / NN_MXFP_BLOCK;
    for (size_t b = 0; b < nblk; b++) {
        const float scale = ldexpf(1.0f, (int)scales[b] - 127);
        for (int i = 0; i < NN_MXFP_BLOCK; i++) {
            const size_t gi = b * NN_MXFP_BLOCK + (size_t)i;
            const uint8_t byte = packed[gi >> 1];
            const uint8_t nib = (gi & 1u) == 0 ? (byte & 0xF) : (byte >> 4);
            const float mag = MX_VAL[nib & 0x7];
            out[gi] = (nib & 0x8) ? -mag * scale : mag * scale;
        }
    }
}

/* ---- profiler -------------------------------------------------------------- */
#define PROF_MAX_ROWS 64

int nn_quant_profile(const float *w, size_t rows, size_t cols,
                     nn_qscheme_t scheme, nn_quant_report_t *rep) {
    memset(rep, 0, sizeof *rep);
    if (rows == 0 || cols == 0) return -1;

    size_t nsample = rows < PROF_MAX_ROWS ? rows : PROF_MAX_ROWS;
    rep->rows_sampled = nsample;

    int8_t  *q8  = malloc(cols);
    uint8_t *q4  = malloc((cols + 1) / 2);
    uint8_t *msc = malloc(cols / NN_MXFP_BLOCK + 1);
    uint8_t *mpk = malloc(cols / 2 + 1);
    float   *dq  = malloc(cols * sizeof(float));
    if (!q8 || !q4 || !msc || !mpk || !dq) { free(q8); free(q4); free(msc); free(mpk); free(dq); return -1; }

    double sum_rel = 0.0;
    for (size_t si = 0; si < nsample; si++) {
        const size_t r = rows <= nsample ? si : si * rows / nsample;
        const float *row = w + r * cols;
        float scale = 1.0f;
        double num = 0.0, den = 0.0;
        if (scheme == NN_Q_I8) {
            nn_quant_i8_row(row, cols, q8, &scale);
            nn_dequant_i8_row(q8, cols, scale, dq);
        } else if (scheme == NN_Q_I4) {
            nn_quant_i4_row(row, cols, q4, &scale);
            nn_dequant_i4_row(q4, cols, scale, dq);
        } else {
            nn_quant_mxfp4_block(row, cols, msc, mpk);
            nn_dequant_mxfp4_block(msc, mpk, cols, dq);
        }
        /* per-element relative error, NO epsilon: an outlier-driven row
         * scale makes tiny weights quantize to nothing, and those elements
         * must show ~100% error - that is exactly what the worst-row
         * receipt exists to expose (article evidence: 45-65% worst rows). */
        for (size_t i = 0; i < cols; i++) {
            const double wv = (double)row[i];
            const double dv = (double)dq[i] - wv;
            const double aw = wv < 0 ? -wv : wv;
            if (aw == 0.0) continue;   /* exact zero: nothing to lose */
            num += dv < 0 ? -dv / aw : dv / aw;
            den += 1.0;
        }
        const double rel = den > 0 ? num / den : 0.0;
        sum_rel += rel;
        if (rel > rep->worst_rel) { rep->worst_rel = rel; rep->worst_row = r; }
    }
    rep->mean_rel = sum_rel / (double)nsample;

    free(q8); free(q4); free(msc); free(mpk); free(dq);
    return 0;
}
