/* tests/test_flashattn.c - PR41 flash-attention CPU skeleton gates.
 *
 * Verifies nn_flash_attention_decode / nn_flash_attention_prefill against an
 * independent naive attention reference (double accumulation) on random data,
 * including positions that cross the BLOCK=64 tile boundary.
 *
 * Run: ./build/test_flashattn
 */
#include "flashattn.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int fails = 0, checks = 0;
static void chk(const char *name, int ok)
{
    printf("  %-56s %s\n", name, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
    checks++;
}

static float frand(uint32_t *st)
{
    *st = *st * 1664525u + 1013904223u;
    return ((float)((*st >> 8) & 0xFFFF) / 65535.0f) - 0.5f;
}

static float dotd(const float *a, const float *b, int n)
{
    double s = 0.0;
    int i;
    for (i = 0; i < n; i++) s += (double)a[i] * (double)b[i];
    return (float)s;
}

/* naive decode: out[nh*hd] for row pos */
static void naive_decode(float *out, const float *q, const float *kc,
                         const float *vc, int pos, int nh, int kvh, int hd,
                         int H, float inv)
{
    int h, i, k;
    for (h = 0; h < nh; h++) {
        const int g = (h * kvh) / nh;
        const float *qh = q + (size_t)h * hd;
        float *oh = out + (size_t)h * hd;
        int n = pos + 1;
        double *sc = malloc((size_t)n * sizeof(double));
        double mx = -1e300;
        double sum = 0.0;
        for (k = 0; k < n; k++) {
            sc[k] = (double)dotd(qh, kc + (size_t)k * H + (size_t)g * hd, hd)
                    * (double)inv;
            if (sc[k] > mx) mx = sc[k];
        }
        for (k = 0; k < n; k++) { sc[k] = exp(sc[k] - mx); sum += sc[k]; }
        for (i = 0; i < hd; i++) {
            double acc = 0.0;
            for (k = 0; k < n; k++)
                acc += sc[k] * (double)vc[(size_t)k * H + (size_t)g * hd + i];
            oh[i] = (float)(acc / sum);
        }
        free(sc);
    }
}

static void naive_prefill(float *out, const float *Q, const float *kc,
                          const float *vc, int start_pos, int T,
                          int nh, int kvh, int hd, int H, float inv)
{
    int t;
    for (t = 0; t < T; t++) {
        float tmp[4 * 64];
        memset(tmp, 0, sizeof tmp);
        naive_decode(tmp, Q + (size_t)t * H, kc, vc, start_pos + t,
                     nh, kvh, hd, H, inv);
        memcpy(out + (size_t)t * H, tmp, (size_t)nh * hd * sizeof(float));
    }
}

static void run_case(const char *tag, int nh, int kvh, int hd, int H,
                     int pos, int T, int start_pos)
{
    uint32_t seed = (uint32_t)(0x91F0u + (uint32_t)nh * 31 + (uint32_t)hd * 7);
    const int MAXC = 256;
    float *q  = malloc((size_t)MAXC * H * sizeof(float));
    float *kc = malloc((size_t)MAXC * H * sizeof(float));
    float *vc = malloc((size_t)MAXC * H * sizeof(float));
    float *got = malloc((size_t)MAXC * H * sizeof(float));
    float *exp = malloc((size_t)MAXC * H * sizeof(float));
    int i;
    for (i = 0; i < MAXC * H; i++) { q[i] = frand(&seed); kc[i] = frand(&seed); vc[i] = frand(&seed); }
    const float inv = 1.0f / sqrtf((float)hd);
    float scr[256];

    /* decode */
    naive_decode(exp, q, kc, vc, pos, nh, kvh, hd, H, inv);
    nn_flash_attention_decode(got, scr, q, kc, vc, pos, nh, kvh, hd, MAXC, H, inv);
    float md = 0.0f;
    for (i = 0; i < nh * hd; i++) { float d = fabsf(got[i] - exp[i]); if (d > md) md = d; }
    char nm[96];
    snprintf(nm, sizeof nm, "%s decode pos=%d: maxerr=%.2e", tag, pos, md);
    chk(nm, md < 5e-4f);

    /* prefill */
    naive_prefill(exp, q, kc, vc, start_pos, T, nh, kvh, hd, H, inv);
    nn_flash_attention_prefill(got, scr, q, kc, vc, start_pos, T,
                               nh, kvh, hd, MAXC, H, inv);
    md = 0.0f;
    for (i = 0; i < T * nh * hd; i++) { float d = fabsf(got[i] - exp[i]); if (d > md) md = d; }
    snprintf(nm, sizeof nm, "%s prefill T=%d sp=%d: maxerr=%.2e", tag, T, start_pos, md);
    chk(nm, md < 5e-4f);

    free(q); free(kc); free(vc); free(got); free(exp);
}

int main(void)
{
    /* GQA decode + prefill, crossing the BLOCK=64 tile boundary.
     * H is the Q row stride = nh * hd = 128 (NOT kvh * hd = 64): with the
     * wrong stride, heads h>=2 land inside the NEXT token row and the
     * maxerr sweep reads heap bytes the flash path never wrote -
     * allocator-dependent results (CI VM deterministically failed the bnd
     * case with maxerr=0.554 while this machine passed). */
    run_case("nh4 kvh2 hd32", 4, 2, 32, 128, 127, 5, 3);
    run_case("nh4 kvh2 hd32 bnd", 4, 2, 32, 128, 63, 3, 126);
    /* no GQA */
    run_case("nh2 kvh2 hd16", 2, 2, 16, 32, 20, 4, 0);
    /* tiny head_dim */
    run_case("nh1 kvh1 hd8", 1, 1, 8, 8, 130, 2, 100);
    printf("test_flashattn: %d checks, %d FAILED\n", checks, fails);
    return fails ? 1 : 0;
}
