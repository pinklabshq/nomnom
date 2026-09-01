#include "flashattn.h"
#include "nomnom/nomnom.h"   /* nn_dot4 */
#include <math.h>
#include <string.h>

#define BLOCK 64

static void flash_dec_head(float *out, const float *q,
                           const float *k_cache, const float *v_cache,
                           int pos, int hd, int H, float inv, int g)
{
    if (hd > 1024) hd = 1024;
    const int n = pos + 1;
    float s[BLOCK];
    float acc[1024];
    int i;
    for (i = 0; i < hd; i++) acc[i] = 0.0f;
    float m = -1e30f, l = 0.0f;

    int j = 0;
    for (; j < n; j += BLOCK) {
        int end = j + BLOCK;
        if (end > n) end = n;
        int k;
        for (k = j; k < end; k++) {
            const float *kj = k_cache + (size_t)k * H + (size_t)g * hd;
            s[k - j] = nn_dot4(q, kj, hd) * inv;
        }
        float mb = s[0];
        for (k = 1; k < end - j; k++) if (s[k] > mb) mb = s[k];
        float newm = mb > m ? mb : m;
        float scale_l = expf(m - newm);
        float sum = 0.0f;
        for (k = j; k < end; k++) {
            float e = expf(s[k - j] - newm);
            s[k - j] = e;
            sum += e;
        }
        l = l * scale_l + sum;
        float scale_a = scale_l;
        for (i = 0; i < hd; i++) acc[i] *= scale_a;
        for (k = j; k < end; k++) {
            const float *vj = v_cache + (size_t)k * H + (size_t)g * hd;
            float w = s[k - j];
            for (i = 0; i < hd; i++) acc[i] += w * vj[i];
        }
        m = newm;
    }
    float inv_l = 1.0f / l;
    for (i = 0; i < hd; i++) out[i] = acc[i] * inv_l;
}

void nn_flash_attention_decode(float *out, float *scores_scratch,
                               const float *q, const float *k_cache,
                               const float *v_cache,
                               int pos, int nh, int kvh, int hd,
                               int max_ctx, int H, float inv_scale)
{
    int h;
    (void)scores_scratch; (void)max_ctx;
    for (h = 0; h < nh; h++) {
        const int g = (h * kvh) / nh;
        const float *qh = q + (size_t)h * hd;
        float *oh = out + (size_t)h * hd;
        flash_dec_head(oh, qh, k_cache, v_cache, pos, hd, H, inv_scale, g);
    }
}

static void flash_pre_head(float *out, const float *qi,
                           const float *k_cache, const float *v_cache,
                           int upto, int hd, int H, float inv, int g)
{
    if (hd > 1024) hd = 1024;
    float s[BLOCK];
    float acc[1024];
    int i;
    for (i = 0; i < hd; i++) acc[i] = 0.0f;
    float m = -1e30f, l = 0.0f;

    int j = 0;
    for (; j < upto; j += BLOCK) {
        int end = j + BLOCK;
        if (end > upto) end = upto;
        int k;
        for (k = j; k < end; k++) {
            const float *kj = k_cache + (size_t)k * H + (size_t)g * hd;
            s[k - j] = nn_dot4(qi, kj, hd) * inv;
        }
        float mb = s[0];
        for (k = 1; k < end - j; k++) if (s[k] > mb) mb = s[k];
        float newm = mb > m ? mb : m;
        float scale_l = expf(m - newm);
        float sum = 0.0f;
        for (k = j; k < end; k++) {
            float e = expf(s[k - j] - newm);
            s[k - j] = e;
            sum += e;
        }
        l = l * scale_l + sum;
        float scale_a = scale_l;
        for (i = 0; i < hd; i++) acc[i] *= scale_a;
        for (k = j; k < end; k++) {
            const float *vj = v_cache + (size_t)k * H + (size_t)g * hd;
            float w = s[k - j];
            for (i = 0; i < hd; i++) acc[i] += w * vj[i];
        }
        m = newm;
    }
    float inv_l = 1.0f / l;
    for (i = 0; i < hd; i++) out[i] = acc[i] * inv_l;
}

void nn_flash_attention_prefill(float *out, float *scores_scratch,
                                const float *Q, const float *k_cache,
                                const float *v_cache,
                                int start_pos, int T, int nh, int kvh, int hd,
                                int max_ctx, int H, float inv_scale)
{
    int h, t;
    (void)scores_scratch; (void)max_ctx;
    for (t = 0; t < T; t++) {
        for (h = 0; h < nh; h++) {
            const int g = (h * kvh) / nh;
            const float *qi = Q + (size_t)t * H + (size_t)h * hd;
            float *oh = out + (size_t)t * H + (size_t)h * hd;
            int upto = start_pos + t + 1;
            flash_pre_head(oh, qi, k_cache, v_cache, upto, hd, H, inv_scale, g);
        }
    }
}
