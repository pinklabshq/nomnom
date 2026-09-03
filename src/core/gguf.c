#include "gguf.h"
#include <stdlib.h>
#include <string.h>

#define GGUF_MAGIC 0x46554747   /* "GGUF" little-endian */
#define NN_QK_K 256
#define NN_K_SCALE_SIZE 12

static uint64_t read_u64(const uint8_t **p, const uint8_t *end)
{
    (void)end;
    uint64_t v = 0;
    int i;
    for (i = 0; i < 8; i++) v |= (uint64_t)(*p)[i] << (8 * i);
    *p += 8;
    return v;
}
static uint32_t read_u32(const uint8_t **p, const uint8_t *end)
{
    (void)end;
    uint32_t v = 0;
    int i;
    for (i = 0; i < 4; i++) v |= (uint32_t)(*p)[i] << (8 * i);
    *p += 4;
    return v;
}
/* IEEE 754 half -> single. Simple round-nearest, handles normals. */
static float f16_to_f32(uint16_t h)
{
    uint32_t sign = (h >> 15) & 1;
    int exp = (int)((h >> 10) & 0x1F) - 15;
    uint32_t mant = h & 0x3FF;
    if (exp == -15) {
        if (mant == 0) return 0.0f;
        /* subnormal: return 0 for tiny values */
        return sign ? -0.0f : 0.0f;
    }
    if (exp == 16) {
        if (mant == 0) return sign ? -1e38f : 1e38f;
        return 0.0f / 0.0f;
    }
    uint32_t f = ((uint32_t)sign << 31) |
                 (uint32_t)((exp + 127) << 23) |
                 (mant << 13);
    union { uint32_t u; float f; } c;
    c.u = f;
    return c.f;
}

static size_t tensor_nelem(const nn_gguf_tensor_t *t)
{
    size_t n = 1;
    int d;
    for (d = 0; d < (int)t->n_dims; d++) n *= (size_t)t->dim[d];
    return n;
}

static int read_string(const uint8_t **p, const uint8_t *end, char *buf, size_t bufsz)
{
    if (*p + 8 > end) return -1;
    uint64_t len = read_u64(p, end);
    if (*p + len > end) return -1;
    size_t copy = (size_t)len < bufsz - 1 ? (size_t)len : bufsz - 1;
    if (buf) {
        if (len > 0 && copy > 0) memcpy(buf, *p, copy);
        buf[copy] = '\0';
    }
    *p += len;
    return 0;
}

/* skip a kv value based on type; type is a uint32 we already consumed */
static int skip_value(const uint8_t **p, const uint8_t *end, uint32_t type)
{
    uint64_t len, i;
    switch (type) {
    case 0: case 1: *p += 1; return 0;
    case 2: case 3: *p += 2; return 0;
    case 4: case 5: *p += 4; return 0;
    case 10: case 11: *p += 8; return 0;
    case 6: *p += 4; return 0;
    case 7: *p += 1; return 0;
    case 9: *p += 4; return 0; /* bool */
    case 8: /* string */
        if (*p + 8 > end) return -1;
        len = read_u64(p, end);
        *p += len;
        return *p <= end ? 0 : -1;
    case 12: /* array */
        if (*p + 4 > end) return -1;
        type = read_u32(p, end);
        if (*p + 8 > end) return -1;
        len = read_u64(p, end);
        for (i = 0; i < len; i++)
            if (skip_value(p, end, type) != 0) return -1;
        return 0;
    default:
        return -1;
    }
}

int nn_gguf_open(nn_gguf_t *g, const uint8_t *data, size_t len)
{
    if (!g || !data || len < 24) return -1;
    memset(g, 0, sizeof(*g));
    const uint8_t *p = data;
    const uint8_t *end = data + len;

    uint32_t magic = read_u32(&p, end);
    if (magic != GGUF_MAGIC) return -1;
    g->version = read_u32(&p, end);
    if (g->version != 2 && g->version != 3) return -1;

    g->n_tensors = read_u64(&p, end);
    g->n_kv = read_u64(&p, end);
    g->base = data;
    g->base_len = len;

    uint64_t i;
    /* skip key/value pairs */
    for (i = 0; i < g->n_kv; i++) {
        char kbuf[256];
        if (read_string(&p, end, kbuf, sizeof(kbuf)) != 0) return -1;
        if (p + 4 > end) return -1;
        uint32_t vtype = read_u32(&p, end);
        if (skip_value(&p, end, vtype) != 0) return -1;
    }

    for (i = 0; i < g->n_tensors; i++) {
        nn_gguf_tensor_t *t = calloc(1, sizeof(*t));
        if (!t) return -1;
        if (read_string(&p, end, t->name, sizeof(t->name)) != 0) {
            free(t); return -1;
        }
        if (p + 4 > end) { free(t); return -1; }
        t->n_dims = read_u32(&p, end);
        if (t->n_dims > 4) { free(t); return -1; }
        int d;
        for (d = 0; d < (int)t->n_dims; d++)
            t->dim[d] = read_u64(&p, end);
        if (p + 4 > end) { free(t); return -1; }
        t->type = read_u32(&p, end);
        if (p + 8 > end) { free(t); return -1; }
        t->offset = read_u64(&p, end);

        size_t nelem = 1;
        for (d = 0; d < (int)t->n_dims; d++) nelem *= (size_t)t->dim[d];
        t->size = nelem * 4;  /* worst case f32; corrected by dequant path */

        t->next = g->tensors;
        g->tensors = t;
    }

    /* tensor data alignment: default 32 */
    size_t tensor_start = (size_t)(p - data);
    size_t align = 32;
    if (tensor_start % align != 0)
        tensor_start += align - (tensor_start % align);
    g->data_offset = tensor_start;

    for (nn_gguf_tensor_t *t = g->tensors; t; t = t->next) {
        size_t off = g->data_offset + t->offset;
        size_t bsz = 0;
        size_t n = tensor_nelem(t);
        switch (t->type) {
        case NN_GGML_F32: bsz = n * 4; break;
        case NN_GGML_F16: bsz = n * 2; break;
        case NN_GGML_Q4_0: bsz = (n / 32) * 18; break;
        case NN_GGML_Q5_0: bsz = (n / 32) * 22; break;
        case NN_GGML_Q8_0: bsz = (n / 32) * 34; break;
        case NN_GGML_Q4_K: bsz = (n / NN_QK_K) * (4 + NN_K_SCALE_SIZE + NN_QK_K / 2); break;
        case NN_GGML_Q5_K: bsz = (n / NN_QK_K) * (4 + NN_K_SCALE_SIZE + NN_QK_K / 8 + NN_QK_K / 2); break;
        case NN_GGML_Q6_K: bsz = (n / NN_QK_K) * (2 + NN_QK_K / 2 + NN_QK_K / 4 + NN_QK_K / 16); break;
        /* llama.cpp block layouts (ggml-quants.h):
         * Q8_K: half d, int8 qs[256], half bsums[16]           -> 290 B
         * Q2_K: half d, half dmin, u8 scales[16], u8 qs[64]    ->  84 B
         * Q3_K: half d, half mind, u8 hmask[32], u8 qs[64],
         *        u8 scales[12]                                  -> 112 B
         * (mind is stored but unused by dequant, like llama.)  */
        case NN_GGML_Q8_K: bsz = (n / NN_QK_K) * ((int)sizeof(uint16_t) + NN_QK_K + NN_QK_K / 16 * (int)sizeof(int16_t)); break;
        case NN_GGML_Q2_K: bsz = (n / NN_QK_K) * (4 + NN_QK_K / 16 + NN_QK_K / 4); break;
        case NN_GGML_Q3_K: bsz = (n / NN_QK_K) * (4 + NN_QK_K / 8 + NN_QK_K / 4 + NN_K_SCALE_SIZE); break;
        default:           bsz = n * 4; break;
        }
        t->size = bsz;
        if (off + bsz > len) { t->data = NULL; }
        else { t->data = data + off; }
    }

    return 0;
}

void nn_gguf_close(nn_gguf_t *g)
{
    if (!g) return;
    nn_gguf_tensor_t *t = g->tensors, *n;
    while (t) {
        n = t->next; free(t); t = n;
    }
    memset(g, 0, sizeof(*g));
}

nn_gguf_tensor_t *nn_gguf_find(nn_gguf_t *g, const char *name)
{
    if (!g || !name) return NULL;
    nn_gguf_tensor_t *t;
    for (t = g->tensors; t; t = t->next)
        if (!strcmp(t->name, name)) return t;
    return NULL;
}

static int dequant_q4_0(const uint8_t *src, float *out, size_t n)
{
    if (n % 32 != 0) return -1;
    size_t nb = n / 32;
    size_t b;
    for (b = 0; b < nb; b++) {
        uint16_t s = (uint16_t)(src[0] | (src[1] << 8));
        float d = f16_to_f32(s);
        const uint8_t *qs = src + 2;
        int i;
        for (i = 0; i < 32; i++) {
            uint8_t v = (qs[i >> 1] >> ((i & 1) << 2)) & 0xF;
            *out++ = ((float)v - 8.0f) * d;
        }
        src += 18;
    }
    return 0;
}

static int dequant_q5_0(const uint8_t *src, float *out, size_t n)
{
    if (n % 32 != 0) return -1;
    size_t nb = n / 32;
    size_t b;
    for (b = 0; b < nb; b++) {
        uint16_t s = (uint16_t)(src[0] | (src[1] << 8));
        float d = f16_to_f32(s);
        const uint8_t *qh = src + 2;
        const uint8_t *qs = src + 6;
        int i;
        for (i = 0; i < 32; i++) {
            uint8_t l = (qs[i >> 1] >> ((i & 1) << 2)) & 0xF;
            uint8_t h = (qh[i >> 3] >> (i & 7)) & 1;
            uint8_t v = l | (h << 4);
            *out++ = ((float)v - 16.0f) * d;
        }
        src += 22;
    }
    return 0;
}

static int dequant_q8_0(const uint8_t *src, float *out, size_t n)
{
    if (n % 32 != 0) return -1;
    size_t nb = n / 32;
    size_t b;
    for (b = 0; b < nb; b++) {
        uint16_t s = (uint16_t)(src[0] | (src[1] << 8));
        float d = f16_to_f32(s);
        const int8_t *qs = (const int8_t *)(src + 2);
        int i;
        for (i = 0; i < 32; i++) *out++ = (float)qs[i] * d;
        src += 34;
    }
    return 0;
}

static void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m)
{
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

static int dequant_q4_K(const uint8_t *src, float *out, size_t n)
{
    if (n % NN_QK_K != 0) return -1;
    size_t nb = n / NN_QK_K;
    size_t b;
    for (b = 0; b < nb; b++) {
        uint16_t d16 = (uint16_t)(src[0] | (src[1] << 8));
        uint16_t m16 = (uint16_t)(src[2] | (src[3] << 8));
        float d = f16_to_f32(d16);
        float min = f16_to_f32(m16);
        const uint8_t *scales = src + 4;
        const uint8_t *q = src + 4 + NN_K_SCALE_SIZE;
        int is = 0, j;
        for (j = 0; j < NN_QK_K; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, scales, &sc, &m);
            float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, scales, &sc, &m);
            float d2 = d * sc, m2 = min * m;
            int l;
            for (l = 0; l < 32; ++l) *out++ = d1 * (q[l] & 0xF) - m1;
            for (l = 0; l < 32; ++l) *out++ = d2 * (q[l] >> 4) - m2;
            q += 32; is += 2;
        }
        src += 4 + NN_K_SCALE_SIZE + NN_QK_K / 2;
    }
    return 0;
}

static int dequant_q5_K(const uint8_t *src, float *out, size_t n)
{
    if (n % NN_QK_K != 0) return -1;
    size_t nb = n / NN_QK_K;
    size_t b;
    for (b = 0; b < nb; b++) {
        uint16_t d16 = (uint16_t)(src[0] | (src[1] << 8));
        uint16_t m16 = (uint16_t)(src[2] | (src[3] << 8));
        float d = f16_to_f32(d16);
        float min = f16_to_f32(m16);
        const uint8_t *scales = src + 4;
        const uint8_t *qh = src + 4 + NN_K_SCALE_SIZE;
        const uint8_t *ql = src + 4 + NN_K_SCALE_SIZE + NN_QK_K / 8;
        int is = 0, j;
        uint8_t u1 = 1, u2 = 2;
        for (j = 0; j < NN_QK_K; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, scales, &sc, &m);
            float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, scales, &sc, &m);
            float d2 = d * sc, m2 = min * m;
            int l;
            for (l = 0; l < 32; ++l) *out++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (l = 0; l < 32; ++l) *out++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32; is += 2;
            u1 <<= 2; u2 <<= 2;
        }
        src += 4 + NN_K_SCALE_SIZE + NN_QK_K / 8 + NN_QK_K / 2;
    }
    return 0;
}

static int dequant_q6_K(const uint8_t *src, float *out, size_t n)
{
    if (n % NN_QK_K != 0) return -1;
    size_t nb = n / NN_QK_K;
    size_t b;
    for (b = 0; b < nb; b++) {
        const uint8_t *ql = src;
        const uint8_t *qh = src + NN_QK_K / 2;
        const int8_t *scales = (const int8_t *)(src + NN_QK_K / 2 + NN_QK_K / 4);
        uint16_t d16 = (uint16_t)(src[NN_QK_K / 2 + NN_QK_K / 4 + NN_QK_K / 16] |
                                  (src[NN_QK_K / 2 + NN_QK_K / 4 + NN_QK_K / 16 + 1] << 8));
        float d = f16_to_f32(d16);
        int n_pos;
        for (n_pos = 0; n_pos < NN_QK_K; n_pos += 128) {
            int l;
            for (l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                out[l + 0] = d * scales[is + 0] * q1;
                out[l + 32] = d * scales[is + 2] * q2;
                out[l + 64] = d * scales[is + 4] * q3;
                out[l + 96] = d * scales[is + 6] * q4;
            }
            out += 128;
            ql += 64;
            qh += 32;
            scales += 8;
        }
        src += 2 + NN_QK_K / 2 + NN_QK_K / 4 + NN_QK_K / 16;
    }
    return 0;
}

static int dequant_q8_K(const uint8_t *src, float *out, size_t n)
{
    if (n % NN_QK_K != 0) return -1;
    size_t nb = n / NN_QK_K;
    size_t b;
    for (b = 0; b < nb; b++) {
        uint16_t d16 = (uint16_t)(src[0] | (src[1] << 8));
        float d = f16_to_f32(d16);
        const int8_t *qs = (const int8_t *)(src + 2);
        int i;
        for (i = 0; i < NN_QK_K; i++) *out++ = d * (float)qs[i];
        src += 2 * (int)sizeof(uint16_t) + NN_QK_K + NN_QK_K / 16 * (int)sizeof(int16_t);
    }
    return 0;
}

static int dequant_q2_K(const uint8_t *src, float *out, size_t n)
{
    if (n % NN_QK_K != 0) return -1;
    size_t nb = n / NN_QK_K;
    size_t b;
    for (b = 0; b < nb; b++) {
        uint16_t d16 = (uint16_t)(src[0] | (src[1] << 8));
        uint16_t m16 = (uint16_t)(src[2] | (src[3] << 8));
        const uint8_t *scales = src + 4;
        const uint8_t *q = src + 4 + NN_QK_K / 16;
        float d = f16_to_f32(d16);
        float min = f16_to_f32(m16);
        int is = 0, n_pos;
        for (n_pos = 0; n_pos < NN_QK_K; n_pos += 128) {
            int shift = 0, j;
            for (j = 0; j < 4; ++j) {
                uint8_t sc = scales[is++];
                float dl = d * (sc & 0xF), ml = min * (sc >> 4);
                int l;
                for (l = 0; l < 16; ++l) *out++ = dl * (int8_t)((q[l] >> shift) & 3) - ml;
                sc = scales[is++];
                dl = d * (sc & 0xF); ml = min * (sc >> 4);
                for (l = 0; l < 16; ++l) *out++ = dl * (int8_t)((q[l + 16] >> shift) & 3) - ml;
                shift += 2;
            }
            q += 32;
        }
        src += 2 * (int)sizeof(uint16_t) + NN_QK_K / 16 + NN_QK_K / 4;
    }
    return 0;
}

static int dequant_q3_K(const uint8_t *src, float *out, size_t n)
{
    if (n % NN_QK_K != 0) return -1;
    size_t nb = n / NN_QK_K;
    size_t b;
    for (b = 0; b < nb; b++) {
        uint16_t d16 = (uint16_t)(src[0] | (src[1] << 8));
        float d_all = f16_to_f32(d16);
        /* mind lives at src[2..3]; dequant ignores it (llama does too) */
        const uint8_t *hm = src + 4;
        const uint8_t *q = src + 4 + NN_QK_K / 8;
        const uint8_t *scales_raw = src + 4 + NN_QK_K / 8 + NN_QK_K / 4;
        /* expand 12 packed scale bytes into 16 int8 scales once per block */
        uint32_t aux[4];
        uint32_t tmp;
        const int8_t *scales;
        int n_pos, is;
        uint8_t m;
        memcpy(aux, scales_raw, 12);
        tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & 0x0F0F0F0F) | (((tmp >> 4) & 0x03030303) << 4);
        aux[3] = ((aux[1] >> 4) & 0x0F0F0F0F) | (((tmp >> 6) & 0x03030303) << 4);
        aux[0] = (aux[0] & 0x0F0F0F0F) | (((tmp >> 0) & 0x03030303) << 4);
        aux[1] = (aux[1] & 0x0F0F0F0F) | (((tmp >> 2) & 0x03030303) << 4);
        scales = (const int8_t *)aux;

        for (n_pos = 0, m = 1, is = 0; n_pos < NN_QK_K; n_pos += 128) {
            int shift = 0, j;
            for (j = 0; j < 4; ++j) {
                int l;
                float dl;
                dl = d_all * (scales[is++] - 32);
                for (l = 0; l < 16; ++l) {
                    *out++ = dl * ((int8_t)((q[l + 0] >> shift) & 3) - ((hm[l + 0] & m) ? 0 : 4));
                }
                dl = d_all * (scales[is++] - 32);
                for (l = 0; l < 16; ++l) {
                    *out++ = dl * ((int8_t)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                }
                m <<= 1;
                shift += 2;
            }
            q += 32;
        }
        src += 4 + NN_QK_K / 8 + NN_QK_K / 4 + NN_K_SCALE_SIZE;
    }
    return 0;
}

int nn_gguf_dequant_tensor(const nn_gguf_tensor_t *t, float *out, size_t out_n)
{
    if (!t || !out) return -1;
    size_t n = tensor_nelem(t);
    if (out_n < n) return -1;
    if (!t->data) return -1;
    size_t i;
    const uint8_t *p = t->data;

    switch (t->type) {
    case NN_GGML_F32:
        for (i = 0; i < n; i++) {
            union { uint32_t u; float f; } c;
            c.u = (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
                  ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
            *out++ = c.f;
            p += 4;
        }
        return 0;
    case NN_GGML_F16:
        for (i = 0; i < n; i++) {
            uint16_t h = (uint16_t)(p[0] | (p[1] << 8));
            *out++ = f16_to_f32(h);
            p += 2;
        }
        return 0;
    case NN_GGML_Q4_0:
        return dequant_q4_0(p, out, n);
    case NN_GGML_Q5_0:
        return dequant_q5_0(p, out, n);
    case NN_GGML_Q8_0:
        return dequant_q8_0(p, out, n);
    case NN_GGML_Q4_K:
        return dequant_q4_K(p, out, n);
    case NN_GGML_Q5_K:
        return dequant_q5_K(p, out, n);
    case NN_GGML_Q6_K:
        return dequant_q6_K(p, out, n);
    case NN_GGML_Q8_K:
        return dequant_q8_K(p, out, n);
    case NN_GGML_Q2_K:
        return dequant_q2_K(p, out, n);
    case NN_GGML_Q3_K:
        return dequant_q3_K(p, out, n);
    default:
        return -1;
    }
}
