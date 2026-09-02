/* tests/test_gguf.c - PR41 GGUF parser + dequantizer gates.
 *
 * Builds a synthetic GGUF file in memory whose tensor data uses the EXACT
 * llama.cpp block layouts (ggml-quants.h) and verifies:
 *   - header refusal on bad magic / bad version / excessive dims
 *   - tensor metadata (names, dims, types, offsets) round-trips exactly
 *   - find() by name; unknown name -> NULL
 *   - EXACT dequant for F32, F16, Q8_0, Q4_0, Q5_0, Q8_K, Q2_K, Q3_K,
 *     Q4_K, Q5_K, Q6_K against independent references derived from the
 *     llama layout (kills wrong offset/stride/block-size bugs)
 *   - truncated file: the cut tensor's data is rejected
 *
 * Run: ./build/test_gguf
 */
#include "gguf.h"
#include "iq_tables.h"   /* nn_kvalues_iq4nl etc.: reference for IQ checks */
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

/* ---- little-endian serialization into a growable blob ---- */
typedef struct { uint8_t *b; size_t n, cap; } blob_t;
static void bpush(blob_t *z, const void *p, size_t nz)
{
    if (z->n + nz > z->cap) {
        z->cap = (z->cap ? z->cap * 2 : 4096) + nz;
        z->b = realloc(z->b, z->cap);
    }
    memcpy(z->b + z->n, p, nz);
    z->n += nz;
}
static void b16(blob_t *z, uint16_t v) { bpush(z, &v, 2); }
static void b32(blob_t *z, uint32_t v) { bpush(z, &v, 4); }
static void b64(blob_t *z, uint64_t v) { bpush(z, &v, 8); }
static void bstr(blob_t *z, const char *s)
{
    uint64_t len = strlen(s) + 1;
    b64(z, len);
    bpush(z, s, (size_t)len);
}
static uint16_t f16bits(float f)   /* exact fp16 encode, normals only */
{
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t s = (u >> 31) & 1;
    int e = (int)((u >> 23) & 0xFF) - 127 + 15;
    uint32_t m = (u >> 13) & 0x3FF;
    return (uint16_t)((s << 15) | ((uint32_t)e << 10) | m);
}

typedef struct {
    const char *name;
    uint32_t type;
    uint32_t n_dims;
    uint64_t dim[4];
    size_t bsz;
    uint64_t offset;
} tinfo_t;

/* llama.cpp bytes per block for 32-weight simple types and 256-weight K-types */
static size_t gsize(uint32_t type, size_t nelem)
{
    switch (type) {
    case NN_GGML_F32:  return nelem * 4;
    case NN_GGML_F16:  return nelem * 2;
    case NN_GGML_Q4_0: return (nelem / 32) * 18;
    case NN_GGML_Q5_0: return (nelem / 32) * 22;
    case NN_GGML_Q8_0: return (nelem / 32) * 34;
    case NN_GGML_Q2_K: return (nelem / 256) * 84;    /* d,dmin,16sc,64qs */
    case NN_GGML_Q3_K: return (nelem / 256) * 112;   /* d,mind,hm,64qs,12sc */
    case NN_GGML_IQ1_S:   return (nelem / 256) * 50;    /* d, 32qs, 16qh */
    case NN_GGML_IQ2_XXS: return (nelem / 256) * 66;    /* d, u16qs[32] */
    case NN_GGML_IQ2_XS:  return (nelem / 256) * 74;    /* d, u16qs[32], 8sc */
    case NN_GGML_IQ3_XXS: return (nelem / 256) * 98;    /* d, 96qs */
    case NN_GGML_IQ4_NL:  return (nelem / 32) * 18;     /* d, 16qs */
    case NN_GGML_IQ4_XS:  return (nelem / 256) * 136;   /* d, scl_h, scl_l[4], 128qs */
    case NN_GGML_Q4_K: return (nelem / 256) * 144;   /* d,dmin,12sc,128qs */
    case NN_GGML_Q5_K: return (nelem / 256) * 176;   /* d,dmin,12sc,32qh,128ql */
    case NN_GGML_Q6_K: return (nelem / 256) * 210;   /* d,128ql,64qh,16sc */
    case NN_GGML_Q8_K: return (nelem / 256) * 290;   /* d(half),256qs,16bsums */
    default: return nelem * 4;
    }
}

static uint64_t put_data(blob_t *z, tinfo_t *ti)
{
    uint8_t blk[512];
    /* sub-block scale pattern shared by Q4_K/Q5_K serializers
     * (get_scale_min_k4: j<4 -> q[j]&63; j>=4 -> q[j+4]&0xF) */
    static const uint8_t scq4[8] = {2, 3, 4, 5, 6, 7, 8, 9};
    ti->offset = z->n;
    switch (ti->type) {
    case NN_GGML_F32: {
        float v[6]; int i;
        for (i = 0; i < 6; i++) v[i] = (float)i;
        bpush(z, v, sizeof v);
        break;
    }
    case NN_GGML_F16: {
        float v[4] = {1.5f, -2.0f, 0.25f, 3.25f}; int i;
        for (i = 0; i < 4; i++) b16(z, f16bits(v[i]));
        break;
    }
    case NN_GGML_Q8_0: {      /* d, 32 int8 */
        memset(blk, 0, sizeof blk);
        memcpy(blk, &(uint16_t){ f16bits(1.5f) }, 2);
        int i;
        for (i = 0; i < 32; i++) ((int8_t *)&blk[2])[i] = (int8_t)(i - 16);
        bpush(z, blk, 34);
        break;
    }
    case NN_GGML_Q4_0: {      /* 2 blocks: d, 16 nibble bytes */
        int bl, i;
        for (bl = 0; bl < 2; bl++) {
            memset(blk, 0, 18);
            memcpy(blk, &(uint16_t){ f16bits(2.0f) }, 2);
            for (i = 0; i < 16; i++)
                blk[2 + i] = (uint8_t)(((i * 2) & 0xF) | (((i * 2 + 1) & 0xF) << 4));
            bpush(z, blk, 18);
        }
        break;
    }
    case NN_GGML_Q5_0: {      /* d, qh[4], qs[16] */
        memset(blk, 0, 22);
        memcpy(blk, &(uint16_t){ f16bits(1.0f) }, 2);
        int i;
        for (i = 0; i < 32; i++) {
            uint8_t nib = (uint8_t)(i & 0xF);
            blk[6 + (i >> 1)] |= (uint8_t)(nib << ((i & 1) << 2));
            blk[2 + (i >> 3)] |= (uint8_t)(((i >> 4) & 1) << (i & 7));
        }
        bpush(z, blk, 22);
        break;
    }
    case NN_GGML_Q8_K: {      /* d half, 256 int8, 16 int16 bsums */
        memset(blk, 0, 290);
        memcpy(blk, &(uint16_t){ f16bits(0.5f) }, 2);
        int i;
        for (i = 0; i < 256; i++)
            ((int8_t *)&blk[2])[i] = (int8_t)((i % 128) - 64);  /* fits int8 */
        bpush(z, blk, 290);
        break;
    }
    case NN_GGML_Q2_K: {      /* d=1, dmin=0, scales[16]=i, qs[64]=b&0x3F */
        memset(blk, 0, 84);
        memcpy(blk, &(uint16_t){ f16bits(1.0f) }, 2);
        int i;
        for (i = 0; i < 16; i++) blk[4 + i] = (uint8_t)i;
        for (i = 0; i < 64; i++) blk[20 + i] = (uint8_t)(i & 0x3F);
        bpush(z, blk, 84);
        break;
    }
    case NN_GGML_Q3_K: {      /* d=1, mind=0, hm=0xFF, qs=b&0x3F,
                                 scales: 8x0x00 + 4x0xFF (=> 16 scales of 48) */
        memset(blk, 0, 112);
        memcpy(blk, &(uint16_t){ f16bits(1.0f) }, 2);
        int i;
        for (i = 0; i < 32; i++) blk[4 + i] = 0xFF;
        for (i = 0; i < 64; i++) blk[36 + i] = (uint8_t)(i & 0x3F);
        for (i = 0; i < 4; i++)  blk[100 + 8 + i] = 0xFF;
        bpush(z, blk, 112);
        break;
    }
    case NN_GGML_Q4_K: {      /* d=1, dmin=0; 12B scales: d1..d4 6-bit @0-3,
                                   m1..m4 @4-7, d5..m8 packed 4-bit @8-11 */
        memset(blk, 0, 144);
        memcpy(blk, &(uint16_t){ f16bits(1.0f) }, 2);
        memcpy(blk + 4, scq4, 4);          /* d1..d4 (get_scale_min_k4 j<4) */
        memcpy(blk + 12, scq4 + 4, 4);     /* low nibbles of bytes 8..11 */
        int i;
        for (i = 0; i < 128; i++) blk[16 + i] = (uint8_t)(i & 0xF);
        bpush(z, blk, 144);
        break;
    }
    case NN_GGML_Q5_K: {      /* d=1, dmin=0, scales like Q4_K, qh=0, ql=b&0xF */
        memset(blk, 0, 176);
        memcpy(blk, &(uint16_t){ f16bits(1.0f) }, 2);
        memcpy(blk + 4, scq4, 4);
        memcpy(blk + 12, scq4 + 4, 4);
        int i;
        for (i = 0; i < 128; i++) blk[48 + i] = (uint8_t)(i & 0xF);
        bpush(z, blk, 176);
        break;
    }
    case NN_GGML_Q6_K: {      /* d=1, ql=b&0xF, qh=0, scales=1 x16 */
        memset(blk, 0, 210);
        memcpy(blk + 208, &(uint16_t){ f16bits(1.0f) }, 2);
        int i;
        for (i = 0; i < 128; i++) blk[i] = (uint8_t)(i & 0xF);
        for (i = 0; i < 16; i++)  blk[192 + i] = 1;
        bpush(z, blk, 210);
        break;
    }
    /* ---- IQ (classic llama block layouts; zero-block + controlled values) */
    case NN_GGML_IQ2_XXS: {  /* d=1, aux32[0]=0, aux32[1]=0x90000000:
        scale 9 -> db=1*(0.5+9)*0.25=2.375; grid idx 0 = all bytes 8; signs 0
        -> out = 2.375*8 = 19.0 for all 32 in the first ib32 block. */
        memset(blk, 0, 66);
        memcpy(blk, &(uint16_t){ f16bits(1.0f) }, 2);
        blk[2+7] = 0x10;
        bpush(z, blk, 66);
        break;
    }
    case NN_GGML_IQ2_XS: {   /* d=2, scales[0]=0x01: db0=2*(0.5+1)*0.25=0.75,
        db1=2*(0.5+0)*0.25=0.25; qs idx 0 -> grid 8s. l=0,1->6.0; l=2,3->2.0 */
        memset(blk, 0, 74);
        memcpy(blk, &(uint16_t){ f16bits(2.0f) }, 2);
        blk[2] = 0x01;
        bpush(z, blk, 74);
        break;
    }
    case NN_GGML_IQ3_XXS: {  /* zero block -> exact 0 (d=0) */
        memset(blk, 0, 98);
        bpush(z, blk, 98);
        break;
    }
    case NN_GGML_IQ1_S: {    /* zero block -> exact 0 (d=0 kills dl) */
        memset(blk, 0, 50);
        bpush(z, blk, 50);
        break;
    }
    case NN_GGML_IQ4_NL: {   /* d=1, qs[j]=j&0xf -> out = kvalues[qs] exact */
        memset(blk, 0, 18);
        memcpy(blk, &(uint16_t){ f16bits(1.0f) }, 2);
        int i;
        for (i = 0; i < 16; i++) blk[2 + i] = (uint8_t)(i & 0xF);
        bpush(z, blk, 18);
        break;
    }
    case NN_GGML_IQ4_XS: {   /* d=1; per-ib ls: 5,3,7,10,1,0,0,0 */
        memset(blk, 0, 136);
        memcpy(blk, &(uint16_t){ f16bits(1.0f) }, 2);
        blk[4] = 0x35;        /* scales_l[0]: ib0 low=5, ib1 high=3 */
        blk[5] = 0xA7;        /* scales_l[1]: ib2 low=7, ib3 high=10 */
        blk[6] = 0x01;        /* scales_l[2]: ib4 low=1, ib5 high=0 */
        int i;
        for (i = 0; i < 128; i++) blk[8 + i] = (uint8_t)(i & 0xF);
        bpush(z, blk, 136);
        break;
    }
    default: {
        size_t nz = ti->bsz;
        uint8_t *zr = calloc(1, nz);
        bpush(z, zr, nz);
        free(zr);
        break;
    }
    }
    return ti->offset;
}

static uint8_t *build(tinfo_t *tis, size_t nt, size_t *out_len, int bad_version,
                      int bad_magic, int n5, int truncate)
{
    blob_t h = {0};
    bpush(&h, "GGUF", 4);
    if (bad_magic) h.b[0] = 'X';
    b32(&h, bad_version ? 4 : 3);
    b64(&h, n5 ? 1 : (uint64_t)nt);
    b64(&h, 0);                       /* no metadata KVs */
    size_t i;
    for (i = 0; i < nt; i++) {
        tinfo_t *ti = &tis[nt - 1 - i];   /* GGUF stores tensor infos in
                                             reverse order */
        bstr(&h, ti->name);
        b32(&h, n5 && i == 0 ? 5 : ti->n_dims);
        int d, nd = n5 && i == 0 ? 5 : (int)ti->n_dims;
        for (d = 0; d < nd; d++) b64(&h, n5 && i == 0 ? 1 : ti->dim[d]);
        b32(&h, ti->type);
        b64(&h, ti->offset);
    }
    while (h.n % 32 != 0) { uint8_t zz = 0; bpush(&h, &zz, 1); }

    blob_t d = {0};
    for (i = 0; i < nt; i++) put_data(&d, &tis[i]);

    size_t total = h.n + d.n;
    uint8_t *out = malloc(truncate ? total - 1 : total);
    memcpy(out, h.b, h.n);
    memcpy(out + h.n, d.b, truncate ? d.n - 1 : d.n);

    /* rewrite tensor offsets in the header */
    uint8_t *p = out + 4 + 4 + 8 + 8;
    for (i = 0; i < (n5 ? 1 : nt); i++) {
        tinfo_t *ti = &tis[n5 ? 0 : nt - 1 - i];
        uint64_t nl = *(uint64_t *)p; p += 8 + nl;
        int nd = n5 && i == 0 ? 5 : (int)ti->n_dims;
        p += 4 + 8 * nd + 4;
        *(uint64_t *)p = ti->offset;
        p += 8;
    }
    *out_len = truncate ? total - 1 : total;
    free(h.b);
    free(d.b);
    return out;
}

/* ---- independent references (derived from the llama.cpp block layouts) ---- */
static void ref_q4k(const nn_gguf_tensor_t *ti, float *out)
{
    const uint8_t *dptr = ti->data;
    int i;
    for (i = 0; i < 256; i++) {
        int c = i / 64;                 /* 4 chunks of 64 */
        int pos = i % 64;
        int l = pos % 32;
        int sc_i = 2 * c + (pos >= 32 ? 1 : 0);
        int scv;
        if (sc_i < 4) scv = dptr[4 + sc_i] & 63;
        else scv = (dptr[8 + sc_i] & 0xF);   /* scales[sc_i+4] = data[sc_i+8] */
        int nib = pos >= 32 ? (dptr[16 + c * 32 + l] >> 4)
                            : (dptr[16 + c * 32 + l] & 0xF);
        out[i] = (float)(1.0 * scv * nib);
    }
}

static void ref_q5k(const nn_gguf_tensor_t *ti, float *out)
{
    const uint8_t *dptr = ti->data;
    int i;
    for (i = 0; i < 256; i++) {
        int c = i / 64, pos = i % 64, l = pos % 32;
        int sc_i = 2 * c + (pos >= 32 ? 1 : 0);
        int scv = sc_i < 4 ? (dptr[4 + sc_i] & 63) : (dptr[8 + sc_i] & 0xF);
        int nib = pos >= 32 ? (dptr[48 + c * 32 + l] >> 4)
                            : (dptr[48 + c * 32 + l] & 0xF);
        out[i] = (float)scv * nib;
    }
}

static void ref_q6k(const nn_gguf_tensor_t *ti, float *out)
{
    const uint8_t *dptr = ti->data;   /* ql@0, qh@128, scales@192, d@208 */
    int c, l;
    for (c = 0; c < 2; c++) {
        int sc_base = c * 8;
        for (l = 0; l < 32; l++) {
            int ql = dptr[c * 64 + l];
            int q1 = (ql & 0xF) - 32;
            int q2 = (dptr[c * 64 + 32 + l] & 0xF) - 32;
            int q3 = (ql >> 4) - 32;
            int q4 = (dptr[c * 64 + 32 + l] >> 4) - 32;
            /* scales all 1, d=1.0 */
            out[c * 128 + l]        = 1.0f * dptr[192 + sc_base + 0] * q1;
            out[c * 128 + 32 + l]   = 1.0f * dptr[192 + sc_base + 2] * q2;
            out[c * 128 + 64 + l]   = 1.0f * dptr[192 + sc_base + 4] * q3;
            out[c * 128 + 96 + l]   = 1.0f * dptr[192 + sc_base + 6] * q4;
        }
    }
}

static void ref_q2k(const nn_gguf_tensor_t *ti, float *out)
{
    const uint8_t *dptr = ti->data;   /* d@0, dmin@2, scales@4, qs@20 */
    int c, j, l;
    for (c = 0; c < 2; c++) {
        for (j = 0; j < 4; j++) {
            int shift = j * 2;
            int is = c * 8 + j * 2;
            int dl1 = dptr[4 + is] & 0xF;        /* d=1, min=0 */
            int dl2 = dptr[4 + is + 1] & 0xF;
            for (l = 0; l < 16; l++) {
                int base = c * 128 + j * 32;
                out[base + l] = (float)(dl1 * ((dptr[20 + c * 32 + l] >> shift) & 3));
                out[base + 16 + l] = (float)(dl2 * ((dptr[20 + c * 32 + 16 + l] >> shift) & 3));
            }
        }
    }
}

static void ref_q3k(const nn_gguf_tensor_t *ti, float *out)
{
    const uint8_t *dptr = ti->data;   /* d@0, mind@2, hm@4, qs@36, sc_raw@100 */
    int c, j, l;
    for (c = 0; c < 2; c++) {
        for (j = 0; j < 4; j++) {
            int shift = j * 2;
            int is = c * 8 + j * 2;
            /* packed raw[8..11]=0xFF -> all 16 expanded scales are 48 */
            float dl = 1.0f * (48 - 32);         /* d=1 */
            for (l = 0; l < 16; l++) {
                int base = c * 128 + j * 32;
                /* hm=0xFF keeps the -4 correction off */
                out[base + l] = dl * (float)((dptr[36 + c * 32 + l] >> shift) & 3);
                out[base + 16 + l] = dl * (float)((dptr[36 + c * 32 + 16 + l] >> shift) & 3);
            }
            (void)is;
        }
    }
}

int main(void)
{
    /* ---- malformed headers ---- */
    {
        uint8_t bad[64]; memset(bad, 0, sizeof bad);
        memcpy(bad, "GGUF", 4);
        uint32_t v = 3;
        memcpy(bad + 4, &v, 4);
        uint64_t z = 0;
        memcpy(bad + 8, &z, 8);
        memcpy(bad + 16, &z, 8);
        nn_gguf_t g;
        bad[0] = 'X';
        chk("bad magic refused", nn_gguf_open(&g, bad, sizeof bad) == -1);
        bad[0] = 'G';
        memcpy(bad + 4, &(uint32_t){4}, 4);
        chk("bad version refused", nn_gguf_open(&g, bad, sizeof bad) == -1);
        memcpy(bad + 4, &(uint32_t){3}, 4);
        chk("empty (0 tensors) accepted", nn_gguf_open(&g, bad, 24) == 0);
        chk("too short refused", nn_gguf_open(&g, bad, 10) == -1);
        nn_gguf_close(&g);
    }

    tinfo_t tis[17];
    memset(tis, 0, sizeof tis);
    tis[0] = (tinfo_t){"w.f32", NN_GGML_F32, 2, {3, 2, 0, 0}, 0, 0};
    tis[1] = (tinfo_t){"w.f16", NN_GGML_F16, 1, {4, 0, 0, 0}, 0, 0};
    tis[2] = (tinfo_t){"w.q8_0", NN_GGML_Q8_0, 1, {32, 0, 0, 0}, 0, 0};
    tis[3] = (tinfo_t){"w.q4_0", NN_GGML_Q4_0, 1, {64, 0, 0, 0}, 0, 0};
    tis[4] = (tinfo_t){"w.q5_0", NN_GGML_Q5_0, 1, {32, 0, 0, 0}, 0, 0};
    tis[5] = (tinfo_t){"w.q2_k", NN_GGML_Q2_K, 2, {256, 1, 0, 0}, 0, 0};
    tis[6] = (tinfo_t){"w.q3_k", NN_GGML_Q3_K, 2, {256, 1, 0, 0}, 0, 0};
    tis[7] = (tinfo_t){"w.q4_k", NN_GGML_Q4_K, 2, {256, 1, 0, 0}, 0, 0};
    tis[8] = (tinfo_t){"w.q5_k", NN_GGML_Q5_K, 2, {256, 1, 0, 0}, 0, 0};
    tis[9] = (tinfo_t){"w.q6_k", NN_GGML_Q6_K, 2, {256, 1, 0, 0}, 0, 0};
    tis[10] = (tinfo_t){"w.q8_k", NN_GGML_Q8_K, 2, {256, 1, 0, 0}, 0, 0};
    tis[11] = (tinfo_t){"w.iq2_xxs", NN_GGML_IQ2_XXS, 2, {256, 1, 0, 0}, 0, 0};
    tis[12] = (tinfo_t){"w.iq2_xs",  NN_GGML_IQ2_XS,  2, {256, 1, 0, 0}, 0, 0};
    tis[13] = (tinfo_t){"w.iq3_xxs", NN_GGML_IQ3_XXS, 2, {256, 1, 0, 0}, 0, 0};
    tis[14] = (tinfo_t){"w.iq1_s",   NN_GGML_IQ1_S,   2, {256, 1, 0, 0}, 0, 0};
    tis[15] = (tinfo_t){"w.iq4_nl",  NN_GGML_IQ4_NL,  1, {32, 0, 0, 0}, 0, 0};
    tis[16] = (tinfo_t){"w.iq4_xs",  NN_GGML_IQ4_XS,  2, {256, 1, 0, 0}, 0, 0};
    for (size_t i = 0; i < 17; i++)
        tis[i].bsz = gsize(tis[i].type,
                           (size_t)tis[i].dim[0] *
                           (tis[i].dim[1] ? tis[i].dim[1] : 1));

    size_t len = 0;
    uint8_t *buf = build(tis, 17, &len, 0, 0, 0, 0);
    chk("synthetic GGUF built (bytes>0)", buf != NULL && len > 0);

    nn_gguf_t g = {0};
    int opened = nn_gguf_open(&g, buf, len) == 0;
    chk("open ok", opened);
    if (opened) {
        chk("n_tensors == 17", g.n_tensors == 17);
        chk("version == 3", g.version == 3);
        chk("data_offset >= header", g.data_offset > 0 && g.data_offset <= len);
        uint64_t i;

        nn_gguf_tensor_t *t = nn_gguf_find(&g, "w.f32");
        chk("find w.f32", t != NULL);
        chk("w.f32 n_dims==2 and dim[0]==3 dim[1]==2",
            t && t->n_dims == 2 && t->dim[0] == 3 && t->dim[1] == 2);
        t = nn_gguf_find(&g, "w.q8_k");
        chk("find w.q8_k", t != NULL);
        chk("w.q8_k type==19", t && t->type == NN_GGML_Q8_K);
        chk("unknown name -> NULL", nn_gguf_find(&g, "nope") == NULL);

        size_t n = 0;
        for (nn_gguf_tensor_t *p = g.tensors; p; p = p->next) n++;
        chk("linked tensor list has 17", n == 17);

        float out[256], ref[256];
        int exact, rc;

        t = nn_gguf_find(&g, "w.f32");
        rc = nn_gguf_dequant_tensor(t, out, 6);
        exact = 1;
        for (i = 0; i < 6; i++) if (out[i] != (float)i) exact = 0;
        chk("F32 dequant exact", rc == 0 && exact);

        t = nn_gguf_find(&g, "w.f16");
        float ef[4] = {1.5f, -2.0f, 0.25f, 3.25f};
        rc = nn_gguf_dequant_tensor(t, out, 4);
        exact = 1;
        for (i = 0; i < 4; i++) if (out[i] != ef[i]) exact = 0;
        chk("F16 dequant exact", rc == 0 && exact);

        t = nn_gguf_find(&g, "w.q8_0");
        rc = nn_gguf_dequant_tensor(t, out, 32);
        exact = 1;
        for (i = 0; i < 32; i++)
            if (out[i] != (float)((int)i - 16) * 1.5f) exact = 0;
        chk("Q8_0 dequant exact (d*int8)", rc == 0 && exact);

        t = nn_gguf_find(&g, "w.q4_0");
        rc = nn_gguf_dequant_tensor(t, out, 64);
        exact = 1;
        for (i = 0; i < 64; i++) {
            int v = (int)(i % 16);
            if (out[i] != (float)(v - 8) * 2.0f) exact = 0;
        }
        chk("Q4_0 dequant exact (2 blocks)", rc == 0 && exact);

        t = nn_gguf_find(&g, "w.q5_0");
        rc = nn_gguf_dequant_tensor(t, out, 32);
        exact = 1;
        for (i = 0; i < 32; i++) {
            int v = (i & 0xF) | (((i >> 4) & 1) << 4);
            if (out[i] != (float)(v - 16)) exact = 0;
        }
        chk("Q5_0 dequant exact (hi bits)", rc == 0 && exact);

        /* --- K-quants, llama layouts, exact vs independent reference --- */
        t = nn_gguf_find(&g, "w.q8_k");
        rc = nn_gguf_dequant_tensor(t, out, 256);
        exact = 1;
        for (i = 0; i < 256; i++)
            if (out[i] != (float)((int)(i % 128) - 64) * 0.5f) exact = 0;
        chk("Q8_K dequant exact (half d, 290B block)", rc == 0 && exact);

        t = nn_gguf_find(&g, "w.q2_k");
        rc = nn_gguf_dequant_tensor(t, out, 256);
        ref_q2k(t, ref);
        exact = 1;
        for (i = 0; i < 256; i++) if (out[i] != ref[i]) exact = 0;
        chk("Q2_K dequant exact vs llama reference", rc == 0 && exact);

        t = nn_gguf_find(&g, "w.q3_k");
        rc = nn_gguf_dequant_tensor(t, out, 256);
        ref_q3k(t, ref);
        exact = 1;
        for (i = 0; i < 256; i++) if (out[i] != ref[i]) exact = 0;
        chk("Q3_K dequant exact vs llama reference", rc == 0 && exact);

        t = nn_gguf_find(&g, "w.q4_k");
        rc = nn_gguf_dequant_tensor(t, out, 256);
        ref_q4k(t, ref);
        exact = 1;
        for (i = 0; i < 256; i++) if (out[i] != ref[i]) exact = 0;
        chk("Q4_K dequant exact vs llama reference", rc == 0 && exact);
        if (!exact) {
            for (i = 0; i < 256; i++) {
                if (out[i] != ref[i]) {
                    fprintf(stderr, "Q4K first mismatch i=%llu out=%.3f ref=%.3f\n",
                            (unsigned long long)i, out[i], ref[i]);
                    for (uint64_t w = i - 4; w < i + 8; w++)
                        fprintf(stderr, "  w=%llu out=%.3f ref=%.3f qbyte=%u\n",
                                (unsigned long long)w, out[w], ref[w],
                                t->data[16 + (w / 64) * 32 + (w % 32)]);
                    break;
                }
            }
        }

        t = nn_gguf_find(&g, "w.q5_k");
        rc = nn_gguf_dequant_tensor(t, out, 256);
        ref_q5k(t, ref);
        exact = 1;
        for (i = 0; i < 256; i++) if (out[i] != ref[i]) exact = 0;
        chk("Q5_K dequant exact vs llama reference", rc == 0 && exact);

        t = nn_gguf_find(&g, "w.q6_k");
        rc = nn_gguf_dequant_tensor(t, out, 256);
        ref_q6k(t, ref);
        exact = 1;
        for (i = 0; i < 256; i++) if (out[i] != ref[i]) exact = 0;
        chk("Q6_K dequant exact vs llama reference", rc == 0 && exact);

        /* ---- IQ quants -------------------------------------------------- */
        /* IQ2_XXS controlled: d=1, aux32[1]=0x90000000 -> db=2.375, grid[0]
         * (all bytes 8), signs 0 -> every weight exactly 19.0                */
        /* IQ2_XXS: replay the llama algorithm against the shared tables and
         * the same block bytes (catches offsets/window overlap, scale and
         * sign decode; the tables themselves are verbatim llama data). */
        t = nn_gguf_find(&g, "w.iq2_xxs");
        rc = nn_gguf_dequant_tensor(t, out, 256);
        exact = 1;
        {
            const uint8_t *d8 = t->data;
            const float d = 1.0f;               /* f16 1.0 */
            uint32_t a32[2];
            uint32_t ib32, l, j;
            float *rp = ref;
            for (ib32 = 0; ib32 < 8; ib32++) {
                a32[0] = (uint32_t)d8[2+4*ib32+0] | ((uint32_t)d8[2+4*ib32+1] << 8) |
                         ((uint32_t)d8[2+4*ib32+2] << 16) | ((uint32_t)d8[2+4*ib32+3] << 24);
                a32[1] = (uint32_t)d8[2+4*ib32+4] | ((uint32_t)d8[2+4*ib32+5] << 8) |
                         ((uint32_t)d8[2+4*ib32+6] << 16) | ((uint32_t)d8[2+4*ib32+7] << 24);
                const float db = d * (0.5f + (a32[1] >> 28)) * 0.25f;
                for (l = 0; l < 4; l++) {
                    const uint8_t *g2 = (const uint8_t *)(nn_iq2xxs_grid + ((const uint8_t *)a32)[l]);
                    const uint8_t sg = nn_ksigns_iq2xs[(a32[1] >> 7*l) & 127];
                    for (j = 0; j < 8; j++)
                        *rp++ = db * (float)g2[j] *
                                (sg & nn_kmask_iq2xs[j] ? -1.0f : 1.0f);
                }
            }
            for (i = 0; i < 256; i++) if (out[i] != ref[i]) exact = 0;
        }
        chk("IQ2_XXS dequant exact (replay reference)", rc == 0 && exact);

        /* IQ2_XS controlled: d=2, scales[0]=0x01 -> db0=0.75 (l 0,1),
         * db1=0.25 (l 2,3); grid0 all-8 -> 6.0 then 2.0 halves               */
        t = nn_gguf_find(&g, "w.iq2_xs");
        rc = nn_gguf_dequant_tensor(t, out, 256);
        exact = 1;
        for (i = 0; i < 256; i++) {
            int ib32 = (int)(i / 32);
            /* ib32=0: scales[0]=0x01 -> db0=0.75 (l0,1) db1=0.25 (l2,3);
             * ib32>0: scales=0 -> both db=0.25 -> 2.0 */
            float want = (ib32 == 0 && (i % 32) < 16) ? 6.0f : 2.0f;
            if (out[i] != want) exact = 0;
        }
        chk("IQ2_XS dequant exact (dual-scale block)", rc == 0 && exact);

        /* IQ3_XXS zero block -> exact 0                                      */
        t = nn_gguf_find(&g, "w.iq3_xxs");
        rc = nn_gguf_dequant_tensor(t, out, 256);
        exact = 1;
        for (i = 0; i < 256; i++) if (out[i] != 0.0f || !isfinite(out[i])) exact = 0;
        chk("IQ3_XXS zero-block -> exact 0", rc == 0 && exact);

        /* IQ1_S zero block -> exact 0 (d=0 kills dl despite +-0.125 delta)  */
        t = nn_gguf_find(&g, "w.iq1_s");
        rc = nn_gguf_dequant_tensor(t, out, 256);
        exact = 1;
        for (i = 0; i < 256; i++) if (out[i] != 0.0f || !isfinite(out[i])) exact = 0;
        chk("IQ1_S zero-block -> exact 0", rc == 0 && exact);

        /* IQ4_NL exact codebook: d=1, qs[j]=j -> kvalues[qs]                */
        t = nn_gguf_find(&g, "w.iq4_nl");
        rc = nn_gguf_dequant_tensor(t, out, 32);
        exact = 1;
        for (i = 0; i < 32; i++) {
            int qs = (int)i < 16 ? (int)i & 0xF : 0;
            float want = (i < 16) ? nn_kvalues_iq4nl[i & 0xF]
                                  : nn_kvalues_iq4nl[0];
            if (out[i] != want) exact = 0;
            (void)qs;
        }
        chk("IQ4_NL dequant exact (codebook)", rc == 0 && exact);

        /* IQ4_XS controlled: ib0 ls=5 -> dl=-27; ib3 ls=10 -> dl=-22; qs
         * nibbles i&0xF -> out = dl*kvalues[nib]                            */
        t = nn_gguf_find(&g, "w.iq4_xs");
        rc = nn_gguf_dequant_tensor(t, out, 256);
        exact = 1;
        for (i = 0; i < 256; i++) {
            int ib = (int)(i / 32), j = (int)(i % 32);
            static const int ls_tab[8] = {5, 3, 7, 10, 1, 0, 0, 0};
            int dl = ls_tab[ib] - 32;
            int nib = j < 16 ? j : 0;   /* qs[j]>>4 = 0 for all j<16 */
            float want = (float)dl * nn_kvalues_iq4nl[nib];
            if (out[i] != want) exact = 0;
        }
        chk("IQ4_XS dequant exact (scale-l nibble decode)", rc == 0 && exact);

        /* off-by-one table guards: dequant nelem mismatch refused           */
        t = nn_gguf_find(&g, "w.iq2_xxs");
        chk("IQ n%256!=0 refused", nn_gguf_dequant_tensor(t, ref, 255) == -1);
        t = nn_gguf_find(&g, "w.iq4_nl");
        chk("IQ4_NL n%32!=0 refused", nn_gguf_dequant_tensor(t, ref, 31) == -1);

        nn_gguf_close(&g);
    }
    /* ---- truncated file: the tensor whose data got cut is rejected ---- */
    {
        size_t tlen = 0;
        uint8_t *tb = build(tis, 17, &tlen, 0, 0, 0, 1);
        nn_gguf_t gt = {0};
        chk("truncated open ok", nn_gguf_open(&gt, tb, tlen) == 0);
        if (nn_gguf_open(&gt, tb, tlen) == 0) {
            nn_gguf_tensor_t *t = nn_gguf_find(&gt, "w.iq4_xs");  /* last data */
            float o[256];
            int rc = t && t->data ? nn_gguf_dequant_tensor(t, o, 256) : -1;
            chk("truncated cut tensor refused", rc == -1);
            nn_gguf_close(&gt);
        }
        free(tb);
    }

    /* ---- 5 dims refused ---- */
    {
        size_t l5 = 0;
        uint8_t *b5 = build(tis, 17, &l5, 0, 0, 1, 0);
        nn_gguf_t g5;
        chk("5-dim tensor refused (n_dims>4)", nn_gguf_open(&g5, b5, l5) == -1);
        free(b5);
    }

    free(buf);
    printf("test_gguf: %d checks, %d FAILED\n", checks, fails);
    return fails ? 1 : 0;
}
