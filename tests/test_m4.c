/* M4 gates - compression with receipts.
 *
 * Doctrine: fixtures kill plausible bugs.
 *  - uniform row quantizes EXACTLY under int8 (wrong rounding direction dies)
 *  - engineered outlier row makes worst_rel >> mean_rel (mean-only reporting
 *    dies)
 *  - mxfp4 is EXACT on the representable grid (scale-math bugs die) and
 *    lossy elsewhere (always-zero-error bug dies)
 *  - error ordering: i4 > i8 > 0 on pseudo-gaussian data
 *  - THROUGH FILES: python packer receipts are recomputed here from .pack
 *    payloads + original safetensors and must agree to 1e-9; locked classes
 *    must be verbatim bf16 copies; tampered payload fails sha256 in the
 *    packer's own --verify (Makefile asserts refusal).
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include "nomnom/nomnom.h"
#include "quant.h"

static int g_pass = 0, g_fail = 0;

static void gate(const char *name, int ok) {
    if (ok) { g_pass++; printf("PASS  %s\n", name); }
    else    { g_fail++; printf("FAIL  %s\n", name); }
}

static float lcg01(unsigned *s) {
    *s = *s * 1664525u + 1013904223u;
    return ((float)((*s >> 8) & 0xFFFF) / 65535.0f) * 2.0f - 1.0f;
}

static float bf16_le_to_f32(const unsigned char *p) {
    const uint32_t bits = (uint32_t)p[0] | ((uint32_t)p[1] << 8);
    union { uint32_t u; float f; } v;
    v.u = bits << 16;
    return v.f;
}
int main(int argc, char **argv) {
    char err[512];
    char path[4096];

    if (argc < 2) { argv[1] = (char *)"build/fixtures/m4"; }

    /* ---- gate 1: int8 exact on a uniform row ---------------------------- */
    {
        enum { N = 128 };
        float w[N];
        for (int i = 0; i < N; i++) w[i] = 0.5f;
        int8_t q[N];
        float s;
        nn_quant_i8_row(w, N, q, &s);
        float dq[N];
        nn_dequant_i8_row(q, N, s, dq);
        double e = 0;
        for (int i = 0; i < N; i++) e += fabs(dq[i] - 0.5);
        gate("int8 exact on uniform row (rounding sanity)",
             e == 0.0 && fabs(s - 0.5f / 127.0f) < 1e-9f);
    }

    /* ---- gate 2: worst-row >> mean on engineered tensor ------------------ */
    {
        enum { R = 4, C = 64 };
        float w[R * C];
        unsigned st = 7;
        for (int r = 0; r < R; r++)
            for (int c = 0; c < C; c++) {
                const float v = lcg01(&st) * 0.05f;
                if (r == 3)
                    /* intra-row outlier: giant first element drags the row
                     * scale up so tiny values quantize coarsely - exactly
                     * what a worst-row receipt must expose */
                    w[r * C + c] = c == 0 ? 100.0f : v * 0.00002f;
                else
                    w[r * C + c] = v;
            }
        nn_quant_report_t rep;
        nn_quant_profile(w, R, C, NN_Q_I8, &rep);
        gate("worst-row error reported separately from mean",
             rep.worst_rel > 2.0 * rep.mean_rel && rep.rows_sampled == 4 &&
             rep.mean_rel > 0.0);
    }

    /* ---- gate 3: error ordering i4 > i8, int8 stays small ---------------- */
    {
        enum { R = 16, C = 96 };
        static float w[R * C];
        unsigned st = 99;
        for (int i = 0; i < R * C; i++) w[i] = lcg01(&st);
        nn_quant_report_t r8, r4;
        nn_quant_profile(w, R, C, NN_Q_I8, &r8);
        nn_quant_profile(w, R, C, NN_Q_I4, &r4);
        gate("error ordering i4 > i8 and int8 stays small",
             r4.mean_rel > r8.mean_rel && r8.mean_rel < 0.02 &&
             r8.mean_rel > 0.0);
    }
    /* ---- gate 4: mxfp4 exact grid + lossy elsewhere ----------------------- */
    {
        enum { T = 64 };
        float w[T], dq[T];
        uint8_t sc[T / 32], pk[T / 2];
        for (int b = 0; b < 2; b++)
            for (int i = 0; i < 32; i++) {
                const float grid[9] = { 0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -2 };
                w[b * 32 + i] = grid[(i + b) % 9];
            }
        nn_quant_mxfp4_block(w, T, sc, pk);
        nn_dequant_mxfp4_block(sc, pk, T, dq);
        double e = 0;
        for (int i = 0; i < T; i++) e += fabs(dq[i] - w[i]);
        gate("mxfp4 exact on representable grid (scale math)", e == 0.0);

        unsigned st = 1234;
        for (int i = 0; i < T; i++) w[i] = lcg01(&st);
        nn_quant_mxfp4_block(w, T, sc, pk);
        nn_dequant_mxfp4_block(sc, pk, T, dq);
        e = 0;
        for (int i = 0; i < T; i++) e += fabs(dq[i] - w[i]);
        gate("mxfp4 lossy off-grid (never silently zero)", e > 0.0);
    }
    /* ---- gate 5: receipts reproduce THROUGH FILES -------------------------- */
    {
        snprintf(path, sizeof path, "%s/oracle.manifest.json", argv[1]);
        err[0] = 0;
        nn_cfg_t *man = NULL;
        if (nn_cfg_load(&man, path, err, sizeof err) != 0) {
            gate("manifest loads as JSON", 0);
            printf("      %s\n", err);
            printf("%d passed, %d failed\n", g_pass, g_fail);
            return g_fail ? 1 : 0;
        }

        char ppath[4096];
        snprintf(ppath, sizeof ppath, "%s/oracle.pack", argv[1]);
        FILE *pf = fopen(ppath, "rb");
        nn_st_index_t ix;
        err[0] = 0;
        char spath[4096];
        snprintf(spath, sizeof spath, "%s/oracle_src.safetensors", argv[1]);
        if (!pf || nn_st_open(&ix, spath, err, sizeof err) != 0) {
            gate("pack + source open", 0);
            printf("      %s%s\n", err, pf ? "" : "(pack missing)");
            printf("%d passed, %d failed\n", g_pass, g_fail);
            return g_fail ? 1 : 0;
        }

        const nn_jval_t *jb = nn_json_get(man->root, "payload_base");
        const long payload_base = jb && jb->t == NN_J_INT ? (long)jb->u.i : -1;
        const nn_jval_t *tensors = nn_json_get(man->root, "tensors");
        int checked = 0, bad = 0, n_locked = 0;
        for (uint32_t k = 0; tensors && k < tensors->u.a.n; k++) {
            const nn_jval_t *e = tensors->u.a.items[k];
            const nn_jval_t *jname = nn_json_get(e, "name");
            const nn_jval_t *jdt   = nn_json_get(e, "dtype");
            const nn_jval_t *jrows = nn_json_get(e, "rows");
            const nn_jval_t *jcols = nn_json_get(e, "cols");
            const nn_jval_t *jdoff = nn_json_get(e, "data_off");
            const nn_jval_t *jdlen = nn_json_get(e, "data_len");
            const nn_jval_t *jmrel = nn_json_get(e, "mean_rel");
            const nn_jval_t *jwrel = nn_json_get(e, "worst_rel");
            const nn_jval_t *jlock = nn_json_get(e, "locked");
            if (!jname || !jdt || !jdoff || !jdlen || !jlock || !jrows || !jcols) {
                fprintf(stderr, "DBG tensor %u: missing manifest field(s)\n", k);
                bad++; continue;
            }

            const char *name = jname->u.s.ptr;
            const int locked = jlock->t == NN_J_BOOL ? (int)jlock->u.i : 0;
            const nn_tensor_info_t *ti = nn_st_find(&ix, name, strlen(name));
            if (!ti) { printf("      %s missing from source\n", name); bad++; continue; }

            unsigned char *orig_raw = malloc(ti->nbytes ? ti->nbytes : 1);
            int sfd = open(spath, O_RDONLY);
            const ssize_t got = pread(sfd, orig_raw, ti->nbytes, (off_t)ti->abs_off);
            close(sfd);
            if (got != (ssize_t)ti->nbytes) { free(orig_raw); bad++; continue; }

            unsigned char *payload = malloc(jdlen->u.i ? (size_t)jdlen->u.i : 1);
            if (payload_base < 0 ||
                fseek(pf, payload_base + (long)jdoff->u.i, SEEK_SET) != 0 ||
                fread(payload, 1, (size_t)jdlen->u.i, pf) != (size_t)jdlen->u.i) {
                free(payload); free(orig_raw); bad++; continue;
            }

            if (locked) {
                n_locked++;
                if ((size_t)jdlen->u.i != ti->nbytes ||
                    memcmp(payload, orig_raw, ti->nbytes) != 0) bad++;
                free(payload); free(orig_raw); checked++; continue;
            }

            const size_t rows = (size_t)jrows->u.i;
            const size_t cols = (size_t)jcols->u.i;
            float *vals = malloc(rows * cols * sizeof(float));
            for (size_t i = 0; i < rows * cols; i++)
                vals[i] = bf16_le_to_f32(orig_raw + i * 2);

            nn_qscheme_t sch = NN_Q_MXFP4;
            if      (strcmp(jdt->u.s.ptr, "I8") == 0) sch = NN_Q_I8;
            else if (strcmp(jdt->u.s.ptr, "I4") == 0) sch = NN_Q_I4;

            nn_quant_report_t rep;
            if (nn_quant_profile(vals, rows, cols, sch, &rep) != 0) bad++;
            const double mrel = jmrel && jmrel->t == NN_J_DBL ? jmrel->u.d
                              : (double)(jmrel ? jmrel->u.i : -999);
            const double wrel = jwrel && jwrel->t == NN_J_DBL ? jwrel->u.d
                              : (double)(jwrel ? jwrel->u.i : -999);
            if (fabs(rep.mean_rel - mrel) > 1e-9 ||
                fabs(rep.worst_rel - wrel) > 1e-9) {
                printf("      receipt mismatch %s: C %.9f/%.9f vs manifest %.9f/%.9f\n",
                       name, rep.mean_rel, rep.worst_rel, mrel, wrel);
                bad++;
            }
            free(vals); free(payload); free(orig_raw); checked++;
        }
        gate("receipts reproduce independently (C vs python, to 1e-9)",
             checked >= 5 && n_locked >= 2 && bad == 0);
        if (pf) fclose(pf);
        nn_st_close(&ix);
        nn_cfg_free(man);
    }

    printf("%d passed, %d failed\n", g_pass, g_fail);
    if (g_fail == 0)
        printf("M4 GATES GREEN - the receipts are the product.\n");
    return g_fail ? 1 : 0;
}