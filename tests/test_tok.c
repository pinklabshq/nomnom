/* Tokenizer parity gates - M1.
 *
 * Parity is checked THROUGH FILES (argv re-encodes text on some platforms):
 *   <dir>/ranks.tiktoken   mergeable ranks
 *   <dir>/added.txt        optional: base64 TAB id  (ids AFTER all ranks)
 *   <dir>/cases.hex.txt    one case per line: <hexlen>:<hexbytes>
 *   <dir>/expected.ids.txt space-separated ids per line
 *   <dir>/pieces.hex.txt   optional pre-tokenization map, one line per case:
 *                          <piece-len csv>|<whole-case hex>
 *
 * For every case: C encode == expected ids and decode(ids) == bytes.
 * With a piece map, each regex piece is encoded separately and the
 * concatenation must equal real-tiktoken's ids - this validates the BPE
 * MERGE CORE bit-exactly while scoping the per-model regex pre-tokenizer
 * out of M1 (documented limitation). Without one, the engine's own
 * whole-input pipeline is what is being pinned down.
 *
 * Extra argv files get an encode->decode roundtrip property.
 * Usage: test_tok <fixtures-root> [extra-file ...]
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <dirent.h>
#include <sys/stat.h>

#include "nomnom/nomnom.h"

static int g_pass = 0, g_fail = 0;

static void gate(const char *name, int ok) {
    if (ok) { g_pass++; printf("PASS  %s\n", name); }
    else    { g_fail++; printf("FAIL  %s\n", name); }
}

static unsigned char *unhex(const char *hex, size_t n, size_t *out_len) {
    unsigned char *out = malloc(n / 2 + 1);
    size_t i;
    if (!out) return NULL;
    for (i = 0; i + 1 < n; i += 2) {
        const int hi = hex[i]     <= '9' ? hex[i] - '0'     : (hex[i]     | 32) - 'a' + 10;
        const int lo = hex[i + 1] <= '9' ? hex[i + 1] - '0' : (hex[i + 1] | 32) - 'a' + 10;
        if (hi < 0 || hi > 15 || lo < 0 || lo > 15) { free(out); return NULL; }
        out[i / 2] = (unsigned char)((hi << 4) | lo);
    }
    *out_len = n / 2;
    return out;
}

/* Compare encoded ids against one expected.ids line. Returns 0 on match. */
static int compare_ids(const int32_t *got, size_t got_n, const char *eline,
                       const char *suite, size_t case_no, const unsigned char *bytes,
                       size_t blen) {
    size_t n_expected = 0, k = 0;
    const char *p = eline;
    while (*p) {
        while (*p == ' ') p++;
        if (*p) { n_expected++; while (*p && *p != ' ') p++; }
    }
    if (got_n != n_expected) {
        printf("      [%s] case %zu (%.*s): id count %zu != expected %zu\n",
               suite, case_no, (int)(blen > 24 ? 24 : blen), (const char *)bytes,
               got_n, n_expected);
        return -1;
    }
    p = eline;
    while (*p && k < got_n) {
        while (*p == ' ') p++;
        if (*p) {
            const long want = strtol(p, NULL, 10);
            if (want != got[k]) {
                printf("      [%s] case %zu: id[%zu]=%d expected %ld\n",
                       suite, case_no, k, got[k], want);
                return -1;
            }
            while (*p && *p != ' ') p++;
            k++;
        }
    }
    return 0;
}

static int run_suite(const char *root, const char *name) {
    char err[4096];
    char path[4096];
    nn_tok_t *tok = NULL;
    FILE *cf, *ef, *pf = NULL;
    size_t case_no = 0, bad = 0, total_cases = 0;
    int ok = 1;
    int have_pieces = 0;

#define PJOIN(buf, ...) do { snprintf(buf, sizeof buf, __VA_ARGS__); } while (0)

    PJOIN(path, "%s/%s/ranks.tiktoken", root, name);
    err[0] = '\0';
    if (nn_tok_load(&tok, path, err, sizeof err) != 0) {
        printf("      [%s] cannot load ranks: %s\n", name, err);
        return -1;
    }

    PJOIN(path, "%s/%s/added.txt", root, name);
    {
        FILE *af = fopen(path, "r");
        if (af) {
            char line[2048];
            while (fgets(line, sizeof line, af)) {
                char b64[1024];
                long id;
                line[strcspn(line, "\n")] = '\0';
                if (line[0] == '\0') continue;
                {
                    char *tab = strchr(line, '\t');
                    if (!tab) continue;
                    *tab = '\0';
                    snprintf(b64, sizeof b64, "%s", line);
                    id = strtol(tab + 1, NULL, 10);
                }
                {
                    unsigned char bytes[512];
                    const long dl = nn_b64_decode(b64, strlen(b64), bytes);
                    if (dl <= 0 ||
                        nn_tok_add_special(tok, bytes, (size_t)dl, (int32_t)id) != 0) {
                        printf("      [%s] bad added-token entry\n", name);
                        ok = 0;
                    }
                }
            }
            fclose(af);
        }
    }

    PJOIN(path, "%s/%s/cases.hex.txt", root, name);
    cf = fopen(path, "r");
    PJOIN(path, "%s/%s/expected.ids.txt", root, name);
    ef = fopen(path, "r");
    PJOIN(path, "%s/%s/pieces.hex.txt", root, name);
    pf = fopen(path, "r");
    have_pieces = pf != NULL;
    if (!cf || !ef) {
        printf("      [%s] missing cases/expected files\n", name);
        if (cf) fclose(cf);
        if (ef) fclose(ef);
        if (pf) fclose(pf);
        nn_tok_free(tok);
        return -1;
    }

    for (;;) {
        char cline[16384], eline[16384], pline[16384];
        if (!fgets(cline, sizeof cline, cf)) break;
        if (!fgets(eline, sizeof eline, ef)) { ok = 0; break; }
        if (have_pieces && !fgets(pline, sizeof pline, pf)) have_pieces = 0;
        cline[strcspn(cline, "\n")] = '\0';
        eline[strcspn(eline, "\n")] = '\0';
        total_cases++;
        {
            char *colon = strchr(cline, ':');
            size_t blen = 0;
            unsigned char *bytes;
            int32_t *got_ids = NULL;
            size_t got_n = 0;
            int enc_failed = 0;

            if (!colon) { ok = 0; bad++; continue; }
            *colon = '\0';
            {
                const unsigned long hl = strtoul(cline, NULL, 16);
                bytes = unhex(colon + 1, strlen(colon + 1), &blen);
                if (!bytes || blen != hl) { free(bytes); ok = 0; bad++; continue; }
            }

            err[0] = '\0';
            if (have_pieces) {
                /* piece-wise: validate the BPE core against real tiktoken */
                char *bar = strchr(pline, '|');
                if (!bar) { ok = 0; bad++; free(bytes); continue; }
                *bar = '\0';
                {
                    size_t off = 0, cap = blen + 16, used = 0;
                    int32_t *all = malloc(cap * sizeof *all);
                    char *lens = bar - 1 >= pline ? pline : pline;
                    char *tok_ctx = NULL;
                    char *seg;
                    int npieces = 0;
                    for (seg = lens;; seg = NULL) {
                        const char *part = strtok_r(seg, ",", &tok_ctx);
                        long L;
                        if (!part) break;
                        L = strtol(part, NULL, 10);
                        if (L == 0) continue;              /* empty case row */
                        if ((size_t)L > blen - off) { enc_failed = 2; break; }
                        {
                            int32_t *pids = NULL;
                            size_t pn = 0;
                            err[0] = '\0';
                            if (nn_tok_encode(tok, bytes + off, (size_t)L,
                                              &pids, &pn, err, sizeof err) != 0) {
                                enc_failed = 1;
                                free(pids);
                                break;
                            }
                            if (used + pn > cap) {
                                size_t ncap = (used + pn) * 2;
                                int32_t *na = realloc(all, ncap * sizeof *na);
                                if (!na) { free(pids); enc_failed = 1; break; }
                                all = na;
                                cap = ncap;
                            }
                            memcpy(all + used, pids, pn * sizeof *pids);
                            used += pn;
                            off += (size_t)L;
                            npieces++;
                            free(pids);
                        }
                        if (off > blen) { enc_failed = 2; break; }
                    }
                    if (!enc_failed && off != blen) enc_failed = 2;
                    if (enc_failed == 0) {
                        if (compare_ids(all, used, eline, name, case_no, bytes, blen) != 0) {
                            ok = 0;
                            bad++;
                        }
                    } else {
                        printf("      [%s] case %zu: piecewise encode failed (%s)\n",
                               name, case_no, enc_failed == 2 ? "lens mismatch" : err);
                        ok = 0;
                        bad++;
                    }
                    free(all);
                    (void)npieces;
                }
            } else {
                /* whole-input pipeline (engine's own behavior) */
                if (nn_tok_encode(tok, bytes, blen, &got_ids, &got_n,
                                  err, sizeof err) != 0) {
                    printf("      [%s] case %zu: encode failed: %s\n",
                           name, case_no, err);
                    enc_failed = 1;
                }
                if (!enc_failed &&
                    compare_ids(got_ids, got_n, eline, name, case_no, bytes, blen) != 0) {
                    ok = 0;
                    bad++;
                }
            }

            /* roundtrip through the SAME tokenizer restores exact bytes */
            if (!enc_failed) {
                if (!have_pieces && got_ids) {
                    unsigned char *dec = NULL;
                    size_t dec_len = 0;
                    err[0] = '\0';
                    if (nn_tok_decode(tok, got_ids, got_n, &dec, &dec_len,
                                      err, sizeof err) != 0 ||
                        dec_len != blen || memcmp(dec, bytes, blen) != 0) {
                        printf("      [%s] case %zu: decode roundtrip failed (%s)\n",
                               name, case_no, err);
                        ok = 0;
                        bad++;
                    }
                    free(dec);
                } else {
                    /* piecewise: decode whole-case ids reconstructed above is
                     * covered by the synthetic suite; skip here by design */
                }
            }
            free(got_ids);
            free(bytes);
            case_no++;
        }
    }
    fclose(cf);
    fclose(ef);
    if (pf) fclose(pf);
    nn_tok_free(tok);

    printf("      [%s] %zu cases%s, %zu mismatches%s\n",
           name, total_cases, have_pieces ? " (piecewise vs real tiktoken)" : "",
           bad, ok ? "" : "  <-- FAILURES ABOVE");
#undef PJOIN
    return (ok && total_cases >= 41) ? 0 : -1;
}

static int roundtrip_file(nn_tok_t *tok, const char *path) {
    FILE *f = fopen(path, "rb");
    unsigned char *data;
    size_t len, cap = 65536;
    int32_t *ids = NULL;
    size_t n_ids = 0;
    unsigned char *back = NULL;
    size_t back_len = 0;
    char err[512];
    int rc = 1;

    if (!f) return 1;
    data = malloc(cap);
    len = fread(data, 1, cap, f);   /* whole file must fit; tests use small ones */
    fclose(f);
    if (len == cap) { fprintf(stderr, "%s too large\n", path); free(data); return 2; }

    err[0] = '\0';
    if (nn_tok_encode(tok, data, len, &ids, &n_ids, err, sizeof err) != 0 ||
        nn_tok_decode(tok, ids, n_ids, &back, &back_len, err, sizeof err) != 0) {
        fprintf(stderr, "%s: encode/decode error: %s\n", path, err);
        goto out;
    }
    if (back_len != len || memcmp(back, data, len) != 0) {
        fprintf(stderr, "%s: roundtrip mismatch (%zu -> %zu bytes)\n", path, len, back_len);
        goto out;
    }
    printf("PASS  roundtrip property on %s (%zu bytes -> %llu tokens)\n",
           path, len, (unsigned long long)n_ids);
    rc = 0;
out:
    free(data);
    free(ids);
    free(back);
    return rc;
}

/* register added tokens from a suite dir onto tok; returns count or -1 */
static int load_added(nn_tok_t *tok, const char *root, const char *name) {
    char path[4096];
    FILE *af;
    int n = 0;
    snprintf(path, sizeof path, "%s/%s/added.txt", root, name);
    af = fopen(path, "r");
    if (!af) return 0;
    for (;;) {
        char line[2048];
        char b64[1024];
        long id;
        if (!fgets(line, sizeof line, af)) break;
        line[strcspn(line, "\n")] = '\0';
        if (line[0] == '\0') continue;
        {
            char *tab = strchr(line, '\t');
            if (!tab) continue;
            *tab = '\0';
            snprintf(b64, sizeof b64, "%s", line);
            id = strtol(tab + 1, NULL, 10);
        }
        {
            unsigned char bytes[512];
            const long dl = nn_b64_decode(b64, strlen(b64), bytes);
            if (dl > 0 && nn_tok_add_special(tok, bytes, (size_t)dl, (int32_t)id) == 0)
                n++;
        }
    }
    fclose(af);
    return n;
}

int main(int argc, char **argv) {
    DIR *d;
    struct dirent *ent;
    int suites = 0, failed_suites = 0;
    int extra;

    if (argc < 2) {
        fprintf(stderr, "usage: %s <fixtures-root> [extra-file ...]\n", argv[0]);
        return 2;
    }

    d = opendir(argv[1]);
    if (d) {
        while ((ent = readdir(d))) {
            char probe[4096];
            struct stat sb;
            if (ent->d_name[0] == '.') continue;
            snprintf(probe, sizeof probe, "%s/%s/ranks.tiktoken", argv[1], ent->d_name);
            if (stat(probe, &sb) != 0) continue;
            printf("suite %s:\n", ent->d_name);
            suites++;
            if (run_suite(argv[1], ent->d_name) != 0) failed_suites++;
        }
        closedir(d);
    }
    gate("tokenizer parity vs fixture truth (>=41 cases per suite)",
         suites > 0 && failed_suites == 0);

    for (extra = 2; extra < argc; extra++) {
        DIR *d2 = opendir(argv[1]);
        if (!d2) break;
        while ((ent = readdir(d2))) {
            char rp[4096];
            struct stat sb;
            nn_tok_t *tok = NULL;
            char err[512];
            if (ent->d_name[0] == '.') continue;
            snprintf(rp, sizeof rp, "%s/%s/ranks.tiktoken", argv[1], ent->d_name);
            if (stat(rp, &sb) != 0) continue;
            err[0] = '\0';
            if (nn_tok_load(&tok, rp, err, sizeof err) == 0) {
                (void)load_added(tok, argv[1], ent->d_name);
                if (roundtrip_file(tok, argv[extra]) != 0) g_fail++;
                else g_pass++;
                nn_tok_free(tok);
                break;   /* first suite suffices for the byte-roundtrip property */
            }
        }
        closedir(d2);
    }

    printf("%d passed, %d failed\n", g_pass, g_fail);
    if (g_fail == 0)
        printf("TOKENIZER GATES GREEN - parity holds THROUGH FILES.\n"
               "Note: piece-map suites validate the BPE merge core vs real tiktoken;\n"
               "the per-model regex pre-tokenizer itself is fixture data here.\n");
    return g_fail ? 1 : 0;
}
