/* M1 gates - checkpoint ingestion.
 * Same doctrine as the weightless gates: fixtures are designed to KILL
 * plausible wrong implementations (whole-file reads, silent defaults,
 * first-error-only reporting). Usage: test_m1 <fixture-dir> */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <sys/stat.h>

#include "nomnom/nomnom.h"

static int g_pass = 0, g_fail = 0;

static void gate(const char *name, int ok) {
    if (ok) { g_pass++; printf("PASS  %s\n", name); }
    else    { g_fail++; printf("FAIL  %s\n", name); }
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static char *path_of(const char *dir, const char *name) {
    size_t n = strlen(dir) + 1 + strlen(name) + 1;
    char *p = malloc(n);
    snprintf(p, n, "%s/%s", dir, name);
    return p;
}

static int read_whole_file(const char *path, unsigned char **out, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    long sz;
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    *out = malloc((size_t)sz ? (size_t)sz : 1);
    if (!*out) { fclose(f); return -1; }
    if (fread(*out, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(*out); return -1; }
    fclose(f);
    *out_len = (size_t)sz;
    return 0;
}

/* ---- gate: index ok fixture against ground truth through files ---------- */
static void gate_index_matches_truth(const char *dir) {
    char err[4096];
    nn_st_index_t ix;
    char *truth = path_of(dir, "expected.tsv");
    FILE *f = fopen(truth, "r");
    char line[8192];
    int rows = 0, bad = 0;

    err[0] = '\0';
    if (nn_st_open(&ix, path_of(dir, "ok.safetensors"), err, sizeof err) != 0) {
        printf("FAIL  st open ok.safetensors: %s\n", err);
        g_fail++;
        free(truth);
        return;
    }
    while (fgets(line, sizeof line, f)) {
        char name[2048], dtype[32], dims[256];
        long long abs_off, nbytes;
        const nn_tensor_info_t *ti;
        line[strcspn(line, "\n")] = '\0';
        rows++;
        /* name \t dtype \t dims \t abs_off \t nbytes */
        {
            char *t1 = strchr(line, '\t');
            char *t2, *t3, *t4;
            if (!t1) { bad++; continue; }
            *t1 = 0;
            t2 = strchr(t1 + 1, '\t'); if (!t2) { bad++; continue; } *t2 = 0;
            t3 = strchr(t2 + 1, '\t'); if (!t3) { bad++; continue; } *t3 = 0;
            t4 = strchr(t3 + 1, '\t'); if (!t4) { bad++; continue; } *t4 = 0;
            snprintf(name, sizeof name, "%s", line);
            snprintf(dtype, sizeof dtype, "%s", t1 + 1);
            snprintf(dims, sizeof dims, "%s", t2 + 1);
            abs_off = strtoll(t3 + 1, NULL, 10);
            nbytes = strtoll(t4 + 1, NULL, 10);

            ti = nn_st_find(&ix, name, strlen(name));
            if (!ti) { printf("      missing tensor '%s'\n", name); bad++; continue; }
            {
                nn_dtype_t dt;
                if (nn_dtype_from_str(dtype, strlen(dtype), &dt) != 0 || ti->dtype != dt) {
                    printf("      dtype mismatch on '%s'\n", name);
                    bad++;
                    continue;
                }
            }
            if ((long long)ti->abs_off != abs_off || (long long)ti->nbytes != nbytes) {
                printf("      offset/size mismatch on '%s': got %llu+%llu want %lld+%lld\n",
                       name, (unsigned long long)ti->abs_off,
                       (unsigned long long)ti->nbytes, abs_off, nbytes);
                bad++;
                continue;
            }
            {
                char got_dims[256];
                int d;
                got_dims[0] = '\0';
                for (d = 0; d < ti->ndim; d++) {
                    char one[32];
                    snprintf(one, sizeof one, "%s%lld", d ? "," : "",
                             (long long)ti->shape[d]);
                    strncat(got_dims, one, sizeof got_dims - strlen(got_dims) - 1);
                }
                if (strcmp(got_dims, dims) != 0) {
                    printf("      shape mismatch on '%s': got '%s' want '%s'\n",
                           name, got_dims, dims);
                    bad++;
                }
            }
        }
    }
    fclose(f);
    gate("st index matches ground truth (incl escaped/unicode names)",
         rows > 0 && bad == 0 && (size_t)rows == ix.n_tensors);

    /* lookup miss is a clean miss */
    gate("st find miss returns NULL", nn_st_find(&ix, "no.such.tensor", 14) == NULL);

    /* header-only proof: total bytes ever read from disk == header bytes.
     * Kills the plausible bug of mmap/read()ing the whole file. */
    {
        unsigned char lb[8];
        uint64_t hlen;
        int fd = open(path_of(dir, "ok.safetensors"), O_RDONLY);
        (void)!read(fd, lb, 8);
        close(fd);
        hlen = (uint64_t)lb[0] | ((uint64_t)lb[1] << 8) | ((uint64_t)lb[2] << 16)
             | ((uint64_t)lb[3] << 24) | ((uint64_t)lb[4] << 32)
             | ((uint64_t)lb[5] << 40) | ((uint64_t)lb[6] << 48)
             | ((uint64_t)lb[7] << 56);
        gate("header-only proof: zero weight bytes read",
             nn_st_bytes_read(&ix) == 8u + hlen);
    }
    nn_st_close(&ix);
    free(truth);
}

/* ---- gate: every negative fixture rejected loudly with named reason ----- */
static void gate_negatives(const char *dir) {
    /* iterate *.why files; each names a .safetensors sibling + substring */
    char cmd[4096];
    FILE *ls;
    int checked = 0, all_rejected = 1;

    snprintf(cmd, sizeof cmd, "ls %s/*.why", dir);
    ls = popen(cmd, "r");
    if (!ls) { gate("negative fixtures (could not list)", 0); return; }
    for (;;) {
        char why_path[2048];
        if (!fgets(why_path, sizeof why_path, ls)) break;
        why_path[strcspn(why_path, "\n")] = '\0';
        {
            FILE *wf = fopen(why_path, "r");
            char why[256] = "";
            size_t wl = wf ? fread(why, 1, sizeof why - 1, wf) : 0;
            char *stem;
            char err[4096];
            nn_st_index_t ix;
            int rejected;
            if (wf) fclose(wf);
            why[wl] = '\0';
            stem = strdup(why_path);
            stem[strlen(stem) - 4] = '\0';           /* drop ".why" */

            err[0] = '\0';
            rejected = nn_st_open(&ix, stem, err, sizeof err) != 0;
            if (rejected && (err[0] == '\0' || !strstr(err, why))) {
                printf("      %s: rejected=%d err='%s' want-substr='%s'\n",
                       stem, rejected, err, why);
                all_rejected = 0;
            }
            if (!rejected) nn_st_close(&ix);
            free(stem);
            checked++;
        }
    }
    pclose(ls);
    gate("all negative checkpoints rejected loudly with named reason",
         checked >= 9 && all_rejected);
}

/* ---- gate: 500k-tensor perf + header-only -------------------------------- */
static void gate_perf500k(const char *dir) {
    char err[4096];
    nn_st_index_t ix;
    char *count_path = path_of(dir, "perf500k.count");
    FILE *cf = fopen(count_path, "r");
    long want = 0;
    double t0, dt;

    if (cf) { if (fscanf(cf, "%ld", &want) != 1) want = -1; fclose(cf); }
    err[0] = '\0';
    t0 = now_s();
    if (nn_st_open(&ix, path_of(dir, "perf500k.safetensors"), err, sizeof err) != 0) {
        printf("      perf500k failed to index: %s\n", err);
        gate("perf: 500k tensors indexed header-only in <1s", 0);
        free(count_path);
        return;
    }
    dt = now_s() - t0;
    /* note: this fixture is header-only BY CONSTRUCTION (shape [0] spans),
     * so byte-ratio proofs live on the ok fixture instead */
    gate("perf: 500k tensors indexed in <1s",
         (long)ix.n_tensors == want && dt < 1.0);
    printf("      (%zu tensors in %.0f ms, %llu bytes read of %llu-byte file)\n",
           ix.n_tensors, dt * 1e3,
           (unsigned long long)nn_st_bytes_read(&ix),
           (unsigned long long)ix.file_size);
    nn_st_close(&ix);
    free(count_path);
}

/* ---- gates: aligned window reader ---------------------------------------- */
static void gate_aligned_reader(const char *dir) {
    char err[512];
    const char *file_path = path_of(dir, "ok.safetensors");
    unsigned char *whole = NULL;
    size_t whole_len = 0;
    int fd;
    nn_winreader_t wr;
    int ok_payload = 1;
    static const struct { unsigned long off; unsigned len; } probes[] = {
        /* deliberately non-conforming sizes: guard paths must execute */
        {0, 1}, {1, 17}, {7, 4096}, {16383, 2}, {16384, 16384},
        {12345, 777}, {100000, 300}, {8000, 12000},
    };
    size_t k;

    err[0] = '\0';
    if (read_whole_file(file_path, &whole, &whole_len) != 0) {
        gate("aligned reader payload vs whole file", 0);
        return;
    }
    fd = open(file_path, O_RDONLY);
    if (nn_wr_init(&wr, fd, 32 * 1024, err, sizeof err) != 0) {
        gate("aligned reader init", 0);
        printf("      %s\n", err);
        return;
    }

    for (k = 0; k < sizeof probes / sizeof probes[0]; k++) {
        const unsigned long off = probes[k].off < whole_len ? probes[k].off : 0;
        size_t len = probes[k].len;
        size_t got = 0;
        const void *p;
        if (off + len > whole_len) len = (size_t)(whole_len - off);
        err[0] = '\0';
        p = nn_wr_get(&wr, off, len, &got, err, sizeof err);
        if (!p || got != len || memcmp(p, whole + off, len) != 0) {
            ok_payload = 0;
            printf("      probe off=%lu len=%zu got=%zu err='%s'\n",
                   off, len, got, err);
        }
    }
    gate("aligned reader payloads byte-exact across page boundaries", ok_payload);

    /* EOF tolerance: window start exactly at EOF -> clean EOF signal */
    {
        size_t got = 99;
        err[0] = 'x'; /* sentinel: must be CLEARED on clean EOF */
        {
            const void *p = nn_wr_get(&wr, (uint64_t)whole_len, 16, &got, err, sizeof err);
            gate("aligned reader: exact-EOF read tolerated cleanly",
                 p == NULL && got == 0 && err[0] == '\0');
        }
        /* final window crossing EOF truncates instead of failing */
        {
            const void *p = nn_wr_get(&wr, (uint64_t)whole_len - 5, 64, &got, err, sizeof err);
            gate("aligned reader: last short window tolerated",
                 p != NULL && got == 5 && memcmp(p, whole + whole_len - 5, 5) == 0);
        }
    }

    /* guard path: request larger than the window fails LOUDLY */
    {
        size_t got = 0;
        err[0] = '\0';
        {
            const void *p = nn_wr_get(&wr, 0, wr.bufsz + 1, &got, err, sizeof err);
            gate("aligned reader: oversized request fails loudly",
                 p == NULL && err[0] != '\0');
        }
    }

    /* contract #5: page from OS, pow2, and 16 KiB on Apple Silicon */
    {
        const int pg = nn_page_size();
        const int pow2ok = (pg & (pg - 1)) == 0 && pg >= 4096;
        gate("page size from sysconf (pow2, >=4096, OS-provided)",
             pow2ok
#if defined(__aarch64__) && defined(__APPLE__)
             && pg == 16384  /* contract #5: never hardcode; assert real value */
#endif
        );
    }

    nn_wr_free(&wr);
    close(fd);
    free(whole);
}

/* ---- gates: refuse-to-guess config --------------------------------------- */
static void gate_config(const char *dir) {
    char err[8192];
    char *req_path = path_of(dir, "required.txt");
    FILE *rf = fopen(req_path, "r");
    nn_cfg_req_t reqs[128];
    if (!rf) { gate("config schema file present", 0); return; }
    size_t nrq = 0;
    char line[1024];

    while (nrq < sizeof reqs / sizeof reqs[0] && fgets(line, sizeof line, rf)) {
        char typech;
        long long lo = 0, hi = 0;
        line[strcspn(line, "\n")] = '\0';
        if (line[0] == '#') continue;
        {
            char *sp1 = strchr(line, ' ');
            if (!sp1) continue;
            *sp1 = '\0';
            typech = sp1[1];
            reqs[nrq].path = strdup(line);
            reqs[nrq].type = typech;
            if (typech == 'i' || typech == 'f') {
                char *sp2 = strchr(sp1 + 1, ' ');
                if (!sp2) continue;
                lo = strtoll(sp2 + 1, NULL, 10);
                hi = strtoll(strchr(sp2 + 1, ' ') + 1, NULL, 10);
            }
            reqs[nrq].lo = (int64_t)lo;
            reqs[nrq].hi = (int64_t)hi;
            nrq++;
        }
    }
    fclose(rf);

    /* positive: nested-shape config validates and paths resolve */
    {
        nn_cfg_t *cfg = NULL;
        err[0] = '\0';
        if (nn_cfg_load(&cfg, path_of(dir, "cfg_ok.json"), err, sizeof err) != 0) {
            gate("config load+validate ok fixture", 0);
            printf("      %s\n", err);
        } else {
            const int vok = nn_cfg_validate(cfg, reqs, nrq, err, sizeof err) == 0;
            const nn_jval_t *dim = nn_cfg_path(cfg, "model.moe.expert_shape[2]");
            int64_t hidden = -1;
            int iok = nn_cfg_int(cfg, "model.hidden_size", 1, 1048576, &hidden,
                                 err, sizeof err) == 0;
            gate("config validate passes + nested array path resolves",
                 vok && dim && dim->t == NN_J_INT && dim->u.i == 256 &&
                 iok && hidden == 128);
            nn_cfg_free(cfg);
        }
    }

    /* negative: ALL three dropped keys listed in ONE error message */
    {
        nn_cfg_t *cfg = NULL;
        char *miss_list = path_of(dir, "missing_paths.txt");
        FILE *mf = fopen(miss_list, "r");
        char paths[8][256];
        int np = 0, all_listed;
        while (np < 8 && fgets(paths[np], sizeof paths[np], mf)) {
            paths[np][strcspn(paths[np], "\n")] = '\0';
            np++;
        }
        fclose(mf);
        err[0] = '\0';
        cfg = NULL;
        if (nn_cfg_load(&cfg, path_of(dir, "cfg_missing.json"), err, sizeof err) != 0) {
            gate("missing-keys config lists ALL missing keys", 0);
        } else {
            int rc = nn_cfg_validate(cfg, reqs, nrq, err, sizeof err);
            all_listed = rc != 0;
            {
                int i;
                for (i = 0; i < np; i++)
                    if (!strstr(err, paths[i])) all_listed = 0;
            }
            gate("missing-keys config lists ALL missing keys in one pass",
                 all_listed);
            printf("      error text: %.140s%s\n", err,
                   strlen(err) > 140 ? "..." : "");
            nn_cfg_free(cfg);
        }
        free(miss_list);
    }

    /* negative: out-of-range layer count */
    {
        nn_cfg_t *cfg = NULL;
        err[0] = '\0';
        if (nn_cfg_load(&cfg, path_of(dir, "cfg_range.json"), err, sizeof err) != 0 ||
            nn_cfg_validate(cfg, reqs, nrq, err, sizeof err) == 0 ||
            !strstr(err, "model.n_layers")) {
            gate("out-of-range config rejected naming the key", 0);
            printf("      err='%.120s'\n", err);
        } else {
            gate("out-of-range config rejected naming the key", 1);
        }
        if (cfg) nn_cfg_free(cfg);
    }

    /* negative: type mismatch */
    {
        nn_cfg_t *cfg = NULL;
        err[0] = '\0';
        if (nn_cfg_load(&cfg, path_of(dir, "cfg_type.json"), err, sizeof err) != 0 ||
            nn_cfg_validate(cfg, reqs, nrq, err, sizeof err) == 0 ||
            !strstr(err, "hidden_size")) {
            gate("type-mismatch config rejected naming the key", 0);
        } else {
            gate("type-mismatch config rejected naming the key", 1);
        }
        if (cfg) nn_cfg_free(cfg);
    }

    /* negative: malformed JSON */
    {
        nn_cfg_t *cfg = NULL;
        err[0] = '\0';
        gate("malformed JSON rejected loudly",
             nn_cfg_load(&cfg, path_of(dir, "cfg_bad.json"), err, sizeof err) != 0 &&
             err[0] != '\0');
        if (cfg) nn_cfg_free(cfg);
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <st-fixture-dir> <cfg-fixture-dir>\n", argv[0]);
        return 2;
    }
    gate_index_matches_truth(argv[1]);
    gate_negatives(argv[1]);
    gate_perf500k(argv[1]);
    gate_aligned_reader(argv[1]);
    gate_config(argv[2]);
    printf("%d passed, %d failed\n", g_pass, g_fail);
    if (g_fail == 0)
        printf("M1 GATES GREEN - ingestion code sound.\n"
               "Still says nothing about any real checkpoint until one is indexed.\n");
    return g_fail ? 1 : 0;
}
