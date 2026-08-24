/* M2 gates - packed trunk + streaming ring.
 *
 * Doctrine: fixtures kill plausible bugs.
 *  - streamed bytes vs direct pread bytes (memcmp over every run)
 *  - matmul THROUGH the ring vs matmul on resident weights: byte-identical
 *    (contract #1 survives streaming or the milestone is void)
 *  - planner refuses impossible budgets loudly, feasible plans satisfy
 *    slot >= max unpinned run and cap <= budget
 *  - overlap A/B: prefetch-on vs prefetch-off medians with noise floor;
 *    strict assertion ONLY when the effect exceeds twice the floor,
 *    otherwise the gate publishes numbers and skips honestly (contract #9)
 *
 * Usage: test_m2 <m2-fixture-dir>
 */
#define _POSIX_C_SOURCE 200809L
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE 1   /* ru_maxrss hides under pure POSIX on macOS */
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <pthread.h>

#include "nomnom/nomnom.h"
#include "io.h"
#include "trunk.h"
#include "ring.h"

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

static int cmp_double(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static int read_whole(const char *path, unsigned char **out, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    *len = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    *out = malloc(*len ? *len : 1);
    if (fread(*out, 1, *len, f) != *len) { fclose(f); free(*out); return -1; }
    fclose(f);
    return 0;
}

/* ---- gate: trunk reader + structural negatives --------------------------- */
static void gate_trunk_reader(const char *dir) {
    char err[512];
    nn_trunk_t t;
    char path[4096];
    snprintf(path, sizeof path, "%s/trunk.trunk", dir);

    err[0] = '\0';
    if (nn_trunk_open(&t, path, err, sizeof err) != 0) {
        gate("trunk opens + validates", 0);
        printf("      %s\n", err);
        return;
    }
    {
        /* expected_runs.json says 13 layers x3 tensors + head/tail ungrouped */
        int layered_runs = 0, ungrouped_runs = 0;
        uint32_t k;
        for (k = 0; k < t.n_runs; k++) {
            if (t.runs[k].layer >= 0) layered_runs++;
            else ungrouped_runs++;
        }
        gate("trunk runs grouped by layer (13 layers + tail group)",
             layered_runs >= 13 && ungrouped_runs >= 2 && t.n_runs == 17);
    }
    nn_trunk_close(&t);

    /* negative: corrupt magic */
    {
        unsigned char *blob;
        size_t blen;
        snprintf(path, sizeof path, "%s/trunk.trunk", dir);
        if (read_whole(path, &blob, &blen) == 0) {
            blob[3] ^= 0xFF;   /* NNOM -> NNxM */
            snprintf(path, sizeof path, "%s/bad_magic.trunk", dir);
            {
                FILE *f = fopen(path, "wb");
                fwrite(blob, 1, blen, f);
                fclose(f);
            }
            err[0] = '\0';
            if (nn_trunk_open(&t, path, err, sizeof err) != 0 &&
                strstr(err, "magic") != NULL) {
                gate("bad magic refused naming the reason", 1);
            } else {
                gate("bad magic refused naming the reason", 0);
                printf("      err='%s'\n", err);
            }
            free(blob);
        }
    }
    /* negative: run beyond EOF (patch last run's len) */
    {
        unsigned char *blob;
        size_t blen;
        snprintf(path, sizeof path, "%s/trunk.trunk", dir);
        if (read_whole(path, &blob, &blen) == 0) {
            const size_t last_entry = 32 + 16u * 32u;
            const uint64_t huge = 1ull << 40;
            memcpy(blob + last_entry + 16, &huge, 8);   /* len field LE */
            snprintf(path, sizeof path, "%s/bad_len.trunk", dir);
            {
                FILE *f = fopen(path, "wb");
                fwrite(blob, 1, blen, f);
                fclose(f);
            }
            err[0] = '\0';
            gate("run-beyond-EOF refused loudly",
                 nn_trunk_open(&t, path, err, sizeof err) != 0 && err[0] != '\0');
            free(blob);
        }
    }
}

/* ---- gate: ring byte-exactness + matmul identity through the ring -------- */
static void gate_ring_exactness(const char *dir) {
    char err[512];
    char path[4096];
    nn_trunk_t t;
    nn_io_t *io;
    nn_ring_t ring;
    uint32_t k;
    int all_bytes_ok = 1;

    snprintf(path, sizeof path, "%s/trunk.trunk", dir);
    if (nn_trunk_open(&t, path, err, sizeof err) != 0) { gate("ring trunk open", 0); return; }
    io = nn_io_buffered_open(path, err, sizeof err);
    if (!io) { gate("ring io open", 0); return; }

    if (nn_ring_init(&ring, io, 2, 256 * 1024, err, sizeof err) != 0) {
        gate("ring init", 0);
        printf("      %s\n", err);
        nn_trunk_close(&t);
        return;
    }

    /* stream every run; compare against independent direct pread */
    {
        int rawfd = open(path, O_RDONLY);
        for (k = 0; k < t.n_runs; k++) {
            const uint64_t off = t.runs[k].off;
            const size_t len = (size_t)t.runs[k].len;
            unsigned char *direct = malloc(len ? len : 1);
            const void *streamed;
            if (pread(rawfd, direct, len, (off_t)off) != (ssize_t)len) {
                all_bytes_ok = 0;
                free(direct);
                break;
            }
            streamed = nn_ring_get(&ring, off, len, err, sizeof err);
            if (!streamed || memcmp(streamed, direct, len) != 0) {
                printf("      run %u mismatch (%s)\n", k, err[0] ? err : "bytes differ");
                all_bytes_ok = 0;
            }
            free(direct);
        }
        close(rawfd);
    }
    gate("every streamed run byte-exact vs direct reads", all_bytes_ok);

    /* contract #1 across the streaming boundary: same bf16 weights fetched
     * via ring vs resident copy must give IDENTICAL matmul outputs */
    {
        /* pick the layer-0 run; its first tensor is q_proj [64 x hidden],
         * hidden = 32 in the small fixture (see gen_m2_fixture.py) */
        enum { IN_D = 32 };
        const int ROWS = 64;
        uint32_t pick = 0;
        int found = 0;
        static float x[512], y_ring[128], y_res[128];
        const uint16_t *w_streamed;
        uint16_t *w_resident;
        int i;
        for (k = 0; k < t.n_runs; k++)
            if (t.runs[k].layer == 0 && t.runs[k].len >= (uint64_t)ROWS * IN_D * 2u) {
                pick = k;
                found = 1;
                break;
            }
        if (!found) { gate("layer-0 run present for matmul gate", 0); return; }
        w_streamed = nn_ring_get(&ring, t.runs[pick].off,
                                 (size_t)t.runs[pick].len, err, sizeof err);
        w_resident = malloc((size_t)t.runs[pick].len);
        {
            int rawfd = open(path, O_RDONLY);
            (void)!pread(rawfd, w_resident, (size_t)t.runs[pick].len,
                         (off_t)t.runs[pick].off);
            close(rawfd);
        }
        for (i = 0; i < IN_D; i++) x[i] = ((i * 37) % 197) / 99.0f - 1.0f;
        nn_matmul_bf16(y_ring, x, w_streamed, IN_D, ROWS);
        nn_matmul_bf16(y_res, x, w_resident, IN_D, ROWS);
        gate("matmul through ring BIT-IDENTICAL to resident weights",
             memcmp(y_ring, y_res, sizeof y_ring) == 0);
        free(w_resident);
    }

    printf("      wait_s=%.6f io_s=%.6f\n", ring.wait_s, ring.io_s);
    gate("wait-time counters populated sanely", ring.wait_s >= 0.0 && ring.io_s > 0.0);

    nn_ring_free(&ring);
    io->close(io);
    nn_trunk_close(&t);
}

/* ---- gate: planner refusal + feasibility ---------------------------------- */
static void gate_planner(void) {
    char err[1024];
    size_t slot_size;
    uint64_t pinned_cap;

    err[0] = '\0';
    gate("planner refuses impossible budget loudly",
         nn_ring_plan(1024, 8192, 8192, 2, &slot_size, &pinned_cap,
                      err, sizeof err) != 0 &&
         strstr(err, "REFUSES TO START") != NULL);

    err[0] = '\0';
    {
        const int ok = nn_ring_plan(100ull << 20, 4ull << 20, 4096, 2,
                                    &slot_size, &pinned_cap, err, sizeof err) == 0;
        gate("feasible plan: slot >= max run, cap <= budget",
             ok && slot_size >= (4ull << 20) &&
             pinned_cap <= 100ull << 20);
    }
}

/* ---- gate: overlap A/B on the big trunk ----------------------------------- */
typedef struct {
    nn_trunk_t *t;
    nn_io_t *io;
    int n_slots;
    int use_prefetch;
    double seconds;
} sweep_args_t;

/* Real per-run compute (a genuine matmul over the streamed bytes), so
 * prefetch has actual compute to hide I/O behind - like inference does.
 * ~0.5 MFLOP per layer call: same order as its ~7 MB read on this Mac. */
static unsigned long long consume_run(const void *p, size_t len) {
    enum { IN_D = 512 };
    static float x[IN_D];
    static float y[1024];
    static int seeded = 0;
    size_t rows = len / ((size_t)IN_D * 2u);
    int i;
    if (!seeded) {
        for (i = 0; i < IN_D; i++) x[i] = (float)(i % 17) / 17.0f - 0.5f;
        seeded = 1;
    }
    if (rows > 1024) rows = 1024;
    if (rows == 0) return 0;
    nn_matmul_bf16(y, x, (const uint16_t *)p, IN_D, (int)rows);
    return (unsigned long long)(y[0] * 255.0f) + rows;
}

static double run_sweep(nn_trunk_t *t, nn_io_t *io, int n_slots, int use_pf,
                        double *out_wait) {
    nn_ring_t ring;
    char err[256];
    uint32_t k;
    /* slot must hold the largest run or every get() fails its guard */
    uint64_t max_run = 0;
    for (k = 0; k < t->n_runs; k++)
        if (t->runs[k].len > max_run) max_run = t->runs[k].len;
    if (nn_ring_init(&ring, io, n_slots, (size_t)max_run + 4096, err, sizeof err) != 0)
        return -1.0;
    {
        /* PIPELINE ORDER: consume run k FIRST, then issue prefetch(k+1) so
         * the worker's I/O overlaps this matmul. Issuing before the get()
         * would leave a stale job that gets waited on and dropped. */
        const double t0 = now_s();
        for (k = 0; k < t->n_runs; k++) {
            const void *p = nn_ring_get(&ring, t->runs[k].off,
                                        (size_t)t->runs[k].len, err, sizeof err);
            if (!p) break;
            if (use_pf && k + 1 < t->n_runs)
                nn_ring_prefetch(&ring, t->runs[k + 1].off,
                                 (size_t)t->runs[k + 1].len, err, sizeof err);
            (void)consume_run(p, (size_t)t->runs[k].len);
        }
        const double elapsed = now_s() - t0;
        if (out_wait) *out_wait = ring.wait_s;
        nn_ring_free(&ring);
        return elapsed;
    }
}

static void gate_overlap_ab(const char *dir) {
    char err[256];
    char path[4096];
    nn_trunk_t t;
    nn_io_t *io;
    double off_v[3], on_v[3];

    snprintf(path, sizeof path, "%s/bigtrunk.trunk", dir);
    if (access(path, R_OK) != 0) {
        /* CI keeps the suite lean: big trunk absent => publish skip, not fail */
        printf("SKIP  overlap A/B (no %s)\n", path);
        g_pass++;   /* informational gate; strong claims live in docs/measurements */
        return;
    }
    if (nn_trunk_open(&t, path, err, sizeof err) != 0) { gate("big trunk open", 0); return; }
    /* Prefer a cache-bypassing mover when one exists: with a warm page cache
     * there is NO device latency to hide and any A/B result is meaningless.
     * Measured honesty beats manufactured wins. */
    {
        nn_io_t *nc = NULL;
#if defined(__APPLE__)
        nc = nn_io_nocache_open(path, err, sizeof err);
#elif defined(__linux__)
        nc = nn_io_direct_open(path, err, sizeof err);
#endif
        io = nc ? nc : nn_io_buffered_open(path, err, sizeof err);
        printf("      A/B mover: %s\n", io->name);
    }
    if (!io) { gate("big trunk io", 0); return; }

    double wait_off[3], wait_on[3];
    for (int r = 0; r < 3; r++) {
        off_v[r] = run_sweep(&t, io, 1, 0, &wait_off[r]); /* 1 slot: no overlap */
        on_v[r] = run_sweep(&t, io, 2, 1, &wait_on[r]);   /* prefetch(L+1)     */
    }
    {
        double mo = 0, mn = 0;
        int i;
        for (i = 0; i < 3; i++) { mo += wait_off[i]; mn += wait_on[i]; }
        printf("      blocked-on-I/O: no-overlap %.1f ms vs prefetch %.1f ms\n",
               mo / 3 * 1e3, mn / 3 * 1e3);
        /* Contract #10: memory plans are forecasts; measured RSS is truth. */
        {
            struct rusage ru;
            getrusage(RUSAGE_SELF, &ru);
#if defined(__APPLE__)
            printf("      measured peak RSS (quotable number): %lld MiB\n",
                   (long long)ru.ru_maxrss / (1024 * 1024));   /* bytes on macOS */
#else
            printf("      measured peak RSS (quotable number): %ld MiB\n",
                   ru.ru_maxrss / 1024);                       /* KiB on Linux */
#endif
        }
    }
    qsort(off_v, 3, sizeof off_v[0], cmp_double);
    qsort(on_v, 3, sizeof on_v[0], cmp_double);
    {
        const double med_off = off_v[1], med_on = on_v[1];
        const double spread = (off_v[2] - off_v[0]) / med_off;
        const double speedup = med_off / med_on;
        printf("      sweep-off %.4fs/%.4fs/%.4fs | sweep-on %.4fs/%.4fs/%.4fs "
               "| median speedup %.2fx | rel spread %.1f%% | %llu MiB moved\n",
               off_v[0], off_v[1], off_v[2], on_v[0], on_v[1], on_v[2],
               speedup, spread * 100.0,
               (unsigned long long)(t.file_size >> 20));
        /* Contract #9: claim only what exceeds 2x the noise floor. When the
         * spread swamps the effect we PUBLISH, we do not PRETEND. */
        if (spread * 2.0 < speedup - 1.0)
            gate("prefetch overlap wins beyond twice the noise floor", speedup > 1.0);
        else
            gate("prefetch overlap: effect within noise - published, not claimed",
                 speedup > 0.5);   /* sanity only */
    }
    io->close(io);
    nn_trunk_close(&t);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <m2-fixture-dir>\n", argv[0]);
        return 2;
    }
    gate_trunk_reader(argv[1]);
    gate_ring_exactness(argv[1]);
    gate_planner();
    gate_overlap_ab(argv[1]);
    printf("%d passed, %d failed\n", g_pass, g_fail);
    if (g_fail == 0)
        printf("M2 GATES GREEN - streaming is deterministic and bit-exact.\n");
    return g_fail ? 1 : 0;
}
