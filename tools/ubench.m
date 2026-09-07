/* ubench - per-kernel micro-benchmark driver.
 *
 *   build/ubench <kernel> <args...> <reps>          one case, prints us/call + GB/s or TFLOPS
 *   build/ubench --table tests/ubench_thresholds.txt  every row; exit 1 when any is below its bar
 *   build/ubench --list
 *
 * Table rows: `<kernel> <args...> <reps> <field><op><bound>` where field is
 * us, gbps or tflops and op is <= or >=, e.g. `gemv_q4 151936 1536 200 us<=540`. */
#import <Metal/Metal.h>
#include "../tests/ubench/ubench.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static nn_ub_case_t *cases;

void nn_ub_register(nn_ub_case_t *c) { c->next = cases; cases = c; }

static nn_ub_case_t *find_case(const char *name) {
    for (nn_ub_case_t *c = cases; c; c = c->next) if (strcmp(c->name, name) == 0) return c;
    return NULL;
}

static void print_result(const char *name, int argc, char **argv, const nn_ub_result_t *r) {
    printf("%-16s", name);
    for (int i = 0; i < argc; i++) printf(" %s", argv[i]);
    printf("  : %9.2f us/call", r->us_per_call);
    if (r->gbps > 0) printf("  %7.1f GB/s", r->gbps);
    if (r->tflops > 0) printf("  %6.2f TFLOPS", r->tflops);
    printf("\n");
}

static int run_one(int argc, char **argv, int reps, nn_ub_result_t *r) {
    nn_ub_case_t *c = find_case(argv[0]);
    if (!c) { fprintf(stderr, "ubench: unknown kernel %s\n", argv[0]); return -1; }
    memset(r, 0, sizeof *r);
    if (c->fn(argc - 1, argv + 1, reps, r) != 0) { fprintf(stderr, "ubench: %s failed\n", argv[0]); return -1; }
    print_result(argv[0], argc - 1, argv + 1, r);
    return 0;
}

static int run_table(const char *path) {
    FILE *fp = fopen(path, "r");
    if (!fp) { fprintf(stderr, "ubench: cannot read %s\n", path); return 1; }
    char line[512];
    int failed = 0, ran = 0;
    while (fgets(line, sizeof line, fp)) {
        char *hash = strchr(line, '#');
        if (hash) *hash = 0;
        char *argv[32]; int argc = 0;
        for (char *tok = strtok(line, " \t\r\n"); tok && argc < 32; tok = strtok(NULL, " \t\r\n")) argv[argc++] = tok;
        if (argc < 3) continue;
        char *bound = argv[--argc];
        int reps = atoi(argv[--argc]);
        nn_ub_result_t r;
        if (run_one(argc, argv, reps > 0 ? reps : 1, &r) != 0) { failed++; continue; }
        ran++;
        double value = 0; int le = 0;
        char *op = strstr(bound, "<="); if (op) le = 1; else op = strstr(bound, ">=");
        if (!op) { fprintf(stderr, "ubench: bad bound %s\n", bound); failed++; continue; }
        double limit = atof(op + 2);
        size_t flen = (size_t)(op - bound);
        if (strncmp(bound, "us", flen) == 0) value = r.us_per_call;
        else if (strncmp(bound, "gbps", flen) == 0) value = r.gbps;
        else if (strncmp(bound, "tflops", flen) == 0) value = r.tflops;
        int ok = le ? value <= limit : value >= limit;
        if (!ok) { printf("  ^ BELOW THRESHOLD: %.2f %s %.2f\n", value, le ? ">" : "<", limit); failed++; }
    }
    fclose(fp);
    printf("ubench: %d ran, %d FAILED\n", ran, failed);
    return failed ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--list") == 0) {
        for (nn_ub_case_t *c = cases; c; c = c->next) printf("%-16s %s\n", c->name, c->usage);
        return 0;
    }
    if (argc >= 3 && strcmp(argv[1], "--table") == 0) return run_table(argv[2]);
    if (argc < 3) {
        fprintf(stderr, "usage: ubench <kernel> <args...> <reps> | --table <file> | --list\n");
        return 2;
    }
    int reps = atoi(argv[argc - 1]);
    nn_ub_result_t r;
    return run_one(argc - 2, argv + 1, reps > 0 ? reps : 1, &r) == 0 ? 0 : 1;
}
