/* spec_replay - replays recorded generations through the prompt-lookup drafter and the draft gate
 * offline. For each workload it seeds the drafter with the prompt's ids, then at every step drafts,
 * lets the gate choose how many drafts to verify, accepts the drafts that equal the recorded
 * continuation and emits the next recorded token, as a greedy speculative step with the target model
 * would. It reports verify steps, drafted and accepted tokens, and the speedup over plain decoding
 * under the gate's own row-cost table (tokens over the summed cost of every step). The ids come from
 * tools/eval/spec_replay_ids.py. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sample/ngram.h"
#include "sample/spec.h"

static int32_t *read_ids(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    int32_t *v = NULL;
    if (fseek(f, 0, SEEK_END) == 0) {
        const long b = ftell(f);
        if (b >= 0 && fseek(f, 0, SEEK_SET) == 0 && (v = malloc((size_t)b + 4)) &&
            fread(v, 1, (size_t)b, f) != (size_t)b) {
            free(v);
            v = NULL;
        }
        *n = b > 0 ? (size_t)b / 4 : 0;
    }
    fclose(f);
    return v;
}

static int replay(const char *prefix, int max_drafts, float min_accepted) {
    char pp[4096], op[4096];
    snprintf(pp, sizeof pp, "%s.prompt.i32", prefix);
    snprintf(op, sizeof op, "%s.out.i32", prefix);
    size_t np = 0, no = 0;
    int32_t *p = read_ids(pp, &np), *o = read_ids(op, &no);
    nn_ngram_t *g = nn_ngram_new(0, 0);
    if (!p || !o || !g || nn_ngram_push(g, p, np) != 0) {
        fprintf(stderr, "spec_replay: cannot read %s or %s\n", pp, op);
        free(p);
        free(o);
        nn_ngram_free(g);
        return 1;
    }
    size_t at = 0;
    long verifies = 0, drafted = 0, accepted = 0;
    double cost = 0;
    while (at < no) {
        int32_t d[NN_SPEC_MAX_ROWS];
        int ml = 0;
        const int avail = nn_ngram_draft(g, d, max_drafts, &ml);
        const double rate = avail ? nn_ngram_next_rate(g, ml) : 0;
        const int n = avail ? nn_spec_pick_drafts(avail, rate, min_accepted) : 0;
        if (avail && !n) nn_ngram_refuse(g, ml);
        int a = 0;
        while (a < n && at + (size_t)a < no && d[a] == o[at + (size_t)a]) a++;
        if (n) {
            nn_ngram_record(g, ml, n, a);
            verifies++;
        }
        cost += nn_spec_step_cost(n + 1);
        size_t emit = (size_t)a + 1;
        if (at + emit > no) emit = no - at;
        for (size_t k = 0; k < emit; k++) nn_ngram_push(g, o + at + k, 1);
        at += emit;
        drafted += n;
        accepted += a;
    }
    printf("%-40s %6zu tokens  %5ld verifies  %6ld drafted  %6ld accepted  speedup %.3f\n", prefix, no, verifies,
           drafted, accepted, cost > 0 ? (double)no / cost : 0.0);
    free(p);
    free(o);
    nn_ngram_free(g);
    return 0;
}

int main(int argc, char **argv) {
    int max_drafts = NN_SPEC_MAX_ROWS - 1, first = 1, rc = 0;
    float min_accepted = 0.5f;
    for (; first + 1 < argc && argv[first][0] == '-'; first += 2) {
        if (!strcmp(argv[first], "--max-drafts")) max_drafts = atoi(argv[first + 1]);
        else if (!strcmp(argv[first], "--min")) min_accepted = (float)atof(argv[first + 1]);
        else break;
    }
    if (first >= argc || max_drafts < 1 || max_drafts > NN_SPEC_MAX_ROWS - 1) {
        fprintf(stderr, "usage: spec_replay [--max-drafts N (15)] [--min M (0.5)] <prefix>...\n"
                        "reads <prefix>.prompt.i32 and <prefix>.out.i32 (int32 little-endian ids)\n");
        return 2;
    }
    for (int i = first; i < argc; i++) rc |= replay(argv[i], max_drafts, min_accepted);
    return rc;
}
