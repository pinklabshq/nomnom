#include "gpu_test.h"
#include "ref/ref_kernels.h"

static int g_mutate;

static void case_argmax(int64_t V, void (*tweak)(float *, int64_t), const char *name) {
    float *l = gt_fill(V);
    if (tweak) tweak(l, V);
    int64_t want = nn_ref_argmax(l, V);
    int32_t ring[NN_RING_SLOTS];
    for (int i = 0; i < NN_RING_SLOTS; i++) ring[i] = -7;
    uint32_t seq0 = 41;
    id<MTLBuffer> lb = gt_buf(l, (size_t)V * 4), rb = gt_buf(ring, sizeof ring), sb = gt_buf(&seq0, 4);
    nn_argmax_args args = { (int32_t)V, 5, 42 };
    nn_fc_t fc[1] = { { NN_FC_ARGMAX_MUTATE, 0, g_mutate } };
    gt_dispatch_t d = gt_begin(gt_pipeline("argmax", fc, g_mutate ? 1 : 0));
    [d.enc setBuffer:lb offset:0 atIndex:0];
    [d.enc setBuffer:rb offset:0 atIndex:1];
    [d.enc setBuffer:sb offset:0 atIndex:2];
    [d.enc setBytes:&args length:sizeof args atIndex:3];
    gt_run(d, 1, 1, NN_ARGMAX_TG);
    const int32_t *r = rb.contents;
    char nm[96];
    snprintf(nm, sizeof nm, "argmax %s V=%lld id", name, (long long)V);
    printf("%-40s %s  got=%d want=%lld\n", nm, r[5] == want ? "ok  " : "FAIL", r[5], (long long)want);
    if (r[5] != want) gt_fails++;
    int others = 1;
    for (int i = 0; i < NN_RING_SLOTS; i++) if (i != 5 && r[i] != -7) others = 0;
    gt_expect("argmax other ring slots untouched", others);
    gt_expect("argmax seq written", *(uint32_t *)sb.contents == 42);
    free(l);
}

static void ties(float *l, int64_t V) { (void)V; l[151000] = 5.0f; l[17] = 5.0f; }
static void ties_small(float *l, int64_t V) { l[V - 1] = 9.0f; l[0] = 9.0f; }
static void ties_cross(float *l, int64_t V) { (void)V; l[3072] = 7.0f; l[1040] = 7.0f; }
static void last_wins(float *l, int64_t V) { l[V - 1] = 100.0f; }
static void neg(float *l, int64_t V) { for (int64_t i = 0; i < V; i++) l[i] = -1000.0f - (float)i; }

int main(int argc, char **argv) {
    if (argc > 2 && strcmp(argv[1], "--mutate") == 0 && strcmp(argv[2], "tie") == 0) g_mutate = 1;
    gt_init();
    case_argmax(151936, ties, "tie 17/151000");
    case_argmax(151936, NULL, "random");
    case_argmax(151936, ties_cross, "tie 1040/3072");
    case_argmax(151936, last_wins, "last index");
    case_argmax(1000, ties_small, "tie 0/999");
    case_argmax(1000, neg, "all negative");
    case_argmax(1, NULL, "V=1");
    return gt_finish("t_argmax");
}
