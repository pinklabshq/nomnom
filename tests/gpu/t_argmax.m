#include "gpu/gpu_test.h"

#define RING_SLOTS 8

/* shared by the cases: argmax must leave its counter zero for the next launch */
static id<MTLBuffer> part_buf;

static void case_argmax(int64_t V, void (*tweak)(float *, int64_t), const char *name) {
    float *l = gt_fill(V);
    if (tweak) tweak(l, V);
    int64_t want = nn_ref_argmax(l, V);
    int32_t ring[RING_SLOTS];
    for (int i = 0; i < RING_SLOTS; i++) ring[i] = -7;
    id<MTLBuffer> lb = gt_buf(l, (size_t)V * 4), rb = gt_buf(ring, sizeof ring);
    nn_argmax_args args = {(int32_t)V, 5};
    gt_dispatch_t d = gt_begin(gt_pipeline("argmax", NULL, 0));
    [d.enc setBuffer:lb offset:0 atIndex:NN_ARGMAX_BUF_LOGITS];
    [d.enc setBuffer:rb offset:0 atIndex:NN_ARGMAX_BUF_RING];
    [d.enc setBuffer:part_buf offset:0 atIndex:NN_ARGMAX_BUF_PART];
    [d.enc setBytes:&args length:sizeof args atIndex:NN_ARGMAX_BUF_ARGS];
    gt_run(d, NN_ARGMAX_TGS, 1, NN_ARGMAX_TG);
    const int32_t *r = rb.contents;
    char nm[96];
    snprintf(nm, sizeof nm, "argmax %s V=%lld id", name, (long long)V);
    printf("%-40s %s  got=%d want=%lld\n", nm, r[5] == want ? "ok  " : "FAIL", r[5], (long long)want);
    if (r[5] != want) gt_fails++;
    int others = 1;
    for (int i = 0; i < RING_SLOTS; i++)
        if (i != 5 && r[i] != -7) others = 0;
    gt_expect("argmax other ring slots untouched", others);
    gt_expect("argmax counter back to zero", ((const nn_argmax_part *)part_buf.contents)->done == 0);
    free(l);
}

static void ties(float *l, int64_t V) {
    (void)V;
    l[151000] = 5.0f;
    l[17] = 5.0f;
}
static void ties_small(float *l, int64_t V) {
    l[V - 1] = 9.0f;
    l[0] = 9.0f;
}
static void ties_cross(float *l, int64_t V) {
    (void)V;
    l[3072] = 7.0f;
    l[1040] = 7.0f;
}
static void last_wins(float *l, int64_t V) { l[V - 1] = 100.0f; }
static void neg(float *l, int64_t V) {
    for (int64_t i = 0; i < V; i++) l[i] = -1000.0f - (float)i;
}

int main(int argc, char **argv) {
    gt_init(argc, argv);
    part_buf = gt_buf(NULL, sizeof(nn_argmax_part));
    /* Inkling-2-Mini's vocabulary */
    case_argmax(200058, ties, "tie 17/151000");
    case_argmax(200058, NULL, "random");
    case_argmax(200058, ties_cross, "tie 1040/3072");
    case_argmax(200058, last_wins, "last index");
    case_argmax(1000, ties_small, "tie 0/999");
    case_argmax(1000, neg, "all negative");
    case_argmax(1, NULL, "V=1");
    /* fewer logits than slices: most threadgroups scan nothing */
    case_argmax(100, last_wins, "V=100 last index");
    return gt_finish("t_argmax");
}
