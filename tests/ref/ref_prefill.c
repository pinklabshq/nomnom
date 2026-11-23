#include "ref/ref_prefill.h"

void nn_ref_moe_group(const int32_t *ids, int T, int k, int E, int32_t *off, int32_t *list) {
    int32_t n = 0;
    for (int e = 0; e < E; e++) {
        off[e] = n;
        for (int p = 0; p < T * k; p++)
            if (ids[p] == e) list[n++] = p;
    }
    off[E] = n;
}
