/* tests/test_batch.c - PR41 continuous-batching scheduler skeleton gates.
 *
 * Run: ./build/test_batch
 */
#include "batch.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails = 0, checks = 0;
static void chk(const char *name, int ok)
{
    printf("  %-58s %s\n", name, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
    checks++;
}

int main(void)
{
    nn_batch_t b;
    int rc;

    rc = nn_batch_init(&b, 0, 4, 64);
    chk("zero cap refused", rc == -1);
    rc = nn_batch_init(&b, 8, 0, 64);
    chk("zero max_batch refused", rc == -1);

    if (nn_batch_init(&b, 4, 2, 8) != 0) { printf("test_batch: init failed\n"); return 1; }
    chk("init ok", 1);

    int32_t tok[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    int rid = -1;
    chk("add req0 (len 8)", nn_batch_add(&b, tok, 8, &rid) == 0 && rid == 0);
    chk("add req1 (len 3)", nn_batch_add(&b, tok, 3, &rid) == 0 && rid == 1);
    /* cap is 4 */
    chk("add req2 (len 5)", nn_batch_add(&b, tok, 5, &rid) == 0 && rid == 2);
    chk("add req3 (len 2)", nn_batch_add(&b, tok, 2, &rid) == 0 && rid == 3);
    chk("add req4 overflow -> refused", nn_batch_add(&b, tok, 2, &rid) == -1);
    chk("len > max_seq_len refused", nn_batch_add(&b, tok, 9, &rid) == -1);

    /* schedule honors max_batch=2 */
    int32_t *outt = NULL;
    int n = 0;
    chk("schedule ok", nn_batch_schedule(&b, &outt, &n) == 0);
    chk("schedule returns <= max_batch", n == 2);

    chk("advance req0 ok", nn_batch_advance(&b, 0, 99) == 0);
    chk("req0 pos==9 (len 8 + 1 step)", b.reqs[0].pos == 9);
    /* one decode step at a time: after advancing, pos >= seq_len+1 -> done */
    chk("req0 done after 1 advance", b.reqs[0].done == 1);
    chk("advance done req refused", nn_batch_advance(&b, 0, 1) == -1);
    chk("advance unknown req refused", nn_batch_advance(&b, 99, 1) == -1);

    /* req1 still active */
    chk("req1 active", b.reqs[1].active == 1 && b.reqs[1].done == 0);
    chk("advance req1 ok", nn_batch_advance(&b, 1, 42) == 0);
    chk("req1 pos==4", b.reqs[1].pos == 4);

    nn_batch_free(&b);
    printf("test_batch: %d checks, %d FAILED\n", checks, fails);
    return fails ? 1 : 0;
}
