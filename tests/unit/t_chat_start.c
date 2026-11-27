/* t_chat_start - `nomnom chat` starts a turn's prompt from whichever of the live context and the
 * snapshot context holds the longer prefix of it (the live one on a tie), else from a reset context. */
#include <stdio.h>

#include "../apps/nomnom/cli.h"

#include "check.h"

static int is(const chat_start_choice_t got, chat_start_t kind, size_t reused) {
    return got.kind == kind && got.reused == reused;
}

int main(void) {
    const int32_t ids[] = {1, 2, 3, 4, 5, 6};
    const int32_t held2[] = {1, 2};
    const int32_t held3[] = {1, 2, 3};
    const int32_t snap4[] = {1, 2, 3, 4};
    const int32_t diverge[] = {1, 2, 9, 4};

    CHECK(is(chat_start_choice(NULL, 0, NULL, 0, ids, 0), CHAT_START_RESET, 0),
          "empty history and empty prompt start from a reset");
    CHECK(is(chat_start_choice(NULL, 0, NULL, 0, ids, 6), CHAT_START_RESET, 0),
          "empty history and no snapshot start from a reset");
    {
        const int32_t empty[] = {0};
        CHECK(is(chat_start_choice(empty, 0, NULL, 0, ids, 6), CHAT_START_HELD, 0),
              "an empty live context needs no reset");
        CHECK(is(chat_start_choice(empty, 0, snap4, 4, ids, 6), CHAT_START_SNAP, 4),
              "a snapshot holding more of the prompt wins over an empty live context");
    }

    CHECK(is(chat_start_choice(held2, 2, NULL, 0, ids, 6), CHAT_START_HELD, 2),
          "the live context holds the prompt's first 2 ids");
    CHECK(is(chat_start_choice(ids, 6, NULL, 0, ids, 6), CHAT_START_HELD, 6),
          "the live context holds the whole prompt");
    CHECK(is(chat_start_choice(held2, 2, snap4, 4, ids, 6), CHAT_START_SNAP, 4),
          "the snapshot wins when it holds a longer prefix");
    CHECK(is(chat_start_choice(snap4, 4, snap4, 4, ids, 6), CHAT_START_HELD, 4),
          "the live context wins a tie: it needs no copy");
    CHECK(is(chat_start_choice(held3, 3, snap4, 4, (const int32_t[]){1, 2, 3}, 3), CHAT_START_HELD, 3),
          "a live prefix that is the whole prompt still runs nothing");
    CHECK(is(chat_start_choice(ids, 6, NULL, 0, held3, 3), CHAT_START_RESET, 0),
          "a live context longer than the prompt starts from a reset");
    CHECK(is(chat_start_choice(diverge, 4, NULL, 0, ids, 6), CHAT_START_RESET, 0),
          "a live context that diverges in the middle starts from a reset");

    CHECK(is(chat_start_choice(diverge, 4, held2, 2, ids, 6), CHAT_START_SNAP, 2),
          "a divergent live context falls back to a snapshot prefix");
    CHECK(is(chat_start_choice(NULL, 0, snap4, 4, ids, 6), CHAT_START_SNAP, 4),
          "an unreadable live context falls back to a snapshot prefix");
    CHECK(is(chat_start_choice(diverge, 4, (const int32_t[]){1, 2, 3, 4, 5}, 5, ids, 6), CHAT_START_SNAP, 5),
          "a snapshot one prompt token short still leaves that token to run");
    CHECK(is(chat_start_choice(diverge, 4, ids, 6, ids, 6), CHAT_START_SNAP, 6),
          "a snapshot holding the whole prompt is used: its copy carries the logits");
    CHECK(is(chat_start_choice(diverge, 4, ids, 6, ids, 5), CHAT_START_RESET, 0),
          "a snapshot longer than the prompt starts from a reset");
    CHECK(is(chat_start_choice(diverge, 4, (const int32_t[]){1, 2, 9}, 3, ids, 6), CHAT_START_RESET, 0),
          "a snapshot that diverges in the middle starts from a reset");
    CHECK(is(chat_start_choice(diverge, 4, (const int32_t[]){0}, 0, ids, 6), CHAT_START_RESET, 0),
          "an empty snapshot starts from a reset");

    CHECK(is(chat_start_choice(NULL, 0, snap4, 4, NULL, 0), CHAT_START_RESET, 0),
          "an empty prompt with no history starts from a reset");
    {
        const int32_t empty[] = {0};
        CHECK(is(chat_start_choice(empty, 0, snap4, 4, NULL, 0), CHAT_START_HELD, 0),
              "an empty live context holds an empty prompt");
    }
    printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
