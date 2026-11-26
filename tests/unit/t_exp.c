/* t_exp - the experiment knob parser reads NOMNOM_EXP_* variables into typed fields in table order and
 * refuses every unknown, malformed or out-of-range setting. */
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "model/exp.h"

#include "check.h"

extern char **environ;

typedef struct {
    int k;
    float tau;
} knobs_t;

static const nn_exp_knob_t table[] = {
    {"K", NN_EXP_INT, offsetof(knobs_t, k), 1, 8},
    {"TAU", NN_EXP_FLOAT, offsetof(knobs_t, tau), 0, 1},
    {0},
};

static int any_exp_var(void) {
    for (char **e = environ; e && *e; e++)
        if (strncmp(*e, "NOMNOM_EXP_", 11) == 0) return 1;
    return 0;
}

#define REJECT(envp, var, what)                                                                                        \
    do {                                                                                                               \
        knobs_t d = {99, -1.5f};                                                                                       \
        char desc[256] = "x";                                                                                          \
        char err[256] = "";                                                                                            \
        CHECK(nn_exp_parse(envp, table, &d, desc, sizeof desc, err, sizeof err) == -1 && err[0] != '\0' &&             \
                  strstr(err, var) != NULL,                                                                            \
              what);                                                                                                   \
    } while (0)

int main(void) {
    {
        const char *const envp[] = {"PATH=/bin", "NOMNOM_EXPX=1", "NOMNOM_EX=1", NULL};
        knobs_t d = {99, -1.5f};
        char desc[256] = "x";
        char err[256] = "";
        CHECK(nn_exp_parse(envp, table, &d, desc, sizeof desc, err, sizeof err) == 0 && desc[0] == '\0' && d.k == 99 &&
                  d.tau == -1.5f,
              "non-experiment variables are ignored and dst is untouched");
    }
    {
        const char *const envp[] = {"NOMNOM_EXP_K=6", NULL};
        knobs_t d = {0, 0};
        char desc[256] = "";
        char err[256] = "";
        CHECK(nn_exp_parse(envp, table, &d, desc, sizeof desc, err, sizeof err) == 1 && d.k == 6 &&
                  strcmp(desc, "K=6") == 0,
              "one integer knob is parsed and listed");
    }
    {
        const char *const envp[] = {"NOMNOM_EXP_TAU=0.25", "NOMNOM_EXP_K=6", NULL};
        knobs_t d = {0, 0};
        char desc[256] = "";
        char err[256] = "";
        CHECK(nn_exp_parse(envp, table, &d, desc, sizeof desc, err, sizeof err) == 2 && d.k == 6 && d.tau == 0.25f &&
                  strcmp(desc, "K=6 TAU=0.25") == 0,
              "desc lists knobs in table order regardless of environment order");
    }

    REJECT(((const char *const[]){"NOMNOM_EXP_KK=1", NULL}), "NOMNOM_EXP_KK", "an unknown knob is refused");
    REJECT(((const char *const[]){"NOMNOM_EXP_k=1", NULL}), "NOMNOM_EXP_k", "names are case-sensitive");
    REJECT(((const char *const[]){"NOMNOM_EXP_K=", NULL}), "NOMNOM_EXP_K", "an empty value is refused");
    REJECT(((const char *const[]){"NOMNOM_EXP_K", NULL}), "NOMNOM_EXP_K", "a missing '=' is refused");
    REJECT(((const char *const[]){"NOMNOM_EXP_=1", NULL}), "NOMNOM_EXP_", "an empty name is refused");
    REJECT(((const char *const[]){"NOMNOM_EXP_K=6x", NULL}), "NOMNOM_EXP_K", "trailing junk is refused");
    REJECT(((const char *const[]){"NOMNOM_EXP_K=6.5", NULL}), "NOMNOM_EXP_K", "a float is refused for an int knob");
    REJECT(((const char *const[]){"NOMNOM_EXP_K=9", NULL}), "NOMNOM_EXP_K", "a value above the range is refused");
    REJECT(((const char *const[]){"NOMNOM_EXP_K=0", NULL}), "NOMNOM_EXP_K", "a value below the range is refused");
    REJECT(((const char *const[]){"NOMNOM_EXP_TAU=1.5", NULL}), "NOMNOM_EXP_TAU", "a float above the range is refused");
    REJECT(((const char *const[]){"NOMNOM_EXP_TAU=inf", NULL}), "NOMNOM_EXP_TAU", "an infinite float is refused");
    REJECT(((const char *const[]){"NOMNOM_EXP_TAU=nan", NULL}), "NOMNOM_EXP_TAU", "a NaN is refused");
    REJECT(((const char *const[]){"NOMNOM_EXP_K=2", "NOMNOM_EXP_K=2", NULL}), "NOMNOM_EXP_K",
           "a knob set twice is refused");

    {
        const char *const envp[] = {"NOMNOM_EXP_K=6", NULL};
        knobs_t d = {0, 0};
        char desc[4] = "xxx";
        char err[256] = "";
        CHECK(nn_exp_parse(envp, table, &d, desc, 3, err, sizeof err) == -1 && err[0] != '\0' &&
                  strstr(err, "NOMNOM_EXP_K") != NULL,
              "a desc that does not fit is refused");
        CHECK(nn_exp_parse(envp, table, &d, desc, sizeof desc, err, sizeof err) == 1 && !strcmp(desc, "K=6"),
              "a desc that fits exactly is accepted");
    }
    {
        static const nn_exp_knob_t none[] = {{0}};
        const char *const envp[] = {"NOMNOM_EXP_K=1", NULL};
        knobs_t d = {0, 0};
        char desc[16] = "";
        char err[128] = "";
        CHECK(nn_exp_parse(envp, none, &d, desc, sizeof desc, err, sizeof err) == -1 &&
                  strstr(err, "NOMNOM_EXP_K") != NULL,
              "an unknown name fails against an empty table");
    }

    {
        nn_exp_t out;
        char err[256] = "";
        if (!any_exp_var()) {
            CHECK(nn_exp_load(&out, err, sizeof err) == 0 && out.desc[0] == '\0' && out.spec == 0 && out.spec_w == 16 &&
                      out.spec_min == 0.5f,
                  "load with no experiment set succeeds with speculative decoding off");
            CHECK(setenv("NOMNOM_EXP_SPEC", "1", 1) == 0 && setenv("NOMNOM_EXP_SPEC_W", "3", 1) == 0 &&
                      setenv("NOMNOM_EXP_SPEC_MIN", "1.5", 1) == 0,
                  "the speculative knobs can be set");
            CHECK(nn_exp_load(&out, err, sizeof err) == 0 && out.spec == 1 && out.spec_w == 3 && out.spec_min == 1.5f &&
                      strcmp(out.desc, "SPEC=1 SPEC_W=3 SPEC_MIN=1.5") == 0,
                  "load reads the speculative knobs in table order");
            CHECK(unsetenv("NOMNOM_EXP_SPEC_MIN") == 0 && setenv("NOMNOM_EXP_SPEC_W", "17", 1) == 0,
                  "SPEC_W can be set above its range");
            CHECK(nn_exp_load(&out, err, sizeof err) == -1 && strstr(err, "NOMNOM_EXP_SPEC_W") != NULL,
                  "load refuses SPEC_W above 16");
            CHECK(unsetenv("NOMNOM_EXP_SPEC") == 0 && unsetenv("NOMNOM_EXP_SPEC_W") == 0 &&
                      unsetenv("NOMNOM_EXP_SPEC_MIN") == 0,
                  "the speculative knobs can be unset");
            CHECK(setenv("NOMNOM_EXP_ATTN_COOP", "2", 1) == 0, "ATTN_COOP can be set");
            CHECK(nn_exp_load(&out, err, sizeof err) == 0 && out.attn_coop == 2 &&
                      strcmp(out.desc, "ATTN_COOP=2") == 0,
                  "load reads ATTN_COOP");
            CHECK(setenv("NOMNOM_EXP_ATTN_COOP", "1", 1) == 0, "ATTN_COOP 1 can be set");
            CHECK(nn_exp_load(&out, err, sizeof err) == -1 && strstr(err, "NOMNOM_EXP_ATTN_COOP") != NULL,
                  "load refuses ATTN_COOP 1");
            CHECK(unsetenv("NOMNOM_EXP_ATTN_COOP") == 0, "ATTN_COOP can be unset");
        }
        CHECK(setenv("NOMNOM_EXP_NOPE", "1", 1) == 0, "NOMNOM_EXP_NOPE can be set");
        CHECK(nn_exp_load(&out, err, sizeof err) == -1 && strstr(err, "NOMNOM_EXP_NOPE") != NULL,
              "load refuses an unknown experiment");
        CHECK(unsetenv("NOMNOM_EXP_NOPE") == 0, "NOMNOM_EXP_NOPE can be unset");
    }

    printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
