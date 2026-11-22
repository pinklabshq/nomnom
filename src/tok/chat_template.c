#include "tok/chat_template.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { char *p; size_t len, cap; } sbuf_t;

static int sb_put(sbuf_t *b, const char *s) {
    size_t sl = strlen(s);
    if (b->len + sl + 1 > b->cap) {
        size_t nc = b->cap ? b->cap : 1024;
        while (b->len + sl + 1 > nc) nc *= 2;
        char *np = realloc(b->p, nc);
        if (!np) return -1;
        b->p = np; b->cap = nc;
    }
    memcpy(b->p + b->len, s, sl + 1);
    b->len += sl;
    return 0;
}

static char *render_chatml(const nn_chat_msg_t *msgs, size_t n, int add_generation_prompt,
                           char *err, size_t errsz) {
    sbuf_t b = { NULL, 0, 0 };
    int rc = 0;
    size_t i = 0;
    if (n && strcmp(msgs[0].role, "system") == 0) {
        rc |= sb_put(&b, "<|im_start|>system\n");
        rc |= sb_put(&b, msgs[0].content);
        rc |= sb_put(&b, "<|im_end|>\n");
        i = 1;
    } else {
        rc |= sb_put(&b, "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n");
    }
    for (; i < n && rc == 0; i++) {
        const char *role = msgs[i].role;
        if (strcmp(role, "user") && strcmp(role, "assistant") && strcmp(role, "system")) {
            free(b.p);
            if (err && errsz) snprintf(err, errsz, "chatml: unsupported role '%s' at message %zu", role, i);
            return NULL;
        }
        rc |= sb_put(&b, "<|im_start|>");
        rc |= sb_put(&b, role);
        rc |= sb_put(&b, "\n");
        rc |= sb_put(&b, msgs[i].content);
        rc |= sb_put(&b, "<|im_end|>\n");
    }
    if (add_generation_prompt) rc |= sb_put(&b, "<|im_start|>assistant\n");
    if (rc) {
        free(b.p);
        if (err && errsz) snprintf(err, errsz, "chat render: out of memory");
        return NULL;
    }
    return b.p;
}

static const char *const template_names[] = { "chatml", "llama3", "llama2", "gemma", "phi3", "mistral" };

char *nn_chat_render_id(int tmpl, const nn_chat_msg_t *msgs, size_t n,
                        int add_generation_prompt, char *err, size_t errsz) {
    if (tmpl == NN_CHAT_CHATML) return render_chatml(msgs, n, add_generation_prompt, err, errsz);
    if (err && errsz) {
        if (tmpl >= 0 && (size_t)tmpl < sizeof template_names / sizeof template_names[0])
            snprintf(err, errsz, "chat template '%s' is not implemented", template_names[tmpl]);
        else
            snprintf(err, errsz, "unknown chat template id %d", tmpl);
    }
    return NULL;
}
