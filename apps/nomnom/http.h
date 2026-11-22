/* http - OpenAI-compatible HTTP/1.1 server over one engine slot, one
 * connection at a time. */
#ifndef NN_HTTP_H
#define NN_HTTP_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    const char *artifact;
    const char *host;
    int port;
    int64_t ctx;
} nn_serve_opts_t;

int nn_serve(const nn_serve_opts_t *o, char *err, size_t errsz);

#endif
