/* http - minimal HTTP/1.1 server with keep-alive, SSE streaming, and a FIFO
 * request queue over one engine slot. */
#ifndef NN_HTTP_H
#define NN_HTTP_H

#include <stddef.h>
#include <stdint.h>

typedef struct nn_http_server nn_http_server_t;

typedef struct {
    const char *artifact;
    const char *host;
    int port;
    int slots;
    int64_t ctx;
} nn_serve_opts_t;

int nn_serve(const nn_serve_opts_t *o, char *err, size_t errsz);

#endif
