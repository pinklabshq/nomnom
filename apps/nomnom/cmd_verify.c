#include <stdio.h>

#include "cli.h"
#include "format/nnq.h"

int cmd_verify(int argc, char **argv) {
    if (argc < 1) { fprintf(stderr, "usage: nomnom verify <file.nnq>\n"); return 2; }
    char err[4096] = {0};
    nnq_file_t *f = NULL;
    if (nnq_open(&f, argv[0], err, sizeof err) != 0) { fprintf(stderr, "verify FAILED: %s\n", err); return 1; }
    const int rc = nnq_verify_sha256(f, err, sizeof err);
    nnq_close(f);
    if (rc != 0) { fprintf(stderr, "verify FAILED: %s\n", err); return 1; }
    printf("verify ok: %s\n", argv[0]);
    return 0;
}
