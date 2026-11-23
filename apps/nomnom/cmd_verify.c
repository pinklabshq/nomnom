#include <stdio.h>

#include "cli.h"
#include "format/nnq.h"

int cmd_verify(int argc, char **argv) {
    if (argc != 1) {
        fprintf(stderr, "usage: nomnom verify <file.nnq>\n");
        return 2;
    }
    char err[4096] = {0};
    nnq_file_t *f = NULL;
    const double t0 = now_s();
    if (nnq_open(&f, argv[0], err, sizeof err) != NN_OK) {
        fprintf(stderr, "verify FAILED: %s\n", err);
        return 1;
    }
    const int rc = nnq_verify_sha256(f, 0, err, sizeof err);
    if (rc != NN_OK) {
        nnq_close(f);
        fprintf(stderr, "verify FAILED: %s: %s\n", argv[0], err);
        return 1;
    }
    int nv = 0;
    for (int l = 0; l < f->cfg.num_hidden_layers; l++) nv += nnq_experts(f, l)->format == NNQ_NVFP4;
    uint64_t hashed = 0;
    for (int i = 0; i < f->n_regions; i++) hashed += f->regions[i].nbytes;
    printf("verify ok: %s: quant %s, %d tensors, %lld expert layers (%d nvfp4, %lld mxfp8), %d regions, %.2f GB "
           "hashed, %.2f GB file, %.1f s\n",
           argv[0], f->quant == NNQ_QUANT_Q4 ? "q4" : "native", f->n_tensors, (long long)f->cfg.num_hidden_layers, nv,
           (long long)f->cfg.num_hidden_layers - nv, f->n_regions, hashed / 1e9, f->size / 1e9, now_s() - t0);
    nnq_close(f);
    return 0;
}
