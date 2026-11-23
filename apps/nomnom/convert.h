#ifndef NN_CONVERT_H
#define NN_CONVERT_H

/* nomnom convert <hf_dir> -o <out.nnq> [--quant q4|native] [--threads N]
 * q4 (default): dense GEMV weights and the MXFP8 expert layers become NVFP4, the unembedding
 * MXFP8; native keeps the checkpoint's encodings. */
int cmd_convert(int argc, char **argv);

#endif
