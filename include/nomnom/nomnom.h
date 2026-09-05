/* nomnom - GPU-primary Metal inference engine for Apple Silicon.
 *
 * One mmap'd .nnq v2 artifact, one command buffer per decode token,
 * the CPU's only per-token work is sampling.
 *
 * The full public API (nn_model_open, nn_ctx_new, nn_prefill, nn_decode_step,
 * nn_sample, nn_tokenize/detokenize, nn_stream_generate) lands with the
 * executor; version constant and common types live here from M1.
 */
#ifndef NOMNOM_H
#define NOMNOM_H

#include <stddef.h>
#include <stdint.h>

#define NOMNOM_VERSION "2.0.0"

#endif /* NOMNOM_H */
