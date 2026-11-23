/* ref_prefill - the reference for the one prefill kernel with no per-token counterpart: the
 * expert-token grouping (docs/inkling2.md §3.4, §3.6). The other prefill kernels are checked
 * against ref_kernels, ref_quant and ref_attn token by token. */
#ifndef NN_REF_PREFILL_H
#define NN_REF_PREFILL_H

#include <stdint.h>

/* expert lists of entries p = t k + j: off [E + 1], list [T k] (token order within an expert) */
void nn_ref_moe_group(const int32_t *ids, int T, int k, int E, int32_t *off, int32_t *list);

#endif /* NN_REF_PREFILL_H */
