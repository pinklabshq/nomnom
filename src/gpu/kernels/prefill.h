/* Shared by the prefill kernels (abi.h, "prefill"): one function constant names the kernel that
 * plants its bug for tests. */
#ifndef NN_KERNELS_PREFILL_H
#define NN_KERNELS_PREFILL_H

#include "gpu/kernels/common.h"

constant int fc_pf_mutate [[function_constant(NN_FC_PF_MUTATE)]];
constant int pf_mutate = is_function_constant_defined(fc_pf_mutate) ? fc_pf_mutate : NN_PFM_NONE;

#endif
