/* pack — the packer driver: oracle dir -> .nnq artifact (Phase F1).
 *
 * "nomnom pack <oracle-dir> --class <policy.json> <out.nnq>" (plan SS2):
 * quantizes with the SAME math the runtime kernels use (deterministic,
 * portable C — no NEON here, the bits must be identical on Linux),
 * measures the receipt per tensor (per-sampled-row relative error of
 * the packed representation vs the source bf16, the nn_quant_profile
 * metric), and refuses anything it cannot represent exactly as
 * specified — naming the dims.
 */
#ifndef NN_ENGINE_PACK_H
#define NN_ENGINE_PACK_H

#include "nnq.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Roles the packer knows (from the oracle naming scheme). A tensor
 * outside these roles is a refusal, not a guess. */
typedef enum {
    NN_ROLE_EMBED = 0, NN_ROLE_NORM, NN_ROLE_BIAS,
    NN_ROLE_Q, NN_ROLE_K, NN_ROLE_V, NN_ROLE_O,
    NN_ROLE_W1, NN_ROLE_W2, NN_ROLE_W3,
    NN_ROLE_LM_HEAD,
    NN_ROLE_COUNT
} nn_role_t;

extern const char *nn_role_names[NN_ROLE_COUNT];

/* Pack: read <oracle_dir>/oracle.safetensors + oracle_cfg.json, apply
 * the class policy, write the artifact. Deterministic: the same dir +
 * policy produce byte-identical output. Returns 0 / -1 with err. */
int nnq_pack_dir(const char *oracle_dir, const char *policy_path,
                 const char *out_path, char *err, size_t errsz);

/* Verify a file on disk (CLI 'nomnom verify'): opens, checks the
 * tensor set, re-hashes payloads, prints the receipt table. */
int nnq_verify_path(const char *path, char *err, size_t errsz);

#ifdef __cplusplus
}
#endif
#endif /* NN_ENGINE_PACK_H */
