/* nnq — the .nnq v1 artifact reader/writer (Phase F0 interface freeze).
 *
 * Format (phase_c_plan.md §2, §7.1):
 *   magic "NNQ1" | JSON header | payloads (16 KiB aligned)
 * The JSON header holds, refuse-to-guess (contract #6):
 *   - model config (arch, dims, rope, eps...) — every required key present
 *     or nnq_open fails naming ALL missing keys;
 *   - the tensor table: name, role, class id, shape, offset (16 KiB
 *     aligned), byte length, receipt {mean_rel, worst_rel, worst_row},
 *     sha256 of payload, provenance {source file, tensor, dtype}.
 * Load = open + mmap + validate (< 0.5 s at 1.5B). No conversion, no
 * second copy, ever; CPU and GPU read the same bytes.
 */
#ifndef NN_ENGINE_NNQ_H
#define NN_ENGINE_NNQ_H

#include "tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NNQ_MAGIC "NNQ1"
#define NNQ_VERSION 1

/* Opaque opened artifact: the mapping + parsed header + tensor table. */
typedef struct nnq_file nnq_file_t;

/* Open, mmap(PROT_READ) and validate an artifact. Returns 0 and *out on
 * success; -1 with a diagnostic on stderr naming the refusal reason
 * (bad magic/version, missing config key(s), incomplete tensor set,
 * misaligned offset, truncated payload). Refuses — never guesses. */
int  nnq_open(const char *path, nnq_file_t **out);

/* Model-config lookup from the artifact header (string form). Returns
 * NULL when the key is absent — callers refuse, they do not default. */
const char *nnq_config(const nnq_file_t *f, const char *key);

/* Tensor lookup by checkpoint name. NULL when absent. */
const nn_tensor_t *nnq_tensor(const nnq_file_t *f, const char *name);

/* Number of tensors in the table; indexed access. */
int  nnq_tensor_count(const nnq_file_t *f);
const nn_tensor_t *nnq_tensor_at(const nnq_file_t *f, int idx);

/* Verify: re-hash every payload sha256, re-check alignment/sizes, print
 * the receipt table (per class: mean_rel, worst_rel, worst_row).
 * Returns 0 when the artifact matches its own receipts. */
int  nnq_verify(nnq_file_t *f);

/* madvise policy hook: WILLNEED (default) / SEQUENTIAL / NONE. The A/B
 * knob lives at open time, never inside the forward. */
int  nnq_madvise(nnq_file_t *f, int policy); /* NNQ_MADV_* below */

#define NNQ_MADV_WILLNEED   0
#define NNQ_MADV_SEQUENTIAL 1
#define NNQ_MADV_NONE       2

void nnq_close(nnq_file_t *f);

/* Integer model-config lookup; 0 / -1 (absent or not numeric). */
int  nnq_config_int(const nnq_file_t *f, const char *key, int64_t *out);

/* Architecture completeness against the artifact's own config: every
 * expected role present (embed, final_norm, per-layer norms/projections/
 * biases/experts, lm_head unless tied). Missing names ALL listed in err;
 * returns -1 when incomplete. Used by open and by 'nomnom verify'. */
int  nnq_check_tensor_set(const nnq_file_t *f, char *err, size_t errsz);

/* Last refusal reason from nnq_open (survives the failed call; used by
 * the CLI and by tests asserting WHICH field was refused). */
const char *nnq_last_error(void);

/* sha256 of a whole file (pack-determinism checks). */
int  nnq_hash_file(const char *path, uint8_t out[32]);

/* Base of the artifact mapping (file byte 0) — offset/alignment checks. */
const void *nnq_map(const nnq_file_t *f);

/* Shared primitives (used by the packer and by tests):
 * sha256 (FIPS 180-4), its hex form, and f32 -> f16 round-to-nearest-even
 * (the q4 class stores scale/bias f16 RNE). */
void nnq_sha256(const void *data, size_t len, uint8_t out[32]);
void nnq_sha256_hex(const uint8_t hash[32], char hex[65]);
uint16_t nnq_f32_to_f16(float f);

/* ---- writer (packer side, F1) ----------------------------------------
 * Deterministic: same inputs produce byte-identical artifacts (pack is
 * hashed in the gate). The packer quantizes with the SAME code the
 * runtime would use, measures the receipt per tensor, and refuses
 * dims that violate the class geometry. */
typedef struct nnq_writer nnq_writer_t;

typedef struct {
    const char *path;
    /* JSON, refuse-to-guess; consumed verbatim into the header. */
    const char *config_json;
    const char *policy_json;   /* may be NULL -> "{}"               */
    const char *source_json;   /* provenance object; may be NULL -> "null" */
} nnq_write_opts;

int  nnq_write_begin(nnq_writer_t **out, const nnq_write_opts *opts);
/* Append one tensor: quantized payload already in kernel layout.
 * receipt fields are measured by the caller (the packer's profiler). */
int  nnq_write_tensor(nnq_writer_t *w, const nn_tensor_t *t);
/* Finalize: table, sha256s, close. Returns 0 on success. */
int  nnq_write_end(nnq_writer_t *w);

#ifdef __cplusplus
}
#endif
#endif /* NN_ENGINE_NNQ_H */
