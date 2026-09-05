/* pack - .nnq v2 writer: HF safetensors and MLX-quantized checkpoints.
 *
 *   nn_pack_hf  <hf_dir> --bits {4,8} [--embed-bits {4,8,16}] -o out.nnq
 *   nn_pack_mlx <mlx_dir> -o out.nnq        (re-layout only, no re-quantization)
 *   nn_verify   file.nnq                    (sha256 + layout re-check)
 *
 * Determinism: fixed tensor order, content-addressed header fields, no
 * wall-clock in the header (created_utc = source config.json mtime).
 */
#ifndef NN_PACK_H
#define NN_PACK_H

#include <stddef.h>
#include <stdint.h>

/* ---- tokenizer blob (embedded in the artifact; see specs/nnq-artifact) ---
 * Little-endian, self-describing, loadable with zero JSON parsing:
 *   u32  magic 'TOK1'
 *   u32  version = 1
 *   u32  kind            0 = byte-level BPE, 1 = SentencePiece BPE
 *   u32  pre_tokenizer   0 = QWEN2, 1 = GPT2_BYTELEVEL, 2 = LLAMA3,
 *                        3 = SPM_METASPACE
 *   u32  byte_level      1 = GPT-2 byte<->unicode byte-level decoding
 *   u32  chat_template   0 = chatml, 1 = llama3, 2 = llama2, 3 = gemma,
 *                        4 = phi3, 5 = mistral
 *   i32  bos_id          -1 = none
 *   u32  n_eos; i32 eos[n_eos]
 *   u32  n_vocab         base vocab entries (ids 0..n_vocab-1)
 *   u32  n_merges
 *   u32  n_added
 *   u32  template_len    chat template text bytes (0 = none)
 *   u32  merges[n_merges]      pairs (u32 left, u32 right) of base ids
 *   u32  added[n_added]        (u32 id, u32 special, u32 arena_off, u32 len)
 *   u32  arena_len
 *   u8   template[template_len]
 *   u8   arena[arena_len]      n_vocab NUL-terminated strings in id order,
 *                              then added-token strings
 */
#define NN_TOK_BLOB_MAGIC 0x314b4f54u /* 'TOK1' little-endian */

typedef struct {
    uint32_t kind, pre_tokenizer, byte_level, chat_template;
    int32_t bos_id;
    int32_t eos_ids[8];
    uint32_t n_eos;
    uint32_t n_vocab, n_merges, n_added;
    const char *template_text;   /* NUL-terminated; NULL = none */
} nn_tok_blob_plan_t;

/* Build the binary blob for the plan. Returns malloc'd buffer, *len set.
 * vocab_strings: n_vocab NUL-terminated base token strings in id order.
 * added_*: parallel arrays of length n_added.
 * merges: n_merges pairs of base-vocab ids. */
uint8_t *nn_tok_blob_build(const nn_tok_blob_plan_t *plan,
                           const char *const *vocab_strings,
                           const uint32_t *added_ids, const uint32_t *added_special,
                           const char *const *added_strings,
                           const uint32_t *merge_left, const uint32_t *merge_right,
                           size_t *len);

/* ---- pack --------------------------------------------------------------- */

typedef struct {
    uint64_t total_bytes;
    uint32_t n_tensors;
} nn_pack_stats_t;

/* Pack a HF checkpoint dir (config.json + safetensors) into out_path.
 * bits: 4 or 8 for linear weights; embed_bits: 4, 8 or 16 (16 = F16 raw);
 * 0 embed_bits means "same as bits". */
int nn_pack_hf(const char *hf_dir, int bits, int embed_bits, const char *out_path,
               char *err, size_t errsz, nn_pack_stats_t *stats);

/* Import an MLX-quantized checkpoint (config.json quantization{} metadata):
 * region A bytes are copied verbatim, scales/biases widened to binary16. */
int nn_pack_mlx(const char *mlx_dir, const char *out_path,
                char *err, size_t errsz, nn_pack_stats_t *stats);

/* verify: sha256 of every payload, alignment, bounds, class layout. */
int nn_pack_verify(const char *path, char *err, size_t errsz);

#endif /* NN_PACK_H */
