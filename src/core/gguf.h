/* Minimal GGUF parser and dequantizer.
 *
 * Reads the GGUF header, tensor info, and key/value metadata. Provides
 * dequantization for the common llama.cpp block types into f32 buffers.
 * Unsupported quant types return -1 so callers can fall back.
 */
#ifndef NN_GGUF_H
#define NN_GGUF_H

#include <stddef.h>
#include <stdint.h>

typedef enum {
    NN_GGML_F32  = 0,
    NN_GGML_F16  = 1,
    NN_GGML_Q4_0 = 2,
    NN_GGML_Q5_0 = 4,
    NN_GGML_Q8_0 = 8,
    NN_GGML_Q2_K = 14,
    NN_GGML_Q3_K = 15,
    NN_GGML_Q4_K = 16,
    NN_GGML_Q5_K = 17,
    NN_GGML_Q6_K = 18,
    NN_GGML_Q8_K = 19,
    /* non-linear IQ quants (classic gguf type bytes, stable) */
    NN_GGML_IQ2_XXS = 20,
    NN_GGML_IQ2_XS  = 21,
    NN_GGML_IQ3_XXS = 22,
    NN_GGML_IQ1_S   = 23,
    NN_GGML_IQ4_NL  = 24,
    NN_GGML_IQ3_S   = 25,
    NN_GGML_IQ3_M   = 26,
    NN_GGML_IQ4_XS  = 27,
    NN_GGML_IQ3_XS  = 28,
    NN_GGML_IQ2_S   = 29,
    NN_GGML_IQ1_M   = 30
} nn_ggml_type_t;

typedef struct nn_gguf_tensor nn_gguf_tensor_t;
struct nn_gguf_tensor {
    char             name[128];
    uint32_t         n_dims;
    uint64_t         dim[4];
    uint32_t         type;
    uint64_t         offset;
    size_t           size;
    const uint8_t   *data;    /* pointer into mapped/file buffer */
    nn_gguf_tensor_t *next;
};

typedef struct {
    uint32_t      version;
    uint64_t      n_tensors;
    uint64_t      n_kv;
    size_t        data_offset;
    const uint8_t *base;
    size_t         base_len;
    nn_gguf_tensor_t *tensors;
} nn_gguf_t;

int  nn_gguf_open(nn_gguf_t *g, const uint8_t *data, size_t len);
void nn_gguf_close(nn_gguf_t *g);

nn_gguf_tensor_t *nn_gguf_find(nn_gguf_t *g, const char *name);

/* Dequantize an entire tensor into a caller-provided f32 buffer (nelem floats). */
int nn_gguf_dequant_tensor(const nn_gguf_tensor_t *t, float *out, size_t out_n);

#endif /* NN_GGUF_H */
