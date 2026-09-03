/* Backend registry and dispatch.
 *
 * The public kernels (nn_matmul_bf16, nn_backend(), ...) now dispatch through
 * a selected backend. The CPU-exact backend is always available. On macOS
 * the Accelerate backend is also registered and used by default.
 */
#include "nomnom/nomnom.h"
#include "backend.h"
#include "metal.h"
#include "mac_accel.h"

#include <stdlib.h>
#include <string.h>

#define NN_BACKEND_MAX 8

static const nn_backend_t *g_registry[NN_BACKEND_MAX];
static int g_nbackends = 0;
static const nn_backend_t *g_current = NULL;
static int g_initialized = 0;

/* ---- CPU-exact backend ------------------------------------------------ */

static int cpu_matmul_bf16(float *y, const float *x, const uint16_t *W,
                           int in, int out) {
#if defined(__aarch64__) || defined(_M_ARM64)
    nn_matmul_bf16_neon(y, x, W, in, out);
#else
    nn_matmul_bf16_scalar(y, x, W, in, out);
#endif
    return 0;
}

static int cpu_matmul_f32(float *y, const float *x, const float *Wf,
                          int in, int out) {
    /* Prefer the Accelerate stub/function if it is real (macOS); on Linux
     * the stub returns -1 and the caller must fall back. */
    return nn_matmul_bf16_mac_cached(y, x, Wf, in, out);
}

static int cpu_matmul_f32_T(float *Y, const float *X, const float *Wf,
                            int in, int out, int T) {
    return nn_matmul_bf16_mac_cached_T(Y, X, Wf, in, out, T);
}

static int cpu_available(void) { return 1; }

static const nn_backend_t g_cpu_backend = {
    .name         = "cpu",
    .available    = cpu_available,
    .matmul_bf16  = cpu_matmul_bf16,
    .matmul_f32   = cpu_matmul_f32,
    .matmul_f32_T = cpu_matmul_f32_T,
    .rmsnorm      = NULL,
    .softmax      = NULL,
    .rope         = NULL,
    .q8_gemv      = NULL,
};

/* ---- macOS Accelerate backend ----------------------------------------- */

#if defined(__APPLE__)
static int accel_matmul_bf16(float *y, const float *x, const uint16_t *W,
                             int in, int out) {
    return nn_matmul_bf16_mac(y, x, W, in, out);
}
static int accel_matmul_f32(float *y, const float *x, const float *Wf,
                            int in, int out) {
    return nn_matmul_bf16_mac_cached(y, x, Wf, in, out);
}
static int accel_matmul_f32_T(float *Y, const float *X, const float *Wf,
                              int in, int out, int T) {
    return nn_matmul_bf16_mac_cached_T(Y, X, Wf, in, out, T);
}
static int accel_available(void) { return 1; }

static const nn_backend_t g_accel_backend = {
    .name         = "accelerate",
    .available    = accel_available,
    .matmul_bf16  = accel_matmul_bf16,
    .matmul_f32   = accel_matmul_f32,
    .matmul_f32_T = accel_matmul_f32_T,
    .rmsnorm      = NULL,
    .softmax      = NULL,
    .rope         = NULL,
    .q8_gemv      = NULL,
};
#else
/* Non-Apple builds: Accelerate is not available. */
#define g_accel_backend g_cpu_backend
#endif

/* ---- registry --------------------------------------------------------- */

static void nn_backend_init_once(void) {
    if (g_initialized) return;
    g_initialized = 1;

    g_registry[g_nbackends++] = &g_cpu_backend;
#if defined(__APPLE__)
    g_registry[g_nbackends++] = &g_accel_backend;
#endif
    /* The Metal backend, if compiled, registers itself here. */
    nn_metal_backend_register();

    /* Default: accelerate on macOS, cpu elsewhere, unless overridden. */
    const char *want = getenv("NN_BACKEND");
    if (want && *want) {
        (void)nn_backend_select(want);
    } else {
#if defined(__APPLE__)
        g_current = &g_accel_backend;
#else
        g_current = &g_cpu_backend;
#endif
    }
}

int nn_backend_register(const nn_backend_t *b) {
    if (!b || !b->name || !*b->name) return -1;
    if (g_nbackends >= NN_BACKEND_MAX) return -1;
    /* Disallow duplicates. */
    for (int i = 0; i < g_nbackends; i++)
        if (strcmp(g_registry[i]->name, b->name) == 0) return -1;
    g_registry[g_nbackends++] = b;
    return 0;
}

const nn_backend_t *nn_backend_get(const char *name) {
    nn_backend_init_once();
    if (!name) return NULL;
    for (int i = 0; i < g_nbackends; i++)
        if (strcmp(g_registry[i]->name, name) == 0) return g_registry[i];
    return NULL;
}

const nn_backend_t *nn_backend_current(void) {
    nn_backend_init_once();
    return g_current;
}

int nn_backend_select(const char *name) {
    const nn_backend_t *b = nn_backend_get(name);
    if (!b) return -1;
    if (b->available && !b->available()) return -1;
    g_current = b;
    return 0;
}

const char *nn_backend_name(void) {
    const nn_backend_t *b = nn_backend_current();
    return b ? b->name : "none";
}

/* ---- public dispatch -------------------------------------------------- */

int nn_backend_matmul_bf16(float *y, const float *x, const uint16_t *W,
                           int in, int out) {
    const nn_backend_t *b = nn_backend_current();
    if (b && b->matmul_bf16) {
        int rc = b->matmul_bf16(y, x, W, in, out);
        if (rc == 0) return 0;
    }
    return g_cpu_backend.matmul_bf16(y, x, W, in, out);
}

int nn_backend_matmul_f32(float *y, const float *x, const float *Wf,
                          int in, int out) {
    const nn_backend_t *b = nn_backend_current();
    if (b && b->matmul_f32) {
        int rc = b->matmul_f32(y, x, Wf, in, out);
        if (rc == 0) return 0;
    }
    return g_cpu_backend.matmul_f32(y, x, Wf, in, out);
}

int nn_backend_matmul_f32_T(float *Y, const float *X, const float *Wf,
                            int in, int out, int T) {
    const nn_backend_t *b = nn_backend_current();
    if (b && b->matmul_f32_T) {
        int rc = b->matmul_f32_T(Y, X, Wf, in, out, T);
        if (rc == 0) return 0;
    }
    return g_cpu_backend.matmul_f32_T(Y, X, Wf, in, out, T);
}

int nn_backend_matmul_bf16_T(float *Y, const float *X, const uint16_t *W,
                             int in, int out, int T) {
    const nn_backend_t *b = nn_backend_current();
    if (b && b->matmul_bf16_T) return b->matmul_bf16_T(Y, X, W, in, out, T);
    return -1;
}

int nn_backend_gemm_bf16_T_begin(float *Y, int ldy, const float *X,
                                 const uint16_t *W, int in, int out, int T,
                                 void *handle) {
    const nn_backend_t *b = nn_backend_current();
    if (b && b->gemm_bf16_T_begin && b->gemm_bf16_T_end)
        return b->gemm_bf16_T_begin(Y, ldy, X, W, in, out, T, handle);
    return -1;
}

int nn_backend_gemm_bf16_T_end(void *handle) {
    const nn_backend_t *b = nn_backend_current();
    if (b && b->gemm_bf16_T_end) return b->gemm_bf16_T_end(handle);
    return -1;
}

int nn_backend_rmsnorm(float *out, const float *x, const float *w,
                       int n, float eps) {
    const nn_backend_t *b = nn_backend_current();
    if (b && b->rmsnorm) {
        int rc = b->rmsnorm(out, x, w, n, eps);
        if (rc == 0) return 0;
    }
    nn_rmsnorm(out, x, w, n, eps);
    return 0;
}

int nn_backend_softmax(float *s, int n) {
    const nn_backend_t *b = nn_backend_current();
    if (b && b->softmax) {
        int rc = b->softmax(s, n);
        if (rc == 0) return 0;
    }
    /* No public scalar softmax; leave for future integration. */
    return -1;
}

int nn_backend_rope(float *v, int pos, int hd, int n_heads, float theta) {
    const nn_backend_t *b = nn_backend_current();
    if (b && b->rope) {
        int rc = b->rope(v, pos, hd, n_heads, theta);
        if (rc == 0) return 0;
    }
    return -1;
}

/* ---- legacy public API ------------------------------------------------- */

int nn_has_neon(void) {
#if defined(__aarch64__) || defined(_M_ARM64)
    return 1;
#else
    return 0;
#endif
}

const char *nn_backend(void) { return nn_backend_name(); }

void nn_matmul_bf16(float *y, const float *x, const uint16_t *W,
                    int in, int out) {
    /* Public legacy API: the CPU-exact path is the reference/authority. */
    (void)g_cpu_backend.matmul_bf16(y, x, W, in, out);
}
