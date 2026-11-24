/* prof - kernel-group boundaries for the GPU profiler (bench/profile, `make profile`). The graph and the
 * prefill mark where each group of dispatches starts. Only the profiler compiles them with NN_PROFILE;
 * without it the marks expand to nothing and the library's code is unchanged. ObjC (ARC). */
#ifndef NN_PROF_H
#define NN_PROF_H

enum {
    NN_PG_EMBED,      /* embed_gather + embed_norm */
    NN_PG_ATTN_RES,   /* attn_res (+ fused norm), rmsnorm_w */
    NN_PG_MSG,        /* message gates */
    NN_PG_PROJ,       /* q/k/v (+ dynamic conv) projections */
    NN_PG_ATTN,       /* attn_fused; prefill: qr_post_T, kv_post_T, attn_prefill, kv_commit */
    NN_PG_ATTN_SPLIT, /* qr_post, kv_post, attn_dec_qk/pv/out; prefill: global visits past 1024 keys */
    NN_PG_WO,         /* wo + attention conv */
    NN_PG_ROUTER,     /* router; prefill: router GEMM + route_T */
    NN_PG_MOE_GROUP,  /* prefill: moe_group */
    NN_PG_W13,        /* expert w13 + activation */
    NN_PG_W2,         /* expert w2 + weighted sum + MLP conv */
    NN_PG_UNEMBED,    /* final AttnRes is NN_PG_ATTN_RES; this is the unembedding + softcap */
    NN_PG_ARGMAX,
    NN_PG_COUNT
};

#ifdef NN_PROFILE
#import <Metal/Metal.h>

/* Ends e and returns a new serial compute encoder on cb whose start and end the profiler timestamps as
 * group g; returns e unchanged when profiling is off or e already is the encoder of group g. Bindings
 * do not carry over to the new encoder. */
id<MTLComputeCommandEncoder> nn_prof_group(id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> e, int g);
#define NN_PROF(cb, e, g) ((e) = nn_prof_group((cb), (e), (g)))
/* counts one dispatch of ps for the profiler's dispatch census */
void nn_prof_dispatch(id<MTLComputePipelineState> ps);
#else
#define NN_PROF(cb, e, g) ((void)0)
#endif

#endif /* NN_PROF_H */
