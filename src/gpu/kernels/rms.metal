#include "common.h"

constant bool fc_rms_skip_resid [[function_constant(NN_FC_RMS_SKIP_RESID)]];
constant bool fc_rms_gp1 [[function_constant(NN_FC_RMS_GAMMA_PLUS_ONE)]];
constant int fc_rms_out [[function_constant(NN_FC_RMS_OUT)]];
constant int fc_rms_mutate_v [[function_constant(NN_FC_RMS_MUTATE)]];
constant int fc_rms_mutate = is_function_constant_defined(fc_rms_mutate_v) ? fc_rms_mutate_v : 0;

kernel void resid_rms(
    device const float *y [[buffer(0)]],
    device float *x [[buffer(1)]],
    device const float *gamma [[buffer(2)]],
    device void *xn [[buffer(3)]],
    constant nn_rms_args &args [[buffer(4)]],
    uint ti [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint t [[threadgroup_position_in_grid]]) {
    const int H = args.H;
    const int64_t row = (int64_t)t * args.ldx;
    device float *xr = x + row;
    device const float *yr = y + row;
    float ss = 0;
    for (uint k = ti; k < (uint)H; k += tpg) {
        float v = xr[k];
        if (!fc_rms_skip_resid) { v += yr[k]; xr[k] = v; }
        ss += v * v;
    }
    threadgroup float sh[NN_RMS_TG];
    sh[ti] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg / 2; s > 0; s /= 2) {
        if (ti < s) sh[ti] += sh[ti + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = fc_rms_mutate == 1 ? rsqrt(sh[0] / (float)H) + args.eps
                                   : rsqrt(sh[0] / (float)H + args.eps);
    for (uint k = ti; k < (uint)H; k += tpg) {
        float g = fc_rms_gp1 ? gamma[k] + 1.0f : gamma[k];
        float v = xr[k] * inv * g;
        int64_t o = row + k;
        if (fc_rms_out == NN_RMS_OUT_F16) ((device half *)xn)[o] = (half)v;
        else if (fc_rms_out == NN_RMS_OUT_BF16) ((device bfloat *)xn)[o] = (bfloat)v;
        else ((device float *)xn)[o] = v;
    }
}
