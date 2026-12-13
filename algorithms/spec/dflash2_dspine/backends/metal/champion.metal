#include <metal_stdlib>
using namespace metal;

// Metal Champion extracted from engine/backend/metal_kernels.metal (nie_metal_early_probe_hidden_stats).
struct EarlyProbeParams {
    uint rows;
    uint dim;
};

kernel void dflash2_dspine_probe_metal(
    device const float* hidden     [[buffer(0)]],
    device const int*   parent_idx [[buffer(1)]],
    device float*       out        [[buffer(2)]],
    constant EarlyProbeParams& p   [[buffer(3)]],
    uint r   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    if (r >= p.rows) return;
    threadgroup float sh_c[256], sh_r[256], sh_d[256];
    const int pf = parent_idx[r];
    const device float* cur = hidden + r * p.dim;
    const device float* ref = (pf >= 0 && uint(pf) < p.rows) ? (hidden + uint(pf) * p.dim) : cur;
    float sc = 0.0f, sr = 0.0f, dt = 0.0f;
    for (uint i = tid; i < p.dim; i += tpg) {
        const float vc = cur[i], vr = ref[i];
        sc += vc * vc; sr += vr * vr; dt += vc * vr;
    }
    sh_c[tid] = sc; sh_r[tid] = sr; sh_d[tid] = dt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1; s > 0u; s >>= 1) {
        if (tid < s) { sh_c[tid] += sh_c[tid + s]; sh_r[tid] += sh_r[tid + s]; sh_d[tid] += sh_d[tid + s]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        out[r * 2u + 0u] = sqrt(sh_c[0] / float(p.dim));
        const float denom = sqrt(sh_c[0] * sh_r[0]);
        out[r * 2u + 1u] = (denom > 1e-12f) ? (sh_d[0] / denom) : 0.0f;
    }
}
