#include <metal_stdlib>
using namespace metal;

// Metal Champion extracted from engine/backend/metal_kernels.metal (splash_rmsnorm_qkv_fused path).
struct RmsNormRopeParams {
    uint B;
    uint H;
    uint D;
    uint rope_dim;
    float eps;
};

kernel void rmsnorm_rope_metal(
    device const float* x       [[buffer(0)]],
    device const float* weight  [[buffer(1)]],
    device const float* cos_tab [[buffer(2)]],
    device const float* sin_tab [[buffer(3)]],
    device float*       out     [[buffer(4)]],
    constant RmsNormRopeParams& p [[buffer(5)]],
    uint bh [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    const uint b = bh / p.H;
    if (b >= p.B) return;
    threadgroup float sh_ss[256];
    const uint base = bh * p.D;
    float ss = 0.0f;
    for (uint d = tid; d < p.D; d += tpg) ss += x[base + d] * x[base + d];
    sh_ss[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1; s > 0u; s >>= 1) {
        if (tid < s) sh_ss[tid] += sh_ss[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = rsqrt(sh_ss[0] / float(p.D) + p.eps);
    const uint half_rope = p.rope_dim >> 1;
    const device float* cp = cos_tab + b * half_rope;
    const device float* sp = sin_tab + b * half_rope;
    for (uint i = tid; i < half_rope; i += tpg) {
        const float x0 = x[base + 2u * i] * inv * weight[2u * i];
        const float x1 = x[base + 2u * i + 1u] * inv * weight[2u * i + 1u];
        out[base + 2u * i] = x0 * cp[i] - x1 * sp[i];
        out[base + 2u * i + 1u] = x0 * sp[i] + x1 * cp[i];
    }
    for (uint d = p.rope_dim + tid; d < p.D; d += tpg) {
        out[base + d] = x[base + d] * inv * weight[d];
    }
}
