#include <metal_stdlib>
using namespace metal;

// Metal Champion extracted from engine/backend/metal_kernels.metal (rmsnorm_hyper_down_fused).
struct HyperMixerParams {
    uint rows;
    uint hc;
    uint hidden_size;
    uint low_rank;
    float eps;
};

kernel void rmsnorm_hyper_down_fused_metal(
    device const float* hidden [[buffer(0)]],
    device const float* norm_w [[buffer(1)]],
    device const float* down_w [[buffer(2)]],
    device float*       out    [[buffer(3)]],
    constant HyperMixerParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    if (row >= p.rows || p.hc > 8u) return;
    threadgroup float sh_ss[256];
    threadgroup float sh_rinv[8];
    const uint cols = p.hc * p.hidden_size;
    const uint rbase = row * cols;
    for (uint s = 0u; s < p.hc; ++s) {
        const uint soff = s * p.hidden_size;
        float ss = 0.0f;
        for (uint c = tid; c < p.hidden_size; c += tpg) {
            const float xv = hidden[rbase + soff + c];
            ss += xv * xv;
        }
        sh_ss[tid] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = tpg >> 1; stride > 0u; stride >>= 1) {
            if (tid < stride) sh_ss[tid] += sh_ss[tid + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) sh_rinv[s] = rsqrt(sh_ss[0] / float(p.hidden_size) + p.eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float silu_scale = 1.0f / float(p.hc);
    for (uint o = tid; o < p.low_rank; o += tpg) {
        const device float* dw = down_w + o * cols;
        float acc = 0.0f;
        for (uint s = 0u; s < p.hc; ++s) {
            const float rinv = sh_rinv[s];
            const uint soff = s * p.hidden_size;
            for (uint c = 0u; c < p.hidden_size; ++c) {
                const float nx = hidden[rbase + soff + c] * rinv * (1.0f + norm_w[soff + c]);
                acc += nx * dw[soff + c];
            }
        }
        const float v = acc * silu_scale;
        out[row * p.low_rank + o] = v / (1.0f + fast::exp(-v));
    }
}
