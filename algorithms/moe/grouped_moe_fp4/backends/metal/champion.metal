#include <metal_stdlib>
using namespace metal;

// Metal Champion extracted from engine/backend/metal_kernels.metal (monomoe_ffn_fused).
struct MonoMoeParams {
    uint tokens;
    uint hidden;
    uint inter;
    uint top_k;
};

kernel void monomoe_ffn_metal(
    device const float* x              [[buffer(0)]],
    device const int*   expert_ids     [[buffer(1)]],
    device const float* expert_weights [[buffer(2)]],
    device const float* e_gate_w       [[buffer(3)]],
    device const float* e_up_w         [[buffer(4)]],
    device const float* e_down_w       [[buffer(5)]],
    device float*       out            [[buffer(6)]],
    constant MonoMoeParams& p          [[buffer(7)]],
    uint row                           [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint tpg                           [[threads_per_threadgroup]]
) {
    if (row >= p.tokens || p.inter > 2048u) return;
    threadgroup float sh_act[2048];
    const device float* xr = x + row * p.hidden;
    device float* yr = out + row * p.hidden;
    for (uint c = tid; c < p.hidden; c += tpg) yr[c] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ki = 0u; ki < p.top_k; ++ki) {
        const uint ex = uint(expert_ids[row * p.top_k + ki]);
        const float wt = expert_weights[row * p.top_k + ki];
        const device float* gw = e_gate_w + ex * p.inter * p.hidden;
        const device float* uw = e_up_w + ex * p.inter * p.hidden;
        const device float* dw = e_down_w + ex * p.hidden * p.inter;
        for (uint j = tid; j < p.inter; j += tpg) {
            float ga = 0.0f, ua = 0.0f;
            for (uint c = 0u; c < p.hidden; ++c) {
                ga += gw[j * p.hidden + c] * xr[c];
                ua += uw[j * p.hidden + c] * xr[c];
            }
            sh_act[j] = (ga / (1.0f + fast::exp(-ga))) * ua;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = tid; c < p.hidden; c += tpg) {
            float da = 0.0f;
            for (uint j = 0u; j < p.inter; ++j) da += dw[c * p.inter + j] * sh_act[j];
            yr[c] += wt * da;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
