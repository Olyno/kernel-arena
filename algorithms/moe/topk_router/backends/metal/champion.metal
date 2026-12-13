#include <metal_stdlib>
using namespace metal;

// Metal Champion extracted from engine/backend/metal_kernels.metal (router top-k).
struct TopkRouterParams {
    uint num_tokens;
    uint num_experts;
    uint top_k;
};

kernel void topk_router_metal(
    device const float* logits [[buffer(0)]],
    device float*       out    [[buffer(1)]],
    constant TopkRouterParams& p [[buffer(2)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (t >= p.num_tokens || tid != 0u) return;
    const device float* row = logits + t * p.num_experts;
    device float* o_ptr = out + t * p.top_k * 2u;
    float max_v = row[0];
    for (uint e = 1u; e < p.num_experts; ++e) max_v = fmax(max_v, row[e]);
    float probs[512];
    uchar used[512];
    float sum_e = 0.0f;
    for (uint e = 0u; e < p.num_experts; ++e) {
        probs[e] = fast::exp(row[e] - max_v);
        used[e] = 0u;
        sum_e += probs[e];
    }
    const float inv_s = 1.0f / sum_e;
    for (uint e = 0u; e < p.num_experts; ++e) probs[e] *= inv_s;

    float top_sum = 0.0f;
    for (uint r = 0u; r < p.top_k; ++r) {
        uint bi = 0u;
        float bv = -1.0f;
        for (uint e = 0u; e < p.num_experts; ++e) {
            if (used[e] == 0u && probs[e] > bv) { bv = probs[e]; bi = e; }
        }
        used[bi] = 1u;
        o_ptr[r * 2u] = float(bi);
        o_ptr[r * 2u + 1u] = bv;
        top_sum += bv;
    }
    const float inv_t = 1.0f / top_sum;
    for (uint r = 0u; r < p.top_k; ++r) o_ptr[r * 2u + 1u] *= inv_t;
}
