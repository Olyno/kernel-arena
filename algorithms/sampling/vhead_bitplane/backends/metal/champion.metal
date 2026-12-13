// Metal Champion for sampling/vhead_bitplane (informed by ds41-metal & inkling-metal4):
// Ordered float->uint32 bitplane argmax reduction over LM-head vocabulary projections.
#include <metal_stdlib>
using namespace metal;

struct VheadBitplaneParams {
    uint rows;
    uint vocab;
    uint dim;
};

inline uint vhead_float_to_u32(float f) {
    const uint u = as_type<uint>(f);
    const uint mask = ((u & 0x80000000u) != 0u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

kernel void vhead_bitplane_metal(
    device const float* x         [[buffer(0)]],
    device const float* lm_head_w [[buffer(1)]],
    device float*       out       [[buffer(2)]],
    constant VheadBitplaneParams& p [[buffer(3)]],
    uint r                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint tpg                      [[threads_per_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]]
) {
    if (r >= p.rows) return;

    const device float* xr = x + r * p.dim;
    float best_val = -1e30f;
    uint best_id = 0x7FFFFFFFu;

    for (uint v = tid; v < p.vocab; v += tpg) {
        const device float* wr = lm_head_w + v * p.dim;
        float dot = 0.0f;
        for (uint d = 0u; d < p.dim; ++d) {
            dot = fma(xr[d], wr[d], dot);
        }
        if (dot > best_val || (dot == best_val && v < best_id)) {
            best_val = dot;
            best_id = v;
        }
    }

    // SIMD-group ordered bitplane argmax (deterministic smallest-id tiebreak)
    const uint my_key = vhead_float_to_u32(best_val);
    const uint sg_max_key = simd_max(my_key);
    const uint tie_id = (my_key == sg_max_key) ? best_id : 0x7FFFFFFFu;
    const uint sg_best_id = simd_min(tie_id);

    threadgroup float sh_v[32];
    threadgroup uint sh_i[32];
    if (my_key == sg_max_key && best_id == sg_best_id) {
        sh_v[sg_id] = best_val;
        sh_i[sg_id] = sg_best_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const uint num_sgs = (tpg + 31u) >> 5;
        float fv = sh_v[0];
        uint fi = sh_i[0];
        for (uint w = 1u; w < num_sgs; ++w) {
            if (sh_v[w] > fv || (sh_v[w] == fv && sh_i[w] < fi)) {
                fv = sh_v[w];
                fi = sh_i[w];
            }
        }
        out[r * 2u + 0u] = float(fi);
        out[r * 2u + 1u] = fv;
    }
}
