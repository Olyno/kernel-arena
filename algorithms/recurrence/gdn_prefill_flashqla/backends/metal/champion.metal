// Metal 4 / MSL Champion for recurrence/gdn_prefill_flashqla (informed by inkling-metal4 & uzu):
// Register-resident column-parallel GDN prefill recurrence with threadgroup Q/K staging
// and simd_sum inner-product reductions (1 simdgroup per (head, j-column), 4 simdgroups/TG).
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#endif
using namespace metal;

struct GdnPrefillParams {
    uint seq_len;
    uint H;
    uint D;
};

kernel void gdn_prefill_flashqla_metal(
    device const float* state0 [[buffer(0)]],
    device const float* q      [[buffer(1)]],
    device const float* k      [[buffer(2)]],
    device const float* v      [[buffer(3)]],
    device const float* alpha  [[buffer(4)]],
    device const float* beta   [[buffer(5)]],
    device float*       out    [[buffer(6)]],
    constant GdnPrefillParams& p [[buffer(7)]],
    uint2 tg_id                [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tpg                   [[threads_per_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sg_id                 [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tg_id.y;
    const uint j = tg_id.x * 4u + sg_id;
    if (h >= p.H) return;

    threadgroup float sh_q[256];
    threadgroup float sh_k[256];

    const bool active_j = (j < p.D);
    const uint st_base = h * p.D * p.D;

    // Cache column j of S[0..D-1, j] in registers (up to D=128 -> 4 elements/lane).
    float s_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active_j) {
        for (uint u = 0u; u < 4u; ++u) {
            const uint i = lane + u * 32u;
            if (i < p.D) {
                s_reg[u] = state0[st_base + i * p.D + j];
            }
        }
    }

    for (uint t = 0u; t < p.seq_len; ++t) {
        const uint tok_off = (t * p.H + h) * p.D;
        for (uint i = tid; i < p.D; i += tpg) {
            sh_q[i] = q[tok_off + i];
            sh_k[i] = k[tok_off + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_j) {
            const float a = alpha[t * p.H + h];
            const float b = beta[t * p.H + h];

            float pred = 0.0f;
            for (uint u = 0u; u < 4u; ++u) {
                const uint i = lane + u * 32u;
                if (i < p.D) pred = fma(s_reg[u], sh_k[i], pred);
            }
            pred = simd_sum(pred);

            const float dj = b * (v[tok_off + j] - a * pred);
            float acc = 0.0f;
            for (uint u = 0u; u < 4u; ++u) {
                const uint i = lane + u * 32u;
                if (i < p.D) {
                    const float s_new = a * s_reg[u] + dj * sh_k[i];
                    s_reg[u] = s_new;
                    acc = fma(s_new, sh_q[i], acc);
                }
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                out[tok_off + j] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
