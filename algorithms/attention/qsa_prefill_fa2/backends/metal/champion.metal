#include <metal_stdlib>
using namespace metal;

// Metal Champion extracted from engine/backend/metal_kernels.metal (ink2_relattn_prefill_fused).
struct Fa2PrefillParams {
    uint seq_len;
    uint Q_heads;
    uint KV_heads;
    uint D;
};

kernel void qsa_prefill_fa2_metal(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out     [[buffer(3)]],
    constant Fa2PrefillParams& p [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint d    [[thread_index_in_threadgroup]]
) {
    const uint tq = gid.x;
    const uint qh = gid.y;
    if (tq >= p.seq_len || qh >= p.Q_heads || d >= p.D) return;
    const uint kvh = qh / (p.Q_heads / p.KV_heads);
    const float scale = rsqrt(float(p.D));
    const device float* qp = q + (tq * p.Q_heads + qh) * p.D;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;
    for (uint tk = 0u; tk <= tq; ++tk) {
        const uint kv_off = (tk * p.KV_heads + kvh) * p.D;
        float dot = 0.0f;
        for (uint dd = 0u; dd < p.D; ++dd) dot += qp[dd] * k[kv_off + dd];
        const float sc = dot * scale;
        const float m_new = fmax(m, sc);
        const float alpha = (l > 0.0f) ? fast::exp(m - m_new) : 0.0f;
        const float p_w = fast::exp(sc - m_new);
        l = l * alpha + p_w;
        acc = acc * alpha + p_w * v[kv_off + d];
        m = m_new;
    }
    out[(tq * p.Q_heads + qh) * p.D + d] = (l > 0.0f) ? (acc / l) : 0.0f;
}
