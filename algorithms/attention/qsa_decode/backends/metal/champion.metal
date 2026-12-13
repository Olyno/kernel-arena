#include <metal_stdlib>
using namespace metal;

// Metal Champion extracted from engine/backend/metal_kernels.metal (online-softmax QSA decode).
struct QsaDecodeParams {
    uint Q_heads;
    uint KV_heads;
    uint D;
    uint seq_len;
};

kernel void qsa_decode_metal(
    device const float* q       [[buffer(0)]],
    device const char*  k_q     [[buffer(1)]],
    device const char*  v_q     [[buffer(2)]],
    device const float* k_scale [[buffer(3)]],
    device const float* v_scale [[buffer(4)]],
    device float*       out     [[buffer(5)]],
    constant QsaDecodeParams& p [[buffer(6)]],
    uint qh                     [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tpg                    [[threads_per_threadgroup]]
) {
    if (qh >= p.Q_heads) return;
    const uint kvh = qh / (p.Q_heads / p.KV_heads);
    const float inv_sqrt_d = rsqrt(float(p.D));
    const device float* q_ptr = q + qh * p.D;

    for (uint d = tid; d < p.D; d += tpg) {
        float m = -1e30f;
        float l = 0.0f;
        float acc = 0.0f;
        for (uint t = 0u; t < p.seq_len; ++t) {
            const uint s_idx = kvh * p.seq_len + t;
            float dot = 0.0f;
            for (uint dd = 0u; dd < p.D; ++dd) {
                dot += q_ptr[dd] * float(k_q[s_idx * p.D + dd]);
            }
            const float sc = dot * k_scale[s_idx] * inv_sqrt_d;
            const float m_new = fmax(m, sc);
            const float eo = (l > 0.0f) ? fast::exp(m - m_new) : 0.0f;
            const float ec = fast::exp(sc - m_new);
            l = l * eo + ec;
            acc = acc * eo + ec * (float(v_q[s_idx * p.D + d]) * v_scale[s_idx]);
            m = m_new;
        }
        out[qh * p.D + d] = (l > 0.0f) ? (acc / l) : 0.0f;
    }
}
