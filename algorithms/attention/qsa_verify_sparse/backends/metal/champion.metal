#include <metal_stdlib>
using namespace metal;

// Metal Champion extracted from engine/backend/metal_kernels.metal (jet_qsparse_sparse_pv).
struct QsaSparseParams {
    uint q_tokens;
    uint Q_heads;
    uint KV_heads;
    uint D;
    uint page_tokens;
    uint n_sel_pages;
};

kernel void qsa_verify_sparse_metal(
    device const float* q         [[buffer(0)]],
    device const float* k_pages   [[buffer(1)]],
    device const float* v_pages   [[buffer(2)]],
    device const int*   sel_pages [[buffer(3)]],
    device float*       out       [[buffer(4)]],
    constant QsaSparseParams& p   [[buffer(5)]],
    uint2 gid                     [[threadgroup_position_in_grid]],
    uint d                        [[thread_index_in_threadgroup]]
) {
    const uint qt = gid.x;
    const uint qh = gid.y;
    if (qt >= p.q_tokens || qh >= p.Q_heads || d >= p.D) return;
    const uint kvh = qh / (p.Q_heads / p.KV_heads);
    const float scale = rsqrt(float(p.D));
    const device float* qp = q + (qt * p.Q_heads + qh) * p.D;
    const uint page_kv_stride = p.KV_heads * p.page_tokens * p.D;
    float m = -1e30f, l = 0.0f, acc = 0.0f;
    for (uint sp = 0u; sp < p.n_sel_pages; ++sp) {
        const uint pg = uint(sel_pages[kvh * p.n_sel_pages + sp]);
        const uint pg_base = pg * page_kv_stride + kvh * p.page_tokens * p.D;
        for (uint pt = 0u; pt < p.page_tokens; ++pt) {
            const uint tok_off = pg_base + pt * p.D;
            float dot = 0.0f;
            for (uint dd = 0u; dd < p.D; ++dd) dot += qp[dd] * k_pages[tok_off + dd];
            const float sc = dot * scale;
            const float m_new = fmax(m, sc);
            const float eo = (l > 0.0f) ? fast::exp(m - m_new) : 0.0f;
            const float ec = fast::exp(sc - m_new);
            l = l * eo + ec;
            acc = acc * eo + ec * v_pages[tok_off + d];
            m = m_new;
        }
    }
    out[(qt * p.Q_heads + qh) * p.D + d] = (l > 0.0f) ? (acc / l) : 0.0f;
}
