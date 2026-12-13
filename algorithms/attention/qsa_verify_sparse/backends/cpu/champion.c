#include <stddef.h>
#include <math.h>
#include <stdint.h>

/* C99 Champion: Sparse block-indexed paged KV verification attention. */
void qsa_verify_sparse_run(
    int q_tokens,
    int Q_heads,
    int KV_heads,
    int D,
    int n_pages,
    int page_tokens,
    int n_sel_pages,
    const float* q,
    const float* k_pages,
    const float* v_pages,
    const int32_t* sel_pages,
    float* out
) {
    (void)n_pages;
    const int gqa = Q_heads / KV_heads;
    const float scale = 1.0f / sqrtf((float)D);
    const size_t page_kv_stride = (size_t)KV_heads * (size_t)page_tokens * (size_t)D;

    for (int qt = 0; qt < q_tokens; ++qt) {
        for (int qh = 0; qh < Q_heads; ++qh) {
            const int kvh = qh / gqa;
            const float* qp = q + (qt * Q_heads + qh) * D;
            float* op = out + (qt * Q_heads + qh) * D;
            for (int d = 0; d < D; ++d) op[d] = 0.0f;

            float m = -1e30f;
            float l = 0.0f;
            for (int sp = 0; sp < n_sel_pages; ++sp) {
                const int pg = sel_pages[kvh * n_sel_pages + sp];
                const size_t pg_base = (size_t)pg * page_kv_stride + (size_t)kvh * page_tokens * D;
                for (int pt = 0; pt < page_tokens; ++pt) {
                    const float* kp = k_pages + pg_base + (size_t)pt * D;
                    const float* vp = v_pages + pg_base + (size_t)pt * D;
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += qp[d] * kp[d];
                    const float sc = dot * scale;
                    const float m_new = (sc > m) ? sc : m;
                    const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                    const float p = expf(sc - m_new);
                    l = l * alpha + p;
                    m = m_new;
                    for (int d = 0; d < D; ++d) op[d] = op[d] * alpha + p * vp[d];
                }
            }
            const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            for (int d = 0; d < D; ++d) op[d] *= inv_l;
        }
    }
}
