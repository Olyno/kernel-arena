#include <math.h>

/* C99 Champion: Causal GQA FlashAttention-2 Prefill (online softmax). */
void qsa_prefill_fa2_run(
    int seq_len,
    int Q_heads,
    int KV_heads,
    int D,
    const float* q,
    const float* k,
    const float* v,
    float* out
) {
    const int gqa = Q_heads / KV_heads;
    const float scale = 1.0f / sqrtf((float)D);

    for (int tq = 0; tq < seq_len; ++tq) {
        for (int qh = 0; qh < Q_heads; ++qh) {
            const int kvh = qh / gqa;
            const float* qp = q + (tq * Q_heads + qh) * D;
            float* op = out + (tq * Q_heads + qh) * D;
            for (int d = 0; d < D; ++d) op[d] = 0.0f;

            float m = -1e30f;
            float l = 0.0f;
            for (int tk = 0; tk <= tq; ++tk) {
                const float* kp = k + (tk * KV_heads + kvh) * D;
                const float* vp = v + (tk * KV_heads + kvh) * D;
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += qp[d] * kp[d];
                const float sc = dot * scale;
                const float m_new = (sc > m) ? sc : m;
                const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                const float p = expf(sc - m_new);
                l = l * alpha + p;
                m = m_new;
                for (int d = 0; d < D; ++d) {
                    op[d] = op[d] * alpha + p * vp[d];
                }
            }
            const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            for (int d = 0; d < D; ++d) op[d] *= inv_l;
        }
    }
}
