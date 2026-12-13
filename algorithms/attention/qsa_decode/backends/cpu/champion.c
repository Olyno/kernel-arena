#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/* C99 Champion: Quantized Sparse-KV Decode Attention. */
void qsa_decode_run(
    int B,
    int Q_heads,
    int KV_heads,
    int D,
    int seq_len,
    const float* q,
    const int8_t* k_q,
    const int8_t* v_q,
    const float* k_scale,
    const float* v_scale,
    float* out
) {
    const int gqa = Q_heads / KV_heads;
    const float inv_sqrt_d = 1.0f / sqrtf((float)D);
    float* weights = (float*)malloc((size_t)seq_len * sizeof(float));
    if (!weights) return;

    for (int b = 0; b < B; ++b) {
        for (int qh = 0; qh < Q_heads; ++qh) {
            const int kvh = qh / gqa;
            const float* q_ptr = q + (b * Q_heads + qh) * D;
            float* o_ptr = out + (b * Q_heads + qh) * D;
            const int kv_base = b * KV_heads + kvh;

            float max_score = -1e30f;
            for (int t = 0; t < seq_len; ++t) {
                const int s_idx = kv_base * seq_len + t;
                const int8_t* kp = k_q + s_idx * D;
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += q_ptr[d] * (float)kp[d];
                const float sc = dot * k_scale[s_idx] * inv_sqrt_d;
                weights[t] = sc;
                if (sc > max_score) max_score = sc;
            }

            float denom = 0.0f;
            for (int t = 0; t < seq_len; ++t) {
                const float w = expf(weights[t] - max_score);
                weights[t] = w;
                denom += w;
            }
            const float inv_denom = 1.0f / denom;
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int t = 0; t < seq_len; ++t) {
                    const int s_idx = kv_base * seq_len + t;
                    acc += (weights[t] * inv_denom) * ((float)v_q[s_idx * D + d] * v_scale[s_idx]);
                }
                o_ptr[d] = acc;
            }
        }
    }
    free(weights);
}
