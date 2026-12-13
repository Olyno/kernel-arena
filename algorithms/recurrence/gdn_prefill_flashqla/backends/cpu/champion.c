#include <stdlib.h>
#include <string.h>

/* C99 Champion: Sequential/chunked GDN prefill recurrence. */
void gdn_prefill_flashqla_run(
    int seq_len,
    int H,
    int D,
    const float* state0,
    const float* q,
    const float* k,
    const float* v,
    const float* alpha,
    const float* beta,
    float* out
) {
    float* S = (float*)malloc((size_t)H * D * D * sizeof(float));
    float* delta = (float*)malloc((size_t)D * sizeof(float));
    if (!S || !delta) {
        free(S);
        free(delta);
        return;
    }
    memcpy(S, state0, (size_t)H * D * D * sizeof(float));

    for (int t = 0; t < seq_len; ++t) {
        for (int h = 0; h < H; ++h) {
            float* sh = S + (size_t)h * D * D;
            const float* qp = q + ((size_t)t * H + h) * D;
            const float* kp = k + ((size_t)t * H + h) * D;
            const float* vp = v + ((size_t)t * H + h) * D;
            float* op = out + ((size_t)t * H + h) * D;
            const float a = alpha[t * H + h];
            const float b = beta[t * H + h];

            for (int j = 0; j < D; ++j) {
                float pred = 0.0f;
                for (int i = 0; i < D; ++i) pred += sh[i * D + j] * kp[i];
                delta[j] = b * (vp[j] - a * pred);
            }
            for (int j = 0; j < D; ++j) {
                float acc = 0.0f;
                const float dj = delta[j];
                for (int i = 0; i < D; ++i) {
                    const float s_new = a * sh[i * D + j] + dj * kp[i];
                    sh[i * D + j] = s_new;
                    acc += s_new * qp[i];
                }
                op[j] = acc;
            }
        }
    }
    free(S);
    free(delta);
}
