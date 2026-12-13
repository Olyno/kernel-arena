#include <stdlib.h>

/* C99 Champion: Gated DeltaNet single-step recurrence. */
void gdn_step_run(
    int B,
    int H,
    int D,
    const float* state,
    const float* q,
    const float* k,
    const float* v,
    const float* alpha,
    const float* beta,
    float* out
) {
    const int n_heads = B * H;
    float* delta = (float*)malloc((size_t)D * sizeof(float));
    if (!delta) return;

    for (int h = 0; h < n_heads; ++h) {
        const float* s_ptr = state + (size_t)h * D * D;
        const float* q_ptr = q + (size_t)h * D;
        const float* k_ptr = k + (size_t)h * D;
        const float* v_ptr = v + (size_t)h * D;
        float* o_ptr = out + (size_t)h * D;
        const float a = alpha[h];
        const float b = beta[h];

        for (int j = 0; j < D; ++j) {
            float pred = 0.0f;
            for (int i = 0; i < D; ++i) pred += s_ptr[i * D + j] * k_ptr[i];
            delta[j] = v_ptr[j] - a * pred;
        }
        for (int j = 0; j < D; ++j) {
            float acc = 0.0f;
            const float dj = b * delta[j];
            for (int i = 0; i < D; ++i) {
                const float s_new = a * s_ptr[i * D + j] + dj * k_ptr[i];
                acc += s_new * q_ptr[i];
            }
            o_ptr[j] = acc;
        }
    }
    free(delta);
}
