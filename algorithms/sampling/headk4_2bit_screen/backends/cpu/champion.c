#include <stddef.h>

void headk4_2bit_screen_run(
    int rows,
    int vocab,
    int dim,
    int screen_k,
    const float* x,
    const float* lm_head_w,
    float* out
) {
    (void)screen_k;
    for (int r = 0; r < rows; ++r) {
        const float* x_row = x + (size_t)r * dim;
        int best_id = 0;
        float best_val = -1e38f;
        for (int v = 0; v < vocab; ++v) {
            const float* w_row = lm_head_w + (size_t)v * dim;
            float dot = 0.0f;
            for (int d = 0; d < dim; ++d) {
                dot += x_row[d] * w_row[d];
            }
            if (v == 0 || dot > best_val) {
                best_val = dot;
                best_id = v;
            }
        }
        out[r * 2] = (float)best_id;
        out[r * 2 + 1] = best_val;
    }
}
