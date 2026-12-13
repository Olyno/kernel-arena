#include <stddef.h>
/* C99 Champion: Exact LM-head projection + argmax returning [best_id, best_score]. */
void vhead_bitplane_run(
    int rows,
    int vocab,
    int dim,
    const float* x,
    const float* lm_head_w,
    float* out
) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t)r * dim;
        int best_id = 0;
        float best_val = -1e30f;
        for (int v = 0; v < vocab; ++v) {
            const float* wr = lm_head_w + (size_t)v * dim;
            float dot = 0.0f;
            for (int d = 0; d < dim; ++d) dot += xr[d] * wr[d];
            if (v == 0 || dot > best_val) {
                best_val = dot;
                best_id = v;
            }
        }
        out[r * 2 + 0] = (float)best_id;
        out[r * 2 + 1] = best_val;
    }
}
