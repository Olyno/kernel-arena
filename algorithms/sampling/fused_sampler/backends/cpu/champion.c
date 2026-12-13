#include <stdint.h>
#include <math.h>
#include <stdlib.h>

/* C99 Champion: Fused Temperature + Top-K Softmax Sampler returning [top1_id, top1_prob]. */
void fused_sampler_run(
    int rows,
    int vocab,
    int top_k,
    float temp,
    const float* logits,
    float* out
) {
    uint8_t* used = (uint8_t*)malloc((size_t)vocab);
    if (!used) return;
    const float inv_temp = (temp > 0.0f) ? (1.0f / temp) : 1.0f;

    for (int r = 0; r < rows; ++r) {
        const float* row = logits + (size_t)r * vocab;
        for (int v = 0; v < vocab; ++v) used[v] = 0;
        float top_vals[64];
        int top_ids[64];
        const int k_cap = (top_k < 64) ? top_k : 64;

        for (int k = 0; k < k_cap; ++k) {
            int bi = 0;
            float bv = -1e30f;
            for (int v = 0; v < vocab; ++v) {
                if (!used[v] && row[v] > bv) {
                    bv = row[v];
                    bi = v;
                }
            }
            used[bi] = 1;
            top_ids[k] = bi;
            top_vals[k] = bv * inv_temp;
        }
        const float m = top_vals[0];
        float sum_e = 0.0f;
        for (int k = 0; k < k_cap; ++k) {
            top_vals[k] = expf(top_vals[k] - m);
            sum_e += top_vals[k];
        }
        out[r * 2 + 0] = (float)top_ids[0];
        out[r * 2 + 1] = top_vals[0] / sum_e;
    }
    free(used);
}
