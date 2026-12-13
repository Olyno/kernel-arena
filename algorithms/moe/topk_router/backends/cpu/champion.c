#include <math.h>
#include <stdlib.h>

/* C99 Champion: Fused Softmax + Top-K MoE Expert Routing. */
void topk_router_run(
    int num_tokens,
    int num_experts,
    int top_k,
    const float* logits,
    float* out
) {
    float* probs = (float*)malloc((size_t)num_experts * sizeof(float));
    int* used = (int*)malloc((size_t)num_experts * sizeof(int));
    if (!probs || !used) {
        free(probs);
        free(used);
        return;
    }

    for (int t = 0; t < num_tokens; ++t) {
        const float* row = logits + t * num_experts;
        float max_val = row[0];
        for (int e = 1; e < num_experts; ++e) {
            if (row[e] > max_val) max_val = row[e];
        }
        float sum_exp = 0.0f;
        for (int e = 0; e < num_experts; ++e) {
            float ex = expf(row[e] - max_val);
            probs[e] = ex;
            used[e] = 0;
            sum_exp += ex;
        }
        const float inv_sum = 1.0f / sum_exp;
        for (int e = 0; e < num_experts; ++e) probs[e] *= inv_sum;

        float top_sum = 0.0f;
        float* o_ptr = out + t * top_k * 2;
        for (int r = 0; r < top_k; ++r) {
            int best_idx = -1;
            float best_val = -1.0f;
            for (int e = 0; e < num_experts; ++e) {
                if (!used[e] && probs[e] > best_val) {
                    best_val = probs[e];
                    best_idx = e;
                }
            }
            used[best_idx] = 1;
            o_ptr[r * 2] = (float)best_idx;
            o_ptr[r * 2 + 1] = best_val;
            top_sum += best_val;
        }
        const float inv_top = 1.0f / top_sum;
        for (int r = 0; r < top_k; ++r) o_ptr[r * 2 + 1] *= inv_top;
    }

    free(probs);
    free(used);
}
