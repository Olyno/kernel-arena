#include <math.h>
#include <stdlib.h>

static float sqrt_softplus_cpu(float x) {
    float sp = (x > 20.0f) ? (x + log1pf(expf(-x))) : log1pf(expf(x));
    if (sp < 0.0f) sp = 0.0f;
    return sqrtf(sp);
}

void coal4_sqrtsoftplus_router_run(
    int num_tokens,
    int num_experts,
    int top_k,
    float route_scale,
    const float* logits,
    const float* bias,
    float* out
) {
    float* scores = (float*)malloc((size_t)num_experts * sizeof(float));
    int* chosen = (int*)malloc((size_t)num_experts * sizeof(int));
    if (!scores || !chosen) {
        free(scores);
        free(chosen);
        return;
    }

    for (int t = 0; t < num_tokens; ++t) {
        const float* row = logits + (size_t)t * num_experts;
        for (int e = 0; e < num_experts; ++e) {
            scores[e] = sqrt_softplus_cpu(row[e]);
            chosen[e] = 0;
        }
        float* o_row = out + (size_t)t * top_k * 2;
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_e = -1;
            float best_sel = -1e38f;
            for (int e = 0; e < num_experts; ++e) {
                if (chosen[e]) continue;
                const float sel = scores[e] + bias[e];
                if (best_e < 0 || sel > best_sel) {
                    best_sel = sel;
                    best_e = e;
                }
            }
            chosen[best_e] = 1;
            o_row[k * 2] = (float)best_e;
            o_row[k * 2 + 1] = scores[best_e];
            wsum += scores[best_e];
        }
        if (top_k > 1) {
            const float inv = route_scale / (wsum + 1e-20f);
            for (int k = 0; k < top_k; ++k) {
                o_row[k * 2 + 1] *= inv;
            }
        } else {
            o_row[1] *= route_scale;
        }
    }
    free(scores);
    free(chosen);
}
