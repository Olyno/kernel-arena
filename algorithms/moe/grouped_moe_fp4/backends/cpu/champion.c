#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static const float MOE_E2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static float moe_fp4_dot(
    const uint8_t* w_packed,
    const float* scales,
    const float* x,
    int K,
    int group_size
) {
    const int groups = K / group_size;
    float acc = 0.0f;
    for (int g = 0; g < groups; ++g) {
        const int k0 = g * group_size;
        float sub = 0.0f;
        for (int p = 0; p < group_size / 2; ++p) {
            const uint8_t b = w_packed[(k0 / 2) + p];
            sub += MOE_E2M1[b & 0x0Fu] * x[k0 + p * 2] + MOE_E2M1[(b >> 4) & 0x0Fu] * x[k0 + p * 2 + 1];
        }
        acc += sub * scales[g];
    }
    return acc;
}

/* C99 Champion: Grouped MoE FP4 SwiGLU FFN. */
void grouped_moe_fp4_run(
    int tokens,
    int hidden,
    int inter,
    int n_experts,
    int top_k,
    int group_size,
    const float* x,
    const int32_t* expert_ids,
    const float* expert_weights,
    const uint8_t* gate_w_fp4,
    const float* gate_scales,
    const uint8_t* up_w_fp4,
    const float* up_scales,
    const uint8_t* down_w_fp4,
    const float* down_scales,
    float* out
) {
    (void)n_experts;
    float* act = (float*)malloc((size_t)inter * sizeof(float));
    if (!act) return;

    const size_t gu_bytes_e = (size_t)inter * (size_t)(hidden / 2);
    const size_t gu_sc_e = (size_t)inter * (size_t)(hidden / group_size);
    const size_t dn_bytes_e = (size_t)hidden * (size_t)(inter / 2);
    const size_t dn_sc_e = (size_t)hidden * (size_t)(inter / group_size);

    for (int t = 0; t < tokens; ++t) {
        const float* xt = x + (size_t)t * hidden;
        float* yt = out + (size_t)t * hidden;
        for (int c = 0; c < hidden; ++c) yt[c] = 0.0f;

        for (int k = 0; k < top_k; ++k) {
            const int ex = expert_ids[t * top_k + k];
            const float wt = expert_weights[t * top_k + k];

            const uint8_t* gw = gate_w_fp4 + (size_t)ex * gu_bytes_e;
            const float* gs = gate_scales + (size_t)ex * gu_sc_e;
            const uint8_t* uw = up_w_fp4 + (size_t)ex * gu_bytes_e;
            const float* us = up_scales + (size_t)ex * gu_sc_e;
            const uint8_t* dw = down_w_fp4 + (size_t)ex * dn_bytes_e;
            const float* ds = down_scales + (size_t)ex * dn_sc_e;

            for (int j = 0; j < inter; ++j) {
                const float g = moe_fp4_dot(gw + (size_t)j * (hidden / 2), gs + (size_t)j * (hidden / group_size), xt, hidden, group_size);
                const float u = moe_fp4_dot(uw + (size_t)j * (hidden / 2), us + (size_t)j * (hidden / group_size), xt, hidden, group_size);
                const float silu = g / (1.0f + expf(-g));
                act[j] = silu * u;
            }
            for (int c = 0; c < hidden; ++c) {
                const float d = moe_fp4_dot(dw + (size_t)c * (inter / 2), ds + (size_t)c * (inter / group_size), act, inter, group_size);
                yt[c] += wt * d;
            }
        }
    }
    free(act);
}
