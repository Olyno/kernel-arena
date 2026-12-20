/* Geometry-generic C99 champion & oracle for moe/cats_masked_fold.
 *
 * INT8 per-row-scaled SwiGLU MLP evaluated per routing slot (CATS closed-gate
 * masked fold): W1 (w_gate) is always evaluated -- the gate response g_j =
 * s_gate * dot(q_gate_j, x) must exist before the skip decision. A slot is
 * "closed" when max_j g_j <= gate_thr: the entire W3 (w_up) and W2 (w_down)
 * tables stay unloaded for that slot and the offline-folded static-mean bias
 * vector static_bias[e] is added to the output instead (expected contribution
 * of the dormant expert measured at calibration). Open slots run the full
 * SwiGLU path: u_j = s_up * dot(q_up_j, x), h_j = silu(g_j) * u_j, and
 * out += s_down[h] * dot(q_down_h, h).
 *
 * Every routing slot contributes independently, so several slots may add the
 * same expert's static bias. Geometry (hidden, inter, n_experts, top_k) and the
 * scalar threshold fully parameterize the kernel; no model-name branches.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static float cats_silu(float g) {
    return g / (1.0f + expf(-g));
}

static float cats_dot_i8f(const int8_t* q, const float* v, int n) {
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) {
        acc = fmaf((float)q[i], v[i], acc);
    }
    return acc;
}

void cats_masked_fold_run(
    int tokens,
    int hidden,
    int inter,
    int n_experts,
    int top_k,
    float gate_thr,
    const float* x,
    const int8_t* w_gate,
    const float* s_gate,
    const int8_t* w_up,
    const float* s_up,
    const int8_t* w_down,
    const float* s_down,
    const float* static_bias,
    const int32_t* route,
    float* out
) {
    (void)n_experts;
    memset(out, 0, (size_t)tokens * (size_t)hidden * sizeof(float));
    float* gbuf = (float*)malloc((size_t)inter * sizeof(float));
    if (!gbuf) return;

    for (int t = 0; t < tokens; ++t) {
        const float* x_row = x + (size_t)t * (size_t)hidden;
        float* out_row = out + (size_t)t * (size_t)hidden;
        for (int k = 0; k < top_k; ++k) {
            const int32_t e = route[(size_t)t * (size_t)top_k + (size_t)k];
            const int8_t* w1 = w_gate + (size_t)e * (size_t)inter * (size_t)hidden;
            const float* sg = s_gate + (size_t)e * (size_t)inter;

            float g_max = -INFINITY;
            for (int j = 0; j < inter; ++j) {
                const float g = cats_dot_i8f(w1 + (size_t)j * (size_t)hidden, x_row, hidden) * sg[j];
                gbuf[j] = g;
                if (g > g_max) g_max = g;
            }

            if (g_max <= gate_thr) {
                const float* bias = static_bias + (size_t)e * (size_t)hidden;
                for (int h = 0; h < hidden; ++h) out_row[h] += bias[h];
                continue;
            }

            const int8_t* w3 = w_up + (size_t)e * (size_t)inter * (size_t)hidden;
            const float* su = s_up + (size_t)e * (size_t)inter;
            for (int j = 0; j < inter; ++j) {
                const float u = cats_dot_i8f(w3 + (size_t)j * (size_t)hidden, x_row, hidden) * su[j];
                gbuf[j] = cats_silu(gbuf[j]) * u;
            }

            const int8_t* w2 = w_down + (size_t)e * (size_t)hidden * (size_t)inter;
            const float* sd = s_down + (size_t)e * (size_t)hidden;
            for (int h = 0; h < hidden; ++h) {
                out_row[h] = fmaf(cats_dot_i8f(w2 + (size_t)h * (size_t)inter, gbuf, inter), sd[h], out_row[h]);
            }
        }
    }
    free(gbuf);
}
