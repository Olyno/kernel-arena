/* Deterministic C99 CPU oracle for adaptive early-exit / layer-skip gating:
 *   1. adaptive_layer_gate_run: computes conf[b] = sigmoid(dot(h[b], gate_w) + gate_bias),
 *      marks keep[b] = (conf[b] < exit_thresh), selects up to K_cap kept rows with
 *      lowest confidence first (ties broken by ascending row index), then emits
 *      selected rows in ascending row index order into out_active / out_indices.
 *   2. adaptive_layer_scatter_run: adds alpha * sub_out[k] back into h[out_indices[k]],
 *      leaving skipped rows bit-for-bit untouched.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static float alg_sigmoid(float x)
{
    return (float)(1.0 / (1.0 + exp(-(double)x)));
}

void adaptive_layer_gate_run(
    int B, int H, int K_cap,
    float exit_thresh, float gate_bias,
    const float* h, const float* gate_w,
    float* out_conf, int32_t* out_keep,
    int32_t* out_indices, int32_t* out_count,
    float* out_active)
{
    if (B <= 0 || H <= 0 || K_cap < 0 || !h || !gate_w || !out_conf || !out_keep
        || !out_count) {
        return;
    }
    int* eligible = (int*)malloc((size_t)B * sizeof(int));
    if (!eligible) {
        return;
    }
    int n_elig = 0;
    for (int b = 0; b < B; ++b) {
        const float* hr = h + (size_t)b * (size_t)H;
        double dot = 0.0;
        for (int d = 0; d < H; ++d) {
            dot += (double)hr[d] * (double)gate_w[d];
        }
        const float c = alg_sigmoid((float)(dot + (double)gate_bias));
        out_conf[b] = c;
        const int keep = (c < exit_thresh) ? 1 : 0;
        out_keep[b] = (int32_t)keep;
        if (keep) {
            eligible[n_elig++] = b;
        }
    }

    int count = n_elig;
    uint8_t* chosen = (uint8_t*)calloc((size_t)B, 1u);
    if (!chosen) {
        free(eligible);
        return;
    }
    if (count <= K_cap) {
        for (int i = 0; i < n_elig; ++i) {
            chosen[eligible[i]] = 1u;
        }
    } else {
        /* Keep the K_cap hardest (lowest exit-confidence) rows; tie by lower index. */
        count = K_cap;
        for (int t = 0; t < K_cap; ++t) {
            float best_c = 2.0f;
            int pick = -1;
            for (int i = 0; i < n_elig; ++i) {
                const int b = eligible[i];
                if (chosen[b]) {
                    continue;
                }
                if (pick < 0 || out_conf[b] < best_c) {
                    best_c = out_conf[b];
                    pick = b;
                }
            }
            if (pick >= 0) {
                chosen[pick] = 1u;
            }
        }
    }

    int out_pos = 0;
    for (int b = 0; b < B; ++b) {
        if (!chosen[b]) {
            continue;
        }
        if (out_indices) {
            out_indices[out_pos] = (int32_t)b;
        }
        if (out_active) {
            const float* src = h + (size_t)b * (size_t)H;
            float* dst = out_active + (size_t)out_pos * (size_t)H;
            for (int d = 0; d < H; ++d) {
                dst[d] = src[d];
            }
        }
        ++out_pos;
    }
    for (int k = out_pos; k < K_cap; ++k) {
        if (out_indices) {
            out_indices[k] = -1;
        }
    }
    *out_count = (int32_t)out_pos;

    free(chosen);
    free(eligible);
}

void adaptive_layer_scatter_run(
    int count, int H, float alpha,
    const int32_t* indices, const float* sub_out, float* h)
{
    if (count <= 0 || H <= 0 || !indices || !sub_out || !h) {
        return;
    }
    for (int k = 0; k < count; ++k) {
        const int idx = indices[k];
        if (idx < 0) {
            continue;
        }
        const float* sr = sub_out + (size_t)k * (size_t)H;
        float* hr = h + (size_t)idx * (size_t)H;
        for (int d = 0; d < H; ++d) {
            hr[d] += alpha * sr[d];
        }
    }
}
