/* SPDX-License-Identifier: Apache-2.0 */
/* C99 CPU oracle for model-agnostic closed-gate CATS+MaskedFold SwiGLU channel skipping. */
/* Skips w_up[j, :] and w_down_t[j, :] row loads whenever channel (t, j) is closed, */
/* folding the calibrated static-mean residual bias vector into the output instead. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

static float cats_silu_f32(const float value) {
    const float clipped = (value < -60.0f) ? -60.0f : ((value > 60.0f) ? 60.0f : value);
    return value / (1.0f + expf(-clipped));
}

static int cats_channel_is_open(
    const float gate_act,
    const float threshold,
    const int use_strict_lt,
    const uint8_t* const active_mask,
    const size_t flat_idx
) {
    if (active_mask != NULL) {
        return active_mask[flat_idx] != 0u;
    }

    const float mag = fabsf(gate_act);
    return (use_strict_lt != 0) ? (mag >= threshold) : (mag > threshold);
}

void fitq2_cats_skip_run(
    int tokens,
    int hidden,
    int inter,
    float threshold,
    int use_strict_lt,
    int gate_is_post_silu,
    const float* x,
    const float* gate,
    const float* w_up,
    const float* w_down_t,
    const float* folded_bias,
    const uint8_t* active_mask,
    float* out
) {
    if (tokens <= 0 || hidden <= 0 || inter <= 0) return;
    if (x == NULL || gate == NULL || w_up == NULL || w_down_t == NULL || out == NULL) return;

    float* const active_h = (float*)malloc((size_t)inter * sizeof(float));
    uint8_t* const is_open_row = (uint8_t*)malloc((size_t)inter * sizeof(uint8_t));
    if (active_h == NULL || is_open_row == NULL) {
        free(active_h);
        free(is_open_row);
        return;
    }

    for (int tok = 0; tok < tokens; ++tok) {
        const float* const x_row = x + (size_t)tok * (size_t)hidden;
        float* const out_row = out + (size_t)tok * (size_t)hidden;
        const size_t tok_inter = (size_t)tok * (size_t)inter;

        for (int j = 0; j < inter; ++j) {
            const float raw_g = gate[tok_inter + (size_t)j];
            const float gate_act = (gate_is_post_silu != 0) ? raw_g : cats_silu_f32(raw_g);
            const int is_open = cats_channel_is_open(
                gate_act,
                threshold,
                use_strict_lt,
                active_mask,
                tok_inter + (size_t)j
            );
            is_open_row[j] = (uint8_t)is_open;
            if (!is_open) {
                active_h[j] = 0.0f;
                continue;
            }

            const float* const up_row = w_up + (size_t)j * (size_t)hidden;
            float dot = 0.0f;

            for (int col = 0; col < hidden; ++col) {
                dot = fmaf(up_row[col], x_row[col], dot);
            }

            active_h[j] = gate_act * dot;
        }

        for (int col = 0; col < hidden; ++col) {
            out_row[col] = (folded_bias != NULL) ? folded_bias[col] : 0.0f;
        }

        for (int j = 0; j < inter; ++j) {
            if (is_open_row[j] == 0u) continue;
            const float act_val = active_h[j];
            const float* const down_row = w_down_t + (size_t)j * (size_t)hidden;

            for (int col = 0; col < hidden; ++col) {
                out_row[col] = fmaf(act_val, down_row[col], out_row[col]);
            }
        }
    }

    free(active_h);
    free(is_open_row);
}

void fitq2_cats_skip_from_acts(
    int tokens,
    int hidden,
    int inter,
    float threshold,
    int use_strict_lt,
    int gate_is_post_silu,
    const float* gate,
    const float* up_act,
    const float* w_down_t,
    const float* folded_bias,
    const uint8_t* active_mask,
    float* out
) {
    if (tokens <= 0 || hidden <= 0 || inter <= 0) return;
    if (gate == NULL || up_act == NULL || w_down_t == NULL || out == NULL) return;

    for (int tok = 0; tok < tokens; ++tok) {
        float* const out_row = out + (size_t)tok * (size_t)hidden;
        const size_t tok_inter = (size_t)tok * (size_t)inter;

        for (int col = 0; col < hidden; ++col) {
            out_row[col] = (folded_bias != NULL) ? folded_bias[col] : 0.0f;
        }

        for (int j = 0; j < inter; ++j) {
            const float raw_g = gate[tok_inter + (size_t)j];
            const float gate_act = (gate_is_post_silu != 0) ? raw_g : cats_silu_f32(raw_g);
            const int is_open = cats_channel_is_open(
                gate_act,
                threshold,
                use_strict_lt,
                active_mask,
                tok_inter + (size_t)j
            );
            if (!is_open) continue;

            const float act_val = gate_act * up_act[tok_inter + (size_t)j];
            const float* const down_row = w_down_t + (size_t)j * (size_t)hidden;

            for (int col = 0; col < hidden; ++col) {
                out_row[col] = fmaf(act_val, down_row[col], out_row[col]);
            }
        }
    }
}
