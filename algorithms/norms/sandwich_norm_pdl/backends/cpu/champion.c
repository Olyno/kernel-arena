/* Arena CPU champion: fused centered sandwich RMSNorm + residual add +
 * next-sublayer pre-RMSNorm + round-to-nearest-even BF16 pack.
 *
 * sandwich_add_norm_pack_run:
 *   rstd_post = 1 / sqrt(mean_j(y[b,j]^2) + eps_post)
 *   eff_post[j] = (unit_offset ? 1 + w_post[j] : w_post[j])
 *   x[b,j] += y[b,j] * rstd_post * eff_post[j]              (in place)
 *   when w_next != NULL:
 *     rstd_next = 1 / sqrt(mean_j(x[b,j]^2) + eps_next)     (updated x)
 *     eff_next[j] = (unit_offset ? 1 + w_next[j] : w_next[j])
 *     out_f32[b,j]  = x[b,j] * rstd_next * eff_next[j]
 *     out_bf16[b,j] = bf16_rne(out_f32[b,j])                (uint16 bits)
 *
 * sandwich_ffn_end_run: same fusion with independent post/final offset flags
 * so the final-layer output norm can apply plain w (final_unit_offset = 0)
 * while the post-sublayer norm keeps 1 + w (post_unit_offset = 1).
 *
 * Strict row independence: every row reduces its sums alone in ascending
 * column order, so B=1 and any larger batch produce bit-identical rows.
 */

#include <math.h>
#include <stdint.h>
#include <string.h>

static uint16_t bf16_rne(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    /* Preserve NaN quiet-ness; RNE round-trick is exact for all other patterns. */
    if (((u >> 23) & 0xFFu) == 0xFFu && (u & 0x7FFFFFu) != 0u) {
        return (uint16_t)(((u >> 16) | 0x0040u) & 0xFFFFu);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u >> 16) & 0xFFFFu);
}

static float eff_weight(float w, int unit_offset) {
    return unit_offset ? (1.0f + w) : w;
}

static float rstd_of(const float* row, int H, float eps) {
    double sq = 0.0;
    for (int j = 0; j < H; ++j) {
        const double v = (double)row[j];
        sq += v * v;
    }
    return 1.0f / sqrtf((float)(sq / (double)H) + eps);
}

static void sandwich_core(
    int B,
    int H,
    float eps_post,
    float eps_next,
    int post_unit_offset,
    int final_unit_offset,
    float* x,
    const float* y,
    const float* w_post,
    const float* w_next,
    uint16_t* out_bf16,
    float* out_f32
) {
    if (B <= 0 || H <= 0 || x == NULL || y == NULL || w_post == NULL) {
        return;
    }
    for (int b = 0; b < B; ++b) {
        float* xb = x + (size_t)b * (size_t)H;
        const float* yb = y + (size_t)b * (size_t)H;

        /* Post-sublayer centered RMSNorm on y + residual add into x. */
        const float rstd_post = rstd_of(yb, H, eps_post);
        for (int j = 0; j < H; ++j) {
            xb[j] += yb[j] * rstd_post * eff_weight(w_post[j], post_unit_offset);
        }
        if (w_next == NULL) {
            continue;
        }

        /* Next-sublayer pre-norm on the updated residual + BF16 pack. */
        const float rstd_next = rstd_of(xb, H, eps_next);
        uint16_t* ob = out_bf16 ? (out_bf16 + (size_t)b * (size_t)H) : NULL;
        float* of = out_f32 ? (out_f32 + (size_t)b * (size_t)H) : NULL;
        for (int j = 0; j < H; ++j) {
            const float v = xb[j] * rstd_next * eff_weight(w_next[j], final_unit_offset);
            if (of != NULL) {
                of[j] = v;
            }
            if (ob != NULL) {
                ob[j] = bf16_rne(v);
            }
        }
    }
}

void sandwich_add_norm_pack_run(
    int B,
    int H,
    float eps_post,
    float eps_next,
    int unit_offset,
    float* x,
    const float* y,
    const float* w_post,
    const float* w_next,
    uint16_t* out_bf16,
    float* out_f32
) {
    sandwich_core(B, H, eps_post, eps_next, unit_offset, unit_offset,
        x, y, w_post, w_next, out_bf16, out_f32);
}

void sandwich_ffn_end_run(
    int B,
    int H,
    float eps_post,
    float eps_next,
    int post_unit_offset,
    int final_unit_offset,
    float* x,
    const float* y,
    const float* w_post,
    const float* w_next,
    uint16_t* out_bf16,
    float* out_f32
) {
    sandwich_core(B, H, eps_post, eps_next, post_unit_offset, final_unit_offset,
        x, y, w_post, w_next, out_bf16, out_f32);
}
