#include <math.h>
#include <stdlib.h>

/* C99 Champion: Fused GemmaRMSNorm + hyper_down + SiLU(1/hc). */
void hyper_mixer_run(
    int rows,
    int hc,
    int hidden_size,
    int low_rank,
    float eps,
    const float* hidden,
    const float* norm_w,
    const float* down_w,
    float* out
) {
    const int cols = hc * hidden_size;
    float* nx = (float*)malloc((size_t)cols * sizeof(float));
    if (!nx) return;
    const float silu_scale = 1.0f / (float)hc;

    for (int r = 0; r < rows; ++r) {
        const float* hr = hidden + (size_t)r * cols;
        for (int s = 0; s < hc; ++s) {
            const size_t soff = (size_t)s * hidden_size;
            float ss = 0.0f;
            for (int c = 0; c < hidden_size; ++c) {
                const float v = hr[soff + c];
                ss += v * v;
            }
            const float rinv = 1.0f / sqrtf(ss / (float)hidden_size + eps);
            for (int c = 0; c < hidden_size; ++c) {
                nx[soff + c] = hr[soff + c] * rinv * (1.0f + norm_w[soff + c]);
            }
        }
        for (int o = 0; o < low_rank; ++o) {
            const float* dw = down_w + (size_t)o * cols;
            float acc = 0.0f;
            for (int c = 0; c < cols; ++c) acc += nx[c] * dw[c];
            const float v = acc * silu_scale;
            out[(size_t)r * low_rank + o] = v / (1.0f + expf(-v));
        }
    }
    free(nx);
}

/* Single-pass fused residual update + stream mix + RMSNorm for the next block.
 * hidden_out may alias hidden (read-before-write per element). mix_w == NULL
 * means uniform 1/hc stream weights; norm_w == NULL is weightless RMSNorm;
 * unit_offset selects (1 + w) vs w scaling. */
void hyper_inject_residual_norm_run(
    int rows,
    int hc,
    int H,
    float eps,
    int unit_offset,
    int apply_sigmoid,
    const float* hidden,
    const float* block_out,
    const float* inject_w,
    const float* mix_w,
    const float* norm_w,
    float* hidden_out,
    float* norm_out
) {
    if (rows <= 0 || hc <= 0 || H <= 0) return;
    float* mix = (float*)malloc((size_t)H * sizeof(float));
    if (!mix) return;
    const float inv_hc = 1.0f / (float)hc;

    for (int r = 0; r < rows; ++r) {
        const float* hin = hidden + (size_t)r * hc * H;
        float* hrow = hidden_out + (size_t)r * hc * H;
        const float* brow = block_out + (size_t)r * H;
        for (int d = 0; d < H; ++d) mix[d] = 0.0f;

        for (int s = 0; s < hc; ++s) {
            float g = inject_w[(size_t)r * hc + s];
            if (apply_sigmoid) g = 1.0f / (1.0f + expf(-g));
            const float mw = mix_w ? mix_w[(size_t)r * hc + s] : inv_hc;
            const float* hin_s = hin + (size_t)s * H;
            float* hrow_s = hrow + (size_t)s * H;
            for (int d = 0; d < H; ++d) {
                const float v = hin_s[d] + g * brow[d];
                hrow_s[d] = v;
                mix[d] += v * mw;
            }
        }

        float ss = 0.0f;
        for (int d = 0; d < H; ++d) ss += mix[d] * mix[d];
        const float rinv = 1.0f / sqrtf(ss / (float)H + eps);
        float* nrow = norm_out + (size_t)r * H;
        for (int d = 0; d < H; ++d) {
            float w = 1.0f;
            if (norm_w) w = unit_offset ? 1.0f + norm_w[d] : norm_w[d];
            nrow[d] = mix[d] * rinv * w;
        }
    }
    free(mix);
}
