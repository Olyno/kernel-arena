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
