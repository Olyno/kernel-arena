#include <stddef.h>
#include <math.h>

/* C99 Champion: ViT fused Linear + bias + exact erf GELU (ref: engine/cuda/nie_vision.cu). */
void vit_vision_run(
    int m,
    int n,
    int k,
    const float* a,
    const float* w,
    const float* bias,
    float* out
) {
    const float inv_sqrt2 = 0.7071067811865475f;
    for (int r = 0; r < m; ++r) {
        const float* ar = a + (size_t)r * k;
        float* cr = out + (size_t)r * n;
        for (int c = 0; c < n; ++c) {
            const float* wr = w + (size_t)c * k;
            float acc = bias ? bias[c] : 0.0f;
            for (int i = 0; i < k; ++i) acc += ar[i] * wr[i];
            cr[c] = 0.5f * acc * (1.0f + erff(acc * inv_sqrt2));
        }
    }
}
