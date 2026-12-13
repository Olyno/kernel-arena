#include <math.h>

/* C99 Champion: Fused RMSNorm + Partial RoPE (ref: engine/backend/cpu_backend.c). */
void rmsnorm_rope_run(
    int B,
    int H,
    int D,
    int rope_dim,
    float eps,
    const float* x,
    const float* weight,
    const float* cos_tab,
    const float* sin_tab,
    float* out
) {
    const int half_rope = rope_dim / 2;
    for (int b = 0; b < B; ++b) {
        const float* c_ptr = cos_tab + b * half_rope;
        const float* s_ptr = sin_tab + b * half_rope;
        for (int h = 0; h < H; ++h) {
            const int base = (b * H + h) * D;
            float sq_sum = 0.0f;
            for (int d = 0; d < D; ++d) {
                const float v = x[base + d];
                sq_sum += v * v;
            }
            const float inv_rms = 1.0f / sqrtf(sq_sum / (float)D + eps);
            for (int i = 0; i < half_rope; ++i) {
                const float x0 = x[base + 2 * i] * inv_rms * weight[2 * i];
                const float x1 = x[base + 2 * i + 1] * inv_rms * weight[2 * i + 1];
                const float cv = c_ptr[i];
                const float sv = s_ptr[i];
                out[base + 2 * i] = x0 * cv - x1 * sv;
                out[base + 2 * i + 1] = x0 * sv + x1 * cv;
            }
            for (int d = rope_dim; d < D; ++d) {
                out[base + d] = x[base + d] * inv_rms * weight[d];
            }
        }
    }
}
