#include <stdint.h>

static const float E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

/* C99 Champion: NVFP4 E2M1 group-quantized GEMV (ref: engine/backend/cpu_backend.c). */
void nvfp4_gemv_run(
    int N,
    int K,
    int group_size,
    const float* x,
    const uint8_t* w_packed,
    const float* scales,
    float* out
) {
    const int half_k = K / 2;
    const int groups_per_row = K / group_size;

    for (int row = 0; row < N; ++row) {
        const uint8_t* row_bytes = w_packed + row * half_k;
        const float* row_scales = scales + row * groups_per_row;
        float acc = 0.0f;

        for (int g = 0; g < groups_per_row; ++g) {
            const float s = row_scales[g];
            const int k_start = g * group_size;
            float g_acc = 0.0f;
            for (int p = 0; p < group_size / 2; ++p) {
                const uint8_t b = row_bytes[(k_start / 2) + p];
                const float w0 = E2M1_LUT[b & 0x0Fu];
                const float w1 = E2M1_LUT[(b >> 4) & 0x0Fu];
                const int k0 = k_start + p * 2;
                g_acc += w0 * x[k0] + w1 * x[k0 + 1];
            }
            acc += g_acc * s;
        }
        out[row] = acc;
    }
}
