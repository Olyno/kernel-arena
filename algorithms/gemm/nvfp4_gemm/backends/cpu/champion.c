#include <stdint.h>

static const float E2M1_GEMM_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

/* C99 Champion: NVFP4 E2M1 group-quantized GEMM C[M,N] = A[M,K] @ B[N,K]^T. */
void nvfp4_gemm_run(
    int M,
    int N,
    int K,
    int group_size,
    const float* a,
    const uint8_t* b_packed,
    const float* b_scales,
    float* out
) {
    const int half_k = K / 2;
    const int groups = K / group_size;

    for (int m = 0; m < M; ++m) {
        const float* a_row = a + m * K;
        float* c_row = out + m * N;
        for (int n = 0; n < N; ++n) {
            const uint8_t* b_row = b_packed + n * half_k;
            const float* s_row = b_scales + n * groups;
            float acc = 0.0f;
            for (int g = 0; g < groups; ++g) {
                const int k0 = g * group_size;
                float g_acc = 0.0f;
                for (int p = 0; p < group_size / 2; ++p) {
                    const uint8_t byte = b_row[(k0 / 2) + p];
                    const float w0 = E2M1_GEMM_LUT[byte & 0x0Fu];
                    const float w1 = E2M1_GEMM_LUT[(byte >> 4) & 0x0Fu];
                    g_acc += w0 * a_row[k0 + p * 2] + w1 * a_row[k0 + p * 2 + 1];
                }
                acc += g_acc * s_row[g];
            }
            c_row[n] = acc;
        }
    }
}
