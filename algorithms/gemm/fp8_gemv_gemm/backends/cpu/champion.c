#include <math.h>
#include <stdint.h>

static float decode_fp8_e4m3(uint8_t v) {
    const int sign = (v & 0x80u) ? -1 : 1;
    const int exp = (v >> 3) & 0x0Fu;
    const int mant = v & 0x07u;
    if (exp == 0 && mant == 0) return 0.0f;
    if (exp == 15 && mant == 7) return 0.0f;
    if (exp == 0) return (float)sign * ldexpf((float)mant / 8.0f, -6);
    return (float)sign * ldexpf(1.0f + (float)mant / 8.0f, exp - 7);
}

/* C99 Champion: FP8 E4M3 block-scaled GEMV/GEMM. */
void fp8_gemv_gemm_run(
    int M,
    int N,
    int K,
    int block_size,
    const float* a,
    const uint8_t* w_fp8,
    const float* scales,
    float* out
) {
    const int blocks_per_row = K / block_size;
    for (int m = 0; m < M; ++m) {
        const float* a_row = a + m * K;
        float* c_row = out + m * N;
        for (int n = 0; n < N; ++n) {
            const uint8_t* w_row = w_fp8 + n * K;
            const float* s_row = scales + n * blocks_per_row;
            float acc = 0.0f;
            for (int b = 0; b < blocks_per_row; ++b) {
                const int k0 = b * block_size;
                float sub = 0.0f;
                for (int k = 0; k < block_size; ++k) {
                    sub += decode_fp8_e4m3(w_row[k0 + k]) * a_row[k0 + k];
                }
                acc += sub * s_row[b];
            }
            c_row[n] = acc;
        }
    }
}
