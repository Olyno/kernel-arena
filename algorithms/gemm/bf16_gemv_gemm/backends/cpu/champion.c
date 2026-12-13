#include <stdint.h>
#include <string.h>

static float round_to_bf16_f32(float v) {
    uint32_t u = 0;
    memcpy(&u, &v, sizeof(u));
    const uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    u = (u + bias) & 0xFFFF0000u;
    float out = 0.0f;
    memcpy(&out, &u, sizeof(out));
    return out;
}

/* C99 Champion: BF16-rounded batched GEMV/GEMM. */
void bf16_gemv_gemm_run(
    int M,
    int N,
    int K,
    const float* a,
    const float* w,
    float* out
) {
    for (int m = 0; m < M; ++m) {
        const float* a_row = a + m * K;
        float* c_row = out + m * N;
        for (int n = 0; n < N; ++n) {
            const float* w_row = w + n * K;
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += round_to_bf16_f32(a_row[k]) * round_to_bf16_f32(w_row[k]);
            }
            c_row[n] = acc;
        }
    }
}
