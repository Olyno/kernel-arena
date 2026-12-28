#include <math.h>
#include <stddef.h>
#include <stdint.h>

static const float kLloyd2Lut[4] = {
    -1.5104176f,
    -0.4527800f,
    0.4527800f,
    1.5104176f
};

static const float kWht32Scale = 0.17677669529663688f;

static float eaq2_fp8_e4m3_to_f32(uint8_t byte_val) {
    const uint32_t sign = (uint32_t)(byte_val & 0x80u) << 24;
    const uint32_t exp = (uint32_t)(byte_val >> 3) & 0x0Fu;
    const uint32_t mant = (uint32_t)(byte_val & 0x07u);
    if (exp == 0x0Fu && mant == 0x07u) return NAN;
    if (exp == 0u) {
        if (mant == 0u) return sign ? -0.0f : 0.0f;
        const float mag = ldexpf((float)mant / 8.0f, -6);
        return sign ? -mag : mag;
    }
    const float mag = ldexpf(1.0f + ((float)mant / 8.0f), (int)exp - 7);
    return sign ? -mag : mag;
}

static void eaq2_fwht32_inplace(float* vec) {
    for (int stride = 1; stride < 32; stride <<= 1) {
        for (int i = 0; i < 32; i += stride * 2) {
            for (int j = 0; j < stride; ++j) {
                const float a = vec[i + j];
                const float b = vec[i + j + stride];
                vec[i + j] = a + b;
                vec[i + j + stride] = a - b;
            }
        }
    }
    for (int i = 0; i < 32; ++i) vec[i] *= kWht32Scale;
}

/* C99 Reference: EAQ2 2-bit Lloyd-Max GEMV with FP8 E4M3FN group-64 scaling
 * and optional orthonormal WHT-32 activation rotation. */
void eaq2_gemv_m4_run(
    int M,
    int N,
    int K,
    int use_wht32,
    const float* x,
    const uint8_t* w_q,
    const uint8_t* s_fp8,
    float* out
) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int n_bytes = (K + 3) / 4;
    const int n_grp = (K + 63) / 64;
    const int full_blocks = K / 32;

    for (int m = 0; m < M; ++m) {
        const float* x_row = x + (size_t)m * (size_t)K;
        float* y_row = out + (size_t)m * (size_t)N;
        for (int n = 0; n < N; ++n) {
            const uint8_t* w_row = w_q + (size_t)n * (size_t)n_bytes;
            const uint8_t* s_row = s_fp8 + (size_t)n * (size_t)n_grp;
            float acc = 0.0f;

            for (int g = 0; g < n_grp; ++g) {
                const int k0 = g * 64;
                const int g_len = (K - k0 < 64) ? (K - k0) : 64;
                const float sc = eaq2_fp8_e4m3_to_f32(s_row[g]);
                float x_buf[64];
                for (int i = 0; i < g_len; ++i) x_buf[i] = x_row[k0 + i];
                if (use_wht32) {
                    const int blk0 = g * 2;
                    if (blk0 < full_blocks) eaq2_fwht32_inplace(x_buf);
                    if (blk0 + 1 < full_blocks) eaq2_fwht32_inplace(x_buf + 32);
                }

                float g_acc = 0.0f;
                for (int i = 0; i < g_len; ++i) {
                    const int abs_k = k0 + i;
                    const uint32_t code = ((uint32_t)w_row[abs_k >> 2] >> ((abs_k & 3) * 2)) & 3u;
                    g_acc += kLloyd2Lut[code] * x_buf[i];
                }
                acc += g_acc * sc;
            }
            y_row[n] = acc;
        }
    }
}
