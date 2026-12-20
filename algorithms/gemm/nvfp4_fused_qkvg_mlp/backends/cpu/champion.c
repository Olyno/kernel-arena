#include <math.h>
#include <stdint.h>
#include <stddef.h>

/* C99 CPU oracle for dense ModelOpt-style NVFP4 fused projections.
 *
 * Weights are packed E2M1 nibbles (low nibble = even column, high nibble =
 * odd column) with one F8_E4M3FN block-scale code per group_size columns and
 * one shared FP32 scale2 for the whole fused row group. The effective weight
 * is e2m1(nibble) * e4m3fn(code) * scale2; every dot below accumulates the
 * raw E2M1 cross-products per group and folds the block scale once, which is
 * algebraically identical and keeps the oracle bit-reproducible against a
 * straight sequential reference. */

static const float E2M1_LUT[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

/* F8_E4M3FN: sign, exponent bias 7, subnormal step 2^-9, max 448 at 0x7E;
 * 0x7F / 0xFF are the only NaN codes and decode to NaN. */
static float e4m3fn_decode(uint8_t c)
{
    const uint32_t e = ((uint32_t)c >> 3) & 0x0Fu;
    const uint32_t m = (uint32_t)c & 0x07u;
    const float sign = (c & 0x80u) ? -1.0f : 1.0f;
    if (e == 15u && m == 7u) {
        return NAN;
    }
    const float mag = (e == 0u)
        ? (float)m * 0x1p-9f
        : ldexpf(1.0f + 0.125f * (float)m, (int)e - 7);
    return sign * mag;
}

static float nvfp4_dot_row(
    int row, int m, int K, int group_size, float scale2,
    const float* x, const uint8_t* w_packed, const uint8_t* scales)
{
    const int half_k = K / 2;
    const int groups = K / group_size;
    const uint8_t* wrow = w_packed + (size_t)row * (size_t)half_k;
    const uint8_t* srow = scales + (size_t)row * (size_t)groups;
    const float* xr = x + (size_t)m * (size_t)K;
    float acc = 0.0f;

    for (int g = 0; g < groups; ++g) {
        const int k0 = g * group_size;
        const int b0 = k0 / 2;
        float d = 0.0f;
        for (int p = 0; p < group_size / 2; ++p) {
            const uint8_t byte = wrow[b0 + p];
            d = fmaf(E2M1_LUT[byte & 0x0Fu], xr[k0 + 2 * p], d);
            d = fmaf(E2M1_LUT[(byte >> 4) & 0x0Fu], xr[k0 + 2 * p + 1], d);
        }
        acc = fmaf(d, e4m3fn_decode(srow[g]) * scale2, acc);
    }
    return acc;
}

/* [gate, up] + SwiGLU: rows [0, N/2) are gate, rows [N/2, N) are up.
 * out[m * (N/2) + i] = silu(gate_dot) * up_dot. */
void nvfp4_fused_gate_up_swiglu_run(
    int M, int N, int K, int group_size, float scale2,
    const float* x, const uint8_t* w_packed, const uint8_t* scales, float* out)
{
    if (M <= 0 || N < 2 || (N & 1) || K <= 0 || group_size <= 0
        || (K % group_size) != 0) {
        return;
    }
    const int half = N / 2;
    for (int m = 0; m < M; ++m) {
        for (int i = 0; i < half; ++i) {
            const float gate = nvfp4_dot_row(i, m, K, group_size, scale2, x, w_packed, scales);
            const float up = nvfp4_dot_row(i + half, m, K, group_size, scale2, x, w_packed, scales);
            out[(size_t)m * (size_t)half + (size_t)i] =
                (gate / (1.0f + expf(-gate))) * up;
        }
    }
}

/* Concatenated [Q, K, V, G] projection over one shared activation read:
 * out[m * N_tot + r] = dot(effective row r, x_m). */
void nvfp4_fused_qkvg_run(
    int M, int N_tot, int K, int group_size, float scale2,
    const float* x, const uint8_t* w_packed, const uint8_t* scales, float* out)
{
    if (M <= 0 || N_tot <= 0 || K <= 0 || group_size <= 0
        || (K % group_size) != 0) {
        return;
    }
    for (int m = 0; m < M; ++m) {
        for (int r = 0; r < N_tot; ++r) {
            out[(size_t)m * (size_t)N_tot + (size_t)r] =
                nvfp4_dot_row(r, m, K, group_size, scale2, x, w_packed, scales);
        }
    }
}
