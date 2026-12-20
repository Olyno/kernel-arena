/*
 * CoS-VQ + BARQ sub-2-bit vector-quantized MoE GEMV — CPU C99 oracle.
 *
 * out[r] = sum_k w[r, k] * x[k] with
 *   w[r, k] = row_scale[r] * gain_lut[gain_nibble(r, sv)] * codebook[idx(r, sv) * 16 + j]
 *           + res_alpha[r * (K / 128) + g] * (res_bit(r, k) ? +1.0f : -1.0f)
 * where sv = k / 16, j = k % 16, g = k / 128.
 *
 * Storage layout (bitwise contract shared with the sm_121a champion):
 *   idx      : uint8 per 16-weight subvector, row-major; value selects one of the
 *              256 shared codebook directions (256 * 16 float, 16 KiB) — 0.5 bpw.
 *   gains_q  : uint8 packing two 4-bit radial-gain nibbles; subvector slot s
 *              (global, row-major) lives in byte s / 2, low nibble when s is even
 *              and high nibble when s is odd — 0.25 bpw.
 *   gain_lut : affine 4-bit LUT, gain(n) = 0.5f + 0.25f * n (16 entries, 64 B);
 *              every entry is exactly representable in FP32.
 *   res_bits : BARQ 1-bit residual sign bitplane, row-major over weights, LSB-first
 *              inside each byte: bit of weight k is (res_bits[k8] >> (k & 7)) & 1
 *              with k8 = (r * K + k) / 8 — 1.0 bpw.
 *   res_alpha: one FP32 residual alpha per (row, 128-weight group) — scale overhead.
 *
 * Weight rate is 0.5 + 0.25 + 1.0 = 1.75 bpw plus per-group/per-row scale
 * overhead (< 2.0 bpw total). The dequantized product chain
 * ((row_scale * gain) * cb + alpha * sign) * x is evaluated in this exact
 * operation order on every backend so per-weight values are bitwise aligned.
 */
#include <stddef.h>
#include <stdint.h>

#define COSVQ_CB_ROWS 256u
#define COSVQ_SUBVEC 16u
#define COSVQ_GROUP 128u
#define COSVQ_SV_PER_GROUP (COSVQ_GROUP / COSVQ_SUBVEC)

/* Affine 4-bit radial-gain LUT: 16 exactly-representable FP32 entries. */
static float cosvq_gain_lut(unsigned nib)
{
    return 0.5f + 0.25f * (float)(nib & 0x0Fu);
}

/* 4-bit radial gain of global subvector slot `sv` (low nibble on even slots). */
static unsigned cosvq_gain_nibble(const uint8_t *gains_q, size_t sv)
{
    const unsigned byte = gains_q[sv >> 1];
    return (sv & 1u) ? (byte >> 4) : (byte & 0x0Fu);
}

void cosvq_barq_gemv_run(
    int N,
    int K,
    const float *x,
    const float *codebook,
    const uint8_t *idx,
    const uint8_t *gains_q,
    const float *row_scale,
    const uint8_t *res_bits,
    const float *res_alpha,
    float *out
)
{
    if (N <= 0 || K < 128 || (K & 127) != 0) {
        return;
    }
    const size_t groups = (size_t)K / COSVQ_GROUP;
    const size_t svs_per_row = (size_t)K / COSVQ_SUBVEC;

    for (int r = 0; r < N; ++r) {
        const float rs = row_scale[r];
        const size_t row_sv0 = (size_t)r * svs_per_row;
        const size_t row_bit0 = (size_t)r * (size_t)K;
        float acc = 0.0f;
        for (size_t g = 0; g < groups; ++g) {
            const float alpha = res_alpha[(size_t)r * groups + g];
            for (size_t s = 0; s < COSVQ_SV_PER_GROUP; ++s) {
                const size_t sv = g * COSVQ_SV_PER_GROUP + s;
                const float gain = cosvq_gain_lut(cosvq_gain_nibble(gains_q, row_sv0 + sv));
                const float *cb = codebook + (size_t)idx[row_sv0 + sv] * COSVQ_SUBVEC;
                const size_t k0 = sv * COSVQ_SUBVEC;
                const float base = rs * gain;
                float a0 = acc;
                for (unsigned j = 0; j < COSVQ_SUBVEC; ++j) {
                    const size_t bit = row_bit0 + k0 + j;
                    const int sign_bit = (res_bits[bit >> 3] >> (bit & 7u)) & 1u;
                    const float w = (base * cb[j]) + (sign_bit ? alpha : -alpha);
                    a0 += w * x[k0 + j];
                }
                acc = a0;
            }
        }
        out[r] = acc;
    }
}
