/* Geometry-parameterized C99 oracle for batched speculative native MXFP4 expert verify GEMV.
 *
 * Row r of the (N x K) FP4 weight table is K/32 blocks of 32 E2M1 weights, each block:
 *   - 16 packed bytes at w_q4[r*(K/2) + g*16]: low nibble of byte i is weight 2*i,
 *     high nibble is weight 2*i + 1, decoded through the exact FP4 E2M1 magnitude
 *     set {0, 0.5, 1, 1.5, 2, 3, 4, 6} with the nibble's bit 3 as sign.
 *   - 1 scale byte at w_scale[r*(K/32) + g], a UE8M0 power-of-two exponent byte.
 *
 * One weight pass serves B speculative tokens (contract 1 <= B <= 12): every block is
 * decoded once and the register accumulator bank acc[12] folds each token's dot product
 * into the same pass. A row whose verify_mask byte is 0 issues no weight loads at all
 * (expert already verified exact in RAM, or inactive) and writes 0.0f for every token,
 * so the output stays dense while the skipped weight traffic disappears.
 *
 * Accumulation order per token: weights in strict index order inside a block, a
 * per-block dot product, then acc = fma(ue8m0_scale(block), dot, acc) across blocks --
 * bit-reproducible against an independent reference with the same arithmetic order.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

/* FP4 E2M1: magnitudes for nibble value mod 8. */
static const float kE2M1Mag[8] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f
};

static float e2m1_decode(unsigned nib) {
    const float mag = kE2M1Mag[nib & 7u];
    return (nib & 8u) ? -mag : mag;
}

/* UE8M0 scale 2^(e-127) for every finite exponent byte. The byte 0xFF is reserved
 * (NaN) by the E8M0 encoding; it is folded to a zero block (scale 0.0f) so outputs
 * stay finite. This rule is bit-identical on every backend (CUDA applies it in the
 * same place in the arithmetic chain). */
static float ue8m0_scale(unsigned e) {
    if (e == 255u) return 0.0f;
    return ldexpf(1.0f, (int)e - 127);
}

void subspec_verify_gemv_run(
    int N, int K, int B,
    const float* x, const uint8_t* w_q4, const uint8_t* w_scale,
    const uint8_t* verify_mask, float* out)
{
    const int nblk = K / 32;
    for (int row = 0; row < N; ++row) {
        if (verify_mask != NULL && verify_mask[row] == 0u) {
            for (int b = 0; b < B; ++b) {
                out[(size_t)b * (size_t)N + (size_t)row] = 0.0f;
            }
            continue;
        }
        const uint8_t* qrow = w_q4 + (size_t)row * (size_t)(K / 2);
        const uint8_t* srow = w_scale + (size_t)row * (size_t)nblk;
        float acc[12];
        for (int b = 0; b < B; ++b) acc[b] = 0.0f;
        for (int g = 0; g < nblk; ++g) {
            const uint8_t* bp = qrow + g * 16;
            float part[12];
            for (int b = 0; b < B; ++b) part[b] = 0.0f;
            for (int i = 0; i < 16; ++i) {
                const unsigned byte = bp[i];
                const float w_lo = e2m1_decode(byte & 0xFu);
                const float w_hi = e2m1_decode(byte >> 4);
                for (int b = 0; b < B; ++b) {
                    const float* xb = x + (size_t)b * (size_t)K + (size_t)g * 32;
                    part[b] = fmaf(w_lo, xb[2 * i], part[b]);
                    part[b] = fmaf(w_hi, xb[2 * i + 1], part[b]);
                }
            }
            const float scale = ue8m0_scale(srow[g]);
            for (int b = 0; b < B; ++b) acc[b] = fmaf(scale, part[b], acc[b]);
        }
        for (int b = 0; b < B; ++b) out[(size_t)b * (size_t)N + (size_t)row] = acc[b];
    }
}
