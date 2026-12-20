#include <math.h>
#include <stddef.h>
#include <stdint.h>

/* C99 CPU oracle: W4A16 ModelOpt NVFP4 block-diffusion drafter trio.
 *
 * Shared decode contract (all three kernels):
 *   - packed byte j of a weight row holds column 2*j in the low nibble and
 *     column 2*j+1 in the high nibble (K must be even);
 *   - E2M1 nibble magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6} with the top bit as
 *     the sign (nibble 8 is -0);
 *   - E4M3FN group scale: sign | 4-bit exponent (bias 7) | 3-bit mantissa,
 *     subnormal byte = m * 2^-9, pattern 0x7F / 0xFF decodes to NaN, and the
 *     finite maximum is 448 (byte 0x7E);
 *   - effective weight = e2m1(nibble) * e4m3fn(scale[n, k / group_size]) * scale2.
 *
 * Accumulation runs in double so every entrypoint is a tight oracle for an
 * independent FP64 reference; group_size must be even and every scale row
 * carries ceil(K / group_size) bytes when K is not an exact multiple.
 */

static const double kE2M1[16] = {
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

static double e4m3fn_decode(uint8_t b) {
    const int sgn = (b & 0x80u) ? -1 : 1;
    const int e = (b >> 3) & 15;
    const int m = b & 7;
    if (e == 0) return (double)sgn * ((double)m * 0.001953125); /* m * 2^-9 */
    if (e == 15 && m == 7) return NAN;                           /* E4M3FN NaN */
    return (double)sgn * ldexp((double)(8 + m), e - 10);         /* (1 + m/8) * 2^(e-7) */
}

/* FP64 dot of one decoded NVFP4 weight row against a dense activation row. */
static double nvfp4_row_dot(
    const uint8_t* q, const uint8_t* s, const float* x, int K, int group_size)
{
    const int half = K >> 1;
    const int gs_bytes = group_size >> 1;
    double acc = 0.0;
    int j = 0;
    int g = 0;
    while (j < half) {
        const int span = (half - j < gs_bytes) ? (half - j) : gs_bytes;
        const double sc = e4m3fn_decode(s[g]);
        for (int t = 0; t < span; ++t) {
            const uint8_t packed = q[j + t];
            const double w0 = kE2M1[(unsigned)(packed & 15u)];
            const double w1 = kE2M1[(unsigned)(packed >> 4)];
            const int c0 = 2 * (j + t);
            acc += sc * (w0 * (double)x[c0] + w1 * (double)x[c0 + 1]);
        }
        j += span;
        ++g;
    }
    return acc;
}

/* out[b][n] = scale2 * dot(decode(w_q[n], w_scale[n]), x[b]) with every packed
 * weight tile decoded once and reused across all activation rows. */
void dflash2_nvfp4_block_gemm_run(
    int B, int N, int K, int group_size,
    const float* x, const uint8_t* w_q, const uint8_t* w_scale,
    float scale2, float* out)
{
    if (B <= 0 || N <= 0 || K <= 0 || group_size <= 0 || (group_size & 1) || (K & 1)) return;
    if (x == NULL || w_q == NULL || w_scale == NULL || out == NULL) return;
    const double s2 = (double)scale2;
    const int half = K >> 1;
    const int gs_bytes = group_size >> 1;
    for (int n = 0; n < N; ++n) {
        const uint8_t* qr = w_q + (size_t)n * (size_t)half;
        const uint8_t* sr = w_scale + (size_t)n * (size_t)((K + group_size - 1) / group_size);
        for (int b0 = 0; b0 < B; b0 += 16) {
            const int nb = (B - b0 < 16) ? (B - b0) : 16;
            double acc[16];
            for (int b = 0; b < nb; ++b) acc[b] = 0.0;
            int j = 0;
            int g = 0;
            while (j < half) {
                const int span = (half - j < gs_bytes) ? (half - j) : gs_bytes;
                const double sc = e4m3fn_decode(sr[g]);
                for (int t = 0; t < span; ++t) {
                    const uint8_t packed = qr[j + t];
                    const double w0 = kE2M1[(unsigned)(packed & 15u)];
                    const double w1 = kE2M1[(unsigned)(packed >> 4)];
                    const int c0 = 2 * (j + t);
                    for (int b = 0; b < nb; ++b) {
                        const float* xr = x + (size_t)(b0 + b) * (size_t)K;
                        acc[b] += sc * (w0 * (double)xr[c0] + w1 * (double)xr[c0 + 1]);
                    }
                }
                j += span;
                ++g;
            }
            for (int b = 0; b < nb; ++b) {
                out[(size_t)(b0 + b) * (size_t)N + (size_t)n] = (float)(acc[b] * s2);
            }
        }
    }
}

/* Causal grouped dynamic convolution along the token axis:
 *   out[b][h] = sum_t (base_k[t][h] + dyn_w[b][t][h / group_size]) * row_t(b)[h],
 * where row_t(b) is x[b - (taps - 1 - t)] once that index is in range and, for a
 * negative index, row t of the prev_x [taps - 1, H] history tail when it is
 * provided (row taps - 2 is the most recent previous step). A negative index
 * with prev_x == NULL contributes zero (causal left-pad). */
void dflash2_grouped_dyn_conv_run(
    int B, int H, int taps, int group_size,
    const float* x, const float* base_k, const float* dyn_w,
    const float* prev_x, float* out)
{
    if (B <= 0 || H <= 0 || taps <= 0 || group_size <= 0) return;
    if (H % group_size != 0) return;
    if (x == NULL || base_k == NULL || dyn_w == NULL || out == NULL) return;
    const int ng = H / group_size;
    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            const int gcol = h / group_size;
            double acc = 0.0;
            for (int t = 0; t < taps; ++t) {
                const int bt = b - (taps - 1 - t);
                const float* row;
                if (bt >= 0) {
                    row = x + (size_t)bt * (size_t)H;
                } else if (prev_x != NULL && t < taps - 1) {
                    row = prev_x + (size_t)t * (size_t)H;
                } else {
                    continue; /* causal zero-pad with no history */
                }
                const double coeff =
                    (double)base_k[(size_t)t * (size_t)H + (size_t)h]
                    + (double)dyn_w[((size_t)b * (size_t)taps + (size_t)t) * (size_t)ng + (size_t)gcol];
                acc += coeff * (double)row[h];
            }
            out[(size_t)b * (size_t)H + (size_t)h] = (float)acc;
        }
    }
}

/* Sparse candidate-set NVFP4 vocabulary dot: gathers only the K_cand packed
 * rows named by cand_ids from the [V, H/2] head and applies the optional
 * softcap * tanh(v / softcap) squash when softcap > 0. */
void dflash2_sparse_nvfp4_head_run(
    int B, int K_cand, int H, int group_size,
    const uint8_t* head_q, const uint8_t* head_scale, float scale2,
    const float* x, const int32_t* cand_ids, float softcap, float* logits)
{
    if (B <= 0 || K_cand <= 0 || H <= 0 || group_size <= 0 || (group_size & 1) || (H & 1)) return;
    if (head_q == NULL || head_scale == NULL || x == NULL || cand_ids == NULL || logits == NULL) return;
    const double s2 = (double)scale2;
    const int nscale = (H + group_size - 1) / group_size;
    for (int b = 0; b < B; ++b) {
        const float* xb = x + (size_t)b * (size_t)H;
        for (int c = 0; c < K_cand; ++c) {
            const int64_t id = (int64_t)cand_ids[(size_t)b * (size_t)K_cand + (size_t)c];
            if (id < 0) {
                logits[(size_t)b * (size_t)K_cand + (size_t)c] = 0.0f;
                continue;
            }
            const uint8_t* qr = head_q + (size_t)id * (size_t)(H >> 1);
            const uint8_t* sr = head_scale + (size_t)id * (size_t)nscale;
            double v = nvfp4_row_dot(qr, sr, xb, H, group_size) * s2;
            if (softcap > 0.0f) {
                v = (double)softcap * tanh(v / (double)softcap);
            }
            logits[(size_t)b * (size_t)K_cand + (size_t)c] = (float)v;
        }
    }
}
