/* C99 Champion (ground-truth oracle): certified INT8 LM head argmax.
 *
 * The LM head is stored as per-row symmetric INT8: logit[v] = scale[v] * <qw[v], x>.
 * The oracle scans the whole vocabulary in FP64 and selects argmax(logit[v] + temp*G[v])
 * with per-token Gumbel(0,1) noise G[v] drawn from an inline Philox4x32-10 stream keyed by
 * (seed, row, token). temp = 0 degenerates to exact greedy argmax; temp > 0 reproduces
 * softmax(logit / temp) sampling without ever materializing logits (Gumbel-Max).
 * The CUDA champion certifies the identical selection with FP64 Cauchy-Schwarz/Higham
 * upper bounds (|logit[v]| <= scale[v]*||qw[v]||_2*||x||_2) instead of an exhaustive scan;
 * ties resolve to the lowest token id on every backend.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define CERT_PHILOX_SEED 0x9E3779B97F4A7C15ull
#define CERT_GUMBEL_SALT 0x474D424Cu /* GMBL */

/* Philox4x32-10 round structure shared verbatim with the engine sampler and the CUDA
 * champion (nie_sampler_common.cuh layout): 32-bit multipliers 0xD2511F53 / 0xCD9E8D57,
 * key schedule +0x9E3779B9 / +0xBB67AE85, outputs are lanes c0, c1. */
static void cert_philox_4x32_10(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint64_t seed, uint32_t* out0,
    uint32_t* out1
) {
    uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFull);
    uint32_t k1 = (uint32_t)(seed >> 32);
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = 0xD2511F53ull * (uint64_t)c0;
        const uint64_t p1 = 0xCD9E8D57ull * (uint64_t)c2;
        const uint32_t hi0 = (uint32_t)(p0 >> 32);
        const uint32_t lo0 = (uint32_t)p0;
        const uint32_t hi1 = (uint32_t)(p1 >> 32);
        const uint32_t lo1 = (uint32_t)p1;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    *out0 = c0;
    *out1 = c1;
}

static double cert_philox_uniform(uint64_t seed, uint32_t row, uint32_t token)
{
    uint32_t w0 = 0u, w1 = 0u;
    cert_philox_4x32_10(row, 0u, token, CERT_GUMBEL_SALT, seed, &w0, &w1);
    const uint64_t u53 = ((uint64_t)w0 << 21) | ((uint64_t)w1 >> 11);
    return ((double)u53 + 0.5) / 9007199254740992.0; /* in (0, 1): never 0, never 1 */
}

double cert_gumbel(uint64_t seed, uint32_t row, uint32_t token)
{
    const double u = cert_philox_uniform(seed, row, token);
    return -log(-log(u));
}

void cert_int8_lmhead_run(
    int rows,
    int vocab,
    int dim,
    float temp,
    const float* x,
    const int8_t* qw,
    const float* scale,
    float* out
) {
    const double T = (double)temp;
    for (int r = 0; r < rows; ++r) {
        const float* x_row = x + (size_t)r * (size_t)dim;
        int best_id = 0;
        double best_noised = 0.0;
        double best_logit = 0.0;
        for (int v = 0; v < vocab; ++v) {
            const int8_t* w_row = qw + (size_t)v * (size_t)dim;
            double dot = 0.0;
            for (int d = 0; d < dim; ++d) {
                dot += (double)w_row[d] * (double)x_row[d];
            }
            const double logit = (double)scale[v] * dot;
            const double g = (T == 0.0) ? 0.0 : T * cert_gumbel(CERT_PHILOX_SEED, (uint32_t)r, (uint32_t)v);
            const double noised = logit + g;
            if (v == 0 || noised > best_noised) { /* strict >: ties keep the lowest id */
                best_noised = noised;
                best_logit = logit;
                best_id = v;
            }
        }
        out[r * 2] = (float)best_id;
        out[r * 2 + 1] = (float)best_logit;
    }
}
