/* Deterministic C99 CPU oracle for certified exact NVFP4 LM head screening
 * and 2D-split mul+tanh softcap epilogue.
 *
 * cert_nvfp4_lmhead_run:
 *   Computes exact packed E2M1/E4M3FN row dot products with optional certified
 *   Cauchy-Schwarz pruning (row_l2_bound[v] >= ||W[v]||_2; rows whose upper
 *   bound ||x[b]||_2 * row_l2_bound[v] is strictly below the current top-K
 *   threshold are mathematically impossible to enter top-K and safely skipped).
 *   When softcap > 0, applies softcap * tanh(z / softcap) (strictly monotonic,
 *   so exact top-K and argmax order are preserved). Ties break by lower v.
 *
 * softcap_mul_tanh_run:
 *   In-place logits[t, c] = softcap * tanh((logits[t, c] * mul_scale) / softcap)
 *   for softcap > 0, else logits[t, c] *= mul_scale.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static const float CLM_E2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static float clm_e4m3(uint8_t c)
{
    const uint32_t e = ((uint32_t)c >> 3) & 0x0Fu;
    const uint32_t m = (uint32_t)c & 0x07u;
    const float sgn = (c & 0x80u) ? -1.0f : 1.0f;
    if (e == 15u && m == 7u) {
        return NAN;
    }
    const float mag = (e == 0u)
        ? (float)m * 0x1p-9f
        : ldexpf(1.0f + 0.125f * (float)m, (int)e - 7);
    return sgn * mag;
}

static float clm_softcap(float z, float softcap)
{
    return (softcap > 0.0f) ? (softcap * tanhf(z / softcap)) : z;
}

static void clm_insert_topk(
    int topk, int32_t* ids, float* vals, int cand_id, float cand_val)
{
    int pos = -1;
    for (int i = 0; i < topk; ++i) {
        if (ids[i] < 0 || cand_val > vals[i]
            || (cand_val == vals[i] && cand_id < ids[i])) {
            pos = i;
            break;
        }
    }
    if (pos < 0) {
        return;
    }
    for (int i = topk - 1; i > pos; --i) {
        ids[i] = ids[i - 1];
        vals[i] = vals[i - 1];
    }
    ids[pos] = (int32_t)cand_id;
    vals[pos] = cand_val;
}

void cert_nvfp4_lmhead_run(
    int B, int V, int K, int group_size, int topk,
    float scale2, float softcap,
    const float* x,
    const uint8_t* w_packed, const uint8_t* w_scales,
    const float* row_l2_bound,
    int32_t* out_ids, float* out_vals)
{
    if (B <= 0 || V <= 0 || K <= 0 || group_size <= 0 || (K % group_size) != 0
        || topk <= 0 || !x || !w_packed || !w_scales || !out_ids || !out_vals) {
        return;
    }
    const int half_k = K / 2;
    const int groups = K / group_size;

    for (int b = 0; b < B; ++b) {
        const float* xb = x + (size_t)b * (size_t)K;
        int32_t* bi = out_ids + (size_t)b * (size_t)topk;
        float* bv = out_vals + (size_t)b * (size_t)topk;
        for (int t = 0; t < topk; ++t) {
            bi[t] = -1;
            bv[t] = -INFINITY;
        }
        double xsq = 0.0;
        for (int d = 0; d < K; ++d) {
            xsq += (double)xb[d] * (double)xb[d];
        }
        const float x_norm = (float)sqrt(xsq);

        for (int v = 0; v < V; ++v) {
            if (row_l2_bound && bi[topk - 1] >= 0) {
                const float ub = clm_softcap(x_norm * row_l2_bound[v], softcap);
                if (ub < bv[topk - 1]) {
                    continue;
                }
            }
            const uint8_t* wr = w_packed + (size_t)v * (size_t)half_k;
            const uint8_t* sr = w_scales + (size_t)v * (size_t)groups;
            float acc = 0.0f;
            for (int g = 0; g < groups; ++g) {
                const int k0 = g * group_size;
                const int b0 = k0 / 2;
                float d = 0.0f;
                for (int p = 0; p < group_size / 2; ++p) {
                    const uint8_t byte = wr[b0 + p];
                    d = fmaf(CLM_E2M1[byte & 0x0Fu], xb[k0 + 2 * p], d);
                    d = fmaf(CLM_E2M1[(byte >> 4) & 0x0Fu], xb[k0 + 2 * p + 1], d);
                }
                acc = fmaf(d, clm_e4m3(sr[g]) * scale2, acc);
            }
            const float val = clm_softcap(acc, softcap);
            clm_insert_topk(topk, bi, bv, v, val);
        }
    }
}

void softcap_mul_tanh_run(
    int n_tokens, int n_cols,
    float mul_scale, float softcap,
    float* logits)
{
    if (n_tokens <= 0 || n_cols <= 0 || !logits) {
        return;
    }
    const size_t total = (size_t)n_tokens * (size_t)n_cols;
    if (softcap > 0.0f) {
        const float inv_cap = 1.0f / softcap;
        for (size_t i = 0; i < total; ++i) {
            logits[i] = softcap * tanhf((logits[i] * mul_scale) * inv_cap);
        }
    } else {
        for (size_t i = 0; i < total; ++i) {
            logits[i] *= mul_scale;
        }
    }
}
