#include <math.h>
#include <stdlib.h>

static float sigmoid_cpu(float v) {
    return 1.0f / (1.0f + expf(-v));
}

void hc4_sinkhorn_rmsnorm_quant_run(
    int rows,
    int hc,
    int dim,
    int sinkhorn_iters,
    float norm_eps,
    float hc_eps,
    const float* x,
    const float* hc_fn,
    const float* hc_scale,
    const float* hc_base,
    const float* norm_w,
    const float* pre_mix,
    float* out
) {
    const int hc_dim = hc * dim;
    const int mix_hc = (2 + hc) * hc;
    const int out_stride = dim + mix_hc;

    float* mixes = (float*)malloc((size_t)mix_hc * sizeof(float));
    float* comb = (float*)malloc((size_t)(hc * hc) * sizeof(float));
    float* collapsed = (float*)malloc((size_t)dim * sizeof(float));
    if (!mixes || !comb || !collapsed) {
        free(mixes);
        free(comb);
        free(collapsed);
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const float* x_r = x + (size_t)r * hc_dim;
        float* o_r = out + (size_t)r * out_stride;

        // 1. HC mixes projection + flattened RMSNorm
        double sq_hc = 0.0;
        for (int i = 0; i < hc_dim; ++i) {
            sq_hc += (double)x_r[i] * (double)x_r[i];
        }
        const float rsqrt_hc = 1.0f / sqrtf((float)(sq_hc / (double)hc_dim) + norm_eps);
        for (int m = 0; m < mix_hc; ++m) {
            const float* w_m = hc_fn + (size_t)m * hc_dim;
            float acc = 0.0f;
            for (int i = 0; i < hc_dim; ++i) {
                acc += x_r[i] * w_m[i];
            }
            mixes[m] = acc * rsqrt_hc;
        }

        // 2. hc_split_sinkhorn
        float* o_mix = o_r + dim;
        for (int j = 0; j < hc; ++j) {
            o_mix[j] = sigmoid_cpu(mixes[j] * hc_scale[0] + hc_base[j]) + hc_eps;
            o_mix[hc + j] = 2.0f * sigmoid_cpu(mixes[hc + j] * hc_scale[1] + hc_base[hc + j]);
        }
        for (int j = 0; j < hc; ++j) {
            float row_max = -1e38f;
            for (int k = 0; k < hc; ++k) {
                const float v = mixes[2 * hc + j * hc + k] * hc_scale[2] + hc_base[2 * hc + j * hc + k];
                comb[j * hc + k] = v;
                if (v > row_max) row_max = v;
            }
            float rsum = 0.0f;
            for (int k = 0; k < hc; ++k) {
                comb[j * hc + k] = expf(comb[j * hc + k] - row_max);
                rsum += comb[j * hc + k];
            }
            for (int k = 0; k < hc; ++k) {
                comb[j * hc + k] = comb[j * hc + k] / rsum + hc_eps;
            }
        }
        for (int it = 0; it < sinkhorn_iters; ++it) {
            if (it > 0) {
                for (int j = 0; j < hc; ++j) {
                    float rsum = 0.0f;
                    for (int k = 0; k < hc; ++k) rsum += comb[j * hc + k];
                    const float inv = 1.0f / (rsum + hc_eps);
                    for (int k = 0; k < hc; ++k) comb[j * hc + k] *= inv;
                }
            }
            for (int k = 0; k < hc; ++k) {
                float csum = 0.0f;
                for (int j = 0; j < hc; ++j) csum += comb[j * hc + k];
                const float inv = 1.0f / (csum + hc_eps);
                for (int j = 0; j < hc; ++j) comb[j * hc + k] *= inv;
            }
        }
        for (int j = 0; j < hc * hc; ++j) {
            o_mix[2 * hc + j] = comb[j];
        }

        // 3. hc_pre collapse + RMSNorm(eps=1e-20)
        const float* pm = pre_mix + (size_t)r * hc;
        double sq_col = 0.0;
        for (int d = 0; d < dim; ++d) {
            float s = 0.0f;
            for (int h = 0; h < hc; ++h) {
                s += pm[h] * x_r[(size_t)h * dim + d];
            }
            collapsed[d] = s;
            sq_col += (double)s * (double)s;
        }
        const float inv_rms = 1.0f / sqrtf((float)(sq_col / (double)dim) + norm_eps);
        for (int d = 0; d < dim; ++d) {
            o_r[d] = collapsed[d] * inv_rms * norm_w[d];
        }
    }

    free(mixes);
    free(comb);
    free(collapsed);
}
