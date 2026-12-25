/* C99 ground-truth oracle for split-bitplane 2-bit LM head screener + exact NVFP4 rescore.
 *
 * Modes:
 *   0: exhaustive exact NVFP4 top-K
 *   1: full 2-bit Lloyd-Max split-bitplane screen -> top-k_rescore exact NVFP4 rescore
 *   2: 2-stage cascade (1-bit sign -> top-stage1_k -> 2-bit refine -> top-k_rescore exact rescore)
 *   3: certified exact mode 1 (falls back to exact NVFP4 per row when bound exceeds kth logit)
 *   4: certified exact mode 2 (falls back to exact NVFP4 per row when bound exceeds kth logit)
 *   5: certified exact top-1 (per-row Cauchy-Schwarz residual bound vs exact top-1 score)
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

static float hs_e2m1_cpu(const uint32_t nib) {
    static const float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float mag = kLut[nib & 7u];
    return (nib & 8u) ? -mag : mag;
}

static float hs_e4m3_cpu(const uint8_t byte) {
    const uint32_t exp = ((uint32_t)byte >> 3) & 0x0Fu;
    const uint32_t man = (uint32_t)byte & 0x07u;
    const float sign = (byte & 0x80u) ? -1.0f : 1.0f;
    if (exp == 15u && man == 7u) return 0.0f;

    if (exp == 0u) return sign * ((float)man / 512.0f);

    const float mant = 1.0f + ((float)man / 8.0f);
    return sign * ldexpf(mant, (int)exp - 7);
}

static float hs_nvfp4_dot_cpu(
    const int K,
    const float scale2,
    const float* x_row,
    const uint8_t* w_row,
    const uint8_t* s_row
) {
    const int groups = K / 16;
    double acc = 0.0;

    for (int g = 0; g < groups; ++g) {
        const float sc = hs_e4m3_cpu(s_row[g]) * scale2;
        const int base_k = g * 16;
        double gsum = 0.0;

        for (int i = 0; i < 8; ++i) {
            const uint8_t packed = w_row[g * 8 + i];
            const float w0 = hs_e2m1_cpu(packed & 0x0Fu);
            const float w1 = hs_e2m1_cpu((packed >> 4) & 0x0Fu);
            gsum += (double)w0 * (double)x_row[base_k + i * 2];
            gsum += (double)w1 * (double)x_row[base_k + i * 2 + 1];
        }

        acc += (double)sc * gsum;
    }

    return (float)acc;
}

static float hs_bitplane_dot_cpu(
    const int K,
    const int use_mag,
    const int c0_int,
    const int c1_int,
    const float row_scale_v,
    const float* x_row,
    const uint8_t* s_plane,
    const uint8_t* m_plane
) {
    const int nbytes = K / 8;
    const double c0 = (double)c0_int;
    const double c1 = (double)c1_int;
    const double s1_mul = 0.5 * (c0 + c1);
    double acc = 0.0;

    for (int b = 0; b < nbytes; ++b) {
        const uint8_t sb = s_plane[b];
        const uint8_t mb = use_mag ? m_plane[b] : 0u;

        for (int i = 0; i < 8; ++i) {
            const int is_neg = (sb >> i) & 1;
            const int is_big = (mb >> i) & 1;
            const double mag = use_mag ? (is_big ? c1 : c0) : s1_mul;
            const double wv = is_neg ? -mag : mag;
            acc += wv * (double)x_row[b * 8 + i];
        }
    }

    return (float)(acc * (double)row_scale_v);
}

static void hs_topk_insert_cpu(
    const int topk,
    int32_t* ids,
    float* vals,
    const int32_t cand_id,
    const float cand_val
) {
    if (ids[topk - 1] >= 0) {
        if (cand_val < vals[topk - 1]) return;
        if (cand_val == vals[topk - 1] && cand_id >= ids[topk - 1]) return;
    }

    int pos = topk - 1;
    while (pos > 0) {
        const int prev = pos - 1;
        if (
            ids[prev] >= 0
            && (cand_val < vals[prev] || (cand_val == vals[prev] && cand_id > ids[prev]))
        ) {
            break;
        }

        ids[pos] = ids[prev];
        vals[pos] = vals[prev];
        --pos;
    }

    ids[pos] = cand_id;
    vals[pos] = cand_val;
}

static void hs_exact_row_cpu(
    const int V,
    const int K,
    const int k_rescore,
    const float scale2,
    const float* x_row,
    const uint8_t* w_packed,
    const uint8_t* w_scales,
    int32_t* out_id_row,
    float* out_val_row
) {
    const size_t wp_stride = (size_t)(K / 2);
    const size_t ws_stride = (size_t)(K / 16);

    for (int i = 0; i < k_rescore; ++i) {
        out_id_row[i] = -1;
        out_val_row[i] = -INFINITY;
    }

    for (int v = 0; v < V; ++v) {
        const float val = hs_nvfp4_dot_cpu(
            K,
            scale2,
            x_row,
            w_packed + (size_t)v * wp_stride,
            w_scales + (size_t)v * ws_stride
        );
        hs_topk_insert_cpu(k_rescore, out_id_row, out_val_row, v, val);
    }
}

void head_screen_2b_run(
    const int M,
    const int V,
    const int K,
    const int k_rescore,
    const int mode,
    const int stage1_k,
    const float scale2,
    const int c0_int,
    const int c1_int,
    const float* x,
    const uint8_t* w_packed,
    const uint8_t* w_scales,
    const uint8_t* plane_sign,
    const uint8_t* plane_mag,
    const float* row_scale,
    const float* row_norm,
    const float* row_err_2b,
    const float* row_err_1b,
    int32_t* out_ids,
    float* out_vals
) {
    if (M <= 0 || V <= 0 || K <= 0 || k_rescore <= 0) return;

    const int eff_k = (k_rescore < V) ? k_rescore : V;
    const int eff_c1 = (stage1_k > eff_k && stage1_k < V) ? stage1_k : ((eff_k < V) ? eff_k : V);
    const size_t wp_stride = (size_t)(K / 2);
    const size_t ws_stride = (size_t)(K / 16);
    const size_t bp_stride = (size_t)(K / 8);
    const int use_cascade = (mode == 2 || mode == 4);
    const int certify = (mode == 3 || mode == 4);
    const int certify_top1 = (mode == 5);

    if (mode == 0) {
        for (int row = 0; row < M; ++row) {
            hs_exact_row_cpu(
                V, K, eff_k, scale2,
                x + (size_t)row * (size_t)K,
                w_packed, w_scales,
                out_ids + (size_t)row * (size_t)k_rescore,
                out_vals + (size_t)row * (size_t)k_rescore
            );
        }
        return;
    }

    if (certify_top1) {
        for (int row = 0; row < M; ++row) {
            const float* x_row = x + (size_t)row * (size_t)K;
            int32_t* oid = out_ids + (size_t)row * (size_t)k_rescore;
            float* oval = out_vals + (size_t)row * (size_t)k_rescore;
            double x_norm_sq = 0.0;
            for (int i = 0; i < K; ++i) x_norm_sq += (double)x_row[i] * (double)x_row[i];
            const float x_norm = (float)sqrt(x_norm_sq);

            int best_id = -1;
            float best_s = -INFINITY;
            float best_hi = -INFINITY;
            float second_hi = -INFINITY;
            for (int v = 0; v < V; ++v) {
                const float sc = hs_bitplane_dot_cpu(
                    K, 1, c0_int, c1_int, row_scale[v], x_row,
                    plane_sign + (size_t)v * bp_stride, plane_mag + (size_t)v * bp_stride
                );
                const float err_v = row_err_2b ? row_err_2b[v] : 0.0f;
                const float hi = sc + err_v * x_norm;
                if (best_id < 0 || sc > best_s || (sc == best_s && v < best_id)) {
                    if (best_id >= 0 && best_hi > second_hi) second_hi = best_hi;
                    best_id = v;
                    best_s = sc;
                    best_hi = hi;
                } else if (hi > second_hi) {
                    second_hi = hi;
                }
            }
            const float exact = hs_nvfp4_dot_cpu(
                K, scale2, x_row,
                w_packed + (size_t)best_id * wp_stride,
                w_scales + (size_t)best_id * ws_stride
            );
            oid[0] = best_id;
            oval[0] = exact;
            if (!(exact > second_hi)) {
                hs_exact_row_cpu(V, K, eff_k, scale2, x_row, w_packed, w_scales, oid, oval);
            }
        }
        return;
    }

    int32_t* s1_ids = (int32_t*)malloc((size_t)eff_c1 * sizeof(int32_t));
    float* s1_vals = (float*)malloc((size_t)eff_c1 * sizeof(float));
    int32_t* s2_ids = (int32_t*)malloc((size_t)(eff_k + 1) * sizeof(int32_t));
    float* s2_vals = (float*)malloc((size_t)(eff_k + 1) * sizeof(float));
    if (!s1_ids || !s1_vals || !s2_ids || !s2_vals) {
        free(s1_ids);
        free(s1_vals);
        free(s2_ids);
        free(s2_vals);
        return;
    }

    float max_err_2b = 0.0f;
    float max_err_1b = 0.0f;
    for (int v = 0; v < V; ++v) {
        if (row_err_2b && row_err_2b[v] > max_err_2b) max_err_2b = row_err_2b[v];
        if (row_err_1b && row_err_1b[v] > max_err_1b) max_err_1b = row_err_1b[v];
    }
    (void)row_norm;

    for (int row = 0; row < M; ++row) {
        const float* x_row = x + (size_t)row * (size_t)K;
        int32_t* oid = out_ids + (size_t)row * (size_t)k_rescore;
        float* oval = out_vals + (size_t)row * (size_t)k_rescore;
        double x_norm_sq = 0.0;
        float s1_cut = -INFINITY;
        float s2_cut = -INFINITY;

        for (int i = 0; i < K; ++i) x_norm_sq += (double)x_row[i] * (double)x_row[i];
        const float x_norm = (float)sqrt(x_norm_sq);

        for (int i = 0; i < eff_k; ++i) {
            oid[i] = -1;
            oval[i] = -INFINITY;
        }

        if (use_cascade) {
            for (int i = 0; i < eff_c1; ++i) {
                s1_ids[i] = -1;
                s1_vals[i] = -INFINITY;
            }
            for (int v = 0; v < V; ++v) {
                const float sc1 = hs_bitplane_dot_cpu(
                    K,
                    0,
                    c0_int,
                    c1_int,
                    row_scale[v],
                    x_row,
                    plane_sign + (size_t)v * bp_stride,
                    plane_mag + (size_t)v * bp_stride
                );
                hs_topk_insert_cpu(eff_c1, s1_ids, s1_vals, v, sc1);
            }
            s1_cut = s1_vals[eff_c1 - 1];

            for (int i = 0; i < eff_k; ++i) {
                s2_ids[i] = -1;
                s2_vals[i] = -INFINITY;
            }
            for (int i = 0; i < eff_c1; ++i) {
                const int v = s1_ids[i];
                if (v < 0) break;

                const float sc2 = hs_bitplane_dot_cpu(
                    K,
                    1,
                    c0_int,
                    c1_int,
                    row_scale[v],
                    x_row,
                    plane_sign + (size_t)v * bp_stride,
                    plane_mag + (size_t)v * bp_stride
                );
                hs_topk_insert_cpu(eff_k, s2_ids, s2_vals, v, sc2);
            }
            s2_cut = s2_vals[eff_k - 1];
        } else {
            for (int i = 0; i < eff_k; ++i) {
                s2_ids[i] = -1;
                s2_vals[i] = -INFINITY;
            }
            for (int v = 0; v < V; ++v) {
                const float sc2 = hs_bitplane_dot_cpu(
                    K,
                    1,
                    c0_int,
                    c1_int,
                    row_scale[v],
                    x_row,
                    plane_sign + (size_t)v * bp_stride,
                    plane_mag + (size_t)v * bp_stride
                );
                hs_topk_insert_cpu(eff_k, s2_ids, s2_vals, v, sc2);
            }
            s2_cut = s2_vals[eff_k - 1];
        }

        for (int i = 0; i < eff_k; ++i) {
            const int v = s2_ids[i];
            if (v < 0) break;

            const float exact_val = hs_nvfp4_dot_cpu(
                K,
                scale2,
                x_row,
                w_packed + (size_t)v * wp_stride,
                w_scales + (size_t)v * ws_stride
            );
            hs_topk_insert_cpu(eff_k, oid, oval, v, exact_val);
        }

        if (certify) {
            const float kth = oval[eff_k - 1];
            const float ub2 = s2_cut + max_err_2b * x_norm;
            const int fail_s1 = use_cascade && ((s1_cut + max_err_1b * x_norm) > kth);
            if (fail_s1 || ub2 > kth) {
                hs_exact_row_cpu(V, K, eff_k, scale2, x_row, w_packed, w_scales, oid, oval);
            }
        }
    }

    free(s1_ids);
    free(s1_vals);
    free(s2_ids);
    free(s2_vals);
}
