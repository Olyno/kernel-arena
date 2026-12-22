/* Geometry-generic compressed latent page-KV attention oracle.
 *
 * loom_aqua_kv_decode_run: decodes only the selected pages of a paged KV cache
 * where K and V are stored as group-16 asymmetric 4-bit nibbles (low nibble =
 * even column, high nibble = odd column, decoded value = (nibble - zero_point)
 * * scale, plus the per-(page, KV-head) latent residual vector broadcast to
 * every token of the page when page_residual != NULL). Online softmax runs in
 * causal slot order; slots holding -1 skip their page; an empty selection
 * writes an all-zero output row.
 *
 * loom_aqua_kv_page_select_run: certified relevance bound. For every query
 * group g (the query heads sharing one KV head) the score upper-bounds the
 * group's key dot products inside the page's radius ball around its centroid:
 * score[p] = max_g ( dot(q_g, mean_p_g) + ||q_g|| * radius[p][g] ). The
 * top-K_sel pages are emitted in strict (score desc, page index asc) order,
 * padded with -1 when fewer than K_sel pages exist. Fully deterministic.
 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#define LQKV_GROUP 16

/* Generic grouped-query mapping: query head h reads KV head h * H_kv / H_q. */
static int loom_kv_head(int h, int H_q, int H_kv)
{
    return (int)(((long long)h * (long long)H_kv) / (long long)H_q);
}

static float loom_decode_nibble(const uint8_t* row, int d)
{
    const unsigned byte = row[d >> 1];
    const unsigned nib = (unsigned)((d & 1) ? (byte >> 4) : (byte & 15u));
    return (float)nib;
}

void loom_aqua_kv_decode_run(
    int B, int H_q, int H_kv, int D, int P, int page_size, int K_sel,
    const float* q,
    const uint8_t* k_nib, const float* k_scale, const float* k_zp,
    const uint8_t* v_nib, const float* v_scale, const float* v_zp,
    const float* page_residual,
    const int32_t* selected_pages, float* out)
{
    if (B <= 0 || H_q <= 0 || H_kv <= 0 || D <= 0 || page_size < 0 || K_sel < 0) {
        return;
    }
    const int ngrp = D / LQKV_GROUP;
    const int half = D / 2;
    float* acc = (float*)malloc((size_t)D * sizeof(float));
    if (!acc) {
        return;
    }
    for (int b = 0; b < B; ++b) {
        const int32_t* sel = selected_pages + (size_t)b * (size_t)K_sel;
        for (int h = 0; h < H_q; ++h) {
            const int kvh = loom_kv_head(h, H_q, H_kv);
            const size_t hrow = ((size_t)b * (size_t)H_q + (size_t)h) * (size_t)D;
            const float* qv = q + hrow;
            float* ov = out + hrow;
            for (int d = 0; d < D; ++d) {
                acc[d] = 0.0f;
            }
            float max_s = -1e30f;
            float sum_exp = 0.0f;
            for (int k = 0; k < K_sel; ++k) {
                const int page = sel[k];
                if (page < 0 || page >= P) {
                    continue;
                }
                const size_t prow = ((size_t)page * (size_t)H_kv + (size_t)kvh)
                    * (size_t)page_size;
                const float* res = page_residual
                    ? page_residual + ((size_t)page * (size_t)H_kv + (size_t)kvh) * (size_t)D
                    : (const float*)0;
                for (int t = 0; t < page_size; ++t) {
                    const size_t row = prow + (size_t)t;
                    const uint8_t* kr = k_nib + row * (size_t)half;
                    const float* ksr = k_scale + row * (size_t)ngrp;
                    const float* kzr = k_zp + row * (size_t)ngrp;
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        const int g = d / LQKV_GROUP;
                        float kval = (loom_decode_nibble(kr, d) - kzr[g]) * ksr[g];
                        if (res) {
                            kval += res[d];
                        }
                        dot += qv[d] * kval;
                    }
                    if (dot > max_s) {
                        const float rescale = expf(max_s - dot);
                        sum_exp *= rescale;
                        for (int d = 0; d < D; ++d) {
                            acc[d] *= rescale;
                        }
                        max_s = dot;
                    }
                    const float p = expf(dot - max_s);
                    sum_exp += p;
                    const uint8_t* vr = v_nib + row * (size_t)half;
                    const float* vsr = v_scale + row * (size_t)ngrp;
                    const float* vzr = v_zp + row * (size_t)ngrp;
                    for (int d = 0; d < D; ++d) {
                        const int g = d / LQKV_GROUP;
                        float vval = (loom_decode_nibble(vr, d) - vzr[g]) * vsr[g];
                        if (res) {
                            vval += res[d];
                        }
                        acc[d] += p * vval;
                    }
                }
            }
            const float inv_sum = sum_exp > 0.0f ? 1.0f / sum_exp : 0.0f;
            for (int d = 0; d < D; ++d) {
                ov[d] = acc[d] * inv_sum;
            }
        }
    }
    free(acc);
}

void loom_aqua_kv_page_select_run(
    int B, int H_q, int H_kv, int D, int P, int K_sel,
    const float* q, const float* page_mean, const float* page_radius,
    int32_t* selected_pages)
{
    if (B <= 0 || H_q <= 0 || H_kv <= 0 || D <= 0 || K_sel <= 0) {
        return;
    }
    const int pcap = P > 0 ? P : 1;
    float* sqn = (float*)malloc((size_t)H_q * sizeof(float));
    float* score = (float*)malloc((size_t)pcap * sizeof(float));
    if (!sqn || !score) {
        free(sqn);
        free(score);
        return;
    }
    for (int b = 0; b < B; ++b) {
        const float* qb = q + (size_t)b * (size_t)H_q * (size_t)D;
        for (int h = 0; h < H_q; ++h) {
            const float* qv = qb + (size_t)h * (size_t)D;
            float sq = 0.0f;
            for (int d = 0; d < D; ++d) {
                sq += qv[d] * qv[d];
            }
            sqn[h] = sq;
        }
        for (int p = 0; p < P; ++p) {
            float best = -INFINITY;
            for (int g = 0; g < H_kv; ++g) {
                const float* mv = page_mean
                    + ((size_t)p * (size_t)H_kv + (size_t)g) * (size_t)D;
                float gdot = 0.0f;
                float gsq = 0.0f;
                int members = 0;
                for (int h = 0; h < H_q; ++h) {
                    if (loom_kv_head(h, H_q, H_kv) != g) {
                        continue;
                    }
                    ++members;
                    const float* qv = qb + (size_t)h * (size_t)D;
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        dot += qv[d] * mv[d];
                    }
                    gdot += dot;
                    gsq += sqn[h];
                }
                if (!members) {
                    continue;
                }
                const float cand = gdot
                    + sqrtf(gsq) * page_radius[(size_t)p * (size_t)H_kv + (size_t)g];
                if (cand > best) {
                    best = cand;
                }
            }
            score[p] = best;
        }
        for (int k = 0; k < K_sel; ++k) {
            float best = -INFINITY;
            int pick = -1;
            for (int p = 0; p < P; ++p) {
                if (score[p] > best) {
                    best = score[p];
                    pick = p;
                }
            }
            selected_pages[(size_t)b * (size_t)K_sel + (size_t)k] = (int32_t)pick;
            if (pick >= 0) {
                score[pick] = -INFINITY;
            }
        }
    }
    free(sqn);
    free(score);
}
