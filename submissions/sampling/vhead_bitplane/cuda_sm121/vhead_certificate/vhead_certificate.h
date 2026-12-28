/* Exact interval-certificate auxiliary index builder, validator, and CPU oracle.
 *
 * Unchanged FP32 weights w are decomposed solely inside the auxiliary index as w = q_hat + e,
 * where q_hat is a packed 4-bit block-scaled surrogate. The certified interval satisfies:
 *   lo_v <= fl32_seq(x, w_v) <= ub_v  and  lo_v <= exact(x, w_v) <= ub_v.
 * Row v is discarded ONLY when finite(tau_lo), finite(ub_v), no overflow risk exists,
 * the weight digest matches, and ub_v < tau_lo (strict '<' preserves all ties).
 */
#ifndef VHEAD_CERTIFICATE_H
#define VHEAD_CERTIFICATE_H

#include "vhead_certificate_math.h"

VHC_HD int vhc_validate_index(
    const int vocab, const int dim, const float* lm_head_w, const void* index_buf, const size_t index_bytes
) {
    if (vocab < 1 || dim < 1 || lm_head_w == NULL || index_buf == NULL) return VHC_ERR_INVALID;
    if (((double)dim * VHC_U32) >= 0.5) return VHC_ERR_DIM_RANGE;
    if (((uintptr_t)index_buf & (uintptr_t)(VHC_ALIGN_BYTES - 1u)) != 0u) return VHC_ERR_ALIGN;

    const size_t need = vhc_index_bytes(vocab, dim);
    if (index_bytes < need) return VHC_ERR_BUFFER_SMALL;

    const VhcHeader* hdr = (const VhcHeader*)index_buf;
    const size_t expect_wbytes = (size_t)vocab * (size_t)dim * sizeof(float);
    if (
        hdr->magic != VHC_MAGIC
        || hdr->version != VHC_VERSION
        || hdr->vocab != (uint32_t)vocab
        || hdr->dim != (uint32_t)dim
        || hdr->block_size != (uint32_t)VHC_BLOCK_SIZE
        || hdr->num_blocks != vhc_num_blocks(dim)
        || hdr->packed_dim != vhc_packed_dim(dim)
        || hdr->weight_bytes != (uint64_t)expect_wbytes
        || hdr->total_bytes != (uint64_t)need
    ) {
        return VHC_ERR_INVALID;
    }

    return (hdr->weight_digest != vhc_weight_digest(vocab, dim, lm_head_w))
        ? VHC_ERR_STALE_DIGEST
        : VHC_OK;
}

VHC_HD int vhc_build_index(
    const int vocab, const int dim, const float* lm_head_w, void* out_buf, const size_t out_bytes
) {
    if (vocab < 1 || dim < 1 || lm_head_w == NULL || out_buf == NULL) return VHC_ERR_INVALID;
    if (((double)dim * VHC_U32) >= 0.5) return VHC_ERR_DIM_RANGE;
    if (((uintptr_t)out_buf & (uintptr_t)(VHC_ALIGN_BYTES - 1u)) != 0u) return VHC_ERR_ALIGN;

    const size_t need = vhc_index_bytes(vocab, dim);
    if (out_bytes < need) return VHC_ERR_BUFFER_SMALL;

    memset(out_buf, 0, need);

    uint8_t* base = (uint8_t*)out_buf;
    VhcHeader* hdr = (VhcHeader*)base;
    VhcRowMeta* meta = (VhcRowMeta*)(base + vhc_meta_offset());
    float* scales = (float*)(base + vhc_scales_offset(vocab));
    uint8_t* q_data = base + vhc_q_offset(vocab, dim);
    const uint32_t nb = vhc_num_blocks(dim);
    const uint32_t pdim = vhc_packed_dim(dim);

    hdr->magic = VHC_MAGIC;
    hdr->version = VHC_VERSION;
    hdr->vocab = (uint32_t)vocab;
    hdr->dim = (uint32_t)dim;
    hdr->block_size = (uint32_t)VHC_BLOCK_SIZE;
    hdr->num_blocks = nb;
    hdr->packed_dim = pdim;
    hdr->weight_bytes = (uint64_t)((size_t)vocab * (size_t)dim * sizeof(float));
    hdr->weight_digest = vhc_weight_digest(vocab, dim, lm_head_w);
    hdr->total_bytes = (uint64_t)need;

    for (int v = 0; v < vocab; ++v) {
        const float* wr = lm_head_w + (size_t)v * (size_t)dim;
        float* row_scales = scales + (size_t)v * (size_t)nb;
        uint8_t* row_q = q_data + (size_t)v * (size_t)pdim;
        double w_sq = 0.0;
        double e_sq = 0.0;
        double q_sq = 0.0;
        double w_max = 0.0;
        uint32_t row_flags = 0u;

        for (uint32_t blk = 0; blk < nb; ++blk) {
            const int d0 = (int)(blk * VHC_BLOCK_SIZE);
            const int d1 = (d0 + VHC_BLOCK_SIZE < dim) ? (d0 + VHC_BLOCK_SIZE) : dim;
            double bmax = 0.0;
            for (int d = d0; d < d1; ++d) {
                if (!vhc_is_finite_f32(wr[d])) {
                    row_flags |= VHC_ROW_FLAG_NONFINITE;
                    continue;
                }

                const double av = fabs((double)wr[d]);
                if (av > bmax) bmax = av;
            }

            if (row_flags != 0u) break;

            const float scale = (bmax > 0.0) ? (float)(bmax / 7.0) : 0.0f;
            const double scale_d = (double)scale;
            row_scales[blk] = scale;
            if (bmax > w_max) w_max = bmax;

            for (int d = d0; d < d1; ++d) {
                const double wv = (double)wr[d];
                int qv = 0;
                if (scale_d > 0.0) {
                    const long raw = lrint(wv / scale_d);
                    qv = (raw < -7) ? -7 : ((raw > 7) ? 7 : (int)raw);
                }

                const uint8_t enc = (uint8_t)(qv + 8);
                if (d & 1) {
                    row_q[d >> 1] |= (uint8_t)(enc << 4);
                } else {
                    row_q[d >> 1] = enc;
                }

                const double abs_q = (double)(qv < 0 ? -qv : qv);
                const double q_abs_ub = vhc_up_mul(fabs(scale_d), abs_q);
                const double qhat_hi = vhc_up_mul(scale_d, (double)qv);
                const double qhat_lo = vhc_next_down_f64(scale_d * (double)qv);
                const double e_hi = vhc_up_sub(wv, qhat_lo);
                const double e_lo = vhc_down_sub(wv, qhat_hi);
                const double e_abs_ub = (fabs(e_hi) > fabs(e_lo)) ? fabs(e_hi) : fabs(e_lo);

                w_sq = vhc_up_add(w_sq, vhc_up_mul(wv, wv));
                e_sq = vhc_up_add(e_sq, vhc_up_mul(e_abs_ub, e_abs_ub));
                q_sq = vhc_up_add(q_sq, vhc_up_mul(q_abs_ub, q_abs_ub));
            }
        }

        meta[v].flags = row_flags;
        if (row_flags != 0u) {
            const float inf = vhc_bits_to_f32(0x7f800000u);
            meta[v].row_norm_ub = inf;
            meta[v].res_norm_ub = inf;
            meta[v].q_norm_ub = inf;
            meta[v].w_max_abs_ub = inf;
        } else {
            meta[v].row_norm_ub = vhc_f64_to_f32_up(vhc_up_sqrt(w_sq));
            meta[v].res_norm_ub = vhc_f64_to_f32_up(vhc_up_sqrt(e_sq));
            meta[v].q_norm_ub = vhc_f64_to_f32_up(vhc_up_sqrt(q_sq));
            meta[v].w_max_abs_ub = vhc_f64_to_f32_up(w_max);
        }
    }

    return VHC_OK;
}

VHC_HD float vhc_exact_dot_f32_seq(const float* xr, const float* wr, const int dim) {
    float dot = 0.0f;
    for (int d = 0; d < dim; ++d) {
#ifdef __CUDA_ARCH__
        dot = __fadd_rn(dot, __fmul_rn(xr[d], wr[d]));
#else
        dot += xr[d] * wr[d];
#endif
    }

    return dot;
}

VHC_HD int vhc_row_bounds(
    const float* xr, const int dim, const double x_norm_ub, const double x_abs_sum_ub,
    const double gamma32_ub, const double gamma64_ub, const VhcRowMeta* meta_v,
    const float* row_scales, const uint8_t* row_q, double* out_lo, double* out_ub
) {
    if (meta_v->flags != 0u) return VHC_ERR_NONFINITE;

    const double w_max_ub = (double)meta_v->w_max_abs_ub;
    const double row_norm_ub = (double)meta_v->row_norm_ub;
    const double res_norm_ub = (double)meta_v->res_norm_ub;
    const double q_norm_ub = (double)meta_v->q_norm_ub;
    if (
        !vhc_is_finite_f64(w_max_ub) || !vhc_is_finite_f64(row_norm_ub)
        || !vhc_is_finite_f64(res_norm_ub) || !vhc_is_finite_f64(q_norm_ub)
    ) {
        return VHC_ERR_NONFINITE;
    }

    const double max_partial_ub = vhc_up_mul(x_abs_sum_ub, w_max_ub);
    if (!vhc_is_finite_f64(max_partial_ub) || max_partial_ub >= VHC_F32_MAX_SAFE) {
        return VHC_ERR_OVERFLOW_RISK;
    }

    const uint32_t nb = vhc_num_blocks(dim);
    double approx = 0.0;
    for (uint32_t blk = 0; blk < nb; ++blk) {
        const int d0 = (int)(blk * VHC_BLOCK_SIZE);
        const int d1 = (d0 + VHC_BLOCK_SIZE < dim) ? (d0 + VHC_BLOCK_SIZE) : dim;
        double blk_dot = 0.0;
        for (int d = d0; d < d1; ++d) {
            blk_dot += (double)xr[d] * (double)vhc_decode_q4(row_q, d);
        }

        approx += (double)row_scales[blk] * blk_dot;
    }

    if (!vhc_is_finite_f64(approx)) return VHC_ERR_NONFINITE;

    const double cs_res = vhc_up_mul(x_norm_ub, res_norm_ub);
    const double f32_err = vhc_up_add(vhc_up_mul(gamma32_ub, vhc_up_mul(x_norm_ub, row_norm_ub)), 2.0 * (double)dim * VHC_ETA32);
    const double f64_err = vhc_up_add(vhc_up_mul(gamma64_ub, vhc_up_mul(x_norm_ub, q_norm_ub)), (4.0 * (double)dim + 4.0) * VHC_ETA64);
    const double err_ub = vhc_up_add(vhc_up_add(cs_res, f32_err), f64_err);
    const double ub = vhc_up_add(approx, err_ub);
    const double lo = vhc_down_sub(approx, err_ub);
    if (!vhc_is_finite_f64(ub) || !vhc_is_finite_f64(lo)) return VHC_ERR_NONFINITE;

    *out_lo = lo;
    *out_ub = ub;
    return VHC_OK;
}

VHC_HD int vhc_query_norms(const float* xr, const int dim, double* out_x_norm_ub, double* out_x_abs_sum_ub) {
    double x_sq = 0.0;
    double x_abs_sum = 0.0;
    for (int d = 0; d < dim; ++d) {
        if (!vhc_is_finite_f32(xr[d])) return VHC_ERR_NONFINITE;

        const double ax = fabs((double)xr[d]);
        x_sq = vhc_up_add(x_sq, vhc_up_mul(ax, ax));
        x_abs_sum = vhc_up_add(x_abs_sum, ax);
    }

    const double x_norm_ub = vhc_up_sqrt(x_sq);
    if (!vhc_is_finite_f64(x_norm_ub) || !vhc_is_finite_f64(x_abs_sum)) return VHC_ERR_NONFINITE;

    *out_x_norm_ub = x_norm_ub;
    *out_x_abs_sum_ub = x_abs_sum;
    return VHC_OK;
}

VHC_HD void vhc_run_full_exact(
    const int rows, const int vocab, const int dim, const float* x, const float* lm_head_w, float* out
) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t)r * (size_t)dim;
        int best_id = 0;
        float best_val = -1e30f;
        for (int v = 0; v < vocab; ++v) {
            const float dot = vhc_exact_dot_f32_seq(xr, lm_head_w + (size_t)v * (size_t)dim, dim);
            if (v == 0 || dot > best_val) {
                best_val = dot;
                best_id = v;
            }
        }

        out[r * 2 + 0] = (float)best_id;
        out[r * 2 + 1] = best_val;
    }
}

VHC_HD int vhc_run_certified_cpu(
    const int rows, const int vocab, const int dim, const float* x, const float* lm_head_w,
    const void* index_buf, const size_t index_bytes, float* out, VhcStats* stats
) {
    if (rows < 1 || vocab < 1 || dim < 1 || x == NULL || lm_head_w == NULL || out == NULL) {
        return VHC_ERR_INVALID;
    }

    VhcStats st;
    memset(&st, 0, sizeof(st));
    st.total_rows = (uint64_t)rows * (uint64_t)vocab;
    st.index_bytes = (uint64_t)index_bytes;

    const int valid_rc = vhc_validate_index(vocab, dim, lm_head_w, index_buf, index_bytes);
    if (valid_rc != VHC_OK) {
        st.fail_closed_reason = (uint32_t)valid_rc;
        st.survivor_rows = st.total_rows;
        vhc_run_full_exact(rows, vocab, dim, x, lm_head_w, out);
        if (stats != NULL) *stats = st;
        return VHC_OK;
    }

    const uint8_t* base = (const uint8_t*)index_buf;
    const VhcRowMeta* meta = (const VhcRowMeta*)(base + vhc_meta_offset());
    const float* scales = (const float*)(base + vhc_scales_offset(vocab));
    const uint8_t* q_data = base + vhc_q_offset(vocab, dim);
    const uint32_t nb = vhc_num_blocks(dim);
    const uint32_t pdim = vhc_packed_dim(dim);
    const double gamma32_ub = vhc_gamma_f32_ub(dim);
    const double gamma64_ub = vhc_gamma_f64_ub(dim);
    st.used_certificate = 1u;

    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t)r * (size_t)dim;
        double x_norm_ub = 0.0;
        double x_abs_sum_ub = 0.0;
        const int norm_rc = vhc_query_norms(xr, dim, &x_norm_ub, &x_abs_sum_ub);
        if (norm_rc != VHC_OK) {
            st.fail_closed_reason = (uint32_t)norm_rc;
            st.survivor_rows += (uint64_t)vocab;
            vhc_run_full_exact(1, vocab, dim, xr, lm_head_w, out + r * 2);
            continue;
        }

        int seed_id = 0;
        double seed_ub = -INFINITY;
        int seed_ok = 1;
        for (int v = 0; v < vocab; ++v) {
            double lo_v = 0.0, ub_v = 0.0;
            const int brc = vhc_row_bounds(
                xr, dim, x_norm_ub, x_abs_sum_ub, gamma32_ub, gamma64_ub,
                &meta[v], scales + (size_t)v * (size_t)nb, q_data + (size_t)v * (size_t)pdim,
                &lo_v, &ub_v
            );
            if (brc != VHC_OK) {
                seed_ok = 0;
                st.fail_closed_reason = (uint32_t)brc;
                break;
            }

            if (v == 0 || ub_v > seed_ub) {
                seed_ub = ub_v;
                seed_id = v;
            }
        }

        const float tau_lo = seed_ok
            ? vhc_exact_dot_f32_seq(xr, lm_head_w + (size_t)seed_id * (size_t)dim, dim)
            : 0.0f;
        if (!seed_ok || !vhc_is_finite_f32(tau_lo)) {
            if (seed_ok) st.fail_closed_reason = VHC_ERR_NONFINITE;
            st.survivor_rows += (uint64_t)vocab;
            vhc_run_full_exact(1, vocab, dim, xr, lm_head_w, out + r * 2);
            continue;
        }

        int best_id = seed_id;
        float best_val = tau_lo;
        for (int v = 0; v < vocab; ++v) {
            if (v == seed_id) {
                st.survivor_rows += 1u;
                continue;
            }

            double lo_v = 0.0, ub_v = 0.0;
            const int brc = vhc_row_bounds(
                xr, dim, x_norm_ub, x_abs_sum_ub, gamma32_ub, gamma64_ub,
                &meta[v], scales + (size_t)v * (size_t)nb, q_data + (size_t)v * (size_t)pdim,
                &lo_v, &ub_v
            );
            if (brc == VHC_OK && ub_v < (double)best_val && vhc_is_finite_f32(best_val)) {
                st.pruned_rows += 1u;
                continue;
            }

            st.survivor_rows += 1u;
            const float dot = vhc_exact_dot_f32_seq(xr, lm_head_w + (size_t)v * (size_t)dim, dim);
            if (v == 0 && !vhc_is_finite_f32(dot)) {
                best_val = dot;
                best_id = 0;
                break;
            }

            if (dot > best_val || (dot == best_val && v < best_id)) {
                best_val = dot;
                best_id = v;
            }
        }

        out[r * 2 + 0] = (float)best_id;
        out[r * 2 + 1] = best_val;
    }

    if (stats != NULL) *stats = st;
    return VHC_OK;
}

#endif /* VHEAD_CERTIFICATE_H */
