/* SPDX-License-Identifier: Apache-2.0 */
/* C99 CPU oracle for TurboQuant 2.5-3.5-bit Hadamard-rotated KV compression and attention. */
#include "turboquant_kv_cpu_helpers.h"

void turboquant_kv_pack_run(
    int S,
    int H_kv,
    int D,
    int mode,
    uint32_t seed,
    const float* k_raw,
    const float* v_raw,
    uint8_t* k_mse_packed,
    uint8_t* k_qjl_packed,
    float* k_params,
    uint8_t* v_code_packed,
    float* v_norms
) {
    if (S <= 0 || H_kv <= 0 || !tq_valid_dim(D)) return;
    if (k_raw == NULL || v_raw == NULL || k_mse_packed == NULL || k_qjl_packed == NULL) return;
    if (k_params == NULL || v_code_packed == NULL || v_norms == NULL) return;

    int k_lo = 0;
    int k_hi = 0;
    int v_lo = 0;
    int v_hi = 0;
    tq_mode_bits(mode, &k_lo, &k_hi, &v_lo, &v_hi);

    const int half = D / 2;
    const int k_stride_b = tq_packed_bytes(D, k_lo, k_hi);
    const int v_stride_b = tq_packed_bytes(D, v_lo, v_hi);
    const int qjl_stride_b = D / 8;
    const int k_lo_bytes = (half * k_lo) / 8;
    const int v_lo_bytes = (half * v_lo) / 8;
    const float sqrt_d = sqrtf((float)D);
    const float inv_sqrt_d = 1.0f / sqrt_d;
    const size_t total_vecs = (size_t)S * (size_t)H_kv;

    for (size_t vec_idx = 0; vec_idx < total_vecs; ++vec_idx) {
        const float* const k_src = k_raw + vec_idx * (size_t)D;
        const float* const v_src = v_raw + vec_idx * (size_t)D;
        uint8_t* const k_mse_dst = k_mse_packed + vec_idx * (size_t)k_stride_b;
        uint8_t* const k_qjl_dst = k_qjl_packed + vec_idx * (size_t)qjl_stride_b;
        uint8_t* const v_dst = v_code_packed + vec_idx * (size_t)v_stride_b;
        float k_rot[TQ_MAX_DIM];
        float k_res[TQ_MAX_DIM];
        float k_proj[TQ_MAX_DIM];
        float v_rot[TQ_MAX_DIM];
        uint8_t k_codes[TQ_MAX_DIM];
        uint8_t qjl_bits[TQ_MAX_DIM];
        uint8_t v_codes[TQ_MAX_DIM];

        const float k_norm = tq_vec_norm(k_src, D);
        const float inv_k = (k_norm > 0.0f) ? (1.0f / k_norm) : 0.0f;

        for (int i = 0; i < D; ++i) {
            k_res[i] = k_src[i] * inv_k;
        }

        tq_rht_forward(k_res, k_rot, D, seed, 0u);

        float res_sq = 0.0f;

        for (int i = 0; i < D; ++i) {
            const int bits = (i < half) ? k_lo : k_hi;
            const int code = tq_quantize_scalar(k_rot[i] * sqrt_d, bits);
            const float recon = tq_codebook(bits)[code] * inv_sqrt_d;
            k_codes[i] = (uint8_t)code;
            k_res[i] = k_rot[i] - recon;
            res_sq += k_res[i] * k_res[i];
        }

        const float gamma = sqrtf(res_sq);
        tq_rht_forward(k_res, k_proj, D, seed, 1u);

        for (int i = 0; i < D; ++i) {
            qjl_bits[i] = (k_proj[i] >= 0.0f) ? 1u : 0u;
        }

        tq_write_bits(k_mse_dst, half, k_lo, k_codes);
        tq_write_bits(k_mse_dst + k_lo_bytes, half, k_hi, k_codes + half);
        tq_write_bits(k_qjl_dst, D, 1, qjl_bits);
        k_params[vec_idx * 2 + 0] = k_norm;
        k_params[vec_idx * 2 + 1] = gamma;

        const float v_norm = tq_vec_norm(v_src, D);
        const float inv_v = (v_norm > 0.0f) ? (1.0f / v_norm) : 0.0f;

        for (int i = 0; i < D; ++i) {
            v_rot[i] = v_src[i] * inv_v;
        }

        tq_rht_forward(v_rot, k_proj, D, seed, 0u);

        for (int i = 0; i < D; ++i) {
            const int bits = (i < half) ? v_lo : v_hi;
            v_codes[i] = (uint8_t)tq_quantize_scalar(k_proj[i] * sqrt_d, bits);
        }

        tq_write_bits(v_dst, half, v_lo, v_codes);
        tq_write_bits(v_dst + v_lo_bytes, half, v_hi, v_codes + half);
        v_norms[vec_idx] = v_norm;
    }
}

void turboquant_kv_attention_run(
    int M,
    int S,
    int H_q,
    int H_kv,
    int D,
    int mode,
    uint32_t seed,
    const float* q,
    const uint8_t* k_mse_packed,
    const uint8_t* k_qjl_packed,
    const float* k_params,
    const uint8_t* v_code_packed,
    const float* v_norms,
    float* out
) {
    if (M <= 0 || S <= 0 || H_q <= 0 || H_kv <= 0 || (H_q % H_kv) != 0 || !tq_valid_dim(D)) return;
    if (q == NULL || k_mse_packed == NULL || k_qjl_packed == NULL || k_params == NULL) return;
    if (v_code_packed == NULL || v_norms == NULL || out == NULL) return;

    int k_lo = 0;
    int k_hi = 0;
    int v_lo = 0;
    int v_hi = 0;
    tq_mode_bits(mode, &k_lo, &k_hi, &v_lo, &v_hi);

    const int half = D / 2;
    const int gqa_ratio = H_q / H_kv;
    const int k_stride_b = tq_packed_bytes(D, k_lo, k_hi);
    const int v_stride_b = tq_packed_bytes(D, v_lo, v_hi);
    const int qjl_stride_b = D / 8;
    const int k_lo_bytes = (half * k_lo) / 8;
    const int v_lo_bytes = (half * v_lo) / 8;
    const float inv_sqrt_d = 1.0f / sqrtf((float)D);
    const float qjl_coeff = kTqPiHalfSqrt * inv_sqrt_d;
    const float* const k_cb_lo = tq_codebook(k_lo);
    const float* const k_cb_hi = tq_codebook(k_hi);
    const float* const v_cb_lo = tq_codebook(v_lo);
    const float* const v_cb_hi = tq_codebook(v_hi);

    for (int m = 0; m < M; ++m) {
        for (int qh = 0; qh < H_q; ++qh) {
            const int kvh = qh / gqa_ratio;
            const size_t qo_off = ((size_t)m * (size_t)H_q + (size_t)qh) * (size_t)D;
            float q_rot[TQ_MAX_DIM];
            float q_qjl[TQ_MAX_DIM];
            float o_rot[TQ_MAX_DIM];

            tq_rht_forward(q + qo_off, q_rot, D, seed, 0u);
            tq_rht_forward(q_rot, q_qjl, D, seed, 1u);

            for (int i = 0; i < D; ++i) {
                o_rot[i] = 0.0f;
            }

            float max_score = -1e30f;
            float sum_exp = 0.0f;

            for (int t = 0; t < S; ++t) {
                const size_t kv_idx = (size_t)t * (size_t)H_kv + (size_t)kvh;
                const uint8_t* const k_mse_ptr = k_mse_packed + kv_idx * (size_t)k_stride_b;
                const uint8_t* const k_qjl_ptr = k_qjl_packed + kv_idx * (size_t)qjl_stride_b;
                const uint8_t* const v_ptr = v_code_packed + kv_idx * (size_t)v_stride_b;
                const float k_norm = k_params[kv_idx * 2 + 0];
                const float gamma = k_params[kv_idx * 2 + 1];
                const float v_norm = v_norms[kv_idx];

                float dot_mse = 0.0f;
                float dot_qjl = 0.0f;

                for (int i = 0; i < D; ++i) {
                    const int code = (i < half)
                        ? tq_read_bits(k_mse_ptr, i, k_lo)
                        : tq_read_bits(k_mse_ptr + k_lo_bytes, i - half, k_hi);
                    const float kval = (i < half) ? k_cb_lo[code] : k_cb_hi[code];
                    const int sign_bit = tq_read_bits(k_qjl_ptr, i, 1);
                    dot_mse += q_rot[i] * kval;
                    dot_qjl += (sign_bit != 0) ? q_qjl[i] : -q_qjl[i];
                }

                const float est_ip = k_norm * (dot_mse * inv_sqrt_d + qjl_coeff * gamma * dot_qjl);
                const float score = est_ip * inv_sqrt_d;
                const float max_new = (score > max_score) ? score : max_score;
                const float alpha = (sum_exp > 0.0f) ? expf(max_score - max_new) : 0.0f;
                const float prob = expf(score - max_new);
                const float v_scale = prob * v_norm * inv_sqrt_d;
                sum_exp = sum_exp * alpha + prob;
                max_score = max_new;

                for (int i = 0; i < D; ++i) {
                    const int code = (i < half)
                        ? tq_read_bits(v_ptr, i, v_lo)
                        : tq_read_bits(v_ptr + v_lo_bytes, i - half, v_hi);
                    const float vval = (i < half) ? v_cb_lo[code] : v_cb_hi[code];
                    o_rot[i] = o_rot[i] * alpha + v_scale * vval;
                }
            }

            const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

            for (int i = 0; i < D; ++i) {
                o_rot[i] *= inv_sum;
            }

            tq_rht_inverse(o_rot, out + qo_off, D, seed, 0u);
        }
    }
}
