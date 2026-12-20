#include <math.h>

/* C99 Champion: Fused RMSNorm + Partial RoPE (ref: engine/backend/cpu_backend.c). */
void rmsnorm_rope_run(
    int B,
    int H,
    int D,
    int rope_dim,
    float eps,
    const float* x,
    const float* weight,
    const float* cos_tab,
    const float* sin_tab,
    float* out
) {
    const int half_rope = rope_dim / 2;
    for (int b = 0; b < B; ++b) {
        const float* c_ptr = cos_tab + b * half_rope;
        const float* s_ptr = sin_tab + b * half_rope;
        for (int h = 0; h < H; ++h) {
            const int base = (b * H + h) * D;
            float sq_sum = 0.0f;
            for (int d = 0; d < D; ++d) {
                const float v = x[base + d];
                sq_sum += v * v;
            }
            const float inv_rms = 1.0f / sqrtf(sq_sum / (float)D + eps);
            for (int i = 0; i < half_rope; ++i) {
                const float x0 = x[base + 2 * i] * inv_rms * weight[2 * i];
                const float x1 = x[base + 2 * i + 1] * inv_rms * weight[2 * i + 1];
                const float cv = c_ptr[i];
                const float sv = s_ptr[i];
                out[base + 2 * i] = x0 * cv - x1 * sv;
                out[base + 2 * i + 1] = x0 * sv + x1 * cv;
            }
            for (int d = rope_dim; d < D; ++d) {
                out[base + d] = x[base + d] * inv_rms * weight[d];
            }
        }
    }
}

/* Single-pass fused QK-Norm + Partial/Full interleaved RoPE + KV-cache scatter write.
   Geometry-generic: query rows [B, H_q, D], key/value rows [B, H_kv, D]; caches are
   row-major [slots, H_kv, D] written at slot_pos[b], wrapped modulo ring_window when
   ring_window > 0 (sliding-window ring) or linear otherwise. weight_q / weight_k == NULL
   means weightless RMSNorm; qk_scale multiplies normalized query and key rows. Value
   rows are pure scatter copies, skipped when v or v_cache is NULL. rope_dim == 0 is
   NoPE: rotation is skipped cleanly and the trig tables are never touched. */
static void fused_kv_norm_rope_row(
    const float* src,
    float* dst,
    int D,
    int rope_dim,
    float eps,
    float qk_scale,
    const float* weight,
    const float* c_ptr,
    const float* s_ptr
) {
    const int half_rope = rope_dim / 2;
    float sq_sum = 0.0f;
    for (int d = 0; d < D; ++d) {
        const float v = src[d];
        sq_sum += v * v;
    }
    const float inv_rms = 1.0f / sqrtf(sq_sum / (float)D + eps);
    for (int i = 0; i < half_rope; ++i) {
        const float x0 = src[2 * i] * inv_rms * (weight ? weight[2 * i] : 1.0f) * qk_scale;
        const float x1 = src[2 * i + 1] * inv_rms * (weight ? weight[2 * i + 1] : 1.0f) * qk_scale;
        const float cv = c_ptr[i];
        const float sv = s_ptr[i];
        dst[2 * i] = x0 * cv - x1 * sv;
        dst[2 * i + 1] = x0 * sv + x1 * cv;
    }
    for (int d = rope_dim; d < D; ++d) {
        dst[d] = src[d] * inv_rms * (weight ? weight[d] : 1.0f) * qk_scale;
    }
}

void rmsnorm_rope_kv_write_run(
    int B,
    int H_q,
    int H_kv,
    int D,
    int rope_dim,
    int ring_window,
    float eps,
    float qk_scale,
    const int* slot_pos,
    const float* q,
    const float* k,
    const float* v,
    const float* weight_q,
    const float* weight_k,
    const float* cos_tab,
    const float* sin_tab,
    float* q_out,
    float* k_cache,
    float* v_cache
) {
    const int half_rope = rope_dim / 2;
    for (int b = 0; b < B; ++b) {
        const int slot = ring_window > 0 ? slot_pos[b] % ring_window : slot_pos[b];
        const float* c_ptr = half_rope > 0 ? cos_tab + (long)b * half_rope : (const float*)0;
        const float* s_ptr = half_rope > 0 ? sin_tab + (long)b * half_rope : (const float*)0;
        for (int h = 0; h < H_q; ++h) {
            const long base = (long)(b * H_q + h) * D;
            fused_kv_norm_rope_row(
                q + base, q_out + base, D, rope_dim, eps, qk_scale, weight_q, c_ptr, s_ptr);
        }
        for (int h = 0; h < H_kv; ++h) {
            const long base = (long)(b * H_kv + h) * D;
            const long crow = ((long)slot * H_kv + h) * D;
            fused_kv_norm_rope_row(
                k + base, k_cache + crow, D, rope_dim, eps, qk_scale, weight_k, c_ptr, s_ptr);
            if (v != (const float*)0 && v_cache != (const float*)0) {
                for (int d = 0; d < D; ++d) {
                    v_cache[crow + d] = v[base + d];
                }
            }
        }
    }
}
