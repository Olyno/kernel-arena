#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

/* C99 Champion & Oracle: ZenAttention mixed 4/8-bit streaming tiled video DiT attention. */
static inline float dit_dequant_kv(int8_t val, uint8_t is_int8, float scale) {
    if (is_int8 != 0u) {
        return (float)val * scale;
    }
    return (float)((int)val / 16) * (16.0f * scale);
}

void dit_video_attn_run(
    int seq_len,
    int heads,
    int D,
    int tile_tokens,
    const float* q,
    const int8_t* k_q,
    const int8_t* v_q,
    const float* k_scale,
    const float* v_scale,
    const uint8_t* tile_prec,
    float* out
) {
    const float inv_sqrt_d = 1.0f / sqrtf((float)D);
    const int n_tiles = seq_len / tile_tokens;
    float* acc_row = (float*)malloc((size_t)D * sizeof(float));
    if (!acc_row) return;

    for (int tq = 0; tq < seq_len; ++tq) {
        for (int h = 0; h < heads; ++h) {
            const float* qp = q + ((size_t)tq * heads + h) * D;
            float* op = out + ((size_t)tq * heads + h) * D;
            for (int d = 0; d < D; ++d) acc_row[d] = 0.0f;

            float m = -1e30f;
            float l = 0.0f;
            for (int tile = 0; tile < n_tiles; ++tile) {
                const size_t tile_idx = (size_t)tile * heads + h;
                const uint8_t is_int8 = tile_prec[tile_idx];
                const float ks = k_scale[tile_idx];
                const float vs = v_scale[tile_idx];

                for (int dt = 0; dt < tile_tokens; ++dt) {
                    const int tk = tile * tile_tokens + dt;
                    const size_t kv_off = ((size_t)tk * heads + h) * D;
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        dot += qp[d] * dit_dequant_kv(k_q[kv_off + d], is_int8, ks);
                    }
                    const float sc = dot * inv_sqrt_d;
                    const float m_new = (sc > m) ? sc : m;
                    const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                    const float p = expf(sc - m_new);
                    l = l * alpha + p;
                    m = m_new;
                    for (int d = 0; d < D; ++d) {
                        acc_row[d] = acc_row[d] * alpha + p * dit_dequant_kv(v_q[kv_off + d], is_int8, vs);
                    }
                }
            }
            const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            for (int d = 0; d < D; ++d) {
                op[d] = acc_row[d] * inv_l;
            }
        }
    }
    free(acc_row);
}
