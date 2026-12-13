// Metal 4 / MSL SIMD-group tiled Champion for vision_media/dit_video_attn (ZenAttention):
// Mixed 4/8-bit streaming video DiT attention with threadgroup KV tile staging,
// per-tile precision gating, simd_sum dot reductions, and online softmax.
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#endif
using namespace metal;

struct DitVideoAttnParams {
    uint seq_len;
    uint heads;
    uint D;
    uint tile_tokens;
};

inline float dit_dequant_kv_metal(char val, uchar is_int8, float scale) {
    if (is_int8 != 0u) {
        return float(val) * scale;
    }
    return float(int(val) / 16) * (16.0f * scale);
}

kernel void dit_video_attn_metal(
    device const float*  q         [[buffer(0)]],
    device const char*   k_q       [[buffer(1)]],
    device const char*   v_q       [[buffer(2)]],
    device const float*  k_scale   [[buffer(3)]],
    device const float*  v_scale   [[buffer(4)]],
    device const uchar*  tile_prec [[buffer(5)]],
    device float*        out       [[buffer(6)]],
    constant DitVideoAttnParams& p [[buffer(7)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tg_id.y;
    const uint tq = tg_id.x * 4u + sg_id;
    if (h >= p.heads) return;

    threadgroup float sK[32][132];
    threadgroup float sV[32][132];

    const bool active_q = (tq < p.seq_len);
    const float inv_sqrt_d = rsqrt(float(p.D));
    const uint n_tiles = p.seq_len / p.tile_tokens;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active_q) {
        const uint q_off = (tq * p.heads + h) * p.D;
        for (uint i = 0u; i < 4u; ++i) {
            const uint d = lane + i * 32u;
            if (d < p.D) q_reg[i] = q[q_off + d];
        }
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (uint tile = 0u; tile < n_tiles; ++tile) {
        const uint tile_idx = tile * p.heads + h;
        const uchar is_int8 = tile_prec[tile_idx];
        const float ks = k_scale[tile_idx];
        const float vs = v_scale[tile_idx];

        for (uint dt = sg_id; dt < p.tile_tokens; dt += 4u) {
            const uint tk = tile * p.tile_tokens + dt;
            const uint kv_off = (tk * p.heads + h) * p.D;
            for (uint d = lane; d < p.D; d += 32u) {
                sK[dt][d] = dit_dequant_kv_metal(k_q[kv_off + d], is_int8, ks);
                sV[dt][d] = dit_dequant_kv_metal(v_q[kv_off + d], is_int8, vs);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_q) {
            for (uint dt = 0u; dt < p.tile_tokens; ++dt) {
                float dot = 0.0f;
                for (uint i = 0u; i < 4u; ++i) {
                    const uint d = lane + i * 32u;
                    if (d < p.D) dot = fma(q_reg[i], sK[dt][d], dot);
                }
                dot = simd_sum(dot);
                const float sc = dot * inv_sqrt_d;
                const float m_new = fmax(m_i, sc);
                const float alpha = (l_i > 0.0f) ? fast::exp(m_i - m_new) : 0.0f;
                const float p_w = fast::exp(sc - m_new);
                l_i = l_i * alpha + p_w;
                m_i = m_new;
                for (uint i = 0u; i < 4u; ++i) {
                    const uint d = lane + i * 32u;
                    if (d < p.D) o_reg[i] = fma(o_reg[i], alpha, p_w * sV[dt][d]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_q) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        const uint q_off = (tq * p.heads + h) * p.D;
        for (uint i = 0u; i < 4u; ++i) {
            const uint d = lane + i * 32u;
            if (d < p.D) out[q_off + d] = o_reg[i] * inv_l;
        }
    }
    (void)tid;
}
