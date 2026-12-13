// ROCm HIP Champion for vision_media/dit_video_attn (ZenAttention):
// Mixed 4/8-bit streaming tiled video DiT attention with LDS tile reuse and online softmax.
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <math.h>
#include <stdint.h>
#define __global__
#define __device__
#define __shared__
#endif

#if defined(__HIPCC__)
__device__ inline float hip_dit_dequant_kv(int8_t val, uint8_t is_int8, float scale) {
    if (is_int8 != 0u) {
        return static_cast<float>(val) * scale;
    }
    return static_cast<float>(static_cast<int>(val) / 16) * (16.0f * scale);
}
#endif

template <int WAVE_SIZE>
__global__ void hip_dit_video_attn_kernel(
    int seq_len, int heads, int D, int tile_tokens,
    const float* __restrict__ q,
    const int8_t* __restrict__ k_q,
    const int8_t* __restrict__ v_q,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const uint8_t* __restrict__ tile_prec,
    float* __restrict__ out
) {
#if defined(__HIPCC__)
    __shared__ float sK[32][132];
    __shared__ float sV[32][132];
    __shared__ float sh_dot[128];

    const int tq = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (tq >= seq_len || h >= heads) return;

    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    const int n_tiles = seq_len / tile_tokens;
    const size_t q_off = (static_cast<size_t>(tq) * heads + h) * D;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < 4; ++i) {
        const int d = tid + i * 32;
        if (tid < 32 && d < D) q_reg[i] = q[q_off + d];
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int tile = 0; tile < n_tiles; ++tile) {
        const size_t tile_idx = static_cast<size_t>(tile) * heads + h;
        const uint8_t is_int8 = tile_prec[tile_idx];
        const float ks = k_scale[tile_idx];
        const float vs = v_scale[tile_idx];

        for (int dt = 0; dt < tile_tokens; ++dt) {
            const int tk = tile * tile_tokens + dt;
            const size_t kv_off = (static_cast<size_t>(tk) * heads + h) * D;
            for (int d = tid; d < D; d += blockDim.x) {
                sK[dt][d] = hip_dit_dequant_kv(k_q[kv_off + d], is_int8, ks);
                sV[dt][d] = hip_dit_dequant_kv(v_q[kv_off + d], is_int8, vs);
            }
        }
        __syncthreads();

        for (int dt = 0; dt < tile_tokens; ++dt) {
            float part = 0.0f;
            if (tid < 32) {
                for (int i = 0; i < 4; ++i) {
                    const int d = tid + i * 32;
                    if (d < D) part += q_reg[i] * sK[dt][d];
                }
            }
            sh_dot[tid] = part;
            __syncthreads();
            for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
                if (tid < s) sh_dot[tid] += sh_dot[tid + s];
                __syncthreads();
            }
            const float sc = sh_dot[0] * inv_sqrt_d;
            const float m_new = fmaxf(m_i, sc);
            const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            const float p = expf(sc - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;
            if (tid < 32) {
                for (int i = 0; i < 4; ++i) {
                    const int d = tid + i * 32;
                    if (d < D) o_reg[i] = o_reg[i] * alpha + p * sV[dt][d];
                }
            }
            __syncthreads();
        }
    }

    if (tid < 32) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (int i = 0; i < 4; ++i) {
            const int d = tid + i * 32;
            if (d < D) out[q_off + d] = o_reg[i] * inv_l;
        }
    }
    (void)WAVE_SIZE;
#else
    (void)seq_len; (void)heads; (void)D; (void)tile_tokens;
    (void)q; (void)k_q; (void)v_q; (void)k_scale; (void)v_scale; (void)tile_prec; (void)out;
#endif
}
