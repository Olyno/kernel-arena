// CUDA SM121 (Blackwell) Champion for vision_media/dit_video_attn (ZenAttention):
// Mixed 4/8-bit streaming tiled video DiT attention with shared-memory KV tile reuse,
// register-resident Q/O fragments, warp butterfly dot reduction, and online softmax.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float dit_dequant_kv(int8_t val, uint8_t is_int8, float scale) {
    if (is_int8 != 0u) {
        return static_cast<float>(val) * scale;
    }
    return static_cast<float>(static_cast<int>(val) / 16) * (16.0f * scale);
}

__global__ void __launch_bounds__(128, 4) dit_video_attn_sm121_tiled_kernel(
    int seq_len, int heads, int D, int tile_tokens,
    const float* __restrict__ q,
    const int8_t* __restrict__ k_q,
    const int8_t* __restrict__ v_q,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const uint8_t* __restrict__ tile_prec,
    float* __restrict__ out
) {
    __shared__ float sK[32][132];
    __shared__ float sV[32][132];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = static_cast<int>(blockIdx.y);
    const int tq = static_cast<int>(blockIdx.x) * 4 + warp;
    if (h >= heads) return;

    const bool active_q = (tq < seq_len);
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    const int n_tiles = seq_len / tile_tokens;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active_q) {
        const size_t q_off = (static_cast<size_t>(tq) * heads + h) * D;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + i * 32;
            if (d < D) q_reg[i] = q[q_off + d];
        }
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int tile = 0; tile < n_tiles; ++tile) {
        const size_t tile_idx = static_cast<size_t>(tile) * heads + h;
        const uint8_t is_int8 = tile_prec[tile_idx];
        const float ks = k_scale[tile_idx];
        const float vs = v_scale[tile_idx];

        for (int dt = warp; dt < tile_tokens; dt += 4) {
            const int tk = tile * tile_tokens + dt;
            const size_t kv_off = (static_cast<size_t>(tk) * heads + h) * D;
            for (int d = lane; d < D; d += 32) {
                sK[dt][d] = dit_dequant_kv(k_q[kv_off + d], is_int8, ks);
                sV[dt][d] = dit_dequant_kv(v_q[kv_off + d], is_int8, vs);
            }
        }
        __syncthreads();

        if (active_q) {
            for (int dt = 0; dt < tile_tokens; ++dt) {
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int d = lane + i * 32;
                    if (d < D) dot = fmaf(q_reg[i], sK[dt][d], dot);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, off);
                }
                const float sc = dot * inv_sqrt_d;
                const float m_new = fmaxf(m_i, sc);
                const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
                const float p = expf(sc - m_new);
                l_i = l_i * alpha + p;
                m_i = m_new;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int d = lane + i * 32;
                    if (d < D) o_reg[i] = fmaf(o_reg[i], alpha, p * sV[dt][d]);
                }
            }
        }
        __syncthreads();
    }

    if (active_q) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        const size_t q_off = (static_cast<size_t>(tq) * heads + h) * D;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + i * 32;
            if (d < D) out[q_off + d] = o_reg[i] * inv_l;
        }
    }
}

__global__ void __launch_bounds__(128, 2) dit_video_attn_sm121_generic_kernel(
    int seq_len, int heads, int D, int tile_tokens,
    const float* __restrict__ q,
    const int8_t* __restrict__ k_q,
    const int8_t* __restrict__ v_q,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const uint8_t* __restrict__ tile_prec,
    float* __restrict__ out
) {
    const int tq = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (tq >= seq_len || h >= heads) return;

    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    const int n_tiles = seq_len / tile_tokens;
    const size_t q_off = (static_cast<size_t>(tq) * heads + h) * D;

    __shared__ float sh_dot[128];
    for (int d = tid; d < D; d += 128) out[q_off + d] = 0.0f;
    __syncthreads();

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
            float part = 0.0f;
            for (int d = tid; d < D; d += 128) {
                part = fmaf(q[q_off + d], dit_dequant_kv(k_q[kv_off + d], is_int8, ks), part);
            }
            sh_dot[tid] = part;
            __syncthreads();
            for (int s = 64; s > 0; s >>= 1) {
                if (tid < s) sh_dot[tid] += sh_dot[tid + s];
                __syncthreads();
            }
            const float sc = sh_dot[0] * inv_sqrt_d;
            const float m_new = fmaxf(m_i, sc);
            const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            const float p = expf(sc - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;
            for (int d = tid; d < D; d += 128) {
                out[q_off + d] = fmaf(out[q_off + d], alpha, p * dit_dequant_kv(v_q[kv_off + d], is_int8, vs));
            }
            __syncthreads();
        }
    }
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (int d = tid; d < D; d += 128) out[q_off + d] *= inv_l;
}

}  // namespace

extern "C" void dit_video_attn_cuda_launch(
    int seq_len, int heads, int D, int tile_tokens,
    const float* q, const int8_t* k_q, const int8_t* v_q,
    const float* k_scale, const float* v_scale, const uint8_t* tile_prec,
    float* out, cudaStream_t stream
) {
    if (seq_len <= 0 || heads <= 0 || D <= 0 || tile_tokens <= 0) return;
    if (D <= 128 && tile_tokens <= 32) {
        dim3 grid((seq_len + 3) / 4, heads);
        dit_video_attn_sm121_tiled_kernel<<<grid, 128, 0, stream>>>(
            seq_len, heads, D, tile_tokens, q, k_q, v_q, k_scale, v_scale, tile_prec, out);
    } else {
        dim3 grid(seq_len, heads);
        dit_video_attn_sm121_generic_kernel<<<grid, 128, 0, stream>>>(
            seq_len, heads, D, tile_tokens, q, k_q, v_q, k_scale, v_scale, tile_prec, out);
    }
}
