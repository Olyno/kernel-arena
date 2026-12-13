// SM121 Challenger (`zen_attn_q16_vec4`) for vision_media/dit_video_attn:
// Processes 16 Q-rows per CTA (2 rows per warp x 8 warps) over SMEM-cached KV tiles
// with vectorized char4 KV global loads, zero bank conflicts, and __expf online softmax.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float zen_dequant_kv(int8_t val, uint8_t is_int8, float scale) {
    if (is_int8 != 0u) {
        return static_cast<float>(val) * scale;
    }
    return static_cast<float>(static_cast<int>(val) / 16) * (16.0f * scale);
}

__global__ void __launch_bounds__(256, 2) zen_attn_q16_vec4_kernel(
    int seq_len, int heads, int D, int tile_tokens,
    const float* __restrict__ q,
    const int8_t* __restrict__ k_q,
    const int8_t* __restrict__ v_q,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const uint8_t* __restrict__ tile_prec,
    float* __restrict__ out
) {
    // tile_tokens=32, D=128 -> padded stride 132 floats avoids 32-bank conflicts
    __shared__ float sK[32][132];
    __shared__ float sV[32][132];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = static_cast<int>(blockIdx.y);
    if (h >= heads) return;

    const int q_base = static_cast<int>(blockIdx.x) * 16 + warp * 2;
    const int tq0 = q_base;
    const int tq1 = q_base + 1;
    const bool act0 = (tq0 < seq_len);
    const bool act1 = (tq1 < seq_len);

    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    const int n_tiles = seq_len / tile_tokens;

    float q0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (act0) {
        const size_t off0 = (static_cast<size_t>(tq0) * heads + h) * D;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q0[i] = __ldg(q + off0 + lane + i * 32);
        }
    }
    if (act1) {
        const size_t off1 = (static_cast<size_t>(tq1) * heads + h) * D;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q1[i] = __ldg(q + off1 + lane + i * 32);
        }
    }

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    // 256 threads cooperatively load tile_tokens=32 x D=128 via coalesced char4
    // (1024 char4 elements / 256 threads = 4 char4 per thread -> dt = tid/32 + 8*iter, d4 = tid%32)
    const int load_row_base = tid >> 5;
    const int load_col4 = (tid & 31) * 4;

    for (int tile = 0; tile < n_tiles; ++tile) {
        const size_t tile_idx = static_cast<size_t>(tile) * heads + h;
        const uint8_t is_int8 = __ldg(tile_prec + tile_idx);
        const float ks = __ldg(k_scale + tile_idx);
        const float vs = __ldg(v_scale + tile_idx);

#pragma unroll
        for (int r_it = 0; r_it < 4; ++r_it) {
            const int dt = load_row_base + r_it * 8;
            const int tk = tile * tile_tokens + dt;
            const size_t kv_off = (static_cast<size_t>(tk) * heads + h) * D + load_col4;
            const char4 kc = *reinterpret_cast<const char4*>(k_q + kv_off);
            const char4 vc = *reinterpret_cast<const char4*>(v_q + kv_off);
            sK[dt][load_col4 + 0] = zen_dequant_kv(kc.x, is_int8, ks);
            sK[dt][load_col4 + 1] = zen_dequant_kv(kc.y, is_int8, ks);
            sK[dt][load_col4 + 2] = zen_dequant_kv(kc.z, is_int8, ks);
            sK[dt][load_col4 + 3] = zen_dequant_kv(kc.w, is_int8, ks);
            sV[dt][load_col4 + 0] = zen_dequant_kv(vc.x, is_int8, vs);
            sV[dt][load_col4 + 1] = zen_dequant_kv(vc.y, is_int8, vs);
            sV[dt][load_col4 + 2] = zen_dequant_kv(vc.z, is_int8, vs);
            sV[dt][load_col4 + 3] = zen_dequant_kv(vc.w, is_int8, vs);
        }
        __syncthreads();

        if (act0 || act1) {
#pragma unroll 4
            for (int dt = 0; dt < 32; ++dt) {
                float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float kv = sK[dt][lane + i * 32];
                    d0 = fmaf(q0[i], kv, d0);
                    d1 = fmaf(q1[i], kv, d1);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    d0 += __shfl_xor_sync(0xffffffffu, d0, off);
                    d1 += __shfl_xor_sync(0xffffffffu, d1, off);
                }
                const float sc0 = d0 * inv_sqrt_d;
                const float sc1 = d1 * inv_sqrt_d;

                const float m0_new = fmaxf(m0, sc0);
                const float a0 = (l0 > 0.0f) ? __expf(m0 - m0_new) : 0.0f;
                const float p0 = __expf(sc0 - m0_new);
                l0 = l0 * a0 + p0;
                m0 = m0_new;

                const float m1_new = fmaxf(m1, sc1);
                const float a1 = (l1 > 0.0f) ? __expf(m1 - m1_new) : 0.0f;
                const float p1 = __expf(sc1 - m1_new);
                l1 = l1 * a1 + p1;
                m1 = m1_new;

#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float vv = sV[dt][lane + i * 32];
                    o0[i] = fmaf(o0[i], a0, p0 * vv);
                    o1[i] = fmaf(o1[i], a1, p1 * vv);
                }
            }
        }
        __syncthreads();
    }

    if (act0) {
        const float inv0 = (l0 > 0.0f) ? __fdividef(1.0f, l0) : 0.0f;
        const size_t off0 = (static_cast<size_t>(tq0) * heads + h) * D;
#pragma unroll
        for (int i = 0; i < 4; ++i) out[off0 + lane + i * 32] = o0[i] * inv0;
    }
    if (act1) {
        const float inv1 = (l1 > 0.0f) ? __fdividef(1.0f, l1) : 0.0f;
        const size_t off1 = (static_cast<size_t>(tq1) * heads + h) * D;
#pragma unroll
        for (int i = 0; i < 4; ++i) out[off1 + lane + i * 32] = o1[i] * inv1;
    }
}

__global__ void __launch_bounds__(128, 2) zen_attn_generic_kernel(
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
                part = fmaf(q[q_off + d], zen_dequant_kv(k_q[kv_off + d], is_int8, ks), part);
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
                out[q_off + d] = fmaf(out[q_off + d], alpha, p * zen_dequant_kv(v_q[kv_off + d], is_int8, vs));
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
    if (D == 128 && tile_tokens == 32 && (seq_len % tile_tokens == 0)) {
        dim3 block(256);
        dim3 grid((seq_len + 15) / 16, heads);
        zen_attn_q16_vec4_kernel<<<grid, block, 0, stream>>>(
            seq_len, heads, D, tile_tokens, q, k_q, v_q, k_scale, v_scale, tile_prec, out
        );
    } else {
        dim3 block(128);
        dim3 grid(seq_len, heads);
        zen_attn_generic_kernel<<<grid, block, 0, stream>>>(
            seq_len, heads, D, tile_tokens, q, k_q, v_q, k_scale, v_scale, tile_prec, out
        );
    }
}
