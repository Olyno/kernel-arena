// SM121 Challenger (`qsa_decode_group8_splitk`) for attention/qsa_decode:
// GQA-grouped (up to 8 Q-heads sharing a KV head) split-KV kernel with vectorized
// char4 __ldg SMEM KV staging (reading KV once per group instead of 8x) + __expf online softmax.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

static constexpr int kMaxSplits = 16;
static constexpr int kMaxTotalHeads = 128;
static constexpr int kMaxHeadDim = 256;

__device__ float g_dec_m[kMaxTotalHeads * kMaxSplits];
__device__ float g_dec_l[kMaxTotalHeads * kMaxSplits];
__device__ float g_dec_o[kMaxTotalHeads * kMaxSplits * kMaxHeadDim];

__global__ void __launch_bounds__(256) qsa_decode_gqa_splitk_kernel(
    int B, int Q_heads, int KV_heads, int D, int seq_len, int gqa, int splits,
    const float* __restrict__ q,
    const int8_t* __restrict__ k_q,
    const int8_t* __restrict__ v_q,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ out
) {
    const int b = static_cast<int>(blockIdx.z);
    const int kvh = static_cast<int>(blockIdx.y);
    const int sp = static_cast<int>(blockIdx.x);
    if (b >= B || kvh >= KV_heads || sp >= splits) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int active_warp = (warp < gqa);
    const int qh = kvh * gqa + warp;
    const int bh = b * Q_heads + qh;

    const int chunk = (seq_len + splits - 1) / splits;
    const int t_start = sp * chunk;
    const int t_end = (t_start + chunk < seq_len) ? (t_start + chunk) : seq_len;

    const int d4 = D >> 2;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));

    // Shared memory tile for K & V (16 tokens x D=128) + scales
    __shared__ float sK[16][132];
    __shared__ float sV[16][132];

    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active_warp) {
        const float* qp = q + static_cast<size_t>(bh) * D;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + i * 32;
            if (d < D) qv[i] = __ldg(qp + d);
        }
    }

    float m = -1e30f;
    float s = 0.0f;
    const int kv_base = b * KV_heads + kvh;

    if (D == 128) {
        for (int t0 = t_start; t0 < t_end; t0 += 16) {
            const int valid = (t_end - t0 < 16) ? (t_end - t0) : 16;
            // 256 threads load 16 * 32 char4 = 512 char4 -> 2 loads/thread
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx4 = tid + it * 256;
                const int dt = idx4 / d4;
                const int col4 = (idx4 % d4) * 4;
                if (dt < valid) {
                    const int s_idx = kv_base * seq_len + (t0 + dt);
                    const float ks = __ldg(k_scale + s_idx);
                    const float vs = __ldg(v_scale + s_idx);
                    const char4 kc = *reinterpret_cast<const char4*>(k_q + static_cast<size_t>(s_idx) * 128u + col4);
                    const char4 vc = *reinterpret_cast<const char4*>(v_q + static_cast<size_t>(s_idx) * 128u + col4);
                    sK[dt][col4 + 0] = static_cast<float>(kc.x) * ks;
                    sK[dt][col4 + 1] = static_cast<float>(kc.y) * ks;
                    sK[dt][col4 + 2] = static_cast<float>(kc.z) * ks;
                    sK[dt][col4 + 3] = static_cast<float>(kc.w) * ks;
                    sV[dt][col4 + 0] = static_cast<float>(vc.x) * vs;
                    sV[dt][col4 + 1] = static_cast<float>(vc.y) * vs;
                    sV[dt][col4 + 2] = static_cast<float>(vc.z) * vs;
                    sV[dt][col4 + 3] = static_cast<float>(vc.w) * vs;
                }
            }
            __syncthreads();

            if (active_warp) {
                for (int dt = 0; dt < valid; ++dt) {
                    float dot = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        dot = fmaf(qv[i], sK[dt][lane + i * 32], dot);
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        dot += __shfl_xor_sync(0xffffffffu, dot, off);
                    }
                    const float sc = dot * inv_sqrt_d;
                    const float m_new = fmaxf(m, sc);
                    const float alpha = (s > 0.0f) ? __expf(m - m_new) : 0.0f;
                    const float p = __expf(sc - m_new);
                    s = s * alpha + p;
                    m = m_new;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        acc[i] = fmaf(acc[i], alpha, p * sV[dt][lane + i * 32]);
                    }
                }
            }
            __syncthreads();
        }
    } else {
        for (int t = t_start; t < t_end; ++t) {
            if (active_warp) {
                const int s_idx = kv_base * seq_len + t;
                const float ks = __ldg(k_scale + s_idx);
                const float vs = __ldg(v_scale + s_idx);
                float dot = 0.0f;
                const int vpl = (D + 31) >> 5;
                for (int i = 0; i < vpl; ++i) {
                    const int d = lane + i * 32;
                    if (d < D) dot = fmaf(qv[i], static_cast<float>(k_q[static_cast<size_t>(s_idx) * D + d]), dot);
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
                const float sc = dot * ks * inv_sqrt_d;
                const float m_new = fmaxf(m, sc);
                const float alpha = (s > 0.0f) ? __expf(m - m_new) : 0.0f;
                const float p = __expf(sc - m_new);
                s = s * alpha + p;
                m = m_new;
                for (int i = 0; i < vpl; ++i) {
                    const int d = lane + i * 32;
                    if (d < D) acc[i] = fmaf(acc[i], alpha, p * (static_cast<float>(v_q[static_cast<size_t>(s_idx) * D + d]) * vs));
                }
            }
        }
    }

    if (active_warp) {
        if (splits == 1) {
            const float inv_s = (s > 0.0f) ? __fdividef(1.0f, s) : 0.0f;
            float* op = out + static_cast<size_t>(bh) * D;
            const int vpl = (D + 31) >> 5;
            for (int i = 0; i < vpl; ++i) {
                const int d = lane + i * 32;
                if (d < D) op[d] = acc[i] * inv_s;
            }
        } else {
            const int slot = bh * kMaxSplits + sp;
            if (lane == 0) {
                g_dec_m[slot] = m;
                g_dec_l[slot] = s;
            }
            float* op = g_dec_o + static_cast<size_t>(slot) * kMaxHeadDim;
            const int vpl = (D + 31) >> 5;
            for (int i = 0; i < vpl; ++i) {
                const int d = lane + i * 32;
                if (d < D) op[d] = acc[i];
            }
        }
    }
}

__global__ void __launch_bounds__(128) qsa_decode_combine_kernel(
    int total_bh, int D, int splits, float* __restrict__ out
) {
    const int bh = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    if (bh >= total_bh) return;

    float gm = -1e30f;
    for (int sp = 0; sp < splits; ++sp) {
        const float l = g_dec_l[bh * kMaxSplits + sp];
        if (l > 0.0f) gm = fmaxf(gm, g_dec_m[bh * kMaxSplits + sp]);
    }
    float denom = 0.0f;
    float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int vpl = (D + 31) >> 5;
    for (int sp = 0; sp < splits; ++sp) {
        const int slot = bh * kMaxSplits + sp;
        const float l = g_dec_l[slot];
        if (l > 0.0f) {
            const float w = __expf(g_dec_m[slot] - gm);
            denom += l * w;
            const float* sp_o = g_dec_o + static_cast<size_t>(slot) * kMaxHeadDim;
            for (int i = 0; i < vpl; ++i) {
                const int d = lane + i * 32;
                if (d < D) o_acc[i] = fmaf(sp_o[d], w, o_acc[i]);
            }
        }
    }
    const float inv_d = (denom > 0.0f) ? __fdividef(1.0f, denom) : 0.0f;
    float* op = out + static_cast<size_t>(bh) * D;
    for (int i = 0; i < vpl; ++i) {
        const int d = lane + i * 32;
        if (d < D) op[d] = o_acc[i] * inv_d;
    }
}

__global__ void __launch_bounds__(128, 4) qsa_decode_fallback_kernel(
    int B, int Q_heads, int KV_heads, int D, int seq_len,
    const float* __restrict__ q,
    const int8_t* __restrict__ k_q,
    const int8_t* __restrict__ v_q,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ out
) {
    const int bh = static_cast<int>(blockIdx.x);
    const int b = bh / Q_heads;
    const int qh = bh % Q_heads;
    if (b >= B) return;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int gqa = Q_heads / KV_heads;
    const int kvh = qh / gqa;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    const float* q_ptr = q + static_cast<size_t>(bh) * D;
    const int kv_base = b * KV_heads + kvh;
    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int vpl = (D + 31) >> 5;
    for (int i = 0; i < vpl; ++i) { const int d = lane + i * 32; if (d < D) qv[i] = q_ptr[d]; }
    float m = -1e30f, s = 0.0f;
    for (int t = 0; t < seq_len; ++t) {
        const int s_idx = kv_base * seq_len + t;
        const float ks = k_scale[s_idx], vs = v_scale[s_idx];
        float dot = 0.0f;
        for (int i = 0; i < vpl; ++i) {
            const int d = lane + i * 32;
            if (d < D) dot += qv[i] * static_cast<float>(k_q[static_cast<size_t>(s_idx) * D + d]);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float sc = dot * ks * inv_sqrt_d;
        const float m_new = fmaxf(m, sc);
        const float alpha = (s > 0.0f) ? expf(m - m_new) : 0.0f;
        const float p = expf(sc - m_new);
        s = s * alpha + p; m = m_new;
        for (int i = 0; i < vpl; ++i) {
            const int d = lane + i * 32;
            if (d < D) acc[i] = acc[i] * alpha + p * (static_cast<float>(v_q[static_cast<size_t>(s_idx) * D + d]) * vs);
        }
    }
    const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
    float* o_ptr = out + static_cast<size_t>(bh) * D;
    for (int i = 0; i < vpl; ++i) { const int d = lane + i * 32; if (d < D) o_ptr[d] = acc[i] * inv_s; }
}

}  // namespace

extern "C" void qsa_decode_cuda_launch(
    int B, int Q_heads, int KV_heads, int D, int seq_len,
    const float* q, const int8_t* k_q, const int8_t* v_q,
    const float* k_scale, const float* v_scale, float* out,
    cudaStream_t stream
) {
    const int gqa = Q_heads / KV_heads;
    const int total_bh = B * Q_heads;
    if (gqa <= 8 && D <= kMaxHeadDim && total_bh <= kMaxTotalHeads) {
        const int splits = (seq_len >= 512) ? 16 : 1;
        dim3 grid(splits, KV_heads, B);
        qsa_decode_gqa_splitk_kernel<<<grid, gqa * 32, 0, stream>>>(
            B, Q_heads, KV_heads, D, seq_len, gqa, splits, q, k_q, v_q, k_scale, v_scale, out
        );
        if (splits > 1) {
            qsa_decode_combine_kernel<<<total_bh, 32, 0, stream>>>(total_bh, D, splits, out);
        }
    } else {
        qsa_decode_fallback_kernel<<<total_bh, 32, 0, stream>>>(
            B, Q_heads, KV_heads, D, seq_len, q, k_q, v_q, k_scale, v_scale, out
        );
    }
}
