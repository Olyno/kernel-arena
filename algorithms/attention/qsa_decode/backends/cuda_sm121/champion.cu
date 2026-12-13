#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// SM121 Champion extracted from engine/cuda/nie_qsa_decode.cu & nie_qsa_tc_helpers.cuh:
// Single-warp online-softmax quantized GQA decode kernel.
__global__ void __launch_bounds__(128, 4) qsa_decode_sm121_kernel(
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
    for (int i = 0; i < vpl; ++i) {
        const int d = lane + i * 32;
        if (d < D) qv[i] = q_ptr[d];
    }

    float m = -1e30f;
    float s = 0.0f;
    for (int t = 0; t < seq_len; ++t) {
        const int s_idx = kv_base * seq_len + t;
        const float ks = k_scale[s_idx];
        const float vs = v_scale[s_idx];
        float dot = 0.0f;
        for (int i = 0; i < vpl; ++i) {
            const int d = lane + i * 32;
            if (d < D) dot += qv[i] * static_cast<float>(k_q[static_cast<size_t>(s_idx) * D + d]);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        const float sc = dot * ks * inv_sqrt_d;
        const float m_new = fmaxf(m, sc);
        const float alpha = (s > 0.0f) ? expf(m - m_new) : 0.0f;
        const float p = expf(sc - m_new);
        s = s * alpha + p;
        m = m_new;
        for (int i = 0; i < vpl; ++i) {
            const int d = lane + i * 32;
            if (d < D) {
                const float vv = static_cast<float>(v_q[static_cast<size_t>(s_idx) * D + d]) * vs;
                acc[i] = acc[i] * alpha + p * vv;
            }
        }
    }

    const float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
    float* o_ptr = out + static_cast<size_t>(bh) * D;
    for (int i = 0; i < vpl; ++i) {
        const int d = lane + i * 32;
        if (d < D) o_ptr[d] = acc[i] * inv_s;
    }
}

extern "C" void qsa_decode_cuda_launch(
    int B, int Q_heads, int KV_heads, int D, int seq_len,
    const float* q, const int8_t* k_q, const int8_t* v_q,
    const float* k_scale, const float* v_scale, float* out,
    cudaStream_t stream
) {
    qsa_decode_sm121_kernel<<<B * Q_heads, 32, 0, stream>>>(
        B, Q_heads, KV_heads, D, seq_len, q, k_q, v_q, k_scale, v_scale, out
    );
}
