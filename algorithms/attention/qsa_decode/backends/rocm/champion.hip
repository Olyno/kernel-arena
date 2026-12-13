#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <math.h>
#include <stdint.h>
#define __global__
#define __device__
#define __shared__
#endif

// ROCm Champion extracted from engine/backend/hip_kernels.hip (aiter_mla_gqa_decode_kernel).
template <int WAVE_SIZE>
__global__ void hip_qsa_decode_kernel(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_q,
    const int8_t* __restrict__ v_q,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ out,
    int n_q, int n_kv, int head_dim, int seq_len
) {
#if defined(__HIPCC__)
    const int q_head = blockIdx.x;
    if (q_head >= n_q) return;
    const int kv_head = q_head / (n_q / n_kv);
    const int tid = threadIdx.x;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc_v = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        const int s_idx = kv_head * seq_len + t;
        float qk = 0.0f;
        for (int d = tid; d < head_dim; d += WAVE_SIZE) {
            qk += q[q_head * head_dim + d] * static_cast<float>(k_q[s_idx * head_dim + d]);
        }
        for (int off = WAVE_SIZE >> 1; off > 0; off >>= 1) qk += __shfl_xor(qk, off, WAVE_SIZE);
        const float score = qk * k_scale[s_idx] * inv_sqrt_d;
        const float m_new = fmaxf(m_max, score);
        const float p_prev = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        const float p_cur = expf(score - m_new);
        l_sum = l_sum * p_prev + p_cur;
        if (tid < head_dim) {
            acc_v = acc_v * p_prev + p_cur * (static_cast<float>(v_q[s_idx * head_dim + tid]) * v_scale[s_idx]);
        }
        m_max = m_new;
    }
    if (tid < head_dim && l_sum > 0.0f) out[q_head * head_dim + tid] = acc_v / l_sum;
#else
    (void)q; (void)k_q; (void)v_q; (void)k_scale; (void)v_scale; (void)out;
    (void)n_q; (void)n_kv; (void)head_dim; (void)seq_len;
#endif
}
