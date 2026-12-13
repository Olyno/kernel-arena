#include <cuda_runtime.h>
#include <math.h>

// Portable CUDA Champion extracted from engine/cuda/inkling2_fa2.cu.
__global__ void ink2_fa2_prefill_kernel(
    int seq_len, int Q_heads, int KV_heads, int D,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out
) {
    const int tq = static_cast<int>(blockIdx.x);
    const int qh = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (tq >= seq_len || qh >= Q_heads || d >= D) return;

    const int kvh = qh / (Q_heads / KV_heads);
    const float scale = rsqrtf(static_cast<float>(D));
    const float* qp = q + (static_cast<size_t>(tq) * Q_heads + qh) * D;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;
    for (int tk = 0; tk <= tq; ++tk) {
        const size_t kv_off = (static_cast<size_t>(tk) * KV_heads + kvh) * D;
        float dot = 0.0f;
        for (int dd = 0; dd < D; ++dd) dot += qp[dd] * k[kv_off + dd];
        const float sc = dot * scale;
        const float m_new = fmaxf(m, sc);
        const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float p = expf(sc - m_new);
        l = l * alpha + p;
        acc = acc * alpha + p * v[kv_off + d];
        m = m_new;
    }
    out[(static_cast<size_t>(tq) * Q_heads + qh) * D + d] = (l > 0.0f) ? (acc / l) : 0.0f;
}
