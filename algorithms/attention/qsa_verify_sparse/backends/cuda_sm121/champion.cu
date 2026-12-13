#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// SM121 Champion extracted from engine/cuda/nie_qsa_verify_kernels.cu & nie_jet_qsparse.cu.
__global__ void __launch_bounds__(128, 2) qsa_verify_sparse_sm121_kernel(
    int q_tokens, int Q_heads, int KV_heads, int D, int page_tokens, int n_sel_pages,
    const float* __restrict__ q,
    const float* __restrict__ k_pages,
    const float* __restrict__ v_pages,
    const int32_t* __restrict__ sel_pages,
    float* __restrict__ out
) {
    const int qt = static_cast<int>(blockIdx.x);
    const int qh = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    if (qt >= q_tokens || qh >= Q_heads) return;

    const int kvh = qh / (Q_heads / KV_heads);
    const float scale = rsqrtf(static_cast<float>(D));
    const float* qp = q + (static_cast<size_t>(qt) * Q_heads + qh) * D;
    const size_t page_kv_stride = static_cast<size_t>(KV_heads) * page_tokens * D;
    const int vpl = (D + 31) >> 5;

    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < vpl; ++i) {
        const int d = lane + i * 32;
        if (d < D) qv[i] = qp[d];
    }

    float m = -1e30f;
    float l = 0.0f;
    for (int sp = 0; sp < n_sel_pages; ++sp) {
        const int pg = sel_pages[kvh * n_sel_pages + sp];
        const size_t pg_base = static_cast<size_t>(pg) * page_kv_stride + static_cast<size_t>(kvh) * page_tokens * D;
        for (int pt = 0; pt < page_tokens; ++pt) {
            const size_t tok_off = pg_base + static_cast<size_t>(pt) * D;
            float dot = 0.0f;
            for (int i = 0; i < vpl; ++i) {
                const int d = lane + i * 32;
                if (d < D) dot += qv[i] * k_pages[tok_off + d];
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            const float sc = dot * scale;
            const float m_new = fmaxf(m, sc);
            const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
            const float p = expf(sc - m_new);
            l = l * alpha + p;
            m = m_new;
            for (int i = 0; i < vpl; ++i) {
                const int d = lane + i * 32;
                if (d < D) acc[i] = acc[i] * alpha + p * v_pages[tok_off + d];
            }
        }
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* op = out + (static_cast<size_t>(qt) * Q_heads + qh) * D;
    for (int i = 0; i < vpl; ++i) {
        const int d = lane + i * 32;
        if (d < D) op[d] = acc[i] * inv_l;
    }
}

extern "C" void qsa_verify_sparse_cuda_launch(
    int q_tokens, int Q_heads, int KV_heads, int D, int n_pages, int page_tokens, int n_sel_pages,
    const float* q, const float* k_pages, const float* v_pages, const int32_t* sel_pages,
    float* out, cudaStream_t stream
) {
    (void)n_pages;
    dim3 grid(q_tokens, Q_heads);
    qsa_verify_sparse_sm121_kernel<<<grid, 32, 0, stream>>>(
        q_tokens, Q_heads, KV_heads, D, page_tokens, n_sel_pages, q, k_pages, v_pages, sel_pages, out
    );
}
