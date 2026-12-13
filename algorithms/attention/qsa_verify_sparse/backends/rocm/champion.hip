#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <math.h>
#include <stdint.h>
#define __global__
#define __device__
#define __shared__
#endif

// ROCm Champion extracted from engine/backend/hip_kernels.hip (jet_qsparse_sparse_pv_kernel).
__global__ void hip_qsa_verify_sparse_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_pages,
    const float* __restrict__ v_pages,
    const int32_t* __restrict__ sel_pages,
    float* __restrict__ out,
    int q_tokens, int Q_heads, int KV_heads, int D, int page_tokens, int n_sel_pages
) {
#if defined(__HIPCC__)
    const int qt = blockIdx.x;
    const int qh = blockIdx.y;
    const int d = threadIdx.x;
    if (qt >= q_tokens || qh >= Q_heads || d >= D) return;
    const int kvh = qh / (Q_heads / KV_heads);
    const float scale = rsqrtf(static_cast<float>(D));
    const float* qp = q + (static_cast<size_t>(qt) * Q_heads + qh) * D;
    const size_t page_kv_stride = static_cast<size_t>(KV_heads) * page_tokens * D;
    float m = -1e30f, l = 0.0f, acc = 0.0f;
    for (int sp = 0; sp < n_sel_pages; ++sp) {
        const int pg = sel_pages[kvh * n_sel_pages + sp];
        const size_t pg_base = static_cast<size_t>(pg) * page_kv_stride + static_cast<size_t>(kvh) * page_tokens * D;
        for (int pt = 0; pt < page_tokens; ++pt) {
            const size_t tok_off = pg_base + static_cast<size_t>(pt) * D;
            float dot = 0.0f;
            for (int dd = 0; dd < D; ++dd) dot += qp[dd] * k_pages[tok_off + dd];
            const float sc = dot * scale;
            const float m_new = fmaxf(m, sc);
            const float eo = (l > 0.0f) ? expf(m - m_new) : 0.0f;
            const float ec = expf(sc - m_new);
            l = l * eo + ec;
            acc = acc * eo + ec * v_pages[tok_off + d];
            m = m_new;
        }
    }
    out[(static_cast<size_t>(qt) * Q_heads + qh) * D + d] = (l > 0.0f) ? (acc / l) : 0.0f;
#else
    (void)q; (void)k_pages; (void)v_pages; (void)sel_pages; (void)out;
    (void)q_tokens; (void)Q_heads; (void)KV_heads; (void)D; (void)page_tokens; (void)n_sel_pages;
#endif
}
