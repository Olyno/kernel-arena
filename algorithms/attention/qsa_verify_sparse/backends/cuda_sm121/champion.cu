// SM121 Challenger (`qsa_verify_gqa_splitp`) for attention/qsa_verify_sparse:
// GQA-grouped (up to 8 Q-heads per KV head) x split-page online-softmax kernel
// with float4 __ldg SMEM page staging (8x KV reuse) and __expf, 0 register spills.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

static constexpr int kMaxSplits = 4;
static constexpr int kMaxQSlots = 512;
static constexpr int kMaxD = 256;

__device__ float g_ver_m[kMaxQSlots * kMaxSplits];
__device__ float g_ver_l[kMaxQSlots * kMaxSplits];
__device__ float g_ver_o[kMaxQSlots * kMaxSplits * kMaxD];

__global__ void __launch_bounds__(256) qsa_verify_gqa_splitp_kernel(
    int q_tokens, int Q_heads, int KV_heads, int D, int page_tokens, int n_sel_pages,
    int gqa, int splits,
    const float* __restrict__ q,
    const float* __restrict__ k_pages,
    const float* __restrict__ v_pages,
    const int32_t* __restrict__ sel_pages,
    float* __restrict__ out
) {
    const int qt = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int sp = static_cast<int>(blockIdx.z);
    if (qt >= q_tokens || kvh >= KV_heads || sp >= splits) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool act_w = (warp < gqa);
    const int qh = kvh * gqa + warp;
    const int bh = qt * Q_heads + qh;

    const float scale = rsqrtf(static_cast<float>(D));
    const size_t page_kv_stride = static_cast<size_t>(KV_heads) * page_tokens * D;
    const int d4 = D >> 2;

    __shared__ float sK[16][132];
    __shared__ float sV[16][132];

    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (act_w) {
        const float* qp = q + static_cast<size_t>(bh) * D;
#pragma unroll
        for (int i = 0; i < 4; ++i) qv[i] = __ldg(qp + lane + i * 32);
    }

    float m = -1e30f, l = 0.0f;

    const int chunk_p = (n_sel_pages + splits - 1) / splits;
    const int p_start = sp * chunk_p;
    const int p_end = (p_start + chunk_p < n_sel_pages) ? (p_start + chunk_p) : n_sel_pages;

    for (int pi = p_start; pi < p_end; ++pi) {
        const int pg = __ldg(sel_pages + kvh * n_sel_pages + pi);
        const size_t pg_base = static_cast<size_t>(pg) * page_kv_stride + static_cast<size_t>(kvh) * page_tokens * D;
        for (int pt0 = 0; pt0 < page_tokens; pt0 += 16) {
            const int valid = (page_tokens - pt0 < 16) ? (page_tokens - pt0) : 16;
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx4 = tid + it * 256;
                const int dt = idx4 / d4;
                const int col4 = (idx4 % d4) * 4;
                if (dt < valid) {
                    const size_t tok_off = pg_base + static_cast<size_t>(pt0 + dt) * 128u + col4;
                    const float4 kv = *reinterpret_cast<const float4*>(k_pages + tok_off);
                    const float4 vv = *reinterpret_cast<const float4*>(v_pages + tok_off);
                    sK[dt][col4 + 0] = kv.x;
                    sK[dt][col4 + 1] = kv.y;
                    sK[dt][col4 + 2] = kv.z;
                    sK[dt][col4 + 3] = kv.w;
                    sV[dt][col4 + 0] = vv.x;
                    sV[dt][col4 + 1] = vv.y;
                    sV[dt][col4 + 2] = vv.z;
                    sV[dt][col4 + 3] = vv.w;
                }
            }
            __syncthreads();

            if (act_w) {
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
                    const float sc = dot * scale;
                    const float m_new = fmaxf(m, sc);
                    const float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
                    const float p = __expf(sc - m_new);
                    l = l * alpha + p;
                    m = m_new;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        acc[i] = fmaf(acc[i], alpha, p * sV[dt][lane + i * 32]);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (act_w) {
        if (splits == 1) {
            const float inv_l = (l > 0.0f) ? __fdividef(1.0f, l) : 0.0f;
            float* op = out + static_cast<size_t>(bh) * 128u;
#pragma unroll
            for (int i = 0; i < 4; ++i) op[lane + i * 32] = acc[i] * inv_l;
        } else {
            const int slot = bh * kMaxSplits + sp;
            if (lane == 0) {
                g_ver_m[slot] = m;
                g_ver_l[slot] = l;
            }
            float* op = g_ver_o + static_cast<size_t>(slot) * kMaxD;
#pragma unroll
            for (int i = 0; i < 4; ++i) op[lane + i * 32] = acc[i];
        }
    }
}

__global__ void __launch_bounds__(128) qsa_verify_combine_kernel(
    int total_slots, int D, int splits, float* __restrict__ out
) {
    const int bh = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    if (bh >= total_slots) return;
    float gm = -1e30f;
    for (int sp = 0; sp < splits; ++sp) {
        const float l = g_ver_l[bh * kMaxSplits + sp];
        if (l > 0.0f) gm = fmaxf(gm, g_ver_m[bh * kMaxSplits + sp]);
    }
    float denom = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sp = 0; sp < splits; ++sp) {
        const int slot = bh * kMaxSplits + sp;
        const float l = g_ver_l[slot];
        if (l > 0.0f) {
            const float w = __expf(g_ver_m[slot] - gm);
            denom += l * w;
            const float* sp_o = g_ver_o + static_cast<size_t>(slot) * kMaxD;
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = fmaf(sp_o[lane + i * 32], w, acc[i]);
        }
    }
    const float inv_d = (denom > 0.0f) ? __fdividef(1.0f, denom) : 0.0f;
    float* op = out + static_cast<size_t>(bh) * D;
#pragma unroll
    for (int i = 0; i < 4; ++i) op[lane + i * 32] = acc[i] * inv_d;
}

__global__ void __launch_bounds__(128, 2) qsa_verify_fallback_kernel(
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
    for (int i = 0; i < vpl; ++i) { const int d = lane + i * 32; if (d < D) qv[i] = qp[d]; }
    float m = -1e30f, l = 0.0f;
    for (int sp = 0; sp < n_sel_pages; ++sp) {
        const int pg = sel_pages[kvh * n_sel_pages + sp];
        const size_t pg_base = static_cast<size_t>(pg) * page_kv_stride + static_cast<size_t>(kvh) * page_tokens * D;
        for (int pt = 0; pt < page_tokens; ++pt) {
            const size_t tok_off = pg_base + static_cast<size_t>(pt) * D;
            float dot = 0.0f;
            for (int i = 0; i < vpl; ++i) { const int d = lane + i * 32; if (d < D) dot += qv[i] * k_pages[tok_off + d]; }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            const float sc = dot * scale;
            const float m_new = fmaxf(m, sc);
            const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
            const float p = expf(sc - m_new);
            l = l * alpha + p; m = m_new;
            for (int i = 0; i < vpl; ++i) { const int d = lane + i * 32; if (d < D) acc[i] = acc[i] * alpha + p * v_pages[tok_off + d]; }
        }
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* op = out + (static_cast<size_t>(qt) * Q_heads + qh) * D;
    for (int i = 0; i < vpl; ++i) { const int d = lane + i * 32; if (d < D) op[d] = acc[i] * inv_l; }
}

}  // namespace

extern "C" void qsa_verify_sparse_cuda_launch(
    int q_tokens, int Q_heads, int KV_heads, int D, int n_pages, int page_tokens, int n_sel_pages,
    const float* q, const float* k_pages, const float* v_pages, const int32_t* sel_pages,
    float* out, cudaStream_t stream
) {
    (void)n_pages;
    const int gqa = Q_heads / KV_heads;
    const int total_slots = q_tokens * Q_heads;
    if (D == 128 && gqa <= 8 && total_slots <= kMaxQSlots) {
        const int splits = (n_sel_pages >= 8) ? 2 : 1;
        dim3 grid(q_tokens, KV_heads, splits);
        qsa_verify_gqa_splitp_kernel<<<grid, gqa * 32, 0, stream>>>(
            q_tokens, Q_heads, KV_heads, D, page_tokens, n_sel_pages, gqa, splits, q, k_pages, v_pages, sel_pages, out
        );
        if (splits > 1) {
            qsa_verify_combine_kernel<<<total_slots, 32, 0, stream>>>(total_slots, D, splits, out);
        }
    } else {
        qsa_verify_fallback_kernel<<<dim3(q_tokens, Q_heads), 32, 0, stream>>>(
            q_tokens, Q_heads, KV_heads, D, page_tokens, n_sel_pages, q, k_pages, v_pages, sel_pages, out
        );
    }
}
