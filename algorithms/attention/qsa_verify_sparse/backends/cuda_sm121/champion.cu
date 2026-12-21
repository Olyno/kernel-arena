// SM121 Champion (`qsa_verify_sparse`) for attention/qsa_verify_sparse: tensor-core split
// verify attention with double-buffered K/V prefetch. Split-state scratch is caller-owned:
// kernels read/write stream-ordered workspace memory, never shared mutable device globals.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "qsa_verify_sparse_helpers.cuh"

namespace {

template <int D>
__global__ void __launch_bounds__(256) qsa_verify_mma_qt8_overlap_kernel(
    int q_tokens, int Q_heads, int KV_heads, int page_tokens, int n_sel_pages,
    int gqa, int splits,
    float* __restrict__ ws_m, float* __restrict__ ws_l, float* __restrict__ ws_o,
    unsigned o_stride_f,
    const float* __restrict__ q,
    const float* __restrict__ k_pages,
    const float* __restrict__ v_pages,
    const int32_t* __restrict__ sel_pages,
    float* __restrict__ out
) {
    constexpr int BC = 16;
    constexpr int K_SLICES = D >> 4;
    constexpr int T_TILES = D >> 3;
    constexpr int D8_PER_ROW = D >> 3;
    constexpr float kLog2E = 1.4426950408889634f;
    const float q_scale = rsqrtf(static_cast<float>(D)) * kLog2E;

    const int sp = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    if (sp >= splits || kvh >= KV_heads) return;

    const int tid_all = static_cast<int>(threadIdx.x);
    const int warp = tid_all >> 5;
    const int lane = tid_all & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const bool act_w = (warp < gqa);
    const int qh = kvh * gqa + warp;
    const bool valid_qt = (gid < q_tokens);

    __shared__ __align__(16) __half sK[2][BC][D];
    __shared__ __align__(16) __half sV[2][BC][D];

    unsigned q_reg[K_SLICES][2];
    if (act_w) {
        const float* qp = valid_qt ? (q + (static_cast<size_t>(gid) * Q_heads + qh) * D) : q;
#pragma unroll
        for (int ks = 0; ks < K_SLICES; ++ks) {
            const int d0 = ks * 16 + tid4 * 2;
            if (valid_qt) {
                const float2 fa = __ldg(reinterpret_cast<const float2*>(qp + d0));
                const float2 fb = __ldg(reinterpret_cast<const float2*>(qp + d0 + 8));
                q_reg[ks][0] = vs_pack_h2(fa.x * q_scale, fa.y * q_scale);
                q_reg[ks][1] = vs_pack_h2(fb.x * q_scale, fb.y * q_scale);
            } else {
                q_reg[ks][0] = 0u;
                q_reg[ks][1] = 0u;
            }
        }
    }

    float o_acc[T_TILES][2];
#pragma unroll
    for (int t = 0; t < T_TILES; ++t) { o_acc[t][0] = 0.0f; o_acc[t][1] = 0.0f; }
    float m_row = -1e30f;
    float l_row = 0.0f;

    const size_t page_kv_stride = static_cast<size_t>(KV_heads) * page_tokens * D;
    const size_t kvh_page_off = static_cast<size_t>(kvh) * page_tokens * D;
    const int tiles_per_page = (page_tokens + BC - 1) / BC;
    const int total_all_tiles = n_sel_pages * tiles_per_page;
    const int q_t = total_all_tiles / splits;
    const int r_t = total_all_tiles - q_t * splits;
    const int t_start = sp * q_t + ((sp < r_t) ? sp : r_t);
    const int local_tiles = q_t + ((sp < r_t) ? 1 : 0);
    const int t_end = t_start + local_tiles;

    constexpr int kGroups = BC * D8_PER_ROW;
    const bool has_load = (tid_all < kGroups);
    const int ld_dt = has_load ? (tid_all / D8_PER_ROW) : 0;
    const int ld_col8 = has_load ? (tid_all - ld_dt * D8_PER_ROW) : 0;
    const int ld_d8 = ld_col8 << 3;
    const int ld_swz = has_load ? vs_swz<D>(ld_dt, ld_col8) : 0;
    const int32_t* sel_kvh = sel_pages + kvh * n_sel_pages;

    auto fetch_kv = [&](int g_tile, float4& k0, float4& k1, float4& v0, float4& v1) {
        if (!has_load) return;
        const int pi = g_tile / tiles_per_page;
        const int pt0 = (g_tile - pi * tiles_per_page) * BC;
        const int pt = pt0 + ld_dt;
        if (pt < page_tokens) {
            const int pg = __ldg(sel_kvh + pi);
            const size_t off = static_cast<size_t>(pg) * page_kv_stride + kvh_page_off +
                               static_cast<size_t>(pt) * D + ld_d8;
            k0 = __ldg(reinterpret_cast<const float4*>(k_pages + off + 0));
            k1 = __ldg(reinterpret_cast<const float4*>(k_pages + off + 4));
            v0 = __ldg(reinterpret_cast<const float4*>(v_pages + off + 0));
            v1 = __ldg(reinterpret_cast<const float4*>(v_pages + off + 4));
        } else {
            k0 = k1 = v0 = v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };

    auto store_kv = [&](int buf, const float4& k0, const float4& k1, const float4& v0, const float4& v1) {
        if (!has_load) return;
        *reinterpret_cast<uint4*>(&sK[buf][ld_dt][ld_swz]) = make_uint4(
            vs_pack_h2(k0.x, k0.y), vs_pack_h2(k0.z, k0.w),
            vs_pack_h2(k1.x, k1.y), vs_pack_h2(k1.z, k1.w));
        *reinterpret_cast<uint4*>(&sV[buf][ld_dt][ld_swz]) = make_uint4(
            vs_pack_h2(v0.x, v0.y), vs_pack_h2(v0.z, v0.w),
            vs_pack_h2(v1.x, v1.y), vs_pack_h2(v1.z, v1.w));
    };

    if (local_tiles > 0) {
        float4 fk0, fk1, fv0, fv1;
        fetch_kv(t_start, fk0, fk1, fv0, fv1);
        store_kv(0, fk0, fk1, fv0, fv1);
        __syncthreads();
    }

    const int ldm_k_row = (lane & 7) + ((lane >> 4) << 3);
    const int ldm_k_col8_off = (lane >> 3) & 1;
    const int ldm_v_row = lane & 15;
    const int ldm_v_col8_off = lane >> 4;

    for (int i = 0; i < local_tiles; ++i) {
        const int cur = i & 1;
        const int g_tile = t_start + i;
        const int pi = g_tile / tiles_per_page;
        const int pt0 = (g_tile - pi * tiles_per_page) * BC;
        const int valid = (page_tokens - pt0 < BC) ? (page_tokens - pt0) : BC;

        float4 nk0, nk1, nv0, nv1;
        const bool has_next = (i + 1 < local_tiles);
        if (has_next) {
            fetch_kv(g_tile + 1, nk0, nk1, nv0, nv1);
        }

        if (act_w) {
            float s0 = 0.0f, s1 = 0.0f, d2_u = 0.0f, d3_u = 0.0f;
            float s2 = 0.0f, s3 = 0.0f, d2b_u = 0.0f, d3b_u = 0.0f;
#pragma unroll
            for (int ks = 0; ks < K_SLICES; ++ks) {
                unsigned kb0_a, kb1_a, kb0_b, kb1_b;
                vs_ldmatrix_x4<false>(&sK[cur][ldm_k_row][vs_swz<D>(ldm_k_row, ks * 2 + ldm_k_col8_off)],
                                      kb0_a, kb1_a, kb0_b, kb1_b);
                vs_mma_m16n8k16_f16(s0, s1, d2_u, d3_u,
                                    q_reg[ks][0], 0u, q_reg[ks][1], 0u, kb0_a, kb1_a);
                vs_mma_m16n8k16_f16(s2, s3, d2b_u, d3b_u,
                                    q_reg[ks][0], 0u, q_reg[ks][1], 0u, kb0_b, kb1_b);
            }

            const int col0 = tid4 * 2;
            if (!valid_qt || col0 >= valid) s0 = -1e30f;
            if (!valid_qt || col0 + 1 >= valid) s1 = -1e30f;
            if (!valid_qt || 8 + col0 >= valid) s2 = -1e30f;
            if (!valid_qt || 8 + col0 + 1 >= valid) s3 = -1e30f;

            float rmax = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            const float m_new = fmaxf(m_row, rmax);
            const float alpha = (l_row > 0.0f) ? vs_ex2(m_row - m_new) : 0.0f;
            const float p0 = (valid_qt && col0 < valid) ? vs_ex2(s0 - m_new) : 0.0f;
            const float p1 = (valid_qt && col0 + 1 < valid) ? vs_ex2(s1 - m_new) : 0.0f;
            const float p2 = (valid_qt && 8 + col0 < valid) ? vs_ex2(s2 - m_new) : 0.0f;
            const float p3 = (valid_qt && 8 + col0 + 1 < valid) ? vs_ex2(s3 - m_new) : 0.0f;
            float rsum = p0 + p1 + p2 + p3;
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            l_row = l_row * alpha + rsum;
            m_row = m_new;

            const unsigned pa0 = vs_pack_h2(p0, p1);
            const unsigned pa2 = vs_pack_h2(p2, p3);

#pragma unroll
            for (int t = 0; t < T_TILES; t += 2) {
                o_acc[t][0] *= alpha; o_acc[t][1] *= alpha;
                o_acc[t + 1][0] *= alpha; o_acc[t + 1][1] *= alpha;
                unsigned vb0, vb1, vb2, vb3;
                vs_ldmatrix_x4<true>(&sV[cur][ldm_v_row][vs_swz<D>(ldm_v_row, t + ldm_v_col8_off)],
                                     vb0, vb1, vb2, vb3);
                float tmp2 = 0.0f, tmp3 = 0.0f;
                vs_mma_m16n8k16_f16(o_acc[t][0], o_acc[t][1], tmp2, tmp3,
                                    pa0, 0u, pa2, 0u, vb0, vb1);
                float tmp2b = 0.0f, tmp3b = 0.0f;
                vs_mma_m16n8k16_f16(o_acc[t + 1][0], o_acc[t + 1][1], tmp2b, tmp3b,
                                    pa0, 0u, pa2, 0u, vb2, vb3);
            }
        }

        if (has_next) {
            store_kv(cur ^ 1, nk0, nk1, nv0, nv1);
            __syncthreads();
        }
    }

    if (act_w && valid_qt) {
        const int bh = gid * Q_heads + qh;
        if (splits == 1) {
            const float inv_l = (l_row > 0.0f) ? __fdividef(1.0f, l_row) : 0.0f;
            float* op = out + static_cast<size_t>(bh) * D;
#pragma unroll
            for (int t = 0; t < T_TILES; ++t) {
                const int d0 = t * 8 + tid4 * 2;
                *reinterpret_cast<float2*>(op + d0) = make_float2(o_acc[t][0] * inv_l, o_acc[t][1] * inv_l);
            }
        } else {
            const int slot = bh * splits + sp;
            if (tid4 == 0) {
                ws_m[slot] = m_row;
                ws_l[slot] = l_row;
            }
            float* dst = ws_o + static_cast<size_t>(slot) * o_stride_f;
#pragma unroll
            for (int t = 0; t < T_TILES; ++t) {
                const int d0 = t * 8 + tid4 * 2;
                *reinterpret_cast<float2*>(dst + d0) = make_float2(o_acc[t][0], o_acc[t][1]);
            }
        }
    }
}

void vs_launch_core(
    int q_tokens, int Q_heads, int KV_heads, int D, int page_tokens, int n_sel_pages,
    const float* q, const float* k_pages, const float* v_pages, const int32_t* sel_pages,
    float* out, void* ws, cudaStream_t stream
) {
    if (KV_heads <= 0 || Q_heads < KV_heads || (Q_heads % KV_heads) != 0) return;  // invalid grouped-query geometry
    const int gqa = Q_heads / KV_heads;
    const int total_slots = q_tokens * Q_heads;
    const bool aligned16 = ((((uintptr_t)q | (uintptr_t)k_pages | (uintptr_t)v_pages) & 15u) == 0u);
    if ((D == 128 || D == 32) && q_tokens <= 8 && gqa <= 8 && total_slots <= kMaxQSlots && aligned16) {
        const int splits = vs_pick_splits(page_tokens, n_sel_pages);
        float* ws_m = static_cast<float*>(ws);
        float* ws_l = nullptr;
        float* ws_o = nullptr;
        unsigned o_stride_f = 0u;
        if (splits > 1) {
            const unsigned long long ml = vs_align_up(
                static_cast<unsigned long long>(total_slots) * static_cast<unsigned long long>(splits) * 4ull,
                kVsAlign);
            ws_l = reinterpret_cast<float*>(static_cast<unsigned char*>(ws) + ml);
            ws_o = reinterpret_cast<float*>(static_cast<unsigned char*>(ws) + 2ull * ml);
            o_stride_f = static_cast<unsigned>((D + 3) & ~3);
        }
        dim3 grid(splits, KV_heads);
        if (D == 128) {
            qsa_verify_mma_qt8_overlap_kernel<128><<<grid, 256, 0, stream>>>(
                q_tokens, Q_heads, KV_heads, page_tokens, n_sel_pages, gqa, splits,
                ws_m, ws_l, ws_o, o_stride_f, q, k_pages, v_pages, sel_pages, out);
        } else {
            qsa_verify_mma_qt8_overlap_kernel<32><<<grid, 256, 0, stream>>>(
                q_tokens, Q_heads, KV_heads, page_tokens, n_sel_pages, gqa, splits,
                ws_m, ws_l, ws_o, o_stride_f, q, k_pages, v_pages, sel_pages, out);
        }
        if (splits > 1) {
            qsa_verify_combine_ex2_kernel<<<(total_slots + 3) >> 2, 128, 0, stream>>>(
                total_slots, D, splits, o_stride_f, ws_m, ws_l, ws_o, out);
        }
    } else {
        qsa_verify_fallback_kernel<<<dim3(q_tokens, Q_heads), 32, 0, stream>>>(
            q_tokens, Q_heads, KV_heads, D, page_tokens, n_sel_pages, q, k_pages, v_pages, sel_pages, out);
    }
}

}  // namespace

extern "C" unsigned long long qsa_verify_sparse_cuda_scratch_bytes(
    int q_tokens, int Q_heads, int KV_heads, int D, int page_tokens, int n_sel_pages
) {
    if (KV_heads <= 0 || Q_heads < KV_heads || (Q_heads % KV_heads) != 0) return 0ull;
    if ((D != 128 && D != 32) || q_tokens <= 0 || q_tokens > 8) return 0ull;
    if (Q_heads / KV_heads > 8) return 0ull;
    const int total_slots = q_tokens * Q_heads;
    if (total_slots > kMaxQSlots) return 0ull;
    return vs_scratch_bytes_pure(total_slots, vs_pick_splits(page_tokens, n_sel_pages), D, kVsAlign);
}

extern "C" void qsa_verify_sparse_cuda_launch_ws(
    int q_tokens, int Q_heads, int KV_heads, int D, int n_pages, int page_tokens, int n_sel_pages,
    const float* q, const float* k_pages, const float* v_pages, const int32_t* sel_pages,
    float* out, void* ws, unsigned long long ws_bytes, cudaStream_t stream
) {
    (void)n_pages;
    const unsigned long long need = qsa_verify_sparse_cuda_scratch_bytes(q_tokens, Q_heads, KV_heads, D, page_tokens, n_sel_pages);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ws);
    if (need > 0ull && (ws == nullptr || (addr & (kVsAlign - 1ull)) != 0ull || ws_bytes < need)) {
        return;  // caller-owned workspace contract unsatisfied for this geometry
    }
    vs_launch_core(q_tokens, Q_heads, KV_heads, D, page_tokens, n_sel_pages, q, k_pages, v_pages, sel_pages, out, ws, stream);
}

extern "C" void qsa_verify_sparse_cuda_launch(
    int q_tokens, int Q_heads, int KV_heads, int D, int n_pages, int page_tokens, int n_sel_pages,
    const float* q, const float* k_pages, const float* v_pages, const int32_t* sel_pages,
    float* out, cudaStream_t stream
) {
    (void)n_pages;
    void* ws = nullptr;
    const unsigned long long need = qsa_verify_sparse_cuda_scratch_bytes(q_tokens, Q_heads, KV_heads, D, page_tokens, n_sel_pages);
    if (need > 0ull) {
        // stream-ordered private scratch: capture-safe, no shared mutable registry, no cross-stream lock
        if (cudaMallocAsync(&ws, static_cast<size_t>(need), stream) != cudaSuccess) return;
    }
    vs_launch_core(q_tokens, Q_heads, KV_heads, D, page_tokens, n_sel_pages, q, k_pages, v_pages, sel_pages, out, ws, stream);
    if (need > 0ull) (void)cudaFreeAsync(ws, stream);
}
