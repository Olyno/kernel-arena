// SM121 Challenger (`qsa_verify_direct_fp16_split12`) for attention/qsa_verify_sparse:
// Eliminates 32 KiB rawK/rawV FP32 SMEM staging and its extra __syncthreads() per tile:
// overlaps direct float4 __ldg prefetch of next KV tile with current MMA, packs directly
// to double-buffered XOR-swizzled FP16 sK[2]/sV[2] (16 KiB SMEM), splits across
// tile-level 12*KV_heads (48 CTAs = 1 balanced wave), and combines with 4-warp float4 CTAs.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

static constexpr int kMaxSplits = 24;
static constexpr int kMaxQSlots = 512;
static constexpr int kMaxD = 256;

__device__ float g_ver_m[kMaxQSlots * kMaxSplits];
__device__ float g_ver_l[kMaxQSlots * kMaxSplits];
__device__ float g_ver_o[kMaxQSlots * kMaxSplits * kMaxD];

__device__ __forceinline__ unsigned vs_pack_h2(float a, float b) {
    const __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&h2);
}

__device__ __forceinline__ float vs_ex2(float x) {
#if defined(__CUDA_ARCH__)
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
#else
    return exp2f(x);
#endif
}

template <int D>
__device__ __forceinline__ int vs_swz(int row, int col8) {
    constexpr int kMask = ((D >> 3) >= 8) ? 7 : ((D >> 3) - 1);
    return (col8 ^ (row & kMask)) << 3;
}

__device__ __forceinline__ void vs_ldmatrix_x4(
    const __half* smem_ptr, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa));
#else
    (void)smem_ptr; r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void vs_ldmatrix_x4_trans(
    const __half* smem_ptr, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa));
#else
    (void)smem_ptr; r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void vs_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

template <int D>
__global__ void __launch_bounds__(256) qsa_verify_mma_qt8_kernel(
    int q_tokens, int Q_heads, int KV_heads, int page_tokens, int n_sel_pages,
    int gqa, int splits,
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
    const int tiles_per_page = (page_tokens + BC - 1) / BC;
    const int total_all_tiles = n_sel_pages * tiles_per_page;
    const int chunk_t = (total_all_tiles + splits - 1) / splits;
    const int t_start = sp * chunk_t;
    const int t_end = (t_start + chunk_t < total_all_tiles) ? (t_start + chunk_t) : total_all_tiles;
    const int local_tiles = (t_end > t_start) ? (t_end - t_start) : 0;

    // 256 threads loading BC*D8_PER_ROW groups of 8 floats:
    // D=128 -> 16*16=256 groups (exact 1 group/thread!), D=32 -> 16*4=64 groups (tid_all < 64)
    constexpr int kGroups = BC * D8_PER_ROW;
    const bool has_load = (tid_all < kGroups);
    const int ld_dt = has_load ? (tid_all / D8_PER_ROW) : 0;
    const int ld_col8 = has_load ? (tid_all - ld_dt * D8_PER_ROW) : 0;
    const int ld_d8 = ld_col8 << 3;
    const int ld_swz = has_load ? vs_swz<D>(ld_dt, ld_col8) : 0;

    auto fetch_kv = [&](int g_tile, float4& k0, float4& k1, float4& v0, float4& v1) {
        if (!has_load) return;
        const int pi = g_tile / tiles_per_page;
        const int pt0 = (g_tile - pi * tiles_per_page) * BC;
        const int pt = pt0 + ld_dt;
        if (pt < page_tokens) {
            const int pg = __ldg(sel_pages + kvh * n_sel_pages + pi);
            const size_t off = static_cast<size_t>(pg) * page_kv_stride +
                               static_cast<size_t>(kvh) * page_tokens * D +
                               static_cast<size_t>(pt) * D + ld_d8;
            k0 = __ldg(reinterpret_cast<const float4*>(k_pages + off + 0));
            k1 = __ldg(reinterpret_cast<const float4*>(k_pages + off + 4));
            v0 = __ldg(reinterpret_cast<const float4*>(v_pages + off + 0));
            v1 = __ldg(reinterpret_cast<const float4*>(v_pages + off + 4));
        } else {
            k0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            k1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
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

        if (act_w) {
            float s0 = 0.0f, s1 = 0.0f, d2_u = 0.0f, d3_u = 0.0f;
            float s2 = 0.0f, s3 = 0.0f, d2b_u = 0.0f, d3b_u = 0.0f;
#pragma unroll
            for (int ks = 0; ks < K_SLICES; ++ks) {
                unsigned kb0_a, kb1_a, kb0_b, kb1_b;
                vs_ldmatrix_x4(&sK[cur][ldm_k_row][vs_swz<D>(ldm_k_row, ks * 2 + ldm_k_col8_off)],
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
                vs_ldmatrix_x4_trans(&sV[cur][ldm_v_row][vs_swz<D>(ldm_v_row, t + ldm_v_col8_off)],
                                     vb0, vb1, vb2, vb3);
                float tmp2 = 0.0f, tmp3 = 0.0f;
                vs_mma_m16n8k16_f16(o_acc[t][0], o_acc[t][1], tmp2, tmp3,
                                    pa0, 0u, pa2, 0u, vb0, vb1);
                float tmp2b = 0.0f, tmp3b = 0.0f;
                vs_mma_m16n8k16_f16(o_acc[t + 1][0], o_acc[t + 1][1], tmp2b, tmp3b,
                                    pa0, 0u, pa2, 0u, vb2, vb3);
            }
        }

        if (i + 1 < local_tiles) {
            float4 nk0, nk1, nv0, nv1;
            fetch_kv(g_tile + 1, nk0, nk1, nv0, nv1);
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
            const int slot = bh * kMaxSplits + sp;
            if (tid4 == 0) {
                g_ver_m[slot] = m_row;
                g_ver_l[slot] = l_row;
            }
            float* dst = g_ver_o + static_cast<size_t>(slot) * kMaxD;
#pragma unroll
            for (int t = 0; t < T_TILES; ++t) {
                const int d0 = t * 8 + tid4 * 2;
                *reinterpret_cast<float2*>(dst + d0) = make_float2(o_acc[t][0], o_acc[t][1]);
            }
        }
    }
}

__global__ void __launch_bounds__(128) qsa_verify_combine_ex2_kernel(
    int total_slots, int D, int splits, float* __restrict__ out
) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int bh = static_cast<int>(blockIdx.x) * 4 + warp;
    if (bh >= total_slots) return;
    float gm = -1e30f;
    for (int sp = 0; sp < splits; ++sp) {
        const float l = g_ver_l[bh * kMaxSplits + sp];
        if (l > 0.0f) gm = fmaxf(gm, g_ver_m[bh * kMaxSplits + sp]);
    }
    if ((D & 3) == 0 && (lane * 4) < D) {
        float denom = 0.0f;
        float4 o4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int d = lane * 4;
        for (int sp = 0; sp < splits; ++sp) {
            const int slot = bh * kMaxSplits + sp;
            const float l = g_ver_l[slot];
            if (l > 0.0f) {
                const float w = vs_ex2(g_ver_m[slot] - gm);
                denom += l * w;
                const float4 v4 = *reinterpret_cast<const float4*>(g_ver_o + static_cast<size_t>(slot) * kMaxD + d);
                o4.x = fmaf(v4.x, w, o4.x);
                o4.y = fmaf(v4.y, w, o4.y);
                o4.z = fmaf(v4.z, w, o4.z);
                o4.w = fmaf(v4.w, w, o4.w);
            }
        }
        const float inv_d = (denom > 0.0f) ? __fdividef(1.0f, denom) : 0.0f;
        *reinterpret_cast<float4*>(out + static_cast<size_t>(bh) * D + d) =
            make_float4(o4.x * inv_d, o4.y * inv_d, o4.z * inv_d, o4.w * inv_d);
        return;
    }
    const int vpl = (D + 31) >> 5;
    float denom = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sp = 0; sp < splits; ++sp) {
        const int slot = bh * kMaxSplits + sp;
        const float l = g_ver_l[slot];
        if (l > 0.0f) {
            const float w = vs_ex2(g_ver_m[slot] - gm);
            denom += l * w;
            const float* sp_o = g_ver_o + static_cast<size_t>(slot) * kMaxD;
            for (int i = 0; i < vpl; ++i) {
                const int d = lane + i * 32;
                if (d < D) acc[i] = fmaf(sp_o[d], w, acc[i]);
            }
        }
    }
    const float inv_d = (denom > 0.0f) ? __fdividef(1.0f, denom) : 0.0f;
    float* op = out + static_cast<size_t>(bh) * D;
    for (int i = 0; i < vpl; ++i) {
        const int d = lane + i * 32;
        if (d < D) op[d] = acc[i] * inv_d;
    }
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
    const bool aligned16 = ((((uintptr_t)q | (uintptr_t)k_pages | (uintptr_t)v_pages) & 15u) == 0u);
    if ((D == 128 || D == 32) && q_tokens <= 8 && gqa <= 8 && total_slots <= kMaxQSlots && aligned16) {
        const int tiles_per_page = (page_tokens + 15) >> 4;
        const int total_all_tiles = n_sel_pages * tiles_per_page;
        int splits = (total_all_tiles >= 24) ? 12 : total_all_tiles;
        if (splits > kMaxSplits) splits = kMaxSplits;
        if (splits < 1) splits = 1;
        dim3 grid(splits, KV_heads);
        if (D == 128) {
            qsa_verify_mma_qt8_kernel<128><<<grid, 256, 0, stream>>>(
                q_tokens, Q_heads, KV_heads, page_tokens, n_sel_pages, gqa, splits,
                q, k_pages, v_pages, sel_pages, out
            );
        } else {
            qsa_verify_mma_qt8_kernel<32><<<grid, 256, 0, stream>>>(
                q_tokens, Q_heads, KV_heads, page_tokens, n_sel_pages, gqa, splits,
                q, k_pages, v_pages, sel_pages, out
            );
        }
        if (splits > 1) {
            qsa_verify_combine_ex2_kernel<<<(total_slots + 3) >> 2, 128, 0, stream>>>(total_slots, D, splits, out);
        }
    } else {
        qsa_verify_fallback_kernel<<<dim3(q_tokens, Q_heads), 32, 0, stream>>>(
            q_tokens, Q_heads, KV_heads, D, page_tokens, n_sel_pages, q, k_pages, v_pages, sel_pages, out
        );
    }
}
