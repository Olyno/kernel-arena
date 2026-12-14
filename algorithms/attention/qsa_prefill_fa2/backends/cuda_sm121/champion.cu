// SM121 Challenger (`fa2_sq48_fulltile_single`) for attention/qsa_prefill_fa2:
// Keeps single KV loop (0 PTX spills at MIN_CTAS_SM=2), unifies row-0 & row-1 o_acc rescaling into
// one pass, eliminates per-element -INFINITY branches on full_tile softmax->ex2->fp16x2 pack,
// and uses fast hardware __fdividef for final row normalization.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float fa2_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ unsigned fa2_pack_fp16x2(float a, float b) {
    const __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&h2);
}

__device__ __forceinline__ float fa2_ex2_f32(float x) {
#if defined(__CUDA_ARCH__)
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ unsigned fa2_smem_addr(const void* p) {
#if defined(__CUDA_ARCH__)
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
#else
    (void)p;
    return 0u;
#endif
}

__device__ __forceinline__ void fa2_ldmatrix_x4(
    const unsigned short* smem_ptr, unsigned& b0, unsigned& b1, unsigned& b2, unsigned& b3
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned sa = fa2_smem_addr(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                 : "r"(sa));
#else
    (void)smem_ptr;
    b0 = b1 = b2 = b3 = 0u;
#endif
}

__device__ __forceinline__ void fa2_ldmatrix_x4_trans(
    const unsigned short* smem_ptr, unsigned& b0, unsigned& b1, unsigned& b2, unsigned& b3
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned sa = fa2_smem_addr(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                 : "r"(sa));
#else
    (void)smem_ptr;
    b0 = b1 = b2 = b3 = 0u;
#endif
}

__device__ __forceinline__ void fa2_mma_m16n8k16_fp16(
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

__device__ __forceinline__ void fa2_cp16_ca_z(void* dst, const void* src, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(fa2_smem_addr(dst)), "l"(src), "r"(pred ? 16 : 0));
#else
    *reinterpret_cast<uint4*>(dst) =
        pred ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void fa2_kv_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void fa2_kv_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__global__ void __launch_bounds__(256, 4) fa2_cast_kv_fp16_kernel(
    int seq_len, int KV_heads, int D,
    const float* __restrict__ k,
    const float* __restrict__ v,
    __half* __restrict__ k_h,
    __half* __restrict__ v_h
) {
    // 16 threads per token (D=128 -> 8 elems = 16B uint4 store per thread) -> 16 tokens per 256-thread CTA.
    const int tid = static_cast<int>(threadIdx.x);
    const int tk = static_cast<int>(blockIdx.x) * 16 + (tid >> 4);
    const int kvh = static_cast<int>(blockIdx.y);
    if (tk >= seq_len || kvh >= KV_heads) return;

    const int d0 = (tid & 15) << 3;
    const size_t in_base = (static_cast<size_t>(tk) * KV_heads + kvh) * D + d0;
    const size_t out_base = (static_cast<size_t>(kvh) * seq_len + tk) * D;
    const int swz = d0 ^ ((tk & 7) << 3);

    const float4 k4a = __ldg(reinterpret_cast<const float4*>(k + in_base));
    const float4 k4b = __ldg(reinterpret_cast<const float4*>(k + in_base + 4));
    const float4 v4a = __ldg(reinterpret_cast<const float4*>(v + in_base));
    const float4 v4b = __ldg(reinterpret_cast<const float4*>(v + in_base + 4));

    *reinterpret_cast<uint4*>(k_h + out_base + swz) = make_uint4(
        fa2_pack_fp16x2(k4a.x, k4a.y), fa2_pack_fp16x2(k4a.z, k4a.w),
        fa2_pack_fp16x2(k4b.x, k4b.y), fa2_pack_fp16x2(k4b.z, k4b.w));
    *reinterpret_cast<uint4*>(v_h + out_base + swz) = make_uint4(
        fa2_pack_fp16x2(v4a.x, v4a.y), fa2_pack_fp16x2(v4a.z, v4a.w),
        fa2_pack_fp16x2(v4b.x, v4b.y), fa2_pack_fp16x2(v4b.z, v4b.w));
}

template <int HEAD_DIM>
__device__ __forceinline__ int fa2_swz_kv(int row, int col_b16) {
    constexpr int kChunks = (HEAD_DIM >> 3);
    constexpr int kMask = (kChunks >= 8) ? 7 : (kChunks - 1);
    return col_b16 ^ ((row & kMask) << 3);
}

template <int HEAD_DIM, int HEADS_CTA, int MIN_CTAS_SM>
__global__ void __launch_bounds__(256, MIN_CTAS_SM)
fa2_sq48_min2_opt_kernel(
    int seq_len, int Q_heads, int KV_heads,
    const float* __restrict__ q,
    const __half* __restrict__ k_h,
    const __half* __restrict__ v_h,
    float* __restrict__ out
) {
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr int K_SLICES = HEAD_DIM >> 4;
    constexpr int T_TILES = HEAD_DIM >> 3;
    constexpr int VPL4 = HEAD_DIM >> 7;
    constexpr int BC = 32;

    __shared__ alignas(16) unsigned short sQ[HEADS_CTA][16][HEAD_DIM];
    __shared__ alignas(16) unsigned short sK[BC][HEAD_DIM];
    __shared__ alignas(16) unsigned short sV[BC][HEAD_DIM];
    float (*sQScale)[16] = reinterpret_cast<float (*)[16]>(&sK[0][0]);

    const int tid_all = static_cast<int>(threadIdx.x);
    const int lane = tid_all & 31;
    const int warp = tid_all >> 5;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int group = Q_heads / KV_heads;
    const int kvh = static_cast<int>(blockIdx.y);
    const int bx = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
    const int q_row0 = bx * 16;
    const int head_base = static_cast<int>(blockIdx.z) * HEADS_CTA;
    const float base_scale = rsqrtf(static_cast<float>(HEAD_DIM)) * kLog2E;

    const bool valid_w = (warp < HEADS_CTA) && (head_base + warp < group);

    if (valid_w) {
        const int hh = kvh * group + head_base + warp;
        for (int r = 0; r < 16; ++r) {
            const int qr = q_row0 + r;
            const float* qrow = q + (static_cast<size_t>(qr) * Q_heads + hh) * HEAD_DIM;
            float4 qt[VPL4 > 0 ? VPL4 : 1];
            float qm = 0.0f;
            if (HEAD_DIM >= 128) {
                const float4* q4 = reinterpret_cast<const float4*>(qrow);
#pragma unroll
                for (int i = 0; i < (VPL4 > 0 ? VPL4 : 1); ++i) {
                    const float4 qv = (qr < seq_len) ? __ldg(q4 + i * 32 + lane) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    qt[i] = qv;
                    qm = fmaxf(qm, fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w))));
                }
            }
            qm = fa2_warp_max(qm);
            int qe = 0;
            if (qm > 0.0f) frexpf(qm, &qe);
            int qshift = (qm > 0.0f) ? (14 - qe) : 0;
            if (qshift > 120) qshift = 120;
            if (qshift < -120) qshift = -120;
            const float qup = ldexpf(1.0f, qshift);
            if (lane == 0) sQScale[warp][r] = ldexpf(1.0f, -qshift);
            if (HEAD_DIM >= 128) {
#pragma unroll
                for (int i = 0; i < (VPL4 > 0 ? VPL4 : 1); ++i) {
                    const int d0 = (i * 32 + lane) * 4;
                    const unsigned lo = fa2_pack_fp16x2(qt[i].x * qup, qt[i].y * qup);
                    const unsigned hi = fa2_pack_fp16x2(qt[i].z * qup, qt[i].w * qup);
                    const int swz_d = (d0 & ~7) ^ ((r & ((HEAD_DIM >> 3) >= 8 ? 7 : ((HEAD_DIM >> 3) - 1))) << 3);
                    *reinterpret_cast<uint2*>(&sQ[warp][r][swz_d + (d0 & 4)]) = make_uint2(lo, hi);
                }
            }
        }
    }
    __syncthreads();

    const float qdown0 = (warp < HEADS_CTA) ? (base_scale * sQScale[warp][gid]) : base_scale;
    const float qdown1 = (warp < HEADS_CTA) ? (base_scale * sQScale[warp][gid + 8]) : base_scale;

    float o_acc[T_TILES][4];
#pragma unroll
    for (int t = 0; t < T_TILES; ++t) {
        o_acc[t][0] = o_acc[t][1] = o_acc[t][2] = o_acc[t][3] = 0.0f;
    }
    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};

    const int last_qr = (q_row0 + 15 < seq_len - 1) ? (q_row0 + 15) : (seq_len - 1);
    const int max_pos = last_qr;
    const int n_tiles = (max_pos >= 0) ? ((max_pos + BC) / BC) : 0;
    const int total_chunks8 = BC * (HEAD_DIM >> 3);

    const int m_id = lane >> 3;
    const int k_sub = (m_id & 1) << 3;
    const int n_sub = ((m_id >> 1) << 3) + (lane & 7);
    const int r_ld_q = (lane & 7) + ((m_id & 1) << 3);
    const int k_sub_q = (m_id >> 1) << 3;
    const int k_sub0 = ((m_id & 1) << 3) + (lane & 7);
    const int d_off_m = (m_id >> 1) << 3;

    const size_t kv_head_off = static_cast<size_t>(kvh) * seq_len * HEAD_DIM;
    auto load_k_tile = [&](int t_idx) {
        const int t0_l = t_idx * BC;
        for (int idx8 = tid_all; idx8 < total_chunks8; idx8 += 256) {
            const int b = idx8 >> 4;
            const int c8 = (idx8 & 15) << 3;
            const int tk = t0_l + b;
            const bool pred = (tk <= max_pos);
            const size_t off = kv_head_off + static_cast<size_t>(pred ? tk : 0) * HEAD_DIM + c8;
            fa2_cp16_ca_z(&sK[b][c8], k_h + off, pred);
        }
        fa2_kv_commit();
    };
    auto load_v_tile = [&](int t_idx) {
        const int t0_l = t_idx * BC;
        for (int idx8 = tid_all; idx8 < total_chunks8; idx8 += 256) {
            const int b = idx8 >> 4;
            const int c8 = (idx8 & 15) << 3;
            const int tk = t0_l + b;
            const bool pred = (tk <= max_pos);
            const size_t off = kv_head_off + static_cast<size_t>(pred ? tk : 0) * HEAD_DIM + c8;
            fa2_cp16_ca_z(&sV[b][c8], v_h + off, pred);
        }
        fa2_kv_commit();
    };

    if (n_tiles > 0) {
        load_k_tile(0);
        load_v_tile(0);
    }

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int t0 = tile * BC;
        const int tile_len = (t0 + BC <= max_pos + 1) ? BC : (max_pos + 1 - t0);

        fa2_kv_wait<1>();
        __syncthreads();

        float s_acc[4][4] = {};
        if (valid_w) {
#pragma unroll
            for (int ks = 0; ks < K_SLICES; ++ks) {
                unsigned q0, q1, q2, q3;
                fa2_ldmatrix_x4(&sQ[warp][r_ld_q][fa2_swz_kv<HEAD_DIM>(r_ld_q, ks * 16 + k_sub_q)], q0, q1, q2, q3);
                const int k_base = ks * 16 + k_sub;
#pragma unroll
                for (int nt2 = 0; nt2 < 2; ++nt2) {
                    const int b_row = nt2 * 16 + n_sub;
                    unsigned b0, b1, b2, b3;
                    fa2_ldmatrix_x4(&sK[b_row][fa2_swz_kv<HEAD_DIM>(b_row, k_base)], b0, b1, b2, b3);
                    fa2_mma_m16n8k16_fp16(s_acc[nt2 * 2][0], s_acc[nt2 * 2][1], s_acc[nt2 * 2][2],
                                          s_acc[nt2 * 2][3], q0, q1, q2, q3, b0, b1);
                    fa2_mma_m16n8k16_fp16(s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1],
                                          s_acc[nt2 * 2 + 1][2], s_acc[nt2 * 2 + 1][3], q0, q1, q2, q3,
                                          b2, b3);
                }
            }
        }

        // Overlap sK[tile + 1] prefetch with softmax/PV after sV[tile] arrives and warps finish reading sK[tile].
        fa2_kv_wait<0>();
        __syncthreads();
        if (tile + 1 < n_tiles) {
            load_k_tile(tile + 1);
        }

        if (valid_w) {
            const bool full_tile = (q_row0 + 15 < seq_len) && (tile_len == BC) && (t0 + BC - 1 <= q_row0);
            unsigned pa[2][4];
            if (full_tile) {
                float rmax0 = -1e30f, rmax1 = -1e30f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    s_acc[nt][0] *= qdown0; s_acc[nt][1] *= qdown0;
                    s_acc[nt][2] *= qdown1; s_acc[nt][3] *= qdown1;
                    rmax0 = fmaxf(rmax0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                    rmax1 = fmaxf(rmax1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                }
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));

                const float m_new0 = fmaxf(m_row[0], rmax0);
                const float m_new1 = fmaxf(m_row[1], rmax1);
                const float alpha0 = (l_row[0] > 0.0f) ? fa2_ex2_f32(m_row[0] - m_new0) : 0.0f;
                const float alpha1 = (l_row[1] > 0.0f) ? fa2_ex2_f32(m_row[1] - m_new1) : 0.0f;

#pragma unroll
                for (int t = 0; t < T_TILES; ++t) {
                    o_acc[t][0] *= alpha0; o_acc[t][1] *= alpha0;
                    o_acc[t][2] *= alpha1; o_acc[t][3] *= alpha1;
                }

                float rsum0 = 0.0f, rsum1 = 0.0f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const float p0 = fa2_ex2_f32(s_acc[nt][0] - m_new0);
                    const float p1 = fa2_ex2_f32(s_acc[nt][1] - m_new0);
                    const float p2 = fa2_ex2_f32(s_acc[nt][2] - m_new1);
                    const float p3 = fa2_ex2_f32(s_acc[nt][3] - m_new1);
                    rsum0 += p0 + p1;
                    rsum1 += p2 + p3;
                    pa[nt >> 1][(nt & 1) << 1] = fa2_pack_fp16x2(p0, p1);
                    pa[nt >> 1][((nt & 1) << 1) | 1] = fa2_pack_fp16x2(p2, p3);
                }
                rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
                rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
                rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
                rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
                l_row[0] = l_row[0] * alpha0 + rsum0;
                l_row[1] = l_row[1] * alpha1 + rsum1;
                m_row[0] = m_new0;
                m_row[1] = m_new1;
            } else {
                const int qr0 = q_row0 + gid;
                const int qr1 = qr0 + 8;
                float rmax0 = -INFINITY, rmax1 = -INFINITY;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int k0 = nt * 8 + tid * 2;
                    const int col0 = t0 + k0;
                    s_acc[nt][0] = (qr0 < seq_len && k0 < tile_len && col0 <= qr0) ? (s_acc[nt][0] * qdown0) : -INFINITY;
                    s_acc[nt][1] = (qr0 < seq_len && k0 + 1 < tile_len && col0 + 1 <= qr0) ? (s_acc[nt][1] * qdown0) : -INFINITY;
                    s_acc[nt][2] = (qr1 < seq_len && k0 < tile_len && col0 <= qr1) ? (s_acc[nt][2] * qdown1) : -INFINITY;
                    s_acc[nt][3] = (qr1 < seq_len && k0 + 1 < tile_len && col0 + 1 <= qr1) ? (s_acc[nt][3] * qdown1) : -INFINITY;
                    rmax0 = fmaxf(rmax0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
                    rmax1 = fmaxf(rmax1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
                }
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
                rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
                rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));

                const bool hv0 = (rmax0 > -INFINITY), hv1 = (rmax1 > -INFINITY);
                const float m_new0 = hv0 ? fmaxf(m_row[0], rmax0) : m_row[0];
                const float m_new1 = hv1 ? fmaxf(m_row[1], rmax1) : m_row[1];
                const float alpha0 = (hv0 && m_row[0] > -INFINITY) ? fa2_ex2_f32(m_row[0] - m_new0) : (hv0 ? 0.0f : 1.0f);
                const float alpha1 = (hv1 && m_row[1] > -INFINITY) ? fa2_ex2_f32(m_row[1] - m_new1) : (hv1 ? 0.0f : 1.0f);

#pragma unroll
                for (int t = 0; t < T_TILES; ++t) {
                    o_acc[t][0] *= alpha0; o_acc[t][1] *= alpha0;
                    o_acc[t][2] *= alpha1; o_acc[t][3] *= alpha1;
                }

                float rsum0 = 0.0f, rsum1 = 0.0f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const float pv0 = (hv0 && s_acc[nt][0] > -INFINITY) ? fa2_ex2_f32(s_acc[nt][0] - m_new0) : 0.0f;
                    const float pv1 = (hv0 && s_acc[nt][1] > -INFINITY) ? fa2_ex2_f32(s_acc[nt][1] - m_new0) : 0.0f;
                    const float pv2 = (hv1 && s_acc[nt][2] > -INFINITY) ? fa2_ex2_f32(s_acc[nt][2] - m_new1) : 0.0f;
                    const float pv3 = (hv1 && s_acc[nt][3] > -INFINITY) ? fa2_ex2_f32(s_acc[nt][3] - m_new1) : 0.0f;
                    rsum0 += pv0 + pv1;
                    rsum1 += pv2 + pv3;
                    pa[nt >> 1][(nt & 1) << 1] = fa2_pack_fp16x2(pv0, pv1);
                    pa[nt >> 1][((nt & 1) << 1) | 1] = fa2_pack_fp16x2(pv2, pv3);
                }
                rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
                rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
                rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
                rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
                if (hv0) { l_row[0] = l_row[0] * alpha0 + rsum0; m_row[0] = m_new0; }
                if (hv1) { l_row[1] = l_row[1] * alpha1 + rsum1; m_row[1] = m_new1; }
            }

#pragma unroll
            for (int t = 0; t < T_TILES; t += 2) {
                const int d_sub = t * 8 + d_off_m;
                {
                    const int vr = k_sub0;
                    unsigned b0, b1, b2, b3;
                    fa2_ldmatrix_x4_trans(&sV[vr][fa2_swz_kv<HEAD_DIM>(vr, d_sub)], b0, b1, b2, b3);
                    fa2_mma_m16n8k16_fp16(o_acc[t][0], o_acc[t][1], o_acc[t][2], o_acc[t][3],
                                          pa[0][0], pa[0][1], pa[0][2], pa[0][3], b0, b1);
                    fa2_mma_m16n8k16_fp16(o_acc[t + 1][0], o_acc[t + 1][1], o_acc[t + 1][2],
                                          o_acc[t + 1][3], pa[0][0], pa[0][1], pa[0][2], pa[0][3],
                                          b2, b3);
                }
                {
                    const int vr = 16 + k_sub0;
                    unsigned b0, b1, b2, b3;
                    fa2_ldmatrix_x4_trans(&sV[vr][fa2_swz_kv<HEAD_DIM>(vr, d_sub)], b0, b1, b2, b3);
                    fa2_mma_m16n8k16_fp16(o_acc[t][0], o_acc[t][1], o_acc[t][2], o_acc[t][3],
                                          pa[1][0], pa[1][1], pa[1][2], pa[1][3], b0, b1);
                    fa2_mma_m16n8k16_fp16(o_acc[t + 1][0], o_acc[t + 1][1], o_acc[t + 1][2],
                                          o_acc[t + 1][3], pa[1][0], pa[1][1], pa[1][2], pa[1][3],
                                          b2, b3);
                }
            }
        }
        __syncthreads();
        if (tile + 1 < n_tiles) {
            load_v_tile(tile + 1);
        }
    }

    float* smem_out_base = reinterpret_cast<float*>(&sQ[0][0][0]);
    const float inv0 = (l_row[0] > 0.0f) ? __fdividef(1.0f, l_row[0]) : 0.0f;
    const float inv1 = (l_row[1] > 0.0f) ? __fdividef(1.0f, l_row[1]) : 0.0f;
    for (int batch = 0; batch < 2; ++batch) {
        const int h_lo = batch * 4;
        if (valid_w && warp >= h_lo && warp < h_lo + 4) {
            float* dst = smem_out_base + (warp - h_lo) * (16 * HEAD_DIM);
#pragma unroll
            for (int t = 0; t < T_TILES; ++t) {
                const int d0 = t * 8 + tid * 2;
                dst[gid * HEAD_DIM + d0] = o_acc[t][0] * inv0;
                dst[gid * HEAD_DIM + d0 + 1] = o_acc[t][1] * inv0;
                dst[(gid + 8) * HEAD_DIM + d0] = o_acc[t][2] * inv1;
                dst[(gid + 8) * HEAD_DIM + d0 + 1] = o_acc[t][3] * inv1;
            }
        }
        __syncthreads();
        for (int idx = warp; idx < 64; idx += 8) {
            const int lw = idx >> 4;
            const int r = idx & 15;
            const int hh_rel = h_lo + lw;
            if (hh_rel < HEADS_CTA && (head_base + hh_rel) < group) {
                const int qr = q_row0 + r;
                if (qr < seq_len) {
                    const int hh = kvh * group + head_base + hh_rel;
                    float* orow = out + (static_cast<size_t>(qr) * Q_heads + hh) * HEAD_DIM;
                    const float* srow = smem_out_base + lw * (16 * HEAD_DIM) + r * HEAD_DIM;
                    for (int d0 = lane * 4; d0 < HEAD_DIM; d0 += 128) {
                        *reinterpret_cast<float4*>(orow + d0) = *reinterpret_cast<const float4*>(srow + d0);
                    }
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ unsigned short fa2_f32_to_fp16_bits(float x) {
    const __half h = __float2half_rn(x);
    return *reinterpret_cast<const unsigned short*>(&h);
}

__device__ __forceinline__ void fa2_cp_async16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::
                     "r"(fa2_smem_addr(smem_dst)), "l"(gmem_src));
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void fa2_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void fa2_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

template <int HEAD_DIM, int HEADS_CTA, int MIN_CTAS_SM>
__global__ void __launch_bounds__(256, MIN_CTAS_SM)
fa2_cpasync_pipe_small_kernel(
    int seq_len, int Q_heads, int KV_heads,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out
) {
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr int K_SLICES = HEAD_DIM >> 4;
    constexpr int T_TILES = HEAD_DIM >> 3;
    constexpr int VPL = HEAD_DIM >> 5;
    constexpr int BC = 32;

    __shared__ alignas(16) unsigned short sK[BC][HEAD_DIM];
    __shared__ alignas(16) unsigned short sV[BC][HEAD_DIM];
    __shared__ alignas(16) float rawK[BC][HEAD_DIM];
    __shared__ alignas(16) float rawV[BC][HEAD_DIM];
    float (*sQScale)[16] = reinterpret_cast<float (*)[16]>(&rawK[0][0]);

    const int tid_all = static_cast<int>(threadIdx.x);
    const int lane = tid_all & 31;
    const int warp = tid_all >> 5;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int group = Q_heads / KV_heads;
    const int kvh = static_cast<int>(blockIdx.y);
    const int bx = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
    const int q_row0 = bx * 16;
    const int head_base = static_cast<int>(blockIdx.z) * HEADS_CTA;
    const float base_scale = rsqrtf(static_cast<float>(HEAD_DIM)) * kLog2E;

    const bool valid_w = (warp < HEADS_CTA) && (head_base + warp < group);
    unsigned q_reg[K_SLICES][4];
#pragma unroll
    for (int ks = 0; ks < K_SLICES; ++ks) q_reg[ks][0] = q_reg[ks][1] = q_reg[ks][2] = q_reg[ks][3] = 0u;

    for (int qpair = 0; qpair < ((HEADS_CTA + 1) >> 1); ++qpair) {
        const int pp0 = qpair * 2, pp1 = pp0 + 1;
        const bool v0 = (head_base + pp0) < group && (pp0 < HEADS_CTA);
        const bool v1 = (head_base + pp1) < group && (pp1 < HEADS_CTA);
        for (int r = warp; r < 16; r += 8) {
            const int qr = q_row0 + r;
            auto stage_head = [&](int pp, bool vld, unsigned short (&dst)[BC][HEAD_DIM]) {
                const int hh = kvh * group + head_base + pp;
                const float* qrow = q + (static_cast<size_t>(qr) * Q_heads + hh) * HEAD_DIM;
                float qt[VPL], qm = 0.0f;
#pragma unroll
                for (int i = 0; i < VPL; ++i) {
                    const float qv = (vld && qr < seq_len) ? __ldg(&qrow[lane + i * 32]) : 0.0f;
                    qt[i] = qv; qm = fmaxf(qm, fabsf(qv));
                }
                qm = fa2_warp_max(qm);
                int qe = 0; if (qm > 0.0f) frexpf(qm, &qe);
                int qshift = (qm > 0.0f) ? (14 - qe) : 0;
                if (qshift > 120) qshift = 120; if (qshift < -120) qshift = -120;
                const float qup = ldexpf(1.0f, qshift);
                if (lane == 0 && pp < HEADS_CTA) sQScale[pp][r] = ldexpf(1.0f, -qshift);
#pragma unroll
                for (int i = 0; i < VPL; ++i) {
                    const int dim = lane + i * 32;
                    dst[r][fa2_swz_kv<HEAD_DIM>(r, dim)] = fa2_f32_to_fp16_bits(qt[i] * qup);
                }
            };
            stage_head(pp0, v0, sK);
            stage_head(pp1, v1, sV);
        }
        __syncthreads();
        const int m_id = lane >> 3, r_ld = (lane & 7) + ((m_id & 1) << 3), k_sub = (m_id >> 1) << 3;
        if (valid_w && (warp == pp0 || warp == pp1)) {
            const unsigned short (&src)[BC][HEAD_DIM] = (warp == pp0) ? sK : sV;
#pragma unroll
            for (int ks = 0; ks < K_SLICES; ++ks) {
                fa2_ldmatrix_x4(&src[r_ld][fa2_swz_kv<HEAD_DIM>(r_ld, ks * 16 + k_sub)],
                                q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3]);
            }
        }
        __syncthreads();
    }

    const float qdown0 = (warp < HEADS_CTA) ? (base_scale * sQScale[warp][gid]) : base_scale;
    const float qdown1 = (warp < HEADS_CTA) ? (base_scale * sQScale[warp][gid + 8]) : base_scale;
    __syncthreads();

    float o_acc[T_TILES][4];
#pragma unroll
    for (int t = 0; t < T_TILES; ++t) o_acc[t][0] = o_acc[t][1] = o_acc[t][2] = o_acc[t][3] = 0.0f;
    float m_row[2] = {-INFINITY, -INFINITY}, l_row[2] = {0.0f, 0.0f};

    const int last_qr = (q_row0 + 15 < seq_len - 1) ? (q_row0 + 15) : (seq_len - 1);
    const int max_pos = last_qr, n_tiles = (max_pos >= 0) ? ((max_pos + BC) / BC) : 0;
    const int total_kv_vec4 = BC * (HEAD_DIM >> 2), total_kv_elems = BC * HEAD_DIM;
    const bool kv_vec_ok = (HEAD_DIM & 3) == 0;
    auto stage_kv = [&](int tile_idx) {
        const int t0 = tile_idx * BC;
        if (kv_vec_ok) {
            for (int idx4 = tid_all; idx4 < total_kv_vec4; idx4 += 256) {
                const int b = idx4 / (HEAD_DIM >> 2), d4 = (idx4 % (HEAD_DIM >> 2)) << 2, tk = t0 + b;
                if (tk <= max_pos) {
                    const size_t base = (static_cast<size_t>(tk) * KV_heads + kvh) * HEAD_DIM + d4;
                    fa2_cp_async16(&rawK[b][d4], k + base); fa2_cp_async16(&rawV[b][d4], v + base);
                } else {
                    *reinterpret_cast<float4*>(&rawK[b][d4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    *reinterpret_cast<float4*>(&rawV[b][d4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            fa2_cp_commit();
        } else {
            for (int idx = tid_all; idx < total_kv_elems; idx += 256) {
                const int b = idx / HEAD_DIM, d = idx % HEAD_DIM, tk = t0 + b;
                if (tk <= max_pos) {
                    const size_t off = (static_cast<size_t>(tk) * KV_heads + kvh) * HEAD_DIM + d;
                    rawK[b][d] = k[off]; rawV[b][d] = v[off];
                } else { rawK[b][d] = 0.0f; rawV[b][d] = 0.0f; }
            }
        }
    };
    if (n_tiles > 0) stage_kv(0);

    const int m_id = lane >> 3, k_sub = (m_id & 1) << 3, n_sub = ((m_id >> 1) << 3) + (lane & 7);
    const int k_sub0 = ((m_id & 1) << 3) + (lane & 7), d_off_m = (m_id >> 1) << 3;

    for (int tile = 0; tile < n_tiles; ++tile) {
        if (kv_vec_ok) fa2_cp_wait<0>();
        __syncthreads();
        const int t0 = tile * BC, tile_len = (t0 + BC <= max_pos + 1) ? BC : (max_pos + 1 - t0);
        for (int idx2 = tid_all; idx2 < total_kv_elems / 2; idx2 += 256) {
            const int b = (idx2 * 2) / HEAD_DIM, d0 = (idx2 * 2) % HEAD_DIM;
            const int swz0 = fa2_swz_kv<HEAD_DIM>(b, d0), swz1 = fa2_swz_kv<HEAD_DIM>(b, d0 + 1);
            sK[b][swz0] = fa2_f32_to_fp16_bits(rawK[b][d0]); sK[b][swz1] = fa2_f32_to_fp16_bits(rawK[b][d0 + 1]);
            sV[b][swz0] = fa2_f32_to_fp16_bits(rawV[b][d0]); sV[b][swz1] = fa2_f32_to_fp16_bits(rawV[b][d0 + 1]);
        }
        __syncthreads();
        if (tile + 1 < n_tiles) stage_kv(tile + 1);

        if (valid_w) {
            float s_acc[4][4] = {};
#pragma unroll
            for (int ks = 0; ks < K_SLICES; ++ks) {
                const int k_base = ks * 16 + k_sub;
#pragma unroll
                for (int nt2 = 0; nt2 < 2; ++nt2) {
                    const int b_row = nt2 * 16 + n_sub; unsigned b0, b1, b2, b3;
                    fa2_ldmatrix_x4(&sK[b_row][fa2_swz_kv<HEAD_DIM>(b_row, k_base)], b0, b1, b2, b3);
                    fa2_mma_m16n8k16_fp16(s_acc[nt2 * 2][0], s_acc[nt2 * 2][1], s_acc[nt2 * 2][2], s_acc[nt2 * 2][3], q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b1);
                    fa2_mma_m16n8k16_fp16(s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1], s_acc[nt2 * 2 + 1][2], s_acc[nt2 * 2 + 1][3], q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b2, b3);
                }
            }
            unsigned pa[2][4];
#pragma unroll
            for (int r_idx = 0; r_idx < 2; ++r_idx) {
                const int qr = q_row0 + gid + r_idx * 8, s_lo = r_idx * 2;
                const float row_sc = (r_idx == 0) ? qdown0 : qdown1;
                float rmax = -INFINITY;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int k0 = nt * 8 + tid * 2, col0 = t0 + k0;
                    s_acc[nt][s_lo] = (qr < seq_len && k0 < tile_len && col0 <= qr) ? (s_acc[nt][s_lo] * row_sc) : -INFINITY;
                    s_acc[nt][s_lo + 1] = (qr < seq_len && k0 + 1 < tile_len && col0 + 1 <= qr) ? (s_acc[nt][s_lo + 1] * row_sc) : -INFINITY;
                    rmax = fmaxf(rmax, fmaxf(s_acc[nt][s_lo], s_acc[nt][s_lo + 1]));
                }
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2)); rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
                const bool has_valid = (rmax > -INFINITY);
                const float m_new = has_valid ? fmaxf(m_row[r_idx], rmax) : m_row[r_idx];
                const float alpha = (has_valid && m_row[r_idx] > -INFINITY) ? fa2_ex2_f32(m_row[r_idx] - m_new) : (has_valid ? 0.0f : 1.0f);
#pragma unroll
                for (int t = 0; t < T_TILES; ++t) { if (r_idx == 0) { o_acc[t][0] *= alpha; o_acc[t][1] *= alpha; } else { o_acc[t][2] *= alpha; o_acc[t][3] *= alpha; } }
                float rsum = 0.0f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const float pv0 = (has_valid && s_acc[nt][s_lo] > -INFINITY) ? fa2_ex2_f32(s_acc[nt][s_lo] - m_new) : 0.0f;
                    const float pv1 = (has_valid && s_acc[nt][s_lo + 1] > -INFINITY) ? fa2_ex2_f32(s_acc[nt][s_lo + 1] - m_new) : 0.0f;
                    rsum += pv0 + pv1;
                    const unsigned pk = fa2_pack_fp16x2(pv0, pv1);
                    if (r_idx == 0) pa[nt >> 1][(nt & 1) << 1] = pk; else pa[nt >> 1][((nt & 1) << 1) | 1] = pk;
                }
                rsum += __shfl_xor_sync(0xffffffffu, rsum, 2); rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
                if (has_valid) { l_row[r_idx] = l_row[r_idx] * alpha + rsum; m_row[r_idx] = m_new; }
            }
#pragma unroll
            for (int t = 0; t < T_TILES; t += 2) {
                const int d_sub = t * 8 + d_off_m;
                for (int vt = 0; vt < 2; ++vt) {
                    const int vr = vt * 16 + k_sub0; unsigned b0, b1, b2, b3;
                    fa2_ldmatrix_x4_trans(&sV[vr][fa2_swz_kv<HEAD_DIM>(vr, d_sub)], b0, b1, b2, b3);
                    fa2_mma_m16n8k16_fp16(o_acc[t][0], o_acc[t][1], o_acc[t][2], o_acc[t][3], pa[vt][0], pa[vt][1], pa[vt][2], pa[vt][3], b0, b1);
                    fa2_mma_m16n8k16_fp16(o_acc[t + 1][0], o_acc[t + 1][1], o_acc[t + 1][2], o_acc[t + 1][3], pa[vt][0], pa[vt][1], pa[vt][2], pa[vt][3], b2, b3);
                }
            }
        }
        __syncthreads();
    }

    float* smem_out0 = reinterpret_cast<float*>(&rawK[0][0]);
    float* smem_out1 = reinterpret_cast<float*>(&rawV[0][0]);
    const float inv0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
    const float inv1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;
    const bool out_vec_ok = (HEAD_DIM & 3) == 0;
    auto flush_head = [&](int pp, bool vld, const float* src) {
        if (!vld) return;
        const int hh = kvh * group + head_base + pp;
        for (int r = warp; r < 16; r += 8) {
            const int qr = q_row0 + r;
            if (qr < seq_len) {
                float* orow = out + (static_cast<size_t>(qr) * Q_heads + hh) * HEAD_DIM;
                if (out_vec_ok) {
                    for (int d0 = lane * 4; d0 < HEAD_DIM; d0 += 128)
                        *reinterpret_cast<float4*>(orow + d0) = *reinterpret_cast<const float4*>(src + r * HEAD_DIM + d0);
                } else {
                    for (int i = 0; i < VPL; ++i) { const int dim = lane + i * 32; orow[dim] = src[r * HEAD_DIM + dim]; }
                }
            }
        }
    };
    for (int qpair = 0; qpair < ((HEADS_CTA + 1) >> 1); ++qpair) {
        const int pp0 = qpair * 2, pp1 = pp0 + 1;
        const bool v0 = (head_base + pp0) < group && (pp0 < HEADS_CTA);
        const bool v1 = (head_base + pp1) < group && (pp1 < HEADS_CTA);
        if (valid_w && (warp == pp0 || warp == pp1)) {
            float* dst = (warp == pp0) ? smem_out0 : smem_out1;
#pragma unroll
            for (int t = 0; t < T_TILES; ++t) {
                const int d0 = t * 8 + tid * 2;
                dst[gid * HEAD_DIM + d0] = o_acc[t][0] * inv0; dst[gid * HEAD_DIM + d0 + 1] = o_acc[t][1] * inv0;
                dst[(gid + 8) * HEAD_DIM + d0] = o_acc[t][2] * inv1; dst[(gid + 8) * HEAD_DIM + d0 + 1] = o_acc[t][3] * inv1;
            }
        }
        __syncthreads();
        flush_head(pp0, v0, smem_out0);
        flush_head(pp1, v1, smem_out1);
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2)
fa2_generic_kernel(
    int seq_len, int Q_heads, int KV_heads, int D,
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v, float* __restrict__ out
) {
    const int tq = static_cast<int>(blockIdx.x), qh = static_cast<int>(blockIdx.y), lane = static_cast<int>(threadIdx.x & 31u);
    if (tq >= seq_len || qh >= Q_heads) return;
    const int kvh = qh / (Q_heads / KV_heads), vpl = (D + 31) >> 5;
    const float scale = rsqrtf(static_cast<float>(D));
    const float* qp = q + (static_cast<size_t>(tq) * Q_heads + qh) * D;
    float qv[8] = {}, acc[8] = {}, m = -1e30f, l = 0.0f;
    for (int i = 0; i < vpl && i < 8; ++i) { const int d = lane + i * 32; if (d < D) qv[i] = qp[d]; }
    for (int tk = 0; tk <= tq; ++tk) {
        const size_t kv_off = (static_cast<size_t>(tk) * KV_heads + kvh) * D; float dot = 0.0f;
        for (int i = 0; i < vpl && i < 8; ++i) { const int d = lane + i * 32; if (d < D) dot += qv[i] * k[kv_off + d]; }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float sc = dot * scale, m_new = fmaxf(m, sc), alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f, p = expf(sc - m_new);
        l = l * alpha + p; m = m_new;
        for (int i = 0; i < vpl && i < 8; ++i) { const int d = lane + i * 32; if (d < D) acc[i] = acc[i] * alpha + p * v[kv_off + d]; }
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* op = out + (static_cast<size_t>(tq) * Q_heads + qh) * D;
    for (int i = 0; i < vpl && i < 8; ++i) { const int d = lane + i * 32; if (d < D) op[d] = acc[i] * inv_l; }
}

static __half* g_fa2_kh = nullptr;
static __half* g_fa2_vh = nullptr;
static size_t g_fa2_kv_cap = 0;

static bool fa2_ensure_kv_half(size_t elems) {
    if (elems <= g_fa2_kv_cap && g_fa2_kh != nullptr && g_fa2_vh != nullptr) return true;
    if (g_fa2_kh) cudaFree(g_fa2_kh);
    if (g_fa2_vh) cudaFree(g_fa2_vh);
    g_fa2_kh = nullptr;
    g_fa2_vh = nullptr;
    g_fa2_kv_cap = 0;
    if (cudaMalloc(reinterpret_cast<void**>(&g_fa2_kh), elems * sizeof(__half)) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (cudaMalloc(reinterpret_cast<void**>(&g_fa2_vh), elems * sizeof(__half)) != cudaSuccess) {
        cudaFree(g_fa2_kh);
        g_fa2_kh = nullptr;
        (void)cudaGetLastError();
        return false;
    }
    g_fa2_kv_cap = elems;
    return true;
}

}  // namespace

extern "C" void qsa_prefill_fa2_cuda_launch(
    int seq_len, int Q_heads, int KV_heads, int D,
    const float* q, const float* k, const float* v, float* out, cudaStream_t stream
) {
    if (seq_len <= 0 || Q_heads <= 0 || KV_heads <= 0 || D <= 0) return;

    const int group = Q_heads / KV_heads;
    const bool aligned16 = ((((uintptr_t)q | (uintptr_t)k | (uintptr_t)v | (uintptr_t)out) & 15u) == 0u);
    if (aligned16 && D == 32) {
        dim3 grid(static_cast<unsigned>((seq_len + 15) / 16), static_cast<unsigned>(KV_heads),
                  static_cast<unsigned>((group + 7) / 8));
        fa2_cpasync_pipe_small_kernel<32, 8, 2><<<grid, 256, 0, stream>>>(seq_len, Q_heads, KV_heads, q, k, v, out);
        return;
    }
    if (aligned16 && D == 64) {
        dim3 grid(static_cast<unsigned>((seq_len + 15) / 16), static_cast<unsigned>(KV_heads),
                  static_cast<unsigned>((group + 7) / 8));
        fa2_cpasync_pipe_small_kernel<64, 8, 2><<<grid, 256, 0, stream>>>(seq_len, Q_heads, KV_heads, q, k, v, out);
        return;
    }
    if (aligned16 && D == 128 && fa2_ensure_kv_half(static_cast<size_t>(seq_len) * KV_heads * D)) {
        dim3 cast_grid(static_cast<unsigned>((seq_len + 15) / 16), static_cast<unsigned>(KV_heads));
        fa2_cast_kv_fp16_kernel<<<cast_grid, 256, 0, stream>>>(
            seq_len, KV_heads, D, k, v, g_fa2_kh, g_fa2_vh);
        dim3 grid(static_cast<unsigned>((seq_len + 15) / 16), static_cast<unsigned>(KV_heads),
                  static_cast<unsigned>((group + 7) / 8));
        fa2_sq48_min2_opt_kernel<128, 8, 2><<<grid, 256, 0, stream>>>(
            seq_len, Q_heads, KV_heads, q, g_fa2_kh, g_fa2_vh, out);
        return;
    }

    dim3 grid(seq_len, Q_heads);
    fa2_generic_kernel<<<grid, 32, 0, stream>>>(seq_len, Q_heads, KV_heads, D, q, k, v, out);
}
