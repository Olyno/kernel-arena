// SM121 Causal GQA FlashAttention-2 Challenger (`fa2_sq48_min2`):
// Frees 32 registers per thread by keeping normalized FP16 Q[8][16][HEAD_DIM] in 32 KiB SMEM
// alongside FP16 sK[32][HEAD_DIM] (8 KiB) + sV[32][HEAD_DIM] (8 KiB) = 48 KiB total.
// Hits __launch_bounds__(256, 2) with 0 PTX spills (2 CTAs/SM = 2x warp occupancy), eliminates
// rawK/rawV FP32 SMEM staging + 2 barriers per tile, and flushes output in 2 batches instead of 4.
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

__device__ __forceinline__ float fa2_hf_sat(float x) {
    if (!(x == x)) return x;
    if (x > 65504.0f) return 65504.0f;
    if (x < -65504.0f) return -65504.0f;
    return x;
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

template <int HEAD_DIM>
__device__ __forceinline__ int fa2_swz_kv(int row, int col_b16) {
    constexpr int kChunks = (HEAD_DIM >> 3);
    constexpr int kMask = (kChunks >= 8) ? 7 : (kChunks - 1);
    return col_b16 ^ ((row & kMask) << 3);
}

template <int HEAD_DIM, int HEADS_CTA, int MIN_CTAS_SM>
__global__ void __launch_bounds__(256, MIN_CTAS_SM)
fa2_sq48_min2_kernel(
    int seq_len, int Q_heads, int KV_heads,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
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
    __shared__ float sQScale[HEADS_CTA][16];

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

    // Stage all 8 Q-heads directly into swizzled sQ (1 warp per head, 16 rows per warp)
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
                    // Pack pairwise in 8-half blocks aligned cleanly: store 2 pairs = 4 halfs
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

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int t0 = tile * BC;
        const int tile_len = (t0 + BC <= max_pos + 1) ? BC : (max_pos + 1 - t0);

        for (int idx8 = tid_all; idx8 < total_chunks8; idx8 += 256) {
            const int b = idx8 / (HEAD_DIM >> 3);
            const int d0 = (idx8 % (HEAD_DIM >> 3)) << 3;
            const int tk = t0 + b;
            const int swz_d = fa2_swz_kv<HEAD_DIM>(b, d0);
            if (tk <= max_pos) {
                const size_t base = (static_cast<size_t>(tk) * KV_heads + kvh) * HEAD_DIM + d0;
                const float4 k0 = __ldg(reinterpret_cast<const float4*>(k + base + 0));
                const float4 k1 = __ldg(reinterpret_cast<const float4*>(k + base + 4));
                const float4 v0 = __ldg(reinterpret_cast<const float4*>(v + base + 0));
                const float4 v1 = __ldg(reinterpret_cast<const float4*>(v + base + 4));
                *reinterpret_cast<uint4*>(&sK[b][swz_d]) = make_uint4(
                    fa2_pack_fp16x2(k0.x, k0.y), fa2_pack_fp16x2(k0.z, k0.w),
                    fa2_pack_fp16x2(k1.x, k1.y), fa2_pack_fp16x2(k1.z, k1.w));
                *reinterpret_cast<uint4*>(&sV[b][swz_d]) = make_uint4(
                    fa2_pack_fp16x2(v0.x, v0.y), fa2_pack_fp16x2(v0.z, v0.w),
                    fa2_pack_fp16x2(v1.x, v1.y), fa2_pack_fp16x2(v1.z, v1.w));
            } else {
                *reinterpret_cast<uint4*>(&sK[b][swz_d]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sV[b][swz_d]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (valid_w) {
            float s_acc[4][4] = {};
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

            const bool full_tile = (q_row0 + 15 < seq_len) && (tile_len == BC) && (t0 + BC - 1 <= q_row0);
            unsigned pa[2][4];
#pragma unroll
            for (int r_idx = 0; r_idx < 2; ++r_idx) {
                const int qr = q_row0 + gid + r_idx * 8;
                const float row_sc = (r_idx == 0) ? qdown0 : qdown1;
                const int s_lo = r_idx * 2;
                float rmax = -INFINITY;
                if (full_tile) {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        s_acc[nt][s_lo] *= row_sc;
                        s_acc[nt][s_lo + 1] *= row_sc;
                        rmax = fmaxf(rmax, fmaxf(s_acc[nt][s_lo], s_acc[nt][s_lo + 1]));
                    }
                } else {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int k0 = nt * 8 + tid * 2;
                        const int col0 = t0 + k0;
                        s_acc[nt][s_lo] = (qr < seq_len && k0 < tile_len && col0 <= qr)
                                              ? (s_acc[nt][s_lo] * row_sc)
                                              : -INFINITY;
                        s_acc[nt][s_lo + 1] = (qr < seq_len && k0 + 1 < tile_len && col0 + 1 <= qr)
                                                  ? (s_acc[nt][s_lo + 1] * row_sc)
                                                  : -INFINITY;
                        rmax = fmaxf(rmax, fmaxf(s_acc[nt][s_lo], s_acc[nt][s_lo + 1]));
                    }
                }
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
                const bool has_valid = (rmax > -INFINITY);
                const float m_new = has_valid ? fmaxf(m_row[r_idx], rmax) : m_row[r_idx];
                const float alpha = (has_valid && m_row[r_idx] > -INFINITY)
                                        ? fa2_ex2_f32(m_row[r_idx] - m_new)
                                        : (has_valid ? 0.0f : 1.0f);
#pragma unroll
                for (int t = 0; t < T_TILES; ++t) {
                    if (r_idx == 0) {
                        o_acc[t][0] *= alpha;
                        o_acc[t][1] *= alpha;
                    } else {
                        o_acc[t][2] *= alpha;
                        o_acc[t][3] *= alpha;
                    }
                }
                float rsum = 0.0f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const float pv0 = (has_valid && s_acc[nt][s_lo] > -INFINITY)
                                          ? fa2_ex2_f32(s_acc[nt][s_lo] - m_new)
                                          : 0.0f;
                    const float pv1 = (has_valid && s_acc[nt][s_lo + 1] > -INFINITY)
                                          ? fa2_ex2_f32(s_acc[nt][s_lo + 1] - m_new)
                                          : 0.0f;
                    rsum += pv0 + pv1;
                    const unsigned pk = fa2_pack_fp16x2(pv0, pv1);
                    if (r_idx == 0) {
                        pa[nt >> 1][(nt & 1) << 1] = pk;
                    } else {
                        pa[nt >> 1][((nt & 1) << 1) | 1] = pk;
                    }
                }
                rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
                rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
                if (has_valid) {
                    l_row[r_idx] = l_row[r_idx] * alpha + rsum;
                    m_row[r_idx] = m_new;
                }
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
    }

    // 48 KiB SMEM holds up to 6 heads of 16x128 FP32 -> flush in 2 batches of 4 heads instead of 4 batches of 2
    float* smem_out_base = reinterpret_cast<float*>(&sQ[0][0][0]);
    const float inv0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
    const float inv1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;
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
        // 8 warps write 4 heads (16 rows each -> 64 rows, 8 rows per warp = 1 row per warp iteration)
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

// Keep champion's fast 2-CTAs/SM D=32/64 kernel untouched for small dims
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
    for (int ks = 0; ks < K_SLICES; ++ks) {
        q_reg[ks][0] = q_reg[ks][1] = q_reg[ks][2] = q_reg[ks][3] = 0u;
    }

    for (int qpair = 0; qpair < ((HEADS_CTA + 1) >> 1); ++qpair) {
        const int pp0 = qpair * 2;
        const int pp1 = pp0 + 1;
        const bool v0 = (head_base + pp0) < group && (pp0 < HEADS_CTA);
        const bool v1 = (head_base + pp1) < group && (pp1 < HEADS_CTA);
        for (int r = warp; r < 16; r += 8) {
            const int qr = q_row0 + r;
            auto stage_head = [&](int pp, bool vld, unsigned short (&dst)[BC][HEAD_DIM]) {
                const int hh = kvh * group + head_base + pp;
                const float* qrow = q + (static_cast<size_t>(qr) * Q_heads + hh) * HEAD_DIM;
                float qt[VPL];
                float qm = 0.0f;
#pragma unroll
                for (int i = 0; i < VPL; ++i) {
                    const int dim = lane + i * 32;
                    const float qv = (vld && qr < seq_len) ? __ldg(&qrow[dim]) : 0.0f;
                    qt[i] = qv;
                    qm = fmaxf(qm, fabsf(qv));
                }
                qm = fa2_warp_max(qm);
                int qe = 0;
                if (qm > 0.0f) frexpf(qm, &qe);
                int qshift = (qm > 0.0f) ? (14 - qe) : 0;
                if (qshift > 120) qshift = 120;
                if (qshift < -120) qshift = -120;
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
        if (valid_w && (warp == pp0 || warp == pp1)) {
            const unsigned short (&src)[BC][HEAD_DIM] = (warp == pp0) ? sK : sV;
            const int m_id = lane >> 3;
            const int r_ld = (lane & 7) + ((m_id & 1) << 3);
            const int k_sub = (m_id >> 1) << 3;
#pragma unroll
            for (int ks = 0; ks < K_SLICES; ++ks) {
                const int k_col = fa2_swz_kv<HEAD_DIM>(r_ld, ks * 16 + k_sub);
                fa2_ldmatrix_x4(&src[r_ld][k_col], q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3]);
            }
        }
        __syncthreads();
    }

    const float qdown0 = (warp < HEADS_CTA) ? (base_scale * sQScale[warp][gid]) : base_scale;
    const float qdown1 = (warp < HEADS_CTA) ? (base_scale * sQScale[warp][gid + 8]) : base_scale;
    __syncthreads();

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
    const int chunks4_per_row = HEAD_DIM >> 2;
    const int total_chunks4 = BC * chunks4_per_row;

    auto issue_kv_cpasync = [&](int tile_id) {
        const int t0 = tile_id * BC;
        for (int idx4 = tid_all; idx4 < total_chunks4; idx4 += 256) {
            const int b = idx4 / chunks4_per_row;
            const int d4 = (idx4 - b * chunks4_per_row) << 2;
            const int tk = t0 + b;
            if (tk <= max_pos) {
                const size_t head_idx = static_cast<size_t>(tk) * KV_heads + kvh;
                fa2_cp_async16(&rawK[b][d4], k + head_idx * HEAD_DIM + d4);
                fa2_cp_async16(&rawV[b][d4], v + head_idx * HEAD_DIM + d4);
            } else {
                *reinterpret_cast<uint4*>(&rawK[b][d4]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&rawV[b][d4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        fa2_cp_commit();
    };

    if (n_tiles > 0) issue_kv_cpasync(0);

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int t0 = tile * BC;
        const int tile_len = (t0 + BC <= max_pos + 1) ? BC : (max_pos + 1 - t0);
        fa2_cp_wait<0>();
        __syncthreads();

        const int total_chunks8 = BC * (HEAD_DIM >> 3);
        for (int idx8 = tid_all; idx8 < total_chunks8; idx8 += 256) {
            const int b = idx8 / (HEAD_DIM >> 3);
            const int d0 = (idx8 % (HEAD_DIM >> 3)) << 3;
            const int swz_d = fa2_swz_kv<HEAD_DIM>(b, d0);
            const float4 k0 = *reinterpret_cast<const float4*>(&rawK[b][d0 + 0]);
            const float4 k1 = *reinterpret_cast<const float4*>(&rawK[b][d0 + 4]);
            *reinterpret_cast<uint4*>(&sK[b][swz_d]) = make_uint4(
                fa2_pack_fp16x2(k0.x, k0.y), fa2_pack_fp16x2(k0.z, k0.w),
                fa2_pack_fp16x2(k1.x, k1.y), fa2_pack_fp16x2(k1.z, k1.w));
            const float4 v0 = *reinterpret_cast<const float4*>(&rawV[b][d0 + 0]);
            const float4 v1 = *reinterpret_cast<const float4*>(&rawV[b][d0 + 4]);
            *reinterpret_cast<uint4*>(&sV[b][swz_d]) = make_uint4(
                fa2_pack_fp16x2(v0.x, v0.y), fa2_pack_fp16x2(v0.z, v0.w),
                fa2_pack_fp16x2(v1.x, v1.y), fa2_pack_fp16x2(v1.z, v1.w));
        }
        __syncthreads();
        if (tile + 1 < n_tiles) issue_kv_cpasync(tile + 1);

        if (valid_w) {
            float s_acc[4][4] = {};
            const int m_id = lane >> 3;
            const int k_sub = (m_id & 1) << 3;
            const int n_sub = ((m_id >> 1) << 3) + (lane & 7);
#pragma unroll
            for (int ks = 0; ks < K_SLICES; ++ks) {
                const int k_base = ks * 16 + k_sub;
#pragma unroll
                for (int nt2 = 0; nt2 < 2; ++nt2) {
                    const int b_row = nt2 * 16 + n_sub;
                    unsigned b0, b1, b2, b3;
                    fa2_ldmatrix_x4(&sK[b_row][fa2_swz_kv<HEAD_DIM>(b_row, k_base)], b0, b1, b2, b3);
                    fa2_mma_m16n8k16_fp16(s_acc[nt2 * 2][0], s_acc[nt2 * 2][1], s_acc[nt2 * 2][2],
                                          s_acc[nt2 * 2][3], q_reg[ks][0], q_reg[ks][1], q_reg[ks][2],
                                          q_reg[ks][3], b0, b1);
                    fa2_mma_m16n8k16_fp16(s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1],
                                          s_acc[nt2 * 2 + 1][2], s_acc[nt2 * 2 + 1][3], q_reg[ks][0],
                                          q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b2, b3);
                }
            }

            const bool full_tile = (q_row0 + 15 < seq_len) && (tile_len == BC) && (t0 + BC - 1 <= q_row0);
            unsigned pa[2][4];
#pragma unroll
            for (int r_idx = 0; r_idx < 2; ++r_idx) {
                const int qr = q_row0 + gid + r_idx * 8;
                const float row_sc = (r_idx == 0) ? qdown0 : qdown1;
                const int s_lo = r_idx * 2;
                float rmax = -INFINITY;
                if (full_tile) {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        s_acc[nt][s_lo] *= row_sc;
                        s_acc[nt][s_lo + 1] *= row_sc;
                        rmax = fmaxf(rmax, fmaxf(s_acc[nt][s_lo], s_acc[nt][s_lo + 1]));
                    }
                } else {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int k0 = nt * 8 + tid * 2;
                        const int col0 = t0 + k0;
                        s_acc[nt][s_lo] = (qr < seq_len && k0 < tile_len && col0 <= qr)
                                              ? (s_acc[nt][s_lo] * row_sc)
                                              : -INFINITY;
                        s_acc[nt][s_lo + 1] = (qr < seq_len && k0 + 1 < tile_len && col0 + 1 <= qr)
                                                  ? (s_acc[nt][s_lo + 1] * row_sc)
                                                  : -INFINITY;
                        rmax = fmaxf(rmax, fmaxf(s_acc[nt][s_lo], s_acc[nt][s_lo + 1]));
                    }
                }
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
                const bool has_valid = (rmax > -INFINITY);
                const float m_new = has_valid ? fmaxf(m_row[r_idx], rmax) : m_row[r_idx];
                const float alpha = (has_valid && m_row[r_idx] > -INFINITY)
                                        ? fa2_ex2_f32(m_row[r_idx] - m_new)
                                        : (has_valid ? 0.0f : 1.0f);
#pragma unroll
                for (int t = 0; t < T_TILES; ++t) {
                    if (r_idx == 0) {
                        o_acc[t][0] *= alpha;
                        o_acc[t][1] *= alpha;
                    } else {
                        o_acc[t][2] *= alpha;
                        o_acc[t][3] *= alpha;
                    }
                }
                float rsum = 0.0f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const float pv0 = (has_valid && s_acc[nt][s_lo] > -INFINITY)
                                          ? fa2_ex2_f32(s_acc[nt][s_lo] - m_new)
                                          : 0.0f;
                    const float pv1 = (has_valid && s_acc[nt][s_lo + 1] > -INFINITY)
                                          ? fa2_ex2_f32(s_acc[nt][s_lo + 1] - m_new)
                                          : 0.0f;
                    rsum += pv0 + pv1;
                    const unsigned pk = fa2_pack_fp16x2(pv0, pv1);
                    if (r_idx == 0) {
                        pa[nt >> 1][(nt & 1) << 1] = pk;
                    } else {
                        pa[nt >> 1][((nt & 1) << 1) | 1] = pk;
                    }
                }
                rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
                rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
                if (has_valid) {
                    l_row[r_idx] = l_row[r_idx] * alpha + rsum;
                    m_row[r_idx] = m_new;
                }
            }

            const int k_sub0 = ((m_id & 1) << 3) + (lane & 7);
            const int d_off_m = (m_id >> 1) << 3;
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
    }

    float* smem_out0 = reinterpret_cast<float*>(&sK[0][0]);
    float* smem_out1 = reinterpret_cast<float*>(&sV[0][0]);
    const float inv0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
    const float inv1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;
    const bool out_vec_ok = ((((uintptr_t)out) & 15u) == 0u);
    auto flush_head = [&](int pp, bool vld, const float* src) {
        if (!vld) return;
        const int hh = kvh * group + head_base + pp;
        for (int r = warp; r < 16; r += 8) {
            const int qr = q_row0 + r;
            if (qr < seq_len) {
                float* orow = out + (static_cast<size_t>(qr) * Q_heads + hh) * HEAD_DIM;
                if (out_vec_ok) {
                    for (int d0 = lane * 4; d0 < HEAD_DIM; d0 += 128) {
                        *reinterpret_cast<float4*>(orow + d0) =
                            *reinterpret_cast<const float4*>(src + r * HEAD_DIM + d0);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < VPL; ++i) {
                        const int dim = lane + i * 32;
                        orow[dim] = src[r * HEAD_DIM + dim];
                    }
                }
            }
        }
    };
    for (int qpair = 0; qpair < ((HEADS_CTA + 1) >> 1); ++qpair) {
        const int pp0 = qpair * 2;
        const int pp1 = pp0 + 1;
        const bool v0 = (head_base + pp0) < group && (pp0 < HEADS_CTA);
        const bool v1 = (head_base + pp1) < group && (pp1 < HEADS_CTA);
        if (valid_w && (warp == pp0 || warp == pp1)) {
            float* dst = (warp == pp0) ? smem_out0 : smem_out1;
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
        flush_head(pp0, v0, smem_out0);
        flush_head(pp1, v1, smem_out1);
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2)
fa2_generic_kernel(
    int seq_len, int Q_heads, int KV_heads, int D,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out
) {
    const int tq = static_cast<int>(blockIdx.x);
    const int qh = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    if (tq >= seq_len || qh >= Q_heads) return;

    const int kvh = qh / (Q_heads / KV_heads);
    const float scale = rsqrtf(static_cast<float>(D));
    const float* qp = q + (static_cast<size_t>(tq) * Q_heads + qh) * D;
    const int vpl = (D + 31) >> 5;

    float qv[8] = {};
    float acc[8] = {};
    for (int i = 0; i < vpl && i < 8; ++i) {
        const int d = lane + i * 32;
        if (d < D) qv[i] = qp[d];
    }

    float m = -1e30f;
    float l = 0.0f;
    for (int tk = 0; tk <= tq; ++tk) {
        const size_t kv_off = (static_cast<size_t>(tk) * KV_heads + kvh) * D;
        float dot = 0.0f;
        for (int i = 0; i < vpl && i < 8; ++i) {
            const int d = lane + i * 32;
            if (d < D) dot += qv[i] * k[kv_off + d];
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float sc = dot * scale;
        const float m_new = fmaxf(m, sc);
        const float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        const float p = expf(sc - m_new);
        l = l * alpha + p;
        m = m_new;
        for (int i = 0; i < vpl && i < 8; ++i) {
            const int d = lane + i * 32;
            if (d < D) acc[i] = acc[i] * alpha + p * v[kv_off + d];
        }
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* op = out + (static_cast<size_t>(tq) * Q_heads + qh) * D;
    for (int i = 0; i < vpl && i < 8; ++i) {
        const int d = lane + i * 32;
        if (d < D) op[d] = acc[i] * inv_l;
    }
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
    if (aligned16 && D == 128) {
        dim3 grid(static_cast<unsigned>((seq_len + 15) / 16), static_cast<unsigned>(KV_heads),
                  static_cast<unsigned>((group + 7) / 8));
        fa2_sq48_min2_kernel<128, 8, 2><<<grid, 256, 0, stream>>>(seq_len, Q_heads, KV_heads, q, k, v, out);
        return;
    }

    dim3 grid(seq_len, Q_heads);
    fa2_generic_kernel<<<grid, 32, 0, stream>>>(seq_len, Q_heads, KV_heads, D, q, k, v, out);
}
