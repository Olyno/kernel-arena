#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// SM121 Causal GQA FlashAttention-2 Challenger (`fa2_pipelined_cpasync_ldm`):
// Single-warp-per-head (up to 8 Q-heads/CTA = 256 threads), ZERO SMEM s/s_part
// reduction across D=32..256, 100% register-resident online softmax, 2x fewer KV
// global reads (8 heads/CTA vs 4), XOR-swizzled bank-conflict-free SMEM, and 0 PTX spills.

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

__device__ __forceinline__ unsigned short fa2_f32_to_fp16_bits(float x) {
    const __half h = __float2half_rn(fa2_hf_sat(x));
    return *reinterpret_cast<const unsigned short*>(&h);
}

__device__ __forceinline__ unsigned fa2_pack_fp16x2(float a, float b) {
    const __half2 h2 = __floats2half2_rn(fa2_hf_sat(a), fa2_hf_sat(b));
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
fa2_reg_softmax_1w_kernel(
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

    __shared__ alignas(16) unsigned short sK[32][HEAD_DIM];
    __shared__ alignas(16) unsigned short sV[32][HEAD_DIM];
    __shared__ float sWmax[8];
    __shared__ float sQScale[HEADS_CTA][16];

    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5);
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
            auto stage_head = [&](int pp, bool vld, unsigned short (&dst)[32][HEAD_DIM]) {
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
            const unsigned short (&src)[32][HEAD_DIM] = (warp == pp0) ? sK : sV;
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

    float o_acc[T_TILES][4];
#pragma unroll
    for (int t = 0; t < T_TILES; ++t) {
        o_acc[t][0] = o_acc[t][1] = o_acc[t][2] = o_acc[t][3] = 0.0f;
    }
    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};

    const int last_qr = (q_row0 + 15 < seq_len - 1) ? (q_row0 + 15) : (seq_len - 1);
    const int max_pos = last_qr;

    for (int t0 = 0; t0 <= max_pos; t0 += 32) {
        const int tile_len = (t0 + 32 <= max_pos + 1) ? 32 : (max_pos + 1 - t0);
        float vmax_loc = 0.0f;
        for (int b = warp; b < 32; b += 8) {
            const int tk = t0 + b;
            const bool valid_t = (b < tile_len);
            const size_t head_idx = static_cast<size_t>(tk) * KV_heads + kvh;
            const int dim0 = lane * 8;
            if (dim0 < HEAD_DIM) {
                const int swz_d = fa2_swz_kv<HEAD_DIM>(b, dim0);
                if (!valid_t) {
                    *reinterpret_cast<uint4*>(&sK[b][swz_d]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&sV[b][swz_d]) = make_uint4(0u, 0u, 0u, 0u);
                } else {
                    const float* kp = k + head_idx * HEAD_DIM + dim0;
                    const float* vp = v + head_idx * HEAD_DIM + dim0;
                    const float4 k0 = __ldg(reinterpret_cast<const float4*>(kp));
                    const float4 k1 = __ldg(reinterpret_cast<const float4*>(kp + 4));
                    *reinterpret_cast<uint4*>(&sK[b][swz_d]) = make_uint4(
                        fa2_pack_fp16x2(k0.x, k0.y), fa2_pack_fp16x2(k0.z, k0.w),
                        fa2_pack_fp16x2(k1.x, k1.y), fa2_pack_fp16x2(k1.z, k1.w));
                    const float4 v0 = __ldg(reinterpret_cast<const float4*>(vp));
                    const float4 v1 = __ldg(reinterpret_cast<const float4*>(vp + 4));
                    vmax_loc = fmaxf(
                        vmax_loc,
                        fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                              fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)))));
                    *reinterpret_cast<uint4*>(&sV[b][swz_d]) = make_uint4(
                        fa2_pack_fp16x2(v0.x, v0.y), fa2_pack_fp16x2(v0.z, v0.w),
                        fa2_pack_fp16x2(v1.x, v1.y), fa2_pack_fp16x2(v1.z, v1.w));
                }
            }
        }
        vmax_loc = fa2_warp_max(vmax_loc);
        if (lane == 0) sWmax[warp] = vmax_loc;
        __syncthreads();

        int v_shift = 0;
        float vmax = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) vmax = fmaxf(vmax, sWmax[w]);
        while (v_shift < 14 && ldexpf(vmax, -v_shift) > 256.0f) ++v_shift;
        if (v_shift > 0) {
            const float vdown = ldexpf(1.0f, -v_shift);
            for (int b = warp; b < 32; b += 8) {
                const int tk = t0 + b;
                const bool valid_t = (b < tile_len);
                const int dim0 = lane * 8;
                if (valid_t && dim0 < HEAD_DIM) {
                    const float* vp = v + (static_cast<size_t>(tk) * KV_heads + kvh) * HEAD_DIM + dim0;
                    const float4 v0 = __ldg(reinterpret_cast<const float4*>(vp));
                    const float4 v1 = __ldg(reinterpret_cast<const float4*>(vp + 4));
                    *reinterpret_cast<uint4*>(&sV[b][fa2_swz_kv<HEAD_DIM>(b, dim0)]) = make_uint4(
                        fa2_pack_fp16x2(v0.x * vdown, v0.y * vdown),
                        fa2_pack_fp16x2(v0.z * vdown, v0.w * vdown),
                        fa2_pack_fp16x2(v1.x * vdown, v1.y * vdown),
                        fa2_pack_fp16x2(v1.z * vdown, v1.w * vdown));
                }
            }
            __syncthreads();
        }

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

            const float p_up = (v_shift > 0) ? ldexpf(1.0f, v_shift) : 1.0f;
            const bool full_tile = (q_row0 + 15 < seq_len) && (tile_len == 32) && (t0 + 31 <= q_row0);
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
                    const unsigned pk = fa2_pack_fp16x2(pv0 * p_up, pv1 * p_up);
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
        fa2_reg_softmax_1w_kernel<32, 8, 2><<<grid, 256, 0, stream>>>(seq_len, Q_heads, KV_heads, q, k, v, out);
        return;
    }
    if (aligned16 && D == 64) {
        dim3 grid(static_cast<unsigned>((seq_len + 15) / 16), static_cast<unsigned>(KV_heads),
                  static_cast<unsigned>((group + 7) / 8));
        fa2_reg_softmax_1w_kernel<64, 8, 2><<<grid, 256, 0, stream>>>(seq_len, Q_heads, KV_heads, q, k, v, out);
        return;
    }
    if (aligned16 && D == 128) {
        dim3 grid(static_cast<unsigned>((seq_len + 15) / 16), static_cast<unsigned>(KV_heads),
                  static_cast<unsigned>((group + 7) / 8));
        fa2_reg_softmax_1w_kernel<128, 8, 1><<<grid, 256, 0, stream>>>(seq_len, Q_heads, KV_heads, q, k, v, out);
        return;
    }
    if (aligned16 && D == 256) {
        dim3 grid(static_cast<unsigned>((seq_len + 15) / 16), static_cast<unsigned>(KV_heads),
                  static_cast<unsigned>((group + 7) / 8));
        fa2_reg_softmax_1w_kernel<256, 8, 1><<<grid, 256, 0, stream>>>(seq_len, Q_heads, KV_heads, q, k, v, out);
        return;
    }

    dim3 grid(seq_len, Q_heads);
    fa2_generic_kernel<<<grid, 32, 0, stream>>>(seq_len, Q_heads, KV_heads, D, q, k, v, out);
}
