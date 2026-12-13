// Paired Q/O SMEM Staging + Float4 Output Store FA2 Challenger for attention/qsa_prefill_fa2:
// Causal GQA FlashAttention-2 with paired Q/O SMEM staging, FP16 dynamic exponent scaling,
// ldmatrix.x4 + mma.m16n8k16 tensor-core tiling, ex2 fast online softmax, and float4 stores.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

struct PairedFa2Smem {
    union {
        alignas(16) unsigned short k[32][264];
        alignas(16) float s_part[4][16][34];
    };
    alignas(16) unsigned short v[32][264];
    alignas(16) float s[4][16][34];
    float wmax[8];
};
static_assert(sizeof(PairedFa2Smem) <= 48u * 1024u, "PairedFa2Smem exceeds 48 KiB SMEM limit");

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
__global__ void __launch_bounds__(256, 1)
paired_qsa_prefill_fa2_4h_kernel(
    int seq_len, int Q_heads, int KV_heads,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out
) {
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr int HALF_D = HEAD_DIM >> 1;
    constexpr int K_SLICES = HALF_D >> 4;
    constexpr int T_TILES = HALF_D >> 3;
    constexpr int VPL = HEAD_DIM >> 5;

    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int p = warp >> 1;   // 0..3 Q heads per CTA
    const int dh = warp & 1;   // 0..1 half-D
    const int d_off = dh * HALF_D;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int group = Q_heads / KV_heads;
    const int kvh = static_cast<int>(blockIdx.y);
    const int bx = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
    const int q_row0 = bx * 16;
    const int head_base = static_cast<int>(blockIdx.z) * 4;
    const float scale = rsqrtf(static_cast<float>(HEAD_DIM));

    __shared__ PairedFa2Smem smem;

    unsigned q_reg[K_SLICES][4];
#pragma unroll
    for (int ks = 0; ks < K_SLICES; ++ks) {
        q_reg[ks][0] = q_reg[ks][1] = q_reg[ks][2] = q_reg[ks][3] = 0u;
    }
    const float base_scale = scale * kLog2E;
    float qdown_r[2] = {base_scale, base_scale};

    // Paired Q SMEM staging (2 heads per pass into smem.k and smem.v)
    for (int pair = 0; pair < 2; ++pair) {
        const int pp0 = pair * 2;
        const int pp1 = pp0 + 1;
        const bool valid0 = (head_base + pp0) < group;
        const bool valid1 = (head_base + pp1) < group;
        for (int r = warp; r < 16; r += 8) {
            const int qr = q_row0 + r;
            auto stage_q = [&](int pp, bool valid_pp, unsigned short (&dst)[32][264], int s_idx) {
                const int hh = kvh * group + head_base + pp;
                const float* qrow = q + (static_cast<size_t>(qr) * Q_heads + hh) * HEAD_DIM;
                float qtmp[VPL];
                float qm_row = 0.0f;
#pragma unroll
                for (int i = 0; i < VPL; ++i) {
                    const int dim = lane + i * 32;
                    const float qval = (valid_pp && qr < seq_len) ? qrow[dim] : 0.0f;
                    qtmp[i] = qval;
                    qm_row = fmaxf(qm_row, fabsf(qval));
                }
                qm_row = fa2_warp_max(qm_row);
                int qe = 0;
                if (qm_row > 0.0f) frexpf(qm_row, &qe);
                int qshift = (qm_row > 0.0f) ? (14 - qe) : 0;
                if (qshift > 120) qshift = 120;
                if (qshift < -120) qshift = -120;
                const float qup = ldexpf(1.0f, qshift);
                if (lane == 0) smem.s[s_idx][0][r] = ldexpf(1.0f, -qshift);
#pragma unroll
                for (int i = 0; i < VPL; ++i) {
                    const int dim = lane + i * 32;
                    dst[r][dim] = fa2_f32_to_fp16_bits(qtmp[i] * qup);
                }
            };
            stage_q(pp0, valid0, smem.k, 0);
            stage_q(pp1, valid1, smem.v, 1);
        }
        __syncthreads();
        if ((p == pp0 && valid0) || (p == pp1 && valid1)) {
            const int s_idx = (p == pp0) ? 0 : 1;
            const unsigned short (&src)[32][264] = (p == pp0) ? smem.k : smem.v;
            qdown_r[0] = base_scale * smem.s[s_idx][0][gid];
            qdown_r[1] = base_scale * smem.s[s_idx][0][gid + 8];
#pragma unroll
            for (int ks = 0; ks < K_SLICES; ++ks) {
                const int kc = d_off + ks * 16 + tid * 2;
                const unsigned short* r_lo = &src[gid][kc];
                const unsigned short* r_hi = &src[gid + 8][kc];
                q_reg[ks][0] = *reinterpret_cast<const unsigned*>(r_lo);
                q_reg[ks][1] = *reinterpret_cast<const unsigned*>(r_hi);
                q_reg[ks][2] = *reinterpret_cast<const unsigned*>(r_lo + 8);
                q_reg[ks][3] = *reinterpret_cast<const unsigned*>(r_hi + 8);
            }
        }
        __syncthreads();
    }

    float o_acc[T_TILES][4];
#pragma unroll
    for (int t = 0; t < T_TILES; ++t) {
        o_acc[t][0] = o_acc[t][1] = o_acc[t][2] = o_acc[t][3] = 0.0f;
    }
    float m_row[2] = {-INFINITY, -INFINITY};
    float l_row[2] = {0.0f, 0.0f};

    const int last_qr = (q_row0 + 15 < seq_len - 1) ? (q_row0 + 15) : (seq_len - 1);
    const int max_pos = last_qr;
    const bool valid_p = (head_base + p) < group;

    for (int t0 = 0; t0 <= max_pos; t0 += 32) {
        const int tile_len = (t0 + 32 <= max_pos + 1) ? 32 : (max_pos + 1 - t0);
        float vmax_loc = 0.0f;
        for (int b = warp; b < 32; b += 8) {
            const int tk = t0 + b;
            const bool valid_t = (b < tile_len);
            const size_t head_idx = static_cast<size_t>(tk) * KV_heads + kvh;
            const int dim0 = lane * 8;
            if (!valid_t) {
                if (dim0 < HEAD_DIM) {
                    *reinterpret_cast<uint4*>(&smem.k[b][dim0]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&smem.v[b][dim0]) = make_uint4(0u, 0u, 0u, 0u);
                }
            } else if (dim0 < HEAD_DIM) {
                const float* kp = k + head_idx * HEAD_DIM + dim0;
                const float* vp = v + head_idx * HEAD_DIM + dim0;
                const float4 k0 = *reinterpret_cast<const float4*>(kp);
                const float4 k1 = *reinterpret_cast<const float4*>(kp + 4);
                *reinterpret_cast<uint4*>(&smem.k[b][dim0]) = make_uint4(
                    fa2_pack_fp16x2(k0.x, k0.y), fa2_pack_fp16x2(k0.z, k0.w),
                    fa2_pack_fp16x2(k1.x, k1.y), fa2_pack_fp16x2(k1.z, k1.w));
                const float4 v0 = *reinterpret_cast<const float4*>(vp);
                const float4 v1 = *reinterpret_cast<const float4*>(vp + 4);
                vmax_loc = fmaxf(
                    vmax_loc,
                    fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                          fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)))));
                *reinterpret_cast<uint4*>(&smem.v[b][dim0]) = make_uint4(
                    fa2_pack_fp16x2(v0.x, v0.y), fa2_pack_fp16x2(v0.z, v0.w),
                    fa2_pack_fp16x2(v1.x, v1.y), fa2_pack_fp16x2(v1.z, v1.w));
            }
        }
        vmax_loc = fa2_warp_max(vmax_loc);
        if (lane == 0) smem.wmax[warp] = vmax_loc;
        __syncthreads();

        int v_shift = 0;
        float vmax = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) vmax = fmaxf(vmax, smem.wmax[w]);
        while (v_shift < 14 && ldexpf(vmax, -v_shift) > 256.0f) ++v_shift;
        if (v_shift > 0) {
            const float vdown = ldexpf(1.0f, -v_shift);
            for (int b = warp; b < 32; b += 8) {
                const int tk = t0 + b;
                const bool valid_t = (b < tile_len);
                const int dim0 = lane * 8;
                if (valid_t && dim0 < HEAD_DIM) {
                    const float* vp = v + (static_cast<size_t>(tk) * KV_heads + kvh) * HEAD_DIM + dim0;
                    const float4 v0 = *reinterpret_cast<const float4*>(vp);
                    const float4 v1 = *reinterpret_cast<const float4*>(vp + 4);
                    *reinterpret_cast<uint4*>(&smem.v[b][dim0]) = make_uint4(
                        fa2_pack_fp16x2(v0.x * vdown, v0.y * vdown),
                        fa2_pack_fp16x2(v0.z * vdown, v0.w * vdown),
                        fa2_pack_fp16x2(v1.x * vdown, v1.y * vdown),
                        fa2_pack_fp16x2(v1.z * vdown, v1.w * vdown));
                }
            }
            __syncthreads();
        }

        float s_acc[4][4] = {};
        if (valid_p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const int m_id = lane >> 3;
            const int k_sub = (m_id & 1) << 3;
            const int n_sub = ((m_id >> 1) << 3) + (lane & 7);
#endif
#pragma unroll
            for (int ks = 0; ks < K_SLICES; ++ks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                const int k_base = d_off + ks * 16 + k_sub;
#pragma unroll
                for (int nt2 = 0; nt2 < 2; ++nt2) {
                    unsigned b0, b1, b2, b3;
                    fa2_ldmatrix_x4(&smem.k[nt2 * 16 + n_sub][k_base], b0, b1, b2, b3);
                    fa2_mma_m16n8k16_fp16(s_acc[nt2 * 2][0], s_acc[nt2 * 2][1], s_acc[nt2 * 2][2],
                                          s_acc[nt2 * 2][3], q_reg[ks][0], q_reg[ks][1], q_reg[ks][2],
                                          q_reg[ks][3], b0, b1);
                    fa2_mma_m16n8k16_fp16(s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1],
                                          s_acc[nt2 * 2 + 1][2], s_acc[nt2 * 2 + 1][3], q_reg[ks][0],
                                          q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b2, b3);
                }
#else
                (void)ks;
#endif
            }
            if (dh == 0) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int c0 = nt * 8 + tid * 2;
                    smem.s[p][gid][c0] = s_acc[nt][0];
                    smem.s[p][gid][c0 + 1] = s_acc[nt][1];
                    smem.s[p][gid + 8][c0] = s_acc[nt][2];
                    smem.s[p][gid + 8][c0 + 1] = s_acc[nt][3];
                }
            }
        }
        __syncthreads();
        if (valid_p && dh == 1) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = nt * 8 + tid * 2;
                smem.s_part[p][gid][c0] = s_acc[nt][0];
                smem.s_part[p][gid][c0 + 1] = s_acc[nt][1];
                smem.s_part[p][gid + 8][c0] = s_acc[nt][2];
                smem.s_part[p][gid + 8][c0 + 1] = s_acc[nt][3];
            }
        }
        __syncthreads();

        if (valid_p) {
            const float p_up = (v_shift > 0) ? ldexpf(1.0f, v_shift) : 1.0f;
            const bool full_tile = (q_row0 + 15 < seq_len) && (tile_len == 32) && (t0 + 31 <= q_row0);
            unsigned pa[2][4];
#pragma unroll
            for (int r_idx = 0; r_idx < 2; ++r_idx) {
                const int r_loc = gid + r_idx * 8;
                const int qr = q_row0 + r_loc;
                const float row_sc = qdown_r[r_idx];
                float sv[4][2];
                float rmax = -INFINITY;
                if (full_tile) {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int k0 = nt * 8 + tid * 2;
                        const float s0 = smem.s[p][r_loc][k0] + smem.s_part[p][r_loc][k0];
                        const float s1 = smem.s[p][r_loc][k0 + 1] + smem.s_part[p][r_loc][k0 + 1];
                        sv[nt][0] = s0 * row_sc;
                        sv[nt][1] = s1 * row_sc;
                        rmax = fmaxf(rmax, fmaxf(sv[nt][0], sv[nt][1]));
                    }
                } else {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int k0 = nt * 8 + tid * 2;
                        const int col0 = t0 + k0;
                        const int col1 = col0 + 1;
                        float v0 = -INFINITY;
                        float v1 = -INFINITY;
                        if (qr < seq_len && k0 < tile_len && col0 <= qr) {
                            v0 = (smem.s[p][r_loc][k0] + smem.s_part[p][r_loc][k0]) * row_sc;
                        }
                        if (qr < seq_len && k0 + 1 < tile_len && col1 <= qr) {
                            v1 = (smem.s[p][r_loc][k0 + 1] + smem.s_part[p][r_loc][k0 + 1]) * row_sc;
                        }
                        sv[nt][0] = v0;
                        sv[nt][1] = v1;
                        rmax = fmaxf(rmax, fmaxf(v0, v1));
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
                    const float pv0 = (has_valid && sv[nt][0] > -INFINITY) ? fa2_ex2_f32(sv[nt][0] - m_new) : 0.0f;
                    const float pv1 = (has_valid && sv[nt][1] > -INFINITY) ? fa2_ex2_f32(sv[nt][1] - m_new) : 0.0f;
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
#pragma unroll
            for (int t = 0; t < T_TILES; t += 2) {
                const int d_col = d_off + t * 8;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                const int m_id = lane >> 3;
                const int k_sub0 = ((m_id & 1) << 3) + (lane & 7);
                const int d_sub = d_col + ((m_id >> 1) << 3);
                {
                    unsigned b0, b1, b2, b3;
                    fa2_ldmatrix_x4_trans(&smem.v[k_sub0][d_sub], b0, b1, b2, b3);
                    fa2_mma_m16n8k16_fp16(o_acc[t][0], o_acc[t][1], o_acc[t][2], o_acc[t][3],
                                          pa[0][0], pa[0][1], pa[0][2], pa[0][3], b0, b1);
                    fa2_mma_m16n8k16_fp16(o_acc[t + 1][0], o_acc[t + 1][1], o_acc[t + 1][2],
                                          o_acc[t + 1][3], pa[0][0], pa[0][1], pa[0][2], pa[0][3],
                                          b2, b3);
                }
                {
                    unsigned b0, b1, b2, b3;
                    fa2_ldmatrix_x4_trans(&smem.v[16 + k_sub0][d_sub], b0, b1, b2, b3);
                    fa2_mma_m16n8k16_fp16(o_acc[t][0], o_acc[t][1], o_acc[t][2], o_acc[t][3],
                                          pa[1][0], pa[1][1], pa[1][2], pa[1][3], b0, b1);
                    fa2_mma_m16n8k16_fp16(o_acc[t + 1][0], o_acc[t + 1][1], o_acc[t + 1][2],
                                          o_acc[t + 1][3], pa[1][0], pa[1][1], pa[1][2], pa[1][3],
                                          b2, b3);
                }
#else
                (void)d_col;
#endif
            }
        }
        __syncthreads();
    }

    // Paired O SMEM staging + float4 vectorized global stores
    float* smem_out0 = reinterpret_cast<float*>(&smem.k[0][0]);
    float* smem_out1 = reinterpret_cast<float*>(&smem.v[0][0]);
    const float inv0 = (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f;
    const float inv1 = (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f;
    const bool out_vec_ok = ((((uintptr_t)out) & 15u) == 0u);
    auto flush_head_4h = [&](int pp, bool valid_pp, const float* src) {
        if (!valid_pp) return;
        const int hh = kvh * group + head_base + pp;
        for (int r = warp; r < 16; r += 8) {
            const int qr = q_row0 + r;
            if (qr < seq_len) {
                float* orow = out + (static_cast<size_t>(qr) * Q_heads + hh) * HEAD_DIM;
                if (out_vec_ok) {
                    for (int d0 = lane * 4; d0 < HEAD_DIM; d0 += 128) {
                        *reinterpret_cast<float4*>(orow + d0) =
                            *reinterpret_cast<const float4*>(src + r * 256 + d0);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < VPL; ++i) {
                        const int dim = lane + i * 32;
                        orow[dim] = src[r * 256 + dim];
                    }
                }
            }
        }
    };
    for (int pair = 0; pair < 2; ++pair) {
        const int pp0 = pair * 2;
        const int pp1 = pp0 + 1;
        const bool valid0 = (head_base + pp0) < group;
        const bool valid1 = (head_base + pp1) < group;
        if ((p == pp0 && valid0) || (p == pp1 && valid1)) {
            float* dst = (p == pp0) ? smem_out0 : smem_out1;
#pragma unroll
            for (int t = 0; t < T_TILES; ++t) {
                const int d0 = d_off + t * 8 + tid * 2;
                dst[gid * 256 + d0] = o_acc[t][0] * inv0;
                dst[gid * 256 + d0 + 1] = o_acc[t][1] * inv0;
                dst[(gid + 8) * 256 + d0] = o_acc[t][2] * inv1;
                dst[(gid + 8) * 256 + d0 + 1] = o_acc[t][3] * inv1;
            }
        }
        __syncthreads();
        flush_head_4h(pp0, valid0, smem_out0);
        flush_head_4h(pp1, valid1, smem_out1);
        if (pair == 0) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2)
paired_qsa_prefill_fa2_generic_kernel(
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
    if (aligned16 && (D == 32 || D == 64 || D == 128 || D == 256)) {
        dim3 grid(static_cast<unsigned>((seq_len + 15) / 16),
                  static_cast<unsigned>(KV_heads),
                  static_cast<unsigned>((group + 3) / 4));
        if (D == 32) {
            paired_qsa_prefill_fa2_4h_kernel<32><<<grid, 256, 0, stream>>>(
                seq_len, Q_heads, KV_heads, q, k, v, out);
        } else if (D == 64) {
            paired_qsa_prefill_fa2_4h_kernel<64><<<grid, 256, 0, stream>>>(
                seq_len, Q_heads, KV_heads, q, k, v, out);
        } else if (D == 128) {
            paired_qsa_prefill_fa2_4h_kernel<128><<<grid, 256, 0, stream>>>(
                seq_len, Q_heads, KV_heads, q, k, v, out);
        } else {
            paired_qsa_prefill_fa2_4h_kernel<256><<<grid, 256, 0, stream>>>(
                seq_len, Q_heads, KV_heads, q, k, v, out);
        }
        return;
    }

    dim3 grid(seq_len, Q_heads);
    paired_qsa_prefill_fa2_generic_kernel<<<grid, 32, 0, stream>>>(
        seq_len, Q_heads, KV_heads, D, q, k, v, out
    );
}
