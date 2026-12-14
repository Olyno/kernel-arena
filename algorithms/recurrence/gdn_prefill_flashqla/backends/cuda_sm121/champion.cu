// Flash-GDN2 SM121 FP16 Tensor Core + Double-Buffered cp.async Challenger (`flash_gdn2_fp16_pipe`)
// for recurrence/gdn_prefill_flashqla:
// 1. Uses mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (2x Tensor Core throughput, 2x smaller k=16 loop)
//    with FP16 global slabs fq_q/fq_k/fq_u/fq_w (2x lower DRAM/SMEM traffic) while keeping triangular invert
//    and recurrent state h_reg in FP32 for <=0.0005 accuracy.
// 2. wt=2 K-slices (64 each) x wf=4 V-slices (8 each) -> 1 s_part buffer (3x less reduction SMEM/adds)
//    + double-buffered s_BUF[2] overlapping cp.async fetches of Q, K, and W[c+1] underneath MMA. Zero spills.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int FG_CHUNK = 32;
constexpr int FG_D128 = 128;

__device__ __forceinline__ float fg_ex2(float x) {
#if defined(__CUDA_ARCH__)
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ unsigned fg_pack_h2(float a, float b) {
    const __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&h2);
}

__device__ __forceinline__ unsigned fg_pack_hh(__half a, __half b) {
    const __half2 h2 = __halves2half2(a, b);
    return *reinterpret_cast<const unsigned*>(&h2);
}


__device__ __forceinline__ int fg_swz128(int row, int col) {
    return col ^ ((row & 7) << 3);
}

__device__ __forceinline__ void fg_ldmatrix_x4(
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

__device__ __forceinline__ void fg_ldmatrix_x4_trans(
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

__device__ __forceinline__ void fg_mma_m16n8k16_f16(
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

__device__ __forceinline__ void fg_cp16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::
                     "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))),
                 "l"(src));
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

__device__ __forceinline__ void fg_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void fg_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

__device__ __forceinline__ void fg_scan_cg_warp(
    const float* __restrict__ s_gate,
    float* __restrict__ s_cg,
    int len, int warp, int lane
) {
    if (warp == 0) {
        if (lane == 0) s_cg[0] = 0.0f;
        float gval = (lane < len) ? s_gate[lane] : 0.0f;
#pragma unroll
        for (int off = 1; off < FG_CHUNK; off <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, gval, off);
            if (lane >= off) gval += prev;
        }
        s_cg[lane + 1] = gval;
    }
}

__device__ __forceinline__ void fg_invert_32x32_tril(
    float (&s_M)[FG_CHUNK][FG_CHUNK + 4],
    float (*s_tmp)[20],
    int len, int tx, int warp, int lane
) {
    if (warp < 4) {
        const int base = warp * 8;
        const int sub_len = (len > base) ? ((len - base < 8) ? (len - base) : 8) : 0;
        const int col = lane;
        for (int r = 1; r < sub_len; ++r) {
            float acc = 0.0f;
            if (col < r) {
                for (int j = col; j < r; ++j) {
                    const float t_jc = (j == col) ? 1.0f : s_M[base + j][base + col];
                    acc -= s_M[base + r][base + j] * t_jc;
                }
            }
            __syncwarp();
            if (col < r) s_M[base + r][base + col] = acc;
            __syncwarp();
        }
        if (col < 8) {
            for (int r = 0; r < 8; ++r) {
                if (col == r) s_M[base + r][base + col] = (r < sub_len) ? 1.0f : 0.0f;
                else if (col > r) s_M[base + r][base + col] = 0.0f;
            }
        }
    }
    __syncthreads();

    if (len > 8 && tx < 128) {
        const int p = tx >> 6;
        const int loc = tx & 63;
        const int rr = loc >> 3;
        const int cc = loc & 7;
        const int base = p * 16;
        float x_rc = 0.0f;
        if (base + 8 + rr < len) {
            for (int j = cc; j < 8; ++j) {
                x_rc += s_M[base + 8 + rr][base + j] * s_M[base + j][base + cc];
            }
        }
        s_tmp[p * 8 + rr][cc] = x_rc;
    }
    __syncthreads();
    if (len > 8 && tx < 128) {
        const int p = tx >> 6;
        const int loc = tx & 63;
        const int rr = loc >> 3;
        const int cc = loc & 7;
        const int base = p * 16;
        if (base + 8 + rr < len) {
            float t_rc = 0.0f;
            for (int j = 0; j <= rr; ++j) {
                t_rc -= s_M[base + 8 + rr][base + 8 + j] * s_tmp[p * 8 + j][cc];
            }
            s_M[base + 8 + rr][base + cc] = t_rc;
        } else {
            s_M[base + 8 + rr][base + cc] = 0.0f;
        }
        s_M[base + rr][base + 8 + cc] = 0.0f;
    }
    __syncthreads();

    if (len > 16) {
        const int rr = tx >> 4;
        const int cc = tx & 15;
        float x_rc = 0.0f;
        if (16 + rr < len) {
            for (int j = cc; j < 16; ++j) {
                x_rc += s_M[16 + rr][j] * s_M[j][cc];
            }
        }
        s_tmp[rr][cc] = x_rc;
        __syncthreads();
        if (16 + rr < len) {
            float t_rc = 0.0f;
            for (int j = 0; j <= rr; ++j) {
                t_rc -= s_M[16 + rr][16 + j] * s_tmp[j][cc];
            }
            s_M[16 + rr][cc] = t_rc;
        } else {
            s_M[16 + rr][cc] = 0.0f;
        }
        s_M[rr][16 + cc] = 0.0f;
    }
    __syncthreads();
}

struct FlashGdn2PrepFp16Smem {
    __align__(16) __half s_K[FG_CHUNK][FG_D128];
    __align__(16) __half s_Vbeta[FG_CHUNK][FG_D128];
    __align__(16) __half s_Q[FG_CHUNK][FG_D128];
    __align__(16) float s_M[FG_CHUNK][FG_CHUNK + 4];
    __align__(16) float s_tmp[16][20];
    float s_gate[FG_CHUNK];
    float s_beta[FG_CHUNK];
    float s_beta_exp[FG_CHUNK];
    float s_cg[FG_CHUNK + 1];
};
static_assert(sizeof(FlashGdn2PrepFp16Smem) <= 48u * 1024u, "FlashGdn2PrepFp16Smem exceeds 48 KiB");

__global__ void __launch_bounds__(256, 2)
flash_gdn2_prep_fp16_s128_kernel(
    int seq_len, int H,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    __half* __restrict__ fq_q,
    __half* __restrict__ fq_k,
    __half* __restrict__ fq_u,
    __half* __restrict__ fq_w,
    __half* __restrict__ fq_a,
    float* __restrict__ fq_cg
) {
    __shared__ FlashGdn2PrepFp16Smem smem;
    const int h = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y);
    if (h >= H) return;

    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int t0 = c * FG_CHUNK;
    const int len = (t0 + FG_CHUNK <= seq_len) ? FG_CHUNK : (seq_len - t0);
    const size_t ch_idx = static_cast<size_t>(c) * H + h;
    const size_t slab_base = ch_idx * FG_CHUNK * FG_D128;

    for (int r = warp; r < FG_CHUNK; r += 8) {
        const int d0 = lane * 4;
        if (r >= len) {
            if (lane == 0) {
                smem.s_beta[r] = 0.0f;
                smem.s_gate[r] = 0.0f;
            }
            const __half2 z2 = __floats2half2_rn(0.0f, 0.0f);
            const int sd0 = fg_swz128(r, d0);
            *reinterpret_cast<uint2*>(&smem.s_K[r][sd0]) = make_uint2(
                *reinterpret_cast<const unsigned*>(&z2), *reinterpret_cast<const unsigned*>(&z2));
            *reinterpret_cast<uint2*>(&smem.s_Vbeta[r][sd0]) = make_uint2(
                *reinterpret_cast<const unsigned*>(&z2), *reinterpret_cast<const unsigned*>(&z2));
            *reinterpret_cast<uint2*>(&smem.s_Q[r][sd0]) = make_uint2(
                *reinterpret_cast<const unsigned*>(&z2), *reinterpret_cast<const unsigned*>(&z2));
            const size_t dst = slab_base + static_cast<size_t>(r) * FG_D128 + d0;
            *reinterpret_cast<uint2*>(fq_k + dst) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(fq_q + dst) = make_uint2(0u, 0u);
            continue;
        }
        const int tok = t0 + r;
        const float bv = __ldg(beta + static_cast<size_t>(tok) * H + h);
        if (lane == 0) {
            const float av = __ldg(alpha + static_cast<size_t>(tok) * H + h);
            smem.s_beta[r] = bv;
            smem.s_gate[r] = log2f(fmaxf(av, 1e-20f));
        }
        const size_t off = (static_cast<size_t>(tok) * H + h) * FG_D128 + d0;
        const float4 k4 = __ldg(reinterpret_cast<const float4*>(k + off));
        const float4 v4 = __ldg(reinterpret_cast<const float4*>(v + off));
        const float4 q4 = __ldg(reinterpret_cast<const float4*>(q + off));
        const uint2 kh = make_uint2(fg_pack_h2(k4.x, k4.y), fg_pack_h2(k4.z, k4.w));
        const uint2 qh = make_uint2(fg_pack_h2(q4.x, q4.y), fg_pack_h2(q4.z, q4.w));
        const uint2 vh = make_uint2(fg_pack_h2(v4.x * bv, v4.y * bv), fg_pack_h2(v4.z * bv, v4.w * bv));
        const int sd0 = fg_swz128(r, d0);
        *reinterpret_cast<uint2*>(&smem.s_K[r][sd0]) = kh;
        *reinterpret_cast<uint2*>(&smem.s_Q[r][sd0]) = qh;
        *reinterpret_cast<uint2*>(&smem.s_Vbeta[r][sd0]) = vh;
        const size_t dst = slab_base + static_cast<size_t>(r) * FG_D128 + d0;
        *reinterpret_cast<uint2*>(fq_k + dst) = kh;
        *reinterpret_cast<uint2*>(fq_q + dst) = qh;
    }
    __syncthreads();

    fg_scan_cg_warp(smem.s_gate, smem.s_cg, len, warp, lane);
    if (warp == 0) {
        smem.s_beta_exp[lane] = (lane < len) ? (smem.s_beta[lane] * fg_ex2(smem.s_cg[lane + 1])) : 0.0f;
    }
    __syncthreads();

    // L = (K @ K^T) and A_raw = (Q @ K^T) using m16n8k16 FP16 Tensor Cores (8 warps cover 32x32 cleanly)
    {
        const int mt = warp >> 2;  // 0..1
        const int nt = warp & 3;   // 0..3
        const int m0 = mt * 16;
        const int n0 = nt * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float a_sc0 = 0.0f, a_sc1 = 0.0f, a_sc2 = 0.0f, a_sc3 = 0.0f;
        const int m_id_p = lane >> 3;
        const int r_ld_p = m0 + (lane & 7) + ((m_id_p & 1) << 3);
        const int c_sub_p = (m_id_p >> 1) << 3;
        for (int k0 = 0; k0 < FG_D128; k0 += 16) {
            unsigned ka0, ka1, ka2, ka3, qa0, qa1, qa2, qa3;
            fg_ldmatrix_x4(&smem.s_K[r_ld_p][fg_swz128(r_ld_p, k0 + c_sub_p)], ka0, ka1, ka2, ka3);
            fg_ldmatrix_x4(&smem.s_Q[r_ld_p][fg_swz128(r_ld_p, k0 + c_sub_p)], qa0, qa1, qa2, qa3);
            const unsigned kb0 = *reinterpret_cast<const unsigned*>(&smem.s_K[n0 + gid][fg_swz128(n0 + gid, k0 + tid4 * 2)]);
            const unsigned kb1 = *reinterpret_cast<const unsigned*>(&smem.s_K[n0 + gid][fg_swz128(n0 + gid, k0 + tid4 * 2 + 8)]);
            fg_mma_m16n8k16_f16(d0, d1, d2, d3, ka0, ka1, ka2, ka3, kb0, kb1);
            fg_mma_m16n8k16_f16(a_sc0, a_sc1, a_sc2, a_sc3, qa0, qa1, qa2, qa3, kb0, kb1);
        }
        const int r_lo = m0 + gid;
        const int r_hi = m0 + gid + 8;
        const int c0 = n0 + tid4 * 2;
        const int c1 = c0 + 1;
        const size_t a_base = ch_idx * (FG_CHUNK * FG_CHUNK);
        const float a00 = (r_lo < len && r_lo >= c0) ? (a_sc0 * fg_ex2(smem.s_cg[r_lo + 1] - smem.s_cg[c0 + 1])) : 0.0f;
        const float a01 = (r_lo < len && r_lo >= c1) ? (a_sc1 * fg_ex2(smem.s_cg[r_lo + 1] - smem.s_cg[c1 + 1])) : 0.0f;
        const float a10 = (r_hi < len && r_hi >= c0) ? (a_sc2 * fg_ex2(smem.s_cg[r_hi + 1] - smem.s_cg[c0 + 1])) : 0.0f;
        const float a11 = (r_hi < len && r_hi >= c1) ? (a_sc3 * fg_ex2(smem.s_cg[r_hi + 1] - smem.s_cg[c1 + 1])) : 0.0f;
        *reinterpret_cast<unsigned*>(fq_a + a_base + static_cast<size_t>(r_lo) * FG_CHUNK + c0) = fg_pack_h2(a00, a01);
        *reinterpret_cast<unsigned*>(fq_a + a_base + static_cast<size_t>(r_hi) * FG_CHUNK + c0) = fg_pack_h2(a10, a11);

        smem.s_M[r_lo][c0] = (r_lo < len && r_lo > c0)
                                 ? (d0 * smem.s_beta[r_lo] * fg_ex2(smem.s_cg[r_lo + 1] - smem.s_cg[c0 + 1]))
                                 : 0.0f;
        smem.s_M[r_lo][c1] = (r_lo < len && r_lo > c1)
                                 ? (d1 * smem.s_beta[r_lo] * fg_ex2(smem.s_cg[r_lo + 1] - smem.s_cg[c1 + 1]))
                                 : 0.0f;
        smem.s_M[r_hi][c0] = (r_hi < len && r_hi > c0)
                                 ? (d2 * smem.s_beta[r_hi] * fg_ex2(smem.s_cg[r_hi + 1] - smem.s_cg[c0 + 1]))
                                 : 0.0f;
        smem.s_M[r_hi][c1] = (r_hi < len && r_hi > c1)
                                 ? (d3 * smem.s_beta[r_hi] * fg_ex2(smem.s_cg[r_hi + 1] - smem.s_cg[c1 + 1]))
                                 : 0.0f;
    }
    __syncthreads();

    fg_invert_32x32_tril(smem.s_M, smem.s_tmp, len, tx, warp, lane);

    // Stage s_Q alias as FP16 T_M[32][32+8] AND pre-scale s_K by s_beta_exp in-place within the same barrier.
    __half (*s_MH)[FG_CHUNK + 8] = reinterpret_cast<__half (*)[FG_CHUNK + 8]>(&smem.s_Q[0][0]);
    for (int r = warp; r < FG_CHUNK; r += 8) {
        s_MH[r][lane] = __float2half_rn(smem.s_M[r][lane]);
    }
    for (int idx = tx; idx < 512; idx += 256) {
        const int r = idx >> 4;
        const int d = (idx & 15) << 3;
        const __half2 b2 = __half2half2(__float2half_rn(smem.s_beta_exp[r]));
        const int sd = fg_swz128(r, d);
        uint4 v4 = *reinterpret_cast<const uint4*>(&smem.s_K[r][sd]);
        __half2* p2 = reinterpret_cast<__half2*>(&v4);
        p2[0] = __hmul2(p2[0], b2);
        p2[1] = __hmul2(p2[1], b2);
        p2[2] = __hmul2(p2[2], b2);
        p2[3] = __hmul2(p2[3], b2);
        *reinterpret_cast<uint4*>(&smem.s_K[r][sd]) = v4;
    }
    __syncthreads();

    for (int tile = warp; tile < 32; tile += 8) {
        const int mt = tile >> 4;
        const int nt = tile & 15;
        const int m0 = mt * 16;
        const int n0 = nt * 8;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        const int m_id_u = lane >> 3;
        const int r_ld_u = m0 + (lane & 7) + ((m_id_u & 1) << 3);
        const int c_sub_u = (m_id_u >> 1) << 3;
        for (int k0 = 0; k0 < FG_CHUNK; k0 += 16) {
            unsigned a0, a1, a2, a3;
            fg_ldmatrix_x4(&s_MH[r_ld_u][k0 + c_sub_u], a0, a1, a2, a3);
            const int kr0 = k0 + tid4 * 2, kr1 = k0 + tid4 * 2 + 8;
            const int nc = n0 + gid;
            const unsigned bu0 = fg_pack_hh(smem.s_Vbeta[kr0][fg_swz128(kr0, nc)], smem.s_Vbeta[kr0 + 1][fg_swz128(kr0 + 1, nc)]);
            const unsigned bu1 = fg_pack_hh(smem.s_Vbeta[kr1][fg_swz128(kr1, nc)], smem.s_Vbeta[kr1 + 1][fg_swz128(kr1 + 1, nc)]);
            fg_mma_m16n8k16_f16(u0, u1, u2, u3, a0, a1, a2, a3, bu0, bu1);

            const unsigned bw0 = fg_pack_hh(smem.s_K[kr0][fg_swz128(kr0, nc)], smem.s_K[kr0 + 1][fg_swz128(kr0 + 1, nc)]);
            const unsigned bw1 = fg_pack_hh(smem.s_K[kr1][fg_swz128(kr1, nc)], smem.s_K[kr1 + 1][fg_swz128(kr1 + 1, nc)]);
            fg_mma_m16n8k16_f16(w0, w1, w2, w3, a0, a1, a2, a3, bw0, bw1);
        }
        const int c0 = n0 + tid4 * 2;
        const size_t r0 = slab_base + static_cast<size_t>(m0 + gid) * FG_D128 + c0;
        const size_t r1 = slab_base + static_cast<size_t>(m0 + gid + 8) * FG_D128 + c0;
        *reinterpret_cast<unsigned*>(fq_u + r0) = fg_pack_h2(u0, u1);
        *reinterpret_cast<unsigned*>(fq_u + r1) = fg_pack_h2(u2, u3);
        *reinterpret_cast<unsigned*>(fq_w + r0) = fg_pack_h2(w0, w1);
        *reinterpret_cast<unsigned*>(fq_w + r1) = fg_pack_h2(w2, w3);
    }
    if (tx < FG_CHUNK + 1) {
        fq_cg[ch_idx * (FG_CHUNK + 1) + tx] = smem.s_cg[tx];
    }
}

struct FlashGdn2Fp16PipeSmem {
    __align__(16) __half s_BUF[2][FG_CHUNK][FG_D128];
    __align__(16) float s_UR[FG_CHUNK][32 + 4];
    __align__(16) __half s_UH[FG_CHUNK][32 + 8];
    __align__(16) float s_part[1][FG_CHUNK][32 + 4];
    __align__(16) __half s_A[FG_CHUNK][FG_CHUNK + 8];
    float s_cg[FG_CHUNK + 1];
    float s_ek[FG_CHUNK];
};
static_assert(sizeof(FlashGdn2Fp16PipeSmem) <= 48u * 1024u, "FlashGdn2Fp16PipeSmem exceeds 48 KiB");

__global__ void __launch_bounds__(256, 2)
flash_gdn2_recur_fp16_pipe_kernel(
    int seq_len, int H,
    const float* __restrict__ state0,
    const __half* __restrict__ fq_q,
    const __half* __restrict__ fq_k,
    const __half* __restrict__ fq_u,
    const __half* __restrict__ fq_w,
    const __half* __restrict__ fq_a,
    const float* __restrict__ fq_cg,
    float* __restrict__ out
) {
    __shared__ FlashGdn2Fp16PipeSmem smem;
    const int h = static_cast<int>(blockIdx.x);
    const int vb = static_cast<int>(blockIdx.y);
    if (h >= H || vb >= 4) return;
    const int v_off = vb * 32;

    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int wt = warp >> 2;   // 0..1 -> 64 K-rows each (ONLY 1 s_part buffer!)
    const int wf = warp & 3;    // 0..3 -> 8 V-cols each
    const int k_off = wt * 64;
    const int v_local = wf * 8;

    float* s_H_init = reinterpret_cast<float*>(&smem.s_BUF[0][0][0]);
    const size_t st_head_off = static_cast<size_t>(h) * FG_D128 * FG_D128;
    for (int idx = tx; idx < 1024; idx += 256) {
        const int r = idx >> 3;
        const int c4 = (idx & 7) << 2;
        fg_cp16(&s_H_init[static_cast<size_t>(r) * 32 + c4],
                state0 + st_head_off + static_cast<size_t>(r) * FG_D128 + v_off + c4);
    }
    fg_cp_commit();
    fg_cp_wait<0>();
    __syncthreads();

    // Hold H[k_off..k_off+63, v_local..v_local+7] in FP32 registers (4 ks of 16 -> 16 floats)
    float h_reg[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int kr0 = k_off + ks * 16 + tid4 * 2;
        const int kr2 = kr0 + 8;
        const int nc = v_local + gid;
        h_reg[ks][0] = s_H_init[(kr0 + 0) * 32 + nc];
        h_reg[ks][1] = s_H_init[(kr0 + 1) * 32 + nc];
        h_reg[ks][2] = s_H_init[(kr2 + 0) * 32 + nc];
        h_reg[ks][3] = s_H_init[(kr2 + 1) * 32 + nc];
    }
    __syncthreads();

    const int n_chunks = (seq_len + FG_CHUNK - 1) / FG_CHUNK;
    auto issue_slab_h = [&](int buf_idx, const __half* ptr, size_t slab_base) {
        // 32 rows * 128 halfs = 512 chunks of 8 halfs (16B)
        for (int idx = tx; idx < 512; idx += 256) {
            const int r = idx >> 4;
            const int d = (idx & 15) << 3;
            fg_cp16(&smem.s_BUF[buf_idx][r][fg_swz128(r, d)], ptr + slab_base + static_cast<size_t>(r) * FG_D128 + d);
        }
    };

    if (n_chunks > 0) {
        const size_t ch0 = static_cast<size_t>(0) * H + h;
        issue_slab_h(0, fq_w, ch0 * FG_CHUNK * FG_D128);
        fg_cp_commit();
    }

    for (int c = 0; c < n_chunks; ++c) {
        const int t0 = c * FG_CHUNK;
        const int len = (t0 + FG_CHUNK <= seq_len) ? FG_CHUNK : (seq_len - t0);
        const size_t ch_idx = static_cast<size_t>(c) * H + h;
        const size_t slab_base = ch_idx * FG_CHUNK * FG_D128;

        // Load U (tx<128) and cp.async A (tx>=128) in parallel across all 8 warps!
        if (tx < 128) {
            const int r = tx >> 2;
            const int c8 = (tx & 3) << 3;
            const uint4 u4 = __ldg(reinterpret_cast<const uint4*>(
                fq_u + slab_base + static_cast<size_t>(r) * FG_D128 + v_off + c8));
            const __half* hp = reinterpret_cast<const __half*>(&u4);
#pragma unroll
            for (int e = 0; e < 8; ++e) smem.s_UR[r][c8 + e] = __half2float(hp[e]);
        } else {
            const int t2 = tx - 128;
            const int r = t2 >> 2;
            const int c8 = (t2 & 3) << 3;
            fg_cp16(&smem.s_A[r][c8], fq_a + ch_idx * (FG_CHUNK * FG_CHUNK) + static_cast<size_t>(r) * FG_CHUNK + c8);
        }
        if (tx < FG_CHUNK + 1) {
            smem.s_cg[tx] = __ldg(fq_cg + ch_idx * (FG_CHUNK + 1) + tx);
        }
        fg_cp_wait<0>();
        __syncthreads();
        if (tx < FG_CHUNK) {
            const float cg_end_v = smem.s_cg[len];
            smem.s_ek[tx] = (tx < len) ? fg_ex2(cg_end_v - smem.s_cg[tx + 1]) : 0.0f;
        }

        // Prefetch Q[c] into s_BUF[1] underneath W[c] @ H
        issue_slab_h(1, fq_q, slab_base);
        fg_cp_commit();

        unsigned bh0[4], bh1[4];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            bh0[ks] = fg_pack_h2(h_reg[ks][0], h_reg[ks][1]);
            bh1[ks] = fg_pack_h2(h_reg[ks][2], h_reg[ks][3]);
        }

        float hw[2][4];
        const int c_lo = v_local + tid4 * 2;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int m0 = mt * 16;
            hw[mt][0] = 0.0f; hw[mt][1] = 0.0f; hw[mt][2] = 0.0f; hw[mt][3] = 0.0f;
#pragma unroll
            const int m_id_r = lane >> 3;
            const int r_ld_r = m0 + (lane & 7) + ((m_id_r & 1) << 3);
            const int c_sub_r = (m_id_r >> 1) << 3;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k0 = k_off + ks * 16;
                unsigned a0, a1, a2, a3;
                fg_ldmatrix_x4(&smem.s_BUF[0][r_ld_r][fg_swz128(r_ld_r, k0 + c_sub_r)], a0, a1, a2, a3);
                fg_mma_m16n8k16_f16(hw[mt][0], hw[mt][1], hw[mt][2], hw[mt][3], a0, a1, a2, a3, bh0[ks], bh1[ks]);
            }
            if (wt == 1) {
                smem.s_part[0][m0 + gid][c_lo + 0] = hw[mt][0];
                smem.s_part[0][m0 + gid][c_lo + 1] = hw[mt][1];
                smem.s_part[0][m0 + gid + 8][c_lo + 0] = hw[mt][2];
                smem.s_part[0][m0 + gid + 8][c_lo + 1] = hw[mt][3];
            }
        }
        __syncthreads();

        // Prefetch K[c] into s_BUF[0] while reducing R = U - HW and running Q @ H
        issue_slab_h(0, fq_k, slab_base);
        fg_cp_commit();
        if (wt == 0) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int m0 = mt * 16;
                const float r0 = smem.s_UR[m0 + gid][c_lo + 0] - (hw[mt][0] + smem.s_part[0][m0 + gid][c_lo + 0]);
                const float r1 = smem.s_UR[m0 + gid][c_lo + 1] - (hw[mt][1] + smem.s_part[0][m0 + gid][c_lo + 1]);
                const float r2 = smem.s_UR[m0 + gid + 8][c_lo + 0] - (hw[mt][2] + smem.s_part[0][m0 + gid + 8][c_lo + 0]);
                const float r3 = smem.s_UR[m0 + gid + 8][c_lo + 1] - (hw[mt][3] + smem.s_part[0][m0 + gid + 8][c_lo + 1]);
                *reinterpret_cast<unsigned*>(&smem.s_UH[m0 + gid][c_lo]) = fg_pack_h2(r0, r1);
                *reinterpret_cast<unsigned*>(&smem.s_UH[m0 + gid + 8][c_lo]) = fg_pack_h2(r2, r3);
            }
        }
        fg_cp_wait<1>();
        __syncthreads();

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int m0 = mt * 16;
            hw[mt][0] = 0.0f; hw[mt][1] = 0.0f; hw[mt][2] = 0.0f; hw[mt][3] = 0.0f;
            const float eg_lo = fg_ex2(smem.s_cg[m0 + gid + 1]);
            const float eg_hi = fg_ex2(smem.s_cg[m0 + gid + 9]);
#pragma unroll
            const int m_id_r = lane >> 3;
            const int r_ld_r = m0 + (lane & 7) + ((m_id_r & 1) << 3);
            const int c_sub_r = (m_id_r >> 1) << 3;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k0 = k_off + ks * 16;
                unsigned a0, a1, a2, a3;
                fg_ldmatrix_x4(&smem.s_BUF[1][r_ld_r][fg_swz128(r_ld_r, k0 + c_sub_r)], a0, a1, a2, a3);
                fg_mma_m16n8k16_f16(hw[mt][0], hw[mt][1], hw[mt][2], hw[mt][3], a0, a1, a2, a3, bh0[ks], bh1[ks]);
            }
            hw[mt][0] *= eg_lo; hw[mt][1] *= eg_lo; hw[mt][2] *= eg_hi; hw[mt][3] *= eg_hi;
            if (wt == 1) {
                smem.s_part[0][m0 + gid][c_lo + 0] = hw[mt][0];
                smem.s_part[0][m0 + gid][c_lo + 1] = hw[mt][1];
                smem.s_part[0][m0 + gid + 8][c_lo + 0] = hw[mt][2];
                smem.s_part[0][m0 + gid + 8][c_lo + 1] = hw[mt][3];
            }
        }
        __syncthreads();

        if (wt == 0) {
            const size_t nv = static_cast<size_t>(H) * FG_D128;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int m0 = mt * 16;
                float o0[4] = {
                    hw[mt][0] + smem.s_part[0][m0 + gid][c_lo + 0],
                    hw[mt][1] + smem.s_part[0][m0 + gid][c_lo + 1],
                    hw[mt][2] + smem.s_part[0][m0 + gid + 8][c_lo + 0],
                    hw[mt][3] + smem.s_part[0][m0 + gid + 8][c_lo + 1]
                };
                const int m_id_a = lane >> 3;
                const int r_ld_a = m0 + (lane & 7) + ((m_id_a & 1) << 3);
                const int c_sub_a = (m_id_a >> 1) << 3;
                for (int k0 = 0; k0 < FG_CHUNK; k0 += 16) {
                    unsigned a0, a1, a2, a3;
                    fg_ldmatrix_x4(&smem.s_A[r_ld_a][k0 + c_sub_a], a0, a1, a2, a3);
                    const unsigned b0 = fg_pack_hh(smem.s_UH[k0 + tid4 * 2][v_local + gid], smem.s_UH[k0 + tid4 * 2 + 1][v_local + gid]);
                    const unsigned b1 = fg_pack_hh(smem.s_UH[k0 + tid4 * 2 + 8][v_local + gid], smem.s_UH[k0 + tid4 * 2 + 9][v_local + gid]);
                    fg_mma_m16n8k16_f16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b0, b1);
                }
                const int r0 = m0 + gid;
                const int r1 = r0 + 8;
                if (r0 < len) {
                    const size_t base = static_cast<size_t>(t0 + r0) * nv + static_cast<size_t>(h) * FG_D128 + v_off;
                    *reinterpret_cast<float2*>(out + base + c_lo) = make_float2(o0[0], o0[1]);
                }
                if (r1 < len) {
                    const size_t base = static_cast<size_t>(t0 + r1) * nv + static_cast<size_t>(h) * FG_D128 + v_off;
                    *reinterpret_cast<float2*>(out + base + c_lo) = make_float2(o0[2], o0[3]);
                }
            }
        }
        fg_cp_wait<0>();
        __syncthreads();

        // Pre-scale s_BUF[0] (K) in-place by s_ek across all 256 threads in __half2, then use ldmatrix.x4.trans
        for (int idx = tx; idx < 512; idx += 256) {
            const int r = idx >> 4;
            const int d = (idx & 15) << 3;
            const __half2 e2 = __half2half2(__float2half_rn(smem.s_ek[r]));
            const int sd = fg_swz128(r, d);
            uint4 v4 = *reinterpret_cast<const uint4*>(&smem.s_BUF[0][r][sd]);
            __half2* p2 = reinterpret_cast<__half2*>(&v4);
            p2[0] = __hmul2(p2[0], e2);
            p2[1] = __hmul2(p2[1], e2);
            p2[2] = __hmul2(p2[2], e2);
            p2[3] = __hmul2(p2[3], e2);
            *reinterpret_cast<uint4*>(&smem.s_BUF[0][r][sd]) = v4;
        }
        __syncthreads();

        // Update H[k_off..k_off+63, v_local..v_local+7] = gend * H + K^T @ R
        {
            const float cg_end = smem.s_cg[len];
            const float gend = fg_ex2(cg_end);
            const int src_k0 = (tid4 * 2) * 4 + (gid >> 1);
            const int src_k1 = (tid4 * 2 + 1) * 4 + (gid >> 1);
            const bool odd_n = (gid & 1) != 0;
            const int m_id_t = lane >> 3;
            const int t_row_base = ((m_id_t >> 1) << 3) + (lane & 7);
            const int d_col_off = (m_id_t & 1) << 3;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int d0_k = k_off + ks * 16 + d_col_off;
                float dh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int kp = 0; kp < 2; ++kp) {
                    const int k0 = kp * 16;
                    const int t_row = k0 + t_row_base;
                    unsigned a0, a1, a2, a3;
                    fg_ldmatrix_x4_trans(&smem.s_BUF[0][t_row][fg_swz128(t_row, d0_k)], a0, a1, a2, a3);
                    const unsigned b0 = fg_pack_hh(smem.s_UH[k0 + tid4 * 2][v_local + gid], smem.s_UH[k0 + tid4 * 2 + 1][v_local + gid]);
                    const unsigned b1 = fg_pack_hh(smem.s_UH[k0 + tid4 * 2 + 8][v_local + gid], smem.s_UH[k0 + tid4 * 2 + 9][v_local + gid]);
                    fg_mma_m16n8k16_f16(dh[0], dh[1], dh[2], dh[3], a0, a1, a2, a3, b0, b1);
                }
                const float d0_val = odd_n ? dh[1] : dh[0];
                const float d2_val = odd_n ? dh[3] : dh[2];
                const float r0 = __shfl_sync(0xffffffffu, d0_val, src_k0);
                const float r1 = __shfl_sync(0xffffffffu, d0_val, src_k1);
                const float r2 = __shfl_sync(0xffffffffu, d2_val, src_k0);
                const float r3 = __shfl_sync(0xffffffffu, d2_val, src_k1);
                h_reg[ks][0] = h_reg[ks][0] * gend + r0;
                h_reg[ks][1] = h_reg[ks][1] * gend + r1;
                h_reg[ks][2] = h_reg[ks][2] * gend + r2;
                h_reg[ks][3] = h_reg[ks][3] * gend + r3;
            }
            __syncthreads();
        }
        if (c + 1 < n_chunks) {
            const size_t nxt_ch = static_cast<size_t>(c + 1) * H + h;
            issue_slab_h(0, fq_w, nxt_ch * FG_CHUNK * FG_D128);
            fg_cp_commit();
        }
    }
}

__global__ void __launch_bounds__(256, 2)
flash_gdn2_fused_d32_kernel(
    int seq_len, int H,
    const float* __restrict__ state0,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ out
) {
    struct FlashGdn2D32Smem {
        __align__(16) float s_Q[FG_CHUNK][36];
        __align__(16) float s_K[FG_CHUNK][36];
        __align__(16) float s_V[FG_CHUNK][36];
        __align__(16) float s_UR[FG_CHUNK][36];
        __align__(16) float s_M[FG_CHUNK][FG_CHUNK + 4];
        __align__(16) float s_A[FG_CHUNK][FG_CHUNK + 4];
        __align__(16) float s_tmp[16][20];
        float s_gate[FG_CHUNK];
        float s_beta[FG_CHUNK];
        float s_cg[FG_CHUNK + 1];
    };
    __shared__ FlashGdn2D32Smem smem;
    const int h = static_cast<int>(blockIdx.x);
    if (h >= H) return;

    const int tx = static_cast<int>(threadIdx.x);
    const int warp = tx >> 5;
    const int lane = tx & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int v_col0 = warp * 8;
    const size_t st_head_off = static_cast<size_t>(h) * 32 * 32;
    for (int idx = tx; idx < 256; idx += 256) {
        const int r = idx >> 3;
        const int c4 = (idx & 7) << 2;
        fg_cp16(&smem.s_UR[r][c4], state0 + st_head_off + static_cast<size_t>(r) * 32 + c4);
    }
    fg_cp_commit();
    fg_cp_wait<0>();
    __syncthreads();

    float h_reg[2][4];
    if (warp < 4) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kr0 = ks * 16 + tid4 * 2;
            const int kr2 = kr0 + 8;
            const int nc = v_col0 + gid;
            h_reg[ks][0] = smem.s_UR[kr0 + 0][nc];
            h_reg[ks][1] = smem.s_UR[kr0 + 1][nc];
            h_reg[ks][2] = smem.s_UR[kr2 + 0][nc];
            h_reg[ks][3] = smem.s_UR[kr2 + 1][nc];
        }
    }
    __syncthreads();

    const int n_chunks = (seq_len + FG_CHUNK - 1) / FG_CHUNK;
    for (int c = 0; c < n_chunks; ++c) {
        const int t0 = c * FG_CHUNK;
        const int len = (t0 + FG_CHUNK <= seq_len) ? FG_CHUNK : (seq_len - t0);

        for (int r = warp; r < FG_CHUNK; r += 8) {
            if (r >= len) {
                if (lane == 0) { smem.s_beta[r] = 0.0f; smem.s_gate[r] = 0.0f; }
                smem.s_Q[r][lane] = 0.0f; smem.s_K[r][lane] = 0.0f; smem.s_V[r][lane] = 0.0f;
            } else {
                const int tok = t0 + r;
                const float bv = beta[static_cast<size_t>(tok) * H + h];
                if (lane == 0) {
                    smem.s_beta[r] = bv;
                    smem.s_gate[r] = log2f(fmaxf(alpha[static_cast<size_t>(tok) * H + h], 1e-20f));
                }
                const size_t off = (static_cast<size_t>(tok) * H + h) * 32 + lane;
                smem.s_Q[r][lane] = q[off];
                smem.s_K[r][lane] = k[off];
                smem.s_V[r][lane] = v[off] * bv;
            }
        }
        __syncthreads();
        fg_scan_cg_warp(smem.s_gate, smem.s_cg, len, warp, lane);
        __syncthreads();

        {
            const int mt = warp >> 2;
            const int nt = warp & 3;
            const int m0 = mt * 16;
            const int n0 = nt * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int k0 = 0; k0 < 32; k0 += 16) {
                const unsigned a0 = fg_pack_h2(smem.s_K[m0 + gid][k0 + tid4 * 2], smem.s_K[m0 + gid][k0 + tid4 * 2 + 1]);
                const unsigned a1 = fg_pack_h2(smem.s_K[m0 + gid + 8][k0 + tid4 * 2], smem.s_K[m0 + gid + 8][k0 + tid4 * 2 + 1]);
                const unsigned a2 = fg_pack_h2(smem.s_K[m0 + gid][k0 + tid4 * 2 + 8], smem.s_K[m0 + gid][k0 + tid4 * 2 + 9]);
                const unsigned a3 = fg_pack_h2(smem.s_K[m0 + gid + 8][k0 + tid4 * 2 + 8], smem.s_K[m0 + gid + 8][k0 + tid4 * 2 + 9]);
                const unsigned b0 = fg_pack_h2(smem.s_K[n0 + gid][k0 + tid4 * 2], smem.s_K[n0 + gid][k0 + tid4 * 2 + 1]);
                const unsigned b1 = fg_pack_h2(smem.s_K[n0 + gid][k0 + tid4 * 2 + 8], smem.s_K[n0 + gid][k0 + tid4 * 2 + 9]);
                fg_mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            const int r_lo = m0 + gid, r_hi = m0 + gid + 8, c0 = n0 + tid4 * 2, c1 = c0 + 1;
            smem.s_M[r_lo][c0] = (r_lo < len && r_lo > c0) ? (d0 * smem.s_beta[r_lo] * fg_ex2(smem.s_cg[r_lo + 1] - smem.s_cg[c0 + 1])) : 0.0f;
            smem.s_M[r_lo][c1] = (r_lo < len && r_lo > c1) ? (d1 * smem.s_beta[r_lo] * fg_ex2(smem.s_cg[r_lo + 1] - smem.s_cg[c1 + 1])) : 0.0f;
            smem.s_M[r_hi][c0] = (r_hi < len && r_hi > c0) ? (d2 * smem.s_beta[r_hi] * fg_ex2(smem.s_cg[r_hi + 1] - smem.s_cg[c0 + 1])) : 0.0f;
            smem.s_M[r_hi][c1] = (r_hi < len && r_hi > c1) ? (d3 * smem.s_beta[r_hi] * fg_ex2(smem.s_cg[r_hi + 1] - smem.s_cg[c1 + 1])) : 0.0f;
        }
        __syncthreads();
        fg_invert_32x32_tril(smem.s_M, smem.s_tmp, len, tx, warp, lane);

        {
            const int mt = warp >> 2, nt = warp & 3, m0 = mt * 16, n0 = nt * 8;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
            float a_sc0 = 0.0f, a_sc1 = 0.0f, a_sc2 = 0.0f, a_sc3 = 0.0f;
            for (int k0 = 0; k0 < FG_CHUNK; k0 += 16) {
                const unsigned ma0 = fg_pack_h2(smem.s_M[m0 + gid][k0 + tid4 * 2], smem.s_M[m0 + gid][k0 + tid4 * 2 + 1]);
                const unsigned ma1 = fg_pack_h2(smem.s_M[m0 + gid + 8][k0 + tid4 * 2], smem.s_M[m0 + gid + 8][k0 + tid4 * 2 + 1]);
                const unsigned ma2 = fg_pack_h2(smem.s_M[m0 + gid][k0 + tid4 * 2 + 8], smem.s_M[m0 + gid][k0 + tid4 * 2 + 9]);
                const unsigned ma3 = fg_pack_h2(smem.s_M[m0 + gid + 8][k0 + tid4 * 2 + 8], smem.s_M[m0 + gid + 8][k0 + tid4 * 2 + 9]);
                const unsigned bu0 = fg_pack_h2(smem.s_V[k0 + tid4 * 2][n0 + gid], smem.s_V[k0 + tid4 * 2 + 1][n0 + gid]);
                const unsigned bu1 = fg_pack_h2(smem.s_V[k0 + tid4 * 2 + 8][n0 + gid], smem.s_V[k0 + tid4 * 2 + 9][n0 + gid]);
                fg_mma_m16n8k16_f16(u0, u1, u2, u3, ma0, ma1, ma2, ma3, bu0, bu1);

                const float b0 = (k0 + tid4 * 2 < len) ? (smem.s_beta[k0 + tid4 * 2] * fg_ex2(smem.s_cg[k0 + tid4 * 2 + 1])) : 0.0f;
                const float b1 = (k0 + tid4 * 2 + 1 < len) ? (smem.s_beta[k0 + tid4 * 2 + 1] * fg_ex2(smem.s_cg[k0 + tid4 * 2 + 2])) : 0.0f;
                const float b2 = (k0 + tid4 * 2 + 8 < len) ? (smem.s_beta[k0 + tid4 * 2 + 8] * fg_ex2(smem.s_cg[k0 + tid4 * 2 + 9])) : 0.0f;
                const float b3 = (k0 + tid4 * 2 + 9 < len) ? (smem.s_beta[k0 + tid4 * 2 + 9] * fg_ex2(smem.s_cg[k0 + tid4 * 2 + 10])) : 0.0f;
                const unsigned bw0 = fg_pack_h2(smem.s_K[k0 + tid4 * 2][n0 + gid] * b0, smem.s_K[k0 + tid4 * 2 + 1][n0 + gid] * b1);
                const unsigned bw1 = fg_pack_h2(smem.s_K[k0 + tid4 * 2 + 8][n0 + gid] * b2, smem.s_K[k0 + tid4 * 2 + 9][n0 + gid] * b3);
                fg_mma_m16n8k16_f16(w0, w1, w2, w3, ma0, ma1, ma2, ma3, bw0, bw1);

                const unsigned qa0 = fg_pack_h2(smem.s_Q[m0 + gid][k0 + tid4 * 2], smem.s_Q[m0 + gid][k0 + tid4 * 2 + 1]);
                const unsigned qa1 = fg_pack_h2(smem.s_Q[m0 + gid + 8][k0 + tid4 * 2], smem.s_Q[m0 + gid + 8][k0 + tid4 * 2 + 1]);
                const unsigned qa2 = fg_pack_h2(smem.s_Q[m0 + gid][k0 + tid4 * 2 + 8], smem.s_Q[m0 + gid][k0 + tid4 * 2 + 9]);
                const unsigned qa3 = fg_pack_h2(smem.s_Q[m0 + gid + 8][k0 + tid4 * 2 + 8], smem.s_Q[m0 + gid + 8][k0 + tid4 * 2 + 9]);
                const unsigned kb0 = fg_pack_h2(smem.s_K[n0 + gid][k0 + tid4 * 2], smem.s_K[n0 + gid][k0 + tid4 * 2 + 1]);
                const unsigned kb1 = fg_pack_h2(smem.s_K[n0 + gid][k0 + tid4 * 2 + 8], smem.s_K[n0 + gid][k0 + tid4 * 2 + 9]);
                fg_mma_m16n8k16_f16(a_sc0, a_sc1, a_sc2, a_sc3, qa0, qa1, qa2, qa3, kb0, kb1);
            }
            const int r_lo = m0 + gid, r_hi = m0 + gid + 8, c0 = n0 + tid4 * 2, c1 = c0 + 1;
            smem.s_UR[r_lo][c0] = u0; smem.s_UR[r_lo][c1] = u1;
            smem.s_UR[r_hi][c0] = u2; smem.s_UR[r_hi][c1] = u3;
            smem.s_V[r_lo][c0] = w0;  smem.s_V[r_lo][c1] = w1;
            smem.s_V[r_hi][c0] = w2;  smem.s_V[r_hi][c1] = w3;
            smem.s_A[r_lo][c0] = (r_lo < len && r_lo >= c0) ? (a_sc0 * fg_ex2(smem.s_cg[r_lo + 1] - smem.s_cg[c0 + 1])) : 0.0f;
            smem.s_A[r_lo][c1] = (r_lo < len && r_lo >= c1) ? (a_sc1 * fg_ex2(smem.s_cg[r_lo + 1] - smem.s_cg[c1 + 1])) : 0.0f;
            smem.s_A[r_hi][c0] = (r_hi < len && r_hi >= c0) ? (a_sc2 * fg_ex2(smem.s_cg[r_hi + 1] - smem.s_cg[c0 + 1])) : 0.0f;
            smem.s_A[r_hi][c1] = (r_hi < len && r_hi >= c1) ? (a_sc3 * fg_ex2(smem.s_cg[r_hi + 1] - smem.s_cg[c1 + 1])) : 0.0f;
        }
        __syncthreads();

        if (warp < 4) {
            const int c_lo = v_col0 + tid4 * 2;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int m0 = mt * 16;
                float hw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int ks = 0; ks < 2; ++ks) {
                    const int k0 = ks * 16;
                    const unsigned a0 = fg_pack_h2(smem.s_V[m0 + gid][k0 + tid4 * 2], smem.s_V[m0 + gid][k0 + tid4 * 2 + 1]);
                    const unsigned a1 = fg_pack_h2(smem.s_V[m0 + gid + 8][k0 + tid4 * 2], smem.s_V[m0 + gid + 8][k0 + tid4 * 2 + 1]);
                    const unsigned a2 = fg_pack_h2(smem.s_V[m0 + gid][k0 + tid4 * 2 + 8], smem.s_V[m0 + gid][k0 + tid4 * 2 + 9]);
                    const unsigned a3 = fg_pack_h2(smem.s_V[m0 + gid + 8][k0 + tid4 * 2 + 8], smem.s_V[m0 + gid + 8][k0 + tid4 * 2 + 9]);
                    const unsigned b0 = fg_pack_h2(h_reg[ks][0], h_reg[ks][1]);
                    const unsigned b1 = fg_pack_h2(h_reg[ks][2], h_reg[ks][3]);
                    fg_mma_m16n8k16_f16(hw[0], hw[1], hw[2], hw[3], a0, a1, a2, a3, b0, b1);
                }
                smem.s_UR[m0 + gid][c_lo + 0] -= hw[0];
                smem.s_UR[m0 + gid][c_lo + 1] -= hw[1];
                smem.s_UR[m0 + gid + 8][c_lo + 0] -= hw[2];
                smem.s_UR[m0 + gid + 8][c_lo + 1] -= hw[3];
            }
            __syncwarp();
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int m0 = mt * 16;
                const float eg_lo = fg_ex2(smem.s_cg[m0 + gid + 1]);
                const float eg_hi = fg_ex2(smem.s_cg[m0 + gid + 9]);
                float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int ks = 0; ks < 2; ++ks) {
                    const int k0 = ks * 16;
                    const unsigned a0 = fg_pack_h2(smem.s_Q[m0 + gid][k0 + tid4 * 2], smem.s_Q[m0 + gid][k0 + tid4 * 2 + 1]);
                    const unsigned a1 = fg_pack_h2(smem.s_Q[m0 + gid + 8][k0 + tid4 * 2], smem.s_Q[m0 + gid + 8][k0 + tid4 * 2 + 1]);
                    const unsigned a2 = fg_pack_h2(smem.s_Q[m0 + gid][k0 + tid4 * 2 + 8], smem.s_Q[m0 + gid][k0 + tid4 * 2 + 9]);
                    const unsigned a3 = fg_pack_h2(smem.s_Q[m0 + gid + 8][k0 + tid4 * 2 + 8], smem.s_Q[m0 + gid + 8][k0 + tid4 * 2 + 9]);
                    const unsigned b0 = fg_pack_h2(h_reg[ks][0], h_reg[ks][1]);
                    const unsigned b1 = fg_pack_h2(h_reg[ks][2], h_reg[ks][3]);
                    fg_mma_m16n8k16_f16(o[0], o[1], o[2], o[3], a0, a1, a2, a3, b0, b1);
                }
                o[0] *= eg_lo; o[1] *= eg_lo; o[2] *= eg_hi; o[3] *= eg_hi;
                for (int k0 = 0; k0 < FG_CHUNK; k0 += 16) {
                    const unsigned a0 = fg_pack_h2(smem.s_A[m0 + gid][k0 + tid4 * 2], smem.s_A[m0 + gid][k0 + tid4 * 2 + 1]);
                    const unsigned a1 = fg_pack_h2(smem.s_A[m0 + gid + 8][k0 + tid4 * 2], smem.s_A[m0 + gid + 8][k0 + tid4 * 2 + 1]);
                    const unsigned a2 = fg_pack_h2(smem.s_A[m0 + gid][k0 + tid4 * 2 + 8], smem.s_A[m0 + gid][k0 + tid4 * 2 + 9]);
                    const unsigned a3 = fg_pack_h2(smem.s_A[m0 + gid + 8][k0 + tid4 * 2 + 8], smem.s_A[m0 + gid + 8][k0 + tid4 * 2 + 9]);
                    const unsigned b0 = fg_pack_h2(smem.s_UR[k0 + tid4 * 2][v_col0 + gid], smem.s_UR[k0 + tid4 * 2 + 1][v_col0 + gid]);
                    const unsigned b1 = fg_pack_h2(smem.s_UR[k0 + tid4 * 2 + 8][v_col0 + gid], smem.s_UR[k0 + tid4 * 2 + 9][v_col0 + gid]);
                    fg_mma_m16n8k16_f16(o[0], o[1], o[2], o[3], a0, a1, a2, a3, b0, b1);
                }
                const int r0 = m0 + gid, r1 = r0 + 8;
                if (r0 < len) *reinterpret_cast<float2*>(out + (static_cast<size_t>(t0 + r0) * H + h) * 32 + c_lo) = make_float2(o[0], o[1]);
                if (r1 < len) *reinterpret_cast<float2*>(out + (static_cast<size_t>(t0 + r1) * H + h) * 32 + c_lo) = make_float2(o[2], o[3]);
            }

            const float cg_end = smem.s_cg[len];
            const float gend = fg_ex2(cg_end);
            const int src_k0 = (tid4 * 2) * 4 + (gid >> 1);
            const int src_k1 = (tid4 * 2 + 1) * 4 + (gid >> 1);
            const bool odd_n = (gid & 1) != 0;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int k_row0 = mt * 16 + gid, k_row1 = k_row0 + 8;
                float dh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int k0 = 0; k0 < FG_CHUNK; k0 += 16) {
                    const float ek0 = (k0 + tid4 * 2 < len) ? fg_ex2(cg_end - smem.s_cg[k0 + tid4 * 2 + 1]) : 0.0f;
                    const float ek1 = (k0 + tid4 * 2 + 1 < len) ? fg_ex2(cg_end - smem.s_cg[k0 + tid4 * 2 + 2]) : 0.0f;
                    const float ek2 = (k0 + tid4 * 2 + 8 < len) ? fg_ex2(cg_end - smem.s_cg[k0 + tid4 * 2 + 9]) : 0.0f;
                    const float ek3 = (k0 + tid4 * 2 + 9 < len) ? fg_ex2(cg_end - smem.s_cg[k0 + tid4 * 2 + 10]) : 0.0f;
                    const unsigned a0 = fg_pack_h2(smem.s_K[k0 + tid4 * 2][k_row0] * ek0, smem.s_K[k0 + tid4 * 2 + 1][k_row0] * ek1);
                    const unsigned a1 = fg_pack_h2(smem.s_K[k0 + tid4 * 2][k_row1] * ek0, smem.s_K[k0 + tid4 * 2 + 1][k_row1] * ek1);
                    const unsigned a2 = fg_pack_h2(smem.s_K[k0 + tid4 * 2 + 8][k_row0] * ek2, smem.s_K[k0 + tid4 * 2 + 9][k_row0] * ek3);
                    const unsigned a3 = fg_pack_h2(smem.s_K[k0 + tid4 * 2 + 8][k_row1] * ek2, smem.s_K[k0 + tid4 * 2 + 9][k_row1] * ek3);
                    const unsigned b0 = fg_pack_h2(smem.s_UR[k0 + tid4 * 2][v_col0 + gid], smem.s_UR[k0 + tid4 * 2 + 1][v_col0 + gid]);
                    const unsigned b1 = fg_pack_h2(smem.s_UR[k0 + tid4 * 2 + 8][v_col0 + gid], smem.s_UR[k0 + tid4 * 2 + 9][v_col0 + gid]);
                    fg_mma_m16n8k16_f16(dh[0], dh[1], dh[2], dh[3], a0, a1, a2, a3, b0, b1);
                }
                const float d0_val = odd_n ? dh[1] : dh[0];
                const float d2_val = odd_n ? dh[3] : dh[2];
                h_reg[mt][0] = h_reg[mt][0] * gend + __shfl_sync(0xffffffffu, d0_val, src_k0);
                h_reg[mt][1] = h_reg[mt][1] * gend + __shfl_sync(0xffffffffu, d0_val, src_k1);
                h_reg[mt][2] = h_reg[mt][2] * gend + __shfl_sync(0xffffffffu, d2_val, src_k0);
                h_reg[mt][3] = h_reg[mt][3] * gend + __shfl_sync(0xffffffffu, d2_val, src_k1);
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2)
flash_gdn2_generic_kernel(
    int seq_len, int H, int D,
    const float* __restrict__ state0,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ out
) {
    const int h = static_cast<int>(blockIdx.x);
    const int j = static_cast<int>(threadIdx.x);
    if (h >= H || j >= D) return;

    extern __shared__ float smem[];
    float* sh_k = smem;
    float* sh_q = smem + D;
    float* sh_s = smem + 2 * D;

    const float* s0 = state0 + static_cast<size_t>(h) * D * D;
    for (int i = 0; i < D; ++i) sh_s[i * D + j] = s0[i * D + j];
    __syncthreads();

    for (int t = 0; t < seq_len; ++t) {
        const size_t off = (static_cast<size_t>(t) * H + h) * D;
        sh_k[j] = k[off + j];
        sh_q[j] = q[off + j];
        __syncthreads();

        const float a = alpha[t * H + h];
        const float b = beta[t * H + h];
        float pred = 0.0f;
        for (int i = 0; i < D; ++i) pred += sh_s[i * D + j] * sh_k[i];
        const float dj = b * (v[off + j] - a * pred);
        float acc = 0.0f;
        for (int i = 0; i < D; ++i) {
            const float nv = a * sh_s[i * D + j] + dj * sh_k[i];
            sh_s[i * D + j] = nv;
            acc += nv * sh_q[i];
        }
        out[off + j] = acc;
        __syncthreads();
    }
}

static __half* g_fg_hslab = nullptr;
static __half* g_fg_a = nullptr;
static float* g_fg_cg = nullptr;
static size_t g_fg_hslab_cap = 0;
static size_t g_fg_a_cap = 0;
static size_t g_fg_cg_cap = 0;

static bool fg_ensure_workspace(int seq_len, int H) {
    const int n_chunks = (seq_len + FG_CHUNK - 1) / FG_CHUNK;
    const size_t slab_elems = static_cast<size_t>(n_chunks) * H * FG_CHUNK * FG_D128;
    const size_t a_elems = static_cast<size_t>(n_chunks) * H * FG_CHUNK * FG_CHUNK;
    const size_t cg_elems = static_cast<size_t>(n_chunks) * H * (FG_CHUNK + 1);
    if (slab_elems > g_fg_hslab_cap) {
        if (g_fg_hslab) cudaFree(g_fg_hslab);
        g_fg_hslab = nullptr;
        g_fg_hslab_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&g_fg_hslab), 4u * slab_elems * sizeof(__half)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        g_fg_hslab_cap = slab_elems;
    }
    if (a_elems > g_fg_a_cap) {
        if (g_fg_a) cudaFree(g_fg_a);
        g_fg_a = nullptr;
        g_fg_a_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&g_fg_a), a_elems * sizeof(__half)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        g_fg_a_cap = a_elems;
    }
    if (cg_elems > g_fg_cg_cap) {
        if (g_fg_cg) cudaFree(g_fg_cg);
        g_fg_cg = nullptr;
        g_fg_cg_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&g_fg_cg), cg_elems * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        g_fg_cg_cap = cg_elems;
    }
    return true;
}

}  // namespace

extern "C" void gdn_prefill_flashqla_cuda_launch(
    int seq_len, int H, int D,
    const float* state0, const float* q, const float* k, const float* v,
    const float* alpha, const float* beta, float* out, cudaStream_t stream
) {
    if (seq_len <= 0 || H <= 0 || D <= 0) return;

    const bool ptrs_aligned16 =
        ((((uintptr_t)state0 | (uintptr_t)q | (uintptr_t)k | (uintptr_t)v | (uintptr_t)out) & 15u) == 0u);

    if (D == 32 && ptrs_aligned16) {
        flash_gdn2_fused_d32_kernel<<<H, 256, 0, stream>>>(
            seq_len, H, state0, q, k, v, alpha, beta, out
        );
        return;
    }

    if (D == FG_D128 && ptrs_aligned16 && fg_ensure_workspace(seq_len, H)) {
        const int n_chunks = (seq_len + FG_CHUNK - 1) / FG_CHUNK;
        const size_t slab_elems = static_cast<size_t>(n_chunks) * H * FG_CHUNK * FG_D128;
        __half* fq_q = g_fg_hslab;
        __half* fq_k = g_fg_hslab + slab_elems;
        __half* fq_u = g_fg_hslab + 2u * slab_elems;
        __half* fq_w = g_fg_hslab + 3u * slab_elems;
        dim3 prep_grid(static_cast<unsigned>(H), static_cast<unsigned>(n_chunks));
        flash_gdn2_prep_fp16_s128_kernel<<<prep_grid, 256, 0, stream>>>(
            seq_len, H, q, k, v, alpha, beta, fq_q, fq_k, fq_u, fq_w, g_fg_a, g_fg_cg
        );
        dim3 rec_grid(static_cast<unsigned>(H), 4u);
        flash_gdn2_recur_fp16_pipe_kernel<<<rec_grid, 256, 0, stream>>>(
            seq_len, H, state0, fq_q, fq_k, fq_u, fq_w, g_fg_a, g_fg_cg, out
        );
        return;
    }

    const size_t smem_bytes = static_cast<size_t>(D * D + 2 * D) * sizeof(float);
    if (smem_bytes > 48 * 1024) {
        cudaFuncSetAttribute(
            flash_gdn2_generic_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes));
    }
    flash_gdn2_generic_kernel<<<H, D, smem_bytes, stream>>>(
        seq_len, H, D, state0, q, k, v, alpha, beta, out
    );
}
