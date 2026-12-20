// D128 preparation kernel with the recurrent key decay materialized ONCE.
// The champion wrote the raw fp16 K slab to global and every V-slice recurrence
// CTA re-applied the carry decay to it later; here the prep kernel writes the
// decayed slab right after the gate prefix scan. The half conversion
// (__float2half_rn of the FP32 carry factor) and the __half2 multiply bits
// reproduce the champion's recurrence-side scaling exactly, while shared K
// stays raw for the triangular L / A work.
#pragma once

#include "gdn_common.cuh"

namespace {

struct GdnKsPrepSmem {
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
static_assert(sizeof(GdnKsPrepSmem) <= 48u * 1024u, "GdnKsPrepSmem exceeds 48 KiB");

__global__ void __launch_bounds__(256, 2)
gdn_ks_prep_d128_kernel(
    int seq_len, int H,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    __half* __restrict__ fq_q,
    __half* __restrict__ fq_kd,
    __half* __restrict__ fq_u,
    __half* __restrict__ fq_w,
    __half* __restrict__ fq_a,
    float* __restrict__ fq_cg
) {
    __shared__ GdnKsPrepSmem smem;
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
        *reinterpret_cast<uint2*>(fq_q + dst) = qh;
    }
    __syncthreads();

    fg_scan_cg_warp(smem.s_gate, smem.s_cg, len, warp, lane);
    if (warp == 0) {
        smem.s_beta_exp[lane] = (lane < len) ? (smem.s_beta[lane] * fg_ex2(smem.s_cg[lane + 1])) : 0.0f;
    }
    __syncthreads();

    // Single write of the decayed recurrent K slab. Each product reproduces the
    // champion's recurrence-side scaling bit-for-bit: the same FP32 carry factor
    // ex2(cg[len] - cg[r+1]) rounded through __float2half_rn, broadcast and applied
    // as __hmul2 onto the raw K halves. Rows past len stay exactly zero, matching
    // the champion's zero-filled raw slab scaled by a zero half factor.
    for (int idx = tx; idx < 512; idx += 256) {
        const int r = idx >> 4;
        const int d = (idx & 15) << 3;
        const int sd = fg_swz128(r, d);
        uint4 kv4 = *reinterpret_cast<const uint4*>(&smem.s_K[r][sd]);
        if (r < len) {
            const __half2 e2 = __half2half2(__float2half_rn(fg_ex2(smem.s_cg[len] - smem.s_cg[r + 1])));
            __half2* p2 = reinterpret_cast<__half2*>(&kv4);
            p2[0] = __hmul2(p2[0], e2);
            p2[1] = __hmul2(p2[1], e2);
            p2[2] = __hmul2(p2[2], e2);
            p2[3] = __hmul2(p2[3], e2);
        } else {
            kv4 = make_uint4(0u, 0u, 0u, 0u);
        }
        *reinterpret_cast<uint4*>(fq_kd + slab_base + static_cast<size_t>(r) * FG_D128 + d) = kv4;
    }

    // L = (K @ K^T) and A_raw = (Q @ K^T) using m16n8k16 FP16 Tensor Cores off the raw shared K.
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

}  // namespace
