// SPDX-License-Identifier: Apache-2.0
// SM121a bitplane screen kernels (1-bit sign OR 2-bit Lloyd-Max split-bitplane):
// fast SMEM-cached __dp4a path for M <= 8 and K_SLAB=512 mma.sync.m16n8k32 for M = 9..64.
#ifndef HEAD_SCREEN_KERNELS_CUH
#define HEAD_SCREEN_KERNELS_CUH

#include "head_screen_helpers.cuh"

namespace {

// Fast M=1..8 bitplane screen: stages qx into SMEM as uint32 words (max 32 KB for M=4, K=8192),
// expands 4-bit sign/mag nibbles via 16-entry SMEM LUT (or branchless exp2), streams uint4.
template <int R_MAX, bool USE_MAG>
__global__ void __launch_bounds__(256, 3) hs_bp_screen_dp4a_k(
    const int M,
    const int V,
    const int K,
    const uint32_t c0_splat,
    const uint32_t d_mag,
    const float s1_mul,
    const int8_t* __restrict__ qx,
    const float* __restrict__ s_x,
    const uint8_t* __restrict__ plane_sign,
    const uint8_t* __restrict__ plane_mag,
    const float* __restrict__ row_scale,
    uint16_t* __restrict__ scores_ord
) {
    __shared__ uint32_t s_lut1[16];
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (tid < 16) s_lut1[tid] = hs_exp1_s8(static_cast<uint32_t>(tid));
    __syncthreads();

    const int v_start = static_cast<int>(blockIdx.x) * kHsWarps + wid;
    const int v_step = static_cast<int>(gridDim.x) * kHsWarps;
    const int bp_u4 = K >> 7;
    const int qx_u4 = K >> 4;
    const uint64_t pol = hs_evict_first_pol();
    const uint4* ps_base = reinterpret_cast<const uint4*>(plane_sign);
    const uint4* pm_base = reinterpret_cast<const uint4*>(plane_mag);
    const uint4* qx_base = reinterpret_cast<const uint4*>(qx);

    for (int v = v_start; v < V; v += v_step) {
        const uint4* ps_row = ps_base + static_cast<size_t>(v) * bp_u4;
        const uint4* pm_row = pm_base + static_cast<size_t>(v) * bp_u4;
        uint32_t acc[R_MAX];
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) acc[r] = 0u;

        // Coalesced 2-lane-per-slab uint4 reads along K (each lane processes 128 weights).
        for (int j = lane; j < bp_u4; j += 32) {
            const uint4 sv = hs_ld_evict_u4(ps_row + j, pol);
            const uint4 mv = USE_MAG ? hs_ld_evict_u4(pm_row + j, pol) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t sw[4] = {sv.x, sv.y, sv.z, sv.w};
            const uint32_t mw[4] = {mv.x, mv.y, mv.z, mv.w};
            const int k_u4_base = j << 3;

#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t s_word = sw[w];
                const uint32_t m_word = mw[w];
                uint32_t wt[8];
#pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    wt[nb] = USE_MAG
                        ? hs_exp2_s8(s_word >> (nb * 4), m_word >> (nb * 4), c0_splat, d_mag)
                        : s_lut1[(s_word >> (nb * 4)) & 0x0Fu];
                }
#pragma unroll
                for (int r = 0; r < R_MAX; ++r) {
                    if (r >= M) continue;
                    const uint4* qxp = qx_base + static_cast<size_t>(r) * qx_u4 + k_u4_base + w * 2;
                    const uint4 x0 = __ldg(qxp);
                    const uint4 x1 = __ldg(qxp + 1);
                    acc[r] = hs_dp4a(wt[0], x0.x, acc[r]);
                    acc[r] = hs_dp4a(wt[1], x0.y, acc[r]);
                    acc[r] = hs_dp4a(wt[2], x0.z, acc[r]);
                    acc[r] = hs_dp4a(wt[3], x0.w, acc[r]);
                    acc[r] = hs_dp4a(wt[4], x1.x, acc[r]);
                    acc[r] = hs_dp4a(wt[5], x1.y, acc[r]);
                    acc[r] = hs_dp4a(wt[6], x1.z, acc[r]);
                    acc[r] = hs_dp4a(wt[7], x1.w, acc[r]);
                }
            }
        }

        const float rsc = __ldg(row_scale + v) * (USE_MAG ? 1.0f : s1_mul);
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            if (r >= M) continue;
            const int32_t sum = hs_warp_sum_i32(static_cast<int32_t>(acc[r]));
            if (lane == 0) {
                const float val = static_cast<float>(sum) * s_x[r] * rsc;
                scores_ord[static_cast<size_t>(r) * V + v] = hs_f32_to_ord16(val);
            }
        }
    }
}

// Fast M=1 single-row bitplane screen: 1 warp reads 32B/row via 4x uint4 unroll,
// keeps qx in L1 as uint4, and launches 100% coalesced across all 48 SMs.
template <bool USE_MAG>
__global__ void __launch_bounds__(256, 4) hs_bp_screen_m1_k(
    const int V,
    const int K,
    const uint32_t c0_splat,
    const uint32_t d_mag,
    const float s1_mul,
    const int8_t* __restrict__ qx,
    const float* __restrict__ s_x,
    const uint8_t* __restrict__ plane_sign,
    const uint8_t* __restrict__ plane_mag,
    const float* __restrict__ row_scale,
    uint16_t* __restrict__ scores_ord
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int gid = static_cast<int>(blockIdx.x) * (kHsWarps * 2) + (tid >> 4);
    const int stride = static_cast<int>(gridDim.x) * (kHsWarps * 2);
    const int hlane = tid & 15;
    const int bp_u4 = K >> 7;
    const uint64_t pol = hs_evict_first_pol();
    const uint4* ps_base = reinterpret_cast<const uint4*>(plane_sign);
    const uint4* pm_base = reinterpret_cast<const uint4*>(plane_mag);
    const uint4* qx_base = reinterpret_cast<const uint4*>(qx);
    const float sx0 = s_x[0];
    (void)lane;

    for (int v = gid; v < V; v += stride) {
        const uint4* ps_row = ps_base + static_cast<size_t>(v) * bp_u4;
        const uint4* pm_row = pm_base + static_cast<size_t>(v) * bp_u4;
        uint32_t acc = 0u;

        for (int j = hlane; j < bp_u4; j += 16) {
            const uint4 sv = hs_ld_evict_u4(ps_row + j, pol);
            const uint4 mv = USE_MAG ? hs_ld_evict_u4(pm_row + j, pol) : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t sw[4] = {sv.x, sv.y, sv.z, sv.w};
            const uint32_t mw[4] = {mv.x, mv.y, mv.z, mv.w};
            const int k_u4_base = j << 3;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t s_word = sw[w];
                const uint32_t m_word = mw[w];
                const uint4 x0 = __ldg(qx_base + k_u4_base + w * 2);
                const uint4 x1 = __ldg(qx_base + k_u4_base + w * 2 + 1);
                const uint32_t xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    const uint32_t wt = USE_MAG
                        ? hs_exp2_s8(s_word >> (nb * 4), m_word >> (nb * 4), c0_splat, d_mag)
                        : hs_exp1_s8(s_word >> (nb * 4));
                    acc = hs_dp4a(wt, xv[nb], acc);
                }
            }
        }

#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            acc += static_cast<uint32_t>(__shfl_xor_sync(0xFFFFFFFFu, static_cast<int32_t>(acc), off));
        }
        if (hlane == 0) {
            const float rsc = __ldg(row_scale + v) * (USE_MAG ? 1.0f : s1_mul);
            scores_ord[v] = hs_f32_to_ord16(static_cast<float>(static_cast<int32_t>(acc)) * sx0 * rsc);
        }
    }
}

// Fast Tensor-Core bitplane screen for M = 9..64:
// K_SLAB = 256 (32B sector per row), 4 warps/CTA x 16 vocab rows = 64 rows/CTA.
template <int NT, bool USE_MAG>
__global__ void __launch_bounds__(128, 3) hs_bp_screen_tc_k(
    const int M,
    const int V,
    const int K,
    const uint32_t c0_splat,
    const uint32_t d_mag,
    const float s1_mul,
    const int8_t* __restrict__ qx,
    const float* __restrict__ s_x,
    const uint8_t* __restrict__ plane_sign,
    const uint8_t* __restrict__ plane_mag,
    const float* __restrict__ row_scale,
    uint16_t* __restrict__ scores_ord
) {
    constexpr int kWarps = 4;
    constexpr int kKSlab = 256;
    __shared__ __align__(16) uint32_t s_qx[NT * 8][kKSlab / 4];
    __shared__ __align__(16) uint4 s_ps[kWarps][16][2];
    __shared__ __align__(16) uint4 s_pm[kWarps][USE_MAG ? 16 : 1][2];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int v_blk = static_cast<int>(blockIdx.x) * (kWarps * 16) + wid * 16;
    if (v_blk >= V) return;

    const int bp_u4_row = K >> 7;
    const int qx_u32_row = K >> 2;
    const uint64_t pol = hs_evict_first_pol();
    const uint4* ps_base = reinterpret_cast<const uint4*>(plane_sign);
    const uint4* pm_base = reinterpret_cast<const uint4*>(plane_mag);
    const uint32_t* qx_u32 = reinterpret_cast<const uint32_t*>(qx);

    int32_t acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0;
    }

    for (int k0 = 0; k0 < K; k0 += kKSlab) {
        const int total_u32 = M * (kKSlab / 4);
        const int k0_u32 = k0 >> 2;
        for (int idx = tid; idx < total_u32; idx += 128) {
            const int mr = idx >> 6;
            const int kc = idx & 63;
            s_qx[mr][kc] = __ldg(qx_u32 + static_cast<size_t>(mr) * qx_u32_row + k0_u32 + kc);
        }

        const int r_ld = lane >> 1;
        const int c_ld = lane & 1;
        const int vg = v_blk + r_ld;
        if (vg < V) {
            const size_t off = static_cast<size_t>(vg) * bp_u4_row + (k0 >> 7) + c_ld;
            s_ps[wid][r_ld][c_ld] = hs_ld_evict_u4(ps_base + off, pol);
            if constexpr (USE_MAG) s_pm[wid][r_ld][c_ld] = hs_ld_evict_u4(pm_base + off, pol);
        } else {
            s_ps[wid][r_ld][c_ld] = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (USE_MAG) s_pm[wid][r_ld][c_ld] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint32_t* ps0 = reinterpret_cast<const uint32_t*>(s_ps[wid][gid]);
        const uint32_t* ps1 = reinterpret_cast<const uint32_t*>(s_ps[wid][gid + 8]);
        const uint32_t* pm0 = USE_MAG ? reinterpret_cast<const uint32_t*>(s_pm[wid][gid]) : nullptr;
        const uint32_t* pm1 = USE_MAG ? reinterpret_cast<const uint32_t*>(s_pm[wid][gid + 8]) : nullptr;

#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t s0w = ps0[ks];
            const uint32_t s1w = ps1[ks];
            const uint32_t m0w = USE_MAG ? pm0[ks] : 0u;
            const uint32_t m1w = USE_MAG ? pm1[ks] : 0u;
            const int sh_lo = t4 * 4;
            const int sh_hi = sh_lo + 16;
            uint32_t a_frag[4];
            if constexpr (USE_MAG) {
                a_frag[0] = hs_exp2_s8(s0w >> sh_lo, m0w >> sh_lo, c0_splat, d_mag);
                a_frag[1] = hs_exp2_s8(s1w >> sh_lo, m1w >> sh_lo, c0_splat, d_mag);
                a_frag[2] = hs_exp2_s8(s0w >> sh_hi, m0w >> sh_hi, c0_splat, d_mag);
                a_frag[3] = hs_exp2_s8(s1w >> sh_hi, m1w >> sh_hi, c0_splat, d_mag);
            } else {
                a_frag[0] = hs_exp1_s8(s0w >> sh_lo);
                a_frag[1] = hs_exp1_s8(s1w >> sh_lo);
                a_frag[2] = hs_exp1_s8(s0w >> sh_hi);
                a_frag[3] = hs_exp1_s8(s1w >> sh_hi);
            }
            const int kx = ks * 8 + t4;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int m_row = nt * 8 + gid;
                uint32_t b_frag[2] = {0u, 0u};
                if (m_row < M) {
                    b_frag[0] = s_qx[m_row][kx];
                    b_frag[1] = s_qx[m_row][kx + 4];
                }
                hs_mma_s8_m16n8k32(acc[nt], a_frag, b_frag);
            }
        }
        __syncthreads();
    }

    const int vr0 = v_blk + gid;
    const int vr1 = v_blk + gid + 8;
    const float mode_mul = USE_MAG ? 1.0f : s1_mul;
    const float rsc0 = (vr0 < V) ? (__ldg(row_scale + vr0) * mode_mul) : 0.0f;
    const float rsc1 = (vr1 < V) ? (__ldg(row_scale + vr1) * mode_mul) : 0.0f;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int mc0 = nt * 8 + t4 * 2;
        const int mc1 = mc0 + 1;
        if (vr0 < V && mc0 < M) scores_ord[static_cast<size_t>(mc0) * V + vr0] = hs_f32_to_ord16(static_cast<float>(acc[nt][0]) * s_x[mc0] * rsc0);
        if (vr0 < V && mc1 < M) scores_ord[static_cast<size_t>(mc1) * V + vr0] = hs_f32_to_ord16(static_cast<float>(acc[nt][1]) * s_x[mc1] * rsc0);
        if (vr1 < V && mc0 < M) scores_ord[static_cast<size_t>(mc0) * V + vr1] = hs_f32_to_ord16(static_cast<float>(acc[nt][2]) * s_x[mc0] * rsc1);
        if (vr1 < V && mc1 < M) scores_ord[static_cast<size_t>(mc1) * V + vr1] = hs_f32_to_ord16(static_cast<float>(acc[nt][3]) * s_x[mc1] * rsc1);
    }
}

}  // namespace

#endif  // HEAD_SCREEN_KERNELS_CUH
