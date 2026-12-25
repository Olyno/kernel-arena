// SPDX-License-Identifier: Apache-2.0
// SM121a v2 coalesced 16-row K-slab (SLAB=256) bitplane screen kernels:
// register-only __shfl_sync broadcast, XOR-swizzled s_qx (0 bank conflicts),
// fused per-CTA top-1 Cauchy-Schwarz certification, and fused top-L candidate emission.
#ifndef HEAD_SCREEN_V2_CUH
#define HEAD_SCREEN_V2_CUH

#include "head_screen_helpers.cuh"
#include "head_screen_v2_select.cuh"
#include "head_screen_v2_m1.cuh"

namespace {

// Persistent coalesced K-slab (SLAB=256) Tensor-Core screener for M = 2..64:
// 8 warps/CTA (128 vocab rows/CTA), register-only __shfl_sync bitplane broadcast,
// XOR-swizzled s_qx (0 bank conflicts).
// EMIT_MODE: 1 = write scores_ord, 2 = fused certified top-1, 3 = fused per-CTA top-L emitter.
template <int NT, int EMIT_MODE, int L_CTA = 16>
__global__ void __launch_bounds__(256, 2) hs_bp_screen_tc_v2_k(
    const int M,
    const int V,
    const int K,
    const uint32_t c0_splat,
    const uint32_t d_mag,
    const int8_t* __restrict__ qx,
    const float* __restrict__ s_x,
    const float* __restrict__ x_norm,
    const float* __restrict__ err_x,
    const uint4* __restrict__ tile_sign,
    const uint4* __restrict__ tile_mag,
    const float* __restrict__ row_scale,
    const float* __restrict__ row_norm,
    const float* __restrict__ row_err_2b,
    uint16_t* __restrict__ scores_ord,
    HsTop1Entry* __restrict__ g_top1,
    uint64_t* __restrict__ g_cta_stage,
    uint64_t* __restrict__ g_cta_out
) {
    constexpr int kWarps = 8;
    constexpr int kMMax = NT * 8;
    constexpr int kCap = L_CTA + 192;

    __shared__ __align__(16) uint32_t s_qx[kMMax][64];
    __shared__ HsTop1Entry s_w_top1[EMIT_MODE == 2 ? kWarps * kMMax : 1];
    __shared__ uint32_t s_thr[EMIT_MODE == 3 ? kMMax : 1];
    __shared__ uint32_t s_cnt[EMIT_MODE == 3 ? kMMax : 1];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int n_slabs = K / kHsV2Slab;
    const int n_vt = (V + 15) / 16;
    const int qx_u4_row = K >> 4;
    const uint64_t pol = hs_evict_first_pol();
    const uint4* qx_u4 = reinterpret_cast<const uint4*>(qx);
    uint4* sqx_u4 = reinterpret_cast<uint4*>(s_qx);

    if constexpr (EMIT_MODE == 2) {
        for (int i = tid; i < kWarps * kMMax; i += 256) s_w_top1[i] = hs_top1_empty();
        __syncthreads();
    } else if constexpr (EMIT_MODE == 3) {
        if (tid < kMMax) {
            s_thr[tid] = 0u;
            s_cnt[tid] = 0u;
        }
        __syncthreads();
    }

    const int vt_step = static_cast<int>(gridDim.x) * kWarps;
    for (int vt_base = static_cast<int>(blockIdx.x) * kWarps; vt_base < n_vt; vt_base += vt_step) {
        const int vt_blk = vt_base + wid;
        const int v_blk = vt_blk * 16;
        const bool vt_valid = (vt_blk < n_vt);

        int32_t acc[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[nt][i] = 0;
        }

        const uint4* ts_tile = tile_sign + static_cast<size_t>(vt_blk) * n_slabs * 16 * kHsV2SlabU4;
        const uint4* tm_tile = tile_mag + static_cast<size_t>(vt_blk) * n_slabs * 16 * kHsV2SlabU4;
        const int total_u4 = M * 16;

        for (int ks_idx = 0; ks_idx < n_slabs; ++ks_idx) {
            const int k0_u4 = ks_idx * 16;
            for (int idx = tid; idx < total_u4; idx += 256) {
                const int mr = idx >> 4;
                const int kc = idx & 15;
                sqx_u4[mr * 16 + (kc ^ (mr & 7))] = __ldg(
                    qx_u4 + static_cast<size_t>(mr) * qx_u4_row + k0_u4 + kc
                );
            }
            uint4 sv = make_uint4(0u, 0u, 0u, 0u);
            uint4 mv = make_uint4(0u, 0u, 0u, 0u);
            if (vt_valid) {
                const size_t base_off = static_cast<size_t>(ks_idx) * 16 * kHsV2SlabU4;
                sv = hs_ld_evict_u4(ts_tile + base_off + lane, pol);
                mv = hs_ld_evict_u4(tm_tile + base_off + lane, pol);
            }
            __syncthreads();

            const uint32_t s_arr[4] = {sv.x, sv.y, sv.z, sv.w};
            const uint32_t m_arr[4] = {mv.x, mv.y, mv.z, mv.w};
            const int sh_lo = t4 * 4;
            const int sh_hi = sh_lo + 16;
            const int swz_u32 = (gid & 7) << 2;

#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int src0 = gid * 2 + c;
                const int src1 = (gid + 8) * 2 + c;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const uint32_t s0w = __shfl_sync(0xFFFFFFFFu, s_arr[w], src0);
                    const uint32_t s1w = __shfl_sync(0xFFFFFFFFu, s_arr[w], src1);
                    const uint32_t m0w = __shfl_sync(0xFFFFFFFFu, m_arr[w], src0);
                    const uint32_t m1w = __shfl_sync(0xFFFFFFFFu, m_arr[w], src1);
                    const uint32_t a_frag[4] = {
                        hs_exp2_s8(s0w >> sh_lo, m0w >> sh_lo, c0_splat, d_mag),
                        hs_exp2_s8(s1w >> sh_lo, m1w >> sh_lo, c0_splat, d_mag),
                        hs_exp2_s8(s0w >> sh_hi, m0w >> sh_hi, c0_splat, d_mag),
                        hs_exp2_s8(s1w >> sh_hi, m1w >> sh_hi, c0_splat, d_mag),
                    };
                    const int kx = (c * 4 + w) * 8 + t4;
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const int m_row = nt * 8 + gid;
                        uint32_t b_frag[2];
                        b_frag[0] = s_qx[m_row][kx ^ swz_u32];
                        b_frag[1] = s_qx[m_row][(kx + 4) ^ swz_u32];
                        hs_mma_s8_m16n8k32(acc[nt], a_frag, b_frag);
                    }
                }
            }
            __syncthreads();
        }

        const int vr0 = v_blk + gid;
        const int vr1 = v_blk + gid + 8;
        const bool v0_ok = vt_valid && (vr0 < V);
        const bool v1_ok = vt_valid && (vr1 < V);
        const float rsc0 = v0_ok ? __ldg(row_scale + vr0) : 0.0f;
        const float rsc1 = v1_ok ? __ldg(row_scale + vr1) : 0.0f;

        if constexpr (EMIT_MODE == 1) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int mc0 = nt * 8 + t4 * 2;
                const int mc1 = mc0 + 1;
                if (v0_ok && mc0 < M) scores_ord[static_cast<size_t>(mc0) * V + vr0] = hs_f32_to_ord16(static_cast<float>(acc[nt][0]) * s_x[mc0] * rsc0);
                if (v0_ok && mc1 < M) scores_ord[static_cast<size_t>(mc1) * V + vr0] = hs_f32_to_ord16(static_cast<float>(acc[nt][1]) * s_x[mc1] * rsc0);
                if (v1_ok && mc0 < M) scores_ord[static_cast<size_t>(mc0) * V + vr1] = hs_f32_to_ord16(static_cast<float>(acc[nt][2]) * s_x[mc0] * rsc1);
                if (v1_ok && mc1 < M) scores_ord[static_cast<size_t>(mc1) * V + vr1] = hs_f32_to_ord16(static_cast<float>(acc[nt][3]) * s_x[mc1] * rsc1);
            }
        } else if constexpr (EMIT_MODE == 2) {
            const float e0 = v0_ok ? __ldg(row_err_2b + vr0) : 0.0f;
            const float e1 = v1_ok ? __ldg(row_err_2b + vr1) : 0.0f;
            const float w0 = v0_ok ? (__ldg(row_norm + vr0) + e0) : 0.0f;
            const float w1 = v1_ok ? (__ldg(row_norm + vr1) + e1) : 0.0f;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int mc0 = nt * 8 + t4 * 2;
                const int mc1 = mc0 + 1;
                const float sx0 = (mc0 < M) ? s_x[mc0] : 0.0f;
                const float sx1 = (mc1 < M) ? s_x[mc1] : 0.0f;
                const float xn0 = (mc0 < M) ? x_norm[mc0] : 0.0f;
                const float xn1 = (mc1 < M) ? x_norm[mc1] : 0.0f;
                const float ex0 = (mc0 < M) ? err_x[mc0] : 0.0f;
                const float ex1 = (mc1 < M) ? err_x[mc1] : 0.0f;

                HsTop1Entry b0 = hs_top1_empty();
                if (v0_ok && mc0 < M) {
                    const float sc = static_cast<float>(acc[nt][0]) * sx0 * rsc0;
                    const float d = (e0 * xn0 + w0 * ex0) * (1.0f + 1e-4f) + fabsf(sc) * 1e-5f + 1e-6f;
                    b0 = hs_top1_merge(b0, {vr0, sc, sc + d, -INFINITY});
                }
                if (v1_ok && mc0 < M) {
                    const float sc = static_cast<float>(acc[nt][2]) * sx0 * rsc1;
                    const float d = (e1 * xn0 + w1 * ex0) * (1.0f + 1e-4f) + fabsf(sc) * 1e-5f + 1e-6f;
                    b0 = hs_top1_merge(b0, {vr1, sc, sc + d, -INFINITY});
                }
                hs_top1_warp_reduce(b0);
                if (gid == 0 && mc0 < M) {
                    s_w_top1[wid * kMMax + mc0] = hs_top1_merge(s_w_top1[wid * kMMax + mc0], b0);
                }

                HsTop1Entry b1 = hs_top1_empty();
                if (v0_ok && mc1 < M) {
                    const float sc = static_cast<float>(acc[nt][1]) * sx1 * rsc0;
                    const float d = (e0 * xn1 + w0 * ex1) * (1.0f + 1e-4f) + fabsf(sc) * 1e-5f + 1e-6f;
                    b1 = hs_top1_merge(b1, {vr0, sc, sc + d, -INFINITY});
                }
                if (v1_ok && mc1 < M) {
                    const float sc = static_cast<float>(acc[nt][3]) * sx1 * rsc1;
                    const float d = (e1 * xn1 + w1 * ex1) * (1.0f + 1e-4f) + fabsf(sc) * 1e-5f + 1e-6f;
                    b1 = hs_top1_merge(b1, {vr1, sc, sc + d, -INFINITY});
                }
                hs_top1_warp_reduce(b1);
                if (gid == 0 && mc1 < M) {
                    s_w_top1[wid * kMMax + mc1] = hs_top1_merge(s_w_top1[wid * kMMax + mc1], b1);
                }
            }
        } else if constexpr (EMIT_MODE == 3) {
            const size_t cta_base = static_cast<size_t>(blockIdx.x) * M * kCap;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int mc0 = nt * 8 + t4 * 2;
                const int mc1 = mc0 + 1;
                const uint32_t t0 = (mc0 < M) ? s_thr[mc0] : 0xFFFFFFFFu;
                const uint32_t t1 = (mc1 < M) ? s_thr[mc1] : 0xFFFFFFFFu;
                if (mc0 < M && v0_ok) {
                    const uint32_t key = hs_f32_to_ord32(static_cast<float>(acc[nt][0]) * rsc0);
                    if (key > t0) g_cta_stage[cta_base + mc0 * kCap + atomicAdd(&s_cnt[mc0], 1u)] = (static_cast<uint64_t>(key) << 32) | static_cast<uint32_t>(vr0);
                }
                if (mc0 < M && v1_ok) {
                    const uint32_t key = hs_f32_to_ord32(static_cast<float>(acc[nt][2]) * rsc1);
                    if (key > t0) g_cta_stage[cta_base + mc0 * kCap + atomicAdd(&s_cnt[mc0], 1u)] = (static_cast<uint64_t>(key) << 32) | static_cast<uint32_t>(vr1);
                }
                if (mc1 < M && v0_ok) {
                    const uint32_t key = hs_f32_to_ord32(static_cast<float>(acc[nt][1]) * rsc0);
                    if (key > t1) g_cta_stage[cta_base + mc1 * kCap + atomicAdd(&s_cnt[mc1], 1u)] = (static_cast<uint64_t>(key) << 32) | static_cast<uint32_t>(vr0);
                }
                if (mc1 < M && v1_ok) {
                    const uint32_t key = hs_f32_to_ord32(static_cast<float>(acc[nt][3]) * rsc1);
                    if (key > t1) g_cta_stage[cta_base + mc1 * kCap + atomicAdd(&s_cnt[mc1], 1u)] = (static_cast<uint64_t>(key) << 32) | static_cast<uint32_t>(vr1);
                }
            }
            __syncthreads();
            for (int mr = wid; mr < M; mr += kWarps) {
                const int cnt = static_cast<int>(s_cnt[mr]);
                if (cnt > L_CTA + 64) {
                    const uint32_t cut = hs_prune_warp_to_l(g_cta_stage + cta_base + mr * kCap, cnt, L_CTA);
                    if (lane == 0) {
                        s_thr[mr] = cut;
                        s_cnt[mr] = static_cast<uint32_t>(L_CTA);
                    }
                }
            }
            __syncthreads();
        }
    }

    if constexpr (EMIT_MODE == 2) {
        __syncthreads();
        for (int mr = tid; mr < M; mr += 256) {
            HsTop1Entry cta_best = hs_top1_empty();
#pragma unroll
            for (int w = 0; w < kWarps; ++w) cta_best = hs_top1_merge(cta_best, s_w_top1[w * kMMax + mr]);
            g_top1[static_cast<size_t>(blockIdx.x) * M + mr] = cta_best;
        }
    } else if constexpr (EMIT_MODE == 3) {
        const size_t cta_base = static_cast<size_t>(blockIdx.x) * M * kCap;
        const int G = static_cast<int>(gridDim.x);
        for (int mr = wid; mr < M; mr += kWarps) {
            int cnt = static_cast<int>(s_cnt[mr]);
            if (cnt > L_CTA) {
                hs_prune_warp_to_l(g_cta_stage + cta_base + mr * kCap, cnt, L_CTA);
                cnt = L_CTA;
            }
            const int keep = (cnt < L_CTA) ? cnt : L_CTA;
            const size_t dst_base = (static_cast<size_t>(mr) * G + blockIdx.x) * L_CTA;
            for (int i = lane; i < L_CTA; i += 32) {
                g_cta_out[dst_base + i] = (i < keep) ? g_cta_stage[cta_base + mr * kCap + i] : 0ull;
            }
        }
    }
}

}  // namespace

#endif  // HEAD_SCREEN_V2_CUH