// SPDX-License-Identifier: Apache-2.0
// Full NVFP4 LM head baseline kernels (exact E2M1*E4M3 weights):
// fast FP32 streaming warp dot for M <= 4, LUT-accelerated BF16 Tensor Core for M >= 8,
// and exact FP32 score output for exact top-K baseline comparisons.
#ifndef HEAD_SCREEN_BASELINE_CUH
#define HEAD_SCREEN_BASELINE_CUH

#include "head_screen_helpers.cuh"

namespace {

template <int R_MAX, typename OutT, int MIN_BLK = 2>
__global__ void __launch_bounds__(kHsThreads, MIN_BLK) hs_nvfp4_full_f32_k(
    const int M,
    const int V,
    const int K,
    const float scale2,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scales,
    const uint8_t* __restrict__ row_mask,
    OutT* __restrict__ scores_out
) {
    if (row_mask != nullptr) {
        int any = 0;
        for (int r = 0; r < M; ++r) any |= row_mask[r];
        if (!any) return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int v_start = static_cast<int>(blockIdx.x) * kHsWarps + wid;
    const int v_step = static_cast<int>(gridDim.x) * kHsWarps;
    const int wp_u4 = K >> 5;
    const int ws_stride = K >> 4;
    const uint64_t pol = hs_evict_first_pol();
    const uint4* wp_base = reinterpret_cast<const uint4*>(w_packed);

    for (int v = v_start; v < V; v += v_step) {
        const uint4* wrow = wp_base + static_cast<size_t>(v) * static_cast<size_t>(wp_u4);
        const uint8_t* srow = w_scales + static_cast<size_t>(v) * static_cast<size_t>(ws_stride);
        float acc[R_MAX];
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) acc[r] = 0.0f;

        for (int j = lane; j < wp_u4; j += 32) {
            const uint4 raw = hs_ld_evict_u4(wrow + j, pol);
            const int g0 = j << 1;
            const float sc0 = hs_e4m3_to_f32(__ldg(srow + g0)) * scale2;
            const float sc1 = hs_e4m3_to_f32(__ldg(srow + g0 + 1)) * scale2;
            const int k_base = j << 5;

#pragma unroll
            for (int r = 0; r < R_MAX; ++r) {
                if (r >= M || (row_mask != nullptr && row_mask[r] == 0u)) continue;
                const float* xp = x + static_cast<size_t>(r) * static_cast<size_t>(K) + k_base;
                const float gsum0 = hs_nvfp4_dot16(raw.x, raw.y, xp);
                const float gsum1 = hs_nvfp4_dot16(raw.z, raw.w, xp + 16);
                acc[r] = fmaf(sc0, gsum0, fmaf(sc1, gsum1, acc[r]));
            }
        }

#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            if (r >= M || (row_mask != nullptr && row_mask[r] == 0u)) continue;
            const float sum = hs_warp_sum_f32(acc[r]);
            if (lane == 0) {
                const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(V) + v;
                if constexpr (sizeof(OutT) == 4) {
                    scores_out[idx] = sum;
                } else {
                    scores_out[idx] = hs_f32_to_ord16(sum);
                }
            }
        }
    }
}

// Fast LUT-accelerated BF16 Tensor-Core NVFP4 baseline (exact E2M1*E4M3 weights).
template <int NT, bool MASKED = false>
__global__ void __launch_bounds__(128, 3) hs_nvfp4_full_tc_k(
    const int M,
    const int V,
    const int K,
    const float scale2,
    const __nv_bfloat16* __restrict__ bx,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scales,
    const uint8_t* __restrict__ fb_flags,
    const int32_t* __restrict__ fb_count,
    float* __restrict__ scores_f32
) {
    if constexpr (MASKED) {
        if (fb_count != nullptr && fb_count[0] == 0) return;
    }

    // 4 warps/CTA, 16 vocab rows/warp = 64 vocab rows/CTA, K_SLAB = 64 (32B sector per row).
    constexpr int kWarps = 4;
    constexpr int kKSlab = 64;
    __shared__ __align__(16) uint32_t s_e2m1_bf16x2[256];
    __shared__ __align__(16) uint32_t s_bx[NT * 8][kKSlab / 2];
    __shared__ __align__(16) uint4 s_wp[kWarps][16][2];
    __shared__ uint8_t s_ws[kWarps][16][4];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int v_blk = static_cast<int>(blockIdx.x) * (kWarps * 16) + wid * 16;

    uint32_t active_nt_mask = (1u << NT) - 1u;
    if constexpr (MASKED) {
        if (fb_flags != nullptr) {
            active_nt_mask = 0u;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int any = 0;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int m_row = nt * 8 + r;
                    if (m_row < M && fb_flags[m_row] != 0u) any = 1;
                }
                if (any) active_nt_mask |= (1u << nt);
            }
            if (active_nt_mask == 0u) return;
        }
    }

    for (int i = tid; i < 256; i += 128) {
        const float lo = hs_e2m1_to_f32(static_cast<uint32_t>(i) & 0x0Fu);
        const float hi = hs_e2m1_to_f32(static_cast<uint32_t>(i) >> 4);
        s_e2m1_bf16x2[i] = hs_pack_bf16x2_u32(lo, hi);
    }
    __syncthreads();
    if (v_blk >= V) return;

    const int wp_u4_row = K >> 5;
    const int ws_row = K >> 4;
    const uint64_t pol = hs_evict_first_pol();
    const uint4* wp_base = reinterpret_cast<const uint4*>(w_packed);
    const uint32_t* bx_u32 = reinterpret_cast<const uint32_t*>(bx);
    const int K_u32 = K >> 1;

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;
    }

    for (int k0 = 0; k0 < K; k0 += kKSlab) {
        const int total_u32 = M * (kKSlab / 2);
        const int k0_u32 = k0 >> 1;
        for (int idx = tid; idx < total_u32; idx += 128) {
            const int mr = idx >> 5;
            const int kc = idx & 31;
            if constexpr (MASKED) {
                if (fb_flags == nullptr || fb_flags[mr] != 0u) {
                    s_bx[mr][kc] = __ldg(bx_u32 + static_cast<size_t>(mr) * K_u32 + k0_u32 + kc);
                }
            } else {
                s_bx[mr][kc] = __ldg(bx_u32 + static_cast<size_t>(mr) * K_u32 + k0_u32 + kc);
            }
        }

        const int r_ld = lane >> 1;
        const int c_ld = lane & 1;
        const int vg = v_blk + r_ld;
        if (vg < V) {
            s_wp[wid][r_ld][c_ld] = hs_ld_evict_u4(
                wp_base + static_cast<size_t>(vg) * wp_u4_row + (k0 >> 5) + c_ld,
                pol
            );
            if (c_ld == 0) {
                *reinterpret_cast<uint32_t*>(s_ws[wid][r_ld]) = __ldg(
                    reinterpret_cast<const uint32_t*>(w_scales + static_cast<size_t>(vg) * ws_row + (k0 >> 4))
                );
            }
        } else {
            s_wp[wid][r_ld][c_ld] = make_uint4(0u, 0u, 0u, 0u);
            if (c_ld == 0) *reinterpret_cast<uint32_t*>(s_ws[wid][r_ld]) = 0u;
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint8_t* p0 = reinterpret_cast<const uint8_t*>(&s_wp[wid][gid][ks >> 1]) + ((ks & 1) * 8) + t4;
            const uint8_t* p1 = reinterpret_cast<const uint8_t*>(&s_wp[wid][gid + 8][ks >> 1]) + ((ks & 1) * 8) + t4;
            const __nv_bfloat162 sc0_v = __float2bfloat162_rn(hs_e4m3_to_f32(s_ws[wid][gid][ks]) * scale2);
            const __nv_bfloat162 sc1_v = __float2bfloat162_rn(hs_e4m3_to_f32(s_ws[wid][gid + 8][ks]) * scale2);
            const __nv_bfloat162 w0l = __hmul2(sc0_v, *reinterpret_cast<const __nv_bfloat162*>(&s_e2m1_bf16x2[p0[0]]));
            const __nv_bfloat162 w1l = __hmul2(sc1_v, *reinterpret_cast<const __nv_bfloat162*>(&s_e2m1_bf16x2[p1[0]]));
            const __nv_bfloat162 w0h = __hmul2(sc0_v, *reinterpret_cast<const __nv_bfloat162*>(&s_e2m1_bf16x2[p0[4]]));
            const __nv_bfloat162 w1h = __hmul2(sc1_v, *reinterpret_cast<const __nv_bfloat162*>(&s_e2m1_bf16x2[p1[4]]));
            const uint32_t a_frag[4] = {
                *reinterpret_cast<const uint32_t*>(&w0l),
                *reinterpret_cast<const uint32_t*>(&w1l),
                *reinterpret_cast<const uint32_t*>(&w0h),
                *reinterpret_cast<const uint32_t*>(&w1h),
            };
            const int kx = ks * 8 + t4;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                if constexpr (MASKED) {
                    if ((active_nt_mask & (1u << nt)) == 0u) continue;
                }
                const int m_row = nt * 8 + gid;
                uint32_t b_frag[2] = {0u, 0u};
                if (m_row < M) {
                    b_frag[0] = s_bx[m_row][kx];
                    b_frag[1] = s_bx[m_row][kx + 4];
                }
                hs_mma_bf16_m16n8k16(acc[nt], a_frag, b_frag);
            }
        }
        __syncthreads();
    }

    const int vr0 = v_blk + gid;
    const int vr1 = v_blk + gid + 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        if constexpr (MASKED) {
            if ((active_nt_mask & (1u << nt)) == 0u) continue;
        }
        const int mc0 = nt * 8 + t4 * 2;
        const int mc1 = mc0 + 1;
        const bool m0_on = (mc0 < M) && (!MASKED || fb_flags == nullptr || fb_flags[mc0] != 0u);
        const bool m1_on = (mc1 < M) && (!MASKED || fb_flags == nullptr || fb_flags[mc1] != 0u);
        if (vr0 < V && m0_on) scores_f32[static_cast<size_t>(mc0) * V + vr0] = acc[nt][0];
        if (vr0 < V && m1_on) scores_f32[static_cast<size_t>(mc1) * V + vr0] = acc[nt][1];
        if (vr1 < V && m0_on) scores_f32[static_cast<size_t>(mc0) * V + vr1] = acc[nt][2];
        if (vr1 < V && m1_on) scores_f32[static_cast<size_t>(mc1) * V + vr1] = acc[nt][3];
    }
}

}  // namespace

#endif  // HEAD_SCREEN_BASELINE_CUH
