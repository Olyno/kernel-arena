// SPDX-License-Identifier: Apache-2.0
// SM121a 2-bit Lloyd-Max / MSB bitplane vocabulary head pre-screener challenger.
// Geometry-parameterized across arbitrary vocab sizes and hidden dims (K % 128 == 0)
// with exact NVFP4 rescore of surviving top-K candidates and per-row Cauchy-Schwarz
// fallback certification (0 PTX register spills by design via bounded row chunks).
//
// Modes:
//   0: exhaustive exact NVFP4 top-K
//   1: full 2-bit Lloyd-Max split-bitplane screen -> top-k_rescore exact rescore
//   2: 2-stage cascade (1-bit MSB sign -> top-stage1_k -> 2-bit refine -> exact rescore)
//   3: certified exact mode 1 (exact NVFP4 fallback per uncertified row)
//   4: certified exact mode 2 (exact NVFP4 fallback per uncertified row)
//   5: certified exact top-1 (per-row Cauchy-Schwarz residual bound vs exact top-1)
#include "challenger_ops.cuh"
#include "challenger_select.cuh"

namespace hs2 {

template <bool USE_MAG, bool CERT_TOP1>
__global__ void __launch_bounds__(kThreads) screen_bitplane_k(
    const int num_rows, const int vocab_size, const int hidden_dim, const int row_base,
    const uint32_t c0_splat, const uint32_t d_mag, const float s1_mul,
    const int8_t* __restrict__ qx, const float* __restrict__ s_x,
    const float* __restrict__ x_norm, const float* __restrict__ err_x,
    const uint8_t* __restrict__ plane_sign, const uint8_t* __restrict__ plane_mag,
    const float* __restrict__ row_scale, const float* __restrict__ row_norm,
    const float* __restrict__ row_err_2b, uint16_t* __restrict__ scores_ord,
    Top1Entry* __restrict__ g_top1
) {
    __shared__ Top1Entry s_warp_top1[CERT_TOP1 ? (kWarps * kRowChunk) : 1];
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int bp_u4 = hidden_dim >> 7;
    const int qx_u4 = hidden_dim >> 4;
    const int row_cnt = ((num_rows - row_base) < kRowChunk) ? (num_rows - row_base) : kRowChunk;
    const uint64_t policy = evict_first_policy();
    const uint4* ps_base = reinterpret_cast<const uint4*>(plane_sign);
    const uint4* pm_base = reinterpret_cast<const uint4*>(plane_mag);
    const uint4* qx_base = reinterpret_cast<const uint4*>(qx);

    Top1Entry best[kRowChunk];
#pragma unroll
    for (int r = 0; r < kRowChunk; ++r) best[r] = top1_empty();

    const int v_start = static_cast<int>(blockIdx.x) * kWarps + wid;
    const int v_step = static_cast<int>(gridDim.x) * kWarps;
    for (int v = v_start; v < vocab_size; v += v_step) {
        const uint4* ps_row = ps_base + static_cast<size_t>(v) * bp_u4;
        const uint4* pm_row = pm_base + static_cast<size_t>(v) * bp_u4;
        uint32_t acc[kRowChunk];
#pragma unroll
        for (int r = 0; r < kRowChunk; ++r) acc[r] = 0u;

        for (int j = lane; j < bp_u4; j += 32) {
            const uint4 sv = ld_evict_u4(ps_row + j, policy);
            uint4 mv = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (USE_MAG) {
                mv = ld_evict_u4(pm_row + j, policy);
            }
            const uint32_t sw[4] = {sv.x, sv.y, sv.z, sv.w};
            const uint32_t mw[4] = {mv.x, mv.y, mv.z, mv.w};
            const int k_u4_base = j << 3;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t wt[8];
#pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    wt[nb] = USE_MAG
                        ? expand_2b_s8(sw[w] >> (nb * 4), mw[w] >> (nb * 4), c0_splat, d_mag)
                        : expand_1b_s8(sw[w] >> (nb * 4));
                }

#pragma unroll
                for (int r = 0; r < kRowChunk; ++r) {
                    if (r >= row_cnt) continue;
                    const uint4* qxp = qx_base + static_cast<size_t>(row_base + r) * qx_u4 + k_u4_base + w * 2;
                    const uint4 x0 = __ldg(qxp);
                    const uint4 x1 = __ldg(qxp + 1);
                    acc[r] = dp4a_u32(wt[0], x0.x, acc[r]);
                    acc[r] = dp4a_u32(wt[1], x0.y, acc[r]);
                    acc[r] = dp4a_u32(wt[2], x0.z, acc[r]);
                    acc[r] = dp4a_u32(wt[3], x0.w, acc[r]);
                    acc[r] = dp4a_u32(wt[4], x1.x, acc[r]);
                    acc[r] = dp4a_u32(wt[5], x1.y, acc[r]);
                    acc[r] = dp4a_u32(wt[6], x1.z, acc[r]);
                    acc[r] = dp4a_u32(wt[7], x1.w, acc[r]);
                }
            }
        }

        const float rsc = __ldg(row_scale + v) * (USE_MAG ? 1.0f : s1_mul);
        const float err_v = (CERT_TOP1 && row_err_2b != nullptr) ? __ldg(row_err_2b + v) : 0.0f;
        const float wn_v = (CERT_TOP1 && row_norm != nullptr) ? (__ldg(row_norm + v) + err_v) : 0.0f;
#pragma unroll
        for (int r = 0; r < kRowChunk; ++r) {
            if (r >= row_cnt) continue;
            const int mr = row_base + r;
            const int32_t sum = warp_sum_i32(static_cast<int32_t>(acc[r]));
            if (lane != 0) continue;

            const float score = static_cast<float>(sum) * s_x[mr] * rsc;
            if constexpr (CERT_TOP1) {
                const float delta = (err_v * x_norm[mr] + wn_v * err_x[mr]) * (1.0f + 1e-4f)
                    + fabsf(score) * 1e-5f + 1e-6f;
                best[r] = top1_merge(best[r], {v, score, score + delta, -INFINITY});
            } else {
                scores_ord[static_cast<size_t>(mr) * vocab_size + v] = f32_to_ord16(score);
            }
        }
    }

    if constexpr (CERT_TOP1) {
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < kRowChunk; ++r) {
                if (r < row_cnt) s_warp_top1[wid * kRowChunk + r] = best[r];
            }
        }
        __syncthreads();
        for (int r = tid; r < row_cnt; r += kThreads) {
            Top1Entry cta_best = top1_empty();
#pragma unroll
            for (int w = 0; w < kWarps; ++w) cta_best = top1_merge(cta_best, s_warp_top1[w * kRowChunk + r]);
            g_top1[static_cast<size_t>(blockIdx.x) * num_rows + row_base + r] = cta_best;
        }
    }
}

__global__ void __launch_bounds__(kThreads) nvfp4_exact_k(
    const int num_rows, const int vocab_size, const int hidden_dim, const int row_base,
    const float scale2, const uint8_t* __restrict__ row_mask, const float* __restrict__ x,
    const uint8_t* __restrict__ w_packed, const uint8_t* __restrict__ w_scales,
    float* __restrict__ scores_f32
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wp_u4 = hidden_dim >> 5;
    const int ws_stride = hidden_dim >> 4;
    const int row_cnt = ((num_rows - row_base) < kRowChunk) ? (num_rows - row_base) : kRowChunk;
    const uint64_t policy = evict_first_policy();
    const uint4* w_base = reinterpret_cast<const uint4*>(w_packed);

    int active_mask = 0;
#pragma unroll
    for (int r = 0; r < kRowChunk; ++r) {
        if (r < row_cnt && (row_mask == nullptr || row_mask[row_base + r] != 0u)) active_mask |= (1 << r);
    }
    if (active_mask == 0) return;

    const int v_start = static_cast<int>(blockIdx.x) * kWarps + wid;
    const int v_step = static_cast<int>(gridDim.x) * kWarps;
    for (int v = v_start; v < vocab_size; v += v_step) {
        const uint4* wrow = w_base + static_cast<size_t>(v) * wp_u4;
        const uint8_t* srow = w_scales + static_cast<size_t>(v) * ws_stride;
        float acc[kRowChunk];
#pragma unroll
        for (int r = 0; r < kRowChunk; ++r) acc[r] = 0.0f;

        for (int j = lane; j < wp_u4; j += 32) {
            const uint4 raw = ld_evict_u4(wrow + j, policy);
            const int g0 = j << 1;
            const float sc0 = e4m3_to_f32(__ldg(srow + g0)) * scale2;
            const float sc1 = e4m3_to_f32(__ldg(srow + g0 + 1)) * scale2;
            const int col = j << 5;
#pragma unroll
            for (int r = 0; r < kRowChunk; ++r) {
                if ((active_mask & (1 << r)) == 0) continue;
                const float* xp = x + static_cast<size_t>(row_base + r) * hidden_dim + col;
                acc[r] = fmaf(sc0, nvfp4_dot16(raw.x, raw.y, xp), fmaf(sc1, nvfp4_dot16(raw.z, raw.w, xp + 16), acc[r]));
            }
        }

#pragma unroll
        for (int r = 0; r < kRowChunk; ++r) {
            if ((active_mask & (1 << r)) == 0) continue;
            const float sum = warp_sum_f32(acc[r]);
            if (lane == 0) scores_f32[static_cast<size_t>(row_base + r) * vocab_size + v] = sum;
        }
    }
}

__global__ void __launch_bounds__(kThreads) stage2_refine_k(
    const int num_rows, const int hidden_dim, const int stage1_k,
    const uint32_t c0_splat, const uint32_t d_mag,
    const int8_t* __restrict__ qx, const float* __restrict__ s_x,
    const uint8_t* __restrict__ plane_sign, const uint8_t* __restrict__ plane_mag,
    const float* __restrict__ row_scale, const int32_t* __restrict__ s1_ids,
    uint16_t* __restrict__ s2_scores_ord
) {
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int c_idx = static_cast<int>(blockIdx.x) * kWarps + wid;
    if (row >= num_rows || c_idx >= stage1_k) return;

    const int32_t v = __ldg(s1_ids + static_cast<size_t>(row) * stage1_k + c_idx);
    if (v < 0) {
        if (lane == 0) s2_scores_ord[static_cast<size_t>(row) * stage1_k + c_idx] = 0u;
        return;
    }

    const int bp_u4 = hidden_dim >> 7;
    const int qx_u4 = hidden_dim >> 4;
    const uint4* ps_row = reinterpret_cast<const uint4*>(plane_sign) + static_cast<size_t>(v) * bp_u4;
    const uint4* pm_row = reinterpret_cast<const uint4*>(plane_mag) + static_cast<size_t>(v) * bp_u4;
    const uint4* x_row = reinterpret_cast<const uint4*>(qx) + static_cast<size_t>(row) * qx_u4;
    uint32_t acc = 0u;
    for (int j = lane; j < bp_u4; j += 32) {
        const uint4 sv = __ldg(ps_row + j);
        const uint4 mv = __ldg(pm_row + j);
        const uint32_t sw[4] = {sv.x, sv.y, sv.z, sv.w};
        const uint32_t mw[4] = {mv.x, mv.y, mv.z, mv.w};
        const int k_u4_base = j << 3;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint4 x0 = __ldg(x_row + k_u4_base + w * 2);
            const uint4 x1 = __ldg(x_row + k_u4_base + w * 2 + 1);
            const uint32_t xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                acc = dp4a_u32(expand_2b_s8(sw[w] >> (nb * 4), mw[w] >> (nb * 4), c0_splat, d_mag), xv[nb], acc);
            }
        }
    }

    const int32_t sum = warp_sum_i32(static_cast<int32_t>(acc));
    if (lane == 0) {
        const float val = static_cast<float>(sum) * s_x[row] * __ldg(row_scale + v);
        s2_scores_ord[static_cast<size_t>(row) * stage1_k + c_idx] = f32_to_ord16(val);
    }
}

__global__ void __launch_bounds__(kThreads) stage3_rescore_k(
    const int num_rows, const int hidden_dim, const int k_rescore, const int indirect,
    const float scale2, const uint8_t* __restrict__ row_mask, const float* __restrict__ x,
    const uint8_t* __restrict__ w_packed, const uint8_t* __restrict__ w_scales,
    const int32_t* __restrict__ s1_ids, const int32_t* __restrict__ s2_ids,
    const int stage1_k, int32_t* __restrict__ out_ids, float* __restrict__ out_vals
) {
    const int row = static_cast<int>(blockIdx.y);
    if (row >= num_rows || (row_mask != nullptr && row_mask[row] == 0u)) return;

    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int c_idx = static_cast<int>(blockIdx.x) * kWarps + wid;
    if (c_idx >= k_rescore) return;

    const int32_t raw_idx = __ldg(s2_ids + static_cast<size_t>(row) * k_rescore + c_idx);
    const int32_t v = (indirect && raw_idx >= 0) ? __ldg(s1_ids + static_cast<size_t>(row) * stage1_k + raw_idx) : raw_idx;
    if (v < 0) {
        if (lane == 0) {
            out_ids[static_cast<size_t>(row) * k_rescore + c_idx] = -1;
            out_vals[static_cast<size_t>(row) * k_rescore + c_idx] = -INFINITY;
        }
        return;
    }

    const int wp_u4 = hidden_dim >> 5;
    const int ws_stride = hidden_dim >> 4;
    const uint4* wrow = reinterpret_cast<const uint4*>(w_packed) + static_cast<size_t>(v) * wp_u4;
    const uint8_t* srow = w_scales + static_cast<size_t>(v) * ws_stride;
    const float* x_row = x + static_cast<size_t>(row) * hidden_dim;
    float acc = 0.0f;
    for (int j = lane; j < wp_u4; j += 32) {
        const uint4 raw = __ldg(wrow + j);
        const int g0 = j << 1;
        const float sc0 = e4m3_to_f32(__ldg(srow + g0)) * scale2;
        const float sc1 = e4m3_to_f32(__ldg(srow + g0 + 1)) * scale2;
        const float* xp = x_row + (j << 5);
        acc = fmaf(sc0, nvfp4_dot16(raw.x, raw.y, xp), fmaf(sc1, nvfp4_dot16(raw.z, raw.w, xp + 16), acc));
    }

    const float sum = warp_sum_f32(acc);
    if (lane == 0) {
        out_ids[static_cast<size_t>(row) * k_rescore + c_idx] = v;
        out_vals[static_cast<size_t>(row) * k_rescore + c_idx] = sum;
    }
}

static size_t align256(const size_t bytes) { return (bytes + 255u) & ~static_cast<size_t>(255u); }

}  // namespace hs2

#include "challenger_launch.cuh"
