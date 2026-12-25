// SPDX-License-Identifier: Apache-2.0
// Selection, Stage-2 magnitude refine, Stage-3 exact NVFP4 rescore, and
// batched certified exact fallback kernels for SM121a split-bitplane LM head screener.
#ifndef HEAD_SCREEN_STAGES_CUH
#define HEAD_SCREEN_STAGES_CUH

#include "head_screen_helpers.cuh"

namespace {

// Monotonic 32-bit ordered IEEE-754 key for exact FP32 top-K selection.
__device__ __forceinline__ uint32_t hs_f32_to_ord32(float val) {
    if (!(val == val)) return 0u;
    if (val == 0.0f) val = 0.0f;
    const uint32_t u = __float_as_uint(val);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

// Fast 2-level ordered-16-bit top-K selection (256-bin coarse + 256-bin fine histogram).
__global__ void __launch_bounds__(kHsThreads) hs_select_topk_ord16_k(
    const int V, const int topk, const uint16_t* __restrict__ scores_ord,
    int32_t* __restrict__ out_ids, uint16_t* __restrict__ out_cut_ord
) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_hi_bin, s_cut_ord, s_write_idx, s_tie_idx;

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const uint16_t* srow = scores_ord + static_cast<size_t>(row) * static_cast<size_t>(V);
    int32_t* dst = out_ids + static_cast<size_t>(row) * static_cast<size_t>(topk);

    s_hist[tid] = 0u;
    __syncthreads();
    for (int v = tid; v < V; v += kHsThreads) atomicAdd(&s_hist[srow[v] >> 8], 1u);
    __syncthreads();
    if (tid == 0) {
        uint32_t run = 0u, hi = 0u;
        for (int b = 255; b >= 0; --b) {
            if (run + s_hist[b] >= static_cast<uint32_t>(topk)) { hi = static_cast<uint32_t>(b); break; }
            run += s_hist[b];
        }
        s_hi_bin = hi; s_write_idx = run;
    }
    __syncthreads();
    const uint32_t hi_bin = s_hi_bin;
    s_hist[tid] = 0u;
    __syncthreads();
    for (int v = tid; v < V; v += kHsThreads) {
        const uint16_t key = srow[v];
        if ((key >> 8) == hi_bin) atomicAdd(&s_hist[key & 0xFFu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t run = s_write_idx, lo = 0u;
        for (int b = 255; b >= 0; --b) {
            if (run + s_hist[b] >= static_cast<uint32_t>(topk)) { lo = static_cast<uint32_t>(b); break; }
            run += s_hist[b];
        }
        s_cut_ord = (hi_bin << 8) | lo;
        s_write_idx = 0u; s_tie_idx = run;
        out_cut_ord[row] = static_cast<uint16_t>(s_cut_ord);
    }
    __syncthreads();
    const uint32_t cut = s_cut_ord, cap = static_cast<uint32_t>(topk);
    for (int v = tid; v < V; v += kHsThreads) {
        const uint32_t key = static_cast<uint32_t>(srow[v]);
        if (key > cut) {
            const uint32_t pos = atomicAdd(&s_write_idx, 1u);
            if (pos < cap) dst[pos] = v;
        } else if (key == cut) {
            const uint32_t pos = atomicAdd(&s_tie_idx, 1u);
            if (pos < cap) dst[pos] = v;
        }
    }
}

// Exact 4-pass 8-bit radix top-K over FP32 scores (100.00% exact top-K, tie-breaks lower id).
__global__ void __launch_bounds__(kHsThreads) hs_select_topk_f32_k(
    const int V,
    const int topk,
    const uint8_t* __restrict__ row_mask,
    const float* __restrict__ scores_f32,
    int32_t* __restrict__ out_ids
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row_mask != nullptr && row_mask[row] == 0u) return;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_running;
    __shared__ uint32_t s_write_idx;
    __shared__ uint32_t s_tie_idx;

    const int tid = static_cast<int>(threadIdx.x);
    const float* srow = scores_f32 + static_cast<size_t>(row) * static_cast<size_t>(V);
    int32_t* dst = out_ids + static_cast<size_t>(row) * static_cast<size_t>(topk);

    if (tid == 0) {
        s_prefix = 0u;
        s_running = 0u;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        const uint32_t pmask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
        const uint32_t pval = s_prefix;
        s_hist[tid] = 0u;
        __syncthreads();
        for (int v = tid; v < V; v += kHsThreads) {
            const uint32_t key = hs_f32_to_ord32(srow[v]);
            if ((key & pmask) == pval) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t run = s_running;
            uint32_t digit = 0u;
            for (int b = 255; b >= 0; --b) {
                if (run + s_hist[b] >= static_cast<uint32_t>(topk)) {
                    digit = static_cast<uint32_t>(b);
                    break;
                }
                run += s_hist[b];
            }
            s_running = run;
            s_prefix = pval | (digit << shift);
        }
        __syncthreads();
    }

    if (tid == 0) {
        s_write_idx = 0u;
        s_tie_idx = s_running;
    }
    __syncthreads();

    const uint32_t cut = s_prefix;
    const uint32_t cap = static_cast<uint32_t>(topk);
    for (int v = tid; v < V; v += kHsThreads) {
        const uint32_t key = hs_f32_to_ord32(srow[v]);
        if (key > cut) {
            const uint32_t pos = atomicAdd(&s_write_idx, 1u);
            if (pos < cap) dst[pos] = v;
        } else if (key == cut) {
            const uint32_t pos = atomicAdd(&s_tie_idx, 1u);
            if (pos < cap) dst[pos] = v;
        }
    }
}

// Stage 2: refine Stage-1 top-C1 candidates with 2-bit split-bitplane dot product.
__global__ void __launch_bounds__(kHsThreads) hs_stage2_refine_k(
    const int M,
    const int K,
    const int stage1_k,
    const uint32_t c0_splat,
    const uint32_t d_mag,
    const int8_t* __restrict__ qx,
    const float* __restrict__ s_x,
    const uint8_t* __restrict__ plane_sign,
    const uint8_t* __restrict__ plane_mag,
    const float* __restrict__ row_scale,
    const int32_t* __restrict__ s1_ids,
    uint16_t* __restrict__ s2_scores_ord
) {
    const int row = static_cast<int>(blockIdx.y);
    if (row >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int c_idx = static_cast<int>(blockIdx.x) * kHsWarps + wid;
    if (c_idx >= stage1_k) return;

    const int32_t v = __ldg(s1_ids + static_cast<size_t>(row) * stage1_k + c_idx);
    if (v < 0) {
        if (lane == 0) s2_scores_ord[static_cast<size_t>(row) * stage1_k + c_idx] = 0u;
        return;
    }

    const int bp_u4 = K >> 7;
    const int qx_u4 = K >> 4;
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
                const uint32_t wt4 = hs_exp2_s8(sw[w] >> (nb * 4), mw[w] >> (nb * 4), c0_splat, d_mag);
                acc = hs_dp4a(wt4, xv[nb], acc);
            }
        }
    }

    const int32_t sum = hs_warp_sum_i32(static_cast<int32_t>(acc));
    if (lane == 0) {
        const float val = static_cast<float>(sum) * s_x[row] * __ldg(row_scale + v);
        s2_scores_ord[static_cast<size_t>(row) * stage1_k + c_idx] = hs_f32_to_ord16(val);
    }
}

// Stage 3: exact FP32 NVFP4 rescore of surviving top-K candidate rows.
__global__ void __launch_bounds__(kHsThreads) hs_stage3_rescore_k(
    const int M,
    const int K,
    const int k_rescore,
    const int cand_is_indirect,
    const float scale2,
    const uint8_t* __restrict__ row_mask,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scales,
    const int32_t* __restrict__ s1_ids,
    const int32_t* __restrict__ s2_ids,
    const int stage1_k,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals
) {
    const int row = static_cast<int>(blockIdx.y);
    if (row >= M || (row_mask != nullptr && row_mask[row] == 0u)) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int c_idx = static_cast<int>(blockIdx.x) * kHsWarps + wid;
    if (c_idx >= k_rescore) return;

    const int32_t raw_idx = __ldg(s2_ids + static_cast<size_t>(row) * k_rescore + c_idx);
    const int32_t v = (cand_is_indirect && raw_idx >= 0)
        ? __ldg(s1_ids + static_cast<size_t>(row) * stage1_k + raw_idx)
        : raw_idx;
    if (v < 0) {
        if (lane == 0) {
            out_ids[static_cast<size_t>(row) * k_rescore + c_idx] = -1;
            out_vals[static_cast<size_t>(row) * k_rescore + c_idx] = -INFINITY;
        }
        return;
    }

    const int wp_u4 = K >> 5;
    const int ws_stride = K >> 4;
    const uint4* wrow = reinterpret_cast<const uint4*>(w_packed) + static_cast<size_t>(v) * wp_u4;
    const uint8_t* srow = w_scales + static_cast<size_t>(v) * ws_stride;
    const float* x_row = x + static_cast<size_t>(row) * K;
    float acc = 0.0f;

    for (int j = lane; j < wp_u4; j += 32) {
        const uint4 raw = __ldg(wrow + j);
        const int g0 = j << 1;
        const float sc0 = hs_e4m3_to_f32(__ldg(srow + g0)) * scale2;
        const float sc1 = hs_e4m3_to_f32(__ldg(srow + g0 + 1)) * scale2;
        const float* xp = x_row + (j << 5);
        const float gsum0 = hs_nvfp4_dot16(raw.x, raw.y, xp);
        const float gsum1 = hs_nvfp4_dot16(raw.z, raw.w, xp + 16);
        acc = fmaf(sc0, gsum0, fmaf(sc1, gsum1, acc));
    }

    const float sum = hs_warp_sum_f32(acc);
    if (lane == 0) {
        out_ids[static_cast<size_t>(row) * k_rescore + c_idx] = v;
        out_vals[static_cast<size_t>(row) * k_rescore + c_idx] = sum;
    }
}

// Per-row bitonic sort of small candidate set (k_rescore <= 512) descending by (val, -id).
__global__ void __launch_bounds__(kHsThreads) hs_sort_rescore_k(
    const int k_rescore,
    const uint8_t* __restrict__ row_mask,
    int32_t* __restrict__ ids,
    float* __restrict__ vals
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row_mask != nullptr && row_mask[row] == 0u) return;

    __shared__ int32_t s_id[kHsMaxRescore];
    __shared__ float s_val[kHsMaxRescore];
    const int tid = static_cast<int>(threadIdx.x);
    int32_t* r_id = ids + static_cast<size_t>(row) * k_rescore;
    float* r_val = vals + static_cast<size_t>(row) * k_rescore;

    int n_pow = 1;
    while (n_pow < k_rescore) n_pow <<= 1;
    for (int i = tid; i < n_pow; i += kHsThreads) {
        s_id[i] = (i < k_rescore) ? r_id[i] : 0x7FFFFFFF;
        s_val[i] = (i < k_rescore) ? r_val[i] : -INFINITY;
    }
    __syncthreads();

    for (int k = 2; k <= n_pow; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n_pow; i += kHsThreads) {
                const int partner = i ^ j;
                if (partner <= i) continue;
                const bool want_desc = ((i & k) == 0);
                const float vi = s_val[i];
                const float vp = s_val[partner];
                const int32_t idi = s_id[i];
                const int32_t idp = s_id[partner];
                const bool i_better = (vi > vp) || (vi == vp && idi < idp);
                if (want_desc ? !i_better : i_better) {
                    s_val[i] = vp;
                    s_val[partner] = vi;
                    s_id[i] = idp;
                    s_id[partner] = idi;
                }
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < k_rescore; i += kHsThreads) {
        r_id[i] = s_id[i];
        r_val[i] = s_val[i];
    }
}

// Fast per-row Cauchy-Schwarz certificate evaluation (writes fb_flags[row] + fb_count).
__global__ void __launch_bounds__(64) hs_cert_check_k(
    const int M,
    const int k_rescore,
    const int use_cascade,
    const float* __restrict__ max_err_2b,
    const float* __restrict__ max_err_1b,
    const float* __restrict__ max_w_norm,
    const float* __restrict__ x_norm,
    const float* __restrict__ err_x,
    const uint16_t* __restrict__ s1_cut_ord,
    const uint16_t* __restrict__ s2_cut_ord,
    const float* __restrict__ out_vals,
    uint8_t* __restrict__ fb_flags,
    int32_t* __restrict__ fb_count
) {
    const int row = static_cast<int>(threadIdx.x);
    if (row >= M) return;

    const float kth = out_vals[static_cast<size_t>(row) * k_rescore + (k_rescore - 1)];
    const float xn = x_norm[row];
    const float ex_term = max_w_norm[0] * err_x[row];
    const float ub2 = hs_ord16_upper_f32(s2_cut_ord[row]) + max_err_2b[0] * xn + ex_term;
    const bool fail1 = use_cascade
        && ((hs_ord16_upper_f32(s1_cut_ord[row]) + max_err_1b[0] * xn + ex_term) > kth);
    const bool need = fail1 || (ub2 > kth);
    fb_flags[row] = need ? 1u : 0u;
    if (need && fb_count != nullptr) atomicAdd(fb_count, 1);
}

}  // namespace

#endif  // HEAD_SCREEN_STAGES_CUH
