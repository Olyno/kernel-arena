// SPDX-License-Identifier: Apache-2.0
// Selection, sorting, and Cauchy-Schwarz certification kernels for the SM121a
// 2-bit Lloyd-Max / MSB bitplane LM-head challenger.
#ifndef HEAD_SCREEN_2B_CHALLENGER_SELECT_CUH
#define HEAD_SCREEN_2B_CHALLENGER_SELECT_CUH

#include "challenger_ops.cuh"

namespace hs2 {

__global__ void __launch_bounds__(kThreads) select_topk_ord16_k(
    const int vocab_size,
    const int topk,
    const uint16_t* __restrict__ scores_ord,
    int32_t* __restrict__ out_ids,
    uint16_t* __restrict__ out_cut_ord
) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_hi_bin;
    __shared__ uint32_t s_cut_ord;
    __shared__ uint32_t s_write_idx;
    __shared__ uint32_t s_tie_idx;

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const uint16_t* srow = scores_ord + static_cast<size_t>(row) * vocab_size;
    int32_t* dst = out_ids + static_cast<size_t>(row) * topk;

    s_hist[tid] = 0u;
    __syncthreads();
    for (int v = tid; v < vocab_size; v += kThreads) atomicAdd(&s_hist[srow[v] >> 8], 1u);
    __syncthreads();

    if (tid == 0) {
        uint32_t run = 0u;
        uint32_t hi = 0u;
        for (int b = 255; b >= 0; --b) {
            if (run + s_hist[b] >= static_cast<uint32_t>(topk)) {
                hi = static_cast<uint32_t>(b);
                break;
            }
            run += s_hist[b];
        }
        s_hi_bin = hi;
        s_write_idx = run;
    }
    __syncthreads();

    const uint32_t hi_bin = s_hi_bin;
    s_hist[tid] = 0u;
    __syncthreads();
    for (int v = tid; v < vocab_size; v += kThreads) {
        const uint16_t key = srow[v];
        if ((key >> 8) == hi_bin) atomicAdd(&s_hist[key & 0xFFu], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t run = s_write_idx;
        uint32_t lo = 0u;
        for (int b = 255; b >= 0; --b) {
            if (run + s_hist[b] >= static_cast<uint32_t>(topk)) {
                lo = static_cast<uint32_t>(b);
                break;
            }
            run += s_hist[b];
        }
        s_cut_ord = (hi_bin << 8) | lo;
        s_write_idx = 0u;
        s_tie_idx = run;
        out_cut_ord[row] = static_cast<uint16_t>(s_cut_ord);
    }
    __syncthreads();

    const uint32_t cut = s_cut_ord;
    const uint32_t cap = static_cast<uint32_t>(topk);
    for (int v = tid; v < vocab_size; v += kThreads) {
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

__global__ void __launch_bounds__(kThreads) select_topk_f32_k(
    const int vocab_size,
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
    const float* srow = scores_f32 + static_cast<size_t>(row) * vocab_size;
    int32_t* dst = out_ids + static_cast<size_t>(row) * topk;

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
        for (int v = tid; v < vocab_size; v += kThreads) {
            const uint32_t key = f32_to_ord32(srow[v]);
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
    for (int v = tid; v < vocab_size; v += kThreads) {
        const uint32_t key = f32_to_ord32(srow[v]);
        if (key > cut) {
            const uint32_t pos = atomicAdd(&s_write_idx, 1u);
            if (pos < cap) dst[pos] = v;
        } else if (key == cut) {
            const uint32_t pos = atomicAdd(&s_tie_idx, 1u);
            if (pos < cap) dst[pos] = v;
        }
    }
}

__global__ void __launch_bounds__(kThreads) sort_rescore_k(
    const int k_rescore,
    const uint8_t* __restrict__ row_mask,
    int32_t* __restrict__ ids,
    float* __restrict__ vals
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row_mask != nullptr && row_mask[row] == 0u) return;

    __shared__ int32_t s_id[kMaxRescore];
    __shared__ float s_val[kMaxRescore];
    const int tid = static_cast<int>(threadIdx.x);
    int32_t* r_id = ids + static_cast<size_t>(row) * k_rescore;
    float* r_val = vals + static_cast<size_t>(row) * k_rescore;

    int n_pow = 1;
    while (n_pow < k_rescore) n_pow <<= 1;
    for (int i = tid; i < n_pow; i += kThreads) {
        s_id[i] = (i < k_rescore) ? r_id[i] : 0x7FFFFFFF;
        s_val[i] = (i < k_rescore) ? r_val[i] : -INFINITY;
    }
    __syncthreads();

    for (int step = 2; step <= n_pow; step <<= 1) {
        for (int dist = step >> 1; dist > 0; dist >>= 1) {
            for (int i = tid; i < n_pow; i += kThreads) {
                const int partner = i ^ dist;
                if (partner <= i) continue;
                const bool want_desc = ((i & step) == 0);
                const bool i_better = (s_val[i] > s_val[partner])
                    || (s_val[i] == s_val[partner] && s_id[i] < s_id[partner]);
                if (want_desc ? !i_better : i_better) {
                    const float tmp_v = s_val[i];
                    s_val[i] = s_val[partner];
                    s_val[partner] = tmp_v;
                    const int32_t tmp_i = s_id[i];
                    s_id[i] = s_id[partner];
                    s_id[partner] = tmp_i;
                }
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < k_rescore; i += kThreads) {
        r_id[i] = s_id[i];
        r_val[i] = s_val[i];
    }
}

__global__ void __launch_bounds__(128) cert_top1_reduce_k(
    const int grid_cnt, const int hidden_dim, const int k_rescore, const float scale2,
    const Top1Entry* __restrict__ g_top1, const float* __restrict__ x,
    const uint8_t* __restrict__ w_packed, const uint8_t* __restrict__ w_scales,
    int32_t* __restrict__ out_ids, float* __restrict__ out_vals,
    uint8_t* __restrict__ fb_flags, int32_t* __restrict__ fb_count
) {
    __shared__ Top1Entry s_red[4];
    __shared__ int32_t s_best_id;
    __shared__ float s_second_hi;
    __shared__ float s_warp_dot[4];

    const int row = static_cast<int>(blockIdx.x);
    const int num_rows = static_cast<int>(gridDim.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    Top1Entry local = top1_empty();
    for (int g = tid; g < grid_cnt; g += 128) {
        local = top1_merge(local, g_top1[static_cast<size_t>(g) * num_rows + row]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        Top1Entry other;
        other.id = __shfl_xor_sync(0xFFFFFFFFu, local.id, off);
        other.score = __shfl_xor_sync(0xFFFFFFFFu, local.score, off);
        other.hi = __shfl_xor_sync(0xFFFFFFFFu, local.hi, off);
        other.second_hi = __shfl_xor_sync(0xFFFFFFFFu, local.second_hi, off);
        local = top1_merge(local, other);
    }
    if (lane == 0) s_red[wid] = local;
    __syncthreads();

    if (tid == 0) {
        Top1Entry best = top1_empty();
#pragma unroll
        for (int w = 0; w < 4; ++w) best = top1_merge(best, s_red[w]);
        s_best_id = best.id;
        s_second_hi = best.second_hi;
    }
    __syncthreads();

    const int32_t best_id = s_best_id;
    float acc = 0.0f;
    if (best_id >= 0) {
        const int wp_u4 = hidden_dim >> 5;
        const int ws_stride = hidden_dim >> 4;
        const uint4* wrow = reinterpret_cast<const uint4*>(w_packed) + static_cast<size_t>(best_id) * wp_u4;
        const uint8_t* srow = w_scales + static_cast<size_t>(best_id) * ws_stride;
        const float* x_row = x + static_cast<size_t>(row) * hidden_dim;
        for (int j = tid; j < wp_u4; j += 128) {
            const uint4 raw = __ldg(wrow + j);
            const int g0 = j << 1;
            const float sc0 = e4m3_to_f32(__ldg(srow + g0)) * scale2;
            const float sc1 = e4m3_to_f32(__ldg(srow + g0 + 1)) * scale2;
            acc = fmaf(
                sc0,
                nvfp4_dot16(raw.x, raw.y, x_row + (j << 5)),
                fmaf(sc1, nvfp4_dot16(raw.z, raw.w, x_row + (j << 5) + 16), acc)
            );
        }
    }

    acc = warp_sum_f32(acc);
    if (lane == 0) s_warp_dot[wid] = acc;
    __syncthreads();

    if (tid == 0) {
        const float exact = (s_warp_dot[0] + s_warp_dot[1]) + (s_warp_dot[2] + s_warp_dot[3]);
        const bool ok = (best_id >= 0) && (exact > s_second_hi);
        out_ids[static_cast<size_t>(row) * k_rescore] = best_id;
        out_vals[static_cast<size_t>(row) * k_rescore] = exact;
        if (fb_flags != nullptr) fb_flags[row] = ok ? 0u : 1u;
        if (!ok && fb_count != nullptr) atomicAdd(fb_count, 1);
    }
}

__global__ void __launch_bounds__(64) cert_check_k(
    const int num_rows, const int k_rescore, const int use_cascade,
    const float* __restrict__ max_err_2b, const float* __restrict__ max_err_1b,
    const float* __restrict__ max_w_norm, const float* __restrict__ x_norm,
    const float* __restrict__ err_x, const uint16_t* __restrict__ s1_cut_ord,
    const uint16_t* __restrict__ s2_cut_ord, const float* __restrict__ out_vals,
    uint8_t* __restrict__ fb_flags, int32_t* __restrict__ fb_count
) {
    const int row = static_cast<int>(threadIdx.x);
    if (row >= num_rows) return;

    const float kth = out_vals[static_cast<size_t>(row) * k_rescore + (k_rescore - 1)];
    const float xn = x_norm[row];
    const float wn = max_w_norm[0];
    const float e2 = max_err_2b[0];
    const float e1 = max_err_1b[0];
    const float ex = err_x[row];
    const float ex_term_2b = (wn + e2) * ex;
    const float ex_term_1b = (wn + e1) * ex;
    const float ub2 = ord16_upper_f32(s2_cut_ord[row]) + e2 * xn + ex_term_2b;
    const bool fail1 = use_cascade && ((ord16_upper_f32(s1_cut_ord[row]) + e1 * xn + ex_term_1b) > kth);
    const bool need = fail1 || (ub2 > kth);
    fb_flags[row] = need ? 1u : 0u;
    if (need && fb_count != nullptr) atomicAdd(fb_count, 1);
}

__global__ void __launch_bounds__(1) set_i32_k(int32_t* __restrict__ dst, const int32_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *dst = val;
}

}  // namespace hs2

#endif  // HEAD_SCREEN_2B_CHALLENGER_SELECT_CUH
