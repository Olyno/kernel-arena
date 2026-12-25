// SPDX-License-Identifier: Apache-2.0
// Selection, pruning, and certified top-1 reduction kernels for SM121a v2 LM head screener.
#ifndef HEAD_SCREEN_V2_SELECT_CUH
#define HEAD_SCREEN_V2_SELECT_CUH

#include "head_screen_helpers.cuh"
#include "head_screen_stages.cuh"

namespace {

struct alignas(16) HsTop1Entry {
    int32_t id;
    float score;
    float hi;
    float second_hi;
};

__device__ __forceinline__ HsTop1Entry hs_top1_empty() {
    HsTop1Entry entry;
    entry.id = -1;
    entry.score = -INFINITY;
    entry.hi = -INFINITY;
    entry.second_hi = -INFINITY;
    return entry;
}

__device__ __forceinline__ HsTop1Entry hs_top1_merge(const HsTop1Entry a, const HsTop1Entry b) {
    if (a.id < 0) return b;
    if (b.id < 0) return a;

    const bool take_a = (a.score > b.score) || (a.score == b.score && a.id < b.id);
    HsTop1Entry out;
    if (take_a) {
        out.id = a.id;
        out.score = a.score;
        out.hi = a.hi;
        out.second_hi = fmaxf(a.second_hi, fmaxf(b.hi, b.second_hi));
    } else {
        out.id = b.id;
        out.score = b.score;
        out.hi = b.hi;
        out.second_hi = fmaxf(b.second_hi, fmaxf(a.hi, a.second_hi));
    }
    return out;
}

__device__ __forceinline__ void hs_top1_warp_reduce(HsTop1Entry& val) {
#pragma unroll
    for (int off = 16; off >= 4; off >>= 1) {
        HsTop1Entry other;
        other.id = __shfl_xor_sync(0xFFFFFFFFu, val.id, off);
        other.score = __shfl_xor_sync(0xFFFFFFFFu, val.score, off);
        other.hi = __shfl_xor_sync(0xFFFFFFFFu, val.hi, off);
        other.second_hi = __shfl_xor_sync(0xFFFFFFFFu, val.second_hi, off);
        val = hs_top1_merge(val, other);
    }
}

__device__ __forceinline__ uint32_t hs_prune_warp_to_l(
    uint64_t* __restrict__ row_buf,
    const int cnt,
    const int l_cta
) {
    constexpr int kMaxPerLane = 9;  // 9 * 32 = 288 >= 272 (L_CTA <= 80 + 192).
    const int lane = static_cast<int>(threadIdx.x) & 31;
    uint64_t vals[kMaxPerLane];
    uint32_t lo = 0xFFFFFFFFu;
    uint32_t hi = 0u;

#pragma unroll
    for (int i = 0; i < kMaxPerLane; ++i) {
        const int idx = i * 32 + lane;
        const uint64_t item = (idx < cnt) ? row_buf[idx] : 0ull;
        vals[i] = item;
        if (idx < cnt) {
            const uint32_t key = static_cast<uint32_t>(item >> 32);
            if (key < lo) lo = key;
            if (key > hi) hi = key;
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t olo = __shfl_xor_sync(0xFFFFFFFFu, lo, off);
        const uint32_t ohi = __shfl_xor_sync(0xFFFFFFFFu, hi, off);
        if (olo < lo) lo = olo;
        if (ohi > hi) hi = ohi;
    }

    uint32_t cut = lo;
    uint32_t gt_tot = 0u;
    for (int it = 0; it < 32; ++it) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        int gt = 0;
        int ge = 0;
#pragma unroll
        for (int i = 0; i < kMaxPerLane; ++i) {
            const int idx = i * 32 + lane;
            const bool active = (idx < cnt);
            const uint32_t key = static_cast<uint32_t>(vals[i] >> 32);
            gt += __popc(__ballot_sync(0xFFFFFFFFu, active && key > mid));
            ge += __popc(__ballot_sync(0xFFFFFFFFu, active && key >= mid));
        }
        if (gt < l_cta && ge >= l_cta) {
            cut = mid;
            gt_tot = static_cast<uint32_t>(gt);
            break;
        }
        if (gt >= l_cta) {
            lo = mid + 1u;
        } else {
            hi = (mid > 0u) ? (mid - 1u) : 0u;
        }
        if (lo >= hi) {
            cut = lo;
            int gt_f = 0;
#pragma unroll
            for (int i = 0; i < kMaxPerLane; ++i) {
                const int idx = i * 32 + lane;
                const bool active = (idx < cnt);
                const uint32_t key = static_cast<uint32_t>(vals[i] >> 32);
                gt_f += __popc(__ballot_sync(0xFFFFFFFFu, active && key > cut));
            }
            gt_tot = static_cast<uint32_t>(gt_f);
            break;
        }
    }

    uint32_t pos_gt = 0u;
    uint32_t pos_eq = gt_tot;
#pragma unroll
    for (int i = 0; i < kMaxPerLane; ++i) {
        const int idx = i * 32 + lane;
        const bool active = (idx < cnt);
        const uint32_t key = static_cast<uint32_t>(vals[i] >> 32);
        const uint32_t m_gt = __ballot_sync(0xFFFFFFFFu, active && key > cut);
        const uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, active && key == cut);
        const uint32_t lane_mask = (1u << lane) - 1u;
        if (active && key > cut) {
            const uint32_t dst = pos_gt + static_cast<uint32_t>(__popc(m_gt & lane_mask));
            if (dst < static_cast<uint32_t>(l_cta)) row_buf[dst] = vals[i];
        } else if (active && key == cut) {
            const uint32_t dst = pos_eq + static_cast<uint32_t>(__popc(m_eq & lane_mask));
            if (dst < static_cast<uint32_t>(l_cta)) row_buf[dst] = vals[i];
        }
        pos_gt += static_cast<uint32_t>(__popc(m_gt));
        pos_eq += static_cast<uint32_t>(__popc(m_eq));
    }
    return cut;
}

// Reduce G per-CTA top-1 entries per row, verify exact NVFP4 score against second_hi,
// write out_ids[r*k_rescore], out_vals[r*k_rescore], fb_flags[r], and fb_count.
__global__ void __launch_bounds__(128) hs_cert_top1_reduce_k(
    const int G,
    const int K,
    const int k_rescore,
    const float scale2,
    const HsTop1Entry* __restrict__ g_top1,
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scales,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    uint8_t* __restrict__ fb_flags,
    int32_t* __restrict__ fb_count
) {
    __shared__ HsTop1Entry s_red[4];
    __shared__ int32_t s_best_id;
    __shared__ float s_second_hi;
    __shared__ float s_warp_dot[4];

    const int row = static_cast<int>(blockIdx.x);
    const int M = static_cast<int>(gridDim.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    HsTop1Entry local = hs_top1_empty();
    for (int g = tid; g < G; g += 128) {
        const HsTop1Entry cur = g_top1[static_cast<size_t>(g) * M + row];
        local = hs_top1_merge(local, cur);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        HsTop1Entry other;
        other.id = __shfl_xor_sync(0xFFFFFFFFu, local.id, off);
        other.score = __shfl_xor_sync(0xFFFFFFFFu, local.score, off);
        other.hi = __shfl_xor_sync(0xFFFFFFFFu, local.hi, off);
        other.second_hi = __shfl_xor_sync(0xFFFFFFFFu, local.second_hi, off);
        local = hs_top1_merge(local, other);
    }
    if (lane == 0) s_red[wid] = local;
    __syncthreads();

    if (tid == 0) {
        HsTop1Entry best = hs_top1_empty();
#pragma unroll
        for (int w = 0; w < 4; ++w) best = hs_top1_merge(best, s_red[w]);
        s_best_id = best.id;
        s_second_hi = best.second_hi;
    }
    __syncthreads();

    const int32_t best_id = s_best_id;
    float acc = 0.0f;
    if (best_id >= 0) {
        const int wp_u4 = K >> 5;
        const int ws_stride = K >> 4;
        const uint4* wrow = reinterpret_cast<const uint4*>(w_packed) + static_cast<size_t>(best_id) * wp_u4;
        const uint8_t* srow = w_scales + static_cast<size_t>(best_id) * ws_stride;
        const float* x_row = x + static_cast<size_t>(row) * K;
        for (int j = tid; j < wp_u4; j += 128) {
            const uint4 raw = __ldg(wrow + j);
            const int g0 = j << 1;
            const float sc0 = hs_e4m3_to_f32(__ldg(srow + g0)) * scale2;
            const float sc1 = hs_e4m3_to_f32(__ldg(srow + g0 + 1)) * scale2;
            const float* xp = x_row + (j << 5);
            const float gsum0 = hs_nvfp4_dot16(raw.x, raw.y, xp);
            const float gsum1 = hs_nvfp4_dot16(raw.z, raw.w, xp + 16);
            acc = fmaf(sc0, gsum0, fmaf(sc1, gsum1, acc));
        }
    }
    acc = hs_warp_sum_f32(acc);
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

// 4-pass 8-bit radix top-K select over compact per-row uint64_t (ord32 << 32 | id) buffer.
__global__ void __launch_bounds__(kHsThreads) hs_cta_cand_reduce_k(
    const int n_items,
    const int k_cand,
    const uint64_t* __restrict__ g_cand_row_major,
    int32_t* __restrict__ out_ids
) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_running;
    __shared__ uint32_t s_write_idx;
    __shared__ uint32_t s_tie_idx;

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const uint64_t* src = g_cand_row_major + static_cast<size_t>(row) * static_cast<size_t>(n_items);
    int32_t* dst = out_ids + static_cast<size_t>(row) * static_cast<size_t>(k_cand);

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
        for (int i = tid; i < n_items; i += kHsThreads) {
            const uint64_t item = src[i];
            if (item == 0ull) continue;
            const uint32_t key = static_cast<uint32_t>(item >> 32);
            if ((key & pmask) == pval) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t run = s_running;
            uint32_t digit = 0u;
            for (int b = 255; b >= 0; --b) {
                if (run + s_hist[b] >= static_cast<uint32_t>(k_cand)) {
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
    const uint32_t cap = static_cast<uint32_t>(k_cand);
    for (int i = tid; i < n_items; i += kHsThreads) {
        const uint64_t item = src[i];
        if (item == 0ull) continue;
        const uint32_t key = static_cast<uint32_t>(item >> 32);
        const int32_t id = static_cast<int32_t>(item & 0xFFFFFFFFu);
        if (key > cut) {
            const uint32_t pos = atomicAdd(&s_write_idx, 1u);
            if (pos < cap) dst[pos] = id;
        } else if (key == cut) {
            const uint32_t pos = atomicAdd(&s_tie_idx, 1u);
            if (pos < cap) dst[pos] = id;
        }
    }
    __syncthreads();

    for (int i = tid; i < k_cand; i += kHsThreads) {
        if (static_cast<uint32_t>(i) >= s_tie_idx) dst[i] = -1;
    }
}

}  // namespace

#endif  // HEAD_SCREEN_V2_SELECT_CUH