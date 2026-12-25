// SPDX-License-Identifier: Apache-2.0
// SM121a v2 bitplane K-slab packer, coalesced M=1 screener, and rescored candidate top-K select.
#ifndef HEAD_SCREEN_V2_M1_CUH
#define HEAD_SCREEN_V2_M1_CUH

#include "head_screen_helpers.cuh"
#include "head_screen_v2_select.cuh"

namespace {

constexpr int kHsV2Slab = 256;
constexpr int kHsV2SlabU4 = kHsV2Slab / 128;  // 2 uint4 (32B) per row per slab = 512B per 16-row tile.
constexpr int kHsV2GridDefault = 96;          // 2 CTAs/SM x 48 SMs = 1 exact wave, L2-resident stage buf.

// Repack [V, K/8] row-major bitplane -> [ceil(V/16), K/256, 16, 2 x uint4] coalesced tile layout.
__global__ void __launch_bounds__(kHsThreads) hs_pack_kslab256_k(
    const int V,
    const int K,
    const uint8_t* __restrict__ src,
    uint4* __restrict__ dst
) {
    const int n_slabs = K / kHsV2Slab;
    const int n_vt = (V + 15) / 16;
    const size_t total = static_cast<size_t>(n_vt) * n_slabs * 16 * kHsV2SlabU4;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int col = static_cast<int>(idx & 1u);
    const size_t t1 = idx >> 1;
    const int row_in_tile = static_cast<int>(t1 & 15u);
    const size_t t2 = t1 >> 4;
    const int ks = static_cast<int>(t2 % static_cast<size_t>(n_slabs));
    const int vt = static_cast<int>(t2 / static_cast<size_t>(n_slabs));
    const int v_glob = vt * 16 + row_in_tile;
    if (v_glob >= V) {
        dst[idx] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    const int row_u4 = K >> 7;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(src);
    dst[idx] = src_u4[static_cast<size_t>(v_glob) * row_u4 + ks * kHsV2SlabU4 + col];
}

// Fast coalesced K-slab M=1 screen: 1 warp loads 512B contiguous tile (16 rows x 32B),
// keeps qx in L1, reduces each row via 1 single __shfl_xor_sync(..., 1).
// EMIT_MODE: 1 = write scores_ord, 2 = fused per-CTA certified top-1.
template <int EMIT_MODE>
__global__ void __launch_bounds__(256, 3) hs_bp_screen_m1_v2_k(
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
    HsTop1Entry* __restrict__ g_top1
) {
    __shared__ HsTop1Entry s_w_top1[EMIT_MODE == 2 ? 8 : 1];
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row_in_tile = lane >> 1;
    const int half = lane & 1;
    const int n_slabs = K / kHsV2Slab;
    const int n_vt = (V + 15) / 16;
    const uint64_t pol = hs_evict_first_pol();
    const uint4* qx_u4 = reinterpret_cast<const uint4*>(qx);
    const float sx0 = s_x[0];
    const float xn0 = (EMIT_MODE == 2) ? x_norm[0] : 0.0f;
    const float ex0 = (EMIT_MODE == 2) ? err_x[0] : 0.0f;

    HsTop1Entry best = hs_top1_empty();
    const int vt_step = static_cast<int>(gridDim.x) * 8;
    for (int vt = static_cast<int>(blockIdx.x) * 8 + wid; vt < n_vt; vt += vt_step) {
        const uint4* ts_tile = tile_sign + static_cast<size_t>(vt) * n_slabs * 16 * kHsV2SlabU4;
        const uint4* tm_tile = tile_mag + static_cast<size_t>(vt) * n_slabs * 16 * kHsV2SlabU4;
        uint32_t acc = 0u;

        for (int ks = 0; ks < n_slabs; ++ks) {
            const size_t base_off = static_cast<size_t>(ks) * 16 * kHsV2SlabU4;
            const uint4 sv = hs_ld_evict_u4(ts_tile + base_off + lane, pol);
            const uint4 mv = hs_ld_evict_u4(tm_tile + base_off + lane, pol);
            const uint32_t sw[4] = {sv.x, sv.y, sv.z, sv.w};
            const uint32_t mw[4] = {mv.x, mv.y, mv.z, mv.w};
            const int k_u4_base = (ks << 4) + (half << 3);

#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint4 x0 = __ldg(qx_u4 + k_u4_base + w * 2);
                const uint4 x1 = __ldg(qx_u4 + k_u4_base + w * 2 + 1);
                const uint32_t xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    const uint32_t wt = hs_exp2_s8(sw[w] >> (nb * 4), mw[w] >> (nb * 4), c0_splat, d_mag);
                    acc = hs_dp4a(wt, xv[nb], acc);
                }
            }
        }

        const int32_t sum = static_cast<int32_t>(acc)
            + __shfl_xor_sync(0xFFFFFFFFu, static_cast<int32_t>(acc), 1);
        const int v_glob = vt * 16 + row_in_tile;
        if (half == 0 && v_glob < V) {
            const float score = static_cast<float>(sum) * sx0 * __ldg(row_scale + v_glob);
            if constexpr (EMIT_MODE == 1) {
                scores_ord[v_glob] = hs_f32_to_ord16(score);
            } else if constexpr (EMIT_MODE == 2) {
                const float err_v = __ldg(row_err_2b + v_glob);
                const float wn_v = __ldg(row_norm + v_glob) + err_v;
                const float delta = (err_v * xn0 + wn_v * ex0) * (1.0f + 1e-4f)
                    + fabsf(score) * 1e-5f + 1e-6f;
                HsTop1Entry cand;
                cand.id = v_glob;
                cand.score = score;
                cand.hi = score + delta;
                cand.second_hi = -INFINITY;
                best = hs_top1_merge(best, cand);
            }
        }
    }

    if constexpr (EMIT_MODE == 2) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            HsTop1Entry other;
            other.id = __shfl_xor_sync(0xFFFFFFFFu, best.id, off);
            other.score = __shfl_xor_sync(0xFFFFFFFFu, best.score, off);
            other.hi = __shfl_xor_sync(0xFFFFFFFFu, best.hi, off);
            other.second_hi = __shfl_xor_sync(0xFFFFFFFFu, best.second_hi, off);
            best = hs_top1_merge(best, other);
        }
        if (lane == 0) s_w_top1[wid] = best;
        __syncthreads();
        if (tid == 0) {
            HsTop1Entry cta_best = hs_top1_empty();
#pragma unroll
            for (int w = 0; w < 8; ++w) cta_best = hs_top1_merge(cta_best, s_w_top1[w]);
            g_top1[blockIdx.x] = cta_best;
        }
    }
}

// Fast exact FP32 top-K select from rescored candidate array [M, k_cand] into [M, top_k].
__global__ void __launch_bounds__(kHsThreads) hs_select_cand_to_topk_k(
    const int k_cand,
    const int top_k,
    const uint8_t* __restrict__ row_mask,
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_vals,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row_mask != nullptr && row_mask[row] == 0u) return;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_running;
    __shared__ uint32_t s_write_idx;
    __shared__ uint32_t s_tie_idx;

    const int tid = static_cast<int>(threadIdx.x);
    const int32_t* cids = cand_ids + static_cast<size_t>(row) * k_cand;
    const float* cvals = cand_vals + static_cast<size_t>(row) * k_cand;
    int32_t* oids = out_ids + static_cast<size_t>(row) * top_k;
    float* ovals = out_vals + static_cast<size_t>(row) * top_k;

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
        for (int i = tid; i < k_cand; i += kHsThreads) {
            const uint32_t key = hs_f32_to_ord32(cvals[i]);
            if ((key & pmask) == pval) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t run = s_running;
            uint32_t digit = 0u;
            for (int b = 255; b >= 0; --b) {
                if (run + s_hist[b] >= static_cast<uint32_t>(top_k)) {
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
    const uint32_t cap = static_cast<uint32_t>(top_k);
    for (int i = tid; i < k_cand; i += kHsThreads) {
        const float val = cvals[i];
        const uint32_t key = hs_f32_to_ord32(val);
        if (key > cut) {
            const uint32_t pos = atomicAdd(&s_write_idx, 1u);
            if (pos < cap) { oids[pos] = cids[i]; ovals[pos] = val; }
        } else if (key == cut) {
            const uint32_t pos = atomicAdd(&s_tie_idx, 1u);
            if (pos < cap) { oids[pos] = cids[i]; ovals[pos] = val; }
        }
    }
}

}  // namespace

#endif  // HEAD_SCREEN_V2_M1_CUH