// Shared helpers, workspace view, exact 64-slot order restorer, and fallback radix kernel
// for the early-cutoff split-radix fused sampler.
#pragma once

#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace rc {

static constexpr int kMaxRows = 64;
static constexpr int kSplits = 24;
static constexpr int kMaxK = 64;
static constexpr int kMaxRegElems = 32;
static constexpr unsigned kWsAlign = 256u;

__host__ __device__ inline bool single_path(int rows, int vocab) {
    return rows >= 1 && rows <= kMaxRows && (vocab & 3) == 0 &&
           vocab >= 256 && vocab <= 196608;
}

__host__ __device__ inline size_t align256(size_t v) {
    return (v + static_cast<size_t>(kWsAlign - 1u)) & ~static_cast<size_t>(kWsAlign - 1u);
}

__host__ __device__ inline size_t ws_off_maxv(int rows) {
    return align256(static_cast<size_t>(rows) * kSplits * kMaxK * sizeof(float));
}
__host__ __device__ inline size_t ws_off_maxid(int rows) {
    return ws_off_maxv(rows) + align256(static_cast<size_t>(rows) * kSplits * sizeof(float));
}
__host__ __device__ inline size_t ws_off_done(int rows) {
    return ws_off_maxid(rows) + align256(static_cast<size_t>(rows) * kSplits * sizeof(int));
}
__host__ __device__ inline size_t ws_off_early(int rows) {
    return ws_off_done(rows) + align256(static_cast<size_t>(rows) * sizeof(int));
}
__host__ __device__ inline unsigned long long ws_bytes(int rows, int vocab) {
    if (!single_path(rows, vocab)) return 0ull;
    return static_cast<unsigned long long>(
        align256(ws_off_early(rows) + static_cast<size_t>(rows) * kSplits * sizeof(int)));
}

struct WsView {
    float* cand_val;
    float* split_max_v;
    int* split_max_id;
    int* row_done;
    int* split_early_cnt;
};

__host__ __device__ inline WsView ws_view(char* base, int rows) {
    WsView v;
    v.cand_val = reinterpret_cast<float*>(base);
    v.split_max_v = reinterpret_cast<float*>(base + ws_off_maxv(rows));
    v.split_max_id = reinterpret_cast<int*>(base + ws_off_maxid(rows));
    v.row_done = reinterpret_cast<int*>(base + ws_off_done(rows));
    v.split_early_cnt = reinterpret_cast<int*>(base + ws_off_early(rows));
    return v;
}

__device__ __forceinline__ uint32_t float_to_ord(float f) {
    if (!(f == f)) return 0u;
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float ord_to_float(uint32_t ord) {
    const uint32_t mask = (ord & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(ord ^ mask);
}

__device__ __forceinline__ uint32_t block_excl_scan_256(
    int tid, uint32_t val, uint32_t (&warp_totals)[8]
) {
    const int lane = tid & 31, warp = tid >> 5;
    uint32_t inc = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t other = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) inc += other;
    }
    if (lane == 31) warp_totals[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        uint32_t wt = (lane < 8) ? warp_totals[lane] : 0u;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const uint32_t other = __shfl_up_sync(0xffffffffu, wt, off);
            if (lane >= off) wt += other;
        }
        if (lane < 8) warp_totals[lane] = wt;
    }
    __syncthreads();
    return ((warp > 0) ? warp_totals[warp - 1] : 0u) + (inc - val);
}

__device__ __forceinline__ void warp_top_pair(float& m, int& id) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, m, off);
        const int oi = __shfl_down_sync(0xffffffffu, id, off);
        if (ov > m || (ov == m && oi < id)) { m = ov; id = oi; }
    }
}

__device__ __forceinline__ void warp8_top_pair(float& m, int& id) {
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, m, off);
        const int oi = __shfl_down_sync(0xffffffffu, id, off);
        if (ov > m || (ov == m && oi < id)) { m = ov; id = oi; }
    }
}

__device__ __forceinline__ float block_sum(int lane, int warp, float local_sum, float* scratch) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_down_sync(0xffffffffu, local_sum, off);
    if (lane == 0) scratch[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float gs = (lane < 8) ? scratch[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) gs += __shfl_down_sync(0xffffffffu, gs, off);
        if (lane == 0) return gs;
    }
    return 0.0f;
}

// Restores exact [> split_kth] then [== split_kth] order in ascending original index within 1 warp,
// preserving the frozen split-radix candidate layout bitwise (handles -inf, -1e30f, -0.0f, NaN).
__device__ __forceinline__ void restore_split_order_64(
    int lane, int cand_cnt, int k_cap, float* __restrict__ dst
) {
    if (cand_cnt <= 0 || k_cap <= 0) return;
    const bool v0 = (lane < cand_cnt), v1 = ((lane + 32) < cand_cnt);
    const uint32_t o0 = v0 ? float_to_ord(dst[lane]) : 0u;
    const uint32_t o1 = v1 ? float_to_ord(dst[lane + 32]) : 0u;
    uint32_t kth = 0u;
    for (int j = 0; j < cand_cnt; ++j) {
        const uint32_t oj = __shfl_sync(0xffffffffu, (j < 32) ? o0 : o1, j & 31);
        const int ng = __popc(__ballot_sync(0xffffffffu, v0 && o0 > oj)) +
                       __popc(__ballot_sync(0xffffffffu, v1 && o1 > oj));
        if (ng < k_cap) {
            const int ne = __popc(__ballot_sync(0xffffffffu, v0 && o0 == oj)) +
                           __popc(__ballot_sync(0xffffffffu, v1 && o1 == oj));
            if (ng + ne >= k_cap) { kth = oj; break; }
        }
    }
    const uint32_t m_gt0 = __ballot_sync(0xffffffffu, v0 && o0 > kth);
    const uint32_t m_gt1 = __ballot_sync(0xffffffffu, v1 && o1 > kth);
    const uint32_t m_eq0 = __ballot_sync(0xffffffffu, v0 && o0 == kth);
    const uint32_t m_eq1 = __ballot_sync(0xffffffffu, v1 && o1 == kth);
    const int n_gt0 = __popc(m_gt0), n_eq0 = __popc(m_eq0), n_gt = n_gt0 + __popc(m_gt1);
    const uint32_t below = (lane == 0) ? 0u : ((1u << lane) - 1u);
    __syncwarp();
    if (v0) {
        if (o0 > kth) dst[__popc(m_gt0 & below)] = ord_to_float(o0);
        else if (o0 == kth) { const int p = n_gt + __popc(m_eq0 & below); if (p < k_cap) dst[p] = ord_to_float(o0); }
    }
    if (v1) {
        if (o1 > kth) dst[n_gt0 + __popc(m_gt1 & below)] = ord_to_float(o1);
        else if (o1 == kth) { const int p = n_gt + n_eq0 + __popc(m_eq1 & below); if (p < k_cap) dst[p] = ord_to_float(o1); }
    }
    if (lane + k_cap < kMaxK) dst[lane + k_cap] = -1e30f;
    if (lane + 32 + k_cap < kMaxK) dst[lane + 32 + k_cap] = -1e30f;
}

__global__ void __launch_bounds__(256) radix_fallback_kernel(
    int rows, int vocab, int top_k, float temp,
    const float* __restrict__ logits, float* __restrict__ out
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows || vocab <= 0) return;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const float* __restrict__ row = logits + static_cast<size_t>(r) * static_cast<size_t>(vocab);
    const int k_cap_raw = (top_k < kMaxK) ? top_k : kMaxK;
    const int k_cap = (k_cap_raw < vocab) ? k_cap_raw : vocab;
    const float inv_temp = (temp > 0.0f) ? (1.0f / temp) : 1.0f;

    __shared__ uint32_t sh_hist[256], sh_wt[8], sh_prefix, sh_rem_k;
    __shared__ float sh_max[8];
    __shared__ int sh_id[8];
    sh_hist[tid] = 0u;
    if (tid == 0) { sh_prefix = 0u; sh_rem_k = static_cast<uint32_t>(k_cap); }
    __syncthreads();

    float local_m = -1e30f; int local_id = 0x7fffffff;
    for (int v = tid; v < vocab; v += 256) {
        const float lv = __ldg(row + v);
        if (lv > local_m || (lv == local_m && v < local_id)) { local_m = lv; local_id = v; }
        atomicAdd(&sh_hist[float_to_ord(lv) >> 24], 1u);
    }
    warp_top_pair(local_m, local_id);
    if (lane == 0) { sh_max[warp] = local_m; sh_id[warp] = local_id; }
    __syncthreads();
    if (warp == 0) {
        float gm = (lane < 8) ? sh_max[lane] : -1e30f;
        int gid = (lane < 8) ? sh_id[lane] : 0x7fffffff;
        warp8_top_pair(gm, gid);
        if (lane == 0) { sh_max[0] = gm; sh_id[0] = gid; }
    }
    const int bin_desc = 255 - tid;
    {
        const uint32_t cnt = sh_hist[bin_desc];
        const uint32_t excl = block_excl_scan_256(tid, cnt, sh_wt);
        const uint32_t rem = sh_rem_k;
        if (rem > 0u && excl < rem && excl + cnt >= rem) { sh_prefix = static_cast<uint32_t>(bin_desc) << 24; sh_rem_k = rem - excl; }
    }
    __syncthreads();
#pragma unroll
    for (int shift = 16; shift >= 0; shift -= 8) {
        sh_hist[tid] = 0u; __syncthreads();
        const uint32_t prefix = sh_prefix;
        const uint32_t hi_mask = (shift == 16) ? 0xFF000000u : ((shift == 8) ? 0xFFFF0000u : 0xFFFFFF00u);
        for (int v = tid; v < vocab; v += 256) {
            const uint32_t ord = float_to_ord(__ldg(row + v));
            if ((ord & hi_mask) == prefix) atomicAdd(&sh_hist[(ord >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        const uint32_t cnt = sh_hist[bin_desc];
        const uint32_t excl = block_excl_scan_256(tid, cnt, sh_wt);
        const uint32_t rem = sh_rem_k;
        if (rem > 0u && excl < rem && excl + cnt >= rem) { sh_prefix = prefix | (static_cast<uint32_t>(bin_desc) << shift); sh_rem_k = rem - excl; }
        __syncthreads();
    }
    const uint32_t cutoff_ord = sh_prefix, tie_take = sh_rem_k;
    const float top1_v = sh_max[0], cutoff_f = ord_to_float(cutoff_ord);
    float local_sum = 0.0f;
    for (int v = tid; v < vocab; v += 256) {
        const float lv = __ldg(row + v);
        if (float_to_ord(lv) > cutoff_ord) local_sum += expf((lv - top1_v) * inv_temp);
    }
    float gs = block_sum(lane, warp, local_sum, sh_max);
    if (tid == 0) {
        gs += static_cast<float>(tie_take) * expf((cutoff_f - top1_v) * inv_temp);
        out[static_cast<size_t>(r) * 2u + 0u] = static_cast<float>(sh_id[0]);
        out[static_cast<size_t>(r) * 2u + 1u] = 1.0f / gs;
    }
}

}  // namespace rc
