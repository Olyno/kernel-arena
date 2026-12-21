/* Shared device helpers for the fused sampler kernels: order-preserving float
   ordering, block-wide exclusive scans with descending bin order, and the
   warp reduction shapes the split and radix kernels reuse. Every helper keeps
   the exact shuffle and combine order of the original inline code, so results
   stay bit-exact, including tie-breaking by the smallest vocabulary id.
*/
#ifndef FUSED_SAMPLER_HELPERS_CUH
#define FUSED_SAMPLER_HELPERS_CUH

#include <cuda_runtime.h>
#include <stdint.h>

namespace fs {

__device__ __forceinline__ uint32_t fs_float_to_ord(float f) {
    if (!(f == f)) return 0u;
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float fs_ord_to_float(uint32_t ord) {
    const uint32_t mask = (ord & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(ord ^ mask);
}

__device__ __forceinline__ uint32_t block_exclusive_desc_scan_256(
    int tid, uint32_t count_desc, uint32_t (&warp_totals)[8]
) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    uint32_t inc = count_desc;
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

    const uint32_t warp_off = (warp > 0) ? warp_totals[warp - 1] : 0u;
    return warp_off + (inc - count_desc);
}

__device__ __forceinline__ uint32_t block_exclusive_scan_u32_256(
    int tid, uint32_t val, uint32_t (&warp_totals)[8]
) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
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

    const uint32_t warp_off = (warp > 0) ? warp_totals[warp - 1] : 0u;
    return warp_off + (inc - val);
}

/* Reduce (max value, smallest-id tie-break) across all 32 lanes of a warp. */
__device__ __forceinline__ void fs_warp_top_pair(float& m, int& id) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, m, off);
        const int oi = __shfl_down_sync(0xffffffffu, id, off);
        if (ov > m || (ov == m && oi < id)) {
            m = ov;
            id = oi;
        }
    }
}

/* Combine the eight per-warp winners living in lanes 0..7 of warp 0. */
__device__ __forceinline__ void fs_warp8_top_pair(float& m, int& id) {
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, m, off);
        const int oi = __shfl_down_sync(0xffffffffu, id, off);
        if (ov > m || (ov == m && oi < id)) {
            m = ov;
            id = oi;
        }
    }
}

/* Sum a per-thread partial over the block: warp butterfly, per-warp staging
   into scratch (which must be callable by every thread, barriers included),
   then the eight-partial combine. The returned value is meaningful on thread 0
   only; the addition order matches the original inline reduction. */
__device__ __forceinline__ float fs_block_sum(int tid, int lane, int warp,
                                              float local_sum, float* scratch) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_down_sync(0xffffffffu, local_sum, off);
    }
    if (lane == 0) scratch[warp] = local_sum;
    __syncthreads();

    if (warp == 0) {
        float gs = (lane < 8) ? scratch[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            gs += __shfl_down_sync(0xffffffffu, gs, off);
        }
        if (lane == 0) return gs;
    }
    (void)tid;
    return 0.0f;
}

}  // namespace fs

#endif  // FUSED_SAMPLER_HELPERS_CUH
