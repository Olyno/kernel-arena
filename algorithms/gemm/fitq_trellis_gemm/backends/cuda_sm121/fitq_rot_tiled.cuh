#pragma once

// Higher-occupancy 2D-tiled FlatQuant + sign-Hadamard prologue for SM121a.
// Launches grid = (M, K_chunks) with 8 warps/CTA (1024 elements/CTA), preserving
// the exact 1-warp register-only float4 FWHT-128 path and deterministic sum_x reduce.

#include "fitq_rot_prologue.cuh"

namespace fitq2 {

constexpr int PREP_ROT_WARPS = 8;
constexpr int PREP_ROT_THREADS = PREP_ROT_WARPS * 32;
constexpr int PREP_ROT_CHUNK_ELEMS = PREP_ROT_WARPS * 128;

// Stage 1: rotate [M, K] -> XOR-swizzled FP16 x_h[M, K] and write per-chunk partial sums.
__global__ void __launch_bounds__(PREP_ROT_THREADS)
fitq_prep_x_rot_tiled_kernel(
    const int M,
    const int K,
    const int k_chunks,
    const int eff_block,
    const float* __restrict__ in_scale,
    const float* __restrict__ signs,
    const float* __restrict__ x,
    __half* __restrict__ x_h,
    float* __restrict__ partial_sum_x
) {
    const int row = static_cast<int>(blockIdx.x);
    const int chunk = static_cast<int>(blockIdx.y);
    if (row >= M || chunk >= k_chunks) return;

    __shared__ float s_part[PREP_ROT_WARPS];

    const int tx = static_cast<int>(threadIdx.x);
    const int lane = tx & 31;
    const int warp = tx >> 5;
    const int swz_off = (row & 7) << 3;
    const int k_base = chunk * PREP_ROT_CHUNK_ELEMS + warp * 128;
    const float* x_row = x + static_cast<size_t>(row) * static_cast<size_t>(K);
    __half* xh_row = x_h + static_cast<size_t>(row) * static_cast<size_t>(K);

    float local_sum = 0.0f;
    if (k_base < K) {
        const float4 fv = load_rot_x128_warp(k_base, K, eff_block, lane, in_scale, signs, x_row);
        const int col = k_base + (lane << 2);
        if (col < K) {
            const __half2 h01 = __floats2half2_rn(fv.x, fv.y);
            const __half2 h23 = __floats2half2_rn(fv.z, fv.w);
            const float2 f01 = __half22float2(h01);
            const float2 f23 = __half22float2(h23);
            local_sum = (f01.x + f01.y) + (f23.x + f23.y);

            const uint2 pair = make_uint2(
                *reinterpret_cast<const unsigned*>(&h01),
                *reinterpret_cast<const unsigned*>(&h23)
            );
            *reinterpret_cast<uint2*>(xh_row + (col & ~63) + ((col & 63) ^ swz_off)) = pair;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
    }

    if (lane == 0) s_part[warp] = local_sum;
    __syncthreads();

    if (tx == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < PREP_ROT_WARPS; ++i) {
            total += s_part[i];
        }
        const size_t part_idx = static_cast<size_t>(row) * static_cast<size_t>(k_chunks) + chunk;
        partial_sum_x[part_idx] = total;
    }
}

// Stage 2: deterministic warp-per-row reduction of partial_sum_x[M, k_chunks] -> sum_x[M].
__global__ void __launch_bounds__(PREP_ROT_THREADS)
fitq_reduce_sum_x_kernel(
    const int M,
    const int k_chunks,
    const float* __restrict__ partial_sum_x,
    float* __restrict__ sum_x
) {
    const int tx = static_cast<int>(threadIdx.x);
    const int lane = tx & 31;
    const int warp = tx >> 5;
    const int row = static_cast<int>(blockIdx.x) * PREP_ROT_WARPS + warp;
    if (row >= M) return;

    const float* row_part = partial_sum_x + static_cast<size_t>(row) * static_cast<size_t>(k_chunks);
    float acc = 0.0f;
    for (int idx = lane; idx < k_chunks; idx += 32) {
        acc += row_part[idx];
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }

    if (lane == 0) sum_x[row] = acc;
}

}  // namespace fitq2
