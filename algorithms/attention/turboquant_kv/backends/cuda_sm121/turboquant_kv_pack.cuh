// SPDX-License-Identifier: Apache-2.0
// TurboQuant KV packing kernel (warp-per-vector FWHT-32/64/128, Lloyd-Max, 1-bit QJL).
#ifndef TURBOQUANT_KV_PACK_CUH
#define TURBOQUANT_KV_PACK_CUH

#include "turboquant_kv_helpers.cuh"

namespace {

template <int HEAD_DIM>
__global__ void __launch_bounds__(kTqThreads) turboquant_kv_pack_kernel(
    const int total_vecs,
    const int k_lo,
    const int k_hi,
    const int v_lo,
    const int v_hi,
    const uint32_t seed,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    uint8_t* __restrict__ k_mse_packed,
    uint8_t* __restrict__ k_qjl_packed,
    float* __restrict__ k_params,
    uint8_t* __restrict__ v_code_packed,
    float* __restrict__ v_norms
) {
    constexpr int kBlocks = (HEAD_DIM >= 128) ? (HEAD_DIM / 128) : 1;
    constexpr int kBlockLen = HEAD_DIM / kBlocks;
    constexpr int kBlockVec = kBlockLen / 32;
    constexpr int kLaneElems = HEAD_DIM / 32;
    constexpr int kHalf = HEAD_DIM / 2;

    __shared__ uint8_t shared_codes[kTqWarpsPerBlock][HEAD_DIM];

    const int warp_in_block = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int vec_idx = static_cast<int>(blockIdx.x) * kTqWarpsPerBlock + warp_in_block;
    if (vec_idx >= total_vecs) return;

    const float sqrt_d = sqrtf(static_cast<float>(HEAD_DIM));
    const float inv_sqrt_d = rsqrtf(static_cast<float>(HEAD_DIM));
    const int k_stride_b = tq_packed_bytes(HEAD_DIM, k_lo, k_hi);
    const int v_stride_b = tq_packed_bytes(HEAD_DIM, v_lo, v_hi);
    const int qjl_stride_b = HEAD_DIM / 8;
    const int k_lo_bytes = (kHalf * k_lo) / 8;
    const int v_lo_bytes = (kHalf * v_lo) / 8;
    const float* const k_src = k_raw + static_cast<size_t>(vec_idx) * static_cast<size_t>(HEAD_DIM);
    const float* const v_src = v_raw + static_cast<size_t>(vec_idx) * static_cast<size_t>(HEAD_DIM);
    uint8_t* const s_buf = shared_codes[warp_in_block];

    float k_vals[kLaneElems];
    float k_sq = 0.0f;

#pragma unroll
    for (int blk = 0; blk < kBlocks; ++blk) {
        const int base = blk * kBlockLen + lane * kBlockVec;

#pragma unroll
        for (int i = 0; i < kBlockVec; ++i) {
            const float val = __ldg(k_src + base + i);
            k_vals[blk * kBlockVec + i] = val;
            k_sq = fmaf(val, val, k_sq);
        }
    }

    const float k_norm = sqrtf(tq_warp_sum(k_sq));
    const float inv_k = (k_norm > 0.0f) ? (1.0f / k_norm) : 0.0f;

#pragma unroll
    for (int i = 0; i < kLaneElems; ++i) {
        k_vals[i] *= inv_k;
    }

    tq_warp_rht_forward<HEAD_DIM>(k_vals, lane, seed, 0u);

    float k_res[kLaneElems];
    float res_sq = 0.0f;

#pragma unroll
    for (int blk = 0; blk < kBlocks; ++blk) {
        const int base = blk * kBlockLen + lane * kBlockVec;

#pragma unroll
        for (int i = 0; i < kBlockVec; ++i) {
            const int coord = base + i;
            const int idx = blk * kBlockVec + i;
            const int bits = (coord < kHalf) ? k_lo : k_hi;
            const int code = tq_quantize_scalar(k_vals[idx] * sqrt_d, bits);
            const float recon = tq_dev_codebook(bits)[code] * inv_sqrt_d;
            s_buf[coord] = static_cast<uint8_t>(code);
            k_res[idx] = k_vals[idx] - recon;
            res_sq = fmaf(k_res[idx], k_res[idx], res_sq);
        }
    }

    __syncwarp();
    uint8_t* const k_mse_dst = k_mse_packed + static_cast<size_t>(vec_idx) * static_cast<size_t>(k_stride_b);
    tq_pack_bits_warp(s_buf, kHalf, k_lo, lane, k_mse_dst);
    tq_pack_bits_warp(s_buf + kHalf, kHalf, k_hi, lane, k_mse_dst + k_lo_bytes);
    __syncwarp();

    const float gamma = sqrtf(tq_warp_sum(res_sq));
    tq_warp_rht_forward<HEAD_DIM>(k_res, lane, seed, 1u);

#pragma unroll
    for (int blk = 0; blk < kBlocks; ++blk) {
        const int base = blk * kBlockLen + lane * kBlockVec;

#pragma unroll
        for (int i = 0; i < kBlockVec; ++i) {
            s_buf[base + i] = (k_res[blk * kBlockVec + i] >= 0.0f) ? 1u : 0u;
        }
    }

    __syncwarp();
    uint8_t* const k_qjl_dst = k_qjl_packed + static_cast<size_t>(vec_idx) * static_cast<size_t>(qjl_stride_b);
    tq_pack_bits_warp(s_buf, HEAD_DIM, 1, lane, k_qjl_dst);

    if (lane == 0) {
        k_params[static_cast<size_t>(vec_idx) * 2 + 0] = k_norm;
        k_params[static_cast<size_t>(vec_idx) * 2 + 1] = gamma;
    }

    float v_vals[kLaneElems];
    float v_sq = 0.0f;

#pragma unroll
    for (int blk = 0; blk < kBlocks; ++blk) {
        const int base = blk * kBlockLen + lane * kBlockVec;

#pragma unroll
        for (int i = 0; i < kBlockVec; ++i) {
            const float val = __ldg(v_src + base + i);
            v_vals[blk * kBlockVec + i] = val;
            v_sq = fmaf(val, val, v_sq);
        }
    }

    const float v_norm = sqrtf(tq_warp_sum(v_sq));
    const float inv_v = (v_norm > 0.0f) ? (1.0f / v_norm) : 0.0f;

#pragma unroll
    for (int i = 0; i < kLaneElems; ++i) {
        v_vals[i] *= inv_v;
    }

    tq_warp_rht_forward<HEAD_DIM>(v_vals, lane, seed, 0u);
    __syncwarp();

#pragma unroll
    for (int blk = 0; blk < kBlocks; ++blk) {
        const int base = blk * kBlockLen + lane * kBlockVec;

#pragma unroll
        for (int i = 0; i < kBlockVec; ++i) {
            const int coord = base + i;
            const int bits = (coord < kHalf) ? v_lo : v_hi;
            s_buf[coord] = static_cast<uint8_t>(tq_quantize_scalar(v_vals[blk * kBlockVec + i] * sqrt_d, bits));
        }
    }

    __syncwarp();
    uint8_t* const v_dst = v_code_packed + static_cast<size_t>(vec_idx) * static_cast<size_t>(v_stride_b);
    tq_pack_bits_warp(s_buf, kHalf, v_lo, lane, v_dst);
    tq_pack_bits_warp(s_buf + kHalf, kHalf, v_hi, lane, v_dst + v_lo_bytes);

    if (lane == 0) {
        v_norms[vec_idx] = v_norm;
    }
}

}  // namespace

#endif  // TURBOQUANT_KV_PACK_CUH
