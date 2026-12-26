// SPDX-License-Identifier: Apache-2.0
// SM121a champion: TurboQuant 2.5-3.5-bit Hadamard-rotated KV packing and fused attention.
// Uses online warp FWHT-32/64/128 transforms, Gaussian Lloyd-Max codebooks, and 1-bit unbiased
// QJL residual directional sign correction. Zero PTX spills, zero odd-UR descriptors.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "turboquant_kv_helpers.cuh"
#include "turboquant_kv_pack.cuh"

namespace {

template <int HEAD_DIM>
__global__ void __launch_bounds__(kTqThreads) turboquant_kv_attention_kernel(
    const int num_queries,
    const int num_kv,
    const int q_heads,
    const int kv_heads,
    const int k_lo,
    const int k_hi,
    const int v_lo,
    const int v_hi,
    const uint32_t seed,
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_mse_packed,
    const uint8_t* __restrict__ k_qjl_packed,
    const float* __restrict__ k_params,
    const uint8_t* __restrict__ v_code_packed,
    const float* __restrict__ v_norms,
    float* __restrict__ out
) {
    constexpr int kBlocks = (HEAD_DIM >= 128) ? (HEAD_DIM / 128) : 1;
    constexpr int kBlockLen = HEAD_DIM / kBlocks;
    constexpr int kBlockVec = kBlockLen / 32;
    constexpr int kLaneElems = HEAD_DIM / 32;
    constexpr int kHalf = HEAD_DIM / 2;

    const int warp_in_block = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int qh = static_cast<int>(blockIdx.x) * kTqWarpsPerBlock + warp_in_block;
    const int query_idx = static_cast<int>(blockIdx.y);
    if (query_idx >= num_queries || qh >= q_heads) return;

    const int gqa_ratio = q_heads / kv_heads;
    const int kvh = qh / gqa_ratio;
    const int k_stride_b = tq_packed_bytes(HEAD_DIM, k_lo, k_hi);
    const int v_stride_b = tq_packed_bytes(HEAD_DIM, v_lo, v_hi);
    const int qjl_stride_b = HEAD_DIM / 8;
    const int k_lo_bytes = (kHalf * k_lo) / 8;
    const int v_lo_bytes = (kHalf * v_lo) / 8;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(HEAD_DIM));
    const float qjl_coeff = kTqPiHalfSqrt * inv_sqrt_d;
    const float* const k_cb_lo = tq_dev_codebook(k_lo);
    const float* const k_cb_hi = tq_dev_codebook(k_hi);
    const float* const v_cb_lo = tq_dev_codebook(v_lo);
    const float* const v_cb_hi = tq_dev_codebook(v_hi);
    const size_t qo_off = (static_cast<size_t>(query_idx) * static_cast<size_t>(q_heads) + static_cast<size_t>(qh)) * static_cast<size_t>(HEAD_DIM);

    float q_rot[kLaneElems];
    float q_qjl[kLaneElems];
    float o_rot[kLaneElems];

#pragma unroll
    for (int blk = 0; blk < kBlocks; ++blk) {
        const int base = blk * kBlockLen + lane * kBlockVec;

#pragma unroll
        for (int i = 0; i < kBlockVec; ++i) {
            const int idx = blk * kBlockVec + i;
            q_rot[idx] = __ldg(q + qo_off + base + i);
            o_rot[idx] = 0.0f;
        }
    }

    tq_warp_rht_forward<HEAD_DIM>(q_rot, lane, seed, 0u);

#pragma unroll
    for (int i = 0; i < kLaneElems; ++i) {
        q_qjl[i] = q_rot[i];
    }

    tq_warp_rht_forward<HEAD_DIM>(q_qjl, lane, seed, 1u);

    float max_score = -1e30f;
    float sum_exp = 0.0f;

    for (int t = 0; t < num_kv; ++t) {
        const size_t kv_idx = static_cast<size_t>(t) * static_cast<size_t>(kv_heads) + static_cast<size_t>(kvh);
        const uint8_t* const k_mse_ptr = k_mse_packed + kv_idx * static_cast<size_t>(k_stride_b);
        const uint8_t* const k_qjl_ptr = k_qjl_packed + kv_idx * static_cast<size_t>(qjl_stride_b);
        const uint8_t* const v_ptr = v_code_packed + kv_idx * static_cast<size_t>(v_stride_b);
        const float k_norm = __ldg(k_params + kv_idx * 2 + 0);
        const float gamma = __ldg(k_params + kv_idx * 2 + 1);
        const float v_norm = __ldg(v_norms + kv_idx);

        float dot_mse = 0.0f;
        float dot_qjl = 0.0f;

#pragma unroll
        for (int blk = 0; blk < kBlocks; ++blk) {
            const int base = blk * kBlockLen + lane * kBlockVec;

#pragma unroll
            for (int i = 0; i < kBlockVec; ++i) {
                const int coord = base + i;
                const int idx = blk * kBlockVec + i;
                const int code = (coord < kHalf)
                    ? tq_read_bits(k_mse_ptr, coord, k_lo)
                    : tq_read_bits(k_mse_ptr + k_lo_bytes, coord - kHalf, k_hi);
                const float kval = (coord < kHalf) ? k_cb_lo[code] : k_cb_hi[code];
                const int sign_bit = tq_read_bits(k_qjl_ptr, coord, 1);
                dot_mse = fmaf(q_rot[idx], kval, dot_mse);
                dot_qjl += (sign_bit != 0) ? q_qjl[idx] : -q_qjl[idx];
            }
        }

        const float tot_mse = tq_warp_sum(dot_mse);
        const float tot_qjl = tq_warp_sum(dot_qjl);
        const float est_ip = k_norm * fmaf(qjl_coeff * gamma, tot_qjl, tot_mse * inv_sqrt_d);
        const float score = est_ip * inv_sqrt_d;
        const float max_new = fmaxf(score, max_score);
        const float alpha = (sum_exp > 0.0f) ? expf(max_score - max_new) : 0.0f;
        const float prob = expf(score - max_new);
        const float v_scale = prob * v_norm * inv_sqrt_d;
        sum_exp = sum_exp * alpha + prob;
        max_score = max_new;

#pragma unroll
        for (int blk = 0; blk < kBlocks; ++blk) {
            const int base = blk * kBlockLen + lane * kBlockVec;

#pragma unroll
            for (int i = 0; i < kBlockVec; ++i) {
                const int coord = base + i;
                const int idx = blk * kBlockVec + i;
                const int code = (coord < kHalf)
                    ? tq_read_bits(v_ptr, coord, v_lo)
                    : tq_read_bits(v_ptr + v_lo_bytes, coord - kHalf, v_hi);
                const float vval = (coord < kHalf) ? v_cb_lo[code] : v_cb_hi[code];
                o_rot[idx] = fmaf(v_scale, vval, o_rot[idx] * alpha);
            }
        }
    }

    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

#pragma unroll
    for (int i = 0; i < kLaneElems; ++i) {
        o_rot[i] *= inv_sum;
    }

    tq_warp_rht_inverse<HEAD_DIM>(o_rot, lane, seed, 0u);

#pragma unroll
    for (int blk = 0; blk < kBlocks; ++blk) {
        const int base = blk * kBlockLen + lane * kBlockVec;

#pragma unroll
        for (int i = 0; i < kBlockVec; ++i) {
            out[qo_off + base + i] = o_rot[blk * kBlockVec + i];
        }
    }
}

}  // namespace

extern "C" void turboquant_kv_pack_cuda_launch(
    int S, int H_kv, int D, int mode, uint32_t seed,
    const float* k_raw, const float* v_raw,
    uint8_t* k_mse_packed, uint8_t* k_qjl_packed, float* k_params,
    uint8_t* v_code_packed, float* v_norms,
    cudaStream_t stream
) {
    if (S <= 0 || H_kv <= 0 || !tq_valid_dim(D)) return;
    if (k_raw == nullptr || v_raw == nullptr || k_mse_packed == nullptr || k_qjl_packed == nullptr) return;
    if (k_params == nullptr || v_code_packed == nullptr || v_norms == nullptr) return;

    int k_lo = 0, k_hi = 0, v_lo = 0, v_hi = 0;
    tq_mode_bits(mode, k_lo, k_hi, v_lo, v_hi);

    const int total_vecs = S * H_kv;
    const dim3 grid(static_cast<unsigned>((total_vecs + kTqWarpsPerBlock - 1) / kTqWarpsPerBlock));

    if (D == 32) {
        turboquant_kv_pack_kernel<32><<<grid, kTqThreads, 0, stream>>>(
            total_vecs, k_lo, k_hi, v_lo, v_hi, seed,
            k_raw, v_raw, k_mse_packed, k_qjl_packed, k_params, v_code_packed, v_norms
        );
    } else if (D == 64) {
        turboquant_kv_pack_kernel<64><<<grid, kTqThreads, 0, stream>>>(
            total_vecs, k_lo, k_hi, v_lo, v_hi, seed,
            k_raw, v_raw, k_mse_packed, k_qjl_packed, k_params, v_code_packed, v_norms
        );
    } else if (D == 128) {
        turboquant_kv_pack_kernel<128><<<grid, kTqThreads, 0, stream>>>(
            total_vecs, k_lo, k_hi, v_lo, v_hi, seed,
            k_raw, v_raw, k_mse_packed, k_qjl_packed, k_params, v_code_packed, v_norms
        );
    } else {
        turboquant_kv_pack_kernel<256><<<grid, kTqThreads, 0, stream>>>(
            total_vecs, k_lo, k_hi, v_lo, v_hi, seed,
            k_raw, v_raw, k_mse_packed, k_qjl_packed, k_params, v_code_packed, v_norms
        );
    }
}

extern "C" void turboquant_kv_attention_cuda_launch(
    int M, int S, int H_q, int H_kv, int D, int mode, uint32_t seed,
    const float* q, const uint8_t* k_mse_packed, const uint8_t* k_qjl_packed,
    const float* k_params, const uint8_t* v_code_packed, const float* v_norms,
    float* out, cudaStream_t stream
) {
    if (M <= 0 || S <= 0 || H_q <= 0 || H_kv <= 0 || (H_q % H_kv) != 0 || !tq_valid_dim(D)) return;
    if (q == nullptr || k_mse_packed == nullptr || k_qjl_packed == nullptr || k_params == nullptr) return;
    if (v_code_packed == nullptr || v_norms == nullptr || out == nullptr) return;

    int k_lo = 0, k_hi = 0, v_lo = 0, v_hi = 0;
    tq_mode_bits(mode, k_lo, k_hi, v_lo, v_hi);

    const dim3 grid(static_cast<unsigned>((H_q + kTqWarpsPerBlock - 1) / kTqWarpsPerBlock), static_cast<unsigned>(M));

    if (D == 32) {
        turboquant_kv_attention_kernel<32><<<grid, kTqThreads, 0, stream>>>(
            M, S, H_q, H_kv, k_lo, k_hi, v_lo, v_hi, seed,
            q, k_mse_packed, k_qjl_packed, k_params, v_code_packed, v_norms, out
        );
    } else if (D == 64) {
        turboquant_kv_attention_kernel<64><<<grid, kTqThreads, 0, stream>>>(
            M, S, H_q, H_kv, k_lo, k_hi, v_lo, v_hi, seed,
            q, k_mse_packed, k_qjl_packed, k_params, v_code_packed, v_norms, out
        );
    } else if (D == 128) {
        turboquant_kv_attention_kernel<128><<<grid, kTqThreads, 0, stream>>>(
            M, S, H_q, H_kv, k_lo, k_hi, v_lo, v_hi, seed,
            q, k_mse_packed, k_qjl_packed, k_params, v_code_packed, v_norms, out
        );
    } else {
        turboquant_kv_attention_kernel<256><<<grid, kTqThreads, 0, stream>>>(
            M, S, H_q, H_kv, k_lo, k_hi, v_lo, v_hi, seed,
            q, k_mse_packed, k_qjl_packed, k_params, v_code_packed, v_norms, out
        );
    }
}
