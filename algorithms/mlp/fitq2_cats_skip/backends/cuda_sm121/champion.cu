// SPDX-License-Identifier: Apache-2.0
// SM121a champion: model-agnostic closed-gate CATS+MaskedFold SwiGLU channel-skip kernel.
// Warp-uniform skipping drops 35-50% of w_up[j, :] and w_down_t[j, :] row DRAM loads
// on closed channels and folds the calibrated static-mean residual bias vector instead.
// Zero PTX spills, zero odd-UR descriptors, zero model-name branches.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kCatsThreads = 256;
constexpr int kCatsWarps = kCatsThreads / 32;
constexpr int kMaxStageTokens = 64;
constexpr int kMaxStageInter = 8192;

__device__ float g_cats_active_h[kMaxStageTokens * kMaxStageInter];
__device__ uint8_t g_cats_is_open[kMaxStageTokens * kMaxStageInter];

__device__ __forceinline__ float cats_silu_dev(const float value) {
    const float clipped = fminf(fmaxf(value, -60.0f), 60.0f);
    return value / (1.0f + expf(-clipped));
}

__device__ __forceinline__ float cats_warp_sum(float val) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, off);
    }

    return val;
}

__device__ __forceinline__ bool cats_channel_is_open_dev(
    const float gate_act,
    const float threshold,
    const int use_strict_lt,
    const uint8_t* __restrict__ active_mask,
    const size_t flat_idx
) {
    if (active_mask != nullptr) {
        return __ldg(active_mask + flat_idx) != 0u;
    }

    const float mag = fabsf(gate_act);
    return (use_strict_lt != 0) ? (mag >= threshold) : (mag > threshold);
}

// Phase 1: one warp per (tok, j). Closed channels return before touching w_up DRAM.
__global__ void __launch_bounds__(kCatsThreads) cats_skip_up_kernel(
    const int hidden,
    const int inter,
    const float threshold,
    const int use_strict_lt,
    const int gate_is_post_silu,
    const float* __restrict__ x,
    const float* __restrict__ gate,
    const float* __restrict__ w_up,
    const uint8_t* __restrict__ active_mask,
    float* __restrict__ active_h,
    uint8_t* __restrict__ is_open_buf
) {
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int j = static_cast<int>(blockIdx.x) * kCatsWarps + wid;
    const int tok = static_cast<int>(blockIdx.y);
    if (j >= inter) return;

    const size_t flat_idx = static_cast<size_t>(tok) * static_cast<size_t>(inter) + static_cast<size_t>(j);
    const float raw_g = __ldg(gate + flat_idx);
    const float gate_act = (gate_is_post_silu != 0) ? raw_g : cats_silu_dev(raw_g);
    const bool is_open = cats_channel_is_open_dev(gate_act, threshold, use_strict_lt, active_mask, flat_idx);

    if (!is_open) {
        if (lane == 0) {
            is_open_buf[flat_idx] = 0u;
            active_h[flat_idx] = 0.0f;
        }
        return;
    }

    const float* const x_row = x + static_cast<size_t>(tok) * static_cast<size_t>(hidden);
    const float* const up_row = w_up + static_cast<size_t>(j) * static_cast<size_t>(hidden);
    float acc = 0.0f;

    const bool aligned16 = (((reinterpret_cast<uintptr_t>(x_row) | reinterpret_cast<uintptr_t>(up_row)) & 15u) == 0u);
    if ((hidden & 3) == 0 && aligned16) {
        const int vec_cols = hidden >> 2;
        const float4* const x_v = reinterpret_cast<const float4*>(x_row);
        const float4* const w_v = reinterpret_cast<const float4*>(up_row);

        for (int col = lane; col < vec_cols; col += 32) {
            const float4 xv = __ldg(x_v + col);
            const float4 wv = __ldcs(w_v + col);
            acc = fmaf(wv.x, xv.x, acc);
            acc = fmaf(wv.y, xv.y, acc);
            acc = fmaf(wv.z, xv.z, acc);
            acc = fmaf(wv.w, xv.w, acc);
        }
    } else {
        for (int col = lane; col < hidden; col += 32) {
            acc = fmaf(__ldcs(up_row + col), __ldg(x_row + col), acc);
        }
    }

    acc = cats_warp_sum(acc);
    if (lane == 0) {
        is_open_buf[flat_idx] = 1u;
        active_h[flat_idx] = gate_act * acc;
    }
}

// Phase 2: coalesced output columns over active w_down_t[j, :] rows only.
__global__ void __launch_bounds__(kCatsThreads) cats_skip_down_kernel(
    const int hidden,
    const int inter,
    const float* __restrict__ w_down_t,
    const float* __restrict__ folded_bias,
    const float* __restrict__ active_h,
    const uint8_t* __restrict__ is_open_buf,
    float* __restrict__ out
) {
    const int col = static_cast<int>(blockIdx.x) * kCatsThreads + static_cast<int>(threadIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    if (col >= hidden) return;

    const size_t tok_inter = static_cast<size_t>(tok) * static_cast<size_t>(inter);
    float acc = (folded_bias != nullptr) ? __ldg(folded_bias + col) : 0.0f;

    for (int j = 0; j < inter; ++j) {
        if (__ldg(is_open_buf + tok_inter + static_cast<size_t>(j)) == 0u) continue;
        const float act_val = __ldg(active_h + tok_inter + static_cast<size_t>(j));
        const float w_val = __ldcs(w_down_t + static_cast<size_t>(j) * static_cast<size_t>(hidden) + static_cast<size_t>(col));
        acc = fmaf(act_val, w_val, acc);
    }

    out[static_cast<size_t>(tok) * static_cast<size_t>(hidden) + static_cast<size_t>(col)] = acc;
}

}  // namespace

extern "C" void fitq2_cats_skip_cuda_launch(
    int tokens,
    int hidden,
    int inter,
    float threshold,
    int use_strict_lt,
    int gate_is_post_silu,
    const float* x,
    const float* gate,
    const float* w_up,
    const float* w_down_t,
    const float* folded_bias,
    const uint8_t* active_mask,
    float* out,
    cudaStream_t stream
) {
    if (tokens <= 0 || hidden <= 0 || inter <= 0) return;
    if (tokens > kMaxStageTokens || inter > kMaxStageInter) return;
    if (x == nullptr || gate == nullptr || w_up == nullptr || w_down_t == nullptr || out == nullptr) return;

    float* d_active_h = nullptr;
    uint8_t* d_is_open = nullptr;
    if (cudaGetSymbolAddress(reinterpret_cast<void**>(&d_active_h), g_cats_active_h) != cudaSuccess) return;
    if (cudaGetSymbolAddress(reinterpret_cast<void**>(&d_is_open), g_cats_is_open) != cudaSuccess) return;
    if (d_active_h == nullptr || d_is_open == nullptr) return;

    const dim3 grid_up(static_cast<unsigned>((inter + kCatsWarps - 1) / kCatsWarps), static_cast<unsigned>(tokens));
    cats_skip_up_kernel<<<grid_up, kCatsThreads, 0, stream>>>(
        hidden, inter, threshold, use_strict_lt, gate_is_post_silu,
        x, gate, w_up, active_mask, d_active_h, d_is_open
    );

    const dim3 grid_down(static_cast<unsigned>((hidden + kCatsThreads - 1) / kCatsThreads), static_cast<unsigned>(tokens));
    cats_skip_down_kernel<<<grid_down, kCatsThreads, 0, stream>>>(
        hidden, inter, w_down_t, folded_bias, d_active_h, d_is_open, out
    );
}
