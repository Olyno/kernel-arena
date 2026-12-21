// SM121 shared-memory fallback path for moe/grouped_moe_fp4: used whenever the
// float4-tiled fast path's preconditions (group size, 32-aligned extents, scratch)
// are not met. Computes each (token, expert) row in shared memory and accumulates
// weighted contributions into the caller's output with atomics; needs no scratch.
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

#include "gmoe_e2m1.cuh"

namespace {

__global__ void __launch_bounds__(256) gmoe_zero_out_kernel(int n, float* __restrict__ out) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < n) out[i] = 0.0f;
}

__global__ void __launch_bounds__(256) gmoe_generic_tk_kernel(
    int tokens, int hidden, int inter, int top_k, int group_size,
    const float* __restrict__ x,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const uint8_t* __restrict__ gate_w_fp4,
    const float* __restrict__ gate_scales,
    const uint8_t* __restrict__ up_w_fp4,
    const float* __restrict__ up_scales,
    const uint8_t* __restrict__ down_w_fp4,
    const float* __restrict__ down_scales,
    float* __restrict__ out
) {
    extern __shared__ float smem[];
    float* smem_x = smem;
    float* smem_act = smem + hidden;

    const int t = static_cast<int>(blockIdx.x);
    const int k = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= tokens || k >= top_k) return;

    const float* xt = x + static_cast<size_t>(t) * hidden;
    for (int i = tid; i < hidden; i += 256) smem_x[i] = __ldg(xt + i);
    __syncthreads();

    const int ex = __ldg(expert_ids + t * top_k + k);
    const float wt = __ldg(expert_weights + t * top_k + k);

    const size_t gu_bytes_e = static_cast<size_t>(inter) * (hidden >> 1);
    const size_t gu_sc_e = static_cast<size_t>(inter) * (hidden / group_size);
    const size_t dn_bytes_e = static_cast<size_t>(hidden) * (inter >> 1);
    const size_t dn_sc_e = static_cast<size_t>(hidden) * (inter / group_size);

    const int groups_h = hidden / group_size;
    for (int j = tid; j < inter; j += 256) {
        const uint8_t* gp = gate_w_fp4 + static_cast<size_t>(ex) * gu_bytes_e + static_cast<size_t>(j) * (hidden >> 1);
        const float* gs = gate_scales + static_cast<size_t>(ex) * gu_sc_e + static_cast<size_t>(j) * groups_h;
        const uint8_t* up = up_w_fp4 + static_cast<size_t>(ex) * gu_bytes_e + static_cast<size_t>(j) * (hidden >> 1);
        const float* us = up_scales + static_cast<size_t>(ex) * gu_sc_e + static_cast<size_t>(j) * groups_h;
        float ga = 0.0f, ua = 0.0f;
        for (int g = 0; g < groups_h; ++g) {
            float sg = 0.0f, su = 0.0f;
            const int b0 = g * (group_size >> 1);
            const int x0 = g * group_size;
            for (int p = 0; p < (group_size >> 1); ++p) {
                const uint8_t gb = gp[b0 + p];
                const uint8_t ub = up[b0 + p];
                sg = fmaf(gmoe_e2m1(gb), smem_x[x0 + p * 2], fmaf(gmoe_e2m1(gb >> 4), smem_x[x0 + p * 2 + 1], sg));
                su = fmaf(gmoe_e2m1(ub), smem_x[x0 + p * 2], fmaf(gmoe_e2m1(ub >> 4), smem_x[x0 + p * 2 + 1], su));
            }
            ga = fmaf(sg, gs[g], ga);
            ua = fmaf(su, us[g], ua);
        }
        smem_act[j] = (ga / (1.0f + __expf(-ga))) * ua;
    }
    __syncthreads();

    float* yt = out + static_cast<size_t>(t) * hidden;
    const int groups_i = inter / group_size;
    for (int c = tid; c < hidden; c += 256) {
        const uint8_t* dp = down_w_fp4 + static_cast<size_t>(ex) * dn_bytes_e + static_cast<size_t>(c) * (inter >> 1);
        const float* ds = down_scales + static_cast<size_t>(ex) * dn_sc_e + static_cast<size_t>(c) * groups_i;
        float da = 0.0f;
        for (int g = 0; g < groups_i; ++g) {
            float sd = 0.0f;
            const int b0 = g * (group_size >> 1);
            const int a0 = g * group_size;
            for (int p = 0; p < (group_size >> 1); ++p) {
                const uint8_t db = dp[b0 + p];
                sd = fmaf(gmoe_e2m1(db), smem_act[a0 + p * 2], fmaf(gmoe_e2m1(db >> 4), smem_act[a0 + p * 2 + 1], sd));
            }
            da = fmaf(sd, ds[g], da);
        }
        atomicAdd(&yt[c], wt * da);
    }
}

}  // namespace
