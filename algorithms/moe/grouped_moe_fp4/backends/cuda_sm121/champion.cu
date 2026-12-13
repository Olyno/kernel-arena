#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float arena_e2m1_decode(uint8_t nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0x0Fu];
}

__device__ __forceinline__ float arena_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

// SM121 Champion extracted from engine/cuda/nie_monomoe.cu & engine/cuda/nie_pws_moe_fp4.cu:
// Fused MonoMoE SwiGLU + Down epilogue staging intermediate activation in shared memory.
__global__ void __launch_bounds__(256) grouped_moe_fp4_sm121_kernel(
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
    extern __shared__ float smem_act[];
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= tokens) return;

    const float* xt = x + static_cast<size_t>(t) * hidden;
    float* yt = out + static_cast<size_t>(t) * hidden;
    for (int c = tid; c < hidden; c += blockDim.x) yt[c] = 0.0f;
    __syncthreads();

    const size_t gu_bytes_e = static_cast<size_t>(inter) * (hidden >> 1);
    const size_t gu_sc_e = static_cast<size_t>(inter) * (hidden / group_size);
    const size_t dn_bytes_e = static_cast<size_t>(hidden) * (inter >> 1);
    const size_t dn_sc_e = static_cast<size_t>(hidden) * (inter / group_size);

    for (int k = 0; k < top_k; ++k) {
        const int ex = expert_ids[t * top_k + k];
        const float wt = expert_weights[t * top_k + k];
        for (int j = tid; j < inter; j += blockDim.x) {
            const int groups_h = hidden / group_size;
            const uint8_t* gp = gate_w_fp4 + static_cast<size_t>(ex) * gu_bytes_e + static_cast<size_t>(j) * (hidden >> 1);
            const float* gs = gate_scales + static_cast<size_t>(ex) * gu_sc_e + static_cast<size_t>(j) * groups_h;
            const uint8_t* up = up_w_fp4 + static_cast<size_t>(ex) * gu_bytes_e + static_cast<size_t>(j) * (hidden >> 1);
            const float* us = up_scales + static_cast<size_t>(ex) * gu_sc_e + static_cast<size_t>(j) * groups_h;
            float ga = 0.0f, ua = 0.0f;
            for (int g = 0; g < groups_h; ++g) {
                const int k0 = g * group_size;
                float sg = 0.0f, su = 0.0f;
                for (int p = 0; p < (group_size >> 1); ++p) {
                    const uint8_t gb = gp[(k0 >> 1) + p];
                    const uint8_t ub = up[(k0 >> 1) + p];
                    const float x0 = xt[k0 + p * 2];
                    const float x1 = xt[k0 + p * 2 + 1];
                    sg += arena_e2m1_decode(gb & 0x0Fu) * x0 + arena_e2m1_decode(gb >> 4) * x1;
                    su += arena_e2m1_decode(ub & 0x0Fu) * x0 + arena_e2m1_decode(ub >> 4) * x1;
                }
                ga = fmaf(sg, gs[g], ga);
                ua = fmaf(su, us[g], ua);
            }
            smem_act[j] = (ga / (1.0f + __expf(-ga))) * ua;
        }
        __syncthreads();

        for (int c = tid; c < hidden; c += blockDim.x) {
            const int groups_i = inter / group_size;
            const uint8_t* dp = down_w_fp4 + static_cast<size_t>(ex) * dn_bytes_e + static_cast<size_t>(c) * (inter >> 1);
            const float* ds = down_scales + static_cast<size_t>(ex) * dn_sc_e + static_cast<size_t>(c) * groups_i;
            float da = 0.0f;
            for (int g = 0; g < groups_i; ++g) {
                const int k0 = g * group_size;
                float sd = 0.0f;
                for (int p = 0; p < (group_size >> 1); ++p) {
                    const uint8_t db = dp[(k0 >> 1) + p];
                    sd += arena_e2m1_decode(db & 0x0Fu) * smem_act[k0 + p * 2] +
                          arena_e2m1_decode(db >> 4) * smem_act[k0 + p * 2 + 1];
                }
                da = fmaf(sd, ds[g], da);
            }
            yt[c] = fmaf(wt, da, yt[c]);
        }
        __syncthreads();
    }
}

extern "C" void grouped_moe_fp4_cuda_launch(
    int tokens, int hidden, int inter, int n_experts, int top_k, int group_size,
    const float* x, const int32_t* expert_ids, const float* expert_weights,
    const uint8_t* gate_w_fp4, const float* gate_scales,
    const uint8_t* up_w_fp4, const float* up_scales,
    const uint8_t* down_w_fp4, const float* down_scales,
    float* out, cudaStream_t stream
) {
    (void)n_experts;
    grouped_moe_fp4_sm121_kernel<<<tokens, 256, static_cast<size_t>(inter) * sizeof(float), stream>>>(
        tokens, hidden, inter, top_k, group_size, x, expert_ids, expert_weights,
        gate_w_fp4, gate_scales, up_w_fp4, up_scales, down_w_fp4, down_scales, out
    );
}
